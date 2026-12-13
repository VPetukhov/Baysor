#include "report_internal.h"

#include "baysor/reporting/svg_charts.h"
#include "baysor/utils/thread_pool.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace baysor {

namespace report {

namespace {

int column_index(const std::vector<std::string>* names, const std::string& target) {
    if (!names) return -1;
    for (int i = 0; i < static_cast<int>(names->size()); ++i) {
        if ((*names)[i] == target) return i;
    }
    return -1;
}

} // namespace

Context::Context(const ReportInputs& inputs) : in(inputs), d(*inputs.data), st(inputs.settings) {
    const std::int64_t n = d.n_molecules();
    molecule_weight = inputs.molecule_weight > 0 ? inputs.molecule_weight : 1.0;
    total_molecules = inputs.total_molecules > 0 ? inputs.total_molecules : n;
    run = inputs.assignment != nullptr;
    gene_total.assign(d.n_genes(), 0.0);
    for (int gi : d.gene) if (gi >= 1 && gi <= d.n_genes()) gene_total[gi - 1] += 1;
    box = points_bbox(d.x, d.y);
    if (box.width() <= 0) box.xmax = box.xmin + 1.0;
    if (box.height() <= 0) box.ymax = box.ymin + 1.0;
    const double area = box.width() * box.height();

    index = SpatialIndex(d.x, d.y, std::clamp(std::sqrt(area / 40000.0), 5.0, 200.0));

    has_ncv = inputs.ncv_color && static_cast<std::int64_t>(inputs.ncv_color->size()) == n && n > 0;
    if (has_ncv) {
        ncv_rgb.resize(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < ncv_rgb.size(); ++i) {
            Rgb c{150, 150, 150};
            parse_hex_color((*inputs.ncv_color)[i], c);
            ncv_rgb[i] = pack_rgb(c);
        }
    }
    has_assignment = inputs.assignment && static_cast<std::int64_t>(inputs.assignment->size()) == n;
    has_clusters = inputs.molecule_clusters && static_cast<std::int64_t>(inputs.molecule_clusters->size()) == n && n > 0;
    if (has_clusters) {
        for (int k : *inputs.molecule_clusters) n_clusters = std::max(n_clusters, k);
        has_clusters = n_clusters > 0;
    }
    if (has_clusters) {
        cluster_rgb.resize(static_cast<std::size_t>(n));
        const uint32_t grey = pack_rgb(Rgb{160, 160, 160});
        for (std::size_t i = 0; i < cluster_rgb.size(); ++i) {
            const int k = (*inputs.molecule_clusters)[i];
            const bool noise = has_assignment && (*inputs.assignment)[i] == 0;
            cluster_rgb[i] = (noise || k <= 0) ? grey : pack_rgb(categorical_color(k - 1));
        }
    }
    if (d.is_3d() && has_assignment && !inputs.prefer_polygons) {
        // 3D runs store one outline per cell joined over z and one polygon per
        // z layer; draw the xy projection the way a 2D run would instead. A
        // sampled chunked report draws the stored outlines instead: the sample
        // of the molecules would not cover a cell's z range.
        const PolygonCollection projected =
            projected_polygons_2d(d.x, d.y, *inputs.assignment, nullptr, inputs.polygon_style);
        if (!projected.empty()) polys = make_polygon_set(projected);
        else if (inputs.polygons) polys = make_polygon_set(*inputs.polygons);
    } else if (inputs.polygons) {
        polys = make_polygon_set(*inputs.polygons);
    }

    // Cell table from the cell-stats matrix.
    if (inputs.cell_stats && inputs.cell_stat_names) {
        const Eigen::MatrixXd& m = *inputs.cell_stats;
        auto col = [&](const std::string& name) {
            std::vector<double> v(m.rows(), std::numeric_limits<double>::quiet_NaN());
            const int k = column_index(inputs.cell_stat_names, name);
            if (k >= 0 && k < m.cols()) for (int i = 0; i < m.rows(); ++i) v[i] = m(i, k);
            return v;
        };
        cells.x = col("x");
        cells.y = col("y");
        cells.n = col("n_transcripts");
        cells.area = col("area");
        cells.elongation = col("elongation");
        cells.density = col("density");
        cells.purity = col("max_cluster_frac");
        cells.assign_conf = col("avg_assignment_confidence");
        cells.has_purity = column_index(inputs.cell_stat_names, "max_cluster_frac") >= 0;
        cells.has_assign_conf = column_index(inputs.cell_stat_names, "avg_assignment_confidence") >= 0;
        cells.has_cluster = column_index(inputs.cell_stat_names, "cluster") >= 0;
        const auto cl = col("cluster");
        cells.cluster.resize(cl.size());
        for (size_t i = 0; i < cl.size(); ++i) cells.cluster[i] = std::isfinite(cl[i]) ? static_cast<int>(cl[i]) : 0;
    }

    // Tissue density from 20 um bins.
    const Grid g = make_grid(box, 20.0);
    std::vector<double> counts(g.size(), 0.0);
    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
        const std::int64_t k = g.cell(d.x[i], d.y[i]);
        if (k >= 0) counts[k] += molecule_weight;
    }
    std::vector<double> nonzero;
    for (double v : counts) if (v > 0) nonzero.push_back(v);
    if (!nonzero.empty()) {
        const double thr = 0.1 * finite_quantile(nonzero, 0.9);
        std::vector<double> tissue;
        for (double v : nonzero) if (v >= thr) tissue.push_back(v);
        tissue_area = tissue.size() * g.bin * g.bin;
        tissue_density = finite_quantile(tissue, 0.5) / (g.bin * g.bin);
    }
    if (!(tissue_density > 0)) tissue_density = std::max(1e-6, n / area);
    if (!(tissue_area > 0)) tissue_area = area;

    double side = std::sqrt(st.inset_target_molecules / tissue_density);
    side = std::clamp(side, st.inset_min_um, st.inset_max_um);
    side = std::max(10.0, std::round(side / 10.0) * 10.0);
    // Never larger than the data.
    side = std::min(side, std::max(box.width(), box.height()));
    inset_side = side;
    const double px_area = static_cast<double>(st.inset_px) * st.inset_px;
    const double n_inset = std::max(1.0, tissue_density * side * side);
    inset_radius = std::clamp(static_cast<int>(std::lround(std::sqrt(0.3 * px_area / (M_PI * n_inset)))), 1, 4);

    double p = st.overview_min_um_per_px;
    p = std::max(p, std::sqrt(area / (st.overview_max_mpx * 1e6)));
    p = std::max(p, std::max(box.width(), box.height()) / st.overview_max_side);
    overview = window_for_bbox(box, p);
    overview_radius = (tissue_density * p * p < 1.0) ? 1 : 0;

    if (!inputs.stains.empty()) {
        double ps = std::max(p, std::sqrt(area / (st.stain_overview_max_mpx * 1e6)));
        stain_overview_window = add_stain_window(window_for_bbox(box, ps));
    }
}

int Context::add_stain_window(const RasterWindow& w) {
    stain_windows.push_back(w);
    return static_cast<int>(stain_windows.size()) - 1;
}

// ---------------------------------------------------------------------------
// Inset planning
// ---------------------------------------------------------------------------

std::vector<Inset> plan_dataset_insets(const Context& c, int n_insets) {
    std::vector<Inset> out;
    const std::int64_t n = c.d.n_molecules();
    if (n == 0 || n_insets <= 0) return out;
    const double side = c.inset_side;
    const double f = side / 4.0;
    const Grid g = make_grid(c.box, f);

    // Molecule classes for the composition features. The class is computed in
    // the one pass that fills the histogram: a class per molecule would be an
    // n-sized vector for a single use.
    int K = 0;
    std::vector<int> rank;
    int top = 0;
    if (c.has_ncv) {
        K = 64;
    } else if (c.has_clusters) {
        K = c.n_clusters + 1;
    } else {
        const int G = c.d.n_genes();
        std::vector<int> order(G);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c.gene_total[a] > c.gene_total[b]; });
        top = std::min(G, 31);
        rank.assign(G, top);
        for (int r = 0; r < top; ++r) rank[order[r]] = r;
        K = top + 1;
    }
    auto class_of = [&](std::size_t i) {
        if (c.has_ncv) {
            const uint32_t v = c.ncv_rgb[i];
            return static_cast<int>((((v >> 16) & 255) >> 6) * 16 + (((v >> 8) & 255) >> 6) * 4 + ((v & 255) >> 6));
        }
        if (c.has_clusters) return std::max(0, (*c.in.molecule_clusters)[i]);
        const int gi = c.d.gene[i] - 1;
        return (gi >= 0 && gi < static_cast<int>(rank.size())) ? rank[gi] : top;
    };

    std::vector<float> hist(static_cast<size_t>(g.size()) * K, 0.0f);
    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
        const std::int64_t b = g.cell(c.d.x[i], c.d.y[i]);
        if (b >= 0) hist[static_cast<size_t>(b) * K + class_of(i)] += 1.0f;
    }

    struct Cand { int i, j; double cx, cy, count; std::vector<double> feat; };
    std::vector<Cand> cands;
    const int span = 4;
    auto starts = [&](int nbins) {
        std::vector<int> s;
        for (int i = 0; i + span <= std::max(nbins, span); i += 2) s.push_back(i);
        return s;
    };
    for (int j : starts(g.ny)) {
        for (int i : starts(g.nx)) {
            Cand cd{i, j, g.x0 + (i + span / 2.0) * f, g.y0 + (j + span / 2.0) * f, 0.0, std::vector<double>(K, 0.0)};
            for (int jj = j; jj < std::min(j + span, g.ny); ++jj) {
                for (int ii = i; ii < std::min(i + span, g.nx); ++ii) {
                    const float* h = hist.data() + static_cast<size_t>(jj * g.nx + ii) * K;
                    for (int k = 0; k < K; ++k) cd.feat[k] += h[k];
                }
            }
            for (double v : cd.feat) cd.count += v;
            if (cd.count > 0) cands.push_back(std::move(cd));
        }
    }
    if (cands.empty()) return out;
    std::vector<double> counts;
    for (const auto& cd : cands) counts.push_back(cd.count);
    const double thr = 0.35 * finite_quantile(counts, 0.95);
    std::vector<Cand> tissue;
    for (auto& cd : cands) if (cd.count >= thr) tissue.push_back(std::move(cd));

    const double diag = std::hypot(c.box.width(), c.box.height());
    const double w_pos = 0.35;
    const int D = K + 2;
    // The composition features of a candidate become its k-means vector in
    // place: position is appended, the shares replace the counts.
    for (auto& cd : tissue) {
        cd.feat.resize(D, 0.0);
        for (int k = 0; k < K; ++k) cd.feat[k] = std::sqrt(cd.feat[k] / cd.count);
        cd.feat[K] = w_pos * (cd.cx - c.box.xmin) / diag;
        cd.feat[K + 1] = w_pos * (cd.cy - c.box.ymin) / diag;
    }
    auto X = [&](size_t t) -> const std::vector<double>& { return tissue[t].feat; };
    auto dist2 = [&](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0;
        for (int k = 0; k < D; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
        return s;
    };

    // k-means with farthest-point initialisation from the densest candidate.
    const int k_n = std::min<int>(n_insets, static_cast<int>(tissue.size()));
    std::vector<std::vector<double>> centers;
    {
        size_t first = 0;
        for (size_t t = 1; t < tissue.size(); ++t) if (tissue[t].count > tissue[first].count) first = t;
        centers.push_back(X(first));
        std::vector<double> md(tissue.size(), std::numeric_limits<double>::infinity());
        while (static_cast<int>(centers.size()) < k_n) {
            size_t best = 0;
            double bd = -1;
            for (size_t t = 0; t < tissue.size(); ++t) {
                md[t] = std::min(md[t], dist2(X(t), centers.back()));
                if (md[t] > bd) { bd = md[t]; best = t; }
            }
            centers.push_back(X(best));
        }
    }
    std::vector<int> lab(tissue.size(), 0);
    for (int it = 0; it < 30; ++it) {
        bool changed = false;
        for (size_t t = 0; t < tissue.size(); ++t) {
            int b = 0;
            double bd = std::numeric_limits<double>::infinity();
            for (int k = 0; k < k_n; ++k) {
                const double dd = dist2(X(t), centers[k]);
                if (dd < bd) { bd = dd; b = k; }
            }
            if (b != lab[t]) { lab[t] = b; changed = true; }
        }
        std::vector<std::vector<double>> sum(k_n, std::vector<double>(D, 0.0));
        std::vector<int> cnt(k_n, 0);
        for (size_t t = 0; t < tissue.size(); ++t) {
            cnt[lab[t]]++;
            for (int q = 0; q < D; ++q) sum[lab[t]][q] += X(t)[q];
        }
        for (int k = 0; k < k_n; ++k) {
            if (cnt[k] == 0) continue;
            for (int q = 0; q < D; ++q) centers[k][q] = sum[k][q] / cnt[k];
        }
        if (!changed && it > 0) break;
    }
    std::vector<int> size(k_n, 0);
    for (int l : lab) size[l]++;
    std::vector<int> order(k_n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size[a] > size[b]; });

    std::vector<size_t> chosen;
    auto overlaps = [&](size_t t) {
        for (size_t o : chosen) {
            if (std::max(std::abs(tissue[o].cx - tissue[t].cx), std::abs(tissue[o].cy - tissue[t].cy)) < 0.95 * side)
                return true;
        }
        return false;
    };
    std::vector<int> chosen_type;
    for (int rank = 0; rank < k_n; ++rank) {
        const int k = order[rank];
        std::vector<size_t> members;
        for (size_t t = 0; t < tissue.size(); ++t) if (lab[t] == k) members.push_back(t);
        std::stable_sort(members.begin(), members.end(), [&](size_t a, size_t b) {
            return dist2(X(a), centers[k]) < dist2(X(b), centers[k]);
        });
        for (size_t t : members) {
            if (!overlaps(t)) { chosen.push_back(t); chosen_type.push_back(rank); break; }
        }
    }
    // Fill up with spatially distant candidates when some types gave none.
    while (static_cast<int>(chosen.size()) < k_n) {
        size_t best = tissue.size();
        double bd = -1;
        for (size_t t = 0; t < tissue.size(); ++t) {
            if (overlaps(t)) continue;
            double md = std::numeric_limits<double>::infinity();
            for (size_t o : chosen) md = std::min(md, std::hypot(tissue[o].cx - tissue[t].cx, tissue[o].cy - tissue[t].cy));
            if (md > bd) { bd = md; best = t; }
        }
        if (best == tissue.size()) break;
        chosen.push_back(best);
        chosen_type.push_back(-1);
    }

    for (size_t q = 0; q < chosen.size(); ++q) {
        const Cand& cd = tissue[chosen[q]];
        Inset in;
        in.win = clamp_window(centered_window(cd.cx, cd.cy, side, c.st.inset_px), c.box);
        const int rank = chosen_type[q];
        char buf[160];
        if (rank >= 0) {
            std::snprintf(buf, sizeof buf, "Region type %d (%.0f%% of tissue windows)", rank + 1,
                          100.0 * size[order[rank]] / tissue.size());
        } else {
            std::snprintf(buf, sizeof buf, "Additional tissue spot");
        }
        in.title = buf;
        in.detail = window_composition_note(c, in.win);
        out.push_back(std::move(in));
    }
    return out;
}

std::string window_composition_note(const Context& c, const RasterWindow& w,
                                    const InsetWindowStats* stats) {
    const int G = c.d.n_genes();
    std::vector<double> gw(G, 0.0), gg = c.gene_total;
    std::int64_t n_noise = 0;
    std::vector<std::int64_t> cl_cnt(static_cast<std::size_t>(c.n_clusters) + 1, 0);
    std::int64_t nw = 0;
    if (stats) {
        // The complete window rows: the counts are exact, not a scaled sample.
        nw = stats->molecules;
        for (int g = 0; g < G && g < static_cast<int>(stats->gene_counts.size()); ++g) {
            gw[static_cast<std::size_t>(g)] = static_cast<double>(stats->gene_counts[static_cast<std::size_t>(g)]);
        }
        n_noise = stats->noise;
        for (int k = 1; k <= c.n_clusters && k <= static_cast<int>(stats->cluster_counts.size()); ++k) {
            cl_cnt[static_cast<std::size_t>(k)] = stats->cluster_counts[static_cast<std::size_t>(k - 1)];
        }
    } else {
        const auto ids = c.index.query(w.x0, w.y0, w.x1(), w.y1());
        nw = static_cast<std::int64_t>(ids.size());
        for (std::int64_t i : ids) {
            const std::int64_t gi = c.d.gene[static_cast<std::size_t>(i)];
            if (gi >= 1 && gi <= G) gw[static_cast<std::size_t>(gi - 1)] += 1;
            if (c.has_assignment && (*c.in.assignment)[i] == 0) n_noise++;
            if (c.has_clusters) {
                const int k = (*c.in.molecule_clusters)[i];
                if (k >= 0 && k <= c.n_clusters) cl_cnt[static_cast<std::size_t>(k)]++;
            }
        }
    }
    const double weight = c.molecule_weight > 0 ? c.molecule_weight : 1.0;
    const double nw_real = static_cast<double>(nw) * (stats ? 1.0 : weight);
    // The background of the enrichment is the report's own sample, scaled to the
    // run when the window rows are the complete ones (their counts are exact).
    const double ng = stats
        ? static_cast<double>(c.total_molecules > 0 ? c.total_molecules
                                                   : static_cast<std::int64_t>(c.d.n_molecules() * weight))
        : static_cast<double>(c.d.n_molecules());
    if (stats) {
        for (double& v : gg) v *= weight;
    }
    // The enrichment needs support: ten sample rows, i.e. ten times the
    // report weight in the complete window rows of a sampled report.
    const double min_gene_count = stats ? 10.0 * weight : 10.0;
    std::vector<std::pair<double, int>> enr;
    for (int k = 0; k < G; ++k) {
        if (gw[static_cast<std::size_t>(k)] < min_gene_count) continue;
        const double r = ((gw[static_cast<std::size_t>(k)] + 1) / (nw + G)) /
                         ((gg[static_cast<std::size_t>(k)] + 1) / (ng + G));
        if (r > 1.5) enr.push_back({-r, k});
    }
    std::sort(enr.begin(), enr.end());
    std::string s;
    char buf[200];
    if (stats && stats->drawn < stats->molecules) {
        // The count is exact (thousands separators, no 3-significant-digit
        // rounding), so the caption can be compared with the molecule table.
        s = count_text(static_cast<long long>(stats->drawn)) + " of " +
            count_text(static_cast<long long>(stats->molecules)) + " molecules drawn";
    } else {
        s = count_text(static_cast<long long>(std::llround(nw_real))) + " molecules";
    }
    if (c.has_assignment && nw > 0) {
        std::snprintf(buf, sizeof buf, " · noise %.0f%%", 100.0 * n_noise / nw);
        s += buf;
    }
    if (!enr.empty()) {
        s += " · enriched: ";
        for (size_t q = 0; q < std::min<size_t>(3, enr.size()); ++q) {
            if (q) s += ", ";
            std::snprintf(buf, sizeof buf, " (×%.1f)", -enr[q].first);
            s += esc(c.d.gene_names[enr[q].second]) + buf;
        }
    }
    if (c.has_clusters && nw > 0) {
        std::vector<std::pair<long long, int>> cc;
        for (int k = 1; k <= c.n_clusters; ++k) {
            if (cl_cnt[static_cast<std::size_t>(k)] > 0) {
                cc.push_back({-cl_cnt[static_cast<std::size_t>(k)], k});
            }
        }
        std::sort(cc.begin(), cc.end());
        if (!cc.empty()) {
            s += " · clusters: ";
            for (size_t q = 0; q < std::min<size_t>(3, cc.size()); ++q) {
                if (q) s += ", ";
                const Rgb col = categorical_color(cc[q].second - 1);
                std::snprintf(buf, sizeof buf, "<span class=\"sw\" style=\"background:%s\"></span>%d (%.0f%%)",
                              to_hex(col).c_str(), cc[q].second, -100.0 * cc[q].first / nw);
                s += buf;
            }
        }
    }
    return s;
}

void refresh_inset_details(const Context& c, std::vector<Inset>& insets) {
    if (!c.inset_molecules || c.inset_molecules->windows.size() != insets.size()) return;
    for (std::size_t i = 0; i < insets.size(); ++i) {
        insets[i].detail =
            window_composition_note(c, insets[i].win, &c.inset_molecules->windows[i]);
    }
}

// ---------------------------------------------------------------------------
// Stains
// ---------------------------------------------------------------------------

void load_stains(Context& c) {
    const auto& specs = c.in.stains;
    c.stains.assign(specs.size(), StainRender{});
    parallel_for(0, static_cast<std::int64_t>(specs.size()), 1, [&](std::int64_t si) {
        StainRender& s = c.stains[static_cast<size_t>(si)];
        s.spec = specs[static_cast<size_t>(si)];
        auto values = read_stain_windows(s.spec, c.stain_windows, &s.info);
        s.contrast = estimate_stain_contrast(values[static_cast<size_t>(c.stain_overview_window)]);
        s.gray.resize(values.size());
        for (size_t k = 0; k < values.size(); ++k) {
            s.gray[k] = stain_to_gray(values[k], c.stain_windows[k].width, c.stain_windows[k].height, s.contrast);
            std::vector<float>().swap(values[k]);
        }
        const double ix0 = s.spec.origin_x_um, iy0 = s.spec.origin_y_um;
        const double ix1 = ix0 + s.info.width * s.spec.pixel_size_um, iy1 = iy0 + s.info.height * s.spec.pixel_size_um;
        const double ox = std::max(0.0, std::min(ix1, c.box.xmax) - std::max(ix0, c.box.xmin));
        const double oy = std::max(0.0, std::min(iy1, c.box.ymax) - std::max(iy0, c.box.ymin));
        s.coverage = ox * oy / (c.box.width() * c.box.height());
    });
}

// ---------------------------------------------------------------------------
// Smoothed maps
// ---------------------------------------------------------------------------

MapRaster build_map_raster(const Context& c) {
    MapRaster m;
    const double min_n = std::max(1, c.in.min_molecules_per_cell);

    // Molecule-level bandwidth: one cell radius; nothing smaller can be
    // resolved by per-molecule quantities aggregated over cells.
    double h = 0.0;
    if (c.in.scale > 0) {
        h = c.in.scale;
        m.h_mol_source = "the cell scale (radius) of the run";
    } else {
        const double mm = std::max(3, c.in.min_molecules_per_cell > 0 ? c.in.min_molecules_per_cell : 30);
        h = std::sqrt(mm / (M_PI * std::max(1e-9, c.tissue_density)));
        m.h_mol_source = "the radius of a disc holding min_molecules_per_cell molecules at the median tissue density";
    }
    h = std::clamp(h, 0.5, 100.0);
    m.h_mol_data = h;

    // Cells used by the cell-level maps.
    for (int i = 0; i < c.cells.size(); ++i) {
        if (!(c.cells.n[i] >= min_n) || !std::isfinite(c.cells.x[i]) || !std::isfinite(c.cells.y[i])) continue;
        m.cell_x.push_back(c.cells.x[i]);
        m.cell_y.push_back(c.cells.y[i]);
        m.cell_index.push_back(i);
    }
    m.n_cells = static_cast<int>(m.cell_x.size());
    auto cell_h = [&](double tissue_area) {
        // Without cells (preview): one cell diameter.
        if (m.n_cells == 0 || !(tissue_area > 0)) return 2.0 * h;
        const double lambda = m.n_cells / tissue_area;
        return std::max(h, std::sqrt(kTargetCellNeff / (4.0 * M_PI * lambda)));
    };

    // Raster: the bounding box plus 3 bandwidths, so that no kernel mass
    // falls outside; pixel = h_mol / 2 (Nyquist for the Gaussian), coarser
    // only when the pixel budget requires it, and then h_mol = 2 px.
    const double margin = 3.0 * std::max(h, cell_h(c.tissue_area));
    BBox b{c.box.xmin - margin, c.box.ymin - margin, c.box.xmax + margin, c.box.ymax + margin};
    double p = h / 2.0;
    const double p_cap = std::sqrt(b.width() * b.height() / (c.st.map_max_mpx * 1e6));
    if (p_cap > p) {
        p = p_cap;
        h = 2.0 * p;
        m.capped = true;
    }
    m.h_mol = h;
    m.win = window_for_bbox(b, p);

    KernelEstimate e = kernel_estimate(m.win, c.d.x, c.d.y, nullptr, nullptr, h, true);
    m.mol_density = std::move(e.density);
    m.mol_n_eff = std::move(e.n_eff);
    if (c.molecule_weight != 1.0) {
        for (float& v : m.mol_density) v = static_cast<float>(v * c.molecule_weight);
        for (float& v : m.mol_n_eff) v = static_cast<float>(v * c.molecule_weight);
    }

    // Tissue: molecule density of at least 10% of its 90th percentile (over
    // pixels with any density) and enough molecules in the kernel.
    float dmax = 0.0f;
    for (float v : m.mol_density) dmax = std::max(dmax, v);
    std::vector<double> pos;
    const size_t step = std::max<size_t>(1, m.mol_density.size() / 2000000);
    for (size_t k = 0; k < m.mol_density.size(); k += step) {
        if (m.mol_density[k] > 1e-4f * dmax) pos.push_back(m.mol_density[k]);
    }
    m.tissue_threshold = pos.empty() ? 0.0 : 0.1 * finite_quantile(pos, 0.9);
    m.tissue.assign(m.mol_density.size(), 0);
    size_t n_tissue = 0;
    for (size_t k = 0; k < m.tissue.size(); ++k) {
        m.tissue[k] = m.mol_density[k] >= m.tissue_threshold && m.mol_n_eff[k] >= kMinMolNeff && m.mol_density[k] > 0;
        n_tissue += m.tissue[k];
    }
    m.tissue_area = n_tissue * p * p;

    // Cell-level bandwidth: n_eff = 4 pi h^2 lambda reaches kTargetCellNeff
    // at the mean cell density of the tissue.
    if (m.n_cells > 0) m.cell_lambda = m.n_cells / std::max(1e-9, m.tissue_area);
    m.h_cell = cell_h(m.tissue_area);
    return m;
}

// Prior-label statistics. `agree` and `labelled` (both optional) receive the
// per-molecule agreement (1/0) and the prior-labelled mask: the only users of
// the per-molecule result, so no separate n-sized vector is kept.
PriorStats prior_stats(const Context& c, std::vector<float>* agree, std::vector<uint8_t>* labelled) {
    PriorStats ps;
    const auto& pr = c.d.prior_segmentation;
    const std::int64_t n = c.d.n_molecules();
    if (static_cast<std::int64_t>(pr.size()) != n || !c.has_assignment) return ps;
    const auto& a = *c.in.assignment;
    std::unordered_map<long long, std::int64_t> pair_cnt;
    std::unordered_map<int, std::int64_t> prior_total;
    int max_prior = 0;
    for (std::size_t i = 0; i < pr.size(); ++i) {
        if (pr[i] <= 0) continue;
        max_prior = std::max(max_prior, pr[i]);
        prior_total[pr[i]]++;
        if (a[i] > 0) pair_cnt[(static_cast<long long>(pr[i]) << 32) | static_cast<unsigned>(a[i])]++;
    }
    if (prior_total.empty()) return ps;
    ps.present = true;
    // Prior labels are dense 1..max, so a vector is cheaper than a map here.
    std::vector<std::pair<std::int64_t, std::int64_t>> main_cell(static_cast<size_t>(max_prior) + 1,
                                                                 {0, 0});  // prior -> (cell, count)
    std::unordered_map<int, int> prior_parts;
    for (const auto& [key, k] : pair_cnt) {
        const std::int64_t p = static_cast<std::int64_t>(key >> 32);
        const std::int64_t cell = static_cast<std::int64_t>(key & 0xffffffff);
        auto& m = main_cell[static_cast<size_t>(p)];
        if (k > m.second || (k == m.second && cell < m.first)) m = {cell, k};
        if (k >= 0.2 * prior_total[p]) prior_parts[p]++;
    }
    ps.n_prior = static_cast<int>(prior_total.size());
    for (const auto& [p, k] : prior_parts) ps.n_split += k >= 2;
    if (agree) agree->assign(static_cast<std::size_t>(n), 0.0f);
    if (labelled) labelled->assign(static_cast<std::size_t>(n), 0);
    double s = 0;
    std::int64_t m = 0;
    for (std::size_t i = 0; i < pr.size(); ++i) {
        if (pr[i] <= 0) continue;
        const auto& mc = main_cell[static_cast<size_t>(pr[i])];
        const bool ok = a[i] > 0 && a[i] == mc.first;
        if (labelled) (*labelled)[i] = 1;
        if (agree) (*agree)[i] = ok ? 1.0f : 0.0f;
        s += ok;
        ++m;
    }
    ps.agreement = m > 0 ? s / m : NAN;
    return ps;
}

// One pass per molecule base fills the molecule map rasters of both reports
// (REPORT-2/REPORT-3): the "all molecules" pass carries the noise, confidence
// and mean-z channels, the "assigned" pass the assignment confidence and the
// K cluster shares, and the "prior" pass the prior agreement.
void build_molecule_maps(Context& c) {
    const MoleculeData& d = c.d;
    const MapRaster& mr = *c.mr;
    const std::size_t nm = static_cast<std::size_t>(d.n_molecules());
    {
        std::vector<std::vector<float>> weights;
        if (c.has_assignment) {
            const auto& a = *c.in.assignment;
            weights.emplace_back(nm);
            for (std::size_t i = 0; i < nm; ++i) weights.back()[i] = a[i] == 0 ? 1.0f : 0.0f;
            c.maps.ch_noise = static_cast<int>(weights.size()) - 1;
        }
        weights.emplace_back(nm);
        for (std::size_t i = 0; i < nm; ++i) weights.back()[i] = static_cast<float>(d.confidence[i]);
        c.maps.ch_confidence = static_cast<int>(weights.size()) - 1;
        if (d.is_3d()) {
            weights.emplace_back(nm);
            for (std::size_t i = 0; i < nm; ++i) weights.back()[i] = static_cast<float>(d.z[i]);
            c.maps.ch_z = static_cast<int>(weights.size()) - 1;
        }
        std::vector<const std::vector<float>*> channels;
        for (const auto& w : weights) channels.push_back(&w);
        SplatCounts counts;
        splat_rasters(mr.win, d.x, d.y, channels, nullptr, 0, true, nullptr, counts);
        BlurredCounts b = blur_splats(mr.win, std::move(counts), mr.h_mol, false);
        channels_to_ratio(b.channels, b.total);
        c.maps.all = std::move(b.channels);
    }
    if (!c.has_assignment) return;
    const auto& a = *c.in.assignment;
    {
        std::vector<uint8_t> assigned(nm);
        for (std::size_t i = 0; i < nm; ++i) assigned[i] = a[i] > 0;
        std::vector<std::vector<float>> weights;
        const std::vector<double>* ac = c.in.assignment_confidence;
        if (ac && ac->size() == nm) {
            weights.emplace_back(nm);
            for (std::size_t i = 0; i < nm; ++i) weights.back()[i] = static_cast<float>((*ac)[i]);
            c.maps.ch_assign_conf = static_cast<int>(weights.size()) - 1;
        }
        std::vector<int> labels;
        const std::vector<int>* label_ptr = nullptr;
        const int n_labels = c.has_clusters ? c.n_clusters : 0;
        if (n_labels > 0) {
            const auto& k_of = *c.in.molecule_clusters;
            labels.resize(nm);
            for (std::size_t i = 0; i < nm; ++i) labels[i] = k_of[i] - 1;  // < 0: no cluster
            label_ptr = &labels;
            c.maps.ch_cluster0 = static_cast<int>(weights.size());
        }
        std::vector<const std::vector<float>*> channels;
        for (const auto& w : weights) channels.push_back(&w);
        SplatCounts counts;
        splat_rasters(mr.win, d.x, d.y, channels, label_ptr, n_labels, true, &assigned, counts);
        BlurredCounts b = blur_splats(mr.win, std::move(counts), mr.h_mol, true);
        channels_to_ratio(b.channels, b.total);
        if (c.molecule_weight != 1.0) {
            for (float& v : b.n_eff) v = static_cast<float>(v * c.molecule_weight);
        }
        c.maps.assigned = std::move(b.channels);
        c.maps.assigned_n_eff = std::move(b.n_eff);
    }
    {
        std::vector<float> agree;
        std::vector<uint8_t> labelled;
        const PriorStats ps = prior_stats(c, &agree, &labelled);
        if (ps.present) {
            SplatCounts counts;
            splat_rasters(mr.win, d.x, d.y, {&agree}, nullptr, 0, true, &labelled, counts);
            BlurredCounts b = blur_splats(mr.win, std::move(counts), mr.h_mol, true);
            channels_to_ratio(b.channels, b.total);
            if (c.molecule_weight != 1.0) {
                for (float& v : b.n_eff) v = static_cast<float>(v * c.molecule_weight);
            }
            c.maps.prior = std::move(b.channels);
            c.maps.prior_n_eff = std::move(b.n_eff);
            c.maps.ch_agree = 0;
        }
        c.maps.prior_stats = ps;
    }
}

SupportLayer make_support_layer(const std::string& key, const std::string& label,
                                const std::vector<float>& n_eff, int width, int height) {
    SupportLayer s;
    s.key = key;
    s.label = label;
    for (float v : n_eff) s.nmax = std::max(s.nmax, static_cast<double>(v));
    s.index = Image8(width, height, 1, 0);
    const double scale = (kMapLevels - 1) / std::log10(1.0 + s.nmax);
    for (size_t k = 0; k < s.index.pixels.size() && k < n_eff.size(); ++k) {
        const double v = std::max(0.0f, n_eff[k]);
        s.index.pixels[k] = static_cast<uint8_t>(std::clamp(std::lround(std::log10(1.0 + v) * scale), 0L,
                                                            static_cast<long>(kMapLevels - 1)));
    }
    return s;
}

RasterWindow clamp_window(const RasterWindow& w, const BBox& b) {
    RasterWindow o = w;
    const double side_x = w.width * w.um_per_px, side_y = w.height * w.um_per_px;
    // A window larger than the data is centred on it; otherwise the window is
    // shifted inward just enough to stay inside, so the spot near the edge is
    // still in it.
    o.x0 = b.width() <= side_x ? b.xmin + 0.5 * (b.width() - side_x)
                               : std::clamp(w.x0, b.xmin, b.xmax - side_x);
    o.y0 = b.height() <= side_y ? b.ymin + 0.5 * (b.height() - side_y)
                                : std::clamp(w.y0, b.ymin, b.ymax - side_y);
    return o;
}

std::pair<double, double> map_range(const std::vector<float>& v, const std::vector<uint8_t>& state,
                                    std::pair<double, double> span) {
    std::vector<double> ok;
    const size_t step = std::max<size_t>(1, v.size() / 1000000);
    for (size_t k = 0; k < v.size(); k += step) {
        if ((k >= state.size() || state[k] == kMapOk) && std::isfinite(v[k])) ok.push_back(v[k]);
    }
    double lo = finite_quantile(ok, 0.02), hi = finite_quantile(ok, 0.98);
    if (!std::isfinite(lo)) { lo = 0; hi = 1; }
    if (std::isfinite(span.first)) lo = std::min(lo, span.first);
    if (std::isfinite(span.second)) hi = std::max(hi, span.second);
    if (!(hi > lo)) hi = lo + (lo == 0 ? 1 : std::abs(lo) * 0.1);
    return {lo, hi};
}

} // namespace report

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

std::vector<StainImageSpec> stain_specs_from_options(const PlottingOptions& opts) {
    std::vector<StainImageSpec> out;
    if (opts.images.empty()) return out;
    if (!(opts.image_pixel_size > 0.0)) {
        throw std::invalid_argument(
            "Stain images need a positive pixel size: set --image-pixel-size (or [plotting] image_pixel_size)");
    }
    for (const auto& [name, path] : opts.images) {
        StainImageSpec s;
        s.name = name;
        s.path = path;
        s.pixel_size_um = opts.image_pixel_size;
        s.origin_x_um = opts.image_origin_x;
        s.origin_y_um = opts.image_origin_y;
        out.push_back(s);
    }
    return out;
}

ReportOutputs generate_reports(const ReportInputs& inputs, bool with_segmentation_report) {
    if (!inputs.data) throw std::invalid_argument("generate_reports: molecule data is required");
    // Zero molecules leave the map channels unset (-1): there is no report to
    // draw, and indexing them would read the last element.
    if (inputs.data->n_molecules() == 0) {
        throw std::invalid_argument("generate_reports: the molecule data has no molecules");
    }
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    ReportOutputs out;
    report::Context c(inputs);
    const report::MapRaster mr = report::build_map_raster(c);
    c.mr = &mr;
    report::build_molecule_maps(c);

    auto insets = report::plan_dataset_insets(c, inputs.settings.n_dataset_insets);
    report::QcPlan plan;
    const bool qc = with_segmentation_report && c.has_assignment;
    if (qc) plan = report::plan_segmentation_report(c);

    // The outlines of the magnified windows only: the tabbed page has the
    // dataset insets (the gallery was folded away), its overview and maps draw
    // no outlines. A chunked run streams the sidecar files of its chunks; a
    // monolith passes `inputs.polygons`.
    std::vector<BBox> windows;
    windows.reserve(insets.size());
    for (const auto& in : insets) {
        windows.push_back(BBox{in.win.x0, in.win.y0, in.win.x1(), in.win.y1()});
    }
    if (inputs.polygon_loader) {
        PolygonCollection outlines;
        inputs.polygon_loader(windows, outlines);
        c.polys = make_polygon_set(outlines);
    }

    // A sampled chunked report draws every molecule of its inset windows,
    // streamed from its molecule table, although the maps and charts keep the
    // sample. The rows reach a little beyond each window (the disc radius), so
    // that a dot on the edge is drawn whole; the captions count the rows
    // inside the window itself.
    InsetMolecules inset_molecules;
    if (inputs.inset_molecule_loader && !windows.empty()) {
        std::vector<BBox> drawn;
        drawn.reserve(windows.size());
        for (std::size_t i = 0; i < windows.size(); ++i) {
            const double pad = (c.inset_radius + 1) * insets[i].win.um_per_px;
            drawn.push_back(BBox{windows[i].xmin - pad, windows[i].ymin - pad,
                                 windows[i].xmax + pad, windows[i].ymax + pad});
        }
        inputs.inset_molecule_loader(windows, drawn, inset_molecules);
        c.inset_molecules = &inset_molecules;
        const BBox inset_box = points_bbox(inset_molecules.x, inset_molecules.y);
        const double inset_area = std::max(1.0, inset_box.width()) *
                                  std::max(1.0, inset_box.height());
        c.inset_index = SpatialIndex(inset_molecules.x, inset_molecules.y,
                                     std::clamp(std::sqrt(inset_area / 40000.0), 5.0, 200.0));
        report::refresh_inset_details(c, insets);
    }

    if (!inputs.stains.empty()) {
        for (auto& in : insets) in.stain_window = c.add_stain_window(in.win);
        const auto ts = clock::now();
        report::load_stains(c);
        out.stain_seconds = std::chrono::duration<double>(clock::now() - ts).count();
        for (const auto& s : c.stains) {
            spdlog::info("Stain '{}': {}x{} px, {} page(s), {}-bit; covers {:.0f}% of the molecule bounding box",
                         s.spec.name, s.info.width, s.info.height, s.info.n_pages, s.info.bits_per_sample,
                         100.0 * s.coverage);
        }
    }

    auto ds = report::dataset_report_sections(c, insets);
    report::ReportSections seg;
    if (qc) seg = report::segmentation_report_sections(c, plan);
    ds.rows.insert(ds.rows.end(), seg.rows.begin(), seg.rows.end());
    ds.warnings.insert(ds.warnings.end(), seg.warnings.begin(), seg.warnings.end());

    struct Tab {
        std::string id, label, content;
        std::vector<std::pair<std::string, std::string>> links;
    };
    std::string stats = seg.distributions;
    std::vector<std::pair<std::string, std::string>> stats_links;
    if (!stats.empty()) stats_links.push_back({"qc-dist", "Distributions"});
    else if (!ds.confidence.empty()) {
        stats = report::section_start("qc-dist", "Distributions") +
                report::section_start("qc-conf", "Confidence", true) + ds.confidence + "</details></details>";
        stats_links.push_back({"qc-dist", "Distributions"});
    }
    if (!seg.convergence.empty()) stats_links.push_back({"qc-conv", "Convergence"});
    stats += seg.convergence + ds.artifacts;
    stats_links.push_back({"ds-artifacts", "Artifacts"});
    std::vector<Tab> tabs = {{"tab-stats", "Segmentation Statistics", stats, stats_links}};
    // A chunked/split run adds its own sections (the pieces/chunks schematic
    // and table) at the end of the Dataset Report tab.
    Tab dataset{"tab-dataset", "Dataset Report",
                ds.overview + ds.clusters + ds.genes + seg.manifold + inputs.extra_sections_html,
                {{"ds-overview", "Overview"}}};
    if (!ds.clusters.empty()) dataset.links.push_back({"ds-clusters", "Molecule clusters"});
    dataset.links.push_back({"ds-genes", "Genes and Gene maps"});
    if (!seg.manifold.empty()) dataset.links.push_back({"qc-manifold", "NCV manifold"});
    if (!inputs.extra_sections_html.empty()) dataset.links.push_back({"split", "Split run"});
    tabs.push_back(std::move(dataset));
    if (!seg.maps.empty()) tabs.push_back({"tab-qc", "QC maps", seg.maps, {{"qc-maps", "QC maps"}}});

    std::string h = report::page_head(c.run ? "Baysor run report" : "Baysor preview");
    // Both old summary anchors still resolve to the one merged Summary, which sits
    // under the title and the tabs and above the tab content.
    const std::string summary = "<div class=\"summary-wrap\"><span id=\"qc-summary\"></span>" +
        report::folded_summary("ds-summary", report::kv_table(ds.rows), ds.warnings) + "</div>";
    h += "<header class=\"top\"><b>Baysor " + std::string(c.run ? "run report" : "preview") +
         "</b> &middot; <a href=\"#ds-summary\">Summary</a><nav class=\"tabs\" role=\"tablist\" aria-label=\"Report tabs\">";
    for (size_t i = 0; i < tabs.size(); ++i) {
        const auto& t = tabs[i];
        h += "<a class=\"tab\" role=\"tab\" id=\"" + t.id + "-link\" href=\"#" + t.id +
             "\" aria-controls=\"" + t.id + "\" aria-selected=\"" + (i == 0 ? "true" : "false") + "\">" + t.label + "</a>";
    }
    h += "</nav>";
    for (size_t i = 0; i < tabs.size(); ++i) {
        const auto& t = tabs[i];
        h += "<nav class=\"section-links\" aria-label=\"Sections\" data-tab=\"" + t.id + "\"" + (i ? " hidden" : "") + ">";
        for (const auto& [id, label] : t.links) h += "<a href=\"#" + id + "\">" + label + "</a>";
        h += "</nav>";
    }
    h += "</header>" + summary + "<main>";
    for (size_t i = 0; i < tabs.size(); ++i) {
        const auto& t = tabs[i];
        h += "<div class=\"tabpanel\" role=\"tabpanel\" id=\"" + t.id + "\" aria-labelledby=\"" + t.id +
             "-link\"" + (i ? " hidden" : "") + ">" + t.content + "</div>";
    }
    h += "</main>" + report::page_tail();
    out.html = report::share_images(h);
    out.total_seconds = std::chrono::duration<double>(clock::now() - t0).count();
    return out;
}

} // namespace baysor
