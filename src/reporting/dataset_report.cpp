#include "report_internal.h"

#include "baysor/reporting/svg_charts.h"
#include "baysor/utils/thread_pool.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>

namespace baysor::report {

namespace {

// Tissue mask on 20 um bins (bins with at least 10% of the 90th percentile count).
struct TissueMask {
    Grid grid;
    std::vector<uint8_t> tissue;
};

TissueMask tissue_mask(const Context& c) {
    TissueMask m;
    m.grid = make_grid(c.box, 20.0);
    std::vector<double> cnt(m.grid.size(), 0.0);
    for (std::size_t i = 0; i < c.d.x.size(); ++i) {
        const std::int64_t k = m.grid.cell(c.d.x[i], c.d.y[i]);
        if (k >= 0) cnt[static_cast<size_t>(k)] += 1;
    }
    std::vector<double> nz;
    for (double v : cnt) if (v > 0) nz.push_back(v);
    const double thr = nz.empty() ? 1.0 : std::max(1.0, 0.1 * finite_quantile(nz, 0.9));
    m.tissue.resize(cnt.size());
    for (size_t k = 0; k < cnt.size(); ++k) m.tissue[k] = cnt[k] >= thr;
    return m;
}

struct Profile {
    std::vector<double> pos, density;
    double period = 0.0, strength = 0.0;
};

// Molecule density along one axis (per um^2 of tissue), plus the strongest
// autocorrelation peak of the detrended profile between 40 and 600 um.
Profile density_profile(const Context& c, const TissueMask& m, bool along_x) {
    Profile p;
    const double bin = 2.0;
    const double lo = along_x ? c.box.xmin : c.box.ymin;
    const double len = along_x ? c.box.width() : c.box.height();
    const int nb = std::max(1, static_cast<int>(len / bin) + 1);
    std::vector<double> cnt(nb, 0.0), area(nb, 0.0);
    for (std::size_t i = 0; i < c.d.x.size(); ++i) {
        const std::int64_t k = m.grid.cell(c.d.x[i], c.d.y[i]);
        if (k < 0 || !m.tissue[static_cast<size_t>(k)]) continue;
        const int b = std::clamp(static_cast<int>(((along_x ? c.d.x[i] : c.d.y[i]) - lo) / bin), 0, nb - 1);
        cnt[b] += 1;
    }
    // Tissue extent across the profile for every coarse row/column.
    const int ncoarse = along_x ? m.grid.nx : m.grid.ny;
    std::vector<double> coarse_area(ncoarse, 0.0);
    for (int k = 0; k < m.grid.size(); ++k) {
        if (!m.tissue[k]) continue;
        coarse_area[along_x ? k % m.grid.nx : k / m.grid.nx] += m.grid.bin;
    }
    for (int b = 0; b < nb; ++b) {
        const int cc = std::clamp(static_cast<int>((b + 0.5) * bin / m.grid.bin), 0, ncoarse - 1);
        area[b] = coarse_area[cc] * bin;
    }
    std::vector<double> dens(nb, std::numeric_limits<double>::quiet_NaN());
    for (int b = 0; b < nb; ++b) {
        if (area[b] > 0) dens[b] = c.molecule_weight * cnt[b] / area[b];
        p.pos.push_back(lo + (b + 0.5) * bin);
    }
    p.density = dens;

    // High-pass with a ~22 um moving average: tile seams are sharp (a few um),
    // tissue structures (villi, crypts, layers) are broad and get removed.
    const int half = 5;
    std::vector<double> res(nb, std::numeric_limits<double>::quiet_NaN());
    for (int b = 0; b < nb; ++b) {
        if (!std::isfinite(dens[b])) continue;
        double s = 0; int n = 0;
        for (int q = std::max(0, b - half); q <= std::min(nb - 1, b + half); ++q) {
            if (std::isfinite(dens[q])) { s += dens[q]; ++n; }
        }
        if (n > 0 && s > 0) res[b] = dens[b] / (s / n) - 1.0;
    }
    double var = 0; int nv = 0;
    for (double r : res) if (std::isfinite(r)) { var += r * r; ++nv; }
    if (nv < 50 || var <= 0) return p;
    var /= nv;
    // At least 4 periods must fit into the profile.
    const int lag_lo = static_cast<int>(40 / bin), lag_hi = std::min(static_cast<int>(600 / bin), nb / 4);
    for (int lag = lag_lo; lag <= lag_hi; ++lag) {
        double s = 0; int n = 0;
        for (int b = 0; b + lag < nb; ++b) {
            if (std::isfinite(res[b]) && std::isfinite(res[b + lag])) { s += res[b] * res[b + lag]; ++n; }
        }
        if (n < 30) continue;
        const double acf = s / n / var;
        if (acf > p.strength) { p.strength = acf; p.period = lag * bin; }
    }
    return p;
}

std::vector<double> box_blur(const std::vector<double>& v, int nx, int ny) {
    std::vector<double> out(v.size(), 0.0);
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            double s = 0; int n = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = x + dx, yy = y + dy;
                    if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;
                    s += v[yy * nx + xx]; ++n;
                }
            }
            out[y * nx + x] = s / n;
        }
    }
    return out;
}

// Encode an image in tiles of at most T pixels (the window of each tile in um).
std::vector<std::pair<RasterWindow, std::string>> image_tiles(const Image8& img, const RasterWindow& win, int T,
                                                              const std::function<std::string(const Image8&)>& enc) {
    const std::vector<TileRect> rects = tile_rects(img.width, img.height, T);
    std::vector<RasterWindow> wins;
    wins.reserve(rects.size());
    for (const TileRect& r : rects) {
        wins.push_back({win.x0 + r.x * win.um_per_px, win.y0 + r.y * win.um_per_px, win.um_per_px, r.w, r.h});
    }
    std::vector<std::pair<RasterWindow, std::string>> out(wins.size());
    parallel_for(0, static_cast<std::int64_t>(wins.size()), 1, [&](std::int64_t k) {
        const TileRect& r = rects[static_cast<size_t>(k)];
        const bool whole = r.w == img.width && r.h == img.height;
        out[static_cast<size_t>(k)] = {wins[static_cast<size_t>(k)], enc(whole ? img : crop_image(img, r.x, r.y, r.w, r.h))};
    });
    return out;
}

// Tissue mask on another raster: molecule density (bandwidth h) above the
// threshold of the main map raster. `counts` is the unblurred all-molecule
// count of that raster, which the gene-map pass splats anyway.
std::vector<uint8_t> tissue_on(const Context& c, const RasterWindow& win, double h, std::vector<float> counts) {
    if (win.width == c.mr->win.width && win.height == c.mr->win.height && std::abs(h - c.mr->h_mol) < 1e-9) {
        return c.mr->tissue;
    }
    SplatCounts splats;
    splats.total = std::move(counts);
    BlurredCounts b = blur_splats(win, std::move(splats), h, true);
    to_density(b.total, win);
    std::vector<uint8_t> t(b.total.size());
    for (size_t k = 0; k < t.size(); ++k) {
        // The threshold and the support are in real molecules; a sampled
        // chunked report holds sample rows.
        const double d = b.total[k] * c.molecule_weight;
        const double ne = b.n_eff[k] * c.molecule_weight;
        t[k] = d >= c.mr->tissue_threshold && d > 0 && ne >= kMinMolNeff;
    }
    return t;
}

} // namespace

std::string noise_model_chart(const Context& c) {
    if (!c.in.edge_lengths || !c.in.noise || c.in.edge_lengths->empty()) return "";
    const auto& el = *c.in.edge_lengths;
    const double x_max = finite_quantile(el, 0.99);
    if (!(x_max > 0)) return "";
    const int n_bins = 50;
    const double bw = x_max / n_bins;
    HistogramBins b;
    b.edges.resize(n_bins + 1);
    for (int i = 0; i <= n_bins; ++i) b.edges[i] = i * bw;
    b.counts.assign(n_bins, 0.0);
    // One pass: the bars are a density of the values < x_max (the clamped tail
    // is dropped), and the confidence sum sets the component weights.
    double total = 0;
    for (double v : el) if (v < x_max) { b.counts[std::min(n_bins - 1, static_cast<int>(v / bw))] += 1; total += 1; }
    for (double& v : b.counts) v /= std::max(1.0, total) * bw;
    double n1 = 0;
    for (double v : c.d.confidence) n1 += v;
    const double w1 = n1 / std::max<size_t>(1, c.d.confidence.size()), w2 = 1.0 - w1;
    auto pdf = [](double x, double mu, double s) {
        return s > 0 ? std::exp(-0.5 * (x - mu) * (x - mu) / (s * s)) / (s * std::sqrt(2 * M_PI)) : 0.0;
    };
    ChartLine sig{"Intracellular", "#59a14f", {}, {}}, noi{"Background", "#e15759", {}, {}};
    for (int i = 0; i <= 200; ++i) {
        const double x = x_max * i / 200.0;
        sig.x.push_back(x); sig.y.push_back(w1 * pdf(x, c.in.noise->signal_mu, c.in.noise->signal_sigma));
        noi.x.push_back(x); noi.y.push_back(w2 * pdf(x, c.in.noise->noise_mu, c.in.noise->noise_sigma));
    }
    ChartOptions o;
    o.title = "Noise model";
    o.x_label = "Distance to the " + std::to_string(c.in.confidence_nn_id) + "-th nearest molecule, µm";
    o.y_label = "Density";
    return svg_histogram(b, o, {sig, noi});
}

namespace {

/// The statistics the summary rows, the warnings and the artifacts share.
struct DatasetStats {
    double expected_noise = 0.0;
    std::int64_t n_min_noise = 0;
    int top_gene = 0;
    Profile px, py;
    std::map<double, int> zs;  ///< distinct z planes of a 3D run
    bool many = false;         ///< z is continuous (more than 64 distinct planes)
};

DatasetStats dataset_statistics(const Context& c, const TissueMask& tm) {
    const MoleculeData& d = c.d;
    const std::int64_t n = d.n_molecules();
    const int G = d.n_genes();
    DatasetStats s;
    double noise_sum = 0;
    for (double v : d.confidence) { noise_sum += 1.0 - v; s.n_min_noise += v < 0.01; }
    s.expected_noise = n > 0 ? noise_sum / n : 0.0;
    const std::vector<double>& gene_cnt = c.gene_total;
    for (int g = 1; g < G; ++g) if (gene_cnt[g] > gene_cnt[s.top_gene]) s.top_gene = g;
    s.px = density_profile(c, tm, true);
    s.py = density_profile(c, tm, false);
    // Distinct z planes (or "continuous"), shared by the summary row and the chart.
    if (d.is_3d()) {
        for (double z : d.z) { if (!s.many) { s.zs[z]++; if (s.zs.size() > 64) s.many = true; } }
    }
    return s;
}

std::vector<Warning> dataset_warnings(const Context& c, const DatasetStats& st) {
    const MoleculeData& d = c.d;
    const std::int64_t n = d.n_molecules();
    const int G = d.n_genes();
    const std::vector<double>& gene_cnt = c.gene_total;
    const int top_gene = st.top_gene;
    const double expected_noise = st.expected_noise;
    const Profile& px = st.px;
    const Profile& py = st.py;
    std::vector<Warning> warns;
    if (expected_noise > 0.5) warns.push_back({2, "Expected noise level is " + fmt("%.0f", 100 * expected_noise) + "% of molecules."});
    else if (expected_noise > 0.3) warns.push_back({1, "Expected noise level is " + fmt("%.0f", 100 * expected_noise) + "% of molecules."});
    if (G > 0 && n > 0 && gene_cnt[top_gene] > 0.25 * static_cast<double>(n)) {
        warns.push_back({1, "Gene <b>" + esc(d.gene_names[top_gene]) + "</b> makes up " +
                                fmt("%.0f", 100.0 * gene_cnt[top_gene] / n) +
                                "% of all molecules; consider excluding it if it is not informative."});
    }
    for (const Profile* p : {&px, &py}) {
        if (p->strength > 0.25) {
            warns.push_back({1, std::string("Periodic molecule density along ") + (p == &px ? "x" : "y") +
                                    " with a period of ~" + fmt("%.0f", p->period) + " µm (autocorrelation " +
                                    fmt("%.2f", p->strength) + "): possible tile / field-of-view seams. See "
                                    "<a href=\"#ds-artifacts\">Artifacts</a>."});
        }
    }
    for (const auto& s : c.stains) {
        if (s.coverage < 0.8) {
            warns.push_back({s.coverage < 0.2 ? 2 : 1,
                             "Stain <b>" + esc(s.spec.name) + "</b> covers only " + fmt("%.0f", 100 * s.coverage) +
                                 "% of the molecule bounding box: check the image pixel size and origin."});
        }
    }
    return warns;
}

void overview_layers(const Context& c, std::vector<OverviewLayer>& layers,
                     std::vector<std::pair<std::string, std::string>>& modes, std::string& legends) {
    const MoleculeData& d = c.d;
    const std::size_t nm = static_cast<std::size_t>(c.d.n_molecules());
    for (size_t i = 0; i < c.stains.size(); ++i) {
        OverviewLayer L;
        L.group = "bg";
        // The radio value is the stain's position, not its name: a stain may be
        // called "all" or "none", and two stains may share a name.
        L.key = stain_key(i);  // data-all marks the composite member
        L.extra_attrs = "data-all=\"1\"";
        L.css_class = "stain s" + std::to_string(i % 4);
        L.placement = c.stain_windows[c.stain_overview_window];
        L.uri = jpeg_data_uri(c.stains[i].gray[c.stain_overview_window]);
        layers.push_back(std::move(L));
    }
    if (c.has_ncv) {
        OverviewLayer L{"mol", "ncv", "", render_overview_tiles(c, c.ncv_rgb, nullptr, c.overview, c.overview_radius), {}, "mol"};
        layers.push_back(std::move(L));
        modes.push_back({"ncv", "NCV colour"});
    }
    if (c.has_clusters) {
        std::vector<uint8_t> inc(nm, 1);
        if (c.has_assignment) for (std::size_t i = 0; i < nm; ++i) inc[i] = (*c.in.assignment)[i] != 0;
        OverviewLayer L{"mol", "cluster", "", render_overview_tiles(c, c.cluster_rgb, &inc, c.overview, c.overview_radius), {}, "mol"};
        layers.push_back(std::move(L));
        modes.push_back({"cluster", "cluster"});
        legends += "<div class=\"legend\" data-g=\"mol\" data-k=\"cluster\"><span class=\"cap\">Clusters (assigned molecules):</span>" +
                   cluster_legend(c.n_clusters) + "</div>";
    }
    {
        // Smoothed maps on the map raster (kernel estimates, the Reports page "Maps").
        const MapRaster& mr = *c.mr;
        const int W = mr.win.width, H = mr.win.height;
        const int T = std::max(64, c.st.map_tile);
        const SupportLayer sup = make_support_layer("mol", "molecules in the kernel", mr.mol_n_eff, W, H);
        bool first_map = true;
        auto add_map = [&](const std::string& key, const std::string& label, const std::string& title,
                           const std::vector<float>& v, const std::vector<uint8_t>& state, double lo, double hi,
                           char pal, const std::string& unit) {
            MapLayer M;
            M.key = key;
            M.title = title;
            M.palette = pal;
            M.lo = lo;
            M.hi = hi;
            M.support = "mol";
            M.unit = unit;
            M.index = map_index_image(v, state, W, H, lo, hi);
            OverviewLayer L;
            L.group = "mol";
            L.key = key;
            L.css_class = "mol map";
            L.tiles = image_tiles(M.index, mr.win, T, [&](const Image8& im) { return map_uri(M, im); });
            L.meta = map_meta_html(M);
            if (first_map) {
                L.meta = map_palettes_script() + L.meta + support_meta_html(sup);
                first_map = false;
            }
            layers.push_back(std::move(L));
            modes.push_back({key, label});
        };
        std::vector<uint8_t> state(mr.size(), kMapOk);
        for (size_t k = 0; k < state.size(); ++k) if (!mr.tissue[k]) state[k] = kMapOut;
        // Density: shown wherever there are molecules, so sparse artifacts stay visible.
        std::vector<uint8_t> dstate(mr.size(), kMapOk);
        std::vector<float> tissue_d;
        for (size_t k = 0; k < dstate.size(); ++k) {
            if (mr.mol_density[k] < 0.05 * mr.tissue_threshold) dstate[k] = kMapOut;
            if (mr.tissue[k]) tissue_d.push_back(mr.mol_density[k]);
        }
        std::vector<double> td(tissue_d.begin(), tissue_d.end());
        double dhi = finite_quantile(td, 0.995);
        if (!(dhi > 0)) dhi = 1.0;
        add_map("density", "density", "Molecule density", mr.mol_density, dstate, 0.0, dhi, 'v', " molecules/µm²");
        legends += "<div class=\"legend\" data-g=\"mol\" data-k=\"density\"><span class=\"cap\">Molecule density, per µm² "
                   "(Gaussian kernel h = " + fmt("%.2f", mr.h_mol) + " µm):</span>" + svg_colorbar(0.0, dhi, false) + "</div>";
        add_map("confidence", "confidence", "Molecule confidence", c.maps.all[c.maps.ch_confidence], state, 0.0, 1.0, 'r', "");
        legends += "<div class=\"legend\" data-g=\"mol\" data-k=\"confidence\"><span class=\"cap\">Mean molecule confidence "
                   "(h = " + fmt("%.2f", mr.h_mol) + " µm; yellow = likely noise):</span>" + svg_colorbar(0.0, 1.0, true) + "</div>";
        if (d.is_3d()) {
            const std::vector<float>& zmap = c.maps.all[c.maps.ch_z];
            const auto r = map_range(zmap, state, {NAN, NAN});
            add_map("z", "mean z", "Mean z", zmap, state, r.first, r.second, 'v', "");
            legends += "<div class=\"legend\" data-g=\"mol\" data-k=\"z\"><span class=\"cap\">Mean z (h = " +
                       fmt("%.2f", mr.h_mol) + " µm):</span>" + svg_colorbar(r.first, r.second, false) + "</div>";
        }
        // Support image for the read-out (never shown).
        OverviewLayer S;
        S.css_class = "sup";
        S.extra_attrs = "data-sup=\"mol\"";
        S.tiles = image_tiles(sup.index, mr.win, T, [](const Image8& im) { return png_data_uri(im, 9); });
        layers.push_back(std::move(S));
    }
    modes.push_back({"none", "none"});
}

void dataset_summary_rows(const Context& c, const DatasetStats& st,
                          std::vector<std::pair<std::string, std::string>>& rows) {
    const MoleculeData& d = c.d;
    const std::int64_t n = d.n_molecules();
    const std::int64_t total_n = c.total_molecules > 0 ? c.total_molecules : n;
    const double weight = c.molecule_weight > 0 ? c.molecule_weight : 1.0;
    const int G = d.n_genes();
    const double expected_noise = st.expected_noise;
    const std::int64_t n_min_noise = st.n_min_noise;
    if (!c.in.input_path.empty()) rows.push_back({"Input", esc(c.in.input_path)});
    rows.push_back({"Molecules", format_number(total_n) + " (" + std::to_string(total_n) + ")"});
    if (weight != 1.0) {
        rows.push_back({"Report sample", format_number(static_cast<double>(n)) + " molecules, weighted to the full run ("
                                              + fmt("%.2f", weight) + " real molecules per row); the "
                                              "spatial views below show this sample"});
    }
    rows.push_back({"Genes", std::to_string(G)});
    rows.push_back({"Extent", fmt("%.0f", c.box.width()) + " × " + fmt("%.0f", c.box.height()) + " µm (x " +
                                  fmt("%.1f", c.box.xmin) + "…" + fmt("%.1f", c.box.xmax) + ", y " +
                                  fmt("%.1f", c.box.ymin) + "…" + fmt("%.1f", c.box.ymax) + ")"});
    rows.push_back({"Tissue area (20 µm bins with molecules)", fmt("%.3f", c.tissue_area / 1e6) + " mm²; median density " +
                                                                  fmt("%.2f", c.tissue_density) + " molecules/µm²"});
    if (d.is_3d()) {
        auto [zmn, zmx] = std::minmax_element(d.z.begin(), d.z.end());
        rows.push_back({"z", fmt("%.2f", *zmn) + "…" + fmt("%.2f", *zmx) +
                                 (st.many ? std::string(", continuous") : ", " + std::to_string(st.zs.size()) + " distinct values") +
                                 "; all 2D views project molecules onto x/y"});
    }
    rows.push_back({"Noise (molecule confidence model)", "expected " + fmt("%.1f", 100 * expected_noise) +
                                                         "% of molecules; confidence < 0.01: " +
                                                         fmt("%.1f", 100.0 * n_min_noise /
                                                                          static_cast<double>(std::max<std::int64_t>(1, n))) + "%"});
    if (c.has_assignment) {
        const int m = std::max(1, c.in.min_molecules_per_cell);
        int n_cells = 0;
        for (int i = 0; i < c.cells.size(); ++i) n_cells += c.cells.n[i] >= m;
        const int n_rows = c.cells.size();
        rows.push_back({"Cells", count_text(n_cells) + (n_cells == 1 ? " cell with ≥ " : " cells with ≥ ") + std::to_string(m) +
                                      " molecules (the cells of the warnings, QC maps and distributions)"});
        rows.push_back({"Cell statistics", count_text(n_rows) + " rows in <code>segmentation_cell_stats.csv</code>, " +
                                              "one per final cell: the " + count_text(n_rows - n_cells) +
                                              " smaller fragments with fewer than " + std::to_string(m) +
                                              " molecules included. The count matrix and the loom hold the same " +
                                              count_text(n_rows) + " cells."});
    }
    rows.push_back({"Overview", fmt("%.2f", c.overview.um_per_px) + " µm/px (" + std::to_string(c.overview.width) + " × " +
                                    std::to_string(c.overview.height) + " px)"});
    rows.push_back({"Insets", fmt("%.0f", c.inset_side) + " µm at " + fmt("%.3f", c.inset_side / c.st.inset_px) + " µm/px"});
    {
        const MapRaster& mr = *c.mr;
        rows.push_back({"Maps", "Gaussian kernels: h = " + fmt("%.2f", mr.h_mol) + " µm for molecule maps (" +
                                    (mr.capped ? "raised from " + fmt("%.2f", mr.h_mol_data) + " µm to 2 px by the pixel budget"
                                               : mr.h_mol_source) +
                                    "), h = " + fmt("%.2f", mr.h_cell) + " µm for cell-scale maps; " +
                                    fmt("%.2f", mr.win.um_per_px) + " µm/px (" + std::to_string(mr.win.width) + " × " +
                                    std::to_string(mr.win.height) + " px)"});
    }
    for (const auto& s : c.stains) {
        rows.push_back({"Stain " + s.spec.name, esc(s.spec.path) + "<br>" + std::to_string(s.info.width) + " × " +
                                                    std::to_string(s.info.height) + " px, " + std::to_string(s.info.n_pages) +
                                                    " page(s) max-projected, " + std::to_string(s.info.bits_per_sample) +
                                                    "-bit, " + fmt("%.4g", s.spec.pixel_size_um) + " µm/px, origin (" +
                                                    fmt("%.2f", s.spec.origin_x_um) + ", " + fmt("%.2f", s.spec.origin_y_um) +
                                                    ") µm; covers " + fmt("%.0f", 100 * s.coverage) + "% of the data"});
    }
    if (!c.in.command.empty()) rows.push_back({"Command", "<code>" + esc(c.in.command) + "</code>"});
}

std::string overview_section(const Context& c, const std::vector<Inset>& insets) {
    const MoleculeData& d = c.d;
    std::vector<OverviewLayer> layers;
    std::vector<std::pair<std::string, std::string>> modes;
    std::string legends;
    overview_layers(c, layers, modes, legends);
    std::string h;
    // Overview: one figure block, so that its control row sticks only while the
    // overview is on screen (see the .fig rule of the report CSS).
    h += section_start("ds-overview", "Overview");
    std::string overview_fig;
    {
        std::string ctl = "<div class=\"ctl\" data-scope=\"#ds-ov, #ds-ov-leg\"><div class=\"grp\"><span>Layer:</span>";
        for (size_t i = 0; i < modes.size(); ++i) {
            ctl += "<label><input type=\"radio\" name=\"ov-mol\" data-g=\"mol\" value=\"" + modes[i].first + "\"" +
                   (i == 0 ? " checked" : "") + "> " + esc(modes[i].second) + "</label>";
        }
        ctl += "<label>opacity <input type=\"range\" data-op=\"mol\" min=\"0\" max=\"100\" value=\"100\" style=\"width:80px\"></label></div>";
        if (!c.stains.empty()) {
            ctl += "<div class=\"grp\"><span>Stain:</span><label><input type=\"radio\" name=\"ov-bg\" data-g=\"bg\" value=\"none\" checked> none</label>";
            for (size_t i = 0; i < c.stains.size(); ++i) {
                ctl += "<label><input type=\"radio\" name=\"ov-bg\" data-g=\"bg\" value=\"" + stain_key(i) + "\"> " +
                       esc(c.stains[i].spec.name) + "</label>";
            }
            if (c.stains.size() > 1) ctl += "<label><input type=\"radio\" name=\"ov-bg\" data-g=\"bg\" value=\"all\"> all</label>";
            ctl += "</div>";
        }
        if (!insets.empty()) ctl += "<div class=\"grp\"><label><input type=\"checkbox\" data-g=\"boxes\" checked> inset boxes</label></div>";
        {
            // A sampled chunked report has only its inset windows' outlines;
            // the whole-tissue overview must not show them as if complete.
            bool outlines_on = false;
            if (!c.in.polygon_loader &&
                outline_layer_state(c.polys, c.overview, outlines_on)) {
                ctl += outline_toggle(outlines_on);
            }
        }
        ctl += "</div>";
        overview_fig = ctl;
    }
    {
        const int vh = std::clamp(static_cast<int>(1100.0 * c.overview.height / std::max(1, c.overview.width)), 420, 1000);
        overview_fig += overview_viewer(c, "ds-ov", c.overview, layers, insets, "ds-inset-", vh);
    }
    overview_fig += "<div id=\"ds-ov-leg\">" + legends + "</div>";
    // The first molecule layer decides what a dot means: NCV colours, molecule
    // clusters, or the smoothed density when neither is available.
    const std::string dot_text = c.has_ncv
        ? "Each dot is one molecule, coloured by the gene composition of its neighbourhood, not by cell type."
        : c.has_clusters
            ? "Each dot is one molecule, coloured by its molecule cluster (grey: noise or unclustered molecules), "
              "not by cell type."
            : "Each dot is one molecule; the first layer is the smoothed molecule density.";
    const std::string colour_note = c.has_ncv
        ? "NCV colour = the gene composition of the neighbourhood, so similar colours mean a similar local "
          "composition."
        : c.has_clusters
            ? "Cluster colour = the molecule cluster, so similar colours mean molecules of one cluster."
            : "The density layer is a Gaussian-kernel estimate of the molecules per µm² (see Maps).";
    h += figure_block(
        "ds-overview",
        dot_text + " Look for smooth, coherent colour regions and for molecules that ignore the tissue. Regular "
        "stripes, or a stain that does not line up with the molecules, mean tile seams or a wrong stain pixel "
        "size or origin.",
        overview_fig,
        colour_note + " The red numbered boxes mark the insets below. Orientation: image convention, y grows "
        "downwards; 3D data is projected onto x/y.",
        "drag to pan, scroll or pinch to zoom, double-tap to reset; tap or hover a layer for its value; click a "
        "red box to jump to its inset.");

    // Insets.
    h += section_start("ds-insets", "Insets", true);
    {
        std::vector<std::pair<std::string, std::string>> mm;
        if (c.has_ncv) mm.push_back({"ncv", "NCV colour"});
        if (c.has_clusters) mm.push_back({"cluster", c.has_assignment ? "cluster (noise grey)" : "cluster"});
        if (mm.empty()) mm.push_back({"plain", "molecules"});
        std::string insets_fig = layer_controls(c, "#ds-insets-g, #lightbox", "dsi", mm, !c.polys.empty());
        insets_fig += "<div id=\"ds-insets-g\">" + inset_gallery(c, insets, "ds-inset-") + "</div>";
        const std::string good = c.has_assignment
            ? "Molecules should form groups that stay inside their outlines, with noise molecules grey."
            : "Molecules of one tissue type should form visible, coherent groups.";
        const std::string bad = c.has_assignment
            ? "Outlines that cut through a group, or most molecules outside every cell, mean the scale is wrong."
            : "Groups that blur into each other, or colours that look random, mean the colours or the windows "
              "need a closer look.";
        std::string note =
            "Windows cover the different tissue compositions: the overview windows are grouped by their molecule "
            "composition (NCV colours" + std::string(c.has_ncv ? "" : " unavailable: clusters or genes") +
            ") and position, and the most typical window of each group is shown, largest groups first";
        if (!c.polys.empty()) {
            note += ". Lines are the Baysor cell outlines" +
                    std::string(d.is_3d() ? "; for 3D data they are computed from the molecules projected onto x/y "
                                            "as in a 2D run" : "");
        }
        if (c.inset_molecules) {
            note += ". This report's molecules are a sample (see <i>Split run</i>), but every inset streams its "
                    "own window again and draws every molecule inside it; at most " +
                    count_text(kInsetWindowMoleculeCap) +
                    " molecules per window are drawn and a denser window says how many it shows";
        }
        h += figure_block(
            "ds-insets",
            "Each inset is a full-resolution crop of one tissue type, from the molecules to the cell outlines. " +
                good + " " + bad,
            insets_fig,
            note + ".",
            "click an inset to open it in a zoomable view; the row above switches molecules and stains.");
    }

    h += "</details></details>";  // Insets, Overview
    return h;
}

std::string artifacts_section(const Context& c, const DatasetStats& st) {
    const MoleculeData& d = c.d;
    const Profile& px = st.px;
    const Profile& py = st.py;
    const std::map<double, int>& zs = st.zs;
    const bool many = st.many;
    std::string h = section_start("ds-artifacts", "Artifacts");
    // Each set of charts answers one question and gets one block.
    {
        std::string prof = "<div class=\"grid\" style=\"--min:460px\">";
        for (const Profile* p : {&px, &py}) {
            ChartOptions o;
            o.width = 520;
            o.title = std::string("Density along ") + (p == &px ? "x" : "y");
            if (p->strength > 0.1) o.title += " (period ~" + fmt("%.0f", p->period) + " µm, acf " + fmt("%.2f", p->strength) + ")";
            o.x_label = p == &px ? "x, µm" : "y, µm";
            o.y_label = "molecules / µm²";
            // Tooltip and x zoom are useful here: a seam is a narrow feature of
            // the profile and the value at a position is the diagnosis.
            o.interactive = true;
            prof += "<div class=\"card\">" + svg_line_chart({{"", "#4e79a7", p->pos, p->density}}, o) + "</div>";
        }
        prof += "</div>";
        h += figure_block(
            "ds-density-profiles",
            "Each line is the molecule density along one axis, in 2 µm bins per µm² of tissue. A smooth slope "
            "follows the tissue, while a dip or peak that repeats at a fixed distance is a seam. If the title "
            "reports a period, check the tiles or fields of view at that spacing before trusting the run.",
            prof,
            "The report high-passes each profile (22 µm window, which removes broad tissue structure such as "
            "villi or layers) and warns when the autocorrelation has a peak above 0.25 at a period of 40–600 µm. " +
                std::string(d.is_3d() ? "The density, confidence and mean-z layers" : "The density and confidence layers") +
                " of the overview show the same in 2D.",
            "hover or tap a profile for the density at a position; drag or pinch to zoom the x axis.");
    }
    if (d.is_3d()) {
        ChartOptions o;
        o.width = 520;
        o.title = "z distribution";
        o.x_label = "z";
        o.y_label = "molecules";
        std::string zfig;
        if (!many) {
            std::vector<std::string> cats;
            BarStack bs{"molecules", "#4e79a7", {}};
            for (const auto& [z, k] : zs) { cats.push_back(format_number(z)); bs.values.push_back(k); }
            o.title = "Molecules per z plane";
            zfig = "<div class=\"card\">" + svg_stacked_bars(cats, {bs}, o) + "</div>";
        } else {
            zfig = "<div class=\"card\">" + svg_histogram(histogram_bins(d.z, 50, 0, 0, 1.0), o) + "</div>";
        }
        h += figure_block(
            "ds-z",
            "Each bar is the number of molecules in one z plane, or in one bin of z when z is continuous. Every "
            "plane should carry a similar count. One plane far above or below the others means a tilted, folded or "
            "unevenly cut section.",
            zfig,
            "All 2D views of the reports project the molecules onto x/y.");
    }
    h += "</details>";
    return h;
}

std::string preview_confidence_section(const Context& c) {
    const MoleculeData& d = c.d;
    std::string h;
    if (!c.has_assignment) {
        const std::string nc = noise_model_chart(c);
        if (!nc.empty()) {
            h += figure_block(
                "ds-noise-model",
                "Bars are the measured distances from each molecule to its k-th nearest neighbour; the curves are "
                "the fitted intracellular and background parts. Two clearly separated humps mean the model can tell "
                "cells from background. Overlapping curves, or curves that miss the bars, mean it cannot, so the "
                "confidences are unreliable.",
                "<div class=\"card\">" + nc + "</div>",
                "Molecules in cells have short distances to their k-th neighbour, background molecules long ones. "
                "Confidence = probability of the intracellular component; this fit sets the noise level and the "
                "confidence layer of the overview.");
        }
        ChartOptions o;
        o.width = 520;
        o.title = "Molecule confidence";
        o.x_label = "confidence";
        o.y_label = "molecules";
        o.log_y = true;
        h += figure_block(
            "ds-mol-conf-hist",
            "Each bar counts molecules with that confidence in the noise model; the y axis is logarithmic. Most "
            "molecules should sit near 1. A large mass at low confidence means much of the data is treated as "
            "background, so check the scale and the fit.",
            "<div class=\"card\">" + svg_histogram(histogram_bins(d.confidence, 40, 0.0, 1.0), o) + "</div>",
            "Confidence is the noise-model probability of the intracellular component.");
    }

    return h;
}

/// The raster the gene-map and cluster-map figures share: the window, the
/// cluster bandwidth and the tissue mask of that window.
struct GeneMapRaster {
    RasterWindow win;
    double h_cluster = 0.0;
    std::vector<uint8_t> tissue;
};

std::string gene_maps_figure(const Context& c, GeneMapRaster* shared) {
    const MoleculeData& d = c.d;
    const std::int64_t n = d.n_molecules();
    const std::size_t nm = static_cast<std::size_t>(n);
    const double weight = c.molecule_weight > 0 ? c.molecule_weight : 1.0;
    const int G = d.n_genes();
    const double area = c.box.width() * c.box.height();
    const std::vector<double>& gene_cnt = c.gene_total;
    std::string h;
    // Gene maps.
    {
        const double bin = std::max(4.0, std::sqrt(area / 40000.0));
        const Grid g = make_grid(c.box, bin);
        std::vector<double> total(g.size(), 0.0);
        for (std::size_t i = 0; i < nm; ++i) {
            const std::int64_t k = g.cell(d.x[i], d.y[i]);
            if (k >= 0) total[static_cast<std::size_t>(k)] += 1;
        }
        // Only the genes above min_count are scored; a bin-per-gene raster for
        // the others would be allocated and never read.
        const double min_count = std::max(100.0, static_cast<double>(n) / 5000.0);
        std::vector<std::vector<float>> counts(G);
        for (int gi = 0; gi < G; ++gi) if (gene_cnt[gi] >= min_count) counts[gi].assign(g.size(), 0.0f);
        for (std::size_t i = 0; i < nm; ++i) {
            const int gi = d.gene[i] - 1;
            if (gi < 0 || gi >= G || counts[gi].empty()) continue;
            const std::int64_t k = g.cell(d.x[i], d.y[i]);
            if (k >= 0) counts[gi][static_cast<std::size_t>(k)] += 1;
        }
        // Rank genes by spatial structure beyond Poisson noise: chi-square of
        // the gene counts against the total density on bins of >= 16 um minus
        // its expectation under spatial randomness (the degrees of freedom).
        // Unlike a per-molecule effect size, this favours abundant genes that
        // outline tissue architecture over rare genes in a few hotspots.
        const int agg = std::max(1, static_cast<int>(std::ceil(16.0 / bin)));
        const int cnx = (g.nx + agg - 1) / agg, cny = (g.ny + agg - 1) / agg;
        auto coarse = [&](std::int64_t k) { return (k / g.nx / agg) * cnx + (k % g.nx) / agg; };
        std::vector<double> ctotal(static_cast<size_t>(cnx) * cny, 0.0);
        for (int k = 0; k < g.size(); ++k) ctotal[coarse(k)] += total[k];
        int df = -1;
        for (double t : ctotal) df += t > 0;
        std::vector<std::pair<double, int>> score;
        for (int gi = 0; gi < G; ++gi) {
            if (counts[gi].empty() || df < 1) continue;
            std::vector<double> cg(ctotal.size(), 0.0);
            for (int k = 0; k < g.size(); ++k) cg[coarse(k)] += counts[gi][k];
            double chi = 0;
            for (size_t k = 0; k < ctotal.size(); ++k) {
                if (ctotal[k] <= 0) continue;
                const double e = gene_cnt[gi] * ctotal[k] / static_cast<double>(n);
                chi += (cg[k] - e) * (cg[k] - e) / e;
            }
            if ((chi - df) / std::sqrt(2.0 * df) <= 10.0) continue;
            score.push_back({-(chi - df), gi});
        }
        std::sort(score.begin(), score.end());
        std::vector<int> chosen;
        std::vector<std::vector<double>> maps;
        for (const auto& [sc, gi] : score) {
            if (static_cast<int>(chosen.size()) >= c.st.n_gene_maps) break;
            std::vector<double> m(counts[gi].begin(), counts[gi].end());
            m = box_blur(m, g.nx, g.ny);
            bool dup = false;
            for (const auto& o : maps) {
                double sa = 0, sb = 0, sab = 0, saa = 0, sbb = 0; int nn = 0;
                for (int k = 0; k < g.size(); ++k) {
                    if (total[k] <= 0) continue;
                    sa += m[k]; sb += o[k]; sab += m[k] * o[k]; saa += m[k] * m[k]; sbb += o[k] * o[k]; ++nn;
                }
                const double cov = sab / nn - sa / nn * sb / nn;
                const double va = saa / nn - sa / nn * sa / nn, vb = sbb / nn - sb / nn * sb / nn;
                if (va > 0 && vb > 0 && cov / std::sqrt(va * vb) > 0.85) { dup = true; break; }
            }
            if (dup) continue;
            chosen.push_back(gi);
            maps.push_back(std::move(m));
        }
        // Kernel density maps of the chosen genes on a raster of at most
        // small_map_max_mpx: bandwidth h_cell (a few cells), since genes are expressed
        // per cell and single-cell resolution makes rare genes a set of dots.
        const MapRaster& mr = *c.mr;
        BBox gb{mr.win.x0, mr.win.y0, mr.win.x1(), mr.win.y1()};
        const double pg = std::max(mr.win.um_per_px, std::sqrt(gb.width() * gb.height() / (c.st.small_map_max_mpx * 1e6)));
        const RasterWindow gw = window_for_bbox(gb, pg);
        const double hg = std::max(mr.h_cell, 2.0 * pg);
        const double hc = std::max(mr.h_mol, 2.0 * pg);
        // One pass fills the chosen genes' rasters and the all-molecule count
        // the tissue mask blurs at its own bandwidth.
        std::vector<int> slot(G, -1);
        for (size_t q = 0; q < chosen.size(); ++q) slot[static_cast<size_t>(chosen[q])] = static_cast<int>(q);
        SplatCounts gene_counts;
        splat_rasters(gw, d.x, d.y, 0, static_cast<int>(chosen.size()), [&](std::size_t i, float*) {
            const int gi = d.gene[i] - 1;
            return (gi >= 0 && gi < G) ? slot[static_cast<std::size_t>(gi)] : -1;
        }, gene_counts);
        const std::vector<uint8_t> tissue_g = tissue_on(c, gw, hc, gene_counts.total);
        BlurredCounts gene_maps = blur_splats(gw, std::move(gene_counts), hg, false);
        for (auto& ch : gene_maps.channels) {
            to_density(ch, gw);
            if (weight != 1.0) for (float& v : ch) v = static_cast<float>(v * weight);
        }
        std::vector<MapLayer> glayers(chosen.size());
        parallel_for(0, static_cast<std::int64_t>(chosen.size()), 1, [&](std::int64_t qi) {
            const int gi = chosen[static_cast<size_t>(qi)];
            const std::vector<float>& density = gene_maps.channels[static_cast<size_t>(qi)];
            std::vector<uint8_t> st(density.size(), kMapOk);
            std::vector<double> vals;
            for (size_t k = 0; k < st.size(); ++k) {
                if (!tissue_g[k]) st[k] = kMapOut;
                else vals.push_back(density[k]);
            }
            double hi = finite_quantile(vals, 0.995);
            if (!(hi > 0)) hi = 1.0;
            MapLayer& L = glayers[static_cast<size_t>(qi)];
            L.key = "g" + std::to_string(qi);
            L.title = d.gene_names[gi];
            L.caption = format_number(gene_cnt[gi] * weight) + " molecules (" +
                        fmt("%.1f", 100.0 * gene_cnt[gi] / static_cast<double>(n)) +
                        "% of all); colour 0 to the 99.5th percentile in tissue.";
            L.index = map_index_image(density, st, gw.width, gw.height, 0.0, hi);
            L.palette = 'v';
            L.lo = 0.0;
            L.hi = hi;
            L.unit = " molecules/µm²";
            L.legend = svg_colorbar(0.0, hi, false);
        });
        h += figure_block(
            "ds-gene-maps",
            "Each map is the smoothed density of one gene, switched by the chips or the thumbnails. A good map "
            "follows the tissue architecture and agrees with the overview. Dots or empty holes mean the gene is too "
            "sparse for this bandwidth; straight edges mean tiles or bins.",
            map_viewer("ds-genev", gw, glayers, {}, c.st.map_tile,
                       c.outlines()),
            "Genes are ranked by the chi-square of their counts in ≥ 16 µm bins against the total molecule "
            "density, minus its Poisson expectation; genes whose map correlates above 0.85 with one already shown "
            "are skipped. Gaussian kernel density, h = " + fmt("%.2f", hg) + " µm, " + fmt("%.2f", pg) +
                " µm/px; colour 0 to the 99.5th percentile in tissue, transparent outside tissue.",
            "tap a thumbnail to switch the gene; tap or hover the map for the density.");

        if (shared) {
            shared->win = gw;
            shared->h_cluster = hc;
            shared->tissue = tissue_g;
        }
    }
    return h;
}

std::string cluster_maps_section(const Context& c, const GeneMapRaster& gm) {
    const MoleculeData& d = c.d;
    const std::int64_t n = d.n_molecules();
    const std::size_t nm = static_cast<std::size_t>(n);
    const RasterWindow& gw = gm.win;
    const double hc = gm.h_cluster;
    const std::vector<uint8_t>& tissue_g = gm.tissue;
    std::string h;
    if (c.has_clusters) {
            h += section_start("ds-clusters", "Molecule clusters");
            std::vector<double> ccount(c.n_clusters + 1, 0.0);
            for (std::size_t i = 0; i < nm; ++i) {
                const int k = (*c.in.molecule_clusters)[i];
                if (k >= 1 && k <= c.n_clusters) ccount[k] += 1;
            }
            SplatCounts cluster_counts;
            splat_rasters(gw, d.x, d.y, 0, c.n_clusters, [&](std::size_t i, float*) {
                if (c.has_assignment && (*c.in.assignment)[i] == 0) return -2;
                return (*c.in.molecule_clusters)[i] - 1;
            }, cluster_counts);
            BlurredCounts cluster_maps = blur_splats(gw, std::move(cluster_counts), hc, true);
            channels_to_ratio(cluster_maps.channels, cluster_maps.total);
            std::vector<MapLayer> clayers(c.n_clusters);
            parallel_for(0, c.n_clusters, 1, [&](std::int64_t ki) {
                const int k = static_cast<int>(ki) + 1;
                const std::vector<float>& share = cluster_maps.channels[static_cast<size_t>(ki)];
                std::vector<uint8_t> st(share.size(), kMapOk);
                for (size_t px = 0; px < st.size(); ++px) {
                    if (!tissue_g[px]) st[px] = kMapOut;
                    else if (cluster_maps.n_eff[px] < kMinMolNeff) st[px] = kMapLow;
                }
                MapLayer& L = clayers[static_cast<size_t>(ki)];
                L.key = "c" + std::to_string(k);
                L.title = "Cluster " + std::to_string(k);
                L.caption = fmt("%.1f", 100.0 * ccount[k] / static_cast<double>(n)) + "% of molecules.";
                L.index = map_index_image(share, st, gw.width, gw.height, 0.0, 1.0);
                L.palette = 'v';
                L.lo = 0.0;
                L.hi = 1.0;
                L.legend = "<span class=\"sw\" style=\"background:" + to_hex(categorical_color(k - 1)) + "\"></span>" +
                           svg_colorbar(0.0, 1.0, false);
            });
            h += figure_block(
                "ds-cluster-maps",
                "Each map is the share of one molecule cluster among the assigned molecules, yellow where that "
                "cluster dominates. Clusters should form contiguous regions about a cell wide or larger. A speckled "
                "mix means noisy clustering; a cluster that follows only tissue edges is an artifact.",
                map_viewer("ds-clusterv", gw, clayers, {}, c.st.map_tile,
                           c.outlines()),
                "Kernel share, h = " + fmt("%.2f", hc) + " µm; grey means fewer than " +
                    fmt("%.0f", kMinMolNeff) + " assigned molecules in the kernel. The <a href=\"#qc-maps\">QC maps</a> "
                    "tab's Dominant cluster map shows the winning cluster at each spot instead.",
                "tap a thumbnail to switch the cluster; tap or hover the map for the share.");
        }
    if (!h.empty()) h += "</details>";
    return h;
}

std::string genes_section(const Context& c, const std::string& gene_maps) {
    const MoleculeData& d = c.d;
    const std::int64_t n = d.n_molecules();
    const std::size_t nm = static_cast<std::size_t>(n);
    const double weight = c.molecule_weight > 0 ? c.molecule_weight : 1.0;
    const int G = d.n_genes();
    const std::vector<double>& gene_cnt = c.gene_total;
    // Keep the old Genes anchor inside the combined section.
    std::string h = section_start("ds-genes", "Genes and Gene maps") + "<div id=\"ds-structure\">";
    // Gene structure: each card answers its own question and gets its own block.
    {
        std::vector<std::string> cats;
        BarStack real{"confidence ≥ 0.5", "#4e79a7", {}}, noise{"confidence < 0.5", "#f28e2b", {}};
        std::vector<double> rc(G, 0.0), nc(G, 0.0);
        for (std::size_t i = 0; i < nm; ++i) {
            const int gi = d.gene[i] - 1;
            if (gi < 0 || gi >= G) continue;
            (d.confidence[i] >= 0.5 ? rc : nc)[gi] += 1;
        }
        std::vector<int> order(G);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return gene_cnt[a] > gene_cnt[b]; });
        const int shown = std::min(G, 60);
        for (int r = 0; r < shown; ++r) {
            cats.push_back(d.gene_names[order[r]]);
            real.values.push_back(rc[order[r]] * weight);
            noise.values.push_back(nc[order[r]] * weight);
        }
        ChartOptions o;
        o.width = 760;
        o.height = 300;
        o.title = shown < G ? "Most frequent " + std::to_string(shown) + " of " + std::to_string(G) + " genes" : "Gene frequency";
        o.y_label = "molecules";
        h += figure_block(
            "ds-gene-frequency",
            "Each bar is one gene, split into molecules with confidence ≥ 0.5 (blue) and below (orange). Most of a "
            "well-behaved gene's bar should be blue, that is, inside cells. A mostly orange bar means the gene is "
            "dominated by noise; one very tall bar means it dominates the panel.",
            "<div class=\"card\">" + svg_stacked_bars(cats, {real, noise}, o) + "</div>",
            "The 60 most frequent genes are shown; confidence ≥ 0.5 is the noise-model probability of the "
            "intracellular component.");
    }
    h += gene_maps;
    if (c.in.gene_structure && !c.in.gene_structure->x.empty()) {
        const auto& gs = *c.in.gene_structure;
        ChartOptions o;
        o.width = 620;
        o.height = 560;
        o.title = "Gene structure (UMAP of spatial co-occurrence)";
        h += figure_block(
            "ds-gene-structure",
            "Each dot is a gene, placed so that genes found in the same places lie close together; marker size is "
            "the log molecule count. Groups of dots are genes that occur together. A gene far from every group "
            "carries a spatial signal of its own.",
            "<div class=\"card\">" + svg_labeled_scatter(gs.x, gs.y, gs.marker_sizes, gs.gene_names, o) + "</div>");
    }
    h += "</div></details>";
    return h;
}

} // namespace

ReportSections dataset_report_sections(Context& c, const std::vector<Inset>& insets) {
    ReportSections out;
    const TissueMask tm = tissue_mask(c);
    const DatasetStats st = dataset_statistics(c, tm);
    out.warnings = dataset_warnings(c, st);
    dataset_summary_rows(c, st, out.rows);
    out.overview = overview_section(c, insets);
    out.artifacts = artifacts_section(c, st);
    out.confidence = preview_confidence_section(c);
    GeneMapRaster gm;
    const std::string gene_maps = gene_maps_figure(c, &gm);
    out.clusters = cluster_maps_section(c, gm);
    out.genes = genes_section(c, gene_maps);
    return out;
}

} // namespace baysor::report
