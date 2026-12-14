#include "report_internal.h"
#include "baysor/utils/docs_links.h"

#include "baysor/reporting/svg_charts.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <unordered_map>

namespace baysor::report {

namespace {

// Drift sentence of the convergence note. format_cell_drift() in the
// processing layer gives the CLI a plain-text URL; a report links the
// documentation instead of printing it.
std::string drift_note(const BmmStabilityStats& s) {
    if (!s.has_drift()) return {};
    const std::string amount = "changed by " + fmt("%.1f", 100.0 * s.cell_drift) + "% over the last " +
                               std::to_string(s.drift_iters) + " iterations (" +
                               std::to_string(s.n_cells_end) + " cells)";
    if (s.cell_drift <= 0.02) return "The cell count is stable: " + amount + ". ";
    return "The cell count is still drifting: " + amount + ". This is normal for Baysor's stochastic "
           "optimisation; more iterations change the result but are not expected to improve it (see <a href=\"" +
           docs_url("run", "choosing-iters") +
           "\" target=\"_blank\" rel=\"noopener\">choosing the number of iterations</a>). ";
}

} // namespace

namespace {

/// The summary numbers the warnings, the rows, the distributions and the
/// convergence chart share.
struct SegStats {
    double noise_frac = 0.0;
    double noise_area_share = NAN;
    std::vector<double> nmol, areas, elong, dens, pur;
    double med_n = NAN, med_area = NAN, med_pur = NAN, med_ac = NAN;
    double frac_low_ac = NAN, frac_large = NAN, frac_small = NAN;
    HistogramBins mol_ac_bins;
    std::vector<ChartLine> conv_lines;
    std::size_t main_line = 0;
    int n_iters = 0;
    const BmmStabilityStats* stability = nullptr;
    bool has_drift = false;
};

/// The QC map layers, their support images and the noise area share (the
/// local-noise warning reads it): each map is built once, as the MapLayer the
/// viewer draws - the state, the colour range and the index image.
double build_qc_layers(const Context& c, std::vector<MapLayer>& qc_layers,
                       std::vector<const SupportLayer*>& qc_supports, SupportLayer& cell_support) {
    const CellTable& ct = c.cells;
    double noise_area_share = NAN;
    {
        const MapRaster& mr = *c.mr;
        const size_t NP = static_cast<size_t>(mr.size());
        std::vector<float> cell_n_eff;
        auto state_of = [&](const std::vector<float>* n_eff, double min_n_eff) {
            std::vector<uint8_t> st(NP, kMapOk);
            for (size_t k = 0; k < NP; ++k) {
                if (!mr.tissue[k]) st[k] = kMapOut;
                else if (n_eff && (*n_eff)[k] < min_n_eff) st[k] = kMapLow;
            }
            return st;
        };
        auto add = [&](const std::string& name, const std::string& title, const std::string& caption,
                       std::vector<float> value, const std::vector<float>* n_eff, bool high_good,
                       std::pair<double, double> span, bool cell_level) {
            const std::vector<uint8_t> state = state_of(n_eff, cell_level ? kMinCellNeff : kMinMolNeff);
            const auto r = map_range(value, state, span);
            MapLayer L;
            L.key = name;
            L.title = title;
            L.caption = caption;
            L.index = map_index_image(value, state, mr.win.width, mr.win.height, r.first, r.second);
            L.palette = high_good ? 'r' : 'v';
            L.lo = r.first;
            L.hi = r.second;
            L.support = cell_level ? "cell" : "mol";
            L.legend = svg_colorbar(L.lo, L.hi, high_good) +
                       "<span class=\"cap\"><span class=\"sw\" style=\"background:#d6d6d6\"></span>low support</span>";
            if (name == "cell_density") L.unit = " cells / 10⁴ µm²";
            if (name == "area") L.unit = " µm²";
            if (name == "noise") {
                size_t k = 0, total = 0;
                for (size_t px = 0; px < value.size(); ++px) {
                    if (state[px] != kMapOk) continue;
                    ++total;
                    k += value[px] > 0.5f;
                }
                if (total > 0) noise_area_share = static_cast<double>(k) / total;
            }
            qc_layers.push_back(std::move(L));
        };

        const MoleculeMaps& maps = c.maps;
        if (maps.ch_noise >= 0) {
            add("noise", "Noise fraction", "Share of molecules not assigned to any cell. High in sparse tissue and at "
                "edges; high inside dense tissue suggests too small a scale or a poor noise model.",
                maps.all[maps.ch_noise], nullptr, false, {0.0, 0.3}, false);
        }
        if (maps.ch_assign_conf >= 0) {
            add("assign_conf", "Assignment confidence", "Mean over assigned molecules of the share of the last "
                "iterations that agree with the final cell. Low values mark unstable boundaries.",
                maps.assigned[maps.ch_assign_conf], &maps.assigned_n_eff, true, {0.6, 1.0}, false);
        }
        add("mol_conf", "Molecule confidence", "Mean molecule confidence of the noise model (before segmentation).",
            maps.all[maps.ch_confidence], nullptr, true, {0.5, 1.0}, false);

        // Cell-level maps over the centroids of the cells with >= min_molecules_per_cell.
        if (mr.n_cells > 0) {
            KernelEstimate all = kernel_estimate(mr.win, mr.cell_x, mr.cell_y, nullptr, nullptr, mr.h_cell);
            cell_n_eff = all.n_eff;
            auto cell_map = [&](const std::string& name, const std::string& title, const std::string& caption,
                                const std::vector<double>& col, bool high_good, std::pair<double, double> span) {
                std::vector<float> cw(mr.n_cells);
                std::vector<uint8_t> inc(mr.n_cells);
                for (int j = 0; j < mr.n_cells; ++j) {
                    const double v = col[mr.cell_index[j]];
                    inc[j] = std::isfinite(v);
                    cw[j] = inc[j] ? static_cast<float>(v) : 0.0f;
                }
                KernelEstimate e = kernel_estimate(mr.win, mr.cell_x, mr.cell_y, &cw, &inc, mr.h_cell);
                add(name, title, caption, std::move(e.value), &e.n_eff, high_good, span, true);
            };
            if (ct.has_purity) {
                cell_map("purity", "Cell purity", "Kernel-weighted mean <code>max_cluster_frac</code> of the cells (share of "
                         "the most frequent molecule cluster in a cell). Low values suggest admixture of neighbouring cells "
                         "or doublets.", ct.purity, true, {0.6, 1.0});
            }
            cell_map("n_mols", "Molecules per cell", "Kernel-weighted mean number of molecules per cell.", ct.n, true,
                     {NAN, NAN});
            {
                std::vector<float> density(NP);
                for (size_t k = 0; k < NP; ++k) density[k] = all.density[k] * 1e4f;
                add("cell_density", "Cell density", "Cells per 10<sup>4</sup> µm² (100 × 100 µm): kernel density of the "
                    "cell centroids. Very high values next to normal ones suggest over-segmentation.",
                    std::move(density), nullptr, false, {NAN, NAN}, true);
            }
            std::string area_cap = "Kernel-weighted mean convex-hull area of the cells, µm².";
            if (c.in.scale > 0) area_cap += " Expected from the scale: π·scale² = " + fmt("%.0f", M_PI * c.in.scale * c.in.scale) + " µm².";
            cell_map("area", "Cell area", area_cap, ct.area, false, {NAN, NAN});
        }
        if (maps.ch_agree >= 0) {
            add("prior", "Prior agreement", "Share of the molecules with a prior label that are in the Baysor cell "
                "holding most of their prior cell.", maps.prior[maps.ch_agree], &maps.prior_n_eff, true,
                {0.5, 1.0}, false);
        }
        if (maps.ch_cluster0 >= 0) {
            // Dominant cluster of the assigned molecules: arg max of the kernel shares.
            std::vector<float> best(NP, -1.0f);
            std::vector<int> dominant(NP, -1);
            for (int k = 0; k < c.n_clusters; ++k) {
                const std::vector<float>& share = maps.assigned[maps.ch_cluster0 + k];
                for (size_t px = 0; px < NP; ++px) {
                    if (std::isfinite(share[px]) && share[px] > best[px]) { best[px] = share[px]; dominant[px] = k; }
                }
            }
            for (size_t px = 0; px < NP; ++px) if (!mr.tissue[px]) dominant[px] = -1;
            MapLayer L;
            L.key = "dominant";
            L.title = "Dominant cluster";
            L.caption = "Molecule cluster with the largest kernel share among the assigned molecules (h = " +
                        fmt("%.2f", mr.h_mol) + " µm).";
            L.index = Image8(mr.win.width, mr.win.height, 1, kMapOutside);
            for (size_t k = 0; k < dominant.size(); ++k) {
                if (dominant[k] >= 0) L.index.pixels[k] = static_cast<uint8_t>(std::min(dominant[k], kMapLevels - 1));
            }
            L.palette = 'c';
            L.support = "mol";
            L.legend = "<span class=\"legend\">" + cluster_legend(c.n_clusters) + "</span>";
            qc_layers.push_back(std::move(L));
        }
        qc_supports.push_back(&c.mol_support);
        if (!cell_n_eff.empty()) {
            cell_support = make_support_layer("cell", "effective cells in the kernel", cell_n_eff, mr.win.width, mr.win.height);
            qc_supports.push_back(&cell_support);
        }
    }
    return noise_area_share;
}

/// The summary numbers of the cells, the assignment confidence and the cell
/// count trace.
SegStats segmentation_stats(const Context& c) {
    const std::int64_t n = c.d.n_molecules();
    const auto& a = *c.in.assignment;
    const CellTable& ct = c.cells;
    const double min_n = std::max(1, c.in.min_molecules_per_cell);
    const double expected_area = c.in.scale > 0 ? M_PI * c.in.scale * c.in.scale : NAN;
    SegStats st;
    std::int64_t n_noise = 0;
    for (int v : a) n_noise += v == 0;
    const double noise_frac = static_cast<double>(n_noise) / std::max<std::int64_t>(1, n);
    std::vector<double> nmol, areas, elong, dens, pur;

    for (int i = 0; i < ct.size(); ++i) {
        if (!(ct.n[i] >= min_n)) continue;
        nmol.push_back(ct.n[i]);
        areas.push_back(ct.area[i]);
        elong.push_back(ct.elongation[i]);
        dens.push_back(ct.density[i]);
        if (ct.has_purity) pur.push_back(ct.purity[i]);
    }
    // Assignment confidence is rounded to 1e-6 (the same segmentation may be
    // reached through different summation orders): 1,000,001 counters give the
    // median, the share below 0.5 and the 40-bin histogram in one pass.
    constexpr int kAcBins = 1000001;
    std::vector<std::int64_t> ac_counts;
    std::int64_t n_ac = 0;
    if (c.in.assignment_confidence && static_cast<std::int64_t>(c.in.assignment_confidence->size()) == n) {
        ac_counts.assign(kAcBins, 0);
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i] <= 0) continue;
            const int k = std::clamp(static_cast<int>(std::lround((*c.in.assignment_confidence)[i] * 1e6)), 0,
                                     kAcBins - 1);
            ++ac_counts[static_cast<std::size_t>(k)];
            ++n_ac;
        }
    }
    const double med_n = finite_quantile(nmol, 0.5), med_area = finite_quantile(areas, 0.5);
    const double med_pur = finite_quantile(pur, 0.5);
    auto ac_quantile = [&](double q) {
        if (n_ac == 0) return std::numeric_limits<double>::quiet_NaN();
        const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(n_ac - 1);
        const std::int64_t lo = static_cast<std::int64_t>(std::floor(pos));
        const std::int64_t hi = std::min(lo + 1, n_ac - 1);
        auto value_at = [&](std::int64_t rank) {
            std::int64_t seen = 0;
            for (int k = 0; k < kAcBins; ++k) {
                seen += ac_counts[static_cast<std::size_t>(k)];
                if (seen > rank) return k / 1e6;
            }
            return (kAcBins - 1) / 1e6;
        };
        const double lo_v = value_at(lo), hi_v = value_at(hi);
        return lo_v + (pos - lo) * (hi_v - lo_v);
    };
    const double med_ac = ac_quantile(0.5);
    double frac_low_ac = NAN;
    if (n_ac > 0) {
        std::int64_t k = 0;
        for (int b = 0; b < 500000; ++b) k += ac_counts[static_cast<std::size_t>(b)];
        frac_low_ac = static_cast<double>(k) / n_ac;
    }
    HistogramBins mol_ac_bins;
    if (n_ac > 0) {
        const int n_bins = 40;
        const double w = 1.0 / n_bins;
        mol_ac_bins.edges.resize(n_bins + 1);
        for (int i = 0; i <= n_bins; ++i) mol_ac_bins.edges[i] = i * w;
        mol_ac_bins.counts.assign(n_bins, 0.0);
        for (int k = 0; k < kAcBins; ++k) {
            if (ac_counts[static_cast<std::size_t>(k)] == 0) continue;
            const double v = k / 1e6;
            const double t = std::clamp(std::floor(v / w), 0.0, static_cast<double>(n_bins - 1));
            mol_ac_bins.counts[static_cast<int>(t)] +=
                static_cast<double>(ac_counts[static_cast<std::size_t>(k)]);
        }
    }
    double frac_large = NAN, frac_small = NAN;
    if (std::isfinite(expected_area) && !areas.empty()) {
        int kl = 0, ks = 0, m = 0;
        for (double v : areas) {
            if (!std::isfinite(v)) continue;
            ++m; kl += v > 4 * expected_area; ks += v < 0.25 * expected_area;
        }
        if (m > 0) { frac_large = static_cast<double>(kl) / m; frac_small = static_cast<double>(ks) / m; }
    }
    const PriorStats& ps = c.maps.prior_stats;

    // Convergence from the cell-count trace.
    std::vector<ChartLine> conv_lines;
    size_t main_line = 0;
    int n_iters = 0;
    if (c.in.n_components_trace && !c.in.n_components_trace->empty()) {
        const auto& tr = *c.in.n_components_trace;
        // The trace holds the state before the first iteration and one entry
        // per iteration: iterations + 1 entries.
        n_iters = static_cast<int>(tr.size()) - 1;
        const std::vector<int>& thr = tr.thresholds;
        for (size_t ti = 0; ti < thr.size(); ++ti) {
            ChartLine L{"≥ " + std::to_string(thr[ti]) + " molecules", to_hex(categorical_color(static_cast<int>(ti))), {}, {}};
            for (int it = 0; it < static_cast<int>(tr.size()); ++it) {
                L.x.push_back(it);  // 0 is the state before the first iteration
                L.y.push_back(tr.count(static_cast<std::size_t>(it), ti));
            }
            conv_lines.push_back(std::move(L));
        }
        // The cells above min_molecules_per_cell (or the nearest threshold).
        main_line = 0;
        for (size_t ti = 0; ti < thr.size(); ++ti) {
            if (std::abs(thr[ti] - min_n) < std::abs(thr[main_line] - min_n)) main_line = ti;
        }
    }
    const BmmStabilityStats* stability = c.in.stability;
    const bool has_drift = stability && stability->has_drift();

    st.noise_frac = noise_frac;
    st.nmol = std::move(nmol);
    st.areas = std::move(areas);
    st.elong = std::move(elong);
    st.dens = std::move(dens);
    st.pur = std::move(pur);
    st.med_n = med_n;
    st.med_area = med_area;
    st.med_pur = med_pur;
    st.med_ac = med_ac;
    st.frac_low_ac = frac_low_ac;
    st.frac_large = frac_large;
    st.frac_small = frac_small;
    st.mol_ac_bins = std::move(mol_ac_bins);
    st.conv_lines = std::move(conv_lines);
    st.main_line = main_line;
    st.n_iters = n_iters;
    st.stability = stability;
    st.has_drift = has_drift;
    return st;
}

std::vector<Warning> segmentation_warnings(const Context& c, const SegStats& st) {
    const double noise_frac = st.noise_frac;
    const double noise_area_share = st.noise_area_share;
    const double med_n = st.med_n, med_area = st.med_area;
    const double med_pur = st.med_pur, med_ac = st.med_ac;
    const double frac_low_ac = st.frac_low_ac, frac_large = st.frac_large, frac_small = st.frac_small;
    const double min_n = std::max(1, c.in.min_molecules_per_cell);
    const double expected_area = c.in.scale > 0 ? M_PI * c.in.scale * c.in.scale : NAN;
    const PriorStats& ps = c.maps.prior_stats;
    const BmmStabilityStats* stability = st.stability;
    const bool has_drift = st.has_drift;
    std::vector<Warning> warns;
    if (noise_frac > 0.5) warns.push_back({2, fmt("%.0f", 100 * noise_frac) + "% of molecules are noise (not assigned to cells)."});
    else if (noise_frac > 0.3) warns.push_back({1, fmt("%.0f", 100 * noise_frac) + "% of molecules are noise (not assigned to cells)."});
    if (std::isfinite(med_area) && std::isfinite(expected_area)) {
        const double r = med_area / expected_area;
        if (r < 0.33 || r > 3.0) {
            warns.push_back({1, "Median cell area " + fmt("%.0f", med_area) + " µm² is " + fmt("%.2g", r) +
                                    "× the area expected from the scale (π·" + fmt("%.3g", c.in.scale) + "² = " +
                                    fmt("%.0f", expected_area) + " µm²): the scale may be off."});
        }
    }
    if (std::isfinite(frac_large) && frac_large > 0.1) {
        warns.push_back({1, fmt("%.0f", 100 * frac_large) + "% of cells are larger than 4× the expected area (merged cells?)."});
    }
    if (std::isfinite(frac_small) && frac_small > 0.2) {
        warns.push_back({1, fmt("%.0f", 100 * frac_small) + "% of cells are smaller than ¼ of the expected area (fragments?)."});
    }
    if (std::isfinite(med_n) && med_n < 1.5 * min_n) {
        warns.push_back({1, "Median cell has " + fmt("%.0f", med_n) + " molecules, close to min_molecules_per_cell = " +
                                fmt("%.0f", min_n) + "."});
    }
    if (std::isfinite(med_ac) && med_ac < 0.7) {
        warns.push_back({1, "Median assignment confidence is " + fmt("%.2f", med_ac) + ": many boundaries are unstable."});
    } else if (std::isfinite(frac_low_ac) && frac_low_ac > 0.2) {
        warns.push_back({1, fmt("%.0f", 100 * frac_low_ac) + "% of assigned molecules have assignment confidence below 0.5."});
    }
    if (std::isfinite(med_pur) && med_pur < 0.7) {
        warns.push_back({1, "Median cell purity (max_cluster_frac) is " + fmt("%.2f", med_pur) +
                                ": cells often mix molecule clusters (admixture)."});
    }
    if (ps.present && std::isfinite(ps.agreement) && ps.agreement < 0.5) {
        warns.push_back({ps.agreement < 0.3 ? 2 : 1, "Only " + fmt("%.0f", 100 * ps.agreement) +
                                                         "% of prior-labelled molecules agree with the prior segmentation."});
    }
    if (has_drift && stability->cell_drift > 0.05) {
        warns.push_back({1, "The cell count changed by " + fmt("%.0f", 100 * stability->cell_drift) +
                                "% over the last " + std::to_string(stability->drift_iters) + " iterations. "
                                "This is normal for Baysor's stochastic optimisation; more iterations "
                                "change the result but are not expected to improve it."});
    }
    if (std::isfinite(noise_area_share) && noise_area_share > 0.1) {
        warns.push_back({1, fmt("%.0f", 100.0 * noise_area_share) + "% of the tissue area has more than half of the "
                            "molecules marked as noise (see the noise-fraction map)."});
    }

    return warns;
}

void segmentation_summary_rows(const Context& c, const SegStats& st,
                               std::vector<std::pair<std::string, std::string>>& rows) {
    const double noise_frac = st.noise_frac;
    const double med_n = st.med_n, med_area = st.med_area;
    const double med_pur = st.med_pur, med_ac = st.med_ac;
    const double expected_area = c.in.scale > 0 ? M_PI * c.in.scale * c.in.scale : NAN;
    const PriorStats& ps = c.maps.prior_stats;
    const BmmStabilityStats* stability = st.stability;
    const bool has_drift = st.has_drift;
    const int n_iters = st.n_iters;
    rows.push_back({"Noise (not assigned to cells)", fmt("%.1f", 100 * noise_frac) + "% of molecules"});
    if (std::isfinite(med_n)) rows.push_back({"Molecules per cell", "median " + fmt("%.0f", med_n)});
    if (std::isfinite(med_area)) {
        rows.push_back({"Cell area", "median " + fmt("%.1f", med_area) + " µm²" +
                                         (std::isfinite(expected_area) ? "; expected π·scale² = " + fmt("%.1f", expected_area) + " µm²" : "")});
    }
    if (std::isfinite(med_ac)) rows.push_back({"Assignment confidence", "median " + fmt("%.2f", med_ac) + " over assigned molecules"});
    if (std::isfinite(med_pur)) rows.push_back({"Cell purity (max_cluster_frac)", "median " + fmt("%.2f", med_pur)});
    if (c.has_clusters) rows.push_back({"Molecule clusters", std::to_string(c.n_clusters)});
    if (c.in.qc_flags && c.in.qc_flags->n_cells > 0) {
        const QcFlagSummary& q = *c.in.qc_flags;
        std::string v = std::to_string(q.n_flagged_cells) + " of " + std::to_string(q.n_cells) + " cells (" +
                        fmt("%.1f", 100.0 * q.n_flagged_cells / q.n_cells) + "%)";
        std::string per_flag;
        for (const char* name : {kQcFlagFragmentPrior, kQcFlagFragmentUnstable, kQcFlagMergedPrior,
                                 kQcFlagAdmixed}) {
            const auto it = q.per_flag.find(name);
            if (it == q.per_flag.end() || it->second == 0) continue;
            per_flag += (per_flag.empty() ? "" : ", ") + std::string("<code>") + name + "</code> " +
                        std::to_string(it->second);
        }
        if (!per_flag.empty()) v += ": " + per_flag;
        rows.push_back({"QC flags", v + " (<code>qc_flags</code> column of the cell statistics)"});
    }
    if (ps.present) {
        // The merge rule is the one of the merged_prior QC flag, printed in
        // the row above: two prior labels with at least 20% of all the cell's
        // molecules each.
        int n_merged_prior = 0;
        if (c.in.qc_flags) {
            const auto it = c.in.qc_flags->per_flag.find(kQcFlagMergedPrior);
            if (it != c.in.qc_flags->per_flag.end()) n_merged_prior = it->second;
        }
        rows.push_back({"Prior", fmt("%.1f", 100 * ps.agreement) + "% of prior-labelled molecules agree; " +
                                     std::to_string(ps.n_split) + " of " + std::to_string(ps.n_prior) +
                                     " prior cells split (≥ 2 Baysor cells with ≥ 20% each); " +
                                     std::to_string(n_merged_prior) + " Baysor cells flagged <code>" +
                                     kQcFlagMergedPrior + "</code> (≥ 2 prior cells with ≥ 20% of the cell each)"});
    }
    if (c.in.scale > 0) rows.push_back({"Scale", fmt("%.3g", c.in.scale) + " µm (scale_std " + esc(c.in.scale_std) + ")"});
    if (n_iters > 0) {
        std::string it = std::to_string(n_iters);
        if (has_drift) {
            it += "; cell count change over the last " + std::to_string(stability->drift_iters) +
                  " iterations: " + fmt("%.1f", 100 * stability->cell_drift) + "%";
        }
        if (stability && stability->plateau_iter >= 0) {
            it += "; " + esc(format_auto_stop(*stability));
        }
        rows.push_back({"Iterations", it});
    }
}

std::string qc_maps_section(const Context& c, const std::vector<MapLayer>& qc_layers,
                            const std::vector<const SupportLayer*>& qc_supports) {
    std::string h;
    // Maps.
    {
        const MapRaster& mr = *c.mr;
        const OutlineLayer outline = build_outline_layer(c.outlines(), mr.win);
        h += section_start("qc-maps", "QC maps");
        std::string maps_note =
             "Smooth Gaussian-kernel estimates (see <a href=\"" + docs_url("reports", "maps") +
             "\" target=\"_blank\" rel=\"noopener\">Maps</a> in the documentation). Molecule maps (noise, "
             "confidences, prior agreement, dominant cluster) use h = " + fmt("%.2f", mr.h_mol) + " µm, " +
             (mr.capped ? std::string("raised from ") + fmt("%.2f", mr.h_mol_data) + " µm to 2 pixels by the pixel budget"
                        : "set to " + mr.h_mol_source) +
             "; cell maps (purity, molecules per cell, density, area) use h = " + fmt("%.2f", mr.h_cell) +
             " µm, chosen so that about " + fmt("%.0f", kTargetCellNeff) + " cells fall into the kernel at the mean "
             "cell density (" + fmt("%.4f", mr.cell_lambda) + " cells/µm²). Pixels are " + fmt("%.2f", mr.win.um_per_px) +
             " µm (h/2). Transparent: outside tissue (molecule density below " + fmt("%.2f", mr.tissue_threshold) +
             "/µm²); grey: too little support (fewer than " + fmt("%.0f", kMinMolNeff) + " molecules or " +
             fmt("%.0f", kMinCellNeff) + " effective cells in the kernel). For cell density and area, yellow = high; "
             "fraction maps always span a fixed range (noise 0–0.3, confidences and purity from 0.5–0.6 to 1).";
        h += figure_block(
            "qc-maps",
            "Each map shows one QC quantity as colour, where yellow is always the worse end. A good run has few "
            "yellow patches, and the same spot is not bad on several maps at once. Where the maps agree on a yellow "
            "patch, compare the quantities there and check the <a href=\"#ds-overview\">Overview</a> to see why.",
            map_viewer("qc-mapv", mr.win, qc_layers, qc_supports, c.st.map_tile,
                       &outline),
            maps_note,
            "tap or hover for values; chips or thumbnails switch the map; drag to pan, scroll or pinch to zoom.");
    }

    h += "</details>";
    return h;
}

std::string distributions_section(const Context& c, const SegStats& st) {
    const MoleculeData& d = c.d;
    const std::vector<double>& nmol = st.nmol, &areas = st.areas, &elong = st.elong;
    const std::vector<double>& dens = st.dens, &pur = st.pur;
    const HistogramBins& mol_ac_bins = st.mol_ac_bins;
    const double min_n = std::max(1, c.in.min_molecules_per_cell);
    const double expected_area = c.in.scale > 0 ? M_PI * c.in.scale * c.in.scale : NAN;
    std::string h = section_start("qc-dist", "Distributions");
    h += section_start("qc-cells", "Cell statistics", true);
    {
        std::string grid = "<div class=\"grid\">";
        auto hist = [&](const std::vector<double>& v, const std::string& title, const std::string& xl,
                        const std::vector<ChartMarker>& marks = {}) {
            ChartOptions o;
            o.title = title;
            o.x_label = xl;
            o.y_label = "count";
            grid += "<div class=\"card\">" + svg_histogram(histogram_bins(v, 40), o, {}, marks) + "</div>";
        };
        hist(nmol, "Molecules per cell", "molecules");
        {
            std::vector<ChartMarker> m;
            if (std::isfinite(expected_area)) m.push_back({expected_area, "π·scale²"});
            hist(areas, "Cell area", "µm²", m);
        }
        hist(dens, "Cell density", "molecules / µm²");
        hist(elong, "Cell elongation", "eigenvalue ratio");
        if (!pur.empty()) hist(pur, "Cell purity (max_cluster_frac)", "fraction");
        grid += "</div>";
        h += figure_block(
            "qc-cell-hists",
            "Each card is the distribution of one property over the cells with at least " + fmt("%.0f", min_n) +
                " molecules. Expect one hump, cell area near π·scale² and purity near 1. A second hump at small "
                "areas means fragments; a long tail at large areas means merged cells.",
            grid,
            "Long tails are cut at the 99.5th percentile; the red marker on cell area is π·scale².");
    }
    h += "</details>";
    h += section_start("qc-conf", "Confidence", true);
    {
        std::string grid = "<div class=\"grid\">";
        if (!mol_ac_bins.counts.empty()) {
            ChartOptions o;
            o.title = "Assignment confidence (assigned molecules)";
            o.x_label = "confidence";
            o.y_label = "molecules";
            o.log_y = true;
            grid += "<div class=\"card\">" + svg_histogram(mol_ac_bins, o) + "</div>";
        }
        {
            ChartOptions o;
            o.title = "Molecule confidence";
            o.x_label = "confidence";
            o.y_label = "molecules";
            o.log_y = true;
            grid += "<div class=\"card\">" + svg_histogram(histogram_bins(d.confidence, 40, 0.0, 1.0), o) + "</div>";
        }
        {
            const std::string nc = noise_model_chart(c);
            if (!nc.empty()) grid += "<div class=\"card\">" + nc + "</div>";
        }
        grid += "</div>";
        h += figure_block(
            "qc-conf",
            "The first two cards are confidence histograms (assigned molecules, then all molecules, log y); the "
            "third is the noise-model fit. Both confidence histograms should peak near 1 and the fit should follow "
            "the bars. A large mass below 0.5 means unstable boundaries or too much background; curves that miss "
            "the bars mean a bad noise model.",
            grid,
            "Assignment confidence is the share of the last iterations that agree with the final cell; molecule "
            "confidence is the noise-model probability of the intracellular component.");
    }

    h += "</details></details>";  // Confidence, Distributions
    return h;
}

std::string convergence_section(const Context& c, const SegStats& st) {
    const std::vector<ChartLine>& conv_lines = st.conv_lines;
    const std::size_t main_line = st.main_line;
    std::string h = section_start("qc-conv", "Convergence");
    std::string conv_note;
    if (c.in.stability && (c.in.stability->has_change() || c.in.stability->has_drift())) {
        const BmmStabilityStats& s = *c.in.stability;
        conv_note = "The loop is stochastic and does not reach a fixed point: cells are split every third "
                    "iteration, the final assignment is a majority vote over the last " +
                    std::to_string(s.history_window) + " iterations, and the per-iteration reassignment is sampling "
                    "noise. ";
        const std::string reass = format_reassignment(s);
        if (!reass.empty()) conv_note += reass + ". ";
        conv_note += drift_note(s);
        const std::string auto_stop = format_auto_stop(s);
        if (!auto_stop.empty()) conv_note += esc(auto_stop) + ".";
    }
    h += "<div class=\"fig\" data-fig=\"qc-convergence\">" + how_to_read(
        "The first chart counts cells above each size threshold per iteration, the second the change every 3 "
        "iterations, the third the molecule clustering. A good run flattens: the change falls to the sampling "
        "noise and the lines stop drifting. A change that never falls, or a cell count still climbing at the end, "
        "means more iterations or a different scale.");
    if (!conv_note.empty()) h += "<p class=\"note\">" + conv_note + "</p>";
    h += "<p class=\"controls\"><b>Controls:</b> hover or tap for a crosshair; drag or scroll to zoom the x axis; "
         "double-click to reset.</p>";
    h += "<div class=\"grid\">";
    {
        ChartOptions o;
        o.title = "Number of cells";
        o.x_label = "iteration";
        o.y_label = "cells";
        o.interactive = true;
        h += "<div class=\"card\">" + svg_line_chart(conv_lines, o) + "<p class=\"cap\">Cells above each size "
             "threshold after every iteration.</p></div>";
        // Relative change over windows of 3 iterations (cells are split every 3rd iteration).
        std::vector<ChartLine> rel;
        double ymax = 0;
        if (!conv_lines.empty()) {
            const auto& L = conv_lines[main_line];
            ChartLine r{L.name, L.color, {}, {}};
            for (size_t i = 3; i + 2 < L.y.size(); i += 3) {
                const double prev = (L.y[i - 3] + L.y[i - 2] + L.y[i - 1]) / 3.0;
                const double cur = (L.y[i] + L.y[i + 1] + L.y[i + 2]) / 3.0;
                r.x.push_back(L.x[i + 1]);
                r.y.push_back(100.0 * std::abs(cur - prev) / std::max(1.0, cur));
                // The first iterations change everything; scale the axis to the rest.
                if (L.x[i] > std::max(10.0, 0.1 * L.x.back())) ymax = std::max(ymax, r.y.back());
            }
            rel.push_back(std::move(r));
        }
        o.title = "Change of the number of cells";
        o.y_label = "% per 3 iterations";
        o.interactive = true;
        if (ymax > 0) o.y_max = 1.5 * ymax;
        h += "<div class=\"card\">" + svg_line_chart(rel, o) + "<p class=\"cap\">Relative change of the mean cell "
             "count between consecutive windows of 3 iterations (cells ≥ " +
             (conv_lines.empty() ? std::string("min_molecules_per_cell") : conv_lines[main_line].name) +
             "); the axis is cut above the early iterations.</p></div>";
    }
    if (c.in.clustering && !c.in.clustering->above_tol_fracs.empty()) {
        const auto& cr = *c.in.clustering;
        const auto& fr = cr.above_tol_fracs;
        const int n = static_cast<int>(fr.size());
        ChartLine share{"changed by ≥ tolerance", "#4e79a7", {}, {}};
        for (int i = 0; i < n; ++i) {
            share.x.push_back(i + 1);
            share.y.push_back(100.0 * fr[static_cast<size_t>(i)]);
        }
        ChartLine threshold{"0.1 % threshold", "#d62728", {1.0, static_cast<double>(n)}, {0.1, 0.1}};
        const int window = std::max(1, cr.stop_window);
        int quantile_stop = 0;
        if (!cr.converged)
            for (int end = window; end <= n && quantile_stop == 0; ++end) {
                bool all_below = true;
                for (int t = end - window; t < end; ++t)
                    if (fr[static_cast<size_t>(t)] > 0.001) { all_below = false; break; }
                if (all_below) quantile_stop = end;
            }
        const int stop_iter = cr.stop_iteration > 0 ? cr.stop_iteration : n;
        const int band_end = std::max(1, std::min(n, stop_iter));
        const int band_start = std::max(1, band_end - window + 1);
        ChartOptions o;
        o.title = "Molecule clustering convergence";
        o.x_label = "iteration";
        o.y_label = "% molecules (log)";
        o.interactive = true;
        o.log10_y = true;
        o.y_floor = 1e-4;
        o.x_band0 = band_start;
        o.x_band1 = band_end;
        o.x_band_label = "stop window";
        std::string cap = "<p class=\"cap\">Share of molecules whose confidence-weighted cluster probability "
                          "changed by at least the stop tolerance " + fmt("%.3g", cr.stop_tolerance) +
                          " (log axis; values below 0.0001 % sit on the axis floor). The red line is the 0.1 % "
                          "threshold, the shaded band the last " + std::to_string(window) + " iterations. ";
        if (cr.converged) {
            cap += "The run stopped after " + std::to_string(stop_iter) + " iterations: in each of the "
                   "last " + std::to_string(window) + " iterations the share of molecules that changed "
                   "by at least the tolerance was at most 0.1 % (the 0.1 % / " + std::to_string(window) +
                   "-iteration quantile rule). ";
        } else if (cr.stopped_at_max_iters) {
            cap += "The run reached its iteration cap after " + std::to_string(stop_iter) + " iterations "
                   "without the stop rule firing. ";
        } else {
            cap += "The run stopped after " + std::to_string(stop_iter) + " iterations. ";
        }
        if (!cr.converged && quantile_stop > 0)
            cap += "The quantile criterion (at most 0.1 % changed for " + std::to_string(window) +
                   " consecutive iterations) was first met at iteration " + std::to_string(quantile_stop) + ".";
        else if (!cr.converged)
            cap += "The quantile criterion (at most 0.1 % changed for " + std::to_string(window) +
                   " consecutive iterations) was not met in this run.";
        cap += "</p>";
        h += "<div class=\"card\">" + svg_line_chart({share, threshold}, o) + cap + "</div>";
    }
    h += "</div></div></details>";
    return h;
}

} // namespace

ReportSections segmentation_report_sections(Context& c) {
    ReportSections out;
    std::vector<MapLayer> qc_layers;
    std::vector<const SupportLayer*> qc_supports;
    SupportLayer cell_support;
    const double noise_area_share = build_qc_layers(c, qc_layers, qc_supports, cell_support);
    SegStats st = segmentation_stats(c);
    st.noise_area_share = noise_area_share;
    out.warnings = segmentation_warnings(c, st);
    segmentation_summary_rows(c, st, out.rows);
    out.maps = qc_maps_section(c, qc_layers, qc_supports);
    out.distributions = distributions_section(c, st);
    out.convergence = convergence_section(c, st);
    // NCV manifold: one point per gene in the colour-embedding UMAP. The fast
    // colours (`--ncv-method fast`) have no UMAP; the section says so.
    if (!c.in.ncv_report || c.in.ncv_report->gene_ids.empty()) {
        if (c.in.ncv_fast) {
            out.manifold = section_start("qc-manifold", "NCV manifold") +
                           "<p class=\"note\">The NCV gene manifold (the UMAP of the NCV embedding) is "
                           "available with <code>--ncv-method full</code>; the fast NCV colours of this run "
                           "have no UMAP.</p></details>";
        }
        return out;
    }
    out.manifold = gene_manifold_figure(c);
    return out;
}

} // namespace baysor::report
