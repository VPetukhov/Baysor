#include "report_internal.h"
#include "baysor/utils/docs_links.h"

#include "baysor/reporting/svg_charts.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <unordered_map>

namespace baysor::report {

namespace {

constexpr double kPi = 3.14159265358979323846;

std::string fmt(const char* f, double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, f, v);
    return buf;
}

struct PriorStats {
    bool present = false;
    std::vector<double> mol_agree;  // per molecule: 1 agree, 0 disagree, NaN no prior label
    double agreement = NAN;
    int n_prior = 0, n_split = 0, n_merged_cells = 0;
};

PriorStats prior_stats(const Context& c) {
    PriorStats ps;
    const auto& pr = c.d.prior_segmentation;
    const int n = c.d.n_molecules();
    if (static_cast<int>(pr.size()) != n || !c.has_assignment) return ps;
    const auto& a = *c.in.assignment;
    std::unordered_map<long long, int> pair_cnt;
    std::unordered_map<int, int> prior_total, cell_total;
    for (int i = 0; i < n; ++i) {
        if (pr[i] <= 0) continue;
        prior_total[pr[i]]++;
        if (a[i] > 0) {
            pair_cnt[(static_cast<long long>(pr[i]) << 32) | static_cast<unsigned>(a[i])]++;
            cell_total[a[i]]++;
        }
    }
    if (prior_total.empty()) return ps;
    ps.present = true;
    std::unordered_map<int, std::pair<int, int>> main_cell;  // prior -> (cell, count)
    std::unordered_map<int, int> prior_parts, cell_parts;
    for (const auto& [key, k] : pair_cnt) {
        const int p = static_cast<int>(key >> 32), cell = static_cast<int>(key & 0xffffffff);
        auto& m = main_cell[p];
        if (k > m.second || (k == m.second && cell < m.first)) m = {cell, k};
        if (k >= 0.2 * prior_total[p]) prior_parts[p]++;
        if (k >= 0.2 * cell_total[cell]) cell_parts[cell]++;
    }
    ps.n_prior = static_cast<int>(prior_total.size());
    for (const auto& [p, k] : prior_parts) ps.n_split += k >= 2;
    for (const auto& [cell, k] : cell_parts) ps.n_merged_cells += k >= 2;
    ps.mol_agree.assign(n, NAN);
    double s = 0;
    int m = 0;
    for (int i = 0; i < n; ++i) {
        if (pr[i] <= 0) continue;
        auto it = main_cell.find(pr[i]);
        const bool ok = it != main_cell.end() && a[i] > 0 && a[i] == it->second.first;
        ps.mol_agree[i] = ok ? 1.0 : 0.0;
        s += ok;
        ++m;
    }
    ps.agreement = m > 0 ? s / m : NAN;
    return ps;
}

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

QcPlan plan_segmentation_report(const Context& c) {
    QcPlan q;
    const MapRaster& mr = *c.mr;
    const MoleculeData& d = c.d;
    const int n = d.n_molecules();
    const auto& a = *c.in.assignment;
    const size_t NP = static_cast<size_t>(mr.size());

    auto state_of = [&](const std::vector<float>* n_eff, double min_n_eff) {
        std::vector<uint8_t> st(NP, kMapOk);
        for (size_t k = 0; k < NP; ++k) {
            if (!mr.tissue[k]) st[k] = kMapOut;
            else if (n_eff && (*n_eff)[k] < min_n_eff) st[k] = kMapLow;
        }
        return st;
    };
    auto add = [&](QcMap m) {
        const auto r = map_range(m.value, m.state, m.span);
        m.lo = r.first;
        m.hi = r.second;
        q.maps.push_back(std::move(m));
    };
    // Molecule-level map: kernel-weighted mean of w over the molecules in `include`.
    auto mol_map = [&](const std::string& name, const std::string& title, const std::string& caption,
                       const std::vector<float>& w, const std::vector<uint8_t>* include, bool high_good,
                       std::pair<double, double> span) {
        QcMap m{name, title, caption, high_good, span, false, {}, {}, {}, 0.0, 1.0};
        KernelEstimate e = kernel_estimate(mr.win, d.x, d.y, &w, include, mr.h_mol, include != nullptr);
        m.value = std::move(e.value);
        if (include) {
            m.state = state_of(&e.n_eff, kMinMolNeff);
            m.n_eff = std::move(e.n_eff);
        } else {
            m.state = state_of(nullptr, 0.0);
        }
        add(std::move(m));
    };

    std::vector<float> w(n);
    for (int i = 0; i < n; ++i) w[i] = a[i] == 0 ? 1.0f : 0.0f;
    mol_map("noise", "Noise fraction", "Share of molecules not assigned to any cell. High in sparse tissue and at "
            "edges; high inside dense tissue suggests too small a scale or a poor noise model.",
            w, nullptr, false, {0.0, 0.3});
    std::vector<uint8_t> assigned(n);
    for (int i = 0; i < n; ++i) assigned[i] = a[i] > 0;
    if (c.in.assignment_confidence && static_cast<int>(c.in.assignment_confidence->size()) == n) {
        for (int i = 0; i < n; ++i) w[i] = static_cast<float>((*c.in.assignment_confidence)[i]);
        mol_map("assign_conf", "Assignment confidence", "Mean over assigned molecules of the share of the last "
                "iterations that agree with the final cell. Low values mark unstable boundaries.",
                w, &assigned, true, {0.6, 1.0});
    }
    for (int i = 0; i < n; ++i) w[i] = static_cast<float>(d.confidence[i]);
    mol_map("mol_conf", "Molecule confidence", "Mean molecule confidence of the noise model (before segmentation).",
            w, nullptr, true, {0.5, 1.0});

    // Cell-level maps over the centroids of the cells with >= min_molecules_per_cell.
    const CellTable& ct = c.cells;
    if (mr.n_cells > 0) {
        KernelEstimate all = kernel_estimate(mr.win, mr.cell_x, mr.cell_y, nullptr, nullptr, mr.h_cell, true);
        q.cell_n_eff = all.n_eff;
        auto cell_map = [&](const std::string& name, const std::string& title, const std::string& caption,
                            const std::vector<double>& col, bool high_good, std::pair<double, double> span) {
            std::vector<float> cw(mr.n_cells);
            std::vector<uint8_t> inc(mr.n_cells);
            for (int j = 0; j < mr.n_cells; ++j) {
                const double v = col[mr.cell_index[j]];
                inc[j] = std::isfinite(v);
                cw[j] = inc[j] ? static_cast<float>(v) : 0.0f;
            }
            QcMap m{name, title, caption, high_good, span, true, {}, {}, {}, 0.0, 1.0};
            KernelEstimate e = kernel_estimate(mr.win, mr.cell_x, mr.cell_y, &cw, &inc, mr.h_cell, true);
            m.value = std::move(e.value);
            m.state = state_of(&e.n_eff, kMinCellNeff);
            m.n_eff = std::move(e.n_eff);
            add(std::move(m));
        };
        if (ct.has_purity) {
            cell_map("purity", "Cell purity", "Kernel-weighted mean <code>max_cluster_frac</code> of the cells (share of "
                     "the most frequent molecule cluster in a cell). Low values suggest admixture of neighbouring cells "
                     "or doublets.", ct.purity, true, {0.6, 1.0});
        }
        cell_map("n_mols", "Molecules per cell", "Kernel-weighted mean number of molecules per cell.", ct.n, true,
                 {NAN, NAN});
        {
            QcMap m{"cell_density", "Cell density", "Cells per 10<sup>4</sup> µm² (100 × 100 µm): kernel density of the "
                    "cell centroids. Very high values next to normal ones suggest over-segmentation.",
                    false, {NAN, NAN}, true, {}, {}, {}, 0.0, 1.0};
            m.value.resize(NP);
            for (size_t k = 0; k < NP; ++k) m.value[k] = all.density[k] * 1e4f;
            m.state = state_of(nullptr, 0.0);
            add(std::move(m));
        }
        std::string area_cap = "Kernel-weighted mean convex-hull area of the cells, µm².";
        if (c.in.scale > 0) area_cap += " Expected from the scale: π·scale² = " + fmt("%.0f", kPi * c.in.scale * c.in.scale) + " µm².";
        cell_map("area", "Cell area", area_cap, ct.area, false, {NAN, NAN});
    }
    const PriorStats ps = prior_stats(c);
    if (ps.present) {
        std::vector<uint8_t> labelled(n);
        for (int i = 0; i < n; ++i) {
            labelled[i] = std::isfinite(ps.mol_agree[i]);
            w[i] = labelled[i] ? static_cast<float>(ps.mol_agree[i]) : 0.0f;
        }
        mol_map("prior", "Prior agreement", "Share of the molecules with a prior label that are in the Baysor cell "
                "holding most of their prior cell.", w, &labelled, true, {0.5, 1.0});
    }
    if (c.has_clusters) {
        // Dominant cluster of the assigned molecules: arg max of the kernel shares.
        std::vector<float> best(NP, -1.0f);
        q.dominant.assign(NP, -1);
        for (int k = 1; k <= c.n_clusters; ++k) {
            for (int i = 0; i < n; ++i) w[i] = (*c.in.molecule_clusters)[i] == k ? 1.0f : 0.0f;
            KernelEstimate e = kernel_estimate(mr.win, d.x, d.y, &w, &assigned, mr.h_mol, false);
            for (size_t px = 0; px < NP; ++px) {
                if (std::isfinite(e.value[px]) && e.value[px] > best[px]) { best[px] = e.value[px]; q.dominant[px] = k - 1; }
            }
        }
        for (size_t px = 0; px < NP; ++px) if (!mr.tissue[px]) q.dominant[px] = -1;
    }

    // ---- gallery: worst spots per map + random tissue spots ---------------
    // Candidates: supported tissue pixels with at least half the median
    // tissue molecule density, whose surroundings (a box of half an inset)
    // are >= 90% tissue, so that the insets do not sit on tissue edges.
    const int W = mr.win.width, H = mr.win.height;
    const double p = mr.win.um_per_px, side = c.inset_side;
    std::vector<double> tissue_density;
    for (size_t k = 0; k < NP; k += std::max<size_t>(1, NP / 1000000)) if (mr.tissue[k]) tissue_density.push_back(mr.mol_density[k]);
    const double dense = 0.5 * (tissue_density.empty() ? 0.0 : finite_quantile(tissue_density, 0.5));
    std::vector<int64_t> sat(static_cast<size_t>(W + 1) * (H + 1), 0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            sat[static_cast<size_t>(y + 1) * (W + 1) + x + 1] = mr.tissue[static_cast<size_t>(y) * W + x] +
                sat[static_cast<size_t>(y) * (W + 1) + x + 1] + sat[static_cast<size_t>(y + 1) * (W + 1) + x] -
                sat[static_cast<size_t>(y) * (W + 1) + x];
        }
    }
    const int r = std::max(1, static_cast<int>(side / 4 / p));
    std::vector<uint8_t> cand(NP, 0);
    int n_interior = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t k = static_cast<size_t>(y) * W + x;
            if (!mr.tissue[k] || mr.mol_density[k] < dense) continue;
            const int x0 = std::max(0, x - r), x1 = std::min(W, x + r + 1), y0 = std::max(0, y - r), y1 = std::min(H, y + r + 1);
            const int64_t t = sat[static_cast<size_t>(y1) * (W + 1) + x1] - sat[static_cast<size_t>(y0) * (W + 1) + x1] -
                              sat[static_cast<size_t>(y1) * (W + 1) + x0] + sat[static_cast<size_t>(y0) * (W + 1) + x0];
            const bool interior = t >= 0.9 * (2 * r + 1) * (2 * r + 1);
            cand[k] = interior ? 2 : 1;
            n_interior += interior;
        }
    }
    const uint8_t level = n_interior > 0 ? 2 : 1;
    auto cx_of = [&](size_t k) { return mr.win.x0 + (static_cast<double>(k % W) + 0.5) * p; };
    auto cy_of = [&](size_t k) { return mr.win.y0 + (static_cast<double>(k / W) + 0.5) * p; };
    auto overlaps = [&](double cx, double cy) {
        for (const auto& in : q.insets) {
            const double ox = in.win.x0 + side / 2, oy = in.win.y0 + side / 2;
            if (std::max(std::abs(ox - cx), std::abs(oy - cy)) < 0.6 * side) return true;
        }
        return false;
    };
    auto add_inset = [&](size_t k, const std::string& title) {
        Inset in;
        in.win = centered_window(cx_of(k), cy_of(k), side, c.st.inset_px);
        in.title = title;
        in.detail = window_composition_note(c, in.win);
        q.insets.push_back(std::move(in));
    };
    struct Rule { std::string name; bool want_max; std::string label; };
    const std::vector<Rule> rules = {
        {"noise", true, "Highest noise fraction"},
        {"assign_conf", false, "Lowest assignment confidence"},
        {"purity", false, "Lowest cell purity"},
        {"prior", false, "Lowest prior agreement"},
        {"area", true, "Largest cells"},
        {"n_mols", false, "Fewest molecules per cell"},
        {"cell_density", true, "Highest cell density"},
        {"mol_conf", false, "Lowest molecule confidence"},
    };
    for (const auto& rule : rules) {
        const auto it = std::find_if(q.maps.begin(), q.maps.end(), [&](const QcMap& m) { return m.name == rule.name; });
        if (it == q.maps.end()) continue;
        const QcMap& m = *it;
        size_t best = NP;
        for (size_t k = 0; k < NP; ++k) {
            if (cand[k] < level || m.state[k] != kMapOk || !std::isfinite(m.value[k])) continue;
            if (best < NP && !(rule.want_max ? m.value[k] > m.value[best] : m.value[k] < m.value[best])) continue;
            if (overlaps(cx_of(k), cy_of(k))) continue;
            best = k;
        }
        if (best == NP) continue;
        const std::vector<float>& ne = !m.n_eff.empty() ? m.n_eff : (m.cell_level ? q.cell_n_eff : mr.mol_n_eff);
        const std::string support = m.cell_level ? "n_eff " + fmt("%.1f", ne[best]) + " cells"
                                                 : "≈ " + format_number(std::round(ne[best])) + " molecules";
        add_inset(best, rule.label + ": " + format_number(m.value[best]) + " (" + support + " in the kernel)");
    }
    {
        std::vector<size_t> tissue;
        for (size_t k = 0; k < NP; ++k) if (cand[k] >= level) tissue.push_back(k);
        std::mt19937 rng(42);
        int added = 0;
        for (int attempt = 0; attempt < 400 && added < c.st.n_random_qc_insets && !tissue.empty(); ++attempt) {
            const size_t k = tissue[rng() % tissue.size()];
            if (overlaps(cx_of(k), cy_of(k))) continue;
            add_inset(k, "Random tissue spot");
            ++added;
        }
    }
    return q;
}

std::string segmentation_report_html(Context& c, const QcPlan& plan) {
    const MoleculeData& d = c.d;
    const int n = d.n_molecules();
    const auto& a = *c.in.assignment;
    const CellTable& ct = c.cells;
    const double min_n = std::max(1, c.in.min_molecules_per_cell);
    const double expected_area = c.in.scale > 0 ? kPi * c.in.scale * c.in.scale : NAN;

    // ---- summary numbers ------------------------------------------------
    int n_noise = 0;
    for (int v : a) n_noise += v == 0;
    const double noise_frac = static_cast<double>(n_noise) / std::max(1, n);
    std::vector<double> nmol, areas, elong, dens, pur, cac;
    int n_cells_all = ct.size(), n_cells = 0;
    for (int i = 0; i < ct.size(); ++i) {
        if (!(ct.n[i] >= min_n)) continue;
        ++n_cells;
        nmol.push_back(ct.n[i]);
        areas.push_back(ct.area[i]);
        elong.push_back(ct.elongation[i]);
        dens.push_back(ct.density[i]);
        if (ct.has_purity) pur.push_back(ct.purity[i]);
        if (ct.has_assign_conf) cac.push_back(ct.assign_conf[i]);
    }
    std::vector<double> mol_ac;
    if (c.in.assignment_confidence && static_cast<int>(c.in.assignment_confidence->size()) == n) {
        for (int i = 0; i < n; ++i) if (a[i] > 0) mol_ac.push_back((*c.in.assignment_confidence)[i]);
    }
    const double med_n = finite_quantile(nmol, 0.5), med_area = finite_quantile(areas, 0.5);
    const double med_pur = finite_quantile(pur, 0.5), med_ac = finite_quantile(mol_ac, 0.5);
    double frac_low_ac = NAN;
    if (!mol_ac.empty()) {
        int k = 0;
        for (double v : mol_ac) k += v < 0.5;
        frac_low_ac = static_cast<double>(k) / mol_ac.size();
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
    const PriorStats ps = prior_stats(c);

    // Convergence from the cell-count trace.
    std::vector<ChartLine> conv_lines;
    size_t main_line = 0;
    double drift = NAN;
    int drift_iters = 0;
    int n_iters = 0;
    if (c.in.n_components_trace && !c.in.n_components_trace->empty()) {
        const auto& tr = *c.in.n_components_trace;
        n_iters = static_cast<int>(tr.size());
        std::vector<int> thr;
        for (const auto& [t, _] : tr.back()) thr.push_back(t);
        std::sort(thr.begin(), thr.end());
        for (size_t ti = 0; ti < thr.size(); ++ti) {
            ChartLine L{"≥ " + std::to_string(thr[ti]) + " molecules", to_hex(categorical_color(static_cast<int>(ti))), {}, {}};
            for (int it = 0; it < n_iters; ++it) {
                auto f = tr[it].find(thr[ti]);
                if (f == tr[it].end()) continue;
                L.x.push_back(it + 1);
                L.y.push_back(f->second);
            }
            conv_lines.push_back(std::move(L));
        }
        // Drift of the cells above min_molecules_per_cell (or the nearest
        // threshold) over the last 10% of iterations.
        main_line = 0;
        for (size_t ti = 0; ti < thr.size(); ++ti) {
            if (std::abs(thr[ti] - min_n) < std::abs(thr[main_line] - min_n)) main_line = ti;
        }
        const ChartLine main = conv_lines.empty() ? ChartLine{} : conv_lines[main_line];
        if (main.y.size() >= 10) {
            const size_t k0 = main.y.size() - std::max<size_t>(3, main.y.size() / 10);
            const double y0 = main.y[k0], y1 = main.y.back();
            drift = std::abs(y1 - y0) / std::max(1.0, y1);
            drift_iters = static_cast<int>(main.y.size() - k0);
        }
        // Reuse the run's own stability statistic (last 100 iterations) when
        // it is available; the report-only fallback above uses the last 10%.
        if (c.in.stability && c.in.stability->has_drift()) {
            drift = c.in.stability->cell_drift;
            drift_iters = c.in.stability->drift_iters;
        }
    }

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
    if (std::isfinite(drift) && drift > 0.05) {
        const std::string over = drift_iters > 0
                                     ? "the last " + std::to_string(drift_iters) + " iterations"
                                     : "the last 10% of iterations";
        warns.push_back({1, "The cell count changed by " + fmt("%.0f", 100 * drift) + "% over " + over +
                                ". This is normal for Baysor's stochastic optimisation; more iterations "
                                "change the result but are not expected to improve it."});
    }
    {
        // Share of the supported tissue area with more than half of the molecules marked as noise.
        for (const QcMap& m : plan.maps) {
            if (m.name != "noise") continue;
            size_t k = 0, total = 0;
            for (size_t px = 0; px < m.value.size(); ++px) {
                if (m.state[px] != kMapOk) continue;
                ++total;
                k += m.value[px] > 0.5f;
            }
            if (total > 0 && k > 0.1 * total) {
                warns.push_back({1, fmt("%.0f", 100.0 * k / total) + "% of the tissue area has more than half of the "
                                    "molecules marked as noise (see the noise-fraction map)."});
            }
        }
    }

    // ---- page ---------------------------------------------------------------
    std::string h = page_head("Baysor segmentation QC report");
    h += "<header class=\"top\"><b>Baysor segmentation QC report</b>" +
         nav({{"qc-summary", "Summary"}, {"qc-maps", "QC maps"}, {"qc-dist", "Distributions"},
              {"qc-gallery", "Gallery"}, {"qc-conv", "Convergence"}, {"qc-manifold", "NCV manifold"}}) +
         "</header><main>";

    std::vector<std::pair<std::string, std::string>> rows;
    if (!c.in.input_path.empty()) rows.push_back({"Input", esc(c.in.input_path)});
    rows.push_back({"Molecules / genes", format_number(n) + " / " + std::to_string(d.n_genes())});
    rows.push_back({"Cells", count_text(n_cells) + " with ≥ " + fmt("%.0f", min_n) +
                                 " molecules; these are the cells of the warnings, maps and distributions below"});
    rows.push_back({"Cells in the outputs", count_text(n_cells_all) + " rows in <code>segmentation_cell_stats.csv</code>, " +
                                         "one per final cell (the count matrix and the loom hold the same cells), including " +
                                         count_text(n_cells_all - n_cells) + " smaller fragments with fewer than " +
                                         fmt("%.0f", min_n) + " molecules"});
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
        for (const char* name : {QC_FLAG_FRAGMENT_PRIOR, QC_FLAG_FRAGMENT_UNSTABLE, QC_FLAG_MERGED_PRIOR,
                                 QC_FLAG_ADMIXED}) {
            const auto it = q.per_flag.find(name);
            if (it == q.per_flag.end() || it->second == 0) continue;
            per_flag += (per_flag.empty() ? "" : ", ") + std::string("<code>") + name + "</code> " +
                        std::to_string(it->second);
        }
        if (!per_flag.empty()) v += ": " + per_flag;
        rows.push_back({"QC flags", v + " (<code>qc_flags</code> column of the cell statistics)"});
    }
    if (ps.present) {
        rows.push_back({"Prior", fmt("%.1f", 100 * ps.agreement) + "% of prior-labelled molecules agree; " +
                                     std::to_string(ps.n_split) + " of " + std::to_string(ps.n_prior) +
                                     " prior cells split (≥ 2 Baysor cells with ≥ 20% each); " +
                                     std::to_string(ps.n_merged_cells) + " Baysor cells merge ≥ 2 prior cells"});
    }
    if (c.in.scale > 0) rows.push_back({"Scale", fmt("%.3g", c.in.scale) + " µm (scale_std " + esc(c.in.scale_std) + ")"});
    if (n_iters > 0) {
        std::string it = std::to_string(n_iters);
        if (std::isfinite(drift)) {
            const std::string over = drift_iters > 0
                                         ? "the last " + std::to_string(drift_iters) + " iterations"
                                         : "the last 10% of iterations";
            it += "; cell count change over " + over + ": " + fmt("%.1f", 100 * drift) + "%";
        }
        if (c.in.stability && c.in.stability->plateau_iter >= 0) {
            it += "; " + esc(format_auto_stop(*c.in.stability));
        }
        rows.push_back({"Iterations", it});
    }
    rows.push_back({"QC maps", "Gaussian kernels: h = " + fmt("%.2f", c.mr->h_mol) + " µm for molecule maps, h = " +
                                   fmt("%.2f", c.mr->h_cell) + " µm for cell maps; " +
                                   fmt("%.2f", c.mr->win.um_per_px) + " µm/px (" + std::to_string(c.mr->win.width) +
                                   " × " + std::to_string(c.mr->win.height) + " px)"});
    if (!c.in.command.empty()) rows.push_back({"Command", "<code>" + esc(c.in.command) + "</code>"});
    h += folded_summary("qc-summary", kv_table(rows), warns);
    h += "<p class=\"note\">Molecule colours, stain overlays and the whole-dataset view are in "
         "<code>dataset_report.html</code>.</p>";

    // Maps.
    {
        const MapRaster& mr = *c.mr;
        h += "<h2 id=\"qc-maps\">QC maps</h2>";
        std::string maps_note =
             "Each map shows one QC quantity over the tissue; <b>yellow is always the worse end</b>, so scan for "
             "yellow patches and compare the maps at the same spot. Transparent means outside tissue and grey means "
             "too little data in the kernel, so grey is not a value. Tap or hover the map for the value and its "
             "support; chips or thumbnails switch the map, drag to pan, pinch or scroll to zoom, double-tap to "
             "reset, and <i>cell outlines</i> draws the cell boundaries of the run over the map. The red numbered "
             "boxes are the gallery insets below: click one to jump to it. Smooth "
             "Gaussian-kernel estimates (see <a href=\"" + docs_url("reports", "maps") +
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
        std::vector<MapLayer> layers;
        for (const QcMap& m : plan.maps) {
            MapLayer L;
            L.key = m.name;
            L.title = m.title;
            L.caption = m.caption;
            L.index = map_index_image(m.value, m.state, mr.win.width, mr.win.height, m.lo, m.hi);
            L.palette = m.high_good ? 'r' : 'v';
            L.lo = m.lo;
            L.hi = m.hi;
            L.support = m.cell_level ? "cell" : "mol";
            L.legend = svg_colorbar(m.lo, m.hi, m.high_good) +
                       "<span class=\"cap\"><span class=\"sw\" style=\"background:#d6d6d6\"></span>low support</span>";
            if (m.name == "cell_density") L.unit = " cells / 10⁴ µm²";
            if (m.name == "area") L.unit = " µm²";
            layers.push_back(std::move(L));
        }
        if (!plan.dominant.empty()) {
            MapLayer L;
            L.key = "dominant";
            L.title = "Dominant cluster";
            L.caption = "Molecule cluster with the largest kernel share among the assigned molecules (h = " +
                        fmt("%.2f", mr.h_mol) + " µm).";
            L.index = Image8(mr.win.width, mr.win.height, 1, kMapOutside);
            for (size_t k = 0; k < plan.dominant.size(); ++k) {
                if (plan.dominant[k] >= 0) L.index.pixels[k] = static_cast<uint8_t>(std::min(plan.dominant[k], kMapLevels - 1));
            }
            L.palette = 'c';
            L.support = "mol";
            L.legend = "<span class=\"legend\">";
            for (int k = 1; k <= c.n_clusters; ++k) {
                L.legend += "<span><span class=\"sw\" style=\"background:" + to_hex(categorical_color(k - 1)) + "\"></span>" +
                            std::to_string(k) + "</span>";
            }
            L.legend += "</span>";
            layers.push_back(std::move(L));
        }
        std::vector<SupportLayer> supports;
        supports.push_back(make_support_layer("mol", "molecules in the kernel", mr.mol_n_eff, mr.win.width, mr.win.height));
        if (!plan.cell_n_eff.empty()) {
            supports.push_back(make_support_layer("cell", "effective cells in the kernel", plan.cell_n_eff,
                                                  mr.win.width, mr.win.height));
        }
        h += figure_block("qc-maps", maps_note,
                          map_viewer("qc-mapv", mr.win, layers, supports, plan.insets, "qc-inset-",
                                     c.st.map_tile, &c.polys));
    }

    // Distributions.
    h += "<h2 id=\"qc-dist\">Distributions</h2>";
    h += "<h3 id=\"qc-cells\">Cell statistics</h3>";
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
            "Each card is one distribution over the same cells, those with at least " + fmt("%.0f", min_n) +
                " molecules. Expect one hump per card, a cell area near π·scale² and a purity near 1. A second "
                "hump at small areas means fragments, a long tail at large areas means merged cells, and a "
                "molecules-per-cell distribution that piles up at the threshold means several cells are cut short. "
                "Long tails are cut at the 99.5th percentile, and the red marker on cell area is π·scale².",
            grid);
    }
    h += "<h3 id=\"qc-conf\">Confidence</h3>";
    {
        std::string grid = "<div class=\"grid\">";
        if (!mol_ac.empty()) {
            ChartOptions o;
            o.title = "Assignment confidence (assigned molecules)";
            o.x_label = "confidence";
            o.y_label = "molecules";
            o.log_y = true;
            grid += "<div class=\"card\">" + svg_histogram(histogram_bins(mol_ac, 40, 0.0, 1.0), o) + "</div>";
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
            "These cards are the noise model and how far it is trusted: the assignment confidence of the assigned "
            "molecules, the molecule confidence of all molecules, and the fit of the noise model itself. Both "
            "confidence histograms should peak near 1, and the y axis is logarithmic, so small bars still count. A "
            "large mass below 0.5 means unstable boundaries or more background than the model removes; in the fit, "
            "two separated humps mean the distances do distinguish cells from background, and curves that miss the "
            "bars mean they do not.",
            grid);
    }

    // Gallery. Its spots are located on the QC maps above (the numbered red
    // boxes), so the gallery needs no second, coarser overview of its own.
    h += "<h2 id=\"qc-gallery\">Gallery</h2>";
    {
        std::vector<std::pair<std::string, std::string>> mm;
        if (c.has_clusters) mm.push_back({"cluster", "cluster (noise grey)"});
        if (c.has_ncv) mm.push_back({"ncv", "NCV colour"});
        if (mm.empty()) mm.push_back({"gene", "molecules"});
        std::string gal = layer_controls(c, "#qc-gal, #lightbox", "qcg", mm, !c.polys.empty());
        gal += "<div id=\"qc-gal\">" + inset_gallery(c, plan.insets, "qc-inset-") + "</div>";
        if (c.has_clusters) {
            gal += "<div class=\"legend\"><span class=\"cap\">Clusters:</span>";
            for (int k = 1; k <= c.n_clusters; ++k) {
                gal += "<span><span class=\"sw\" style=\"background:" + to_hex(categorical_color(k - 1)) + "\"></span>" +
                       std::to_string(k) + "</span>";
            }
            gal += "<span><span class=\"sw\" style=\"background:#a0a0a0\"></span>noise</span></div>";
        }
        h += figure_block(
            "qc-gallery",
            "Each inset is a full-resolution crop at the worst spot of one QC map, or at a random tissue spot, "
            "with the reason and the value in the caption. Read it against its map: outlines that cut through a "
            "group of molecules, or many grey noise molecules, confirm the map value at full resolution. The worst "
            "spots show where to look, not how common a problem is, so use the maps for that and the numbered red "
            "boxes on the QC maps for location (click a box to come back here). Only supported tissue pixels with "
            "at least half the median molecule density and at least 90% tissue around them (half an inset) are "
            "used, so tissue edges do not dominate. Click an inset to open it in a zoomable view; the controls "
            "switch molecules and stains.",
            gal);
    }

    // Convergence.
    h += "<h2 id=\"qc-conv\">Convergence</h2>";
    std::string conv_note =
        "Read the three charts together: the first counts cells above each size threshold per iteration, the "
        "second how much that count changes every 3 iterations (cells are split every third iteration), and the "
        "third how the molecule clustering settles. A good run flattens: the change falls towards the sampling "
        "noise and the lines stop drifting, while a change that never falls, or a cell count that still climbs at "
        "the end, means more iterations or a different scale. Hover or tap for a crosshair with the value of every "
        "series, drag or scroll (or pinch) to zoom the x axis, and the y axis rescales to the range; double-click "
        "or reset restores the full range, and every chart zooms on its own. ";
    if (c.in.stability && (c.in.stability->has_change() || c.in.stability->has_drift())) {
        const BmmStabilityStats& s = *c.in.stability;
        conv_note += "The loop is stochastic and does not reach a fixed point. ";
        const std::string reass = format_reassignment(s);
        if (!reass.empty()) conv_note += reass + ". ";
        conv_note += drift_note(s) + "The final assignment is a majority vote over the last " +
                     std::to_string(s.history_window) + " iterations.";
        const std::string auto_stop = format_auto_stop(s);
        if (!auto_stop.empty()) conv_note += " " + esc(auto_stop) + ".";
    }
    h += "<div class=\"fig\" data-fig=\"qc-convergence\">" + how_to_read(conv_note);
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
    if (c.in.clustering && !c.in.clustering->diffs.empty() &&
        c.in.clustering->diffs.size() == c.in.clustering->change_fracs.size()) {
        const auto& cr = *c.in.clustering;
        ChartLine l1{"max prob. difference", "#4e79a7", {}, {}}, l2{"molecules changed", "#f28e2b", {}, {}};
        for (size_t i = 0; i < cr.diffs.size(); ++i) {
            l1.x.push_back(i + 1); l1.y.push_back(100 * cr.diffs[i]);
            l2.x.push_back(i + 1); l2.y.push_back(100 * cr.change_fracs[i]);
        }
        ChartOptions o;
        o.title = "Molecule clustering convergence";
        o.x_label = "iteration";
        o.y_label = "%";
        o.interactive = true;
        h += "<div class=\"card\">" + svg_line_chart({l1, l2}, o) + "</div>";
    }
    h += "</div></div>";

    // NCV manifold.
    if (c.in.ncv_report && !c.in.ncv_report->sample_ids.empty() &&
        c.in.ncv_report->sample_ids.size() == c.in.ncv_report->sample_umap_x.size() &&
        c.in.ncv_report->sample_ids.size() == c.in.ncv_report->sample_umap_y.size()) {
        const auto& nr = *c.in.ncv_report;
        std::vector<double> ux = nr.sample_umap_x, uy = nr.sample_umap_y;
        const BBox ub = points_bbox(ux, uy);
        const double s = std::max(ub.width(), ub.height());
        BBox sq{ub.xmin - 0.02 * s, ub.ymin - 0.02 * s, ub.xmin + 1.02 * s, ub.ymin + 1.02 * s};
        const RasterWindow w = window_for_bbox(sq, sq.width() / 900.0);
        std::vector<int> ids(ux.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<uint32_t> ncv(ux.size()), clu(ux.size());
        for (size_t i = 0; i < ux.size(); ++i) {
            const int m = nr.sample_ids[i];
            ncv[i] = c.has_ncv ? c.ncv_rgb[m] : 0x4e79a7;
            clu[i] = c.has_clusters ? c.cluster_rgb[m] : 0x4e79a7;
        }
        h += "<h2 id=\"qc-manifold\">NCV manifold</h2>";
        std::string manif = "<div class=\"grid\" style=\"--min:420px\">";
        manif += "<div class=\"card\"><h4>NCV colour</h4><img class=\"plain\" alt=\"\" src=\"" +
                 png_data_uri(render_molecules(w, ux, uy, ncv, ids, 1)) + "\"></div>";
        if (c.has_clusters) {
            manif += "<div class=\"card\"><h4>Molecule cluster</h4><img class=\"plain\" alt=\"\" src=\"" +
                     png_data_uri(render_molecules(w, ux, uy, clu, ids, 1)) + "\"></div>";
        }
        manif += "</div>";
        h += figure_block(
            "qc-manifold",
            "Each dot is one anchor molecule used to fit the NCV colours, placed by its neighbourhood composition, "
            "so dots close together have a similar gene composition. The two cards colour the same dots by NCV "
            "colour and by molecule cluster. Colour regions that stay together with the dots mean the embedding "
            "and the clustering agree; one cluster scattered over the whole manifold means its boundary is "
            "arbitrary.",
            manif);
    }
    h += "</main>" + page_tail();
    return h;
}

} // namespace baysor::report
