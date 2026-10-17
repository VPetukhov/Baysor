#include "report_internal.h"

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

double median_of(std::vector<double> v) {
    return finite_quantile(v, 0.5);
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

} // namespace

QcPlan plan_segmentation_report(const Context& c) {
    QcPlan q;
    const MoleculeData& d = c.d;
    const int n = d.n_molecules();
    const double area = c.box.width() * c.box.height();
    const double bin = std::max(c.st.qc_min_bin_um, std::sqrt(area / c.st.qc_max_bins));
    q.grid = make_grid(c.box, bin);
    const Grid& g = q.grid;
    q.mol_bin = grid_cells(g, d.x, d.y);
    const auto& a = *c.in.assignment;

    std::vector<double> cnt(g.size(), 0.0);
    for (int i = 0; i < n; ++i) if (q.mol_bin[i] >= 0) cnt[q.mol_bin[i]] += 1;
    std::vector<double> nz;
    for (double v : cnt) if (v > 0) nz.push_back(v);
    const double support = std::max(20.0, 0.2 * (nz.empty() ? 0.0 : finite_quantile(nz, 0.5)));

    auto mol_mean = [&](auto value_fn, auto use_fn) {
        std::vector<double> s(g.size(), 0.0), k(g.size(), 0.0);
        for (int i = 0; i < n; ++i) {
            const int b = q.mol_bin[i];
            if (b < 0 || !use_fn(i)) continue;
            s[b] += value_fn(i);
            k[b] += 1;
        }
        for (int b = 0; b < g.size(); ++b) s[b] = (cnt[b] >= support && k[b] >= 5) ? s[b] / k[b] : NAN;
        return s;
    };
    auto add = [&](const std::string& name, const std::string& title, const std::string& caption,
                   std::vector<double> v, bool high_good, std::pair<double, double> span = {NAN, NAN}) {
        q.names.push_back(name);
        q.titles.push_back(title);
        q.captions.push_back(caption);
        q.values.push_back(std::move(v));
        q.reverse.push_back(high_good);
        q.span.push_back(span);
    };

    add("noise", "Noise fraction", "Fraction of molecules not assigned to any cell. High in sparse tissue and at "
        "edges; high inside dense tissue suggests too small a scale or a poor noise model.",
        mol_mean([&](int i) { return a[i] == 0 ? 1.0 : 0.0; }, [](int) { return true; }), false, {0.0, 0.3});
    if (c.in.assignment_confidence && static_cast<int>(c.in.assignment_confidence->size()) == n) {
        const auto& ac = *c.in.assignment_confidence;
        add("assign_conf", "Assignment confidence", "Mean over assigned molecules of the fraction of the last "
            "iterations that agree with the final cell. Low values mark unstable boundaries.",
            mol_mean([&](int i) { return ac[i]; }, [&](int i) { return a[i] > 0; }), true, {0.6, 1.0});
    }
    add("mol_conf", "Molecule confidence", "Mean molecule confidence of the noise model (before segmentation).",
        mol_mean([&](int i) { return d.confidence[i]; }, [](int) { return true; }), true, {0.5, 1.0});

    // Cell-level metrics, binned by centroid; only cells with >= min_molecules_per_cell.
    const CellTable& ct = c.cells;
    const double min_n = std::max(1, c.in.min_molecules_per_cell);
    std::vector<std::vector<double>> by_bin_n(g.size()), by_bin_area(g.size()), by_bin_pur(g.size());
    std::vector<double> ncell(g.size(), 0.0);
    for (int i = 0; i < ct.size(); ++i) {
        if (!(ct.n[i] >= min_n)) continue;
        const int b = g.cell(ct.x[i], ct.y[i]);
        if (b < 0) continue;
        ncell[b] += 1;
        by_bin_n[b].push_back(ct.n[i]);
        by_bin_area[b].push_back(ct.area[i]);
        if (ct.has_purity) by_bin_pur[b].push_back(ct.purity[i]);
    }
    auto cell_stat = [&](const std::vector<std::vector<double>>& bb, bool mean) {
        std::vector<double> v(g.size(), NAN);
        for (int b = 0; b < g.size(); ++b) {
            if (cnt[b] < support || bb[b].size() < 2) continue;
            if (mean) {
                double s = 0; int k = 0;
                for (double x : bb[b]) if (std::isfinite(x)) { s += x; ++k; }
                v[b] = k > 0 ? s / k : NAN;
            } else {
                v[b] = median_of(bb[b]);
            }
        }
        return v;
    };
    if (ct.size() > 0) {
        if (ct.has_purity) {
            add("purity", "Cell purity", "Mean <code>max_cluster_frac</code> of the cells (share of the most frequent "
                "molecule cluster in a cell). Low values suggest admixture of neighbouring cells or doublets.",
                cell_stat(by_bin_pur, true), true, {0.6, 1.0});
        }
        add("n_mols", "Molecules per cell", "Median number of molecules of the cells with centroids in the bin.",
            cell_stat(by_bin_n, false), true);
        std::vector<double> dens(g.size(), NAN);
        for (int b = 0; b < g.size(); ++b) if (cnt[b] >= support) dens[b] = ncell[b] / (bin * bin) * 1e4;
        add("cell_density", "Cell density", "Cells per 10<sup>4</sup> µm² (100 × 100 µm). Very high values next to "
            "normal ones suggest over-segmentation.", dens, false);
        std::string area_cap = "Median convex-hull area of the cells, µm².";
        if (c.in.scale > 0) area_cap += " Expected from the scale: π·scale² = " + fmt("%.0f", kPi * c.in.scale * c.in.scale) + " µm².";
        add("area", "Cell area", area_cap, cell_stat(by_bin_area, false), false);
    }
    const PriorStats ps = prior_stats(c);
    if (ps.present) {
        add("prior", "Prior agreement", "Share of the molecules with a prior label that are in the Baysor cell holding "
            "most of their prior cell.", mol_mean([&](int i) { return ps.mol_agree[i]; },
                                                  [&](int i) { return std::isfinite(ps.mol_agree[i]); }), true, {0.5, 1.0});
    }

    // ---- gallery: worst spots per metric + random tissue spots -----------
    std::vector<double> sup;
    for (double v : cnt) if (v >= support) sup.push_back(v);
    const double dense = 0.5 * (sup.empty() ? 0.0 : finite_quantile(sup, 0.5));
    // Candidate spots: dense bins whose 8 neighbours are tissue too, so that
    // the insets do not sit on tissue edges (any dense bin if there are none).
    std::vector<uint8_t> spot(g.size(), 0);
    int n_interior = 0;
    for (int b = 0; b < g.size(); ++b) {
        if (cnt[b] < std::max(support, dense)) continue;
        const int bx = b % g.nx, by = b / g.nx;
        bool interior = bx > 0 && by > 0 && bx + 1 < g.nx && by + 1 < g.ny;
        for (int dy = -1; dy <= 1 && interior; ++dy)
            for (int dx = -1; dx <= 1 && interior; ++dx)
                interior = cnt[(by + dy) * g.nx + bx + dx] >= support;
        spot[b] = interior ? 2 : 1;
        n_interior += interior;
    }
    const uint8_t spot_level = n_interior > 0 ? 2 : 1;
    const double side = c.inset_side;
    auto overlaps = [&](double cx, double cy) {
        for (const auto& in : q.insets) {
            const double ox = in.win.x0 + side / 2, oy = in.win.y0 + side / 2;
            if (std::max(std::abs(ox - cx), std::abs(oy - cy)) < 0.6 * side) return true;
        }
        return false;
    };
    auto add_inset = [&](int b, const std::string& title) {
        Inset in;
        in.win = centered_window(g.center_x(b), g.center_y(b), side, c.st.inset_px);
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
    for (const auto& r : rules) {
        const auto it = std::find(q.names.begin(), q.names.end(), r.name);
        if (it == q.names.end()) continue;
        const size_t mi = static_cast<size_t>(it - q.names.begin());
        const auto& v = q.values[mi];
        std::vector<int> order;
        for (int b = 0; b < g.size(); ++b) if (std::isfinite(v[b]) && spot[b] >= spot_level) order.push_back(b);
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return r.want_max ? v[x] > v[y] : v[x] < v[y]; });
        for (int b : order) {
            if (overlaps(g.center_x(b), g.center_y(b))) continue;
            add_inset(b, r.label + ": " + format_number(v[b]) + " (" + fmt("%.0f", bin) + " µm bin)");
            break;
        }
    }
    {
        std::vector<int> tissue;
        for (int b = 0; b < g.size(); ++b) if (spot[b] >= spot_level) tissue.push_back(b);
        std::mt19937 rng(42);
        int added = 0;
        for (int attempt = 0; attempt < 200 && added < c.st.n_random_qc_insets && !tissue.empty(); ++attempt) {
            const int b = tissue[rng() % tissue.size()];
            if (overlaps(g.center_x(b), g.center_y(b))) continue;
            add_inset(b, "Random tissue spot");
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
        warns.push_back({1, "The number of cells still changed by " + fmt("%.0f", 100 * drift) +
                                "% over the last 10% of iterations: consider more iterations."});
    }
    {
        // Share of tissue bins with more than half of the molecules marked as noise.
        const auto it = std::find(plan.names.begin(), plan.names.end(), "noise");
        if (it != plan.names.end()) {
            const auto& v = plan.values[static_cast<size_t>(it - plan.names.begin())];
            int k = 0, m = 0;
            for (double x : v) if (std::isfinite(x)) { ++m; k += x > 0.5; }
            if (m > 0 && k > 0.1 * m) {
                warns.push_back({1, fmt("%.0f", 100.0 * k / m) + "% of the tissue area has more than half of the "
                                    "molecules marked as noise (see the noise-fraction map)."});
            }
        }
    }

    // ---- page ---------------------------------------------------------------
    std::string h = page_head("Baysor segmentation QC report");
    h += "<header class=\"top\"><b>Baysor segmentation QC report</b>" +
         nav({{"qc-summary", "Summary"}, {"qc-maps", "QC maps"}, {"qc-gallery", "Gallery"},
              {"qc-dist", "Distributions"}, {"qc-conv", "Convergence"}, {"qc-manifold", "NCV manifold"}}) +
         "</header><main>";

    std::vector<std::pair<std::string, std::string>> rows;
    if (!c.in.input_path.empty()) rows.push_back({"Input", esc(c.in.input_path)});
    rows.push_back({"Molecules / genes", format_number(n) + " / " + std::to_string(d.n_genes())});
    rows.push_back({"Cells", std::to_string(n_cells) + " with ≥ " + fmt("%.0f", min_n) + " molecules (" +
                                 std::to_string(n_cells_all - n_cells) + " smaller cells are in the outputs too)"});
    rows.push_back({"Noise", fmt("%.1f", 100 * noise_frac) + "% of molecules"});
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
        rows.push_back({"Iterations", std::to_string(n_iters) +
                                          (std::isfinite(drift) ? "; cell count change over the last 10%: " + fmt("%.1f", 100 * drift) + "%" : "")});
    }
    rows.push_back({"QC map bin", fmt("%.0f", plan.grid.bin) + " µm"});
    if (!c.in.command.empty()) rows.push_back({"Command", "<code>" + esc(c.in.command) + "</code>"});
    h += "<h2 id=\"qc-summary\">Summary</h2><div class=\"card\">" + kv_table(rows) + "</div>" + warnings_box(warns);
    h += "<p class=\"note\">Molecule colours, stain overlays and the whole-dataset view are in "
         "<code>dataset_report.html</code>.</p>";

    // Maps.
    h += "<h2 id=\"qc-maps\">QC maps</h2><p class=\"note\">Each map aggregates molecules or cell centroids into " +
         fmt("%.0f", plan.grid.bin) + " µm bins (bins with few molecules are blank). Colours are oriented so that "
         "<b>yellow is the worse end</b> (for cell density and area, yellow = high). Fraction maps always span a "
         "fixed range (noise 0–0.3, confidences and purity from 0.5–0.6 to 1), so clean data stays dark; the other "
         "maps span the 2nd–98th percentiles. Hover a map for values.</p>";
    h += "<div class=\"grid\" style=\"--min:300px\">";
    // Display size: fit into 320 x 420 px, upscaled with nearest-neighbour pixels.
    const int dw = std::max(40, static_cast<int>(std::min(320.0, 420.0 * plan.grid.nx / plan.grid.ny)));
    for (size_t k = 0; k < plan.names.size(); ++k) {
        const auto& v = plan.values[k];
        double lo = finite_quantile(v, 0.02), hi = finite_quantile(v, 0.98);
        if (!std::isfinite(lo)) { lo = 0; hi = 1; }
        if (std::isfinite(plan.span[k].first)) lo = std::min(lo, plan.span[k].first);
        if (std::isfinite(plan.span[k].second)) hi = std::max(hi, plan.span[k].second);
        if (!(hi > lo)) hi = lo + (lo == 0 ? 1 : std::abs(lo) * 0.1);
        h += heatmap_card("qc-" + plan.names[k], plan.titles[k], plan.captions[k], plan.grid, v, lo, hi,
                          plan.reverse[k], dw);
    }
    if (c.has_clusters) {
        std::vector<std::vector<int>> cc(plan.grid.size(), std::vector<int>(c.n_clusters + 1, 0));
        for (int i = 0; i < n; ++i) {
            const int b = plan.mol_bin[i];
            const int k = (*c.in.molecule_clusters)[i];
            if (b >= 0 && k >= 1 && k <= c.n_clusters && a[i] > 0) cc[b][k]++;
        }
        std::vector<int> dom(plan.grid.size(), -1);
        for (int b = 0; b < plan.grid.size(); ++b) {
            int best = 0, bk = -1;
            for (int k = 1; k <= c.n_clusters; ++k) if (cc[b][k] > best) { best = cc[b][k]; bk = k - 1; }
            if (best >= 5) dom[b] = bk;
        }
        const int dh = std::max(1, static_cast<int>(std::lround(static_cast<double>(dw) * plan.grid.ny / plan.grid.nx)));
        h += "<div class=\"hm card\"><h4>Dominant cluster</h4><div class=\"hmimg\"><img alt=\"\" style=\"width:" +
             std::to_string(dw) + "px;height:" + std::to_string(dh) + "px\" src=\"" +
             png_data_uri(grid_to_categorical_image(plan.grid, dom)) + "\"></div><div class=\"legend\">";
        for (int k = 1; k <= c.n_clusters; ++k) {
            h += "<span><span class=\"sw\" style=\"background:" + to_hex(categorical_color(k - 1)) + "\"></span>" +
                 std::to_string(k) + "</span>";
        }
        h += "</div><p class=\"cap\">Most frequent molecule cluster among the assigned molecules of each bin.</p></div>";
    }
    h += "</div>";

    // Gallery with a locator.
    h += "<h2 id=\"qc-gallery\">Gallery</h2><p class=\"note\">Insets at the worst bin of each QC map and at random "
         "tissue spots. Only bins with at least half the median molecule count whose neighbours are tissue too are "
         "used, so that tissue edges do not dominate. "
         "The worst spots show where to look, not how common a problem is: use the maps for that. Click an inset "
         "to open it in a zoomable view.</p>";
    {
        const double area = c.box.width() * c.box.height();
        const double p = std::max(c.overview.um_per_px, std::sqrt(area / 1.5e6));
        const RasterWindow loc = window_for_bbox(c.box, p);
        const int radius = (c.tissue_density * p * p < 1.0) ? 1 : 0;
        std::vector<OverviewLayer> layers;
        std::vector<std::pair<std::string, std::string>> modes;
        for (size_t i = 0; i < c.stains.size(); ++i) {
            OverviewLayer L;
            L.group = "bg";
            L.key = c.stains[i].spec.name + " all";
            L.css_class = "stain s" + std::to_string(i % 4);
            L.placement = c.stain_windows[c.stain_overview_window];
            L.uri = jpeg_data_uri(c.stains[i].gray[c.stain_overview_window]);
            layers.push_back(std::move(L));
        }
        if (c.has_clusters) {
            std::vector<uint8_t> inc(n, 1);
            for (int i = 0; i < n; ++i) inc[i] = a[i] != 0;
            layers.push_back({"mol", "cluster", "", render_overview_tiles(c, c.cluster_rgb, &inc, loc, radius), {}, "mol"});
            modes.push_back({"cluster", "cluster"});
        }
        if (c.has_ncv) {
            layers.push_back({"mol", "ncv", "", render_overview_tiles(c, c.ncv_rgb, nullptr, loc, radius), {}, "mol"});
            modes.push_back({"ncv", "NCV colour"});
        }
        modes.push_back({"none", "none"});
        std::string ctl = "<div class=\"ctl\" data-scope=\"#qc-loc\"><div class=\"grp\"><span>Locator:</span>";
        for (size_t i = 0; i < modes.size(); ++i) {
            ctl += "<label><input type=\"radio\" name=\"loc-mol\" data-g=\"mol\" value=\"" + modes[i].first + "\"" +
                   (i == 0 ? " checked" : "") + "> " + esc(modes[i].second) + "</label>";
        }
        ctl += "</div>";
        if (!c.stains.empty()) {
            ctl += "<div class=\"grp\"><span>Stain:</span><label><input type=\"radio\" name=\"loc-bg\" data-g=\"bg\" value=\"none\" checked> none</label>";
            for (const auto& s : c.stains) {
                ctl += "<label><input type=\"radio\" name=\"loc-bg\" data-g=\"bg\" value=\"" + esc(s.spec.name) + "\"> " +
                       esc(s.spec.name) + "</label>";
            }
            ctl += "</div>";
        }
        ctl += "</div>";
        h += ctl;
        const int vh = std::clamp(static_cast<int>(700.0 * loc.height / std::max(1, loc.width)), 360, 620);
        h += overview_viewer(c, "qc-loc", loc, layers, plan.insets, "qc-inset-", vh);
    }
    {
        std::vector<std::pair<std::string, std::string>> mm;
        if (c.has_clusters) mm.push_back({"cluster", "cluster (noise grey)"});
        if (c.has_ncv) mm.push_back({"ncv", "NCV colour"});
        if (mm.empty()) mm.push_back({"gene", "molecules"});
        h += layer_controls(c, "#qc-gal, #lightbox", "qcg", mm, !c.polys.empty());
    }
    h += "<div id=\"qc-gal\">" + inset_gallery(c, plan.insets, "qc-inset-") + "</div>";
    if (c.has_clusters) {
        h += "<div class=\"legend\"><span class=\"cap\">Clusters:</span>";
        for (int k = 1; k <= c.n_clusters; ++k) {
            h += "<span><span class=\"sw\" style=\"background:" + to_hex(categorical_color(k - 1)) + "\"></span>" +
                 std::to_string(k) + "</span>";
        }
        h += "<span><span class=\"sw\" style=\"background:#a0a0a0\"></span>noise</span></div>";
    }

    // Distributions.
    h += "<h2 id=\"qc-dist\">Distributions</h2><p class=\"note\">Cells with ≥ " + fmt("%.0f", min_n) +
         " molecules. Long tails are cut at the 99.5th percentile.</p><div class=\"grid\">";
    auto hist = [&](const std::vector<double>& v, const std::string& title, const std::string& xl,
                    const std::vector<ChartMarker>& marks = {}) {
        ChartOptions o;
        o.title = title;
        o.x_label = xl;
        o.y_label = "count";
        h += "<div class=\"card\">" + svg_histogram(histogram_bins(v, 40), o, {}, marks) + "</div>";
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
    if (!mol_ac.empty()) {
        ChartOptions o;
        o.title = "Assignment confidence (assigned molecules)";
        o.x_label = "confidence";
        o.y_label = "molecules";
        o.log_y = true;
        h += "<div class=\"card\">" + svg_histogram(histogram_bins(mol_ac, 40, 0.0, 1.0), o) + "</div>";
    }
    {
        ChartOptions o;
        o.title = "Molecule confidence";
        o.x_label = "confidence";
        o.y_label = "molecules";
        o.log_y = true;
        h += "<div class=\"card\">" + svg_histogram(histogram_bins(d.confidence, 40, 0.0, 1.0), o) + "</div>";
    }
    {
        const std::string nc = noise_model_chart(c);
        if (!nc.empty()) h += "<div class=\"card\">" + nc + "</div>";
    }
    h += "</div>";

    // Convergence.
    h += "<h2 id=\"qc-conv\">Convergence</h2><div class=\"grid\">";
    {
        ChartOptions o;
        o.title = "Number of cells";
        o.x_label = "iteration";
        o.y_label = "cells";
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
        h += "<div class=\"card\">" + svg_line_chart({l1, l2}, o) + "</div>";
    }
    h += "</div>";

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
        h += "<h2 id=\"qc-manifold\">NCV manifold</h2><p class=\"note\">UMAP of the anchor molecules used to fit the "
             "NCV colours.</p><div class=\"grid\" style=\"--min:420px\">";
        h += "<div class=\"card\"><h4>NCV colour</h4><img class=\"plain\" alt=\"\" src=\"" +
             png_data_uri(render_molecules(w, ux, uy, ncv, ids, 1)) + "\"></div>";
        if (c.has_clusters) {
            h += "<div class=\"card\"><h4>Molecule cluster</h4><img class=\"plain\" alt=\"\" src=\"" +
                 png_data_uri(render_molecules(w, ux, uy, clu, ids, 1)) + "\"></div>";
        }
        h += "</div>";
    }
    h += "</main>" + page_tail();
    return h;
}

} // namespace baysor::report
