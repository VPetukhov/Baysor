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

constexpr double kPi = 3.14159265358979323846;

std::string fmt(const char* f, double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, f, v);
    return buf;
}

// Tissue mask on 20 um bins (bins with at least 10% of the 90th percentile count).
struct TissueMask {
    Grid grid;
    std::vector<uint8_t> tissue;
};

TissueMask tissue_mask(const Context& c) {
    TissueMask m;
    m.grid = make_grid(c.box, 20.0);
    std::vector<double> cnt(m.grid.size(), 0.0);
    const std::int64_t n_mols = c.d.n_molecules();
    for (std::int64_t i = 0; i < n_mols; ++i) {
        const int k = m.grid.cell(c.d.x[static_cast<std::size_t>(i)],
                                  c.d.y[static_cast<std::size_t>(i)]);
        if (k >= 0) cnt[static_cast<std::size_t>(k)] += 1;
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
    const std::int64_t n_mols = c.d.n_molecules();
    for (std::int64_t i = 0; i < n_mols; ++i) {
        const std::size_t iu = static_cast<std::size_t>(i);
        const int k = m.grid.cell(c.d.x[iu], c.d.y[iu]);
        if (k < 0 || !m.tissue[static_cast<std::size_t>(k)]) continue;
        const int b = std::clamp(
            static_cast<int>(((along_x ? c.d.x[iu] : c.d.y[iu]) - lo) / bin), 0, nb - 1);
        cnt[static_cast<std::size_t>(b)] += 1;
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
    std::vector<RasterWindow> wins;
    std::vector<std::array<int, 4>> rects;
    for (int y = 0; y < img.height; y += T) {
        for (int x = 0; x < img.width; x += T) {
            const int w = std::min(T, img.width - x), h = std::min(T, img.height - y);
            wins.push_back(RasterWindow{win.x0 + x * win.um_per_px, win.y0 + y * win.um_per_px, win.um_per_px, w, h});
            rects.push_back({x, y, w, h});
        }
    }
    std::vector<std::pair<RasterWindow, std::string>> out(wins.size());
    parallel_for(0, static_cast<std::int64_t>(wins.size()), 1, [&](std::int64_t k) {
        const auto& r = rects[static_cast<size_t>(k)];
        const bool whole = r[2] == img.width && r[3] == img.height;
        out[static_cast<size_t>(k)] = {wins[static_cast<size_t>(k)], enc(whole ? img : crop_image(img, r[0], r[1], r[2], r[3]))};
    });
    return out;
}

// Tissue mask on another raster: molecule density (bandwidth h) above the
// threshold of the main map raster.
std::vector<uint8_t> tissue_on(const Context& c, const RasterWindow& win, double h) {
    if (win.width == c.mr->win.width && win.height == c.mr->win.height && std::abs(h - c.mr->h_mol) < 1e-9) {
        return c.mr->tissue;
    }
    const KernelEstimate e = kernel_estimate(win, c.d.x, c.d.y, nullptr, nullptr, h, true);
    std::vector<uint8_t> t(e.density.size());
    for (size_t k = 0; k < t.size(); ++k) {
        const double d = e.density[k] * c.molecule_weight;
        const double ne = e.n_eff[k] * c.molecule_weight;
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
    HistogramBins b = histogram_bins(el, n_bins, 0.0, x_max);
    const double bw = x_max / n_bins;
    double total = 0;
    for (double v : el) if (v < x_max) total += 1;
    // Drop the clamped tail so the bars are a density of the values < x_max.
    {
        b.counts.assign(n_bins, 0.0);
        for (double v : el) if (v < x_max) b.counts[std::min(n_bins - 1, static_cast<int>(v / bw))] += 1;
        for (double& v : b.counts) v /= std::max(1.0, total) * bw;
    }
    double n1 = 0;
    for (double v : c.d.confidence) n1 += v;
    const double w1 = n1 / std::max<size_t>(1, c.d.confidence.size()), w2 = 1.0 - w1;
    auto pdf = [](double x, double mu, double s) {
        return s > 0 ? std::exp(-0.5 * (x - mu) * (x - mu) / (s * s)) / (s * std::sqrt(2 * kPi)) : 0.0;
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

std::string dataset_report_html(Context& c, const std::vector<Inset>& insets) {
    const MoleculeData& d = c.d;
    const std::int64_t n = d.n_molecules();
    const std::int64_t total_n = c.total_molecules > 0 ? c.total_molecules : n;
    const double weight = c.molecule_weight > 0 ? c.molecule_weight : 1.0;
    const int G = d.n_genes();
    const double area = c.box.width() * c.box.height();
    const TissueMask tm = tissue_mask(c);

    // ---- statistics -------------------------------------------------------
    double noise_sum = 0;
    std::int64_t n_min_noise = 0;
    for (double v : d.confidence) { noise_sum += 1.0 - v; n_min_noise += v < 0.01; }
    const double expected_noise = n > 0 ? noise_sum / n : 0.0;
    std::vector<double> gene_cnt(G, 0.0);
    for (int g : d.gene) if (g >= 1 && g <= G) gene_cnt[g - 1] += 1;
    int top_gene = 0;
    for (int g = 1; g < G; ++g) if (gene_cnt[g] > gene_cnt[top_gene]) top_gene = g;
    const Profile px = density_profile(c, tm, true), py = density_profile(c, tm, false);

    std::vector<Warning> warns;
    if (expected_noise > 0.5) warns.push_back({2, "Expected noise level is " + fmt("%.0f", 100 * expected_noise) + "% of molecules."});
    else if (expected_noise > 0.3) warns.push_back({1, "Expected noise level is " + fmt("%.0f", 100 * expected_noise) + "% of molecules."});
    if (G > 0 && n > 0 && gene_cnt[top_gene] > 0.25 * n) {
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

    // ---- overview layers ----------------------------------------------------
    std::vector<OverviewLayer> layers;
    std::vector<std::pair<std::string, std::string>> modes;
    std::string legends;
    for (size_t i = 0; i < c.stains.size(); ++i) {
        OverviewLayer L;
        L.group = "bg";
        L.key = c.stains[i].spec.name + " all";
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
        std::vector<uint8_t> inc(n, 1);
        if (c.has_assignment) for (std::int64_t i = 0; i < n; ++i) inc[i] = (*c.in.assignment)[i] != 0;
        OverviewLayer L{"mol", "cluster", "", render_overview_tiles(c, c.cluster_rgb, &inc, c.overview, c.overview_radius), {}, "mol"};
        layers.push_back(std::move(L));
        modes.push_back({"cluster", "cluster"});
        legends += "<div class=\"legend\" data-g=\"mol\" data-k=\"cluster\"><span class=\"cap\">Clusters (assigned molecules):</span>";
        for (int k = 1; k <= c.n_clusters; ++k) {
            legends += "<span><span class=\"sw\" style=\"background:" + to_hex(categorical_color(k - 1)) + "\"></span>" +
                       std::to_string(k) + "</span>";
        }
        legends += "</div>";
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
        std::vector<float> w(n);
        for (std::int64_t i = 0; i < n; ++i) w[i] = static_cast<float>(d.confidence[i]);
        const KernelEstimate ce = kernel_estimate(mr.win, d.x, d.y, &w, nullptr, mr.h_mol, false);
        add_map("confidence", "confidence", "Molecule confidence", ce.value, state, 0.0, 1.0, 'r', "");
        legends += "<div class=\"legend\" data-g=\"mol\" data-k=\"confidence\"><span class=\"cap\">Mean molecule confidence "
                   "(h = " + fmt("%.2f", mr.h_mol) + " µm; yellow = likely noise):</span>" + svg_colorbar(0.0, 1.0, true) + "</div>";
        if (d.is_3d()) {
            for (std::int64_t i = 0; i < n; ++i) w[i] = static_cast<float>(d.z[i]);
            const KernelEstimate ze = kernel_estimate(mr.win, d.x, d.y, &w, nullptr, mr.h_mol, false);
            const auto r = map_range(ze.value, state, {NAN, NAN});
            add_map("z", "mean z", "Mean z", ze.value, state, r.first, r.second, 'v', "");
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

    // ---- page ----------------------------------------------------------------
    const std::string title = std::string(c.run ? "Baysor dataset report (run)" : "Baysor dataset report");
    std::string h = page_head(title);
    std::vector<std::pair<std::string, std::string>> nav_items = {
        {"ds-summary", "Summary"}, {"ds-overview", "Overview"}, {"ds-insets", "Insets"},
        {"ds-artifacts", "Artifacts"}, {"ds-genes", "Gene maps"}, {"ds-structure", "Genes"}};
    h += "<header class=\"top\"><b>" + esc(title) + "</b>" + nav(nav_items) + "</header><main>";

    // Summary.
    std::vector<std::pair<std::string, std::string>> rows;
    if (!c.in.input_path.empty()) rows.push_back({"Input", esc(c.in.input_path)});
    rows.push_back({"Molecules", format_number(total_n) + " (" + std::to_string(total_n) + ")"});
    if (weight != 1.0) {
        rows.push_back({"Report sample", format_number(n) + " molecules, weighted to the full run ("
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
        std::map<double, int> zs;
        bool many = false;
        for (double z : d.z) { if (!many) { zs[z]++; if (zs.size() > 64) many = true; } }
        auto [zmn, zmx] = std::minmax_element(d.z.begin(), d.z.end());
        rows.push_back({"z", fmt("%.2f", *zmn) + "…" + fmt("%.2f", *zmx) +
                                 (many ? std::string(", continuous") : ", " + std::to_string(zs.size()) + " distinct values") +
                                 "; all 2D views project molecules onto x/y"});
    }
    rows.push_back({"Noise (molecule confidence model)", "expected " + fmt("%.1f", 100 * expected_noise) +
                                                         "% of molecules; confidence < 0.01: " +
                                                         fmt("%.1f", 100.0 * n_min_noise / std::max<std::int64_t>(1, n)) + "%"});
    if (c.has_assignment) {
        std::int64_t n_noise = 0;
        for (int a : *c.in.assignment) n_noise += a == 0;
        int n_cells = 0;
        for (int i = 0; i < c.cells.size(); ++i) n_cells += c.cells.n[i] >= std::max(1, c.in.min_molecules_per_cell);
        rows.push_back({"Segmentation", std::to_string(n_cells) + " cells with ≥ " +
                                            std::to_string(c.in.min_molecules_per_cell) + " molecules; noise " +
                                            fmt("%.1f", 100.0 * n_noise / std::max<std::int64_t>(1, n)) +
                                            "% of molecules. See <code>segmentation_report.html</code>."});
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
    h += folded_summary("ds-summary", kv_table(rows), warns);

    // Overview.
    h += "<h2 id=\"ds-overview\">Overview</h2><p class=\"note\">Whole dataset; molecules are coloured by the "
         "composition of their neighbourhood (NCV colour: similar colours = similar local gene composition). "
         "Drag to pan, pinch or scroll to zoom, double-tap to reset (double-click zooms in). Tap or hover a map layer "
         "(density, confidence, mean z) for its value. Red boxes are the insets below (tap to jump). "
         "Orientation: image convention, y grows downwards.</p>";
    {
        std::string ctl = "<div class=\"ctl\" data-scope=\"#ds-ov, #ds-ov-leg\"><div class=\"grp\"><span>Layer:</span>";
        for (size_t i = 0; i < modes.size(); ++i) {
            ctl += "<label><input type=\"radio\" name=\"ov-mol\" data-g=\"mol\" value=\"" + modes[i].first + "\"" +
                   (i == 0 ? " checked" : "") + "> " + esc(modes[i].second) + "</label>";
        }
        ctl += "<label>opacity <input type=\"range\" data-op=\"mol\" min=\"0\" max=\"100\" value=\"100\" style=\"width:80px\"></label></div>";
        if (!c.stains.empty()) {
            ctl += "<div class=\"grp\"><span>Stain:</span><label><input type=\"radio\" name=\"ov-bg\" data-g=\"bg\" value=\"none\" checked> none</label>";
            for (const auto& s : c.stains) {
                ctl += "<label><input type=\"radio\" name=\"ov-bg\" data-g=\"bg\" value=\"" + esc(s.spec.name) + "\"> " +
                       esc(s.spec.name) + "</label>";
            }
            if (c.stains.size() > 1) ctl += "<label><input type=\"radio\" name=\"ov-bg\" data-g=\"bg\" value=\"all\"> all</label>";
            ctl += "</div>";
        }
        if (!insets.empty()) ctl += "<div class=\"grp\"><label><input type=\"checkbox\" data-g=\"boxes\" checked> inset boxes</label></div>";
        ctl += "</div>";
        h += ctl;
    }
    {
        const int vh = std::clamp(static_cast<int>(1100.0 * c.overview.height / std::max(1, c.overview.width)), 420, 1000);
        h += overview_viewer(c, "ds-ov", c.overview, layers, insets, "ds-inset-", vh);
    }
    h += "<div id=\"ds-ov-leg\">" + legends + "</div>";

    // Insets.
    h += "<h2 id=\"ds-insets\">Insets</h2><p class=\"note\">Zoomed windows at full resolution, chosen to cover "
         "the different tissue compositions: windows of the overview are grouped by their molecule composition "
         "(NCV colours" + std::string(c.has_ncv ? "" : " unavailable: clusters or genes") + ") and position, and "
         "the most typical window of each group is shown, largest groups first. Click an inset to open it "
         "in a zoomable view.";
    if (c.run) h += " Lines are the Baysor cell outlines (for 3D data, computed from the molecules projected onto x/y as in a 2D run).";
    h += "</p>";
    {
        std::vector<std::pair<std::string, std::string>> mm;
        if (c.has_ncv) mm.push_back({"ncv", "NCV colour"});
        if (c.has_clusters) mm.push_back({"cluster", c.has_assignment ? "cluster (noise grey)" : "cluster"});
        if (mm.empty()) mm.push_back({"gene", "molecules"});
        h += layer_controls(c, "#ds-insets-g, #lightbox", "dsi", mm, !c.polys.empty());
    }
    h += "<div id=\"ds-insets-g\">" + inset_gallery(c, insets, "ds-inset-") + "</div>";

    // Artifacts.
    h += "<h2 id=\"ds-artifacts\">Artifacts</h2><p class=\"note\">Molecule density per µm² of tissue along x and "
         "along y (2 µm bins). Regular dips or peaks repeating at a fixed distance are typical of tile / "
         "field-of-view seams; smooth trends follow the tissue. The density, confidence"
         + std::string(d.is_3d() ? " and mean-z" : "") + " layers of the overview show the same in 2D.</p>";
    h += "<div class=\"grid\" style=\"--min:460px\">";
    for (const Profile* p : {&px, &py}) {
        ChartOptions o;
        o.width = 520;
        o.title = std::string("Density along ") + (p == &px ? "x" : "y");
        if (p->strength > 0.1) o.title += " (period ~" + fmt("%.0f", p->period) + " µm, acf " + fmt("%.2f", p->strength) + ")";
        o.x_label = p == &px ? "x, µm" : "y, µm";
        o.y_label = "molecules / µm²";
        h += "<div class=\"card\">" + svg_line_chart({{"", "#4e79a7", p->pos, p->density}}, o) + "</div>";
    }
    if (d.is_3d()) {
        std::map<double, int> zs;
        bool many = false;
        for (double z : d.z) { if (!many) { zs[z]++; if (zs.size() > 64) many = true; } }
        ChartOptions o;
        o.width = 520;
        o.title = "z distribution";
        o.x_label = "z";
        o.y_label = "molecules";
        if (!many) {
            std::vector<std::string> cats;
            BarStack bs{"molecules", "#4e79a7", {}};
            for (const auto& [z, k] : zs) { cats.push_back(format_number(z)); bs.values.push_back(k); }
            o.title = "Molecules per z plane";
            h += "<div class=\"card\">" + svg_stacked_bars(cats, {bs}, o) + "</div>";
        } else {
            h += "<div class=\"card\">" + svg_histogram(histogram_bins(d.z, 50, 0, 0, 1.0), o) + "</div>";
        }
    }
    {
        const std::string nc = noise_model_chart(c);
        if (!nc.empty()) {
            h += "<div class=\"card\">" + nc + "<p class=\"cap\">Distances to the k-th neighbour: molecules in cells "
                 "have short distances, background molecules long ones. Confidence = probability of the "
                 "intracellular component.</p></div>";
        }
        ChartOptions o;
        o.width = 520;
        o.title = "Molecule confidence";
        o.x_label = "confidence";
        o.y_label = "molecules";
        o.log_y = true;
        h += "<div class=\"card\">" + svg_histogram(histogram_bins(d.confidence, 40, 0.0, 1.0), o) + "</div>";
    }
    h += "</div>";

    // Gene maps.
    h += "<h2 id=\"ds-genes\">Gene maps</h2><p class=\"note\">Spatial density of the genes whose distribution "
         "differs most from the overall molecule density (chi-square of the counts in ≥ 16 µm bins against the "
         "total, minus its Poisson expectation), skipping genes with nearly the same map as one already shown. Colour: 0 to the 99.5th "
         "percentile of each gene; transparent outside tissue.</p>";
    {
        const double bin = std::max(4.0, std::sqrt(area / 40000.0));
        const Grid g = make_grid(c.box, bin);
        const auto cells_of = grid_cells(g, d.x, d.y);
        std::vector<double> total(g.size(), 0.0);
        for (std::int64_t i = 0; i < n; ++i) if (cells_of[i] >= 0) total[cells_of[i]] += 1;
        std::vector<std::vector<float>> counts(G);
        for (int gi = 0; gi < G; ++gi) if (gene_cnt[gi] >= 100) counts[gi].assign(g.size(), 0.0f);
        for (std::int64_t i = 0; i < n; ++i) {
            const int gi = d.gene[i] - 1;
            if (gi >= 0 && gi < G && !counts[gi].empty() && cells_of[i] >= 0) counts[gi][cells_of[i]] += 1;
        }
        // Rank genes by spatial structure beyond Poisson noise: chi-square of
        // the gene counts against the total density on bins of >= 16 um minus
        // its expectation under spatial randomness (the degrees of freedom).
        // Unlike a per-molecule effect size, this favours abundant genes that
        // outline tissue architecture over rare genes in a few hotspots.
        const int agg = std::max(1, static_cast<int>(std::ceil(16.0 / bin)));
        const int cnx = (g.nx + agg - 1) / agg, cny = (g.ny + agg - 1) / agg;
        auto coarse = [&](int k) { return (k / g.nx / agg) * cnx + (k % g.nx) / agg; };
        std::vector<double> ctotal(static_cast<size_t>(cnx) * cny, 0.0);
        for (int k = 0; k < g.size(); ++k) ctotal[coarse(k)] += total[k];
        int df = -1;
        for (double t : ctotal) df += t > 0;
        std::vector<std::pair<double, int>> score;
        const double min_count = std::max(100.0, n / 5000.0);
        for (int gi = 0; gi < G; ++gi) {
            if (counts[gi].empty() || gene_cnt[gi] < min_count || df < 1) continue;
            std::vector<double> cg(ctotal.size(), 0.0);
            for (int k = 0; k < g.size(); ++k) cg[coarse(k)] += counts[gi][k];
            double chi = 0;
            for (size_t k = 0; k < ctotal.size(); ++k) {
                if (ctotal[k] <= 0) continue;
                const double e = gene_cnt[gi] * ctotal[k] / n;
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
        const std::vector<uint8_t> tissue_g = tissue_on(c, gw, hc);
        std::vector<MapLayer> glayers(chosen.size());
        parallel_for(0, static_cast<std::int64_t>(chosen.size()), 1, [&](std::int64_t qi) {
            const int gi = chosen[static_cast<size_t>(qi)];
            std::vector<uint8_t> inc(n);
            for (std::int64_t i = 0; i < n; ++i) inc[i] = d.gene[i] - 1 == gi;
            KernelEstimate e = kernel_estimate(gw, d.x, d.y, nullptr, &inc, hg, false);
            if (weight != 1.0) for (float& v : e.density) v = static_cast<float>(v * weight);
            std::vector<uint8_t> st(e.density.size(), kMapOk);
            std::vector<double> vals;
            for (size_t k = 0; k < st.size(); ++k) {
                if (!tissue_g[k]) st[k] = kMapOut;
                else vals.push_back(e.density[k]);
            }
            double hi = finite_quantile(vals, 0.995);
            if (!(hi > 0)) hi = 1.0;
            MapLayer& L = glayers[static_cast<size_t>(qi)];
            L.key = "g" + std::to_string(qi);
            L.title = d.gene_names[gi];
            L.caption = format_number(gene_cnt[gi] * weight) + " molecules (" +
                        fmt("%.1f", 100.0 * gene_cnt[gi] / n) +
                        "% of all); colour 0 to the 99.5th percentile in tissue.";
            L.index = map_index_image(e.density, st, gw.width, gw.height, 0.0, hi);
            L.palette = 'v';
            L.lo = 0.0;
            L.hi = hi;
            L.unit = " molecules/µm²";
            L.legend = svg_colorbar(0.0, hi, false);
        });
        h += "<p class=\"note\">Gaussian kernel density, h = " + fmt("%.2f", hg) + " µm, " + fmt("%.2f", pg) +
             " µm/px. Tap a thumbnail to show the gene; tap or hover the map for the density.</p>";
        h += map_viewer("ds-genev", gw, glayers, {}, {}, "", c.st.map_tile);

        if (c.has_clusters) {
            h += "<h3>Molecule clusters</h3><p class=\"note\">Kernel share of each cluster among the assigned molecules "
                 "(h = " + fmt("%.2f", hc) + " µm); grey: fewer than " + fmt("%.0f", kMinMolNeff) +
                 " assigned molecules in the kernel.</p>";
            std::vector<double> ccount(c.n_clusters + 1, 0.0);
            std::vector<uint8_t> assigned(n, 1);
            for (std::int64_t i = 0; i < n; ++i) {
                const int k = (*c.in.molecule_clusters)[i];
                if (k >= 1 && k <= c.n_clusters) ccount[k] += 1;
                if (c.has_assignment) assigned[i] = (*c.in.assignment)[i] != 0;
            }
            std::vector<MapLayer> clayers(c.n_clusters);
            parallel_for(0, c.n_clusters, 1, [&](std::int64_t ki) {
                const int k = static_cast<int>(ki) + 1;
                std::vector<float> w(n);
                for (std::int64_t i = 0; i < n; ++i) w[i] = (*c.in.molecule_clusters)[i] == k ? 1.0f : 0.0f;
                const KernelEstimate e = kernel_estimate(gw, d.x, d.y, &w, &assigned, hc, true);
                std::vector<uint8_t> st(e.value.size(), kMapOk);
                for (size_t px = 0; px < st.size(); ++px) {
                    if (!tissue_g[px]) st[px] = kMapOut;
                    else if (e.n_eff[px] < kMinMolNeff) st[px] = kMapLow;
                }
                MapLayer& L = clayers[static_cast<size_t>(ki)];
                L.key = "c" + std::to_string(k);
                L.title = "Cluster " + std::to_string(k);
                L.caption = fmt("%.1f", 100.0 * ccount[k] / n) + "% of molecules.";
                L.index = map_index_image(e.value, st, gw.width, gw.height, 0.0, 1.0);
                L.palette = 'v';
                L.lo = 0.0;
                L.hi = 1.0;
                L.legend = "<span class=\"sw\" style=\"background:" + to_hex(categorical_color(k - 1)) + "\"></span>" +
                           svg_colorbar(0.0, 1.0, false);
            });
            h += map_viewer("ds-clusterv", gw, clayers, {}, {}, "", c.st.map_tile);
        }
    }

    // Gene structure.
    h += "<h2 id=\"ds-structure\">Genes</h2><div class=\"grid\" style=\"--min:520px\">";
    {
        std::vector<std::string> cats;
        BarStack real{"confidence ≥ 0.5", "#4e79a7", {}}, noise{"confidence < 0.5", "#f28e2b", {}};
        std::vector<double> rc(G, 0.0), nc(G, 0.0);
        for (std::int64_t i = 0; i < n; ++i) {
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
        h += "<div class=\"card\">" + svg_stacked_bars(cats, {real, noise}, o) + "</div>";
    }
    if (c.in.gene_structure && !c.in.gene_structure->x.empty()) {
        const auto& gs = *c.in.gene_structure;
        ChartOptions o;
        o.width = 620;
        o.height = 560;
        o.title = "Gene structure (UMAP of spatial co-occurrence)";
        h += "<div class=\"card\">" + svg_labeled_scatter(gs.x, gs.y, gs.marker_sizes, gs.gene_names, o) +
             "<p class=\"cap\">Genes close to each other are often found next to each other. Marker size: log of the "
             "molecule count.</p></div>";
    }
    h += "</div>";
    h += "</main>" + page_tail();
    return h;
}

} // namespace baysor::report
