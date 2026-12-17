#include "baysor/data_loading/components.h"
#include "baysor/chunked/chunks.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "baysor/reporting/report_image.h"
#include "baysor/utils/resource_estimate.h"

namespace baysor {

// Base bin indices are clamped to +-2^30, far beyond any slide (2^30 bins of
// 16 µm are 17 km), so that shifted and packed indices never overflow.
constexpr std::int64_t kMaxBaseIndex = std::int64_t{1} << 30;
constexpr double kPi = 3.14159265358979323846;

std::int64_t base_bin_index(double v, double base_bin) {
    const double q = std::floor(v / base_bin);
    if (!(q > -static_cast<double>(kMaxBaseIndex))) return -kMaxBaseIndex;  // also NaN
    if (q > static_cast<double>(kMaxBaseIndex)) return kMaxBaseIndex;
    return static_cast<std::int64_t>(q);
}

namespace {

// Floor division by 2^level (arithmetic shift).
std::int64_t shift_down(std::int64_t v, int level) { return v >> level; }

// Floor division by a positive divisor (C++ division truncates towards zero).
std::int64_t floor_div(std::int64_t v, std::int64_t d) {
    const std::int64_t q = v / d;
    return (v % d != 0 && ((v < 0) != (d < 0))) ? q - 1 : q;
}

std::int64_t bbox_bins(std::int64_t min_i, std::int64_t max_i, std::int64_t min_j,
                       std::int64_t max_j, int level) {
    return (shift_down(max_i, level) - shift_down(min_i, level) + 1) *
           (shift_down(max_j, level) - shift_down(min_j, level) + 1);
}

} // namespace

// ============================================================================
// Density grid
// ============================================================================

namespace {

/// Sum of two counts, saturating at the type's maximum.
template <class Count>
Count count_sum(Count a, Count b) {
    const Count max = std::numeric_limits<Count>::max();
    return a > max - b ? max : static_cast<Count>(a + b);
}

} // namespace

template <class Count>
double CountGrid<Count>::bin_size() const { return base_bin * std::ldexp(1.0, level); }

template <class Count>
std::int64_t CountGrid<Count>::n_molecules() const {
    return std::accumulate(counts.begin(), counts.end(), std::int64_t{0},
                           [](std::int64_t total, Count c) { return total + static_cast<std::int64_t>(c); });
}

template <class Count>
CountGridBuilder<Count>::CountGridBuilder(double base_bin, std::int64_t max_bins)
    : base_bin_(base_bin), max_bins_(std::max<std::int64_t>(max_bins, 1)) {
    if (!(base_bin > 0) || !std::isfinite(base_bin)) {
        throw std::invalid_argument("component detection: the bin size must be positive");
    }
}

template <class Count>
std::int64_t CountGridBuilder<Count>::base_index(double v) const { return base_bin_index(v, base_bin_); }

template <class Count>
void CountGridBuilder<Count>::add(double x, double y) { add_base(base_index(x), base_index(y)); }

template <class Count>
void CountGridBuilder<Count>::add_binned(std::int64_t i0, std::int64_t j0) { add_base(i0, j0); }

template <class Count>
void CountGridBuilder<Count>::add_base(std::int64_t i0, std::int64_t j0) {
    if (!any_) {
        any_ = true;
        min_i0_ = max_i0_ = i0;
        min_j0_ = max_j0_ = j0;
    } else if (i0 < min_i0_ || i0 > max_i0_ || j0 < min_j0_ || j0 > max_j0_) {
        min_i0_ = std::min(min_i0_, i0);
        max_i0_ = std::max(max_i0_, i0);
        min_j0_ = std::min(min_j0_, j0);
        max_j0_ = std::max(max_j0_, j0);
        // The bounding box only grows, so the level reached is the smallest
        // one that holds the final box: independent of the row order.
        while (bbox_bins(min_i0_, max_i0_, min_j0_, max_j0_, level_) > max_bins_) coarsen();
    }
    const std::int64_t i = shift_down(i0, level_), j = shift_down(j0, level_);
    if (i < cap_ox_ || i >= cap_ox_ + cap_w_ || j < cap_oy_ || j >= cap_oy_ + cap_h_) grow(i, j);
    Count& c = cap_counts_[static_cast<std::size_t>((j - cap_oy_) * cap_w_ + (i - cap_ox_))];
    c = count_sum(c, Count{1});
}

template <class Count>
void CountGridBuilder<Count>::coarsen() {
    ++level_;
    if (cap_w_ == 0) return;
    const std::int64_t ox = shift_down(cap_ox_, 1), oy = shift_down(cap_oy_, 1);
    const std::int64_t w = shift_down(cap_ox_ + cap_w_ - 1, 1) - ox + 1;
    const std::int64_t h = shift_down(cap_oy_ + cap_h_ - 1, 1) - oy + 1;
    std::vector<Count> counts(static_cast<std::size_t>(w * h), 0);
    for (std::int64_t j = 0; j < cap_h_; ++j) {
        for (std::int64_t i = 0; i < cap_w_; ++i) {
            const Count c = cap_counts_[static_cast<std::size_t>(j * cap_w_ + i)];
            if (c == 0) continue;
            const std::int64_t ni = shift_down(cap_ox_ + i, 1) - ox;
            const std::int64_t nj = shift_down(cap_oy_ + j, 1) - oy;
            Count& t = counts[static_cast<std::size_t>(nj * w + ni)];
            t = count_sum(t, c);
        }
    }
    cap_ox_ = ox; cap_oy_ = oy; cap_w_ = w; cap_h_ = h;
    cap_counts_.swap(counts);
}

template <class Count>
void CountGridBuilder<Count>::grow(std::int64_t i, std::int64_t j) {
    // New allocated rectangle: the union with (i, j), with slack on the sides
    // that grew so that a growing bounding box costs few reallocations. The
    // slack is dropped when it would make the rectangle larger than the grid
    // may become: the bounding box always fits, so the counts of the detection
    // pass stay at one grid, however far apart the molecules are.
    std::int64_t x0, x1, y0, y1;
    if (cap_w_ == 0) {
        x0 = i - 32; x1 = i + 32; y0 = j - 32; y1 = j + 32;
    } else {
        x0 = cap_ox_; x1 = cap_ox_ + cap_w_ - 1; y0 = cap_oy_; y1 = cap_oy_ + cap_h_ - 1;
        const std::int64_t sx = std::max<std::int64_t>(32, cap_w_ / 2);
        const std::int64_t sy = std::max<std::int64_t>(32, cap_h_ / 2);
        if (i < x0) x0 = i - sx;
        if (i > x1) x1 = i + sx;
        if (j < y0) y0 = j - sy;
        if (j > y1) y1 = j + sy;
    }
    if ((x1 - x0 + 1) * (y1 - y0 + 1) > max_bins_ + 4096) {
        x0 = std::min(cap_w_ ? cap_ox_ : i, i);
        x1 = std::max(cap_w_ ? cap_ox_ + cap_w_ - 1 : i, i);
        y0 = std::min(cap_h_ ? cap_oy_ : j, j);
        y1 = std::max(cap_h_ ? cap_oy_ + cap_h_ - 1 : j, j);
        // The bounding box, widened in the wider room to the grid cap: the
        // rectangle then holds every bin the box can reach without another
        // copy, and stays at the size of one grid.
        const std::int64_t bw = x1 - x0 + 1, bh = y1 - y0 + 1;
        if (max_bins_ / bh > bw) x1 = x0 + max_bins_ / bh - 1;
        else if (max_bins_ / bw > bh) y1 = y0 + max_bins_ / bw - 1;
    }
    const std::int64_t w = x1 - x0 + 1, h = y1 - y0 + 1;
    std::vector<Count> counts(static_cast<std::size_t>(w * h), 0);
    for (std::int64_t r = 0; r < cap_h_; ++r) {
        std::copy_n(cap_counts_.begin() + r * cap_w_, cap_w_,
                    counts.begin() + (cap_oy_ + r - y0) * w + (cap_ox_ - x0));
    }
    cap_ox_ = x0; cap_oy_ = y0; cap_w_ = w; cap_h_ = h;
    cap_counts_.swap(counts);
}

template <class Count>
CountGrid<Count> CountGridBuilder<Count>::finish() {
    CountGrid<Count> g;
    g.base_bin = base_bin_;
    g.level = level_;
    if (!any_) return g;
    g.origin_x = shift_down(min_i0_, level_);
    g.origin_y = shift_down(min_j0_, level_);
    g.nx = shift_down(max_i0_, level_) - g.origin_x + 1;
    g.ny = shift_down(max_j0_, level_) - g.origin_y + 1;
    // The allocated rectangle holds the box with some slack: compact the rows
    // in place (the destination is never to the right of its source) and drop
    // the tail, rather than allocating the grid next to the rectangle.
    const std::int64_t ox = g.origin_x - cap_ox_, oy = g.origin_y - cap_oy_;
    for (std::int64_t j = 0; j < g.ny; ++j) {
        std::copy_n(cap_counts_.begin() + (oy + j) * cap_w_ + ox, g.nx,
                    cap_counts_.begin() + j * g.nx);
    }
    cap_counts_.resize(static_cast<std::size_t>(g.nx * g.ny));
    g.counts = std::move(cap_counts_);
    return g;
}

template struct CountGrid<std::int64_t>;
template struct CountGrid<std::uint32_t>;
template class CountGridBuilder<std::int64_t>;
template class CountGridBuilder<std::uint32_t>;

// ============================================================================
// Tissue mask: the cut
// ============================================================================

namespace {

/// Local (window x window) sums of the fine grid, edge cells repeated outside
/// the grid, as in the prototype of REPORT-2 §2.5. One array of the grid size
/// plus a scratch column; the sums saturate at the count type's maximum.
std::vector<std::uint32_t> local_count_sums(const FineGrid& fine, int window) {
    const int r = std::max(window, 1) / 2;
    const int w = 2 * r + 1;
    const std::int64_t nx = fine.nx, ny = fine.ny;
    const std::size_t n = static_cast<std::size_t>(nx * ny);
    const double umax = static_cast<double>(std::numeric_limits<std::uint32_t>::max());
    auto saturate = [umax](std::uint64_t s) {
        return s > static_cast<std::uint64_t>(umax) ? std::numeric_limits<std::uint32_t>::max()
                                                    : static_cast<std::uint32_t>(s);
    };
    std::vector<std::uint32_t> local(n, 0);
    if (n == 0) return local;
    // Rows, then columns; both passes repeat the edge cell.
    for (std::int64_t j = 0; j < ny; ++j) {
        const std::uint32_t* row = fine.counts.data() + static_cast<std::size_t>(j * nx);
        std::uint32_t* out = local.data() + static_cast<std::size_t>(j * nx);
        for (std::int64_t i = 0; i < nx; ++i) {
            std::uint64_t s = 0;
            for (int d = -r; d <= r; ++d) {
                s += row[std::clamp<std::int64_t>(i + d, 0, nx - 1)];
            }
            out[i] = saturate(s);
        }
    }
    if (r > 0) {
        std::vector<std::uint32_t> col(static_cast<std::size_t>(ny)), sum(static_cast<std::size_t>(ny));
        for (std::int64_t i = 0; i < nx; ++i) {
            for (std::int64_t j = 0; j < ny; ++j) col[static_cast<std::size_t>(j)] = local[static_cast<std::size_t>(j * nx + i)];
            for (std::int64_t j = 0; j < ny; ++j) {
                std::uint64_t s = 0;
                for (int d = -r; d <= r; ++d) {
                    s += col[static_cast<std::size_t>(std::clamp<std::int64_t>(j + d, 0, ny - 1))];
                }
                sum[static_cast<std::size_t>(j)] = saturate(s);
            }
            for (std::int64_t j = 0; j < ny; ++j) local[static_cast<std::size_t>(j * nx + i)] = sum[static_cast<std::size_t>(j)];
        }
    }
    return local;
}

/// Two-normal mixture fitted to a weighted histogram of values (the plain EM
/// of conf_core.fit_two_component, the prototype of REPORT-2 §2.5: Baysor's
/// q10/q90 initialisation, sigma = (q90 - q10) / 4, values above q90 + 3 sigma
/// dropped as outliers, convergence on the means at 1e-4, at most 1000
/// iterations). `values` are (x, weight) pairs; the signal is the component
/// with the smaller mean.
struct WeightedTwoNormal {
    bool two_components = false;  ///< false: one mode (or a failed fit)
    double mu_signal = 0.0;
    double mu_noise = 0.0;
};

WeightedTwoNormal fit_two_normals(std::vector<std::pair<double, double>> values) {
    WeightedTwoNormal result;
    std::sort(values.begin(), values.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    double total = 0.0;
    std::size_t distinct = 0;
    double previous = 0.0;
    for (const auto& [x, w] : values) {
        total += w;
        if (distinct == 0 || x != previous) {
            ++distinct;
            previous = x;
        }
    }
    if (!(total > 0.0) || distinct < 2) return result;
    auto quantile = [&](double p) {
        const double target = p * total;
        double acc = 0.0;
        for (const auto& [x, w] : values) {
            acc += w;
            if (acc >= target) return x;
        }
        return values.back().first;
    };
    const double q10 = quantile(0.10), q90 = quantile(0.90);
    const double init_std = std::max((q90 - q10) / 4.0, 1e-12);
    const double outlier_threshold = q90 + 3.0 * init_std;
    // Values above the threshold are outliers (the values are sorted).
    values.erase(std::upper_bound(values.begin(), values.end(), outlier_threshold,
                                  [](double t, const auto& v) { return t < v.first; }),
                 values.end());
    if (values.empty()) return result;
    double mu[2] = {q10, q90}, sigma[2] = {init_std, init_std}, pi[2] = {0.5, 0.5};
    auto normal_pdf = [](double x, double m, double s) {
        const double d = x - m;
        return std::exp(-0.5 * d * d / (s * s)) / (s * std::sqrt(2.0 * kPi));
    };
    std::vector<std::pair<double, double>> resp;  // per kept value: (a0, a1) of this iteration
    resp.reserve(values.size());
    for (int iter = 0; iter < 1000; ++iter) {
        double new_pi[2] = {0.0, 0.0}, new_mu[2] = {0.0, 0.0}, new_var[2] = {0.0, 0.0};
        double n[2] = {0.0, 0.0};
        resp.clear();
        for (const auto& [x, w] : values) {
            const double p0 = pi[0] * normal_pdf(x, mu[0], sigma[0]);
            const double p1 = pi[1] * normal_pdf(x, mu[1], sigma[1]);
            const double s = p0 + p1;
            const double a0 = s > 0.0 ? p0 / s : 0.5, a1 = s > 0.0 ? p1 / s : 0.5;
            resp.emplace_back(a0, a1);
            n[0] += a0 * w;
            n[1] += a1 * w;
            new_mu[0] += a0 * w * x;
            new_mu[1] += a1 * w * x;
        }
        for (int c = 0; c < 2; ++c) {
            new_mu[c] = n[c] > 0.0 ? new_mu[c] / n[c] : 0.0;
            new_pi[c] = n[c] / std::max(n[0] + n[1], 1e-30);
        }
        // The variances are sums of the same responsibilities around the new
        // means: the second pass reuses them instead of recomputing them.
        for (std::size_t k = 0; k < values.size(); ++k) {
            const double x = values[k].first, w = values[k].second;
            const double a0 = resp[k].first, a1 = resp[k].second;
            new_var[0] += a0 * w * (x - new_mu[0]) * (x - new_mu[0]);
            new_var[1] += a1 * w * (x - new_mu[1]) * (x - new_mu[1]);
        }
        double new_sigma[2];
        for (int c = 0; c < 2; ++c) {
            const double var = n[c] > 0.0 ? new_var[c] / n[c] : 0.0;
            new_sigma[c] = std::max(std::sqrt(std::max(var, 0.0)), 1e-12);
        }
        const double diff = std::max(
            std::abs(new_mu[0] - mu[0]) / std::max(std::abs(mu[0]), 1e-20),
            std::abs(new_mu[1] - mu[1]) / std::max(std::abs(mu[1]), 1e-20));
        for (int c = 0; c < 2; ++c) {
            mu[c] = new_mu[c];
            sigma[c] = new_sigma[c];
            pi[c] = new_pi[c];
        }
        if (diff < 1e-4) break;
    }
    if (mu[0] > mu[1]) std::swap(mu[0], mu[1]);  // signal = the shorter distance (denser cells)
    if (!(std::isfinite(mu[0]) && std::isfinite(mu[1])) || !(mu[0] > 0.0) ||
        !(mu[1] > mu[0])) {
        return result;  // degenerate: no two distinct components
    }
    result.two_components = true;
    result.mu_signal = mu[0];
    result.mu_noise = mu[1];
    return result;
}

/// Side of the local-count window in fine cells (odd).
int mask_window(const ComponentParams& params) { return std::max(params.mask_window, 1) | 1; }

/// The cut, on the local sums of the fine grid (`local` empty: computed here).
MaskCut mask_cut_with(const FineGrid& fine, const ComponentParams& params,
                      const std::vector<std::uint32_t>* given) {
    MaskCut cut;
    cut.factor = params.mask_cut_factor;
    cut.window = mask_window(params);
    cut.bin_um = fine.bin_size();
    if (fine.counts.empty() || fine.n_molecules() == 0) return cut;
    std::vector<std::uint32_t> own;
    if (given == nullptr) {
        own = local_count_sums(fine, cut.window);
        given = &own;
    }
    const std::vector<std::uint32_t>& local = *given;
    // The molecule-weighted distribution of the local counts: every molecule
    // contributes its cell's local count.
    std::vector<std::pair<std::uint32_t, std::uint64_t>> hist;
    std::uint32_t max_local = 0;
    for (const auto& c : local) max_local = std::max(max_local, c);
    if (max_local <= (std::uint32_t{1} << 20)) {
        std::vector<std::uint64_t> weight(static_cast<std::size_t>(max_local) + 1, 0);
        for (std::size_t b = 0; b < local.size(); ++b) {
            if (fine.counts[b] == 0) continue;
            weight[local[b]] += fine.counts[b];
        }
        for (std::uint32_t l = 0; l <= max_local; ++l) {
            if (weight[l] > 0) hist.emplace_back(l, weight[l]);
        }
    } else {  // a very dense slide: only the distinct counts
        std::map<std::uint32_t, std::uint64_t> sparse;
        for (std::size_t b = 0; b < local.size(); ++b) {
            if (fine.counts[b] == 0) continue;
            sparse[local[b]] += fine.counts[b];
        }
        for (const auto& [l, w] : sparse) hist.emplace_back(l, w);
    }
    if (hist.size() < 2) return cut;  // one local count: a single mode
    const double area = static_cast<double>(cut.window) * cut.bin_um *
                        static_cast<double>(cut.window) * cut.bin_um;
    std::vector<std::pair<double, double>> values;
    values.reserve(hist.size());
    for (const auto& [l, w] : hist) {
        values.emplace_back(std::sqrt(params.mask_nn_k * area /
                                      (kPi * static_cast<double>(l))),
                            static_cast<double>(w));
    }
    const WeightedTwoNormal fit = fit_two_normals(std::move(values));
    if (!fit.two_components) return cut;
    const double d_cut = fit.mu_signal * std::max(cut.factor, 1e-9);
    const double rho = params.mask_nn_k / (kPi * d_cut * d_cut);
    if (!(rho > 0.0) || !std::isfinite(rho)) return cut;
    const std::int64_t l_cut = static_cast<std::int64_t>(std::ceil(rho * area - 1e-9));
    if (l_cut < 1) return cut;
    cut.applied = true;
    cut.local_cut = l_cut;
    cut.rho_cut = static_cast<double>(l_cut) / area;
    cut.signal_mean_um = fit.mu_signal;
    return cut;
}

/// The masked grid, on the local sums of the fine grid (`given` empty: computed
/// here). The all-molecule counts are not copied: only the geometry is.
DensityGrid masked_grid_with(const DensityGrid& all_molecules, const FineGrid& fine,
                             const MaskCut& cut, const std::vector<std::uint32_t>* given) {
    DensityGrid g;
    g.base_bin = all_molecules.base_bin;
    g.level = all_molecules.level;
    g.origin_x = all_molecules.origin_x;
    g.origin_y = all_molecules.origin_y;
    g.nx = all_molecules.nx;
    g.ny = all_molecules.ny;
    g.counts.assign(all_molecules.counts.size(), 0);
    if (!cut.applied || cut.local_cut < 1 || fine.counts.empty()) return g;
    std::vector<std::uint32_t> own;
    if (given == nullptr) {
        own = local_count_sums(fine, cut.window);
        given = &own;
    }
    const std::vector<std::uint32_t>& local = *given;
    const double fine_bin = fine.bin_size(), coarse_bin = all_molecules.bin_size();
    const std::int64_t cells_per_coarse = static_cast<std::int64_t>(
        std::llround(coarse_bin / fine_bin));
    for (std::int64_t j = 0; j < fine.ny; ++j) {
        for (std::int64_t i = 0; i < fine.nx; ++i) {
            const std::size_t b = static_cast<std::size_t>(j * fine.nx + i);
            if (local[b] < static_cast<std::uint32_t>(std::min<std::int64_t>(
                                   cut.local_cut, std::numeric_limits<std::uint32_t>::max()))) {
                continue;
            }
            // The fine cell lies inside one coarse bin (the fine cell divides
            // the coarse one; see scan_density_grid).
            const std::int64_t ci = floor_div(fine.origin_x + i, std::max<std::int64_t>(cells_per_coarse, 1)) -
                                    all_molecules.origin_x;
            const std::int64_t cj = floor_div(fine.origin_y + j, std::max<std::int64_t>(cells_per_coarse, 1)) -
                                    all_molecules.origin_y;
            if (ci < 0 || ci >= all_molecules.nx || cj < 0 || cj >= all_molecules.ny) continue;
            g.counts[static_cast<std::size_t>(cj * all_molecules.nx + ci)] += fine.counts[b];
        }
    }
    return g;
}

} // namespace

MaskCut mask_cut(const FineGrid& fine, const ComponentParams& params) {
    return mask_cut_with(fine, params, nullptr);
}

DensityGrid masked_grid(const DensityGrid& all_molecules, const FineGrid& fine,
                        const MaskCut& cut) {
    return masked_grid_with(all_molecules, fine, cut, nullptr);
}

DensityGrid scan_density_grid(const std::string& path, const MoleculeInputOptions& opts,
                              const ComponentParams& params, DatasetSummary* summary, FineGrid* fine) {
    DensityGridBuilder builder(params.base_bin, params.max_bins);
    std::optional<FineGridBuilder> fine_builder;
    // The fine grid's base cells divide the density grid's base cells.
    const double ratio = params.base_bin / params.mask_bin;
    const std::int64_t cells_per_bin = static_cast<std::int64_t>(std::llround(ratio));
    if (fine) {
        if (cells_per_bin < 1 || std::abs(ratio - static_cast<double>(cells_per_bin)) > 1e-9) {
            throw std::invalid_argument("component detection: the mask bin must divide the density bin");
        }
        fine_builder.emplace(params.mask_bin, params.mask_max_bins);
    }
    const auto excluded = gene_exclusion_predicate(opts.exclude_genes);
    std::vector<std::int64_t> gene_counts;  // by table gene index
    std::vector<signed char> gene_excluded;  // -1 unknown, 0 kept, 1 excluded
    const std::int64_t min_count = std::max(opts.min_molecules_per_gene, 1);
    MoleculeTable table(path, opts);
    const bool has_z = table.has_z();
    ZVariation z;
    // Molecules of a gene that has not reached --min-molecules-per-gene yet,
    // held by the base-cell indices of the finest grid in use (16 bytes per
    // molecule; the other grids' cells are derived from these).
    const bool hold = fine_builder.has_value();
    const std::int64_t hold_div = hold ? cells_per_bin : 1;
    auto hold_index = [&](double v) {
        return fine_builder ? fine_builder->base_index(v) : builder.base_index(v);
    };
    std::vector<std::vector<std::pair<std::int64_t, std::int64_t>>> pending;
    auto add_molecule = [&](std::int64_t i0, std::int64_t j0) {
        const std::int64_t ci = floor_div(i0, hold_div), cj = floor_div(j0, hold_div);
        builder.add_binned(ci, cj);
        if (fine_builder) fine_builder->add_binned(i0, j0);
    };

    // Same rows and gene filters as summarize_dataset / load_molecules:
    // excluded genes are counted but not kept, and a gene's molecules enter
    // the grid once the gene reaches --min-molecules-per-gene.
    table.for_each_row(ScanColumns{}, [&](const TableRow& row) {
        const auto id = static_cast<std::size_t>(row.gene);
        if (id >= gene_counts.size()) {
            gene_counts.resize(id + 1, 0);
            gene_excluded.resize(id + 1, -1);
        }
        if (gene_excluded[id] < 0) gene_excluded[id] = excluded(table.gene_names()[id]) ? 1 : 0;
        const std::int64_t count = ++gene_counts[id];
        if (gene_excluded[id]) return;
        if (has_z) z.add(row.gene, row.z);
        if (count < min_count) {  // held back until the gene reaches the threshold
            if (id >= pending.size()) pending.resize(id + 1);
            pending[id].emplace_back(hold_index(row.x), hold_index(row.y));
            return;
        }
        if (count == min_count && id < pending.size()) {
            for (const auto& [pi, pj] : pending[id]) add_molecule(pi, pj);
            std::vector<std::pair<std::int64_t, std::int64_t>>().swap(pending[id]);
        }
        add_molecule(hold_index(row.x), hold_index(row.y));
    });
    // Too many invalid rows stop the run here, before any piece is planned
    // (the loader or the chunk store reports the few it drops).
    table.check_input(false);

    if (summary) {
        const KeptGenes kept = keep_genes(gene_counts, table.gene_names(),
                                          opts.min_molecules_per_gene, excluded);
        *summary = DatasetSummary{};
        summary->n_rows = table.n_rows();
        summary->has_z = z.varies([&](int gene) {
            return kept.id[static_cast<std::size_t>(gene)] != 0;
        });
        summary->n_genes = static_cast<int>(kept.names.size());
        summary->n_molecules = kept.total;
    }
    if (fine_builder) *fine = fine_builder->finish();
    return builder.finish();
}

ComponentParams component_params(const ComponentOptions& opts) {
    ComponentParams p;
    p.gap = opts.gap;
    p.mask = opts.mask;
    return p;
}

// ============================================================================
// Component map
// ============================================================================

double ComponentMap::bin_size() const { return base_bin * std::ldexp(1.0, level); }

int ComponentMap::component_of(double x, double y) const {
    if (labels.empty()) return 0;
    std::int64_t i = shift_down(base_bin_index(x, base_bin), level) - origin_x;
    std::int64_t j = shift_down(base_bin_index(y, base_bin), level) - origin_y;
    i = std::clamp<std::int64_t>(i, 0, nx - 1);
    j = std::clamp<std::int64_t>(j, 0, ny - 1);
    return labels[static_cast<std::size_t>(j * nx + i)];
}

namespace {

nlohmann::ordered_json map_json(const ComponentMap& m) {
    return nlohmann::ordered_json{
        {"base_bin", m.base_bin},
        {"level", m.level},
        {"bin", m.bin_size()},
        {"origin", {m.origin_x, m.origin_y}},
        {"shape", {m.nx, m.ny}},
        {"n_components", m.n_components},
        {"labels_rle", nlohmann::json::parse(labels_rle_json(m.labels))},
    };
}

} // namespace

std::string ComponentMap::to_json() const { return map_json(*this).dump(); }

bool ComponentMap::operator==(const ComponentMap& o) const {
    return base_bin == o.base_bin && level == o.level && origin_x == o.origin_x &&
           origin_y == o.origin_y && nx == o.nx && ny == o.ny && n_components == o.n_components &&
           labels == o.labels;
}

// ============================================================================
// Detection
// ============================================================================

namespace {

struct UnionFind {
    std::vector<std::int32_t> parent;
    explicit UnionFind(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    std::int32_t find(std::int32_t a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    }
    void unite(std::int32_t a, std::int32_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (a < b) parent[b] = a; else parent[a] = b;  // smallest index is the root
    }
};

/// Nearest source bin (index, -1 if none) of every bin, by exact Euclidean
/// distance between bin centres (Felzenszwalb & Huttenlocher's separable
/// transform, carrying the arg-min). Deterministic: a function of the mask.
std::vector<std::int32_t> nearest_source_impl(const std::vector<std::uint8_t>& source,
                                              std::int64_t nx, std::int64_t ny) {
    const std::size_t n = static_cast<std::size_t>(nx * ny);
    // Pass 1, rows: nearest source column in the same row.
    std::vector<std::int32_t> col(n, -1);
    for (std::int64_t j = 0; j < ny; ++j) {
        const std::size_t row = static_cast<std::size_t>(j * nx);
        std::int64_t last = -1;
        for (std::int64_t i = 0; i < nx; ++i) {
            if (source[row + i]) last = i;
            col[row + i] = static_cast<std::int32_t>(last);
        }
        last = -1;
        for (std::int64_t i = nx - 1; i >= 0; --i) {
            if (source[row + i]) last = i;
            if (last >= 0 && (col[row + i] < 0 || last - i < i - col[row + i])) {
                col[row + i] = static_cast<std::int32_t>(last);
            }
        }
    }
    // Pass 2, columns: lower envelope of the parabolas (j - q)^2 + f(q).
    std::vector<std::int32_t> result(n, -1);
    std::vector<double> f(static_cast<std::size_t>(ny)), z(static_cast<std::size_t>(ny) + 1);
    std::vector<std::int64_t> v(static_cast<std::size_t>(ny));
    for (std::int64_t i = 0; i < nx; ++i) {
        std::int64_t k = -1;
        for (std::int64_t q = 0; q < ny; ++q) {
            const std::int32_t c = col[static_cast<std::size_t>(q * nx + i)];
            if (c < 0) continue;
            const double d = static_cast<double>(c - i);
            f[static_cast<std::size_t>(q)] = d * d;
            while (k >= 0) {
                const std::int64_t p = v[static_cast<std::size_t>(k)];
                const double s = ((f[static_cast<std::size_t>(q)] + static_cast<double>(q * q)) -
                                  (f[static_cast<std::size_t>(p)] + static_cast<double>(p * p))) /
                                 (2.0 * static_cast<double>(q - p));
                if (s <= z[static_cast<std::size_t>(k)]) { --k; continue; }
                ++k;
                v[static_cast<std::size_t>(k)] = q;
                z[static_cast<std::size_t>(k)] = s;
                z[static_cast<std::size_t>(k) + 1] = std::numeric_limits<double>::infinity();
                break;
            }
            if (k < 0) {
                k = 0;
                v[0] = q;
                z[0] = -std::numeric_limits<double>::infinity();
                z[1] = std::numeric_limits<double>::infinity();
            }
        }
        if (k < 0) continue;
        std::int64_t h = 0;
        for (std::int64_t j = 0; j < ny; ++j) {
            while (z[static_cast<std::size_t>(h) + 1] < static_cast<double>(j)) ++h;
            const std::int64_t q = v[static_cast<std::size_t>(h)];
            result[static_cast<std::size_t>(j * nx + i)] =
                static_cast<std::int32_t>(q * nx + col[static_cast<std::size_t>(q * nx + i)]);
        }
    }
    return result;
}

/// Rectangle that grows over the bins added to it: the extremes of the bins'
/// lower-left corners and of their upper-right ones (empty: x_min > x_max).
struct Box {
    double x_min = std::numeric_limits<double>::infinity(), y_min = std::numeric_limits<double>::infinity();
    double x_max = -std::numeric_limits<double>::infinity(), y_max = -std::numeric_limits<double>::infinity();

    void add(double x, double y, double bin) {
        x_min = std::min(x_min, x);
        y_min = std::min(y_min, y);
        x_max = std::max(x_max, x + bin);
        y_max = std::max(y_max, y + bin);
    }
    bool empty() const { return x_min > x_max; }
};

/// Tissue bins of a grid at a density threshold, joined into pieces.
struct TissuePieces {
    std::vector<std::int32_t> piece;        ///< per bin: piece (raster order of its first bin), -1 not tissue
    std::vector<std::int64_t> molecules;    ///< per piece
    std::vector<std::int64_t> bins;         ///< per piece
    std::vector<std::uint8_t> significant;  ///< per piece: not debris
    std::int64_t largest_bins = 0;
    double min_area = 0;                    ///< the area floor of this partition
};

TissuePieces find_tissue_pieces(const DensityGrid& grid, const ComponentParams& params, double threshold,
                                const std::vector<std::int64_t>* molcounts = nullptr) {
    const std::int64_t nx = grid.nx, ny = grid.ny;
    const std::size_t n = static_cast<std::size_t>(nx * ny);
    const double bin = grid.bin_size();
    const auto& counts = grid.counts;
    // Molecules per piece: from the all-molecule grid when given (the mask only
    // shapes the tissue map; no molecule is removed from the data).
    const std::vector<std::int64_t>& molc = molcounts ? *molcounts : counts;

    // A tissue bin reaches the threshold itself and on average over its 3 x 3
    // neighbourhood (bins outside the grid count as empty): a glass bin that
    // reaches it by chance has empty neighbours, and the edge of a piece does
    // not grow onto the glass.
    std::vector<std::uint8_t> tissue(n, 0);
    {
        std::vector<std::int64_t> row_sum(n, 0);  // sum of the bin and its x neighbours
        for (std::int64_t j = 0; j < ny; ++j) {
            for (std::int64_t i = 0; i < nx; ++i) {
                const std::size_t b = static_cast<std::size_t>(j * nx + i);
                row_sum[b] = counts[b] + (i > 0 ? counts[b - 1] : 0) + (i + 1 < nx ? counts[b + 1] : 0);
            }
        }
        const double box_threshold = 9.0 * threshold;
        for (std::int64_t j = 0; j < ny; ++j) {
            for (std::int64_t i = 0; i < nx; ++i) {
                const std::size_t b = static_cast<std::size_t>(j * nx + i);
                if (static_cast<double>(counts[b]) < threshold) continue;
                const std::int64_t box = row_sum[b] + (j > 0 ? row_sum[b - static_cast<std::size_t>(nx)] : 0) +
                                         (j + 1 < ny ? row_sum[b + static_cast<std::size_t>(nx)] : 0);
                tissue[b] = static_cast<double>(box) >= box_threshold ? 1 : 0;
            }
        }
    }

    // Link the tissue bins whose centres are at most `gap` apart (always the 8
    // neighbours) with union-find. The bins of one run of a row are neighbours,
    // so a run stands for all of them: one union per pair of runs with a bin of
    // the other within the disc is enough. The cost follows the tissue runs of
    // the rows within the gap, not every bin of a half disc (it grew with
    // gap^2 and the gap has no upper bound).
    const double r = std::max(params.gap / bin, std::sqrt(2.0));
    const std::int64_t ri = static_cast<std::int64_t>(std::floor(r));
    UnionFind uf(n);
    // The tissue runs of every row (first and last column) and where each row's
    // runs start; the bins of a run are united here, once.
    std::vector<std::pair<std::int32_t, std::int32_t>> runs;
    std::vector<std::int64_t> row_runs(static_cast<std::size_t>(ny) + 1, 0);
    for (std::int64_t j = 0; j < ny; ++j) {
        row_runs[static_cast<std::size_t>(j)] = static_cast<std::int64_t>(runs.size());
        const auto row = static_cast<std::int32_t>(j * nx);
        for (std::int64_t i = 0; i < nx; ++i) {
            if (!tissue[static_cast<std::size_t>(j * nx + i)]) continue;
            const auto first = static_cast<std::int32_t>(i);
            while (i + 1 < nx && tissue[static_cast<std::size_t>(j * nx + i + 1)]) {
                uf.unite(row + static_cast<std::int32_t>(i), row + static_cast<std::int32_t>(i + 1));
                ++i;
            }
            runs.emplace_back(first, static_cast<std::int32_t>(i));
        }
    }
    row_runs[static_cast<std::size_t>(ny)] = static_cast<std::int64_t>(runs.size());
    auto unite_runs = [&](std::int64_t row_a, const std::pair<std::int32_t, std::int32_t>& a,
                          std::int64_t row_b, const std::pair<std::int32_t, std::int32_t>& b) {
        uf.unite(static_cast<std::int32_t>(row_a * nx + a.first),
                 static_cast<std::int32_t>(row_b * nx + b.first));
    };
    // The same row: runs whose nearest bins are at most `ri` columns apart.
    for (std::int64_t j = 0; j < ny; ++j) {
        const std::int64_t r0 = row_runs[static_cast<std::size_t>(j)];
        const std::int64_t r1 = row_runs[static_cast<std::size_t>(j) + 1];
        for (std::int64_t k = r0; k + 1 < r1; ++k) {
            const auto& a = runs[static_cast<std::size_t>(k)];
            const auto& b = runs[static_cast<std::size_t>(k) + 1];
            if (b.first - a.second <= ri) unite_runs(j, a, j, b);
        }
    }
    // Two rows within the gap: a run of the upper row joins every run of the
    // lower one whose columns are within the half width of the disc there.
    for (std::int64_t dy = 1; dy <= std::min(ri, ny - 1); ++dy) {
        const double reach = r * r - static_cast<double>(dy * dy);
        if (reach < -1e-9) break;
        const auto w = static_cast<std::int64_t>(std::floor(std::sqrt(std::max(reach, 0.0) + 1e-9)));
        for (std::int64_t j = 0; j + dy < ny; ++j) {
            const std::int64_t b0 = row_runs[static_cast<std::size_t>(j + dy)];
            const std::int64_t b1 = row_runs[static_cast<std::size_t>(j + dy) + 1];
            std::int64_t c = b0;  // the lower row's runs are sorted by their first column
            for (std::int64_t k = row_runs[static_cast<std::size_t>(j)];
                 k < row_runs[static_cast<std::size_t>(j) + 1]; ++k) {
                const auto& run = runs[static_cast<std::size_t>(k)];
                while (c < b1 && runs[static_cast<std::size_t>(c)].second + w < run.first) ++c;
                for (std::int64_t m = c; m < b1 && runs[static_cast<std::size_t>(m)].first <= run.second + w; ++m) {
                    unite_runs(j, run, j + dy, runs[static_cast<std::size_t>(m)]);
                }
            }
        }
    }

    TissuePieces tp;
    tp.piece.assign(n, -1);
    {
        std::vector<std::int32_t> root_piece(n, -1);
        for (std::size_t b = 0; b < n; ++b) {
            if (!tissue[b]) continue;
            const std::int32_t root = uf.find(static_cast<std::int32_t>(b));
            if (root_piece[static_cast<std::size_t>(root)] < 0) {
                root_piece[static_cast<std::size_t>(root)] = static_cast<std::int32_t>(tp.molecules.size());
                tp.molecules.push_back(0);
                tp.bins.push_back(0);
            }
            const std::int32_t p = root_piece[static_cast<std::size_t>(root)];
            tp.piece[b] = p;
            tp.molecules[static_cast<std::size_t>(p)] += molc[b];
            ++tp.bins[static_cast<std::size_t>(p)];
        }
    }
    tp.largest_bins = tp.bins.empty() ? 0 : *std::max_element(tp.bins.begin(), tp.bins.end());
    const double min_area = std::min(params.min_component_area,
                                     params.min_component_area_fraction * static_cast<double>(tp.largest_bins) * bin * bin);
    tp.min_area = min_area;
    const double min_molecules = std::min(params.min_component_molecule_fraction * static_cast<double>(grid.n_molecules()),
                                          static_cast<double>(params.min_component_molecules));
    tp.significant.resize(tp.bins.size());
    for (std::size_t p = 0; p < tp.bins.size(); ++p) {
        tp.significant[p] = static_cast<double>(tp.bins[p]) * bin * bin >= min_area &&
                            static_cast<double>(tp.molecules[p]) >= min_molecules ? 1 : 0;
    }
    if (!tp.molecules.empty()) {  // the piece with the most molecules (first one on ties)
        tp.significant[static_cast<std::size_t>(
            std::max_element(tp.molecules.begin(), tp.molecules.end()) - tp.molecules.begin())] = 1;
    }
    return tp;
}

} // namespace

std::vector<std::int32_t> nearest_source(const std::vector<std::uint8_t>& source,
                                         std::int64_t nx, std::int64_t ny) {
    return nearest_source_impl(source, nx, ny);
}

std::string labels_rle_json(const std::vector<std::int32_t>& labels) {
    nlohmann::ordered_json rle = nlohmann::ordered_json::array();
    for (std::size_t k = 0; k < labels.size();) {
        std::size_t e = k;
        while (e < labels.size() && labels[e] == labels[k]) ++e;
        rle.push_back(labels[k]);
        rle.push_back(e - k);
        k = e;
    }
    return rle.dump();
}

std::vector<std::int32_t> labels_from_rle_json(const std::string& rle_json,
                                               std::int64_t n, std::int32_t max_label,
                                               const std::string& what) {
    const nlohmann::json rle = nlohmann::json::parse(rle_json);
    if (!rle.is_array() || rle.size() % 2 != 0) {
        throw std::runtime_error(what + ": odd run-length list");
    }
    std::vector<std::int32_t> labels;
    labels.reserve(static_cast<std::size_t>(std::max<std::int64_t>(n, 0)));
    for (std::size_t k = 0; k < rle.size(); k += 2) {
        const auto label = rle[k].get<std::int32_t>();
        const auto run = rle[k + 1].get<std::int64_t>();
        if (label < 0 || label > max_label || run <= 0 ||
            static_cast<std::int64_t>(labels.size()) + run > n) {
            throw std::runtime_error(what + ": invalid run");
        }
        labels.insert(labels.end(), static_cast<std::size_t>(run), label);
    }
    if (static_cast<std::int64_t>(labels.size()) != n) {
        throw std::runtime_error(what + ": the runs do not cover the grid");
    }
    return labels;
}

ComponentDetection detect_components(const DensityGrid& grid_all, const FineGrid* fine,
                                     const ComponentParams& params) {
    ComponentDetection det;
    det.params = params;
    det.grid = grid_all;
    det.map.base_bin = grid_all.base_bin;
    det.map.level = grid_all.level;
    det.map.origin_x = grid_all.origin_x;
    det.map.origin_y = grid_all.origin_y;
    det.map.nx = grid_all.nx;
    det.map.ny = grid_all.ny;
    const std::int64_t nx = grid_all.nx, ny = grid_all.ny;
    const std::size_t n = static_cast<std::size_t>(nx * ny);
    if (n == 0 || grid_all.n_molecules() == 0) {
        det.map.nx = det.map.ny = 0;
        return det;
    }
    if (n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("component detection: grid too large");
    }
    const double bin = grid_all.bin_size();
    // All molecules: every molecule count and the size rule read this grid.
    const auto& counts = grid_all.counts;
    // The tissue map: the all-molecule grid, or the grid-only mask of it. The
    // masked grid has the same bins, so the two are comparable.
    DensityGrid masked;
    const DensityGrid* signal = &grid_all;
    if (fine != nullptr && params.mask && !fine->counts.empty()) {
        const std::vector<std::uint32_t> local = local_count_sums(*fine, mask_window(params));
        det.mask = mask_cut_with(*fine, params, &local);
        det.mask.computed = true;
        if (det.mask.applied) {
            masked = masked_grid_with(grid_all, *fine, det.mask, &local);
            if (masked.counts.size() == counts.size()) {
                det.masked = std::move(masked);
                signal = &*det.masked;
                det.mask.dropped_molecules = grid_all.n_molecules() - signal->n_molecules();
                det.mask.dropped_fraction = static_cast<double>(det.mask.dropped_molecules) /
                                            static_cast<double>(grid_all.n_molecules());
            } else {
                det.mask.applied = false;
            }
        }
    }
    const std::vector<std::int64_t>& sig_counts = signal->counts;

    // Reference density: the bin count of the median molecule. Robust to any
    // amount of empty glass, as long as most molecules are in tissue.
    {
        std::vector<std::int64_t> occupied;
        for (auto c : sig_counts) if (c > 0) occupied.push_back(c);
        std::sort(occupied.begin(), occupied.end());
        const std::int64_t total = signal->n_molecules();
        std::int64_t acc = 0;
        for (auto c : occupied) {
            acc += c;
            if (2 * acc >= total) { det.reference_count = static_cast<double>(c); break; }
        }
    }
    det.tissue_threshold = std::max(params.tissue_fraction * det.reference_count,
                                    static_cast<double>(params.tissue_min_count));
    const TissuePieces tp = find_tissue_pieces(*signal, params, det.tissue_threshold, &counts);
    const std::vector<std::int32_t>& piece = tp.piece;
    const std::vector<std::int64_t>& piece_molecules = tp.molecules;
    std::vector<std::uint8_t> significant = tp.significant;
    det.dense_threshold = std::max(params.dense_factor * params.tissue_fraction * det.reference_count,
                                   static_cast<double>(params.tissue_min_count));
    const TissuePieces dense = find_tissue_pieces(*signal, params, det.dense_threshold);
    // No component without dense tissue: a piece must hold at least the size
    // rule's minimum area of tissue at the dense-check threshold (10 % of the
    // reference); a clump of ambient RNA (or dust) that passes the size rule
    // at the low threshold is debris, not a piece. The molecule floor of the
    // size rule is not applied here: the sparse cores of a TMA keep only part
    // of their molecules above the dense threshold.
    if (det.mask.applied && params.mask_require_dense_tissue) {
        std::vector<std::int64_t> dense_bins(significant.size(), 0);
        for (std::size_t b = 0; b < n; ++b) {
            const std::int32_t p = piece[b];
            if (p >= 0 && dense.piece[b] >= 0) ++dense_bins[static_cast<std::size_t>(p)];
        }
        for (std::size_t p = 0; p < significant.size(); ++p) {
            if (!significant[p]) continue;
            if (static_cast<double>(dense_bins[p]) * bin * bin >= tp.min_area) continue;
            significant[p] = 0;
            ++det.demoted_pieces;
            det.demoted_molecules += piece_molecules[p];
        }
    }
    std::int64_t largest = tp.largest_bins;
    bool any_significant = false;
    for (std::size_t p = 0; p < significant.size(); ++p) any_significant |= significant[p] != 0;
    if (!any_significant) largest = 0;
    for (std::size_t p = 0; p < piece_molecules.size(); ++p) {
        if (!significant[p]) {
            ++det.n_debris;
            det.debris_molecules += piece_molecules[p];
        }
    }

    det.tissue.assign(n, 0);
    std::vector<std::uint8_t> source(n, 0);
    for (std::size_t b = 0; b < n; ++b) {
        if (piece[b] < 0) {
            det.background_molecules += counts[b];
        } else if (significant[static_cast<std::size_t>(piece[b])]) {
            det.tissue[b] = 1;
            source[b] = 1;
        } else {
            det.tissue[b] = 2;
        }
    }

    // No tissue at all (a handful of molecules, or every piece demoted): one
    // component holding every bin; the statistics below give it the box of its
    // molecules, since it has no tissue.
    const bool single = largest == 0;
    std::vector<std::int32_t> nearest;
    if (single) {
        det.map.n_components = 1;
        det.map.labels.assign(n, 1);
    } else {
        // Background bins go to the component of their nearest significant
        // tissue bin; a debris piece goes whole to the component of its bin
        // closest to a significant tissue bin (ties: raster order).
        nearest = nearest_source_impl(source, nx, ny);
        const std::size_t n_pieces = piece_molecules.size();
        std::vector<std::int32_t> debris_source(n_pieces, -1);
        std::vector<std::int64_t> debris_dist(n_pieces, std::numeric_limits<std::int64_t>::max());
        for (std::size_t b = 0; b < n; ++b) {
            const std::int32_t p = piece[b];
            if (p < 0 || significant[static_cast<std::size_t>(p)]) continue;
            const std::int32_t s = nearest[b];
            if (s < 0) continue;
            const std::int64_t bi = static_cast<std::int64_t>(b % static_cast<std::size_t>(nx));
            const std::int64_t bj = static_cast<std::int64_t>(b / static_cast<std::size_t>(nx));
            const std::int64_t dx = bi - s % nx, dy = bj - s / nx;
            const std::int64_t d2 = dx * dx + dy * dy;
            if (d2 < debris_dist[static_cast<std::size_t>(p)]) {
                debris_dist[static_cast<std::size_t>(p)] = d2;
                debris_source[static_cast<std::size_t>(p)] = s;
            }
        }
        std::vector<std::int32_t> raw_label(n);
        for (std::size_t b = 0; b < n; ++b) {
            const std::int32_t p = piece[b];
            if (p >= 0 && !significant[static_cast<std::size_t>(p)]) {
                const std::int32_t s = debris_source[static_cast<std::size_t>(p)];
                if (s >= 0) nearest[b] = s;
                raw_label[b] = piece[static_cast<std::size_t>(s >= 0 ? s : nearest[b])];
            } else {
                raw_label[b] = piece[static_cast<std::size_t>(nearest[b])];
            }
        }
        // Number the components by decreasing molecules (ties: raster order).
        std::vector<std::int64_t> assigned(piece_molecules.size(), 0);
        for (std::size_t b = 0; b < n; ++b) assigned[static_cast<std::size_t>(raw_label[b])] += counts[b];
        std::vector<std::int32_t> order;
        for (std::size_t p = 0; p < piece_molecules.size(); ++p) {
            if (significant[p]) order.push_back(static_cast<std::int32_t>(p));
        }
        std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
            return assigned[static_cast<std::size_t>(a)] > assigned[static_cast<std::size_t>(b)];
        });
        std::vector<std::int32_t> id_of(piece_molecules.size(), 0);
        for (std::size_t k = 0; k < order.size(); ++k) {
            id_of[static_cast<std::size_t>(order[k])] = static_cast<std::int32_t>(k + 1);
        }
        det.map.n_components = static_cast<int>(order.size());
        det.map.labels.resize(n);
        for (std::size_t b = 0; b < n; ++b) det.map.labels[b] = id_of[static_cast<std::size_t>(raw_label[b])];
    }

    // Statistics: molecule counts, the boxes of the occupied and of the tissue
    // bins, and the centroid of the tissue (for the label position).
    const std::size_t n_comp = static_cast<std::size_t>(det.map.n_components);
    det.components.resize(n_comp);
    std::vector<double> sum_i(n_comp, 0), sum_j(n_comp, 0);
    std::vector<std::int64_t> n_bins(n_comp, 0);
    std::vector<Box> mol_box(n_comp), tissue_box(n_comp);
    for (std::size_t k = 0; k < n_comp; ++k) det.components[k].id = static_cast<int>(k + 1);
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            const std::size_t b = static_cast<std::size_t>(j * nx + i);
            const std::size_t k = static_cast<std::size_t>(det.map.labels[b] - 1);
            ComponentInfo& c = det.components[k];
            const double x0 = static_cast<double>(grid_all.origin_x + i) * bin;
            const double y0 = static_cast<double>(grid_all.origin_y + j) * bin;
            c.n_molecules += counts[b];
            if (counts[b] > 0) mol_box[k].add(x0, y0, bin);
            if (det.tissue[b] != 1) continue;
            c.n_tissue_molecules += counts[b];
            c.tissue_area += bin * bin;
            tissue_box[k].add(x0, y0, bin);
            sum_i[k] += static_cast<double>(i);
            sum_j[k] += static_cast<double>(j);
            ++n_bins[k];
        }
    }
    for (std::size_t k = 0; k < n_comp; ++k) {
        ComponentInfo& c = det.components[k];
        c.mol_box = BBox{mol_box[k].x_min, mol_box[k].y_min, mol_box[k].x_max, mol_box[k].y_max};
        // Without tissue the box of the component is the box of its molecules.
        const Box& box = tissue_box[k].empty() ? mol_box[k] : tissue_box[k];
        c.box = BBox{box.x_min, box.y_min, box.x_max, box.y_max};
    }
    // Stability: the pieces at a higher density threshold. Several of them in
    // one component are dense tissue joined by sparse tissue, which is not
    // split (a split through tissue would change the segmentation of the
    // cells there); they are reported instead.
    if (!single) {
        std::vector<char> counted(dense.bins.size(), 0);
        for (std::size_t b = 0; b < n; ++b) {
            const std::int32_t p = dense.piece[b];
            if (p < 0 || !dense.significant[static_cast<std::size_t>(p)] || counted[static_cast<std::size_t>(p)]) continue;
            counted[static_cast<std::size_t>(p)] = 1;  // the piece's first bin in raster order
            ++det.components[static_cast<std::size_t>(det.map.labels[b] - 1)].dense_pieces;
        }
    }

    // Label position: the component's tissue bin nearest to its centroid; a
    // component without tissue (the single one) is labelled at its centre.
    {
        std::vector<double> best(n_comp, std::numeric_limits<double>::infinity());
        for (std::int64_t j = 0; j < ny; ++j) {
            for (std::int64_t i = 0; i < nx; ++i) {
                const std::size_t b = static_cast<std::size_t>(j * nx + i);
                if (det.tissue[b] != 1) continue;
                const std::size_t k = static_cast<std::size_t>(det.map.labels[b] - 1);
                const double ci = sum_i[k] / static_cast<double>(n_bins[k]);
                const double cj = sum_j[k] / static_cast<double>(n_bins[k]);
                const double d = (static_cast<double>(i) - ci) * (static_cast<double>(i) - ci) +
                                 (static_cast<double>(j) - cj) * (static_cast<double>(j) - cj);
                if (d < best[k]) {
                    best[k] = d;
                    det.components[k].label_x = (static_cast<double>(grid_all.origin_x + i) + 0.5) * bin;
                    det.components[k].label_y = (static_cast<double>(grid_all.origin_y + j) + 0.5) * bin;
                }
            }
        }
        if (single) {
            ComponentInfo& c = det.components[0];
            c.label_x = 0.5 * (c.box.x_min + c.box.x_max);
            c.label_y = 0.5 * (c.box.y_min + c.box.y_max);
        }
    }

    if (single) return det;
    // Distances between components: across every edge of the partition, the
    // distance between the two bins' nearest tissue bins. The closest pair of
    // two components always meets on such an edge.
    std::map<std::pair<int, int>, double> pair_distance;
    auto consider = [&](std::size_t b1, std::size_t b2) {
        const int a = det.map.labels[b1], c = det.map.labels[b2];
        if (a == c) return;
        const std::int64_t s1 = nearest[b1], s2 = nearest[b2];
        const double dx = static_cast<double>(s1 % nx - s2 % nx);
        const double dy = static_cast<double>(s1 / nx - s2 / nx);
        const double d = std::sqrt(dx * dx + dy * dy) * bin;
        const auto key = std::make_pair(std::min(a, c), std::max(a, c));
        auto it = pair_distance.find(key);
        if (it == pair_distance.end()) pair_distance.emplace(key, d);
        else it->second = std::min(it->second, d);
    };
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            const std::size_t b = static_cast<std::size_t>(j * nx + i);
            if (i + 1 < nx) consider(b, b + 1);
            if (j + 1 < ny) consider(b, b + static_cast<std::size_t>(nx));
            if (i + 1 < nx && j + 1 < ny) consider(b, b + static_cast<std::size_t>(nx) + 1);
            if (i > 0 && j + 1 < ny) consider(b, b + static_cast<std::size_t>(nx) - 1);
        }
    }
    for (const auto& [key, d] : pair_distance) {
        for (int side = 0; side < 2; ++side) {
            const int a = side == 0 ? key.first : key.second;
            const int other = side == 0 ? key.second : key.first;
            ComponentInfo& c = det.components[static_cast<std::size_t>(a - 1)];
            if (c.nearest == 0 || d < c.nearest_distance) {
                c.nearest = other;
                c.nearest_distance = d;
            }
        }
        if (d < 2.0 * params.gap) det.close_pairs.push_back({key.first, key.second, d});
    }
    return det;
}

ComponentDetection single_piece_detection(const DensityGrid& grid) {
    ComponentDetection det;
    det.grid = grid;
    det.map.base_bin = grid.base_bin;
    det.map.level = grid.level;
    det.map.origin_x = grid.origin_x;
    det.map.origin_y = grid.origin_y;
    det.map.nx = grid.nx;
    det.map.ny = grid.ny;
    const std::size_t n = grid.counts.size();
    if (n == 0 || grid.n_molecules() == 0) {
        det.map.nx = det.map.ny = 0;
        return det;
    }
    det.map.n_components = 1;
    det.map.labels.assign(n, 1);
    const double bin = grid.bin_size();
    bool any = false;
    double min_x = 0, max_x = 0, min_y = 0, max_y = 0;
    for (std::int64_t j = 0; j < grid.ny; ++j) {
        for (std::int64_t i = 0; i < grid.nx; ++i) {
            const std::size_t b = static_cast<std::size_t>(j * grid.nx + i);
            if (grid.counts[b] <= 0) continue;
            const double x0 = static_cast<double>(grid.origin_x + i) * bin;
            const double y0 = static_cast<double>(grid.origin_y + j) * bin;
            if (!any) {
                min_x = x0; max_x = x0 + bin;
                min_y = y0; max_y = y0 + bin;
                any = true;
            } else {
                min_x = std::min(min_x, x0); max_x = std::max(max_x, x0 + bin);
                min_y = std::min(min_y, y0); max_y = std::max(max_y, y0 + bin);
            }
        }
    }
    det.components.resize(1);
    ComponentInfo& c = det.components[0];
    c.id = 1;
    c.n_molecules = grid.n_molecules();
    c.n_tissue_molecules = c.n_molecules;
    c.mol_box = BBox{min_x, min_y, max_x, max_y};
    c.box = c.mol_box;
    c.label_x = 0.5 * (min_x + max_x);
    c.label_y = 0.5 * (min_y + max_y);
    return det;
}

// ============================================================================
// Diagnostics
// ============================================================================

namespace {

std::string fmt_double(const char* format, double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), format, v);
    return buf;
}

std::string pad_left(const std::string& s, std::size_t w) {
    return s.size() >= w ? s : std::string(w - s.size(), ' ') + s;
}

std::string pad_right(const std::string& s, std::size_t w) {
    return s.size() >= w ? s : s + std::string(w - s.size(), ' ');
}

std::string fmt_coord(double v) { return fmt_double("%.0f", v); }

} // namespace

std::vector<std::string> format_component_table(const ComponentDetection& det,
                                                const ComponentPeaks& peaks) {
    std::vector<std::string> lines;
    const double bin = det.grid.bin_size();
    const std::string geometry = "gap threshold " + fmt_double("%g", det.params.gap) +
                                 ", bins of " + fmt_double("%g", bin);
    if (det.n_molecules() == 0) {
        lines.push_back("Tissue pieces: no molecules.");
        return lines;
    }
    if (det.components.size() <= 1) {
        lines.push_back("Tissue pieces: one component (" + format_count(det.n_molecules()) +
                        " molecules; " + geometry + ").");
        return lines;
    }
    lines.push_back("Tissue pieces: " + std::to_string(det.components.size()) + " components (" +
                    geometry + "; coordinates and distances in input units, area in mm² for µm):");
    std::vector<std::vector<std::string>> rows;
    rows.push_back({"id", "molecules", "%", "x range", "y range", "area", "nearest", "peak alone"});
    const double total = static_cast<double>(std::max<std::int64_t>(det.n_molecules(), 1));
    for (std::size_t k = 0; k < det.components.size(); ++k) {
        const ComponentInfo& c = det.components[k];
        rows.push_back({
            std::to_string(c.id),
            format_count(c.n_molecules),
            fmt_double("%.1f", 100.0 * static_cast<double>(c.n_molecules) / total),
            fmt_coord(c.box.x_min) + ".." + fmt_coord(c.box.x_max),
            fmt_coord(c.box.y_min) + ".." + fmt_coord(c.box.y_max),
            fmt_double("%.2f", c.tissue_area / 1e6),
            c.nearest > 0 ? "#" + std::to_string(c.nearest) + " at " + fmt_coord(c.nearest_distance) : "-",
            k < peaks.per_component.size() ? format_bytes(peaks.per_component[k]) : "-",
        });
    }
    rows.push_back({"all", format_count(det.n_molecules()), "100.0", "", "", "", "",
                    format_bytes(peaks.whole)});
    std::vector<std::size_t> width(rows[0].size(), 0);
    for (const auto& r : rows) for (std::size_t c = 0; c < r.size(); ++c) width[c] = std::max(width[c], r[c].size());
    for (const auto& r : rows) {
        std::string line = " ";
        for (std::size_t c = 0; c < r.size(); ++c) {
            const bool left = c == 3 || c == 4 || c == 6;
            line += "  " + (left ? pad_right(r[c], width[c]) : pad_left(r[c], width[c]));
        }
        while (!line.empty() && line.back() == ' ') line.pop_back();
        lines.push_back(line);
    }
    return lines;
}

std::vector<ComponentMessage> component_messages(const ComponentDetection& det,
                                                 const ComponentPeaks& peaks, double available_bytes) {
    std::vector<ComponentMessage> out;
    const double bin = det.grid.bin_size();
    const double total = static_cast<double>(std::max<std::int64_t>(det.n_molecules(), 1));
    if (det.mask.computed) {
        std::string line = "Tissue mask: ";
        if (det.mask.applied) {
            line += std::to_string(det.mask.window) + "x" + std::to_string(det.mask.window) +
                    " local count >= " + std::to_string(det.mask.local_cut) + " (" +
                    fmt_double("%.3g", det.mask.rho_cut) + " molecules/um^2, equivalent distance " +
                    fmt_double("%.2f", det.mask.factor * det.mask.signal_mean_um) + " um, signal mean " +
                    fmt_double("%.2f", det.mask.signal_mean_um) + " um, f = " +
                    fmt_double("%g", det.mask.factor) + "), " +
                    fmt_double("%.1f", 100.0 * det.mask.dropped_fraction) +
                    "% of the molecules dropped from the tissue map.";
            if (det.mask.bin_um > det.params.mask_bin * (1.0 + 1e-9)) {
                line += " The slide is too large for " + fmt_double("%g", det.params.mask_bin) +
                        " um cells: the mask was fitted on " + fmt_double("%g", det.mask.bin_um) +
                        " um cells.";
            }
        } else {
            line += "not applied (the local-density fit has one component); the tissue map is "
                    "the all-molecule one.";
        }
        out.push_back({false, line});
        if (det.demoted_pieces > 0) {
            out.push_back({false, "Tissue mask: " + std::to_string(det.demoted_pieces) +
                           " piece(s) without the size rule's area of tissue at the dense threshold (" +
                           fmt_double("%g", 100.0 * det.params.dense_factor * det.params.tissue_fraction) +
                           "% of the reference density) joined the nearest component (" +
                           format_count(det.demoted_molecules) + " molecules): debris, not a piece."});
        }
    }
    if (det.n_molecules() > 0 && bin > det.params.gap / 2) {
        out.push_back({true, "Tissue pieces: the density bins (" + fmt_double("%g", bin) +
                      ") are coarse for the gap threshold (" + fmt_double("%g", det.params.gap) +
                      "): the extent of the data forced larger bins, so pieces are joined or "
                      "separated only at that resolution."});
    }
    for (const auto& p : det.close_pairs) {
        out.push_back({true, "Tissue pieces: components " + std::to_string(p.a) + " and " +
                      std::to_string(p.b) + " are only " + fmt_coord(p.distance) +
                      " apart (gap threshold " + fmt_double("%g", det.params.gap) +
                      "): borderline, check components.png; the [components] gap key joins or separates them."});
    }
    for (const auto& c : det.components) {
        if (c.dense_pieces < 2) continue;
        out.push_back({false, "Tissue pieces: component " + std::to_string(c.id) + " holds " +
                      std::to_string(c.dense_pieces) + " pieces of denser tissue joined only by sparse tissue "
                      "(below " + fmt_double("%g", 100.0 * det.params.dense_factor * det.params.tissue_fraction) +
                      " % of the reference density); they are kept together, since a split through tissue "
                      "would cut the cells there."});
    }
    const std::int64_t attached = det.debris_molecules + det.background_molecules;
    if (det.components.size() > 1 && attached > 0) {
        std::string text = "Tissue pieces: attached to the nearest component: ";
        if (det.n_debris > 0) {
            text += std::to_string(det.n_debris) + " small piece" + (det.n_debris > 1 ? "s" : "") +
                    " of debris (" + format_count(det.debris_molecules) + " molecules, " +
                    fmt_double("%.2f", 100.0 * static_cast<double>(det.debris_molecules) / total) + "%)";
            if (det.background_molecules > 0) text += " and ";
        }
        if (det.background_molecules > 0) {
            text += format_count(det.background_molecules) + " molecules in bins below the tissue density (" +
                    fmt_double("%.2f", 100.0 * static_cast<double>(det.background_molecules) / total) +
                    "%: glass and sparse tissue)";
        }
        out.push_back({static_cast<double>(attached) >= 0.01 * total, text + "."});
    }
    if (det.components.size() > 1 && available_bytes >= 0 && !peaks.per_component.empty() &&
        peaks.per_component[0] > available_bytes) {
        out.push_back({true, "Tissue pieces: the largest component alone is predicted to need " +
                      format_bytes(peaks.per_component[0]) + ", more than the available " +
                      format_bytes(available_bytes) +
                      ": processing the pieces one at a time will not be enough."});
    }
    return out;
}

std::string components_json(const ComponentDetection& det, const ComponentPeaks& peaks,
                            const ChunkPlan* chunks) {
    using ojson = nlohmann::ordered_json;
    ojson comps = ojson::array();
    for (std::size_t k = 0; k < det.components.size(); ++k) {
        const ComponentInfo& c = det.components[k];
        ojson j = {
            {"id", c.id},
            {"molecules", c.n_molecules},
            {"fraction", det.n_molecules() > 0
                ? static_cast<double>(c.n_molecules) / static_cast<double>(det.n_molecules()) : 0.0},
            {"tissue_molecules", c.n_tissue_molecules},
            {"tissue_area", c.tissue_area},
            {"tissue_bbox", {c.box.x_min, c.box.y_min, c.box.x_max, c.box.y_max}},
            {"molecule_bbox", {c.mol_box.x_min, c.mol_box.y_min, c.mol_box.x_max, c.mol_box.y_max}},
            {"dense_pieces", c.dense_pieces},
            {"label_position", {c.label_x, c.label_y}},
            {"nearest", c.nearest > 0 ? ojson(c.nearest) : ojson(nullptr)},
            {"nearest_distance", c.nearest > 0 ? ojson(c.nearest_distance) : ojson(nullptr)},
        };
        if (k < peaks.per_component.size()) j["predicted_peak_bytes"] = std::round(peaks.per_component[k]);
        comps.push_back(j);
    }
    ojson close = ojson::array();
    for (const auto& p : det.close_pairs) close.push_back({{"a", p.a}, {"b", p.b}, {"distance", p.distance}});
    ojson doc = {
        {"format", "baysor-components"},
        {"version", 1},
        {"units", "input coordinate units after --coordinate-scale (micrometres on every documented platform)"},
        {"n_molecules", det.n_molecules()},
        {"n_components", det.map.n_components},
        {"parameters", {
            {"gap", det.params.gap},
            {"base_bin", det.params.base_bin},
            {"max_bins", det.params.max_bins},
            {"tissue_fraction", det.params.tissue_fraction},
            {"tissue_min_count", det.params.tissue_min_count},
            {"dense_factor", det.params.dense_factor},
            {"min_component_molecule_fraction", det.params.min_component_molecule_fraction},
            {"min_component_molecules", det.params.min_component_molecules},
            {"min_component_area", det.params.min_component_area},
            {"min_component_area_fraction", det.params.min_component_area_fraction},
        }},
        {"reference_count", det.reference_count},
        {"tissue_threshold", det.tissue_threshold},
        {"dense_threshold", det.dense_threshold},
        {"debris_pieces", det.n_debris},
        {"debris_molecules", det.debris_molecules},
        {"background_molecules", det.background_molecules},
        {"predicted_peak_bytes_whole", std::round(peaks.whole)},
        {"components", comps},
        {"close_pairs", close},
    };
    if (det.mask.computed) {
        doc["mask"] = {
            {"applied", det.mask.applied},
            {"local_count_cut", det.mask.local_cut},
            {"rho_cut", det.mask.rho_cut},
            {"signal_mean_um", det.mask.signal_mean_um},
            {"factor", det.mask.factor},
            {"bin", det.mask.bin_um},
            {"window", det.mask.window},
            {"dropped_fraction", det.mask.dropped_fraction},
            {"demoted_pieces", det.demoted_pieces},
            {"demoted_molecules", det.demoted_molecules},
        };
    }
    // Indented, except the map, whose run-length list is one line.
    std::string text = doc.dump(1);
    text.resize(text.size() - 2);  // "\n}"
    // The chunk block is written only when a piece is chunked, so runs below
    // the budget keep byte-identical components.json files.
    std::string chunk_text;
    if (chunks && !chunks->chunks.empty()) {
        chunk_text = ",\n \"chunks\": " + chunks_json(*chunks);
    }
    return text + chunk_text + ",\n \"map\": " + map_json(det.map).dump() + "\n}\n";
}

// ============================================================================
// Map image
// ============================================================================

namespace {

// 5 x 7 glyphs, rows top to bottom, bit 4 = left column.
struct Glyph { char c; std::uint8_t rows[7]; };
constexpr Glyph kGlyphs[] = {
    {'0', {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}},
    {'1', {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}},
    {'2', {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F}},
    {'3', {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E}},
    {'4', {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}},
    {'5', {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}},
    {'6', {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}},
    {'7', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}},
    {'8', {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}},
    {'9', {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}},
    {'u', {0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D}},
    {'m', {0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11}},
    {'.', {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C}},
    {' ', {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
};

const Glyph* find_glyph(char c) {
    for (const auto& g : kGlyphs) if (g.c == c) return &g;
    return nullptr;
}

void put_pixel(Image8& img, int x, int y, Rgb c) {
    if (x < 0 || y < 0 || x >= img.width || y >= img.height) return;
    std::uint8_t* p = img.at(x, y);
    p[0] = c.r; p[1] = c.g; p[2] = c.b;
}

int text_width(const std::string& s, int scale) { return static_cast<int>(s.size()) * 6 * scale - scale; }

void draw_text(Image8& img, const std::string& s, int x, int y, int scale, Rgb color, Rgb halo) {
    for (int pass = 0; pass < 2; ++pass) {
        int cx = x;
        for (char ch : s) {
            const Glyph* g = find_glyph(ch);
            if (g) {
                for (int r = 0; r < 7; ++r) for (int col = 0; col < 5; ++col) {
                    if (!(g->rows[r] & (0x10 >> col))) continue;
                    for (int dy = 0; dy < scale; ++dy) for (int dx = 0; dx < scale; ++dx) {
                        const int px = cx + col * scale + dx, py = y + r * scale + dy;
                        if (pass == 0) {
                            for (int oy = -scale; oy <= scale; ++oy) for (int ox = -scale; ox <= scale; ++ox) {
                                put_pixel(img, px + ox, py + oy, halo);
                            }
                        } else {
                            put_pixel(img, px, py, color);
                        }
                    }
                }
            }
            cx += 6 * scale;
        }
    }
}

Rgb mix(Rgb a, Rgb b, double t) {
    auto m = [t](std::uint8_t x, std::uint8_t y) {
        return static_cast<std::uint8_t>(std::lround((1.0 - t) * x + t * y));
    };
    return Rgb{m(a.r, b.r), m(a.g, b.g), m(a.b, b.b)};
}

} // namespace

Image8 component_schematic(const ComponentDetection& det, const ChunkMap* chunks) {
    const ComponentMap& map = det.map;
    const Rgb white{255, 255, 255};
    if (map.labels.empty()) return Image8(64, 64, 3, 255);
    const std::int64_t nx = map.nx, ny = map.ny, longest = std::max(nx, ny);
    const std::size_t n = static_cast<std::size_t>(nx * ny);
    const DensityGrid& grid = det.grid;
    // Upscale small grids to at least kMinSide px (at most 8 px per bin),
    // downscale large ones to at most kMaxSide.
    constexpr std::int64_t kMinSide = 1000, kMaxSide = 2000;
    const int up = static_cast<int>(std::clamp<std::int64_t>((kMinSide + longest - 1) / longest, 1, 8));
    const int down = longest > kMaxSide ? static_cast<int>((longest + kMaxSide - 1) / kMaxSide) : 1;
    const int width = static_cast<int>((nx * up + down - 1) / down);
    const int height = static_cast<int>((ny * up + down - 1) / down);

    // Occupied bins are shaded by the molecule density (log scale); bins below
    // the tissue density are grey.
    std::int64_t max_count = 1;
    for (auto c : grid.counts) max_count = std::max(max_count, c);
    const double log_max = std::log1p(static_cast<double>(max_count));
    auto bin_color = [&](std::size_t b) {
        const Rgb comp = categorical_color(std::max(map.labels[b], 1) - 1);
        const std::int64_t c = grid.counts[b];
        if (c == 0) return mix(white, comp, 0.08);
        const double v = std::log1p(static_cast<double>(c)) / log_max;
        if (det.tissue[b] == 0) {
            const auto grey = static_cast<std::uint8_t>(std::lround(225.0 - 120.0 * v));
            return Rgb{grey, grey, grey};
        }
        return mix(white, comp, 0.3 + 0.7 * v);
    };

    Image8 img(width, height, 3, 255);
    for (int py = 0; py < height; ++py) {
        for (int px = 0; px < width; ++px) {
            // Average of the bins under this pixel (one bin when not downscaled).
            double r = 0, gr = 0, bl = 0;
            int cnt = 0;
            for (int sy = 0; sy < down; ++sy) for (int sx = 0; sx < down; ++sx) {
                const std::int64_t i = (static_cast<std::int64_t>(px) * down + sx) / up;
                const std::int64_t j = (static_cast<std::int64_t>(py) * down + sy) / up;
                if (i >= nx || j >= ny) continue;
                const Rgb c = bin_color(static_cast<std::size_t>(j * nx + i));
                r += c.r; gr += c.g; bl += c.b;
                ++cnt;
            }
            if (cnt == 0) continue;
            put_pixel(img, px, py, Rgb{static_cast<std::uint8_t>(std::lround(r / cnt)),
                                       static_cast<std::uint8_t>(std::lround(gr / cnt)),
                                       static_cast<std::uint8_t>(std::lround(bl / cnt))});
        }
    }

    // Pixel of a coordinate (y grows downwards, as in the HTML reports).
    const double bin = map.bin_size();
    const double px_per_unit = static_cast<double>(up) / (static_cast<double>(down) * bin);
    const double x0 = static_cast<double>(map.origin_x) * bin, y0 = static_cast<double>(map.origin_y) * bin;

    // Chunk borders and ids, when the piece is chunked. A border is drawn where
    // two neighbouring bins of the grid carry different nonzero chunk labels.
    if (chunks && chunks->labels.size() == n && chunks->n_chunks > 0) {
        const ChunkMap& chunk_map = *chunks;
        const Rgb border{40, 40, 40};
        const auto bin_px_x = [&](std::int64_t i) {
            return std::clamp(static_cast<int>((i * up + down - 1) / down), 0, width - 1);
        };
        const auto bin_px_y = [&](std::int64_t j) {
            return std::clamp(static_cast<int>((j * up + down - 1) / down), 0, height - 1);
        };
        const auto bin_px_x_end = [&](std::int64_t i) {
            return std::clamp(static_cast<int>(((i + 1) * up) / down), 1, width);
        };
        const auto bin_px_y_end = [&](std::int64_t j) {
            return std::clamp(static_cast<int>(((j + 1) * up) / down), 1, height);
        };
        for (std::int64_t j = 0; j < ny; ++j) {
            for (std::int64_t i = 0; i < nx; ++i) {
                const std::int32_t id = chunk_map.labels[static_cast<std::size_t>(j * nx + i)];
                if (id <= 0) continue;
                if (i + 1 < nx && chunk_map.labels[static_cast<std::size_t>(j * nx + i + 1)] != id) {
                    const int px = bin_px_x(i + 1);
                    for (int py = bin_px_y(j); py < bin_px_y_end(j); ++py) put_pixel(img, px, py, border);
                }
                if (j + 1 < ny && chunk_map.labels[static_cast<std::size_t>((j + 1) * nx + i)] != id) {
                    const int py = bin_px_y(j + 1);
                    for (int px = bin_px_x(i); px < bin_px_x_end(i); ++px) put_pixel(img, px, py, border);
                }
            }
        }
        std::vector<double> si(static_cast<std::size_t>(chunk_map.n_chunks), 0);
        std::vector<double> sj(static_cast<std::size_t>(chunk_map.n_chunks), 0);
        std::vector<std::int64_t> nb(static_cast<std::size_t>(chunk_map.n_chunks), 0);
        for (std::int64_t j = 0; j < ny; ++j) {
            for (std::int64_t i = 0; i < nx; ++i) {
                const std::int32_t id = chunk_map.labels[static_cast<std::size_t>(j * nx + i)];
                if (id <= 0) continue;
                si[static_cast<std::size_t>(id - 1)] += static_cast<double>(i);
                sj[static_cast<std::size_t>(id - 1)] += static_cast<double>(j);
                ++nb[static_cast<std::size_t>(id - 1)];
            }
        }
        const int chunk_scale = std::clamp(std::max(width, height) / 900, 1, 3);
        for (int k = 0; k < chunk_map.n_chunks; ++k) {
            if (nb[static_cast<std::size_t>(k)] == 0) continue;
            const double lx = (static_cast<double>(map.origin_x) +
                               si[static_cast<std::size_t>(k)] / static_cast<double>(nb[static_cast<std::size_t>(k)]) + 0.5) * bin;
            const double ly = (static_cast<double>(map.origin_y) +
                               sj[static_cast<std::size_t>(k)] / static_cast<double>(nb[static_cast<std::size_t>(k)]) + 0.5) * bin;
            const std::string s = std::to_string(k + 1);
            const int tw = text_width(s, chunk_scale), th = 7 * chunk_scale;
            const int px = std::clamp(static_cast<int>(std::lround((lx - x0) * px_per_unit)) - tw / 2,
                                      chunk_scale, std::max(chunk_scale, width - tw - chunk_scale));
            const int py = std::clamp(static_cast<int>(std::lround((ly - y0) * px_per_unit)) - th / 2,
                                      chunk_scale, std::max(chunk_scale, height - th - chunk_scale));
            draw_text(img, s, px, py, chunk_scale, border, white);
        }
    }

    const int text_scale = std::clamp(std::max(width, height) / 300, 2, 6);
    const Rgb black{0, 0, 0};
    for (int k = 0; k < map.n_components; ++k) {
        const std::string s = std::to_string(k + 1);
        const auto [lx, ly] = std::pair<double, double>{
            det.components[static_cast<std::size_t>(k)].label_x,
            det.components[static_cast<std::size_t>(k)].label_y};
        const int tw = text_width(s, text_scale), th = 7 * text_scale;
        const int px = std::clamp(static_cast<int>(std::lround((lx - x0) * px_per_unit)) - tw / 2,
                                  text_scale, std::max(text_scale, width - tw - text_scale));
        const int py = std::clamp(static_cast<int>(std::lround((ly - y0) * px_per_unit)) - th / 2,
                                  text_scale, std::max(text_scale, height - th - text_scale));
        draw_text(img, s, px, py, text_scale, black, white);
    }

    // Scale bar: 1, 2 or 5 x 10^k units, about a fifth of the width.
    const double extent = static_cast<double>(width) / px_per_unit;
    double length = std::pow(10.0, std::floor(std::log10(std::max(extent / 5.0, 1e-9))));
    for (double m : {5.0, 2.0}) {
        if (length * m <= extent / 5.0) { length *= m; break; }
    }
    const int bar_px = std::max(1, static_cast<int>(std::lround(length * px_per_unit)));
    std::string label = length >= 1000.0 ? fmt_double("%g", length / 1000.0) + " mm"
                                          : fmt_double("%g", length) + " um";
    const int bar_h = std::max(2, text_scale * 2);
    const int bx = 2 * text_scale + 2, by = height - 2 * text_scale - bar_h - 2;
    for (int y = by - text_scale; y < by + bar_h + text_scale; ++y) {
        for (int x = bx - text_scale; x < bx + bar_px + text_scale; ++x) put_pixel(img, x, y, white);
    }
    for (int y = by; y < by + bar_h; ++y) for (int x = bx; x < bx + bar_px; ++x) put_pixel(img, x, y, black);
    draw_text(img, label, bx, by - 9 * text_scale, text_scale, black, white);
    return img;
}

std::vector<std::uint8_t> components_png(const ComponentDetection& det, const ChunkMap* chunks) {
    return encode_png_image(component_schematic(det, chunks));
}

} // namespace baysor
