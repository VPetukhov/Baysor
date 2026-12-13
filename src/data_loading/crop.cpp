#include "baysor/data_loading/crop.h"

#include "baysor/data_loading/data.h"
#include "baysor/utils/general.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/strings.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace baysor {

namespace {

struct Window {
    std::int64_t ix = 0;   // origin, in bins
    std::int64_t iy = 0;
    std::int64_t iz = 0;
    std::int64_t kx = 1;   // side, in bins
    std::int64_t ky = 1;
    std::int64_t kz = 1;
    std::int64_t n = 0;
    bool operator==(const Window& o) const {
        return ix == o.ix && iy == o.iy && iz == o.iz && kx == o.kx && ky == o.ky && kz == o.kz;
    }
};

/// Fixed histogram grid over the data bounding box. Bin edges are multiples of
/// `bin` (1, 2 or 5 times a power of ten), so the reported bounds are exact
/// decimal numbers.
struct Grid {
    double origin_x = 0, origin_y = 0, origin_z = 0;
    double bin = 1;
    std::int64_t nx = 1, ny = 1, nz = 1;
    bool is_3d = false;

    std::int64_t n_bins() const { return nx * ny * nz; }
    std::int64_t index(std::int64_t ix, std::int64_t iy, std::int64_t iz) const {
        return (iz * ny + iy) * nx + ix;
    }
    std::int64_t bin_of(double v, double origin, std::int64_t count) const {
        if (count <= 1) return 0;
        std::int64_t i = static_cast<std::int64_t>(std::floor((v - origin) / bin));
        return std::min(std::max<std::int64_t>(i, 0), count - 1);
    }
    double edge(std::int64_t i, double origin) const {
        return origin + static_cast<double>(i) * bin;
    }
};

double power_of_ten_below(double value) {
    if (!(value > 0) || !std::isfinite(value)) return 1.0;
    return std::pow(10.0, std::floor(std::log10(value)));
}

} // namespace

AutoCropRequest parse_crop_spec(const std::string& spec, std::int64_t default_target) {
    const std::string s = strip(spec);
    if (s.empty()) throw std::runtime_error("--crop requires a value: 'auto' or 'auto:N'");
    const std::string lower = to_lower(s);

    AutoCropRequest request;
    request.target_molecules = default_target;
    if (lower == "auto") return request;
    const std::string prefix = "auto:";
    if (lower.rfind(prefix, 0) != 0) {
        throw std::runtime_error("Invalid --crop value '" + spec +
                                 "': expected 'auto' or 'auto:N' (N = target molecules)");
    }
    const std::string number = s.substr(prefix.size());
    if (number.empty()) {
        throw std::runtime_error("Invalid --crop value '" + spec + "': missing N in 'auto:N'");
    }
    std::size_t used = 0;
    long long target = 0;
    try {
        target = std::stoll(number, &used);
    } catch (...) {
        used = 0; // GCOVR_EXCL_LINE: gcov artifact
    }
    if (used != number.size() || target <= 0) {
        throw std::runtime_error("Invalid --crop value '" + spec +
                                 "': N must be a positive integer (target molecules)");
    }
    request.target_molecules = target;
    return request;
}

AutoCropResult select_auto_crop(const std::string& path, const MoleculeInputOptions& opts,
                                const AutoCropRequest& request) {
    if (request.target_molecules <= 0) {
        throw std::runtime_error("--crop auto requires a positive target molecule count");
    }

    MoleculeTable table(path, opts);
    const bool table_has_z = table.has_z();

    // ---- Pass 1: bounding box, molecule count and gene frequencies --------
    double min_x = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    double min_z = std::numeric_limits<double>::infinity();
    double max_z = -std::numeric_limits<double>::infinity();
    std::int64_t n_total = 0;
    const bool any_z = table_has_z;
    std::vector<std::int64_t> gene_counts;  // by table gene index

    table.for_each_row(ScanColumns{}, [&](const TableRow& row) {
        min_x = std::min(min_x, row.x);
        max_x = std::max(max_x, row.x);
        min_y = std::min(min_y, row.y);
        max_y = std::max(max_y, row.y);
        if (any_z) {
            min_z = std::min(min_z, row.z);
            max_z = std::max(max_z, row.z);
        }
        ++n_total;
        if (static_cast<std::size_t>(row.gene) >= gene_counts.size()) {
            gene_counts.resize(static_cast<std::size_t>(row.gene) + 1, 0);
        }
        ++gene_counts[static_cast<std::size_t>(row.gene)];
    });

    AutoCropResult result;
    if (n_total == 0) {
        throw std::runtime_error("--crop auto: no molecules pass the input filters");
    }
    table.check_input(false);  // too many invalid rows stop here; the loader reports the few
    result.n_total = n_total;
    result.target_molecules = request.target_molecules;
    result.is_3d = any_z && (max_z > min_z);

    if (n_total <= request.target_molecules) {
        // Nothing to crop: the whole dataset is already at most the target.
        result.cropped = false;
        result.x_min = min_x;
        result.x_max = max_x;
        result.y_min = min_y;
        result.y_max = max_y;
        result.n_molecules = n_total;
        result.z_min = result.is_3d ? min_z : 0.0;
        result.z_max = result.is_3d ? max_z : 0.0;
        result.window_area = (max_x - min_x) * (max_y - min_y) *
                             (result.is_3d ? (max_z - min_z) : 1.0);
        return result;
    }

    const double frame_x = std::max(max_x - min_x, 1e-9);
    const double frame_y = std::max(max_y - min_y, 1e-9);
    const double frame_z = result.is_3d ? std::max(max_z - min_z, 1e-9) : 1.0;
    const int dims = result.is_3d ? 3 : 2;
    const double density = static_cast<double>(n_total) /
                           (frame_x * frame_y * (result.is_3d ? frame_z : 1.0));
    const double initial_side = std::pow(static_cast<double>(request.target_molecules) /
                                         std::max(density, 1e-300), 1.0 / dims);

    // ---- Grid resolution --------------------------------------------------
    // Start at ~16 bins across the initial window (8 in 3D), then coarsen
    // until the whole grid fits the memory guard.
    double decade = power_of_ten_below(initial_side / (result.is_3d ? 8.0 : 16.0));
    if (!(decade > 0)) decade = 1.0; // GCOVR_EXCL_LINE: gcov artifact
    // Coarsen along the 1-2-5 sequence (1, 2, 5, 10, 20, 50, ... times the
    // decade): a plain x10 step divides the bin count by 100 in 2D and collapses
    // the ~16 bins across the window to 2-4.
    double bin = decade;
    int step = 0;

    auto make_grid = [&](double bin_size) {
        Grid g;
        g.bin = bin_size;
        g.is_3d = result.is_3d;
        // Anchor the grid on multiples of the bin size so that the reported
        // bounds are exact decimal numbers.
        g.origin_x = std::floor(min_x / bin_size) * bin_size;
        g.origin_y = std::floor(min_y / bin_size) * bin_size;
        g.origin_z = result.is_3d ? std::floor(min_z / bin_size) * bin_size : 0.0;
        g.nx = std::max<std::int64_t>(1, static_cast<std::int64_t>(
            std::ceil((max_x - g.origin_x) / bin_size)));
        g.ny = std::max<std::int64_t>(1, static_cast<std::int64_t>(
            std::ceil((max_y - g.origin_y) / bin_size)));
        g.nz = result.is_3d ? std::max<std::int64_t>(1, static_cast<std::int64_t>(
            std::ceil((max_z - g.origin_z) / bin_size))) : 1;
        return g;
    };

    Grid grid = make_grid(bin);
    while (grid.n_bins() > request.max_bins) {
        ++step;
        const int mantissa = step % 3;
        if (mantissa == 0) decade *= 10.0;
        bin = decade * (mantissa == 1 ? 2.0 : mantissa == 2 ? 5.0 : 1.0);
        grid = make_grid(bin);
    }

    // ---- Top genes for the composition check ------------------------------
    const std::vector<std::string>& names = table.gene_names();
    std::vector<std::pair<int, std::int64_t>> genes;  // table gene index, count
    for (std::size_t g = 0; g < gene_counts.size(); ++g) {
        if (gene_counts[g] > 0) genes.emplace_back(static_cast<int>(g), gene_counts[g]);
    }
    std::sort(genes.begin(), genes.end(), [&](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return names[static_cast<std::size_t>(a.first)] < names[static_cast<std::size_t>(b.first)];
    });
    const int n_channels = static_cast<int>(
        std::min<std::size_t>(genes.size(), static_cast<std::size_t>(
            std::max(request.composition_genes, 1)))) + 1;   // + "other"
    // The channel of every table gene: a top gene's own, "other" for the rest.
    std::vector<int> top_gene_channel(gene_counts.size(), n_channels - 1);
    for (int i = 0; i + 1 < n_channels; ++i) {
        top_gene_channel[static_cast<std::size_t>(genes[static_cast<std::size_t>(i)].first)] = i;
    }
    std::vector<double> global_freq(static_cast<std::size_t>(n_channels), 0.0);
    std::int64_t top_total = 0;
    for (int i = 0; i + 1 < n_channels; ++i) {
        top_total += genes[static_cast<std::size_t>(i)].second;
    }
    for (int i = 0; i + 1 < n_channels; ++i) {
        global_freq[static_cast<std::size_t>(i)] =
            static_cast<double>(genes[static_cast<std::size_t>(i)].second) / n_total;
    }
    global_freq[static_cast<std::size_t>(n_channels - 1)] =
        static_cast<double>(n_total - top_total) / n_total;

    // ---- Pass 2: histogram of counts and of the top genes -----------------
    const std::int64_t n_bins = grid.n_bins();
    std::vector<std::int64_t> counts(static_cast<std::size_t>(n_bins), 0);
    std::vector<std::int32_t> gene_bins(
        static_cast<std::size_t>(n_bins * n_channels), 0);

    table.for_each_row(ScanColumns{}, [&](const TableRow& row) {
        const std::int64_t ix = grid.bin_of(row.x, grid.origin_x, grid.nx);
        const std::int64_t iy = grid.bin_of(row.y, grid.origin_y, grid.ny);
        const std::int64_t iz = grid.is_3d ? grid.bin_of(row.z, grid.origin_z, grid.nz) : 0;
        const std::int64_t b = grid.index(ix, iy, iz);
        counts[static_cast<std::size_t>(b)]++;
        const int channel = static_cast<std::size_t>(row.gene) < top_gene_channel.size()
            ? top_gene_channel[static_cast<std::size_t>(row.gene)] : n_channels - 1;
        gene_bins[static_cast<std::size_t>(b * n_channels + channel)]++;
    });

    // ---- Prefix sums and the window search --------------------------------
    // Inclusive prefix sums over the (x fastest) grid: P(i) = sum of bins with
    // indices < i along each axis.
    std::vector<std::int64_t> prefix(
        static_cast<std::size_t>((grid.nx + 1) * (grid.ny + 1) * (grid.nz + 1)), 0);
    auto pidx = [&](std::int64_t ix, std::int64_t iy, std::int64_t iz) {
        return (iz * (grid.ny + 1) + iy) * (grid.nx + 1) + ix;
    };
    for (std::int64_t iz = 0; iz < grid.nz; ++iz) {
        for (std::int64_t iy = 0; iy < grid.ny; ++iy) {
            for (std::int64_t ix = 0; ix < grid.nx; ++ix) {
                std::int64_t v = counts[static_cast<std::size_t>(grid.index(ix, iy, iz))];
                prefix[static_cast<std::size_t>(pidx(ix + 1, iy + 1, iz + 1))] =
                    v
                    + prefix[static_cast<std::size_t>(pidx(ix, iy + 1, iz + 1))]
                    + prefix[static_cast<std::size_t>(pidx(ix + 1, iy, iz + 1))]
                    + prefix[static_cast<std::size_t>(pidx(ix + 1, iy + 1, iz))]
                    - prefix[static_cast<std::size_t>(pidx(ix, iy, iz + 1))]
                    - prefix[static_cast<std::size_t>(pidx(ix, iy + 1, iz))]
                    - prefix[static_cast<std::size_t>(pidx(ix + 1, iy, iz))]
                    + prefix[static_cast<std::size_t>(pidx(ix, iy, iz))];
            }
        }
    }
    auto box_sum = [&](std::int64_t x0, std::int64_t y0, std::int64_t z0,
                       std::int64_t kx, std::int64_t ky, std::int64_t kz) {
        return prefix[static_cast<std::size_t>(pidx(x0 + kx, y0 + ky, z0 + kz))]
             - prefix[static_cast<std::size_t>(pidx(x0,      y0 + ky, z0 + kz))]
             - prefix[static_cast<std::size_t>(pidx(x0 + kx, y0,      z0 + kz))]
             - prefix[static_cast<std::size_t>(pidx(x0 + kx, y0 + ky, z0))]
             + prefix[static_cast<std::size_t>(pidx(x0,      y0,      z0 + kz))]
             + prefix[static_cast<std::size_t>(pidx(x0,      y0 + ky, z0))]
             + prefix[static_cast<std::size_t>(pidx(x0 + kx, y0,      z0))]
             - prefix[static_cast<std::size_t>(pidx(x0,      y0,      z0))];
    };

    auto side_bins = [&](double side) {
        return std::max<std::int64_t>(1, static_cast<std::int64_t>(std::llround(side / grid.bin)));
    };

    // The densest window of the given side, and up to `max_alternatives`
    // further near-dense positions (at least half a window apart in each
    // dimension) so that the gene-composition check has something to choose
    // from. Ties are broken by the raster order (z, then y, then x), which
    // keeps the result deterministic.
    auto dense_windows = [&](double side, std::size_t max_alternatives) {
        Window w;
        w.kx = std::min(side_bins(side), grid.nx);
        w.ky = std::min(side_bins(side), grid.ny);
        w.kz = grid.is_3d ? std::min(side_bins(side), grid.nz) : 1;

        struct Candidate { std::int64_t n; std::int64_t ix, iy, iz; };
        std::vector<Candidate> found;
        std::int64_t best = -1;
        for (std::int64_t iz = 0; iz + w.kz <= grid.nz; ++iz) {
            for (std::int64_t iy = 0; iy + w.ky <= grid.ny; ++iy) {
                for (std::int64_t ix = 0; ix + w.kx <= grid.nx; ++ix) {
                    const std::int64_t n = box_sum(ix, iy, iz, w.kx, w.ky, w.kz);
                    if (n > best) {
                        best = n;
                        w.ix = ix; w.iy = iy; w.iz = iz;
                    }
                    if (max_alternatives > 0 && n > 0) found.push_back({n, ix, iy, iz});
                }
            }
        }
        w.n = std::max<std::int64_t>(best, 0);

        std::vector<Window> windows;
        windows.push_back(w);
        if (max_alternatives == 0 || w.n <= 0) return windows;
        std::sort(found.begin(), found.end(), [](const Candidate& a, const Candidate& b) {
            if (a.n != b.n) return a.n > b.n;
            if (a.iz != b.iz) return a.iz < b.iz;
            if (a.iy != b.iy) return a.iy < b.iy;
            return a.ix < b.ix;
        });
        const std::int64_t threshold = static_cast<std::int64_t>(
            std::ceil(0.85 * static_cast<double>(w.n)));
        const std::int64_t sep_x = std::max<std::int64_t>(w.kx / 2, 1);
        const std::int64_t sep_y = std::max<std::int64_t>(w.ky / 2, 1);
        const std::int64_t sep_z = std::max<std::int64_t>(w.kz / 2, 1);
        for (const Candidate& c : found) {
            if (windows.size() >= max_alternatives + 1) break;
            if (c.n < threshold) break;
            bool too_close = false;
            for (const Window& other : windows) {
                if (std::llabs(other.ix - c.ix) < sep_x &&
                    std::llabs(other.iy - c.iy) < sep_y &&
                    std::llabs(other.iz - c.iz) < sep_z) {
                    too_close = true;
                    break;
                }
            }
            if (too_close) continue;
            Window alt = w;
            alt.ix = c.ix; alt.iy = c.iy; alt.iz = c.iz;
            alt.n = c.n;
            windows.push_back(alt);
        }
        return windows;
    };

    const std::int64_t cap = std::max<std::int64_t>(
        request.target_molecules + request.target_molecules / 2, 1);
    // The refit aims at the target within a quarter, so `auto:N` is close to N
    // even in clustered tissue where the density-based first guess overshoots.
    const std::int64_t accept_cap = std::max<std::int64_t>(
        request.target_molecules + request.target_molecules / 4, 1);
    double side = std::min(initial_side, std::max(frame_x, std::max(frame_y, result.is_3d ? frame_z : 0.0)));

    constexpr int kMaxRounds = 16;
    // The refit loop settles on a window side; the alternatives at that side are
    // collected afterwards.
    Window chosen;
    for (int round = 0; round < kMaxRounds; ++round) {
        Window w = dense_windows(side, 0).front();
        chosen = w;
        if (w.n >= request.target_molecules * 3 / 4 && w.n <= accept_cap) break;
        // Damped refit. Dimensions already clamped to the frame (a slab in a
        // thin z-stack) do not slow the growth down.
        const double side_units = static_cast<double>(w.kx) * grid.bin;
        int free_dims = 0;
        if (side_units < frame_x * 0.999) ++free_dims;
        if (side_units < frame_y * 0.999) ++free_dims;
        if (result.is_3d && side_units < frame_z * 0.999) ++free_dims;
        const double exponent = 1.0 / std::max(free_dims, 1);
        const double ratio = static_cast<double>(request.target_molecules) /
                             static_cast<double>(std::max<std::int64_t>(w.n, 1));
        side *= std::min(std::max(std::pow(ratio, exponent), 0.5), 2.0);
        side = std::min(side, std::max(frame_x, std::max(frame_y, result.is_3d ? frame_z : 0.0)));
    }
    // Near-dense alternatives at the chosen side, so the composition check can
    // pick a window whose gene frequencies match the whole dataset best.
    // `dense_windows` returns distinct windows (the alternatives are half a
    // window apart in each dimension), so no de-duplication is needed.
    const auto candidates = dense_windows(static_cast<double>(chosen.kx) * grid.bin,
                                          request.max_alternatives);

    // ---- Evaluate the candidates: composition and occupancy --------------
    struct Scored {
        Window w;
        double correlation = -2.0;
        double occupancy = 0.0;
        int64_t distance = 0;
    };
    std::vector<Scored> scored;
    scored.reserve(candidates.size());
    for (const Window& w : candidates) {
        std::vector<std::int64_t> window_counts(static_cast<std::size_t>(n_channels), 0);
        std::int64_t occupied = 0;
        for (std::int64_t iz = w.iz; iz < w.iz + w.kz; ++iz) {
            for (std::int64_t iy = w.iy; iy < w.iy + w.ky; ++iy) {
                for (std::int64_t ix = w.ix; ix < w.ix + w.kx; ++ix) {
                    const std::int64_t b = grid.index(ix, iy, iz);
                    if (counts[static_cast<std::size_t>(b)] > 0) ++occupied;
                    for (int c = 0; c < n_channels; ++c) {
                        window_counts[static_cast<std::size_t>(c)] +=
                            gene_bins[static_cast<std::size_t>(b * n_channels + c)];
                    }
                }
            }
        }
        const std::int64_t window_bins = w.kx * w.ky * w.kz;
        Scored s;
        s.w = w;
        s.occupancy = static_cast<double>(occupied) / static_cast<double>(std::max<std::int64_t>(window_bins, 1));
        s.distance = std::llabs(w.n - request.target_molecules);

        // Pearson correlation of the gene frequencies (top genes + "other").
        double mean_w = 0.0, mean_g = 0.0;
        for (int c = 0; c < n_channels; ++c) {
            mean_w += static_cast<double>(window_counts[static_cast<std::size_t>(c)]) /
                      static_cast<double>(w.n);
            mean_g += global_freq[static_cast<std::size_t>(c)];
        }
        mean_w /= n_channels;
        mean_g /= n_channels;
        double cov = 0.0, var_w = 0.0, var_g = 0.0;
        for (int c = 0; c < n_channels; ++c) {
            const double fw = static_cast<double>(window_counts[static_cast<std::size_t>(c)]) /
                              static_cast<double>(w.n) - mean_w;
            const double fg = global_freq[static_cast<std::size_t>(c)] - mean_g;
            cov += fw * fg;
            var_w += fw * fw;
            var_g += fg * fg;
        }
        if (var_w > 0 && var_g > 0 && std::isfinite(var_w) && std::isfinite(var_g)) {
            s.correlation = cov / std::sqrt(var_w * var_g);
        } else {
            s.correlation = 1.0;   // degenerate panel: nothing to distinguish
        }
        scored.push_back(s);
    }

    // Prefer windows close to the target size (0.5x - cap) and, among those,
    // the one whose gene composition is closest to the whole dataset. Ties go
    // to the window nearest the target, then to the raster order of the list.
    auto feasible = [&](const Scored& s) {
        return s.w.n >= request.target_molecules / 2 && s.w.n <= cap;
    };
    std::vector<Scored> pool;
    for (const auto& s : scored) if (feasible(s)) pool.push_back(s);
    if (pool.empty()) pool = scored;
    const Scored* best = nullptr;
    for (const auto& s : pool) {
        if (best == nullptr) { best = &s; continue; }
        if (s.correlation > best->correlation + 1e-12) { best = &s; continue; }
        if (std::abs(s.correlation - best->correlation) <= 1e-12) {
            if (s.distance < best->distance) best = &s;
        }
    }

    const Window& w = best->w;
    result.cropped = true;
    result.candidates = static_cast<int>(scored.size());
    result.x_min = grid.edge(w.ix, grid.origin_x);
    result.x_max = grid.edge(w.ix + w.kx, grid.origin_x);
    result.y_min = grid.edge(w.iy, grid.origin_y);
    result.y_max = grid.edge(w.iy + w.ky, grid.origin_y);
    if (result.is_3d) {
        result.z_min = grid.edge(w.iz, grid.origin_z);
        result.z_max = grid.edge(w.iz + w.kz, grid.origin_z);
    } else {
        result.z_min = 0.0;
        result.z_max = 0.0;
    }
    result.n_molecules = w.n;
    result.gene_correlation = best->correlation;
    result.occupancy = best->occupancy;
    result.window_area = (result.x_max - result.x_min) * (result.y_max - result.y_min) *
                         (result.is_3d ? (result.z_max - result.z_min) : 1.0);
    return result;
}

std::string format_auto_crop(const AutoCropResult& crop) {
    std::ostringstream os;
    if (!crop.cropped) {
        os << "auto crop: the dataset has " << format_count(crop.n_total)
           << " molecules, not more than the target, so no crop is applied";
        return os.str();
    }
    os << "auto crop: x [" << format_number(crop.x_min, 6) << ", " << format_number(crop.x_max, 6)
       << "], y [" << format_number(crop.y_min, 6) << ", " << format_number(crop.y_max, 6);
    if (crop.is_3d) {
        os << "], z [" << format_number(crop.z_min, 6) << ", " << format_number(crop.z_max, 6);
    }
    os << "] -> " << format_count(crop.n_molecules) << " molecules (target "
       << format_count(crop.target_molecules) << ", " << format_count(crop.n_total)
       << " in the input), gene-composition r = "
       << format_number(crop.gene_correlation, 6) << ", tissue occupancy "
       << format_number(crop.occupancy, 6) << " (" << crop.candidates << " candidates)";
    return os.str();
}

std::string auto_crop_bounds_args(const AutoCropResult& crop) {
    std::ostringstream os;
    os << "--x-min " << format_number(crop.x_min, 10) << " --x-max " << format_number(crop.x_max, 10)
       << " --y-min " << format_number(crop.y_min, 10) << " --y-max " << format_number(crop.y_max, 10);
    if (crop.is_3d) {
        os << " --z-min " << format_number(crop.z_min, 10) << " --z-max " << format_number(crop.z_max, 10);
    }
    return os.str();
}

} // namespace baysor
