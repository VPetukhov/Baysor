#include "baysor/data_loading/chunks.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#include "baysor/data_loading/atera.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/resource_estimate.h"

namespace baysor {

namespace fs = std::filesystem;

namespace {

constexpr std::int64_t kMaxBaseIndex = std::int64_t{1} << 30;

std::int64_t base_bin_index(double v, double bin) {
    const double q = std::floor(v / bin);
    if (!(q > -static_cast<double>(kMaxBaseIndex))) return -kMaxBaseIndex;
    if (q > static_cast<double>(kMaxBaseIndex)) return kMaxBaseIndex;
    return static_cast<std::int64_t>(q);
}

/// The bin boundary at the cumulative mass closest to `target`, at least
/// `margin` bins from either end of the extent (S2 of the geometry report).
/// Returns -1 when the extent is too short.
template <typename T>
std::int64_t boundary_at(const std::vector<T>& axis_mass, double target, int margin) {
    const std::int64_t n = static_cast<std::int64_t>(axis_mass.size());
    if (n < 2) return -1;
    const std::int64_t m = std::min<std::int64_t>(margin, std::max<std::int64_t>(0, (n - 2) / 2));
    std::int64_t clo = 1 + m, chi = n - 1 - m;
    if (clo > chi) { clo = 1; chi = n - 1; }
    std::int64_t best = clo;
    double best_dev = std::numeric_limits<double>::infinity();
    double cum = 0;
    for (std::int64_t c = 1; c < n; ++c) {
        cum += static_cast<double>(axis_mass[static_cast<std::size_t>(c - 1)]);
        if (c < clo || c > chi) continue;
        const double dev = std::abs(cum - target);
        if (dev < best_dev) {
            best_dev = dev;
            best = c;
        }
    }
    return best;
}

/// Exact Euclidean nearest-source transform with the arg-min (Felzenszwalb &
/// Huttenlocher), deterministic. `source` bins get themselves; every other bin
/// gets the index of its nearest source bin (-1 when there is none). Used to
/// fill the empty bins of a component with the chunk of the nearest occupied
/// bin (the chunk territory).
std::vector<std::int32_t> nearest_source_bins(const std::vector<std::uint8_t>& source,
                                              std::int64_t nx, std::int64_t ny) {
    const std::size_t n = static_cast<std::size_t>(nx * ny);
    std::vector<std::int32_t> col(n, -1);
    for (std::int64_t j = 0; j < ny; ++j) {
        const std::size_t row = static_cast<std::size_t>(j * nx);
        std::int64_t last = -1;
        for (std::int64_t i = 0; i < nx; ++i) {
            if (source[row + static_cast<std::size_t>(i)]) last = i;
            col[row + static_cast<std::size_t>(i)] = static_cast<std::int32_t>(last);
        }
        last = -1;
        for (std::int64_t i = nx - 1; i >= 0; --i) {
            if (source[row + static_cast<std::size_t>(i)]) last = i;
            if (last >= 0 && (col[row + static_cast<std::size_t>(i)] < 0 ||
                              last - i < i - col[row + static_cast<std::size_t>(i)])) {
                col[row + static_cast<std::size_t>(i)] = static_cast<std::int32_t>(last);
            }
        }
    }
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
                const double s =
                    ((f[static_cast<std::size_t>(q)] + static_cast<double>(q * q)) -
                     (f[static_cast<std::size_t>(p)] + static_cast<double>(p * p))) /
                    (2.0 * static_cast<double>(q - p));
                if (s <= z[static_cast<std::size_t>(k)]) --k;
                else break;
            }
            ++k;
            v[static_cast<std::size_t>(k)] = q;
            z[static_cast<std::size_t>(k)] =
                k == 0 ? -std::numeric_limits<double>::infinity()
                       : ((f[static_cast<std::size_t>(q)] + static_cast<double>(q * q)) -
                          (f[static_cast<std::size_t>(v[static_cast<std::size_t>(k - 1)])] +
                           static_cast<double>(v[static_cast<std::size_t>(k - 1)] *
                                               v[static_cast<std::size_t>(k - 1)]))) /
                             (2.0 * static_cast<double>(q - v[static_cast<std::size_t>(k - 1)]));
        }
        if (k < 0) continue;
        std::int64_t q = 0;
        for (std::int64_t j = 0; j < ny; ++j) {
            while (q < k && z[static_cast<std::size_t>(q + 1)] < static_cast<double>(j)) ++q;
            // The nearest source of (i, j) is in row v[q], at the column the row
            // scan found for column i.
            const std::int64_t row = v[static_cast<std::size_t>(q)];
            const std::int32_t c = col[static_cast<std::size_t>(row * nx + i)];
            if (c >= 0) result[static_cast<std::size_t>(j * nx + i)] = static_cast<std::int32_t>(row * nx + c);
        }
    }
    return result;
}

/// One recursive region of the planner, with copies of its mass, signal and
/// occupied mask (region-local, row-major).
struct PlanItem {
    std::int64_t i0 = 0, j0 = 0, i1 = 0, j1 = 0;  // absolute grid bins, half-open
    std::vector<std::int64_t> mass;
    std::vector<std::int64_t> signal;
    std::vector<std::uint8_t> occupied;
    /// The eligible prior-cell boxes of the item's component (null without a
    /// prior); every sub-item keeps the pointer.
    const std::vector<ChunkCellBox>* cells = nullptr;
};

PlanItem extract_item(const ChunkGrid& g, std::int64_t i0, std::int64_t j0, std::int64_t i1,
                      std::int64_t j1) {
    PlanItem it;
    it.i0 = i0; it.j0 = j0; it.i1 = i1; it.j1 = j1;
    const std::int64_t w = i1 - i0, h = j1 - j0;
    it.mass.assign(static_cast<std::size_t>(w * h), 0);
    it.signal.assign(static_cast<std::size_t>(w * h), 0);
    it.occupied.assign(static_cast<std::size_t>(w * h), 0);
    for (std::int64_t j = 0; j < h; ++j) {
        for (std::int64_t i = 0; i < w; ++i) {
            const std::size_t dst = static_cast<std::size_t>(j * w + i);
            const std::size_t src = static_cast<std::size_t>((j0 + j) * g.nx + (i0 + i));
            const std::int64_t m = g.mass[src];
            it.mass[dst] = m;
            it.signal[dst] = g.signal.empty() ? 0 : g.signal[src];
            it.occupied[dst] = m > 0 ? 1 : 0;
        }
    }
    return it;
}

ChunkRegionView region_view(const PlanItem& it) {
    ChunkRegionView v;
    v.width = it.i1 - it.i0;
    v.height = it.j1 - it.j0;
    v.i0 = it.i0;
    v.j0 = it.j0;
    v.mass = it.mass.data();
    v.signal = it.signal.empty() ? nullptr : it.signal.data();
    v.occupied = it.occupied.data();
    v.cells = it.cells == nullptr ? nullptr : it.cells->data();
    v.n_cells = it.cells == nullptr ? 0 : it.cells->size();
    v.total_mass = std::accumulate(it.mass.begin(), it.mass.end(), std::int64_t{0});
    return v;
}

/// The occupied bounding box of a mask, or false when it is empty.
bool mask_bbox(const std::vector<std::uint8_t>& mask, std::int64_t w, std::int64_t h,
               std::int64_t& i0, std::int64_t& j0, std::int64_t& i1, std::int64_t& j1) {
    i0 = w; j0 = h; i1 = 0; j1 = 0;
    bool any = false;
    for (std::int64_t j = 0; j < h; ++j) {
        for (std::int64_t i = 0; i < w; ++i) {
            if (!mask[static_cast<std::size_t>(j * w + i)]) continue;
            any = true;
            i0 = std::min(i0, i);
            i1 = std::max(i1, i + 1);
            j0 = std::min(j0, j);
            j1 = std::max(j1, j + 1);
        }
    }
    return any;
}

} // namespace

// ============================================================================
// Chunk grid and map
// ============================================================================

std::int64_t ChunkGrid::index_of(double x, double y) const {
    std::int64_t i = base_bin_index(x, bin_um) - origin_x;
    std::int64_t j = base_bin_index(y, bin_um) - origin_y;
    if (i < 0 || i >= nx || j < 0 || j >= ny) return -1;
    return j * nx + i;
}

int ChunkMap::chunk_at(std::int64_t i, std::int64_t j) const {
    if (i < 0 || i >= nx || j < 0 || j >= ny) return 0;
    return labels[static_cast<std::size_t>(j * nx + i)];
}

int ChunkMap::chunk_of(double x, double y) const {
    if (labels.empty()) return 0;
    std::int64_t i = base_bin_index(x, base_bin) - origin_x;
    std::int64_t j = base_bin_index(y, base_bin) - origin_y;
    i = std::clamp<std::int64_t>(i, 0, nx - 1);
    j = std::clamp<std::int64_t>(j, 0, ny - 1);
    return labels[static_cast<std::size_t>(j * nx + i)];
}

namespace {

nlohmann::ordered_json chunk_map_json(const ChunkMap& m) {
    nlohmann::ordered_json rle = nlohmann::ordered_json::array();
    for (std::size_t k = 0; k < m.labels.size();) {
        std::size_t e = k;
        while (e < m.labels.size() && m.labels[e] == m.labels[k]) ++e;
        rle.push_back(m.labels[k]);
        rle.push_back(e - k);
        k = e;
    }
    return nlohmann::ordered_json{
        {"base_bin", m.base_bin},
        {"bin", m.bin_size()},
        {"origin", {m.origin_x, m.origin_y}},
        {"shape", {m.nx, m.ny}},
        {"n_chunks", m.n_chunks},
        {"labels_rle", rle},
    };
}

} // namespace

std::string ChunkMap::to_json() const { return chunk_map_json(*this).dump(); }

ChunkMap ChunkMap::from_json(const std::string& text) {
    nlohmann::json j = nlohmann::json::parse(text);
    if (j.contains("map")) j = j.at("map");
    ChunkMap m;
    m.base_bin = j.at("base_bin").get<double>();
    m.origin_x = j.at("origin").at(0).get<std::int64_t>();
    m.origin_y = j.at("origin").at(1).get<std::int64_t>();
    m.nx = j.at("shape").at(0).get<std::int64_t>();
    m.ny = j.at("shape").at(1).get<std::int64_t>();
    m.n_chunks = j.value("n_chunks", 0);
    if (!(m.base_bin > 0) || m.nx < 0 || m.ny < 0) {
        throw std::runtime_error("chunk map: invalid grid geometry");
    }
    const auto& rle = j.at("labels_rle");
    if (rle.size() % 2 != 0) throw std::runtime_error("chunk map: odd run-length list");
    const std::int64_t n = m.nx * m.ny;
    m.labels.reserve(static_cast<std::size_t>(n));
    for (std::size_t k = 0; k < rle.size(); k += 2) {
        const auto label = rle[k].get<std::int32_t>();
        const auto run = rle[k + 1].get<std::int64_t>();
        if (label < 0 || label > m.n_chunks || run <= 0 ||
            static_cast<std::int64_t>(m.labels.size()) + run > n) {
            throw std::runtime_error("chunk map: invalid run");
        }
        m.labels.insert(m.labels.end(), static_cast<std::size_t>(run), label);
    }
    if (static_cast<std::int64_t>(m.labels.size()) != n) {
        throw std::runtime_error("chunk map: the runs do not cover the grid");
    }
    return m;
}

bool ChunkMap::operator==(const ChunkMap& o) const {
    return base_bin == o.base_bin && origin_x == o.origin_x && origin_y == o.origin_y &&
           nx == o.nx && ny == o.ny && n_chunks == o.n_chunks && labels == o.labels;
}

// ============================================================================
// The cut step: shape plan, seam DP, exact balance
// ============================================================================

namespace {

/// (axis, leaves per strip) of the shape plan of REPORT.md §7.2.
struct StripPlan {
    char axis = 'x';
    std::vector<std::int64_t> leaves;
};

/// A region holding `leaves` chunks is cut ACROSS its longer side into
/// `round(sqrt(leaves * aspect))` strips (at least 2), each with its share of
/// the leaves as even as possible.
StripPlan make_strip_plan(std::int64_t leaves, std::int64_t width, std::int64_t height) {
    StripPlan plan;
    plan.axis = width >= height ? 'x' : 'y';
    const double long_side = static_cast<double>(std::max(width, height));
    const double short_side = static_cast<double>(std::max<std::int64_t>(
        std::min(width, height), 1));
    const double aspect = long_side / short_side;
    std::int64_t kx = static_cast<std::int64_t>(
        std::nearbyint(std::sqrt(static_cast<double>(leaves) * aspect)));
    kx = std::clamp<std::int64_t>(kx, 1, leaves);
    if (kx < 2) kx = 2;
    const std::int64_t base = leaves / kx;
    const std::int64_t rem = leaves % kx;
    plan.leaves.reserve(static_cast<std::size_t>(kx));
    for (std::int64_t s = 0; s < kx; ++s) plan.leaves.push_back(base + (s < rem ? 1 : 0));
    return plan;
}

/// 3x3 mean with edge replication of the region-local signal (§7.4): the same
/// separable convention as the prototype's uniform_filter (axis 0 first, each
/// tap added in order, then divided by 3).
std::vector<double> smooth3x3(const std::vector<double>& src, std::int64_t w,
                              std::int64_t h) {
    std::vector<double> tmp(src.size());
    std::vector<double> out(src.size());
    for (std::int64_t i = 0; i < w; ++i) {
        for (std::int64_t j = 0; j < h; ++j) {
            const double a = src[static_cast<std::size_t>((j > 0 ? j - 1 : 0) * w + i)];
            const double b = src[static_cast<std::size_t>(j * w + i)];
            const double c = src[static_cast<std::size_t>((j + 1 < h ? j + 1 : h - 1) * w + i)];
            tmp[static_cast<std::size_t>(j * w + i)] = (a + b + c) / 3.0;
        }
    }
    for (std::int64_t j = 0; j < h; ++j) {
        for (std::int64_t i = 0; i < w; ++i) {
            const double a = tmp[static_cast<std::size_t>(j * w + (i > 0 ? i - 1 : 0))];
            const double b = tmp[static_cast<std::size_t>(j * w + i)];
            const double c = tmp[static_cast<std::size_t>(j * w + (i + 1 < w ? i + 1 : w - 1))];
            out[static_cast<std::size_t>(j * w + i)] = (a + b + c) / 3.0;
        }
    }
    return out;
}

/// One region in the frame of a cut: rows are the perpendicular axis, columns
/// the cut axis. `mass` and the 3x3-smoothed `signal` are row-major (H, W);
/// `pre` holds the row prefix sums of the mass (H, W + 1) and `hp` the prefix
/// sums of the horizontal edge weights ((H - 1), W), i.e. the cost of stepping
/// between two columns (§7.4). `cell_v` and `cell_hp` are the same edge
/// counts for the eligible prior cells: the vertical edge of row j at boundary
/// c is spanned by `cell_v[j * W + c]` cells, and `cell_hp` prefixes the
/// horizontal edges a step crosses. `cell_weight` is the signal-equivalent
/// cost of one cell crossing.
struct CutFrame {
    std::int64_t H = 0;
    std::int64_t W = 0;
    std::vector<double> mass;
    std::vector<double> signal;
    std::vector<double> pre;
    std::vector<double> hp;
    std::vector<double> cell_v;
    std::vector<double> cell_hp;
    double cell_weight = 0.0;
    double total = 0;
    std::int64_t total_mass = 0;
};

CutFrame make_cut_frame(const ChunkRegionView& region, char axis,
                        double prior_cell_weight) {
    CutFrame f;
    const bool x_axis = axis == 'x';
    f.W = x_axis ? region.width : region.height;
    f.H = x_axis ? region.height : region.width;
    const std::size_t n = static_cast<std::size_t>(f.W * f.H);
    f.mass.assign(n, 0);
    f.signal.assign(n, 0);
    for (std::int64_t j = 0; j < f.H; ++j) {
        for (std::int64_t i = 0; i < f.W; ++i) {
            const std::size_t local = static_cast<std::size_t>(j * f.W + i);
            // The region is row-major (rows are y, columns x); in the cut frame
            // of axis 'y' the frame row is x and the frame column is y.
            const std::size_t global = x_axis
                ? static_cast<std::size_t>(j * region.width + i)
                : static_cast<std::size_t>(i * region.width + j);
            f.mass[local] = static_cast<double>(region.mass[global]);
            f.total_mass += region.mass[global];
            f.signal[local] = region.signal ? static_cast<double>(region.signal[global]) : 0.0;
        }
    }
    f.total = std::accumulate(f.mass.begin(), f.mass.end(), 0.0);
    f.signal = smooth3x3(f.signal, f.W, f.H);
    f.pre.assign(static_cast<std::size_t>(f.H * (f.W + 1)), 0.0);
    for (std::int64_t j = 0; j < f.H; ++j) {
        const std::size_t row = static_cast<std::size_t>(j * (f.W + 1));
        for (std::int64_t c = 0; c < f.W; ++c) {
            f.pre[row + static_cast<std::size_t>(c) + 1] =
                f.pre[row + static_cast<std::size_t>(c)] +
                f.mass[static_cast<std::size_t>(j * f.W + c)];
        }
    }
    if (f.H > 1) {
        f.hp.assign(static_cast<std::size_t>((f.H - 1) * f.W), 0.0);
        for (std::int64_t j = 0; j + 1 < f.H; ++j) {
            for (std::int64_t c = 1; c < f.W; ++c) {
                const std::size_t at = static_cast<std::size_t>(j * f.W + c);
                const double edge = std::min(
                    f.signal[at - 1], f.signal[at - 1 + static_cast<std::size_t>(f.W)]);
                f.hp[at] = f.hp[at - 1] + edge;
            }
        }
    }

    // The eligible prior cells' edge counts, from their absolute boxes with
    // two 2D difference arrays over the region (O(cells + bins)). A vertical
    // edge between bins c - 1 and c of row j is spanned when the box holds
    // both bins; a diagonal step is charged the horizontal edges it crosses.
    if (region.cells != nullptr && region.n_cells > 0 &&
        prior_cell_weight > 0 && f.W >= 2 && f.H >= 2) {
        double signal_sum = 0;
        std::int64_t occupied = 0;
        for (std::size_t b = 0; b < f.mass.size(); ++b) {
            if (!(f.mass[b] > 0)) continue;
            signal_sum += f.signal[b];
            ++occupied;
        }
        const double mean_signal = occupied > 0 ? signal_sum / static_cast<double>(occupied)
                                                : 0.0;
        f.cell_weight = prior_cell_weight * (mean_signal > 0 ? mean_signal : 1.0);
        const std::int64_t dw = f.W + 1, dh = f.H + 1;
        std::vector<double> dv(static_cast<std::size_t>(dw * dh), 0.0);
        std::vector<double> dhm(static_cast<std::size_t>(dw * dh), 0.0);
        const bool x_axis = axis == 'x';
        for (std::size_t ci = 0; ci < region.n_cells; ++ci) {
            const ChunkCellBox& box = region.cells[ci];
            // Absolute -> region-local columns and rows of the cut frame.
            const std::int64_t c0a = x_axis ? box.i0 : box.j0;
            const std::int64_t c1a = x_axis ? box.i1 : box.j1;
            const std::int64_t r0a = x_axis ? box.j0 : box.i0;
            const std::int64_t r1a = x_axis ? box.j1 : box.i1;
            const std::int64_t c0 = std::max<std::int64_t>(c0a, region.i0) - region.i0;
            const std::int64_t c1 = std::min<std::int64_t>(c1a, region.i0 + f.W) - region.i0;
            const std::int64_t r0 = std::max<std::int64_t>(r0a, region.j0) - region.j0;
            const std::int64_t r1 = std::min<std::int64_t>(r1a, region.j0 + f.H) - region.j0;
            if (c1 <= c0 || r1 <= r0) continue;
            // Vertical edges: c in [c0 + 1, c1 - 1], rows [r0, r1 - 1].
            const std::int64_t vc0 = c0 + 1, vc1 = c1;  // [vc0, vc1)
            const std::int64_t vr0 = r0, vr1 = r1;
            if (vc0 < vc1) {
                auto& d = dv;
                d[static_cast<std::size_t>(vr0 * dw + vc0)] += 1.0;
                d[static_cast<std::size_t>(vr0 * dw + vc1)] -= 1.0;
                d[static_cast<std::size_t>(vr1 * dw + vc0)] -= 1.0;
                d[static_cast<std::size_t>(vr1 * dw + vc1)] += 1.0;
            }
            // Horizontal edges: rows [r0 + 1, r1 - 1], columns [c0, c1 - 1].
            const std::int64_t hr0 = r0 + 1, hr1 = r1;  // [hr0, hr1)
            const std::int64_t hc0 = c0, hc1 = c1;
            if (hr0 < hr1) {
                auto& d = dhm;
                d[static_cast<std::size_t>(hr0 * dw + hc0)] += 1.0;
                d[static_cast<std::size_t>(hr0 * dw + hc1)] -= 1.0;
                d[static_cast<std::size_t>(hr1 * dw + hc0)] -= 1.0;
                d[static_cast<std::size_t>(hr1 * dw + hc1)] += 1.0;
            }
        }
        for (std::int64_t r = 1; r < dh; ++r) {
            for (std::int64_t c = 0; c < dw; ++c) {
                dv[static_cast<std::size_t>(r * dw + c)] +=
                    dv[static_cast<std::size_t>((r - 1) * dw + c)];
                dhm[static_cast<std::size_t>(r * dw + c)] +=
                    dhm[static_cast<std::size_t>((r - 1) * dw + c)];
            }
        }
        for (std::int64_t r = 0; r < dh; ++r) {
            for (std::int64_t c = 1; c < dw; ++c) {
                dv[static_cast<std::size_t>(r * dw + c)] +=
                    dv[static_cast<std::size_t>(r * dw + c - 1)];
                dhm[static_cast<std::size_t>(r * dw + c)] +=
                    dhm[static_cast<std::size_t>(r * dw + c - 1)];
            }
        }
        f.cell_v.assign(static_cast<std::size_t>(f.H * f.W), 0.0);
        for (std::int64_t r = 0; r < f.H; ++r) {
            for (std::int64_t c = 1; c < f.W; ++c) {
                f.cell_v[static_cast<std::size_t>(r * f.W + c)] =
                    dv[static_cast<std::size_t>(r * dw + c)];
            }
        }
        f.cell_hp.assign(static_cast<std::size_t>((f.H - 1) * f.W), 0.0);
        for (std::int64_t j = 0; j + 1 < f.H; ++j) {
            for (std::int64_t c = 1; c < f.W; ++c) {
                const std::size_t at = static_cast<std::size_t>(j * f.W + c);
                f.cell_hp[at] = f.cell_hp[at - 1] +
                    dhm[static_cast<std::size_t>((j + 1) * dw + c)];
            }
        }
    }
    return f;
}

/// The weight of the vertical bin edge crossed in row `j` at boundary column
/// `c` (the edge between bins c - 1 and c).
double vertical_edge(const CutFrame& f, std::int64_t j, std::int64_t c) {
    const std::size_t at = static_cast<std::size_t>(j * f.W + c);
    return std::min(f.signal[at - 1], f.signal[at]);
}

/// One candidate cut: its boundary (region-local columns, one per row), the
/// cut weight of the bin edges it crosses, the cumulative left mass and the
/// leaf counts of the two sides.
struct CutPath {
    std::vector<std::int64_t> c;
    double left = 0;
    double weight = 0;  ///< signal weight + cell_weight x cell edge crossings
    double cells = 0;   ///< prior-cell edge crossings (diagnostics)
    int edges = 0;
    int k_left = 0;
    int k_right = 0;
    double fill = 0;
    std::string mode = "seam";
    bool in_window = false;
};

CutPath evaluate_path(const CutFrame& f, const std::vector<std::int64_t>& c,
                      std::int64_t budget) {
    CutPath p;
    p.c = c;
    const std::int64_t H = f.H, W = f.W;
    double weight = 0;
    for (std::int64_t j = 0; j < H; ++j) weight += vertical_edge(f, j, c[static_cast<std::size_t>(j)]);
    for (std::int64_t j = 0; j + 1 < H; ++j) {
        const double a = f.hp[static_cast<std::size_t>(j * W + c[static_cast<std::size_t>(j)])];
        const double b = f.hp[static_cast<std::size_t>(j * W + c[static_cast<std::size_t>(j + 1)])];
        weight += std::abs(a - b);
    }
    double cells = 0;
    if (!f.cell_v.empty()) {
        for (std::int64_t j = 0; j < H; ++j) {
            cells += f.cell_v[static_cast<std::size_t>(j * W + c[static_cast<std::size_t>(j)])];
        }
        for (std::int64_t j = 0; j + 1 < H; ++j) {
            const double a =
                f.cell_hp[static_cast<std::size_t>(j * W + c[static_cast<std::size_t>(j)])];
            const double b =
                f.cell_hp[static_cast<std::size_t>(j * W + c[static_cast<std::size_t>(j + 1)])];
            cells += std::abs(a - b);
        }
        weight += f.cell_weight * cells;
    }
    p.cells = cells;
    p.weight = weight;
    double left = 0;
    for (std::int64_t j = 0; j < H; ++j) {
        left += f.pre[static_cast<std::size_t>(j * (W + 1) + c[static_cast<std::size_t>(j)])];
    }
    p.left = left;
    int edges = static_cast<int>(H);
    for (std::int64_t j = 0; j + 1 < H; ++j) {
        edges += static_cast<int>(std::abs(c[static_cast<std::size_t>(j + 1)] -
                                           c[static_cast<std::size_t>(j)]));
    }
    p.edges = edges;
    const double right = f.total - left;
    if (budget > 0) {
        p.k_left = std::max(1, static_cast<int>(std::ceil(left / static_cast<double>(budget))));
        p.k_right = std::max(1, static_cast<int>(std::ceil(right / static_cast<double>(budget))));
        const double denom_l = static_cast<double>(p.k_left) * static_cast<double>(budget);
        const double denom_r = static_cast<double>(p.k_right) * static_cast<double>(budget);
        p.fill = std::min(left / denom_l, right / denom_r);
    }
    return p;
}

/// The mass window of a cut with `cum` of the region's `k_total` leaves that
/// takes `k_i` leaves itself.
///
/// Exact balance (minimal chunk count) keeps the per-strip count exact:
///   * the strip just cut off holds (left - prev_mass) in ((k_i - 1) T, k_i T],
///   * the remainder holds (mass - left) in ((k - cum - 1) T, (k - cum) T].
/// The strip bound is what keeps the *middle* strips exact: constraining only
/// the cumulative mass lets a strip between two cuts take an extra leaf, which
/// is how the prototype reached 10 chunks instead of 8 on the ovarian.
///
/// The soft target caps a chunk at `budget` but lets the seams move mass: the
/// strip may take anything up to `k_i` caps and the remainder must still fit
/// in its `k_total - cum` caps (and every remaining chunk keeps a molecule):
///   * strip: prev_mass + 1 <= left <= prev_mass + k_i * budget,
///   * remainder: mass - (k_total - cum) * budget <= left <= mass - (k_total - cum - 1).
/// A chunk smaller than the fair share is allowed; the selection still prefers
/// cuts close to the fair share (see search_cut).
struct CountWindow {
    double lo = 0;
    double hi = 0;
};

CountWindow count_window(std::int64_t mass, std::int64_t k_total, std::int64_t cum,
                         std::int64_t k_i, double prev_mass, std::int64_t budget,
                         std::int64_t target, bool exact) {
    CountWindow w;
    if (exact) {
        const std::int64_t lo_a = k_i == 0 ? 1 : static_cast<std::int64_t>(prev_mass) +
                                                  (k_i - 1) * budget + 1;  // strip > (k_i - 1) T
        const std::int64_t lo_b = mass - (k_total - cum) * budget;       // right <= (k - cum) T
        const std::int64_t hi_a = static_cast<std::int64_t>(prev_mass) + k_i * budget;
        const std::int64_t hi_b = mass - (k_total - cum - 1) * budget;   // right > (k - cum - 1) T
        w.lo = static_cast<double>(std::max(lo_a, lo_b));
        w.hi = static_cast<double>(std::min(hi_a, hi_b));
        return w;
    }
    // The soft target: every chunk may take up to the cap, but it keeps at
    // least 0.4 of its target (the prototype's starvation guard, which is what
    // let M2 follow the sparse tissue) and the remainder keeps the same room
    // for its chunks.
    //
    // The caps are the hard constraint; the floors are a quality guard. A
    // region whose mass is already below the sum of its floors would have an
    // empty window, so the floors are only applied while they still leave a
    // cut: the cap window is always feasible when the parent's was.
    const double lo_cap = std::max(prev_mass + 1.0,
                                   static_cast<double>(mass) -
                                       static_cast<double>(k_total - cum) * budget);
    const double hi_cap = std::min(prev_mass + static_cast<double>(k_i) * budget,
                                   static_cast<double>(mass) -
                                       static_cast<double>(k_total - cum - 1));
    const double floor_leaf = 0.4 * static_cast<double>(target);
    const double lo_floor = prev_mass + std::max(1.0, static_cast<double>(k_i) * floor_leaf);
    const double hi_floor = static_cast<double>(mass) -
                            static_cast<double>(k_total - cum - 1) * floor_leaf;
    const double lo = std::max(lo_cap, lo_floor);
    const double hi = std::min(hi_cap, hi_floor);
    if (lo <= hi) {
        w.lo = lo;
        w.hi = hi;
    } else {
        w.lo = lo_cap;
        w.hi = hi_cap;
    }
    return w;
}

/// The straight bin boundary closest to `target` whose left mass is in
/// [lo_mass, hi_mass] and whose index is at least `min_b` (the prototype's
/// `_boundary_bounded`). Returns -1 when there is no boundary at all.
std::int64_t boundary_bounded(const std::vector<double>& axis_mass, double target,
                              int margin, std::int64_t min_b, double lo_mass,
                              double hi_mass, std::int64_t* left_out) {
    const std::int64_t n = static_cast<std::int64_t>(axis_mass.size());
    if (n < 2) return -1;
    const std::int64_t m = std::min<std::int64_t>(margin, std::max<std::int64_t>(0, (n - 2) / 2));
    std::int64_t first = std::max<std::int64_t>(1 + m, min_b);
    std::int64_t last = std::max<std::int64_t>(1, n - m);
    if (first > last) { first = 1; last = n - 1; }
    if (first > last) return -1;
    std::vector<double> cum(static_cast<std::size_t>(n), 0.0);
    for (std::int64_t c = 1; c < n; ++c) {
        cum[static_cast<std::size_t>(c)] = cum[static_cast<std::size_t>(c - 1)] +
                                           axis_mass[static_cast<std::size_t>(c - 1)];
    }
    std::int64_t best_ok = -1, best_any = -1;
    double best_ok_dev = std::numeric_limits<double>::infinity();
    double best_any_dev = std::numeric_limits<double>::infinity();
    for (std::int64_t c = first; c <= last; ++c) {
        const double left = cum[static_cast<std::size_t>(c)];
        const double dev = std::abs(left - target);
        if (dev < best_any_dev) { best_any_dev = dev; best_any = c; }
        if (left >= lo_mass && left <= hi_mass && dev < best_ok_dev) {
            best_ok_dev = dev;
            best_ok = c;
        }
    }
    const std::int64_t best = best_ok >= 0 ? best_ok : best_any;
    if (best < 0) return -1;
    if (left_out) *left_out = static_cast<std::int64_t>(cum[static_cast<std::size_t>(best)]);
    return best;
}

/// The last column whose left mass is at most `target`
/// (max c with sum_{i<c} axis_mass[i] <= target), clamped to [cmin, cmax].
/// The straight cut there, with one +1 jog of a suffix of its rows, adds the
/// bins between that column and the next, so the target is hit within one row
/// of bins. (The *upper* bracket - the first column above the target - cannot
/// be jogged down: the -1 jog would empty the strip on the previous cut.)
std::int64_t boundary_bracket(const std::vector<double>& axis_mass, double target,
                              std::int64_t cmin, std::int64_t cmax) {
    const std::int64_t n = static_cast<std::int64_t>(axis_mass.size());
    if (n < 2 || cmin > cmax) return -1;
    cmin = std::max<std::int64_t>(1, cmin);
    cmax = std::min<std::int64_t>(n - 1, cmax);
    if (cmin > cmax) return -1;
    double cum = 0;
    std::int64_t floor_column = cmin;
    for (std::int64_t c = 1; c < n; ++c) {
        cum += axis_mass[static_cast<std::size_t>(c - 1)];
        if (cum <= target) floor_column = c;
        else break;
    }
    return std::clamp<std::int64_t>(floor_column, cmin, cmax);
}

/// The occupied-bbox aspect of the bins (row j, column i) with
/// `lo[j] <= i < hi[j]` and mass > 0, or 1 when there are none.
double occupied_aspect(const CutFrame& f, const std::vector<std::int64_t>& lo,
                       const std::vector<std::int64_t>& hi) {
    std::int64_t i0 = f.W, i1 = 0, j0 = f.H, j1 = 0;
    for (std::int64_t j = 0; j < f.H; ++j) {
        for (std::int64_t i = std::max<std::int64_t>(lo[static_cast<std::size_t>(j)], 0);
             i < std::min<std::int64_t>(hi[static_cast<std::size_t>(j)], f.W); ++i) {
            if (!(f.mass[static_cast<std::size_t>(j * f.W + i)] > 0)) continue;
            i0 = std::min(i0, i);
            i1 = std::max(i1, i + 1);
            j0 = std::min(j0, j);
            j1 = std::max(j1, j + 1);
        }
    }
    if (i1 <= i0 || j1 <= j0) return 1.0;
    const double w = static_cast<double>(i1 - i0);
    const double h = static_cast<double>(j1 - j0);
    return std::max(w, h) / std::max(std::min(w, h), 1.0);
}

/// The axis mass of a frame (sum over rows of every column).
std::vector<double> column_mass(const CutFrame& f) {
    std::vector<double> m(static_cast<std::size_t>(f.W), 0.0);
    for (std::int64_t j = 0; j < f.H; ++j) {
        for (std::int64_t i = 0; i < f.W; ++i) {
            m[static_cast<std::size_t>(i)] += f.mass[static_cast<std::size_t>(j * f.W + i)];
        }
    }
    return m;
}

/// One jog of a boundary: `c[j] += dir` for a prefix or a suffix run of rows,
/// chosen to put the left mass as close to `target` as possible while staying
/// inside the exact-count window [lo, hi]. The jog is what makes the balance
/// exact with 16 µm bins: one row of bins is a fine enough adjustment.
/// A staircase that follows a corridor can sit a whole column off the
/// quantile: translate the whole boundary (it keeps the shape and the cost) to
/// the position closest to the target, then `jog_boundary` supplies the last
/// bin of accuracy.
void translate_boundary(const CutFrame& f, const std::vector<std::int64_t>& prev_left,
                        double target, const CountWindow& window, CutPath* path) {
    const std::int64_t H = f.H, W = f.W;
    std::vector<std::int64_t>& c = path->c;
    struct Shift {
        double left;
        int d;
    };
    std::vector<Shift> shifts;
    for (int d = -6; d <= 6; ++d) {
        bool ok = true;
        for (std::int64_t j = 0; j < H && ok; ++j) {
            const std::int64_t shifted = c[static_cast<std::size_t>(j)] + d;
            if (shifted < 1 || shifted > W - 1 ||
                shifted <= prev_left[static_cast<std::size_t>(j)]) {
                ok = false;
            }
        }
        if (!ok) continue;
        double left = 0;
        for (std::int64_t j = 0; j < H; ++j) {
            left += f.pre[static_cast<std::size_t>(
                j * (W + 1) + c[static_cast<std::size_t>(j)] + d)];
        }
        shifts.push_back({left, d});
    }
    const Shift* best = nullptr;
    for (const auto& sh : shifts) {
        const bool in = sh.left >= window.lo && sh.left <= window.hi;
        const bool best_in = best && best->left >= window.lo && best->left <= window.hi;
        const bool better = !best || (in && !best_in) ||
            (in == best_in && std::abs(sh.left - target) < std::abs(best->left - target));
        if (better) best = &sh;
    }
    if (best && best->d != 0) {
        for (std::int64_t j = 0; j < H; ++j) c[static_cast<std::size_t>(j)] += best->d;
        path->left = best->left;
        const CutPath after = evaluate_path(f, path->c, 0);
        path->weight = after.weight;
        path->edges = after.edges;
    }
}

void jog_boundary(const CutFrame& f, const std::vector<std::int64_t>& prev_left,
                  double target, const CountWindow& window, CutPath* path) {
    const std::int64_t H = f.H, W = f.W;
    std::vector<std::int64_t>& c = path->c;
    translate_boundary(f, prev_left, target, window, path);
    const double base = path->left;
    struct Candidate {
        double left;
        int dir;
        std::int64_t first;
        std::int64_t last;
    };
    std::vector<Candidate> candidates;
    candidates.push_back({base, 0, 0, 0});
    for (int dir : {1, -1}) {
        std::vector<double> delta(static_cast<std::size_t>(H), 0.0);
        std::vector<char> ok(static_cast<std::size_t>(H), 0);
        for (std::int64_t j = 0; j < H; ++j) {
            const std::size_t jj = static_cast<std::size_t>(j);
            if (dir > 0) {
                if (c[jj] + 1 <= W - 1) {
                    ok[jj] = 1;
                    delta[jj] = f.mass[static_cast<std::size_t>(j * W + c[jj])];
                }
            } else if (c[jj] - 1 > prev_left[jj]) {
                ok[jj] = 1;
                delta[jj] = -f.mass[static_cast<std::size_t>(j * W + c[jj] - 1)];
            }
        }
        double sum = 0;
        for (std::int64_t r = 0; r < H; ++r) {
            if (!ok[static_cast<std::size_t>(r)]) break;
            sum += delta[static_cast<std::size_t>(r)];
            candidates.push_back({base + sum, dir, 0, r + 1});
        }
        sum = 0;
        for (std::int64_t r = H; r >= 1; --r) {
            if (!ok[static_cast<std::size_t>(r - 1)]) break;
            sum += delta[static_cast<std::size_t>(r - 1)];
            candidates.push_back({base + sum, dir, r - 1, H});
        }
    }
    const Candidate* best = nullptr;
    std::tuple<int, double, std::int64_t, int, std::int64_t> best_key;
    for (const auto& cand : candidates) {
        const bool in_window = cand.left >= window.lo && cand.left <= window.hi;
        const auto key = std::make_tuple(in_window ? 0 : 1, std::abs(cand.left - target),
                                         cand.last - cand.first, cand.dir < 0 ? 1 : 0,
                                         cand.first);
        if (!best || key < best_key) {
            best = &cand;
            best_key = key;
        }
    }
    if (!best || best->dir == 0) return;
    for (std::int64_t j = best->first; j < best->last; ++j) {
        c[static_cast<std::size_t>(j)] += best->dir;
    }
    const CutPath after = evaluate_path(f, c, 0);
    path->left = after.left;
    path->weight = after.weight;
    path->edges = after.edges;
}

/// The minimum-weight monotone staircase of §7.4 (the prototype's `_dp_seam`).
/// `vcost[j][k]` is the vertical edge crossed in row j at band position k,
/// `hpref[j - 1][k]` the horizontal-edge prefix at the band column and
/// `penalty[j][k]` the per-row balance penalty. A step from band position k' to
/// k crosses every horizontal edge between the two columns, so diagonals are
/// charged what they cross; ties go to the shorter step (then to the negative
/// step), exactly as the prototype's eps tie-break.
void dp_seam(const std::vector<double>& vcost, const std::vector<double>& hpref,
             const std::vector<double>& hcell, double cell_weight,
             const std::vector<double>& penalty, std::int64_t H, std::int64_t B,
             double lam, int step, std::vector<int>* band_index) {
    const double eps = 1e-9;
    std::vector<double> dp(static_cast<std::size_t>(B));
    std::vector<double> best(static_cast<std::size_t>(B));
    std::vector<double> cand(static_cast<std::size_t>(B));
    std::vector<int> stepd(static_cast<std::size_t>(B), 0);
    std::vector<int> parent(static_cast<std::size_t>(H * B), 0);
    for (std::int64_t k = 0; k < B; ++k) {
        const std::size_t kk = static_cast<std::size_t>(k);
        dp[kk] = vcost[kk] + lam * penalty[kk];
    }
    for (std::int64_t j = 1; j < H; ++j) {
        const std::size_t row = static_cast<std::size_t>(j * B);
        const std::size_t prow = static_cast<std::size_t>((j - 1) * B);
        best = dp;
        std::fill(stepd.begin(), stepd.end(), 0);
        for (int d = 1; d <= step; ++d) {
            for (std::int64_t k = d; k < B; ++k) {
                const std::size_t kk = static_cast<std::size_t>(k);
                cand[kk] = dp[kk - static_cast<std::size_t>(d)] +
                           std::abs(hpref[prow + kk] - hpref[prow + kk - static_cast<std::size_t>(d)]) +
                           (hcell.empty() ? 0.0 : cell_weight * std::abs(
                               hcell[prow + kk] - hcell[prow + kk - static_cast<std::size_t>(d)])) +
                           eps * d;
            }
            for (std::int64_t k = d; k < B; ++k) {
                const std::size_t kk = static_cast<std::size_t>(k);
                if (cand[kk] < best[kk]) {
                    best[kk] = cand[kk];
                    stepd[kk] = -d;
                }
            }
            for (std::int64_t k = 0; k + d < B; ++k) {
                const std::size_t kk = static_cast<std::size_t>(k);
                cand[kk] = dp[kk + static_cast<std::size_t>(d)] +
                           std::abs(hpref[prow + kk] - hpref[prow + kk + static_cast<std::size_t>(d)]) +
                           (hcell.empty() ? 0.0 : cell_weight * std::abs(
                               hcell[prow + kk] - hcell[prow + kk + static_cast<std::size_t>(d)])) +
                           eps * d;
            }
            for (std::int64_t k = 0; k + d < B; ++k) {
                const std::size_t kk = static_cast<std::size_t>(k);
                if (cand[kk] < best[kk]) {
                    best[kk] = cand[kk];
                    stepd[kk] = d;
                }
            }
        }
        for (std::int64_t k = 0; k < B; ++k) {
            const std::size_t kk = static_cast<std::size_t>(k);
            dp[kk] = (best[kk] + vcost[row + kk]) + lam * penalty[row + kk];
            parent[row + kk] = stepd[kk];
        }
    }
    std::int64_t k = 0;
    for (std::int64_t i = 1; i < B; ++i) {
        if (dp[static_cast<std::size_t>(i)] < dp[static_cast<std::size_t>(k)]) k = i;
    }
    band_index->assign(static_cast<std::size_t>(H), 0);
    (*band_index)[static_cast<std::size_t>(H - 1)] = static_cast<int>(k);
    for (std::int64_t j = H - 1; j > 0; --j) {
        k += parent[static_cast<std::size_t>(j * B + k)];
        (*band_index)[static_cast<std::size_t>(j - 1)] = static_cast<int>(k);
    }
}

/// The per-cut search: seam, straight fallbacks, the aspect guard and the exact
/// balance. Mirrors `_cut_one`/`_monotone_cut` of the prototype.
CutPath search_cut(const CutFrame& f, const ChunkCutOptions& opts, std::int64_t k_total,
                   std::int64_t k_i, std::int64_t cum, double target,
                   const std::vector<std::int64_t>& prev_left, double prev_mass,
                   double next_target, std::vector<std::string>* notes) {
    const std::int64_t H = f.H, W = f.W;
    const double total = f.total;
    const std::int64_t budget = opts.molecule_budget;
    const bool exact = opts.exact_balance && budget > 0;
    // The soft target (exact balance off, a target below the cap) uses the same
    // window machinery, but the window is the hard cap of every chunk instead
    // of the exact-count window of C3b.
    const bool soft = !exact && budget > 0 && opts.target_molecules > 0 &&
                      opts.target_molecules < budget;
    const bool precise = exact || soft;
    CutPath none;
    if (W < 2 || H < 1) return none;
    const std::int64_t prev_min = *std::min_element(prev_left.begin(), prev_left.end());
    const std::int64_t prev_max = *std::max_element(prev_left.begin(), prev_left.end());
    const std::vector<double> axis_mass = column_mass(f);
    const std::int64_t c0 = boundary_at(axis_mass, target, opts.margin_bins);
    if (c0 < 0) return none;

    CountWindow window;
    if (precise) {
        window = count_window(f.total_mass, k_total, cum, k_i, prev_mass, budget,
                                opts.target_molecules, exact);
    }

    // The prototype's hard mass bounds (exact balance off) and its loose
    // `extra_chunk` variant; with exact balance the count window replaces both.
    double hard_lo = 0, hard_hi = total;
    if (!exact && budget > 0) {
        if (opts.seam_extra_chunk == 0) {
            hard_lo = prev_mass + std::max(
                (static_cast<double>(k_i) - 1) * static_cast<double>(budget) * 1.005, 1.0);
            hard_lo = std::max(hard_lo, total - static_cast<double>(k_total - cum) *
                                                     static_cast<double>(budget));
            hard_hi = total - std::max(
                (static_cast<double>(k_total - cum) - 1) * static_cast<double>(budget) * 1.005,
                0.0);
            hard_hi = std::min(hard_hi, prev_mass + static_cast<double>(k_i) *
                                                      static_cast<double>(budget));
            hard_hi = std::min(std::max(hard_hi, hard_lo + 1.0), total - 1.0);
        } else {
            hard_lo = prev_mass + std::max(
                0.4 * static_cast<double>(budget) * static_cast<double>(k_i), 1.0);
            hard_hi = total - 0.4 * static_cast<double>(budget) *
                                  static_cast<double>(k_total - cum);
            hard_hi = std::min(std::max(hard_hi, hard_lo + 1.0), total - 1.0);
        }
    }
    // The straight cut: the prototype's `_boundary_bounded` fallback (parity)
    // or the bracket column of the exact balance with one jog.
    auto straight_path = [&](const char* mode) -> CutPath {
        CutPath p;
        if (precise) {
            const std::int64_t m = std::min<std::int64_t>(
                opts.margin_bins, std::max<std::int64_t>(0, (W - 2) / 2));
            const std::int64_t cmin = std::max<std::int64_t>(1 + m, prev_max + 1);
            const std::int64_t cmax = std::max<std::int64_t>(cmin, W - 1 - m);
            const std::int64_t b = boundary_bracket(axis_mass, target, cmin, cmax);
            if (b < 0 || b > W - 1) return p;
            p.c.assign(static_cast<std::size_t>(H), b);
            p = evaluate_path(f, p.c, budget);
            p.mode = mode;
            return p;
        }
        std::int64_t left = 0;
        const std::int64_t b = boundary_bounded(axis_mass, target, opts.margin_bins,
                                                prev_min + 1, hard_lo, hard_hi, &left);
        if (b < 0 || b > W - 1) return p;
        p.c.assign(static_cast<std::size_t>(H), b);
        p = evaluate_path(f, p.c, budget);
        p.left = static_cast<double>(left);
        p.mode = mode;
        return p;
    };

    // A straight cut refined by one jog into the soft/cap window. The exact
    // path jogs at the end of search_cut; the soft path needs the jog here
    // because it does not jog the seam candidates.
    auto jogged_straight = [&](const char* mode) -> CutPath {
        CutPath p = straight_path(mode);
        if (p.c.empty() || !soft) return p;
        jog_boundary(f, prev_left, target, window, &p);
        const CutPath after = evaluate_path(f, p.c, budget);
        const std::string m = p.mode;
        p = after;
        p.mode = m;
        p.in_window = p.left >= window.lo && p.left <= window.hi;
        return p;
    };

    // ---- the seam band and the DP -----------------------------------------
    std::vector<std::int64_t> band_columns;
    std::vector<double> vcost, hpref, hcell, penalty;
    bool band_ok = false;
    {
        const std::int64_t band = std::max<std::int64_t>(
            1, static_cast<std::int64_t>(std::nearbyint(
                   opts.seam_band * static_cast<double>(W))));
        const std::int64_t m = std::min<std::int64_t>(
            opts.margin_bins, std::max<std::int64_t>(0, (W - 2) / 2));
        std::int64_t c_lo = std::max<std::int64_t>(1 + m, c0 - band);
        std::int64_t c_hi = std::min<std::int64_t>(W - 1 - m, c0 + band);
        c_lo = std::max(c_lo, prev_min + 1);
        c_hi = std::max(c_hi, *std::max_element(prev_left.begin(), prev_left.end()) + 1);
        c_hi = std::min<std::int64_t>(c_hi, W - 1);
        if (c_lo <= c_hi) {
            const std::int64_t B = c_hi - c_lo + 1;
            band_columns.resize(static_cast<std::size_t>(B));
            for (std::int64_t k = 0; k < B; ++k) band_columns[static_cast<std::size_t>(k)] = c_lo + k;
            vcost.assign(static_cast<std::size_t>(H * B), 0.0);
            penalty.assign(static_cast<std::size_t>(H * B), 0.0);
            bool any_row_without = false;
            for (std::int64_t j = 0; j < H; ++j) {
                const double row_mass = f.pre[static_cast<std::size_t>(j * (W + 1) + W)];
                const double tgt = target * row_mass / std::max(total, 1e-12);
                bool legal = false;
                for (std::int64_t k = 0; k < B; ++k) {
                    const std::size_t at = static_cast<std::size_t>(j * B + k);
                    const std::int64_t c = band_columns[static_cast<std::size_t>(k)];
                    if (c < prev_left[static_cast<std::size_t>(j)]) {
                        vcost[at] = std::numeric_limits<double>::infinity();
                        penalty[at] = 0.0;
                    } else {
                        legal = true;
                        vcost[at] = vertical_edge(f, j, c) +
                            (f.cell_v.empty() ? 0.0 :
                             f.cell_weight *
                                 f.cell_v[static_cast<std::size_t>(j * W + c)]);
                        penalty[at] = std::abs(
                            f.pre[static_cast<std::size_t>(j * (W + 1) + c)] - tgt);
                    }
                }
                if (!legal) any_row_without = true;
            }
            if (!any_row_without) {
                hpref.assign(static_cast<std::size_t>((H - 1) * B), 0.0);
                if (!f.cell_hp.empty()) hcell.assign(static_cast<std::size_t>((H - 1) * B), 0.0);
                for (std::int64_t j = 0; j + 1 < H; ++j) {
                    for (std::int64_t k = 0; k < B; ++k) {
                        const std::int64_t c = band_columns[static_cast<std::size_t>(k)];
                        hpref[static_cast<std::size_t>(j * B + k)] =
                            f.hp[static_cast<std::size_t>(j * W + c)];
                        if (!hcell.empty()) {
                            hcell[static_cast<std::size_t>(j * B + k)] =
                                f.cell_hp[static_cast<std::size_t>(j * W + c)];
                        }
                    }
                }
                band_ok = true;
            }
        }
    }

    CutPath straight;
    bool has_straight = false;
    {
        std::vector<std::int64_t> c(static_cast<std::size_t>(H), c0);
        bool ok = true;
        for (std::int64_t j = 0; j < H; ++j) {
            c[static_cast<std::size_t>(j)] =
                std::max(c[static_cast<std::size_t>(j)], prev_left[static_cast<std::size_t>(j)] + 1);
            if (c[static_cast<std::size_t>(j)] > W - 1) ok = false;
        }
        if (ok) {
            straight = evaluate_path(f, c, budget);
            straight.mode = "straight";
            has_straight = true;
        }
    }

    CutPath chosen;
    bool have = false;
    if (band_ok) {
        const std::int64_t B = static_cast<std::int64_t>(band_columns.size());
        double vmax = 1.0;
        for (double v : vcost) {
            if (std::isfinite(v)) vmax = std::max(vmax, v);
        }
        const double lam_scale = vmax / std::max(total, 1e-12);
        std::vector<std::pair<double, CutPath>> lam_cache;
        auto solve = [&](double lam) -> CutPath {
            for (const auto& entry : lam_cache) {
                if (entry.first == lam) return entry.second;
            }
            std::vector<int> band_index;
            dp_seam(vcost, hpref, hcell, f.cell_weight, penalty, H, B, lam,
                    opts.seam_step, &band_index);
            std::vector<std::int64_t> c(static_cast<std::size_t>(H));
            for (std::int64_t j = 0; j < H; ++j) {
                c[static_cast<std::size_t>(j)] =
                    band_columns[static_cast<std::size_t>(band_index[static_cast<std::size_t>(j)])];
            }
            CutPath p = evaluate_path(f, c, budget);
            p.mode = "seam";
            if (exact) {
                // Refine every candidate, not only the winner: the balance of a
                // staircase is what decides whether it fits the exact-count
                // window, so the selection has to see the jogged mass. The soft
                // target must NOT jog here: moving the mass within the cap is
                // exactly the freedom a seam needs to follow sparse tissue.
                jog_boundary(f, prev_left, target, window, &p);
                const CutPath after = evaluate_path(f, p.c, budget);
                const std::string mode = p.mode;
                p = after;
                p.mode = mode;
                p.in_window = p.left >= window.lo && p.left <= window.hi;
            }
            lam_cache.emplace_back(lam, p);
            return p;
        };
        if (!precise) {
            // The prototype's schedule (parity).
            solve(0.0);
            double lo = 0.0, hi = lam_scale;
            CutPath r = solve(hi);
            int expansions = 0;
            while (r.left < target && hi < 1e6 * lam_scale && expansions < 60) {
                lo = hi;
                hi *= 4.0;
                r = solve(hi);
                ++expansions;
            }
            for (int it = 0; it < 40; ++it) {
                const double mid = 0.5 * (lo + hi);
                r = solve(mid);
                if (r.left < target) lo = mid;
                else hi = mid;
                if (std::abs(hi - lo) <=
                    1e-3 * std::max(std::max(std::abs(lo), std::abs(hi)), 1e-300)) {
                    break;
                }
            }
        } else {
            // Exact/soft balance: L(lam) is a step function that can start on
            // either side of the target, and the prototype's one-sided
            // expansion then never reaches the crossing (its first cut of the
            // ovarian at T = 16 M sits 1 M above the quantile for that reason).
            // Sweep lam in both directions, then bisect the bracketing interval.
            solve(0.0);
            std::vector<std::pair<double, double>> samples;  // lam, left
            samples.emplace_back(0.0, solve(0.0).left);
            for (int k = -14; k <= 14; ++k) {
                const double lam = lam_scale * std::pow(4.0, k);
                samples.emplace_back(lam, solve(lam).left);
            }
            std::size_t bracket = samples.size();
            for (std::size_t i = 0; i + 1 < samples.size(); ++i) {
                const double a = samples[i].second - target;
                const double b = samples[i + 1].second - target;
                if ((a < 0 && b > 0) || (a > 0 && b < 0)) {
                    bracket = i;
                    break;
                }
            }
            if (bracket < samples.size()) {
                double lo = samples[bracket].first, hi = samples[bracket + 1].first;
                double flo = samples[bracket].second - target;
                for (int it = 0; it < 40; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    const CutPath p = solve(mid);
                    const double fm = p.left - target;
                    if (fm == 0) break;
                    if ((fm < 0) == (flo < 0)) {
                        lo = mid;
                        flo = fm;
                    } else {
                        hi = mid;
                    }
                    if (std::abs(hi - lo) <=
                        1e-6 * std::max(std::max(std::abs(lo), std::abs(hi)), 1e-300)) {
                        break;
                    }
                }
            }
        }
        std::vector<const CutPath*> candidates;
        if (has_straight) candidates.push_back(&straight);
        for (const auto& entry : lam_cache) candidates.push_back(&entry.second);
        std::vector<const CutPath*> adm;
        if (exact) {
            for (const CutPath* p : candidates) {
                if (!(p->left > 0 && p->left < total)) continue;
                if (p->left < window.lo || p->left > window.hi) continue;
                adm.push_back(p);
            }
            // A cut may sit within one "slack leaf" of its planned quantile
            // (the budget minus the average planned chunk is what is left per
            // chunk); the cheapest cut in that band wins, so the seams keep
            // their connectivity advantage. A bigger deviation would eat the
            // room the later strips need and squeeze the last ones. With the
            // soft target the band is the room between the target and the cap.
            const double slack_leaf = budget > 0
                ? std::max(1.0, static_cast<double>(budget) -
                                 f.total / static_cast<double>(k_total))
                : 1.0;
            const CutPath* best = nullptr;
            double best_dev = 0;
            bool best_in_band = false;
            for (const CutPath* p : adm) {
                const double dev = std::abs(p->left - target);
                const bool in_band = dev <= slack_leaf;
                bool better = !best;
                if (!better) {
                    if (in_band != best_in_band) better = in_band;
                    else if (in_band) {
                        better = p->weight < best->weight ||
                            (p->weight == best->weight && dev < best_dev) ||
                            (p->weight == best->weight && dev == best_dev &&
                             p->fill > best->fill) ||
                            (p->weight == best->weight && dev == best_dev &&
                             p->fill == best->fill && p->edges < best->edges);
                    } else {
                        better = dev < best_dev ||
                            (dev == best_dev && p->weight < best->weight) ||
                            (dev == best_dev && p->weight == best->weight &&
                             p->fill > best->fill) ||
                            (dev == best_dev && p->weight == best->weight &&
                             p->fill == best->fill && p->edges < best->edges);
                    }
                }
                if (better) {
                    best = p;
                    best_dev = dev;
                    best_in_band = in_band;
                }
            }
            if (best) {
                chosen = *best;
                have = true;
            }
        } else if (soft) {
            // The soft target: the cheapest seam inside the cap window wins.
            // The window already keeps every chunk above 0.4 of its target and
            // within the cap, so the seam may move mass to follow the sparse
            // tissue (the geometry study's M2 gain); the fair share is only a
            // tie-break, not a band that pins the seam to the quantile.
            for (const CutPath* p : candidates) {
                if (!(p->left > 0 && p->left < total)) continue;
                if (p->left < window.lo || p->left > window.hi) continue;
                adm.push_back(p);
            }
            const CutPath* best = nullptr;
            double best_dev = 0;
            for (const CutPath* p : adm) {
                const double dev = std::abs(p->left - target);
                const bool better = !best || p->weight < best->weight ||
                    (p->weight == best->weight && dev < best_dev) ||
                    (p->weight == best->weight && dev == best_dev &&
                     p->fill > best->fill) ||
                    (p->weight == best->weight && dev == best_dev &&
                     p->fill == best->fill && p->edges < best->edges);
                if (better) {
                    best = p;
                    best_dev = dev;
                }
            }
            if (best) {
                chosen = *best;
                have = true;
            }
        } else {
            for (const CutPath* p : candidates) {
                if (!(p->left > 0 && p->left < total)) continue;
                const double right = total - p->left;
                const bool ksum_ok = opts.seam_extra_chunk == 0
                    ? (p->k_left + p->k_right == k_total)
                    : (p->k_left + p->k_right <= k_total + opts.seam_extra_chunk);
                const bool fill_ok = p->fill >= (opts.seam_extra_chunk == 0 ? 0.5 : 0.75);
                if (fill_ok && ksum_ok && p->left >= hard_lo && right >= total - hard_hi) {
                    adm.push_back(p);
                }
            }
            if (adm.empty() && has_straight && straight.fill >= 0.375 &&
                straight.left >= hard_lo && total - straight.left >= total - hard_hi) {
                adm.push_back(&straight);
            }
            const CutPath* best = nullptr;
            int best_ksum = 0, best_dev = 0;
            for (const CutPath* p : adm) {
                const int ksum = p->k_left + p->k_right;
                const int dev = std::abs(p->k_left - static_cast<int>(cum));
                const bool better = !best || p->weight < best->weight ||
                    (p->weight == best->weight && ksum < best_ksum) ||
                    (p->weight == best->weight && ksum == best_ksum && dev < best_dev) ||
                    (p->weight == best->weight && ksum == best_ksum && dev == best_dev &&
                     p->fill > best->fill) ||
                    (p->weight == best->weight && ksum == best_ksum && dev == best_dev &&
                     p->fill == best->fill && p->edges < best->edges);
                if (better) {
                    best = p;
                    best_ksum = ksum;
                    best_dev = dev;
                }
            }
            if (best) {
                chosen = *best;
                have = true;
            }
        }
    }
    if (!have) {
        chosen = jogged_straight("straight_fallback");
        if (chosen.c.empty()) return none;
        have = true;
    }

    // Exact balance: the prototype clamps a cut to the previous one after the
    // shape guard; with exact balance the clamp precedes the guard and the jog,
    // so the balance is computed on the boundary that is really used.
    if (have && precise) {
        for (std::int64_t j = 0; j < H; ++j) {
            chosen.c[static_cast<std::size_t>(j)] =
                std::max(chosen.c[static_cast<std::size_t>(j)],
                         prev_left[static_cast<std::size_t>(j)] + 1);
            if (chosen.c[static_cast<std::size_t>(j)] > W - 1) return none;
        }
        const std::string mode = chosen.mode;
        chosen = evaluate_path(f, chosen.c, budget);
        chosen.mode = mode;
        if (soft && (chosen.left < window.lo || chosen.left > window.hi)) {
            const CutPath fallback = jogged_straight("straight_cap");
            if (!fallback.c.empty() && fallback.in_window) chosen = fallback;
        }
    }

    // A seam whose rightmost bin reaches the next cut's quantile column would
    // push that cut right (every row of the next straight cut must stay right
    // of this boundary), and with 16 µm bins that can overshoot a narrow
    // exact-count window. Such a seam is replaced by the straight cut, which
    // stays at the floor column and always leaves the next one free.
    if (have && precise && next_target > 0 && W > 0) {
        const std::int64_t m = std::min<std::int64_t>(
            opts.margin_bins, std::max<std::int64_t>(0, (W - 2) / 2));
        const std::int64_t next_floor = boundary_bracket(
            axis_mass, next_target, std::max<std::int64_t>(1 + m, prev_max + 1), W - 1);
        if (next_floor > 0) {
            const auto it = std::max_element(chosen.c.begin(), chosen.c.end());
            if (chosen.mode != "straight" && *it >= next_floor) {
                const CutPath fallback = jogged_straight("straight_blocked");
                if (!fallback.c.empty()) chosen = fallback;
            }
        }
    }

    // ---- the aspect guard of §7.2 ----------------------------------------
    if (have && opts.seam_max_aspect > 0) {
        bool guard = false;
        if (k_i == 1) guard = occupied_aspect(f, prev_left, chosen.c) > opts.seam_max_aspect;
        if (!guard && k_total - cum == 1) {
            const std::vector<std::int64_t> full(static_cast<std::size_t>(H), W);
            guard = occupied_aspect(f, chosen.c, full) > opts.seam_max_aspect;
        }
        if (guard) {
            const CutPath fallback = jogged_straight("straight_shape_guard");
            if (!fallback.c.empty() && (!soft || fallback.in_window)) {
                chosen = fallback;
                if (exact) {
                    for (std::int64_t j = 0; j < H; ++j) {
                        chosen.c[static_cast<std::size_t>(j)] =
                            std::max(chosen.c[static_cast<std::size_t>(j)],
                                     prev_left[static_cast<std::size_t>(j)] + 1);
                        if (chosen.c[static_cast<std::size_t>(j)] > W - 1) return none;
                    }
                    const std::string mode = chosen.mode;
                    chosen = evaluate_path(f, chosen.c, budget);
                    chosen.mode = mode;
                }
            }
        }
    }

    if (soft && have && notes &&
        (chosen.left < window.lo || chosen.left > window.hi)) {
        notes->push_back(
            "cut " + std::to_string(cum) + " of " + std::to_string(k_total) +
            ": the left mass " +
            std::to_string(static_cast<std::int64_t>(std::llround(chosen.left))) +
            " is outside the cap window [" +
            std::to_string(static_cast<std::int64_t>(window.lo)) + ", " +
            std::to_string(static_cast<std::int64_t>(window.hi)) + "]");
    }

    // ---- the exact balance: one jog of a suffix (or prefix) --------------
    if (exact) {
        CutPath before = chosen;
        jog_boundary(f, prev_left, target, window, &chosen);
        const CutPath after = evaluate_path(f, chosen.c, budget);
        chosen.left = after.left;
        chosen.weight = after.weight;
        chosen.edges = after.edges;
        chosen.fill = after.fill;
        chosen.k_left = after.k_left;
        chosen.k_right = after.k_right;
        chosen.in_window = chosen.left >= window.lo && chosen.left <= window.hi;
        const bool was_in = before.left >= window.lo && before.left <= window.hi;
        if (!chosen.in_window && notes) {
            notes->push_back(
                "cut " + std::to_string(cum) + " of " + std::to_string(k_total) +
                ": the left mass " +
                std::to_string(static_cast<std::int64_t>(std::llround(chosen.left))) +
                " is outside the exact-count window [" +
                std::to_string(static_cast<std::int64_t>(window.lo)) + ", " +
                std::to_string(static_cast<std::int64_t>(window.hi)) + "]");
        } else if (chosen.in_window && !was_in) {
            chosen.mode += "+jog";
        }
    }
    return chosen;
}

} // namespace

// ============================================================================
// The two planners
// ============================================================================

namespace {

/// The cuts of one region: the shape plan's strips, cut one after the other.
/// Both planners share the frame, the exact balance and the bookkeeping; only
/// the choice of the boundary differs.
std::vector<ChunkCut> plan_region_cuts(const ChunkRegionView& region, std::int64_t leaves,
                                       const ChunkCutOptions& opts, bool seam,
                                       std::vector<std::string>* notes) {
    std::vector<ChunkCut> out;
    if (leaves < 2 || region.width < 2 || region.height < 2) return out;
    const StripPlan plan = make_strip_plan(leaves, region.width, region.height);
    if (plan.leaves.size() < 2) return out;
    const CutFrame f = make_cut_frame(region, plan.axis, opts.prior_cell_weight);
    if (f.W < 2 || f.H < 2) return out;
    const bool exact = opts.exact_balance && opts.molecule_budget > 0;
    const bool soft = !exact && opts.molecule_budget > 0 &&
                      opts.target_molecules > 0 &&
                      opts.target_molecules < opts.molecule_budget;
    const bool precise = exact || soft;
    const std::vector<double> axis_mass = column_mass(f);
    std::vector<std::int64_t> prev_left(static_cast<std::size_t>(f.H), 0);
    double prev_mass = 0;
    std::int64_t cum = 0;
    for (std::size_t s = 0; s + 1 < plan.leaves.size(); ++s) {
        const std::int64_t k_i = plan.leaves[s];
        cum += k_i;
        // Every cut targets the cumulative quantile of the plan: a cut that
        // landed a little off is corrected by the next one instead of
        // accumulating a drift.
        const double target =
            f.total * static_cast<double>(cum) / static_cast<double>(leaves);
        const double next_target = (s + 2 < plan.leaves.size())
            ? f.total * static_cast<double>(cum + plan.leaves[s + 1]) /
                  static_cast<double>(leaves)
            : -1.0;
        CutPath path;
        if (seam) {
            path = search_cut(f, opts, leaves, k_i, cum, target, prev_left, prev_mass,
                              next_target, notes);
            if (path.c.empty()) {
                if (notes) {
                    notes->push_back("a region of " + std::to_string(leaves) +
                                     " leaves has no boundary for cut " +
                                     std::to_string(s + 1));
                }
                return {};
            }
        } else if (precise) {
            const CountWindow window = count_window(f.total_mass, leaves, cum, k_i,
                                                   prev_mass, opts.molecule_budget,
                                                   opts.target_molecules, exact);
            const std::int64_t m = std::min<std::int64_t>(
                opts.margin_bins, std::max<std::int64_t>(0, (f.W - 2) / 2));
            const std::int64_t cmin = 1 + m;
            const std::int64_t cmax = std::max<std::int64_t>(cmin, f.W - 1 - m);
            const std::int64_t b = boundary_bracket(axis_mass, target, cmin, cmax);
            if (b < 0) return {};
            path.c.assign(static_cast<std::size_t>(f.H), b);
            path = evaluate_path(f, path.c, opts.molecule_budget);
            path.mode = "straight";
            for (std::int64_t j = 0; j < f.H; ++j) {
                path.c[static_cast<std::size_t>(j)] =
                    std::max(path.c[static_cast<std::size_t>(j)],
                             prev_left[static_cast<std::size_t>(j)] + 1);
                if (path.c[static_cast<std::size_t>(j)] > f.W - 1) return {};
            }
            path = evaluate_path(f, path.c, opts.molecule_budget);
            jog_boundary(f, prev_left, target, window, &path);
            path.mode = "straight";  // evaluate_path defaults to the seam mode
            path = evaluate_path(f, path.c, opts.molecule_budget);
            path.in_window = path.left >= window.lo && path.left <= window.hi;
            if (!path.in_window && notes) {
                notes->push_back(
                    "cut " + std::to_string(cum) + " of " + std::to_string(leaves) +
                    ": the left mass " +
                    std::to_string(static_cast<std::int64_t>(std::llround(path.left))) +
                    " is outside the " + (exact ? "exact-count" : "cap") +
                    " window [" + std::to_string(static_cast<std::int64_t>(window.lo)) +
                    ", " + std::to_string(static_cast<std::int64_t>(window.hi)) + "]");
            }
        } else {
            const std::int64_t b = boundary_at(axis_mass, target, opts.margin_bins);
            if (b < 0) return {};
            path.c.assign(static_cast<std::size_t>(f.H), b);
            path = evaluate_path(f, path.c, opts.molecule_budget);
            path.mode = "straight";
        }
        // The prototype clamps every cut to the previous one after the planner
        // has chosen it (a row whose boundary would touch the previous cut is
        // pushed one bin right). With exact balance this already happened
        // inside the search, so the clamp is a no-op there.
        for (std::int64_t j = 0; j < f.H; ++j) {
            path.c[static_cast<std::size_t>(j)] =
                std::max(path.c[static_cast<std::size_t>(j)],
                         prev_left[static_cast<std::size_t>(j)] + 1);
            if (path.c[static_cast<std::size_t>(j)] > f.W - 1) return {};
        }
        prev_left = path.c;
        prev_mass = path.left;
        ChunkCut cut;
        cut.axis = plan.axis;
        cut.boundary = path.c;
        out.push_back(std::move(cut));
    }
    return out;
}

} // namespace

std::vector<ChunkCut> ShapeChunkCutter::plan_region(const ChunkRegionView& region,
                                                    std::int64_t leaves) const {
    return plan_region_cuts(region, leaves, opts_, /*seam=*/false, &notes_);
}

std::vector<std::string> ShapeChunkCutter::take_notes() const {
    std::vector<std::string> out;
    out.swap(notes_);
    return out;
}

std::vector<ChunkCut> SeamChunkCutter::plan_region(const ChunkRegionView& region,
                                                   std::int64_t leaves) const {
    return plan_region_cuts(region, leaves, opts_, /*seam=*/true, &notes_);
}

std::vector<std::string> SeamChunkCutter::take_notes() const {
    std::vector<std::string> out;
    out.swap(notes_);
    return out;
}

// ============================================================================
// The plan
// ============================================================================

std::int64_t ChunkPlan::total_molecules() const {
    return std::accumulate(grid.mass.begin(), grid.mass.end(), std::int64_t{0});
}

std::int64_t ChunkPlan::chunked_molecules() const {
    std::int64_t n = 0;
    for (const auto& c : chunks) n += c.core_molecules;
    return n;
}

std::int64_t ChunkPlan::largest_chunk_molecules() const {
    std::int64_t n = 0;
    for (const auto& c : chunks) n = std::max(n, c.core_molecules + c.halo_molecules);
    return n;
}

std::size_t ChunkPlan::n_chunks_of_component(int component) const {
    return static_cast<std::size_t>(std::count_if(
        chunks.begin(), chunks.end(),
        [component](const ChunkInfo& c) { return c.component == component; }));
}

bool chunking_needed(const ChunkGrid& grid, std::int64_t molecule_budget) {
    if (!(molecule_budget > 0)) return false;
    std::vector<std::int64_t> totals;
    for (std::size_t b = 0; b < grid.mass.size(); ++b) {
        const std::int32_t c = grid.component[b];
        if (c <= 0 || grid.mass[b] <= 0) continue;
        if (static_cast<std::size_t>(c) >= totals.size()) {
            totals.resize(static_cast<std::size_t>(c) + 1, 0);
        }
        totals[static_cast<std::size_t>(c)] += grid.mass[b];
    }
    for (std::int64_t t : totals) {
        if (t > molecule_budget) return true;
    }
    return false;
}

namespace {

/// The leaf count of every strip of a region, when the cutter's own shape plan
/// cannot be recovered (a custom `ChunkCutPlanner`): at least one leaf per
/// strip, the rest proportional to the strip mass.
std::vector<std::int64_t> distribute_leaves(const std::vector<std::int64_t>& masses,
                                            std::int64_t leaves) {
    const std::int64_t n = static_cast<std::int64_t>(masses.size());
    std::vector<std::int64_t> out(static_cast<std::size_t>(std::max<std::int64_t>(n, 0)), 1);
    if (n <= 0) return out;
    if (leaves <= n) return out;
    const double total = static_cast<double>(
        std::accumulate(masses.begin(), masses.end(), std::int64_t{0}));
    if (!(total > 0)) return out;
    const std::int64_t extra = leaves - n;
    std::vector<std::pair<double, std::int64_t>> fractions;
    std::int64_t used = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const double share = static_cast<double>(extra) *
                             static_cast<double>(masses[static_cast<std::size_t>(i)]) / total;
        const std::int64_t whole = static_cast<std::int64_t>(std::floor(share));
        out[static_cast<std::size_t>(i)] += whole;
        used += whole;
        fractions.emplace_back(share - static_cast<double>(whole), i);
    }
    std::sort(fractions.begin(), fractions.end(),
              [](const std::pair<double, std::int64_t>& a,
                 const std::pair<double, std::int64_t>& b) {
                  if (a.first != b.first) return a.first > b.first;
                  return a.second < b.second;
              });
    for (std::int64_t i = 0; i < extra - used; ++i) {
        out[static_cast<std::size_t>(fractions[static_cast<std::size_t>(i)].second)]++;
    }
    return out;
}

/// Emit the leaves of one region: recursively cut it until every leaf is one
/// chunk, and write the leaf label to every occupied bin of the leaf.
///
/// `leaves` is the number of chunks the parent planned for this region. With
/// `force_leaves` the strips keep the shape plan's own leaf counts (the soft
/// target: a chunk may take more than its fair share, up to the cap); without
/// it the leaf count of every strip is recomputed from its mass and
/// `leaf_size`, which is the C3b/prototype recursion the earlier fixtures pin.
void emit_leaves(const ChunkGrid& grid, PlanItem root, std::int64_t leaves,
                 const ChunkCutPlanner& cutter, std::int64_t leaf_size,
                 std::int64_t core_cap, bool force_leaves, std::int32_t* next_label,
                 std::vector<std::int32_t>* labels,
                 std::vector<std::string>* notes) {
    struct Frame {
        PlanItem item;
        std::int64_t leaves;
    };
    std::vector<Frame> stack;
    stack.push_back(Frame{std::move(root), std::max<std::int64_t>(1, leaves)});
    while (!stack.empty()) {
        PlanItem it = std::move(stack.back().item);
        std::int64_t here = std::max<std::int64_t>(1, stack.back().leaves);
        stack.pop_back();
        const std::int64_t w = it.i1 - it.i0, h = it.j1 - it.j0;
        if (force_leaves && core_cap > 0) {
            // The parent's cut may have left this region with more mass than
            // its planned chunks can hold (only when a cut had no feasible
            // window): give it the chunks the cap requires.
            const std::int64_t total = std::accumulate(it.mass.begin(), it.mass.end(),
                                                       std::int64_t{0});
            const std::int64_t needed = std::max<std::int64_t>(
                1, (total + core_cap - 1) / core_cap);
            here = std::max(here, needed);
        }
        bool unsplit = here <= 1 || w < 2 || h < 2;
        std::vector<PlanItem> strips;
        std::vector<std::int64_t> strip_leaves;
        if (!unsplit) {
            const ChunkRegionView view = region_view(it);
            const std::vector<ChunkCut> cuts = cutter.plan_region(view, here);
            if (cuts.empty()) {
                unsplit = true;
            } else {
                const char axis = cuts.front().axis;
                if (axis != 'x' && axis != 'y') throw std::runtime_error(
                    "chunk plan: the cutter returned an unknown axis");
                std::vector<std::vector<std::uint8_t>> cumulative;
                for (const auto& cut : cuts) {
                    if (cut.axis != axis) throw std::runtime_error(
                        "chunk plan: the cutter mixed cut axes in one region");
                    const std::int64_t expect = axis == 'x' ? h : w;
                    if (static_cast<std::int64_t>(cut.boundary.size()) != expect) {
                        throw std::runtime_error(
                            "chunk plan: a cut boundary has the wrong length");
                    }
                    std::vector<std::uint8_t> left(it.occupied.size(), 0);
                    for (std::int64_t j = 0; j < h; ++j) {
                        for (std::int64_t i = 0; i < w; ++i) {
                            const std::size_t b = static_cast<std::size_t>(j * w + i);
                            if (!it.occupied[b]) continue;
                            const std::int64_t along = axis == 'x' ? i : j;
                            const std::int64_t across = axis == 'x' ? j : i;
                            const std::int64_t bnd =
                                cut.boundary[static_cast<std::size_t>(across)];
                            if (along < bnd) left[b] = 1;
                        }
                    }
                    cumulative.push_back(std::move(left));
                }
                std::vector<std::vector<std::uint8_t>> masks;
                std::vector<std::uint8_t> previous(it.occupied.size(), 0);
                for (const auto& left : cumulative) {
                    std::vector<std::uint8_t> strip(it.occupied.size(), 0);
                    for (std::size_t b = 0; b < strip.size(); ++b) {
                        strip[b] = static_cast<std::uint8_t>(left[b] && !previous[b]);
                    }
                    masks.push_back(std::move(strip));
                    previous = left;
                }
                std::vector<std::uint8_t> last(it.occupied.size(), 0);
                for (std::size_t b = 0; b < last.size(); ++b) {
                    last[b] = static_cast<std::uint8_t>(it.occupied[b] && !previous[b]);
                }
                masks.push_back(std::move(last));
                bool empty = false;
                for (const auto& m : masks) {
                    if (std::none_of(m.begin(), m.end(), [](std::uint8_t v) { return v != 0; })) {
                        empty = true;
                        break;
                    }
                }
                if (empty) {
                    unsplit = true;
                } else {
                    for (const auto& mask : masks) {
                        std::int64_t mi0, mj0, mi1, mj1;
                        if (!mask_bbox(mask, w, h, mi0, mj0, mi1, mj1)) continue;
                        PlanItem sub = extract_item(grid, it.i0 + mi0, it.j0 + mj0,
                                                    it.i0 + mi1, it.j0 + mj1);
                        sub.cells = it.cells;
                        const std::int64_t sw = mi1 - mi0, sh = mj1 - mj0;
                        for (std::int64_t j = 0; j < sh; ++j) {
                            for (std::int64_t i = 0; i < sw; ++i) {
                                const std::size_t dst = static_cast<std::size_t>(j * sw + i);
                                const std::size_t src = static_cast<std::size_t>(
                                    (mj0 + j) * w + (mi0 + i));
                                if (!mask[src]) {
                                    sub.occupied[dst] = 0;
                                    sub.mass[dst] = 0;
                                    sub.signal[dst] = 0;
                                }
                            }
                        }
                        strips.push_back(std::move(sub));
                    }
                }
            }
        }
        if (unsplit) {
            const std::int32_t label = ++(*next_label);
            for (std::int64_t j = 0; j < h; ++j) {
                for (std::int64_t i = 0; i < w; ++i) {
                    const std::size_t local = static_cast<std::size_t>(j * w + i);
                    if (!it.occupied[local]) continue;
                    const std::size_t global = static_cast<std::size_t>(
                        (it.j0 + j) * grid.nx + (it.i0 + i));
                    (*labels)[global] = label;
                }
            }
            if (here > 1 && notes) {
                notes->push_back("a region of " + std::to_string(here) +
                                 " leaves stayed one chunk (no admissible cut)");
            }
        } else {
            if (force_leaves) {
                const StripPlan sp = make_strip_plan(here, w, h);
                if (sp.leaves.size() == strips.size()) strip_leaves = sp.leaves;
            }
            if (strip_leaves.empty()) {
                std::vector<std::int64_t> masses;
                masses.reserve(strips.size());
                for (const auto& strip : strips) {
                    masses.push_back(std::accumulate(strip.mass.begin(), strip.mass.end(),
                                                     std::int64_t{0}));
                }
                if (force_leaves) {
                    strip_leaves = distribute_leaves(masses, here);
                } else {
                    strip_leaves.resize(strips.size());
                    for (std::size_t s = 0; s < strips.size(); ++s) {
                        strip_leaves[s] = std::max<std::int64_t>(
                            1, static_cast<std::int64_t>(std::ceil(
                                   static_cast<double>(masses[s]) /
                                   static_cast<double>(leaf_size))));
                    }
                }
            }
            for (std::size_t k = strips.size(); k-- > 0;) {
                stack.push_back(Frame{std::move(strips[k]), strip_leaves[k]});
            }
        }
    }
}

/// The bins a snapped cell's box overlaps, clamped to the plan grid.
struct ChunkBoxBins {
    std::int64_t i0 = 0, i1 = 0, j0 = 0, j1 = 0;
};

ChunkBoxBins box_bins(const ChunkHaloBox& box, const ChunkGrid& grid) {
    if (grid.nx <= 0 || grid.ny <= 0) return ChunkBoxBins{0, -1, 0, -1};
    ChunkBoxBins out;
    out.i0 = std::clamp<std::int64_t>(
        base_bin_index(box.x_min, grid.bin_um) - grid.origin_x, 0, grid.nx - 1);
    out.i1 = std::clamp<std::int64_t>(
        base_bin_index(box.x_max, grid.bin_um) - grid.origin_x, 0, grid.nx - 1);
    out.j0 = std::clamp<std::int64_t>(
        base_bin_index(box.y_min, grid.bin_um) - grid.origin_y, 0, grid.ny - 1);
    out.j1 = std::clamp<std::int64_t>(
        base_bin_index(box.y_max, grid.bin_um) - grid.origin_y, 0, grid.ny - 1);
    return out;
}

/// Squared distance from the rectangle [x0, x1] x [y0, y1] to the box.
double box_distance_sq(const ChunkHaloBox& box, double x0, double y0, double x1, double y1) {
    const double dx = x1 < box.x_min ? box.x_min - x1 : (x0 > box.x_max ? x0 - box.x_max : 0.0);
    const double dy = y1 < box.y_min ? box.y_min - y1 : (y0 > box.y_max ? y0 - box.y_max : 0.0);
    return dx * dx + dy * dy;
}

/// Build the halo of every chunk and its CSR from the core sources of the
/// chunk: the bins of its territory and, with a prior segmentation, the boxes
/// of the cells snapped into it. A territory bin is a rectangle, so every
/// molecule within halo_um of a core molecule in it is found by the exact
/// rectangle distance. A snapped cell's source is its own extent, not its
/// whole bins: a bin of the cell outside the chunk's territory can reach up to
/// one bin farther than the cell, so the box is what keeps the halo tight.
/// The halo stays inside the piece.
void build_halo(ChunkPlan& plan, const ChunkGrid& grid,
                const std::vector<std::vector<std::int32_t>>& sources,
                const std::vector<std::vector<ChunkHaloBox>>* cell_boxes = nullptr) {
    const std::size_t n_chunks = plan.chunks.size();
    for (auto& c : plan.chunks) {
        c.halo_bins = 0;
        c.halo_molecules = 0;
    }
    plan.halo_offsets.clear();
    plan.halo_chunks.clear();
    std::vector<std::vector<std::int32_t>> halos(n_chunks + 1);
    const std::int64_t nbins = grid.n_bins();
    if (plan.halo_bins > 0 && plan.halo_um > 0) {
        const int r = plan.halo_bins;
        const double h2 = plan.halo_um * plan.halo_um;
        const double bin2 = grid.bin_um * grid.bin_um;
        for (std::size_t k = 1; k <= n_chunks; ++k) {
            const ChunkInfo& info = plan.chunks[k - 1];
            // The territory: its own bins are sources and are not targets.
            if (!sources[k].empty()) {
                std::int64_t bi0 = grid.nx, bj0 = grid.ny, bi1 = 0, bj1 = 0;
                for (std::int32_t b : sources[k]) {
                    const std::int64_t i = b % grid.nx, j = b / grid.nx;
                    bi0 = std::min(bi0, i); bi1 = std::max(bi1, i + 1);
                    bj0 = std::min(bj0, j); bj1 = std::max(bj1, j + 1);
                }
                const std::int64_t ei0 = std::max<std::int64_t>(0, bi0 - r);
                const std::int64_t ei1 = std::min<std::int64_t>(grid.nx, bi1 + r);
                const std::int64_t ej0 = std::max<std::int64_t>(0, bj0 - r);
                const std::int64_t ej1 = std::min<std::int64_t>(grid.ny, bj1 + r);
                const std::int64_t bw = ei1 - ei0, bh = ej1 - ej0;
                if (bw > 0 && bh > 0) {
                    std::vector<std::uint8_t> core(static_cast<std::size_t>(bw * bh), 0);
                    for (std::int32_t b : sources[k]) {
                        const std::int64_t i = b % grid.nx - ei0, j = b / grid.nx - ej0;
                        core[static_cast<std::size_t>(j * bw + i)] = 1;
                    }
                    std::vector<double> fx(static_cast<std::size_t>(bw * bh),
                                           std::numeric_limits<double>::infinity());
                    for (std::int64_t j = 0; j < bh; ++j) {
                        for (std::int64_t i = 0; i < bw; ++i) {
                            const std::size_t at = static_cast<std::size_t>(j * bw + i);
                            if (core[at]) fx[at] = 0.0;
                        }
                    }
                    for (std::int64_t j = 0; j < bh; ++j) {
                        double last = -std::numeric_limits<double>::infinity();
                        for (std::int64_t i = 0; i < bw; ++i) {
                            const std::size_t at = static_cast<std::size_t>(j * bw + i);
                            if (core[at]) { last = static_cast<double>(i); continue; }
                            if (last > -std::numeric_limits<double>::infinity()) {
                                const double g = std::max(0.0, static_cast<double>(i) - last - 1.0);
                                fx[at] = g * g;
                            }
                        }
                        double next = std::numeric_limits<double>::infinity();
                        for (std::int64_t i = bw - 1; i >= 0; --i) {
                            const std::size_t at = static_cast<std::size_t>(j * bw + i);
                            if (core[at]) { next = static_cast<double>(i); continue; }
                            if (next < std::numeric_limits<double>::infinity()) {
                                const double g = std::max(0.0, next - static_cast<double>(i) - 1.0);
                                fx[at] = std::min(fx[at], g * g);
                            }
                        }
                    }
                    for (std::int64_t j = 0; j < bh; ++j) {
                        const std::int64_t jlo = std::max<std::int64_t>(0, j - r - 1);
                        const std::int64_t jhi = std::min<std::int64_t>(bh - 1, j + r + 1);
                        for (std::int64_t i = 0; i < bw; ++i) {
                            const std::size_t at = static_cast<std::size_t>(j * bw + i);
                            if (core[at]) continue;  // the chunk's own territory
                            double best = std::numeric_limits<double>::infinity();
                            for (std::int64_t jj = jlo; jj <= jhi; ++jj) {
                                const double g = std::max(
                                    0.0, std::abs(static_cast<double>(j - jj)) - 1.0);
                                const double cand =
                                    g * g + fx[static_cast<std::size_t>(jj * bw + i)];
                                best = std::min(best, cand);
                            }
                            if (best * bin2 > h2 + 1e-9) continue;
                            const std::int64_t gi = ei0 + i, gj = ej0 + j;
                            const std::size_t gb =
                                static_cast<std::size_t>(gj * grid.nx + gi);
                            if (grid.component[gb] != info.component) continue;
                            halos[k].push_back(static_cast<std::int32_t>(gb));
                        }
                    }
                }
            }
            // The cells snapped into the chunk: their own boxes, not their
            // whole bins. A target bin of the chunk's own territory is core
            // (or becomes halo through the snapped-away rows, accounted for by
            // apply_prior_cells), so it is not counted here.
            if (cell_boxes != nullptr && k < cell_boxes->size()) {
                for (const ChunkHaloBox& box : (*cell_boxes)[k]) {
                    const ChunkBoxBins b = box_bins(box, grid);
                    const std::int64_t ei0 = std::max<std::int64_t>(0, b.i0 - r);
                    const std::int64_t ei1 = std::min<std::int64_t>(grid.nx - 1, b.i1 + r);
                    const std::int64_t ej0 = std::max<std::int64_t>(0, b.j0 - r);
                    const std::int64_t ej1 = std::min<std::int64_t>(grid.ny - 1, b.j1 + r);
                    for (std::int64_t j = ej0; j <= ej1; ++j) {
                        const double y0 = static_cast<double>(grid.origin_y + j) * grid.bin_um;
                        const double y1 = y0 + grid.bin_um;
                        for (std::int64_t i = ei0; i <= ei1; ++i) {
                            const std::size_t gb =
                                static_cast<std::size_t>(j * grid.nx + i);
                            if (grid.component[gb] != info.component) continue;
                            if (plan.map.labels[gb] == static_cast<std::int32_t>(k)) continue;
                            const double x0 =
                                static_cast<double>(grid.origin_x + i) * grid.bin_um;
                            const double x1 = x0 + grid.bin_um;
                            if (box_distance_sq(box, x0, y0, x1, y1) > h2 + 1e-9) continue;
                            halos[k].push_back(static_cast<std::int32_t>(gb));
                        }
                    }
                }
            }
        }
    }
    // The union of the territory and cell-box targets: a bin is one halo row
    // of the chunk whatever number of sources reached it.
    for (std::size_t k = 1; k <= n_chunks; ++k) {
        auto& halo = halos[k];
        std::sort(halo.begin(), halo.end());
        halo.erase(std::unique(halo.begin(), halo.end()), halo.end());
        std::int64_t mass = 0;
        for (std::int32_t b : halo) {
            if (b < 0 || b >= nbins) continue;
            mass += grid.mass[static_cast<std::size_t>(b)];
        }
        plan.chunks[k - 1].halo_bins = static_cast<std::int64_t>(halo.size());
        plan.chunks[k - 1].halo_molecules = mass;
    }
    plan.halo_offsets.assign(static_cast<std::size_t>(nbins) + 1, 0);
    for (std::size_t k = 1; k <= n_chunks; ++k) {
        for (std::int32_t b : halos[k]) {
            plan.halo_offsets[static_cast<std::size_t>(b) + 1]++;
        }
    }
    for (std::int64_t b = 0; b < nbins; ++b) {
        plan.halo_offsets[static_cast<std::size_t>(b) + 1] +=
            plan.halo_offsets[static_cast<std::size_t>(b)];
    }
    plan.halo_chunks.resize(static_cast<std::size_t>(plan.halo_offsets.back()));
    std::vector<std::int32_t> cursor(plan.halo_offsets.begin(), plan.halo_offsets.end() - 1);
    for (std::size_t k = 1; k <= n_chunks; ++k) {
        for (std::int32_t b : halos[k]) {
            plan.halo_chunks[static_cast<std::size_t>(cursor[static_cast<std::size_t>(b)]++)] =
                static_cast<std::int32_t>(k);
        }
    }
}

/// Everything after the leaves: the territory, the per-chunk statistics, the
/// exact halo and the halo CSR. Idempotent: the post-split calls it again on
/// the same map (empty bins are cleared and refilled, labels renumbered to
/// 1..n in their previous order).
void finalize_plan(ChunkPlan& plan, const ChunkGrid& grid, const ChunkParams& params,
                   const std::vector<std::int64_t>& component_mass) {
    std::vector<std::int32_t>& labels = plan.map.labels;
    for (std::size_t b = 0; b < grid.mass.size(); ++b) {
        if (grid.mass[b] <= 0) labels[b] = 0;
    }

    // The components that were chunked (from the labels, not the stale infos).
    std::set<int> chunked_components;
    for (std::size_t b = 0; b < labels.size(); ++b) {
        if (labels[b] > 0 && grid.component[b] > 0) chunked_components.insert(grid.component[b]);
    }

    // The territory: every empty bin inside a chunked component's occupied
    // bounding box gets the chunk of the nearest occupied bin of the component.
    for (int c : chunked_components) {
        std::int64_t i0 = grid.nx, j0 = grid.ny, i1 = 0, j1 = 0;
        for (std::int64_t j = 0; j < grid.ny; ++j) {
            for (std::int64_t i = 0; i < grid.nx; ++i) {
                const std::size_t b = static_cast<std::size_t>(j * grid.nx + i);
                if (grid.component[b] != c || grid.mass[b] <= 0) continue;
                i0 = std::min(i0, i); i1 = std::max(i1, i + 1);
                j0 = std::min(j0, j); j1 = std::max(j1, j + 1);
            }
        }
        if (i1 <= i0 || j1 <= j0) continue;
        const std::int64_t w = i1 - i0, h = j1 - j0;
        std::vector<std::uint8_t> source(static_cast<std::size_t>(w * h), 0);
        std::vector<std::int32_t> label(static_cast<std::size_t>(w * h), 0);
        for (std::int64_t j = 0; j < h; ++j) {
            for (std::int64_t i = 0; i < w; ++i) {
                const std::size_t local = static_cast<std::size_t>(j * w + i);
                const std::size_t global = static_cast<std::size_t>(
                    (j0 + j) * grid.nx + (i0 + i));
                label[local] = grid.component[global] == c ? labels[global] : 0;
                if (label[local] > 0) source[local] = 1;
            }
        }
        const std::vector<std::int32_t> nearest = nearest_source_bins(source, w, h);
        for (std::int64_t j = 0; j < h; ++j) {
            for (std::int64_t i = 0; i < w; ++i) {
                const std::size_t local = static_cast<std::size_t>(j * w + i);
                if (label[local] > 0) continue;
                const std::size_t global = static_cast<std::size_t>(
                    (j0 + j) * grid.nx + (i0 + i));
                if (grid.component[global] != c) continue;
                const std::int32_t src = nearest[local];
                if (src < 0) continue;
                label[local] = label[static_cast<std::size_t>(src)];
                labels[global] = label[local];
            }
        }
    }

    // Renumber the labels to 1..n in their previous order (the depth-first
    // order of the plan; children of a post-split come after the old chunks).
    std::set<std::int32_t> present;
    for (std::int32_t l : labels) {
        if (l > 0) present.insert(l);
    }
    std::vector<std::int32_t> remap(present.empty() ? 1 : static_cast<std::size_t>(*present.rbegin()) + 1, 0);
    std::int32_t next = 0;
    for (std::int32_t l : present) remap[static_cast<std::size_t>(l)] = ++next;
    for (std::int32_t& l : labels) {
        if (l > 0) l = remap[static_cast<std::size_t>(l)];
    }

    plan.chunks.assign(static_cast<std::size_t>(next), ChunkInfo{});
    plan.map.n_chunks = next;
    if (next == 0) return;

    // Chunk statistics from the territory.
    std::vector<std::vector<std::int32_t>> bins_of(static_cast<std::size_t>(next) + 1);
    for (std::int64_t j = 0; j < grid.ny; ++j) {
        for (std::int64_t i = 0; i < grid.nx; ++i) {
            const std::size_t b = static_cast<std::size_t>(j * grid.nx + i);
            const int id = labels[b];
            if (id <= 0) continue;
            auto& info = plan.chunks[static_cast<std::size_t>(id - 1)];
            if (info.component == 0) info.component = grid.component[b];
            info.core_bins++;
            info.core_molecules += grid.mass[b];
            const double cx = (static_cast<double>(grid.origin_x + i) + 0.5) * grid.bin_um;
            const double cy = (static_cast<double>(grid.origin_y + j) + 0.5) * grid.bin_um;
            if (info.core_bins == 1) {
                info.x_min = info.x_max = cx;
                info.y_min = info.y_max = cy;
            } else {
                info.x_min = std::min(info.x_min, cx);
                info.x_max = std::max(info.x_max, cx);
                info.y_min = std::min(info.y_min, cy);
                info.y_max = std::max(info.y_max, cy);
            }
            // Only occupied bins are halo sources: a bin that got the label of
            // its nearest occupied bin holds no molecule to reach from.
            if (grid.mass[b] > 0) {
                bins_of[static_cast<std::size_t>(id)].push_back(static_cast<std::int32_t>(b));
            }
        }
    }
    // The chunk id is the plan's order; local ids count within a component.
    std::vector<int> local(static_cast<std::size_t>(grid.component.size() > 0
        ? *std::max_element(grid.component.begin(), grid.component.end()) + 1 : 1), 0);
    for (std::size_t k = 0; k < plan.chunks.size(); ++k) {
        auto& info = plan.chunks[k];
        info.id = static_cast<int>(k) + 1;
        const std::size_t c = static_cast<std::size_t>(std::max(info.component, 0));
        if (c < local.size()) info.local_id = ++local[c];
    }

    // The halo of every chunk from its territory (the union of its bins).
    build_halo(plan, grid, bins_of);

    // Run-time checks of the geometry.
    for (const auto& info : plan.chunks) {
        if (info.core_molecules > params.molecule_budget) {
            plan.notes.push_back(
                "chunk " + std::to_string(info.id) + " (component " +
                std::to_string(info.component) + ") holds " +
                std::to_string(info.core_molecules) + " molecules, above the budget " +
                std::to_string(params.molecule_budget));
        }
    }
    std::int64_t core_sum = 0;
    for (const auto& c : plan.chunks) core_sum += c.core_molecules;
    std::int64_t chunked_grid_mass = 0;
    for (std::size_t b = 0; b < grid.mass.size(); ++b) {
        const std::int32_t c = grid.component[b];
        if (c > 0 && (chunked_components.count(c) > 0 ||
                      (static_cast<std::size_t>(c) < component_mass.size() &&
                       component_mass[static_cast<std::size_t>(c)] > params.molecule_budget))) {
            chunked_grid_mass += grid.mass[b];
        }
    }
    if (core_sum != chunked_grid_mass) {
        plan.notes.push_back("the chunk cores hold " + std::to_string(core_sum) +
                             " molecules of the " + std::to_string(chunked_grid_mass) +
                             " molecules of the chunked components");
    }
}

/// The cap of a snap-eligible cell's bounding-box diagonal: the explicit
/// ChunkParams::prior_cell_cap_um or the halo h (6 x scale by default). A cell
/// larger than the smoothing scale cannot be moved without distorting a chunk.
double prior_cell_cap(const ChunkParams& params, double halo_um, double bin_um) {
    if (params.prior_cell_cap_um > 0) return params.prior_cell_cap_um;
    if (halo_um > 0) return halo_um;
    return 2.0 * bin_um;
}

/// Classify every prior cell once: real assigned labels, one tissue piece, a
/// bounded box, a bounded molecule count and a complete bin list are eligible.
/// The status is the reason a cell keeps the geometric rule otherwise.
void classify_prior_cells(const ChunkPriorInput& in, const ChunkGrid& grid,
                          const ChunkParams& params, double halo_um,
                          std::vector<std::uint8_t>* eligible,
                          std::vector<ChunkPriorStatus>* status) {
    const double cap = prior_cell_cap(params, halo_um, grid.bin_um);
    const std::int64_t mass_cap = std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::floor(
               kChunkPriorCellMassFraction * static_cast<double>(params.molecule_budget))));
    eligible->assign(in.cells.size(), 0);
    status->assign(in.cells.size(), ChunkPriorStatus::NotEvaluated);
    for (std::size_t i = 0; i < in.cells.size(); ++i) {
        const ChunkPriorCell& cell = in.cells[i];
        ChunkPriorStatus why = ChunkPriorStatus::Snapped;
        if (cell.molecules <= 0) {
            why = ChunkPriorStatus::NoMolecules;
        } else if (cell.crosses_pieces) {
            why = ChunkPriorStatus::CrossingPieces;
        } else if (cell.bin_overflow || cell.diagonal() > cap + 1e-9) {
            why = ChunkPriorStatus::TooLarge;
        } else if (cell.molecules > mass_cap) {
            why = ChunkPriorStatus::TooManyMolecules;
        }
        (*status)[i] = why;
        (*eligible)[i] = why == ChunkPriorStatus::Snapped ? 1 : 0;
    }
}

/// The bounding boxes of the eligible cells of every component, in absolute
/// plan bins (the extent of the bins the cell's stored rows occupy).
std::vector<std::vector<ChunkCellBox>> prior_cell_boxes(
    const ChunkPriorInput& in, const std::vector<std::uint8_t>& eligible,
    int max_component, const ChunkGrid& grid) {
    std::vector<std::vector<ChunkCellBox>> out(
        static_cast<std::size_t>(std::max(max_component, 0)) + 1);
    for (std::size_t i = 0; i < in.cells.size(); ++i) {
        if (!eligible[i]) continue;
        const ChunkPriorCell& cell = in.cells[i];
        if (cell.component <= 0 || cell.component > max_component) continue;
        std::int64_t i0 = grid.nx, i1 = 0, j0 = grid.ny, j1 = 0;
        for (std::int64_t b = cell.bin_begin; b < cell.bin_end; ++b) {
            const std::int32_t bin = in.bins[static_cast<std::size_t>(b)];
            if (bin < 0) continue;
            const std::int64_t bi = bin % grid.nx, bj = bin / grid.nx;
            i0 = std::min(i0, bi); i1 = std::max(i1, bi + 1);
            j0 = std::min(j0, bj); j1 = std::max(j1, bj + 1);
        }
        if (i1 <= i0 || j1 <= j0) continue;
        ChunkCellBox box;
        box.i0 = static_cast<std::int32_t>(i0);
        box.i1 = static_cast<std::int32_t>(i1);
        box.j0 = static_cast<std::int32_t>(j0);
        box.j1 = static_cast<std::int32_t>(j1);
        out[static_cast<std::size_t>(cell.component)].push_back(box);
    }
    return out;
}

/// Snap every eligible cell whole into one chunk, recompute the actual core and
/// halo counts of every chunk (the store's rows, not the bin territory) and
/// rebuild the halo with the snapped cells' own boxes as extra core sources.
///
/// The chunk is the one of the cell centroid's bin; when that bin is unlabelled
/// or belongs to another piece, the chunk that holds most of the cell's own
/// bins (ties to the smaller chunk id). All molecules of the cell are core in
/// that chunk in the store, including those whose bins are labelled otherwise;
/// those bins stay halo of their geometric chunk (the store adds the bin's own
/// label to the halo owners of a snapped molecule).
void apply_prior_cells(ChunkPlan& plan, const ChunkGrid& grid,
                       const ChunkPriorInput& in,
                       const std::vector<std::uint8_t>& eligible,
                       const std::vector<ChunkPriorStatus>& status,
                       std::vector<ChunkPriorCellResult>* results) {
    const int n_chunks = static_cast<int>(plan.chunks.size());
    std::vector<std::int64_t> removed(static_cast<std::size_t>(n_chunks) + 1, 0);
    std::vector<std::int64_t> removed_out(static_cast<std::size_t>(n_chunks) + 1, 0);
    std::vector<std::int64_t> added(static_cast<std::size_t>(n_chunks) + 1, 0);
    results->assign(in.cells.size(), ChunkPriorCellResult{});
    std::vector<std::vector<std::int32_t>> sources(static_cast<std::size_t>(n_chunks) + 1);
    std::vector<std::vector<ChunkHaloBox>> cell_boxes(
        static_cast<std::size_t>(n_chunks) + 1);
    for (std::int64_t j = 0; j < grid.ny; ++j) {
        for (std::int64_t i = 0; i < grid.nx; ++i) {
            const std::size_t b = static_cast<std::size_t>(j * grid.nx + i);
            const int label = plan.map.labels[b];
            if (label > 0 && label <= n_chunks) {
                sources[static_cast<std::size_t>(label)].push_back(static_cast<std::int32_t>(b));
            }
        }
    }

    for (std::size_t ci = 0; ci < in.cells.size(); ++ci) {
        const ChunkPriorCell& cell = in.cells[ci];
        ChunkPriorCellResult& r = (*results)[ci];
        r.component = cell.component;
        r.prior_index = cell.prior_index;
        r.status = status[ci];
        if (!eligible[ci]) continue;

        // The cell centroid's bin, then the majority of the cell's own bins.
        int chunk = 0;
        const std::int64_t bin = grid.index_of(cell.cx, cell.cy);
        if (bin >= 0) {
            const int label = plan.map.labels[static_cast<std::size_t>(bin)];
            if (label > 0 && label <= n_chunks &&
                plan.chunks[static_cast<std::size_t>(label - 1)].component == cell.component) {
                chunk = label;
            }
        }
        if (chunk == 0) {
            std::array<std::pair<std::int64_t, int>, 20> counts{};
            std::size_t n = 0;
            for (std::int64_t b = cell.bin_begin; b < cell.bin_end; ++b) {
                const std::int32_t bindex = in.bins[static_cast<std::size_t>(b)];
                if (bindex < 0) continue;
                const int label = plan.map.labels[static_cast<std::size_t>(bindex)];
                if (label <= 0 || label > n_chunks) continue;
                if (plan.chunks[static_cast<std::size_t>(label - 1)].component !=
                    cell.component) continue;
                const std::int64_t count = in.bin_counts[static_cast<std::size_t>(b)];
                std::size_t at = n;
                for (std::size_t k = 0; k < n; ++k) {
                    if (counts[k].second == label) { at = k; break; }
                }
                if (at == n) {
                    if (n >= counts.size()) continue;
                    counts[n++] = {0, label};
                }
                counts[at].first += count;
            }
            std::int64_t best = -1;
            for (std::size_t k = 0; k < n; ++k) {
                if (counts[k].first > best ||
                    (counts[k].first == best && counts[k].second < chunk)) {
                    best = counts[k].first;
                    chunk = counts[k].second;
                }
            }
        }
        if (chunk <= 0 || chunk > n_chunks) {
            r.status = ChunkPriorStatus::NoChunk;
            continue;
        }
        r.status = ChunkPriorStatus::Snapped;
        r.chunk = chunk;
        added[static_cast<std::size_t>(chunk)] += cell.molecules;
        // The chunk's box must cover its core rows, including a snapped cell
        // that reaches outside the geometric territory (the fits and the NCV
        // projection use the boxes for their order keys).
        ChunkInfo& info = plan.chunks[static_cast<std::size_t>(chunk - 1)];
        info.x_min = std::min(info.x_min, cell.x_min);
        info.x_max = std::max(info.x_max, cell.x_max);
        info.y_min = std::min(info.y_min, cell.y_min);
        info.y_max = std::max(info.y_max, cell.y_max);
        for (std::int64_t b = cell.bin_begin; b < cell.bin_end; ++b) {
            const std::int32_t bindex = in.bins[static_cast<std::size_t>(b)];
            if (bindex < 0) continue;
            const int label = plan.map.labels[static_cast<std::size_t>(bindex)];
            if (label <= 0 || label > n_chunks) continue;
            const std::int64_t count = in.bin_counts[static_cast<std::size_t>(b)];
            removed[static_cast<std::size_t>(label)] += count;
            if (label != chunk) {
                // The cell is core in `chunk` but sits in another chunk's bin:
                // its molecules are halo of the bin's chunk.
                removed_out[static_cast<std::size_t>(label)] += count;
            }
        }
        // The halo of the chunk must cover the cell's own extent: its
        // bounding box, not the whole bins it occupies.
        ChunkHaloBox box;
        box.chunk = chunk;
        box.x_min = cell.x_min;
        box.x_max = cell.x_max;
        box.y_min = cell.y_min;
        box.y_max = cell.y_max;
        cell_boxes[static_cast<std::size_t>(chunk)].push_back(box);
    }

    for (int k = 1; k <= n_chunks; ++k) {
        ChunkInfo& info = plan.chunks[static_cast<std::size_t>(k - 1)];
        const std::int64_t actual = info.core_molecules -
            removed[static_cast<std::size_t>(k)] + added[static_cast<std::size_t>(k)];
        info.core_molecules = std::max<std::int64_t>(0, actual);
    }
    build_halo(plan, grid, sources, &cell_boxes);
    // The territory bins are not halo targets in build_halo (they are core),
    // but a snapped cell assigned elsewhere can leave molecules in them: those
    // rows are halo of the bin's chunk. Add their exact count; the cell-box
    // targets above are whole bins, so they are an upper bound of their rows.
    for (int k = 1; k <= n_chunks; ++k) {
        plan.chunks[static_cast<std::size_t>(k - 1)].halo_molecules +=
            removed_out[static_cast<std::size_t>(k)];
    }

    // The snapped cells' own boxes as a bin -> entries CSR, for the exact halo
    // test of the store: a molecule is in the halo of a snapped cell when it
    // is within halo_um of the cell's box, not of the whole bin the box
    // overlaps. The box can lie outside its chunk's territory.
    const std::int64_t nbins = grid.n_bins();
    plan.snapped_offsets.assign(static_cast<std::size_t>(nbins) + 1, 0);
    for (int k = 1; k <= n_chunks; ++k) {
        for (const ChunkHaloBox& box : cell_boxes[static_cast<std::size_t>(k)]) {
            const ChunkBoxBins b = box_bins(box, grid);
            for (std::int64_t j = b.j0; j <= b.j1; ++j) {
                for (std::int64_t i = b.i0; i <= b.i1; ++i) {
                    if (i < 0 || i >= grid.nx || j < 0 || j >= grid.ny) continue;
                    const std::size_t gb = static_cast<std::size_t>(j * grid.nx + i);
                    plan.snapped_offsets[gb + 1]++;
                }
            }
        }
    }
    for (std::int64_t b = 0; b < nbins; ++b) {
        plan.snapped_offsets[static_cast<std::size_t>(b) + 1] +=
            plan.snapped_offsets[static_cast<std::size_t>(b)];
    }
    plan.snapped_chunks.assign(static_cast<std::size_t>(plan.snapped_offsets.back()), 0);
    plan.snapped_boxes.assign(static_cast<std::size_t>(plan.snapped_offsets.back()),
                              ChunkHaloBox{});
    std::vector<std::int32_t> snapped_cursor(plan.snapped_offsets.begin(),
                                             plan.snapped_offsets.end() - 1);
    for (int k = 1; k <= n_chunks; ++k) {
        for (const ChunkHaloBox& box : cell_boxes[static_cast<std::size_t>(k)]) {
            const ChunkBoxBins b = box_bins(box, grid);
            for (std::int64_t j = b.j0; j <= b.j1; ++j) {
                for (std::int64_t i = b.i0; i <= b.i1; ++i) {
                    if (i < 0 || i >= grid.nx || j < 0 || j >= grid.ny) continue;
                    const std::size_t gb = static_cast<std::size_t>(j * grid.nx + i);
                    const std::size_t at = static_cast<std::size_t>(
                        snapped_cursor[gb]++);
                    plan.snapped_chunks[at] = k;
                    plan.snapped_boxes[at] = box;
                }
            }
        }
    }

    // The counts of the log line, the dry run and the report; the cells the
    // geometric seams cross are the eligible cells whose own bins carry more
    // than one chunk label.
    ChunkPriorStats stats;
    stats.cells = static_cast<std::int64_t>(in.cells.size());
    stats.unassigned_molecules = in.unassigned_molecules;
    for (std::size_t ci = 0; ci < in.cells.size(); ++ci) {
        ChunkPriorCellResult& r = (*results)[ci];
        switch (r.status) {
            case ChunkPriorStatus::Snapped: ++stats.snapped; break;
            case ChunkPriorStatus::TooLarge: ++stats.left_too_large; break;
            case ChunkPriorStatus::TooManyMolecules: ++stats.left_too_many_molecules; break;
            case ChunkPriorStatus::CrossingPieces: ++stats.left_crossing_pieces; break;
            case ChunkPriorStatus::NoMolecules: ++stats.left_no_molecules; break;
            case ChunkPriorStatus::NoChunk: ++stats.left_no_chunk; break;
            case ChunkPriorStatus::NotEvaluated: break;
        }
        if (!eligible[ci]) continue;
        std::array<std::int32_t, 20> labels{};
        std::size_t n = 0;
        for (std::int64_t b = in.cells[ci].bin_begin; b < in.cells[ci].bin_end; ++b) {
            const std::int32_t bindex = in.bins[static_cast<std::size_t>(b)];
            if (bindex < 0) continue;
            const int label = plan.map.labels[static_cast<std::size_t>(bindex)];
            if (label <= 0) continue;
            bool seen = false;
            for (std::size_t k = 0; k < n; ++k) {
                if (labels[k] == label) { seen = true; break; }
            }
            if (!seen && n < labels.size()) labels[n++] = label;
        }
        if (n > 1) {
            r.crossed = true;
            ++stats.crossed;
        }
    }
    plan.prior_stats = stats;
    plan.prior_results = *results;
}

} // namespace

static ChunkPlan plan_chunks_impl(const ChunkGrid& grid, const ChunkParams& params,
                                  double scale, const ChunkCutPlanner* planner,
                                  const ChunkPriorInput* prior_cells, bool calibrate);

ChunkPlan plan_chunks(const ChunkGrid& grid, const ChunkParams& params, double scale,
                      const ChunkCutPlanner* planner,
                      const ChunkPriorInput* prior_cells) {
    return plan_chunks_impl(grid, params, scale, planner, prior_cells, true);
}

static ChunkPlan plan_chunks_impl(const ChunkGrid& grid, const ChunkParams& params,
                                  double scale, const ChunkCutPlanner* planner,
                                  const ChunkPriorInput* prior_cells, bool calibrate) {
    if (!(params.molecule_budget > 0)) {
        throw std::invalid_argument("chunk plan: the molecule budget must be positive");
    }
    if (!(params.bin_um > 0) || grid.bin_um != params.bin_um) {
        throw std::invalid_argument("chunk plan: inconsistent bin size");
    }
    ChunkPlan plan;
    plan.params = params;
    plan.grid = grid;
    if (params.halo_um >= 0) {
        plan.halo_um = params.halo_um;
    } else {
        if (!(scale > 0) || !std::isfinite(scale)) {
            throw std::invalid_argument(
                "chunk plan: the halo needs a positive scale or an explicit halo size");
        }
        plan.halo_um = params.halo_factor * scale;
    }
    plan.halo_bins = plan.halo_um > 0
        ? static_cast<int>(std::ceil(plan.halo_um / params.bin_um)) + 1 : 0;
    plan.margin_bins = plan.halo_um > 0
        ? static_cast<int>(std::ceil(4.0 * plan.halo_um / params.bin_um)) : 0;
    ChunkCutOptions cut_opts;
    cut_opts.molecule_budget = params.molecule_budget;
    cut_opts.target_molecules = params.target_molecules;
    cut_opts.margin_bins = plan.margin_bins;
    cut_opts.exact_balance = params.exact_balance;
    cut_opts.seam_band = params.seam_band;
    cut_opts.seam_step = params.seam_step;
    cut_opts.seam_extra_chunk = params.seam_extra_chunk;
    cut_opts.seam_max_aspect = params.seam_max_aspect;
    cut_opts.prior_cell_weight = params.prior_cell_weight;
    ShapeChunkCutter shape_planner(cut_opts);
    SeamChunkCutter seam_planner(cut_opts);
    const ChunkCutPlanner& cutter = planner
        ? *planner
        : (params.seam ? static_cast<const ChunkCutPlanner&>(seam_planner)
                       : static_cast<const ChunkCutPlanner&>(shape_planner));

    // The soft target: the plan aims at `target_molecules` per chunk and lets
    // the seams move mass up to `molecule_budget`. Without a target (or with
    // the exact balance) the leaf size is the budget itself.
    const bool soft = !params.exact_balance && params.target_molecules > 0 &&
                      params.target_molecules < params.molecule_budget;
    const std::int64_t leaf_size = soft ? params.target_molecules
                                        : params.molecule_budget;

    std::int32_t max_component = 0;
    for (std::int32_t c : grid.component) max_component = std::max(max_component, c);
    std::vector<std::int64_t> component_mass(static_cast<std::size_t>(max_component) + 1, 0);
    for (std::size_t b = 0; b < grid.mass.size(); ++b) {
        const std::int32_t c = grid.component[b];
        if (c > 0) component_mass[static_cast<std::size_t>(c)] += grid.mass[b];
    }

    // The prior-cell geometry: classified once, then used by the seam cost and
    // by the snapping after every plan (including the post-halo splits).
    const bool snap_cells = params.prior_cells && prior_cells != nullptr &&
                            !prior_cells->cells.empty();
    std::vector<std::uint8_t> prior_eligible;
    std::vector<ChunkPriorStatus> prior_status;
    std::vector<std::vector<ChunkCellBox>> prior_boxes;
    std::vector<ChunkPriorCellResult> prior_results;
    if (snap_cells) {
        classify_prior_cells(*prior_cells, grid, params, plan.halo_um, &prior_eligible,
                             &prior_status);
        prior_boxes = prior_cell_boxes(*prior_cells, prior_eligible, max_component, grid);
    }

    plan.map.base_bin = params.bin_um;
    plan.map.origin_x = grid.origin_x;
    plan.map.origin_y = grid.origin_y;
    plan.map.nx = grid.nx;
    plan.map.ny = grid.ny;
    plan.map.labels.assign(static_cast<std::size_t>(grid.n_bins()), 0);

    std::int32_t next_label = 0;
    for (std::int32_t c = 1; c <= max_component; ++c) {
        if (component_mass[static_cast<std::size_t>(c)] <= params.molecule_budget &&
            !params.chunk_every_component) {
            continue;
        }
        // Occupied bounding box of the component.
        std::int64_t i0 = grid.nx, j0 = grid.ny, i1 = 0, j1 = 0;
        for (std::int64_t j = 0; j < grid.ny; ++j) {
            for (std::int64_t i = 0; i < grid.nx; ++i) {
                const std::size_t b = static_cast<std::size_t>(j * grid.nx + i);
                if (grid.component[b] != c || grid.mass[b] <= 0) continue;
                i0 = std::min(i0, i); i1 = std::max(i1, i + 1);
                j0 = std::min(j0, j); j1 = std::max(j1, j + 1);
            }
        }
        if (i1 <= i0 || j1 <= j0) {
            plan.notes.push_back("component " + std::to_string(c) +
                                 " is above the budget but has no occupied bin");
            continue;
        }
        PlanItem root = extract_item(grid, i0, j0, i1, j1);
        if (snap_cells) root.cells = &prior_boxes[static_cast<std::size_t>(c)];
        // The root mask keeps only the bins of this component.
        for (std::int64_t j = 0; j < j1 - j0; ++j) {
            for (std::int64_t i = 0; i < i1 - i0; ++i) {
                const std::size_t local = static_cast<std::size_t>(j * (i1 - i0) + i);
                const std::size_t global = static_cast<std::size_t>((j0 + j) * grid.nx + (i0 + i));
                if (grid.component[global] != c) {
                    root.occupied[local] = 0;
                    root.mass[local] = 0;
                    root.signal[local] = 0;
                }
            }
        }
        const std::int64_t roots = std::max<std::int64_t>(
            1, static_cast<std::int64_t>(std::ceil(
                   static_cast<double>(component_mass[static_cast<std::size_t>(c)]) /
                   static_cast<double>(leaf_size))));
        emit_leaves(grid, std::move(root), roots, cutter, leaf_size,
                    params.molecule_budget, soft, &next_label,
                    &plan.map.labels, &plan.notes);
        for (const auto& note : cutter.take_notes()) {
            plan.notes.push_back("component " + std::to_string(c) + ": " + note);
        }
    }
    finalize_plan(plan, grid, params, component_mass);
    if (snap_cells) {
        apply_prior_cells(plan, grid, *prior_cells, prior_eligible, prior_status,
                          &prior_results);
    }
    // The snap moves molecules between cores, so the halo share of the first
    // plan can be much larger than the 20 % reserve. Re-plan once with a core
    // target that uses the measured halo share instead of splitting half-full
    // chunks: a chunk that is just over the cap would otherwise become two
    // chunks of about half the size, and every extra seam costs quality.
    if (calibrate && snap_cells && params.row_budget > 0 && !plan.chunks.empty()) {
        std::int64_t core_sum = 0, row_sum = 0;
        for (const auto& c : plan.chunks) {
            core_sum += c.core_molecules;
            row_sum += c.core_molecules + c.halo_molecules;
        }
        if (core_sum > 0 && row_sum > core_sum) {
            const double halo_share =
                static_cast<double>(row_sum - core_sum) / static_cast<double>(core_sum);
            const std::int64_t calibrated = std::max<std::int64_t>(
                1, static_cast<std::int64_t>(std::floor(
                       static_cast<double>(params.row_budget) / (1.0 + halo_share))));
            if (calibrated < params.molecule_budget) {
                ChunkParams replanned_params = params;
                replanned_params.molecule_budget = calibrated;
                if (replanned_params.target_molecules > 0) {
                    replanned_params.target_molecules = std::max<std::int64_t>(
                        1, std::min(replanned_params.target_molecules,
                                    static_cast<std::int64_t>(std::floor(
                                        0.9 * static_cast<double>(calibrated)))));
                }
                ChunkPlan replanned = plan_chunks_impl(
                    grid, replanned_params, scale, planner, prior_cells, false);
                replanned.params = params;
                replanned.notes.push_back(
                    "re-planned with a core budget of " + std::to_string(calibrated) +
                    " molecules after the snapped plan measured a halo share of " +
                    std::to_string(static_cast<int>(std::llround(100.0 * halo_share))) +
                    "% (the row cap is " + std::to_string(params.row_budget) + ")");
                return replanned;
            }
        }
    }
    // The exact balance is the minimal count: every chunked piece must have
    // exactly ceil(mass / T) chunks unless the shape guard forbade a cut.
    if (params.exact_balance) {
        for (std::int32_t c = 1; c <= max_component; ++c) {
            if (component_mass[static_cast<std::size_t>(c)] <= params.molecule_budget) continue;
            const std::int64_t wanted = (component_mass[static_cast<std::size_t>(c)] +
                                         params.molecule_budget - 1) / params.molecule_budget;
            const std::int64_t got = static_cast<std::int64_t>(plan.n_chunks_of_component(c));
            if (got != wanted) {
                plan.notes.push_back(
                    "component " + std::to_string(c) + ": " + std::to_string(got) +
                    " chunks for ceil(mass / T) = " + std::to_string(wanted) +
                    " (a cut was forbidden by the shape guard or the exact-balance window)");
            }
        }
    }

    // The memory limit's cap is on a chunk's core + halo. The plan's core cap
    // already reserves a halo share, but a chunk whose actual halo is larger
    // is split again here (and the territory and halo are rebuilt).
    if (params.row_budget > 0) {
        const std::int64_t leaf = soft ? params.target_molecules : params.molecule_budget;
        for (int round = 1; round <= 8 && !plan.chunks.empty(); ++round) {
            std::vector<int> offenders;
            for (const auto& info : plan.chunks) {
                if (info.core_molecules + info.halo_molecules > params.row_budget) {
                    offenders.push_back(info.id);
                }
            }
            if (offenders.empty()) break;
            std::int64_t split = 0;
            for (int id : offenders) {
                if (id <= 0 || static_cast<std::size_t>(id) > plan.chunks.size()) continue;
                // The occupied bins of the chunk.
                std::vector<std::int32_t> bins;
                std::int64_t i0 = grid.nx, j0 = grid.ny, i1 = 0, j1 = 0;
                for (std::int64_t j = 0; j < grid.ny; ++j) {
                    for (std::int64_t i = 0; i < grid.nx; ++i) {
                        const std::size_t b = static_cast<std::size_t>(j * grid.nx + i);
                        if (plan.map.labels[b] != id || grid.mass[b] <= 0) continue;
                        bins.push_back(static_cast<std::int32_t>(b));
                        i0 = std::min(i0, i); i1 = std::max(i1, i + 1);
                        j0 = std::min(j0, j); j1 = std::max(j1, j + 1);
                    }
                }
                if (bins.size() < 2 || i1 <= i0 || j1 <= j0) continue;
                const std::int64_t core = plan.chunks[static_cast<std::size_t>(id - 1)].core_molecules;
                std::int64_t children = std::max<std::int64_t>(
                    2, static_cast<std::int64_t>(std::ceil(
                           static_cast<double>(core) / static_cast<double>(leaf))));
                children = std::max<std::int64_t>(
                    children, static_cast<std::int64_t>(std::ceil(
                                  static_cast<double>(core) /
                                  static_cast<double>(params.molecule_budget))));
                children = std::min<std::int64_t>(children,
                                                  static_cast<std::int64_t>(bins.size()));
                if (children < 2) continue;
                PlanItem item = extract_item(grid, i0, j0, i1, j1);
                if (snap_cells) {
                    const int split_component =
                        plan.chunks[static_cast<std::size_t>(id - 1)].component;
                    if (split_component > 0 &&
                        static_cast<std::size_t>(split_component) < prior_boxes.size()) {
                        item.cells = &prior_boxes[static_cast<std::size_t>(split_component)];
                    }
                }
                // Keep only this chunk's occupied bins.
                for (std::int64_t j = 0; j < j1 - j0; ++j) {
                    for (std::int64_t i = 0; i < i1 - i0; ++i) {
                        const std::size_t local = static_cast<std::size_t>(j * (i1 - i0) + i);
                        const std::size_t global = static_cast<std::size_t>(
                            (j0 + j) * grid.nx + (i0 + i));
                        if (plan.map.labels[global] != id || grid.mass[global] <= 0) {
                            item.occupied[local] = 0;
                            item.mass[local] = 0;
                            item.signal[local] = 0;
                        }
                    }
                }
                const std::int32_t before = next_label;
                emit_leaves(grid, std::move(item), children, cutter, leaf,
                            params.molecule_budget, true, &next_label,
                            &plan.map.labels, &plan.notes);
                if (next_label > before) split++;
            }
            plan.notes.push_back(
                "split " + std::to_string(split) + " chunk(s) again after the exact halo: "
                "core + halo above the row cap of " +
                std::to_string(params.row_budget) + " molecules (round " +
                std::to_string(round) + ")");
            for (const auto& note : cutter.take_notes()) {
                plan.notes.push_back("split: " + note);
            }
            plan.split_rounds = round;
            plan.split_chunks += split;
            if (split == 0) break;
            finalize_plan(plan, grid, params, component_mass);
            if (snap_cells) {
                apply_prior_cells(plan, grid, *prior_cells, prior_eligible, prior_status,
                                  &prior_results);
            }
        }
        std::int64_t still = 0;
        for (const auto& info : plan.chunks) {
            if (info.core_molecules + info.halo_molecules > params.row_budget) still++;
        }
        if (still > 0) {
            plan.notes.push_back(
                std::to_string(still) + " chunk(s) still hold more than the row cap of " +
                std::to_string(params.row_budget) + " molecules after splitting");
        }
    }
    return plan;
}

// ============================================================================
// The exact halo test
// ============================================================================

ChunkHaloProbe::ChunkHaloProbe(const ChunkPlan& plan) : plan_(&plan), radius_(plan.halo_bins) {
    const double bin = plan.grid.bin_um;
    const double h = plan.halo_um;
    if (!(h > 0) || radius_ <= 0) return;
    const double h2 = h * h;
    for (int dj = -radius_; dj <= radius_; ++dj) {
        for (int di = -radius_; di <= radius_; ++di) {
            // The rectangle distance of the source bin from the molecule's bin
            // is a lower bound of the molecule's distance, so a source farther
            // than h away can never be the one that matters.
            const double gx = static_cast<double>(std::max(0, std::abs(di) - 1)) * bin;
            const double gy = static_cast<double>(std::max(0, std::abs(dj) - 1)) * bin;
            if (gx * gx + gy * gy > h2 + 1e-9) continue;
            offsets_.push_back({di, dj});
        }
    }
    // Cheapest first (the nearest ring first), then a fixed order.
    std::sort(offsets_.begin(), offsets_.end(), [](const std::array<int, 2>& a,
                                                   const std::array<int, 2>& b) {
        const int ra = std::max(std::abs(a[0]), std::abs(a[1]));
        const int rb = std::max(std::abs(b[0]), std::abs(b[1]));
        if (ra != rb) return ra < rb;
        const int da = std::abs(a[0]) + std::abs(a[1]);
        const int db = std::abs(b[0]) + std::abs(b[1]);
        if (da != db) return da < db;
        if (a[0] != b[0]) return a[0] < b[0];
        return a[1] < b[1];
    });
}

bool ChunkHaloProbe::contains(int chunk, double x, double y) const {
    if (!plan_ || offsets_.empty() || !(plan_->halo_um > 0)) return false;
    const ChunkPlan& plan = *plan_;
    const double bin = plan.grid.bin_um;
    const double h2 = plan.halo_um * plan.halo_um;
    const std::int64_t ci =
        static_cast<std::int64_t>(std::floor(x / bin)) - plan.grid.origin_x;
    const std::int64_t cj =
        static_cast<std::int64_t>(std::floor(y / bin)) - plan.grid.origin_y;
    for (const auto& off : offsets_) {
        const std::int64_t i = ci + off[0];
        const std::int64_t j = cj + off[1];
        if (i < 0 || i >= plan.map.nx || j < 0 || j >= plan.map.ny) continue;
        const std::size_t b = static_cast<std::size_t>(j * plan.map.nx + i);
        if (plan.map.labels[b] == chunk && plan.grid.mass[b] > 0) {
            const double x0 = static_cast<double>(plan.grid.origin_x + i) * bin;
            const double y0 = static_cast<double>(plan.grid.origin_y + j) * bin;
            const double dx = x < x0 ? x0 - x : (x > x0 + bin ? x - x0 - bin : 0.0);
            const double dy = y < y0 ? y0 - y : (y > y0 + bin ? y - y0 - bin : 0.0);
            if (dx * dx + dy * dy <= h2 + 1e-9) return true;
        }
        if (plan.snapped_offsets.empty()) continue;
        for (std::int32_t h = plan.snapped_offsets[b];
             h < plan.snapped_offsets[b + 1]; ++h) {
            if (plan.snapped_chunks[static_cast<std::size_t>(h)] != chunk) continue;
            if (static_cast<std::size_t>(h) >= plan.snapped_boxes.size()) continue;
            const ChunkHaloBox& box = plan.snapped_boxes[static_cast<std::size_t>(h)];
            if (box_distance_sq(box, x, y, x, y) <= h2 + 1e-9) return true;
        }
    }
    return false;
}

void ChunkHaloProbe::chunks_near(double x, double y, std::vector<int>& out) const {
    out.clear();
    if (!plan_ || offsets_.empty() || !(plan_->halo_um > 0)) return;
    const ChunkPlan& plan = *plan_;
    const double bin = plan.grid.bin_um;
    const double h2 = plan.halo_um * plan.halo_um;
    const std::int64_t ci =
        static_cast<std::int64_t>(std::floor(x / bin)) - plan.grid.origin_x;
    const std::int64_t cj =
        static_cast<std::int64_t>(std::floor(y / bin)) - plan.grid.origin_y;
    auto seen = [&](int chunk) {
        return std::find(out.begin(), out.end(), chunk) != out.end();
    };
    for (const auto& off : offsets_) {
        const std::int64_t i = ci + off[0];
        const std::int64_t j = cj + off[1];
        if (i < 0 || i >= plan.map.nx || j < 0 || j >= plan.map.ny) continue;
        const std::size_t b = static_cast<std::size_t>(j * plan.map.nx + i);
        const int label = plan.map.labels[b];
        if (label > 0 && plan.grid.mass[b] > 0 && !seen(label)) {
            const double x0 = static_cast<double>(plan.grid.origin_x + i) * bin;
            const double y0 = static_cast<double>(plan.grid.origin_y + j) * bin;
            const double dx = x < x0 ? x0 - x : (x > x0 + bin ? x - x0 - bin : 0.0);
            const double dy = y < y0 ? y0 - y : (y > y0 + bin ? y - y0 - bin : 0.0);
            if (dx * dx + dy * dy <= h2 + 1e-9) out.push_back(label);
        }
        if (plan.snapped_offsets.empty()) continue;
        for (std::int32_t h = plan.snapped_offsets[b];
             h < plan.snapped_offsets[b + 1]; ++h) {
            const int chunk = plan.snapped_chunks[static_cast<std::size_t>(h)];
            if (chunk <= 0 || seen(chunk)) continue;
            if (static_cast<std::size_t>(h) >= plan.snapped_boxes.size()) continue;
            const ChunkHaloBox& box = plan.snapped_boxes[static_cast<std::size_t>(h)];
            if (box_distance_sq(box, x, y, x, y) <= h2 + 1e-9) out.push_back(chunk);
        }
    }
}

bool chunk_halo_contains(const ChunkPlan& plan, int chunk, double x, double y) {
    const ChunkHaloProbe probe(plan);
    return probe.contains(chunk, x, y);
}

// ============================================================================
// Detection -> plan grid
// ============================================================================

ChunkGrid chunk_grid_from_detection(const DensityGrid& density16, const FineGrid& fine,
                                    const ComponentDetection& detection) {
    ChunkGrid g;
    g.bin_um = density16.bin_size();
    g.origin_x = density16.origin_x;
    g.origin_y = density16.origin_y;
    g.nx = density16.nx;
    g.ny = density16.ny;
    g.mass.assign(density16.counts.begin(), density16.counts.end());
    const DensityGrid masked = masked_grid(density16, fine, detection.mask);
    g.signal.assign(masked.counts.begin(), masked.counts.end());
    g.component.assign(static_cast<std::size_t>(g.n_bins()), 0);
    for (std::int64_t j = 0; j < g.ny; ++j) {
        for (std::int64_t i = 0; i < g.nx; ++i) {
            const double x = (static_cast<double>(g.origin_x + i) + 0.5) * g.bin_um;
            const double y = (static_cast<double>(g.origin_y + j) + 0.5) * g.bin_um;
            g.component[static_cast<std::size_t>(j * g.nx + i)] = detection.map.component_of(x, y);
        }
    }
    return g;
}

std::int64_t chunk_stage_peak_bytes(const ChunkStageModel& stage, std::int64_t rows,
                                    std::int64_t cells, int dims, std::int64_t n_genes) {
    if (stage.dims != 0 && dims != 0 && stage.dims != dims) return -1;
    if (rows < 0) rows = 0;
    if (cells < 0) cells = 0;
    if (n_genes < 0) n_genes = 0;
    const double own = stage.base_bytes + stage.bytes_per_row * static_cast<double>(rows) +
                       stage.bytes_per_cell * static_cast<double>(cells);
    // The floor is paid on top of the stage's own work: it is a fixed block the
    // stage allocates (the fits' gene matrices) plus what the process still
    // holds from the piece before it (the measured 0.5-0.75 GiB).
    const double floor = stage.floor_bytes +
                         stage.bytes_per_gene_squared * static_cast<double>(n_genes) *
                             static_cast<double>(n_genes);
    return static_cast<std::int64_t>(std::llround(floor + own));
}

const ChunkStageModel& chunk_stage_model(const std::string& stage) {
    for (const auto& model : kChunkStageModels) {
        if (stage == model.stage) return model;
    }
    throw std::invalid_argument("chunk memory model: no stage '" + stage + "'");
}

const ChunkEmStreamModel& chunk_em_stream_model(const std::string& stage) {
    for (const auto& model : kChunkEmStreamModels) {
        if (stage == model.stage) return model;
    }
    throw std::invalid_argument("chunk memory model: no EM streamed chunk '" + stage + "'");
}

ChunkEmLoopResidency plan_chunk_em_residency(
    std::int64_t memory_limit_bytes, const ChunkEmStreamModel& stream,
    std::int64_t largest_rows, const std::vector<std::int64_t>& chunk_probability_bytes,
    const std::vector<std::int64_t>& chunk_resident_bytes,
    const std::vector<std::int64_t>& chunk_stream_bytes, int probabilities_mode,
    int chunks_mode) {
    ChunkEmLoopResidency out;
    out.limit_bytes = std::max<std::int64_t>(0, memory_limit_bytes);
    out.streamed_bytes = static_cast<std::int64_t>(std::llround(
        stream.bytes_per_row * static_cast<double>(std::max<std::int64_t>(0, largest_rows))));
    out.probabilities_resident.assign(chunk_probability_bytes.size(), 0);
    out.chunk_resident.assign(chunk_resident_bytes.size(), 0);
    for (std::size_t c = 0; c < chunk_probability_bytes.size(); ++c)
        out.probabilities_bytes += std::max<std::int64_t>(0, chunk_probability_bytes[c]);
    for (std::size_t c = 0; c < chunk_resident_bytes.size(); ++c) {
        out.chunk_bytes += std::max<std::int64_t>(0, chunk_resident_bytes[c]);
        out.chunk_stream_bytes += std::max<std::int64_t>(
            0, c < chunk_stream_bytes.size() ? chunk_stream_bytes[c] : chunk_resident_bytes[c]);
    }
    // A negative or absent limit has no budget: the caller's fallback decides.
    // The classes are reported as streamed (the fallback may keep them).
    if (memory_limit_bytes <= 0) {
        out.streamed_read_bytes = out.probabilities_bytes + out.chunk_stream_bytes;
        return out;
    }
    out.planned = true;
    out.budget_bytes = std::max<std::int64_t>(
        0, memory_limit_bytes - kChunkEmResidencyReserve - out.streamed_bytes);
    std::int64_t used = 0;
    // 1./3. The probabilities, chunk by chunk: each resident byte saves a read
    // and a write per iteration.
    if (probabilities_mode == 1) {
        std::fill(out.probabilities_resident.begin(), out.probabilities_resident.end(), 1);
        used += out.probabilities_bytes;
    } else if (probabilities_mode != 0) {
        for (std::size_t c = 0; c < chunk_probability_bytes.size(); ++c) {
            const std::int64_t bytes = std::max<std::int64_t>(0, chunk_probability_bytes[c]);
            if (bytes == 0 || used + bytes > out.budget_bytes) continue;
            out.probabilities_resident[c] = 1;
            used += bytes;
        }
    }
    for (std::size_t c = 0; c < chunk_probability_bytes.size(); ++c) {
        if (!out.probabilities_resident[c]) continue;
        out.resident_probability_bytes += std::max<std::int64_t>(0, chunk_probability_bytes[c]);
        ++out.resident_probability_chunks;
    }
    out.probabilities_in_memory =
        out.resident_probability_chunks == static_cast<int>(chunk_probability_bytes.size());
    // 2./4. The chunks' data, in the fit's order (ascending chunk id): one that
    // does not fit is skipped and the smaller ones after it are still tried.
    if (chunks_mode == 1) {
        std::fill(out.chunk_resident.begin(), out.chunk_resident.end(), 1);
        used += out.chunk_bytes;
    } else if (chunks_mode != 0) {
        for (std::size_t c = 0; c < chunk_resident_bytes.size(); ++c) {
            const std::int64_t bytes = std::max<std::int64_t>(0, chunk_resident_bytes[c]);
            if (bytes == 0 || used + bytes > out.budget_bytes) continue;
            out.chunk_resident[c] = 1;
            used += bytes;
        }
    }
    out.resident_bytes = used;
    for (std::size_t c = 0; c < chunk_resident_bytes.size(); ++c) {
        if (out.chunk_resident[c]) {
            ++out.resident_chunks;
        } else {
            out.streamed_read_bytes += std::max<std::int64_t>(
                0, c < chunk_stream_bytes.size() ? chunk_stream_bytes[c]
                                                 : chunk_resident_bytes[c]);
        }
    }
    out.streamed_read_bytes += out.probabilities_bytes - out.resident_probability_bytes;
    return out;
}

namespace {

// The EM files' bytes per (core + halo) row the dry run estimates the residency
// with, before the fits write the files. The streamed sizes are the files
// measured on the 25.1 M crop (`chunk-<id>.mrfg` v5 26.1 B/row, `.mrf` v2 4.06,
// `.nzg` v4 30.4); the resident sizes are what the process holds: the compact
// graph image (the record blocks, the entry words and the weight slots, 37.0
// B/row for the MRF's graph and 39.0 for the noise graph), the core flags (1),
// the MRF input in the E-step's form (12: a gene id and a confidence), and the
// noise cache's distances (8), prior bits (1) and prior floor (8). The
// probabilities are 4 B per MRF cluster per row and 2 B per noise row. The
// streamed files hold the image itself with the weights as table indices, so
// they are smaller than the image but the fit reads them into the same arrays
// (see chunk_graph_cache.h).
constexpr double kEmMrfImageBytesPerRow = 37.0;
constexpr double kEmMrfCoreBytesPerRow = 1.0;
constexpr double kEmMrfInputBytesPerRow = 12.0;
constexpr double kEmMrfGraphFileBytesPerRow = 26.1;
constexpr double kEmMrfInputFileBytesPerRow = 4.1;
constexpr double kEmNoiseImageBytesPerRow = 39.0;
constexpr double kEmNoiseOtherBytesPerRow = 18.0;
constexpr double kEmNoiseCacheFileBytesPerRow = 30.4;
constexpr std::int64_t kEmMrfProbabilityBytesPerCluster = 4;
constexpr std::int64_t kEmNoisePosteriorBytesPerRow = 2;

}  // namespace

ChunkEmResidencyPlan chunk_em_residency_plan(const ChunkPlan& plan, int component,
                                             int n_clusters, std::int64_t memory_limit_bytes) {
    ChunkEmResidencyPlan out;
    if (n_clusters < 1) n_clusters = 1;
    std::vector<std::int64_t> mrf_probs;
    std::vector<std::int64_t> mrf_bytes;
    std::vector<std::int64_t> mrf_stream;
    std::vector<std::int64_t> noise_probs;
    std::vector<std::int64_t> noise_bytes;
    std::vector<std::int64_t> noise_stream;
    const std::size_t chunks = plan.chunks.size();
    for (const auto& reserve : {&mrf_probs, &mrf_bytes, &mrf_stream, &noise_probs, &noise_bytes,
                                &noise_stream})
        reserve->reserve(chunks);
    for (const auto& chunk : plan.chunks) {
        if (component != 0 && chunk.component != component) continue;
        const std::int64_t rows = chunk.core_molecules + chunk.halo_molecules;
        out.largest_rows = std::max(out.largest_rows, rows);
        out.total_rows += rows;
        mrf_probs.push_back(rows * n_clusters * kEmMrfProbabilityBytesPerCluster);
        noise_probs.push_back(rows * kEmNoisePosteriorBytesPerRow);
        mrf_bytes.push_back(static_cast<std::int64_t>(std::llround(
            (kEmMrfImageBytesPerRow + kEmMrfCoreBytesPerRow + kEmMrfInputBytesPerRow) *
            static_cast<double>(rows))));
        mrf_stream.push_back(static_cast<std::int64_t>(std::llround(
            (kEmMrfGraphFileBytesPerRow + kEmMrfInputFileBytesPerRow) *
            static_cast<double>(rows))));
        noise_bytes.push_back(static_cast<std::int64_t>(std::llround(
            (kEmNoiseImageBytesPerRow + kEmNoiseOtherBytesPerRow) *
            static_cast<double>(rows))));
        noise_stream.push_back(static_cast<std::int64_t>(std::llround(
            kEmNoiseCacheFileBytesPerRow * static_cast<double>(rows))));
    }
    out.mrf = plan_chunk_em_residency(memory_limit_bytes,
                                      chunk_em_stream_model("EM streamed chunk (MRF)"),
                                      out.largest_rows, mrf_probs, mrf_bytes, mrf_stream);
    out.noise = plan_chunk_em_residency(memory_limit_bytes,
                                        chunk_em_stream_model("EM streamed chunk (noise)"),
                                        out.largest_rows, noise_probs, noise_bytes, noise_stream);
    return out;
}

namespace {

std::string describe_em_residency(const char* loop, const char* stream_stage,
                                  const ChunkEmLoopResidency& r, std::int64_t largest_rows,
                                  const char* probabilities_name, bool writes) {
    const ChunkEmStreamModel& stream = chunk_em_stream_model(stream_stage);
    std::ostringstream out;
    const std::size_t chunks = r.chunk_resident.size();
    const std::size_t prob_chunks = r.probabilities_resident.size();
    const std::int64_t probs = r.probabilities_bytes;
    out << loop << ": budget " << format_bytes(static_cast<double>(r.budget_bytes))
        << " (limit - 0.5 GiB - one streamed chunk: "
        << static_cast<int>(std::llround(stream.bytes_per_row)) << " B/row x "
        << format_count(largest_rows) << " = "
        << format_bytes(static_cast<double>(r.streamed_bytes)) << "); " << probabilities_name
        << ' ' << r.resident_probability_chunks << " of " << prob_chunks << " chunk(s) in memory ("
        << format_bytes(static_cast<double>(r.resident_probability_bytes)) << " of "
        << format_bytes(static_cast<double>(probs)) << "); " << r.resident_chunks << " of "
        << chunks << " chunk(s)' data resident ("
        << format_bytes(static_cast<double>(r.resident_bytes -
                                            r.resident_probability_bytes))
        << "); " << format_bytes(static_cast<double>(r.streamed_read_bytes)) << " read"
        << (writes ? " and written" : "") << " per iteration.";
    return out.str();
}

}  // namespace

std::vector<std::string> format_chunk_em_residency(const ChunkPlan& plan, int n_clusters,
                                                   std::int64_t memory_limit_bytes) {
    std::vector<std::string> lines;
    if (memory_limit_bytes <= 0 || plan.chunks.empty()) return lines;
    std::vector<int> components;
    for (const auto& chunk : plan.chunks) {
        if (std::find(components.begin(), components.end(), chunk.component) == components.end())
            components.push_back(chunk.component);
    }
    std::sort(components.begin(), components.end());
    lines.push_back(
        "EM residency (the limit - 0.5 GiB - one streamed chunk budget fills, in order: MRF "
        "probabilities, MRF graphs and inputs, noise posteriors, `.nzg` caches):");
    for (int component : components) {
        const ChunkEmResidencyPlan residency =
            chunk_em_residency_plan(plan, component, n_clusters, memory_limit_bytes);
        if (!residency.mrf.planned) continue;
        const std::string prefix = components.size() > 1
            ? "piece " + std::to_string(component) + ", "
            : std::string();
        lines.push_back("  " + prefix +
                        describe_em_residency("MRF fit", "EM streamed chunk (MRF)",
                                              residency.mrf, residency.largest_rows,
                                              "probabilities", /*writes=*/true));
        lines.push_back("  " + prefix +
                        describe_em_residency("noise fit", "EM streamed chunk (noise)",
                                              residency.noise, residency.largest_rows,
                                              "posteriors", /*writes=*/false));
    }
    return lines;
}

const ChunkStageModel& chunk_peak_stage(std::int64_t rows, std::int64_t cells, int dims,
                                        std::int64_t n_genes) {
    const ChunkStageModel* top = nullptr;
    for (const auto& stage : kChunkStageModels) {
        const std::int64_t peak = chunk_stage_peak_bytes(stage, rows, cells, dims, n_genes);
        if (peak < 0) continue;
        if (top == nullptr ||
            peak > chunk_stage_peak_bytes(*top, rows, cells, dims, n_genes)) {
            top = &stage;
        }
    }
    if (top == nullptr) throw std::invalid_argument("chunk memory model: no stage for the dims");
    return *top;
}

std::int64_t chunk_peak_bytes(std::int64_t rows, std::int64_t cells, int dims,
                              std::int64_t n_genes) {
    return chunk_stage_peak_bytes(chunk_peak_stage(rows, cells, dims, n_genes), rows, cells, dims,
                                  n_genes);
}

std::int64_t piece_wide_stage_peak_bytes(const PieceWideStageModel& stage, std::int64_t rows,
                                         std::int64_t cells, std::int64_t n_genes) {
    if (rows < 0) rows = 0;
    if (cells < 0) cells = 0;
    if (n_genes < 0) n_genes = 0;
    const double own = stage.base_bytes + stage.bytes_per_row * static_cast<double>(rows) +
                       stage.bytes_per_cell * static_cast<double>(cells);
    // The floor is paid on top of the stage's own work, like the chunk stages'
    // one: it is what the piece already holds when the stage starts (the
    // store's rows, the cells, the polygons written so far), and the raster
    // block is the report's own fixed state.
    const double floor = stage.floor_bytes +
                         stage.bytes_per_gene_squared * static_cast<double>(n_genes) *
                             static_cast<double>(n_genes);
    return static_cast<std::int64_t>(std::llround(floor + stage.raster_bytes + own));
}

const PieceWideStageModel& piece_wide_stage_model(const std::string& stage) {
    for (const auto& model : kPieceWideStageModels) {
        if (stage == model.stage) return model;
    }
    throw std::invalid_argument("chunk memory model: no piece-wide stage '" + stage + "'");
}

std::int64_t report_sample_row_budget(double memory_limit_bytes, std::int64_t cells,
                                      std::int64_t n_genes) {
    const PieceWideStageModel& report = piece_wide_stage_model("report");
    if (cells < 0) cells = 0;
    if (n_genes < 0) n_genes = 0;
    // The fixed part: the floor (never below the stage's own base) plus the
    // raster block, both paid whatever the sample size.
    const double fixed = std::max(report.floor_bytes,
                                  std::max(report.bytes_per_gene_squared *
                                               static_cast<double>(n_genes) *
                                               static_cast<double>(n_genes),
                                           report.base_bytes)) +
                         report.raster_bytes;
    const double room = memory_limit_bytes - fixed -
                        report.bytes_per_cell * static_cast<double>(cells);
    // The fixed block and the cells alone may already be over the limit: then
    // no sample size fits and the caller must report the smallest sample (the
    // run's own estimate warns).
    if (!(room >= report.bytes_per_row)) return -1;
    return static_cast<std::int64_t>(std::floor(room / report.bytes_per_row));
}

double chunk_stage_fixed_bytes(const ChunkStageModel& stage, std::int64_t n_genes) {
    if (n_genes < 0) n_genes = 0;
    return stage.floor_bytes +
           stage.bytes_per_gene_squared * static_cast<double>(n_genes) *
               static_cast<double>(n_genes) +
           stage.base_bytes;
}

std::int64_t chunk_row_cap(double memory_limit_bytes, double cells_per_row, int dims,
                           std::int64_t n_genes) {
    if (!(cells_per_row >= 0) || !std::isfinite(cells_per_row)) cells_per_row = 0.0;
    if (n_genes < 0) n_genes = 0;
    double rows = std::numeric_limits<double>::infinity();
    for (const auto& stage : kChunkStageModels) {
        if (stage.dims != 0 && dims != 0 && stage.dims != dims) continue;
        const double fixed = chunk_stage_fixed_bytes(stage, n_genes);
        const double per_row = stage.bytes_per_row + stage.bytes_per_cell * cells_per_row;
        // The fixed part and one row do not fit: no chunk does.
        if (!(memory_limit_bytes > fixed + per_row)) return 0;
        rows = std::min(rows, (memory_limit_bytes - fixed) / per_row);
    }
    if (!std::isfinite(rows)) return 0;
    std::int64_t cap = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor(rows)));
    // The planner rounds a chunk's cells up (`ceil(cells_per_row x rows)`), so
    // the cap is checked against that rounded count and lowered while a stage's
    // peak is above the limit (one or two steps at most).
    const auto peak_at = [&](std::int64_t r) {
        const double cells = std::ceil(cells_per_row * static_cast<double>(r));
        double peak = 0;
        for (const auto& stage : kChunkStageModels) {
            if (stage.dims != 0 && dims != 0 && stage.dims != dims) continue;
            peak = std::max(peak, static_cast<double>(chunk_stage_peak_bytes(stage, r,
                                     static_cast<std::int64_t>(cells), dims, n_genes)));
        }
        return peak;
    };
    for (int step = 0; step < 1024 && cap >= 1 && peak_at(cap) > memory_limit_bytes; ++step) {
        --cap;
    }
    return cap >= 1 && peak_at(cap) <= memory_limit_bytes ? cap : 0;
}

std::int64_t chunk_core_cap(double memory_limit_bytes, double halo_reserve,
                            double cells_per_row, int dims, std::int64_t n_genes) {
    if (!(halo_reserve >= 0) || !std::isfinite(halo_reserve)) {
        halo_reserve = kChunkHaloReserve;
    }
    const double rows = static_cast<double>(
        chunk_row_cap(memory_limit_bytes, cells_per_row, dims, n_genes));
    return std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::floor(rows / (1.0 + halo_reserve))));
}

ChunkMinMemoryLimit chunk_min_memory_limit(std::int64_t min_rows, double cells_per_row,
                                           int dims, std::int64_t n_genes) {
    if (min_rows < 1) min_rows = 1;
    if (!(cells_per_row >= 0) || !std::isfinite(cells_per_row)) cells_per_row = 0.0;
    ChunkMinMemoryLimit out;
    out.rows = min_rows;
    out.cells_per_row = cells_per_row;
    const std::int64_t cells = static_cast<std::int64_t>(
        std::ceil(cells_per_row * static_cast<double>(min_rows)));
    for (const auto& stage : kChunkStageModels) {
        if (stage.dims != 0 && dims != 0 && stage.dims != dims) continue;
        const double fixed = chunk_stage_fixed_bytes(stage, n_genes);
        const std::int64_t need = static_cast<std::int64_t>(std::ceil(
            fixed + stage.bytes_per_row * static_cast<double>(min_rows) +
            stage.bytes_per_cell * static_cast<double>(cells)));
        if (out.stage == nullptr || need > out.bytes) {
            out.bytes = need;
            out.fixed_bytes = fixed;
            out.stage = &stage;
        }
    }
    return out;
}

void predict_chunk_peaks(ChunkPlan& plan, int n_genes, int n_dims, int n_threads,
                         bool ncv_colors, bool plot, const SegmentationOptions& seg_opts,
                         double cells_per_row) {
    (void)n_threads;
    (void)ncv_colors;
    (void)plot;
    (void)seg_opts;
    if (!(cells_per_row >= 0) || !std::isfinite(cells_per_row)) cells_per_row = 0.0;
    for (auto& chunk : plan.chunks) {
        const std::int64_t rows = std::max<std::int64_t>(
            1, chunk.core_molecules + chunk.halo_molecules);
        chunk.predicted_cells_init = static_cast<std::int64_t>(
            std::ceil(cells_per_row * static_cast<double>(rows)));
        const ChunkStageModel& binding =
            chunk_peak_stage(rows, chunk.predicted_cells_init, n_dims, n_genes);
        chunk.predicted_binding_stage = binding.stage;
        chunk.predicted_peak_bytes = chunk_stage_peak_bytes(
            binding, rows, chunk.predicted_cells_init, n_dims, n_genes);
    }
}

// ============================================================================
// Store presence
// ============================================================================

bool is_chunk_store(const std::string& dir) {
    std::error_code ec;
    const fs::path marker = fs::path(dir) / "chunks.json";
    return fs::is_regular_file(marker, ec);
}



// ============================================================================
// Component tables of a chunked run
// ============================================================================

namespace {

bool path_is_parquet(const std::string& path) {
    const auto dot = path.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string ext = path.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == "parquet" || ext == "pq";
}

bool path_is_csv(const std::string& path) {
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.size() >= 4 &&
        (lower.compare(lower.size() - 4, 4, ".csv") == 0 ||
         lower.compare(lower.size() - 4, 4, ".tsv") == 0 ||
         (lower.size() >= 7 && lower.compare(lower.size() - 7, 7, ".csv.gz") == 0));
}

/// One prior label's accumulator during the table pass: the coordinate sums
/// of its stored rows (the scale estimate and the centroid), their bounding box,
/// and the plan-grid bins they occupy (a compact inline list; the cells that matter
/// span at most a few 16-unit bins).
struct CellBinCount {
    std::int32_t bin = 0;
    std::int32_t count = 0;
};

struct LabelSum {
    std::int64_t n = 0;      ///< stored rows of the label (kept genes)
    double gx = 0, gy = 0, gz = 0;  ///< coordinate sums of those rows
    double geom_x_min = std::numeric_limits<double>::infinity();
    double geom_x_max = -std::numeric_limits<double>::infinity();
    double geom_y_min = std::numeric_limits<double>::infinity();
    double geom_y_max = -std::numeric_limits<double>::infinity();
    std::array<CellBinCount, 20> bins{};
    std::uint8_t n_bins = 0;
    bool bin_overflow = false;

    /// One stored row; `bin` < 0 keeps no bin list (the scale estimate alone).
    void note(double px, double py, double pz, std::int32_t bin) {
        ++n;
        gx += px; gy += py; gz += pz;
        geom_x_min = std::min(geom_x_min, px); geom_x_max = std::max(geom_x_max, px);
        geom_y_min = std::min(geom_y_min, py); geom_y_max = std::max(geom_y_max, py);
        if (bin < 0) return;
        for (std::uint8_t i = 0; i < n_bins; ++i) {
            if (bins[i].bin == bin) { ++bins[i].count; return; }
        }
        if (n_bins < bins.size()) {
            bins[n_bins++] = CellBinCount{bin, 1};
        } else {
            bin_overflow = true;
        }
    }
};

struct ComponentAcc {
    bool active = false;
    std::vector<std::int64_t> genes;  ///< by table gene index (kept genes only)
    std::unordered_map<std::string, std::int64_t> prior_counts;
    std::unordered_map<std::uint64_t, std::int64_t> prior_id_counts;
    std::unordered_map<std::string, LabelSum> prior_sums;
    std::unordered_map<std::uint64_t, LabelSum> prior_id_sums;
    std::int64_t unassigned_prior_rows = 0;
    bool saw_z = false;
    double first_z = 0;
    bool z_varies = false;
    void note_z(double z) {
        if (!saw_z) { saw_z = true; first_z = z; }
        else if (z != first_z) z_varies = true;
    }
};

/// The label of a scanned row's prior, when the row has one.
bool prior_label(const TableRow& row, const PriorInputOptions& prior, std::string& name,
                 std::uint64_t& key, bool& by_id) {
    by_id = false;
    if (row.has_prior_id) {
        if (row.prior_id == std::numeric_limits<std::uint64_t>::max()) return false;
        name = atera_cell_label(row.prior_id);
        key = row.prior_id;
        by_id = true;
        return !is_unassigned_prior_value(name, prior.unassigned_label);
    }
    if (!row.has_prior) return false;
    name.assign(row.prior);
    return !is_unassigned_prior_value(name, prior.unassigned_label);
}

/// Median and normalised MAD of half the nearest-centre distance, the rule of
/// estimate_scale_from_assignment, on segment centroids gathered in a pass.
std::pair<double, double> scale_from_centres(const std::vector<std::array<double, 3>>& centres,
                                             int n_dims) {
    if (centres.size() < 3) return {-1.0, -1.0};
    const int n = static_cast<int>(centres.size());
    Eigen::MatrixXd mat(n_dims, n);
    for (int i = 0; i < n; ++i) {
        mat(0, i) = centres[static_cast<std::size_t>(i)][0];
        mat(1, i) = centres[static_cast<std::size_t>(i)][1];
        if (n_dims >= 3) mat(2, i) = centres[static_cast<std::size_t>(i)][2];
    }
    const auto knn = knn_parallel(mat, mat, std::min(8, n), true);
    std::vector<double> radii(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int nn = (knn.idx_row(i)[0] == i) ? 1 : 0;
        radii[static_cast<std::size_t>(i)] = knn.dist_row(i)[nn] / 2.0;
    }
    std::sort(radii.begin(), radii.end());
    const double median = n % 2 == 0 ? 0.5 * (radii[static_cast<std::size_t>(n / 2 - 1)] +
                                              radii[static_cast<std::size_t>(n / 2)])
                                     : radii[static_cast<std::size_t>(n / 2)];
    std::vector<double> deviations(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        deviations[static_cast<std::size_t>(i)] =
            std::abs(radii[static_cast<std::size_t>(i)] - median);
    }
    std::sort(deviations.begin(), deviations.end());
    const double mad = n % 2 == 0
        ? 0.5 * (deviations[static_cast<std::size_t>(n / 2 - 1)] +
                 deviations[static_cast<std::size_t>(n / 2)])
        : deviations[static_cast<std::size_t>(n / 2)];
    return {median, 1.4826 * mad};
}

} // namespace

ChunkPriorCount chunk_prior_count_rule(const std::string& path,
                                       const PriorInputOptions& prior) {
    if (prior.type != PriorInputType::Column || prior.column_name.empty()) {
        return ChunkPriorCount::AllStaticRows;
    }
    return path_is_csv(path) ? ChunkPriorCount::AllStaticRows : ChunkPriorCount::KeptGenes;
}

ChunkTableResult scan_chunk_tables(const ChunkScanSpec& spec) {
    ChunkTableResult result;
    const int max_component = spec.components.n_components;
    std::vector<ComponentAcc> acc(static_cast<std::size_t>(max_component) + 1);
    for (int c : spec.chunked_components) {
        if (c <= 0 || c > max_component) continue;
        acc[static_cast<std::size_t>(c)].active = true;
    }
    const auto excluded = gene_exclusion_predicate(spec.molecules.exclude_genes);
    MoleculeTable input(spec.input, spec.molecules);
    const bool prior_column = spec.prior.type == PriorInputType::Column && !spec.prior.column_name.empty();
    if (prior_column && !input.is_atera() && !input.has_column(spec.prior.column_name)) {
        throw std::runtime_error("chunk tables: prior column '" + spec.prior.column_name +
                                 "' not found in '" + spec.input + "'");
    }
    const bool want_scale = spec.estimate_scale_from_prior && prior_column;
    const bool need_prior_cells = spec.need_prior_cells && prior_column;
    if (need_prior_cells && spec.plan_grid == nullptr) {
        throw std::invalid_argument(
            "chunk tables: prior-cell geometry needs the plan grid (ChunkScanSpec::plan_grid)");
    }
    const bool need_prior = (spec.need_prior_counts || want_scale || need_prior_cells) &&
                            prior_column;
    const ChunkPriorCount rule = chunk_prior_count_rule(spec.input, spec.prior);
    const bool defer_prior = need_prior && rule == ChunkPriorCount::KeptGenes &&
                             spec.molecules.min_molecules_per_gene > 1;

    ScanColumns scan_cols;
    scan_cols.prior = prior_column;
    scan_cols.prior_column = spec.prior.column_name;
    scan_cols.prior_fov_column = spec.prior.fov_column;
    scan_cols.prior_unassigned_label = spec.prior.unassigned_label;
    // The optional columns are read only to apply the #189 rule (one text
    // value makes the whole column absent) before the store pass; Atera's ids
    // are always numbers.
    scan_cols.transcript_id = !input.is_atera();
    scan_cols.confidence = true;
    scan_cols.cluster = true;
    scan_cols.census = true;
    const bool has_z = input.has_z();
    // Excluded genes by table gene index (-1: not decided yet).
    std::vector<signed char> gene_excluded;
    auto is_excluded = [&](int gene) {
        const auto g = static_cast<std::size_t>(gene);
        if (g >= gene_excluded.size()) gene_excluded.resize(g + 1, -1);
        if (gene_excluded[g] < 0) gene_excluded[g] = excluded(input.gene_names()[g]) ? 1 : 0;
        return gene_excluded[g] == 1;
    };
    auto add_prior = [&](ComponentAcc& a, const std::string& name, std::uint64_t key,
                         bool by_id) {
        if (by_id) ++a.prior_id_counts[key];
        else ++a.prior_counts[name];
    };
    // The per-label sums of the first pass over the stored rows: the scale
    // estimate's centroids and, with `need_prior_cells`, the geometry. Rows of
    // excluded genes are not stored and never counted; a row whose gene
    // --min-molecules-per-gene drops is counted only until the rescan below.
    auto add_centroid = [&](ComponentAcc& a, const TableRow& row, const std::string& name,
                            std::uint64_t key, bool by_id) {
        if (!want_scale && !need_prior_cells) return;
        LabelSum& sum = by_id ? a.prior_id_sums[key] : a.prior_sums[name];
        std::int64_t bin = -1;
        if (need_prior_cells) {
            bin = spec.plan_grid->index_of(row.x, row.y);
            if (bin < 0) return;
        }
        sum.note(row.x, row.y, row.z, static_cast<std::int32_t>(bin));
    };

    result.n_rows = 0;
    result.passes = 1;
    std::string name;
    input.for_each_row(scan_cols, [&](const TableRow& row) {
        const int c = spec.components.component_of(row.x, row.y);
        if (c <= 0 || c > max_component || !acc[static_cast<std::size_t>(c)].active) return;
        ComponentAcc& a = acc[static_cast<std::size_t>(c)];
        const bool keep_gene = !is_excluded(row.gene);
        if (keep_gene) {
            const auto g = static_cast<std::size_t>(row.gene);
            if (g >= a.genes.size()) a.genes.resize(g + 1, 0);
            ++a.genes[g];
        }
        if (has_z) a.note_z(row.z);
        if (!need_prior && !need_prior_cells) return;
        std::uint64_t key = 0;
        bool by_id = false;
        if (!prior_label(row, spec.prior, name, key, by_id)) {
            if (need_prior_cells && (row.has_prior || row.has_prior_id)) {
                ++a.unassigned_prior_rows;
            }
            return;
        }
        // The kept-gene rule's counts are exact only when every counted gene
        // survives the gene table (then the second scan selects exactly these
        // rows); otherwise the rescan recounts them.
        if (need_prior && (rule == ChunkPriorCount::AllStaticRows || keep_gene)) {
            add_prior(a, name, key, by_id);
        }
        if (keep_gene) add_centroid(a, row, name, key, by_id);
    });
    input.check_input(false);  // the store pass reports the dropped rows
    result.n_rows = input.n_rows();

    // Gene tables of the chunked components: the monolith loader's gene list
    // after --exclude-genes and --min-molecules-per-gene.
    const std::int64_t min_genes = std::max<std::int64_t>(1, spec.molecules.min_molecules_per_gene);
    for (int c = 0; c <= max_component; ++c) {
        ComponentAcc& a = acc[static_cast<std::size_t>(c)];
        if (!a.active) continue;
        ChunkComponentTable table;
        table.component = c;
        std::vector<std::pair<std::string, std::int64_t>> genes;
        for (std::size_t g = 0; g < a.genes.size(); ++g) {
            if (a.genes[g] > 0 && a.genes[g] >= min_genes) genes.emplace_back(input.gene_names()[g], a.genes[g]);
        }
        std::sort(genes.begin(), genes.end(),
                  [](const auto& l, const auto& r) { return l.first < r.first; });
        table.gene_names.reserve(genes.size());
        table.gene_counts.reserve(genes.size());
        for (const auto& [name, count] : genes) {
            table.gene_names.push_back(name);
            table.gene_counts.push_back(count);
        }
        table.has_prior_column = prior_column;
        result.components.push_back(std::move(table));
    }

    // A second pass is needed only when --min-molecules-per-gene drops rows:
    // the kept-gene prior rule then counts only the stored rows, and the scale
    // estimate and the prior-cell geometry are those of the stored rows.
    // Without a drop the first pass already saw exactly the stored rows, so the
    // tables (and the twenty-minute input pass) are complete.
    bool genes_dropped = false;
    for (int c = 0; c <= max_component; ++c) {
        const ComponentAcc& a = acc[static_cast<std::size_t>(c)];
        if (!a.active) continue;
        for (const std::int64_t count : a.genes) {
            if (count > 0 && count < min_genes) {
                genes_dropped = true;
                break;
            }
        }
        if (genes_dropped) break;
    }
    if ((defer_prior || need_prior_cells || want_scale) && genes_dropped) {
        result.passes = 2;
        // Discard what the first pass counted under the wider row set; the
        // scan below recomputes it in the same (input) order.
        for (auto& a : acc) {
            if (defer_prior) {
                a.prior_counts.clear();
                a.prior_id_counts.clear();
            }
            a.unassigned_prior_rows = 0;
            if (need_prior_cells || want_scale) {
                for (auto& [name, sum] : a.prior_sums) sum = LabelSum{};
                for (auto& [key, sum] : a.prior_id_sums) sum = LabelSum{};
            }
        }
        // The genes each piece keeps, by table gene index: those its table
        // lists (counted and above --min-molecules-per-gene).
        const std::int64_t n_table_genes = static_cast<std::int64_t>(input.gene_names().size());
        std::vector<std::vector<char>> kept_genes(static_cast<std::size_t>(max_component) + 1);
        for (int c = 0; c <= max_component; ++c) {
            const ComponentAcc& a = acc[static_cast<std::size_t>(c)];
            if (!a.active) continue;
            auto& kept = kept_genes[static_cast<std::size_t>(c)];
            kept.assign(static_cast<std::size_t>(n_table_genes), 0);
            for (std::size_t g = 0; g < a.genes.size(); ++g) kept[g] = a.genes[g] >= min_genes ? 1 : 0;
        }
        // The optional columns were decided by the first pass.
        scan_cols.transcript_id = scan_cols.confidence = scan_cols.cluster = false;
        input.for_each_row(scan_cols, [&](const TableRow& row) {
            const int c = spec.components.component_of(row.x, row.y);
            if (c <= 0 || c > max_component || !acc[static_cast<std::size_t>(c)].active) return;
            const auto& kept = kept_genes[static_cast<std::size_t>(c)];
            const auto g = static_cast<std::size_t>(row.gene);
            if (g >= kept.size() || !kept[g]) return;
            ComponentAcc& a = acc[static_cast<std::size_t>(c)];
            std::uint64_t key = 0;
            bool by_id = false;
            if (!prior_label(row, spec.prior, name, key, by_id)) {
                if (need_prior_cells && (row.has_prior || row.has_prior_id)) {
                    ++a.unassigned_prior_rows;
                }
                return;
            }
            if (defer_prior) add_prior(a, name, key, by_id);
            add_centroid(a, row, name, key, by_id);
        });
    }

    // Prior tables and the scale estimate.
    for (auto& table : result.components) {
        ComponentAcc& a = acc[static_cast<std::size_t>(table.component)];
        table.prior_names.clear();
        table.prior_keys.clear();
        table.prior_counts.clear();
        table.prior_ids.clear();
        std::vector<std::pair<std::string, std::int64_t>> labels;
        std::vector<std::uint64_t> keys;
        if (!a.prior_id_counts.empty()) {
            for (const auto& [key, count] : a.prior_id_counts) {
                labels.emplace_back(atera_cell_label(key), count);
                keys.push_back(key);
            }
            std::vector<std::size_t> order(labels.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(),
                      [&](std::size_t l, std::size_t r) { return labels[l].first < labels[r].first; });
            std::vector<std::pair<std::string, std::int64_t>> sorted;
            std::vector<std::uint64_t> sorted_keys;
            sorted.reserve(labels.size());
            sorted_keys.reserve(keys.size());
            for (std::size_t i : order) { sorted.push_back(labels[i]); sorted_keys.push_back(keys[i]); }
            labels = std::move(sorted);
            keys = std::move(sorted_keys);
        } else {
            for (const auto& [name, count] : a.prior_counts) labels.emplace_back(name, count);
            std::sort(labels.begin(), labels.end(),
                      [](const auto& l, const auto& r) { return l.first < r.first; });
        }
        table.prior_names.reserve(labels.size());
        table.prior_counts.reserve(labels.size());
        table.prior_keys = keys;
        table.prior_ids.reserve(labels.size());
        for (std::size_t i = 0; i < labels.size(); ++i) {
            table.prior_names.push_back(labels[i].first);
            table.prior_counts.push_back(labels[i].second);
            table.prior_ids.push_back(
                labels[i].second >= spec.min_molecules_per_segment ? static_cast<int>(i) + 1 : 0);
        }
        if (need_prior_cells) {
            ChunkPriorGeometry& g = table.prior_geometry;
            g.cx.resize(labels.size(), 0.0);
            g.cy.resize(labels.size(), 0.0);
            g.x_min.resize(labels.size(), 0.0);
            g.x_max.resize(labels.size(), 0.0);
            g.y_min.resize(labels.size(), 0.0);
            g.y_max.resize(labels.size(), 0.0);
            g.molecules.resize(labels.size(), 0);
            g.bin_overflow.assign(labels.size(), 0);
            g.bin_offsets.assign(labels.size() + 1, 0);
            for (std::size_t i = 0; i < labels.size(); ++i) {
                const LabelSum* cell = nullptr;
                if (!table.prior_keys.empty()) {
                    const auto it = a.prior_id_sums.find(table.prior_keys[i]);
                    if (it != a.prior_id_sums.end()) cell = &it->second;
                } else {
                    const auto it = a.prior_sums.find(table.prior_names[i]);
                    if (it != a.prior_sums.end()) cell = &it->second;
                }
                g.bin_offsets[i] = static_cast<std::int64_t>(g.bins.size());
                if (cell == nullptr) continue;
                if (cell->n > 0) {
                    const double inv = 1.0 / static_cast<double>(cell->n);
                    g.cx[i] = cell->gx * inv;
                    g.cy[i] = cell->gy * inv;
                    g.x_min[i] = cell->geom_x_min;
                    g.x_max[i] = cell->geom_x_max;
                    g.y_min[i] = cell->geom_y_min;
                    g.y_max[i] = cell->geom_y_max;
                }
                g.molecules[i] = cell->n;
                g.bin_overflow[i] = cell->bin_overflow ? 1 : 0;
                for (std::uint8_t k = 0; k < cell->n_bins; ++k) {
                    g.bins.push_back(cell->bins[k].bin);
                    g.bin_counts.push_back(cell->bins[k].count);
                }
            }
            g.bin_offsets[labels.size()] = static_cast<std::int64_t>(g.bins.size());
            table.prior_geometry_set = true;
            result.unassigned_prior_rows += a.unassigned_prior_rows;
        }

        if (want_scale) {
            std::vector<std::array<double, 3>> centres;
            for (std::size_t i = 0; i < table.prior_names.size(); ++i) {
                if (table.prior_ids[i] <= 0) continue;
                const LabelSum* sum = nullptr;
                if (!table.prior_keys.empty()) {
                    const auto it = a.prior_id_sums.find(table.prior_keys[i]);
                    if (it != a.prior_id_sums.end()) sum = &it->second;
                } else {
                    const auto it = a.prior_sums.find(table.prior_names[i]);
                    if (it != a.prior_sums.end()) sum = &it->second;
                }
                // The monolith's estimate: the centroid of the label's stored
                // rows, for the labels with enough of them.
                if (sum == nullptr || sum->n < spec.min_molecules_per_cell) continue;
                const double n = static_cast<double>(sum->n);
                centres.push_back({sum->gx / n, sum->gy / n, sum->gz / n});
            }
            const auto [scale, scale_std] = scale_from_centres(centres, 3);
            table.scale = scale;
            table.scale_std = scale_std;
        } else {
            table.scale = spec.table_scale;
        }
    }

    result.input_has_z = false;
    for (const auto& a : acc) result.input_has_z = result.input_has_z || a.saw_z;
    result.input_has_transcript_id = input.numeric(OptionalColumn::TranscriptId);
    result.input_has_confidence = input.numeric(OptionalColumn::Confidence);
    result.input_has_cluster = input.numeric(OptionalColumn::Cluster);
    return result;
}

/// The prior cells of the chunked pieces from the table geometry, with the
/// labels that appear in more than one tissue piece marked ineligible. The
/// `prior_index` of every cell is its index in the component table's
/// `prior_names`, which is how the store finds the snapped chunk of a row.
ChunkPriorInput collect_chunk_prior_cells(std::vector<ChunkComponentTable>& tables,
                                          std::int64_t unassigned_rows) {
    struct Ref {
        std::size_t table = 0;
        std::size_t index = 0;
    };
    std::unordered_map<std::string, Ref> first;
    for (std::size_t ti = 0; ti < tables.size(); ++ti) {
        ChunkComponentTable& table = tables[ti];
        const bool by_id = !table.prior_keys.empty();
        table.prior_crosses_pieces.assign(table.prior_names.size(), 0);
        for (std::size_t i = 0; i < table.prior_names.size(); ++i) {
            const std::string key =
                (by_id ? "i:" : "s:") + table.prior_names[i];
            const auto [it, inserted] = first.emplace(key, Ref{ti, i});
            if (inserted) continue;
            ChunkComponentTable& other = tables[it->second.table];
            if (other.component == table.component) continue;
            other.prior_crosses_pieces[it->second.index] = 1;
            table.prior_crosses_pieces[i] = 1;
        }
    }
    ChunkPriorInput out;
    out.unassigned_molecules = unassigned_rows;
    for (const auto& table : tables) {
        if (!table.prior_geometry_set) continue;
        const ChunkPriorGeometry& g = table.prior_geometry;
        for (std::size_t i = 0; i < table.prior_names.size(); ++i) {
            ChunkPriorCell cell;
            cell.component = table.component;
            cell.prior_index = static_cast<int>(i);
            cell.molecules = g.molecules[i];
            cell.cx = g.cx[i];
            cell.cy = g.cy[i];
            cell.x_min = g.x_min[i];
            cell.x_max = g.x_max[i];
            cell.y_min = g.y_min[i];
            cell.y_max = g.y_max[i];
            cell.crosses_pieces = i < table.prior_crosses_pieces.size() &&
                                  table.prior_crosses_pieces[i] != 0;
            cell.bin_overflow = i < g.bin_overflow.size() && g.bin_overflow[i] != 0;
            cell.bin_begin = static_cast<std::int64_t>(out.bins.size());
            if (!g.bin_offsets.empty()) {
                for (std::int64_t b = g.bin_offsets[i]; b < g.bin_offsets[i + 1]; ++b) {
                    out.bins.push_back(g.bins[static_cast<std::size_t>(b)]);
                    out.bin_counts.push_back(g.bin_counts[static_cast<std::size_t>(b)]);
                }
            }
            cell.bin_end = static_cast<std::int64_t>(out.bins.size());
            out.cells.push_back(cell);
        }
    }
    return out;
}

// ============================================================================
// Chunk store
// ============================================================================

namespace {

constexpr char kChunkMagic[12] = "BAYSORCHUNK";
constexpr std::int64_t kChunkHeaderBytes = 128;

const ChunkComponentTable* find_table(const std::vector<ChunkComponentTable>& tables, int c) {
    for (const auto& t : tables) if (t.component == c) return &t;
    return nullptr;
}

void append_bytes(std::vector<char>& out, const void* data, std::size_t n) {
    const char* p = static_cast<const char*>(data);
    out.insert(out.end(), p, p + n);
}

template <class T>
void append_value(std::vector<char>& out, const T& value) {
    append_bytes(out, &value, sizeof(T));
}

std::int64_t record_bytes_of(int flags, bool has_z) {
    std::int64_t n = 2 * 8;  // x, y
    if (has_z) n += 8;
    n += 4;  // gene
    if (flags & kChunkHasPrior) n += 4;
    n += 8;  // input row
    n += 1;  // core/halo
    if (flags & kChunkHasTranscriptId) n += 8;
    if (flags & kChunkHasConfidence) n += 8;
    if (flags & kChunkHasCluster) n += 4;
    return n;
}

struct OutChunk {
    std::ofstream file;
    std::vector<char> buffer;
    /// The gene side file `chunk-<id>.gene`, flushed with the records.
    std::ofstream gene_file;
    std::vector<std::int32_t> gene_buffer;
    std::int64_t buffered = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
};

void write_header(OutChunk& out, const ChunkFileHeader& h) {
    std::array<char, kChunkHeaderBytes> bytes{};
    std::memcpy(bytes.data(), kChunkMagic, sizeof(kChunkMagic));
    std::size_t off = sizeof(kChunkMagic);
    auto put = [&](const void* p, std::size_t n) {
        std::memcpy(bytes.data() + off, p, n);
        off += n;
    };
    put(&h.version, sizeof(h.version));
    put(&h.record_bytes, sizeof(h.record_bytes));
    put(&h.component, sizeof(h.component));
    put(&h.chunk_id, sizeof(h.chunk_id));
    put(&h.local_id, sizeof(h.local_id));
    put(&h.flags, sizeof(h.flags));
    put(&h.n_rows, sizeof(h.n_rows));
    put(&h.n_core, sizeof(h.n_core));
    put(&h.n_input_rows, sizeof(h.n_input_rows));
    out.file.seekp(0);
    out.file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.file.flush();
}

ChunkFileHeader read_header(std::ifstream& in) {
    std::array<char, kChunkHeaderBytes> bytes{};
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in || std::memcmp(bytes.data(), kChunkMagic, sizeof(kChunkMagic)) != 0) {
        throw std::runtime_error("chunk store: bad file header (not a chunk file)");
    }
    ChunkFileHeader h;
    std::size_t off = sizeof(kChunkMagic);
    auto get = [&](void* p, std::size_t n) {
        std::memcpy(p, bytes.data() + off, n);
        off += n;
    };
    get(&h.version, sizeof(h.version));
    get(&h.record_bytes, sizeof(h.record_bytes));
    get(&h.component, sizeof(h.component));
    get(&h.chunk_id, sizeof(h.chunk_id));
    get(&h.local_id, sizeof(h.local_id));
    get(&h.flags, sizeof(h.flags));
    get(&h.n_rows, sizeof(h.n_rows));
    get(&h.n_core, sizeof(h.n_core));
    get(&h.n_input_rows, sizeof(h.n_input_rows));
    if (h.version != 1 || h.record_bytes <= 0 || h.n_rows < 0 || h.n_core < 0 ||
        h.n_core > h.n_rows) {
        throw std::runtime_error("chunk store: invalid file header");
    }
    return h;
}

std::string chunk_file_name(int id) { return "chunk-" + std::to_string(id) + ".mol"; }

} // namespace

const char kChunkGeneMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'G', 'E',
                                  'N', 'E', 'S', '\0'};

std::int64_t estimated_scratch_bytes(const ChunkPlan& plan, std::int64_t record_bytes,
                                     bool expected_counts) {
    std::int64_t rows = 0;
    for (const auto& c : plan.chunks) rows += c.core_molecules + c.halo_molecules;
    // The same full estimate the dry run prints (`chunk_scratch_bytes`): the
    // store alone would pass a disk that the fits and the finalisation fill.
    return chunk_scratch_bytes(rows, static_cast<int>(plan.chunks.size()), record_bytes,
                               kScratchEdgesPerRow, expected_counts);
}

std::string chunk_gene_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".gene")).string();
}

void remove_chunk_store(const std::string& dir) {
    std::error_code ec;
    if (!is_chunk_store(dir)) return;
    fs::remove(fs::path(dir) / "chunks.json", ec);
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("chunk-", 0) == 0 &&
            (entry.path().extension() == ".mol" || entry.path().extension() == ".gene")) {
            fs::remove(entry.path(), ec);
        }
    }
}

namespace {

/// The bytes of the regular files in a directory (not its subdirectories).
std::int64_t regular_file_bytes(const std::string& dir) {
    std::error_code ec;
    std::int64_t total = 0;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec)) continue;
        const std::uintmax_t size = entry.file_size(entry_ec);
        if (!entry_ec) total += static_cast<std::int64_t>(size);
    }
    return total;
}

} // namespace

void ensure_scratch_space(const std::string& dir, std::int64_t need_bytes,
                          std::int64_t available_override) {
    // The estimate is the whole run's scratch. On a resume the fits' and the
    // segmentation's files of the earlier attempt are still in the directory
    // and already paid for: only what is missing has to fit.
    need_bytes = std::max<std::int64_t>(0, need_bytes - regular_file_bytes(dir));
    std::int64_t available = available_override;
    if (available < 0) {
        std::error_code ec;
        const fs::space_info space = fs::space(dir, ec);
        if (ec) return;
        available = static_cast<std::int64_t>(space.available);
    }
    if (available < need_bytes) {
        throw std::runtime_error(
            "chunk store: the scratch directory '" + dir + "' has " +
            format_bytes(static_cast<double>(available)) + " free, the run's scratch needs about " +
            format_bytes(static_cast<double>(need_bytes)) + " (--chunk-scratch, --keep-scratch)");
    }
}

namespace {

/// The store pass keeps two files open per chunk (`.mol` and `.gene`). The usual
/// soft limit of open files is 1,024, which a plan above about 500 chunks passes:
/// raise the soft limit to what the pass needs when the hard limit allows it, and
/// stop with the number to set otherwise (instead of "cannot write 'chunk-31.mol'").
void ensure_open_file_capacity(int n_chunks) {
#if defined(__unix__) || defined(__APPLE__)
    const rlim_t need = static_cast<rlim_t>(2 * static_cast<std::int64_t>(n_chunks) + 64);
    struct rlimit limit {};
    if (::getrlimit(RLIMIT_NOFILE, &limit) != 0 || limit.rlim_cur >= need) return;
    const bool hard_ok = limit.rlim_max == RLIM_INFINITY || limit.rlim_max >= need;
    if (hard_ok) {
        limit.rlim_cur = need;
        if (::setrlimit(RLIMIT_NOFILE, &limit) == 0) return;
    }
    throw std::runtime_error(
        "chunk store: the plan has " + std::to_string(n_chunks) + " chunks and the store pass "
        "needs about " + std::to_string(static_cast<std::int64_t>(need)) + " open files, above "
        "the limit of this process; raise it with `ulimit -n " +
        std::to_string(static_cast<std::int64_t>(need)) + "` or plan fewer chunks (a larger "
        "--memory-limit or --chunk-size)");
#else
    (void)n_chunks;
#endif
}

} // namespace

ChunkStoreMeta write_chunk_store(const ChunkPlan& plan, const ChunkScanSpec& spec,
                                 const std::vector<ChunkComponentTable>& tables,
                                 const ChunkTableResult& table_info, const std::string& dir,
                                 std::int64_t buffer_rows, std::int64_t max_buffered_rows) {
    if (plan.chunks.empty()) throw std::invalid_argument("chunk store: the plan has no chunks");
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) throw std::runtime_error("chunk store: cannot create '" + dir + "': " + ec.message());
    remove_chunk_store(dir);

    ChunkStoreMeta meta;
    meta.params = plan.params;
    meta.halo_um = plan.halo_um;
    meta.halo_bins = plan.halo_bins;
    meta.margin_bins = plan.margin_bins;
    meta.has_z_column = table_info.input_has_z;
    meta.prior_stats = plan.prior_stats;
    if (table_info.input_has_z) meta.flags |= kChunkHasZ;
    if (table_info.input_has_transcript_id) meta.flags |= kChunkHasTranscriptId;
    if (table_info.input_has_confidence) meta.flags |= kChunkHasConfidence;
    if (table_info.input_has_cluster) meta.flags |= kChunkHasCluster;
    if (spec.prior.type == PriorInputType::Column && !spec.prior.column_name.empty()) {
        meta.flags |= kChunkHasPrior;
    }
    meta.record_bytes = static_cast<std::int32_t>(record_bytes_of(meta.flags, meta.has_z_column));
    meta.grid.bin_um = plan.grid.bin_um;
    meta.grid.origin_x = plan.grid.origin_x;
    meta.grid.origin_y = plan.grid.origin_y;
    meta.grid.nx = plan.grid.nx;
    meta.grid.ny = plan.grid.ny;
    meta.map = plan.map;

    ensure_scratch_space(dir, estimated_scratch_bytes(plan, meta.record_bytes,
                                                      spec.expected_counts));

    // Gene/prior lookups of every chunked component.
    struct Lookup {
        std::unordered_map<std::string, int> genes;
        /// The piece's gene id of every table gene index (-1: not looked up).
        std::vector<int> gene_of_table;
        std::unordered_map<std::string, int> prior_by_name;
        std::unordered_map<std::uint64_t, int> prior_by_id;
        /// The snapped chunk of every prior label, parallel to prior_names
        /// (0: the label keeps the geometric rule).
        std::vector<std::int32_t> prior_chunk;
        std::unordered_map<std::string, int> prior_index_by_name;
        std::unordered_map<std::uint64_t, int> prior_index_by_id;
        bool has_prior = false;
        bool by_id = false;
        bool is_3d = false;
    };
    std::unordered_map<int, Lookup> lookups;
    for (const auto& t : tables) {
        Lookup l;
        for (std::size_t i = 0; i < t.gene_names.size(); ++i) {
            l.genes.emplace(t.gene_names[i], static_cast<int>(i) + 1);
        }
        l.has_prior = t.has_prior_column;
        l.prior_chunk.assign(t.prior_names.size(), 0);
        if (!t.prior_keys.empty()) {
            l.by_id = true;
            for (std::size_t i = 0; i < t.prior_keys.size(); ++i) {
                l.prior_by_id.emplace(t.prior_keys[i], t.prior_ids[i]);
                l.prior_index_by_id.emplace(t.prior_keys[i], static_cast<int>(i));
            }
        } else {
            for (std::size_t i = 0; i < t.prior_names.size(); ++i) {
                l.prior_by_name.emplace(t.prior_names[i], t.prior_ids[i]);
                l.prior_index_by_name.emplace(t.prior_names[i], static_cast<int>(i));
            }
        }
        for (const auto& r : plan.prior_results) {
            if (r.component != t.component || r.chunk <= 0) continue;
            if (r.prior_index < 0 ||
                static_cast<std::size_t>(r.prior_index) >= l.prior_chunk.size()) {
                continue;
            }
            l.prior_chunk[static_cast<std::size_t>(r.prior_index)] = r.chunk;
        }
        lookups.emplace(t.component, std::move(l));
    }

    std::vector<std::int64_t> component_mass(
        static_cast<std::size_t>(std::max<std::int32_t>(
            plan.grid.component.empty()
                ? 0 : *std::max_element(plan.grid.component.begin(), plan.grid.component.end()),
            0)) + 1, 0);
    for (std::size_t b = 0; b < plan.grid.mass.size(); ++b) {
        const std::int32_t c = plan.grid.component[b];
        if (c > 0) component_mass[static_cast<std::size_t>(c)] += plan.grid.mass[b];
    }
    const int n_chunks = static_cast<int>(plan.chunks.size());
    ensure_open_file_capacity(n_chunks);
    std::vector<OutChunk> out(static_cast<std::size_t>(n_chunks) + 1);
    meta.components.reserve(tables.size());
    for (const auto& t : tables) {
        ChunkStoreComponent c;
        c.id = t.component;
        c.n_molecules = t.n_molecules > 0
            ? t.n_molecules
            : (static_cast<std::size_t>(t.component) < component_mass.size()
                   ? component_mass[static_cast<std::size_t>(t.component)] : 0);
        c.gene_names = t.gene_names;
        c.gene_counts = t.gene_counts;
        c.n_prior_labels = static_cast<std::int64_t>(t.prior_names.size());
        c.scale = t.scale;
        c.scale_std = t.scale_std;
        c.has_prior = t.has_prior_column;
        meta.components.push_back(std::move(c));
    }
    for (int k = 1; k <= n_chunks; ++k) {
        const ChunkInfo& info = plan.chunks[static_cast<std::size_t>(k - 1)];
        OutChunk& o = out[static_cast<std::size_t>(k)];
        o.file.open((fs::path(dir) / chunk_file_name(k)).string(),
                    std::ios::binary | std::ios::trunc);
        if (!o.file) throw std::runtime_error("chunk store: cannot write '" +
                                              (fs::path(dir) / chunk_file_name(k)).string() + "'");
        ChunkFileHeader h;
        h.record_bytes = meta.record_bytes;
        h.component = info.component;
        h.chunk_id = k;
        h.local_id = info.local_id;
        h.flags = meta.flags;
        std::array<char, kChunkHeaderBytes> zeros{};
        o.file.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        o.buffer.reserve(static_cast<std::size_t>(buffer_rows * meta.record_bytes));
        // The gene column next to the store: the count-matrix rebuild reads
        // these 4 B/row instead of the whole record.
        const std::string gene_path = chunk_gene_path(dir, k);
        o.gene_file.open(gene_path, std::ios::binary | std::ios::trunc);
        if (!o.gene_file) {
            throw std::runtime_error("chunk store: cannot write '" + gene_path + "'");
        }
        std::array<char, kChunkGeneHeaderBytes> gene_zeros{};
        o.gene_file.write(gene_zeros.data(), static_cast<std::streamsize>(gene_zeros.size()));
        o.gene_buffer.reserve(static_cast<std::size_t>(buffer_rows));
        ChunkStoreChunk sc;
        sc.id = k;
        sc.component = info.component;
        sc.local_id = info.local_id;
        sc.x_min = info.x_min; sc.x_max = info.x_max;
        sc.y_min = info.y_min; sc.y_max = info.y_max;
        meta.chunks.push_back(sc);
    }

    // z variation per component, to reproduce the loader's z collapse.
    struct ZState { bool saw = false; double first = 0; bool varies = false; };
    std::vector<ZState> kept_z(static_cast<std::size_t>(plan.grid.component.empty()
        ? 0 : *std::max_element(plan.grid.component.begin(), plan.grid.component.end())) + 1);
    std::vector<ZState> static_z(kept_z.size());
    auto note_z = [](ZState& s, double z) {
        if (!s.saw) { s.saw = true; s.first = z; }
        else if (z != s.first) s.varies = true;
    };

    std::int64_t buffered_bytes = 0;
    const std::int64_t buffer_limit = std::max<std::int64_t>(1, buffer_rows) * meta.record_bytes;
    const std::int64_t total_limit = std::max<std::int64_t>(1, max_buffered_rows) * meta.record_bytes;
    auto flush = [&](int k) {
        OutChunk& o = out[static_cast<std::size_t>(k)];
        if (o.buffer.empty()) return;
        o.file.write(o.buffer.data(), static_cast<std::streamsize>(o.buffer.size()));
        o.gene_file.write(reinterpret_cast<const char*>(o.gene_buffer.data()),
                          static_cast<std::streamsize>(o.gene_buffer.size() *
                                                       sizeof(std::int32_t)));
        o.gene_buffer.clear();
        buffered_bytes -= static_cast<std::int64_t>(o.buffer.size());
        o.buffer.clear();
    };
    auto flush_all = [&]() {
        for (int k = 1; k <= n_chunks; ++k) {
            OutChunk& o = out[static_cast<std::size_t>(k)];
            if (o.buffer.empty()) continue;
            o.file.write(o.buffer.data(), static_cast<std::streamsize>(o.buffer.size()));
            o.gene_file.write(reinterpret_cast<const char*>(o.gene_buffer.data()),
                              static_cast<std::streamsize>(o.gene_buffer.size() *
                                                           sizeof(std::int32_t)));
            o.gene_buffer.clear();
            o.buffer.clear();
        }
        buffered_bytes = 0;
    };

    const int max_component = static_cast<int>(kept_z.size()) - 1;
    ScanColumns scan_cols;
    scan_cols.prior = (meta.flags & kChunkHasPrior) != 0;
    scan_cols.prior_column = spec.prior.column_name;
    scan_cols.prior_fov_column = spec.prior.fov_column;
    scan_cols.prior_unassigned_label = spec.prior.unassigned_label;
    scan_cols.transcript_id = table_info.input_has_transcript_id;
    scan_cols.confidence = table_info.input_has_confidence;
    scan_cols.cluster = table_info.input_has_cluster;

    MoleculeTable input(spec.input, spec.molecules);
    std::string prior_name;
    std::int64_t unique_molecules = 0;
    // The exact halo: a chunk is written only when the molecule itself is
    // within halo_um of the chunk's territory or of one of its snapped cells'
    // own boxes.
    const ChunkHaloProbe halo_probe(plan);
    std::vector<int> halo_written;
    std::vector<int> halo_candidates;
    input.for_each_row(scan_cols, [&](const TableRow& row) {
        const int c = spec.components.component_of(row.x, row.y);
        if (c <= 0 || c > max_component) return;
        Lookup* lookup = nullptr;
        const auto lit = lookups.find(c);
        if (lit != lookups.end()) lookup = &lit->second;
        if (!lookup) return;
        note_z(static_z[static_cast<std::size_t>(c)], row.z);
        // A molecule of a gene the piece does not keep is not stored: the
        // density grid counted only kept genes, so its 16-unit bin may hold no
        // molecule of the plan at all (and belong to no chunk). The gene check
        // therefore comes before the chunk lookup.
        const auto table_gene = static_cast<std::size_t>(row.gene);
        if (table_gene >= lookup->gene_of_table.size()) lookup->gene_of_table.resize(table_gene + 1, -1);
        int& cached = lookup->gene_of_table[table_gene];
        if (cached < 0) {
            const auto it = lookup->genes.find(input.gene_names()[table_gene]);
            cached = it != lookup->genes.end() ? it->second : 0;
        }
        const int gene = cached;
        if (gene <= 0) return;
        const std::int64_t bin = plan.grid.index_of(row.x, row.y);
        if (bin < 0) {
            throw std::runtime_error("chunk store: molecule at (" + std::to_string(row.x) + ", " +
                                     std::to_string(row.y) + ") is outside the chunk plan grid");
        }
        const int geometric = plan.map.labels[static_cast<std::size_t>(bin)];
        int prior = 0;
        int prior_index = -1;
        if (lookup->has_prior) {
            if (lookup->by_id) {
                if (row.has_prior_id &&
                    row.prior_id != std::numeric_limits<std::uint64_t>::max()) {
                    const auto it = lookup->prior_by_id.find(row.prior_id);
                    if (it != lookup->prior_by_id.end()) prior = it->second;
                    const auto ix = lookup->prior_index_by_id.find(row.prior_id);
                    if (ix != lookup->prior_index_by_id.end()) prior_index = ix->second;
                }
            } else if (row.has_prior) {
                prior_name.assign(row.prior);
                const auto it = lookup->prior_by_name.find(prior_name);
                if (it != lookup->prior_by_name.end()) prior = it->second;
                const auto ix = lookup->prior_index_by_name.find(prior_name);
                if (ix != lookup->prior_index_by_name.end()) prior_index = ix->second;
            }
        }
        const int snapped = prior_index >= 0 &&
            static_cast<std::size_t>(prior_index) < lookup->prior_chunk.size()
                ? lookup->prior_chunk[static_cast<std::size_t>(prior_index)] : 0;
        const int core = snapped > 0 ? snapped : geometric;
        if (core <= 0) {
            throw std::runtime_error("chunk store: molecule at (" + std::to_string(row.x) + ", " +
                                     std::to_string(row.y) + ") is in no chunk");
        }
        note_z(kept_z[static_cast<std::size_t>(c)], row.z);
        unique_molecules++;
        auto write_row = [&](int chunk_id, bool halo) {
            OutChunk& o = out[static_cast<std::size_t>(chunk_id)];
            if (o.buffered >= buffer_rows || buffered_bytes >= total_limit) {
                if (buffered_bytes >= total_limit) flush_all();
                else flush(chunk_id);
            }
            const std::size_t before = o.buffer.size();
            append_value(o.buffer, row.x);
            append_value(o.buffer, row.y);
            if (meta.has_z_column) append_value(o.buffer, row.z);
            append_value(o.buffer, gene);
            o.gene_buffer.push_back(gene);
            if (meta.flags & kChunkHasPrior) append_value(o.buffer, prior);
            append_value(o.buffer, row.row);
            const std::uint8_t flag = halo ? 1 : 0;
            append_value(o.buffer, flag);
            if (meta.flags & kChunkHasTranscriptId) {
                append_value(o.buffer, row.has_transcript_id ? row.transcript_id : std::uint64_t{0});
            }
            if (meta.flags & kChunkHasConfidence) append_value(o.buffer, row.confidence);
            if (meta.flags & kChunkHasCluster) append_value(o.buffer, row.cluster);
            o.buffered++;
            if (!halo) o.n_core++;
            o.n_rows++;
            buffered_bytes += static_cast<std::int64_t>(o.buffer.size() - before);
            if (static_cast<std::int64_t>(o.buffer.size()) >= buffer_limit) flush(chunk_id);
        };
        halo_written.clear();
        auto write_halo = [&](int chunk_id) {
            if (chunk_id <= 0 || chunk_id > n_chunks || chunk_id == core) return;
            if (std::find(halo_written.begin(), halo_written.end(), chunk_id) !=
                halo_written.end()) {
                return;
            }
            halo_written.push_back(chunk_id);
            write_row(chunk_id, true);
        };
        write_row(core, false);
        // The territory bins and the snapped cells' boxes are both sources;
        // the probe measures the molecule's own distance to each. A molecule
        // in a snapped cell's bin but outside the cell's box is not its halo,
        // which is what keeps the halo around a seam tight.
        halo_probe.chunks_near(row.x, row.y, halo_candidates);
        for (int halo_chunk : halo_candidates) {
            if (halo_chunk == core) continue;
            if (halo_chunk <= 0 || halo_chunk > n_chunks) continue;
            // A chunk's halo is inside its own tissue piece: another piece's
            // molecules are segmented with that piece, never as a halo.
            if (meta.chunks[static_cast<std::size_t>(halo_chunk - 1)].component != c) continue;
            write_halo(halo_chunk);
        }
    });
    // The loader's verdict on the invalid rows: dropped with a warning, or the
    // run stops above 0.1 % (unless --ignore-input-errors).
    input.check_input(true);
    const std::int64_t n_input_rows = input.n_rows();
    flush_all();

    // Per-component z collapse (CSV collapses over all static rows of the
    // piece, Parquet/Atera over the kept rows) and per-chunk headers.
    const bool csv = path_is_csv(spec.input);
    for (auto& component : meta.components) {
        const std::size_t c = static_cast<std::size_t>(component.id);
        const ZState& z = csv ? static_z[c] : kept_z[c];
        component.is_3d = z.saw && z.varies;
        meta.is_3d = meta.is_3d || component.is_3d;
    }
    std::int64_t scratch = 0;
    for (int k = 1; k <= n_chunks; ++k) {
        OutChunk& o = out[static_cast<std::size_t>(k)];
        ChunkFileHeader h;
        h.record_bytes = meta.record_bytes;
        h.component = plan.chunks[static_cast<std::size_t>(k - 1)].component;
        h.chunk_id = k;
        h.local_id = plan.chunks[static_cast<std::size_t>(k - 1)].local_id;
        h.flags = meta.flags;
        h.n_rows = o.n_rows;
        h.n_core = o.n_core;
        h.n_input_rows = n_input_rows;
        write_header(o, h);
        o.file.close();
        // The gene side file's header: its row count is the store's.
        {
            std::array<char, kChunkGeneHeaderBytes> gene_header{};
            std::memcpy(gene_header.data(), kChunkGeneMagic, sizeof(kChunkGeneMagic));
            std::size_t gene_off = sizeof(kChunkGeneMagic);
            const std::int32_t gene_version = kChunkGeneVersion;
            std::memcpy(gene_header.data() + gene_off, &gene_version, sizeof(gene_version));
            gene_off += sizeof(gene_version);
            std::memcpy(gene_header.data() + gene_off, &o.n_rows, sizeof(o.n_rows));
            o.gene_file.seekp(0);
            o.gene_file.write(gene_header.data(),
                              static_cast<std::streamsize>(gene_header.size()));
            o.gene_file.close();
            if (!o.gene_file) {
                throw std::runtime_error("chunk store: cannot write '" +
                                         chunk_gene_path(dir, k) + "'");
            }
        }
        std::error_code size_ec;
        const auto bytes = fs::file_size(fs::path(dir) / chunk_file_name(k), size_ec);
        std::error_code gene_ec;
        const auto gene_bytes = fs::file_size(chunk_gene_path(dir, k), gene_ec);
        const std::int64_t chunk_scratch =
            (size_ec ? 0 : static_cast<std::int64_t>(bytes)) +
            (gene_ec ? 0 : static_cast<std::int64_t>(gene_bytes));
        scratch += chunk_scratch;
        meta.chunks[static_cast<std::size_t>(k - 1)].core_rows = o.n_core;
        meta.chunks[static_cast<std::size_t>(k - 1)].halo_rows = o.n_rows - o.n_core;
        meta.chunks[static_cast<std::size_t>(k - 1)].scratch_bytes = chunk_scratch;
    }
    meta.n_molecules = std::accumulate(meta.chunks.begin(), meta.chunks.end(), std::int64_t{0},
        [](std::int64_t s, const ChunkStoreChunk& c) { return s + c.core_rows + c.halo_rows; });
    meta.n_input_rows = n_input_rows;
    meta.scratch_bytes = scratch;

    spdlog::debug("Chunk store: {} unique molecules written as {} rows", unique_molecules,
                  meta.n_molecules);
    const auto json = chunks_json(plan, &meta);
    std::ofstream marker(fs::path(dir) / "chunks.json", std::ios::binary | std::ios::trunc);
    if (!marker) throw std::runtime_error("chunk store: cannot write chunks.json");
    marker << json << "\n";
    marker.close();
    return meta;
}

// ============================================================================
// Reading a store
// ============================================================================

namespace {

nlohmann::ordered_json prior_stats_json(const ChunkPriorStats& s) {
    return nlohmann::ordered_json{
        {"total", s.cells},
        {"crossed", s.crossed},
        {"snapped", s.snapped},
        {"left_too_large", s.left_too_large},
        {"left_too_many_molecules", s.left_too_many_molecules},
        {"left_crossing_pieces", s.left_crossing_pieces},
        {"left_no_molecules", s.left_no_molecules},
        {"left_no_chunk", s.left_no_chunk},
        {"unassigned_molecules", s.unassigned_molecules},
    };
}

nlohmann::ordered_json store_json(const ChunkStoreMeta& m) {
    nlohmann::ordered_json components = nlohmann::ordered_json::array();
    for (const auto& c : m.components) {
        components.push_back({
            {"id", c.id}, {"n_molecules", c.n_molecules},
            {"n_prior_labels", c.n_prior_labels}, {"scale", c.scale},
            {"scale_std", c.scale_std}, {"has_prior", c.has_prior}, {"is_3d", c.is_3d},
            {"gene_names", c.gene_names}, {"gene_counts", c.gene_counts},
        });
    }
    nlohmann::ordered_json chunks = nlohmann::ordered_json::array();
    for (const auto& c : m.chunks) {
        chunks.push_back({
            {"id", c.id}, {"component", c.component}, {"local_id", c.local_id},
            {"core_rows", c.core_rows}, {"halo_rows", c.halo_rows},
            {"scratch_bytes", c.scratch_bytes},
            {"box", {c.x_min, c.y_min, c.x_max, c.y_max}},
        });
    }
    nlohmann::ordered_json grid = {
        {"bin_um", m.grid.bin_um},
        {"origin", {m.grid.origin_x, m.grid.origin_y}},
        {"shape", {m.grid.nx, m.grid.ny}},
    };
    nlohmann::ordered_json out{
        {"format", "baysor-chunk-store"},
        {"version", m.format_version},
        {"record_bytes", m.record_bytes},
        {"flags", m.flags},
        {"has_z_column", m.has_z_column},
        {"is_3d", m.is_3d},
        {"params", {{"molecule_budget", m.params.molecule_budget},
                    {"bin_um", m.params.bin_um},
                    {"halo_factor", m.params.halo_factor},
                    {"halo_um", m.params.halo_um},
                    {"shared_parameters", m.params.shared_parameters},
                    {"planner", m.params.seam ? "seam" : "shape"},
                    {"chunk_every_component", m.params.chunk_every_component},
                    {"exact_balance", m.params.exact_balance}}},
        {"halo_um", m.halo_um},
        {"halo_bins", m.halo_bins},
        {"margin_bins", m.margin_bins},
        {"n_molecules", m.n_molecules},
        {"n_input_rows", m.n_input_rows},
        {"scratch_bytes", m.scratch_bytes},
        {"grid", grid},
        {"map", nlohmann::json::parse(m.map.to_json())},
        {"components", components},
        {"chunks", chunks},
        {"notes", m.notes},
    };
    if (m.prior_stats.cells > 0 || m.prior_stats.unassigned_molecules > 0) {
        out["prior_cells"] = prior_stats_json(m.prior_stats);
    }
    return out;
}

ChunkStoreMeta read_store_json(const nlohmann::json& j) {
    if (j.value("format", "") != "baysor-chunk-store") {
        throw std::runtime_error("chunk store: chunks.json is not a Baysor chunk store");
    }
    const int version = j.value("version", 0);
    if (version != 1) throw std::runtime_error("chunk store: unsupported version " +
                                               std::to_string(version));
    ChunkStoreMeta m;
    m.format_version = version;
    m.record_bytes = j.at("record_bytes").get<std::int32_t>();
    m.flags = j.at("flags").get<std::int32_t>();
    m.has_z_column = j.value("has_z_column", false);
    m.is_3d = j.value("is_3d", false);
    const auto& p = j.at("params");
    m.params.molecule_budget = p.value("molecule_budget", std::int64_t{16'000'000});
    m.params.bin_um = p.value("bin_um", 16.0);
    m.params.halo_factor = p.value("halo_factor", 6.0);
    m.params.halo_um = p.value("halo_um", -1.0);
    m.params.shared_parameters = p.value("shared_parameters", true);
    m.params.seam = p.value("planner", std::string("seam")) != "shape";
    m.params.chunk_every_component = p.value("chunk_every_component", false);
    m.params.exact_balance = p.value("exact_balance", true);
    m.halo_um = j.value("halo_um", 0.0);
    m.halo_bins = j.value("halo_bins", 0);
    m.margin_bins = j.value("margin_bins", 0);
    m.n_molecules = j.value("n_molecules", std::int64_t{0});
    m.n_input_rows = j.value("n_input_rows", std::int64_t{0});
    m.scratch_bytes = j.value("scratch_bytes", std::int64_t{0});
    const auto& g = j.at("grid");
    m.grid.bin_um = g.at("bin_um").get<double>();
    m.grid.origin_x = g.at("origin").at(0).get<std::int64_t>();
    m.grid.origin_y = g.at("origin").at(1).get<std::int64_t>();
    m.grid.nx = g.at("shape").at(0).get<std::int64_t>();
    m.grid.ny = g.at("shape").at(1).get<std::int64_t>();
    m.map = ChunkMap::from_json(j.at("map").dump());
    for (const auto& c : j.at("components")) {
        ChunkStoreComponent component;
        component.id = c.at("id").get<int>();
        component.n_molecules = c.value("n_molecules", std::int64_t{0});
        component.n_prior_labels = c.value("n_prior_labels", std::int64_t{0});
        component.scale = c.value("scale", -1.0);
        component.scale_std = c.value("scale_std", -1.0);
        component.has_prior = c.value("has_prior", false);
        component.is_3d = c.value("is_3d", false);
        component.gene_names = c.at("gene_names").get<std::vector<std::string>>();
        if (c.contains("gene_counts")) {
            component.gene_counts = c.at("gene_counts").get<std::vector<std::int64_t>>();
        }
        m.components.push_back(std::move(component));
    }
    for (const auto& c : j.at("chunks")) {
        ChunkStoreChunk chunk;
        chunk.id = c.at("id").get<int>();
        chunk.component = c.at("component").get<int>();
        chunk.local_id = c.value("local_id", 0);
        chunk.core_rows = c.value("core_rows", std::int64_t{0});
        chunk.halo_rows = c.value("halo_rows", std::int64_t{0});
        chunk.scratch_bytes = c.value("scratch_bytes", std::int64_t{0});
        if (c.contains("box") && c.at("box").size() == 4) {
            const auto& box = c.at("box");
            chunk.x_min = box.at(0).get<double>();
            chunk.y_min = box.at(1).get<double>();
            chunk.x_max = box.at(2).get<double>();
            chunk.y_max = box.at(3).get<double>();
        }
        m.chunks.push_back(chunk);
    }
    return m;
}

} // namespace

ChunkStore::ChunkStore(const std::string& dir) : dir_(dir) {
    std::ifstream in(fs::path(dir) / "chunks.json");
    if (!in) throw std::runtime_error("chunk store: no chunks.json in '" + dir + "'");
    meta_ = read_store_json(nlohmann::json::parse(in));
}

void ChunkStore::load_flags(int chunk_id, std::vector<std::uint8_t>* core) const {
    if (!core) return;
    const auto it = std::find_if(meta_.chunks.begin(), meta_.chunks.end(),
                                 [chunk_id](const ChunkStoreChunk& c) { return c.id == chunk_id; });
    if (it == meta_.chunks.end()) {
        throw std::runtime_error("chunk store: no chunk " + std::to_string(chunk_id));
    }
    std::ifstream in(fs::path(dir_) / chunk_file_name(chunk_id), std::ios::binary);
    if (!in) throw std::runtime_error("chunk store: missing file of chunk " +
                                      std::to_string(chunk_id));
    const ChunkFileHeader h = read_header(in);
    core->assign(static_cast<std::size_t>(h.n_rows), 0);
    std::vector<char> record(static_cast<std::size_t>(h.record_bytes));
    for (std::int64_t i = 0; i < h.n_rows; ++i) {
        in.read(record.data(), static_cast<std::streamsize>(record.size()));
        if (!in) throw std::runtime_error("chunk store: truncated chunk file");
        std::size_t off = 2 * sizeof(double) + (meta_.has_z_column ? sizeof(double) : 0) +
                          sizeof(std::int32_t);
        if (meta_.flags & kChunkHasPrior) off += sizeof(std::int32_t);
        off += sizeof(std::int64_t);
        (*core)[static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>(record[off] == 0 ? 1 : 0);
    }
}

MoleculeData ChunkStore::load_chunk(int chunk_id) const {
    const auto it = std::find_if(meta_.chunks.begin(), meta_.chunks.end(),
                                 [chunk_id](const ChunkStoreChunk& c) { return c.id == chunk_id; });
    if (it == meta_.chunks.end()) {
        throw std::runtime_error("chunk store: no chunk " + std::to_string(chunk_id));
    }
    const ChunkStoreComponent* component = nullptr;
    for (const auto& c : meta_.components) if (c.id == it->component) component = &c;
    if (!component) throw std::runtime_error("chunk store: no component of chunk " +
                                             std::to_string(chunk_id));
    std::ifstream in(fs::path(dir_) / chunk_file_name(chunk_id), std::ios::binary);
    if (!in) throw std::runtime_error("chunk store: missing file of chunk " +
                                      std::to_string(chunk_id));
    const ChunkFileHeader h = read_header(in);
    if (h.record_bytes != meta_.record_bytes || h.flags != meta_.flags) {
        throw std::runtime_error("chunk store: the chunk file does not match chunks.json");
    }
    MoleculeData data;
    const std::int64_t n = h.n_rows;
    data.gene_names = component->gene_names;
    data.x.resize(static_cast<std::size_t>(n));
    data.y.resize(static_cast<std::size_t>(n));
    data.gene.resize(static_cast<std::size_t>(n));
    data.input_row.resize(static_cast<std::size_t>(n));
    if (meta_.has_z_column && component->is_3d) data.z.resize(static_cast<std::size_t>(n));
    if (meta_.flags & kChunkHasPrior) data.prior_segmentation.resize(static_cast<std::size_t>(n));
    if (meta_.flags & kChunkHasTranscriptId) {
        data.source_transcript_id.resize(static_cast<std::size_t>(n));
    }
    if (meta_.flags & kChunkHasConfidence) data.confidence.resize(static_cast<std::size_t>(n));
    if (meta_.flags & kChunkHasCluster) data.cluster.resize(static_cast<std::size_t>(n));

    std::vector<char> record(static_cast<std::size_t>(h.record_bytes));
    for (std::int64_t i = 0; i < n; ++i) {
        in.read(record.data(), static_cast<std::streamsize>(record.size()));
        if (!in) throw std::runtime_error("chunk store: truncated chunk file");
        std::size_t off = 0;
        auto get = [&](void* p, std::size_t size) {
            std::memcpy(p, record.data() + off, size);
            off += size;
        };
        const std::size_t idx = static_cast<std::size_t>(i);
        double x = 0, y = 0, z = 0;
        get(&x, sizeof(x));
        get(&y, sizeof(y));
        if (meta_.has_z_column) get(&z, sizeof(z));
        std::int32_t gene = 0;
        get(&gene, sizeof(gene));
        std::int32_t prior = 0;
        if (meta_.flags & kChunkHasPrior) get(&prior, sizeof(prior));
        std::int64_t row = 0;
        get(&row, sizeof(row));
        std::uint8_t flag = 0;
        get(&flag, sizeof(flag));
        (void)flag;
        data.x[idx] = x;
        data.y[idx] = y;
        if (!data.z.empty()) data.z[idx] = z;
        data.gene[idx] = gene;
        data.input_row[idx] = row;
        if (!data.prior_segmentation.empty()) data.prior_segmentation[idx] = prior;
        if (meta_.flags & kChunkHasTranscriptId) {
            std::uint64_t tid = 0;
            get(&tid, sizeof(tid));
            data.source_transcript_id[idx] = tid;
        }
        if (meta_.flags & kChunkHasConfidence) {
            double confidence = 0;
            get(&confidence, sizeof(confidence));
            data.confidence[idx] = confidence;
        }
        if (meta_.flags & kChunkHasCluster) {
            std::int32_t cluster = 0;
            get(&cluster, sizeof(cluster));
            data.cluster[idx] = cluster;
        }
    }
    return data;
}

// ============================================================================
// Streaming row reader (the stitching and finalisation passes)
// ============================================================================

ChunkRowStream::ChunkRowStream(const std::string& path, std::int64_t block_records)
    : path_(path), block_records_(std::max<std::int64_t>(1, block_records)) {
    file_.open(path, std::ios::binary);
    if (!file_) throw std::runtime_error("chunk store: missing file '" + path + "'");
    const ChunkFileHeader h = read_header(file_);
    record_bytes_ = h.record_bytes;
    flags_ = h.flags;
    rows_total_ = h.n_rows;
    core_total_ = h.n_core;
    chunk_id_ = h.chunk_id;
    component_ = h.component;
    local_id_ = h.local_id;
    block_.resize(static_cast<std::size_t>(block_records_ * record_bytes_));
}

void ChunkRowStream::fill() {
    block_rows_ = 0;
    block_pos_ = 0;
    if (loaded_ >= rows_total_) return;
    const std::int64_t want = std::min(block_records_, rows_total_ - loaded_);
    file_.read(block_.data(), static_cast<std::streamsize>(want * record_bytes_));
    if (!file_ || file_.gcount() != want * record_bytes_) {
        throw std::runtime_error("chunk store: '" + path_ + "' is truncated");
    }
    block_rows_ = want;
    loaded_ += want;
}

bool ChunkRowStream::next() {
    if (block_pos_ >= block_rows_) {
        fill();
        if (block_rows_ == 0) return false;
    }
    const char* rec = block_.data() + block_pos_ * record_bytes_;
    ++block_pos_;
    std::size_t off = 0;
    auto get = [&](void* p, std::size_t n) { std::memcpy(p, rec + off, n); off += n; };
    row_ = ChunkStoreRow{};
    get(&row_.x, sizeof(row_.x));
    get(&row_.y, sizeof(row_.y));
    if (flags_ & kChunkHasZ) get(&row_.z, sizeof(row_.z));
    get(&row_.gene, sizeof(row_.gene));
    if (flags_ & kChunkHasPrior) get(&row_.prior, sizeof(row_.prior));
    get(&row_.input_row, sizeof(row_.input_row));
    std::uint8_t flag = 0;
    get(&flag, sizeof(flag));
    row_.core = flag == 0;
    if (flags_ & kChunkHasTranscriptId) get(&row_.transcript_id, sizeof(row_.transcript_id));
    if (flags_ & kChunkHasConfidence) get(&row_.confidence, sizeof(row_.confidence));
    if (flags_ & kChunkHasCluster) get(&row_.cluster, sizeof(row_.cluster));
    return true;
}

// ============================================================================
// Diagnostics
// ============================================================================

std::string chunk_prior_cells_summary(const ChunkPlan& plan) {
    const ChunkPriorStats& s = plan.prior_stats;
    if (s.cells == 0 && s.unassigned_molecules == 0) return {};
    std::ostringstream out;
    out << "Prior cells: " << format_count(s.cells)
        << "; geometric seams cross " << format_count(s.crossed)
        << "; snapped whole " << format_count(s.snapped)
        << "; left with the geometric rule: "
        << format_count(s.left_too_large + s.left_too_many_molecules) << " too large ("
        << format_count(s.left_too_large) << " box, "
        << format_count(s.left_too_many_molecules) << " molecules), "
        << format_count(s.left_crossing_pieces) << " crossing pieces, "
        << format_count(s.left_no_molecules) << " no stored molecules, "
        << format_count(s.left_no_chunk) << " no chunk; "
        << format_count(s.unassigned_molecules) << " unassigned molecule"
        << (s.unassigned_molecules == 1 ? "" : "s") << " keep the geometric rule.";
    return out.str();
}

std::string chunk_summary(const ChunkPlan& plan) {
    if (plan.chunks.empty()) return "No chunk: every tissue piece fits the budget.";
    std::int64_t min_core = std::numeric_limits<std::int64_t>::max(), max_core = 0;
    std::int64_t core = 0, halo = 0;
    for (const auto& c : plan.chunks) {
        min_core = std::min(min_core, c.core_molecules);
        max_core = std::max(max_core, c.core_molecules);
        core += c.core_molecules;
        halo += c.halo_molecules;
    }
    std::set<int> components;
    for (const auto& c : plan.chunks) components.insert(c.component);
    std::ostringstream out;
    out << plan.chunks.size() << " chunk" << (plan.chunks.size() == 1 ? "" : "s") << " for "
        << format_count(plan.chunked_molecules()) << " molecules in " << components.size()
        << " tissue piece" << (components.size() == 1 ? "" : "s") << " (core "
        << format_count(min_core) << "-" << format_count(max_core) << " molecules, halo "
        << (core > 0 ? std::llround(1000.0 * static_cast<double>(halo) / static_cast<double>(core)) / 10.0
                     : 0.0)
        << "%, largest chunk " << format_count(plan.largest_chunk_molecules()) << " molecules)";
    return out.str();
}

std::vector<std::string> format_chunk_table(const ChunkPlan& plan) {
    std::vector<std::string> lines;
    if (plan.chunks.empty()) return lines;
    lines.push_back(
        "chunk  component  core molecules  halo molecules  initial cells  predicted peak  "
        "binding stage");
    for (const auto& c : plan.chunks) {
        std::ostringstream line;
        line << " " << c.id << "  " << c.component << "  " << format_count(c.core_molecules)
             << "  " << format_count(c.halo_molecules) << "  "
             << format_count(c.predicted_cells_init) << "  "
             << format_bytes(static_cast<double>(c.predicted_peak_bytes)) << "  "
             << (c.predicted_binding_stage ? c.predicted_binding_stage : "");
        lines.push_back(line.str());
    }
    return lines;
}

std::string chunk_piece_wide_summary(std::int64_t core_molecules, std::int64_t cells,
                                     std::int64_t sample_rows, std::int64_t n_genes) {
    std::ostringstream out;
    std::int64_t largest = 0;
    std::string binding;
    for (const auto& stage : kPieceWideStageModels) {
        const std::int64_t rows = std::string(stage.stage) == "report" ? sample_rows
                                                                      : core_molecules;
        const std::int64_t bytes = piece_wide_stage_peak_bytes(stage, rows, cells, n_genes);
        if (bytes > largest) {
            largest = bytes;
            binding = stage.stage;
        }
        out << (out.tellp() > 0 ? "; " : "") << stage.stage << " "
            << format_bytes(static_cast<double>(bytes));
    }
    return "Piece-wide stages (chunk peak aside): " + out.str() + " (binding: " + binding + ").";
}

namespace {

nlohmann::ordered_json chunk_block_json(const ChunkPlan& plan, const ChunkStoreMeta* store) {
    nlohmann::ordered_json components = nlohmann::ordered_json::array();
    std::vector<int> component_ids;
    for (const auto& c : plan.chunks) {
        if (std::find(component_ids.begin(), component_ids.end(), c.component) == component_ids.end()) {
            component_ids.push_back(c.component);
        }
    }
    for (int cid : component_ids) {
        nlohmann::ordered_json chunks = nlohmann::ordered_json::array();
        for (const auto& c : plan.chunks) {
            if (c.component != cid) continue;
            nlohmann::ordered_json chunk = {
                {"id", c.id}, {"local_id", c.local_id},
                {"core_molecules", c.core_molecules}, {"core_bins", c.core_bins},
                {"halo_molecules", c.halo_molecules}, {"halo_bins", c.halo_bins},
                {"predicted_peak_bytes", c.predicted_peak_bytes},
                {"predicted_cells_init", c.predicted_cells_init},
                {"predicted_binding_stage",
                 c.predicted_binding_stage ? c.predicted_binding_stage : ""},
                {"box", {c.x_min, c.y_min, c.x_max, c.y_max}},
            };
            if (store) {
                for (const auto& s : store->chunks) {
                    if (s.id != c.id) continue;
                    chunk["core_rows"] = s.core_rows;
                    chunk["halo_rows"] = s.halo_rows;
                    chunk["scratch_bytes"] = s.scratch_bytes;
                    break;
                }
            }
            chunks.push_back(std::move(chunk));
        }
        components.push_back({{"id", cid}, {"chunks", chunks}});
    }
    nlohmann::ordered_json block = {
        {"enabled", true},
        {"molecule_budget", plan.params.molecule_budget},
        {"target_molecules", plan.params.target_molecules},
        {"row_budget", plan.params.row_budget},
        {"split_chunks", plan.split_chunks},
        {"split_rounds", plan.split_rounds},
        {"bin_um", plan.grid.bin_um},
        {"halo_um", plan.halo_um},
        {"halo_bins", plan.halo_bins},
        {"margin_bins", plan.margin_bins},
        {"shared_parameters", plan.params.shared_parameters},
        {"planner", plan.params.seam ? "seam" : "shape"},
        {"exact_balance", plan.params.exact_balance},
        {"n_chunks", plan.chunks.size()},
        {"largest_chunk_molecules", plan.largest_chunk_molecules()},
        {"map", nlohmann::json::parse(plan.map.to_json())},
        {"components", components},
        {"notes", plan.notes},
    };
    if (store) {
        block["scratch_bytes"] = store->scratch_bytes;
        block["stored_molecules"] = store->n_molecules;
        block["input_rows"] = store->n_input_rows;
        block["record_bytes"] = store->record_bytes;
    }
    if (plan.prior_stats.cells > 0 || plan.prior_stats.unassigned_molecules > 0) {
        block["prior_cells"] = prior_stats_json(plan.prior_stats);
    }
    return block;
}

} // namespace

std::string chunks_json(const ChunkPlan& plan, const ChunkStoreMeta* store) {
    if (store) {
        return store_json(*store).dump(1);
    }
    return chunk_block_json(plan, nullptr).dump();
}

std::string chunks_run_info_json(const ChunkPlan& plan, const ChunkStoreMeta* store) {
    return chunk_block_json(plan, store).dump(1);
}

std::vector<std::uint8_t> chunks_png(const ComponentDetection& det, const ChunkPlan& plan) {
    return components_png(det, &plan.map);
}

} // namespace baysor
