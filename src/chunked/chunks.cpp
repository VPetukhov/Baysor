#include "baysor/chunked/chunks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#if defined(__unix__) || defined(__APPLE__)
#include <dirent.h>
#include <sys/resource.h>
#endif

#include "baysor/data_loading/atera.h"
#include "baysor/data_loading/min_molecules.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/file_io.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/processing/utils/stats.h"

namespace baysor {

namespace fs = std::filesystem;

namespace {

/// A grid or vector index as a subscript.
constexpr std::size_t idx(std::int64_t i) { return static_cast<std::size_t>(i); }

/// The bin boundary at the cumulative mass closest to `target`, at least
/// `margin` bins from either end of the extent.
/// Returns -1 when the extent is too short.
std::int64_t boundary_at(const std::vector<double>& axis_mass, double target, int margin) {
    const std::int64_t n = static_cast<std::int64_t>(axis_mass.size());
    if (n < 2) return -1;
    const std::int64_t m = std::min<std::int64_t>(margin, std::max<std::int64_t>(0, (n - 2) / 2));
    std::int64_t clo = 1 + m, chi = n - 1 - m;
    if (clo > chi) { clo = 1; chi = n - 1; }
    std::int64_t best = clo;
    double best_dev = std::numeric_limits<double>::infinity();
    double cum = 0;
    for (std::int64_t c = 1; c < n; ++c) {
        cum += axis_mass[idx(c - 1)];
        if (c < clo || c > chi) continue;
        const double dev = std::abs(cum - target);
        if (dev < best_dev) {
            best_dev = dev;
            best = c;
        }
    }
    return best;
}

/// One recursive region of the planner, with copies of its mass, signal and
/// occupied mask (region-local, row-major).
struct PlanItem {
    std::int64_t i0 = 0, j0 = 0, i1 = 0, j1 = 0;  // absolute grid bins, half-open
    std::vector<std::int64_t> mass;
    std::vector<std::int64_t> signal;
    std::vector<std::uint8_t> occupied;
};

PlanItem extract_item(const ChunkGrid& g, std::int64_t i0, std::int64_t j0, std::int64_t i1,
                      std::int64_t j1) {
    PlanItem it;
    it.i0 = i0; it.j0 = j0; it.i1 = i1; it.j1 = j1;
    const std::int64_t w = i1 - i0, h = j1 - j0;
    it.mass.assign(idx(w * h), 0);
    it.signal.assign(idx(w * h), 0);
    it.occupied.assign(idx(w * h), 0);
    for (std::int64_t j = 0; j < h; ++j) {
        for (std::int64_t i = 0; i < w; ++i) {
            const std::size_t dst = idx(j * w + i);
            const std::size_t src = idx((j0 + j) * g.nx + (i0 + i));
            const std::int64_t m = g.mass[src];
            it.mass[dst] = m;
            it.signal[dst] = g.signal.empty() ? 0 : g.signal[src];
            it.occupied[dst] = m > 0 ? 1 : 0;
        }
    }
    return it;
}

} // namespace

// ============================================================================
// Chunk grid and map
// ============================================================================

std::vector<std::int64_t> ChunkGrid::section_masses() const {
    const std::int32_t n = section.empty() ? 0 : *std::max_element(section.begin(), section.end());
    std::vector<std::int64_t> out(idx(std::max(n, 0)) + 1, 0);
    for (std::size_t b = 0; b < mass.size(); ++b) {
        if (section[b] > 0) out[idx(section[b])] += mass[b];
    }
    return out;
}

std::vector<ChunkGrid::Box> ChunkGrid::section_boxes() const {
    const std::int32_t n = section.empty() ? 0 : *std::max_element(section.begin(), section.end());
    std::vector<Box> out(idx(std::max(n, 0)) + 1, Box{nx, ny, 0, 0});
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            const std::size_t b = idx(j * nx + i);
            if (section[b] <= 0 || mass[b] <= 0) continue;
            Box& box = out[idx(section[b])];
            box.i0 = std::min(box.i0, i); box.i1 = std::max(box.i1, i + 1);
            box.j0 = std::min(box.j0, j); box.j1 = std::max(box.j1, j + 1);
        }
    }
    return out;
}

std::int64_t ChunkGrid::index_of(double x, double y) const {
    std::int64_t i = base_bin_index(x, bin_um) - origin_x;
    std::int64_t j = base_bin_index(y, bin_um) - origin_y;
    if (i < 0 || i >= nx || j < 0 || j >= ny) return -1;
    return j * nx + i;
}

int ChunkMap::chunk_of(double x, double y) const {
    if (labels.empty()) return 0;
    std::int64_t i = base_bin_index(x, base_bin) - origin_x;
    std::int64_t j = base_bin_index(y, base_bin) - origin_y;
    i = std::clamp<std::int64_t>(i, 0, nx - 1);
    j = std::clamp<std::int64_t>(j, 0, ny - 1);
    return labels[idx(j * nx + i)];
}

namespace {

nlohmann::ordered_json labels_rle(const std::vector<std::int32_t>& labels) {
    nlohmann::ordered_json rle = nlohmann::ordered_json::array();
    for (std::size_t k = 0; k < labels.size();) {
        std::size_t e = k;
        while (e < labels.size() && labels[e] == labels[k]) ++e;
        rle.push_back(labels[k]);
        rle.push_back(e - k);
        k = e;
    }
    return rle;
}

nlohmann::ordered_json chunk_map_json(const ChunkMap& m) {
    return nlohmann::ordered_json{
        {"base_bin", m.base_bin},
        {"origin", {m.origin_x, m.origin_y}},
        {"shape", {m.nx, m.ny}},
        {"n_chunks", m.n_chunks},
        {"labels_rle", labels_rle(m.labels)},
    };
}

} // namespace

std::string ChunkMap::to_json() const { return chunk_map_json(*this).dump(); }

ChunkMap ChunkMap::from_json(const std::string& text) {
    return from_json(nlohmann::json::parse(text));
}

ChunkMap ChunkMap::from_json(const nlohmann::json& j) {
    ChunkMap m;
    m.base_bin = j.at("base_bin").get<double>();
    m.origin_x = j.at("origin").at(0).get<std::int64_t>();
    m.origin_y = j.at("origin").at(1).get<std::int64_t>();
    m.nx = j.at("shape").at(0).get<std::int64_t>();
    m.ny = j.at("shape").at(1).get<std::int64_t>();
    m.n_chunks = j.at("n_chunks").get<int>();
    if (!(m.base_bin > 0) || m.nx < 0 || m.ny < 0) {
        throw std::runtime_error("chunk map: invalid grid geometry");
    }
    const std::int64_t n = m.nx * m.ny;
    m.labels = labels_from_rle_json(j.at("labels_rle").dump(), n, m.n_chunks, "chunk map");
    return m;
}

bool ChunkMap::operator==(const ChunkMap& o) const {
    return base_bin == o.base_bin && origin_x == o.origin_x && origin_y == o.origin_y &&
           nx == o.nx && ny == o.ny && n_chunks == o.n_chunks && labels == o.labels;
}

// ============================================================================
// The cut step: shape plan, seam DP, soft target
// ============================================================================

namespace {

/// The seam search: the band half-width around the target column (a fraction
/// of the side), the largest staircase step (bins per row) and the largest
/// occupied-bbox aspect of a leaf-sized side.
constexpr double kSeamBand = 0.10;
constexpr int kSeamStep = 3;
constexpr double kSeamMaxAspect = 2.5;

/// The budgets of the cut step: the hard cap of a chunk core, the soft target
/// and the margin (cuts stay this many bins from either end of a region).
struct CutOptions {
    std::int64_t budget = 0;
    std::int64_t target = 0;
    int margin = 0;
};

/// The shape plan of a region: its axis and the leaves of every strip.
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
    plan.leaves.reserve(idx(kx));
    for (std::int64_t s = 0; s < kx; ++s) plan.leaves.push_back(base + (s < rem ? 1 : 0));
    return plan;
}

/// 3x3 mean with edge replication of the region-local signal, separable (axis
/// 0 first, each tap added in order, then divided by 3).
std::vector<double> smooth3x3(const std::vector<double>& src, std::int64_t w,
                              std::int64_t h) {
    std::vector<double> tmp(src.size());
    std::vector<double> out(src.size());
    for (std::int64_t i = 0; i < w; ++i) {
        for (std::int64_t j = 0; j < h; ++j) {
            const double a = src[idx((j > 0 ? j - 1 : 0) * w + i)];
            const double b = src[idx(j * w + i)];
            const double c = src[idx((j + 1 < h ? j + 1 : h - 1) * w + i)];
            tmp[idx(j * w + i)] = (a + b + c) / 3.0;
        }
    }
    for (std::int64_t j = 0; j < h; ++j) {
        for (std::int64_t i = 0; i < w; ++i) {
            const double a = tmp[idx(j * w + (i > 0 ? i - 1 : 0))];
            const double b = tmp[idx(j * w + i)];
            const double c = tmp[idx(j * w + (i + 1 < w ? i + 1 : w - 1))];
            out[idx(j * w + i)] = (a + b + c) / 3.0;
        }
    }
    return out;
}

/// One region in the frame of a cut: rows are the perpendicular axis, columns
/// the cut axis. `mass` and the 3x3-smoothed `signal` are row-major (H, W);
/// `pre` holds the row prefix sums of the mass (H, W + 1) and `hp` the prefix
/// sums of the horizontal edge weights ((H - 1), W), i.e. the cost of stepping
/// between two columns. The weight of a bin edge is the smaller smoothed
/// signal of its two bins, so a cut through sparse tissue is cheap.
struct CutFrame {
    std::int64_t H = 0;
    std::int64_t W = 0;
    std::vector<double> mass;
    std::vector<double> signal;
    std::vector<double> pre;
    std::vector<double> hp;
    double total = 0;
    std::int64_t total_mass = 0;
};

CutFrame make_cut_frame(const PlanItem& region, char axis) {
    CutFrame f;
    const bool x_axis = axis == 'x';
    const std::int64_t width = region.i1 - region.i0, height = region.j1 - region.j0;
    f.W = x_axis ? width : height;
    f.H = x_axis ? height : width;
    const std::size_t n = idx(f.W * f.H);
    f.mass.assign(n, 0);
    f.signal.assign(n, 0);
    for (std::int64_t j = 0; j < f.H; ++j) {
        for (std::int64_t i = 0; i < f.W; ++i) {
            const std::size_t local = idx(j * f.W + i);
            // The region is row-major (rows are y, columns x); in the cut frame
            // of axis 'y' the frame row is x and the frame column is y.
            const std::size_t global = x_axis
                ? idx(j * width + i)
                : idx(i * width + j);
            f.mass[local] = static_cast<double>(region.mass[global]);
            f.total_mass += region.mass[global];
            f.signal[local] = static_cast<double>(region.signal[global]);
        }
    }
    f.total = std::accumulate(f.mass.begin(), f.mass.end(), 0.0);
    f.signal = smooth3x3(f.signal, f.W, f.H);
    f.pre.assign(idx(f.H * (f.W + 1)), 0.0);
    for (std::int64_t j = 0; j < f.H; ++j) {
        const std::size_t row = idx(j * (f.W + 1));
        for (std::int64_t c = 0; c < f.W; ++c) {
            f.pre[row + idx(c) + 1] = f.pre[row + idx(c)] +
                f.mass[idx(j * f.W + c)];
        }
    }
    if (f.H > 1) {
        f.hp.assign(idx((f.H - 1) * f.W), 0.0);
        for (std::int64_t j = 0; j + 1 < f.H; ++j) {
            for (std::int64_t c = 1; c < f.W; ++c) {
                const std::size_t at = idx(j * f.W + c);
                const double edge = std::min(f.signal[at - 1], f.signal[at - 1 + idx(f.W)]);
                f.hp[at] = f.hp[at - 1] + edge;
            }
        }
    }
    return f;
}

/// The weight of the vertical bin edge crossed in row `j` at boundary column
/// `c` (the edge between bins c - 1 and c).
double vertical_edge(const CutFrame& f, std::int64_t j, std::int64_t c) {
    const std::size_t at = idx(j * f.W + c);
    return std::min(f.signal[at - 1], f.signal[at]);
}

/// One candidate cut: its boundary (region-local columns, one per row), the
/// cut weight of the bin edges it crosses, the cumulative left mass and the
/// fill of the fuller side's chunks (with a budget).
struct CutPath {
    std::vector<std::int64_t> c;
    double left = 0;
    double weight = 0;  ///< the signal weight of the bin edges it crosses
    int edges = 0;
    double fill = 0;
    bool straight = false;  ///< the straight cut at the target column
};

CutPath evaluate_path(const CutFrame& f, const std::vector<std::int64_t>& c,
                      std::int64_t budget) {
    CutPath p;
    p.c = c;
    const std::int64_t H = f.H, W = f.W;
    double weight = 0;
    for (std::int64_t j = 0; j < H; ++j) weight += vertical_edge(f, j, c[idx(j)]);
    for (std::int64_t j = 0; j + 1 < H; ++j) {
        const double a = f.hp[idx(j * W + c[idx(j)])];
        const double b = f.hp[idx(j * W + c[idx(j + 1)])];
        weight += std::abs(a - b);
    }
    p.weight = weight;
    double left = 0;
    for (std::int64_t j = 0; j < H; ++j) {
        left += f.pre[idx(j * (W + 1) + c[idx(j)])];
    }
    p.left = left;
    int edges = static_cast<int>(H);
    for (std::int64_t j = 0; j + 1 < H; ++j) {
        edges += static_cast<int>(std::abs(c[idx(j + 1)] -
                                           c[idx(j)]));
    }
    p.edges = edges;
    const double right = f.total - left;
    if (budget > 0) {
        const int k_left = std::max(1, static_cast<int>(std::ceil(left / static_cast<double>(budget))));
        const int k_right = std::max(1, static_cast<int>(std::ceil(right / static_cast<double>(budget))));
        const double denom_l = static_cast<double>(k_left) * static_cast<double>(budget);
        const double denom_r = static_cast<double>(k_right) * static_cast<double>(budget);
        p.fill = std::min(left / denom_l, right / denom_r);
    }
    return p;
}

/// The mass window of a cut with `cum` of the region's `k_total` leaves that
/// takes `k_i` leaves itself, for the soft target: a chunk is capped at `budget`
/// but the seams may move mass. The strip may take anything up to `k_i` caps and
/// the remainder must still fit in its `k_total - cum` caps (and every
/// remaining chunk keeps a molecule):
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
                         std::int64_t target) {
    CountWindow w;
    // Every chunk may take up to the cap, but it keeps at least 0.4 of its
    // target (the guard against starved chunks that still lets a seam follow
    // the sparse tissue) and the remainder keeps the same room for its chunks.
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
        cum += axis_mass[idx(c - 1)];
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
        for (std::int64_t i = std::max<std::int64_t>(lo[idx(j)], 0);
             i < std::min<std::int64_t>(hi[idx(j)], f.W); ++i) {
            if (!(f.mass[idx(j * f.W + i)] > 0)) continue;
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
    std::vector<double> m(idx(f.W), 0.0);
    for (std::int64_t j = 0; j < f.H; ++j) {
        for (std::int64_t i = 0; i < f.W; ++i) {
            m[idx(i)] += f.mass[idx(j * f.W + i)];
        }
    }
    return m;
}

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
            const std::int64_t shifted = c[idx(j)] + d;
            if (shifted < 1 || shifted > W - 1 ||
                shifted <= prev_left[idx(j)]) {
                ok = false;
            }
        }
        if (!ok) continue;
        double left = 0;
        for (std::int64_t j = 0; j < H; ++j) {
            left += f.pre[idx(j * (W + 1) + c[idx(j)] + d)];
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
        for (std::int64_t j = 0; j < H; ++j) c[idx(j)] += best->d;
        path->left = best->left;
        const CutPath after = evaluate_path(f, path->c, 0);
        path->weight = after.weight;
        path->edges = after.edges;
    }
}

/// One jog of a boundary after its translation: `c[j] += dir` for a prefix or
/// a suffix run of rows, chosen to put the left mass as close to `target` as
/// possible while staying inside the cap window [lo, hi]. With 16-unit bins one
/// row of bins is a fine enough adjustment.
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
        std::vector<double> delta(idx(H), 0.0);
        std::vector<char> ok(idx(H), 0);
        for (std::int64_t j = 0; j < H; ++j) {
            const std::size_t jj = idx(j);
            if (dir > 0) {
                if (c[jj] + 1 <= W - 1) {
                    ok[jj] = 1;
                    delta[jj] = f.mass[idx(j * W + c[jj])];
                }
            } else if (c[jj] - 1 > prev_left[jj]) {
                ok[jj] = 1;
                delta[jj] = -f.mass[idx(j * W + c[jj] - 1)];
            }
        }
        double sum = 0;
        for (std::int64_t r = 0; r < H; ++r) {
            if (!ok[idx(r)]) break;
            sum += delta[idx(r)];
            candidates.push_back({base + sum, dir, 0, r + 1});
        }
        sum = 0;
        for (std::int64_t r = H; r >= 1; --r) {
            if (!ok[idx(r - 1)]) break;
            sum += delta[idx(r - 1)];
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
        c[idx(j)] += best->dir;
    }
    const CutPath after = evaluate_path(f, c, 0);
    path->left = after.left;
    path->weight = after.weight;
    path->edges = after.edges;
}

/// The minimum-weight monotone staircase through a band of columns.
/// `vcost[j][k]` is the vertical edge crossed in row j at band position k,
/// `hpref[j - 1][k]` the horizontal-edge prefix at the band column and
/// `penalty[j][k]` the per-row balance penalty. A step from band position k' to
/// k crosses every horizontal edge between the two columns, so diagonals are
/// charged what they cross; ties go to the shorter step (then to the negative
/// step) through an eps per bin of the step.
void dp_seam(const std::vector<double>& vcost, const std::vector<double>& hpref,
             const std::vector<double>& penalty, std::int64_t H, std::int64_t B,
             double lam, int step, std::vector<int>* band_index) {
    const double eps = 1e-9;
    std::vector<double> dp(idx(B));
    std::vector<double> best(idx(B));
    std::vector<double> cand(idx(B));
    std::vector<int> stepd(idx(B), 0);
    std::vector<int> parent(idx(H * B), 0);
    for (std::int64_t k = 0; k < B; ++k) {
        const std::size_t kk = idx(k);
        dp[kk] = vcost[kk] + lam * penalty[kk];
    }
    for (std::int64_t j = 1; j < H; ++j) {
        const std::size_t row = idx(j * B);
        const std::size_t prow = idx((j - 1) * B);
        best = dp;
        std::fill(stepd.begin(), stepd.end(), 0);
        for (int d = 1; d <= step; ++d) {
            for (std::int64_t k = d; k < B; ++k) {
                const std::size_t kk = idx(k);
                cand[kk] = dp[kk - idx(d)] +
                           std::abs(hpref[prow + kk] - hpref[prow + kk - idx(d)]) +
                           eps * d;
            }
            for (std::int64_t k = d; k < B; ++k) {
                const std::size_t kk = idx(k);
                if (cand[kk] < best[kk]) {
                    best[kk] = cand[kk];
                    stepd[kk] = -d;
                }
            }
            for (std::int64_t k = 0; k + d < B; ++k) {
                const std::size_t kk = idx(k);
                cand[kk] = dp[kk + idx(d)] +
                           std::abs(hpref[prow + kk] - hpref[prow + kk + idx(d)]) +
                           eps * d;
            }
            for (std::int64_t k = 0; k + d < B; ++k) {
                const std::size_t kk = idx(k);
                if (cand[kk] < best[kk]) {
                    best[kk] = cand[kk];
                    stepd[kk] = d;
                }
            }
        }
        for (std::int64_t k = 0; k < B; ++k) {
            const std::size_t kk = idx(k);
            dp[kk] = (best[kk] + vcost[row + kk]) + lam * penalty[row + kk];
            parent[row + kk] = stepd[kk];
        }
    }
    std::int64_t k = 0;
    for (std::int64_t i = 1; i < B; ++i) {
        if (dp[idx(i)] < dp[idx(k)]) k = i;
    }
    band_index->assign(idx(H), 0);
    (*band_index)[idx(H - 1)] = static_cast<int>(k);
    for (std::int64_t j = H - 1; j > 0; --j) {
        k += parent[idx(j * B + k)];
        (*band_index)[idx(j - 1)] = static_cast<int>(k);
    }
}

/// Move every row of `c` right of the previous cut; false when a row would
/// leave the region (column W - 1 is the last a boundary may take).
bool clamp_after(const std::vector<std::int64_t>& prev_left, std::int64_t W,
                 std::vector<std::int64_t>& c) {
    for (std::size_t j = 0; j < c.size(); ++j) {
        c[j] = std::max(c[j], prev_left[j] + 1);
        if (c[j] > W - 1) return false;
    }
    return true;
}

/// The seam candidates of one cut: the cheapest staircases through the band
/// of columns around `c0` (kSeamBand of the side, at least `m` bins from either
/// end and right of the previous cut) for the balance weights of a sweep over
/// lambda and a bisection towards the target, in the order they were first
/// computed. Empty when some row of the band has no column right of the
/// previous cut.
std::vector<CutPath> seam_candidates(const CutFrame& f, std::int64_t budget, double target,
                                     std::int64_t c0, std::int64_t m,
                                     const std::vector<std::int64_t>& prev_left,
                                     std::int64_t prev_min, std::int64_t prev_max) {
    const std::int64_t H = f.H, W = f.W;
    const double total = f.total;
    const std::int64_t band = std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::nearbyint(kSeamBand * static_cast<double>(W))));
    const std::int64_t c_lo = std::max({1 + m, c0 - band, prev_min + 1});
    const std::int64_t c_hi = std::min<std::int64_t>(
        std::max(std::min<std::int64_t>(W - 1 - m, c0 + band), prev_max + 1), W - 1);
    if (c_lo > c_hi) return {};
    const std::int64_t B = c_hi - c_lo + 1;
    std::vector<double> vcost(idx(H * B), 0.0);
    std::vector<double> penalty(idx(H * B), 0.0);
    for (std::int64_t j = 0; j < H; ++j) {
        const double row_mass = f.pre[idx(j * (W + 1) + W)];
        const double tgt = target * row_mass / std::max(total, 1e-12);
        bool legal = false;
        for (std::int64_t k = 0; k < B; ++k) {
            const std::size_t at = idx(j * B + k);
            const std::int64_t c = c_lo + k;
            if (c < prev_left[idx(j)]) {
                vcost[at] = std::numeric_limits<double>::infinity();
            } else {
                legal = true;
                vcost[at] = vertical_edge(f, j, c);
                penalty[at] = std::abs(f.pre[idx(j * (W + 1) + c)] - tgt);
            }
        }
        if (!legal) return {};
    }
    std::vector<double> hpref(idx((H - 1) * B), 0.0);
    for (std::int64_t j = 0; j + 1 < H; ++j) {
        for (std::int64_t k = 0; k < B; ++k) {
            hpref[idx(j * B + k)] = f.hp[idx(j * W + c_lo + k)];
        }
    }
    double vmax = 1.0;
    for (double v : vcost) {
        if (std::isfinite(v)) vmax = std::max(vmax, v);
    }
    const double lam_scale = vmax / std::max(total, 1e-12);
    std::vector<std::pair<double, CutPath>> cache;
    // The left mass of the staircase of one lambda (computed once per lambda).
    auto solve = [&](double lam) -> double {
        for (const auto& entry : cache) {
            if (entry.first == lam) return entry.second.left;
        }
        std::vector<int> band_index;
        dp_seam(vcost, hpref, penalty, H, B, lam, kSeamStep, &band_index);
        std::vector<std::int64_t> c(idx(H));
        for (std::size_t j = 0; j < c.size(); ++j) c[j] = c_lo + band_index[j];
        cache.emplace_back(lam, evaluate_path(f, c, budget));
        return cache.back().second.left;
    };
    // L(lambda) is a step function that can start on either side of the
    // target, so a one-sided expansion may never reach the crossing. Sweep
    // lambda in both directions, then bisect the bracketing interval.
    std::vector<std::pair<double, double>> samples;  // lambda, left
    samples.emplace_back(0.0, solve(0.0));
    for (int k = -14; k <= 14; ++k) {
        const double lam = lam_scale * std::pow(4.0, k);
        samples.emplace_back(lam, solve(lam));
    }
    for (std::size_t i = 0; i + 1 < samples.size(); ++i) {
        const double a = samples[i].second - target;
        const double b = samples[i + 1].second - target;
        if (!((a < 0 && b > 0) || (a > 0 && b < 0))) continue;
        double lo = samples[i].first, hi = samples[i + 1].first;
        double flo = a;
        for (int it = 0; it < 40; ++it) {
            const double mid = 0.5 * (lo + hi);
            const double fm = solve(mid) - target;
            if (fm == 0) break;
            if ((fm < 0) == (flo < 0)) {
                lo = mid;
                flo = fm;
            } else {
                hi = mid;
            }
            if (std::abs(hi - lo) <= 1e-6 * std::max(std::max(std::abs(lo), std::abs(hi)), 1e-300)) {
                break;
            }
        }
        break;
    }
    std::vector<CutPath> out;
    out.reserve(cache.size());
    for (auto& entry : cache) out.push_back(std::move(entry.second));
    return out;
}

/// The per-cut search: the cheapest seam inside the cap window, the straight
/// fallbacks, the guard against blocking the next cut and the aspect guard.
CutPath search_cut(const CutFrame& f, const CutOptions& opts, std::int64_t k_total,
                   std::int64_t k_i, std::int64_t cum, double target,
                   const std::vector<std::int64_t>& prev_left, double prev_mass,
                   double next_target, std::vector<std::string>* notes) {
    const std::int64_t H = f.H, W = f.W;
    const std::int64_t budget = opts.budget;
    if (W < 2 || H < 1) return {};
    const std::int64_t prev_min = *std::min_element(prev_left.begin(), prev_left.end());
    const std::int64_t prev_max = *std::max_element(prev_left.begin(), prev_left.end());
    const std::int64_t m = std::min<std::int64_t>(opts.margin, std::max<std::int64_t>(0, (W - 2) / 2));
    const std::vector<double> axis_mass = column_mass(f);
    const std::int64_t c0 = boundary_at(axis_mass, target, opts.margin);
    if (c0 < 0) return {};

    // The window is the hard cap of every chunk.
    const CountWindow window = count_window(f.total_mass, k_total, cum, k_i, prev_mass, budget,
                                            opts.target);
    auto in_window = [&](const CutPath& p) { return p.left >= window.lo && p.left <= window.hi; };

    // The straight cut at the target's bracket column, refined by one jog into
    // the cap window (the seam candidates are not jogged).
    auto jogged_straight = [&]() -> CutPath {
        const std::int64_t cmin = std::max<std::int64_t>(1 + m, prev_max + 1);
        const std::int64_t b = boundary_bracket(axis_mass, target, cmin, std::max(cmin, W - 1 - m));
        if (b < 0 || b > W - 1) return {};
        CutPath p = evaluate_path(f, std::vector<std::int64_t>(idx(H), b), budget);
        jog_boundary(f, prev_left, target, window, &p);
        return evaluate_path(f, p.c, budget);
    };

    // The cheapest seam inside the cap window wins, the straight cut at the
    // target column among them. The window already keeps every chunk above 0.4
    // of its target and within the cap, so the seam may move mass to follow the
    // sparse tissue; the fair share is only a
    // tie-break, not a band that pins the seam to the quantile.
    std::vector<CutPath> candidates =
        seam_candidates(f, budget, target, c0, m, prev_left, prev_min, prev_max);
    if (!candidates.empty()) {
        std::vector<std::int64_t> c(idx(H), c0);
        if (clamp_after(prev_left, W, c)) {
            candidates.insert(candidates.begin(), evaluate_path(f, c, budget));
            candidates.front().straight = true;
        }
    }
    const CutPath* best = nullptr;
    std::tuple<double, double, double, int> best_key;
    for (const CutPath& p : candidates) {
        if (!(p.left > 0 && p.left < f.total) || !in_window(p)) continue;
        const auto key = std::make_tuple(p.weight, std::abs(p.left - target), -p.fill, p.edges);
        if (!best || key < best_key) {
            best = &p;
            best_key = key;
        }
    }
    CutPath chosen = best ? *best : jogged_straight();
    if (chosen.c.empty()) return {};

    // The cut is clamped to the previous one before the guards, so the balance
    // is computed on the boundary that is really used.
    const bool straight = chosen.straight;
    if (!clamp_after(prev_left, W, chosen.c)) return {};
    chosen = evaluate_path(f, chosen.c, budget);
    chosen.straight = straight;
    if (!in_window(chosen)) {
        const CutPath fallback = jogged_straight();
        if (!fallback.c.empty() && in_window(fallback)) chosen = fallback;
    }

    // A seam whose rightmost bin reaches the next cut's quantile column would
    // push that cut right (every row of the next straight cut must stay right
    // of this boundary), and with 16-unit bins that can overshoot a narrow
    // cap window. Such a seam is replaced by the straight cut, which
    // stays at the floor column and always leaves the next one free.
    if (next_target > 0 && !chosen.straight) {
        const std::int64_t next_floor = boundary_bracket(
            axis_mass, next_target, std::max<std::int64_t>(1 + m, prev_max + 1), W - 1);
        if (next_floor > 0 && *std::max_element(chosen.c.begin(), chosen.c.end()) >= next_floor) {
            const CutPath fallback = jogged_straight();
            if (!fallback.c.empty()) chosen = fallback;
        }
    }

    // The aspect guard: a leaf-sized side keeps a compact shape.
    bool guard = k_i == 1 && occupied_aspect(f, prev_left, chosen.c) > kSeamMaxAspect;
    if (!guard && k_total - cum == 1) {
        const std::vector<std::int64_t> full(idx(H), W);
        guard = occupied_aspect(f, chosen.c, full) > kSeamMaxAspect;
    }
    if (guard) {
        const CutPath fallback = jogged_straight();
        if (!fallback.c.empty() && in_window(fallback)) chosen = fallback;
    }

    return chosen;
}

} // namespace

// ============================================================================
// The seam planner
// ============================================================================

namespace {

/// The cuts of one region: the shape plan's axis and leaves per strip, and one
/// boundary per cut (region-local; for axis 'x' one entry per row, the first
/// bin of the right strip, for 'y' one per column). No boundary: no cut.
struct RegionCuts {
    char axis = 'x';
    std::vector<std::int64_t> leaves;
    std::vector<std::vector<std::int64_t>> boundaries;
};

/// The cuts of one region: the shape plan's strips, cut one after the other.
RegionCuts plan_region_cuts(const PlanItem& region, std::int64_t leaves,
                            const CutOptions& opts, std::vector<std::string>* notes) {
    RegionCuts out;
    const std::int64_t width = region.i1 - region.i0, height = region.j1 - region.j0;
    if (leaves < 2 || width < 2 || height < 2) return out;
    const StripPlan plan = make_strip_plan(leaves, width, height);
    const CutFrame f = make_cut_frame(region, plan.axis);
    std::vector<std::int64_t> prev_left(idx(f.H), 0);
    double prev_mass = 0;
    std::int64_t cum = 0;
    for (std::size_t s = 0; s + 1 < plan.leaves.size(); ++s) {
        const std::int64_t k_i = plan.leaves[s];
        cum += k_i;
        // Every cut targets the cumulative quantile of the plan: a cut that
        // landed a little off is corrected by the next one instead of
        // accumulating a drift.
        const double target = f.total * static_cast<double>(cum) / static_cast<double>(leaves);
        const double next_target = (s + 2 < plan.leaves.size())
            ? f.total * static_cast<double>(cum + plan.leaves[s + 1]) /
                  static_cast<double>(leaves)
            : -1.0;
        CutPath path = search_cut(f, opts, leaves, k_i, cum, target, prev_left, prev_mass,
                                  next_target, notes);
        if (path.c.empty()) {
            notes->push_back("a region of " + std::to_string(leaves) +
                             " leaves has no boundary for cut " + std::to_string(s + 1));
            out.boundaries.clear();
            return out;
        }
        // search_cut returns a boundary right of the previous cut in every
        // row and left of the last column.
        prev_left = path.c;
        prev_mass = path.left;
        out.boundaries.push_back(std::move(path.c));
    }
    out.axis = plan.axis;
    out.leaves = plan.leaves;
    return out;
}

} // namespace

// ============================================================================
// The plan
// ============================================================================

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

std::size_t ChunkPlan::n_chunks_of_section(int section) const {
    return idx(std::count_if(chunks.begin(), chunks.end(),
        [section](const ChunkInfo& c) { return c.section == section; }));
}

namespace {

/// Emit the leaves of one region: recursively cut it until every leaf is one
/// chunk, and write the leaf label to every occupied bin of the leaf.
///
/// `leaves` is the number of chunks the parent planned for this region; the
/// strips keep the shape plan's own leaf counts (a chunk may take more than its
/// fair share, up to the cap `opts.budget`). With `keep_whole` no region is
/// cut. The cut step's diagnostics go to `cut_notes`, the leaves' to `notes`.
void emit_leaves(std::int64_t grid_nx, PlanItem root, std::int64_t leaves,
                 const CutOptions& opts, bool keep_whole, std::int32_t* next_label,
                 std::vector<std::int32_t>* labels, std::vector<std::string>* notes,
                 std::vector<std::string>* cut_notes) {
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
        // A region whose planned chunks are over-full (above the cap, or with
        // an average mass more than halfway from the soft target to the cap,
        // so its cuts have no room for the seams) gets the chunks the soft
        // target asks for. An ordinary soft-target region, including a leaf
        // above the target but below the cap and a region with a seam's slack,
        // keeps the leaf counts its parent gave it.
        const std::int64_t total = std::accumulate(it.mass.begin(), it.mass.end(),
                                                   std::int64_t{0});
        if (total > here * opts.budget ||
            (here > 1 && 2 * total > here * (opts.budget + opts.target))) {
            here = std::max(here, std::max<std::int64_t>(
                1, (total + opts.target - 1) / opts.target));
        }
        RegionCuts cuts;
        if (here > 1 && !keep_whole) cuts = plan_region_cuts(it, here, opts, cut_notes);
        // Every occupied bin's strip: the number of boundaries at or before it
        // (the boundaries of one region increase in every row).
        const std::size_t n_strips = cuts.boundaries.size() + 1;
        std::vector<std::uint32_t> strip_of(it.occupied.size(), 0);
        struct Box { std::int64_t i0, j0, i1, j1; std::int64_t bins = 0; };
        std::vector<Box> boxes(n_strips, Box{w, h, 0, 0});
        for (std::int64_t j = 0; j < h; ++j) {
            for (std::int64_t i = 0; i < w; ++i) {
                const std::size_t b = idx(j * w + i);
                if (!it.occupied[b]) continue;
                const std::int64_t along = cuts.axis == 'x' ? i : j;
                const std::size_t across = idx(cuts.axis == 'x' ? j : i);
                std::uint32_t k = 0;
                while (k + 1 < n_strips && along >= cuts.boundaries[k][across]) ++k;
                strip_of[b] = k;
                Box& box = boxes[k];
                box.i0 = std::min(box.i0, i); box.i1 = std::max(box.i1, i + 1);
                box.j0 = std::min(box.j0, j); box.j1 = std::max(box.j1, j + 1);
                ++box.bins;
            }
        }
        const bool unsplit = n_strips == 1 ||
            std::any_of(boxes.begin(), boxes.end(), [](const Box& box) { return box.bins == 0; });
        if (unsplit) {
            const std::int32_t label = ++(*next_label);
            for (std::int64_t j = 0; j < h; ++j) {
                for (std::int64_t i = 0; i < w; ++i) {
                    if (!it.occupied[idx(j * w + i)]) continue;
                    (*labels)[idx((it.j0 + j) * grid_nx + (it.i0 + i))] = label;
                }
            }
            if (here > 1) {
                notes->push_back("a region of " + std::to_string(here) +
                                 " leaves stayed one chunk (no admissible cut)");
            }
            continue;
        }
        for (std::size_t k = n_strips; k-- > 0;) {
            const Box& box = boxes[k];
            PlanItem strip;
            strip.i0 = it.i0 + box.i0; strip.i1 = it.i0 + box.i1;
            strip.j0 = it.j0 + box.j0; strip.j1 = it.j0 + box.j1;
            const std::int64_t sw = box.i1 - box.i0;
            const std::size_t n = idx(sw * (box.j1 - box.j0));
            strip.mass.assign(n, 0);
            strip.signal.assign(n, 0);
            strip.occupied.assign(n, 0);
            for (std::int64_t j = box.j0; j < box.j1; ++j) {
                for (std::int64_t i = box.i0; i < box.i1; ++i) {
                    const std::size_t src = idx(j * w + i);
                    if (!it.occupied[src] || strip_of[src] != k) continue;
                    const std::size_t dst = idx((j - box.j0) * sw + (i - box.i0));
                    strip.mass[dst] = it.mass[src];
                    strip.signal[dst] = it.signal[src];
                    strip.occupied[dst] = 1;
                }
            }
            stack.push_back(Frame{std::move(strip), cuts.leaves[k]});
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
        base_bin_index(box.box.x_min, grid.bin_um) - grid.origin_x, 0, grid.nx - 1);
    out.i1 = std::clamp<std::int64_t>(
        base_bin_index(box.box.x_max, grid.bin_um) - grid.origin_x, 0, grid.nx - 1);
    out.j0 = std::clamp<std::int64_t>(
        base_bin_index(box.box.y_min, grid.bin_um) - grid.origin_y, 0, grid.ny - 1);
    out.j1 = std::clamp<std::int64_t>(
        base_bin_index(box.box.y_max, grid.bin_um) - grid.origin_y, 0, grid.ny - 1);
    return out;
}

/// Squared distance from the rectangle [x0, x1] x [y0, y1] to the box.
double box_distance_sq(const ChunkHaloBox& box, double x0, double y0, double x1, double y1) {
    const double dx = x1 < box.box.x_min ? box.box.x_min - x1 : (x0 > box.box.x_max ? x0 - box.box.x_max : 0.0);
    const double dy = y1 < box.box.y_min ? box.box.y_min - y1 : (y0 > box.box.y_max ? y0 - box.box.y_max : 0.0);
    return dx * dx + dy * dy;
}

/// Build the halo of every chunk and its CSR from the core sources of the
/// chunk: the bins of its territory and, with a prior segmentation, the boxes
/// of the cells snapped into it. A territory bin is a rectangle, so every
/// molecule within halo_um of a core molecule in it is found by the exact
/// rectangle distance. A snapped cell's source is its own extent, not its
/// whole bins: a bin of the cell outside the chunk's territory can reach up to
/// one bin farther than the cell, so the box is what keeps the halo tight.
/// The halo stays inside the section.
void build_halo(ChunkPlan& plan, const ChunkGrid& grid,
                const std::vector<std::vector<std::int32_t>>& sources,
                const std::vector<std::vector<ChunkHaloBox>>* cell_boxes = nullptr) {
    const std::size_t n_chunks = plan.chunks.size();
    for (auto& c : plan.chunks) {
        c.halo_bins = 0;
        c.halo_molecules = 0;
    }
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
                    std::vector<std::uint8_t> core(idx(bw * bh), 0);
                    for (std::int32_t b : sources[k]) {
                        const std::int64_t i = b % grid.nx - ei0, j = b / grid.nx - ej0;
                        core[idx(j * bw + i)] = 1;
                    }
                    std::vector<double> fx(idx(bw * bh),
                                           std::numeric_limits<double>::infinity());
                    for (std::int64_t j = 0; j < bh; ++j) {
                        for (std::int64_t i = 0; i < bw; ++i) {
                            const std::size_t at = idx(j * bw + i);
                            if (core[at]) fx[at] = 0.0;
                        }
                    }
                    for (std::int64_t j = 0; j < bh; ++j) {
                        double last = -std::numeric_limits<double>::infinity();
                        for (std::int64_t i = 0; i < bw; ++i) {
                            const std::size_t at = idx(j * bw + i);
                            if (core[at]) { last = static_cast<double>(i); continue; }
                            if (last > -std::numeric_limits<double>::infinity()) {
                                const double g = std::max(0.0, static_cast<double>(i) - last - 1.0);
                                fx[at] = g * g;
                            }
                        }
                        double next = std::numeric_limits<double>::infinity();
                        for (std::int64_t i = bw - 1; i >= 0; --i) {
                            const std::size_t at = idx(j * bw + i);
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
                            const std::size_t at = idx(j * bw + i);
                            if (core[at]) continue;  // the chunk's own territory
                            double best = std::numeric_limits<double>::infinity();
                            for (std::int64_t jj = jlo; jj <= jhi; ++jj) {
                                const double g = std::max(
                                    0.0, std::abs(static_cast<double>(j - jj)) - 1.0);
                                const double cand = g * g + fx[idx(jj * bw + i)];
                                best = std::min(best, cand);
                            }
                            if (best * bin2 > h2 + 1e-9) continue;
                            const std::int64_t gi = ei0 + i, gj = ej0 + j;
                            const std::size_t gb = idx(gj * grid.nx + gi);
                            if (grid.section[gb] != info.section) continue;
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
                            const std::size_t gb = idx(j * grid.nx + i);
                            if (grid.section[gb] != info.section) continue;
                            if (plan.map.labels[gb] == static_cast<std::int32_t>(k)) continue;
                            const double x0 = static_cast<double>(grid.origin_x + i) * grid.bin_um;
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
            mass += grid.mass[idx(b)];
        }
        plan.chunks[k - 1].halo_bins = static_cast<std::int64_t>(halo.size());
        plan.chunks[k - 1].halo_molecules = mass;
    }
    plan.near_other_chunk.assign(idx(nbins), 0);
    for (std::size_t k = 1; k <= n_chunks; ++k) {
        for (std::int32_t b : halos[k]) plan.near_other_chunk[idx(b)] = 1;
    }
}

/// Everything after the leaves: the territory, the per-chunk statistics, the
/// exact halo and the halo CSR. Idempotent: the post-split calls it again on
/// the same map (empty bins are cleared and refilled, labels renumbered to
/// 1..n in their previous order).
void finalize_plan(ChunkPlan& plan, const ChunkGrid& grid, const ChunkParams& params,
                   const std::vector<std::int64_t>& section_mass,
                   const std::vector<ChunkGrid::Box>& section_box) {
    std::vector<std::int32_t>& labels = plan.map.labels;
    for (std::size_t b = 0; b < grid.mass.size(); ++b) {
        if (grid.mass[b] <= 0) labels[b] = 0;
    }

    // The sections that were chunked (from the labels, not the stale infos).
    std::set<int> chunked_sections;
    for (std::size_t b = 0; b < labels.size(); ++b) {
        if (labels[b] > 0 && grid.section[b] > 0) chunked_sections.insert(grid.section[b]);
    }

    // The territory: every empty bin inside a chunked section's occupied
    // bounding box gets the chunk of the nearest occupied bin of the section.
    for (int c : chunked_sections) {
        const auto [i0, j0, i1, j1] = section_box[idx(c)];
        if (i1 <= i0 || j1 <= j0) continue;
        const std::int64_t w = i1 - i0, h = j1 - j0;
        std::vector<std::uint8_t> source(idx(w * h), 0);
        std::vector<std::int32_t> label(idx(w * h), 0);
        for (std::int64_t j = 0; j < h; ++j) {
            for (std::int64_t i = 0; i < w; ++i) {
                const std::size_t local = idx(j * w + i);
                const std::size_t global = idx((j0 + j) * grid.nx + (i0 + i));
                label[local] = grid.section[global] == c ? labels[global] : 0;
                if (label[local] > 0) source[local] = 1;
            }
        }
        const std::vector<std::int32_t> nearest = nearest_source(source, w, h);
        for (std::int64_t j = 0; j < h; ++j) {
            for (std::int64_t i = 0; i < w; ++i) {
                const std::size_t local = idx(j * w + i);
                if (label[local] > 0) continue;
                const std::size_t global = idx((j0 + j) * grid.nx + (i0 + i));
                if (grid.section[global] != c) continue;
                const std::int32_t src = nearest[local];
                if (src < 0) continue;
                label[local] = label[idx(src)];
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
    std::vector<std::int32_t> remap(present.empty() ? 1 : idx(*present.rbegin()) + 1, 0);
    std::int32_t next = 0;
    for (std::int32_t l : present) remap[idx(l)] = ++next;
    for (std::int32_t& l : labels) {
        if (l > 0) l = remap[idx(l)];
    }

    plan.chunks.assign(idx(next), ChunkInfo{});
    plan.map.n_chunks = next;
    if (next == 0) return;

    // Chunk statistics from the territory.
    std::vector<std::vector<std::int32_t>> bins_of(idx(next) + 1);
    for (std::int64_t j = 0; j < grid.ny; ++j) {
        for (std::int64_t i = 0; i < grid.nx; ++i) {
            const std::size_t b = idx(j * grid.nx + i);
            const int id = labels[b];
            if (id <= 0) continue;
            auto& info = plan.chunks[idx(id - 1)];
            if (info.section == 0) info.section = grid.section[b];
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
                bins_of[idx(id)].push_back(static_cast<std::int32_t>(b));
            }
        }
    }
    // The chunk id is the plan's order; local ids count within a section.
    std::vector<int> local(idx(grid.section.size() > 0
        ? *std::max_element(grid.section.begin(), grid.section.end()) + 1 : 1), 0);
    for (std::size_t k = 0; k < plan.chunks.size(); ++k) {
        auto& info = plan.chunks[k];
        info.id = static_cast<int>(k) + 1;
        const std::size_t c = idx(std::max(info.section, 0));
        if (c < local.size()) info.local_id = ++local[c];
    }

    // The halo of every chunk from its territory (the union of its bins).
    build_halo(plan, grid, bins_of);

    // Run-time checks of the geometry.
    for (const auto& info : plan.chunks) {
        if (info.core_molecules > params.molecule_budget) {
            plan.notes.push_back(
                "chunk " + std::to_string(info.id) + " (section " +
                std::to_string(info.section) + ") holds " +
                std::to_string(info.core_molecules) + " molecules, above the budget " +
                std::to_string(params.molecule_budget));
        }
    }
    std::int64_t core_sum = 0;
    for (const auto& c : plan.chunks) core_sum += c.core_molecules;
    std::int64_t chunked_grid_mass = 0;
    for (std::size_t b = 0; b < grid.mass.size(); ++b) {
        const std::int32_t c = grid.section[b];
        if (c > 0 && (chunked_sections.count(c) > 0 ||
                      (idx(c) < section_mass.size() &&
                       section_mass[idx(c)] > params.molecule_budget))) {
            chunked_grid_mass += grid.mass[b];
        }
    }
    if (core_sum != chunked_grid_mass) {
        plan.notes.push_back("the chunk cores hold " + std::to_string(core_sum) +
                             " molecules of the " + std::to_string(chunked_grid_mass) +
                             " molecules of the chunked sections");
    }
}

/// The cap of a snap-eligible cell's bounding-box diagonal: the halo h (6 x
/// scale by default). A cell larger than the smoothing scale cannot be moved
/// without distorting a chunk.
double prior_cell_cap(double halo_um) { return halo_um > 0 ? halo_um : 2.0 * kChunkBinUm; }

/// Classify every prior cell once: real assigned labels, one tissue section, a
/// bounded box, a bounded molecule count and a complete bin list are eligible.
/// The status is the reason a cell keeps the geometric rule otherwise.
void classify_prior_cells(const ChunkPriorInput& in, const ChunkParams& params, double halo_um,
                          std::vector<std::uint8_t>* eligible,
                          std::vector<ChunkPriorStatus>* status) {
    const double cap = prior_cell_cap(halo_um);
    const std::int64_t mass_cap = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor(
               kChunkPriorCellMassFraction * static_cast<double>(params.molecule_budget))));
    eligible->assign(in.cells.size(), 0);
    status->assign(in.cells.size(), ChunkPriorStatus::NotEvaluated);
    for (std::size_t i = 0; i < in.cells.size(); ++i) {
        const ChunkPriorCell& cell = in.cells[i];
        ChunkPriorStatus why = ChunkPriorStatus::Snapped;
        if (cell.molecules <= 0) {
            why = ChunkPriorStatus::NoMolecules;
        } else if (cell.crosses_sections) {
            why = ChunkPriorStatus::CrossingSections;
        } else if (cell.bin_overflow || cell.diagonal() > cap + 1e-9) {
            why = ChunkPriorStatus::TooLarge;
        } else if (cell.molecules > mass_cap) {
            why = ChunkPriorStatus::TooManyMolecules;
        }
        (*status)[i] = why;
        (*eligible)[i] = why == ChunkPriorStatus::Snapped ? 1 : 0;
    }
}

/// Snap every eligible cell whole into one chunk, recompute the actual core and
/// halo counts of every chunk (the store's rows, not the bin territory) and
/// rebuild the halo with the snapped cells' own boxes as extra core sources.
///
/// The chunk is the one of the cell centroid's bin; when that bin is unlabelled
/// or belongs to another section, the chunk that holds most of the cell's own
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
    std::vector<std::int64_t> removed(idx(n_chunks) + 1, 0);
    std::vector<std::int64_t> removed_out(idx(n_chunks) + 1, 0);
    std::vector<std::int64_t> added(idx(n_chunks) + 1, 0);
    results->assign(in.cells.size(), ChunkPriorCellResult{});
    std::vector<std::vector<std::int32_t>> sources(idx(n_chunks) + 1);
    std::vector<std::vector<ChunkHaloBox>> cell_boxes(idx(n_chunks) + 1);
    // Only occupied bins are halo sources, as in finalize_plan and the store's
    // probe: an empty territory bin holds no molecule to reach from.
    for (std::int64_t j = 0; j < grid.ny; ++j) {
        for (std::int64_t i = 0; i < grid.nx; ++i) {
            const std::size_t b = idx(j * grid.nx + i);
            const int label = plan.map.labels[b];
            if (label > 0 && label <= n_chunks && grid.mass[b] > 0) {
                sources[idx(label)].push_back(static_cast<std::int32_t>(b));
            }
        }
    }

    for (std::size_t ci = 0; ci < in.cells.size(); ++ci) {
        const ChunkPriorCell& cell = in.cells[ci];
        ChunkPriorCellResult& r = (*results)[ci];
        r.section = cell.section;
        r.prior_index = cell.prior_index;
        r.status = status[ci];
        if (!eligible[ci]) continue;

        // The cell centroid's bin, then the majority of the cell's own bins.
        int chunk = 0;
        const std::int64_t bin = grid.index_of(cell.cx, cell.cy);
        if (bin >= 0) {
            const int label = plan.map.labels[idx(bin)];
            if (label > 0 && label <= n_chunks &&
                plan.chunks[idx(label - 1)].section == cell.section) {
                chunk = label;
            }
        }
        if (chunk == 0) {
            std::array<std::pair<std::int64_t, int>, 20> counts{};
            std::size_t n = 0;
            for (std::int64_t b = cell.bin_begin; b < cell.bin_end; ++b) {
                const std::int32_t bindex = in.bins[idx(b)];
                if (bindex < 0) continue;
                const int label = plan.map.labels[idx(bindex)];
                if (label <= 0 || label > n_chunks) continue;
                if (plan.chunks[idx(label - 1)].section !=
                    cell.section) continue;
                const std::int64_t count = in.bin_counts[idx(b)];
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
        added[idx(chunk)] += cell.molecules;
        // The chunk's box must cover its core rows, including a snapped cell
        // that reaches outside the geometric territory (the fits and the NCV
        // projection use the boxes for their order keys).
        ChunkInfo& info = plan.chunks[idx(chunk - 1)];
        info.x_min = std::min(info.x_min, cell.x_min);
        info.x_max = std::max(info.x_max, cell.x_max);
        info.y_min = std::min(info.y_min, cell.y_min);
        info.y_max = std::max(info.y_max, cell.y_max);
        for (std::int64_t b = cell.bin_begin; b < cell.bin_end; ++b) {
            const std::int32_t bindex = in.bins[idx(b)];
            if (bindex < 0) continue;
            const int label = plan.map.labels[idx(bindex)];
            if (label <= 0 || label > n_chunks) continue;
            const std::int64_t count = in.bin_counts[idx(b)];
            removed[idx(label)] += count;
            if (label != chunk) {
                // The cell is core in `chunk` but sits in another chunk's bin:
                // its molecules are halo of the bin's chunk.
                removed_out[idx(label)] += count;
            }
        }
        // The halo of the chunk must cover the cell's own extent: its
        // bounding box, not the whole bins it occupies.
        ChunkHaloBox box;
        box.chunk = chunk;
        box.box.x_min = cell.x_min;
        box.box.x_max = cell.x_max;
        box.box.y_min = cell.y_min;
        box.box.y_max = cell.y_max;
        cell_boxes[idx(chunk)].push_back(box);
    }

    for (int k = 1; k <= n_chunks; ++k) {
        ChunkInfo& info = plan.chunks[idx(k - 1)];
        const std::int64_t actual = info.core_molecules -
            removed[idx(k)] + added[idx(k)];
        info.core_molecules = std::max<std::int64_t>(0, actual);
    }
    build_halo(plan, grid, sources, &cell_boxes);
    // The territory bins are not halo targets in build_halo (they are core),
    // but a snapped cell assigned elsewhere can leave molecules in them: those
    // rows are halo of the bin's chunk. Add their exact count; the cell-box
    // targets above are whole bins, so they are an upper bound of their rows.
    for (int k = 1; k <= n_chunks; ++k) {
        plan.chunks[idx(k - 1)].halo_molecules +=
            removed_out[idx(k)];
    }

    // The snapped cells' own boxes as a bin -> entries CSR, for the exact halo
    // test of the store: a molecule is in the halo of a snapped cell when it
    // is within halo_um of the cell's box, not of the whole bin the box
    // overlaps. The box can lie outside its chunk's territory.
    const std::int64_t nbins = grid.n_bins();
    plan.snapped_offsets.assign(idx(nbins) + 1, 0);
    for (int k = 1; k <= n_chunks; ++k) {
        for (const ChunkHaloBox& box : cell_boxes[idx(k)]) {
            const ChunkBoxBins b = box_bins(box, grid);
            for (std::int64_t j = b.j0; j <= b.j1; ++j) {
                for (std::int64_t i = b.i0; i <= b.i1; ++i) {
                    if (i < 0 || i >= grid.nx || j < 0 || j >= grid.ny) continue;
                    const std::size_t gb = idx(j * grid.nx + i);
                    plan.snapped_offsets[gb + 1]++;
                }
            }
        }
    }
    for (std::int64_t b = 0; b < nbins; ++b) {
        plan.snapped_offsets[idx(b) + 1] +=
            plan.snapped_offsets[idx(b)];
    }
    plan.snapped_chunks.assign(idx(plan.snapped_offsets.back()), 0);
    plan.snapped_boxes.assign(idx(plan.snapped_offsets.back()),
                              ChunkHaloBox{});
    std::vector<std::int32_t> snapped_cursor(plan.snapped_offsets.begin(),
                                             plan.snapped_offsets.end() - 1);
    for (int k = 1; k <= n_chunks; ++k) {
        for (const ChunkHaloBox& box : cell_boxes[idx(k)]) {
            const ChunkBoxBins b = box_bins(box, grid);
            for (std::int64_t j = b.j0; j <= b.j1; ++j) {
                for (std::int64_t i = b.i0; i <= b.i1; ++i) {
                    if (i < 0 || i >= grid.nx || j < 0 || j >= grid.ny) continue;
                    const std::size_t gb = idx(j * grid.nx + i);
                    const std::size_t at = idx(snapped_cursor[gb]++);
                    plan.snapped_chunks[at] = k;
                    plan.snapped_boxes[at] = box;
                    // A molecule of the cell in a bin of another chunk is in
                    // that chunk's halo.
                    if (plan.map.labels[gb] != k) plan.near_other_chunk[gb] = 1;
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
            case ChunkPriorStatus::CrossingSections: ++stats.left_crossing_sections; break;
            case ChunkPriorStatus::NoMolecules: ++stats.left_no_molecules; break;
            case ChunkPriorStatus::NoChunk: ++stats.left_no_chunk; break;
            case ChunkPriorStatus::NotEvaluated: break;
        }
        if (!eligible[ci]) continue;
        std::array<std::int32_t, 20> labels{};
        std::size_t n = 0;
        for (std::int64_t b = in.cells[ci].bin_begin; b < in.cells[ci].bin_end; ++b) {
            const std::int32_t bindex = in.bins[idx(b)];
            if (bindex < 0) continue;
            const int label = plan.map.labels[idx(bindex)];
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
                                  double scale, const ChunkPriorInput* prior_cells,
                                  bool calibrate);

ChunkPlan plan_chunks(const ChunkGrid& grid, const ChunkParams& params, double scale,
                      const ChunkPriorInput* prior_cells) {
    return plan_chunks_impl(grid, params, scale, prior_cells, true);
}

static ChunkPlan plan_chunks_impl(const ChunkGrid& grid, const ChunkParams& params,
                                  double scale, const ChunkPriorInput* prior_cells,
                                  bool calibrate) {
    if (!(params.molecule_budget > 0)) {
        throw std::invalid_argument("chunk plan: the molecule budget must be positive");
    }
    if (!(grid.bin_um > 0) || !std::isfinite(grid.bin_um)) {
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
        plan.halo_um = kChunkHaloFactor * scale;
    }
    plan.halo_bins = plan.halo_um > 0
        ? static_cast<int>(std::ceil(plan.halo_um / grid.bin_um)) + 1 : 0;
    plan.margin_bins = plan.halo_um > 0
        ? static_cast<int>(std::ceil(4.0 * plan.halo_um / grid.bin_um)) : 0;
    // The plan aims at `target` molecules per chunk and lets the seams move
    // mass up to `molecule_budget`; no target means the budget itself.
    const std::int64_t target = params.target_molecules > 0 ? params.target_molecules
                                                            : params.molecule_budget;
    const CutOptions cut_opts{params.molecule_budget, target, plan.margin_bins};
    const auto keep_single = [&params](int section) {
        return std::find(params.single_chunk_sections.begin(),
                         params.single_chunk_sections.end(), section) !=
               params.single_chunk_sections.end();
    };


    const std::vector<std::int64_t> section_mass = grid.section_masses();
    const std::vector<ChunkGrid::Box> section_box = grid.section_boxes();
    const std::int32_t max_section = static_cast<std::int32_t>(section_mass.size()) - 1;

    // The prior-cell geometry: classified once, then used by the snapping after
    // every plan (including the post-halo splits).
    const bool snap_cells = prior_cells != nullptr && !prior_cells->cells.empty();
    std::vector<std::uint8_t> prior_eligible;
    std::vector<ChunkPriorStatus> prior_status;
    std::vector<ChunkPriorCellResult> prior_results;
    if (snap_cells) {
        classify_prior_cells(*prior_cells, params, plan.halo_um, &prior_eligible,
                             &prior_status);
    }

    plan.map.base_bin = grid.bin_um;
    plan.map.origin_x = grid.origin_x;
    plan.map.origin_y = grid.origin_y;
    plan.map.nx = grid.nx;
    plan.map.ny = grid.ny;
    plan.map.labels.assign(idx(grid.n_bins()), 0);

    std::int32_t next_label = 0;
    for (std::int32_t c = 1; c <= max_section; ++c) {
        if (section_mass[idx(c)] <= params.molecule_budget &&
            !params.chunk_every_section) {
            continue;
        }
        const auto [i0, j0, i1, j1] = section_box[idx(c)];
        if (i1 <= i0 || j1 <= j0) {
            plan.notes.push_back("section " + std::to_string(c) +
                                 " is above the budget but has no occupied bin");
            continue;
        }
        PlanItem root = extract_item(grid, i0, j0, i1, j1);
        // The root mask keeps only the bins of this section.
        for (std::int64_t j = 0; j < j1 - j0; ++j) {
            for (std::int64_t i = 0; i < i1 - i0; ++i) {
                const std::size_t local = idx(j * (i1 - i0) + i);
                const std::size_t global = idx((j0 + j) * grid.nx + (i0 + i));
                if (grid.section[global] != c) {
                    root.occupied[local] = 0;
                    root.mass[local] = 0;
                    root.signal[local] = 0;
                }
            }
        }
        const bool keep = keep_single(c);
        const std::int64_t roots = keep ? 1 : std::max<std::int64_t>(1,
            static_cast<std::int64_t>(std::ceil(
                   static_cast<double>(section_mass[idx(c)]) /
                   static_cast<double>(target))));
        std::vector<std::string> cut_notes;
        emit_leaves(grid.nx, std::move(root), roots, cut_opts, keep,
                    &next_label, &plan.map.labels, &plan.notes, &cut_notes);
        for (const auto& note : cut_notes) {
            plan.notes.push_back("section " + std::to_string(c) + ": " + note);
        }
    }
    finalize_plan(plan, grid, params, section_mass, section_box);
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
                replanned_params.target_molecules = std::max<std::int64_t>(
                    1, std::min(target, static_cast<std::int64_t>(std::floor(
                                            kChunkSoftTarget * static_cast<double>(calibrated)))));
                ChunkPlan replanned = plan_chunks_impl(
                    grid, replanned_params, scale, prior_cells, false);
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
    // The memory limit's cap is on a chunk's core + halo. The plan's core cap
    // already reserves a halo share, but a chunk whose actual halo is larger
    // is split again here (and the territory and halo are rebuilt).
    if (params.row_budget > 0) {
        for (int round = 1; round <= 8 && !plan.chunks.empty(); ++round) {
            std::vector<int> offenders;
            for (const auto& info : plan.chunks) {
                if (info.core_molecules + info.halo_molecules > params.row_budget) {
                    offenders.push_back(info.id);
                }
            }
            if (offenders.empty()) break;
            std::int64_t split = 0;
            std::vector<std::string> cut_notes;
            for (int id : offenders) {
                if (id <= 0 || idx(id) > plan.chunks.size()) continue;
                // The occupied bins of the chunk.
                std::vector<std::int32_t> bins;
                std::int64_t i0 = grid.nx, j0 = grid.ny, i1 = 0, j1 = 0;
                for (std::int64_t j = 0; j < grid.ny; ++j) {
                    for (std::int64_t i = 0; i < grid.nx; ++i) {
                        const std::size_t b = idx(j * grid.nx + i);
                        if (plan.map.labels[b] != id || grid.mass[b] <= 0) continue;
                        bins.push_back(static_cast<std::int32_t>(b));
                        i0 = std::min(i0, i); i1 = std::max(i1, i + 1);
                        j0 = std::min(j0, j); j1 = std::max(j1, j + 1);
                    }
                }
                if (bins.size() < 2 || i1 <= i0 || j1 <= j0) continue;
                if (keep_single(plan.chunks[idx(id - 1)].section)) continue;
                const std::int64_t core = plan.chunks[idx(id - 1)].core_molecules;
                std::int64_t children = std::max<std::int64_t>(
                    2, static_cast<std::int64_t>(std::ceil(
                           static_cast<double>(core) / static_cast<double>(target))));
                children = std::max<std::int64_t>(children, static_cast<std::int64_t>(std::ceil(
                                  static_cast<double>(core) /
                                  static_cast<double>(params.molecule_budget))));
                children = std::min<std::int64_t>(children,
                                                  static_cast<std::int64_t>(bins.size()));
                if (children < 2) continue;
                PlanItem item = extract_item(grid, i0, j0, i1, j1);
                // Keep only this chunk's occupied bins.
                for (std::int64_t j = 0; j < j1 - j0; ++j) {
                    for (std::int64_t i = 0; i < i1 - i0; ++i) {
                        const std::size_t local = idx(j * (i1 - i0) + i);
                        const std::size_t global = idx((j0 + j) * grid.nx + (i0 + i));
                        if (plan.map.labels[global] != id || grid.mass[global] <= 0) {
                            item.occupied[local] = 0;
                            item.mass[local] = 0;
                            item.signal[local] = 0;
                        }
                    }
                }
                const std::int32_t before = next_label;
                emit_leaves(grid.nx, std::move(item), children, cut_opts, false,
                            &next_label, &plan.map.labels, &plan.notes, &cut_notes);
                // A region that admits no cut is re-emitted as one leaf with a
                // new label: one label, not a split.
                if (next_label - before >= 2) split++;
            }
            // Nothing was split: the same chunk would be tried again with the
            // same result, so stop without a note.
            if (split == 0) break;
            plan.notes.push_back(
                "split " + std::to_string(split) + " chunk(s) again after the exact halo: "
                "core + halo above the row cap of " +
                std::to_string(params.row_budget) + " molecules (round " +
                std::to_string(round) + ")");
            for (const auto& note : cut_notes) {
                plan.notes.push_back("split: " + note);
            }
            plan.split_rounds = round;
            plan.split_chunks += split;
            finalize_plan(plan, grid, params, section_mass, section_box);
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

void ChunkHaloProbe::chunks_near(double x, double y, std::vector<int>& out) const {
    out.clear();
    if (!plan_ || offsets_.empty() || !(plan_->halo_um > 0)) return;
    const ChunkPlan& plan = *plan_;
    const double bin = plan.grid.bin_um;
    const double h2 = plan.halo_um * plan.halo_um;
    const std::int64_t ci = static_cast<std::int64_t>(std::floor(x / bin)) - plan.grid.origin_x;
    const std::int64_t cj = static_cast<std::int64_t>(std::floor(y / bin)) - plan.grid.origin_y;
    auto seen = [&](int chunk) {
        return std::find(out.begin(), out.end(), chunk) != out.end();
    };
    for (const auto& off : offsets_) {
        const std::int64_t i = ci + off[0];
        const std::int64_t j = cj + off[1];
        if (i < 0 || i >= plan.map.nx || j < 0 || j >= plan.map.ny) continue;
        const std::size_t b = idx(j * plan.map.nx + i);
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
            const int chunk = plan.snapped_chunks[idx(h)];
            if (seen(chunk)) continue;
            const ChunkHaloBox& box = plan.snapped_boxes[idx(h)];
            if (box_distance_sq(box, x, y, x, y) <= h2 + 1e-9) out.push_back(chunk);
        }
    }
}

// ============================================================================
// Detection -> plan grid
// ============================================================================

ChunkGrid chunk_grid_from_detection(const DensityGrid& density16,
                                    const SectionDetection& detection) {
    ChunkGrid g;
    g.bin_um = density16.bin_size();
    g.origin_x = density16.origin_x;
    g.origin_y = density16.origin_y;
    g.nx = density16.nx;
    g.ny = density16.ny;
    g.mass.assign(density16.counts.begin(), density16.counts.end());
    const DensityGrid& signal = detection.masked ? *detection.masked : density16;
    g.signal.assign(signal.counts.begin(), signal.counts.end());
    g.section.assign(idx(g.n_bins()), 0);
    for (std::int64_t j = 0; j < g.ny; ++j) {
        for (std::int64_t i = 0; i < g.nx; ++i) {
            const double x = (static_cast<double>(g.origin_x + i) + 0.5) * g.bin_um;
            const double y = (static_cast<double>(g.origin_y + j) + 0.5) * g.bin_um;
            g.section[idx(j * g.nx + i)] = detection.map.section_of(x, y);
        }
    }
    return g;
}

namespace {

/// The named row of one of the model tables.
template <class Table>
const typename Table::value_type* find_stage(const Table& table, const std::string& stage) {
    for (const auto& model : table) {
        if (stage == model.stage) return &model;
    }
    return nullptr;
}

/// A stage of another dimension than `dims` does not apply.
bool stage_applies(const ChunkStageModel& stage, int dims) {
    return stage.dims == 0 || dims == 0 || stage.dims == dims;
}

}  // namespace

double chunk_stage_wide_row_bytes(const ChunkStageModel& stage, std::int64_t chunk_rows) {
    return (chunk_rows > kMaxNarrowMolecules ? stage.wide_id_bytes_per_row : 0.0) +
           (chunk_rows > kMaxNarrowPartitionMolecules ? stage.wide_partition_bytes_per_row : 0.0);
}

std::int64_t chunk_stage_peak_bytes(const ChunkStageModel& stage, std::int64_t rows,
                                    std::int64_t cells, int dims, std::int64_t n_genes,
                                    std::int64_t chunk_rows, bool has_prior,
                                    std::int64_t halo_rows, std::int64_t chunks,
                                    std::int64_t prior_labels, int spatial_k,
                                    int basis_sample_size) {
    if (!stage_applies(stage, dims)) return -1;
    const double g = static_cast<double>(std::max<std::int64_t>(n_genes, 0));
    double g2_base = g;
    if (stage.gene_squared_max > 0) {
        if (stage.gene_squared_dense_only && g > stage.gene_squared_max) g2_base = 0.0;
        else g2_base = std::min(g, static_cast<double>(stage.gene_squared_max));
    }
    const std::int64_t rows_capped =
        stage.cap_section_rows > 0 ? std::min(rows, stage.cap_section_rows) : rows;
    std::int64_t cells_capped = stage.cap_cells > 0 ? std::min(cells, stage.cap_cells) : cells;
    if (stage.cap_cells_per_row > 0.0) {
        cells_capped = std::min(cells_capped, static_cast<std::int64_t>(std::ceil(
                                                  stage.cap_cells_per_row * static_cast<double>(rows))));
    }
    const std::int64_t halo_capped =
        stage.cap_halo_rows > 0 ? std::min(halo_rows, stage.cap_halo_rows) : halo_rows;
    const std::int64_t cr_raw = chunk_rows >= 0 ? chunk_rows : rows;
    const std::int64_t cr_capped =
        stage.cap_chunk_rows > 0 ? std::min(cr_raw, stage.cap_chunk_rows) : cr_raw;
    const double cr = static_cast<double>(cr_capped);
    const double bounded =
        stage.bounded_rows > 0
            ? static_cast<double>(std::min(rows, stage.bounded_rows))
            : 0.0;
    const double prior_tables =
        has_prior ? stage.bytes_per_prior_label * static_cast<double>(
                        std::max<std::int64_t>(prior_labels, 0))
                  : 0.0;
    // The molecule-ID width of the chunk the stage holds: a per-chunk stage's
    // rows, a section-wide stage's largest chunk.
    const double wide = chunk_stage_wide_row_bytes(stage, cr_raw) * static_cast<double>(cr_raw);
    // The graph-clustering stage holds at most min(rows, basis sample) anchors,
    // each with up to min(spatial_k, genes) neighbourhood count entries.
    const double anchors = static_cast<double>(std::min<std::int64_t>(
        rows_capped, std::max<std::int64_t>(basis_sample_size, 0)));
    const double anchor_slots = static_cast<double>(std::min<std::int64_t>(
        std::max(spatial_k, 0), std::max<std::int64_t>(n_genes, 0)));
    const double anchor_phase = std::max(
        stage.bytes_per_anchor * anchors,
        stage.bytes_per_anchor_neighbour * anchors * anchor_slots);
    const double own = stage.bytes_per_row * static_cast<double>(rows_capped) +
                       stage.bytes_per_chunk_row * cr + wide +
                       stage.bytes_per_halo_row * static_cast<double>(halo_capped) +
                       stage.bytes_per_chunk * static_cast<double>(chunks) +
                       stage.bytes_per_cell * static_cast<double>(cells_capped) +
                       stage.bounded_row_bytes * bounded + prior_tables + anchor_phase;
    // The fixed blocks are paid on top of the stage's own work: what the stage
    // allocates whatever its rows (the fits' gene matrices) and what the
    // process still holds from the section before it.
    const double floor = stage.floor_bytes +
                         stage.bytes_per_gene_squared * g2_base * g2_base +
                         (has_prior ? stage.bytes_with_prior : 0.0);
    return static_cast<std::int64_t>(std::llround(floor + own));
}

double chunk_stage_fixed_bytes(const ChunkStageModel& stage, std::int64_t n_genes,
                               bool has_prior, std::int64_t prior_labels) {
    const double g = static_cast<double>(std::max<std::int64_t>(n_genes, 0));
    double g2_base = g;
    if (stage.gene_squared_max > 0) {
        if (stage.gene_squared_dense_only && g > stage.gene_squared_max) g2_base = 0.0;
        else g2_base = std::min(g, static_cast<double>(stage.gene_squared_max));
    }
    return stage.floor_bytes +
           stage.bytes_per_gene_squared * g2_base * g2_base +
           (has_prior ? stage.bytes_with_prior +
                            stage.bytes_per_prior_label *
                                static_cast<double>(std::max<std::int64_t>(prior_labels, 0))
                      : 0.0);
}

const ChunkStageModel& chunk_stage_model(const std::string& stage) {
    const ChunkStageModel* model = find_stage(kChunkStageModels, stage);
    if (model == nullptr) model = find_stage(kSectionWideStageModels, stage);
    if (model == nullptr) {
        throw std::invalid_argument("chunk memory model: no stage '" + stage + "'");
    }
    return *model;
}

bool chunk_stage_gate_open(const ChunkStageModel& stage, const ChunkModelInputs& inputs,
                           bool multi_chunk_section, bool multi_section) {
    switch (stage.gate) {
    case ChunkStageGate::Always: return true;
    case ChunkStageGate::NcvAny: return inputs.ncv_colors;
    case ChunkStageGate::NcvFast: return inputs.ncv_colors && !inputs.ncv_full;
    case ChunkStageGate::NcvFull: return inputs.ncv_colors && inputs.ncv_full;
    case ChunkStageGate::Plot: return inputs.plot;
    case ChunkStageGate::GraphClustering: return inputs.graph_clustering;
    case ChunkStageGate::MrfClustering:
        return inputs.mrf_clustering && !inputs.graph_clustering;
    case ChunkStageGate::MultiChunk: return multi_chunk_section;
    case ChunkStageGate::MultiSection: return multi_section;
    }
    return true;
}

ChunkModelInputs chunk_model_inputs(const RunOptions& opts, int n_genes, int n_dims, bool plot) {
    ChunkModelInputs in;
    in.n_genes = std::max(n_genes, 0);
    in.dims = n_dims;
    in.ncv_colors = opts.plotting.ncv_method != "no";
    in.ncv_full = opts.plotting.ncv_method == "full";
    in.plot = plot;
    in.expected_counts = opts.segmentation.expected_counts;
    in.graph_clustering = opts.segmentation.cluster_method == ClusterMethod::Louvain ||
                          opts.segmentation.cluster_method == ClusterMethod::Leiden;
    in.mrf_clustering = opts.segmentation.cluster_method == ClusterMethod::Mrf;
    in.prior = opts.prior.type != PriorInputType::None;
    const int default_clusters = in.mrf_clustering ? 4 : 10;
    in.n_clusters = opts.segmentation.n_clusters > 0 ? opts.segmentation.n_clusters
                                                     : default_clusters;
    in.basis_sample_size = std::max(opts.segmentation.cluster_basis_sample_size, 0);
    if (opts.plotting.gene_composition_neighborhood > 0) {
        in.spatial_k = opts.plotting.gene_composition_neighborhood;
    } else if (opts.molecules.min_molecules_per_cell > 0) {
        // The run resolves the automatic NCV/clustering neighbourhood with the
        // same default_param_value rule (the plotting options may not be filled
        // yet at option-check time or under -m auto).
        in.spatial_k = default_param_value("composition_neighborhood",
                                           opts.molecules.min_molecules_per_cell, -1, n_genes);
    }
    return in;
}

ChunkEmLoopResidency plan_chunk_em_residency(
    std::int64_t memory_limit_bytes, double stream_bytes_per_row,
    std::int64_t largest_rows, const std::vector<std::int64_t>& chunk_probability_bytes,
    const std::vector<std::int64_t>& chunk_resident_bytes,
    const std::vector<std::int64_t>& chunk_stream_bytes, int probabilities_mode,
    int chunks_mode) {
    ChunkEmLoopResidency out;
    out.limit_bytes = std::max<std::int64_t>(0, memory_limit_bytes);
    out.streamed_bytes = static_cast<std::int64_t>(
        std::llround(stream_bytes_per_row * static_cast<double>(largest_rows)));
    out.probabilities_resident.assign(chunk_probability_bytes.size(), 0);
    out.chunk_resident.assign(chunk_resident_bytes.size(), 0);
    for (const std::int64_t bytes : chunk_probability_bytes) out.probabilities_bytes += bytes;
    for (std::size_t c = 0; c < chunk_resident_bytes.size(); ++c) {
        out.chunk_bytes += chunk_resident_bytes[c];
        out.chunk_stream_bytes +=
            c < chunk_stream_bytes.size() ? chunk_stream_bytes[c] : chunk_resident_bytes[c];
    }
    // A negative or absent limit has no budget: the caller's fallback decides.
    // The classes are reported as streamed (the fallback may keep them).
    if (memory_limit_bytes <= 0) {
        out.streamed_read_bytes = out.probabilities_bytes + out.chunk_stream_bytes;
        return out;
    }
    out.planned = true;
    out.budget_bytes = std::max<std::int64_t>(
        0, memory_limit_bytes - kChunkEmResidencyReserve - out.streamed_bytes -
               static_cast<std::int64_t>(std::llround(
                   kChunkEmFloorBytesPerRow * static_cast<double>(largest_rows))));
    std::int64_t used = 0;
    // 1./3. The probabilities, chunk by chunk: each resident byte saves a read
    // and a write per iteration.
    if (probabilities_mode == 1) {
        std::fill(out.probabilities_resident.begin(), out.probabilities_resident.end(), 1);
        used += out.probabilities_bytes;
    } else if (probabilities_mode != 0) {
        for (std::size_t c = 0; c < chunk_probability_bytes.size(); ++c) {
            const std::int64_t bytes = chunk_probability_bytes[c];
            if (bytes == 0 || used + bytes > out.budget_bytes) continue;
            out.probabilities_resident[c] = 1;
            used += bytes;
        }
    }
    for (std::size_t c = 0; c < chunk_probability_bytes.size(); ++c) {
        if (!out.probabilities_resident[c]) continue;
        out.resident_probability_bytes += chunk_probability_bytes[c];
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
            const std::int64_t bytes = chunk_resident_bytes[c];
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
            out.streamed_read_bytes +=
                c < chunk_stream_bytes.size() ? chunk_stream_bytes[c] : chunk_resident_bytes[c];
        }
    }
    out.streamed_read_bytes += out.probabilities_bytes - out.resident_probability_bytes;
    return out;
}

namespace {

// The EM files' bytes per (core + halo) row the dry run quotes as the read
// per iteration; the resident sets and the streamed working set come from the
// stage model rows. The files were measured on the 25.1 M crop
// (`chunk-<id>.mrfg` 26.1 B/row, `.mrf` 4.06, `.nzg` 30.4).
constexpr double kEmMrfGraphFileBytesPerRow = 26.1;
constexpr double kEmMrfInputFileBytesPerRow = 4.1;
constexpr double kEmNoiseCacheFileBytesPerRow = 30.4;
constexpr std::int64_t kEmMrfProbabilityBytesPerCluster = 4;
constexpr std::int64_t kEmNoisePosteriorBytesPerRow = 2;

/// The per-chunk inputs of one EM loop, built from its stage model row: the
/// probabilities (4 B per MRF cluster per row, 2 B per noise row), the bytes a
/// chunk's cache/graph takes when resident (the stage's `em_resident_bytes`
/// plus its prior extra), and the streamed bytes of one iteration.
struct EmLoopInputs {
    std::vector<std::int64_t> probabilities;
    std::vector<std::int64_t> resident;
    std::vector<std::int64_t> stream;
};

EmLoopInputs em_loop_inputs(const ChunkStageModel& stage,
                            const std::vector<std::int64_t>& chunk_rows,
                            const ChunkModelInputs& inputs) {
    const bool mrf = stage.bytes_per_gene_squared > 0.0;
    const int n_clusters = std::max(1, inputs.n_clusters);
    const double resident_per_row =
        stage.em_resident_bytes + (inputs.prior ? stage.em_resident_prior_extra : 0.0);
    EmLoopInputs out;
    out.probabilities.reserve(chunk_rows.size());
    out.resident.reserve(chunk_rows.size());
    out.stream.reserve(chunk_rows.size());
    for (const std::int64_t rows : chunk_rows) {
        out.probabilities.push_back(
            rows * (mrf ? static_cast<std::int64_t>(n_clusters) * kEmMrfProbabilityBytesPerCluster
                        : kEmNoisePosteriorBytesPerRow));
        const std::int64_t res = static_cast<std::int64_t>(
            std::llround(resident_per_row * static_cast<double>(rows)));
        out.resident.push_back(res);
        out.stream.push_back(res);
    }
    return out;
}

}  // namespace

ChunkEmResidencyPlan chunk_em_residency_plan(const ChunkPlan& plan, int section,
                                             int n_clusters, std::int64_t memory_limit_bytes,
                                             bool has_prior) {
    ChunkEmResidencyPlan out;
    if (n_clusters < 1) n_clusters = 1;
    ChunkModelInputs inputs;
    inputs.n_clusters = n_clusters;
    inputs.prior = has_prior;
    std::vector<std::int64_t> chunk_rows;
    for (const auto& chunk : plan.chunks) {
        if (section != 0 && chunk.section != section) continue;
        chunk_rows.push_back(chunk.core_molecules + chunk.halo_molecules);
    }
    for (const std::int64_t rows : chunk_rows) {
        out.largest_rows = std::max(out.largest_rows, rows);
        out.total_rows += rows;
    }
    const ChunkStageModel& mrf_stage = chunk_stage_model("MRF fit");
    const ChunkStageModel& noise_stage = chunk_stage_model("noise fit");
    EmLoopInputs mrf_inputs = em_loop_inputs(mrf_stage, chunk_rows, inputs);
    EmLoopInputs noise_inputs = em_loop_inputs(noise_stage, chunk_rows, inputs);
    // The dry run quotes the read per iteration from the files' measured sizes.
    std::vector<std::int64_t> mrf_stream;
    std::vector<std::int64_t> noise_stream;
    for (const std::int64_t rows : chunk_rows) {
        mrf_stream.push_back(static_cast<std::int64_t>(std::llround(
            (kEmMrfGraphFileBytesPerRow + kEmMrfInputFileBytesPerRow) *
            static_cast<double>(rows))));
        noise_stream.push_back(static_cast<std::int64_t>(std::llround(
            kEmNoiseCacheFileBytesPerRow * static_cast<double>(rows))));
    }
    const std::int64_t retained =
        chunk_rows.size() > 1 ? chunk_em_retained_bytes(out.total_rows) : 0;
    const std::int64_t effective_limit = memory_limit_bytes > 0
        ? std::max<std::int64_t>(0, memory_limit_bytes - retained)
        : memory_limit_bytes;
    out.mrf = plan_chunk_em_residency(effective_limit, mrf_stage.em_working_bytes,
                                      out.largest_rows, mrf_inputs.probabilities,
                                      mrf_inputs.resident, mrf_stream);
    // The noise posteriors (2 B/row) are always in memory.
    out.noise = plan_chunk_em_residency(effective_limit, noise_stage.em_working_bytes,
                                        out.largest_rows, noise_inputs.probabilities,
                                        noise_inputs.resident, noise_stream,
                                        /*probabilities_mode=*/1);
    return out;
}

namespace {

std::string describe_em_residency(const char* loop, const ChunkStageModel& stage,
                                  const ChunkEmLoopResidency& r, std::int64_t largest_rows,
                                  const char* probabilities_name, bool writes) {
    std::ostringstream out;
    const std::size_t chunks = r.chunk_resident.size();
    const std::size_t prob_chunks = r.probabilities_resident.size();
    const std::int64_t probs = r.probabilities_bytes;
    out << loop << ": budget " << format_bytes(static_cast<double>(r.budget_bytes))
        << " (limit - 0.5 GiB - retained baseline - fit floor and one streamed chunk: "
        << static_cast<int>(std::llround(kChunkEmFloorBytesPerRow + stage.em_working_bytes))
        << " B/row x "
        << format_count(largest_rows) << " = "
        << format_bytes(static_cast<double>(r.streamed_bytes) +
                        kChunkEmFloorBytesPerRow * static_cast<double>(largest_rows))
        << "); " << probabilities_name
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
                                                   std::int64_t memory_limit_bytes,
                                                   bool has_prior) {
    std::vector<std::string> lines;
    if (memory_limit_bytes <= 0 || plan.chunks.empty()) return lines;
    std::vector<int> sections;
    for (const auto& chunk : plan.chunks) {
        if (std::find(sections.begin(), sections.end(), chunk.section) == sections.end())
            sections.push_back(chunk.section);
    }
    std::sort(sections.begin(), sections.end());
    lines.push_back(
        "EM residency (the limit - 0.5 GiB - one streamed chunk budget fills, in order: MRF "
        "probabilities, MRF graphs and inputs, noise posteriors, `.nzg` caches):");
    const ChunkStageModel& mrf_stage = chunk_stage_model("MRF fit");
    const ChunkStageModel& noise_stage = chunk_stage_model("noise fit");
    for (int section : sections) {
        const ChunkEmResidencyPlan residency =
            chunk_em_residency_plan(plan, section, n_clusters, memory_limit_bytes, has_prior);
        if (!residency.mrf.planned) continue;
        const std::string prefix = sections.size() > 1
            ? "section " + std::to_string(section) + ", "
            : std::string();
        lines.push_back("  " + prefix +
                        describe_em_residency("MRF fit", mrf_stage,
                                              residency.mrf, residency.largest_rows,
                                              "probabilities", /*writes=*/true));
        lines.push_back("  " + prefix +
                        describe_em_residency("noise fit", noise_stage,
                                              residency.noise, residency.largest_rows,
                                              "posteriors", /*writes=*/false));
    }
    return lines;
}

const ChunkStageModel& chunk_peak_stage_for(std::int64_t rows, std::int64_t cells,
                                            const ChunkModelInputs& inputs,
                                            std::int64_t n_genes) {
    const ChunkStageModel* top = nullptr;
    std::int64_t top_peak = 0;
    for (const auto& stage : kChunkStageModels) {
        if (!stage_applies(stage, inputs.dims)) continue;
        if (!chunk_stage_gate_open(stage, inputs, false, false)) continue;
        const std::int64_t peak = chunk_stage_peak_bytes(
            stage, rows, cells, inputs.dims, n_genes, -1, inputs.prior, 0, 0,
            inputs.prior_labels);
        if (top == nullptr || peak > top_peak) {
            top = &stage;
            top_peak = peak;
        }
    }
    if (top == nullptr) throw std::invalid_argument("chunk memory model: no stage for the dims");
    return *top;
}

std::int64_t report_sample_row_budget(double memory_limit_bytes, std::int64_t cells,
                                      std::int64_t n_genes) {
    const ChunkStageModel& report = chunk_stage_model("report");
    const double room = memory_limit_bytes - chunk_stage_fixed_bytes(report, n_genes) -
                        report.bytes_per_cell * static_cast<double>(cells);
    // The fixed block and the cells alone may already be over the limit: then
    // no sample size fits and the caller must report the smallest sample (the
    // run's own estimate warns).
    if (!(room >= report.bytes_per_row)) return -1;
    return static_cast<std::int64_t>(std::floor(room / report.bytes_per_row));
}

std::int64_t chunk_row_cap(double memory_limit_bytes, double cells_per_row, int dims,
                           std::int64_t n_genes, const ChunkModelInputs* inputs) {
    if (!(cells_per_row >= 0) || !std::isfinite(cells_per_row)) cells_per_row = 0.0;
    const ChunkModelInputs defaults;
    const ChunkModelInputs& mi = inputs != nullptr ? *inputs : defaults;
    double rows = std::numeric_limits<double>::infinity();
    for (const auto& stage : kChunkStageModels) {
        if (!stage_applies(stage, dims)) continue;
        if (!chunk_stage_gate_open(stage, mi, false, false)) continue;
        const double fixed =
            chunk_stage_fixed_bytes(stage, n_genes, mi.prior, mi.prior_labels);
        double per_row = stage.bytes_per_row +
                         stage.bytes_per_cell * stage.charged_cells_per_row(cells_per_row);
        // The fixed part and one row do not fit: no chunk does.
        if (!(memory_limit_bytes >= fixed + per_row)) return 0;
        double stage_rows = (memory_limit_bytes - fixed) / per_row;
        // Above a width limit every row of the chunk costs the wide bytes too:
        // the cap is the larger of the limit itself and the rows the wide cost
        // leaves (no cap at either limit: a limit that holds more wide rows
        // plans them).
        for (const std::int64_t width_limit :
             {kMaxNarrowPartitionMolecules, kMaxNarrowMolecules}) {
            if (!(stage_rows > static_cast<double>(width_limit))) break;
            const double wide_per_row =
                stage.bytes_per_row +
                stage.bytes_per_cell * stage.charged_cells_per_row(cells_per_row) +
                chunk_stage_wide_row_bytes(stage, width_limit + 1);
            if (!(wide_per_row > per_row)) continue;
            per_row = wide_per_row;
            stage_rows = std::max(static_cast<double>(width_limit),
                                  (memory_limit_bytes - fixed) / per_row);
        }
        rows = std::min(rows, stage_rows);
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
            if (!stage_applies(stage, dims)) continue;
            if (!chunk_stage_gate_open(stage, mi, false, false)) continue;
            peak = std::max(peak, static_cast<double>(chunk_stage_peak_bytes(
                                     stage, r, static_cast<std::int64_t>(cells),
                                     dims, n_genes, -1, mi.prior, 0, 0,
                                     mi.prior_labels)));
        }
        return peak;
    };
    for (int step = 0; step < 1024 && cap >= 1 && peak_at(cap) > memory_limit_bytes; ++step) {
        --cap;
    }
    // A limit exactly at a stage's peak can floor one row low (rounding).
    if (cap >= 1 && peak_at(cap + 1) <= memory_limit_bytes) ++cap;
    return cap >= 1 && peak_at(cap) <= memory_limit_bytes ? cap : 0;
}

std::int64_t chunk_core_cap(double memory_limit_bytes, double cells_per_row, int dims,
                            std::int64_t n_genes, const ChunkModelInputs* inputs) {
    const double rows = static_cast<double>(
        chunk_row_cap(memory_limit_bytes, cells_per_row, dims, n_genes, inputs));
    return std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::floor(rows / (1.0 + kChunkHaloReserve))));
}

ChunkMinMemoryLimit chunk_min_memory_limit(std::int64_t min_rows, double cells_per_row,
                                           int dims, std::int64_t n_genes,
                                           const ChunkModelInputs* inputs) {
    if (!(cells_per_row >= 0) || !std::isfinite(cells_per_row)) cells_per_row = 0.0;
    ChunkMinMemoryLimit out;
    out.rows = min_rows;
    out.cells_per_row = cells_per_row;
    const ChunkModelInputs defaults;
    const ChunkModelInputs& mi = inputs != nullptr ? *inputs : defaults;
    for (const auto& stage : kChunkStageModels) {
        if (!stage_applies(stage, dims)) continue;
        if (!chunk_stage_gate_open(stage, mi, false, false)) continue;
        const double fixed =
            chunk_stage_fixed_bytes(stage, n_genes, mi.prior, mi.prior_labels);
        const double charged = stage.charged_cells_per_row(cells_per_row);
        const double wide = chunk_stage_wide_row_bytes(stage, min_rows);
        const double row_bytes = stage.bytes_per_row + wide + stage.bytes_per_cell * charged;
        const std::int64_t need = static_cast<std::int64_t>(std::ceil(
            fixed + (stage.bytes_per_row + wide) * static_cast<double>(min_rows) +
            stage.bytes_per_cell * std::ceil(charged * static_cast<double>(min_rows))));
        if (out.stage == nullptr || need > out.bytes) {
            out.bytes = need;
            out.fixed_bytes = fixed;
            out.row_bytes = row_bytes;
            out.stage = &stage;
        }
    }
    return out;
}

/// The least report sample rows, so that a tight limit still reports the data
/// (the cell and polygon parts are streamed and do not grow with the sample).
constexpr std::int64_t kReportSampleFloor = 500'000;

std::int64_t report_sample_stride_for(double memory_limit, std::int64_t core_molecules,
                                      std::int64_t cells, std::int64_t n_genes) {
    const std::int64_t budget = memory_limit > 0
        ? report_sample_row_budget(memory_limit, cells, n_genes)
        : std::numeric_limits<std::int64_t>::max();
    const std::int64_t cap = std::max<std::int64_t>(kReportSampleFloor, budget);
    return core_molecules <= cap ? 1 : (core_molecules + cap - 1) / cap;
}

namespace {

/// The report sample rows for a scope with `core` rows, `cells` cells and the
/// run's memory limit: ceil(core / stride), with the run's one stride rule.
std::int64_t report_sample_rows_for(double memory_limit_bytes, std::int64_t core,
                                    std::int64_t cells, std::int64_t n_genes) {
    const std::int64_t stride = report_sample_stride_for(
        memory_limit_bytes, core, cells, n_genes);
    return (core + stride - 1) / stride;
}

struct PeakScope {
    std::int64_t rows = 0;
    std::int64_t cells = 0;
    std::int64_t largest_chunk_rows = 0;
    std::int64_t halo_rows = 0;
    std::int64_t chunks = 1;
    std::int64_t sample_rows = 0;
    std::int64_t prior_labels = -1;
    /// The section's chunk row counts (core + halo), in the plan's order, for
    /// the EM fits' residency fill (empty for the global output scope).
    std::vector<std::int64_t> chunk_rows;
};

/// The peak of an EM fit (noise or MRF) over a multi-chunk section: the fills
/// keep whole chunks resident within the limit's budget (the runtime fill
/// rule) and stream the rest; the working set is one chunk's arrays when a
/// chunk is streamed, or the fit's per-row scratch when everything is resident.
std::int64_t em_fit_peak_bytes(const ChunkStageModel& stage, const PeakScope& scope,
                               const ChunkModelInputs& inputs,
                               std::int64_t memory_limit_bytes) {
    const bool mrf = stage.bytes_per_gene_squared > 0.0;
    const EmLoopInputs loop = em_loop_inputs(stage, scope.chunk_rows, inputs);
    std::int64_t total_rows = 0;
    for (const std::int64_t rows : scope.chunk_rows) total_rows += rows;
    const std::int64_t retained_probe =
        scope.chunk_rows.size() > 1 && memory_limit_bytes > 0
            ? chunk_em_retained_bytes(total_rows)
            : 0;
    const std::int64_t effective_limit = memory_limit_bytes > 0
        ? std::max<std::int64_t>(0, memory_limit_bytes - retained_probe)
        : memory_limit_bytes;
    const ChunkEmLoopResidency residency = plan_chunk_em_residency(
        effective_limit, stage.em_working_bytes, scope.largest_chunk_rows,
        loop.probabilities, loop.resident, loop.stream, mrf ? -1 : 1, -1);
    const bool all_resident =
        residency.resident_chunks == static_cast<int>(scope.chunk_rows.size()) &&
        residency.probabilities_in_memory;
    // A largest chunk above a width limit holds its ID arrays wide.
    const double working_per_row =
        (all_resident ? stage.em_all_resident_working : stage.em_working_bytes) +
        chunk_stage_wide_row_bytes(stage, scope.largest_chunk_rows);
    const double working = working_per_row * static_cast<double>(scope.largest_chunk_rows);
    const std::int64_t retained = all_resident ? 0 : retained_probe;
    const std::int64_t floor = static_cast<std::int64_t>(std::llround(
        chunk_stage_fixed_bytes(stage, inputs.n_genes, inputs.prior, inputs.prior_labels) +
        stage.em_floor_bytes_per_chunk_row * static_cast<double>(scope.largest_chunk_rows)));
    return floor + retained + residency.resident_bytes +
           static_cast<std::int64_t>(std::llround(working));
}

void record_stage(std::vector<ChunkPeakInfo>* stages, const ChunkStageModel& stage,
                  std::int64_t bytes) {
    if (stages == nullptr) return;
    for (auto& entry : *stages) {
        if (entry.stage == stage.stage) {
            entry.bytes = std::max(entry.bytes, bytes);
            return;
        }
    }
    stages->push_back(ChunkPeakInfo{bytes, stage.stage});
}

/// The largest applicable section-wide stage for one scope. When `only_fits` is
/// true the global output stages are skipped (the whole run evaluates them at
/// the dataset totals); otherwise every applicable stage is included. With
/// `stages`, each evaluated stage's peak is recorded as well.
ChunkPeakInfo section_wide_peak(const ChunkModelInputs& inputs, const PeakScope& scope,
                              bool multi_chunk_section, bool multi_section, bool only_fits,
                              std::int64_t memory_limit_bytes,
                              std::vector<ChunkPeakInfo>* stages = nullptr) {
    ChunkPeakInfo best;
    for (const auto& stage : kSectionWideStageModels) {
        if (!stage_applies(stage, inputs.dims)) continue;
        if (!chunk_stage_gate_open(stage, inputs, multi_chunk_section, multi_section)) continue;
        const std::string name = stage.stage;
        if (only_fits && stage.role == ChunkStageRole::GlobalOutput) continue;
        const std::int64_t rows = stage.rows_are_report_sample ? scope.sample_rows : scope.rows;
        const std::int64_t cells =
            stage.cells_are_prior_labels && scope.prior_labels >= 0 ? scope.prior_labels
                                                                   : scope.cells;
        std::int64_t bytes = 0;
        if (stage.role == ChunkStageRole::EmFit && scope.chunk_rows.size() > 1) {
            bytes = em_fit_peak_bytes(stage, scope, inputs, memory_limit_bytes);
        } else {
            bytes = chunk_stage_peak_bytes(
                stage, rows, cells, inputs.dims, inputs.n_genes, scope.largest_chunk_rows,
                inputs.prior, scope.halo_rows, scope.chunks, inputs.prior_labels,
                inputs.spatial_k, inputs.basis_sample_size);
        }
        record_stage(stages, stage, bytes);
        if (bytes > best.bytes) {
            best.bytes = bytes;
            best.stage = name;
        }
    }
    return best;
}

}  // namespace

const ChunkPeakInfo* ChunkPlanPrediction::section(int section) const {
    for (const auto& entry : sections) {
        if (entry.first == section) return &entry.second;
    }
    return nullptr;
}

ChunkPlanPrediction predict_chunk_peaks(ChunkPlan& plan, const ChunkModelInputs& inputs,
                                        double cells_per_row,
                                        std::int64_t memory_limit_bytes) {
    if (!(cells_per_row >= 0) || !std::isfinite(cells_per_row)) cells_per_row = 0.0;
    ChunkPlanPrediction prediction;
    for (auto& chunk : plan.chunks) {
        const std::int64_t rows = std::max<std::int64_t>(
            1, chunk.core_molecules + chunk.halo_molecules);
        chunk.predicted_cells_init = static_cast<std::int64_t>(
            std::ceil(cells_per_row * static_cast<double>(rows)));
        const ChunkStageModel* binding = nullptr;
        std::int64_t peak = 0;
        for (const auto& stage : kChunkStageModels) {
            if (!stage_applies(stage, inputs.dims)) continue;
            if (!chunk_stage_gate_open(stage, inputs, false, false)) continue;
            const std::int64_t bytes = chunk_stage_peak_bytes(
                stage, rows, chunk.predicted_cells_init, inputs.dims, inputs.n_genes, -1,
                inputs.prior, 0, 0, inputs.prior_labels);
            if (binding == nullptr || bytes > peak) {
                binding = &stage;
                peak = bytes;
            }
        }
        if (binding == nullptr) {
            throw std::invalid_argument("chunk memory model: no per-chunk stage applies");
        }
        chunk.predicted_binding_stage = binding->stage;
        chunk.predicted_peak_bytes = peak;
        if (peak > prediction.largest_chunk.bytes) {
            prediction.largest_chunk.bytes = peak;
            prediction.largest_chunk.stage = binding->stage;
        }
    }
    std::vector<int> sections;
    for (const auto& chunk : plan.chunks) {
        if (std::find(sections.begin(), sections.end(), chunk.section) == sections.end())
            sections.push_back(chunk.section);
    }
    std::sort(sections.begin(), sections.end());
    const bool multi_section = sections.size() > 1;
    std::int64_t total_core = 0, total_cells = 0;
    for (const auto& chunk : plan.chunks) total_core += chunk.core_molecules;
    const std::int64_t prior_labels = plan.prior_stats.cells;
    std::vector<PeakScope> scopes;
    scopes.reserve(sections.size());
    for (int section : sections) {
        std::int64_t section_core = 0, section_chunks = 0;
        std::int64_t section_halo = 0, largest_chunk_rows = 0;
        std::vector<std::int64_t> chunk_rows;
        for (const auto& chunk : plan.chunks) {
            if (chunk.section != section) continue;
            section_core += chunk.core_molecules;
            section_halo += chunk.halo_molecules;
            const std::int64_t rows = chunk.core_molecules + chunk.halo_molecules;
            chunk_rows.push_back(rows);
            largest_chunk_rows = std::max(largest_chunk_rows, rows);
            ++section_chunks;
        }
        const std::int64_t section_cells = static_cast<std::int64_t>(
            std::ceil(cells_per_row * static_cast<double>(section_core)));
        total_cells += section_cells;
        const bool multi_chunk = section_chunks > 1;
        PeakScope scope;
        scope.rows = section_core;
        scope.cells = section_cells;
        scope.largest_chunk_rows = largest_chunk_rows;
        scope.halo_rows = section_halo;
        scope.chunks = section_chunks;
        scope.sample_rows = report_sample_rows_for(memory_limit_bytes, section_core, section_cells,
                                                   inputs.n_genes);
        scope.prior_labels = prior_labels;
        scope.chunk_rows = std::move(chunk_rows);
        scopes.push_back(std::move(scope));
    }
    for (std::size_t s = 0; s < scopes.size(); ++s) {
        const PeakScope& scope = scopes[s];
        const int section = sections[s];
        const bool multi_chunk = scope.chunks > 1;
        ChunkPeakInfo peak;
        for (const auto& chunk : plan.chunks) {
            if (chunk.section == section && chunk.predicted_peak_bytes > peak.bytes) {
                peak.bytes = chunk.predicted_peak_bytes;
                peak.stage = chunk.predicted_binding_stage
                    ? chunk.predicted_binding_stage : "";
            }
        }
        const ChunkPeakInfo wide =
            section_wide_peak(inputs, scope, multi_chunk, false, false, memory_limit_bytes);
        if (wide.bytes > peak.bytes) peak = wide;
        prediction.sections.emplace_back(section, peak);
    }
    // Whole run: its largest chunk, every section's fit/stitch stages, and the
    // global output stages at the run's totals.
    ChunkPeakInfo whole = prediction.largest_chunk;
    for (const PeakScope& scope : scopes) {
        const ChunkPeakInfo fits = section_wide_peak(
            inputs, scope, scope.chunks > 1, false, true, memory_limit_bytes,
            &prediction.stages);
        if (fits.bytes > whole.bytes) whole = fits;
    }
    PeakScope total;
    total.rows = total_core;
    total.cells = total_cells;
    total.largest_chunk_rows = [&]() {
        std::int64_t largest = 0;
        for (const auto& chunk : plan.chunks)
            largest = std::max(largest, chunk.core_molecules + chunk.halo_molecules);
        return largest;
    }();
    total.halo_rows = 0;
    for (const auto& chunk : plan.chunks) total.halo_rows += chunk.halo_molecules;
    total.chunks = static_cast<std::int64_t>(plan.chunks.size());
    total.sample_rows = report_sample_rows_for(
        memory_limit_bytes, total_core, total_cells, inputs.n_genes);
    total.prior_labels = prior_labels;
    // Compute the global output stages only; the fit stages per section were
    // already evaluated above.
    ChunkPeakInfo global_outputs;
    for (const auto& stage : kSectionWideStageModels) {
        if (!stage_applies(stage, inputs.dims)) continue;
        if (!chunk_stage_gate_open(stage, inputs, false, multi_section)) continue;
        if (stage.role != ChunkStageRole::GlobalOutput) continue;
        const std::string name = stage.stage;
        const std::int64_t rows = stage.rows_are_report_sample ? total.sample_rows : total.rows;
        const std::int64_t cells =
            stage.cells_are_prior_labels && total.prior_labels >= 0 ? total.prior_labels
                                                                    : total.cells;
        const std::int64_t bytes = chunk_stage_peak_bytes(
            stage, rows, cells, inputs.dims, inputs.n_genes, total.largest_chunk_rows,
            inputs.prior, 0, total.chunks, inputs.prior_labels, inputs.spatial_k,
            inputs.basis_sample_size);
        record_stage(&prediction.stages, stage, bytes);
        if (bytes > global_outputs.bytes) {
            global_outputs.bytes = bytes;
            global_outputs.stage = name;
        }
    }
    if (global_outputs.bytes > whole.bytes) whole = global_outputs;
    prediction.whole = whole;
    // Report the stages in the model table's order.
    std::vector<ChunkPeakInfo> ordered;
    for (const auto& stage : kSectionWideStageModels) {
        for (const auto& entry : prediction.stages) {
            if (entry.stage == stage.stage) {
                ordered.push_back(entry);
                break;
            }
        }
    }
    prediction.stages = std::move(ordered);
    return prediction;
}

ChunkMinMemoryLimit chunk_min_memory_limit_for_section(
    std::int64_t rows, double cells_per_row, int dims, std::int64_t n_genes,
    std::int64_t prior_labels, const ChunkModelInputs& inputs) {
    if (!(cells_per_row >= 0) || !std::isfinite(cells_per_row)) cells_per_row = 0.0;
    ChunkMinMemoryLimit out = chunk_min_memory_limit(1, cells_per_row, dims, n_genes, &inputs);
    if (rows <= 0) return out;
    const std::int64_t section_cells = static_cast<std::int64_t>(
        std::ceil(cells_per_row * static_cast<double>(rows)));
    const std::int64_t labels = std::max<std::int64_t>(0, prior_labels);
    std::int64_t limit = out.bytes;
    ChunkMinMemoryLimit section_best;
    for (int pass = 0; pass < 20; ++pass) {
        // A section that fits one chunk at this limit holds its rows in that
        // chunk; a section that must be cut has streamed chunk terms charged
        // on the smallest chunk the planner may make (one row), not on the
        // section's rows or on the row cap.
        const std::int64_t row_cap = chunk_row_cap(static_cast<double>(limit), cells_per_row,
                                                   dims, n_genes, &inputs);
        const bool multi_chunk = row_cap < rows;
        const std::int64_t chunk_rows = multi_chunk ? 1 : rows;
        ChunkMinMemoryLimit best;
        for (const auto& stage : kSectionWideStageModels) {
            if (!stage_applies(stage, dims)) continue;
            if (!chunk_stage_gate_open(stage, inputs, multi_chunk, false)) continue;
            std::int64_t stage_rows = rows;
            if (stage.rows_are_report_sample) {
                stage_rows = report_sample_rows_for(static_cast<double>(limit), rows,
                                                    section_cells, n_genes);
            }
            const std::int64_t stage_cells =
                stage.cells_are_prior_labels ? labels : section_cells;
            const std::int64_t bytes = chunk_stage_peak_bytes(
                stage, stage_rows, stage_cells, dims, n_genes, chunk_rows, inputs.prior, 0, 1,
                labels, inputs.spatial_k, inputs.basis_sample_size);
            if (best.stage == nullptr || bytes > best.bytes) {
                best.bytes = bytes;
                best.stage = &stage;
            }
        }
        section_best = best;
        const std::int64_t next = std::max(out.bytes, best.bytes);
        if (next == limit) break;
        limit = next;
    }
    if (section_best.stage != nullptr && section_best.bytes > out.bytes) {
        out.bytes = section_best.bytes;
        out.rows = rows;
        out.stage = section_best.stage;
        out.fixed_bytes = chunk_stage_fixed_bytes(*out.stage, n_genes, inputs.prior, labels);
        out.row_bytes = std::max<double>(0.0,
            (static_cast<double>(out.bytes) - out.fixed_bytes) / static_cast<double>(rows));
    }
    return out;
}

// ============================================================================
// Section tables of a chunked run
// ============================================================================

namespace {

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
    /// Running means and sums of squared deviations of x and y (Welford):
    /// the segment's second moment for the -m estimate (min_molecules.h).
    double mx = 0, my = 0, m2x = 0, m2y = 0;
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
        const double inv_n = 1.0 / static_cast<double>(n);
        const double dx = px - mx, dy = py - my;
        mx += dx * inv_n;
        my += dy * inv_n;
        m2x += dx * (px - mx);
        m2y += dy * (py - my);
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

/// One prior label of a section, in the order the table pass first saw it.
struct PriorLabel {
    std::uint64_t key = 0;      ///< the Atera cell id (0 for a table's label)
    int name = -1;              ///< its text in `SectionAcc::label_names`
    int value = 0;              ///< the loader's label value (image/boundary)
    std::int64_t count = 0;     ///< the rows the tables keep
    std::size_t pixel_area = 0; ///< image prior: the label's pixel area
    LabelSum sum;               ///< geometry and scale sums of its stored rows
};

struct SectionAcc {
    std::vector<std::int64_t> genes;  ///< by table gene index (kept genes only)
    /// The labels of the section (see PriorLabel); a label the tables keep has an
    /// entry, the unassigned one has none.
    std::vector<PriorLabel> labels;
    /// The label index of every distinct label the pass saw, -1 for the
    /// unassigned one: by interned name (tabular) or by Atera cell id. The
    /// unassigned test runs once per distinct label, not once per row.
    std::vector<int> label_of_name;
    std::unordered_map<std::uint64_t, int> label_of_id;
    std::unordered_map<int, int> label_of_value;
    StringInterner label_names;
    bool labels_are_ids = false;
    bool labels_are_values = false;
    PriorImageWindow image_window;
    PriorBounds prior_bounds;
    std::int64_t unassigned_prior_rows = 0;
    bool saw_z = false;
    double first_z = 0;
    bool z_varies = false;
    void note_z(double z) {
        if (!saw_z) { saw_z = true; first_z = z; }
        else if (z != first_z) z_varies = true;
    }
};

/// The columns of an input pass that read the column prior of `spec`.
ScanColumns prior_scan_columns(const ChunkScanSpec& spec) {
    ScanColumns cols;
    if (spec.prior.type == PriorInputType::Column) cols.prior_column = spec.prior.column_name;
    cols.prior_fov_column = spec.prior.fov_column;
    cols.prior_unassigned_label = spec.prior.unassigned_label;
    return cols;
}

/// The gene tables of the sections: the one-chunk section's gene filter over the
/// section's own counts (excluded genes were never counted).
void finish_gene_tables(const ChunkScanSpec& spec, const MoleculeTable& input,
                        const std::vector<SectionAcc>& acc, int max_section,
                        bool any_prior, bool labels_are_values, ChunkTableResult& result) {
    for (int c = 1; c <= max_section; ++c) {
        ChunkSectionTable table;
        table.section = c;
        KeptGenes genes = keep_genes(acc[idx(c)].genes, input.gene_names(),
                                     spec.molecules.min_molecules_per_gene);
        table.gene_names = std::move(genes.names);
        table.gene_counts = std::move(genes.molecules);
        table.has_prior_column = any_prior;
        table.labels_are_values = labels_are_values;
        result.sections.push_back(std::move(table));
    }
}

/// The prior tables: the labels of every section sorted by name, their ids and,
/// when the scan asked for them, the geometry of the prior cells and the scale
/// estimated from the cells' centroids.
void finish_prior_tables(const ChunkScanSpec& spec, const std::vector<SectionAcc>& acc,
                         bool need_prior_cells, bool want_scale, ChunkTableResult& result,
                         int min_molecules_per_segment, int min_molecules_per_cell) {
    const bool scale_cutoff_auto = want_scale && is_auto_min_molecules(spec.molecules.min_molecules_per_cell);
    for (auto& table : result.sections) {
        const SectionAcc& a = acc[idx(table.section)];
        table.prior_names.clear();
        table.prior_keys.clear();
        table.prior_counts.clear();
        table.prior_values.clear();
        table.labels_are_values = a.labels_are_values;
        table.image_window = a.image_window;
        table.prior_bounds = a.prior_bounds;
        // The labels the tables keep (a label may have lost every row to
        // --min-molecules-per-gene), in the order of their names. The text of
        // an Atera label is built here, once, not per row.
        std::vector<std::string> names(a.labels.size());
        std::vector<std::size_t> order;
        order.reserve(a.labels.size());
        for (std::size_t i = 0; i < a.labels.size(); ++i) {
            if (a.labels[i].count == 0) continue;
            names[i] = a.labels_are_values
                ? std::to_string(a.labels[i].value)
                : (a.labels_are_ids ? atera_cell_label(a.labels[i].key)
                                    : a.label_names.names()[idx(a.labels[i].name)]);
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(),
                  [&](std::size_t l, std::size_t r) { return names[l] < names[r]; });
        const std::size_t n = order.size();
        table.prior_names.reserve(n);
        table.prior_counts.reserve(n);
        table.prior_values.reserve(a.labels_are_values ? n : 0);
        table.prior_keys.reserve(a.labels_are_ids ? n : 0);
        for (std::size_t rank = 0; rank < n; ++rank) {
            const PriorLabel& label = a.labels[order[rank]];
            table.prior_names.push_back(std::move(names[order[rank]]));
            table.prior_counts.push_back(label.count);
            if (a.labels_are_values) table.prior_values.push_back(label.value);
            if (a.labels_are_ids) table.prior_keys.push_back(label.key);
        }
        if (need_prior_cells) {
            ChunkPriorGeometry& g = table.prior_geometry;
            g.cx.resize(n, 0.0);
            g.cy.resize(n, 0.0);
            g.x_min.resize(n, 0.0);
            g.x_max.resize(n, 0.0);
            g.y_min.resize(n, 0.0);
            g.y_max.resize(n, 0.0);
            g.molecules.resize(n, 0);
            g.bin_overflow.assign(n, 0);
            g.bin_offsets.assign(n + 1, 0);
            for (std::size_t rank = 0; rank < n; ++rank) {
                const LabelSum& cell = a.labels[order[rank]].sum;
                g.bin_offsets[rank] = static_cast<std::int64_t>(g.bins.size());
                if (cell.n > 0) {
                    const double inv = 1.0 / static_cast<double>(cell.n);
                    g.cx[rank] = cell.gx * inv;
                    g.cy[rank] = cell.gy * inv;
                    g.x_min[rank] = cell.geom_x_min;
                    g.x_max[rank] = cell.geom_x_max;
                    g.y_min[rank] = cell.geom_y_min;
                    g.y_max[rank] = cell.geom_y_max;
                }
                g.molecules[rank] = cell.n;
                g.bin_overflow[rank] = cell.bin_overflow ? 1 : 0;
                for (std::uint8_t k = 0; k < cell.n_bins; ++k) {
                    g.bins.push_back(cell.bins[k].bin);
                    g.bin_counts.push_back(cell.bins[k].count);
                }
            }
            g.bin_offsets[n] = static_cast<std::int64_t>(g.bins.size());
            table.prior_geometry_set = true;
            result.unassigned_prior_rows += a.unassigned_prior_rows;
        }

        table.scale = spec.table_scale;
        if (!want_scale) continue;
        // The segments the estimate reads: those of the prior filter (and, for
        // the centroids, with at least -m stored rows). With -m auto the scale
        // keeps a cutoff of its own instead of following the -m estimate:
        // kMinMoleculesScaleCutoff molecules (the presets' former -m), lowered to
        // the largest cutoff that keeps kMinMoleculesScaleSegments segments of the
        // section, as an explicit -m of that cutoff would filter them.
        const bool image = spec.prior.type == PriorInputType::Image;
        int scale_segment = min_molecules_per_segment;
        int scale_cell = min_molecules_per_cell;
        if (scale_cutoff_auto) {
            auto segment_of = [&](int c) {
                return spec.prior.min_molecules_per_segment > 0
                    ? spec.prior.min_molecules_per_segment
                    : default_param_value("min_molecules_per_segment", c);
            };
            auto passing = [&](int c) {
                const int seg = segment_of(c);
                std::int64_t k = 0;
                for (std::size_t rank = 0; rank < n; ++rank) {
                    const PriorLabel& label = a.labels[order[rank]];
                    if (label.count < seg) continue;
                    if (image ? label.pixel_area == 0 : label.sum.n < c) continue;
                    ++k;
                }
                return k;
            };
            int c = kMinMoleculesScaleCutoff;
            while (c > 1 && passing(c) < kMinMoleculesScaleSegments) --c;
            scale_segment = segment_of(c);
            scale_cell = c;
            table.scale_cutoff = c;
        }
        auto scale_label = [&](std::size_t rank) {
            if (!scale_cutoff_auto) return table.prior_counts[rank] >= min_molecules_per_segment;
            return a.labels[order[rank]].count >= scale_segment;
        };
        if (image) {
            std::vector<std::size_t> areas;
            for (std::size_t rank = 0; rank < n; ++rank) {
                if (!scale_label(rank)) continue;
                const std::size_t area = a.labels[order[rank]].pixel_area;
                if (area > 0) areas.push_back(area);
            }
            try {
                std::tie(table.scale, table.scale_std) = estimate_scale_from_image_areas(areas);
                if (table.scale > 0)
                    spdlog::info("Estimated scale from prior segmentation: {:.2f} (std: {:.2f})",
                                 table.scale, table.scale_std);
            } catch (const std::exception& e) {
                spdlog::warn("Could not estimate scale from prior: {}", e.what());
                table.scale = -1.0;
                table.scale_std = -1.0;
            }
            continue;
        }
        // The one-chunk section's estimate: the centroid of the label's stored rows,
        // for the labels with enough of them.
        std::vector<std::size_t> centres;
        for (std::size_t rank = 0; rank < n; ++rank) {
            if (!scale_label(rank)) continue;
            if (a.labels[order[rank]].sum.n < scale_cell) continue;
            centres.push_back(order[rank]);
        }
        if (centres.size() < 3) {
            table.scale = -1.0;
            table.scale_std = -1.0;
            continue;
        }
        Eigen::MatrixXd mat(3, static_cast<Eigen::Index>(centres.size()));
        for (std::size_t i = 0; i < centres.size(); ++i) {
            const LabelSum& sum = a.labels[centres[i]].sum;
            const auto n_cell = static_cast<double>(sum.n);
            mat(0, static_cast<Eigen::Index>(i)) = sum.gx / n_cell;
            mat(1, static_cast<Eigen::Index>(i)) = sum.gy / n_cell;
            mat(2, static_cast<Eigen::Index>(i)) = sum.gz / n_cell;
        }
        std::tie(table.scale, table.scale_std) = scale_from_centres(mat);
        if (table.scale > 0 && table.scale_std >= 0) {
            if (scale_cutoff_auto) {
                spdlog::info("Estimated scale from prior segmentation: {:.2f} (std: {:.2f}) from "
                             "the {} prior segments of at least {} molecules (-m auto: the "
                             "scale's own cutoff)",
                             table.scale, table.scale_std, centres.size(), scale_cell);
            } else {
                spdlog::info("Estimated scale from prior segmentation: {:.2f} (std: {:.2f})",
                             table.scale, table.scale_std);
            }
        }
    }

    // Text labels are numbered once over the dataset: the rank of their name
    // among the labels of all sections. The order inside a section stays.
    std::vector<std::string_view> names;
    for (const auto& t : result.sections) {
        if (!t.labels_are_values) names.insert(names.end(), t.prior_names.begin(), t.prior_names.end());
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (auto& t : result.sections) {
        t.prior_numbers = t.prior_values;
        if (t.labels_are_values) continue;
        for (const auto& name : t.prior_names) {
            const auto it = std::lower_bound(names.begin(), names.end(), name);
            t.prior_numbers.push_back(static_cast<int>(it - names.begin()) + 1);
        }
    }
    filter_prior_ids(result, min_molecules_per_segment);
}

struct ImageGeneWindow {
    std::uint32_t row0 = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t row1 = 0, col0 = std::numeric_limits<std::uint32_t>::max(), col1 = 0;
    bool valid() const { return row0 <= row1; }
    void add(std::uint32_t row, std::uint32_t col) {
        if (!valid()) { row0 = row1 = row; col0 = col1 = col; return; }
        row0 = std::min(row0, row); row1 = std::max(row1, row);
        col0 = std::min(col0, col); col1 = std::max(col1, col);
    }
};

struct PendingPriorRow { int label; double x, y, z; std::int32_t bin; };

/// Greedy batches of image label windows in section order, a quarter of
/// --memory-limit (5 B per pixel; 512 MiB without a limit); one oversized window alone.
std::vector<std::vector<int>> image_window_batches(
    const std::vector<std::pair<int, PriorImageWindow>>& windows,
    std::int64_t memory_limit_bytes) {
    const std::int64_t budget = memory_limit_bytes > 0
        ? memory_limit_bytes / 4 : (std::int64_t{512} << 20);
    std::vector<std::vector<int>> batches;
    std::int64_t used = 0;
    for (const auto& [section, window] : windows) {
        const std::int64_t pixels = static_cast<std::int64_t>(window.width()) *
                                    static_cast<std::int64_t>(window.height());
        const std::int64_t bytes = pixels * 5;
        if (!batches.empty() && used + bytes > budget) {
            batches.emplace_back();
            used = 0;
        }
        if (batches.empty()) batches.emplace_back();
        batches.back().push_back(section);
        used += bytes;
    }
    return batches;
}

struct ImageLabelerBatch {
    std::vector<std::unique_ptr<ImagePriorLabeler>> labelers;
    std::vector<ImagePriorLabeler*> by_section;

    ImageLabelerBatch(const std::string& path, const std::vector<int>& batch,
                      const std::vector<PriorImageWindow>& windows, int max_section,
                      bool log = true)
        : by_section(static_cast<std::size_t>(max_section) + 1, nullptr) {
        labelers.reserve(batch.size());
        for (int c : batch) {
            labelers.push_back(std::make_unique<ImagePriorLabeler>(path));
            labelers.back()->prepare(windows[idx(c)], log);
            by_section[idx(c)] = labelers.back().get();
        }
    }
};

PriorBounds union_prior_bounds(const std::vector<PriorBounds>& bounds) {
    PriorBounds out;
    for (const PriorBounds& b : bounds) {
        if (!b.valid) continue;
        if (!out.valid) { out = b; continue; }
        out.min_x = std::min(out.min_x, b.min_x); out.max_x = std::max(out.max_x, b.max_x);
        out.min_y = std::min(out.min_y, b.min_y); out.max_y = std::max(out.max_y, b.max_y);
    }
    return out;
}

/// The union of the sections' plan-grid boxes (a superset of the molecule bounds).
PriorBounds grid_prior_bounds(const ChunkGrid* grid, int max_section) {
    PriorBounds out;
    if (grid == nullptr) return out;
    const auto boxes = grid->section_boxes();
    for (int c = 1; c <= max_section && static_cast<std::size_t>(c) < boxes.size(); ++c) {
        const ChunkGrid::Box& b = boxes[static_cast<std::size_t>(c)];
        if (b.i1 <= b.i0 || b.j1 <= b.j0) continue;
        const double x0 = static_cast<double>(grid->origin_x + b.i0) * grid->bin_um;
        const double x1 = static_cast<double>(grid->origin_x + b.i1) * grid->bin_um;
        const double y0 = static_cast<double>(grid->origin_y + b.j0) * grid->bin_um;
        const double y1 = static_cast<double>(grid->origin_y + b.j1) * grid->bin_um;
        out = out.valid ? PriorBounds{true, std::min(out.min_x, x0), std::max(out.max_x, x1),
                                      std::min(out.min_y, y0), std::max(out.max_y, y1)}
                        : PriorBounds{true, x0, x1, y0, y1};
    }
    return out;
}

} // namespace

void filter_prior_ids(ChunkTableResult& tables, int min_molecules_per_segment) {
    for (auto& t : tables.sections) {
        t.prior_ids = t.prior_numbers;
        for (std::size_t i = 0; i < t.prior_ids.size(); ++i) {
            if (t.prior_counts[i] < min_molecules_per_segment) t.prior_ids[i] = 0;
        }
    }
}

ChunkTableResult scan_chunk_tables(const ChunkScanSpec& spec) {
    ChunkTableResult result;
    const int max_section = spec.sections.n_sections;
    std::vector<SectionAcc> acc(idx(max_section) + 1);
    const auto excluded = gene_exclusion_predicate(spec.molecules.exclude_genes);
    MoleculeTable input(spec.input, spec.molecules);
    const bool prior_column = spec.prior.type == PriorInputType::Column && !spec.prior.column_name.empty();
    if (prior_column && !input.is_atera() && !input.has_column(spec.prior.column_name)) {
        throw std::runtime_error("chunk tables: prior column '" + spec.prior.column_name +
                                 "' not found in '" + spec.input + "'");
    }
    const bool file_prior = spec.prior.type == PriorInputType::Image ||
                            spec.prior.type == PriorInputType::Boundary;
    const bool image_prior = spec.prior.type == PriorInputType::Image;
    const bool boundary_prior = spec.prior.type == PriorInputType::Boundary;
    const bool any_prior = prior_column || file_prior;
    const bool want_scale = spec.estimate_scale_from_prior && any_prior;
    const bool need_prior_cells = spec.need_prior_cells && any_prior;
    if (need_prior_cells && spec.plan_grid == nullptr) {
        throw std::invalid_argument(
            "chunk tables: prior-cell geometry needs the plan grid (ChunkScanSpec::plan_grid)");
    }
    const bool need_prior = file_prior ||
                            ((spec.need_prior_counts || want_scale || need_prior_cells) &&
                             prior_column);
    // The prior labels are counted over the stored rows (the loader's rule):
    // the counts of the first pass are final unless --min-molecules-per-gene
    // drops genes, and the rescan below recounts them then.
    const bool defer_prior = need_prior &&
                             spec.molecules.min_molecules_per_gene > 1;

    ScanColumns scan_cols = prior_scan_columns(spec);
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
        const auto g = idx(gene);
        if (g >= gene_excluded.size()) gene_excluded.resize(g + 1, -1);
        if (gene_excluded[g] < 0) gene_excluded[g] = excluded(input.gene_names()[g]) ? 1 : 0;
        return gene_excluded[g] == 1;
    };
    /// One row's prior label: the index of its label in the section's labels
    /// (-1: no label, or the unassigned one). The label's text is interned once
    /// per distinct label, the unassigned test runs once per distinct label, and
    /// an Atera label is keyed by its number: no string per row.
    auto label_index = [&](SectionAcc& a, const TableRow& row) -> int {
        if (row.has_prior_id) {
            if (row.prior_id == std::numeric_limits<std::uint64_t>::max()) return -1;
            a.labels_are_ids = true;
            const auto it = a.label_of_id.find(row.prior_id);
            if (it != a.label_of_id.end()) return it->second;
            const int index = is_unassigned_prior_value(atera_cell_label(row.prior_id),
                                                        spec.prior.unassigned_label)
                ? -1 : static_cast<int>(a.labels.size());
            a.label_of_id.emplace(row.prior_id, index);
            if (index >= 0) {
                PriorLabel label;
                label.key = row.prior_id;
                a.labels.push_back(label);
            }
            return index;
        }
        if (!row.has_prior) return -1;
        const int id = a.label_names.find_or_add(row.prior);
        if (static_cast<std::size_t>(id) == a.label_of_name.size()) {   // first sight
            const bool unassigned = is_unassigned_prior_value(a.label_names.names()[idx(id)],
                                                             spec.prior.unassigned_label);
            a.label_of_name.push_back(unassigned ? -1 : static_cast<int>(a.labels.size()));
            if (!unassigned) {
                PriorLabel label;
                label.name = id;
                a.labels.push_back(label);
            }
        }
        return a.label_of_name[idx(id)];
    };
    auto label_index_value = [&](SectionAcc& a, int value) -> int {
        a.labels_are_values = true;
        const auto it = a.label_of_value.find(value);
        if (it != a.label_of_value.end()) return it->second;
        const int index = static_cast<int>(a.labels.size());
        a.label_of_value.emplace(value, index);
        PriorLabel label;
        label.value = value;
        a.labels.push_back(label);
        return index;
    };
    // One row's label: its count (the first pass counts the kept genes, the
    // rescan the stored rows) and/or the sums of its stored row (the scale
    // estimate's centroids and, with `need_prior_cells`, the geometry), with the
    // unassigned rows counted for the prior-cell geometry. Rows of excluded
    // genes are not stored and are only counted until the rescan.
    auto accumulate_prior = [&](SectionAcc& a, const TableRow& row, bool count, bool centroid) {
        const int index = label_index(a, row);
        if (index < 0) {
            if (need_prior_cells && (row.has_prior || row.has_prior_id)) {
                ++a.unassigned_prior_rows;
            }
            return;
        }
        PriorLabel& label = a.labels[idx(index)];
        if (count) ++label.count;
        if (!centroid || (!want_scale && !need_prior_cells)) return;
        std::int64_t bin = -1;
        if (need_prior_cells) {
            bin = spec.plan_grid->index_of(row.x, row.y);
            if (bin < 0) return;
        }
        label.sum.note(row.x, row.y, row.z, static_cast<std::int32_t>(bin));
    };

    const std::int64_t min_genes = std::max<std::int64_t>(1, spec.molecules.min_molecules_per_gene);
    const PriorImageWindow image_meta = image_prior ? image_prior_window(spec.prior.path)
                                                    : PriorImageWindow{};
    std::vector<PriorBounds> prior_bounds(static_cast<std::size_t>(max_section) + 1);
    std::vector<std::vector<ImageGeneWindow>> gene_windows;
    if (image_prior) gene_windows.resize(static_cast<std::size_t>(max_section) + 1);
    std::vector<std::vector<std::vector<PendingPriorRow>>> pending;
    std::unique_ptr<BoundaryPriorLabeler> boundary_scan_labeler;
    if (boundary_prior) {
        const PriorBounds bounds = grid_prior_bounds(spec.plan_grid, max_section);
        boundary_scan_labeler = std::make_unique<BoundaryPriorLabeler>(
            spec.prior.path, bounds.valid ? &bounds : nullptr, /*log=*/false);
        pending.resize(static_cast<std::size_t>(max_section) + 1);
    }
    auto accumulate_file_prior = [&](SectionAcc& a, int label, double x, double y, double z,
                                     std::int32_t bin, std::size_t area) {
        if (label <= 0) {
            if (need_prior_cells) ++a.unassigned_prior_rows;
            return;
        }
        const int index = label_index_value(a, label);
        PriorLabel& pl = a.labels[idx(index)];
        ++pl.count;
        if (image_prior) pl.pixel_area = area;
        if (!(need_prior_cells || want_scale)) return;
        if (need_prior_cells && bin < 0) return;
        pl.sum.note(x, y, z, bin);
    };
    auto note_prior_bounds = [&](int c, const TableRow& row) {
        PriorBounds& b = prior_bounds[idx(c)];
        if (!b.valid) {
            b = PriorBounds{true, row.x, row.x, row.y, row.y};
            return;
        }
        b.min_x = std::min(b.min_x, row.x);
        b.max_x = std::max(b.max_x, row.x);
        b.min_y = std::min(b.min_y, row.y);
        b.max_y = std::max(b.max_y, row.y);
    };

    result.n_rows = 0;
    result.passes = 1;
    input.for_each_row(scan_cols, [&](const TableRow& row) {
        const int c = spec.sections.section_of(row.x, row.y);
        if (c <= 0 || c > max_section) return;
        SectionAcc& a = acc[idx(c)];
        const bool keep_gene = !is_excluded(row.gene);
        if (keep_gene) {
            const auto g = idx(row.gene);
            if (g >= a.genes.size()) a.genes.resize(g + 1, 0);
            ++a.genes[g];
        }
        if (has_z) a.note_z(row.z);
        if (file_prior) {
            if (!keep_gene) return;
            const auto g = idx(row.gene);
            if (image_prior) {
                std::uint32_t r = 0, col = 0;
                if (image_window_pixel(row.x, row.y, image_meta.full_width,
                                       image_meta.full_height, &r, &col)) {
                    auto& gw = gene_windows[idx(c)];
                    if (g >= gw.size()) gw.resize(g + 1);
                    gw[g].add(r, col);
                }
                return;
            }
            note_prior_bounds(c, row);
            const int label = boundary_scan_labeler->label(row.x, row.y);
            const std::int64_t count = a.genes[g];
            std::int32_t bin = -1;
            if (need_prior_cells) {
                bin = static_cast<std::int32_t>(spec.plan_grid->index_of(row.x, row.y));
            }
            auto& pg = pending[idx(c)];
            if (g >= pg.size()) pg.resize(g + 1);
            if (count < min_genes) {
                pg[g].push_back(PendingPriorRow{label, row.x, row.y, row.z, bin});
                return;
            }
            if (count == min_genes) {
                for (const PendingPriorRow& p : pg[g]) {
                    accumulate_file_prior(a, p.label, p.x, p.y, p.z, p.bin, 0);
                }
                pg[g].clear();
            }
            accumulate_file_prior(a, label, row.x, row.y, row.z, bin, 0);
            return;
        }
        if (!need_prior && !need_prior_cells) return;
        // The kept-gene rule's counts are exact only when every counted gene
        // survives the gene table (then the second scan selects exactly these
        // rows); otherwise the rescan recounts them.
        accumulate_prior(a, row, need_prior && keep_gene, keep_gene);
    });
    pending.clear();
    input.check_input(false);  // the store pass reports the dropped rows
    result.n_rows = input.n_rows();

    // The gene tables decide which rows the store keeps.
    finish_gene_tables(spec, input, acc, max_section, any_prior, file_prior, result);

    // A second pass is needed only when --min-molecules-per-gene drops rows:
    // the kept-gene prior rule then counts only the stored rows, and the scale
    // estimate and the prior-cell geometry are those of the stored rows.
    // Without a drop the first pass already saw exactly the stored rows, so the
    // tables are complete.
    bool genes_dropped = false;
    for (int c = 1; c <= max_section && !genes_dropped; ++c) {
        const SectionAcc& a = acc[idx(c)];
        for (const std::int64_t count : a.genes) {
            if (count > 0 && count < min_genes) {
                genes_dropped = true;
                break;
            }
        }
    }
    if (file_prior) {
        if (image_prior) {
            const std::int64_t n_table_genes = static_cast<std::int64_t>(input.gene_names().size());
            std::vector<std::vector<char>> kept_genes(idx(max_section) + 1);
            std::vector<PriorImageWindow> windows(static_cast<std::size_t>(max_section) + 1);
            std::vector<std::pair<int, PriorImageWindow>> batch_windows;
            for (int c = 1; c <= max_section; ++c) {
                const SectionAcc& a = acc[idx(c)];
                auto& kept = kept_genes[idx(c)];
                kept.assign(idx(n_table_genes), 0);
                for (std::size_t g = 0; g < a.genes.size() && g < kept.size(); ++g) {
                    kept[g] = a.genes[g] >= min_genes ? 1 : 0;
                }
                PriorImageWindow window = image_meta;
                const auto& gw = gene_windows[idx(c)];
                for (std::size_t g = 0; g < gw.size() && g < kept.size(); ++g) {
                    if (!kept[g] || !gw[g].valid()) continue;
                    if (!window.valid) {
                        window.valid = true;
                        window.row0 = gw[g].row0;
                        window.row1 = gw[g].row1;
                        window.col0 = gw[g].col0;
                        window.col1 = gw[g].col1;
                    } else {
                        window.row0 = std::min(window.row0, gw[g].row0);
                        window.row1 = std::max(window.row1, gw[g].row1);
                        window.col0 = std::min(window.col0, gw[g].col0);
                        window.col1 = std::max(window.col1, gw[g].col1);
                    }
                }
                windows[idx(c)] = window;
                acc[idx(c)].image_window = window;
                acc[idx(c)].prior_bounds = prior_bounds[idx(c)];
                if (std::find(kept.begin(), kept.end(), static_cast<char>(1)) != kept.end()) {
                    batch_windows.emplace_back(c, window);
                }
            }
            std::vector<std::vector<ImageGeneWindow>>().swap(gene_windows);
            const auto batches = image_window_batches(batch_windows, spec.memory_limit_bytes);
            ScanColumns prior_cols = scan_cols;
            prior_cols.transcript_id = prior_cols.confidence = prior_cols.cluster = false;
            for (const auto& sections : batches) {
                ImageLabelerBatch batch(spec.prior.path, sections, windows, max_section);
                if (!batch.labelers.empty()) {
                    result.image_multi_label =
                        result.image_multi_label || batch.labelers.front()->multi_label();
                }
                input.for_each_row(prior_cols, [&](const TableRow& row) {
                    const int c = spec.sections.section_of(row.x, row.y);
                    if (c <= 0 || c > max_section) return;
                    ImagePriorLabeler* labeler = batch.by_section[idx(c)];
                    if (labeler == nullptr) return;
                    const auto& kept = kept_genes[idx(c)];
                    const auto g = idx(row.gene);
                    if (g >= kept.size() || !kept[g]) return;
                    const int label = labeler->label(row.x, row.y);
                    std::int32_t bin = -1;
                    if (need_prior_cells) {
                        bin = static_cast<std::int32_t>(
                            spec.plan_grid->index_of(row.x, row.y));
                    }
                    accumulate_file_prior(acc[idx(c)], label, row.x, row.y, row.z, bin,
                                          label > 0 ? labeler->area(label) : 0);
                });
                ++result.passes;
            }
        } else {
            for (int c = 1; c <= max_section; ++c) {
                acc[idx(c)].prior_bounds = prior_bounds[idx(c)];
            }
        }
    } else if ((defer_prior || need_prior_cells || want_scale) && genes_dropped) {
        result.passes = 2;
        // Discard what the first pass counted under the wider row set; the
        // scan below recomputes it in the same (input) order.
        for (auto& a : acc) {
            for (PriorLabel& label : a.labels) {
                if (defer_prior) label.count = 0;
                if (need_prior_cells || want_scale) label.sum = LabelSum{};
            }
            a.unassigned_prior_rows = 0;
        }
        // The genes each section keeps, by table gene index: those its table
        // lists (counted and above --min-molecules-per-gene).
        const std::int64_t n_table_genes = static_cast<std::int64_t>(input.gene_names().size());
        std::vector<std::vector<char>> kept_genes(idx(max_section) + 1);
        for (int c = 1; c <= max_section; ++c) {
            const SectionAcc& a = acc[idx(c)];
            auto& kept = kept_genes[idx(c)];
            kept.assign(idx(n_table_genes), 0);
            for (std::size_t g = 0; g < a.genes.size(); ++g) kept[g] = a.genes[g] >= min_genes ? 1 : 0;
        }
        // The optional columns were decided by the first pass.
        scan_cols.transcript_id = scan_cols.confidence = scan_cols.cluster = false;
        input.for_each_row(scan_cols, [&](const TableRow& row) {
            const int c = spec.sections.section_of(row.x, row.y);
            if (c <= 0 || c > max_section) return;
            const auto& kept = kept_genes[idx(c)];
            const auto g = idx(row.gene);
            if (g >= kept.size() || !kept[g]) return;
            accumulate_prior(acc[idx(c)], row, defer_prior, true);
        });
    }

    // The second moments of the prior segments for the -m estimate.
    if (want_scale || need_prior_cells) {
        for (const SectionAcc& a : acc) {
            for (const PriorLabel& label : a.labels) {
                const LabelSum& sum = label.sum;
                if (sum.n < kMinMoleculesSegmentSize) continue;
                const double n = static_cast<double>(sum.n);
                result.segment_moments.push_back(PriorSegmentMoments{n, (sum.m2x + sum.m2y) / n});
            }
        }
    }
    const int min_segment = spec.min_molecules_per_segment;
    const int min_cell = spec.min_molecules_per_cell;
    finish_prior_tables(spec, acc, need_prior_cells, want_scale, result, min_segment, min_cell);

    result.input_has_z = false;
    for (const auto& a : acc) result.input_has_z = result.input_has_z || a.saw_z;
    result.input_has_transcript_id = input.numeric(OptionalColumn::TranscriptId);
    result.input_has_confidence = input.numeric(OptionalColumn::Confidence);
    result.input_has_cluster = input.numeric(OptionalColumn::Cluster);
    return result;
}

/// The prior cells of the chunked sections from the table geometry, with the
/// labels that appear in more than one tissue section marked ineligible. The
/// `prior_index` of every cell is its index in the section table's
/// `prior_names`, which is how the store finds the snapped chunk of a row.
/// Every vector of `prior_geometry` is parallel to `prior_names`.
ChunkPriorInput collect_chunk_prior_cells(std::vector<ChunkSectionTable>& tables,
                                          std::int64_t unassigned_rows) {
    struct Ref {
        std::size_t table = 0;
        std::size_t index = 0;
    };
    // Every table of one input names its labels the same way (Atera cell ids
    // or the prior column's values), so the names identify the labels.
    std::unordered_map<std::string_view, Ref> first;
    for (std::size_t ti = 0; ti < tables.size(); ++ti) {
        ChunkSectionTable& table = tables[ti];
        table.prior_crosses_sections.assign(table.prior_names.size(), 0);
        for (std::size_t i = 0; i < table.prior_names.size(); ++i) {
            const auto [it, inserted] = first.emplace(table.prior_names[i], Ref{ti, i});
            if (inserted) continue;
            ChunkSectionTable& other = tables[it->second.table];
            if (other.section == table.section) continue;
            other.prior_crosses_sections[it->second.index] = 1;
            table.prior_crosses_sections[i] = 1;
        }
    }
    ChunkPriorInput out;
    out.unassigned_molecules = unassigned_rows;
    for (const auto& table : tables) {
        if (!table.prior_geometry_set) continue;
        const ChunkPriorGeometry& g = table.prior_geometry;
        for (std::size_t i = 0; i < table.prior_names.size(); ++i) {
            ChunkPriorCell cell;
            cell.section = table.section;
            cell.prior_index = static_cast<int>(i);
            cell.molecules = g.molecules[i];
            cell.cx = g.cx[i];
            cell.cy = g.cy[i];
            cell.x_min = g.x_min[i];
            cell.x_max = g.x_max[i];
            cell.y_min = g.y_min[i];
            cell.y_max = g.y_max[i];
            cell.crosses_sections = table.prior_crosses_sections[i] != 0;
            cell.bin_overflow = g.bin_overflow[i] != 0;
            cell.bin_begin = static_cast<std::int64_t>(out.bins.size());
            for (std::int64_t b = g.bin_offsets[i]; b < g.bin_offsets[i + 1]; ++b) {
                out.bins.push_back(g.bins[idx(b)]);
                out.bin_counts.push_back(g.bin_counts[idx(b)]);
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

nlohmann::ordered_json store_json(const ChunkStoreMeta& m);
nlohmann::ordered_json chunk_block_json(const ChunkPlan& plan, const ChunkStoreMeta* store);

struct OutChunk {
    /// The records of the chunk, written through a temporary file and renamed
    /// when the pass finishes (the buffer below bounds the memory of the
    /// whole pass, not one chunk).
    std::unique_ptr<ScratchWriter> file;
    std::vector<char> buffer;
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
};

} // namespace

ChunkRecordLayout ChunkRecordLayout::from_flags(int flags) {
    ChunkRecordLayout layout;
    layout.flags = flags;
    layout.bytes = 8 + 8 + ((flags & kChunkHasZ) ? 8 : 0) + 4 + ((flags & kChunkHasPrior) ? 4 : 0) +
                   8 + 1 + ((flags & kChunkHasTranscriptId) ? 8 : 0) +
                   ((flags & kChunkHasConfidence) ? 8 : 0) + ((flags & kChunkHasCluster) ? 4 : 0);
    return layout;
}

void ChunkRecordLayout::encode(const ChunkStoreRow& row, char* out) const {
    auto put = [&out](const auto& value) {
        std::memcpy(out, &value, sizeof(value));
        out += sizeof(value);
    };
    put(row.x);
    put(row.y);
    if (flags & kChunkHasZ) put(row.z);
    put(row.gene);
    if (flags & kChunkHasPrior) put(row.prior);
    put(row.input_row);
    put(static_cast<std::uint8_t>(row.core ? 0 : 1));
    if (flags & kChunkHasTranscriptId) put(row.transcript_id);
    if (flags & kChunkHasConfidence) put(row.confidence);
    if (flags & kChunkHasCluster) put(row.cluster);
}

void ChunkRecordLayout::decode(const char* in, ChunkStoreRow& row) const {
    auto get = [&in](auto& value) {
        std::memcpy(&value, in, sizeof(value));
        in += sizeof(value);
    };
    row = ChunkStoreRow{};
    get(row.x);
    get(row.y);
    if (flags & kChunkHasZ) get(row.z);
    get(row.gene);
    if (flags & kChunkHasPrior) get(row.prior);
    get(row.input_row);
    std::uint8_t halo = 0;
    get(halo);
    row.core = halo == 0;
    if (flags & kChunkHasTranscriptId) get(row.transcript_id);
    if (flags & kChunkHasConfidence) get(row.confidence);
    if (flags & kChunkHasCluster) get(row.cluster);
}

std::int64_t estimated_scratch_bytes(const ChunkPlan& plan, std::int64_t record_bytes,
                                     bool expected_counts) {
    std::int64_t rows = 0;
    for (const auto& c : plan.chunks) rows += c.core_molecules + c.halo_molecules;
    const int n_chunks = static_cast<int>(plan.chunks.size());
    const double edges_per_row = kScratchEdgesPerRow;
    const std::int64_t edges = static_cast<std::int64_t>(
        static_cast<double>(rows) * edges_per_row + 0.5);
    const std::int64_t half_edges = 2 * edges;
    // Every file a chunked run leaves in the scratch directory at its peak
    // (the finalisation runs before the fit files and the store are removed):
    // the store, the phase-1 distance/edge file, the fits' caches (the noise
    // graph and the filtered MRF graph), the per-row
    // intermediates of the fits and of the segmentation, and the streams the
    // finalisation writes (the stitch labels and the cells/polygon fragments;
    // the count matrices are written straight into the section's output, not
    // into the scratch). A file-mode fit's probability files are smaller than
    // the caches and are released before the segmentation.
    std::int64_t bytes = rows * record_bytes;
    bytes += (rows + edges) * 17;                     // .nbr: 17 B per row and per edge
    // A chunk above 2^31 - 1 rows writes its .nbr ids (store rows, edge ends)
    // at 8 B (molecule_index.h).
    for (const auto& c : plan.chunks) {
        const std::int64_t chunk_rows = c.core_molecules + c.halo_molecules;
        if (chunk_rows <= kMaxNarrowMolecules) continue;
        bytes += 4 * chunk_rows + 8 * static_cast<std::int64_t>(
                                          static_cast<double>(chunk_rows) * edges_per_row + 0.5);
    }
    // The half lists of the two caches (.nzg, .mrfg): a 4 B id per half-edge,
    // one unit-weight bit per 64 of them and a double for the quarter of the
    // edges that do not weigh exactly 1.0 (the measured whole-slide Atera
    // graphs: 6-9 %, so a quarter is the conservative case).
    constexpr std::int64_t kHalfEdgeBytes = 4 + 8 / 8 + 8 / 4;
    bytes += rows * 10 + half_edges * kHalfEdgeBytes;  // .nzg: distances, flags, half list
    bytes += rows * 5 + half_edges * kHalfEdgeBytes;   // .mrfg: core, offsets, half list
    bytes += rows * (8 + 12 + 4);                     // .conf, .mrf input, .labels
    bytes += rows * 32;                               // .seg molecule records
    if (expected_counts) bytes += rows * 13;          // .seg expected-count block
    bytes += rows * 4;                                // .fin stitch labels
    // The cell map and the finalisation's cells and polygon fragments: 2.2 kB
    // per cell on the measured 25.1 M crop (42 k cells).
    const std::int64_t cells = rows / 600 + static_cast<std::int64_t>(n_chunks);
    bytes += cells * (4 + 2304);                      // .map, final/<chunk>.*
    bytes += static_cast<std::int64_t>(n_chunks) * 4096 + 1048576;  // file headers
    return bytes;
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

/// The descriptors the process already holds (0 where /proc is not mounted; the
/// reserve below covers that).
int open_descriptor_count() {
#if defined(__unix__) || defined(__APPLE__)
    int n = 0;
    if (DIR* dir = ::opendir("/proc/self/fd")) {
        while (const dirent* entry = ::readdir(dir)) {
            if (entry->d_name[0] >= '0' && entry->d_name[0] <= '9') ++n;
        }
        ::closedir(dir);
    }
    return n;
#else
    return 0;
#endif
}

/// The chunk passes keep up to three files open per chunk (the store writes
/// one `.mol` temporary; the stitch opens the `.mol` and `.seg` streams and
/// the `.fin` writer of every chunk) on top of the descriptors the process
/// holds. The usual soft limit of open files is 1,024, which a plan above about
/// 320 chunks passes: raise the soft limit to what the passes need when the
/// hard limit allows it, and stop with the number to set otherwise (instead of
/// "cannot write 'chunk-31.mol'").
void ensure_open_file_capacity(int n_chunks) {
#if defined(__unix__) || defined(__APPLE__)
    struct rlimit limit {};
    if (::getrlimit(RLIMIT_NOFILE, &limit) != 0) return;
    const rlim_t need = static_cast<rlim_t>(
        3 * static_cast<std::int64_t>(n_chunks) + 64 + open_descriptor_count());
    if (limit.rlim_cur >= need) return;
    const bool hard_ok = limit.rlim_max == RLIM_INFINITY || limit.rlim_max >= need;
    if (hard_ok) {
        limit.rlim_cur = need;
        if (::setrlimit(RLIMIT_NOFILE, &limit) == 0) return;
    }
    throw std::runtime_error(
        "chunk store: the plan has " + std::to_string(n_chunks) + " chunks and the store and "
        "stitch passes need about " + std::to_string(static_cast<std::int64_t>(need)) + " open files, above "
        "the limit of this process; raise it with `ulimit -n " +
        std::to_string(static_cast<std::int64_t>(need)) + "` or plan fewer chunks (a larger "
        "--memory-limit or [chunks] molecules)");
#else
    (void)n_chunks;
#endif
}

void hash_doubles(Hasher64& h, std::initializer_list<double> values) {
    for (const double v : values) h.update(&v, sizeof(v));
}

void hash_input_files(Hasher64& h, const std::string& input, const PriorInputOptions& prior) {
    std::error_code ec;
    std::vector<fs::path> files;
    if (fs::is_directory(input, ec)) {
        for (const auto& entry : fs::recursive_directory_iterator(input, ec)) {
            if (entry.is_regular_file(ec)) files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());
    } else {
        files.emplace_back(input);
    }
    if ((prior.type == PriorInputType::Image || prior.type == PriorInputType::Boundary) &&
        !prior.path.empty() && fs::is_regular_file(prior.path, ec)) {
        files.emplace_back(prior.path);
    }
    std::sort(files.begin(), files.end());
    for (const fs::path& file : files) {
        h.update_string(file.string());
        const std::uint64_t size = fs::file_size(file, ec);
        const std::int64_t time = fs::last_write_time(file, ec).time_since_epoch().count();
        h.update(&size, sizeof(size));
        h.update(&time, sizeof(time));
    }
}

std::string hex_digest(const Hasher64& h) {
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h.digest()));
    return hex;
}

/// Everything that decides the bytes of a store: the input (the path and every
/// regular file under it with its size and modification time), the options of
/// the input pass, the plan (labels, chunks, halo, snapped cells) and the
/// tables. A store with the same fingerprint holds the same rows.
std::string store_fingerprint(const ChunkPlan& plan, const ChunkScanSpec& spec,
                              const ChunkTableResult& tables) {
    Hasher64 h;
    hash_input_files(h, spec.input, spec.prior);
    const MoleculeInputOptions& m = spec.molecules;
    for (const std::string* text : {&m.x_col, &m.y_col, &m.z_col, &m.gene_col, &m.qv_col,
                                    &m.exclude_genes, &spec.prior.column_name,
                                    &spec.prior.unassigned_label, &spec.prior.fov_column,
                                    &spec.prior.path}) {
        h.update_string(*text);
    }
    hash_doubles(h, {m.min_qv, m.x_min, m.x_max, m.y_min, m.y_max, m.z_min, m.z_max,
                     m.coordinate_scale, m.z_coordinate_scale});
    const std::int64_t ints[] = {m.force_2d, m.min_molecules_per_gene, m.ignore_input_errors,
                                 static_cast<std::int64_t>(spec.prior.type),
                                 spec.min_molecules_per_segment,
                                 plan.params.chunk_every_section};
    h.update(ints, sizeof(ints));
    h.update_string(spec.sections.to_json());
    h.update_string(plan.map.to_json());
    for (const ChunkInfo& c : plan.chunks) {
        const std::int64_t ids[] = {c.id, c.section, c.local_id};
        h.update(ids, sizeof(ids));
    }
    h.update_vector(plan.grid.mass);
    h.update_vector(plan.near_other_chunk);
    h.update_vector(plan.snapped_offsets);
    h.update_vector(plan.snapped_chunks);
    for (const ChunkHaloBox& box : plan.snapped_boxes) {
        h.update(&box.chunk, sizeof(box.chunk));
        hash_doubles(h, {box.box.x_min, box.box.x_max, box.box.y_min, box.box.y_max});
    }
    for (const ChunkPriorCellResult& r : plan.prior_results) {
        const std::int64_t cell[] = {r.section, r.prior_index, r.chunk};
        h.update(cell, sizeof(cell));
    }
    const std::int64_t columns[] = {tables.input_has_z, tables.input_has_transcript_id,
                                    tables.input_has_confidence, tables.input_has_cluster};
    h.update(columns, sizeof(columns));
    for (const ChunkSectionTable& t : tables.sections) {
        h.update(&t.section, sizeof(t.section));
        for (const auto* names : {&t.gene_names, &t.prior_names}) {
            for (const std::string& name : *names) h.update_string(name);
        }
        h.update_vector(t.gene_counts);
        h.update_vector(t.prior_keys);
        h.update_vector(t.prior_ids);
        h.update_vector(t.prior_values);
        hash_doubles(h, {t.scale, t.scale_std, t.has_prior_column ? 1.0 : 0.0,
                         t.labels_are_values ? 1.0 : 0.0});
    }
    return hex_digest(h);
}

} // namespace

std::string input_files_fingerprint(const std::string& input, const PriorInputOptions& prior) {
    Hasher64 h;
    hash_input_files(h, input, prior);
    return hex_digest(h);
}

std::optional<ChunkStoreMeta> reuse_chunk_store(const ChunkPlan& plan, const ChunkScanSpec& spec,
                                                const ChunkTableResult& tables,
                                                const std::string& dir) {
    std::ifstream saved(scratch_path(dir, ScratchKind::StoreFingerprint));
    std::string fingerprint;
    if (!(saved >> fingerprint) || fingerprint != store_fingerprint(plan, spec, tables)) {
        return std::nullopt;
    }
    ChunkStoreMeta meta;
    try {
        meta = ChunkStore(dir).meta();
    } catch (const std::exception&) {
        return std::nullopt;  // no chunks.json: the earlier pass did not finish
    }
    if (meta.chunks.size() != plan.chunks.size()) return std::nullopt;
    for (const ChunkStoreChunk& chunk : meta.chunks) {
        const std::int64_t rows = chunk.core_rows + chunk.halo_rows;
        std::error_code ec;
        const auto mol = fs::file_size(scratch_path(dir, ScratchKind::ChunkMol, chunk.id), ec);
        if (ec || static_cast<std::int64_t>(mol) != rows * meta.record_bytes) {
            return std::nullopt;
        }
    }
    return meta;
}

ChunkStoreMeta write_chunk_store(const ChunkPlan& plan, const ChunkScanSpec& spec,
                                 const ChunkTableResult& table_info, const std::string& dir,
                                 std::int64_t buffer_rows, std::int64_t max_buffered_rows) {
    const std::vector<ChunkSectionTable>& tables = table_info.sections;
    if (plan.chunks.empty()) throw std::invalid_argument("chunk store: the plan has no chunks");
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) throw std::runtime_error("chunk store: cannot create '" + dir + "': " + ec.message());
    remove_scratch_files(dir, kScratchStore);

    ChunkStoreMeta meta;
    meta.halo_um = plan.halo_um;
    if (table_info.input_has_z) meta.flags |= kChunkHasZ;
    if (table_info.input_has_transcript_id) meta.flags |= kChunkHasTranscriptId;
    if (table_info.input_has_confidence) meta.flags |= kChunkHasConfidence;
    if (table_info.input_has_cluster) meta.flags |= kChunkHasCluster;
    if ((spec.prior.type == PriorInputType::Column && !spec.prior.column_name.empty()) ||
        spec.prior.type == PriorInputType::Image ||
        spec.prior.type == PriorInputType::Boundary) {
        meta.flags |= kChunkHasPrior;
    }
    const ChunkRecordLayout layout = ChunkRecordLayout::from_flags(meta.flags);
    meta.record_bytes = static_cast<std::int32_t>(layout.bytes);
    meta.map = plan.map;

    ensure_scratch_space(dir, estimated_scratch_bytes(plan, meta.record_bytes,
                                                      spec.expected_counts));

    // Gene/prior lookups of every chunked section.
    struct Lookup {
        std::unordered_map<std::string, int> genes;
        /// The section's gene id of every table gene index (-1: not looked up).
        std::vector<int> gene_of_table;
        /// The section's table, for the prior id of a label index.
        const ChunkSectionTable* table = nullptr;
        /// The label index of every prior label, by Atera id or by a string_view
        /// of the table's name (the name lives in the table, which outlives the
        /// pass), so one lookup per row and no string per row.
        std::unordered_map<std::string_view, int> prior_index_by_name;
        std::unordered_map<std::uint64_t, int> prior_index_by_id;
        std::unordered_map<int, int> prior_index_by_value;
        /// The snapped chunk of every prior label, parallel to prior_names
        /// (0: the label keeps the geometric rule).
        std::vector<std::int32_t> prior_chunk;
        bool has_prior = false;
        bool by_id = false;
        bool by_value = false;
        bool is_3d = false;
    };
    std::unordered_map<int, Lookup> lookups;
    for (const auto& t : tables) {
        Lookup l;
        for (std::size_t i = 0; i < t.gene_names.size(); ++i) {
            l.genes.emplace(t.gene_names[i], static_cast<int>(i) + 1);
        }
        l.table = &t;
        l.has_prior = t.has_prior_column;
        l.prior_chunk.assign(t.prior_names.size(), 0);
        l.by_id = !t.prior_keys.empty();
        l.by_value = t.labels_are_values;
        for (std::size_t i = 0; i < t.prior_names.size(); ++i) {
            if (l.by_value) l.prior_index_by_value.emplace(t.prior_values[i], static_cast<int>(i));
            else if (l.by_id) l.prior_index_by_id.emplace(t.prior_keys[i], static_cast<int>(i));
            else l.prior_index_by_name.emplace(t.prior_names[i], static_cast<int>(i));
        }
        for (const auto& r : plan.prior_results) {
            if (r.section != t.section || r.chunk <= 0) continue;
            l.prior_chunk[idx(r.prior_index)] = r.chunk;
        }
        lookups.emplace(t.section, std::move(l));
    }

    const std::vector<std::int64_t> section_mass = plan.grid.section_masses();
    const int n_chunks = static_cast<int>(plan.chunks.size());
    ensure_open_file_capacity(n_chunks);
    std::vector<OutChunk> out(idx(n_chunks) + 1);
    meta.sections.reserve(tables.size());
    for (const auto& t : tables) {
        ChunkStoreSection c;
        c.id = t.section;
        c.n_molecules = idx(t.section) < section_mass.size()
            ? section_mass[idx(t.section)] : 0;
        c.gene_names = t.gene_names;
        c.gene_counts = t.gene_counts;
        c.scale = t.scale;
        c.scale_std = t.scale_std;
        c.has_prior = t.has_prior_column;
        meta.sections.push_back(std::move(c));
    }
    for (int k = 1; k <= n_chunks; ++k) {
        const ChunkInfo& info = plan.chunks[idx(k - 1)];
        OutChunk& o = out[idx(k)];
        o.file = std::make_unique<ScratchWriter>(scratch_path(dir, ScratchKind::ChunkMol, k), 0);
        o.buffer.reserve(idx(buffer_rows * meta.record_bytes));
        ChunkStoreChunk sc;
        sc.id = k;
        sc.section = info.section;
        sc.local_id = info.local_id;
        sc.box = BBox{info.x_min, info.y_min, info.x_max, info.y_max};
        meta.chunks.push_back(sc);
    }

    // z variation per section, to reproduce the loader's z collapse.
    struct ZState { bool saw = false; double first = 0; bool varies = false; };
    std::vector<ZState> kept_z(section_mass.size());
    auto note_z = [](ZState& s, double z) {
        if (!s.saw) { s.saw = true; s.first = z; }
        else if (z != s.first) s.varies = true;
    };

    std::int64_t buffered_bytes = 0;
    const std::int64_t buffer_limit = std::max<std::int64_t>(1, buffer_rows) * meta.record_bytes;
    const std::int64_t total_limit = std::max<std::int64_t>(1, max_buffered_rows) * meta.record_bytes;
    auto flush = [&](int k) {
        OutChunk& o = out[idx(k)];
        if (o.buffer.empty()) return;
        o.file->write(o.buffer.data(), o.buffer.size());
        buffered_bytes -= static_cast<std::int64_t>(o.buffer.size());
        o.buffer.clear();
    };
    auto flush_all = [&]() {
        for (int k = 1; k <= n_chunks; ++k) flush(k);
    };

    const int max_section = static_cast<int>(kept_z.size()) - 1;
    ScanColumns scan_cols = prior_scan_columns(spec);
    scan_cols.transcript_id = table_info.input_has_transcript_id;
    scan_cols.confidence = table_info.input_has_confidence;
    scan_cols.cluster = table_info.input_has_cluster;

    MoleculeTable input(spec.input, spec.molecules);
    std::int64_t unique_molecules = 0;
    meta.section_bounds.assign(static_cast<std::size_t>(max_section) + 1, MoleculeBox{});
    auto add_box = [](MoleculeBox& b, double x, double y, double z) {
        if (!b.valid) {
            b.valid = true;
            b.x_min = b.x_max = x;
            b.y_min = b.y_max = y;
            b.z_min = b.z_max = z;
            return;
        }
        b.x_min = std::min(b.x_min, x); b.x_max = std::max(b.x_max, x);
        b.y_min = std::min(b.y_min, y); b.y_max = std::max(b.y_max, y);
        b.z_min = std::min(b.z_min, z); b.z_max = std::max(b.z_max, z);
    };
    // The exact halo: a chunk is written only when the molecule itself is
    // within halo_um of the chunk's territory or of one of its snapped cells'
    // own boxes.
    const ChunkHaloProbe halo_probe(plan);
    std::vector<int> halo_candidates;
    const bool file_prior = spec.prior.type == PriorInputType::Image ||
                            spec.prior.type == PriorInputType::Boundary;
    std::vector<char> has_chunk(static_cast<std::size_t>(max_section) + 1, 0);
    for (const auto& chunk : plan.chunks) {
        if (chunk.section >= 1 && chunk.section <= max_section) {
            has_chunk[idx(chunk.section)] = 1;
        }
    }
    auto process_row = [&](const TableRow& row,
                           const std::vector<ImagePriorLabeler*>* image_labelers,
                           BoundaryPriorLabeler* boundary_labeler) {
        const int c = spec.sections.section_of(row.x, row.y);
        if (c <= 0 || c > max_section) return;
        if (file_prior && !has_chunk[idx(c)]) return;
        if (image_labelers != nullptr && (*image_labelers)[idx(c)] == nullptr) return;
        Lookup* lookup = nullptr;
        const auto lit = lookups.find(c);
        if (lit != lookups.end()) lookup = &lit->second;
        if (!lookup) return;
        // A molecule of a gene the section does not keep is not stored: the
        // density grid counted only kept genes, so its 16-unit bin may hold no
        // molecule of the plan at all (and belong to no chunk). The gene check
        // therefore comes before the chunk lookup.
        const auto table_gene = idx(row.gene);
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
        const int geometric = plan.map.labels[idx(bin)];
        int prior = 0;
        int prior_index = -1;
        if (lookup->has_prior) {
            if (file_prior) {
                const int label = image_labelers != nullptr
                    ? (*image_labelers)[idx(c)]->label(row.x, row.y)
                    : boundary_labeler->label(row.x, row.y);
                if (label > 0) {
                    const auto it = lookup->prior_index_by_value.find(label);
                    if (it != lookup->prior_index_by_value.end()) prior_index = it->second;
                }
            } else if (lookup->by_id) {
                if (row.has_prior_id &&
                    row.prior_id != std::numeric_limits<std::uint64_t>::max()) {
                    const auto it = lookup->prior_index_by_id.find(row.prior_id);
                    if (it != lookup->prior_index_by_id.end()) prior_index = it->second;
                }
            } else if (row.has_prior) {
                const auto it = lookup->prior_index_by_name.find(row.prior);
                if (it != lookup->prior_index_by_name.end()) prior_index = it->second;
            }
            if (prior_index >= 0) prior = lookup->table->prior_ids[idx(prior_index)];
        }
        const int snapped = prior_index >= 0 &&
            idx(prior_index) < lookup->prior_chunk.size()
                ? lookup->prior_chunk[idx(prior_index)] : 0;
        const int core = snapped > 0 ? snapped : geometric;
        if (core <= 0) {
            throw std::runtime_error("chunk store: molecule at (" + std::to_string(row.x) + ", " +
                                     std::to_string(row.y) + ") is in no chunk");
        }
        note_z(kept_z[idx(c)], row.z);
        add_box(meta.section_bounds[idx(c)], row.x, row.y, row.z);
        add_box(meta.molecule_bounds, row.x, row.y, row.z);
        unique_molecules++;
        ChunkStoreRow record;
        record.x = row.x;
        record.y = row.y;
        record.z = row.z;
        record.gene = gene;
        record.prior = prior;
        record.input_row = row.row;
        record.transcript_id = row.has_transcript_id ? row.transcript_id : 0;
        record.confidence = row.confidence;
        record.cluster = row.cluster;
        auto write_row = [&](int chunk_id, bool halo) {
            OutChunk& o = out[idx(chunk_id)];
            if (buffered_bytes >= total_limit) flush_all();
            record.core = !halo;
            o.buffer.resize(o.buffer.size() + idx(layout.bytes));
            layout.encode(record, o.buffer.data() + o.buffer.size() - layout.bytes);
            if (!halo) o.n_core++;
            o.n_rows++;
            buffered_bytes += layout.bytes;
            if (static_cast<std::int64_t>(o.buffer.size()) >= buffer_limit) flush(chunk_id);
        };
        write_row(core, false);
        // The territory bins and the snapped cells' boxes are both sources;
        // the probe measures the molecule's own distance to each. A molecule
        // in a snapped cell's bin but outside the cell's box is not its halo,
        // which is what keeps the halo around a seam tight. A chunk's halo is
        // inside its own tissue section: another section's molecules are segmented
        // with that section, never as a halo.
        if (!plan.near_other_chunk[idx(bin)]) return;
        halo_probe.chunks_near(row.x, row.y, halo_candidates);
        for (int halo_chunk : halo_candidates) {
            if (halo_chunk != core &&
                meta.chunks[idx(halo_chunk - 1)].section == c) {
                write_row(halo_chunk, true);
            }
        }
    };
    if (file_prior) {
        if (spec.prior.type == PriorInputType::Image) {
            std::vector<PriorImageWindow> windows(static_cast<std::size_t>(max_section) + 1);
            std::vector<std::pair<int, PriorImageWindow>> batch_windows;
            for (const auto& table : tables) {
                if (table.section < 1 || table.section > max_section ||
                    !has_chunk[idx(table.section)]) continue;
                windows[idx(table.section)] = table.image_window;
                batch_windows.emplace_back(table.section, table.image_window);
            }
            const auto batches = image_window_batches(batch_windows, spec.memory_limit_bytes);
            for (const auto& sections : batches) {
                ImageLabelerBatch batch(spec.prior.path, sections, windows, max_section, /*log=*/false);
                input.for_each_row(scan_cols, [&](const TableRow& row) {
                    process_row(row, &batch.by_section, nullptr);
                });
                flush_all();
            }
        } else {
            std::vector<PriorBounds> bounds(static_cast<std::size_t>(max_section) + 1);
            for (const auto& table : tables) {
                if (table.section >= 1 && table.section <= max_section) {
                    bounds[idx(table.section)] = table.prior_bounds;
                }
            }
            const PriorBounds ub = union_prior_bounds(bounds);
            BoundaryPriorLabeler boundary_labeler(spec.prior.path, ub.valid ? &ub : nullptr);
            input.for_each_row(scan_cols, [&](const TableRow& row) {
                process_row(row, nullptr, &boundary_labeler);
            });
            flush_all();
        }
    } else {
        input.for_each_row(scan_cols, [&](const TableRow& row) {
            process_row(row, nullptr, nullptr);
        });
    }
    // The loader's verdict on the invalid rows: dropped with a warning, or the
    // run stops above 0.1 % (unless --ignore-input-errors).
    input.check_input(true);
    const std::int64_t n_input_rows = input.n_rows();
    flush_all();

    // Per-section z collapse over the stored rows (the loader's rule) and
    // per-chunk headers.
    for (auto& section : meta.sections) {
        const std::size_t c = idx(section.id);
        const ZState& z = kept_z[c];
        section.is_3d = z.saw && z.varies;
        meta.is_3d = meta.is_3d || section.is_3d;
    }
    std::int64_t scratch = 0;
    for (int k = 1; k <= n_chunks; ++k) {
        OutChunk& o = out[idx(k)];
        o.file->commit();
        const std::int64_t chunk_scratch = o.n_rows * meta.record_bytes;
        scratch += chunk_scratch;
        meta.chunks[idx(k - 1)].core_rows = o.n_core;
        meta.chunks[idx(k - 1)].halo_rows = o.n_rows - o.n_core;
        meta.chunks[idx(k - 1)].scratch_bytes = chunk_scratch;
    }
    meta.n_molecules = std::accumulate(meta.chunks.begin(), meta.chunks.end(), std::int64_t{0},
        [](std::int64_t s, const ChunkStoreChunk& c) { return s + c.core_rows + c.halo_rows; });
    meta.n_input_rows = n_input_rows;
    meta.scratch_bytes = scratch;

    spdlog::debug("Chunk store: {} unique molecules written as {} rows", unique_molecules,
                  meta.n_molecules);
    write_text_file_atomically(scratch_path(dir, ScratchKind::StoreFingerprint),
                               store_fingerprint(plan, spec, table_info) + "\n");
    write_text_file_atomically(scratch_path(dir, ScratchKind::StoreJson),
                               store_json(meta).dump(1) + "\n");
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
        {"left_crossing_sections", s.left_crossing_sections},
        {"left_no_molecules", s.left_no_molecules},
        {"left_no_chunk", s.left_no_chunk},
        {"unassigned_molecules", s.unassigned_molecules},
    };
}

nlohmann::ordered_json box_json(const MoleculeBox& b) {
    return nlohmann::ordered_json{
        {"valid", b.valid}, {"x_min", b.x_min}, {"x_max", b.x_max},
        {"y_min", b.y_min}, {"y_max", b.y_max}, {"z_min", b.z_min}, {"z_max", b.z_max},
    };
}

MoleculeBox read_box(const nlohmann::json& j) {
    MoleculeBox b;
    b.valid = j.at("valid").get<bool>();
    b.x_min = j.at("x_min").get<double>();
    b.x_max = j.at("x_max").get<double>();
    b.y_min = j.at("y_min").get<double>();
    b.y_max = j.at("y_max").get<double>();
    b.z_min = j.at("z_min").get<double>();
    b.z_max = j.at("z_max").get<double>();
    return b;
}

nlohmann::ordered_json store_json(const ChunkStoreMeta& m) {
    nlohmann::ordered_json sections = nlohmann::ordered_json::array();
    for (const auto& c : m.sections) {
        sections.push_back({
            {"id", c.id}, {"n_molecules", c.n_molecules},
            {"scale", c.scale},
            {"scale_std", c.scale_std}, {"has_prior", c.has_prior}, {"is_3d", c.is_3d},
            {"gene_names", c.gene_names}, {"gene_counts", c.gene_counts},
        });
    }
    nlohmann::ordered_json chunks = nlohmann::ordered_json::array();
    for (const auto& c : m.chunks) {
        chunks.push_back({
            {"id", c.id}, {"section", c.section}, {"local_id", c.local_id},
            {"core_rows", c.core_rows}, {"halo_rows", c.halo_rows},
            {"scratch_bytes", c.scratch_bytes},
            {"box", {c.box.x_min, c.box.y_min, c.box.x_max, c.box.y_max}},
        });
    }
    nlohmann::ordered_json section_bounds = nlohmann::ordered_json::array();
    for (const MoleculeBox& b : m.section_bounds) section_bounds.push_back(box_json(b));
    return nlohmann::ordered_json{
        {"format", "baysor-chunk-store"},
        {"version", m.format_version},
        {"record_bytes", m.record_bytes},
        {"flags", m.flags},
        {"is_3d", m.is_3d},
        {"halo_um", m.halo_um},
        {"n_molecules", m.n_molecules},
        {"n_input_rows", m.n_input_rows},
        {"scratch_bytes", m.scratch_bytes},
        {"map", nlohmann::json(chunk_map_json(m.map))},
        {"molecule_bounds", box_json(m.molecule_bounds)},
        {"section_bounds", section_bounds},
        {"sections", sections},
        {"chunks", chunks},
    };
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
    m.is_3d = j.at("is_3d").get<bool>();
    m.halo_um = j.at("halo_um").get<double>();
    m.n_molecules = j.at("n_molecules").get<std::int64_t>();
    m.n_input_rows = j.at("n_input_rows").get<std::int64_t>();
    m.scratch_bytes = j.at("scratch_bytes").get<std::int64_t>();
    m.map = ChunkMap::from_json(j.at("map"));
    m.molecule_bounds = read_box(j.at("molecule_bounds"));
    for (const auto& box : j.at("section_bounds")) m.section_bounds.push_back(read_box(box));
    for (const auto& c : j.at("sections")) {
        ChunkStoreSection section;
        section.id = c.at("id").get<int>();
        section.n_molecules = c.at("n_molecules").get<std::int64_t>();
        section.scale = c.at("scale").get<double>();
        section.scale_std = c.at("scale_std").get<double>();
        section.has_prior = c.at("has_prior").get<bool>();
        section.is_3d = c.at("is_3d").get<bool>();
        section.gene_names = c.at("gene_names").get<std::vector<std::string>>();
        section.gene_counts = c.at("gene_counts").get<std::vector<std::int64_t>>();
        m.sections.push_back(std::move(section));
    }
    for (const auto& c : j.at("chunks")) {
        ChunkStoreChunk chunk;
        chunk.id = c.at("id").get<int>();
        chunk.section = c.at("section").get<int>();
        chunk.local_id = c.at("local_id").get<int>();
        chunk.core_rows = c.at("core_rows").get<std::int64_t>();
        chunk.halo_rows = c.at("halo_rows").get<std::int64_t>();
        chunk.scratch_bytes = c.at("scratch_bytes").get<std::int64_t>();
        const auto& box = c.at("box");
        chunk.box.x_min = box.at(0).get<double>();
        chunk.box.y_min = box.at(1).get<double>();
        chunk.box.x_max = box.at(2).get<double>();
        chunk.box.y_max = box.at(3).get<double>();
        m.chunks.push_back(chunk);
    }
    return m;
}

} // namespace

ChunkStore::ChunkStore(const std::string& dir) : dir_(dir) {
    std::ifstream in(scratch_path(dir, ScratchKind::StoreJson));
    if (!in) throw std::runtime_error("chunk store: no chunks.json in '" + dir + "'");
    meta_ = read_store_json(nlohmann::json::parse(in));
}

MoleculeData ChunkStore::load_chunk(int chunk_id, std::vector<std::uint8_t>* core) const {
    const auto it = std::find_if(meta_.chunks.begin(), meta_.chunks.end(),
                                 [chunk_id](const ChunkStoreChunk& c) { return c.id == chunk_id; });
    if (it == meta_.chunks.end()) {
        throw std::runtime_error("chunk store: no chunk " + std::to_string(chunk_id));
    }
    const ChunkStoreSection* section = nullptr;
    for (const auto& c : meta_.sections) if (c.id == it->section) section = &c;
    if (!section) throw std::runtime_error("chunk store: no section of chunk " +
                                             std::to_string(chunk_id));
    ChunkRowStream rows(*this, chunk_id);
    MoleculeData data;
    const std::size_t n = idx(rows.rows());
    data.gene_names = section->gene_names;
    data.x.resize(n);
    data.y.resize(n);
    data.gene.resize(n);
    data.input_row.resize(n);
    if ((meta_.flags & kChunkHasZ) && section->is_3d) data.z.resize(n);
    if (meta_.flags & kChunkHasPrior) data.prior_segmentation.resize(n);
    if (meta_.flags & kChunkHasTranscriptId) data.source_transcript_id.resize(n);
    if (meta_.flags & kChunkHasConfidence) data.confidence.resize(n);
    if (meta_.flags & kChunkHasCluster) data.cluster.resize(n);
    if (core) core->assign(n, 0);
    for (std::size_t i = 0; rows.next(); ++i) {
        const ChunkStoreRow& r = rows.row();
        data.x[i] = r.x;
        data.y[i] = r.y;
        if (!data.z.empty()) data.z[i] = r.z;
        data.gene[i] = r.gene;
        data.input_row[i] = r.input_row;
        if (!data.prior_segmentation.empty()) data.prior_segmentation[i] = r.prior;
        if (!data.source_transcript_id.empty()) data.source_transcript_id[i] = r.transcript_id;
        if (!data.confidence.empty()) data.confidence[i] = r.confidence;
        if (!data.cluster.empty()) data.cluster[i] = r.cluster;
        if (core) (*core)[i] = r.core ? 1 : 0;
    }
    return data;
}

// ============================================================================
// Streaming row reader (the stitching and finalisation passes)
// ============================================================================

ChunkRowStream::ChunkRowStream(const ChunkStore& store, int chunk_id,
                               std::int64_t block_records)
    : path_(scratch_path(store.dir(), ScratchKind::ChunkMol, chunk_id)),
      block_records_(std::max<std::int64_t>(1, block_records)) {
    const ChunkStoreMeta& meta = store.meta();
    const auto it = std::find_if(meta.chunks.begin(), meta.chunks.end(),
                                 [chunk_id](const ChunkStoreChunk& c) { return c.id == chunk_id; });
    if (it == meta.chunks.end()) {
        throw std::runtime_error("chunk store: no chunk " + std::to_string(chunk_id));
    }
    layout_ = ChunkRecordLayout::from_flags(meta.flags);
    rows_total_ = it->core_rows + it->halo_rows;
    chunk_id_ = chunk_id;
    std::error_code ec;
    const auto bytes = fs::file_size(path_, ec);
    if (ec) throw std::runtime_error("chunk store: missing file '" + path_ + "'");
    if (static_cast<std::int64_t>(bytes) != rows_total_ * layout_.bytes) {
        throw std::runtime_error("chunk store: '" + path_ +
                                 "' is truncated or has a size that does not match chunks.json");
    }
    file_.open(path_, std::ios::binary);
    if (!file_) throw std::runtime_error("chunk store: cannot open '" + path_ + "'");
    block_.resize(idx(block_records_ * layout_.bytes));
}

ChunkRowStream ChunkStore::rows(int chunk_id, std::int64_t block_records) const {
    return ChunkRowStream(*this, chunk_id, block_records);
}

void ChunkRowStream::fill() {
    block_rows_ = 0;
    block_pos_ = 0;
    if (loaded_ >= rows_total_) return;
    const std::int64_t want = std::min(block_records_, rows_total_ - loaded_);
    file_.read(block_.data(), static_cast<std::streamsize>(want * layout_.bytes));
    if (!file_ || file_.gcount() != want * layout_.bytes) {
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
    layout_.decode(block_.data() + block_pos_ * layout_.bytes, row_);
    ++block_pos_;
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
        << format_count(s.left_crossing_sections) << " crossing sections, "
        << format_count(s.left_no_molecules) << " no stored molecules, "
        << format_count(s.left_no_chunk) << " no chunk; "
        << format_count(s.unassigned_molecules) << " unassigned molecule"
        << (s.unassigned_molecules == 1 ? "" : "s") << " keep the geometric rule.";
    return out.str();
}

std::string chunk_summary(const ChunkPlan& plan) {
    if (plan.chunks.empty()) return "No chunk: every tissue section fits the budget.";
    std::int64_t min_core = std::numeric_limits<std::int64_t>::max(), max_core = 0;
    std::int64_t core = 0, halo = 0;
    for (const auto& c : plan.chunks) {
        min_core = std::min(min_core, c.core_molecules);
        max_core = std::max(max_core, c.core_molecules);
        core += c.core_molecules;
        halo += c.halo_molecules;
    }
    std::set<int> sections;
    for (const auto& c : plan.chunks) sections.insert(c.section);
    std::ostringstream out;
    out << plan.chunks.size() << " chunk" << (plan.chunks.size() == 1 ? "" : "s") << " for "
        << format_count(plan.chunked_molecules()) << " molecules in " << sections.size()
        << " tissue section" << (sections.size() == 1 ? "" : "s") << " (core "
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
        "chunk  section  core molecules  halo molecules  initial cells  predicted peak  "
        "binding stage");
    for (const auto& c : plan.chunks) {
        std::ostringstream line;
        line << " " << c.id << "  " << c.section << "  " << format_count(c.core_molecules)
             << "  " << format_count(c.halo_molecules) << "  "
             << format_count(c.predicted_cells_init) << "  "
             << format_bytes(static_cast<double>(c.predicted_peak_bytes)) << "  "
             << (c.predicted_binding_stage ? c.predicted_binding_stage : "");
        lines.push_back(line.str());
    }
    return lines;
}

namespace {

nlohmann::ordered_json chunk_block_json(const ChunkPlan& plan, const ChunkStoreMeta* store) {
    nlohmann::ordered_json sections = nlohmann::ordered_json::array();
    std::vector<int> section_ids;
    for (const auto& c : plan.chunks) {
        if (std::find(section_ids.begin(), section_ids.end(), c.section) == section_ids.end()) {
            section_ids.push_back(c.section);
        }
    }
    for (int cid : section_ids) {
        nlohmann::ordered_json chunks = nlohmann::ordered_json::array();
        for (const auto& c : plan.chunks) {
            if (c.section != cid) continue;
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
        sections.push_back({{"id", cid}, {"chunks", chunks}});
    }
    nlohmann::ordered_json block = {
        {"molecule_budget", plan.params.molecule_budget},
        {"target_molecules", plan.params.target_molecules},
        {"row_budget", plan.params.row_budget},
        {"split_chunks", plan.split_chunks},
        {"split_rounds", plan.split_rounds},
        {"bin_um", plan.grid.bin_um},
        {"halo_um", plan.halo_um},
        {"halo_bins", plan.halo_bins},
        {"margin_bins", plan.margin_bins},
        {"n_chunks", plan.chunks.size()},
        {"largest_chunk_molecules", plan.largest_chunk_molecules()},
        {"map", nlohmann::json(chunk_map_json(plan.map))},
        {"sections", sections},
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

std::string chunks_json(const ChunkPlan& plan) { return chunk_block_json(plan, nullptr).dump(); }

std::string chunks_run_info_json(const ChunkPlan& plan, const ChunkStoreMeta* store) {
    return chunk_block_json(plan, store).dump(1);
}

std::vector<std::uint8_t> chunks_png(const SectionDetection& det, const ChunkPlan& plan) {
    return sections_png(det, &plan.map);
}

} // namespace baysor
