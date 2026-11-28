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
std::int64_t boundary_at(const std::vector<std::int64_t>& axis_mass, double target,
                         int margin) {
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
            const std::int32_t c =
                col[static_cast<std::size_t>(v[static_cast<std::size_t>(q)] * nx + i)];
            if (c >= 0) result[static_cast<std::size_t>(j * nx + i)] = c;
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
    v.mass = it.mass.data();
    v.signal = it.signal.empty() ? nullptr : it.signal.data();
    v.occupied = it.occupied.data();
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
// The cut step: S2, shape-planned straight cuts
// ============================================================================

std::vector<ChunkCut> ShapeChunkCutter::plan_region(const ChunkRegionView& region,
                                                    std::int64_t leaves) const {
    if (leaves < 2 || region.width < 2 || region.height < 2) return {};
    const bool x_axis = region.width >= region.height;
    const std::int64_t n = x_axis ? region.width : region.height;
    if (n < 2) return {};
    // Shape plan: kx strips across the long axis, as even as possible.
    const double long_side = static_cast<double>(std::max(region.width, region.height));
    const double short_side = static_cast<double>(std::max<std::int64_t>(
        std::min(region.width, region.height), 1));
    const double aspect = long_side / short_side;
    std::int64_t kx = static_cast<std::int64_t>(
        std::nearbyint(std::sqrt(static_cast<double>(leaves) * aspect)));
    kx = std::clamp<std::int64_t>(kx, 1, leaves);
    if (kx < 2) kx = 2;
    std::vector<std::int64_t> axis_mass(static_cast<std::size_t>(n), 0);
    if (x_axis) {
        for (std::int64_t j = 0; j < region.height; ++j) {
            for (std::int64_t i = 0; i < region.width; ++i) {
                axis_mass[static_cast<std::size_t>(i)] +=
                    region.mass[static_cast<std::size_t>(j * region.width + i)];
            }
        }
    } else {
        for (std::int64_t j = 0; j < region.height; ++j) {
            for (std::int64_t i = 0; i < region.width; ++i) {
                axis_mass[static_cast<std::size_t>(j)] +=
                    region.mass[static_cast<std::size_t>(j * region.width + i)];
            }
        }
    }
    const std::int64_t base = leaves / kx;
    const std::int64_t rem = leaves % kx;
    std::int64_t cumulative = 0;
    std::int64_t previous = 0;
    std::vector<ChunkCut> out;
    for (std::int64_t s = 0; s + 1 < kx; ++s) {
        cumulative += base + (s < rem ? 1 : 0);
        const double target =
            static_cast<double>(region.total_mass) * static_cast<double>(cumulative) /
            static_cast<double>(leaves);
        const std::int64_t b = boundary_at(axis_mass, target, margin_bins_);
        if (b <= previous || b >= n) return {};
        previous = b;
        ChunkCut cut;
        cut.axis = x_axis ? 'x' : 'y';
        cut.boundary.assign(static_cast<std::size_t>(x_axis ? region.height : region.width),
                            static_cast<std::int64_t>(b));
        out.push_back(std::move(cut));
    }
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

ChunkPlan plan_chunks(const ChunkGrid& grid, const ChunkParams& params, double scale,
                      const ChunkCutPlanner* planner) {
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
    ShapeChunkCutter default_planner(plan.margin_bins);
    const ChunkCutPlanner& cutter = planner ? *planner : default_planner;

    std::int32_t max_component = 0;
    for (std::int32_t c : grid.component) max_component = std::max(max_component, c);
    std::vector<std::int64_t> component_mass(static_cast<std::size_t>(max_component) + 1, 0);
    for (std::size_t b = 0; b < grid.mass.size(); ++b) {
        const std::int32_t c = grid.component[b];
        if (c > 0) component_mass[static_cast<std::size_t>(c)] += grid.mass[b];
    }

    plan.map.base_bin = params.bin_um;
    plan.map.origin_x = grid.origin_x;
    plan.map.origin_y = grid.origin_y;
    plan.map.nx = grid.nx;
    plan.map.ny = grid.ny;
    plan.map.labels.assign(static_cast<std::size_t>(grid.n_bins()), 0);

    for (std::int32_t c = 1; c <= max_component; ++c) {
        if (component_mass[static_cast<std::size_t>(c)] <= params.molecule_budget) continue;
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

        std::int64_t local_id = 0;
        struct Frame { PlanItem item; };
        std::vector<Frame> stack;
        stack.push_back(Frame{std::move(root)});
        while (!stack.empty()) {
            PlanItem it = std::move(stack.back().item);
            stack.pop_back();
            const std::int64_t total = std::accumulate(it.mass.begin(), it.mass.end(),
                                                       std::int64_t{0});
            const std::int64_t leaves = std::max<std::int64_t>(
                1, static_cast<std::int64_t>(std::ceil(
                       static_cast<double>(total) / static_cast<double>(params.molecule_budget))));
            bool unsplit = leaves <= 1;
            std::vector<PlanItem> strips;
            if (!unsplit) {
                const ChunkRegionView view = region_view(it);
                const std::vector<ChunkCut> cuts = cutter.plan_region(view, leaves);
                if (cuts.empty()) {
                    unsplit = true;
                } else {
                    const std::int64_t w = it.i1 - it.i0, h = it.j1 - it.j0;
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
                ChunkInfo info;
                info.id = static_cast<int>(plan.chunks.size()) + 1;
                info.component = c;
                info.local_id = static_cast<int>(++local_id);
                for (std::int64_t j = 0; j < it.j1 - it.j0; ++j) {
                    for (std::int64_t i = 0; i < it.i1 - it.i0; ++i) {
                        const std::size_t local = static_cast<std::size_t>(
                            j * (it.i1 - it.i0) + i);
                        if (!it.occupied[local]) continue;
                        const std::int64_t gi = it.i0 + i, gj = it.j0 + j;
                        plan.map.labels[static_cast<std::size_t>(gj * grid.nx + gi)] = info.id;
                    }
                }
                plan.chunks.push_back(std::move(info));
            } else {
                for (auto s = strips.rbegin(); s != strips.rend(); ++s) {
                    stack.push_back(Frame{std::move(*s)});
                }
            }
        }
    }
    plan.map.n_chunks = static_cast<int>(plan.chunks.size());
    if (plan.chunks.empty()) return plan;

    // The territory: every empty bin inside a chunked component's occupied
    // bounding box gets the chunk of the nearest occupied bin of the component.
    {
        std::vector<std::uint8_t> done(static_cast<std::size_t>(max_component) + 1, 0);
        for (const auto& chunk : plan.chunks) {
            if (done[static_cast<std::size_t>(chunk.component)]) continue;
            done[static_cast<std::size_t>(chunk.component)] = 1;
            const int c = chunk.component;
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
                    label[local] = grid.component[global] == c ? plan.map.labels[global] : 0;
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
                    plan.map.labels[global] = label[local];
                }
            }
        }
    }

    // Chunk statistics from the territory.
    std::vector<std::vector<std::int32_t>> bins_of(plan.chunks.size() + 1);
    for (std::int64_t j = 0; j < grid.ny; ++j) {
        for (std::int64_t i = 0; i < grid.nx; ++i) {
            const std::size_t b = static_cast<std::size_t>(j * grid.nx + i);
            const int id = plan.map.labels[b];
            if (id <= 0) continue;
            auto& info = plan.chunks[static_cast<std::size_t>(id - 1)];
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
            bins_of[static_cast<std::size_t>(id)].push_back(static_cast<std::int32_t>(b));
        }
    }

    // The halo of every chunk: a conservative Chebyshev dilation of its
    // territory by halo_bins, restricted to the chunk's component.
    std::vector<std::vector<std::int32_t>> halos(plan.chunks.size() + 1);
    const std::int64_t nbins = grid.n_bins();
    if (plan.halo_bins > 0) {
        std::vector<std::int32_t> mark(static_cast<std::size_t>(nbins), 0);
        const int r = plan.halo_bins;
        for (std::size_t k = 1; k <= plan.chunks.size(); ++k) {
            const ChunkInfo& info = plan.chunks[k - 1];
            if (bins_of[k].empty()) continue;
            std::int64_t bi0 = grid.nx, bj0 = grid.ny, bi1 = 0, bj1 = 0;
            for (std::int32_t b : bins_of[k]) {
                const std::int64_t i = b % grid.nx, j = b / grid.nx;
                bi0 = std::min(bi0, i); bi1 = std::max(bi1, i + 1);
                bj0 = std::min(bj0, j); bj1 = std::max(bj1, j + 1);
            }
            for (std::int32_t b : bins_of[k]) {
                const std::int64_t i = b % grid.nx, j = b / grid.nx;
                for (std::int64_t dj = -r; dj <= r; ++dj) {
                    const std::int64_t jj = j + dj;
                    if (jj < 0 || jj >= grid.ny) continue;
                    for (std::int64_t di = -r; di <= r; ++di) {
                        const std::int64_t ii = i + di;
                        if (ii < 0 || ii >= grid.nx) continue;
                        const std::size_t nb = static_cast<std::size_t>(jj * grid.nx + ii);
                        if (grid.component[nb] != info.component) continue;
                        mark[nb] = static_cast<std::int32_t>(k);
                    }
                }
            }
            const std::int64_t ei0 = std::max<std::int64_t>(0, bi0 - r);
            const std::int64_t ei1 = std::min<std::int64_t>(grid.nx, bi1 + r);
            const std::int64_t ej0 = std::max<std::int64_t>(0, bj0 - r);
            const std::int64_t ej1 = std::min<std::int64_t>(grid.ny, bj1 + r);
            for (std::int64_t j = ej0; j < ej1; ++j) {
                for (std::int64_t i = ei0; i < ei1; ++i) {
                    const std::size_t b = static_cast<std::size_t>(j * grid.nx + i);
                    if (mark[b] != static_cast<std::int32_t>(k)) continue;
                    mark[b] = 0;
                    if (plan.map.labels[b] == static_cast<std::int32_t>(k)) continue;
                    halos[k].push_back(static_cast<std::int32_t>(b));
                    plan.chunks[k - 1].halo_bins++;
                    plan.chunks[k - 1].halo_molecules += grid.mass[b];
                }
            }
        }
    }
    plan.halo_offsets.assign(static_cast<std::size_t>(nbins) + 1, 0);
    for (std::size_t k = 1; k <= plan.chunks.size(); ++k) {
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
    // Ascending chunk id within a bin, matching the order of the per-bin list.
    for (std::size_t k = 1; k <= plan.chunks.size(); ++k) {
        for (std::int32_t b : halos[k]) {
            plan.halo_chunks[static_cast<std::size_t>(cursor[static_cast<std::size_t>(b)]++)] =
                static_cast<std::int32_t>(k);
        }
    }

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
        if (c > 0 && component_mass[static_cast<std::size_t>(c)] > params.molecule_budget) {
            chunked_grid_mass += grid.mass[b];
        }
    }
    if (core_sum != chunked_grid_mass) {
        plan.notes.push_back("the chunk cores hold " + std::to_string(core_sum) +
                             " molecules of the " + std::to_string(chunked_grid_mass) +
                             " molecules of the chunked components");
    }
    return plan;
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

void predict_chunk_peaks(ChunkPlan& plan, int n_genes, int n_dims, int n_threads,
                         bool ncv_colors, bool plot, const SegmentationOptions& seg_opts) {
    for (auto& chunk : plan.chunks) {
        const std::int64_t molecules = std::max<std::int64_t>(
            1, chunk.core_molecules + chunk.halo_molecules);
        chunk.predicted_peak_bytes = static_cast<std::int64_t>(std::llround(
            estimate_for_run(molecules, n_genes, n_dims, n_threads, ncv_colors, plot,
                             seg_opts).peak_rss_bytes));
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

/// Per-label accumulators of one component during the table pass.
struct LabelSum {
    double x = 0, y = 0, z = 0;
};

struct ComponentAcc {
    bool active = false;
    std::unordered_map<std::string, std::int64_t> genes;
    std::unordered_map<std::string, std::int64_t> prior_counts;
    std::unordered_map<std::uint64_t, std::int64_t> prior_id_counts;
    std::unordered_map<std::string, LabelSum> prior_sums;
    std::unordered_map<std::uint64_t, LabelSum> prior_id_sums;
    bool saw_z = false;
    double first_z = 0;
    bool z_varies = false;
    void note_z(double z) {
        if (!saw_z) { saw_z = true; first_z = z; }
        else if (z != first_z) z_varies = true;
    }
};

struct InputColumns {
    bool z = false;
    bool prior = false;
    bool transcript = false;
    bool confidence = false;
    bool cluster = false;
    bool nuclei_probs = false;
};

InputColumns input_columns(const std::string& path, const ChunkScanSpec& spec) {
    InputColumns out;
    if (is_atera_transcripts(path)) {
        out.z = !spec.molecules.force_2d;
        out.prior = spec.prior.type == PriorInputType::Column && !spec.prior.column_name.empty();
        out.transcript = true;
        return out;
    }
    const auto columns = peek_table_columns(path);
    auto find = [&](const std::string& name) -> const TableColumn* {
        for (const auto& c : columns) if (c.name == name) return &c;
        return nullptr;
    };
    out.z = !spec.molecules.force_2d && find(spec.molecules.z_col) != nullptr;
    if (spec.prior.type == PriorInputType::Column && !spec.prior.column_name.empty()) {
        out.prior = find(spec.prior.column_name) != nullptr;
    }
    if (const TableColumn* c = find("transcript_id")) {
        out.transcript = c->kind == ColumnKind::Integer || c->kind == ColumnKind::Float;
    }
    out.confidence = find("confidence") != nullptr;
    out.cluster = find("cluster") != nullptr;
    out.nuclei_probs = find("nuclei_probs") != nullptr;
    return out;
}

/// The label of a scanned row's prior, when the row has one.
bool prior_label(const ScannedRow& row, const PriorInputOptions& prior, std::string& name,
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
    name = row.prior;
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
    const InputColumns cols = input_columns(spec.input, spec);
    if (spec.prior.type == PriorInputType::Column && !spec.prior.column_name.empty() &&
        !cols.prior) {
        throw std::runtime_error("chunk tables: prior column '" + spec.prior.column_name +
                                 "' not found in '" + spec.input + "'");
    }
    const bool prior_column = cols.prior;
    const bool want_scale = spec.estimate_scale_from_prior && prior_column;
    const bool need_prior = (spec.need_prior_counts || want_scale) && prior_column;
    const ChunkPriorCount rule = chunk_prior_count_rule(spec.input, spec.prior);
    const bool defer_prior = need_prior && rule == ChunkPriorCount::KeptGenes &&
                             spec.molecules.min_molecules_per_gene > 1;

    ScanColumns scan_cols;
    scan_cols.prior = prior_column;
    scan_cols.prior_column = spec.prior.column_name;
    scan_cols.prior_fov_column = spec.prior.fov_column;
    scan_cols.prior_unassigned_label = spec.prior.unassigned_label;
    scan_cols.transcript_id = cols.transcript;
    scan_cols.confidence = cols.confidence;
    scan_cols.cluster = cols.cluster;
    scan_cols.nuclei_probs = cols.nuclei_probs;

    bool transcript_failure = false;
    auto add_prior = [&](ComponentAcc& a, const std::string& name, std::uint64_t key,
                         bool by_id) {
        if (by_id) ++a.prior_id_counts[key];
        else ++a.prior_counts[name];
    };
    auto add_centroid = [&](ComponentAcc& a, const ScannedRow& row, const std::string& name,
                            std::uint64_t key, bool by_id) {
        if (!want_scale) return;
        if (by_id) {
            auto& s = a.prior_id_sums[key];
            s.x += row.x; s.y += row.y; s.z += row.z;
        } else {
            auto& s = a.prior_sums[name];
            s.x += row.x; s.y += row.y; s.z += row.z;
        }
    };

    result.n_rows = 0;
    scan_dataset(spec.input, spec.molecules, [&](const ScannedRow& row) {
        const int c = spec.components.component_of(row.x, row.y);
        if (c <= 0 || c > max_component || !acc[static_cast<std::size_t>(c)].active) return;
        ComponentAcc& a = acc[static_cast<std::size_t>(c)];
        const bool keep_gene = !row.gene.empty() && !excluded(row.gene);
        if (keep_gene) ++a.genes[row.gene];
        if (cols.z) a.note_z(row.z);
        if (scan_cols.transcript_id && !row.has_transcript_id) transcript_failure = true;
        if (!need_prior) return;
        std::string name;
        std::uint64_t key = 0;
        bool by_id = false;
        if (!prior_label(row, spec.prior, name, key, by_id)) return;
        if (!defer_prior && (rule == ChunkPriorCount::AllStaticRows || keep_gene)) {
            add_prior(a, name, key, by_id);
        }
        add_centroid(a, row, name, key, by_id);
    }, &result.n_rows, scan_cols);

    // Gene tables of the chunked components: the monolith loader's gene list
    // after --exclude-genes and --min-molecules-per-gene.
    const std::int64_t min_genes = std::max<std::int64_t>(1, spec.molecules.min_molecules_per_gene);
    for (int c = 0; c <= max_component; ++c) {
        ComponentAcc& a = acc[static_cast<std::size_t>(c)];
        if (!a.active) continue;
        ChunkComponentTable table;
        table.component = c;
        std::vector<std::pair<std::string, std::int64_t>> genes;
        for (const auto& [name, count] : a.genes) {
            if (count >= min_genes) genes.emplace_back(name, count);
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

    // The kept-gene prior rule needs the gene tables: count in a second pass.
    if (defer_prior) {
        std::vector<std::unordered_map<std::string, int>> gene_ids(
            static_cast<std::size_t>(max_component) + 1);
        for (const auto& table : result.components) {
            auto& map = gene_ids[static_cast<std::size_t>(table.component)];
            for (std::size_t i = 0; i < table.gene_names.size(); ++i) {
                map.emplace(table.gene_names[i], static_cast<int>(i) + 1);
            }
        }
        scan_dataset(spec.input, spec.molecules, [&](const ScannedRow& row) {
            const int c = spec.components.component_of(row.x, row.y);
            if (c <= 0 || c > max_component || !acc[static_cast<std::size_t>(c)].active) return;
            const auto& ids = gene_ids[static_cast<std::size_t>(c)];
            if (row.gene.empty() || ids.find(row.gene) == ids.end()) return;
            std::string name;
            std::uint64_t key = 0;
            bool by_id = false;
            if (!prior_label(row, spec.prior, name, key, by_id)) return;
            add_prior(acc[static_cast<std::size_t>(c)], name, key, by_id);
        }, nullptr, scan_cols);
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

        if (want_scale) {
            std::vector<std::array<double, 3>> centres;
            for (std::size_t i = 0; i < table.prior_names.size(); ++i) {
                if (table.prior_ids[i] <= 0) continue;
                if (table.prior_counts[i] < spec.min_molecules_per_cell) continue;
                LabelSum sum;
                if (!table.prior_keys.empty()) {
                    const auto it = a.prior_id_sums.find(table.prior_keys[i]);
                    if (it == a.prior_id_sums.end()) continue;
                    sum = it->second;
                } else {
                    const auto it = a.prior_sums.find(table.prior_names[i]);
                    if (it == a.prior_sums.end()) continue;
                    sum = it->second;
                }
                const double n = static_cast<double>(table.prior_counts[i]);
                centres.push_back({sum.x / n, sum.y / n, sum.z / n});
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
    result.input_has_transcript_id = cols.transcript && !transcript_failure;
    result.input_has_confidence = cols.confidence;
    result.input_has_cluster = cols.cluster;
    result.input_has_nuclei_probs = cols.nuclei_probs;
    return result;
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
    if (flags & kChunkHasNucleiProbs) n += 8;
    return n;
}

struct OutChunk {
    std::ofstream file;
    std::vector<char> buffer;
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

std::int64_t estimated_scratch_bytes(const ChunkPlan& plan, std::int64_t record_bytes) {
    std::int64_t rows = 0;
    for (const auto& c : plan.chunks) rows += c.core_molecules + c.halo_molecules;
    return rows * record_bytes + static_cast<std::int64_t>(plan.chunks.size()) * kChunkHeaderBytes +
           1048576;
}

void remove_chunk_store(const std::string& dir) {
    std::error_code ec;
    if (!is_chunk_store(dir)) return;
    fs::remove(fs::path(dir) / "chunks.json", ec);
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("chunk-", 0) == 0 && entry.path().extension() == ".mol") {
            fs::remove(entry.path(), ec);
        }
    }
}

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
    if (table_info.input_has_z) meta.flags |= kChunkHasZ;
    if (table_info.input_has_transcript_id) meta.flags |= kChunkHasTranscriptId;
    if (table_info.input_has_confidence) meta.flags |= kChunkHasConfidence;
    if (table_info.input_has_cluster) meta.flags |= kChunkHasCluster;
    if (table_info.input_has_nuclei_probs) meta.flags |= kChunkHasNucleiProbs;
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

    const std::int64_t estimate = estimated_scratch_bytes(plan, meta.record_bytes);
    const fs::space_info space = fs::space(dir, ec);
    if (!ec && static_cast<std::int64_t>(space.available) < estimate) {
        throw std::runtime_error(
            "chunk store: the scratch directory '" + dir + "' has " +
            format_bytes(static_cast<double>(space.available)) + " free, the store needs about " +
            format_bytes(static_cast<double>(estimate)) + " (--chunk-scratch, --keep-scratch)");
    }

    // Gene/prior lookups of every chunked component.
    struct Lookup {
        std::unordered_map<std::string, int> genes;
        std::unordered_map<std::string, int> prior_by_name;
        std::unordered_map<std::uint64_t, int> prior_by_id;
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
        if (!t.prior_keys.empty()) {
            l.by_id = true;
            for (std::size_t i = 0; i < t.prior_keys.size(); ++i) {
                l.prior_by_id.emplace(t.prior_keys[i], t.prior_ids[i]);
            }
        } else {
            for (std::size_t i = 0; i < t.prior_names.size(); ++i) {
                l.prior_by_name.emplace(t.prior_names[i], t.prior_ids[i]);
            }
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
        buffered_bytes -= static_cast<std::int64_t>(o.buffer.size());
        o.buffer.clear();
    };
    auto flush_all = [&]() {
        for (int k = 1; k <= n_chunks; ++k) {
            OutChunk& o = out[static_cast<std::size_t>(k)];
            if (o.buffer.empty()) continue;
            o.file.write(o.buffer.data(), static_cast<std::streamsize>(o.buffer.size()));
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
    scan_cols.nuclei_probs = table_info.input_has_nuclei_probs;

    std::int64_t n_input_rows = 0;
    std::int64_t unique_molecules = 0;
    scan_dataset(spec.input, spec.molecules, [&](const ScannedRow& row) {
        const int c = spec.components.component_of(row.x, row.y);
        if (c <= 0 || c > max_component) return;
        const Lookup* lookup = nullptr;
        const auto lit = lookups.find(c);
        if (lit != lookups.end()) lookup = &lit->second;
        if (!lookup) return;
        note_z(static_z[static_cast<std::size_t>(c)], row.z);
        // A molecule of a gene the piece does not keep is not stored: the
        // density grid counted only kept genes, so its 16-unit bin may hold no
        // molecule of the plan at all (and belong to no chunk). The gene check
        // therefore comes before the chunk lookup.
        int gene = 0;
        if (!row.gene.empty()) {
            const auto it = lookup->genes.find(row.gene);
            if (it != lookup->genes.end()) gene = it->second;
        }
        if (gene <= 0) return;
        const std::int64_t bin = plan.grid.index_of(row.x, row.y);
        if (bin < 0) {
            throw std::runtime_error("chunk store: molecule at (" + std::to_string(row.x) + ", " +
                                     std::to_string(row.y) + ") is outside the chunk plan grid");
        }
        const int core = plan.map.labels[static_cast<std::size_t>(bin)];
        if (core <= 0) {
            throw std::runtime_error("chunk store: molecule at (" + std::to_string(row.x) + ", " +
                                     std::to_string(row.y) + ") is in no chunk");
        }
        int prior = 0;
        if (lookup->has_prior) {
            if (lookup->by_id) {
                if (row.has_prior_id &&
                    row.prior_id != std::numeric_limits<std::uint64_t>::max()) {
                    const auto it = lookup->prior_by_id.find(row.prior_id);
                    if (it != lookup->prior_by_id.end()) prior = it->second;
                }
            } else if (row.has_prior) {
                const auto it = lookup->prior_by_name.find(row.prior);
                if (it != lookup->prior_by_name.end()) prior = it->second;
            }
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
            if (meta.flags & kChunkHasPrior) append_value(o.buffer, prior);
            append_value(o.buffer, row.row);
            const std::uint8_t flag = halo ? 1 : 0;
            append_value(o.buffer, flag);
            if (meta.flags & kChunkHasTranscriptId) {
                append_value(o.buffer, row.has_transcript_id ? row.transcript_id : std::uint64_t{0});
            }
            if (meta.flags & kChunkHasConfidence) append_value(o.buffer, row.confidence);
            if (meta.flags & kChunkHasCluster) append_value(o.buffer, row.cluster);
            if (meta.flags & kChunkHasNucleiProbs) append_value(o.buffer, row.nuclei_probs);
            o.buffered++;
            if (!halo) o.n_core++;
            o.n_rows++;
            buffered_bytes += static_cast<std::int64_t>(o.buffer.size() - before);
            if (static_cast<std::int64_t>(o.buffer.size()) >= buffer_limit) flush(chunk_id);
        };
        write_row(core, false);
        for (std::int32_t h = plan.halo_offsets[static_cast<std::size_t>(bin)];
             h < plan.halo_offsets[static_cast<std::size_t>(bin) + 1]; ++h) {
            const int halo_chunk = plan.halo_chunks[static_cast<std::size_t>(h)];
            if (halo_chunk == core) continue;
            write_row(halo_chunk, true);
        }
    }, &n_input_rows, scan_cols);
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
        std::error_code size_ec;
        const auto bytes = fs::file_size(fs::path(dir) / chunk_file_name(k), size_ec);
        if (!size_ec) scratch += static_cast<std::int64_t>(bytes);
        meta.chunks[static_cast<std::size_t>(k - 1)].core_rows = o.n_core;
        meta.chunks[static_cast<std::size_t>(k - 1)].halo_rows = o.n_rows - o.n_core;
        meta.chunks[static_cast<std::size_t>(k - 1)].scratch_bytes =
            size_ec ? 0 : static_cast<std::int64_t>(bytes);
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
        });
    }
    nlohmann::ordered_json grid = {
        {"bin_um", m.grid.bin_um},
        {"origin", {m.grid.origin_x, m.grid.origin_y}},
        {"shape", {m.grid.nx, m.grid.ny}},
    };
    return nlohmann::ordered_json{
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
                    {"shared_parameters", m.params.shared_parameters}}},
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
    if (meta_.flags & kChunkHasNucleiProbs) data.nuclei_probs.resize(static_cast<std::size_t>(n));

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
        if (meta_.flags & kChunkHasNucleiProbs) {
            double nuclei = 0;
            get(&nuclei, sizeof(nuclei));
            data.nuclei_probs[idx] = nuclei;
        }
    }
    return data;
}

// ============================================================================
// Diagnostics
// ============================================================================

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
    lines.push_back("chunk  component  core molecules  halo molecules  predicted peak");
    for (const auto& c : plan.chunks) {
        std::ostringstream line;
        line << " " << c.id << "  " << c.component << "  " << format_count(c.core_molecules)
             << "  " << format_count(c.halo_molecules) << "  " << format_bytes(
                    static_cast<double>(c.predicted_peak_bytes));
        lines.push_back(line.str());
    }
    return lines;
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
        {"bin_um", plan.grid.bin_um},
        {"halo_um", plan.halo_um},
        {"halo_bins", plan.halo_bins},
        {"margin_bins", plan.margin_bins},
        {"shared_parameters", plan.params.shared_parameters},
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
    return block;
}

} // namespace

std::string chunks_json(const ChunkPlan& plan, const ChunkStoreMeta* store) {
    if (store) {
        return store_json(*store).dump(1);
    }
    return chunk_block_json(plan, nullptr).dump();
}

std::vector<std::uint8_t> chunks_png(const ComponentDetection& det, const ChunkPlan& plan) {
    return components_png(det, &plan.map);
}

} // namespace baysor
