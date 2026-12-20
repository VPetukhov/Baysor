#include "baysor/processing/data_processing/molecule_order.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>

namespace baysor {

namespace {

/// Largest cell index along one axis, the limit of the 32 bits per axis of the
/// Morton key (the interleaved key is 64-bit).
constexpr std::uint32_t kMaxCellCoordinate = 0xFFFFFFFFu;

/// Cell index of `v` in a grid that starts at `origin` and has cells of
/// `cell_size`, clamped to [0, kMaxCellCoordinate]. `v >= origin` for every
/// loaded molecule; the clamps only guard against floating-point rounding and
/// a degenerate cell size.
std::uint32_t cell_index(double v, double origin, double cell_size) {
    const double rel = (v - origin) / cell_size;
    if (!(rel > 0.0)) return 0;  // also NaN
    if (rel >= static_cast<double>(kMaxCellCoordinate)) return kMaxCellCoordinate;
    return static_cast<std::uint32_t>(rel);  // truncation is floor for rel >= 0
}

/// Spread the 32 bits of `v` over the even bit positions of a 64-bit word
/// (`part1by1` from the bit-twiddling collection). Its inverse is the second
/// coordinate of the Z curve, shifted one bit.
std::uint64_t spread_bits(std::uint32_t v) {
    std::uint64_t x = v;
    x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
    x = (x | (x << 8)) & 0x00FF00FF00FF00FFULL;
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0FULL;
    x = (x | (x << 2)) & 0x3333333333333333ULL;
    x = (x | (x << 1)) & 0x5555555555555555ULL;
    return x;
}

/// Morton (Z-order) key of a cell: x in the even bits, y in the odd bits.
std::uint64_t morton_key(std::uint32_t ix, std::uint32_t iy) {
    return spread_bits(ix) | (spread_bits(iy) << 1);
}

} // namespace

MoleculeOrderGrid molecule_order_grid(const MoleculeData& data) {
    MoleculeOrderGrid grid;
    const std::int64_t n = data.n_molecules();
    if (n < 2) return grid;

    // One pass for both axes (the loader drops non-finite coordinates).
    double max_x = data.x[0], max_y = data.y[0];
    grid.min_x = data.x[0];
    grid.min_y = data.y[0];
    for (std::size_t i = 1; i < static_cast<std::size_t>(n); ++i) {
        grid.min_x = std::min(grid.min_x, data.x[i]);
        max_x = std::max(max_x, data.x[i]);
        grid.min_y = std::min(grid.min_y, data.y[i]);
        max_y = std::max(max_y, data.y[i]);
    }
    grid.cell = molecule_order_cell_size(max_x - grid.min_x, max_y - grid.min_y, n);
    return grid;
}

MoleculeOrderGrid molecule_order_grid(const BBox& bounds, std::int64_t n) {
    MoleculeOrderGrid grid;
    if (n < 2) return grid;
    grid.min_x = bounds.x_min;
    grid.min_y = bounds.y_min;
    grid.cell = molecule_order_cell_size(bounds.width(), bounds.height(), n);
    return grid;
}

double molecule_order_cell_size(double dx, double dy, std::int64_t n) {
    if (n < 2) return 0.0;

    // About kMoleculesPerMortonCell molecules per cell. The formula is in the
    // coordinate unit of the data, so it works for micrometres, pixels or any
    // other unit: the number of cells, not their physical size, decides the
    // order. A degenerate axis (a line of molecules, or one point) uses the
    // line density of the other axis.
    double cell = 0.0;
    if (dx > 0.0 && dy > 0.0) {
        cell = std::sqrt(dx * dy * kMoleculesPerMortonCell / static_cast<double>(n));
    } else if (dx > 0.0) {
        cell = dx * kMoleculesPerMortonCell / static_cast<double>(n);
    } else if (dy > 0.0) {
        cell = dy * kMoleculesPerMortonCell / static_cast<double>(n);
    } else {
        return 0.0;  // all molecules at one point: the input order is the order
    }

    // Keep the cell coordinates inside the 32 bits per axis of the key. Only a
    // pathological density (a single micrometre over 2^32 cells) reaches this.
    const double min_cell = (dx > dy ? dx : dy) / static_cast<double>(kMaxCellCoordinate);
    if (!(cell > min_cell)) cell = min_cell;
    if (!std::isfinite(cell) || !(cell > 0.0)) return 0.0;
    return cell;
}

std::uint64_t molecule_order_key(double x, double y, double min_x, double min_y,
                                 double cell_size) {
    if (!(cell_size > 0.0)) return 0;
    return morton_key(cell_index(x, min_x, cell_size), cell_index(y, min_y, cell_size));
}

template<class IdxT>
std::vector<IdxT> spatial_molecule_order(const MoleculeData& data, MoleculeOrderGrid* grid_out) {
    const std::int64_t n = data.n_molecules();
    const MoleculeOrderGrid grid = molecule_order_grid(data);
    if (grid_out != nullptr) *grid_out = grid;
    std::vector<IdxT> order;
    if (n <= 0 || grid.cell <= 0.0) return order;  // identity

    std::vector<std::uint64_t> keys(static_cast<std::size_t>(n));
    parallel_for_static(0, n, [&](std::int64_t i) {
        keys[static_cast<std::size_t>(i)] = molecule_order_key(
            data.x[static_cast<std::size_t>(i)], data.y[static_cast<std::size_t>(i)],
            grid.min_x, grid.min_y, grid.cell);
    });

    // The order is the total order of (key, input row), and every key with the
    // same top bits belongs to the same contiguous block of it: count the
    // blocks, scatter the rows into them, then sort the blocks on the pool.
    // The result is the serial sort's, and no (key, row) copy is needed.
    constexpr int kBlockBits = 2 * 4;  // 4 bits per axis: 256 coarse cells
    constexpr std::int64_t n_blocks = std::int64_t{1} << kBlockBits;
    order.resize(static_cast<std::size_t>(n));
    const std::uint64_t max_key = *std::max_element(keys.begin(), keys.end());
    const int bits = 64 - std::countl_zero(max_key | 1);
    const int shift = std::max(0, bits - kBlockBits);
    std::vector<std::int64_t> block_start(static_cast<std::size_t>(n_blocks) + 1, 0);
    for (std::int64_t i = 0; i < n; ++i) {
        ++block_start[static_cast<std::size_t>(keys[static_cast<std::size_t>(i)] >> shift) + 1];
    }
    for (std::int64_t b = 0; b < n_blocks; ++b) block_start[b + 1] += block_start[b];
    {
        std::vector<std::int64_t> next(block_start.begin(), block_start.end() - 1);
        for (std::int64_t i = 0; i < n; ++i) {
            const auto b = static_cast<std::size_t>(keys[static_cast<std::size_t>(i)] >> shift);
            order[static_cast<std::size_t>(next[b]++)] = static_cast<IdxT>(i);
        }
    }
    parallel_for_static(0, n_blocks, [&](std::int64_t b) {
        const auto begin = order.begin() + block_start[static_cast<std::size_t>(b)];
        const auto end = order.begin() + block_start[static_cast<std::size_t>(b + 1)];
        std::sort(begin, end, [&keys](IdxT a, IdxT c) {
            const auto ka = keys[static_cast<std::size_t>(a)];
            const auto kc = keys[static_cast<std::size_t>(c)];
            return ka != kc ? ka < kc : a < c;
        });
    });
    return order;
}

template std::vector<std::int32_t> spatial_molecule_order<std::int32_t>(
    const MoleculeData&, MoleculeOrderGrid*);
template std::vector<std::int64_t> spatial_molecule_order<std::int64_t>(
    const MoleculeData&, MoleculeOrderGrid*);

} // namespace baysor
