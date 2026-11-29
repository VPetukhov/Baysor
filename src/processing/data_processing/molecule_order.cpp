#include "baysor/processing/data_processing/molecule_order.h"

#include <algorithm>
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

double molecule_order_cell_size(const MoleculeData& data) {
    const std::int64_t n = data.n_molecules();
    if (n < 2) return 0.0;

    // One pass for both axes (the loader drops non-finite coordinates).
    double min_x = data.x[0], max_x = data.x[0];
    double min_y = data.y[0], max_y = data.y[0];
    for (std::size_t i = 1; i < static_cast<std::size_t>(n); ++i) {
        min_x = std::min(min_x, data.x[i]);
        max_x = std::max(max_x, data.x[i]);
        min_y = std::min(min_y, data.y[i]);
        max_y = std::max(max_y, data.y[i]);
    }
    return molecule_order_cell_size(max_x - min_x, max_y - min_y, n);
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
std::vector<IdxT> spatial_molecule_order(const MoleculeData& data) {
    const std::int64_t n = data.n_molecules();
    std::vector<IdxT> order;
    if (n <= 0) return order;
    const double cell = molecule_order_cell_size(data);
    if (cell <= 0.0) return order;  // identity: fewer than 2 molecules or one point

    double min_x = data.x[0], min_y = data.y[0];
    for (std::size_t i = 1; i < static_cast<std::size_t>(n); ++i) {
        min_x = std::min(min_x, data.x[i]);
        min_y = std::min(min_y, data.y[i]);
    }

    // (key, input row) pairs: std::pair sorts by key, then by the unique row
    // index, so molecules of one cell keep the input row order and the result
    // does not depend on the sort's stability (a total order).
    std::vector<std::pair<std::uint64_t, IdxT>> keyed(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        const auto ix = cell_index(data.x[static_cast<std::size_t>(i)], min_x, cell);
        const auto iy = cell_index(data.y[static_cast<std::size_t>(i)], min_y, cell);
        keyed[static_cast<std::size_t>(i)] = {morton_key(ix, iy), static_cast<IdxT>(i)};
    }
    std::sort(keyed.begin(), keyed.end());

    order.resize(static_cast<std::size_t>(n));
    for (std::int64_t j = 0; j < n; ++j) {
        order[static_cast<std::size_t>(j)] = keyed[static_cast<std::size_t>(j)].second;
    }
    return order;
}

template std::vector<std::int32_t> spatial_molecule_order<std::int32_t>(const MoleculeData&);
template std::vector<std::int64_t> spatial_molecule_order<std::int64_t>(const MoleculeData&);

} // namespace baysor
