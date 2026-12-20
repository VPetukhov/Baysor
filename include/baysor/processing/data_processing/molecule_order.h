#pragma once

// Spatial processing order of the molecules: the permutation itself and the
// output contract around it.
//
// Nothing in the pipeline has spatial locality in memory when the molecules
// keep the row order of the input: Atera stores each 2 mm tile sorted by gene,
// so a molecule and its Delaunay neighbours are often millions of rows apart,
// and every stage (confidence, graph, both E-steps, NCV colours) pays random
// access for it. (The polygon stage runs after the order is restored, so it
// keeps the input order.) Processing the molecules in Morton order of a grid
// of x/y cells makes the neighbours close in memory and roughly halves the CPU
// time on such inputs; the result changes like it does for any other row order
// of the input (the E-step's random streams are keyed by the molecule index),
// and outputs are restored to the input row order before they are written.
//
// The permutation is a pure function of the loaded molecules (bounding box,
// count, coordinates) and of nothing else: it does not depend on the thread
// count or on the molecule-ID width, so a resumed run recomputes exactly the
// same order.
//
// Memory: the order costs one index per molecule (4 B for the narrow molecule
// IDs, 8 B for the wide ones) and one 8-byte Morton key; a chunk's segmentation
// builds it after the load.

#include "baysor/utils/bbox.h"
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "baysor/data_loading/data.h"
#include "baysor/utils/thread_pool.h"

namespace baysor {

/// Target number of molecules per Morton cell when the cell size is chosen
/// from the data's density (a 2 µm cell on the kidney crops, ~68 molecules).
/// Only the order inside a cell is affected: molecules that fall into one cell
/// keep the input row order, and the cells are always ordered along the Z
/// curve.
inline constexpr double kMoleculesPerMortonCell = 64.0;

/// Per-molecule columns shorter than this are permuted on the calling thread.
inline constexpr std::int64_t kParallelGatherMin = 1 << 16;

/// The Morton grid of a loaded data set: its cell edge (`cell`) and the origin
/// of the bounding box the cell coordinates start from. `cell` is 0 when the
/// order is the input order.
struct MoleculeOrderGrid {
    double cell = 0.0;
    double min_x = 0.0;
    double min_y = 0.0;
};

/// The grid of `data`: one pass over the coordinates for the bounding box.
MoleculeOrderGrid molecule_order_grid(const MoleculeData& data);
/// The grid of a bounding box holding `n` molecules (the same cell-size rule).
MoleculeOrderGrid molecule_order_grid(const BBox& bounds, std::int64_t n);

/// Edge of the Morton grid in coordinate units, chosen from the density of the
/// loaded molecules (`molecule_order_grid`): `sqrt(area * kMoleculesPerMortonCell
/// / n)` in 2D, a line density for a degenerate (zero-width or zero-height)
/// bounding box. The result is in the coordinate unit of the data, so no unit
/// is assumed. 0 when the order is the input order: fewer than 2 molecules, or
/// all molecules at one point.
///
/// The same edge from a bounding box and a molecule count, without the loaded
/// rows: a chunked section uses the union of its chunks' boxes and its core
/// count, so the key of a molecule is the one-chunk section's key for a
/// section that fits one chunk and does not depend on the chunking otherwise.
double molecule_order_cell_size(double dx, double dy, std::int64_t n);

/// The Morton key of a molecule in a grid with origin (min_x, min_y) and cells
/// of `cell_size` (0 means the input order: the key is 0). The spatial order
/// sorts by (key, input row), exactly as spatial_molecule_order().
std::uint64_t molecule_order_key(double x, double y, double min_x, double min_y,
                                 double cell_size);

/// The spatial processing order: `order[j]` is the input row of the molecule
/// processed at position `j`. Morton (Z-curve) order of 32-bit cell
/// coordinates of x and y, input row order within a cell; z is ignored, so 3D
/// data is ordered by its x/y footprint. Empty when the order is the input
/// order (see molecule_order_cell_size). `grid`, when given, receives the grid
/// the order was built from.
template<class IdxT>
std::vector<IdxT> spatial_molecule_order(const MoleculeData& data,
                                         MoleculeOrderGrid* grid = nullptr);

extern template std::vector<std::int32_t> spatial_molecule_order<std::int32_t>(
    const MoleculeData& data, MoleculeOrderGrid* grid);
extern template std::vector<std::int64_t> spatial_molecule_order<std::int64_t>(
    const MoleculeData& data, MoleculeOrderGrid* grid);

/// Gather `v` through `order`, or scatter it back: `v[j] = v[order[j]]` when
/// `inverse` is false, `v[order[j]] = v[j]` when it is true. No-op for an empty
/// `v` (an optional per-molecule column) and for an empty order (identity).
/// The columns are large, so the gather runs on the pool.
template<class T, class IdxT>
void permute(std::vector<T>& v, const std::vector<IdxT>& order, bool inverse) {
    if (v.empty() || order.empty()) return;
    if (v.size() != order.size()) {
        throw std::invalid_argument("molecule order: the array and the permutation differ in size");
    }
    std::vector<T> tmp(v.size());
    const std::int64_t n = static_cast<std::int64_t>(v.size());
    auto move = [&](std::int64_t j) {
        const auto t = static_cast<std::size_t>(order[static_cast<std::size_t>(j)]);
        if (inverse) tmp[t] = v[static_cast<std::size_t>(j)];
        else tmp[static_cast<std::size_t>(j)] = v[t];
    };
    if (n < kParallelGatherMin) {
        for (std::int64_t j = 0; j < n; ++j) move(j);
    } else {
        parallel_for_static(0, n, move);
    }
    v.swap(tmp);
}

/// `v[j] = v[order[j]]`: input order -> processing order.
template<class T, class IdxT>
void permute_to_order(std::vector<T>& v, const std::vector<IdxT>& order) {
    permute(v, order, false);
}

/// `v[order[j]] = v[j]`: processing order -> input (row) order. The inverse of
/// permute_to_order; used for every per-molecule output.
template<class T, class IdxT>
void permute_to_input_order(std::vector<T>& v, const std::vector<IdxT>& order) {
    permute(v, order, true);
}

/// The per-molecule columns of MoleculeData, in one place: the permutation and
/// its inverse visit the same list.
#define BAYSOR_FOR_EACH_MOLECULE_COLUMN(F) \
    F(x) F(y) F(z) F(gene) F(confidence) F(cluster) F(prior_segmentation) \
    F(source_transcript_id) F(input_row)

/// Permute every per-molecule array of `data` (coordinates, gene, confidence,
/// cluster, prior labels, source transcript IDs) into the processing order
/// `order`.
template<class IdxT>
void permute_molecules(MoleculeData& data, const std::vector<IdxT>& order) {
#define BAYSOR_PERMUTE_TO_ORDER(field) permute_to_order(data.field, order);
    BAYSOR_FOR_EACH_MOLECULE_COLUMN(BAYSOR_PERMUTE_TO_ORDER)
#undef BAYSOR_PERMUTE_TO_ORDER
}

/// The inverse of permute_molecules: restore the input row order.
template<class IdxT>
void restore_molecule_order(MoleculeData& data, const std::vector<IdxT>& order) {
#define BAYSOR_PERMUTE_TO_INPUT_ORDER(field) permute_to_input_order(data.field, order);
    BAYSOR_FOR_EACH_MOLECULE_COLUMN(BAYSOR_PERMUTE_TO_INPUT_ORDER)
#undef BAYSOR_PERMUTE_TO_INPUT_ORDER
}
#undef BAYSOR_FOR_EACH_MOLECULE_COLUMN

} // namespace baysor
