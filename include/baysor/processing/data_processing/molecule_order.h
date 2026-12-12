#pragma once

// Spatial processing order of the molecules: the permutation itself and the
// output contract around it.
//
// Nothing in the pipeline has spatial locality in memory when the molecules
// keep the row order of the input: Atera stores each 2 mm tile sorted by gene,
// so a molecule and its Delaunay neighbours are often millions of rows apart,
// and every stage (confidence, graph, both E-steps, NCV colours, polygons)
// pays random access for it. Processing the molecules in Morton order of a
// grid of x/y cells makes the neighbours close in memory and roughly halves
// the CPU time on such inputs; the result changes like it does for any other
// row order of the input (the E-step's random streams are keyed by the
// molecule index), and outputs are restored to the input row order before they
// are written.
//
// The permutation is a pure function of the loaded molecules (bounding box,
// count, coordinates) and of nothing else: it does not depend on the thread
// count or on the molecule-ID width, so a resumed run recomputes exactly the
// same order.
//
// Memory: the order costs one index per molecule (4 B for the narrow molecule
// IDs, 8 B for the wide ones). It is built at load time, where one extra
// 16-byte key per molecule stays well below the run's peak (~232 B per
// molecule in the segmentation).

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"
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

/// Edge of the Morton grid in coordinate units, chosen from the density of the
/// loaded molecules: `sqrt(area * kMoleculesPerMortonCell / n)` in 2D, a line
/// density for a degenerate (zero-width or zero-height) bounding box. The
/// result is in the coordinate unit of the data, so no unit is assumed. 0 when
/// the order is the input order: fewer than 2 molecules, or all molecules at
/// one point.
double molecule_order_cell_size(const MoleculeData& data);

/// The same cell edge from a bounding box and a molecule count, without the
/// loaded rows: a chunked piece uses the union of its chunks' boxes and its
/// core count, so the key of a molecule is the monolith's key for a piece that
/// fits one chunk and does not depend on the chunking otherwise.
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

/// `v[j] = v[order[j]]`: input order -> processing order. No-op for an empty
/// `v` (an optional per-molecule column) and for an empty order (identity).
/// The columns are large, so the gather runs on the pool.
template<class T, class IdxT>
void permute_to_order(std::vector<T>& v, const std::vector<IdxT>& order) {
    if (v.empty() || order.empty()) return;
    if (v.size() != order.size()) {
        throw std::invalid_argument("molecule order: the array and the permutation differ in size");
    }
    std::vector<T> tmp(v.size());
    const std::int64_t n = static_cast<std::int64_t>(v.size());
    auto gather = [&](std::int64_t j) {
        tmp[static_cast<std::size_t>(j)] =
            v[static_cast<std::size_t>(order[static_cast<std::size_t>(j)])];
    };
    if (n < kParallelGatherMin) {
        for (std::int64_t j = 0; j < n; ++j) gather(j);
    } else {
        parallel_for_static(0, n, gather);
    }
    v.swap(tmp);
}

/// `v[order[j]] = v[j]`: processing order -> input (row) order. The inverse of
/// permute_to_order; used for every per-molecule output.
template<class T, class IdxT>
void permute_to_input_order(std::vector<T>& v, const std::vector<IdxT>& order) {
    if (v.empty() || order.empty()) return;
    if (v.size() != order.size()) {
        throw std::invalid_argument("molecule order: the array and the permutation differ in size");
    }
    std::vector<T> tmp(v.size());
    const std::int64_t n = static_cast<std::int64_t>(v.size());
    auto scatter = [&](std::int64_t j) {
        tmp[static_cast<std::size_t>(order[static_cast<std::size_t>(j)])] =
            v[static_cast<std::size_t>(j)];
    };
    if (n < kParallelGatherMin) {
        for (std::int64_t j = 0; j < n; ++j) scatter(j);
    } else {
        parallel_for_static(0, n, scatter);
    }
    v.swap(tmp);
}

/// Permute every per-molecule array of `data` (coordinates, gene, confidence,
/// cluster, prior labels, source transcript IDs) into the processing order
/// `order`.
template<class IdxT>
void permute_molecules(MoleculeData& data, const std::vector<IdxT>& order) {
    permute_to_order(data.x, order);
    permute_to_order(data.y, order);
    permute_to_order(data.z, order);
    permute_to_order(data.gene, order);
    permute_to_order(data.confidence, order);
    permute_to_order(data.cluster, order);
    permute_to_order(data.prior_segmentation, order);
    permute_to_order(data.source_transcript_id, order);
}

/// The inverse of permute_molecules: restore the input row order.
template<class IdxT>
void restore_molecule_order(MoleculeData& data, const std::vector<IdxT>& order) {
    permute_to_input_order(data.x, order);
    permute_to_input_order(data.y, order);
    permute_to_input_order(data.z, order);
    permute_to_input_order(data.gene, order);
    permute_to_input_order(data.confidence, order);
    permute_to_input_order(data.cluster, order);
    permute_to_input_order(data.prior_segmentation, order);
    permute_to_input_order(data.source_transcript_id, order);
}

} // namespace baysor
