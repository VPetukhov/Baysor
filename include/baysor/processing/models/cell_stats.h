#pragma once

// Per-cell statistics of the `run` output stage, factored out of main.cpp so
// that the molecule loops can be templated on the run's molecule-ID type (and
// tested with both). The cell's molecule IDs come from split_ids<IdxT>: an
// `int` loop variable truncated them above 2^31 molecules and indexed the
// per-molecule arrays out of bounds.

#include "baysor/processing/models/molecule_index.h"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace baysor {

struct MoleculeData;

/// Sums over the molecules of one cell (or of one group of molecules).
struct CellMoleculeSums {
    std::int64_t n_molecules = 0;
    double sum_x = 0;
    double sum_y = 0;
    double sum_z = 0;
    double sum_confidence = 0;
    double sum_assignment_confidence = 0;
    /// Prior label -> molecules of this cell carrying it. An unordered_map, as
    /// in the original inline code: the cell-stats writer emits it in the
    /// map's iteration order, which must not change.
    std::unordered_map<int, int> prior_counts;
};

/// Sums over `ids[0..n)`, which are molecule IDs of the run's ID type.
/// `assignment_confidence` may be empty (then its sum stays 0), and z is
/// summed only when the data has it.
template<class IdxT>
CellMoleculeSums cell_molecule_sums(const MoleculeData& data,
                                    const std::vector<double>* assignment_confidence,
                                    const IdxT* ids, std::int64_t n);

/// (largest, second largest) cluster count among the cell's molecules, i.e.
/// the cell's cluster mode. Both 0 when the cell is empty.
template<class IdxT>
std::pair<std::int64_t, std::int64_t> cell_cluster_modes(
    const std::vector<int>& cluster_per_molecule, const IdxT* ids, std::int64_t n);

extern template CellMoleculeSums cell_molecule_sums<NarrowMoleculeIndex>(
    const MoleculeData&, const std::vector<double>*, const NarrowMoleculeIndex*, std::int64_t);
extern template CellMoleculeSums cell_molecule_sums<WideMoleculeIndex>(
    const MoleculeData&, const std::vector<double>*, const WideMoleculeIndex*, std::int64_t);
extern template std::pair<std::int64_t, std::int64_t> cell_cluster_modes<NarrowMoleculeIndex>(
    const std::vector<int>&, const NarrowMoleculeIndex*, std::int64_t);
extern template std::pair<std::int64_t, std::int64_t> cell_cluster_modes<WideMoleculeIndex>(
    const std::vector<int>&, const WideMoleculeIndex*, std::int64_t);

} // namespace baysor
