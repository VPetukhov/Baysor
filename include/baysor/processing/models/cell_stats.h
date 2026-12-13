#pragma once

// Per-cell statistics of the `run` output stage, templated on the run's
// molecule-ID type (the cell's molecule IDs come from split_ids<IdxT>).

#include "baysor/processing/models/molecule_index.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

struct MoleculeData;

/// The per-cell numbers of the `segmentation_cell_stats.csv` row. The optional
/// columns are NaN when the run has no such data, as the matrix is pre-filled
/// with NaN. The chunk runner stores this row in its `.seg` file, so a chunk's
/// cell table is the cell-stats arithmetic on the chunk.
struct CellStatsRow {
    double x = std::numeric_limits<double>::quiet_NaN();
    double y = std::numeric_limits<double>::quiet_NaN();
    double z = std::numeric_limits<double>::quiet_NaN();
    std::int64_t n_transcripts = 0;
    double density = std::numeric_limits<double>::quiet_NaN();
    double elongation = std::numeric_limits<double>::quiet_NaN();
    double area = std::numeric_limits<double>::quiet_NaN();
    double avg_confidence = std::numeric_limits<double>::quiet_NaN();
    double avg_assignment_confidence = std::numeric_limits<double>::quiet_NaN();
    double max_cluster_frac = std::numeric_limits<double>::quiet_NaN();
    double lifespan = std::numeric_limits<double>::quiet_NaN();
    /// The cell's cluster (seg.cluster_per_cell), when the run has one.
    int cluster = 0;
    /// Prior label -> molecules of the cell, in the sums' map order (labels > 0).
    std::vector<std::pair<int, int>> prior_counts;
    /// The second most frequent molecule cluster's count; -1 when molecule
    /// clustering did not run (the QC flag's convention).
    int second_cluster_count = -1;
};

/// The columns of the run's `segmentation_cell_stats.csv`, in the table's
/// order (see `CellStatsRow`): the optional ones follow the data the run has.
struct CellStatsColumns {
    bool is_3d = false;
    bool cluster = false;                ///< the cell-level cluster label
    bool assignment_confidence = false;  ///< `avg_assignment_confidence`
    bool molecule_clusters = false;      ///< `max_cluster_frac`
    bool lifespan = false;

    /// The names in the table's order: x, y [,z] [,cluster], n_transcripts,
    /// density, elongation, area, avg_confidence [,avg_assignment_confidence]
    /// [,max_cluster_frac] [,lifespan].
    std::vector<std::string> names() const;
};

/// The values of `row` in `CellStatsColumns::names()` order: NaN where the run
/// has no data or the cell has no value (the matrix's NaN pre-fill).
std::vector<double> cell_stats_values(const CellStatsRow& row, const CellStatsColumns& columns);

/// Compute one CellStatsRow per cell from the run's output-stage inputs, on
/// the thread pool. `ids_by_cell` are the cell's molecule IDs (split_ids of the
/// final assignment); `assignment_confidence` may be null and
/// `cluster_per_molecule`, `cluster_per_cell` and `cell_lifespan` empty, which
/// drops the same optional columns as the CSV writer does.
template<class IdxT>
std::vector<CellStatsRow> compute_cell_stats_rows(
    const MoleculeData& data,
    const std::vector<std::vector<IdxT>>& ids_by_cell,
    const std::vector<double>* assignment_confidence,
    const std::vector<int>& cluster_per_molecule,
    const std::vector<int>& cluster_per_cell,
    const std::vector<int>& cell_lifespan);

extern template std::vector<CellStatsRow> compute_cell_stats_rows<NarrowMoleculeIndex>(
    const MoleculeData&, const std::vector<std::vector<NarrowMoleculeIndex>>&,
    const std::vector<double>*, const std::vector<int>&, const std::vector<int>&,
    const std::vector<int>&);
extern template std::vector<CellStatsRow> compute_cell_stats_rows<WideMoleculeIndex>(
    const MoleculeData&, const std::vector<std::vector<WideMoleculeIndex>>&,
    const std::vector<double>*, const std::vector<int>&, const std::vector<int>&,
    const std::vector<int>&);

} // namespace baysor
