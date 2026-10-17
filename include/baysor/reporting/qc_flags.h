#pragma once

#include "baysor/utils/options.h"

#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

/// Per-cell inputs for the QC flag rules. All statistics already exist in the
/// cell-stats pipeline; this struct only repackages them so the rules can be
/// unit-tested on synthetic cells.
struct QcCellStats {
    int n_transcripts = 0;

    /// Mean assignment stability; NaN when the run stores no history.
    double avg_assignment_confidence = std::numeric_limits<double>::quiet_NaN();
    /// Fraction of molecules in the most frequent molecule cluster; NaN when
    /// molecule clustering did not run.
    double max_cluster_frac = std::numeric_limits<double>::quiet_NaN();
    /// 2D convex-hull area; NaN for cells with <= 2 molecules.
    double area = std::numeric_limits<double>::quiet_NaN();
    /// 2D covariance eigenvalue ratio; NaN for degenerate cells.
    double elongation = std::numeric_limits<double>::quiet_NaN();

    /// (prior label, molecule count) pairs for labels > 0, in any order.
    std::vector<std::pair<int, int>> prior_counts;
};

/// Per-run flag counts for the log summary.
struct QcFlagSummary {
    int n_cells = 0;
    int n_flagged_cells = 0;
    std::map<std::string, int> per_flag;  ///< flag -> number of flagged cells
};

/// Compute the `qc_flags` string for each cell (empty when the cell is clean).
///
/// \param cells            one entry per final cell, in output order
/// \param opts              `[qc]` thresholds
/// \param min_molecules_per_cell  the run's `-m` value, used by `near_min`
/// \param prior_totals     global molecule count per prior label (labels > 0);
///                         when empty, totals are summed from `cells` instead
/// \param summary          optional; receives per-flag counts
std::vector<std::string> compute_qc_flags(
    const std::vector<QcCellStats>& cells,
    const QcOptions& opts,
    int min_molecules_per_cell,
    const std::map<int, long long>& prior_totals,
    QcFlagSummary* summary = nullptr);

} // namespace baysor
