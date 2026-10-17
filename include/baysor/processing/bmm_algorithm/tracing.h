#pragma once

#include "baysor/processing/models/bmm_data.h"

#include <cmath>
#include <string>

namespace baysor {

/// Assignment-history depth used for the final majority vote: fixed at 50
/// iterations (or `n_iters` when the run is shorter). Independent of `--iters`
/// above 50, so lowering `--iters` no longer changes the vote's quality or the
/// meaning of `assignment_confidence` / `lifespan`. At least 1.
int vote_window_depth(int n_iters);

/// Record number of components above various molecule-count thresholds;
/// `ids_by_comp` is the grouping of the current assignment.
template<int N>
void trace_n_components(BmmData<N>& data, int min_molecules_per_cell,
                        const IdsByComponent& ids_by_comp);

/// Record current assignment (global GUIDs) into history ring buffer
template<int N>
void trace_assignment_history(BmmData<N>& data, int assignment_history_depth);

/// Estimate how long each component has existed in the assignment history
std::unordered_map<int, int> estimate_component_lifespan(
    const AssignmentHistory& assignment_history
);

/// End-of-run stability of the BMM loop, estimated from the recorded
/// assignment history and the cell-count trace. Diagnostics only: it does not
/// affect the segmentation. All fields are NAN when the corresponding input is
/// missing.
struct BmmStabilityStats {
    int history_window = 0;    ///< recorded iterations behind the final vote
    int change_iters = 0;      ///< iterations in the change average (multiple of 3)
    double change_frac = NAN;  ///< mean fraction of molecules changing per iteration
    int drift_iters = 0;       ///< iterations of the cell-count drift
    int n_cells_end = 0;       ///< cells above the display threshold at the end
    double cell_drift = NAN;   ///< relative cell-count change over drift_iters

    bool has_change() const { return std::isfinite(change_frac); }
    bool has_drift() const { return std::isfinite(cell_drift); }
};

/// Mean per-iteration fraction of molecules whose recorded assignment changed,
/// over the last multiple-of-3 steps of `history`. The window is trimmed to a
/// multiple of 3 because the connected-component split runs every 3rd
/// iteration, which biases shorter (or phase-misaligned) windows. NAN without
/// history.
double mean_change_frac_period3(const AssignmentHistory& history);

/// Relative change of the cell count above `min_molecules_display` over the
/// last `lookback` entries of `trace` (`|last - first| / max(1, last)`). The
/// threshold closest to `min_molecules_display` in the newest entry is used.
/// Sets `*n_cells_end` to the final count; NAN when the trace is too short.
double cell_count_drift(const std::vector<std::unordered_map<int, int>>& trace,
                        int min_molecules_display, int lookback, int* n_cells_end);

/// Combine the change fraction and the cell-count drift of a finished loop.
BmmStabilityStats estimate_stability(
    const AssignmentHistory& history,
    const std::vector<std::unordered_map<int, int>>& trace,
    int min_molecules_display,
    int drift_lookback = 100
);

/// "per-iteration reassignment (sampling noise, averaged over 3-iteration
/// periods): 18.3%". The per-iteration reassignment is the sampling noise of
/// the stochastic E-step, not a convergence measure. Empty without a change
/// statistic.
std::string format_reassignment(const BmmStabilityStats& s);

/// "cell count stable: changed by 1.8% over the last 100 iterations (434
/// cells)" when the drift is at most 2% per `drift_iters`, otherwise
/// "cell count still drifting: changed by 8.4% ..." followed by the shared
/// note that more iterations change the result but do not improve it. Empty
/// without a drift statistic. Shared by the log line, the report panel and
/// the documentation.
std::string format_cell_drift(const BmmStabilityStats& s);

} // namespace baysor
