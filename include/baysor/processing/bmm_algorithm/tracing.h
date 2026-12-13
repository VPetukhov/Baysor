#pragma once

#include "baysor/processing/models/assignment_vote_table.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

/// Assignment-history depth used for the final majority vote: fixed at 50
/// iterations (or `n_iters` when the run is shorter), so `--iters` above 50
/// does not change the vote or the meaning of `assignment_confidence` /
/// `lifespan`. At least 1.
int vote_window_depth(int n_iters);

/// The BMM loop splits cells into their connected components every
/// kSplitPeriod-th iteration (and at the last one), so per-iteration
/// statistics oscillate with this period.
inline constexpr int kSplitPeriod = 3;

/// Per BMM entry (the state before the first iteration, then one per
/// iteration): the number of components with at least `thresholds[k]`
/// molecules. The thresholds are fixed for a run (ascending, distinct);
/// `counts[entry * thresholds.size() + k]`.
struct ComponentTrace {
    std::vector<int> thresholds;
    std::vector<int> counts;

    std::size_t size() const { return thresholds.empty() ? 0 : counts.size() / thresholds.size(); }
    bool empty() const { return counts.empty(); }
    int count(std::size_t entry, std::size_t k) const { return counts[entry * thresholds.size() + k]; }
    bool operator==(const ComponentTrace&) const = default;
};

/// Append the entry of the grouping with component starts `group_offsets`
/// (n_components + 1 entries). The thresholds are set at the first entry:
/// {round(0.5 m), m, 2 m, 5 m} for m = `min_molecules_per_cell`, each at least
/// 1, duplicates removed.
void trace_n_components(ComponentTrace& trace, const std::vector<std::int64_t>& group_offsets,
                        int min_molecules_per_cell);

/// Plateau stopping rule of `--iters auto` (rule B of the iteration study).
/// The stochastic E-step never reaches a fixed point: after a fast phase the
/// per-iteration change fraction settles at a dataset-specific floor and the
/// cell count drifts slowly. The rule fires at the first iteration where both
/// have levelled off; the defaults are the validated values.
struct PlateauRule {
    int change_window = 48;     ///< iterations per change-fraction window (multiple of kSplitPeriod)
    double change_tol = 0.01;   ///< max relative decrease of the windowed mean change fraction
    int cell_window = 99;       ///< iterations of the cell-count comparison (multiple of kSplitPeriod)
    double cell_tol = 0.02;     ///< max relative change of the cell count over cell_window
    int min_iter = 150;         ///< first iteration at which the rule may fire
};

/// Whether `rule` holds at iteration `iter` (1-based): `iter` is a multiple of
/// kSplitPeriod and at least `rule.min_iter`; the mean change fraction
/// over the last `change_window` iterations is at most `change_tol`
/// (relative) below the mean over the `change_window` iterations before; and
/// the cell count above `min_molecules_display` changed by at most `cell_tol`
/// (relative to the current count) over the last `cell_window` iterations.
/// `change_fracs[k]` is the change fraction of iteration k + 1; `trace` is
/// BmmData::n_components_trace, whose newest entry is iteration `iter`.
bool plateau_reached(const std::vector<double>& change_fracs, const ComponentTrace& trace,
                     int iter, int min_molecules_display, const PlateauRule& rule = {});

/// End-of-run stability of the BMM loop, estimated from the recorded
/// assignment history and the cell-count trace. Diagnostics only: it does not
/// affect the segmentation. All fields are NAN when the corresponding input is
/// missing.
struct BmmStabilityStats {
    int history_window = 0;    ///< recorded iterations behind the final vote
    int change_iters = 0;      ///< iterations in the change average (multiple of kSplitPeriod)
    double change_frac = NAN;  ///< mean fraction of molecules changing per iteration
    int drift_iters = 0;       ///< iterations of the cell-count drift
    int n_cells_end = 0;       ///< cells above the display threshold at the end
    double cell_drift = NAN;   ///< relative cell-count change over drift_iters
    /// `--iters auto`: iteration at which the plateau rule fired (0: it did not
    /// fire before the cap); -1 with a fixed --iters.
    int plateau_iter = -1;
    int n_iters_run = 0;       ///< `--iters auto`: iterations run (stop or cap)
    int iters_cap = 0;         ///< `--iters auto`: the cap

    bool has_change() const { return std::isfinite(change_frac); }
    bool has_drift() const { return std::isfinite(cell_drift); }
};

/// Calls `field(member)` for every member of `s` in a fixed order: the one
/// serialization of the stats, used by the checkpoint and the chunk report
/// files (`S` is BmmStabilityStats, const or not).
template<class S, class F>
void for_each_stability_field(S& s, F&& field) {
    field(s.history_window);
    field(s.change_iters);
    field(s.change_frac);
    field(s.drift_iters);
    field(s.n_cells_end);
    field(s.cell_drift);
    field(s.plateau_iter);
    field(s.n_iters_run);
    field(s.iters_cap);
}

/// Mean per-iteration fraction of molecules whose recorded assignment changed,
/// over the last multiple-of-3 steps of `history`. The window is trimmed to a
/// multiple of 3 because the connected-component split runs every 3rd
/// iteration, which biases shorter (or phase-misaligned) windows. NAN without
/// history.
double mean_change_frac_period3(const AssignmentVoteTable& history);

/// Relative change of the cell count above `min_molecules_display` over the
/// last `lookback` entries of `trace` (`|last - first| / max(1, last)`). The
/// trace threshold closest to `min_molecules_display` is used. Sets
/// `*n_cells_end` to the final count; NAN when the trace is too short.
double cell_count_drift(const ComponentTrace& trace, int min_molecules_display, int lookback,
                        int* n_cells_end);

/// Combine the change fraction and the cell-count drift of a finished loop.
BmmStabilityStats estimate_stability(
    const AssignmentVoteTable& history,
    const ComponentTrace& trace,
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

/// `--iters auto` outcome: "plateau reached at iteration 276; stopped after
/// the 50-iteration vote window at 326 of at most 500 iterations" or "no
/// plateau before iteration 450; ran all 500 iterations (the cap)". Empty
/// with a fixed --iters.
std::string format_auto_stop(const BmmStabilityStats& s);

} // namespace baysor
