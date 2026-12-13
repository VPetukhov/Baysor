#pragma once

#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/models/bmm_data.h"
#include <cstdint>
#include <functional>
#include <optional>

namespace baysor {

struct EstepStats {
    std::int64_t n_changed = 0;
};

/// History-derived diagnostics of a finished bmm() run. Computing them from
/// the assignment history is the only reason the caller needs the history
/// after the loop, so bmm() derives them and then releases the history.
struct BmmHistorySummary {
    /// The stability line (change fraction over the vote window, cell drift).
    BmmStabilityStats stability;
    /// Lifespan in iterations per component (see
    /// AssignmentVoteTable::lifespans); empty when it is unknown.
    std::vector<int> cell_lifespan;
    /// False when the run had no assignment history (no refinement/vote).
    bool from_history = false;
};

/// Parameters and hooks of one bmm() run: the loop knobs, then the checkpoint
/// and interruption hooks, whose loop state bmm() reports back.
struct BmmOptions {
    int n_iters = 500;
    int assignment_history_depth = 0;
    bool verbose = true;
    /// Used by the verbose progress display (Julia: min_molecules_per_cell).
    /// 0: the per-iteration drop threshold, 2.
    int min_molecules_display = 0;

    /// Above 1: the loop state after iteration start_iter - 1 was restored
    /// (read_bmm_state); the loop skips the initial M-step and continues
    /// with iteration start_iter.
    int start_iter = 1;
    /// Called after every iteration, after its M-step, tracing and the
    /// plateau check. `can_checkpoint`: no assignment history is recorded yet,
    /// so the loop state can be saved with write_bmm_state. May throw to stop
    /// the loop.
    std::function<void(int iter, bool can_checkpoint)> after_iteration;
    /// `--iters auto`: when the plateau rule fires at iteration t (t <= n_iters
    /// - assignment_history_depth), the loop runs the vote window after it and
    /// stops at t + assignment_history_depth, exactly like `--iters` with that
    /// number. Without a plateau it runs all n_iters (the cap).
    std::optional<PlateauRule> plateau;
    /// Set by bmm() with `plateau`: the iteration at which the rule fired (0 =
    /// not yet / never) and the last iteration of the loop.
    int plateau_iter = 0;
    int end_iter = 0;
};

/// Run the main BMM segmentation algorithm (EM loop).
/// This is the core of Baysor: iterates E-step (molecule assignment) and
/// M-step (component parameter estimation) for options.n_iters iterations.
///
/// bmm() releases the MRF graph (data.adj_list) before the refinement, the
/// assignment history and the loop scratch (data.workspace).
template<int N, class IdxT = NarrowMoleculeIndex>
BmmHistorySummary bmm(BmmData<N, IdxT>& data, BmmOptions& options);

/// E-step: reassign molecules to components based on spatial + expression density.
/// The loop does not call it (its phases run inside one parallel region per
/// iteration); it is the tests' entry to the E-step, and `stochastic = false`
/// takes the arg-max instead of sampling.
/// `rng_salt` keys the multi-threaded per-chunk RNG streams (pass the iteration
/// index so draws differ between iterations); it has no effect with 1 thread,
/// where the global stream is used in index order.
template<int N, class IdxT = NarrowMoleculeIndex>
EstepStats expect_dirichlet_spatial(BmmData<N, IdxT>& data, bool stochastic = true,
                                    std::uint64_t rng_salt = 0);

/// M-step: re-estimate all component parameters from current assignments
template<int N, class IdxT = NarrowMoleculeIndex>
void maximize(BmmData<N, IdxT>& data);

/// Drop components with fewer than min_n_samples assigned molecules
template<int N, class IdxT = NarrowMoleculeIndex>
void drop_unused_components(BmmData<N, IdxT>& data, int min_n_samples = 2);

/// Final assignment by majority vote over the recorded window `votes`: per
/// molecule the 1-based component (`cell_of_guid`, see BmmData::cell_of_guid;
/// 0 = noise) and the fraction of the valid votes it got. Votes for GUIDs
/// without a component are not counted.
std::pair<std::vector<int>, std::vector<double>> estimate_assignment_by_history(
    const AssignmentVoteTable& votes, const std::vector<int>& cell_of_guid);

} // namespace baysor
