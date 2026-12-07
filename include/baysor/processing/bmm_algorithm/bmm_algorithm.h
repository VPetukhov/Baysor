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

/// Hooks of the BMM loop for checkpoints and interruptions.
struct BmmLoopControl {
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

/// History-derived diagnostics of a finished bmm() run. Computing them from
/// the assignment history is the only reason the caller needs the history
/// after the loop, so bmm() fills them (when asked) and can then release it.
struct BmmHistorySummary {
    /// The stability line (change fraction over the vote window, cell drift).
    BmmStabilityStats stability;
    /// Lifespan in iterations per component (GUID lookup, see
    /// AssignmentVoteTable::lifespans); empty when it is unknown.
    std::vector<int> cell_lifespan;
    /// False when the run had no assignment history (no refinement/vote).
    bool from_history = false;
};

/// Run the main BMM segmentation algorithm (EM loop).
/// This is the core of Baysor: iterates E-step (molecule assignment) and
/// M-step (component parameter estimation) for n_iters iterations.
///
/// With `refine`, bmm() releases the MRF graph (data.adj_list) before the
/// refinement; it always releases the loop scratch (data.workspace).
///
/// min_molecules_drop:    per-iteration drop threshold (Julia: min_n_samples=2 default)
/// min_molecules_display: threshold used in verbose progress display (Julia: min_molecules_per_cell)
///                        Set to 0 to match min_molecules_drop.
template<int N, class IdxT = NarrowMoleculeIndex>
void bmm(BmmData<N, IdxT>& data,
         int min_molecules_drop = 2,
         int n_iters = 500,
         int assignment_history_depth = 0,
         bool verbose = true,
         int component_split_step = 3,
         bool refine = true,
         bool freeze_composition = false,
         bool freeze_position = false,
         bool freeze_components = false,
         int min_molecules_display = 0,  ///< display threshold (0 = same as min_molecules_drop)
         BmmLoopControl* control = nullptr,
         /// When given, filled with the history diagnostics before bmm()
         /// releases the assignment history and the loop scratch. Without it
         /// the history is left in place for the caller.
         BmmHistorySummary* history_summary = nullptr);

/// E-step: reassign molecules to components based on spatial + expression density.
/// `rng_salt` keys the multi-threaded per-chunk RNG streams (pass the iteration
/// index so draws differ between iterations); it has no effect with 1 thread,
/// where the global stream is used in index order.
template<int N, class IdxT = NarrowMoleculeIndex>
EstepStats expect_dirichlet_spatial(BmmData<N, IdxT>& data, bool stochastic = true,
                                    std::uint64_t rng_salt = 0);

/// M-step: re-estimate all component parameters from current assignments
template<int N, class IdxT = NarrowMoleculeIndex>
void maximize(BmmData<N, IdxT>& data, bool freeze_composition = false, bool freeze_position = false);

/// Drop components with fewer than min_n_samples assigned molecules
template<int N, class IdxT = NarrowMoleculeIndex>
void drop_unused_components(BmmData<N, IdxT>& data, int min_n_samples = 2);

/// Split cells that have disconnected spatial components
template<int N, class IdxT = NarrowMoleculeIndex>
void split_cells_by_connected_components(BmmData<N, IdxT>& data);

/// Estimate final assignment by majority vote over history
template<int N, class IdxT = NarrowMoleculeIndex>
std::pair<std::vector<int>, std::vector<double>> estimate_assignment_by_history(
    const BmmData<N, IdxT>& data);

} // namespace baysor
