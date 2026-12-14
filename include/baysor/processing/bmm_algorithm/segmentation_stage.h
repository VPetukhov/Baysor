#pragma once

// The segmentation stage: what the monolith (main.cpp) and the chunk runner
// (chunk_runner.cpp) do between the molecule graph and the cell statistics.
//
// The stage hands the per-molecule inputs to the BMM state, runs the loop,
// takes them back, fills the stability record, builds the segmentation result
// and the expected-count matrix. The callers keep what differs: the parameters
// (the monolith estimates them, a chunk uses the piece's fits), the hooks (the
// checkpoint, the stop check), the log lines and the outputs.

#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/models/molecule_graph.h"

#include <functional>
#include <string>
#include <vector>

namespace baysor {

/// The parameters of one segmentation run.
struct BmmStageParams {
    int n_cells = 0;               ///< initial cells (<= 0: estimated)
    double scale = -1.0;           ///< molecules per cell (<= 0: estimated)
    std::string scale_std = "25%";
    double prior_confidence = 0.2;
    int min_molecules_per_cell = 3;
    int iters = 500;
    bool iters_auto = true;
    bool expected_counts = true;
    bool verbose = true;
    /// Log the stage's own lines (the monolith's); a caller that logs its own
    /// per-chunk lines leaves it off.
    bool log = false;
};

/// Run the segmentation stage over `data` in its processing order.
///
/// - `initial_centres`: the initial cells when the caller selected them
///   outside this run (a chunk of a piece of several chunks); null: the stage
///   selects them.
/// - `borrowed_clusters`: the molecule clusters the loop reads; they are
///   swapped into the BMM state (one copy alive) and back before the stage
///   returns. Null: the caller keeps its array and the loop reads the state's
///   copy (the monolith's case).
/// - `configure`: after the BMM state exists and before the loop; a caller
///   restores its checkpoint here and installs `after_iteration`.
/// - `before_loop`: just before the loop (the monolith's log line and its
///   interrupt deferral).
/// - `after_loop`: as soon as the loop returns, before the arrays are taken
///   back (the monolith's deferral switch and its BMM test hook).
template <int N, class IdxT = NarrowMoleculeIndex>
SegmentationResult run_bmm_stage(
    MoleculeData& data, MoleculeGraph<IdxT>&& graph, const BmmStageParams& params,
    const std::vector<IdxT>* initial_centres = nullptr,
    std::vector<int>* borrowed_clusters = nullptr,
    const std::function<void(BmmOptions&, BmmData<N, IdxT>&)>& configure = {},
    const std::function<void(const BmmOptions&)>& before_loop = {},
    const std::function<void()>& after_loop = {});

/// Restore the input row order of the loaded molecules and of the
/// segmentation result; the caller permutes the arrays of its own (the
/// molecule clusters, the NCV colours).
template <class IdxT>
void restore_segmentation_order(MoleculeData& data, SegmentationResult& seg,
                                const std::vector<IdxT>& order) {
    restore_molecule_order(data, order);
    permute_to_input_order(seg.assignment, order);
    permute_to_input_order(seg.assignment_confidence, order);
}

#define BAYSOR_DECLARE_BMM_STAGE(N, IDXT)                                                 \
    extern template SegmentationResult run_bmm_stage<N, IDXT>(                            \
        MoleculeData&, MoleculeGraph<IDXT>&&, const BmmStageParams&,                      \
        const std::vector<IDXT>*, std::vector<int>*,                                      \
        const std::function<void(BmmOptions&, BmmData<N, IDXT>&)>&,                       \
        const std::function<void(const BmmOptions&)>&, const std::function<void()>&);

BAYSOR_DECLARE_BMM_STAGE(2, NarrowMoleculeIndex)
BAYSOR_DECLARE_BMM_STAGE(3, NarrowMoleculeIndex)
BAYSOR_DECLARE_BMM_STAGE(2, WideMoleculeIndex)
BAYSOR_DECLARE_BMM_STAGE(3, WideMoleculeIndex)

#undef BAYSOR_DECLARE_BMM_STAGE

}  // namespace baysor
