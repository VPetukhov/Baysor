#pragma once

// The segmentation stage: what the chunk runner (chunk_runner.cpp) does
// between the molecule graph and the cell statistics.
//
// The stage hands the per-molecule inputs to the BMM state, runs the loop,
// takes them back, fills the stability record, builds the segmentation result
// and the expected-count matrix. The caller keeps what differs: the parameters
// (a chunk uses the piece's fits), the hooks (the stop check), the log lines
// and the outputs.

#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/processing/models/molecule_graph.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace baysor {

/// What the post-segmentation stages need from the BMM run.
struct SegmentationResult {
    std::vector<int> assignment;                ///< per molecule, 0 = noise
    std::vector<double> assignment_confidence;  ///< empty without history
    std::vector<int> cluster_per_cell;          ///< empty without molecule clusters
    int n_cells = 0;
    /// Per cell: number of trailing history entries the cell survived
    /// (-1 if it is not in the history); empty without history.
    std::vector<int> cell_lifespan;
    ComponentTrace n_components_trace;
    /// End-of-run stability of the BMM loop (diagnostics; see tracing.h).
    /// Kept so that the chunk report and the convergence fragments state the
    /// same stop values as the run.
    BmmStabilityStats stability;
    /// Expected cell x gene matrix (n_cells x n_genes); empty with
    /// --no-expected-counts. Set by the caller, not by make_segmentation_result.
    std::optional<AnyCountMatrix> expected_counts;
};

/// The result of a finished bmm(): the assignment, its confidence, the cell
/// clusters and the trace are moved out of `data` (not read there again).
/// cell_lifespan: per-component lifespans from the assignment history, read
/// from the BmmHistorySummary of the run (empty without history).
template<int N, class IdxT>
SegmentationResult make_segmentation_result(BmmData<N, IdxT>& data, std::vector<int> cell_lifespan) {
    SegmentationResult r;
    r.n_cells = data.n_components();
    r.assignment = std::move(data.assignment);
    r.assignment_confidence = std::move(data.assignment_confidence);
    r.cluster_per_cell = std::move(data.cluster_per_cell);
    r.cell_lifespan = std::move(cell_lifespan);
    r.n_components_trace = std::move(data.n_components_trace);
    return r;
}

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
///   sets its random stream and installs `after_iteration`.
/// - `before_loop`: just before the loop (the stage's log line).
/// - `after_loop`: as soon as the loop returns, before the arrays are taken
///   back.
template <int N, class IdxT = NarrowMoleculeIndex>
SegmentationResult run_bmm_stage(
    MoleculeData& data, MoleculeGraph&& graph, const BmmStageParams& params,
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
        MoleculeData&, MoleculeGraph&&, const BmmStageParams&,                      \
        const std::vector<IDXT>*, std::vector<int>*,                                      \
        const std::function<void(BmmOptions&, BmmData<N, IDXT>&)>&,                       \
        const std::function<void(const BmmOptions&)>&, const std::function<void()>&);

BAYSOR_DECLARE_BMM_STAGE(2, NarrowMoleculeIndex)
BAYSOR_DECLARE_BMM_STAGE(3, NarrowMoleculeIndex)
BAYSOR_DECLARE_BMM_STAGE(2, WideMoleculeIndex)
BAYSOR_DECLARE_BMM_STAGE(3, WideMoleculeIndex)

#undef BAYSOR_DECLARE_BMM_STAGE

}  // namespace baysor
