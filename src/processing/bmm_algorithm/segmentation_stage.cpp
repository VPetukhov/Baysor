#include "baysor/processing/bmm_algorithm/segmentation_stage.h"

#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/utils/general.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace baysor {

namespace {

/// The stability lines (the chunk runner logs per chunk instead).
void log_stability(const BmmStabilityStats& stability) {
    if (stability.has_change() || stability.has_drift()) {
        std::string line = "Stability: " + format_reassignment(stability);
        const std::string drift = format_cell_drift(stability);
        if (!drift.empty()) {
            if (!line.empty() && line.back() != ' ') line += ". ";
            line += drift;
        }
        line += ".";
        spdlog::info("{}", line);
    }
}

}  // namespace

template <int N, class IdxT>
SegmentationResult run_bmm_stage(
    MoleculeData& data, MoleculeGraph&& graph, const BmmStageParams& params,
    const std::vector<IdxT>* initial_centres, std::vector<int>& clusters
) {
    if (params.log) spdlog::info("Initializing BmmData ({}D)...", N);
    // The prior labels are compacted to dense 1..K ranks (ascending original
    // label, so ties still go to the smaller label) for the loop's per-segment
    // arrays; global text numbers and sparse image values then cost one entry
    // per label present in this chunk, not up to the largest label. The labels
    // are mapped back before the result leaves this function.
    std::vector<int> segment_to_label(1, 0);
    if (!data.prior_segmentation.empty()) {
        std::unordered_map<int, int> local_of;
        for (int label : data.prior_segmentation) {
            if (label > 0) local_of.try_emplace(label, 0);
        }
        std::vector<int> labels;
        labels.reserve(local_of.size());
        for (const auto& [label, local] : local_of) labels.push_back(label);
        std::sort(labels.begin(), labels.end());
        segment_to_label.resize(labels.size() + 1);
        for (std::size_t i = 0; i < labels.size(); ++i) {
            local_of[labels[i]] = static_cast<int>(i) + 1;
            segment_to_label[i + 1] = labels[i];
        }
        for (int& label : data.prior_segmentation) {
            if (label > 0) label = local_of[label];
        }
    }
    BmmData<N, IdxT> bm_data = initialize_bmm_data<N, IdxT>(
        data, std::move(graph), params.n_cells, params.scale, params.scale_std,
        params.prior_confidence, params.min_molecules_per_cell, params.verbose,
        initial_centres);

    // The loop reads the molecule clusters of the BMM state: lend it the
    // caller's array (one copy alive) and take it back after the loop.
    std::vector<int>().swap(bm_data.cluster_per_molecule);
    clusters.swap(bm_data.cluster_per_molecule);
    // The BMM state owns the per-molecule inputs from here on (initialize
    // copied them): release the caller's copies so that only one of each is
    // alive through the loop. A defaulted input stays the loop's (the caller
    // had none, and adding values would change its outputs).
    const bool had_confidence = !data.confidence.empty();
    const bool had_prior = !data.prior_segmentation.empty();
    const bool had_genes = !data.gene.empty();
    std::vector<double>().swap(data.x);
    std::vector<double>().swap(data.y);
    if constexpr (N == 3) std::vector<double>().swap(data.z);
    if (had_confidence) std::vector<double>().swap(data.confidence);
    if (had_prior) std::vector<int>().swap(data.prior_segmentation);
    std::vector<int>().swap(data.gene);

    BmmOptions bmm_options;
    bmm_options.n_iters = params.iters;
    bmm_options.assignment_history_depth = vote_window_depth(params.iters);
    bmm_options.verbose = params.verbose;
    bmm_options.min_molecules_display = params.min_molecules_per_cell;
    if (params.iters_auto) bmm_options.plateau = PlateauRule{};
    if (params.after_iteration) {
        const auto stop = params.after_iteration;
        bmm_options.after_iteration = [stop](int, bool) { stop(); };
    }

    std::optional<ExpectedCountsAccumulator> expected_acc;
    if (params.expected_counts) {
        expected_acc.emplace();
        bm_data.expected_counts = &*expected_acc;
    }
    if (params.log) {
        if (params.iters_auto) {
            spdlog::info("Running segmentation (--iters auto: stop at a plateau, at most {} "
                         "iters, history_depth={})...", params.iters,
                         bmm_options.assignment_history_depth);
        } else {
            spdlog::info("Running segmentation ({} fixed iters, history_depth={})...",
                         params.iters, bmm_options.assignment_history_depth);
        }
    }

    // bmm() releases the assignment history and the loop scratch before it
    // returns: the result stage would otherwise start on top of ~50 bytes per
    // molecule.
    const BmmHistorySummary history_summary = bmm(bm_data, bmm_options);
    clusters.swap(bm_data.cluster_per_molecule);
    {
        // The loop read its own position matrix; give the coordinates back to
        // the loaded molecules (the outputs and the NCV stage read them).
        const Eigen::MatrixXd& pos = bm_data.position_data;
        const std::size_t n_pos = static_cast<std::size_t>(pos.cols());
        data.x.resize(n_pos);
        data.y.resize(n_pos);
        if constexpr (N == 3) data.z.resize(n_pos);
        for (std::size_t i = 0; i < n_pos; ++i) {
            const auto c = static_cast<Eigen::Index>(i);
            data.x[i] = pos(0, c);
            data.y[i] = pos(1, c);
            if constexpr (N == 3) data.z[i] = pos(2, c);
        }
        bm_data.position_data = Eigen::MatrixXd();
    }
    if (had_confidence) data.confidence = std::move(bm_data.confidence);
    if (had_prior) {
        data.prior_segmentation = std::move(bm_data.segment_per_molecule);
        for (int& label : data.prior_segmentation) {
            if (label > 0) label = segment_to_label[static_cast<std::size_t>(label)];
        }
    }
    // The gene ids were the loop's (0-based) copy of composition_data; the
    // caller's 1-based array comes back from it (the NCV stages read it).
    if (had_genes) {
        data.gene.resize(bm_data.composition_data.size());
        for (std::size_t i = 0; i < data.gene.size(); ++i) {
            data.gene[i] = bm_data.composition_data[i] + 1;
        }
    }
    release_free_heap();

    // End-of-run stability: the change fraction over the vote window (averaged
    // over whole 3-iteration split periods) and the cell-count drift over the
    // last 100 iterations. Diagnostics only.
    BmmStabilityStats stability = history_summary.stability;
    if (params.iters_auto) {
        stability.plateau_iter = bmm_options.plateau_iter;
        stability.n_iters_run = bmm_options.end_iter;
        stability.iters_cap = params.iters;
        if (params.log) spdlog::info("{}.", format_auto_stop(stability));
    }
    if (params.log) log_stability(stability);

    SegmentationResult seg = make_segmentation_result(bm_data, history_summary.cell_lifespan);
    seg.stability = stability;
    // The per-molecule arrays the result stage does not use are released
    // before the expected-count matrix is built, so that they do not sit under
    // its peak.
    std::vector<double>().swap(bm_data.confidence);
    std::vector<int>().swap(bm_data.cluster_per_molecule);

    // The expected-count matrix (the `expected` layer). bmm() never modifies
    // the prior labels, so `data`'s copy is the loop's.
    if (expected_acc) {
        ExpectedCountsParams ec_params;
        const std::vector<int>& prior_labels =
            had_prior ? data.prior_segmentation : bm_data.segment_per_molecule;
        ec_params.hard_prior = bm_data.prior_seg_confidence >= 1.0 && !prior_labels.empty();
        const std::size_t acc_mb = expected_acc->memory_bytes() >> 20;
        seg.expected_counts = expected_count_matrix(
            *expected_acc, bm_data.cell_of_guid(), seg.assignment, bm_data.composition_data,
            prior_labels, seg.n_cells, data.n_genes(), ec_params);
        bm_data.expected_counts = nullptr;
        expected_acc.reset();
        if (params.log) {
            spdlog::info("Expected counts: {} non-zeros (accumulator {} MB).",
                         count_matrix_nnz(*seg.expected_counts), acc_mb);
        }
    }
    return seg;
}

#define BAYSOR_INSTANTIATE_BMM_STAGE(N, IDXT)                                                   \
    template SegmentationResult run_bmm_stage<N, IDXT>(                                         \
        MoleculeData&, MoleculeGraph&&, const BmmStageParams&,                            \
        const std::vector<IDXT>*, std::vector<int>&);

BAYSOR_INSTANTIATE_BMM_STAGE(2, NarrowMoleculeIndex)
BAYSOR_INSTANTIATE_BMM_STAGE(3, NarrowMoleculeIndex)
BAYSOR_INSTANTIATE_BMM_STAGE(2, WideMoleculeIndex)
BAYSOR_INSTANTIATE_BMM_STAGE(3, WideMoleculeIndex)

#undef BAYSOR_INSTANTIATE_BMM_STAGE

}  // namespace baysor
