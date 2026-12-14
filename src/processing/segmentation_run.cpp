#include "baysor/processing/segmentation_run.h"

#include "baysor/data_loading/chunk_fits.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/bmm_algorithm/segmentation_stage.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/processing/utils/stats.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/reporting/color_utils.h"
#include "baysor/reporting/ncv_fast.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/output_stage.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/reporting/reports.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/run_control.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace baysor {

namespace {

/// The prior's labels counted once, 64-bit: `per_label[label]` molecules carry
/// that label (`[0]` holds the unlabelled ones, also the negative labels),
/// `labelled` molecules carry a label above 0, and `n_segments` labels above 0
/// occur at least once. The diagnostics, the coverage check and the initial
/// cells all read this one vector.
struct PriorLabelCounts {
    std::vector<std::int64_t> per_label;
    std::int64_t labelled = 0;
    int n_segments = 0;
};

PriorLabelCounts count_prior_labels(const std::vector<int>& prior) {
    PriorLabelCounts counts;
    for (int label : prior) {
        const auto bucket = static_cast<std::size_t>(std::max(label, 0));
        if (bucket >= counts.per_label.size()) counts.per_label.resize(bucket + 1, 0);
        ++counts.per_label[bucket];
    }
    for (std::size_t label = 1; label < counts.per_label.size(); ++label) {
        if (counts.per_label[label] > 0) ++counts.n_segments;
    }
    if (!counts.per_label.empty()) counts.labelled = static_cast<std::int64_t>(prior.size()) - counts.per_label[0];
    return counts;
}

/// Load the prior segmentation of a run: its labels, the scale it estimates
/// when `--estimate-scale-from-prior` is set, and after it the diagnostics and
/// the coverage check (a prior that covers almost no molecule is a unit or
/// origin mismatch, not a usable prior).
PriorLabelCounts load_prior_stage(MoleculeData& data, RunOptions& opts) {
    using run_control::set_stage;
    set_stage("loading the prior segmentation");
    std::optional<std::string> prior_load_error;
    try {
        auto [scale, scale_std] = load_prior_segmentation(
            data, opts.prior, opts.molecules.min_molecules_per_cell
        );
        if (opts.prior.estimate_scale_from_prior && scale > 0) {
            opts.segmentation.scale = scale;
            opts.segmentation.scale_std = std::to_string(scale_std);
        }
    } catch (const InputValidationError&) {
        throw;
    } catch (const std::exception& e) {
        prior_load_error = e.what();
    }

    const PriorLabelCounts counts = count_prior_labels(data.prior_segmentation);

    // Prior diagnostics: always report the type, the number of segments, how
    // many molecules carry a prior label and the molecule bounding box. The
    // image loader logs the mask size next to it, so a unit or origin mismatch
    // is visible at a glance.
    const int64_t n_molecules = data.n_molecules();
    const int64_t n_with_prior = counts.labelled;
    if (!data.prior_segmentation.empty()) {
        const auto [min_x, max_x] = std::minmax_element(data.x.begin(), data.x.end());
        const auto [min_y, max_y] = std::minmax_element(data.y.begin(), data.y.end());
        const double pct = n_molecules > 0
            ? 100.0 * static_cast<double>(n_with_prior) / static_cast<double>(n_molecules)
            : 0.0;
        std::string z_bbox;
        if (!data.z.empty()) {
            std::ostringstream zs;
            zs << ", z=[" << *std::min_element(data.z.begin(), data.z.end())
               << ", " << *std::max_element(data.z.begin(), data.z.end()) << "]";
            z_bbox = zs.str();
        }
        spdlog::info(
            "Prior diagnostics: type={}, segments={}, molecules inside the prior={}/{} "
            "({:.2f}%), molecule bbox x=[{:.4g}, {:.4g}], y=[{:.4g}, {:.4g}]{}",
            to_string(opts.prior.type), counts.n_segments, n_with_prior, n_molecules, pct,
            *min_x, *max_x, *min_y, *max_y, z_bbox);
    }

    // Prior sanity: check it even when -s was given, so that a silently ignored
    // prior cannot happen.
    const bool coverage_low =
        !data.prior_segmentation.empty() && n_molecules > 0 &&
        static_cast<double>(n_with_prior) < 0.01 * static_cast<double>(n_molecules);
    if (coverage_low) {
        char pct_buf[32];
        std::snprintf(pct_buf, sizeof(pct_buf), "%.2f",
                      100.0 * static_cast<double>(n_with_prior) /
                          static_cast<double>(n_molecules));
        std::string msg =
            "Prior segmentation covers only " + std::to_string(n_with_prior) +
            " of " + std::to_string(n_molecules) + " molecules (" + pct_buf +
            "%). This usually means the prior and the molecule coordinates use "
            "different units (um vs pixels) or a different origin. Check the prior "
            "file, or pass --ignore-input-errors to continue with this prior anyway.";
        if (opts.segmentation.scale <= 0) {
            msg = "Scale could not be determined. " + msg;
        }
        if (!opts.molecules.ignore_input_errors) {
            throw InputValidationError(msg);
        }
        spdlog::warn("{}", msg);
    } else if (prior_load_error) {
        throw std::runtime_error(*prior_load_error);
    }
    return counts;
}

/// The initial number of cells of a run: the configured value, or the default,
/// capped by the prior's segments (the rule the chunk fits use too).
void infer_initial_cells(MoleculeData& data, RunOptions& opts, const PriorLabelCounts& prior) {
    int inferred_n_cells_init = default_param_value(
        "n_cells_init", opts.molecules.min_molecules_per_cell, data.n_molecules());

    if (prior.n_segments > 0) {
        inferred_n_cells_init = piece_n_cells_init(data.n_molecules(), prior.per_label,
                                                   opts.molecules.min_molecules_per_cell);
        spdlog::info( // GCOVR_EXCL_LINE: gcov artifact
            "Using prior-aware n_cells_init={} (active prior segments={}, unassigned molecules={}, "
            "default without prior would be {}).",
            inferred_n_cells_init, prior.n_segments, prior.per_label[0],
            default_param_value("n_cells_init", opts.molecules.min_molecules_per_cell, data.n_molecules())
        );
    }

    opts.segmentation.n_cells_init = inferred_n_cells_init;
}

/// Scale/unit sanity. The signal nearest-neighbour distance is in coordinate
/// units, so its ratio to `scale` exposes a pixel/micron mix-up; the implied
/// molecules per cell catches a scale that is orders of magnitude away from
/// `-m`.
void check_scale_units(const std::vector<double>& signal_probs,
                       const std::vector<double>& edge_lengths,
                       double signal_mu,
                       const MoleculeData& data,
                       const RunOptions& opts) {
    std::vector<double> signal_dists;
    const std::int64_t n_fit = static_cast<std::int64_t>(signal_probs.size());
    for (std::int64_t i = 0; i < n_fit; ++i) {
        if (signal_probs[static_cast<std::size_t>(i)] >= 0.5) {
            signal_dists.push_back(edge_lengths[static_cast<std::size_t>(i)]);
        }
    }
    double median_signal_nn = 0.0;
    if (!signal_dists.empty()) {
        median_signal_nn = median(std::move(signal_dists));
    } else if (signal_mu > 0) {
        median_signal_nn = signal_mu;
    }

    const double scale = opts.segmentation.scale;
    if (median_signal_nn > 0 && scale > 0) {
        const double ratio = scale / median_signal_nn;
        if (ratio < 0.3 || ratio > 30.0) {
            spdlog::warn(
                "Scale/unit check: scale={:.4g} is {:.4g}x the median signal nearest-neighbour "
                "distance ({:.4g}). A ratio outside 0.3-30 usually means the scale and the "
                "coordinates use different units (um vs pixels) or the prior is misaligned. "
                "Check --scale and the coordinate units.",
                scale, ratio, median_signal_nn);
        }
    }

    if (scale > 0 && !data.x.empty()) {
        const auto [min_x, max_x] = std::minmax_element(data.x.begin(), data.x.end());
        const auto [min_y, max_y] = std::minmax_element(data.y.begin(), data.y.end());
        const double dx = *max_x - *min_x;
        const double dy = *max_y - *min_y;
        double cell_volume = 0.0, bbox_volume = 0.0;
        if (data.z.empty()) {
            cell_volume = kPi * scale * scale;
            bbox_volume = dx * dy;
        } else {
            const auto [min_z, max_z] = std::minmax_element(data.z.begin(), data.z.end());
            cell_volume = (4.0 / 3.0) * kPi * scale * scale * scale;
            bbox_volume = dx * dy * (*max_z - *min_z);
        }
        if (bbox_volume > 0) {
            const double expected =
                static_cast<double>(data.n_molecules()) * cell_volume / bbox_volume;
            const double m = static_cast<double>(opts.molecules.min_molecules_per_cell);
            if (expected < 0.5 * m || expected > 20.0 * m) {
                spdlog::warn(
                    "Scale/parameter check: scale={:.4g} and the molecule density imply about "
                    "{:.4g} molecules per cell, while -m is {}. {}",
                    scale, expected, opts.molecules.min_molecules_per_cell,
                    expected < 0.5 * m
                        ? "Cells will often fall below -m; the scale may be too small."
                        : "The scale may be too large (cells merge) or -m too low.");
            }
        }
    }
}

/// The pipeline of one segmentation, dispatched on the dimensionality `N` and
/// the molecule-ID type `IdxT`. The stages share the loaded molecules, the
/// options, the checkpoint file and their own intermediate results (the
/// confidence fit, the clusters, the segmentation, the colours).
template <int N, class IdxT>
struct SegmentationRun {
    MoleculeData& data;
    RunOptions& opts;
    const RunArgs& args;
    const OutputPaths& out_paths;
    const std::string& coordinates;
    const std::string& cli_cmd;
    RunCheckpoints& checkpoints;
    const std::vector<StainImageSpec>& stain_specs;
    SegmentationSummary* summary;
    const CheckpointStage resume_stage;
    const double prior_confidence;

    int n_optional_failures = 0;
    std::vector<IdxT> processing_order;
    ConfidenceEstimationDetails<IdxT> conf;
    std::optional<ClusteringResult> clustering_result;
    ClusteringOptions clustering_opts;
    bool graph_clustering = false;
    SegmentationResult seg;
    std::vector<std::string> ncv_color;
    std::optional<NcvReportEmbedding> ncv_report;
    std::optional<OutputStageResult> outputs;
    bool fast_ncv = false;
    int n_cell_names = 0;  ///< the largest cell number of the outputs (at least n_cells)

    /// The molecule clusters (1-based ids) of the segmentation and the reports:
    /// the clustering's own labels, or none.
    const std::vector<int>& molecule_clusters() const {
        static const std::vector<int> kNoClusters;
        return (clustering_result && !clustering_result->assignment.empty())
            ? clustering_result->assignment : kNoClusters;
    }

    /// The clusters of the cell stats: an input `cluster` column when nothing
    /// was clustered.
    const std::vector<int>& cell_stats_clusters() const {
        const std::vector<int>& clusters = molecule_clusters();
        return clusters.empty() ? data.cluster : clusters;
    }

    /// Run an optional stage: a failure is logged and the run goes on with the
    /// core outputs (exit code 3). Returns false when it failed.
    bool optional_stage(const char* key, const char* stage, const std::string& consequence,
                        const std::function<void()>& fn) {
        run_control::set_stage(stage);
        try {
            run_control::test_fail_point(key);
            fn();
            return true;
        } catch (const std::bad_alloc&) {
            spdlog::error("Out of memory during {}. {}", stage, consequence);
        } catch (const std::exception& e) {
            spdlog::error("Error during {}: {}. {}", stage, e.what(), consequence);
        }
        ++n_optional_failures;
        return false;
    }

    /// The spatial processing order: a deterministic permutation of the loaded
    /// molecules (Morton order of a grid of x/y cells, input row order within a
    /// cell). It makes the neighbours of every molecule close in memory, which
    /// is what the confidence, graph, E-step, NCV and polygon stages read; the
    /// outputs are restored to the input row order at the end. The order is a
    /// function of the loaded molecules only, so a resumed run recomputes
    /// exactly the same one. Empty (identity) for degenerate data.
    void order_molecules() {
        run_control::set_stage("ordering the molecules");
        MoleculeOrderGrid order_grid;
        processing_order = spatial_molecule_order<IdxT>(data, &order_grid);
        if (!processing_order.empty()) {
            permute_molecules(data, processing_order);
            spdlog::info("Processing molecules in spatial (Morton) order: cells of {:.4g} "
                         "coordinate units, about {} molecules per cell.",
                         order_grid.cell, static_cast<std::int64_t>(kMoleculesPerMortonCell));
        } else {
            spdlog::info("Processing molecules in input order (fewer than 2 molecules, or all "
                         "at one point).");
        }
    }

    /// The noise model of the confidence stage and the checks on its numbers;
    /// ends by handing the posterior over as the molecules' confidence.
    void confidence_stage() {
        run_control::set_stage("confidence estimation");
        spdlog::info("Estimating confidence...");
        conf = estimate_confidence_details<IdxT>(data, opts.molecules.confidence_nn_id,
                                                 prior_confidence);
        check_scale_units(conf.fit_result.signal_probs, conf.edge_lengths,
                          conf.fit_result.params.signal_mu, data, opts);

        // The per-molecule posterior of the confidence fit is the confidence
        // itself: hand the vector over instead of copying a column.
        data.confidence = std::move(conf.fit_result.signal_probs);
        // The nearest-neighbour distances were read by the check above; only
        // the HTML report reads them again.
        if (!args.plot) std::vector<double>().swap(conf.edge_lengths);
    }

    /// The molecule adjacency graph (MRF), from the Delaunay edges of the
    /// confidence step. Not needed when the segmentation is restored.
    MoleculeGraph<IdxT> graph_stage() {
        MoleculeGraph<IdxT> adj_list;
        if (resume_stage == CheckpointStage::BmmFinal) return adj_list;
        run_control::set_stage("building the molecule graph");
        spdlog::info("Building molecule graph...");
        adj_list = build_molecule_graph_compact<IdxT>(
            data, /*filter=*/true, std::move(conf.adjacency));
        // The graph build frees a second adjacency, a position matrix and the
        // edge temporaries of the filter; hand those pages back before the
        // segmentation allocates its own.
        release_free_heap();
        return adj_list;
    }

    /// The optional molecule clustering (a pre-segmentation cell-type
    /// assignment): a coarse compatibility prior for the segmentation. The
    /// default ICA/MRF path matches Julia; Louvain and Leiden plug into the same
    /// dispatcher and downstream contract.
    void clustering_stage(const MoleculeGraph<IdxT>& adj_list) {
        if (resume_stage != CheckpointStage::None) {
            clustering_result = read_clustering_section(checkpoints.reader(), data.n_molecules());
            if (clustering_result && !clustering_result->assignment.empty()) {
                spdlog::info("Molecule clusters restored from the checkpoint.");
            }
            return;
        }
        const bool run_clustering =
            graph_clustering ||
            (clustering_opts.method == ClusterMethod::Mrf && clustering_opts.n_clusters > 1);
        if (!run_clustering) return;

        run_control::set_stage("molecule clustering");
        if (clustering_opts.method == ClusterMethod::Mrf) {
            spdlog::info("Clustering molecules into {} types (ICA init)...",
                         clustering_opts.n_clusters);
        } else if (clustering_opts.method == ClusterMethod::Louvain) {
            spdlog::info("Clustering molecules with Louvain on NCV kNN graph (k={})...",
                         clustering_opts.graph_k);
        } else {
            spdlog::info("Clustering molecules with Leiden on NCV kNN graph (k={})...",
                         clustering_opts.graph_k);
        }

        clustering_result = cluster_molecules(
            graph_clustering ? data.position_matrix() : Eigen::MatrixXd(),
            data.gene, adj_list, data.confidence,
            clustering_opts, /*verbose=*/true
        );
        if (clustering_result && !clustering_result->assignment.empty()) {
            spdlog::info("Molecule clustering complete.");
        }
        run_control::test_fail_point("clustering");
        checkpoints.save(CheckpointStage::Clustering, 0, opts.segmentation.iters,
                         [&](CompressedWriter& w) {
            write_clustering_section(w, clustering_result);
        });
        run_control::test_interrupt_point("clustering");
    }

    /// The segmentation iterations, from the checkpoint when they are restored
    /// and with the run's checkpoint schedule during the loop.
    void segmentation_stage(MoleculeGraph<IdxT>&& adj_list) {
        if (resume_stage == CheckpointStage::BmmFinal) {
            seg = read_segmentation_result(checkpoints.reader(), data.n_molecules());
            checkpoints.finish_reading();
            spdlog::info("Segmentation restored from the checkpoint.");
            return;
        }

        run_control::set_stage("segmentation");
        const int n_iters = opts.segmentation.iters;
        BmmStageParams stage_params;
        stage_params.n_cells = opts.segmentation.n_cells_init;
        stage_params.scale = opts.segmentation.scale;
        stage_params.scale_std = opts.segmentation.scale_std;
        stage_params.prior_confidence = prior_confidence;
        stage_params.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
        stage_params.iters = n_iters;
        stage_params.iters_auto = opts.segmentation.iters_auto;
        stage_params.expected_counts = opts.segmentation.expected_counts;
        stage_params.log = true;
        const bool checkpoints_on = checkpoints.options().enabled;
        const double checkpoint_interval = checkpoints.options().interval_seconds;
        // The labels are lent to the loop (the stage swaps them in and back
        // around it and around each checkpoint write). The label array and the
        // BMM state live in this block: the loop's per-iteration callback swaps
        // them around the checkpoint write.
        const bool lend_clusters =
            clustering_result && !clustering_result->assignment.empty();
        BmmData<N, IdxT>* bmm_state = nullptr;
        auto swap_clusters = [&]() {
            clustering_result->assignment.swap(bmm_state->cluster_per_molecule);
        };
        seg = run_bmm_stage<N, IdxT>(
            data, std::move(adj_list), stage_params,
            /*initial_centres=*/nullptr,
            lend_clusters ? &clustering_result->assignment : nullptr,
            [&](BmmOptions& bmm_options, BmmData<N, IdxT>& bm_data) {
                if (resume_stage == CheckpointStage::Bmm) {
                    read_bmm_state(checkpoints.reader(), bm_data);
                    bmm_options.start_iter = checkpoints.resume_iteration() + 1;
                    spdlog::info("Segmentation state restored from the checkpoint; continuing "
                                 "with iteration {}.", bmm_options.start_iter);
                }
                checkpoints.finish_reading();
                // The labels are swapped in for the checkpoint write and out
                // right after it, so that only one copy exists.
                bmm_state = &bm_data;
                // Periodic checkpoints: every checkpoint_interval, and before
                // the last history-depth iterations (whose assignment history
                // the checkpoints do not store) if a tenth of the interval has
                // passed. With --iters auto the window starts after the
                // iteration at which the plateau rule fires (or at the cap), so
                // that iteration is the last one with a checkpoint.
                bmm_options.after_iteration = [&](int iter, bool can_checkpoint) {
                    run_control::test_interrupt_point("bmm:" + std::to_string(iter));
                    const int last_ckpt =
                        (stage_params.iters_auto && bmm_options.plateau_iter > 0)
                            ? bmm_options.plateau_iter
                            : n_iters - bmm_options.assignment_history_depth;
                    run_control::set_deferrable(checkpoints_on && iter + 1 <= last_ckpt);
                    const bool stop = run_control::stop_requested();
                    if (checkpoints_on && can_checkpoint) {
                        const double since = checkpoints.seconds_since_last_save();
                        const bool due = checkpoint_interval > 0 &&
                            (since >= checkpoint_interval ||
                             (iter == last_ckpt && since >= checkpoint_interval / 10));
                        if (stop || due) {
                            // save() runs the payload synchronously, before its
                            // commit thread starts: the labels are back in the
                            // clustering result for the write only.
                            checkpoints.save(CheckpointStage::Bmm, iter, n_iters,
                                             [&](CompressedWriter& w) {
                                if (lend_clusters) swap_clusters();
                                try {
                                    write_clustering_section(w, clustering_result);
                                } catch (...) {
                                    if (lend_clusters) swap_clusters();
                                    throw;
                                }
                                if (lend_clusters) swap_clusters();
                                write_bmm_state(w, bm_data);
                            });
                        }
                    }
                    if (stop) throw RunInterrupted{run_control::stop_signal()};
                };
            },
            [&](const BmmOptions& bmm_options) {
                if (stage_params.iters_auto) {
                    spdlog::info("Running segmentation (--iters auto: stop at a plateau, at most "
                                 "{} iters, history_depth={})...", n_iters,
                                 bmm_options.assignment_history_depth);
                } else {
                    spdlog::info("Running segmentation ({} fixed iters, history_depth={})...", // GCOVR_EXCL_LINE: gcov artifact
                                 n_iters, bmm_options.assignment_history_depth);
                }
                run_control::set_deferrable(
                    checkpoints_on &&
                    bmm_options.start_iter <=
                        n_iters - bmm_options.assignment_history_depth);
            },
            [&]() {
                run_control::set_deferrable(false);
                run_control::test_fail_point("bmm");
            });

        checkpoints.save(CheckpointStage::BmmFinal, n_iters, n_iters, [&](CompressedWriter& w) {
            write_clustering_section(w, clustering_result);
            write_segmentation_result(w, seg);
        });
        run_control::test_interrupt_point("bmm_final");
    }

    /// The NCV colours of the molecules, in the processing order.
    void colors_stage() {
        fast_ncv = opts.plotting.ncv_method == "fast";
        if (args.skip_ncv_color) return;
        const bool ok = optional_stage("ncv", "neighborhood composition colors",
            "The molecule table is written without the ncv_color column; --ncv-method no skips this step.",
            [&]() {
            spdlog::info("Computing neighborhood composition colors...");
            int ncv_spatial_k = opts.plotting.gene_composition_neighborhood;
            auto pos = data.position_matrix();
            // Graph clustering shares its NCV basis; checkpoints do not store
            // it, so a resumed run fits the same basis again.
            if (clustering_result && graph_clustering && !clustering_result->ncv_projected_model) {
                spdlog::info("Fitting the NCV model of the molecule clustering again...");
                clustering_result->ncv_projected_model = fit_graph_clustering_ncv_model(
                    pos, data.gene, data.confidence, clustering_opts.spatial_k, clustering_opts.n_dims,
                    clustering_opts.basis_sample_size, /*include_full_projection=*/false);
            }
            const NcvBasisModel* shared_ncv_basis =
                (clustering_result && clustering_result->ncv_projected_model)
                    ? &clustering_result->ncv_projected_model->basis
                    : nullptr;
            if (fast_ncv) {
                // No molecule UMAP: the report omits the NCV manifold.
                ncv_color = fast_ncv_colors<IdxT>(
                    data, std::move(pos), ncv_spatial_k, shared_ncv_basis, nullptr);
            } else {
                NcvFullOptions full_opts;
                full_opts.graph_k = opts.segmentation.cluster_graph_k;
                if (args.plot) ncv_report.emplace();
                ncv_color = ncv_full_colors(pos, data.gene, data.n_genes(), data.confidence,
                                            ncv_spatial_k, full_opts, shared_ncv_basis,
                                            ncv_report ? &*ncv_report : nullptr);
            }
            run_control::test_interrupt_point("ncv");
        });
        if (!ok) {
            ncv_color.clear();
            ncv_report.reset();
        }
    }

    /// Every per-molecule output is written in the input row order: restore the
    /// loaded arrays, the per-molecule results of the segmentation and the
    /// clustering, and the NCV colours. The restore costs a temporary of one
    /// array at a time, below the segmentation peak; the permutation itself
    /// (one index per molecule) is released here.
    void restore_input_order() {
        if (processing_order.empty()) return;
        restore_segmentation_order(data, seg, processing_order);
        if (clustering_result) {
            permute_to_input_order(clustering_result->assignment, processing_order);
        }
        permute_to_input_order(ncv_color, processing_order);
        std::vector<IdxT>().swap(processing_order);
        spdlog::info("Restored the input row order for the outputs.");
    }

    /// The outputs: the molecule table, the cell stats (with the QC flags), the
    /// polygons and the count matrix. The code is shared with the chunked path,
    /// whose single-chunk pieces must write the monolith's bytes.
    void outputs_stage() {
        const std::vector<int>& clusters = cell_stats_clusters();
        n_cell_names = seg.n_cells;
        for (int a : seg.assignment) n_cell_names = std::max(n_cell_names, a);

        OutputStageInputs stage_in;
        stage_in.data = &data;
        stage_in.assignment = &seg.assignment;
        stage_in.assignment_confidence = &seg.assignment_confidence;
        stage_in.cluster_per_molecule = &clusters;
        stage_in.cluster_per_cell = &seg.cluster_per_cell;
        stage_in.cell_lifespan = &seg.cell_lifespan;
        stage_in.ncv_color = &ncv_color;
        stage_in.expected_counts = &seg.expected_counts;
        stage_in.n_cells = seg.n_cells;
        stage_in.n_cell_names = n_cell_names;
        stage_in.output_style = args.output_style;
        stage_in.polygon_format = args.polygon_format;
        stage_in.count_matrix_format = args.count_matrix_format;
        stage_in.paths = &out_paths;
        stage_in.max_z_slices = opts.plotting.max_z_slices;
        stage_in.polygon_style = parse_polygon_style(opts.plotting.polygon_style);
        stage_in.plot = args.plot;
        outputs.emplace(write_output_stage<N, IdxT>(stage_in));
        n_optional_failures += outputs->n_optional_failures;
    }

    /// The HTML run report, when --plot is given. It reads the outputs stage's
    /// own results, so those stay alive until it is written.
    void report_stage() {
        if (!args.plot) return;
        const std::vector<int>& clusters = molecule_clusters();
        spdlog::info("Generating HTML run report...");
        ReportInputs ri;
        ri.data = &data;
        ri.ncv_color = &ncv_color;
        ri.edge_lengths = &conf.edge_lengths;
        ri.noise = &conf.fit_result;
        ri.confidence_nn_id = conf.nn_id;
        ri.input_path = coordinates;
        ri.command = cli_cmd;
        ri.assignment = &seg.assignment;
        ri.molecule_clusters = clusters.empty() ? nullptr : &clusters;
        ri.assignment_confidence = &seg.assignment_confidence;
        ri.polygons = outputs->have_polygons ? &outputs->polygons : nullptr;
        ri.cell_stats = &outputs->cell_stats;
        ri.cell_stat_names = &outputs->cell_stat_col_names;
        ri.n_components_trace = &seg.n_components_trace;
        ri.stability = &seg.stability;
        ri.clustering = clustering_result ? &*clustering_result : nullptr;
        ri.ncv_report = ncv_report ? &*ncv_report : nullptr;
        ri.ncv_fast = fast_ncv && !ncv_color.empty();
        ri.scale = opts.segmentation.scale;
        ri.scale_std = opts.segmentation.scale_std;
        ri.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
        ri.qc_flags = &outputs->qc_summary;
        ri.stains = stain_specs;
        // The report is optional: keep the segmentation and checkpoint on an
        // unreadable image or a failed write, and exit with code 3.
        std::optional<ReportOutputs> reports;
        optional_stage("report", "the HTML report", "report.html is not written.", [&]() {
            reports = generate_reports(ri, /*with_segmentation_report=*/true);
            spdlog::info("HTML report generated in {:.1f} s (stain images {:.1f} s)",
                         reports->total_seconds, reports->stain_seconds);
        });
        if (reports) {
            optional_stage("report:write", "the HTML report", "report.html is not written.", [&]() {
                write_report_file(out_paths.report, reports->html, "HTML report");
            });
        }
    }

    /// The summary a split run's merge, run_info.json and overview report read.
    void fill_summary(int n_cell_names) {
        if (!summary) return;
        summary->n_molecules = data.n_molecules();
        summary->n_genes = data.n_genes();
        summary->n_dims = N;
        summary->n_cells = seg.n_cells;
        summary->max_cell_label = n_cell_names;
        summary->scale = opts.segmentation.scale;
        summary->scale_std = opts.segmentation.scale_std;
        summary->n_cells_init = opts.segmentation.n_cells_init;
        summary->n_iters = seg.stability.n_iters_run > 0 ? seg.stability.n_iters_run
                                                         : opts.segmentation.iters;
    }

    /// The whole pipeline, in the order the outputs depend on.
    void run() {
        using run_control::set_stage;
        order_molecules();
        confidence_stage();
        MoleculeGraph<IdxT> adj_list = graph_stage();

        clustering_opts.method = opts.segmentation.cluster_method;
        clustering_opts.n_clusters = opts.segmentation.n_clusters;
        clustering_opts.resolution = opts.segmentation.cluster_resolution;
        clustering_opts.graph_k = opts.segmentation.cluster_graph_k;
        clustering_opts.spatial_k = opts.plotting.gene_composition_neighborhood;
        clustering_opts.n_dims = opts.segmentation.cluster_n_dims;
        clustering_opts.basis_sample_size = opts.segmentation.cluster_basis_sample_size;
        graph_clustering = clustering_opts.method == ClusterMethod::Louvain ||
                           clustering_opts.method == ClusterMethod::Leiden;

        clustering_stage(adj_list);
        // The soft assignment matrix (n_clusters x n_molecules) is only read by
        // the clustering itself; the labels and the convergence traces are what
        // the segmentation, the checkpoints and the reports use. Release it
        // before the segmentation so that it does not sit in the later stages.
        if (clustering_result) clustering_result->assignment_probs = Eigen::MatrixXf();
        release_free_heap();

        segmentation_stage(std::move(adj_list));
        spdlog::info("Segmentation complete: {} cells.", seg.n_cells);
        // Guard against the downstream HDF5 crash and partial outputs when the
        // scale does not match the coordinate units. Resuming cannot help, so
        // the checkpoint is removed.
        if (seg.n_cells == 0) {
            checkpoints.finish(/*keep=*/false);
            throw InputValidationError(
                "segmentation finished with 0 cells. This usually means "
                "--scale does not match the coordinate units (for example a "
                "scale in pixels for coordinates in um, or the reverse). Check "
                "--scale and the input units, or provide a valid prior "
                "segmentation. Stopping before writing the segmentation "
                "outputs.");
        }

        colors_stage();
        restore_input_order();
        outputs_stage();
        report_stage();
        fill_summary(n_cell_names);
        spdlog::info("Results saved to '{}' in {} style", args.output, to_string(args.output_style));
    }
};

}  // namespace

int segment_dataset(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    RunCheckpoints& checkpoints,
    int n_threads,
    const std::vector<StainImageSpec>& stain_specs,
    SegmentationSummary* summary
) {
    using run_control::set_stage;
    const bool plot = args.plot;

    set_stage("loading data");
    std::error_code input_ec;
    const auto input_bytes = std::filesystem::file_size(coordinates, input_ec);
    spdlog::info("Loading data from '{}' ({} bytes)...", coordinates,
                 input_ec ? "unknown" : std::to_string(input_bytes));
    run_control::test_fail_point("load");

    auto data = load_molecules(
        coordinates, opts.molecules, opts.prior);
    spdlog::info("Loaded {} transcripts, {} genes.", data.n_molecules(), data.n_genes());
    // A component of a split run read the whole input to load its rows:
    // release the reader's buffers before the segmentation.
    if (opts.molecules.keep_xy) release_reader_memory();

    fill_and_check_plotting_options(opts.plotting, opts.molecules.min_molecules_per_cell, data.n_genes());

    // One pass over the prior's labels: the diagnostics, the coverage check and
    // the initial cells read the same counts.
    const PriorLabelCounts prior_counts = opts.prior.type == PriorInputType::None
        ? PriorLabelCounts{} : load_prior_stage(data, opts);
    if (opts.segmentation.n_cells_init <= 0) infer_initial_cells(data, opts, prior_counts);

    if (opts.segmentation.scale <= 0) {
        // main rejects a run without both a prior and a scale, so a prior is
        // the only remaining reason: its scale estimate failed.
        spdlog::error("Scale could not be determined from the prior segmentation. "
                      "Set --scale explicitly, or check the prior file and units.");
        return 1;
    }

    spdlog::info("Using scale={:.2f}, scale_std={}", // GCOVR_EXCL_LINE: gcov artifact
                 opts.segmentation.scale, opts.segmentation.scale_std);

    // Resource estimate of the loaded data. Logged once, after the dual
    // console+file logger is in place, so it also reaches segmentation_log.log,
    // and before the expensive segmentation stages.
    {
        const ResourceEstimate estimate = estimate_for_run(
            data.n_molecules(), data.n_genes(), data.n_dims(),
            n_threads, opts.plotting.ncv_method, plot, opts.segmentation);
        spdlog::info("{}", format_estimate_summary(estimate));
        warn_if_estimate_exceeds_memory(
            estimate, "Resource check", plot,
            opts.chunks.enabled ? static_cast<double>(opts.chunks.memory_limit) : 0.0);
    }

    // The parameters are final from here on.
    save_params_toml(opts, cli_cmd, out_paths.params_dump);
    checkpoints.start(data, params_toml_string(opts, ""), n_threads);

    // One dispatch on the dimensionality and on the molecule-ID type: 32-bit
    // molecule IDs for up to 2^31 - 1 molecules (the layout, memory and speed
    // of every run that worked before) and 64-bit molecule IDs above, or with
    // BAYSOR_FORCE_WIDE_INDICES=1 (hidden test/benchmark switch). The type is a
    // template parameter of the whole pipeline, so the inner loops have no
    // per-molecule branch. See docs/resources.md#molecule-ids.
    int n_optional_failures = 0;
    auto run_with_dims = [&](auto tag, auto idx_tag) {
        constexpr int N = decltype(tag)::value;
        using IdxT = typename decltype(idx_tag)::type;
        SegmentationRun<N, IdxT> run{
            data, opts, args, out_paths, coordinates, cli_cmd, checkpoints, stain_specs,
            summary, checkpoints.resume_stage(), opts.segmentation.prior_segmentation_confidence};
        run.run();
        n_optional_failures = run.n_optional_failures;
    };
    auto run_pipeline = [&](auto idx_tag) {
        if (data.is_3d()) run_with_dims(std::integral_constant<int, 3>{}, idx_tag);
        else run_with_dims(std::integral_constant<int, 2>{}, idx_tag);
    };
    if (use_wide_molecule_ids(data.n_molecules())) run_pipeline(TypeTag<WideMoleculeIndex>{});
    else run_pipeline(TypeTag<NarrowMoleculeIndex>{});

    set_stage("finishing");
    if (n_optional_failures > 0) {
        checkpoints.finish(/*keep=*/true);
        spdlog::error("The run completed with errors: {} optional step(s) failed (see above). "
                      "The molecule table, cell stats and count matrix are complete.", n_optional_failures);
        if (checkpoints.has_checkpoint()) {
            spdlog::error("To redo the failed steps without repeating the segmentation, run: {}",
                          checkpoints.resume_command());
        }
        return kExitCompletedWithErrors;
    }
    checkpoints.finish(/*keep=*/false);
    return 0;
}

}  // namespace baysor
