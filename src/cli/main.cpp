#include <third_party/CLI11.hpp>
#include "baysor/cli/run_driver.h"
#include "baysor/data_loading/chunk_run.h"
#include "baysor/data_loading/split_run.h"
#include "baysor/processing/segmentation_run.h"
#include "baysor/utils/docs_links.h"
#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/chunk_fits.h"
#include "baysor/data_loading/chunk_ncv.h"
#include "baysor/data_loading/chunk_outputs.h"
#include "baysor/data_loading/chunk_runner.h"
#include "baysor/data_loading/chunk_stitch.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/reporting/chunk_report.h"
#include "baysor/data_loading/crop.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/atera.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/bmm_algorithm/segmentation_stage.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/processing/utils/convex_hull.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/models/cell_stats.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/reporting/color_utils.h"
#include "baysor/reporting/gene_structure.h"
#include "baysor/reporting/component_merge.h"
#include "baysor/reporting/ncv_fast.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/output_stage.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/reporting/report_image.h"
#include "baysor/reporting/reports.h"

#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/run_control.h"
#include "baysor/utils/thread_pool.h"
#include "baysor/data_loading/platform.h"
#include "baysor/utils/progress.h"
#include "baysor/processing/utils/stats.h"

#include <Eigen/Dense>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

using namespace baysor;

#include "git_commit.h"  // written at build time by cmake/git_commit.cmake


int cmd_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    RunCheckpoints& checkpoints,
    int n_threads
) {
    using run_control::set_stage;
    const bool plot = args.plot;

    // Written first, so that a failed run keeps a record of its parameters;
    // rewritten below with the effective values.
    save_params_toml(opts, cli_cmd, out_paths.params_dump);
    write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior);

    // Option checks first, then the automatic crop, then loading (with the
    // validation of the input rows), as in --dry-run and preview.
    fill_and_check_molecule_input_options(opts.molecules);
    fill_and_check_prior_input_options(opts.prior, opts.molecules.min_molecules_per_cell);
    parse_scale_std(opts.segmentation.scale_std, 1.0);  // throws on an invalid value, before loading
    const auto stain_specs = checked_stain_specs(opts.plotting, plot);

    if (!args.crop.empty()) {
        set_stage("choosing the automatic crop");
        apply_auto_crop(coordinates, args.crop, opts, /*written_to_dump=*/true);
        save_params_toml(opts, cli_cmd, out_paths.params_dump);
    }

    std::optional<TissueComponents> components;
    if (opts.components.detect) {
        set_stage("finding the tissue pieces");
        components = report_tissue_components(coordinates, opts, args.output, opts.plotting.ncv_method, args.plot,
                                              n_threads);
    }
    std::optional<ChunkPreparation> chunk_work;
    if (components && opts.chunks.enabled) {
        // prepare_chunks decides whether any piece is above the cap (itself
        // depends on the piece's initial cells per molecule, which the tables
        // pass supplies); a dataset below it runs as before.
        set_stage("planning the chunks");
        chunk_work = prepare_chunks(*components, coordinates, opts, /*need_tables=*/true);
    }
    if (chunk_work && chunk_work->needed &&
        opts.segmentation.cluster_method != ClusterMethod::None &&
        opts.segmentation.cluster_method != ClusterMethod::Mrf) {
        chunk_work->needed = false;
        chunk_work->monolith_reason = fmt::format(
            "{} clustering is not supported for a tissue piece that is cut into chunks (the "
            "shared molecule clusters of a chunked piece are fitted with the MRF method)",
            cluster_method_to_string(opts.segmentation.cluster_method));
    }
    if (chunk_work && !chunk_work->monolith_reason.empty() &&
        !fall_back_to_the_monolith(*components, chunk_work->monolith_reason)) {
        return 1;
    }

    if (!checkpoints.options().resume) {
        const bool split = components && components->det.components.size() >= 2 &&
                           !(chunk_work && chunk_work->needed);
        remove_stale_component_dirs(args.output, split ? components->det.components.size() : 0);
    }
    if (chunk_work && chunk_work->needed) {
        return run_chunked_run(coordinates, opts, args, out_paths, cli_cmd, checkpoints,
                               n_threads, stain_specs, *components, *chunk_work);
    }
    if (components && components->det.components.size() >= 2) {
        return run_split(coordinates, opts, args, out_paths, cli_cmd, checkpoints, n_threads, stain_specs,
                         *components);
    }
    return segment_dataset(coordinates, opts, args, out_paths, cli_cmd, checkpoints, n_threads, stain_specs,
                           nullptr);
}


// `baysor run --dry-run`: the same option checks and crop as a run, then the
// resource estimate from a cheap pass over the input. Writes nothing to disk.


static int dry_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    int n_threads
) {
    fill_and_check_molecule_input_options(opts.molecules);
    fill_and_check_prior_input_options(opts.prior, opts.molecules.min_molecules_per_cell);
    parse_scale_std(opts.segmentation.scale_std, 1.0);  // throws on an invalid value, before loading
    checked_stain_specs(opts.plotting, args.plot);
    if (!args.crop.empty()) {
        apply_auto_crop(coordinates, args.crop, opts);
    }
    // With the tissue-piece detection on, its density grid comes from the
    // same pass as the molecule and gene counts.
    DatasetSummary summary;
    std::optional<ComponentDetection> components;
    ChunkGrid plan_grid;
    if (opts.components.detect) {
        const ComponentParams params = component_params(opts.components);
        FineGrid fine;
        const DensityGrid grid = scan_density_grid(
            coordinates, opts.molecules, params, &summary, params.mask ? &fine : nullptr);
        components = detect_components(grid, params.mask ? &fine : nullptr, params);
        if (opts.chunks.enabled) {
            plan_grid = chunk_grid_from_detection(components->grid, fine, *components);
        }
    } else {
        summary = summarize_dataset(coordinates, opts.molecules);
    }
    const int n_dims = summary.has_z ? 3 : 2;
    const bool split = components && components->components.size() >= 2;
    if (split) {
        // A split run's peak is that of its largest component (component 1,
        // the one with the most molecules); its time is the sum over the
        // components.
        double cpu = 0, wall = 0;
        for (const auto& c : components->components) {
            const ResourceEstimate e = estimate_for_run(c.n_molecules, summary.n_genes, n_dims, n_threads,
                                                        opts.plotting.ncv_method, args.plot, opts.segmentation);
            cpu += e.cpu_seconds;
            wall += e.wall_seconds;
        }
        const auto& largest = components->components.front();
        std::cout << "The dataset has " << components->components.size() << " tissue pieces (components, "
                  << format_count(summary.n_molecules) << " molecules): `baysor run` segments them one at a "
                  << "time, each on its own (--no-components: one run).\nThe estimate below is for the "
                  << "largest component (component " << largest.id << ", " << format_count(largest.n_molecules)
                  << " molecules), which sets the peak memory. The whole run takes about the sum over the "
                  << "components: CPU " << format_duration(cpu) << ", wall " << format_duration(wall)
                  << " at " << n_threads << " thread" << (n_threads == 1 ? "" : "s") << ".\n\n";
    }
    const ResourceEstimate estimate = estimate_for_run(
        split ? components->components.front().n_molecules : summary.n_molecules, summary.n_genes, n_dims,
        n_threads, opts.plotting.ncv_method, args.plot, opts.segmentation);
    // A run that will be chunked gets its verdict from the chunk plan below:
    // the monolith peak (and its "crop" advice) says nothing about it.
    const bool chunk_plan_attempt = components && opts.chunks.enabled;
    std::cout << format_estimate_report(estimate, /*verdict=*/!chunk_plan_attempt);
    const MemoryBudget budget = query_memory_budget();
    if (components) {
        const ComponentPeaks peaks = component_peaks(*components, summary, n_threads,
                                                     opts.plotting.ncv_method, args.plot, opts.segmentation);
        std::cout << "\n";
        for (const auto& line : format_component_table(*components, peaks)) std::cout << line << "\n";
        for (const auto& m : component_messages(*components, peaks,
                                                budget.known ? budget.available_bytes : -1.0)) {
            if (m.warning) spdlog::warn("{}", m.text); else std::cout << m.text << "\n";
        }
    }
    if (chunk_plan_attempt) {
        try {
            TissueComponents tissue;
            tissue.det = *components;
            tissue.peaks = component_peaks(*components, summary, n_threads,
                                           opts.plotting.ncv_method, args.plot, opts.segmentation);
            tissue.plan_grid = plan_grid;
            tissue.n_dims = n_dims;
            tissue.n_genes = summary.n_genes;
            const ChunkPreparation chunks = prepare_chunks(
                tissue, coordinates, opts, /*need_tables=*/false, /*log_table=*/false);
            if (chunks.needed) {
                std::cout << "\nChunk plan (dry run, written nowhere): "
                          << chunk_summary(chunks.plan) << "\n";
                const std::string prior_line = chunk_prior_cells_summary(chunks.plan);
                if (!prior_line.empty()) std::cout << prior_line << "\n";
                for (const auto& line : format_chunk_table(chunks.plan)) std::cout << line << "\n";
                for (const auto& line : format_chunk_em_residency(
                         chunks.plan, opts.segmentation.n_clusters, opts.chunks.memory_limit))
                    std::cout << line << "\n";
                {
                    std::int64_t piece_cells = 0;
                    for (const auto& c : chunks.plan.chunks) piece_cells += c.predicted_cells_init;
                    const std::int64_t core = chunks.plan.chunked_molecules();
                    const std::int64_t stride = report_sample_stride_for(
                        static_cast<double>(opts.chunks.memory_limit), core, piece_cells,
                        summary.n_genes);
                    const std::int64_t sample = (core + stride - 1) / stride;
                    std::cout << chunk_piece_wide_summary(core, piece_cells, sample,
                                                          summary.n_genes)
                              << "\n";
                }
                // Every scratch file a chunked run writes: the same estimate
                // the store's free-space check uses.
                const std::int64_t scratch = estimated_scratch_bytes(
                    chunks.plan, store_record_bytes(coordinates, opts, summary.has_z),
                    opts.segmentation.expected_counts);
                const double chunk_peak = static_cast<double>(chunks.plan.chunks.empty() ? 0
                    : std::max_element(chunks.plan.chunks.begin(), chunks.plan.chunks.end(),
                          [](const ChunkInfo& a, const ChunkInfo& b) {
                              return a.predicted_peak_bytes < b.predicted_peak_bytes;
                          })->predicted_peak_bytes);
                std::cout << "Chunk scratch: about " << format_bytes(static_cast<double>(scratch))
                          << " for " << chunks.plan.chunks.size() << " chunk file(s): the .mol "
                             "store with its gene side file, the phase-1 .nbr, .mgraph and the "
                             "fits' .nzg/.mrfg caches, the segmentation's .seg files and the "
                             "finalisation's cells and polygon streams; "
                             "the largest chunk is predicted to peak at "
                          << format_bytes(chunk_peak) << ".\n"
                          << "A run above the chunk cap writes the store under "
                             "--chunk-scratch, fits the shared parameters from all chunks, "
                             "segments every chunk with them, stitches the pieces into the "
                             "merged outputs and report, and removes the scratch unless "
                             "--keep-scratch.\n";
                if (opts.plotting.ncv_method == "fast") {
                    std::cout << "NCV colours of the chunked pieces: fast (one set of gene "
                                 "vectors and gene coordinates per piece, T calibrated over the "
                                 "chunks' graphs, the averaging per chunk and one Lab map for the "
                                 "whole piece).\n";
                } else if (opts.plotting.ncv_method == "full") {
                    std::cout << "NCV colours of the chunked pieces: full (one NCV model per "
                                 "piece, projected by every chunk).\n";
                }
                std::cout << format_estimate_verdict(estimate.peak_rss_bytes, chunk_peak, 0.0, budget);
            } else {
                // The plan decided against chunking after all: the run's own
                // verdict is the monolith's, against the limit as well.
                std::cout << format_estimate_verdict(
                    estimate.peak_rss_bytes, -1.0,
                    static_cast<double>(opts.chunks.memory_limit), budget);
            }
        } catch (const std::exception& e) {
            std::cerr << "warning: the chunk plan is not available: " << e.what() << "\n";
            std::cout << format_estimate_verdict(
                estimate.peak_rss_bytes, -1.0,
                static_cast<double>(opts.chunks.memory_limit), budget);
        }
    }
    return 0;
}

// Output directory, log file, signals and checkpoints of `baysor run`, then cmd_run.
static int run_command(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const CheckpointOptions& checkpoint_opts,
    const std::string& cli_cmd,
    const std::string& resume_cmd,
    int n_threads
) {
    // Output directory and log file first: every message of the run, and any
    // error, reaches the log.
    const auto out_paths = get_output_paths(args.output, args.output_style, args.count_matrix_format);
    {
        std::error_code ec;
        std::filesystem::create_directories(args.output, ec);
        if (ec) {
            spdlog::error("Could not create output directory '{}': {}", args.output, ec.message());
            return 1;
        }
    }
    // Set up dual logger: console + log file (matches Julia's setup_logger).
    // A resumed run appends to the log of the interrupted one.
    std::shared_ptr<spdlog::sinks::basic_file_sink_mt> file_sink;
    try {
        // The console sink is wrapped so that log messages do not garble the
        // interactive progress bar on stderr.
        auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
        // Info and below on stdout, warnings and errors on stderr only (see
        // max_level_sink: otherwise every error is printed twice on a
        // terminal); pipelines that keep stderr see the reason, the log file
        // keeps every message once.
        auto guarded_console = progress::max_level_sink(progress::guard_sink(console_sink),
                                                        spdlog::level::info);
        auto stderr_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        auto guarded_stderr = progress::guard_sink(stderr_sink);
        guarded_stderr->set_level(spdlog::level::warn);
        file_sink         = std::make_shared<spdlog::sinks::basic_file_sink_mt>(
                                out_paths.log_file, /*truncate=*/!checkpoint_opts.resume);
        auto logger = std::make_shared<spdlog::logger>(
                          "baysor", spdlog::sinks_init_list{guarded_console, guarded_stderr, file_sink});
        const auto level = resolve_log_level();
        logger->set_level(level);
        logger->flush_on(level);
        spdlog::set_default_logger(logger);
    } catch (const spdlog::spdlog_ex& e) {
        spdlog::error("Cannot write the log file '{}': {}", out_paths.log_file, e.what());
        return 1;
    }

    // Before any other thread starts: the threads inherit the signal mask.
    run_control::install_signal_handling();
    if (checkpoint_opts.resume) spdlog::info("==================== resumed run ====================");
    spdlog::info("Baysor {} (git {}): {}", BAYSOR_VERSION, BAYSOR_GIT_COMMIT, cli_cmd);
    start_thread_pool(n_threads, opts.threads);
    for (const auto& note : args.notes) spdlog::info("{}", note);

    RunCheckpoints checkpoints(checkpoint_opts, resume_cmd, BAYSOR_VERSION);
    auto log_hint = [&]() {
        checkpoints.sync();
        const std::string hint = checkpoints.resume_hint();
        const std::string note = run_control::exit_note();  // a chunked run keeps no checkpoint
        if (!hint.empty()) spdlog::error("{}", hint);
        else if (!note.empty() && !g_split_resume_hint_logged) spdlog::error("{}", note);
    };
    try {
        return cmd_run(coordinates, opts, args, out_paths, cli_cmd, checkpoints, n_threads);
    } catch (const RunInterrupted& e) {
        checkpoints.sync();
        spdlog::error("Interrupted by {} during {}.", run_control::signal_name(e.signal), run_control::stage());
        if (checkpoints.has_checkpoint()) {
            log_hint();
        } else if (!g_split_resume_hint_logged) {
            const std::string note = run_control::exit_note();
            spdlog::error("{}", note.empty()
                ? "No checkpoint was written: the run has to start from the beginning."
                : note);
        }
        return e.exit_code();
    } catch (const CheckpointMismatch& e) {
        spdlog::error("{}", e.what());
        return 1;
    } catch (const InputValidationError& e) {
        // Errors of the inputs go to stderr, so that pipelines that keep stderr
        // see the cause, and to the log; no checkpoint exists (validation runs
        // before the first one, and a run with 0 cells removes it), so there
        // is no resume hint.
        checkpoints.sync();
        std::cerr << "Error: " << e.what() << "\n";
        spdlog::logger("baysor", file_sink).error("{}", e.what());
        return 1;
    } catch (const std::bad_alloc&) {
        spdlog::error("Out of memory during {}.", run_control::stage());
        log_hint();
        return 1;
    } catch (const CheckpointFormatError& e) {
        // A corrupted payload of the resumed checkpoint: no resume hint.
        spdlog::error("{}", checkpoints.refuse(std::string(e.what()) + ".").what());
        return 1;
    } catch (const std::exception& e) {
        spdlog::error("Error during {}: {}", run_control::stage(), e.what());
        log_hint();
        return 1;
    }
}

// ============================================================================
// Subcommand: preview
// ============================================================================

// D-14: the gene-structure scatter labels every gene. Above this many genes
// the O(G^2) embedding and the unreadable SVG are skipped in preview.
constexpr int kGeneStructureScatterMaxGenes = 2000;

int cmd_preview(
    const std::string& coordinates,
    RunOptions& opts,
    const std::string& output,
    const std::string& cli_cmd,
    const std::string& crop
) {
    fill_and_check_molecule_input_options(opts.molecules);
    const auto stain_specs = checked_stain_specs(opts.plotting, true);
    if (!crop.empty()) {
        apply_auto_crop(coordinates, crop, opts);
    }

    spdlog::info("Loading data from '{}'...", coordinates);

    auto data = load_molecules(coordinates, opts.molecules);
    spdlog::info("Loaded {} transcripts, {} genes.", data.n_molecules(), data.n_genes());

    fill_and_check_plotting_options(opts.plotting, opts.molecules.min_molecules_per_cell, data.n_genes());

    // Confidence estimation — done once; reuse knn, adj_list, and noise_result
    // everywhere below instead of recomputing them.
    spdlog::info("Estimating noise level...");
    const int nn_id = opts.molecules.confidence_nn_id;

    auto pos = data.position_matrix();

    // Same molecule-ID dispatch as `baysor run`: the graph and the gene
    // structure embedding store molecule IDs.
    std::optional<NoiseFitResult> noise_result;
    GeneStructureEmbedding gene_structure;
    std::vector<std::string> gene_colors;
    std::vector<double> edge_lengths_out;
    auto preview_with_ids = [&](auto idx_tag) {
        using IdxT = typename decltype(idx_tag)::type;
        std::vector<double> edge_lengths = knn_kth_distances<IdxT>(pos, nn_id + 1, nn_id);

        auto adj_list    = build_molecule_graph_compact<IdxT>(data, false);
        noise_result = fit_noise_probabilities<IdxT>(edge_lengths, adj_list, nullptr, 100, 0.005, true);

        data.confidence = std::move(noise_result->signal_probs);

        spdlog::info("Done. Noise estimation complete.");

        // Gene composition colors
        int ncv_spatial_k = opts.plotting.gene_composition_neighborhood;
        if (opts.plotting.ncv_method == "fast") {
            spdlog::info("Estimating local colors...");
            // The preview's own molecule graph (unfiltered).
            gene_colors = fast_ncv_colors<IdxT>(data, std::move(pos), ncv_spatial_k, nullptr, &adj_list);
            spdlog::info("Done.");
        } else if (opts.plotting.ncv_method == "full") {
            spdlog::info("Estimating local colors...");
            NcvFullOptions full_opts;
            full_opts.graph_k = opts.segmentation.cluster_graph_k;
            gene_colors = ncv_full_colors(pos, data.gene, data.n_genes(), data.confidence,
                                          ncv_spatial_k, full_opts);
            spdlog::info("Done.");
        }

        // Gene structure embedding (reuses adj_list already built above)
        if (data.n_genes() <= kGeneStructureScatterMaxGenes) {
            spdlog::info("Estimating gene structure...");
            gene_structure = estimate_gene_structure_embedding<IdxT>(
                data.gene, data.gene_names, data.confidence, adj_list);
            spdlog::info("Done.");
        } else {
            spdlog::info("Skipping the gene-structure scatter: {} genes is above the {} genes "
                         "the scatter can label.", data.n_genes(), kGeneStructureScatterMaxGenes);
        }

        edge_lengths_out = std::move(edge_lengths);
    };
    if (use_wide_molecule_ids(data.n_molecules())) {
        preview_with_ids(TypeTag<WideMoleculeIndex>{});
    } else {
        preview_with_ids(TypeTag<NarrowMoleculeIndex>{});
    }
    const std::vector<double>& edge_lengths = edge_lengths_out;

    // Generate HTML report
    spdlog::info("Generating HTML report...");
    ReportInputs ri;
    ri.data = &data;
    ri.ncv_color = &gene_colors;
    ri.edge_lengths = &edge_lengths;
    ri.noise = &*noise_result;
    ri.confidence_nn_id = nn_id;
    ri.gene_structure = &gene_structure;
    ri.input_path = coordinates;
    ri.command = cli_cmd;
    ri.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
    ri.stains = stain_specs;
    const auto reports = generate_reports(ri, /*with_segmentation_report=*/false);
    spdlog::info("HTML report generated in {:.1f} s (stain images {:.1f} s)",
                 reports.total_seconds, reports.stain_seconds);

    write_text_file_atomically(output, reports.html);
    spdlog::info("Preview saved to '{}'", output);
    return 0;
}

// ============================================================================
// Subcommand: segfree
// ============================================================================

int cmd_segfree(
    const std::string& coordinates,
    RunOptions& opts,
    int k_neighbors,
    const std::string& output
) {
    spdlog::info("Loading data from '{}'...", coordinates);

    fill_and_check_molecule_input_options(opts.molecules);

    // segfree builds a genes x molecules matrix with 32-bit sparse indices:
    // check the molecule count on the cheap scan, before the molecule table is
    // loaded (a whole slide would otherwise spend the load peak first).
    {
        const DatasetSummary summary = summarize_dataset(coordinates, opts.molecules);
        if (summary.n_molecules > kMaxNarrowMolecules) {
            throw InputValidationError(
                "baysor segfree builds a genes x molecules neighbourhood count matrix "
                "with 32-bit sparse indices, so it supports at most " +
                std::to_string(kMaxNarrowMolecules) + " molecules; this input has " +
                std::to_string(summary.n_molecules) +
                " molecules. Use `baysor run` (its colour step does not build this "
                "matrix) or split the slide into spatial subsets. See " +
                docs_url("resources") + ".");
        }
    }

    auto data = load_molecules(coordinates, opts.molecules);
    spdlog::info("Loaded {} transcripts, {} genes.", data.n_molecules(), data.n_genes());

    if (k_neighbors <= 0) {
        k_neighbors = default_param_value(
            "composition_neighborhood", opts.molecules.min_molecules_per_cell, -1, data.n_genes());
    }
    spdlog::info("Using k={} neighbors for NCV composition.", k_neighbors);

    // Neighborhood count matrix: n_genes × n_mols sparse
    spdlog::info("Estimating neighborhoods...");
    auto pos = data.position_matrix();
    auto neighb_cm = neighborhood_count_matrix(pos, data.gene, k_neighbors, data.n_genes());

    // Log-transform (matching Julia and preview pipeline)
    for (int k = 0; k < neighb_cm.outerSize(); ++k) {
        for (Eigen::SparseMatrix<float>::InnerIterator it(neighb_cm, k); it; ++it) {
            it.valueRef() = ncv_log_transform(it.value());
        }
    }

    // Per-molecule confidence (noise model)
    spdlog::info("Estimating molecule confidences...");
    append_confidence<NarrowMoleculeIndex>(data, opts.molecules.confidence_nn_id);

    // Gene vectors via randomized indexing, then UMAP color embedding
    spdlog::info("Estimating gene colors...");
    auto mol_vecs = estimate_gene_vectors(neighb_cm, 20, /*per_molecule=*/true);
    auto gene_colors = ncv_colors_of_vectors(mol_vecs, data.confidence);

    // Cell/NCV names: "V{i}" (1-based), matching Julia's get_cell_name(:ncv)
    const std::int64_t n = data.n_molecules();
    std::vector<std::string> ncv_names(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        ncv_names[static_cast<std::size_t>(i)] = "V" + std::to_string(i + 1);
    }

    // Save Loom file.
    // Julia stores neighb_cm transposed: n_mols × n_genes (rows = cells, cols = genes).
    spdlog::info("Saving results to '{}'...", output);
    Eigen::SparseMatrix<float> ncv_mat = neighb_cm.transpose();

    LoomColAttrs col_attrs;
    col_attrs["ncv_color"]  = gene_colors;  // vector<string>
    col_attrs["confidence"] = std::vector<double>(data.confidence.begin(),
                                                   data.confidence.end());

    save_matrix_to_loom(ncv_mat, data.gene_names, ncv_names, output, col_attrs);

    spdlog::info("Done.");
    return 0;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
    // Default logger before `run` installs its file logger: warnings and errors
    // also go to stderr, so config errors and the preview/segfree messages reach
    // pipelines that keep stderr.
    {
        auto console = progress::max_level_sink(std::make_shared<spdlog::sinks::stdout_color_sink_mt>(),
                                                spdlog::level::info);
        auto errors = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        errors->set_level(spdlog::level::warn);
        auto logger = std::make_shared<spdlog::logger>(
            "baysor", spdlog::sinks_init_list{console, errors});
        logger->set_level(spdlog::level::info);
        logger->flush_on(spdlog::level::info);
        spdlog::set_default_logger(logger);
    }

    CLI::App app{"Baysor — Bayesian cell segmentation of spatial transcriptomics data"};
    app.set_version_flag("--version", std::string("baysor ") + BAYSOR_VERSION,
                         "Print the Baysor version and exit");
    app.require_subcommand(1);

    // Pre-scan argv for -c/--config so we can load config before CLI11 registers
    // option defaults. This way config values serve as defaults and explicit CLI
    // flags override them (proper config-then-CLI precedence).
    std::string config_path;
    // Platform flags (--xenium/--merscope/--cosmx/--atera PATH) are pre-scanned
    // too: the preset is the lowest layer, under the config and the explicit
    // flags.
    std::vector<std::pair<Platform, std::string>> platform_args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        // CLI11 accepts the separate, the attached (`-cFILE`) and the `=`
        // (`--config=FILE`) form: all three must load the file here.
        if ((arg == "-c" || arg == "--config") && i + 1 < argc) {
            config_path = argv[i + 1];
        } else if (arg.rfind("--config=", 0) == 0) {
            config_path = arg.substr(sizeof("--config=") - 1);
        } else if (arg.rfind("-c", 0) == 0 && arg.size() > 2) {
            config_path = arg.substr(2);
        }
        for (Platform platform : {Platform::Xenium, Platform::Merscope, Platform::Cosmx, Platform::Atera}) {
            const std::string flag = platform_flag(platform);
            if (arg == flag && i + 1 < argc) {
                platform_args.emplace_back(platform, argv[i + 1]);
            } else if (arg.rfind(flag + "=", 0) == 0) {
                platform_args.emplace_back(platform, arg.substr(flag.size() + 1));
            }
        }
    }
    // Two platform flags, or one twice: CLI11 reports the conflict below.
    const bool has_platform = !platform_args.empty();
    PlatformPreset preset;

    RunOptions opts;
    if (platform_args.size() == 1) {
        try {
            preset = detect_platform_bundle(platform_args.front().first, platform_args.front().second);
        } catch (const std::exception& e) {
            spdlog::error("{}", e.what());
            return 1;
        }
        apply_platform_preset(preset, opts);
    }
    if (!config_path.empty()) {
        try {
            opts = load_config(config_path, opts);
            spdlog::info("Loaded config from '{}'", config_path);
        } catch (const std::exception& e) {
            spdlog::error("Failed to load config '{}': {}", config_path, e.what());
            return 1;
        }
    }

    // Subcommands print a bare version string: Sopa feeds it directly to
    // packaging.version.Version.
    auto add_subcommand = [&app](const std::string& name, const std::string& description) {
        auto* sub = app.add_subcommand(name, description);
        sub->set_version_flag("--version", BAYSOR_VERSION, "Print the Baysor version and exit");
        return sub;
    };
    auto add_threads_option = [&opts](CLI::App* sub) {
        sub->add_option("-t,--threads", opts.threads,
            "Number of worker threads (default: OMP_NUM_THREADS, "
            "then the number of physical CPU cores)");
    };
    // --xenium/--merscope/--cosmx/--atera PATH. The coordinate scales are
    // config keys only (`[molecules] coordinate_scale`, `z_coordinate_scale`):
    // the presets set them and a config file overrides them.
    std::string platform_path_arg;  // the value is used through the pre-scan
    auto add_platform_options = [&](CLI::App* sub) {
        auto* xenium = sub->add_option("--xenium", platform_path_arg,
            "Xenium output bundle (directory with experiment.xenium, or its transcripts file): "
            "sets the columns, filters (qv >= 20, control probes) and the vendor cells as the prior. "
            "Replaces the coordinates argument");
        auto* merscope = sub->add_option("--merscope", platform_path_arg,
            "MERSCOPE region directory (with detected_transcripts.csv) or its transcript file: "
            "sets the columns, filters and the vendor cells as the prior. "
            "Replaces the coordinates argument");
        auto* cosmx = sub->add_option("--cosmx", platform_path_arg,
            "CosMx flat-file directory or *_tx_file.csv(.gz): sets the columns, pixel size, "
            "filters and the vendor cells as the prior. Replaces the coordinates argument");
        auto* atera = sub->add_option("--atera", platform_path_arg,
            "10x Atera bundle directory, experiment.spatial or transcripts.zarr.zip: native zarr input, "
            "10x-compatible transcript IDs, gene_category control filtering and packed cell_id prior. "
            "Replaces the coordinates argument");
        for (auto* a : {xenium, merscope, cosmx, atera})
            for (auto* b : {xenium, merscope, cosmx, atera}) if (a != b) a->excludes(b);
    };

    // Stain images for the HTML reports (run --plot, preview).
    std::vector<std::string> image_args;
    std::string image_origin;
    auto add_image_options = [&](CLI::App* sub) {
        sub->add_option("--image", image_args,
            "Stain image for the HTML reports as NAME=PATH (TIFF; multi-page stacks are max-projected). "
            "Repeat for several images")
            ->expected(1)
            ->multi_option_policy(CLI::MultiOptionPolicy::TakeAll);
        sub->add_option("--image-pixel-size", opts.plotting.image_pixel_size,
            "Image pixel size in micrometres (required with --image)");
        sub->add_option("--image-origin", image_origin,
            "Molecule coordinates X,Y of the image corner (pixel 0,0), micrometres (default: 0,0)");
    };
    // Images come only from --image (there is no [plotting.images] config
    // section); --image-origin overrides their origin.
    auto apply_image_cli = [&]() {
        try {
            for (const auto& a : image_args) opts.plotting.images.push_back(parse_image_arg(a));
            if (!image_origin.empty()) {
                std::tie(opts.plotting.image_origin_x, opts.plotting.image_origin_y) = parse_image_origin(image_origin);
            }
        } catch (const std::exception& e) {
            spdlog::error("{}", e.what());
            return false;
        }
        return true;
    };

    // --ncv-method of run and preview (the value overrides [plotting] ncv_method).
    auto add_ncv_method_option = [&](CLI::App* sub) {
        return sub->add_option("--ncv-method", opts.plotting.ncv_method,
            "NCV colours: fast (gene colours averaged over the molecule graph), full "
            "(per-molecule NCVs and a molecule UMAP) or no (no colours) (default: fast)")
            ->check([](const std::string& value) {
                try {
                    check_ncv_method(value);
                    return std::string();
                } catch (const std::exception& e) {
                    return std::string(e.what());
                }
            });
    };

    // The molecule-input options of run, preview and segfree: one block with
    // the same names, texts and defaults. `crop` is the `--crop` variable of a
    // subcommand that has the option (nullptr for segfree); `crop_to_dump` adds
    // the note that `run` records the chosen window in the params dump.
    auto add_molecule_input_options = [&](CLI::App* sub, std::string* crop, bool crop_to_dump) {
        sub->add_option("-c,--config", config_path,
            "TOML file with configuration");
        sub->add_option("-x,--x-column", opts.molecules.x_col,
            "Name of x column (default: x)");
        sub->add_option("-y,--y-column", opts.molecules.y_col,
            "Name of y column (default: y)");
        sub->add_option("-z,--z-column", opts.molecules.z_col,
            "Name of z column (default: z)");
        sub->add_option("-g,--gene-column", opts.molecules.gene_col,
            "Name of gene column (default: gene)");
        sub->add_option("--qv-column", opts.molecules.qv_col,
            "Name of quality-value column used by --min-qv (default: qv)");
        sub->add_option("-m,--min-molecules-per-cell", opts.molecules.min_molecules_per_cell,
            "Minimal number of molecules for a cell to be considered as real");
        sub->add_option("--min-qv", opts.molecules.min_qv,
            "Drop molecules with qv below this threshold during input loading");
        sub->add_option("--x-min", opts.molecules.x_min,
            "Minimum x coordinate to keep during input loading");
        sub->add_option("--x-max", opts.molecules.x_max,
            "Maximum x coordinate to keep during input loading");
        sub->add_option("--y-min", opts.molecules.y_min,
            "Minimum y coordinate to keep during input loading");
        sub->add_option("--y-max", opts.molecules.y_max,
            "Maximum y coordinate to keep during input loading");
        sub->add_option("--z-min", opts.molecules.z_min,
            "Minimum z coordinate to keep during input loading");
        sub->add_option("--z-max", opts.molecules.z_max,
            "Maximum z coordinate to keep during input loading");
        if (crop) {
            sub->add_option("--crop", *crop, crop_to_dump
                ? "Pick a representative window automatically: 'auto' or 'auto:N' "
                  "(N target molecules, default 150000). Writes the chosen bounds into the "
                  "params dump; combine with --x-min/... to crop inside a region"
                : "Pick a representative window automatically: 'auto' or 'auto:N' "
                  "(N target molecules, default 150000)")
                ->check(checked_value([](const std::string& spec) { parse_crop_spec(spec); }));
        }
        sub->add_flag("--force-2d", opts.molecules.force_2d,
            "Ignore z-column in the data");
        sub->add_flag("--ignore-input-errors", opts.molecules.ignore_input_errors,
            "Drop invalid input rows and continue with a warning instead of stopping");
    };

    // ---- run ----
    auto* run = add_subcommand("run", "Run cell segmentation");

    std::string run_coordinates, run_prior_seg;
    std::string run_output = "segmentation";
    std::string run_output_style = "legacy";
    std::string run_polygon_format = "FeatureCollection";
    std::string run_count_format = "loom";
    bool run_no_expected_counts = false;
    std::string run_cluster_method = cluster_method_to_string(opts.segmentation.cluster_method);
    bool run_plot = false;
    bool run_skip_ncv_color = false;
    bool run_dry_run = false;
    bool run_no_components = false;
    bool run_no_component_mask = false;
    bool run_no_chunks = false;
    bool run_no_chunk_prior_cells = false;
    bool run_keep_scratch = false;
    bool run_chunks_force = false;
    std::string run_chunk_scratch;
    std::string run_memory_limit;
    std::string run_crop;

    run->add_option("coordinates", run_coordinates,
        "CSV/Parquet molecule table, or a Xenium experiment.xenium manifest. "
        "With --xenium/--merscope/--cosmx/--atera, the only positional argument is the prior "
        "segmentation ('none' for no prior)")
        ->required(!has_platform);
    run->add_option("prior_segmentation", run_prior_seg,
        "Prior segmentation as image mask, boundary CSV/Parquet, or ':column_name' in the coordinates file");
    add_platform_options(run);
    add_molecule_input_options(run, &run_crop, /*crop_to_dump=*/true);
    run->add_option("-s,--scale", opts.segmentation.scale,
        "Approximate cell radius. Sets estimate-scale-from-centers to false");
    run->add_option("--scale-std", opts.segmentation.scale_std,
        "Std of scale across cells. Number or 'N%' relative to scale (default: 25%)");
    run->add_option("--cluster-method", run_cluster_method,
        "Molecule clustering prior: mrf, louvain, leiden, or none (default: mrf; legacy alias: ica_mrf)")
        ->check(checked_value([](const std::string& value) { parse_cluster_method(value); }));
    run->add_option("--n-clusters", opts.segmentation.n_clusters,
        "Target number of molecule clusters / major cell types (exact for mrf; merged target for louvain/leiden; default: 4 for mrf, 10 for louvain/leiden)");
    run->add_option("--cluster-resolution", opts.segmentation.cluster_resolution,
        "Advanced overclustering resolution for cluster-method=louvain or leiden (default: 1.0)");
    run->add_option("--cluster-graph-k", opts.segmentation.cluster_graph_k,
        "Number of NCV nearest neighbors used for graph clustering and NCV UMAPs (default: 15)");
    run->add_option("--cluster-n-dims", opts.segmentation.cluster_n_dims,
        "Number of NCV dimensions used by cluster-method=louvain or leiden (default: 20)");
    run->add_option("--cluster-basis-sample-size", opts.segmentation.cluster_basis_sample_size,
        "Maximum number of basis anchors used by cluster-method=louvain or leiden (default: 100000)");
    run->add_option("--prior-segmentation-confidence", opts.segmentation.prior_segmentation_confidence,
        "Confidence of prior segmentation results, in [0,1] (default: 0.2)");
    run->add_option("--min-molecules-per-gene", opts.molecules.min_molecules_per_gene,
        "Minimal number of molecules per gene (default: 1)");
    run->add_option("--exclude-genes", opts.molecules.exclude_genes,
        "Comma-separated list of genes or patterns to exclude (e.g. 'Blank*,MALAT1')");
    run->add_flag("--no-components", run_no_components,
        "Do not look for disconnected tissue pieces: segment the whole dataset in one run "
        "(no components.png / components.json)");
    run->add_flag("--no-component-mask", run_no_component_mask,
        "Do not remove the sparse molecules of ambient RNA from the tissue map before the "
        "pieces are linked (the mask is on by default)");
    run->add_option("--component-gap", opts.components.gap,
        "Tissue pieces closer than this (coordinate units, default 150) are one component");
    run->add_flag("--no-chunks", run_no_chunks,
        "Do not plan chunks inside a tissue piece: segment a piece above the chunk size in one "
        "run (needs its whole memory)");
    run->add_option("--memory-limit", run_memory_limit,
        "Memory limit of one chunk (default 6G, a fixed plan for a 16 GB machine): a chunk's "
        "core + halo is predicted to run within it in every per-chunk stage, and the chunk "
        "cap is derived from it; the run warns when the machine has less memory available")
        ->check(checked_value([](const std::string& value) {
            parse_memory_size(value, "--memory-limit");
        }));
    run->add_option("--chunk-size", opts.chunks.molecules,
        "Molecules in a chunk core, the hard core cap: a tissue piece above it is cut into "
        "chunks whose cores and halos are written to a scratch store (default: derived from "
        "--memory-limit)");
    run->add_option("--chunk-target", opts.chunks.target,
        "Target size of a chunk core as a fraction of the memory limit's core cap (default "
        "0.9): the plan aims below the cap so the seams can move mass up to the cap; 1 "
        "targets the cap itself");
    run->add_option("--chunk-scratch", run_chunk_scratch,
        "Scratch directory of the chunk store (default: <output>/chunks)");
    run->add_flag("--keep-scratch", run_keep_scratch,
        "Keep the chunk store after a run that no longer needs it");
    run->add_option("--chunk-halo", opts.chunks.halo,
        "Halo of a chunk in coordinate units (default: 6 x scale)");
    run->add_flag("--no-chunk-prior-cells", run_no_chunk_prior_cells,
        "Do not snap whole prior cells into one chunk: a cell may be cut by the geometric "
        "seams (the default keeps every eligible prior cell whole)");
    run->add_flag("--chunks-force", run_chunks_force,
        "Developer option: plan one chunk per tissue piece whatever --chunk-size says, so the "
        "chunk machinery runs on a single block (it must reproduce the monolith's parameters)");
    run->add_flag("--dry-run", run_dry_run,
        "Predict peak memory and CPU/wall time for these inputs, then exit "
        "without segmenting");
    run->add_option("-o,--output", run_output,
        "Output directory (default: segmentation)");
    run->add_option("--output-style", run_output_style,
        "Output bundle style: legacy or parquet (default: legacy)")
        ->check(checked_value([](const std::string& value) { parse_output_style(value); }));
    run->add_option("--polygon-format", run_polygon_format,
        "Polygon output format: FeatureCollection, GeometryCollection, "
        "GeometryCollectionLegacy, or none (default: FeatureCollection). "
        "GeometryCollectionLegacy writes integer cell ids for Xenium Ranger 3.x; "
        "FeatureCollection is read by Xenium Ranger 4.0+")
        ->transform(CLI::CheckedTransformer(
            std::map<std::string, std::string>{
                {"featurecollection", "FeatureCollection"},
                {"geometrycollection", "GeometryCollection"},
                {"geometrycollectionlegacy", "GeometryCollectionLegacy"},
                {"none", "none"}},
            CLI::ignore_case));
    run->add_option("--count-matrix-format", run_count_format,
        "Count matrix format: loom or tsv (default: loom)")
        ->transform(CLI::CheckedTransformer(std::map<std::string, std::string>{{"loom", "loom"}, {"tsv", "tsv"}},
                                            CLI::ignore_case));
    run->add_flag("-p,--plot", run_plot,
        "Write the offline HTML report report.html (statistics, dataset and QC tabs)");
    run->add_flag("--no-expected-counts", run_no_expected_counts,
        "Do not write the expected-count matrix (Loom layer `expected`, "
        "feature_matrix_expected.h5 or segmentation_counts_expected.tsv)");
    auto* run_ncv_method_opt = add_ncv_method_option(run);
    run->add_flag("--skip-ncv-color", run_skip_ncv_color,
        "Same as --ncv-method no: no NCV colours");
    run->add_option_function<std::string>("--iters",
        [&opts](const std::string& v) { parse_iters_spec(v, opts.segmentation); },
        "Segmentation iterations: 'auto' (default) stops at a plateau, capped at 500; "
        "'auto:N' sets cap N; a number N runs exactly N iterations "
        "(--iters 500 reproduces the previous default)")
        ->type_name("N|auto[:N]")
        ->check([](const std::string& v) {
            try {
                SegmentationOptions probe;
                parse_iters_spec(v, probe);
                return std::string();
            } catch (const std::exception& e) {
                return std::string(e.what());
            }
        });
    run->add_option("--n-cells-init", opts.segmentation.n_cells_init,
        "Initial number of cells (default: auto)");
    auto* unassigned_label_opt = run->add_option("--unassigned-prior-label", opts.prior.unassigned_label,
        "Label for unassigned cells in prior segmentation (default: 0)");
    auto* prior_fov_opt = run->add_option("--prior-fov-column", opts.prior.fov_column,
        "Column that makes the ids of a ':column' prior unique: cell ids numbered within "
        "each field of view (CosMx cell_ID) become '<fov>_<id>'");
    add_threads_option(run);
    add_image_options(run);

    bool run_resume = false;
    bool run_no_checkpoints = false;
    bool run_keep_checkpoints = false;
    std::string run_checkpoint_dir;
    std::string run_checkpoint_interval = "30m";
    auto* resume_flag = run->add_flag("--resume", run_resume,
        "Continue an interrupted run from its checkpoint (starts from the beginning if there is none)");
    auto* no_checkpoints_flag = run->add_flag("--no-checkpoints", run_no_checkpoints,
        "Do not write checkpoints");
    resume_flag->excludes(no_checkpoints_flag);
    run->add_option("--checkpoint-interval", run_checkpoint_interval,
        "Time between checkpoints during the segmentation iterations, e.g. 30m, 1h, 90s; "
        "0 = checkpoints only after molecule clustering and after segmentation (default: 30m)")
        ->check(checked_value([](const std::string& value) {
            run_control::parse_duration_seconds(value);
        }));
    run->add_option("--checkpoint-dir", run_checkpoint_dir,
        "Checkpoint directory (default: <output>/checkpoint)");
    run->add_flag("--keep-checkpoints", run_keep_checkpoints,
        "Keep the checkpoint after a successful run");

    // ---- preview ----
    auto* preview = add_subcommand("preview", "Plot a dataset preview");

    std::string prev_coordinates;
    std::string prev_output = "preview.html";
    std::string prev_crop;

    preview->add_option("coordinates", prev_coordinates,
        "CSV/Parquet molecule table, or a Xenium experiment.xenium manifest")
        ->required(!has_platform);
    add_platform_options(preview);
    add_molecule_input_options(preview, &prev_crop, /*crop_to_dump=*/false);
    preview->add_option("-o,--output", prev_output,
        "Output HTML file (default: preview.html)");
    add_ncv_method_option(preview);
    add_threads_option(preview);
    add_image_options(preview);

    // ---- segfree ----
    auto* segfree = add_subcommand("segfree", "Extract Neighborhood Composition Vectors (NCVs)");

    std::string sf_coordinates;
    std::string sf_output = "ncvs.loom";
    int sf_k_neighbors = 0;

    segfree->add_option("coordinates", sf_coordinates,
        "CSV/Parquet molecule table, or a Xenium experiment.xenium manifest")
        ->required(!has_platform);
    add_platform_options(segfree);
    add_molecule_input_options(segfree, /*crop=*/nullptr, /*crop_to_dump=*/false);
    segfree->add_option("-k,--k-neighbors", sf_k_neighbors,
        "Number of neighbors for segmentation-free pseudo-cells (default: inferred)");
    segfree->add_option("-o,--output", sf_output,
        "Output .loom file (default: ncvs.loom)");
    add_threads_option(segfree);

    // ---- Parse ----
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& e) {
        const std::string hint = julia_flag_hint(argc, argv);
        if (!hint.empty()) spdlog::error("{}", hint);
        return app.exit(e);
    }

    // The global thread pool is configured once, before any parallel work
    // (for `run`, after its signal handling is set up, so that the workers
    // inherit its signal mask).
    const int n_threads = resolve_thread_count(opts.threads);

    // Reconstruct CLI command string for params dump
    std::string cli_cmd;
    for (int i = 0; i < argc; ++i) {
        if (i > 0) cli_cmd += " ";
        cli_cmd += argv[i];
    }

    // A Xenium manifest as the input names its bundle's transcript table.
    auto resolve_xenium_input = [](const std::string& coordinates) -> std::string {
        return is_xenium_manifest(coordinates) ? xenium_transcripts_beside(coordinates) : coordinates;
    };

    // With a platform flag: the detection summary, the equivalent explicit
    // arguments and the bundle's DAPI image for the reports, unless images
    // are configured.
    std::vector<std::string> platform_notes;
    auto platform_setup = [&](bool with_prior, bool reports) {
        const bool attach = reports && preset.has_image && opts.plotting.images.empty();
        if (attach) {
            opts.plotting.images = {{preset.image.name, preset.image.path}};
            opts.plotting.image_pixel_size = preset.image.pixel_size;
            if (image_origin.empty()) {
                opts.plotting.image_origin_x = preset.image.origin_x;
                opts.plotting.image_origin_y = preset.image.origin_y;
            }
        }
        platform_notes.push_back(platform_summary(preset, with_prior) +
                                 (attach ? "; reports show " + preset.image.path : ""));
        platform_notes.push_back("Equivalent explicit arguments: " +
                                 platform_explicit_args(preset, with_prior, attach) +
                                 " (explicit flags and -c override the preset)");
        if (reports && !preset.image_hint.empty() && opts.plotting.images.empty()) {
            platform_notes.push_back(preset.image_hint);
        }
    };
    // A positional argument of preview/segfree next to a platform flag.
    auto reject_platform_positional = [&](const std::string& positional) {
        if (!has_platform || positional.empty()) return false;
        spdlog::error("{} replaces the coordinates argument; remove '{}'.",
                      platform_flag(preset.platform), positional);
        return true;
    };
    // A positional `.zip` is the native Atera store: require the explicit
    // `--atera` flag (load_molecules keeps detecting `.zip` for the flag's path).
    auto reject_positional_atera_zip = [](const std::string& input) {
        if (!is_atera_transcripts(input)) return false;
        spdlog::error("'{}' is a 10x Atera transcript store: pass it with --atera '{}' "
                      "(a positional input is a CSV or Parquet table).", input, input);
        return true;
    };

    // Dispatch
    try {
        if (run->parsed()) {
            opts.segmentation.cluster_method = parse_cluster_method(run_cluster_method);
            if (opts.segmentation.n_clusters <= 0) {
                opts.segmentation.n_clusters = default_cluster_count(opts.segmentation.cluster_method);
            }
            const OutputStyle output_style = parse_output_style(run_output_style);
            std::string resolved_run_input = run_coordinates;
            if (has_platform) {
                // The positional arguments shift: the only one is the prior.
                if (!run_prior_seg.empty()) {
                    spdlog::error("{} replaces the coordinates argument; pass at most one positional "
                                  "argument, the prior segmentation (got '{}' and '{}').",
                                  platform_flag(preset.platform), run_coordinates, run_prior_seg);
                    return 1;
                }
                std::error_code ec;
                if (!run_coordinates.empty() &&
                        std::filesystem::equivalent(run_coordinates, preset.transcripts_path, ec)) {
                    spdlog::error("'{}' is the transcript table {} already loads; the positional "
                                  "argument is the prior segmentation.",
                                  run_coordinates, platform_flag(preset.platform));
                    return 1;
                }
                resolved_run_input = preset.transcripts_path;
                // A prior argument replaces the vendor prior together with its
                // unassigned label and FOV column (unless given); naming the
                // vendor column itself keeps them.
                if (!run_coordinates.empty()) {
                    if (run_coordinates != ":" + preset.prior_column) {
                        if (unassigned_label_opt->count() == 0 &&
                                opts.prior.unassigned_label == preset.unassigned_label) {
                            opts.prior.unassigned_label = PriorInputOptions{}.unassigned_label;
                        }
                        if (prior_fov_opt->count() == 0 && opts.prior.fov_column == preset.prior_fov_column) {
                            opts.prior.fov_column.clear();
                        }
                    }
                    if (run_coordinates == "none") {
                        opts.prior.type = PriorInputType::None;
                        opts.prior.column_name.clear();
                        opts.prior.path.clear();
                    } else {
                        run_prior_seg = run_coordinates;
                    }
                }
            } else {
                try {
                    resolved_run_input = resolve_xenium_input(run_coordinates);
                } catch (const std::exception& e) {
                    spdlog::error("{}", e.what());
                    return 1;
                }
                if (reject_positional_atera_zip(resolved_run_input)) return 1;
            }
            if (output_style != OutputStyle::Legacy) {
                if (run_polygon_format != "FeatureCollection") {
                    spdlog::warn("--polygon-format is ignored for output style '{}'", run_output_style);
                }
                if (run_count_format != "loom") {
                    spdlog::warn("--count-matrix-format is ignored for output style '{}'", run_output_style);
                }
            }
            if (!apply_image_cli()) return 1;
            if (has_platform) platform_setup(true, run_plot);
            if (run_no_expected_counts) {
                opts.segmentation.expected_counts = false;
            }
            if (run_no_components) {
                opts.components.detect = false;
            }
            if (run_no_component_mask) {
                opts.components.mask = false;
            }
            if (opts.components.detect &&
                (!std::isfinite(opts.components.gap) || opts.components.gap <= 0)) {
                spdlog::error("--component-gap (config [components] gap) must be a positive number.");
                return 1;
            }
            if (run_no_chunks) opts.chunks.enabled = false;
            if (run_no_chunk_prior_cells) opts.chunks.prior_cells = false;
            if (run_keep_scratch) opts.chunks.keep_scratch = true;
            if (run_chunks_force) opts.chunks.force_single = true;
            if (!run_chunk_scratch.empty()) opts.chunks.scratch = run_chunk_scratch;
            if (!run_memory_limit.empty()) {
                opts.chunks.memory_limit = parse_memory_size(run_memory_limit, "--memory-limit");
            }
            if (opts.chunks.enabled) {
                const ChunkMinMemoryLimit minimum = chunk_min_memory_limit();
                if (minimum.stage != nullptr && opts.chunks.memory_limit < minimum.bytes) {
                    // The suggestion is rounded up to whole MiB so that it can be typed.
                    const std::int64_t mib = 1LL << 20;
                    const std::int64_t suggest_mib = (minimum.bytes + mib - 1) / mib;
                    spdlog::error(
                        "--memory-limit {} is below the smallest workable limit {} B: the {} "
                        "stage needs {} before the first row plus {} B per row, so even a {}-row "
                        "chunk does not fit (a dataset with many genes needs more). Use "
                        "--memory-limit {}M or more (a larger limit gives larger and fewer "
                        "chunks), or --no-chunks.",
                        format_bytes(static_cast<double>(opts.chunks.memory_limit)),
                        format_count(minimum.bytes), minimum.stage->stage,
                        format_bytes(minimum.fixed_bytes),
                        static_cast<std::int64_t>(minimum.stage->bytes_per_row), minimum.rows,
                        suggest_mib);
                    return 1;
                }
            }
            if (opts.chunks.enabled && !(opts.chunks.target > 0 && opts.chunks.target <= 1)) {
                spdlog::error("--chunk-target (config [chunks] target) must be in (0, 1].");
                return 1;
            }
            if (opts.chunks.enabled && opts.chunks.molecules < 0) {
                spdlog::error("--chunk-size (config [chunks] molecules) must be a positive number "
                              "or 0 to derive it from --memory-limit.");
                return 1;
            }
            if (opts.chunks.enabled && opts.chunks.halo == 0) {
                spdlog::error("--chunk-halo (config [chunks] halo) must be positive, or unset for "
                              "6 x scale.");
                return 1;
            }
            if (!run_prior_seg.empty()) {
                apply_prior_input_spec(opts.prior, run_prior_seg);
            }
            if (opts.segmentation.scale > 0) {
                opts.prior.estimate_scale_from_prior = false;
            }
            if (opts.prior.type == PriorInputType::None && opts.segmentation.scale <= 0) {
                spdlog::error("Either prior_segmentation or --scale must be provided.");
                return 1;
            }
            // `-o` is a directory for `run`; a file-looking value is the
            // nf-core / 10x-guide mistake (pain-points B9).
            {
                const std::string lower = to_lower(run_output);
                static const char* kFileSuffixes[] = {".csv", ".tsv", ".json", ".loom", ".html", ".txt"};
                for (const char* suffix : kFileSuffixes) {
                    if (ends_with(lower, suffix)) {
                        spdlog::warn(
                            "-o/--output names an output directory for `run`; '{}' looks like a file. "
                            "Use a directory (the run writes several files); `preview -o file.html` and "
                            "`segfree -o file.loom` take files.",
                            run_output);
                        break;
                    }
                }
            }
            // --skip-ncv-color is --ncv-method no.
            if (run_skip_ncv_color) {
                if (run_ncv_method_opt->count() > 0 && opts.plotting.ncv_method != "no") {
                    spdlog::error("--skip-ncv-color contradicts --ncv-method {}; --skip-ncv-color is "
                                  "--ncv-method no.", opts.plotting.ncv_method);
                    return 1;
                }
                opts.plotting.ncv_method = "no";
            }
            RunArgs run_args;
            run_args.output = run_output;
            run_args.output_style = output_style;
            run_args.plot = run_plot;
            run_args.skip_ncv_color = opts.plotting.ncv_method == "no";
            run_args.polygon_format = parse_polygon_format(run_polygon_format);
            run_args.count_matrix_format = run_count_format;
            run_args.crop = run_crop;
            run_args.notes = platform_notes;
            CheckpointOptions checkpoint_opts;
            checkpoint_opts.interval_seconds = run_control::parse_duration_seconds(run_checkpoint_interval);
            // After the option checks and before anything is written: a dry
            // run creates no output directory, log or checkpoint.
            if (run_dry_run) {
                for (const auto& note : platform_notes) spdlog::info("{}", note);
                return dry_run(resolved_run_input, opts, run_args, n_threads);
            }
            checkpoint_opts.enabled = !run_no_checkpoints;
            checkpoint_opts.resume = run_resume;
            checkpoint_opts.keep = run_keep_checkpoints;
            checkpoint_opts.dir = run_checkpoint_dir.empty()
                ? (std::filesystem::path(run_output) / "checkpoint").string()
                : run_checkpoint_dir;

            // The command that resumes this run
            std::string resume_cmd;
            bool has_resume = false;
            for (int i = 0; i < argc; ++i) {
                if (i > 0) resume_cmd += " ";
                resume_cmd += shell_quote(argv[i]);
                has_resume = has_resume || std::string(argv[i]) == "--resume";
            }
            if (!has_resume) resume_cmd += " --resume";

            return run_command(resolved_run_input, opts, run_args, checkpoint_opts,
                               cli_cmd, resume_cmd, n_threads);
        }

        start_thread_pool(n_threads, opts.threads);
        if (preview->parsed()) {
            if (!apply_image_cli()) return 1;
            if (reject_platform_positional(prev_coordinates)) return 1;
            if (has_platform) {
                platform_setup(false, true);
                for (const auto& note : platform_notes) spdlog::info("{}", note);
                return cmd_preview(preset.transcripts_path, opts, prev_output, cli_cmd, prev_crop);
            }
            const std::string prev_input = resolve_xenium_input(prev_coordinates);
            if (reject_positional_atera_zip(prev_input)) return 1;
            return cmd_preview(prev_input, opts, prev_output, cli_cmd, prev_crop);
        }
        if (reject_platform_positional(sf_coordinates)) return 1;
        if (has_platform) {
            platform_setup(false, false);
            for (const auto& note : platform_notes) spdlog::info("{}", note);
            return cmd_segfree(preset.transcripts_path, opts, sf_k_neighbors, sf_output);
        }
        const std::string sf_input = resolve_xenium_input(sf_coordinates);
        if (reject_positional_atera_zip(sf_input)) return 1;
        return cmd_segfree(sf_input, opts, sf_k_neighbors, sf_output);
    } catch (const InputValidationError& e) {
        // Input errors go to stderr so pipelines that keep stderr see the cause.
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    } catch (const std::bad_alloc&) {
        spdlog::error(
            "Out of memory: the allocation failed before the run could finish. "
            "Run on a smaller window (--crop auto), use fewer threads (--threads), "
            "skip the NCV colours (--ncv-method no) or drop -p/--plot; "
            "`baysor run --dry-run` predicts the peak memory for the same arguments.");
        return 1;
    } catch (const std::exception& e) {
        spdlog::error("{}", e.what());
        return 1;
    } catch (...) {
        spdlog::error("Unknown error"); // GCOVR_EXCL_LINE: unreachable
        return 1; // GCOVR_EXCL_LINE: unreachable
    }
}
