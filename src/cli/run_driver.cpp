#include "baysor/cli/run_driver.h"

#include "baysor/chunked/chunks.h"
#include "baysor/pipeline/chunk_run.h"
#include "baysor/pipeline/split_run.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/segmentation_run.h"
#include "baysor/utils/progress.h"
#include "baysor/utils/run_control.h"
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/crop.h"
#include "baysor/data_loading/data.h"
#include "baysor/reporting/reports.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/utils/docs_links.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/strings.h"
#include "baysor/utils/thread_pool.h"

#include "git_commit.h"  // written at build time by cmake/git_commit.cmake

#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>

#include <fmt/format.h>
#include <iostream>
#include <tuple>
#include <utility>

namespace baysor {

int resolve_thread_count(int requested) {
    if (requested > 0) return requested;
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        // stoi takes the first entry of a list ("8,4"); malformed values are ignored.
        try {
            int n = std::stoi(env);
            if (n > 0) return n;
        } catch (...) {}
    }
    return default_thread_count();
}

/// One-line migration hint for known Julia-era flags that CLI11 rejects. These
/// appear in the 10x guide, old issues and the nf-core module.
std::string julia_flag_hint(int argc, char* argv[]) {
    static const std::pair<const char*, const char*> known[] = {
        {"--save-polygons", "use --polygon-format FeatureCollection"},
        {"--no-ncv-estimation", "use --ncv-method no"},
        {"--no-ncv", "use --ncv-method no"},
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        for (const auto& [flag, hint] : known) {
            if (arg == flag || arg.rfind(std::string(flag) + "=", 0) == 0) {
                return std::string("Julia-era flag '") + flag +
                       "' is not supported by the C++ Baysor: " + hint +
                       ". See " + docs_url("migrating") + ".";
            }
        }
        if (arg == "--tol" || arg.rfind("--tol=", 0) == 0) {
            return "Removed flag '--tol': use --iters auto (the default) for plateau stopping, "
                   "or --iters 500 for the previous fixed default. See " + docs_url("migrating", "iteration-default") + ".";
        }
        if (arg.rfind("--config.", 0) == 0) {
            return "Julia-era dotted overrides such as '" + arg +
                   "' are not supported: use the flat CLI flags or edit the TOML "
                   "config passed with -c. See " + docs_url("migrating") + ".";
        }
        if (arg == "-i") {
            return "Julia-era flag '-i' (iterations) is now '--iters'. See " + docs_url("migrating") + ".";
        }
        if (arg == "-n") {
            return "Julia-era flag '-n' (cluster count) is now '--n-clusters'. See " + docs_url("migrating") + ".";
        }
    }
    return "";
}

/// True when JULIA_NUM_THREADS is set but neither --threads nor OMP_NUM_THREADS
/// is (the nf-core module's failure mode).
static bool julia_threads_env_ignored(int requested_threads) {
    return std::getenv("JULIA_NUM_THREADS") != nullptr &&
           requested_threads <= 0 && std::getenv("OMP_NUM_THREADS") == nullptr;
}

/// Start the global thread pool and log how many workers it has.
void start_thread_pool(int n_threads, int requested_threads) {
    set_thread_pool_size(n_threads);
    spdlog::info("Using {} threads", n_threads);
    if (julia_threads_env_ignored(requested_threads)) {
        spdlog::warn("JULIA_NUM_THREADS is set but the C++ Baysor ignores it; use --threads or "
                     "OMP_NUM_THREADS. Using {} threads from the physical cores.", n_threads);
    }
}

// Log level: BAYSOR_LOG_LEVEL (trace/debug/info/warn/error/critical/off),
// default info. `debug` restores the per-iteration lines for development.
spdlog::level::level_enum resolve_log_level() {
    const char* env = std::getenv("BAYSOR_LOG_LEVEL");
    if (env == nullptr || *env == '\0') return spdlog::level::info;
    const std::string name = to_lower(env);
    if (name == "trace")    return spdlog::level::trace;
    if (name == "debug")    return spdlog::level::debug;
    if (name == "info")     return spdlog::level::info;
    if (name == "warn" || name == "warning") return spdlog::level::warn;
    if (name == "error")    return spdlog::level::err;
    if (name == "critical") return spdlog::level::critical;
    if (name == "off")      return spdlog::level::off;
    spdlog::warn("Unknown BAYSOR_LOG_LEVEL '{}', using info", name);
    return spdlog::level::info;
}

// Stain images of the reports, checked before the (possibly long) run so that
// a wrong path or a missing pixel size fails early.
std::vector<StainImageSpec> checked_stain_specs(const PlottingOptions& opts, bool used) {
    auto specs = stain_specs_from_options(opts);
    for (const auto& s : specs) {
        if (!std::filesystem::is_regular_file(s.path)) {
            throw std::runtime_error("Image '" + s.name + "' not found: " + s.path);
        }
    }
    if (!specs.empty() && !used) {
        spdlog::warn("--image is used only by the HTML reports; add --plot to write them");
    }
    return specs;
}

// Write an HTML report atomically; a failed write throws (see optional_stage in cmd_run).
void write_report_file(const std::string& path, const std::string& html, const std::string& what) {
    write_text_file_atomically(path, html);
    spdlog::info("Wrote {} '{}' ({:.1f} MB)", what, path, html.size() / 1e6);
}


/// Provenance record of a run, next to the results: version, git commit, the
/// full command, the thread count and the input (and prior) file sizes. Kept
/// out of the parameter dump so that default dumps stay byte-identical.
void write_run_info(const std::string& path, const std::string& cli_cmd,
                           int n_threads, const std::string& input_path,
                           const PriorInputOptions& prior,
                           const nlohmann::json& extra) {
    nlohmann::json info;
    info["baysor_version"] = BAYSOR_VERSION;
    info["git_commit"] = BAYSOR_GIT_COMMIT;
    info["command"] = cli_cmd;
    info["threads"] = n_threads;
    auto describe_file = [](const std::string& p) {
        nlohmann::json f;
        f["path"] = p;
        std::error_code ec;
        const auto size = std::filesystem::file_size(p, ec);
        f["size_bytes"] = ec ? nlohmann::json(nullptr) : nlohmann::json(size);
        return f;
    };
    info["input"] = describe_file(input_path);
    if (prior.type == PriorInputType::Image || prior.type == PriorInputType::Boundary) {
        info["prior"] = describe_file(prior.path);
    }
    if (extra.is_object()) {
        for (const auto& [key, value] : extra.items()) info[key] = value;
    }
    write_text_file_atomically(path, info.dump(2) + "\n");
}


/// Warn when the predicted peak does not fit into the memory this process may
/// still allocate. `stage` names the check for the log.
void warn_if_estimate_exceeds_memory(
    const ResourceEstimate& estimate,
    const std::string& stage,
    bool include_plot_advice,
    double memory_limit_bytes
) {
    // A piece below the chunk cap runs in one piece, whatever --memory-limit says.
    if (memory_limit_bytes > 0 && estimate.peak_rss_bytes > memory_limit_bytes) {
        spdlog::warn(
            "{}: this piece is below the chunk cap and runs in one piece, but its predicted peak "
            "memory ({}) exceeds --memory-limit ({}). Pass --chunk-size N or lower -m to cut it "
            "into chunks.", stage, format_bytes(estimate.peak_rss_bytes),
            format_bytes(memory_limit_bytes));
    }
    const MemoryBudget budget = query_memory_budget();
    if (!budget.known) return;
    if (estimate.peak_rss_bytes <= budget.available_bytes) return;

    const std::string remedies = std::string("--crop auto, fewer threads (--threads), --ncv-method no") +
                                 (include_plot_advice ? ", no -p/--plot" : "");
    spdlog::warn(
        "{}: the predicted peak memory ({}) exceeds the available memory ({}); "
        "this run may be killed. Try {}.",
        stage, format_bytes(estimate.peak_rss_bytes), format_bytes(budget.available_bytes),
        remedies);
}


/// Predicted peak memory of each component run alone and of the whole dataset.
/// A component's gene count is not known before loading; the dataset's is an
/// upper bound.
ComponentPeaks component_peaks(
    const ComponentDetection& det,
    const DatasetSummary& summary,
    int n_threads,
    const std::string& ncv_method,
    bool plot,
    const SegmentationOptions& seg_opts
) {
    ComponentPeaks peaks;
    const int n_dims = summary.has_z ? 3 : 2;
    for (const auto& c : det.components) {
        peaks.per_component.push_back(estimate_for_run(
            c.n_molecules, summary.n_genes, n_dims, n_threads, ncv_method, plot, seg_opts)
            .peak_rss_bytes);
    }
    peaks.whole = estimate_for_run(summary.n_molecules, summary.n_genes, n_dims, n_threads,
                                   ncv_method, plot, seg_opts).peak_rss_bytes;
    return peaks;
}

TissueDetection detect_tissue(const std::string& coordinates, const RunOptions& opts,
                             const std::string& ncv_method, bool plot, int n_threads) {
    TissueDetection out;
    // With the tissue-piece detection on, its density grid comes from the same
    // pass as the molecule and gene counts.
    if (!opts.components.detect) {
        out.summary = summarize_dataset(coordinates, opts.molecules);
        return out;
    }
    const ComponentParams params = component_params(opts.components);
    FineGrid fine;
    const DensityGrid grid = scan_density_grid(
        coordinates, opts.molecules, params, &out.summary, params.mask ? &fine : nullptr);
    const ComponentDetection det = detect_components(grid, params.mask ? &fine : nullptr, params);
    out.peaks = component_peaks(det, out.summary, n_threads, ncv_method, plot, opts.segmentation);
    if (opts.chunks.enabled) out.plan_grid = chunk_grid_from_detection(det.grid, det);
    out.det = std::move(det);
    return out;
}

/// `baysor run`: find the disconnected tissue pieces with one streaming pass
/// over the input, log the table and write components.png / components.json
/// into the output directory. With two or more components the run is split
/// (run_split). A failure stops the run (`--no-components` runs without the
/// detection): going on as one run would ignore --memory-limit.
TissueComponents report_tissue_components(
    const std::string& coordinates,
    const RunOptions& opts,
    const std::string& output,
    const std::string& ncv_method,
    bool plot,
    int n_threads
) {
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("Finding the tissue pieces (one pass over the input)...");
    TissueDetection tissue = detect_tissue(coordinates, opts, ncv_method, plot, n_threads);
    const ComponentDetection& det = *tissue.det;
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (const auto& line : format_component_table(det, tissue.peaks)) spdlog::info("{}", line);
    const MemoryBudget budget = query_memory_budget();
    for (const auto& m : component_messages(det, tissue.peaks,
                                            budget.known ? budget.available_bytes : -1.0)) {
        if (m.warning) spdlog::warn("{}", m.text); else spdlog::info("{}", m.text);
    }
    const std::filesystem::path dir(output);
    write_text_file_atomically((dir / "components.json").string(),
                               components_json(det, tissue.peaks));
    const std::vector<std::uint8_t> png = components_png(det);
    write_text_file_atomically((dir / "components.png").string(),
                               std::string(png.begin(), png.end()));
    spdlog::info("Tissue pieces: components.png and components.json written ({:.1f} s).", seconds);
    return TissueComponents{det, tissue.peaks, std::move(tissue.plan_grid),
                            tissue.summary.has_z ? 3 : 2, tissue.summary.n_genes};
}

/// Apply `--crop auto[:N]` to the molecule input options.
///
/// The chosen window is written into the coordinate bounds, so loading, the
/// prior and the parameter dump all see the same explicit bounds. `--crop auto`
/// is deterministic for the same input, so a `--resume` of a cropped run picks
/// the same window again and the checkpoint's bounds still match.
void apply_auto_crop(
    const std::string& path,
    const std::string& spec,
    RunOptions& opts,
    bool written_to_dump
) {
    AutoCropRequest request = parse_crop_spec(spec);
    spdlog::info("Choosing an automatic crop of about {} molecules from '{}'...",
                 request.target_molecules, path);
    AutoCropResult crop = select_auto_crop(path, opts.molecules, request);
    spdlog::info("{}", format_auto_crop(crop));
    if (!crop.cropped) return;

    std::tie(opts.molecules.x_min, opts.molecules.x_max,
             opts.molecules.y_min, opts.molecules.y_max) =
        std::tuple{crop.x_min, crop.x_max, crop.y_min, crop.y_max};
    if (crop.is_3d) {
        std::tie(opts.molecules.z_min, opts.molecules.z_max) = std::tuple{crop.z_min, crop.z_max};
    }
    spdlog::info("Auto crop bounds{}: {}", written_to_dump ? " (recorded in the params dump)" : "",
                 auto_crop_bounds_args(crop));
}

// Quotes `arg` for a POSIX shell if needed.
std::string shell_quote(const std::string& arg) {
    if (!arg.empty() && arg.find_first_not_of(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-+=/.,:%@") == std::string::npos) {
        return arg;
    }
    std::string out = "'";
    for (char c : arg) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
}

void fill_and_check_component_options(const RunOptions& opts) {
    if (opts.components.detect &&
        (!std::isfinite(opts.components.gap) || opts.components.gap <= 0)) {
        throw std::invalid_argument(
            "--component-gap (config [components] gap) must be a positive number.");
    }
}

void fill_and_check_chunk_options(const RunOptions& opts) {
    if (!opts.chunks.enabled) return;
    const ChunkMinMemoryLimit minimum = chunk_min_memory_limit();
    if (minimum.stage != nullptr && opts.chunks.memory_limit < minimum.bytes) {
        // The suggestion is rounded up to whole MiB so that it can be typed.
        const std::int64_t mib = 1LL << 20;
        const std::int64_t suggest_mib = (minimum.bytes + mib - 1) / mib;
        throw std::invalid_argument(fmt::format(
            "--memory-limit {} is below the smallest workable limit {} B: the {} "
            "stage needs {} before the first row plus {} B per row, so even a {}-row "
            "chunk does not fit (a dataset with many genes needs more). Use "
            "--memory-limit {}M or more (a larger limit gives larger and fewer "
            "chunks), or --no-chunks.",
            format_bytes(static_cast<double>(opts.chunks.memory_limit)),
            format_count(minimum.bytes), minimum.stage->stage,
            format_bytes(minimum.fixed_bytes),
            static_cast<std::int64_t>(minimum.stage->bytes_per_row), minimum.rows, suggest_mib));
    }
    if (!(opts.chunks.target > 0 && opts.chunks.target <= 1)) {
        throw std::invalid_argument("--chunk-target (config [chunks] target) must be in (0, 1].");
    }
    if (opts.chunks.molecules < 0) {
        throw std::invalid_argument("--chunk-size (config [chunks] molecules) must be a positive number "
                                    "or 0 to derive it from --memory-limit.");
    }
    if (opts.chunks.halo == 0) {
        throw std::invalid_argument("--chunk-halo (config [chunks] halo) must be positive, or unset for "
                                    "6 x scale.");
    }
}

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
        (opts.segmentation.cluster_method == ClusterMethod::Louvain ||
         opts.segmentation.cluster_method == ClusterMethod::Leiden)) {
        std::map<int, int> chunks_per_piece;
        for (const auto& chunk : chunk_work->plan.chunks) ++chunks_per_piece[chunk.component];
        bool cut_piece = false;
        for (const auto& [component, n_chunks] : chunks_per_piece) {
            if (n_chunks > 1) { cut_piece = true; break; }
        }
        if (cut_piece) {
            chunk_work->needed = false;
            chunk_work->monolith_reason = fmt::format(
                "{} clustering is not supported for a tissue piece cut into several chunks (a "
                "one-chunk piece accepts it; the clusters are fitted per piece, not across the "
                "chunks of a cut piece)", cluster_method_to_string(opts.segmentation.cluster_method));
        }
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

int dry_run(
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
    // The tissue pieces and the dataset summary, in one pass over the input.
    TissueDetection tissue = detect_tissue(coordinates, opts, opts.plotting.ncv_method, args.plot,
                                           n_threads);
    const DatasetSummary& summary = tissue.summary;
    const std::optional<ComponentDetection>& components = tissue.det;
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
        std::cout << "\n";
        for (const auto& line : format_component_table(*components, tissue.peaks)) std::cout << line << "\n";
        for (const auto& m : component_messages(*components, tissue.peaks,
                                                budget.known ? budget.available_bytes : -1.0)) {
            if (m.warning) spdlog::warn("{}", m.text); else std::cout << m.text << "\n";
        }
    }
    if (chunk_plan_attempt) {
        try {
            const ChunkPreparation chunks = prepare_chunks(
                tissue.tissue(), coordinates, opts, /*need_tables=*/false);
            if (chunks.needed) {
                const std::vector<std::string> plan_lines = chunk_plan_lines(chunks.plan);
                std::cout << "\nChunk plan (dry run, written nowhere): " << plan_lines.front() << "\n";
                for (std::size_t i = 1; i < plan_lines.size(); ++i) std::cout << plan_lines[i] << "\n";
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
                                                          summary.n_genes,
                                                          chunks.plan.prior_stats.cells)
                              << "\n";
                }
                // Every scratch file a chunked run writes: the same estimate
                // the store's free-space check uses.
                const std::int64_t scratch = estimated_scratch_bytes(
                    chunks.plan, store_record_bytes(coordinates, opts, summary.has_z),
                    opts.segmentation.expected_counts);
                const double chunk_peak = static_cast<double>(largest_chunk_peak(chunks.plan));
                std::cout << "Chunk scratch: about " << format_bytes(static_cast<double>(scratch))
                          << " for " << chunks.plan.chunks.size() << " chunk file(s): the .mol "
                             "store with its gene side file, the phase-1 .nbr and the "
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
int run_command(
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
    // The dual logger: console + log file, every message once.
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
    // The resume hint of the checkpoint, else the note the run set (a split or
    // chunked run keeps no top-level checkpoint and says what is kept).
    auto log_hint = [&]() {
        checkpoints.sync();
        const std::string hint = checkpoints.resume_hint();
        if (!hint.empty()) {
            spdlog::error("{}", hint);
            return;
        }
        const std::string note = run_control::exit_note();
        if (!note.empty()) spdlog::error("{}", note);
    };
    try {
        return cmd_run(coordinates, opts, args, out_paths, cli_cmd, checkpoints, n_threads);
    } catch (const RunInterrupted& e) {
        checkpoints.sync();
        spdlog::error("Interrupted by {} during {}.", run_control::signal_name(e.signal), run_control::stage());
        if (checkpoints.has_checkpoint()) {
            log_hint();
        } else {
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

}  // namespace baysor
