#include <third_party/CLI11.hpp>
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
#include "baysor/processing/global_params.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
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
#include "baysor/utils/xenium.h"
#include "baysor/data_loading/platform.h"
#include "baysor/utils/progress.h"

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

#ifndef BAYSOR_GIT_COMMIT
#define BAYSOR_GIT_COMMIT "unknown"
#endif

// Thread-pool size: --threads (or config `threads`), else OMP_NUM_THREADS
// (kept for existing scripts), else the physical cores.
static int resolve_thread_count(int requested) {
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

// Stain images of the reports, checked before the (possibly long) run so that
// a wrong path or a missing pixel size fails early.
static std::vector<StainImageSpec> checked_stain_specs(const PlottingOptions& opts, bool used) {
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
static void write_report_file(const std::string& path, const std::string& html, const std::string& what) {
    write_text_file_atomically(path, html);
    spdlog::info("Wrote {} '{}' ({:.1f} MB)", what, path, html.size() / 1e6);
}

/// Provenance record of a run, next to the results: version, git commit, the
/// full command, the thread count and the input (and prior) file sizes. Kept
/// out of the parameter dump so that default dumps stay byte-identical.
static void write_run_info(const std::string& path, const std::string& cli_cmd,
                           int n_threads, const std::string& input_path,
                           const PriorInputOptions& prior,
                           const nlohmann::json& extra = nlohmann::json()) {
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

/// One-line migration hint for known Julia-era flags that CLI11 rejects. These
/// appear in the 10x guide, old issues and the nf-core module (pain-points B8).
static std::string julia_flag_hint(int argc, char* argv[]) {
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
/// is (the nf-core module's failure mode, pain-points B8/§1.3).
static bool julia_threads_env_ignored(int requested_threads) {
    return std::getenv("JULIA_NUM_THREADS") != nullptr &&
           requested_threads <= 0 && std::getenv("OMP_NUM_THREADS") == nullptr;
}

/// Start the global thread pool and log how many workers it has.
static void start_thread_pool(int n_threads, int requested_threads) {
    set_thread_pool_size(n_threads);
    spdlog::info("Using {} threads", n_threads);
    if (julia_threads_env_ignored(requested_threads)) {
        spdlog::warn("JULIA_NUM_THREADS is set but the C++ Baysor ignores it; use --threads or "
                     "OMP_NUM_THREADS. Using {} threads from the physical cores.", n_threads);
    }
}

// Log level: BAYSOR_LOG_LEVEL (trace/debug/info/warn/error/critical/off),
// default info. `debug` restores the per-iteration lines for development.
static spdlog::level::level_enum resolve_log_level() {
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

// ============================================================================
// Resource estimate / auto crop helpers
// ============================================================================

/// Warn when the predicted peak does not fit into the memory this process may
/// still allocate. `stage` names the check for the log.
static void warn_if_estimate_exceeds_memory(
    const ResourceEstimate& estimate,
    const std::string& stage,
    bool include_plot_advice,
    double memory_limit_bytes = 0.0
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

    std::string remedies = "--crop auto, fewer threads (--threads)";
    remedies += ", --ncv-method no";
    if (include_plot_advice) remedies += ", no -p/--plot";
    spdlog::warn(
        "{}: the predicted peak memory ({}) exceeds the available memory ({}); "
        "this run may be killed. Try {}.",
        stage, format_bytes(estimate.peak_rss_bytes), format_bytes(budget.available_bytes),
        remedies);
}

// ============================================================================
// Tissue pieces (components) before loading
// ============================================================================

/// Predicted peak memory of each component run alone and of the whole dataset.
/// A component's gene count is not known before loading; the dataset's is an
/// upper bound.
static ComponentPeaks component_peaks(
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

/// The tissue pieces of a run and the predicted peak memory of each.
struct TissueComponents {
    ComponentDetection det;
    ComponentPeaks peaks;
    /// The chunk plan's 16 µm mass/signal grid of the detection pass; empty
    /// when chunking is off.
    ChunkGrid plan_grid;
    int n_dims = 2;
    int n_genes = 0;
};

/// `baysor run`: find the disconnected tissue pieces with one streaming pass
/// over the input, log the table and write components.png / components.json
/// into the output directory. With two or more components the run is split
/// (run_split); a failure is logged and the run goes on as one run.
static std::optional<TissueComponents> report_tissue_components(
    const std::string& coordinates,
    const RunOptions& opts,
    const std::string& output,
    const std::string& ncv_method,
    bool plot,
    int n_threads
) {
    try {
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("Finding the tissue pieces (one pass over the input)...");
        DatasetSummary summary;
        const ComponentParams params = component_params(opts.components);
        FineGrid fine;
        DensityGrid density16;
        const DensityGrid grid = scan_density_grid(
            coordinates, opts.molecules, params, &summary, params.mask ? &fine : nullptr,
            opts.chunks.enabled ? &density16 : nullptr);
        const ComponentDetection det = detect_components(grid, params.mask ? &fine : nullptr, params);
        const ComponentPeaks peaks = component_peaks(det, summary, n_threads, ncv_method, plot,
                                                     opts.segmentation);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (const auto& line : format_component_table(det, peaks)) spdlog::info("{}", line);
        const MemoryBudget budget = query_memory_budget();
        for (const auto& m : component_messages(det, peaks, budget.known ? budget.available_bytes : -1.0)) {
            if (m.warning) spdlog::warn("{}", m.text); else spdlog::info("{}", m.text);
        }
        const std::filesystem::path dir(output);
        write_text_file_atomically((dir / "components.json").string(), components_json(det, peaks));
        const std::vector<std::uint8_t> png = components_png(det);
        write_text_file_atomically((dir / "components.png").string(),
                                   std::string(png.begin(), png.end()));
        spdlog::info("Tissue pieces: components.png and components.json written ({:.1f} s).", seconds);
        ChunkGrid plan_grid;
        if (opts.chunks.enabled) {
            plan_grid = chunk_grid_from_detection(density16, fine, det);
        }
        return TissueComponents{det, peaks, std::move(plan_grid), summary.has_z ? 3 : 2,
                                summary.n_genes};
    } catch (const std::bad_alloc&) {
        spdlog::error("Out of memory while finding the tissue pieces; the run goes on without them.");
    } catch (const std::exception& e) {
        spdlog::error("Finding the tissue pieces failed: {}. The run goes on without them.", e.what());
    }
    return std::nullopt;
}

// ============================================================================
// Chunks of a tissue piece above the molecule budget
// ============================================================================

/// The scale a chunk plan can use before the molecules are loaded: --scale,
/// the scale of --global-params, or -1 (it must then be estimated from a
/// column prior).
static double chunk_scale_from_options(const RunOptions& opts) {
    if (opts.segmentation.scale > 0) return opts.segmentation.scale;
    if (!opts.segmentation.global_params.empty()) {
        const GlobalParams gp = read_global_params(opts.segmentation.global_params);
        if (gp.scale > 0) return gp.scale;
    }
    return -1.0;
}

/// The planner of --chunks-force: every region stays one chunk, whatever its
/// mass, so that the chunk machinery runs on a single block per piece.
class SingleChunkPlanner : public ChunkCutPlanner {
public:
    std::vector<ChunkCut> plan_region(const ChunkRegionView&, std::int64_t) const override {
        return {};
    }
};

/// The smallest mass of a non-empty component of the grid.
static std::int64_t smallest_component_mass(const ChunkGrid& grid) {
    std::vector<std::int64_t> totals;
    for (std::size_t b = 0; b < grid.mass.size(); ++b) {
        const std::int32_t c = grid.component[b];
        if (c <= 0 || grid.mass[b] <= 0) continue;
        if (static_cast<std::size_t>(c) >= totals.size()) {
            totals.resize(static_cast<std::size_t>(c) + 1, 0);
        }
        totals[static_cast<std::size_t>(c)] += grid.mass[b];
    }
    std::int64_t smallest = 0;
    for (std::size_t c = 1; c < totals.size(); ++c) {
        if (totals[c] <= 0) continue;
        smallest = smallest == 0 ? totals[c] : std::min(smallest, totals[c]);
    }
    return smallest;
}

/// The components whose molecule count is above the chunk budget.
static std::vector<int> components_above_budget(const ChunkGrid& grid, std::int64_t budget) {
    std::vector<std::int64_t> totals;
    for (std::size_t b = 0; b < grid.mass.size(); ++b) {
        const std::int32_t c = grid.component[b];
        if (c <= 0 || grid.mass[b] <= 0) continue;
        if (static_cast<std::size_t>(c) >= totals.size()) {
            totals.resize(static_cast<std::size_t>(c) + 1, 0);
        }
        totals[static_cast<std::size_t>(c)] += grid.mass[b];
    }
    std::vector<int> out;
    for (std::size_t c = 1; c < totals.size(); ++c) {
        if (totals[c] > budget) out.push_back(static_cast<int>(c));
    }
    return out;
}

/// Everything a chunked run needs before the store:
struct ChunkPreparation {
    ChunkPlan plan;
    std::vector<ChunkComponentTable> tables;
    ChunkTableResult table_info;
    bool has_tables = false;
    bool needed = false;
    /// Set instead of `needed` when a piece is above the cap but the chunk line cannot
    /// serve the run (an image or boundary prior): why, for the fall-back to the monolith.
    std::string monolith_reason;
};

/// Plan the chunks of the pieces above the budget. For a store (`need_tables`)
/// the gene and prior tables and, when the halo needs it, the scale are
/// computed in streaming passes over the input. For --dry-run the tables are
/// read only when the scale cannot be resolved from the options. Throws when
/// the halo cannot be built (no scale, unsupported prior) or a pass fails.
static ChunkPreparation prepare_chunks(
    const TissueComponents& tissue,
    const std::string& coordinates,
    RunOptions& opts,
    int n_threads,
    bool need_tables,
    const std::string& ncv_method,
    bool plot,
    bool log_table = true
) {
    ChunkPreparation out;
    // --chunks-force: one chunk per piece. The budget only has to be below
    // every piece's mass for plan_chunks() to plan it; the planner returns no
    // cut, so the piece stays a single chunk.
    SingleChunkPlanner single_chunk_planner;
    // The cap has a per-cell term (the segmentation and the finalisation hold
    // state per initial cell), so it needs the piece's initial cells per
    // molecule. That comes from the tables pass (the same `piece_n_cells_init`
    // the fits use). Until then, gate the scan with the largest cell count any
    // piece can have: `n_cells_init` is at most 2 x molecules / -m, so a piece
    // below the cap at that bound cannot need chunking.
    const std::int64_t option_core_cap = chunk_core_cap_from_options(opts.chunks);
    const double max_cells_per_row =
        2.0 / static_cast<double>(std::max(opts.molecules.min_molecules_per_cell, 3));
    const bool exact_balance = opts.chunks.exact_balance || opts.chunks.target >= 1.0;
    std::int64_t plan_budget = opts.chunks.molecules > 0
        ? option_core_cap
        : chunk_core_cap(static_cast<double>(opts.chunks.memory_limit), kChunkHaloReserve,
                         max_cells_per_row, tissue.n_dims, tissue.n_genes);
    std::int64_t plan_row_cap = 0;
    const ChunkCutPlanner* planner = nullptr;
    if (opts.chunks.force_single) {
        const std::int64_t smallest = smallest_component_mass(tissue.plan_grid);
        plan_budget = std::max<std::int64_t>(1, smallest - 1);
        planner = &single_chunk_planner;
    }
    std::vector<int> above = components_above_budget(tissue.plan_grid, plan_budget);
    if (above.empty()) return out;
    if (opts.prior.type == PriorInputType::Image || opts.prior.type == PriorInputType::Boundary) {
        out.monolith_reason = "an image or boundary prior is loaded with the molecules, after "
                              "the chunk store, so a chunked piece cannot have one";
        return out;
    }
    out.needed = true;
    const bool halo_from_scale = opts.chunks.halo <= 0;
    double scale = chunk_scale_from_options(opts);
    const bool prior_column = opts.prior.type == PriorInputType::Column &&
                              !opts.prior.column_name.empty();
    const bool need_prior_cells = opts.chunks.prior_cells && prior_column;
    const bool need_scan = need_tables || (halo_from_scale && scale <= 0 && prior_column) ||
                           need_prior_cells;
    if (need_scan) {
        ChunkScanSpec spec;
        spec.input = coordinates;
        spec.molecules = opts.molecules;
        spec.prior = opts.prior;
        spec.components = tissue.det.map;
        spec.chunked_components.clear();
        for (int c = 1; c <= tissue.det.map.n_components; ++c) spec.chunked_components.push_back(c);
        spec.min_molecules_per_segment = opts.prior.min_molecules_per_segment;
        spec.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
        spec.estimate_scale_from_prior = opts.prior.estimate_scale_from_prior &&
                                         opts.prior.type == PriorInputType::Column &&
                                         opts.segmentation.scale <= 0;
        spec.table_scale = opts.segmentation.scale;
        spec.need_prior_counts = prior_column;
        spec.need_prior_cells = need_prior_cells;
        spec.plan_grid = &tissue.plan_grid;
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("Chunk tables: a pass over the input for the genes and the prior labels of "
                     "{} piece(s) above the budget...", above.size());
        out.table_info = scan_chunk_tables(spec);
        out.tables = std::move(out.table_info.components);
        out.has_tables = true;
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        spdlog::info("Chunk tables read ({} rows, {} pass(es) over the input, {:.1f} s).",
                     format_count(out.table_info.n_rows), out.table_info.passes, seconds);
        if (scale <= 0) {
            std::vector<double> scales;
            for (const auto& t : out.tables) {
                if (t.scale > 0) scales.push_back(t.scale);
            }
            if (!scales.empty()) {
                std::sort(scales.begin(), scales.end());
                scale = scales[scales.size() / 2];
                spdlog::info("Estimated the chunk halo scale from the prior segments: {:.3f} "
                             "(h = 6 x scale = {:.2f}).", scale, 6.0 * scale);
            }
        }
    }
    if (halo_from_scale && scale <= 0) {
        throw std::runtime_error(
            "the chunk halo is h = 6 x scale, but the scale is not known before loading: pass "
            "--scale, a --global-params file with a scale, or a column prior (the scale is then "
            "estimated from the prior segments).");
    }
    // The initial cells per core molecule of the chunked pieces: the planner's
    // per-cell term. The fits compute the piece's `n_cells_init` from the prior
    // counts (or the CLI default without a prior column) and give every chunk
    // its share by row count, so the piece's ratio bounds every chunk's.
    std::int64_t above_mass = 0;
    std::vector<std::int64_t> above_masses;
    for (int c : above) {
        std::int64_t mass = 0;
        for (std::size_t b = 0; b < tissue.plan_grid.mass.size(); ++b) {
            if (tissue.plan_grid.component[b] == c) mass += tissue.plan_grid.mass[b];
        }
        above_masses.push_back(mass);
        above_mass += mass;
    }
    double cells_per_row = 0.0;
    for (std::size_t ci = 0; ci < above.size(); ++ci) {
        const int c = above[ci];
        const std::int64_t mass = above_masses[ci];
        if (mass <= 0) continue;
        std::vector<std::int64_t> prior_counts;
        bool has_counts = false;
        for (const auto& t : out.tables) {
            if (t.component != c) continue;
            prior_counts = t.prior_counts;
            has_counts = !prior_counts.empty();
        }
        if (has_counts) {
            // The tables pass counts the unassigned rows once for the whole
            // input (they carry no prior label to split by); the piece's share
            // is proportional to its molecules. The fits' piece_n_cells_init
            // reads the same number from the stored rows.
            if (prior_counts.empty()) prior_counts.push_back(0);
            prior_counts[0] = above_mass > 0
                ? static_cast<std::int64_t>(std::llround(
                      static_cast<double>(out.table_info.unassigned_prior_rows) *
                      static_cast<double>(mass) / static_cast<double>(above_mass)))
                : 0;
        }
        const int cells = has_counts
            ? piece_n_cells_init(mass, prior_counts, opts.molecules.min_molecules_per_cell)
            : default_param_value("n_cells_init", opts.molecules.min_molecules_per_cell, mass);
        const double ratio = static_cast<double>(cells) / static_cast<double>(mass);
        if (ratio > cells_per_row) {
            cells_per_row = ratio;
            const std::int64_t active = has_counts ? static_cast<std::int64_t>(std::count_if(
                prior_counts.begin() + std::min<std::size_t>(1, prior_counts.size()),
                prior_counts.end(), [](std::int64_t n) { return n > 0; })) : 0;
            spdlog::info("Chunk plan: piece {} has {} molecules and {} initial cells ({:.4f} per "
                         "molecule{}).", c, format_count(mass), format_count(cells), ratio,
                         has_counts ? ", " + format_count(active) + " prior label(s), " +
                                          format_count(prior_counts.empty() ? 0 : prior_counts[0]) +
                                          " unassigned molecules"
                                    : ", the CLI default without a prior column");
        }
    }
    std::int64_t core_cap = option_core_cap;
    std::int64_t row_cap = chunk_row_cap(static_cast<double>(opts.chunks.memory_limit),
                                         cells_per_row, tissue.n_dims, tissue.n_genes);
    if (!opts.chunks.force_single && row_cap < 1) {
        // The limit does not cover a stage's fixed part and one row: every
        // chunk would be one molecule and the run would exceed the limit.
        const ChunkMinMemoryLimit need = chunk_min_memory_limit(
            1, cells_per_row, tissue.n_dims, tissue.n_genes);
        const std::int64_t mib = 1LL << 20;
        throw std::runtime_error(
            "--memory-limit " + format_bytes(static_cast<double>(opts.chunks.memory_limit)) +
            " is below the smallest workable limit " + format_count(need.bytes) +
            " B for this dataset (" + format_count(tissue.n_genes) + " genes, " +
            std::to_string(tissue.n_dims) + "D): the " + need.stage->stage + " stage needs " +
            format_bytes(need.fixed_bytes) + " before the first row, then " +
            format_count(static_cast<std::int64_t>(need.stage->bytes_per_row)) +
            " B per row. Use --memory-limit " + std::to_string((need.bytes + mib - 1) / mib) +
            "M or more, or --no-chunks.");
    }
    if (!opts.chunks.force_single) {
        // An explicit --chunk-size is the user's core budget; otherwise the
        // limit's cap, with the per-cell term, is.
        if (opts.chunks.molecules <= 0) {
            core_cap = chunk_core_cap(static_cast<double>(opts.chunks.memory_limit),
                                      kChunkHaloReserve, cells_per_row, tissue.n_dims,
                                      tissue.n_genes);
        }
        plan_budget = core_cap;
        plan_row_cap = row_cap;
        const std::vector<int> still_above = components_above_budget(tissue.plan_grid, plan_budget);
        if (still_above.empty()) {
            // The per-cell term brought the cap above every piece: it fits the
            // limit as it is.
            out.needed = false;
            return out;
        }
        above = still_above;
    }
    const std::int64_t target = exact_balance
        ? 0
        : std::max<std::int64_t>(
              1, static_cast<std::int64_t>(std::llround(
                     opts.chunks.target * static_cast<double>(core_cap))));
    const std::int64_t plan_target = opts.chunks.force_single ? 0 : target;
    ChunkParams params;
    params.molecule_budget = plan_budget;
    params.target_molecules = plan_target;
    params.row_budget = plan_row_cap;
    params.exact_balance = exact_balance;
    // Every piece of the dataset goes through this path (the small ones as a
    // single chunk), so that a run with one big and one small piece writes all
    // of its outputs here.
    params.chunk_every_component = true;
    params.bin_um = 16.0;
    params.halo_um = opts.chunks.halo > 0 ? opts.chunks.halo : -1.0;
    params.shared_parameters = opts.chunks.shared_parameters;
    params.seam = opts.chunks.planner != "shape";
    params.prior_cells = opts.chunks.prior_cells;
    if (!opts.chunks.force_single) {
        const std::int64_t cap_cells = static_cast<std::int64_t>(
            std::ceil(cells_per_row * static_cast<double>(row_cap)));
        const ChunkStageModel& binding =
            chunk_peak_stage(row_cap, cap_cells, tissue.n_dims, tissue.n_genes);
        spdlog::info(
            "Chunk cap: memory limit {} -> {} rows of a chunk ({:.4f} initial cells per "
            "molecule; the {} stage: {} + {:.0f} B per row + {:.0f} B per initial cell, the "
            "largest per-chunk stage), core cap {} ({}% halo reserve){}.",
            format_bytes(static_cast<double>(opts.chunks.memory_limit)),
            format_count(row_cap), cells_per_row, binding.stage,
            format_bytes(binding.base_bytes), binding.bytes_per_row, binding.bytes_per_cell,
            format_count(core_cap), static_cast<int>(std::llround(100.0 * kChunkHaloReserve)),
            exact_balance ? ", exact balance (minimal chunk count)"
                          : ", soft target " + format_count(plan_target) + " molecules");
    }
    // The prior cells of the chunked pieces: the snapping and the seam cost
    // read them from the table geometry of the same pass.
    ChunkPriorInput prior_input;
    if (need_prior_cells && out.has_tables) {
        prior_input = collect_chunk_prior_cells(out.tables,
                                                out.table_info.unassigned_prior_rows);
        // The table geometry was only needed to build the planner input; the
        // store reads the gene/prior tables and the plan's assignments.
        for (auto& table : out.tables) {
            table.prior_geometry = ChunkPriorGeometry{};
            table.prior_geometry_set = false;
        }
    }
    out.plan = plan_chunks(tissue.plan_grid, params, scale, planner,
                           prior_input.cells.empty() ? nullptr : &prior_input);
    if (!opts.chunks.force_single && plan_row_cap > 0 &&
        out.plan.largest_chunk_molecules() > plan_row_cap) {
        // The core cap is not above the halo scale: after the post-halo splits a
        // chunk still holds more rows than the limit allows, and every further
        // split only adds halo.
        const std::int64_t largest = out.plan.largest_chunk_molecules();
        const ChunkMinMemoryLimit need = chunk_min_memory_limit(
            largest, cells_per_row, tissue.n_dims, tissue.n_genes);
        const std::int64_t mib = 1LL << 20;
        throw std::runtime_error(
            "--memory-limit " + format_bytes(static_cast<double>(opts.chunks.memory_limit)) +
            " is too small for this dataset: its row cap is " + format_count(plan_row_cap) +
            " molecules per chunk, but with a halo of " + format_count(
                static_cast<std::int64_t>(std::llround(out.plan.halo_um))) +
            " um the largest chunk of the plan (core + halo) holds " + format_count(largest) +
            " (" + format_count(static_cast<std::int64_t>(out.plan.chunks.size())) +
            " chunks). A limit of " + std::to_string((need.bytes + mib - 1) / mib) +
            "M holds it; use that or more (a larger limit gives larger and fewer chunks), "
            "or --no-chunks.");
    }
    if (opts.chunks.force_single) {
        out.plan.notes.push_back(
            "forced single chunk per piece (--chunks-force): the budget is not applied");
    }
    // Molecule counts and boxes of the piece, for the store and diagnostics.
    std::vector<std::int64_t> masses(
        static_cast<std::size_t>(std::max<int>(tissue.det.map.n_components, 1)) + 1, 0);
    for (std::size_t b = 0; b < tissue.plan_grid.mass.size(); ++b) {
        const std::int32_t c = tissue.plan_grid.component[b];
        if (c > 0 && static_cast<std::size_t>(c) < masses.size()) {
            masses[static_cast<std::size_t>(c)] += tissue.plan_grid.mass[b];
        }
    }
    for (auto& t : out.tables) {
        if (static_cast<std::size_t>(t.component) < masses.size()) {
            t.n_molecules = masses[static_cast<std::size_t>(t.component)];
        }
        if (t.scale <= 0) t.scale = scale;
        std::int64_t i0 = tissue.plan_grid.nx, j0 = tissue.plan_grid.ny, i1 = 0, j1 = 0;
        for (std::int64_t j = 0; j < tissue.plan_grid.ny; ++j) {
            for (std::int64_t i = 0; i < tissue.plan_grid.nx; ++i) {
                const std::size_t b = static_cast<std::size_t>(j * tissue.plan_grid.nx + i);
                if (tissue.plan_grid.component[b] != t.component ||
                    tissue.plan_grid.mass[b] <= 0) continue;
                i0 = std::min(i0, i); i1 = std::max(i1, i + 1);
                j0 = std::min(j0, j); j1 = std::max(j1, j + 1);
            }
        }
        t.x_min = (static_cast<double>(tissue.plan_grid.origin_x + i0)) * tissue.plan_grid.bin_um;
        t.x_max = (static_cast<double>(tissue.plan_grid.origin_x + i1)) * tissue.plan_grid.bin_um;
        t.y_min = (static_cast<double>(tissue.plan_grid.origin_y + j0)) * tissue.plan_grid.bin_um;
        t.y_max = (static_cast<double>(tissue.plan_grid.origin_y + j1)) * tissue.plan_grid.bin_um;
    }
    // The peak of every chunk by the chunk model: the chunk's share of the
    // piece's initial cells and the binding stage (core + halo rows).
    predict_chunk_peaks(out.plan, tissue.n_genes, tissue.n_dims, n_threads, ncv_method != "no", plot,
                        opts.segmentation, cells_per_row);
    if (log_table) {
        spdlog::info("{}", chunk_summary(out.plan));
        const std::string prior_line = chunk_prior_cells_summary(out.plan);
        if (!prior_line.empty()) spdlog::info("{}", prior_line);
        for (const auto& line : format_chunk_table(out.plan)) spdlog::info("{}", line);
        for (const auto& line : format_chunk_em_residency(out.plan, opts.segmentation.n_clusters,
                                                          opts.chunks.memory_limit))
            spdlog::info("{}", line);
    }
    for (const auto& note : out.plan.notes) spdlog::warn("Chunk plan: {}", note);
    const MemoryBudget budget = query_memory_budget();
    const std::int64_t largest = out.plan.chunks.empty() ? 0
        : std::max_element(out.plan.chunks.begin(), out.plan.chunks.end(),
            [](const ChunkInfo& a, const ChunkInfo& b) {
                return a.predicted_peak_bytes < b.predicted_peak_bytes;
            })->predicted_peak_bytes;
    if (budget.known && !opts.chunks.force_single &&
        static_cast<double>(opts.chunks.memory_limit) > budget.available_bytes) {
        spdlog::warn("Chunk plan: --memory-limit is {} but the machine has {} available; a chunk "
                     "that reaches the limit may not fit.",
                     format_bytes(static_cast<double>(opts.chunks.memory_limit)),
                     format_bytes(budget.available_bytes));
    }
    if (budget.known && largest > 0 && static_cast<double>(largest) > budget.available_bytes) {
        spdlog::warn("Chunk plan: the largest chunk is predicted to peak at {} against {} "
                     "available; use a smaller --memory-limit or --chunk-size.",
                     format_bytes(static_cast<double>(largest)),
                     format_bytes(budget.available_bytes));
    }
    if (largest > 0 && static_cast<double>(largest) > static_cast<double>(opts.chunks.memory_limit)) {
        spdlog::warn("Chunk plan: the largest chunk is predicted to peak at {} above the memory "
                     "limit of {}; this chunk may exceed the limit.",
                     format_bytes(static_cast<double>(largest)),
                     format_bytes(static_cast<double>(opts.chunks.memory_limit)));
    }
    return out;
}

/// Write the store of a prepared plan and refresh components.json / .png with
/// the chunk layout. Returns the store metadata.
static ChunkStoreMeta store_chunks(
    const TissueComponents& tissue,
    const ChunkPreparation& chunks,
    const std::string& coordinates,
    RunOptions& opts,
    const std::string& output
) {
    ChunkScanSpec spec;
    spec.input = coordinates;
    spec.molecules = opts.molecules;
    spec.prior = opts.prior;
    spec.components = tissue.det.map;
    for (const auto& c : chunks.plan.chunks) {
        if (std::find(spec.chunked_components.begin(), spec.chunked_components.end(),
                      c.component) == spec.chunked_components.end()) {
            spec.chunked_components.push_back(c.component);
        }
    }
    spec.min_molecules_per_segment = opts.prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
    spec.need_prior_counts = opts.prior.type == PriorInputType::Column;
    spec.expected_counts = opts.segmentation.expected_counts;
    const std::string dir = opts.chunks.scratch.empty()
        ? (std::filesystem::path(output) / "chunks").string()
        : opts.chunks.scratch;
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("Chunk store: writing the core and halo rows of {} chunk(s) into '{}'...",
                 chunks.plan.chunks.size(), dir);
    ChunkStoreMeta meta = write_chunk_store(chunks.plan, spec, chunks.tables, chunks.table_info,
                                            dir);
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("Chunk store written: {} rows ({} core, {} halo), {}, {:.1f} s.",
                 format_count(meta.n_molecules),
                 format_count(std::accumulate(meta.chunks.begin(), meta.chunks.end(), std::int64_t{0},
                     [](std::int64_t s, const ChunkStoreChunk& c) { return s + c.core_rows; })),
                 format_count(std::accumulate(meta.chunks.begin(), meta.chunks.end(), std::int64_t{0},
                     [](std::int64_t s, const ChunkStoreChunk& c) { return s + c.halo_rows; })),
                 format_bytes(static_cast<double>(meta.scratch_bytes)), seconds);
    write_text_file_atomically((std::filesystem::path(output) / "components.json").string(),
                               components_json(tissue.det, tissue.peaks, &chunks.plan));
    const std::vector<std::uint8_t> png = chunks_png(tissue.det, chunks.plan);
    write_text_file_atomically((std::filesystem::path(output) / "components.png").string(),
                               std::string(png.begin(), png.end()));
    return meta;
}

/// Apply `--crop auto[:N]` to the molecule input options.
///
/// The chosen window is written into the coordinate bounds, so loading, the
/// prior and the parameter dump all see the same explicit bounds.
static AutoCropResult apply_auto_crop(
    const std::string& path,
    const std::string& spec,
    RunOptions& opts,
    bool written_to_dump = false
) {
    AutoCropRequest request = parse_crop_spec(spec);
    spdlog::info("Choosing an automatic crop of about {} molecules from '{}'...",
                 request.target_molecules, path);
    AutoCropResult crop = select_auto_crop(path, opts.molecules, request);
    spdlog::info("{}", format_auto_crop(crop));
    if (!crop.cropped) return crop;

    std::tie(opts.molecules.x_min, opts.molecules.x_max,
             opts.molecules.y_min, opts.molecules.y_max) =
        std::tuple{crop.x_min, crop.x_max, crop.y_min, crop.y_max};
    if (crop.is_3d) {
        std::tie(opts.molecules.z_min, opts.molecules.z_max) = std::tuple{crop.z_min, crop.z_max};
    }
    spdlog::info("Auto crop bounds{}: {}", written_to_dump ? " (recorded in the params dump)" : "",
                 auto_crop_bounds_args(crop));
    return crop;
}

/// Coordinate bounds of a parameter dump (the `[molecules]` x_min ... z_max
/// keys); false unless all six are present and parse.
static bool read_dump_bounds(const std::string& params_text, MoleculeInputOptions& bounds) {
    const auto values = parse_section_values(params_text);
    const std::pair<const char*, double*> keys[] = {
        {"x_min", &bounds.x_min}, {"x_max", &bounds.x_max}, {"y_min", &bounds.y_min},
        {"y_max", &bounds.y_max}, {"z_min", &bounds.z_min}, {"z_max", &bounds.z_max}};
    for (const auto& [name, target] : keys) {
        const auto it = values.find(std::string("molecules.") + name);
        if (it == values.end()) return false;
        try {
            *target = std::stod(it->second);
        } catch (const std::exception&) {
            return false;
        }
    }
    return true;
}

/// `--crop auto[:N]` of `run`: picks the window, or, when resuming, reuses the
/// bounds recorded in the checkpoint so that the resumed run sees exactly the
/// molecules of the interrupted one.
static void apply_run_crop(
    const std::string& path,
    const std::string& spec,
    RunOptions& opts,
    const RunCheckpoints& checkpoints
) {
    const std::string saved = checkpoints.resumable_params();
    MoleculeInputOptions bounds = opts.molecules;
    if (!saved.empty() && read_dump_bounds(saved, bounds)) {
        std::tie(opts.molecules.x_min, opts.molecules.x_max,
                 opts.molecules.y_min, opts.molecules.y_max,
                 opts.molecules.z_min, opts.molecules.z_max) =
            std::tuple{bounds.x_min, bounds.x_max, bounds.y_min, bounds.y_max,
                       bounds.z_min, bounds.z_max};
        spdlog::info("--crop {}: resuming, so the window is not chosen again; using the bounds of "
                     "the checkpoint: x [{}, {}], y [{}, {}], z [{}, {}]", spec,
                     bounds.x_min, bounds.x_max, bounds.y_min, bounds.y_max, bounds.z_min, bounds.z_max);
        return;
    }
    apply_auto_crop(path, spec, opts, /*written_to_dump=*/true);
}

// ============================================================================
// Subcommand: run
// ============================================================================

/// Exit code of a run that wrote all core outputs but where an optional
/// stage (NCV colors, polygons, HTML reports) failed.
constexpr int kExitCompletedWithErrors = 3;

struct RunArgs {
    std::string output;
    OutputStyle output_style = OutputStyle::Legacy;
    bool plot = false;
    bool skip_ncv_color = false;
    std::string polygon_format;
    std::string count_matrix_format;
    std::string crop;   ///< --crop auto[:N]; empty = none
    /// Messages for the log file (logged once it is open), e.g. what a
    /// platform flag detected.
    std::vector<std::string> notes;
};

/// NCV colours of `--ncv-method fast` (see ncv_fast.h), in the molecule order
/// of `data`; `pos` is its position matrix, released on the way. `graph` is
/// the molecule graph to average over; without one, the segmentation graph is
/// built here from `pos` (same edges, filter and weights as
/// build_molecule_graph_compact) and released before the colour-map step.
template<class IdxT>
static std::vector<std::string> compute_fast_ncv_colors(
    const MoleculeData& data,
    Eigen::MatrixXd pos,
    int k_neighbors,
    const NcvProjectedModel* shared_model,
    const MoleculeGraph<IdxT>* graph
) {
    double dist_floor = -1.0;
    const int gene_k = std::max(k_neighbors, 1);
    const int anchors = fast_ncv_basis_anchors(data.n_molecules(), gene_k);
    spdlog::info("NCV colours (fast): gene vectors from k_g={} neighbours (NCV k={}); "
                 "{} basis anchors x {} = {:.3g}M pairs.",
                 gene_k, k_neighbors, anchors, gene_k,
                 static_cast<double>(anchors) * gene_k / 1e6);
    Eigen::MatrixXf gene_vecs = fast_ncv_gene_vectors(
        pos, data.gene, data.n_genes(), data.confidence, gene_k, anchors,
        shared_model, &dist_floor);
    if (gene_vecs.cols() == 0) {
        spdlog::warn("NCV colours (fast): no gene vectors (too few basis anchors); all molecules are grey.");
        return std::vector<std::string>(static_cast<std::size_t>(data.n_molecules()), "#808080");
    }
    if (!(dist_floor > 0)) dist_floor = neighborhood_distance_floor(pos);

    spdlog::info("NCV colours (fast): embedding the gene vectors into 3-D...");
    const std::vector<std::int64_t> gene_counts = gene_molecule_counts(data.gene, data.n_genes());
    FastNcvGeneCoordinates gene_coords = fast_ncv_gene_coordinates(gene_vecs, gene_counts, 42);
    gene_vecs = Eigen::MatrixXf();
    // The basis fit's count matrices are freed: hand their pages back before
    // the graph is built (it is the peak of this stage).
    release_free_heap();
    spdlog::info("NCV colours (fast): {} gene coordinates from {} ({} genes without a vector).",
                 gene_coords.n_used, gene_coords.pca ? "PCA" : "UMAP",
                 data.n_genes() - gene_coords.n_used);

    // The target of the calibration is the last reader of the position
    // matrix: the graph is built from it below (or it is released), and the
    // calibration rounds read the molecule coordinates.
    FastNcvCalibration cal = fast_ncv_calibration_target(pos, k_neighbors, dist_floor);
    MoleculeGraph<IdxT> own_graph;
    if (graph == nullptr) {
        spdlog::info("NCV colours (fast): building the molecule graph...");
        // Duplicate coordinates are jittered with the global generator; keep
        // its state, so that nothing after this step changes.
        Xoshiro256pp& rng = global_xoshiro_rng();
        const auto rng_state = rng.state();
        {
            const AdjacencyResult<IdxT> edges = adjacency_list<IdxT>(
                std::move(pos), /*filter=*/true, /*n_mads=*/2.0, /*k_adj=*/5, AdjacencyType::Auto);
            own_graph = build_molecule_graph_compact_from_edges<IdxT>(edges, data.n_molecules());
        }
        rng.set_state(rng_state);
        graph = &own_graph;
    }
    pos = Eigen::MatrixXd();
    release_free_heap();

    spdlog::info("NCV colours (fast): calibrating the number of averaging rounds...");
    static const std::vector<double> kNoZ;
    calibrate_fast_ncv_rounds<IdxT>(*graph, data.x, data.y, data.n_dims() == 3 ? data.z : kNoZ, cal);
    const double ratio = cal.target_spread > 0 ? cal.graph_spread / cal.target_spread : 0.0;
    spdlog::info("NCV colours (fast): T={} averaging rounds; mean squared spread {:.4g} (averaging) vs "
                 "{:.4g} (k={} neighbourhood), ratio {:.3f}, over {} molecules.",
                 cal.rounds, cal.graph_spread, cal.target_spread, k_neighbors, ratio, cal.sample_size);
    if (cal.overshoot) {
        spdlog::warn("NCV colours (fast): one averaging round already spreads {:.1f}x wider than the "
                     "k={} neighbourhood (sparse data whose graph edges cross gaps); using T=1. "
                     "--ncv-method full follows the neighbourhood exactly.", ratio, k_neighbors);
    } else if (cal.capped) {
        spdlog::info("NCV colours (fast): the neighbourhood spread is not reached within {} rounds; "
                     "using T={}.", kFastNcvMaxRounds, cal.rounds);
    }

    spdlog::info("NCV colours (fast): averaging the gene coordinates over the molecule graph...");
    FastNcvAverageStats avg_stats;
    Eigen::MatrixXf averaged = average_gene_coordinates<IdxT>(
        *graph, data.gene, gene_coords, cal.rounds, &avg_stats);
    spdlog::info("NCV colours (fast): the averaging keeps {:.1f}% of the gene-coordinate variance "
                 "(sd ratio per axis {:.2f} / {:.2f} / {:.2f}).", 100.0 * avg_stats.kept(),
                 std::sqrt(avg_stats.end_var(0) / std::max(avg_stats.start_var(0), 1e-300)),
                 std::sqrt(avg_stats.end_var(1) / std::max(avg_stats.start_var(1), 1e-300)),
                 std::sqrt(avg_stats.end_var(2) / std::max(avg_stats.start_var(2), 1e-300)));
    own_graph = MoleculeGraph<IdxT>();
    release_free_heap();

    const FastNcvColourMap map = fit_fast_ncv_colour_map(
        averaged, kFastNcvLabL0, kFastNcvGamutOutsideShare);
    Eigen::MatrixXd lab = apply_fast_ncv_colour_map(averaged, map);
    averaged = Eigen::MatrixXf();
    const double outside = fast_ncv_outside_gamut_share(lab);
    std::vector<std::string> colors = embedding_to_hex(lab);
    spdlog::info("NCV colours (fast): Lab map rotated by {} deg, L sign {:+d}, shared scale {:.6g}; "
                 "{:.1f}% of the molecules outside sRGB before clipping (target <= {:g}%).",
                 map.angle_degrees, map.light_sign, map.scale, 100.0 * outside,
                 100.0 * kFastNcvGamutOutsideShare);
    return colors;
}


/// What one segmentation produced: the numbers of a split run's merge,
/// run_info.json and overview report.
struct SegmentationSummary {
    std::int64_t n_molecules = 0;
    int n_genes = 0;
    int n_dims = 2;
    int n_cells = 0;
    int max_cell_label = 0;   ///< largest cell number in the outputs (at least n_cells)
    double scale = 0;
    std::string scale_std;
    int n_cells_init = 0;
    int n_iters = 0;          ///< iterations run (the cap or the fixed number)
    double seconds = 0;
};

/// Reorder a recorded profile trajectory from the source run's gene names to
/// this run's gene ids. A gene that the source file does not contain gets a
/// uniform profile column, so a chunk with a smaller gene list can still use
/// the tissue piece's parameters.
static std::vector<Eigen::MatrixXd> remap_profile_trajectory(
    const ProfileTrajectory& trajectory,
    const std::vector<std::string>& run_gene_names,
    int n_clusters
) {
    if (trajectory.steps.empty())
        throw std::invalid_argument("global params: the cluster-profile trajectory is empty");
    std::unordered_map<std::string, int> source_index;
    source_index.reserve(trajectory.gene_names.size());
    for (int i = 0; i < static_cast<int>(trajectory.gene_names.size()); ++i)
        source_index.emplace(trajectory.gene_names[static_cast<std::size_t>(i)], i);

    const int n_genes = static_cast<int>(run_gene_names.size());
    const double fallback = 1.0 / std::max(1, n_genes);
    std::vector<int> source_column(static_cast<std::size_t>(n_genes), -1);
    for (int g = 0; g < n_genes; ++g) {
        const auto it = source_index.find(run_gene_names[static_cast<std::size_t>(g)]);
        if (it != source_index.end()) source_column[static_cast<std::size_t>(g)] = it->second;
    }

    std::vector<Eigen::MatrixXd> mapped;
    mapped.reserve(trajectory.steps.size());
    for (const auto& step : trajectory.steps) {
        if (step.rows() != n_clusters) {
            throw std::invalid_argument(
                "global params: the cluster-profile trajectory has " +
                std::to_string(step.rows()) + " clusters, this run uses " +
                std::to_string(n_clusters) + " (--n-clusters)");
        }
        if (step.cols() != static_cast<Eigen::Index>(trajectory.gene_names.size())) {
            throw std::invalid_argument(
                "global params: a cluster-profile step has " + std::to_string(step.cols()) +
                " genes, the file lists " + std::to_string(trajectory.gene_names.size()));
        }
        Eigen::MatrixXd out(n_clusters, n_genes);
        for (int g = 0; g < n_genes; ++g) {
            const int src = source_column[static_cast<std::size_t>(g)];
            for (int k = 0; k < n_clusters; ++k) {
                out(k, g) = src >= 0 ? step(k, src) : fallback;
            }
        }
        mapped.push_back(std::move(out));
    }
    return mapped;
}

/// Load the molecules of `coordinates` (with the row filters of
/// opts.molecules), segment them and write all outputs into out_paths: the
/// whole run when the dataset is one piece, one component of a split run
/// otherwise. `summary` (optional) receives the numbers of the run.
static int segment_dataset(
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
    const OutputStyle output_style = args.output_style;
    const bool plot = args.plot;
    const std::string& polygon_format = args.polygon_format;
    const std::string& count_matrix_format = args.count_matrix_format;
    const std::string& output = args.output;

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

    std::optional<GlobalParams> injected_global_params;
    if (!opts.segmentation.global_params.empty()) {
        injected_global_params = read_global_params(opts.segmentation.global_params);
        const GlobalParams& gp = *injected_global_params;
        spdlog::info("Read global parameters from '{}' (format version {}): {} genes, scale={}, "
                     "n_cells_init={} for {} molecules, noise model: {}, graph thresholds: {}, "
                     "cluster profiles: {} E-step(s).",
                     opts.segmentation.global_params, gp.version, gp.genes.size(), gp.scale,
                     gp.n_cells_init, gp.molecule_count,
                     gp.noise ? "yes" : "no", gp.graph ? "yes" : "no",
                     gp.cluster_profiles ? gp.cluster_profiles->steps.size() : 0);
    }
    const bool have_global_params = injected_global_params.has_value();

    const bool infer_n_cells_init = opts.segmentation.n_cells_init <= 0;

    // Load prior segmentation if provided
    if (opts.prior.type != PriorInputType::None) {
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

        // Prior diagnostics (pain-points item 2): always report the type, the
        // number of segments, how many molecules carry a prior label and the
        // molecule bounding box. The image loader logs the mask size next to
        // it, so a unit or origin mismatch is visible at a glance.
        const int64_t n_molecules = data.n_molecules();
        int64_t n_with_prior = 0;
        int max_prior_label = 0;
        for (int label : data.prior_segmentation) {
            if (label > 0) ++n_with_prior;
            max_prior_label = std::max(max_prior_label, label);
        }
        int n_prior_segments = 0;
        if (max_prior_label > 0) {
            std::vector<char> seen(static_cast<size_t>(max_prior_label) + 1, 0);
            for (int label : data.prior_segmentation) {
                if (label > 0 && !seen[static_cast<size_t>(label)]) {
                    seen[static_cast<size_t>(label)] = 1;
                    ++n_prior_segments;
                }
            }
        }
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
                to_string(opts.prior.type), n_prior_segments, n_with_prior, n_molecules, pct,
                *min_x, *max_x, *min_y, *max_y, z_bbox);
        }

        // Prior sanity: a prior that covers (almost) no molecules is a unit or
        // coordinate mismatch, not a usable prior. Check it even when -s was
        // given so that a silently ignored prior cannot happen (pain-points A2).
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
    }

    if (have_global_params) {
        const GlobalParams& gp = *injected_global_params;
        if (gp.scale > 0) {
            opts.segmentation.scale = gp.scale;
            opts.segmentation.scale_std = gp.scale_std;
        }
        if (gp.n_cells_init > 0 && gp.molecule_count > 0) {
            const long double scaled =
                static_cast<long double>(gp.n_cells_init) *
                static_cast<long double>(data.n_molecules()) /
                static_cast<long double>(gp.molecule_count);
            opts.segmentation.n_cells_init =
                std::max(1, static_cast<int>(std::llround(scaled)));
        } else if (gp.n_cells_init > 0) {
            opts.segmentation.n_cells_init = gp.n_cells_init;
        }
        spdlog::info("Injecting global parameters: gene list ({} genes, min_molecules_per_gene={}), "
                     "scale={}, scale_std={}, n_cells_init={} (file: {} for {} molecules; this run: {} "
                     "molecules), noise model={}, graph thresholds={}, MRF profile trajectory={}.",
                     gp.genes.size(), gp.min_molecules_per_gene, opts.segmentation.scale,
                     opts.segmentation.scale_std, opts.segmentation.n_cells_init,
                     gp.n_cells_init, gp.molecule_count, data.n_molecules(),
                     gp.noise ? "injected" : "estimated",
                     gp.graph ? "injected" : "estimated",
                     gp.cluster_profiles ? "injected" : "estimated");
    }

    if (infer_n_cells_init && opts.segmentation.n_cells_init <= 0) {
        int inferred_n_cells_init = default_param_value(
            "n_cells_init", opts.molecules.min_molecules_per_cell, data.n_molecules());

        if (!data.prior_segmentation.empty()) {
            int max_label = *std::max_element(data.prior_segmentation.begin(), data.prior_segmentation.end());
            if (max_label > 0) {
                std::vector<int> seg_counts(max_label + 1, 0);
                int n_unassigned = 0;
                for (int lab : data.prior_segmentation) {
                    if (lab > 0) {
                        seg_counts[lab]++;
                    } else {
                        ++n_unassigned;
                    }
                }

                int n_active_prior_segments = 0;
                for (int lab = 1; lab <= max_label; ++lab) {
                    if (seg_counts[lab] > 0) ++n_active_prior_segments;
                }

                if (n_active_prior_segments > 0) {
                    constexpr double prior_segment_multiplier = 2.25;
                    constexpr double unassigned_multiplier = 2.0;
                    int prior_based_n_cells_init = static_cast<int>(std::ceil(
                        prior_segment_multiplier * static_cast<double>(n_active_prior_segments) +
                        unassigned_multiplier * static_cast<double>(n_unassigned) /
                            std::max(opts.molecules.min_molecules_per_cell, 1)
                    ));
                    prior_based_n_cells_init = std::max(prior_based_n_cells_init, n_active_prior_segments);
                    inferred_n_cells_init = std::min(inferred_n_cells_init, prior_based_n_cells_init);

                    spdlog::info( // GCOVR_EXCL_LINE: gcov artifact
                        "Using prior-aware n_cells_init={} (active prior segments={}, unassigned molecules={}, "
                        "default without prior would be {}).",
                        inferred_n_cells_init, n_active_prior_segments, n_unassigned,
                        default_param_value("n_cells_init", opts.molecules.min_molecules_per_cell, data.n_molecules())
                    );
                }
            }
        }

        opts.segmentation.n_cells_init = inferred_n_cells_init;
    }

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
    const CheckpointStage resume_stage = checkpoints.resume_stage();

    double psc = opts.segmentation.prior_segmentation_confidence;

    // Optional stages: a failure is logged and the run goes on with the core outputs.
    int n_optional_failures = 0;
    auto optional_stage = [&](const char* key, const char* stage, const std::string& consequence,
                              const std::function<void()>& fn) {
        set_stage(stage);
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
    };

    // One dispatch on the dimensionality and on the molecule-ID type: 32-bit
    // molecule IDs for up to 2^31 - 1 molecules (the layout, memory and speed
    // of every run that worked before) and 64-bit molecule IDs above, or with
    // BAYSOR_FORCE_WIDE_INDICES=1 (hidden test/benchmark switch). The type is a
    // template parameter of the whole pipeline, so the inner loops have no
    // per-molecule branch. See notes/size-limits/molecule-ids-64.md.
    auto run_pipeline = [&](auto tag, auto idx_tag) {
        constexpr int N = decltype(tag)::value;
        using IdxT = typename decltype(idx_tag)::type;

        // Spatial processing order. A deterministic permutation of the loaded
        // molecules: Morton order of a grid of x/y cells, input row order
        // within a cell. It makes the neighbours of every molecule close in
        // memory, which is what the confidence, graph, E-step, NCV and polygon
        // stages read; the outputs are restored to the input row order below.
        // The order is a function of the loaded molecules only, so a resumed
        // run recomputes exactly the same one. Empty (identity) for degenerate
        // data.
        set_stage("ordering the molecules");
        MoleculeOrderGrid order_grid;
        std::vector<IdxT> processing_order = spatial_molecule_order<IdxT>(data, &order_grid);
        if (!processing_order.empty()) {
            permute_molecules(data, processing_order);
            spdlog::info("Processing molecules in spatial (Morton) order: cells of {:.4g} "
                         "coordinate units, about {} molecules per cell.",
                         order_grid.cell, static_cast<std::int64_t>(kMoleculesPerMortonCell));
        } else {
            spdlog::info("Processing molecules in input order (fewer than 2 molecules, or all "
                         "at one point).");
        }

        set_stage("confidence estimation");
        const NoiseParams* fixed_noise =
            (have_global_params && injected_global_params->noise)
                ? &*injected_global_params->noise : nullptr;
        if (fixed_noise) {
            spdlog::info("Estimating confidence with the injected noise model...");
        } else {
            spdlog::info("Estimating confidence...");
        }
        auto conf_details = estimate_confidence_details<IdxT>(
            data, opts.molecules.confidence_nn_id, psc, fixed_noise);
        data.confidence.resize(static_cast<std::size_t>(data.n_molecules()));
        for (std::int64_t i = 0; i < data.n_molecules(); ++i) {
            data.confidence[static_cast<std::size_t>(i)] =
                conf_details.fit_result.assignment_probs(i, 0);
        }

        // Scale/unit sanity (pain-points item 3). The signal nearest-neighbour
        // distance is in coordinate units, so its ratio to `scale` exposes a
        // pixel/micron mix-up; the implied molecules per cell catches a scale that
        // is orders of magnitude away from `-m`.
        {
            std::vector<double> signal_dists;
            const std::int64_t n_fit =
                static_cast<std::int64_t>(conf_details.fit_result.assignment.size());
            for (std::int64_t i = 0; i < n_fit; ++i) {
                if (conf_details.fit_result.assignment[static_cast<std::size_t>(i)] == 1) {
                    signal_dists.push_back(conf_details.edge_lengths[static_cast<std::size_t>(i)]);
                }
            }
            double median_signal_nn = 0.0;
            if (!signal_dists.empty()) {
                const std::size_t mid = signal_dists.size() / 2;
                std::nth_element(signal_dists.begin(), signal_dists.begin() + mid, signal_dists.end());
                median_signal_nn = signal_dists[mid];
                if (signal_dists.size() % 2 == 0) {
                    const double upper = median_signal_nn;
                    std::nth_element(signal_dists.begin(), signal_dists.begin() + mid - 1,
                                     signal_dists.begin() + mid);
                    median_signal_nn = 0.5 * (upper + signal_dists[mid - 1]);
                }
            } else if (conf_details.fit_result.signal_mu > 0) {
                median_signal_nn = conf_details.fit_result.signal_mu;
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

        // The per-molecule arrays of the confidence fit (posterior, hard call) are
        // not read again; the reports use the edge lengths and the fitted
        // parameters. Release them before the graph stage.
        conf_details.fit_result.assignment_probs = Eigen::MatrixXd();
        std::vector<int>().swap(conf_details.fit_result.assignment);
        // The nearest-neighbour distances were read by the check above; only
        // the HTML report reads them again.
        if (!plot) std::vector<double>().swap(conf_details.edge_lengths);

        // Build molecule adjacency graph (MRF), reusing the Delaunay edges of the
        // confidence step. Not needed when the segmentation is restored.
        MoleculeGraph<IdxT> adj_list;
        GraphParams graph_params;  // the thresholds this run used (for --save-global-params)
        bool have_graph_params = false;
        if (resume_stage != CheckpointStage::BmmFinal) {
            set_stage("building the molecule graph");
            const GraphParams* fixed_graph =
                (have_global_params && injected_global_params->graph)
                    ? &*injected_global_params->graph : nullptr;
            if (fixed_graph) {
                spdlog::info("Building molecule graph with the injected thresholds...");
                if (fixed_noise) {
                    // The confidence stage did not build its unfiltered
                    // adjacency, so consume the duplicate-point jitter draws
                    // it would have made: a dataset with duplicate
                    // coordinates then gets exactly the graph of the run that
                    // wrote the parameters.
                    replay_confidence_jitter_rng(data.position_matrix());
                    adj_list = build_molecule_graph_compact<IdxT>(
                        data, /*filter=*/true, AdjacencyType::Auto,
                        std::nullopt, fixed_graph, &graph_params);
                } else {
                    // The confidence stage already built (and paid for) the
                    // adjacency; filter it with the injected thresholds.
                    adj_list = build_molecule_graph_compact<IdxT>(
                        data, /*filter=*/true, AdjacencyType::Auto,
                        std::move(conf_details.adjacency), fixed_graph, &graph_params);
                }
            } else if (fixed_noise) {
                // Injected noise but no graph thresholds in the file: build
                // the graph from this run's coordinates, after the RNG draws
                // the skipped confidence adjacency would have made.
                spdlog::info("Building molecule graph...");
                replay_confidence_jitter_rng(data.position_matrix());
                adj_list = build_molecule_graph_compact<IdxT>(
                    data, /*filter=*/true, AdjacencyType::Auto,
                    std::nullopt, nullptr, &graph_params);
            } else {
                spdlog::info("Building molecule graph...");
                adj_list = build_molecule_graph_compact<IdxT>(
                    data, /*filter=*/true, AdjacencyType::Auto,
                    std::move(conf_details.adjacency), nullptr, &graph_params);
            }
            have_graph_params = true;
            // The graph build frees a second adjacency, a position matrix and the
            // edge temporaries of the filter; hand those pages back before the
            // segmentation allocates its own.
            release_free_heap();
        }

        int min_mols     = opts.molecules.min_molecules_per_cell;
        int n_iters   = opts.segmentation.iters;
        double scale  = opts.segmentation.scale;
        int n_cells   = opts.segmentation.n_cells_init;
        const std::string& scale_std = opts.segmentation.scale_std;

        // Optional molecule clustering (pre-segmentation cell type assignment).
        // Produces a coarse compatibility prior for segmentation; the default
        // ICA/MRF path matches Julia, while alternative methods plug into the
        // same dispatcher and downstream contract.
        std::optional<ClusteringResult> clustering_result;
        ClusteringOptions clustering_opts;
        clustering_opts.method = opts.segmentation.cluster_method;
        clustering_opts.n_clusters = opts.segmentation.n_clusters;
        clustering_opts.resolution = opts.segmentation.cluster_resolution;
        clustering_opts.graph_k = opts.segmentation.cluster_graph_k;
        clustering_opts.spatial_k = opts.plotting.gene_composition_neighborhood;
        clustering_opts.n_dims = opts.segmentation.cluster_n_dims;
        clustering_opts.basis_sample_size = opts.segmentation.cluster_basis_sample_size;
        const bool graph_clustering =
            clustering_opts.method == ClusterMethod::Louvain ||
            clustering_opts.method == ClusterMethod::Leiden;

        // A recorded MRF trajectory is replayed exactly; without one the EM
        // estimates its own profiles. The trajectory is recorded only when a
        // parameters file is written.
        std::vector<Eigen::MatrixXd> injected_trajectory;
        std::vector<Eigen::MatrixXd> recorded_trajectory;
        if (!graph_clustering &&
            clustering_opts.method == ClusterMethod::Mrf &&
            have_global_params && injected_global_params->cluster_profiles) {
            injected_trajectory = remap_profile_trajectory(
                *injected_global_params->cluster_profiles, data.gene_names,
                clustering_opts.n_clusters);
            clustering_opts.fixed_trajectory = &injected_trajectory;
        }
        if (!opts.segmentation.save_global_params.empty() &&
            !graph_clustering && clustering_opts.method == ClusterMethod::Mrf) {
            clustering_opts.recorded_trajectory = &recorded_trajectory;
        }

        if (resume_stage != CheckpointStage::None) {
            clustering_result = read_clustering_section(checkpoints.reader(), data.n_molecules());
            if (clustering_result && !clustering_result->assignment.empty()) {
                spdlog::info("Molecule clusters restored from the checkpoint.");
            }
        } else {
            const bool run_clustering =
                graph_clustering ||
                (clustering_opts.method == ClusterMethod::Mrf && clustering_opts.n_clusters > 1);

            if (run_clustering) {
                set_stage("molecule clustering");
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
                checkpoints.save(CheckpointStage::Clustering, 0, n_iters, [&](CompressedWriter& w) {
                    write_clustering_section(w, clustering_result);
                });
                run_control::test_interrupt_point("clustering");
            }
        }
        if (run_control::stop_requested()) throw RunInterrupted{run_control::stop_signal()};

        // Write the global parameters before the segmentation: everything a
        // later run needs is known here, and a failed segmentation keeps the
        // file of the parameters that were actually used.
        if (!opts.segmentation.save_global_params.empty()) {
            GlobalParams out;
            out.version = kGlobalParamsVersion;
            out.genes = data.gene_names;
            out.gene_counts.assign(static_cast<std::size_t>(data.n_genes()), 0);
            for (int g : data.gene) {
                if (g >= 1) ++out.gene_counts[static_cast<std::size_t>(g - 1)];
            }
            out.min_molecules_per_gene = opts.molecules.min_molecules_per_gene;
            out.scale = opts.segmentation.scale;
            out.scale_std = opts.segmentation.scale_std;
            out.n_cells_init = opts.segmentation.n_cells_init;
            out.molecule_count = data.n_molecules();
            if (conf_details.fit_result.molecule_count > 0)
                out.noise = conf_details.fit_result.noise_params();
            if (have_graph_params) {
                out.graph = graph_params;
            } else if (have_global_params && injected_global_params->graph) {
                out.graph = injected_global_params->graph;
            }
            if (!recorded_trajectory.empty()) {
                out.cluster_profiles = ProfileTrajectory{data.gene_names, recorded_trajectory};
            } else if (have_global_params && injected_global_params->cluster_profiles) {
                out.cluster_profiles = injected_global_params->cluster_profiles;
            }
            write_global_params(opts.segmentation.save_global_params, out);
            spdlog::info("Saved global parameters to '{}'{} ({} genes, noise model: {}, graph: {}, "
                         "MRF profile steps: {}).",
                         opts.segmentation.save_global_params,
                         out.cluster_profiles ? " and '" +
                             global_params_trajectory_path(opts.segmentation.save_global_params) + "'" : "",
                         out.genes.size(), out.noise ? "yes" : "no", out.graph ? "yes" : "no",
                         out.cluster_profiles ? out.cluster_profiles->steps.size() : 0);
            if (!out.noise || !out.graph ||
                (!out.cluster_profiles && clustering_opts.method == ClusterMethod::Mrf)) {
                spdlog::warn("Some global parameters were not available in this run (restored from a "
                             "checkpoint or a stage that did not run); the file omits them.");
            }
        }

        // The soft assignment matrix (n_clusters x n_molecules) is only read by
        // the clustering itself; the labels and the convergence traces are what
        // the segmentation, the checkpoints and the reports use. Release it before
        // the segmentation so that it does not sit in the later stages.
        if (clustering_result) clustering_result->assignment_probs = Eigen::MatrixXf();
        release_free_heap();

        // Molecule clusters (1-based cluster IDs): the clustering result's own
        // labels, not a copy. During the segmentation they are lent to the BMM
        // state (see below), so nothing may read them while bmm() runs.
        static const std::vector<int> kNoClusters;
        const std::vector<int>& mol_clusters =
            (clustering_result && !clustering_result->assignment.empty()) ? clustering_result->assignment
                                                                         : kNoClusters;
        // Molecule clusters of the cell stats (an input `cluster` column without clustering)
        const std::vector<int>& cluster_per_molecule = mol_clusters.empty() ? data.cluster : mol_clusters;


        SegmentationResult seg;
        // End-of-run stability diagnostics (log + report). Computed from the
        // loop's own traces after bmm() returns; not part of the outputs.
        BmmStabilityStats stability;
        if (resume_stage == CheckpointStage::BmmFinal) {
            seg = read_segmentation_result(checkpoints.reader(), data.n_molecules());
            checkpoints.finish_reading();
            spdlog::info("Segmentation restored from the checkpoint.");
        } else {
            set_stage("segmentation");
            spdlog::info("Initializing BmmData ({}D)...", N);
            // adj_list is not needed afterwards: move it instead of keeping two copies.
            auto bm_data = initialize_bmm_data<N, IdxT>(
                data, std::move(adj_list), n_cells, scale, scale_std, psc, min_mols, /*verbose=*/true);

            // Wire molecule clusters into BmmData: the labels are swapped in for
            // the loop and back right after it (and around the checkpoint
            // write), so that only one copy exists.
            const bool lend_clusters = !mol_clusters.empty();
            auto swap_clusters = [&]() {
                clustering_result->assignment.swap(bm_data.cluster_per_molecule);
            };
            if (lend_clusters) {
                std::vector<int>().swap(bm_data.cluster_per_molecule);
                swap_clusters();
            }

            // initialize_bmm_data gives the loop its own copy of the per-molecule
            // confidence and prior labels. Keep only one copy alive through the
            // segmentation: hand the caller's copy over now and take bm_data's
            // copy back after the loop (the outputs and the reports read it).
            const bool data_had_confidence = !data.confidence.empty();
            const bool data_had_prior = !data.prior_segmentation.empty();
            if (data_had_confidence) std::vector<double>().swap(data.confidence);
            if (data_had_prior) std::vector<int>().swap(data.prior_segmentation);

            // Vote window: fixed 50 iterations (or `n_iters` if smaller),
            // independent of --iters above 50. Explicit --iters 500 keeps
            // the historical depth and the previous default segmentation.
            int history_depth = vote_window_depth(n_iters);

            BmmOptions bmm_options;
            bmm_options.n_iters = n_iters;
            bmm_options.assignment_history_depth = history_depth;
            bmm_options.min_molecules_display = min_mols;
            const bool iters_auto = opts.segmentation.iters_auto;
            if (iters_auto) bmm_options.plateau = PlateauRule{};
            if (resume_stage == CheckpointStage::Bmm) {
                read_bmm_state(checkpoints.reader(), bm_data);
                bmm_options.start_iter = checkpoints.resume_iteration() + 1;
                spdlog::info("Segmentation state restored from the checkpoint; continuing with iteration {}.",
                             bmm_options.start_iter);
            }
            checkpoints.finish_reading();

            // Expected counts: E-step posterior summed over the history window.
            // The window lies after the last BMM checkpoint, so a resumed run
            // rebuilds the sums from scratch (bmm() resets the accumulator).
            std::optional<ExpectedCountsAccumulator> expected_acc;
            if (opts.segmentation.expected_counts) {
                expected_acc.emplace();
                bm_data.expected_counts = &*expected_acc;
            }

            // Periodic checkpoints: every checkpoint_interval, and before the
            // last history_depth iterations (whose assignment history the
            // checkpoints do not store) if a tenth of the interval has passed.
            // With --iters auto the window starts after the iteration at which
            // the plateau rule fires (or at the cap), so that iteration is the
            // last one with a checkpoint.
            const bool checkpoints_on = checkpoints.options().enabled;
            const int cap_checkpoint_iter = n_iters - history_depth;
            auto last_checkpoint_iter = [&]() {
                return (iters_auto && bmm_options.plateau_iter > 0) ? bmm_options.plateau_iter
                                                                  : cap_checkpoint_iter;
            };
            const double interval = checkpoints.options().interval_seconds;
            bmm_options.after_iteration = [&](int iter, bool can_checkpoint) {
                run_control::test_interrupt_point("bmm:" + std::to_string(iter));
                const int last_ckpt = last_checkpoint_iter();
                run_control::set_deferrable(checkpoints_on && iter + 1 <= last_ckpt);
                const bool stop = run_control::stop_requested();
                if (checkpoints_on && can_checkpoint) {
                    const double since = checkpoints.seconds_since_last_save();
                    const bool due = interval > 0 &&
                        (since >= interval || (iter == last_ckpt && since >= interval / 10));
                    if (stop || due) {
                        // save() runs the payload synchronously, before its commit
                        // thread starts: the labels are back in the clustering
                        // result for the write only.
                        checkpoints.save(CheckpointStage::Bmm, iter, n_iters, [&](CompressedWriter& w) {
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

            if (iters_auto) {
                spdlog::info("Running segmentation (--iters auto: stop at a plateau, at most {} iters, "
                             "history_depth={})...", n_iters, history_depth);
            } else {
                spdlog::info("Running segmentation ({} fixed iters, history_depth={})...", // GCOVR_EXCL_LINE: gcov artifact
                             n_iters, history_depth);
            }
            run_control::set_deferrable(checkpoints_on && bmm_options.start_iter <= last_checkpoint_iter());
            // The loop reads its own position matrix; MoleculeData's
            // coordinates are the same values and are not read until bmm()
            // returns (the checkpoints use bm_data and the counts stored at
            // their start). Release them for the loop and restore them from
            // the matrix afterwards. Nothing in between may call
            // data.n_molecules().
            const bool lend_xyz = bm_data.position_data.rows() == data.n_dims() &&
                                  bm_data.position_data.cols() == data.n_molecules();
            if (lend_xyz) {
                std::vector<double>().swap(data.x);
                std::vector<double>().swap(data.y);
                if (N == 3) std::vector<double>().swap(data.z);
                release_free_heap();
            }
            // bmm() releases the assignment history and the loop scratch
            // before it returns: the result stage would otherwise start on top
            // of ~50 bytes per molecule.
            const BmmHistorySummary history_summary = bmm(bm_data, bmm_options);
            if (lend_clusters) swap_clusters();
            if (lend_xyz) {
                const Eigen::MatrixXd& pos = bm_data.position_data;
                const std::size_t n_pos = static_cast<std::size_t>(pos.cols());
                data.x.resize(n_pos);
                data.y.resize(n_pos);
                if (N == 3) data.z.resize(n_pos);
                for (std::size_t i = 0; i < n_pos; ++i) {
                    const auto c = static_cast<Eigen::Index>(i);
                    data.x[i] = pos(0, c);
                    data.y[i] = pos(1, c);
                    if constexpr (N == 3) data.z[i] = pos(2, c);
                }
                bm_data.position_data = Eigen::MatrixXd();
            }
            run_control::set_deferrable(false);
            run_control::test_fail_point("bmm");

            // Give the per-molecule arrays back to MoleculeData (see above).
            if (data_had_confidence) data.confidence = std::move(bm_data.confidence);
            if (data_had_prior) data.prior_segmentation = std::move(bm_data.segment_per_molecule);
            release_free_heap();

            // End-of-run stability: change fraction over the vote window
            // (averaged over whole 3-iteration split periods) and the
            // cell-count drift over the last 100 iterations. Diagnostics only.
            stability = history_summary.stability;
            if (iters_auto) {
                stability.plateau_iter = bmm_options.plateau_iter;
                stability.n_iters_run = bmm_options.end_iter;
                stability.iters_cap = n_iters;
                spdlog::info("{}.", format_auto_stop(stability));
            }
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

            seg = make_segmentation_result(bm_data, history_summary.cell_lifespan);
            seg.stability = stability;

            // The BMM state is not read again after the result is copied out.
            // Release the per-molecule arrays the result stage does not use
            // before the expected-count matrix is built, so that they do not
            // sit under the result stage peak.
            std::vector<double>().swap(bm_data.confidence);
            std::vector<int>().swap(bm_data.cluster_per_molecule);

            // Expected-count matrix (layer `expected`), built now so that the
            // accumulator is released before the output stage. It is part of
            // the post-segmentation checkpoint.
            if (expected_acc) {
                std::unordered_map<int, int> guid_to_cell;
                for (int c = 0; c < seg.n_cells; ++c) guid_to_cell[bm_data.components[c].guid] = c + 1;
                ExpectedCountsParams ec_params;
                // The prior labels were handed back to MoleculeData after the
                // loop; bmm() never modifies them, so this is the loop's copy.
                const std::vector<int>& prior_labels =
                    data_had_prior ? data.prior_segmentation : bm_data.segment_per_molecule;
                ec_params.hard_prior = bm_data.prior_seg_confidence >= 1.0
                                       && !prior_labels.empty();
                const size_t acc_mb = expected_acc->memory_bytes() >> 20;
                seg.expected_counts = expected_count_matrix(
                    *expected_acc, guid_to_cell, bm_data.assignment, bm_data.composition_data,
                    prior_labels, seg.n_cells, data.n_genes(), ec_params);
                bm_data.expected_counts = nullptr;
                expected_acc.reset();
                spdlog::info("Expected counts: {} non-zeros (accumulator {} MB).",
                             count_matrix_nnz(*seg.expected_counts), acc_mb);
            }

            checkpoints.save(CheckpointStage::BmmFinal, n_iters, n_iters, [&](CompressedWriter& w) {
                write_clustering_section(w, clustering_result);
                write_segmentation_result(w, seg);
            });
            run_control::test_interrupt_point("bmm_final");
            if (run_control::stop_requested()) throw RunInterrupted{run_control::stop_signal()};
        }

        const int n_cells_final = seg.n_cells;
        spdlog::info("Segmentation complete: {} cells.", n_cells_final);
        // Guard against the downstream HDF5 crash and partial outputs when the
        // scale does not match the coordinate units (pain-points A3).
        // Resuming cannot help, so the checkpoint is removed.
        if (n_cells_final == 0) {
            checkpoints.finish(/*keep=*/false);
            throw InputValidationError(
                "segmentation finished with 0 cells. This usually means "
                "--scale does not match the coordinate units (for example a "
                "scale in pixels for coordinates in um, or the reverse). Check "
                "--scale and the input units, or provide a valid prior "
                "segmentation. Stopping before writing the segmentation "
                "outputs.");
        }

        std::vector<std::string> ncv_color;
        std::optional<NcvReportEmbedding> ncv_report;
        const bool fast_ncv = opts.plotting.ncv_method == "fast";
        if (!args.skip_ncv_color) {
            const bool ok = optional_stage("ncv", "neighborhood composition colors",
                "The molecule table is written without the ncv_color column; --ncv-method no skips this step.",
                [&]() {
                spdlog::info("Computing neighborhood composition colors...");
                int ncv_spatial_k = opts.plotting.gene_composition_neighborhood;
                int ncv_graph_k = opts.segmentation.cluster_graph_k;
                auto pos = data.position_matrix();
                // Graph clustering shares its NCV model; checkpoints do not
                // store it, so a resumed run fits it again (the fast colours
                // read only its gene vectors: no projection of all molecules).
                if (clustering_result && graph_clustering && !clustering_result->ncv_projected_model) {
                    spdlog::info("Fitting the NCV model of the molecule clustering again...");
                    if (fast_ncv) {
                        // Fit what the fast colours fit when they do not reuse
                        // the clustering model: the fast gene neighbourhood
                        // (k_g), the pair budget and 20 components.
                        const int gene_k = std::max(ncv_spatial_k, 1);
                        const int anchors = fast_ncv_basis_anchors(data.n_molecules(), gene_k);
                        const int max_gene = *std::max_element(data.gene.begin(), data.gene.end());
                        clustering_result->ncv_projected_model = std::make_shared<NcvProjectedModel>(
                            fit_ncv_projected_model(pos, data.gene, max_gene, data.confidence,
                                                    gene_k, anchors,
                                                    /*n_components=*/20, /*include_full_projection=*/false));
                    } else {
                        clustering_result->ncv_projected_model = fit_graph_clustering_ncv_model(
                            pos, data.gene, data.confidence, clustering_opts.spatial_k,
                            clustering_opts.n_dims, clustering_opts.basis_sample_size);
                    }
                }
                const NcvProjectedModel* shared_ncv_model =
                    (clustering_result && clustering_result->ncv_projected_model)
                        ? clustering_result->ncv_projected_model.get()
                        : nullptr;
                if (fast_ncv) {
                    // No molecule UMAP: the report omits the NCV manifold.
                    ncv_color = compute_fast_ncv_colors<IdxT>(
                        data, std::move(pos), ncv_spatial_k, shared_ncv_model, nullptr);
                } else if (plot) {
                    ncv_report = gene_composition_report_embedding_streaming(
                        pos, data.gene, data.n_genes(), data.confidence, ncv_spatial_k,
                        100000, 20000, 42, 10, ncv_graph_k, shared_ncv_model
                    );
                    // The colours move out of the report: nothing reads its
                    // copy (the writers take ncv_color).
                    ncv_color = std::move(ncv_report->colors);
                } else {
                    ncv_color = gene_composition_color_embedding_streaming(
                        pos, data.gene, data.n_genes(), data.confidence, ncv_spatial_k,
                        100000, 20000, 42, 10, ncv_graph_k, shared_ncv_model
                    );
                }
                run_control::test_interrupt_point("ncv");
            });
            if (!ok) {
                ncv_color.clear();
                ncv_report.reset();
            }
        }

        // Every per-molecule output is written in the input row order: restore
        // the loaded arrays, the per-molecule results of the segmentation and
        // the clustering, and the NCV colours (computed in processing order
        // above, together with the model of the clustering). The restore costs
        // a temporary of one array at a time, below the segmentation peak; the
        // permutation itself (one index per molecule) is released here.
        if (!processing_order.empty()) {
            restore_molecule_order(data, processing_order);
            permute_to_input_order(seg.assignment, processing_order);
            permute_to_input_order(seg.assignment_confidence, processing_order);
            if (clustering_result) {
                permute_to_input_order(clustering_result->assignment, processing_order);
            }
            permute_to_input_order(ncv_color, processing_order);
            if (ncv_report) {
                // The sampled anchors are indices into the per-molecule arrays.
                for (std::int64_t& id : ncv_report->sample_ids) {
                    id = static_cast<std::int64_t>(
                        processing_order[static_cast<std::size_t>(id)]);
                }
            }
            std::vector<IdxT>().swap(processing_order);
            spdlog::info("Restored the input row order for the outputs.");
        }

        // The outputs: the molecule table, the cell stats (with the QC flags),
        // the polygons and the count matrix. The code is shared with the chunked
        // path, whose single-chunk pieces must write the monolith's bytes.
        Eigen::MatrixXd cell_stats_mat;
        std::vector<std::string> cell_stat_col_names;
        std::vector<std::string> qc_flags;
        QcFlagSummary qc_summary;
        PolygonCollection poly_joined;
        PolygonStack poly_stack;
        bool have_polygons = false;
        int n_cell_names = n_cells_final;
        for (int a : seg.assignment) n_cell_names = std::max(n_cell_names, a);
        {
            OutputStageInputs stage_in;
            stage_in.data = &data;
            stage_in.assignment = &seg.assignment;
            stage_in.assignment_confidence = &seg.assignment_confidence;
            stage_in.cluster_per_molecule = &cluster_per_molecule;
            stage_in.cluster_per_cell = &seg.cluster_per_cell;
            stage_in.cell_lifespan = &seg.cell_lifespan;
            stage_in.ncv_color = &ncv_color;
            stage_in.expected_counts = &seg.expected_counts;
            stage_in.n_cells = n_cells_final;
            stage_in.n_cell_names = n_cell_names;
            stage_in.output_style = output_style;
            stage_in.polygon_format = polygon_format;
            stage_in.count_matrix_format = count_matrix_format;
            stage_in.paths = &out_paths;
            stage_in.max_z_slices = opts.plotting.max_z_slices;
            stage_in.polygon_style = parse_polygon_style(opts.plotting.polygon_style);
            stage_in.plot = plot;
            OutputStageResult stage = write_output_stage<N, IdxT>(stage_in);
            cell_stats_mat = std::move(stage.cell_stats);
            cell_stat_col_names = std::move(stage.cell_stat_col_names);
            qc_flags = std::move(stage.qc_flags);
            qc_summary = stage.qc_summary;
            poly_joined = std::move(stage.polygons);
            poly_stack = std::move(stage.polygon_stack);
            have_polygons = stage.have_polygons;
            n_optional_failures += stage.n_optional_failures;
        }


        if (plot) {
            spdlog::info("Generating HTML run report...");
            ReportInputs ri;
            ri.data = &data;
            ri.ncv_color = &ncv_color;
            ri.edge_lengths = &conf_details.edge_lengths;
            ri.noise = &conf_details.fit_result;
            ri.confidence_nn_id = conf_details.nn_id;
            ri.input_path = coordinates;
            ri.command = cli_cmd;
            ri.assignment = &seg.assignment;
            ri.molecule_clusters = mol_clusters.empty() ? nullptr : &mol_clusters;
            ri.assignment_confidence = &seg.assignment_confidence;
            ri.polygons = have_polygons ? &poly_joined : nullptr;
            ri.polygon_style = parse_polygon_style(opts.plotting.polygon_style);
            ri.cell_stats = &cell_stats_mat;
            ri.cell_stat_names = &cell_stat_col_names;
            ri.n_components_trace = &seg.n_components_trace;
            ri.stability = &seg.stability;
            ri.clustering = clustering_result ? &*clustering_result : nullptr;
            ri.ncv_report = ncv_report ? &*ncv_report : nullptr;
            ri.ncv_fast = fast_ncv && !ncv_color.empty();
            ri.prior = &opts.prior;
            ri.scale = opts.segmentation.scale;
            ri.scale_std = opts.segmentation.scale_std;
            ri.min_molecules_per_cell = min_mols;
            ri.qc_flags = &qc_summary;
            ri.stains = stain_specs;
            // The report is optional: keep the segmentation and checkpoint on
            // an unreadable image or a failed write, and exit with code 3.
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

        if (summary) {
            summary->n_molecules = data.n_molecules();
            summary->n_genes = data.n_genes();
            summary->n_dims = N;
            summary->n_cells = n_cells_final;
            summary->max_cell_label = n_cell_names;
            summary->scale = opts.segmentation.scale;
            summary->scale_std = opts.segmentation.scale_std;
            summary->n_cells_init = opts.segmentation.n_cells_init;
            summary->n_iters = seg.stability.n_iters_run > 0 ? seg.stability.n_iters_run
                                                             : opts.segmentation.iters;
        }

        spdlog::info("Results saved to '{}' in {} style", output, to_string(output_style));
    };

    auto dispatch_dims = [&](auto idx_tag) {
        if (data.is_3d()) {
            run_pipeline(std::integral_constant<int, 3>{}, idx_tag);
        } else {
            run_pipeline(std::integral_constant<int, 2>{}, idx_tag);
        }
    };
    if (use_wide_molecule_ids(data.n_molecules())) {
        dispatch_dims(TypeTag<WideMoleculeIndex>{});
    } else {
        dispatch_dims(TypeTag<NarrowMoleculeIndex>{});
    }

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

// ============================================================================
// Split run: one segmentation per tissue piece
// ============================================================================

/// Written into a component's directory when its outputs are complete; read
/// by --resume to skip the component.
constexpr const char* kComponentDoneFile = "component.json";

/// Set when a split run has logged how to resume it (run_command then does
/// not report a missing checkpoint).
static bool g_split_resume_hint_logged = false;

/// One component of a split run.
struct ComponentRun {
    int id = 0;
    std::string dir;              ///< <output>/components/<id>
    OutputPaths paths;
    SegmentationSummary summary;
    std::int64_t cell_offset = 0; ///< added to its cell numbers in the merged outputs
    int exit_code = 0;
    bool kept = false;            ///< finished by an earlier run (--resume)
    QcFlagSummary qc;             ///< the piece's QC summary, for the run report
};

static nlohmann::json summary_to_json(const SegmentationSummary& s) {
    return {{"molecules", s.n_molecules}, {"genes", s.n_genes}, {"dims", s.n_dims},
            {"cells", s.n_cells}, {"max_cell_label", s.max_cell_label}, {"scale", s.scale},
            {"scale_std", s.scale_std}, {"n_cells_init", s.n_cells_init}, {"iterations", s.n_iters},
            {"seconds", s.seconds}};
}

static SegmentationSummary summary_from_json(const nlohmann::json& j) {
    SegmentationSummary s;
    s.n_molecules = j.at("molecules").get<std::int64_t>();
    s.n_genes = j.at("genes").get<int>();
    s.n_dims = j.at("dims").get<int>();
    s.n_cells = j.at("cells").get<int>();
    s.max_cell_label = j.at("max_cell_label").get<int>();
    s.scale = j.at("scale").get<double>();
    s.scale_std = j.at("scale_std").get<std::string>();
    s.n_cells_init = j.at("n_cells_init").get<int>();
    s.n_iters = j.at("iterations").get<int>();
    s.seconds = j.at("seconds").get<double>();
    return s;
}

/// A logger that also writes to one component's log file, for the lifetime
/// of the object (the run's console, stderr and log file keep every line).
class ComponentLogScope {
public:
    ComponentLogScope(const std::string& path, bool append) : previous_(spdlog::default_logger()) {
        auto sinks = previous_->sinks();
        sinks.push_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>(path, /*truncate=*/!append));
        auto logger = std::make_shared<spdlog::logger>("baysor", sinks.begin(), sinks.end());
        logger->set_level(previous_->level());
        logger->flush_on(previous_->flush_level());
        spdlog::set_default_logger(logger);
    }
    ~ComponentLogScope() { spdlog::set_default_logger(previous_); }
    ComponentLogScope(const ComponentLogScope&) = delete;
    ComponentLogScope& operator=(const ComponentLogScope&) = delete;

private:
    std::shared_ptr<spdlog::logger> previous_;
};

/// "Component 1 of 4 is complete and kept." / "Components 1-3 of 4 are ...".
static std::string finished_components(int n_done, int n_components) {
    const std::string of = " of " + std::to_string(n_components);
    return n_done == 1 ? "Component 1" + of + " is complete and kept."
                       : "Components 1-" + std::to_string(n_done) + of + " are complete and kept.";
}

/// Run path relative to `base` for the links of the overview report.
static std::string relative_link(const std::string& path, const std::string& base) {
    std::error_code ec;
    const auto rel = std::filesystem::relative(path, base, ec);
    return ec ? path : rel.generic_string();
}

/// Merge the per-component files of one kind into `out`; components without
/// the file are skipped (and named in a warning when `expected`). Returns
/// false when no component has it.
static bool merge_component_files(
    const std::vector<ComponentRun>& runs,
    std::string OutputPaths::*member,
    const std::string& out,
    const std::string& what,
    bool expected,
    const std::function<void(const std::vector<ComponentFile>&, const std::string&)>& merge
) {
    std::vector<ComponentFile> files;
    std::string missing;
    for (const auto& run : runs) {
        const std::string& path = run.paths.*member;
        if (!path.empty() && std::filesystem::exists(path)) {
            files.push_back({path, run.id, run.cell_offset});
        } else {
            missing += (missing.empty() ? "" : ", ") + std::to_string(run.id);
        }
    }
    if (files.empty()) return false;
    if (expected && !missing.empty()) {
        spdlog::warn("The merged {} has no entries of component(s) {}: their file is missing.", what, missing);
    }
    const auto t0 = std::chrono::steady_clock::now();
    merge(files, out);
    spdlog::info("Merged the {} of {} components into '{}' ({:.1f} s).", what, files.size(), out,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

/// Merge the per-component outputs of a split run into the top-level files,
/// write run_info.json and (with --plot) the overview report. Shared by the
/// plain split run and the chunked one (whose chunked pieces are components).
static int merge_split_runs(
    const std::string& coordinates,
    const RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    int n_threads,
    const TissueComponents& tissue,
    std::vector<ComponentRun>& runs,
    RunCheckpoints& checkpoints,
    const nlohmann::json& chunks_block = nlohmann::json()
) {
    using run_control::set_stage;
    namespace fs = std::filesystem;
    const ComponentDetection& det = tissue.det;
    const int n_components = static_cast<int>(runs.size());
    int n_with_errors = 0;
    for (const auto& run : runs) {
        if (run.exit_code == kExitCompletedWithErrors) ++n_with_errors;
    }
    // Cells of component c are numbered after those of components 1..c-1.
    std::int64_t offset = 0;
    for (auto& run : runs) {
        run.cell_offset = offset;
        offset += run.summary.max_cell_label;
    }

    run_control::set_exit_note("All components are complete and kept; --resume merges them: " +
                               checkpoints.resume_command());
    set_stage("merging the component outputs");
    spdlog::info("Merging the outputs of {} components (molecules grouped by component, in input order "
                 "within each)...", n_components);
    const bool parquet = args.output_style == OutputStyle::Parquet;
    int n_merge_failures = 0;
    auto optional_merge = [&](const std::string& what, const std::function<void()>& fn) {
        try {
            fn();
        } catch (const std::exception& e) {
            spdlog::error("Merging the {} failed: {}. The per-component files are complete.", what, e.what());
            ++n_merge_failures;
        }
    };
    auto table_merge = [&](const std::vector<ComponentFile>& files, const std::string& out) {
        if (parquet) merge_parquet_tables(files, out); else merge_csv_tables(files, out);
    };
    merge_component_files(runs, &OutputPaths::segmented_df, out_paths.segmented_df, "molecule table", true,
                          table_merge);
    merge_component_files(runs, &OutputPaths::cell_stats, out_paths.cell_stats, "cell stats", true,
                          table_merge);
    if (parquet) {
        optional_merge("polygons", [&]() {
            merge_component_files(runs, &OutputPaths::polygons_2d, out_paths.polygons_2d, "polygons", true,
                                  table_merge);
            merge_component_files(runs, &OutputPaths::polygons_3d, out_paths.polygons_3d, "3D polygons", false,
                                  table_merge);
        });
    } else if (args.polygon_format != "none") {
        optional_merge("polygons", [&]() {
            merge_component_files(runs, &OutputPaths::polygons_2d, out_paths.polygons_2d, "polygons", true,
                [&](const auto& files, const auto& out) {
                    merge_geojson_polygons(files, out, args.polygon_format, /*stack=*/false);
                });
            merge_component_files(runs, &OutputPaths::polygons_3d, out_paths.polygons_3d, "3D polygons", false,
                [&](const auto& files, const auto& out) {
                    merge_geojson_polygons(files, out, args.polygon_format, /*stack=*/true);
                });
        });
    }
    // The count matrix last, as in a single run.
    if (parquet) {
        merge_component_files(runs, &OutputPaths::counts_expected, out_paths.counts_expected,
                              "expected-count matrix", true, merge_10x_h5_files);
        merge_component_files(runs, &OutputPaths::counts, out_paths.counts, "count matrix", true,
                              merge_10x_h5_files);
    } else if (args.count_matrix_format == "tsv") {
        merge_component_files(runs, &OutputPaths::counts_expected, out_paths.counts_expected,
                              "expected-count matrix", true, merge_tsv_count_matrices);
        merge_component_files(runs, &OutputPaths::counts, out_paths.counts, "count matrix", true,
                              merge_tsv_count_matrices);
    } else {
        merge_component_files(runs, &OutputPaths::counts, out_paths.counts, "count matrix", true,
                              merge_loom_files);
    }

    // run_info.json: the components block.
    nlohmann::json list = nlohmann::json::array();
    for (const auto& run : runs) {
        nlohmann::json item = summary_to_json(run.summary);
        item["id"] = run.id;
        item["directory"] = relative_link(run.dir, args.output);
        item["cell_offset"] = run.cell_offset;
        item["status"] = run.kept ? "kept from an earlier run"
                       : run.exit_code == 0 ? "complete" : "completed with errors";
        list.push_back(item);
    }
    write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior,
                   {{"components", {{"count", n_components},
                                    {"molecule_order", "grouped by component, input order within each"},
                                    {"list", list}}}});

    if (args.plot && chunks_block.empty()) {
        optional_merge("overview report", [&]() {
            ComponentsReportInputs report;
            ComponentSchematicOptions schematic;
            schematic.density = &det.grid;
            schematic.tissue = &det.tissue;
            for (const auto& c : det.components) schematic.label_positions.emplace_back(c.label_x, c.label_y);
            report.schematic_png_uri = png_data_uri(component_schematic(det.map, schematic));
            report.input_path = coordinates;
            report.command = cli_cmd;
            for (const auto& run : runs) {
                ComponentReportRow row;
                row.id = run.id;
                row.n_molecules = run.summary.n_molecules;
                row.n_genes = run.summary.n_genes;
                row.n_cells = run.summary.n_cells;
                row.first_cell = run.cell_offset + 1;
                row.last_cell = run.cell_offset + run.summary.n_cells;
                row.scale = run.summary.scale;
                row.n_iters = run.summary.n_iters;
                row.seconds = run.summary.seconds;
                row.status = run.kept ? "kept from an earlier run"
                           : run.exit_code == 0 ? "complete" : "completed with errors";
                if (fs::exists(run.paths.report)) {
                    row.report = relative_link(run.paths.report, args.output);
                }
                report.rows.push_back(row);
            }
            for (const auto& m : component_messages(det, tissue.peaks, -1.0)) report.notes.push_back(m.text);
            // The report is one small file: it loads no molecules of the
            // whole dataset.
            const std::string html = components_report_html(report);
            write_report_file(out_paths.report, html, "overview report of the components");
        });
    }

    spdlog::info("Results of {} components saved to '{}' in {} style ({} cells).", n_components, args.output,
                 to_string(args.output_style), format_count(offset));
    set_stage("finishing");
    if (n_with_errors > 0 || n_merge_failures > 0) {
        spdlog::error("The run completed with errors: {} component(s) with failed optional steps, {} failed "
                      "merge(s) (see above). The molecule table, cell stats and count matrix are complete.",
                      n_with_errors, n_merge_failures);
        if (n_with_errors > 0) {
            spdlog::error("To redo the failed steps without repeating the segmentation, run: {}",
                          checkpoints.resume_command());
        }
        return kExitCompletedWithErrors;
    }
    return 0;
    return 0;
}

/// A dataset with several tissue pieces: segment each on its own, as a
/// separate `baysor run` on its molecules would (its own gene filter, scale,
/// initial cells, noise model, graph, clusters and NCV), one at a time into
/// <output>/components/<id>/, then merge the outputs into the top-level
/// files. The peak memory is that of the largest component.
static int run_split(
    const std::string& coordinates,
    const RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    RunCheckpoints& checkpoints,
    int n_threads,
    const std::vector<StainImageSpec>& stain_specs,
    const TissueComponents& tissue
) {
    using run_control::set_stage;
    namespace fs = std::filesystem;
    const ComponentDetection& det = tissue.det;
    const int n_components = static_cast<int>(det.components.size());
    const auto map = std::make_shared<const ComponentMap>(det.map);
    const bool resume = checkpoints.options().resume;
    // A finished component is kept by --resume only for the same parameters
    // and the same partition.
    const std::string params_text = params_toml_string(opts, "");
    Hasher64 map_hasher;
    map_hasher.update_string(det.map.to_json());
    char map_hash[17];
    std::snprintf(map_hash, sizeof map_hash, "%016llx", static_cast<unsigned long long>(map_hasher.digest()));
    const bool default_checkpoint_dir =
        fs::path(checkpoints.options().dir) == fs::path(args.output) / "checkpoint";

    double largest_peak = 0;
    for (double p : tissue.peaks.per_component) largest_peak = std::max(largest_peak, p);
    spdlog::info("The run is split into {} components: each is segmented on its own, one at a time, into "
                 "'{}', then the outputs are merged. Predicted peak memory: {} (the largest component; "
                 "{} for the whole dataset at once).", n_components,
                 (fs::path(args.output) / "components").string(), format_bytes(largest_peak),
                 format_bytes(tissue.peaks.whole));

    std::vector<ComponentRun> runs(static_cast<std::size_t>(n_components));
    for (int c = 1; c <= n_components; ++c) {
        ComponentRun& run = runs[static_cast<std::size_t>(c - 1)];
        const ComponentInfo& info = det.components[static_cast<std::size_t>(c - 1)];
        run.id = c;
        run.dir = (fs::path(args.output) / "components" / std::to_string(c)).string();
        run.paths = get_output_paths(run.dir, args.output_style, args.count_matrix_format);
        const fs::path marker = fs::path(run.dir) / kComponentDoneFile;

        if (resume && fs::exists(marker)) {
            nlohmann::json done;
            try {
                std::ifstream f(marker);
                done = nlohmann::json::parse(f);
                run.summary = summary_from_json(done.at("summary"));
            } catch (const std::exception& e) {
                throw CheckpointMismatch("cannot read '" + marker.string() + "': " + e.what() +
                                         ". Remove it to segment component " + std::to_string(c) + " again.");
            }
            if (done.value("params", "") != params_text || done.value("map", "") != map_hash) {
                throw CheckpointMismatch(
                    "component " + std::to_string(c) + " in '" + run.dir + "' was segmented with other "
                    "parameters or another partition into tissue pieces; run without --resume to start "
                    "again.");
            }
            run.kept = true;
            spdlog::info("Component {}/{}: finished by an earlier run ({} molecules, {} cells), kept.", c,
                         n_components, format_count(run.summary.n_molecules), format_count(run.summary.n_cells));
            continue;
        }

        std::error_code ec;
        fs::remove(marker, ec);
        fs::create_directories(run.dir, ec);
        if (ec) throw std::runtime_error("cannot create '" + run.dir + "': " + ec.message());
        spdlog::info("==================== component {}/{}: {} molecules, predicted peak {} ====================",
                     c, n_components, format_count(info.n_molecules),
                     format_bytes(tissue.peaks.per_component[static_cast<std::size_t>(c - 1)]));

        // The readers of the detection pass and of the previous component
        // leave freed buffers in Arrow's pool.
        release_reader_memory();
        release_free_heap();
        RunOptions comp_opts = opts;
        comp_opts.molecules.keep_xy = [map, c](double x, double y) { return map->component_of(x, y) == c; };
        RunArgs comp_args = args;
        comp_args.output = run.dir;
        CheckpointOptions comp_ckpt_opts = checkpoints.options();
        comp_ckpt_opts.dir = default_checkpoint_dir
            ? (fs::path(run.dir) / "checkpoint").string()
            : (fs::path(checkpoints.options().dir) / ("component_" + std::to_string(c))).string();

        // A stop before this component's first checkpoint: say that the
        // finished ones are kept.
        run_control::set_exit_note(
            c > 1 ? finished_components(c - 1, n_components) + " --resume continues with component " +
                        std::to_string(c) + ": " + checkpoints.resume_command()
                  : "");
        const auto t0 = std::chrono::steady_clock::now();
        {
            ComponentLogScope log_scope(run.paths.log_file, resume);
            spdlog::info("Baysor {} (git {}): {}", BAYSOR_VERSION, BAYSOR_GIT_COMMIT, cli_cmd);
            spdlog::info("Component {} of {} (tissue piece {}): only the molecules of this component, "
                         "segmented on their own.", c, n_components, c);
            save_params_toml(comp_opts, cli_cmd, run.paths.params_dump);
            write_run_info(run.paths.run_info, cli_cmd, n_threads, coordinates, opts.prior,
                           {{"component", c}, {"components", n_components}});
            // Every component starts from the same state as a separate run:
            // the global random stream (duplicate-point jitter, the
            // single-threaded E-step) is reseeded.
            reset_global_xoshiro_rng();
            RunCheckpoints comp_checkpoints(comp_ckpt_opts, checkpoints.resume_command(), coordinates,
                                            BAYSOR_VERSION);
            try {
                run.exit_code = segment_dataset(coordinates, comp_opts, comp_args, run.paths, cli_cmd,
                                                comp_checkpoints, n_threads, stain_specs, &run.summary);
            } catch (const RunInterrupted&) {
                comp_checkpoints.sync();
                spdlog::error("Interrupted during component {}/{} ({}).", c, n_components, run_control::stage());
                if (c > 1 || comp_checkpoints.has_checkpoint()) {
                    const std::string kept = c > 1 ? finished_components(c - 1, n_components) + " " : "";
                    spdlog::error("{}To continue, run: {}", kept, checkpoints.resume_command());
                    g_split_resume_hint_logged = true;
                }
                throw;
            } catch (const CheckpointMismatch&) {
                throw;
            } catch (...) {
                comp_checkpoints.sync();
                spdlog::error("Component {}/{} failed during {}.", c, n_components, run_control::stage());
                if (comp_checkpoints.has_checkpoint() || c > 1) {
                    spdlog::error("The finished components are kept; to continue after fixing the problem, "
                                  "run: {}", checkpoints.resume_command());
                    g_split_resume_hint_logged = true;
                }
                throw;
            }
        }
        run.summary.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        release_free_heap();
        if (run.exit_code != 0 && run.exit_code != kExitCompletedWithErrors) {
            spdlog::error("Component {}/{} failed (see '{}'); the outputs are not merged.", c, n_components,
                          run.paths.log_file);
            return run.exit_code;
        } else {
            nlohmann::json done = {{"component", c}, {"params", params_text}, {"map", map_hash},
                                   {"summary", summary_to_json(run.summary)}};
            write_text_file_atomically(marker.string(), done.dump(2) + "\n");
        }
        spdlog::info("Component {}/{} done: {} molecules, {} genes, {} cells, scale {:.2f} ({:.0f} s).", c,
                     n_components, format_count(run.summary.n_molecules), run.summary.n_genes,
                     format_count(run.summary.n_cells), run.summary.scale, run.summary.seconds);
    }

    return merge_split_runs(coordinates, opts, args, out_paths, cli_cmd, n_threads, tissue,
                            runs, checkpoints);
}


/// The chunked path: every piece of the dataset goes through the chunk store,
/// the shared fits, the per-chunk segmentation, the stitch and the per-chunk
/// finalisation. A dataset of one piece writes the top-level files; several
/// pieces are written per piece into components/<id>/ and merged like a split
/// run. `--resume` restarts at the last completed step (finished chunks are
/// not segmented again, a finished stitch and finalisation are kept).
/// The run's true process peak (see `process_peak_rss_bytes`): the largest RSS
/// the process reached, including the peaks a stage reset cleared. A chunked
/// run's summary, log line and report state this, not the reset VmHWM.
static std::int64_t run_peak_rss_bytes() { return process_peak_rss_bytes(); }

/// The most sample rows the report keeps, whatever the limit.
constexpr std::int64_t kReportSampleCap = 6'000'000;
/// The least, so that a tight limit still reports the data (the cell and
/// polygon parts are streamed and do not grow with the sample).
constexpr std::int64_t kReportSampleFloor = 500'000;

/// The report sample stride for a plan whose pieces hold `cells` initial cells:
/// the report stage's model (its fixed block, its measured per-sample-row cost
/// and its per-cell cost) against the memory limit. The stride is the number of
/// rows one sample row stands for.
static std::int64_t report_sample_stride_for(double memory_limit, std::int64_t core_molecules,
                                             std::int64_t cells, std::int64_t n_genes = 0) {
    const std::int64_t budget = memory_limit > 0
        ? report_sample_row_budget(memory_limit, cells, n_genes) : kReportSampleCap;
    const std::int64_t cap = std::max<std::int64_t>(
        kReportSampleFloor, std::min(kReportSampleCap, budget > 0 ? budget : 0));
    return core_molecules <= cap ? 1 : (core_molecules + cap - 1) / cap;
}

static int run_chunked_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    RunCheckpoints& checkpoints,
    int n_threads,
    const std::vector<StainImageSpec>& stain_specs,
    const TissueComponents& tissue,
    ChunkPreparation& chunk_work
) {
    using run_control::set_stage;
    namespace fs = std::filesystem;
    const bool resume = checkpoints.options().resume;
    const int n_components = static_cast<int>(tissue.det.components.size());
    const bool split = n_components >= 2;
    (void)stain_specs;

    set_stage("writing the chunk store");
    std::optional<MemoryStage> store_stage;
    store_stage.emplace("store", 0, 0, 0);
    const ChunkStoreMeta store = store_chunks(tissue, chunk_work, coordinates, opts, args.output);
    // The input passes leave their reader buffers in Arrow's pool (2 GiB after
    // the ovarian slide's store pass); every later stage would sit on them.
    release_reader_memory();
    release_free_heap();
    store_stage.reset();
    const std::string scratch_dir = opts.chunks.scratch.empty()
        ? (fs::path(args.output) / "chunks").string()
        : opts.chunks.scratch;
    if (!resume) {
        // A fresh run replaces the results of an earlier one.
        remove_chunk_segments(scratch_dir);
        remove_chunk_report_files(scratch_dir);
        remove_chunk_stitch(scratch_dir);
        remove_chunk_final(scratch_dir);
    }

    // The output directory of every piece: the top level for one piece, the
    // per-component directories (like a split run) for several.
    std::vector<ComponentRun> runs(static_cast<std::size_t>(n_components));
    for (int c = 1; c <= n_components; ++c) {
        ComponentRun& run = runs[static_cast<std::size_t>(c - 1)];
        run.id = c;
        run.dir = split
            ? (fs::path(args.output) / "components" / std::to_string(c)).string()
            : args.output;
        run.paths = get_output_paths(run.dir, args.output_style, args.count_matrix_format);
    }

    // The shared (or per chunk) parameters of every piece: phase 1, the exact
    // graph thresholds, the noise model and the MRF profile trajectory. The
    // fits are recomputed on every run, resumed or not, so the fit files an
    // earlier run left in the scratch are removed first: a fit that does not
    // write a `.labels` or a centres file would leave the old one to the runner.
    remove_chunk_fit_files(scratch_dir);
    set_stage("fitting the chunk parameters");
    // The NCV colours of a chunked piece: one model per piece. With
    // --ncv-method full every chunk projects its core rows with it; with fast
    // every chunk averages its gene coordinates over its own graph and a
    // piece-wide pass fits the Lab map (docs/reports.md#ncv-colours).
    if (opts.plotting.ncv_method == "fast") {
        spdlog::info("NCV colours: the chunked pieces use --ncv-method fast (one set of gene "
                     "vectors and gene coordinates per piece, T calibrated over the chunks' "
                     "graphs, the averaging per chunk and one Lab map for the whole piece).");
    }
    std::vector<int> fitted_components;
    for (const auto& chunk : chunk_work.plan.chunks) {
        if (std::find(fitted_components.begin(), fitted_components.end(), chunk.component) ==
            fitted_components.end()) {
            fitted_components.push_back(chunk.component);
        }
    }
    std::sort(fitted_components.begin(), fitted_components.end());
    std::vector<ChunkComponentFit> fits;
    fits.reserve(fitted_components.size());
    std::int64_t largest_chunk = 0;
    for (const auto& chunk : store.chunks) {
        largest_chunk = std::max(largest_chunk, chunk.core_rows + chunk.halo_rows);
    }
    for (int component : fitted_components) {
        ChunkFitOptions fit_opts;
        fit_opts.nn_id = opts.molecules.confidence_nn_id;
        fit_opts.prior_confidence = opts.segmentation.prior_segmentation_confidence;
        fit_opts.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
        fit_opts.min_molecules_per_gene = opts.molecules.min_molecules_per_gene;
        fit_opts.n_cells_init = opts.segmentation.n_cells_init;
        fit_opts.shared = opts.chunks.shared_parameters;
        fit_opts.scale = opts.segmentation.scale;
        fit_opts.scale_std = opts.segmentation.scale_std;
        fit_opts.keep_probabilities = opts.chunks.keep_scratch;
        fit_opts.probabilities_in_memory = -1;
        fit_opts.profile_probabilities_in_memory = -1;
        fit_opts.cluster_method = opts.segmentation.cluster_method;
        fit_opts.n_clusters = opts.segmentation.n_clusters;
        fit_opts.dense_whitening_max_genes = ica_dense_whitening_max_genes;
        // The piece's shared NCV colour model: anchors over the whole piece,
        // fitted once, then projected by every chunk.
        fit_opts.ncv = !args.skip_ncv_color;
        fit_opts.ncv_fast = opts.plotting.ncv_method == "fast";
        fit_opts.ncv_spatial_k = opts.plotting.gene_composition_neighborhood;
        fit_opts.ncv_graph_k = opts.segmentation.cluster_graph_k;
        // The noise fit's own peak on the largest chunk: the reserve of the
        // historical in-memory/file fallback, which a run without a
        // --memory-limit uses. With a limit the EM loops' residency is the fill
        // rule of chunks.h (limit - 0.5 GiB - one streamed chunk), which
        // reserves the fixed part itself.
        fit_opts.memory_reserve_bytes = chunk_stage_peak_bytes(chunk_stage_model("noise fit"),
                                                             largest_chunk);
        fit_opts.memory_limit_bytes = opts.chunks.memory_limit;
        for (const auto& table : chunk_work.tables) {
            if (table.component != component) continue;
            if (fit_opts.scale <= 0 && table.scale > 0) {
                fit_opts.scale = table.scale;
                if (table.scale_std > 0) fit_opts.scale_std = std::to_string(table.scale_std);
            }
        }
        fits.push_back(fit_chunk_component(scratch_dir, component, fit_opts));
        release_free_heap();
    }
    write_chunk_fits_json(scratch_dir, fits);

    // The NCV manifold's UMAP sample molecules (input rows) always go into the
    // report sample: the panel draws them, and a one-in-K sample would drop 99 %
    // of them.
    std::vector<std::int64_t> report_extra_rows;
    for (const auto& fit : fits) {
        if (!fit.params.ncv) continue;
        report_extra_rows.insert(report_extra_rows.end(), fit.params.ncv->sample_ids.begin(),
                                 fit.params.ncv->sample_ids.end());
    }
    std::sort(report_extra_rows.begin(), report_extra_rows.end());
    report_extra_rows.erase(std::unique(report_extra_rows.begin(), report_extra_rows.end()),
                            report_extra_rows.end());

    // The report sample: a chunked run keeps one in K core rows, bounded by
    // the report's model (its fixed block, the measured per-sample-row cost and
    // the per-cell cost of the streamed cell table and outlines; see
    // kPieceWideStageModels). The cell count is the plan's predicted initial
    // cells, which bounds the kept cells. A one-chunk piece writes every
    // molecule through its finalisation, so its report is the monolith's.
    std::int64_t total_core_molecules = 0;
    for (const auto& chunk : store.chunks) total_core_molecules += chunk.core_rows;
    std::int64_t planned_cells = 0;
    for (const auto& chunk : chunk_work.plan.chunks) planned_cells += chunk.predicted_cells_init;
    const std::int64_t report_sample_stride = report_sample_stride_for(
        static_cast<double>(opts.chunks.memory_limit), total_core_molecules, planned_cells,
        tissue.n_genes);
    if (report_sample_stride > 1) {
        spdlog::info("Report sample: one in {} core rows ({} initial cells predicted, report model "
                     "{}, limit {}).", report_sample_stride, format_count(planned_cells),
                     format_bytes(static_cast<double>(piece_wide_stage_peak_bytes(
                         piece_wide_stage_model("report"),
                         (total_core_molecules + report_sample_stride - 1) / report_sample_stride,
                         planned_cells, tissue.n_genes))),
                     format_bytes(static_cast<double>(opts.chunks.memory_limit)));
    }

    // Every piece: segment its chunks, stitch them, finalise and write its
    // outputs.
    run_control::set_exit_note(
        "The finished chunks are kept: re-run with --resume to continue the run.");
    std::int64_t total_cells = 0;
    for (int c = 1; c <= n_components; ++c) {
        ComponentRun& run = runs[static_cast<std::size_t>(c - 1)];
        const auto piece_start = std::chrono::steady_clock::now();
        const ChunkStoreComponent* piece = nullptr;
        for (const auto& component : store.components) {
            if (component.id == c) piece = &component;
        }
        if (!piece) {
            throw std::runtime_error("chunked run: the store has no gene table for piece " +
                                     std::to_string(c));
        }
        const ChunkComponentFit* fit = nullptr;
        for (const auto& f : fits) {
            if (f.component == c) fit = &f;
        }
        std::error_code ec;
        fs::create_directories(run.dir, ec);
        if (ec) throw std::runtime_error("cannot create '" + run.dir + "': " + ec.message());
        // The piece's own parameters: the user's scale, else the one its prior cells give, and
        // the initial cells of its fit. The piece's dump states them, as a single run's does.
        const double piece_scale = fit && fit->params.scale > 0 ? fit->params.scale
                                                                 : opts.segmentation.scale;
        const std::string piece_scale_std = fit && !fit->params.scale_std.empty()
            ? fit->params.scale_std : opts.segmentation.scale_std;
        RunOptions piece_opts = opts;
        piece_opts.segmentation.scale = piece_scale;
        piece_opts.segmentation.scale_std = piece_scale_std;
        if (fit && fit->n_cells_init > 0) piece_opts.segmentation.n_cells_init = fit->n_cells_init;
        save_params_toml(piece_opts, cli_cmd, run.paths.params_dump);
        std::optional<ComponentLogScope> log_scope;
        if (split) {
            log_scope.emplace(run.paths.log_file, resume);
            spdlog::info("Baysor {} (git {}): {}", BAYSOR_VERSION, BAYSOR_GIT_COMMIT, cli_cmd);
            spdlog::info("==================== piece {}/{}: {} molecules, {} chunks, predicted peak {} "
                         "====================", c, n_components,
                         format_count(piece->n_molecules),
                         std::count_if(chunk_work.plan.chunks.begin(), chunk_work.plan.chunks.end(),
                                       [c](const ChunkInfo& chunk) { return chunk.component == c; }),
                         format_bytes(static_cast<double>(std::accumulate(
                             chunk_work.plan.chunks.begin(), chunk_work.plan.chunks.end(),
                             std::int64_t{0}, [c](std::int64_t m, const ChunkInfo& chunk) {
                                 return chunk.component == c
                                     ? std::max(m, chunk.predicted_peak_bytes) : m;
                             }))));
            write_run_info(run.paths.run_info, cli_cmd, n_threads, coordinates, opts.prior,
                           {{"component", c}, {"components", n_components}});
        }
        // Phase 2: today's segmentation of every chunk of this piece.
        ChunkSegOptions seg_opts;
        seg_opts.scale = piece_scale;
        seg_opts.scale_std = piece_scale_std;
        seg_opts.prior_confidence = opts.segmentation.prior_segmentation_confidence;
        seg_opts.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
        seg_opts.iters = opts.segmentation.iters;
        seg_opts.iters_auto = opts.segmentation.iters_auto;
        seg_opts.expected_counts = opts.segmentation.expected_counts;
        seg_opts.ncv = !args.skip_ncv_color;
        seg_opts.resume = resume;
        seg_opts.plot = args.plot;
        seg_opts.component = c;
        const std::vector<ChunkSegResult> segments = segment_chunks(scratch_dir, seg_opts);
        // The fast colours: every chunk averaged its core molecules over its own
        // graph in its segmentation run; the Lab map is fitted once over the
        // piece's averaged coordinates and the colours go into the .seg files,
        // before the stitch and the outputs read them.
        if (!args.skip_ncv_color && fit && fit->params.ncv && fit->params.ncv->fast) {
            set_stage("fitting the fast NCV colours of piece " + std::to_string(c));
            std::int64_t largest_rows = 0;
            for (const auto& chunk : store.chunks) {
                if (chunk.component != c) continue;
                largest_rows = std::max(largest_rows, chunk.core_rows + chunk.halo_rows);
            }
            MemoryStage colours_stage("ncv colours", c, 0, largest_rows);
            const ChunkNcvColoursResult colours = apply_chunk_ncv_colours(
                scratch_dir, c, *fit->params.ncv, true);
            colours_stage.end();
            if (colours.skipped) {
                spdlog::info("Piece {}/{}: the fast NCV colours of an earlier run are kept ({} core "
                             "molecules).", c, n_components, format_count(colours.core_rows));
            } else {
                spdlog::info("Piece {}/{}: fast NCV colours of {} core molecules written in {:.1f} s "
                             "(Lab map {:.1f} s, colours {:.1f} s, {} sample molecules).", c,
                             n_components, format_count(colours.core_rows), colours.seconds,
                             colours.fit_seconds, colours.write_seconds,
                             format_count(colours.sample_rows));
            }
        }
        // The stitch of the piece's cell versions.
        ChunkStitchOptions stitch_opts;
        stitch_opts.resume = resume;
        set_stage("stitching the chunks of piece " + std::to_string(c));
        std::optional<MemoryStage> stitch_stage;
        stitch_stage.emplace("stitch", c, 0, piece->n_molecules);
        const ChunkStitchResult stitch = stitch_chunks(scratch_dir, c, stitch_opts);
        stitch_stage.reset();
        // The piece's outputs.
        set_stage("writing the outputs of piece " + std::to_string(c));
        ChunkFinalizeOptions fin_opts;
        fin_opts.output_style = args.output_style;
        fin_opts.polygon_format = args.polygon_format;
        fin_opts.count_matrix_format = args.count_matrix_format;
        fin_opts.max_z_slices = opts.plotting.max_z_slices;
        fin_opts.polygon_style = parse_polygon_style(opts.plotting.polygon_style);
        fin_opts.resume = resume;
        fin_opts.plot = args.plot;
        fin_opts.report_sample_stride = report_sample_stride;
        fin_opts.report_extra_rows = &report_extra_rows;
        fin_opts.paths = run.paths;
        const ChunkFinalizeResult fin = finalize_chunks(scratch_dir, c, fin_opts);
        run.summary.n_molecules = fin.molecules;
        run.summary.n_genes = static_cast<int>(piece->gene_names.size());
        run.summary.n_dims = piece->is_3d ? 3 : 2;
        run.summary.n_cells = fin.n_cells;
        run.summary.max_cell_label = fin.n_cells;
        run.qc = fin.qc_summary;
        run.summary.scale = piece_scale;
        run.summary.scale_std = piece_scale_std;
        run.summary.n_cells_init = fit ? fit->n_cells_init : opts.segmentation.n_cells_init;
        run.summary.n_iters = opts.segmentation.iters;
        run.summary.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - piece_start).count();
        run.kept = false;
        run.exit_code = fin.n_optional_failures > 0 ? kExitCompletedWithErrors : 0;
        total_cells += fin.n_cells;
        spdlog::info("Piece {}/{}: stitch and finalisation process peak RSS {}.", c, n_components,
                     format_bytes(static_cast<double>(run_peak_rss_bytes())));
        spdlog::info("Piece {}/{}: {} molecules, {} cells ({} noise), stitch: {} cells from {} "
                     "versions ({} matched pairs, {} translated, {} orphaned of which {} rescued, "
                     "{} left unassigned); {}s.", c, n_components, format_count(fin.molecules),
                     format_count(fin.n_cells), format_count(fin.noise_molecules), stitch.n_cells,
                     format_count(stitch.diag.versions), stitch.diag.matched_pairs,
                     format_count(stitch.diag.translated_molecules),
                     format_count(stitch.diag.orphaned_molecules),
                     format_count(stitch.diag.rescued_molecules),
                     format_count(stitch.diag.orphaned_molecules - stitch.diag.rescued_molecules),
                     run.summary.seconds);
        if (stitch.diag.far_molecules > 0) {
            spdlog::warn("Piece {}: {} molecules take a cell of a chunk that did not process them; "
                         "their cell's numbers are those of the chunk that keeps it (the design's "
                         "halo assumption, design.md 3.6).", c,
                         format_count(stitch.diag.far_molecules));
        }
        release_free_heap();
    }
    run_control::set_exit_note(
        "The pieces are complete and kept; --resume finishes the run: " +
        checkpoints.resume_command());

    const nlohmann::json chunks =
        nlohmann::json::parse(chunks_run_info_json(chunk_work.plan, &store));
    int rc = 0;
    bool report_failed = false;
    if (args.plot) {
        const auto t_report = std::chrono::steady_clock::now();
        // The report stage's own peak, not the run's high-water mark. The
        // finalisation's freed pages are returned first, so the stage does
        // not inherit its peak.
        release_free_heap();
        reset_process_high_water_rss();
        MemoryStage report_stage("report", 0, 0, total_core_molecules);
        try {
            ChunkedReportInputs ri;
            ri.scratch_dir = scratch_dir;
            ri.output_dir = args.output;
            ri.fits = fits;
            ri.input_path = coordinates;
            ri.command = cli_cmd;
            ri.stains = stain_specs;
            // The report states one scale: the run's (--scale), else the first piece's.
            ri.scale = opts.segmentation.scale;
            ri.scale_std = !fits.empty() && !fits.front().params.scale_std.empty()
                ? fits.front().params.scale_std : opts.segmentation.scale_std;
            ri.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
            ri.confidence_nn_id = opts.molecules.confidence_nn_id;
            ri.shared_parameters = opts.chunks.shared_parameters;
            ri.memory_limit = opts.chunks.memory_limit;
            ri.sample_stride = report_sample_stride;
            ri.peak_rss_bytes = run_peak_rss_bytes();
            ri.notes = chunk_work.plan.notes;
            ri.polygon_style = parse_polygon_style(opts.plotting.polygon_style);
            for (const auto& note : store.notes) ri.notes.push_back(note);
            std::int64_t offset = 0;
            for (const auto& run : runs) {
                ChunkReportComponentOutputs c;
                c.component = run.id;
                c.cell_offset = offset;
                c.cell_stats = run.paths.cell_stats;
                c.polygons_2d = run.paths.polygons_2d;
                c.molecules = run.paths.segmented_df;
                c.qc = run.qc;
                ri.components.push_back(std::move(c));
                offset += run.summary.max_cell_label;
            }
            const ChunkedReportOutputs reports = generate_chunked_reports(ri);
            // The report's split section states the run's true process peak;
            // the value is only known after the report stage ends, so the
            // generated page carries a token that is filled in here.
            report_stage.end();
            std::string html = reports.html;
            const std::string peak_token = "<!--run-peak-->";
            const std::string peak = format_bytes(static_cast<double>(run_peak_rss_bytes()));
            for (std::size_t at = html.find(peak_token); at != std::string::npos;
                 at = html.find(peak_token, at + peak.size())) {
                html.replace(at, peak_token.size(), peak);
            }
            write_report_file(out_paths.report, html, "report");
            spdlog::info("HTML reports generated in {:.1f} s ({} of {} molecules in the report "
                         "sample).", reports.seconds, format_count(static_cast<std::int64_t>(
                             reports.sample_rows)), format_count(reports.total_molecules));
            spdlog::info("Report stage peak RSS {} (run peak so far {}).",
                         format_bytes(static_cast<double>(process_high_water_rss_bytes())),
                         format_bytes(static_cast<double>(run_peak_rss_bytes())));
        } catch (const std::exception& e) {
            report_failed = true;
            spdlog::error("The HTML reports are not written: {}", e.what());
        }
    }
    if (split) {
        const MemoryStage merge_stage("merge: pieces", 0, 0, 0);
        rc = merge_split_runs(coordinates, opts, args, out_paths, cli_cmd, n_threads, tissue, runs,
                              checkpoints, chunks);
    } else {
        // One piece: its outputs are the top-level files.
        write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior,
                       {{"chunks", chunks},
                        {"peak_rss_bytes", run_peak_rss_bytes()}});
        spdlog::info("Results of the piece saved to '{}' in {} style ({} cells).", args.output,
                     to_string(args.output_style), format_count(total_cells));
        rc = runs.front().exit_code;
    }
    // The true peak of the whole process: every stage was measured with the
    // trace's VmHWM resets, which forget the earlier peaks, so this line (and
    // run_info.json) is the run's own answer, not a stage's.
    spdlog::info("Run peak RSS {} (true process peak, report and merges included).",
                 format_bytes(static_cast<double>(run_peak_rss_bytes())));
    set_stage("finishing");
    // A run with a failed step keeps its scratch: --resume reuses the chunk results, the stitch
    // and the finalisation of the pieces and redoes only what failed.
    const bool failed = report_failed || rc != 0;
    if (failed) {
        if (!split) {
            spdlog::error("The run completed with errors (see above). The molecule table, cell "
                          "stats and count matrix are complete.");
        }
        spdlog::error("The chunk scratch is kept in '{}'. To redo the failed steps without "
                      "repeating the segmentation, run: {}", scratch_dir,
                      checkpoints.resume_command());
    }
    if (!opts.chunks.keep_scratch && !failed) {
        remove_chunk_segments(scratch_dir);
        remove_chunk_report_files(scratch_dir);
        remove_chunk_stitch(scratch_dir);
        remove_chunk_final(scratch_dir);
        remove_chunk_fit_files(scratch_dir);
        remove_chunk_store(scratch_dir);
        std::error_code ec;
        if (std::filesystem::is_empty(scratch_dir, ec) && !ec) {
            std::filesystem::remove(scratch_dir, ec);
        }
    } else if (!failed) {
        spdlog::info("The chunk scratch (store, fits, .seg, stitch and finalisation files) is kept "
                     "in '{}' (--keep-scratch).", scratch_dir);
    }
    if (report_failed) return kExitCompletedWithErrors;
    return rc;
}

/// A run that would be chunked but that the chunk line cannot serve (`reason`) segments each
/// piece in one run, as in `cpp-0.9.0`: warn with the predicted peak of that run and stop only
/// when the peak is above the memory the machine has available (false, error logged).
static bool fall_back_to_the_monolith(const TissueComponents& tissue, const std::string& reason) {
    const double peak = tissue.det.components.size() >= 2 && !tissue.peaks.per_component.empty()
        ? *std::max_element(tissue.peaks.per_component.begin(), tissue.peaks.per_component.end())
        : tissue.peaks.whole;
    const MemoryBudget budget = query_memory_budget();
    const std::string which = tissue.det.components.size() >= 2 ? "the largest piece" : "the dataset";
    if (budget.known && peak > budget.available_bytes) {
        spdlog::error(
            "The run needs chunks, but {}. Segmenting {} in one run is predicted to peak at {}, "
            "above the available memory ({}). Use a column prior and --cluster-method mrf or "
            "none to keep the chunks, or run on a crop (--crop auto) or a machine with more "
            "memory.", reason, which, format_bytes(peak), format_bytes(budget.available_bytes));
        return false;
    }
    spdlog::warn(
        "The run would be chunked, but {}. It falls back to segmenting {} in one run, predicted "
        "to peak at {} (--memory-limit does not bind it).", reason, which, format_bytes(peak));
    return true;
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
    const auto stain_specs = checked_stain_specs(opts.plotting, plot);

    if (!args.crop.empty()) {
        set_stage("choosing the automatic crop");
        apply_run_crop(coordinates, args.crop, opts, checkpoints);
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
        chunk_work = prepare_chunks(*components, coordinates, opts, n_threads,
                                     /*need_tables=*/true, opts.plotting.ncv_method, args.plot);
    }
    if (chunk_work && chunk_work->needed && !opts.chunks.run_monolith &&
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
    if (chunk_work && chunk_work->needed) {
        if (!opts.chunks.run_monolith) {
            return run_chunked_run(coordinates, opts, args, out_paths, cli_cmd, checkpoints,
                                   n_threads, stain_specs, *components, *chunk_work);
        }
        set_stage("writing the chunk store");
        const ChunkStoreMeta store = store_chunks(*components, *chunk_work, coordinates, opts,
                                                   args.output);
        const std::string scratch_dir = opts.chunks.scratch.empty()
            ? (std::filesystem::path(args.output) / "chunks").string()
            : opts.chunks.scratch;
        spdlog::warn("--chunks-run-monolith: the store is written and the whole dataset is "
                     "segmented in one run after it (the store uses disk, not the memory budget).");
        const int rc = segment_dataset(coordinates, opts, args, out_paths, cli_cmd, checkpoints,
                                       n_threads, stain_specs, nullptr);
        if (!opts.chunks.keep_scratch) {
            remove_chunk_segments(scratch_dir);
            remove_chunk_fit_files(scratch_dir);
            remove_chunk_store(scratch_dir);
            std::error_code ec;
            if (std::filesystem::is_empty(scratch_dir, ec) && !ec) {
                std::filesystem::remove(scratch_dir, ec);
            }
        }
        return rc;
    }
    if (components && components->det.components.size() >= 2) {
        return run_split(coordinates, opts, args, out_paths, cli_cmd, checkpoints, n_threads, stain_specs,
                         *components);
    }
    return segment_dataset(coordinates, opts, args, out_paths, cli_cmd, checkpoints, n_threads, stain_specs,
                           nullptr);
}

// Quotes `arg` for a POSIX shell if needed.
static std::string shell_quote(const std::string& arg) {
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

// `baysor run --dry-run`: the same option checks and crop as a run, then the
// resource estimate from a cheap pass over the input. Writes nothing to disk.

/// The `.mol` record `write_chunk_store` will write for this input: the
/// columns the chunk tables pass finds (here from a schema peek, no scan) through
/// `record_bytes_of()`'s layout. 72, the previous fixed guess (an upper bound
/// per record), when the schema cannot be read.
static std::int64_t store_record_bytes(const std::string& input, const RunOptions& opts,
                                       bool has_z) {
    try {
        const bool z = has_z && !opts.molecules.force_2d;
        bool prior = opts.prior.type == PriorInputType::Column &&
                     !opts.prior.column_name.empty();
        bool transcript = false, confidence = false, cluster = false;
        if (is_atera_transcripts(input)) {
            transcript = true;
        } else {
            const std::vector<TableColumn> columns = peek_table_columns(input);
            auto find = [&](const std::string& name) -> const TableColumn* {
                for (const auto& c : columns) if (c.name == name) return &c;
                return nullptr;
            };
            if (prior) prior = find(opts.prior.column_name) != nullptr;
            if (const TableColumn* c = find("transcript_id")) {
                transcript = c->kind == ColumnKind::Integer || c->kind == ColumnKind::Float;
            }
            confidence = find("confidence") != nullptr;
            cluster = find("cluster") != nullptr;
        }
        std::int64_t n = 16 + (z ? 8 : 0) + 4 + (prior ? 4 : 0) + 8 + 1;
        if (transcript) n += 8;
        if (confidence) n += 8;
        if (cluster) n += 4;
        return n;
    } catch (const std::exception&) {
        return 72;
    }
}

static int dry_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    int n_threads
) {
    fill_and_check_molecule_input_options(opts.molecules);
    fill_and_check_prior_input_options(opts.prior, opts.molecules.min_molecules_per_cell);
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
        DensityGrid density16;
        const DensityGrid grid = scan_density_grid(
            coordinates, opts.molecules, params, &summary, params.mask ? &fine : nullptr,
            opts.chunks.enabled ? &density16 : nullptr);
        components = detect_components(grid, params.mask ? &fine : nullptr, params);
        if (opts.chunks.enabled) {
            plan_grid = chunk_grid_from_detection(density16, fine, *components);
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
    if (components) {
        const ComponentPeaks peaks = component_peaks(*components, summary, n_threads,
                                                     opts.plotting.ncv_method, args.plot, opts.segmentation);
        std::cout << "\n";
        for (const auto& line : format_component_table(*components, peaks)) std::cout << line << "\n";
        const MemoryBudget budget = query_memory_budget();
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
                tissue, coordinates, opts, n_threads, /*need_tables=*/false,
                opts.plotting.ncv_method, args.plot, /*log_table=*/false);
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
                // Every scratch file a chunked run writes (the store with its
                // gene side file, the phase-1 and fit files, the segmentation
                // and the finalisation streams): the same estimate the store's
                // free-space check uses.
                std::int64_t rows = 0;
                for (const auto& c : chunks.plan.chunks) {
                    rows += c.core_molecules + c.halo_molecules;
                }
                const std::int64_t record = store_record_bytes(coordinates, opts, summary.has_z);
                const std::int64_t scratch = chunk_scratch_bytes(
                    rows, static_cast<int>(chunks.plan.chunks.size()), record,
                    kScratchEdgesPerRow, opts.segmentation.expected_counts);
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
                std::cout << format_estimate_verdict(estimate.peak_rss_bytes, chunk_peak);
            } else {
                // The plan decided against chunking after all: the run's own
                // verdict is the monolith's, against the limit as well.
                std::cout << format_estimate_verdict(
                    estimate.peak_rss_bytes, -1.0, static_cast<double>(opts.chunks.memory_limit));
            }
        } catch (const std::exception& e) {
            std::cerr << "warning: the chunk plan is not available: " << e.what() << "\n";
            std::cout << format_estimate_verdict(
                estimate.peak_rss_bytes, -1.0, static_cast<double>(opts.chunks.memory_limit));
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

    RunCheckpoints checkpoints(checkpoint_opts, resume_cmd, coordinates, BAYSOR_VERSION);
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

        data.confidence.resize(static_cast<std::size_t>(data.n_molecules()));
        for (std::int64_t i = 0; i < data.n_molecules(); ++i)
            data.confidence[static_cast<std::size_t>(i)] = noise_result->assignment_probs(i, 0);

        spdlog::info("Done. Noise estimation complete.");

        // Gene composition colors
        int ncv_spatial_k = opts.plotting.gene_composition_neighborhood;
        int ncv_graph_k = opts.segmentation.cluster_graph_k;
        if (opts.plotting.ncv_method == "fast") {
            spdlog::info("Estimating local colors...");
            // The preview's own molecule graph (unfiltered).
            gene_colors = compute_fast_ncv_colors<IdxT>(data, pos, ncv_spatial_k, nullptr, &adj_list);
            spdlog::info("Done.");
        } else if (opts.plotting.ncv_method == "full") {
            spdlog::info("Estimating local colors...");
            gene_colors = gene_composition_color_embedding_streaming(
                pos, data.gene, data.n_genes(), data.confidence, ncv_spatial_k,
                100000, 20000, 42, 10, ncv_graph_k
            );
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
            it.valueRef() = static_cast<float>(std::log(it.value() * 10000.0f + 1e-5f));
        }
    }

    // Per-molecule confidence (noise model)
    spdlog::info("Estimating molecule confidences...");
    append_confidence<NarrowMoleculeIndex>(data, opts.molecules.confidence_nn_id);

    // Gene vectors via randomized indexing, then UMAP color embedding
    spdlog::info("Estimating gene colors...");
    auto mol_vecs = estimate_gene_vectors(neighb_cm, data.gene, 20, "ri", true);
    auto gene_colors = gene_composition_color_embedding(mol_vecs, data.confidence);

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
                  "(N target molecules, default 150000)");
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
    bool run_chunks_run_monolith = false;
    bool run_chunks_independent = false;
    bool run_chunks_force = false;
    std::string run_chunk_scratch;
    std::string run_chunk_planner;
    bool run_chunk_exact_balance = false;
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
        "Molecule clustering prior: mrf, louvain, leiden, or none (default: mrf; legacy alias: ica_mrf)");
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
        "cap is derived from it; the run warns when the machine has less memory available");
    run->add_option("--chunk-size", opts.chunks.molecules,
        "Molecules in a chunk core (T): a tissue piece above it is cut into chunks whose cores "
        "and halos are written to a scratch store (default: derived from --memory-limit)");
    run->add_option("--chunk-target", opts.chunks.target,
        "Target size of a chunk core as a fraction of the memory limit's core cap (default "
        "0.9): the plan aims below the cap so the seams can move mass up to the cap");
    run->add_flag("--chunk-exact-balance", run_chunk_exact_balance,
        "Plan the minimal number of chunks with the exact balance of C3b (every core at most "
        "the core cap) instead of the soft target; a chunk whose halo still exceeds the "
        "memory limit is split anyway");
    run->add_option("--chunk-scratch", run_chunk_scratch,
        "Scratch directory of the chunk store (default: <output>/chunks)");
    run->add_flag("--keep-scratch", run_keep_scratch,
        "Keep the chunk store after a run that no longer needs it");
    run->add_option("--chunk-halo", opts.chunks.halo,
        "Halo of a chunk in coordinate units (default: 6 x scale)");
    run->add_flag("--no-chunk-prior-cells", run_no_chunk_prior_cells,
        "Do not snap whole prior cells into one chunk: a cell may be cut by the geometric "
        "seams (the default keeps every eligible prior cell whole)");
    run->add_option("--chunk-planner", run_chunk_planner,
        "Cut geometry of the chunks: 'seam' (default, the edge-weight seam planner) or 'shape' "
        "(the straight shape-planned cut)")->check(CLI::IsMember({"seam", "shape"}));
    run->add_flag("--chunks-run-monolith", run_chunks_run_monolith,
        "Developer option: write the chunk store and then segment the whole dataset in one run");
    run->add_flag("--chunks-independent-parameters", run_chunks_independent,
        "Chunks of one tissue piece fit their parameters separately (default: they share them)");
    run->add_flag("--chunks-force", run_chunks_force,
        "Developer option: plan one chunk per tissue piece whatever --chunk-size says, so the "
        "chunk machinery runs on a single block (it must reproduce the monolith's parameters)");
    run->add_flag("--dry-run", run_dry_run,
        "Predict peak memory and CPU/wall time for these inputs, then exit "
        "without segmenting");
    run->add_option("-o,--output", run_output,
        "Output directory (default: segmentation)");
    run->add_option("--output-style", run_output_style,
        "Output bundle style: legacy or parquet (default: legacy)");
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
        "Count matrix format: loom or tsv (default: loom)");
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
    run->add_option("--global-params", opts.segmentation.global_params,
        "Use the global parameters written by --save-global-params instead of estimating them "
        "(scale, n_cells_init, noise model, graph thresholds and the MRF profile trajectory)");
    run->add_option("--save-global-params", opts.segmentation.save_global_params,
        "Write the estimated (or injected) global parameters to this JSON file, plus "
        "<name>.profiles.bin for the MRF profile trajectory");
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
        "0 = checkpoints only after molecule clustering and after segmentation (default: 30m)");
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

    auto resolve_xenium_input = [](const std::string& coordinates) -> std::string {
        if (!is_xenium_manifest_path(coordinates)) {
            return coordinates;
        }
        auto xenium_ctx = load_xenium_manifest_context(coordinates);
        return xenium_ctx.transcripts_path;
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
            try {
                opts.segmentation.cluster_method = parse_cluster_method(run_cluster_method);
            } catch (const std::exception& e) {
                spdlog::error("{}", e.what());
                return 1;
            }
            if (opts.segmentation.n_clusters <= 0) {
                opts.segmentation.n_clusters = default_cluster_count(opts.segmentation.cluster_method);
            }
            OutputStyle output_style;
            try {
                output_style = parse_output_style(run_output_style);
            } catch (const std::exception& e) {
                spdlog::error("{}", e.what());
                return 1;
            }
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
            if (run_chunks_run_monolith) opts.chunks.run_monolith = true;
            if (run_chunks_independent) opts.chunks.shared_parameters = false;
            if (run_chunks_force) opts.chunks.force_single = true;
            if (run_chunk_exact_balance) opts.chunks.exact_balance = true;
            if (!run_chunk_scratch.empty()) opts.chunks.scratch = run_chunk_scratch;
            if (!run_chunk_planner.empty()) opts.chunks.planner = run_chunk_planner;
            if (!run_memory_limit.empty()) {
                try {
                    opts.chunks.memory_limit = parse_memory_size(run_memory_limit, "--memory-limit");
                } catch (const std::invalid_argument& e) {
                    spdlog::error("{}", e.what());
                    return 1;
                }
            }
            if (opts.chunks.enabled && opts.chunks.memory_limit <= 0) {
                spdlog::error("--memory-limit (config [chunks] memory_limit) must be a positive "
                              "memory size.");
                return 1;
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
            run_args.polygon_format = run_polygon_format;
            run_args.count_matrix_format = run_count_format;
            run_args.crop = run_crop;
            run_args.notes = platform_notes;
            CheckpointOptions checkpoint_opts;
            try {
                checkpoint_opts.interval_seconds = run_control::parse_duration_seconds(run_checkpoint_interval);
            } catch (const std::exception& e) {
                spdlog::error("--checkpoint-interval: {}", e.what());
                return 1;
            }
            if (!run_crop.empty()) {
                try {
                    parse_crop_spec(run_crop);
                } catch (const std::exception& e) {
                    spdlog::error("{}", e.what());
                    return 1;
                }
            }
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
