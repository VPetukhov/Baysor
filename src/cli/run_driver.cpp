#include "baysor/cli/run_driver.h"

#include "baysor/data_loading/chunks.h"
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

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>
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
/// appear in the 10x guide, old issues and the nf-core module (pain-points B8).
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
/// is (the nf-core module's failure mode, pain-points B8/§1.3).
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

    std::string remedies = "--crop auto, fewer threads (--threads)";
    remedies += ", --ncv-method no";
    if (include_plot_advice) remedies += ", no -p/--plot";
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
    DatasetSummary summary;
    const ComponentParams params = component_params(opts.components);
    FineGrid fine;
    const DensityGrid grid = scan_density_grid(
        coordinates, opts.molecules, params, &summary, params.mask ? &fine : nullptr);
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
        plan_grid = chunk_grid_from_detection(det.grid, fine, det);
    }
    return TissueComponents{det, peaks, std::move(plan_grid), summary.has_z ? 3 : 2,
                            summary.n_genes};
}

/// Apply `--crop auto[:N]` to the molecule input options.
///
/// The chosen window is written into the coordinate bounds, so loading, the
/// prior and the parameter dump all see the same explicit bounds. `--crop auto`
/// is deterministic for the same input, so a `--resume` of a cropped run picks
/// the same window again and the checkpoint's bounds still match.
AutoCropResult apply_auto_crop(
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

}  // namespace baysor
