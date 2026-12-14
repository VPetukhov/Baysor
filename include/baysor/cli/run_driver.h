#pragma once

// The `baysor run` driver: the types a run passes between its stages
// (RunArgs, SegmentationSummary, TissueComponents), the thread-pool, log and
// provenance helpers, the tissue-piece detection and automatic crop that `run`,
// the dry run and `preview` share, and the option checks of the CLI.

#include "baysor/data_loading/chunks.h"
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/crop.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"

#include <nlohmann/json.hpp>
#include <spdlog/common.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace baysor {

/// Exit code of a run that wrote all core outputs but where an optional
/// stage (NCV colors, polygons, HTML reports) failed.
constexpr int kExitCompletedWithErrors = 3;

struct RunArgs {
    std::string output;
    OutputStyle output_style = OutputStyle::Legacy;
    bool plot = false;
    bool skip_ncv_color = false;
    PolygonFormat polygon_format = PolygonFormat::FeatureCollection;
    std::string count_matrix_format;
    std::string crop;   ///< --crop auto[:N]; empty = none
    /// Messages for the log file (logged once it is open), e.g. what a
    /// platform flag detected.
    std::vector<std::string> notes;
};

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

/// The tissue pieces of an input and the dataset summary, from one streaming
/// pass: the numbers `--dry-run` prints and the run's own detection and split.
struct TissueDetection {
    DatasetSummary summary;
    std::optional<ComponentDetection> det;  ///< empty with --no-components
    ComponentPeaks peaks;
    ChunkGrid plan_grid;                    ///< empty when chunking is off

    /// The pieces as the chunk planner and the split run see them.
    TissueComponents tissue() const {
        return {*det, peaks, plan_grid, summary.has_z ? 3 : 2, summary.n_genes};
    }
};

/// Find the tissue pieces of the input without logging or writing anything:
/// `--dry-run` and report_tissue_components share this pass.
TissueDetection detect_tissue(const std::string& coordinates, const RunOptions& opts,
                              const std::string& ncv_method, bool plot, int n_threads);

/// Thread-pool size: --threads (or config `threads`), else OMP_NUM_THREADS
/// (kept for existing scripts), else the physical cores.
int resolve_thread_count(int requested);

/// Stain images of the reports, checked before the (possibly long) run so that
/// a wrong path or a missing pixel size fails early.
std::vector<StainImageSpec> checked_stain_specs(const PlottingOptions& opts, bool used);

/// Write an HTML report atomically; a failed write throws (see optional_stage
/// in cmd_run).
void write_report_file(const std::string& path, const std::string& html, const std::string& what);

/// Provenance record of a run, next to the results: version, git commit, the
/// full command, the thread count and the input (and prior) file sizes. Kept
/// out of the parameter dump so that default dumps stay byte-identical.
void write_run_info(const std::string& path, const std::string& cli_cmd,
                    int n_threads, const std::string& input_path,
                    const PriorInputOptions& prior,
                    const nlohmann::json& extra = nlohmann::json());

/// One-line migration hint for known Julia-era flags that CLI11 rejects.
std::string julia_flag_hint(int argc, char* argv[]);

/// Start the global thread pool and log how many workers it has.
void start_thread_pool(int n_threads, int requested_threads);

/// Log level: BAYSOR_LOG_LEVEL (trace/debug/info/warn/error/critical/off),
/// default info. `debug` restores the per-iteration lines for development.
spdlog::level::level_enum resolve_log_level();

/// Warn when the predicted peak does not fit into the memory this process may
/// still allocate. `stage` names the check for the log.
void warn_if_estimate_exceeds_memory(
    const ResourceEstimate& estimate,
    const std::string& stage,
    bool include_plot_advice,
    double memory_limit_bytes = 0.0);

/// Predicted peak memory of each component run alone and of the whole dataset.
/// A component's gene count is not known before loading; the dataset's is an
/// upper bound.
ComponentPeaks component_peaks(
    const ComponentDetection& det,
    const DatasetSummary& summary,
    int n_threads,
    const std::string& ncv_method,
    bool plot,
    const SegmentationOptions& seg_opts);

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
    int n_threads);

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
    bool written_to_dump = false);

/// Quotes `arg` for a POSIX shell if needed.
std::string shell_quote(const std::string& arg);

/// A CLI11 check of an option value: `parse` throws for a bad value, and the
/// message becomes the parse error. The value is then a parse error (exit code
/// 105) like --iters or --polygon-format, not a run error (1).
template<class Parse>
std::function<std::string(const std::string&)> checked_value(Parse parse) {
    return [parse](const std::string& value) {
        try {
            parse(value);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };
}

/// The chunk options after the CLI's own overrides: --memory-limit against the
/// smallest workable limit, --chunk-target, --chunk-size and --chunk-halo.
/// Throws std::invalid_argument with the message of the failed check.
void fill_and_check_chunk_options(const RunOptions& opts);

/// The component options: --component-gap must be a positive number.
void fill_and_check_component_options(const RunOptions& opts);

/// `baysor run`: the automatic crop, the tissue-piece detection, the chunk plan
/// and the dispatch to the chunked run, the split run or one segmentation.
int cmd_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    RunCheckpoints& checkpoints,
    int n_threads);

/// `baysor run --dry-run`: the same option checks and crop as a run, then the
/// resource estimate from a cheap pass over the input. Writes nothing to disk.
int dry_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    int n_threads);

/// Output directory, log file, signals and checkpoints of `baysor run`, then
/// cmd_run.
int run_command(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const CheckpointOptions& checkpoint_opts,
    const std::string& cli_cmd,
    const std::string& resume_cmd,
    int n_threads);

} // namespace baysor
