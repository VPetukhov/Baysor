#pragma once

// The `baysor run` driver: the types a run passes between its stages
// (RunArgs, TissueSections), the thread-pool, log and provenance helpers, the
// tissue-section detection and automatic crop of `run` and its dry run, and the
// option checks of the CLI.

#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/sections.h"
#include "baysor/data_loading/crop.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"

#include <nlohmann/json.hpp>
#include <spdlog/common.h>

#include <cstdint>
#include <functional>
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
    PolygonFormat polygon_format = PolygonFormat::FeatureCollection;
    std::string count_matrix_format;
    std::string crop;   ///< --crop auto[:N]; empty = none
    /// Messages for the log file (logged once it is open), e.g. what a
    /// platform flag detected.
    std::vector<std::string> notes;
};

/// The tissue sections of a run, the dataset summary from the same pass and
/// the predicted peak memory of each section.
struct TissueSections {
    SectionDetection det;
    SectionPeaks peaks;
    /// The chunk plan's 16 µm mass/signal grid of the detection pass.
    ChunkGrid plan_grid;
    DatasetSummary summary;
    int n_dims = 2;
    int n_genes = 0;
    /// The density input of the -m estimate (min_molecules.h), counted in the
    /// same pass when the scale was known before it: molecules per disc of
    /// radius `density_scale`; < 0 otherwise (the estimate then reads the
    /// coarse grid `det.grid`).
    double density_n = -1.0;
    double density_scale = 0.0;
    bool density_exact = false;
};

/// Find the tissue sections of the input and the dataset summary from one
/// streaming pass, without logging or writing anything: `baysor run` and its
/// dry run share this pass.
TissueSections detect_tissue(const std::string& coordinates, const RunOptions& opts);

/// Thread-pool size: --threads (or config `threads`), else OMP_NUM_THREADS
/// (kept for existing scripts), else the physical cores the process may run on.
int resolve_thread_count(int requested);

/// Stain images of the reports, checked before the (possibly long) run so that
/// a wrong path or a missing pixel size fails early.
std::vector<StainImageSpec> checked_stain_specs(const PlottingOptions& opts, bool used);

/// Write an HTML report atomically; a failed write throws, and the run reports
/// it as a failed optional report stage.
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

/// Log level: BAYSOR_LOG_LEVEL (trace/debug/info/warn/warning/error/critical/off;
/// any case), default info. `debug` restores the per-iteration lines for development.
spdlog::level::level_enum resolve_log_level();

/// Apply `--crop auto[:N]` to the molecule input options.
///
/// The chosen window is written into the coordinate bounds, so loading, the
/// prior and the parameter dump all see the same explicit bounds. `--crop auto`
/// is deterministic for the same input, so a `--resume` of a cropped run picks
/// the same window again and the scratch's bounds still match.
void apply_auto_crop(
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

/// Check the run options after the CLI's own overrides: `[sections] gap` must
/// be a positive number, and --memory-limit against the smallest workable
/// limit, `[chunks] molecules` and `[chunks] halo`. Throws
/// std::invalid_argument with the message of the failed check.
void check_run_options(const RunOptions& opts);

/// `baysor run`: the automatic crop, the tissue-section detection, the chunk plan
/// and the chunked run.
int cmd_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    bool resume,
    const std::string& resume_cmd,
    int n_threads);

/// `baysor run --dry-run`: the same option checks and crop as a run, then the
/// resource estimate from a cheap pass over the input. Writes nothing to disk.
int dry_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    int n_threads);

/// Output directory, log file, signals and resume state of `baysor run`, then
/// cmd_run.
int run_command(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    bool resume,
    const std::string& cli_cmd,
    const std::string& resume_cmd,
    int n_threads);

} // namespace baysor
