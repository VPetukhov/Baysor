#pragma once

// The split run: a dataset with several tissue pieces is segmented one piece at
// a time into <output>/components/<id>/ (each as a separate `baysor run` would
// segment its molecules), then the per-piece outputs are merged into the
// top-level files. The chunked run reuses the same merge for its pieces.

#include "baysor/cli/run_driver.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/utils/options.h"

#include <nlohmann/json.hpp>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/spdlog.h>

#include <memory>

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

class RunCheckpoints;

/// File name of the marker a finished piece writes into its directory; read by
/// --resume to skip the piece.
extern const char* const kComponentDoneFile;

/// One component of a split run.
struct ComponentRun {
    int id = 0;
    std::string dir;              ///< <output>/components/<id>
    OutputPaths paths;
    SegmentationSummary summary;
    std::int64_t cell_offset = 0; ///< added to its cell numbers in the merged outputs
    int exit_code = 0;
    bool kept = false;            ///< finished by an earlier run (--resume)
    std::string failure;          ///< a check of the input failed for this piece (it is not merged)
    QcFlagSummary qc;             ///< the piece's QC summary, for the run report
};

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

/// Cells of piece c are numbered after those of pieces 1..c-1: the offset of
/// every piece's cell numbers in the merged outputs and in a run report.
void assign_cell_offsets(std::vector<ComponentRun>& runs);

nlohmann::json summary_to_json(const SegmentationSummary& s);
SegmentationSummary summary_from_json(const nlohmann::json& j);

/// Merge the per-component outputs of a split run into the top-level files,
/// write run_info.json and (with --plot) the overview report. Shared by the
/// plain split run and the chunked one (whose chunked pieces are components).
int merge_split_runs(
    const std::string& coordinates,
    const RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    int n_threads,
    const TissueComponents& tissue,
    std::vector<ComponentRun>& runs,
    RunCheckpoints& checkpoints,
    const nlohmann::json& chunks_block = nlohmann::json());

/// A dataset with several tissue pieces: segment each on its own, as a
/// separate `baysor run` on its molecules would (its own gene filter, scale,
/// initial cells, noise model, graph, clusters and NCV), one at a time into
/// <output>/components/<id>/, then merge the outputs into the top-level
/// files. The peak memory is that of the largest component.
int run_split(
    const std::string& coordinates,
    const RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    RunCheckpoints& checkpoints,
    int n_threads,
    const std::vector<StainImageSpec>& stain_specs,
    const TissueComponents& tissue);

} // namespace baysor
