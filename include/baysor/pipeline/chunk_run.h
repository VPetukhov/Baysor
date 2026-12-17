#pragma once

// The chunked run: the plan of a tissue piece's chunks, the scratch store that
// holds their core and halo rows, the shared fits, the per-chunk segmentation,
// the stitch, the finalisation of every piece and the reports of the run. The
// run's output files are written once for all pieces, directly from the chunk
// fragments (no per-piece copies under components/<id>/).

#include "baysor/cli/run_driver.h"
#include "baysor/chunked/chunks.h"
#include "baysor/reporting/output.h"
#include "baysor/utils/options.h"

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

/// Everything a chunked run needs before the store:
struct ChunkPreparation {
    ChunkPlan plan;
    ChunkPlanPrediction prediction;  ///< the plan's predicted peaks (one model)
    ChunkTableResult tables;  ///< the tables pass (empty when it did not run)
    bool has_tables = false;
    /// The run did not configure `[plotting] gene_composition_neighborhood`:
    /// the parameter dump records the resolved value (the monolith's rule on
    /// the whole dataset), while each piece's fit keeps the per-piece default
    /// (its own gene panel), so a multi-piece run's data stays as before.
    bool auto_composition_neighborhood = false;
};

/// Plan the chunks of every piece of the dataset: a piece at or below the core
/// cap is one chunk without halo, a larger piece is cut unless `--no-chunks`
/// (no cut: every piece one chunk). For a store (`need_tables`) the gene and
/// prior tables and, when the halo needs it, the scale are computed in
/// streaming passes over the input. For --dry-run the tables are read only
/// when the scale cannot be resolved from the options. Throws when the halo
/// cannot be built (no scale, unsupported prior) or a pass fails.
ChunkPreparation prepare_chunks(
    const TissueComponents& tissue,
    const std::string& coordinates,
    const RunOptions& opts,
    bool need_tables,
    bool plot = false);

/// Write the store of a prepared plan (with `reuse`, a resumed run, keep the
/// store of the earlier attempt when it was written for the same input, options
/// and plan) and refresh components.json / .png with the chunk layout. Returns
/// the store metadata.
ChunkStoreMeta store_chunks(
    const TissueComponents& tissue,
    const ChunkPreparation& chunks,
    const std::string& coordinates,
    const RunOptions& opts,
    const std::string& output,
    bool reuse = false);

/// The chunked path: every piece of the dataset goes through the chunk store,
/// the shared fits, the per-chunk segmentation, the stitch and the finalisation
/// of its chunks; the run's output files are then written once for all pieces.
/// `--resume` restarts at the last completed step (finished chunks are not
/// segmented again, a finished stitch and the chunk finalisation fragments are
/// kept; the shared output files are written again from them).
int run_chunked_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    bool resume,
    const std::string& resume_command,
    int n_threads,
    const std::vector<StainImageSpec>& stain_specs,
    const TissueComponents& tissue,
    ChunkPreparation& chunk_work);

/// Removes <output>/components/<id> for every id above `n_pieces` (all of them
/// for `n_pieces == 0`): what an earlier build's multi-piece run left in the
/// output directory. Only directories named by a number.
void remove_stale_component_dirs(const std::string& output, std::size_t n_pieces);

/// Bytes per stored molecule the chunk store would write: the flags of its
/// record layout. The optional columns follow the loader's rule (the #189 rule,
/// so a text `transcript_id` that holds numbers is a field of the record), which
/// a probe of the first batch decides.
std::int64_t store_record_bytes(const std::string& input, const RunOptions& opts, bool has_z);

/// The plan's log/stdout lines: the summary, the prior cells (`chunk_prior_cells_summary`,
/// when there are any) and the chunk table.
std::vector<std::string> chunk_plan_lines(const ChunkPlan& plan);


/// A warning of the early check of a chunk plan.
struct ChunkPlanWarning {
    bool warning = true;
    std::string text;
};

/// The early warnings of a plan against the host memory and --memory-limit:
/// the plan's notes, a limit above the host, the run's predicted peak above
/// the host and above the limit. `prediction` is the one model's prediction
/// of the whole run.
std::vector<ChunkPlanWarning> chunk_plan_warnings(
    const ChunkPlan& plan, const RunOptions& opts, const ChunkPlanPrediction& prediction,
    const MemoryBudget& budget);

/// The report sample stride for a plan whose pieces hold `cells` initial cells:
/// the report stage's model (its fixed block, its measured per-sample-row cost
/// and its per-cell cost) against the memory limit. The stride is the number of
/// rows one sample row stands for. Multi-piece and multi-chunk plans cap the
/// sample at kReportSampleCap; with `one_piece_one_chunk` that cap does not
/// apply and only the report model's budget decides.
std::int64_t report_sample_stride_for(double memory_limit, std::int64_t core_molecules,
                                      std::int64_t cells, std::int64_t n_genes = 0,
                                      bool one_piece_one_chunk = false);

} // namespace baysor
