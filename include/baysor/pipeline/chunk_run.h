#pragma once

// The chunked run: the plan of a tissue section's chunks, the scratch store that
// holds their core and halo rows, the shared fits, the per-chunk segmentation,
// the stitch, the finalisation of every section and the reports of the run. The
// run's output files are written once for all sections, directly from the chunk
// fragments (no per-section copies under sections/<id>/).

#include "baysor/cli/run_driver.h"
#include "baysor/data_loading/gene_map.h"
#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/min_molecules.h"
#include "baysor/reporting/output.h"
#include "baysor/utils/options.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace baysor {

/// What one segmentation or tissue section produced: the numbers of
/// run_info.json and the reports.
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

/// Everything a chunked run needs before the store:
struct ChunkPreparation {
    ChunkPlan plan;
    ChunkPlanPrediction prediction;  ///< the plan's predicted peaks (one model)
    ChunkTableResult tables;  ///< the tables pass (empty when it did not run)
    bool has_tables = false;
    /// The run did not configure `[plotting] gene_composition_neighborhood`:
    /// the parameter dump records the resolved value (the whole-dataset rule),
    /// while each section's fit keeps the per-section default (its own gene
    /// panel), so a multi-section run's data stays as before.
    bool auto_composition_neighborhood = false;
    /// The -m estimate of the run (min_molecules.h); with `-m auto` its value
    /// is the run's -m.
    MinMoleculesEstimate m_estimate;
};

/// Plan the chunks of every section of the dataset: a section at or below the core
/// cap is one chunk without halo, a larger section is cut into chunks. For a
/// store (`need_tables`) the gene and
/// prior tables and, when the halo needs it, the scale are computed in
/// streaming passes over the input. For --dry-run the tables are read only
/// when the scale cannot be resolved from the options. Throws when the halo
/// cannot be built (no scale, unsupported prior) or a pass fails.
/// Computes the -m estimate once the scale is known (`m_estimate`); with
/// `-m auto` it sets -m and the values derived from it in `opts`
/// (apply_min_molecules) before the plan.
ChunkPreparation prepare_chunks(
    const TissueSections& tissue,
    const std::string& coordinates,
    RunOptions& opts,
    bool need_tables,
    bool plot = false);

/// The scale and the -m estimate of `run` without a chunk plan (`preview` and
/// `segfree` with a prior): the tables pass of the run over `tissue`'s
/// sections, the scale (the given one, or the run's estimate from the prior),
/// then the estimate at that scale; with `-m auto` it sets -m and the derived
/// values in `opts`. Throws when no scale can be determined.
MinMoleculesEstimate estimate_scale_and_min_molecules(const TissueSections& tissue,
                                                      const std::string& coordinates,
                                                      RunOptions& opts);

/// The comment lines of the parameter dump for a `-m auto` estimate (none for
/// an explicit -m).
std::vector<std::string> min_molecules_dump_comments(const MinMoleculesEstimate& estimate);

/// Write the store of a prepared plan (with `reuse`, a resumed run, keep the
/// store of the earlier attempt when it was written for the same input, options
/// and plan) and refresh sections.json / .png with the chunk layout. Returns
/// the store metadata.
ChunkStoreMeta store_chunks(
    const TissueSections& tissue,
    const ChunkPreparation& chunks,
    const std::string& coordinates,
    const RunOptions& opts,
    const std::string& output,
    bool reuse = false);

/// The chunked path: every section of the dataset goes through the chunk store,
/// the shared fits, the per-chunk segmentation, the stitch and the finalisation
/// of its chunks; the run's output files are then written once for all sections.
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
    const TissueSections& tissue,
    ChunkPreparation& chunk_work,
    const std::optional<GeneMap>& gene_map);

/// The `gene_map` record of run_info.json: the file, its size and SHA-256.
nlohmann::json gene_map_run_info(const GeneMap& map);


/// Bytes per stored molecule the chunk store would write: the flags of its
/// record layout. The optional columns follow the loader's rule (the #189 rule,
/// so a text `transcript_id` that holds numbers is a field of the record), which
/// a probe of the first batch decides.
std::int64_t store_record_bytes(const std::string& input, const RunOptions& opts, bool has_z);

/// The plan's log/stdout lines: the summary, the prior cells (`chunk_prior_cells_summary`,
/// when there are any) and the chunk table.
std::vector<std::string> chunk_plan_lines(const ChunkPlan& plan);


/// The early warnings of a plan against the host memory and --memory-limit:
/// the plan's notes, a limit above the host, the run's predicted peak above
/// the host and above the limit. `prediction` is the one model's prediction
/// of the whole run.
std::vector<std::string> chunk_plan_warnings(
    const ChunkPlan& plan, const RunOptions& opts, const ChunkPlanPrediction& prediction,
    const MemoryBudget& budget);


} // namespace baysor
