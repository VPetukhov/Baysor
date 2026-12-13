#pragma once

// Chunks of a tissue piece ("component") that is larger than a molecule budget.
//
// The plan is a pure function of two 16 µm grids of the piece -- the counts of
// all kept molecules (the mass the budget counts) and the counts of the
// ambient-RNA mask (the signal of the cut weight) -- and of the budget. It does
// not depend on the input row order, the thread count or the machine. The
// default cut is the seam planner (M2-noinf of notes/limited-memory/chunks/
// REPORT.md §7): shape-planned strips, each cut the cheapest monotone staircase
// through the least connected tissue, admissible only when it keeps the planned
// chunk count. The shape-planned straight cut (S2) is the alternative; the cut
// step is a virtual interface.
//
// Ownership is by 16 µm bin of the chunk label grid (`chunk_of`), like
// `ComponentMap::component_of`. Bins of a component without molecules get the
// label of the nearest occupied bin of the same component (the chunk
// "territory"), so every molecule of the component belongs to exactly one
// chunk. A molecule is in the halo of another chunk only when its Euclidean
// distance to that chunk's territory (a union of bin rectangles) is at most h;
// the candidate bins are found with the exact rectangle distance, so a molecule
// within h is never missed and whole bins beyond h are not included.
//
// With a column prior segmentation every eligible prior cell is snapped whole
// into one chunk (ChunkParams::prior_cells, on by default): all of its stored
// molecules are core in the chunk of the cell centroid's bin (or, when that bin
// has no chunk, the chunk holding most of the cell's molecules), and in no other
// chunk. The geometric seams still choose the bin labels and stay cheap by
// preferring not to cross prior cells; the cell-to-chunk map is what gives the
// guarantee when a 16 µm seam cannot pass between 10 µm cells. The halo of a
// chunk covers the union of its bins and the bins of the cells snapped into it,
// so a core molecule of a snapped cell never loses a neighbour.
//
// With the exact balance (the default of this low-level interface, and
// --chunk-exact-balance of the run) every cut places its target mass within one
// row of bins, so a piece is cut into exactly ceil(mass / T) chunks unless the
// shape guard forbids a cut. With a soft target below T (the run's default)
// the piece is cut into ceil(mass / target) chunks and the seams may move mass
// between them as long as every core stays within T; after the exact halo a
// chunk whose core + halo exceeds the memory limit's row cap is split again.
//
// The store writes, in one streaming pass over the input, one columnar row per
// core and per halo molecule of every chunk: coordinates, the global gene id of
// the piece, the prior label, the input row number, the core/halo flag and the
// columns the outputs keep (transcript id, confidence, ...). Loading a chunk
// gives a MoleculeData equal to the monolith loader's data restricted to its
// rows: the same gene ids (the whole piece's gene list), prior labels, row
// filters and coordinates.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"

namespace baysor {

/// The peak of one per-chunk stage of a chunked run:
///
///     floor_bytes + bytes_per_gene_squared x genes^2
///         + base_bytes + bytes_per_row x (core + halo) rows
///                      + bytes_per_cell x initial cells of the chunk
///
/// `base_bytes` and the two slopes are the stage's own allocations, fitted on
/// the large chunks; `floor_bytes` is a fixed block measured on a small piece
/// that every run of that stage also pays (the gene-pair matrix of the MRF
/// start, the NCV anchor block, the noisy high-water mark the trace reports for
/// a stage that runs after a bigger one), and the gene-panel block is the
/// second fixed term. Both are paid on top of the stage's own work, so the row
/// cap subtracts them and the base from the limit before it divides the rest
/// by the per-row slope.
///
/// `bytes_per_cell` is non-zero for the stages that hold per-cell state; the
/// cell count is the chunk's initial cells (`n_cells_init` of the fit, which the
/// planner predicts from the piece's cells per row). The finalisation's cell
/// term uses the initial cells too: the kept cells are a fraction of them on
/// every measured dataset, and the coefficient absorbs that ratio.
///
/// `dims` selects a stage that has a different model in 2D and 3D (the phase-1
/// graph); 0 means the row applies to both.
///
/// The table is fitted to the stage peaks measured with
/// `BAYSOR_CHUNK_MEM_TRACE` on the audit kidney crop, `medium`, the 25.1 M
/// kidney crop and the whole ovarian slide, after the fixes of steps 1-5, and
/// checked against the kidney run 4 trace (older code); see
/// notes/limited-memory/chunks/impl-fix-s5-memory-model.md.
///
/// The two EM rows were lowered when the loops stopped rebuilding and copying
/// their streams: the `.mrfg` cache became the compact graph image read
/// straight into the graph (145 -> 105 B/row) and the `.nzg` image moves into
/// the noise graph instead of being copied per load (185 -> 145 B/row). The
/// rows stay above every measured EM peak (the 25.1 M crop traces the MRF fit
/// at 2.02 GiB and the noise fit at 0.66 GiB); see
/// notes/limited-memory/chunks/impl-io-1-streaming.md.
struct ChunkStageModel {
    const char* stage;
    double floor_bytes;
    double base_bytes;
    double bytes_per_row;
    double bytes_per_cell = 0.0;
    int dims = 0;  ///< 0: any, 2 or 3: the stage exists only in that dimension
    /// Bytes per gene squared of the stage's fixed block: the gene x gene
    /// matrices of the graph composition and the MRF start dominate the fixed
    /// cost of a chunk (a 18 k-gene panel pays 2.0-2.6 GiB, a 5 k one 0.2 GiB).
    /// The fixed block is `floor_bytes + bytes_per_gene_squared x genes^2`.
    double bytes_per_gene_squared = 0.0;
};
inline constexpr double kChunkModelGiB = 1024.0 * 1024.0 * 1024.0;
inline constexpr std::array<ChunkStageModel, 16> kChunkStageModels = {{
    // stage, floor, base, per row, per initial cell, dims, per gene^2
    {"phase 1 (3D)", 0.50 * kChunkModelGiB, 0.20 * kChunkModelGiB, 195.0, 0.0, 3, 0.0},
    {"phase 1 (2D)", 0.50 * kChunkModelGiB, 0.25 * kChunkModelGiB, 215.0, 0.0, 2, 0.0},
    {"far distances", 0.50 * kChunkModelGiB, 0.30 * kChunkModelGiB, 80.0},
    {"quantiles", 0.50 * kChunkModelGiB, 0.30 * kChunkModelGiB, 5.0},
    // The streamed noise chunk: the `.nzg` image read into the graph's own
    // arrays (no second copy), the distances, masks and pdf rows, and the
    // block's probabilities. 145 B/row replaces the 185 of the half-list
    // cache, which copied the image once per load.
    {"noise fit", 0.50 * kChunkModelGiB, 0.30 * kChunkModelGiB, 145.0},
    {"confidence", 0.50 * kChunkModelGiB, 0.30 * kChunkModelGiB, 80.0},
    {"initial cells", 0.50 * kChunkModelGiB, 0.30 * kChunkModelGiB, 33.0},
    // The streamed MRF chunk: the compact graph image (about 39 B/row) read
    // into the graph's own arrays, the input, the probabilities and the
    // E-step's copies. The old half list plus the rebuilt plain CSR was
    // 145 B/row; the image removes the CSR and its rebuild.
    {"MRF fit", 0.30 * kChunkModelGiB, 0.20 * kChunkModelGiB, 105.0, 0.0, 0, 4.8},
    {"NCV fit", 0.30 * kChunkModelGiB, 0.50 * kChunkModelGiB, 120.0, 0.0, 0, 4.8},
    // The fast colours' calibration of T: the rows and the filtered graph of one
    // chunk (`chunk_filtered_graph`: 17 B per row and per edge, the moment
    // arrays 32 B per row) on top of what the NCV fit left resident. Fitted on
    // the audit crop, `medium` and the 25.1 M crop (132 B per row, 0.43 GiB
    // fixed); returns 1.04-1.08.
    {"NCV calibration", 0.40 * kChunkModelGiB, 0.03 * kChunkModelGiB, 132.0},
    // The fast colours' averaging pass of one chunk: the phase-1 edges are read
    // again and the filtered graph rebuilt (the BMM loop drops its graph), then
    // two 3-float buffers, on top of the freed segmentation state. Fitted on
    // the audit crop, `medium` and the 25.1 M crop (149 B per row, 0.52 GiB
    // fixed); returns 1.01-1.48.
    {"NCV average", 0.50 * kChunkModelGiB, 0.02 * kChunkModelGiB, 149.0},
    // The fast colours' piece-wide stage: one chunk's averaged coordinates
    // (12 B per core row) and the Lab-map sample (3 floats x <= 2 M molecules),
    // on top of what the segmentation runs left resident. Rows = the piece's
    // largest chunk; fitted with the other two (0.45 GiB fixed);
    // returns 1.02-1.64.
    {"NCV colours", 0.45 * kChunkModelGiB, 0.00 * kChunkModelGiB, 12.0},
    {"segmentation", 0.50 * kChunkModelGiB, 0.35 * kChunkModelGiB, 145.0, 9.0e3},
    {"NCV projection", 0.50 * kChunkModelGiB, 0.15 * kChunkModelGiB, 149.0, 5.5e3},
    {".seg write", 0.50 * kChunkModelGiB, 0.15 * kChunkModelGiB, 120.0, 8.3e3},
    {"finalisation", 0.50 * kChunkModelGiB, 0.15 * kChunkModelGiB, 160.0, 4.0e3},
}};

/// The peak of the piece-wide output stages (they run once per piece; their
/// peak is the whole resident set at that point, so it also bounds the
/// high-water mark a later per-chunk stage inherits):
///
///     floor_bytes + bytes_per_gene_squared x genes^2 + raster_bytes
///         + base_bytes + bytes_per_row x core rows + bytes_per_cell x cells
///
/// The per-row term is the piece's core rows (the report's is its sample rows).
/// `raster_bytes` is a second fixed block paid like the floor, on top of the
/// linear part: the report's raster state (the inset windows' molecules and
/// their indices), which does not scale with the sample rows, the cells or the
/// genes.
struct PieceWideStageModel {
    const char* stage;
    double floor_bytes;
    double base_bytes;
    double bytes_per_row;
    double bytes_per_cell;
    double bytes_per_gene_squared = 0.0;
    double raster_bytes = 0.0;
};
inline constexpr std::array<PieceWideStageModel, 8> kPieceWideStageModels = {{
    // stage, floor, base, per piece row, per cell, per gene^2
    {"store", 2.40 * kChunkModelGiB, 0.10 * kChunkModelGiB, 2.0, 0.0},
    // The report holds a fixed block that does not grow with the sample rows,
    // the cells or the genes: 0.30 GiB of base state (the sample arrays' and the
    // cell table's scaffolding, the image) plus 0.247 GiB of raster state (the
    // inset windows' molecules and their spatial indices; every inset draws all
    // molecules of its window). The three traced runs of the current code (the
    // 25.1 M crop at 4 GiB, medium, the kidney run 5 log) determine the three
    // terms; the ovarian slide at 6 GiB (older report code) is the out-of-sample
    // check at 1.20. See notes/limited-memory/chunks/impl-ncv-fast.md, "Report
    // stage model".
    {"report", 0.00 * kChunkModelGiB, 0.30 * kChunkModelGiB, 467.0, 101.0, 0.0,
     0.247 * kChunkModelGiB},
    {"stitch", 0.80 * kChunkModelGiB, 0.10 * kChunkModelGiB, 2.0, 300.0},
    {"cell stats", 0.75 * kChunkModelGiB, 0.30 * kChunkModelGiB, 2.0, 900.0},
    {"count matrices", 1.50 * kChunkModelGiB, 0.30 * kChunkModelGiB, 2.0, 700.0},
    {"molecule table", 1.30 * kChunkModelGiB, 0.30 * kChunkModelGiB, 2.0, 700.0},
    {"polygons", 1.30 * kChunkModelGiB, 0.40 * kChunkModelGiB, 2.0, 1400.0},
    {"merge: pieces", 1.50 * kChunkModelGiB, 0.30 * kChunkModelGiB, 2.0, 700.0},
}};

/// The predicted peak of one stage for a chunk of `rows` core + halo rows and
/// `cells` initial cells (0 for a stage without a cell term). A stage that
/// exists only in another dimension does not apply: -1, so that the caller
/// can skip it.
std::int64_t chunk_stage_peak_bytes(const ChunkStageModel& stage, std::int64_t rows,
                                    std::int64_t cells = 0, int dims = 0,
                                    std::int64_t n_genes = 0);
/// The model of the named stage (std::invalid_argument for an unknown name).
const ChunkStageModel& chunk_stage_model(const std::string& stage);
/// The stage with the largest predicted peak for a chunk of `rows` rows and
/// `cells` initial cells in `dims` (0: ignore the dimension-specific rows and
/// use the larger of the two phase-1 rows).
const ChunkStageModel& chunk_peak_stage(std::int64_t rows, std::int64_t cells = 0, int dims = 0,
                                        std::int64_t n_genes = 0);
/// The predicted peak of the piece-wide output stage (the report and the
/// merges), in bytes.
std::int64_t piece_wide_stage_peak_bytes(const PieceWideStageModel& stage,
                                         std::int64_t rows, std::int64_t cells,
                                         std::int64_t n_genes = 0);
/// The model of the named piece-wide stage (std::invalid_argument when
/// unknown).
const PieceWideStageModel& piece_wide_stage_model(const std::string& stage);
/// The report's sample-row budget: how many sample rows the report stage can
/// hold within `memory_limit_bytes` next to `cells` cells, or -1 when the
/// limit cannot hold even one row. Uses the report row of
/// `kPieceWideStageModels`.
std::int64_t report_sample_row_budget(double memory_limit_bytes, std::int64_t cells,
                                      std::int64_t n_genes = 0);
// ============================================================================
// The EM loops' residency: the fill rule
// ============================================================================
//
// The noise fit and the MRF profile fit re-read the same chunk files on every
// EM iteration. Instead of one all-or-nothing decision per data class (all of
// a class in memory or all of it in files), the loops keep as much resident as
// the memory limit allows and stream the rest:
//
//     budget = limit - kChunkEmResidencyReserve - W x the largest chunk
//
// where W is the loop's "EM streamed chunk" model row below: the working set
// one streamed chunk needs on top of the resident set. The budget is filled in
// this order, by the bytes saved per byte held:
//   1. the MRF probabilities, chunk by chunk (each resident byte saves a read
//      and a write per iteration);
//   2. whole chunks' MRF graphs and inputs;
//   3. the noise posteriors, chunk by chunk;
//   4. whole chunks' `.nzg` noise caches.
// The two loops never hold their resident sets at the same time (the noise fit
// ends before the MRF fit starts), so each fills the whole budget; 1-2 and 3-4
// are therefore the two loops' orders. Every class fills chunk by chunk, and
// the chunks are visited in the fit's own order (ascending chunk id), so the
// plan depends on the limit and the model alone -- never on the host's free
// memory -- and two runs of the same plan choose the same residency on every
// machine.

/// The streamed working set of one EM loop: the bytes one streamed chunk needs
/// on top of what the loop keeps resident, per row of the largest chunk (core
/// plus halo rows).
///
/// The rows are fitted to the RSS traced during the EM iterations (not to the
/// stage peaks, which include the one-time gene-pair block):
/// - MRF chunk: the expanded graph image (37: the record blocks, the entry
///   words and the weight slots), the core flags (1), the `.mrf` input (12),
///   the probabilities (16 for four clusters) and the E-step's 16-bit
///   neighbour copy (16);
/// - noise chunk: the noise image (39), the distances (8), the core and prior
///   bits (2), the prior floor (8), the two pdf rows (16), the updating ids (4)
///   and the streamed posteriors (2).
///
/// The slopes traced on the 25.1 M crop at two chunk sizes (6.8 and 9.6 M
/// rows) are 84.9 (MRF) and 77.9 (noise) B/row; the rows carry a 3 % margin
/// for the kidney's 135 M-row chunks, which are not traced. See
/// notes/limited-memory/chunks/impl-io-2-residency.md.
struct ChunkEmStreamModel {
    const char* stage;
    double bytes_per_row;
};
inline constexpr std::array<ChunkEmStreamModel, 2> kChunkEmStreamModels = {{
    {"EM streamed chunk (MRF)", 88.0},
    {"EM streamed chunk (noise)", 80.0},
}};

/// The model of the named EM loop's streamed chunk (std::invalid_argument for
/// an unknown name).
const ChunkEmStreamModel& chunk_em_stream_model(const std::string& stage);

/// The fixed part of the fits the fill rule keeps free on top of the streamed
/// chunk: the process's base state and the loop's own scratch (the same 0.5 GiB
/// the stage model's floors carry; measured 0.2-0.4 GiB during the iterations).
inline constexpr std::int64_t kChunkEmResidencyReserve = std::int64_t{512} << 20;

/// One EM loop's residency across its iterations.
struct ChunkEmLoopResidency {
    /// A plan exists: the fit has a --memory-limit (or the fallback decided).
    bool planned = false;
    /// The --memory-limit the plan was made for (0: no limit).
    std::int64_t limit_bytes = 0;
    /// What the resident set may take: limit - reserve - streamed, >= 0.
    std::int64_t budget_bytes = 0;
    /// W x the largest chunk: the working set one streamed chunk needs.
    std::int64_t streamed_bytes = 0;
    /// The bytes of all the probabilities (the MRF floats or the noise
    /// posteriors, one vector per chunk) and the part of them kept resident.
    std::int64_t probabilities_bytes = 0;
    std::vector<char> probabilities_resident;  ///< per chunk, in the caller's order
    std::int64_t resident_probability_bytes = 0;
    int resident_probability_chunks = 0;
    /// Every chunk's probabilities are resident (the fit's "in memory" mode).
    bool probabilities_in_memory = false;
    /// The bytes all the chunks' data takes when resident (the sum of
    /// `chunk_resident_bytes`) and when streamed (the sum of the files read).
    std::int64_t chunk_bytes = 0;
    std::int64_t chunk_stream_bytes = 0;
    /// Per chunk, in the caller's order: its data (graph and input, or the
    /// `.nzg` cache) stays resident across the iterations.
    std::vector<char> chunk_resident;
    /// The bytes of the resident set: the probabilities plus the chunks.
    std::int64_t resident_bytes = 0;
    /// The bytes one iteration reads: the non-resident probabilities and
    /// chunks (what the loop reads from disk per pass).
    std::int64_t streamed_read_bytes = 0;
    /// How many chunks are resident.
    int resident_chunks = 0;
};

/// The fill rule for one EM loop. `stream` is the loop's streamed-chunk row,
/// `largest_rows` the largest chunk's core + halo rows,
/// `chunk_probability_bytes` the loop's probabilities per chunk (the MRF
/// floats, or the noise posteriors), `chunk_resident_bytes` the bytes each
/// chunk's data takes when resident and `chunk_stream_bytes` what one iteration
/// reads of it from the files (the same size; they differ by the files' headers
/// and by the in-memory form of the cache). The probabilities fill the budget
/// chunk by chunk first; then the chunks' data, each one kept when it still
/// fits (a chunk that does not fit is skipped, not the rest of the list).
/// `probabilities_mode` and `chunks_mode` force a class in memory (1) or into
/// files (0) after the plan; -1 keeps the fill's answer. With
/// `memory_limit_bytes <= 0` there is no budget: nothing is planned
/// (`planned == false`) and the caller applies its own fallback.
ChunkEmLoopResidency plan_chunk_em_residency(
    std::int64_t memory_limit_bytes, const ChunkEmStreamModel& stream,
    std::int64_t largest_rows, const std::vector<std::int64_t>& chunk_probability_bytes,
    const std::vector<std::int64_t>& chunk_resident_bytes,
    const std::vector<std::int64_t>& chunk_stream_bytes, int probabilities_mode = -1,
    int chunks_mode = -1);

/// The halo reserve of the core cap: the planner aims a chunk's core at
/// `row_cap / (1 + kChunkHaloReserve)`. 0.20 covers the largest bin-level halo
/// measured on the study slides (28 %) at the default target 0.9
/// (0.9 x 1.28 = 1.15 < 1.20), so the default plan does not rely on the
/// post-halo split; a chunk whose actual core + halo still exceeds the cap is
/// split again after the plan (plan_chunks).
inline constexpr double kChunkHaloReserve = 0.20;

/// The predicted peak of one chunk with `rows` core + halo rows and `cells`
/// initial cells: the largest of its stages.
std::int64_t chunk_peak_bytes(std::int64_t rows, std::int64_t cells = 0, int dims = 0,
                              std::int64_t n_genes = 0);
/// The fixed part of one stage's peak: its floor, the gene x gene block and
/// its base (what it holds before the first row).
double chunk_stage_fixed_bytes(const ChunkStageModel& stage, std::int64_t n_genes = 0);
/// The largest number of (core + halo) rows a chunk may hold within
/// `memory_limit_bytes` by every stage of the model above, when the piece has
/// `cells_per_row` initial cells per core molecule. 0 when the limit does not
/// cover a stage's fixed part and one row: no chunk fits it (a nonzero cap
/// always has `chunk_peak_bytes(cap) <= memory_limit_bytes`).
std::int64_t chunk_row_cap(double memory_limit_bytes, double cells_per_row = 0.0,
                           int dims = 0, std::int64_t n_genes = 0);
/// The core cap a plan starts from: `chunk_row_cap() / (1 + halo_reserve)`.
std::int64_t chunk_core_cap(double memory_limit_bytes,
                            double halo_reserve = kChunkHaloReserve,
                            double cells_per_row = 0.0, int dims = 0,
                            std::int64_t n_genes = 0);
/// The smallest memory limit that can hold a chunk of `min_rows` (core + halo)
/// rows with `cells_per_row` initial cells and `n_genes` genes, and the stage
/// that sets it: the stage's fixed part (floor, gene block and base) plus its
/// per-row terms. A limit below this cannot hold even the smallest chunk: it
/// stops a run or a dry run with an error that names this value and the stage.
/// `chunk_row_cap(chunk_min_memory_limit(r, c, d, g).bytes, c, d, g) >= r`.
struct ChunkMinMemoryLimit {
    std::int64_t bytes = 0;
    std::int64_t rows = 0;
    double cells_per_row = 0.0;
    double fixed_bytes = 0.0;  ///< the binding stage's fixed part
    const ChunkStageModel* stage = nullptr;
};
ChunkMinMemoryLimit chunk_min_memory_limit(std::int64_t min_rows = 1,
                                           double cells_per_row = 0.0, int dims = 0,
                                           std::int64_t n_genes = 0);

/// The budgets and geometry of the chunk plan.
struct ChunkParams {
    /// Molecules in a chunk core (T): the hard cap of a chunk core. A
    /// component with more molecules is chunked; a component with at most T
    /// runs as today.
    std::int64_t molecule_budget = 16'000'000;
    /// The soft target size of a chunk core in molecules: the plan aims at
    /// `ceil(mass / target_molecules)` chunks and lets the seams move mass up
    /// to `molecule_budget` per chunk (the target is a fraction of the cap
    /// set by the memory limit). 0 keeps the exact balance at
    /// `molecule_budget` (minimal chunk count) and reproduces C3b.
    std::int64_t target_molecules = 0;
    /// The memory limit's cap on a chunk's rows (core + halo): after the exact
    /// halo, a chunk whose core + halo exceeds it is split again. 0 disables
    /// the check (the raw planner of the tests and C3b).
    std::int64_t row_budget = 0;
    /// The plan's grid (design §3.3).
    double bin_um = 16.0;
    /// The halo is h = halo_factor x scale; an explicit `halo_um > 0` wins.
    double halo_factor = 6.0;
    double halo_um = -1.0;
    /// Chunks of one piece share their fitted parameters unless this is false
    /// (recorded in the store; the fits are a later task).
    bool shared_parameters = true;
    /// The seam planner ("M2-noinf" of notes/limited-memory/chunks/REPORT.md
    /// §7) is the default; false selects the shape-planned straight cut (S2).
    bool seam = true;
    /// Plan every component of the piece, whatever its mass: a component at or
    /// below the budget becomes one chunk. A run that chunked a dataset uses
    /// this so that its small pieces are written by the same path.
    bool chunk_every_component = false;
    /// Exact balance: every cut places its target mass within one row of bins
    /// and the piece gets exactly ceil(mass / T) chunks unless the shape guard
    /// forbids it. With `target_molecules` below the budget it is the soft
    /// target instead; with both off it reproduces the prototype of the
    /// geometry study (parity fixtures).
    bool exact_balance = true;
    /// The seam parameters of the geometry report §7.4.
    double seam_band = 0.10;  ///< band half-width, fraction of the side
    int seam_step = 3;        ///< maximum staircase step, bins per row
    /// 0: a cut may not raise the chunk count (the default); 1: one extra
    /// chunk is allowed (the prototype's `extra_chunk`, exact balance off).
    int seam_extra_chunk = 0;
    /// A leaf-sized side keeps an occupied-bbox aspect at most this.
    double seam_max_aspect = 2.5;
    /// Snap every eligible prior cell whole into one chunk (on by default; the
    /// run disables it with --no-chunk-prior-cells). Without a column prior
    /// nothing is snapped and the plan is byte-identical.
    bool prior_cells = true;
    /// The cap on an eligible cell's bounding-box diagonal in coordinate
    /// units; <= 0 means the halo h (6 x scale by default). A larger label is
    /// not moved whole (it is reported as too large).
    double prior_cell_cap_um = -1.0;
    /// The seam cost of crossing one prior cell, in units of the region's mean
    /// occupied-bin signal: a cell crossing costs this many average signal
    /// edges. 20 is the measured default of impl-prior-cells.md.
    double prior_cell_weight = 20.0;
};

/// The largest share of the chunk budget one prior cell may take to be snapped
/// whole: a cell above it could push a chunk over the cap by itself and is
/// reported as too many molecules.
inline constexpr double kChunkPriorCellMassFraction = 0.05;

/// 16 µm mass and signal grids and the component of every bin. Row-major, x
/// fastest; bin (i, j) is floor(x / bin_um) = origin_x + i.
struct ChunkGrid {
    double bin_um = 16.0;
    std::int64_t origin_x = 0;
    std::int64_t origin_y = 0;
    std::int64_t nx = 0;
    std::int64_t ny = 0;
    std::vector<std::int64_t> mass;       ///< all kept molecules per bin
    std::vector<std::int64_t> signal;     ///< masked molecules per bin
    std::vector<std::int32_t> component;  ///< component of the bin; 0 outside

    std::int64_t n_bins() const { return nx * ny; }
    std::int64_t mass_at(std::int64_t i, std::int64_t j) const {
        return mass[static_cast<std::size_t>(j * nx + i)];
    }
    std::int64_t signal_at(std::int64_t i, std::int64_t j) const {
        return signal[static_cast<std::size_t>(j * nx + i)];
    }
    std::int32_t component_at(std::int64_t i, std::int64_t j) const {
        return component[static_cast<std::size_t>(j * nx + i)];
    }
    std::int64_t index_of(double x, double y) const;
};

/// The bounding box of one eligible prior cell in absolute plan bins
/// (half-open), used by the seam cost of the cut planner.
struct ChunkCellBox {
    std::int32_t i0 = 0, i1 = 0, j0 = 0, j1 = 0;
};

/// A region of a component: its occupied bounding box (absolute bins) and its
/// mass/signal/occupied mask, row-major over the box.
struct ChunkRegionView {
    std::int64_t width = 0;   ///< bins along x
    std::int64_t height = 0;  ///< bins along y
    /// Absolute grid bin of the region's local bin (0, 0).
    std::int64_t i0 = 0, j0 = 0;
    const std::int64_t* mass = nullptr;
    const std::int64_t* signal = nullptr;  ///< null when nothing has a signal
    const std::uint8_t* occupied = nullptr;
    std::int64_t total_mass = 0;
    /// Eligible prior-cell boxes of the component (null without a prior).
    const ChunkCellBox* cells = nullptr;
    std::size_t n_cells = 0;
};

/// One cut of a region. For axis 'x' the boundary has one entry per row of the
/// region (the first bin of the right strip); for axis 'y' one entry per
/// column (the first bin of the lower strip), in region-local coordinates.
struct ChunkCut {
    char axis = 'x';
    std::vector<std::int64_t> boundary;
};

/// The parameters of the cut step, shared by both planners.
struct ChunkCutOptions {
    /// The molecule budget T (the hard cap of a chunk core; 0 disables the
    /// exact/soft balance).
    std::int64_t molecule_budget = 0;
    /// The soft target of a chunk core; 0 = the exact balance at the budget.
    std::int64_t target_molecules = 0;
    /// Cuts are at least this many bins from either end of the region.
    int margin_bins = 0;
    /// Exact balance (see ChunkParams::exact_balance); false with a target
    /// below the budget selects the soft target.
    bool exact_balance = true;
    double seam_band = 0.10;
    int seam_step = 3;
    int seam_extra_chunk = 0;
    double seam_max_aspect = 2.5;
    /// The seam cost of crossing one prior cell, in units of the region's mean
    /// occupied-bin signal (ChunkParams::prior_cell_weight).
    double prior_cell_weight = 20.0;
};

/// The replaceable cut step of the planner. `plan_region` returns the cuts that
/// split a region holding `leaves = ceil(mass / T)` leaves into its strips, in
/// order; a cut takes everything before its boundary. The seam planner
/// (`SeamChunkCutter`, the default) and the shape-planned straight cut
/// (`ShapeChunkCutter`, S2) implement it.
class ChunkCutPlanner {
public:
    virtual ~ChunkCutPlanner() = default;
    virtual std::vector<ChunkCut> plan_region(const ChunkRegionView& region,
                                              std::int64_t leaves) const = 0;
    /// Diagnostics of the cuts planned since the last call (a guard fallback, a
    /// cut whose exact balance was unreachable). Drained by `plan_chunks`.
    virtual std::vector<std::string> take_notes() const { return {}; }
};

/// S2 of notes/limited-memory/chunks/REPORT.md: an aspect-planned guillotine
/// with straight cuts, at least `margin_bins` bins from either end of the
/// region's occupied bounding box. With exact balance a cut gets one jog of a
/// suffix of its rows so that the target mass is hit within one row of bins.
class ShapeChunkCutter : public ChunkCutPlanner {
public:
    explicit ShapeChunkCutter(ChunkCutOptions opts = {}) : opts_(opts) {}
    std::vector<ChunkCut> plan_region(const ChunkRegionView& region,
                                      std::int64_t leaves) const override;
    std::vector<std::string> take_notes() const override;

private:
    ChunkCutOptions opts_;
    mutable std::vector<std::string> notes_;
};

/// The recommended planner: the shape plan of §7.2 with the edge-weight seam
/// DP of §7.4 (the cheapest monotone staircase whose cut weight is the sum of
/// the bin edges it crosses; λ-bisected per-row balance), the no-inflation
/// admissibility rule and the aspect guard of §7.2. With exact balance the
/// chosen staircase gets one jog of a suffix of its rows and the region keeps
/// exactly ceil(mass / T) chunks.
class SeamChunkCutter : public ChunkCutPlanner {
public:
    explicit SeamChunkCutter(ChunkCutOptions opts = {}) : opts_(opts) {}
    std::vector<ChunkCut> plan_region(const ChunkRegionView& region,
                                      std::int64_t leaves) const override;
    std::vector<std::string> take_notes() const override;

private:
    ChunkCutOptions opts_;
    mutable std::vector<std::string> notes_;
};

/// One prior cell as the planner and the store see it: the exact rows of the
/// cell after the gene filters (`molecules`), its bounding box and centroid,
/// and the plan bins those rows occupy. The bins are a CSR into
/// `ChunkPriorInput::bins` / `bin_counts`.
struct ChunkPriorCell {
    int component = 0;
    int prior_index = 0;  ///< index into the component table's prior_names
    std::int64_t molecules = 0;  ///< stored rows of the cell (gene filters on)
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;  ///< coordinate units
    double cx = 0, cy = 0;                              ///< centroid
    bool crosses_pieces = false;  ///< its label appears in two tissue pieces
    bool bin_overflow = false;    ///< more than the inline bin list of the scan
    std::int64_t bin_begin = 0, bin_end = 0;

    double diagonal() const {
        const double dx = x_max - x_min;
        const double dy = y_max - y_min;
        return std::sqrt(dx * dx + dy * dy);
    }
};

/// The prior cells of the chunked components, flattened.
struct ChunkPriorInput {
    std::vector<ChunkPriorCell> cells;
    std::vector<std::int32_t> bins;       ///< plan grid bin indices
    std::vector<std::int32_t> bin_counts;  ///< stored rows of the cell in the bin
    /// Input rows with no assigned prior label (they keep the geometric rule).
    std::int64_t unassigned_molecules = 0;
};

/// Why a prior cell was or was not snapped whole into one chunk.
enum class ChunkPriorStatus : std::uint8_t {
    Snapped = 0,
    TooLarge = 1,           ///< bounding-box diagonal above the cap
    TooManyMolecules = 2,   ///< above kChunkPriorCellMassFraction of the budget
    CrossingPieces = 3,     ///< the label appears in more than one tissue piece
    NoMolecules = 4,        ///< no stored molecule after the gene filters
    NoChunk = 5,            ///< no chunk holds the centroid or most of its bins
    NotEvaluated = 6,       ///< snapping is off
};

/// What the plan did with one prior cell.
struct ChunkPriorCellResult {
    int component = 0;
    int prior_index = 0;
    int chunk = 0;  ///< the snapped core chunk; 0 when it kept the geometric rule
    ChunkPriorStatus status = ChunkPriorStatus::NotEvaluated;
    bool crossed = false;  ///< the geometric seams cross the cell's bins
};

/// The prior-cell counts of a plan: the log line, the dry run and the report.
struct ChunkPriorStats {
    std::int64_t cells = 0;
    std::int64_t crossed = 0;   ///< eligible cells whose bins span >1 geometric chunk
    std::int64_t snapped = 0;   ///< cells moved whole into one core
    std::int64_t left_too_large = 0;
    std::int64_t left_too_many_molecules = 0;
    std::int64_t left_crossing_pieces = 0;
    std::int64_t left_no_molecules = 0;
    std::int64_t left_no_chunk = 0;
    /// Input rows with no assigned prior label (they keep the geometric rule).
    std::int64_t unassigned_molecules = 0;
};

/// One chunk of the plan.
struct ChunkInfo {
    int id = 0;            ///< global 1..n_chunks
    int component = 0;     ///< the tissue piece
    int local_id = 0;      ///< 1..n_chunks_of_component (depth-first)
    /// Stored molecules of the core after snapping (the grid mass of the
    /// territory when no prior cell is snapped); core_bins is the geometric
    /// territory's bin count.
    std::int64_t core_molecules = 0;
    std::int64_t core_bins = 0;
    std::int64_t halo_molecules = 0;   ///< grid mass of the halo bins (upper bound)
    std::int64_t halo_bins = 0;
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;  ///< territory bbox, µm
    std::int64_t predicted_peak_bytes = 0;  ///< filled by predict_chunk_peaks
    std::int64_t predicted_cells_init = 0;  ///< the chunk's share of the piece's cells
    const char* predicted_binding_stage = nullptr;  ///< the stage of the peak
};

/// The chunk label grid: one label per 16 µm bin (0 outside the chunked
/// components). Like ComponentMap, a coordinate outside the grid maps to the
/// nearest edge bin.
class ChunkMap {
public:
    double base_bin = 16.0;
    std::int64_t origin_x = 0, origin_y = 0;
    std::int64_t nx = 0, ny = 0;
    int n_chunks = 0;
    std::vector<std::int32_t> labels;  ///< row-major, x fastest

    double bin_size() const { return base_bin; }
    /// Chunk of a molecule at (x, y): 1..n_chunks, 0 when the map is empty.
    int chunk_of(double x, double y) const;
    /// The chunk of a bin (0 for an empty bin or an unlabelled one).
    int chunk_at(std::int64_t i, std::int64_t j) const;
    std::string to_json() const;
    static ChunkMap from_json(const std::string& text);
    bool operator==(const ChunkMap& other) const;
};

/// The extent of one snapped prior cell in coordinate units: the bounding box
/// of its stored molecules. It is a halo source of the cell's chunk, so a
/// molecule within `halo_um` of any molecule of the cell is in the halo.
struct ChunkHaloBox {
    int chunk = 0;
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;
};

/// A chunk plan: the grids, the labels, the chunks and the candidate halo bins
/// of every bin (a chunk id may appear in the halo of several bins; a bin is in
/// the halo of at most one chunk per chunk, i.e. no duplicates).
struct ChunkPlan {
    ChunkParams params;
    double halo_um = 0;
    int halo_bins = 0;    ///< candidate search radius, ceil(halo_um / bin_um) + 1
    int margin_bins = 0;  ///< ceil(4 * halo_um / bin_um)
    ChunkGrid grid;
    ChunkMap map;
    std::vector<ChunkInfo> chunks;
    /// CSR over the grid bins: the chunks whose territory comes within
    /// `halo_um` of the bin's rectangle (excluding the bin's own chunk). A row
    /// is written only when the molecule itself is within `halo_um` of the
    /// territory (`chunk_halo_contains`).
    std::vector<std::int32_t> halo_offsets;  ///< n_bins + 1
    std::vector<std::int32_t> halo_chunks;
    /// CSR over the grid bins: the snapped prior cells whose own bounding box
    /// overlaps the bin (a cell box may be in several bins). The exact halo
    /// test measures the distance to the cell's box, not to the whole bin, so
    /// the halo around a snapped cell is its extent plus `halo_um` and not one
    /// bin more. `snapped_chunks` and `snapped_boxes` are parallel to the CSR
    /// entries.
    std::vector<std::int32_t> snapped_offsets;  ///< n_bins + 1
    std::vector<std::int32_t> snapped_chunks;
    std::vector<ChunkHaloBox> snapped_boxes;
    std::vector<std::string> notes;  ///< unsplittable regions and checks
    /// The post-halo cap check: how many chunks were split again because their
    /// core + halo exceeded `params.row_budget`, and the number of rounds.
    int split_chunks = 0;
    int split_rounds = 0;
    /// The prior cells of the piece and their snapped chunks (empty without a
    /// prior or with the snapping switched off).
    std::vector<ChunkPriorCellResult> prior_results;
    ChunkPriorStats prior_stats;

    std::int64_t total_molecules() const;            ///< all components of the grid
    std::int64_t chunked_molecules() const;          ///< the chunked components
    std::int64_t largest_chunk_molecules() const;    ///< core + halo
    std::size_t n_chunks_of_component(int component) const;
};

/// Plan the chunks of every component that holds more than
/// `params.molecule_budget` molecules. `grid.component` must assign every bin
/// to a component (0 only outside the detection). With `planner == nullptr` the
/// planner selected by `params` is used: the seam planner (default) or S2. The
/// halo needs a scale: pass `params.halo_um > 0` or set `params`' `halo_factor`
/// and the resolved scale in `scale`.
ChunkPlan plan_chunks(const ChunkGrid& grid, const ChunkParams& params, double scale,
                      const ChunkCutPlanner* planner = nullptr,
                      const ChunkPriorInput* prior_cells = nullptr);

/// True when the point (x, y) is within `halo_um` of a core source of `chunk`:
/// the union of the rectangles of the chunk's 16 µm bins in `plan.map` and the
/// boxes of the prior cells snapped into it. This is the exact halo test of the
/// store (a bin-level candidate search, then the molecule's own distance to the
/// source); it scans the `halo_bins` neighbourhood of the molecule's bin and
/// returns false when no source of the chunk is within reach.
bool chunk_halo_contains(const ChunkPlan& plan, int chunk, double x, double y);

/// The same test for many points: precomputes the offset list of the halo
/// neighbourhood and is what `write_chunk_store` uses. The sources are the
/// chunk's territory bins and the boxes of its snapped prior cells.
class ChunkHaloProbe {
public:
    explicit ChunkHaloProbe(const ChunkPlan& plan);
    bool contains(int chunk, double x, double y) const;
    /// Every chunk whose territory or snapped-cell box is within `halo_um` of
    /// the point, without duplicates; `out` is cleared. This is the store's
    /// halo lookup (the same sources as contains()).
    void chunks_near(double x, double y, std::vector<int>& out) const;

private:
    const ChunkPlan* plan_ = nullptr;
    /// (di, dj) of the bins that can hold a source within halo_um of a point of
    /// the centre bin, cheapest first.
    std::vector<std::array<int, 2>> offsets_;
    int radius_ = 0;
};

/// True when at least one component of the grid holds more than the budget.
bool chunking_needed(const ChunkGrid& grid, std::int64_t molecule_budget);

/// Fill `predicted_peak_bytes`, `predicted_cells_init` and
/// `predicted_binding_stage` of every chunk: the chunk's share of the piece's
/// initial cells (`cells_per_row` x core + halo rows) and the largest stage of
/// kChunkStageModels at those counts. `dims` selects the phase-1 row (0 keeps
/// the larger of the two). The other arguments are kept for the callers of the
/// earlier whole-run model and are unused.
void predict_chunk_peaks(ChunkPlan& plan, int n_genes, int n_dims, int n_threads,
                         bool ncv_colors, bool plot, const SegmentationOptions& seg_opts,
                         double cells_per_row = 0.0);

/// Build the 16 µm plan grid from the detection: mass from the 16 µm density
/// grid of the same pass, signal from the masked fine grid, component from the
/// detection map.
ChunkGrid chunk_grid_from_detection(const DensityGrid& density16, const FineGrid& fine,
                                    const ComponentDetection& detection);

/// True when the given store directory looks like a chunk store.
bool is_chunk_store(const std::string& dir);

// ============================================================================
// Component tables of a chunked run
// ============================================================================

/// The prior-table geometry the tables pass accumulates for the snapping and
/// the seam cost: the exact stored rows of every label (CSR into the plan
/// grid), its box and centroid. Empty when the scan did not ask for it.
struct ChunkPriorGeometry {
    std::vector<double> cx, cy;
    std::vector<double> x_min, x_max, y_min, y_max;
    std::vector<std::int64_t> molecules;
    std::vector<std::int64_t> bin_offsets;  ///< n + 1
    std::vector<std::int32_t> bins;         ///< plan grid bin indices
    std::vector<std::int32_t> bin_counts;
    std::vector<std::uint8_t> bin_overflow;
};

/// The gene and prior tables of one chunked component, exactly as the
/// monolith loader would build them from the component's rows.
struct ChunkComponentTable {
    int component = 0;
    std::int64_t n_molecules = 0;          ///< grid molecules of the component
    std::vector<std::string> gene_names;   ///< sorted; gene id = index + 1
    std::vector<std::int64_t> gene_counts;
    std::vector<std::string> prior_names;  ///< sorted labels seen by the loader
    /// Atera's packed cell ids, parallel to prior_names (empty for a column
    /// prior of a tabular input).
    std::vector<std::uint64_t> prior_keys;
    std::vector<std::int64_t> prior_counts;
    /// 0 when the label is filtered out by --min-molecules-per-segment.
    std::vector<int> prior_ids;
    /// Parallel to prior_names when `prior_geometry` is set; empty otherwise.
    ChunkPriorGeometry prior_geometry;
    bool prior_geometry_set = false;
    /// Parallel to prior_names, filled by the run: 1 when the label appears in
    /// two or more tissue pieces.
    std::vector<std::uint8_t> prior_crosses_pieces;
    double scale = -1;
    double scale_std = -1;
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;
    bool has_prior_column = false;
};

/// Which rows the loader counts for the prior label table: every row that
/// passes the static filters (CSV), or only rows of kept genes (Parquet,
/// Atera). The store reproduces the monolith loader of the input format.
enum class ChunkPriorCount { AllStaticRows, KeptGenes };

struct ChunkTableResult {
    std::vector<ChunkComponentTable> components;
    bool input_has_z = false;
    bool input_has_transcript_id = false;
    bool input_has_confidence = false;
    bool input_has_cluster = false;
    std::int64_t n_rows = 0;  ///< data rows of the input
    /// Rows of the chunked pieces with no assigned prior label (only counted
    /// when the scan asks for the prior-cell geometry).
    std::int64_t unassigned_prior_rows = 0;
    /// Passes over the input this scan needed: 1 when the first pass saw
    /// exactly the stored rows, 2 when --min-molecules-per-gene dropped rows
    /// (the kept-gene prior counts and the prior-cell geometry are then the
    /// stored rows' only).
    int passes = 0;
};

/// The options of a streaming pass over the input for the chunk tables/store.
struct ChunkScanSpec {
    std::string input;
    MoleculeInputOptions molecules;
    PriorInputOptions prior;
    ComponentMap components;
    std::vector<int> chunked_components;  ///< components that need chunks
    int min_molecules_per_segment = 0;
    int min_molecules_per_cell = 3;
    /// Estimate the scale from the prior (column priors only): the radii of the
    /// segment centroids. When false, `table_scale` must be > 0 for the halo.
    bool estimate_scale_from_prior = false;
    double table_scale = -1;  ///< an explicit scale (not estimated)
    bool need_prior_counts = true;
    /// Accumulate the exact stored rows, boxes and bins of every prior cell
    /// (`ChunkComponentTable::prior_geometry`); needs `plan_grid`.
    bool need_prior_cells = false;
    /// The run writes the expected-count layer (the store's free-space check
    /// counts the `.seg` expected block).
    bool expected_counts = false;
    const ChunkGrid* plan_grid = nullptr;
};

/// One pass over the input for the gene tables of the chunked components and,
/// when needed, the prior centroids, the prior counts and the prior-cell
/// geometry. A second pass runs only when `--min-molecules-per-gene` drops
/// rows: the kept-gene prior rule and the prior-cell geometry then cover the
/// stored rows, not every row of a kept gene (`ChunkTableResult::passes`).
ChunkTableResult scan_chunk_tables(const ChunkScanSpec& spec);

/// The prior-count rule of an input format (CSV counts all static rows, the
/// tabular-native and Atera loaders only rows of kept genes).
ChunkPriorCount chunk_prior_count_rule(const std::string& path,
                                       const PriorInputOptions& prior);

/// Flatten the prior geometry of the scanned tables into the planner's input.
/// A label that appears in more than one tissue piece is marked ineligible (its
/// `prior_crosses_pieces` is set); the caller must have asked the scan for
/// `need_prior_cells`. `unassigned_molecules` is the scan's count of rows with
/// no assigned prior label.
ChunkPriorInput collect_chunk_prior_cells(std::vector<ChunkComponentTable>& tables,
                                          std::int64_t unassigned_molecules);

// ============================================================================
// Chunk store
// ============================================================================

/// The header of one chunk file.
struct ChunkFileHeader {
    std::int32_t version = 1;
    std::int32_t record_bytes = 0;
    std::int32_t component = 0;
    std::int32_t chunk_id = 0;
    std::int32_t local_id = 0;
    std::int32_t flags = 0;  ///< ChunkStoreFlags
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int64_t n_input_rows = 0;
};

/// Bit flags shared by every file of a store.
enum ChunkStoreFlags : int {
    kChunkHasZ = 1 << 0,
    kChunkHasPrior = 1 << 1,
    kChunkHasTranscriptId = 1 << 2,
    kChunkHasConfidence = 1 << 3,
    kChunkHasCluster = 1 << 4,
    // 1 << 5 was the removed per-molecule nuclei probability column. The bit
    // stays reserved: no writer sets it and no reader tests it, so the stored
    // record layout of an older store (which kept the column as the last
    // field) still parses and the store format needs no version bump.
};

/// One chunk as the store records it (the plan plus the measured rows).
struct ChunkStoreChunk {
    int id = 0;
    int component = 0;
    int local_id = 0;
    std::int64_t core_rows = 0;
    std::int64_t halo_rows = 0;
    std::int64_t predicted_peak_bytes = 0;
    std::int64_t scratch_bytes = 0;
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;
};

/// One component of the store and its whole-piece gene table.
struct ChunkStoreComponent {
    int id = 0;
    std::int64_t n_molecules = 0;  ///< all molecules of the component
    std::vector<std::string> gene_names;
    std::vector<std::int64_t> gene_counts;
    std::int64_t n_prior_labels = 0;
    double scale = -1;
    double scale_std = -1;
    bool has_prior = false;
    bool is_3d = false;
};

/// chunks.json of a store.
struct ChunkStoreMeta {
    std::int32_t format_version = 1;
    ChunkParams params;
    double halo_um = 0;
    int halo_bins = 0;
    int margin_bins = 0;
    std::int32_t flags = 0;
    bool has_z_column = false;  ///< the record layout has a z field
    bool is_3d = false;         ///< at least one component keeps z
    std::int32_t record_bytes = 0;
    std::int64_t n_molecules = 0;   ///< stored rows (core + halo)
    std::int64_t n_input_rows = 0;  ///< rows of the input table
    std::int64_t scratch_bytes = 0;
    /// The plan's prior-cell counts (empty/zero without a prior).
    ChunkPriorStats prior_stats;
    ChunkGrid grid;
    ChunkMap map;
    std::vector<ChunkStoreComponent> components;
    std::vector<ChunkStoreChunk> chunks;
    std::vector<std::string> notes;
};

/// Write the store of `plan` into `dir` (one `chunk-<id>.mol` per chunk plus a
/// `chunks.json`) in one streaming pass over `spec.input`, through bounded
/// per-chunk buffers. The free space is checked first. Existing files of a
/// previous store in `dir` are replaced. Returns the store metadata.
ChunkStoreMeta write_chunk_store(const ChunkPlan& plan, const ChunkScanSpec& spec,
                                 const std::vector<ChunkComponentTable>& tables,
                                 const ChunkTableResult& table_info, const std::string& dir,
                                 std::int64_t buffer_rows = 4096,
                                 std::int64_t max_buffered_rows = 1'000'000);

/// Read access to a written store.
class ChunkStore {
public:
    explicit ChunkStore(const std::string& dir);
    const ChunkStoreMeta& meta() const { return meta_; }
    const std::string& dir() const { return dir_; }
    /// The chunk's rows as a MoleculeData equal to the monolith loader's data
    /// restricted to them.
    MoleculeData load_chunk(int chunk_id) const;
    /// The rows of a chunk with their core/halo flags (true = core).
    void load_flags(int chunk_id, std::vector<std::uint8_t>* core) const;

private:
    std::string dir_;
    ChunkStoreMeta meta_;
};

/// One row of a `chunk-<id>.mol` file (the fields the stitching and the
/// finalisation read; unused columns are left at their defaults).
struct ChunkStoreRow {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    std::int32_t gene = 0;
    std::int32_t prior = 0;
    std::int64_t input_row = 0;
    bool core = false;
    std::uint64_t transcript_id = 0;
    double confidence = 0.0;
    std::int32_t cluster = 0;
};

/// A streaming reader of one `chunk-<id>.mol` file: the records are in the
/// store's row order (input row order within the piece), the memory is one
/// block of records (about 1 MiB).
class ChunkRowStream {
public:
    explicit ChunkRowStream(const std::string& path, std::int64_t block_records = 16384);
    bool next();                        ///< false after the last row
    const ChunkStoreRow& row() const { return row_; }
    std::int64_t rows() const { return rows_total_; }    ///< from the header
    std::int64_t core_rows() const { return core_total_; }
    int chunk_id() const { return chunk_id_; }
    int component() const { return component_; }
    int local_id() const { return local_id_; }
    bool has_z() const { return (flags_ & kChunkHasZ) != 0; }
    bool has_prior() const { return (flags_ & kChunkHasPrior) != 0; }
    bool has_transcript_id() const { return (flags_ & kChunkHasTranscriptId) != 0; }
    bool has_confidence() const { return (flags_ & kChunkHasConfidence) != 0; }
    bool has_cluster() const { return (flags_ & kChunkHasCluster) != 0; }

private:
    void fill();

    std::ifstream file_;
    std::string path_;
    std::int32_t record_bytes_ = 0;
    std::int32_t flags_ = 0;
    std::int64_t rows_total_ = 0;
    std::int64_t core_total_ = 0;
    int chunk_id_ = 0;
    int component_ = 0;
    int local_id_ = 0;
    std::int64_t block_records_ = 0;
    std::int64_t block_rows_ = 0;      ///< records in the block
    std::int64_t block_pos_ = 0;       ///< next record of the block
    std::int64_t loaded_ = 0;          ///< records read so far
    std::vector<char> block_;
    ChunkStoreRow row_;
};

/// Remove the store files of `dir` (the chunks.json marker and the
/// chunk-*.mol files) when it is a chunk store; leaves other files alone.
void remove_chunk_store(const std::string& dir);

/// `chunk-<id>.gene`: the store's gene column, one int32 per row in the same
/// order as the `.mol` records. The readers that need only the gene of every
/// row (the count-matrix rebuild) read this 4 B/row file instead of the whole
/// record.
std::string chunk_gene_path(const std::string& dir, int chunk_id);

/// The gene side file's fixed header: 12-byte magic, int32 version, int64
/// rows (the store's row count, which the readers validate).
extern const char kChunkGeneMagic[12];
constexpr std::int64_t kChunkGeneHeaderBytes = 24;
constexpr std::int32_t kChunkGeneVersion = 1;

/// Stop with a clear error when the scratch directory cannot hold
/// `need_bytes`. `available_override` (test-only) replaces the free space the
/// filesystem reports.
void ensure_scratch_space(const std::string& dir, std::int64_t need_bytes,
                          std::int64_t available_override = -1);

/// The estimated scratch bytes of a plan: the full component-wise estimate of
/// `chunk_scratch_bytes()` (the store, the phase-1 and fit files, the
/// segmentation and the finalisation streams) for every core and halo row of
/// the conservative grid halo. The free-space check before the store and the
/// dry run therefore quote the same number.
std::int64_t estimated_scratch_bytes(const ChunkPlan& plan, std::int64_t record_bytes,
                                     bool expected_counts);

/// Edges of the unfiltered graph per molecule for the scratch estimate: about
/// 3 for the measured whole-slide graphs (2-D Delaunay and the measured 3-D
/// Atera slide); a denser 3-D kNN graph can reach 6.
constexpr double kScratchEdgesPerRow = 3.1;

/// A readable one-line summary of the prior-cell counts of a plan, for the log,
/// the dry run and the report; empty when the plan has no prior-cell data.
std::string chunk_prior_cells_summary(const ChunkPlan& plan);

/// A readable table of the plan for the log and --dry-run: the chunks, their
/// predicted initial cells, the predicted peak and the stage that binds it.
std::vector<std::string> format_chunk_table(const ChunkPlan& plan);
/// The predicted peaks of the piece-wide output stages (the report and the
/// merges) for a piece of `core_molecules`, `cells` cells and a report sample
/// of `sample_rows` rows, with the binding one named.
std::string chunk_piece_wide_summary(std::int64_t core_molecules, std::int64_t cells,
                                     std::int64_t sample_rows, std::int64_t n_genes = 0);
/// The dry run's residency plan of one chunked piece: the same fill rule, with
/// the EM files' bytes per row from the model because the files do not exist
/// yet. `component` selects a tissue piece (0: every chunk of the plan).
/// `n_clusters` sizes the MRF probabilities. Empty when there is no limit.
struct ChunkEmResidencyPlan {
    std::int64_t largest_rows = 0;
    std::int64_t total_rows = 0;
    ChunkEmLoopResidency mrf;
    ChunkEmLoopResidency noise;
};
ChunkEmResidencyPlan chunk_em_residency_plan(const ChunkPlan& plan, int component,
                                             int n_clusters, std::int64_t memory_limit_bytes);

/// The dry run's lines for the plan's pieces: one line per EM loop and piece
/// (empty without a limit).
std::vector<std::string> format_chunk_em_residency(const ChunkPlan& plan, int n_clusters,
                                                   std::int64_t memory_limit_bytes);

/// A one-line summary ("78 chunks for 1.08e9 molecules, 8.0-16.0M per core...").
std::string chunk_summary(const ChunkPlan& plan);
/// The chunk block of components.json (empty when the plan has no chunks).
std::string chunks_json(const ChunkPlan& plan, const ChunkStoreMeta* store = nullptr);

/// The chunks block of run_info.json: the budget, the halo and, per piece, the
/// chunks (with the store's measured rows when `store` is given).
std::string chunks_run_info_json(const ChunkPlan& plan, const ChunkStoreMeta* store = nullptr);
/// components.png with the chunk borders and ids (the same image as
/// components_png without a plan).
std::vector<std::uint8_t> chunks_png(const ComponentDetection& det, const ChunkPlan& plan);

} // namespace baysor
