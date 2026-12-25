#pragma once

// Chunks of a tissue section ("section") that is larger than a molecule budget.
//
// The plan is a pure function of two grids of 16-unit bins of the section -- the
// counts of all kept molecules (the mass the budget counts) and the counts of
// the ambient-RNA mask (the signal of the cut weight) -- and of the budget. It
// does not depend on the input row order, the thread count or the machine.
//
// The cut: a region that needs k chunks is cut across its longer side into
// about sqrt(k x aspect) strips, each with its share of the k chunks, and every
// strip is cut again until a region is one chunk. A cut is a seam: the cheapest
// monotone staircase of bin edges through the least connected tissue (the edge
// weight is the smaller smoothed signal of its two bins), within a band around
// the cut's target quantile and with a balance penalty that pulls it towards
// the target. A seam is admissible only when the chunks on both sides stay
// within the cap and above 0.4 of their target; otherwise, and when the seam
// would block the next cut or leave a leaf-sized side elongated, the cut is the
// straight line at the target quantile, refined by one jog of a run of rows.
//
// Ownership is by 16-unit bin of the chunk label grid (`chunk_of`), like
// `SectionMap::section_of`. Bins of a section without molecules get the
// label of the nearest occupied bin of the same section (the chunk
// "territory"), so every molecule of the section belongs to exactly one
// chunk. A molecule is in the halo of another chunk only when its Euclidean
// distance to that chunk's territory (a union of bin rectangles) is at most h;
// the candidate bins are found with the exact rectangle distance, so a molecule
// within h is never missed and whole bins beyond h are not included.
//
// With a column, image or boundary prior segmentation every eligible prior cell
// is snapped whole into one chunk: all of its stored
// molecules are core in the chunk of the cell centroid's bin (or, when that bin
// has no chunk, the chunk holding most of the cell's molecules), and in no other
// chunk. The geometric seams still choose the bin labels; the cell-to-chunk map
// is what gives the guarantee when a 16-unit seam cannot pass between 10-unit
// cells. The halo of a chunk covers the union of its bins and the bins of the
// cells snapped into it, so a core molecule of a snapped cell never loses a
// neighbour.
//
// With a soft target at or below T the section is cut into ceil(mass / target)
// chunks and the seams may move mass between them as long as every core stays
// within T; after the exact halo a chunk whose core + halo exceeds the memory
// limit's row cap is split again.
//
// The store writes, in one streaming pass over the input, one columnar row per
// core and per halo molecule of every chunk: coordinates, the global gene id of
// the section, the prior label, the input row number, the core/halo flag and the
// columns the outputs keep (transcript id, confidence, ...). Loading a chunk
// gives a MoleculeData equal to the one-chunk section's data restricted to its
// rows: the same gene ids (the whole section's gene list), prior labels, row
// filters and coordinates.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "baysor/data_loading/sections.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/dataset_checks.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/utils/options.h"
#include "baysor/utils/scratch_file.h"
#include "baysor/utils/bbox.h"

#include <nlohmann/json_fwd.hpp>

namespace baysor {

/// Which option enables a stage of the memory model.
enum class ChunkStageGate : std::uint8_t {
    Always = 0,
    NcvAny,        ///< any NCV colours (fast or full)
    NcvFast,       ///< --ncv-method fast
    NcvFull,       ///< --ncv-method full
    Plot,          ///< -p / --plot (the HTML report)
    GraphClustering,  ///< --cluster-method louvain or leiden
    MrfClustering,    ///< --cluster-method mrf with clusters
    MultiChunk,       ///< a section cut into more than one chunk
    MultiSection,       ///< a run with more than one tissue section
};

/// The peak of one stage of the one memory model:
///
///     floor_bytes + prior + gene_squared x (capped genes)^2
///         + bytes_per_row x rows + bytes_per_cell x cells
///         + bytes_per_chunk_row x largest chunk rows
///         + bytes_per_halo_row x halo rows
///
/// The terms are non-negative and fitted to the stage peaks
/// traced with `BAYSOR_CHUNK_MEM_TRACE` on the current code's ladder; the
/// constants live in the two tables below and are documented on the Resources
/// page. `floor_bytes` is what the process still holds when the stage starts.
///
/// - kChunkStageModels: the per-chunk stages. `rows` are a chunk's core + halo
///   rows and `cells` its predicted initial cells. These set the row cap and
///   the smallest workable limit.
/// - kSectionWideStageModels: the once-per-section stages, the fits' stages and
///   the output stages. `rows` are the section's rows (for the report, its
///   sample rows) and `cells` the section's initial cells; the store's `cells`
///   are the plan's prior labels (the prior-label table rule); `chunk_rows` are the section's
///   largest chunk rows and `halo_rows` its total halo rows (the streamed fits
///   charge them). The global output stages (store, report, cell statistics,
///   count matrices, molecule table, polygons and merge) are evaluated over
///   the whole run's rows and cells in a multi-section run.
///
/// The role of a stage in the memory model.
enum class ChunkStageRole : std::uint8_t {
    PerChunk,      ///< a chunk's own stage (sets the row cap)
    SectionFit,    ///< a once-per-section fit stage
    EmFit,         ///< an EM fit stage (noise or MRF)
    GlobalOutput,  ///< a run-wide output stage (evaluated at the run's totals)
};

/// `dims` selects a stage that has a different model in 2D and 3D (the phase-1
/// graph); 0 means the row applies to both. `gate` says which option enables
/// the stage; a disabled stage is not part of a prediction or a row cap.
/// `gene_squared_max` caps the panel term (min(genes, cap)^2), and
/// `gene_squared_dense_only` applies it only while genes <= cap (the dense
/// gene-pair matrices); `bytes_with_prior` is charged when the run has a prior.
struct ChunkStageModel {
    const char* stage;
    double floor_bytes;
    double bytes_per_row;
    double bytes_per_cell = 0.0;
    double bytes_per_gene_squared = 0.0;
    int dims = 0;  ///< 0: any, 2 or 3: the stage exists only in that dimension
    ChunkStageGate gate = ChunkStageGate::Always;
    int gene_squared_max = 0;  ///< 0: no cap; else the gene panel's square is capped
    bool gene_squared_dense_only = false;  ///< the square applies only at <= the cap
    /// The section-wide stage's cost of one largest-chunk row (the streamed
    /// section-wide fits): the peak is charged on the section's rows (rows) and
    /// on its largest chunk's rows (chunk_rows).
    double bytes_per_chunk_row = 0.0;
    /// Fixed resident cost when the run has a prior (column, image or table).
    double bytes_with_prior = 0.0;
    /// The section-wide stage's cost of one halo row the store writes (the
    /// tracked fits walk the core and halo rows of every chunk).
    double bytes_per_halo_row = 0.0;
    /// A section-wide stage's fixed cost per chunk of the section (the molecule
    /// table opens every chunk's row, seg and fin streams at once; the NCV fit
    /// of a cut section holds about 1-2 MiB more per chunk than one chunk).
    double bytes_per_chunk = 0.0;
    /// A bounded sample held for the whole section: `bounded_row_bytes` per
    /// row of at most `bounded_rows` rows (0: no bounded term). The NCV colour
    /// stage fits its Lab map on at most 2 M sample rows (kFastNcvLabSample);
    /// the sample is not per-row of a larger section.
    double bounded_row_bytes = 0.0;
    std::int64_t bounded_rows = 0;
    /// Caps on the section-wide terms: 0 means uncapped. The NCV fit's bounded
    /// anchor block and streamed chunk work saturate there (measured on the
    /// whole-slide traces), so a section far larger than the measured ladder
    /// is not charged for rows, cells, halo rows or chunk rows it cannot hold
    /// at once.
    std::int64_t cap_section_rows = 0;
    std::int64_t cap_cells = 0;
    std::int64_t cap_chunk_rows = 0;
    std::int64_t cap_halo_rows = 0;
    /// A run-wide resident term per prior label (the retained prior tables of
    /// a column or image prior; charged when the run has a prior).
    double bytes_per_prior_label = 0.0;
    /// The EM fit residency model (multi-chunk sections): the bytes one row of
    /// a chunk's cache/graph takes when resident (`em_resident_bytes` plus
    /// `em_resident_prior_extra` with a prior), the streamed working set per
    /// largest-chunk row while any chunk is streamed, and what the fit holds
    /// per largest-chunk row when every probability and chunk is resident.
    double em_resident_bytes = 0.0;
    double em_resident_prior_extra = 0.0;
    double em_working_bytes = 0.0;
    double em_all_resident_working = 0.0;
    /// A per-largest-chunk-row part of the EM fit's floor (the retained heap
    /// of the phase-1 chunk arrays).
    double em_floor_bytes_per_chunk_row = 0.0;
    ChunkStageRole role = ChunkStageRole::PerChunk;
    /// True when the stage's `cells` are the plan's prior labels (the store).
    bool cells_are_prior_labels = false;
    /// True when the stage's `rows` are the report's sample rows.
    bool rows_are_report_sample = false;
    /// The most cells per row the per-cell term charges (0: no cap). The
    /// finalisation's polygons grow with the cells a chunk ends with, and a
    /// small --min-molecules-per-cell plans more initial cells than that.
    double cap_cells_per_row = 0.0;
    /// The cells per row the per-cell term charges.
    constexpr double charged_cells_per_row(double cells_per_row) const {
        return cap_cells_per_row > 0.0 && cells_per_row > cap_cells_per_row ? cap_cells_per_row
                                                                            : cells_per_row;
    }
    /// The molecule-ID width of a chunk (OD-1, molecule_index.h): what one row
    /// of a chunk above 2^31 - 1 rows costs on top of `bytes_per_row` (its
    /// molecule-ID arrays at 8 B instead of 4), and what one row of a chunk
    /// above kMaxNarrowPartitionMolecules rows costs on top in the polygon
    /// partition (its id arrays at 8 B). Charged on all the chunk's rows (a
    /// per-chunk stage's `rows`, a section-wide stage's largest chunk) when
    /// they are over the limit, by the size rule alone: forcing the width with
    /// BAYSOR_FORCE_WIDE_INDICES changes no prediction. Measured as the stage
    /// peaks of a forced-wide run minus the narrow run's, per row.
    double wide_id_bytes_per_row = 0.0;
    double wide_partition_bytes_per_row = 0.0;
    /// The graph-clustering stage's anchors: at most --cluster-basis-sample-size
    /// (min(section rows, basis_sample_size)). Its two sequential phases hold
    /// either the anchor graph and partition attempts (`bytes_per_anchor` per
    /// anchor) or the sparse anchor neighbourhood count matrix
    /// (`bytes_per_anchor_neighbour` per anchor and per min(spatial_k, genes)
    /// slot); the row charges the larger of the two.
    double bytes_per_anchor = 0.0;
    double bytes_per_anchor_neighbour = 0.0;
};
inline constexpr double kChunkModelMiB = 1024.0 * 1024.0;
inline constexpr double kChunkModelGiB = 1024.0 * kChunkModelMiB;
/// The fits' floor per largest-chunk row (the retained heap of the phase-1
/// chunk arrays; the EM rows' `em_floor_bytes_per_chunk_row`). The fill rule
/// keeps it free too: the predicted peak of a fit whose caches fill the budget
/// is then at most the limit (a 68 M-row chunk holds 1.4 GB of it, more than
/// the reserve).
inline constexpr double kChunkEmFloorBytesPerRow = 20.0;
/// The options that decide which stages of the model run.
struct ChunkModelInputs {
    int n_genes = 0;
    int dims = 2;
    bool ncv_colors = true;   ///< --ncv-method fast or full
    bool ncv_full = false;    ///< --ncv-method full
    bool plot = false;        ///< -p / --plot (the HTML report)
    bool expected_counts = true;
    bool graph_clustering = false;  ///< louvain or leiden
    bool mrf_clustering = true;     ///< mrf with clusters
    bool prior = false;             ///< a column, image or boundary prior
    /// The plan's prior labels across the run (charged by the prior-table
    /// rows) and the cluster count of the MRF fit.
    std::int64_t prior_labels = 0;
    int n_clusters = 0;
    /// The resolved NCV/clustering neighbourhood (`composition_neighborhood`,
    /// automatic default included) and --cluster-basis-sample-size.
    int spatial_k = 0;
    int basis_sample_size = 0;
};
inline constexpr std::array<ChunkStageModel, 8> kChunkStageModels = {{
    // stage, floor, row, cell, gene^2, dims, gate, gene2_cap, gene2_dense,
    // chunk_row, with_prior, halo_row, per_chunk, bounded_row, bounded_rows,
    // caps(4), prior_label, em_resident,
    // em_resident_prior, em_working, em_all, em_floor, role, prior_cells,
    // report_rows, cap_cells_per_row, wide_id_row, wide_partition_row
    {"phase 1 (3D)", 104.6620 * kChunkModelMiB, 199.288, 0.0000, 0.0000, 3, ChunkStageGate::Always, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::PerChunk, false, false, 0.0, 95.0, 0.0},
    {"phase 1 (2D)", 91.3150 * kChunkModelMiB, 276.971, 0.0000, 0.0000, 2, ChunkStageGate::Always, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::PerChunk, false, false, 0.0, 46.0, 0.0},
    {"segmentation", 102.1478 * kChunkModelMiB, 169.228, 0.0000, 0.0000, 0, ChunkStageGate::Always, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::PerChunk, false, false, 0.0, 67.0, 0.0},
    {"ncv average", 102.1594 * kChunkModelMiB, 174.279, 785.3381, 0.0000, 0, ChunkStageGate::NcvFast, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::PerChunk, false, false, 0.0, 38.0, 0.0},
    {"NCV projection", 157.3256 * kChunkModelMiB, 166.277, 0.0000, 0.0000, 0, ChunkStageGate::NcvFull, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::PerChunk, false, false, 0.0, 8.0, 0.0},
    {"seg write", 113.5647 * kChunkModelMiB, 138.720, 66.2960, 0.0000, 0, ChunkStageGate::Always, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::PerChunk, false, false, 0.0, 64.0, 0.0},
    {"finalisation (2D)", 120.0000 * kChunkModelMiB, 320.000, 1600.0000, 0.0000, 2, ChunkStageGate::Always, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::PerChunk, false, false, 0.1, 0.0, 198.0},
    {"finalisation (3D)", 120.0000 * kChunkModelMiB, 375.000, 8000.0000, 0.0000, 3, ChunkStageGate::Always, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::PerChunk, false, false, 0.075, 0.0, 205.0},
}};
inline constexpr std::array<ChunkStageModel, 18> kSectionWideStageModels = {{
    {"store", 0.0971 * kChunkModelGiB, 2.420, 2242.0000, 0.0000, 0, ChunkStageGate::Always, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::GlobalOutput, true, false},
    {"report", 153.3056 * kChunkModelMiB, 237.592, 101.0000, 0.0000, 0, ChunkStageGate::Plot, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::GlobalOutput, false, true},
    {"stitch", 91.0481 * kChunkModelMiB, 0.000, 337.0000, 0.0000, 0, ChunkStageGate::Always, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::GlobalOutput, false, false},
    {"cell stats", 114.2300 * kChunkModelMiB, 0.000, 127.5500, 0.0000, 0, ChunkStageGate::Always, 0, false, 15.690, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::GlobalOutput, false, false},
    {"count matrices", 120.5855 * kChunkModelMiB, 0.000, 80.0000, 0.0000, 0, ChunkStageGate::Always, 0, false, 34.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::GlobalOutput, false, false},
    {"molecule table", 101.5700 * kChunkModelMiB, 0.000, 0.0000, 0.0000, 0, ChunkStageGate::Always, 0, false, 21.730, 0.0 * kChunkModelMiB, 0.000, 3.4000 * kChunkModelMiB, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::GlobalOutput, false, false},
    {"polygons", 114.2400 * kChunkModelMiB, 0.000, 127.5800, 0.0000, 0, ChunkStageGate::Always, 0, false, 15.690, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::GlobalOutput, false, false},
    {"merge: sections", 120.0000 * kChunkModelMiB, 0.000, 390.0000, 0.0000, 0, ChunkStageGate::MultiSection, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::GlobalOutput, false, false},
    {"far distances", 107.1700 * kChunkModelMiB, 0.000, 0.0000, 0.0000, 0, ChunkStageGate::MultiChunk, 0, false, 26.530, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::SectionFit, false, false, 0.0, 8.0, 0.0},
    {"quantiles", 130.0419 * kChunkModelMiB, 0.000, 0.0000, 0.0000, 0, ChunkStageGate::Always, 0, false, 80.842, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::SectionFit, false, false, 0.0, 42.0, 0.0},
    {"noise fit", 96.2518 * kChunkModelMiB, 2.000, 0.0000, 0.0000, 0, ChunkStageGate::Always, 0, false, 173.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 48.0, 8.0, 80.0, 17.5, kChunkEmFloorBytesPerRow, ChunkStageRole::EmFit, false, false, 0.0, 42.0, 0.0},
    {"confidence", 95.8800 * kChunkModelMiB, 0.000, 0.0000, 0.0000, 0, ChunkStageGate::Always, 0, false, 88.820, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::SectionFit, false, false, 0.0, 44.0, 0.0},
    {"initial cells", 108.0300 * kChunkModelMiB, 0.000, 0.0000, 0.0000, 0, ChunkStageGate::MultiChunk, 0, false, 46.270, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::SectionFit, false, false},
    {"MRF fit", 98.3300 * kChunkModelMiB, 0.000, 0.0000, 18.4400, 0, ChunkStageGate::MrfClustering, 3000, true, 202.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 50.0, 0.0, 88.0, 44.0, kChunkEmFloorBytesPerRow, ChunkStageRole::EmFit, false, false, 0.0, 52.0, 0.0},
    {"NCV fit", 140.0230 * kChunkModelMiB, 2.952, 292.5527, 20.3665, 0, ChunkStageGate::NcvAny, 2500, false, 183.990, 34.0210 * kChunkModelMiB, 72.594, 1.2500 * kChunkModelMiB, 0.0000 * kChunkModelMiB, 0, 4406076, 197742, 10087419, 668445, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::SectionFit, false, false, 0.0, 58.0, 0.0},
    {"NCV calibration", 110.1490 * kChunkModelMiB, 0.000, 0.0000, 0.0000, 0, ChunkStageGate::NcvFast, 0, false, 10.363, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::SectionFit, false, false, 0.0, 24.0, 0.0},
    {"NCV colours", 97.1900 * kChunkModelMiB, 0.000, 0.0000, 0.0000, 0, ChunkStageGate::NcvFast, 0, false, 32.680, 0.0 * kChunkModelMiB, 0.000, 0.000, 90.840, 2000000, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::SectionFit, false, false, 0.0, 26.0, 0.0},
    {"graph clustering", 114.0000 * kChunkModelMiB, 151.000, 0.0000, 0.0000, 0, ChunkStageGate::GraphClustering, 0, false, 0.000, 0.0 * kChunkModelMiB, 0.000, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ChunkStageRole::SectionFit, false, false, 0.0, 16.0, 0.0, 4700.0, 7.80},
}};

/// The prediction of one chunk, section or the whole plan: its peak and the
/// stage that binds it.
struct ChunkPeakInfo {
    std::int64_t bytes = 0;
    std::string stage;
};
/// The chunk plan's predicted peaks: every chunk's own per-chunk stages
/// (`predict_chunk_peaks` fills each ChunkInfo's fields), every section alone and
/// the whole run (the largest chunk or a section-wide stage).
struct ChunkPlanPrediction {
    ChunkPeakInfo whole;
    ChunkPeakInfo largest_chunk;
    std::vector<std::pair<int, ChunkPeakInfo>> sections;  ///< by section id
    /// The whole-run evaluation of every applicable section-wide stage (its
    /// peak in bytes and its name), in the model table's order.
    std::vector<ChunkPeakInfo> stages;
    const ChunkPeakInfo* section(int section) const;
};

/// The predicted peak of one stage for `rows` rows and `cells` cells (see
/// ChunkStageModel). A stage that exists only in another dimension than `dims`
/// does not apply: -1, so that the caller can skip it.
std::int64_t chunk_stage_peak_bytes(const ChunkStageModel& stage, std::int64_t rows,
                                    std::int64_t cells = 0, int dims = 0,
                                    std::int64_t n_genes = 0,
                                    std::int64_t chunk_rows = -1,
                                    bool has_prior = false,
                                    std::int64_t halo_rows = 0,
                                    std::int64_t chunks = 0,
                                    std::int64_t prior_labels = 0,
                                    int spatial_k = 0,
                                    int basis_sample_size = 0);
/// The bytes per row a stage charges on top of its narrow per-row terms for a
/// chunk of `chunk_rows` rows: `wide_id_bytes_per_row` above 2^31 - 1 rows and
/// `wide_partition_bytes_per_row` above kMaxNarrowPartitionMolecules rows.
double chunk_stage_wide_row_bytes(const ChunkStageModel& stage, std::int64_t chunk_rows);
/// The fixed part of one stage's peak: its floor, the gene panel block, its
/// base and its raster block (what it holds before the first row).
double chunk_stage_fixed_bytes(const ChunkStageModel& stage, std::int64_t n_genes = 0,
                               bool has_prior = false, std::int64_t prior_labels = 0);
/// The model of the named stage, per-chunk or section-wide
/// (std::invalid_argument for an unknown name).
const ChunkStageModel& chunk_stage_model(const std::string& stage);
/// True when the stage's option gate is open for these inputs and section shape.
bool chunk_stage_gate_open(const ChunkStageModel& stage, const ChunkModelInputs& inputs,
                           bool multi_chunk_section, bool multi_section);
/// Fill ChunkModelInputs from a run's options.
ChunkModelInputs chunk_model_inputs(const RunOptions& opts, int n_genes, int n_dims, bool plot);
/// The applicable per-chunk stage with the largest predicted peak for `inputs`.
const ChunkStageModel& chunk_peak_stage_for(std::int64_t rows, std::int64_t cells,
                                            const ChunkModelInputs& inputs,
                                            std::int64_t n_genes = 0);
/// The report's sample-row budget: how many sample rows the report stage can
/// hold within `memory_limit_bytes` next to `cells` cells, or -1 when the
/// limit cannot hold even one row.
std::int64_t report_sample_row_budget(double memory_limit_bytes, std::int64_t cells,
                                      std::int64_t n_genes = 0);

/// The report sample stride for a plan whose sections hold `cells` initial cells:
/// the report stage's model (its fixed block, its measured per-sample-row cost
/// and its per-cell cost) against the memory limit. The stride is the number of
/// rows one sample row stands for. Every plan, one chunk or many, one section or
/// many, follows the same rule: the report keeps every molecule unless the
/// report model's budget against the limit requires sampling, with a 500,000
/// sample-row floor.
std::int64_t report_sample_stride_for(double memory_limit, std::int64_t core_molecules,
                                      std::int64_t cells, std::int64_t n_genes = 0);
// ============================================================================
// The EM loops' residency: the fill rule
// ============================================================================
//
// The noise fit and the MRF profile fit re-read the same chunk files on every
// EM iteration. Instead of one all-or-nothing decision per data class (all of
// a class in memory or all of it in files), the loops keep as much resident as
// the memory limit allows and stream the rest:
//
//     budget = limit - kChunkEmResidencyReserve - retained(total rows)
//                   - (kChunkEmFloorBytesPerRow + W) x the largest chunk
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

/// The fixed part of the fits the fill rule keeps free on top of the streamed
/// chunk: the process's base state and the loop's own scratch (the same 0.5 GiB
/// the stage model's floors carry; measured 0.2-0.4 GiB during the iterations).
inline constexpr std::int64_t kChunkEmResidencyReserve = std::int64_t{512} << 20;

/// The retained heap a streamed multi-chunk EM fit starts from, beyond the
/// stage model's floor: phase 1's chunk records (the per-chunk prior counts
/// and the store tables/plan) and the allocator arenas the phase-1 chunks,
/// quantiles and cache writes leave mapped. Traced at 0.38-0.42 GiB on the
/// 120 M ovarian slide at the 55- and 67-chunk plans (2.9-3.1 B per planned
/// core+halo row); small sections (the E3 ladder) carry only a few MiB. The
/// budget keeps it free like the reserve, and a streamed fit's peak charges
/// it explicitly; a fully resident fit has no extra peak (its caches still
/// fit the reduced budget).
inline constexpr double kChunkEmRetainedBytesPerRow = 3.0;

/// The retained baseline of a multi-chunk EM fit over `total_rows` (core +
/// halo rows of the section's chunks).
inline std::int64_t chunk_em_retained_bytes(std::int64_t total_rows) {
    return total_rows > 0
        ? static_cast<std::int64_t>(std::llround(
              kChunkEmRetainedBytesPerRow * static_cast<double>(total_rows)))
        : 0;
}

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

/// The fill rule for one EM loop. `stream_bytes_per_row` is the loop's
/// streamed-chunk working set per row (the stage row's `em_working_bytes`),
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
    std::int64_t memory_limit_bytes, double stream_bytes_per_row,
    std::int64_t largest_rows, const std::vector<std::int64_t>& chunk_probability_bytes,
    const std::vector<std::int64_t>& chunk_resident_bytes,
    const std::vector<std::int64_t>& chunk_stream_bytes, int probabilities_mode = -1,
    int chunks_mode = -1);

/// The halo reserve of the core cap: the planner aims a chunk's core at
/// `row_cap / (1 + kChunkHaloReserve)`. 0.20 covers the largest bin-level halo
/// measured (28 %) at the default target 0.9 (0.9 x 1.28 = 1.15 < 1.20), so
/// the default plan does not rely on the post-halo split; a chunk whose actual
/// core + halo still exceeds the cap is split again after the plan
/// (plan_chunks).
inline constexpr double kChunkHaloReserve = 0.20;

/// The largest number of (core + halo) rows a chunk may hold within
/// `memory_limit_bytes` by every stage of the model above, when the section has
/// `cells_per_row` initial cells per core molecule. 0 when the limit does not
/// cover a stage's fixed part and one row: no chunk fits it.
std::int64_t chunk_row_cap(double memory_limit_bytes, double cells_per_row = 0.0,
                           int dims = 0, std::int64_t n_genes = 0,
                           const ChunkModelInputs* inputs = nullptr);
/// The core cap a plan starts from: `chunk_row_cap() / (1 + kChunkHaloReserve)`.
std::int64_t chunk_core_cap(double memory_limit_bytes, double cells_per_row = 0.0, int dims = 0,
                            std::int64_t n_genes = 0,
                            const ChunkModelInputs* inputs = nullptr);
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
    double row_bytes = 0.0;    ///< the binding stage's cost per row (incl. cells)
    const ChunkStageModel* stage = nullptr;
};
ChunkMinMemoryLimit chunk_min_memory_limit(std::int64_t min_rows = 1,
                                           double cells_per_row = 0.0, int dims = 0,
                                           std::int64_t n_genes = 0,
                                           const ChunkModelInputs* inputs = nullptr);
/// The smallest workable limit of one section of `rows` molecules: the larger of
/// the per-chunk minimum for a one-row chunk and the section-wide stages' peaks
/// for the section (the same numbers `predict_chunk_peaks` predicts; a cut
/// section charges the streamed terms on its smallest one-row chunk, a
/// one-chunk section on its rows). `prior_labels` is the plan's active prior
/// label count.
ChunkMinMemoryLimit chunk_min_memory_limit_for_section(
    std::int64_t rows, double cells_per_row, int dims, std::int64_t n_genes,
    std::int64_t prior_labels, const ChunkModelInputs& inputs);

/// The budgets and geometry of the chunk plan.
struct ChunkParams {
    /// Molecules in a chunk core (T): the hard cap of a chunk core. A
    /// section with more molecules is chunked; a section with at most T
    /// runs as today.
    std::int64_t molecule_budget = 16'000'000;
    /// The soft target size of a chunk core in molecules: the plan aims at
    /// `ceil(mass / target_molecules)` chunks and lets the seams move mass up
    /// to `molecule_budget` per chunk. The run sets it to
    /// kChunkSoftTarget x the core cap; 0 aims at the cap itself.
    std::int64_t target_molecules = 0;
    /// The memory limit's cap on a chunk's rows (core + halo): after the exact
    /// halo, a chunk whose core + halo exceeds it is split again. 0 disables
    /// the check.
    std::int64_t row_budget = 0;
    /// The halo h; < 0: kChunkHaloFactor x scale.
    double halo_um = -1.0;
    /// Plan every section of the section, whatever its mass: a section at or
    /// below the budget becomes one chunk. A run that chunked a dataset uses
    /// this so that its small sections are written by the same path.
    bool chunk_every_section = false;
    /// Sections kept as one chunk even when the soft target would ask for
    /// several: sections at or below the core cap and cut sections that run whole
    /// for graph clustering. Empty leaves every section to the budget.
    std::vector<int> single_chunk_sections;
};

/// The plan grid's bin in coordinate units and the halo per unit of scale
/// (h = kChunkHaloFactor x scale unless ChunkParams::halo_um is set).
inline constexpr double kChunkBinUm = 16.0;
inline constexpr double kChunkHaloFactor = 6.0;
/// The soft target of a chunk core as a fraction of the core cap: the plan
/// aims below the cap so the seams can move mass up to it.
inline constexpr double kChunkSoftTarget = 0.9;

/// The largest share of the chunk budget one prior cell may take to be snapped
/// whole: a cell above it could push a chunk over the cap by itself and is
/// reported as too many molecules.
inline constexpr double kChunkPriorCellMassFraction = 0.05;

/// 16-unit mass and signal grids and the section of every bin. Row-major, x
/// fastest; bin (i, j) is floor(x / bin_um) = origin_x + i.
struct ChunkGrid {
    double bin_um = 16.0;
    std::int64_t origin_x = 0;
    std::int64_t origin_y = 0;
    std::int64_t nx = 0;
    std::int64_t ny = 0;
    std::vector<std::int64_t> mass;       ///< all kept molecules per bin
    std::vector<std::int64_t> signal;     ///< masked molecules per bin
    std::vector<std::int32_t> section;  ///< section of the bin; 0 outside

    std::int64_t n_bins() const { return nx * ny; }
    std::int32_t section_at(std::int64_t i, std::int64_t j) const {
        return section[static_cast<std::size_t>(j * nx + i)];
    }
    std::int64_t index_of(double x, double y) const;
    /// The molecules of every section, indexed by section (0: outside).
    std::vector<std::int64_t> section_masses() const;
    /// The occupied bounding box of every section in grid bins, half-open
    /// (i1 <= i0 for a section without molecules), indexed by section.
    struct Box {
        std::int64_t i0, j0, i1, j1;
    };
    std::vector<Box> section_boxes() const;
};

/// One prior cell as the planner and the store see it: the exact rows of the
/// cell after the gene filters (`molecules`), its bounding box and centroid,
/// and the plan bins those rows occupy. The bins are a CSR into
/// `ChunkPriorInput::bins` / `bin_counts`.
struct ChunkPriorCell {
    int section = 0;
    int prior_index = 0;  ///< index into the section table's prior_names
    std::int64_t molecules = 0;  ///< stored rows of the cell (gene filters on)
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;  ///< coordinate units
    double cx = 0, cy = 0;                              ///< centroid
    bool crosses_sections = false;  ///< its label appears in two tissue sections
    bool bin_overflow = false;    ///< more than the inline bin list of the scan
    std::int64_t bin_begin = 0, bin_end = 0;

    double diagonal() const {
        const double dx = x_max - x_min;
        const double dy = y_max - y_min;
        return std::sqrt(dx * dx + dy * dy);
    }
};

/// The prior cells of the chunked sections, flattened.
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
    CrossingSections = 3,     ///< the label appears in more than one tissue section
    NoMolecules = 4,        ///< no stored molecule after the gene filters
    NoChunk = 5,            ///< no chunk holds the centroid or most of its bins
    NotEvaluated = 6,       ///< snapping is off
};

/// What the plan did with one prior cell.
struct ChunkPriorCellResult {
    int section = 0;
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
    std::int64_t left_crossing_sections = 0;
    std::int64_t left_no_molecules = 0;
    std::int64_t left_no_chunk = 0;
    /// Input rows with no assigned prior label (they keep the geometric rule).
    std::int64_t unassigned_molecules = 0;
};

/// One chunk of the plan.
struct ChunkInfo {
    int id = 0;            ///< global 1..n_chunks
    int section = 0;     ///< the tissue section
    int local_id = 0;      ///< 1..n_chunks_of_component (depth-first)
    /// Stored molecules of the core after snapping (the grid mass of the
    /// territory when no prior cell is snapped); core_bins is the geometric
    /// territory's bin count.
    std::int64_t core_molecules = 0;
    std::int64_t core_bins = 0;
    std::int64_t halo_molecules = 0;   ///< grid mass of the halo bins (upper bound)
    std::int64_t halo_bins = 0;
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;  ///< territory bbox, coordinate units
    std::int64_t predicted_peak_bytes = 0;  ///< filled by predict_chunk_peaks
    std::int64_t predicted_cells_init = 0;  ///< the chunk's share of the section's cells
    const char* predicted_binding_stage = nullptr;  ///< the stage of the peak
};

/// The chunk label grid: one label per 16-unit bin (0 outside the chunked
/// sections). Like SectionMap, a coordinate outside the grid maps to the
/// nearest edge bin.
class ChunkMap {
public:
    double base_bin = 16.0;
    std::int64_t origin_x = 0, origin_y = 0;
    std::int64_t nx = 0, ny = 0;
    int n_chunks = 0;
    std::vector<std::int32_t> labels;  ///< row-major, x fastest

    /// Chunk of a molecule at (x, y): 1..n_chunks, 0 when the map is empty.
    int chunk_of(double x, double y) const;
    std::string to_json() const;
    static ChunkMap from_json(const std::string& text);
    static ChunkMap from_json(const nlohmann::json& j);
    bool operator==(const ChunkMap& other) const;
};

/// The extent of one snapped prior cell in coordinate units: the bounding box
/// of its stored molecules. It is a halo source of the cell's chunk, so a
/// molecule within `halo_um` of any molecule of the cell is in the halo.
struct ChunkHaloBox {
    int chunk = 0;
    BBox box;
};

/// A chunk plan: the grids, the labels, the chunks and the bins whose molecules
/// can be in the halo of another chunk.
struct ChunkPlan {
    ChunkParams params;
    double halo_um = 0;
    int halo_bins = 0;    ///< candidate search radius, ceil(halo_um / bin_um) + 1
    int margin_bins = 0;  ///< ceil(4 * halo_um / bin_um)
    ChunkGrid grid;
    ChunkMap map;
    std::vector<ChunkInfo> chunks;
    /// Per grid bin: 1 when a molecule in it can be in the halo of a chunk
    /// other than its core chunk (another chunk's territory or snapped cell
    /// comes within `halo_um` of the bin's rectangle, or a cell snapped into
    /// another chunk overlaps it). The store runs the exact test
    /// (`ChunkHaloProbe::chunks_near`) only for the molecules of such bins.
    std::vector<std::uint8_t> near_other_chunk;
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
    /// The prior cells of the section and their snapped chunks (empty without a
    /// prior or with the snapping switched off).
    std::vector<ChunkPriorCellResult> prior_results;
    ChunkPriorStats prior_stats;

    std::int64_t chunked_molecules() const;          ///< the chunked sections
    std::int64_t largest_chunk_molecules() const;    ///< core + halo
    std::size_t n_chunks_of_section(int section) const;
};

/// Plan the chunks of every section that holds more than
/// `params.molecule_budget` molecules (every section with
/// `chunk_every_section`). `grid.section` must assign every bin to a
/// section (0 only outside the detection); the grid's bin is kChunkBinUm. The
/// halo needs a scale: pass `params.halo_um >= 0` or the resolved scale in
/// `scale`.
ChunkPlan plan_chunks(const ChunkGrid& grid, const ChunkParams& params, double scale,
                      const ChunkPriorInput* prior_cells = nullptr);

/// The exact halo test of the store: the chunks whose core sources -- the
/// occupied 16-unit bins of their territory in `plan.map` and the boxes of the
/// prior cells snapped into them -- are within `halo_um` of a point (a
/// bin-level candidate search over the `halo_bins` neighbourhood of the
/// point's bin, then the point's own distance to each source). The offset list
/// of the neighbourhood is computed once per plan.
class ChunkHaloProbe {
public:
    explicit ChunkHaloProbe(const ChunkPlan& plan);
    /// Every chunk with a source within `halo_um` of the point, without
    /// duplicates, nearest ring first; `out` is cleared.
    void chunks_near(double x, double y, std::vector<int>& out) const;

private:
    const ChunkPlan* plan_ = nullptr;
    /// (di, dj) of the bins that can hold a source within halo_um of a point of
    /// the centre bin, cheapest first.
    std::vector<std::array<int, 2>> offsets_;
    int radius_ = 0;
};

/// Fill `predicted_peak_bytes`, `predicted_cells_init` and
/// `predicted_binding_stage` of every chunk (its share of the section's initial
/// cells and its largest per-chunk stage), and return the predicted peaks of
/// every section and of the whole plan (the largest chunk or a section-wide stage
/// enabled by `inputs`). `memory_limit_bytes` sets the report sample for the
/// report stage.
ChunkPlanPrediction predict_chunk_peaks(ChunkPlan& plan, const ChunkModelInputs& inputs,
                                        double cells_per_row,
                                        std::int64_t memory_limit_bytes = 0);

/// Build the 16-unit plan grid from the detection: mass from the 16-unit density
/// grid of the same pass, signal from the detection's masked grid (computed
/// once by detect_components), section from the detection map.
ChunkGrid chunk_grid_from_detection(const DensityGrid& density16,
                                    const SectionDetection& detection);

// ============================================================================
// Section tables of a chunked run
// ============================================================================

/// The prior-table geometry the tables pass accumulates for the snapping: the
/// exact stored rows of every label (CSR into the plan grid), its box and
/// centroid. Empty when the scan did not ask for it.
struct ChunkPriorGeometry {
    std::vector<double> cx, cy;
    std::vector<double> x_min, x_max, y_min, y_max;
    std::vector<std::int64_t> molecules;
    std::vector<std::int64_t> bin_offsets;  ///< n + 1
    std::vector<std::int32_t> bins;         ///< plan grid bin indices
    std::vector<std::int32_t> bin_counts;
    std::vector<std::uint8_t> bin_overflow;
};

/// The gene and prior tables of one chunked section, exactly as a
/// one-chunk section would build them from the section's rows.
struct ChunkSectionTable {
    int section = 0;
    std::vector<std::string> gene_names;   ///< sorted; gene id = index + 1
    std::vector<std::int64_t> gene_counts;
    std::vector<std::string> prior_names;  ///< sorted labels seen by the loader
    /// Atera's packed cell ids, parallel to prior_names (empty for a column
    /// prior of a tabular input).
    std::vector<std::uint64_t> prior_keys;
    std::vector<std::int64_t> prior_counts;
    /// The label's number in every output, parallel to prior_names: the rank of
    /// a text label's name among the labels of all sections (1..N), the value of
    /// an image or boundary label.
    std::vector<int> prior_numbers;
    /// prior_numbers, 0 for a label below --min-molecules-per-segment.
    std::vector<int> prior_ids;
    /// Image and boundary priors keep the loader's own label values;
    /// `prior_values` is parallel to `prior_names` then.
    bool labels_are_values = false;
    std::vector<int> prior_values;
    /// The saved bounds of the section's stored molecules, for the store pass's
    /// label query of an image or boundary prior.
    PriorImageWindow image_window;
    PriorBounds prior_bounds;
    /// Parallel to prior_names when `prior_geometry` is set; empty otherwise.
    ChunkPriorGeometry prior_geometry;
    bool prior_geometry_set = false;
    /// Parallel to prior_names, filled by the run: 1 when the label appears in
    /// two or more tissue sections.
    std::vector<std::uint8_t> prior_crosses_sections;
    double scale = -1;
    double scale_std = -1;
    /// -m auto with the scale from the prior: the molecule cutoff of the
    /// segments the scale estimate read (kMinMoleculesScaleCutoff, or the largest
    /// cutoff that keeps kMinMoleculesScaleSegments segments); 0 otherwise.
    int scale_cutoff = 0;
    bool has_prior_column = false;
};

struct ChunkTableResult {
    std::vector<ChunkSectionTable> sections;
    bool input_has_z = false;
    bool input_has_transcript_id = false;
    bool input_has_confidence = false;
    bool input_has_cluster = false;
    std::int64_t n_rows = 0;  ///< data rows of the input
    /// Rows of the chunked sections with no assigned prior label (only counted
    /// when the scan asks for the prior-cell geometry).
    std::int64_t unassigned_prior_rows = 0;
    /// Passes over the input this scan needed: 1 when the first pass saw
    /// exactly the stored rows, 2 when --min-molecules-per-gene dropped rows
    /// (the kept-gene prior counts and the prior-cell geometry are then the
    /// stored rows' only).
    int passes = 0;
    /// An image prior is a multi-label mask (its loader logs the overlap of
    /// the molecules with the prior).
    bool image_multi_label = false;
    /// The prior segments with at least kMinMoleculesSegmentSize stored rows,
    /// every section: their molecules and second moment (the -m estimate,
    /// min_molecules.h). Filled when the scan reads the prior geometry or
    /// estimates the scale.
    std::vector<PriorSegmentMoments> segment_moments;
};

/// The options of a streaming pass over the input for the chunk tables/store.
struct ChunkScanSpec {
    std::string input;
    MoleculeInputOptions molecules;
    PriorInputOptions prior;
    SectionMap sections;
    int min_molecules_per_segment = 0;
    int min_molecules_per_cell = 3;
    /// Estimate the scale from the prior (column priors only): the radii of the
    /// segment centroids. When false, `table_scale` must be > 0 for the halo.
    bool estimate_scale_from_prior = false;
    double table_scale = -1;  ///< an explicit scale (not estimated)
    bool need_prior_counts = true;
    /// Accumulate the exact stored rows, boxes and bins of every prior cell
    /// (`ChunkSectionTable::prior_geometry`); needs `plan_grid`.
    bool need_prior_cells = false;
    /// The run writes the expected-count layer (the store's free-space check
    /// counts the `.seg` expected block).
    bool expected_counts = false;
    const ChunkGrid* plan_grid = nullptr;
    /// The run's `--memory-limit` (0: a 512 MiB default). Image prior label
    /// windows are batched into a quarter of it; the input is read once per
    /// batch.
    std::int64_t memory_limit_bytes = 0;
};

/// The gene tables of the chunked sections and, when needed, the prior
/// labels, counts, scale and prior-cell geometry, in streaming passes over the
/// input. A column prior takes one pass, plus a second when
/// `--min-molecules-per-gene` drops rows (the kept-gene prior counts and
/// geometry are then the stored rows'). A boundary prior is labelled and
/// counted in the first pass (rows of genes below the threshold are held until
/// the gene reaches it). An image prior takes the census/bounds pass and one
/// label pass per batch of section windows that fits the window budget
/// (`ChunkTableResult::passes`).
ChunkTableResult scan_chunk_tables(const ChunkScanSpec& spec);

/// Set `prior_ids` of every section from `prior_numbers` and `prior_counts`: a
/// label is a prior segment when it has at least `min_molecules_per_segment`
/// molecules. `-m auto` calls it again with the filter of the estimated -m.
void filter_prior_ids(ChunkTableResult& tables, int min_molecules_per_segment);

/// Flatten the prior geometry of the scanned tables into the planner's input.
/// A label that appears in more than one tissue section is marked ineligible (its
/// `prior_crosses_sections` is set); the caller must have asked the scan for
/// `need_prior_cells`. `unassigned_molecules` is the scan's count of rows with
/// no assigned prior label.
ChunkPriorInput collect_chunk_prior_cells(std::vector<ChunkSectionTable>& tables,
                                          std::int64_t unassigned_molecules);

// ============================================================================
// Chunk store
// ============================================================================

/// Bit flags shared by every file of a store.
enum ChunkStoreFlags : int {
    kChunkHasZ = 1 << 0,
    kChunkHasPrior = 1 << 1,
    kChunkHasTranscriptId = 1 << 2,
    kChunkHasConfidence = 1 << 3,
    kChunkHasCluster = 1 << 4,
    // 1 << 5 is unused.
};

/// One chunk as the store records it (the plan plus the measured rows).
struct ChunkStoreChunk {
    int id = 0;
    int section = 0;
    int local_id = 0;
    std::int64_t core_rows = 0;
    std::int64_t halo_rows = 0;
    std::int64_t scratch_bytes = 0;
    BBox box;
};

/// One section of the store and its whole-section gene table.
struct ChunkStoreSection {
    int id = 0;
    std::int64_t n_molecules = 0;  ///< all molecules of the section
    std::vector<std::string> gene_names;
    std::vector<std::int64_t> gene_counts;
    double scale = -1;
    double scale_std = -1;
    bool has_prior = false;
    bool is_3d = false;
};

/// chunks.json of a store: what the readers and the outputs need.
struct ChunkStoreMeta {
    std::int32_t format_version = 1;
    double halo_um = 0;
    std::int32_t flags = 0;
    bool is_3d = false;         ///< at least one section keeps z
    std::int32_t record_bytes = 0;
    std::int64_t n_molecules = 0;   ///< stored rows (core + halo)
    std::int64_t n_input_rows = 0;  ///< rows of the input table
    std::int64_t scratch_bytes = 0;
    ChunkMap map;
    std::vector<ChunkStoreSection> sections;
    std::vector<ChunkStoreChunk> chunks;
    /// The box of the stored core molecules (all sections and per section),
    /// written to chunks.json and read back with a reused store.
    MoleculeBox molecule_bounds;
    std::vector<MoleculeBox> section_bounds;
};

/// Write the store of `plan` into `dir` (one `chunk-<id>.mol` per chunk with
/// the records only, the fingerprint `chunks.fingerprint` and, last,
/// `chunks.json`) in one streaming pass over `spec.input`, through bounded
/// per-chunk buffers. The free space is checked first. Existing files of a
/// previous store in `dir` are replaced. Returns the store metadata.
ChunkStoreMeta write_chunk_store(const ChunkPlan& plan, const ChunkScanSpec& spec,
                                 const ChunkTableResult& tables, const std::string& dir,
                                 std::int64_t buffer_rows = 4096,
                                 std::int64_t max_buffered_rows = 1'000'000);

/// Fingerprint of the input files (the path, size and modification time of the
/// input, or of every regular file under it, and of an image or boundary prior
/// file): what a resumed run compares with the run that wrote the scratch.
std::string input_files_fingerprint(const std::string& input, const PriorInputOptions& prior);

/// The store of an earlier attempt in `dir` when it was written for the same
/// input, options, plan and tables (`chunks.fingerprint` matches) and every
/// chunk file has its full size; nothing otherwise. A resumed run reuses it
/// instead of writing the store again.
std::optional<ChunkStoreMeta> reuse_chunk_store(const ChunkPlan& plan, const ChunkScanSpec& spec,
                                                const ChunkTableResult& tables,
                                                const std::string& dir);

class ChunkRowStream;

/// Read access to a written store.
class ChunkStore {
public:
    explicit ChunkStore(const std::string& dir);
    const ChunkStoreMeta& meta() const { return meta_; }
    const std::string& dir() const { return dir_; }
    /// The chunk's rows as a MoleculeData equal to the one-chunk section's data
    /// restricted to them; with `core`, also every row's core flag (1 = core).
    MoleculeData load_chunk(int chunk_id, std::vector<std::uint8_t>* core = nullptr) const;
    /// A streaming reader of the chunk's stored rows (created by the store:
    /// the record layout and the row count come from chunks.json and the file
    /// holds the records only).
    ChunkRowStream rows(int chunk_id, std::int64_t block_records = 16384) const;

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

/// The layout of one `.mol` record of a store with `flags` (ChunkStoreFlags),
/// packed in this order: x, y, [z], gene (int32), [prior (int32)], input row
/// (int64), the halo flag (uint8, 0 = core), [transcript id (uint64)],
/// [confidence (double)], [cluster (int32)].
struct ChunkRecordLayout {
    int flags = 0;
    std::int64_t bytes = 0;

    static ChunkRecordLayout from_flags(int flags);
    void encode(const ChunkStoreRow& row, char* out) const;
    void decode(const char* in, ChunkStoreRow& row) const;
};

/// A streaming reader of one `chunk-<id>.mol` file: the records are in the
/// store's row order (input row order within the section), the memory is one
/// block of records (about 1 MiB). Created by the store (ChunkStore::rows):
/// the layout and the row count are chunks.json's, the file holds the records
/// only and its size is checked when the stream opens.
class ChunkRowStream {
public:
    ChunkRowStream(const ChunkStore& store, int chunk_id, std::int64_t block_records = 16384);
    bool next();                        ///< false after the last row
    const ChunkStoreRow& row() const { return row_; }
    std::int64_t rows() const { return rows_total_; }
    int chunk_id() const { return chunk_id_; }
    int flags() const { return layout_.flags; }

private:
    void fill();

    std::ifstream file_;
    std::string path_;
    ChunkRecordLayout layout_;
    std::int64_t rows_total_ = 0;
    int chunk_id_ = 0;
    std::int64_t block_records_ = 0;
    std::int64_t block_rows_ = 0;      ///< records in the block
    std::int64_t block_pos_ = 0;       ///< next record of the block
    std::int64_t loaded_ = 0;          ///< records read so far
    std::vector<char> block_;
    ChunkStoreRow row_;
};

/// Stop with a clear error when the scratch directory cannot hold
/// `need_bytes`. `available_override` (test-only) replaces the free space the
/// filesystem reports.
void ensure_scratch_space(const std::string& dir, std::int64_t need_bytes,
                          std::int64_t available_override = -1);

/// Bytes a chunked run writes under `--chunk-scratch`: the `.mol` store
/// (`rows` x `record_bytes`), the phase-1 `.nbr` files (17 B per row and per
/// edge; 4 B more per row and 8 B more per edge in a chunk above 2^31 - 1
/// rows, whose ids are 64-bit), the per-row intermediates of the fits and the segmentation
/// (confidence, MRF input, labels: 24 B per row; `.seg`: 32 B per row plus 13 B
/// when the expected counts are on) and the finalisation fragments
/// (`.fin`: 4 B per row). The rows are every core and halo row of the
/// plan's conservative grid halo, so the free-space check before the store,
/// the dry run and the chunk report quote the same number.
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
/// The dry run's residency plan of one chunked section: the same fill rule, with
/// the EM files' bytes per row from the model because the files do not exist
/// yet. `section` selects a tissue section (0: every chunk of the plan).
/// `n_clusters` sizes the MRF probabilities. Empty when there is no limit.
struct ChunkEmResidencyPlan {
    std::int64_t largest_rows = 0;
    std::int64_t total_rows = 0;
    ChunkEmLoopResidency mrf;
    ChunkEmLoopResidency noise;
};
ChunkEmResidencyPlan chunk_em_residency_plan(const ChunkPlan& plan, int section,
                                             int n_clusters, std::int64_t memory_limit_bytes,
                                             bool has_prior = false);

/// The dry run's lines for the plan's sections: one line per EM loop and section
/// (empty without a limit).
std::vector<std::string> format_chunk_em_residency(const ChunkPlan& plan, int n_clusters,
                                                   std::int64_t memory_limit_bytes,
                                                   bool has_prior = false);

/// A one-line summary ("78 chunks for 1.08e9 molecules, 8.0-16.0M per core...").
std::string chunk_summary(const ChunkPlan& plan);
/// The chunk block of sections.json (empty when the plan has no chunks).
std::string chunks_json(const ChunkPlan& plan);

/// The chunks block of run_info.json: the budget, the halo and, per section, the
/// chunks (with the store's measured rows when `store` is given).
std::string chunks_run_info_json(const ChunkPlan& plan, const ChunkStoreMeta* store = nullptr);
/// sections.png with the chunk borders and ids (the same image as
/// components_png without a plan).
std::vector<std::uint8_t> chunks_png(const SectionDetection& det, const ChunkPlan& plan);

} // namespace baysor
