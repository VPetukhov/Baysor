#pragma once

// Finalising the stitched chunks of a tissue piece and writing the run's
// outputs (notes/limited-memory/design.md §3.6; C5b in impl-stitch.md).
//
// Every piece is finalised chunk by chunk (a piece of one chunk included):
//
// - the chunk loads its core and halo rows with the final labels of the stitch
//   (`chunk-<id>.fin`) and computes today's per-cell numbers for the cells it
//   keeps (the kept versions that are its own cells): the cell stats, the QC
//   inputs, the gene counts, the expected-count rows of its versions and the
//   polygons;
// - the run's output files are then written directly from the chunks'
//   fragments, one set for every piece (cell ids of piece c offset by the
//   cells of pieces 1..c-1; the union gene list; a `component` column and
//   offsets for several pieces): the molecule table streams the chunks of
//   each piece in input row order, the cell stats are ordered by cell, the
//   count matrix rows are the chunks' rows and the expected rows are summed
//   over the versions of a cell, the polygons are merged. No per-piece copies
//   are written.
//
// The fragments live in `<store>/final/`: `final-<id>.cells`, the polygon
// fragments `final-<id>.polygons2d.json|parquet` and
// `final-<id>.polygons3d.json|parquet`, the report's outline sidecar
// `final-<id>.outline` and a `final-<id>.json` marker for --resume.

#include "baysor/processing/models/cell_stats.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/utils/options.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace baysor {

struct ChunkReportSummary;

struct ChunkFinalizeOptions {
    OutputStyle output_style = OutputStyle::Legacy;
    PolygonFormat polygon_format = PolygonFormat::FeatureCollection;
    std::string count_matrix_format;
    int max_z_slices = 10;
    PolygonStyle polygon_style = PolygonStyle::Compact;
    bool plot = false;
    /// `--plot` writes a report summary per chunk: every this-many-th core row
    /// is kept in the report sample (1 for a one-chunk piece), plus every row
    /// whose input row is in `report_extra_rows` (sorted) -- the NCV manifold's
    /// UMAP sample molecules, which the report's manifold panel needs whether
    /// or not the uniform stride picked them.
    std::int64_t report_sample_stride = 1;
    const std::vector<std::int64_t>* report_extra_rows = nullptr;
    /// `--plot`: filled while the chunk's rows are finalised (the report sample
    /// and the distances of the noise chart), then written by the finalisation.
    ChunkReportSummary* report_summary = nullptr;
    /// `--resume`: keep the fragments and the stitch of an earlier run whose
    /// fingerprint matches.
    bool resume = false;
    /// The run has several tissue pieces even if only one of them is written
    /// (the others failed a dataset-level check): write the `component` column
    /// and the union gene list of a multi-piece run.
    bool multi_section = false;
    bool log = true;
    /// Where the run's output files go (the top-level files; the same paths
    /// are fed with every piece of a multi-piece run).
    OutputPaths paths;
};

struct ChunkFinalizeChunk {
    int chunk_id = 0;
    int n_kept = 0;
    /// The first final cell this chunk keeps; its cells are `n_kept`
    /// consecutive ids from here.
    std::int32_t first_cell = 0;
    /// The non-zeros of its cell-stats rows in the count matrix and in the
    /// expected layer (the piece's totals must be known before the first row
    /// of either matrix is written).
    std::int64_t counts = 0;
    std::int64_t expected = 0;
    bool skipped = false;      ///< its fragments were kept (--resume)
    bool polygons_failed = false;  ///< its polygon stage failed (logged; the run ends with exit code 3)
    std::int64_t report_sample_stride = 0;  ///< stride of the kept chunk's summary (0 = none)
};

struct ChunkFinalizeResult {
    int section = 0;
    int n_cells = 0;
    std::int64_t molecules = 0;        ///< core molecules of the piece
    std::int64_t noise_molecules = 0;
    std::int64_t far_molecules = 0;    ///< final cell not among the chunks that hold the molecule
    std::vector<ChunkFinalizeChunk> chunks;
    int n_optional_failures = 0;
    QcFlagSummary qc_summary;
};

/// The finalisation of every piece of a run: the pieces' results and the
/// run's optional-stage failures (a chunk's polygons, the polygon merge).
struct ChunkFinalizeRunResult {
    std::vector<ChunkFinalizeResult> sections;
    int n_optional_failures = 0;
};

/// Finalise the stitched pieces `components` of the store in `dir` and write
/// the run's output files once, piece after piece, into `options.paths`. The
/// pieces must have been stitched (`chunk_stitch.h`). Several pieces get the
/// `component` column in the tables, the union gene list in the count
/// matrices and the pieces' cell ids offset in sequence. Throws
/// std::runtime_error on a missing stitch, a missing `.seg` or an inconsistent
/// fragment.
ChunkFinalizeRunResult finalize_chunk_run(const std::string& dir,
                                          const std::vector<int>& sections,
                                          const ChunkFinalizeOptions& options);

/// Finalise one stitched piece `component`: a single-piece run (the same
/// writer as `finalize_chunk_run` with one piece).
ChunkFinalizeResult finalize_chunks(const std::string& dir, int section,
                                    const ChunkFinalizeOptions& options);

/// One kept cell of a piece, as the finalisation wrote it (`final-<id>.cells`):
/// the piece's 1-based cell id and the exact cell-stats row.
struct ChunkFinalCell {
    std::int32_t id = 0;
    CellStatsRow row;
};

/// The cell-stats columns of a piece (the run's column rules, from the piece's
/// flags): the report writes the cells' values in this order.
CellStatsColumns chunk_cell_stats_columns(const std::string& dir, int section);

/// Stream the kept cells of a piece in cell order from its `.cells` fragments.
/// The exact doubles, as the finalisation computed them.
void for_each_final_cell(const std::string& dir, int section,
                         const std::function<void(const ChunkFinalCell&)>& fn);

/// Where the fragments of a chunk live.
std::string chunk_final_dir(const std::string& dir);
std::string chunk_final_cells_path(const std::string& dir, int chunk_id);
std::string chunk_final_marker_path(const std::string& dir, int chunk_id);


}  // namespace baysor
