#pragma once

// Finalising the stitched chunks of a tissue piece and writing its outputs
// (notes/limited-memory/design.md §3.6; C5b in impl-stitch.md).
//
// Every piece is finalised chunk by chunk (a piece of one chunk included):
//
// - the chunk loads its core and halo rows with the final labels of the stitch
//   (`chunk-<id>.fin`) and computes today's per-cell numbers for the cells it
//   keeps (the kept versions that are its own cells): the cell stats, the QC
//   inputs, the gene counts, the expected-count rows of its versions and the
//   polygons;
// - the piece's files are then assembled from the chunks' fragments: the
//   molecule table streams the chunks in input row order, the cell stats are
//   ordered by cell, the count matrix rows are the chunks' rows and the
//   expected rows are summed over the versions of a cell, the polygons are
//   merged.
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

struct ChunkFinalizeOptions {
    OutputStyle output_style = OutputStyle::Legacy;
    std::string polygon_format = "FeatureCollection";
    std::string count_matrix_format;
    int max_z_slices = 10;
    PolygonStyle polygon_style = PolygonStyle::Smooth;
    bool plot = false;
    /// `--plot` writes a report summary per chunk: every this-many-th core row
    /// is kept in the report sample (1 for a one-chunk piece), plus every row
    /// whose input row is in `report_extra_rows` (sorted) -- the NCV manifold's
    /// UMAP sample molecules, which the report's manifold panel needs whether
    /// or not the uniform stride picked them.
    std::int64_t report_sample_stride = 1;
    const std::vector<std::int64_t>* report_extra_rows = nullptr;
    /// `--resume`: keep the fragments and the stitch of an earlier run whose
    /// fingerprint matches.
    bool resume = false;
    bool verbose = true;
    bool log = true;
    /// Where the piece's output files go (the top-level files for a run of one
    /// piece, `components/<id>/` for a split run).
    OutputPaths paths;
};

struct ChunkFinalizeChunk {
    int chunk_id = 0;
    std::int64_t rows = 0;
    int local_cells = 0;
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
    double seconds = 0.0;
};

struct ChunkFinalizeResult {
    int component = 0;
    int n_chunks = 0;
    int n_cells = 0;
    std::int64_t molecules = 0;        ///< core molecules of the piece
    std::int64_t noise_molecules = 0;
    std::int64_t far_molecules = 0;    ///< final cell not among the chunks that hold the molecule
    bool direct = false;               ///< one chunk: written through the run's output stage
    double seconds = 0.0;
    std::vector<ChunkFinalizeChunk> chunks;
    int n_optional_failures = 0;
    QcFlagSummary qc_summary;
};

/// Finalise and write the outputs of the stitched piece `component` of the
/// store in `dir`. The piece must have been stitched (`chunk_stitch.h`).
/// Throws std::runtime_error on a missing stitch, a missing `.seg` or an
/// inconsistent fragment.
ChunkFinalizeResult finalize_chunks(const std::string& dir, int component,
                                    const ChunkFinalizeOptions& options);

/// One kept cell of a piece, as the finalisation wrote it (`final-<id>.cells`):
/// the piece's 1-based cell id and the exact cell-stats row.
struct ChunkFinalCell {
    std::int32_t id = 0;
    CellStatsRow row;
};

/// The cell-stats columns of a piece (the run's column rules, from the piece's
/// flags): the report writes the cells' values in this order.
CellStatsColumns chunk_cell_stats_columns(const std::string& dir, int component);

/// Stream the kept cells of a piece in cell order from its `.cells` fragments.
/// The exact doubles, as the finalisation computed them.
void for_each_final_cell(const std::string& dir, int component,
                         const std::function<void(const ChunkFinalCell&)>& fn);

/// Where the fragments of a chunk live.
std::string chunk_final_dir(const std::string& dir);
std::string chunk_final_cells_path(const std::string& dir, int chunk_id);
std::string chunk_final_marker_path(const std::string& dir, int chunk_id);

/// Remove the finalisation fragments and their markers.
void remove_chunk_final(const std::string& dir);

}  // namespace baysor
