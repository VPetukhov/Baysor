#pragma once

// Phase 2 of a chunked piece: today's segmentation of one chunk in memory, with
// the piece's fitted parameters (notes/limited-memory/design.md §3.4, §6 step 4;
// C5a in notes/limited-memory/chunks/impl-runner.md).
//
// A chunk run is the monolith's segmentation stage on the chunk's rows, with
// nothing estimated that the piece already fitted:
//
// - the molecules come from the store (`chunk-<id>.mol`) in the chunk's
//   processing (Morton) order, i.e. exactly the order phase 1 used;
// - the confidence is the stored posterior of the noise fit (`chunk-<id>.conf`);
//   there is no neighbour search and no EM;
// - the graph is the phase-1 unfiltered graph (`.mgraph` when the input has
//   duplicate coordinates, `.nbr` otherwise) filtered with the piece's
//   thresholds;
// - the molecule clusters are the final MRF labels of the piece's fit
//   (`chunk-<id>.labels`); there is no ICA and no MRF EM;
// - `n_cells_init` is the chunk's share of the piece's count (`fits.json`,
//   or the chunk's own file in the independent mode).
//
// Then today's segmentation and result stage run unchanged: initialize_bmm_data,
// bmm(), make_segmentation_result() and expected_count_matrix(), followed by
// the cell-stats arithmetic of the output stage. The result is written to
// `chunk-<id>.seg`; the stitching step (next) reads it and merges the outputs.
//
// ## `chunk-<id>.seg`, format version 2
//
// A 256-byte header, then the three sections described below, then a 40-byte
// trailer. All values are little-endian native (the store's convention for
// scratch). The molecule section is in the store's row order, the same order as
// `chunk-<id>.mol`.
//
// Header (offsets in bytes):
//   0   12  magic "BAYSORSEG\0\0\0"
//   12   4  version (int32) = 2
//   16   4  chunk id (int32)
//   20   4  component (int32)
//   24   4  local id of the chunk in its piece (int32)
//   28   4  flags (int32, ChunkSegFlags)
//   32   8  fingerprint (uint64) of the inputs, see chunk_seg_fingerprint()
//   40   8  number of molecule rows (int64)
//   48   8  number of core rows (int64)
//   56   4  number of local cells (int32)
//   60   4  number of genes of the piece (int32)
//   64   8  number of expected-count entries (int64)
//   72   8  molecule section offset (int64, 256)
//   80   8  cell section offset (int64)
//   88   8  expected-count section offset (int64)
//   96   8  end offset of the sections (int64; the trailer follows)
//  104   8  molecule record bytes (32)
//  112   8  cell fixed record bytes (defined below)
//  ...
//  248   8  reserved (0)
//
// Molecule record (32 bytes, in store row order): int32 local cell (1-based,
// 0 = noise), double assignment confidence, double confidence, int32 MRF
// cluster (0 when the piece has no molecule clustering), uint8 core flag
// (1 = the row is a core molecule of this chunk), char ncv_color[7] (the
// `#RRGGBB` colour of the piece's shared NCV model; `#808080` for a halo row
// and for a piece without a colour model). The confidence is the noise fit's
// posterior and the cluster the arg-max of the last MRF E-step, i.e. today's
// `confidence` column and the molecule clusters. `kSegHasNcv` says whether a
// model was applied; halo colours are informational only (the stitch keeps
// core molecules).
//
// Cell record (fixed part, then `n_prior` pairs of int32 label + int32 count):
//   double x, y, z (z = NaN in 2D; the cell's centroid, today's cell-stats x/y/z)
//   int64  n_transcripts (molecules assigned to the cell in this chunk's run)
//   int64  n_core (of them, the core molecules of this chunk)
//   double area, density, elongation, avg_confidence,
//          avg_assignment_confidence, max_cluster_frac, lifespan
//   int32  cluster (today's `cluster` column of the cell stats, 0 without
//          molecule clustering)
//   int32  second_cluster_count (the QC input; -1 without clustering)
//   int32  n_prior (pairs that follow)
// The values are exactly the statements of the cell-stats stage (see
// CellStatsRow), so a chunk's cell table is today's cell-stats row. The cell
// cluster of the cell-stats `cluster` column (present when the run has
// molecule clusters, from the MRF labels or an input cluster column) is the
// file's `kSegHasCellCluster`; the molecule records' clusters are the MRF
// labels only (`kSegHasCluster`).
//
// Expected-count entry (12 bytes, cell-major, genes ascending): int32 local
// cell (1-based), int32 gene (0-based in the piece's gene list), float weight.
// The matrix is today's expected_count_matrix() of the chunk's run.
//
// Trailer (40 bytes): magic "BAYSORSEGEND\0\0\0" (16), int32 version, uint64
// fingerprint (the header's value, so a truncated or foreign file is
// recognisable), uint64 byte size of the file.
//
// `n_cells` counts the local cells 1..n_cells of this chunk's run. A cell's
// local id is what the molecule records carry; the stitching step renumbers the
// kept cells into the merged output.

#include "baysor/reporting/ncv_fast.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

/// `chunk-<id>.seg` format version.
inline constexpr std::int32_t kChunkSegVersion = 2;

/// Bit flags of the `.seg` header.
enum ChunkSegFlags : std::int32_t {
    kSegHasZ = 1 << 0,
    kSegHasCluster = 1 << 1,                ///< MRF labels in the molecule records
    kSegHasExpectedCounts = 1 << 2,
    kSegHasLifespan = 1 << 3,
    kSegHasAssignmentConfidence = 1 << 4,
    kSegHasPriorCounts = 1 << 5,            ///< cells carry prior-count pairs
    kSegHasNcv = 1 << 6,                    ///< ncv_color is the shared model's
    kSegHasCellCluster = 1 << 7,            ///< per-cell cluster (cell stats' column)
};

/// Where `chunk-<id>.seg` lives.
std::string chunk_seg_path(const std::string& dir, int chunk_id);
/// The temporary name the writer renames from.
std::string chunk_seg_temp_path(const std::string& dir, int chunk_id);

/// One molecule row of the `.seg` file.
struct ChunkSegMolecule {
    std::int32_t local_cell = 0;
    double assignment_confidence = 0.0;
    double confidence = 0.0;
    std::int32_t cluster = 0;
    std::uint8_t core = 0;
    /// Seven bytes of `#RRGGBB` (no terminator); zero when no model ran.
    std::array<char, 7> ncv_color{};
};

/// One local cell of the `.seg` file (today's cell-stats row plus the chunk
/// membership and the QC inputs).
struct ChunkSegCell {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;  ///< NaN in 2D
    std::int64_t n_transcripts = 0;
    std::int64_t n_core = 0;
    double area = 0.0;
    double density = 0.0;
    double elongation = 0.0;
    double avg_confidence = 0.0;
    double avg_assignment_confidence = 0.0;
    double max_cluster_frac = 0.0;
    double lifespan = 0.0;
    std::int32_t cluster = 0;
    std::int32_t second_cluster_count = -1;
    /// Prior label -> molecules of the cell in this run (labels > 0).
    std::vector<std::pair<std::int32_t, std::int32_t>> prior_counts;
};

/// One expected-count entry: (local cell, gene, weight).
struct ChunkSegExpected {
    std::int32_t cell = 0;
    std::int32_t gene = 0;
    float weight = 0.0f;
};

/// A parsed `.seg` file.
struct ChunkSegFile {
    std::int32_t version = kChunkSegVersion;
    std::int32_t chunk_id = 0;
    std::int32_t component = 0;
    std::int32_t local_id = 0;
    std::int32_t flags = 0;
    std::uint64_t fingerprint = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int32_t n_cells = 0;
    std::int32_t n_genes = 0;
    std::vector<ChunkSegMolecule> molecules;
    std::vector<ChunkSegCell> cells;
    std::vector<ChunkSegExpected> expected;

    bool has_z() const { return (flags & kSegHasZ) != 0; }
    bool has_cluster() const { return (flags & kSegHasCluster) != 0; }
    bool has_cell_cluster() const { return (flags & kSegHasCellCluster) != 0; }
    bool has_expected_counts() const { return (flags & kSegHasExpectedCounts) != 0; }
    bool has_ncv() const { return (flags & kSegHasNcv) != 0; }
};

/// Header and trailer of a `.seg` file, without its sections: what `--resume`
/// checks before it keeps a finished chunk.
struct ChunkSegMeta {
    std::int32_t version = kChunkSegVersion;
    std::int32_t chunk_id = 0;
    std::int32_t component = 0;
    std::int32_t local_id = 0;
    std::int32_t flags = 0;
    std::uint64_t fingerprint = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int32_t n_cells = 0;
    std::int32_t n_genes = 0;
    std::int64_t n_expected = 0;
    std::int64_t file_bytes = 0;
};

/// Read and validate the header and trailer of a `.seg` file (a few hundred
/// bytes). Throws std::runtime_error on a missing, truncated or foreign file.
ChunkSegMeta read_chunk_seg_meta(const std::string& path);

/// Read the cell table of a `.seg` file (and, when `meta` is not null, its
/// header and trailer) without loading the molecule and expected sections.
/// Throws std::runtime_error on a missing, truncated or foreign file.
void read_chunk_seg_cells(const std::string& path, ChunkSegMeta* meta,
                          std::vector<ChunkSegCell>* cells);

/// Read the expected-count section of a `.seg` file (and, when `meta` is not
/// null, its header and trailer) without loading the molecule and cell
/// sections: the chunk finaliser writes the piece's expected layer from it.
void read_chunk_seg_expected(const std::string& path, ChunkSegMeta* meta,
                             std::vector<ChunkSegExpected>* expected);

/// A streaming reader of the molecule section of a `.seg` file (32 bytes per
/// row, the store's row order): the stitching and the finalisation read the
/// per-row labels without loading the cell and expected sections.
class ChunkSegMoleculeStream {
public:
    explicit ChunkSegMoleculeStream(const std::string& path,
                                    std::int64_t block_records = 65536);
    bool next();                                   ///< false after the last row
    const ChunkSegMolecule& row() const { return row_; }
    std::int64_t rows() const { return rows_total_; }
    const ChunkSegMeta& meta() const { return meta_; }

private:
    std::ifstream file_;
    std::string path_;
    ChunkSegMeta meta_;
    std::int64_t molecule_offset_ = 0;
    std::int64_t rows_total_ = 0;
    std::int64_t block_records_ = 0;
    std::int64_t block_rows_ = 0;
    std::int64_t block_pos_ = 0;
    std::int64_t loaded_ = 0;
    std::vector<char> block_;
    ChunkSegMolecule row_;
};

/// Read and validate a `.seg` file. Throws std::runtime_error with the path in
/// the message on a missing, truncated, foreign or inconsistent file.
ChunkSegFile read_chunk_seg(const std::string& path);

/// Writes the fast colours of `--ncv-method fast` into one chunk's `.seg`: the
/// averaged gene coordinates of its core rows (`chunk-<id>.ncvavg`, 3 float32
/// per core row in the store's row order) are mapped to Lab with the piece's
/// fitted map and written as `#RRGGBB` into the molecule records' colour field;
/// `kSegHasNcv` is set. Halo rows get `#808080`. The file is rewritten through
/// `chunk_seg_temp_path()` and renamed, so an interrupted stage leaves the old
/// `.seg` intact and re-running it is idempotent. Returns the number of core
/// rows coloured.
std::int64_t patch_chunk_seg_ncv_colors(const std::string& dir, int chunk_id,
                                        const FastNcvColourMap& map);

/// Remove `chunk-*.seg` and their temporary files from a store directory. The
/// driver calls it once before a fresh run; `segment_chunks()` itself never
/// removes the results of other chunks or pieces.
void remove_chunk_segments(const std::string& dir);

/// The options of a chunk segmentation run.
struct ChunkSegOptions {
    double scale = -1.0;               ///< the piece's scale (molecules per cell)
    std::string scale_std = "25%";
    double prior_confidence = 0.2;     ///< the prior-confidence floor (psc)
    int min_molecules_per_cell = 3;
    int iters = 500;
    bool iters_auto = true;
    bool expected_counts = true;
    /// The run asked for NCV colours (the default); a chunked piece's model is
    /// either the full one (every chunk projects its own rows) or the fast one
    /// (every chunk averages its rows over the chunk's graph, and a piece-wide
    /// pass fits the Lab map).
    bool ncv = true;
    /// `--resume`: keep a finished `chunk-<id>.seg` whose fingerprint matches.
    bool resume = false;
    /// `--plot`: also write the per-gene NCV sums the whole-piece gene manifold
    /// is built from (`chunk-<id>.ncs`).
    bool plot = false;
    /// Segment only the chunks of this tissue piece (0 = every chunk of the
    /// store). A run resumes piece by piece after its stitch and finalisation.
    int component = 0;
    bool verbose = true;
    bool log = true;
};

/// What one chunk's segmentation measured.
struct ChunkSegResult {
    int chunk_id = 0;
    int component = 0;
    int local_id = 0;
    std::int64_t rows = 0;
    std::int64_t core_rows = 0;
    int n_cells = 0;
    int n_expected = 0;
    bool skipped = false;      ///< a finished .seg was kept (--resume)
    double seconds = 0.0;
    double load_seconds = 0.0;
    double segmentation_seconds = 0.0;
    double ncv_seconds = 0.0;
    /// The fast colours' averaging pass (inside the segmentation stage; 0 for
    /// the full colours, whose projection is `ncv_seconds`).
    double ncv_average_seconds = 0.0;
    double write_seconds = 0.0;
    std::int64_t seg_bytes = 0;
    std::uint64_t fingerprint = 0;
};

/// Segment every chunk of the store `dir`, one at a time, and write
/// `chunk-<id>.seg` next to the store files. Reads `chunks.json`, `fits.json`
/// and the piece's (or, in the independent mode, the chunk's) parameter file;
/// throws std::runtime_error on a missing fit or a resume fingerprint mismatch.
std::vector<ChunkSegResult> segment_chunks(const std::string& dir,
                                           const ChunkSegOptions& options);

}  // namespace baysor
