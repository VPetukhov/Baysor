#pragma once

// Phase 2 of a chunked piece: the segmentation of one chunk in memory with the
// piece's fitted parameters: the rows of the chunk, its confidence and graph,
// the BMM loop, and `chunk-<id>.seg` for the stitch (next).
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
// - `n_cells_init` is the chunk's share of the piece's count (`fits.json`).
//
// Then run_bmm_stage() runs the same segmentation and result stage as the
// monolith (initialize_bmm_data, bmm(), make_segmentation_result(),
// expected_count_matrix()), and the result is written to `chunk-<id>.seg`.
//
// ## `chunk-<id>.seg`, format version 3
//
// The header (`ChunkSegMeta`, 72 bytes, written as one record), then the
// molecule section, the cell section and the expected-count section. All values
// are little-endian native (the store's convention for scratch). The molecule
// section is in the store's row order, the same order as `chunk-<id>.mol`; the
// cell section is in local cell order (1..n_cells).
//
// The sections' sizes follow from the header's counts, so the file carries no
// offsets, record sizes or trailer: a file whose size differs from
// `72 + 32 n_rows + 32 n_cells + 12 n_expected` is truncated or foreign.
//
// Molecule record (32 bytes, in store row order):
//   int32 local_cell (1-based, 0 = noise)
//   int32 cluster (the MRF cluster; 0 when the piece has no molecule clustering)
//   double assignment_confidence
//   double confidence (the noise fit's posterior)
//   uint8 core flag (1 = the row is a core molecule of this chunk)
//   char ncv_color[7] (`#RRGGBB` of the piece's shared NCV model; zero before
//   the colours are applied, `#808080` for a halo row after; `kSegHasNcv` says
//   whether a model was applied, and halo colours are informational only)
//
// Cell record (32 bytes, in local cell order):
//   double x, y (the centroid of the molecules the run assigned to the cell,
//          as the cell-stats stage computes it)
//   int64 n_transcripts (molecules assigned to the cell in this chunk's run)
//   int32 cluster (the cell-stats `cluster` column; 0 without clustering)
//   int32 lifespan (the cell-stats lifespan; `kSegHasLifespan` says whether the
//          run has an assignment history)
// These are the values the stitching (x, y, n_transcripts) and the finalisation
// (cluster, lifespan) read. Every other cell statistic is recomputed by the
// finalisation from the final labels, as it must be: the stitch changes cell
// membership.
//
// Expected-count entry (12 bytes, cell-major, genes ascending): int32 local
// cell (1-based), int32 gene (0-based in the piece's gene list), float weight.
// The matrix is expected_count_matrix() of the chunk's run.

#include "baysor/processing/ncv_fast.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

/// `chunk-<id>.seg` format version. 3: the cell table holds the five values the
/// stitch and the finalisation read (version 2 carried the whole cell-stats
/// row), the records are written as they are, and the header is one record.
inline constexpr std::int32_t kChunkSegVersion = 3;

/// Bit flags of the `.seg` header.
enum ChunkSegFlags : std::int32_t {
    kSegHasZ = 1 << 0,
    kSegHasCluster = 1 << 1,                ///< MRF labels in the molecule records
    kSegHasExpectedCounts = 1 << 2,
    kSegHasLifespan = 1 << 3,
    kSegHasAssignmentConfidence = 1 << 4,
    kSegHasNcv = 1 << 5,                    ///< ncv_color is the shared model's
    kSegHasCellCluster = 1 << 6,            ///< per-cell cluster (the cell-stats column)
};

/// Where `chunk-<id>.seg` lives.
std::string chunk_seg_path(const std::string& dir, int chunk_id);
/// The temporary name the writer renames from.
std::string chunk_seg_temp_path(const std::string& dir, int chunk_id);

/// One molecule row of the `.seg` file (32 bytes, the layout above).
struct ChunkSegMolecule {
    std::int32_t local_cell = 0;
    std::int32_t cluster = 0;
    double assignment_confidence = 0.0;
    double confidence = 0.0;
    std::uint8_t core = 0;
    /// Seven bytes of `#RRGGBB` (no terminator); zero when no model ran.
    std::array<char, 7> ncv_color{};
};
static_assert(sizeof(ChunkSegMolecule) == 32, "the .seg molecule record is 32 bytes");

/// One local cell of the `.seg` file (32 bytes, the layout above).
struct ChunkSegCell {
    double x = 0.0;
    double y = 0.0;
    std::int64_t n_transcripts = 0;
    std::int32_t cluster = 0;
    std::int32_t lifespan = 0;
};
static_assert(sizeof(ChunkSegCell) == 32, "the .seg cell record is 32 bytes");

/// One expected-count entry: (local cell, gene, weight).
struct ChunkSegExpected {
    std::int32_t cell = 0;
    std::int32_t gene = 0;
    float weight = 0.0f;
};
static_assert(sizeof(ChunkSegExpected) == 12, "the .seg expected-count entry is 12 bytes");

/// The header of a `.seg` file: the on-disk record, written and read as it is.
struct ChunkSegMeta {
    char magic[12] = {};            ///< "BAYSORSEG\0\0\0"
    std::int32_t version = kChunkSegVersion;
    std::int32_t chunk_id = 0;
    std::int32_t component = 0;
    std::int32_t local_id = 0;      ///< the chunk's id in its piece
    std::int32_t flags = 0;         ///< ChunkSegFlags
    std::int32_t n_cells = 0;
    std::int32_t n_genes = 0;
    std::uint64_t fingerprint = 0;  ///< of the inputs, see chunk_seg_fingerprint()
    std::int64_t n_rows = 0;
    std::int64_t n_expected = 0;
    std::int64_t n_core = 0;        ///< core rows (the fast colours validate their count)
};
static_assert(sizeof(ChunkSegMeta) == 72, "the .seg header is one 72-byte record");

/// A parsed `.seg` file: its header and its sections.
struct ChunkSegFile : ChunkSegMeta {
    std::vector<ChunkSegMolecule> molecules;
    std::vector<ChunkSegCell> cells;
    std::vector<ChunkSegExpected> expected;

    bool has_cluster() const { return (flags & kSegHasCluster) != 0; }
    bool has_cell_cluster() const { return (flags & kSegHasCellCluster) != 0; }
    bool has_expected_counts() const { return (flags & kSegHasExpectedCounts) != 0; }
    bool has_ncv() const { return (flags & kSegHasNcv) != 0; }
};

/// Read and validate the header of a `.seg` file (the first 72 bytes). Throws
/// std::runtime_error on a missing, truncated or foreign file.
ChunkSegMeta read_chunk_seg_meta(const std::string& path);

/// Read the cell table of a `.seg` file (and, when `meta` is not null, its
/// header) without loading the molecule and expected sections.
/// Throws std::runtime_error on a missing, truncated or foreign file.
void read_chunk_seg_cells(const std::string& path, ChunkSegMeta* meta,
                          std::vector<ChunkSegCell>* cells);

/// Read the expected-count section of a `.seg` file (and, when `meta` is not
/// null, its header) without loading the molecule and cell sections: the chunk
/// finaliser writes the piece's expected layer from it.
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
/// halo rows get `#808080`. The records are patched in place and `kSegHasNcv`
/// is set last, so an interrupted patch leaves a `.seg` without the flag and
/// re-running it is idempotent. Returns the number of core rows coloured.
std::int64_t patch_chunk_seg_ncv_colors(const std::string& dir, int chunk_id,
                                        const FastNcvColorMap& map);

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
    std::int64_t n_expected = 0;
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

/// Segment the chunks of the store `dir` whose piece is `options.component`
/// (all of them when it is 0), one at a time, and write `chunk-<id>.seg` next
/// to the store files. The driver calls it once per piece. Reads
/// `chunks.json`, `fits.json` and the piece's parameter file; throws
/// std::runtime_error on a missing fit or a resume fingerprint mismatch.
std::vector<ChunkSegResult> segment_chunks(const std::string& dir,
                                           const ChunkSegOptions& options);

}  // namespace baysor
