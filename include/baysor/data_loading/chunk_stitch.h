#pragma once

// Stitching the chunk runs of one tissue piece: which versions of a cell are
// the same cell, which one is kept, and the final label of every molecule.
//
// Every molecule is processed by the chunk that owns it and by the chunks
// whose halo reaches it, so the same physical cell appears as one *version* in
// each of those runs. The stitcher decides which versions are the same cell and
// which of them is kept; it never loads a whole chunk:
//
// 1. Versions. A cell of a chunk's run is a version; its centroid and size are
//    the chunk's cell-stats centroid and molecule count (the `.seg` cell
//    table). Its *home* is the chunk whose territory (`ChunkMap`) holds the
//    centroid.
// 2. Matching. For two chunks, take the molecules both runs processed. Two
//    versions match when each is the other's best partner by Jaccard index on
//    those molecules and the index is at least `min_jaccard` (0.5). Matches
//    are closed transitively (a corner is processed by 3-4 chunks).
// 3. Kept version. In a group of matched versions the one from the home chunk
//    of the group's mean centroid is kept; without a member there, the
//    largest. An unmatched version is kept when its home is its own chunk.
// 4. Labels. A molecule takes the kept version of the group of its cell in the
//    run of the chunk that owns it; an unmatched version that lives mostly
//    across the seam is translated to the kept version of its group. If its
//    group has no kept version, the molecule takes the kept (or translated)
//    cell another run that processed it assigned it to, the largest if
//    several; else it is noise. A noise molecule stays noise.
// 5. Ids. Kept versions are numbered in chunk order, then local order.
//
// The result of the stitch is, per chunk, one int32 per store row (the final
// global cell, 0 = noise) in `chunk-<id>.fin`, and one int32 per local cell
// (the global cell when this chunk keeps the version, else 0) in
// `chunk-<id>.map`. The finalisation (chunk_outputs.h) reads them.

#include <array>
#include <cstdint>
#include <fstream>
#include <optional>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

/// One cell version of one chunk's run: the .seg cell table's centroid and
/// molecule count.
struct StitchVersion {
    int chunk = 0;   ///< dense chunk index, 0-based
    int cell = 0;    ///< local cell, 1-based
    double x = 0;
    double y = 0;
    std::int64_t size = 0;  ///< molecules assigned to it in this run
};

/// The most chunks that may process one molecule (a corner is 4; the halo is
/// narrow, so this is generous).
inline constexpr int kMaxMembers = 16;

/// One molecule as its runs saw it: one (chunk, local cell) pair per chunk
/// that processed it; cell 0 = the run called it noise. The members are a
/// fixed array: the stitching converts no per-molecule vector.
struct StitchMolecule {
    std::int64_t key = 0;   ///< the caller's key (the store's input row)
    int owner = -1;         ///< dense index of the chunk whose core holds it
    int n = 0;
    std::array<std::pair<int, int>, kMaxMembers> members{};  ///< (chunk, local cell)
};

/// A pass over the molecules of one piece: `next` fills the next molecule and
/// returns false after the last one; `restart` begins the pass again (the
/// stitch makes two or three passes over the same rows).
class StitchMoleculeSource {
public:
    virtual ~StitchMoleculeSource() = default;
    virtual bool next(StitchMolecule* molecule) = 0;
    virtual void restart() = 0;
};

/// The rules of §3.5.
struct StitchRules {
    /// The Jaccard index a mutual best pair needs.
    double min_jaccard = 0.5;
};

/// What the stitches of one piece measured.
struct StitchDiagnostics {
    std::int64_t molecules = 0;
    std::int64_t versions = 0;
    std::int64_t groups = 0;
    std::int64_t matched_versions = 0;   ///< versions in a group of 2 or more
    std::int64_t matched_pairs = 0;      ///< unions of two versions
    std::int64_t kept_cells = 0;
    std::int64_t noise_molecules = 0;    ///< final label 0
    std::int64_t translated_molecules = 0;  ///< assigned, but not to their own version
    std::int64_t orphaned_molecules = 0; ///< assigned by their own run, noise after the stitch
    std::int64_t rescued_molecules = 0;  ///< rescued by another run's kept cell
    std::int64_t unmatched_versions = 0; ///< groups of one version that were not kept
    /// Molecules whose final cell is kept by a chunk that did not process them
    /// (the per-cell outputs of the keeper cannot see them).
    std::int64_t far_molecules = 0;
    /// Kept versions that no molecule of their keeper's run ended in: they get
    /// no cell number.
    std::int64_t empty_cells = 0;
};

/// The result of `stitch_labeling()` over one piece.
struct StitchLabeling {
    int n_cells = 0;
    /// Per version index (see `version_index()`): the final global cell of a
    /// molecule owned by it, 0 = noise.
    std::vector<std::int32_t> version_final;
    /// Per version index: the global id when this chunk keeps the version,
    /// else 0.
    std::vector<std::int32_t> version_global;
    /// Per version index: the kept version of its group, -1 when the group has
    /// none.
    std::vector<std::int32_t> version_rep;
    /// Per kept cell (global id - 1): the kept version's molecule count.
    std::vector<std::int64_t> global_size;
    /// Per kept cell (global id - 1): the chunk that keeps it.
    std::vector<std::int32_t> global_chunk;
    /// The version index of a local cell of a chunk (size n_chunks + 1).
    std::vector<std::int64_t> version_offsets;
    StitchDiagnostics diag;
};

/// The final label of one molecule under the rules of §3.5: the kept version of
/// the group of its cell in the run that owns it; for an unmatched version
/// that lives mostly across the seam, the largest kept (or translated) cell of
/// the other runs that processed it; else 0 (noise). `owner_version`, when not
/// null, receives the version index of the owner's cell (-1: noise or none),
/// which the diagnostics compare the label with.
std::int32_t stitch_molecule_label(const StitchLabeling& labeling,
                                   const StitchMolecule& molecule,
                                   std::int64_t* owner_version = nullptr);

/// The pure rules of §3.5 over the versions and the molecules of one piece.
///
/// `versions` are the cell tables of all `n_chunks` chunks (their `chunk` fields
/// are dense indices; a chunk may have none). `molecules` yields every molecule
/// once per pass, in any order; it is restarted for the second pass (and a
/// third) when a kept version might end without a molecule. `chunk_of` maps a
/// point to the dense index of the chunk whose territory holds it (the plan's
/// map); -1: no chunk of the piece.
StitchLabeling stitch_labeling(
    const std::vector<StitchVersion>& versions,
    int n_chunks,
    StitchMoleculeSource& molecules,
    const std::function<int(double, double)>& chunk_of,
    const StitchRules& rules = {});

/// The results of stitching one piece from a store.
struct ChunkStitchOptions {
    StitchRules rules;
    /// `--resume`: keep a complete stitch whose fingerprint matches.
    bool resume = false;
    bool verbose = true;
};

struct ChunkStitchChunk {
    int chunk_id = 0;
    int local_id = 0;
    std::int64_t rows = 0;
    std::int64_t core_rows = 0;
    int n_cells = 0;
    std::uint64_t seg_fingerprint = 0;
};

struct ChunkStitchResult {
    int component = 0;
    int n_chunks = 0;
    std::int64_t molecules = 0;
    int n_cells = 0;
    bool skipped = false;
    double seconds = 0.0;
    double read_seconds = 0.0;
    double match_seconds = 0.0;
    double write_seconds = 0.0;
    std::uint64_t fingerprint = 0;
    std::vector<ChunkStitchChunk> chunks;
    StitchDiagnostics diag;
};

/// `chunk-<id>.fin`: one int32 per store row, the final global cell.
std::string chunk_fin_path(const std::string& dir, int chunk_id);
/// `chunk-<id>.map`: one int32 per local cell, the global cell when this chunk
/// keeps the version.
std::string chunk_map_path(const std::string& dir, int chunk_id);
/// `<store>/stitch.json`: the stitch of every piece of the store.
std::string chunk_stitch_json_path(const std::string& dir);

/// Read a `chunk-<id>.fin` file. `rows` is the expected row count and
/// `fingerprint` the stitch of the piece (0 = do not check). Throws
/// std::runtime_error on a missing, truncated or foreign file.
std::vector<std::int32_t> read_chunk_fin(const std::string& dir, int chunk_id,
                                         std::int64_t rows, std::uint64_t fingerprint = 0);

/// A streaming reader of one `chunk-<id>.fin` label file (one int32 per row in
/// the store's row order). The report's inset molecule loader reads the labels
/// next to the chunk's `.mol`/`.seg` rows; the whole vector would be 4 B per
/// row of the chunk (up to a hundred MiB for a large one). `fingerprint`
/// (when non-zero) must be the stitch the file was written by; a truncated file
/// throws from next().
class ChunkFinStream {
public:
    explicit ChunkFinStream(const std::string& path, std::uint64_t fingerprint = 0);
    std::int32_t next();  ///< the next row's label; throws on truncation
    std::int64_t rows() const { return rows_; }  ///< from the header
    std::uint64_t fingerprint() const { return fingerprint_; }

private:
    void fill();

    static constexpr std::size_t kBlock = 1 << 18;
    std::ifstream in_;
    std::int64_t rows_ = 0;
    std::uint64_t fingerprint_ = 0;
    std::vector<std::int32_t> buffer_;
    std::size_t at_ = 0;
    std::size_t size_ = 0;
};
/// The same for `chunk-<id>.map` (one entry per local cell).
std::vector<std::int32_t> read_chunk_map(const std::string& dir, int chunk_id, int n_cells,
                                         std::uint64_t fingerprint = 0);

/// Stitch `component` of the store in `dir`: read the `.seg` header and cell
/// tables, stream the chunks' rows in input-row order to match the versions,
/// then write `chunk-<id>.fin` and `chunk-<id>.map` for the piece's chunks and
/// record the result in `stitch.json`. Throws std::runtime_error on a missing
/// or inconsistent `.seg`, and on a `.fin`/`.map` of another run when
/// `resume` is set.
ChunkStitchResult stitch_chunks(const std::string& dir, int component,
                                const ChunkStitchOptions& options = {});

/// The stitch record of a piece from `stitch.json` (nullopt when the piece has
/// not been stitched).
std::optional<ChunkStitchResult> read_stitch_record(const std::string& dir, int component);

/// The global cell count of a stitched piece from `stitch.json` (0 when the
/// piece has not been stitched).
int stitched_cell_count(const std::string& dir, int component);

/// The stitch fingerprint of a piece from `stitch.json` (0 when the piece has
/// not been stitched).
std::uint64_t stitched_fingerprint(const std::string& dir, int component);

/// The stitch diagnostics of a piece from `stitch.json`.
StitchDiagnostics stitched_diagnostics(const std::string& dir, int component);

/// Remove the stitch results (`chunk-*.fin`, `chunk-*.map`, `stitch.json`).
void remove_chunk_stitch(const std::string& dir);

}  // namespace baysor
