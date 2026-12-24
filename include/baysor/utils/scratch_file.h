#pragma once

// One file layer for the scratch files of a chunked run: one magic per file
// kind, one format version (4: scratch cell names are `cell-<n>` and the polygon
// fragments hold no old names; 3: the `.nbr` records its molecule-ID width), checked
// headers, temp-and-rename writers, the path table and the clean-up.
//
// Every binary scratch file starts with the same 16-byte prefix:
//   char magic[12]; int32 version;
// followed by a trivially copyable header struct (written and read as one
// block) and its body. A file of another build is refused with one message:
// "<path> was written by another build; run without --resume". Scratch files
// are host-local and only live for one build's run or --resume.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

#include "baysor/utils/file_io.h"

namespace baysor {

inline constexpr std::int32_t kScratchVersion = 4;

/// Every kind of file a chunked run writes into its scratch directory.
enum class ScratchKind : int {
    // store
    ChunkMol,
    StoreJson,
    StoreFingerprint,
    RunParams,
    RunInput,
    // fits
    ChunkNbr,
    ChunkNoiseCache,
    ChunkMrfInput,
    ChunkMrfFitGraph,
    ChunkConfidence,
    ChunkMrfProbabilities,
    ChunkLabels,
    ChunkCentreKeys,
    ChunkSeg,
    ChunkNcvAverage,
    SectionCentres,
    SectionParams,
    SectionNcvModel,
    SectionFits,
    // stitch
    ChunkFin,
    ChunkMap,
    StitchJson,
    // report
    ChunkReport,
    ChunkConv,
    ChunkNcs,
    ChunkOutline,
    // finalisation
    ChunkFinalCells,
    ChunkFinalMarker,
    ChunkPolygons2dJson,
    ChunkPolygons3dJson,
    ChunkPolygons2dParquet,
    ChunkPolygons3dParquet,
    Count,
};

/// The stage that owns a kind: the mask of remove_scratch_files().
enum ScratchStage : unsigned {
    kScratchStore = 1u << 0,
    kScratchFits = 1u << 1,
    kScratchSeg = 1u << 2,
    kScratchStitch = 1u << 3,
    kScratchReport = 1u << 4,
    kScratchFinal = 1u << 5,
    kScratchRun = 1u << 6,
    kScratchAll = (1u << 7) - 1,
};

struct ScratchKindInfo {
    const char* suffix;  ///< file name suffix, with the dot (e.g. ".mol")
    const char* prefix;  ///< "chunk-" or a fixed name; null when the name is fixed
    const char* magic;   ///< up to 12 bytes; null for a text/JSON file
    unsigned stage = 0;  ///< ScratchStage bit
    bool numbered = true;  ///< <prefix><id><suffix>, else <prefix> is the whole name
    bool in_final_dir = false;
    const char* what = "";
};

const ScratchKindInfo& scratch_kind_info(ScratchKind kind);
const char* scratch_kind_name(ScratchKind kind);

/// The path of a scratch file in `dir`; `id` is the chunk or section id (0 for
/// the whole-run files).
std::string scratch_path(const std::string& dir, ScratchKind kind, int id = 0);
/// The file name inside `dir` (or `dir/final` for the finalisation files).
std::string scratch_file_name(ScratchKind kind, int id = 0);

/// Remove every scratch file of the stages in `mask` from `dir` (and its
/// `final/` subdirectory), including uncommitted `<name>.tmp` files. The
/// `final/` directory goes when it is left empty. `section` (non-zero) limits
/// the section-level files (`global-params-<id>.json`, `centres-<id>.bin`) to
/// that section; per-chunk files are matched for every id.
void remove_scratch_files(const std::string& dir, unsigned stage_mask = kScratchAll,
                          int section = 0);

/// The 16-byte prefix of every binary scratch file.
struct ScratchPrefix {
    char magic[12];
    std::int32_t version;
};
static_assert(sizeof(ScratchPrefix) == 16, "the scratch prefix is 16 bytes");

/// The prefix of `kind` (throws when the kind is a JSON file).
ScratchPrefix make_scratch_prefix(ScratchKind kind);
/// Write the prefix of `kind` (throws when the kind is a JSON file).
/// Read and validate the prefix of `kind`: a foreign magic names the file and
/// its kind; another version gives the one "written by another build" message.
void read_scratch_prefix(std::istream& in, ScratchKind kind, const std::string& path);

/// A buffered binary scratch writer: opens `<path>.tmp`, writes the header
/// and body, checks the written size against `expected_bytes` when set, then
/// renames the temporary file over `path`. The destructor removes an
/// uncommitted temporary file. A zero buffer writes through directly (the
/// store keeps its own global buffer across chunks).
class ScratchWriter {
public:
    explicit ScratchWriter(const std::string& path, std::size_t buffer_bytes = 0);
    ~ScratchWriter();
    ScratchWriter(const ScratchWriter&) = delete;
    ScratchWriter& operator=(const ScratchWriter&) = delete;

    /// Write the 16-byte prefix of `kind` only (a file with a bare array body).
    void prefix(ScratchKind kind) {
        const ScratchPrefix p = make_scratch_prefix(kind);
        write(&p, sizeof(p));
    }
    template <class H>
    void header(ScratchKind kind, const H& h) {
        static_assert(std::is_trivially_copyable_v<H>, "a scratch header is a POD block");
        prefix(kind);
        write(&h, sizeof(H));
    }
    void write(const void* data, std::size_t bytes);
    template <class T>
    void put(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>, "put needs trivially copyable data");
        write(&value, sizeof(value));
    }
    template <class T>
    void put_vector(const std::vector<T>& values) {
        static_assert(std::is_trivially_copyable_v<T>, "put_vector needs trivially copyable data");
        if (!values.empty()) write(values.data(), values.size() * sizeof(T));
    }
    void flush();
    void set_expected_bytes(std::int64_t bytes) { expected_bytes_ = bytes; }
    std::int64_t bytes_written() const { return written_; }
    /// Digest of every byte written (prefix, header and body).
    std::uint64_t digest() const { return hasher_.digest(); }
    const std::string& path() const { return path_; }
    const std::string& tmp_path() const { return tmp_; }
    /// Flush, close, verify the size and rename the temporary file.
    void commit();

private:
    [[noreturn]] void fail() const;

    std::string path_;
    std::string tmp_;
    std::ofstream out_;
    std::vector<char> buffer_;
    std::size_t capacity_ = 0;
    std::int64_t written_ = 0;
    std::int64_t expected_bytes_ = -1;
    bool committed_ = false;
    Hasher64 hasher_;
};

/// A checked binary scratch reader: every short read names the file.
class ScratchReader {
public:
    explicit ScratchReader(const std::string& path);

    /// Read and validate the 16-byte prefix of `kind` only.
    void prefix(ScratchKind kind) { read_scratch_prefix(in_, kind, path_); }
    template <class H>
    H header(ScratchKind kind) {
        static_assert(std::is_trivially_copyable_v<H>, "a scratch header is a POD block");
        read_scratch_prefix(in_, kind, path_);
        H h{};
        read(&h, sizeof(H), scratch_kind_name(kind));
        return h;
    }
    /// Read the header into `out` after the checked prefix.
    void read(void* data, std::size_t bytes, const char* what);
    template <class T>
    T get(const char* what) {
        static_assert(std::is_trivially_copyable_v<T>, "get needs trivially copyable data");
        T value{};
        read(&value, sizeof(T), what);
        return value;
    }
    template <class T>
    std::vector<T> get_vector(std::size_t n, const char* what) {
        static_assert(std::is_trivially_copyable_v<T>, "get_vector needs trivially copyable data");
        std::vector<T> values(n);
        if (n > 0) read(values.data(), n * sizeof(T), what);
        return values;
    }
    /// Throw when bytes remain after the expected payload.
    void expect_end(const char* what);
    const std::string& path() const { return path_; }
    std::int64_t bytes() const;

private:
    std::string path_;
    std::ifstream in_;
};

} // namespace baysor
