#include "baysor/chunked/chunk_fits.h"

#include "baysor/chunked/chunk_graph_cache.h"
#include "baysor/utils/page_cache.h"
#include "baysor/chunked/chunk_ncv.h"
#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/noise_blocks.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/bmm_algorithm/gene_pair_matrix.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/file_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/xoshiro.h"
#include "baysor/utils/options.h"
#include "baysor/utils/progress.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/run_control.h"
#include "baysor/utils/thread_pool.h"

#include <nlohmann/json.hpp>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace baysor {

namespace {

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;
/// The molecule index of the chunk fits: a chunk has at most 2^31 - 1 rows
/// (phase 1 refuses more) and its files store 32-bit rows.
using Idx = NarrowMoleculeIndex;

double seconds_since(const clock_type::time_point& t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// ============================================================================
// The phase-1 neighbour file (`chunk-<id>.nbr`)
// ============================================================================

/// Sections, in file order: distances (double), core flags (byte), prior
/// labels (int32), edge sources (int32), edge targets (int32), edge lengths
/// (double), counted flags (byte), store rows (int32). All of them are in the
/// chunk's processing (spatial) order; `store_row` maps back to the store
/// file's row order. The header is one POD block after the 16-byte scratch
/// prefix; its offsets follow from the counts.
struct NbrHeader {
    std::int64_t chunk_id = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int64_t n_edges = 0;
    double normalization_factor = 1.0;
    std::int64_t distance_offset = 0;
    std::int64_t core_offset = 0;
    std::int64_t prior_offset = 0;
    std::int64_t src_offset = 0;
    std::int64_t dst_offset = 0;
    std::int64_t length_offset = 0;
    std::int64_t counted_offset = 0;
    std::int64_t row_offset = 0;
};
static_assert(std::is_trivially_copyable_v<NbrHeader>, "the .nbr header is a POD block");
static_assert(sizeof(NbrHeader) == 13 * 8, "the .nbr header has no padding");
constexpr std::int64_t kNbrHeaderBytes = sizeof(ScratchPrefix) + sizeof(NbrHeader);

NbrHeader read_nbr_header(std::ifstream& in, const std::string& path) {
    read_scratch_prefix(in, ScratchKind::ChunkNbr, path);
    NbrHeader h{};
    in.read(reinterpret_cast<char*>(&h), static_cast<std::streamsize>(sizeof(h)));
    if (!in) throw std::runtime_error("chunk fits: '" + path + "' is truncated");
    if (h.chunk_id <= 0 || h.n_rows < 0 || h.n_rows > std::numeric_limits<std::int32_t>::max() ||
        h.n_edges < 0 || h.n_core < 0 || h.n_core > h.n_rows ||
        !(h.normalization_factor > 0.0)) {
        throw std::runtime_error("chunk fits: '" + path + "' has an invalid header");
    }
    const std::int64_t base = kNbrHeaderBytes;
    const std::int64_t core = base + h.n_rows * static_cast<std::int64_t>(sizeof(double));
    const std::int64_t prior = core + h.n_rows;
    const std::int64_t src = prior + h.n_rows * static_cast<std::int64_t>(sizeof(std::int32_t));
    const std::int64_t dst = src + h.n_edges * static_cast<std::int64_t>(sizeof(std::int32_t));
    const std::int64_t length = dst + h.n_edges * static_cast<std::int64_t>(sizeof(std::int32_t));
    const std::int64_t counted = length + h.n_edges * static_cast<std::int64_t>(sizeof(double));
    const std::int64_t row = counted + h.n_edges;
    if (h.distance_offset != base || h.core_offset != core || h.prior_offset != prior ||
        h.src_offset != src || h.dst_offset != dst || h.length_offset != length ||
        h.counted_offset != counted || h.row_offset != row) {
        throw std::runtime_error("chunk fits: '" + path + "' has an invalid header");
    }
    return h;
}

/// One open `.nbr` file; the section reads seek.
class NbrFile {
public:
    explicit NbrFile(const std::string& path)
        : path_(path), in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
        header_ = read_nbr_header(in_, path);
    }

    const NbrHeader& header() const { return header_; }
    const std::string& path() const { return path_; }

    template <class T>
    void read(std::int64_t offset, std::int64_t begin, std::int64_t count,
              std::vector<T>* out) {
        if (offset < 0 || begin < 0 || count < 0) {
            throw std::runtime_error("chunk fits: bad section range of '" + path_ + "'");
        }
        out->resize(static_cast<std::size_t>(count));
        if (count == 0) return;
        in_.clear();
        in_.seekg(offset + begin * static_cast<std::int64_t>(sizeof(T)));
        in_.read(reinterpret_cast<char*>(out->data()),
                 static_cast<std::streamsize>(count * static_cast<std::int64_t>(sizeof(T))));
        if (!in_ || in_.gcount() != count * static_cast<std::streamsize>(sizeof(T))) {
            throw std::runtime_error("chunk fits: truncated phase-1 file '" + path_ + "'");
        }
    }

private:
    std::string path_;
    std::ifstream in_;
    NbrHeader header_;
};

std::int64_t count_ones(const std::vector<std::uint8_t>& flags) {
    return static_cast<std::int64_t>(
        std::count(flags.begin(), flags.end(), static_cast<std::uint8_t>(1)));
}

bool same_double(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

// ============================================================================
// The compact image the fit caches store (`.mrfg` v5, `.nzg` v4)
// ============================================================================
//
// Both EM fits read the same weighted graph on every iteration: the compact
// `MoleculeGraph` image (record blocks, entry words and weight slots). Phase
// 1's edge list is sorted by (src, dst) with src < dst, so every undirected
// edge has one canonical row, its smaller end's. The cache expands that half
// list into the image once, when it is written, and stores the image itself:
//
//   - the core flags as a bitmap (1 bit/row);
//   - the record blocks as they are (64 B per 16 rows, 208 B once a row needs
//     the wide counts): the reader copies them into the graph's record array,
//     and their size tells it which layout the image uses;
//   - the image's words (2 B each) in row order: the neighbour deltas of both
//     directions with their unit flags, and the back-offsets;
//   - the slots as weight indices at the chunk's index width (2 or 3 B) and
//     the chunk's weight table: index 0 is 1.0 (a unit edge has no slot), then
//     the distinct non-unit weights sorted by bit pattern, so a reader
//     rebuilds the writer's double bit for bit.
//
// That is ~25 B/row for the 25.1 M crop's `.mrfg` and ~28 for `.nzg`, against
// the compact image's 38 in memory. The records and the words are the image's
// own, so a reader copies them and resolves one table index per non-unit edge:
// no edge is decoded and no record is rebuilt.

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the chunk fit caches are read as little-endian words"
#endif

/// True when an encoded graph header's sections tile the file without gaps or
/// overlaps: the core bitmap, the record blocks, the words, the slots and the
/// table, with the widths a record block and a word section can have.
bool graph_sections_are_consistent(const EncodedGraphHeader& h) {
    if (h.n_rows < 0 || h.n_edges < 0 || h.n_weights < 1 || h.max_degree < 0) return false;
    if (h.weight_index_bytes < 2 || h.weight_index_bytes > 4) return false;
    const std::int64_t bitmap = (h.n_rows + 7) / 8;
    if (h.core_bytes != bitmap || h.records_offset != h.core_offset + h.core_bytes) return false;
    const std::int64_t blocks = (h.n_rows + 15) / 16;
    if (h.records_bytes != blocks * 64 && h.records_bytes != blocks * 208) return false;
    if (h.words_offset != h.records_offset + h.records_bytes) return false;
    if (h.words_bytes < 0 || h.words_bytes % 2 != 0 || h.slots_bytes < 0 ||
        h.slots_bytes % h.weight_index_bytes != 0)
        return false;
    if (h.slots_offset != h.words_offset + h.words_bytes) return false;
    if (h.table_offset != h.slots_offset + h.slots_bytes) return false;
    if (h.table_bytes != h.n_weights * static_cast<std::int64_t>(sizeof(double))) return false;
    if (h.end_offset != h.table_offset + h.table_bytes) return false;
    return true;
}

/// The width a table of `n` values needs: 2 B up to 65536, then 3 B up to
/// 2^24, else 4 B.
std::int32_t dictionary_index_bytes(std::int64_t n) {
    if (n <= (std::int64_t{1} << 16)) return 2;
    if (n <= (std::int64_t{1} << 24)) return 3;
    return 4;
}

/// A table of distinct double values by bit pattern, sorted so a rebuilt
/// double is bit for bit the collected one. `unit_first` puts 1.0 at index 0
/// and keeps it out of the collected values: the graph weight tables store a
/// unit edge as index 0 (it has no slot), the confidence and distance tables
/// keep every value.
class DoubleDictionary {
public:
    explicit DoubleDictionary(bool unit_first) : unit_first_(unit_first) {}

    void collect(double value) {
        if (unit_first_ && value == 1.0) return;
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        bits_.push_back(bits);
    }
    void finish() {
        std::sort(bits_.begin(), bits_.end());
        bits_.erase(std::unique(bits_.begin(), bits_.end()), bits_.end());
        index_bytes_ = dictionary_index_bytes(size());
    }
    std::int32_t index_bytes() const { return index_bytes_; }
    std::int64_t size() const {
        return static_cast<std::int64_t>(bits_.size()) + (unit_first_ ? 1 : 0);
    }
    /// The index of a value: 0 for a unit weight of a `unit_first` table.
    std::int64_t index_of(double value) const {
        if (unit_first_ && value == 1.0) return 0;
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return static_cast<std::int64_t>(
                   std::lower_bound(bits_.begin(), bits_.end(), bits) - bits_.begin()) +
               (unit_first_ ? 1 : 0);
    }
    std::vector<double> values() const {
        std::vector<double> out(static_cast<std::size_t>(size()),
                               unit_first_ ? 1.0 : 0.0);
        const std::size_t shift = unit_first_ ? 1 : 0;
        for (std::size_t i = 0; i < bits_.size(); ++i)
            std::memcpy(&out[i + shift], &bits_[i], sizeof(double));
        return out;
    }

private:
    bool unit_first_ = false;
    std::vector<std::uint64_t> bits_;
    std::int32_t index_bytes_ = 3;
};

/// Stores a little-endian `n`-byte value at `p`.
void put_le_bytes(std::uint8_t* p, std::int32_t n, std::uint64_t v) {
    for (std::int32_t b = 0; b < n; ++b) p[b] = static_cast<std::uint8_t>(v >> (8 * b));
}

/// One bit per row, row i in bit (i & 7) of byte i >> 3.
std::vector<std::uint8_t> pack_bits(const std::vector<std::uint8_t>& flags, std::int64_t n) {
    std::vector<std::uint8_t> bitmap(static_cast<std::size_t>((n + 7) / 8), 0);
    for (std::int64_t i = 0; i < n; ++i) {
        if (i < static_cast<std::int64_t>(flags.size()) && flags[static_cast<std::size_t>(i)])
            bitmap[static_cast<std::size_t>(i >> 3)] |= static_cast<std::uint8_t>(1u << (i & 7));
    }
    return bitmap;
}

void unpack_bits(const std::uint8_t* bitmap, std::int64_t n, std::vector<std::uint8_t>* flags) {
    flags->resize(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < flags->size(); ++i)
        (*flags)[i] = static_cast<std::uint8_t>((bitmap[i >> 3] >> (i & 7)) & 1u);
}

/// Reads a little-endian `n`-byte value from `p`.
std::uint64_t read_le_bytes(const std::uint8_t* p, std::int32_t n) {
    std::uint64_t v = 0;
    for (std::int32_t b = 0; b < n; ++b) v |= static_cast<std::uint64_t>(p[b]) << (8 * b);
    return v;
}

/// One chunk's graph as a cache stores it: the compact form the graph builder
/// makes of the sorted edge list, and the chunk's weight table.
struct GraphImage {
    GraphArrays arrays;
    std::int64_t n_edges = 0;
    std::int64_t n_slots = 0;  ///< the non-unit edges: one weight slot each
    DoubleDictionary table{true};
};

/// The compact image of an edge list (src < dst, sorted by (src, dst)) with
/// `weights[e]` the weight of edge e: exactly `MoleculeGraph::from_sorted_edges()`'s
/// graph, so every E-step sum keeps its bits.
GraphImage build_graph_image(std::int64_t n_rows, const std::int32_t* src,
                             const std::int32_t* dst, const double* weights,
                             std::int64_t n_edges, bool with_table = true) {
    if (n_rows > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error("chunk fits: a chunk of " + std::to_string(n_rows) +
                                 " rows does not fit the 32-bit fit graph");
    GraphImage out;
    out.n_edges = n_edges;
    for (std::int64_t e = 0; e < n_edges; ++e) {
        if (weights[e] == 1.0) continue;
        if (with_table) out.table.collect(weights[e]);
        ++out.n_slots;
    }
    if (with_table) out.table.finish();
    if (n_rows > 0) {
        auto weight_of = [weights](std::int64_t e) { return weights[e]; };
        out.arrays = MoleculeGraph::from_sorted_edges(
                         src, dst, weight_of, n_edges, n_rows)
                         .take_arrays();
    }
    return out;
}

/// The bytes a chunk's graph takes in memory once read: the records, the
/// words (with the builder's eight trailing words) and one double per slot
/// plus slot 0.
std::int64_t graph_image_bytes(const EncodedGraphHeader& h) {
    return h.records_bytes + h.words_bytes + 8 * static_cast<std::int64_t>(sizeof(std::uint16_t)) +
           (h.slots_bytes / h.weight_index_bytes + 1) * static_cast<std::int64_t>(sizeof(double));
}

/// Fills `h` with the layout of a chunk's compact image written at `base`:
/// the core bitmap, the record blocks, the image's words, one weight index per
/// slot and the weight table.
void layout_graph_image(std::int64_t base, std::int64_t rows,
                        const std::vector<std::uint8_t>& core, const GraphImage& image,
                        EncodedGraphHeader* h) {
    if (image.arrays.records.empty() != (rows <= 0))
        throw std::logic_error("chunk fits: the image's records do not cover its rows");
    h->n_rows = rows;
    h->n_edges = image.n_edges;
    h->n_weights = image.table.size();
    h->weight_index_bytes = image.table.index_bytes();
    h->max_degree = image.arrays.max_degree;
    h->core_offset = base;
    h->core_bytes = (rows + 7) / 8;
    h->records_offset = h->core_offset + h->core_bytes;
    h->records_bytes = static_cast<std::int64_t>(image.arrays.records.size());
    const std::int64_t total_words = static_cast<std::int64_t>(
        image.arrays.words.size() >= 8 ? image.arrays.words.size() - 8 : 0);
    h->words_offset = h->records_offset + h->records_bytes;
    h->words_bytes = total_words * static_cast<std::int64_t>(sizeof(std::uint16_t));
    h->slots_offset = h->words_offset + h->words_bytes;
    h->slots_bytes = image.n_slots * h->weight_index_bytes;
    h->table_offset = h->slots_offset + h->slots_bytes;
    h->table_bytes = static_cast<std::int64_t>(image.table.size()) *
                     static_cast<std::int64_t>(sizeof(double));
    h->end_offset = h->table_offset + h->table_bytes;
}

/// Writes the body of a chunk's compact image (the sections `h` describes).
void write_graph_image_body(ScratchWriter& out, std::int64_t rows,
                            const std::vector<std::uint8_t>& core, const GraphImage& image,
                            const EncodedGraphHeader& h) {
    {
        std::vector<std::uint8_t> bitmap(static_cast<std::size_t>(h.core_bytes), 0);
        for (std::int64_t i = 0; i < rows; ++i) {
            if (i < static_cast<std::int64_t>(core.size()) && core[static_cast<std::size_t>(i)])
                bitmap[static_cast<std::size_t>(i >> 3)] |= static_cast<std::uint8_t>(1u << (i & 7));
        }
        out.write(bitmap.data(), bitmap.size());
    }
    out.write(image.arrays.records.data(), image.arrays.records.size());
    out.write(image.arrays.words.data(), static_cast<std::size_t>(h.words_bytes));
    const std::int32_t width = static_cast<std::int32_t>(h.weight_index_bytes);
    std::vector<std::uint8_t> block;
    constexpr std::int64_t kSlotBlock = 1 << 16;
    for (std::int64_t begin = 0; begin < image.n_slots; begin += kSlotBlock) {
        const std::int64_t count = std::min(kSlotBlock, image.n_slots - begin);
        block.resize(static_cast<std::size_t>(count * width));
        for (std::int64_t k = 0; k < count; ++k) {
            const double w = image.arrays.weights[static_cast<std::size_t>(begin + k + 1)];
            put_le_bytes(block.data() + k * width, width,
                         static_cast<std::uint64_t>(image.table.index_of(w)));
        }
        out.write(block.data(), block.size());
    }
    const std::vector<double> table = image.table.values();
    out.write(table.data(), table.size() * sizeof(double));
}

/// Read a cache's compact image into `arrays` (null: the core flags only),
/// reusing the caller's buffers and decode scratch (`bytes`, `table`, which
/// only grow): the core flags, the record blocks, the words and the slots
/// through the chunk's table. `h` is a header that passed
/// graph_sections_are_consistent(). Nothing is decoded edge by edge: the
/// records and the words are copied and the slots are one table lookup each.
void read_graph_image(std::ifstream& in, const std::string& path, const EncodedGraphHeader& h,
                      std::vector<std::uint8_t>* core, GraphArrays* arrays,
                      std::vector<std::uint8_t>* bytes, std::vector<double>* table) {
    using Graph = MoleculeGraph;
    auto fail = [&](const char* what) { throw std::runtime_error(std::string("chunk fits: ") + what +
                                                                 " in '" + path + "'"); };
    const std::size_t rows = static_cast<std::size_t>(h.n_rows);
    auto read_at = [&](std::int64_t offset, std::int64_t size, void* dst, const char* what) {
        if (size <= 0) return;
        in.clear();
        in.seekg(offset);
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(size));
        if (!in) fail(what);
    };
    if (core != nullptr) {
        bytes->resize(static_cast<std::size_t>(h.core_bytes));
        read_at(h.core_offset, h.core_bytes, bytes->data(), "truncated core flags");
        unpack_bits(bytes->data(), h.n_rows, core);
    }
    if (arrays == nullptr) return;
    // The record blocks: their size says which of the two count layouts the
    // image uses.
    const bool wide = h.records_bytes != (h.n_rows + 15) / 16 * Graph::kByteRecordSize;
    arrays->records.resize(static_cast<std::size_t>(h.records_bytes));
    read_at(h.records_offset, h.records_bytes, arrays->records.data(), "truncated records");
    arrays->n = h.n_rows;
    arrays->nnz = 2 * h.n_edges;
    arrays->max_degree = h.max_degree;
    arrays->wide_counts = wide;

    // The words: the image's own stream, straight into the graph's array
    // (whose eight trailing words the builder keeps).
    const std::size_t total_words = static_cast<std::size_t>(h.words_bytes / 2);
    arrays->words.resize(total_words + 8);
    read_at(h.words_offset, h.words_bytes, arrays->words.data(), "truncated entry words");
    std::memset(arrays->words.data() + total_words, 0, 8 * sizeof(std::uint16_t));

    // The slots: one index per non-unit edge, resolved through the chunk's
    // table. One masked little-endian 4-byte load per slot (the index buffer
    // has 4 spare bytes): the iterations are independent, so the table's
    // latency hides behind them, and a bad index is reported after the loop.
    table->resize(static_cast<std::size_t>(h.n_weights));
    read_at(h.table_offset, h.table_bytes, table->data(), "truncated weight table");
    const std::size_t width = static_cast<std::size_t>(h.weight_index_bytes);
    const std::size_t slots = static_cast<std::size_t>(h.slots_bytes) / width;
    bytes->resize(static_cast<std::size_t>(h.slots_bytes) + 4);
    read_at(h.slots_offset, h.slots_bytes, bytes->data(), "truncated weight indices");
    const std::uint32_t mask = width >= 4 ? ~0u : (1u << (8 * width)) - 1u;
    const std::uint32_t table_size = static_cast<std::uint32_t>(table->size());
    arrays->weights.resize(slots + 1);
    arrays->weights[0] = 1.0;
    double* out = arrays->weights.data() + 1;
    const double* const t = table->data();
    const std::uint8_t* p = bytes->data();
    bool bad = false;
    for (std::size_t k = 0; k < slots; ++k) {
        std::uint32_t v = 0;
        std::memcpy(&v, p + k * width, sizeof(v));
        v &= mask;
        bad |= v >= table_size;
        out[k] = t[v < table_size ? v : 0];
    }
    if (bad) fail("a weight index beyond its table");
}

// ============================================================================
// Exact quantiles of the phase-1 values
// ============================================================================
//
// A piece's quantiles are exact order statistics of up to billions of values
// in the phase-1 files. Pass 1 counts every value into a fine histogram of its
// log10 (2^20 bins over [-30, 30]); the next pass collects the exact values of
// the bins the answers need, and a rank's value is read from its bin's sorted
// values next to the histogram's exact counts. A bin with more values than the
// collect cap is collected as its distinct values with their counts: on real
// data a crowded bin holds few distinct values (the whole kidney's 5.9 M
// values of one bin are 226 distinct). The plan needs only the histogram: the
// plain ranks' bins (q10, q90, the 30 % edge length and the median), the
// window of the MAD's order statistic (from the median's bin interval and the
// certified bracket of its MAD), the long-edge threshold's bins and the kept
// 30 % rank's bins. So the answers take two passes, or three when the
// median's bracket needs the exact median first (all lengths in one bin).

constexpr std::int64_t kHistogramBins = 1 << 20;
constexpr double kLogLo = -30.0;
constexpr double kLogHi = 30.0;
/// A bin with more values than this is collected as distinct values with
/// counts. One with more distinct values than this is not supported (a piece
/// of more than ~10^10 values of a continuous stream).
constexpr std::int64_t kCollectCap = 4'000'000;
constexpr std::int64_t kReadBlock = 1 << 20;

double clamp_log(double v) {
    if (!(v > kLogLo)) return kLogLo;
    const double hi = std::nextafter(kLogHi, kLogLo);
    return v < hi ? v : hi;
}

std::int64_t histogram_bin(double logv) {
    const double x = (clamp_log(logv) - kLogLo) / (kLogHi - kLogLo) *
                     static_cast<double>(kHistogramBins);
    const auto b = static_cast<std::int64_t>(x);
    return std::clamp<std::int64_t>(b, 0, kHistogramBins - 1);
}

double bin_log_lo(std::int64_t bin) {
    return kLogLo + (kLogHi - kLogLo) * static_cast<double>(bin) /
                    static_cast<double>(kHistogramBins);
}

double bin_log_hi(std::int64_t bin) {
    return kLogLo + (kLogHi - kLogLo) * static_cast<double>(bin + 1) /
                    static_cast<double>(kHistogramBins);
}

/// Walk every value of the phase-1 files, one chunk at a time:
///  - `on_distance(log10(max(d, 1e-30)), d)` for the k-th neighbour distances
///    of the core molecules;
///  - `on_edge(log10(max(v, 1e-30)), v)` for the length `v` of every canonical
///    edge in the piece's normalised units.
template <class DistSink, class EdgeSink>
void walk_chunk_values(const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
                       double section_factor,
                       DistSink&& on_distance, EdgeSink&& on_edge) {
    std::vector<double> buffer;
    std::vector<double> logs;
    std::vector<std::uint8_t> flags;
    for (const auto& chunk : chunks) {
        NbrFile file(chunk_nbr_path(dir, chunk.chunk_id));
        const NbrHeader& h = file.header();
        const double ratio = chunk.normalization_factor / section_factor;
        if (h.n_rows > 0) {
            file.read(h.core_offset, 0, h.n_rows, &flags);
            for (std::int64_t begin = 0; begin < h.n_rows; begin += kReadBlock) {
                const std::int64_t count = std::min(kReadBlock, h.n_rows - begin);
                file.read(h.distance_offset, begin, count, &buffer);
                // The logs on the pool, the sink's state in value order.
                logs.resize(static_cast<std::size_t>(count));
                parallel_for_static(0, count, [&](std::int64_t i) {
                    logs[static_cast<std::size_t>(i)] =
                        std::log10(std::max(buffer[static_cast<std::size_t>(i)], 1e-30));
                });
                for (std::int64_t i = 0; i < count; ++i) {
                    if (flags[static_cast<std::size_t>(begin + i)] == 0) continue;
                    on_distance(logs[static_cast<std::size_t>(i)],
                                buffer[static_cast<std::size_t>(i)]);
                }
            }
        }
        if (h.n_edges > 0) {
            file.read(h.counted_offset, 0, h.n_edges, &flags);
            for (std::int64_t begin = 0; begin < h.n_edges; begin += kReadBlock) {
                const std::int64_t count = std::min(kReadBlock, h.n_edges - begin);
                file.read(h.length_offset, begin, count, &buffer);
                logs.resize(static_cast<std::size_t>(count));
                parallel_for_static(0, count, [&](std::int64_t i) {
                    logs[static_cast<std::size_t>(i)] = std::log10(std::max(
                        buffer[static_cast<std::size_t>(i)] * ratio, 1e-30));
                });
                for (std::int64_t i = 0; i < count; ++i) {
                    if (flags[static_cast<std::size_t>(begin + i)] == 0) continue;
                    const double v = buffer[static_cast<std::size_t>(i)] * ratio;
                    on_edge(logs[static_cast<std::size_t>(i)], v);
                }
            }
        }
    }
}

// ============================================================================
// Phase 1
// ============================================================================

}  // namespace

std::vector<double> read_chunk_confidence(const std::string& dir, int chunk_id,
                                          std::int64_t n) {
    ScratchReader in(chunk_confidence_path(dir, chunk_id));
    in.prefix(ScratchKind::ChunkConfidence);
    if (in.bytes() != static_cast<std::int64_t>(sizeof(ScratchPrefix)) +
                          n * static_cast<std::int64_t>(sizeof(double))) {
        throw std::runtime_error("chunk fits: truncated confidence of chunk " +
                                 std::to_string(chunk_id));
    }
    return in.get_vector<double>(static_cast<std::size_t>(n), "confidence");
}

ChunkProcessingRows load_chunk_processing_rows(const ChunkStore& store,
                                               const std::string& dir, int chunk_id,
                                               bool processing_order) {
    ChunkProcessingRows rows;
    rows.data = store.load_chunk(chunk_id, &rows.core);
    const std::int64_t n = rows.data.n_molecules();
    rows.confidence = read_chunk_confidence(dir, chunk_id, n);
    if (!processing_order) return rows;
    const std::vector<NarrowMoleculeIndex> order =
        spatial_molecule_order<NarrowMoleculeIndex>(rows.data);
    if (!order.empty()) {
        permute_molecules(rows.data, order);
        permute_to_order(rows.core, order);
        permute_to_order(rows.confidence, order);
    }
    return rows;
}

ChunkProcessingRowOrder load_chunk_processing_row_order(const std::string& dir, int chunk_id,
                                                        std::int64_t expected_rows,
                                                        std::int64_t expected_core) {
    ChunkProcessingRowOrder out;
    NbrFile file(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = file.header();
    if (h.chunk_id != chunk_id) {
        throw std::runtime_error("chunk fits: '" + file.path() + "' belongs to chunk " +
                                 std::to_string(h.chunk_id) + ", not " + std::to_string(chunk_id));
    }
    if (h.n_rows != expected_rows || h.n_core != expected_core) {
        throw std::runtime_error("chunk fits: '" + file.path() + "' has " +
                                 std::to_string(h.n_rows) + " rows and " +
                                 std::to_string(h.n_core) + " core rows, expected " +
                                 std::to_string(expected_rows) + " and " +
                                 std::to_string(expected_core));
    }
    if (h.n_rows > 0) {
        file.read(h.core_offset, 0, h.n_rows, &out.core);
        file.read(h.row_offset, 0, h.n_rows, &out.store_row);
    }
    for (int row : out.store_row) {
        if (row < 0 || row >= h.n_rows) {
            throw std::runtime_error("chunk fits: '" + file.path() + "' has a bad store row");
        }
    }
    return out;
}

namespace {

/// The phase-1 arrays a one-chunk piece keeps for its noise fit: they are the
/// same values the `.nbr` file holds, so the fit needs no cache file.
struct Phase1Memory {
    std::vector<double> distances;
    std::vector<std::uint8_t> core;
    std::vector<std::int32_t> prior;
    std::vector<std::int32_t> src;
    std::vector<std::int32_t> dst;
    std::vector<double> lengths;
};

ChunkPhase1Info phase1_one(const std::string& dir, const ChunkStore& store, int chunk_id,
                           int nn_id, Phase1Memory* keep) {
    const auto t0 = clock_type::now();
    ChunkPhase1Info info;
    info.chunk_id = chunk_id;
    info.nn_id = nn_id;

    std::vector<std::uint8_t> core;
    MoleculeData data = store.load_chunk(chunk_id, &core);
    const std::int64_t n = data.n_molecules();
    if (n <= 0) {
        throw std::runtime_error("chunk fits: chunk " + std::to_string(chunk_id) + " has no rows");
    }
    if (data.input_row.empty()) {
        throw std::runtime_error("chunk fits: chunk " + std::to_string(chunk_id) +
                                 " has no input rows (the store must record them)");
    }
    if (n > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("chunk fits: chunk " + std::to_string(chunk_id) +
                                 " is too large for a phase-1 file");
    }
    for (const auto& chunk : store.meta().chunks) {
        if (chunk.id != chunk_id) continue;
        info.section = chunk.section;
        info.local_id = chunk.local_id;
    }
    info.rows = n;
    info.core_rows = count_ones(core);
    info.has_z = data.is_3d();

    // The monolith's processing order, so that a piece that fits one chunk
    // reproduces the monolith's confidence stage bitwise.
    std::vector<Idx> order = spatial_molecule_order<Idx>(data);
    if (!order.empty()) {
        permute_molecules(data, order);
        permute_to_order(core, order);
    }
    std::vector<std::int32_t> store_row(static_cast<std::size_t>(n));
    for (std::int64_t j = 0; j < n; ++j) {
        store_row[static_cast<std::size_t>(j)] =
            static_cast<std::int32_t>(order.empty() ? j : order[static_cast<std::size_t>(j)]);
    }

    // Today's confidence stage: the k-th neighbour distances and the
    // unfiltered graph. The graph's duplicate-point jitter draws from the
    // global RNG; phase 1 starts it from the process's initial seed, so a
    // chunk's graph is a function of the chunk's molecules only. A piece that
    // fits one chunk then gets exactly the monolith's graph, and the order the
    // chunks are processed in does not matter.
    Eigen::MatrixXd pos = data.position_matrix();
    std::vector<double> distances = knn_kth_distances<Idx>(pos, nn_id + 1, nn_id);
    reset_global_xoshiro_rng();
    double normalization_factor = 1.0;
    normalize_points_only(pos, &normalization_factor);
    const AdjacencyPreparation preparation = prepare_adjacency(pos);
    AdjacencyResult<Idx> edges = adjacency_list_normalized<Idx>(
        pos, preparation, /*filter=*/false, normalization_factor);
    info.jittered_points = static_cast<int>(preparation.duplicates.size());

    // The exact bounding box of the chunk: the union over the chunks is the
    // piece's, which fixes the normalisation factor of the piece's quantiles.
    {
        const auto [x0, x1] = std::minmax_element(data.x.begin(), data.x.end());
        const auto [y0, y1] = std::minmax_element(data.y.begin(), data.y.end());
        info.box = BBox{*x0, *y0, *x1, *y1};
        if (info.has_z) {
            const auto [z0, z1] = std::minmax_element(data.z.begin(), data.z.end());
            info.z_min = *z0;
            info.z_max = *z1;
        }
    }
    info.normalization_factor = edges.normalization_factor;

    // The canonical edges: an edge is counted by the chunk that owns its
    // smaller input row, so every edge of the piece is counted exactly once
    // and an edge between two chunks is not counted twice.
    const std::int64_t n_edges = static_cast<std::int64_t>(edges.edge_src.size());
    std::vector<std::uint8_t> counted(static_cast<std::size_t>(n_edges), 0);
    std::int64_t n_counted = 0;
    for (std::int64_t e = 0; e < n_edges; ++e) {
        const std::size_t lo = static_cast<std::size_t>(edges.edge_src[static_cast<std::size_t>(e)]);
        const std::size_t hi = static_cast<std::size_t>(edges.edge_dst[static_cast<std::size_t>(e)]);
        const bool smaller_is_lo = data.input_row[lo] <= data.input_row[hi];
        if (core[smaller_is_lo ? lo : hi]) {
            counted[static_cast<std::size_t>(e)] = 1;
            ++n_counted;
        }
    }
    info.edges = n_edges;
    info.counted_edges = n_counted;

    // The prior labels (for the confidence floor) and the core molecules'
    // per-label counts (for the piece's prior-aware n_cells_init).
    std::vector<std::int32_t> prior(static_cast<std::size_t>(n), 0);
    if (!data.prior_segmentation.empty()) {
        int max_label = 0;
        for (int label : data.prior_segmentation) max_label = std::max(max_label, label);
        info.prior_counts.assign(static_cast<std::size_t>(max_label) + 1, 0);
        for (std::int64_t i = 0; i < n; ++i) {
            const int label = data.prior_segmentation[static_cast<std::size_t>(i)];
            prior[static_cast<std::size_t>(i)] = label;
            if (core[static_cast<std::size_t>(i)] && label >= 0) {
                ++info.prior_counts[static_cast<std::size_t>(label)];
            }
        }
    }

    // The file: prefix, POD header, then the sections.
    NbrHeader header;
    header.chunk_id = chunk_id;
    header.n_rows = n;
    header.n_core = info.core_rows;
    header.n_edges = n_edges;
    header.normalization_factor = info.normalization_factor;
    header.distance_offset = kNbrHeaderBytes;
    header.core_offset = header.distance_offset + n * static_cast<std::int64_t>(sizeof(double));
    header.prior_offset = header.core_offset + n * static_cast<std::int64_t>(sizeof(std::uint8_t));
    header.src_offset = header.prior_offset + n * static_cast<std::int64_t>(sizeof(std::int32_t));
    header.dst_offset = header.src_offset + n_edges * static_cast<std::int64_t>(sizeof(std::int32_t));
    header.length_offset = header.dst_offset + n_edges * static_cast<std::int64_t>(sizeof(std::int32_t));
    header.counted_offset = header.length_offset + n_edges * static_cast<std::int64_t>(sizeof(double));
    header.row_offset = header.counted_offset + n_edges * static_cast<std::int64_t>(sizeof(std::uint8_t));

    const std::string path = chunk_nbr_path(dir, chunk_id);
    ScratchWriter out(path, std::size_t{1} << 20);
    out.header(ScratchKind::ChunkNbr, header);
    out.write(distances.data(), static_cast<std::size_t>(n * sizeof(double)));
    out.write(core.data(), static_cast<std::size_t>(n));
    out.write(prior.data(), static_cast<std::size_t>(n * sizeof(std::int32_t)));
    out.write(edges.edge_src.data(), static_cast<std::size_t>(n_edges * sizeof(std::int32_t)));
    out.write(edges.edge_dst.data(), static_cast<std::size_t>(n_edges * sizeof(std::int32_t)));
    out.write(edges.edge_dists.data(), static_cast<std::size_t>(n_edges * sizeof(double)));
    out.write(counted.data(), static_cast<std::size_t>(n_edges));
    out.write(store_row.data(), static_cast<std::size_t>(n * sizeof(std::int32_t)));
    out.set_expected_bytes(header.row_offset + n * static_cast<std::int64_t>(sizeof(std::int32_t)));
    out.commit();
    info.nbr_digest = out.digest();

    // The filtered fit graph depends on this chunk's unfiltered edges and on
    // the quantiles, and the noise fit's cache on its distances and edges;
    // phase 1 invalidates both with the edge list.
    std::error_code ec;
    fs::remove(chunk_mrf_fit_graph_path(dir, chunk_id), ec);
    fs::remove(chunk_noise_cache_path(dir, chunk_id), ec);

    if (keep != nullptr) {
        keep->distances = std::move(distances);
        keep->core = std::move(core);
        keep->prior = std::move(prior);
        keep->src = std::move(edges.edge_src);
        keep->dst = std::move(edges.edge_dst);
        keep->lengths = std::move(edges.edge_dists);
    }

    info.seconds = seconds_since(t0);
    return info;
}

// ============================================================================
// The noise fit's graph and distance cache (`chunk-<id>.nzg`)
// ============================================================================
//
// The noise EM reads the same distances, core flags, prior floor and
// unfiltered graph on every iteration. Phase 1's `.nbr` holds them next to the
// sections only the MRF fit needs (the store row) and stores every edge twice
// as (src, dst, length), so reading it per iteration costs ~69 B/row. This
// cache holds what the sweep reads: the distances as a per-chunk dictionary of
// their exact values, the core and prior flags as bitmaps, and the unfiltered
// graph as the compact image (see the encoded adjacency section above). It is
// written once when the noise fit starts (after the isolated molecules' exact
// distances have been patched into the `.nbr`), and the fit then reads only
// this file - or holds it resident, in which case the E-step's loop does no
// I/O at all: ~28 B/row, read in one pass.

constexpr std::int64_t kNoiseFitCacheHasPrior = 1;

/// The `.nzg` header: one POD block after the scratch prefix. The distances
/// are a dictionary plus per-row indices; the graph is the compact image.
struct NoiseFitCacheHeader {
    std::int64_t chunk_id = 0;
    std::int64_t flags = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;
    std::int64_t n_core = 0;
    double min_edge_length = 0.0;
    double prior_floor = 0.0;
    std::int64_t n_distances = 0;
    std::int64_t distance_index_bytes = 2;
    std::int64_t distance_table_offset = 0;
    std::int64_t distance_index_offset = 0;
    std::int64_t prior_offset = 0;
    std::int64_t file_bytes = 0;
    std::int64_t image_bytes = 0;
    EncodedGraphHeader graph;
};
static_assert(std::is_trivially_copyable_v<NoiseFitCacheHeader>,
              "the .nzg header is a POD block");
static_assert(sizeof(NoiseFitCacheHeader) == 30 * 8, "the .nzg header has no padding");
constexpr std::int64_t kNoiseFitCacheHeaderBytes =
    sizeof(ScratchPrefix) + sizeof(NoiseFitCacheHeader);

/// The bytes a chunk's `.nzg` cache takes in memory when the fit keeps it
/// resident: the distances, the core flags, the prior floor and the graph
/// image.
std::int64_t noise_fit_cache_resident_bytes(const NoiseFitCacheHeader& h, bool has_prior) {
    std::int64_t bytes = h.n_rows * static_cast<std::int64_t>(sizeof(double)) + h.n_rows;
    if (has_prior) bytes += h.n_rows * static_cast<std::int64_t>(sizeof(double));
    return bytes + h.image_bytes;
}

/// Read the header from an open stream (the reader opens the file once).
bool read_noise_fit_cache_header(std::ifstream& in, NoiseFitCacheHeader* out) {
    try {
        read_scratch_prefix(in, ScratchKind::ChunkNoiseCache, "<noise cache>");
    } catch (const std::exception&) {
        return false;
    }
    NoiseFitCacheHeader h{};
    in.read(reinterpret_cast<char*>(&h), static_cast<std::streamsize>(sizeof(h)));
    if (!in) return false;
    const bool prior_flag = (h.flags & kNoiseFitCacheHasPrior) != 0;
    if (h.n_rows < 0 || h.n_rows > std::numeric_limits<std::int32_t>::max() ||
        h.n_edges < 0 || h.n_core < 0 || h.n_core > h.n_rows || h.n_distances < 0 ||
        h.distance_index_bytes < 2 || h.distance_index_bytes > 4 ||
        h.graph.weight_index_bytes < 2 || h.graph.weight_index_bytes > 4 ||
        (h.flags & ~static_cast<std::int64_t>(kNoiseFitCacheHasPrior)) != 0 ||
        h.distance_table_offset != kNoiseFitCacheHeaderBytes ||
        h.distance_index_offset !=
            h.distance_table_offset + h.n_distances * static_cast<std::int64_t>(sizeof(double)) ||
        h.prior_offset != h.distance_index_offset + h.n_rows * h.distance_index_bytes ||
        h.graph.core_offset != h.prior_offset + (prior_flag ? (h.n_rows + 7) / 8 : 0) ||
        h.graph.core_bytes != (h.n_rows + 7) / 8 ||
        !graph_sections_are_consistent(h.graph) ||
        h.graph.end_offset != h.file_bytes || h.image_bytes <= 0)
        return false;
    *out = h;
    return true;
}

/// Read a header, or return false when the file is absent or not ours.
bool read_noise_fit_cache_header(const std::string& path, NoiseFitCacheHeader* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    return read_noise_fit_cache_header(in, out);
}

/// Write `chunk-<id>.nzg` from the chunk's `.nbr`. Phase 1 removed the caches
/// of every chunk it rewrote, so this always writes.
void write_noise_fit_cache(const std::string& dir, const ChunkPhase1Info& info,
                           double min_edge_length, bool has_prior,
                           double prior_confidence) {
    const std::string path = chunk_noise_cache_path(dir, info.chunk_id);

    const std::int64_t n_rows = info.rows;
    if (n_rows > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error("chunk fits: a chunk of " + std::to_string(n_rows) +
                                 " rows does not fit the 32-bit noise graph cache");
    NbrFile file(chunk_nbr_path(dir, info.chunk_id));
    const NbrHeader& h = file.header();
    if (h.n_rows != n_rows)
        throw std::runtime_error("chunk fits: '" + file.path() + "' has " +
                                 std::to_string(h.n_rows) + " rows, expected " +
                                 std::to_string(n_rows));

    NoiseFitCacheHeader header;
    header.chunk_id = info.chunk_id;
    header.flags = has_prior ? kNoiseFitCacheHasPrior : 0;
    header.n_rows = n_rows;
    header.n_edges = h.n_edges;
    header.min_edge_length = min_edge_length;
    header.prior_floor = prior_confidence * prior_confidence;

    std::vector<double> distances;
    file.read(h.distance_offset, 0, n_rows, &distances);
    std::vector<std::uint8_t> core;
    file.read(h.core_offset, 0, n_rows, &core);
    header.n_core = count_ones(core);
    std::vector<std::uint8_t> prior_mask;
    if (has_prior) {
        std::vector<std::int32_t> prior;
        file.read(h.prior_offset, 0, n_rows, &prior);
        prior_mask.resize(static_cast<std::size_t>(n_rows));
        for (std::int64_t i = 0; i < n_rows; ++i) {
            prior_mask[static_cast<std::size_t>(i)] =
                prior[static_cast<std::size_t>(i)] > 0 ? 1 : 0;
        }
    }
    std::vector<std::int32_t> src, dst;
    file.read(h.src_offset, 0, h.n_edges, &src);
    file.read(h.dst_offset, 0, h.n_edges, &dst);
    std::vector<double> lengths;
    file.read(h.length_offset, 0, h.n_edges, &lengths);

    for (std::int64_t e = 0; e < h.n_edges; ++e) {
        const std::int32_t lo = src[static_cast<std::size_t>(e)];
        const std::int32_t hi = dst[static_cast<std::size_t>(e)];
        if (lo < 0 || hi <= lo || hi >= n_rows)
            throw std::runtime_error("chunk fits: '" + file.path() +
                                     "' has an edge that is not an upper-triangle row pair");
        if (e > 0 && !(src[static_cast<std::size_t>(e) - 1] < lo ||
                       (src[static_cast<std::size_t>(e) - 1] == lo &&
                        dst[static_cast<std::size_t>(e) - 1] < hi))) {
            throw std::runtime_error("chunk fits: '" + file.path() +
                                     "' has unsorted edges");
        }
        double& weight = lengths[static_cast<std::size_t>(e)];
        weight = edge_weight_from_length(weight, min_edge_length);
    }

    DoubleDictionary dist_dictionary{false};
    for (std::int64_t i = 0; i < n_rows; ++i)
        dist_dictionary.collect(distances[static_cast<std::size_t>(i)]);
    dist_dictionary.finish();
    header.n_distances = dist_dictionary.size();
    header.distance_index_bytes = dist_dictionary.index_bytes();
    std::vector<std::uint8_t> dist_indices(
        static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(header.distance_index_bytes));
    for (std::int64_t i = 0; i < n_rows; ++i) {
        std::uint8_t* at = dist_indices.data() + static_cast<std::size_t>(i) *
            static_cast<std::size_t>(header.distance_index_bytes);
        put_le_bytes(at, static_cast<std::int32_t>(header.distance_index_bytes),
                     static_cast<std::uint64_t>(
                         dist_dictionary.index_of(distances[static_cast<std::size_t>(i)])));
    }

    const GraphImage image =
        build_graph_image(n_rows, src.data(), dst.data(), lengths.data(), h.n_edges);

    header.distance_table_offset = kNoiseFitCacheHeaderBytes;
    header.distance_index_offset =
        header.distance_table_offset + header.n_distances * static_cast<std::int64_t>(sizeof(double));
    header.prior_offset =
        header.distance_index_offset + n_rows * header.distance_index_bytes;
    const std::int64_t prior_bytes = has_prior ? (n_rows + 7) / 8 : 0;
    header.graph.core_offset = header.prior_offset + prior_bytes;
    layout_graph_image(header.graph.core_offset, n_rows, core, image, &header.graph);
    header.image_bytes = graph_image_bytes(header.graph);
    header.file_bytes = header.graph.end_offset;

    ScratchWriter out(path, std::size_t{1} << 20);
    out.header(ScratchKind::ChunkNoiseCache, header);
    out.set_expected_bytes(header.file_bytes);
    const std::vector<double> dist_table = dist_dictionary.values();
    out.write(dist_table.data(), dist_table.size() * sizeof(double));
    out.write(dist_indices.data(), dist_indices.size());
    if (has_prior) {
        std::vector<std::uint8_t> bitmap(static_cast<std::size_t>(prior_bytes), 0);
        for (std::int64_t i = 0; i < n_rows; ++i) {
            if (prior_mask[static_cast<std::size_t>(i)])
                bitmap[static_cast<std::size_t>(i >> 3)] |= static_cast<std::uint8_t>(1u << (i & 7));
        }
        out.write(bitmap.data(), bitmap.size());
    }
    write_graph_image_body(out, n_rows, core, image, header.graph);
    out.commit();
}

/// Read `chunk-<id>.nzg` into reusable buffers: the distances (through their
/// dictionary), the core flags, the prior mask, the confidence floor the prior
/// gives every row, and the graph (the stored compact image). The vectors only
/// grow, so a streamed read of the same chunk neither allocates nor zero-fills
/// them again.
NoiseFitCacheHeader read_noise_fit_cache_into(const std::string& dir, int chunk_id,
                                              std::int64_t n_rows, double min_edge_length,
                                              bool has_prior, double prior_confidence,
                                              bool with_graph, NoiseLoadBuffers* out) {
    const std::string path = chunk_noise_cache_path(dir, chunk_id);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
    NoiseFitCacheHeader header;
    if (!read_noise_fit_cache_header(in, &header) || header.chunk_id != chunk_id ||
        header.n_rows != n_rows ||
        header.flags != (has_prior ? kNoiseFitCacheHasPrior : 0) ||
        !same_double(header.min_edge_length, min_edge_length) ||
        !same_double(header.prior_floor, prior_confidence * prior_confidence)) {
        throw std::runtime_error("chunk fits: '" + path + "' does not match the noise fit");
    }
    auto read_section = [&](std::int64_t offset, std::size_t bytes, void* dst) {
        in.clear();
        in.seekg(offset);
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (!in) throw std::runtime_error("chunk fits: truncated noise graph cache '" + path + "'");
    };
    const std::size_t rows = static_cast<std::size_t>(header.n_rows);
    // The distances: the dictionary's table, then the indices through it.
    std::vector<double>& distance_table = out->read_table;
    distance_table.resize(static_cast<std::size_t>(header.n_distances));
    read_section(header.distance_table_offset, distance_table.size() * sizeof(double),
                 distance_table.data());
    std::vector<std::uint8_t>& indices = out->read_bytes;
    indices.resize(rows * static_cast<std::size_t>(header.distance_index_bytes));
    read_section(header.distance_index_offset, indices.size(), indices.data());
    out->distances.resize(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        const std::uint8_t* at = indices.data() +
            i * static_cast<std::size_t>(header.distance_index_bytes);
        const std::uint64_t index = read_le_bytes(at, header.distance_index_bytes);
        if (index >= distance_table.size())
            throw std::runtime_error("chunk fits: '" + path + "' has a bad distance index");
        out->distances[i] = distance_table[static_cast<std::size_t>(index)];
    }
    // The graph: the stored compact image, and the core flags out of its
    // bitmap. The per-row counts are this read's own buffers: they are not
    // held while the sweep runs, so the streamed working set is the image.
    read_graph_image(in, path, header.graph, &out->core, with_graph ? &out->graph : nullptr,
                     &out->read_bytes, &out->read_table);
    if (has_prior) {
        std::vector<std::uint8_t>& bitmap = out->read_bytes;
        bitmap.resize((rows + 7) / 8);
        read_section(header.prior_offset, bitmap.size(), bitmap.data());
        out->min_confidence.resize(rows);
        const double floor = header.prior_floor;
        for (std::size_t i = 0; i < rows; ++i) {
            const std::uint8_t bit =
                static_cast<std::uint8_t>((bitmap[i >> 3] >> (i & 7)) & 1u);
            out->min_confidence[i] = bit ? floor : 0.0;
        }
    }
    return header;
}

// ============================================================================
// The chunk's noise-fit block: one chunk loaded per E-step
// ============================================================================

class ChunkNoiseBlock : public NoiseFitBlock {
public:
    /// A `resident` block reads its cache once and keeps it across the fit's
    /// iterations; a streamed one reads it into the fit's load buffers on every
    /// load().
    ChunkNoiseBlock(std::string dir, int chunk_id, std::int64_t n, double min_edge_length,
                    bool has_prior, double prior_confidence, bool resident)
        : dir_(std::move(dir)), chunk_id_(chunk_id), n_(n),
          min_edge_length_(min_edge_length), has_prior_(has_prior),
          prior_confidence_(prior_confidence), resident_(resident) {
        if (resident_) {
            read(&own_, /*with_graph=*/true);
            // The read's decode scratch does not stay outside the residency
            // budget.
            std::vector<std::uint8_t>().swap(own_.read_bytes);
            std::vector<double>().swap(own_.read_table);
        }
    }

    std::int64_t n_molecules() const override { return n_; }

    void load(NoiseLoadBuffers* buffers, bool with_graph) override {
        if (resident_) {
            data_ = &own_;
        } else {
            data_ = buffers;
            read(data_, with_graph);
        }
        if (static_cast<std::int64_t>(data_->distances.size()) < n_ ||
            (has_prior_ && static_cast<std::int64_t>(data_->min_confidence.size()) < n_)) {
            throw std::runtime_error("chunk fits: the noise graph cache of chunk " +
                                     std::to_string(chunk_id_) + " has the wrong size");
        }
        // The graph adopts the arrays and release() hands them back, so neither
        // mode copies the image or allocates per iteration.
        graph_ = with_graph && data_->has_compact_graph()
            ? MoleculeGraph::from_arrays(std::move(data_->graph))
            : MoleculeGraph();
    }

    void release() override {
        // Hand the adopted arrays back; a load that did not adopt them (the
        // graph-less init of a resident block) must keep the ones it holds.
        if (graph_.n_molecules() > 0) data_->graph = graph_.take_arrays();
        graph_ = MoleculeGraph();
    }

    std::int64_t load_bytes() const override { return resident_ ? 0 : file_bytes_; }
    bool resident() const override { return resident_; }

    const std::vector<double>& distances() const override { return data_->distances; }
    const MoleculeGraph& graph() const override { return graph_; }
    const std::vector<double>* min_confidence() const override {
        return has_prior_ ? &data_->min_confidence : nullptr;
    }
    const std::vector<std::uint8_t>* core() const override {
        return all_core_ ? nullptr : &data_->core;
    }
    std::vector<std::string> prefetch_paths() const override {
        if (resident_) return {};
        return {chunk_noise_cache_path(dir_, chunk_id_)};
    }

private:
    void read(NoiseLoadBuffers* into, bool with_graph) {
        const NoiseFitCacheHeader h = read_noise_fit_cache_into(
            dir_, chunk_id_, n_, min_edge_length_, has_prior_, prior_confidence_, with_graph, into);
        all_core_ = h.n_core == n_;
        file_bytes_ = h.file_bytes;
    }

    std::string dir_;
    int chunk_id_ = 0;
    std::int64_t n_ = 0;
    double min_edge_length_ = 0.0;
    bool has_prior_ = false;
    double prior_confidence_ = 0.0;
    bool resident_ = false;
    NoiseLoadBuffers own_;               ///< a resident block's cache
    NoiseLoadBuffers* data_ = nullptr;   ///< the arrays in use: own_ or the fit's buffers
    bool all_core_ = true;
    std::int64_t file_bytes_ = 0;
    MoleculeGraph graph_;
};
// ============================================================================
// The final confidence of a chunk (`chunk-<id>.conf`, store row order)
// ============================================================================

std::uint64_t write_chunk_confidence(const std::string& dir, int chunk_id,
                                     const NoiseParams& params, bool has_prior,
                                     double prior_confidence) {
    NbrFile file(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = file.header();
    std::vector<double> distances;
    file.read(h.distance_offset, 0, h.n_rows, &distances);
    std::vector<std::int32_t> prior, store_row;
    file.read(h.prior_offset, 0, h.n_rows, &prior);
    file.read(h.row_offset, 0, h.n_rows, &store_row);
    std::vector<double> min_confidence;
    const std::vector<double>* floor = nullptr;
    if (has_prior) {
        const double pc2 = prior_confidence * prior_confidence;
        min_confidence.resize(static_cast<std::size_t>(h.n_rows));
        for (std::int64_t i = 0; i < h.n_rows; ++i) {
            min_confidence[static_cast<std::size_t>(i)] =
                prior[static_cast<std::size_t>(i)] > 0 ? pc2 : 0.0;
        }
        floor = &min_confidence;
    }
    const std::vector<double> probs = noise_posterior(distances, params, floor);
    std::vector<double> confidence(static_cast<std::size_t>(h.n_rows));
    for (std::int64_t i = 0; i < h.n_rows; ++i) {
        const std::int64_t row = store_row[static_cast<std::size_t>(i)];
        if (row < 0 || row >= h.n_rows) {
            throw std::runtime_error("chunk fits: '" + file.path() + "' has a bad store row");
        }
        confidence[static_cast<std::size_t>(row)] = probs[static_cast<std::size_t>(i)];
    }
    const std::string path = chunk_confidence_path(dir, chunk_id);
    ScratchWriter out(path, std::size_t{1} << 20);
    out.prefix(ScratchKind::ChunkConfidence);
    out.put_vector(confidence);
    out.set_expected_bytes(static_cast<std::int64_t>(sizeof(ScratchPrefix)) +
                           static_cast<std::int64_t>(confidence.size() * sizeof(double)));
    out.commit();
    return out.digest();
}

// ============================================================================
// Piece inputs and helpers
// ============================================================================

struct SectionInputs {
    std::vector<std::string> gene_names;
    std::vector<std::int64_t> gene_counts;
    double scale = -1.0;
    bool has_prior = false;
};

SectionInputs section_inputs(const ChunkStore& store, int section) {
    SectionInputs inputs;
    for (const auto& c : store.meta().sections) {
        if (c.id != section) continue;
        inputs.gene_names = c.gene_names;
        inputs.gene_counts = c.gene_counts;
        inputs.scale = c.scale;
    }
    inputs.has_prior = (store.meta().flags & kChunkHasPrior) != 0;
    if (inputs.gene_names.empty()) {
        throw std::runtime_error("chunk fits: the store has no section " +
                                 std::to_string(section));
    }
    return inputs;
}

std::vector<int> section_chunks(const ChunkStore& store, int section) {
    std::vector<int> ids;
    for (const auto& c : store.meta().chunks) {
        if (c.section == section) ids.push_back(c.id);
    }
    if (ids.empty()) {
        throw std::runtime_error("chunk fits: the store has no chunk of section " +
                                 std::to_string(section));
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

}  // namespace

namespace {

/// The residency of one EM loop across its iterations: the fill rule of
/// chunks.h (budget = limit - reserve - retained baseline - W x largest chunk, probabilities
/// first, then whole chunks). A run without a --memory-limit fills half of the
/// machine's available memory (2 GiB when it is unknown).
/// `probabilities_mode` / `chunks_mode` force a class: 1 memory, 0 files, -1
/// the decision of the fill rule.
ChunkEmLoopResidency em_residency(double stream_bytes_per_row,
                                  std::int64_t memory_limit_bytes,
                                  std::int64_t largest_rows, std::int64_t total_rows,
                                  const std::vector<std::int64_t>& chunk_probability_bytes,
                                  const std::vector<std::int64_t>& chunk_resident_bytes,
                                  const std::vector<std::int64_t>& chunk_stream_bytes,
                                  int probabilities_mode, int chunks_mode) {
    std::int64_t limit = memory_limit_bytes;
    if (limit <= 0) {
        const MemoryBudget budget = query_memory_budget();
        limit = budget.known
            ? static_cast<std::int64_t>(0.5 * budget.available_bytes)
            : (std::int64_t{2} << 30);
    }
    const std::int64_t retained =
        chunk_probability_bytes.size() > 1 ? chunk_em_retained_bytes(total_rows) : 0;
    limit = std::max<std::int64_t>(0, limit - retained);
    return plan_chunk_em_residency(limit, stream_bytes_per_row, largest_rows,
                                   chunk_probability_bytes, chunk_resident_bytes,
                                   chunk_stream_bytes, probabilities_mode, chunks_mode);
}

std::vector<std::int64_t> sum_prior_counts(const std::vector<ChunkPhase1Info>& phase1) {
    std::size_t size = 1;
    for (const auto& c : phase1) size = std::max(size, c.prior_counts.size());
    std::vector<std::int64_t> counts(size, 0);
    for (const auto& c : phase1) {
        for (std::size_t label = 0; label < c.prior_counts.size(); ++label) {
            counts[label] += c.prior_counts[label];
        }
    }
    return counts;
}

// ============================================================================
// The synchronous MRF cluster-profile fit over the chunks
// ============================================================================

// ---------------------------------------------------------------------------
// The MRF fit's input (`chunk-<id>.mrf`): the gene id and the confidence of
// every row, in the chunk's processing order
// ---------------------------------------------------------------------------
//
// The fit reads this once per chunk and iteration - or holds it resident.
// The columns are stored in their exact domain encodings (the encoding itself
// is in the comment above):
//
//   scratch prefix and header (88 B), the genes (2 B per row while the panel
//   numbers them below 65536, else 4 B), the confidence indices (2-4 B per
//   row) and the chunk's confidence table (8 B per distinct confidence).
//
// The confidence takes 42-54 thousand distinct values on a 6.3 M-row chunk of
// the 25.1 M crop (the coordinates are exact float32 values, so every derived
// double takes few values), hence 2-byte indices while a chunk has at most
// 65536 of them. The table is exact: it holds the value's bit pattern, so the
// double the reader rebuilds is bit for bit the one the writer had. That is
// 4.06 B/row instead of 12.

/// The per-row inputs of the MRF fit, in the chunk's processing order: the
/// gene id and the confidence phase 1/fit gave the molecule. The graph and the
/// core flags come from `.mrfg`; the prior labels and the store-row map from
/// `.nbr`.
struct MrfInput {
    std::int64_t n_rows = 0;
    std::vector<std::int32_t> genes;
    std::vector<double> confidence;
    /// The reader's block buffer: a two-byte column and the indices are
    /// decoded into the vectors above block by block, so a streamed read
    /// neither allocates per chunk and iteration nor copies the whole file.
    std::vector<std::uint8_t> read_block;
};

/// The `.mrf` header: one POD block after the scratch prefix; the encoded
/// columns follow.
struct MrfInputHeader {
    std::int64_t chunk_id = 0;
    std::int64_t gene_bytes = 4;              ///< 2 while the panel fits, else 4
    std::int64_t confidence_index_bytes = 0;  ///< 2, 3 or 4
    std::int64_t n_rows = 0;
    std::int64_t n_confidence = 0;  ///< the distinct confidences in the table
    std::int64_t gene_offset = 0;
    std::int64_t confidence_offset = 0;
    std::int64_t confidence_table_offset = 0;
    std::int64_t file_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MrfInputHeader>, "the .mrf header is a POD block");
static_assert(sizeof(MrfInputHeader) == 9 * 8, "the .mrf header has no padding");
constexpr std::int64_t kMrfInputHeaderBytes = sizeof(ScratchPrefix) + sizeof(MrfInputHeader);

MrfInputHeader read_mrf_input_header(std::ifstream& in, const std::string& path) {
    read_scratch_prefix(in, ScratchKind::ChunkMrfInput, path);
    MrfInputHeader h{};
    in.read(reinterpret_cast<char*>(&h), static_cast<std::streamsize>(sizeof(h)));
    if (!in) throw std::runtime_error("chunk fits: '" + path + "' is truncated");
    const bool gene_width_ok = h.gene_bytes == 2 || h.gene_bytes == 4;
    const bool index_width_ok = h.confidence_index_bytes >= 2 &&
        h.confidence_index_bytes <= 4;
    if (h.chunk_id <= 0 || h.n_rows < 0 || h.n_confidence < 0 ||
        !gene_width_ok || !index_width_ok ||
        h.gene_offset != kMrfInputHeaderBytes ||
        h.confidence_offset != h.gene_offset + h.n_rows * h.gene_bytes ||
        h.confidence_table_offset !=
            h.confidence_offset + h.n_rows * h.confidence_index_bytes ||
        h.file_bytes != h.confidence_table_offset +
                             h.n_confidence * static_cast<std::int64_t>(sizeof(double))) {
        throw std::runtime_error("chunk fits: '" + path + "' has an invalid header");
    }
    return h;
}

/// The bytes the input takes in memory once read: the gene ids (int32, the
/// E-step's and the gene-pair start's form) and the confidences (double).
std::int64_t mrf_input_bytes(std::int64_t n_rows) {
    return n_rows * (static_cast<std::int64_t>(sizeof(std::int32_t)) +
                     static_cast<std::int64_t>(sizeof(double)));
}

/// The bytes a written `chunk-<id>.mrf` takes: the gene column at its width,
/// the indices at theirs and the table.
std::int64_t mrf_input_file_bytes(std::int64_t n_rows, std::int32_t gene_bytes,
                                  std::int32_t index_bytes, std::int64_t n_confidence) {
    return kMrfInputHeaderBytes + n_rows * gene_bytes + n_rows * index_bytes +
           n_confidence * static_cast<std::int64_t>(sizeof(double));
}

void write_mrf_input(const std::string& dir, int chunk_id) {
    NbrFile nbr(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = nbr.header();
    std::vector<std::int32_t> store_row;
    nbr.read(h.row_offset, 0, h.n_rows, &store_row);

    ChunkStore store(dir);
    const MoleculeData data = store.load_chunk(chunk_id);
    if (data.n_molecules() != h.n_rows)
        throw std::runtime_error("chunk fits: the store row count of chunk " +
                                 std::to_string(chunk_id) + " does not match its .nbr file");
    std::vector<double> confidence;
    {
        const std::string conf_path = chunk_confidence_path(dir, chunk_id);
        std::ifstream conf_in(conf_path, std::ios::binary);
        if (!conf_in)
            throw std::runtime_error("chunk fits: the confidence of chunk " +
                                     std::to_string(chunk_id) + " is not written yet");
        read_scratch_prefix(conf_in, ScratchKind::ChunkConfidence, conf_path);
        confidence.resize(static_cast<std::size_t>(h.n_rows));
        conf_in.read(reinterpret_cast<char*>(confidence.data()),
                     static_cast<std::streamsize>(confidence.size() * sizeof(double)));
        if (!conf_in)
            throw std::runtime_error("chunk fits: truncated confidence of chunk " +
                                     std::to_string(chunk_id));
    }

    const std::size_t rows = static_cast<std::size_t>(h.n_rows);
    std::vector<std::int32_t> genes(rows);
    std::vector<double> ordered(rows);
    for (std::int64_t j = 0; j < h.n_rows; ++j) {
        const std::int64_t row = store_row[static_cast<std::size_t>(j)];
        if (row < 0 || row >= h.n_rows)
            throw std::runtime_error("chunk fits: a bad store row in chunk " +
                                     std::to_string(chunk_id));
        genes[static_cast<std::size_t>(j)] = data.gene[static_cast<std::size_t>(row)];
        ordered[static_cast<std::size_t>(j)] = confidence[static_cast<std::size_t>(row)];
    }

    // The genes: a 1-based id, 0 for a molecule without an assigned gene.
    const bool wide_genes =
        std::any_of(genes.begin(), genes.end(), [](std::int32_t g) { return g > 65535; });
    const std::int32_t gene_bytes = wide_genes ? 4 : 2;

    // The confidence table: the distinct bit patterns, sorted, so the table's
    // doubles are exactly the file's values (a -0.0 or a NaN stays distinct
    // from its neighbours and round-trips).
    DoubleDictionary confidence_table{false};
    for (std::size_t i = 0; i < rows; ++i) confidence_table.collect(ordered[i]);
    confidence_table.finish();
    const std::int32_t index_bytes = confidence_table.index_bytes();

    std::vector<std::uint8_t> indices(rows * static_cast<std::size_t>(index_bytes));
    for (std::size_t i = 0; i < rows; ++i) {
        std::uint8_t* out = indices.data() + i * static_cast<std::size_t>(index_bytes);
        put_le_bytes(out, index_bytes,
                     static_cast<std::uint64_t>(confidence_table.index_of(ordered[i])));
    }

    MrfInputHeader header;
    header.chunk_id = chunk_id;
    header.gene_bytes = gene_bytes;
    header.confidence_index_bytes = index_bytes;
    header.n_rows = h.n_rows;
    header.n_confidence = confidence_table.size();
    header.gene_offset = kMrfInputHeaderBytes;
    header.confidence_offset =
        header.gene_offset + h.n_rows * static_cast<std::int64_t>(gene_bytes);
    header.confidence_table_offset =
        header.confidence_offset + h.n_rows * static_cast<std::int64_t>(index_bytes);
    header.file_bytes = mrf_input_file_bytes(h.n_rows, gene_bytes, index_bytes,
                                             header.n_confidence);

    const std::string path = chunk_mrf_input_path(dir, chunk_id);
    ScratchWriter out(path, std::size_t{1} << 20);
    out.header(ScratchKind::ChunkMrfInput, header);
    out.set_expected_bytes(header.file_bytes);
    if (gene_bytes == 2) {
        std::vector<std::uint16_t> narrow(rows);
        for (std::size_t i = 0; i < rows; ++i)
            narrow[i] = static_cast<std::uint16_t>(genes[i]);
        out.put_vector(narrow);
    } else {
        out.put_vector(genes);
    }
    out.put_vector(indices);
    const std::vector<double> table = confidence_table.values();
    out.put_vector(table);
    out.commit();
}

/// Read one chunk's input into `input`, which a streamed fit keeps across the
/// chunks and iterations: the vectors only grow, so the read of a chunk that
/// is no larger than an earlier one allocates nothing and zero-fills nothing.
/// The encoded columns are decoded block by block into the E-step's form.
void read_mrf_input_into(const std::string& dir, int chunk_id, std::int64_t n_rows,
                         MrfInput* input) {
    const std::string path = chunk_mrf_input_path(dir, chunk_id);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
    const MrfInputHeader h = read_mrf_input_header(in, path);
    if (h.chunk_id != chunk_id || h.n_rows != n_rows)
        throw std::runtime_error("chunk fits: '" + path + "' does not match the chunk");
    const std::size_t rows = static_cast<std::size_t>(n_rows);
    if (input->genes.size() < rows) input->genes.resize(rows);
    if (input->confidence.size() < rows) input->confidence.resize(rows);
    const std::size_t block_bytes = std::size_t{1} << 20;
    const std::size_t block = std::max<std::size_t>(1, block_bytes / std::max<std::int64_t>(1, h.gene_bytes));
    if (input->read_block.size() < block_bytes) input->read_block.resize(block_bytes);
    // The genes.
    in.seekg(h.gene_offset);
    std::size_t done = 0;
    while (done < rows) {
        const std::size_t count = std::min(block, rows - done);
        const std::size_t want = count * static_cast<std::size_t>(h.gene_bytes);
        in.read(reinterpret_cast<char*>(input->read_block.data()),
                static_cast<std::streamsize>(want));
        if (!in) throw std::runtime_error("chunk fits: truncated MRF input '" + path + "'");
        if (h.gene_bytes == 2) {
            const std::uint8_t* p = input->read_block.data();
            for (std::size_t k = 0; k < count; ++k)
                input->genes[done + k] = static_cast<std::int32_t>(p[2 * k] | (p[2 * k + 1] << 8));
        } else {
            std::memcpy(input->genes.data() + done, input->read_block.data(), want);
        }
        done += count;
    }
    // The confidence table, then the indices through it.
    std::vector<double> table(static_cast<std::size_t>(h.n_confidence));
    in.seekg(h.confidence_table_offset);
    in.read(reinterpret_cast<char*>(table.data()),
            static_cast<std::streamsize>(table.size() * sizeof(double)));
    if (!in) throw std::runtime_error("chunk fits: truncated MRF input '" + path + "'");
    in.seekg(h.confidence_offset);
    const std::size_t index_bytes = static_cast<std::size_t>(h.confidence_index_bytes);
    const std::size_t block_rows = std::max<std::size_t>(1, block_bytes / index_bytes);
    done = 0;
    while (done < rows) {
        const std::size_t count = std::min(block_rows, rows - done);
        const std::size_t want = count * index_bytes;
        in.read(reinterpret_cast<char*>(input->read_block.data()),
                static_cast<std::streamsize>(want));
        if (!in) throw std::runtime_error("chunk fits: truncated MRF input '" + path + "'");
        const std::uint8_t* p = input->read_block.data();
        for (std::size_t k = 0; k < count; ++k) {
            std::uint64_t index = 0;
            for (std::size_t b = 0; b < index_bytes; ++b)
                index |= static_cast<std::uint64_t>(p[k * index_bytes + b]) << (8 * b);
            if (index >= table.size())
                throw std::runtime_error("chunk fits: '" + path + "' has a bad confidence index");
            input->confidence[done + k] = table[static_cast<std::size_t>(index)];
        }
        done += count;
    }
    input->n_rows = n_rows;
}

MrfInput read_mrf_input(const std::string& dir, int chunk_id, std::int64_t n_rows) {
    MrfInput input;
    read_mrf_input_into(dir, chunk_id, n_rows, &input);
    return input;
}

/// The filtered MRF graph of one chunk and its core flags.
struct MrfChunkGraph {
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;
    std::vector<std::uint8_t> core;
    MoleculeGraph graph;
    /// The image's arrays, which the graph adopts and the next read of a
    /// streamed chunk takes back.
    GraphArrays image;
    /// The reader's decode scratch (a streamed fit reuses it).
    std::vector<std::uint8_t> read_bytes;
    std::vector<double> read_table;
};

/// Read the unfiltered phase-1 graph of one chunk into `out`. The endpoints
/// are processing-order row indices and the lengths are in the chunk's
/// normalised units; `out`'s core flags are left alone.
void read_unfiltered_edges(const std::string& dir, int chunk_id, ChunkEdgeFile* out) {
    NbrFile file(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = file.header();
    out->n_rows = h.n_rows;
    out->n_edges = h.n_edges;
    out->normalization_factor = h.normalization_factor;
    file.read(h.src_offset, 0, h.n_edges, &out->src);
    file.read(h.dst_offset, 0, h.n_edges, &out->dst);
    file.read(h.length_offset, 0, h.n_edges, &out->lengths);
}

// ---------------------------------------------------------------------------
// The filtered clustering graph the MRF fit reads (`chunk-<id>.mrfg`)
// ---------------------------------------------------------------------------
//
// The fit needs the same graph on every iteration: the phase-1 edges filtered
// by the piece's long-edge threshold, then weighted by the piece's
// min_edge_length. The cache written once after the quantiles fix the
// thresholds holds the compact graph image the E-step reads (see the encoded
// adjacency section): the core flags as a bitmap, the record blocks with their
// per-row counts and long-row flags, the image's words, the weight indices and
// the chunk's weight table.
//
// Reading it is the file plus a linear pass over the rows, so no edge list is
// decoded and no symmetric CSR is rebuilt per chunk and iteration. The image
// is exactly the graph `from_sorted_edges()` builds from the filtered list
// (src < dst, sorted by (src, dst)) with the same `edge_weight_from_length()`, so
// every E-step sum keeps its bits.
//
// The image is ~25 B/row and is read and rebuilt at a few ns/row; a file of
// another layout fails the version check and is rebuilt.

/// The header of a `.mrfg` cache: one POD block after the scratch prefix,
/// the thresholds and counts that identify the graph and the stored image's
/// layout.
struct MrfFitGraphHeader {
    std::int64_t chunk_id = 0;
    std::int64_t index_bytes = 0;  ///< sizeof(Idx) of the fit (in memory)
    std::int64_t flags = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;           ///< kept undirected edges
    std::int64_t unfiltered_edges = 0;  ///< phase-1 edges before the filter
    double long_edge_threshold_log = 0.0;
    double min_edge_length = 0.0;
    double normalization_factor = 1.0;
    std::int64_t file_bytes = 0;
    std::int64_t image_bytes = 0;
    EncodedGraphHeader graph;
};
static_assert(std::is_trivially_copyable_v<MrfFitGraphHeader>,
              "the .mrfg header is a POD block");
static_assert(sizeof(MrfFitGraphHeader) == 27 * 8, "the .mrfg header has no padding");
constexpr std::int64_t kMrfFitGraphHeaderBytes =
    sizeof(ScratchPrefix) + sizeof(MrfFitGraphHeader);

/// Read a header from an open stream (the reader opens the file once), or
/// return false when the bytes are not ours.
bool read_mrf_fit_graph_header(std::ifstream& in, MrfFitGraphHeader* out) {
    try {
        read_scratch_prefix(in, ScratchKind::ChunkMrfFitGraph, "<fit graph>");
    } catch (const std::exception&) {
        return false;
    }
    MrfFitGraphHeader h{};
    in.read(reinterpret_cast<char*>(&h), static_cast<std::streamsize>(sizeof(h)));
    if (!in) return false;
    if (h.n_rows < 0 || h.n_edges < 0 || h.unfiltered_edges < 0 || h.index_bytes <= 0 ||
        h.flags != 0 ||
        h.graph.n_rows != h.n_rows || h.graph.n_edges != h.n_edges ||
        h.graph.core_offset != kMrfFitGraphHeaderBytes ||
        !graph_sections_are_consistent(h.graph) ||
        h.graph.end_offset != h.file_bytes || h.image_bytes <= 0)
        return false;
    *out = h;
    return true;
}

/// Read a header, or return false when the file is absent or not ours.
bool read_mrf_fit_graph_header(const std::string& path, MrfFitGraphHeader* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    return read_mrf_fit_graph_header(in, out);
}

/// The bytes the fit holds for a chunk's graph when it keeps it resident: the
/// core flags and the image. The streamed mode holds the same arrays; the
/// per-row counts the reader rebuilds the records from are its own buffers and
/// are dropped before the E-step runs.
std::int64_t mrf_fit_graph_image_bytes(const MrfFitGraphHeader& h) {
    return h.n_rows + h.image_bytes;
}

/// The filtered graph cache of one chunk, written once after the quantiles fix
/// the thresholds. Phase 1 removed the caches of every chunk it rewrote, so
/// this always writes.
void write_mrf_fit_graph(const std::string& dir, const ChunkPhase1Info& info,
                         const ChunkQuantiles& quantiles) {
    const double ratio = quantiles.normalization_factor / info.normalization_factor;
    const double threshold = quantiles.long_edge_threshold_log + std::log10(ratio);
    const double min_edge_length = quantiles.min_edge_length * ratio;
    const std::string path = chunk_mrf_fit_graph_path(dir, info.chunk_id);

    const std::int64_t n_rows = info.rows;
    if (n_rows > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error("chunk fits: a chunk of " + std::to_string(n_rows) +
                                 " rows does not fit the 32-bit fit graph");
    ChunkEdgeFile edges;
    read_unfiltered_edges(dir, info.chunk_id, &edges);
    const std::int64_t unfiltered = edges.n_edges;

    // The filtered list keeps the phase-1 order, which is sorted by (src, dst)
    // with src < dst: the graph builder's input as it is. The kept lengths
    // become the weights in place.
    std::int64_t kept = 0;
    auto log_dist = [](double d) { return std::log10(std::max(d, 1e-30)); };
    for (std::int64_t e = 0; e < unfiltered; ++e) {
        const double length = edges.lengths[static_cast<std::size_t>(e)];
        if (!(log_dist(length) < threshold)) continue;
        const std::int32_t lo = edges.src[static_cast<std::size_t>(e)];
        const std::int32_t hi = edges.dst[static_cast<std::size_t>(e)];
        if (lo < 0 || hi <= lo || hi >= n_rows)
            throw std::runtime_error("chunk fits: '" + chunk_nbr_path(dir, info.chunk_id) +
                                     "' has an edge that is not an upper-triangle row pair");
        if (kept > 0 &&
            !(edges.src[static_cast<std::size_t>(kept) - 1] < lo ||
              (edges.src[static_cast<std::size_t>(kept) - 1] == lo &&
               edges.dst[static_cast<std::size_t>(kept) - 1] < hi))) {
            throw std::runtime_error("chunk fits: '" + chunk_nbr_path(dir, info.chunk_id) +
                                     "' has unsorted edges");
        }
        edges.src[static_cast<std::size_t>(kept)] = lo;
        edges.dst[static_cast<std::size_t>(kept)] = hi;
        edges.lengths[static_cast<std::size_t>(kept)] =
            edge_weight_from_length(length, min_edge_length);
        ++kept;
    }
    std::vector<std::uint8_t> core;
    {
        NbrFile file(chunk_nbr_path(dir, info.chunk_id));
        file.read(file.header().core_offset, 0, n_rows, &core);
    }
    const GraphImage image =
        build_graph_image(n_rows, edges.src.data(), edges.dst.data(), edges.lengths.data(), kept);

    MrfFitGraphHeader header;
    header.chunk_id = info.chunk_id;
    header.index_bytes = static_cast<std::int64_t>(sizeof(Idx));
    header.flags = 0;
    header.n_rows = n_rows;
    header.n_edges = kept;
    header.unfiltered_edges = unfiltered;
    header.long_edge_threshold_log = threshold;
    header.min_edge_length = min_edge_length;
    header.normalization_factor = info.normalization_factor;
    layout_graph_image(kMrfFitGraphHeaderBytes, n_rows, core, image, &header.graph);
    header.image_bytes = graph_image_bytes(header.graph);
    header.file_bytes = header.graph.end_offset;
    ScratchWriter out(path, std::size_t{1} << 20);
    out.header(ScratchKind::ChunkMrfFitGraph, header);
    out.set_expected_bytes(header.file_bytes);
    write_graph_image_body(out, n_rows, core, image, header.graph);
    out.commit();
}

/// Read the fit graph of one chunk into `out`: the stored image is rebuilt into
/// the graph's own arrays (`out->graph` is replaced, not copied into) and the
/// chunk's buffers are reused. The cache was written by this fit (phase 1
/// removed it), so only the chunk and its row count are checked.
void read_mrf_fit_graph_into(const std::string& dir, const ChunkPhase1Info& info,
                             MrfChunkGraph* out) {
    const std::string path = chunk_mrf_fit_graph_path(dir, info.chunk_id);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
    MrfFitGraphHeader header;
    if (!read_mrf_fit_graph_header(in, &header) ||
        header.chunk_id != info.chunk_id || header.n_rows != info.rows) {
        throw std::runtime_error("chunk fits: '" + path + "' does not match the fit graph");
    }
    out->n_rows = header.n_rows;
    out->n_edges = header.n_edges;
    out->image = out->graph.take_arrays();
    read_graph_image(in, path, header.graph, &out->core, &out->image, &out->read_bytes,
                     &out->read_table);
    if (out->image.n > 0) out->graph = MoleculeGraph::from_arrays(std::move(out->image));
}

/// The fit graph of one chunk (a convenience for the single-chunk callers).
MrfChunkGraph read_mrf_fit_graph(const std::string& dir, const ChunkPhase1Info& info) {
    MrfChunkGraph out;
    read_mrf_fit_graph_into(dir, info, &out);
    std::vector<std::uint8_t>().swap(out.read_bytes);
    std::vector<double>().swap(out.read_table);
    return out;
}

/// Write the filtered clustering graph of one chunk and read it back: the
/// cache is what every iteration of the fit reads.
MrfChunkGraph load_mrf_graph(const std::string& dir, const ChunkPhase1Info& info,
                             const ChunkQuantiles& quantiles) {
    write_mrf_fit_graph(dir, info, quantiles);
    return read_mrf_fit_graph(dir, info);
}

/// The core molecules of one chunk grouped by gene in increasing molecule
/// order (the CSR of the monolith's M-step): each gene's sums therefore see
/// its molecules in the same order at any thread count, and one worker owns a
/// gene's sum, so no atomics and no bit change.
struct ProfileGeneIndex {
    std::vector<std::int64_t> offsets;
    std::vector<NarrowMoleculeIndex> molecules;
};

void build_profile_gene_index(const MrfInput& input, const std::vector<std::uint8_t>& core,
                              int n_genes, ProfileGeneIndex* out) {
    out->molecules = detail::molecules_by_gene<NarrowMoleculeIndex>(
        input.genes, n_genes, out->offsets,
        [&](std::size_t i) { return core[i] != 0; }, input.n_rows);
}

/// Add the core molecules' confidence-weighted probabilities to the profile
/// sums, in gene-wise molecule order (the order of the monolith's M-step).
/// Workers own disjoint genes, so every (cluster, gene) sum adds its molecules
/// in the same order at any thread count and the result is bitwise the
/// monolith's. The old row scan had every worker walk the whole chunk.
void accumulate_profile_sums(const MrfInput& input, const ProfileGeneIndex& index,
                             const float* probs, int n_clusters, Eigen::MatrixXd* sums) {
    const int n_genes = static_cast<int>(index.offsets.size()) - 1;
    auto add_gene = [&](int g) {
        const std::int64_t end = index.offsets[static_cast<std::size_t>(g) + 1];
        for (std::int64_t j = index.offsets[static_cast<std::size_t>(g)]; j < end; ++j) {
            const std::size_t i =
                static_cast<std::size_t>(index.molecules[static_cast<std::size_t>(j)]);
            const double conf = input.confidence[i];
            const float* p = probs + i * static_cast<std::size_t>(n_clusters);
            for (int k = 0; k < n_clusters; ++k)
                (*sums)(k, g) += conf * static_cast<double>(p[k]);
        }
    };
    if (thread_pool_size() <= 1) {
        for (int g = 0; g < n_genes; ++g) add_gene(g);
        return;
    }
    parallel_for(0, n_genes, 16, add_gene);
}

/// Read a probabilities file into `buffer`, which a streamed fit reuses.
void read_probabilities(const std::string& path, std::size_t count,
                        std::vector<float>* buffer) {
    ScratchReader in(path);
    in.prefix(ScratchKind::ChunkMrfProbabilities);
    if (in.bytes() != static_cast<std::int64_t>(sizeof(ScratchPrefix)) +
                          static_cast<std::int64_t>(count * sizeof(float))) {
        throw std::runtime_error("chunk fits: truncated '" + path + "'");
    }
    if (buffer->size() < count) buffer->resize(count);
    in.read(buffer->data(), count * sizeof(float), "MRF probabilities");
}

/// Write a probabilities file (one float per row and cluster).
void write_probabilities(const std::string& path, const float* data, std::size_t count) {
    ScratchWriter out(path, 0);
    out.prefix(ScratchKind::ChunkMrfProbabilities);
    out.write(data, count * sizeof(float));
    out.set_expected_bytes(static_cast<std::int64_t>(sizeof(ScratchPrefix)) +
                           static_cast<std::int64_t>(count * sizeof(float)));
    out.commit();
}

/// The fill rule's per-loop line: what stayed in memory, what one iteration
/// reads, and the budget it filled.
void log_em_residency(const char* loop, const char* probabilities, const char* chunks_name,
                      int n_chunks, const ChunkEmLoopResidency& r) {
    if (!r.planned) return;
    spdlog::info("{}: {} in memory for {} of {} chunk(s) ({}), {} resident for {} of {} ({}); "
                 "{} read per iteration; budget {} (limit - 0.5 GiB - retained baseline - one streamed chunk {}).",
                 loop, probabilities, r.resident_probability_chunks, n_chunks,
                 format_bytes(static_cast<double>(r.resident_probability_bytes)),
                 chunks_name, r.resident_chunks, n_chunks,
                 format_bytes(static_cast<double>(r.resident_bytes - r.resident_probability_bytes)),
                 format_bytes(static_cast<double>(r.streamed_read_bytes)),
                 format_bytes(static_cast<double>(r.budget_bytes)),
                 format_bytes(static_cast<double>(r.streamed_bytes)));
}

std::uint64_t write_chunk_labels(const std::string& dir, int chunk_id, std::int64_t n_rows,
                                 const std::vector<std::int32_t>& store_row, const float* probs,
                                 int n_clusters) {
    std::vector<std::int32_t> labels(static_cast<std::size_t>(n_rows));
    for (std::int64_t i = 0; i < n_rows; ++i)
        labels[static_cast<std::size_t>(store_row[static_cast<std::size_t>(i)])] =
            detail::mrf_label(probs, n_clusters, i);
    const std::string path = chunk_labels_path(dir, chunk_id);
    ScratchWriter out(path, std::size_t{1} << 20);
    out.prefix(ScratchKind::ChunkLabels);
    out.put_vector(labels);
    out.set_expected_bytes(static_cast<std::int64_t>(sizeof(ScratchPrefix)) +
                           static_cast<std::int64_t>(labels.size() * sizeof(std::int32_t)));
    out.commit();
    return out.digest();
}

std::uint64_t write_chunk_labels_from_assignment(const std::string& dir, int chunk_id,
                                                 std::int64_t n_rows,
                                                 const std::vector<std::int32_t>& store_row,
                                                 const std::vector<int>& assignment) {
    std::vector<std::int32_t> labels(static_cast<std::size_t>(n_rows), 0);
    for (std::int64_t i = 0; i < n_rows; ++i) {
        const std::size_t row = static_cast<std::size_t>(store_row[static_cast<std::size_t>(i)]);
        labels[row] = static_cast<std::int32_t>(assignment[static_cast<std::size_t>(i)]);
    }
    const std::string path = chunk_labels_path(dir, chunk_id);
    ScratchWriter out(path, std::size_t{1} << 20);
    out.prefix(ScratchKind::ChunkLabels);
    out.put_vector(labels);
    out.set_expected_bytes(static_cast<std::int64_t>(sizeof(ScratchPrefix)) +
                           static_cast<std::int64_t>(labels.size() * sizeof(std::int32_t)));
    out.commit();
    return out.digest();
}


/// Result of one profile fit over a list of chunks (shared piece or one chunk).
struct ProfileFitResult {
    int iterations = 0;
    bool probabilities_in_memory = true;
    bool graphs_in_memory = true;
    std::int64_t bytes_per_iteration = 0;
    std::int64_t bytes_read = 0;
    std::int64_t bytes_written = 0;
    /// The residency of the loop's graph, input and probability classes (the
    /// fill rule, or the fallback without a limit): the budget the limit left
    /// after the streamed chunk, how many chunks' data stayed resident and
    /// their bytes (with the resident probabilities).
    std::int64_t em_budget_bytes = 0;
    int resident_chunks = 0;
    int resident_probability_chunks = 0;
    std::int64_t resident_bytes = 0;
    std::vector<double> max_diffs;
    std::vector<double> change_fracs;
    std::vector<double> above_tol_fracs;
    Eigen::MatrixXd final_exprs;  ///< after the last M-step, no pseudocount
    double tolerance = 0.01;
    int stop_window = 21;
    bool converged = false;
    int iterations_run = 0;
    bool stopped_at_max_iters = false;
};

/// The synchronous EM over `chunks`, with the piece's `quantiles`.
ProfileFitResult fit_profile_chunks(const std::string& dir,
                                    const std::vector<ChunkPhase1Info>& chunks,
                                    const ChunkQuantiles& quantiles,
                                    const std::vector<std::string>& gene_names,
                                    const ChunkFitOptions& options) {
    ProfileFitResult result;
    const int n_clusters = options.n_clusters;
    const int n_genes = static_cast<int>(gene_names.size());
    if (n_clusters <= 1 || n_genes <= 0 || chunks.empty()) return result;
    const int dense_max = options.dense_whitening_max_genes > 0
        ? options.dense_whitening_max_genes : ica_dense_whitening_max_genes;
    const bool dense = n_genes <= dense_max;

    std::int64_t total_rows = 0;
    std::int64_t n_core = 0;
    for (const auto& info : chunks) {
        total_rows += info.rows;
        n_core += info.core_rows;
    }

    // Write the filtered clustering graph once. Every later iteration reads
    // this compact-image cache (or holds it resident), never the phase-1
    // `.nbr` again. The image is what the fit holds, so the residency decision
    // counts the image, not a rebuilt plain CSR.
    std::int64_t graph_file_bytes = 0;
    // Per chunk: the bytes it holds when resident (the core flags, the compact
    // image and the input) and the bytes one iteration reads from its files.
    std::vector<std::int64_t> chunk_resident_bytes;
    std::vector<std::int64_t> chunk_stream_bytes;
    chunk_resident_bytes.reserve(chunks.size());
    chunk_stream_bytes.reserve(chunks.size());
    std::int64_t largest_rows = 0;
    for (const auto& info : chunks) {
        write_mrf_fit_graph(dir, info, quantiles);
        std::error_code ec;
        const std::int64_t graph_bytes = static_cast<std::int64_t>(fs::file_size(
            chunk_mrf_fit_graph_path(dir, info.chunk_id), ec));
        const std::int64_t input_bytes = static_cast<std::int64_t>(fs::file_size(
            chunk_mrf_input_path(dir, info.chunk_id), ec));
        graph_file_bytes += graph_bytes;
        chunk_stream_bytes.push_back(graph_bytes + input_bytes);
        MrfFitGraphHeader header;
        if (!read_mrf_fit_graph_header(chunk_mrf_fit_graph_path(dir, info.chunk_id), &header))
            throw std::runtime_error("chunk fits: cannot read the fit graph of chunk " +
                                     std::to_string(info.chunk_id));
        chunk_resident_bytes.push_back(
            mrf_fit_graph_image_bytes(header) + mrf_input_bytes(info.rows) +
            info.core_rows * static_cast<std::int64_t>(sizeof(NarrowMoleculeIndex)) +
            (n_genes + 1) * static_cast<std::int64_t>(sizeof(std::int64_t)));
        largest_rows = std::max(largest_rows, info.rows);
    }
    std::vector<std::int64_t> chunk_probability_bytes;
    chunk_probability_bytes.reserve(chunks.size());
    for (const auto& info : chunks)
        chunk_probability_bytes.push_back(
            info.rows * n_clusters * static_cast<std::int64_t>(sizeof(float)));
    const std::int64_t probs_bytes = total_rows * n_clusters *
                                     static_cast<std::int64_t>(sizeof(float));

    // The residency of the two classes across the iterations: the fill rule
    // (budget = limit - 0.5 GiB - retained baseline - W x the largest chunk, filled with the
    // probabilities chunk by chunk first, then whole chunks' graphs and inputs;
    // the limit is half of the available memory without --memory-limit).
    const ChunkEmLoopResidency residency = em_residency(
        chunk_stage_model("MRF fit").em_working_bytes, options.memory_limit_bytes,
        largest_rows, total_rows,
        chunk_probability_bytes, chunk_resident_bytes, chunk_stream_bytes,
        options.profile_probabilities_in_memory, options.profile_graphs_in_memory);
    const bool in_memory = residency.probabilities_in_memory;
    const bool graphs_in_memory = residency.resident_chunks == static_cast<int>(chunks.size());
    result.probabilities_in_memory = in_memory;
    result.graphs_in_memory = graphs_in_memory;
    result.em_budget_bytes = residency.budget_bytes;
    result.resident_chunks = residency.resident_chunks;
    result.resident_probability_chunks = residency.resident_probability_chunks;
    result.resident_bytes = residency.resident_bytes;
    if (options.log) {
        spdlog::info("MRF fit of {} chunk(s): filtered graph written ({}), probabilities {}.",
                     static_cast<int>(chunks.size()),
                     format_bytes(static_cast<double>(graph_file_bytes)),
                     in_memory ? "in memory"
                               : (residency.resident_probability_chunks > 0
                                      ? "in memory for " +
                                            std::to_string(residency.resident_probability_chunks) +
                                            " of " + std::to_string(chunks.size()) + " chunk(s)"
                                      : "in files"));
        log_em_residency("MRF fit", "probabilities", "graphs and inputs",
                         static_cast<int>(chunks.size()), residency);
    }

    // The resident chunks' arrays, read once in the gene-pair start below and
    // kept for the iterations: a resident chunk is decoded once per fit, not
    // once for the start and again for the loop.
    std::vector<MrfInput> resident_inputs(chunks.size());
    std::vector<MrfChunkGraph> resident_graphs(chunks.size());

    // The streamed reads reuse one set of buffers, sized once to the largest
    // chunk. The chunk order repeats every iteration, so from the second
    // iteration a read lands in the same allocation with no zero-filled
    // vector and no page faults of a fresh mapping.
    MrfInput streamed_input;
    MrfChunkGraph streamed_graph;
    std::vector<float> streamed_probs;
    std::vector<std::uint16_t> e_step_records;
    if (!graphs_in_memory) {
        streamed_input.genes.resize(static_cast<std::size_t>(largest_rows));
        streamed_input.confidence.resize(static_cast<std::size_t>(largest_rows));
        streamed_graph.core.resize(static_cast<std::size_t>(largest_rows));
    }
    if (residency.resident_probability_chunks < static_cast<int>(chunks.size()))
        streamed_probs.resize(static_cast<std::size_t>(largest_rows) * n_clusters);

    // ---------------------------------------------------- the gene-pair start
    Eigen::MatrixXd dense_matrix;
    Eigen::SparseMatrix<double> sparse_matrix;
    std::vector<std::int64_t> gene_counts(static_cast<std::size_t>(n_genes), 0);
    // The gene-pair start reads each chunk once: a resident chunk is loaded
    // into its iteration arrays and stays there, a streamed one uses the
    // reusable streamed buffers the iterations read too. Both paths go through
    // the same file readers; there is no second decode of a resident chunk.
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const ChunkPhase1Info& info = chunks[c];
        const MrfInput* input = nullptr;
        const MrfChunkGraph* chunk = nullptr;
        if (residency.chunk_resident[c]) {
            resident_inputs[c] = read_mrf_input(dir, info.chunk_id, info.rows);
            resident_graphs[c] = read_mrf_fit_graph(dir, info);
            input = &resident_inputs[c];
            chunk = &resident_graphs[c];
        } else {
            read_mrf_input_into(dir, info.chunk_id, info.rows, &streamed_input);
            read_mrf_fit_graph_into(dir, info, &streamed_graph);
            input = &streamed_input;
            chunk = &streamed_graph;
        }
        const std::vector<std::uint8_t>* core = &chunk->core;
        // The gene frequencies of the rows the fit sees: the hash start below
        // must be the monolith's, which counts its molecules' genes.
        for (std::int64_t i = 0; i < info.rows; ++i) {
            if (core != nullptr && (*core)[static_cast<std::size_t>(i)] == 0) continue;
            const int g = input->genes[static_cast<std::size_t>(i)];
            if (g >= 1 && g <= n_genes) {
                gene_counts[static_cast<std::size_t>(g - 1)] += 1;
            }
        }
        if (dense) {
            Eigen::MatrixXd part = detail::dense_gene_pair_weights(
                input->genes, input->confidence, chunk->graph, core, 0.95, n_genes,
                input->n_rows);
            if (dense_matrix.size() == 0) dense_matrix = std::move(part);
            else dense_matrix += part;
        } else {
            Eigen::SparseMatrix<double> part = detail::sparse_gene_pair_weights(
                input->genes, input->confidence, chunk->graph, core, 0.95, n_genes,
                input->n_rows);
            if (sparse_matrix.size() == 0) sparse_matrix = std::move(part);
            else sparse_matrix += part;
        }
    }
    Eigen::MatrixXd exprs;
    if (dense) {
        detail::normalize_gene_pair_weights(&dense_matrix);
        exprs = detail::ica_initial_profiles(dense_matrix, n_genes, n_clusters,
                                             options.verbose);
        dense_matrix = Eigen::MatrixXd();
    } else {
        const std::vector<double> sum_weight = detail::sparse_gene_pair_sum_weight(sparse_matrix);
        detail::normalize_gene_pair_weights(&sparse_matrix, sum_weight);
        exprs = detail::ica_initial_profiles(sparse_matrix, n_genes, n_clusters,
                                             options.verbose);
        Eigen::SparseMatrix<double>().swap(sparse_matrix);
    }
    release_free_heap();
    if (exprs.size() == 0)
        exprs = detail::hash_initial_profiles(gene_counts, n_clusters);

    // The resident chunks' gene indexes are built once here; a streamed chunk
    // builds its index on load, in the same reusable scratch.
    std::vector<ProfileGeneIndex> resident_gene_index(chunks.size());
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        if (residency.chunk_resident[c])
            build_profile_gene_index(resident_inputs[c], resident_graphs[c].core, n_genes,
                                     &resident_gene_index[c]);
    }
    ProfileGeneIndex streamed_gene_index;

    // ------------------------------------------------ initial probabilities
    // The resident chunks' probabilities stay in their own vectors; the others
    // are written once here and read back by every iteration from the same
    // buffer the iterations stream into.
    std::vector<std::vector<float>> memory_probs(chunks.size());
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const ChunkPhase1Info& info = chunks[c];
        const MrfInput* input = nullptr;
        if (residency.chunk_resident[c]) {
            input = &resident_inputs[c];
        } else {
            read_mrf_input_into(dir, info.chunk_id, info.rows, &streamed_input);
            input = &streamed_input;
        }
        std::vector<float>* probs =
            residency.probabilities_resident[c] ? &memory_probs[c] : &streamed_probs;
        probs->resize(static_cast<std::size_t>(info.rows) * n_clusters);
        detail::mrf_init_probs(input->genes.data(), input->n_rows, exprs, probs->data());
        if (!residency.probabilities_resident[c])
            write_probabilities(chunk_mrf_probabilities_path(dir, info.chunk_id),
                                probs->data(), probs->size());
    }

    constexpr int stop_window = 21;
    const int max_iters = options.cluster_max_iters > 0
        ? options.cluster_max_iters
        : static_cast<int>(std::max<std::int64_t>(10000, n_core / 200));
    std::vector<std::int64_t> above_tol_counts;
    Eigen::MatrixXd sums = Eigen::MatrixXd::Zero(n_clusters, n_genes);
    bool converged = false;
    const std::int64_t iter_read_bytes = residency.streamed_read_bytes;
    const std::int64_t iter_write_bytes =
        probs_bytes - residency.resident_probability_bytes;

    // Warm the next streamed chunk's files on a helper thread while this one
    // computes (see utils/page_cache.h). A fit with everything resident starts no
    // request; the wait is logged per iteration.
    PageCachePrefetcher prefetcher;
    auto prefetch_next = [&](std::size_t c) {
        for (std::size_t k = 1; k <= chunks.size(); ++k) {
            const std::size_t next = (c + k) % chunks.size();
            std::vector<std::string> paths;
            if (!residency.chunk_resident[next]) {
                paths.push_back(chunk_mrf_input_path(dir, chunks[next].chunk_id));
                paths.push_back(chunk_mrf_fit_graph_path(dir, chunks[next].chunk_id));
            }
            if (!residency.probabilities_resident[next])
                paths.push_back(chunk_mrf_probabilities_path(dir, chunks[next].chunk_id));
            if (paths.empty()) continue;
            prefetcher.start(std::move(paths));
            return;
        }
    };

    std::unique_ptr<progress::Bar> progress_bar;
    if (options.log) progress_bar = std::make_unique<progress::Bar>("Molecule clustering", max_iters);
    auto last_info = clock_type::now();
    for (int iter = 0; iter < max_iters; ++iter) {
        const auto iter_t0 = clock_type::now();
        if (options.recorded_trajectory != nullptr)
            options.recorded_trajectory->push_back(exprs);
        sums.setZero();
        detail::MrfStepStats total;
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            const ChunkPhase1Info& info = chunks[c];
            prefetcher.wait();
            const MrfInput* input = nullptr;
            const MrfChunkGraph* chunk = nullptr;
            if (residency.chunk_resident[c]) {
                input = &resident_inputs[c];
                chunk = &resident_graphs[c];
            } else {
                read_mrf_input_into(dir, info.chunk_id, info.rows, &streamed_input);
                read_mrf_fit_graph_into(dir, info, &streamed_graph);
                input = &streamed_input;
                chunk = &streamed_graph;
            }
            float* probs = nullptr;
            const std::size_t prob_count = static_cast<std::size_t>(info.rows) * n_clusters;
            if (residency.probabilities_resident[c]) {
                probs = memory_probs[c].data();
            } else {
                read_probabilities(chunk_mrf_probabilities_path(dir, info.chunk_id), prob_count,
                                   &streamed_probs);
                probs = streamed_probs.data();
            }
            // Warm the next streamed chunk only now that this one's files are
            // read: issuing it first would put its device reads in front of
            // this chunk's own read. The requests then overlap the E-step and
            // the sums, and whatever is still in flight meets the next chunk's
            // read.
            prefetch_next(c);
            const detail::MrfStepStats stats = detail::mrf_e_step(
                input->genes.data(), input->confidence.data(), input->n_rows, chunk->graph,
                exprs, options.cluster_mrf_weight, options.cluster_tolerance,
                chunk->core.data(), probs, &e_step_records);
            total.max_diff = std::max(total.max_diff, stats.max_diff);
            total.changed += stats.changed;
            total.above_tol_counted += stats.above_tol_counted;
            const ProfileGeneIndex* gene_index = nullptr;
            if (residency.chunk_resident[c]) {
                gene_index = &resident_gene_index[c];
            } else {
                build_profile_gene_index(*input, chunk->core, n_genes, &streamed_gene_index);
                gene_index = &streamed_gene_index;
            }
            accumulate_profile_sums(*input, *gene_index, probs, n_clusters, &sums);
            if (!residency.probabilities_resident[c])
                write_probabilities(chunk_mrf_probabilities_path(dir, info.chunk_id), probs,
                                    prob_count);
        }
        exprs = sums;
        detail::mrf_normalise_profiles(&exprs, /*pseudocount=*/true);
        result.iterations = iter + 1;
        result.max_diffs.push_back(total.max_diff);
        result.change_fracs.push_back(static_cast<double>(total.changed) /
                                      static_cast<double>(std::max<std::int64_t>(1, n_core)));
        // The stop rule and the reported share count the core rows only (the
        // monolith's rule on the piece's core molecules).
        const double above_tol_frac = static_cast<double>(total.above_tol_counted) /
                                      static_cast<double>(std::max<std::int64_t>(1, n_core));
        result.above_tol_fracs.push_back(above_tol_frac);
        above_tol_counts.push_back(total.above_tol_counted);
        if (options.log) {
            const double iter_seconds = seconds_since(iter_t0);
            const auto log_now = clock_type::now();
            const bool show_info =
                std::chrono::duration<double>(log_now - last_info).count() >= 60.0;
            if (show_info) last_info = log_now;
            spdlog::log(show_info ? spdlog::level::info : spdlog::level::debug,
                        "Profile iteration {}: max_diff={:.4f}, share_above_tol={:.2e}, "
                        "change_frac={:.4f}, {:.1f} s, {:.3f} GB read{}.",
                        iter + 1, total.max_diff, above_tol_frac,
                        static_cast<double>(total.changed) / static_cast<double>(n_core),
                        iter_seconds, static_cast<double>(iter_read_bytes) / 1e9,
                        residency.resident_chunks == static_cast<int>(chunks.size()) &&
                                in_memory
                            ? " (graphs, inputs and probabilities resident)"
                            : "");
            if (progress_bar) {
                progress_bar->set_values(fmt::format(
                    "max_diff={:.4f} share_above_tol={:.2e} change_frac={:.4f}",
                    total.max_diff, above_tol_frac,
                    static_cast<double>(total.changed) / static_cast<double>(n_core)));
                progress_bar->set_total(iter + 1 + stop_window);
                progress_bar->update(iter + 1);
            }
        }
        if (detail::mrf_quantile_stop_reached(above_tol_counts, n_core, stop_window)) {
            converged = true;
            if (options.log)
                spdlog::info("Chunk profile fit converged after {} iterations. Max diff: {:.4f}. "
                             "Share changed by >= {}: {:.2e}.", result.iterations, total.max_diff,
                             options.cluster_tolerance,
                             static_cast<double>(total.above_tol_counted) /
                                 static_cast<double>(n_core));
            break;
        }
    }
    if (progress_bar) {
        progress_bar->finish(result.iterations,
            result.max_diffs.empty()
                ? std::string()
                : fmt::format("max_diff={:.4f} share_above_tol={:.2e} change_frac={:.4f}",
                              result.max_diffs.back(), result.above_tol_fracs.back(),
                              result.change_fracs.back()));
    }
    if (!converged && options.log)
        spdlog::info("Chunk profile fit stopped at the iteration cap ({}). Share changed by >= {}: "
                     "{:.2e}.", result.iterations, options.cluster_tolerance,
                     above_tol_counts.empty() ? 0.0 :
                     static_cast<double>(above_tol_counts.back()) / static_cast<double>(n_core));
    // The final profiles without the pseudocount, exactly as the monolith.
    exprs = sums;
    detail::mrf_normalise_profiles(&exprs, /*pseudocount=*/false);
    result.final_exprs = exprs;
    result.tolerance = options.cluster_tolerance;
    result.stop_window = stop_window;
    result.converged = converged;
    result.iterations_run = result.iterations;
    result.stopped_at_max_iters = !converged && result.iterations >= max_iters;

    // --------------------------------------------------- labels and I/O stats
    result.bytes_per_iteration = iter_read_bytes + iter_write_bytes;
    result.bytes_read = iter_read_bytes * result.iterations;
    result.bytes_written = iter_write_bytes * result.iterations;

    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const ChunkPhase1Info& info = chunks[c];
        std::vector<std::int32_t> store_row;
        {
            NbrFile nbr(chunk_nbr_path(dir, info.chunk_id));
            nbr.read(nbr.header().row_offset, 0, nbr.header().n_rows, &store_row);
        }
        const float* probs = nullptr;
        if (residency.probabilities_resident[c]) {
            probs = memory_probs[c].data();
        } else {
            read_probabilities(chunk_mrf_probabilities_path(dir, info.chunk_id),
                               static_cast<std::size_t>(info.rows) * n_clusters,
                               &streamed_probs);
            probs = streamed_probs.data();
        }
        result.labels_digests[info.chunk_id] =
            write_chunk_labels(dir, info.chunk_id, info.rows, store_row, probs, n_clusters);
        if (!options.keep_probabilities) {
            std::error_code ec;
            // The probabilities are EM scratch; the labels are the piece's
            // clustering result, which the chunk segmentation replays, so they
            // stay next to the store.
            fs::remove(chunk_mrf_probabilities_path(dir, info.chunk_id), ec);
        }
    }
    return result;
}


/// The piece's dense gene-pair matrix, for the single-chunk control.
Eigen::MatrixXd chunk_gene_pair_matrix_dense_impl(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles, int dense_whitening_max_genes) {
    if (chunks.empty()) return {};
    int n_genes = 0;
    for (const auto& info : chunks) {
        const MrfInput input = read_mrf_input(dir, info.chunk_id, info.rows);
        for (int g : input.genes) n_genes = std::max(n_genes, g);
    }
    if (n_genes > dense_whitening_max_genes)
        throw std::invalid_argument("chunk fits: the gene-pair matrix is too large to be dense");
    Eigen::MatrixXd matrix;
    for (const auto& info : chunks) {
        MrfInput input = read_mrf_input(dir, info.chunk_id, info.rows);
        MrfChunkGraph chunk = load_mrf_graph(dir, info, quantiles);
        Eigen::MatrixXd part = detail::dense_gene_pair_weights(
            input.genes, input.confidence, chunk.graph, &chunk.core, 0.95, n_genes);
        if (matrix.size() == 0) matrix = std::move(part);
        else matrix += part;
    }
    detail::normalize_gene_pair_weights(&matrix);
    return matrix;
}

Eigen::SparseMatrix<double> chunk_gene_pair_matrix_sparse_impl(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles) {
    if (chunks.empty()) return {};
    int n_genes = 0;
    for (const auto& info : chunks) {
        const MrfInput input = read_mrf_input(dir, info.chunk_id, info.rows);
        for (int g : input.genes) n_genes = std::max(n_genes, g);
    }
    Eigen::SparseMatrix<double> matrix;
    for (const auto& info : chunks) {
        MrfInput input = read_mrf_input(dir, info.chunk_id, info.rows);
        MrfChunkGraph chunk = load_mrf_graph(dir, info, quantiles);
        Eigen::SparseMatrix<double> part = detail::sparse_gene_pair_weights(
            input.genes, input.confidence, chunk.graph, &chunk.core, 0.95, n_genes);
        if (matrix.size() == 0) matrix = std::move(part);
        else matrix += part;
    }
    const std::vector<double> sum_weight = detail::sparse_gene_pair_sum_weight(matrix);
    detail::normalize_gene_pair_weights(&matrix, sum_weight);
    return matrix;
}

int round_share(std::int64_t part, std::int64_t whole, int total) {
    if (whole <= 0 || total <= 0) return std::max(total, 1);
    const long double scaled = static_cast<long double>(total) *
                               static_cast<long double>(part) /
                               static_cast<long double>(whole);
    return std::max(1, static_cast<int>(std::llround(scaled)));
}

/// The chunk's `ChunkFitChunk` entry with the piece's shared model.
ChunkFitChunk shared_chunk_entry(const ChunkPhase1Info& info, int n_cells_init,
                                 const NoiseParams& noise) {
    ChunkFitChunk out;
    out.chunk_id = info.chunk_id;
    out.section = info.section;
    out.local_id = info.local_id;
    out.rows = info.rows;
    out.core_rows = info.core_rows;
    out.edges = info.edges;
    out.n_cells_init = n_cells_init;
    out.jittered_points = info.jittered_points;
    out.nbr_digest = info.nbr_digest;
    out.normalization_factor = info.normalization_factor;
    out.noise = noise;
    return out;
}

/// The per-chunk cells of a shared piece.
std::vector<ChunkFitChunk> shared_chunks(const std::vector<ChunkPhase1Info>& phase1,
                                         std::int64_t n_core, int section_cells,
                                         const NoiseParams& noise) {
    std::vector<ChunkFitChunk> out;
    out.reserve(phase1.size());
    for (const auto& info : phase1) {
        // The piece's density of initial cells over everything the chunk
        // runs (core and halo).
        out.push_back(shared_chunk_entry(info, round_share(info.rows, n_core, section_cells),
                                         noise));
    }
    return out;
}

BlockNoiseFitResult fit_shared_blocks(const std::string& dir,
                                      const std::vector<ChunkPhase1Info>& phase1,
                                      const ChunkQuantiles& quantiles, double section_factor,
                                      const ChunkEmLoopResidency& residency,
                                      const ChunkFitOptions& options,
                                      double prior_confidence, bool has_prior,
                                      std::vector<ChunkFitChunk>* chunks) {
    // The graph-and-distance caches: held resident for the whole fit (the fill
    // rule's resident chunks) or read per chunk per E-step.
    std::vector<std::unique_ptr<ChunkNoiseBlock>> storage;
    std::vector<NoiseFitBlock*> blocks;
    storage.reserve(phase1.size());
    blocks.reserve(phase1.size());
    for (std::size_t i = 0; i < phase1.size(); ++i) {
        const ChunkPhase1Info& info = phase1[i];
        const double ratio = section_factor / info.normalization_factor;
        storage.push_back(std::make_unique<ChunkNoiseBlock>(
            dir, info.chunk_id, info.rows, quantiles.noise_min_edge_length * ratio,
            has_prior, prior_confidence,
            i < residency.chunk_resident.size() && residency.chunk_resident[i]));
        blocks.push_back(storage.back().get());
    }

    BlockNoiseFitOptions fit_options;
    fit_options.max_iters = options.max_iters;
    fit_options.tolerance = options.tolerance;
    fit_options.verbose = options.verbose;
    fit_options.log = options.log;
    fit_options.q10 = quantiles.q10;
    fit_options.q90 = quantiles.q90;
    BlockNoiseFitResult result = fit_noise_probabilities_blocks(blocks, fit_options);
    for (auto& chunk : *chunks) chunk.iterations = result.n_iters;
    return result;
}

GlobalParams section_global_params(const SectionInputs& inputs, const ChunkFitOptions& options,
                                 std::int64_t n_molecules, int n_cells_init,
                                 const NoiseParams& noise, const ChunkQuantiles& quantiles) {
    GlobalParams params;
    params.version = kGlobalParamsVersion;
    params.genes = inputs.gene_names;
    params.gene_counts = inputs.gene_counts;
    params.min_molecules_per_gene = options.min_molecules_per_gene;
    params.scale = options.scale > 0 ? options.scale : inputs.scale;
    params.scale_std = options.scale_std;
    params.n_cells_init = n_cells_init;
    params.molecule_count = n_molecules;
    params.noise = noise;
    GraphParams graph;
    graph.long_edge_threshold_log = quantiles.long_edge_threshold_log;
    graph.min_edge_length = quantiles.min_edge_length;
    graph.normalization_factor = quantiles.normalization_factor;
    params.graph = graph;
    return params;
}

void remove_if_exists(const std::string& path) {
    std::error_code ec;
    fs::remove(path, ec);
}

void log_quantiles(const ChunkQuantiles& q) {
    spdlog::info("Chunk quantiles ({} distances, {} edges with {} kept): q10={:.6g}, q90={:.6g}, "
                 "long-edge threshold={:.6g} (log10, {:.6g} in length), min_edge_length={:.6g}, "
                 "noise graph scale={:.6g}, section normalisation factor={:.6g}; {} pass(es), {:.1f} s.",
                 format_count(q.n_distances), format_count(q.n_edges),
                 format_count(q.n_kept_edges), q.q10, q.q90, q.long_edge_threshold_log,
                 std::pow(10.0, q.long_edge_threshold_log), q.min_edge_length,
                 q.noise_min_edge_length, q.normalization_factor, q.passes, q.seconds);
}

void log_noise(const std::string& prefix, const NoiseParams& noise, int iterations) {
    spdlog::info("{} signal mu={:.6g}, sigma={:.6g}; noise mu={:.6g}, sigma={:.6g}; "
                 "signal_count={:.6g} of {:.0f}{}.", prefix, noise.signal_mu, noise.signal_sigma,
                 noise.noise_mu, noise.noise_sigma, noise.signal_count, noise.molecule_count,
                 iterations > 0 ? ", " + std::to_string(iterations) + " iteration(s)" : "");
}

// ============================================================================
// Exact distances of the isolated core molecules (several chunks)
// ============================================================================

/// Phase 1 computes a molecule's k-th neighbour distance among its chunk's
/// core and halo rows. The halo holds every molecule of the piece within `h`
/// (in x/y) of the chunk's territory, so a core molecule whose distance is at
/// most `h` has its exact distance. A larger one (an isolated molecule, e.g.
/// on the glass, whose neighbourhood reaches beyond the halo) may be too
/// large: its neighbours beyond the halo are missing. These molecules are
/// few, but their distances are the far tail of the noise component, and the
/// noise fit's M-step sums d²: on the ovarian slide 146 of 120 M molecules
/// moved the noise sigma by 1 %. Their exact distance is the k-th smallest
/// over the core rows of every chunk of the piece (the piece's molecules,
/// each once); it replaces the phase-1 value in every `.nbr` that holds the
/// molecule (its own chunk and the halos that repeat it). Returns their
/// number.
std::int64_t exact_far_distances(const std::string& dir, const std::vector<ChunkPhase1Info>& phase1,
                                 int nn_id, double halo) {
    if (phase1.size() < 2 || !(halo > 0.0)) return 0;
    // The core rows whose distance exceeds the halo, by input row.
    struct Far {
        std::int64_t input_row;
        double x, y, z;
        double radius;  ///< the phase-1 distance: an upper bound of the exact one
    };
    std::vector<Far> far;
    ChunkStore store(dir);
    for (const auto& info : phase1) {
        NbrFile file(chunk_nbr_path(dir, info.chunk_id));
        const NbrHeader& h = file.header();
        std::vector<double> distances;
        std::vector<std::uint8_t> core;
        std::vector<std::int32_t> store_row;
        file.read(h.distance_offset, 0, h.n_rows, &distances);
        file.read(h.core_offset, 0, h.n_rows, &core);
        file.read(h.row_offset, 0, h.n_rows, &store_row);
        std::vector<std::pair<std::int32_t, double>> wanted;
        for (std::int64_t i = 0; i < h.n_rows; ++i)
            if (core[static_cast<std::size_t>(i)] &&
                distances[static_cast<std::size_t>(i)] > halo)
                wanted.emplace_back(store_row[static_cast<std::size_t>(i)],
                                    distances[static_cast<std::size_t>(i)]);
        if (wanted.empty()) continue;
        std::sort(wanted.begin(), wanted.end());
        ChunkRowStream rows(store, info.chunk_id);
        for (std::int32_t row = 0, w = 0;
             w < static_cast<std::int32_t>(wanted.size()) && rows.next(); ++row) {
            if (row != wanted[static_cast<std::size_t>(w)].first) continue;
            const ChunkStoreRow& r = rows.row();
            far.push_back({r.input_row, r.x, r.y, r.z,
                           wanted[static_cast<std::size_t>(w++)].second});
        }
    }
    if (far.empty()) return 0;
    std::sort(far.begin(), far.end(),
              [](const Far& a, const Far& b) { return a.input_row < b.input_row; });
    const bool has_z = std::any_of(phase1.begin(), phase1.end(),
                                   [](const ChunkPhase1Info& c) { return c.has_z; });

    // Index the queries by grid cells of the halo width: a molecule is listed
    // in every cell its ball of radius `radius` touches, so every core row
    // within `radius` of it finds it in its own cell.
    struct Cell {
        std::int64_t x = 0, y = 0;
        bool operator==(const Cell& o) const { return x == o.x && y == o.y; }
    };
    struct CellHash {
        std::size_t operator()(const Cell& c) const {
            const std::uint64_t h = static_cast<std::uint64_t>(c.x);
            return static_cast<std::size_t>(
                h ^ (static_cast<std::uint64_t>(c.y) * 0x9e3779b97f4a7c15ULL +
                     (h << 6) + (h >> 2)));
        }
    };
    auto cell_of = [halo](double x, double y) {
        return Cell{static_cast<std::int64_t>(std::floor(x / halo)),
                    static_cast<std::int64_t>(std::floor(y / halo))};
    };
    std::unordered_map<Cell, std::vector<int>, CellHash> grid;
    std::unordered_map<std::int64_t, int> far_by_row;
    for (std::size_t u = 0; u < far.size(); ++u) {
        const Far& f = far[u];
        far_by_row[f.input_row] = static_cast<int>(u);
        const std::int64_t ix0 =
            static_cast<std::int64_t>(std::floor((f.x - f.radius) / halo)) - 1;
        const std::int64_t ix1 =
            static_cast<std::int64_t>(std::floor((f.x + f.radius) / halo)) + 1;
        const std::int64_t iy0 =
            static_cast<std::int64_t>(std::floor((f.y - f.radius) / halo)) - 1;
        const std::int64_t iy1 =
            static_cast<std::int64_t>(std::floor((f.y + f.radius) / halo)) + 1;
        for (std::int64_t ix = ix0; ix <= ix1; ++ix)
            for (std::int64_t iy = iy0; iy <= iy1; ++iy)
                grid[Cell{ix, iy}].push_back(static_cast<int>(u));
    }

    // Stream every chunk's rows once: update the k smallest distances of the
    // far molecules listed in the row's cell and record the far molecules'
    // copies (processing row per chunk). No chunk is loaded and no tree is
    // built.
    const int k = nn_id + 1;
    std::vector<std::vector<double>> best(far.size());
    std::vector<std::vector<std::pair<std::int32_t, int>>> copies(phase1.size());
    std::vector<std::int64_t> distance_offsets(phase1.size());
    for (std::size_t c = 0; c < phase1.size(); ++c) {
        const ChunkPhase1Info& info = phase1[c];
        std::vector<std::int32_t> row_offset;
        {
            NbrFile nbr(chunk_nbr_path(dir, info.chunk_id));
            distance_offsets[c] = nbr.header().distance_offset;
            nbr.read(nbr.header().row_offset, 0, info.rows, &row_offset);
        }
        std::vector<std::int32_t> processing_of_store(static_cast<std::size_t>(info.rows));
        for (std::int64_t i = 0; i < info.rows; ++i)
            processing_of_store[static_cast<std::size_t>(
                row_offset[static_cast<std::size_t>(i)])] = static_cast<std::int32_t>(i);
        ChunkRowStream rows(store, info.chunk_id);
        for (std::int32_t row = 0; rows.next(); ++row) {
            const ChunkStoreRow& r = rows.row();
            const auto it = grid.find(cell_of(r.x, r.y));
            if (it == grid.end()) continue;
            if (r.core) {
                for (int u : it->second) {
                    const Far& f = far[static_cast<std::size_t>(u)];
                    const double dx = f.x - r.x;
                    const double dy = f.y - r.y;
                    double squared = dx * dx + dy * dy;
                    if (has_z) {
                        const double dz = f.z - r.z;
                        squared += dz * dz;
                    }
                    const double d = std::sqrt(squared);
                    auto& heap = best[static_cast<std::size_t>(u)];
                    if (static_cast<int>(heap.size()) < k) {
                        heap.push_back(d);
                        std::push_heap(heap.begin(), heap.end());
                    } else if (d < heap.front()) {
                        std::pop_heap(heap.begin(), heap.end());
                        heap.back() = d;
                        std::push_heap(heap.begin(), heap.end());
                    }
                }
            }
            const auto match = far_by_row.find(r.input_row);
            if (match != far_by_row.end()) {
                copies[c].emplace_back(
                    processing_of_store[static_cast<std::size_t>(row)], match->second);
            }
        }
    }

    std::vector<double> kth(far.size());
    for (std::size_t u = 0; u < far.size(); ++u) {
        if (best[u].empty()) continue;
        std::sort(best[u].begin(), best[u].end());
        kth[u] = best[u][std::min<std::size_t>(static_cast<std::size_t>(nn_id),
                                               best[u].size() - 1)];
    }
    std::vector<std::vector<double>>().swap(best);

    // Replace the distance in every chunk that holds the molecule.
    for (std::size_t c = 0; c < phase1.size(); ++c) {
        if (copies[c].empty()) continue;
        const std::string path = chunk_nbr_path(dir, phase1[c].chunk_id);
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        if (!f) throw std::runtime_error("chunk fits: cannot update '" + path + "'");
        for (const auto& [row, u] : copies[c]) {
            const double d = kth[static_cast<std::size_t>(u)];
            f.seekp(distance_offsets[c] +
                    static_cast<std::int64_t>(row) * static_cast<std::int64_t>(sizeof(double)));
            f.write(reinterpret_cast<const char*>(&d), sizeof(d));
        }
        f.flush();
        if (!f) throw std::runtime_error("chunk fits: cannot update '" + path + "'");
    }
    return static_cast<std::int64_t>(far.size());
}

// ============================================================================
// The piece's initial cell centres (several chunks, shared parameters)
// ============================================================================

/// The confidence a molecule needs to be a candidate centre: the threshold of
/// cell_centers_uniformly()'s selection (select_ids_uniformly).
constexpr double kCentreConfidence = 0.25;

/// The sort key of the monolith's selection: the coordinate sum, then the
/// position in the monolith's processing order (the piece's Morton key, then
/// the input row). Every molecule's key is unique (the input row).
struct CentreKey {
    double sum = 0.0;
    std::uint64_t morton = 0;
    std::int64_t input_row = 0;
    bool operator<(const CentreKey& o) const {
        if (sum != o.sum) return sum < o.sum;
        if (morton != o.morton) return morton < o.morton;
        return input_row < o.input_row;
    }
};

/// The piece's processing-order grid: the monolith's spatial_molecule_order()
/// on the piece (its bounding box is the union of the chunks' boxes, its
/// molecules the chunks' core rows).
MoleculeOrderGrid section_order_grid(const std::vector<ChunkPhase1Info>& phase1) {
    if (phase1.empty()) return {};
    BBox bounds = phase1.front().box;
    std::int64_t n = 0;
    for (const auto& c : phase1) {
        bounds.add(c.box);
        n += c.core_rows;
    }
    return molecule_order_grid(bounds, n);
}

std::string chunk_centre_keys_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkCentreKeys, chunk_id);
}

/// The candidate centres of one chunk (its core rows with a confidence of at
/// least 0.25), sorted by their key, into `chunk-<id>.centre-keys`. Returns
/// their number.
std::int64_t write_chunk_centre_keys(const std::string& dir, const ChunkPhase1Info& info,
                                     const MoleculeOrderGrid& grid) {
    const std::vector<double> confidence = [&] {
        const std::string conf_path = chunk_confidence_path(dir, info.chunk_id);
        ScratchReader in(conf_path);
        in.prefix(ScratchKind::ChunkConfidence);
        if (in.bytes() != static_cast<std::int64_t>(sizeof(ScratchPrefix)) +
                              info.rows * static_cast<std::int64_t>(sizeof(double))) {
            throw std::runtime_error("chunk fits: cannot read '" + conf_path + "'");
        }
        return in.get_vector<double>(static_cast<std::size_t>(info.rows), "confidence");
    }();
    std::vector<CentreKey> keys;
    keys.reserve(static_cast<std::size_t>(info.core_rows));
    const ChunkStore store(dir);
    ChunkRowStream rows(store, info.chunk_id);
    std::size_t i = 0;
    while (rows.next()) {
        const ChunkStoreRow& r = rows.row();
        const double conf = confidence[i++];
        if (!r.core || !(conf >= kCentreConfidence)) continue;
        CentreKey key;
        // The monolith sums the molecule's column of the position matrix.
        key.sum = info.has_z ? (r.x + r.y) + r.z : r.x + r.y;
        key.morton = grid.cell > 0.0
            ? molecule_order_key(r.x, r.y, grid.min_x, grid.min_y, grid.cell) : 0;
        key.input_row = r.input_row;
        keys.push_back(key);
    }
    if (static_cast<std::int64_t>(i) != info.rows) {
        throw std::runtime_error("chunk fits: chunk " + std::to_string(info.chunk_id) +
                                 " does not match its confidence file");
    }
    std::sort(keys.begin(), keys.end());
    const std::string path = chunk_centre_keys_path(dir, info.chunk_id);
    ScratchWriter out(path, std::size_t{1} << 16);
    out.prefix(ScratchKind::ChunkCentreKeys);
    for (const CentreKey& k : keys) {
        out.put(k.sum);
        out.put(k.morton);
        out.put(k.input_row);
    }
    out.set_expected_bytes(static_cast<std::int64_t>(sizeof(ScratchPrefix)) +
                           static_cast<std::int64_t>(keys.size()) * 24);
    out.commit();
    return static_cast<std::int64_t>(keys.size());
}

/// A buffered reader of a `.centre-keys` file.
class CentreKeyStream {
public:
    explicit CentreKeyStream(const std::string& path)
        : path_(path), in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("chunk fits: cannot read '" + path + "'");
        read_scratch_prefix(in_, ScratchKind::ChunkCentreKeys, path);
        std::error_code ec;
        const auto bytes = static_cast<std::int64_t>(fs::file_size(path, ec));
        if (ec || bytes < static_cast<std::int64_t>(sizeof(ScratchPrefix)) ||
            (bytes - static_cast<std::int64_t>(sizeof(ScratchPrefix))) % kRecord != 0) {
            throw std::runtime_error("chunk fits: '" + path + "' is truncated");
        }
        remaining_ = bytes - static_cast<std::int64_t>(sizeof(ScratchPrefix));
    }
    bool next() {
        if (pos_ == size_) {
            if (remaining_ == 0) return false;
            const std::size_t want = static_cast<std::size_t>(
                std::min<std::int64_t>(static_cast<std::int64_t>(kBlock * kRecord), remaining_));
            buffer_.resize(want);
            in_.read(buffer_.data(), static_cast<std::streamsize>(want));
            size_ = static_cast<std::size_t>(in_.gcount());
            pos_ = 0;
            if (size_ == 0 || size_ % kRecord != 0) {
                throw std::runtime_error("chunk fits: '" + path_ + "' is truncated");
            }
        }
        std::memcpy(&key_.sum, buffer_.data() + pos_, sizeof(key_.sum));
        std::memcpy(&key_.morton, buffer_.data() + pos_ + 8, sizeof(key_.morton));
        std::memcpy(&key_.input_row, buffer_.data() + pos_ + 16, sizeof(key_.input_row));
        pos_ += kRecord;
        remaining_ -= kRecord;
        return true;
    }
    const CentreKey& key() const { return key_; }

private:
    static constexpr std::size_t kRecord = 24;
    static constexpr std::size_t kBlock = 1 << 15;
    std::string path_;
    std::ifstream in_;
    std::vector<char> buffer_;
    std::size_t pos_ = 0;
    std::size_t size_ = 0;
    std::int64_t remaining_ = 0;
    CentreKey key_;
};

/// The piece's initial cell centres, exactly the ones a monolith run of the
/// piece places: cell_centers_uniformly() takes the molecules with a
/// confidence of at least 0.25, sorts them by the sum of their coordinates
/// (ties: the processing order) and picks `n_cells_init` evenly spaced ranks.
/// The chunks' sorted candidates are merged, so no chunk holds another one's.
/// Writes `centres-<component>.bin` and returns, per chunk, the centres among
/// its rows (core and halo): the chunk's n_cells_init.
std::map<int, int> write_section_centres(const std::string& dir, int section,
                                       const std::vector<ChunkPhase1Info>& phase1,
                                       int n_cells_init, std::int64_t* n_candidates) {
    const MoleculeOrderGrid grid = section_order_grid(phase1);
    std::int64_t hc = 0;
    for (const auto& info : phase1) hc += write_chunk_centre_keys(dir, info, grid);
    if (n_candidates) *n_candidates = hc;

    // The ranks of select_ids_uniformly(): round(i (hc - 1) / (n - 1)).
    std::int64_t n = n_cells_init;
    if (hc < n) {
        spdlog::warn("Section {}: n_cells_init={} is larger than the {} molecules with confidence "
                     ">= {}; all of them are initial centres.", section, n_cells_init, hc,
                     kCentreConfidence);
        n = hc;
    }
    std::vector<std::pair<std::int64_t, std::int64_t>> centres;  // (input row, rank)
    centres.reserve(static_cast<std::size_t>(std::max<std::int64_t>(n, 0)));
    if (n > 0) {
        std::vector<std::unique_ptr<CentreKeyStream>> streams;
        using Head = std::pair<CentreKey, std::size_t>;
        auto later = [](const Head& a, const Head& b) { return b.first < a.first; };
        std::vector<Head> heap;
        for (const auto& info : phase1) {
            streams.push_back(std::make_unique<CentreKeyStream>(
                chunk_centre_keys_path(dir, info.chunk_id)));
            if (streams.back()->next()) heap.emplace_back(streams.back()->key(), streams.size() - 1);
        }
        std::make_heap(heap.begin(), heap.end(), later);
        std::int64_t rank = 0;
        std::int64_t i = 0;
        auto target = [&](std::int64_t k) -> std::int64_t {
            if (n == 1) return 0;
            return static_cast<std::int64_t>(std::round(
                static_cast<double>(k) * static_cast<double>(hc - 1) / static_cast<double>(n - 1)));
        };
        std::int64_t next_target = target(0);
        while (!heap.empty() && i < n) {
            std::pop_heap(heap.begin(), heap.end(), later);
            const Head head = heap.back();
            heap.pop_back();
            if (rank == next_target) {
                centres.emplace_back(head.first.input_row, i);
                ++i;
                if (i < n) next_target = target(i);
            }
            ++rank;
            if (streams[head.second]->next()) {
                heap.emplace_back(streams[head.second]->key(), head.second);
                std::push_heap(heap.begin(), heap.end(), later);
            }
        }
    }
    for (const auto& info : phase1) remove_if_exists(chunk_centre_keys_path(dir, info.chunk_id));
    std::sort(centres.begin(), centres.end());

    const std::string path = chunk_section_centres_path(dir, section);
    {
        const std::int64_t count = static_cast<std::int64_t>(centres.size());
        ScratchWriter out(path, std::size_t{1} << 16);
        out.prefix(ScratchKind::SectionCentres);
        out.put(count);
        for (const auto& [row, rank] : centres) {
            out.put(row);
            out.put(rank);
        }
        out.set_expected_bytes(static_cast<std::int64_t>(sizeof(ScratchPrefix)) + 8 +
                               count * 16);
        out.commit();
    }

    // Each chunk's share: the centres among its core and halo rows, which is
    // the monolith's density of initial cells over everything the chunk runs.
    std::map<int, int> per_chunk;
    const ChunkStore centre_store(dir);
    for (const auto& info : phase1) {
        ChunkRowStream rows(centre_store, info.chunk_id);
        int count = 0;
        while (rows.next()) {
            const auto it = std::lower_bound(
                centres.begin(), centres.end(), std::make_pair(rows.row().input_row,
                                                               std::int64_t{0}));
            if (it != centres.end() && it->first == rows.row().input_row) ++count;
        }
        per_chunk[info.chunk_id] = count;
    }
    return per_chunk;
}

}  // namespace

// ============================================================================
// Public entry points
// ============================================================================

std::string chunk_nbr_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkNbr, chunk_id);
}

/// Test-only: build one chunk's compact image from an edge list (src < dst,
/// sorted by (src, dst)), write it as the cache stores it, read it back and
/// compare the two images bit for bit. The synthetic case is the one the
/// fixture chunks are too small for: escaped deltas, escaped back-offsets, the
/// long rows that interleave their back-offsets, a row of more than 127
/// entries (the wide record counts) and all-unit rows. `detail` says what
/// differed when the result is false.
bool graph_image_round_trip_for_tests(std::int64_t n_rows,
                                     const std::vector<std::int32_t>& src,
                                     const std::vector<std::int32_t>& dst,
                                     const std::vector<double>& weights,
                                     std::string* detail) {
    auto fail = [&](const std::string& what) {
        if (detail != nullptr) *detail = what;
        return false;
    };
    if (src.size() != dst.size() || src.size() != weights.size())
        return fail("the edge list's arrays have different sizes");
    const auto n_edges = static_cast<std::int64_t>(src.size());
    GraphImage image;
    try {
        image = build_graph_image(n_rows, src.data(), dst.data(), weights.data(), n_edges);
    } catch (const std::exception& e) {
        return fail(std::string("the writer threw: ") + e.what());
    }
    static std::atomic<std::uint64_t> counter{0};
    std::random_device random;
    const std::string tmp =
        (fs::temp_directory_path() /
         ("baysor_graph_round_trip_" + std::to_string(random()) + "_" +
          std::to_string(counter.fetch_add(1)) + ".bin"))
            .string();
    EncodedGraphHeader h;
    {
        std::vector<std::uint8_t> core(static_cast<std::size_t>(n_rows), 1);
        for (std::int64_t i = 0; i < n_rows; i += 3) core[static_cast<std::size_t>(i)] = 0;
        try {
            ScratchWriter out(tmp, std::size_t{1} << 20);
            layout_graph_image(0, n_rows, core, image, &h);
            write_graph_image_body(out, n_rows, core, image, h);
            out.commit();
        } catch (const std::exception&) {
            return fail("cannot write the scratch file");
        }
        std::error_code ec;
        fs::remove(tmp + ".tmp", ec);
    }
    GraphArrays read;
    std::vector<std::uint8_t> core;
    {
        std::ifstream in(tmp, std::ios::binary);
        if (!in) return fail("cannot open the scratch file");
        std::vector<std::uint8_t> bytes;
        std::vector<double> table;
        read_graph_image(in, tmp, h, &core, &read, &bytes, &table);
        in.close();
    }
    std::error_code ec;
    fs::remove(tmp, ec);
    const GraphArrays& written = image.arrays;
    if (read.n != written.n || read.nnz != written.nnz ||
        read.max_degree != written.max_degree ||
        read.wide_counts != written.wide_counts)
        return fail("the image headers differ");
    if (read.records != written.records) return fail("the records differ");
    if (read.words != written.words) return fail("the words differ");
    // The builder keeps one spare slot after the last one.
    if (static_cast<std::int64_t>(read.weights.size()) != image.n_slots + 1 ||
        written.weights.size() < read.weights.size())
        return fail("the weight counts differ");
    for (std::size_t k = 0; k < read.weights.size(); ++k) {
        if (std::memcmp(&read.weights[k], &written.weights[k], sizeof(double)) != 0)
            return fail("weight " + std::to_string(k) + " differs");
    }
    if (core.size() != static_cast<std::size_t>(n_rows)) return fail("the core flags differ");
    for (std::int64_t i = 0; i < n_rows; i += 3) {
        if (core[static_cast<std::size_t>(i)] != 0) return fail("the core flags differ");
    }
    return true;
}

ChunkEmDataBytes mrf_fit_data_bytes(const std::string& dir, int chunk_id,
                                    std::int64_t core_rows, int n_genes) {
    ChunkEmDataBytes out;
    std::error_code ec;
    MrfFitGraphHeader header;
    if (!read_mrf_fit_graph_header(chunk_mrf_fit_graph_path(dir, chunk_id), &header)) return out;
    const std::int64_t graph_stream = static_cast<std::int64_t>(
        fs::file_size(chunk_mrf_fit_graph_path(dir, chunk_id), ec));
    const std::int64_t input_stream = static_cast<std::int64_t>(
        fs::file_size(chunk_mrf_input_path(dir, chunk_id), ec));
    out.stream_bytes = graph_stream + input_stream;
    out.resident_bytes =
        mrf_fit_graph_image_bytes(header) + mrf_input_bytes(header.n_rows) +
        core_rows * static_cast<std::int64_t>(sizeof(NarrowMoleculeIndex)) +
        (n_genes + 1) * static_cast<std::int64_t>(sizeof(std::int64_t));
    return out;
}

ChunkEmDataBytes noise_fit_data_bytes(const std::string& dir, int chunk_id) {
    ChunkEmDataBytes out;
    NoiseFitCacheHeader header;
    if (!read_noise_fit_cache_header(chunk_noise_cache_path(dir, chunk_id), &header)) return out;
    out.stream_bytes = header.file_bytes;
    out.resident_bytes = noise_fit_cache_resident_bytes(
        header, (header.flags & kNoiseFitCacheHasPrior) != 0);
    return out;
}

std::string chunk_confidence_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkConfidence, chunk_id);
}

std::string chunk_noise_cache_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkNoiseCache, chunk_id);
}

std::string chunk_mrf_input_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkMrfInput, chunk_id);
}

std::string chunk_mrf_fit_graph_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkMrfFitGraph, chunk_id);
}

std::string chunk_mrf_probabilities_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkMrfProbabilities, chunk_id);
}

std::string chunk_labels_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkLabels, chunk_id);
}

std::string chunk_section_params_path(const std::string& dir, int section) {
    return scratch_path(dir, ScratchKind::SectionParams, section);
}

std::vector<double> chunk_phase1_distances(const std::string& dir, int chunk_id) {
    NbrFile file(chunk_nbr_path(dir, chunk_id));
    std::vector<double> distances;
    file.read(file.header().distance_offset, 0, file.header().n_rows, &distances);
    return distances;
}

std::string chunk_section_centres_path(const std::string& dir, int section) {
    return scratch_path(dir, ScratchKind::SectionCentres, section);
}

std::vector<SectionCentre> read_section_centres(const std::string& path) {
    ScratchReader in(path);
    in.prefix(ScratchKind::SectionCentres);
    const std::int64_t count = in.get<std::int64_t>("the centre count");
    if (count < 0 ||
        in.bytes() != static_cast<std::int64_t>(sizeof(ScratchPrefix)) + 8 + count * 16) {
        throw std::runtime_error("chunk fits: '" + path + "' is not a centres file");
    }
    std::vector<SectionCentre> out(static_cast<std::size_t>(count));
    for (auto& c : out) {
        c.input_row = in.get<std::int64_t>("a centre row");
        c.rank = in.get<std::int64_t>("a centre rank");
    }
    return out;
}


ChunkEdgeFile load_chunk_edge_file(const std::string& dir, int chunk_id) {
    NbrFile nbr(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = nbr.header();
    ChunkEdgeFile out;
    out.n_rows = h.n_rows;
    out.n_core = h.n_core;
    nbr.read(h.core_offset, 0, h.n_rows, &out.core);
    read_unfiltered_edges(dir, chunk_id, &out);
    return out;
}

Eigen::MatrixXd chunk_gene_pair_matrix_dense(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles, int dense_whitening_max_genes) {
    if (chunks.empty()) return {};
    return chunk_gene_pair_matrix_dense_impl(dir, chunks, quantiles, dense_whitening_max_genes);
}

Eigen::SparseMatrix<double> chunk_gene_pair_matrix_sparse(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles) {
    if (chunks.empty()) return {};
    return chunk_gene_pair_matrix_sparse_impl(dir, chunks, quantiles);
}

int section_n_cells_init(std::int64_t n_molecules,
                       const std::vector<std::int64_t>& prior_counts,
                       int min_molecules_per_cell) {
    int inferred = default_param_value("n_cells_init", min_molecules_per_cell, n_molecules);
    if (prior_counts.size() <= 1) return inferred;
    const std::int64_t unassigned = prior_counts[0];
    int active = 0;
    for (std::size_t label = 1; label < prior_counts.size(); ++label) {
        if (prior_counts[label] > 0) ++active;
    }
    if (active <= 0) return inferred;
    constexpr double prior_segment_multiplier = 2.25;
    constexpr double unassigned_multiplier = 2.0;
    int prior_based = static_cast<int>(std::ceil(
        prior_segment_multiplier * static_cast<double>(active) +
        unassigned_multiplier * static_cast<double>(unassigned) /
            std::max(min_molecules_per_cell, 1)));
    prior_based = std::max(prior_based, active);
    return std::min(inferred, prior_based);
}

namespace {

std::vector<ChunkPhase1Info> write_chunk_phase1_impl(const std::string& dir,
                                                     const std::vector<int>& chunk_ids,
                                                     int nn_id, Phase1Memory* keep) {
    ChunkStore store(dir);
    std::vector<ChunkPhase1Info> out;
    out.reserve(chunk_ids.size());
    for (int chunk_id : chunk_ids) {
        std::int64_t rows = 0;
        int section = 0;
        for (const auto& c : store.meta().chunks) {
            if (c.id == chunk_id) {
                rows = c.core_rows + c.halo_rows;
                section = c.section;
            }
        }
        if (rows <= 0) {
            throw std::runtime_error("chunk fits: the store has no chunk " + std::to_string(chunk_id));
        }
        const MemoryStage stage("phase 1", section, chunk_id, rows);
        out.push_back(phase1_one(dir, store, chunk_id, nn_id, keep));
    }
    return out;
}

}  // namespace

std::vector<ChunkPhase1Info> write_chunk_phase1(const std::string& dir,
                                                const std::vector<int>& chunk_ids,
                                                int nn_id) {
    return write_chunk_phase1_impl(dir, chunk_ids, nn_id, nullptr);
}

double section_normalization_factor(const std::vector<ChunkPhase1Info>& chunks) {
    if (chunks.empty()) return 1.0;
    bool has_z = false;
    BBox bounds = chunks[0].box;
    double z_min = chunks[0].z_min, z_max = chunks[0].z_max;
    for (const auto& c : chunks) {
        has_z = has_z || c.has_z;
        bounds.add(c.box);
        z_min = std::min(z_min, c.z_min);
        z_max = std::max(z_max, c.z_max);
    }
    const double x_min = bounds.x_min, x_max = bounds.x_max;
    const double y_min = bounds.y_min, y_max = bounds.y_max;
    double mx = std::max(x_max - x_min, y_max - y_min);
    if (has_z) mx = std::max(mx, z_max - z_min);
    return mx > 0.0 ? mx * 1.1 : 1.0;
}

namespace {

/// One stream's exact counts: the fine histogram and the exact values of the
/// bins a collect pass has read. A bin's membership is decided by the same
/// `histogram_bin` that counted it, so a value counted into a bin is collected
/// in it (the guarantee of `impl-quantile-fix.md`).
class StreamBins {
public:
    void set_counts(const std::vector<std::uint64_t>& counts) {
        prefix_.assign(counts.size() + 1, 0);
        for (std::size_t b = 0; b < counts.size(); ++b)
            prefix_[b + 1] = prefix_[b] + static_cast<std::int64_t>(counts[b]);
        total_ = prefix_.back();
        flags_.assign(counts.size(), 0);
    }

    std::int64_t total() const { return total_; }
    std::int64_t count_in(std::int64_t bin) const {
        return prefix_[static_cast<std::size_t>(bin) + 1] - prefix_[static_cast<std::size_t>(bin)];
    }
    /// The number of values below the whole bin.
    std::int64_t below(std::int64_t bin) const { return prefix_[static_cast<std::size_t>(bin)]; }
    bool pending() const { return !requested_.empty(); }
    bool failed() const { return fail_; }
    void fail() { fail_ = true; }

    /// The bin of a rank (0-based) of the stream.
    bool bin_of_rank(std::int64_t k, std::int64_t* bin) const {
        if (k < 0 || k >= total_) return false;
        const auto it = std::upper_bound(prefix_.begin(), prefix_.end(), k);
        *bin = static_cast<std::int64_t>(it - prefix_.begin()) - 1;
        return true;
    }

    /// The interval of the interpolation of two order statistics: the union of
    /// their bins.
    bool bin_bracket(std::int64_t k_lo, std::int64_t k_hi, double* lo, double* hi) const {
        std::int64_t a = 0, b = 0;
        if (!bin_of_rank(k_lo, &a) || !bin_of_rank(k_hi, &b)) return false;
        *lo = bin_log_lo(std::min(a, b));
        *hi = bin_log_hi(std::max(a, b));
        return true;
    }

    /// Collect the bin's values in the next pass (as distinct values with
    /// counts above the cap). A no-op for an empty or collected bin.
    void request_bin(std::int64_t bin) {
        if (bin < 0 || bin >= kHistogramBins) return;
        if (count_in(bin) == 0 || flags_[static_cast<std::size_t>(bin)] != 0 ||
            cells_.count(bin) != 0)
            return;
        flags_[static_cast<std::size_t>(bin)] = count_in(bin) > kCollectCap ? kDistinct : kCollect;
        requested_.push_back(bin);
    }

    void request_rank(std::int64_t k) {
        std::int64_t bin = 0;
        if (!bin_of_rank(k, &bin)) {
            fail_ = true;
            return;
        }
        request_bin(bin);
    }

    /// Collect every bin overlapping [lo, hi] (a bin of margin at each end).
    void request_range(double lo, double hi) {
        if (!(lo < hi)) return;
        if (hi <= kLogLo || lo >= kLogHi) return;
        const std::int64_t first = histogram_bin(std::max(lo, kLogLo));
        const std::int64_t last = histogram_bin(std::min(hi, nextafter(kLogHi, kLogLo)));
        for (std::int64_t bin = std::max<std::int64_t>(0, first - 1);
             bin <= std::min<std::int64_t>(kHistogramBins - 1, last + 1); ++bin)
            request_bin(bin);
    }

    /// Ask for the values within [low, high] of an origin known to lie in
    /// [origin_lo, origin_hi] (the MAD candidates and their counting bins):
    /// an origin's negative side spans [origin - high, origin - low], so the
    /// union over the origins is [origin_lo - high, origin_hi - low] (and the
    /// positive side [origin_lo + low, origin_hi + high]).
    void request_magnitude_window(double origin_lo, double origin_hi, double low,
                                  double high) {
        request_range(origin_lo - high, origin_hi - low);
        request_range(origin_lo + low, origin_hi + high);
    }

    /// Collect the value's bin in the next pass (for a count that needs it).
    void request_at(double logv) {
        if (logv <= kLogLo || logv >= kLogHi) return;
        request_bin(histogram_bin(logv));
    }

    /// The exact value of the rank, or false when its bin is not collected.
    bool order_stat(std::int64_t k, double* logv, double* raw) const {
        std::int64_t bin = 0;
        if (!bin_of_rank(k, &bin)) return false;
        const auto it = cells_.find(bin);
        if (it == cells_.end()) return false;
        const Cell& cell = it->second;
        const std::int64_t at = k - below(bin);
        std::size_t index = static_cast<std::size_t>(at);
        if (!cell.cum.empty()) {
            // A distinct-value cell: the value whose run holds the rank.
            index = static_cast<std::size_t>(
                std::upper_bound(cell.cum.begin(), cell.cum.end(),
                                 static_cast<std::uint64_t>(at)) - cell.cum.begin());
        }
        if (at < 0 || index >= cell.values.size()) return false;
        *logv = cell.values[index].first;
        *raw = cell.values[index].second;
        return true;
    }

    /// The collect sink of a pass: keep a value of a requested bin.
    void offer(double logv, double raw) {
        const std::int64_t bin = histogram_bin(logv);
        const std::uint8_t f = flags_[static_cast<std::size_t>(bin)];
        if (f == 0) return;
        Cell& cell = pass_[bin];
        if (f == kCollect) {
            cell.values.emplace_back(logv, raw);
            return;
        }
        std::uint64_t bits = 0;
        std::memcpy(&bits, &raw, sizeof(bits));
        const auto inserted = cell.repeats.try_emplace(bits, 0);
        ++inserted.first->second;
        if (!inserted.second) return;
        if (static_cast<std::int64_t>(cell.values.size()) >= kCollectCap) {
            fail_ = true;
            return;
        }
        cell.values.emplace_back(logv, raw);
    }

    /// Sort what the pass collected and check it against the counts (the
    /// counting index and the collect sink select the same values by
    /// construction). False when a bin's values do not match its count.
    bool finish_pass() {
        bool complete = !fail_;
        for (const std::int64_t bin : requested_) {
            auto it = pass_.find(bin);
            if (it == pass_.end()) {
                complete = false;
                continue;
            }
            Cell& cell = it->second;
            // (log value, raw value): the order of the raw values (log10 is
            // monotone), ties in the log broken by the value itself.
            std::sort(cell.values.begin(), cell.values.end());
            std::int64_t size = static_cast<std::int64_t>(cell.values.size());
            if (flags_[static_cast<std::size_t>(bin)] == kDistinct) {
                // The run lengths of the distinct values, in order.
                std::uint64_t total = 0;
                cell.cum.reserve(cell.values.size());
                for (const auto& value : cell.values) {
                    std::uint64_t bits = 0;
                    std::memcpy(&bits, &value.second, sizeof(bits));
                    total += cell.repeats[bits];
                    cell.cum.push_back(total);
                }
                std::unordered_map<std::uint64_t, std::uint64_t>().swap(cell.repeats);
                size = static_cast<std::int64_t>(total);
            }
            if (size != count_in(bin)) complete = false;
            flags_[static_cast<std::size_t>(bin)] = 0;
            cells_.emplace(bin, std::move(cell));
        }
        requested_.clear();
        pass_.clear();
        return complete;
    }

    /// Values with a log below `t` (`strict`) or at most `t`; false when the
    /// bin the count needs is not collected (it is requested).
    bool count(double t, bool strict, std::int64_t* out) {
        if (t <= kLogLo) {
            *out = 0;
            return true;
        }
        if (t >= kLogHi) {
            *out = total_;
            return true;
        }
        const std::int64_t bin = histogram_bin(t);
        std::int64_t n = below(bin);
        if (count_in(bin) != 0) {
            const auto it = cells_.find(bin);
            if (it == cells_.end()) {
                request_bin(bin);
                return false;
            }
            const auto& values = it->second.values;
            const std::int64_t position = static_cast<std::int64_t>(
                strict ? std::lower_bound(values.begin(), values.end(),
                                          std::make_pair(t, -std::numeric_limits<double>::infinity())) -
                             values.begin()
                       : std::upper_bound(values.begin(), values.end(),
                                          std::make_pair(t, std::numeric_limits<double>::infinity())) -
                             values.begin());
            n += weight_below(it->second, position);
        }
        *out = n;
        return true;
    }

    bool count_lt(double t, std::int64_t* out) { return count(t, true, out); }

    /// The exact number of values within a distance `t` of `origin` (the MAD's
    /// count): whole bins from the prefix, the two edge bins by bisection plus
    /// a check of the values within an ulp of the window's edges.
    bool magnitude_count(double origin, double t, std::int64_t* out) {
        if (!(t >= 0.0)) {
            *out = 0;
            return true;
        }
        const double lo = origin - t;
        const double hi = origin + t;
        if (hi < kLogLo || lo > kLogHi) {
            *out = 0;
            return true;
        }
        const std::int64_t first = histogram_bin(std::max(lo, kLogLo));
        const std::int64_t last = histogram_bin(std::min(hi, nextafter(kLogHi, kLogLo)));
        std::int64_t inner_first = first;
        while (inner_first <= last && !(bin_log_lo(inner_first) > lo)) ++inner_first;
        std::int64_t inner_last = last;
        while (inner_last >= first && !(bin_log_hi(inner_last) < hi)) --inner_last;
        std::int64_t n = 0;
        if (inner_last >= inner_first) n += below(inner_last + 1) - below(inner_first);
        for (std::int64_t bin = first; bin <= last; ++bin) {
            if (bin >= inner_first && bin <= inner_last) continue;
            if (count_in(bin) == 0) continue;
            const auto it = cells_.find(bin);
            if (it == cells_.end()) {
                request_bin(bin);
                return false;
            }
            n += edge_bin_count(it->second, origin, t);
        }
        *out = n;
        return true;
    }

    /// The k-th (0-based) smallest distance from `origin` over the stream: the
    /// deviations stream's order statistic. The values whose distance lies in
    /// the bracketed window must have been collected; otherwise this asks for
    /// the missing bins and returns false.
    bool magnitude_stat(double origin, std::int64_t k, double low, double high, double* out) {
        if (k < 0 || k >= total_) return false;
        std::vector<double> candidates;
        for (const auto& entry : cells_) {
            for (const auto& value : entry.second.values) {
                const double t = std::abs(value.first - origin);
                if (t < low || t > high) continue;
                candidates.push_back(t);
            }
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        for (double t : candidates) {
            std::int64_t n = 0;
            if (!magnitude_count(origin, t, &n)) {
                request_at(origin - t);
                request_at(origin + t);
                return false;
            }
            if (n > k) {
                *out = t;
                return true;
            }
        }
        return false;
    }

    /// The conservative bracket [low, high] of the k-th smallest distance from
    /// an origin that is known only to lie in [origin_lo, origin_hi]: the
    /// smallest window whose possibly-inside count reaches k + 1 and the
    /// smallest whose certainly-inside count does, by bin widths.
    bool magnitude_bracket(double origin_lo, double origin_hi, std::int64_t k,
                           double* low, double* high) const {
        const double width = bin_log_hi(0) - bin_log_lo(0);
        const std::int64_t max_step =
            static_cast<std::int64_t>((kLogHi - kLogLo) / width) + 1;
        auto upper_at = [&](std::int64_t step) {
            std::int64_t lower = 0, upper = 0;
            const double t = static_cast<double>(step) * width;
            bin_bounds(origin_lo - t, origin_hi + t, &lower, &upper);
            return upper;
        };
        auto lower_at = [&](std::int64_t step) {
            std::int64_t lower = 0, upper = 0;
            const double t = static_cast<double>(step) * width;
            bin_bounds(origin_hi - t, origin_lo + t, &lower, &upper);
            return lower;
        };
        std::int64_t lo_step = 0, hi_step = max_step;
        while (lo_step < hi_step) {
            const std::int64_t mid = lo_step + (hi_step - lo_step + 1) / 2;
            if (upper_at(mid) <= k) lo_step = mid; else hi_step = mid - 1;
        }
        if (upper_at(lo_step) > k) return false;
        if (lower_at(max_step) <= k) return false;
        std::int64_t a = 0, b = max_step;
        while (a < b) {
            const std::int64_t mid = a + (b - a) / 2;
            if (lower_at(mid) > k) b = mid; else a = mid + 1;
        }
        *low = static_cast<double>(std::max<std::int64_t>(0, lo_step - 1)) * width;
        *high = static_cast<double>(a + 1) * width;
        return *high >= *low;
    }

    /// The number of values certainly below `t`: the bins whose whole range
    /// ends at or before `t` (a value is in bin b only when b is the bin of its
    /// log, so a bin that ends before t holds none of the values at or above t).
    std::int64_t certainly_below(double t) const {
        if (t <= kLogLo) return 0;
        if (t >= kLogHi) return total_;
        std::int64_t bin = histogram_bin(t);
        while (bin > 0 && bin_log_hi(bin - 1) > t) --bin;
        return below(bin);
    }

    /// The number of values that may be below `t`: every bin that starts
    /// before it.
    std::int64_t possibly_below(double t) const {
        if (t <= kLogLo) return 0;
        if (t >= kLogHi) return total_;
        std::int64_t bin = histogram_bin(t);
        while (bin + 1 < kHistogramBins && bin_log_lo(bin + 1) < t) ++bin;
        return below(bin + 1);
    }

private:
    static constexpr std::uint8_t kCollect = 1;
    static constexpr std::uint8_t kDistinct = 2;

    /// The collected values of one bin, sorted by (log, raw). A distinct-value
    /// cell keeps one entry per value and `cum`, the cumulative run lengths;
    /// `repeats` counts them while its pass runs.
    struct Cell {
        std::vector<std::pair<double, double>> values;
        std::vector<std::uint64_t> cum;
        std::unordered_map<std::uint64_t, std::uint64_t> repeats;
    };

    /// The values guaranteed (whole bins inside) and possible (bins
    /// overlapping) in [lo, hi].
    void bin_bounds(double lo, double hi, std::int64_t* lower, std::int64_t* upper) const {
        *lower = 0;
        *upper = 0;
        if (!(lo < hi)) return;
        if (hi <= kLogLo || lo >= kLogHi) return;
        const std::int64_t first = histogram_bin(std::max(lo, kLogLo));
        const std::int64_t last = histogram_bin(std::min(hi, nextafter(kLogHi, kLogLo)));
        std::int64_t inner_first = first;
        std::int64_t inner_last = last;
        if (bin_log_lo(first) < lo) ++inner_first;
        if (bin_log_hi(last) > hi) --inner_last;
        if (inner_last >= inner_first) *lower = below(inner_last + 1) - below(inner_first);
        *upper = below(last + 1) - below(first);
    }

    /// The number of values (not distinct values) before `position` of a
    /// collected cell.
    static std::int64_t weight_below(const Cell& cell, std::int64_t position) {
        if (cell.cum.empty()) return position;
        return position <= 0 ? 0
                             : static_cast<std::int64_t>(cell.cum[static_cast<std::size_t>(position) - 1]);
    }

    /// The values of one collected bin that the candidate rule accepts
    /// (`|log - origin| <= t`): a bisection, then the values within a few ulps
    /// of the window's edges, where the rounding of `origin +/- t` can move one
    /// across, are tested one by one.
    static std::int64_t edge_bin_count(const Cell& cell, double origin, double t) {
        const auto& values = cell.values;
        const auto weight = [&](std::size_t i) -> std::int64_t {
            if (cell.cum.empty()) return 1;
            return static_cast<std::int64_t>(cell.cum[i] - (i == 0 ? 0 : cell.cum[i - 1]));
        };
        const double lo = origin - t;
        const double hi = origin + t;
        const auto lower = std::lower_bound(
            values.begin(), values.end(),
            std::make_pair(lo, -std::numeric_limits<double>::infinity()));
        const auto upper = std::upper_bound(
            values.begin(), values.end(),
            std::make_pair(hi, std::numeric_limits<double>::infinity()));
        std::int64_t n = weight_below(cell, upper - values.begin()) -
                         weight_below(cell, lower - values.begin());
        // The first and last few of the bisected range: an entry that the exact
        // rule rejects can only sit within an ulp of the window's edge.
        for (auto it = lower; it != upper && it != lower + 8; ++it) {
            if (!(std::abs(it->first - origin) <= t))
                n -= weight(static_cast<std::size_t>(it - values.begin()));
        }
        for (auto it = upper; it != lower && it != upper - 8; --it) {
            const auto prev = std::prev(it);
            if (!(std::abs(prev->first - origin) <= t))
                n -= weight(static_cast<std::size_t>(prev - values.begin()));
        }
        // Just outside: entries the rule accepts (again within an ulp only).
        for (auto it = lower; it != values.begin() && lower - it <= 8; --it) {
            if (!(std::abs(std::prev(it)->first - origin) <= t)) break;
            n += weight(static_cast<std::size_t>(std::prev(it) - values.begin()));
        }
        for (auto it = upper; it != values.end() && it - upper <= 8; ++it) {
            if (!(std::abs(it->first - origin) <= t)) break;
            n += weight(static_cast<std::size_t>(it - values.begin()));
        }
        return n;
    }

    std::vector<std::int64_t> prefix_;
    std::int64_t total_ = 0;
    std::vector<std::uint8_t> flags_;  ///< the bins the pass in flight collects
    std::vector<std::int64_t> requested_;
    bool fail_ = false;
    std::unordered_map<std::int64_t, Cell> cells_;  ///< the collected bins
    std::unordered_map<std::int64_t, Cell> pass_;   ///< the pass in flight
};

}  // namespace

ChunkQuantiles compute_chunk_quantiles_of_edges(const std::string& dir,
                                                const std::vector<ChunkPhase1Info>& chunks,
                                                double section_factor) {
    const auto t0 = clock_type::now();
    ChunkQuantiles out;
    out.normalization_factor = section_factor;
    int passes = 0;

    // ---------------------------------------------------------------- pass 1
    std::vector<std::uint64_t> distance_counts(kHistogramBins, 0);
    std::vector<std::uint64_t> length_counts(kHistogramBins, 0);
    std::int64_t n_distances = 0, n_edges = 0;
    walk_chunk_values(dir, chunks, section_factor,
        [&](double logv, double) {
            ++distance_counts[static_cast<std::size_t>(histogram_bin(logv))];
            ++n_distances;
        },
        [&](double logv, double) {
            ++length_counts[static_cast<std::size_t>(histogram_bin(logv))];
            ++n_edges;
        });
    ++passes;
    out.n_distances = n_distances;
    out.n_edges = n_edges;
    if (n_distances == 0) throw std::runtime_error("chunk fits: the section has no molecule");
    if (n_edges == 0) throw std::runtime_error("chunk fits: the section has no graph edge");

    StreamBins distance_bins;
    StreamBins length_bins;
    distance_bins.set_counts(distance_counts);
    length_bins.set_counts(length_counts);
    std::vector<std::uint64_t>().swap(distance_counts);
    std::vector<std::uint64_t>().swap(length_counts);

    const QuantileInterpolation q10_ranks = quantile_interpolation(n_distances, 0.1);
    const QuantileInterpolation q90_ranks = quantile_interpolation(n_distances, 0.9);
    const QuantileInterpolation q30_ranks = quantile_interpolation(n_edges, 0.3);
    // The median of the log lengths, and the MAD: the median of the
    // deviations from it, which has the same ranks.
    const QuantileInterpolation median_ranks = quantile_interpolation(n_edges, 0.5);
    constexpr double kMadScale = 2.0 * 1.4826;

    // The conservative plan that needs only the histogram: the median's bin
    // interval and the MAD's certified window from the counts. Registering
    // them before the first collect pass lets one pass serve the plain ranks
    // and the derived values. A stream whose whole range is one bin (all
    // values equal) cannot certify this bracket; its exact median, collected
    // by the first pass, gives a point interval that can.
    auto plan_bracket = [&](double lo, double hi, double* low, double* high) {
        if (!length_bins.magnitude_bracket(lo, hi, median_ranks.lo, low, high)) return false;
        // The MAD interpolates two order statistics; each needs its own
        // certified bracket (adjacent ranks can straddle a window's edge).
        if (median_ranks.hi != median_ranks.lo) {
            double hi_low = 0.0, hi_high = 0.0;
            if (!length_bins.magnitude_bracket(lo, hi, median_ranks.hi, &hi_low, &hi_high))
                return false;
            *low = std::min(*low, hi_low);
            *high = std::max(*high, hi_high);
        }
        return true;
    };
    bool bracket_ready = false;
    double origin_lo = 0.0, origin_hi = 0.0;
    double mad_window_low = 0.0, mad_window_high = 0.0;
    if (length_bins.bin_bracket(median_ranks.lo, median_ranks.hi, &origin_lo, &origin_hi))
        bracket_ready = plan_bracket(origin_lo, origin_hi, &mad_window_low, &mad_window_high);

    double q10 = 0.0, q90 = 0.0, noise_min_edge_length = 0.0, median_log = 0.0;
    bool have_q10 = false, have_q90 = false, have_q30 = false, have_median = false;
    double mad_value = 0.0;
    bool have_mad = false;
    double threshold = 0.0;
    std::int64_t n_kept = 0;
    bool have_kept = false;
    double min_edge_length = 0.0;
    bool have_min_edge = false;

    /// The quantile of two order statistics with `quantile_interpolation`'s
    /// ranks, or false while one of them is not collected (it is requested).
    auto value_of = [](StreamBins& bins, const QuantileInterpolation& ranks,
                       double* raw_out, double* log_out) {
        bins.request_rank(ranks.lo);
        if (ranks.hi != ranks.lo) bins.request_rank(ranks.hi);
        double lo_log = 0.0, lo_raw = 0.0;
        if (!bins.order_stat(ranks.lo, &lo_log, &lo_raw)) return false;
        if (ranks.hi == ranks.lo) {
            *raw_out = lo_raw;
            *log_out = lo_log;
            return true;
        }
        double hi_log = 0.0, hi_raw = 0.0;
        if (!bins.order_stat(ranks.hi, &hi_log, &hi_raw)) return false;
        *raw_out = lo_raw * (1.0 - ranks.frac) + hi_raw * ranks.frac;
        *log_out = lo_log * (1.0 - ranks.frac) + hi_log * ranks.frac;
        return true;
    };

    auto plan = [&]() {
        // The plain ranks: the values the collected bins already give, the
        // bins the next pass collects otherwise.
        double unused = 0.0;
        have_q10 = value_of(distance_bins, q10_ranks, &q10, &unused);
        have_q90 = value_of(distance_bins, q90_ranks, &q90, &unused);
        have_q30 = value_of(length_bins, q30_ranks, &noise_min_edge_length, &unused);
        have_median = value_of(length_bins, median_ranks, &unused, &median_log);

        // Without the histogram's bracket: the exact median is a point
        // interval, and the first collect pass has made it available.
        if (!bracket_ready && have_median) {
            bracket_ready = plan_bracket(median_log, median_log, &mad_window_low,
                                         &mad_window_high);
            if (!bracket_ready) length_bins.fail();
            origin_lo = median_log;
            origin_hi = median_log;
        }

        if (bracket_ready) {
            // The derived quantities' windows: valid for any median in the
            // interval (the bin's, or the exact value's point).
            length_bins.request_magnitude_window(origin_lo, origin_hi, mad_window_low,
                                                 mad_window_high);
            const double threshold_lo = origin_lo + kMadScale * mad_window_low;
            const double threshold_hi = origin_hi + kMadScale * mad_window_high;
            length_bins.request_range(threshold_lo, threshold_hi);
            const std::int64_t kept_rank_lo = length_bins.certainly_below(threshold_lo);
            const std::int64_t kept_rank_hi = length_bins.possibly_below(threshold_hi);
            if (kept_rank_lo > 0 && kept_rank_hi > 0) {
                const auto lo_ranks = quantile_interpolation(kept_rank_lo, 0.3);
                const auto hi_ranks = quantile_interpolation(kept_rank_hi, 0.3);
                std::int64_t lo_bin = 0, hi_bin = 0;
                if (length_bins.bin_of_rank(lo_ranks.lo, &lo_bin) &&
                    length_bins.bin_of_rank(hi_ranks.hi, &hi_bin)) {
                    for (std::int64_t bin = std::min(lo_bin, hi_bin) - 1;
                         bin <= std::max(lo_bin, hi_bin) + 1; ++bin)
                        length_bins.request_bin(bin);
                }
            }
        }

        if (have_median && bracket_ready) {
            if (!have_mad) {
                double lo = 0.0, hi = 0.0;
                const bool ok_lo = length_bins.magnitude_stat(
                    median_log, median_ranks.lo, mad_window_low, mad_window_high, &lo);
                const bool ok_hi = median_ranks.hi == median_ranks.lo ||
                    length_bins.magnitude_stat(median_log, median_ranks.hi, mad_window_low,
                                               mad_window_high, &hi);
                if (ok_lo && ok_hi) {
                    mad_value = median_ranks.lo == median_ranks.hi
                        ? lo : lo * (1.0 - median_ranks.frac) + hi * median_ranks.frac;
                    have_mad = true;
                }
            }
            if (have_mad) {
                const double mad_scaled = mad_value * 1.4826;
                threshold = median_log + 2.0 * mad_scaled;
                if (!have_kept && length_bins.count_lt(threshold, &n_kept)) have_kept = true;
            }
        }
        if (have_kept) {
            if (n_kept <= 0) {
                min_edge_length = noise_min_edge_length;
                have_min_edge = have_q30;
            } else {
                double unused_log = 0.0;
                have_min_edge = value_of(length_bins, quantile_interpolation(n_kept, 0.3),
                                         &min_edge_length, &unused_log);
            }
        }
    };

    // Two collect passes at most in practice: the first collects the planned
    // bins, a second one what the exact median or the MAD's count showed is
    // still missing. The bound covers a chain of such steps.
    for (int round = 0; round < 6; ++round) {
        plan();
        if (distance_bins.failed() || length_bins.failed()) break;
        if (!distance_bins.pending() && !length_bins.pending()) break;
        walk_chunk_values(dir, chunks, section_factor,
            [&](double logv, double v) { distance_bins.offer(logv, v); },
            [&](double logv, double v) { length_bins.offer(logv, v); });
        ++passes;
        if (!distance_bins.finish_pass() || !length_bins.finish_pass()) {
            distance_bins.fail();
            break;
        }
    }
    plan();
    if (distance_bins.failed() || length_bins.failed() || !have_q10 || !have_q90 ||
        !have_q30 || !have_median || !have_mad || !have_kept || !have_min_edge) {
        throw std::runtime_error(
            "chunk fits: the exact quantiles of the section cannot be resolved (a histogram bin "
            "holds more than " + std::to_string(kCollectCap) + " distinct values, or the values "
            "changed between the passes over the phase-1 files)");
    }

    out.q10 = q10;
    out.q90 = q90;
    out.noise_min_edge_length = noise_min_edge_length;
    out.long_edge_threshold_log = threshold;
    out.n_kept_edges = n_kept;
    out.min_edge_length = min_edge_length;
    out.passes = passes;
    out.seconds = seconds_since(t0);
    return out;
}

ChunkQuantiles compute_chunk_quantiles(const std::string& dir,
                                       const std::vector<ChunkPhase1Info>& chunks,
                                       double section_factor) {
    return compute_chunk_quantiles_of_edges(dir, chunks, section_factor);
}

ChunkSectionFit fit_chunk_section(const std::string& dir, int section,
                                      const ChunkFitOptions& options) {
    ChunkStore store(dir);
    ChunkSectionFit out;
    out.section = section;
    const SectionInputs inputs = section_inputs(store, section);
    const std::vector<int> ids = section_chunks(store, section);
    std::shared_ptr<NcvProjectedModel> clustering_projected;

    ChunkFitOptions opts = options;
    if (opts.nn_id <= 0) {
        opts.nn_id = std::max(static_cast<int>(inputs.gene_names.size()) / 10, 10);
    }

    // ------------------------------------------------------------- phase 1
    const auto t1 = clock_type::now();
    const bool one_chunk = ids.size() == 1;
    const bool monolith_log = opts.log && opts.verbose && one_chunk;
    if (monolith_log) {
        if (opts.scale > 0)
            spdlog::info("Using scale={:.2f}, scale_std={}", opts.scale, opts.scale_std);
        spdlog::info("Estimating confidence...");
    }
    Phase1Memory p1mem;
    std::vector<ChunkPhase1Info> phase1 =
        one_chunk ? write_chunk_phase1_impl(dir, ids, opts.nn_id, &p1mem)
                  : write_chunk_phase1(dir, ids, opts.nn_id);
    const bool p1mem_ok = one_chunk;
    if (p1mem_ok && !inputs.has_prior) std::vector<std::int32_t>().swap(p1mem.prior);
    out.phase1_seconds = seconds_since(t1);
    if (monolith_log) {
        BBox bounds = phase1.front().box;
        std::int64_t n_mols = 0;
        for (const auto& info : phase1) {
            bounds.add(info.box);
            n_mols += info.core_rows;
        }
        const MoleculeOrderGrid order_grid = molecule_order_grid(bounds, n_mols);
        if (order_grid.cell > 0.0) {
            spdlog::info("Processing molecules in spatial (Morton) order: cells of {:.4g} "
                         "coordinate units, about {} molecules per cell.",
                         order_grid.cell,
                         static_cast<std::int64_t>(kMoleculesPerMortonCell));
        } else {
            spdlog::info("Processing molecules in input order (fewer than 2 molecules, or all "
                         "at one point).");
        }
    }
    if (opts.log) {
        for (const auto& info : phase1) {
            spdlog::info("Chunk {} of section {} ({} of {}): {} molecules ({} core, {} halo), "
                         "{} edges ({} counted), normalisation factor {:.6g}, {:.1f} s "
                         "({} jittered).",
                         info.chunk_id, section, info.local_id, static_cast<int>(phase1.size()),
                         format_count(info.rows), format_count(info.core_rows),
                         format_count(info.rows - info.core_rows), format_count(info.edges),
                         format_count(info.counted_edges), info.normalization_factor,
                         info.seconds, info.jittered_points);
        }
    }

    // The exact distances of the isolated core molecules whose neighbourhood
    // reaches beyond their chunk's halo (several chunks).
    if (phase1.size() > 1) {
        const auto tf = clock_type::now();
        std::int64_t largest = 0;
        for (const auto& info : phase1) largest = std::max(largest, info.rows);
        const MemoryStage far_stage("far distances", section, 0, largest);
        out.far_distances = exact_far_distances(dir, phase1, opts.nn_id, store.meta().halo_um);
        out.far_seconds = seconds_since(tf);
        if (opts.log && out.far_distances > 0) {
            spdlog::info("Section {}: {} core molecule(s) have a neighbourhood beyond their chunk's "
                         "halo; their k-th neighbour distances were recomputed over the section "
                         "({:.1f} s).", section, format_count(out.far_distances),
                         out.far_seconds);
        }
    }

    std::int64_t n_core = 0;
    for (const auto& info : phase1) n_core += info.core_rows;
    out.n_molecules = n_core;
    const std::vector<std::int64_t> prior_counts = sum_prior_counts(phase1);
    const int section_cells = opts.n_cells_init > 0
        ? opts.n_cells_init
        : section_n_cells_init(n_core, prior_counts, opts.min_molecules_per_cell);
    out.n_cells_init = section_cells;
    if (monolith_log && opts.n_cells_init <= 0 && prior_counts.size() > 1) {
        int active = 0;
        for (std::size_t label = 1; label < prior_counts.size(); ++label) {
            if (prior_counts[label] > 0) ++active;
        }
        if (active > 0) {
            const std::int64_t unassigned = prior_counts[0];
            const int plain = default_param_value("n_cells_init", opts.min_molecules_per_cell,
                                                  n_core);
            spdlog::info("Using prior-aware n_cells_init={} (active prior segments={}, "
                         "unassigned molecules={}, default without prior would be {}).",
                         section_cells, active, unassigned, plain);
        }
    }

    // The piece-wide stages walk the chunks one at a time: the memory trace
    // labels them with the largest chunk.
    std::int64_t largest_rows = 0;
    for (const auto& info : phase1) largest_rows = std::max(largest_rows, info.rows);
    std::optional<MemoryStage> stage;

    // -------------------------------------------------- the piece's fits
    const double section_factor = section_normalization_factor(phase1);
    const auto t2 = clock_type::now();
    stage.emplace("quantiles", section, 0, largest_rows);
    out.quantiles = compute_chunk_quantiles(dir, phase1, section_factor);
    stage.reset();
    out.quantiles_seconds = seconds_since(t2);
    if (opts.log) log_quantiles(out.quantiles);

    std::vector<std::int64_t> sizes;
    sizes.reserve(phase1.size());
    for (const auto& info : phase1) sizes.push_back(info.rows);
    const std::int64_t probs_bytes = noise_probability_bytes(sizes);
    // The graphs and distances: a one-chunk piece whose rows are all core and
    // whose cache the fill rule keeps resident builds the graph in memory and
    // skips the `.nzg` cache file; every other fit uses the cache files.
    bool noise_in_memory = false;
    MoleculeGraph noise_memory_graph;
    std::vector<double> noise_memory_floor;
    std::int64_t noise_memory_resident = 0;
    if (p1mem_ok && phase1[0].core_rows == phase1[0].rows &&
        opts.noise_graphs_in_memory != 0) {
        const ChunkPhase1Info& info = phase1[0];
        const double min_edge =
            out.quantiles.noise_min_edge_length * (section_factor / info.normalization_factor);
        for (double& w : p1mem.lengths) w = edge_weight_from_length(w, min_edge);
        GraphImage image = build_graph_image(
            info.rows, p1mem.src.data(), p1mem.dst.data(), p1mem.lengths.data(),
            static_cast<std::int64_t>(p1mem.lengths.size()), /*with_table=*/false);
        GraphArrays arrays = std::move(image.arrays);
        if (arrays.weights.size() > 1) arrays.weights.resize(arrays.weights.size() - 1);
        const std::int64_t words = arrays.words.size() >= 8
            ? static_cast<std::int64_t>(arrays.words.size() - 8) : 0;
        const std::int64_t image_bytes =
            static_cast<std::int64_t>(arrays.records.size()) +
            words * static_cast<std::int64_t>(sizeof(std::uint16_t)) +
            8 * static_cast<std::int64_t>(sizeof(std::uint16_t)) +
            static_cast<std::int64_t>(arrays.weights.size()) *
                static_cast<std::int64_t>(sizeof(double));
        noise_memory_resident =
            info.rows * static_cast<std::int64_t>(sizeof(double)) + info.rows +
            (inputs.has_prior ? info.rows * static_cast<std::int64_t>(sizeof(double)) : 0) +
            image_bytes;
        const std::vector<std::int64_t> probe_prob{
            info.rows * static_cast<std::int64_t>(sizeof(std::uint16_t))};
        const std::vector<std::int64_t> probe_resident{noise_memory_resident};
        const std::vector<std::int64_t> probe_stream{0};
        const ChunkEmLoopResidency probe = em_residency(
            chunk_stage_model("noise fit").em_working_bytes, opts.memory_limit_bytes,
            info.rows, /*total_rows=*/0,
            probe_prob, probe_resident, probe_stream, /*probabilities_mode=*/1,
            opts.noise_graphs_in_memory);
        if (probe.probabilities_in_memory && probe.resident_chunks == 1) {
            noise_in_memory = true;
            if (arrays.n > 0)
                noise_memory_graph = MoleculeGraph::from_arrays(std::move(arrays));
            if (inputs.has_prior) {
                const double pc2 = opts.prior_confidence * opts.prior_confidence;
                noise_memory_floor.resize(static_cast<std::size_t>(info.rows));
                for (std::int64_t i = 0; i < info.rows; ++i)
                    noise_memory_floor[static_cast<std::size_t>(i)] =
                        p1mem.prior[static_cast<std::size_t>(i)] > 0 ? pc2 : 0.0;
            }
        }
    }
    if (!noise_in_memory) {
        for (const auto& info : phase1) {
            const double ratio = section_factor / info.normalization_factor;
            write_noise_fit_cache(
                dir, info, out.quantiles.noise_min_edge_length * ratio, inputs.has_prior,
                opts.prior_confidence);
        }
    }
    std::vector<std::int64_t> chunk_cache_bytes;
    std::vector<std::int64_t> chunk_cache_stream;
    chunk_cache_bytes.reserve(phase1.size());
    chunk_cache_stream.reserve(phase1.size());
    std::int64_t cache_bytes = 0;
    if (noise_in_memory) {
        chunk_cache_bytes.push_back(noise_memory_resident);
        chunk_cache_stream.push_back(0);
        cache_bytes = noise_memory_resident;
    } else {
        for (const auto& info : phase1) {
            NoiseFitCacheHeader header;
            if (!read_noise_fit_cache_header(chunk_noise_cache_path(dir, info.chunk_id),
                                             &header))
                throw std::runtime_error(
                    "chunk fits: cannot read the noise graph cache of chunk " +
                    std::to_string(info.chunk_id));
            chunk_cache_bytes.push_back(
                noise_fit_cache_resident_bytes(header, inputs.has_prior));
            chunk_cache_stream.push_back(header.file_bytes);
            cache_bytes += header.file_bytes;
        }
    }
    // The fill rule of chunks.h: the posteriors (always in memory, 2 B/row),
    // then whole chunks' caches, within what the limit leaves after one
    // streamed chunk.
    std::vector<std::int64_t> noise_probability_chunk_bytes;
    noise_probability_chunk_bytes.reserve(sizes.size());
    for (std::int64_t rows : sizes)
        noise_probability_chunk_bytes.push_back(rows * static_cast<std::int64_t>(sizeof(std::uint16_t)));
    std::int64_t noise_total_rows = 0;
    for (const auto& info : phase1) noise_total_rows += info.rows;
    const ChunkEmLoopResidency residency = em_residency(
        chunk_stage_model("noise fit").em_working_bytes, opts.memory_limit_bytes,
        largest_rows, noise_total_rows,
        noise_probability_chunk_bytes, chunk_cache_bytes, chunk_cache_stream,
        /*probabilities_mode=*/1, opts.noise_graphs_in_memory);
    const bool in_memory = residency.probabilities_in_memory;
    const bool graphs_in_memory = residency.resident_chunks == static_cast<int>(phase1.size());
    out.probabilities_in_memory = in_memory;
    out.noise_graphs_in_memory = graphs_in_memory;
    out.noise_em_budget_bytes = residency.budget_bytes;
    out.noise_resident_chunks = residency.resident_chunks;
    out.noise_resident_probability_chunks = residency.resident_probability_chunks;
    out.noise_resident_bytes = residency.resident_bytes;
    if (opts.log) {
        spdlog::info("Noise fit of section {}: {} chunk(s), {} of graph and distances written ({}), "
                     "{} of probabilities, kept {}.",
                     section, static_cast<int>(phase1.size()),
                     format_bytes(static_cast<double>(cache_bytes)),
                     graphs_in_memory ? "in memory" : "in files",
                     format_bytes(static_cast<double>(probs_bytes)),
                     in_memory ? "in memory" : "in files");
        log_em_residency("Noise fit", "posteriors", "caches",
                         static_cast<int>(phase1.size()), residency);
    }

    std::vector<ChunkFitChunk> chunks =
        shared_chunks(phase1, n_core, section_cells, NoiseParams{});
    const auto t3 = clock_type::now();
    stage.emplace("noise fit", section, 0, largest_rows);
    BlockNoiseFitResult fit;
    if (noise_in_memory) {
        InMemoryNoiseBlock block(p1mem.distances, noise_memory_graph,
                                 inputs.has_prior ? &noise_memory_floor : nullptr);
        std::vector<NoiseFitBlock*> blocks{&block};
        BlockNoiseFitOptions fit_options;
        fit_options.max_iters = opts.max_iters;
        fit_options.tolerance = opts.tolerance;
        fit_options.verbose = opts.verbose;
        fit_options.log = opts.log;
        fit_options.q10 = out.quantiles.q10;
        fit_options.q90 = out.quantiles.q90;
        fit = fit_noise_probabilities_blocks(blocks, fit_options);
        for (auto& chunk : chunks) chunk.iterations = fit.n_iters;
    } else {
        fit = fit_shared_blocks(dir, phase1, out.quantiles, section_factor, residency, opts,
                                opts.prior_confidence, inputs.has_prior, &chunks);
    }
    out.noise_bytes_per_iteration = fit.bytes_per_iteration;
    out.noise_bytes_read = fit.bytes_read;
    out.fit_seconds = seconds_since(t3);
    stage.reset();
    if (monolith_log) {
        spdlog::info("Noise estimation: signal mu={:.4g}, sigma={:.4g}; noise mu={:.4g}, "
                     "sigma={:.4g}", fit.params.signal_mu, fit.params.signal_sigma,
                     fit.params.noise_mu, fit.params.noise_sigma);
    }
    if (p1mem_ok) {
        noise_memory_graph = MoleculeGraph();
        std::vector<double>().swap(noise_memory_floor);
        std::vector<double>().swap(p1mem.distances);
        std::vector<std::uint8_t>().swap(p1mem.core);
        std::vector<std::int32_t>().swap(p1mem.prior);
        std::vector<std::int32_t>().swap(p1mem.src);
        std::vector<std::int32_t>().swap(p1mem.dst);
        std::vector<double>().swap(p1mem.lengths);
    }
    out.params = section_global_params(inputs, opts, n_core, section_cells, fit.params,
                                    out.quantiles);
    out.chunks = std::move(chunks);
    for (auto& chunk : out.chunks) chunk.noise = fit.params;
    const auto tc = clock_type::now();
    stage.emplace("confidence", section, 0, largest_rows);
    for (auto& chunk : out.chunks) {
        chunk.confidence_digest = write_chunk_confidence(
            dir, chunk.chunk_id, chunk.noise, inputs.has_prior, opts.prior_confidence);
        if (opts.cluster_method == ClusterMethod::Mrf && opts.n_clusters > 1) {
            write_mrf_input(dir, chunk.chunk_id);
        }
    }
    out.fit_seconds += seconds_since(tc);
    stage.reset();
    // Several chunks start from the monolith's initial cells: the piece's
    // selection, each chunk the centres among its rows. One chunk selects
    // them itself, exactly as the monolith does.
    if (phase1.size() > 1 && section_cells > 1) {
        const auto tcen = clock_type::now();
        const MemoryStage centre_stage("initial cells", section, 0, largest_rows);
        const std::map<int, int> per_chunk = write_section_centres(
            dir, section, phase1, section_cells, &out.centre_candidates);
        for (auto& chunk : out.chunks) {
            const auto it = per_chunk.find(chunk.chunk_id);
            // A chunk without a centre (no confident molecule) starts
            // from one cell of its own.
            if (it != per_chunk.end()) chunk.n_cells_init = std::max(it->second, 1);
        }
        out.centres = std::min<std::int64_t>(section_cells, out.centre_candidates);
        out.centres_seconds = seconds_since(tcen);
        if (opts.log) {
            spdlog::info("Initial cells of section {}: the monolith's {} centres among {} "
                         "molecules with confidence >= {}; {:.1f} s.", section,
                         format_count(out.centres), format_count(out.centre_candidates),
                         kCentreConfidence, out.centres_seconds);
        }
    } else {
        remove_if_exists(chunk_section_centres_path(dir, section));
    }
    const bool graph_clustering = opts.cluster_method == ClusterMethod::Louvain ||
                                  opts.cluster_method == ClusterMethod::Leiden;
    if (monolith_log) {
        spdlog::info("Building molecule graph...");
        if (graph_clustering) {
            spdlog::info("Clustering molecules with {} on NCV kNN graph (k={})...",
                         opts.cluster_method == ClusterMethod::Leiden ? "Leiden" : "Louvain",
                         opts.cluster_graph_k);
        } else if (opts.cluster_method == ClusterMethod::Mrf && opts.n_clusters > 1) {
            spdlog::info("Clustering molecules into {} types (ICA init)...", opts.n_clusters);
        }
    }
    if (graph_clustering) {
        if (phase1.size() != 1) {
            throw std::runtime_error(
                "chunk fits: " + cluster_method_to_string(opts.cluster_method) +
                " clustering of section " + std::to_string(section) + " needs one chunk (the "
                "run falls back to one monolith per section when a section is cut)");
        }
        const auto tp = clock_type::now();
        const MemoryStage graph_stage("graph clustering", section, 0, largest_rows);
        const ChunkPhase1Info& info = phase1.front();
        ChunkProcessingRows rows =
            load_chunk_processing_rows(store, dir, info.chunk_id);
        const std::int64_t n_rows = rows.data.n_molecules();
        std::vector<std::int32_t> store_row;
        {
            NbrFile nbr(chunk_nbr_path(dir, info.chunk_id));
            nbr.read(nbr.header().row_offset, 0, nbr.header().n_rows, &store_row);
        }
        ClusteringOptions clustering;
        clustering.method = opts.cluster_method;
        clustering.n_clusters = opts.n_clusters;
        clustering.resolution = opts.cluster_resolution;
        clustering.graph_k = opts.cluster_graph_k;
        clustering.spatial_k = opts.cluster_spatial_k > 0
            ? opts.cluster_spatial_k
            : default_param_value("composition_neighborhood", opts.min_molecules_per_cell, -1,
                                  static_cast<int>(inputs.gene_names.size()));
        clustering.n_dims = opts.cluster_n_dims;
        clustering.basis_sample_size = opts.cluster_basis_sample_size;
        clustering.tolerance = opts.cluster_tolerance;
        clustering.mrf_weight = opts.cluster_mrf_weight;
        clustering.max_iters = opts.cluster_max_iters;
        const Eigen::MatrixXd pos = rows.data.position_matrix();
        ClusteringResult result = cluster_molecules<NarrowMoleculeIndex>(
            pos, rows.data.gene, MoleculeGraph{}, rows.confidence, clustering, opts.verbose);
        if (!result.assignment.empty()) {
            out.chunks.front().labels_digest = write_chunk_labels_from_assignment(
                dir, info.chunk_id, n_rows, store_row, result.assignment);
        } else {
            remove_if_exists(chunk_labels_path(dir, info.chunk_id));
        }
        clustering_projected = std::move(result.ncv_projected_model);
        out.profile_seconds = seconds_since(tp);
        out.profile_iterations = 0;
        if (monolith_log && !result.assignment.empty()) {
            spdlog::info("Molecule clustering complete.");
        }
    } else if (opts.cluster_method == ClusterMethod::Mrf && opts.n_clusters > 1) {
        const auto tp = clock_type::now();
        const MemoryStage mrf_stage("mrf fit", section, 0, largest_rows);
        ProfileFitResult profile =
            fit_profile_chunks(dir, phase1, out.quantiles, inputs.gene_names, opts);
        out.profile_seconds = seconds_since(tp);
        out.profile_iterations = profile.iterations;
        out.profile_probabilities_in_memory = profile.probabilities_in_memory;
        out.profile_graphs_in_memory = profile.graphs_in_memory;
        out.profile_em_budget_bytes = profile.em_budget_bytes;
        out.profile_resident_chunks = profile.resident_chunks;
        out.profile_resident_probability_chunks = profile.resident_probability_chunks;
        out.profile_resident_bytes = profile.resident_bytes;
        out.profile_bytes_per_iteration = profile.bytes_per_iteration;
        out.profile_bytes_read = profile.bytes_read;
        out.profile_bytes_written = profile.bytes_written;
        out.profile_max_diffs = profile.max_diffs;
        out.profile_change_fracs = profile.change_fracs;
        out.profile_above_tol_fracs = profile.above_tol_fracs;
        out.profile_stop_tolerance = profile.tolerance;
        out.profile_stop_window = profile.stop_window;
        out.profile_converged = profile.converged;
        out.profile_stop_iteration = profile.iterations_run;
        out.profile_stopped_at_max_iters = profile.stopped_at_max_iters;
        out.profile_final = std::move(profile.final_exprs);
        for (auto& chunk : out.chunks) {
            chunk.profile_iterations = profile.iterations;
            const auto it = profile.labels_digests.find(chunk.chunk_id);
            if (it != profile.labels_digests.end()) chunk.labels_digest = it->second;
        }
        if (monolith_log && profile.iterations > 0) {
            spdlog::info("Molecule clustering complete.");
        }
    }
    if (opts.ncv) {
        // The NCV stage is optional, as in the monolith: a failure is logged
        // with the monolith's wording and the run goes on without the colours
        // (exit code 3).
        run_control::set_stage("neighborhood composition colors");
        try {
            ChunkNcvOptions ncv_opts;
            ncv_opts.fast = opts.ncv_fast;
            ncv_opts.spatial_k = opts.ncv_spatial_k;
            ncv_opts.min_molecules_per_cell = opts.min_molecules_per_cell;
            ncv_opts.basis_sample_size = opts.ncv_basis_sample_size;
            ncv_opts.sample_size = opts.ncv_sample_size;
            ncv_opts.graph_k = opts.ncv_graph_k;
            ncv_opts.n_components = opts.ncv_n_components;
            ncv_opts.graph = out.params.graph ? &*out.params.graph : nullptr;
            ncv_opts.log = opts.log;
            ChunkNcvFitResult ncv;
            {
                // The stage ends before the calibration starts: a nested stage
                // would reset the peak this one reports.
                const MemoryStage ncv_stage("ncv fit", section, 0, largest_rows);
                ncv = fit_chunk_ncv_model(
                    dir, section, phase1, inputs.gene_names, ncv_opts,
                    clustering_projected ? &clustering_projected->basis : nullptr);
            }
            if (ncv.usable && ncv.model.fast) {
                // The fast colours' calibration over the chunks' graphs: its own
                // stage, because it holds the rows and the graph of one chunk at
                // a time on top of the fit's blocks.
                {
                    const MemoryStage cal_stage("ncv calibration", section, 0, largest_rows);
                    ncv.calibration_seconds =
                        calibrate_chunk_ncv_fast(dir, section, phase1, ncv_opts, ncv.model);
                }
                ncv.seconds += ncv.calibration_seconds;
                ncv.usable = ncv.model.usable();
            }
            run_control::test_fail_point("ncv");
            out.ncv_seconds += ncv.seconds;
            out.ncv_anchor_seconds = ncv.anchors_seconds;
            out.ncv_basis_seconds = ncv.basis_seconds;
            out.ncv_colour_seconds = ncv.colour_seconds;
            out.ncv_anchors = ncv.n_anchors;
            out.ncv_candidates = ncv.n_candidates;
            out.ncv_fitted = ncv.usable;
            if (ncv.usable) out.params.ncv = std::move(ncv.model);
        } catch (const std::bad_alloc&) {
            spdlog::error("Out of memory during neighborhood composition colors. The molecule "
                          "table is written without the ncv_color column; --ncv-method no skips "
                          "this step.");
            out.ncv_failed = true;
            out.ncv_fitted = false;
            out.params.ncv.reset();
        } catch (const std::exception& e) {
            spdlog::error("Error during neighborhood composition colors: {}. The molecule table "
                          "is written without the ncv_color column; --ncv-method no skips this "
                          "step.", e.what());
            out.ncv_failed = true;
            out.ncv_fitted = false;
            out.params.ncv.reset();
        }
    }
    out.params_path = chunk_section_params_path(dir, section);
    write_global_params(out.params_path, out.params);
    if (opts.log) {
        log_noise("Noise model of section " + std::to_string(section) + ":",
                  fit.params, fit.n_iters);
        spdlog::info("Section {}: {} molecules in {} chunk(s), n_cells_init={} "
                     "({} prior label(s)), {} MRF iteration(s), parameters written to '{}'.",
                     section, format_count(n_core), static_cast<int>(phase1.size()),
                     section_cells,
                     prior_counts.size() > 1 ? static_cast<int>(prior_counts.size()) - 1 : 0,
                     out.profile_iterations,
                     out.params_path);
    }

    return out;
}



void write_chunk_fits_json(const std::string& dir, const std::vector<ChunkSectionFit>& fits) {
    nlohmann::ordered_json sections = nlohmann::ordered_json::array();
    for (const auto& fit : fits) {
        nlohmann::ordered_json chunks = nlohmann::ordered_json::array();
        for (const auto& chunk : fit.chunks) {
            chunks.push_back({
                {"id", chunk.chunk_id},
                {"local_id", chunk.local_id},
                {"jittered_points", chunk.jittered_points},
                {"core_molecules", chunk.core_rows},
                {"halo_molecules", chunk.rows - chunk.core_rows},
                {"n_cells_init", chunk.n_cells_init},
                {"nbr_digest", chunk.nbr_digest},
                {"confidence_digest", chunk.confidence_digest},
                {"labels_digest", chunk.labels_digest},
                {"iterations", chunk.iterations},
                {"profile_iterations", chunk.profile_iterations},
                {"normalization_factor", chunk.normalization_factor},
                {"noise", noise_params_json(chunk.noise)},
            });
        }
        nlohmann::ordered_json noise = nullptr;
        if (fit.params.noise) noise = noise_params_json(*fit.params.noise);
        nlohmann::ordered_json graph = nullptr;
        if (fit.params.graph) graph = graph_params_json(*fit.params.graph);
        sections.push_back({
            {"section", fit.section},
            {"probabilities_in_memory", fit.probabilities_in_memory},
            {"noise_graphs_in_memory", fit.noise_graphs_in_memory},
            {"noise_em_budget_bytes", fit.noise_em_budget_bytes},
            {"noise_resident_chunks", fit.noise_resident_chunks},
            {"noise_resident_probability_chunks", fit.noise_resident_probability_chunks},
            {"noise_resident_bytes", fit.noise_resident_bytes},
            {"noise_bytes_per_iteration", fit.noise_bytes_per_iteration},
            {"noise_bytes_read", fit.noise_bytes_read},
            {"n_molecules", fit.n_molecules},
            {"n_cells_init", fit.n_cells_init},
            {"far_distances", fit.far_distances},
            {"far_seconds", fit.far_seconds},
            {"initial_centres", fit.centres},
            {"centre_candidates", fit.centre_candidates},
            {"centres_seconds", fit.centres_seconds},
            {"phase1_seconds", fit.phase1_seconds},
            {"quantiles_seconds", fit.quantiles_seconds},
            {"fit_seconds", fit.fit_seconds},
            {"profile_seconds", fit.profile_seconds},
            {"profile_iterations", fit.profile_iterations},
            {"profile_probabilities_in_memory", fit.profile_probabilities_in_memory},
            {"profile_graphs_in_memory", fit.profile_graphs_in_memory},
            {"profile_em_budget_bytes", fit.profile_em_budget_bytes},
            {"profile_resident_chunks", fit.profile_resident_chunks},
            {"profile_resident_probability_chunks", fit.profile_resident_probability_chunks},
            {"profile_resident_bytes", fit.profile_resident_bytes},
            {"profile_bytes_per_iteration", fit.profile_bytes_per_iteration},
            {"profile_bytes_read", fit.profile_bytes_read},
            {"profile_bytes_written", fit.profile_bytes_written},
            {"ncv_seconds", fit.ncv_seconds},
            {"ncv_anchor_seconds", fit.ncv_anchor_seconds},
            {"ncv_basis_seconds", fit.ncv_basis_seconds},
            {"ncv_colour_seconds", fit.ncv_colour_seconds},
            {"ncv_anchors", fit.ncv_anchors},
            {"ncv_candidates", fit.ncv_candidates},
            {"ncv_fitted", fit.ncv_fitted},
            {"quantiles", {
                {"q10", fit.quantiles.q10},
                {"q90", fit.quantiles.q90},
                {"long_edge_threshold_log", fit.quantiles.long_edge_threshold_log},
                {"min_edge_length", fit.quantiles.min_edge_length},
                {"noise_min_edge_length", fit.quantiles.noise_min_edge_length},
                {"normalization_factor", fit.quantiles.normalization_factor},
                {"n_distances", fit.quantiles.n_distances},
                {"n_edges", fit.quantiles.n_edges},
                {"n_kept_edges", fit.quantiles.n_kept_edges},
                {"passes", fit.quantiles.passes},
            }},
            {"noise", noise},
            {"graph", graph},
            {"chunks", chunks},
        });
    }
    const nlohmann::ordered_json j{
        {"format", "baysor-chunk-fits"},
        {"version", 1},
        {"sections", sections},
    };
    write_text_file_atomically((fs::path(dir) / "fits.json").string(), j.dump(2) + "\n");
}

} // namespace baysor
