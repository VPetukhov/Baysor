#include "baysor/data_loading/chunk_fits.h"

#include "baysor/data_loading/chunk_graph_cache.h"

#include "baysor/data_loading/chunk_io.h"
#include "baysor/data_loading/chunk_ncv.h"
#include "baysor/data_loading/chunks.h"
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
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/xoshiro.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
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

double seconds_since(const clock_type::time_point& t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// ============================================================================
// The phase-1 neighbour file (`chunk-<id>.nbr`)
// ============================================================================

constexpr char kNbrMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'N', 'B', 'R', '\0', '\0', '\0'};
constexpr std::int64_t kNbrHeaderBytes = 256;
constexpr std::int32_t kNbrVersion = 1;
constexpr std::int32_t kNbrFlagHasZ = 1 << 0;

/// Sections, in file order: distances (double), core flags (byte), prior
/// labels (int32), edge sources (int32), edge targets (int32), edge lengths
/// (double), counted flags (byte), store rows (int32). All of them are in the
/// chunk's processing (spatial) order; `store_row` maps back to the store
/// file's row order.
struct NbrHeader {
    std::int32_t version = kNbrVersion;
    std::int32_t chunk_id = 0;
    std::int32_t component = 0;
    std::int32_t local_id = 0;
    std::int32_t flags = 0;
    std::int32_t nn_id = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int64_t n_edges = 0;
    std::int64_t n_counted = 0;
    std::int64_t distance_offset = 0;
    std::int64_t core_offset = 0;
    std::int64_t prior_offset = 0;
    std::int64_t src_offset = 0;
    std::int64_t dst_offset = 0;
    std::int64_t length_offset = 0;
    std::int64_t counted_offset = 0;
    std::int64_t row_offset = 0;
    double normalization_factor = 1.0;
    double bbox[6] = {0, 0, 0, 0, 0, 0};
};

void write_nbr_header(std::ofstream& out, const NbrHeader& h) {
    std::array<char, kNbrHeaderBytes> bytes{};
    std::memcpy(bytes.data(), kNbrMagic, sizeof(kNbrMagic));
    std::size_t off = sizeof(kNbrMagic);
    auto put = [&](const void* p, std::size_t n) {
        std::memcpy(bytes.data() + off, p, n);
        off += n;
    };
    put(&h.version, sizeof(h.version));
    put(&h.chunk_id, sizeof(h.chunk_id));
    put(&h.component, sizeof(h.component));
    put(&h.local_id, sizeof(h.local_id));
    put(&h.flags, sizeof(h.flags));
    put(&h.nn_id, sizeof(h.nn_id));
    put(&h.n_rows, sizeof(h.n_rows));
    put(&h.n_core, sizeof(h.n_core));
    put(&h.n_edges, sizeof(h.n_edges));
    put(&h.n_counted, sizeof(h.n_counted));
    put(&h.distance_offset, sizeof(h.distance_offset));
    put(&h.core_offset, sizeof(h.core_offset));
    put(&h.prior_offset, sizeof(h.prior_offset));
    put(&h.src_offset, sizeof(h.src_offset));
    put(&h.dst_offset, sizeof(h.dst_offset));
    put(&h.length_offset, sizeof(h.length_offset));
    put(&h.counted_offset, sizeof(h.counted_offset));
    put(&h.row_offset, sizeof(h.row_offset));
    put(&h.normalization_factor, sizeof(h.normalization_factor));
    put(h.bbox, sizeof(h.bbox));
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

NbrHeader read_nbr_header(std::ifstream& in, const std::string& path) {
    std::array<char, kNbrHeaderBytes> bytes{};
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in || std::memcmp(bytes.data(), kNbrMagic, sizeof(kNbrMagic)) != 0) {
        throw std::runtime_error("chunk fits: '" + path + "' is not a phase-1 neighbour file");
    }
    NbrHeader h;
    std::size_t off = sizeof(kNbrMagic);
    auto get = [&](void* p, std::size_t n) {
        std::memcpy(p, bytes.data() + off, n);
        off += n;
    };
    get(&h.version, sizeof(h.version));
    get(&h.chunk_id, sizeof(h.chunk_id));
    get(&h.component, sizeof(h.component));
    get(&h.local_id, sizeof(h.local_id));
    get(&h.flags, sizeof(h.flags));
    get(&h.nn_id, sizeof(h.nn_id));
    get(&h.n_rows, sizeof(h.n_rows));
    get(&h.n_core, sizeof(h.n_core));
    get(&h.n_edges, sizeof(h.n_edges));
    get(&h.n_counted, sizeof(h.n_counted));
    get(&h.distance_offset, sizeof(h.distance_offset));
    get(&h.core_offset, sizeof(h.core_offset));
    get(&h.prior_offset, sizeof(h.prior_offset));
    get(&h.src_offset, sizeof(h.src_offset));
    get(&h.dst_offset, sizeof(h.dst_offset));
    get(&h.length_offset, sizeof(h.length_offset));
    get(&h.counted_offset, sizeof(h.counted_offset));
    get(&h.row_offset, sizeof(h.row_offset));
    get(&h.normalization_factor, sizeof(h.normalization_factor));
    get(h.bbox, sizeof(h.bbox));
    if (h.version != kNbrVersion || h.n_rows < 0 || h.n_edges < 0 || h.n_core < 0 ||
        h.n_core > h.n_rows || !(h.normalization_factor > 0.0)) {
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
        out->resize(static_cast<std::size_t>(count));
        if (count == 0) return;
        in_.clear();
        in_.seekg(offset + begin * static_cast<std::int64_t>(sizeof(T)));
        in_.read(reinterpret_cast<char*>(out->data()),
                 static_cast<std::streamsize>(count * static_cast<std::int64_t>(sizeof(T))));
        if (!in_) throw std::runtime_error("chunk fits: truncated phase-1 file '" + path_ + "'");
    }

private:
    std::string path_;
    std::ifstream in_;
    NbrHeader header_;
};

constexpr char kMrfGraphMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'M', 'G', 'R', 'A', 'P', 'H'};
constexpr std::int64_t kMrfGraphHeaderBytes = 64;
constexpr std::int32_t kMrfGraphVersion = 1;

/// The edge sections of one chunk's `.mgraph` (the second adjacency), read in
/// blocks: `src`, `dst` (int32) and the lengths (double) follow the header.
class MrfGraphFile {
public:
    MrfGraphFile(const std::string& path, std::int64_t n_rows)
        : path_(path), in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
        std::array<char, kMrfGraphHeaderBytes> bytes{};
        in_.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!in_ || std::memcmp(bytes.data(), kMrfGraphMagic, sizeof(kMrfGraphMagic)) != 0)
            throw std::runtime_error("chunk fits: '" + path + "' is not an MRF graph file");
        std::int32_t version = 0, chunk_id = 0;
        std::int64_t rows = 0;
        std::size_t off = sizeof(kMrfGraphMagic);
        auto get = [&](void* p, std::size_t n) {
            std::memcpy(p, bytes.data() + off, n);
            off += n;
        };
        get(&version, sizeof(version));
        get(&chunk_id, sizeof(chunk_id));
        get(&rows, sizeof(rows));
        get(&n_edges_, sizeof(n_edges_));
        get(&normalization_factor_, sizeof(normalization_factor_));
        if (version != kMrfGraphVersion || rows != n_rows || n_edges_ < 0)
            throw std::runtime_error("chunk fits: '" + path + "' does not match the chunk");
    }

    std::int64_t n_edges() const { return n_edges_; }

    void read_endpoints(std::int64_t begin, std::int64_t count, std::vector<std::int32_t>* src,
                        std::vector<std::int32_t>* dst) {
        read(kMrfGraphHeaderBytes, begin, count, src);
        read(kMrfGraphHeaderBytes + n_edges_ * static_cast<std::int64_t>(sizeof(std::int32_t)),
             begin, count, dst);
    }
    void read_lengths(std::int64_t begin, std::int64_t count, std::vector<double>* lengths) {
        read(kMrfGraphHeaderBytes + 2 * n_edges_ * static_cast<std::int64_t>(sizeof(std::int32_t)),
             begin, count, lengths);
    }

private:
    template <class T>
    void read(std::int64_t offset, std::int64_t begin, std::int64_t count, std::vector<T>* out) {
        out->resize(static_cast<std::size_t>(count));
        if (count == 0) return;
        in_.clear();
        in_.seekg(offset + begin * static_cast<std::int64_t>(sizeof(T)));
        in_.read(reinterpret_cast<char*>(out->data()),
                 static_cast<std::streamsize>(count * static_cast<std::int64_t>(sizeof(T))));
        if (!in_) throw std::runtime_error("chunk fits: truncated MRF graph '" + path_ + "'");
    }

    std::string path_;
    std::ifstream in_;
    std::int64_t n_edges_ = 0;
    double normalization_factor_ = 1.0;
};

// Defined with the MRF graph loader below; phase 1 writes the second
// (clustering) adjacency through it.
void write_mrf_graph(const std::string& dir, int chunk_id, std::int64_t n_rows,
                     double normalization_factor, const std::vector<std::int32_t>& src,
                     const std::vector<std::int32_t>& dst, const std::vector<double>& lengths);

std::int64_t count_ones(const std::vector<std::uint8_t>& flags) {
    return static_cast<std::int64_t>(
        std::count(flags.begin(), flags.end(), static_cast<std::uint8_t>(1)));
}

bool same_double(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

/// The weight the plain builder gives a kept edge: the exact expression of
/// AdjList::from_edge_list_with_distances(), so a cached weight is the
/// builder's double and every E-step sum keeps its bits.
double filtered_edge_weight(double length, double min_edge_length) {
    return min_edge_length / std::max(length, min_edge_length);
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
// That is ~25 B/row for the 25.1 M crop's `.mrfg` against the compact image's
// 38, and ~28 for `.nzg`. The records and the words are the image's own, so a
// reader copies them and resolves one table index per non-unit edge: no edge
// is decoded and no record is rebuilt. Step 3 stored the half list instead
// (11 B/row) and transposed it into the image on every read, which cost
// 135 ns/row, 3-4x the bytes it saved, and slowed the streamed fits by 50-70 %;
// see notes/limited-memory/chunks/impl-io-3-encodings.md.

/// True when an encoded graph header's sections tile the file without gaps or
/// overlaps: the core bitmap, the record blocks, the words, the slots and the
/// table, with the widths a record block and a word section can have.
bool graph_sections_are_consistent(const EncodedGraphHeader& h) {
    if (h.n_rows < 0 || h.n_edges < 0 || h.n_weights < 0 || h.max_degree < 0) return false;
    if (h.weight_index_bytes < 1 || h.weight_index_bytes > 4) return false;
    const std::int64_t bitmap = (h.n_rows + 7) / 8;
    if (h.core_bytes != bitmap || h.records_offset != h.core_offset + h.core_bytes) return false;
    const std::int64_t blocks = (h.n_rows + 15) / 16;
    if (h.records_bytes != blocks * 64 && h.records_bytes != blocks * 208) return false;
    if (h.words_offset != h.records_offset + h.records_bytes) return false;
    if (h.words_bytes < 0 || h.words_bytes % 2 != 0 || h.slots_bytes < 0) return false;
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

/// The weights one chunk's graph uses, as the cache stores them: 1.0 at index
/// 0 (a unit edge has no slot) and then the distinct non-unit weights, sorted
/// by bit pattern so a rebuilt double is bit for bit the writer's.
class ChunkWeightTable {
public:
    void collect(double weight) {
        if (weight == 1.0) return;
        std::uint64_t bits = 0;
        std::memcpy(&bits, &weight, sizeof(bits));
        bits_.push_back(bits);
    }
    void finish() {
        std::sort(bits_.begin(), bits_.end());
        bits_.erase(std::unique(bits_.begin(), bits_.end()), bits_.end());
        index_bytes_ = dictionary_index_bytes(static_cast<std::int64_t>(bits_.size()) + 1);
    }
    std::int32_t index_bytes() const { return index_bytes_; }
    std::int64_t size() const { return static_cast<std::int64_t>(bits_.size()) + 1; }
    /// The slot index of a weight: 0 for a unit weight.
    std::int64_t index_of(double weight) const {
        if (weight == 1.0) return 0;
        std::uint64_t bits = 0;
        std::memcpy(&bits, &weight, sizeof(bits));
        return static_cast<std::int64_t>(
                   std::lower_bound(bits_.begin(), bits_.end(), bits) - bits_.begin()) + 1;
    }
    std::vector<double> values() const {
        std::vector<double> out(static_cast<std::size_t>(size()), 1.0);
        for (std::size_t i = 0; i < bits_.size(); ++i)
            std::memcpy(&out[i + 1], &bits_[i], sizeof(double));
        return out;
    }

private:
    std::vector<std::uint64_t> bits_;
    std::int32_t index_bytes_ = 3;
};

void put_varint(std::vector<std::uint8_t>* out, std::uint64_t v) {
    while (v >= 0x80) {
        out->push_back(static_cast<std::uint8_t>(v | 0x80));
        v >>= 7;
    }
    out->push_back(static_cast<std::uint8_t>(v));
}

/// Appends a little-endian `n`-byte value.
void put_le(std::vector<std::uint8_t>* out, std::uint64_t v, std::int32_t n) {
    for (std::int32_t b = 0; b < n; ++b) out->push_back(static_cast<std::uint8_t>(v >> (8 * b)));
}

/// Stores a little-endian `n`-byte value at `p`.
void put_le_bytes(std::uint8_t* p, std::int32_t n, std::uint64_t v) {
    for (std::int32_t b = 0; b < n; ++b) p[b] = static_cast<std::uint8_t>(v >> (8 * b));
}

/// Reads a little-endian `n`-byte value from `p`.
std::uint64_t read_le_bytes(const std::uint8_t* p, std::int32_t n) {
    std::uint64_t v = 0;
    for (std::int32_t b = 0; b < n; ++b) v |= static_cast<std::uint64_t>(p[b]) << (8 * b);
    return v;
}

/// Encodes an edge list (sorted by (src, dst), src < dst) into the half list's
/// sections, which the expansion turns into the compact image.
/// `weight_of(e)` must be the weight `from_sorted_edges()` gives edge e (it is
/// called twice per edge here).
template <class WeightOf>
HalfList encode_half_list(std::int64_t n_rows, const std::int32_t* src,
                          const std::int32_t* dst, const WeightOf& weight_of,
                          std::int64_t n_edges) {
    if (n_rows > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error("chunk fits: a chunk of " + std::to_string(n_rows) +
                                 " rows does not fit the 32-bit fit graph");
    HalfList out;
    out.n_rows = n_rows;
    out.n_edges = n_edges;

    ChunkWeightTable table;
    for (std::int64_t e = 0; e < n_edges; ++e) table.collect(weight_of(e));
    table.finish();
    out.n_weights = table.size();
    out.index_bytes = table.index_bytes();
    out.table = table.values();

    const std::size_t rows = static_cast<std::size_t>(n_rows);
    out.degree.assign(rows, 0);
    out.slot_count.assign(rows, 0);
    out.ids.clear();
    out.ids.reserve(static_cast<std::size_t>(n_edges) * 2);
    out.slots.clear();
    out.slots.reserve(static_cast<std::size_t>(n_edges) * static_cast<std::size_t>(out.index_bytes));
    std::int64_t e = 0;
    for (std::int64_t i = 0; i < n_rows; ++i) {
        std::int64_t prev = i;
        std::uint32_t degree = 0;
        std::uint32_t slots = 0;
        while (e < n_edges && src[e] == i) {
            const std::int64_t d = dst[e];
            if (d <= prev || d >= n_rows)
                throw std::runtime_error("chunk fits: the fit graph's edges are not sorted");
            const double w = weight_of(e);
            const bool unit = w == 1.0;
            put_varint(&out.ids, (static_cast<std::uint64_t>(d - prev) << 1) | (unit ? 1u : 0u));
            prev = d;
            ++degree;
            if (!unit) {
                put_le(&out.slots, static_cast<std::uint64_t>(table.index_of(w)), out.index_bytes);
                ++slots;
            }
            ++e;
        }
        if (degree > 0xffff)
            throw std::runtime_error("chunk fits: a row of more than 65535 edges");
        if (slots > 0xffff)
            throw std::runtime_error("chunk fits: a row of more than 65535 weight slots");
        out.degree[static_cast<std::size_t>(i)] = static_cast<std::uint16_t>(degree);
        out.slot_count[static_cast<std::size_t>(i)] = static_cast<std::uint16_t>(slots);
    }
    if (e != n_edges)
        throw std::runtime_error("chunk fits: the fit graph's edges are not sorted");
    return out;
}

/// Writes a chunk's compact image at `base` and returns its layout: the core
/// bitmap, the record blocks, the image's words, one weight index per slot and
/// the weight table. `image` is the compact form's arrays, `half` the encoded
/// half list whose slot indices and table the image's slots hold. The caller
/// writes its own header before the sections and rewrites it with the returned
/// offsets afterwards.
void write_graph_image(std::ofstream& out, std::int64_t base,
                       const std::vector<std::uint8_t>& core, const GraphImageArrays& image,
                       const HalfList& half, EncodedGraphHeader* h) {
    const std::int64_t rows = half.n_rows;
    if (image.records.empty() != (rows <= 0))
        throw std::logic_error("chunk fits: the image's records do not cover its rows");
    h->n_rows = half.n_rows;
    h->n_edges = half.n_edges;
    h->n_weights = half.n_weights;
    h->weight_index_bytes = half.index_bytes;
    h->max_degree = image.max_degree;
    out.seekp(base);
    h->core_offset = base;
    h->core_bytes = (rows + 7) / 8;
    {
        std::vector<std::uint8_t> bitmap(static_cast<std::size_t>(h->core_bytes), 0);
        for (std::int64_t i = 0; i < rows; ++i) {
            if (i < static_cast<std::int64_t>(core.size()) && core[static_cast<std::size_t>(i)])
                bitmap[static_cast<std::size_t>(i >> 3)] |= static_cast<std::uint8_t>(1u << (i & 7));
        }
        out.write(reinterpret_cast<const char*>(bitmap.data()),
                  static_cast<std::streamsize>(bitmap.size()));
    }
    h->records_offset = static_cast<std::int64_t>(out.tellp());
    h->records_bytes = static_cast<std::int64_t>(image.records.size());
    out.write(reinterpret_cast<const char*>(image.records.data()),
              static_cast<std::streamsize>(h->records_bytes));
    // The words beyond the counted ones (the builder's eight trailing words)
    // are not part of the image's bytes.
    const std::int64_t total_words =
        static_cast<std::int64_t>(image.words.size() >= 8 ? image.words.size() - 8 : 0);
    h->words_offset = static_cast<std::int64_t>(out.tellp());
    h->words_bytes = total_words * static_cast<std::int64_t>(sizeof(std::uint16_t));
    out.write(reinterpret_cast<const char*>(image.words.data()),
              static_cast<std::streamsize>(h->words_bytes));
    h->slots_offset = static_cast<std::int64_t>(out.tellp());
    h->slots_bytes = static_cast<std::int64_t>(half.slots.size());
    out.write(reinterpret_cast<const char*>(half.slots.data()),
              static_cast<std::streamsize>(h->slots_bytes));
    h->table_offset = static_cast<std::int64_t>(out.tellp());
    h->table_bytes = static_cast<std::int64_t>(half.table.size() * sizeof(double));
    out.write(reinterpret_cast<const char*>(half.table.data()),
              static_cast<std::streamsize>(h->table_bytes));
    h->end_offset = static_cast<std::int64_t>(out.tellp());
    if (!out) throw std::runtime_error("chunk fits: cannot write the graph image");
}

/// Read a cache's compact image into `arrays`, reusing the caller's buffers:
/// the core flags, the record blocks, the words and the slots through the
/// chunk's table. Nothing is decoded edge by edge: the records and the words
/// are copied and the slots are one table lookup each, so the result is what
/// the writer had whatever the thread count.
void read_graph_image(std::ifstream& in, const std::string& path, const EncodedGraphHeader& h,
                      std::vector<std::uint8_t>* core, GraphImageArrays* arrays) {
    using Graph = MoleculeGraph<NarrowMoleculeIndex>;
    auto fail = [&](const char* what) { throw std::runtime_error(std::string("chunk fits: ") + what +
                                                                 " in '" + path + "'"); };
    const auto t0 = clock_type::now();
    const std::size_t rows = static_cast<std::size_t>(std::max<std::int64_t>(0, h.n_rows));
    auto read_at = [&](std::int64_t offset, std::int64_t bytes, void* dst, const char* what) {
        if (bytes <= 0) return;
        in.clear();
        in.seekg(offset);
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (!in) fail(what);
    };
    if (core != nullptr) {
        std::vector<std::uint8_t> bitmap(static_cast<std::size_t>((h.n_rows + 7) / 8), 0);
        read_at(h.core_offset, static_cast<std::int64_t>(bitmap.size()), bitmap.data(),
                "truncated core flags");
        core->resize(rows);
        for (std::size_t i = 0; i < rows; ++i)
            (*core)[i] = static_cast<std::uint8_t>((bitmap[i >> 3] >> (i & 7)) & 1u);
    }
    // The record blocks: their size says which of the two count layouts the
    // image uses (the reader needs the same record size the writer had).
    const std::int64_t blocks = (static_cast<std::int64_t>(rows) + 15) / 16;
    bool wide = false;
    if (h.records_bytes == blocks * Graph::kByteRecordSize) {
        wide = false;
    } else if (h.records_bytes == blocks * Graph::kWideRecordSize) {
        wide = true;
    } else {
        fail("a record section that matches neither record layout");
    }
    const std::int64_t record_size = wide ? Graph::kWideRecordSize : Graph::kByteRecordSize;
    arrays->records.resize(static_cast<std::size_t>(h.records_bytes));
    read_at(h.records_offset, h.records_bytes, arrays->records.data(), "truncated records");
    arrays->n = static_cast<std::int64_t>(rows);
    arrays->nnz = 2 * h.n_edges;
    arrays->max_degree = h.max_degree;
    arrays->wide_counts = wide;

    // The words: the image's own stream, straight into the graph's array
    // (whose eight trailing words the builder keeps).
    if (h.words_bytes % 2 != 0) fail("an odd word section");
    const std::size_t total_words = static_cast<std::size_t>(h.words_bytes / 2);
    arrays->words.resize(total_words + 8);
    read_at(h.words_offset, h.words_bytes, arrays->words.data(), "truncated entry words");
    std::memset(arrays->words.data() + total_words, 0, 8 * sizeof(std::uint16_t));

    // The slots: one index per non-unit edge, resolved through the chunk's
    // table (the doubles the E-step reads, or the weight-index form).
    std::vector<double> table(static_cast<std::size_t>(std::max<std::int64_t>(0, h.n_weights)));
    read_at(h.table_offset, static_cast<std::int64_t>(table.size() * sizeof(double)),
            table.data(), "truncated weight table");
    const std::size_t slots = static_cast<std::size_t>(std::max<std::int64_t>(0, h.slots_bytes)) /
                              static_cast<std::size_t>(std::max<std::int32_t>(1, h.weight_index_bytes));
    if (static_cast<std::int64_t>(slots) * h.weight_index_bytes != h.slots_bytes)
        fail("a slot section that is not a whole number of indices");
    std::vector<std::uint8_t> indices(
        static_cast<std::size_t>(std::max<std::int64_t>(0, h.slots_bytes)));
    read_at(h.slots_offset, h.slots_bytes, indices.data(), "truncated weight indices");
    // Eight slots at a time: their index loads and their table loads are
    // independent, so the table's (L2) latency hides behind the stores. One
    // slot at a time is a dependent chain and costs 3-4x per slot, which on
    // the 25.1 M crop's MRF graph is 0.5 s of the iteration's 0.9 s of decode.
    const std::size_t width = static_cast<std::size_t>(h.weight_index_bytes);
    auto raise_if_beyond_table = [&](const std::size_t* idx, std::size_t count) {
        for (std::size_t j = 0; j < count; ++j) {
            if (idx[j] >= table.size()) fail("a weight index beyond its table");
        }
    };
    if (test_weight_index_image()) {
        arrays->weight_index_bytes = 4;
        arrays->weight_indices.resize(slots + 1);
        arrays->weight_indices[0] = 0;
        std::uint32_t* out = arrays->weight_indices.data() + 1;
        std::size_t k = 0;
        for (; k + 8 <= slots; k += 8) {
            std::size_t idx[8];
            for (std::size_t j = 0; j < 8; ++j)
                idx[j] = static_cast<std::size_t>(read_le_bytes(indices.data() + (k + j) * width,
                                                                h.weight_index_bytes));
            raise_if_beyond_table(idx, 8);
            for (std::size_t j = 0; j < 8; ++j) out[k + j] = static_cast<std::uint32_t>(idx[j]);
        }
        for (; k < slots; ++k) {
            const std::size_t index = static_cast<std::size_t>(read_le_bytes(
                indices.data() + k * width, h.weight_index_bytes));
            raise_if_beyond_table(&index, 1);
            out[k] = static_cast<std::uint32_t>(index);
        }
        arrays->weight_table = table;
        arrays->weights.clear();
    } else {
        arrays->weight_index_bytes = 0;
        arrays->weights.resize(slots + 1);
        arrays->weights[0] = 1.0;
        double* out = arrays->weights.data() + 1;
        const double* const t = table.data();
        std::size_t k = 0;
        for (; k + 8 <= slots; k += 8) {
            std::size_t i0 = static_cast<std::size_t>(read_le_bytes(indices.data() + k * width, h.weight_index_bytes));
            std::size_t i1 = static_cast<std::size_t>(read_le_bytes(indices.data() + (k + 1) * width, h.weight_index_bytes));
            std::size_t i2 = static_cast<std::size_t>(read_le_bytes(indices.data() + (k + 2) * width, h.weight_index_bytes));
            std::size_t i3 = static_cast<std::size_t>(read_le_bytes(indices.data() + (k + 3) * width, h.weight_index_bytes));
            std::size_t i4 = static_cast<std::size_t>(read_le_bytes(indices.data() + (k + 4) * width, h.weight_index_bytes));
            std::size_t i5 = static_cast<std::size_t>(read_le_bytes(indices.data() + (k + 5) * width, h.weight_index_bytes));
            std::size_t i6 = static_cast<std::size_t>(read_le_bytes(indices.data() + (k + 6) * width, h.weight_index_bytes));
            std::size_t i7 = static_cast<std::size_t>(read_le_bytes(indices.data() + (k + 7) * width, h.weight_index_bytes));
            const std::size_t idx[8] = {i0, i1, i2, i3, i4, i5, i6, i7};
            raise_if_beyond_table(idx, 8);
            const double w0 = t[i0], w1 = t[i1], w2 = t[i2], w3 = t[i3];
            const double w4 = t[i4], w5 = t[i5], w6 = t[i6], w7 = t[i7];
            out[k] = w0;
            out[k + 1] = w1;
            out[k + 2] = w2;
            out[k + 3] = w3;
            out[k + 4] = w4;
            out[k + 5] = w5;
            out[k + 6] = w6;
            out[k + 7] = w7;
        }
        for (; k < slots; ++k) {
            const std::size_t index = static_cast<std::size_t>(read_le_bytes(
                indices.data() + k * width, h.weight_index_bytes));
            raise_if_beyond_table(&index, 1);
            out[k] = t[index];
        }
        arrays->weight_indices.clear();
        arrays->weight_table.clear();
    }
    if (test_expand_log()) {
        const double seconds = seconds_since(t0);
        spdlog::info("graph image: {} rows, {} edges, {} slots, {} file bytes; read and rebuilt "
                     "in {:.3f} s ({:.1f} ns/row).",
                     static_cast<std::int64_t>(rows), h.n_edges, slots, h.end_offset, seconds,
                     rows == 0 ? 0.0 : seconds * 1e9 / static_cast<double>(rows));
    }
}

/// One worker's pass over every row's ids, in `[owner_begin, owner_end)`.
/// Every worker scans the whole id stream (the decode is a few nanoseconds per
/// edge) and writes only its own rows' counts, so the wall time is one scan
/// plus one worker's share of the writes - not the whole graph's. The
/// destination rows of the lower entries are the only cross-row state; each
/// row's belongs to exactly one worker, which is why the counts are disjoint.
void expand_count_rows(const HalfList& half, const std::vector<std::uint32_t>& slot_base,
                       std::int64_t owner_begin, std::int64_t owner_end,
                       GraphImageBuffers* buffers) {
    using Graph = MoleculeGraph<NarrowMoleculeIndex>;
    constexpr std::int64_t kDeltaMax = Graph::kDeltaMax;
    constexpr std::uint64_t kQEsc = Graph::kQEsc;
    const std::int64_t n = half.n_rows;
    const std::uint8_t* ids = half.ids.data();
    std::size_t id_pos = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const bool mine = i >= owner_begin && i < owner_end;
        std::int64_t prev = i;
        std::uint32_t upper_words = 0;
        std::uint32_t upper_entries = 0;
        std::uint32_t row_slot = 0;
        bool long_row = false;
        for (std::uint16_t j = 0; j < half.degree[static_cast<std::size_t>(i)]; ++j) {
            std::uint64_t v = 0;
            int shift = 0;
            while (true) {
                const std::uint8_t b = ids[id_pos++];
                v |= static_cast<std::uint64_t>(b & 0x7f) << shift;
                if ((b & 0x80) == 0) break;
                shift += 7;
            }
            const std::int64_t d = prev + static_cast<std::int64_t>(v >> 1);
            const bool unit = (v & 1) != 0;
            prev = d;
            const bool escaped = d - i > kDeltaMax;
            if (mine) {
                ++upper_entries;
                upper_words += escaped ? 5 : 1;
                long_row = long_row || escaped;
            }
            const std::uint32_t q_next = unit ? 0u : row_slot++;
            const std::size_t dst = static_cast<std::size_t>(d);
            if (dst < static_cast<std::size_t>(owner_begin) ||
                dst >= static_cast<std::size_t>(owner_end))
                continue;
            // The lower entry at row d, and its back-offset when the edge has
            // a weight slot.
            std::uint16_t& words = buffers->n_words[dst];
            words = static_cast<std::uint16_t>(words + (escaped ? 5u : 1u));
            if (escaped) buffers->long_row[dst] = 1;
            ++buffers->n_entries[dst];
            if (unit) continue;
            const std::uint64_t q =
                slot_base[dst] - (slot_base[static_cast<std::size_t>(i)] + q_next);
            if (q >= kQEsc) {
                words = static_cast<std::uint16_t>(words + 5u);
                buffers->long_row[dst] = 1;
            } else {
                words = static_cast<std::uint16_t>(words + 1u);
            }
        }
        if (!mine) continue;
        std::uint16_t& words = buffers->n_words[static_cast<std::size_t>(i)];
        words = static_cast<std::uint16_t>(words + upper_words);
        std::uint16_t& entries = buffers->n_entries[static_cast<std::size_t>(i)];
        entries = static_cast<std::uint16_t>(entries + upper_entries);
        buffers->upper_words[static_cast<std::size_t>(i)] =
            static_cast<std::uint16_t>(upper_words);
        if (long_row) buffers->long_row[static_cast<std::size_t>(i)] = 1;
    }
}

/// One worker's write pass: its own rows' upper entries and the lower entries
/// of its own destination rows (with their back-offsets).
void expand_write_rows(const HalfList& half, const std::vector<std::uint32_t>& slot_base,
                       std::int64_t owner_begin, std::int64_t owner_end,
                       const std::uint8_t* records, std::int64_t record_size, bool wide,
                       GraphImageBuffers* buffers, std::uint16_t* words) {
    using Graph = MoleculeGraph<NarrowMoleculeIndex>;
    constexpr std::int64_t kDeltaMax = Graph::kDeltaMax;
    constexpr std::int64_t kDeltaEsc = Graph::kDeltaEsc;
    constexpr std::uint64_t kQEsc = Graph::kQEsc;
    const std::int64_t n = half.n_rows;
    const std::size_t owned = static_cast<std::size_t>(std::max<std::int64_t>(0, owner_end - owner_begin));
    // The owner's own rows' word and slot bases and its lower-entry cursors:
    // only this worker touches them, so they stay local and small.
    std::vector<std::uint64_t> word_base(owned, 0);
    std::vector<std::uint32_t> slot_base_local(owned, 0);
    std::vector<std::uint16_t> low_cursor(owned, 0), bo_cursor(owned, 0);
    auto row_word_base = [&](std::int64_t i) {
        const std::uint8_t* rec = records + (i >> 4) * record_size;
        const unsigned in_block = static_cast<unsigned>(i & 15);
        std::uint64_t base = 0;
        std::memcpy(&base, rec, sizeof(base));
        if (wide) {
            for (unsigned k = 0; k < in_block; ++k) {
                std::uint32_t v = 0;
                std::memcpy(&v, rec + 16 + static_cast<std::size_t>(k) * 4, 4);
                base += v;
            }
        } else {
            base += Graph::prefix_bytes(rec + 16, in_block);
        }
        return base;
    };
    for (std::int64_t i = owner_begin; i < owner_end; ++i) {
        const std::size_t k = static_cast<std::size_t>(i - owner_begin);
        word_base[k] = row_word_base(i);
        slot_base_local[k] = slot_base[static_cast<std::size_t>(i)];
    }
    const std::uint8_t* ids = half.ids.data();
    std::size_t id_pos = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const bool mine = i >= owner_begin && i < owner_end;
        const std::uint64_t my_word_base =
            mine ? word_base[static_cast<std::size_t>(i - owner_begin)] : 0;
        std::int64_t prev = i;
        std::uint32_t upper_pos = 0;
        std::uint32_t row_slot = 0;
        for (std::uint16_t j = 0; j < half.degree[static_cast<std::size_t>(i)]; ++j) {
            std::uint64_t v = 0;
            int shift = 0;
            while (true) {
                const std::uint8_t b = ids[id_pos++];
                v |= static_cast<std::uint64_t>(b & 0x7f) << shift;
                if ((b & 0x80) == 0) break;
                shift += 7;
            }
            const std::int64_t d = prev + static_cast<std::int64_t>(v >> 1);
            const bool unit = (v & 1) != 0;
            prev = d;
            // The upper entry at row i, in its own id order.
            if (mine) {
                const std::int64_t delta_up = d - i;
                const std::int64_t code = delta_up > kDeltaMax ? kDeltaEsc : delta_up;
                const std::uint64_t at = my_word_base + upper_pos;
                words[at] = static_cast<std::uint16_t>(
                    static_cast<std::int16_t>(code * 2 + (unit ? 1 : 0)));
                std::uint64_t step = 1;
                if (delta_up > kDeltaMax) {
                    const std::uint64_t raw = static_cast<std::uint64_t>(delta_up);
                    for (int k = 0; k < 4; ++k)
                        words[at + 1 + static_cast<std::uint64_t>(k)] =
                            static_cast<std::uint16_t>(raw >> (16 * k));
                    step = 5;
                }
                upper_pos += static_cast<std::uint32_t>(step);
            }
            const std::uint32_t q_next = unit ? 0u : row_slot++;
            const std::size_t dst = static_cast<std::size_t>(d);
            if (dst < static_cast<std::size_t>(owner_begin) ||
                dst >= static_cast<std::size_t>(owner_end))
                continue;
            const std::size_t k = static_cast<std::size_t>(d - owner_begin);
            const bool long_row = buffers->long_row[dst] != 0 ||
                                  buffers->n_entries[dst] > 127;
            const std::uint64_t entry_at =
                word_base[k] + buffers->upper_words[dst] + low_cursor[k];
            const std::int64_t delta_down = i - d;
            const std::int64_t down_code = delta_down < -kDeltaMax ? kDeltaEsc : delta_down;
            words[entry_at] = static_cast<std::uint16_t>(
                static_cast<std::int16_t>(down_code * 2 + (unit ? 1 : 0)));
            std::uint64_t down_step = 1;
            if (delta_down < -kDeltaMax) {
                const std::uint64_t raw = static_cast<std::uint64_t>(delta_down);
                for (int k2 = 0; k2 < 4; ++k2)
                    words[entry_at + 1 + static_cast<std::uint64_t>(k2)] =
                        static_cast<std::uint16_t>(raw >> (16 * k2));
                down_step = 5;
            }
            low_cursor[k] = static_cast<std::uint16_t>(low_cursor[k] + down_step);
            if (unit) continue;
            // The back-offset: q slots back from the destination row's base.
            const std::uint64_t q =
                slot_base[dst] - (slot_base[static_cast<std::size_t>(i)] + q_next);
            const std::uint64_t bo_at = long_row
                ? entry_at + down_step
                : word_base[k] + buffers->n_entries[dst] + bo_cursor[k];
            words[bo_at] = static_cast<std::uint16_t>(q < kQEsc ? q : kQEsc);
            std::uint64_t bo_step = 1;
            if (q >= kQEsc) {
                for (int k2 = 0; k2 < 4; ++k2)
                    words[bo_at + 1 + static_cast<std::uint64_t>(k2)] =
                        static_cast<std::uint16_t>(q >> (16 * k2));
                bo_step = 5;
            }
            if (long_row) low_cursor[k] = static_cast<std::uint16_t>(low_cursor[k] + bo_step);
            else bo_cursor[k] = static_cast<std::uint16_t>(bo_cursor[k] + bo_step);
        }
    }
}

/// Expand a half list into the compact image's arrays (records, entry words
/// and weight slots): the form `MoleculeGraph` iterates and the noise sweep
/// reads. The image is the graph `from_sorted_edges()` builds from the same
/// edge list and weights, so every E-step sum keeps its bits. `arrays` is
/// reused (its vectors are the output buffers), and `buffers` keeps the
/// per-row counts and words of its records. The two passes are run
/// by every worker over the whole id stream, each writing only its own row
/// range: the id decode is a few nanoseconds per edge, so the wall cost is one
/// scan per pass plus one worker's share of the writes. Only the writer runs
/// this: a reader rebuilds the records from the stored counts and copies the
/// words (see `read_graph_image()`).
void expand_half_list(const HalfList& half, bool weight_index_slots,
                      GraphImageArrays* arrays, GraphImageBuffers* buffers) {
    using Graph = MoleculeGraph<NarrowMoleculeIndex>;
    const std::int64_t n = half.n_rows;
    const std::size_t rows = static_cast<std::size_t>(std::max<std::int64_t>(0, n));
    auto fail = [](const char* what) {
        throw std::runtime_error(std::string("chunk fits: the encoded graph has ") + what);
    };
    if (n == 0) {
        *arrays = GraphImageArrays();
        return;
    }
    // The slot base of every row: one slot per non-unit edge, slot 0 = 1.0.
    buffers->slot_base.resize(rows + 1);
    {
        // The slot bases are 32-bit: a chunk with more than 2^32 - 1 weight
        // slots would wrap them and overwrite other rows' words silently.
        std::uint64_t base = 1;
        for (std::size_t i = 0; i < rows; ++i) {
            buffers->slot_base[i] = static_cast<std::uint32_t>(base);
            base += half.slot_count[i];
            if (base > std::numeric_limits<std::uint32_t>::max()) fail("more than 2^32 - 1 weight slots");
        }
        buffers->slot_base[rows] = static_cast<std::uint32_t>(base);
    }
    const int workers = std::max(1, thread_pool_size());
    auto owner_range = [&](std::int64_t w, std::int64_t* begin, std::int64_t* end) {
        *begin = n * w / workers;
        *end = n * (w + 1) / workers;
    };
    auto run_workers = [&](auto&& task) {
        run_parallel_chunks(0, workers, 1, Scheduling::Static,
                            [&](std::int64_t begin, std::int64_t end, int) {
                                for (std::int64_t w = begin; w < end; ++w) {
                                    std::int64_t a = 0, b = 0;
                                    owner_range(w, &a, &b);
                                    task(a, b);
                                }
                            });
    };

    const bool trace = test_expand_log();
    const auto t0 = clock_type::now();
    // ---- pass A: the per-row entry and word counts, the long-row flags and
    // the back-offset escapes (whose slot base is known from the slot counts).
    buffers->n_words.assign(rows, 0);
    buffers->n_entries.assign(rows, 0);
    buffers->upper_words.assign(rows, 0);
    buffers->long_row.assign(rows, 0);
    run_workers([&](std::int64_t a, std::int64_t b) {
        expand_count_rows(half, buffers->slot_base, a, b, buffers);
    });
    const double t_a = seconds_since(t0);

    // ---- the records: the block bases, the per-row counts and the long flags
    std::int64_t max_entries = 0, max_words = 0, max_slots = 0;
    for (std::size_t i = 0; i < rows; ++i) {
        max_entries = std::max<std::int64_t>(max_entries, buffers->n_entries[i]);
        max_words = std::max<std::int64_t>(max_words, buffers->n_words[i]);
        max_slots = std::max<std::int64_t>(max_slots, half.slot_count[i]);
    }
    const bool wide = max_entries > 127 || max_words > 255 || max_slots > 255;
    const std::int64_t record_size = wide ? Graph::kWideRecordSize : Graph::kByteRecordSize;
    const std::int64_t blocks = (n + 15) / 16;
    arrays->records.assign(static_cast<std::size_t>(blocks * record_size), 0);
    arrays->n = n;
    arrays->nnz = 2 * half.n_edges;
    arrays->max_degree = max_entries;
    arrays->wide_counts = wide;
    std::int64_t total_words = 0;
    for (std::size_t i = 0; i < rows; ++i) total_words += buffers->n_words[i];
    arrays->words.assign(static_cast<std::size_t>(total_words + 8), 0);
    std::uint64_t word_pos = 0, slot_pos = 1;
    for (std::size_t i = 0; i < rows; ++i) {
        std::uint8_t* rec = arrays->records.data() + (i >> 4) * record_size;
        const unsigned row = static_cast<unsigned>(i & 15);
        if (row == 0) {
            std::memcpy(rec, &word_pos, sizeof(std::uint64_t));
            std::memcpy(rec + 8, &slot_pos, sizeof(std::uint64_t));
        }
        const std::uint64_t entries = buffers->n_entries[i];
        const std::uint64_t row_words = buffers->n_words[i];
        const std::uint64_t row_slots = half.slot_count[i];
        const bool long_row = buffers->long_row[i] != 0 || entries > 127;
        if (wide) {
            const std::uint32_t c0 = static_cast<std::uint32_t>(row_words);
            const std::uint32_t c1 = static_cast<std::uint32_t>(entries) |
                                     (long_row ? 0x80000000u : 0u);
            const std::uint32_t c2 = static_cast<std::uint32_t>(row_slots);
            std::memcpy(rec + 16 + static_cast<std::size_t>(row) * 4, &c0, 4);
            std::memcpy(rec + 80 + static_cast<std::size_t>(row) * 4, &c1, 4);
            std::memcpy(rec + 144 + static_cast<std::size_t>(row) * 4, &c2, 4);
        } else {
            rec[16 + row] = static_cast<std::uint8_t>(row_words);
            rec[32 + row] = static_cast<std::uint8_t>(entries) |
                            (long_row ? static_cast<std::uint8_t>(0x80) : 0);
            rec[48 + row] = static_cast<std::uint8_t>(row_slots);
        }
        word_pos += row_words;
        slot_pos += row_slots;
    }

    // The weight slots: the table's doubles, or its indices (the weight-index
    // form). Slot 0 holds the table's 1.0 (a unit edge has no slot), so the
    // file's first index is the array's second.
    const std::size_t slots = half.slots.size() / static_cast<std::size_t>(half.index_bytes);
    if (weight_index_slots) {
        arrays->weight_index_bytes = 4;
        arrays->weight_indices.resize(slots + 1);
        arrays->weight_indices[0] = 0;
        for (std::size_t k = 0; k < slots; ++k)
            arrays->weight_indices[k + 1] = static_cast<std::uint32_t>(
                read_le_bytes(half.slots.data() + k * static_cast<std::size_t>(half.index_bytes),
                              half.index_bytes));
        arrays->weight_table = half.table;
        arrays->weights.clear();
    } else {
        arrays->weight_index_bytes = 0;
        arrays->weights.resize(slots + 1);
        arrays->weights[0] = 1.0;
        for (std::size_t k = 0; k < slots; ++k) {
            const std::size_t index = static_cast<std::size_t>(
                read_le_bytes(half.slots.data() + k * static_cast<std::size_t>(half.index_bytes),
                              half.index_bytes));
            if (index >= half.table.size()) fail("a weight index beyond its table");
            arrays->weights[k + 1] = half.table[index];
        }
        arrays->weight_indices.clear();
        arrays->weight_table.clear();
    }

    // ---- pass B: the entry words and the back-offsets of both directions.
    // A row's upper entries follow its own ids from the start of its words; a
    // lower entry is appended at its destination row after those upper words.
    // A short row keeps its back-offsets after all its entries, a long row
    // right after the entry it belongs to.
    std::uint16_t* words = arrays->words.data();
    const std::uint8_t* records = arrays->records.data();
    const double t_records = seconds_since(t0) - t_a;
    run_workers([&](std::int64_t a, std::int64_t b) {
        expand_write_rows(half, buffers->slot_base, a, b, records, record_size, wide,
                          buffers, words);
    });
    if (trace) {
        const double total = seconds_since(t0);
        spdlog::info("graph image write: {} rows, {} edges, {} slots; pass A {:.3f} s, records "
                     "and slots {:.3f} s, pass B {:.3f} s, total {:.3f} s, {} worker(s).",
                     n, half.n_edges, half.slots.size() / std::size_t(half.index_bytes), t_a,
                     t_records, total - t_a - t_records, total,
                     std::max(1, thread_pool_size()));
    }
}

std::int64_t graph_image_bytes(const GraphImageArrays& arrays) {
    return static_cast<std::int64_t>(arrays.records.size()) +
           static_cast<std::int64_t>(arrays.words.size() * sizeof(std::uint16_t)) +
           static_cast<std::int64_t>(arrays.weights.size() * sizeof(double)) +
           static_cast<std::int64_t>(arrays.weight_indices.size() * sizeof(std::uint32_t)) +
           static_cast<std::int64_t>(arrays.weight_table.size() * sizeof(double));
}

// ============================================================================
// Value streams and exact quantiles
// ============================================================================

constexpr std::int64_t kHistogramBins = 1 << 20;
constexpr double kLogLo = -30.0;
constexpr double kLogHi = 30.0;
/// A refinement bin larger than this narrows before collecting (a degenerate
/// value set: all distances equal, ...).
constexpr std::int64_t kCollectCap = 4'000'000;
/// The active collect cap. Mutable only for the tests, which force narrow
/// mode on a handful of values (`set_collect_cap_for_tests()`); production
/// runs never change it.
std::int64_t g_collect_cap = kCollectCap;
std::int64_t collect_cap() { return g_collect_cap; }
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

std::int64_t sub_bin(double logv, double lo, double hi) {
    const double v = clamp_log(logv);
    if (!(v > lo)) return 0;
    if (!(v < hi)) return kHistogramBins - 1;
    const double x = (v - lo) / (hi - lo) * static_cast<double>(kHistogramBins);
    return std::clamp<std::int64_t>(static_cast<std::int64_t>(x), 0, kHistogramBins - 1);
}

/// Walk every value of the phase-1 files, one chunk at a time:
///  - `on_distance(log10(max(d, 1e-30)), d)` for the k-th neighbour distances
///    of the core molecules (all molecules in the independent mode);
///  - `on_edge(log10(max(v, 1e-30)), v)` for the length `v` of every canonical
///    edge in the piece's normalised units (every edge in the independent
///    mode); a chunk with `clustering_graph` reads them from its `.mgraph`.
template <class DistSink, class EdgeSink>
void walk_chunk_values(const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
                       double piece_factor, bool all_rows_core,
                       DistSink&& on_distance, EdgeSink&& on_edge) {
    std::vector<double> buffer;
    std::vector<std::uint8_t> flags;
    for (const auto& chunk : chunks) {
        NbrFile file(chunk_nbr_path(dir, chunk.chunk_id));
        const NbrHeader& h = file.header();
        const double ratio = all_rows_core ? 1.0 : chunk.normalization_factor / piece_factor;
        if (h.n_rows > 0) {
            if (!all_rows_core) file.read(h.core_offset, 0, h.n_rows, &flags);
            for (std::int64_t begin = 0; begin < h.n_rows; begin += kReadBlock) {
                const std::int64_t count = std::min(kReadBlock, h.n_rows - begin);
                file.read(h.distance_offset, begin, count, &buffer);
                for (std::int64_t i = 0; i < count; ++i) {
                    if (!all_rows_core && flags[static_cast<std::size_t>(begin + i)] == 0) continue;
                    const double d = buffer[static_cast<std::size_t>(i)];
                    on_distance(std::log10(std::max(d, 1e-30)), d);
                }
            }
        }
        if (chunk.clustering_graph) {
            // The segmentation graph is the second adjacency: its lengths, and
            // its own canonical edges (the one counted by the chunk that owns
            // the smaller store row of its ends).
            MrfGraphFile graph(chunk_mrf_graph_path(dir, chunk.chunk_id), h.n_rows);
            std::vector<std::uint8_t> core;
            std::vector<std::int32_t> store_row, src, dst;
            if (!all_rows_core) {
                file.read(h.core_offset, 0, h.n_rows, &core);
                file.read(h.row_offset, 0, h.n_rows, &store_row);
            }
            for (std::int64_t begin = 0; begin < graph.n_edges(); begin += kReadBlock) {
                const std::int64_t count = std::min(kReadBlock, graph.n_edges() - begin);
                graph.read_lengths(begin, count, &buffer);
                if (!all_rows_core) graph.read_endpoints(begin, count, &src, &dst);
                for (std::int64_t i = 0; i < count; ++i) {
                    if (!all_rows_core) {
                        const std::size_t lo = static_cast<std::size_t>(src[static_cast<std::size_t>(i)]);
                        const std::size_t hi = static_cast<std::size_t>(dst[static_cast<std::size_t>(i)]);
                        if (!core[store_row[lo] <= store_row[hi] ? lo : hi]) continue;
                    }
                    const double v = buffer[static_cast<std::size_t>(i)] * ratio;
                    on_edge(std::log10(std::max(v, 1e-30)), v);
                }
            }
        } else if (h.n_edges > 0) {
            if (!all_rows_core) file.read(h.counted_offset, 0, h.n_edges, &flags);
            for (std::int64_t begin = 0; begin < h.n_edges; begin += kReadBlock) {
                const std::int64_t count = std::min(kReadBlock, h.n_edges - begin);
                file.read(h.length_offset, begin, count, &buffer);
                for (std::int64_t i = 0; i < count; ++i) {
                    if (!all_rows_core && flags[static_cast<std::size_t>(begin + i)] == 0) continue;
                    const double v = buffer[static_cast<std::size_t>(i)] * ratio;
                    on_edge(std::log10(std::max(v, 1e-30)), v);
                }
            }
        }
    }
}

/// The kinds of value stream the fits need.
enum class ValueKind { Distances, LogLengths, LogDeviations, KeptLengths };

/// One stream over the phase-1 files.
struct ValueStream {
    const std::string* dir = nullptr;
    const std::vector<ChunkPhase1Info>* chunks = nullptr;
    double piece_factor = 1.0;
    bool all_rows_core = false;
    ValueKind kind = ValueKind::Distances;
    /// The median (LogDeviations) or the threshold (KeptLengths).
    double origin = 0.0;

    ValueStream with_kind(ValueKind k) const {
        ValueStream s = *this;
        s.kind = k;
        return s;
    }
};

/// Emit the stream's (log value, value) pairs, transformed to its kind.
template <class Sink>
void walk_stream(const ValueStream& stream, Sink&& sink) {
    auto no_distance = [](double, double) {};
    auto no_edge = [](double, double) {};
    auto distance_sink = [&](double logv, double v) {
        if (stream.kind == ValueKind::Distances) sink(logv, v);
    };
    auto edge_sink = [&](double logv, double v) {
        switch (stream.kind) {
            case ValueKind::LogLengths:
                sink(logv, v);
                break;
            case ValueKind::LogDeviations: {
                const double dev = std::abs(logv - stream.origin);
                sink(dev, dev);
                break;
            }
            case ValueKind::KeptLengths:
                if (logv < stream.origin) sink(logv, v);
                break;
            case ValueKind::Distances:
                break;
        }
    };
    if (stream.kind == ValueKind::Distances) {
        walk_chunk_values(*stream.dir, *stream.chunks, stream.piece_factor,
                          stream.all_rows_core, distance_sink, no_edge);
    } else {
        walk_chunk_values(*stream.dir, *stream.chunks, stream.piece_factor,
                          stream.all_rows_core, no_distance, edge_sink);
    }
}

/// One narrowing step of a refinement: the parent range `sub_bin` was
/// evaluated on (exactly the `lo`/`hi` the counting pass used) and the
/// sub-bin the request followed into.
struct RefineLevel {
    double lo = 0.0;
    double hi = 0.0;
    std::int64_t bin = 0;
};

/// A rank of a stream that is being located: the value at `rank` lies in
/// the refinement bin the request walked into (see `request_selects`).
struct RankRequest {
    std::int64_t rank = 0;
    std::int64_t below = 0;   ///< values below the current bin
    std::int64_t top_bin = 0; ///< the top-level histogram bin the rank fell into
    std::vector<RefineLevel> path;  ///< the narrowings so far
    double lo = kLogLo;       ///< the parent range of the next sub_bin() pass
    double hi = kLogHi;
    std::int64_t in_range = 0;
    bool exact = false;
    bool collect = false;     ///< the next pass gathers the values of the bin
    double log_value = 0.0;
    double raw_value = 0.0;
    std::vector<std::uint64_t> sub_counts;
    std::vector<std::pair<double, double>> collected;
};

/// Locate the bin of a rank in a finished histogram.
RankRequest request_from_histogram(const std::vector<std::uint64_t>& counts,
                                   std::int64_t rank) {
    RankRequest request;
    request.rank = rank;
    std::int64_t below = 0;
    for (std::int64_t bin = 0; bin < kHistogramBins; ++bin) {
        const std::int64_t count = static_cast<std::int64_t>(counts[static_cast<std::size_t>(bin)]);
        if (rank < below + count) {
            request.below = below;
            request.top_bin = bin;
            request.lo = bin_log_lo(bin);
            request.hi = bin_log_hi(bin);
            request.in_range = count;
            request.collect = count <= collect_cap();
            return request;
        }
        below += count;
    }
    throw std::runtime_error("chunk fits: a quantile rank is outside its histogram");
}

/// Does `logv` belong to the request's current refinement bin?
///
/// Membership is decided by the very index functions that counted the bin
/// (`histogram_bin` for the top level, `sub_bin` on the recorded parent range
/// at every narrowing), so a value counted in a pass is collected in the next
/// pass by construction. A range test against `bin_log_lo()`/`bin_log_hi()`
/// (or against the recomputed sub-bin bounds) can disagree with the index
/// functions by one rounding near a bin edge, which dropped or added a value
/// and made `collected.size() != in_range` -- or, when the counts cancelled,
/// silently selected a wrong rank.
bool request_selects(const RankRequest& request, double logv) {
    if (histogram_bin(logv) != request.top_bin) return false;
    for (const auto& level : request.path) {
        if (sub_bin(logv, level.lo, level.hi) != level.bin) return false;
    }
    return true;
}

/// Feed one value of a pass to a request.
void feed_request(RankRequest& request, double logv, double value) {
    if (request.exact) return;
    if (!request_selects(request, logv)) return;
    if (request.collect) {
        request.collected.emplace_back(logv, value);
    } else {
        if (request.sub_counts.empty()) request.sub_counts.assign(kHistogramBins, 0);
        ++request.sub_counts[static_cast<std::size_t>(sub_bin(logv, request.lo, request.hi))];
    }
}

/// Finish a pass: collect mode sorts and reads the exact value; narrow mode
/// moves to the sub-bin that holds the rank.
void finish_request(RankRequest& request) {
    if (request.exact) return;
    if (request.collect) {
        // By construction the pass collected exactly the values the counts
        // attribute to this bin (see request_selects()); keep the check as a
        // tripwire against a future member that diverges from the counts.
        if (static_cast<std::int64_t>(request.collected.size()) != request.in_range) {
            throw std::runtime_error("chunk fits: a refinement bin changed between passes");
        }
        // (log value, raw value): the order of the raw values (log10 is
        // monotone), ties in the log broken by the value itself.
        std::sort(request.collected.begin(), request.collected.end());
        const auto& hit = request.collected[static_cast<std::size_t>(request.rank - request.below)];
        request.log_value = hit.first;
        request.raw_value = hit.second;
        request.exact = true;
        std::vector<std::pair<double, double>>().swap(request.collected);
        std::vector<std::uint64_t>().swap(request.sub_counts);
        return;
    }
    // Narrow to the sub-bin that holds the rank.
    const std::int64_t rel = request.rank - request.below;
    std::int64_t below = 0;
    for (std::int64_t bin = 0; bin < kHistogramBins; ++bin) {
        const std::int64_t count =
            static_cast<std::int64_t>(request.sub_counts[static_cast<std::size_t>(bin)]);
        if (rel < below + count) {
            const double lo = request.lo;
            const double hi = request.hi;
            // Record the parent range exactly as this pass's sub_bin() saw it:
            // the next pass counts and collects with the same evaluation.
            request.path.push_back({lo, hi, bin});
            request.below += below;
            request.lo = lo + (hi - lo) * static_cast<double>(bin) /
                               static_cast<double>(kHistogramBins);
            request.hi = lo + (hi - lo) * static_cast<double>(bin + 1) /
                               static_cast<double>(kHistogramBins);
            request.in_range = count;
            request.collect = count <= collect_cap();
            if (request.collect) std::vector<std::uint64_t>().swap(request.sub_counts);
            else std::fill(request.sub_counts.begin(), request.sub_counts.end(), 0u);
            return;
        }
        below += count;
    }
    throw std::runtime_error("chunk fits: a refinement rank is outside its bin");
}

bool any_pending(const std::vector<RankRequest>& requests) {
    for (const auto& r : requests) if (!r.exact) return true;
    return false;
}

/// Resolve the requests of two streams that are both the plain value streams
/// (distances, log lengths) with shared passes.
void resolve_pair(const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
                  double piece_factor, bool all_rows_core,
                  std::vector<RankRequest>* distance_requests,
                  std::vector<RankRequest>* edge_requests, int* passes) {
    for (int round = 0; round < 128; ++round) {
        const bool want_distance = any_pending(*distance_requests);
        const bool want_edge = any_pending(*edge_requests);
        if (!want_distance && !want_edge) return;
        auto dist_sink = [&](double logv, double v) {
            for (auto& r : *distance_requests) feed_request(r, logv, v);
        };
        auto edge_sink = [&](double logv, double v) {
            for (auto& r : *edge_requests) feed_request(r, logv, v);
        };
        auto no_distance = [](double, double) {};
        auto no_edge = [](double, double) {};
        if (want_distance && want_edge) {
            walk_chunk_values(dir, chunks, piece_factor, all_rows_core, dist_sink, edge_sink);
        } else if (want_distance) {
            walk_chunk_values(dir, chunks, piece_factor, all_rows_core, dist_sink, no_edge);
        } else {
            walk_chunk_values(dir, chunks, piece_factor, all_rows_core, no_distance, edge_sink);
        }
        ++*passes;
        for (auto* list : {distance_requests, edge_requests}) {
            for (auto& r : *list) finish_request(r);
        }
    }
    throw std::runtime_error("chunk fits: a quantile refinement did not converge");
}

/// Resolve the requests of one (possibly derived) stream.
void resolve_stream(const ValueStream& stream, std::vector<RankRequest>* requests, int* passes) {
    for (int round = 0; round < 128; ++round) {
        if (!any_pending(*requests)) return;
        walk_stream(stream, [&](double logv, double v) {
            for (auto& r : *requests) feed_request(r, logv, v);
        });
        ++*passes;
        for (auto& r : *requests) finish_request(r);
    }
    throw std::runtime_error("chunk fits: a quantile refinement did not converge");
}

/// The histogram of a stream.
std::vector<std::uint64_t> stream_histogram(const ValueStream& stream, std::int64_t* total,
                                            int* passes) {
    std::vector<std::uint64_t> counts(kHistogramBins, 0);
    std::int64_t n = 0;
    walk_stream(stream, [&](double logv, double) {
        ++counts[static_cast<std::size_t>(histogram_bin(logv))];
        ++n;
    });
    ++*passes;
    *total = n;
    return counts;
}

/// One quantile of a stream: the rank interpolation and the requests that
/// resolve its two values.
struct QuantileRequest {
    QuantileInterpolation interpolation;
    int first = 0;   ///< index in the request list
    int count = 1;   ///< 1 when both ranks are the same value
    bool log_space = false;
};

QuantileRequest make_quantile(const std::vector<std::uint64_t>& counts, std::int64_t total,
                              double p, bool log_space, std::vector<RankRequest>* requests) {
    QuantileRequest out;
    out.interpolation = quantile_interpolation(total, p);
    out.log_space = log_space;
    out.first = static_cast<int>(requests->size());
    requests->push_back(request_from_histogram(counts, out.interpolation.lo));
    if (out.interpolation.lo != out.interpolation.hi) {
        requests->push_back(request_from_histogram(counts, out.interpolation.hi));
        out.count = 2;
    }
    return out;
}

/// The quantile value with `quantile_sorted()`'s interpolation.
double interpolate_quantile(const std::vector<RankRequest>& requests,
                            const QuantileRequest& q) {
    const RankRequest& lo = requests[static_cast<std::size_t>(q.first)];
    const double lo_value = q.log_space ? lo.log_value : lo.raw_value;
    if (q.count == 1) return lo_value;
    const RankRequest& hi = requests[static_cast<std::size_t>(q.first + 1)];
    const double hi_value = q.log_space ? hi.log_value : hi.raw_value;
    return lo_value * (1.0 - q.interpolation.frac) + hi_value * q.interpolation.frac;
}

// ============================================================================
// Phase 1
// ============================================================================

template <class IdxT>
ChunkPhase1Info phase1_one(const std::string& dir, const ChunkStore& store, int chunk_id,
                           int nn_id) {
    const auto t0 = clock_type::now();
    ChunkPhase1Info info;
    info.chunk_id = chunk_id;
    info.nn_id = nn_id;

    MoleculeData data = store.load_chunk(chunk_id);
    std::vector<std::uint8_t> core;
    store.load_flags(chunk_id, &core);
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
        info.component = chunk.component;
        info.local_id = chunk.local_id;
    }
    info.rows = n;
    info.core_rows = count_ones(core);
    info.has_z = data.is_3d();

    // The monolith's processing order, so that a piece that fits one chunk
    // reproduces the monolith's confidence stage bitwise.
    std::vector<IdxT> order = spatial_molecule_order<IdxT>(data);
    if (!order.empty()) {
        permute_molecules(data, order);
        permute_to_order(core, order);
        permute_to_order(data.input_row, order);
    }
    std::vector<std::int32_t> store_row(static_cast<std::size_t>(n));
    for (std::int64_t j = 0; j < n; ++j) {
        store_row[static_cast<std::size_t>(j)] =
            static_cast<std::int32_t>(order.empty() ? j : order[static_cast<std::size_t>(j)]);
    }

    // Today's confidence stage: the k-th neighbour distances and the
    // unfiltered graph. The graph's duplicate-point jitter draws from the
    // global RNG; phase 1 starts it from the process's initial seed and
    // restores the state afterwards, so a chunk's graph is a function of the
    // chunk's molecules only. A piece that fits one chunk then gets exactly
    // the monolith's graph, and the order the chunks are processed in does not
    // matter.
    Eigen::MatrixXd pos = data.position_matrix();
    std::vector<double> distances = knn_kth_distances<IdxT>(pos, nn_id + 1, nn_id);
    const std::array<std::uint64_t, 4> saved_rng_state = global_xoshiro_rng().state();
    reset_global_xoshiro_rng();
    // The normalization and the duplicate search of the confidence stage, once:
    // the graph stage recomputes the same adjacency with fresh jitter draws
    // (the monolith does), so the second build jitters the recorded duplicate
    // points instead of searching for them again.
    const auto t_adjacency = clock_type::now();
    double normalization_factor = 1.0;
    normalize_points_only(pos, &normalization_factor);
    const AdjacencyPreparation preparation = prepare_adjacency(pos);
    const double prepare_seconds = seconds_since(t_adjacency);
    AdjacencyResult<IdxT> edges = adjacency_list_normalized<IdxT>(
        pos, preparation, /*filter=*/false, /*n_mads=*/2.0, /*k_adj=*/5, AdjacencyType::Auto,
        normalization_factor);
    const double confidence_adjacency_seconds = seconds_since(t_adjacency) - prepare_seconds;
    const std::array<std::uint64_t, 4> after_confidence_adjacency =
        global_xoshiro_rng().state();
    info.prepare_seconds = prepare_seconds;
    info.confidence_adjacency_seconds = confidence_adjacency_seconds;
    const int jittered_points = static_cast<int>(preparation.duplicates.size());
    global_xoshiro_rng().set_state(saved_rng_state);

    // The exact bounding box of the chunk: the union over the chunks is the
    // piece's, which fixes the normalisation factor of the piece's quantiles.
    {
        const auto [x0, x1] = std::minmax_element(data.x.begin(), data.x.end());
        const auto [y0, y1] = std::minmax_element(data.y.begin(), data.y.end());
        info.x_min = *x0;
        info.x_max = *x1;
        info.y_min = *y0;
        info.y_max = *y1;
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

    // The file: header, then the sections.
    NbrHeader header;
    header.chunk_id = chunk_id;
    header.component = info.component;
    header.local_id = info.local_id;
    header.flags = info.has_z ? kNbrFlagHasZ : 0;
    header.nn_id = nn_id;
    header.n_rows = n;
    header.n_core = info.core_rows;
    header.n_edges = n_edges;
    header.n_counted = n_counted;
    header.normalization_factor = info.normalization_factor;
    header.bbox[0] = info.x_min;
    header.bbox[1] = info.x_max;
    header.bbox[2] = info.y_min;
    header.bbox[3] = info.y_max;
    header.bbox[4] = info.z_min;
    header.bbox[5] = info.z_max;
    header.distance_offset = kNbrHeaderBytes;
    header.core_offset = header.distance_offset + n * static_cast<std::int64_t>(sizeof(double));
    header.prior_offset = header.core_offset + n * static_cast<std::int64_t>(sizeof(std::uint8_t));
    header.src_offset = header.prior_offset + n * static_cast<std::int64_t>(sizeof(std::int32_t));
    header.dst_offset = header.src_offset + n_edges * static_cast<std::int64_t>(sizeof(std::int32_t));
    header.length_offset = header.dst_offset + n_edges * static_cast<std::int64_t>(sizeof(std::int32_t));
    header.counted_offset = header.length_offset + n_edges * static_cast<std::int64_t>(sizeof(double));
    header.row_offset = header.counted_offset + n_edges * static_cast<std::int64_t>(sizeof(std::uint8_t));

    std::vector<std::int32_t> src(static_cast<std::size_t>(n_edges));
    std::vector<std::int32_t> dst(static_cast<std::size_t>(n_edges));
    for (std::int64_t e = 0; e < n_edges; ++e) {
        src[static_cast<std::size_t>(e)] =
            static_cast<std::int32_t>(edges.edge_src[static_cast<std::size_t>(e)]);
        dst[static_cast<std::size_t>(e)] =
            static_cast<std::int32_t>(edges.edge_dst[static_cast<std::size_t>(e)]);
    }
    std::vector<IdxT>().swap(edges.edge_src);
    std::vector<IdxT>().swap(edges.edge_dst);

    const std::string path = chunk_nbr_path(dir, chunk_id);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    write_nbr_header(out, header);
    auto write_section = [&](const void* data, std::int64_t bytes) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    };
    write_section(distances.data(), n * static_cast<std::int64_t>(sizeof(double)));
    write_section(core.data(), n * static_cast<std::int64_t>(sizeof(std::uint8_t)));
    write_section(prior.data(), n * static_cast<std::int64_t>(sizeof(std::int32_t)));
    write_section(src.data(), n_edges * static_cast<std::int64_t>(sizeof(std::int32_t)));
    write_section(dst.data(), n_edges * static_cast<std::int64_t>(sizeof(std::int32_t)));
    write_section(edges.edge_dists.data(), n_edges * static_cast<std::int64_t>(sizeof(double)));
    write_section(counted.data(), n_edges * static_cast<std::int64_t>(sizeof(std::uint8_t)));
    write_section(store_row.data(), n * static_cast<std::int64_t>(sizeof(std::int32_t)));
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");

    // The graph stage rebuilds the adjacency after the confidence stage when
    // duplicate points were jittered; that second draw is the graph the
    // clustering sees. Write it next to the confidence graph so the MRF fit
    // gets the monolith's graph. Without duplicate points the two graphs are
    // equal and `.nbr` stays the only edge list.
    std::vector<double>().swap(edges.edge_dists);
    const std::string graph_path = chunk_mrf_graph_path(dir, chunk_id);
    {
        std::error_code ec;
        fs::remove(graph_path, ec);
        // The filtered fit graph depends on this chunk's unfiltered edges and
        // on the quantiles, and the noise fit's cache on its distances and
        // edges; phase 1 invalidates both with the edge list.
        fs::remove(chunk_mrf_fit_graph_path(dir, chunk_id), ec);
        fs::remove(chunk_noise_cache_path(dir, chunk_id), ec);
    }
    if (edges.normalize_rng_draws != 0) {
        global_xoshiro_rng().set_state(after_confidence_adjacency);
        const auto t_graph = clock_type::now();
        // The same cloud, normalized (the same divisor) and jittered with the
        // next draws; the duplicate points are the ones the search found.
        Eigen::MatrixXd graph_pos = data.position_matrix();
        double graph_factor = 1.0;
        normalize_points_only(graph_pos, &graph_factor);
        if (graph_factor != normalization_factor) {
            // The same cloud normalizes to the same divisor: a differing one
            // would silently rescale the graph's lengths and thresholds.
            throw std::runtime_error("chunk fits: chunk " + std::to_string(chunk_id) +
                                     " changed its normalization factor between the two "
                                     "adjacencies");
        }
        AdjacencyResult<IdxT> clustering_edges = adjacency_list_normalized<IdxT>(
            std::move(graph_pos), preparation, /*filter=*/false, /*n_mads=*/2.0,
            /*k_adj=*/5, AdjacencyType::Auto, graph_factor);
        info.graph_adjacency_seconds = seconds_since(t_graph);
        global_xoshiro_rng().set_state(saved_rng_state);
        const std::int64_t n_clustering_edges =
            static_cast<std::int64_t>(clustering_edges.edge_src.size());
        std::vector<std::int32_t> clustering_src(static_cast<std::size_t>(n_clustering_edges));
        std::vector<std::int32_t> clustering_dst(static_cast<std::size_t>(n_clustering_edges));
        for (std::int64_t e = 0; e < n_clustering_edges; ++e) {
            clustering_src[static_cast<std::size_t>(e)] =
                static_cast<std::int32_t>(clustering_edges.edge_src[static_cast<std::size_t>(e)]);
            clustering_dst[static_cast<std::size_t>(e)] =
                static_cast<std::int32_t>(clustering_edges.edge_dst[static_cast<std::size_t>(e)]);
        }
        write_mrf_graph(dir, chunk_id, n, clustering_edges.normalization_factor,
                        clustering_src, clustering_dst, clustering_edges.edge_dists);
    }

    info.seconds = seconds_since(t0);
    info.jittered_points = jittered_points;
    return info;
}

// ============================================================================
// The noise fit's graph and distance cache (`chunk-<id>.nzg`)
// ============================================================================
//
// The noise EM reads the same distances, core flags, prior floor and
// unfiltered graph on every iteration. Phase 1's `.nbr` holds them next to the
// sections only the MRF fit needs (the store row) and stores every edge twice
// as (src, dst, length), so the fit used to re-read ~69 B/row per iteration.
// This cache holds what the sweep reads once: the distances as a per-chunk
// dictionary of their exact values, the core and prior flags as bitmaps, and
// the unfiltered graph as the compact image (see the encoded adjacency section
// above). It is written once when the noise fit starts (after the isolated
// molecules' exact distances have been patched into the `.nbr`), and the fit
// then reads only this file - or holds it resident, in which case the E-step's
// loop does no I/O at all.
//
// Version 2 held the graph as the compact image and the distances as doubles
// (48.6 B/row on the 25.1 M crop); version 3 stored the encoded half list and
// the distance dictionary (14.8 B/row) but transposed the half list into the
// image on every read (135 ns/row, which cost the streamed noise fit 56 %);
// version 4 stores the image itself (~28 B/row) and reads it in one pass.

constexpr char kNoiseFitCacheMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'N',
                                          'Z', 'G', 'R', 'F', '\0'};
constexpr std::int64_t kNoiseFitCacheHeaderBytes = 320;
/// Version 4 replaced version 3's encoded half list with the compact image it
/// was expanded into on every read; the distance dictionary stays.
constexpr std::int32_t kNoiseFitCacheVersion = 4;
constexpr std::int32_t kNoiseFitCacheHasPrior = 1 << 0;

/// A cache header: a fixed block of fields, written and read field by field in
/// one order (the `.mrfg` header uses the same helper).
class CacheHeaderBytes {
public:
    explicit CacheHeaderBytes(std::int64_t size)
        : bytes_(static_cast<std::size_t>(size), 0) {}
    void magic(const char* magic, std::size_t size) {
        std::memcpy(bytes_.data(), magic, size);
        off_ = size;
    }
    bool has_magic(const char* magic, std::size_t size) const {
        return std::memcmp(bytes_.data(), magic, size) == 0;
    }
    template <class T>
    void put(const T& value) {
        if (off_ + sizeof(T) > bytes_.size())
            throw std::logic_error("chunk fits: a cache header overflows its block");
        std::memcpy(bytes_.data() + off_, &value, sizeof(T));
        off_ += sizeof(T);
    }
    template <class T>
    void get(T* value) {
        if (off_ + sizeof(T) > bytes_.size())
            throw std::runtime_error("chunk fits: a cache header is truncated");
        std::memcpy(value, bytes_.data() + off_, sizeof(T));
        off_ += sizeof(T);
    }
    const char* data() const { return reinterpret_cast<const char*>(bytes_.data()); }
    std::int64_t size() const { return static_cast<std::int64_t>(bytes_.size()); }

private:
    std::vector<std::uint8_t> bytes_;
    std::size_t off_ = 0;
};

struct NoiseFitCacheHeader {
    std::int32_t version = kNoiseFitCacheVersion;
    std::int32_t chunk_id = 0;
    std::int32_t id_bytes = 0;
    std::int32_t flags = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;
    std::int64_t n_unit = 0;
    std::int64_t n_core = 0;
    double min_edge_length = 0.0;
    double prior_floor = 0.0;
    /// The distance dictionary: the distinct values by bit pattern and a
    /// per-row index into them.
    std::int64_t n_distances = 0;
    std::int32_t distance_index_bytes = 2;
    std::int64_t distance_table_offset = 0;
    std::int64_t distance_index_offset = 0;
    std::int64_t prior_offset = 0;
    std::int64_t file_bytes = 0;
    /// The expanded graph image's bytes in memory (the residency budget uses
    /// it; the file's own size is what one streamed read costs).
    std::int64_t image_bytes = 0;
    EncodedGraphHeader graph;
};

void write_noise_fit_cache_header(std::ofstream& out, const NoiseFitCacheHeader& h) {
    CacheHeaderBytes bytes(kNoiseFitCacheHeaderBytes);
    bytes.magic(kNoiseFitCacheMagic, sizeof(kNoiseFitCacheMagic));
    bytes.put(h.version);
    bytes.put(h.chunk_id);
    bytes.put(h.id_bytes);
    bytes.put(h.flags);
    bytes.put(h.n_rows);
    bytes.put(h.n_edges);
    bytes.put(h.n_unit);
    bytes.put(h.n_core);
    bytes.put(h.min_edge_length);
    bytes.put(h.prior_floor);
    bytes.put(h.n_distances);
    bytes.put(h.distance_index_bytes);
    bytes.put(h.distance_table_offset);
    bytes.put(h.distance_index_offset);
    bytes.put(h.prior_offset);
    bytes.put(h.file_bytes);
    bytes.put(h.image_bytes);
    bytes.put(h.graph.weight_index_bytes);
    bytes.put(h.graph.n_rows);
    bytes.put(h.graph.n_edges);
    bytes.put(h.graph.n_weights);
    bytes.put(h.graph.max_degree);
    bytes.put(h.graph.core_offset);
    bytes.put(h.graph.core_bytes);
    bytes.put(h.graph.records_offset);
    bytes.put(h.graph.records_bytes);
    bytes.put(h.graph.words_offset);
    bytes.put(h.graph.words_bytes);
    bytes.put(h.graph.slots_offset);
    bytes.put(h.graph.slots_bytes);
    bytes.put(h.graph.table_offset);
    bytes.put(h.graph.table_bytes);
    bytes.put(h.graph.end_offset);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

/// The bytes a chunk's `.nzg` cache takes in memory when the fit keeps it
/// resident: the distances, the core flags, the prior floor and the graph
/// image.
std::int64_t noise_fit_cache_resident_bytes(const NoiseFitCacheHeader& h, bool has_prior) {
    std::int64_t bytes = h.n_rows * static_cast<std::int64_t>(sizeof(double)) + h.n_rows;
    if (has_prior) bytes += h.n_rows * static_cast<std::int64_t>(sizeof(double));
    return bytes + h.image_bytes;
}

bool read_noise_fit_cache_header(const std::string& path, NoiseFitCacheHeader* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::vector<char> raw(static_cast<std::size_t>(kNoiseFitCacheHeaderBytes));
    in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
    if (!in) return false;
    if (std::memcmp(raw.data(), kNoiseFitCacheMagic, sizeof(kNoiseFitCacheMagic)) != 0)
        return false;
    NoiseFitCacheHeader h;
    std::size_t off = sizeof(kNoiseFitCacheMagic);
    auto get = [&](void* p, std::size_t n) {
        std::memcpy(p, raw.data() + off, n);
        off += n;
    };
    get(&h.version, sizeof(h.version));
    get(&h.chunk_id, sizeof(h.chunk_id));
    get(&h.id_bytes, sizeof(h.id_bytes));
    get(&h.flags, sizeof(h.flags));
    get(&h.n_rows, sizeof(h.n_rows));
    get(&h.n_edges, sizeof(h.n_edges));
    get(&h.n_unit, sizeof(h.n_unit));
    get(&h.n_core, sizeof(h.n_core));
    get(&h.min_edge_length, sizeof(h.min_edge_length));
    get(&h.prior_floor, sizeof(h.prior_floor));
    get(&h.n_distances, sizeof(h.n_distances));
    get(&h.distance_index_bytes, sizeof(h.distance_index_bytes));
    get(&h.distance_table_offset, sizeof(h.distance_table_offset));
    get(&h.distance_index_offset, sizeof(h.distance_index_offset));
    get(&h.prior_offset, sizeof(h.prior_offset));
    get(&h.file_bytes, sizeof(h.file_bytes));
    get(&h.image_bytes, sizeof(h.image_bytes));
    get(&h.graph.weight_index_bytes, sizeof(h.graph.weight_index_bytes));
    get(&h.graph.n_rows, sizeof(h.graph.n_rows));
    get(&h.graph.n_edges, sizeof(h.graph.n_edges));
    get(&h.graph.n_weights, sizeof(h.graph.n_weights));
    get(&h.graph.max_degree, sizeof(h.graph.max_degree));
    get(&h.graph.core_offset, sizeof(h.graph.core_offset));
    get(&h.graph.core_bytes, sizeof(h.graph.core_bytes));
    get(&h.graph.records_offset, sizeof(h.graph.records_offset));
    get(&h.graph.records_bytes, sizeof(h.graph.records_bytes));
    get(&h.graph.words_offset, sizeof(h.graph.words_offset));
    get(&h.graph.words_bytes, sizeof(h.graph.words_bytes));
    get(&h.graph.slots_offset, sizeof(h.graph.slots_offset));
    get(&h.graph.slots_bytes, sizeof(h.graph.slots_bytes));
    get(&h.graph.table_offset, sizeof(h.graph.table_offset));
    get(&h.graph.table_bytes, sizeof(h.graph.table_bytes));
    get(&h.graph.end_offset, sizeof(h.graph.end_offset));
    const bool prior_flag = (h.flags & kNoiseFitCacheHasPrior) != 0;
    if (h.version != kNoiseFitCacheVersion || h.n_rows < 0 || h.n_edges < 0 ||
        h.n_core < 0 || h.n_core > h.n_rows || h.n_distances < 0 ||
        h.distance_index_bytes < 1 || h.distance_index_bytes > 4 ||
        h.graph.weight_index_bytes < 1 || h.graph.weight_index_bytes > 4 ||
        h.id_bytes != 4 ||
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

/// Write `chunk-<id>.nzg` from the chunk's `.nbr` when it is missing or does
/// not match the fit's graph scale. Returns true when it was (re)written.
bool ensure_noise_fit_cache(const std::string& dir, const ChunkPhase1Info& info,
                            double min_edge_length, bool has_prior,
                            double prior_confidence) {
    const std::string path = chunk_noise_cache_path(dir, info.chunk_id);
    NoiseFitCacheHeader old;
    if (read_noise_fit_cache_header(path, &old) && old.chunk_id == info.chunk_id &&
        old.n_rows == info.rows && old.n_edges == info.edges &&
        old.flags == ((has_prior ? kNoiseFitCacheHasPrior : 0)) &&
        same_double(old.min_edge_length, min_edge_length) &&
        same_double(old.prior_floor, prior_confidence * prior_confidence)) {
        return false;
    }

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
    header.id_bytes = 4;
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

    // The graph weights are in this chunk's normalised units, the same
    // conversion the fit applied: the piece's quantile times the ratio. The
    // phase-1 edges are sorted by (src, dst) with src < dst, so the list is
    // the graph builder's input as it is; the loop checks the order and counts
    // the unit weights for the header.
    std::int64_t n_unit = 0;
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
        if (filtered_edge_weight(lengths[static_cast<std::size_t>(e)], min_edge_length) == 1.0)
            ++n_unit;
    }
    header.n_unit = n_unit;

    // The distance dictionary: the distinct values by bit pattern.
    std::vector<std::uint64_t> dist_bits(static_cast<std::size_t>(n_rows));
    for (std::int64_t i = 0; i < n_rows; ++i)
        std::memcpy(&dist_bits[static_cast<std::size_t>(i)], &distances[static_cast<std::size_t>(i)],
                    sizeof(std::uint64_t));
    std::sort(dist_bits.begin(), dist_bits.end());
    dist_bits.erase(std::unique(dist_bits.begin(), dist_bits.end()), dist_bits.end());
    std::vector<double> dist_table(dist_bits.size());
    for (std::size_t i = 0; i < dist_bits.size(); ++i)
        std::memcpy(&dist_table[i], &dist_bits[i], sizeof(double));
    header.n_distances = static_cast<std::int64_t>(dist_bits.size());
    header.distance_index_bytes = dictionary_index_bytes(header.n_distances);
    std::vector<std::uint8_t> dist_indices(
        static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(header.distance_index_bytes));
    for (std::int64_t i = 0; i < n_rows; ++i) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &distances[static_cast<std::size_t>(i)], sizeof(std::uint64_t));
        const std::size_t k = static_cast<std::size_t>(
            std::lower_bound(dist_bits.begin(), dist_bits.end(), bits) - dist_bits.begin());
        std::uint8_t* at = dist_indices.data() + static_cast<std::size_t>(i) *
            static_cast<std::size_t>(header.distance_index_bytes);
        put_le_bytes(at, header.distance_index_bytes, k);
    }

    // The graph: the half list, expanded into the image the file stores.
    auto weight_of = [&lengths, min_edge_length](std::int64_t e) {
        return filtered_edge_weight(lengths[static_cast<std::size_t>(e)], min_edge_length);
    };
    HalfList half = encode_half_list(n_rows, src.data(), dst.data(), weight_of, h.n_edges);
    GraphImageArrays arrays;
    GraphImageBuffers scratch;
    expand_half_list(half, test_weight_index_image(), &arrays, &scratch);
    header.image_bytes = graph_image_bytes(arrays);

    header.distance_table_offset = kNoiseFitCacheHeaderBytes;
    header.distance_index_offset =
        header.distance_table_offset + header.n_distances * static_cast<std::int64_t>(sizeof(double));
    header.prior_offset =
        header.distance_index_offset + n_rows * header.distance_index_bytes;
    const std::int64_t prior_bytes = has_prior ? (n_rows + 7) / 8 : 0;
    header.graph.core_offset = header.prior_offset + prior_bytes;
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + tmp + "'");
    write_noise_fit_cache_header(out, header);
    out.write(reinterpret_cast<const char*>(dist_table.data()),
              static_cast<std::streamsize>(dist_table.size() * sizeof(double)));
    out.write(reinterpret_cast<const char*>(dist_indices.data()),
              static_cast<std::streamsize>(dist_indices.size()));
    if (has_prior) {
        std::vector<std::uint8_t> bitmap(static_cast<std::size_t>(prior_bytes), 0);
        for (std::int64_t i = 0; i < n_rows; ++i) {
            if (prior_mask[static_cast<std::size_t>(i)])
                bitmap[static_cast<std::size_t>(i >> 3)] |= static_cast<std::uint8_t>(1u << (i & 7));
        }
        out.write(reinterpret_cast<const char*>(bitmap.data()),
                  static_cast<std::streamsize>(bitmap.size()));
    }
    EncodedGraphHeader graph_header;
    write_graph_image(out, header.graph.core_offset, core, arrays, half, &graph_header);
    header.graph = graph_header;
    header.file_bytes = graph_header.end_offset;
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + tmp + "'");
    out.seekp(0);
    write_noise_fit_cache_header(out, header);
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + tmp + "'");
    out.close();
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) throw std::runtime_error("chunk fits: cannot rename '" + tmp + "' to '" + path + "'");
    return true;
}

/// One chunk's noise-fit cache in memory (the resident mode: the caller keeps
/// it for the whole fit).
struct NoiseFitCache {
    NoiseFitCacheHeader header;
    NoiseLoadBuffers buffers;
};

/// Read `chunk-<id>.nzg` into reusable buffers: the distances (through their
/// dictionary), the core flags, the prior mask, the confidence floor the prior
/// gives every row, and the graph (the stored compact image). The vectors only
/// grow, so a streamed read of the same chunk neither allocates nor zero-fills
/// them again.
NoiseFitCacheHeader read_noise_fit_cache_into(const std::string& dir, int chunk_id,
                                              std::int64_t n_rows, double min_edge_length,
                                              bool has_prior, double prior_confidence,
                                              NoiseLoadBuffers* out) {
    const std::string path = chunk_noise_cache_path(dir, chunk_id);
    NoiseFitCacheHeader header;
    if (!read_noise_fit_cache_header(path, &header) || header.chunk_id != chunk_id ||
        header.n_rows != n_rows ||
        header.flags != (has_prior ? kNoiseFitCacheHasPrior : 0) ||
        !same_double(header.min_edge_length, min_edge_length) ||
        !same_double(header.prior_floor, prior_confidence * prior_confidence)) {
        throw std::runtime_error("chunk fits: '" + path + "' does not match the noise fit");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
    auto read_section = [&](std::int64_t offset, std::size_t bytes, void* dst) {
        in.clear();
        in.seekg(offset);
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (!in) throw std::runtime_error("chunk fits: truncated noise graph cache '" + path + "'");
    };
    const std::size_t rows = static_cast<std::size_t>(header.n_rows);
    // The distances: the dictionary's table, then the indices through it.
    std::vector<double> distance_table(static_cast<std::size_t>(header.n_distances));
    read_section(header.distance_table_offset, distance_table.size() * sizeof(double),
                 distance_table.data());
    out->distance_indices.resize(rows * static_cast<std::size_t>(header.distance_index_bytes));
    read_section(header.distance_index_offset, out->distance_indices.size(),
                 out->distance_indices.data());
    out->distances.resize(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        const std::uint8_t* at = out->distance_indices.data() +
            i * static_cast<std::size_t>(header.distance_index_bytes);
        const std::uint64_t index = read_le_bytes(at, header.distance_index_bytes);
        if (index >= distance_table.size())
            throw std::runtime_error("chunk fits: '" + path + "' has a bad distance index");
        out->distances[i] = distance_table[static_cast<std::size_t>(index)];
    }
    // The graph: the stored compact image, and the core flags out of its
    // bitmap. The per-row counts are this read's own buffers: they are not
    // held while the sweep runs, so the streamed working set is the image.
    read_graph_image(in, path, header.graph, &out->core, &out->graph);
    if (has_prior) {
        const std::int64_t bytes = (rows + 7) / 8;
        std::vector<std::uint8_t> bitmap(static_cast<std::size_t>(bytes), 0);
        read_section(header.prior_offset, bitmap.size(), bitmap.data());
        out->min_confidence.resize(rows);
        const double floor = header.prior_floor;
        for (std::size_t i = 0; i < rows; ++i) {
            const std::uint8_t bit =
                static_cast<std::uint8_t>((bitmap[i >> 3] >> (i & 7)) & 1u);
            out->min_confidence[i] = bit ? floor : 0.0;
        }
    }
    drop_page_cache(path);
    return header;
}

/// Read `chunk-<id>.nzg` and check it against the fit (the resident mode).
/// The resident copy keeps the distances, the flags, the prior floor and the
/// graph image; the distance dictionary's indices were only the read's way to
/// get there and are released, so they do not sit in memory outside the
/// residency budget.
NoiseFitCache read_noise_fit_cache(const std::string& dir, int chunk_id, std::int64_t n_rows,
                                   double min_edge_length, bool has_prior,
                                   double prior_confidence) {
    NoiseFitCache out;
    out.header = read_noise_fit_cache_into(dir, chunk_id, n_rows, min_edge_length, has_prior,
                                           prior_confidence, &out.buffers);
    std::vector<std::uint8_t>().swap(out.buffers.distance_indices);
    return out;
}

// ============================================================================
// The chunk's noise-fit block: one chunk loaded per E-step
// ============================================================================

template <class IdxT>
class ChunkNoiseBlock : public NoiseFitBlock<IdxT> {
public:
    /// `every_row_core` makes the fit treat the chunk's rows as a run of their
    /// own (the independent mode: the halo rows are the run's molecules).
    /// `resident` keeps the chunk's cache alive across the fit's iterations
    /// (the caller owns it); otherwise load() reads it into the fit's shared
    /// load buffers.
    ChunkNoiseBlock(std::string dir, int chunk_id, std::int64_t n, double min_edge_length,
                    bool has_prior, double prior_confidence, std::string probs_path,
                    bool every_row_core, NoiseFitCache* resident)
        : dir_(std::move(dir)), chunk_id_(chunk_id), n_(n),
          min_edge_length_(min_edge_length), has_prior_(has_prior),
          prior_confidence_(prior_confidence), probs_path_(std::move(probs_path)),
          every_row_core_(every_row_core), resident_(resident) {}

    std::int64_t n_molecules() const override { return n_; }

    void load(NoiseLoadBuffers* buffers) override {
        if (resident_ != nullptr) {
            // The cache is the caller's and stays across the iterations: the
            // graph adopts the image's arrays and release() hands them back, so
            // a resident block neither copies its image nor allocates per
            // iteration (it would otherwise copy ~39 B/row every E-step).
            cache_ = resident_;
            buffers_ = nullptr;
            header_ = cache_->header;
        } else {
            cache_ = nullptr;
            buffers_ = buffers;
            header_ = read_noise_fit_cache_into(dir_, chunk_id_, n_, min_edge_length_,
                                                has_prior_, prior_confidence_, buffers_);
        }
        const NoiseLoadBuffers& source = active();
        if (static_cast<std::int64_t>(source.distances.size()) < n_ ||
            (has_prior_ && static_cast<std::int64_t>(source.min_confidence.size()) < n_)) {
            throw std::runtime_error("chunk fits: the noise graph cache of chunk " +
                                     std::to_string(chunk_id_) + " has the wrong size");
        }
        all_core_ = every_row_core_ || header_.n_core == n_;
        NoiseLoadBuffers& writable = resident_ != nullptr ? cache_->buffers : *buffers_;
        graph_ = writable.has_compact_graph()
            ? MoleculeGraph<IdxT>::deserialize(std::move(writable.graph))
            : MoleculeGraph<IdxT>();
    }

    void release() override {
        if (graph_.is_compact()) {
            if (buffers_ != nullptr) buffers_->graph = graph_.take_image_arrays();
            else if (cache_ != nullptr) cache_->buffers.graph = graph_.take_image_arrays();
        }
        graph_ = MoleculeGraph<IdxT>();
        cache_ = nullptr;
        buffers_ = nullptr;
    }

    std::int64_t load_bytes() const override {
        return (resident_ != nullptr || buffers_ == nullptr) ? 0 : header_.file_bytes;
    }
    bool resident() const override { return resident_ != nullptr; }

    const std::vector<double>& distances() const override { return active().distances; }
    const MoleculeGraph<IdxT>& graph() const override { return graph_; }
    const std::vector<double>* min_confidence() const override {
        return has_prior_ ? &active().min_confidence : nullptr;
    }
    const std::vector<std::uint8_t>* core() const override {
        return all_core_ ? nullptr : &active().core;
    }
    const std::string& probabilities_path() const override { return probs_path_; }
    std::vector<std::string> prefetch_paths() const override {
        if (resident_ != nullptr) return {};
        std::vector<std::string> paths;
        paths.push_back(chunk_noise_cache_path(dir_, chunk_id_));
        if (!probs_path_.empty()) paths.push_back(probs_path_);
        return paths;
    }

private:
    const NoiseLoadBuffers& active() const {
        return buffers_ != nullptr ? *buffers_ : cache_->buffers;
    }

    std::string dir_;
    int chunk_id_ = 0;
    std::int64_t n_ = 0;
    double min_edge_length_ = 0.0;
    bool has_prior_ = false;
    double prior_confidence_ = 0.0;
    std::string probs_path_;
    bool every_row_core_ = false;
    NoiseFitCache* resident_ = nullptr;

    NoiseFitCache* cache_ = nullptr;           // the resident cache, or null
    NoiseLoadBuffers* buffers_ = nullptr;      // the fit's workspace, or null
    NoiseFitCacheHeader header_;              // the cache in use (bytes, n_core)
    bool all_core_ = true;
    MoleculeGraph<IdxT> graph_;
};
// ============================================================================
// The final confidence of a chunk (`chunk-<id>.conf`, store row order)
// ============================================================================

void write_chunk_confidence(const std::string& dir, int chunk_id, const NoiseParams& params,
                            bool has_prior, double prior_confidence) {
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
    const Eigen::MatrixXd probs = noise_posterior(distances, params, floor);
    std::vector<double> confidence(static_cast<std::size_t>(h.n_rows));
    for (std::int64_t i = 0; i < h.n_rows; ++i) {
        const std::int64_t row = store_row[static_cast<std::size_t>(i)];
        if (row < 0 || row >= h.n_rows) {
            throw std::runtime_error("chunk fits: '" + file.path() + "' has a bad store row");
        }
        confidence[static_cast<std::size_t>(row)] = probs(i, 0);
    }
    const std::string path = chunk_confidence_path(dir, chunk_id);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    out.write(reinterpret_cast<const char*>(confidence.data()),
              static_cast<std::streamsize>(sizeof(double) * confidence.size()));
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
}

// ============================================================================
// Piece inputs and helpers
// ============================================================================

struct PieceInputs {
    std::vector<std::string> gene_names;
    std::vector<std::int64_t> gene_counts;
    double scale = -1.0;
    bool has_prior = false;
};

PieceInputs piece_inputs(const ChunkStore& store, int component) {
    PieceInputs inputs;
    for (const auto& c : store.meta().components) {
        if (c.id != component) continue;
        inputs.gene_names = c.gene_names;
        inputs.gene_counts = c.gene_counts;
        inputs.scale = c.scale;
    }
    inputs.has_prior = (store.meta().flags & kChunkHasPrior) != 0;
    if (inputs.gene_names.empty()) {
        throw std::runtime_error("chunk fits: the store has no component " +
                                 std::to_string(component));
    }
    return inputs;
}

std::vector<int> component_chunks(const ChunkStore& store, int component) {
    std::vector<int> ids;
    for (const auto& c : store.meta().chunks) {
        if (c.component == component) ids.push_back(c.id);
    }
    if (ids.empty()) {
        throw std::runtime_error("chunk fits: the store has no chunk of component " +
                                 std::to_string(component));
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

}  // namespace

bool decide_probabilities_in_memory(int mode, std::int64_t bytes, std::int64_t reserve,
                                    std::int64_t memory_limit,
                                    const MemoryBudget* budget_override) {
    if (mode == 1) return true;
    if (mode == 0) return false;
    // A run with --memory-limit goes through the fill rule of chunks.h: its
    // budget fills with the probabilities first and then with whole chunks, so
    // no class is all-or-nothing any more. This rule (all of the class or none,
    // at most a quarter of the limit) is what the fits used before it and is
    // kept as the documented rule of this function and by its tests.
    if (memory_limit > 0) {
        // A per-row intermediate kept resident may not take a big share of the
        // limit: the per-chunk stages and the fit's own working set need the
        // rest. Beyond a quarter of the limit it goes to files (re-read per
        // iteration) even when it would fit.
        return bytes + reserve <= memory_limit && bytes <= memory_limit / 4;
    }
    // Without a limit (an explicit --chunk-size and no --memory-limit) there
    // is nothing to promise; use half of what the machine has. This is the
    // fallback the EM loops use when the plan has no limit.
    const MemoryBudget budget = budget_override ? *budget_override : query_memory_budget();
    if (!budget.known) return bytes + reserve <= (std::int64_t{2} << 30);
    return static_cast<double>(bytes + reserve) <= 0.5 * budget.available_bytes;
}

namespace {

/// The residency of one EM loop across its iterations. With a --memory-limit
/// the fill rule (see chunks.h: budget = limit - 0.5 GiB - W x the largest
/// chunk, probabilities first, then whole chunks) decides from the limit and
/// the model alone. Without one there is no budget to fill, and the historical
/// all-or-nothing fallback decides a class against `reserve` and half of what
/// the machine has available. `probabilities_mode` / `chunks_mode` force a
/// class: 1 memory, 0 files, -1 the decision.
ChunkEmLoopResidency em_residency(const char* loop, std::int64_t memory_limit_bytes,
                                  std::int64_t largest_rows,
                                  const std::vector<std::int64_t>& chunk_probability_bytes,
                                  const std::vector<std::int64_t>& chunk_resident_bytes,
                                  const std::vector<std::int64_t>& chunk_stream_bytes,
                                  int probabilities_mode, int chunks_mode,
                                  std::int64_t reserve_bytes) {
    // The test-only BAYSOR_TEST_EM_RESIDENT switch forces both classes at once
    // (the residency measurements trace the streamed working set with it).
    const int forced = test_em_resident_mode();
    if (forced >= 0) {
        probabilities_mode = forced;
        chunks_mode = forced;
    }
    const ChunkEmStreamModel& stream = chunk_em_stream_model(loop);
    if (memory_limit_bytes > 0) {
        return plan_chunk_em_residency(memory_limit_bytes, stream, largest_rows,
                                       chunk_probability_bytes, chunk_resident_bytes,
                                       chunk_stream_bytes, probabilities_mode, chunks_mode);
    }
    ChunkEmLoopResidency out;
    out.planned = true;
    out.streamed_bytes = static_cast<std::int64_t>(std::llround(
        stream.bytes_per_row * static_cast<double>(std::max<std::int64_t>(0, largest_rows))));
    out.probabilities_resident.assign(chunk_probability_bytes.size(), 0);
    for (std::int64_t bytes : chunk_probability_bytes)
        out.probabilities_bytes += std::max<std::int64_t>(0, bytes);
    out.chunk_resident.assign(chunk_resident_bytes.size(), 0);
    for (std::size_t c = 0; c < chunk_resident_bytes.size(); ++c) {
        out.chunk_bytes += std::max<std::int64_t>(0, chunk_resident_bytes[c]);
        out.chunk_stream_bytes += std::max<std::int64_t>(
            0, c < chunk_stream_bytes.size() ? chunk_stream_bytes[c] : chunk_resident_bytes[c]);
    }
    bool chunks_resident = chunks_mode == 1;
    if (chunks_mode != 0 && chunks_mode != 1) {
        chunks_resident = decide_probabilities_in_memory(
            -1, out.chunk_bytes,
            reserve_bytes + (probabilities_mode == 0 ? 0 : out.probabilities_bytes), 0);
    }
    bool probabilities_resident = probabilities_mode == 1;
    if (probabilities_mode != 0 && probabilities_mode != 1) {
        probabilities_resident = decide_probabilities_in_memory(
            -1, out.probabilities_bytes,
            reserve_bytes + (chunks_resident ? out.chunk_bytes : 0), 0);
    }
    if (probabilities_resident) {
        std::fill(out.probabilities_resident.begin(), out.probabilities_resident.end(), 1);
        out.resident_probability_bytes = out.probabilities_bytes;
        out.resident_probability_chunks = static_cast<int>(chunk_probability_bytes.size());
        out.probabilities_in_memory = true;
    }
    if (chunks_resident) {
        std::fill(out.chunk_resident.begin(), out.chunk_resident.end(), 1);
        out.resident_bytes += out.chunk_bytes;
        out.resident_chunks = static_cast<int>(chunk_resident_bytes.size());
    } else {
        out.streamed_read_bytes += out.chunk_stream_bytes;
    }
    out.resident_bytes += out.resident_probability_bytes;
    out.streamed_read_bytes += out.probabilities_bytes - out.resident_probability_bytes;
    return out;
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
// Version 2 stores both columns in their exact domain encodings instead of the
// raw (int32 gene, double confidence) pair of version 1 (12 B/row):
//
//   header (96 B), the genes (2 B per row while the panel numbers them below
//   65536, else 4 B), the confidence indices (2-4 B per row) and the chunk's
//   confidence table (8 B per distinct confidence).
//
// The confidence takes 42-54 thousand distinct values on a 6.3 M-row chunk of
// the 25.1 M crop (the coordinates are exact float32 values, so every derived
// double takes few values), hence 2-byte indices while a chunk has at most
// 65536 of them. The table is exact: it holds the value's bit pattern, so the
// double the reader rebuilds is bit for bit the one the writer had. That is
// 4.06 B/row instead of 12. A version-1 file fails the version check and is
// rewritten, which is what `--resume` of a store written by an older binary
// does.

constexpr char kMrfInputMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'M', 'R', 'F', '\0', '\0', '\0'};
constexpr std::int64_t kMrfInputHeaderBytes = 96;
constexpr std::int32_t kMrfInputVersion = 2;
/// The largest table index width: a chunk with more than 2^32 distinct
/// confidences is not representable (it cannot have more rows than that).
constexpr std::int32_t kMaxDictionaryIndexBytes = 4;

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

struct MrfInputHeader {
    std::int32_t version = kMrfInputVersion;
    std::int32_t chunk_id = 0;
    std::int32_t gene_bytes = 4;              ///< 2 while the panel fits, else 4
    std::int32_t confidence_index_bytes = 0;  ///< 2, 3 or 4
    std::int64_t n_rows = 0;
    std::int64_t n_confidence = 0;  ///< the distinct confidences in the table
    std::int64_t gene_offset = kMrfInputHeaderBytes;
    std::int64_t confidence_offset = 0;
    std::int64_t confidence_table_offset = 0;
    std::int64_t file_bytes = 0;
};

void write_mrf_input_header(std::ofstream& out, const MrfInputHeader& h) {
    std::array<char, kMrfInputHeaderBytes> bytes{};
    std::memcpy(bytes.data(), kMrfInputMagic, sizeof(kMrfInputMagic));
    std::size_t off = sizeof(kMrfInputMagic);
    auto put = [&](const void* p, std::size_t n) {
        std::memcpy(bytes.data() + off, p, n);
        off += n;
    };
    put(&h.version, sizeof(h.version));
    put(&h.chunk_id, sizeof(h.chunk_id));
    put(&h.gene_bytes, sizeof(h.gene_bytes));
    put(&h.confidence_index_bytes, sizeof(h.confidence_index_bytes));
    put(&h.n_rows, sizeof(h.n_rows));
    put(&h.n_confidence, sizeof(h.n_confidence));
    put(&h.gene_offset, sizeof(h.gene_offset));
    put(&h.confidence_offset, sizeof(h.confidence_offset));
    put(&h.confidence_table_offset, sizeof(h.confidence_table_offset));
    put(&h.file_bytes, sizeof(h.file_bytes));
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

MrfInputHeader read_mrf_input_header(std::ifstream& in, const std::string& path) {
    std::array<char, kMrfInputHeaderBytes> bytes{};
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in || std::memcmp(bytes.data(), kMrfInputMagic, sizeof(kMrfInputMagic)) != 0) {
        throw std::runtime_error("chunk fits: '" + path + "' is not an MRF input file");
    }
    MrfInputHeader h;
    std::size_t off = sizeof(kMrfInputMagic);
    auto get = [&](void* p, std::size_t n) {
        std::memcpy(p, bytes.data() + off, n);
        off += n;
    };
    get(&h.version, sizeof(h.version));
    get(&h.chunk_id, sizeof(h.chunk_id));
    get(&h.gene_bytes, sizeof(h.gene_bytes));
    get(&h.confidence_index_bytes, sizeof(h.confidence_index_bytes));
    get(&h.n_rows, sizeof(h.n_rows));
    get(&h.n_confidence, sizeof(h.n_confidence));
    get(&h.gene_offset, sizeof(h.gene_offset));
    get(&h.confidence_offset, sizeof(h.confidence_offset));
    get(&h.confidence_table_offset, sizeof(h.confidence_table_offset));
    get(&h.file_bytes, sizeof(h.file_bytes));
    const bool gene_width_ok = h.gene_bytes == 2 || h.gene_bytes == 4;
    const bool index_width_ok = h.confidence_index_bytes >= 1 &&
        h.confidence_index_bytes <= kMaxDictionaryIndexBytes;
    if (h.version != kMrfInputVersion || h.n_rows < 0 || h.n_confidence < 0 ||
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
    std::ifstream conf_in(chunk_confidence_path(dir, chunk_id), std::ios::binary);
    if (!conf_in)
        throw std::runtime_error("chunk fits: the confidence of chunk " + std::to_string(chunk_id) +
                                 " is not written yet");
    std::vector<double> confidence(static_cast<std::size_t>(h.n_rows));
    conf_in.read(reinterpret_cast<char*>(confidence.data()),
                 static_cast<std::streamsize>(confidence.size() * sizeof(double)));
    if (!conf_in)
        throw std::runtime_error("chunk fits: truncated confidence of chunk " +
                                 std::to_string(chunk_id));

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
    std::vector<std::uint64_t> bits(rows);
    for (std::size_t i = 0; i < rows; ++i)
        std::memcpy(&bits[i], &ordered[i], sizeof(std::uint64_t));
    std::sort(bits.begin(), bits.end());
    bits.erase(std::unique(bits.begin(), bits.end()), bits.end());
    std::vector<double> table(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i)
        std::memcpy(&table[i], &bits[i], sizeof(std::uint64_t));
    const std::int32_t index_bytes = dictionary_index_bytes(
        static_cast<std::int64_t>(bits.size()));

    std::vector<std::uint8_t> indices(rows * static_cast<std::size_t>(index_bytes));
    for (std::size_t i = 0; i < rows; ++i) {
        std::uint64_t raw = 0;
        std::memcpy(&raw, &ordered[i], sizeof(std::uint64_t));
        const std::size_t k = static_cast<std::size_t>(
            std::lower_bound(bits.begin(), bits.end(), raw) - bits.begin());
        std::uint8_t* out = indices.data() + i * static_cast<std::size_t>(index_bytes);
        for (std::int32_t b = 0; b < index_bytes; ++b)
            out[b] = static_cast<std::uint8_t>(k >> (8 * b));
    }

    MrfInputHeader header;
    header.chunk_id = chunk_id;
    header.gene_bytes = gene_bytes;
    header.confidence_index_bytes = index_bytes;
    header.n_rows = h.n_rows;
    header.n_confidence = static_cast<std::int64_t>(bits.size());
    header.confidence_offset =
        header.gene_offset + h.n_rows * static_cast<std::int64_t>(gene_bytes);
    header.confidence_table_offset =
        header.confidence_offset + h.n_rows * static_cast<std::int64_t>(index_bytes);
    header.file_bytes = mrf_input_file_bytes(h.n_rows, gene_bytes, index_bytes,
                                             header.n_confidence);

    const std::string path = chunk_mrf_input_path(dir, chunk_id);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    write_mrf_input_header(out, header);
    if (gene_bytes == 2) {
        std::vector<std::uint16_t> narrow(rows);
        for (std::size_t i = 0; i < rows; ++i)
            narrow[i] = static_cast<std::uint16_t>(genes[i]);
        out.write(reinterpret_cast<const char*>(narrow.data()),
                  static_cast<std::streamsize>(narrow.size() * sizeof(std::uint16_t)));
    } else {
        out.write(reinterpret_cast<const char*>(genes.data()),
                  static_cast<std::streamsize>(genes.size() * sizeof(std::int32_t)));
    }
    out.write(reinterpret_cast<const char*>(indices.data()),
              static_cast<std::streamsize>(indices.size()));
    out.write(reinterpret_cast<const char*>(table.data()),
              static_cast<std::streamsize>(table.size() * sizeof(double)));
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
}

/// Create the input file when it is missing or belongs to another store state.
void ensure_mrf_input(const std::string& dir, int chunk_id, std::int64_t n_rows) {
    const std::string path = chunk_mrf_input_path(dir, chunk_id);
    std::ifstream in(path, std::ios::binary);
    if (in) {
        try {
            const MrfInputHeader h = read_mrf_input_header(in, path);
            std::error_code ec;
            const auto size = fs::file_size(path, ec);
            if (!ec && h.chunk_id == chunk_id && h.n_rows == n_rows &&
                static_cast<std::int64_t>(size) == h.file_bytes)
                return;
        } catch (const std::runtime_error&) {
            // A stale or foreign file: rewritten below.
        }
    }
    write_mrf_input(dir, chunk_id);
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
    const std::size_t block = std::max<std::size_t>(1, block_bytes / std::max(1, h.gene_bytes));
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
    drop_page_cache(path);
}

MrfInput read_mrf_input(const std::string& dir, int chunk_id, std::int64_t n_rows) {
    MrfInput input;
    read_mrf_input_into(dir, chunk_id, n_rows, &input);
    return input;
}

/// The second unfiltered adjacency of phase 1: today's graph stage rebuilds
/// the graph after the confidence stage's duplicate-point jitter when the
/// input has duplicate coordinates, and that second draw is the graph the
/// clustering actually sees. The file is written only then; without duplicate
/// points the first adjacency is the second one and `.nbr` is used.
struct MrfGraphHeader {
    std::int32_t version = kMrfGraphVersion;
    std::int32_t chunk_id = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;
    double normalization_factor = 1.0;
};

void write_mrf_graph(const std::string& dir, int chunk_id, std::int64_t n_rows,
                     double normalization_factor, const std::vector<std::int32_t>& src,
                     const std::vector<std::int32_t>& dst, const std::vector<double>& lengths) {
    if (src.size() != dst.size() || src.size() != lengths.size())
        throw std::runtime_error("chunk fits: the MRF graph edge arrays differ in size");
    std::array<char, kMrfGraphHeaderBytes> bytes{};
    std::memcpy(bytes.data(), kMrfGraphMagic, sizeof(kMrfGraphMagic));
    MrfGraphHeader header;
    header.chunk_id = chunk_id;
    header.n_rows = n_rows;
    header.n_edges = static_cast<std::int64_t>(src.size());
    header.normalization_factor = normalization_factor;
    std::size_t off = sizeof(kMrfGraphMagic);
    auto put = [&](const void* p, std::size_t n) {
        std::memcpy(bytes.data() + off, p, n);
        off += n;
    };
    put(&header.version, sizeof(header.version));
    put(&header.chunk_id, sizeof(header.chunk_id));
    put(&header.n_rows, sizeof(header.n_rows));
    put(&header.n_edges, sizeof(header.n_edges));
    put(&header.normalization_factor, sizeof(header.normalization_factor));

    const std::string path = chunk_mrf_graph_path(dir, chunk_id);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!src.empty()) {
        out.write(reinterpret_cast<const char*>(src.data()),
                  static_cast<std::streamsize>(src.size() * sizeof(std::int32_t)));
        out.write(reinterpret_cast<const char*>(dst.data()),
                  static_cast<std::streamsize>(dst.size() * sizeof(std::int32_t)));
        out.write(reinterpret_cast<const char*>(lengths.data()),
                  static_cast<std::streamsize>(lengths.size() * sizeof(double)));
    }
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
}

/// True when the phase-1 second graph is present.
bool has_mrf_graph(const std::string& dir, int chunk_id) {
    std::error_code ec;
    return fs::is_regular_file(chunk_mrf_graph_path(dir, chunk_id), ec);
}

/// The filtered MRF graph of one chunk and its core flags.
template <class IdxT>
struct MrfChunkGraph {
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;
    std::vector<std::uint8_t> core;
    MoleculeGraph<IdxT> graph;
    /// The image's arrays, which the graph adopts and the next read of a
    /// streamed chunk takes back (the per-row counts are the read's own
    /// buffers: they are not held while the E-step runs).
    GraphImageArrays image;
};

/// The unfiltered phase-1 graph of one chunk: the second (clustering)
/// adjacency when phase 1 wrote one, the confidence adjacency otherwise. The
/// endpoints are processing-order row indices and the lengths are in the
/// chunk's normalised units.
struct UnfilteredEdges {
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;
    double normalization_factor = 1.0;
    bool second_graph = false;
    std::vector<std::int32_t> src;
    std::vector<std::int32_t> dst;
    std::vector<double> lengths;
};

UnfilteredEdges read_unfiltered_edges(const std::string& dir, int chunk_id,
                                      bool prefer_second_graph = true) {
    NbrFile file(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = file.header();
    UnfilteredEdges out;
    out.n_rows = h.n_rows;
    out.n_edges = h.n_edges;
    out.normalization_factor = h.normalization_factor;
    if (prefer_second_graph && has_mrf_graph(dir, chunk_id)) {
        const std::string path = chunk_mrf_graph_path(dir, chunk_id);
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
        std::array<char, kMrfGraphHeaderBytes> bytes{};
        in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!in || std::memcmp(bytes.data(), kMrfGraphMagic, sizeof(kMrfGraphMagic)) != 0)
            throw std::runtime_error("chunk fits: '" + path + "' is not an MRF graph file");
        MrfGraphHeader gh;
        std::size_t off = sizeof(kMrfGraphMagic);
        auto get = [&](void* p, std::size_t n) {
            std::memcpy(p, bytes.data() + off, n);
            off += n;
        };
        get(&gh.version, sizeof(gh.version));
        get(&gh.chunk_id, sizeof(gh.chunk_id));
        get(&gh.n_rows, sizeof(gh.n_rows));
        get(&gh.n_edges, sizeof(gh.n_edges));
        get(&gh.normalization_factor, sizeof(gh.normalization_factor));
        if (gh.version != kMrfGraphVersion || gh.chunk_id != chunk_id ||
            gh.n_rows != h.n_rows || gh.n_edges < 0)
            throw std::runtime_error("chunk fits: '" + path + "' does not match the chunk");
        out.n_edges = gh.n_edges;
        out.normalization_factor = gh.normalization_factor;
        out.second_graph = true;
        out.src.resize(static_cast<std::size_t>(out.n_edges));
        out.dst.resize(static_cast<std::size_t>(out.n_edges));
        out.lengths.resize(static_cast<std::size_t>(out.n_edges));
        in.read(reinterpret_cast<char*>(out.src.data()),
                static_cast<std::streamsize>(out.src.size() * sizeof(std::int32_t)));
        in.read(reinterpret_cast<char*>(out.dst.data()),
                static_cast<std::streamsize>(out.dst.size() * sizeof(std::int32_t)));
        in.read(reinterpret_cast<char*>(out.lengths.data()),
                static_cast<std::streamsize>(out.lengths.size() * sizeof(double)));
        if (!in) throw std::runtime_error("chunk fits: truncated MRF graph '" + path + "'");
    } else {
        // The confidence adjacency, read exactly once. A multi-chunk piece
        // must not read the unfiltered second graph first and throw it away.
        file.read(h.src_offset, 0, h.n_edges, &out.src);
        file.read(h.dst_offset, 0, h.n_edges, &out.dst);
        file.read(h.length_offset, 0, h.n_edges, &out.lengths);
    }
    return out;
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
// (src < dst, sorted by (src, dst)) with the same `filtered_edge_weight()`, so
// every E-step sum keeps its bits.
//
// Version 5 replaced version 4's encoded half list (11 B/row, transposed into
// the image on every read at 135 ns/row) with the image itself (~25 B/row,
// read and rebuilt at a few ns/row). A v4 cache fails the version check and is
// rebuilt, which is what `--resume` of a store written by an older binary does.

constexpr char kMrfFitGraphMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R',
                                        'M', 'R', 'F', 'G', 'R', 'F'};
constexpr std::int64_t kMrfFitGraphHeaderBytes = 256;
constexpr std::int32_t kMrfFitGraphVersion = 5;
constexpr std::int32_t kMrfFitGraphSecondGraph = 1 << 0;

/// The header of a `.mrfg` cache: the thresholds and counts that identify the
/// graph, and the stored image's layout.
struct MrfFitGraphHeader {
    std::int32_t version = kMrfFitGraphVersion;
    std::int32_t chunk_id = 0;
    std::int32_t index_bytes = 0;  ///< sizeof(IdxT) of the fit (in memory)
    std::int32_t flags = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;           ///< kept undirected edges
    std::int64_t unfiltered_edges = 0;  ///< phase-1 edges before the filter
    double long_edge_threshold_log = 0.0;
    double min_edge_length = 0.0;
    double normalization_factor = 1.0;
    std::int64_t file_bytes = 0;
    /// The expanded graph image's bytes in memory (the residency budget uses
    /// it; the file's own size is what one streamed read costs).
    std::int64_t image_bytes = 0;
    EncodedGraphHeader graph;
};

void write_mrf_fit_graph_header(std::ofstream& out, const MrfFitGraphHeader& h) {
    CacheHeaderBytes bytes(kMrfFitGraphHeaderBytes);
    bytes.magic(kMrfFitGraphMagic, sizeof(kMrfFitGraphMagic));
    bytes.put(h.version);
    bytes.put(h.chunk_id);
    bytes.put(h.index_bytes);
    bytes.put(h.flags);
    bytes.put(h.n_rows);
    bytes.put(h.n_edges);
    bytes.put(h.unfiltered_edges);
    bytes.put(h.long_edge_threshold_log);
    bytes.put(h.min_edge_length);
    bytes.put(h.normalization_factor);
    bytes.put(h.file_bytes);
    bytes.put(h.image_bytes);
    bytes.put(h.graph.weight_index_bytes);
    bytes.put(h.graph.n_rows);
    bytes.put(h.graph.n_edges);
    bytes.put(h.graph.n_weights);
    bytes.put(h.graph.max_degree);
    bytes.put(h.graph.core_offset);
    bytes.put(h.graph.core_bytes);
    bytes.put(h.graph.records_offset);
    bytes.put(h.graph.records_bytes);
    bytes.put(h.graph.words_offset);
    bytes.put(h.graph.words_bytes);
    bytes.put(h.graph.slots_offset);
    bytes.put(h.graph.slots_bytes);
    bytes.put(h.graph.table_offset);
    bytes.put(h.graph.table_bytes);
    bytes.put(h.graph.end_offset);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

/// Read a header, or return false when the file is absent or not ours. A
/// header that does not match the current thresholds or version is a stale
/// cache and is rebuilt by ensure_mrf_fit_graph().
bool read_mrf_fit_graph_header(const std::string& path, MrfFitGraphHeader* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::vector<char> raw(static_cast<std::size_t>(kMrfFitGraphHeaderBytes));
    in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
    if (!in) return false;
    if (std::memcmp(raw.data(), kMrfFitGraphMagic, sizeof(kMrfFitGraphMagic)) != 0)
        return false;
    MrfFitGraphHeader h;
    std::size_t off = sizeof(kMrfFitGraphMagic);
    auto get = [&](void* p, std::size_t n) {
        std::memcpy(p, raw.data() + off, n);
        off += n;
    };
    get(&h.version, sizeof(h.version));
    get(&h.chunk_id, sizeof(h.chunk_id));
    get(&h.index_bytes, sizeof(h.index_bytes));
    get(&h.flags, sizeof(h.flags));
    get(&h.n_rows, sizeof(h.n_rows));
    get(&h.n_edges, sizeof(h.n_edges));
    get(&h.unfiltered_edges, sizeof(h.unfiltered_edges));
    get(&h.long_edge_threshold_log, sizeof(h.long_edge_threshold_log));
    get(&h.min_edge_length, sizeof(h.min_edge_length));
    get(&h.normalization_factor, sizeof(h.normalization_factor));
    get(&h.file_bytes, sizeof(h.file_bytes));
    get(&h.image_bytes, sizeof(h.image_bytes));
    get(&h.graph.weight_index_bytes, sizeof(h.graph.weight_index_bytes));
    get(&h.graph.n_rows, sizeof(h.graph.n_rows));
    get(&h.graph.n_edges, sizeof(h.graph.n_edges));
    get(&h.graph.n_weights, sizeof(h.graph.n_weights));
    get(&h.graph.max_degree, sizeof(h.graph.max_degree));
    get(&h.graph.core_offset, sizeof(h.graph.core_offset));
    get(&h.graph.core_bytes, sizeof(h.graph.core_bytes));
    get(&h.graph.records_offset, sizeof(h.graph.records_offset));
    get(&h.graph.records_bytes, sizeof(h.graph.records_bytes));
    get(&h.graph.words_offset, sizeof(h.graph.words_offset));
    get(&h.graph.words_bytes, sizeof(h.graph.words_bytes));
    get(&h.graph.slots_offset, sizeof(h.graph.slots_offset));
    get(&h.graph.slots_bytes, sizeof(h.graph.slots_bytes));
    get(&h.graph.table_offset, sizeof(h.graph.table_offset));
    get(&h.graph.table_bytes, sizeof(h.graph.table_bytes));
    get(&h.graph.end_offset, sizeof(h.graph.end_offset));
    if (h.version != kMrfFitGraphVersion || h.n_rows < 0 || h.n_edges < 0 ||
        h.unfiltered_edges < 0 || h.index_bytes <= 0 ||
        h.graph.n_rows != h.n_rows || h.graph.n_edges != h.n_edges ||
        h.graph.core_offset != kMrfFitGraphHeaderBytes ||
        !graph_sections_are_consistent(h.graph) ||
        h.graph.end_offset != h.file_bytes || h.image_bytes <= 0)
        return false;
    *out = h;
    return true;
}

/// The bytes the fit holds for a chunk's graph when it keeps it resident: the
/// core flags and the image. The streamed mode holds the same arrays; the
/// per-row counts the reader rebuilds the records from are its own buffers and
/// are dropped before the E-step runs.
std::int64_t mrf_fit_graph_image_bytes(const MrfFitGraphHeader& h) {
    return h.n_rows + h.image_bytes;
}

/// The thresholds of a fit graph in the chunk's units: those of the second
/// adjacency when the fit reads `.mgraph`, of `.nbr` otherwise.
void fit_graph_thresholds(const ChunkQuantiles& quantiles, bool second_graph, double ratio,
                          double* threshold, double* min_edge_length) {
    *threshold = (second_graph ? quantiles.clustering_long_edge_threshold_log
                               : quantiles.long_edge_threshold_log) + std::log10(ratio);
    *min_edge_length = (second_graph ? quantiles.clustering_min_edge_length
                                     : quantiles.min_edge_length) * ratio;
}

/// The filtered graph cache of one chunk, written once after the quantiles fix
/// the thresholds. Returns true when the file was (re)written.
template <class IdxT>
bool ensure_mrf_fit_graph(const std::string& dir, const ChunkPhase1Info& info,
                          const ChunkQuantiles& quantiles, bool second_graph) {
    const double ratio = quantiles.normalization_factor / info.normalization_factor;
    double threshold = 0.0, min_edge_length = 0.0;
    fit_graph_thresholds(quantiles, second_graph, ratio, &threshold, &min_edge_length);
    const std::string path = chunk_mrf_fit_graph_path(dir, info.chunk_id);

    MrfFitGraphHeader old;
    if (read_mrf_fit_graph_header(path, &old) &&
        old.chunk_id == info.chunk_id &&
        old.index_bytes == static_cast<std::int32_t>(sizeof(IdxT)) &&
        old.flags == (second_graph ? kMrfFitGraphSecondGraph : 0) &&
        old.n_rows == info.rows &&
        same_double(old.long_edge_threshold_log, threshold) &&
        same_double(old.min_edge_length, min_edge_length) &&
        same_double(old.normalization_factor, info.normalization_factor)) {
        return false;
    }

    const std::int64_t n_rows = info.rows;
    if (n_rows > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error("chunk fits: a chunk of " + std::to_string(n_rows) +
                                 " rows does not fit the 32-bit fit graph");
    UnfilteredEdges edges = read_unfiltered_edges(dir, info.chunk_id, second_graph);
    const std::int64_t unfiltered = edges.n_edges;

    // The filtered list keeps the phase-1 order, which is sorted by (src, dst)
    // with src < dst: the graph builder's input as it is.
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
        edges.lengths[static_cast<std::size_t>(kept)] = length;
        ++kept;
    }
    edges.src.resize(static_cast<std::size_t>(kept));
    edges.dst.resize(static_cast<std::size_t>(kept));
    edges.lengths.resize(static_cast<std::size_t>(kept));
    auto weight_of = [&edges, min_edge_length](std::int64_t e) {
        return filtered_edge_weight(edges.lengths[static_cast<std::size_t>(e)],
                                    min_edge_length);
    };
    std::vector<std::uint8_t> core;
    {
        NbrFile file(chunk_nbr_path(dir, info.chunk_id));
        file.read(file.header().core_offset, 0, n_rows, &core);
    }
    HalfList half = encode_half_list(n_rows, edges.src.data(), edges.dst.data(), weight_of, kept);
    GraphImageArrays arrays;
    GraphImageBuffers scratch;
    expand_half_list(half, test_weight_index_image(), &arrays, &scratch);

    MrfFitGraphHeader header;
    header.chunk_id = info.chunk_id;
    header.index_bytes = static_cast<std::int32_t>(sizeof(IdxT));
    header.flags = second_graph ? kMrfFitGraphSecondGraph : 0;
    header.n_rows = n_rows;
    header.n_edges = kept;
    header.unfiltered_edges = unfiltered;
    header.long_edge_threshold_log = threshold;
    header.min_edge_length = min_edge_length;
    header.normalization_factor = info.normalization_factor;
    header.image_bytes = graph_image_bytes(arrays);
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + tmp + "'");
    write_mrf_fit_graph_header(out, header);
    EncodedGraphHeader graph_header;
    write_graph_image(out, kMrfFitGraphHeaderBytes, core, arrays, half, &graph_header);
    header.graph = graph_header;
    header.file_bytes = graph_header.end_offset;
    out.seekp(0);
    write_mrf_fit_graph_header(out, header);
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + tmp + "'");
    out.close();
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) throw std::runtime_error("chunk fits: cannot rename '" + tmp + "' to '" + path + "'");
    return true;
}

/// Read a `.mrfg` cache, checking it against the chunk and the quantiles.
MrfFitGraphHeader open_mrf_fit_graph(const std::string& dir, const ChunkPhase1Info& info,
                                    const ChunkQuantiles& quantiles, bool second_graph,
                                    std::int32_t index_bytes) {
    const double ratio = quantiles.normalization_factor / info.normalization_factor;
    double threshold = 0.0, min_edge_length = 0.0;
    fit_graph_thresholds(quantiles, second_graph, ratio, &threshold, &min_edge_length);
    const std::string path = chunk_mrf_fit_graph_path(dir, info.chunk_id);
    MrfFitGraphHeader header;
    if (!read_mrf_fit_graph_header(path, &header) ||
        header.chunk_id != info.chunk_id || header.index_bytes != index_bytes ||
        header.flags != (second_graph ? kMrfFitGraphSecondGraph : 0) ||
        header.n_rows != info.rows ||
        !same_double(header.long_edge_threshold_log, threshold) ||
        !same_double(header.min_edge_length, min_edge_length) ||
        !same_double(header.normalization_factor, info.normalization_factor)) {
        throw std::runtime_error("chunk fits: '" + path + "' does not match the fit graph");
    }
    return header;
}

/// Read the fit graph of one chunk into `out`: the stored image is rebuilt into
/// the graph's own arrays (`out->graph` is replaced, not copied into) and the
/// chunk's buffers are reused.
template <class IdxT>
void read_mrf_fit_graph_into(const std::string& dir, const ChunkPhase1Info& info,
                             const ChunkQuantiles& quantiles, bool second_graph,
                             MrfChunkGraph<IdxT>* out) {
    const MrfFitGraphHeader header = open_mrf_fit_graph(
        dir, info, quantiles, second_graph, static_cast<std::int32_t>(sizeof(IdxT)));
    const std::string path = chunk_mrf_fit_graph_path(dir, info.chunk_id);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
    out->n_rows = header.n_rows;
    out->n_edges = header.n_edges;
    out->image = out->graph.take_image_arrays();
    read_graph_image(in, path, header.graph, &out->core, &out->image);
    if (out->image.n > 0) out->graph = MoleculeGraph<IdxT>::deserialize(std::move(out->image));
    drop_page_cache(path);
}

/// The fit graph of one chunk (a convenience for the single-chunk callers).
template <class IdxT>
MrfChunkGraph<IdxT> read_mrf_fit_graph(const std::string& dir, const ChunkPhase1Info& info,
                                       const ChunkQuantiles& quantiles,
                                       bool second_graph) {
    MrfChunkGraph<IdxT> out;
    read_mrf_fit_graph_into(dir, info, quantiles, second_graph, &out);
    return out;
}

/// Load the filtered clustering graph, writing its cache when the thresholds
/// or the cache version changed.
template <class IdxT>
MrfChunkGraph<IdxT> load_mrf_graph(const std::string& dir, const ChunkPhase1Info& info,
                                   const ChunkQuantiles& quantiles,
                                   bool prefer_second_graph = true) {
    ensure_mrf_fit_graph<IdxT>(dir, info, quantiles, prefer_second_graph);
    return read_mrf_fit_graph<IdxT>(dir, info, quantiles, prefer_second_graph);
}

/// Test-only: the graph from the `.mrfg` cache against the CSR the standard
/// builder makes from the same filtered edge list. Both the offsets, the
/// neighbour ids and the weights must be bitwise equal.
template <class IdxT>
bool mrf_fit_graph_matches_reference_impl(const std::string& dir, const ChunkPhase1Info& info,
                                         const ChunkQuantiles& quantiles, bool second_graph,
                                         std::string* detail) {
    const MrfChunkGraph<IdxT> loaded =
        read_mrf_fit_graph<IdxT>(dir, info, quantiles, second_graph);
    const AdjList<IdxT> rebuilt = loaded.graph.to_adj_list();

    const double ratio = quantiles.normalization_factor / info.normalization_factor;
    double threshold = 0.0, min_edge_length = 0.0;
    fit_graph_thresholds(quantiles, second_graph, ratio, &threshold, &min_edge_length);
    UnfilteredEdges edges = read_unfiltered_edges(dir, info.chunk_id, second_graph);
    std::int64_t kept = 0;
    auto log_dist = [](double d) { return std::log10(std::max(d, 1e-30)); };
    for (std::int64_t e = 0; e < edges.n_edges; ++e) {
        if (log_dist(edges.lengths[static_cast<std::size_t>(e)]) < threshold) {
            edges.src[static_cast<std::size_t>(kept)] = edges.src[static_cast<std::size_t>(e)];
            edges.dst[static_cast<std::size_t>(kept)] = edges.dst[static_cast<std::size_t>(e)];
            edges.lengths[static_cast<std::size_t>(kept)] =
                edges.lengths[static_cast<std::size_t>(e)];
            ++kept;
        }
    }
    edges.src.resize(static_cast<std::size_t>(kept));
    edges.dst.resize(static_cast<std::size_t>(kept));
    edges.lengths.resize(static_cast<std::size_t>(kept));
    AdjList<IdxT> reference;
    if (kept > 0) {
        if constexpr (std::is_same<IdxT, std::int32_t>::value) {
            reference = AdjList<IdxT>::from_edge_list_with_distances(
                edges.src.data(), edges.dst.data(), edges.lengths.data(), min_edge_length,
                kept, info.rows);
        } else {
            const std::vector<IdxT> wide_src(edges.src.begin(), edges.src.end());
            const std::vector<IdxT> wide_dst(edges.dst.begin(), edges.dst.end());
            reference = AdjList<IdxT>::from_edge_list_with_distances(
                wide_src.data(), wide_dst.data(), edges.lengths.data(), min_edge_length,
                kept, info.rows);
        }
    } else {
        reference.indptr.assign(static_cast<std::size_t>(info.rows) + 1, 0);
    }

    if (rebuilt.indptr != reference.indptr) {
        if (detail) *detail = "CSR offsets differ";
        return false;
    }
    if (rebuilt.indices != reference.indices) {
        if (detail) *detail = "neighbour ids differ";
        return false;
    }
    if (rebuilt.weights.size() != reference.weights.size()) {
        if (detail) *detail = "weight counts differ";
        return false;
    }
    for (std::size_t i = 0; i < rebuilt.weights.size(); ++i) {
        if (std::memcmp(&rebuilt.weights[i], &reference.weights[i], sizeof(double)) != 0) {
            if (detail)
                *detail = "weight " + std::to_string(i) + " differs: " +
                          std::to_string(rebuilt.weights[i]) + " vs " +
                          std::to_string(reference.weights[i]);
            return false;
        }
    }
    return loaded.core.size() == static_cast<std::size_t>(info.rows);
}

/// The new probabilities from the current profiles exactly as
/// cluster_molecules_on_mrf() computes them (same order, same 16-bit neighbour
/// copy), for one chunk's rows. `probs` is n_clusters x n_rows, cluster fastest.
template <class IdxT>
struct MrfEpochStats {
    double max_diff = 0.0;
    /// Molecules whose confidence-weighted probability change exceeded the
    /// 1e-7 report threshold, over core rows only: the same rows as the
    /// `n_core` denominator of `change_frac` (the halo rows repeat a core
    /// molecule's update and are not counted twice).
    std::int64_t changed = 0;
    std::int64_t above_tol = 0;
    /// The stop statistic's count over core rows only (the monolith's share).
    std::int64_t above_tol_core = 0;
};

template <class IdxT>
MrfEpochStats<IdxT> mrf_e_step(const MrfInput& input, const MrfChunkGraph<IdxT>& chunk,
                               const Eigen::MatrixXd& exprs, int n_clusters,
                               double mrf_weight, double tolerance,
                               bool all_rows_core, float* probs,
                               std::vector<std::uint16_t>* nbr_recs_buffer) {
    const std::int64_t n_mols = input.n_rows;
    MrfEpochStats<IdxT> stats;
    if (n_mols == 0) return stats;

    constexpr double copy_levels = std::numeric_limits<std::uint16_t>::max();
    constexpr size_t conf_slots = sizeof(double) / sizeof(std::uint16_t);
    const size_t rec_len = conf_slots +
        (static_cast<size_t>(n_clusters) + conf_slots - 1) / conf_slots * conf_slots;
    // The 16-bit neighbour copy (confidence + the current probabilities, 16 B
    // per row): the fit keeps it across the chunks and iterations, so the
    // E-step neither allocates nor faults a fresh zeroed buffer per chunk.
    std::vector<std::uint16_t>& nbr_recs = *nbr_recs_buffer;
    const std::size_t rec_bytes = rec_len * static_cast<std::size_t>(n_mols);
    if (nbr_recs.size() < rec_bytes) nbr_recs.resize(rec_bytes);
    parallel_for_static(0, n_mols, [&](std::int64_t i) {
        std::memcpy(nbr_recs.data() + static_cast<size_t>(i) * rec_len,
                    &input.confidence[static_cast<std::size_t>(i)], sizeof(double));
        std::uint16_t* out = nbr_recs.data() + static_cast<size_t>(i) * rec_len + conf_slots;
        for (int k = 0; k < n_clusters; ++k)
            out[k] = detail::mrf_quantise(probs[static_cast<std::size_t>(i) * n_clusters + k]);
    });

    constexpr std::int64_t mol_chunk = 512;
    const std::int64_t n_chunks = (n_mols + mol_chunk - 1) / mol_chunk;
    std::vector<double> chunk_max_diff(static_cast<size_t>(n_chunks), 0.0);
    std::vector<std::int64_t> chunk_changed_core(static_cast<size_t>(n_chunks), 0);
    std::vector<std::int64_t> chunk_above_tol(static_cast<size_t>(n_chunks), 0);
    std::vector<std::int64_t> chunk_above_tol_core(static_cast<size_t>(n_chunks), 0);
    std::vector<std::vector<double>> new_probs(
        static_cast<size_t>(thread_pool_size()), std::vector<double>(static_cast<size_t>(n_clusters)));
    std::vector<std::vector<double>> nb_weights(static_cast<size_t>(thread_pool_size()));
    std::vector<std::vector<IdxT>> nb_ids_scratch(static_cast<size_t>(thread_pool_size()));
    const bool compact_graph = chunk.graph.is_compact();

    run_parallel_chunks(0, n_mols, mol_chunk, Scheduling::Dynamic,
                        [&](std::int64_t begin, std::int64_t end, int worker) {
        double chunk_max = 0.0;
        std::int64_t chunk_n_changed_core = 0;
        std::int64_t chunk_n_above = 0;
        std::int64_t chunk_n_above_core = 0;
        std::vector<double>& p_new = new_probs[static_cast<size_t>(worker)];
        std::vector<double>& nb_wt_buf = nb_weights[static_cast<size_t>(worker)];
        std::vector<IdxT>& nb_id_buf = nb_ids_scratch[static_cast<size_t>(worker)];
        typename MoleculeGraph<IdxT>::Cursor graph_cursor;
        if (compact_graph) {
            graph_cursor = chunk.graph.cursor(begin);
            const auto need = static_cast<std::size_t>(chunk.graph.max_degree());
            if (nb_wt_buf.size() < need) nb_wt_buf.resize(need);
            if (nb_id_buf.size() < need) nb_id_buf.resize(need);
        }
        for (std::int64_t i = begin; i < end; ++i) {
            const int g0 = input.genes[static_cast<std::size_t>(i)] - 1;
            const IdxT* nb_ids = nullptr;
            double* nb_wt = nullptr;
            std::int64_t n_nb = 0;
            if (compact_graph) {
                nb_wt = nb_wt_buf.data();
                IdxT* ids = nb_id_buf.data();
                chunk.graph.for_each_neighbor(i, graph_cursor, [&](IdxT nb, double w) {
                    double nb_conf;
                    std::memcpy(&nb_conf, nbr_recs.data() + static_cast<size_t>(nb) * rec_len,
                                sizeof(double));
                    ids[n_nb] = nb;
                    nb_wt[n_nb] = w * nb_conf;
                    ++n_nb;
                });
                chunk.graph.advance(graph_cursor, i);
                nb_ids = ids;
            } else {
                const AdjList<IdxT>& plain = chunk.graph.plain_list();
                const std::int64_t start = plain.indptr[i];
                const std::int64_t finish = plain.indptr[i + 1];
                nb_ids = plain.indices.data() + start;
                const double* wt = plain.weights.data() + start;
                n_nb = finish - start;
                if (nb_wt_buf.size() < static_cast<std::size_t>(n_nb))
                    nb_wt_buf.resize(static_cast<std::size_t>(n_nb));
                nb_wt = nb_wt_buf.data();
                for (std::int64_t j = 0; j < n_nb; ++j) {
                    double nb_conf;
                    std::memcpy(&nb_conf,
                                nbr_recs.data() + static_cast<size_t>(nb_ids[j]) * rec_len,
                                sizeof(double));
                    nb_wt[j] = wt[j] * nb_conf;
                }
            }

            double col_sum = 0.0;
            for (int k = 0; k < n_clusters; ++k) {
                double c_d = 0.0;
                for (std::int64_t j = 0; j < n_nb; ++j) {
                    const std::uint16_t level = nbr_recs[
                        static_cast<size_t>(nb_ids[j]) * rec_len + conf_slots +
                        static_cast<size_t>(k)];
                    c_d += nb_wt[j] * level;
                }
                const double mrf_prior = std::exp(mrf_weight * (c_d / copy_levels));
                const double expr_ll = (g0 >= 0) ? exprs(k, g0) : 1.0;
                p_new[static_cast<size_t>(k)] = expr_ll * mrf_prior;
                col_sum += p_new[static_cast<size_t>(k)];
            }
            if (col_sum > 1e-100) {
                for (int k = 0; k < n_clusters; ++k)
                    p_new[static_cast<size_t>(k)] /= col_sum;
            } else {
                for (int k = 0; k < n_clusters; ++k)
                    p_new[static_cast<size_t>(k)] = 1.0 / n_clusters;
            }

            const double conf = input.confidence[static_cast<std::size_t>(i)];
            double mol_max = 0.0;
            for (int k = 0; k < n_clusters; ++k) {
                const double new_p = p_new[static_cast<size_t>(k)];
                const double old_p = probs[static_cast<std::size_t>(i) * n_clusters + k];
                const double d = std::abs(new_p - old_p) * conf;
                if (d > mol_max) mol_max = d;
                probs[static_cast<std::size_t>(i) * n_clusters + k] = static_cast<float>(new_p);
            }
            if (mol_max > chunk_max) chunk_max = mol_max;
            if (mol_max > 1e-7 && (all_rows_core || chunk.core[static_cast<std::size_t>(i)]))
                ++chunk_n_changed_core;
            if (mol_max >= tolerance) {
                ++chunk_n_above;
                if (all_rows_core || chunk.core[static_cast<std::size_t>(i)])
                    ++chunk_n_above_core;
            }
        }
        const size_t chunk = static_cast<size_t>(begin / mol_chunk);
        chunk_max_diff[chunk] = chunk_max;
        chunk_changed_core[chunk] = chunk_n_changed_core;
        chunk_above_tol[chunk] = chunk_n_above;
        chunk_above_tol_core[chunk] = chunk_n_above_core;
    });

    for (std::int64_t c = 0; c < n_chunks; ++c) {
        stats.max_diff = std::max(stats.max_diff, chunk_max_diff[static_cast<size_t>(c)]);
        stats.changed += chunk_changed_core[static_cast<size_t>(c)];
        stats.above_tol += chunk_above_tol[static_cast<size_t>(c)];
        stats.above_tol_core += chunk_above_tol_core[static_cast<size_t>(c)];
    }
    return stats;
}

/// Initialize n_clusters x n_rows probabilities from the profiles, exactly like
/// cluster_molecules_on_mrf()'s init_assignment_probs_inner.
void initialize_mrf_probs(const MrfInput& input, const Eigen::MatrixXd& exprs,
                          int n_clusters, float* probs) {
    for (std::int64_t i = 0; i < input.n_rows; ++i) {
        const int g0 = input.genes[static_cast<std::size_t>(i)] - 1;
        double col_sum = 0.0;
        for (int k = 0; k < n_clusters; ++k) {
            const double p = (g0 >= 0) ? exprs(k, g0) : (1.0 / n_clusters);
            probs[static_cast<std::size_t>(i) * n_clusters + k] = static_cast<float>(p);
            col_sum += p;
        }
        if (col_sum > 1e-100)
            for (int k = 0; k < n_clusters; ++k)
                probs[static_cast<std::size_t>(i) * n_clusters + k] /= col_sum;
        else
            for (int k = 0; k < n_clusters; ++k)
                probs[static_cast<std::size_t>(i) * n_clusters + k] = 1.0 / n_clusters;
    }
}

/// Add the core molecules' confidence-weighted probabilities to the profile
/// sums, in molecule order (the order of the monolith's gene-wise M-step).
void accumulate_profile_sums(const MrfInput& input, const std::vector<std::uint8_t>* core,
                             const float* probs, int n_clusters, Eigen::MatrixXd* sums) {
    for (std::int64_t i = 0; i < input.n_rows; ++i) {
        if (core != nullptr && !(*core)[static_cast<std::size_t>(i)]) continue;
        const int g0 = input.genes[static_cast<std::size_t>(i)] - 1;
        if (g0 < 0) continue;
        const double conf = input.confidence[static_cast<std::size_t>(i)];
        for (int k = 0; k < n_clusters; ++k)
            (*sums)(k, g0) += conf * probs[static_cast<std::size_t>(i) * n_clusters + k];
    }
}

/// The M-step of cluster_molecules_on_mrf(): pseudocount smoothing during the
/// iterations, plain row normalisation for the final profiles.
void mrf_m_step(Eigen::MatrixXd* exprs, const Eigen::MatrixXd& sums, bool pseudocount) {
    *exprs = sums;
    for (int k = 0; k < exprs->rows(); ++k) {
        const double row_sum = exprs->row(k).sum();
        const double norm = pseudocount ? row_sum + 1.0 : row_sum;
        if (!pseudocount && !(row_sum > 0)) continue;
        for (int g = 0; g < exprs->cols(); ++g) {
            (*exprs)(k, g) = pseudocount ? ((*exprs)(k, g) + 1.0) / norm
                                         : (*exprs)(k, g) / norm;
        }
    }
}

void write_chunk_labels(const std::string& dir, int chunk_id, const MrfInput& input,
                        const std::vector<std::int32_t>& store_row, const float* probs,
                        int n_clusters) {
    std::vector<std::int32_t> labels(static_cast<std::size_t>(input.n_rows));
    for (std::int64_t i = 0; i < input.n_rows; ++i) {
        int best_k = 0;
        float best_p = probs[static_cast<std::size_t>(i) * n_clusters];
        for (int k = 1; k < n_clusters; ++k) {
            const float p = probs[static_cast<std::size_t>(i) * n_clusters + k];
            if (p > best_p) { best_p = p; best_k = k; }
        }
        labels[static_cast<std::size_t>(store_row[static_cast<std::size_t>(i)])] = best_k + 1;
    }
    const std::string path = chunk_labels_path(dir, chunk_id);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    out.write(reinterpret_cast<const char*>(labels.data()),
              static_cast<std::streamsize>(labels.size() * sizeof(std::int32_t)));
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
}


/// Result of one profile fit over a list of chunks (shared piece or one chunk).
struct ProfileFitResult {
    std::vector<Eigen::MatrixXd> trajectory;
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

/// The synchronous EM over `chunks`. `quantiles` are the piece's when the
/// chunks share parameters, the chunk's own in the independent mode, where
/// `all_rows_core` also makes the halo rows part of the fit.
template <class IdxT>
ProfileFitResult fit_profile_chunks(const std::string& dir,
                                    const std::vector<ChunkPhase1Info>& chunks,
                                    const ChunkQuantiles& quantiles,
                                    const std::vector<std::string>& gene_names,
                                    const ChunkFitOptions& options,
                                    bool all_rows_core) {
    ProfileFitResult result;
    const int n_clusters = options.n_clusters;
    const int n_genes = static_cast<int>(gene_names.size());
    if (n_clusters <= 1 || n_genes <= 0 || chunks.empty()) return result;
    const int dense_max = options.dense_whitening_max_genes > 0
        ? options.dense_whitening_max_genes : ica_dense_whitening_max_genes;
    const bool dense = n_genes <= dense_max;
    // A piece that is one chunk sees the graph stage's second (post-jitter)
    // adjacency; a piece cut into several chunks uses the confidence graph of
    // `.nbr`, which is the graph the shared thresholds were measured on.
    const bool second_graph = all_rows_core || chunks.size() == 1;

    std::int64_t total_rows = 0;
    std::int64_t n_core = 0;
    for (const auto& info : chunks) {
        total_rows += info.rows;
        n_core += all_rows_core ? info.rows : info.core_rows;
        ensure_mrf_input(dir, info.chunk_id, info.rows);
    }

    // Write the filtered clustering graph once. Every later iteration reads
    // this compact-image cache (or holds it resident), never the phase-1
    // `.nbr` and `.mgraph` again. The image is what the fit holds, so the
    // residency decision counts the image, not a rebuilt plain CSR.
    std::int64_t graph_file_bytes = 0;
    bool graph_cache_written = false;
    // Per chunk: the bytes it holds when resident (the core flags, the compact
    // image and the input) and the bytes one iteration reads from its files.
    std::vector<std::int64_t> chunk_resident_bytes;
    std::vector<std::int64_t> chunk_stream_bytes;
    chunk_resident_bytes.reserve(chunks.size());
    chunk_stream_bytes.reserve(chunks.size());
    std::int64_t largest_rows = 0;
    for (const auto& info : chunks) {
        graph_cache_written |= ensure_mrf_fit_graph<IdxT>(dir, info, quantiles, second_graph);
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
        chunk_resident_bytes.push_back(mrf_fit_graph_image_bytes(header) +
                                       mrf_input_bytes(info.rows));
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
    // (budget = limit - 0.5 GiB - W x the largest chunk, filled with the
    // probabilities chunk by chunk first, then whole chunks' graphs and inputs)
    // when the fit has a --memory-limit, the historical all-or-nothing fallback
    // otherwise.
    const ChunkEmLoopResidency residency = em_residency(
        "EM streamed chunk (MRF)", options.memory_limit_bytes, largest_rows,
        chunk_probability_bytes, chunk_resident_bytes, chunk_stream_bytes,
        options.profile_probabilities_in_memory, options.profile_graphs_in_memory,
        options.memory_reserve_bytes);
    const bool in_memory = residency.probabilities_in_memory;
    const bool graphs_in_memory = residency.resident_chunks == static_cast<int>(chunks.size());
    const bool any_graphs_in_memory = residency.resident_chunks > 0;
    result.probabilities_in_memory = in_memory;
    result.graphs_in_memory = graphs_in_memory;
    result.em_budget_bytes = residency.budget_bytes;
    result.resident_chunks = residency.resident_chunks;
    result.resident_probability_chunks = residency.resident_probability_chunks;
    result.resident_bytes = residency.resident_bytes;
    if (options.log) {
        spdlog::info("MRF fit of {} chunk(s): filtered graph{} ({}), probabilities {}.",
                     static_cast<int>(chunks.size()),
                     graph_cache_written ? " written once" : " reused",
                     format_bytes(static_cast<double>(graph_file_bytes)),
                     in_memory ? "in memory"
                               : (residency.resident_probability_chunks > 0
                                      ? "in memory for " +
                                            std::to_string(residency.resident_probability_chunks) +
                                            " of " + std::to_string(chunks.size()) + " chunk(s)"
                                      : "in files"));
        if (residency.planned) {
            spdlog::info("MRF fit: probabilities in memory for {} of {} chunk(s) ({}), graphs and "
                         "inputs resident for {} of {} ({}); {} read per iteration; budget {} "
                         "(limit - 0.5 GiB - one streamed chunk {}).",
                         residency.resident_probability_chunks, static_cast<int>(chunks.size()),
                         format_bytes(static_cast<double>(residency.resident_probability_bytes)),
                         residency.resident_chunks, static_cast<int>(chunks.size()),
                         format_bytes(static_cast<double>(residency.resident_bytes -
                             residency.resident_probability_bytes)),
                         format_bytes(static_cast<double>(residency.streamed_read_bytes)),
                         format_bytes(static_cast<double>(residency.budget_bytes)),
                         format_bytes(static_cast<double>(residency.streamed_bytes)));
        }
    }

    // The resident chunks' arrays. They are read after the gene-pair start (see
    // below), so the fit's largest fixed block never meets the resident set.
    std::vector<MrfInput> resident_inputs(chunks.size());
    std::vector<MrfChunkGraph<IdxT>> resident_graphs(chunks.size());
    auto load_resident = [&]() {
        if (!any_graphs_in_memory) return;
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            if (!residency.chunk_resident[c]) continue;
            const ChunkPhase1Info& info = chunks[c];
            resident_inputs[c] = read_mrf_input(dir, info.chunk_id, info.rows);
            resident_graphs[c] = read_mrf_fit_graph<IdxT>(dir, info, quantiles, second_graph);
        }
    };

    // The streamed reads reuse one set of buffers, sized once to the largest
    // chunk. The chunk order repeats every iteration, so from the second
    // iteration a read lands in the same allocation with no zero-filled
    // vector and no page faults of a fresh mapping.
    MrfInput streamed_input;
    MrfChunkGraph<IdxT> streamed_graph;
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
    bool first_part = true;
    std::vector<std::int64_t> gene_counts(static_cast<std::size_t>(n_genes), 0);
    // The gene-pair start streams every chunk, resident or not: its builders
    // size their row loops by the input vectors, so it reads exact vectors, and
    // running it before the resident set is loaded keeps the fit's largest
    // fixed block (the gene matrices of a dense or sparse panel) away from the
    // resident data. The resident chunks are read once more below; that read
    // happens once per fit, against the 98 iterations it saves.
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const ChunkPhase1Info& info = chunks[c];
        MrfInput temp_input;
        MrfChunkGraph<IdxT> temp_graph;
        temp_input = read_mrf_input(dir, info.chunk_id, info.rows);
        temp_graph = read_mrf_fit_graph<IdxT>(dir, info, quantiles, second_graph);
        const MrfInput* input = &temp_input;
        const MrfChunkGraph<IdxT>* chunk = &temp_graph;
        const std::vector<std::uint8_t>* core = all_rows_core ? nullptr : &chunk->core;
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
            Eigen::MatrixXd part = detail::dense_gene_pair_weights<IdxT>(
                input->genes, input->confidence, chunk->graph, core, 0.95, n_genes);
            if (first_part) dense_matrix = std::move(part);
            else dense_matrix += part;
        } else {
            Eigen::SparseMatrix<double> part = detail::sparse_gene_pair_weights<IdxT>(
                input->genes, input->confidence, chunk->graph, core, 0.95, n_genes);
            if (first_part) sparse_matrix = std::move(part);
            else sparse_matrix += part;
        }
        first_part = false;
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
    // Now that the gene-pair start's fixed block is gone, take the resident
    // chunks' arrays; the EM iterations only add the streamed chunk on top.
    load_resident();

    // ------------------------------------------------ initial probabilities
    // The resident chunks' probabilities stay in their own vectors; the others
    // are written once here and read back by every iteration.
    std::vector<std::vector<float>> memory_probs(chunks.size());
    std::vector<float> file_probs;
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const ChunkPhase1Info& info = chunks[c];
        MrfInput temp_input;
        const MrfInput* input = nullptr;
        if (residency.chunk_resident[c]) {
            input = &resident_inputs[c];
        } else {
            temp_input = read_mrf_input(dir, info.chunk_id, info.rows);
            input = &temp_input;
        }
        std::vector<float>* probs =
            residency.probabilities_resident[c] ? &memory_probs[c] : &file_probs;
        probs->resize(static_cast<std::size_t>(info.rows) * n_clusters);
        initialize_mrf_probs(*input, exprs, n_clusters, probs->data());
        if (!residency.probabilities_resident[c]) {
            const std::string path = chunk_mrf_probabilities_path(dir, info.chunk_id);
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            if (!out) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
            out.write(reinterpret_cast<const char*>(probs->data()),
                      static_cast<std::streamsize>(probs->size() * sizeof(float)));
            out.flush();
            if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
        }
    }

    constexpr int stop_window = 21;
    const int max_iters = options.cluster_max_iters > 0
        ? options.cluster_max_iters
        : static_cast<int>(std::max<std::int64_t>(10000, n_core / 200));
    std::vector<std::int64_t> above_tol_counts;
    above_tol_counts.reserve(static_cast<std::size_t>(max_iters));
    Eigen::MatrixXd sums = Eigen::MatrixXd::Zero(n_clusters, n_genes);
    bool converged = false;
    const std::int64_t iter_read_bytes = residency.streamed_read_bytes;
    const std::int64_t iter_write_bytes =
        probs_bytes - residency.resident_probability_bytes;

    // Warm the next streamed chunk's files on a helper thread while this one
    // computes (see chunk_io.h). A fit with everything resident starts no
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

    for (int iter = 0; iter < max_iters; ++iter) {
        const auto iter_t0 = clock_type::now();
        result.trajectory.push_back(exprs);
        sums.setZero();
        MrfEpochStats<IdxT> total;
        double prefetch_wait = 0.0;
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            const ChunkPhase1Info& info = chunks[c];
            prefetch_wait += prefetcher.wait();
            const MrfInput* input = nullptr;
            const MrfChunkGraph<IdxT>* chunk = nullptr;
            if (residency.chunk_resident[c]) {
                input = &resident_inputs[c];
                chunk = &resident_graphs[c];
            } else {
                read_mrf_input_into(dir, info.chunk_id, info.rows, &streamed_input);
                read_mrf_fit_graph_into(dir, info, quantiles, second_graph, &streamed_graph);
                input = &streamed_input;
                chunk = &streamed_graph;
            }
            float* probs = nullptr;
            const std::size_t prob_count = static_cast<std::size_t>(info.rows) * n_clusters;
            if (residency.probabilities_resident[c]) {
                probs = memory_probs[c].data();
            } else {
                const std::string path = chunk_mrf_probabilities_path(dir, info.chunk_id);
                std::ifstream in(path, std::ios::binary);
                if (!in) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
                in.read(reinterpret_cast<char*>(streamed_probs.data()),
                        static_cast<std::streamsize>(prob_count * sizeof(float)));
                if (!in) throw std::runtime_error("chunk fits: truncated '" + path + "'");
                probs = streamed_probs.data();
                drop_page_cache(path);
            }
            // Warm the next streamed chunk only now that this one's files are
            // read: issuing it first would put its device reads in front of
            // this chunk's own read. The requests then overlap the E-step and
            // the sums, and whatever is still in flight meets the next chunk's
            // read.
            prefetch_next(c);
            const MrfEpochStats<IdxT> stats = mrf_e_step<IdxT>(
                *input, *chunk, exprs, n_clusters, options.cluster_mrf_weight,
                options.cluster_tolerance, all_rows_core, probs, &e_step_records);
            total.max_diff = std::max(total.max_diff, stats.max_diff);
            total.changed += stats.changed;
            total.above_tol += stats.above_tol;
            total.above_tol_core += stats.above_tol_core;
            const std::vector<std::uint8_t>* core = all_rows_core ? nullptr : &chunk->core;
            accumulate_profile_sums(*input, core, probs, n_clusters, &sums);
            if (!residency.probabilities_resident[c]) {
                const std::string path = chunk_mrf_probabilities_path(dir, info.chunk_id);
                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
                out.write(reinterpret_cast<const char*>(probs),
                          static_cast<std::streamsize>(prob_count * sizeof(float)));
                out.flush();
                if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
                drop_page_cache(path);
            }
        }
        mrf_m_step(&exprs, sums, /*pseudocount=*/true);
        result.iterations = iter + 1;
        result.max_diffs.push_back(total.max_diff);
        result.change_fracs.push_back(static_cast<double>(total.changed) /
                                      static_cast<double>(std::max<std::int64_t>(1, n_core)));
        const double above_tol_frac = static_cast<double>(total.above_tol_core) /
                                      static_cast<double>(std::max<std::int64_t>(1, n_core));
        result.above_tol_fracs.push_back(above_tol_frac);
        above_tol_counts.push_back(total.above_tol);
        if (options.log) {
            const double iter_seconds = seconds_since(iter_t0);
            spdlog::info("Profile iteration {}: max_diff={:.4f}, share_above_tol={:.2e}, "
                         "change_frac={:.4f}, {:.1f} s, {:.3f} GB read{}, prefetch wait {:.2f} s.",
                         iter + 1, total.max_diff, above_tol_frac,
                         static_cast<double>(total.changed) / static_cast<double>(n_core),
                         iter_seconds, static_cast<double>(iter_read_bytes) / 1e9,
                         residency.resident_chunks == static_cast<int>(chunks.size()) &&
                                 in_memory
                             ? " (graphs, inputs and probabilities resident)"
                             : "",
                         prefetch_wait);
        }
        if (detail::mrf_quantile_stop_reached(above_tol_counts, n_core, stop_window)) {
            converged = true;
            if (options.log)
                spdlog::info("Chunk profile fit converged after {} iterations. Max diff: {:.4f}. "
                             "Share changed by >= {}: {:.2e}.", result.iterations, total.max_diff,
                             options.cluster_tolerance,
                             static_cast<double>(total.above_tol) / static_cast<double>(n_core));
            break;
        }
    }
    if (!converged && options.log)
        spdlog::info("Chunk profile fit stopped at the iteration cap ({}). Share changed by >= {}: "
                     "{:.2e}.", result.iterations, options.cluster_tolerance,
                     above_tol_counts.empty() ? 0.0 :
                     static_cast<double>(above_tol_counts.back()) / static_cast<double>(n_core));
    // The final profiles without the pseudocount, exactly as the monolith.
    mrf_m_step(&exprs, sums, /*pseudocount=*/false);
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
        const MrfInput* input = nullptr;
        if (residency.chunk_resident[c]) {
            input = &resident_inputs[c];
        } else {
            read_mrf_input_into(dir, info.chunk_id, info.rows, &streamed_input);
            input = &streamed_input;
        }
        NbrFile nbr(chunk_nbr_path(dir, info.chunk_id));
        std::vector<std::int32_t> store_row;
        nbr.read(nbr.header().row_offset, 0, nbr.header().n_rows, &store_row);
        float* probs = nullptr;
        if (residency.probabilities_resident[c]) {
            probs = memory_probs[c].data();
        } else {
            const std::string path = chunk_mrf_probabilities_path(dir, info.chunk_id);
            const std::size_t prob_count = static_cast<std::size_t>(info.rows) * n_clusters;
            std::ifstream in(path, std::ios::binary);
            if (!in) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
            in.read(reinterpret_cast<char*>(streamed_probs.data()),
                    static_cast<std::streamsize>(prob_count * sizeof(float)));
            if (!in) throw std::runtime_error("chunk fits: truncated '" + path + "'");
            probs = streamed_probs.data();
        }
        write_chunk_labels(dir, info.chunk_id, *input, store_row, probs, n_clusters);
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
template <class IdxT>
Eigen::MatrixXd chunk_gene_pair_matrix_dense_impl(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles, int dense_whitening_max_genes) {
    if (chunks.empty()) return {};
    for (const auto& info : chunks) ensure_mrf_input(dir, info.chunk_id, info.rows);
    int n_genes = 0;
    for (const auto& info : chunks) {
        const MrfInput input = read_mrf_input(dir, info.chunk_id, info.rows);
        for (int g : input.genes) n_genes = std::max(n_genes, g);
    }
    if (n_genes > dense_whitening_max_genes)
        throw std::invalid_argument("chunk fits: the gene-pair matrix is too large to be dense");
    Eigen::MatrixXd matrix;
    bool first_part = true;
    for (const auto& info : chunks) {
        MrfInput input = read_mrf_input(dir, info.chunk_id, info.rows);
        MrfChunkGraph<IdxT> chunk = load_mrf_graph<IdxT>(dir, info, quantiles);
        Eigen::MatrixXd part = detail::dense_gene_pair_weights<IdxT>(
            input.genes, input.confidence, chunk.graph, &chunk.core, 0.95, n_genes);
        if (first_part) matrix = std::move(part);
        else matrix += part;
        first_part = false;
    }
    detail::normalize_gene_pair_weights(&matrix);
    return matrix;
}

template <class IdxT>
Eigen::SparseMatrix<double> chunk_gene_pair_matrix_sparse_impl(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles) {
    if (chunks.empty()) return {};
    for (const auto& info : chunks) ensure_mrf_input(dir, info.chunk_id, info.rows);
    int n_genes = 0;
    for (const auto& info : chunks) {
        const MrfInput input = read_mrf_input(dir, info.chunk_id, info.rows);
        for (int g : input.genes) n_genes = std::max(n_genes, g);
    }
    Eigen::SparseMatrix<double> matrix;
    bool first_part = true;
    for (const auto& info : chunks) {
        MrfInput input = read_mrf_input(dir, info.chunk_id, info.rows);
        MrfChunkGraph<IdxT> chunk = load_mrf_graph<IdxT>(dir, info, quantiles);
        Eigen::SparseMatrix<double> part = detail::sparse_gene_pair_weights<IdxT>(
            input.genes, input.confidence, chunk.graph, &chunk.core, 0.95, n_genes);
        if (first_part) matrix = std::move(part);
        else matrix += part;
        first_part = false;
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

/// The prior counts of one chunk over all its rows: what a run on the chunk's
/// core + halo would count (the independent mode).
std::vector<std::int64_t> chunk_prior_counts_all(const std::string& dir, int chunk_id) {
    NbrFile file(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = file.header();
    std::vector<std::int32_t> prior;
    file.read(h.prior_offset, 0, h.n_rows, &prior);
    int max_label = 0;
    for (int label : prior) max_label = std::max(max_label, label);
    std::vector<std::int64_t> counts(static_cast<std::size_t>(max_label) + 1, 0);
    for (int label : prior) {
        if (label >= 0) ++counts[static_cast<std::size_t>(label)];
    }
    return counts;
}

/// The chunk's `ChunkFitChunk` entry with the piece's shared model.
ChunkFitChunk shared_chunk_entry(const ChunkPhase1Info& info, int n_cells_init,
                                 const NoiseParams& noise) {
    ChunkFitChunk out;
    out.chunk_id = info.chunk_id;
    out.component = info.component;
    out.local_id = info.local_id;
    out.rows = info.rows;
    out.core_rows = info.core_rows;
    out.edges = info.edges;
    out.n_cells_init = n_cells_init;
    out.normalization_factor = info.normalization_factor;
    out.noise = noise;
    return out;
}

/// The per-chunk cells of a shared piece.
std::vector<ChunkFitChunk> shared_chunks(const std::vector<ChunkPhase1Info>& phase1,
                                         std::int64_t n_core, int piece_cells,
                                         const NoiseParams& noise) {
    std::vector<ChunkFitChunk> out;
    out.reserve(phase1.size());
    for (const auto& info : phase1) {
        // The piece's density of initial cells over everything the chunk
        // runs (core and halo).
        out.push_back(shared_chunk_entry(info, round_share(info.rows, n_core, piece_cells),
                                         noise));
    }
    return out;
}

template <class IdxT>
BlockNoiseFitResult fit_shared_blocks(const std::string& dir,
                                      const std::vector<ChunkPhase1Info>& phase1,
                                      const ChunkQuantiles& quantiles, double piece_factor,
                                      const ChunkEmLoopResidency& residency,
                                      const ChunkFitOptions& options,
                                      double prior_confidence, bool has_prior,
                                      std::vector<ChunkFitChunk>* chunks) {
    // The graph-and-distance caches: written once here, held resident for the
    // whole fit (the fill rule's resident chunks) or read per chunk per
    // E-step. The resident caches are the fit's own, so the blocks' images are
    // adopted and handed back, not copied.
    std::vector<std::unique_ptr<NoiseFitCache>> resident(phase1.size());
    for (std::size_t i = 0; i < phase1.size(); ++i) {
        if (i >= residency.chunk_resident.size() || !residency.chunk_resident[i]) continue;
        const ChunkPhase1Info& info = phase1[i];
        const double ratio = piece_factor / info.normalization_factor;
        resident[i] = std::make_unique<NoiseFitCache>(read_noise_fit_cache(
            dir, info.chunk_id, info.rows, quantiles.noise_min_edge_length * ratio, has_prior,
            prior_confidence));
    }

    std::vector<std::unique_ptr<ChunkNoiseBlock<IdxT>>> storage;
    std::vector<NoiseFitBlock<IdxT>*> blocks;
    storage.reserve(phase1.size());
    blocks.reserve(phase1.size());
    for (std::size_t i = 0; i < phase1.size(); ++i) {
        const ChunkPhase1Info& info = phase1[i];
        const double ratio = piece_factor / info.normalization_factor;
        std::string probs_path;
        if (!residency.probabilities_resident[i])
            probs_path = chunk_probabilities_path(dir, info.chunk_id);
        storage.push_back(std::make_unique<ChunkNoiseBlock<IdxT>>(
            dir, info.chunk_id, info.rows, quantiles.noise_min_edge_length * ratio,
            has_prior, prior_confidence, std::move(probs_path), /*every_row_core=*/false,
            resident[i].get()));
        blocks.push_back(storage.back().get());
    }

    BlockNoiseFitOptions fit_options;
    fit_options.max_iters = options.max_iters;
    fit_options.tolerance = options.tolerance;
    fit_options.verbose = options.verbose;
    fit_options.log = options.log;
    fit_options.q10 = quantiles.q10;
    fit_options.q90 = quantiles.q90;
    BlockNoiseFitResult result = fit_noise_probabilities_blocks<IdxT>(blocks, fit_options);
    for (auto& chunk : *chunks) chunk.iterations = result.n_iters;
    return result;
}

/// One chunk fitted on its own rows (the independent mode).
template <class IdxT>
BlockNoiseFitResult fit_independent_block(const std::string& dir, const ChunkPhase1Info& info,
                                         const ChunkQuantiles& quantiles,
                                         const ChunkEmLoopResidency& residency,
                                         const ChunkFitOptions& options,
                                         double prior_confidence, bool has_prior,
                                         ChunkFitChunk* chunk) {
    const bool resident = !residency.chunk_resident.empty() && residency.chunk_resident.front();
    const bool probs_in_memory =
        !residency.probabilities_resident.empty() && residency.probabilities_resident.front();
    std::string probs_path;
    if (!probs_in_memory) probs_path = chunk_probabilities_path(dir, info.chunk_id);
    std::unique_ptr<NoiseFitCache> cache;
    if (resident) {
        cache = std::make_unique<NoiseFitCache>(read_noise_fit_cache(
            dir, info.chunk_id, info.rows, quantiles.noise_min_edge_length, has_prior,
            prior_confidence));
    }
    ChunkNoiseBlock<IdxT> block(dir, info.chunk_id, info.rows, quantiles.noise_min_edge_length,
                                has_prior, prior_confidence, std::move(probs_path),
                                /*every_row_core=*/true, cache.get());
    std::vector<NoiseFitBlock<IdxT>*> blocks{&block};
    BlockNoiseFitOptions fit_options;
    fit_options.max_iters = options.max_iters;
    fit_options.tolerance = options.tolerance;
    fit_options.verbose = options.verbose;
    fit_options.log = options.log;
    fit_options.q10 = quantiles.q10;
    fit_options.q90 = quantiles.q90;
    BlockNoiseFitResult result = fit_noise_probabilities_blocks<IdxT>(blocks, fit_options);
    chunk->iterations = result.n_iters;
    return result;
}

/// `global-params-<component>.json` (or `chunk-<id>.params.json`).
void write_piece_params(const std::string& path, const GlobalParams& params) {
    write_global_params(path, params);
}

GlobalParams piece_global_params(const PieceInputs& inputs, const ChunkFitOptions& options,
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
    graph.long_edge_threshold_log = quantiles.clustering_long_edge_threshold_log;
    graph.min_edge_length = quantiles.clustering_min_edge_length;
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
                 "noise graph scale={:.6g}, piece normalisation factor={:.6g}; {} pass(es), {:.1f} s.",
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

std::string chunk_mol_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".mol")).string();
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
    };
    std::vector<Far> far;
    for (const auto& info : phase1) {
        NbrFile file(chunk_nbr_path(dir, info.chunk_id));
        const NbrHeader& h = file.header();
        std::vector<double> distances;
        std::vector<std::uint8_t> core;
        std::vector<std::int32_t> store_row;
        file.read(h.distance_offset, 0, h.n_rows, &distances);
        file.read(h.core_offset, 0, h.n_rows, &core);
        file.read(h.row_offset, 0, h.n_rows, &store_row);
        std::vector<std::int32_t> wanted;
        for (std::int64_t i = 0; i < h.n_rows; ++i) {
            if (core[static_cast<std::size_t>(i)] && distances[static_cast<std::size_t>(i)] > halo)
                wanted.push_back(store_row[static_cast<std::size_t>(i)]);
        }
        if (wanted.empty()) continue;
        std::sort(wanted.begin(), wanted.end());
        ChunkRowStream rows(chunk_mol_path(dir, info.chunk_id));
        std::int32_t row = 0;
        std::size_t w = 0;
        while (w < wanted.size() && rows.next()) {
            if (row == wanted[w]) {
                const ChunkStoreRow& r = rows.row();
                far.push_back({r.input_row, r.x, r.y, r.z});
                ++w;
            }
            ++row;
        }
    }
    if (far.empty()) return 0;
    std::sort(far.begin(), far.end(),
              [](const Far& a, const Far& b) { return a.input_row < b.input_row; });
    const bool has_z = std::any_of(phase1.begin(), phase1.end(),
                                   [](const ChunkPhase1Info& c) { return c.has_z; });
    const int dims = has_z ? 3 : 2;
    Eigen::MatrixXd queries(dims, static_cast<Eigen::Index>(far.size()));
    for (std::size_t u = 0; u < far.size(); ++u) {
        queries(0, static_cast<Eigen::Index>(u)) = far[u].x;
        queries(1, static_cast<Eigen::Index>(u)) = far[u].y;
        if (has_z) queries(2, static_cast<Eigen::Index>(u)) = far[u].z;
    }

    // The k smallest distances of every far molecule over all chunks' cores
    // (the molecule itself, at 0, is neighbour 0, as in the monolith).
    const int k = nn_id + 1;
    std::vector<std::vector<double>> best(far.size());
    std::vector<std::vector<std::pair<int, std::int32_t>>> copies(far.size());  // (chunk index, row)
    ChunkStore store(dir);
    for (std::size_t c = 0; c < phase1.size(); ++c) {
        const ChunkPhase1Info& info = phase1[c];
        MoleculeData data = store.load_chunk(info.chunk_id);
        std::vector<std::uint8_t> core;
        store.load_flags(info.chunk_id, &core);
        // Where the far molecules sit in this chunk (core or halo), in its
        // processing order.
        {
            NbrFile file(chunk_nbr_path(dir, info.chunk_id));
            std::vector<std::int32_t> store_row;
            file.read(file.header().row_offset, 0, file.header().n_rows, &store_row);
            for (std::size_t i = 0; i < store_row.size(); ++i) {
                const std::int64_t input_row =
                    data.input_row[static_cast<std::size_t>(store_row[i])];
                const auto it = std::lower_bound(
                    far.begin(), far.end(), input_row,
                    [](const Far& f, std::int64_t r) { return f.input_row < r; });
                if (it != far.end() && it->input_row == input_row) {
                    copies[static_cast<std::size_t>(it - far.begin())].emplace_back(
                        static_cast<int>(c), static_cast<std::int32_t>(i));
                }
            }
        }
        const std::int64_t n_core = count_ones(core);
        if (n_core == 0) continue;
        Eigen::MatrixXd tree(dims, static_cast<Eigen::Index>(n_core));
        std::int64_t col = 0;
        for (std::int64_t i = 0; i < data.n_molecules(); ++i) {
            if (!core[static_cast<std::size_t>(i)]) continue;
            tree(0, static_cast<Eigen::Index>(col)) = data.x[static_cast<std::size_t>(i)];
            tree(1, static_cast<Eigen::Index>(col)) = data.y[static_cast<std::size_t>(i)];
            if (has_z) tree(2, static_cast<Eigen::Index>(col)) = data.z[static_cast<std::size_t>(i)];
            ++col;
        }
        data = MoleculeData();
        const KnnResult<NarrowMoleculeIndex> knn =
            knn_parallel<NarrowMoleculeIndex>(tree, queries, k, /*sorted=*/true);
        for (std::size_t u = 0; u < far.size(); ++u) {
            const double* d = knn.dist_row(static_cast<std::int64_t>(u));
            std::vector<double> merged;
            merged.reserve(best[u].size() + static_cast<std::size_t>(knn.k));
            std::merge(best[u].begin(), best[u].end(), d, d + knn.k, std::back_inserter(merged));
            if (merged.size() > static_cast<std::size_t>(k)) merged.resize(static_cast<std::size_t>(k));
            best[u] = std::move(merged);
        }
    }

    // Replace the distance in every chunk that holds the molecule.
    std::vector<std::vector<std::pair<std::int32_t, double>>> patches(phase1.size());
    for (std::size_t u = 0; u < far.size(); ++u) {
        if (best[u].empty()) continue;
        const std::size_t kth = std::min(static_cast<std::size_t>(nn_id), best[u].size() - 1);
        for (const auto& [c, row] : copies[u]) {
            patches[static_cast<std::size_t>(c)].emplace_back(row, best[u][kth]);
        }
    }
    for (std::size_t c = 0; c < phase1.size(); ++c) {
        if (patches[c].empty()) continue;
        const std::string path = chunk_nbr_path(dir, phase1[c].chunk_id);
        std::int64_t offset = 0;
        {
            NbrFile file(path);
            offset = file.header().distance_offset;
        }
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        if (!f) throw std::runtime_error("chunk fits: cannot update '" + path + "'");
        for (const auto& [row, d] : patches[c]) {
            f.seekp(offset + static_cast<std::int64_t>(row) * static_cast<std::int64_t>(sizeof(double)));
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
struct PieceOrderGrid {
    double x_min = 0.0;
    double y_min = 0.0;
    double cell = 0.0;  ///< 0: the input order (no Morton key)
    bool has_z = false;
};

PieceOrderGrid piece_order_grid(const std::vector<ChunkPhase1Info>& phase1) {
    PieceOrderGrid grid;
    if (phase1.empty()) return grid;
    double x_max = phase1[0].x_max, y_max = phase1[0].y_max;
    grid.x_min = phase1[0].x_min;
    grid.y_min = phase1[0].y_min;
    std::int64_t n = 0;
    for (const auto& c : phase1) {
        grid.x_min = std::min(grid.x_min, c.x_min);
        grid.y_min = std::min(grid.y_min, c.y_min);
        x_max = std::max(x_max, c.x_max);
        y_max = std::max(y_max, c.y_max);
        grid.has_z = grid.has_z || c.has_z;
        n += c.core_rows;
    }
    grid.cell = molecule_order_cell_size(x_max - grid.x_min, y_max - grid.y_min, n);
    return grid;
}

std::string chunk_centre_keys_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".centre-keys")).string();
}

/// The candidate centres of one chunk (its core rows with a confidence of at
/// least 0.25), sorted by their key, into `chunk-<id>.centre-keys`. Returns
/// their number.
std::int64_t write_chunk_centre_keys(const std::string& dir, const ChunkPhase1Info& info,
                                     const PieceOrderGrid& grid) {
    const std::vector<double> confidence = [&] {
        std::vector<double> out(static_cast<std::size_t>(info.rows));
        std::ifstream in(chunk_confidence_path(dir, info.chunk_id), std::ios::binary);
        in.read(reinterpret_cast<char*>(out.data()),
                static_cast<std::streamsize>(sizeof(double) * out.size()));
        if (!in) {
            throw std::runtime_error("chunk fits: cannot read '" +
                                     chunk_confidence_path(dir, info.chunk_id) + "'");
        }
        return out;
    }();
    std::vector<CentreKey> keys;
    keys.reserve(static_cast<std::size_t>(info.core_rows));
    ChunkRowStream rows(chunk_mol_path(dir, info.chunk_id));
    std::size_t i = 0;
    while (rows.next()) {
        const ChunkStoreRow& r = rows.row();
        const double conf = confidence[i++];
        if (!r.core || !(conf >= kCentreConfidence)) continue;
        CentreKey key;
        // The monolith sums the molecule's column of the position matrix.
        key.sum = grid.has_z ? (r.x + r.y) + r.z : r.x + r.y;
        key.morton = grid.cell > 0.0
            ? molecule_order_key(r.x, r.y, grid.x_min, grid.y_min, grid.cell) : 0;
        key.input_row = r.input_row;
        keys.push_back(key);
    }
    if (static_cast<std::int64_t>(i) != info.rows) {
        throw std::runtime_error("chunk fits: chunk " + std::to_string(info.chunk_id) +
                                 " does not match its confidence file");
    }
    std::sort(keys.begin(), keys.end());
    const std::string path = chunk_centre_keys_path(dir, info.chunk_id);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    for (const CentreKey& k : keys) {
        out.write(reinterpret_cast<const char*>(&k.sum), sizeof(k.sum));
        out.write(reinterpret_cast<const char*>(&k.morton), sizeof(k.morton));
        out.write(reinterpret_cast<const char*>(&k.input_row), sizeof(k.input_row));
    }
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    return static_cast<std::int64_t>(keys.size());
}

/// A buffered reader of a `.centre-keys` file.
class CentreKeyStream {
public:
    explicit CentreKeyStream(const std::string& path) : in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("chunk fits: cannot read '" + path + "'");
    }
    bool next() {
        if (pos_ == buffer_.size()) {
            buffer_.resize(kBlock * kRecord);
            in_.read(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
            buffer_.resize(static_cast<std::size_t>(in_.gcount()));
            pos_ = 0;
            if (buffer_.empty()) return false;
        }
        std::memcpy(&key_.sum, buffer_.data() + pos_, sizeof(key_.sum));
        std::memcpy(&key_.morton, buffer_.data() + pos_ + 8, sizeof(key_.morton));
        std::memcpy(&key_.input_row, buffer_.data() + pos_ + 16, sizeof(key_.input_row));
        pos_ += kRecord;
        return true;
    }
    const CentreKey& key() const { return key_; }

private:
    static constexpr std::size_t kRecord = 24;
    static constexpr std::size_t kBlock = 1 << 15;
    std::ifstream in_;
    std::vector<char> buffer_;
    std::size_t pos_ = 0;
    CentreKey key_;
};

constexpr char kCentresMagic[8] = {'B', 'Y', 'C', 'E', 'N', 'T', 'R', '1'};

/// The piece's initial cell centres, exactly the ones a monolith run of the
/// piece places: cell_centers_uniformly() takes the molecules with a
/// confidence of at least 0.25, sorts them by the sum of their coordinates
/// (ties: the processing order) and picks `n_cells_init` evenly spaced ranks.
/// The chunks' sorted candidates are merged, so no chunk holds another one's.
/// Writes `centres-<component>.bin` and returns, per chunk, the centres among
/// its rows (core and halo): the chunk's n_cells_init.
std::map<int, int> write_piece_centres(const std::string& dir, int component,
                                       const std::vector<ChunkPhase1Info>& phase1,
                                       int n_cells_init, std::int64_t* n_candidates) {
    const PieceOrderGrid grid = piece_order_grid(phase1);
    std::int64_t hc = 0;
    for (const auto& info : phase1) hc += write_chunk_centre_keys(dir, info, grid);
    if (n_candidates) *n_candidates = hc;

    // The ranks of select_ids_uniformly(): round(i (hc - 1) / (n - 1)).
    std::int64_t n = n_cells_init;
    if (hc < n) {
        spdlog::warn("Piece {}: n_cells_init={} is larger than the {} molecules with confidence "
                     ">= {}; all of them are initial centres.", component, n_cells_init, hc,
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

    const std::string path = chunk_component_centres_path(dir, component);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("chunk fits: cannot write '" + tmp + "'");
        const std::int64_t count = static_cast<std::int64_t>(centres.size());
        out.write(kCentresMagic, sizeof(kCentresMagic));
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (const auto& [row, rank] : centres) {
            out.write(reinterpret_cast<const char*>(&row), sizeof(row));
            out.write(reinterpret_cast<const char*>(&rank), sizeof(rank));
        }
        out.flush();
        if (!out) throw std::runtime_error("chunk fits: cannot write '" + tmp + "'");
    }
    fs::rename(tmp, path);

    // Each chunk's share: the centres among its core and halo rows, which is
    // the monolith's density of initial cells over everything the chunk runs.
    std::map<int, int> per_chunk;
    for (const auto& info : phase1) {
        ChunkRowStream rows(chunk_mol_path(dir, info.chunk_id));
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
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".nbr")).string();
}

std::int64_t set_collect_cap_for_tests(std::int64_t cap) {
    const std::int64_t previous = g_collect_cap;
    g_collect_cap = cap > 0 ? cap : kCollectCap;
    return previous;
}

bool mrf_fit_graph_matches_reference(const std::string& dir, const ChunkPhase1Info& info,
                                     const ChunkQuantiles& quantiles, bool second_graph,
                                     std::string* detail) {
    if (use_wide_molecule_ids(info.rows))
        return mrf_fit_graph_matches_reference_impl<WideMoleculeIndex>(
            dir, info, quantiles, second_graph, detail);
    return mrf_fit_graph_matches_reference_impl<NarrowMoleculeIndex>(
        dir, info, quantiles, second_graph, detail);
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
    auto weight_of = [&weights](std::int64_t e) {
        return weights[static_cast<std::size_t>(e)];
    };
    HalfList half;
    GraphImageArrays written;
    GraphImageBuffers scratch;
    try {
        half = encode_half_list(n_rows, src.data(), dst.data(), weight_of, n_edges);
        expand_half_list(half, /*weight_index_slots=*/false, &written, &scratch);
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
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return fail("cannot create the scratch file");
        std::vector<std::uint8_t> core(static_cast<std::size_t>(n_rows), 1);
        for (std::int64_t i = 0; i < n_rows; i += 3) core[static_cast<std::size_t>(i)] = 0;
        write_graph_image(out, 0, core, written, half, &h);
        out.close();
        if (!out) return fail("cannot write the scratch file");
    }
    GraphImageArrays read;
    std::vector<std::uint8_t> core;
    {
        std::ifstream in(tmp, std::ios::binary);
        if (!in) return fail("cannot open the scratch file");
        read_graph_image(in, tmp, h, &core, &read);
        in.close();
    }
    std::error_code ec;
    fs::remove(tmp, ec);
    if (read.n != written.n || read.nnz != written.nnz ||
        read.max_degree != written.max_degree ||
        read.wide_counts != written.wide_counts)
        return fail("the image headers differ");
    if (read.records != written.records) return fail("the records differ");
    if (read.words != written.words) return fail("the words differ");
    if (read.weights.size() != written.weights.size()) return fail("the weight counts differ");
    for (std::size_t k = 0; k < written.weights.size(); ++k) {
        if (std::memcmp(&read.weights[k], &written.weights[k], sizeof(double)) != 0)
            return fail("weight " + std::to_string(k) + " differs");
    }
    if (core.size() != static_cast<std::size_t>(n_rows)) return fail("the core flags differ");
    for (std::int64_t i = 0; i < n_rows; i += 3) {
        if (core[static_cast<std::size_t>(i)] != 0) return fail("the core flags differ");
    }
    return true;
}

ChunkEmDataBytes mrf_fit_data_bytes(const std::string& dir, int chunk_id) {
    ChunkEmDataBytes out;
    std::error_code ec;
    MrfFitGraphHeader header;
    if (!read_mrf_fit_graph_header(chunk_mrf_fit_graph_path(dir, chunk_id), &header)) return out;
    const std::int64_t graph_stream = static_cast<std::int64_t>(
        fs::file_size(chunk_mrf_fit_graph_path(dir, chunk_id), ec));
    const std::int64_t input_stream = static_cast<std::int64_t>(
        fs::file_size(chunk_mrf_input_path(dir, chunk_id), ec));
    out.stream_bytes = graph_stream + input_stream;
    out.resident_bytes = mrf_fit_graph_image_bytes(header) + mrf_input_bytes(header.n_rows);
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
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".conf")).string();
}

std::string chunk_noise_cache_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".nzg")).string();
}

std::string chunk_probabilities_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".probs")).string();
}

std::string chunk_mrf_input_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".mrf")).string();
}

std::string chunk_mrf_graph_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".mgraph")).string();
}

std::string chunk_mrf_fit_graph_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".mrfg")).string();
}

std::string chunk_mrf_probabilities_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".mrfprobs")).string();
}

std::string chunk_labels_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".labels")).string();
}

std::string chunk_component_params_path(const std::string& dir, int component) {
    return (fs::path(dir) / ("global-params-" + std::to_string(component) + ".json")).string();
}

std::vector<double> chunk_phase1_distances(const std::string& dir, int chunk_id) {
    NbrFile file(chunk_nbr_path(dir, chunk_id));
    std::vector<double> distances;
    file.read(file.header().distance_offset, 0, file.header().n_rows, &distances);
    return distances;
}

std::string chunk_component_centres_path(const std::string& dir, int component) {
    return (fs::path(dir) / ("centres-" + std::to_string(component) + ".bin")).string();
}

std::vector<PieceCentre> read_piece_centres(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk fits: cannot read '" + path + "'");
    char magic[sizeof(kCentresMagic)] = {};
    std::int64_t count = 0;
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!in || std::memcmp(magic, kCentresMagic, sizeof(magic)) != 0 || count < 0) {
        throw std::runtime_error("chunk fits: '" + path + "' is not a centres file");
    }
    std::vector<PieceCentre> out(static_cast<std::size_t>(count));
    for (auto& c : out) {
        in.read(reinterpret_cast<char*>(&c.input_row), sizeof(c.input_row));
        in.read(reinterpret_cast<char*>(&c.rank), sizeof(c.rank));
    }
    if (!in) throw std::runtime_error("chunk fits: '" + path + "' is truncated");
    return out;
}

std::string chunk_params_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".params.json")).string();
}

ChunkEdgeFile load_chunk_edge_file(const std::string& dir, int chunk_id) {
    NbrFile nbr(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = nbr.header();
    ChunkEdgeFile out;
    out.n_rows = h.n_rows;
    out.n_core = h.n_core;
    nbr.read(h.core_offset, 0, h.n_rows, &out.core);
    UnfilteredEdges edges = read_unfiltered_edges(dir, chunk_id);
    out.n_edges = edges.n_edges;
    out.normalization_factor = edges.normalization_factor;
    out.second_graph = edges.second_graph;
    out.src = std::move(edges.src);
    out.dst = std::move(edges.dst);
    out.lengths = std::move(edges.lengths);
    return out;
}

Eigen::MatrixXd chunk_gene_pair_matrix_dense(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles, int dense_whitening_max_genes) {
    if (chunks.empty()) return {};
    if (use_wide_molecule_ids(chunks.front().rows)) {
        return chunk_gene_pair_matrix_dense_impl<WideMoleculeIndex>(
            dir, chunks, quantiles, dense_whitening_max_genes);
    }
    return chunk_gene_pair_matrix_dense_impl<NarrowMoleculeIndex>(
        dir, chunks, quantiles, dense_whitening_max_genes);
}

Eigen::SparseMatrix<double> chunk_gene_pair_matrix_sparse(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles) {
    if (chunks.empty()) return {};
    if (use_wide_molecule_ids(chunks.front().rows)) {
        return chunk_gene_pair_matrix_sparse_impl<WideMoleculeIndex>(
            dir, chunks, quantiles);
    }
    return chunk_gene_pair_matrix_sparse_impl<NarrowMoleculeIndex>(
        dir, chunks, quantiles);
}

int piece_n_cells_init(std::int64_t n_molecules,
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

std::vector<ChunkPhase1Info> write_chunk_phase1(const std::string& dir,
                                                const std::vector<int>& chunk_ids,
                                                int nn_id) {
    ChunkStore store(dir);
    std::vector<ChunkPhase1Info> out;
    out.reserve(chunk_ids.size());
    for (int chunk_id : chunk_ids) {
        std::int64_t rows = 0;
        int piece = 0;
        for (const auto& c : store.meta().chunks) {
            if (c.id == chunk_id) {
                rows = c.core_rows + c.halo_rows;
                piece = c.component;
            }
        }
        if (rows <= 0) {
            throw std::runtime_error("chunk fits: the store has no chunk " + std::to_string(chunk_id));
        }
        const MemoryStage stage("phase 1", piece, chunk_id, rows);
        if (use_wide_molecule_ids(rows)) {
            out.push_back(phase1_one<WideMoleculeIndex>(dir, store, chunk_id, nn_id));
        } else {
            out.push_back(phase1_one<NarrowMoleculeIndex>(dir, store, chunk_id, nn_id));
        }
    }
    return out;
}

double piece_normalization_factor(const std::vector<ChunkPhase1Info>& chunks) {
    if (chunks.empty()) return 1.0;
    bool has_z = false;
    double x_min = chunks[0].x_min, x_max = chunks[0].x_max;
    double y_min = chunks[0].y_min, y_max = chunks[0].y_max;
    double z_min = chunks[0].z_min, z_max = chunks[0].z_max;
    for (const auto& c : chunks) {
        has_z = has_z || c.has_z;
        x_min = std::min(x_min, c.x_min);
        x_max = std::max(x_max, c.x_max);
        y_min = std::min(y_min, c.y_min);
        y_max = std::max(y_max, c.y_max);
        z_min = std::min(z_min, c.z_min);
        z_max = std::max(z_max, c.z_max);
    }
    double mx = std::max(x_max - x_min, y_max - y_min);
    if (has_z) mx = std::max(mx, z_max - z_min);
    return mx > 0.0 ? mx * 1.1 : 1.0;
}

ChunkQuantiles compute_chunk_quantiles_refined(const std::string& dir,
                                               const std::vector<ChunkPhase1Info>& chunks,
                                               double piece_factor, bool all_rows_core) {
    const auto t0 = clock_type::now();
    ChunkQuantiles out;
    out.normalization_factor = piece_factor;
    int passes = 0;

    ValueStream distances;
    distances.dir = &dir;
    distances.chunks = &chunks;
    distances.piece_factor = piece_factor;
    distances.all_rows_core = all_rows_core;
    distances.kind = ValueKind::Distances;
    const ValueStream lengths = distances.with_kind(ValueKind::LogLengths);

    // One pass over the distance and the edge sections: the two coarse
    // histograms.
    std::vector<std::uint64_t> distance_counts(kHistogramBins, 0);
    std::vector<std::uint64_t> length_counts(kHistogramBins, 0);
    std::int64_t n_distances = 0, n_edges = 0;
    walk_chunk_values(dir, chunks, piece_factor, all_rows_core,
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
    if (n_distances == 0) throw std::runtime_error("chunk fits: the piece has no molecule");
    if (n_edges == 0) throw std::runtime_error("chunk fits: the piece has no graph edge");

    // The start quantiles of the noise fit and the edge quantiles of the
    // noise graph and of the segmentation graph.
    std::vector<RankRequest> distance_requests;
    std::vector<RankRequest> length_requests;
    const QuantileRequest q10 =
        make_quantile(distance_counts, n_distances, 0.1, false, &distance_requests);
    const QuantileRequest q90 =
        make_quantile(distance_counts, n_distances, 0.9, false, &distance_requests);
    const QuantileRequest q30 =
        make_quantile(length_counts, n_edges, 0.3, false, &length_requests);
    const QuantileRequest log_median =
        make_quantile(length_counts, n_edges, 0.5, true, &length_requests);
    resolve_pair(dir, chunks, piece_factor, all_rows_core, &distance_requests,
                 &length_requests, &passes);
    out.q10 = interpolate_quantile(distance_requests, q10);
    out.q90 = interpolate_quantile(distance_requests, q90);
    out.noise_min_edge_length = interpolate_quantile(length_requests, q30);
    const double median_log = interpolate_quantile(length_requests, log_median);

    // The long-edge threshold: median + 2 MAD of the log lengths, the rule of
    // filter_long_edges() (MAD normalised by 1.4826).
    ValueStream deviations = lengths.with_kind(ValueKind::LogDeviations);
    deviations.origin = median_log;
    std::int64_t n_deviations = 0;
    const std::vector<std::uint64_t> deviation_counts =
        stream_histogram(deviations, &n_deviations, &passes);
    std::vector<RankRequest> deviation_requests;
    const QuantileRequest mad =
        make_quantile(deviation_counts, n_deviations, 0.5, false, &deviation_requests);
    resolve_stream(deviations, &deviation_requests, &passes);
    double mad_value = interpolate_quantile(deviation_requests, mad);
    mad_value *= 1.4826;
    out.long_edge_threshold_log = median_log + 2.0 * mad_value;

    // The 30 % quantile of the kept lengths (the segmentation graph's
    // min_edge_length).
    ValueStream kept = lengths.with_kind(ValueKind::KeptLengths);
    kept.origin = out.long_edge_threshold_log;
    std::int64_t n_kept = 0;
    const std::vector<std::uint64_t> kept_counts = stream_histogram(kept, &n_kept, &passes);
    out.n_kept_edges = n_kept;
    if (n_kept > 0) {
        std::vector<RankRequest> kept_requests;
        const QuantileRequest kept_q =
            make_quantile(kept_counts, n_kept, 0.3, false, &kept_requests);
        resolve_stream(kept, &kept_requests, &passes);
        out.min_edge_length = interpolate_quantile(kept_requests, kept_q);
    } else {
        out.min_edge_length = out.noise_min_edge_length;
    }

    out.passes = passes;
    out.seconds = seconds_since(t0);
    return out;
}

// ============================================================================
// The fast exact quantiles: fine histograms plus one collect pass per stream
// ============================================================================
//
// The refinement path above reads the phase-1 files once per histogram and once
// per narrowing round (six passes at best, twelve on the whole-kidney piece).
// This path needs two:
//  1. a fine histogram of the distances and of the log edge lengths, and the
//     planning of every bin the answers need: the plain ranks' bins (q10, q90,
//     the 30 % edge length and the median), the window of the MAD's order
//     statistic, the long-edge threshold's bin (the kept count) and the kept
//     30 % rank's bins. All of them follow from the counts alone: the derived
//     ones use the median's bin interval and the certified bracket of its MAD;
//  2. one collect pass over both sections that gathers the exact values of
//     those bins (and, for a bin above the collect cap, its sub-histogram).
//     If a rank was above the cap, a third pass collects the values of its
//     sub-bin (and a fourth would only be needed for a value set concentrated
//     into a single sub-bin: more than 4 M values agreeing to ~10 significant
//     digits). The bound is four passes up to 2^31 values.
// Every value is the same order statistic and interpolation as the refinement
// path's; `count_lt`/`order_stat` read a cell's exact values next to the fine
// histogram's exact counts, so a rank inside a collected cell is exact to the
// last bit. When the fast path cannot certify a value (a bracket does not
// exist, a bin cannot be refined within the budget, or a MAD-window bin is
// above the cap) the function returns false and the caller runs the
// refinement path (degenerate value sets: all lengths equal, ...).

namespace {
/// The number of sub-bins of one refinement level (2^20 over the parent's log
/// range). A bin with up to 2^31 values refines to at most 2^31 / 2^20 values
/// per sub-bin unless the values agree to about ten significant digits.
constexpr std::int64_t kSubBins = 1 << 20;
/// The most bins one fast path refines (4 B per sub-bin, so 96 MiB at most):
/// a stream that needs more is pathological and hands over to the narrowing
/// path.
constexpr std::int64_t kRefineBinBudget = 24;

/// One stream's exact counts: a fine histogram, the exact values of the cells
/// a collect pass has read, and up to two levels of refinement inside a bin
/// that holds more values than the collect cap.
///
/// A rank whose bin is above the cap is not a reason to hand the whole stream
/// to the narrowing path: the same pass counts a sub-histogram of the bin
/// (2^20 sub-bins over the bin's log range), the rank narrows to its sub-bin,
/// and the next pass collects that sub-bin. A sub-bin still above the cap
/// (more than 4 M values agreeing to ~10 significant digits) is refined once
/// more, so up to 2^40 cells are distinguishable. Every level uses the same
/// index function that counted it (`histogram_bin` at the top, `sub_bin` on
/// the recorded parent range below), so a value counted into a cell is
/// collected in it (the guarantee of `impl-quantile-fix.md`).
class StreamBins {
public:
    void set_counts(std::vector<std::uint64_t> counts) {
        counts_ = std::move(counts);
        prefix_.assign(counts_.size() + 1, 0);
        for (std::size_t b = 0; b < counts_.size(); ++b) {
            prefix_[b + 1] = prefix_[b] + static_cast<std::int64_t>(counts_[b]);
        }
        total_ = prefix_.back();
        flags_.assign(counts_.size(), 0);
    }

    std::int64_t total() const { return total_; }
    std::uint64_t count_in(std::int64_t bin) const {
        return counts_[static_cast<std::size_t>(bin)];
    }
    /// The number of values below the whole bin.
    std::int64_t below(std::int64_t bin) const {
        return prefix_[static_cast<std::size_t>(bin)];
    }
    bool refined(std::int64_t bin) const { return sub_counts_.count(bin) != 0; }
    bool pending() const { return pending_ != 0; }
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

    /// The cell of the stream that holds the 0-based rank `k`.
    struct RankCell {
        std::int64_t bin = 0;
        std::int64_t sub = -1;
        std::int64_t subsub = -1;
        std::int64_t at = 0;  ///< the rank's 0-based offset inside the cell
    };

    bool rank_cell(std::int64_t k, RankCell* cell) const {
        std::int64_t bin = 0;
        if (!bin_of_rank(k, &bin)) return false;
        std::int64_t rel = k - below(bin);
        cell->bin = bin;
        cell->sub = -1;
        cell->subsub = -1;
        cell->at = rel;
        // A bin collected whole (deduplicated above the cap) answers its ranks
        // whatever refinement it also has.
        if (cell_index_.count(key0(bin)) != 0) return true;
        const auto subs = sub_counts_.find(bin);
        if (subs == sub_counts_.end()) return true;
        const std::int64_t sub = sub_of_rank(subs->second, rel);
        rel -= counts_below(subs->second, sub);
        cell->sub = sub;
        cell->at = rel;
        const auto subs2 = subsub_counts_.find(level_key(bin, sub));
        if (subs2 == subsub_counts_.end()) return true;
        const std::int64_t subsub = sub_of_rank(subs2->second, rel);
        rel -= counts_below(subs2->second, subsub);
        cell->subsub = subsub;
        cell->at = rel;
        return true;
    }

    /// True when the rank's cell has been collected.
    bool exact(std::int64_t k) const {
        RankCell cell;
        return rank_cell(k, &cell) && collected(cell);
    }

    /// The exact value of the rank, or false when its cell is not collected.
    bool order_stat(std::int64_t k, double* logv, double* raw) const {
        RankCell cell;
        if (!rank_cell(k, &cell)) return false;
        const auto it = cell_index_.find(cell_key(cell));
        if (it == cell_index_.end()) return false;
        const auto& values = cells_[it->second];
        std::size_t at = static_cast<std::size_t>(cell.at);
        if (const auto* cum = cell_weights(cell)) {
            // A deduplicated cell: the distinct value whose run holds the rank.
            if (cell.at < 0 || cell.at >= static_cast<std::int64_t>(cum->back())) return false;
            at = static_cast<std::size_t>(
                std::upper_bound(cum->begin(), cum->end(),
                                 static_cast<std::uint64_t>(cell.at)) - cum->begin());
        } else if (cell.at < 0 || cell.at >= static_cast<std::int64_t>(values.size())) {
            return false;
        }
        *logv = values[at].first;
        *raw = values[at].second;
        return true;
    }

    /// Schedule the pass that makes the rank's exact value available: collect
    /// its cell, refining the bin (or the sub-bin) when its count is above the
    /// cap. Idempotent; a stream that cannot certify the rank sets failed().
    void request_rank(std::int64_t k) {
        RankCell cell;
        if (!rank_cell(k, &cell)) {
            fail_ = true;
            return;
        }
        if (collected(cell)) return;
        if (cell.subsub >= 0) {
            // The deepest level: a cell above the cap holds values that agree to
            // ~15 digits, mostly the same value repeated (coordinates on a coarse
            // grid): collect it as distinct values with counts.
            request_cell(cell, subsub_count(cell.bin, cell.sub, cell.subsub) > collect_cap());
            return;
        }
        if (cell.sub >= 0) {
            if (sub_count(cell.bin, cell.sub) > collect_cap()) {
                request_subhist2(cell.bin, cell.sub);
                return;
            }
            request_cell(cell);
            return;
        }
        if (count_in(cell.bin) > collect_cap() && weighted_keys_.count(key0(cell.bin)) == 0) {
            request_subhist(cell.bin);
            return;
        }
        request_cell(cell);
    }

    /// Collect the whole bin (or, above the cap, its sub-histogram).
    void request_bin_for_later(std::int64_t bin) {
        if (bin < 0 || bin >= kHistogramBins) return;
        if (counts_[static_cast<std::size_t>(bin)] == 0) return;
        if (count_in(bin) > collect_cap() && weighted_keys_.count(key0(bin)) == 0) {
            request_subhist(bin);
            return;
        }
        RankCell cell;
        cell.bin = bin;
        request_cell(cell);
    }

    /// Collect every bin overlapping [lo, hi] (a bin of margin at each end).
    /// `refine` lets a bin above the cap be refined (a rank's use); the count
    /// uses cannot read a refined bin and fail instead.
    void request_range(double lo, double hi, bool refine) {
        if (!(lo < hi)) return;
        if (hi <= kLogLo || lo >= kLogHi) return;
        const std::int64_t first = histogram_bin(std::max(lo, kLogLo));
        const std::int64_t last = histogram_bin(std::min(hi, nextafter(kLogHi, kLogLo)));
        for (std::int64_t bin = std::max<std::int64_t>(0, first - 1);
             bin <= std::min<std::int64_t>(kHistogramBins - 1, last + 1); ++bin) {
            if (refine) {
                request_bin_for_later(bin);
            } else {
                RankCell cell;
                cell.bin = bin;
                request_cell(cell, count_in(bin) > collect_cap());
            }
        }
    }

    /// Ask for the values within [low, high] of an origin known to lie in
    /// [origin_lo, origin_hi] (the MAD candidates and their counting bins).
    void request_magnitude_window(double origin_lo, double origin_hi, double low,
                                  double high) {
        // The values within [low, high] of any origin in [origin_lo,
        // origin_hi]: an origin's negative side spans [origin - high,
        // origin - low], so the union over the origins is
        // [origin_lo - high, origin_hi - low] (and the positive side
        // [origin_lo + low, origin_hi + high]).
        request_range(origin_lo - high, origin_hi - low, /*refine=*/false);
        request_range(origin_lo + low, origin_hi + high, /*refine=*/false);
    }

    /// Collect the value's cell in the next pass (for a count that needs it).
    void request_at(double logv) {
        if (logv <= kLogLo || logv >= kLogHi) return;
        const std::int64_t bin = histogram_bin(logv);
        if (counts_[static_cast<std::size_t>(bin)] == 0) return;
        if (!refined(bin)) {
            request_bin_for_later(bin);
            return;
        }
        const std::int64_t sub = sub_of_value(bin, logv);
        if (sub_count(bin, sub) > collect_cap()) {
            if (!has_subsub(bin, sub)) {
                request_subhist2(bin, sub);
            } else {
                RankCell deep;
                deep.bin = bin;
                deep.sub = sub;
                deep.subsub = subsub_index(bin_log_lo(bin), bin_log_hi(bin), logv, sub);
                request_cell(deep, subsub_count(bin, sub, deep.subsub) > collect_cap());
            }
            return;
        }
        RankCell cell;
        cell.bin = bin;
        cell.sub = sub;
        request_cell(cell);
    }

    /// The collect sink of a pass: keep a value in the cell it belongs to, or
    /// count it into the sub-histogram.
    void offer(double logv, double raw) {
        const std::int64_t bin = histogram_bin(logv);
        const std::uint8_t f = flags_[static_cast<std::size_t>(bin)];
        if (f == 0) return;
        if (f & kFlagCollect) {
            add_collected(key0(bin), logv, raw);
            // A bin asked for whole and for its sub-histogram in one pass counts too.
            if (!(f & kFlagSub)) return;
        }
        const double lo = bin_log_lo(bin);
        const double hi = bin_log_hi(bin);
        const std::int64_t sub = sub_bin(logv, lo, hi);
        if (f & kFlagSub) ++sub_counts_.at(bin)[static_cast<std::size_t>(sub)];
        if (!(f & kFlagSubWork)) return;
        const std::int64_t k1 = level_key(bin, sub);
        const auto c1 = cell_flags1_.find(k1);
        const std::uint8_t sub_flags = c1 == cell_flags1_.end() ? 0 : c1->second;
        if (sub_flags & kFlagCollect) {
            add_collected(k1, logv, raw);
            return;
        }
        // A level-2 cell can be collected in a pass where the level-1 cell has
        // its counts already and nothing asks for them again.
        const std::int64_t ss = subsub_index(lo, hi, logv, sub);
        if (sub_flags & kFlagSub) {
            ++subsub_counts_.at(k1)[static_cast<std::size_t>(ss)];
        }
        const std::int64_t k2 = level2_key(bin, sub, ss);
        const auto c2 = cell_flags2_.find(k2);
        if (c2 != cell_flags2_.end()) add_collected(k2, logv, raw);
    }

    /// Sort what the pass collected and check it against the counts: the
    /// counting index and the collect sink select the same values by
    /// construction (the same `histogram_bin`/`sub_bin` calls).
    bool finish_pass() {
        for (auto& values : cells_) std::sort(values.begin(), values.end());
        for (const std::int64_t key : weighted_keys_) {
            // The run lengths of the distinct values the pass counted, in order.
            const auto it = cell_index_.find(key);
            if (it == cell_index_.end()) continue;
            const auto& counted = weighted_pass_[key];
            auto& cum = cell_cum_[key];
            cum.clear();
            std::uint64_t total = 0;
            for (const auto& value : cells_[it->second]) {
                std::uint64_t bits = 0;
                std::memcpy(&bits, &value.second, sizeof(bits));
                const auto c = counted.find(bits);
                total += c == counted.end() ? 0 : c->second;
                cum.push_back(total);
            }
            if (cum.empty()) cell_cum_.erase(key);
        }
        weighted_keys_.clear();
        weighted_pass_.clear();
        bool complete = !fail_;
        for (const auto& entry : cell_index_) {
            const std::int64_t key = entry.first;
            const auto weights = cell_cum_.find(key);
            const std::int64_t size = weights != cell_cum_.end()
                ? static_cast<std::int64_t>(weights->second.back())
                : static_cast<std::int64_t>(cells_[entry.second].size());
            if (key < kLevel1Base) {
                if (size != static_cast<std::int64_t>(counts_[static_cast<std::size_t>(key)]))
                    complete = false;
            } else if (key < kLevel2Base) {
                const std::int64_t bin = (key - kLevel1Base) >> 20;
                const std::int64_t sub = (key - kLevel1Base) & (kSubBins - 1);
                if (size != static_cast<std::int64_t>(sub_count(bin, sub))) complete = false;
            } else {
                const std::int64_t bin = (key - kLevel2Base) >> 40;
                const std::int64_t sub = ((key - kLevel2Base) >> 20) & (kSubBins - 1);
                const std::int64_t subsub = (key - kLevel2Base) & (kSubBins - 1);
                if (size != static_cast<std::int64_t>(subsub_count(bin, sub, subsub)))
                    complete = false;
            }
        }
        for (const auto& entry : sub_counts_) {
            std::uint64_t sum = 0;
            for (std::uint32_t c : entry.second) sum += c;
            if (sum != count_in(entry.first)) complete = false;
        }
        for (const auto& entry : subsub_counts_) {
            std::uint64_t sum = 0;
            for (std::uint32_t c : entry.second) sum += c;
            const std::int64_t bin = (entry.first - kLevel1Base) >> 20;
            const std::int64_t sub = entry.first & (kSubBins - 1);
            if (sum != sub_count(bin, sub)) complete = false;
        }
        std::fill(flags_.begin(), flags_.end(), 0);
        cell_flags1_.clear();
        cell_flags2_.clear();
        pending_ = 0;
        return complete;
    }

    /// The values collected for the bin (whole) — valid after finish_pass().
    bool collected(std::int64_t bin) const { return cell_index_.count(key0(bin)) != 0; }
    bool collected(const RankCell& cell) const {
        return cell_index_.count(cell_key(cell)) != 0;
    }

    /// True when the values collected for a bin are exactly the bin's values or
    /// one of its cells: used by count().
    const std::vector<std::pair<double, double>>& cell_values(const RankCell& cell) const {
        return cells_[cell_index_.at(cell_key(cell))];
    }

    /// The values with a log below `t` (strict) or at most `t` inside one
    /// collected bin. `cell` must be collected; `bin`'s or cell's values are
    /// sorted by (log, raw).
    std::int64_t count_below(const RankCell& cell, double t, bool strict) const {
        const auto& values = cell_values(cell);
        std::int64_t position = 0;
        if (strict) {
            position = static_cast<std::int64_t>(std::lower_bound(
                values.begin(), values.end(),
                std::make_pair(t, -std::numeric_limits<double>::infinity())) - values.begin());
        } else {
            position = static_cast<std::int64_t>(std::upper_bound(
                values.begin(), values.end(),
                std::make_pair(t, std::numeric_limits<double>::infinity())) - values.begin());
        }
        return weight_below(cell, position);
    }

    /// Values with a log below `t` (`strict`) or at most `t`; false when a bin
    /// the count needs is not collected (the want is scheduled).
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
        if (counts_[static_cast<std::size_t>(bin)] == 0) {
            *out = n;
            return true;
        }
        RankCell cell;
        cell.bin = bin;
        if (!refined(bin) || collected(bin)) {
            if (!collected(bin)) {
                request_bin_for_later(bin);
                return false;
            }
            n += count_below(cell, t, strict);
            *out = n;
            return true;
        }
        const double lo = bin_log_lo(bin);
        const double hi = bin_log_hi(bin);
        const std::int64_t sub = sub_bin(t, lo, hi);
        n += static_cast<std::int64_t>(counts_below(sub_counts_.at(bin), sub));
        cell.sub = sub;
        if (sub_count(bin, sub) == 0) {
            *out = n;
            return true;
        }
        if (!has_subsub(bin, sub)) {
            if (!collected(cell)) {
                request_cell(cell, sub_count(bin, sub) > collect_cap());
                return false;
            }
            n += count_below(cell, t, strict);
            *out = n;
            return true;
        }
        const auto& counts = subsub_counts_.at(level_key(bin, sub));
        const std::int64_t ss = subsub_index(lo, hi, t, sub);
        n += static_cast<std::int64_t>(counts_below(counts, ss));
        cell.subsub = ss;
        if (subsub_count(bin, sub, ss) == 0) {
            *out = n;
            return true;
        }
        if (!collected(cell)) {
            request_cell(cell, subsub_count(bin, sub, ss) > collect_cap());
            return false;
        }
        n += count_below(cell, t, strict);
        *out = n;
        return true;
    }

    bool count_lt(double t, std::int64_t* out) { return count(t, true, out); }
    bool count_le(double t, std::int64_t* out) { return count(t, false, out); }

    /// The exact number of values within a distance `t` of `origin` (the MAD's
    /// count): whole bins from the prefix, the two edge bins by bisection plus
    /// a check of the values within an ulp of the window's edges. An edge bin
    /// above the cap cannot be counted this way: failed() is set (the
    /// candidate window sits far from the stream's peak in practice).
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
        if (inner_last >= inner_first) {
            n += prefix_[static_cast<std::size_t>(inner_last) + 1] -
                 prefix_[static_cast<std::size_t>(inner_first)];
        }
        for (std::int64_t bin = first; bin <= last; ++bin) {
            if (bin >= inner_first && bin <= inner_last) continue;
            if (counts_[static_cast<std::size_t>(bin)] == 0) continue;
            RankCell cell;
            cell.bin = bin;
            if (!collected(bin)) {
                // A count cannot read a refined bin: collect the bin itself,
                // as distinct values when it is above the cap.
                request_cell(cell, count_in(bin) > collect_cap());
                return false;
            }
            n += edge_bin_count(cell, origin, t);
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
        for (const auto& entry : cell_index_) {
            for (const auto& value : cells_[entry.second]) {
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
    /// an origin that is known only to lie in [origin_lo, origin_hi] (see the
    /// refinement path's `magnitude_bracket`).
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
        std::int64_t high_ok = max_step;
        if (lower_at(high_ok) <= k) return false;
        std::int64_t a = 0, b = max_step;
        while (a < b) {
            const std::int64_t mid = a + (b - a) / 2;
            if (lower_at(mid) > k) b = mid; else a = mid + 1;
        }
        high_ok = a;
        *low = static_cast<double>(std::max<std::int64_t>(0, lo_step - 1)) * width;
        *high = static_cast<double>(high_ok + 1) * width;
        return *high >= *low;
    }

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
        if (inner_last >= inner_first) {
            *lower = prefix_[static_cast<std::size_t>(inner_last) + 1] -
                     prefix_[static_cast<std::size_t>(inner_first)];
        }
        *upper = prefix_[static_cast<std::size_t>(last) + 1] -
                 prefix_[static_cast<std::size_t>(first)];
    }

private:
    static constexpr std::int64_t kLevel1Base = std::int64_t{1} << 20;
    static constexpr std::int64_t kLevel2Base = std::int64_t{1} << 41;
    static constexpr std::uint8_t kFlagCollect = 1;
    static constexpr std::uint8_t kFlagSub = 2;
    /// The bin has work below the first level (a cell or a sub-histogram of a
    /// sub-bin): `offer` must look at the sub-bin even when the top-level byte
    /// asks for nothing.
    static constexpr std::uint8_t kFlagSubWork = 4;

    static std::int64_t key0(std::int64_t bin) { return bin; }
    static std::int64_t level_key(std::int64_t bin, std::int64_t sub) {
        return kLevel1Base + (bin << 20) + sub;
    }
    static std::int64_t level2_key(std::int64_t bin, std::int64_t sub, std::int64_t subsub) {
        return kLevel2Base + (bin << 40) + (sub << 20) + subsub;
    }
    static std::int64_t cell_key(const RankCell& cell) {
        if (cell.subsub >= 0) return level2_key(cell.bin, cell.sub, cell.subsub);
        if (cell.sub >= 0) return level_key(cell.bin, cell.sub);
        return key0(cell.bin);
    }

    std::int64_t sub_of_value(std::int64_t bin, double logv) const {
        return sub_bin(logv, bin_log_lo(bin), bin_log_hi(bin));
    }
    /// The level-1 position of a value as `sub_bin` computes it, in [0, N]: the
    /// exact `(v - lo) / (hi - lo) * N` of the counting pass (the subtraction
    /// is exact, both values are close).
    static double sub_position(double lo, double hi, double logv) {
        const double v = clamp_log(logv);
        if (!(v > lo)) return 0.0;
        if (!(v < hi)) return static_cast<double>(kSubBins);
        return (v - lo) / (hi - lo) * static_cast<double>(kSubBins);
    }
    /// The level-2 sub-bin of a value inside a level-1 sub-bin: the fractional
    /// part of the level-1 position, not the recomputed sub-bin edges. The
    /// edges `lo + (hi - lo) * k / N` differ from each other by a sub-bin width
    /// after a subtraction of two large negative logs, which can collapse a
    /// whole sub-histogram into one boundary sub-bin.
    static std::int64_t subsub_index(double lo, double hi, double logv, std::int64_t sub) {
        const double x = sub_position(lo, hi, logv);
        const double y = (x - static_cast<double>(sub)) * static_cast<double>(kSubBins);
        if (!(y > 0.0)) return 0;
        if (!(y < static_cast<double>(kSubBins))) return kSubBins - 1;
        return static_cast<std::int64_t>(y);
    }
    static std::int64_t sub_of_rank(const std::vector<std::uint32_t>& counts,
                                    std::int64_t rel) {
        std::int64_t below = 0;
        for (std::int64_t s = 0; s < kSubBins; ++s) {
            below += counts[static_cast<std::size_t>(s)];
            if (rel < below) return s;
        }
        return kSubBins - 1;
    }
    static std::int64_t counts_below(const std::vector<std::uint32_t>& counts,
                                     std::int64_t sub) {
        std::int64_t below = 0;
        for (std::int64_t s = 0; s < sub; ++s) below += counts[static_cast<std::size_t>(s)];
        return below;
    }

    std::uint64_t sub_count(std::int64_t bin, std::int64_t sub) const {
        const auto it = sub_counts_.find(bin);
        return it == sub_counts_.end() ? 0
                                       : it->second[static_cast<std::size_t>(sub)];
    }
    bool has_subsub(std::int64_t bin, std::int64_t sub) const {
        return subsub_counts_.count(level_key(bin, sub)) != 0;
    }
    std::uint64_t subsub_count(std::int64_t bin, std::int64_t sub,
                               std::int64_t subsub) const {
        const auto it = subsub_counts_.find(level_key(bin, sub));
        return it == subsub_counts_.end() ? 0
                                          : it->second[static_cast<std::size_t>(subsub)];
    }

    std::vector<std::pair<double, double>>& cell(std::int64_t key) {
        auto it = cell_index_.find(key);
        if (it == cell_index_.end()) {
            it = cell_index_.emplace(key, cells_.size()).first;
            cells_.emplace_back();
        }
        return cells_[it->second];
    }

    void request_cell(const RankCell& cell, bool dedupe = false) {
        if (collected(cell)) return;
        // An empty cell collects nothing and would be "wanted" again by every
        // pass: it answers without a pass (its count is known to be 0).
        if (cell.subsub >= 0) {
            if (subsub_count(cell.bin, cell.sub, cell.subsub) == 0) return;
        } else if (cell.sub >= 0) {
            if (sub_count(cell.bin, cell.sub) == 0) return;
        } else if (count_in(cell.bin) == 0) {
            return;
        }
        const std::int64_t key = cell_key(cell);
        if (dedupe) weighted_keys_.insert(key);
        if (cell.subsub >= 0) {
            const auto [it, fresh] = cell_flags2_.emplace(key, kFlagCollect);
            if (fresh) ++pending_;
            it->second |= kFlagCollect;
            flags_[static_cast<std::size_t>(cell.bin)] |= kFlagSubWork;
            return;
        }
        if (cell.sub >= 0) {
            const auto [it, fresh] = cell_flags1_.emplace(key, kFlagCollect);
            if (fresh) ++pending_;
            it->second |= kFlagCollect;
            flags_[static_cast<std::size_t>(cell.bin)] |= kFlagSubWork;
            return;
        }
        if (flags_[static_cast<std::size_t>(cell.bin)] == 0) ++pending_;
        flags_[static_cast<std::size_t>(cell.bin)] |= kFlagCollect;
    }

    void request_subhist(std::int64_t bin) {
        if (refined(bin)) return;
        if (flags_[static_cast<std::size_t>(bin)] & (kFlagCollect | kFlagSub)) return;
        if (refined_bins_ >= kRefineBinBudget) {
            fail_ = true;
            return;
        }
        sub_counts_.emplace(bin, std::vector<std::uint32_t>(static_cast<std::size_t>(kSubBins), 0));
        ++refined_bins_;
        flags_[static_cast<std::size_t>(bin)] |= kFlagSub;
        ++pending_;
    }

    void request_subhist2(std::int64_t bin, std::int64_t sub) {
        if (has_subsub(bin, sub)) return;
        const std::int64_t key = level_key(bin, sub);
        const auto it = cell_flags1_.find(key);
        if (it != cell_flags1_.end() && (it->second & kFlagSub)) return;
        if (refined_bins_ >= kRefineBinBudget) {
            fail_ = true;
            return;
        }
        subsub_counts_.emplace(key, std::vector<std::uint32_t>(static_cast<std::size_t>(kSubBins), 0));
        ++refined_bins_;
        cell_flags1_[key] |= kFlagSub;
        flags_[static_cast<std::size_t>(bin)] |= kFlagSubWork;
        ++pending_;
    }

    /// The values of one collected bin that the candidate rule accepts
    /// (`|log - origin| <= t`): a bisection, then the values within a few ulps
    /// of the window's edges, where the rounding of `origin +/- t` can move one
    /// across, are tested one by one.
    std::int64_t edge_bin_count(const RankCell& cell, double origin, double t) const {
        const auto& values = cell_values(cell);
        const auto* cum = cell_weights(cell);
        const auto weight = [&](std::size_t i) -> std::int64_t {
            if (cum == nullptr) return 1;
            return static_cast<std::int64_t>((*cum)[i] - (i == 0 ? 0 : (*cum)[i - 1]));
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
            if (!(std::abs(it->first - origin) <= t)) {
                n -= weight(static_cast<std::size_t>(it - values.begin()));
            }
        }
        for (auto it = upper; it != lower && it != upper - 8; --it) {
            const auto prev = std::prev(it);
            if (!(std::abs(prev->first - origin) <= t)) {
                n -= weight(static_cast<std::size_t>(prev - values.begin()));
            }
        }
        // Just outside: entries the rule accepts (again within an ulp only).
        for (auto it = lower; it != values.begin() && lower - it <= 8; --it) {
            if (std::abs(std::prev(it)->first - origin) <= t) {
                n += weight(static_cast<std::size_t>(std::prev(it) - values.begin()));
            } else {
                break;
            }
        }
        for (auto it = upper; it != values.end() && it - upper <= 8; ++it) {
            if (std::abs(it->first - origin) <= t) {
                n += weight(static_cast<std::size_t>(it - values.begin()));
            } else {
                break;
            }
        }
        return n;
    }

    /// The run lengths of a deduplicated cell (cumulative over its distinct
    /// values), or null for a cell that holds every value once.
    const std::vector<std::uint64_t>* cell_weights(const RankCell& cell) const {
        const auto it = cell_cum_.find(cell_key(cell));
        return it == cell_cum_.end() ? nullptr : &it->second;
    }

    /// The number of values (not distinct values) before position `position`
    /// of a collected cell.
    std::int64_t weight_below(const RankCell& cell, std::int64_t position) const {
        const auto* cum = cell_weights(cell);
        if (cum == nullptr) return position;
        return position <= 0 ? 0 : static_cast<std::int64_t>((*cum)[static_cast<std::size_t>(position) - 1]);
    }

    /// A collected value into its cell. A cell asked for as `dedupe` keeps
    /// one entry per distinct value and counts the repeats (a cell above the
    /// cap is mostly the same few values; more than the cap of distinct ones
    /// fails the stream instead).
    void add_collected(std::int64_t key, double logv, double raw) {
        if (weighted_keys_.empty() || weighted_keys_.count(key) == 0) {
            cell(key).emplace_back(logv, raw);
            return;
        }
        std::uint64_t bits = 0;
        std::memcpy(&bits, &raw, sizeof(bits));
        const auto inserted = weighted_pass_[key].try_emplace(bits, 0);
        ++inserted.first->second;
        if (!inserted.second) return;
        auto& values = cell(key);
        if (static_cast<std::int64_t>(values.size()) >= collect_cap()) {
            fail_ = true;
            return;
        }
        values.emplace_back(logv, raw);
    }

    std::vector<std::uint64_t> counts_;
    std::vector<std::int64_t> prefix_;
    std::int64_t total_ = 0;
    std::vector<std::uint8_t> flags_;
    std::int64_t pending_ = 0;
    bool fail_ = false;
    std::int64_t refined_bins_ = 0;
    std::unordered_map<std::int64_t, std::vector<std::uint32_t>> sub_counts_;
    std::unordered_map<std::int64_t, std::vector<std::uint32_t>> subsub_counts_;
    std::unordered_map<std::int64_t, std::uint8_t> cell_flags1_;
    std::unordered_map<std::int64_t, std::uint8_t> cell_flags2_;
    std::unordered_map<std::int64_t, std::size_t> cell_index_;
    std::vector<std::vector<std::pair<double, double>>> cells_;
    /// The cells collected as distinct values with counts: the cells to
    /// dedupe in the pass in flight, their counts by the value's bits, and the
    /// finished cells' cumulative run lengths.
    std::unordered_set<std::int64_t> weighted_keys_;
    std::unordered_map<std::int64_t, std::unordered_map<std::uint64_t, std::uint64_t>>
        weighted_pass_;
    std::unordered_map<std::int64_t, std::vector<std::uint64_t>> cell_cum_;
};

/// The number of values certainly below `t`: the bins whose whole range ends
/// at or before `t` (the counting index puts a value in bin b only when b is
/// the bin of its log, so a bin that ends before t holds none of the values at
/// or above t).
std::int64_t certainly_below(const StreamBins& bins, double t) {
    if (t <= kLogLo) return 0;
    if (t >= kLogHi) return bins.total();
    std::int64_t n = 0;
    std::int64_t bin = histogram_bin(t);
    while (bin > 0 && bin_log_hi(bin - 1) > t) --bin;
    for (std::int64_t b = 0; b < bin; ++b) n += static_cast<std::int64_t>(bins.count_in(b));
    return n;
}

/// The number of values that may be below `t`: every bin that starts before it.
std::int64_t possibly_below(const StreamBins& bins, double t) {
    if (t <= kLogLo) return 0;
    if (t >= kLogHi) return bins.total();
    std::int64_t bin = histogram_bin(t);
    while (bin + 1 < kHistogramBins && bin_log_lo(bin + 1) < t) ++bin;
    std::int64_t n = 0;
    for (std::int64_t b = 0; b <= bin; ++b) n += static_cast<std::int64_t>(bins.count_in(b));
    return n;
}

} // namespace

bool compute_chunk_quantiles_fast(const std::string& dir,
                                  const std::vector<ChunkPhase1Info>& chunks,
                                  double piece_factor, bool all_rows_core, ChunkQuantiles* out) {
    const auto t0 = clock_type::now();
    int passes = 0;
    out->normalization_factor = piece_factor;

    ValueStream distances;
    distances.dir = &dir;
    distances.chunks = &chunks;
    distances.piece_factor = piece_factor;
    distances.all_rows_core = all_rows_core;
    distances.kind = ValueKind::Distances;

    // ---------------------------------------------------------------- pass 1
    std::vector<std::uint64_t> distance_counts(kHistogramBins, 0);
    std::vector<std::uint64_t> length_counts(kHistogramBins, 0);
    std::int64_t n_distances = 0, n_edges = 0;
    walk_chunk_values(dir, chunks, piece_factor, all_rows_core,
        [&](double logv, double) {
            ++distance_counts[static_cast<std::size_t>(histogram_bin(logv))];
            ++n_distances;
        },
        [&](double logv, double) {
            ++length_counts[static_cast<std::size_t>(histogram_bin(logv))];
            ++n_edges;
        });
    ++passes;
    out->n_distances = n_distances;
    out->n_edges = n_edges;
    if (n_distances == 0) throw std::runtime_error("chunk fits: the piece has no molecule");
    if (n_edges == 0) throw std::runtime_error("chunk fits: the piece has no graph edge");

    StreamBins distance_bins;
    StreamBins length_bins;
    distance_bins.set_counts(std::move(distance_counts));
    length_bins.set_counts(std::move(length_counts));

    const QuantileInterpolation q10_ranks = quantile_interpolation(n_distances, 0.1);
    const QuantileInterpolation q90_ranks = quantile_interpolation(n_distances, 0.9);
    const QuantileInterpolation q30_ranks = quantile_interpolation(n_edges, 0.3);
    const QuantileInterpolation median_ranks = quantile_interpolation(n_edges, 0.5);
    const QuantileInterpolation mad_ranks = quantile_interpolation(n_edges, 0.5);
    constexpr double kMadScale = 2.0 * 1.4826;

    // The conservative plan that needs only the histogram: the median's bin
    // interval and the MAD's certified window from the counts. Registering
    // them before the first collect pass lets one pass serve the plain ranks
    // and the derived values; an oversized bin is refined in the same pass
    // instead of falling back. A stream whose whole range is one bin (all
    // values equal) cannot certify this bracket; its exact median, collected
    // by the first pass, gives a point interval that can.
    double median_bin_lo = 0.0, median_bin_hi = 0.0;
    const bool have_bin_bracket = length_bins.bin_bracket(
        median_ranks.lo, median_ranks.hi, &median_bin_lo, &median_bin_hi);

    // The interval the derived planning uses: the median's possible values.
    bool bracket_ready = false;
    double origin_lo = 0.0, origin_hi = 0.0;
    double mad_window_low = 0.0, mad_window_high = 0.0;
    auto plan_bracket = [&](double lo, double hi, double* low, double* high) {
        if (!length_bins.magnitude_bracket(lo, hi, mad_ranks.lo, low, high)) return false;
        // The MAD interpolates two order statistics; each needs its own
        // certified bracket (adjacent ranks can straddle a window's edge).
        if (mad_ranks.hi != mad_ranks.lo) {
            double hi_low = 0.0, hi_high = 0.0;
            if (!length_bins.magnitude_bracket(lo, hi, mad_ranks.hi, &hi_low, &hi_high))
                return false;
            *low = std::min(*low, hi_low);
            *high = std::max(*high, hi_high);
        }
        return true;
    };
    if (have_bin_bracket) {
        bracket_ready = plan_bracket(median_bin_lo, median_bin_hi, &mad_window_low,
                                     &mad_window_high);
        if (bracket_ready) {
            origin_lo = median_bin_lo;
            origin_hi = median_bin_hi;
        }
    }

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
    /// ranks, or false while one of them is not collected.
    auto value_of = [](StreamBins& bins, const QuantileInterpolation& ranks,
                       double* raw_out, double* log_out) {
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
        // The plain ranks: the cell of each order statistic, or the refinement
        // that the next pass needs to reach it.
        distance_bins.request_rank(q10_ranks.lo);
        if (q10_ranks.hi != q10_ranks.lo) distance_bins.request_rank(q10_ranks.hi);
        distance_bins.request_rank(q90_ranks.lo);
        if (q90_ranks.hi != q90_ranks.lo) distance_bins.request_rank(q90_ranks.hi);
        length_bins.request_rank(q30_ranks.lo);
        if (q30_ranks.hi != q30_ranks.lo) length_bins.request_rank(q30_ranks.hi);
        length_bins.request_rank(median_ranks.lo);
        if (median_ranks.hi != median_ranks.lo) length_bins.request_rank(median_ranks.hi);

        // The values the collected cells already give.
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
            length_bins.request_range(threshold_lo, threshold_hi, /*refine=*/false);
            const std::int64_t kept_rank_lo = certainly_below(length_bins, threshold_lo);
            const std::int64_t kept_rank_hi = possibly_below(length_bins, threshold_hi);
            if (kept_rank_lo > 0 && kept_rank_hi > 0) {
                const auto lo_ranks = quantile_interpolation(kept_rank_lo, 0.3);
                const auto hi_ranks = quantile_interpolation(kept_rank_hi, 0.3);
                std::int64_t lo_bin = 0, hi_bin = 0;
                if (length_bins.bin_of_rank(lo_ranks.lo, &lo_bin) &&
                    length_bins.bin_of_rank(hi_ranks.hi, &hi_bin)) {
                    const std::int64_t first =
                        std::max<std::int64_t>(0, std::min(lo_bin, hi_bin) - 1);
                    const std::int64_t last = std::min<std::int64_t>(
                        kHistogramBins - 1, std::max(lo_bin, hi_bin) + 1);
                    for (std::int64_t bin = first; bin <= last; ++bin) {
                        length_bins.request_bin_for_later(bin);
                    }
                }
            }
        }

        if (have_median && bracket_ready) {
            if (!have_mad) {
                double lo = 0.0, hi = 0.0;
                const bool ok_lo = length_bins.magnitude_stat(
                    median_log, mad_ranks.lo, mad_window_low, mad_window_high, &lo);
                const bool ok_hi = mad_ranks.hi == mad_ranks.lo ||
                    length_bins.magnitude_stat(median_log, mad_ranks.hi, mad_window_low,
                                               mad_window_high, &hi);
                if (ok_lo && ok_hi) {
                    mad_value = mad_ranks.lo == mad_ranks.hi
                        ? lo : lo * (1.0 - mad_ranks.frac) + hi * mad_ranks.frac;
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
                const auto kept_ranks = quantile_interpolation(n_kept, 0.3);
                length_bins.request_rank(kept_ranks.lo);
                if (kept_ranks.hi != kept_ranks.lo) length_bins.request_rank(kept_ranks.hi);
                double lo_raw = 0.0, lo_log = 0.0;
                if (length_bins.order_stat(kept_ranks.lo, &lo_log, &lo_raw)) {
                    if (kept_ranks.hi == kept_ranks.lo) {
                        min_edge_length = lo_raw;
                        have_min_edge = true;
                    } else {
                        double hi_raw = 0.0, hi_log = 0.0;
                        if (length_bins.order_stat(kept_ranks.hi, &hi_log, &hi_raw)) {
                            min_edge_length =
                                lo_raw * (1.0 - kept_ranks.frac) + hi_raw * kept_ranks.frac;
                            have_min_edge = true;
                        }
                    }
                }
            }
        }
    };

    // Up to three collect passes after the histogram: the first collects the
    // planned bins (or sub-histograms), the second the cells of refined bins,
    // and the third only a pathological leftover (a cell that the previous
    // planning could not know). The bound is four passes up to 2^31 values.
    // Values repeated above the collect cap chain one more step each (the
    // median, then the MAD that needs its bin, then the threshold and the kept
    // rank): up to six passes, then the narrowing path.
    for (int round = 0; round < 6; ++round) {
        plan();
        if (distance_bins.failed() || length_bins.failed()) return false;
        if (!distance_bins.pending() && !length_bins.pending()) break;
        walk_chunk_values(dir, chunks, piece_factor, all_rows_core,
            [&](double logv, double v) { distance_bins.offer(logv, v); },
            [&](double logv, double v) { length_bins.offer(logv, v); });
        ++passes;
        if (!distance_bins.finish_pass() || !length_bins.finish_pass()) return false;
    }
    plan();
    if (distance_bins.failed() || length_bins.failed()) return false;
    if (!have_q10 || !have_q90 || !have_q30 || !have_median || !have_mad ||
        !have_kept || !have_min_edge) {
        return false;
    }

    out->q10 = q10;
    out->q90 = q90;
    out->noise_min_edge_length = noise_min_edge_length;
    out->long_edge_threshold_log = threshold;
    out->n_kept_edges = n_kept;
    out->min_edge_length = min_edge_length;
    out->passes = passes;
    out->seconds = seconds_since(t0);
    return true;
}

ChunkQuantiles compute_chunk_quantiles_refined_for_tests(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks, double piece_factor,
    bool all_rows_core) {
    return compute_chunk_quantiles_refined(dir, chunks, piece_factor, all_rows_core);
}

/// The quantiles of a piece: the fast path (three passes) when it can certify
/// every value, the refinement path otherwise.
ChunkQuantiles compute_chunk_quantiles_of_edges(const std::string& dir,
                                                const std::vector<ChunkPhase1Info>& chunks,
                                                double piece_factor, bool all_rows_core) {
    ChunkQuantiles out;
    if (compute_chunk_quantiles_fast(dir, chunks, piece_factor, all_rows_core, &out)) return out;
    return compute_chunk_quantiles_refined(dir, chunks, piece_factor, all_rows_core);
}

ChunkQuantiles compute_chunk_quantiles(const std::string& dir,
                                       const std::vector<ChunkPhase1Info>& chunks,
                                       double piece_factor, bool all_rows_core) {
    ChunkQuantiles out = compute_chunk_quantiles_of_edges(dir, chunks, piece_factor, all_rows_core);
    out.clustering_long_edge_threshold_log = out.long_edge_threshold_log;
    out.clustering_min_edge_length = out.min_edge_length;
    // A chunk with duplicate points segments on its second adjacency; the
    // monolith records the graph thresholds on that one (XCUT-1). The noise
    // quantiles and the thresholds of a fit on `.nbr` stay with the first.
    std::vector<ChunkPhase1Info> second = chunks;
    bool any = false;
    for (auto& info : second) {
        info.clustering_graph = has_mrf_graph(dir, info.chunk_id);
        any = any || info.clustering_graph;
    }
    if (any) {
        const ChunkQuantiles g = compute_chunk_quantiles_of_edges(dir, second, piece_factor,
                                                                  all_rows_core);
        out.clustering_long_edge_threshold_log = g.long_edge_threshold_log;
        out.clustering_min_edge_length = g.min_edge_length;
        out.n_kept_edges = g.n_kept_edges;
        out.passes += g.passes;
        out.seconds += g.seconds;
    }
    return out;
}

ChunkComponentFit fit_chunk_component(const std::string& dir, int component,
                                      const ChunkFitOptions& options) {
    ChunkStore store(dir);
    ChunkComponentFit out;
    out.component = component;
    out.shared = options.shared;
    const PieceInputs inputs = piece_inputs(store, component);
    const std::vector<int> ids = component_chunks(store, component);

    ChunkFitOptions opts = options;
    if (opts.nn_id <= 0) {
        opts.nn_id = std::max(static_cast<int>(inputs.gene_names.size()) / 10, 10);
    }

    // ------------------------------------------------------------- phase 1
    const auto t1 = clock_type::now();
    std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(dir, ids, opts.nn_id);
    out.phase1_seconds = seconds_since(t1);
    if (opts.log) {
        for (const auto& info : phase1) {
            spdlog::info("Chunk {} of piece {} ({} of {}): {} molecules ({} core, {} halo), "
                         "{} edges ({} counted), normalisation factor {:.6g}, {:.1f} s "
                         "(prepare {:.1f}, confidence graph {:.1f}, graph recomputation {:.1f}, "
                         "{} jittered).",
                         info.chunk_id, component, info.local_id, static_cast<int>(phase1.size()),
                         format_count(info.rows), format_count(info.core_rows),
                         format_count(info.rows - info.core_rows), format_count(info.edges),
                         format_count(info.counted_edges), info.normalization_factor,
                         info.seconds, info.prepare_seconds, info.confidence_adjacency_seconds,
                         info.graph_adjacency_seconds, info.jittered_points);
        }
    }

    // The exact distances of the isolated core molecules whose neighbourhood
    // reaches beyond their chunk's halo (several chunks, shared fit).
    if (options.shared && phase1.size() > 1) {
        const auto tf = clock_type::now();
        std::int64_t largest = 0;
        for (const auto& info : phase1) largest = std::max(largest, info.rows);
        const MemoryStage far_stage("far distances", component, 0, largest);
        out.far_distances = exact_far_distances(dir, phase1, opts.nn_id, store.meta().halo_um);
        out.far_seconds = seconds_since(tf);
        if (out.far_distances > 0) {
            // The patches rewrote `.nbr` distances: a noise cache written by
            // an earlier attempt would hold the unpatched ones.
            for (const auto& info : phase1) remove_if_exists(chunk_noise_cache_path(dir, info.chunk_id));
        }
        if (opts.log && out.far_distances > 0) {
            spdlog::info("Piece {}: {} core molecule(s) have a neighbourhood beyond their chunk's "
                         "halo; their k-th neighbour distances were recomputed over the piece "
                         "({:.1f} s).", component, format_count(out.far_distances),
                         out.far_seconds);
        }
    }

    std::int64_t n_core = 0;
    for (const auto& info : phase1) n_core += info.core_rows;
    out.n_molecules = n_core;
    const std::vector<std::int64_t> prior_counts = sum_prior_counts(phase1);
    const int piece_cells = opts.n_cells_init > 0
        ? opts.n_cells_init
        : piece_n_cells_init(n_core, prior_counts, opts.min_molecules_per_cell);
    out.n_cells_init = piece_cells;

    // The piece-wide stages walk the chunks one at a time: the memory trace
    // labels them with the largest chunk.
    std::int64_t largest_rows = 0;
    for (const auto& info : phase1) largest_rows = std::max(largest_rows, info.rows);
    std::optional<MemoryStage> stage;

    if (options.shared) {
        // -------------------------------------------------- the piece's fits
        const double piece_factor = piece_normalization_factor(phase1);
        const auto t2 = clock_type::now();
        stage.emplace("quantiles", component, 0, largest_rows);
        out.quantiles = compute_chunk_quantiles(dir, phase1, piece_factor,
                                                /*all_rows_core=*/false);
        stage.reset();
        out.quantiles_seconds = seconds_since(t2);
        if (opts.log) log_quantiles(out.quantiles);

        std::vector<std::int64_t> sizes;
        sizes.reserve(phase1.size());
        for (const auto& info : phase1) sizes.push_back(info.rows);
        const std::int64_t probs_bytes = noise_probability_bytes(sizes);
        // The graphs and distances, cached once next to the phase-1 files.
        bool cache_written = false;
        for (const auto& info : phase1) {
            const double ratio = piece_factor / info.normalization_factor;
            cache_written |= ensure_noise_fit_cache(
                dir, info, out.quantiles.noise_min_edge_length * ratio, inputs.has_prior,
                opts.prior_confidence);
        }
        std::vector<std::int64_t> chunk_cache_bytes;
        std::vector<std::int64_t> chunk_cache_stream;
        chunk_cache_bytes.reserve(phase1.size());
        chunk_cache_stream.reserve(phase1.size());
        std::int64_t cache_bytes = 0;
        for (const auto& info : phase1) {
            NoiseFitCacheHeader header;
            if (!read_noise_fit_cache_header(chunk_noise_cache_path(dir, info.chunk_id), &header))
                throw std::runtime_error("chunk fits: cannot read the noise graph cache of chunk " +
                                         std::to_string(info.chunk_id));
            chunk_cache_bytes.push_back(
                noise_fit_cache_resident_bytes(header, inputs.has_prior));
            chunk_cache_stream.push_back(header.file_bytes);
            cache_bytes += header.file_bytes;
        }
        // The fill rule of chunks.h: the posteriors first, then whole chunks'
        // caches, within what the limit leaves after one streamed chunk.
        std::vector<std::int64_t> noise_probability_chunk_bytes;
        noise_probability_chunk_bytes.reserve(sizes.size());
        for (std::int64_t rows : sizes)
            noise_probability_chunk_bytes.push_back(rows * static_cast<std::int64_t>(sizeof(std::uint16_t)));
        const ChunkEmLoopResidency residency = em_residency(
            "EM streamed chunk (noise)", opts.memory_limit_bytes, largest_rows,
            noise_probability_chunk_bytes, chunk_cache_bytes, chunk_cache_stream,
            opts.probabilities_in_memory, opts.noise_graphs_in_memory, opts.memory_reserve_bytes);
        const bool in_memory = residency.probabilities_in_memory;
        const bool graphs_in_memory = residency.resident_chunks == static_cast<int>(phase1.size());
        out.probabilities_in_memory = in_memory;
        out.noise_graphs_in_memory = graphs_in_memory;
        out.noise_em_budget_bytes = residency.budget_bytes;
        out.noise_resident_chunks = residency.resident_chunks;
        out.noise_resident_probability_chunks = residency.resident_probability_chunks;
        out.noise_resident_bytes = residency.resident_bytes;
        if (opts.log) {
            spdlog::info("Noise fit of piece {}: {} chunk(s), {} of graph and distances{} ({}), "
                         "{} of probabilities, kept {}.",
                         component, static_cast<int>(phase1.size()),
                         format_bytes(static_cast<double>(cache_bytes)),
                         cache_written ? " written once" : " reused",
                         graphs_in_memory ? "in memory" : "in files",
                         format_bytes(static_cast<double>(probs_bytes)),
                         in_memory ? "in memory" : "in files");
            if (residency.planned) {
                spdlog::info("Noise fit: posteriors in memory for {} of {} chunk(s) ({}), caches "
                             "resident for {} of {} ({}); {} read per iteration; budget {} "
                             "(limit - 0.5 GiB - one streamed chunk {}).",
                             residency.resident_probability_chunks,
                             static_cast<int>(phase1.size()),
                             format_bytes(static_cast<double>(residency.resident_probability_bytes)),
                             residency.resident_chunks, static_cast<int>(phase1.size()),
                             format_bytes(static_cast<double>(residency.resident_bytes -
                                 residency.resident_probability_bytes)),
                             format_bytes(static_cast<double>(residency.streamed_read_bytes)),
                             format_bytes(static_cast<double>(residency.budget_bytes)),
                             format_bytes(static_cast<double>(residency.streamed_bytes)));
            }
        }

        std::vector<ChunkFitChunk> chunks =
            shared_chunks(phase1, n_core, piece_cells, NoiseParams{});
        const auto t3 = clock_type::now();
        stage.emplace(in_memory ? "noise fit (probabilities in memory)" : "noise fit",
                      component, 0, largest_rows);
        BlockNoiseFitResult fit;
        if (use_wide_molecule_ids(phase1.front().rows)) {
            fit = fit_shared_blocks<WideMoleculeIndex>(dir, phase1, out.quantiles, piece_factor,
                                                       residency, opts, opts.prior_confidence,
                                                       inputs.has_prior, &chunks);
        } else {
            fit = fit_shared_blocks<NarrowMoleculeIndex>(dir, phase1, out.quantiles, piece_factor,
                                                         residency, opts, opts.prior_confidence,
                                                         inputs.has_prior, &chunks);
        }
        out.noise_bytes_per_iteration = fit.bytes_per_iteration;
        out.noise_bytes_read = fit.bytes_read;
        out.noise_bytes_written = fit.bytes_written;
        out.fit_seconds = seconds_since(t3);
        stage.reset();
        out.params = piece_global_params(inputs, opts, n_core, piece_cells, fit.params,
                                        out.quantiles);
        out.chunks = std::move(chunks);
        for (auto& chunk : out.chunks) chunk.noise = fit.params;
        const auto tc = clock_type::now();
        stage.emplace("confidence", component, 0, largest_rows);
        for (const auto& chunk : out.chunks) {
            write_chunk_confidence(dir, chunk.chunk_id, chunk.noise, inputs.has_prior,
                                   opts.prior_confidence);
            if (opts.cluster_method == ClusterMethod::Mrf && opts.n_clusters > 1) {
                write_mrf_input(dir, chunk.chunk_id);
            }
            if (!opts.keep_probabilities) {
                remove_if_exists(chunk_probabilities_path(dir, chunk.chunk_id));
            }
        }
        out.fit_seconds += seconds_since(tc);
        stage.reset();
        // Several chunks start from the monolith's initial cells: the piece's
        // selection, each chunk the centres among its rows. One chunk selects
        // them itself, exactly as the monolith does.
        if (phase1.size() > 1 && piece_cells > 1) {
            const auto tcen = clock_type::now();
            const MemoryStage centre_stage("initial cells", component, 0, largest_rows);
            const std::map<int, int> per_chunk = write_piece_centres(
                dir, component, phase1, piece_cells, &out.centre_candidates);
            for (auto& chunk : out.chunks) {
                const auto it = per_chunk.find(chunk.chunk_id);
                // A chunk without a centre (no confident molecule) starts
                // from one cell of its own.
                if (it != per_chunk.end()) chunk.n_cells_init = std::max(it->second, 1);
            }
            out.centres = std::min<std::int64_t>(piece_cells, out.centre_candidates);
            out.centres_seconds = seconds_since(tcen);
            if (opts.log) {
                spdlog::info("Initial cells of piece {}: the monolith's {} centres among {} "
                             "molecules with confidence >= {}; {:.1f} s.", component,
                             format_count(out.centres), format_count(out.centre_candidates),
                             kCentreConfidence, out.centres_seconds);
            }
        } else {
            remove_if_exists(chunk_component_centres_path(dir, component));
        }
        if (opts.cluster_method == ClusterMethod::Mrf && opts.n_clusters > 1) {
            const auto tp = clock_type::now();
            const MemoryStage mrf_stage("mrf fit", component, 0, largest_rows);
            ProfileFitResult profile;
            if (use_wide_molecule_ids(phase1.front().rows)) {
                profile = fit_profile_chunks<WideMoleculeIndex>(
                    dir, phase1, out.quantiles, inputs.gene_names, opts, /*all_rows_core=*/false);
            } else {
                profile = fit_profile_chunks<NarrowMoleculeIndex>(
                    dir, phase1, out.quantiles, inputs.gene_names, opts, /*all_rows_core=*/false);
            }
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
            for (auto& chunk : out.chunks) chunk.profile_iterations = profile.iterations;
            if (!profile.trajectory.empty()) {
                out.params.cluster_profiles = ProfileTrajectory{
                    inputs.gene_names, std::move(profile.trajectory)};
            }
        }
        if (opts.ncv) {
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
                const MemoryStage ncv_stage("ncv fit", component, 0, largest_rows);
                ncv = fit_chunk_ncv_model(dir, component, phase1, inputs.gene_names, ncv_opts);
            }
            out.ncv_seconds = ncv.seconds;
            out.ncv_anchor_seconds = ncv.anchors_seconds;
            out.ncv_basis_seconds = ncv.basis_seconds;
            out.ncv_colour_seconds = ncv.colour_seconds;
            out.ncv_anchors = ncv.n_anchors;
            out.ncv_candidates = ncv.n_candidates;
            if (ncv.usable && ncv.model.fast) {
                // The fast colours' calibration over the chunks' graphs: its own
                // stage, because it holds the rows and the graph of one chunk at
                // a time on top of the fit's blocks.
                {
                    const MemoryStage cal_stage("ncv calibration", component, 0, largest_rows);
                    ncv.calibration_seconds =
                        calibrate_chunk_ncv_fast(dir, component, phase1, ncv_opts, ncv.model);
                }
                ncv.seconds += ncv.calibration_seconds;
                out.ncv_seconds += ncv.calibration_seconds;
                ncv.usable = ncv.model.usable();
            }
            out.ncv_fitted = ncv.usable;
            if (ncv.usable) out.params.ncv = std::move(ncv.model);
        }
        out.params_path = chunk_component_params_path(dir, component);
        write_piece_params(out.params_path, out.params);
        if (opts.log) {
            log_noise("Noise model of piece " + std::to_string(component) + ":",
                      fit.params, fit.n_iters);
            spdlog::info("Piece {}: {} molecules in {} chunk(s), n_cells_init={} "
                         "({} prior label(s)), {} MRF profile step(s), parameters written to '{}'.",
                         component, format_count(n_core), static_cast<int>(phase1.size()),
                         piece_cells,
                         prior_counts.size() > 1 ? static_cast<int>(prior_counts.size()) - 1 : 0,
                         out.params.cluster_profiles ? out.params.cluster_profiles->steps.size() : 0,
                         out.params_path);
        }
    } else {
        // --------------------------------------------------- each chunk alone
        out.chunks.reserve(phase1.size());
        double quantile_seconds = 0.0;
        double fit_seconds = 0.0;
        for (const auto& info : phase1) {
            const double chunk_factor = piece_normalization_factor({info});
            const auto t2 = clock_type::now();
            const ChunkQuantiles quantiles =
                compute_chunk_quantiles(dir, {info}, chunk_factor, /*all_rows_core=*/true);
            quantile_seconds += seconds_since(t2);
            if (opts.log) log_quantiles(quantiles);
            const std::vector<std::int64_t> chunk_prior =
                chunk_prior_counts_all(dir, info.chunk_id);
            const int cells = opts.n_cells_init > 0
                ? opts.n_cells_init
                : piece_n_cells_init(info.rows, chunk_prior, opts.min_molecules_per_cell);
            std::vector<std::int64_t> sizes{info.rows};
            const bool cache_written = ensure_noise_fit_cache(
                dir, info, quantiles.noise_min_edge_length, inputs.has_prior,
                opts.prior_confidence);
            std::int64_t cache_bytes = 0;
            NoiseFitCacheHeader noise_header;
            if (!read_noise_fit_cache_header(chunk_noise_cache_path(dir, info.chunk_id),
                                             &noise_header))
                throw std::runtime_error(
                    "chunk fits: cannot read the noise graph cache of chunk " +
                    std::to_string(info.chunk_id));
            cache_bytes = noise_header.file_bytes;
            const ChunkEmLoopResidency noise_residency = em_residency(
                "EM streamed chunk (noise)", opts.memory_limit_bytes, info.rows,
                {noise_probability_bytes(sizes)},
                {noise_fit_cache_resident_bytes(noise_header, inputs.has_prior)}, {cache_bytes},
                opts.probabilities_in_memory, opts.noise_graphs_in_memory,
                opts.memory_reserve_bytes);
            const bool graphs_in_memory = noise_residency.resident_chunks == 1;
            const bool in_memory = noise_residency.probabilities_in_memory;
            out.probabilities_in_memory = in_memory;
            out.noise_graphs_in_memory = graphs_in_memory;
            out.noise_em_budget_bytes = noise_residency.budget_bytes;
            out.noise_resident_chunks += noise_residency.resident_chunks;
            out.noise_resident_probability_chunks += noise_residency.resident_probability_chunks;
            out.noise_resident_bytes += noise_residency.resident_bytes;
            if (opts.log) {
                spdlog::info("Noise fit of chunk {}: {} of graph and distances{} ({}), {} of "
                             "probabilities, kept {}.",
                             info.chunk_id, format_bytes(static_cast<double>(cache_bytes)),
                             cache_written ? " written once" : " reused",
                             graphs_in_memory ? "in memory" : "in files",
                             format_bytes(static_cast<double>(noise_probability_bytes(sizes))),
                             in_memory ? "in memory" : "in files");
            }

            ChunkFitChunk chunk;
            chunk.chunk_id = info.chunk_id;
            chunk.component = info.component;
            chunk.local_id = info.local_id;
            chunk.rows = info.rows;
            chunk.core_rows = info.core_rows;
            chunk.edges = info.edges;
            chunk.n_cells_init = cells;
            chunk.normalization_factor = info.normalization_factor;
            const auto t3 = clock_type::now();
            BlockNoiseFitResult fit;
            if (use_wide_molecule_ids(info.rows)) {
                fit = fit_independent_block<WideMoleculeIndex>(
                    dir, info, quantiles, noise_residency, opts, opts.prior_confidence,
                    inputs.has_prior, &chunk);
            } else {
                fit = fit_independent_block<NarrowMoleculeIndex>(
                    dir, info, quantiles, noise_residency, opts, opts.prior_confidence,
                    inputs.has_prior, &chunk);
            }
            out.noise_bytes_per_iteration += fit.bytes_per_iteration;
            out.noise_bytes_read += fit.bytes_read;
            out.noise_bytes_written += fit.bytes_written;
            fit_seconds += seconds_since(t3);
            chunk.noise = fit.params;
            GlobalParams params =
                piece_global_params(inputs, opts, info.rows, cells, fit.params, quantiles);
            const auto tc = clock_type::now();
            write_chunk_confidence(dir, info.chunk_id, chunk.noise, inputs.has_prior,
                                   opts.prior_confidence);
            if (opts.cluster_method == ClusterMethod::Mrf && opts.n_clusters > 1) {
                write_mrf_input(dir, info.chunk_id);
            }
            if (!opts.keep_probabilities) {
                remove_if_exists(chunk_probabilities_path(dir, info.chunk_id));
            }
            fit_seconds += seconds_since(tc);
            if (opts.cluster_method == ClusterMethod::Mrf && opts.n_clusters > 1) {
                const auto tp = clock_type::now();
                ProfileFitResult profile;
                if (use_wide_molecule_ids(info.rows)) {
                    profile = fit_profile_chunks<WideMoleculeIndex>(
                        dir, {info}, quantiles, inputs.gene_names, opts, /*all_rows_core=*/true);
                } else {
                    profile = fit_profile_chunks<NarrowMoleculeIndex>(
                        dir, {info}, quantiles, inputs.gene_names, opts, /*all_rows_core=*/true);
                }
                out.profile_seconds += seconds_since(tp);
                out.profile_iterations += profile.iterations;
                out.profile_probabilities_in_memory = profile.probabilities_in_memory;
                out.profile_graphs_in_memory = profile.graphs_in_memory;
                out.profile_em_budget_bytes = profile.em_budget_bytes;
                out.profile_resident_chunks += profile.resident_chunks;
                out.profile_resident_probability_chunks += profile.resident_probability_chunks;
                out.profile_resident_bytes += profile.resident_bytes;
                out.profile_bytes_per_iteration += profile.bytes_per_iteration;
                out.profile_bytes_read += profile.bytes_read;
                out.profile_bytes_written += profile.bytes_written;
                if (out.profile_max_diffs.empty()) {
                    out.profile_max_diffs = profile.max_diffs;
                    out.profile_change_fracs = profile.change_fracs;
                    out.profile_above_tol_fracs = profile.above_tol_fracs;
                    out.profile_stop_tolerance = profile.tolerance;
                    out.profile_stop_window = profile.stop_window;
                    out.profile_converged = profile.converged;
                    out.profile_stop_iteration = profile.iterations_run;
                    out.profile_stopped_at_max_iters = profile.stopped_at_max_iters;
                    out.profile_final = std::move(profile.final_exprs);
                }
                chunk.profile_iterations = profile.iterations;
                if (!profile.trajectory.empty()) {
                    params.cluster_profiles = ProfileTrajectory{
                        inputs.gene_names, std::move(profile.trajectory)};
                }
            }
            if (opts.ncv) {
                ChunkNcvOptions ncv_opts;
                ncv_opts.fast = opts.ncv_fast;
                ncv_opts.spatial_k = opts.ncv_spatial_k;
                ncv_opts.min_molecules_per_cell = opts.min_molecules_per_cell;
                ncv_opts.basis_sample_size = opts.ncv_basis_sample_size;
                ncv_opts.sample_size = opts.ncv_sample_size;
                ncv_opts.graph_k = opts.ncv_graph_k;
                ncv_opts.n_components = opts.ncv_n_components;
                ncv_opts.graph = params.graph ? &*params.graph : nullptr;
                ncv_opts.log = opts.log;
                ChunkNcvFitResult ncv = fit_chunk_ncv_model(dir, component, {info},
                                                           inputs.gene_names, ncv_opts);
                out.ncv_seconds += ncv.seconds;
                out.ncv_anchor_seconds += ncv.anchors_seconds;
                out.ncv_basis_seconds += ncv.basis_seconds;
                out.ncv_colour_seconds += ncv.colour_seconds;
                out.ncv_anchors += ncv.n_anchors;
                out.ncv_candidates += ncv.n_candidates;
                if (ncv.usable && ncv.model.fast) {
                    const MemoryStage cal_stage("ncv calibration", component, info.chunk_id,
                                                info.rows);
                    ncv.calibration_seconds =
                        calibrate_chunk_ncv_fast(dir, component, {info}, ncv_opts, ncv.model);
                    ncv.seconds += ncv.calibration_seconds;
                    out.ncv_seconds += ncv.calibration_seconds;
                    ncv.usable = ncv.model.usable();
                }
                out.ncv_fitted = out.ncv_fitted || ncv.usable;
                if (ncv.usable) params.ncv = std::move(ncv.model);
            }
            write_piece_params(chunk_params_path(dir, info.chunk_id), params);
            if (opts.log) {
                log_noise("Noise model of chunk " + std::to_string(info.chunk_id) + ":",
                          fit.params, fit.n_iters);
                spdlog::info("Chunk {}: {} molecules, n_cells_init={}, {} MRF profile step(s), "
                             "parameters written to '{}'.", info.chunk_id,
                             format_count(info.rows), cells,
                             params.cluster_profiles ? params.cluster_profiles->steps.size() : 0,
                             chunk_params_path(dir, info.chunk_id));
            }
            out.chunks.push_back(std::move(chunk));
        }
        out.quantiles_seconds = quantile_seconds;
        out.fit_seconds = fit_seconds;
    }

    return out;
}

void remove_chunk_fit_files(const std::string& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        const std::string ext = entry.path().extension().string();
        const bool chunk_file = name.rfind("chunk-", 0) == 0 &&
            (ext == ".nbr" || ext == ".probs" || ext == ".conf" || ext == ".mrf" || ext == ".mgraph" ||
             ext == ".mrfg" || ext == ".nzg" || ext == ".mrfprobs" || ext == ".labels");
        const bool chunk_params = name.rfind("chunk-", 0) == 0 &&
            (name.find(".params.") != std::string::npos);
        const bool piece_params = name.rfind("global-params-", 0) == 0;
        const bool piece_centres = name.rfind("centres-", 0) == 0 && ext == ".bin";
        const bool centre_keys = name.rfind("chunk-", 0) == 0 && ext == ".centre-keys";
        if (chunk_file || chunk_params || piece_params || piece_centres || centre_keys)
            fs::remove(entry.path(), ec);
    }
    remove_if_exists((fs::path(dir) / "fits.json").string());
}

void write_chunk_fits_json(const std::string& dir, const std::vector<ChunkComponentFit>& fits) {
    nlohmann::ordered_json pieces = nlohmann::ordered_json::array();
    for (const auto& fit : fits) {
        nlohmann::ordered_json chunks = nlohmann::ordered_json::array();
        for (const auto& chunk : fit.chunks) {
            chunks.push_back({
                {"id", chunk.chunk_id},
                {"local_id", chunk.local_id},
                {"core_molecules", chunk.core_rows},
                {"halo_molecules", chunk.rows - chunk.core_rows},
                {"n_cells_init", chunk.n_cells_init},
                {"iterations", chunk.iterations},
                {"profile_iterations", chunk.profile_iterations},
                {"normalization_factor", chunk.normalization_factor},
                {"noise", {
                    {"signal_mu", chunk.noise.signal_mu},
                    {"signal_sigma", chunk.noise.signal_sigma},
                    {"noise_mu", chunk.noise.noise_mu},
                    {"noise_sigma", chunk.noise.noise_sigma},
                    {"signal_count", chunk.noise.signal_count},
                    {"molecule_count", chunk.noise.molecule_count},
                }},
            });
        }
        nlohmann::ordered_json noise = nullptr;
        if (fit.params.noise) {
            noise = {
                {"signal_mu", fit.params.noise->signal_mu},
                {"signal_sigma", fit.params.noise->signal_sigma},
                {"noise_mu", fit.params.noise->noise_mu},
                {"noise_sigma", fit.params.noise->noise_sigma},
                {"signal_count", fit.params.noise->signal_count},
                {"molecule_count", fit.params.noise->molecule_count},
                {"q10", fit.params.noise->q10},
                {"q90", fit.params.noise->q90},
            };
        }
        nlohmann::ordered_json graph = nullptr;
        if (fit.params.graph) {
            graph = {
                {"long_edge_threshold_log", fit.params.graph->long_edge_threshold_log},
                {"min_edge_length", fit.params.graph->min_edge_length},
                {"normalization_factor", fit.params.graph->normalization_factor},
            };
        }
        pieces.push_back({
            {"component", fit.component},
            {"shared_parameters", fit.shared},
            {"probabilities_in_memory", fit.probabilities_in_memory},
            {"noise_graphs_in_memory", fit.noise_graphs_in_memory},
            {"noise_em_budget_bytes", fit.noise_em_budget_bytes},
            {"noise_resident_chunks", fit.noise_resident_chunks},
            {"noise_resident_probability_chunks", fit.noise_resident_probability_chunks},
            {"noise_resident_bytes", fit.noise_resident_bytes},
            {"noise_bytes_per_iteration", fit.noise_bytes_per_iteration},
            {"noise_bytes_read", fit.noise_bytes_read},
            {"noise_bytes_written", fit.noise_bytes_written},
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
        {"pieces", pieces},
    };
    write_text_file_atomically((fs::path(dir) / "fits.json").string(), j.dump(2) + "\n");
}

} // namespace baysor
