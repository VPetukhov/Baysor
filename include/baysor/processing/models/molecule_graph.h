#pragma once

// Compact molecule graph.
//
// The graph is a function of the sorted, unique edge list: every row holds its
// neighbours in the canonical order (larger neighbours ascending, then smaller
// ones ascending), and a row is stored as one 16-bit entry word per neighbour.
// The low bit of an entry word says that the edge weight is exactly 1.0; the
// other 15 bits are the signed neighbour delta (neighbour - row index) and
// -16384 escapes to an int64 delta in the four following words.
//
// A weight slot exists once per undirected edge, in the row of the smaller
// molecule. A short row is [entry words][back-offset words]: one back-offset q
// follows the entries for every smaller neighbour whose weight has a slot, and
// the weight is weights[first slot of the row - q]. A long row stores the
// back-offset after its entry, and 65535 escapes to a uint64 offset in the
// four following words.
//
// The fits' caches hold the compact form in its *weight-index* form: the slot
// array holds a 32-bit index into the chunk's weight table instead of the
// double, so a slot costs 4 B instead of 8 and the chunk's distinct weights
// are stored once (see `MoleculeGraph::weight_index_bytes()` and
// `GraphImageArrays`). The values a reader sees are the table's doubles, so
// every sum keeps its bits.
//
// Rows are grouped in blocks of 16. A block record holds the word and weight
// bases of the block, then per row the number of words, the number of entries
// (with a long-row flag) and the number of weight slots. Weights different from
// 1.0 are appended row by row; slot 0 holds 1.0, so a unit weight has no slot.
// Small graphs (or graphs whose rows do not fit the byte counts) use 32-bit
// counts in a 208-byte record instead of the 64-byte one.
//
// AdjList is the plain form and the reference: MoleculeGraph owns one, or
// views a caller's list, when it is not compact.

#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/utils/general.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace baysor {

namespace detail {

/// One byte per row that promotes itself to 32 bits when a count outgrows the
/// byte. The builder's six counters therefore cost 6 B/molecule on ordinary
/// graphs (the rows of a 3D kNN or 2D Delaunay graph are far below 255).
class RowCounter {
public:
    explicit RowCounter(std::int64_t n) : bytes_(static_cast<std::size_t>(n), 0) {}

    bool wide() const { return !words_.empty(); }
    std::uint64_t get(std::int64_t i) const {
        return wide() ? words_[static_cast<std::size_t>(i)]
                      : bytes_[static_cast<std::size_t>(i)];
    }
    void set(std::int64_t i, std::uint64_t v) {
        if (wide()) {
            if (v > std::numeric_limits<std::uint32_t>::max())
                throw std::length_error("MoleculeGraph: per-row count does not fit 32 bits");
            words_[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(v);
        } else if (v <= 255) {
            bytes_[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(v);
        } else {
            promote();
            set(i, v);
        }
    }
    void inc(std::int64_t i, std::uint64_t by = 1) {
        if (__builtin_expect(!wide(), 1)) {
            const std::uint64_t next = bytes_[static_cast<std::size_t>(i)] + by;
            if (__builtin_expect(next <= 255, 1)) {
                bytes_[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(next);
                return;
            }
            promote();
            words_[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(next);
            return;
        }
        const std::uint64_t next = words_[static_cast<std::size_t>(i)] + by;
        if (__builtin_expect(next <= std::numeric_limits<std::uint32_t>::max(), 1)) {
            words_[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(next);
            return;
        }
        throw std::length_error("MoleculeGraph: per-row count does not fit 32 bits");
    }
    void promote() {
        if (wide()) return;
        words_.assign(bytes_.begin(), bytes_.end());
        std::vector<std::uint8_t>().swap(bytes_);
    }
    void reset() {
        if (wide()) std::fill(words_.begin(), words_.end(), 0u);
        else std::fill(bytes_.begin(), bytes_.end(), std::uint8_t{0});
    }

private:
    std::vector<std::uint8_t> bytes_;
    std::vector<std::uint32_t> words_;
};

} // namespace detail

/// The fixed header of a `MoleculeGraph::serialize()` image: the magic, the
/// format version, the form (0 compact, 1 plain), the compact form's record
/// width, the plain form's index width, the counts and the three array sizes.
/// `MoleculeGraph::image_header()` validates it and fills the byte range of
/// every array inside the image, so a scratch cache can read each array
/// straight into its final vector.
inline constexpr std::size_t kGraphImageHeaderBytes = 96;
inline constexpr char kGraphImageMagic[8] = {'B', 'M', 'G', 'R', 'I', 'M', 'G', '\0'};
inline constexpr std::int32_t kGraphImageVersion = 1;

struct GraphImageHeader {
    std::int32_t version = 0;
    std::int32_t kind = 0;         ///< 0: the compact form, 1: the plain form
    std::int32_t wide = 0;         ///< compact: 32-bit count records
    std::int32_t index_bytes = 0;  ///< plain: width of a neighbour index
    std::int64_t n = 0;
    std::int64_t nnz = 0;
    std::int64_t max_degree = 0;
    std::uint64_t first = 0;   ///< records (compact) or indptr bytes (plain)
    std::uint64_t second = 0;  ///< words (compact) or indices (plain)
    std::uint64_t third = 0;   ///< weight slots (compact) or weights (plain)
    std::size_t records_offset = kGraphImageHeaderBytes;  ///< the first array
    std::size_t records_bytes = 0;
    std::size_t words_offset = 0;
    std::size_t words_bytes = 0;
    std::size_t weights_offset = 0;
    std::size_t weights_bytes = 0;
    std::size_t total_bytes = 0;  ///< the fixed header plus the body
};

/// The compact form's arrays, as a graph image stores them. A scratch cache
/// reads its image's sections straight into these vectors (no intermediate
/// blob) and hands them to `MoleculeGraph::deserialize(GraphImageArrays&&)`,
/// which adopts them without a copy. Before the next read,
/// `MoleculeGraph::take_image_arrays()` moves them back out, so a fit that
/// streams the same chunk every iteration reads into the same buffers.
struct GraphImageArrays {
    std::int64_t n = 0;
    std::int64_t nnz = 0;
    std::int64_t max_degree = 0;
    bool wide_counts = false;
    std::vector<std::uint8_t> records;
    std::vector<std::uint16_t> words;
    std::vector<double> weights;
    /// The weight-index form: when `weight_index_bytes` is not 0 the slot
    /// array is `weight_indices` (one 32-bit index per slot) into
    /// `weight_table` (index 0 is 1.0), and `weights` stays empty.
    std::int32_t weight_index_bytes = 0;
    std::vector<std::uint32_t> weight_indices;
    std::vector<double> weight_table;
};

template<class IdxT = NarrowMoleculeIndex>
class MoleculeGraph {
public:
    static_assert(std::is_integral<IdxT>::value && std::is_signed<IdxT>::value,
                  "IdxT must be a signed integer type");

    struct Cursor {
        std::uint64_t word = 0;
        std::uint64_t slot = 0;
    };

    MoleculeGraph() = default;

    /// Plain form, owning the list.
    MoleculeGraph(AdjList<IdxT> list) : plain_(std::move(list)) {}

    /// Plain form, not owning: for the AdjList overloads of the readers.
    static MoleculeGraph view(const AdjList<IdxT>& list) {
        MoleculeGraph g;
        g.plain_view_ = &list;
        return g;
    }

    /// Build from an undirected edge list (src < dst, sorted by (src, dst),
    /// no duplicates). `weight_of(i)` is the weight of edge i; it is called
    /// once per pass and must be pure. Falls back to the plain form when the
    /// compact form would not be smaller.
    template<class WeightOf>
    static MoleculeGraph from_sorted_edges(const IdxT* src, const IdxT* dst,
                                           const WeightOf& weight_of,
                                           std::int64_t n_edges, std::int64_t n_verts) {
        check_edge_list<IdxT>(src, dst, &weight_of, n_edges, n_verts,
                              "MoleculeGraph::from_sorted_edges");
        if (n_verts == 0) return plain_from_edges(src, dst, weight_of, n_edges, n_verts);

        detail::RowCounter up(n_verts), low(n_verts), slots(n_verts);
        detail::RowCounter far(n_verts), far_src(n_verts);

        IdxT prev_s = 0, prev_d = 0;
        for (std::int64_t e = 0; e < n_edges; ++e) {
            const std::int64_t s = src[e];
            const std::int64_t d = dst[e];
            if (s < 0 || d < 0 || d >= n_verts)
                throw std::invalid_argument("MoleculeGraph::from_sorted_edges: edge endpoint out of range");
            if (s >= d)
                throw std::invalid_argument("MoleculeGraph::from_sorted_edges: edges must have src < dst");
            if (e > 0 && !(prev_s < src[e] || (prev_s == src[e] && prev_d < dst[e])))
                throw std::invalid_argument("MoleculeGraph::from_sorted_edges: edges must be sorted and unique");
            prev_s = src[e];
            prev_d = dst[e];

            const bool unit = weight_of(e) == 1.0;
            up.inc(s);
            low.inc(d);
            if (!unit) slots.inc(s);
            if (d - s > kDeltaMax) {
                far.inc(s);
                far.inc(d);
                far_src.inc(s);
            }
        }

        std::int64_t total_slots = 0;
        for (std::int64_t i = 0; i < n_verts; ++i)
            total_slots = checked_add_i64(total_slots, static_cast<std::int64_t>(slots.get(i)),
                                          "slots");

        // Slot starts are needed twice: to find a back-offset and to count
        // the escaped ones. The graph's weight vector is large enough to hold
        // one uint64 prefix per row in every real graph, so it doubles as that
        // scratch until the words are written. Small all-unit graphs use a
        // separate vector instead.
        MoleculeGraph g;
        const bool prefix_in_weights = n_verts <= total_slots + 2;
        std::vector<std::uint64_t> slot_prefix;
        if (prefix_in_weights) {
            g.weights_.assign(static_cast<std::size_t>(total_slots + 2), 0.0);
        } else {
            slot_prefix.resize(static_cast<std::size_t>(n_verts));
        }
        std::uint64_t slot_acc = 1;   // slot 0 holds 1.0
        for (std::int64_t i = 0; i < n_verts; ++i) {
            if (prefix_in_weights) {
                std::memcpy(&g.weights_[static_cast<std::size_t>(i)], &slot_acc,
                            sizeof(slot_acc));
            } else {
                slot_prefix[static_cast<std::size_t>(i)] = slot_acc;
            }
            slot_acc += slots.get(i);
        }
        auto prefix_at = [&](std::int64_t i) -> std::uint64_t {
            if (prefix_in_weights) {
                std::uint64_t v = 0;
                std::memcpy(&v, &g.weights_[static_cast<std::size_t>(i)], sizeof(v));
                return v;
            }
            return slot_prefix[static_cast<std::size_t>(i)];
        };

        // Second pass: count the words of every row and mark the rows whose
        // back-offset needs the uint64 escape. A non-unit edge contributes one
        // slot to row s and one back-offset word to row d.
        detail::RowCounter words(n_verts);
        std::int64_t cur_src = -1;
        std::uint64_t src_start = 0, src_slot = 0;
        for (std::int64_t e = 0; e < n_edges; ++e) {
            const std::int64_t s = src[e];
            const std::int64_t d = dst[e];
            if (s != cur_src) {
                cur_src = s;
                src_start = prefix_at(s);
                src_slot = 0;
            }
            const bool unit = weight_of(e) == 1.0;
            const bool esc = d - s > kDeltaMax;
            const std::uint64_t entry_words = esc ? 5 : 1;
            words.inc(s, entry_words);
            std::uint64_t lower_words = entry_words;
            if (!unit) {
                const std::uint64_t q = prefix_at(d) - (src_start + src_slot);
                ++src_slot;
                ++lower_words;
                if (q >= kQEsc) {
                    lower_words += 4;
                    far.inc(d);
                }
            }
            words.inc(d, lower_words);
        }

        bool wide_counts = force_wide_indices();
        std::int64_t max_degree = 0;
        for (std::int64_t i = 0; i < n_verts; ++i) {
            const std::uint64_t entries = up.get(i) + low.get(i);
            const std::uint64_t row_words = words.get(i);
            const std::uint64_t row_slots = slots.get(i);
            max_degree = std::max<std::int64_t>(max_degree, static_cast<std::int64_t>(entries));
            if (entries > 127 || row_words > 255 || row_slots > 255)
                wide_counts = true;
        }
        if (wide_counts) {
            up.promote(); low.promote(); slots.promote();
            far.promote(); far_src.promote(); words.promote();
        }

        std::int64_t n_blocks = (n_verts + kBlockRows - 1) / kBlockRows;
        const std::int64_t record_size = wide_counts ? kWideRecordSize : kByteRecordSize;
        std::int64_t total_words = 0;
        for (std::int64_t i = 0; i < n_verts; ++i)
            total_words = checked_add_i64(total_words, static_cast<std::int64_t>(words.get(i)),
                                          "words");

        // Plain size of the same graph, so that a graph that is not smaller
        // (molecules not in spatial order, a handful of huge rows) stays the
        // reference layout.
        const std::int64_t nnz = csr_directed_edges(n_edges);
        const std::int64_t plain_bytes =
            checked_mul_i64(static_cast<std::int64_t>(sizeof(std::int64_t)),
                            n_verts + 1, "plain offsets") +
            checked_mul_i64(static_cast<std::int64_t>(sizeof(IdxT) + sizeof(double)),
                            nnz, "plain entries");
        const std::int64_t compact_bytes =
            checked_mul_i64(record_size, n_blocks, "records") +
            checked_mul_i64(static_cast<std::int64_t>(2), total_words + 8, "words") +
            checked_mul_i64(static_cast<std::int64_t>(sizeof(double)), total_slots + 2, "weights");
        if (compact_bytes >= plain_bytes)
            return plain_from_edges(src, dst, weight_of, n_edges, n_verts);

        g.n_ = n_verts;
        g.nnz_ = nnz;
        g.max_degree_ = max_degree;
        g.wide_counts_ = wide_counts;
        g.records_.assign(static_cast<std::size_t>(checked_mul_i64(n_blocks, record_size, "records")), 0);
        g.words_.assign(static_cast<std::size_t>(total_words + 8), 0);
        if (!prefix_in_weights)
            g.weights_.assign(static_cast<std::size_t>(total_slots + 2), 0.0);

        std::uint64_t word_pos = 0, slot_pos = 1;
        for (std::int64_t i = 0; i < n_verts; ++i) {
            const std::int64_t block = i >> kBlockShift;
            std::uint8_t* rec = g.record(block);
            if ((i & kBlockMask) == 0) {
                store_u64(rec, 0, word_pos);
                store_u64(rec, 8, slot_pos);
            }
            const std::uint64_t entries = up.get(i) + low.get(i);
            const std::uint64_t row_words = words.get(i);
            const std::uint64_t row_slots = slots.get(i);
            const bool long_row = far.get(i) > 0 || entries > 127;
            g.store_count(rec, static_cast<unsigned>(i & kBlockMask), 0, row_words);
            g.store_count(rec, static_cast<unsigned>(i & kBlockMask), 1,
                          entries | (long_row ? g.long_flag() : 0));
            g.store_count(rec, static_cast<unsigned>(i & kBlockMask), 2, row_slots);
            word_pos += row_words;
            slot_pos += row_slots;
        }

        // Third pass, words. The larger-neighbour part of a row is written
        // while its src is current; the smaller-neighbour part is appended in
        // source order. Short rows put all entries first and all back-offsets
        // after them; long rows interleave the back-offset with its entry.
        low.reset();
        words.reset();
        for (std::int64_t i = 0; i < n_verts; ++i)
            far.set(i, up.get(i) + 4 * far_src.get(i));
        cur_src = -1;
        Cursor cs;
        std::uint64_t src_word = 0;
        src_start = 0;
        src_slot = 0;
        for (std::int64_t e = 0; e < n_edges; ++e) {
            const std::int64_t s = src[e];
            const std::int64_t d = dst[e];
            if (s != cur_src) {
                cur_src = s;
                cs = g.cursor(s);
                src_word = 0;
                src_start = prefix_at(s);
                src_slot = 0;
            }
            const bool unit = weight_of(e) == 1.0;
            const bool esc = d - s > kDeltaMax;
            const std::uint64_t entry_words = esc ? 5 : 1;
            g.write_entry(cs.word + src_word, d - s, unit);
            src_word += entry_words;

            std::uint64_t q = 0;
            if (!unit) {
                q = prefix_at(d) - (src_start + src_slot);
                ++src_slot;
            }

            const Cursor cd = g.cursor(d);
            if (g.row_is_long(d)) {
                std::uint64_t pos = far.get(d);
                g.write_entry(cd.word + pos, s - d, unit);
                pos += entry_words;
                if (!unit) pos += encode_back_offset(g.words_.data() + cd.word + pos, q);
                far.set(d, pos);
            } else {
                const std::uint64_t entries = g.entry_count_raw(d);
                const std::uint64_t pos = up.get(d) + low.get(d);
                g.write_entry(cd.word + pos, s - d, unit);
                low.inc(d);
                // A short row has no escaped back-offset: one word each.
                if (!unit)
                    words.inc(d, encode_back_offset(
                                     g.words_.data() + cd.word + entries + words.get(d), q));
            }
        }

        // Fourth pass, weights: one double per non-unit edge, at the slot of
        // its smaller end. The prefix scratch is no longer needed.
        std::fill(g.weights_.begin(), g.weights_.end(), 0.0);
        g.weights_[0] = 1.0;
        cur_src = -1;
        std::int64_t scanned = 0;
        std::uint64_t wstart = 1;   // slot 0 holds 1.0
        src_slot = 0;
        for (std::int64_t e = 0; e < n_edges; ++e) {
            const std::int64_t s = src[e];
            if (s != cur_src) {
                for (; scanned < s; ++scanned) wstart += slots.get(scanned);
                cur_src = s;
                src_slot = 0;
            }
            const double w = weight_of(e);
            if (!(w == 1.0))
                g.weights_[static_cast<std::size_t>(wstart + src_slot++)] = w;
        }
        return g;
    }

    static MoleculeGraph from_sorted_edges_with_distances(
        const IdxT* src, const IdxT* dst, const double* edge_dists,
        double min_edge_length, std::int64_t n_edges, std::int64_t n_verts) {
        check_edge_list<IdxT>(src, dst, edge_dists, n_edges, n_verts,
                              "MoleculeGraph::from_sorted_edges");
        auto weight_of = [edge_dists, min_edge_length](std::int64_t i) {
            return edge_weight_from_length(edge_dists[i], min_edge_length);
        };
        return from_sorted_edges(src, dst, weight_of, n_edges, n_verts);
    }

    bool is_compact() const { return compact(); }

    /// The plain list of a plain-form graph (the tests and the fallback).
    const AdjList<IdxT>& plain_list() const {
        if (compact()) throw std::logic_error("MoleculeGraph::plain_list: the graph is compact");
        return const_plain();
    }

    std::int64_t n_molecules() const {
        return compact() ? n_ : const_plain().n_molecules();
    }
    std::int64_t nnz() const {
        return compact() ? nnz_ : const_plain().nnz();
    }
    std::int64_t max_degree() const {
        return compact() ? max_degree_ : max_plain_degree();
    }
    std::int64_t neighbor_count(std::int64_t i) const {
        if (!compact()) return const_plain().neighbor_count(i);
        return static_cast<std::int64_t>(entry_count_raw(i));
    }

    Cursor cursor(std::int64_t i) const {
        Cursor c;
        if (!compact()) return c;
        const std::int64_t block = i >> kBlockShift;
        const std::uint8_t* rec = record(block);
        c.word = load_u64(rec, 0);
        c.slot = load_u64(rec, 8);
        const unsigned row = static_cast<unsigned>(i & kBlockMask);
        if (wide_counts_) {
            c.word += prefix_counts(rec + 16, row);
            c.slot += prefix_counts(rec + 16 + 128, row);
        } else {
            c.word += prefix_bytes(rec + 16, row);
            c.slot += prefix_bytes(rec + 48, row);
        }
        return c;
    }

    void advance(Cursor& c, std::int64_t i) const {
        if (!compact()) return;
        c.word += count_at(i, 0);
        c.slot += count_at(i, 2);
    }

    template<class F>
    void for_each_neighbor(std::int64_t i, const Cursor& c, F&& f) const {
        if (!compact()) {
            const std::int64_t n = const_plain().neighbor_count(i);
            const IdxT* ids = const_plain().neighbor_ids(i);
            const double* w = const_plain().neighbor_weights(i);
            for (std::int64_t k = 0; k < n; ++k) f(ids[k], w[k]);
            return;
        }
        const std::uint64_t raw = entry_count_raw(i);
        if (row_is_long(i)) {
            for_each_neighbor_slow(i, c, f);
            return;
        }
        if (weight_index_bytes_ != 0) {
            for_each_neighbor_indexed(i, c, static_cast<unsigned>(raw), f);
            return;
        }
        const unsigned n = static_cast<unsigned>(raw);
        const std::uint16_t* p = words_.data() + c.word;
        const std::uint16_t* const pq = p + n;
        const double* const wall = weights_.data();
        std::uint64_t slot = c.slot;
        std::uint64_t q_index = 0;
        for (unsigned k = 0; k < n; ++k) {
            const std::int64_t v = static_cast<std::int16_t>(p[k]);
            const std::int64_t d = v >> 1;
            const std::uint64_t has_slot = (static_cast<std::uint64_t>(v) ^ 1u) & 1u;
            const std::uint64_t lower = static_cast<std::uint64_t>(d >> 63);
            const std::uint64_t q = pq[q_index];
            const std::uint64_t idx =
                (((c.slot - q) & lower) | (slot & ~lower)) & (0 - has_slot);
            q_index += has_slot & lower;
            slot += has_slot & ~lower;
            f(static_cast<IdxT>(i + d), wall[idx]);
        }
    }

    /// The short row's hot loop in the weight-index form: the same entry
    /// words and back-offsets as the double form, with the slot resolved
    /// through the chunk's table.
    template<class F>
    void for_each_neighbor_indexed(std::int64_t i, const Cursor& c, unsigned n, F&& f) const {
        const std::uint16_t* p = words_.data() + c.word;
        const std::uint16_t* const pq = p + n;
        const std::uint32_t* const indices = weight_indices_.data();
        const double* const table = weight_table_.data();
        std::uint64_t slot = c.slot;
        std::uint64_t q_index = 0;
        for (unsigned k = 0; k < n; ++k) {
            const std::int64_t v = static_cast<std::int16_t>(p[k]);
            const std::int64_t d = v >> 1;
            const std::uint64_t has_slot = (static_cast<std::uint64_t>(v) ^ 1u) & 1u;
            const std::uint64_t lower = static_cast<std::uint64_t>(d >> 63);
            const std::uint64_t q = pq[q_index];
            const std::uint64_t idx =
                (((c.slot - q) & lower) | (slot & ~lower)) & (0 - has_slot);
            q_index += has_slot & lower;
            slot += has_slot & ~lower;
            f(static_cast<IdxT>(i + d), table[indices[idx]]);
        }
    }

    template<class F>
    void for_each_neighbor_id(std::int64_t i, const Cursor& c, F&& f) const {
        if (!compact()) {
            const std::int64_t n = const_plain().neighbor_count(i);
            const IdxT* ids = const_plain().neighbor_ids(i);
            for (std::int64_t k = 0; k < n; ++k) f(ids[k]);
            return;
        }
        if (row_is_long(i)) {
            for_each_neighbor_id_slow(i, c, f);
            return;
        }
        const unsigned n = static_cast<unsigned>(entry_count_raw(i));
        const std::uint16_t* p = words_.data() + c.word;
        for (unsigned k = 0; k < n; ++k) {
            f(static_cast<IdxT>(i + (static_cast<std::int16_t>(p[k]) >> 1)));
        }
    }

    AdjList<IdxT> to_adj_list() const {
        if (!compact()) return const_plain();
        AdjList<IdxT> out;
        out.indptr.resize(static_cast<std::size_t>(n_ + 1));
        out.indices.reserve(static_cast<std::size_t>(nnz()));
        out.weights.reserve(static_cast<std::size_t>(nnz()));
        Cursor c = n_ > 0 ? cursor(0) : Cursor{};
        for (std::int64_t i = 0; i < n_; ++i) {
            out.indptr[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(out.indices.size());
            for_each_neighbor(i, c, [&](IdxT nb, double w) {
                out.indices.push_back(nb);
                out.weights.push_back(w);
            });
            advance(c, i);
        }
        out.indptr[static_cast<std::size_t>(n_)] = static_cast<std::int64_t>(out.indices.size());
        return out;
    }

    /// The weight-index form of the slots: 0 when a slot holds the double
    /// itself (the builder's form), else 4 (the width of a slot's `uint32`
    /// index into `weight_table()`).
    std::int32_t weight_index_bytes() const { return weight_index_bytes_; }
    /// The chunk's weight table in the weight-index form: index 0 is 1.0, the
    /// rest are the chunk's distinct non-unit weights. Empty in the double
    /// form.
    const std::vector<double>& weight_table() const { return weight_table_; }
    /// The slot array in the weight-index form (empty otherwise).
    const std::vector<std::uint32_t>& weight_indices() const { return weight_indices_; }

    /// The weight a slot resolves to: the double itself, or the table entry
    /// its index names.
    double slot_weight(std::uint64_t slot) const {
        if (weight_index_bytes_ == 0)
            return slot < weights_.size() ? weights_[static_cast<std::size_t>(slot)] : 1.0;
        const std::uint32_t index = weight_indices_[static_cast<std::size_t>(slot)];
        if (index >= weight_table_.size())
            throw std::runtime_error("MoleculeGraph: a weight slot names no table entry");
        return weight_table_[static_cast<std::size_t>(index)];
    }

    std::size_t memory_bytes() const {
        if (!compact()) {
            const AdjList<IdxT>& a = const_plain();
            return a.indptr.capacity() * sizeof(typename AdjList<IdxT>::Offset) +
                   a.indices.capacity() * sizeof(IdxT) +
                   a.weights.capacity() * sizeof(double);
        }
        return records_.capacity() + words_.capacity() * sizeof(std::uint16_t) +
               weights_.capacity() * sizeof(double) +
               weight_indices_.capacity() * sizeof(std::uint32_t) +
               weight_table_.capacity() * sizeof(double);
    }

    /// True when the builder chose the 32-bit count record (tests and logs).
    bool wide_counts() const { return compact() && wide_counts_; }

    /// The graph's byte image, for a scratch cache: a fixed header followed
    /// by the arrays of the form the builder chose (the compact form's
    /// records/words/weights, or the plain form's indptr/indices/weights).
    /// `deserialize()` copies them back, so reloading a cached graph is a read
    /// instead of the builder (which visits every edge three times and
    /// dominates a per-iteration reload). `image_header()` and
    /// `deserialize(GraphImageArrays&&)` let a cache read the arrays directly
    /// into their final vectors instead.
    std::vector<char> serialize() const {
        std::vector<char> out(kGraphImageHeaderBytes, '\0');
        std::memcpy(out.data(), kGraphImageMagic, sizeof(kGraphImageMagic));
        std::size_t off = sizeof(kGraphImageMagic);
        auto put = [&](const void* p, std::size_t n) {
            std::memcpy(out.data() + off, p, n);
            off += n;
        };
        const std::int32_t version = kGraphImageVersion;
        put(&version, sizeof(version));
        const std::int32_t kind = compact() ? 0 : 1;
        put(&kind, sizeof(kind));
        const std::int32_t wide = (compact() && wide_counts_) ? 1 : 0;
        // A compact image's index_bytes names the weight slot's width (0: the
        // slot holds the double itself); the plain form's, its neighbour ids'.
        const std::int32_t index_bytes =
            compact() ? weight_index_bytes_ : static_cast<std::int32_t>(sizeof(IdxT));
        put(&wide, sizeof(wide));
        put(&index_bytes, sizeof(index_bytes));
        const std::int64_t n = compact() ? n_ : const_plain().n_molecules();
        const std::int64_t nnz = compact() ? nnz_ : const_plain().nnz();
        const std::int64_t max_degree = compact() ? max_degree_ : max_plain_degree();
        put(&n, sizeof(n));
        put(&nnz, sizeof(nnz));
        put(&max_degree, sizeof(max_degree));
        std::uint64_t first = 0, second = 0, third = 0;
        if (compact()) {
            first = records_.size();
            second = words_.size();
            third = weight_index_bytes_ == 0 ? weights_.size() : weight_indices_.size();
        } else {
            first = const_plain().indptr.size() * sizeof(typename AdjList<IdxT>::Offset);
            second = const_plain().indices.size();
            third = const_plain().weights.size();
        }
        put(&first, sizeof(first));
        put(&second, sizeof(second));
        put(&third, sizeof(third));
        const std::size_t at = out.size();
        auto append = [&](const void* p, std::size_t n) {
            out.insert(out.end(), static_cast<const char*>(p),
                       static_cast<const char*>(p) + n);
        };
        if (compact()) {
            append(records_.data(), records_.size());
            append(words_.data(), words_.size() * sizeof(std::uint16_t));
            append(weight_index_bytes_ == 0 ? static_cast<const void*>(weights_.data())
                                            : static_cast<const void*>(weight_indices_.data()),
                   weight_index_bytes_ == 0
                       ? weights_.size() * sizeof(double)
                       : weight_indices_.size() * sizeof(std::uint32_t));
        } else {
            append(const_plain().indptr.data(), static_cast<std::size_t>(first));
            append(const_plain().indices.data(), second * sizeof(IdxT));
            append(const_plain().weights.data(), third * sizeof(double));
        }
        (void)at;
        return out;
    }

    /// Parse a `serialize()` image's fixed header (`bytes` holds at least
    /// kGraphImageHeaderBytes) and the byte ranges of its arrays. Throws
    /// std::runtime_error on a malformed or foreign header, and on a plain
    /// image of another index width.
    static GraphImageHeader image_header(const void* bytes, std::size_t size);

    /// The graph of a `serialize()` image (a byte-for-byte reload). Throws
    /// std::runtime_error on a malformed image or one of another index width.
    static MoleculeGraph deserialize(const std::vector<char>& image) {
        const GraphImageHeader h = image_header(image.data(), image.size());
        if (image.size() != h.total_bytes)
            throw std::runtime_error("MoleculeGraph: a graph image of inconsistent sizes");
        if (h.kind == 1) {
            if (h.n == 0 && h.first == 0 && h.second == 0 && h.third == 0)
                return MoleculeGraph();
            MoleculeGraph g;
            g.plain_.indptr.resize(static_cast<std::size_t>(
                h.first / sizeof(typename AdjList<IdxT>::Offset)));
            g.plain_.indices.resize(static_cast<std::size_t>(h.second));
            g.plain_.weights.resize(static_cast<std::size_t>(h.third));
            if (g.plain_.indptr.size() != static_cast<std::size_t>(h.n) + 1)
                throw std::runtime_error("MoleculeGraph: a graph image of inconsistent sizes");
            std::memcpy(g.plain_.indptr.data(), image.data() + h.records_offset,
                        h.records_bytes);
            std::memcpy(g.plain_.indices.data(), image.data() + h.words_offset,
                        h.words_bytes);
            std::memcpy(g.plain_.weights.data(), image.data() + h.weights_offset,
                        h.weights_bytes);
            return g;
        }
        GraphImageArrays arrays;
        arrays.n = h.n;
        arrays.nnz = h.nnz;
        arrays.max_degree = h.max_degree;
        arrays.wide_counts = h.wide != 0;
        arrays.records.assign(image.begin() + static_cast<std::ptrdiff_t>(h.records_offset),
                              image.begin() + static_cast<std::ptrdiff_t>(
                                  h.records_offset + h.records_bytes));
        arrays.words.resize(h.words_bytes / sizeof(std::uint16_t));
        std::memcpy(arrays.words.data(), image.data() + h.words_offset, h.words_bytes);
        if (h.index_bytes == 0) {
            arrays.weights.resize(h.weights_bytes / sizeof(double));
            std::memcpy(arrays.weights.data(), image.data() + h.weights_offset,
                        h.weights_bytes);
        } else {
            arrays.weight_index_bytes = h.index_bytes;
            arrays.weight_indices.resize(h.weights_bytes / sizeof(std::uint32_t));
            std::memcpy(arrays.weight_indices.data(), image.data() + h.weights_offset,
                        h.weights_bytes);
        }
        return deserialize(std::move(arrays));
    }

    /// The graph of a cache's image arrays, which it takes without copying.
    /// The arrays must be a compact form (`image_header()` kind 0); the counts
    /// and the record width are checked against the arrays' sizes.
    static MoleculeGraph deserialize(GraphImageArrays&& arrays) {
        if (arrays.n <= 0 || arrays.nnz < 0 || arrays.max_degree < 0)
            throw std::runtime_error("MoleculeGraph: a bad graph image header");
        const std::int64_t blocks = (arrays.n + kBlockRows - 1) / kBlockRows;
        const std::uint64_t record_size =
            arrays.wide_counts ? static_cast<std::uint64_t>(kWideRecordSize)
                               : static_cast<std::uint64_t>(kByteRecordSize);
        const std::uint64_t expected_records = static_cast<std::uint64_t>(blocks) * record_size;
        const bool indexed = arrays.weight_index_bytes != 0;
        if (indexed && arrays.weight_index_bytes != 4) {
            throw std::runtime_error("MoleculeGraph: a graph image with a bad weight index width");
        }
        if (arrays.records.size() != expected_records || arrays.words.empty() ||
            (indexed ? arrays.weight_indices.empty() || arrays.weight_table.empty()
                     : arrays.weights.empty())) {
            throw std::runtime_error("MoleculeGraph: a graph image of inconsistent sizes");
        }
        MoleculeGraph g;
        g.n_ = arrays.n;
        g.nnz_ = arrays.nnz;
        g.max_degree_ = arrays.max_degree;
        g.wide_counts_ = arrays.wide_counts;
        g.records_ = std::move(arrays.records);
        g.words_ = std::move(arrays.words);
        g.weights_ = std::move(arrays.weights);
        g.weight_index_bytes_ = arrays.weight_index_bytes;
        g.weight_indices_ = std::move(arrays.weight_indices);
        g.weight_table_ = std::move(arrays.weight_table);
        return g;
    }

    /// The graph of a cache's image arrays, copied: for a caller that keeps
    /// the image (the resident mode of the noise fit keeps every chunk's).
    static MoleculeGraph deserialize(const GraphImageArrays& arrays) {
        GraphImageArrays copy = arrays;
        return deserialize(std::move(copy));
    }

    /// The compact form's arrays, moved out for a cache reader to fill again.
    /// Empty when the graph is of the plain form: there is nothing to reuse
    /// and the next image is read as a blob.
    GraphImageArrays take_image_arrays() {
        GraphImageArrays arrays;
        if (!compact()) return arrays;
        arrays.n = n_;
        arrays.nnz = nnz_;
        arrays.max_degree = max_degree_;
        arrays.wide_counts = wide_counts_;
        arrays.records = std::move(records_);
        arrays.words = std::move(words_);
        arrays.weights = std::move(weights_);
        arrays.weight_index_bytes = weight_index_bytes_;
        arrays.weight_indices = std::move(weight_indices_);
        arrays.weight_table = std::move(weight_table_);
        *this = MoleculeGraph();
        return arrays;
    }

    static constexpr std::int64_t kDeltaMax = 16383;
    static constexpr std::int64_t kDeltaEsc = -16384;
    static constexpr std::uint64_t kQEsc = 65535;
    static constexpr std::int64_t kByteRecordSize = 64;
    static constexpr std::int64_t kWideRecordSize = 208;
    static constexpr std::uint64_t kLongFlag = 0x80;

    /// Entry codec, exposed for the long-delta unit test. Writes 1 word for a
    /// short delta or 5 for an escape and returns the number of words.
    static std::size_t encode_entry(std::uint16_t* out, std::int64_t delta, bool unit) {
        const bool esc = delta > kDeltaMax || delta < -kDeltaMax;
        const std::int64_t field = esc ? kDeltaEsc : delta;
        out[0] = static_cast<std::uint16_t>(
            static_cast<std::int16_t>(field * 2 + (unit ? 1 : 0)));
        if (!esc) return 1;
        const std::uint64_t raw = static_cast<std::uint64_t>(delta);
        for (int k = 0; k < 4; ++k)
            out[1 + static_cast<std::size_t>(k)] = static_cast<std::uint16_t>(raw >> (16 * k));
        return 5;
    }

    /// Reads one entry written by encode_entry(); returns the words consumed.
    static std::size_t decode_entry(const std::uint16_t* in, std::int64_t& delta, bool& unit) {
        const std::int16_t v = static_cast<std::int16_t>(in[0]);
        delta = v >> 1;
        unit = (v & 1) != 0;
        if (delta != kDeltaEsc) return 1;
        std::uint64_t raw = 0;
        for (int k = 0; k < 4; ++k)
            raw |= static_cast<std::uint64_t>(in[1 + static_cast<std::size_t>(k)]) << (16 * k);
        std::memcpy(&delta, &raw, sizeof(delta));
        return 5;
    }

    /// Back-offset codec: 1 word below the escape, 5 words (65535 and a
    /// little-endian uint64) from 65535 on.
    static std::size_t encode_back_offset(std::uint16_t* out, std::uint64_t q) {
        out[0] = static_cast<std::uint16_t>(q < kQEsc ? q : kQEsc);
        if (q < kQEsc) return 1;
        for (int k = 0; k < 4; ++k)
            out[1 + static_cast<std::size_t>(k)] =
                static_cast<std::uint16_t>(q >> (16 * k));
        return 5;
    }

    static std::size_t decode_back_offset(const std::uint16_t* in, std::uint64_t& q) {
        q = in[0];
        if (q != kQEsc) return 1;
        q = 0;
        for (int k = 0; k < 4; ++k)
            q |= static_cast<std::uint64_t>(in[1 + static_cast<std::size_t>(k)]) << (16 * k);
        return 5;
    }

    /// Sum of the first r (< 16) bytes at p, the byte counts before row r of
    /// a block record: SSE2 where available, else the portable loop (MSVC
    /// and arm64 builds). Both are public for the test that compares them.
    static std::uint64_t prefix_bytes(const std::uint8_t* p, unsigned r) {
#if defined(__SSE2__)
        alignas(16) static const std::uint8_t mask[32] = {
            255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i m = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask + 16 - r));
        const __m128i sad = _mm_sad_epu8(_mm_and_si128(v, m), _mm_setzero_si128());
        return static_cast<std::uint64_t>(_mm_cvtsi128_si64(sad)) +
               static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm_srli_si128(sad, 8)));
#else
        return prefix_bytes_scalar(p, r);
#endif
    }

    static std::uint64_t prefix_bytes_scalar(const std::uint8_t* p, unsigned r) {
        std::uint64_t s = 0;
        for (unsigned k = 0; k < r; ++k) s += p[k];
        return s;
    }

private:
    static constexpr int kBlockShift = 4;
    static constexpr std::int64_t kBlockRows = 1 << kBlockShift;
    static constexpr std::int64_t kBlockMask = kBlockRows - 1;

    AdjList<IdxT> plain_;
    const AdjList<IdxT>* plain_view_ = nullptr;

    std::vector<std::uint8_t> records_;
    std::vector<std::uint16_t> words_;
    std::vector<double> weights_;
    std::int32_t weight_index_bytes_ = 0;
    std::vector<std::uint32_t> weight_indices_;
    std::vector<double> weight_table_;
    std::int64_t n_ = 0;
    std::int64_t nnz_ = 0;
    std::int64_t max_degree_ = 0;
    bool wide_counts_ = false;

    bool compact() const { return !records_.empty(); }
    const AdjList<IdxT>& const_plain() const {
        return plain_view_ != nullptr ? *plain_view_ : plain_;
    }
    std::int64_t max_plain_degree() const {
        const AdjList<IdxT>& a = const_plain();
        std::int64_t m = 0;
        for (std::int64_t i = 0; i < a.n_molecules(); ++i)
            m = std::max(m, a.neighbor_count(i));
        return m;
    }

    template<class WeightOf>
    static MoleculeGraph plain_from_edges(const IdxT* src, const IdxT* dst,
                                          const WeightOf& weight_of,
                                          std::int64_t n_edges, std::int64_t n_verts) {
        return MoleculeGraph(
            AdjList<IdxT>::from_edge_list_weighted(src, dst, weight_of, n_edges, n_verts));
    }

    static void store_u64(std::uint8_t* p, std::size_t off, std::uint64_t v) {
        std::memcpy(p + off, &v, sizeof(v));
    }
    static std::uint64_t load_u64(const std::uint8_t* p, std::size_t off) {
        std::uint64_t v = 0;
        std::memcpy(&v, p + off, sizeof(v));
        return v;
    }
    std::size_t record_size() const { return wide_counts_ ? kWideRecordSize : kByteRecordSize; }
    std::uint8_t* record(std::int64_t block) {
        return records_.data() + static_cast<std::size_t>(block) * record_size();
    }
    const std::uint8_t* record(std::int64_t block) const {
        return records_.data() + static_cast<std::size_t>(block) * record_size();
    }

    static std::uint64_t prefix_counts(const std::uint8_t* p, unsigned r) {
        std::uint64_t s = 0;
        for (unsigned k = 0; k < kBlockRows; ++k) {
            if (k < r) {
                std::uint32_t v = 0;
                std::memcpy(&v, p + 4 * k, sizeof(v));
                s += v;
            }
        }
        return s;
    }

    std::uint64_t load_count(const std::uint8_t* rec, unsigned row, int which) const {
        if (wide_counts_) {
            const std::size_t off = 16 + static_cast<std::size_t>(which) * 64 +
                                    4 * static_cast<std::size_t>(row);
            std::uint32_t v = 0;
            std::memcpy(&v, rec + off, sizeof(v));
            return v;
        }
        return rec[16 + static_cast<std::size_t>(which) * 16 + row];
    }
    void store_count(std::uint8_t* rec, unsigned row, int which, std::uint64_t v) const {
        if (wide_counts_) {
            const std::size_t off = 16 + static_cast<std::size_t>(which) * 64 +
                                    4 * static_cast<std::size_t>(row);
            const std::uint32_t v32 = static_cast<std::uint32_t>(v);
            std::memcpy(rec + off, &v32, sizeof(v32));
        } else {
            rec[16 + static_cast<std::size_t>(which) * 16 + row] = static_cast<std::uint8_t>(v);
        }
    }
    std::uint64_t count_at(std::int64_t i, int which) const {
        return load_count(record(i >> kBlockShift), static_cast<unsigned>(i & kBlockMask), which);
    }
    std::uint64_t entry_count_raw(std::int64_t i) const {
        const std::uint64_t raw = count_at(i, 1);
        return wide_counts_ ? (raw & ~static_cast<std::uint64_t>(0x80000000u)) : (raw & 0x7fu);
    }
    bool row_is_long(std::int64_t i) const {
        const std::uint64_t raw = count_at(i, 1);
        return wide_counts_ ? (raw & 0x80000000u) != 0 : (raw & 0x80u) != 0;
    }
    std::uint64_t long_flag() const { return wide_counts_ ? 0x80000000u : kLongFlag; }

    void write_entry(std::uint64_t word_pos, std::int64_t delta, bool unit) {
        encode_entry(words_.data() + word_pos, delta, unit);
    }

    template<class F>
#if defined(__GNUC__)
    __attribute__((noinline))
#endif
    void for_each_neighbor_slow(std::int64_t i, const Cursor& c, F&& f) const {
        const std::uint16_t* p = words_.data() + c.word;
        const std::uint16_t* const end = p + count_at(i, 0);
        std::uint64_t slot = c.slot;
        while (p < end) {
            std::int64_t d = 0;
            bool unit = false;
            p += decode_entry(p, d, unit);
            double w = 1.0;
            if (!unit) {
                if (d < 0) {
                    std::uint64_t q = 0;
                    p += decode_back_offset(p, q);
                    w = slot_weight(c.slot - q);
                } else {
                    w = slot_weight(slot++);
                }
            }
            f(static_cast<IdxT>(i + d), w);
        }
    }

    template<class F>
#if defined(__GNUC__)
    __attribute__((noinline))
#endif
    void for_each_neighbor_id_slow(std::int64_t i, const Cursor& c, F&& f) const {
        const std::uint16_t* p = words_.data() + c.word;
        const std::uint16_t* const end = p + count_at(i, 0);
        while (p < end) {
            std::int64_t d = 0;
            bool unit = false;
            p += decode_entry(p, d, unit);
            if (d < 0 && !unit) {
                std::uint64_t q = 0;
                p += decode_back_offset(p, q);
            }
            f(static_cast<IdxT>(i + d));
        }
    }
};

template<class IdxT>
GraphImageHeader MoleculeGraph<IdxT>::image_header(const void* bytes, std::size_t size) {
    if (bytes == nullptr || size < kGraphImageHeaderBytes ||
        std::memcmp(bytes, kGraphImageMagic, sizeof(kGraphImageMagic)) != 0) {
        throw std::runtime_error("MoleculeGraph: not a graph image");
    }
    const char* p = static_cast<const char*>(bytes);
    GraphImageHeader h;
    std::size_t off = sizeof(kGraphImageMagic);
    auto get = [&](void* dst, std::size_t n) {
        std::memcpy(dst, p + off, n);
        off += n;
    };
    get(&h.version, sizeof(h.version));
    get(&h.kind, sizeof(h.kind));
    get(&h.wide, sizeof(h.wide));
    get(&h.index_bytes, sizeof(h.index_bytes));
    get(&h.n, sizeof(h.n));
    get(&h.nnz, sizeof(h.nnz));
    get(&h.max_degree, sizeof(h.max_degree));
    get(&h.first, sizeof(h.first));
    get(&h.second, sizeof(h.second));
    get(&h.third, sizeof(h.third));
    if (h.version != kGraphImageVersion || h.n < 0 || h.nnz < 0 || h.max_degree < 0 ||
        (h.kind != 0 && h.kind != 1)) {
        throw std::runtime_error("MoleculeGraph: a bad graph image header");
    }
    if (h.kind == 0) {
        if ((h.wide != 0 && h.wide != 1) || h.index_bytes < 0 || h.index_bytes > 4)
            throw std::runtime_error("MoleculeGraph: a bad graph image header");
        const std::int64_t blocks = (h.n + kBlockRows - 1) / kBlockRows;
        const std::uint64_t record_size =
            h.wide != 0 ? static_cast<std::uint64_t>(kWideRecordSize)
                        : static_cast<std::uint64_t>(kByteRecordSize);
        if (h.first != static_cast<std::uint64_t>(blocks) * record_size || h.second == 0 ||
            h.third == 0) {
            throw std::runtime_error("MoleculeGraph: a graph image of inconsistent sizes");
        }
        h.records_bytes = static_cast<std::size_t>(h.first);
        h.words_bytes = static_cast<std::size_t>(h.second) * sizeof(std::uint16_t);
        // index_bytes names the weight slot's width: 0 means the slot holds
        // the double itself.
        h.weights_bytes = static_cast<std::size_t>(h.third) *
            (h.index_bytes == 0 ? sizeof(double) : static_cast<std::size_t>(h.index_bytes));
    } else if (h.n == 0 && h.first == 0 && h.second == 0 && h.third == 0) {
        // The empty graph's image: an empty plain form.
        h.records_bytes = 0;
        h.words_bytes = 0;
        h.weights_bytes = 0;
    } else {
        if (h.index_bytes != static_cast<std::int32_t>(sizeof(IdxT)) || h.first == 0 ||
            h.second != static_cast<std::uint64_t>(h.nnz) ||
            h.third != static_cast<std::uint64_t>(h.nnz) ||
            h.first % sizeof(typename AdjList<IdxT>::Offset) != 0) {
            throw std::runtime_error("MoleculeGraph: a graph image of inconsistent sizes");
        }
        h.records_bytes = static_cast<std::size_t>(h.first);
        h.words_bytes = static_cast<std::size_t>(h.second) * sizeof(IdxT);
        h.weights_bytes = static_cast<std::size_t>(h.third) * sizeof(double);
    }
    h.records_offset = kGraphImageHeaderBytes;
    h.words_offset = h.records_offset + h.records_bytes;
    h.weights_offset = h.words_offset + h.words_bytes;
    h.total_bytes = h.weights_offset + h.weights_bytes;
    return h;
}

extern template class MoleculeGraph<NarrowMoleculeIndex>;
extern template class MoleculeGraph<WideMoleculeIndex>;

} // namespace baysor
