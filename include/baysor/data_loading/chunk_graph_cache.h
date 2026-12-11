#pragma once

// The graph the two EM fit caches store (`.mrfg` v5, `.nzg` v4): the compact
// `MoleculeGraph` image the E-step and the noise sweep read, written as the
// image itself instead of a form the reader has to rebuild.
//
// The image is three arrays: the block records (the per-row word and weight
// slot counts, their block bases and the long-row flags), the entry words (the
// neighbour deltas of both directions with their unit flags, and the
// back-offsets of the non-unit ones) and the weight slots (one double per
// non-unit edge, at its smaller end's row). The fits read the same graph on
// every iteration, so a cache stores
//
//  - the core flags as a bitmap (1 bit/row);
//  - the record blocks as they are (64 B per 16 rows, 208 B once a row needs
//    the wide counts): the reader copies them into the graph's record array,
//    and their size tells it which of the two layouts the image uses;
//  - the words as the image's own 16-bit stream, in row order, which the
//    reader reads straight into the graph's word array;
//  - one weight index per slot and the chunk's weight table: index 0 is 1.0,
//    then the distinct non-unit weights by bit pattern, so a reader rebuilds
//    the writer's double bit for bit.
//
// That is ~25 B/row for the 25.1 M crop's `.mrfg` against the compact image's
// 38, and ~28 for `.nzg`. Reading is a read plus a copy of the records and the
// words and one table lookup per non-unit edge: no edge is decoded and no
// record is rebuilt, so the read costs a few nanoseconds per row on top of its
// bytes. Step 3 stored the encoded half list instead (11 B/row) and transposed
// it into the image on every read, which cost 135 ns/row, 3-4x the bytes it
// saved, and slowed the streamed fits by 50-70 %; see
// notes/limited-memory/chunks/impl-io-3-encodings.md.
//
// The structs live here because both fits' cache headers hold the layout; the
// writer, the reader and the expansion are in `src/data_loading/chunk_fits.cpp`.

#include "baysor/processing/models/molecule_graph.h"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace baysor {

/// Where a cache's graph section lives in its file and how wide its values
/// are. The file's own header carries these fields next to its thresholds.
struct EncodedGraphHeader {
    std::int32_t weight_index_bytes = 3;  ///< 2-4
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;    ///< kept undirected edges
    std::int64_t n_weights = 0;  ///< the table's entries, 1.0 included
    std::int64_t max_degree = 0; ///< the image's largest entry count
    std::int64_t core_offset = 0;
    std::int64_t core_bytes = 0;
    /// The record blocks, then the image's words (2 B each), then one weight
    /// index per non-unit edge, then the weight table.
    std::int64_t records_offset = 0;
    std::int64_t records_bytes = 0;
    std::int64_t words_offset = 0;
    std::int64_t words_bytes = 0;
    std::int64_t slots_offset = 0;
    std::int64_t slots_bytes = 0;
    std::int64_t table_offset = 0;
    std::int64_t table_bytes = 0;
    std::int64_t end_offset = 0;
};

/// The encoded half list phase 1's edge list gives: every undirected edge once,
/// in the row of its smaller end, with the weight table the slots index. The
/// writer turns it into the compact image (its ids are gap varints: the gap
/// from the previous id in the row, from the row's own index for the first,
/// with the unit-weight flag in the low bit) and then writes the image; the
/// file does not store it. The vectors are reused across the chunks of a fit
/// and only grow.
struct HalfList {
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;
    std::int64_t n_weights = 0;
    std::int32_t index_bytes = 3;
    std::vector<std::uint16_t> degree;      ///< per row: its edges
    std::vector<std::uint8_t> ids;          ///< the gap-varint stream
    std::vector<std::uint16_t> slot_count;  ///< per row: its non-unit edges
    std::vector<std::uint8_t> slots;        ///< one index per non-unit edge
    std::vector<double> table;              ///< the weights, 1.0 first
};

/// The scratch the expansion keeps across the chunks of a fit: the per-row
/// counts it derives from the half list, the words of each row's own (upper)
/// entries and the row's first weight slot. The vectors only grow. The reader
/// needs none of it: the counts are in the record blocks it copies.
struct GraphImageBuffers {
    std::vector<std::uint16_t> n_words;    ///< the row's words
    std::vector<std::uint16_t> n_entries;  ///< the row's entries
    std::vector<std::uint8_t> long_row;    ///< 1: the row interleaves its back-offsets
    std::vector<std::uint16_t> upper_words;
    std::vector<std::uint32_t> slot_base;
};

}  // namespace baysor
