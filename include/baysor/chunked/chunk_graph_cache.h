#pragma once

// The graph the two EM fit caches store: the compact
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
// bytes. The writer builds the image with `MoleculeGraph::from_sorted_edges()`;
// the writer and the reader are in `src/data_loading/chunk_fits.cpp`.

#include "baysor/processing/models/molecule_graph.h"

#include <cstdint>
#include <type_traits>
#include <fstream>
#include <string>
#include <vector>

namespace baysor {

/// Where a cache's graph section lives in its file and how wide its values
/// are. The file's own header carries these fields next to its thresholds.
struct EncodedGraphHeader {
    std::int64_t weight_index_bytes = 3;  ///< 2-4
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
static_assert(std::is_trivially_copyable_v<EncodedGraphHeader>,
              "the encoded graph header is a POD block");
static_assert(sizeof(EncodedGraphHeader) == 16 * 8, "the encoded graph header has no padding");

}  // namespace baysor
