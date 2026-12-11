#pragma once

// The encoded adjacency the two EM fit caches store (`.mrfg` v4, `.nzg` v3):
// the exact half list of the chunk's graph, and the expansion into the compact
// `MoleculeGraph` image the E-step and the noise sweep read.
//
// Phase 1's edge list is sorted by (src, dst) with src < dst, so every
// undirected edge has one canonical row: its smaller end's. The cache stores
// that half list in the edges' exact domain encodings:
//
//  - the core flags as a bitmap (1 bit/row);
//  - per row a varint of its edge count and one of its weight-slot count (its
//    non-unit edges);
//  - the neighbour ids as gap varints: the gap from the previous id in the row
//    (from the row's own index for the first), with the unit-weight flag in
//    the low bit;
//  - the slot array: one weight index per non-unit edge, in the same row
//    order, at the chunk's index width (2 or 3 B);
//  - the weight table: index 0 is 1.0 (a unit edge has no slot), then the
//    chunk's distinct non-unit weights sorted by bit pattern, so a reader
//    rebuilds the writer's double bit for bit.
//
// That is ~11 B/row for the 25.1 M crop's `.mrfg` against the compact image's
// 38, and ~15 for `.nzg`. `expand_half_list()` rebuilds the compact image in
// two passes over the edges (records, entry words and weight slots), so the
// E-step and the noise sweep read exactly the graph they read before, and the
// weights are the table's doubles. The image can also keep the weights as
// table indices (`MoleculeGraph`'s weight-index form, 26-28 B/row): the fits
// keep the doubles there, because the index costs a dependent random table
// load per neighbour (measured at +9 % on the MRF E-step and +25 % on the noise
// sweep of the 25.1 M crop, against a 26 % smaller image; see
// notes/limited-memory/chunks/impl-io-3-encodings.md).
//
// The structs live here because the noise fit's streamed buffers
// (`NoiseLoadBuffers`) hold them; the writers, the readers and the expansion
// are in `src/data_loading/chunk_fits.cpp`.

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
    std::int64_t core_offset = 0;
    std::int64_t core_bytes = 0;
    std::int64_t degree_offset = 0;
    std::int64_t slot_count_offset = 0;
    std::int64_t ids_offset = 0;
    std::int64_t ids_bytes = 0;
    std::int64_t slots_offset = 0;
    std::int64_t slots_bytes = 0;
    std::int64_t table_offset = 0;
    std::int64_t table_bytes = 0;
    std::int64_t end_offset = 0;
};

/// The half list in memory: what a cache stores, before (writing) and after
/// (reading) its file form. The vectors are reused across the chunks of a fit
/// and only grow.
struct HalfList {
    std::int64_t n_rows = 0;
    std::int64_t n_edges = 0;
    std::int64_t n_weights = 0;
    std::int32_t index_bytes = 3;
    std::vector<std::uint16_t> degree;      ///< per row: its edges
    std::vector<std::uint16_t> slot_count;  ///< per row: its non-unit edges
    std::vector<std::uint8_t> ids;          ///< the gap-varint stream
    std::vector<std::uint8_t> slots;        ///< one index per non-unit edge
    std::vector<double> table;              ///< the weights, 1.0 first
};

/// The scratch the expansion keeps across the chunks of a fit: the per-row
/// counts and cursors. The vectors only grow.
struct EncodedGraphBuffers {
    std::vector<std::uint16_t> n_words;
    std::vector<std::uint16_t> n_entries;
    /// The words of each row's own (upper) entries: 1 per entry, 5 for an
    /// escaped delta. The lower entries are appended after them.
    std::vector<std::uint16_t> upper_words;
    std::vector<std::uint32_t> slot_base;
    std::vector<std::uint8_t> long_row;
    std::vector<std::uint16_t> low_cursor;
    std::vector<std::uint16_t> bo_cursor;
};

}  // namespace baysor
