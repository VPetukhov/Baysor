#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace baysor {

/// Number of CSR entries (directed edges) for a graph with `n_edges`
/// undirected edges. Throws std::length_error when `2 * n_edges` does not fit
/// into std::int64_t (no realistic molecule graph gets close).
std::int64_t csr_directed_edges(std::int64_t n_edges);

/// True when every CSR offset of a graph with `nnz` directed edges fits into a
/// 32-bit index, i.e. the int32 write-position builder can be used.
inline bool csr_offsets_fit_int32(std::int64_t nnz) {
    return nnz <= std::numeric_limits<std::int32_t>::max();
}

/// CSR-format adjacency list for the molecule graph (MRF).
///
/// Replaces Julia's Vector{Vector{Int}} with a flat, cache-friendly layout.
/// For molecule i, neighbors are indices[indptr[i]..indptr[i+1]),
/// with corresponding weights[indptr[i]..indptr[i+1]).
///
/// Whole slides have more than 2^31 directed edges, so the offsets are
/// 64-bit; the neighbour IDs are 32-bit molecule indices (molecule counts are
/// checked at load time against the same limit). The undirected edge count and
/// the number of directed edges are 64-bit as well. For data that fits, the
/// layout is byte-for-byte the layout the 32-bit offsets produced.
///
/// This layout is directly usable as a sparse matrix for GPU SpMM operations.
struct AdjList {
    using Offset = std::int64_t;

    std::vector<Offset> indptr;     // size n_molecules + 1
    std::vector<int32_t> indices;   // size nnz (neighbor molecule IDs)
    std::vector<double> weights;    // size nnz (edge weights)

    int n_molecules() const {
        return indptr.empty() ? 0 : static_cast<int>(indptr.size() - 1);
    }
    Offset nnz() const { return static_cast<Offset>(indices.size()); }

    // Access neighbors of molecule i. A molecule's degree is bounded by the
    // molecule count (2^31 - 1), so it always fits an int.
    int neighbor_count(int i) const { return static_cast<int>(indptr[i + 1] - indptr[i]); }
    const int32_t* neighbor_ids(int i) const { return indices.data() + indptr[i]; }
    const double* neighbor_weights(int i) const { return weights.data() + indptr[i]; }

    /// Build from an undirected edge list (2 x n_edges) and edge weights.
    ///
    /// Edge counts and offsets are 64-bit. The temporary write positions use
    /// int32 when 2 * n_edges fits (saves 4 bytes per molecule while the CSR
    /// is built) and int64 otherwise. The setting of
    /// BAYSOR_FORCE_WIDE_INDICES ("1": force the int64 write positions) only
    /// changes which builder handles the edge list, not the result.
    static AdjList from_edge_list(
        const int32_t* edges_src, const int32_t* edges_dst,
        const double* edge_weights, std::int64_t n_edges, std::int64_t n_verts
    );

    /// from_edge_list() with an explicit write-position type. Exposed so tests
    /// can exercise the narrow and wide builders at small scale (uint16_t,
    /// int32_t, int64_t) without allocating a >2^31-edge graph.
    /// OffsetT must be an integer type able to hold 2 * n_edges.
    template<class OffsetT>
    static AdjList from_edge_list_with_offset(
        const int32_t* edges_src, const int32_t* edges_dst,
        const double* edge_weights, std::int64_t n_edges, std::int64_t n_verts
    ) {
        static_assert(std::is_integral<OffsetT>::value,
                      "the write-position type must be an integer");

        if (n_verts < 0)
            throw std::invalid_argument("AdjList::from_edge_list: n_verts must be non-negative");
        if (n_edges < 0)
            throw std::invalid_argument("AdjList::from_edge_list: n_edges must be non-negative");
        if (n_verts > std::numeric_limits<std::int32_t>::max())
            throw std::length_error(
                "AdjList::from_edge_list: n_verts exceeds the 32-bit molecule ID limit");
        const std::int64_t n_directed = csr_directed_edges(n_edges);
        if (n_directed > static_cast<std::int64_t>(std::numeric_limits<OffsetT>::max()))
            throw std::length_error(
                "AdjList::from_edge_list: CSR offsets do not fit the requested index type");

        AdjList adj;
        adj.indptr.assign(static_cast<std::size_t>(n_verts) + 1, 0);
        if (n_edges == 0 || n_verts == 0) {
            return adj;
        }

        // Match Julia's convert_edge_list_to_adj_list ordering:
        // for each vertex, first edges where it is in edge_src (in input order),
        // then edges where it is in edge_dst (also in input order).
        for (std::int64_t i = 0; i < n_edges; ++i) {
            adj.indptr[static_cast<std::size_t>(edges_src[i]) + 1]++;
            adj.indptr[static_cast<std::size_t>(edges_dst[i]) + 1]++;
        }

        for (std::int64_t i = 1; i <= n_verts; ++i) {
            adj.indptr[i] += adj.indptr[i - 1];
        }

        adj.indices.resize(static_cast<std::size_t>(n_directed));
        adj.weights.resize(static_cast<std::size_t>(n_directed));

        std::vector<OffsetT> write_pos(static_cast<std::size_t>(n_verts));
        for (std::int64_t i = 0; i < n_verts; ++i) {
            write_pos[i] = static_cast<OffsetT>(adj.indptr[i]);
        }

        for (std::int64_t i = 0; i < n_edges; ++i) {
            const int32_t src = edges_src[i];
            const int32_t dst = edges_dst[i];
            const double w = edge_weights[i];
            const OffsetT pos = write_pos[src]++;
            adj.indices[pos] = dst;
            adj.weights[pos] = w;
        }

        for (std::int64_t i = 0; i < n_edges; ++i) {
            const int32_t src = edges_dst[i];
            const int32_t dst = edges_src[i];
            const double w = edge_weights[i];
            const OffsetT pos = write_pos[src]++;
            adj.indices[pos] = dst;
            adj.weights[pos] = w;
        }

        return adj;
    }
};

} // namespace baysor
