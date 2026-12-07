#pragma once

#include "baysor/processing/models/molecule_index.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace baysor {

/// Number of CSR entries (directed edges) for a graph with `n_edges`
/// undirected edges. Throws std::length_error when `2 * n_edges` does not fit
/// into std::int64_t (no realistic molecule graph gets close).
std::int64_t csr_directed_edges(std::int64_t n_edges);

/// Argument checks of the edge-list graph builders. Throws on negative counts,
/// on more vertices than IdxT can number, on a directed edge count beyond
/// int64 and, when there are edges, on a null buffer. The size checks run
/// first, so they fire before any buffer is read. `who` prefixes the messages.
template<class IdxT>
void check_edge_list(const void* src, const void* dst, const void* values,
                     std::int64_t n_edges, std::int64_t n_verts, const char* who) {
    if (n_verts < 0)
        throw std::invalid_argument(std::string(who) + ": n_verts must be non-negative");
    if (n_edges < 0)
        throw std::invalid_argument(std::string(who) + ": n_edges must be non-negative");
    if (n_verts > static_cast<std::int64_t>(std::numeric_limits<IdxT>::max()))
        throw std::length_error(std::string(who) + ": n_verts exceeds the molecule ID limit");
    (void)csr_directed_edges(n_edges);
    if (n_edges > 0 && (src == nullptr || dst == nullptr || values == nullptr))
        throw std::invalid_argument(std::string(who) + ": null edge buffer");
}

/// MRF weight of an edge of length `dist`: 1 up to `min_edge_length`, then
/// min_edge_length / dist.
inline double edge_weight_from_length(double dist, double min_edge_length) {
    return min_edge_length / std::max(dist, min_edge_length);
}

/// CSR-format adjacency list for the molecule graph (MRF).
///
/// Replaces Julia's Vector{Vector{Int}} with a flat, cache-friendly layout.
/// For molecule i, neighbors are indices[indptr[i]..indptr[i+1]),
/// with corresponding weights[indptr[i]..indptr[i+1]).
///
/// Whole slides have more than 2^31 directed edges, so the offsets are
/// 64-bit; on top of that the neighbour IDs are the molecule-ID element type
/// IdxT: std::int32_t for up to 2^31 - 1 molecules, std::int64_t above
/// (chosen once per run, see molecule_index.h).
template<class IdxT = NarrowMoleculeIndex>
struct AdjList {
    static_assert(std::is_integral<IdxT>::value && std::is_signed<IdxT>::value,
                  "IdxT must be a signed integer type");
    using MolIdx = IdxT;
    using Offset = std::int64_t;

    std::vector<Offset> indptr;   // size n_molecules + 1
    std::vector<IdxT> indices;    // size nnz (neighbor molecule IDs)
    std::vector<double> weights;  // size nnz (edge weights)

    std::int64_t n_molecules() const {
        return indptr.empty() ? 0 : static_cast<std::int64_t>(indptr.size()) - 1;
    }
    Offset nnz() const { return static_cast<Offset>(indices.size()); }

    /// Number of neighbours of molecule i. A molecule's degree is bounded by
    /// the molecule count, so it is 64-bit like the count itself.
    std::int64_t neighbor_count(std::int64_t i) const { return indptr[i + 1] - indptr[i]; }
    const IdxT* neighbor_ids(std::int64_t i) const { return indices.data() + indptr[i]; }
    const double* neighbor_weights(std::int64_t i) const { return weights.data() + indptr[i]; }

    /// Build from an undirected edge list (2 x n_edges) and edge weights.
    static AdjList from_edge_list(
        const IdxT* edges_src, const IdxT* edges_dst,
        const double* edge_weights, std::int64_t n_edges, std::int64_t n_verts
    );

    /// Build from an undirected edge list with the weight implied by the edge
    /// length (edge_weight_from_length). Same result as from_edge_list() with
    /// those weights, without the n_edges x 8 byte weight array at the graph
    /// build peak.
    static AdjList from_edge_list_with_distances(
        const IdxT* edges_src, const IdxT* edges_dst,
        const double* edge_dists, double min_edge_length,
        std::int64_t n_edges, std::int64_t n_verts
    );

    /// Shared body of the builders: `weight_of(i)` is the weight of edge i.
    /// The weight is read twice (once per direction), so the callable must be
    /// pure. The caller checks the arguments with check_edge_list().
    template<class WeightOf>
    static AdjList from_edge_list_weighted(
        const IdxT* edges_src, const IdxT* edges_dst,
        const WeightOf& weight_of, std::int64_t n_edges, std::int64_t n_verts
    ) {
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

        const std::int64_t n_directed = csr_directed_edges(n_edges);
        adj.indices.resize(static_cast<std::size_t>(n_directed));
        adj.weights.resize(static_cast<std::size_t>(n_directed));

        std::vector<Offset> write_pos(adj.indptr.begin(), adj.indptr.end() - 1);

        for (std::int64_t i = 0; i < n_edges; ++i) {
            const IdxT src = edges_src[i];
            const IdxT dst = edges_dst[i];
            const double w = weight_of(i);
            const Offset pos = write_pos[src]++;
            adj.indices[pos] = dst;
            adj.weights[pos] = w;
        }

        for (std::int64_t i = 0; i < n_edges; ++i) {
            const IdxT src = edges_dst[i];
            const IdxT dst = edges_src[i];
            const double w = weight_of(i);
            const Offset pos = write_pos[src]++;
            adj.indices[pos] = dst;
            adj.weights[pos] = w;
        }

        return adj;
    }
};

extern template struct AdjList<NarrowMoleculeIndex>;
extern template struct AdjList<WideMoleculeIndex>;

} // namespace baysor
