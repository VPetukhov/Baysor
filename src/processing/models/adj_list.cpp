#include "baysor/processing/models/adj_list.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace baysor {

std::int64_t csr_directed_edges(std::int64_t n_edges) {
    if (n_edges < 0)
        throw std::invalid_argument("csr_directed_edges: n_edges must be non-negative");
    if (n_edges > std::numeric_limits<std::int64_t>::max() / 2)
        throw std::length_error("csr_directed_edges: directed edge count overflows int64");
    return 2 * n_edges;
}

template<class IdxT>
AdjList<IdxT> AdjList<IdxT>::from_edge_list(
    const IdxT* edges_src, const IdxT* edges_dst,
    const double* edge_weights, std::int64_t n_edges, std::int64_t n_verts
) {
    if (n_verts < 0)
        throw std::invalid_argument("AdjList::from_edge_list: n_verts must be non-negative");
    if (n_edges < 0)
        throw std::invalid_argument("AdjList::from_edge_list: n_edges must be non-negative");
    if (n_verts > static_cast<std::int64_t>(std::numeric_limits<IdxT>::max()))
        throw std::length_error(
            "AdjList::from_edge_list: n_verts exceeds the molecule ID limit");
    // Size guards first: they must fire before any (possibly null) edge
    // buffer is touched.
    const std::int64_t n_directed = csr_directed_edges(n_edges);
    if (n_edges > 0 && n_verts > 0 &&
        (edges_src == nullptr || edges_dst == nullptr || edge_weights == nullptr))
        throw std::invalid_argument("AdjList::from_edge_list: null edge buffer");

    // The same hidden switch selects the 64-bit write-position type: it is the
    // temporary mirror of the offsets, so forcing it exercises the wide
    // arithmetic of the builder even when the edge count would fit 32 bits.
    if (!force_wide_indices() && csr_offsets_fit_int32(n_directed)) {
        return from_edge_list_with_offset<std::int32_t>(
            edges_src, edges_dst, edge_weights, n_edges, n_verts);
    }
    return from_edge_list_with_offset<std::int64_t>(
        edges_src, edges_dst, edge_weights, n_edges, n_verts);
}

template<class IdxT>
AdjList<IdxT> AdjList<IdxT>::from_edge_list_with_distances(
    const IdxT* edges_src, const IdxT* edges_dst,
    const double* edge_dists, double min_edge_length,
    std::int64_t n_edges, std::int64_t n_verts
) {
    if (n_verts < 0)
        throw std::invalid_argument("AdjList::from_edge_list: n_verts must be non-negative");
    if (n_edges < 0)
        throw std::invalid_argument("AdjList::from_edge_list: n_edges must be non-negative");
    if (n_verts > static_cast<std::int64_t>(std::numeric_limits<IdxT>::max()))
        throw std::length_error(
            "AdjList::from_edge_list: n_verts exceeds the molecule ID limit");
    const std::int64_t n_directed = csr_directed_edges(n_edges);
    if (n_edges > 0 && n_verts > 0 &&
        (edges_src == nullptr || edges_dst == nullptr || edge_dists == nullptr))
        throw std::invalid_argument("AdjList::from_edge_list: null edge buffer");

    auto weight_of = [edge_dists, min_edge_length](std::int64_t i) {
        return min_edge_length / std::max(edge_dists[i], min_edge_length);
    };
    // Same write-position dispatch as from_edge_list().
    if (!force_wide_indices() && csr_offsets_fit_int32(n_directed)) {
        return from_edge_list_weighted<std::int32_t>(
            edges_src, edges_dst, weight_of, n_edges, n_verts);
    }
    return from_edge_list_weighted<std::int64_t>(
        edges_src, edges_dst, weight_of, n_edges, n_verts);
}

template struct AdjList<NarrowMoleculeIndex>;
template struct AdjList<WideMoleculeIndex>;

} // namespace baysor
