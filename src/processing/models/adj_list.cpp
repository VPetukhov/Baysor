#include "baysor/processing/models/adj_list.h"

#include "baysor/utils/general.h"

#include <stdexcept>

namespace baysor {

std::int64_t csr_directed_edges(std::int64_t n_edges) {
    if (n_edges < 0)
        throw std::invalid_argument("csr_directed_edges: n_edges must be non-negative");
    return checked_mul_i64(2, n_edges, "csr_directed_edges: directed edge count in int64");
}

template<class IdxT>
AdjList<IdxT> AdjList<IdxT>::from_edge_list(
    const IdxT* edges_src, const IdxT* edges_dst,
    const double* edge_weights, std::int64_t n_edges, std::int64_t n_verts
) {
    check_edge_list<IdxT>(edges_src, edges_dst, edge_weights, n_edges, n_verts,
                          "AdjList::from_edge_list");
    return from_edge_list_weighted(
        edges_src, edges_dst, [edge_weights](std::int64_t i) { return edge_weights[i]; },
        n_edges, n_verts);
}

template<class IdxT>
AdjList<IdxT> AdjList<IdxT>::from_edge_list_with_distances(
    const IdxT* edges_src, const IdxT* edges_dst,
    const double* edge_dists, double min_edge_length,
    std::int64_t n_edges, std::int64_t n_verts
) {
    check_edge_list<IdxT>(edges_src, edges_dst, edge_dists, n_edges, n_verts,
                          "AdjList::from_edge_list");
    return from_edge_list_weighted(
        edges_src, edges_dst,
        [edge_dists, min_edge_length](std::int64_t i) {
            return edge_weight_from_length(edge_dists[i], min_edge_length);
        },
        n_edges, n_verts);
}

template struct AdjList<NarrowMoleculeIndex>;
template struct AdjList<WideMoleculeIndex>;

} // namespace baysor
