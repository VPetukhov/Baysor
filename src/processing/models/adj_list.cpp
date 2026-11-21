#include "baysor/processing/models/adj_list.h"

#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace baysor {

namespace {

// Hidden switch (tests, benchmarking): force the 64-bit write-position
// builder even when the edge count fits 32 bits. It does not change results;
// it only exercises the wide arithmetic path at small scale.
bool force_wide_indices() {
    const char* value = std::getenv("BAYSOR_FORCE_WIDE_INDICES");
    if (value == nullptr || *value == '\0') return false;
    return !(value[0] == '0' && value[1] == '\0');
}

} // namespace

std::int64_t csr_directed_edges(std::int64_t n_edges) {
    if (n_edges < 0)
        throw std::invalid_argument("csr_directed_edges: n_edges must be non-negative");
    if (n_edges > std::numeric_limits<std::int64_t>::max() / 2)
        throw std::length_error("csr_directed_edges: directed edge count overflows int64");
    return 2 * n_edges;
}

AdjList AdjList::from_edge_list(
    const int32_t* edges_src, const int32_t* edges_dst,
    const double* edge_weights, std::int64_t n_edges, std::int64_t n_verts
) {
    if (n_verts < 0)
        throw std::invalid_argument("AdjList::from_edge_list: n_verts must be non-negative");
    if (n_edges < 0)
        throw std::invalid_argument("AdjList::from_edge_list: n_edges must be non-negative");
    if (n_verts > std::numeric_limits<std::int32_t>::max())
        throw std::length_error(
            "AdjList::from_edge_list: n_verts exceeds the 32-bit molecule ID limit");
    // Size guards first: they must fire before any (possibly null) edge
    // buffer is touched.
    const std::int64_t n_directed = csr_directed_edges(n_edges);
    if (n_edges > 0 && n_verts > 0 &&
        (edges_src == nullptr || edges_dst == nullptr || edge_weights == nullptr))
        throw std::invalid_argument("AdjList::from_edge_list: null edge buffer");

    if (!force_wide_indices() && csr_offsets_fit_int32(n_directed)) {
        return from_edge_list_with_offset<std::int32_t>(
            edges_src, edges_dst, edge_weights, n_edges, n_verts);
    }
    return from_edge_list_with_offset<std::int64_t>(
        edges_src, edges_dst, edge_weights, n_edges, n_verts);
}

} // namespace baysor
