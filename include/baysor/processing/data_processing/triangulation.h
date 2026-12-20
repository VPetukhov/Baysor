#pragma once

#include "baysor/processing/models/molecule_index.h"
#include "baysor/processing/global_params.h"

#include <cstdint>
#include <vector>
#include <Eigen/Dense>

namespace baysor {

/// Neighbours of the kNN graph (3D data).
inline constexpr int kAdjacencyKnnNeighbours = 5;

/// Result of adjacency computation. The edge endpoints are molecule IDs, so
/// their element type is the molecule-ID type of the run (see
/// molecule_index.h): int32_t up to 2^31 - 1 molecules, int64_t above.
/// A 2D slide has about 3 edges per molecule, so this is the largest
/// per-molecule ID array after the CSR graph.
template<class IdxT = NarrowMoleculeIndex>
struct AdjacencyResult {
    std::vector<IdxT> edge_src;
    std::vector<IdxT> edge_dst;
    std::vector<double> edge_dists;

    /// The duplicate points the jitter moved, in ascending order (the order
    /// the draws were taken in); empty when the cloud has none.
    std::vector<std::int64_t> duplicates;

    /// Divisor normalize_points_inplace() applied to the coordinates. The
    /// graph thresholds are stored in these normalised units.
    double normalization_factor = 1.0;
};

/// Compute adjacency list from point positions: the Delaunay triangulation in
/// 2D and the kNN graph (k = kAdjacencyKnnNeighbours) in 3D. The positions are
/// taken by value and normalized in place: pass a temporary (or std::move())
/// to avoid holding two dims x n_points matrices at once.
template<class IdxT = NarrowMoleculeIndex>
AdjacencyResult<IdxT> adjacency_list(
    Eigen::MatrixXd points,           // dims x n_points
    bool filter = true
);

/// Filter edges longer than median + n_mads * MAD in log-distance. With
/// `fixed`, the stored threshold is scaled by (fixed factor / this run's
/// factor) instead of being estimated; `recorded` (optional) receives the
/// threshold and the run's normalization factor.
template<class IdxT = NarrowMoleculeIndex>
void filter_long_edges(AdjacencyResult<IdxT>& result, double n_mads = 2.0,
                       const GraphParams* fixed = nullptr,
                       double run_normalization_factor = 1.0,
                       GraphParams* recorded = nullptr);

extern template AdjacencyResult<NarrowMoleculeIndex> adjacency_list<NarrowMoleculeIndex>(
    Eigen::MatrixXd, bool);
extern template AdjacencyResult<WideMoleculeIndex> adjacency_list<WideMoleculeIndex>(
    Eigen::MatrixXd, bool);
extern template void filter_long_edges<NarrowMoleculeIndex>(
    AdjacencyResult<NarrowMoleculeIndex>&, double, const GraphParams*, double, GraphParams*);
extern template void filter_long_edges<WideMoleculeIndex>(
    AdjacencyResult<WideMoleculeIndex>&, double, const GraphParams*, double, GraphParams*);

} // namespace baysor
