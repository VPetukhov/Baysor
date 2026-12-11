#pragma once

#include "baysor/processing/models/molecule_index.h"
#include "baysor/processing/global_params.h"

#include <cstdint>
#include <vector>
#include <Eigen/Dense>

namespace baysor {

/// Result of adjacency computation. The edge endpoints are molecule IDs, so
/// their element type is the molecule-ID type of the run (see
/// molecule_index.h): int32_t up to 2^31 - 1 molecules, int64_t above.
/// A 2D slide has about 3 edges per molecule, so this is the largest
/// per-molecule ID array after the CSR graph.
template<class IdxT = NarrowMoleculeIndex>
struct AdjacencyResult {
    using MolIdx = IdxT;
    std::vector<IdxT> edge_src;
    std::vector<IdxT> edge_dst;
    std::vector<double> edge_dists;

    /// Global-RNG draws normalize_points() spent jittering duplicate points.
    /// Only with 0 would a recomputation reproduce these exact edges.
    int normalize_rng_draws = 0;

    /// Divisor normalize_points_inplace() applied to the coordinates. The
    /// graph thresholds are stored in these normalised units.
    double normalization_factor = 1.0;
};

enum class AdjacencyType { Auto, Triangulation, Knn, Both };

/// Compute adjacency list from point positions using Delaunay triangulation and/or KNN.
/// For 3D data, only KNN is supported.
/// The positions are taken by value and normalized in place: pass a temporary
/// (or std::move()) to avoid holding two dims x n_points matrices at once.
template<class IdxT = NarrowMoleculeIndex>
AdjacencyResult<IdxT> adjacency_list(
    Eigen::MatrixXd points,           // dims x n_points
    bool filter = true,
    double n_mads = 2.0,
    int k_adj = 5,
    AdjacencyType type = AdjacencyType::Auto
);

/// Normalize points to [1+eps, 2-eps] range for Delaunay tessellation.
/// rng_draws, if given, receives the number of global-RNG draws of the
/// duplicate-point jitter; normalization_factor receives the divisor the
/// coordinates were divided by (1.0 when they were not scaled).
Eigen::MatrixXd normalize_points(const Eigen::MatrixXd& points, int* rng_draws = nullptr,
                                 double* normalization_factor = nullptr);

/// normalize_points() in place: no copy of the matrix is made.
Eigen::MatrixXd& normalize_points_inplace(Eigen::MatrixXd& points, int* rng_draws = nullptr,
                                          double* normalization_factor = nullptr);

/// The points `adjacency_list` moves before it builds the edges, found once:
/// the duplicate points (second-neighbour distance < 1e-6 in normalized
/// units), in ascending order, and the number of global-RNG draws a jitter of
/// them spends (`dims` x theirs).
struct AdjacencyPreparation {
    std::vector<std::int64_t> duplicates;
    int rng_draws = 0;
};

/// The shift and scale of `adjacency_list`, without the duplicate search and
/// without RNG draws: a cloud normalized here can be jittered twice (the
/// confidence stage's graph and the graph stage's recomputation) and built
/// twice without normalizing or searching for the duplicates twice.
void normalize_points_only(Eigen::MatrixXd& points, double* normalization_factor = nullptr);

/// The duplicate points of a cloud normalized by `normalize_points_only()`.
AdjacencyPreparation prepare_adjacency(const Eigen::MatrixXd& normalized_points);

/// Jitter the prepared duplicate points with the next global-RNG draws, in
/// ascending molecule order (what `normalize_points_inplace` does).
void jitter_points(Eigen::MatrixXd& points, const AdjacencyPreparation& preparation);

/// The adjacency of a cloud normalized by `normalize_points_only()`: the
/// jitter draws come from the global RNG exactly as `adjacency_list` takes
/// them, so a second call on the same cloud gives the graph stage's
/// post-jitter adjacency (the monolith recomputes the graph after the
/// confidence stage's jitter). `normalization_factor` is the divisor
/// `normalize_points_only()` applied (the result records it, as the `.mgraph`
/// header needs it); `normalize_rng_draws` is the jitter's draws.
template<class IdxT = NarrowMoleculeIndex>
AdjacencyResult<IdxT> adjacency_list_normalized(Eigen::MatrixXd normalized_points,
                                                const AdjacencyPreparation& preparation,
                                                bool filter = false,
                                                double n_mads = 2.0,
                                                int k_adj = 5,
                                                AdjacencyType type = AdjacencyType::Auto,
                                                double normalization_factor = 1.0);

/// Filter edges longer than median + n_mads * MAD in log-distance. With
/// `fixed`, the stored threshold is scaled by (fixed factor / this run's
/// factor) instead of being estimated; `recorded` (optional) receives the
/// threshold and the run's normalization factor.
template<class IdxT = NarrowMoleculeIndex>
void filter_long_edges(AdjacencyResult<IdxT>& result, double n_mads = 2.0,
                       const GraphParams* fixed = nullptr,
                       double run_normalization_factor = 1.0,
                       GraphParams* recorded = nullptr);

/// Consume the global-RNG draws the confidence stage's unfiltered adjacency
/// would make (the duplicate-point jitter), without building the adjacency.
/// A run with injected graph parameters calls this before its own graph build
/// so that a dataset with duplicate coordinates gets exactly the graph of the
/// run that produced the parameters.
void replay_confidence_jitter_rng(const Eigen::MatrixXd& points);

extern template AdjacencyResult<NarrowMoleculeIndex> adjacency_list<NarrowMoleculeIndex>(
    Eigen::MatrixXd, bool, double, int, AdjacencyType);
extern template AdjacencyResult<WideMoleculeIndex> adjacency_list<WideMoleculeIndex>(
    Eigen::MatrixXd, bool, double, int, AdjacencyType);
extern template AdjacencyResult<NarrowMoleculeIndex>
adjacency_list_normalized<NarrowMoleculeIndex>(Eigen::MatrixXd, const AdjacencyPreparation&, bool,
                                               double, int, AdjacencyType, double);
extern template AdjacencyResult<WideMoleculeIndex>
adjacency_list_normalized<WideMoleculeIndex>(Eigen::MatrixXd, const AdjacencyPreparation&, bool,
                                             double, int, AdjacencyType, double);
extern template void filter_long_edges<NarrowMoleculeIndex>(
    AdjacencyResult<NarrowMoleculeIndex>&, double, const GraphParams*, double, GraphParams*);
extern template void filter_long_edges<WideMoleculeIndex>(
    AdjacencyResult<WideMoleculeIndex>&, double, const GraphParams*, double, GraphParams*);

} // namespace baysor
