#pragma once

#include "baysor/processing/models/bmm_data.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/processing/distributions/mv_normal.h"
#include "baysor/processing/data_processing/triangulation.h"
#include <Eigen/Dense>
#include <optional>
#include <utility>
#include <vector>

namespace baysor {

struct MoleculeData;

/// Initial cell parameters (centers + covariances + assignment)
template<int N>
struct InitialParams {
    using Mat = Eigen::Matrix<double, N, N>;
    Eigen::MatrixXd centers;             // n_cells x N
    std::vector<Mat> covs;               // per-cell covariance
    std::vector<int> assignment;          // per-molecule initial cell ID
};

/// Place initial cell centers uniformly in space. IdxT is the molecule-ID type
/// of the run (the candidate list holds one ID per molecule).
template<int N, class IdxT = NarrowMoleculeIndex>
InitialParams<N> cell_centers_uniformly(
    const Eigen::MatrixXd& pos_data,
    int n_clusters,
    const std::vector<double>* confidences = nullptr,
    double scale = -1.0,
    const std::vector<IdxT>* fixed_center_ids = nullptr
);

/// Compute the molecule-graph edge list once (normalized points, Delaunay
/// triangulation / kNN, canonical dedup), unfiltered. The result can be passed
/// to build_molecule_graph() to avoid recomputing the triangulation.
template<class IdxT = NarrowMoleculeIndex>
AdjacencyResult<IdxT> compute_molecule_adjacency(const MoleculeData& data);

/// Build the weighted molecule graph (CSR AdjList) from edges produced by
/// compute_molecule_adjacency() or adjacency_list(). With `fixed`, the stored
/// min_edge_length is scaled by the ratio of normalization factors; with
/// `recorded`, the values used are written back.
template<class IdxT = NarrowMoleculeIndex>
AdjList<IdxT> build_molecule_graph_from_edges(const AdjacencyResult<IdxT>& edges,
                                              std::int64_t n_molecules,
                                              const GraphParams* fixed = nullptr,
                                              GraphParams* recorded = nullptr);

/// Build the molecule adjacency graph (MRF)
template<class IdxT = NarrowMoleculeIndex>
AdjList<IdxT> build_molecule_graph(
    const MoleculeData& data,
    bool filter = true,
    bool use_local_gene_similarities = false,
    AdjacencyType type = AdjacencyType::Auto,
    int composition_neighborhood = 0,
    int n_gene_pcs = 0,
    /// Unfiltered edges from compute_molecule_adjacency() to reuse (then
    /// filtered here); ignored when the data has duplicate coordinates.
    std::optional<AdjacencyResult<IdxT>> precomputed_edges = std::nullopt,
    const GraphParams* fixed_graph = nullptr,
    GraphParams* recorded_graph = nullptr
);

/// Compact form of build_molecule_graph_from_edges(): same quantile, same
/// weight expression, same edge order.
template<class IdxT = NarrowMoleculeIndex>
MoleculeGraph<IdxT> build_molecule_graph_compact_from_edges(
    const AdjacencyResult<IdxT>& edges, std::int64_t n_molecules,
    const GraphParams* fixed = nullptr, GraphParams* recorded = nullptr);

/// Compact form of build_molecule_graph(): same edges, filter and reuse rule.
template<class IdxT = NarrowMoleculeIndex>
MoleculeGraph<IdxT> build_molecule_graph_compact(
    const MoleculeData& data,
    bool filter = true,
    bool use_local_gene_similarities = false,
    AdjacencyType type = AdjacencyType::Auto,
    int composition_neighborhood = 0,
    int n_gene_pcs = 0,
    std::optional<AdjacencyResult<IdxT>> precomputed_edges = std::nullopt,
    const GraphParams* fixed_graph = nullptr,
    GraphParams* recorded_graph = nullptr
);

/// Full initialization of BmmData from molecule data (adj_list is moved in)
template<int N, class IdxT>
BmmData<N, IdxT> initialize_bmm_data(
    const MoleculeData& mol_data,
    MoleculeGraph<IdxT> adj_list,
    int n_cells_init,
    double scale,
    const std::string& scale_std = "25%",
    double prior_seg_confidence = 0.5,
    int min_molecules_per_cell = 3,
    bool verbose = true,
    const std::vector<IdxT>* initial_center_ids = nullptr
);

/// Plain-form overload kept for the existing tests and callers.
template<int N, class IdxT>
BmmData<N, IdxT> initialize_bmm_data(
    const MoleculeData& mol_data,
    AdjList<IdxT> adj_list,
    int n_cells_init,
    double scale,
    const std::string& scale_std = "25%",
    double prior_seg_confidence = 0.5,
    int min_molecules_per_cell = 3,
    bool verbose = true
) {
    return initialize_bmm_data<N, IdxT>(
        mol_data, MoleculeGraph<IdxT>(std::move(adj_list)), n_cells_init, scale,
        scale_std, prior_seg_confidence, min_molecules_per_cell, verbose);
}

extern template AdjacencyResult<NarrowMoleculeIndex>
compute_molecule_adjacency<NarrowMoleculeIndex>(const MoleculeData&);
extern template AdjacencyResult<WideMoleculeIndex>
compute_molecule_adjacency<WideMoleculeIndex>(const MoleculeData&);
extern template AdjList<NarrowMoleculeIndex> build_molecule_graph_from_edges<NarrowMoleculeIndex>(
    const AdjacencyResult<NarrowMoleculeIndex>&, std::int64_t, const GraphParams*, GraphParams*);
extern template AdjList<WideMoleculeIndex> build_molecule_graph_from_edges<WideMoleculeIndex>(
    const AdjacencyResult<WideMoleculeIndex>&, std::int64_t, const GraphParams*, GraphParams*);
extern template AdjList<NarrowMoleculeIndex> build_molecule_graph<NarrowMoleculeIndex>(
    const MoleculeData&, bool, bool, AdjacencyType, int, int,
    std::optional<AdjacencyResult<NarrowMoleculeIndex>>, const GraphParams*, GraphParams*);
extern template AdjList<WideMoleculeIndex> build_molecule_graph<WideMoleculeIndex>(
    const MoleculeData&, bool, bool, AdjacencyType, int, int,
    std::optional<AdjacencyResult<WideMoleculeIndex>>, const GraphParams*, GraphParams*);
extern template MoleculeGraph<NarrowMoleculeIndex>
build_molecule_graph_compact_from_edges<NarrowMoleculeIndex>(
    const AdjacencyResult<NarrowMoleculeIndex>&, std::int64_t, const GraphParams*, GraphParams*);
extern template MoleculeGraph<WideMoleculeIndex>
build_molecule_graph_compact_from_edges<WideMoleculeIndex>(
    const AdjacencyResult<WideMoleculeIndex>&, std::int64_t, const GraphParams*, GraphParams*);
extern template MoleculeGraph<NarrowMoleculeIndex> build_molecule_graph_compact<NarrowMoleculeIndex>(
    const MoleculeData&, bool, bool, AdjacencyType, int, int,
    std::optional<AdjacencyResult<NarrowMoleculeIndex>>, const GraphParams*, GraphParams*);
extern template MoleculeGraph<WideMoleculeIndex> build_molecule_graph_compact<WideMoleculeIndex>(
    const MoleculeData&, bool, bool, AdjacencyType, int, int,
    std::optional<AdjacencyResult<WideMoleculeIndex>>, const GraphParams*, GraphParams*);
extern template BmmData<2, NarrowMoleculeIndex> initialize_bmm_data<2, NarrowMoleculeIndex>(
    const MoleculeData&, MoleculeGraph<NarrowMoleculeIndex>, int, double,
    const std::string&, double, int, bool, const std::vector<NarrowMoleculeIndex>*);
extern template BmmData<3, NarrowMoleculeIndex> initialize_bmm_data<3, NarrowMoleculeIndex>(
    const MoleculeData&, MoleculeGraph<NarrowMoleculeIndex>, int, double,
    const std::string&, double, int, bool, const std::vector<NarrowMoleculeIndex>*);
extern template BmmData<2, WideMoleculeIndex> initialize_bmm_data<2, WideMoleculeIndex>(
    const MoleculeData&, MoleculeGraph<WideMoleculeIndex>, int, double,
    const std::string&, double, int, bool, const std::vector<WideMoleculeIndex>*);
extern template BmmData<3, WideMoleculeIndex> initialize_bmm_data<3, WideMoleculeIndex>(
    const MoleculeData&, MoleculeGraph<WideMoleculeIndex>, int, double,
    const std::string&, double, int, bool, const std::vector<WideMoleculeIndex>*);

} // namespace baysor
