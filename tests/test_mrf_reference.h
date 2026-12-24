#pragma once

// Test-only reference implementations of the MRF/ICA molecule clustering and
// gene-pair correlation. The chunked fit uses the shared kernels and the
// graph backend in production; these non-templated 32-bit-ID copies are the
// oracles the tests compare the chunked fit against.

#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/models/molecule_graph.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <vector>

namespace baysor {

Eigen::MatrixXd pairwise_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph& adj_list,
    double confidence_threshold = 0.95
);

namespace detail {

Eigen::SparseMatrix<double> sparse_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph& adj_list,
    double confidence_threshold = 0.95
);

} // namespace detail

ClusteringResult cluster_molecules_on_mrf(
    const std::vector<int>& genes,
    const MoleculeGraph& adj_list,
    const std::vector<double>& confidence,
    int n_clusters,
    double tolerance = 0.01,
    double mrf_weight = 1.0,
    int max_iters = -1,
    bool verbose = true,
    const Eigen::MatrixXd* exprs_init = nullptr,
    std::vector<Eigen::MatrixXd>* recorded_trajectory = nullptr,
    double damping = 0.0   // the run passes kMrfDamping
);

ClusteringResult cluster_molecules_ica(
    const std::vector<int>& genes,
    const MoleculeGraph& adj_list,
    const std::vector<double>& confidence,
    int n_clusters,
    double tolerance = 0.01,
    double mrf_weight = 1.0,
    int max_iters = -1,
    bool verbose = true,
    int dense_whitening_max_genes = ica_dense_whitening_max_genes,
    std::vector<Eigen::MatrixXd>* recorded_trajectory = nullptr,
    double damping = 0.0
);

} // namespace baysor
