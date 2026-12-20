#pragma once

#include <cstdint>
#include <vector>
#include <functional>
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "baysor/processing/models/molecule_index.h"

namespace baysor {

/// Build sparse neighborhood count matrix: n_genes x n_molecules
/// For each molecule, counts genes among its K nearest neighbors (weighted by
/// 1/max(distance, floor), normalised per molecule, above the 1e-5 cut).
Eigen::SparseMatrix<float> neighborhood_count_matrix(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    int n_genes
);

/// The same for the molecules `query_ids` (molecule IDs, 64-bit). The caller
/// passes the distance floor it fits the weights with (the NCV model's);
/// a value <= 0 falls back to 1e-15.
template<class IdxT = NarrowMoleculeIndex>
Eigen::SparseMatrix<float> neighborhood_count_matrix_subset(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const std::vector<std::int64_t>& query_ids,
    int k,
    int n_genes,
    double distance_floor = -1.0
);

inline constexpr std::int64_t kNcvFloorSample = 100000;

template<class IdxT = NarrowMoleculeIndex>
std::vector<double> closest_nonzero_distances(
    const Eigen::MatrixXd& pos_data,
    const std::vector<std::int64_t>& query_ids);

double median_closest_nonzero_distances(std::vector<double> distances);

template<class IdxT = NarrowMoleculeIndex>
double sampled_distance_floor(const Eigen::MatrixXd& pos_data);

/// Dense x sparse product, one result column per sparse column.
Eigen::MatrixXf dense_times_sparse(
    const Eigen::MatrixXf& left,
    const Eigen::SparseMatrix<float>& right
);

/// Estimate gene vectors via randomized indexing.
/// Returns n_components x n_genes (per_molecule=true: n_components x n_molecules) matrix.
/// Kept as float throughout to avoid materializing a dense copy of the large sparse input.
Eigen::MatrixXf estimate_gene_vectors(
    const Eigen::SparseMatrix<float>& count_matrix,
    int n_components,
    bool per_molecule = false
);

/// Project every molecule onto the gene vectors: n_components x n_molecules,
/// with the neighbourhood count matrix log-transformed.
template<class IdxT = NarrowMoleculeIndex>
Eigen::MatrixXf project_neighborhood_vectors(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    const Eigen::MatrixXf& gene_emb_t,
    int n_genes,
    const std::vector<std::int64_t>* query_ids = nullptr,
    double distance_floor = -1.0
);

/// Stream the projected vectors: one block of queries at a time, the callback
/// receives the block's first position, its query ids and its vectors.
template<class IdxT = NarrowMoleculeIndex>
void stream_projected_neighborhood_vectors(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    const Eigen::MatrixXf& gene_emb_t,
    int n_genes,
    /// Query molecules (basis/anchor subsets); nullptr = all molecules, which
    /// is generated block by block and not materialised. 64-bit: a query ID is
    /// a molecule ID.
    const std::vector<std::int64_t>* query_ids = nullptr,
    double distance_floor = -1.0,
    int block_size = 32768,
    const std::function<void(std::int64_t, const std::vector<std::int64_t>&,
                             const Eigen::MatrixXf&)>& callback = nullptr
);

} // namespace baysor
