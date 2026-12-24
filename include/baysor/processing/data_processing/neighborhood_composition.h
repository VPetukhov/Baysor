#pragma once

#include <cstdint>
#include <vector>
#include <functional>
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "baysor/data_loading/gene_map.h"
#include "baysor/processing/models/molecule_index.h"

namespace baysor {

/// Gene categories of the neighbourhood composition vectors (NCVs) of a model
/// gene view. Molecules whose gene is hidden (model id 0: the built-in gene
/// filter or --gene-map) form one extra category after the model labels, so
/// they take part in the composition instead of being skipped. Only NCVs do
/// this: every other model part reads a hidden gene as missing.
struct NcvGeneCategories {
    int n_labels = 0;       ///< model gene labels
    int n_categories = 0;   ///< NCV rows: the labels, plus the NA category when present
    int na_category = -1;   ///< 0-based row of the NA category (-1: no hidden molecules)
    std::int64_t n_na_molecules = 0;
};

/// Without hidden molecules n_categories == n_model_labels, so nothing
/// changes. A geometry-only model (no labels) has no NCV categories at all.
NcvGeneCategories ncv_gene_categories(int n_model_labels, std::int64_t n_na_molecules);

/// The same for a gene table under a view: `gene_counts` holds the molecules of
/// every original gene (index id - 1).
NcvGeneCategories ncv_gene_categories(const GeneView& view,
                                      const std::vector<std::int64_t>& gene_counts);

/// The gene ids the NCV functions below take, from model ids (1-based, 0 = NA):
/// a hidden gene gets the id of the NA category (stays 0 without one).
std::vector<int> ncv_gene_ids(const std::vector<int>& model_genes,
                              const NcvGeneCategories& categories);

/// The same in place from original gene ids under `view`; without an active
/// view the genes stay.
void to_ncv_gene_ids(std::vector<int>& genes, const GeneView& view,
                     const NcvGeneCategories& categories);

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
