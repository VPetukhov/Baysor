#pragma once

#include <vector>
#include <functional>
#include <Eigen/Dense>
#include <Eigen/Sparse>

namespace baysor {

/// Gene categories of the neighborhood composition vectors (NCVs) of a model
/// gene view. Molecules whose gene is hidden (id 0, built-in gene filter or
/// --gene-map) form one extra category appended to the model labels, so they
/// take part in the composition instead of being skipped.
struct NcvGeneCategories {
    int n_labels = 0;      ///< model gene labels
    int n_categories = 0;  ///< NCV rows: labels, plus the NA category when present
    int na_category = -1;  ///< row of the NA category (-1: NA molecules are skipped)
    int n_na_molecules = 0;
};

/// Categories of @p model_genes (1-based model labels, 0 = NA) whose model has
/// @p n_model_labels labels. Without NA molecules n_categories == n_labels and
/// na_category == -1, so nothing changes. A geometry-only model (no labels) has
/// no NCV categories at all.
NcvGeneCategories ncv_gene_categories(const std::vector<int>& model_genes, int n_model_labels);

/// Build sparse neighborhood count matrix: n_genes x n_molecules
/// For each molecule, counts genes among its K nearest neighbors.
/// With @p na_category >= 0, molecules with gene id 0 (NA) are counted in that
/// extra row instead of being skipped; @p n_genes must then cover it.
Eigen::SparseMatrix<float> neighborhood_count_matrix(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    int n_genes = -1,
    const std::vector<double>* confidences = nullptr,
    bool normalize_by_dist = true,
    bool normalize = true,
    int na_category = -1
);

Eigen::SparseMatrix<float> neighborhood_count_matrix_subset(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const std::vector<int>& query_ids,
    int k,
    int n_genes = -1,
    const std::vector<double>* confidences = nullptr,
    bool normalize_by_dist = true,
    bool normalize = true,
    double distance_floor = -1.0,
    int na_category = -1
);

double neighborhood_distance_floor(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>* query_ids = nullptr
);

/// Estimate gene vectors via randomized indexing.
/// Returns n_components x n_molecules (per_molecule=true) or n_components x n_genes matrix.
/// Kept as float throughout to avoid materializing a dense copy of the large sparse input.
Eigen::MatrixXf estimate_gene_vectors(
    const Eigen::SparseMatrix<float>& count_matrix,
    const std::vector<int>& gene_ids,
    int n_components,
    const std::string& method = "ri",
    bool per_molecule = false
);

Eigen::MatrixXf project_gene_vectors(
    const Eigen::MatrixXf& gene_emb_t,
    const Eigen::SparseMatrix<float>& count_matrix
);

Eigen::MatrixXf project_neighborhood_vectors(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    const Eigen::MatrixXf& gene_emb_t,
    int n_genes = -1,
    const std::vector<int>* query_ids = nullptr,
    const std::vector<double>* confidences = nullptr,
    bool normalize_by_dist = true,
    bool normalize = true,
    double distance_floor = -1.0,
    bool log_transform = false,
    int na_category = -1
);

void stream_projected_neighborhood_vectors(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    const Eigen::MatrixXf& gene_emb_t,
    int n_genes = -1,
    const std::vector<int>* query_ids = nullptr,
    const std::vector<double>* confidences = nullptr,
    bool normalize_by_dist = true,
    bool normalize = true,
    double distance_floor = -1.0,
    bool log_transform = false,
    int block_size = 32768,
    const std::function<void(int, const std::vector<int>&, const Eigen::MatrixXf&)>& callback = nullptr,
    int na_category = -1
);

} // namespace baysor
