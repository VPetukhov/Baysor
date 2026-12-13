#pragma once

// The gene-pair matrix of the MRF ICA start, in the two forms the clustering
// uses: the dense matrix (pairwise_gene_spatial_cor) and the sparse matrix
// with only the gene pairs that are neighbours somewhere. The builders return
// the raw summed edge weights; `normalize_*` divides every entry by
// max(sqrt(sum_weight[row] x sum_weight[col]), 0.1), sum_weight being a gene's
// row sum plus column sum. The chunked fit sums the raw matrices over the
// chunks' core molecules and normalises the piece's sum once.

#include "baysor/processing/models/molecule_graph.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cstdint>
#include <vector>

namespace baysor {
namespace detail {

/// Raw dense gene-pair weights: row g2 sums the edge weights from the source
/// molecules of gene g2 (confidence >= `confidence_threshold`) to their
/// neighbours of gene g1. With `core` only core source molecules are used;
/// neighbours are always used when confident.
template<class IdxT = NarrowMoleculeIndex>
Eigen::MatrixXd dense_gene_pair_weights(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<std::uint8_t>* core = nullptr,
    double confidence_threshold = 0.95,
    int n_genes = 0
);

/// Normalisation of a raw dense gene-pair matrix, in place.
void normalize_gene_pair_weights(Eigen::MatrixXd* matrix);

/// Raw sparse gene-pair weights (only touched pairs stored).
template<class IdxT = NarrowMoleculeIndex>
Eigen::SparseMatrix<double> sparse_gene_pair_weights(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<std::uint8_t>* core = nullptr,
    double confidence_threshold = 0.95,
    int n_genes = 0
);

/// The `sum_weight` vector of the sparse normalisation: row sum plus column
/// sum of the raw matrix, per gene.
std::vector<double> sparse_gene_pair_sum_weight(const Eigen::SparseMatrix<double>& matrix);

/// Normalisation of a raw sparse gene-pair matrix, in place.
void normalize_gene_pair_weights(Eigen::SparseMatrix<double>* matrix,
                                 const std::vector<double>& sum_weight);

extern template Eigen::MatrixXd dense_gene_pair_weights<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<std::uint8_t>*, double, int);
extern template Eigen::MatrixXd dense_gene_pair_weights<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<std::uint8_t>*, double, int);
extern template Eigen::SparseMatrix<double> sparse_gene_pair_weights<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<std::uint8_t>*, double, int);
extern template Eigen::SparseMatrix<double> sparse_gene_pair_weights<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<std::uint8_t>*, double, int);

} // namespace detail
} // namespace baysor
