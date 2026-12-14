#include "baysor/processing/bmm_algorithm/gene_structure.h"
#include "baysor/processing/bmm_algorithm/gene_pair_matrix.h"
#include "baysor/processing/data_processing/umap_wrappers.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/utils/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace baysor {

template<class IdxT>
Eigen::MatrixXd pairwise_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    double confidence_threshold
) {
    Eigen::MatrixXd cor_mat = detail::dense_gene_pair_weights<IdxT>(
        genes, confidence, adj_list, nullptr, confidence_threshold);
    detail::normalize_gene_pair_weights(&cor_mat);
    return cor_mat;
}

template<class IdxT>
GeneStructureEmbedding estimate_gene_structure_embedding(
    const std::vector<int>& genes,
    const std::vector<std::string>& gene_names,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    int seed
) {
    int n_genes = static_cast<int>(gene_names.size());
    // No genes (a crop that leaves zero molecules): nothing to embed.
    if (n_genes == 0) return {};

    // Sized by the gene names, not by the largest gene id seen: a window can
    // hold no molecules of the highest-numbered genes (or none at all).
    Eigen::MatrixXd cor_mat = detail::dense_gene_pair_weights<IdxT>(
        genes, confidence, adj_list, nullptr, /*confidence_threshold=*/0.95, n_genes);
    detail::normalize_gene_pair_weights(&cor_mat);

    // Convert correlation to distance, matching Julia:
    //   p_dists = 1 - clamp(cor, min_cor, max_cor) / max_cor
    // The two order statistics are taken on the positive values only: the 99th
    // percentile of the whole matrix is one of them when it is positive.
    const std::size_t n_all = static_cast<std::size_t>(cor_mat.size());
    std::vector<double> pos_vals;
    pos_vals.reserve(n_all);
    for (std::size_t k = 0; k < n_all; ++k) if (cor_mat.data()[k] > 0) pos_vals.push_back(cor_mat.data()[k]);

    double min_cor = 0.0, max_cor = 1.0;
    if (!pos_vals.empty()) {
        const std::size_t n_pos = pos_vals.size();
        const std::size_t idx001 = static_cast<std::size_t>(0.001 * (n_pos - 1));
        const std::size_t idx99 = static_cast<std::size_t>(0.99 * (n_all - 1));
        std::nth_element(pos_vals.begin(), pos_vals.begin() + static_cast<std::ptrdiff_t>(idx001), pos_vals.end());
        min_cor = pos_vals[idx001] / 5.0;
        max_cor = 1e-10;
        if (idx99 >= n_all - n_pos) {  // the 99th percentile is a positive correlation
            const std::size_t k = idx99 - (n_all - n_pos);
            std::nth_element(pos_vals.begin(), pos_vals.begin() + static_cast<std::ptrdiff_t>(k), pos_vals.end());
            max_cor = std::max(pos_vals[k], 1e-10);
        }
    }

    for (int ci = 0; ci < n_genes; ++ci) {
        for (int ri = 0; ri < n_genes; ++ri) {
            const double c = std::max(std::min(cor_mat(ri, ci), max_cor), min_cor);
            cor_mat(ri, ci) = 1.0 - c / max_cor;
        }
    }
    cor_mat.diagonal().setZero();

    int k = std::max(std::min(15, n_genes / 2), 2);
    Eigen::MatrixXd emb = umap_embed_precomputed(cor_mat, 2, k, 5000, seed);

    // Molecule counts per gene (for marker size, matching Julia's log(count_array)).
    std::vector<int> counts(n_genes, 0);
    for (int g : genes) {
        int gi = g - 1;
        if (gi >= 0 && gi < n_genes) counts[gi]++;
    }

    GeneStructureEmbedding result;
    result.x.resize(n_genes);
    result.y.resize(n_genes);
    result.gene_names = gene_names;
    result.marker_sizes.resize(n_genes);
    for (int i = 0; i < n_genes; ++i) {
        result.x[i]            = emb(0, i);
        result.y[i]            = emb(1, i);
        result.marker_sizes[i] = std::log(static_cast<double>(std::max(counts[i], 1)));
    }
    return result;
}

template Eigen::MatrixXd pairwise_gene_spatial_cor<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<NarrowMoleculeIndex>&, double);
template Eigen::MatrixXd pairwise_gene_spatial_cor<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<WideMoleculeIndex>&, double);
template GeneStructureEmbedding estimate_gene_structure_embedding<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<std::string>&, const std::vector<double>&,
    const MoleculeGraph<NarrowMoleculeIndex>&, int);
template GeneStructureEmbedding estimate_gene_structure_embedding<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<std::string>&, const std::vector<double>&,
    const MoleculeGraph<WideMoleculeIndex>&, int);

} // namespace baysor
