#include "baysor/processing/bmm_algorithm/gene_pair_matrix.h"
#include "baysor/utils/thread_pool.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace baysor {

template<class IdxT>
Eigen::MatrixXd detail::dense_gene_pair_weights(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<std::uint8_t>* core,
    double confidence_threshold,
    int n_genes_arg
) {
    const std::int64_t n = static_cast<std::int64_t>(genes.size());
    // No molecules means no genes to take a maximum of (a crop can leave none).
    const int n_genes = n_genes_arg > 0 ? n_genes_arg
        : (genes.empty() ? 0 : *std::max_element(genes.begin(), genes.end()));  // 1-based max

    Eigen::MatrixXd cor_mat = Eigen::MatrixXd::Zero(n_genes, n_genes);
    std::vector<int> counts_per_gene(n_genes, 0);
    for (std::int64_t gi = 0; gi < n; ++gi) {
        if (confidence[static_cast<std::size_t>(gi)] < confidence_threshold) continue;
        if (core != nullptr && !(*core)[static_cast<std::size_t>(gi)]) continue;
        const int g = genes[static_cast<std::size_t>(gi)] - 1;
        if (g >= 0 && g < n_genes) counts_per_gene[g]++;
    }

    std::vector<std::vector<IdxT>> mols_by_gene(n_genes);
    for (int g = 0; g < n_genes; ++g) mols_by_gene[g].reserve(counts_per_gene[g]);
    for (std::int64_t gi = 0; gi < n; ++gi) {
        if (confidence[static_cast<std::size_t>(gi)] < confidence_threshold) continue;
        if (core != nullptr && !(*core)[static_cast<std::size_t>(gi)]) continue;
        const int g = genes[static_cast<std::size_t>(gi)] - 1;
        if (g >= 0 && g < n_genes) mols_by_gene[g].push_back(static_cast<IdxT>(gi));
    }

    // Build the correlation matrix row-by-row. This avoids keeping one dense
    // n_genes x n_genes accumulation matrix per worker.
    std::vector<Eigen::VectorXd> row_buf(thread_pool_size(), Eigen::VectorXd::Zero(n_genes));
    parallel_for(0, n_genes, 1, [&](int g2, int ti) {
        auto& row = row_buf[ti];
        row.setZero();
        for (IdxT gi : mols_by_gene[g2]) {
            auto on_neighbor = [&](std::int64_t nbi, double w) {
                const std::size_t nb = static_cast<std::size_t>(nbi);
                if (confidence[nb] < confidence_threshold) return;
                const int g1 = genes[nb] - 1;
                if (g1 < 0 || g1 >= n_genes) return;
                row[g1] += w;
            };
            adj_list.for_each_neighbor(gi, adj_list.cursor(gi), on_neighbor);
        }
        cor_mat.row(g2) = row.transpose();
    });
    return cor_mat;
}

void detail::normalize_gene_pair_weights(Eigen::MatrixXd* matrix) {
    Eigen::MatrixXd& cor_mat = *matrix;
    const int n_genes = static_cast<int>(cor_mat.rows());
    std::vector<double> sum_weight(n_genes, 0.0);
    parallel_for_static(0, n_genes, [&](int g) {
        sum_weight[g] = cor_mat.row(g).sum() + cor_mat.col(g).sum();
    });

    for (int ci = 0; ci < n_genes; ++ci) {
        for (int ri = 0; ri < n_genes; ++ri) {
            double denom = std::sqrt(sum_weight[ri] * sum_weight[ci]);
            cor_mat(ri, ci) /= std::max(denom, 0.1);
        }
    }
}

template Eigen::MatrixXd detail::dense_gene_pair_weights<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<std::uint8_t>*, double, int);
template Eigen::MatrixXd detail::dense_gene_pair_weights<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<std::uint8_t>*, double, int);

} // namespace baysor
