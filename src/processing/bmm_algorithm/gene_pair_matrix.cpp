#include "baysor/processing/bmm_algorithm/gene_pair_matrix.h"

#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/utils/thread_pool.h"

#include <algorithm>
#include <cmath>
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

namespace detail {

using SpMat = Eigen::SparseMatrix<double>;

template<class IdxT>
Eigen::SparseMatrix<double> sparse_gene_pair_weights(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<std::uint8_t>* core,
    double confidence_threshold,
    int n_genes_arg
) {
    const std::int64_t n = static_cast<std::int64_t>(genes.size());
    const int n_genes = n_genes_arg > 0
        ? n_genes_arg : *std::max_element(genes.begin(), genes.end());

    // Source molecules above the confidence threshold, grouped by gene in
    // molecule order. With `core` only core sources are used.
    auto skipped = [&](std::int64_t i) {
        return confidence[static_cast<std::size_t>(i)] < confidence_threshold ||
               genes[static_cast<std::size_t>(i)] <= 0;
    };
    auto source_skipped = [&](std::int64_t i) {
        return skipped(i) || (core != nullptr && !(*core)[static_cast<std::size_t>(i)]);
    };
    std::vector<std::int64_t> gene_offsets;
    const std::vector<IdxT> mols_by_gene = detail::molecules_by_gene<IdxT>(
        genes, n_genes, gene_offsets,
        [&](std::size_t gi) { return !source_skipped(static_cast<std::int64_t>(gi)); });

    // Row g2 (the column g2 of the transpose): summed neighbour edge weights
    // per neighbour gene, accumulated in the same order as the dense builder,
    // into a per-worker dense scratch row; only the touched genes are stored.
    std::vector<std::vector<int>> row_genes(n_genes);
    std::vector<std::vector<double>> row_vals(n_genes);
    std::vector<std::vector<double>> scratch(thread_pool_size());
    std::vector<std::vector<int>> marks(thread_pool_size());
    parallel_for(0, n_genes, 1, [&](int g2, int w) {
        auto& row = scratch[w];
        auto& mark = marks[w];
        if (row.empty()) {
            row.assign(n_genes, 0.0);
            mark.assign(n_genes, -1);
        }
        auto& touched = row_genes[g2];
        for (std::int64_t j = gene_offsets[g2]; j < gene_offsets[g2 + 1]; ++j) {
            const std::int64_t gi = mols_by_gene[static_cast<std::size_t>(j)];
            auto on_neighbor = [&](std::int64_t nb, double w) {
                if (skipped(nb)) return;
                const int g1 = genes[static_cast<std::size_t>(nb)] - 1;
                if (mark[g1] != g2) {
                    mark[g1] = g2;
                    row[g1] = 0.0;
                    touched.push_back(g1);
                }
                row[g1] += w;
            };
            adj_list.for_each_neighbor(gi, adj_list.cursor(gi), on_neighbor);
        }
        std::sort(touched.begin(), touched.end());
        auto& vals = row_vals[g2];
        vals.reserve(touched.size());
        for (int g1 : touched) vals.push_back(row[g1]);
    });

    // CSC of the transpose (column g2 = row g2), then the matrix itself.
    SpMat x_t(n_genes, n_genes);
    {
        size_t nnz = 0;
        for (const auto& r : row_genes) nnz += r.size();
        x_t.resizeNonZeros(static_cast<Eigen::Index>(nnz));
        Eigen::Index pos = 0;
        for (int g2 = 0; g2 < n_genes; ++g2) {
            std::copy(row_genes[g2].begin(), row_genes[g2].end(), x_t.innerIndexPtr() + pos);
            std::copy(row_vals[g2].begin(), row_vals[g2].end(), x_t.valuePtr() + pos);
            pos += static_cast<Eigen::Index>(row_genes[g2].size());
            x_t.outerIndexPtr()[g2 + 1] = static_cast<SpMat::StorageIndex>(pos);
            std::vector<int>().swap(row_genes[g2]);
            std::vector<double>().swap(row_vals[g2]);
        }
    }
    return x_t.transpose();
}

std::vector<double> sparse_gene_pair_sum_weight(const Eigen::SparseMatrix<double>& matrix) {
    const int n_genes = static_cast<int>(matrix.rows());
    std::vector<double> row_sum(n_genes, 0.0);
    std::vector<double> col_sum(n_genes, 0.0);
    for (int g = 0; g < n_genes; ++g) {
        for (SpMat::InnerIterator it(matrix, g); it; ++it) {
            col_sum[static_cast<std::size_t>(g)] += it.value();
            row_sum[static_cast<std::size_t>(it.row())] += it.value();
        }
    }
    std::vector<double> sum_weight(n_genes, 0.0);
    for (int g = 0; g < n_genes; ++g)
        sum_weight[static_cast<std::size_t>(g)] =
            row_sum[static_cast<std::size_t>(g)] + col_sum[static_cast<std::size_t>(g)];
    return sum_weight;
}

void normalize_gene_pair_weights(Eigen::SparseMatrix<double>* matrix,
                                 const std::vector<double>& sum_weight) {
    const int n_genes = static_cast<int>(matrix->cols());
    parallel_for(0, n_genes, 64, [&](int c) {
        for (SpMat::InnerIterator it(*matrix, c); it; ++it)
            it.valueRef() /= std::max(std::sqrt(sum_weight[static_cast<std::size_t>(it.row())] *
                                               sum_weight[static_cast<std::size_t>(c)]), 0.1);
    });
}
} // namespace detail

template Eigen::MatrixXd detail::dense_gene_pair_weights<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<std::uint8_t>*, double, int);
template Eigen::MatrixXd detail::dense_gene_pair_weights<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<std::uint8_t>*, double, int);

template Eigen::SparseMatrix<double> detail::sparse_gene_pair_weights<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    const std::vector<std::uint8_t>*, double, int);
template Eigen::SparseMatrix<double> detail::sparse_gene_pair_weights<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&, const MoleculeGraph<WideMoleculeIndex>&,
    const std::vector<std::uint8_t>*, double, int);

} // namespace baysor
