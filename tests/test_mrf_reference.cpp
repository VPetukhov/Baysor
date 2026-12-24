#include "test_mrf_reference.h"

#include "baysor/processing/bmm_algorithm/gene_pair_matrix.h"
#include "baysor/processing/color_utils.h"
#include "baysor/utils/general.h"
#include "baysor/utils/progress.h"
#include "baysor/utils/thread_pool.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace baysor {

using SpMat = Eigen::SparseMatrix<double>;

Eigen::MatrixXd pairwise_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph& adj_list,
    double confidence_threshold
) {
    Eigen::MatrixXd cor_mat = detail::dense_gene_pair_weights(
        genes, confidence, adj_list, nullptr, confidence_threshold);
    detail::normalize_gene_pair_weights(&cor_mat);
    return cor_mat;
}

namespace detail {

SpMat sparse_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph& adj_list,
    double confidence_threshold
) {
    SpMat x = detail::sparse_gene_pair_weights(
        genes, confidence, adj_list, nullptr, confidence_threshold);
    const std::vector<double> sum_weight = detail::sparse_gene_pair_sum_weight(x);
    detail::normalize_gene_pair_weights(&x, sum_weight);
    return x;
}

} // namespace detail

ClusteringResult cluster_molecules_on_mrf(
    const std::vector<int>& genes,   // 1-based gene IDs
    const MoleculeGraph& adj_list,
    const std::vector<double>& confidence,
    int n_clusters,
    double tolerance,
    double mrf_weight,
    int max_iters,
    bool verbose,
    const Eigen::MatrixXd* exprs_init,
    std::vector<Eigen::MatrixXd>* recorded_trajectory,
    double damping
) {
    const std::int64_t n_mols = static_cast<std::int64_t>(genes.size());
    if (n_mols == 0 || n_clusters <= 1) return {};

    // Infer n_genes from max gene ID (genes are 1-based)
    int n_genes = 0;
    for (int g : genes) if (g > n_genes) n_genes = g;
    if (n_genes == 0) return {};

    if (max_iters <= 0)
        max_iters = static_cast<int>(std::max<std::int64_t>(10000, n_mols / 200));

    // The quantile stop counts the molecules whose confidence-weighted
    // probability change is >= tolerance and stops after this many consecutive
    // iterations with at most 0.1 % of them.
    constexpr int stop_window = 21;

    // ------------------------------------------------------------------
    // Step 1: Initialize expression profiles
    //
    // If exprs_init is provided (e.g. from ICA), use it directly (after
    // normalizing rows to sum to 1).  Otherwise, fall back to Julia's
    // deterministic hash-perturbed gene-frequency initialization
    // (init_cell_type_exprs with init_mod=10000).
    // ------------------------------------------------------------------

    Eigen::MatrixXd exprs(n_clusters, n_genes);

    if (exprs_init && exprs_init->rows() == n_clusters
                   && exprs_init->cols() == n_genes) {
        // Use provided initialization directly, matching Julia's
        // init_cell_type_exprs(..., cell_type_exprs=...) fast path.
        exprs = *exprs_init;
    } else {
        // Fallback: deterministic hash perturbation of global gene frequency
        // Mirrors Julia's init_cell_type_exprs (init_mod=10000 path)
        std::vector<std::int64_t> gene_counts(static_cast<std::size_t>(n_genes), 0);
        for (int g : genes) {
            if (g >= 1 && g <= n_genes) gene_counts[static_cast<std::size_t>(g - 1)] += 1;
        }
        exprs = detail::hash_initial_profiles(gene_counts, n_clusters);
    }

    // assignment_probs[k][i] = exprs[k][gene[i]], then column-normalize
    // (matches Julia's init_assignment_probs_inner)
    Eigen::MatrixXf probs(n_clusters, n_mols);
    detail::mrf_init_probs(genes.data(), n_mols, exprs, probs.data());

    // Molecules grouped by gene in increasing molecule order (CSR), so that the
    // M-step runs in parallel over genes with the sums of a sequential pass.
    std::vector<std::int64_t> gene_mol_offsets;
    const std::vector<NarrowMoleculeIndex> gene_mols = detail::molecules_by_gene<NarrowMoleculeIndex>(
        genes, n_genes, gene_mol_offsets, [](std::size_t) { return true; });
    // exprs(k, g) = sum over the molecules of gene g of confidence * probs(k, i)
    auto accumulate_exprs = [&]() {
        parallel_for(0, n_genes, 16, [&](int g) {
            for (int k = 0; k < n_clusters; ++k) exprs(k, g) = 0.0;
            for (std::int64_t j = gene_mol_offsets[g]; j < gene_mol_offsets[g + 1]; ++j) {
                const std::size_t i = static_cast<std::size_t>(gene_mols[static_cast<size_t>(j)]);
                const double conf = confidence[i];
                for (int k = 0; k < n_clusters; ++k) {
                    exprs(k, g) += conf * probs(k, i);
                }
            }
        });
    };

    std::vector<std::uint16_t> nbr_recs;
    std::vector<double> max_diffs;
    std::vector<double> change_fracs;
    std::vector<double> above_tol_fracs;
    std::vector<std::int64_t> above_tol_counts;

    // Interactive progress bar for the EM loop (verbose + stderr is a TTY).
    std::unique_ptr<progress::Bar> progress_bar;
    if (verbose) progress_bar = std::make_unique<progress::Bar>("Molecule clustering", max_iters);

    // ------------------------------------------------------------------
    // Step 2: EM loop
    // ------------------------------------------------------------------
    int n_iters_done = 0;
    bool converged = false;
    for (int iter = 0; iter < max_iters; ++iter) {
        n_iters_done = iter + 1;
        if (recorded_trajectory != nullptr)
            recorded_trajectory->push_back(exprs);
        const detail::MrfStepStats stats = detail::mrf_e_step(
            genes.data(), confidence.data(), n_mols, adj_list, exprs, mrf_weight, tolerance,
            /*counted=*/nullptr, probs.data(), &nbr_recs, damping);

        // ---- M-step with pseudocount ----
        accumulate_exprs();
        detail::mrf_normalise_profiles(&exprs, /*pseudocount=*/true);

        // ---- Convergence check ----
        const double max_diff = stats.max_diff;
        max_diffs.push_back(max_diff);
        change_fracs.push_back(static_cast<double>(stats.changed) / static_cast<double>(n_mols));
        above_tol_counts.push_back(stats.above_tol);
        above_tol_fracs.push_back(static_cast<double>(stats.above_tol) / static_cast<double>(n_mols));

        if (verbose) {
            if (progress_bar) {
                progress_bar->set_values(fmt::format(
                    "max_diff={:.4f} share_above_tol={:.2e} change_frac={:.4f}",
                    max_diff, above_tol_fracs.back(), change_fracs.back()));
                // The quantile stop ends the EM at the earliest after
                // stop_window more iterations: keep the bar's total there
                // instead of at the (100x larger) cap.
                progress_bar->set_total(iter + 1 + stop_window);
                progress_bar->update(iter + 1);
            }
            if (iter % 100 == 0 &&
                spdlog::default_logger_raw()->should_log(spdlog::level::debug)) {
                spdlog::debug("  Clustering iter {:4d}: max_diff={:.4f}, share_above_tol={:.2e}, change_frac={:.4f}",
                              iter + 1, max_diff, above_tol_fracs.back(), change_fracs.back());
            }
        }

        // Stop after stop_window consecutive iterations in which at most 0.1 %
        // of the molecules changed by >= tolerance (the max may stay above it).
        if (detail::mrf_quantile_stop_reached(above_tol_counts, n_mols, stop_window)) {
            converged = true;
            if (verbose)
                spdlog::info("Clustering converged after {} iterations. Max diff: {:.4f}. Share changed by >= {}: {:.2e}",
                             iter + 1, max_diff, tolerance, above_tol_fracs.back());
            break;
        }
    }

    if (progress_bar) {
        progress_bar->finish(n_iters_done,
            max_diffs.empty()
                ? std::string()
                : fmt::format("max_diff={:.4f} share_above_tol={:.2e} change_frac={:.4f}",
                              max_diffs.back(), above_tol_fracs.back(), change_fracs.back()));
    }

    if (verbose && !max_diffs.empty()) {
        spdlog::info("Clustering stopped after {} iterations. Max diff: {:.4f}. "
                     "Share changed by >= {}: {:.2e}. Converged: {}",
                     n_iters_done, max_diffs.back(), tolerance,
                     above_tol_fracs.back(), converged ? "true" : "false");
    }

    // ---- Final M-step without pseudocount ----
    accumulate_exprs();
    detail::mrf_normalise_profiles(&exprs, /*pseudocount=*/false);

    // ---- Hard assignment: 1-based cluster IDs ----
    std::vector<int> assignment(static_cast<std::size_t>(n_mols));
    parallel_for_static(0, n_mols, [&](std::int64_t i) {
        assignment[static_cast<std::size_t>(i)] = detail::mrf_label(probs.data(), n_clusters, i);
    });

    ClusteringResult result{
        std::move(exprs),
        std::move(assignment),
        std::move(probs),
        std::move(max_diffs),
        std::move(change_fracs)
    };
    result.above_tol_fracs = std::move(above_tol_fracs);
    result.stop_tolerance = tolerance;
    result.stop_window = stop_window;
    result.converged = converged;
    result.stop_iteration = n_iters_done;
    result.stopped_at_max_iters = !converged && n_iters_done >= max_iters;
    return result;
}

// Port of Julia's DataFrame-based wrapper for cluster_molecules_on_mrf:
// FastICA of the gene co-occurrence matrix initialises the EM, with the hash
// initialisation as fallback if ICA throws.
ClusteringResult cluster_molecules_ica(
    const std::vector<int>& genes,
    const MoleculeGraph& adj_list,
    const std::vector<double>& confidence,
    int n_clusters,
    double tolerance,
    double mrf_weight,
    int max_iters,
    bool verbose,
    int dense_whitening_max_genes,
    std::vector<Eigen::MatrixXd>* recorded_trajectory,
    double damping
) {
    if (n_clusters <= 1) return {};

    int n_genes = 0;
    for (int g : genes) if (g > n_genes) n_genes = g;

    // Gene co-occurrence matrix (n_genes × n_genes, 0-based genes) and its
    // FastICA unmixing matrix (n_genes × n_clusters). Large panels use a
    // sparse matrix (on whole-transcriptome panels ~0.1 % of the gene pairs
    // are neighbours) and the truncated whitening, as the dense one is cubic
    // in the number of genes.
    const bool truncated = n_genes > dense_whitening_max_genes;
    Eigen::MatrixXd cor_mat;
    SpMat sparse_cor_mat;
    if (truncated) {
        sparse_cor_mat = detail::sparse_gene_spatial_cor(genes, confidence, adj_list);
        if (verbose)
            spdlog::info("ICA whitening: truncated eigen-decomposition ({} genes > {}, {} non-zero co-occurrences).",
                         n_genes, dense_whitening_max_genes, sparse_cor_mat.nonZeros());
    } else {
        cor_mat = pairwise_gene_spatial_cor(genes, confidence, adj_list);
    }

    Eigen::MatrixXd initial = truncated
        ? detail::ica_initial_profiles(sparse_cor_mat, n_genes, n_clusters, verbose)
        : detail::ica_initial_profiles(cor_mat, n_genes, n_clusters, verbose);
    std::unique_ptr<Eigen::MatrixXd> exprs_init_ptr;
    if (initial.size() > 0)
        exprs_init_ptr = std::make_unique<Eigen::MatrixXd>(std::move(initial));

    // The gene-pair matrices are not read by the EM: release them (and return
    // the pages of their construction to the OS) before its arrays exist.
    cor_mat = Eigen::MatrixXd();
    SpMat().swap(sparse_cor_mat);
    release_free_heap();

    // Core EM with ICA init (or nullptr → hash fallback)
    return cluster_molecules_on_mrf(
        genes, adj_list, confidence,
        n_clusters, tolerance, mrf_weight, max_iters, verbose,
        exprs_init_ptr.get(), recorded_trajectory, damping
    );
}

} // namespace baysor
