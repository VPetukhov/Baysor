#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/utils/general.h"
#include "baysor/utils/progress.h"
#include "baysor/utils/thread_pool.h"

#include <Eigen/Dense>
#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace baysor {

namespace detail {

bool mrf_quantile_stop_reached(const std::vector<std::int64_t>& above_tol_counts,
                               std::int64_t n_mols, int window) {
    if (n_mols <= 0 || window <= 0 ||
        above_tol_counts.size() < static_cast<size_t>(window)) {
        return false;
    }
    // Count <= 0.1 % of the molecules, compared as integers: floor(n / 1000).
    const std::int64_t max_count = n_mols / 1000;
    const size_t begin = above_tol_counts.size() - static_cast<size_t>(window);
    for (size_t t = begin; t < above_tol_counts.size(); ++t) {
        if (above_tol_counts[t] > max_count) return false;
    }
    return true;
}

std::uint16_t mrf_quantise(float p) {
    constexpr std::uint16_t max_level = std::numeric_limits<std::uint16_t>::max();
    if (!(p > 0.0f)) return 0;  // also NaN
    if (p >= 1.0f) return max_level;
    return static_cast<std::uint16_t>(static_cast<double>(p) * max_level + 0.5);
}

Eigen::MatrixXd hash_initial_profiles(const std::vector<std::int64_t>& gene_counts,
                                      int n_clusters) {
    const int n_genes = static_cast<int>(gene_counts.size());
    std::vector<double> gene_freq(gene_counts.begin(), gene_counts.end());
    std::int64_t n_valid = 0;
    for (std::int64_t c : gene_counts) n_valid += c;
    if (n_valid > 0) for (double& f : gene_freq) f /= static_cast<double>(n_valid);

    Eigen::MatrixXd exprs(n_clusters, n_genes);
    // Julia's init_cell_type_exprs (init_mod=10000 path).
    constexpr int init_mod = 10000;
    for (int k = 0; k < n_clusters; ++k) {
        double row_sum = 0.0;
        for (int g = 0; g < n_genes; ++g) {
            std::size_t h = std::hash<long long>{}(
                static_cast<long long>(g + 1) *
                static_cast<long long>((k + 1) * (k + 1)));
            double noise = static_cast<double>(h % init_mod) / 100000.0;
            exprs(k, g) = gene_freq[g] * (0.95 + noise);
            row_sum += exprs(k, g);
        }
        // Pseudocount smoothing matching Julia: (x + 1) / (sum(x) + 1)
        double norm = row_sum + 1.0;
        for (int g = 0; g < n_genes; ++g)
            exprs(k, g) = (exprs(k, g) + 1.0) / norm;
    }
    return exprs;
}

void mrf_init_probs(const int* genes, std::int64_t n, const Eigen::MatrixXd& exprs,
                    float* probs) {
    const int n_clusters = static_cast<int>(exprs.rows());
    parallel_for_static(0, n, [&](std::int64_t i) {
        float* p = probs + static_cast<std::size_t>(i) * static_cast<std::size_t>(n_clusters);
        const int g0 = genes[i] - 1;
        double col_sum = 0.0;
        for (int k = 0; k < n_clusters; ++k) {
            const double v = (g0 >= 0) ? exprs(k, g0) : (1.0 / n_clusters);
            p[k] = static_cast<float>(v);
            col_sum += v;
        }
        if (col_sum > 1e-100)
            for (int k = 0; k < n_clusters; ++k) p[k] /= col_sum;
        else
            for (int k = 0; k < n_clusters; ++k) p[k] = 1.0 / n_clusters;
    });
}

template<class IdxT>
MrfStepStats mrf_e_step(const int* genes, const double* confidence, std::int64_t n,
                        const MoleculeGraph<IdxT>& graph, const Eigen::MatrixXd& exprs,
                        double mrf_weight, double tolerance, const std::uint8_t* counted,
                        float* probs, std::vector<std::uint16_t>* nbr_recs_buffer) {
    MrfStepStats stats;
    if (n == 0) return stats;
    const int n_clusters = static_cast<int>(exprs.rows());
    const std::size_t k_n = static_cast<std::size_t>(n_clusters);

    // The neighbours' previous probabilities as a 16-bit copy (level =
    // round(65535 p)) whose per-molecule record starts with the confidence (a
    // double): a neighbour visit reads one cache line. Records are 8-byte
    // aligned, the levels padded to a multiple of 4 slots.
    constexpr double copy_levels = std::numeric_limits<std::uint16_t>::max();
    constexpr std::size_t conf_slots = sizeof(double) / sizeof(std::uint16_t);
    const std::size_t rec_len = conf_slots + (k_n + conf_slots - 1) / conf_slots * conf_slots;
    std::vector<std::uint16_t>& nbr_recs = *nbr_recs_buffer;
    if (nbr_recs.size() < rec_len * static_cast<std::size_t>(n))
        nbr_recs.resize(rec_len * static_cast<std::size_t>(n));
    parallel_for_static(0, n, [&](std::int64_t i) {
        std::uint16_t* rec = nbr_recs.data() + static_cast<std::size_t>(i) * rec_len;
        std::memcpy(rec, &confidence[i], sizeof(double));
        for (int k = 0; k < n_clusters; ++k)
            rec[conf_slots + static_cast<std::size_t>(k)] =
                mrf_quantise(probs[static_cast<std::size_t>(i) * k_n + static_cast<std::size_t>(k)]);
    });

    // The statistics per fixed 512-row block: the reductions (a maximum and
    // counts) are exact, so they do not depend on the thread count.
    constexpr std::int64_t mol_chunk = 512;
    const std::size_t n_blocks = static_cast<std::size_t>((n + mol_chunk - 1) / mol_chunk);
    std::vector<MrfStepStats> block_stats(n_blocks);
    const std::size_t workers = static_cast<std::size_t>(thread_pool_size());
    std::vector<std::vector<double>> new_probs(workers, std::vector<double>(k_n));
    // Per worker, one molecule's neighbours: edge weight x neighbour
    // confidence, and the neighbour ids.
    const std::size_t max_degree = static_cast<std::size_t>(graph.max_degree());
    std::vector<std::vector<double>> nb_weights(workers, std::vector<double>(max_degree));
    std::vector<std::vector<IdxT>> nb_ids_scratch(workers, std::vector<IdxT>(max_degree));

    run_parallel_chunks(0, n, mol_chunk, Scheduling::Dynamic,
                        [&](std::int64_t begin, std::int64_t end, int worker) {
        MrfStepStats local;
        double* p_new = new_probs[static_cast<std::size_t>(worker)].data();
        double* nb_wt = nb_weights[static_cast<std::size_t>(worker)].data();
        IdxT* nb_ids = nb_ids_scratch[static_cast<std::size_t>(worker)].data();
        typename MoleculeGraph<IdxT>::Cursor cursor = graph.cursor(begin);
        for (std::int64_t i = begin; i < end; ++i) {
            const int g0 = genes[i] - 1;  // < 0: no gene
            std::int64_t n_nb = 0;
            graph.for_each_neighbor(i, cursor, [&](IdxT nb, double w) {
                double nb_conf;
                std::memcpy(&nb_conf, nbr_recs.data() + static_cast<std::size_t>(nb) * rec_len,
                            sizeof(double));
                nb_ids[n_nb] = nb;
                nb_wt[n_nb] = w * nb_conf;
                ++n_nb;
            });
            graph.advance(cursor, i);

            double col_sum = 0.0;
            for (int k = 0; k < n_clusters; ++k) {
                // The MRF term: the weighted sum of the neighbours' previous
                // probabilities. Level 0 adds nothing, which replaces the
                // 1e-5 cut-off of the double values.
                double c_d = 0.0;
                for (std::int64_t j = 0; j < n_nb; ++j) {
                    const std::uint16_t level = nbr_recs[
                        static_cast<std::size_t>(nb_ids[j]) * rec_len + conf_slots +
                        static_cast<std::size_t>(k)];
                    c_d += nb_wt[j] * level;
                }
                const double mrf_prior = std::exp(mrf_weight * (c_d / copy_levels));
                const double expr_ll = (g0 >= 0) ? exprs(k, g0) : 1.0;
                p_new[k] = expr_ll * mrf_prior;
                col_sum += p_new[k];
            }
            if (col_sum > 1e-100) {
                for (int k = 0; k < n_clusters; ++k) p_new[k] /= col_sum;
            } else {
                for (int k = 0; k < n_clusters; ++k) p_new[k] = 1.0 / n_clusters;
            }

            // The largest confidence-weighted change of this molecule; probs
            // still holds its previous value.
            const double conf = confidence[i];
            float* p = probs + static_cast<std::size_t>(i) * k_n;
            double mol_max = 0.0;
            for (int k = 0; k < n_clusters; ++k) {
                const double d = std::abs(p_new[k] - p[k]) * conf;
                if (d > mol_max) mol_max = d;
                p[k] = static_cast<float>(p_new[k]);
            }
            const bool is_counted = counted == nullptr || counted[i] != 0;
            if (mol_max > local.max_diff) local.max_diff = mol_max;
            if (mol_max > 1e-7 && is_counted) ++local.changed;
            if (mol_max >= tolerance) {
                ++local.above_tol;
                if (is_counted) ++local.above_tol_counted;
            }
        }
        block_stats[static_cast<std::size_t>(begin / mol_chunk)] = local;
    });

    for (const MrfStepStats& b : block_stats) {
        stats.max_diff = std::max(stats.max_diff, b.max_diff);
        stats.changed += b.changed;
        stats.above_tol += b.above_tol;
        stats.above_tol_counted += b.above_tol_counted;
    }
    return stats;
}

template MrfStepStats mrf_e_step<NarrowMoleculeIndex>(
    const int*, const double*, std::int64_t, const MoleculeGraph<NarrowMoleculeIndex>&,
    const Eigen::MatrixXd&, double, double, const std::uint8_t*, float*,
    std::vector<std::uint16_t>*);
template MrfStepStats mrf_e_step<WideMoleculeIndex>(
    const int*, const double*, std::int64_t, const MoleculeGraph<WideMoleculeIndex>&,
    const Eigen::MatrixXd&, double, double, const std::uint8_t*, float*,
    std::vector<std::uint16_t>*);

void mrf_normalise_profiles(Eigen::MatrixXd* exprs, bool pseudocount) {
    for (Eigen::Index k = 0; k < exprs->rows(); ++k) {
        const double row_sum = exprs->row(k).sum();
        if (!pseudocount && !(row_sum > 0)) continue;
        const double norm = pseudocount ? row_sum + 1.0 : row_sum;
        for (Eigen::Index g = 0; g < exprs->cols(); ++g)
            (*exprs)(k, g) = pseudocount ? ((*exprs)(k, g) + 1.0) / norm : (*exprs)(k, g) / norm;
    }
}

} // namespace detail

// ============================================================================
// cluster_molecules_on_mrf — categorical variant
// ============================================================================
//
// Port of Julia's cluster_molecules_on_mrf (molecule_clustering.jl)
// using the CatMixture (categorical gene-expression) mixture model.
//
// Layout conventions (matching Julia):
//   exprs            : n_clusters × n_genes    (row = cluster, col = gene)
//   assignment_probs : n_clusters × n_molecules (row = cluster, col = mol)
//   genes            : 1-based (0 = missing/unknown gene, skip)
//
// Optional exprs_init: pre-computed n_clusters × n_genes expression profiles
// (e.g. from ICA). When nullptr, falls back to deterministic hash perturbation.

template<class IdxT>
ClusteringResult cluster_molecules_on_mrf(
    const std::vector<int>& genes,   // 1-based gene IDs
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<double>& confidence,
    int n_clusters,
    double tolerance,
    double mrf_weight,
    int max_iters,
    bool verbose,
    const Eigen::MatrixXd* exprs_init,
    std::vector<Eigen::MatrixXd>* recorded_trajectory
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
    const std::vector<IdxT> gene_mols = detail::molecules_by_gene<IdxT>(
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
        const detail::MrfStepStats stats = detail::mrf_e_step<IdxT>(
            genes.data(), confidence.data(), n_mols, adj_list, exprs, mrf_weight, tolerance,
            /*counted=*/nullptr, probs.data(), &nbr_recs);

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

template ClusteringResult cluster_molecules_on_mrf<NarrowMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, const Eigen::MatrixXd*,
    std::vector<Eigen::MatrixXd>*);
template ClusteringResult cluster_molecules_on_mrf<WideMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<WideMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, const Eigen::MatrixXd*,
    std::vector<Eigen::MatrixXd>*);

} // namespace baysor
