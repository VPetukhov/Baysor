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

Eigen::MatrixXd hash_initial_profiles(const std::vector<int>& genes, int n_clusters) {
    int n_genes = 0;
    for (int g : genes) if (g > n_genes) n_genes = g;
    std::vector<double> gene_freq(n_genes, 0.0);
    int n_valid = 0;
    for (int g1b : genes) {
        int g0 = g1b - 1;
        if (g0 >= 0 && g0 < n_genes) { gene_freq[g0] += 1.0; ++n_valid; }
    }
    if (n_valid > 0) for (double& f : gene_freq) f /= n_valid;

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
    const std::vector<Eigen::MatrixXd>* fixed_trajectory,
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

    const bool replay = fixed_trajectory != nullptr;
    if (replay) {
        if (fixed_trajectory->empty())
            throw std::invalid_argument("cluster_molecules_on_mrf: the fixed profile trajectory is empty");
        for (const auto& profile : *fixed_trajectory) {
            if (profile.rows() != n_clusters || profile.cols() != n_genes)
                throw std::invalid_argument(
                    "cluster_molecules_on_mrf: a fixed profile is " +
                    std::to_string(profile.rows()) + "x" + std::to_string(profile.cols()) +
                    ", expected " + std::to_string(n_clusters) + "x" + std::to_string(n_genes));
        }
    }
    const int planned_iters = replay
        ? static_cast<int>(fixed_trajectory->size()) : max_iters;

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
        exprs = detail::hash_initial_profiles(genes, n_clusters);
    }

    // A fixed trajectory starts from its first profiles, exactly as the run
    // that wrote it started its first E-step.
    if (replay) exprs = fixed_trajectory->front();

    // assignment_probs[k][i] = exprs[k][gene[i]], then column-normalize
    // (matches Julia's init_assignment_probs_inner)
    Eigen::MatrixXf probs(n_clusters, n_mols);
    for (std::int64_t i = 0; i < n_mols; ++i) {
        int g0 = genes[i] - 1;
        double col_sum = 0.0;
        for (int k = 0; k < n_clusters; ++k) {
            double p = (g0 >= 0) ? exprs(k, g0) : (1.0 / n_clusters);
            probs(k, i) = p;
            col_sum += p;
        }
        if (col_sum > 1e-100)
            for (int k = 0; k < n_clusters; ++k) probs(k, i) /= col_sum;
        else
            for (int k = 0; k < n_clusters; ++k) probs(k, i) = 1.0 / n_clusters;
    }

    // Molecules grouped by gene in increasing molecule order (CSR), so that the
    // M-step runs in parallel over genes with the sums of a sequential pass.
    std::vector<std::int64_t> gene_mol_offsets(static_cast<size_t>(n_genes) + 1, 0);
    for (int g1b : genes) {
        if (g1b >= 1) ++gene_mol_offsets[static_cast<size_t>(g1b)];
    }
    std::partial_sum(gene_mol_offsets.begin(), gene_mol_offsets.end(), gene_mol_offsets.begin());
    std::vector<IdxT> gene_mols(static_cast<size_t>(gene_mol_offsets.back()));
    {
        std::vector<std::int64_t> next(gene_mol_offsets.begin(), gene_mol_offsets.end() - 1);
        for (std::int64_t i = 0; i < n_mols; ++i) {
            const int g0 = genes[static_cast<std::size_t>(i)] - 1;
            if (g0 >= 0) gene_mols[static_cast<size_t>(next[g0]++)] = static_cast<IdxT>(i);
        }
    }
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

    // The E-step reads the neighbours' probabilities of the previous iteration
    // from a 16-bit copy (level = round(65535 p), cluster index fastest)
    // instead of a second probability array. Each molecule's record starts
    // with its confidence (a double, written once), so the E-step reads a
    // neighbour's confidence and levels from one cache line; the neighbour
    // weight (edge weight x neighbour confidence) is then computed per visit
    // instead of being kept in a per-edge mirror of the adjacency list.
    // Records are 8-byte aligned: 4 slots of confidence, then the levels
    // padded to a multiple of 4 slots.
    constexpr double copy_levels = std::numeric_limits<std::uint16_t>::max();
    constexpr size_t conf_slots = sizeof(double) / sizeof(std::uint16_t);
    const size_t rec_len = conf_slots + (static_cast<size_t>(n_clusters) + conf_slots - 1) / conf_slots * conf_slots;
    std::vector<std::uint16_t> nbr_recs(rec_len * static_cast<size_t>(n_mols));
    parallel_for_static(0, n_mols, [&](std::int64_t i) {
        std::memcpy(nbr_recs.data() + static_cast<size_t>(i) * rec_len,
                    &confidence[static_cast<std::size_t>(i)], sizeof(double));
    });

    std::vector<double> max_diffs;
    std::vector<double> change_fracs;
    std::vector<double> above_tol_fracs;
    std::vector<std::int64_t> above_tol_counts;

    // Convergence statistics per E-step chunk: the boundaries are fixed and
    // the reductions (a maximum and a count) exact, so they do not depend on
    // the thread count.
    constexpr std::int64_t mol_chunk = 512;
    const std::int64_t n_chunks = (n_mols + mol_chunk - 1) / mol_chunk;
    std::vector<double> chunk_max_diff(static_cast<size_t>(n_chunks));
    std::vector<int> chunk_n_changed(static_cast<size_t>(n_chunks));
    std::vector<int> chunk_n_above_tol(static_cast<size_t>(n_chunks));

    // Per-worker scratch for one molecule's new probabilities.
    std::vector<std::vector<double>> new_probs(
        static_cast<size_t>(thread_pool_size()),
        std::vector<double>(static_cast<size_t>(n_clusters)));
    // Per-worker scratch for one molecule's neighbours: edge weight x
    // neighbour confidence, the same double product the per-edge mirror held,
    // and (compact graph) the decoded neighbour IDs.
    std::vector<std::vector<double>> nb_weights(static_cast<size_t>(thread_pool_size()));
    std::vector<std::vector<IdxT>> nb_ids_scratch(static_cast<size_t>(thread_pool_size()));
    const bool compact_graph = adj_list.is_compact();

    // Interactive progress bar for the EM loop (verbose + stderr is a TTY).
    std::unique_ptr<progress::Bar> progress_bar;
    if (verbose) progress_bar = std::make_unique<progress::Bar>("Molecule clustering", planned_iters);

    if (replay && verbose) {
        spdlog::info("Clustering with an injected profile trajectory: {} E-steps, no ICA, no M-step, "
                     "no stopping rule.", planned_iters);
    }

    // ------------------------------------------------------------------
    // Step 2: EM loop (E-step and statistics here, M-step below)
    // ------------------------------------------------------------------
    int n_iters_done = 0;
    bool converged = false;
    for (int iter = 0; iter < planned_iters; ++iter) {
        n_iters_done = iter + 1;
        if (replay) exprs = (*fixed_trajectory)[static_cast<std::size_t>(iter)];
        if (recorded_trajectory != nullptr)
            recorded_trajectory->push_back(exprs);
        parallel_for_static(0, n_mols, [&](std::int64_t i) {
            std::uint16_t* out = nbr_recs.data() + static_cast<size_t>(i) * rec_len + conf_slots;
            for (int k = 0; k < n_clusters; ++k)
                out[k] = detail::mrf_quantise(probs(k, i));
        });

        // ---- E-step and convergence statistics (parallel over molecules) ----
        run_parallel_chunks(0, n_mols, mol_chunk, Scheduling::Dynamic,
                            [&](std::int64_t chunk_begin, std::int64_t chunk_end, int worker) {
            double chunk_max = 0.0;
            int chunk_changed = 0;
            int chunk_above_tol = 0;
            std::vector<double>& p_new = new_probs[static_cast<size_t>(worker)];
            std::vector<double>& nb_wt_buf = nb_weights[static_cast<size_t>(worker)];
            std::vector<IdxT>& nb_id_buf = nb_ids_scratch[static_cast<size_t>(worker)];
            typename MoleculeGraph<IdxT>::Cursor graph_cursor;
            if (compact_graph) {
                graph_cursor = adj_list.cursor(chunk_begin);
                const auto need = static_cast<std::size_t>(adj_list.max_degree());
                if (nb_wt_buf.size() < need) nb_wt_buf.resize(need);
                if (nb_id_buf.size() < need) nb_id_buf.resize(need);
            }
            for (std::int64_t i = chunk_begin; i < chunk_end; ++i) {
                int  g0    = genes[static_cast<std::size_t>(i)] - 1;  // 0-based gene (< 0 if missing)
                const IdxT* nb_ids = nullptr;
                double* nb_wt = nullptr;
                std::int64_t n_nb = 0;
                if (compact_graph) {
                    nb_wt = nb_wt_buf.data();
                    IdxT* ids = nb_id_buf.data();
                    adj_list.for_each_neighbor(i, graph_cursor, [&](IdxT nb, double w) {
                        double nb_conf;
                        std::memcpy(&nb_conf, nbr_recs.data() + static_cast<size_t>(nb) * rec_len,
                                    sizeof(double));
                        ids[n_nb] = nb;
                        nb_wt[n_nb] = w * nb_conf;
                        ++n_nb;
                    });
                    adj_list.advance(graph_cursor, i);
                    nb_ids = ids;
                } else {
                    const AdjList<IdxT>& plain = adj_list.plain_list();
                    const std::int64_t start = plain.indptr[i];
                    const std::int64_t end   = plain.indptr[i + 1];
                    nb_ids = plain.indices.data() + start;
                    const double* wt = plain.weights.data() + start;
                    n_nb = end - start;
                    if (nb_wt_buf.size() < static_cast<size_t>(n_nb)) nb_wt_buf.resize(static_cast<size_t>(n_nb));
                    nb_wt = nb_wt_buf.data();
                    for (std::int64_t j = 0; j < n_nb; ++j) {
                        double nb_conf;
                        std::memcpy(&nb_conf, nbr_recs.data() + static_cast<size_t>(nb_ids[j]) * rec_len,
                                    sizeof(double));
                        nb_wt[j] = wt[j] * nb_conf;
                    }
                }

                double col_sum = 0.0;
                for (int k = 0; k < n_clusters; ++k) {
                    // MRF term: weighted sum of the neighbours' previous
                    // probabilities. Level 0 adds nothing, which replaces the
                    // 1e-5 cut-off of the double values.
                    double c_d = 0.0;
                    for (std::int64_t j = 0; j < n_nb; ++j) {
                        const std::uint16_t level = nbr_recs[
                            static_cast<size_t>(nb_ids[j]) * rec_len + conf_slots + static_cast<size_t>(k)];
                        c_d += nb_wt[j] * level;
                    }
                    double mrf_prior = std::exp(mrf_weight * (c_d / copy_levels));

                    // Expression likelihood (skip if gene unknown)
                    double expr_ll = (g0 >= 0) ? exprs(k, g0) : 1.0;
                    p_new[static_cast<size_t>(k)] = expr_ll * mrf_prior;
                    col_sum += p_new[static_cast<size_t>(k)];
                }

                // Normalize column
                if (col_sum > 1e-100) {
                    for (int k = 0; k < n_clusters; ++k) p_new[static_cast<size_t>(k)] /= col_sum;
                } else {
                    for (int k = 0; k < n_clusters; ++k) p_new[static_cast<size_t>(k)] = 1.0 / n_clusters;
                }

                // Largest confidence-weighted probability change of this
                // molecule; probs still holds its previous value.
                double conf = confidence[static_cast<std::size_t>(i)];
                double mol_max = 0.0;
                for (int k = 0; k < n_clusters; ++k) {
                    const double new_p = p_new[static_cast<size_t>(k)];
                    double d = std::abs(new_p - probs(k, i)) * conf;
                    if (d > mol_max) mol_max = d;
                    probs(k, i) = static_cast<float>(new_p);
                }
                if (mol_max > chunk_max) chunk_max = mol_max;
                if (mol_max > 1e-7) ++chunk_changed;
                if (mol_max >= tolerance) ++chunk_above_tol;
            }
            const size_t chunk = static_cast<size_t>(chunk_begin / mol_chunk);
            chunk_max_diff[chunk] = chunk_max;
            chunk_n_changed[chunk] = chunk_changed;
            chunk_n_above_tol[chunk] = chunk_above_tol;
        });

        // ---- M-step with pseudocount (not on a replay) ----
        if (!replay) {
            accumulate_exprs();
            for (int k = 0; k < n_clusters; ++k) {
                double row_sum = exprs.row(k).sum();
                double norm = row_sum + 1.0;
                for (int g = 0; g < n_genes; ++g) {
                    exprs(k, g) = (exprs(k, g) + 1.0) / norm;
                }
            }
        }

        // ---- Convergence check ----
        double max_diff = 0.0;
        std::int64_t n_changed = 0;
        std::int64_t n_above_tol = 0;
        for (std::int64_t c = 0; c < n_chunks; ++c) {
            if (chunk_max_diff[c] > max_diff) max_diff = chunk_max_diff[c];
            n_changed += chunk_n_changed[c];
            n_above_tol += chunk_n_above_tol[c];
        }
        max_diffs.push_back(max_diff);
        change_fracs.push_back(static_cast<double>(n_changed) / static_cast<double>(n_mols));
        above_tol_counts.push_back(n_above_tol);
        above_tol_fracs.push_back(static_cast<double>(n_above_tol) / static_cast<double>(n_mols));

        if (verbose) {
            if (progress_bar) {
                progress_bar->set_values(fmt::format(
                    "max_diff={:.4f} share_above_tol={:.2e} change_frac={:.4f}",
                    max_diff, above_tol_fracs.back(), change_fracs.back()));
                // The quantile stop ends the EM at the earliest after
                // stop_window more iterations: keep the bar's total there
                // instead of at the (100x larger) cap.
                if (!replay) progress_bar->set_total(iter + 1 + stop_window);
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
        // A fixed trajectory runs exactly its recorded E-steps.
        if (!replay && detail::mrf_quantile_stop_reached(above_tol_counts, n_mols, stop_window)) {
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

    // ---- Final M-step without pseudocount (not on a replay) ----
    if (!replay) {
        accumulate_exprs();
        for (int k = 0; k < n_clusters; ++k) {
            double row_sum = exprs.row(k).sum();
            if (row_sum > 0) exprs.row(k) /= row_sum;
        }
    }

    // ---- Hard assignment: 1-based cluster IDs ----
    std::vector<int> assignment(static_cast<std::size_t>(n_mols));
    for (std::int64_t i = 0; i < n_mols; ++i) {
        int best_k = 0;
        double best_p = probs(0, i);
        for (int k = 1; k < n_clusters; ++k) {
            if (probs(k, i) > best_p) { best_p = probs(k, i); best_k = k; }
        }
        assignment[i] = best_k + 1;  // 1-based
    }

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
    result.stopped_at_max_iters = !replay && !converged && n_iters_done >= planned_iters;
    return result;
}

template ClusteringResult cluster_molecules_on_mrf<NarrowMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, const Eigen::MatrixXd*,
    const std::vector<Eigen::MatrixXd>*, std::vector<Eigen::MatrixXd>*);
template ClusteringResult cluster_molecules_on_mrf<WideMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<WideMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, const Eigen::MatrixXd*,
    const std::vector<Eigen::MatrixXd>*, std::vector<Eigen::MatrixXd>*);

} // namespace baysor
