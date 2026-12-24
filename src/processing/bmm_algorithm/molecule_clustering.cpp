#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/utils/general.h"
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

double mrf_neighbour_weight_sum(const MoleculeGraph& graph, const double* confidence,
                                std::int64_t n, const std::uint8_t* counted) {
    double sum = 0.0;
    if (n <= 0) return sum;
    MoleculeGraph::Cursor cursor = graph.cursor(0);
    for (std::int64_t i = 0; i < n; ++i) {
        if (counted == nullptr || counted[i] != 0) {
            graph.for_each_neighbor(i, cursor, [&](std::int64_t nb, double w) {
                sum += w * confidence[nb];
            });
        }
        graph.advance(cursor, i);
    }
    return sum;
}

double mrf_weight_for_clusters(double weight_sum, std::int64_t n_molecules, int n_clusters,
                               double floor, bool verbose) {
    if (n_molecules <= 0) return floor;
    const double mean = weight_sum / static_cast<double>(n_molecules);
    // The floor: below it the smoothing gets too weak.
    const double weight = std::max(floor, kMrfWeightPerCluster * n_clusters /
                                              std::max(mean, 1e-12));
    if (verbose)
        spdlog::info("MRF neighbour weight: mean confidence-weighted neighbour weight d={:.4f}, "
                     "K={}, weight = max({}, {} * K / d) = {:.4f}",
                     mean, n_clusters, floor, kMrfWeightPerCluster, weight);
    return weight;
}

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
            const std::size_t h = static_cast<std::size_t>(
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

MrfStepStats mrf_e_step(const int* genes, const double* confidence, std::int64_t n,
                        const MoleculeGraph& graph, const Eigen::MatrixXd& exprs,
                        double mrf_weight, double tolerance, const std::uint8_t* counted,
                        float* probs, std::vector<std::uint16_t>* nbr_recs_buffer,
                        double damping) {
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
    // confidence, and the address of the neighbour's first level in the
    // record, so the cluster loop reads one level per (cluster, neighbour)
    // instead of re-deriving the address from the neighbour id.
    const std::size_t max_degree = static_cast<std::size_t>(graph.max_degree());
    std::vector<std::vector<double>> nb_weights(workers, std::vector<double>(max_degree));
    std::vector<std::vector<const std::uint16_t*>> nb_levels(
        workers, std::vector<const std::uint16_t*>(max_degree));

    run_parallel_chunks(0, n, mol_chunk, Scheduling::Dynamic,
                        [&](std::int64_t begin, std::int64_t end, int worker) {
        MrfStepStats local;
        double* p_new = new_probs[static_cast<std::size_t>(worker)].data();
        double* nb_wt = nb_weights[static_cast<std::size_t>(worker)].data();
        const std::uint16_t** nb_lv = nb_levels[static_cast<std::size_t>(worker)].data();
        MoleculeGraph::Cursor cursor = graph.cursor(begin);
        for (std::int64_t i = begin; i < end; ++i) {
            const int g0 = genes[i] - 1;  // < 0: no gene
            std::int64_t n_nb = 0;
            graph.for_each_neighbor(i, cursor, [&](std::int64_t nb, double w) {
                double nb_conf;
                std::memcpy(&nb_conf, nbr_recs.data() + static_cast<std::size_t>(nb) * rec_len,
                            sizeof(double));
                nb_lv[n_nb] = nbr_recs.data() + static_cast<std::size_t>(nb) * rec_len + conf_slots;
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
                    const std::uint16_t level = nb_lv[j][k];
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
            if (damping > 0.0) {
                for (int k = 0; k < n_clusters; ++k)
                    p_new[k] = damping * static_cast<double>(p[k]) + (1.0 - damping) * p_new[k];
            }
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

} // namespace baysor
