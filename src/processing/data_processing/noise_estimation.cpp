#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"

#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>

namespace baysor {

// ============================================================================
// Helpers
// ============================================================================

static constexpr double PI = 3.14159265358979323846;

static inline double normal_pdf(double x, double mu, double sigma) {
    if (sigma <= 0.0) return 0.0;
    double z = (x - mu) / sigma;
    return std::exp(-0.5 * z * z) / (sigma * std::sqrt(2.0 * PI));
}

QuantileInterpolation quantile_interpolation(std::int64_t n, double p) {
    QuantileInterpolation out;
    if (n <= 0) return out;
    if (n == 1) {
        out.lo = 0;
        out.hi = 0;
        return out;
    }
    const double idx = p * static_cast<double>(n - 1);
    out.lo = std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor(idx)), 0, n - 1);
    out.hi = std::min(out.lo + 1, n - 1);
    out.frac = idx - static_cast<double>(out.lo);
    return out;
}

/// Quantile of a sorted vector. `sorted_v` has one entry per molecule (the
/// edge lengths), so the size, the index and its neighbours are 64-bit: an
/// `int` cast made the index negative above 2^31 molecules and read outside
/// the buffer.
static double quantile_sorted(const std::vector<double>& sorted_v, double p) {
    const std::int64_t n = static_cast<std::int64_t>(sorted_v.size());
    if (n == 0) return 0.0;
    const QuantileInterpolation q = quantile_interpolation(n, p);
    if (q.lo == q.hi) return sorted_v[static_cast<std::size_t>(q.lo)];
    return sorted_v[static_cast<std::size_t>(q.lo)] * (1.0 - q.frac) +
           sorted_v[static_cast<std::size_t>(q.hi)] * q.frac;
}

static double quantile_vec(const std::vector<double>& v, double p) {
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    return quantile_sorted(s, p);
}

// ============================================================================
// E-step: MRF-regularized expectation
// ============================================================================

template<class IdxT>
static void expect_noise_probabilities(
    Eigen::MatrixXd& assignment_probs,       // n x 2
    double mu1, double sigma1,
    double mu2, double sigma2,
    const std::vector<double>& edge_lengths,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<IdxT>& updating_ids,
    const std::vector<double>* min_confidence
) {
    const std::int64_t n = static_cast<std::int64_t>(edge_lengths.size());
    const bool compact = adj_list.is_compact();
    typename MoleculeGraph<IdxT>::Cursor graph_cursor;
    std::int64_t cursor_row = 0;
    if (compact && adj_list.n_molecules() > 0) graph_cursor = adj_list.cursor(0);

    // Precompute component densities in parallel.
    std::vector<double> pdf1(static_cast<std::size_t>(n)), pdf2(static_cast<std::size_t>(n));
    parallel_for_static(0, n, [&](std::int64_t i) {
        pdf1[static_cast<std::size_t>(i)] =
            normal_pdf(edge_lengths[static_cast<std::size_t>(i)], mu1, sigma1);
        pdf2[static_cast<std::size_t>(i)] =
            normal_pdf(edge_lengths[static_cast<std::size_t>(i)], mu2, sigma2);
    });

    // Component sizes (deterministic, see parallel_reduce)
    double n1 = parallel_reduce<double>(0, n, /*bucket_size=*/1024, 0.0,
        [&](std::int64_t b, std::int64_t e, double& acc) {
            for (std::int64_t i = b; i < e; ++i) acc += assignment_probs(i, 0);
        },
        std::plus<double>());
    double n2 = static_cast<double>(n) - n1;

    const std::int64_t m = static_cast<std::int64_t>(updating_ids.size());
    for (std::int64_t ui = 0; ui < m; ++ui) {
        const std::int64_t i = updating_ids[static_cast<std::size_t>(ui)];
        double c_d1 = 0.0, c_d2 = 0.0;
        auto on_neighbor = [&](std::int64_t nb, double w) {
            // TODO(parity): This mirrors Julia's in-place sweep semantics exactly.
            // Later molecules in the same pass see already-updated neighbors.
            // Revisit after parity work: a Jacobi-style or otherwise explicit
            // EM update would be easier to reason about for stability.
            double ap = assignment_probs(nb, 0);
            c_d1 += w * ap;
            c_d2 += w * (1.0 - ap);
        };
        if (compact) {
            // updating_ids is ascending: advance the running cursor over the
            // rows that are not updated.
            while (cursor_row < i) {
                adj_list.advance(graph_cursor, cursor_row);
                ++cursor_row;
            }
            adj_list.for_each_neighbor(i, graph_cursor, on_neighbor);
        } else {
            const AdjList<IdxT>& plain = adj_list.plain_list();
            const std::int64_t nc = plain.neighbor_count(i);
            const IdxT* nb_ids = plain.neighbor_ids(i);
            const double* nb_wts = plain.neighbor_weights(i);
            for (std::int64_t j = 0; j < nc; ++j) on_neighbor(nb_ids[j], nb_wts[j]);
        }

        double d1_val = n1 * std::exp(c_d1) * pdf1[static_cast<std::size_t>(i)];
        double d2_val = n2 * std::exp(c_d2) * pdf2[static_cast<std::size_t>(i)];
        double denom = std::max(d1_val + d2_val, 1e-20);
        double p1 = d1_val / denom;

        if (min_confidence) {
            p1 = (*min_confidence)[i] + p1 * (1.0 - (*min_confidence)[i]);
        }

        assignment_probs(i, 0) = p1;
        assignment_probs(i, 1) = 1.0 - p1;
    }
}

// ============================================================================
// noise_posterior
// ============================================================================

Eigen::MatrixXd noise_posterior(
    const std::vector<double>& distances,
    const NoiseParams& params,
    const std::vector<double>* min_confidence
) {
    const std::int64_t n = static_cast<std::int64_t>(distances.size());
    Eigen::MatrixXd probs(n, 2);
    if (n == 0) return probs;

    const double init_std = (params.q90 - params.q10) / 4.0;
    const double outlier_threshold = params.q90 + 3.0 * init_std;
    const double n2 = params.molecule_count - params.signal_count;

    for (std::int64_t i = 0; i < n; ++i) {
        const double d = distances[static_cast<std::size_t>(i)];
        probs(i, 0) = params.signal_count * normal_pdf(d, params.signal_mu, params.signal_sigma);
        probs(i, 1) = n2 * normal_pdf(d, params.noise_mu, params.noise_sigma);
        // Re-apply the fit's outlier hard assignment.
        if (d > outlier_threshold) probs(i, 1) = 1.0;
    }
    // Normalize rows
    for (std::int64_t i = 0; i < n; ++i) {
        const double row_sum = probs(i, 0) + probs(i, 1);
        if (row_sum > 0.0) {
            probs(i, 0) /= row_sum;
            probs(i, 1) /= row_sum;
        }
    }
    // Apply the prior-confidence floor
    if (min_confidence) {
        for (std::int64_t i = 0; i < n; ++i) {
            probs(i, 0) = (*min_confidence)[static_cast<std::size_t>(i)] +
                probs(i, 0) * (1.0 - (*min_confidence)[static_cast<std::size_t>(i)]);
            probs(i, 1) = 1.0 - probs(i, 0);
        }
    }
    return probs;
}

// ============================================================================
// fit_noise_probabilities
// ============================================================================

template<class IdxT>
NoiseFitResult fit_noise_probabilities(
    const std::vector<double>& edge_lengths,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<double>* min_confidence,
    int max_iters,
    double tolerance,
    bool verbose
) {
    const std::int64_t n = static_cast<std::int64_t>(edge_lengths.size());

    // Initialization: two-component Gaussian from quantiles
    double q10 = quantile_vec(edge_lengths, 0.1);
    double q90 = quantile_vec(edge_lengths, 0.9);
    double init_std = (q90 - q10) / 4.0;

    double mu1 = q10, sigma1 = init_std;
    double mu2 = q90, sigma2 = init_std;

    // Initial assignment probs from PDFs
    Eigen::MatrixXd assignment_probs(n, 2);
    for (std::int64_t i = 0; i < n; ++i) {
        assignment_probs(i, 0) = normal_pdf(edge_lengths[static_cast<std::size_t>(i)], mu1, sigma1);
        assignment_probs(i, 1) = normal_pdf(edge_lengths[static_cast<std::size_t>(i)], mu2, sigma2);
    }

    // Hard-assign outliers to noise. `updating_ids` is a list of molecule
    // IDs, so it uses the run's molecule-ID type.
    double outlier_threshold = q90 + 3.0 * init_std;
    std::vector<bool> outlier(static_cast<std::size_t>(n), false);
    std::vector<IdxT> updating_ids;
    updating_ids.reserve(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        if (edge_lengths[static_cast<std::size_t>(i)] > outlier_threshold) {
            outlier[static_cast<std::size_t>(i)] = true;
            assignment_probs(i, 0) = 0.0;
            assignment_probs(i, 1) = 1.0;
        } else {
            updating_ids.push_back(static_cast<IdxT>(i));
        }
    }

    // Normalize rows
    for (std::int64_t i = 0; i < n; ++i) {
        double row_sum = assignment_probs(i, 0) + assignment_probs(i, 1);
        if (row_sum > 0.0) {
            assignment_probs(i, 0) /= row_sum;
            assignment_probs(i, 1) /= row_sum;
        }
    }

    std::vector<double> diffs;

    // EM iterations
    int n_iters = max_iters;
    for (int iter = 0; iter < max_iters; ++iter) {
        // E-step
        expect_noise_probabilities(
            assignment_probs, mu1, sigma1, mu2, sigma2,
            edge_lengths, adj_list, updating_ids, min_confidence
        );

        // M-step: refit Normals from weighted data
        std::vector<double> w1(static_cast<std::size_t>(n)), w2(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            w1[static_cast<std::size_t>(i)] = assignment_probs(i, 0);
            w2[static_cast<std::size_t>(i)] = assignment_probs(i, 1);
        }

        auto [new_mu1, new_sigma1] = wmean_std(edge_lengths.data(), w1.data(), n);
        auto [new_mu2, new_sigma2] = wmean_std(edge_lengths.data(), w2.data(), n);

        // Prevent degenerate sigma
        new_sigma1 = std::max(new_sigma1, 1e-10);
        new_sigma2 = std::max(new_sigma2, 1e-10);

        // Convergence: max relative parameter change
        double param_diff = std::max({ // GCOVR_EXCL_LINE: dead GCC block; statement counted on the following lines
            std::abs(new_mu1 - mu1) / std::max(std::abs(mu1), 1e-20),
            std::abs(new_mu2 - mu2) / std::max(std::abs(mu2), 1e-20),
            std::abs(new_sigma1 - sigma1) / std::max(std::abs(sigma1), 1e-20),
            std::abs(new_sigma2 - sigma2) / std::max(std::abs(sigma2), 1e-20)
        });
        diffs.push_back(param_diff);

        mu1 = new_mu1; sigma1 = new_sigma1;
        mu2 = new_mu2; sigma2 = new_sigma2;

        if (param_diff < tolerance) {
            n_iters = iter + 1;
            break;
        }
    }

    if (verbose) {
        spdlog::info("Noise estimation stopped after {} iterations. Error: {:.4g}. Converged: {}.",
                     n_iters, diffs.back(), diffs.back() <= tolerance);
    }

    // Ensure d1 is the signal (lower mean) component
    if (mu1 > mu2) {
        std::swap(mu1, mu2);
        std::swap(sigma1, sigma2);
    }

    // Final posterior computation. The mixture weights are the fitted signal
    // count and the molecule count, exactly what a GlobalParams file stores.
    double n1 = 0.0;
    for (std::int64_t i = 0; i < n; ++i) n1 += assignment_probs(i, 0);
    const NoiseParams noise_params{mu1, sigma1, mu2, sigma2, n1,
                                   static_cast<double>(n), q10, q90};
    assignment_probs = noise_posterior(edge_lengths, noise_params, min_confidence);

    // Assignment: 1 = signal, 2 = noise
    std::vector<int> assignment(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        assignment[i] = (assignment_probs(i, 1) > 0.5) ? 2 : 1;
    }

    NoiseFitResult result;
    result.assignment_probs = std::move(assignment_probs);
    result.assignment = std::move(assignment);
    result.signal_mu = noise_params.signal_mu;
    result.signal_sigma = noise_params.signal_sigma;
    result.noise_mu = noise_params.noise_mu;
    result.noise_sigma = noise_params.noise_sigma;
    result.q10 = q10;
    result.q90 = q90;
    result.signal_count = n1;
    result.molecule_count = static_cast<double>(n);
    result.diffs = std::move(diffs);
    return result;
}

// ============================================================================
// append_confidence
// ============================================================================

template<class IdxT>
ConfidenceEstimationDetails<IdxT> estimate_confidence_details(
    const MoleculeData& data, int nn_id, double prior_confidence,
    const NoiseParams* fixed_noise
) {
    const std::int64_t n = data.n_molecules();
    if (n == 0) return {};

    // Default nn_id
    if (nn_id <= 0) {
        nn_id = std::max(data.n_genes() / 10, 10);
    }

    Eigen::MatrixXd pos = data.position_matrix();

    // KNN distance to the (nn_id+1)-th neighbor (first is self)
    std::vector<double> mean_dists = knn_kth_distances<IdxT>(pos, nn_id + 1, nn_id);

    // Compute min_confidence from prior segmentation if available
    std::vector<double> min_conf;
    const std::vector<double>* min_conf_ptr = nullptr;
    if (!data.prior_segmentation.empty()) {
        min_conf.resize(static_cast<std::size_t>(n));
        double pc2 = prior_confidence * prior_confidence;
        for (std::int64_t i = 0; i < n; ++i) {
            min_conf[static_cast<std::size_t>(i)] =
                (data.prior_segmentation[static_cast<std::size_t>(i)] > 0) ? pc2 : 0.0;
        }
        min_conf_ptr = &min_conf;
    }

    if (fixed_noise) {
        // Injected model: the closed-form posterior of the stored distances.
        // No adjacency and no EM; the graph stage builds its own edges.
        NoiseFitResult result;
        result.assignment_probs = noise_posterior(mean_dists, *fixed_noise, min_conf_ptr);
        result.assignment.resize(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            result.assignment[static_cast<std::size_t>(i)] =
                (result.assignment_probs(i, 1) > 0.5) ? 2 : 1;
        }
        result.signal_mu = fixed_noise->signal_mu;
        result.signal_sigma = fixed_noise->signal_sigma;
        result.noise_mu = fixed_noise->noise_mu;
        result.noise_sigma = fixed_noise->noise_sigma;
        result.q10 = fixed_noise->q10;
        result.q90 = fixed_noise->q90;
        result.signal_count = fixed_noise->signal_count;
        result.molecule_count = fixed_noise->molecule_count;
        spdlog::info("Noise estimation: using the injected model; signal mu={:.4g}, sigma={:.4g}; "
                     "noise mu={:.4g}, sigma={:.4g}",
                     result.signal_mu, result.signal_sigma, result.noise_mu, result.noise_sigma);

        ConfidenceEstimationDetails<IdxT> details;
        details.edge_lengths = std::move(mean_dists);
        details.fit_result = std::move(result);
        details.nn_id = nn_id;
        return details;
    }

    // Build molecule graph (unfiltered, matching Julia); the edges are
    // returned for reuse by the segmentation graph. This is
    // compute_molecule_adjacency() on the matrix above, which is not read
    // again: hand it over instead of building a second one.
    auto adj_edges = adjacency_list<IdxT>(std::move(pos), /*filter=*/false, /*n_mads=*/2.0,
                                          /*k_adj=*/5, AdjacencyType::Auto);
    auto adj_list = build_molecule_graph_compact_from_edges<IdxT>(adj_edges, n);
    // With jittered duplicates the segmentation graph recomputes its edges
    // (build_molecule_graph() looks at the draw count only), so the edge
    // list is dead from here on: release it before the noise-model fit.
    if (adj_edges.normalize_rng_draws != 0) {
        std::vector<IdxT>().swap(adj_edges.edge_src);
        std::vector<IdxT>().swap(adj_edges.edge_dst);
        std::vector<double>().swap(adj_edges.edge_dists);
    }

    // Fit noise model
    auto result = fit_noise_probabilities(mean_dists, adj_list, min_conf_ptr,
                                          /*max_iters=*/10000, /*tolerance=*/0.005, /*verbose=*/true);

    spdlog::info("Noise estimation: signal mu={:.4g}, sigma={:.4g}; noise mu={:.4g}, sigma={:.4g}",
                 result.signal_mu, result.signal_sigma, result.noise_mu, result.noise_sigma);

    ConfidenceEstimationDetails<IdxT> details;
    details.edge_lengths = std::move(mean_dists);
    details.fit_result = std::move(result);
    details.nn_id = nn_id;
    details.adjacency = std::move(adj_edges);
    return details;
}

template<class IdxT>
void append_confidence(MoleculeData& data, int nn_id, double prior_confidence) {
    auto details = estimate_confidence_details<IdxT>(data, nn_id, prior_confidence);
    const std::int64_t n = data.n_molecules();
    data.confidence.resize(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        data.confidence[static_cast<std::size_t>(i)] =
            details.fit_result.assignment_probs(i, 0);
    }
}

#define BAYSOR_INSTANTIATE_NOISE(IDXT)                                                  \
    template NoiseFitResult fit_noise_probabilities<IDXT>(                              \
        const std::vector<double>&, const MoleculeGraph<IDXT>&,                          \
        const std::vector<double>*, int, double, bool);                                  \
    template ConfidenceEstimationDetails<IDXT> estimate_confidence_details<IDXT>(        \
        const MoleculeData&, int, double, const NoiseParams*);                           \
    template void append_confidence<IDXT>(MoleculeData&, int, double);

BAYSOR_INSTANTIATE_NOISE(NarrowMoleculeIndex)
BAYSOR_INSTANTIATE_NOISE(WideMoleculeIndex)

#undef BAYSOR_INSTANTIATE_NOISE

} // namespace baysor
