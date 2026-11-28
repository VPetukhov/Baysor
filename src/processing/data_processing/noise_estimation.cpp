#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/noise_blocks.h"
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

/// The density of the noise model, shared with the block-list EM (noise_blocks.h).
static inline double normal_pdf(double x, double mu, double sigma) {
    return noise_normal_pdf(x, mu, sigma);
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
    const double q10 = quantile_vec(edge_lengths, 0.1);
    const double q90 = quantile_vec(edge_lengths, 0.9);

    // The fit itself is the one-block case of the block-list EM
    // (noise_blocks.h): today's in-place sweep and M-step, with the
    // probabilities in memory.
    InMemoryNoiseBlock<IdxT> block(edge_lengths, adj_list, min_confidence);
    std::vector<NoiseFitBlock<IdxT>*> blocks{&block};
    BlockNoiseFitOptions options;
    options.max_iters = max_iters;
    options.tolerance = tolerance;
    options.verbose = verbose;
    options.q10 = q10;
    options.q90 = q90;
    BlockNoiseFitResult block_fit =
        fit_noise_probabilities_blocks<IdxT>(blocks, /*probs_in_memory=*/true, options);

    // Final posterior computation. The mixture weights are the fitted signal
    // count and the molecule count, exactly what a GlobalParams file stores.
    const NoiseParams noise_params = block_fit.params;
    Eigen::MatrixXd assignment_probs = noise_posterior(edge_lengths, noise_params, min_confidence);

    // Assignment: 1 = signal, 2 = noise
    std::vector<int> assignment(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        assignment[static_cast<std::size_t>(i)] = (assignment_probs(i, 1) > 0.5) ? 2 : 1;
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
    result.signal_count = noise_params.signal_count;
    result.molecule_count = noise_params.molecule_count;
    result.diffs = std::move(block_fit.diffs);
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
