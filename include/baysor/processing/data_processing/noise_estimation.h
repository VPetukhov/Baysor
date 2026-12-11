#pragma once

#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/global_params.h"
#include <cstdint>
#include <vector>
#include <Eigen/Dense>

namespace baysor {

struct MoleculeData;

/// Result of noise probability fitting
struct NoiseFitResult {
    Eigen::MatrixXd assignment_probs;  // n_molecules x 2 (signal, noise)
    std::vector<int> assignment;        // 1 = signal, 2 = noise
    double signal_mu, signal_sigma;
    double noise_mu, noise_sigma;
    double q10 = 0.0;                   // start quantiles of the fit
    double q90 = 0.0;
    double signal_count = 0.0;          // sum of the signal probabilities
    double molecule_count = 0.0;        // number of distances in the fit
    std::vector<double> diffs;

    /// The fitted noise model, in the form a GlobalParams file stores and
    /// noise_posterior() consumes.
    NoiseParams noise_params() const {
        return NoiseParams{signal_mu, signal_sigma, noise_mu, noise_sigma,
                           signal_count, molecule_count, q10, q90};
    }
};

/// Full details of confidence estimation, including per-molecule distances
/// used by the noise model and the fitted posterior.
template<class IdxT = NarrowMoleculeIndex>
struct ConfidenceEstimationDetails {
    std::vector<double> edge_lengths;
    NoiseFitResult fit_result;
    int nn_id = 0;
    /// Unfiltered molecule-graph edges of the noise-model MRF, for reuse by
    /// build_molecule_graph()
    AdjacencyResult<IdxT> adjacency;
};

/// Linear-interpolation indices of the p-quantile of a sorted vector with `n`
/// entries: the value is vals[lo] * (1 - frac) + vals[hi] * frac. 64-bit, so a
/// per-molecule vector (the edge lengths) works above 2^31 entries; tested
/// without allocating (see SizeLimits.NoiseQuantileIndexAboveInt32).
struct QuantileInterpolation {
    std::int64_t lo = 0;
    std::int64_t hi = 0;
    double frac = 0.0;
};
QuantileInterpolation quantile_interpolation(std::int64_t n, double p);

/// Closed-form posterior of the two-component noise model for `distances`:
/// n1 N(d; mu1, sigma1) / (n1 N(d; mu1, sigma1) + n2 N(d; mu2, sigma2)),
/// with the fit's outlier rule (distances above q90 + 3 (q90 - q10) / 4 are
/// noise) and the optional prior-confidence floor. This is exactly the last
/// block of fit_noise_probabilities(), also for an injected model.
Eigen::MatrixXd noise_posterior(
    const std::vector<double>& distances,
    const NoiseParams& params,
    const std::vector<double>* min_confidence = nullptr
);

/// Fit two-component mixture (signal vs noise) on KNN distances using MRF-regularized EM
template<class IdxT = NarrowMoleculeIndex>
NoiseFitResult fit_noise_probabilities(
    const std::vector<double>& edge_lengths,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<double>* min_confidence = nullptr,
    int max_iters = 10000,
    double tolerance = 0.005,
    bool verbose = false
);

/// Plain-form overload kept for the existing tests and callers.
template<class IdxT = NarrowMoleculeIndex>
NoiseFitResult fit_noise_probabilities(
    const std::vector<double>& edge_lengths,
    const AdjList<IdxT>& adj_list,
    const std::vector<double>* min_confidence = nullptr,
    int max_iters = 10000,
    double tolerance = 0.005,
    bool verbose = false
) {
    return fit_noise_probabilities<IdxT>(
        edge_lengths, MoleculeGraph<IdxT>::view(adj_list), min_confidence,
        max_iters, tolerance, verbose);
}

/// Estimate per-molecule confidence scores and append to MoleculeData
template<class IdxT = NarrowMoleculeIndex>
void append_confidence(
    MoleculeData& data,
    int nn_id,
    double prior_confidence = 0.5
);

/// Estimate confidence and return the full noise-model diagnostics. With
/// `fixed_noise`, only the neighbour distances and noise_posterior() are
/// computed: no adjacency and no EM.
template<class IdxT = NarrowMoleculeIndex>
ConfidenceEstimationDetails<IdxT> estimate_confidence_details(
    const MoleculeData& data,
    int nn_id,
    double prior_confidence = 0.5,
    const NoiseParams* fixed_noise = nullptr
);

extern template NoiseFitResult fit_noise_probabilities<NarrowMoleculeIndex>(
    const std::vector<double>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    const std::vector<double>*, int, double, bool);
extern template NoiseFitResult fit_noise_probabilities<WideMoleculeIndex>(
    const std::vector<double>&, const MoleculeGraph<WideMoleculeIndex>&,
    const std::vector<double>*, int, double, bool);
extern template ConfidenceEstimationDetails<NarrowMoleculeIndex>
estimate_confidence_details<NarrowMoleculeIndex>(const MoleculeData&, int, double,
                                                 const NoiseParams*);
extern template ConfidenceEstimationDetails<WideMoleculeIndex>
estimate_confidence_details<WideMoleculeIndex>(const MoleculeData&, int, double,
                                               const NoiseParams*);
extern template void append_confidence<NarrowMoleculeIndex>(MoleculeData&, int, double);
extern template void append_confidence<WideMoleculeIndex>(MoleculeData&, int, double);

} // namespace baysor
