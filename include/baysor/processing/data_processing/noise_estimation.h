#pragma once

#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/processing/data_processing/triangulation.h"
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
    std::vector<double> diffs;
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

/// Estimate confidence and return the full noise-model diagnostics.
template<class IdxT = NarrowMoleculeIndex>
ConfidenceEstimationDetails<IdxT> estimate_confidence_details(
    const MoleculeData& data,
    int nn_id,
    double prior_confidence = 0.5
);

extern template NoiseFitResult fit_noise_probabilities<NarrowMoleculeIndex>(
    const std::vector<double>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    const std::vector<double>*, int, double, bool);
extern template NoiseFitResult fit_noise_probabilities<WideMoleculeIndex>(
    const std::vector<double>&, const MoleculeGraph<WideMoleculeIndex>&,
    const std::vector<double>*, int, double, bool);
extern template ConfidenceEstimationDetails<NarrowMoleculeIndex>
estimate_confidence_details<NarrowMoleculeIndex>(const MoleculeData&, int, double);
extern template ConfidenceEstimationDetails<WideMoleculeIndex>
estimate_confidence_details<WideMoleculeIndex>(const MoleculeData&, int, double);
extern template void append_confidence<NarrowMoleculeIndex>(MoleculeData&, int, double);
extern template void append_confidence<WideMoleculeIndex>(MoleculeData&, int, double);

} // namespace baysor
