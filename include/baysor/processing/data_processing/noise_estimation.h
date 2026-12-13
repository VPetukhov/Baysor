#pragma once

#include "baysor/processing/models/molecule_graph.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/utils/stats.h"
#include "baysor/processing/global_params.h"
#include <cstdint>
#include <vector>
#include <Eigen/Dense>

namespace baysor {

struct MoleculeData;

/// Result of noise probability fitting
struct NoiseFitResult {
    /// The signal probability of every molecule, in the input row order; the
    /// noise probability is its complement.
    std::vector<double> signal_probs;
    /// The fitted model, in the form a GlobalParams file stores and
    /// noise_posterior() consumes.
    NoiseParams params;
    /// The convergence trace: the largest relative parameter change of every
    /// iteration that ran.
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
    /// build_molecule_graph_compact()
    AdjacencyResult<IdxT> adjacency;
};

/// Closed-form signal probability of the two-component noise model for
/// `distances`: n1 N(d; mu1, sigma1) / (n1 N(d; mu1, sigma1) + n2 N(d; mu2, sigma2)),
/// with the fit's outlier rule (distances above q90 + 3 (q90 - q10) / 4 are
/// noise) and the optional prior-confidence floor. This is exactly the last
/// block of fit_noise_probabilities(), also for an injected model.
std::vector<double> noise_posterior(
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
