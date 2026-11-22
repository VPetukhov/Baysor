#include "baysor/processing/models/component.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace baysor {

static double quantile_vec(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    int lo = static_cast<int>(std::floor(idx));
    int hi = static_cast<int>(std::ceil(idx));
    if (lo == hi) return v[lo];
    double frac = idx - lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

template<int N>
double Component<N>::pdf(const double* x, int gene, bool use_smoothing) const {
    double p = prior_probability * confidence * position_params.pdf(x);
    if (gene >= 0) {
        p *= composition_params.pdf(gene, use_smoothing);
    }
    return p;
}

template<int N>
double Component<N>::pdf_position_only(const double* x) const {
    return prior_probability * confidence * position_params.pdf(x);
}

template<int N>
void Component<N>::maximize(const double* pos_data, int stride,
                             const int* gene_ids, int n_points,
                             const double* nuclei_probs,
                             double min_nuclei_frac,
                             bool freeze_position,
                             bool freeze_composition) {
    n_samples = n_points;

    if (!freeze_composition) {
        // Julia maximizes composition with uniform weights (no nuclei_probs).
        // nuclei_probs are only used for position update and confidence below.
        composition_params.maximize(gene_ids, n_points, nullptr);
    }

    if (!freeze_position) {
        const ShapePrior<N>* prior_ptr = shape_prior.has_value() ? &shape_prior.value() : nullptr;
        position_params.maximize(pos_data, n_points, stride,
                                 nuclei_probs, prior_ptr, n_samples);
    }

    // Update component confidence from nuclei probabilities
    if (nuclei_probs != nullptr && n_points > 1) {
        std::vector<double> probs(nuclei_probs, nuclei_probs + n_points);
        confidence = quantile_vec(std::move(probs), 1.0 - min_nuclei_frac);
    }
}

template<int N>
template<class IdxT>
void Component<N>::maximize_indexed(const Eigen::MatrixXd& pos_data,
                                    const std::vector<int>& gene_ids,
                                    const IdxT* mol_ids, std::int64_t n_points,
                                    const std::vector<double>* nuclei_probs,
                                    double min_nuclei_frac,
                                    bool freeze_position,
                                    bool freeze_composition) {
    // Per-component molecule counts are 32-bit (n_samples, the per-segment
    // maps). A single cell with more than 2^31 - 1 molecules is not physical,
    // and the run would need the whole slide's molecules in one cell.
    if (n_points > std::numeric_limits<int>::max()) {
        throw std::length_error(
            "a cell component has more than 2,147,483,647 molecules; the "
            "per-cell bookkeeping (n_samples, the per-segment counts) is "
            "32-bit. Split the slide into spatial subsets (for example by "
            "FOV/region, or with --crop).");
    }
    n_samples = static_cast<int>(n_points);

    if (!freeze_composition) {
        composition_params.maximize_indexed(gene_ids, mol_ids, n_points, nullptr);
    }

    if (!freeze_position) {
        const ShapePrior<N>* prior_ptr = shape_prior.has_value() ? &shape_prior.value() : nullptr;
        position_params.maximize_indexed(pos_data, mol_ids, n_points,
                                         nuclei_probs, prior_ptr, n_samples);
    }

    if (nuclei_probs != nullptr && n_points > 1) {
        std::vector<double> probs;
        probs.reserve(static_cast<std::size_t>(n_points));
        for (std::int64_t i = 0; i < n_points; ++i) {
            probs.push_back((*nuclei_probs)[static_cast<std::size_t>(mol_ids[i])]);
        }
        confidence = quantile_vec(std::move(probs), 1.0 - min_nuclei_frac);
    }
}

template struct Component<2>;
template struct Component<3>;
template void Component<2>::maximize_indexed<std::int32_t>(
    const Eigen::MatrixXd&, const std::vector<int>&, const std::int32_t*, std::int64_t,
    const std::vector<double>*, double, bool, bool);
template void Component<3>::maximize_indexed<std::int32_t>(
    const Eigen::MatrixXd&, const std::vector<int>&, const std::int32_t*, std::int64_t,
    const std::vector<double>*, double, bool, bool);
template void Component<2>::maximize_indexed<std::int64_t>(
    const Eigen::MatrixXd&, const std::vector<int>&, const std::int64_t*, std::int64_t,
    const std::vector<double>*, double, bool, bool);
template void Component<3>::maximize_indexed<std::int64_t>(
    const Eigen::MatrixXd&, const std::vector<int>&, const std::int64_t*, std::int64_t,
    const std::vector<double>*, double, bool, bool);

} // namespace baysor
