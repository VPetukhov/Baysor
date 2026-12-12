#include "baysor/processing/models/component.h"

#include <limits>
#include <stdexcept>

namespace baysor {

template<int N>
template<class IdxT>
void Component<N>::maximize_indexed(const Eigen::MatrixXd& pos_data,
                                    const std::vector<int>& gene_ids,
                                    const IdxT* mol_ids, std::int64_t n_points,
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
        composition_params.maximize_indexed(gene_ids, mol_ids, n_points);
    }

    if (!freeze_position) {
        const ShapePrior<N>* prior_ptr = shape_prior.has_value() ? &shape_prior.value() : nullptr;
        position_params.maximize_indexed(pos_data, mol_ids, n_points, prior_ptr, n_samples);
    }
}

template struct Component<2>;
template struct Component<3>;
template void Component<2>::maximize_indexed<std::int32_t>(
    const Eigen::MatrixXd&, const std::vector<int>&, const std::int32_t*, std::int64_t,
    bool, bool);
template void Component<3>::maximize_indexed<std::int32_t>(
    const Eigen::MatrixXd&, const std::vector<int>&, const std::int32_t*, std::int64_t,
    bool, bool);
template void Component<2>::maximize_indexed<std::int64_t>(
    const Eigen::MatrixXd&, const std::vector<int>&, const std::int64_t*, std::int64_t,
    bool, bool);
template void Component<3>::maximize_indexed<std::int64_t>(
    const Eigen::MatrixXd&, const std::vector<int>&, const std::int64_t*, std::int64_t,
    bool, bool);

} // namespace baysor
