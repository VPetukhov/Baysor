#include "baysor/processing/models/cell_stats.h"

#include "baysor/data_loading/data.h"

namespace baysor {

template<class IdxT>
CellMoleculeSums cell_molecule_sums(const MoleculeData& data,
                                    const std::vector<double>* assignment_confidence,
                                    const IdxT* ids, std::int64_t n) {
    CellMoleculeSums sums;
    sums.n_molecules = n;
    const std::int64_t n_prior = static_cast<std::int64_t>(data.prior_segmentation.size());
    const bool has_z = !data.z.empty();
    for (std::int64_t k = 0; k < n; ++k) {
        const std::size_t mol = static_cast<std::size_t>(ids[k]);
        sums.sum_x += data.x[mol];
        sums.sum_y += data.y[mol];
        if (has_z) sums.sum_z += data.z[mol];
        sums.sum_confidence += data.confidence[mol];
        if (assignment_confidence != nullptr) {
            sums.sum_assignment_confidence += (*assignment_confidence)[mol];
        }
        if (static_cast<std::int64_t>(mol) < n_prior) {
            const int lab = data.prior_segmentation[mol];
            if (lab > 0) sums.prior_counts[lab]++;
        }
    }
    return sums;
}

template<class IdxT>
std::pair<std::int64_t, std::int64_t> cell_cluster_modes(
    const std::vector<int>& cluster_per_molecule, const IdxT* ids, std::int64_t n) {
    std::unordered_map<int, std::int64_t> counts;
    for (std::int64_t k = 0; k < n; ++k) {
        counts[cluster_per_molecule[static_cast<std::size_t>(ids[k])]]++;
    }
    std::int64_t mc = 0, mc2 = 0;
    for (const auto& [cluster, count] : counts) {
        if (count > mc) {
            mc2 = mc;
            mc = count;
        } else if (count > mc2) {
            mc2 = count;
        }
    }
    return {mc, mc2};
}

template CellMoleculeSums cell_molecule_sums<NarrowMoleculeIndex>(
    const MoleculeData&, const std::vector<double>*, const NarrowMoleculeIndex*, std::int64_t);
template CellMoleculeSums cell_molecule_sums<WideMoleculeIndex>(
    const MoleculeData&, const std::vector<double>*, const WideMoleculeIndex*, std::int64_t);
template std::pair<std::int64_t, std::int64_t> cell_cluster_modes<NarrowMoleculeIndex>(
    const std::vector<int>&, const NarrowMoleculeIndex*, std::int64_t);
template std::pair<std::int64_t, std::int64_t> cell_cluster_modes<WideMoleculeIndex>(
    const std::vector<int>&, const WideMoleculeIndex*, std::int64_t);

} // namespace baysor
