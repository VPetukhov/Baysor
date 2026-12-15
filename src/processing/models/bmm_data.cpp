#include "baysor/processing/models/bmm_data.h"

#include <algorithm>

namespace baysor {

// main_segment_per_cell[ci]: the segment with the highest fraction of its
// molecules in component ci (0 if none). The selection is independent of the
// map's iteration order: an exact tie goes to the smaller segment id.
template<int N, class IdxT>
static void update_main_segment(BmmData<N, IdxT>& data, int ci) {
    int   best_seg   = 0;
    double best_frac = 0.0;
    int   best_size  = 0;
    int   best_nms   = 0;

    auto wins = [&](int si, int nms, int seg_size, double frac) {
        // Matches Julia: (frac > best_frac + 1e-10) or
        // (nms == seg_size && seg_size > best_size); the two comparisons below
        // that the map order used to decide are ties, resolved by the smaller
        // segment id.
        if (best_seg == 0) {
            return frac > best_frac + 1e-10
                || (nms == seg_size && seg_size > best_size);
        }
        if (frac > best_frac + 1e-10) return true;
        if (frac < best_frac - 1e-10) return false;
        const bool full = (nms == seg_size);
        const bool best_full = (best_nms == best_size);
        if (full && best_full) {
            if (seg_size != best_size) return seg_size > best_size;
        } else if (full && seg_size > best_size) {
            return true;
        } else if (best_full && best_size > seg_size) {
            return false;
        }
        return si < best_seg;
    };

    for (const auto& [si, nms] : data.components[ci].n_molecules_per_segment) {
        if (si <= 0 || si > static_cast<int>(data.n_molecules_per_segment.size())) continue;
        int seg_size = data.n_molecules_per_segment[si - 1];
        if (seg_size <= 0) continue;
        double frac = static_cast<double>(nms) / seg_size;

        if (wins(si, nms, seg_size, frac)) {
            best_frac = frac;
            best_seg  = si;
            best_size = seg_size;
            best_nms  = nms;
        }
    }
    data.main_segment_per_cell[ci] = best_seg;
}

template<int N, class IdxT>
std::vector<int> BmmData<N, IdxT>::cell_of_guid() const {
    int max_guid = 0;
    for (const auto& c : components) max_guid = std::max(max_guid, c.guid);
    std::vector<int> out(static_cast<std::size_t>(max_guid) + 1, 0);
    for (int ci = 0; ci < n_components(); ++ci) {
        if (components[ci].guid > 0) out[static_cast<std::size_t>(components[ci].guid)] = ci + 1;
    }
    return out;
}

template<int N, class IdxT>
void BmmData<N, IdxT>::assign(std::int64_t mol_id, int component_id) {
    assignment[mol_id] = component_id;
}

template<int N, class IdxT>
void BmmData<N, IdxT>::update_n_mols_per_segment() {
    if (segment_per_molecule.empty()) return;

    // Clear per-component segment counts
    for (auto& comp : components) {
        comp.n_molecules_per_segment.clear();
    }

    // Accumulate
    const std::int64_t n = n_molecules();
    for (std::int64_t i = 0; i < n; ++i) {
        int c_cell = assignment[i];
        int c_seg  = segment_per_molecule[i];
        if (c_cell <= 0 || c_seg <= 0) continue;
        components[c_cell - 1].n_molecules_per_segment[c_seg]++;
    }

    main_segment_per_cell.resize(n_components());
    for (int ci = 0; ci < n_components(); ++ci) {
        update_main_segment(*this, ci);
    }
}

template<int N, class IdxT>
void BmmData<N, IdxT>::update_n_mols_per_segment_of(
    int ci, const IdsByComponent<IdxT>& ids_by_comp) {
    auto& seg_map = components[ci].n_molecules_per_segment;
    seg_map.clear();
    const IdxT* ids = ids_by_comp.begin(ci);
    const std::int64_t nm = ids_by_comp.size(ci);
    for (std::int64_t k = 0; k < nm; ++k) {
        int c_seg = segment_per_molecule[ids[k]];
        if (c_seg <= 0) continue;
        seg_map[c_seg]++;
    }
    update_main_segment(*this, ci);
}

template struct BmmData<2, NarrowMoleculeIndex>;
template struct BmmData<3, NarrowMoleculeIndex>;
template struct BmmData<2, WideMoleculeIndex>;
template struct BmmData<3, WideMoleculeIndex>;

template struct IdsByComponent<NarrowMoleculeIndex>;
template struct IdsByComponent<WideMoleculeIndex>;
template struct BmmWorkspace<NarrowMoleculeIndex>;
template struct BmmWorkspace<WideMoleculeIndex>;

} // namespace baysor
