#pragma once

#include "baysor/processing/models/molecule_index.h"
#include "baysor/utils/julia_int_dict.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace baysor {

/// Molecule ids grouped by component in CSR form: the ids of component c
/// (0-based) are ids[offsets[c] .. offsets[c + 1]), in ascending order.
/// Molecules with assignment 0 (noise) are not stored.
///
/// The ids are molecule IDs, so their element type is IdxT (32- or 64-bit by
/// data size, see molecule_index.h); the offsets are always 64-bit and hold up
/// to n_molecules entries.
template<class IdxT = NarrowMoleculeIndex>
struct IdsByComponent {
    std::vector<std::int64_t> offsets;  // size n_groups + 1
    std::vector<IdxT> ids;

    const IdxT* begin(int c) const { return ids.data() + offsets[c]; }
    std::int64_t size(int c) const { return offsets[c + 1] - offsets[c]; }
};

/// Counting-sort positions of the groups [c0, c1) of a `n_blocks x n_groups`
/// histogram: the cells of blocks in index order become the first output
/// position of their block *relative to the group's start*, and sizes[c] gets
/// the size of group c. Groups are independent, so disjoint ranges can run in
/// parallel. Relative positions make a narrow histogram type safe no matter
/// how many groups there are: a cell only has to hold the elements of its own
/// group, so `HistT` = the molecule-ID type works even when the total exceeds
/// it.
template<class HistT>
inline void counting_sort_positions(HistT* hist, int n_blocks, int n_groups, int c0, int c1,
                                    std::int64_t* sizes) {
    std::fill(sizes + c0, sizes + c1, std::int64_t{0});
    for (int blk = 0; blk < n_blocks; ++blk) {
        HistT* row = hist + static_cast<std::size_t>(blk) * n_groups;
        for (int c = c0; c < c1; ++c) {
            const std::int64_t count = static_cast<std::int64_t>(row[c]);
            row[c] = static_cast<HistT>(sizes[c]);
            sizes[c] += count;
        }
    }
}

/// Per-worker (per-block) scratch sits on its own cache lines: the vectors'
/// headers are written on every push_back, and adjacent headers written by
/// different workers would otherwise share a line (false sharing).
constexpr std::size_t kCacheLine = 64;

/// Scratch state of the BMM loop, kept across iterations so that the E-step,
/// the M-step and the connected-component split do not allocate per call.
/// Holds no algorithm state: every buffer is (re)initialized before use.
template<class IdxT = NarrowMoleculeIndex>
struct BmmWorkspace {
    // E-step: Jacobi target and per-worker candidate buffers.
    std::vector<int> new_assignment;
    struct alignas(kCacheLine) EstepScratch {
        JuliaIntDoubleDict component_weights;
        std::vector<int>    adj_classes;
        std::vector<double> adj_weights;
        std::vector<double> denses;
        std::vector<std::pair<int, int>> seg_info;  // prior segments: main segment, molecules
    };
    std::vector<EstepScratch> estep;

    // Grouping of molecules by component. After maximize() it is the M-step
    // grouping of the current assignment, which stays valid until the next
    // E-step changes the assignment.
    IdsByComponent<IdxT> ids_by_comp;
    /// Per-block histograms of the counting sort, n_blocks x n_components.
    /// The cells first hold counters of one block (at most block_len
    /// molecules), then a write position relative to the group's start (at
    /// most the group's size, i.e. n for ids_by_comp), so the molecule-ID type
    /// is exact: 4 bytes per cell below 2^31 molecules.
    std::vector<IdxT> group_hist;


    // O(n) loops run over n_blocks fixed molecule blocks of block_len
    // (set by prepare_workspace in bmm_algorithm.cpp).
    int n_blocks = 1;
    std::int64_t block_len = 1;

    // Applying the E-step result
    std::vector<std::int64_t> block_count;
    std::int64_t n_changed = 0;

    // M-step: per-worker dense cluster-id counts for the per-cell mode, with
    // the id range of cluster_per_molecule (`cluster_mode_ready` is reset by
    // maximize() so a standalone call sees changed cluster data).
    struct alignas(kCacheLine) ClusterModeScratch {
        std::vector<int> counts;
        std::vector<int> touched;
    };
    std::vector<ClusterModeScratch> cluster_mode;
    int cluster_mode_min = 0;
    int cluster_mode_span = 0;
    bool cluster_mode_ready = false;

    // Hard prior consistency: per-worker dense component counts for one segment.
    struct alignas(kCacheLine) PriorScratch {
        std::vector<int> counts;
        std::vector<int> touched;
    };
    std::vector<PriorScratch> prior_scratch;

    // drop_unused_components
    std::vector<int> id_map;
    bool dropping = false;

    // Connected-component split: per-worker BFS scratch plus the molecules
    // to reset to noise (the positions inside a cell's id list reuse
    // new_assignment).
    struct alignas(kCacheLine) SplitScratch {
        std::vector<IdxT> label;
        std::vector<IdxT> queue;
        std::vector<IdxT> cc_size;
        std::vector<IdxT> dropped;
    };
    std::vector<SplitScratch> split_scratch;
};

extern template struct IdsByComponent<NarrowMoleculeIndex>;
extern template struct IdsByComponent<WideMoleculeIndex>;
extern template struct BmmWorkspace<NarrowMoleculeIndex>;
extern template struct BmmWorkspace<WideMoleculeIndex>;

} // namespace baysor
