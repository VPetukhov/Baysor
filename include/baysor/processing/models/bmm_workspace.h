#pragma once

#include "baysor/processing/models/molecule_index.h"
#include "baysor/utils/julia_int_dict.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace baysor {

/// Molecule ids grouped by component in CSR form: the ids of component c
/// (0-based) are ids[offsets[c] .. offsets[c + 1]), in ascending order (the
/// same content and order as split_ids(assignment, nc, drop_zero=true)).
/// Molecules with assignment 0 (noise) are not stored.
///
/// The ids are molecule IDs, so their element type is IdxT (32- or 64-bit by
/// data size, see molecule_index.h); the offsets are always 64-bit and hold up
/// to n_molecules entries.
template<class IdxT = NarrowMoleculeIndex>
struct IdsByComponent {
    using MolIdx = IdxT;
    std::vector<std::int64_t> offsets;  // size n_groups + 1
    std::vector<IdxT> ids;

    int n_groups() const {
        return offsets.empty() ? 0 : static_cast<int>(offsets.size()) - 1;
    }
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

/// counting_sort_positions() over all groups, then `offsets` (n_groups + 1
/// entries, 64-bit) gets the group starts (the last one is the total). The
/// scatter is
///
///     out[offsets[c] + hist[blk * n_groups + c]++] = element;
///
/// which is the same stable order as storing absolute positions.
template<class HistT>
inline void counting_sort_offsets(HistT* hist, int n_blocks, int n_groups,
                                  std::int64_t* offsets) {
    counting_sort_positions(hist, n_blocks, n_groups, 0, n_groups, offsets + 1);
    offsets[0] = 0;
    for (int c = 0; c < n_groups; ++c) offsets[c + 1] += offsets[c];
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
    using MolIdx = IdxT;

    // E-step: Jacobi target and per-worker candidate buffers.
    std::vector<int> new_assignment;
    struct alignas(kCacheLine) EstepScratch {
        JuliaIntDoubleDict component_weights;
        std::vector<int>    adj_classes;
        std::vector<double> adj_weights;
        std::vector<double> denses;
    };
    std::vector<EstepScratch> estep;

    // Grouping of molecules by component. After maximize() it is the M-step
    // grouping of the current assignment, which stays valid until the next
    // E-step changes the assignment.
    IdsByComponent<IdxT> ids_by_comp;
    /// Per-block histograms of the counting sort, n_blocks x n_components.
    /// The cells first hold counters of one block (at most block_len
    /// molecules), then a write position relative to the group's start (at
    /// most the group's size, i.e. n for ids_by_comp and n for the
    /// prior-segmentation operations), so the molecule-ID type is exact: int32
    /// costs 4 bytes per cell below 2^31 molecules, as in earlier versions.
    std::vector<IdxT> group_hist;


    // O(n) loops run over n_blocks fixed molecule blocks of block_len
    // (set by prepare_workspace in bmm_algorithm.cpp).
    int n_blocks = 1;
    std::int64_t block_len = 1;

    // Applying the E-step result
    std::vector<std::int64_t> block_count;
    struct alignas(kCacheLine) BlockIds {
        std::vector<IdxT> ids;
    };
    std::vector<BlockIds> changed;           // per block, with prior segments
    std::vector<std::int64_t> seg_op_offsets;  // per-component segment-map operations
    std::vector<IdxT> seg_ops;                 // +mol + 1 / -mol - 1, a signed molecule id
    std::int64_t n_changed = 0;

    // M-step: per-worker arenas for the cluster-mode count maps
    std::vector<std::vector<std::byte>> cluster_mode_arena;

    // drop_unused_components
    std::vector<int> id_map;
    bool dropping = false;

    // Connected-component split: position of each molecule inside its
    // cell's id list (molecule-indexed, written per cell), and per-worker
    // BFS scratch plus the molecules to reset to noise.
    std::vector<IdxT> mol_pos;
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
