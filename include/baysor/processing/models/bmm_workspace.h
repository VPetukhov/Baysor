#pragma once

#include "baysor/processing/models/molecule_index.h"
#include "baysor/utils/julia_int_dict.h"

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
    /// The cells hold counters of at most block_len molecules (n_blocks is at
    /// most 4 x threads), so the molecule-ID type is exact: int32 costs 4 bytes
    /// per cell below 2^31 molecules and is what earlier versions used.
    std::vector<IdxT> group_hist;
    /// Same histogram for the prior-segmentation bookkeeping, whose cells hold
    /// write positions into an array of up to 2 x n_changed entries. Only
    /// allocated (and only used) when those positions do not fit IdxT, i.e. in
    /// narrow mode above 2^30 molecules; otherwise `group_hist` is reused.
    std::vector<std::int64_t> seg_op_hist;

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
