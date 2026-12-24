#pragma once

#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/models/component.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/processing/models/assignment_vote_table.h"
#include "baysor/processing/models/bmm_workspace.h"
#include "baysor/processing/models/expected_counts.h"
#include <limits>
#include <vector>
#include <string>
#include <unordered_map>
#include <Eigen/Dense>

namespace baysor {

/// `BmmData::cluster_per_cell` entry for a cell without any informative vote
/// (every molecule of the cell has a missing gene): the cell has no molecule
/// cluster, so the E-step applies no cluster-mismatch penalty for it. The
/// cell stats report it as 0 (no cluster).
inline constexpr int kNoClusterVote = std::numeric_limits<int>::min();

/// Core data structure for the Bayesian Mixture Model.
/// Holds all molecule data, components (cells), and algorithm state.
///
/// Template parameter N = spatial dimensionality (2 or 3).
/// Template parameter IdxT = molecule-ID element type of the per-edge and
/// per-neighbour ID arrays: int32_t up to 2^31 - 1 molecules, int64_t above
/// (chosen once per chunk by its size, see molecule_index.h). Everything that stores a
/// *cell*, *cluster* or *gene* value keeps its 32-bit element type: a run has
/// far fewer cells than molecules.
template<int N, class IdxT = NarrowMoleculeIndex>
struct BmmData {
    // --- Static molecule data ---
    Eigen::MatrixXd position_data;                  // N x n_molecules
    std::vector<int> composition_data;              // gene IDs per molecule (or -1 for missing)
    std::vector<double> confidence;                 // per-molecule confidence
    std::vector<int> cluster_per_molecule;           // MRF cluster assignment (empty if unused)
    std::vector<int> segment_per_molecule;           // prior segmentation labels (empty if unused)

    // --- MRF graph ---
    MoleculeGraph adj_list;

    // --- Components (cells) ---
    std::vector<Component<N>> components;
    std::vector<int> assignment;                     // molecule -> component index (0 = noise)

    // --- Noise model ---
    double noise_position_density = 0.0;
    double noise_density = 0.0;

    // --- Per-cell metadata ---
    std::vector<int> cluster_per_cell;

    // --- Prior segmentation bookkeeping ---
    std::vector<int> n_molecules_per_segment;
    std::vector<int> main_segment_per_cell;

    // --- Algorithm parameters ---
    double prior_seg_confidence = 0.5;
    double cluster_penalty_mult = 0.25;
    bool use_gene_smoothing = true;
    double mrf_strength = 0.1;

    // --- Tracing ---
    AssignmentVoteTable assignment_history;      // votes of the history window (global GUIDs)
    ComponentTrace n_components_trace;
    /// Per BMM iteration (index iter - 1): fraction of molecules whose E-step
    /// assignment changed. Read by the plateau rule.
    std::vector<double> change_frac_trace;

    // --- Output: per-molecule assignment confidence (fraction of history agreeing with final) ---
    std::vector<double> assignment_confidence;

    // --- Expected counts (optional output; see expected_counts.h) ---
    /// When set, bmm() sums the E-step posterior over the history window into
    /// it. Read-only with respect to the algorithm: the result does not change.
    ExpectedCountsAccumulator* expected_counts = nullptr;

    // --- Scratch buffers of the BMM loop (no algorithm state) ---
    BmmWorkspace<IdxT> workspace;

    // --- Accessors ---
    std::int64_t n_molecules() const {
        return static_cast<std::int64_t>(position_data.cols());
    }
    int n_components() const { return static_cast<int>(components.size()); }
    int n_genes() const { return components.empty() ? 0 : components[0].composition_params.size(); }
    /// GUID -> 1-based component index, indexed by GUID (0: no component;
    /// GUIDs are 1..n_cells_init).
    std::vector<int> cell_of_guid() const;

    /// Update n_molecules_per_segment and main_segment_per_cell
    void update_n_mols_per_segment();

    /// update_n_mols_per_segment() for component ci (0-based) only, from
    /// `ids_by_comp`, the grouping of the current assignment. Gives the same
    /// map contents as the serial molecule loop. main_segment_per_cell must
    /// already have n_components() entries; different components may be
    /// updated concurrently.
    void update_n_mols_per_segment_of(int ci, const IdsByComponent<IdxT>& ids_by_comp);
};

extern template struct BmmData<2, NarrowMoleculeIndex>;
extern template struct BmmData<3, NarrowMoleculeIndex>;
extern template struct BmmData<2, WideMoleculeIndex>;
extern template struct BmmData<3, WideMoleculeIndex>;

} // namespace baysor
