#pragma once

#include "baysor/processing/models/component.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/assignment_history.h"
#include "baysor/processing/models/bmm_workspace.h"
#include "baysor/processing/models/expected_counts.h"
#include <vector>
#include <string>
#include <any>
#include <limits>
#include <unordered_map>
#include <Eigen/Dense>

namespace baysor {

/// `BmmData::cluster_per_cell` entry for a cell without any informative vote
/// (every molecule of the cell has a missing gene): the cell has no molecule
/// cluster, so the E-step applies no cluster-mismatch penalty for it.
inline constexpr int kNoClusterVote = std::numeric_limits<int>::min();

/// Core data structure for the Bayesian Mixture Model.
/// Holds all molecule data, components (cells), and algorithm state.
///
/// Template parameter N = spatial dimensionality (2 or 3).
template<int N>
struct BmmData {
    // --- Static molecule data ---
    Eigen::MatrixXd position_data;                  // N x n_molecules
    std::vector<int> composition_data;              // gene IDs per molecule (or -1 for missing)
    std::vector<double> confidence;                 // per-molecule confidence
    std::vector<int> cluster_per_molecule;           // MRF cluster assignment (empty if unused)
    std::vector<int> segment_per_molecule;           // prior segmentation labels (empty if unused)
    std::vector<double> nuclei_prob_per_molecule;    // nuclei probability (empty if unused)

    // --- MRF graph ---
    AdjList adj_list;

    // --- Components (cells) ---
    std::vector<Component<N>> components;
    std::vector<int> assignment;                     // molecule -> component index (0 = noise)
    int max_component_guid = 0;

    // --- Noise model ---
    double noise_position_density = 0.0;
    double noise_density = 0.0;

    // --- Per-cell metadata ---
    /// Modal molecule cluster of each cell (0 = none, kNoClusterVote = no
    /// informative vote). Empty without molecule clusters.
    std::vector<int> cluster_per_cell;

    // --- Prior segmentation bookkeeping ---
    std::vector<int> n_molecules_per_segment;
    std::vector<int> main_segment_per_cell;

    // --- Algorithm parameters ---
    double prior_seg_confidence = 0.5;
    double cluster_penalty_mult = 0.25;
    bool use_gene_smoothing = true;
    double min_nuclei_frac = 0.1;
    double mrf_strength = 0.1;
    double real_edge_weight = 1.0;

    // --- Tracing ---
    AssignmentHistory assignment_history;   // global GUIDs per molecule, delta-encoded
    std::vector<std::unordered_map<int, int>> n_components_trace;
    /// Per BMM iteration (index iter - 1): fraction of molecules whose E-step
    /// assignment changed. Read by the plateau rule.
    std::vector<double> change_frac_trace;

    // --- Output: per-molecule assignment confidence (fraction of history agreeing with final) ---
    std::vector<double> assignment_confidence;

    // --- Expected counts (optional output; see expected_counts.h) ---
    /// When set, bmm() sums the E-step posterior over the history window into
    /// it. Read-only with respect to the algorithm: the result does not change.
    ExpectedCountsAccumulator* expected_counts = nullptr;
    bool expected_counts_active = false;   ///< set by bmm() for window iterations

    // --- Scratch buffers of the BMM loop (no algorithm state) ---
    BmmWorkspace workspace;

    // --- Accessors ---
    int n_molecules() const { return static_cast<int>(position_data.cols()); }
    int n_components() const { return static_cast<int>(components.size()); }
    int n_genes() const { return components.empty() ? 0 : components[0].composition_params.size(); }

    /// Assign molecule to component, updating segment bookkeeping
    void assign(int mol_id, int component_id);

    /// Update n_molecules_per_segment and main_segment_per_cell
    void update_n_mols_per_segment();

    /// update_n_mols_per_segment() for component ci (0-based) only, from
    /// `ids_by_comp`, the grouping of the current assignment. Gives the same
    /// map (contents and iteration order) as the serial molecule loop.
    /// main_segment_per_cell must already have n_components() entries;
    /// different components may be updated concurrently.
    void update_n_mols_per_segment_of(int ci, const IdsByComponent& ids_by_comp);
};

extern template struct BmmData<2>;
extern template struct BmmData<3>;

} // namespace baysor
