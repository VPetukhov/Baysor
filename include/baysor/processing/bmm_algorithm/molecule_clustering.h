#pragma once

#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/processing/color_utils.h"
#include "baysor/utils/options.h"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

namespace baysor {

/// Result of MRF-based molecule clustering
struct ClusteringResult {
    Eigen::MatrixXd exprs;              // n_clusters × n_genes expression profiles
    std::vector<int> assignment;         // per-molecule cluster ID (1-based)
    Eigen::MatrixXf assignment_probs;    // n_clusters × n_molecules soft assignments
    std::vector<double> diffs;           // max_diff convergence trace
    std::vector<double> change_fracs;    // fraction-changed convergence trace
    std::shared_ptr<NcvProjectedModel> ncv_projected_model;
    // MRF EM only, per iteration: share of molecules whose confidence-weighted
    // probability change is >= the stop tolerance. This is the statistic the
    // report plots; it is tracked without changing the stop rule.
    std::vector<double> above_tol_fracs;
    double stop_tolerance = 0.01;
    int stop_window = 21;                ///< consecutive iterations the rule requires
    bool converged = false;              ///< the stop rule fired before max_iters
    int stop_iteration = 0;              ///< iterations actually run
    bool stopped_at_max_iters = false;   ///< no plateau before the cap
};

/// MRF clustering: the neighbour weight is max(mrf_weight,
/// kMrfWeightPerCluster * K / d̄), where d̄ is the mean over molecules of the
/// summed confidence-weighted edge weights, sum_j w_ij * confidence_j (the
/// scale of the MRF term: mean-field amplifies spatial patterns only above
/// mrf_weight ~ K / d̄). Fixed: not configurable.
inline constexpr double kMrfWeightPerCluster = 1.0;

/// MRF clustering: share of the previous probabilities kept by the damped
/// mean-field E-step, p = kMrfDamping * p_prev + (1 - kMrfDamping) * p_E.
/// Strong neighbour weights make the synchronous update oscillate without it.
inline constexpr double kMrfDamping = 0.5;

/// Sum over the molecules i < n with counted[i] != 0 (nullptr: all) of
/// sum_j w_ij * confidence[j] over their graph neighbours: the numerator of d̄.
double mrf_neighbour_weight_sum(const MoleculeGraph& graph, const double* confidence,
                                std::int64_t n, const std::uint8_t* counted = nullptr);

/// The MRF neighbour weight for K clusters from the sum over `n_molecules`
/// molecules (above): max(floor, kMrfWeightPerCluster * K / d̄). `verbose` logs
/// d̄ and the effective weight. Without molecules the floor.
double mrf_weight_for_clusters(double weight_sum, std::int64_t n_molecules, int n_clusters,
                               double floor, bool verbose = true);

struct GraphClusteringSummary {
    int micro_clusters = 0;
    int final_clusters = 0;
    double chosen_resolution = 1.0;
};

struct ClusteringOptions {
    ClusterMethod method = ClusterMethod::Louvain;
    int n_clusters = 4;
    double resolution = 1.0;
    int graph_k = 15;
    int spatial_k = 0;
    int n_dims = 20;
    int basis_sample_size = 100000;
};

/// Dispatcher of the graph-based molecule-clustering methods (louvain/leiden):
/// they run on the NCV basis anchors. Other methods are the caller's concern.
/// `IdxT` is the molecule-ID type of the molecules' NCV projection.
template <class IdxT = NarrowMoleculeIndex>
ClusteringResult cluster_molecules(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const ClusteringOptions& options,
    bool verbose = true
);

/// Louvain partition of the basis-anchor similarity graph (indices are
/// anchors, bounded by --cluster-basis-sample-size, so 32-bit).
std::vector<int> louvain_partition(
    const AdjList<NarrowMoleculeIndex>& graph,
    double resolution = 1.0,
    int max_passes = 100
);

std::vector<int> leiden_partition(
    const AdjList<NarrowMoleculeIndex>& graph,
    double resolution = 1.0,
    int max_passes = 100
);

namespace detail {

/// One Louvain/Leiden aggregation step: `membership` maps the nodes of `graph`
/// to the 0-based communities 0..n_comms-1. Edge weights sum per community
/// pair; each node's adjacency list is sorted by neighbour id, independent of
/// the input adjacency order.
AdjList<NarrowMoleculeIndex> aggregate_louvain_graph(
    const AdjList<NarrowMoleculeIndex>& graph,
    const std::vector<int>& membership,
    int n_comms
);

} // namespace detail

AdjList<NarrowMoleculeIndex> build_knn_similarity_graph(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    int k
);

std::vector<int> graph_partition_to_target(
    const AdjList<NarrowMoleculeIndex>& graph,
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    ClusterMethod method,
    int target_clusters,
    double resolution_seed = 1.0,
    int max_passes = 100,
    GraphClusteringSummary* summary = nullptr
);

namespace detail {

/// Molecules with a known gene, grouped by gene in increasing molecule order
/// (CSR): `offsets` gets n_genes + 1 entries and the returned vector holds the
/// molecules of the 0-based gene column g in [offsets[g], offsets[g + 1]).
/// keep(i) selects the molecules. `n_rows` limits the read to the first rows
/// of a reusable buffer (-1: all of `genes`), so a stream read whose vectors
/// keep their capacity never groups stale rows of an earlier chunk.
template<class IdxT, class Keep>
std::vector<IdxT> molecules_by_gene(const std::vector<int>& genes, int n_genes,
                                    std::vector<std::int64_t>& offsets, Keep keep,
                                    std::int64_t n_rows = -1) {
    const std::size_t n = n_rows < 0
        ? genes.size()
        : std::min(static_cast<std::size_t>(n_rows), genes.size());
    offsets.assign(static_cast<std::size_t>(n_genes) + 1, 0);
    for (std::size_t i = 0; i < n; ++i)
        if (keep(i) && genes[i] >= 1) ++offsets[static_cast<std::size_t>(genes[i])];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<IdxT> mols(static_cast<std::size_t>(offsets.back()));
    std::vector<std::int64_t> next(offsets.begin(), offsets.end() - 1);
    for (std::size_t i = 0; i < n; ++i) {
        if (!keep(i) || genes[i] < 1) continue;
        mols[static_cast<std::size_t>(next[static_cast<std::size_t>(genes[i] - 1)]++)] =
            static_cast<IdxT>(i);
    }
    return mols;
}

/// The MRF EM's initial expression profiles from an already normalised
/// gene-pair matrix: FastICA, or an empty matrix when ICA fails (the caller
/// then uses hash_initial_profiles()). `n_genes` is the gene panel's size (the
/// profile matrix has one column per gene). The dense overload is today's dense
/// whitening; the sparse overload uses the truncated eigenpairs.
Eigen::MatrixXd ica_initial_profiles(const Eigen::MatrixXd& cor_mat, int n_genes,
                                    int n_clusters, bool verbose = true);
Eigen::MatrixXd ica_initial_profiles(const Eigen::SparseMatrix<double>& cor_mat, int n_genes,
                                    int n_clusters, bool verbose = true);

/// The deterministic hash-perturbed gene-frequency initialisation of the MRF
/// clustering when no ICA start is available. `gene_counts` holds one count per
/// gene of the panel (entry 0 = gene 1): the chunked fit passes the core rows
/// of its chunks, so the start follows the frequencies of the rows it sees.
Eigen::MatrixXd hash_initial_profiles(const std::vector<std::int64_t>& gene_counts,
                                      int n_clusters);

/// True when each of the last `window` entries of `above_tol_counts` is at
/// most 0.1 % of `n_mols` (the quantile stop of the MRF EM).
bool mrf_quantile_stop_reached(const std::vector<std::int64_t>& above_tol_counts,
                               std::int64_t n_mols, int window);

/// Level of probability `p` in the 16-bit copy from which the E-step reads the
/// neighbours' probabilities of the previous iteration: round(65535 p),
/// clamped to [0, 65535]; NaN maps to 0. Level 0 is the only one below the
/// 1e-5 cut-off of the neighbour sum (level 1 is 1.53e-5).
std::uint16_t mrf_quantise(float p);

// The MRF EM kernel, shared by the test reference and the chunked fit
// (chunk_fits.cpp). `probs` is n_clusters x n with the cluster fastest (the
// column-major `Eigen::MatrixXf(n_clusters, n)`), `genes` are 1-based (0: no
// gene), `exprs` is n_clusters x n_genes.

/// The initial probabilities: exprs(k, gene) normalised per molecule (Julia's
/// init_assignment_probs_inner).
void mrf_init_probs(const int* genes, std::int64_t n, const Eigen::MatrixXd& exprs,
                    float* probs);

/// The convergence statistics of one E-step, reduced over fixed 512-row
/// blocks (independent of the thread count).
struct MrfStepStats {
    double max_diff = 0.0;
    /// Counted rows whose confidence-weighted change exceeded 1e-7.
    std::int64_t changed = 0;
    /// All rows whose change is >= the tolerance (the stop rule's count).
    std::int64_t above_tol = 0;
    /// Counted rows whose change is >= the tolerance (the reported share).
    std::int64_t above_tol_counted = 0;
};

/// One E-step: the new probabilities from the neighbours' previous ones (read
/// from a 16-bit copy whose per-row record starts with the confidence) and
/// the profiles. `counted` (nullable: every row) selects the rows of the
/// `changed` and `above_tol_counted` counts. `nbr_recs` is the caller's
/// buffer for the copy; it only grows. `damping` > 0 keeps that share of the
/// previous probabilities (the change statistics are of the damped values);
/// the run passes kMrfDamping.
MrfStepStats mrf_e_step(const int* genes, const double* confidence, std::int64_t n,
                        const MoleculeGraph& graph, const Eigen::MatrixXd& exprs,
                        double mrf_weight, double tolerance, const std::uint8_t* counted,
                        float* probs, std::vector<std::uint16_t>* nbr_recs,
                        double damping = 0.0);

/// The M-step's normalisation of the summed profiles in place: (x + 1) /
/// (row sum + 1) during the iterations, x / row sum for the final profiles
/// (a row without mass stays as it is).
void mrf_normalise_profiles(Eigen::MatrixXd* exprs, bool pseudocount);

/// The arg max cluster (1-based) of row `i`.
inline int mrf_label(const float* probs, int n_clusters, std::int64_t i) {
    const float* p = probs + static_cast<std::size_t>(i) * static_cast<std::size_t>(n_clusters);
    int best_k = 0;
    for (int k = 1; k < n_clusters; ++k)
        if (p[k] > p[best_k]) best_k = k;
    return best_k + 1;
}

} // namespace detail

/// Gene panels up to this size whiten the ICA input with the dense covariance
/// eigen-decomposition (Julia's algorithm, O(genes^3)); larger panels use the
/// top-k eigenpairs of a truncated SVD (irlba). Both give the same eigenpairs
/// up to the eigenvector signs, which are arbitrary in the dense solver and
/// change the FastICA start point.
constexpr int ica_dense_whitening_max_genes = 3000;

namespace detail {

/// Top-k eigenpairs of the row covariance of an ICA input matrix, in
/// decreasing eigenvalue order.
struct IcaWhitening {
    Eigen::VectorXd eigenvalues;   // k
    Eigen::MatrixXd eigenvectors;  // n_features × k
};

/// Dense covariance + full symmetric eigen-decomposition (Julia's whitening);
/// `centred`, when given, receives the centred matrix. Both whitenings throw
/// std::invalid_argument if k > min(rows, cols).
IcaWhitening dense_whitening_with_centred(const Eigen::MatrixXd& X, int k,
                                          Eigen::MatrixXd* centred);

/// Truncated SVD (irlba) of the implicitly centred X; each eigenvector's
/// largest-magnitude entry is positive.
IcaWhitening ica_whitening_truncated(const Eigen::SparseMatrix<double>& X, int k);

} // namespace detail

/// The NCV model that graph clustering (louvain/leiden) fits and shares with
/// the NCV colour step (ClusteringResult::ncv_projected_model). With
/// `include_full_projection` false only the gene vectors are needed.
template <class IdxT = NarrowMoleculeIndex>
std::shared_ptr<NcvProjectedModel> fit_graph_clustering_ncv_model(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    int spatial_k,
    int n_dims,
    int basis_sample_size,
    bool include_full_projection = true
);

} // namespace baysor
