#pragma once

#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/reporting/color_utils.h"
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

struct GraphClusteringSummary {
    int micro_clusters = 0;
    int final_clusters = 0;
    double chosen_resolution = 1.0;
    std::vector<double> move_fracs;
};

struct ClusteringOptions {
    ClusterMethod method = ClusterMethod::Mrf;
    int n_clusters = 4;
    double resolution = 1.0;
    int graph_k = 15;
    int spatial_k = 0;
    int n_dims = 20;
    int basis_sample_size = 100000;
    double tolerance = 0.01;
    double mrf_weight = 1.0;
    int max_iters = -1;
    /// MRF only: receive the profile of every E-step (the tests compare it
    /// with the chunked fit).
    std::vector<Eigen::MatrixXd>* recorded_trajectory = nullptr;
};

/// Dispatcher of the molecule-clustering methods. Only the MRF method uses
/// the molecule graph (and therefore its molecule-ID type); the graph
/// clustering methods (louvain/leiden) run on the basis anchors and take the
/// narrow graph type.
template<class IdxT = NarrowMoleculeIndex>
ClusteringResult cluster_molecules(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const MoleculeGraph<IdxT>& adj_list,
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
/// molecules of the 1-based gene g in [offsets[g], offsets[g + 1]). keep(i)
/// selects the molecules.
template<class IdxT, class Keep>
std::vector<IdxT> molecules_by_gene(const std::vector<int>& genes, int n_genes,
                                    std::vector<std::int64_t>& offsets, Keep keep) {
    offsets.assign(static_cast<std::size_t>(n_genes) + 1, 0);
    for (std::size_t i = 0; i < genes.size(); ++i)
        if (keep(i) && genes[i] >= 1) ++offsets[static_cast<std::size_t>(genes[i])];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<IdxT> mols(static_cast<std::size_t>(offsets.back()));
    std::vector<std::int64_t> next(offsets.begin(), offsets.end() - 1);
    for (std::size_t i = 0; i < genes.size(); ++i) {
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

/// The deterministic hash-perturbed gene-frequency initialisation of
/// cluster_molecules_on_mrf() when no ICA start is available. `gene_counts`
/// holds one count per gene of the panel (entry 0 = gene 1): the monolith counts
/// the genes of every molecule, the chunk fit the core rows of its chunks, so
/// both start from the same frequencies.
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

// The MRF EM kernel, shared by cluster_molecules_on_mrf() and the chunked fit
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
/// buffer for the copy; it only grows.
template<class IdxT>
MrfStepStats mrf_e_step(const int* genes, const double* confidence, std::int64_t n,
                        const MoleculeGraph<IdxT>& graph, const Eigen::MatrixXd& exprs,
                        double mrf_weight, double tolerance, const std::uint8_t* counted,
                        float* probs, std::vector<std::uint16_t>* nbr_recs);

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

/// Core MRF-based categorical EM for molecule clustering.
/// exprs_init: optional pre-computed n_clusters × n_genes expression profiles
///             (e.g. from ICA). Pass nullptr to use deterministic hash fallback.
template<class IdxT = NarrowMoleculeIndex>
ClusteringResult cluster_molecules_on_mrf(
    const std::vector<int>& genes,      // 1-based gene IDs
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<double>& confidence,
    int n_clusters,
    double tolerance = 0.01,
    double mrf_weight = 1.0,
    int max_iters    = -1,              // -1 = auto (max(10000, n_mols/200))
    bool verbose     = true,
    const Eigen::MatrixXd* exprs_init = nullptr,  // nullptr → hash-based fallback
    /// When non-null, receive the profile of every E-step.
    std::vector<Eigen::MatrixXd>* recorded_trajectory = nullptr
);

/// Gene panels up to this size whiten the ICA input with the dense covariance
/// eigen-decomposition (Julia's algorithm, O(genes^3)); larger panels use the
/// top-k eigenpairs of a truncated SVD (irlba). Both give the same eigenpairs
/// up to the eigenvector signs, which are arbitrary in the dense solver and
/// change the FastICA start point.
constexpr int ica_dense_whitening_max_genes = 3000;

/// ICA-initialized molecule clustering (matches Julia's DataFrame wrapper).
/// Computes pairwise gene spatial co-occurrence → FastICA → initializes EM.
/// Falls back to hash initialization if ICA fails to converge.
template<class IdxT = NarrowMoleculeIndex>
ClusteringResult cluster_molecules_ica(
    const std::vector<int>& genes,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<double>& confidence,
    int n_clusters,
    double tolerance = 0.01,
    double mrf_weight = 1.0,
    int max_iters    = -1,
    bool verbose     = true,
    int dense_whitening_max_genes = ica_dense_whitening_max_genes,
    std::vector<Eigen::MatrixXd>* recorded_trajectory = nullptr
);

namespace detail {

/// Top-k eigenpairs of the row covariance of an ICA input matrix, in
/// decreasing eigenvalue order.
struct IcaWhitening {
    Eigen::VectorXd eigenvalues;   // k
    Eigen::MatrixXd eigenvectors;  // n_features × k
};

/// Dense covariance + full symmetric eigen-decomposition (Julia's whitening).
/// Both whitenings throw std::invalid_argument if k > min(rows, cols).
IcaWhitening ica_whitening_dense(const Eigen::MatrixXd& X, int k);

/// Truncated SVD (irlba) of the implicitly centred X; each eigenvector's
/// largest-magnitude entry is positive.
IcaWhitening ica_whitening_truncated(const Eigen::SparseMatrix<double>& X, int k);

/// pairwise_gene_spatial_cor storing only the gene pairs that are neighbours
/// somewhere. The normalising sums run over the non-zeros only, so values can
/// differ from the dense matrix in the last bits.
template<class IdxT = NarrowMoleculeIndex>
Eigen::SparseMatrix<double> sparse_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    double confidence_threshold = 0.95
);

extern template Eigen::SparseMatrix<double> sparse_gene_spatial_cor<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<NarrowMoleculeIndex>&, double);
extern template Eigen::SparseMatrix<double> sparse_gene_spatial_cor<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<WideMoleculeIndex>&, double);

} // namespace detail

/// The NCV model that graph clustering (louvain/leiden) fits and shares with
/// the NCV colour step (ClusteringResult::ncv_projected_model). Checkpoints
/// do not store it: a resumed run refits it with this function (without the
/// projection of every molecule, `include_full_projection`, when only the
/// gene vectors are needed).
std::shared_ptr<NcvProjectedModel> fit_graph_clustering_ncv_model(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    int spatial_k,
    int n_dims,
    int basis_sample_size,
    bool include_full_projection = true
);

ClusteringResult cluster_molecules_louvain(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const AdjList<NarrowMoleculeIndex>& adj_list,
    const std::vector<double>& confidence,
    double resolution = 1.0,
    int graph_k = 15,
    int spatial_k = 0,
    int target_clusters = 4,
    int n_dims = 20,
    int basis_sample_size = 100000,
    bool verbose = true
);

ClusteringResult cluster_molecules_leiden(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const AdjList<NarrowMoleculeIndex>& adj_list,
    const std::vector<double>& confidence,
    double resolution = 1.0,
    int graph_k = 15,
    int spatial_k = 0,
    int target_clusters = 4,
    int n_dims = 20,
    int basis_sample_size = 100000,
    bool verbose = true
);

extern template ClusteringResult cluster_molecules<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, const std::vector<int>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    const std::vector<double>&, const ClusteringOptions&, bool);
extern template ClusteringResult cluster_molecules<WideMoleculeIndex>(
    const Eigen::MatrixXd&, const std::vector<int>&, const MoleculeGraph<WideMoleculeIndex>&,
    const std::vector<double>&, const ClusteringOptions&, bool);
extern template ClusteringResult cluster_molecules_on_mrf<NarrowMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, const Eigen::MatrixXd*,
    std::vector<Eigen::MatrixXd>*);
extern template ClusteringResult cluster_molecules_on_mrf<WideMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<WideMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, const Eigen::MatrixXd*,
    std::vector<Eigen::MatrixXd>*);
extern template ClusteringResult cluster_molecules_ica<NarrowMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, int,
    std::vector<Eigen::MatrixXd>*);
extern template ClusteringResult cluster_molecules_ica<WideMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<WideMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, int,
    std::vector<Eigen::MatrixXd>*);

} // namespace baysor
