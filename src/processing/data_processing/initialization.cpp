#include "baysor/processing/data_processing/initialization.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/options.h"
#include "baysor/utils/general.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace baysor {

// ============================================================================
// Internal helpers
// ============================================================================

static double quantile_vec(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    // Partial selection instead of a full sort: a whole-slide edge list has
    // billions of distances, and the order statistic is the same value.
    const auto n = static_cast<std::int64_t>(v.size());
    double idx = p * static_cast<double>(n - 1);
    const auto lo = static_cast<std::int64_t>(std::floor(idx));
    const auto hi = static_cast<std::int64_t>(std::ceil(idx));
    auto nth = [&](std::int64_t k) {
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
        return v[static_cast<std::size_t>(k)];
    };
    double v_lo = nth(lo);
    if (lo == hi) return v_lo;
    double v_hi = nth(hi);
    double frac = idx - static_cast<double>(lo);
    return v_lo * (1.0 - frac) + v_hi * frac;
}

// select_ids_uniformly: evenly-spaced sample from molecules sorted by coordinate-sum.
// confidence_threshold=0.25 for initialization (much lower than for colors).
// IdxT is the run's molecule-ID type: the candidate list holds one ID per
// molecule, so it stays 32-bit below 2^31 molecules.
template<class IdxT>
static std::vector<IdxT> select_ids_uniformly(
    const Eigen::MatrixXd& pos_data,
    int n,
    const std::vector<double>* confidences,
    double confidence_threshold = 0.25
) {
    // Matches Julia's select_ids_uniformly; the step below divides by n - 1
    if (n <= 1) {
        throw std::runtime_error("n must be > 1");
    }

    const std::int64_t total = static_cast<std::int64_t>(pos_data.cols());

    // Collect high-confidence molecule indices.
    std::vector<IdxT> high_conf_ids;
    high_conf_ids.reserve(static_cast<std::size_t>(total));
    if (confidences != nullptr && !confidences->empty()) {
        for (std::int64_t i = 0; i < total; ++i) {
            if ((*confidences)[static_cast<std::size_t>(i)] >= confidence_threshold) {
                high_conf_ids.push_back(static_cast<IdxT>(i));
            }
        }
    } else {
        high_conf_ids.resize(static_cast<std::size_t>(total));
        std::iota(high_conf_ids.begin(), high_conf_ids.end(), IdxT{0});
    }

    if (static_cast<std::int64_t>(high_conf_ids.size()) < n) {
        spdlog::warn("n={} > high_conf molecules ({}). Using all high-conf molecules.", // GCOVR_EXCL_LINE: dead GCC block; the call executes and is counted on the following line(s)
                     n, high_conf_ids.size());
        n = static_cast<int>(high_conf_ids.size());
    }
    if (n <= 0) return {};

    if (n == 1) return {high_conf_ids[0]};  // a single high-confidence molecule

    // Sort high_conf_ids by sum of coordinates
    std::vector<std::pair<double, IdxT>> sum_ids(high_conf_ids.size());
    for (std::size_t k = 0; k < high_conf_ids.size(); ++k) {
        sum_ids[k] = {pos_data.col(high_conf_ids[k]).sum(), high_conf_ids[k]};
    }
    std::sort(sum_ids.begin(), sum_ids.end());

    const std::int64_t hc = static_cast<std::int64_t>(sum_ids.size());
    // Pick n evenly-spaced indices (matches Julia's unique(round.(range(1, len, length=n))))
    std::vector<IdxT> result;
    result.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const std::int64_t idx =
            static_cast<std::int64_t>(std::round(static_cast<double>(i) *
                                                static_cast<double>(hc - 1) /
                                                static_cast<double>(n - 1)));
        result.push_back(sum_ids[static_cast<std::size_t>(idx)].second);
    }
    return result;
}

// ============================================================================
// build_molecule_graph
// ============================================================================

template<class IdxT>
AdjacencyResult<IdxT> compute_molecule_adjacency(const MoleculeData& data) {
    return adjacency_list<IdxT>(data.position_matrix(), /*filter=*/false, /*n_mads=*/2.0,
                                /*k_adj=*/5, AdjacencyType::Auto);
}

namespace {

/// The min_edge_length a graph build uses: the 30 % quantile of the kept
/// edge lengths, or the injected value scaled to this run's normalization.
template<class IdxT>
double graph_min_edge_length(const AdjacencyResult<IdxT>& edges,
                             const GraphParams* fixed, GraphParams* recorded) {
    double min_edge_length;
    if (fixed) {
        double ratio = 1.0;
        if (fixed->normalization_factor > 0 && edges.normalization_factor > 0)
            ratio = fixed->normalization_factor / edges.normalization_factor;
        min_edge_length = fixed->min_edge_length * ratio;
    } else {
        // quantile_vec() works on its own copy of the lengths, which is
        // released before the adjacency list (the graph stage peak) is built.
        min_edge_length = quantile_vec(edges.edge_dists, 0.3);
    }
    if (recorded != nullptr) {
        recorded->min_edge_length = min_edge_length;
        recorded->normalization_factor = edges.normalization_factor;
    }
    return min_edge_length;
}

}  // namespace

template<class IdxT>
AdjList<IdxT> build_molecule_graph_from_edges(const AdjacencyResult<IdxT>& adj_result,
                                              std::int64_t n,
                                              const GraphParams* fixed,
                                              GraphParams* recorded) {
    // The edge count is 64-bit: a whole slide has more than 2^31 undirected
    // Delaunay edges. Casting it to int made the weights vector length
    // negative and threw "cannot create std::vector larger than max_size()".
    const std::int64_t n_edges = static_cast<std::int64_t>(adj_result.edge_src.size());
    const double min_edge_length = graph_min_edge_length(adj_result, fixed, recorded);

    // The weight is derived from the edge length on the fly instead of being
    // materialized as another n_edges x 8 byte array.
    return AdjList<IdxT>::from_edge_list_with_distances(
        adj_result.edge_src.data(),
        adj_result.edge_dst.data(),
        adj_result.edge_dists.data(),
        min_edge_length,
        n_edges,
        n
    );
}

template<class IdxT>
MoleculeGraph<IdxT> build_molecule_graph_compact_from_edges(
    const AdjacencyResult<IdxT>& adj_result, std::int64_t n,
    const GraphParams* fixed, GraphParams* recorded
) {
    const std::int64_t n_edges = static_cast<std::int64_t>(adj_result.edge_src.size());
    const double min_edge_length = graph_min_edge_length(adj_result, fixed, recorded);
    return MoleculeGraph<IdxT>::from_sorted_edges_with_distances(
        adj_result.edge_src.data(),
        adj_result.edge_dst.data(),
        adj_result.edge_dists.data(),
        min_edge_length,
        n_edges,
        n
    );
}

template<class IdxT>
MoleculeGraph<IdxT> build_molecule_graph_compact(
    const MoleculeData& data,
    bool filter,
    bool use_local_gene_similarities,
    AdjacencyType type,
    int composition_neighborhood,
    int n_gene_pcs,
    std::optional<AdjacencyResult<IdxT>> precomputed_edges,
    const GraphParams* fixed_graph,
    GraphParams* recorded_graph
) {
    if (precomputed_edges.has_value() && precomputed_edges->normalize_rng_draws == 0) {
        if (filter) {
            filter_long_edges(*precomputed_edges, /*n_mads=*/2.0, fixed_graph,
                              precomputed_edges->normalization_factor, recorded_graph);
        }
        return build_molecule_graph_compact_from_edges<IdxT>(
            *precomputed_edges, data.n_molecules(), fixed_graph, recorded_graph);
    }

    precomputed_edges.reset();
    AdjacencyResult<IdxT> edges =
        adjacency_list<IdxT>(data.position_matrix(), /*filter=*/false, /*n_mads=*/2.0,
                             /*k_adj=*/5, type);
    if (filter) {
        filter_long_edges(edges, /*n_mads=*/2.0, fixed_graph,
                          edges.normalization_factor, recorded_graph);
    }
    return build_molecule_graph_compact_from_edges<IdxT>(
        edges, data.n_molecules(), fixed_graph, recorded_graph);
}

template<class IdxT>
AdjList<IdxT> build_molecule_graph(
    const MoleculeData& data,
    bool filter,
    bool use_local_gene_similarities,
    AdjacencyType type,
    int composition_neighborhood,
    int n_gene_pcs,
    std::optional<AdjacencyResult<IdxT>> precomputed_edges,
    const GraphParams* fixed_graph,
    GraphParams* recorded_graph
) {
    // Without duplicate coordinates the triangulation is a pure function of
    // the positions and draws no RNG, so the precomputed edges equal a
    // recomputation. With duplicates each computation draws its own jitter,
    // so recompute as if no edges had been passed.
    if (precomputed_edges.has_value() && precomputed_edges->normalize_rng_draws == 0) {
        if (filter) {
            filter_long_edges(*precomputed_edges, /*n_mads=*/2.0, fixed_graph,
                              precomputed_edges->normalization_factor, recorded_graph);
        }
        return build_molecule_graph_from_edges<IdxT>(
            *precomputed_edges, data.n_molecules(), fixed_graph, recorded_graph);
    }

    // The precomputed list is unusable here; drop it before the second
    // adjacency is built so that it does not sit in the peak.
    precomputed_edges.reset();

    // Two statements, not a nested call: the by-value position matrix of
    // adjacency_list() lives until the end of the full expression, so in a
    // nested call it would still be alive while the CSR is built.
    AdjacencyResult<IdxT> edges =
        adjacency_list<IdxT>(data.position_matrix(), /*filter=*/false, /*n_mads=*/2.0,
                             /*k_adj=*/5, type);
    if (filter) {
        filter_long_edges(edges, /*n_mads=*/2.0, fixed_graph,
                          edges.normalization_factor, recorded_graph);
    }
    return build_molecule_graph_from_edges<IdxT>(
        edges, data.n_molecules(), fixed_graph, recorded_graph);
}

// ============================================================================
// cell_centers_uniformly<N>
// ============================================================================

template<int N, class IdxT>
InitialParams<N> cell_centers_uniformly(
    const Eigen::MatrixXd& pos_data,
    int n_clusters,
    const std::vector<double>* confidences,
    double scale,
    const std::vector<IdxT>* fixed_center_ids
) {
    using Mat = Eigen::Matrix<double, N, N>;

    const std::int64_t n_mols = static_cast<std::int64_t>(pos_data.cols());
    n_clusters = static_cast<int>(std::min<std::int64_t>(n_clusters, n_mols));

    // Select n_clusters initial centers evenly-spaced in coordinate-sum order,
    // unless the caller gives the centers (a chunk of a piece takes the
    // piece's own selection).
    auto center_ids = fixed_center_ids != nullptr
        ? *fixed_center_ids
        : select_ids_uniformly<IdxT>(pos_data, n_clusters, confidences);
    n_clusters = static_cast<int>(center_ids.size());
    if (n_clusters == 0) {
        // Degenerate: return empty
        InitialParams<N> result; // GCOVR_EXCL_LINE: dead GCC block; statement counted on the following line
        result.centers = Eigen::MatrixXd::Zero(0, N);
        result.assignment.assign(static_cast<std::size_t>(n_mols), 1);
        return result;
    }

    // Build center matrix: N x n_clusters
    Eigen::MatrixXd center_mat(N, n_clusters);
    for (int k = 0; k < n_clusters; ++k) {
        center_mat.col(k) = pos_data.col(center_ids[k]);
    }

    // Assign each molecule to nearest center via KNN (k=1). The neighbour ids
    // are center indices (small), so the narrow index type suffices even for a
    // whole slide: this KNN is query = molecules, tree = centers.
    auto knn = knn_parallel<NarrowMoleculeIndex>(center_mat, pos_data, 1, /*sorted=*/false);
    std::vector<int> cluster_labels(static_cast<std::size_t>(n_mols));
    for (std::int64_t i = 0; i < n_mols; ++i) {
        cluster_labels[static_cast<std::size_t>(i)] =
            static_cast<int>(knn.idx_row(i)[0]) + 1;  // 1-based
    }

    // Build covariances
    std::vector<Mat> covs(n_clusters);

    if (scale > 0.0) {
        // Isotropic: scale^2 * Identity
        Mat cov = Mat::Identity() * (scale * scale);
        for (auto& c : covs) c = cov;
    } else {
        // Compute sample covariance per cluster
        auto ids_by_cluster = split_ids<IdxT>(cluster_labels, n_clusters, /*drop_zero=*/true);

        // First pass: compute per-cluster sample covariances
        std::vector<bool> valid(n_clusters, false);
        for (int ci = 0; ci < n_clusters; ++ci) {
            const auto& ids = ids_by_cluster[static_cast<std::size_t>(ci)];
            const std::int64_t np = static_cast<std::int64_t>(ids.size());
            if (np <= N) continue;

            // Mean
            Eigen::Matrix<double, N, 1> mu = Eigen::Matrix<double, N, 1>::Zero();
            for (IdxT i : ids) mu += pos_data.col(i).template head<N>();
            mu /= np;

            // Covariance
            covs[ci].setZero();
            for (IdxT i : ids) {
                auto dx = (pos_data.col(i).template head<N>() - mu).eval();
                covs[ci] += dx * dx.transpose();
            }
            covs[ci] /= np;
            valid[ci] = true;
        }

        // Compute median eigenvalues across valid clusters for fallback
        std::vector<double> all_eigs;
        for (int ci = 0; ci < n_clusters; ++ci) {
            if (!valid[ci]) continue;
            Eigen::SelfAdjointEigenSolver<Mat> es(covs[ci]);
            for (int j = 0; j < N; ++j) {
                all_eigs.push_back(es.eigenvalues()[j]);
            }
        }

        Eigen::Matrix<double, N, 1> median_eigvals = Eigen::Matrix<double, N, 1>::Ones();
        if (!all_eigs.empty()) {
            // Use median of all eigenvalues as fallback variance
            std::sort(all_eigs.begin(), all_eigs.end());
            double med_eig = all_eigs[all_eigs.size() / 2];
            for (int j = 0; j < N; ++j) median_eigvals[j] = std::max(med_eig, 1.0);
        }
        Mat fallback_cov = median_eigvals.asDiagonal();

        // Assign fallback to small clusters
        for (int ci = 0; ci < n_clusters; ++ci) {
            if (!valid[ci]) covs[ci] = fallback_cov;
        }
    }

    InitialParams<N> result;
    result.centers = center_mat.transpose();  // n_clusters x N
    result.covs    = std::move(covs);
    result.assignment = std::move(cluster_labels);
    return result;
}

// ============================================================================
// initialize_bmm_data<N>
// ============================================================================

template<int N, class IdxT>
BmmData<N, IdxT> initialize_bmm_data(
    const MoleculeData& mol_data,
    MoleculeGraph<IdxT> adj_list,
    int n_cells_init,
    double scale,
    const std::string& scale_std_str,
    double prior_seg_confidence,
    int min_molecules_per_cell,
    bool verbose,
    const std::vector<IdxT>* initial_center_ids
) {
    const std::int64_t n_mols = mol_data.n_molecules();
    const int n_genes = mol_data.n_genes();

    // Parse scale_std
    double scale_std = parse_scale_std(scale_std_str, scale);

    // Shape prior: same std for all spatial dimensions
    Eigen::Matrix<double, N, 1> std_vals, std_stds;
    for (int d = 0; d < N; ++d) {
        std_vals[d] = scale;
        std_stds[d] = scale_std;
    }
    ShapePrior<N> shape_prior_obj{std_vals, std_stds, min_molecules_per_cell};

    if (verbose) {
        spdlog::info("Initializing algorithm. Scale: {:.2f}, scale_std: {:.2f}, "
                     "initial #components: {}, #molecules: {}.",
                     scale, scale_std, n_cells_init, n_mols);
    }

    // Get confidence vector (may be empty before append_confidence is called)
    const std::vector<double>* conf_ptr =
        mol_data.confidence.empty() ? nullptr : &mol_data.confidence;

    // Initial cell placement
    Eigen::MatrixXd pos = mol_data.position_matrix();  // N x n_mols
    auto init = cell_centers_uniformly<N, IdxT>(pos, n_cells_init, conf_ptr, scale,
                                               initial_center_ids);

    int actual_n_cells = static_cast<int>(init.covs.size());

    // noise_position_density = pdf of N(0, scale^2 * I) at (3*scale, ..., 3*scale)
    // = 1 / ((2π*scale^2)^(N/2)) * exp(-0.5 * N * 9)
    double noise_position_density =
        std::exp(-0.5 * N * 9.0)
        / std::pow(2.0 * kPi * scale * scale, N / 2.0);

    // Build Component objects
    // Each component: MvNormal(center_i, cov_i) + CategoricalSmoothed with all-ones counts
    // shared ShapePrior (non-owning pointer, so we keep it alive in BmmData via a side structure)
    // Each Component owns its ShapePrior by value (std::optional<ShapePrior<N>>),
    // so there are no pointer lifetime concerns when BmmData is moved.
    std::vector<Component<N>> components;
    components.reserve(actual_n_cells);

    auto n_samples_per_cell = count_array(init.assignment, actual_n_cells, /*drop_zero=*/true);

    for (int ci = 0; ci < actual_n_cells; ++ci) {
        Eigen::Matrix<double, N, 1> center = init.centers.row(ci).transpose();
        MvNormal<N> pos_params(center, init.covs[ci]);

        // CategoricalSmoothed with all-ones initial counts (uniform gene prior)
        CategoricalSmoothed comp_params(n_genes, 1.0);
        // Set initial counts to 1.0 per gene (matches Julia's dense all-ones gene prior)
        comp_params.set_uniform_counts(1.0f);

        Component<N> comp(pos_params, comp_params, shape_prior_obj, /*guid=*/ci + 1);
        comp.n_samples = n_samples_per_cell.empty() ? 0 : n_samples_per_cell[ci];
        components.push_back(std::move(comp));
    }

    // Build BmmData
    BmmData<N, IdxT> bm_data;
    // The matrix of the initial placement is the same matrix; hand it over
    // instead of building a second copy of the coordinates.
    bm_data.position_data = std::move(pos);
    bm_data.composition_data = mol_data.gene;  // 1-based gene IDs → pass as 0-based below

    // Convert gene IDs from 1-based to 0-based for internal use
    // CategoricalSmoothed uses 0-based gene IDs
    for (int& g : bm_data.composition_data) {
        g = (g > 0) ? g - 1 : -1;
    }

    bm_data.confidence           = mol_data.confidence.empty()
                                    ? std::vector<double>(static_cast<std::size_t>(n_mols), 0.95)
                                    : mol_data.confidence;
    bm_data.cluster_per_molecule = mol_data.cluster;
    bm_data.nuclei_prob_per_molecule = mol_data.nuclei_probs;

    bm_data.adj_list   = std::move(adj_list);
    bm_data.components = std::move(components);
    bm_data.assignment = std::move(init.assignment);
    bm_data.max_component_guid = actual_n_cells;

    bm_data.noise_position_density = noise_position_density;
    bm_data.noise_density = 0.0;

    bm_data.prior_seg_confidence = prior_seg_confidence;
    bm_data.mrf_strength         = 0.1;
    bm_data.use_gene_smoothing   = true;
    bm_data.min_nuclei_frac      = 0.1;
    bm_data.cluster_penalty_mult = 0.25;
    bm_data.real_edge_weight     = 1.0;

    // Prior segmentation
    if (!mol_data.prior_segmentation.empty()) {
        bm_data.segment_per_molecule = mol_data.prior_segmentation;
        // n_molecules_per_segment: count molecules per segment ID
        int max_seg = *std::max_element(
            mol_data.prior_segmentation.begin(), mol_data.prior_segmentation.end());
        bm_data.n_molecules_per_segment = count_array(
            mol_data.prior_segmentation, max_seg, /*drop_zero=*/true);
        bm_data.update_n_mols_per_segment();
    }

    return bm_data;
}

// Explicit instantiations
template InitialParams<2> cell_centers_uniformly<2, NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, int, const std::vector<double>*, double,
    const std::vector<NarrowMoleculeIndex>*);
template InitialParams<3> cell_centers_uniformly<3, NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, int, const std::vector<double>*, double,
    const std::vector<NarrowMoleculeIndex>*);
template InitialParams<2> cell_centers_uniformly<2, WideMoleculeIndex>(
    const Eigen::MatrixXd&, int, const std::vector<double>*, double,
    const std::vector<WideMoleculeIndex>*);
template InitialParams<3> cell_centers_uniformly<3, WideMoleculeIndex>(
    const Eigen::MatrixXd&, int, const std::vector<double>*, double,
    const std::vector<WideMoleculeIndex>*);

#define BAYSOR_INSTANTIATE_GRAPH(IDXT)                                                    \
    template AdjacencyResult<IDXT> compute_molecule_adjacency<IDXT>(const MoleculeData&);  \
    template AdjList<IDXT> build_molecule_graph_from_edges<IDXT>(                          \
        const AdjacencyResult<IDXT>&, std::int64_t, const GraphParams*, GraphParams*);     \
    template AdjList<IDXT> build_molecule_graph<IDXT>(                                     \
        const MoleculeData&, bool, bool, AdjacencyType, int, int,                          \
        std::optional<AdjacencyResult<IDXT>>, const GraphParams*, GraphParams*);           \
    template MoleculeGraph<IDXT> build_molecule_graph_compact_from_edges<IDXT>(            \
        const AdjacencyResult<IDXT>&, std::int64_t, const GraphParams*, GraphParams*);     \
    template MoleculeGraph<IDXT> build_molecule_graph_compact<IDXT>(                       \
        const MoleculeData&, bool, bool, AdjacencyType, int, int,                          \
        std::optional<AdjacencyResult<IDXT>>, const GraphParams*, GraphParams*);           \
    template BmmData<2, IDXT> initialize_bmm_data<2, IDXT>(                                \
        const MoleculeData&, MoleculeGraph<IDXT>, int, double, const std::string&, double,  \
        int, bool, const std::vector<IDXT>*);                                              \
    template BmmData<3, IDXT> initialize_bmm_data<3, IDXT>(                                \
        const MoleculeData&, MoleculeGraph<IDXT>, int, double, const std::string&, double,  \
        int, bool, const std::vector<IDXT>*);

BAYSOR_INSTANTIATE_GRAPH(NarrowMoleculeIndex)
BAYSOR_INSTANTIATE_GRAPH(WideMoleculeIndex)

#undef BAYSOR_INSTANTIATE_GRAPH

} // namespace baysor
