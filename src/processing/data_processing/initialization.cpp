#include "baysor/processing/data_processing/initialization.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/utils/stats.h"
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

// select_ids_uniformly: evenly-spaced sample from molecules sorted by coordinate-sum.
// confidence_threshold=0.25 for initialization (much lower than for colors).
// IdxT is the run's molecule-ID type: the (sum, id) pairs hold one ID per
// molecule, so they stay 32-bit below 2^31 molecules.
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

    // The candidates as a total order (coordinate sum, then molecule id), one
    // pair per molecule. The pairs are a total order, so the element at each
    // rank below is the sorted array's element.
    std::vector<std::pair<double, IdxT>> sum_ids;
    sum_ids.reserve(static_cast<std::size_t>(total));
    for (std::int64_t i = 0; i < total; ++i) {
        if (confidences != nullptr && !confidences->empty() &&
            (*confidences)[static_cast<std::size_t>(i)] < confidence_threshold) {
            continue;
        }
        sum_ids.emplace_back(pos_data.col(i).sum(), static_cast<IdxT>(i));
    }

    const std::int64_t hc = static_cast<std::int64_t>(sum_ids.size());
    if (hc < n) {
        spdlog::warn("n={} > high_conf molecules ({}). Using all high-conf molecules.", // GCOVR_EXCL_LINE: dead GCC block; the call executes and is counted on the following line(s)
                     n, sum_ids.size());
        n = static_cast<int>(hc);
    }
    if (n <= 0) return {};

    if (n == 1) return {sum_ids[0].second};  // a single high-confidence molecule

    // Pick n evenly-spaced ranks (matches Julia's unique(round.(range(1, len,
    // length=n)))); the ranks rise with i, and several i may name one rank.
    std::vector<std::int64_t> ranks(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        ranks[static_cast<std::size_t>(i)] =
            static_cast<std::int64_t>(std::round(static_cast<double>(i) *
                                                static_cast<double>(hc - 1) /
                                                static_cast<double>(n - 1)));
    }
    // Only the wanted ranks are selected (nth_element at the middle wanted
    // rank, then the two halves): O(n log k) instead of the full sort.
    std::vector<std::int64_t> wanted = ranks;
    std::sort(wanted.begin(), wanted.end());
    wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
    struct Select {
        std::vector<std::pair<double, IdxT>>& v;
        const std::vector<std::int64_t>& wanted;
        void operator()(std::int64_t lo, std::int64_t hi, std::int64_t w0, std::int64_t w1) const {
            if (w0 >= w1) return;
            const std::int64_t mid = (w0 + w1) / 2;
            const std::int64_t rank = wanted[static_cast<std::size_t>(mid)];
            std::nth_element(v.begin() + lo, v.begin() + rank, v.begin() + hi);
            operator()(lo, rank, w0, mid);
            operator()(rank + 1, hi, mid + 1, w1);
        }
    };
    Select{sum_ids, wanted}(0, hc, 0, static_cast<std::int64_t>(wanted.size()));

    std::vector<IdxT> result;
    result.reserve(static_cast<std::size_t>(n));
    for (std::int64_t rank : ranks) {
        result.push_back(sum_ids[static_cast<std::size_t>(rank)].second);
    }
    return result;
}

// ============================================================================
// build_molecule_graph_compact
// ============================================================================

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
        // quantile() works on its own copy of the lengths, which is released
        // before the adjacency list (the graph stage peak) is built.
        min_edge_length = quantile(edges.edge_dists, 0.3);
    }
    if (recorded != nullptr) {
        recorded->min_edge_length = min_edge_length;
        recorded->normalization_factor = edges.normalization_factor;
    }
    return min_edge_length;
}

}  // namespace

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
    std::optional<AdjacencyResult<IdxT>> precomputed_edges,
    const GraphParams* fixed_graph,
    GraphParams* recorded_graph
) {
    // The confidence stage's edges are the segmentation graph's when nothing
    // was jittered; otherwise the same duplicate points are moved again with
    // the next draws, so only the duplicate search is not repeated.
    if (!precomputed_edges.has_value()) {
        precomputed_edges = adjacency_list<IdxT>(data.position_matrix(), /*filter=*/false);
    } else if (!precomputed_edges->duplicates.empty()) {
        AdjacencyPreparation preparation;
        preparation.duplicates = std::move(precomputed_edges->duplicates);
        Eigen::MatrixXd points = data.position_matrix();
        double normalization_factor = 1.0;
        normalize_points_only(points, &normalization_factor);
        precomputed_edges = adjacency_list_normalized<IdxT>(
            std::move(points), preparation, /*filter=*/false, normalization_factor);
    }
    if (filter) {
        filter_long_edges(*precomputed_edges, /*n_mads=*/2.0, fixed_graph,
                          precomputed_edges->normalization_factor, recorded_graph);
    }
    return build_molecule_graph_compact_from_edges<IdxT>(
        *precomputed_edges, data.n_molecules(), fixed_graph, recorded_graph);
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

    if (!(scale > 0.0)) {
        throw std::invalid_argument("cell_centers_uniformly: the cell scale must be positive");
    }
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

    // Isotropic covariances: scale^2 * Identity. Production always has a
    // positive scale (main.cpp and the chunk runner take it from the data or
    // the piece), so a per-cluster sample covariance is never estimated.
    std::vector<Mat> covs(n_clusters, Mat::Identity() * (scale * scale));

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

    bm_data.adj_list   = std::move(adj_list);
    bm_data.components = std::move(components);
    bm_data.assignment = std::move(init.assignment);
    bm_data.max_component_guid = actual_n_cells;

    bm_data.noise_position_density = noise_position_density;
    bm_data.noise_density = 0.0;

    bm_data.prior_seg_confidence = prior_seg_confidence;
    bm_data.mrf_strength         = 0.1;
    bm_data.use_gene_smoothing   = true;
    bm_data.cluster_penalty_mult = 0.25;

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
    template MoleculeGraph<IDXT> build_molecule_graph_compact_from_edges<IDXT>(            \
        const AdjacencyResult<IDXT>&, std::int64_t, const GraphParams*, GraphParams*);     \
    template MoleculeGraph<IDXT> build_molecule_graph_compact<IDXT>(                       \
        const MoleculeData&, bool, std::optional<AdjacencyResult<IDXT>>,                   \
        const GraphParams*, GraphParams*);                                                 \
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
