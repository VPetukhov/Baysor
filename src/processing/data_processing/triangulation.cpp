#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/general.h"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Delaunay_triangulation_2.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>

namespace baysor {

// ============================================================================
// normalize_points
// ============================================================================

namespace {

/// Jitter of duplicate points, with the kNN index type of the run: the KD-tree
/// stores one index per point, so a >2^31-point cloud needs a 64-bit index.
template<class IdxT>
void jitter_duplicate_points(Eigen::MatrixXd& out, int dims, std::int64_t n,
                             int* rng_draws) {
    auto knn = knn_parallel<IdxT>(out, out, 2, true);
    auto& rng = global_xoshiro_rng();
    for (std::int64_t i = 0; i < n; ++i) {
        if (knn.k >= 2 && knn.dist_row(i)[1] < 1e-6) {
            for (int d = 0; d < dims; ++d) {
                out(d, i) += (rng.rand_float64() - 0.5) * 2e-5;
            }
            if (rng_draws != nullptr) *rng_draws += dims;
        }
    }
}

} // namespace

Eigen::MatrixXd normalize_points(const Eigen::MatrixXd& points, int* rng_draws) {
    const int dims = static_cast<int>(points.rows());
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    if (rng_draws != nullptr) *rng_draws = 0;
    if (n == 0) return points;

    Eigen::MatrixXd out = points;

    // Shift: subtract per-row minimum
    for (int d = 0; d < dims; ++d) {
        double mn = out.row(d).minCoeff();
        out.row(d).array() -= mn;
    }

    // Scale: divide by global max * 1.1, then shift to [1.01, ~1.9]
    double mx = out.maxCoeff();
    if (mx > 0) {
        out /= mx * 1.1;
    }
    out.array() += 1.01;

    // Jitter duplicate points (KNN with distance=0 creates self-loops)
    if (n > 1) {
        // One dispatch per run (BAYSOR_FORCE_WIDE_INDICES also selects the
        // wide path): the index type only has to hold n - 1.
        if (!use_wide_molecule_ids(n)) {
            jitter_duplicate_points<NarrowMoleculeIndex>(out, dims, n, rng_draws);
        } else {
            jitter_duplicate_points<WideMoleculeIndex>(out, dims, n, rng_draws);
        }
    }

    return out;
}

// ============================================================================
// filter_long_edges
// ============================================================================

template<class IdxT>
void filter_long_edges(AdjacencyResult<IdxT>& result, double n_mads) {
    const std::int64_t n = static_cast<std::int64_t>(result.edge_dists.size());
    if (n == 0) return;

    // Compute log10 distances
    std::vector<double> log_dists(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        log_dists[i] = std::log10(std::max(result.edge_dists[i], 1e-30));
    }

    // Median
    std::vector<double> sorted_log = log_dists;
    std::sort(sorted_log.begin(), sorted_log.end());
    double median;
    if (n % 2 == 0) {
        median = (sorted_log[n / 2 - 1] + sorted_log[n / 2]) / 2.0;
    } else {
        median = sorted_log[n / 2];
    }

    // MAD (median absolute deviation), normalized
    std::vector<double> abs_devs(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        abs_devs[i] = std::abs(log_dists[i] - median);
    }
    std::sort(abs_devs.begin(), abs_devs.end());
    double mad;
    if (n % 2 == 0) {
        mad = (abs_devs[n / 2 - 1] + abs_devs[n / 2]) / 2.0;
    } else {
        mad = abs_devs[n / 2];
    }
    mad *= 1.4826; // normalize=true (consistent estimator of std)

    double threshold = median + n_mads * mad;

    // Compact in place: the filtered edges keep the input order, so the
    // result is the same as building a second copy, but a >2^31-edge graph
    // does not need the extra 16 bytes per edge for the copy.
    std::int64_t kept = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (log_dists[i] < threshold) {
            result.edge_src[kept] = result.edge_src[i];
            result.edge_dst[kept] = result.edge_dst[i];
            result.edge_dists[kept] = result.edge_dists[i];
            ++kept;
        }
    }
    result.edge_src.resize(static_cast<std::size_t>(kept));
    result.edge_dst.resize(static_cast<std::size_t>(kept));
    result.edge_dists.resize(static_cast<std::size_t>(kept));
}

// ============================================================================
// adjacency_list
// ============================================================================

template<class IdxT>
AdjacencyResult<IdxT> adjacency_list(
    const Eigen::MatrixXd& points,
    bool filter,
    double n_mads,
    int k_adj,
    AdjacencyType type
) {
    const int dims = static_cast<int>(points.rows());
    const std::int64_t n = static_cast<std::int64_t>(points.cols());

    if (n <= 1) return {};

    // Auto-select type
    if (type == AdjacencyType::Auto) {
        type = (dims == 3) ? AdjacencyType::Knn : AdjacencyType::Triangulation;
    }
    if (dims == 3 && type == AdjacencyType::Triangulation) {
        type = AdjacencyType::Knn; // 3D only supports KNN
    }

    int normalize_draws = 0;
    Eigen::MatrixXd norm_pts = normalize_points(points, &normalize_draws);

    // Undirected edges as (lo, hi) molecule-ID pairs, built directly in the
    // vector that is sorted below: whole-slide graphs have ~3 edges per
    // molecule, and a second copy of the pair array is >20 GB at 2e9.
    std::vector<std::pair<IdxT, IdxT>> edges;

    // --- Triangulation (2D only, using CGAL with vertex info) ---
    if (dims == 2 && (type == AdjacencyType::Triangulation || type == AdjacencyType::Both)) {
        // We'll use CGAL with vertex info to store our original index
        using K = CGAL::Exact_predicates_inexact_constructions_kernel;

        // Use Triangulation_vertex_base_with_info to store the original index
        using Vb = CGAL::Triangulation_vertex_base_with_info_2<IdxT, K>;
        using Fb = CGAL::Triangulation_face_base_2<K>;
        using Tds = CGAL::Triangulation_data_structure_2<Vb, Fb>;
        using DT = CGAL::Delaunay_triangulation_2<K, Tds>;
        using Point = K::Point_2;
        using PointWithInfo = std::pair<Point, IdxT>;

        std::vector<PointWithInfo> indexed_pts(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            indexed_pts[static_cast<std::size_t>(i)] = {
                Point(norm_pts(0, i), norm_pts(1, i)), static_cast<IdxT>(i)};
        }

        DT dt;
        dt.insert(indexed_pts.begin(), indexed_pts.end());

        // Extract edges
        for (auto eit = dt.finite_edges_begin(); eit != dt.finite_edges_end(); ++eit) {
            auto face = eit->first;
            int idx = eit->second;
            auto v1 = face->vertex((idx + 1) % 3);
            auto v2 = face->vertex((idx + 2) % 3);
            IdxT i1 = v1->info();
            IdxT i2 = v2->info();
            IdxT lo = std::min(i1, i2);
            IdxT hi = std::max(i1, i2);
            edges.emplace_back(lo, hi);
        }
    }

    // --- KNN ---
    if (type == AdjacencyType::Knn || type == AdjacencyType::Both) {
        auto knn = knn_parallel<IdxT>(norm_pts, norm_pts, k_adj + 1, true);
        for (std::int64_t i = 0; i < n; ++i) {
            // Skip self (index 0 is the point itself when sorted)
            const IdxT* row = knn.idx_row(i);
            for (int j = 1; j < knn.k; ++j) {
                IdxT nb = row[j];
                IdxT lo = std::min(static_cast<IdxT>(i), nb);
                IdxT hi = std::max(static_cast<IdxT>(i), nb);
                edges.emplace_back(lo, hi);
            }
        }
    }

    // Sorted so that the graph is a function of the edge set: CGAL emits edges
    // in an order that depends on the heap addresses of its faces, and the
    // edge order sets the summation order of the MRF E-step.
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    AdjacencyResult<IdxT> result;
    result.normalize_rng_draws = normalize_draws;
    result.edge_src.reserve(edges.size());
    result.edge_dst.reserve(edges.size());
    result.edge_dists.reserve(edges.size());
    for (const auto& [lo, hi] : edges) {
        result.edge_src.push_back(lo);
        result.edge_dst.push_back(hi);
        result.edge_dists.push_back((norm_pts.col(lo) - norm_pts.col(hi)).norm());
    }
    // Release the pair array before the result vectors are built.
    edges.clear();
    edges.shrink_to_fit();

    if (filter) {
        filter_long_edges(result, n_mads);
    }

    return result;
}

template AdjacencyResult<NarrowMoleculeIndex> adjacency_list<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, bool, double, int, AdjacencyType);
template AdjacencyResult<WideMoleculeIndex> adjacency_list<WideMoleculeIndex>(
    const Eigen::MatrixXd&, bool, double, int, AdjacencyType);
template void filter_long_edges<NarrowMoleculeIndex>(
    AdjacencyResult<NarrowMoleculeIndex>&, double);
template void filter_long_edges<WideMoleculeIndex>(
    AdjacencyResult<WideMoleculeIndex>&, double);

} // namespace baysor
