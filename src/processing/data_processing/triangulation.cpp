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

/// The jitter's half-width per dimension: a duplicate point moves by at most
/// this, so a pair's distance changes by at most twice the vector's length.
constexpr double kJitterAmplitude = 1e-5;

/// The shift and the scale of the normalization, without the jitter: subtract
/// the per-row minimum, divide by 1.1 x the largest coordinate and move the
/// cloud to [1.01, ~1.9]. No RNG draws, so a second adjacency of the same
/// cloud can reuse the result.
void normalize_points_no_jitter(Eigen::MatrixXd& points, double* normalization_factor) {
    const int dims = static_cast<int>(points.rows());
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    if (normalization_factor != nullptr) *normalization_factor = 1.0;
    if (n == 0) return;
    for (int d = 0; d < dims; ++d) {
        const double mn = points.row(d).minCoeff();
        points.row(d).array() -= mn;
    }
    const double mx = points.maxCoeff();
    const double factor = mx > 0 ? mx * 1.1 : 1.0;
    if (mx > 0) points /= factor;
    if (normalization_factor != nullptr) *normalization_factor = factor;
    points.array() += 1.01;
}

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

Eigen::MatrixXd& normalize_points_inplace(Eigen::MatrixXd& points, int* rng_draws,
                                          double* normalization_factor) {
    const int dims = static_cast<int>(points.rows());
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    if (rng_draws != nullptr) *rng_draws = 0;
    normalize_points_no_jitter(points, normalization_factor);
    // Jitter duplicate points (KNN with distance=0 creates self-loops)
    if (n > 1) {
        // One dispatch per run (BAYSOR_FORCE_WIDE_INDICES also selects the
        // wide path): the index type only has to hold n - 1.
        if (!use_wide_molecule_ids(n)) {
            jitter_duplicate_points<NarrowMoleculeIndex>(points, dims, n, rng_draws);
        } else {
            jitter_duplicate_points<WideMoleculeIndex>(points, dims, n, rng_draws);
        }
    }
    return points;
}

Eigen::MatrixXd normalize_points(const Eigen::MatrixXd& points, int* rng_draws,
                                 double* normalization_factor) {
    Eigen::MatrixXd out = points;
    normalize_points_inplace(out, rng_draws, normalization_factor);
    return out;
}

// ============================================================================
// filter_long_edges
// ============================================================================

template<class IdxT>
void filter_long_edges(AdjacencyResult<IdxT>& result, double n_mads,
                       const GraphParams* fixed, double run_normalization_factor,
                       GraphParams* recorded) {
    const std::int64_t n = static_cast<std::int64_t>(result.edge_dists.size());

    // log10 of the edge lengths, as stored by the historical implementation.
    auto log_dist = [](double d) { return std::log10(std::max(d, 1e-30)); };

    double threshold = 0.0;
    if (fixed) {
        // The stored threshold is in the normalised units of the run that
        // produced it. Ratio 1 in that same run keeps the value bit for bit;
        // a chunk gets the same length in micrometres.
        double ratio = 1.0;
        if (fixed->normalization_factor > 0 && run_normalization_factor > 0)
            ratio = fixed->normalization_factor / run_normalization_factor;
        threshold = fixed->long_edge_threshold_log + std::log10(ratio);
    } else if (n > 0) {
        // Median and MAD from one scratch copy. nth_element permutes it, which
        // is harmless: both statistics are order-free. The filter below
        // recomputes log10 per edge instead of keeping a second array alive.
        std::vector<double> scratch(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            scratch[static_cast<std::size_t>(i)] =
                log_dist(result.edge_dists[static_cast<std::size_t>(i)]);
        }

        auto median_of_scratch = [n](std::vector<double>& v) {
            const auto mid = static_cast<std::ptrdiff_t>(n / 2);
            std::nth_element(v.begin(), v.begin() + mid, v.end());
            const double upper = v[static_cast<std::size_t>(mid)];
            if (n % 2 == 0) {
                const double lower = *std::max_element(v.begin(), v.begin() + mid);
                return (lower + upper) / 2.0;
            }
            return upper;
        };

        const double median = median_of_scratch(scratch);
        for (double& v : scratch) {
            v = std::abs(v - median);
        }
        double mad = median_of_scratch(scratch);
        mad *= 1.4826; // normalize=true (consistent estimator of std)
        // The scratch copy is not needed for the compaction.
        std::vector<double>().swap(scratch);
        threshold = median + n_mads * mad;
    }

    if (recorded != nullptr) {
        recorded->long_edge_threshold_log = threshold;
        recorded->normalization_factor = run_normalization_factor;
    }
    if (n == 0) return;

    // Compact in place: the filtered edges keep the input order, so the
    // result is the same as building a second copy, but a >2^31-edge graph
    // does not need the extra 16 bytes per edge for the copy.
    std::int64_t kept = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (log_dist(result.edge_dists[static_cast<std::size_t>(i)]) < threshold) {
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

namespace {

/// The edges and lengths of an already-normalized cloud (the type selection
/// and everything after the normalization of `adjacency_list`). The jitter, if
/// any, has been applied by the caller.
template<class IdxT>
AdjacencyResult<IdxT> adjacency_edges(Eigen::MatrixXd points, bool filter, double n_mads,
                                      int k_adj, AdjacencyType type) {
    const int dims = static_cast<int>(points.rows());
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    AdjacencyResult<IdxT> result;
    if (n <= 1) return result;

    // Auto-select type
    if (type == AdjacencyType::Auto) {
        type = (dims == 3) ? AdjacencyType::Knn : AdjacencyType::Triangulation;
    }
    if (dims == 3 && type == AdjacencyType::Triangulation) {
        type = AdjacencyType::Knn; // 3D only supports KNN
    }

    Eigen::MatrixXd& norm_pts = points;

    // Undirected edges as (lo, hi) molecule-ID pairs, built directly in the
    // vector that is sorted below: whole-slide graphs have ~3 edges per
    // molecule, and a second copy of the pair array is >20 GB at 2e9. The
    // reserve for the known bound removes the push_back growth step (up to 2x
    // on the last reallocation).
    const bool has_tri = dims == 2 &&
        (type == AdjacencyType::Triangulation || type == AdjacencyType::Both);
    const bool has_knn = type == AdjacencyType::Knn || type == AdjacencyType::Both;
    std::size_t expected_edges = 0;
    if (has_tri) expected_edges += static_cast<std::size_t>(n) * 3;  // Delaunay: <= 3n - 6
    if (has_knn) {
        expected_edges += static_cast<std::size_t>(n) * static_cast<std::size_t>(std::max(k_adj, 0));
    }
    std::vector<std::pair<IdxT, IdxT>> edges;
    edges.reserve(expected_edges);

    // --- Triangulation (2D only, using CGAL with vertex info) ---
    if (has_tri) {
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
    if (has_knn) {
        // Item 10: the pairs of a block of queries are appended right after
        // that block's parallel queries, so the n x k neighbour table (72
        // B/molecule narrow, 96 wide) never exists.
        knn_append_edge_pairs<IdxT>(norm_pts, k_adj + 1, edges);
    }

    // Sorted so that the graph is a function of the edge set: CGAL emits edges
    // in an order that depends on the heap addresses of its faces, and the
    // edge order sets the summation order of the MRF E-step.
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    // 10b: the lengths first, then release the points (norm_pts is a
    // reference to `points`), then the two ID vectors. Building all three
    // next to the points costs the graph stage ~24 B/molecule more.
    result.edge_dists.reserve(edges.size());
    for (const auto& [lo, hi] : edges) {
        result.edge_dists.push_back((norm_pts.col(lo) - norm_pts.col(hi)).norm());
    }
    points = Eigen::MatrixXd();
    result.edge_src.reserve(edges.size());
    result.edge_dst.reserve(edges.size());
    for (const auto& [lo, hi] : edges) {
        result.edge_src.push_back(lo);
        result.edge_dst.push_back(hi);
    }
    // Release the pair array.
    edges.clear();
    edges.shrink_to_fit();

    if (filter) {
        filter_long_edges(result, n_mads);
    }

    return result;
}

} // namespace

void replay_confidence_jitter_rng(const Eigen::MatrixXd& points) {
    if (points.cols() <= 1) return;
    // normalize_points_inplace() is exactly the RNG part of the confidence
    // stage's adjacency_list(filter=false): it jitters every duplicate point
    // in ascending molecule order. The normalized copy is discarded.
    Eigen::MatrixXd copy = points;
    normalize_points_inplace(copy);
}

void normalize_points_only(Eigen::MatrixXd& points, double* normalization_factor) {
    normalize_points_no_jitter(points, normalization_factor);
}

AdjacencyPreparation prepare_adjacency(const Eigen::MatrixXd& normalized_points) {
    AdjacencyPreparation out;
    const std::int64_t n = static_cast<std::int64_t>(normalized_points.cols());
    if (n <= 1) return out;
    // The duplicate search of jitter_duplicate_points(), kept as a list so that
    // every later jitter of the same cloud draws in the same ascending order.
    if (!use_wide_molecule_ids(n)) {
        const auto knn = knn_parallel<NarrowMoleculeIndex>(normalized_points, normalized_points,
                                                           2, true);
        for (std::int64_t i = 0; i < n; ++i) {
            if (knn.k >= 2 && knn.dist_row(i)[1] < 1e-6) out.duplicates.push_back(i);
        }
    } else {
        const auto knn = knn_parallel<WideMoleculeIndex>(normalized_points, normalized_points,
                                                         2, true);
        for (std::int64_t i = 0; i < n; ++i) {
            if (knn.k >= 2 && knn.dist_row(i)[1] < 1e-6) out.duplicates.push_back(i);
        }
    }
    out.rng_draws = static_cast<int>(out.duplicates.size() *
                                     static_cast<std::size_t>(normalized_points.rows()));
    return out;
}

void jitter_points(Eigen::MatrixXd& points, const AdjacencyPreparation& preparation) {
    const int dims = static_cast<int>(points.rows());
    auto& rng = global_xoshiro_rng();
    for (std::int64_t i : preparation.duplicates) {
        for (int d = 0; d < dims; ++d) {
            points(d, i) += (rng.rand_float64() - 0.5) * (2.0 * kJitterAmplitude);
        }
    }
}

template<class IdxT>
AdjacencyResult<IdxT> adjacency_list_normalized(Eigen::MatrixXd points,
                                                const AdjacencyPreparation& preparation,
                                                bool filter, double n_mads, int k_adj,
                                                AdjacencyType type, double normalization_factor) {
    jitter_points(points, preparation);
    AdjacencyResult<IdxT> result = adjacency_edges<IdxT>(std::move(points), filter, n_mads, k_adj,
                                                         type);
    result.normalize_rng_draws = preparation.rng_draws;
    result.normalization_factor = normalization_factor;
    return result;
}

template<class IdxT>
AdjacencyResult<IdxT> adjacency_list(
    Eigen::MatrixXd points,
    bool filter,
    double n_mads,
    int k_adj,
    AdjacencyType type
) {
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    if (n <= 1) return {};

    // One jitter pass: the duplicate points are found once and moved with the
    // next global-RNG draws, exactly as normalize_points_inplace() did.
    double normalization_factor = 1.0;
    normalize_points_only(points, &normalization_factor);
    const AdjacencyPreparation preparation = prepare_adjacency(points);
    return adjacency_list_normalized<IdxT>(std::move(points), preparation, filter, n_mads, k_adj,
                                           type, normalization_factor);
}

template AdjacencyResult<NarrowMoleculeIndex> adjacency_list<NarrowMoleculeIndex>(
    Eigen::MatrixXd, bool, double, int, AdjacencyType);
template AdjacencyResult<WideMoleculeIndex> adjacency_list<WideMoleculeIndex>(
    Eigen::MatrixXd, bool, double, int, AdjacencyType);
template AdjacencyResult<NarrowMoleculeIndex> adjacency_list_normalized<NarrowMoleculeIndex>(
    Eigen::MatrixXd, const AdjacencyPreparation&, bool, double, int, AdjacencyType, double);
template AdjacencyResult<WideMoleculeIndex> adjacency_list_normalized<WideMoleculeIndex>(
    Eigen::MatrixXd, const AdjacencyPreparation&, bool, double, int, AdjacencyType, double);
template void filter_long_edges<NarrowMoleculeIndex>(
    AdjacencyResult<NarrowMoleculeIndex>&, double, const GraphParams*, double, GraphParams*);
template void filter_long_edges<WideMoleculeIndex>(
    AdjacencyResult<WideMoleculeIndex>&, double, const GraphParams*, double, GraphParams*);

} // namespace baysor
