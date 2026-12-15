#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/general.h"
#include "baysor/processing/utils/stats.h"
#include "baysor/utils/thread_pool.h"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Delaunay_triangulation_2.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace baysor {

// ============================================================================
// normalize_points
// ============================================================================

namespace {

/// The jitter's half-width per dimension: a duplicate point moves by at most
/// this, so a pair's distance changes by at most twice the vector's length.
constexpr double kJitterAmplitude = 1e-5;

/// The polygon stage's local jitter seed: seeded per call, so the polygons do
/// not depend on the run's global stream or history.
constexpr std::uint64_t kPolygonJitterSeed = 1;

void jitter_points_with_rng(Eigen::MatrixXd& points, const AdjacencyPreparation& preparation,
                            Xoshiro256pp& rng) {
    const int dims = static_cast<int>(points.rows());
    for (std::int64_t i : preparation.duplicates) {
        for (int d = 0; d < dims; ++d) {
            points(d, i) += (rng.rand_float64() - 0.5) * (2.0 * kJitterAmplitude);
        }
    }
}

/// The duplicate points of a normalized cloud: every point whose distance to
/// its nearest other point is below 1e-6, in ascending order.
template<class IdxT>
std::vector<std::int64_t> duplicate_points(const Eigen::MatrixXd& points) {
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    const auto knn = knn_parallel<IdxT>(points, points, 2);
    std::vector<std::int64_t> duplicates;
    for (std::int64_t i = 0; i < n; ++i) {
        if (knn.k >= 2 && knn.dist_row(i)[1] < 1e-6) duplicates.push_back(i);
    }
    return duplicates;
}

/// The polygon stage's duplicate search: the same second-neighbour distances
/// as `duplicate_points` (streamed, without the neighbour table), also summed
/// for the 1-/2-molecule cells' and fallback bbox offset.
AdjacencyPreparation prepare_polygon_adjacency(const Eigen::MatrixXd& normalized_points,
                                               double* mean_nn_distance) {
    AdjacencyPreparation out;
    const std::int64_t n = static_cast<std::int64_t>(normalized_points.cols());
    if (mean_nn_distance != nullptr) *mean_nn_distance = 0.0;
    if (n <= 1) return out;
    double sum = 0.0;
    out.duplicates = with_molecule_index(n, [&](auto tag) {
        using IdxT = typename decltype(tag)::type;
        const std::vector<double> distances = knn_kth_distances<IdxT>(normalized_points, 2, 1);
        std::vector<std::int64_t> duplicates;
        for (std::int64_t i = 0; i < n; ++i) {
            const double distance = distances[static_cast<std::size_t>(i)];
            sum += distance;
            if (distance < 1e-6) duplicates.push_back(i);
        }
        return duplicates;
    });
    if (mean_nn_distance != nullptr) *mean_nn_distance = sum / static_cast<double>(n);
    return out;
}

} // namespace

void normalize_points_only(Eigen::MatrixXd& points, double* normalization_factor) {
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

AdjacencyPreparation prepare_adjacency(const Eigen::MatrixXd& normalized_points) {
    AdjacencyPreparation out;
    const std::int64_t n = static_cast<std::int64_t>(normalized_points.cols());
    if (n <= 1) return out;
    // The index type only sizes the KD-tree's own index array.
    out.duplicates = with_molecule_index(n, [&](auto tag) {
        using IdxT = typename decltype(tag)::type;
        return duplicate_points<IdxT>(normalized_points);
    });
    return out;
}

void jitter_points(Eigen::MatrixXd& points, const AdjacencyPreparation& preparation) {
    jitter_points_with_rng(points, preparation, global_xoshiro_rng());
}

Eigen::MatrixXd& normalize_points_inplace(Eigen::MatrixXd& points,
                                          double* normalization_factor,
                                          double* mean_nn_distance) {
    double factor = 1.0;
    normalize_points_only(points, &factor);
    if (normalization_factor != nullptr) *normalization_factor = factor;
    double mean_normalized = 0.0;
    const AdjacencyPreparation preparation = prepare_polygon_adjacency(points, &mean_normalized);
    Xoshiro256pp rng(kPolygonJitterSeed);
    jitter_points_with_rng(points, preparation, rng);
    if (mean_nn_distance != nullptr) *mean_nn_distance = mean_normalized * factor;
    return points;
}

Eigen::MatrixXd normalize_points(const Eigen::MatrixXd& points, double* normalization_factor,
                                 double* mean_nn_distance) {
    Eigen::MatrixXd out = points;
    normalize_points_inplace(out, normalization_factor, mean_nn_distance);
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

    // log10 of the edge lengths, as the threshold is a median + MAD of them.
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
        // Median and MAD of the log lengths. The filter below recomputes
        // log10 per edge instead of keeping a second array alive.
        std::vector<double> scratch(static_cast<std::size_t>(n));
        parallel_for_static(0, n, [&](std::int64_t i) {
            scratch[static_cast<std::size_t>(i)] =
                log_dist(result.edge_dists[static_cast<std::size_t>(i)]);
        });

        const auto [median, mad] = median_and_mad(std::move(scratch));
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

/// The pairs are sorted and deduplicated on the pool: the pairs are bucketed
/// by the high bits of their first id with an in-place permutation (no second
/// array, so the graph stage's peak does not grow), each bucket is sorted on
/// its own, and the order of the pairs is total, so the result is the serial
/// std::sort's.
template<class IdxT>
void sort_and_unique_pairs(std::vector<std::pair<IdxT, IdxT>>& edges) {
    const std::int64_t n = static_cast<std::int64_t>(edges.size());
    constexpr std::int64_t kBuckets = 4096;  // the counting sort's granularity
    constexpr std::int64_t kParallelSortMin = 1 << 16;
    if (n >= kParallelSortMin) {
        int shift = 0;
        while ((n >> shift) >= kBuckets) ++shift;
        auto bucket_of = [shift](IdxT lo) {
            return static_cast<std::int64_t>(static_cast<std::uint64_t>(lo) >> shift);
        };
        std::vector<std::int64_t> start(static_cast<std::size_t>(kBuckets) + 1, 0);
        for (const auto& e : edges) {
            ++start[static_cast<std::size_t>(bucket_of(e.first)) + 1];
        }
        for (std::int64_t b = 0; b < kBuckets; ++b) start[b + 1] += start[b];
        // In-place permutation into the bucket ranges (the "American flag"
        // scan): a pair that belongs to a later bucket is swapped with the
        // pair the later bucket fills next.
        std::vector<std::int64_t> next(start.begin(), start.end() - 1);
        for (std::int64_t b = 0; b < kBuckets; ++b) {
            const std::int64_t end = start[static_cast<std::size_t>(b) + 1];
            while (next[static_cast<std::size_t>(b)] < end) {
                const std::int64_t pos = next[static_cast<std::size_t>(b)];
                const auto target =
                    bucket_of(edges[static_cast<std::size_t>(pos)].first);
                if (target == b) {
                    ++next[static_cast<std::size_t>(b)];
                } else {
                    std::swap(edges[static_cast<std::size_t>(pos)],
                              edges[static_cast<std::size_t>(
                                  next[static_cast<std::size_t>(target)]++)]);
                }
            }
        }
        parallel_for_static(0, kBuckets, [&](std::int64_t b) {
            std::sort(edges.begin() + start[static_cast<std::size_t>(b)],
                      edges.begin() + start[static_cast<std::size_t>(b) + 1]);
        });
    } else {
        std::sort(edges.begin(), edges.end());
    }
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
}

/// The edges and lengths of an already-normalized and jittered cloud. The
/// graph is the Delaunay triangulation in 2D and the kNN graph in 3D.
template<class IdxT>
AdjacencyResult<IdxT> adjacency_edges(Eigen::MatrixXd points, bool filter) {
    const int dims = static_cast<int>(points.rows());
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    AdjacencyResult<IdxT> result;
    if (n <= 1) return result;

    Eigen::MatrixXd& norm_pts = points;

    // Undirected edges as (lo, hi) molecule-ID pairs, built directly in the
    // vector that is sorted below: whole-slide graphs have ~3 edges per
    // molecule, and a second copy of the pair array is >20 GB at 2e9. The
    // reserve for the known bound removes the push_back growth step (up to 2x
    // on the last reallocation).
    std::vector<std::pair<IdxT, IdxT>> edges;
    if (dims == 2) {
        using K = CGAL::Exact_predicates_inexact_constructions_kernel;
        using Vb = CGAL::Triangulation_vertex_base_with_info_2<IdxT, K>;
        using Fb = CGAL::Triangulation_face_base_2<K>;
        using Tds = CGAL::Triangulation_data_structure_2<Vb, Fb>;
        using DT = CGAL::Delaunay_triangulation_2<K, Tds>;
        using Point = K::Point_2;
        using PointWithInfo = std::pair<Point, IdxT>;

        DT dt;
        {
            // The indexed copy is only needed by the insertion: released
            // before the edges are extracted.
            std::vector<PointWithInfo> indexed_pts(static_cast<std::size_t>(n));
            for (std::int64_t i = 0; i < n; ++i) {
                indexed_pts[static_cast<std::size_t>(i)] = {
                    Point(norm_pts(0, i), norm_pts(1, i)), static_cast<IdxT>(i)};
            }
            dt.insert(indexed_pts.begin(), indexed_pts.end());
        }

        edges.reserve(static_cast<std::size_t>(n) * 3);  // Delaunay: <= 3n - 6
        for (auto eit = dt.finite_edges_begin(); eit != dt.finite_edges_end(); ++eit) {
            auto face = eit->first;
            int idx = eit->second;
            auto v1 = face->vertex((idx + 1) % 3);
            auto v2 = face->vertex((idx + 2) % 3);
            IdxT i1 = v1->info();
            IdxT i2 = v2->info();
            edges.emplace_back(std::min(i1, i2), std::max(i1, i2));
        }
    } else {
        edges.reserve(static_cast<std::size_t>(n) * kAdjacencyKnnNeighbours);
        // The pairs of a block of queries are emitted right after that
        // block's parallel queries, so the n x k neighbour table (72
        // B/molecule narrow, 96 wide) never exists.
        knn_append_edge_pairs<IdxT>(norm_pts, kAdjacencyKnnNeighbours + 1, edges);
    }

    // Sorted so that the graph is a function of the edge set: CGAL emits edges
    // in an order that depends on the heap addresses of its faces, and the
    // edge order sets the summation order of the MRF E-step.
    sort_and_unique_pairs(edges);

    // The lengths first, then release the points (norm_pts is a reference to
    // `points`), then the two ID vectors: holding all three next to the points
    // costs the graph stage ~24 B/molecule more.
    const std::int64_t n_edges = static_cast<std::int64_t>(edges.size());
    result.edge_dists.resize(static_cast<std::size_t>(n_edges));
    parallel_for_static(0, n_edges, [&](std::int64_t e) {
        const auto& [lo, hi] = edges[static_cast<std::size_t>(e)];
        result.edge_dists[static_cast<std::size_t>(e)] = (norm_pts.col(lo) - norm_pts.col(hi)).norm();
    });
    points = Eigen::MatrixXd();
    result.edge_src.resize(static_cast<std::size_t>(n_edges));
    result.edge_dst.resize(static_cast<std::size_t>(n_edges));
    parallel_for_static(0, n_edges, [&](std::int64_t e) {
        const auto& [lo, hi] = edges[static_cast<std::size_t>(e)];
        result.edge_src[static_cast<std::size_t>(e)] = lo;
        result.edge_dst[static_cast<std::size_t>(e)] = hi;
    });
    // Release the pair array.
    edges.clear();
    edges.shrink_to_fit();

    if (filter) filter_long_edges(result, /*n_mads=*/2.0);

    return result;
}

} // namespace

template<class IdxT>
AdjacencyResult<IdxT> adjacency_list_normalized(Eigen::MatrixXd points,
                                                const AdjacencyPreparation& preparation,
                                                bool filter, double normalization_factor) {
    jitter_points(points, preparation);
    AdjacencyResult<IdxT> result = adjacency_edges<IdxT>(std::move(points), filter);
    result.duplicates = preparation.duplicates;
    result.normalization_factor = normalization_factor;
    return result;
}

template<class IdxT>
AdjacencyResult<IdxT> adjacency_list(Eigen::MatrixXd points, bool filter) {
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    if (n <= 1) return {};

    // One normalization, one duplicate search and one jitter pass.
    double normalization_factor = 1.0;
    normalize_points_only(points, &normalization_factor);
    const AdjacencyPreparation preparation = prepare_adjacency(points);
    return adjacency_list_normalized<IdxT>(std::move(points), preparation, filter,
                                           normalization_factor);
}

template AdjacencyResult<NarrowMoleculeIndex> adjacency_list<NarrowMoleculeIndex>(
    Eigen::MatrixXd, bool);
template AdjacencyResult<WideMoleculeIndex> adjacency_list<WideMoleculeIndex>(
    Eigen::MatrixXd, bool);
template AdjacencyResult<NarrowMoleculeIndex> adjacency_list_normalized<NarrowMoleculeIndex>(
    Eigen::MatrixXd, const AdjacencyPreparation&, bool, double);
template AdjacencyResult<WideMoleculeIndex> adjacency_list_normalized<WideMoleculeIndex>(
    Eigen::MatrixXd, const AdjacencyPreparation&, bool, double);
template void filter_long_edges<NarrowMoleculeIndex>(
    AdjacencyResult<NarrowMoleculeIndex>&, double, const GraphParams*, double, GraphParams*);
template void filter_long_edges<WideMoleculeIndex>(
    AdjacencyResult<WideMoleculeIndex>&, double, const GraphParams*, double, GraphParams*);

} // namespace baysor
