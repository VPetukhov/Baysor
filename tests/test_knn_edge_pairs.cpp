// Item 10 (kNN pairs per block of queries) and 10b (edge list built after the
// points are released) of memory plan step 4. The new pair collector must give
// exactly the pairs the n x k table gave, and adjacency_list() must still
// return the three edge vectors (and the jitter draw count) of the historical
// path.

#include <gtest/gtest.h>

#include <CGAL/Delaunay_triangulation_2.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>
#include <Eigen/Dense>

#include <algorithm>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"
#include "test_compare_helpers.h"
#include "test_cov_helpers.h"

namespace {

using baysor::AdjacencyResult;
using baysor::AdjacencyType;
using baysor::NarrowMoleculeIndex;
using baysor::WideMoleculeIndex;

template<class IdxT>
void expect_same_edges(const AdjacencyResult<IdxT>& a, const AdjacencyResult<IdxT>& b) {
    ASSERT_EQ(a.normalize_rng_draws, b.normalize_rng_draws);
    ASSERT_EQ(a.edge_src, b.edge_src);
    ASSERT_EQ(a.edge_dst, b.edge_dst);
    ASSERT_EQ(a.edge_dists.size(), b.edge_dists.size());
    for (std::size_t i = 0; i < a.edge_dists.size(); ++i) {
        ASSERT_TRUE(baysor_test::same_bits(a.edge_dists[i], b.edge_dists[i])) << "edge " << i;
    }
}

// A cloud with exact duplicates and many tied distances.
Eigen::MatrixXd tied_cloud(int dims, int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> coord(0, 24);
    Eigen::MatrixXd p(dims, n);
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < dims; ++d) p(d, i) = 0.5 * coord(rng);
    }
    return p;
}

// The historical adjacency_list() body (dev 5fc2604) used as the reference.
template<class IdxT>
AdjacencyResult<IdxT> reference_adjacency_list(Eigen::MatrixXd points, bool filter,
                                                double n_mads, int k_adj,
                                                AdjacencyType type) {
    const int dims = static_cast<int>(points.rows());
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    if (n <= 1) return {};
    if (type == AdjacencyType::Auto)
        type = (dims == 3) ? AdjacencyType::Knn : AdjacencyType::Triangulation;
    if (dims == 3 && type == AdjacencyType::Triangulation) type = AdjacencyType::Knn;

    int draws = 0;
    baysor::normalize_points_inplace(points, &draws);

    const bool has_tri = dims == 2 &&
        (type == AdjacencyType::Triangulation || type == AdjacencyType::Both);
    const bool has_knn = type == AdjacencyType::Knn || type == AdjacencyType::Both;
    std::vector<std::pair<IdxT, IdxT>> edges;

    if (has_tri) {
        using K = CGAL::Exact_predicates_inexact_constructions_kernel;
        using Vb = CGAL::Triangulation_vertex_base_with_info_2<IdxT, K>;
        using Fb = CGAL::Triangulation_face_base_2<K>;
        using Tds = CGAL::Triangulation_data_structure_2<Vb, Fb>;
        using DT = CGAL::Delaunay_triangulation_2<K, Tds>;
        using Point = K::Point_2;
        using PointWithInfo = std::pair<Point, IdxT>;
        std::vector<PointWithInfo> indexed(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            indexed[static_cast<std::size_t>(i)] = {
                Point(points(0, i), points(1, i)), static_cast<IdxT>(i)};
        }
        DT dt;
        dt.insert(indexed.begin(), indexed.end());
        for (auto eit = dt.finite_edges_begin(); eit != dt.finite_edges_end(); ++eit) {
            auto face = eit->first;
            const int idx = eit->second;
            const IdxT i1 = face->vertex((idx + 1) % 3)->info();
            const IdxT i2 = face->vertex((idx + 2) % 3)->info();
            edges.emplace_back(std::min(i1, i2), std::max(i1, i2));
        }
    }
    if (has_knn) {
        auto knn = baysor::knn_parallel<IdxT>(points, points, k_adj + 1, true);
        for (std::int64_t i = 0; i < n; ++i) {
            const IdxT* row = knn.idx_row(i);
            for (int j = 1; j < knn.k; ++j) {
                const IdxT nb = row[j];
                edges.emplace_back(std::min(static_cast<IdxT>(i), nb),
                                   std::max(static_cast<IdxT>(i), nb));
            }
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    AdjacencyResult<IdxT> out;
    out.normalize_rng_draws = draws;
    out.edge_src.reserve(edges.size());
    out.edge_dst.reserve(edges.size());
    out.edge_dists.reserve(edges.size());
    for (const auto& [lo, hi] : edges) {
        out.edge_src.push_back(lo);
        out.edge_dst.push_back(hi);
        out.edge_dists.push_back((points.col(lo) - points.col(hi)).norm());
    }
    if (filter) baysor::filter_long_edges(out, n_mads);
    return out;
}

template<class IdxT>
void check_pairs_one(int dims, int n, int k, unsigned seed) {
    const Eigen::MatrixXd points = tied_cloud(dims, n, seed);
    const auto knn = baysor::knn_parallel<IdxT>(points, points, k, true);

    std::vector<std::pair<IdxT, IdxT>> got;
    baysor::knn_append_edge_pairs<IdxT>(points, k, got);

    std::vector<std::pair<IdxT, IdxT>> expected;
    for (std::int64_t i = 0; i < n; ++i) {
        const IdxT* row = knn.idx_row(i);
        for (int j = 1; j < knn.k; ++j) {
            expected.emplace_back(std::min(static_cast<IdxT>(i), row[j]),
                                  std::max(static_cast<IdxT>(i), row[j]));
        }
    }
    std::sort(got.begin(), got.end());
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(got, expected) << "dims=" << dims << " n=" << n << " k=" << k;
}

} // namespace

TEST(KnnEdgePairs, PairsEqualTheNeighbourTable) {
    for (int threads : {1, 4}) {
        baysor_test::PoolSizeGuard pool(threads);
        for (int dims : {2, 3}) {
            for (int n : {1, 2, 5, 1000, 70000}) {
                check_pairs_one<NarrowMoleculeIndex>(dims, n, 6, 17u + static_cast<unsigned>(n) + dims);
                check_pairs_one<WideMoleculeIndex>(dims, n, 6, 31u + static_cast<unsigned>(n) + dims);
            }
        }
    }
}

TEST(KnnEdgePairs, ZeroQueriesAndNonPositiveKAreNoOps) {
    std::vector<std::pair<NarrowMoleculeIndex, NarrowMoleculeIndex>> edges;
    const Eigen::MatrixXd empty(2, 0);
    baysor::knn_append_edge_pairs<NarrowMoleculeIndex>(empty, 6, edges);
    EXPECT_TRUE(edges.empty());

    const Eigen::MatrixXd points = tied_cloud(2, 20, 3);
    for (int k : {0, -1}) {
        baysor::knn_append_edge_pairs<NarrowMoleculeIndex>(points, k, edges);
        EXPECT_TRUE(edges.empty());
    }
    // k is clamped to the point count: a 1-point cloud has no pair.
    const Eigen::MatrixXd one = tied_cloud(2, 1, 4);
    baysor::knn_append_edge_pairs<NarrowMoleculeIndex>(one, 6, edges);
    EXPECT_TRUE(edges.empty());
}

TEST(KnnEdgePairs, AdjacencyListKnnMatchesTheTablePath) {
    // The 70,000-point cloud (three query blocks) runs once per dims without
    // the filter, which only post-processes the pairs; the small clouds keep it.
    for (int dims : {2, 3}) {
        for (int n : {5, 1000, 70000}) {
            for (bool filter : {false, true}) {
                if (n == 70000 && filter) continue;
                const Eigen::MatrixXd points = tied_cloud(dims, n, 47u + dims + n);
                // The reference does not depend on the thread count.
                baysor::reset_global_xoshiro_rng();
                const auto expected = reference_adjacency_list<NarrowMoleculeIndex>(
                    points, filter, 2.0, 5, AdjacencyType::Knn);
                baysor::reset_global_xoshiro_rng();
                const auto expected_wide = reference_adjacency_list<WideMoleculeIndex>(
                    points, filter, 2.0, 5, AdjacencyType::Knn);
                for (int threads : {1, 4}) {
                    baysor_test::PoolSizeGuard pool(threads);
                    baysor::reset_global_xoshiro_rng();
                    const auto got = baysor::adjacency_list<NarrowMoleculeIndex>(
                        points, filter, 2.0, 5, AdjacencyType::Knn);
                    expect_same_edges(got, expected);

                    baysor::reset_global_xoshiro_rng();
                    const auto got_wide = baysor::adjacency_list<WideMoleculeIndex>(
                        points, filter, 2.0, 5, AdjacencyType::Knn);
                    expect_same_edges(got_wide, expected_wide);
                }
            }
        }
    }
}

TEST(KnnEdgePairs, AdjacencyListTriangulationAndBothMatchTheOldBody) {
    for (int threads : {1, 4}) {
        baysor_test::PoolSizeGuard pool(threads);
        for (int n : {5, 1000}) {
            for (bool filter : {false, true}) {
                for (AdjacencyType type : {AdjacencyType::Triangulation, AdjacencyType::Both}) {
                    const Eigen::MatrixXd points = tied_cloud(2, n, 71u + n);
                    baysor::reset_global_xoshiro_rng();
                    const auto got = baysor::adjacency_list<NarrowMoleculeIndex>(
                        points, filter, 2.0, 5, type);
                    baysor::reset_global_xoshiro_rng();
                    const auto expected = reference_adjacency_list<NarrowMoleculeIndex>(
                        points, filter, 2.0, 5, type);
                    expect_same_edges(got, expected);

                    baysor::reset_global_xoshiro_rng();
                    const auto got_wide = baysor::adjacency_list<WideMoleculeIndex>(
                        points, filter, 2.0, 5, type);
                    baysor::reset_global_xoshiro_rng();
                    const auto expected_wide = reference_adjacency_list<WideMoleculeIndex>(
                        points, filter, 2.0, 5, type);
                    expect_same_edges(got_wide, expected_wide);
                }
            }
        }
    }
}
