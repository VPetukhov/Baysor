// The kNN edge-pair collector (knn_append_edge_pairs): the pairs it appends
// are the pairs of the sorted knn_parallel rows, for both molecule-ID widths.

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
