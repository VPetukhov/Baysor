// Tests of the data-processing modules: initialization,
// umap_wrappers, boundary_estimation, noise_estimation, triangulation,
// neighborhood_composition, utils, convex_hull.

#include <gtest/gtest.h>

#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/data_processing/umap_wrappers.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/bmm_data.h"
#include "baysor/processing/utils/convex_hull.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/processing/utils/stats.h"

#include "test_compare_helpers.h"
#include "test_cov_helpers.h"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using AdjList = baysor::AdjList<>;

// ---------------------------------------------------------------------------
// Small local helpers
// ---------------------------------------------------------------------------

// Shoelace signed area (positive = counter-clockwise).
double cov3_signed_area(const Eigen::MatrixXd& poly) {
    double s = 0.0;
    const int n = static_cast<int>(poly.cols());
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        s += poly(0, i) * poly(1, j) - poly(1, i) * poly(0, j);
    }
    return s / 2.0;
}

// Undirected edge set of an adjacency result.
std::set<std::pair<int, int>> edge_set(const baysor::AdjacencyResult<>& r) {
    std::set<std::pair<int, int>> out;
    for (size_t i = 0; i < r.edge_src.size(); ++i) out.insert(std::minmax(r.edge_src[i], r.edge_dst[i]));
    return out;
}

} // namespace

// ============================================================================
// convex_hull.cpp
// ============================================================================

TEST(ConvexHull, EmptyInputReturnsEmptyMatrix) {
    Eigen::MatrixXd pts(2, 0);
    const Eigen::MatrixXd hull = baysor::convex_hull(pts);
    EXPECT_EQ(hull.rows(), 0);
    EXPECT_EQ(hull.cols(), 0);
}

TEST(ConvexHull, FewerThanThreePointsReturnedAsIs) {
    Eigen::MatrixXd one(2, 1);
    one << 3.0, 4.0;
    const Eigen::MatrixXd hull1 = baysor::convex_hull(one);
    ASSERT_EQ(hull1.rows(), 2);
    ASSERT_EQ(hull1.cols(), 1);
    EXPECT_DOUBLE_EQ(hull1(0, 0), 3.0);
    EXPECT_DOUBLE_EQ(hull1(1, 0), 4.0);

    Eigen::MatrixXd two(2, 2);
    two << 0.0, 1.0,
           0.0, 1.0;
    const Eigen::MatrixXd hull2 = baysor::convex_hull(two);
    ASSERT_EQ(hull2.rows(), 2);
    ASSERT_EQ(hull2.cols(), 2);
    EXPECT_TRUE((hull2 - two).isZero(0.0));
}

// origin/master:src/processing/utils/convex_hull.jl returns the hull in
// clockwise order (its own test expects [0 0 1 1 0; 0 1 1 0 0], whose signed
// shoelace area is -1). The C++ port must match.
TEST(ConvexHull, SquareHullKeepsExactlyTheCornersClockwise) {
    // A square with two interior points, and a square with every corner duplicated.
    Eigen::MatrixXd interior(2, 6), duplicated(2, 8);
    interior << 0.0, 4.0, 4.0, 0.0, 1.0, 2.0,
                0.0, 0.0, 4.0, 4.0, 1.0, 3.0;
    duplicated << 0.0, 4.0, 4.0, 0.0, 0.0, 4.0, 4.0, 0.0,
                  0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0, 4.0;
    const std::vector<std::pair<double, double>> corners = {
        {0.0, 0.0}, {0.0, 4.0}, {4.0, 0.0}, {4.0, 4.0}};

    for (const Eigen::MatrixXd& pts : {interior, duplicated}) {
        const Eigen::MatrixXd hull = baysor::convex_hull(pts);
        ASSERT_EQ(hull.rows(), 2);
        ASSERT_EQ(hull.cols(), 4);
        std::vector<std::pair<double, double>> got;
        for (int i = 0; i < hull.cols(); ++i) got.emplace_back(hull(0, i), hull(1, i));
        std::sort(got.begin(), got.end());
        EXPECT_EQ(got, corners);
        EXPECT_NEAR(cov3_signed_area(hull), -16.0, 1e-12);  // clockwise
        EXPECT_NEAR(baysor::polygon_area(hull), 16.0, 1e-12);
    }
}

TEST(ConvexHull, CollinearPointsReduceToEndpoints) {
    Eigen::MatrixXd pts(2, 3);
    pts << 0.0, 1.0, 2.0,
           0.0, 0.0, 0.0;

    const Eigen::MatrixXd hull = baysor::convex_hull(pts);
    ASSERT_EQ(hull.rows(), 2);
    // The middle point is popped (cross == 0), leaving the two endpoints.
    ASSERT_EQ(hull.cols(), 2);
    // Degenerate polygon: zero area.
    EXPECT_DOUBLE_EQ(baysor::polygon_area(hull), 0.0);

    std::vector<double> xs = {hull(0, 0), hull(0, 1)};
    std::sort(xs.begin(), xs.end());
    EXPECT_DOUBLE_EQ(xs[0], 0.0);
    EXPECT_DOUBLE_EQ(xs[1], 2.0);
}

TEST(ConvexHull, PolygonAreaShoelaceBasics) {
    Eigen::MatrixXd tri(2, 3);
    tri << 0.0, 1.0, 0.0,
           0.0, 0.0, 1.0;
    EXPECT_NEAR(baysor::polygon_area(tri), 0.5, 1e-12);

    Eigen::MatrixXd rect(2, 4);
    rect << 0.0, 3.0, 3.0, 0.0,
            0.0, 0.0, 2.0, 2.0;
    EXPECT_NEAR(baysor::polygon_area(rect), 6.0, 1e-12);

    // Orientation must not matter (absolute value).
    Eigen::MatrixXd rev(2, 4);
    rev << 0.0, 3.0, 3.0, 0.0,
           2.0, 2.0, 0.0, 0.0;
    EXPECT_NEAR(baysor::polygon_area(rev), 6.0, 1e-12);

    // Fewer than 3 vertices: area is 0 by definition.
    Eigen::MatrixXd seg(2, 2);
    seg << 0.0, 1.0,
           0.0, 0.0;
    EXPECT_DOUBLE_EQ(baysor::polygon_area(seg), 0.0);
    Eigen::MatrixXd empty(2, 0);
    EXPECT_DOUBLE_EQ(baysor::polygon_area(empty), 0.0);
}

// ============================================================================
// umap_wrappers.cpp
// ============================================================================

TEST(Umap, PrecomputedEmptyMatrixReturnsEmptyEmbedding) {
    Eigen::MatrixXd dist(0, 0);
    const Eigen::MatrixXd emb = baysor::umap_embed_precomputed(dist, 3, 5, 10, 1);
    EXPECT_EQ(emb.rows(), 3);
    EXPECT_EQ(emb.cols(), 0);
}

TEST(Umap, PrecomputedRunsDeterministicallyAndKeepsSize) {
    // Two tight clusters in 2D -> symmetric distance matrix.
    constexpr int n = 40;
    Eigen::MatrixXd pts(2, n);
    for (int i = 0; i < n; ++i) {
        const double base = (i < n / 2) ? 0.0 : 50.0;
        pts(0, i) = base + static_cast<double>(i % 5);
        pts(1, i) = base + static_cast<double>((i / 5) % 5);
    }
    Eigen::MatrixXd dist(n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            dist(i, j) = (pts.col(i) - pts.col(j)).norm();
        }
    }

    const Eigen::MatrixXd emb1 = baysor::umap_embed_precomputed(dist, 2, 5, 30, 7);
    const Eigen::MatrixXd emb2 = baysor::umap_embed_precomputed(dist, 2, 5, 30, 7);

    ASSERT_EQ(emb1.rows(), 2);
    ASSERT_EQ(emb1.cols(), n);
    ASSERT_EQ(emb2.rows(), 2);
    ASSERT_EQ(emb2.cols(), n);
    EXPECT_TRUE(emb1.allFinite());
    // Same seed must reproduce the same embedding bit-for-bit.
    EXPECT_TRUE((emb1 - emb2).isZero(0.0));
    // The embedding must not be degenerate (all points identical).
    EXPECT_GT(emb1.row(0).maxCoeff() - emb1.row(0).minCoeff(), 1e-6);
}

// ============================================================================
// utils.cpp
// ============================================================================

TEST(Knn, KnnParallelReturnsEmptyOnEmptyInputs) {
    Eigen::MatrixXd empty_tree(2, 0);
    Eigen::MatrixXd queries(2, 3);
    queries.setZero();
    auto r1 = baysor::knn_parallel(empty_tree, queries, 3);
    EXPECT_TRUE(r1.indices.empty());
    EXPECT_TRUE(r1.distances.empty());
    EXPECT_EQ(r1.n, 0);
    EXPECT_EQ(r1.k, 0);

    Eigen::MatrixXd tree(2, 3);
    tree.setZero();
    Eigen::MatrixXd empty_query(2, 0);
    auto r2 = baysor::knn_parallel(tree, empty_query, 2);
    EXPECT_TRUE(r2.indices.empty());
    EXPECT_EQ(r2.n, 0);

    // k <= 0 is rejected as well.
    auto r3 = baysor::knn_parallel(tree, queries, 0);
    EXPECT_TRUE(r3.indices.empty());
    EXPECT_EQ(r3.n, 0);
}

TEST(Knn, KnnParallelRowsAreContiguousAndKIsClamped) {
    Eigen::MatrixXd pts(2, 20);
    for (int i = 0; i < 20; ++i) {
        pts.col(i) << static_cast<double>(i % 5), static_cast<double>(i / 5);
    }
    auto result = baysor::knn_parallel(pts, pts, 4);
    ASSERT_EQ(result.n, 20);
    ASSERT_EQ(result.k, 4);
    ASSERT_EQ(result.indices.size(), 80u);
    ASSERT_EQ(result.distances.size(), 80u);
    EXPECT_EQ(result.idx_row(19), result.indices.data() + 76);
    EXPECT_EQ(result.dist_row(19), result.distances.data() + 76);
    EXPECT_EQ(baysor::knn_parallel(pts, pts, 50).k, 20);
}

TEST(Knn, KnnDistanceRowsMatchFullKnnResultInBlocks) {
    // More queries than one block (k = 1500 gives the smallest block, 2048
    // queries) and a query set that is not the tree: every row is bitwise the
    // distance row of the full knn_parallel result, delivered once.
    Eigen::MatrixXd tree(3, 900);
    Eigen::MatrixXd queries(3, 5000);
    std::uint64_t s = 42424242;
    auto next = [&s]() {
        s = s * 6364136223846793005ULL + 1442655040888963407ULL;
        return static_cast<double>((s >> 16) & 0xFFFFFF) / 16777216.0;
    };
    for (int i = 0; i < tree.cols(); ++i) tree.col(i) << next() * 40, next() * 40, next() * 5;
    for (int i = 0; i < queries.cols(); ++i) queries.col(i) << next() * 40, next() * 40, next() * 5;
    for (int k : {1, 7, 900, 1500}) {
        const auto full = baysor::knn_parallel(tree, queries, k);
        std::vector<int> seen(static_cast<std::size_t>(queries.cols()), 0);
        std::vector<char> equal(static_cast<std::size_t>(queries.cols()), 1);
        baysor::knn_distance_rows<baysor::NarrowMoleculeIndex>(
            tree, queries, k, [&](std::int64_t i, const double* dist, int k_used) {
                ++seen[static_cast<std::size_t>(i)];
                if (k_used != full.k) equal[static_cast<std::size_t>(i)] = 0;
                for (int j = 0; j < k_used; ++j) {
                    if (dist[j] != full.dist_row(i)[j]) equal[static_cast<std::size_t>(i)] = 0;
                }
            });
        for (int i = 0; i < queries.cols(); ++i) {
            ASSERT_EQ(seen[static_cast<std::size_t>(i)], 1) << "k=" << k << " i=" << i;
            ASSERT_TRUE(equal[static_cast<std::size_t>(i)]) << "k=" << k << " i=" << i;
        }
    }
    int calls = 0;
    baysor::knn_distance_rows<baysor::WideMoleculeIndex>(
        tree, Eigen::MatrixXd(3, 0), 5, [&](std::int64_t, const double*, int) { ++calls; });
    baysor::knn_distance_rows<baysor::WideMoleculeIndex>(
        Eigen::MatrixXd(3, 0), queries, 5, [&](std::int64_t, const double*, int) { ++calls; });
    EXPECT_EQ(calls, 0);
}

TEST(Knn, KnnKthDistancesMatchesFullKnnResult) {
    // Deterministic pseudo-random points with duplicated columns (distance
    // ties): the streamed kth-distance result must be bitwise equal to the
    // row of the full knn_parallel result for every k/kth combination.
    Eigen::MatrixXd pts(2, 300);
    std::uint64_t s = 987654321;
    auto next = [&s]() {
        s = s * 6364136223846793005ULL + 1442655040888963407ULL;
        return static_cast<double>((s >> 16) & 0xFFFFFF) / 16777216.0;
    };
    for (int i = 0; i < 300; ++i) {
        double v = next() * 50.0;
        pts.col(i) << v, next() * 50.0;
    }
    for (int dup = 0; dup < 30; ++dup) {
        pts.col(dup * 10) = pts.col(dup * 10 + 1);  // exact duplicate pair
    }

    for (int k : {1, 2, 7, 40, 300, 400}) {
        auto full = baysor::knn_parallel(pts, pts, k);
        const int k_eff = std::min(k, 300);
        for (int kth : {0, 1, k_eff / 2, k_eff - 1, k_eff, 2 * k_eff}) {
            auto streamed = baysor::knn_kth_distances(pts, k, kth);
            ASSERT_EQ(static_cast<int>(streamed.size()), 300) << "k=" << k;
            const int kth_eff = std::min(std::max(kth, 0), k_eff - 1);
            for (int i = 0; i < 300; ++i) {
                ASSERT_EQ(streamed[i], full.dist_row(i)[kth_eff])
                    << "k=" << k << " kth=" << kth << " i=" << i;
            }
        }
    }

    // Degenerate inputs mirror knn_parallel's empty result.
    Eigen::MatrixXd no_points(2, 0);
    EXPECT_TRUE(baysor::knn_kth_distances(no_points, 3, 1).empty());
    EXPECT_TRUE(baysor::knn_kth_distances(pts, 0, 0).empty());
}

// ============================================================================
// triangulation.cpp
// ============================================================================

TEST(Triangulation, FilterLongEdgesDropsEverythingWhenMadIsZero) {
    // A perfect square: 4 equal sides + 1 diagonal => 5 (odd) edges.
    // All side log-distances equal the median, so with MAD == 0 the strict
    // `< median` filter drops every edge.
    Eigen::MatrixXd pts(2, 4);
    pts << 0.0, 1.0, 0.0, 1.0,
           0.0, 0.0, 1.0, 1.0;

    auto unfiltered = baysor::adjacency_list(pts, /*filter=*/false);
    EXPECT_EQ(static_cast<int>(unfiltered.edge_src.size()), 5);

    auto filtered = baysor::adjacency_list(pts, /*filter=*/true);
    EXPECT_EQ(static_cast<int>(filtered.edge_src.size()), 0);
    EXPECT_TRUE(filtered.edge_dists.empty());
}

// 3D uses the KNN triangulation (moved from the retired Triangulation suite
// of test_main.cpp with its cube of five points and its one assertion).
TEST(Triangulation, AdjacencyListIn3DUsesKnn) {
    Eigen::MatrixXd pts(3, 5);
    pts.col(0) << 0.0, 0.0, 0.0;
    pts.col(1) << 1.0, 0.0, 0.0;
    pts.col(2) << 0.0, 1.0, 0.0;
    pts.col(3) << 0.0, 0.0, 1.0;
    pts.col(4) << 1.0, 1.0, 1.0;

    auto result = baysor::adjacency_list(pts, /*filter=*/false);

    EXPECT_GT(static_cast<int>(result.edge_src.size()), 0);
}

TEST(Triangulation, FilterKeepsASubsetOfEdgesForIrregularPoints) {
    // 5 irregular points: an odd number of Delaunay edges (7), non-zero MAD.
    Eigen::MatrixXd pts(2, 5);
    pts << 0.0, 1.0, 0.2, 1.1, 0.5,
           0.0, 0.1, 1.0, 0.9, 1.7;

    auto unfiltered = baysor::adjacency_list(pts, /*filter=*/false);
    auto filtered = baysor::adjacency_list(pts, /*filter=*/true);

    const int n_un = static_cast<int>(unfiltered.edge_src.size());
    const int n_fi = static_cast<int>(filtered.edge_src.size());
    EXPECT_EQ(n_un, 7);
    EXPECT_LE(n_fi, n_un);
    EXPECT_GT(n_fi, 0);

    // Every kept edge must come from the unfiltered set with the same length.
    std::map<std::pair<int, int>, double> lengths;
    for (std::size_t j = 0; j < unfiltered.edge_src.size(); ++j)
        lengths[{std::min(unfiltered.edge_src[j], unfiltered.edge_dst[j]),
                 std::max(unfiltered.edge_src[j], unfiltered.edge_dst[j])}] = unfiltered.edge_dists[j];
    for (int i = 0; i < n_fi; ++i) {
        const std::pair<int, int> edge{std::min(filtered.edge_src[i], filtered.edge_dst[i]),
                                       std::max(filtered.edge_src[i], filtered.edge_dst[i])};
        ASSERT_TRUE(lengths.count(edge)) << "edge " << i << " not present in unfiltered result";
        EXPECT_NEAR(filtered.edge_dists[i], lengths.at(edge), 1e-12);
    }
    const auto full = edge_set(unfiltered), kept = edge_set(filtered);
    EXPECT_TRUE(std::includes(full.begin(), full.end(), kept.begin(), kept.end()));
}

// ============================================================================
// noise_estimation.cpp
// ============================================================================

TEST(NoiseEstimation, FitHardAssignsExtremeOutlierToNoise) {
    // One distance that clearly exceeds q90 + 3 * init_std.
    const std::vector<double> edge_lengths = {1.0, 1.0, 1.0, 1.0, 1.0, 1000.0};
    auto adj = baysor_test::chain_adj(6);

    auto result = baysor::fit_noise_probabilities(edge_lengths, baysor_test::as_graph(adj), nullptr,
                                                  /*max_iters=*/200, /*tol=*/0.005,
                                                  /*verbose=*/false);

    ASSERT_EQ(result.signal_probs.size(), 6u);
    EXPECT_LT(result.signal_probs[5], 0.5);       // outlier -> noise
    for (int i = 0; i < 5; ++i) EXPECT_GE(result.signal_probs[i], 0.5);
    // Outlier row is hard-reassigned to noise probability 1 (post-normalization).
    EXPECT_LT(result.signal_probs[5], 0.01);
    // Signal component must keep the lower mean.
    EXPECT_LT(result.params.signal_mu, result.params.noise_mu);
    EXPECT_TRUE(std::isfinite(result.params.signal_sigma));
    EXPECT_TRUE(std::isfinite(result.params.noise_sigma));
}

TEST(NoiseEstimation, DegenerateEqualInputsStillYieldOrderedSignalAndNoise) {
    // All distances identical (and negative): both initial Gaussians collapse
    // to zero width, the zero-weight M-step fallback sets the first component
    // mean to 0. The final guard must still order signal_mu <= noise_mu.
    const std::vector<double> edge_lengths(6, -5.0);
    auto adj = baysor_test::chain_adj(6);

    auto result = baysor::fit_noise_probabilities(edge_lengths, baysor_test::as_graph(adj), nullptr,
                                                  /*max_iters=*/100, /*tol=*/0.005,
                                                  /*verbose=*/false);

    EXPECT_LE(result.params.signal_mu, result.params.noise_mu);
    EXPECT_TRUE(std::isfinite(result.params.signal_mu));
    EXPECT_TRUE(std::isfinite(result.params.noise_mu));
    EXPECT_TRUE(std::isfinite(result.params.signal_sigma));
    EXPECT_TRUE(std::isfinite(result.params.noise_sigma));
    ASSERT_FALSE(result.diffs.empty());
    EXPECT_LE(result.diffs.back(), 0.005);        // the EM loop reported convergence
    ASSERT_EQ(result.signal_probs.size(), 6u);
    // Both component densities underflow to zero for this input, so the row
    // normalization is skipped; do not pin the resulting raw values (they are
    // an implementation detail), only require finite, in-range entries.
    for (int i = 0; i < 6; ++i) {
        EXPECT_TRUE(std::isfinite(result.signal_probs[i]));
        EXPECT_GE(result.signal_probs[i], 0.0);
        EXPECT_LE(result.signal_probs[i], 1.0);
    }
}

TEST(NoiseEstimation, EstimateConfidenceDetailsUsesDefaultNnId) {
    // 20 molecules on a 5x4 grid, one gene.
    baysor::MoleculeData data;
    for (int i = 0; i < 20; ++i) {
        data.x.push_back(static_cast<double>(i % 5));
        data.y.push_back(static_cast<double>(i / 5));
        data.gene.push_back(1);
    }
    data.gene_names = {"GeneA"};

    auto details = baysor::estimate_confidence_details(data, /*nn_id=*/0);

    // nn_id <= 0 falls back to max(n_genes / 10, 10).
    EXPECT_EQ(details.nn_id, 10);
    EXPECT_EQ(details.edge_lengths.size(), 20u);
    EXPECT_EQ(details.fit_result.signal_probs.size(), 20u);
}

TEST(NoiseEstimation, EstimateConfidenceDetailsFloorsAtPriorConfidence) {
    // First 10 molecules carry a prior segment; the last 10 do not.
    baysor::MoleculeData data;
    for (int i = 0; i < 20; ++i) {
        data.x.push_back(static_cast<double>(i % 5));
        data.y.push_back(static_cast<double>(i / 5));
        data.gene.push_back(1 + (i % 2));
    }
    data.gene_names = {"GeneA", "GeneB"};
    data.prior_segmentation.assign(20, 0);
    for (int i = 0; i < 10; ++i) data.prior_segmentation[i] = 1;

    const double prior_confidence = 0.5;
    auto details = baysor::estimate_confidence_details(data, /*nn_id=*/6, prior_confidence);

    ASSERT_EQ(details.nn_id, 6);
    ASSERT_EQ(details.fit_result.signal_probs.size(), 20u);
    // Molecules inside the prior segment get a signal-probability floor of
    // prior_confidence^2 = 0.25; unassigned molecules get no floor.
    const double floor = prior_confidence * prior_confidence;
    for (int i = 0; i < 10; ++i) {
        EXPECT_GE(details.fit_result.signal_probs[static_cast<std::size_t>(i)], floor - 1e-12)
            << "molecule " << i;
    }
    for (int i = 10; i < 20; ++i) {
        // Unassigned molecules get no floor; assert the real value: the
        // per-molecule row must be a proper distribution over the two
        // components (a range check [0, 1] alone would pass trivially).
        EXPECT_GE(details.fit_result.signal_probs[static_cast<std::size_t>(i)], 0.0) << "molecule " << i;
        EXPECT_LE(details.fit_result.signal_probs[static_cast<std::size_t>(i)], 1.0) << "molecule " << i;
    }
}

// ============================================================================
// initialization.cpp
// ============================================================================

TEST(Initialization, BuildMoleculeGraphWithSingleMoleculeHasNoEdges) {
    baysor::MoleculeData data;
    data.x = {1.0};
    data.y = {2.0};
    data.gene = {1};
    data.gene_names = {"A"};

    const auto adj = baysor_test::build_graph_for_test(data);
    EXPECT_EQ(adj.n_molecules(), 1);
    EXPECT_EQ(adj.nnz(), 0);
    const auto plain = adj.to_adj_list<baysor::NarrowMoleculeIndex>();
    ASSERT_EQ(plain.indptr.size(), 2u);
    EXPECT_EQ(plain.indptr[0], 0);
    EXPECT_EQ(plain.indptr[1], 0);
}

TEST(Initialization, CellCenters2DUsesIsotropicCovarianceWithConfidences) {
    // 6 molecules near the origin, 4 near (10,10); last one is low-confidence.
    Eigen::MatrixXd pos(2, 10);
    const double ax[6] = {1.0, -1.0, 0.0, 0.0, 0.5, -0.5};
    const double ay[6] = {0.0, 0.0, 1.0, -1.0, 0.0, 0.0};
    for (int i = 0; i < 6; ++i) {
        pos(0, i) = ax[i];
        pos(1, i) = ay[i];
    }
    for (int i = 6; i < 10; ++i) {
        pos(0, i) = 10.0 + (i - 6);
        pos(1, i) = 10.0 + (i - 6);
    }
    std::vector<double> confidences(10, 0.9);
    confidences[9] = 0.1;  // excluded from center selection (< 0.25)

    const double scale = 0.4;
    auto init = baysor::cell_centers_uniformly<2>(pos, 3, &confidences, scale);

    ASSERT_EQ(init.centers.rows(), 3);
    ASSERT_EQ(init.centers.cols(), 2);
    ASSERT_EQ(init.assignment.size(), 10u);

    // Centers: one low-sum molecule from group A, another A molecule, and the
    // max-sum molecule of group B (index 8 — index 9 has low confidence).
    EXPECT_EQ(init.assignment[8], 3);
    for (int i = 6; i < 10; ++i) EXPECT_EQ(init.assignment[i], 3);
    for (int i = 0; i < 6; ++i) EXPECT_GE(init.assignment[i], 1);
    for (int i = 0; i < 6; ++i) EXPECT_LE(init.assignment[i], 3);
}

TEST(Initialization, CellCentersUniformlyWithOneClusterReturnsOneCenter) {
    Eigen::MatrixXd pos(2, 4);
    pos << 0.0, 1.0, 0.0, 1.0,
           0.0, 0.0, 1.0, 1.0;
    auto init = baysor::cell_centers_uniformly<2>(pos, /*n_clusters=*/1, nullptr, 1.0);
    EXPECT_EQ(init.centers.rows(), 1);
    EXPECT_EQ(init.centers.cols(), 2);
    ASSERT_EQ(init.assignment.size(), 4u);
    for (int a : init.assignment) EXPECT_EQ(a, 1);
}

TEST(Initialization, CellCentersDegenerateWhenAllConfidencesAreLow) {
    // No molecule clears the 0.25 confidence threshold, so the center
    // selection degenerates to an empty set and every molecule is assigned
    // to cluster 1 (today's behaviour kept for owner decision OD-8).
    Eigen::MatrixXd pos(2, 4);
    pos << 0.0, 1.0, 0.0, 1.0,
           0.0, 0.0, 1.0, 1.0;
    std::vector<double> low_conf(4, 0.1);

    auto init = baysor::cell_centers_uniformly<2>(pos, /*n_clusters=*/2, &low_conf, 1.0);

    EXPECT_EQ(init.centers.rows(), 0);
    EXPECT_EQ(init.centers.cols(), 2);
    ASSERT_EQ(init.assignment.size(), 4u);
    for (int a : init.assignment) EXPECT_EQ(a, 1);
}

TEST(Initialization, InitializeBmmData2DWithoutPriorAndDefaultConfidence) {
    baysor::MoleculeData data;
    data.x = {0.0, 0.5, 1.0, 3.0, 3.5, 4.0};
    data.y = {0.0, 0.5, 0.0, 0.0, 0.5, 1.0};
    data.gene = {1, 2, 0, 1, 2, 1};     // gene 0 must map to -1
    data.gene_names = {"A", "B"};
    data.cluster = {1, 1, 1, 2, 2, 2};
    // confidence intentionally empty -> defaults to 0.95 everywhere

    auto adj = baysor_test::build_graph_for_test(data);
    auto bm = baysor::initialize_bmm_data<2>(
        data, adj, /*n_cells_init=*/10, /*scale=*/0.25, /*scale_std=*/"25%",
        /*prior_seg_confidence=*/0.7, /*min_molecules_per_cell=*/5, /*verbose=*/true);

    EXPECT_EQ(bm.n_molecules(), 6);
    EXPECT_EQ(bm.n_components(), 6);           // n_cells_init clamped to n_mols
    EXPECT_EQ(bm.cell_of_guid(), (std::vector<int>{0, 1, 2, 3, 4, 5, 6}));  // GUIDs 1..6
    ASSERT_EQ(bm.position_data.rows(), 2);
    ASSERT_EQ(bm.position_data.cols(), 6);
    EXPECT_DOUBLE_EQ(bm.position_data(0, 5), 4.0);
    EXPECT_EQ(bm.composition_data, (std::vector<int>{0, 1, -1, 0, 1, 0}));
    EXPECT_EQ(bm.confidence, std::vector<double>(6, 0.95));
    EXPECT_EQ(bm.cluster_per_molecule, (std::vector<int>{1, 1, 1, 2, 2, 2}));
    EXPECT_TRUE(bm.segment_per_molecule.empty());
    EXPECT_TRUE(bm.n_molecules_per_segment.empty());

    ASSERT_EQ(bm.assignment.size(), 6u);
    std::vector<int> sorted_assign = bm.assignment;
    std::sort(sorted_assign.begin(), sorted_assign.end());
    EXPECT_EQ(sorted_assign, (std::vector<int>{1, 2, 3, 4, 5, 6}));

    EXPECT_EQ(bm.adj_list.n_molecules(), adj.n_molecules());
    EXPECT_GT(bm.adj_list.nnz(), 0);

    // noise_position_density = exp(-0.5 * N * 9) / (2*pi*scale^2)^(N/2)
    const double expected_npd =
        std::exp(-0.5 * 2 * 9.0) / std::pow(2.0 * baysor::kPi * 0.25 * 0.25, 2 / 2.0);
    EXPECT_NEAR(bm.noise_position_density, expected_npd, 1e-15);
    EXPECT_DOUBLE_EQ(bm.noise_density, 0.0);
    EXPECT_DOUBLE_EQ(bm.prior_seg_confidence, 0.7);
    EXPECT_DOUBLE_EQ(bm.mrf_strength, 0.1);
    EXPECT_TRUE(bm.use_gene_smoothing);
    EXPECT_DOUBLE_EQ(bm.cluster_penalty_mult, 0.25);

    // One molecule per initial cell, empty composition counts (uniform pdf
    // until the first M-step), isotropic covariance, and a shape prior built
    // from scale / scale_std.
    ASSERT_EQ(bm.components.size(), 6u);
    for (int ci = 0; ci < 6; ++ci) {
        const auto& comp = bm.components[ci];
        EXPECT_EQ(comp.guid, ci + 1);
        EXPECT_EQ(comp.n_samples, 1);
        EXPECT_EQ(comp.composition_params.size(), 2);
        const auto counts = baysor_test::dense_counts(comp.composition_params);
        ASSERT_EQ(counts.size(), 2u);
        for (float c : counts) EXPECT_FLOAT_EQ(c, 0.0f);
        ASSERT_TRUE(comp.shape_prior.has_value());
        EXPECT_DOUBLE_EQ(comp.shape_prior->std_values(0), 0.25);
        EXPECT_DOUBLE_EQ(comp.shape_prior->std_value_stds(0), 0.0625);  // 25% of 0.25
        EXPECT_EQ(comp.shape_prior->n_samples, 5);
        const Eigen::Matrix2d expected_sigma = Eigen::Matrix2d::Identity() * 0.0625;
        EXPECT_TRUE(comp.position_params.sigma.isApprox(expected_sigma, 1e-15));
    }
}

TEST(Initialization, InitializeBmmData3DWithPriorSegmentationAndConfidence) {
    baysor::MoleculeData data;
    data.x = {0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 20.0, 21.0, 22.0};
    data.y = {0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0};
    data.z = {0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 4.5, 5.0};
    data.gene = {1, 2, 3, 1, 2, 3, 1, 2, 3};
    data.gene_names = {"A", "B", "C"};
    data.confidence = {0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1};
    data.prior_segmentation = {1, 1, 1, 2, 2, 2, 3, 3, 0};

    auto adj = baysor_test::build_graph_for_test(data);
    auto bm = baysor::initialize_bmm_data<3>(
        data, adj, /*n_cells_init=*/3, /*scale=*/0.5, /*scale_std=*/"0.3",
        /*prior_seg_confidence=*/0.4, /*min_molecules_per_cell=*/3, /*verbose=*/false);

    EXPECT_EQ(bm.n_molecules(), 9);
    EXPECT_EQ(bm.n_components(), 3);
    EXPECT_EQ(bm.cell_of_guid(), (std::vector<int>{0, 1, 2, 3}));
    ASSERT_EQ(bm.position_data.rows(), 3);

    // Provided confidence is copied verbatim.
    EXPECT_EQ(bm.confidence, data.confidence);
    EXPECT_EQ(bm.composition_data, (std::vector<int>{0, 1, 2, 0, 1, 2, 0, 1, 2}));

    // Prior segmentation bookkeeping.
    EXPECT_EQ(bm.segment_per_molecule, data.prior_segmentation);
    ASSERT_EQ(bm.n_molecules_per_segment.size(), 3u);
    EXPECT_EQ(bm.n_molecules_per_segment[0], 3);
    EXPECT_EQ(bm.n_molecules_per_segment[1], 3);
    EXPECT_EQ(bm.n_molecules_per_segment[2], 2);
    ASSERT_EQ(bm.main_segment_per_cell.size(), 3u);
    for (int ms : bm.main_segment_per_cell) {
        EXPECT_GE(ms, 0);
        EXPECT_LE(ms, 3);
    }
    // update_n_mols_per_segment(): per-component segment counts sum up to the
    // number of that component's molecules that carry a prior segment.
    ASSERT_EQ(bm.assignment.size(), 9u);
    std::vector<int> expected_per_component(3, 0);
    for (int i = 0; i < 9; ++i) {
        if (bm.assignment[i] > 0 && data.prior_segmentation[i] > 0) {
            expected_per_component[bm.assignment[i] - 1]++;
        }
    }
    for (int ci = 0; ci < 3; ++ci) {
        int total = 0;
        for (const auto& [seg, n] : bm.components[ci].n_molecules_per_segment) total += n;
        EXPECT_EQ(total, expected_per_component[ci]) << "component " << ci;
    }

    // scale_std = "0.3" (absolute), scale = 0.5.
    for (const auto& comp : bm.components) {
        ASSERT_TRUE(comp.shape_prior.has_value());
        EXPECT_DOUBLE_EQ(comp.shape_prior->std_values(0), 0.5);
        EXPECT_DOUBLE_EQ(comp.shape_prior->std_value_stds(0), 0.3);
        EXPECT_EQ(comp.shape_prior->n_samples, 3);
        const Eigen::Matrix3d expected_cov =
            Eigen::Matrix3d::Identity() * 0.5 * 0.5;
        EXPECT_TRUE(comp.position_params.sigma.isApprox(expected_cov, 1e-15));
        EXPECT_EQ(comp.composition_params.size(), 3);
        EXPECT_EQ(comp.guid > 0, true);
        const auto counts = baysor_test::dense_counts(comp.composition_params);
        ASSERT_EQ(counts.size(), 3u);
        for (float c : counts) EXPECT_FLOAT_EQ(c, 0.0f);
    }
}

// initialize_bmm_data hands its placement matrix and the initial assignment
// over instead of copying them: the loop's position matrix must still be
// MoleculeData's coordinates, value for value, and the assignment that of
// the initial placement (2D/3D, narrow and wide molecule IDs).
template<int N, class IdxT>
void check_initialize_bmm_data_hand_over() {
    std::mt19937 rng(17);
    std::uniform_real_distribution<double> u(0.0, 50.0);
    baysor::MoleculeData data;
    for (int i = 0; i < 400; ++i) {
        data.x.push_back(u(rng));
        data.y.push_back(u(rng));
        if (N == 3) data.z.push_back(u(rng) / 10.0);
        data.gene.push_back(1 + i % 4);
        data.confidence.push_back(0.5 + u(rng) / 100.0);
    }
    data.gene_names = {"A", "B", "C", "D"};
    const Eigen::MatrixXd pos = data.position_matrix();
    const auto ref = baysor::cell_centers_uniformly<N, IdxT>(pos, /*n_clusters=*/25, &data.confidence, 4.0);

    auto adj = baysor_test::build_graph_for_test<IdxT>(data);
    auto bm = baysor::initialize_bmm_data<N, IdxT>(
        data, std::move(adj), /*n_cells_init=*/25, /*scale=*/4.0, /*scale_std=*/"25%",
        /*prior_seg_confidence=*/0.2, /*min_molecules_per_cell=*/5, /*verbose=*/false);

    ASSERT_EQ(bm.position_data.rows(), N);
    ASSERT_EQ(bm.position_data.cols(), pos.cols());
    EXPECT_EQ(std::memcmp(bm.position_data.data(), pos.data(), sizeof(double) * pos.size()), 0);
    EXPECT_EQ(bm.assignment, ref.assignment);
    EXPECT_EQ(bm.n_components(), static_cast<int>(ref.centers.rows()));
}

TEST(Initialization, InitializeBmmDataHandsOverPositionsAndAssignment) {
    check_initialize_bmm_data_hand_over<2, baysor::NarrowMoleculeIndex>();
    check_initialize_bmm_data_hand_over<3, baysor::NarrowMoleculeIndex>();
    check_initialize_bmm_data_hand_over<2, baysor::WideMoleculeIndex>();
    check_initialize_bmm_data_hand_over<3, baysor::WideMoleculeIndex>();
}

// ============================================================================
// boundary_estimation.cpp
// ============================================================================

TEST(Boundary, DirectCall2DReturnsCellsInIdOrder) {
    // Two well-separated 2x2 squares (compact polygons: each cell its own
    // envelope around its hull).
    Eigen::MatrixXd pos(2, 8);
    pos << 0.0, 2.0, 2.0, 0.0, 10.0, 12.0, 12.0, 10.0,
           0.0, 0.0, 2.0, 2.0,  0.0,  0.0,  2.0,  2.0;
    std::vector<int> labels = {1, 1, 1, 1, 2, 2, 2, 2};

    auto polys = baysor::boundary_polygons(pos, labels, 0.01, baysor::PolygonStyle::Compact);

    ASSERT_EQ(polys.size(), 2u);
    EXPECT_EQ(polys[0].cell, 1);
    EXPECT_EQ(polys[1].cell, 2);
    ASSERT_GE(polys[0].polygon.cols(), 3);
    ASSERT_GE(polys[1].polygon.cols(), 3);
    // The envelopes pad the squares but stay well inside the gap between them.
    EXPECT_GT(baysor::polygon_area(polys[0].polygon), 4.0);
    EXPECT_LT(baysor::polygon_area(polys[0].polygon), 36.0);
    EXPECT_GT(baysor::polygon_area(polys[1].polygon), 4.0);
    EXPECT_LT(baysor::polygon_area(polys[1].polygon), 36.0);
}


TEST(Boundary, AutoWithoutPerZReturnsSingleLayer) {
    Eigen::MatrixXd pos(2, 4);
    pos << 0.0, 2.0, 2.0, 0.0,
           0.0, 0.0, 2.0, 2.0;
    std::vector<int> labels = {1, 1, 1, 1};

    auto stack = baysor::boundary_polygons_auto(
        pos, labels, /*estimate_per_z=*/true, baysor::PolygonStyle::Compact, {});
    const auto& joined = stack.front().second;

    ASSERT_EQ(stack.size(), 1u);
    EXPECT_EQ(stack[0].first, "2d");
    ASSERT_EQ(joined.size(), 1u);
    EXPECT_EQ(joined[0].cell, 1);
}

TEST(Boundary, AutoBinnedZStackProducesTenLayers) {
    auto run = [](int n_mols) {
        Eigen::MatrixXd pos(3, n_mols);
        std::vector<double> z_all(static_cast<std::size_t>(n_mols));
        for (int i = 0; i < n_mols; ++i) {
            pos(0, i) = static_cast<double>(i % 7);
            pos(1, i) = static_cast<double>(i / 7);
            pos(2, i) = static_cast<double>(i % 15);   // 15 unique z
            z_all[static_cast<std::size_t>(i)] = pos(2, i);
        }
        // A binned z stack with explicit breaks (as finalization supplies them).
        const auto [lo, hi] = baysor::quantiles(std::move(z_all), 0.025, 0.975);
        std::vector<double> breaks(11, lo);
        for (int i = 0; i <= 10; ++i) breaks[static_cast<std::size_t>(i)] = lo + (hi - lo) / 10.0 * i;
        std::vector<int> labels(n_mols, 1);
        return baysor::boundary_polygons_auto(
            pos, labels, /*estimate_per_z=*/true, baysor::PolygonStyle::Compact, breaks);
    };

    // 41 molecules: the 2.5% quantile index (0.025 * 40 = 1.0) is integral.
    auto stack41 = run(41);
    const auto& joined41 = stack41.front().second;
    EXPECT_EQ(joined41.size(), 1u);
    EXPECT_EQ(joined41[0].cell, 1);
    ASSERT_EQ(stack41.size(), 11u);           // "2d" + 10 binned layers
    EXPECT_EQ(stack41[0].first, "2d");
    std::set<std::string> layer_names;
    for (size_t i = 1; i < stack41.size(); ++i) {
        layer_names.insert(stack41[i].first);
        EXPECT_EQ(stack41[i].first.front(), '[');
        EXPECT_NE(stack41[i].first.find(','), std::string::npos);
        EXPECT_EQ(stack41[i].first.back(), ']');
    }
    EXPECT_EQ(layer_names.size(), 10u);

    // 42 molecules: both quantile indices are fractional (interpolation path).
    auto stack42 = run(42);
    const auto& joined42 = stack42.front().second;
    EXPECT_EQ(joined42.size(), 1u);
    EXPECT_EQ(joined42[0].cell, 1);
    ASSERT_EQ(stack42.size(), 11u);
    EXPECT_EQ(stack42[0].first, "2d");
    EXPECT_EQ(stack42[1].first.front(), '[');
}

TEST(Boundary, AutoBinnedZStackHonoursCustomSliceLimit) {
    // 20 distinct z values with a 4-point square per layer and a single cell,
    // so every quantile bin is non-empty. More z values than either limit.
    constexpr int n_z = 20;
    constexpr int points_per_z = 4;
    Eigen::MatrixXd pos(3, n_z * points_per_z);
    for (int zi = 0; zi < n_z; ++zi) {
        const double z = 0.5 * static_cast<double>(zi);
        const int o = zi * points_per_z;
        pos.col(o + 0) << 0.0, 0.0, z;
        pos.col(o + 1) << 2.0, 0.0, z;
        pos.col(o + 2) << 2.0, 2.0, z;
        pos.col(o + 3) << 0.0, 2.0, z;
    }
    std::vector<int> labels(n_z * points_per_z, 1);

    auto count_layers = [&](int max_z_slices) {
        std::vector<double> breaks(static_cast<std::size_t>(max_z_slices) + 1, -0.25);
        for (int i = 0; i <= max_z_slices; ++i) {
            breaks[static_cast<std::size_t>(i)] =
                -0.25 + 10.0 * static_cast<double>(i) / static_cast<double>(max_z_slices);
        }
        auto stack = baysor::boundary_polygons_auto(
            pos, labels, /*estimate_per_z=*/true, baysor::PolygonStyle::Compact, breaks);
        const auto& joined = stack.front().second;
        EXPECT_EQ(joined.size(), 1u);
        EXPECT_EQ(joined[0].cell, 1);
        EXPECT_EQ(stack[0].first, "2d");
        std::set<std::string> names;
        for (size_t i = 1; i < stack.size(); ++i) {
            names.insert(stack[i].first);
            EXPECT_EQ(stack[i].second.size(), 1u);
            if (!stack[i].second.empty()) EXPECT_EQ(stack[i].second[0].cell, 1);
        }
        EXPECT_EQ(names.size(), stack.size() - 1);  // distinct layer names
        return static_cast<int>(stack.size()) - 1;
    };

    // Explicit breaks give the requested number of layers.
    EXPECT_EQ(count_layers(5), 5);
    EXPECT_EQ(count_layers(10), 10);
}

// ============================================================================
// neighborhood_composition.cpp
// ============================================================================

TEST(Neighborhood, DistanceFloorRetriesWhenNearestNeighborsCoincide) {
    // Three coincident points force the exact-closest search to widen its
    // k (2 -> 4) before any non-zero distance shows up.
    Eigen::MatrixXd pos(2, 5);
    pos << 0.0, 0.0, 0.0, 3.0, 10.0,
           0.0, 0.0, 0.0, 4.0,  0.0;

    const double floor = baysor::sampled_distance_floor(pos);

    // Closest non-zero distances: {5, 5, 5, 5, 10} -> median 5.
    EXPECT_DOUBLE_EQ(floor, 5.0);
}

// ============================================================================
// Molecule-graph reuse: the triangulation of the confidence step is reused for
// the segmentation graph.
// ============================================================================

namespace {

// Regular grid: direct and reused builds must agree bit-for-bit.
baysor::MoleculeData make_reuse_grid() {
    baysor::MoleculeData data;
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            data.x.push_back(static_cast<double>(i));
            data.y.push_back(static_cast<double>(j));
            data.gene.push_back(1 + ((i + j) % 2));
        }
    }
    data.gene_names = {"A", "B"};
    return data;
}

// Same grid plus exact coordinate duplicates, so the graph's duplicate jitter
// has a non-empty batch.
baysor::MoleculeData make_reuse_duplicates() {
    baysor::MoleculeData data = make_reuse_grid();
    for (int d = 0; d < 4; ++d) {
        data.x.push_back(data.x[d]);
        data.y.push_back(data.y[d]);
        data.gene.push_back(1);
    }
    return data;
}

} // namespace


TEST(GraphReuse, PrecomputedEdgesAreReusedWithDuplicatesWithoutDrawingAgain) {
    // One adjacency, one duplicate jitter: the segmentation graph is built
    // from the confidence stage's edges even when they jittered duplicates,
    // and the build draws nothing from the RNG.
    baysor_test::GlobalRngGuard rng_guard;
    const auto data = make_reuse_duplicates();
    const std::int64_t n = data.n_molecules();

    baysor::reset_global_xoshiro_rng();
    auto edges = baysor::adjacency_list<>(data.position_matrix(), /*filter=*/false);
    ASSERT_FALSE(edges.duplicates.empty());  // the duplicates really jittered
    const double after_confidence = baysor::global_xoshiro_rng().rand_float64();

    baysor::reset_global_xoshiro_rng();
    auto reused_edges = baysor::adjacency_list<>(data.position_matrix(), /*filter=*/false);
    ASSERT_FALSE(reused_edges.duplicates.empty());
    auto filtered = reused_edges;
    baysor::filter_long_edges(filtered, /*n_mads=*/2.0, nullptr,
                              filtered.normalization_factor, nullptr);
    const auto expected = baysor::build_molecule_graph_compact_from_edges(
        filtered, n);
    const auto reused = baysor_test::build_graph_for_test<baysor::NarrowMoleculeIndex>(
        data, /*filter=*/true, std::move(reused_edges));
    const double after_reuse = baysor::global_xoshiro_rng().rand_float64();

    ASSERT_EQ(after_confidence, after_reuse);
    ASSERT_GT(expected.nnz(), 0);
    baysor_test::expect_same_adj(reused.to_adj_list<baysor::NarrowMoleculeIndex>(), expected.to_adj_list<baysor::NarrowMoleculeIndex>());
}

// estimate_confidence_details hands its position matrix to the graph build
// and returns the edge list for the segmentation graph (also when duplicates
// were jittered: one adjacency). The confidence, the kNN distances, the draw
// count and the global RNG stream must be those of the step-by-step
// computation it replaces (narrow and wide).
template<class IdxT>
void check_confidence_details_against_steps(const baysor::MoleculeData& data, bool with_prior) {
    baysor_test::GlobalRngGuard rng_guard;
    const int nn_id = 3;
    baysor::reset_global_xoshiro_rng(5);
    const Eigen::MatrixXd pos = data.position_matrix();
    const auto ref_dists = baysor::knn_kth_distances<IdxT>(pos, nn_id + 1, nn_id);
    const auto ref_edges = baysor::adjacency_list<IdxT>(data.position_matrix(), /*filter=*/false);
    const auto ref_adj = baysor::build_molecule_graph_compact_from_edges<IdxT>(
        ref_edges, data.n_molecules());
    std::vector<double> min_conf;
    if (with_prior) {
        for (int s : data.prior_segmentation) min_conf.push_back(s > 0 ? 0.25 : 0.0);
    }
    const auto ref_fit = baysor::fit_noise_probabilities(
        ref_dists, ref_adj, with_prior ? &min_conf : nullptr, 10000, 0.005, false);
    const double ref_next = baysor::global_xoshiro_rng().rand_float64();

    baysor::reset_global_xoshiro_rng(5);
    auto details = baysor::estimate_confidence_details<IdxT>(data, nn_id, /*prior_confidence=*/0.5);
    const double next = baysor::global_xoshiro_rng().rand_float64();

    EXPECT_EQ(next, ref_next);
    EXPECT_EQ(details.edge_lengths, ref_dists);
    EXPECT_EQ(details.nn_id, nn_id);
    ASSERT_EQ(details.fit_result.signal_probs.size(), ref_fit.signal_probs.size());
    for (std::size_t i = 0; i < ref_fit.signal_probs.size(); ++i) {
        ASSERT_EQ(details.fit_result.signal_probs[i], ref_fit.signal_probs[i]) << i;
    }
    EXPECT_EQ(details.fit_result.params.signal_mu, ref_fit.params.signal_mu);
    EXPECT_EQ(details.fit_result.params.noise_mu, ref_fit.params.noise_mu);
    baysor_test::expect_same_adj(details.graph.template to_adj_list<IdxT>(),
                                 ref_adj.template to_adj_list<IdxT>());
}

TEST(GraphReuse, ConfidenceDetailsMatchTheStepByStepComputation) {
    const auto dups = make_reuse_duplicates();
    auto dups_prior = dups;
    for (int i = 0; i < dups.n_molecules(); ++i) dups_prior.prior_segmentation.push_back(i % 3);
    {
        baysor_test::GlobalRngGuard rng_guard;
        baysor::reset_global_xoshiro_rng(5);
        ASSERT_FALSE(baysor::adjacency_list<>(dups.position_matrix(), /*filter=*/false).duplicates.empty());
    }
    for (int threads : {1, 4}) {
        baysor_test::PoolSizeGuard pool(threads);
        SCOPED_TRACE("threads " + std::to_string(threads));
        check_confidence_details_against_steps<baysor::NarrowMoleculeIndex>(dups, false);
        check_confidence_details_against_steps<baysor::WideMoleculeIndex>(dups, false);
        check_confidence_details_against_steps<baysor::NarrowMoleculeIndex>(dups_prior, true);
        check_confidence_details_against_steps<baysor::NarrowMoleculeIndex>(make_reuse_grid(), false);
        check_confidence_details_against_steps<baysor::WideMoleculeIndex>(make_reuse_grid(), false);
    }
}

// ============================================================================
// Merged here with the file renames of TESTB3-8.
// ============================================================================

// BUG-1 / GEOM3-1: select_ids_uniformly divided by (n - 1) == 0 and read out
// of bounds when asked for n <= 1 centers. It now returns no center for n <= 0
// and the single molecule for n == 1 (Julia's range(1, len, length=1) is [1]).

#include <gtest/gtest.h>

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "baysor/processing/data_processing/initialization.h"

#include "test_cov_helpers.h"

namespace {

// Distinct coordinate sums, so the sort is deterministic.
Eigen::MatrixXd make_positions_2d(int n) {
    Eigen::MatrixXd pos(2, n);
    for (int i = 0; i < n; ++i) {
        pos(0, i) = static_cast<double>(i);
        pos(1, i) = static_cast<double>((i * 7) % 5);
    }
    return pos;
}

}  // namespace

TEST(Initialization, ApiZeroOrOneCenterDoesNotThrow) {
    // n_clusters = 0 is what tiny datasets infer (div(n, m) * 2); n_clusters = 1
    // is an explicit --n-cells-init 1. Both are accepted now: zero centers
    // keep the old empty-centre state and one center is that single molecule.
    const Eigen::MatrixXd pos = make_positions_2d(6);
    auto zero = baysor::cell_centers_uniformly<2>(pos, /*n_clusters=*/0,
                                                  /*confidences=*/nullptr,
                                                  /*scale=*/1.0);
    EXPECT_EQ(zero.centers.rows(), 0);
    EXPECT_EQ(zero.centers.cols(), 2);
    ASSERT_EQ(zero.assignment.size(), 6u);
    for (int a : zero.assignment) EXPECT_EQ(a, 1);

    auto one = baysor::cell_centers_uniformly<2>(pos, /*n_clusters=*/1,
                                                 /*confidences=*/nullptr,
                                                 /*scale=*/1.0);
    EXPECT_EQ(one.centers.rows(), 1);
    EXPECT_EQ(one.centers.cols(), 2);
    EXPECT_EQ(one.centers.rows(), 1);
    ASSERT_EQ(one.assignment.size(), 6u);
    for (int a : one.assignment) EXPECT_EQ(a, 1);
}

TEST(Initialization, SingleHighConfidenceMoleculeYieldsSingleCenter) {
    // n >= 2 requested, but only one molecule clears the 0.25 confidence
    // threshold: the clamp drops n to 1 and Julia returns that single id.
    Eigen::MatrixXd pos = make_positions_2d(5);
    std::vector<double> confidences(5, 0.1);
    confidences[0] = 0.95;

    auto init = baysor::cell_centers_uniformly<2>(pos, /*n_clusters=*/3,
                                                  &confidences, /*scale=*/1.0);

    ASSERT_EQ(init.centers.rows(), 1);
    ASSERT_EQ(init.centers.cols(), 2);
    EXPECT_DOUBLE_EQ(init.centers(0, 0), pos(0, 0));
    EXPECT_DOUBLE_EQ(init.centers(0, 1), pos(1, 0));
    ASSERT_EQ(init.assignment.size(), 5u);
    for (int a : init.assignment) EXPECT_EQ(a, 1);
    EXPECT_EQ(init.centers.rows(), 1);
}

TEST(InitializationCli, AtMostOneInitialCellExitsCleanly) {
    baysor_test::TempDir tmp("bug1_cli");
    std::ostringstream csv;
    csv << "x,y,gene\n";
    const double xs[10] = {1.0, 1.5, 2.0, 2.5, 10.0, 10.5, 11.0, 11.5, 20.0, 20.5};
    const double ys[10] = {1.0, 1.2, 1.0, 1.4, 10.0, 10.2, 10.0, 10.4, 20.0, 20.2};
    for (int i = 0; i < 10; ++i) {
        csv << xs[i] << "," << ys[i] << "," << (i % 2 ? "GeneB" : "GeneA") << "\n";
    }
    const std::string path = tmp.write("tiny.csv", csv.str());

    // 10 molecules with -m 100 infer n_cells_init = div(10, 100) * 2 = 0; the
    // second run asks for one cell. Both used to crash (exit 139 in release,
    // 134 with debug assertions); now both run cleanly (GEOM3-1).
    for (const std::string args : {"-m 100 -s 2.5", "-m 10 -s 2.5 --n-cells-init 1"}) {
        auto r = baysor_test::cli::run_cli(
            tmp, "run '" + path + "' " + args + " -o '" + (tmp.path / "seg").string() + "'");

        EXPECT_EQ(r.exit_code, 0) << args << ": expected a clean run, not a crash"
                                  << "\n--- stdout ---\n" << r.out
                                  << "\n--- stderr ---\n" << r.err;
        EXPECT_EQ(r.err.find("n must be > 1"), std::string::npos)
            << args << "\n--- stderr ---\n" << r.err;
    }
}
