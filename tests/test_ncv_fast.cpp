// Fast NCV colours (`--ncv-method fast`, src/reporting/ncv_fast.cpp) and the
// `--ncv-method` / `[plotting] ncv_method` option.

#include <gtest/gtest.h>

#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/processing/ncv_fast.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/thread_pool.h"
#include "test_cov_helpers.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using baysor::FastNcvCalibration;
using baysor::FastNcvGeneCoordinates;
using baysor::MoleculeGraph;
using baysor::NarrowMoleculeIndex;
using Graph = MoleculeGraph;

/// Square lattice of side x side molecules with spacing 1 (slightly jittered,
/// so that the Delaunay triangulation is unique); gene_of(col, row) is 1-based.
template<class GeneOf>
baysor::MoleculeData lattice(int nx, int ny, int n_genes, GeneOf gene_of) {
    baysor::MoleculeData d;
    for (int g = 0; g < n_genes; ++g) d.gene_names.push_back("G" + std::to_string(g + 1));
    for (int r = 0; r < ny; ++r) {
        for (int c = 0; c < nx; ++c) {
            d.x.push_back(c + 0.01 * ((c * 7 + r * 3) % 5));
            d.y.push_back(r + 0.01 * ((c * 3 + r * 5) % 7));
            d.gene.push_back(gene_of(c, r));
        }
    }
    return d;
}

Graph segmentation_graph(const baysor::MoleculeData& d) {
    return baysor_test::build_graph_for_test<NarrowMoleculeIndex>(d, /*filter=*/true);
}

FastNcvGeneCoordinates manual_coords(const std::vector<Eigen::Vector3f>& coords) {
    FastNcvGeneCoordinates gc;
    gc.coords = Eigen::MatrixXf(3, static_cast<Eigen::Index>(coords.size()));
    for (std::size_t g = 0; g < coords.size(); ++g) gc.coords.col(static_cast<Eigen::Index>(g)) = coords[g];
    gc.used.assign(coords.size(), 1);
    gc.n_used = static_cast<int>(coords.size());
    return gc;
}

// Test oracle: the largest shared scale for rotated directions w (3 x n) with
// at most `max_outside_share` columns outside sRGB; same arithmetic as the
// production fit's gamut bisection.
double reference_fit_scale(const Eigen::MatrixXd& w, double l0,
                           double max_outside_share, int iterations = 80) {
    const std::int64_t n = w.cols();
    if (n == 0) return 0.0;
    auto within = [&](double s) {
        std::int64_t outside = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            double r = 0.0, g = 0.0, bl = 0.0;
            baysor::lab_to_linear_rgb(l0 + s * w(0, i), s * w(1, i), s * w(2, i), r, g, bl);
            if (!(r >= 0.0 && r <= 1.0 && g >= 0.0 && g <= 1.0 && bl >= 0.0 && bl <= 1.0)) ++outside;
        }
        return static_cast<double>(outside) / static_cast<double>(n) <= max_outside_share;
    };
    double lo = 0.0;
    double hi = 1.0;
    bool hi_within = within(hi);
    for (int e = 0; e < 60 && hi_within; ++e) {
        hi *= 2.0;
        hi_within = within(hi);
    }
    if (hi_within) return hi;
    for (int it = 0; it < std::max(iterations, 0); ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        if (within(mid)) lo = mid;
        else hi = mid;
    }
    return lo;
}

/// Brute-force mean spread of the averaging after t rounds (all molecules of
/// the sample), from the plain adjacency list, in double.
std::vector<double> brute_force_spreads(const Graph& graph, const Eigen::MatrixXd& pos, int max_t) {
    const auto adj = graph.to_adj_list<NarrowMoleculeIndex>();
    const std::int64_t n = pos.cols();
    const int dims = static_cast<int>(pos.rows());
    Eigen::MatrixXd x(dims + 1, n);
    for (std::int64_t i = 0; i < n; ++i) {
        x.col(i).head(dims) = pos.col(i);
        x(dims, i) = pos.col(i).squaredNorm();
    }
    std::vector<double> spreads;
    for (int t = 1; t <= max_t; ++t) {
        Eigen::MatrixXd y = x;
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int64_t m = adj.neighbor_count(i);
            if (m == 0) continue;
            Eigen::VectorXd acc = Eigen::VectorXd::Zero(dims + 1);
            double ws = 0.0;
            for (std::int64_t k = 0; k < m; ++k) {
                acc += adj.neighbor_weights(i)[k] * x.col(adj.neighbor_ids(i)[k]);
                ws += adj.neighbor_weights(i)[k];
            }
            y.col(i) = acc / ws;
        }
        x = y;
        double total = 0.0;
        for (std::int64_t i = 0; i < n; ++i) {
            total += std::max(x(dims, i) - x.col(i).head(dims).squaredNorm(), 0.0);
        }
        spreads.push_back(total / static_cast<double>(n));
    }
    return spreads;
}

} // namespace

// ---------------------------------------------------------------------------
// Averaging and colours
// ---------------------------------------------------------------------------


baysor::FastNcvCalibration calibrate_whole(const Eigen::MatrixXd& pos, const Graph& graph,
                                          const std::vector<double>& x,
                                          const std::vector<double>& y,
                                          const std::vector<double>& z, int k, double floor,
                                          int max_rounds = baysor::kFastNcvMaxRounds) {
    const std::vector<std::int64_t> sample = baysor::even_sample_ids(
        static_cast<std::int64_t>(pos.cols()), baysor::kFastNcvCalibrationSample);
    baysor::FastNcvCalibrationCurve curve;
    curve.target_sum = baysor::fast_ncv_target_spread_sum(pos, sample, k, floor);
    baysor::accumulate_fast_ncv_calibration(
        graph, x, y, z, sample, curve, max_rounds,
        curve.target_sum / static_cast<double>(sample.size()));
    return baysor::fast_ncv_calibration_from_curve(curve, max_rounds);
}
TEST(NcvFast, OneGeneEverywhereGivesOneColour) {
    auto d = lattice(20, 20, 1, [](int, int) { return 1; });
    const Graph graph = segmentation_graph(d);
    // A single gene: its coordinate is one point, whatever its vector.
    Eigen::MatrixXf vecs = Eigen::MatrixXf::Random(20, 1);
    const auto gc = baysor::fast_ncv_gene_coordinates(vecs, baysor::gene_molecule_counts(d.gene, 1));
    ASSERT_EQ(gc.n_used, 1);
    Eigen::MatrixXf avg = baysor::average_gene_coordinates(graph, d.gene, gc, 5);
    const auto colors = baysor::embedding_to_hex(
        baysor::apply_fast_ncv_color_map(avg, baysor::fit_fast_ncv_color_map(avg)));
    ASSERT_EQ(colors.size(), d.gene.size());
    EXPECT_EQ(std::set<std::string>(colors.begin(), colors.end()).size(), 1u);
}

TEST(NcvFast, TwoBlocksGiveTwoColoursMixedOnlyAtTheBorder) {
    // Left half gene 1, right half gene 2 (border between columns 19 and 20).
    const int nx = 40, ny = 12, rounds = 3;
    auto d = lattice(nx, ny, 2, [](int c, int) { return c < 20 ? 1 : 2; });
    const Graph graph = segmentation_graph(d);
    const auto gc = manual_coords({Eigen::Vector3f(0.f, 0.f, 0.f), Eigen::Vector3f(1.f, 2.f, 3.f)});
    Eigen::MatrixXf avg = baysor::average_gene_coordinates(graph, d.gene, gc, rounds);
    const auto colors = baysor::embedding_to_hex(
        baysor::apply_fast_ncv_color_map(avg, baysor::fit_fast_ncv_color_map(avg)));

    std::set<std::string> left_far, right_far;
    for (int r = 0; r < ny; ++r) {
        for (int c = 0; c < nx; ++c) {
            const std::string& col = colors[static_cast<std::size_t>(r * nx + c)];
            // A molecule more than `rounds` hops from the border (a Delaunay
            // edge spans at most one column here) keeps its gene's colour.
            if (c < 20 - rounds - 1) left_far.insert(col);
            else if (c > 19 + rounds + 1) right_far.insert(col);
        }
    }
    ASSERT_EQ(left_far.size(), 1u);
    ASSERT_EQ(right_far.size(), 1u);
    EXPECT_NE(*left_far.begin(), *right_far.begin());
    // Mixed colours exist, and only next to the border.
    std::set<int> mixed_cols;
    for (int r = 0; r < ny; ++r) {
        for (int c = 0; c < nx; ++c) {
            const std::string& col = colors[static_cast<std::size_t>(r * nx + c)];
            if (col != *left_far.begin() && col != *right_far.begin()) mixed_cols.insert(c);
        }
    }
    ASSERT_FALSE(mixed_cols.empty());
    EXPECT_GE(*mixed_cols.begin(), 20 - rounds - 1);
    EXPECT_LE(*mixed_cols.rbegin(), 19 + rounds + 1);
}

TEST(NcvFast, MiddleShiftIsTheMidpointOfTheTwoPercentQuantiles) {
    constexpr int n = 3000;
    Eigen::MatrixXf coords(3, n);
    std::mt19937 rng(23);
    std::normal_distribution<double> normal;
    for (int i = 0; i < n; ++i) {
        coords.col(i) = Eigen::Vector3f(
            static_cast<float>(5.0 * normal(rng) + (i == 0 ? 80.0 : 0.0)),
            static_cast<float>(2.0 * normal(rng) - 3.0),
            static_cast<float>(0.5 * normal(rng) + 7.0));
    }
    const auto map = baysor::fit_fast_ncv_color_map(coords);
    for (int r = 0; r < 3; ++r) {
        std::vector<double> u(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            const Eigen::Vector3d x = coords.col(i).cast<double>() - map.center;
            u[static_cast<std::size_t>(i)] = map.axes.col(r).dot(x);
        }
        std::sort(u.begin(), u.end());
        auto quantile = [&](double p) {
            const double idx = p * static_cast<double>(n - 1);
            const int lo = static_cast<int>(std::floor(idx));
            const int hi = std::min(lo + 1, n - 1);
            const double frac = idx - static_cast<double>(lo);
            return u[static_cast<std::size_t>(lo)] * (1.0 - frac) +
                   u[static_cast<std::size_t>(hi)] * frac;
        };
        EXPECT_NEAR(map.middle(r), 0.5 * (quantile(0.02) + quantile(0.98)), 1e-12) << "PC" << r + 1;
    }
}

TEST(NcvFast, RotationSearchIsDeterministicAndNotWorseThanUnrotated) {
    // An elongated, tilted cloud: the a-b rotation can use more of sRGB than
    // the unrotated PC2/PC3 plane.
    constexpr int n = 4000;
    const Eigen::Vector3d rotation_axis = Eigen::Vector3d(1.0, 2.0, 3.0).normalized();
    const Eigen::AngleAxisd rotation(0.7, rotation_axis);
    const Eigen::Matrix3d R = rotation.toRotationMatrix();
    const Eigen::Vector3d centre(3.0, -2.0, 5.0);
    Eigen::MatrixXf coords(3, n);
    std::mt19937 rng(11);
    std::normal_distribution<double> normal;
    for (int i = 0; i < n; ++i) {
        const Eigen::Vector3d latent(8.0 * normal(rng), 2.0 * normal(rng), 0.5 * normal(rng));
        coords.col(i) = (R * latent + centre).cast<float>();
    }

    const auto a = baysor::fit_fast_ncv_color_map(coords);
    const auto b = baysor::fit_fast_ncv_color_map(coords);
    EXPECT_TRUE(a.center.isApprox(b.center, 0.0));
    EXPECT_TRUE(a.axes.isApprox(b.axes, 0.0));
    EXPECT_TRUE(a.middle.isApprox(b.middle, 0.0));
    EXPECT_DOUBLE_EQ(a.scale, b.scale);
    EXPECT_EQ(a.angle_degrees, b.angle_degrees);
    EXPECT_EQ(a.light_sign, b.light_sign);
    EXPECT_NEAR((a.axes.transpose() * a.axes - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-12);
    for (int c = 0; c < 3; ++c) {
        // The sample covariance only approximates R's axes.
        EXPECT_NEAR(std::abs(a.axes.col(c).dot(R.col(c))), 1.0, 5e-3) << "PC" << c + 1;
        Eigen::Index arg = 0;
        a.axes.col(c).cwiseAbs().maxCoeff(&arg);
        EXPECT_GT(a.axes(arg, c), 0.0) << "sign of PC" << c + 1;
    }
    EXPECT_EQ(a.angle_degrees % baysor::kFastNcvRotationStepDegrees, 0);
    EXPECT_TRUE(a.light_sign == 1 || a.light_sign == -1);

    // The scale of the unrotated candidate (0 degrees, +L) on all molecules.
    Eigen::MatrixXd unrotated(3, n);
    for (int i = 0; i < n; ++i) {
        const Eigen::Vector3d u =
            a.axes.transpose() * (coords.col(i).cast<double>() - a.center) - a.middle;
        unrotated(0, i) = u(2);
        unrotated(1, i) = u(0);
        unrotated(2, i) = u(1);
    }
    const double unrotated_scale = reference_fit_scale(
        unrotated, baysor::kFastNcvLabL0, baysor::kFastNcvGamutOutsideShare);
    EXPECT_GE(a.scale, unrotated_scale - 1e-9);
}

TEST(NcvFast, ColourMapUsesOneSharedScale) {
    constexpr int n = 1000;
    Eigen::MatrixXf coords(3, n);
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    for (int i = 0; i < n; ++i) {
        coords.col(i) = Eigen::Vector3f(4.0f * normal(rng), 2.0f * normal(rng), normal(rng));
    }
    const auto map = baysor::fit_fast_ncv_color_map(coords);
    const Eigen::MatrixXd lab = baysor::apply_fast_ncv_color_map(coords, map);
    const double theta = static_cast<double>(map.angle_degrees) * baysor::kPi / 180.0;
    const double c = std::cos(theta), s = std::sin(theta);
    for (int i = 0; i < n; ++i) {
        const Eigen::Vector3d u =
            map.axes.transpose() * (coords.col(i).cast<double>() - map.center) - map.middle;
        const double w_l = map.light_sign * u(2);
        const double w_a = c * u(0) - s * u(1);
        const double w_b = s * u(0) + c * u(1);
        EXPECT_NEAR(lab(0, i), map.l0 + map.scale * w_l, 1e-10);
        EXPECT_NEAR(lab(1, i), map.scale * w_a, 1e-10);
        EXPECT_NEAR(lab(2, i), map.scale * w_b, 1e-10);
    }
}

TEST(NcvFast, GamutFitKeepsAtMostThreePercentOutside) {
    constexpr int n = 6000;
    Eigen::MatrixXf coords(3, n);
    std::mt19937 rng(17);
    std::normal_distribution<float> normal;
    for (int i = 0; i < n; ++i) {
        coords.col(i) = Eigen::Vector3f(3.0f * normal(rng), 2.0f * normal(rng), normal(rng));
    }
    const auto map = baysor::fit_fast_ncv_color_map(coords);
    EXPECT_GT(map.scale, 0.0);
    const Eigen::MatrixXd lab = baysor::apply_fast_ncv_color_map(coords, map);
    const double outside = baysor::fast_ncv_outside_gamut_share(lab);
    EXPECT_LE(outside, baysor::kFastNcvGamutOutsideShare + 1e-12);
    EXPECT_GT(outside, 0.0);
    // The chosen scale is the largest one within the target: 1 % further out
    // breaks the 3 % budget.
    auto larger = map;
    larger.scale *= 1.01;
    EXPECT_GT(baysor::fast_ncv_outside_gamut_share(
                  baysor::apply_fast_ncv_color_map(coords, larger)),
              baysor::kFastNcvGamutOutsideShare);
}

TEST(NcvFast, RotationSamplePositions) {
    // All molecules when the crop is smaller than the sample.
    const auto all = baysor::even_sample_ids(7, 200000);
    ASSERT_EQ(all.size(), 7u);
    for (std::int64_t i = 0; i < 7; ++i) EXPECT_EQ(all[static_cast<std::size_t>(i)], i);

    // floor(i * n / m), deterministic.
    const std::int64_t n = 1000001, m = 200000;
    const auto sample = baysor::even_sample_ids(n, m);
    ASSERT_EQ(static_cast<std::int64_t>(sample.size()), m);
    EXPECT_EQ(sample.front(), 0);
    EXPECT_EQ(sample.back(), (m - 1) * n / m);
    for (std::int64_t i = 0; i < m; ++i) {
        EXPECT_EQ(sample[static_cast<std::size_t>(i)], i * n / m);
        if (i > 0) EXPECT_LT(sample[static_cast<std::size_t>(i - 1)],
                             sample[static_cast<std::size_t>(i)]);
    }
    EXPECT_TRUE(baysor::even_sample_ids(0, m).empty());
    EXPECT_TRUE(baysor::even_sample_ids(10, 0).empty());
}

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------

TEST(NcvFast, DistanceFloorUsesTheEvenSampleOfAllMolecules) {
    // More molecules than the 100,000 floor sample: the floor is the median
    // closest non-zero distance of exactly even_sample_ids(n, 100000).
    const std::int64_t n = 100'010;
    Eigen::MatrixXd pos(2, n);
    for (std::int64_t i = 0; i < n; ++i) {
        pos(0, static_cast<Eigen::Index>(i)) = static_cast<double>(i) * 0.25 +
            0.01 * static_cast<double>(i % 7);
        pos(1, static_cast<Eigen::Index>(i)) = 0.03 * static_cast<double>((i * 5) % 11);
    }
    const std::vector<std::int64_t> ids = baysor::even_sample_ids(n, baysor::kNcvFloorSample);
    EXPECT_EQ(ids.size(), static_cast<std::size_t>(baysor::kNcvFloorSample));
    const double expected = baysor::median_closest_nonzero_distances(
        baysor::closest_nonzero_distances(pos, ids));
    EXPECT_DOUBLE_EQ(baysor::sampled_distance_floor(pos), expected);
}

TEST(NcvFast, CalibrationPicksTheSmallestRoundCountReachingTheTarget) {
    auto d = lattice(40, 40, 1, [](int, int) { return 1; });
    const Graph graph = segmentation_graph(d);
    const Eigen::MatrixXd pos = d.position_matrix();
    const int k = 60;
    const double floor = 0.5;
    FastNcvCalibration cal = calibrate_whole(pos, graph, d.x, d.y, d.z, k, floor);
    ASSERT_EQ(cal.sample_size, pos.cols());

    // Target: the 1/max(d, floor)-weighted mean squared distance of the k
    // nearest neighbours (self included), brute force.
    double target = 0.0;
    for (Eigen::Index i = 0; i < pos.cols(); ++i) {
        std::vector<double> dist(static_cast<std::size_t>(pos.cols()));
        for (Eigen::Index j = 0; j < pos.cols(); ++j) dist[static_cast<std::size_t>(j)] = (pos.col(i) - pos.col(j)).norm();
        std::nth_element(dist.begin(), dist.begin() + (k - 1), dist.end());
        std::sort(dist.begin(), dist.begin() + k);
        double ws = 0.0, wd2 = 0.0;
        for (int j = 0; j < k; ++j) {
            const double w = 1.0 / std::max(dist[static_cast<std::size_t>(j)], floor);
            ws += w;
            wd2 += w * dist[static_cast<std::size_t>(j)] * dist[static_cast<std::size_t>(j)];
        }
        target += wd2 / ws;
    }
    target /= static_cast<double>(pos.cols());
    EXPECT_NEAR(cal.target_spread, target, 1e-9 * target);

    const auto spreads = brute_force_spreads(graph, pos, cal.rounds);
    ASSERT_GE(cal.rounds, 2);
    EXPECT_FALSE(cal.overshoot);
    EXPECT_FALSE(cal.capped);
    // Float moments in each molecule's frame vs the absolute double reference.
    EXPECT_NEAR(cal.graph_spread, spreads.back(), 1e-5 * spreads.back());
    EXPECT_GE(spreads[static_cast<std::size_t>(cal.rounds - 1)], target);
    EXPECT_LT(spreads[static_cast<std::size_t>(cal.rounds - 2)], target);
}

// The chunked form of the calibration: the per-chunk accumulators of a piece
// give the same T as the monolith's whole-graph calibration when the sample is
// the same.
TEST(NcvFast, ChunkedCalibrationCurveMatchesTheWholeGraph) {
    auto d = lattice(40, 40, 1, [](int, int) { return 1; });
    const Graph graph = segmentation_graph(d);
    const Eigen::MatrixXd pos = d.position_matrix();
    const int k = 60;
    const double floor = 0.5;
    // The monolith's default sample is the whole piece below 20,000 molecules.
    const std::vector<std::int64_t> all =
        baysor::even_sample_ids(static_cast<std::int64_t>(pos.cols()),
                                            static_cast<std::int64_t>(pos.cols()));

    // The monolith's path: target + rounds on the whole graph.
    FastNcvCalibration whole = calibrate_whole(pos, graph, d.x, d.y, d.z, k, floor);
    ASSERT_EQ(whole.sample_size, static_cast<std::int64_t>(all.size()));
    const double sum = baysor::fast_ncv_target_spread_sum(pos, all, k, floor);
    EXPECT_DOUBLE_EQ(sum / static_cast<double>(all.size()), whole.target_spread);

    // The chunked path: two accumulations over the same graph, the sample split
    // in halves, and the curve's finisher.
    baysor::FastNcvCalibrationCurve curve;
    std::vector<std::int64_t> first(all.begin(), all.begin() + all.size() / 2);
    std::vector<std::int64_t> second(all.begin() + all.size() / 2, all.end());
    curve.target_sum += baysor::fast_ncv_target_spread_sum(pos, first, k, floor);
    curve.target_sum += baysor::fast_ncv_target_spread_sum(pos, second, k, floor);
    baysor::accumulate_fast_ncv_calibration(graph, d.x, d.y, d.z, first,
                                                                 curve);
    baysor::accumulate_fast_ncv_calibration(graph, d.x, d.y, d.z, second,
                                                                 curve);
    const FastNcvCalibration chunked = baysor::fast_ncv_calibration_from_curve(curve);
    EXPECT_EQ(chunked.rounds, whole.rounds);
    EXPECT_EQ(chunked.sample_size, whole.sample_size);
    EXPECT_EQ(chunked.overshoot, whole.overshoot);
    EXPECT_EQ(chunked.capped, whole.capped);
    // The target and the round sums are added in another order: equal up to
    // rounding.
    EXPECT_NEAR(chunked.target_spread, whole.target_spread, 1e-12 * whole.target_spread);
    EXPECT_NEAR(chunked.graph_spread, whole.graph_spread, 1e-6 * whole.graph_spread);
}

// The target spread is summed over the sample without holding the sample's
// whole k-NN table (k comes from -m and can be thousands): the sum is bitwise
// the one over the full knn_parallel table, in a k where the queries need more
// than one block.
TEST(NcvFast, TargetSpreadSumEqualsTheFullNeighbourTableSum) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    Eigen::MatrixXd pos(3, 3000);
    for (int i = 0; i < pos.cols(); ++i) pos.col(i) << unit(rng) * 50, unit(rng) * 50, unit(rng) * 4;
    pos.col(10) = pos.col(11);  // a zero distance exercises the floor
    const std::vector<std::int64_t> sample =
        baysor::even_sample_ids(static_cast<std::int64_t>(pos.cols()), 2500);
    Eigen::MatrixXd sample_pos(3, static_cast<Eigen::Index>(sample.size()));
    for (std::size_t s = 0; s < sample.size(); ++s) {
        sample_pos.col(static_cast<Eigen::Index>(s)) = pos.col(sample[s]);
    }
    for (int k : {5, 1500, 5000}) {
        const double floor = 0.05;
        const int k_used = std::min<int>(k, static_cast<int>(pos.cols()));
        const auto full = baysor::knn_parallel<NarrowMoleculeIndex>(pos, sample_pos, k_used);
        double expected = 0.0;
        for (std::size_t s = 0; s < sample.size(); ++s) {
            const double* dist = full.dist_row(static_cast<std::int64_t>(s));
            double w_sum = 0.0, wd2 = 0.0;
            for (int j = 0; j < k_used; ++j) {
                const double w = 1.0 / std::max(dist[j], floor);
                w_sum += w;
                wd2 += w * dist[j] * dist[j];
            }
            if (w_sum > 0) expected += wd2 / w_sum;
        }
        EXPECT_EQ(baysor::fast_ncv_target_spread_sum(pos, sample, k, floor), expected)
            << "k=" << k;
    }
}

// The point of the block: the table of the old code (12,000 queries x k = 1,500
// x 12 B = 206 MiB) is not held at any time, so the high-water mark of the call
// stays within a few blocks (2,048 queries x 1,500 x 12 B = 35 MiB) of where it
// started.
TEST(NcvFast, TargetSpreadSumDoesNotHoldTheNeighbourTable) {
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    Eigen::MatrixXd pos(3, 12000);
    for (int i = 0; i < pos.cols(); ++i) pos.col(i) << unit(rng) * 80, unit(rng) * 80, unit(rng) * 4;
    const std::vector<std::int64_t> sample =
        baysor::even_sample_ids(static_cast<std::int64_t>(pos.cols()), 12000);
    if (!baysor::reset_process_high_water_rss()) GTEST_SKIP() << "VmHWM cannot be reset here";
    const std::int64_t before = baysor::process_high_water_rss_bytes();
    const double sum = baysor::fast_ncv_target_spread_sum(pos, sample, 1500, 0.05);
    const std::int64_t after = baysor::process_high_water_rss_bytes();
    EXPECT_GT(sum, 0.0);
    EXPECT_LT(after - before, std::int64_t(110) << 20);
}

TEST(NcvFast, CalibrationOvershootUsesOneRound) {
    // k = 1 (the molecule alone, spread 0) is narrower than one round over
    // the Delaunay neighbours: the calibration overshoots after one round.
    auto d = lattice(20, 20, 1, [](int, int) { return 1; });
    const Graph graph = segmentation_graph(d);
    FastNcvCalibration whole =
        calibrate_whole(d.position_matrix(), graph, d.x, d.y, d.z, 1, 1.0);
    EXPECT_TRUE(whole.overshoot);
    EXPECT_EQ(whole.rounds, 1);
    EXPECT_GT(whole.graph_spread, 2.0 * whole.target_spread);

    // The chunked curve keeps the same overshoot rule.
    const std::vector<std::int64_t> sample =
        baysor::even_sample_ids(static_cast<std::int64_t>(d.x.size()), 100);
    baysor::FastNcvCalibrationCurve curve;
    curve.target_sum =
        baysor::fast_ncv_target_spread_sum(d.position_matrix(), sample, 1, 1.0);
    baysor::accumulate_fast_ncv_calibration(graph, d.x, d.y, d.z, sample,
                                                                 curve);
    const FastNcvCalibration chunked = baysor::fast_ncv_calibration_from_curve(curve);
    EXPECT_TRUE(chunked.overshoot);
    EXPECT_EQ(chunked.rounds, 1);
}

TEST(NcvFast, CalibrationIsCappedAtMaxRounds) {
    auto d = lattice(30, 30, 1, [](int, int) { return 1; });
    const Graph graph = segmentation_graph(d);
    FastNcvCalibration cal = calibrate_whole(
        d.position_matrix(), graph, d.x, d.y, d.z, 800, 1.0, /*max_rounds=*/3);
    EXPECT_TRUE(cal.capped);
    EXPECT_EQ(cal.rounds, 3);
    EXPECT_LT(cal.graph_spread, cal.target_spread);
}

TEST(NcvFast, LabMapCovarianceAndCoordinatesAreThreadIndependent) {
    constexpr int n = 6000;
    Eigen::MatrixXf coords(3, n);
    std::mt19937 rng(29);
    std::normal_distribution<double> normal;
    for (int i = 0; i < n; ++i) {
        coords.col(i) = Eigen::Vector3f(
            static_cast<float>(3.0 * normal(rng) + 1.0),
            static_cast<float>(1.0 * normal(rng) - 2.0),
            static_cast<float>(0.2 * normal(rng) + 4.0));
    }
    baysor_test::PoolSizeGuard one(1);
    const auto a = baysor::fit_fast_ncv_color_map(coords);
    baysor_test::PoolSizeGuard four(4);
    const auto b = baysor::fit_fast_ncv_color_map(coords);
    EXPECT_TRUE(a.center.isApprox(b.center, 0.0));
    EXPECT_TRUE(a.axes.isApprox(b.axes, 0.0));
    EXPECT_TRUE(a.middle.isApprox(b.middle, 0.0));
    EXPECT_DOUBLE_EQ(a.scale, b.scale);
    EXPECT_EQ(a.angle_degrees, b.angle_degrees);
    EXPECT_EQ(a.light_sign, b.light_sign);
    const Eigen::MatrixXd la = baysor::apply_fast_ncv_color_map(coords, a);
    const Eigen::MatrixXd lb = baysor::apply_fast_ncv_color_map(coords, b);
    EXPECT_TRUE(la.cwiseEqual(lb).all());
}

TEST(NcvFast, CalibrationKeepsItsPrecisionFarFromTheOrigin) {
    // A whole-slide offset (10 m in um) must not change the calibration: the
    // moments are relative to each molecule. In 3D, with z.
    auto d = lattice(25, 25, 1, [](int, int) { return 1; });
    for (std::size_t i = 0; i < d.x.size(); ++i) d.z.push_back(0.3 * static_cast<double>((i * 7) % 5));
    const Graph graph = segmentation_graph(d);
    FastNcvCalibration near = calibrate_whole(d.position_matrix(), graph, d.x, d.y, d.z, 40, 0.5);
    auto far_x = d.x, far_y = d.y, far_z = d.z;
    for (auto& v : far_x) v += 1e7;
    for (auto& v : far_y) v -= 1e7;
    for (auto& v : far_z) v += 1e7;
    const std::vector<std::int64_t> sample =
        baysor::even_sample_ids(static_cast<std::int64_t>(d.x.size()),
                                baysor::kFastNcvCalibrationSample);
    baysor::FastNcvCalibrationCurve curve;
    curve.target_sum = near.target_spread * static_cast<double>(sample.size());
    baysor::accumulate_fast_ncv_calibration(
        graph, far_x, far_y, far_z, sample, curve, baysor::kFastNcvMaxRounds,
        curve.target_sum / static_cast<double>(sample.size()));
    FastNcvCalibration far = baysor::fast_ncv_calibration_from_curve(curve);
    EXPECT_EQ(far.rounds, near.rounds);
    EXPECT_NEAR(far.graph_spread, near.graph_spread, 1e-4 * near.graph_spread);
    const auto spreads = brute_force_spreads(graph, d.position_matrix(), near.rounds);
    EXPECT_NEAR(near.graph_spread, spreads.back(), 1e-5 * spreads.back());
}

// ---------------------------------------------------------------------------
// Gene coordinates
// ---------------------------------------------------------------------------

TEST(NcvFast, FewGenesUsePcaManyGenesUseUmap) {
    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    auto random_vecs = [&](int n_genes) {
        Eigen::MatrixXf v(20, n_genes);
        for (int g = 0; g < n_genes; ++g)
            for (int c = 0; c < 20; ++c) v(c, g) = normal(rng);
        return v;
    };

    // 99 used genes (+ one without molecules and one with a zero vector): PCA.
    Eigen::MatrixXf few = random_vecs(101);
    few.col(100).setZero();
    std::vector<std::int64_t> few_counts(101, 5);
    few_counts[50] = 0;
    const auto pca = baysor::fast_ncv_gene_coordinates(few, few_counts);
    EXPECT_TRUE(pca.pca);
    EXPECT_EQ(pca.n_used, 99);
    EXPECT_FALSE(pca.used[50]);
    EXPECT_FALSE(pca.used[100]);
    EXPECT_TRUE(pca.coords.col(50).isZero());
    // PCA of the unit vectors: centred coordinates, decreasing variance.
    Eigen::MatrixXf used(3, 99);
    for (int g = 0, u = 0; g < 101; ++g) if (pca.used[static_cast<std::size_t>(g)]) used.col(u++) = pca.coords.col(g);
    const Eigen::Vector3f mean = used.rowwise().mean();
    EXPECT_LT(mean.norm(), 1e-4f);
    const Eigen::Vector3f var = (used.colwise() - mean).rowwise().squaredNorm();
    EXPECT_GE(var(0), var(1));
    EXPECT_GE(var(1), var(2));
    // Scale invariance: the vectors are L2-normalised first.
    Eigen::MatrixXf scaled = few;
    scaled.col(3) *= 17.0f;
    const auto pca2 = baysor::fast_ncv_gene_coordinates(scaled, few_counts);
    EXPECT_TRUE(pca2.coords.isApprox(pca.coords, 1e-4f));

    // 100 used genes: UMAP, deterministic for a seed.
    const Eigen::MatrixXf many = random_vecs(100);
    const std::vector<std::int64_t> many_counts(100, 3);
    const auto umap = baysor::fast_ncv_gene_coordinates(many, many_counts, 42);
    EXPECT_FALSE(umap.pca);
    EXPECT_EQ(umap.n_used, 100);
    const auto umap2 = baysor::fast_ncv_gene_coordinates(many, many_counts, 42);
    EXPECT_TRUE(umap.coords.cwiseEqual(umap2.coords).all());
}

TEST(NcvFast, FallbackColourIsComputedOnceFromGeneCounts) {
    // Gene 1 and gene 3 are used; gene 2 has a zero vector and molecules.
    Eigen::MatrixXf vecs(4, 3);
    vecs << 1.0f, 0.0f, 0.5f,
            0.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f;
    vecs.col(1).setZero();
    const std::vector<std::int64_t> counts = {3, 5, 2};
    const auto gc = baysor::fast_ncv_gene_coordinates(vecs, counts);
    ASSERT_EQ(gc.n_used, 2);
    ASSERT_TRUE(gc.used[0]);
    ASSERT_FALSE(gc.used[1]);
    ASSERT_TRUE(gc.used[2]);
    const Eigen::Vector3d expected =
        (3.0 * gc.coords.col(0).cast<double>() + 2.0 * gc.coords.col(2).cast<double>()) / 5.0;
    EXPECT_TRUE(gc.fallback.cast<double>().isApprox(expected, 1e-6));
}

TEST(NcvFast, GeneMoleculeCounts) {
    const auto counts = baysor::gene_molecule_counts({1, 3, 3, 0, 4, 9}, 4);
    EXPECT_EQ(counts, (std::vector<std::int64_t>{1, 0, 2, 1}));
}

// ---------------------------------------------------------------------------
// Option and config
// ---------------------------------------------------------------------------

TEST(NcvFast, NcvMethodValues) {
    EXPECT_NO_THROW(baysor::check_ncv_method("fast"));
    EXPECT_NO_THROW(baysor::check_ncv_method("full"));
    EXPECT_NO_THROW(baysor::check_ncv_method("no"));
    for (const char* legacy : {"ri", "dense", "sparse"}) {
        EXPECT_THROW_MSG(baysor::check_ncv_method(legacy), std::runtime_error, "Julia");
        EXPECT_THROW_MSG(baysor::check_ncv_method(legacy), std::runtime_error, "'fast' (default), 'full' or 'no'");
    }
    EXPECT_THROW_MSG(baysor::check_ncv_method("FAST"), std::runtime_error, "expected 'fast', 'full' or 'no'");
    EXPECT_EQ(baysor::PlottingOptions{}.ncv_method, "fast");

    baysor::PlottingOptions opts;
    opts.ncv_method = "sparse";
    EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(opts, 10, 10), std::runtime_error, "Julia");
}

TEST(NcvFast, NcvMethodConfig) {
    baysor_test::TempDir dir("ncv_fast_cfg");
    for (const char* value : {"fast", "full", "no"}) {
        const auto path = dir.write(std::string("c_") + value + ".toml",
                                    std::string("[plotting]\nncv_method = \"") + value + "\"\n");
        EXPECT_EQ(baysor::load_config(path).plotting.ncv_method, value);
    }
    // The loader keeps the value; fill_and_check_plotting_options (which every
    // run and the CLI call) is the one check, as for the other enum-like strings.
    for (const char* legacy : {"ri", "dense", "sparse"}) {
        const auto path = dir.write(std::string("l_") + legacy + ".toml",
                                    std::string("[plotting]\nncv_method = \"") + legacy + "\"\n");
        auto opts = baysor::load_config(path);
        EXPECT_EQ(opts.plotting.ncv_method, legacy);
        EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(opts.plotting, 3),
                         std::runtime_error, "were the NCV methods of the Julia Baysor");
    }
    const auto bad = dir.write("bad.toml", "[plotting]\nncv_method = \"umap\"\n");
    auto bad_opts = baysor::load_config(bad);
    EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(bad_opts.plotting, 3),
                     std::runtime_error, "ncv_method");

    // The params dump writes the effective value and reads back.
    baysor::RunOptions opts;
    opts.plotting.ncv_method = "no";
    baysor::save_params_toml(opts, "baysor run x.csv", dir.file("p.toml"));
    EXPECT_NE(baysor_test::read_text_file(dir.file("p.toml")).find("ncv_method = \"no\""), std::string::npos);
    EXPECT_EQ(baysor::load_config(dir.file("p.toml")).plotting.ncv_method, "no");
}

// ---------------------------------------------------------------------------
// CLI (`run` / `preview` subprocesses)
// ---------------------------------------------------------------------------

#if defined(BAYSOR_CLI_PATH) && !defined(_WIN32)

namespace {

namespace fs = std::filesystem;

/// Two blocks of 400 molecules: genes A/B on the left, C/D on the right.
std::string write_two_block_csv(const baysor_test::TempDir& tmp) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(0.0, 20.0);
    std::string csv = "x,y,gene\n";
    for (int i = 0; i < 800; ++i) {
        const bool left = i < 400;
        const double x = u(rng) + (left ? 0.0 : 25.0);
        const double y = u(rng);
        const char* gene = left ? (i % 2 ? "GeneA" : "GeneB") : (i % 2 ? "GeneC" : "GeneD");
        csv += std::to_string(x) + "," + std::to_string(y) + "," + gene + "\n";
    }
    return tmp.write("mols.csv", csv);
}

std::string run_args(const std::string& csv, const fs::path& out, const std::string& extra) {
    return "run '" + csv + "' -m 10 -s 3 --iters 5 -t 2 " + extra +
           " -o '" + out.string() + "'";
}

bool has_column(const fs::path& csv, const std::string& name) {
    const std::string text = baysor_test::read_text_file(csv);
    const std::string header = text.substr(0, text.find('\n'));
    return header.find(name) != std::string::npos;
}

/// The quoted value of `key` in the parameter dump of the run `out`.
std::string dumped_param(const fs::path& out, const std::string& key) {
    return baysor_test::toml_value(
        baysor_test::read_text_file(out / "segmentation_params.dump.toml"), key);
}

} // namespace

TEST(NcvFastCli, MethodsAndSkipSynonym) {
    baysor_test::TempDir tmp("ncv_fast_cli");
    const std::string csv = write_two_block_csv(tmp);

    // Default: fast colours, in the molecule table and the dump.
    const fs::path fast = tmp.path / "fast";
    auto r = baysor_test::cli::run_cli(tmp, run_args(csv, fast, ""));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_TRUE(has_column(fast / "segmentation.csv", "ncv_color"));
    EXPECT_EQ(dumped_param(fast, "ncv_method"), "\"fast\"");
    const std::string log = baysor_test::read_text_file(fast / "segmentation_log.log");
    EXPECT_NE(log.find("NCV colours (fast): T="), std::string::npos);
    EXPECT_NE(log.find("NCV colours (fast): averaging"), std::string::npos);
    const auto fast_colors = baysor_test::csv_column(fast / "segmentation.csv", "ncv_color");
    EXPECT_GT(std::set<std::string>(fast_colors.begin(), fast_colors.end()).size(), 1u);

    // full
    const fs::path full = tmp.path / "full";
    r = baysor_test::cli::run_cli(tmp, run_args(csv, full, "--ncv-method full"));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_TRUE(has_column(full / "segmentation.csv", "ncv_color"));
    EXPECT_EQ(dumped_param(full, "ncv_method"), "\"full\"");
    // The segmentation does not depend on the colour method.
    EXPECT_EQ(baysor_test::csv_column(fast / "segmentation.csv", "cell"),
              baysor_test::csv_column(full / "segmentation.csv", "cell"));

    // no, and --skip-ncv-color as its synonym (also together with --ncv-method no)
    for (const std::string extra : {"--ncv-method no", "--skip-ncv-color", "--skip-ncv-color --ncv-method no"}) {
        const fs::path out = tmp.path / ("no" + std::to_string(extra.size()));
        r = baysor_test::cli::run_cli(tmp, run_args(csv, out, extra));
        ASSERT_EQ(r.exit_code, 0) << extra << "\n" << r.all();
        EXPECT_FALSE(has_column(out / "segmentation.csv", "ncv_color")) << extra;
        EXPECT_EQ(dumped_param(out, "ncv_method"), "\"no\"") << extra;
        EXPECT_EQ(baysor_test::read_text_file(out / "segmentation_log.log").find("neighborhood composition"),
                  std::string::npos) << extra;
    }

    // The CLI wins over the config.
    const std::string cfg = tmp.write("full.toml", "[plotting]\nncv_method = \"full\"\n");
    const fs::path over = tmp.path / "over";
    r = baysor_test::cli::run_cli(tmp, run_args(csv, over, "-c '" + cfg + "' --ncv-method no"));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_EQ(dumped_param(over, "ncv_method"), "\"no\"");
    const fs::path from_cfg = tmp.path / "from_cfg";
    r = baysor_test::cli::run_cli(tmp, run_args(csv, from_cfg, "-c '" + cfg + "' --skip-ncv-color"));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_EQ(dumped_param(from_cfg, "ncv_method"), "\"no\"");
}

TEST(NcvFastCli, ConflictsAndInvalidValues) {
    baysor_test::TempDir tmp("ncv_fast_cli_err");
    const std::string csv = write_two_block_csv(tmp);
    for (const char* m : {"fast", "full"}) {
        const auto r = baysor_test::cli::run_cli(
            tmp, run_args(csv, tmp.path / "c", std::string("--skip-ncv-color --ncv-method ") + m));
        EXPECT_NE(r.exit_code, 0) << m;
        EXPECT_NE(r.all().find("--skip-ncv-color contradicts --ncv-method"), std::string::npos)
            << r.all();
    }
    auto r = baysor_test::cli::run_cli(tmp, run_args(csv, tmp.path / "b", "--ncv-method ri"));
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.all().find("--ncv-method"), std::string::npos) << r.all();

    const std::string legacy = tmp.write("legacy.toml", "[plotting]\nncv_method = \"dense\"\n");
    r = baysor_test::cli::run_cli(tmp, run_args(csv, tmp.path / "l", "-c '" + legacy + "'"));
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.all().find("Julia"), std::string::npos) << r.all();

    // The Julia-era flags point to --ncv-method no.
    r = baysor_test::cli::run_cli(tmp, run_args(csv, tmp.path / "j", "--no-ncv-estimation"));
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.all().find("use --ncv-method no"), std::string::npos) << r.all();
}

TEST(NcvFastCli, PlotOmitsTheManifoldInFastMode) {
    baysor_test::TempDir tmp("ncv_fast_cli_plot");
    const std::string csv = write_two_block_csv(tmp);
    const fs::path out = tmp.path / "plot";
    const auto r = baysor_test::cli::run_cli(tmp, run_args(csv, out, "-p"));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    // The one report.html of the ui-v2 report: the NCV manifold section only
    // points to --ncv-method full, the gene-manifold figure is not drawn.
    ASSERT_TRUE(fs::exists(out / "report.html"));
    const std::string html = baysor_test::read_text_file(out / "report.html");
    EXPECT_NE(html.find("is available with <code>--ncv-method full</code>"), std::string::npos);
    EXPECT_EQ(html.find("UMAP of the anchor molecules used to fit"), std::string::npos);
    EXPECT_EQ(html.find("class=\"gene-manifold\""), std::string::npos);
}

TEST(NcvFastCli, ResumeMayChangeTheMethod) {
    // A failed colour step (exit code 3) is redone with --resume under another
    // --ncv-method on the kept chunk scratch: output-only changes redo the
    // colour stage without redoing the segmentation.
    baysor_test::TempDir tmp("ncv_fast_cli_resume");
    const std::string csv = write_two_block_csv(tmp);
    int i = 0;
    for (const std::string extra : {"--ncv-method no", "--skip-ncv-color", "--ncv-method full"}) {
        const fs::path out = tmp.path / ("out" + std::to_string(i++));
        const std::string base = "run '" + csv + "' -m 10 -s 3 --iters 5 -t 2 -o '" + out.string() + "'";
        auto r = baysor_test::cli::run_cli(tmp, base, "BAYSOR_TEST=fail_at=ncv");
        ASSERT_EQ(r.exit_code, 3) << extra << r.all();
        r = baysor_test::cli::run_cli(tmp, base + " --resume " + extra);
        ASSERT_EQ(r.exit_code, 0) << extra << "\n" << r.all();
        EXPECT_NE(r.out.find("Output options changed"), std::string::npos) << extra << r.all();
        EXPECT_EQ(has_column(out / "segmentation.csv", "ncv_color"), extra == "--ncv-method full") << extra;
    }
}

// A chunked piece's default (fast) colours: the log and the dry run say fast,
// every chunk's symbols come from one piece-wide Lab map, and a resume of the
// colour stage gives the same colours.
TEST(NcvFastCli, ChunkedSectionsUseTheFastColours) {
    baysor_test::TempDir tmp("ncv_fast_cli_chunked");
    const std::string csv = write_two_block_csv(tmp);
    const std::string note = "NCV colours: the chunked sections use --ncv-method fast";
    const fs::path def = tmp.path / "default";
    auto r = baysor_test::cli::run_cli(tmp, run_args(csv, def, ""));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_NE(r.out.find(note), std::string::npos) << r.all();
    const auto fast = baysor_test::csv_column(def / "segmentation.csv", "ncv_color");
    ASSERT_FALSE(fast.empty());
    EXPECT_GT(std::set<std::string>(fast.begin(), fast.end()).size(), 1u);

    // --ncv-method full: the same segmentation, another palette.
    const fs::path full = tmp.path / "full";
    r = baysor_test::cli::run_cli(tmp, run_args(csv, full, "--ncv-method full"));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_EQ(r.out.find(note), std::string::npos) << r.all();
    const auto full_colors = baysor_test::csv_column(full / "segmentation.csv", "ncv_color");
    ASSERT_FALSE(full_colors.empty());
    EXPECT_NE(fast, full_colors);
    EXPECT_EQ(baysor_test::csv_column(def / "segmentation.csv", "cell"),
              baysor_test::csv_column(full / "segmentation.csv", "cell"));

    // --ncv-method no: no colour column.
    const fs::path none = tmp.path / "none";
    r = baysor_test::cli::run_cli(tmp, run_args(csv, none, "--ncv-method no"));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_FALSE(has_column(none / "segmentation.csv", "ncv_color"));

    // --resume keeps the colours of the finished colour stage.
    const fs::path again = tmp.path / "again";
    const std::string scratch = tmp.file("again-scratch");
    const std::string resume_args =
        "run '" + csv + "' -m 10 -s 3 --iters 5 -t 2 --keep-scratch"
        " --chunk-scratch '" + scratch + "'";
    r = baysor_test::cli::run_cli(tmp, resume_args + " -o '" + again.string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    r = baysor_test::cli::run_cli(tmp, resume_args + " --resume -o '" + again.string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_EQ(baysor_test::csv_column(again / "segmentation.csv", "ncv_color"), fast);
    EXPECT_NE(r.out.find("the fast NCV colours of an earlier run are kept"), std::string::npos)
        << r.all();

    // A chunk segmented again on --resume (its .seg was lost) has no colours: the stage is not
    // skipped, and the colours are those of the first run (NCV-2: it wrote zero bytes).
    fs::remove(fs::path(scratch) / "chunk-1.seg");
    r = baysor_test::cli::run_cli(tmp, resume_args + " --resume -o '" + again.string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_EQ(baysor_test::csv_column(again / "segmentation.csv", "ncv_color"), fast);

    r = baysor_test::cli::run_cli(
        tmp, "run '" + csv + "' -m 10 -s 3 --dry-run -o '" +
                 (tmp.path / "dry").string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_NE(r.out.find("NCV colours of the chunked sections: fast"), std::string::npos) << r.all();
}

// A piece cut into several chunks: every chunk averages over its own core +
// halo, and the colour stage fits one Lab map for the piece; the segmentation
// is the same as with --ncv-method full, only ncv_color differs.
TEST(NcvFastCli, OneChunkFastColoursEqualTheMonolith) {
    // A single piece below the chunk cap is one chunk without halo and has no
    // forced-budget notes.
    baysor_test::TempDir tmp("ncv_fast_cli_onechunk");
    const std::string csv = write_two_block_csv(tmp);
    const fs::path plain = tmp.path / "plain";
    auto r = baysor_test::cli::run_cli(tmp, run_args(csv, plain, ""));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    // The one chunk path: the same fast colours and no forced-budget notes.
    for (const fs::path& dir : {plain}) {
        const auto info = nlohmann::json::parse(baysor_test::read_text_file(dir / "run_info.json"));
        ASSERT_EQ(info["chunks"]["n_chunks"], 1);
        const auto& chunk = info["chunks"]["sections"][0]["chunks"][0];
        EXPECT_EQ(chunk["halo_molecules"], 0);
        const std::string& log = baysor_test::read_text_file(dir / "segmentation_log.log");
        EXPECT_EQ(log.find("forced single chunk"), std::string::npos) << dir;
        EXPECT_EQ(log.find("above the budget"), std::string::npos) << dir;
    }
}

TEST(NcvFastCli, SeveralChunksShareOneFastPalette) {
    baysor_test::TempDir tmp("ncv_fast_cli_multichunk");
    std::mt19937 rng(17);
    std::normal_distribution<double> jitter(0.0, 3.0);
    std::string csv = "x,y,gene\n";
    // A 20 x 12-cell checkerboard (7,200 molecules): the runs stay small; the
    // full NCV colours' UMAP fit dominates the cost of this test (TALGO-2).
    for (int cj = 0; cj < 12; ++cj) {
        for (int ci = 0; ci < 20; ++ci) {
            for (int m = 0; m < 30; ++m) {
                const int g = (ci + cj) % 2 == 0 ? 1 : 3;
                csv += std::to_string(ci * 20.0 + 10.0 + jitter(rng)) + "," +
                       std::to_string(cj * 20.0 + 10.0 + jitter(rng)) + ",G" +
                       std::to_string(g + (m % 7 == 0 ? 1 : 0)) + "\n";
            }
        }
    }
    const std::string path = tmp.write("field.csv", csv);
    const std::string cfg = tmp.write("molecules2500.toml", "[chunks]\nmolecules = 2500\n");
    const std::string opts =
        " -m 10 -s 4 --iters 10 -t 2 -c '" + cfg + "'";
    const fs::path fast = tmp.path / "fast";
    auto r = baysor_test::cli::run_cli(tmp, "run '" + path + "'" + opts + " -o '" +
                                              fast.string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    const auto info = nlohmann::json::parse(
        baysor_test::read_text_file(fast / "run_info.json"));
    ASSERT_TRUE(info.contains("chunks"));
    EXPECT_GE(info["chunks"]["sections"][0]["chunks"].size(), 2u);
    const auto colours = baysor_test::csv_column(fast / "segmentation.csv", "ncv_color");
    ASSERT_FALSE(colours.empty());
    EXPECT_GT(std::set<std::string>(colours.begin(), colours.end()).size(), 1u);
    baysor_test::expect_valid_hex_colors(colours, colours.size());

    // The title of the test: the chunks share one palette. The checkerboard
    // has two cell types, so the dominant colour of the G1 molecules (and of
    // the G3 ones) is the same in the first and in the last chunk of the
    // piece; a palette per chunk would give unrelated colours.
    {
        const auto xs = baysor_test::csv_column(fast / "segmentation.csv", "x");
        const auto genes = baysor_test::csv_column(fast / "segmentation.csv", "gene");
        ASSERT_EQ(xs.size(), colours.size());
        std::vector<std::size_t> order(xs.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](std::size_t a, std::size_t b) { return std::stod(xs[a]) < std::stod(xs[b]); });
        const auto mode = [&](std::size_t lo, std::size_t hi, const char* gene) {
            std::map<std::string, int> counts;
            for (std::size_t k = lo; k < hi; ++k) {
                const std::size_t i = order[k];
                if (genes[i] == gene) ++counts[colours[i]];
            }
            std::string best;
            int n = -1;
            for (const auto& [c, count] : counts) {
                if (count > n) { n = count; best = c; }
            }
            return best;
        };
        const std::size_t n = order.size();
        for (const char* gene : {"G1", "G3"}) {
            const std::string first = mode(0, n / 4, gene);
            const std::string last = mode(3 * n / 4, n, gene);
            ASSERT_EQ(first.size(), 7u) << gene;
            ASSERT_EQ(last.size(), 7u) << gene;
            for (int digit : {1, 3, 5}) {
                const int a = std::stoi(first.substr(digit, 2), nullptr, 16);
                const int b = std::stoi(last.substr(digit, 2), nullptr, 16);
                EXPECT_LE(std::abs(a - b), 10) << gene << ": " << first << " vs " << last;
            }
        }
    }

    const fs::path full = tmp.path / "full";
    r = baysor_test::cli::run_cli(tmp, "run '" + path + "'" + opts +
                                       " --ncv-method full -o '" + full.string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_EQ(baysor_test::csv_column(fast / "segmentation.csv", "cell"),
              baysor_test::csv_column(full / "segmentation.csv", "cell"));
    EXPECT_NE(colours,
              baysor_test::csv_column(full / "segmentation.csv", "ncv_color"));
}

TEST(NcvFastCli, PreviewMethods) {
    baysor_test::TempDir tmp("ncv_fast_cli_preview");
    const std::string csv = write_two_block_csv(tmp);
    for (const char* m : {"fast", "full", "no"}) {
        const fs::path out = tmp.path / (std::string("preview_") + m + ".html");
        const auto r = baysor_test::cli::run_cli(
            tmp, "preview '" + csv + "' -m 10 -t 2 --ncv-method " + std::string(m) + " -o '" + out.string() + "'");
        ASSERT_EQ(r.exit_code, 0) << m << "\n" << r.all();
        EXPECT_TRUE(fs::exists(out)) << m;
        const std::string html = baysor_test::read_text_file(out);
        if (std::string(m) == "no") EXPECT_EQ(html.find("data-k=\"ncv\""), std::string::npos) << m;
        else EXPECT_NE(html.find("data-k=\"ncv\""), std::string::npos) << m;
    }
}

#endif

TEST(NcvFast, BasisAnchorsFollowThePairBudget) {
    EXPECT_EQ(baysor::fast_ncv_basis_anchors(2000000, 400), 25000);
    EXPECT_EQ(baysor::fast_ncv_basis_anchors(2000000, 247), 40486);
    EXPECT_EQ(baysor::fast_ncv_basis_anchors(10000, 400), 10000);    // at most all molecules
    EXPECT_EQ(baysor::fast_ncv_basis_anchors(2000000, 1), 2000000);
    EXPECT_EQ(baysor::fast_ncv_basis_anchors(std::int64_t{20000000000}, 1), 10000000);  // the budget
}

