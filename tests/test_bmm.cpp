// Tests of the BMM segmentation core:
//   src/processing/bmm_algorithm/{bmm_algorithm,tracing}.cpp
#include <gtest/gtest.h>

#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/tracing.h"

#include "test_cov_helpers.h"

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using AdjList = baysor::AdjList<>;
using baysor::BmmData;
using baysor::CategoricalSmoothed;
using baysor::MvNormal;
using baysor::ShapePrior;
using baysor_test::make_disconnected_bmm_data;


// Molecule 0 sits between component 1 (main segment 1) and component 2
// (main segment 2). With prior_seg_confidence > 0 the under-segmentation
// branch of adjust_densities_by_prior_segmentation penalizes component 2 for
// molecule 0, flipping the winner.
BmmData<2> cov2_make_undersegmentation_data(bool with_prior_segmentation) {
    BmmData<2> data;
    data.position_data.resize(2, 3);
    data.position_data <<
        0.0, 0.0,  0.1,
        0.0, 0.05, 0.0;
    data.composition_data = {0, 0, 0};
    data.confidence.assign(3, 1.0);

    const int edge_src[] = {0, 0};
    const int edge_dst[] = {1, 2};
    const double edge_wt[] = {1.0, 1.0};
    data.adj_list = baysor_test::as_graph(AdjList::from_edge_list(edge_src, edge_dst, edge_wt, 2, 3));

    // Component 1 is far from molecule 0, component 2 sits right on it:
    // without the prior adjustment molecule 0 clearly prefers component 2.
    Eigen::Vector2d mu1, mu2;
    mu1 << 0.25, 0.18;
    mu2 << 0.10, 0.0;
    const Eigen::Matrix2d sigma = Eigen::Matrix2d::Identity() * 0.04;
    CategoricalSmoothed comp_params(1);
    baysor_test::set_dense_counts(comp_params, {1.0f});
    data.components.emplace_back(MvNormal<2>(mu1, sigma), comp_params, std::nullopt, 1);
    data.components.emplace_back(MvNormal<2>(mu2, sigma), comp_params, std::nullopt, 2);

    data.assignment = {1, 1, 2};
    data.mrf_strength = 0.1;
    data.use_gene_smoothing = true;
    data.prior_seg_confidence = 0.5;

    if (with_prior_segmentation) {
        data.segment_per_molecule = {1, 1, 2};
        data.n_molecules_per_segment = {2, 1};
        data.update_n_mols_per_segment();
    }
    return data;
}

// Two well-separated groups of molecules in 3D with prior segmentation:
// exercises every <3> instantiation of the segmentation loop.
BmmData<3> cov2_make_3d_data() {
    BmmData<3> data;
    constexpr int n = 12;
    data.position_data.resize(3, n);
    for (int i = 0; i < n; ++i) {
        if (i < 8) {
            data.position_data(0, i) = 0.06 * i - 0.2;
            data.position_data(1, i) = 0.04 * (i % 3);
            data.position_data(2, i) = 0.02 * i;
        } else {
            data.position_data(0, i) = 10.0 + 0.06 * (i - 8);
            data.position_data(1, i) = 0.04 * ((i - 8) % 3);
            data.position_data(2, i) = 0.02 * (i - 8);
        }
    }
    data.composition_data = {0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0};
    data.confidence.assign(n, 1.0);

    std::vector<int> src, dst;
    std::vector<double> wts;
    for (int i = 0; i < 7; ++i) {
        src.push_back(i);
        dst.push_back(i + 1);
        wts.push_back(1.0);
    }
    for (int i = 8; i < 11; ++i) {
        src.push_back(i);
        dst.push_back(i + 1);
        wts.push_back(1.0);
    }
    data.adj_list = baysor_test::as_graph(AdjList::from_edge_list(
        src.data(), dst.data(), wts.data(),
        static_cast<int>(src.size()), n));

    ShapePrior<3> prior;
    prior.std_values << 0.3, 0.3, 0.3;
    prior.std_value_stds << 0.05, 0.05, 0.05;
    prior.n_samples = 10;

    const Eigen::Matrix3d sigma = Eigen::Matrix3d::Identity() * 0.02;
    Eigen::Vector3d center_a, center_b;
    center_a << 0.0, 0.0, 0.0;
    center_b << 10.0, 0.0, 0.0;
    CategoricalSmoothed comp_params(2);
    baysor_test::set_dense_counts(comp_params, {1.0f, 1.0f});
    data.components.emplace_back(MvNormal<3>(center_a, sigma), comp_params, prior, 1);
    data.components.emplace_back(MvNormal<3>(center_b, sigma), comp_params, prior, 2);

    data.assignment = {1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2};
    data.noise_position_density = 1e-6;
    data.prior_seg_confidence = 0.3;
    data.cluster_penalty_mult = 0.25;
    data.use_gene_smoothing = true;
    data.mrf_strength = 0.1;
    data.segment_per_molecule = {1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2};
    data.n_molecules_per_segment = {8, 4};
    return data;
}

} // namespace

// ============================================================================
// maximize / M-step
// ============================================================================

TEST(Bmm, MaximizeTracksClusterPerCellMode) {
    auto data = make_disconnected_bmm_data();
    data.cluster_per_molecule = {1, 1, 1, 2, 2, 2, 1, 1};
    data.cluster_per_cell.clear();

    baysor::maximize(data);

    // Mode of cluster_per_molecule per component: comp1 {1,1,1} -> 1,
    // comp2 {2,2,2} -> 2, comp3 {1,1} -> 1.
    EXPECT_EQ(data.cluster_per_cell, (std::vector<int>{1, 2, 1}));
}

TEST(Bmm, MaximizeClusterModeTieGoesToLowestId) {
    auto data = make_disconnected_bmm_data();
    // comp1: 5,2,7 tied at 1 -> 2; comp2: 9 wins; comp3: 4,1 tied -> 1.
    data.cluster_per_molecule = {5, 2, 7, 9, 9, 9, 4, 1};
    data.cluster_per_cell.clear();

    baysor::maximize(data);

    EXPECT_EQ(data.cluster_per_cell, (std::vector<int>{2, 9, 1}));
}

TEST(Bmm, NonFiniteNoiseDensityIsWarnedAndResetToZero) {
    // The test name promises the warning; capture it instead of only pinning
    // the reset value.
    auto sink = std::make_shared<baysor_test::CapturingSink>();
    baysor_test::LoggerGuard logger(sink);

    // NaN path: infinite position density times an empty component list.
    auto nan_data = BmmData<2>{};
    nan_data.noise_position_density = std::numeric_limits<double>::infinity();
    nan_data.noise_density = 42.0;  // must be overwritten by the M-step
    baysor::maximize(nan_data);
    EXPECT_DOUBLE_EQ(nan_data.noise_density, 0.0);  // NaN was warned about and reset
    EXPECT_NE(sink->data().find("Unexpected noise density"), std::string::npos)
        << sink->data();
    sink->clear();

    // Inf path: infinite position density times a positive composition density.
    auto inf_data = BmmData<2>{};
    inf_data.noise_position_density = std::numeric_limits<double>::infinity();
    inf_data.noise_density = 42.0;
    inf_data.position_data.resize(2, 2);
    inf_data.position_data << 0.0, 0.1, 0.0, 0.0;
    inf_data.composition_data = {0, 0};
    inf_data.confidence = {1.0, 1.0};
    inf_data.assignment = {1, 1};
    Eigen::Vector2d mu = Eigen::Vector2d::Zero();
    CategoricalSmoothed comp_params(2);
    baysor_test::set_dense_counts(comp_params, {1.0f, 1.0f});
    inf_data.components.emplace_back(MvNormal<2>(mu, Eigen::Matrix2d::Identity()),
                                     comp_params, std::nullopt, 1);

    baysor::maximize(inf_data);
    EXPECT_DOUBLE_EQ(inf_data.noise_density, 0.0);
    EXPECT_NE(sink->data().find("Unexpected noise density"), std::string::npos)
        << sink->data();
}

// ============================================================================
// Prior segmentation adjustment in the E-step
// ============================================================================

TEST(Bmm, UnderSegmentationBranchPenalizesForeignMainSegment) {
    auto no_prior = cov2_make_undersegmentation_data(/*with_prior_segmentation=*/false);
    auto with_prior = cov2_make_undersegmentation_data(/*with_prior_segmentation=*/true);

    baysor::expect_dirichlet_spatial(no_prior, /*stochastic=*/false);
    baysor::expect_dirichlet_spatial(with_prior, /*stochastic=*/false);

    // Without prior segmentation molecule 0 follows the nearest density
    // (component 2); with prior segmentation component 2's main segment (2)
    // differs from molecule 0's segment (1), so the under-segmentation
    // penalty flips molecule 0 to component 1.
    EXPECT_EQ(no_prior.assignment[0], 2);
    EXPECT_EQ(with_prior.assignment[0], 1);
    EXPECT_NE(no_prior.assignment[0], with_prior.assignment[0]);
}

// ============================================================================
// drop_unused_components
// ============================================================================

TEST(Bmm, DropUnusedComponentsResizesSegmentAndClusterBookkeeping) {
    auto data = make_disconnected_bmm_data();
    data.main_segment_per_cell = {1, 2, 3};
    data.cluster_per_cell = {1, 1, 2};

    // Component 3 has only 2 molecules; drop threshold 3 removes it.
    baysor::drop_unused_components(data, /*min_n_samples=*/3);

    EXPECT_EQ(data.n_components(), 2);
    EXPECT_EQ(data.assignment, (std::vector<int>{1, 1, 1, 2, 2, 2, 0, 0}));
    EXPECT_EQ(data.main_segment_per_cell, (std::vector<int>{1, 2}));
    EXPECT_EQ(data.cluster_per_cell, (std::vector<int>{1, 1}));

    // Nothing to drop: bookkeeping arrays stay untouched.
    auto stable = make_disconnected_bmm_data();
    stable.main_segment_per_cell = {1, 2, 3};
    stable.cluster_per_cell = {1, 1, 2};
    baysor::drop_unused_components(stable, /*min_n_samples=*/2);
    EXPECT_EQ(stable.n_components(), 3);
    EXPECT_EQ(stable.main_segment_per_cell, (std::vector<int>{1, 2, 3}));
    EXPECT_EQ(stable.cluster_per_cell, (std::vector<int>{1, 1, 2}));
}

// ============================================================================
// estimate_assignment_by_history
// ============================================================================

TEST(Bmm, EstimateAssignmentByHistoryMajorityVote) {
    auto data = make_disconnected_bmm_data();
    // Drop component 3 (guid 3) from the current component list so history
    // entries with guid 3 no longer match any current component.
    data.components.pop_back();
    data.assignment.resize(5, 1);
    data.position_data.conservativeResize(Eigen::NoChange, 5);
    data.composition_data.resize(5);
    data.confidence.resize(5);
    data.components[0].guid = 10;
    data.components[1].guid = 20;

    data.assignment_history = baysor_test::vote_table({
        {10, 10,  0, 99, 99},
        {10, 20,  0, 99, 99},
        {10, 10,  0, 20, 99},
    });

    auto [reassign, match_frac] = baysor::estimate_assignment_by_history(data.assignment_history, data.cell_of_guid());

    ASSERT_EQ(reassign.size(), 5u);
    ASSERT_EQ(match_frac.size(), 5u);
    EXPECT_EQ(reassign[0], 1);              // guid 10 in all three entries
    EXPECT_NEAR(match_frac[0], 1.0, 1e-12);
    EXPECT_EQ(reassign[1], 1);              // 10 wins 2:1 over 20
    EXPECT_NEAR(match_frac[1], 2.0 / 3.0, 1e-12);
    EXPECT_EQ(reassign[2], 0);              // noise (guid 0) majority
    EXPECT_NEAR(match_frac[2], 1.0, 1e-12);
    EXPECT_EQ(reassign[3], 2);              // dropped guid 99 ignored, 20 valid
    EXPECT_NEAR(match_frac[3], 1.0, 1e-12);
    EXPECT_EQ(reassign[4], 0);              // no valid history entry at all
    EXPECT_NEAR(match_frac[4], 0.0, 1e-12);
}

// ============================================================================
// Full bmm() loop with verbose diagnostics, tracing and refinement
// ============================================================================

TEST(Bmm, VerboseLoopWithHistoryAndRefineKeepsStableComponents) {
    baysor_test::GlobalRngGuard rng_guard;  // bmm() advances the global RNG
    auto data = make_disconnected_bmm_data();

    baysor::BmmOptions opts;
    opts.n_iters = 3;
    opts.assignment_history_depth = 3;
    opts.min_molecules_display = 5;  // differs from drop threshold
    const auto summary = baysor::bmm(data, opts);

    EXPECT_EQ(data.n_components(), 3);
    EXPECT_EQ(data.assignment, (std::vector<int>{1, 1, 1, 2, 2, 2, 3, 3}));
    EXPECT_GT(summary.stability.history_window, 0);
    // bmm() released the vote window it derived the summary from.
    EXPECT_TRUE(data.assignment_history.empty());
    EXPECT_EQ(data.n_components_trace.size(), 4u);  // initial + 3 iterations
    // Refinement populated per-molecule confidence from the history vote.
    ASSERT_EQ(data.assignment_confidence.size(), 8u);
    for (double c : data.assignment_confidence) {
        EXPECT_DOUBLE_EQ(c, 1.0);
    }
}

TEST(Bmm, VerboseLoopOmitsTheDisplayColumnAtTheDropThreshold) {
    baysor_test::GlobalRngGuard rng_guard;  // bmm() advances the global RNG
    auto sink = std::make_shared<baysor_test::CapturingSink>();
    baysor_test::LoggerGuard logger(sink);
    auto data = make_disconnected_bmm_data();

    baysor::BmmOptions opts;
    opts.n_iters = 1;
    baysor::bmm(data, opts);  // min_molecules_display = 0: equals drop threshold

    EXPECT_EQ(data.n_components(), 3);
    EXPECT_TRUE(data.assignment_history.empty());
    EXPECT_EQ(data.n_components_trace.size(), 2u);  // initial + 1 iteration

    // Verbose diagnostics were captured: the per-iteration line must exist
    // with its base columns and the >=2 column, while the >=disp column is
    // omitted because both thresholds coincide (disp_thresh == 2).
    const std::string log = sink->data();
    EXPECT_NE(log.find("Iter"), std::string::npos) << log;
    EXPECT_NE(log.find("noise="), std::string::npos) << log;
    EXPECT_NE(log.find("total="), std::string::npos) << log;
    EXPECT_NE(log.find(">=2_segs="), std::string::npos) << log;
    EXPECT_EQ(log.find("_cells="), std::string::npos) << log;
}

TEST(Bmm, ThreeDimensionalLoopWithSegmentsAndRefineStaysStable) {
    baysor_test::GlobalRngGuard rng_guard;  // bmm() advances the global RNG
    auto data = cov2_make_3d_data();

    baysor::BmmOptions opts;
    opts.n_iters = 3;
    opts.assignment_history_depth = 2;
    opts.min_molecules_display = 3;
    const auto summary = baysor::bmm(data, opts);

    // Both spatial groups are internally connected and far apart, so the
    // segmentation must stay at two components with the original assignment.
    EXPECT_EQ(data.n_components(), 2);
    EXPECT_EQ(data.assignment,
              (std::vector<int>{1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2}));
    EXPECT_EQ(data.n_components_trace.size(), 4u);
    ASSERT_EQ(data.assignment_confidence.size(), 12u);
    for (double c : data.assignment_confidence) {
        EXPECT_DOUBLE_EQ(c, 1.0);
    }
    // The vote window is released; the summary holds what it carried: both
    // cells survived the whole 2-iteration window (GUIDs only, no noise).
    EXPECT_TRUE(data.assignment_history.empty());
    EXPECT_EQ(summary.stability.history_window, 2);
    EXPECT_EQ(summary.cell_lifespan, (std::vector<int>{2, 2}));
    // Prior-segmentation bookkeeping was refreshed during the loop.
    ASSERT_EQ(data.main_segment_per_cell.size(), 2u);
    EXPECT_EQ(data.main_segment_per_cell[0], 1);
    EXPECT_EQ(data.main_segment_per_cell[1], 2);
}

// ============================================================================
// tracing
// ============================================================================

TEST(BmmTrace, EstimateComponentLifespanHandlesUnbrokenAndBrokenStreaks) {
    EXPECT_TRUE(baysor::AssignmentVoteTable().lifespans().empty());
    EXPECT_TRUE(baysor_test::vote_table({{0, 0}}).lifespans().empty());  // no cell in the newest entry

    // Unbroken streaks: guid 1 present in all three snapshots, guid 3 only in
    // the last two (it disappears going backward).
    const baysor::AssignmentVoteTable unbroken = baysor_test::vote_table({
        {1, 1, 2, 0},
        {1, 1, 3, 0},
        {1, 1, 3, 0},
    });
    auto life = unbroken.lifespans();
    EXPECT_EQ(life, (std::vector<int>{-1, 3, -1, 2}));  // guid 2 is not in the newest entry

    // Broken streaks: guid 2 vanishes in the oldest snapshot while guid 1 is
    // absent from the middle one, so neither survives the full history.
    const baysor::AssignmentVoteTable broken = baysor_test::vote_table({
        {1, 0, 0, 0},
        {2, 0, 0, 0},
        {1, 1, 2, 0},
    });
    auto life_broken = broken.lifespans();
    EXPECT_EQ(life_broken, (std::vector<int>{-1, 1, 2}));
}

// ============================================================================
// Merged here with the file renames of TESTB3-8.
// ============================================================================

// The parallel E-step apply only stores the assignments; the per-segment
// maps are refreshed from the grouping before the next E-step, and the
// main-segment tie-break is independent of the map iteration order.
#include <gtest/gtest.h>

#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"
#include "test_cov_helpers.h"

#include <Eigen/Dense>
#include <random>
#include <utility>
#include <vector>

namespace {

using baysor::BmmData;

using baysor_test::PoolSizeGuard;

// Molecules on a jittered grid, a ring graph plus grid-neighbour edges,
// cells on a coarse grid, prior segments that disagree with the cells, and
// low confidence: many molecules change cell (or go to noise) per E-step.
BmmData<2> noisy_data_with_segments() {
    const int side = 60, n = side * side, n_genes = 5;
    std::mt19937 rng(17);
    std::uniform_real_distribution<double> jitter(-0.3, 0.3);
    std::uniform_int_distribution<int> gene(0, n_genes - 1);

    BmmData<2> data;
    data.position_data.resize(2, n);
    data.composition_data.resize(n);
    data.confidence.assign(n, 0.7);
    data.segment_per_molecule.resize(n);
    for (int i = 0; i < n; ++i) {
        const int x = i % side, y = i / side;
        data.position_data(0, i) = x + jitter(rng);
        data.position_data(1, i) = y + jitter(rng);
        data.composition_data[i] = gene(rng);
        // Segments: diagonal stripes, some molecules without a segment.
        data.segment_per_molecule[i] = ((x + y) % 7 == 0) ? 0 : 1 + (x + 2 * y) / 9 % 13;
    }

    std::vector<int> src, dst;
    std::vector<double> wt;
    for (int i = 0; i < n; ++i) {
        const int x = i % side;
        if (x + 1 < side) { src.push_back(i); dst.push_back(i + 1); wt.push_back(1.0); }
        if (i + side < n) { src.push_back(i); dst.push_back(i + side); wt.push_back(0.8); }
    }
    data.adj_list = baysor_test::as_graph(baysor::AdjList<>::from_edge_list(src.data(), dst.data(), wt.data(),
                                                     static_cast<int>(src.size()), n));

    const int cells_side = 6;
    const double step = static_cast<double>(side) / cells_side;
    for (int cy = 0; cy < cells_side; ++cy) {
        for (int cx = 0; cx < cells_side; ++cx) {
            Eigen::Vector2d center((cx + 0.5) * step, (cy + 0.5) * step);
            baysor::MvNormal<2> pos(center, Eigen::Matrix2d::Identity() * step * step / 4.0);
            baysor::CategoricalSmoothed comp(n_genes);
            data.components.emplace_back(pos, comp, std::nullopt,
                                         static_cast<int>(data.components.size()) + 1);
        }
    }
    data.assignment.resize(n);
    for (int i = 0; i < n; ++i) {
        const int cx = std::min(cells_side - 1, static_cast<int>((i % side) / step));
        const int cy = std::min(cells_side - 1, static_cast<int>((i / side) / step));
        data.assignment[i] = 1 + cy * cells_side + cx;
    }
    for (auto& c : data.components) c.n_samples = 100;

    int max_seg = 0;
    for (int s : data.segment_per_molecule) max_seg = std::max(max_seg, s);
    data.n_molecules_per_segment = baysor::count_array(data.segment_per_molecule, max_seg);
    data.noise_position_density = 1e-3;
    data.noise_density = 1e-3;
    data.prior_seg_confidence = 0.5;
    data.update_n_mols_per_segment();
    return data;
}

/// BMTEST: a hub in E-step chunk 0 whose neighbours are 20 distinct cells;
/// chunk 1 (200 molecules) has 2-3 neighbour cells each and no edge to chunk 0.
/// With `hub_cells = false` the hub's neighbours are noise; chunk 1's
/// assignments must be the same either way.
BmmData<2> chunk_hub_data(bool hub_cells) {
    const int n = 456;
    const int n_cells = 25;
    BmmData<2> data;
    data.position_data.resize(2, n);
    data.composition_data.resize(n);
    data.confidence.assign(n, 0.7);
    for (int i = 0; i < n; ++i) {
        data.position_data(0, i) = static_cast<double>((i % 19) * 2);
        data.position_data(1, i) = static_cast<double>((i / 19) * 2);
        data.composition_data[i] = i % 5;
    }
    std::vector<int> src, dst;
    std::vector<double> wt;
    for (int i = 1; i <= 20; ++i) {
        src.push_back(0); dst.push_back(i); wt.push_back(1.0);
    }
    for (int j = 256; j < 455; ++j) {
        src.push_back(j); dst.push_back(j + 1); wt.push_back(1.0);
    }
    for (int j = 256; j < 454; ++j) {
        src.push_back(j); dst.push_back(j + 2); wt.push_back(0.8);
    }
    data.adj_list = baysor_test::as_graph(baysor::AdjList<>::from_edge_list(
        src.data(), dst.data(), wt.data(), static_cast<int>(src.size()), n));

    for (int ci = 0; ci < n_cells; ++ci) {
        // Equal components: the candidate weights differ only in their graph
        // weight, so a different candidate order chooses different cells.
        baysor::MvNormal<2> pos(Eigen::Vector2d(0.0, 0.0),
                                Eigen::Matrix2d::Identity() * 10000.0);
        baysor::CategoricalSmoothed comp(5);
        data.components.emplace_back(pos, comp, std::nullopt, ci + 1);
    }
    data.assignment.assign(n, 1);
    data.assignment[0] = 1;
    for (int i = 1; i <= 20; ++i) data.assignment[i] = hub_cells ? i : 0;
    for (int j = 0; j < 200; ++j) data.assignment[256 + j] = 1 + (j % 5);
    for (auto& c : data.components) c.n_samples = 100;
    data.noise_position_density = 0.0;
    data.noise_density = 0.0;
    return data;
}

std::vector<std::vector<std::pair<int, int>>> sorted_maps(const BmmData<2>& data) {
    std::vector<std::vector<std::pair<int, int>>> out;
    for (const auto& c : data.components) {
        out.emplace_back(c.n_molecules_per_segment.begin(), c.n_molecules_per_segment.end());
        std::sort(out.back().begin(), out.back().end());
    }
    return out;
}

} // namespace

TEST(BmmParallelApply, ApplyStoresAssignmentsWithoutUpdatingSegmentMaps) {
    for (int n_threads : {1, 3, 8}) {
        PoolSizeGuard guard(n_threads);
        for (std::uint64_t salt : {1u, 2u, 3u}) {
            auto data = noisy_data_with_segments();
            const auto initial_maps = sorted_maps(data);
            const auto before = data.assignment;

            auto stats = baysor::expect_dirichlet_spatial(data, /*stochastic=*/true, salt);

            std::int64_t n_changed = 0;
            for (int i = 0; i < data.n_molecules(); ++i) {
                n_changed += (before[i] != data.assignment[i]);
            }
            ASSERT_GT(n_changed, data.n_molecules() / 50) << "fixture must produce many changes";
            EXPECT_EQ(stats.n_changed, n_changed);
            // No ++/-- replay: the maps still hold the previous grouping.
            EXPECT_EQ(sorted_maps(data), initial_maps) << "threads " << n_threads << " salt " << salt;
            // The next refresh rebuilds them from the new assignment.
            auto expected = noisy_data_with_segments();
            expected.assignment = data.assignment;
            expected.update_n_mols_per_segment();
            data.update_n_mols_per_segment();
            EXPECT_EQ(sorted_maps(data), sorted_maps(expected));
            EXPECT_EQ(data.main_segment_per_cell, expected.main_segment_per_cell);
        }
    }
}

// BMM3-2: one chunk's molecules must not change another chunk's candidate
// order or sampled assignment.
TEST(BmmParallelApply, HubCandidatesDoNotLeakAcrossChunks) {
    PoolSizeGuard guard(1);
    BmmData<2> grown = chunk_hub_data(true);
    BmmData<2> fresh = chunk_hub_data(false);
    baysor::expect_dirichlet_spatial(grown, /*stochastic=*/true, 7);
    baysor::expect_dirichlet_spatial(fresh, /*stochastic=*/true, 7);
    bool differs = false;
    for (int i = 256; i < grown.n_molecules(); ++i) {
        EXPECT_EQ(grown.assignment[i], fresh.assignment[i]) << "molecule " << i;
        differs = differs || (grown.assignment[i] != fresh.assignment[i]);
    }
    EXPECT_FALSE(differs);
}

/// A molecule 0 whose graph neighbours belong to the 1-based classes in
/// `neighbour_classes` (edge order = adjacency order). All components are
/// identical and differ only by the summed neighbour weight.
BmmData<2> candidate_order_data(const std::vector<std::pair<int, double>>& neighbour_classes) {
    const int n = 1 + static_cast<int>(neighbour_classes.size());
    BmmData<2> data;
    data.position_data = Eigen::MatrixXd::Zero(2, n);
    data.composition_data.assign(n, 0);
    data.confidence.assign(n, 1.0);

    std::vector<int> src, dst;
    std::vector<double> wt;
    int max_class = 1;
    for (const auto& [cls, w] : neighbour_classes) {
        src.push_back(0);
        dst.push_back(static_cast<int>(dst.size()) + 1);
        wt.push_back(w);
        max_class = std::max(max_class, cls);
    }
    data.adj_list = baysor_test::as_graph(AdjList::from_edge_list(
        src.data(), dst.data(), wt.data(), static_cast<int>(src.size()), n));

    for (int ci = 0; ci < max_class; ++ci) {
        baysor::MvNormal<2> pos(Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity() * 10000.0);
        baysor::CategoricalSmoothed comp(5);
        data.components.emplace_back(pos, comp, std::nullopt, ci + 1);
    }
    data.assignment.assign(n, 1);
    for (int j = 0; j < static_cast<int>(neighbour_classes.size()); ++j) {
        data.assignment[j + 1] = neighbour_classes[j].first;
    }
    for (auto& c : data.components) c.n_samples = 100;
    data.mrf_strength = 1.0;
    data.noise_position_density = 0.0;
    data.noise_density = 0.0;
    return data;
}

// OD-2: the E-step's candidates stay in first-seen order, not a hash order.
// Equal densities tie-break to the first candidate; the same neighbours in
// another graph order choose the other one. More than the old 16-slot
// dictionary capacity keeps the first-seen order too.
TEST(Bmm, EstepCandidateOrderIsFirstSeen) {
    auto a = candidate_order_data({{7, 1.0}, {3, 1.0}});
    baysor::expect_dirichlet_spatial(a, /*stochastic=*/false);
    EXPECT_EQ(a.assignment[0], 7);

    auto b = candidate_order_data({{3, 1.0}, {7, 1.0}});
    baysor::expect_dirichlet_spatial(b, /*stochastic=*/false);
    EXPECT_EQ(b.assignment[0], 3);

    std::vector<std::pair<int, double>> many;
    for (int i = 0; i < 24; ++i) many.emplace_back(1 + ((i * 7 + 5) % 24), 0.5);
    auto c = candidate_order_data(many);
    baysor::expect_dirichlet_spatial(c, /*stochastic=*/false);
    EXPECT_EQ(c.assignment[0], many.front().first);
}

// OD-2: repeated neighbour classes are summed in place, so a class whose two
// edges together outweigh a larger single edge wins over a class first seen
// with the larger weight.
TEST(Bmm, EstepSumsCandidateWeightsInFirstSeenOrder) {
    auto data = candidate_order_data({{3, 0.2}, {4, 0.5}, {3, 0.4}});
    baysor::expect_dirichlet_spatial(data, /*stochastic=*/false);
    EXPECT_EQ(data.assignment[0], 3);
}

TEST(BmmParallelApply, PerComponentSegmentUpdateMatchesSerialUpdate) {
    for (int n_threads : {1, 4}) {
        PoolSizeGuard guard(n_threads);
        auto data = noisy_data_with_segments();
        baysor::expect_dirichlet_spatial(data, /*stochastic=*/true, /*rng_salt=*/7);
        baysor::maximize(data);  // workspace.ids_by_comp = grouping of the assignment

        auto reference = data;
        reference.update_n_mols_per_segment();

        // Dirty the per-component state first, as the BMM loop does.
        data.main_segment_per_cell.assign(data.n_components(), -1);
        baysor::parallel_for(0, data.n_components(), 1, [&](int ci) {
            data.update_n_mols_per_segment_of(ci, data.workspace.ids_by_comp);
        });
        EXPECT_EQ(sorted_maps(data), sorted_maps(reference));
        EXPECT_EQ(data.main_segment_per_cell, reference.main_segment_per_cell);
    }
}


TEST(Bmm, EStep3DCoversTemplateInstance) {
    // Exercise the 3-D E-step through the public template.
    using AdjList = baysor::AdjList<>;
    using baysor::BmmData;
    using baysor::CategoricalSmoothed;
    using baysor::Component;
    using baysor::MvNormal;
    using baysor::ShapePrior;

    BmmData<3> data;
    data.position_data.resize(3, 6);
    data.position_data <<
        0.0, 0.1, 10.0, 10.1, 20.0, 20.1,
        0.0, 0.0,  0.0,  0.0,  0.0,  0.0,
        0.0, 0.1,  0.0,  0.1,  0.0,  0.1;
    data.composition_data = {0, 0, 1, 1, 0, 1};
    data.confidence.assign(6, 1.0);

    const int edge_src[] = {0, 1, 3, 4};
    const int edge_dst[] = {1, 2, 4, 5};
    const double edge_wt[] = {1.0, 1.0, 1.0, 1.0};
    data.adj_list = baysor_test::as_graph(AdjList::from_edge_list(edge_src, edge_dst, edge_wt, 4, 6));

    ShapePrior<3> prior;
    prior.std_values << 0.25, 0.25, 0.25;
    prior.std_value_stds << 0.05, 0.05, 0.05;
    prior.n_samples = 3;

    const Eigen::Matrix3d sigma = Eigen::Matrix3d::Identity() * 0.05;
    const Eigen::Vector3d centers[] = {
        (Eigen::Vector3d() << 0.05, 0.0, 0.05).finished(),
        (Eigen::Vector3d() << 10.05, 0.0, 0.05).finished(),
        (Eigen::Vector3d() << 20.05, 0.0, 0.05).finished()
    };
    for (int ci = 0; ci < 3; ++ci) {
        MvNormal<3> pos_params(centers[ci], sigma);
        CategoricalSmoothed comp_params(2);
        data.components.emplace_back(pos_params, comp_params, prior, ci + 1);
    }
    data.assignment = {1, 1, 2, 2, 3, 3};
    data.noise_position_density = 1e-6;
    data.noise_density = 1e-6;
    data.prior_seg_confidence = 0.2;
    data.cluster_penalty_mult = 0.25;
    data.use_gene_smoothing = true;
    data.mrf_strength = 0.1;

    auto stats = baysor::expect_dirichlet_spatial<3>(data, /*stochastic=*/false);

    // Candidate components come only from direct graph neighbours. Molecules
    // 3 and 4 (0-based 2, 3) sit at the end of their chains, so their only
    // candidate is the far-away component across the gap; its position
    // density underflows to zero and they fall to noise. Everything else
    // stays with its own spatial group.
    EXPECT_EQ(data.assignment, (std::vector<int>{1, 1, 0, 0, 3, 3}));
    EXPECT_EQ(stats.n_changed, 2);
}
