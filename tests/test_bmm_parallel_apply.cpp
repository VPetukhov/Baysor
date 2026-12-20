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
            baysor::CategoricalSmoothed comp(n_genes, 1.0);
            comp.set_uniform_counts(1.0f);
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

/// BMTEST: a hub in E-step chunk 0 whose neighbours are 20 distinct cells grows
/// the worker's candidate dictionary; chunk 1 (200 molecules) has 2-3 neighbour
/// cells each and no edge to chunk 0. With `hub_cells = false` the hub's
/// neighbours are noise, so the dictionary never grows; chunk 1's assignments
/// must be the same either way.
BmmData<2> dict_growth_data(bool hub_cells) {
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
        baysor::CategoricalSmoothed comp(5, 1.0);
        comp.set_uniform_counts(1.0f);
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

// BMM3-2: the E-step's per-worker candidate dictionary must not keep a grown
// table from one chunk to the next, or chunk 1's candidate order (and sampled
// assignment) depends on what chunk 0 happened to process.
TEST(BmmParallelApply, CandidateDictionaryGrowthDoesNotLeakAcrossChunks) {
    PoolSizeGuard guard(1);
    BmmData<2> grown = dict_growth_data(true);
    BmmData<2> fresh = dict_growth_data(false);
    baysor::expect_dirichlet_spatial(grown, /*stochastic=*/true, 7);
    baysor::expect_dirichlet_spatial(fresh, /*stochastic=*/true, 7);
    bool differs = false;
    for (int i = 256; i < grown.n_molecules(); ++i) {
        EXPECT_EQ(grown.assignment[i], fresh.assignment[i]) << "molecule " << i;
        differs = differs || (grown.assignment[i] != fresh.assignment[i]);
    }
    EXPECT_FALSE(differs);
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
