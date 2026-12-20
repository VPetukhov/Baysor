// Per-cell statistics of the `run` output stage (compute_cell_stats_rows).

#include <gtest/gtest.h>

#include "baysor/data_loading/data.h"
#include "baysor/processing/models/cell_stats.h"

#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {

baysor::MoleculeData make_data(int n) {
    baysor::MoleculeData data;
    data.x.resize(static_cast<std::size_t>(n));
    data.y.resize(static_cast<std::size_t>(n));
    data.z.resize(static_cast<std::size_t>(n));
    data.gene.resize(static_cast<std::size_t>(n), 1);
    data.confidence.resize(static_cast<std::size_t>(n));
    data.prior_segmentation.resize(static_cast<std::size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        data.x[static_cast<std::size_t>(i)] = i * 0.5;
        data.y[static_cast<std::size_t>(i)] = i * 0.25;
        data.z[static_cast<std::size_t>(i)] = 10.0 + i;
        data.confidence[static_cast<std::size_t>(i)] = 0.5 + 0.01 * i;
        // Alternating prior labels 1 and 2, every third molecule unassigned.
        data.prior_segmentation[static_cast<std::size_t>(i)] = (i % 3 == 0) ? 0 : (i % 2) + 1;
    }
    return data;
}

} // namespace

TEST(CellStats, ComputesRowsFromMolecules) {
    const auto data = make_data(20);
    // Two cells with unordered ids; clusters 1, 2, 2, 3, 3, 3 on the second.
    const std::vector<std::vector<int>> cells = {{19, 0, 7, 7 + 1, 3, 12}, {1, 2, 4, 5, 6, 9}};
    std::vector<std::vector<std::int32_t>> ids;
    for (const auto& c : cells) ids.emplace_back(c.begin(), c.end());
    std::vector<double> assignment_confidence(20);
    for (int i = 0; i < 20; ++i) assignment_confidence[static_cast<std::size_t>(i)] = 0.1 * i;
    std::vector<int> clusters(20, 1);
    for (int i : {2, 4}) clusters[static_cast<std::size_t>(i)] = 2;
    for (int i : {5, 6, 9}) clusters[static_cast<std::size_t>(i)] = 3;
    const std::vector<int> cluster_per_cell = {4, 5}, lifespan = {7, 8};

    const auto rows = baysor::compute_cell_stats_rows(
        data, ids, &assignment_confidence, clusters, cluster_per_cell, lifespan);
    ASSERT_EQ(rows.size(), 2u);
    for (std::size_t c = 0; c < 2; ++c) {
        EXPECT_EQ(rows[c].cluster, cluster_per_cell[c]);
        EXPECT_EQ(rows[c].lifespan, lifespan[c]);
        EXPECT_EQ(rows[c].n_transcripts, 6);
    }

    // Spot checks against the data: molecule 19 has label 2, 7 has 2, 8 has 1,
    // 3 has 0, 12 has 0, 0 has 0.
    std::unordered_map<int, int> prior(rows[0].prior_counts.begin(), rows[0].prior_counts.end());
    EXPECT_EQ(prior.at(2), 2);
    EXPECT_EQ(prior.at(1), 1);
    EXPECT_EQ(prior.size(), 2u);
    EXPECT_DOUBLE_EQ(rows[0].x, (19 + 0 + 7 + 8 + 3 + 12) * 0.5 / 6);
    // Cluster modes of the second cell: cluster 3 has 3 molecules, then
    // cluster 2 with 2.
    EXPECT_DOUBLE_EQ(rows[1].max_cluster_frac, 3.0 / 6.0);
    EXPECT_EQ(rows[1].second_cluster_count, 2);

    // Without assignment confidence or clusters the columns stay NaN.
    const auto bare = baysor::compute_cell_stats_rows(
        data, ids, nullptr, {}, {}, {});
    EXPECT_TRUE(std::isnan(bare[0].avg_assignment_confidence));
    EXPECT_TRUE(std::isnan(bare[0].max_cluster_frac));
    EXPECT_EQ(bare[0].second_cluster_count, -1);
    EXPECT_EQ(bare[0].x, rows[0].x);
}
