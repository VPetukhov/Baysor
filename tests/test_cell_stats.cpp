// Per-cell statistics of the `run` output stage (cell_molecule_sums,
// cell_cluster_modes): the molecule loops are templated on the run's
// molecule-ID type. An `int` loop variable truncated the IDs above 2^31
// molecules and indexed the per-molecule arrays out of bounds, which no test
// with a real 2^31-molecule input can reproduce here (the host has 60 GB);
// these tests check that both instantiations agree and that the wide one is
// linked, and tools/check_narrowing.py is the gate for the arithmetic.

#include <gtest/gtest.h>

#include "baysor/data_loading/data.h"
#include "baysor/processing/models/cell_stats.h"

#include <cstdint>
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

TEST(CellStats, WideIdsMatchNarrow) {
    const auto data = make_data(20);
    const std::vector<int> ids = {19, 0, 7, 7 + 1, 3, 12};   // duplicates are allowed
    std::vector<std::int32_t> ids32(ids.begin(), ids.end());
    std::vector<std::int64_t> ids64(ids.begin(), ids.end());
    const std::vector<double> assignment_confidence = [] {
        std::vector<double> v(20);
        for (int i = 0; i < 20; ++i) v[static_cast<std::size_t>(i)] = 0.1 * i;
        return v;
    }();

    const auto narrow = baysor::cell_molecule_sums<baysor::NarrowMoleculeIndex>(
        data, &assignment_confidence, ids32.data(), static_cast<std::int64_t>(ids.size()));
    const auto wide = baysor::cell_molecule_sums<baysor::WideMoleculeIndex>(
        data, &assignment_confidence, ids64.data(), static_cast<std::int64_t>(ids.size()));

    EXPECT_EQ(wide.n_molecules, static_cast<std::int64_t>(ids.size()));
    EXPECT_EQ(narrow.n_molecules, wide.n_molecules);
    EXPECT_EQ(narrow.sum_x, wide.sum_x);
    EXPECT_EQ(narrow.sum_y, wide.sum_y);
    EXPECT_EQ(narrow.sum_z, wide.sum_z);
    EXPECT_EQ(narrow.sum_confidence, wide.sum_confidence);
    EXPECT_EQ(narrow.sum_assignment_confidence, wide.sum_assignment_confidence);
    EXPECT_EQ(narrow.prior_counts, wide.prior_counts);

    // Spot checks against the data: molecule 19 has label 2, 7 has 2, 8 has 1,
    // 3 has 0, 12 has 0, 0 has 0.
    EXPECT_EQ(wide.prior_counts.at(2), 2);
    EXPECT_EQ(wide.prior_counts.at(1), 1);
    EXPECT_EQ(wide.prior_counts.size(), 2u);

    // Without assignment confidence the sum stays 0.
    const auto no_ac = baysor::cell_molecule_sums<baysor::WideMoleculeIndex>(
        data, nullptr, ids64.data(), static_cast<std::int64_t>(ids.size()));
    EXPECT_EQ(no_ac.sum_assignment_confidence, 0.0);
    EXPECT_EQ(no_ac.sum_x, wide.sum_x);
}

TEST(CellStats, ClusterModesMatchAcrossIdTypes) {
    const std::vector<int> clusters = {1, 2, 2, 3, 3, 3};
    std::vector<std::int32_t> ids32 = {0, 1, 2, 3, 4, 5};
    std::vector<std::int64_t> ids64(ids32.begin(), ids32.end());
    const auto narrow = baysor::cell_cluster_modes<baysor::NarrowMoleculeIndex>(
        clusters, ids32.data(), 6);
    const auto wide = baysor::cell_cluster_modes<baysor::WideMoleculeIndex>(
        clusters, ids64.data(), 6);
    EXPECT_EQ(narrow, wide);
    EXPECT_EQ(wide.first, 3);   // cluster 3 has 3 molecules
    EXPECT_EQ(wide.second, 2);  // then cluster 2 with 2
    EXPECT_EQ(baysor::cell_cluster_modes<baysor::WideMoleculeIndex>(clusters, ids64.data(), 0),
              (std::pair<std::int64_t, std::int64_t>{0, 0}));
}
