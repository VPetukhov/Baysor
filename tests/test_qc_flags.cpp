// Unit tests for the per-cell QC flag rules (src/reporting/qc_flags.cpp).
// Each flag is exercised on synthetic cells so the rules do not depend on a
// segmentation run.

#include <gtest/gtest.h>

#include <limits>
#include <map>
#include <string>
#include <vector>

#include "baysor/reporting/output.h"
#include "baysor/reporting/qc_flags.h"

#include "test_cov_helpers.h"

namespace {

using baysor::QcCellStats;
using baysor::QcFlagSummary;
using baysor::QcOptions;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// A clean cell: high confidence, pure cluster, mid-range area/elongation and
/// a bounding box well inside the (0..100) test data bounds.
QcCellStats make_cell(int n = 100) {
    QcCellStats c;
    c.n_transcripts = n;
    c.avg_assignment_confidence = 0.9;
    c.max_cluster_frac = 0.9;
    c.area = 100.0;
    c.elongation = 1.2;
    return c;
}

bool has_flag(const std::string& flags, const std::string& name) {
    return flags.find(name) != std::string::npos;
}

std::vector<std::string> run(const std::vector<QcCellStats>& cells,
                             const QcOptions& opts = QcOptions{},
                             int min_molecules = 0,
                             const std::map<int, long long>& prior_totals = {}) {
    return baysor::compute_qc_flags(cells, opts, min_molecules, prior_totals);
}

TEST(QcFlags, CleanCellHasNoFlags) {
    auto flags = run({make_cell()});
    ASSERT_EQ(flags.size(), 1u);
    EXPECT_TRUE(flags[0].empty());
}

TEST(QcFlags, LowConfidence) {
    auto low = make_cell();
    low.avg_assignment_confidence = 0.3;
    auto clean = make_cell();
    auto flags = run({low, clean});
    EXPECT_TRUE(has_flag(flags[0], "low_confidence"));
    EXPECT_FALSE(has_flag(flags[1], "low_confidence"));
}

TEST(QcFlags, LowConfidenceBoundary) {
    auto at = make_cell();
    at.avg_assignment_confidence = 0.8;  // not < threshold
    auto flags = run({at});
    EXPECT_FALSE(has_flag(flags[0], "low_confidence"));
}

TEST(QcFlags, Mixed) {
    auto mixed = make_cell();
    mixed.max_cluster_frac = 0.2;
    auto flags = run({mixed});
    EXPECT_TRUE(has_flag(flags[0], "mixed"));
}

TEST(QcFlags, NearMin) {
    QcOptions opts;
    auto small = make_cell(21);
    auto big = make_cell(100);
    auto flags = run({small, big}, opts, /*min_molecules=*/20);
    EXPECT_TRUE(has_flag(flags[0], "near_min"));
    EXPECT_FALSE(has_flag(flags[1], "near_min"));
}

TEST(QcFlags, NearMinDisabledWhenMinIsZero) {
    auto flags = run({make_cell(5)}, QcOptions{}, /*min_molecules=*/0);
    EXPECT_FALSE(has_flag(flags[0], "near_min"));
}

TEST(QcFlags, SizeOutlier) {
    std::vector<QcCellStats> cells;
    for (int i = 0; i < 20; ++i) {
        auto c = make_cell();
        c.area = 100.0 + i;
        cells.push_back(c);
    }
    auto big = make_cell();
    big.area = 1.0e6;
    cells.push_back(big);

    auto flags = run(cells);
    for (int i = 0; i < 20; ++i) {
        EXPECT_FALSE(has_flag(flags[i], "size_outlier")) << "cell " << i;
    }
    EXPECT_TRUE(has_flag(flags[20], "size_outlier"));
}

TEST(QcFlags, ShapeOutlier) {
    std::vector<QcCellStats> cells;
    for (int i = 0; i < 20; ++i) {
        auto c = make_cell();
        c.elongation = 1.0 + 0.01 * i;
        cells.push_back(c);
    }
    auto elongated = make_cell();
    elongated.elongation = 50.0;
    cells.push_back(elongated);

    auto flags = run(cells);
    EXPECT_FALSE(has_flag(flags[0], "shape_outlier"));
    EXPECT_TRUE(has_flag(flags[20], "shape_outlier"));
}

TEST(QcFlags, PriorSplit) {
    std::map<int, long long> totals{{7, 100}};

    auto fragment = make_cell(40);
    fragment.prior_counts = {{7, 40}};  // 40% of prior 7 -> split fragment
    auto owner = make_cell(60);
    owner.prior_counts = {{7, 60}};     // 60% of prior 7 -> not a fragment

    auto flags = run({fragment, owner}, QcOptions{}, 0, totals);
    EXPECT_TRUE(has_flag(flags[0], "prior_split"));
    EXPECT_FALSE(has_flag(flags[1], "prior_split"));
}

TEST(QcFlags, PriorSplitRequiresDominantShare) {
    std::map<int, long long> totals{{7, 100}};
    auto cell = make_cell(100);
    // Only 30% of the cell comes from prior 7: below prior_dominant_frac.
    cell.prior_counts = {{7, 30}, {8, 70}};
    auto flags = run({cell}, QcOptions{}, 0, totals);
    EXPECT_FALSE(has_flag(flags[0], "prior_split"));
}

TEST(QcFlags, PriorMerged) {
    auto merged = make_cell(100);
    merged.prior_counts = {{1, 50}, {2, 50}};
    std::map<int, long long> totals{{1, 100}, {2, 100}};
    auto flags = run({merged}, QcOptions{}, 0, totals);
    EXPECT_TRUE(has_flag(flags[0], "prior_merged"));
}

TEST(QcFlags, NoPriorFlagsWithoutPrior) {
    auto flags = run({make_cell()});
    EXPECT_FALSE(has_flag(flags[0], "prior_split"));
    EXPECT_FALSE(has_flag(flags[0], "prior_merged"));
}

TEST(QcFlags, CustomSeparator) {
    QcOptions opts;
    opts.separator = "|";
    auto cell = make_cell();
    cell.avg_assignment_confidence = 0.1;
    cell.max_cluster_frac = 0.1;
    auto flags = run({cell}, opts);
    EXPECT_EQ(flags[0].find("low_confidence|mixed"), 0u);
}

TEST(QcFlags, SummaryCounts) {
    auto low = make_cell();
    low.avg_assignment_confidence = 0.1;
    auto clean = make_cell();
    QcFlagSummary summary;
    baysor::compute_qc_flags({low, clean}, QcOptions{}, 0, {}, &summary);
    EXPECT_EQ(summary.n_cells, 2);
    EXPECT_EQ(summary.n_flagged_cells, 1);
    EXPECT_EQ(summary.per_flag.at("low_confidence"), 1);
}

TEST(QcFlags, MultipleFlagsJoined) {
    auto cell = make_cell(21);
    cell.avg_assignment_confidence = 0.1;
    cell.max_cluster_frac = 0.1;
    auto flags = run({cell}, QcOptions{}, 20);
    EXPECT_TRUE(has_flag(flags[0], "low_confidence"));
    EXPECT_TRUE(has_flag(flags[0], "mixed"));
    EXPECT_TRUE(has_flag(flags[0], "near_min"));
}

// The cell-stats writers append the qc_flags column verbatim.
TEST(QcFlags, CellStatsCsvWritesFlags) {
    baysor_test::TempDir tmp{"qc_flags_csv"};
    Eigen::MatrixXd stats(2, 1);
    stats << 1.0, 2.0;
    std::vector<std::string> names{"cell_1", "cell_2"};
    std::vector<std::string> cols{"n_transcripts"};
    std::vector<std::string> flags{"", "mixed;near_min"};

    baysor::save_cell_stat_df(stats, names, cols, tmp.file("cells.csv"), &flags);

    auto values = baysor_test::csv_column(tmp.file("cells.csv"), "qc_flags");
    ASSERT_EQ(values.size(), 2u);
    EXPECT_EQ(values[0], "");
    EXPECT_EQ(values[1], "mixed;near_min");

    const auto text = baysor_test::read_text_file(tmp.file("cells.csv"));
    EXPECT_EQ(text, "cell,n_transcripts,qc_flags\ncell_1,1,\ncell_2,2,mixed;near_min\n");
}

TEST(QcFlags, CellStatsCsvUnchangedWithoutFlags) {
    baysor_test::TempDir tmp{"qc_flags_csv_off"};
    Eigen::MatrixXd stats(1, 1);
    stats << 1.0;
    std::vector<std::string> names{"cell_1"};
    std::vector<std::string> cols{"n_transcripts"};

    baysor::save_cell_stat_df(stats, names, cols, tmp.file("cells.csv"));
    const auto text = baysor_test::read_text_file(tmp.file("cells.csv"));
    EXPECT_EQ(text, "cell,n_transcripts\ncell_1,1\n");
}

} // namespace
