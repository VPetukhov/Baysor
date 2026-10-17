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
#include "baysor/utils/options.h"

#include "test_cov_helpers.h"

namespace {

using baysor::QcCellStats;
using baysor::QcFlagSummary;
using baysor::QcOptions;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// A clean cell: stable assignment and (almost) a single molecule cluster.
QcCellStats make_cell(int n = 100) {
    QcCellStats c;
    c.n_transcripts = n;
    c.avg_assignment_confidence = 0.9;
    c.second_cluster_count = n / 20;
    return c;
}

bool has_flag(const std::string& flags, const std::string& name) {
    return flags.find(name) != std::string::npos;
}

std::vector<std::string> run(const std::vector<QcCellStats>& cells,
                             const QcOptions& opts = QcOptions{},
                             const std::map<int, long long>& prior_totals = {}) {
    return baysor::compute_qc_flags(cells, opts, prior_totals);
}

TEST(QcFlags, CleanCellHasNoFlags) {
    auto flags = run({make_cell()});
    ASSERT_EQ(flags.size(), 1u);
    EXPECT_TRUE(flags[0].empty());
}

TEST(QcFlags, DefaultThresholds) {
    const QcOptions opts;
    EXPECT_DOUBLE_EQ(opts.prior_dominant_frac, 0.5);
    EXPECT_DOUBLE_EQ(opts.prior_split_share, 0.5);
    EXPECT_DOUBLE_EQ(opts.unstable_confidence, 0.7);
    EXPECT_DOUBLE_EQ(opts.prior_merge_frac, 0.2);
    EXPECT_DOUBLE_EQ(opts.admixed_cluster_frac, 0.3);
    EXPECT_EQ(opts.admixed_min_molecules, 10);
    EXPECT_EQ(opts.separator, ";");
    EXPECT_TRUE(baysor::qc_options_are_default(opts));
}

// --- fragment_unstable ------------------------------------------------------

TEST(QcFlags, FragmentUnstable) {
    auto low = make_cell();
    low.avg_assignment_confidence = 0.3;
    auto clean = make_cell();
    auto flags = run({low, clean});
    EXPECT_EQ(flags[0], "fragment_unstable");
    EXPECT_TRUE(flags[1].empty());
}

TEST(QcFlags, FragmentUnstableBoundary) {
    auto at = make_cell();
    at.avg_assignment_confidence = 0.7;  // not < threshold
    auto below = make_cell();
    below.avg_assignment_confidence = 0.69;
    auto flags = run({at, below});
    EXPECT_FALSE(has_flag(flags[0], "fragment_unstable"));
    EXPECT_TRUE(has_flag(flags[1], "fragment_unstable"));
}

TEST(QcFlags, FragmentUnstableSkippedWithoutHistory) {
    auto cell = make_cell();
    cell.avg_assignment_confidence = kNaN;
    EXPECT_TRUE(run({cell})[0].empty());
}

// --- admixed ----------------------------------------------------------------

TEST(QcFlags, Admixed) {
    auto mixed = make_cell();
    mixed.second_cluster_count = 45;
    auto flags = run({mixed, make_cell()});
    EXPECT_EQ(flags[0], "admixed");
    EXPECT_TRUE(flags[1].empty());
}

TEST(QcFlags, AdmixedBoundary) {
    auto at = make_cell();
    at.second_cluster_count = 30;  // share 0.3 >= threshold
    auto below = make_cell();
    below.second_cluster_count = 29;
    auto flags = run({at, below});
    EXPECT_TRUE(has_flag(flags[0], "admixed"));
    EXPECT_FALSE(has_flag(flags[1], "admixed"));
}

TEST(QcFlags, AdmixedRequiresMinMolecules) {
    // 40% from a second cluster, but only 8 molecules: too few to call.
    auto small = make_cell(20);
    small.second_cluster_count = 8;
    auto at_min = make_cell(25);
    at_min.second_cluster_count = 10;
    auto flags = run({small, at_min});
    EXPECT_FALSE(has_flag(flags[0], "admixed"));
    EXPECT_TRUE(has_flag(flags[1], "admixed"));

    QcOptions opts;
    opts.admixed_min_molecules = 0;
    EXPECT_TRUE(has_flag(run({small}, opts)[0], "admixed"));
}

TEST(QcFlags, AdmixedSkippedWithoutClustering) {
    auto cell = make_cell();
    cell.second_cluster_count = -1;
    EXPECT_TRUE(run({cell})[0].empty());
}

// --- fragment_prior ---------------------------------------------------------

TEST(QcFlags, FragmentPrior) {
    std::map<int, long long> totals{{7, 100}};

    auto fragment = make_cell(40);
    fragment.prior_counts = {{7, 40}};  // 40% of prior 7 -> fragment
    auto owner = make_cell(60);
    owner.prior_counts = {{7, 60}};     // 60% of prior 7 -> not a fragment

    auto flags = run({fragment, owner}, QcOptions{}, totals);
    EXPECT_EQ(flags[0], "fragment_prior");
    EXPECT_FALSE(has_flag(flags[1], "fragment_prior"));
}

TEST(QcFlags, FragmentPriorRequiresDominantShare) {
    std::map<int, long long> totals{{7, 100}, {8, 1000}};
    auto cell = make_cell(100);
    // Prior 8 is dominant but supplies only 45% of the cell (< 0.5).
    cell.prior_counts = {{7, 10}, {8, 45}};
    auto flags = run({cell}, QcOptions{}, totals);
    EXPECT_FALSE(has_flag(flags[0], "fragment_prior"));
}

TEST(QcFlags, FragmentPriorTotalsFromCellsWhenMissing) {
    // No global totals: label sizes are summed over the cells.
    auto a = make_cell(30);
    a.prior_counts = {{3, 30}};
    auto b = make_cell(70);
    b.prior_counts = {{3, 70}};
    auto flags = run({a, b});
    EXPECT_TRUE(has_flag(flags[0], "fragment_prior"));   // 30 of 100
    EXPECT_FALSE(has_flag(flags[1], "fragment_prior"));  // 70 of 100
}

// --- merged_prior -----------------------------------------------------------

TEST(QcFlags, MergedPrior) {
    auto merged = make_cell(100);
    merged.prior_counts = {{1, 50}, {2, 50}};
    std::map<int, long long> totals{{1, 100}, {2, 100}};
    auto flags = run({merged}, QcOptions{}, totals);
    EXPECT_EQ(flags[0], "merged_prior");
}

TEST(QcFlags, MergedPriorBoundary) {
    std::map<int, long long> totals{{1, 80}, {2, 20}, {3, 19}};
    auto at = make_cell(100);
    at.prior_counts = {{1, 80}, {2, 20}};  // second label at exactly 20%
    auto below = make_cell(100);
    below.prior_counts = {{1, 80}, {3, 19}};
    auto flags = run({at, below}, QcOptions{}, totals);
    EXPECT_TRUE(has_flag(flags[0], "merged_prior"));
    EXPECT_FALSE(has_flag(flags[1], "merged_prior"));
}

TEST(QcFlags, NoPriorFlagsWithoutPrior) {
    auto flags = run({make_cell()});
    EXPECT_FALSE(has_flag(flags[0], "fragment_prior"));
    EXPECT_FALSE(has_flag(flags[0], "merged_prior"));
}

// --- options, ordering, summary ---------------------------------------------

TEST(QcFlags, CustomThresholds) {
    QcOptions opts;
    opts.unstable_confidence = 0.95;
    opts.admixed_cluster_frac = 0.04;
    opts.admixed_min_molecules = 5;
    auto flags = run({make_cell()}, opts);
    EXPECT_EQ(flags[0], "fragment_unstable;admixed");
    EXPECT_FALSE(baysor::qc_options_are_default(opts));
}

TEST(QcFlags, CustomSeparator) {
    QcOptions opts;
    opts.separator = "|";
    auto cell = make_cell();
    cell.avg_assignment_confidence = 0.1;
    cell.second_cluster_count = 40;
    auto flags = run({cell}, opts);
    EXPECT_EQ(flags[0], "fragment_unstable|admixed");
}

TEST(QcFlags, FragmentFlagsPrecedeMergeFlags) {
    // A cell can carry both kinds; fragment-type flags are listed first.
    auto cell = make_cell(100);
    cell.avg_assignment_confidence = 0.1;
    cell.second_cluster_count = 40;
    cell.prior_counts = {{1, 60}, {2, 30}};
    std::map<int, long long> totals{{1, 1000}, {2, 30}};
    auto flags = run({cell}, QcOptions{}, totals);
    EXPECT_EQ(flags[0], "fragment_prior;fragment_unstable;merged_prior;admixed");
}

TEST(QcFlags, SummaryCounts) {
    auto low = make_cell();
    low.avg_assignment_confidence = 0.1;
    auto mixed = make_cell();
    mixed.second_cluster_count = 50;
    mixed.avg_assignment_confidence = 0.1;
    auto clean = make_cell();
    QcFlagSummary summary;
    baysor::compute_qc_flags({low, mixed, clean}, QcOptions{}, {}, &summary);
    EXPECT_EQ(summary.n_cells, 3);
    EXPECT_EQ(summary.n_flagged_cells, 2);
    EXPECT_EQ(summary.per_flag.at("fragment_unstable"), 2);
    EXPECT_EQ(summary.per_flag.at("admixed"), 1);
    EXPECT_EQ(summary.per_flag.count("merged_prior"), 0u);
}

TEST(QcFlags, ConfigSectionAndParamsDump) {
    baysor_test::TempDir tmp{"qc_flags_cfg"};
    const auto cfg = tmp.write("cfg.toml",
        "[qc]\n"
        "unstable_confidence = 0.6\n"
        "admixed_cluster_frac = 0.35\n"
        "admixed_min_molecules = 4\n"
        "prior_merge_frac = 0.3\n"
        "prior_dominant_frac = 0.55\n"
        "prior_split_share = 0.4\n"
        "separator = \"|\"\n");
    const auto opts = baysor::load_config(cfg);
    EXPECT_DOUBLE_EQ(opts.qc.unstable_confidence, 0.6);
    EXPECT_DOUBLE_EQ(opts.qc.admixed_cluster_frac, 0.35);
    EXPECT_EQ(opts.qc.admixed_min_molecules, 4);
    EXPECT_DOUBLE_EQ(opts.qc.prior_merge_frac, 0.3);
    EXPECT_DOUBLE_EQ(opts.qc.prior_dominant_frac, 0.55);
    EXPECT_DOUBLE_EQ(opts.qc.prior_split_share, 0.4);
    EXPECT_EQ(opts.qc.separator, "|");

    baysor::save_params_toml(opts, "cmd", tmp.file("custom.toml"));
    const auto dump = baysor_test::read_text_file(tmp.file("custom.toml"));
    EXPECT_NE(dump.find("[qc]\n"), std::string::npos);
    EXPECT_NE(dump.find("unstable_confidence = 0.6\n"), std::string::npos);
    EXPECT_NE(dump.find("admixed_cluster_frac = 0.35\n"), std::string::npos);
    EXPECT_NE(dump.find("admixed_min_molecules = 4\n"), std::string::npos);
    EXPECT_NE(dump.find("separator = \"|\"\n"), std::string::npos);

    // Default QC options leave the params dump unchanged.
    baysor::save_params_toml(baysor::RunOptions{}, "cmd", tmp.file("default.toml"));
    const auto def = baysor_test::read_text_file(tmp.file("default.toml"));
    EXPECT_EQ(def.find("[qc]"), std::string::npos);
}

// The cell-stats writers append the qc_flags column verbatim.
TEST(QcFlags, CellStatsCsvWritesFlags) {
    baysor_test::TempDir tmp{"qc_flags_csv"};
    Eigen::MatrixXd stats(2, 1);
    stats << 1.0, 2.0;
    std::vector<std::string> names{"cell_1", "cell_2"};
    std::vector<std::string> cols{"n_transcripts"};
    std::vector<std::string> flags{"", "fragment_unstable;admixed"};

    baysor::save_cell_stat_df(stats, names, cols, tmp.file("cells.csv"), &flags);

    auto values = baysor_test::csv_column(tmp.file("cells.csv"), "qc_flags");
    ASSERT_EQ(values.size(), 2u);
    EXPECT_EQ(values[0], "");
    EXPECT_EQ(values[1], "fragment_unstable;admixed");

    const auto text = baysor_test::read_text_file(tmp.file("cells.csv"));
    EXPECT_EQ(text, "cell,n_transcripts,qc_flags\ncell_1,1,\ncell_2,2,fragment_unstable;admixed\n");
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
