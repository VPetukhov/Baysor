// Unit tests for the per-cell QC flag rules (src/reporting/qc_flags.cpp).
// Each flag is exercised on synthetic cells so the rules do not depend on a
// segmentation run.

#include <gtest/gtest.h>

#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "baysor/reporting/output.h"
#include "baysor/reporting/qc_flags.h"

#include "test_cov_helpers.h"

namespace {

using baysor::QcCellStats;
using baysor::QcFlagSummary;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// A clean cell: stable assignment and (almost) a single molecule cluster.
QcCellStats make_cell(int n = 100) {
    QcCellStats c;
    c.n_transcripts = n;
    c.avg_assignment_confidence = 0.9;
    c.second_cluster_count = n / 20;
    return c;
}

std::vector<std::string> run(const std::vector<QcCellStats>& cells,
                             const std::map<int, long long>& prior_totals = {}) {
    return baysor::compute_qc_flags(cells, prior_totals);
}

TEST(QcFlags, CleanCellHasNoFlags) {
    auto flags = run({make_cell()});
    ASSERT_EQ(flags.size(), 1u);
    EXPECT_TRUE(flags[0].empty());
}

// One row per scenario: the cells, the prior label totals ({} = summed over
// the cells) and the flag string of every cell.
struct FlagCase {
    const char* what;
    std::vector<QcCellStats> cells;
    std::map<int, long long> totals;
    std::vector<std::string> flags;
};

void expect_flags(const std::vector<FlagCase>& cases) {
    for (const auto& c : cases) {
        SCOPED_TRACE(c.what);
        EXPECT_EQ(run(c.cells, c.totals), c.flags);
    }
}

/// A cell with `n` molecules, the given assignment confidence, second-cluster
/// count and (prior label, count) pairs.
QcCellStats cell(int n, double confidence, int second, std::vector<std::pair<int, int>> prior = {}) {
    QcCellStats c = make_cell(n);
    c.avg_assignment_confidence = confidence;
    c.second_cluster_count = second;
    c.prior_counts = std::move(prior);
    return c;
}

TEST(QcFlags, FragmentUnstable) {
    // The rule is confidence < 0.7; no history means no flag.
    expect_flags({
        {"low confidence", {cell(100, 0.3, 5), cell(100, 0.9, 5)}, {}, {"fragment_unstable", ""}},
        {"boundary", {cell(100, 0.7, 5), cell(100, 0.69, 5)}, {}, {"", "fragment_unstable"}},
        {"no history", {cell(100, kNaN, 5)}, {}, {""}},
    });
}

TEST(QcFlags, Admixed) {
    // The rule is second-cluster share >= 0.3 with at least 10 such molecules;
    // no clustering (-1) means no flag.
    expect_flags({
        {"mixed", {cell(100, 0.9, 45), cell(100, 0.9, 5)}, {}, {"admixed", ""}},
        {"boundary", {cell(100, 0.9, 30), cell(100, 0.9, 29)}, {}, {"admixed", ""}},
        {"min molecules", {cell(20, 0.9, 8), cell(25, 0.9, 10)}, {}, {"", "admixed"}},
        {"no clustering", {cell(100, 0.9, -1)}, {}, {""}},
    });
}

// fragment_prior: kQcPriorDominantFrac and kQcPriorSplitShare of the prior label.
TEST(QcFlags, FragmentPrior) {
    expect_flags({
        {"share of the prior", {cell(40, 0.9, 2, {{7, 40}}), cell(60, 0.9, 3, {{7, 60}})},
         {{7, 100}}, {"fragment_prior", ""}},
        {"dominant share below one half", {cell(100, 0.9, 5, {{7, 10}, {8, 45}})},
         {{7, 100}, {8, 1000}}, {""}},
        // Labels 3 and 7 each supply 2 of 4 molecules: the smallest label (3)
        // is dominant whatever the order of the counts.
        {"tie goes to the smallest label",
         {cell(4, 0.9, 0, {{7, 2}, {3, 2}}), cell(4, 0.9, 0, {{3, 2}, {7, 2}})},
         {{3, 100}, {7, 3}}, {"fragment_prior;merged_prior", "fragment_prior;merged_prior"}},
        {"tie winner is a large prior", {cell(4, 0.9, 0, {{7, 2}, {3, 2}})},
         {{3, 3}, {7, 100}}, {"merged_prior"}},
        {"totals from the cells", {cell(30, 0.9, 1, {{3, 30}}), cell(70, 0.9, 3, {{3, 70}})},
         {}, {"fragment_prior", ""}},
        {"no prior", {cell(100, 0.9, 5)}, {}, {""}},
    });
}

TEST(QcFlags, MergedPrior) {
    expect_flags({
        {"two labels", {cell(100, 0.9, 5, {{1, 50}, {2, 50}})}, {{1, 100}, {2, 100}}, {"merged_prior"}},
        {"boundary at 20 %",
         {cell(100, 0.9, 5, {{1, 80}, {2, 20}}), cell(100, 0.9, 5, {{1, 80}, {3, 19}})},
         {{1, 80}, {2, 20}, {3, 19}}, {"merged_prior", ""}},
    });
}

// --- ordering, summary ------------------------------------------------------

TEST(QcFlags, FragmentFlagsPrecedeMergeFlags) {
    // A cell can carry both kinds; fragment-type flags are listed first.
    auto cell = make_cell(100);
    cell.avg_assignment_confidence = 0.1;
    cell.second_cluster_count = 40;
    cell.prior_counts = {{1, 60}, {2, 30}};
    std::map<int, long long> totals{{1, 1000}, {2, 30}};
    auto flags = run({cell}, totals);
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
    baysor::compute_qc_flags({low, mixed, clean}, {}, &summary);
    EXPECT_EQ(summary.n_cells, 3);
    EXPECT_EQ(summary.n_flagged_cells, 2);
    EXPECT_EQ(summary.per_flag.at("fragment_unstable"), 2);
    EXPECT_EQ(summary.per_flag.at("admixed"), 1);
    EXPECT_EQ(summary.per_flag.count("merged_prior"), 0u);
}

// The cell-stats writer appends the qc_flags column verbatim.
TEST(QcFlags, CellStatsCsvWritesFlags) {
    baysor_test::TempDir tmp{"qc_flags_csv"};
    Eigen::MatrixXd stats(2, 1);
    stats << 1.0, 2.0;
    std::vector<std::string> names{"cell_1", "cell_2"};
    std::vector<std::string> cols{"n_transcripts"};
    std::vector<std::string> flags{"", "fragment_unstable;admixed"};

    baysor::CellStatsMatrixRows rows(stats, names, &flags);
    baysor::save_cell_stats_rows(rows, cols, baysor::OutputStyle::Legacy, tmp.file("cells.csv"));

    const auto text = baysor_test::read_text_file(tmp.file("cells.csv"));
    EXPECT_EQ(text, "cell,n_transcripts,qc_flags\ncell_1,1,\ncell_2,2,fragment_unstable;admixed\n");
}

// The per-cell helpers of the streaming cell table apply exactly the rules of
// compute_qc_flags: a block-at-a-time caller gets the same strings.
TEST(QcFlags, PerCellHelpersMatchTheBatchRule) {
    std::vector<QcCellStats> cells;
    auto a = make_cell(100);
    a.prior_counts = {{1, 30}, {2, 40}, {3, 30}};
    auto b = make_cell(50);
    b.prior_counts = {{2, 50}};
    b.avg_assignment_confidence = 0.2;
    auto c = make_cell(10);
    c.second_cluster_count = 9;
    c.prior_counts = {{3, 10}};
    cells = {a, b, c};
    const std::map<int, long long> core_totals{{1, 1000}, {2, 1000}};

    const auto batch = baysor::compute_qc_flags(cells, core_totals);
    // The streaming caller sums the cells' own label counts first; labels the
    // core rows do not cover then fall back to the sum over the cells.
    std::map<int, long long> cell_sums;
    for (const auto& cell : cells) {
        for (const auto& [label, count] : cell.prior_counts) {
            if (label > 0 && count > 0) cell_sums[label] += count;
        }
    }
    const auto totals = baysor::qc_prior_label_totals(cell_sums, core_totals);
    ASSERT_EQ(batch.size(), cells.size());
    for (std::size_t i = 0; i < cells.size(); ++i) {
        EXPECT_EQ(baysor::qc_flag_string(baysor::qc_flags_of_cell(cells[i], totals)), batch[i])
            << i;
    }
}

// The matrix row source and a hand-written source of the same rows write the
// same table, including a NaN, and the matrix source names the cells by id.
TEST(QcFlags, StreamingCellStatsMatchTheDenseWriter) {
    baysor_test::TempDir tmp{"qc_stream_csv"};
    const std::vector<std::string> cols{"x", "n_transcripts", "area"};
    std::vector<std::string> names;
    std::vector<std::string> flags;
    Eigen::MatrixXd stats(5, 3);
    for (int r = 0; r < 5; ++r) {
        names.push_back("cell_" + std::to_string(r + 1));
        stats(r, 0) = r + 0.5;
        stats(r, 1) = 10 + r;
        stats(r, 2) = (r == 3) ? kNaN : 2.5 * r;
        flags.push_back(r % 2 == 0 ? "" : "admixed");
    }
    baysor::CellStatsMatrixRows matrix_rows(stats, names, &flags);
    baysor::save_cell_stats_rows(matrix_rows, cols, baysor::OutputStyle::Legacy,
                                 tmp.file("dense.csv"));

    // The same rows from a source that yields two per call.
    struct Source : baysor::CellStatsRowSource {
        const std::vector<std::string>& names;
        const Eigen::MatrixXd& stats;
        const std::vector<std::string>& flags;
        std::size_t at = 0;
        Source(const std::vector<std::string>& n, const Eigen::MatrixXd& s,
               const std::vector<std::string>& f) : names(n), stats(s), flags(f) {}
        bool next(std::vector<baysor::CellStatsTableRow>* out, std::size_t max_rows) override {
            out->clear();
            for (std::size_t k = 0; k < max_rows && at < names.size(); ++k, ++at) {
                baysor::CellStatsTableRow row;
                row.name = names[at];
                for (int c = 0; c < stats.cols(); ++c) row.values.push_back(stats(at, c));
                row.qc_flags = flags[at];
                out->push_back(std::move(row));
            }
            return !out->empty();
        }
    } source(names, stats, flags);
    baysor::save_cell_stats_rows(source, cols, baysor::OutputStyle::Legacy,
                                 tmp.file("stream.csv"));
    EXPECT_EQ(baysor_test::read_text_file(tmp.file("stream.csv")),
              baysor_test::read_text_file(tmp.file("dense.csv")));
}

TEST(QcFlags, CellStatsCsvWritesEmptyFlags) {
    baysor_test::TempDir tmp{"qc_flags_csv_off"};
    Eigen::MatrixXd stats(1, 1);
    stats << 1.0;
    std::vector<std::string> names{"cell_1"};
    std::vector<std::string> cols{"n_transcripts"};

    baysor::CellStatsMatrixRows rows(stats, names);
    baysor::save_cell_stats_rows(rows, cols, baysor::OutputStyle::Legacy, tmp.file("cells.csv"));
    const auto text = baysor_test::read_text_file(tmp.file("cells.csv"));
    EXPECT_EQ(text, "cell,n_transcripts,qc_flags\ncell_1,1,\n");
}

} // namespace
