// Interactions of the expected-count matrix (wave 3) with checkpoints and the
// resource estimate:
//  - a run resumed from a BMM checkpoint (before the history window) or from
//    the post-segmentation checkpoint writes the same expected counts as an
//    uninterrupted run;
//  - `expected_counts` is part of the --resume parameter check;
//  - the --dry-run estimate counts the accumulator (36 B / molecule).

#include <gtest/gtest.h>

#include "baysor/utils/resource_estimate.h"
#include "test_cov_helpers.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <regex>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace {

namespace fs = std::filesystem;
using baysor_test::expect_same_outputs;
using baysor_test::read_text_file;
using baysor_test::resume_run_args;
using baysor_test::TempDir;
using baysor_test::write_cells_csv;

TEST(Wave3Estimate, CountsTheExpectedCountAccumulator) {
    baysor::ResourceEstimateInputs in;
    in.n_molecules = 1000000;
    in.n_genes = 300;
    in.threads = 4;
    const double base = baysor::estimate_resources(in).peak_rss_bytes;
    in.expected_counts = true;
    const auto on = baysor::estimate_resources(in);
    EXPECT_DOUBLE_EQ(on.peak_rss_bytes - base, 36.0 * 1e6);
    const std::string report = baysor::format_estimate_report(on);
    EXPECT_NE(report.find("expected counts  on (36 B per molecule)"), std::string::npos) << report;
    EXPECT_NE(report.find("+ molecules x 36 B expected counts"), std::string::npos) << report;
    in.expected_counts = false;
    const auto off = baysor::estimate_resources(in);
    EXPECT_DOUBLE_EQ(off.peak_rss_bytes, base);
    EXPECT_NE(baysor::format_estimate_report(off).find("expected counts  off (--no-expected-counts)"),
              std::string::npos);
    // CPU and wall time do not change
    EXPECT_DOUBLE_EQ(on.cpu_seconds, off.cpu_seconds);
}

#if !defined(BAYSOR_CLI_PATH) || defined(_WIN32)

TEST(Wave3Cli, SubprocessTestsNeedPosixAndCliPath) {
    GTEST_SKIP() << "CLI tests need BAYSOR_CLI_PATH and a POSIX shell";
}

#else

using baysor_test::cli::run_cli;

TEST(Wave3Cli, ExpectedCountsOfAResumedRunMatchTheUninterruptedRun) {
    TempDir tmp("wave3_expected_resume");
    const auto csv = write_cells_csv(tmp, "mols.csv", 4, 4);
    struct Case {
        std::string point;
        std::string extra;
        std::string expect;  // in the log of the resumed run
    };
    const Case cases[] = {
        {"bmm:2", "", "continuing with iteration 3"},
        {"bmm:10", "", "continuing with iteration 11"},  // last iteration before the window
        {"bmm_final", "", "Segmentation restored from the checkpoint"},
        {"ncv", " -p", "Segmentation restored from the checkpoint"},
    };
    int i = 0;
    for (const auto& c : cases) {
        SCOPED_TRACE(c.point + c.extra);
        const fs::path ref = tmp.path / ("ref_" + std::to_string(i));
        const fs::path out = tmp.path / ("out_" + std::to_string(i++));
        const auto r = run_cli(tmp, resume_run_args(csv, ref, c.extra));
        ASSERT_EQ(r.exit_code, 0) << r.all();
        const std::string expected = read_text_file(ref / "segmentation_counts_expected.tsv");
        ASSERT_FALSE(expected.empty());
        EXPECT_NE(expected, read_text_file(ref / "segmentation_counts.tsv"));

        const auto first = run_cli(tmp, resume_run_args(csv, out, c.extra), "BAYSOR_TEST_INTERRUPT_AT=" + c.point);
        ASSERT_EQ(first.exit_code, 143) << first.all();
        EXPECT_FALSE(fs::exists(out / "segmentation_counts_expected.tsv"));
        const auto resumed = run_cli(tmp, resume_run_args(csv, out, c.extra + " --resume"));
        ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
        EXPECT_NE(resumed.all().find(c.expect), std::string::npos) << resumed.all();
        // Rebuilt in the window after a BMM checkpoint, restored otherwise
        const bool rebuilt = c.point.rfind("bmm:", 0) == 0;
        EXPECT_EQ(resumed.all().find("Expected counts:") != std::string::npos, rebuilt) << resumed.all();
        EXPECT_EQ(read_text_file(out / "segmentation_counts_expected.tsv"), expected);
        expect_same_outputs(ref, out);
    }
}

TEST(Wave3Cli, ResumeChecksTheExpectedCountsOption) {
    TempDir tmp("wave3_expected_check");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);

    // Written without expected counts after the segmentation: the
    // accumulator is gone, so resuming with them is refused.
    const fs::path off = tmp.path / "off";
    const auto first = run_cli(tmp, resume_run_args(csv, off, " --no-expected-counts"),
                                  "BAYSOR_TEST_INTERRUPT_AT=bmm_final");
    ASSERT_EQ(first.exit_code, 143) << first.all();
    const auto with = run_cli(tmp, resume_run_args(csv, off, " --resume"));
    EXPECT_EQ(with.exit_code, 1) << with.all();
    EXPECT_NE(with.all().find("segmentation.expected_counts = false in the checkpoint, not set now"),
              std::string::npos) << with.all();
    EXPECT_FALSE(fs::exists(off / "segmentation_counts.tsv"));
    const auto same = run_cli(tmp, resume_run_args(csv, off, " --no-expected-counts --resume"));
    ASSERT_EQ(same.exit_code, 0) << same.all();
    EXPECT_TRUE(fs::exists(off / "segmentation_counts.tsv"));
    EXPECT_FALSE(fs::exists(off / "segmentation_counts_expected.tsv"));

    // And the reverse, from a checkpoint during the iterations.
    const fs::path on = tmp.path / "on";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, on), "BAYSOR_TEST_INTERRUPT_AT=bmm:10").exit_code, 143);
    const auto without = run_cli(tmp, resume_run_args(csv, on, " --no-expected-counts --resume"));
    EXPECT_EQ(without.exit_code, 1) << without.all();
    EXPECT_NE(without.all().find("segmentation.expected_counts = (not set) in the checkpoint, false now"),
              std::string::npos) << without.all();
    const fs::path cfg = tmp.path / "off.toml";
    {
        std::ofstream f(cfg);
        f << "[segmentation]\nexpected_counts = false\n";
    }
    const auto via_config = run_cli(tmp, resume_run_args(csv, on, " -c '" + cfg.string() + "' --resume"));
    EXPECT_EQ(via_config.exit_code, 1) << via_config.all();
    EXPECT_NE(via_config.all().find("segmentation.expected_counts"), std::string::npos) << via_config.all();
    const auto resumed = run_cli(tmp, resume_run_args(csv, on, " --resume"));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    EXPECT_TRUE(fs::exists(on / "segmentation_counts_expected.tsv"));
}

TEST(Wave3Cli, DryRunCountsTheExpectedCountAccumulator) {
    TempDir tmp("wave3_dry_run");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    const struct {
        const char* extra;
        const char* line;
    } cases[] = {
        {"", "expected counts  on (36 B per molecule)"},
        {" --no-expected-counts", "expected counts  off (--no-expected-counts)"},
    };
    for (const auto& c : cases) {
        const auto r = run_cli(tmp, resume_run_args(csv, out, std::string(" --dry-run") + c.extra));
        ASSERT_EQ(r.exit_code, 0) << r.all();
        EXPECT_NE(r.all().find(c.line), std::string::npos) << c.extra << "\n" << r.all();
        EXPECT_FALSE(fs::exists(out));
    }
}

#endif  // CLI tests

}  // namespace
