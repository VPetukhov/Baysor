// Interactions of the expected-count matrix (wave 3) with checkpoints and the
// resource estimate:
//  - a run resumed from a BMM checkpoint (before the history window) or from
//    the post-segmentation checkpoint writes the same expected counts as an
//    uninterrupted run, also with --tol > 0;
//  - `expected_counts` is part of the --resume parameter check;
//  - the --dry-run estimate counts the accumulator (36 B / molecule, 72 B
//    with --tol > 0).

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
using baysor_test::read_text_file;
using baysor_test::TempDir;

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
    in.tol_positive = true;
    const auto tol = baysor::estimate_resources(in);
    EXPECT_DOUBLE_EQ(tol.peak_rss_bytes - base, 72.0 * 1e6);
    EXPECT_NE(baysor::format_estimate_report(tol).find("on (72 B per molecule with --tol > 0)"),
              std::string::npos);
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

struct CliRun {
    int exit_code = -1;
    std::string out;  // stdout + stderr
};

CliRun baysor_cli(const TempDir& tmp, const std::string& args, const std::string& env = "") {
    static int counter = 0;
    const std::string id = std::to_string(counter++);
    const fs::path script = tmp.path / ("cmd_" + id + ".sh");
    const fs::path log = tmp.path / ("cmd_" + id + ".out");
    {
        std::ofstream f(script);
        f << "exec env " << env << " '" << BAYSOR_CLI_PATH << "' " << args << " > '" << log.string()
          << "' 2>&1\n";
    }
    const int status = std::system(("sh '" + script.string() + "'").c_str());
    CliRun r;
    if (status >= 0 && WIFEXITED(status)) r.exit_code = WEXITSTATUS(status);
    r.out = read_text_file(log);
    return r;
}

// `nx` x `ny` cells of 40 molecules on a 12-unit grid, 5 genes with
// cell-type-specific frequencies, uniform noise, prior labels `cell_id`.
std::string write_cells_csv(const TempDir& tmp, const std::string& name, int nx, int ny) {
    std::mt19937 rng(7);
    std::normal_distribution<double> jitter(0.0, 1.6);
    std::uniform_real_distribution<double> unif_x(0.0, 12.0 * nx), unif_y(0.0, 12.0 * ny);
    std::uniform_int_distribution<int> any_gene(0, 4);
    const char* genes[] = {"A", "B", "C", "D", "E"};
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene,cell_id\n";
    for (int c = 0; c < nx * ny; ++c) {
        const double cx = 6.0 + 12.0 * (c % nx), cy = 6.0 + 12.0 * (c / nx);
        for (int i = 0; i < 40; ++i) {
            const int g = (i % 3 == 0) ? any_gene(rng) : (c % 3) + (i % 2);
            f << cx + jitter(rng) << "," << cy + jitter(rng) << "," << genes[g] << ","
              << (i % 4 == 0 ? 0 : c + 1) << "\n";
        }
    }
    for (int i = 0; i < 4 * nx * ny; ++i) {
        f << unif_x(rng) << "," << unif_y(rng) << "," << genes[any_gene(rng)] << ",0\n";
    }
    return (tmp.path / name).string();
}

std::string run_args(const std::string& csv, const fs::path& out, const std::string& extra = "",
                     int threads = 2) {
    // 60 iterations: the fixed 50-iteration vote window starts at iteration
    // 11, so iterations 1..10 can be checkpointed (see tracing.h,
    // vote_window_depth). TSV counts: Loom (HDF5) files differ in metadata
    // bytes between any two runs.
    return "run '" + csv + "' :cell_id --prior-segmentation-confidence 0.5 -m 10 -s 3 --n-clusters 2"
           " --count-matrix-format tsv --iters 60 -t " + std::to_string(threads) + " -o '" + out.string() +
           "'" + extra;
}

// Result files of two runs are identical (logs skipped; the CLI comment and
// `threads` of the parameter dump and the command in the reports masked).
void expect_same_outputs(const fs::path& a, const fs::path& b) {
    auto files = [](const fs::path& dir) {
        std::vector<std::string> names;
        for (const auto& e : fs::directory_iterator(dir)) {
            if (e.is_regular_file() && e.path().extension() != ".log") {
                names.push_back(e.path().filename().string());
            }
        }
        std::sort(names.begin(), names.end());
        return names;
    };
    const auto names = files(a);
    EXPECT_EQ(names, files(b));
    EXPECT_FALSE(names.empty());
    for (const auto& name : names) {
        if (!fs::exists(b / name)) continue;
        std::string ta = read_text_file(a / name), tb = read_text_file(b / name);
        for (std::string* t : {&ta, &tb}) {
            *t = std::regex_replace(*t, std::regex("^# CLI params:[^\n]*"), "# CLI");
            *t = std::regex_replace(*t, std::regex("\nthreads = [0-9]+"), "\nthreads = X");
            *t = std::regex_replace(*t, std::regex("<tr><td>Command</td><td><code>[^<]*</code>"), "C");
            // The provenance record names the exact command and thread count.
            if (name == "run_info.json") {
                *t = std::regex_replace(*t, std::regex("\"command\": \"[^\"]*\""), "\"command\": \"X\"");
                *t = std::regex_replace(*t, std::regex("\"threads\": [0-9]+"), "\"threads\": X");
            }
        }
        EXPECT_TRUE(ta == tb) << name << " differs between " << a << " and " << b;
    }
}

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
        // --tol > 0: two accumulator blocks, no BMM checkpoints
        {"bmm_final", " --tol 0.001", "Segmentation restored from the checkpoint"},
    };
    int i = 0;
    for (const auto& c : cases) {
        SCOPED_TRACE(c.point + c.extra);
        const fs::path ref = tmp.path / ("ref_" + std::to_string(i));
        const fs::path out = tmp.path / ("out_" + std::to_string(i++));
        const auto r = baysor_cli(tmp, run_args(csv, ref, c.extra));
        ASSERT_EQ(r.exit_code, 0) << r.out;
        const std::string expected = read_text_file(ref / "segmentation_counts_expected.tsv");
        ASSERT_FALSE(expected.empty());
        EXPECT_NE(expected, read_text_file(ref / "segmentation_counts.tsv"));

        const auto first = baysor_cli(tmp, run_args(csv, out, c.extra), "BAYSOR_TEST_INTERRUPT_AT=" + c.point);
        ASSERT_EQ(first.exit_code, 143) << first.out;
        EXPECT_FALSE(fs::exists(out / "segmentation_counts_expected.tsv"));
        const auto resumed = baysor_cli(tmp, run_args(csv, out, c.extra + " --resume"));
        ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
        EXPECT_NE(resumed.out.find(c.expect), std::string::npos) << resumed.out;
        // Rebuilt in the window after a BMM checkpoint, restored otherwise
        const bool rebuilt = c.point.rfind("bmm:", 0) == 0;
        EXPECT_EQ(resumed.out.find("Expected counts:") != std::string::npos, rebuilt) << resumed.out;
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
    const auto first = baysor_cli(tmp, run_args(csv, off, " --no-expected-counts"),
                                  "BAYSOR_TEST_INTERRUPT_AT=bmm_final");
    ASSERT_EQ(first.exit_code, 143) << first.out;
    const auto with = baysor_cli(tmp, run_args(csv, off, " --resume"));
    EXPECT_EQ(with.exit_code, 1) << with.out;
    EXPECT_NE(with.out.find("segmentation.expected_counts = false in the checkpoint, not set now"),
              std::string::npos) << with.out;
    EXPECT_FALSE(fs::exists(off / "segmentation_counts.tsv"));
    const auto same = baysor_cli(tmp, run_args(csv, off, " --no-expected-counts --resume"));
    ASSERT_EQ(same.exit_code, 0) << same.out;
    EXPECT_TRUE(fs::exists(off / "segmentation_counts.tsv"));
    EXPECT_FALSE(fs::exists(off / "segmentation_counts_expected.tsv"));

    // And the reverse, from a checkpoint during the iterations.
    const fs::path on = tmp.path / "on";
    ASSERT_EQ(baysor_cli(tmp, run_args(csv, on), "BAYSOR_TEST_INTERRUPT_AT=bmm:10").exit_code, 143);
    const auto without = baysor_cli(tmp, run_args(csv, on, " --no-expected-counts --resume"));
    EXPECT_EQ(without.exit_code, 1) << without.out;
    EXPECT_NE(without.out.find("segmentation.expected_counts = (not set) in the checkpoint, false now"),
              std::string::npos) << without.out;
    const fs::path cfg = tmp.path / "off.toml";
    {
        std::ofstream f(cfg);
        f << "[segmentation]\nexpected_counts = false\n";
    }
    const auto via_config = baysor_cli(tmp, run_args(csv, on, " -c '" + cfg.string() + "' --resume"));
    EXPECT_EQ(via_config.exit_code, 1) << via_config.out;
    EXPECT_NE(via_config.out.find("segmentation.expected_counts"), std::string::npos) << via_config.out;
    const auto resumed = baysor_cli(tmp, run_args(csv, on, " --resume"));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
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
        {" --tol 0.01", "expected counts  on (72 B per molecule with --tol > 0)"},
        {" --no-expected-counts", "expected counts  off (--no-expected-counts)"},
    };
    for (const auto& c : cases) {
        const auto r = baysor_cli(tmp, run_args(csv, out, std::string(" --dry-run") + c.extra));
        ASSERT_EQ(r.exit_code, 0) << r.out;
        EXPECT_NE(r.out.find(c.line), std::string::npos) << c.extra << "\n" << r.out;
        EXPECT_FALSE(fs::exists(out));
    }
}

#endif  // CLI tests

}  // namespace
