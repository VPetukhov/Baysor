// Interactions of the wave-2 features with checkpoints, reports and each other:
//  - --resume does not check the [qc] thresholds (the flags are recomputed);
//  - --crop auto with --resume reuses the bounds of the checkpoint;
//  - --dry-run writes nothing, also with --resume and a checkpoint directory;
//  - qc_flags in every output style and the QC flag counts in the
//    segmentation report.

#include <gtest/gtest.h>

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

#if !defined(BAYSOR_CLI_PATH) || defined(_WIN32)

TEST(Wave2Cli, SubprocessTestsNeedPosixAndCliPath) {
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

std::string csv_header(const fs::path& path) {
    const std::string text = read_text_file(path);
    return text.substr(0, text.find('\n'));
}

TEST(Wave2Cli, CropAutoWithResumeReusesTheCheckpointBounds) {
    TempDir tmp("wave2_crop_resume");
    const auto csv = write_cells_csv(tmp, "mols.csv", 6, 6);
    const std::string extra = " --crop auto:600";
    const auto ref = baysor_cli(tmp, run_args(csv, tmp.path / "ref", extra));
    ASSERT_EQ(ref.exit_code, 0) << ref.out;
    EXPECT_NE(ref.out.find("auto crop:"), std::string::npos) << ref.out;

    const fs::path out = tmp.path / "out";
    const auto first = baysor_cli(tmp, run_args(csv, out, extra), "BAYSOR_TEST_INTERRUPT_AT=bmm:10");
    ASSERT_EQ(first.exit_code, 143) << first.out;
    const auto resumed = baysor_cli(tmp, run_args(csv, out, extra + " --resume"));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
    EXPECT_NE(resumed.out.find("the window is not chosen again; using the bounds of the checkpoint"),
              std::string::npos) << resumed.out;
    EXPECT_EQ(resumed.out.find("Choosing an automatic crop"), std::string::npos) << resumed.out;
    EXPECT_NE(resumed.out.find("continuing with iteration 11"), std::string::npos) << resumed.out;
    expect_same_outputs(tmp.path / "ref", out);

    // Without --crop the cropped checkpoint does not match.
    const fs::path out2 = tmp.path / "out2";
    ASSERT_EQ(baysor_cli(tmp, run_args(csv, out2, extra), "BAYSOR_TEST_INTERRUPT_AT=bmm:10").exit_code, 143);
    const auto uncropped = baysor_cli(tmp, run_args(csv, out2, " --resume"));
    EXPECT_EQ(uncropped.exit_code, 1) << uncropped.out;
    EXPECT_NE(uncropped.out.find("molecules.x_m"), std::string::npos) << uncropped.out;

    // A malformed --crop is rejected before anything is written.
    const auto bad = baysor_cli(tmp, run_args(csv, tmp.path / "bad", " --crop dense"));
    EXPECT_EQ(bad.exit_code, 1);
    EXPECT_NE(bad.out.find("Invalid --crop value"), std::string::npos) << bad.out;
    EXPECT_FALSE(fs::exists(tmp.path / "bad"));
}

TEST(Wave2Cli, ResumeAcceptsOtherQcThresholds) {
    TempDir tmp("wave2_resume_qc");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    {
        std::ofstream f(tmp.path / "qc.toml");
        f << "[qc]\nunstable_confidence = 0.9\nseparator = \"|\"\n";
    }
    const std::string qc = " -c '" + (tmp.path / "qc.toml").string() + "'";
    const fs::path out = tmp.path / "out";
    const auto first = baysor_cli(tmp, run_args(csv, out), "BAYSOR_TEST_INTERRUPT_AT=bmm:10");
    ASSERT_EQ(first.exit_code, 143) << first.out;

    // The flags are computed after the segmentation: other [qc] thresholds
    // do not invalidate the checkpoint, while a result-affecting option does.
    const auto other = baysor_cli(tmp, run_args(csv, out, qc + " --n-cells-init 50 --resume"));
    EXPECT_EQ(other.exit_code, 1) << other.out;
    EXPECT_NE(other.out.find("segmentation.n_cells_init = "), std::string::npos) << other.out;
    EXPECT_EQ(other.out.find("qc.unstable_confidence"), std::string::npos) << other.out;
    const auto resumed = baysor_cli(tmp, run_args(csv, out, qc + " --resume"));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
    EXPECT_NE(resumed.out.find("continuing with iteration 11"), std::string::npos) << resumed.out;

    const auto ref = baysor_cli(tmp, run_args(csv, tmp.path / "ref", qc));
    ASSERT_EQ(ref.exit_code, 0) << ref.out;
    expect_same_outputs(tmp.path / "ref", out);
    EXPECT_NE(read_text_file(out / "segmentation_params.dump.toml").find("\n[qc]\n"), std::string::npos);
}

TEST(Wave2Cli, DryRunWritesNothing) {
    TempDir tmp("wave2_dry_run");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    const fs::path ckpt = tmp.path / "ckpt";
    const auto r = baysor_cli(tmp, run_args(csv, out, " --dry-run --resume -p --crop auto:200"
                                                      " --checkpoint-dir '" + ckpt.string() + "'"));
    ASSERT_EQ(r.exit_code, 0) << r.out;
    EXPECT_NE(r.out.find("Predicted peak RSS"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("plot report      on (-p)"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("auto crop:"), std::string::npos) << r.out;
    EXPECT_FALSE(fs::exists(out));
    EXPECT_FALSE(fs::exists(ckpt));

    // Option errors are reported before the estimate, also writing nothing.
    const auto bad = baysor_cli(tmp, "run '" + csv + "' -m 0 -s 3 --dry-run -o '" + out.string() + "'");
    EXPECT_EQ(bad.exit_code, 1) << bad.out;
    EXPECT_NE(bad.out.find("'min_molecules_per_cell' must be positive"), std::string::npos) << bad.out;
    EXPECT_EQ(bad.out.find("Dry run"), std::string::npos) << bad.out;
    EXPECT_FALSE(fs::exists(out));
}

TEST(Wave2Cli, QcFlagsInEveryOutputStyleAndTheReportSummary) {
    TempDir tmp("wave2_columns");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto r = baysor_cli(tmp, run_args(csv, tmp.path / "out", " -p"));
    ASSERT_EQ(r.exit_code, 0) << r.out;
    const std::string header = csv_header(tmp.path / "out" / "segmentation_cell_stats.csv");
    EXPECT_EQ(header.substr(header.size() - 9), ",qc_flags") << header;

    const std::string report = read_text_file(tmp.path / "out" / "segmentation_report.html");
    EXPECT_NE(report.find("<tr><td>QC flags</td><td>"), std::string::npos);
    EXPECT_NE(report.find("<code>qc_flags</code> column"), std::string::npos);

    const auto pq = baysor_cli(tmp, run_args(csv, tmp.path / "pq", " --output-style parquet"));
    ASSERT_EQ(pq.exit_code, 0) << pq.out;
    EXPECT_TRUE(fs::is_regular_file(tmp.path / "pq" / "cells.parquet"));
    const auto loom = baysor_cli(tmp, "run '" + csv + "' :cell_id -m 10 -s 3 --iters 30 -t 2 -o '" +
                                          (tmp.path / "loom").string() + "'");
    ASSERT_EQ(loom.exit_code, 0) << loom.out;
    const std::string loom_bytes = read_text_file(tmp.path / "loom" / "segmentation_counts.loom");
    EXPECT_NE(loom_bytes.find("qc_flags"), std::string::npos);
}

#endif  // CLI tests

}  // namespace
