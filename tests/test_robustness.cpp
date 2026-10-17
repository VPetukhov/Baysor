// Robustness items: prior diagnostics, scale/unit sanity, provenance
// (run_info.json), strict config parsing, stderr warnings, `.csv.gz` input and
// the Julia-era migration guards.
//
// The unit tests exercise the library directly; the CLI tests run the `baysor`
// executable (BAYSOR_CLI_PATH) as a subprocess, like tests/test_cov_cli.cpp.

#include <gtest/gtest.h>

#include <zlib.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "baysor/data_loading/data.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/utils/options.h"
#include "test_cov_helpers.h"

namespace fs = std::filesystem;
using baysor_test::TempDir;

namespace {

/// Write `content` gzip-compressed to `path`.
void write_gzip(const fs::path& path, const std::string& content) {
    gzFile f = gzopen(path.string().c_str(), "wb");
    ASSERT_NE(f, nullptr);
    gzwrite(f, content.data(), static_cast<unsigned>(content.size()));
    gzclose(f);
}

/// Four clumps of `per_clump` molecules (spacing 20), optional prior labels.
std::string clumped_csv(int per_clump) {
    std::string csv = "x,y,gene,cell_id\n";
    for (int c = 0; c < 4; ++c) {
        const double cx = 10.0 + 20.0 * (c % 2);
        const double cy = 10.0 + 20.0 * (c / 2);
        for (int i = 0; i < per_clump; ++i) {
            csv += std::to_string(cx + 0.1 * i) + "," + std::to_string(cy + 0.05 * i) +
                   ",G" + std::to_string(i % 3) + ",cell" + std::to_string(c + 1) + "\n";
        }
    }
    return csv;
}

}  // namespace

// ============================================================================
// Strict config parsing
// ============================================================================

TEST(RobustnessConfig, UnknownKeyWarnsAndStrictErrors) {
    TempDir dir("robust_cfg");
    // Julia-era dashed key: by default only a warning with a did-you-mean.
    const std::string dashed = dir.write("dashed.toml",
        "[Data]\nmin-molecules-per-cell = 20\nscale = 4\n");
    auto sink = std::make_shared<baysor_test::CapturingSink>();
    {
        baysor_test::LoggerGuard guard(sink);
        EXPECT_NO_THROW(baysor::load_config(dashed));
        EXPECT_NE(sink->data().find("Unknown config key 'min-molecules-per-cell'"),
                  std::string::npos) << sink->data();
        EXPECT_NE(sink->data().find("did you mean 'min_molecules_per_cell'"),
                  std::string::npos) << sink->data();
    }
    EXPECT_THROW_MSG(baysor::load_config(dashed, true), std::runtime_error,
                     "Unknown config key 'min-molecules-per-cell'");

    // Unknown section names the closest known one.
    const std::string bad_section = dir.write("badsec.toml", "[segmentationx]\nscale = 4\n");
    EXPECT_THROW_MSG(baysor::load_config(bad_section, true), std::runtime_error,
                     "Unknown config section [segmentationx]");

    // Valid configs, including the free-form [plotting.images], pass strict.
    const std::string valid = dir.write("valid.toml",
        "threads = 2\n"
        "[molecules]\nmin_molecules_per_cell = 20\n"
        "[segmentation]\nscale = 4\n"
        "[plotting.images]\ndapi = \"x.tiff\"\n");
    auto valid_sink = std::make_shared<baysor_test::CapturingSink>();
    {
        baysor_test::LoggerGuard guard(valid_sink);
        EXPECT_NO_THROW(baysor::load_config(valid, true));
        EXPECT_EQ(valid_sink->data(), "") << valid_sink->data();
    }
}

TEST(RobustnessConfig, MinMoleculesMessageNamesFlagAndKey) {
    baysor::MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 0;
    EXPECT_THROW_MSG(baysor::fill_and_check_molecule_input_options(opts),
                     std::runtime_error, "'min_molecules_per_cell' must be positive");
    EXPECT_THROW_MSG(baysor::fill_and_check_molecule_input_options(opts),
                     std::runtime_error, "-m");
}

// ============================================================================
// Prior label normalisation
// ============================================================================

TEST(RobustnessPrior, UnassignedSpellingsAreUnassigned) {
    const std::vector<std::string> raw = {
        "UNASSIGNED", "unassigned", "NaN", "nan", "NA", "null", "none", "", "0",
        "cellA", "cellA", "cellB"};
    const auto labels = baysor::encode_prior_labels(raw, "0", 1);
    ASSERT_EQ(labels.size(), raw.size());
    for (std::size_t i = 0; i < 9; ++i) EXPECT_EQ(labels[i], 0) << raw[i];
    EXPECT_GT(labels[9], 0);
    EXPECT_EQ(labels[9], labels[10]);
    EXPECT_GT(labels[11], 0);
}

// ============================================================================
// `.csv.gz` input
// ============================================================================

TEST(RobustnessDataLoading, CsvGzMatchesPlainCsv) {
    TempDir dir("robust_gz");
    std::string csv = "x,y,gene\n";
    for (int i = 0; i < 200; ++i) {
        csv += std::to_string(i * 0.5) + "," + std::to_string(i * 0.25) + ",G" +
               std::to_string(i % 3) + "\n";
    }
    const std::string plain = dir.write("m.csv", csv);
    const fs::path gz = dir.path / "m.csv.gz";
    write_gzip(gz, csv);

    baysor::MoleculeInputOptions opts;
    const auto a = baysor::load_molecules(plain, opts);
    const auto b = baysor::load_molecules(gz.string(), opts);
    EXPECT_EQ(a.n_molecules(), b.n_molecules());
    EXPECT_EQ(a.x, b.x);
    EXPECT_EQ(a.y, b.y);
    EXPECT_EQ(a.gene, b.gene);
    EXPECT_EQ(a.gene_names, b.gene_names);
}

// ============================================================================
// CLI subprocess tests
// ============================================================================

#if !defined(BAYSOR_CLI_PATH) || defined(_WIN32)

TEST(RobustnessCli, SubprocessTestsNeedPosixAndCliPath) {
    GTEST_SKIP() << "CLI tests need BAYSOR_CLI_PATH and a POSIX shell";
}

#else

using baysor_test::cli::run_cli;
using baysor_test::read_text_file;

TEST(RobustnessCli, RunInfoAndPriorDiagnostics) {
    TempDir tmp("robust_info");
    const std::string csv = tmp.write("m.csv", clumped_csv(20));
    const fs::path out = tmp.path / "seg";

    const auto r = run_cli(tmp, "run '" + csv + "' :cell_id -m 5 -s 2.5 --iters 5 "
                                  "--skip-ncv-color -t 2 -o '" + out.string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;

    // Provenance record.
    const std::string info = read_text_file(out / "run_info.json");
    for (const auto* key : {"\"baysor_version\"", "\"git_commit\"", "\"command\"",
                            "\"threads\"", "\"input\"", "\"size_bytes\""}) {
        EXPECT_NE(info.find(key), std::string::npos) << key << "\n" << info;
    }
    EXPECT_NE(info.find(std::to_string(fs::file_size(csv))), std::string::npos) << info;

    // Prior diagnostics in the log.
    const std::string log = read_text_file(out / "segmentation_log.log");
    EXPECT_NE(log.find("Prior diagnostics: type=column"), std::string::npos) << log;
    EXPECT_NE(log.find("segments="), std::string::npos) << log;
    EXPECT_NE(log.find("molecules inside the prior="), std::string::npos) << log;
    EXPECT_NE(log.find("molecule bbox"), std::string::npos) << log;

    // The provenance record is not in the params dump (default dumps stay
    // byte-identical).
    const std::string dump = read_text_file(out / "segmentation_params.dump.toml");
    EXPECT_EQ(dump.find("baysor_version"), std::string::npos) << dump;
}

TEST(RobustnessCli, WarningsAndErrorsAlsoOnStderr) {
    TempDir tmp("robust_stderr");
    const std::string csv = tmp.write("m.csv", clumped_csv(20));
    const fs::path out = tmp.path / "seg";

    // A warning emitted before the run's file logger (default logger path).
    auto r = run_cli(tmp, "run '" + tmp.file("missing.csv") + "' --output-style parquet "
                          "--polygon-format GeometryCollection -m 5 -s 2.5 -o '" +
                          out.string() + "'");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.err.find("--polygon-format is ignored"), std::string::npos) << r.err;

    // A warning emitted inside the run (dual logger: stdout + stderr + file).
    auto r2 = run_cli(tmp, "run '" + csv + "' -m 5 -s 0.1 --iters 5 --skip-ncv-color "
                           "-o '" + (tmp.path / "seg2").string() + "'");
    EXPECT_NE(r2.err.find("Scale/"), std::string::npos) << r2.out << r2.err;
}

TEST(RobustnessCli, JuliaEraFlagsGetAMigrationHint) {
    TempDir tmp("robust_julia");
    const std::string csv = tmp.write("m.csv", clumped_csv(20));
    const auto r = run_cli(tmp, "run '" + csv + "' -m 5 -s 2.5 --save-polygons GeoJSON -o '" +
                                  (tmp.path / "seg").string() + "'");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.err.find("polygon-format"), std::string::npos) << r.err;
    EXPECT_NE(r.err.find("migrating"), std::string::npos) << r.err;

    const auto dotted = run_cli(tmp, "run '" + csv + "' -m 5 -s 2.5 "
                                     "--config.segmentation.iters=100 -o '" +
                                     (tmp.path / "seg2").string() + "'");
    EXPECT_NE(dotted.exit_code, 0);
    EXPECT_NE(dotted.err.find("dotted overrides"), std::string::npos) << dotted.err;
}

TEST(RobustnessCli, FileLikeOutputDirectoryWarns) {
    TempDir tmp("robust_outfile");
    const std::string csv = tmp.write("m.csv", clumped_csv(20));
    const auto r = run_cli(tmp, "run '" + csv + "' -m 5 -s 2.5 --iters 5 --skip-ncv-color "
                                  "-o '" + (tmp.path / "X_segmentation.csv").string() + "'");
    EXPECT_NE((r.out + r.err).find("looks like a file"), std::string::npos) << r.out << r.err;
}

TEST(RobustnessCli, JuliaNumThreadsWarnsWhenUnused) {
    TempDir tmp("robust_julia_threads");
    const std::string csv = tmp.write("m.csv", clumped_csv(20));
    unsetenv("OMP_NUM_THREADS");
    setenv("JULIA_NUM_THREADS", "4", 1);
    const auto r = run_cli(tmp, "run '" + csv + "' -m 5 -s 2.5 --iters 5 --skip-ncv-color "
                                  "-o '" + (tmp.path / "seg").string() + "'");
    unsetenv("JULIA_NUM_THREADS");
    EXPECT_NE((r.out + r.err).find("JULIA_NUM_THREADS is set"), std::string::npos) << r.out << r.err;
    EXPECT_NE(read_text_file(tmp.path / "seg" / "segmentation_log.log").find(
                  "JULIA_NUM_THREADS is set"), std::string::npos);
}

TEST(RobustnessCli, CsvGzInputRuns) {
    TempDir tmp("robust_cli_gz");
    const fs::path gz = tmp.path / "m.csv.gz";
    write_gzip(gz, clumped_csv(20));
    const fs::path out = tmp.path / "seg";
    const auto r = run_cli(tmp, "run '" + gz.string() + "' -m 5 -s 2.5 --iters 5 "
                                  "--skip-ncv-color -o '" + out.string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_TRUE(fs::exists(out / "segmentation.csv"));
    EXPECT_NE(r.out.find("Loaded 80 transcripts"), std::string::npos) << r.out;
}

TEST(RobustnessCli, PixelScaleMismatchWarns) {
    TempDir tmp("robust_units");
    const std::string csv = tmp.write("m.csv", clumped_csv(20));
    // Clumps 20 units apart with a sub-unit "micron" scale: the scale/NN ratio
    // is far below 0.3.
    const auto r = run_cli(tmp, "run '" + csv + "' -m 5 -s 0.1 --iters 5 --skip-ncv-color "
                                  "-o '" + (tmp.path / "seg").string() + "'");
    EXPECT_NE((r.out + r.err).find("Scale/unit check"), std::string::npos) << r.out << r.err;
}

#endif  // BAYSOR_CLI_PATH
