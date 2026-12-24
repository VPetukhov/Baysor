// End-to-end tests of the CLI entry point src/cli/main.cpp. main.cpp is only
// compiled into the `baysor` executable, so these tests run that binary
// (BAYSOR_CLI_PATH) as a subprocess on tiny synthetic datasets and check its
// exit code, output and files.

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <tiffio.h>
#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "baysor/data_loading/data.h"
#include "baysor/utils/thread_pool.h"
#include "test_arrow_helpers.h"
#include "test_cov_helpers.h"
#include "test_h5_helpers.h"
#include "test_image_helpers.h"

namespace {

namespace fs = std::filesystem;
using baysor_test::TempDir;
using namespace baysor_test::arrow_test;
using baysor_test::csv_column;
using baysor_test::read_text_file;
using baysor_test::resume_run_args;
using baysor_test::toml_value;
using baysor_test::write_cells_csv;
using baysor_test::cli::CliResult;
using baysor_test::cli::run_cli;

::testing::AssertionResult cli_success(const CliResult& r) {
    if (r.exit_code == 0) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure()
           << "expected exit code 0, got " << r.exit_code
           << "\n--- stdout ---\n" << r.out << "\n--- stderr ---\n" << r.err;
}

// ---------------------------------------------------------------------------
// Synthetic datasets
// ---------------------------------------------------------------------------

struct MoleculeTable {
    std::vector<double> x, y, z;  // z is empty for 2D tables
    std::vector<std::string> gene;
    std::vector<std::string> cell;  // prior-segmentation labels

    int size() const { return static_cast<int>(x.size()); }
};

// 4 clumps of `per_clump` molecules with 4 cycling genes.
// - with_z: constant z per clump (0/4/8/12), making the table 3D;
// - n_unassigned_per_clump: that many molecules per clump get prior label "0";
// - wide: clumps in one row along x, so the 6000 px wide HTML renders stay small;
// - collinear_last_clump: the last clump lies on one horizontal line, giving a
//   degenerate cell (NaN area-based stats).
MoleculeTable make_clumped_table(int per_clump, bool with_z, int n_unassigned_per_clump,
                                 bool wide = false, bool collinear_last_clump = false) {
    static const char* kGenes[] = {"GeneA", "GeneB", "GeneC", "GeneD"};
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> jit_x(-2.0, 2.0);
    std::uniform_real_distribution<double> jit_y(wide ? -1.0 : -2.0, wide ? 1.0 : 2.0);

    MoleculeTable t;
    for (int c = 0; c < 4; ++c) {
        const double cx = wide ? (10.0 + 200.0 * c) : (10.0 + 20.0 * (c % 2));
        const double cy = wide ? 10.0 : (10.0 + 20.0 * (c / 2));
        const bool collinear = collinear_last_clump && c == 3;
        for (int i = 0; i < per_clump; ++i) {
            t.gene.push_back(kGenes[t.size() % 4]);
            t.x.push_back(cx + jit_x(rng));
            t.y.push_back(collinear ? cy : (cy + jit_y(rng)));
            if (with_z) t.z.push_back(4.0 * c);
            t.cell.push_back(i < n_unassigned_per_clump ? "0" : ("cell" + std::to_string(c + 1)));
        }
    }
    return t;
}

fs::path write_table_csv(const TempDir& tmp, const std::string& name, const MoleculeTable& t) {
    std::ofstream f(tmp.path / name);
    f << "x,y,gene,cell_id" << (t.z.empty() ? "" : ",z") << "\n";
    for (int i = 0; i < t.size(); ++i) {
        f << t.x[i] << "," << t.y[i] << "," << t.gene[i] << "," << t.cell[i];
        if (!t.z.empty()) f << "," << t.z[i];
        f << "\n";
    }
    return tmp.path / name;
}

fs::path write_2d_csv(const TempDir& tmp, int per_clump, bool wide = false,
                      bool collinear_last = false) {
    return write_table_csv(tmp, "mols.csv", make_clumped_table(per_clump, false, 5, wide, collinear_last));
}

// Wide-aspect table for tests whose pipeline renders HTML PNGs.
fs::path write_wide_csv(const TempDir& tmp, int per_clump) {
    return write_2d_csv(tmp, per_clump, /*wide=*/true);
}

// Binary TIFF mask whose foreground covers every molecule pixel (dilated by
// 1), so each clump becomes one labelled component.
fs::path write_mask_tiff(const fs::path& path, const MoleculeTable& t, uint32_t size = 64) {
    std::vector<uint8_t> px(static_cast<size_t>(size) * size, 0);
    for (int i = 0; i < t.size(); ++i) {
        const int col = static_cast<int>(std::round(t.x[i])) - 1;
        const int row = static_cast<int>(std::round(t.y[i])) - 1;
        for (int rr = std::max(row - 1, 0); rr <= std::min<int>(row + 1, size - 1); ++rr)
            for (int cc = std::max(col - 1, 0); cc <= std::min<int>(col + 1, size - 1); ++cc)
                px[static_cast<size_t>(rr) * size + cc] = 1;
    }

    baysor_test::write_tiff_mask(path, px, size, size);
    return path;
}

void write_transcripts_parquet(const fs::path& path, const MoleculeTable& t) {
    write_parquet(path, {{"x", arr_f64(t.x)}, {"y", arr_f64(t.y)}, {"gene", arr_str(t.gene)}});
}

// ---------------------------------------------------------------------------
// Output-file assertions
// ---------------------------------------------------------------------------

void expect_files(const fs::path& dir, const std::vector<std::string>& names) {
    for (const auto& name : names) {
        EXPECT_TRUE(fs::is_regular_file(dir / name) && fs::file_size(dir / name) > 0)
            << "expected non-empty output file: " << (dir / name);
    }
}

std::string first_line(const fs::path& p) {
    std::ifstream f(p);
    std::string line;
    std::getline(f, line);
    return line;
}

bool contains(const std::vector<std::string>& values, const std::string& v) {
    return std::find(values.begin(), values.end(), v) != values.end();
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
// --help / --version
// ============================================================================

TEST(CliHelp, HelpListsSubcommandsAndOptions) {
    TempDir tmp("help");
    const struct {
        const char* args;
        std::vector<std::string> expected;
    } cases[] = {
        {"--help", {"Baysor", "Run cell segmentation", "preview", "segfree"}},
        {"run --help", {"--output-style", "--count-matrix-format", "--n-clusters"}},
    };
    for (const auto& c : cases) {
        const auto r = run_cli(tmp, c.args);
        EXPECT_EQ(r.exit_code, 0) << c.args;
        for (const auto& text : c.expected) EXPECT_NE(r.out.find(text), std::string::npos) << c.args << ": " << text;
    }
}

TEST(CliHelp, VersionFlags) {
    TempDir tmp("version");
    auto r = run_cli(tmp, "--version");
    EXPECT_EQ(r.exit_code, 0) << r.err;
    EXPECT_EQ(r.out, std::string("baysor ") + BAYSOR_VERSION + "\n");
    for (const auto* command : {"run", "preview", "segfree"}) {
        r = run_cli(tmp, std::string(command) + " --version");
        EXPECT_EQ(r.exit_code, 0) << command << ": " << r.err;
        // Sopa parses this with packaging.version.Version: no "baysor " prefix.
        EXPECT_EQ(r.out, std::string(BAYSOR_VERSION) + "\n") << command;
    }
}

TEST(Cli, ThreadCountFromOmpNumThreads) {
    // The thread count is logged before the (missing) input is read. The
    // output directory is created before that, so it goes to `tmp`.
    TempDir tmp("threads");
    const std::string out = " -o '" + (tmp.path / "seg").string() + "' ";
    const struct { const char* env; const char* args; const char* expected; } cases[] = {
        {"OMP_NUM_THREADS=3", "", "Using 3 threads"},
        {"OMP_NUM_THREADS=3", "-t 2 ", "Using 2 threads"},  // --threads wins
        {"OMP_NUM_THREADS=5,2", "", "Using 5 threads"},     // first entry of an OpenMP list
    };
    for (const auto& c : cases) {
        const auto r = run_cli(tmp, std::string("run ") + c.args + "-s 5" + out + "'" +
                                        (tmp.path / "missing.csv").string() + "'", c.env);
        EXPECT_NE(r.out.find(c.expected), std::string::npos) << c.env << " " << c.args << r.out;
    }
    // An unusable value is ignored: the run falls back to the core count.
    const auto r = run_cli(tmp, "run -s 5" + out + "'" + (tmp.path / "missing.csv").string() + "'",
                           "OMP_NUM_THREADS=bogus");
    EXPECT_NE(r.out.find("Using " + std::to_string(baysor::default_thread_count()) + " threads"),
              std::string::npos) << r.out;
}

// MAIN-6: a failed tissue-section detection stops the run with one error (it
// was logged as "The run goes on without them", and the loader then printed
// the same input error a second time).
TEST(Cli, FailedSectionDetectionStopsTheRunWithOneError) {
    TempDir tmp("detect_fail");
    const auto r = run_cli(tmp, "run -s 5 -m 10 -o '" + (tmp.path / "seg").string() + "' '" +
                                    (tmp.path / "missing.csv").string() + "'");
    EXPECT_NE(r.exit_code, 0);
    const std::string all = r.out + r.err;
    EXPECT_EQ(all.find("goes on without them"), std::string::npos) << all;
    std::size_t reports = 0;
    for (auto at = all.find("No such file"); at != std::string::npos; at = all.find("No such file", at + 1)) {
        ++reports;
    }
    EXPECT_EQ(reports, 1u) << all;
}

// `-c FILE`, `-cFILE` and `--config=FILE` all load the config: its thread
// count reaches the "Using N threads" line of the run.
TEST(Cli, ConfigFlagValueFormsLoadTheConfig) {
    TempDir tmp("cli_config_forms");
    tmp.write("threads.toml", "threads = 3\n");
    const std::string toml = (tmp.path / "threads.toml").string();
    const std::string out = "'" + (tmp.path / "seg").string() + "'";
    const std::string missing = "'" + (tmp.path / "missing.csv").string() + "'";
    for (const std::string& flags : {"-c '" + toml + "'", "-c'" + toml + "'", "--config='" + toml + "'"}) {
        const auto r = run_cli(tmp, "run " + flags + " -s 5 -o " + out + " " + missing);
        EXPECT_NE(r.exit_code, 0) << flags;  // the input does not exist
        EXPECT_NE(r.out.find("Using 3 threads"), std::string::npos) << flags << "\n" << r.out << r.err;
    }
}

// ============================================================================
// Invalid invocations: CLI11 parse errors, option validation, input errors
// and guarded paths of cmd_run / cmd_preview
// ============================================================================

TEST(Cli, InvalidInvocationsFailWithMessage) {
    TempDir tmp("cli_errors");
    const std::string csv = "'" + write_2d_csv(tmp, 20).string() + "'";
    const std::string wide_csv = "'" + write_table_csv(tmp, "wide.csv", make_clumped_table(20, false, 5, true)).string() + "'";
    const std::string dir = tmp.path.string();
    // Boundary polygon that overlaps the molecule bounding box but contains no
    // molecules (the clumps occupy [8,12] and [28,32] on both axes).
    tmp.write("bounds.csv", "cell_id,vertex_x,vertex_y\ncell1,16,16\ncell1,16,24\ncell1,24,24\ncell1,24,16\n");
    tmp.write("blocked", "i am a file\n");
    fs::create_directories(tmp.path / "xen");
    tmp.write("xen/experiment.xenium", "run_folder,panel\nsynthetic,none\n");

    const struct {
        std::string args;
        int exit_code;  // -1: any non-zero code (CLI11 parse errors)
        std::vector<std::string> messages;  // expected in stdout + stderr
    } cases[] = {
        {"", -1, {"A subcommand is required"}},
        {"run " + csv + " -m 10 -s 2.5 --frobnicate", -1, {"--frobnicate"}},
        // The coordinate scales are config keys only: their flags are gone.
        {"run " + csv + " -m 10 -s 2.5 --coordinate-scale=2", -1, {"--coordinate-scale"}},
        {"run -m 10 -s 2.5", -1, {"coordinates"}},
        {"run " + csv + " -m 10 -s 2.5 --iters abc", -1, {"iters"}},
        {"run " + csv + " -m 10 -s 2.5 --polygon-format geo -o '" + dir + "/seg_poly'", -1, {"polygon-format"}},
        // RUNCTL-7: scale_std is checked with the other options, before loading.
        {"run " + csv + " -m 10 -s 2.5 --scale-std abc --dry-run", 1, {"invalid scale_std 'abc'"}},
        {"run " + csv + " -m 10 -s 2.5 --scale-std 5x -o '" + dir + "/seg_std'", 1, {"invalid scale_std '5x'"}},
        // MAIN-18: an unknown count-matrix format is a parse error, not a Loom file.
        {"run " + csv + " -m 10 -s 2.5 --count-matrix-format foo -o '" + dir + "/seg_counts'", -1,
         {"count-matrix-format"}},
        // E-19: these five values are checked while parsing, so a bad one is a
        // parse error (exit code 105) with the parser's message.
        {"run " + csv + " -m 10 -s 2.5 --output-style xml", 105, {"Unknown output style: xml"}},
        {"run " + csv + " -m 10 -s 2.5 --cluster-method kmeans", 105, {"cluster_method must be one of"}},
        {"run " + csv + " -m 10 -s 2.5 --memory-limit 6X", 105, {"unknown memory size suffix"}},
        {"run " + csv + " -m 10 -s 2.5 --memory-limit 0G", 105, {"expected a positive memory size"}},
        {"run " + csv + " -m 10 -s 2.5 --crop dense", 105, {"Invalid --crop value"}},
        {"run " + csv + " -m 10 -s 2.5 --crop auto:0", 105, {"positive integer"}},
        {"run " + csv + " -m 10", 1, {"Either prior_segmentation or --scale must be provided."}},
        {"run " + csv + " -c '" + dir + "/missing.toml' -m 10 -s 2.5", 1, {"Failed to load config"}},
        // The output directory and its log are created before the input is
        // read, so these cases write into the temporary directory.
        {"run '" + dir + "/nope.csv' -m 10 -s 2.5 -o '" + dir + "/seg_nope'", 1,
         {"Arrow error: IOError: Failed to open local file", "No such file or directory"}},
        {"run " + csv + " '" + dir + "/missing_mask.tiff' -m 10 -s 2.5 -o '" + dir + "/seg_mask'", 1,
         {"Cannot open TIFF mask file"}},
        {"run '" + dir + "/xen/experiment.xenium' -m 10 -s 2.5", 1, {"Could not locate transcripts"}},
        // The boundary contains no molecules: scale estimation warns and the
        // run aborts before segmentation.
        {"run " + csv + " '" + dir + "/bounds.csv' -m 10 -o '" + dir + "/seg'", 1,
         {"Could not estimate scale from prior", "Scale could not be determined"}},
        {"run " + csv + " -m 10 -s 2.5 --nuclei-genes GeneA -o '" + dir + "/seg'", -1, {"--nuclei-genes"}},
        {"run " + csv + " -m 10 -s 2.5 -o '" + dir + "/blocked/seg'", 1, {"Could not create output directory"}},
        // The atomic writer names the file it could not open.
        {"preview " + wide_csv + " -m 10 -o '" + dir + "/no_such_dir/preview.html'", 1,
         {"Could not write", "cannot open"}},
    };
    for (const auto& c : cases) {
        const auto r = run_cli(tmp, c.args);
        if (c.exit_code < 0) EXPECT_NE(r.exit_code, 0) << c.args;
        else EXPECT_EQ(r.exit_code, c.exit_code) << c.args;
        for (const auto& msg : c.messages) {
            EXPECT_NE((r.out + r.err).find(msg), std::string::npos) << c.args << "\n" << r.out << r.err;
        }
    }
    EXPECT_FALSE(fs::exists(tmp.path / "seg_poly"));
    EXPECT_FALSE(fs::exists(tmp.path / "seg_counts"));
}

// ============================================================================
// Successful `run` invocations covering the output-style / prior / cluster /
// dimensionality matrix
// ============================================================================

TEST(CliRun, PriorColumnLegacy2DBundle) {
    TempDir tmp("run_prior_col");
    // The last clump yields a zero-area cell: NaN density/elongation.
    auto csv = write_2d_csv(tmp, 50, /*wide=*/false, /*collinear_last=*/true);
    const fs::path out = tmp.path / "seg";

    auto r = run_cli(tmp, "run '" + csv.string() + "' ':cell_id' -m 10 --iters 12 -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_NE(r.out.find("prior-aware n_cells_init="), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("Segmentation complete"), std::string::npos);

    expect_files(out, {"segmentation.csv", "segmentation_cell_stats.csv", "segmentation_counts.loom",
                       "segmentation_polygons_2d.json", "segmentation_params.dump.toml", "segmentation_log.log"});

    // One row per molecule, with the columns that need clustering, NCV
    // colours and assignment confidence.
    EXPECT_EQ(csv_column(out / "segmentation.csv", "cell").size(), 200u);
    const std::string seg_header = first_line(out / "segmentation.csv");
    for (const auto* col : {"ncv_color", "assignment_confidence", "cluster"}) {
        EXPECT_NE(seg_header.find(col), std::string::npos) << seg_header;
    }
    EXPECT_EQ(seg_header.find(",z"), std::string::npos) << seg_header;

    const fs::path stats = out / "segmentation_cell_stats.csv";
    const std::string stats_header = first_line(stats);
    for (const auto* col : {"cluster", "max_cluster_frac", "lifespan", "avg_assignment_confidence"}) {
        EXPECT_NE(stats_header.find(col), std::string::npos) << stats_header;
    }
    EXPECT_GE(csv_column(stats, "density").size(), 2u);
    EXPECT_TRUE(contains(csv_column(stats, "density"), "nan")) << read_text_file(stats);
    EXPECT_TRUE(contains(csv_column(stats, "elongation"), "nan")) << read_text_file(stats);

    EXPECT_NE(read_text_file(out / "segmentation_polygons_2d.json").find("FeatureCollection"), std::string::npos);

    // Params dump records the prior and a positive scale estimated from it.
    const std::string dump = read_text_file(out / "segmentation_params.dump.toml");
    EXPECT_EQ(toml_value(dump, "type"), "\"column\"") << dump;
    EXPECT_GT(std::stod(toml_value(dump, "scale")), 0.0) << dump;
    EXPECT_EQ(toml_value(dump, "iters"), "12") << dump;

    // Dual logger: messages also land in the log file.
    EXPECT_NE(read_text_file(out / "segmentation_log.log").find("Segmentation complete"), std::string::npos);
}

TEST(CliRun, PriorColumnLegacyGeometryCollectionLegacyHasIntegerCellIds) {
    TempDir tmp("run_legacy_poly");
    // The collinear clump's polygon estimation fails and the fallback keeps
    // it in the polygons file (kharchenkolab/Baysor#165).
    auto csv = write_2d_csv(tmp, 50, /*wide=*/false, /*collinear_last=*/true);
    const fs::path out = tmp.path / "seg";

    auto r = run_cli(tmp, "run '" + csv.string() + "' ':cell_id' -m 10 --iters 12 -s 2.5"
                          " --polygon-format GeometryCollectionLegacy -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));

    const auto doc = nlohmann::json::parse(read_text_file(out / "segmentation_polygons_2d.json"));
    EXPECT_EQ(doc.at("type"), "GeometryCollection");
    std::set<int> poly_ids;
    for (const auto& geom : doc.at("geometries")) {
        ASSERT_TRUE(geom.at("cell").is_number_integer()) << geom.dump();
        poly_ids.insert(geom.at("cell").get<int>());
    }
    // The integer ids are exactly the CSV's cell_<n> names.
    std::set<int> csv_ids;
    for (const auto& cell : csv_column(out / "segmentation.csv", "cell")) {
        if (cell.rfind("cell_", 0) == 0) csv_ids.insert(std::stoi(cell.substr(5)));
    }
    EXPECT_EQ(poly_ids, csv_ids);
    EXPECT_FALSE(poly_ids.empty());
}

TEST(CliRun, ParquetStyleWithPlotAndIgnoredFormatWarnings) {
    TempDir tmp("run_parquet_plot");
    auto csv = write_wide_csv(tmp, 40);
    const fs::path out = tmp.path / "seg";

    // --no-independent-sections keeps the four distant clumps in one section:
    // this test is about the run's one report (the split overview is tested in
    // test_chunk_report.cpp).
    auto r = run_cli(tmp, "run '" + csv.string() + "' -m 10 -s 2.5 --iters 12 -p --output-style parquet"
                          " --cluster-method none --polygon-format GeometryCollection"
                          " --count-matrix-format tsv --no-independent-sections -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));

    // Non-default polygon/count formats are ignored under parquet output.
    // Warnings go to stderr (once), info to stdout.
    EXPECT_NE((r.out + r.err).find("--polygon-format is ignored for output style 'parquet'"), std::string::npos)
        << r.out << r.err;
    EXPECT_NE((r.out + r.err).find("--count-matrix-format is ignored for output style 'parquet'"),
              std::string::npos) << r.out << r.err;
    EXPECT_NE(r.out.find("Generating HTML run report"), std::string::npos);

    expect_files(out, {"molecules.parquet", "cells.parquet", "cell_boundaries.parquet", "feature_matrix.h5",
                       "report.html", "run_params.toml", "run.log"});
    EXPECT_NE(read_text_file(out / "report.html").find("id=\"tab-stats\""), std::string::npos);
    int html_files = 0;
    for (const auto& f : fs::directory_iterator(out)) html_files += f.path().extension() == ".html";
    EXPECT_EQ(html_files, 1);
    EXPECT_FALSE(fs::exists(out / "segmentation.csv"));
    EXPECT_FALSE(fs::exists(out / "segmentation_counts.loom"));
}

TEST(CliRun, ConfigFileWithCliOverride3DAndLouvain) {
    TempDir tmp("run_config3d");
    auto csv = write_table_csv(tmp, "mols3d.csv", make_clumped_table(30, /*with_z=*/true, 5));
    const auto cfg = tmp.write("baysor.toml",
                               "[molecules]\nmin_molecules_per_cell = 10\n\n"
                               "[segmentation]\nscale = 6.0\ncluster_method = \"louvain\"\niters = 400\n");
    const fs::path out = tmp.path / "seg";

    auto r = run_cli(tmp, "run -c '" + cfg + "' '" + csv.string() +
                          "' --iters 12 --polygon-format GeometryCollection -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_NE(r.out.find("Loaded config from"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("Louvain on NCV kNN graph"), std::string::npos) << r.out;

    expect_files(out, {"segmentation.csv", "segmentation_cell_stats.csv", "segmentation_counts.loom",
                       "segmentation_polygons_3d.json", "segmentation_params.dump.toml"});
    // 3D input produces a z column in the cell stats.
    EXPECT_NE(first_line(out / "segmentation_cell_stats.csv").find(",z"), std::string::npos);

    // Config supplies defaults; the explicit --iters flag wins.
    const std::string dump = read_text_file(out / "segmentation_params.dump.toml");
    EXPECT_EQ(toml_value(dump, "cluster_method"), "\"louvain\"") << dump;
    EXPECT_EQ(toml_value(dump, "min_molecules_per_cell"), "10") << dump;
    EXPECT_EQ(toml_value(dump, "iters"), "12") << dump;
    EXPECT_EQ(std::stod(toml_value(dump, "scale")), 6.0) << dump;
}

// CLI-3: a `-c` config must not freeze n_clusters to the default of the
// config's method before --cluster-method is applied. The params dump is
// written before the input is read, so a missing input still leaves one.
TEST(CliRun, ClusterMethodOverridePicksItsOwnDefaultNClusters) {
    TempDir tmp("run_cluster_override");
    const auto louvain = tmp.write("louvain.toml",
                                   "[segmentation]\nscale = 6.0\ncluster_method = \"louvain\"\n");
    const auto empty = tmp.write("empty.toml", "");
    const std::string missing = "'" + (tmp.path / "missing.csv").string() + "'";
    const struct {
        fs::path cfg;
        std::string extra;
        std::string method;
        std::string n_clusters;
    } cases[] = {
        // The config's method keeps its own default (10).
        {louvain, "", "louvain", "10"},
        // The CLI method wins, with its own default 4 instead of the
        // config's 10 (the bug).
        {louvain, " --cluster-method mrf", "mrf", "4"},
        // From an empty config (`mrf`, default 4) the CLI louvain gets 10.
        {empty, " --cluster-method louvain", "louvain", "10"},
    };
    for (std::size_t i = 0; i < std::size(cases); ++i) {
        const auto& c = cases[i];
        const fs::path out = tmp.path / ("seg" + std::to_string(i));
        const auto r = run_cli(tmp, "run -c '" + c.cfg.string() + "'" + c.extra + " " + missing +
                                     " -m 10 -s 6 -o '" + out.string() + "'");
        EXPECT_NE(r.exit_code, 0) << r.out;  // the input does not exist
        const std::string dump = read_text_file(out / "segmentation_params.dump.toml");
        EXPECT_EQ(toml_value(dump, "cluster_method"), "\"" + c.method + "\"") << dump;
        EXPECT_EQ(toml_value(dump, "n_clusters"), c.n_clusters) << c.extra << "\n" << dump;
    }
}

// D-6: a positional `.zip` is the native Atera store and needs --atera; the
// check runs before loading, so any `.zip` file reaches it.
TEST(Cli, PositionalAteraZipRequiresTheAteraFlag) {
    TempDir tmp("cli_atera_zip");
    tmp.write("transcripts.zarr.zip", "not a zip");
    const std::string zip = "'" + (tmp.path / "transcripts.zarr.zip").string() + "'";
    const std::string out = "'" + (tmp.path / "seg").string() + "'";
    for (const std::string& args : {"run " + zip + " -m 10 -s 5 -o " + out,
                                    "preview " + zip, "segfree " + zip}) {
        const auto r = run_cli(tmp, args);
        EXPECT_EQ(r.exit_code, 1) << args << "\n" << r.out << r.err;
        EXPECT_NE((r.out + r.err).find("pass it with --atera"), std::string::npos)
            << args << "\n" << r.out << r.err;
    }
    // --atera accepts the same path: the CLI check passes and the broken
    // archive fails in the reader instead.
    const auto flagged = run_cli(tmp, "run --atera " + zip + " -m 10 -s 5 -o " + out);
    EXPECT_EQ(flagged.exit_code, 1) << flagged.out << flagged.err;
    EXPECT_EQ((flagged.out + flagged.err).find("pass it with --atera"), std::string::npos)
        << flagged.out << flagged.err;
}

TEST(CliRun, Leiden3DParquetBundle) {
    TempDir tmp("run_leiden3d");
    auto csv = write_table_csv(tmp, "mols3d.csv", make_clumped_table(30, /*with_z=*/true, 5));
    const fs::path out = tmp.path / "seg";

    auto r = run_cli(tmp, "run '" + csv.string() + "' -m 10 -s 2.5 --iters 12"
                          " --cluster-method leiden --output-style parquet -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_NE(r.out.find("Leiden on NCV kNN graph"), std::string::npos) << r.out;
    // 3D input writes both the combined 2D projection and the per-layer stack.
    expect_files(out, {"molecules.parquet", "cells.parquet", "feature_matrix.h5", "run_params.toml", "run.log",
                       "cell_boundaries.parquet", "cell_boundaries_3d.parquet"});
    const std::string dump = read_text_file(out / "run_params.toml");
    EXPECT_EQ(toml_value(dump, "cluster_method"), "\"leiden\"") << dump;
}

TEST(CliRun, PlotHtmlWriteFailuresAreReported) {
    TempDir tmp("run_plot_fail");
    auto csv = write_wide_csv(tmp, 20);
    const fs::path out = tmp.path / "seg";
    fs::create_directories(out / "report.html");

    auto r = run_cli(tmp, "run '" + csv.string() + "' -m 10 -s 2.5 --iters 10 -p"
                          " --cluster-method none --skip-ncv-color -o '" + out.string() + "'");
    // The reports are optional outputs: their failures are reported, the core
    // outputs are written and the run exits with 3 ("completed with errors").
    EXPECT_EQ(r.exit_code, 3) << r.out << r.err;
    // Errors go to stderr, and exactly once: the console shows them through a
    // single sink (the double print was the reason for max_level_sink).
    const std::string dataset_error = "Error during the HTML report: Could not write '" +
                                      (out / "report.html").string() + "'";
    EXPECT_NE(r.err.find(dataset_error), std::string::npos) << r.err;
    EXPECT_EQ(r.err.find(dataset_error, r.err.find(dataset_error) + 1), std::string::npos) << r.err;
    EXPECT_EQ(r.out.find(dataset_error), std::string::npos) << r.out;
    EXPECT_NE(r.err.find("report.html is not written."), std::string::npos) << r.err;
    EXPECT_NE(r.err.find("completed with errors"), std::string::npos) << r.err;
    expect_files(out, {"segmentation.csv", "segmentation_cell_stats.csv", "segmentation_counts.loom",
                       "segmentation_params.dump.toml"});
}

// The reports are an optional stage of a run: after a report failure (exit 3)
// the same command with --resume writes them from the kept chunk scratch.
// Stain images only affect the reports, so they may be added on resume
// without the parameter check refusing the scratch.
TEST(CliRun, ResumeAfterReportFailureWritesTheReportsWithNewImages) {
    TempDir tmp("run_plot_resume");
    auto csv = write_wide_csv(tmp, 20);
    auto tif = write_mask_tiff(tmp.path / "stain.tif", make_clumped_table(10, false, 0));
    const fs::path out = tmp.path / "seg";
    fs::create_directories(out / "report.html");
    const std::string base = "run '" + csv.string() + "' -m 10 -s 2.5 --iters 10 -p"
                             " --cluster-method none --skip-ncv-color -o '" + out.string() + "'";

    auto failed = run_cli(tmp, base);
    EXPECT_EQ(failed.exit_code, 3) << failed.out << failed.err;
    EXPECT_TRUE(fs::exists(out / "chunks"));
    EXPECT_NE((failed.out + failed.err).find("--resume"), std::string::npos) << failed.all();

    fs::remove(out / "report.html");
    auto resumed = run_cli(tmp, base + " --resume --image 'dapi=" + tif.string() + "' --image-pixel-size 1");
    ASSERT_TRUE(cli_success(resumed));
    // Stain images only affect the reports, so they may be added on resume
    // without refusing the parameters; the report is written anew.
    EXPECT_NE(read_text_file(out / "report.html").find("data-g=\"bg\" data-k=\"s0\" data-all=\"1\""),
              std::string::npos);
    EXPECT_FALSE(fs::exists(out / "chunks"));
}

TEST(CliRun, ImagePriorNoClusteringTsvWithoutPolygons) {
    TempDir tmp("run_image");
    auto table = make_clumped_table(50, /*with_z=*/false, 0);
    auto csv = write_table_csv(tmp, "mols.csv", table);
    auto mask = write_mask_tiff(tmp.path / "mask.tif", table);
    const fs::path out = tmp.path / "seg";

    auto r = run_cli(tmp, "run '" + csv.string() + "' '" + mask.string() +
                          "' -m 10 --iters 12 --cluster-method none --count-matrix-format tsv"
                          " --polygon-format none --skip-ncv-color -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    expect_files(out, {"segmentation.csv", "segmentation_cell_stats.csv", "segmentation_counts.tsv",
                       "segmentation_params.dump.toml"});

    // tsv count matrix: header row keyed by gene, one row per gene.
    const std::string tsv = read_text_file(out / "segmentation_counts.tsv");
    EXPECT_EQ(tsv.find("gene\tcell_1"), 0u) << tsv.substr(0, 80);
    EXPECT_NE(tsv.find("GeneA"), std::string::npos) << tsv;

    EXPECT_FALSE(fs::exists(out / "segmentation_polygons_2d.json"));

    // --cluster-method none: no cluster columns; --skip-ncv-color: no ncv_color.
    const std::string stats_header = first_line(out / "segmentation_cell_stats.csv");
    EXPECT_NE(stats_header.find("n_transcripts"), std::string::npos) << stats_header;
    EXPECT_EQ(stats_header.find("max_cluster_frac"), std::string::npos) << stats_header;
    EXPECT_EQ(stats_header.find(",cluster"), std::string::npos) << stats_header;
    EXPECT_EQ(first_line(out / "segmentation.csv").find("ncv_color"), std::string::npos);

    const std::string dump = read_text_file(out / "segmentation_params.dump.toml");
    EXPECT_EQ(toml_value(dump, "type"), "\"image\"") << dump;
    EXPECT_GT(std::stod(toml_value(dump, "scale")), 0.0) << dump;
}

// The molecule-ID width is chosen per chunk by its size (OD-1): every chunk of
// these runs fits 32-bit IDs, and BAYSOR_FORCE_WIDE_INDICES=1 runs the same
// chunks through the 64-bit instantiation of the whole chunk line (phase 1,
// the fits, the segmentation, the polygons and the outputs). Every output is
// the narrow run's; only the log names the forced width.
TEST(CliRun, WideMoleculeIdsGiveTheNarrowOutputs) {
    TempDir tmp("run_wide_ids");
    const std::string csv2d = write_cells_csv(tmp, "mols.csv", 3, 3);
    const std::string csv3d = write_cells_csv(tmp, "mols3d.csv", 3, 3, 40, /*with_z=*/true);
    // A 20 x 12-cell checkerboard (7,200 molecules) in chunks of 2,500.
    const std::string field = baysor_test::write_checkerboard_field(tmp, "field.csv");
    const std::string chunked = tmp.write("chunks.toml", "[chunks]\nmolecules = 2500\n");
    struct Case {
        const char* name;
        std::function<std::string(const fs::path&)> args;
    };
    const Case cases[] = {
        {"one chunk, MRF clusters, fast NCV",
         [&](const fs::path& out) { return resume_run_args(csv2d, out, " -p", 2); }},
        {"one chunk 3D",
         [&](const fs::path& out) { return resume_run_args(csv3d, out, " -p", 2); }},
        {"several chunks",
         [&](const fs::path& out) {
             // TSV counts: Loom (HDF5) files differ in their header timestamps.
             return "run '" + field + "' -m 10 -s 4 --iters 10 -t 2 -p --count-matrix-format "
                    "tsv -c '" + chunked + "' -o '" + out.string() + "'";
         }},
        {"graph clustering, full NCV",
         [&](const fs::path& out) {
             return resume_run_args(csv2d, out,
                                    " --cluster-method louvain --ncv-method full -p", 2);
         }},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        const fs::path narrow = tmp.path / (std::string("narrow-") + c.name);
        const fs::path wide = tmp.path / (std::string("wide-") + c.name);
        const auto rn = run_cli(tmp, c.args(narrow), "BAYSOR_FORCE_WIDE_INDICES=0");
        ASSERT_EQ(rn.exit_code, 0) << rn.all();
        const auto rw = run_cli(tmp, c.args(wide), "BAYSOR_FORCE_WIDE_INDICES=1");
        ASSERT_EQ(rw.exit_code, 0) << rw.all();
        EXPECT_EQ(rn.all().find("64-bit molecule IDs"), std::string::npos) << rn.all();
        EXPECT_NE(rw.all().find("64-bit molecule IDs forced by BAYSOR_FORCE_WIDE_INDICES"),
                  std::string::npos) << rw.all();
        baysor_test::expect_same_outputs(narrow, wide);
    }
    // The several-chunks case is cut (the chunk line's cut-section fits ran).
    const auto info = nlohmann::json::parse(
        read_text_file(tmp.path / "wide-several chunks" / "run_info.json"));
    EXPECT_GE(info["chunks"]["sections"][0]["chunks"].size(), 2u);
}

TEST(CliRun, ZeroCellsGuardStopsBeforeOutputs) {
    TempDir tmp("run_zero_cells");
    // Isolated molecules spread over a huge area: with a unit scale the model
    // finds no cells.
    std::string csv = "x,y,gene\n";
    for (int i = 0; i < 200; ++i) {
        // Deterministic pseudo-random spread: spacing is many orders of
        // magnitude larger than the unit scale.
        csv += std::to_string((i * 7919) % 1000000) + "," +
               std::to_string((i * 104729) % 1000000) + ",G" + std::to_string(i % 3) + "\n";
    }
    const fs::path path = tmp.write("isolated.csv", csv);
    const fs::path out = tmp.path / "seg";

    // --no-independent-sections: the guard is the subject, not the 7 s of tissue-section
    // detection on this huge sparse area (TRUN-2).
    auto r = run_cli(tmp, "run '" + path.string() +
                          "' -m 5 -s 1 --iters 5 --skip-ncv-color --no-independent-sections -o '" +
                          out.string() + "'");
    EXPECT_EQ(r.exit_code, 1) << r.out << r.err;
    EXPECT_NE(r.err.find("segmentation finished with 0 cells"), std::string::npos) << r.err;
    EXPECT_NE(r.err.find("units"), std::string::npos) << r.err;
    // Stop before writing the segmentation table and count matrix.
    EXPECT_FALSE(fs::exists(out / "segmentation.csv"));
    EXPECT_FALSE(fs::exists(out / "segmentation_counts.loom"));
    // The error is in the log and no output or legacy checkpoint directory
    // is left.
    EXPECT_NE(read_text_file(out / "segmentation_log.log").find("0 cells"), std::string::npos);
}

// Invalid input stops after the log and the parameter dump are written: the
// error goes to stderr and to the log, no scratch is started and no resume
// hint is printed.
TEST(CliRun, InvalidInputStopsWithoutScratch) {
    TempDir tmp("run_invalid_input");
    std::string csv = "x,y,gene\n";
    for (int i = 0; i < 200; ++i) {
        csv += (i % 10 == 0 ? std::string() : std::to_string(1.0 + 0.1 * i)) + "," +
               std::to_string(1.0 + 0.05 * i) + ",G" + std::to_string(i % 3) + "\n";
    }
    const fs::path path = tmp.write("bad.csv", csv);
    const fs::path out = tmp.path / "seg";

    auto r = run_cli(tmp, "run '" + path.string() + "' -m 5 -s 2 --iters 5 -o '" + out.string() + "'");
    EXPECT_EQ(r.exit_code, 1) << r.out << r.err;
    EXPECT_NE(r.err.find("Error: Input validation failed"), std::string::npos) << r.err;
    EXPECT_NE(r.err.find("--ignore-input-errors"), std::string::npos) << r.err;
    EXPECT_EQ(r.out.find("Input validation failed"), std::string::npos) << r.out;
    EXPECT_NE(read_text_file(out / "segmentation_log.log").find("Input validation failed"), std::string::npos);
    EXPECT_FALSE(fs::exists(out / "chunks"));
    EXPECT_EQ(r.err.find("--resume"), std::string::npos) << r.err;
}

TEST(CliRun, BoundaryPriorWithCellIdDoesNotLogUnassignedMolecules) {
    // DATA3-2: boundary vertices have no unassigned label; the molecule-prior
    // messages "No unassigned molecules found" and "0 unassigned molecules"
    // must not be logged for a cell_id boundary table.
    TempDir tmp("run_boundary_prior_cellid");
    auto csv = write_2d_csv(tmp, 20);
    const fs::path bounds = tmp.write(
        "bounds.csv", "cell_id,vertex_x,vertex_y\n"
                      "cell1,-10000,-10000\ncell1,-10000,10000\n"
                      "cell1,10000,10000\ncell1,10000,-10000\n");
    const fs::path out = tmp.path / "seg";
    auto r = run_cli(tmp, "run '" + csv.string() + "' '" + bounds.string() +
                          "' -m 10 -s 2.5 --iters 10 --skip-ncv-color -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r)) << r.out << r.err;
    const std::string log = r.out + r.err;
    EXPECT_EQ(log.find("No unassigned molecules"), std::string::npos) << log;
    EXPECT_EQ(log.find("(0 unassigned molecules)"), std::string::npos) << log;
}

TEST(CliRun, PriorCoverageMismatchWithExplicitScaleStops) {
    TempDir tmp("run_prior_cov");
    auto csv = write_2d_csv(tmp, 20);
    // Boundary polygon far outside the molecule bounding box: it is filtered
    // out, so no molecule gets a prior label.
    tmp.write("far_bounds.csv", "cell_id,vertex_x,vertex_y\n"
                                "cell1,1000,1000\ncell1,1000,1100\n"
                                "cell1,1100,1100\ncell1,1100,1000\n");
    const fs::path out = tmp.path / "seg";

    // Even with an explicit scale the prior must not be silently ignored.
    auto r = run_cli(tmp, "run '" + csv.string() + "' '" + tmp.file("far_bounds.csv") +
                          "' -m 10 -s 2.5 --iters 10 --skip-ncv-color -o '" + out.string() + "'");
    EXPECT_EQ(r.exit_code, 1) << r.out << r.err;
    EXPECT_NE((r.out + r.err).find("Prior segmentation covers only"), std::string::npos) << r.out << r.err;
    EXPECT_NE((r.out + r.err).find("--ignore-input-errors"), std::string::npos) << r.out << r.err;

    // With the override flag the run continues (the prior is simply ineffective).
    auto r2 = run_cli(tmp, "run '" + csv.string() + "' '" + tmp.file("far_bounds.csv") +
                           "' -m 10 -s 2.5 --iters 10 --skip-ncv-color --ignore-input-errors -o '" +
                           out.string() + "'");
    ASSERT_TRUE(cli_success(r2));
    expect_files(out, {"segmentation.csv"});
}

// ============================================================================
// Expected counts (Loom layer `expected`, *_expected files, opt-out)
// ============================================================================

namespace {

// Sum and shape of a 2-D float dataset; rows = -1 when it does not exist.
struct H5Sum { long long rows = -1, cols = -1; double sum = 0.0; double min = 0.0; };

H5Sum h5_sum_2d(const fs::path& file, const char* name) {
    H5Sum out;
    const auto f = baysor_test::h5_open(file.string());
    if (f.id < 0) return out;
    const bool exists = H5Lexists(f, "layers", H5P_DEFAULT) > 0 || std::string(name) == "/matrix";
    if (!exists) return out;
    const auto dims = baysor_test::h5_dims(f, name);
    if (dims.size() >= 2) {
        const auto v = baysor_test::h5_numbers<float>(f, name);
        out.rows = static_cast<long long>(dims[0]);
        out.cols = static_cast<long long>(dims[1]);
        for (float x : v) out.sum += x;
        out.min = v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
    }
    return out;
}

} // namespace

TEST(CliRun, ExpectedCountsLayerAndOptOut) {
    TempDir tmp("run_expected");
    auto csv = write_2d_csv(tmp, 50);
    const fs::path out = tmp.path / "seg";
    auto r = run_cli(tmp, "run '" + csv.string() + "' ':cell_id' -m 10 --iters 20 -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_NE(r.out.find("Expected counts:"), std::string::npos) << r.out;
    const auto hard = h5_sum_2d(out / "segmentation_counts.loom", "/matrix");
    const auto exp = h5_sum_2d(out / "segmentation_counts.loom", "/layers/expected");
    ASSERT_GT(hard.rows, 0);
    EXPECT_EQ(exp.rows, hard.rows);
    EXPECT_EQ(exp.cols, hard.cols);
    EXPECT_GE(exp.min, 0.0);
    // expected cell mass is close to the hard cell mass
    EXPECT_NEAR(exp.sum, hard.sum, 0.1 * hard.sum);
    EXPECT_EQ(read_text_file(out / "segmentation_params.dump.toml").find("expected_counts"), std::string::npos);

    // --no-expected-counts: no layer, the dump records it; X unchanged
    const fs::path out2 = tmp.path / "seg_off";
    r = run_cli(tmp, "run '" + csv.string() + "' ':cell_id' -m 10 --iters 20 --no-expected-counts -o '" +
                     out2.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_EQ(r.out.find("Expected counts:"), std::string::npos) << r.out;
    EXPECT_EQ(h5_sum_2d(out2 / "segmentation_counts.loom", "/layers/expected").rows, -1);
    EXPECT_DOUBLE_EQ(h5_sum_2d(out2 / "segmentation_counts.loom", "/matrix").sum, hard.sum);
    EXPECT_EQ(read_text_file(out2 / "segmentation.csv"), read_text_file(out / "segmentation.csv"));
    EXPECT_NE(read_text_file(out2 / "segmentation_params.dump.toml").find("expected_counts = false"),
              std::string::npos);
}

TEST(CliRun, ExpectedCountsParquetAndTsvFiles) {
    TempDir tmp("run_expected_files");
    auto csv = write_2d_csv(tmp, 40);
    const fs::path pq = tmp.path / "pq";
    auto r = run_cli(tmp, "run '" + csv.string() + "' ':cell_id' -m 10 --iters 12 --output-style parquet"
                          " --skip-ncv-color -o '" + pq.string() + "'");
    ASSERT_TRUE(cli_success(r));
    expect_files(pq, {"feature_matrix.h5", "feature_matrix_expected.h5"});
    {
        const auto f = baysor_test::h5_open((pq / "feature_matrix_expected.h5").string());
        ASSERT_GE(f.id, 0);
        EXPECT_EQ(baysor_test::h5_type_class(f, "/matrix/data"), H5T_FLOAT);
    }
    const fs::path tsv = tmp.path / "tsv";
    r = run_cli(tmp, "run '" + csv.string() + "' ':cell_id' -m 10 --iters 12 --count-matrix-format tsv"
                     " --skip-ncv-color -o '" + tsv.string() + "'");
    ASSERT_TRUE(cli_success(r));
    expect_files(tsv, {"segmentation_counts.tsv", "segmentation_counts_expected.tsv"});
    EXPECT_EQ(first_line(tsv / "segmentation_counts_expected.tsv"), first_line(tsv / "segmentation_counts.tsv"));

    const fs::path off = tmp.path / "pq_off";
    r = run_cli(tmp, "run '" + csv.string() + "' ':cell_id' -m 10 --iters 12 --output-style parquet"
                     " --skip-ncv-color --no-expected-counts -o '" + off.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_FALSE(fs::exists(off / "feature_matrix_expected.h5"));
}

// cmd_run releases MoleculeData's coordinates for the segmentation loop and
// restores them from the loop's position matrix afterwards. The molecule
// table must carry the input coordinates bit for bit (2D and 3D; with MRF
// clustering and the chunk scratch files).
TEST(CliRun, CoordinatesAreRestoredBitForBitAfterTheSegmentation) {
    for (bool with_z : {false, true}) {
        SCOPED_TRACE(with_z ? "3D" : "2D");
        TempDir tmp(with_z ? "run_coords3d" : "run_coords2d");
        std::mt19937 rng(5);
        std::uniform_real_distribution<double> jit(-2.0, 2.0);
        std::vector<std::string> xs, ys, zs;
        auto text = [](double v) {
            char buf[40];
            std::snprintf(buf, sizeof(buf), "%.17g", v);
            return std::string(buf);
        };
        std::ofstream f(tmp.path / "mols.csv");
        f << "x,y,gene" << (with_z ? ",z" : "") << "\n";
        static const char* kGenes[] = {"GeneA", "GeneB", "GeneC", "GeneD"};
        for (int c = 0; c < 4; ++c) {
            for (int i = 0; i < 50; ++i) {
                xs.push_back(text(10.0 + 20.0 * (c % 2) + jit(rng) / 3.0));
                ys.push_back(text(10.0 + 20.0 * (c / 2) + jit(rng) / 7.0));
                if (with_z) zs.push_back(text(1.0 + jit(rng) / 11.0));
                f << xs.back() << "," << ys.back() << "," << kGenes[(c + i % 2) % 4];
                if (with_z) f << "," << zs.back();
                f << "\n";
            }
        }
        f.close();
        const fs::path out = tmp.path / "seg";
        const auto r = run_cli(tmp, "run '" + (tmp.path / "mols.csv").string() +
                                        "' -m 10 -s 2.5 --iters 55 --n-clusters 2 --output-style parquet"
                                        " --skip-ncv-color -t 2 -o '" +
                                        out.string() + "'");
        ASSERT_TRUE(cli_success(r));

        auto expect_column = [&](const std::string& name, const std::vector<std::string>& values) {
            const auto got = baysor_test::read_double_column((out / "molecules.parquet").string(), name);
            ASSERT_EQ(got.size(), values.size()) << name;
            for (std::size_t i = 0; i < values.size(); ++i) {
                const double want = std::strtod(values[i].c_str(), nullptr);
                ASSERT_EQ(std::memcmp(&got[i], &want, sizeof(double)), 0)
                    << name << "[" << i << "]: " << text(got[i]) << " vs " << values[i];
            }
        };
        expect_column("x", xs);
        expect_column("y", ys);
        if (with_z) expect_column("z", zs);
    }
}

// ============================================================================
// preview / segfree
// ============================================================================

TEST(CliPreview, WritesHtmlReport) {
    TempDir tmp("preview_ok");
    auto csv = write_wide_csv(tmp, 40);
    const fs::path out = tmp.path / "preview.html";

    auto r = run_cli(tmp, "preview '" + csv.string() + "' -m 10 -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_NE(r.out.find("Preview saved to"), std::string::npos) << r.out;
    EXPECT_NE(read_text_file(out).find("html"), std::string::npos);
}

TEST(CliPreview, StainImagesInTheReport) {
    TempDir tmp("preview_image");
    auto table = make_clumped_table(30, /*with_z=*/false, 0);
    auto csv = write_table_csv(tmp, "mols.csv", table);
    auto tif = write_mask_tiff(tmp.path / "stain.tif", table);
    const fs::path out = tmp.path / "preview.html";

    auto r = run_cli(tmp, "preview '" + csv.string() + "' -m 10 -o '" + out.string() + "' --image 'dapi=" +
                          tif.string() + "' --image-pixel-size 1 --image-origin 0,0");
    ASSERT_TRUE(cli_success(r));
    EXPECT_NE(r.out.find("Stain 'dapi': 64x64 px"), std::string::npos) << r.out;
    const std::string html = read_text_file(out);
    EXPECT_NE(html.find("data-g=\"bg\" data-k=\"s0\" data-all=\"1\""), std::string::npos);
    EXPECT_NE(html.find("data-g=\"bg\" value=\"s0\"> dapi</label>"), std::string::npos);
    EXPECT_EQ(html.find("src=\"http"), std::string::npos);
}

TEST(CliRun, StainImageArgumentsAreCheckedBeforeTheRun) {
    TempDir tmp("run_image_args");
    auto csv = write_wide_csv(tmp, 20);
    auto tif = write_mask_tiff(tmp.path / "stain.tif", make_clumped_table(10, false, 0));
    const std::string base = "run '" + csv.string() + "' -m 10 -s 2.5 --iters 5 --cluster-method none"
                             " --skip-ncv-color -o '" + (tmp.path / "seg").string() + "'";

    auto no_px = run_cli(tmp, base + " -p --image 'dapi=" + tif.string() + "'");
    EXPECT_EQ(no_px.exit_code, 1);
    EXPECT_NE((no_px.out + no_px.err).find("--image-pixel-size"), std::string::npos) << no_px.out;

    auto missing = run_cli(tmp, base + " -p --image dapi=/nonexistent/x.tif --image-pixel-size 1");
    EXPECT_EQ(missing.exit_code, 1);
    EXPECT_NE((missing.out + missing.err).find("not found"), std::string::npos) << missing.out;
    EXPECT_EQ((missing.out + missing.err).find("Running segmentation"), std::string::npos) << missing.out;

    auto bad = run_cli(tmp, base + " --image dapi");
    EXPECT_EQ(bad.exit_code, 1);
    EXPECT_NE((bad.out + bad.err).find("NAME=PATH"), std::string::npos) << bad.out;

    auto bad_origin = run_cli(tmp, base + " --image 'dapi=" + tif.string() + "' --image-pixel-size 1 --image-origin 5");
    EXPECT_EQ(bad_origin.exit_code, 1);
    EXPECT_NE((bad_origin.out + bad_origin.err).find("X,Y"), std::string::npos) << bad_origin.out;

    auto no_plot = run_cli(tmp, base + " --image 'dapi=" + tif.string() + "' --image-pixel-size 1");
    ASSERT_TRUE(cli_success(no_plot));
    EXPECT_NE((no_plot.out + no_plot.err).find("add --plot"), std::string::npos) << no_plot.out;
}

TEST(CliSegfree, InfersDefaultKAndWritesLoom) {
    TempDir tmp("segfree_default");
    auto csv = write_2d_csv(tmp, 50);
    const fs::path out = tmp.path / "ncvs.loom";

    auto r = run_cli(tmp, "segfree '" + csv.string() + "' -m 10 -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    // default_param_value("composition_neighborhood", min_molecules_per_cell=10, n_genes=4) == 10
    EXPECT_NE(r.out.find("Using k=10 neighbors for NCV composition"), std::string::npos) << r.out;
    expect_files(tmp.path, {"ncvs.loom"});
}

// NCVs count both hidden (NA) and visible genes: with two hidden genes the
// loom has three rows, the last one named NA.
TEST(CliSegfree, CountsNaAsOneExtraGeneCategory) {
    TempDir tmp("segfree_na");
    auto csv = write_2d_csv(tmp, 50);  // GeneA..GeneD
    const fs::path out = tmp.path / "ncvs_na.loom";
    const std::string map = tmp.write("map.tsv", "gene\tmetagene\nGeneC\tNA\nGeneD\tNA\n");
    // segfree takes the gene map through the config.
    const std::string cfg = tmp.write("gene_map.toml",
                                      "[molecules]\ngene_map = \"" + map + "\"\n");

    auto r = run_cli(tmp, "segfree '" + csv.string() + "' -m 10 -k 10 -c '" + cfg +
                              "' -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_NE(r.out.find("NCVs count NA as one extra gene: 2 model labels + 1 NA category"),
              std::string::npos) << r.out;
    {
        const auto f = baysor_test::h5_open(out.string());
        ASSERT_GE(f.id, 0);
        EXPECT_EQ(h5_sum_2d(out, "/matrix").rows, 3);  // GeneA, GeneB, NA
        EXPECT_EQ(baysor_test::h5_strings(f, "/row_attrs/Name"),
                  (std::vector<std::string>{"GeneA", "GeneB", "NA"}));
    }

    // No hidden genes: one row per gene and no NA row or log line.
    const fs::path out_plain = tmp.path / "ncvs_plain.loom";
    auto r2 = run_cli(tmp, "segfree '" + csv.string() + "' -m 10 -k 10 -o '" + out_plain.string() + "'");
    ASSERT_TRUE(cli_success(r2));
    EXPECT_EQ(r2.out.find("NCVs count NA"), std::string::npos) << r2.out;
    EXPECT_EQ(h5_sum_2d(out_plain, "/matrix").rows, 4);
    const auto f = baysor_test::h5_open(out_plain.string());
    ASSERT_GE(f.id, 0);
    const auto plain_rows = baysor_test::h5_strings(f, "/row_attrs/Name");
    ASSERT_EQ(plain_rows.size(), 4u);
    EXPECT_EQ(std::find(plain_rows.begin(), plain_rows.end(), "NA"), plain_rows.end());
}

// `run` builds its NCVs over the same categories and says so: with two kept
// genes the model has two labels plus the NA category, and the default NCV
// neighborhood k is derived from that count.
TEST(CliRun, NcvCountsHiddenGenesAsOneCategory) {
    TempDir tmp("run_ncv_na");
    auto csv = write_2d_csv(tmp, 50);
    const fs::path out = tmp.path / "seg";

    auto r = run_cli(tmp, "run '" + csv.string() + "' -m 10 -s 2.5 --iters 10 "
                          "--gene-filter-top-n 2 -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    const std::string log = read_text_file(out / "segmentation_log.log");
    EXPECT_NE(log.find("NCVs count NA as one extra gene: 2 model labels + 1 NA category"),
              std::string::npos) << log;
    EXPECT_NE(log.find("NCV neighborhood k = 10"), std::string::npos) << log;

    // Without hidden genes the line is absent and nothing about NCVs changes.
    const fs::path out2 = tmp.path / "seg2";
    auto r2 = run_cli(tmp, "run '" + csv.string() + "' -m 10 -s 2.5 --iters 10 -o '" + out2.string() + "'");
    ASSERT_TRUE(cli_success(r2));
    EXPECT_EQ(read_text_file(out2 / "segmentation_log.log").find("NCVs count NA"), std::string::npos);
}

TEST(CliSegfree, IgnoreInputErrorsFlagContinues) {
    TempDir tmp("segfree_ignore");
    // 200 valid molecules plus 11 rows with a missing x (above the 10-row floor).
    std::string csv = "x,y,gene,cell_id\n";
    for (int c = 0; c < 4; ++c) {
        for (int i = 0; i < 50; ++i) {
            csv += std::to_string(10.0 + 20.0 * (c % 2) + 0.1 * i) + "," +
                   std::to_string(10.0 + 20.0 * (c / 2) + 0.1 * i) + ",G" +
                   std::to_string(i % 4) + ",0\n";
        }
    }
    for (int i = 0; i < 11; ++i) csv += ",1,G1,0\n";
    const fs::path path = tmp.write("mols_bad.csv", csv);
    const fs::path out = tmp.path / "ncvs.loom";

    // Without the flag the run stops and names the override.
    auto r0 = run_cli(tmp, "segfree '" + path.string() + "' -m 10 -k 10 -o '" + out.string() + "'");
    EXPECT_EQ(r0.exit_code, 1) << r0.out << r0.err;
    EXPECT_NE(r0.err.find("--ignore-input-errors"), std::string::npos) << r0.err;

    // The segfree subcommand accepts the flag and drops the broken rows.
    auto r = run_cli(tmp, "segfree '" + path.string() +
                          "' -m 10 -k 10 --ignore-input-errors -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_NE((r.out + r.err).find("Dropped 11 invalid rows"), std::string::npos) << r.out << r.err;
    expect_files(tmp.path, {"ncvs.loom"});
}

TEST(CliSegfree, ExplicitKWithXeniumManifestInput) {
    TempDir tmp("segfree_xenium");
    fs::create_directories(tmp.path / "xen");
    tmp.write("xen/experiment.xenium", "run_folder,panel\nsynthetic,none\n");
    write_transcripts_parquet(tmp.path / "xen" / "transcripts.parquet", make_clumped_table(50, false, 0));
    const fs::path out = tmp.path / "ncvs.loom";

    auto r = run_cli(tmp, "segfree '" + tmp.file("xen/experiment.xenium") + "' -m 10 -k 12 -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    EXPECT_NE(r.out.find("Using k=12 neighbors for NCV composition"), std::string::npos) << r.out;
    expect_files(tmp.path, {"ncvs.loom"});
}

// The NCV colour strings and the transcript IDs are released after the
// molecule table when --plot is off; a run with NCV colours and polygons must
// still write the table with both columns.
TEST(CliRun, NcvColorsAndTranscriptIdsAreWrittenBeforeRelease) {
    TempDir tmp("ncv_release");
    const MoleculeTable table = make_clumped_table(50, /*with_z=*/false, 0);
    const fs::path csv = tmp.path / "mols.csv";
    {
        std::ofstream f(csv);
        f << "x,y,gene,cell_id,transcript_id\n";
        for (int i = 0; i < table.size(); ++i) {
            f << table.x[i] << "," << table.y[i] << "," << table.gene[i] << ","
              << table.cell[i] << "," << (900000 + i) << "\n";
        }
    }
    const fs::path out = tmp.path / "seg";
    auto r = run_cli(tmp, "run '" + csv.string() + "' :cell_id -m 5 -s 2.5 --iters 5"
                          " --cluster-method none --polygon-format GeometryCollection"
                          " -o '" + out.string() + "'");
    ASSERT_TRUE(cli_success(r));
    expect_files(out, {"segmentation.csv", "segmentation_cell_stats.csv",
                       "segmentation_polygons_2d.json"});

    const auto tids = csv_column(out / "segmentation.csv", "transcript_id");
    const auto colors = csv_column(out / "segmentation.csv", "ncv_color");
    ASSERT_EQ(tids.size(), static_cast<std::size_t>(table.size()));
    ASSERT_EQ(colors.size(), static_cast<std::size_t>(table.size()));
    for (int i = 0; i < table.size(); ++i) {
        EXPECT_EQ(tids[static_cast<std::size_t>(i)], std::to_string(900000 + i));
        EXPECT_FALSE(colors[static_cast<std::size_t>(i)].empty());
    }
}

TEST(CliRun, QcFlagsInEveryOutputStyleAndTheReportSummary) {
    TempDir tmp("wave2_columns");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto r = run_cli(tmp, resume_run_args(csv, tmp.path / "out", " -p"));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    const std::string header = first_line(tmp.path / "out" / "segmentation_cell_stats.csv");
    EXPECT_EQ(header.substr(header.size() - 9), ",qc_flags") << header;

    const std::string report = read_text_file(tmp.path / "out" / "report.html");
    EXPECT_NE(report.find("<tr><td>QC flags</td><td>"), std::string::npos);
    EXPECT_NE(report.find("<code>qc_flags</code> column"), std::string::npos);

    const auto csv_qc = baysor_test::csv_column(tmp.path / "out" / "segmentation_cell_stats.csv", "qc_flags");
    ASSERT_FALSE(csv_qc.empty());

    const auto pq = run_cli(tmp, resume_run_args(csv, tmp.path / "pq", " --output-style parquet"));
    ASSERT_EQ(pq.exit_code, 0) << pq.all();
    const std::string cells_parquet = (tmp.path / "pq" / "cells.parquet").string();
    ASSERT_TRUE(fs::is_regular_file(cells_parquet));
    // The Parquet column holds the same flags, row by row, and not only empties.
    const auto pq_qc = baysor_test::read_string_column(cells_parquet, "qc_flags");
    EXPECT_EQ(pq_qc, csv_qc);
    EXPECT_TRUE(std::any_of(pq_qc.begin(), pq_qc.end(), [](const std::string& f) { return !f.empty(); }));

    const auto loom = run_cli(tmp, "run '" + csv + "' :cell_id -m 10 -s 3 --iters 30 -t 2 -o '" +
                                          (tmp.path / "loom").string() + "'");
    ASSERT_EQ(loom.exit_code, 0) << loom.all();
    const baysor_test::H5Handle loom_f =
        baysor_test::h5_open((tmp.path / "loom" / "segmentation_counts.loom").string());
    ASSERT_GE(loom_f.id, 0);
    // The loom attribute of this run (its own cells, with a prior column)
    // carries flags, not only empty strings.
    const auto loom_qc = baysor_test::h5_strings(loom_f, "col_attrs/qc_flags");
    EXPECT_FALSE(loom_qc.empty());
    EXPECT_TRUE(std::any_of(loom_qc.begin(), loom_qc.end(), [](const std::string& f) { return !f.empty(); }));
}

TEST(Cli, RunInfoAndPriorDiagnostics) {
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

TEST(Cli, RecordedCommandIsShellQuoted) {
    // MAIN-14 item 5: the dump, run_info.json and the report record one
    // shell-quoted command, so arguments with spaces can be pasted again.
    TempDir tmp("quoted_cmd");
    const std::string csv = write_cells_csv(tmp, "my data.csv", 2, 2, 20);
    const fs::path out = tmp.path / "out dir";
    const auto r = run_cli(tmp, "run '" + csv + "' :cell_id -m 5 -s 6 --iters 5 -t 1 "
                                  "--skip-ncv-color -p -o '" + out.string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string quoted_csv = "'" + csv + "'";
    const std::string quoted_out = "'" + out.string() + "'";
    const std::string info = read_text_file(out / "run_info.json");
    EXPECT_NE(info.find(quoted_csv), std::string::npos) << info;
    EXPECT_NE(info.find(quoted_out), std::string::npos) << info;
    const std::string dump = read_text_file(out / "segmentation_params.dump.toml");
    EXPECT_NE(dump.find(quoted_csv), std::string::npos) << dump;
    EXPECT_NE(dump.find(quoted_out), std::string::npos) << dump;
    const std::string report = read_text_file(out / "report.html");
    const std::string esc_csv = "&#39;" + csv + "&#39;";
    const std::string esc_out = "&#39;" + out.string() + "&#39;";
    EXPECT_NE(report.find(esc_csv), std::string::npos);
    EXPECT_NE(report.find(esc_out), std::string::npos);
}

TEST(Cli, WarningsAndErrorsAlsoOnStderr) {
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
    EXPECT_NE(r2.err.find("Scale/unit check"), std::string::npos) << r2.out << r2.err;
}

TEST(Cli, JuliaEraFlagsGetAMigrationHint) {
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

TEST(Cli, FileLikeOutputDirectoryWarns) {
    TempDir tmp("robust_outfile");
    const std::string csv = tmp.write("m.csv", clumped_csv(20));
    const auto r = run_cli(tmp, "run '" + csv + "' -m 5 -s 2.5 --iters 5 --skip-ncv-color "
                                  "-o '" + (tmp.path / "X_segmentation.csv").string() + "'");
    EXPECT_NE((r.out + r.err).find("looks like a file"), std::string::npos) << r.out << r.err;
}

TEST(Cli, JuliaNumThreadsWarnsWhenUnused) {
    TempDir tmp("robust_julia_threads");
    const std::string csv = tmp.write("m.csv", clumped_csv(20));
    const auto r = run_cli(tmp, "run '" + csv + "' -m 5 -s 2.5 --iters 5 --skip-ncv-color "
                                  "-o '" + (tmp.path / "seg").string() + "'",
                           "-u OMP_NUM_THREADS JULIA_NUM_THREADS=4");
    EXPECT_NE((r.out + r.err).find("JULIA_NUM_THREADS is set"), std::string::npos) << r.out << r.err;
    EXPECT_NE(read_text_file(tmp.path / "seg" / "segmentation_log.log").find(
                  "JULIA_NUM_THREADS is set"), std::string::npos);
}

// E-21 / SEG-OD-2 and NCV-OD-4: the segmentation (with its prior, MRF
// clustering, colour values and count outputs) is identical at 1 and 4
// threads.
TEST(CliRun, MrfThreadCountDoesNotChangeTheSegmentation) {
    TempDir tmp("run_threads_mrf");
    const fs::path csv = write_2d_csv(tmp, 40, /*wide=*/true);
    const auto base = "run '" + csv.string() + "' :cell_id --prior-segmentation-confidence 0.5"
                      " -m 10 -s 2.5 --iters 20 --cluster-method mrf --n-clusters 2 -t ";
    const fs::path out1 = tmp.path / "t1";
    const fs::path out4 = tmp.path / "t4";
    const auto r1 = run_cli(tmp, base + "1 -o '" + out1.string() + "'");
    ASSERT_TRUE(cli_success(r1)) << r1.out << r1.err;
    const auto r4 = run_cli(tmp, base + "4 -o '" + out4.string() + "'");
    ASSERT_TRUE(cli_success(r4)) << r4.out << r4.err;
    const std::string seg1 = read_text_file(out1 / "segmentation.csv");
    ASSERT_FALSE(seg1.empty());
    EXPECT_EQ(seg1, read_text_file(out4 / "segmentation.csv"));
}

TEST(CliRun, LeidenThreadCountDoesNotChangeTheSegmentation) {
    TempDir tmp("run_threads_leiden");
    const fs::path csv = write_2d_csv(tmp, 40, /*wide=*/true);
    const auto base = "run '" + csv.string() + "' :cell_id --prior-segmentation-confidence 0.5"
                      " -m 10 -s 2.5 --iters 12 --cluster-method leiden -t ";
    const fs::path out1 = tmp.path / "t1";
    const fs::path out4 = tmp.path / "t4";
    const auto r1 = run_cli(tmp, base + "1 -o '" + out1.string() + "'");
    ASSERT_TRUE(cli_success(r1)) << r1.out << r1.err;
    const auto r4 = run_cli(tmp, base + "4 -o '" + out4.string() + "'");
    ASSERT_TRUE(cli_success(r4)) << r4.out << r4.err;
    const std::string seg1 = read_text_file(out1 / "segmentation.csv");
    ASSERT_FALSE(seg1.empty());
    EXPECT_EQ(seg1, read_text_file(out4 / "segmentation.csv"));
}
