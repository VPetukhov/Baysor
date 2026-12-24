// Tests of the resource estimate (`run --dry-run`, the per-run estimate and the
// memory warning), the cheap dataset summary and the automatic crop
// (`--crop auto`). Pure functions are tested directly; the CLI behaviour is
// tested by running the `baysor` executable as a subprocess.

#include <gtest/gtest.h>


#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/crop.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
#include "test_arrow_helpers.h"
#include "test_cov_helpers.h"

namespace {

namespace fs = std::filesystem;

using baysor::AutoCropRequest;
using baysor::AutoCropResult;
using baysor::DatasetSummary;
using baysor::MoleculeInputOptions;
using baysor::parse_crop_spec;
using baysor::summarize_dataset;
using baysor_test::TempDir;
using baysor_test::resume_run_args;
using baysor_test::toml_value;
using baysor_test::write_cells_csv;
using namespace baysor_test::arrow_test;

/// "42 s", "16 min", "2.4 h" (test helper; the production caller was removed).
std::string format_duration(double seconds) {
    if (seconds < 0) return "unknown";
    if (seconds < 120.0) return baysor::detail::human(seconds, "s");
    if (seconds < 7200.0) return baysor::detail::human(seconds / 60.0, "min");
    return baysor::detail::human(seconds / 3600.0, "h");
}

// ---------------------------------------------------------------------------
// Synthetic molecule tables
// ---------------------------------------------------------------------------

struct Table {
    std::vector<double> x, y, z;
    std::vector<std::string> gene;
    std::vector<double> qv;
};

/// `n_dense` molecules in a small square of `dense_side` at (0,0) with genes
/// cycling through the panel, and `n_sparse` molecules spread over the whole
/// `extent` square with only the first gene (so the dense region also carries
/// a different gene composition).
Table make_two_region_table(int n_dense, int n_sparse, double dense_side,
                            double extent, int n_genes, bool with_z = false) {
    Table t;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const char* kGenes[] = {"GeneA", "GeneB", "GeneC", "GeneD"};
    for (int i = 0; i < n_dense; ++i) {
        t.x.push_back(u01(rng) * dense_side);
        t.y.push_back(u01(rng) * dense_side);
        if (with_z) t.z.push_back(u01(rng) * 10.0);
        t.gene.push_back(kGenes[i % std::min(n_genes, 4)]);
        t.qv.push_back(30.0);
    }
    for (int i = 0; i < n_sparse; ++i) {
        t.x.push_back(u01(rng) * extent);
        t.y.push_back(u01(rng) * extent);
        if (with_z) t.z.push_back(u01(rng) * 10.0);
        t.gene.push_back("GeneA");
        t.qv.push_back(30.0);
    }
    return t;
}

std::string write_table_csv(const TempDir& tmp, const std::string& name, const Table& t) {
    std::ofstream f(tmp.path / name);
    f << "x,y" << (t.z.empty() ? "" : ",z") << ",gene,qv\n";
    for (size_t i = 0; i < t.x.size(); ++i) {
        f << t.x[i] << "," << t.y[i] << ",";
        if (!t.z.empty()) f << t.z[i] << ",";
        f << t.gene[i] << "," << t.qv[i] << "\n";
    }
    return tmp.file(name);
}

std::string write_table_parquet(const TempDir& tmp, const std::string& name, const Table& t) {
    Columns columns = {{"x", arr_f64(t.x)}, {"y", arr_f64(t.y)}};
    if (!t.z.empty()) columns.push_back({"z", arr_f64(t.z)});
    columns.push_back({"gene", arr_str(t.gene)});
    columns.push_back({"qv", arr_f64(t.qv)});
    return write_parquet(tmp, name, columns);
}

// ============================================================================
// Model
// ============================================================================

TEST(EstimateModel, StoreRowIsChargedPerPriorLabel) {
    // The store's tables are held per prior label; the row's cell
    // term is the per-label coefficient, and the section-wide summary takes the
    // plan's prior-label count (not the predicted cells) for the store. The
    // boundary is 0 labels (no prior: rows and floor only) and one label.
    const baysor::ChunkStageModel& store = baysor::chunk_stage_model("store");
    ASSERT_GT(store.bytes_per_cell, 0.0);
    const std::int64_t rows = 31398794;   // the 31.4 M CosMx colon trace
    const std::int64_t none = baysor::chunk_stage_peak_bytes(store, rows, 0);
    const std::int64_t one = baysor::chunk_stage_peak_bytes(store, rows, 1);
    EXPECT_NEAR(static_cast<double>(one - none), store.bytes_per_cell, 1.0);
    const std::int64_t many = baysor::chunk_stage_peak_bytes(store, rows, 80641);
    EXPECT_NEAR(static_cast<double>(many - none), 80641.0 * store.bytes_per_cell, 1.0);

    const std::int64_t cells = 2400000;
    const auto store_predicted = [&](std::int64_t labels) {
        baysor::ChunkPlan plan;
        baysor::ChunkInfo chunk;
        chunk.id = 1;
        chunk.section = 1;
        chunk.core_molecules = rows;
        plan.chunks.push_back(chunk);
        plan.prior_stats.cells = labels;
        baysor::ChunkModelInputs inputs;
        inputs.n_genes = 315;
        inputs.ncv_colors = false;
        inputs.mrf_clustering = false;
        const baysor::ChunkPlanPrediction prediction = baysor::predict_chunk_peaks(
            plan, inputs, 0.0, std::int64_t{6} << 30);
        for (const auto& stage : prediction.stages) {
            if (stage.stage == "store") return stage.bytes;
        }
        return std::int64_t{-1};
    };
    EXPECT_EQ(store_predicted(579), baysor::chunk_stage_peak_bytes(store, rows, 579));
    EXPECT_EQ(store_predicted(80641), baysor::chunk_stage_peak_bytes(store, rows, 80641));
    EXPECT_EQ(store_predicted(0), baysor::chunk_stage_peak_bytes(store, rows, 0));
    EXPECT_NE(store_predicted(579), baysor::chunk_stage_peak_bytes(store, rows, cells));
}

// ============================================================================
// Formatting and the memory budget
// ============================================================================

TEST(EstimateFormatting, CountsBytesAndDurations) {
    EXPECT_EQ(baysor::format_count(0), "0");
    EXPECT_EQ(baysor::format_count(999), "999");
    EXPECT_EQ(baysor::format_count(1000), "1,000");
    EXPECT_EQ(baysor::format_count(1299709), "1,299,709");
    EXPECT_EQ(baysor::format_count(-1234), "-1,234");

    EXPECT_EQ(baysor::format_bytes(512), "512 B");
    EXPECT_EQ(baysor::format_bytes(1536), "1.50 KiB");
    EXPECT_EQ(baysor::format_bytes(2 * 1048576.0), "2.00 MiB");
    EXPECT_EQ(baysor::format_bytes(1.5 * 1073741824.0), "1.50 GiB");

    EXPECT_EQ(format_duration(42), "42.0 s");
    EXPECT_EQ(format_duration(600), "10.0 min");
    EXPECT_EQ(format_duration(7200), "2.00 h");
}

TEST(MemoryBudgetParsing, Meminfo) {
    const std::string meminfo =
        "MemTotal:       65847000 kB\n"
        "MemFree:          123456 kB\n"
        "MemAvailable:   33554432 kB\n";
    EXPECT_DOUBLE_EQ(baysor::parse_meminfo_mem_available(meminfo), 33554432.0 * 1024.0);
    EXPECT_DOUBLE_EQ(baysor::parse_meminfo_mem_available("MemTotal: 1 kB\n"), -1.0);
    EXPECT_DOUBLE_EQ(baysor::parse_meminfo_mem_available("MemAvailable: not-a-number\n"), -1.0);
}

TEST(MemoryBudgetParsing, CgroupFiles) {
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_bytes("8589934592\n", -2), 8589934592.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_bytes("max\n", -2), -1.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_bytes("", -2), -2.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_bytes("banana", -2), -2.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_bytes("2147483648\n", -1), 2147483648.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_bytes("", -1), -1.0);
}

TEST(MemoryBudgetParsing, TakesTheTighterOfMemAndCgroupHeadroom) {
    TempDir tmp("budget");
    const std::string meminfo = tmp.write("meminfo", "MemAvailable:   1000 kB\n");
    const std::string cgmax = tmp.write("memory.max", "4000000\n");
    const std::string cgcur = tmp.write("memory.current", "1000000\n");
    const auto budget = baysor::query_memory_budget(meminfo, cgmax, cgcur);
    EXPECT_TRUE(budget.known);
    EXPECT_DOUBLE_EQ(budget.available_bytes, 1000.0 * 1024.0);   // MemAvailable is tighter
    EXPECT_DOUBLE_EQ(budget.cgroup_limit_bytes, 4000000.0);
    EXPECT_DOUBLE_EQ(budget.cgroup_used_bytes, 1000000.0);

    const std::string tiny_mem = tmp.write("meminfo2", "MemAvailable: 100000000 kB\n");
    const auto cgroup_tighter = baysor::query_memory_budget(tiny_mem, cgmax, cgcur);
    EXPECT_DOUBLE_EQ(cgroup_tighter.available_bytes, 3000000.0);

    const auto unlimited = baysor::query_memory_budget(tiny_mem, tmp.write("m3", "max\n"),
                                                       tmp.write("c3", "5\n"));
    EXPECT_DOUBLE_EQ(unlimited.available_bytes, 100000000.0 * 1024.0);

    const auto missing = baysor::query_memory_budget(tmp.file("nope"), tmp.file("nope2"),
                                                     tmp.file("nope3"));
    EXPECT_FALSE(missing.known);
}

// ============================================================================
// Cheap dataset summary
// ============================================================================

TEST(DatasetSummary, CsvMatchesLoaderAfterFilters) {
    TempDir tmp("summary_csv");
    Table t = make_two_region_table(500, 500, 10.0, 100.0, 4);
    // Drop some rows below the qv threshold and outside the bounds.
    for (size_t i = 0; i < t.qv.size(); i += 7) t.qv[i] = 5.0;
    const std::string path = write_table_csv(tmp, "molecules.csv", t);

    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 5;
    opts.min_qv = 20.0;
    opts.x_min = 0.0;
    opts.x_max = 85.0;
    opts.min_molecules_per_gene = 10;
    opts.exclude_genes = "GeneD";

    const DatasetSummary summary = summarize_dataset(path, opts);
    const auto data = baysor::load_molecules(path, opts);
    EXPECT_EQ(summary.n_molecules, data.n_molecules());
    EXPECT_EQ(summary.n_genes, data.n_genes());
    EXPECT_FALSE(summary.has_z);
}

TEST(DatasetSummary, ParquetMatchesLoaderAndUsesFooterRowCount) {
    TempDir tmp("summary_parquet");
    Table t = make_two_region_table(400, 300, 10.0, 50.0, 4, /*with_z=*/true);
    const std::string path = write_table_parquet(tmp, "molecules.parquet", t);

    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 3;
    opts.min_molecules_per_gene = 2;

    const DatasetSummary summary = summarize_dataset(path, opts);
    const auto data = baysor::load_molecules(path, opts);
    EXPECT_EQ(summary.n_molecules, data.n_molecules());
    EXPECT_EQ(summary.n_genes, data.n_genes());
    EXPECT_TRUE(summary.has_z);
    EXPECT_EQ(data.n_dims(), 3);
}

TEST(DatasetSummary, RejectsUnsupportedFormats) {
    TempDir tmp("summary_bad");
    const std::string path = tmp.write("molecules.txt", "x,y,gene\n");
    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 3;
    EXPECT_THROW_MSG(summarize_dataset(path, opts), std::runtime_error, "Unsupported file format");
}

// ============================================================================
// Auto crop
// ============================================================================

TEST(CropSpec, ParsesAutoAndTargets) {
    EXPECT_EQ(parse_crop_spec("auto").target_molecules, 150000);
    EXPECT_EQ(parse_crop_spec("AUTO").target_molecules, 150000);
    EXPECT_EQ(parse_crop_spec("auto:1000").target_molecules, 1000);
    EXPECT_EQ(parse_crop_spec(" auto:250 ").target_molecules, 250);
    EXPECT_THROW(parse_crop_spec(""), std::runtime_error);
    EXPECT_THROW(parse_crop_spec("dense"), std::runtime_error);
    EXPECT_THROW(parse_crop_spec("auto:"), std::runtime_error);
    EXPECT_THROW(parse_crop_spec("auto:0"), std::runtime_error);
    EXPECT_THROW(parse_crop_spec("auto:-5"), std::runtime_error);
    EXPECT_THROW(parse_crop_spec("auto:12x"), std::runtime_error);
}

TEST(AutoCrop, PicksTheDenseRepresentativeWindow) {
    TempDir tmp("crop_dense");
    // 6,000 molecules in a 20 x 20 square at the origin (composition: 4 genes),
    // 4,000 spread over 400 x 400 (composition: GeneA only).
    Table t = make_two_region_table(6000, 4000, 20.0, 400.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);

    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 5;
    AutoCropRequest request;
    request.target_molecules = 5000;

    const AutoCropResult crop = baysor::select_auto_crop(path, opts, request);
    ASSERT_TRUE(crop.cropped);
    EXPECT_EQ(crop.n_total, 10000);
    // The window is in the dense corner, not the sparse area.
    EXPECT_LE(crop.x_max, 200.0);
    EXPECT_LE(crop.y_max, 200.0);
    EXPECT_GE(crop.x_min, 0.0);
    EXPECT_LE(crop.n_molecules, request.target_molecules + request.target_molecules / 4);
    EXPECT_GE(crop.n_molecules, request.target_molecules * 3 / 4);
    // The dense region has all four genes; the whole dataset is dominated by
    // GeneA, so the correlation is high but not perfect.
    EXPECT_GT(crop.gene_correlation, 0.5);
    EXPECT_GT(crop.occupancy, 0.1);

    // Deterministic: the same input gives the same window.
    const AutoCropResult again = baysor::select_auto_crop(path, opts, request);
    EXPECT_DOUBLE_EQ(crop.x_min, again.x_min);
    EXPECT_DOUBLE_EQ(crop.x_max, again.x_max);
    EXPECT_DOUBLE_EQ(crop.y_min, again.y_min);
    EXPECT_DOUBLE_EQ(crop.y_max, again.y_max);
    EXPECT_EQ(crop.n_molecules, again.n_molecules);

    // The printed bounds reproduce the window.
    const std::string args = baysor::auto_crop_bounds_args(crop);
    EXPECT_NE(args.find("--x-min"), std::string::npos);
    EXPECT_NE(args.find("--y-max"), std::string::npos);
    EXPECT_EQ(args.find("--z-min"), std::string::npos);   // 2D input
}

TEST(AutoCrop, WholeDatasetWhenTargetIsLarger) {
    TempDir tmp("crop_whole");
    Table t = make_two_region_table(500, 500, 10.0, 100.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 3;
    AutoCropRequest request;
    request.target_molecules = 50000;
    const AutoCropResult crop = baysor::select_auto_crop(path, opts, request);
    EXPECT_FALSE(crop.cropped);
    EXPECT_EQ(crop.n_molecules, 1000);
    EXPECT_NE(baysor::format_auto_crop(crop).find("no crop is applied"), std::string::npos);
}

TEST(AutoCrop, WorksInThreeDimensions) {
    TempDir tmp("crop_3d");
    Table t = make_two_region_table(8000, 2000, 20.0, 100.0, 4, /*with_z=*/true);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 3;
    AutoCropRequest request;
    request.target_molecules = 4000;
    const AutoCropResult crop = baysor::select_auto_crop(path, opts, request);
    ASSERT_TRUE(crop.cropped);
    EXPECT_TRUE(crop.is_3d);
    EXPECT_GT(crop.z_max, crop.z_min);
    EXPECT_LE(crop.z_min, 10.0);
    EXPECT_GE(crop.z_max, 0.0);
    EXPECT_NE(baysor::auto_crop_bounds_args(crop).find("--z-min"), std::string::npos);
    EXPECT_LE(crop.n_molecules, request.target_molecules + request.target_molecules / 2);
    EXPECT_GE(crop.n_molecules, request.target_molecules / 4);
    // The chosen box is inside the dense corner.
    EXPECT_LE(crop.x_max, 100.0);
    EXPECT_LE(crop.y_max, 100.0);
}

TEST(AutoCrop, RespectsExplicitBoundsAsTheFrame) {
    TempDir tmp("crop_bounds");
    Table t = make_two_region_table(6000, 4000, 20.0, 400.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 3;
    opts.x_min = 100.0;   // excludes the dense corner at the origin
    opts.y_min = 100.0;
    AutoCropRequest request;
    request.target_molecules = 1000;
    const AutoCropResult crop = baysor::select_auto_crop(path, opts, request);
    ASSERT_TRUE(crop.cropped);
    EXPECT_GE(crop.x_min, 100.0);
    EXPECT_GE(crop.y_min, 100.0);
    EXPECT_LE(crop.x_max, 400.0 + 1e-6);
    EXPECT_LE(crop.y_max, 400.0 + 1e-6);
}

TEST(AutoCrop, FiltersCountAsTheFrame) {
    TempDir tmp("crop_filters");
    Table t = make_two_region_table(6000, 4000, 20.0, 400.0, 4);
    // Half of the sparse molecules fail the qv filter.
    for (size_t i = 6000; i < t.qv.size(); i += 2) t.qv[i] = 1.0;
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 3;
    opts.min_qv = 20.0;
    AutoCropRequest request;
    request.target_molecules = 3000;
    const AutoCropResult crop = baysor::select_auto_crop(path, opts, request);
    ASSERT_TRUE(crop.cropped);
    EXPECT_EQ(crop.n_total, 8000);   // 2,000 sparse molecules drop out
    EXPECT_LE(crop.x_max, 200.0);
}

TEST(AutoCrop, EmptyInputThrows) {
    TempDir tmp("crop_empty");
    Table t;
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 3;
    EXPECT_THROW_MSG(baysor::select_auto_crop(path, opts, AutoCropRequest{}),
                     baysor::InputValidationError, "has no data rows");
}

TEST(AutoCrop, AllInvalidRowsReportTheValidationError) {
    // DATA3-5: a file whose rows are all invalid names the column and rows
    // (the validation error), not "no molecules pass the input filters".
    TempDir tmp("crop_invalid");
    const std::string path = tmp.write("bad.csv",
        "x,y,gene\nnot_a_number,1,G1\nalso_bad,2,G2\n");
    MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 3;
    EXPECT_THROW_MSG(baysor::select_auto_crop(path, opts, AutoCropRequest{}),
                     baysor::InputValidationError, "input rows are invalid");
}

// ============================================================================
// CLI: --dry-run and --crop auto
// ============================================================================

using baysor_test::cli::run_cli;

TEST(CliDryRun, RejectsInvalidCropSpec) {
    TempDir tmp("cli_bad_crop");
    Table t = make_two_region_table(100, 100, 10.0, 50.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    const auto r = run_cli(tmp, "run '" + path + "' -m 3 -s 5 --crop dense --dry-run");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE((r.out + r.err).find("Invalid --crop value"), std::string::npos);
}

TEST(CliDryRun, AcceptsTheBoundaryValueOfEveryCheckedOption) {
    // E-19: four option values are checked by the parser; the valid boundary
    // of each (the legacy alias, the largest non-default style, the smallest
    // suffixed size that fits, the smallest crop target) is accepted and the
    // dry run proceeds.
    TempDir tmp("cli_option_values");
    Table t = make_two_region_table(100, 100, 10.0, 50.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    const auto r = run_cli(tmp, "run '" + path + "' -m 3 -s 5 --dry-run --cluster-method ica_mrf"
                                " --output-style legacy --memory-limit 6144M --crop auto:100");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_NE(r.out.find("Dry run"), std::string::npos) << r.out;
}

TEST(CliDryRun, RejectsAMemoryLimitBelowAChunkStageBase) {
    TempDir tmp("cli_too_small_limit");
    Table t = make_two_region_table(100, 100, 10.0, 50.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    const std::string out_dir = tmp.file("out");
    // The smallest workable limit comes from the chunk stage model, not a
    // restated number (TRUN-18): one byte below the model's minimum is refused.
    // The check in `run` uses the model's one-row minimum without the data's
    // gene count (`check_run_options`).
    const std::int64_t minimum = baysor::chunk_min_memory_limit().bytes;
    ASSERT_GT(minimum, 4096);
    const std::string limit = std::to_string(minimum - 1) + "B";
    for (const std::string dry : {" --dry-run", ""}) {
        const auto r = run_cli(tmp, "run '" + path + "' -m 3 -s 5 -o '" + out_dir +
                                    "' --memory-limit " + limit + dry);
        EXPECT_NE(r.exit_code, 0) << dry;
        EXPECT_NE((r.out + r.err).find("smallest workable limit"), std::string::npos) << dry;
        EXPECT_NE((r.out + r.err).find("before the first row"), std::string::npos) << dry;
    }
    EXPECT_FALSE(std::filesystem::exists(out_dir));
}

TEST(CliCrop, WritesTheChosenBoundsIntoTheParamsDump) {
    TempDir tmp("cli_crop_run");
    // A dense centre on an empty background, so a crop has something to pick.
    Table t = make_two_region_table(6000, 600, 20.0, 200.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    const std::string out_dir = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + path + "' -m 5 -s 4 --crop auto:3000 --skip-ncv-color "
                                "-o '" + out_dir + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_NE(r.out.find("auto crop:"), std::string::npos);
    EXPECT_NE(r.out.find("Chunk plan:"), std::string::npos);

    const std::string dump = baysor_test::read_text_file(out_dir + "/segmentation_params.dump.toml");
    ASSERT_FALSE(dump.empty());
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;
    ASSERT_NO_THROW(x_min = std::stod(toml_value(dump, "x_min")));
    ASSERT_NO_THROW(x_max = std::stod(toml_value(dump, "x_max")));
    ASSERT_NO_THROW(y_min = std::stod(toml_value(dump, "y_min")));
    ASSERT_NO_THROW(y_max = std::stod(toml_value(dump, "y_max")));
    ASSERT_TRUE(std::isfinite(x_min) && std::isfinite(x_max));
    ASSERT_TRUE(std::isfinite(y_min) && std::isfinite(y_max));
    EXPECT_LT(x_min, x_max);
    EXPECT_LT(y_min, y_max);
    EXPECT_LE(x_max, 25.0);   // the dense corner
    EXPECT_LE(y_max, 25.0);

    // The dumped window used as explicit --x-min/... loads the same number of
    // molecules (--iters 5: the segmentation itself is not compared).
    const std::string out_dir2 = tmp.file("out2");
    const auto r2 = run_cli(tmp, "run '" + path + "' -m 5 -s 4 --iters 5 "
                                 "--x-min " + toml_value(dump, "x_min") +
                                 " --x-max " + toml_value(dump, "x_max") +
                                 " --y-min " + toml_value(dump, "y_min") +
                                 " --y-max " + toml_value(dump, "y_max") +
                                 " --skip-ncv-color -o '" + out_dir2 + "'");
    ASSERT_EQ(r2.exit_code, 0) << r2.out << r2.err;
    auto loaded_count = [](const std::string& out) {
        const std::string marker = "Loaded ";
        const size_t pos = out.find(marker);
        if (pos == std::string::npos) return -1;
        return std::atoi(out.c_str() + pos + marker.size());
    };
    const int n_crop = loaded_count(r.out);
    const int n_explicit = loaded_count(r2.out);
    EXPECT_GT(n_crop, 0);
    EXPECT_EQ(n_crop, n_explicit);
}

TEST(CliCrop, PreviewAcceptsCrop) {
    TempDir tmp("cli_crop_preview");
    Table t = make_two_region_table(3000, 500, 20.0, 200.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    const std::string out_html = tmp.file("preview.html");
    const auto r = run_cli(tmp, "preview '" + path + "' -m 5 --crop auto:1500 -o '" + out_html + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_NE(r.out.find("auto crop:"), std::string::npos);
    EXPECT_TRUE(std::filesystem::exists(out_html));
}

// Every dry-run shape: the estimate is printed, the flags are reported and no
// output directory is created.
TEST(CliDryRun, PrintsTheEstimateAndWritesNothing) {
    TempDir tmp("cli_dry_run");
    Table t = make_two_region_table(2000, 2000, 20.0, 200.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    const std::string cells = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    const struct {
        std::string extra;
        const char* line;
    } cases[] = {
        {" --dry-run", "Predicted peak RSS"},
        {" --dry-run", "NCV colours      fast"},
        {" --dry-run", "expected counts  on"},
        {" --dry-run --no-expected-counts", "expected counts  off (--no-expected-counts)"},
        {" --dry-run --resume -p --crop auto:200", "plot report      on (-p)"},
        {" --dry-run --resume -p --crop auto:200", "auto crop:"},
    };
    for (const auto& c : cases) {
        const auto r = run_cli(tmp, resume_run_args(cells, out, c.extra));
        ASSERT_EQ(r.exit_code, 0) << c.extra << "\n" << r.all();
        EXPECT_NE(r.all().find(c.line), std::string::npos) << c.extra << "\n" << r.all();
        EXPECT_FALSE(fs::exists(out)) << "a dry run must not create the output directory";
    }
    // The bigger table reports its molecule count and the fast NCV colours.
    const auto r = run_cli(tmp, "run '" + path + "' -m 5 -s 5 -o '" + out.string() + "' --dry-run");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_NE(r.out.find("Dry run"), std::string::npos);
    EXPECT_NE(r.out.find("Predicted peak RSS"), std::string::npos);
    EXPECT_NE(r.out.find("NCV colours      fast"), std::string::npos);
    EXPECT_NE(r.out.find("4,000"), std::string::npos);
    EXPECT_NE(r.out.find("Loom output"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("predicted compressed"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("dense float32"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("2 layers"), std::string::npos) << r.out;
    EXPECT_FALSE(std::filesystem::exists(out)) << "a dry run must not create the output directory";
    const auto no_expected = run_cli(tmp, "run '" + path + "' -m 5 -s 5 -o '" + out.string() +
                                            "' --dry-run --no-expected-counts");
    ASSERT_EQ(no_expected.exit_code, 0) << no_expected.all();
    EXPECT_NE(no_expected.out.find("1 layer"), std::string::npos) << no_expected.out;

    // Option errors are reported before the estimate, also writing nothing.
    const auto bad = run_cli(tmp, "run '" + cells + "' -m 0 -s 3 --dry-run -o '" + out.string() + "'");
    EXPECT_EQ(bad.exit_code, 1) << bad.all();
    EXPECT_NE(bad.all().find("'min_molecules_per_cell' must be positive"), std::string::npos) << bad.all();
    EXPECT_EQ(bad.all().find("Dry run"), std::string::npos) << bad.all();
    EXPECT_FALSE(fs::exists(out));

    // The Loom line is only for the dense Loom layout; the Parquet style writes
    // the sparse 10x HDF5 matrix instead.
    const auto parquet = run_cli(tmp, "run '" + path + "' -m 5 -s 5 -o '" + out.string() +
                                           "' --dry-run --output-style parquet");
    ASSERT_EQ(parquet.exit_code, 0) << parquet.all();
    EXPECT_EQ(parquet.all().find("Loom output"), std::string::npos) << parquet.all();
}

// OD-11 (wave G compressed): the dry run predicts the on-disk compressed size
// of the Loom file from the inputs it has (the plan's cells, the tissue
// density, the scale and the gene shares), counts the expected layer when it
// is on, and warns above about 50 GiB naming the sparse 10x output option.
TEST(CliDryRun, LoomSizeEstimateWarnsAbove50GiB) {
    EXPECT_EQ(baysor::loom_dense_bytes(1000, 500, false), 2'000'000);
    EXPECT_EQ(baysor::loom_dense_bytes(1000, 500, true), 4'000'000);

    baysor::LoomSizeInputs in;
    in.n_genes = 262;
    in.n_molecules = 125'000;
    in.plan_cells = 635;
    in.expected_counts = true;
    // No tissue density or scale: the plan's own cells are the estimate.
    EXPECT_EQ(baysor::loom_estimated_cells(in), 635.0);
    const std::string small = baysor::format_loom_dry_run(in);
    EXPECT_NE(small.find("Loom output"), std::string::npos) << small;
    EXPECT_NE(small.find("predicted compressed"), std::string::npos) << small;
    EXPECT_NE(small.find(" - "), std::string::npos) << small;  // low - high
    EXPECT_NE(small.find("635 estimated cells"), std::string::npos) << small;
    EXPECT_NE(small.find("dense float32"), std::string::npos) << small;
    EXPECT_NE(small.find("2 layers"), std::string::npos) << small;
    EXPECT_EQ(small.find("Warning"), std::string::npos) << small;
    // Deflate shrinks the dense payload: the prediction is below it.
    EXPECT_LT(baysor::loom_compressed_bytes(in), baysor::loom_dense_bytes(262, 635, true));

    // The expected layer counts, and the gene shares change the estimate.
    in.expected_counts = false;
    EXPECT_NE(baysor::format_loom_dry_run(in).find("1 layer"), std::string::npos)
        << baysor::format_loom_dry_run(in);
    EXPECT_LT(baysor::loom_compressed_bytes(in), baysor::loom_dense_bytes(262, 635, false) * 2);
    in.expected_counts = true;
    // The gene shares change the estimate (a skewed panel has fewer distinct
    // genes per cell than the uniform fallback over the panel).
    std::vector<std::int64_t> skewed(262, 233);
    skewed[0] = 64'000;
    in.gene_counts = &skewed;
    const std::int64_t with_counts = baysor::loom_compressed_bytes(in);
    in.gene_counts = nullptr;
    EXPECT_NE(with_counts, baysor::loom_compressed_bytes(in));

    // A density and a scale that put the molecules per cell above the plan's
    // blended cells lower the estimate.
    in.tissue_area = 1.0;
    in.tissue_molecules = 10.0;
    in.scale_um = 1.0;
    EXPECT_LT(baysor::loom_estimated_cells(in), in.plan_cells);
    in.tissue_area = 0.0;
    in.tissue_molecules = 0.0;
    in.scale_um = -1.0;

    // The warning follows the compressed size: a WTX-scale slide (18,935
    // genes) stays below 50 GiB at 3 M cells and warns above it at 16 M.
    baysor::LoomSizeInputs wtx;
    wtx.n_genes = 18'935;
    wtx.plan_cells = 3'000'000;
    wtx.n_molecules = 630'000'000;
    wtx.expected_counts = true;
    EXPECT_GT(baysor::loom_dense_bytes(18935, 2'950'000, true), std::int64_t{50} << 30);
    EXPECT_LT(baysor::loom_compressed_bytes(wtx), std::int64_t{50} << 30);
    EXPECT_EQ(baysor::format_loom_dry_run(wtx).find("Warning"), std::string::npos)
        << baysor::format_loom_dry_run(wtx);
    wtx.plan_cells = 16'000'000;
    wtx.n_molecules = 3'200'000'000LL;
    EXPECT_GT(baysor::loom_compressed_bytes(wtx), std::int64_t{50} << 30);
    const std::string warn = baysor::format_loom_dry_run(wtx);
    EXPECT_NE(warn.find("Warning"), std::string::npos) << warn;
    EXPECT_NE(warn.find("--output-style parquet"), std::string::npos) << warn;
    EXPECT_NE(warn.find("sparse 10x"), std::string::npos) << warn;
}

}  // namespace

// RUNCTL-1 / E3: the chunk verdict names the memory limit and the machine;
// a peak equal to the limit still fits.
TEST(EstimateVerdict, TheMemoryLimitAndTheMachineAreJudgedAtTheBoundary) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    baysor::MemoryBudget budget;
    budget.known = true;
    budget.available_bytes = 2.0 * kGiB;
    const std::string over = baysor::format_chunk_verdict(1.5 * kGiB, 1.0 * kGiB, budget);
    EXPECT_NE(over.find("does not fit the memory limit"), std::string::npos) << over;
    EXPECT_NE(over.find("--memory-limit"), std::string::npos) << over;
    // At the boundary: a peak equal to the limit does not exceed it; it fits
    // the machine as well.
    const std::string at = baysor::format_chunk_verdict(1.0 * kGiB, 1.0 * kGiB, budget);
    EXPECT_EQ(at.find("memory limit"), std::string::npos) << at;
    EXPECT_NE(at.find("fits"), std::string::npos) << at;
    // No limit: the machine alone. Above it names the fallback options.
    const std::string machine = baysor::format_chunk_verdict(2.5 * kGiB, 0.0, budget);
    EXPECT_NE(machine.find("does not fit"), std::string::npos) << machine;
    EXPECT_EQ(machine.find("memory limit"), std::string::npos) << machine;
    // Within 90 % is tight; above 90 % but within is fits.
    const std::string tight = baysor::format_chunk_verdict(1.9 * kGiB, 0.0, budget);
    EXPECT_NE(tight.find("tight"), std::string::npos) << tight;
    const std::string ok = baysor::format_chunk_verdict(1.5 * kGiB, 0.0, budget);
    EXPECT_NE(ok.find("fits"), std::string::npos) << ok;
    const baysor::MemoryBudget unknown{};
    EXPECT_TRUE(baysor::format_chunk_verdict(1.5 * kGiB, 0.0, unknown).empty());
}
