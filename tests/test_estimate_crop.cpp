// Tests of the resource estimate (`run --dry-run`, the per-run estimate and the
// memory warning), the cheap dataset summary and the automatic crop
// (`--crop auto`). Pure functions are tested directly; the CLI behaviour is
// tested by running the `baysor` executable as a subprocess.

#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "baysor/data_loading/crop.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
#include "test_cov_helpers.h"

namespace {

using baysor::AutoCropRequest;
using baysor::AutoCropResult;
using baysor::DatasetSummary;
using baysor::MoleculeInputOptions;
using baysor::ResourceEstimate;
using baysor::ResourceEstimateInputs;
using baysor::parse_crop_spec;
using baysor::summarize_dataset;
using baysor_test::TempDir;

ResourceEstimateInputs inputs(std::int64_t n, int g, int threads = 4) {
    ResourceEstimateInputs in;
    in.n_molecules = n;
    in.n_genes = g;
    in.threads = threads;
    return in;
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
    arrow::DoubleBuilder xb, yb, zb, qb;
    arrow::StringBuilder gb;
    for (size_t i = 0; i < t.x.size(); ++i) {
        EXPECT_TRUE(xb.Append(t.x[i]).ok());
        EXPECT_TRUE(yb.Append(t.y[i]).ok());
        EXPECT_TRUE(qb.Append(t.qv[i]).ok());
        EXPECT_TRUE(gb.Append(t.gene[i]).ok());
        if (!t.z.empty()) EXPECT_TRUE(zb.Append(t.z[i]).ok());
    }
    std::shared_ptr<arrow::Array> xa, ya, za, ga, qa;
    EXPECT_TRUE(xb.Finish(&xa).ok());
    EXPECT_TRUE(yb.Finish(&ya).ok());
    EXPECT_TRUE(qb.Finish(&qa).ok());
    EXPECT_TRUE(gb.Finish(&ga).ok());
    std::vector<std::shared_ptr<arrow::Field>> fields = {
        arrow::field("x", arrow::float64()), arrow::field("y", arrow::float64())};
    std::vector<std::shared_ptr<arrow::Array>> columns = {xa, ya};
    if (!t.z.empty()) {
        EXPECT_TRUE(zb.Finish(&za).ok());
        fields.push_back(arrow::field("z", arrow::float64()));
        columns.push_back(za);
    }
    fields.push_back(arrow::field("gene", arrow::utf8()));
    columns.push_back(ga);
    fields.push_back(arrow::field("qv", arrow::float64()));
    columns.push_back(qa);
    auto schema = arrow::schema(fields);
    auto table = arrow::Table::Make(schema, columns);

    auto sink = arrow::io::FileOutputStream::Open(tmp.file(name));
    EXPECT_TRUE(sink.ok()) << sink.status().ToString();
    EXPECT_TRUE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *sink, 3).ok());
    EXPECT_TRUE((*sink)->Close().ok());
    return tmp.file(name);
}

// Value of "key = value" in the TOML parameter dump.
std::string toml_value(const std::string& toml, const std::string& key) {
    const std::string prefix = key + " = ";
    size_t pos = toml.find(prefix);
    if (pos == std::string::npos) return "";
    pos += prefix.size();
    return toml.substr(pos, toml.find('\n', pos) - pos);
}

double parse_double(const std::string& text) {
    try {
        return std::stod(text);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

// ============================================================================
// Model
// ============================================================================

TEST(EstimateModel, RssGrowsWithMolecules) {
    const double small = baysor::estimate_resources(inputs(100000, 300)).peak_rss_bytes;
    const double mid = baysor::estimate_resources(inputs(1000000, 300)).peak_rss_bytes;
    const double big = baysor::estimate_resources(inputs(10000000, 300)).peak_rss_bytes;
    EXPECT_GT(mid, small);
    EXPECT_GT(big, mid);
    // The per-molecule part dominates at scale: ~0.5 KB per molecule.
    const double per_molecule = (big - mid) / 9e6;
    EXPECT_GT(per_molecule, 400.0);
    EXPECT_LT(per_molecule, 650.0);
}

TEST(EstimateModel, RssGrowsWithGenePanelIncludingTheDenseIcaThreshold) {
    const double g300 = baysor::estimate_resources(inputs(130000, 300)).peak_rss_bytes;
    const double g2000 = baysor::estimate_resources(inputs(130000, 2000)).peak_rss_bytes;
    const double g3500 = baysor::estimate_resources(inputs(130000, 3500)).peak_rss_bytes;
    const double g18000 = baysor::estimate_resources(inputs(130000, 18000)).peak_rss_bytes;
    EXPECT_GT(g2000, g300);
    EXPECT_GT(g18000, g3500);
    // Below 3000 genes the ICA builds dense gene x gene matrices, so 2,000 genes
    // use more memory than 3,500 genes, which take the sparse path. This is the
    // measured behaviour of cpp-0.9.0 (see docs/performance/profiling.md).
    EXPECT_GT(g2000, g3500);
}

TEST(EstimateModel, CpuAndWallTime) {
    const ResourceEstimate e = baysor::estimate_resources(inputs(1000000, 400, 4));
    EXPECT_GT(e.cpu_seconds, 0.0);
    EXPECT_LE(e.wall_seconds, e.cpu_seconds);
    const double wall1 = baysor::estimate_resources(inputs(1000000, 400, 1)).wall_seconds;
    const double wall8 = baysor::estimate_resources(inputs(1000000, 400, 8)).wall_seconds;
    EXPECT_NEAR(wall1, e.cpu_seconds, 1e-9);   // one thread: wall == CPU
    EXPECT_LT(wall8, e.wall_seconds);
    // Small runs are mostly serial, large runs mostly parallel.
    const ResourceEstimate small = baysor::estimate_resources(inputs(20000, 400, 8));
    const double small_speedup = small.cpu_seconds / small.wall_seconds;
    const double large_speedup = e.cpu_seconds / e.wall_seconds;
    EXPECT_GT(large_speedup, small_speedup);
}

TEST(EstimateModel, NcvMethodSpecificCosts) {
    const auto check_fast_cost = [](std::int64_t n, int genes) {
        ResourceEstimateInputs no = inputs(n, genes, 4);
        no.ncv_colors = false;
        const ResourceEstimate without_colors = baysor::estimate_resources(no);
        const ResourceEstimate fast_colors = baysor::estimate_resources(inputs(n, genes, 4));
        const double expected_fast = 20.0 * n / 1e6
                                   + 15.0 * std::min<std::int64_t>(n, 200000) / 200000.0
                                   + 1.7 * genes / 1000.0;
        EXPECT_DOUBLE_EQ(fast_colors.peak_rss_bytes, without_colors.peak_rss_bytes);
        EXPECT_NEAR(fast_colors.cpu_seconds - without_colors.cpu_seconds, expected_fast, 1e-9);
    };
    check_fast_cost(19297, 141);
    check_fast_cost(2109028, 12690);

    constexpr std::int64_t n = 500000;
    ResourceEstimateInputs no = inputs(n, 500, 4);
    no.ncv_colors = false;
    const ResourceEstimate without_colors = baysor::estimate_resources(no);

    ResourceEstimateInputs full = inputs(n, 500, 4);
    full.ncv_full = true;
    const ResourceEstimate full_colors = baysor::estimate_resources(full);
    EXPECT_DOUBLE_EQ(full_colors.peak_rss_bytes, without_colors.peak_rss_bytes * 1.09);
    EXPECT_LT(without_colors.peak_rss_bytes, full_colors.peak_rss_bytes);
    EXPECT_NEAR(full_colors.cpu_seconds - without_colors.cpu_seconds,
                13.0 + 75.0 * n / 1e6, 1e-9);

    const ResourceEstimate fast_colors = baysor::estimate_resources(inputs(19297, 141, 4));
    const std::string fast_report = baysor::format_estimate_report(fast_colors);
    EXPECT_NE(fast_report.find("NCV colours      fast"), std::string::npos);
    EXPECT_EQ(fast_report.find("NCV colour embedding"), std::string::npos);
    const std::string full_report = baysor::format_estimate_report(full_colors);
    EXPECT_NE(full_report.find("NCV colours      full"), std::string::npos);
    EXPECT_NE(full_report.find("NCV colour embedding"), std::string::npos);
    const std::string no_report = baysor::format_estimate_report(without_colors);
    EXPECT_NE(no_report.find("NCV colours      off (--ncv-method no)"), std::string::npos);
    EXPECT_EQ(no_report.find("NCV colour embedding"), std::string::npos);

    ResourceEstimateInputs plot_in = inputs(n, 500, 4);
    plot_in.plot = true;
    EXPECT_GT(baysor::estimate_resources(plot_in).peak_rss_bytes,
              baysor::estimate_resources(inputs(n, 500, 4)).peak_rss_bytes);

    ResourceEstimateInputs three_d = inputs(n, 500, 4);
    three_d.n_dims = 3;
    EXPECT_GT(baysor::estimate_resources(three_d).peak_rss_bytes,
              baysor::estimate_resources(inputs(n, 500, 4)).peak_rss_bytes);
}

TEST(EstimateModel, EmptyDatasetStaysFinite) {
    const ResourceEstimate e = baysor::estimate_resources(ResourceEstimateInputs{});
    EXPECT_GT(e.peak_rss_bytes, 0.0);
    EXPECT_GT(e.cpu_seconds, 0.0);
    EXPECT_TRUE(std::isfinite(e.wall_seconds));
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

    EXPECT_EQ(baysor::format_duration(42), "42.0 s");
    EXPECT_EQ(baysor::format_duration(600), "10.0 min");
    EXPECT_EQ(baysor::format_duration(7200), "2.00 h");
}

TEST(EstimateFormatting, ReportAndSummaryMentionThePredictions) {
    const ResourceEstimate e = baysor::estimate_resources(inputs(2000000, 400, 8));
    const std::string summary = baysor::format_estimate_summary(e);
    EXPECT_NE(summary.find("Resource estimate"), std::string::npos);
    EXPECT_NE(summary.find("peak RSS"), std::string::npos);
    EXPECT_NE(summary.find("2,000,000 molecules"), std::string::npos);
    EXPECT_NE(summary.find("8 threads"), std::string::npos);

    const std::string report = baysor::format_estimate_report(e);
    EXPECT_NE(report.find("Predicted peak RSS"), std::string::npos);
    EXPECT_NE(report.find("Predicted CPU time"), std::string::npos);
    EXPECT_NE(report.find("Predicted wall time"), std::string::npos);
    EXPECT_NE(report.find("Verdict"), std::string::npos);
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
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_memory_max("8589934592\n"), 8589934592.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_memory_max("max\n"), -1.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_memory_max(""), -2.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_memory_max("banana"), -2.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_memory_current("2147483648\n"), 2147483648.0);
    EXPECT_DOUBLE_EQ(baysor::parse_cgroup_memory_current(""), -1.0);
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
    EXPECT_EQ(summary.n_rows, static_cast<std::int64_t>(t.x.size()));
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
    EXPECT_EQ(summary.n_rows, static_cast<std::int64_t>(t.x.size()));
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
                     std::runtime_error, "no molecules");
}

// ============================================================================
// CLI: --dry-run and --crop auto
// ============================================================================

#if !defined(BAYSOR_CLI_PATH) || defined(_WIN32)

TEST(CliEstimateCrop, SubprocessTestsNeedPosixAndCliPath) {
    GTEST_SKIP() << "CLI tests need BAYSOR_CLI_PATH and a POSIX shell";
}

#else

using baysor_test::cli::run_cli;

TEST(CliDryRun, PrintsTheEstimateAndDoesNotWriteOutput) {
    TempDir tmp("cli_dry_run");
    Table t = make_two_region_table(2000, 2000, 20.0, 200.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    const std::string out_dir = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + path + "' -m 5 -s 5 -o '" + out_dir + "' --dry-run");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_NE(r.out.find("Dry run"), std::string::npos);
    EXPECT_NE(r.out.find("Predicted peak RSS"), std::string::npos);
    EXPECT_NE(r.out.find("NCV colours      fast"), std::string::npos);
    EXPECT_NE(r.out.find("4,000"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(out_dir)) << "a dry run must not create the output directory";
}

TEST(CliDryRun, RejectsInvalidCropSpec) {
    TempDir tmp("cli_bad_crop");
    Table t = make_two_region_table(100, 100, 10.0, 50.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    const auto r = run_cli(tmp, "run '" + path + "' -m 3 -s 5 --crop dense --dry-run");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE((r.out + r.err).find("Invalid --crop value"), std::string::npos);
}

TEST(CliDryRun, RejectsAMemoryLimitBelowAChunkStageBase) {
    TempDir tmp("cli_too_small_limit");
    Table t = make_two_region_table(100, 100, 10.0, 50.0, 4);
    const std::string path = write_table_csv(tmp, "molecules.csv", t);
    const std::string out_dir = tmp.file("out");
    for (const std::string dry : {" --dry-run", ""}) {
        const auto r = run_cli(tmp, "run '" + path + "' -m 3 -s 5 -o '" + out_dir +
                                    "' --memory-limit 400M" + dry);
        EXPECT_NE(r.exit_code, 0) << dry;
        EXPECT_NE((r.out + r.err).find("smallest workable limit"), std::string::npos) << dry;
        EXPECT_NE((r.out + r.err).find("NCV calibration"), std::string::npos) << dry;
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
    EXPECT_NE(r.out.find("Resource estimate"), std::string::npos);

    const std::string dump = baysor_test::read_text_file(out_dir + "/segmentation_params.dump.toml");
    ASSERT_FALSE(dump.empty());
    const double x_min = parse_double(toml_value(dump, "x_min"));
    const double x_max = parse_double(toml_value(dump, "x_max"));
    const double y_min = parse_double(toml_value(dump, "y_min"));
    const double y_max = parse_double(toml_value(dump, "y_max"));
    ASSERT_TRUE(std::isfinite(x_min) && std::isfinite(x_max));
    ASSERT_TRUE(std::isfinite(y_min) && std::isfinite(y_max));
    EXPECT_LT(x_min, x_max);
    EXPECT_LT(y_min, y_max);
    EXPECT_LE(x_max, 25.0);   // the dense corner
    EXPECT_LE(y_max, 25.0);

    // Re-running reproduces the same window (deterministic, and the dump is
    // enough to reproduce it with explicit --x-min/... instead of --crop).
    const std::string out_dir2 = tmp.file("out2");
    const auto r2 = run_cli(tmp, "run '" + path + "' -m 5 -s 4 "
                                 "--x-min " + toml_value(dump, "x_min") +
                                 " --x-max " + toml_value(dump, "x_max") +
                                 " --y-min " + toml_value(dump, "y_min") +
                                 " --y-max " + toml_value(dump, "y_max") +
                                 " --skip-ncv-color -o '" + out_dir2 + "'");
    ASSERT_EQ(r2.exit_code, 0) << r2.out << r2.err;
    const std::string dump2 = baysor_test::read_text_file(out_dir2 + "/segmentation_params.dump.toml");
    EXPECT_EQ(toml_value(dump2, "x_min"), toml_value(dump, "x_min"));
    EXPECT_EQ(toml_value(dump2, "x_max"), toml_value(dump, "x_max"));
    EXPECT_EQ(toml_value(dump2, "y_min"), toml_value(dump, "y_min"));
    EXPECT_EQ(toml_value(dump2, "y_max"), toml_value(dump, "y_max"));
    // The number of molecules is logged and close to the explicit-bounds run.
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

#endif  // CLI tests

}  // namespace
