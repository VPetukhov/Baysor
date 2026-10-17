// Tests for input row validation in src/data_loading/data.cpp:
// null / non-finite / unparsable values, empty gene names, the bad-row
// threshold and the --ignore-input-errors override.

#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>

#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"

#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "test_cov_helpers.h"

namespace {

namespace fs = std::filesystem;
using baysor_test::CapturingSink;
using baysor_test::LoggerGuard;
using baysor_test::TempDir;

// ---------------------------------------------------------------------------
// Small Arrow helpers
// ---------------------------------------------------------------------------

template <class T> struct is_optional : std::false_type {};
template <class T> struct is_optional<std::optional<T>> : std::true_type {};

template <class Builder>
std::shared_ptr<arrow::Array> finish(Builder& b) {
    std::shared_ptr<arrow::Array> out;
    EXPECT_TRUE(b.Finish(&out).ok());
    return out;
}

template <class Builder, class T>
std::shared_ptr<arrow::Array> build(const std::vector<T>& values) {
    Builder b;
    for (const auto& v : values) {
        if constexpr (is_optional<T>::value) EXPECT_TRUE((v ? b.Append(*v) : b.AppendNull()).ok());
        else EXPECT_TRUE(b.Append(v).ok());
    }
    return finish(b);
}

auto arr_f64(const std::vector<double>& v) { return build<arrow::DoubleBuilder>(v); }
auto arr_f64_nulls(const std::vector<std::optional<double>>& v) { return build<arrow::DoubleBuilder>(v); }
auto arr_str(const std::vector<std::string>& v) { return build<arrow::StringBuilder>(v); }
auto arr_str_nulls(const std::vector<std::optional<std::string>>& v) {
    return build<arrow::StringBuilder>(v);
}

using Columns = std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>;

std::string write_parquet(const TempDir& dir, const std::string& name, const Columns& columns) {
    const std::string path = dir.file(name);
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto& [col, arr] : columns) {
        fields.push_back(arrow::field(col, arr->type()));
        arrays.push_back(arr);
    }
    auto table = arrow::Table::Make(arrow::schema(fields), arrays);
    auto sink = arrow::io::FileOutputStream::Open(path).ValueOrDie();
    auto status = parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink,
                                             /*row_group_size=*/3);
    EXPECT_TRUE(status.ok()) << status.ToString();
    EXPECT_TRUE(sink->Close().ok());
    return path;
}

/// CSV with `n_good` valid rows plus one row with a bad `x` value.
std::string write_csv_with_bad_x(const TempDir& dir, const std::string& name, int n_good,
                                 int n_bad, const std::string& bad_value) {
    std::string csv = "x,y,gene\n";
    for (int i = 0; i < n_good; ++i) {
        csv += std::to_string(i) + "," + std::to_string(i) + ",G1\n";
    }
    for (int i = 0; i < n_bad; ++i) {
        csv += bad_value + "," + std::to_string(i) + ",G1\n";
    }
    return dir.write(name, csv);
}

}  // namespace

// ---------------------------------------------------------------------------
// CSV validation
// ---------------------------------------------------------------------------

TEST(InputValidation, CsvFewBadRowsDroppedWithWarning) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "few.csv", /*n_good=*/20, /*n_bad=*/1, "");

    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
    const std::string log = sink->data();

    EXPECT_EQ(data.n_molecules(), 20);
    EXPECT_NE(log.find("Dropped 1 invalid rows out of 21"), std::string::npos) << log;
    EXPECT_NE(log.find("x: 1 null (row 21)"), std::string::npos) << log;
}

TEST(InputValidation, CsvManyBadRowsStopWithOverrideHint) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "many.csv", /*n_good=*/2, /*n_bad=*/11, "");

    EXPECT_THROW_MSG(baysor::load_molecules(path, baysor::MoleculeInputOptions{}),
                     baysor::InputValidationError, "--ignore-input-errors");
    // The threshold is part of the message.
    try {
        baysor::load_molecules(path, baysor::MoleculeInputOptions{});
        FAIL() << "expected InputValidationError";
    } catch (const baysor::InputValidationError& e) {
        EXPECT_NE(std::string(e.what()).find("x: 11 null"), std::string::npos) << e.what();
    }
}

TEST(InputValidation, IgnoreFlagContinuesAndDrops) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "flag.csv", /*n_good=*/2, /*n_bad=*/11, "");

    baysor::MoleculeInputOptions opts;
    opts.ignore_input_errors = true;

    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(path, opts);

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_NE(sink->data().find("Dropped 11 invalid rows out of 13"), std::string::npos)
        << sink->data();
}

TEST(InputValidation, CsvUnparsableValueDropped) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "unparsable.csv", /*n_good=*/5, /*n_bad=*/1, "abc");

    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 5);
    EXPECT_NE(sink->data().find("x: 1 unparsable"), std::string::npos) << sink->data();
}

TEST(InputValidation, EmptyGeneDropped) {
    TempDir dir("input_val");
    const auto path = dir.write("empty_gene.csv",
        "x,y,gene\n"
        "1,1,G1\n"
        "2,2,\n"
        "3,3,G2\n");

    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"G1", "G2"}));
    EXPECT_NE(sink->data().find("gene: 1 empty (row 2)"), std::string::npos) << sink->data();
}

TEST(InputValidation, ValidInputProducesNoWarning) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "valid.csv", /*n_good=*/5, /*n_bad=*/0, "");

    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 5);
    EXPECT_EQ(sink->data().find("Dropped"), std::string::npos) << sink->data();
    EXPECT_EQ(sink->data().find("Input problems"), std::string::npos) << sink->data();
}

TEST(InputValidation, AllBadRowsStopEvenWithFlag) {
    TempDir dir("input_val");
    const auto path = dir.write("allbad.csv",
        "x,y,gene\n"
        ",1,G1\n"
        ",2,G2\n"
        ",3,G1\n");

    EXPECT_THROW_MSG(baysor::load_molecules(path, baysor::MoleculeInputOptions{}),
                     baysor::InputValidationError, "All 3 input rows are invalid");

    // The override cannot help when no valid row would remain.
    baysor::MoleculeInputOptions opts;
    opts.ignore_input_errors = true;
    EXPECT_THROW_MSG(baysor::load_molecules(path, opts),
                     baysor::InputValidationError, "Nothing to segment");
}

TEST(InputValidation, EmptyTableStops) {
    TempDir dir("input_val");
    const auto path = dir.write("empty.csv", "x,y,gene\n");
    EXPECT_THROW_MSG(baysor::load_molecules(path, baysor::MoleculeInputOptions{}),
                     baysor::InputValidationError, "no data rows");
}

TEST(InputValidation, CsvNullConfidenceReportedButKept) {
    TempDir dir("input_val");
    const auto path = dir.write("conf.csv",
        "x,y,gene,confidence\n"
        "1,1,G1,0.9\n"
        "2,2,G1,\n"
        "3,3,G2,0.8\n");

    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    // Confidence is recomputed internally, so a missing value is reported but
    // the molecule is kept.
    EXPECT_EQ(data.n_molecules(), 3);
    EXPECT_NE(sink->data().find("confidence: 1 null (row 2)"), std::string::npos) << sink->data();
    EXPECT_NE(sink->data().find("rows kept"), std::string::npos) << sink->data();
}

// ---------------------------------------------------------------------------
// Parquet validation
// ---------------------------------------------------------------------------

TEST(InputValidation, ParquetNullCoordinateDropped) {
    TempDir dir("input_val");
    auto x = arr_f64_nulls({1.0, std::nullopt, 3.0});
    auto y = arr_f64({1, 2, 3});
    auto gene = arr_str({"A", "B", "A"});
    const auto path = write_parquet(dir, "null_x.parquet", {{"x", x}, {"y", y}, {"gene", gene}});

    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_NE(sink->data().find("x: 1 null (row 2)"), std::string::npos) << sink->data();
}

TEST(InputValidation, ParquetNullGeneDropped) {
    TempDir dir("input_val");
    auto x = arr_f64({1, 2, 3});
    auto y = arr_f64({1, 2, 3});
    auto gene = arr_str_nulls({"A", std::nullopt, "B"});
    const auto path = write_parquet(dir, "null_gene.parquet", {{"x", x}, {"y", y}, {"gene", gene}});

    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"A", "B"}));
    EXPECT_NE(sink->data().find("gene: 1 null (row 2)"), std::string::npos) << sink->data();
}

TEST(InputValidation, ParquetManyBadRowsStop) {
    TempDir dir("input_val");
    std::vector<std::optional<double>> xs;
    for (int i = 0; i < 2; ++i) xs.push_back(static_cast<double>(i));
    for (int i = 0; i < 11; ++i) xs.push_back(std::nullopt);
    auto x = arr_f64_nulls(xs);
    auto y = arr_f64(std::vector<double>(xs.size(), 1.0));
    auto gene = arr_str(std::vector<std::string>(xs.size(), "A"));
    const auto path = write_parquet(dir, "many.parquet", {{"x", x}, {"y", y}, {"gene", gene}});

    EXPECT_THROW_MSG(baysor::load_molecules(path, baysor::MoleculeInputOptions{}),
                     baysor::InputValidationError, "--ignore-input-errors");
}

TEST(InputValidation, ParquetPriorColumnNullsKeptAsUnassigned) {
    TempDir dir("input_val");
    auto x = arr_f64({1, 2, 3, 4});
    auto y = arr_f64({1, 1, 2, 2});
    auto gene = arr_str({"A", "A", "B", "B"});
    auto cell = arr_str_nulls({"c1", std::nullopt, "c2", "c2"});
    const auto path = write_parquet(dir, "prior_null.parquet",
                                    {{"x", x}, {"y", y}, {"gene", gene}, {"cell_id", cell}});

    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Column;
    prior.column_name = "cell_id";
    prior.unassigned_label = "";
    prior.min_molecules_per_segment = 1;

    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{}, prior);

    // The null label is a soft problem: reported, but the molecule is kept and
    // treated as unassigned.
    EXPECT_EQ(data.n_molecules(), 4);
    ASSERT_EQ(data.prior_segmentation.size(), 4u);
    EXPECT_EQ(data.prior_segmentation[1], 0);
    EXPECT_NE(sink->data().find("cell_id: 1 null (row 2)"), std::string::npos) << sink->data();
    EXPECT_NE(sink->data().find("Input problems (rows kept)"), std::string::npos) << sink->data();
}
