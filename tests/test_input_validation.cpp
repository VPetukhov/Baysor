// Tests for input row validation in src/data_loading/data.cpp:
// null / non-finite / unparsable values, empty gene names, the bad-row
// threshold and the --ignore-input-errors override.

#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>

#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"

#include <cmath>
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
auto arr_i64(const std::vector<int64_t>& v) { return build<arrow::Int64Builder>(v); }
auto arr_str(const std::vector<std::string>& v) { return build<arrow::StringBuilder>(v); }
auto arr_str_nulls(const std::vector<std::optional<std::string>>& v) {
    return build<arrow::StringBuilder>(v);
}

using Columns = std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>;

std::string write_parquet(const TempDir& dir, const std::string& name, const Columns& columns,
                          int64_t row_group_size = 3) {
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
                                             row_group_size);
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

// ---------------------------------------------------------------------------
// Optional columns read automatically when present (issue #189)
//
// `transcript_id`, `cluster`, `confidence` and `nuclei_probs` are all-or-
// nothing: one text value makes Baysor ignore the whole column, as if it were
// absent. The decision covers every input row, including rows outside the crop
// and rows dropped by filters, so a crop never changes whether a column is
// used. The quality column is read only when --min-qv is on and keeps the old
// behaviour there.
// ---------------------------------------------------------------------------

namespace {

const char* const kOptionalColumns[] = {"transcript_id", "cluster", "confidence", "nuclei_probs"};

void expect_ignored_column_log(const std::string& log, const std::string& name) {
    const std::string expected = name == "transcript_id"
        ? "Column 'transcript_id' holds non-numeric values; it is not used as molecule ids."
        : "Column '" + name + "' holds non-numeric values; it is ignored.";
    EXPECT_NE(log.find(expected), std::string::npos) << name << ": " << log;
}

/// None of the optional per-molecule vectors was populated.
void expect_optional_columns_absent(const baysor::MoleculeData& data, const std::string& name) {
    EXPECT_TRUE(data.source_transcript_id.empty()) << name;
    EXPECT_TRUE(data.cluster.empty()) << name;
    EXPECT_TRUE(data.confidence.empty()) << name;
    EXPECT_TRUE(data.nuclei_probs.empty()) << name;
}

}  // namespace

TEST(InputValidation, CsvTextOptionalColumnsAreIgnored) {
    TempDir dir("input_val");
    const auto plain = dir.write("plain.csv", "x,y,z,gene\n1,1,0,A\n2,2,0,A\n3,3,1,B\n");
    const auto baseline = baysor::load_molecules(plain, baysor::MoleculeInputOptions{});

    const std::vector<std::string> text = {"ENST000001", "B cell", "low", "yes"};
    for (size_t c = 0; c < 4; ++c) {
        const std::string name = kOptionalColumns[c];
        const auto path = dir.write("text_" + name + ".csv",
            "x,y,z,gene," + name + "\n"
            "1,1,0,A," + text[c] + "\n"
            "2,2,0,A," + text[c] + "\n"
            "3,3,1,B," + text[c] + "\n");
        auto sink = std::make_shared<CapturingSink>();
        LoggerGuard guard(sink);
        const auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
        const std::string log = sink->data();

        // The run is exactly the one without the column.
        EXPECT_EQ(data.x, baseline.x) << name;
        EXPECT_EQ(data.y, baseline.y) << name;
        EXPECT_EQ(data.z, baseline.z) << name;
        EXPECT_EQ(data.gene, baseline.gene) << name;
        EXPECT_EQ(data.gene_names, baseline.gene_names) << name;
        expect_optional_columns_absent(data, name);
        expect_ignored_column_log(log, name);
        // An ignored column is not validated either.
        EXPECT_EQ(log.find("Input problems"), std::string::npos) << name << ": " << log;
    }
}

TEST(InputValidation, CsvTextOptionalColumnsIgnoredFromLateRowsOutsideCrop) {
    TempDir dir("input_val");
    const std::string pad(65, 'x');
    std::ofstream f(dir.file("late.csv"));
    f << "x,y,gene,transcript_id,cluster,confidence,nuclei_probs,pad\n";
    f << "1,1,A,1,1,0.9,0.5," << pad << "\n";
    f << "2,2,A,2,1,0.9,0.5," << pad << "\n";
    // Far outside the crop and numeric: this fills the first blocks.
    for (int i = 0; i < 130000; ++i) {
        f << "999,999,A," << i + 3 << ",1,0.9,0.5," << pad << "\n";
    }
    // Text only in the last rows, all outside the crop and past the first block.
    // "12ab" starts with a number: a complete parse is required to use it.
    f << "999,999,A,ENST1,1,0.9,0.5," << pad << "\n";
    f << "999,999,A,3,B cell,0.9,0.5," << pad << "\n";
    f << "999,999,A,4,1,12ab,0.5," << pad << "\n";
    f << "999,999,A,5,1,0.9,yes," << pad << "\n";
    f.close();

    baysor::MoleculeInputOptions opts;
    opts.x_max = 10;
    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    const auto data = baysor::load_molecules(dir.file("late.csv"), opts);
    const std::string log = sink->data();

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_EQ(data.x, (std::vector<double>{1, 2}));
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"A"}));
    expect_optional_columns_absent(data, "late csv");
    for (const char* name : kOptionalColumns) expect_ignored_column_log(log, name);
}

TEST(InputValidation, ParquetNumericOptionalColumnsStayUsed) {
    TempDir dir("input_val");
    auto path = write_parquet(dir, "numeric.parquet",
                              {{"x", arr_f64({1, 2, 3, 4})},
                               {"y", arr_f64({1, 1, 2, 2})},
                               {"gene", arr_str({"A", "A", "B", "B"})},
                               {"transcript_id", arr_i64({100, 101, 102, 103})},
                               {"cluster", arr_i64({1, 1, 2, 2})},
                               {"confidence", arr_f64_nulls({0.9, std::nullopt, 0.7, 0.8})},
                               {"nuclei_probs", arr_f64({0.5, 0.5, 0.6, 0.6})}});
    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    const auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
    const std::string log = sink->data();

    EXPECT_EQ(data.source_transcript_id, (std::vector<std::uint64_t>{100, 101, 102, 103}));
    EXPECT_EQ(data.cluster, (std::vector<int>{1, 1, 2, 2}));
    ASSERT_EQ(data.confidence.size(), 4u);
    EXPECT_DOUBLE_EQ(data.confidence[0], 0.9);
    EXPECT_TRUE(std::isnan(data.confidence[1]));
    EXPECT_DOUBLE_EQ(data.nuclei_probs[3], 0.6);
    // Nulls keep the old soft warning; the column is still used.
    EXPECT_NE(log.find("confidence: 1 null (row 2)"), std::string::npos) << log;
}

TEST(InputValidation, ParquetTextOptionalColumnsIgnoredFromLateRowGroupOutsideCrop) {
    TempDir dir("input_val");
    const std::vector<double> xs = {1, 2, 3, 4, 5, 999};
    const std::vector<std::string> genes = {"A", "A", "A", "B", "B", "B"};
    const std::vector<std::string> texts = {"ENST1", "B cell", "12ab", "yes"};
    for (size_t c = 0; c < 4; ++c) {
        const std::string name = kOptionalColumns[c];
        const std::vector<std::string> values = {"1", "2", "3", "4", "5", texts[c]};
        const auto path = write_parquet(dir, "late_" + name + ".parquet",
                                        {{"x", arr_f64(xs)},
                                         {"y", arr_f64({1, 1, 1, 1, 1, 999})},
                                         {"gene", arr_str(genes)},
                                         {name, arr_str(values)}},
                                        /*row_group_size=*/3);
        baysor::MoleculeInputOptions opts;
        opts.x_max = 10;
        auto sink = std::make_shared<CapturingSink>();
        LoggerGuard guard(sink);
        const auto data = baysor::load_molecules(path, opts);
        const std::string log = sink->data();

        EXPECT_EQ(data.n_molecules(), 5) << name;
        EXPECT_EQ(data.x, (std::vector<double>{1, 2, 3, 4, 5})) << name;
        expect_optional_columns_absent(data, name);
        expect_ignored_column_log(log, name);
        EXPECT_EQ(log.find("Input problems"), std::string::npos) << name << ": " << log;
    }
}

TEST(InputValidation, PartiallyParsableOptionalValuesAreText) {
    TempDir dir("input_val");
    for (size_t c = 0; c < 4; ++c) {
        const std::string name = kOptionalColumns[c];
        // "12ab" starts with digits: stoll would accept 12, a complete numeric
        // parse does not.
        const auto csv = dir.write("partial_" + name + ".csv",
            "x,y,gene," + name + "\n1,1,A,12ab\n2,2,A,3\n");
        auto sink = std::make_shared<CapturingSink>();
        LoggerGuard guard(sink);
        const auto csv_data = baysor::load_molecules(csv, baysor::MoleculeInputOptions{});
        EXPECT_EQ(csv_data.n_molecules(), 2) << name;
        expect_optional_columns_absent(csv_data, name);
        expect_ignored_column_log(sink->data(), name);
    }
    for (size_t c = 0; c < 4; ++c) {
        const std::string name = kOptionalColumns[c];
        const auto path = write_parquet(dir, "partial_" + name + ".parquet",
                                        {{"x", arr_f64({1, 2})},
                                         {"y", arr_f64({1, 2})},
                                         {"gene", arr_str({"A", "A"})},
                                         {name, arr_str({"12ab", "3"})}});
        auto sink = std::make_shared<CapturingSink>();
        LoggerGuard guard(sink);
        const auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
        EXPECT_EQ(data.n_molecules(), 2) << name;
        expect_optional_columns_absent(data, name);
        expect_ignored_column_log(sink->data(), name);
    }
}

TEST(InputValidation, TextQvColumnNotReadWhenQualityFilterIsOff) {
    TempDir dir("input_val");
    // Parquet used to parse the qv column even without --min-qv.
    const auto path = write_parquet(dir, "qv_text.parquet",
                                    {{"x", arr_f64({1, 2, 3})},
                                     {"y", arr_f64({1, 1, 1})},
                                     {"gene", arr_str({"A", "A", "A"})},
                                     {"qv", arr_str({"bad", "good", "worse"})}});
    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    const auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
    EXPECT_EQ(data.n_molecules(), 3);
    EXPECT_EQ(data.x, (std::vector<double>{1, 2, 3}));
    EXPECT_EQ(sink->data().find("Input problems"), std::string::npos) << sink->data();

    // CSV already behaved so.
    const auto csv = dir.write("qv_text.csv", "x,y,gene,qv\n1,1,A,bad\n2,2,A,good\n3,3,A,worse\n");
    const auto csv_data = baysor::load_molecules(csv, baysor::MoleculeInputOptions{});
    EXPECT_EQ(csv_data.x, data.x);
}

TEST(InputValidation, TextQvWithQualityFilterIsInputProblemInBothFormats) {
    TempDir dir("input_val");
    baysor::MoleculeInputOptions opts;
    opts.min_qv = 20;
    const auto csv = dir.write("qv_filter.csv", "x,y,gene,qv\n1,1,A,bad\n2,2,A,worse\n");
    const auto parquet = write_parquet(dir, "qv_filter.parquet",
                                       {{"x", arr_f64({1, 2})},
                                        {"y", arr_f64({1, 2})},
                                        {"gene", arr_str({"A", "A"})},
                                        {"qv", arr_str({"bad", "worse"})}});
    std::string csv_message, parquet_message;
    try {
        baysor::load_molecules(csv, opts);
        FAIL() << "expected InputValidationError for the CSV input";
    } catch (const baysor::InputValidationError& e) {
        csv_message = e.what();
    }
    try {
        baysor::load_molecules(parquet, opts);
        FAIL() << "expected InputValidationError for the Parquet input";
    } catch (const baysor::InputValidationError& e) {
        parquet_message = e.what();
    }
    EXPECT_NE(csv_message.find("All 2 input rows are invalid (problems: qv: 2 unparsable"),
              std::string::npos) << csv_message;
    EXPECT_EQ(parquet_message, csv_message);
}

TEST(InputValidation, BinaryGeneAndIntegerPriorColumnsReadAsText) {
    // pandas writes text as `binary` and cell ids as integers: both load as
    // the same names as `string` columns.
    TempDir dir("input_val");
    arrow::BinaryBuilder binary;
    for (const char* g : {"GeneB", "GeneA", "GeneB", "GeneC"}) EXPECT_TRUE(binary.Append(g).ok());
    const Columns common = {{"x", arr_f64({1, 2, 3, 4})}, {"y", arr_f64({1, 2, 3, 4})}};
    auto with = [&](std::shared_ptr<arrow::Array> gene, std::shared_ptr<arrow::Array> cell) {
        Columns columns = common;
        columns.push_back({"gene", std::move(gene)});
        columns.push_back({"cell", std::move(cell)});
        return columns;
    };
    const auto text = write_parquet(dir, "text.parquet",
                                    with(arr_str({"GeneB", "GeneA", "GeneB", "GeneC"}),
                                         arr_str({"0", "7", "7", "-12"})));
    const auto typed = write_parquet(dir, "typed.parquet",
                                     with(finish(binary), arr_i64({0, 7, 7, -12})));
    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Column;
    prior.column_name = "cell";
    prior.unassigned_label = "0";
    prior.min_molecules_per_segment = 1;
    const auto a = baysor::load_molecules(text, baysor::MoleculeInputOptions{}, prior);
    const auto b = baysor::load_molecules(typed, baysor::MoleculeInputOptions{}, prior);
    EXPECT_EQ(b.gene_names, (std::vector<std::string>{"GeneA", "GeneB", "GeneC"}));
    EXPECT_EQ(b.gene_names, a.gene_names);
    EXPECT_EQ(b.gene, a.gene);
    EXPECT_EQ(b.prior_segmentation, (std::vector<int>{0, 2, 2, 1}));
    EXPECT_EQ(b.prior_segmentation, a.prior_segmentation);
    EXPECT_EQ(b.x, a.x);
}

TEST(InputValidation, TsvIsTabSeparated) {
    // A .tsv input is read with tabs, by the loader and by the scan (dry run,
    // crop, tissue pieces, chunk store), and gives what its CSV spelling gives.
    TempDir dir("input_val");
    std::string csv = "x,y,gene,cell\n", tsv = "x\ty\tgene\tcell\n";
    for (int i = 0; i < 12; ++i) {
        const std::string row[] = {std::to_string(i), std::to_string(i % 5) + ".5",
                                   i % 3 ? "GeneA" : "GeneB", std::to_string(i % 4)};
        csv += row[0] + "," + row[1] + "," + row[2] + "," + row[3] + "\n";
        tsv += row[0] + "\t" + row[1] + "\t" + row[2] + "\t" + row[3] + "\n";
    }
    const auto csv_path = dir.write("mols.csv", csv);
    const auto tsv_path = dir.write("mols.tsv", tsv);
    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Column;
    prior.column_name = "cell";
    const auto a = baysor::load_molecules(csv_path, baysor::MoleculeInputOptions{}, prior);
    const auto b = baysor::load_molecules(tsv_path, baysor::MoleculeInputOptions{}, prior);
    EXPECT_EQ(b.n_molecules(), 12);
    EXPECT_EQ(b.x, a.x);
    EXPECT_EQ(b.y, a.y);
    EXPECT_EQ(b.gene_names, a.gene_names);
    EXPECT_EQ(b.gene, a.gene);
    EXPECT_EQ(b.prior_segmentation, a.prior_segmentation);

    const auto peeked = baysor::peek_table_columns(tsv_path);
    ASSERT_EQ(peeked.size(), 4u);
    EXPECT_EQ(peeked[2].name, "gene");
    const auto summary = baysor::summarize_dataset(tsv_path, baysor::MoleculeInputOptions{});
    EXPECT_EQ(summary.n_rows, 12);
    EXPECT_EQ(summary.n_molecules, 12);
    EXPECT_EQ(summary.n_genes, 2);
}
