// Tests for src/data_loading/{data,prior_segmentation}.cpp: column readers,
// CSV/Parquet loaders and the prior-segmentation loaders.

#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <tiffio.h>
#include <zlib.h>

#include "baysor/data_loading/data.h"
#include "baysor/data_loading/dataset_checks.h"
#include "baysor/utils/general.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/utils/options.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "test_arrow_helpers.h"
#include "test_image_helpers.h"
#include "test_cov_helpers.h"
#include "test_prior_helpers.h"

namespace {

namespace fs = std::filesystem;

using baysor_test::TempDir;
using namespace baysor_test::arrow_test;

// ---------------------------------------------------------------------------
// TIFF writers
// ---------------------------------------------------------------------------

// Overwrite the compressed image data (everything between the 8-byte header
// and the IFD, which libtiff appends after the data) with 0xFF so that the
// directory still parses but every scanline decode fails.
void corrupt_tiff_pixel_data(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    ASSERT_TRUE(in.good());
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    in.close();
    ASSERT_GE(bytes.size(), 16u);
    std::uint32_t ifd_offset = 0;
    std::memcpy(&ifd_offset, bytes.data() + 4, 4); // little-endian TIFF header
    ASSERT_GT(ifd_offset, 8u);
    ASSERT_LT(ifd_offset, bytes.size());
    for (std::size_t i = 8; i < ifd_offset; ++i) bytes[i] = static_cast<char>(0xFF);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.good());
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

template <class T>
std::string write_tiff_mask(const TempDir& dir, const std::string& name,
                            const std::vector<T>& pixels, uint32_t w, uint32_t h) {
    return baysor_test::write_tiff_mask(dir.path / name, pixels, w, h);
}


// ============================================================================
// src/data_loading/data.cpp — column readers
// ============================================================================

TEST(Readers, ArrowErrorOnMissingFile) {
    TempDir dir("cov1_data");
    EXPECT_THROW_MSG(baysor_test::read_double_column(dir.file("does_not_exist.csv"), "x"),
                     std::runtime_error, "Arrow error:");
    EXPECT_THROW_MSG(baysor_test::read_string_column(dir.file("does_not_exist.parquet"), "gene"),
                     std::runtime_error, "Arrow error:");
}

TEST(Readers, UnsupportedFileFormat) {
    TempDir dir("cov1_data");
    const auto path = dir.write("data.txt", "x,y\n1,2\n");
    EXPECT_THROW_MSG(baysor_test::read_double_column(path, "x"),
                     std::runtime_error, "Unsupported file format: .txt");
}

TEST(Readers, ParquetAndPqExtensions) {
    TempDir dir("cov1_data");
    auto x = arr_f64({1.5, 2.5, 3.5});
    auto y = arr_f64({4.0, 5.0, 6.0});
    auto p1 = write_parquet(dir, "a.parquet", {{"x", x}, {"y", y}});
    auto p2 = write_parquet(dir, "b.pq", {{"x", x}, {"y", y}});

    for (const auto& p : {p1, p2}) {
        auto vals = baysor_test::read_double_column(p, "x");
        ASSERT_EQ(vals.size(), 3u);
        EXPECT_DOUBLE_EQ(vals[0], 1.5);
        EXPECT_DOUBLE_EQ(vals[2], 3.5);
    }
}

TEST(Readers, CsvPeekAndSampleBeyondTheFirstBlock) {
    // The probes read the first block (1 MiB) into memory: a row cut at the
    // block end belongs to the next block, as for a reader over the file.
    TempDir dir("cov1_data");
    std::string csv = "x,y,gene,cell\n";
    for (int i = 0; csv.size() < (3u << 19); ++i) {
        csv += std::to_string(i) + "," + std::to_string(i) + ".5,G" + std::to_string(i % 7) + "," +
               std::to_string(i % 11) + "\n";
    }
    const auto path = dir.write("big.csv", csv);
    const auto cols = baysor::peek_table_columns(path);
    ASSERT_EQ(cols.size(), 4u);
    EXPECT_EQ(cols[0].kind, baysor::ColumnKind::Integer);
    EXPECT_EQ(cols[1].kind, baysor::ColumnKind::Float);
    EXPECT_EQ(cols[2].kind, baysor::ColumnKind::String);
    EXPECT_EQ(cols[3].kind, baysor::ColumnKind::Integer);
    EXPECT_FALSE(baysor::column_sample_has_fraction(path, "x"));
    EXPECT_TRUE(baysor::column_sample_has_fraction(path, "y"));
}

TEST(Readers, MissingColumnMessage) {
    TempDir dir("cov1_data");
    const auto path = dir.write("d.csv", "x,y\n1,2\n");
    EXPECT_THROW_MSG(baysor_test::read_double_column(path, "gene"), std::runtime_error,
                     "Column 'gene' not found in the data. Available columns");
}

TEST(Readers, DoubleColumnNumericTypes) {
    TempDir dir("cov1_data");
    auto xf = arr_f32({1.5f, 2.5f});
    auto x32 = arr_i32({7, -3});
    auto x16 = arr_i16({5, 6});
    auto x8 = arr_u8({9, 10});
    auto x64 = arr_i64({11, 12});
    auto path = write_parquet(dir, "types.parquet",
                              {{"xf", xf}, {"x32", x32}, {"x16", x16}, {"x8", x8}, {"x64", x64}});

    const std::pair<const char*, std::vector<double>> expected[] = {
        {"xf", {1.5, 2.5}}, {"x32", {7.0, -3.0}}, {"x16", {5.0, 6.0}}, {"x8", {9.0, 10.0}}, {"x64", {11.0, 12.0}},
    };
    for (const auto& [col, values] : expected) EXPECT_EQ(baysor_test::read_double_column(path, col), values) << col;
}

TEST(Readers, DoubleColumnCastFailureThrows) {
    TempDir dir("cov1_data");
    auto lists = arr_list_i32({{1, 2}, {3}});
    auto xs = arr_f64({1.0, 2.0});
    auto path = write_parquet(dir, "lists.parquet", {{"bad", lists}, {"x", xs}});
    EXPECT_THROW_MSG(baysor_test::read_double_column(path, "bad"),
                     std::runtime_error, "Cannot convert column 'bad' to double");
}

TEST(Readers, StringColumnTypes) {
    TempDir dir("cov1_data");
    auto plain = arr_str({"a", "b"});
    auto large = arr_lstr({"big1", "big2"});
    auto d8 = arr_dict(arr_str({"G1", "G2"}), {0, 1});
    auto d16 = arr_dict<arrow::Int16Builder>(arr_str({"G1", "G2"}), {1, 0});
    auto d32 = arr_dict<arrow::Int32Builder>(arr_str({"G1", "G2"}), {0, 0});
    auto d64 = arr_dict<arrow::Int64Builder>(arr_str({"G1", "G2"}), {1, 1});
    auto num = arr_i64({101, 202});

    auto path = write_parquet(dir, "strings.parquet",
                              {{"plain", plain}, {"large", large}, {"d8", d8}, {"d16", d16},
                               {"d32", d32}, {"d64", d64}, {"num", num}},
                              /*store_schema=*/true);

    EXPECT_EQ(baysor_test::read_string_column(path, "plain"), (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(baysor_test::read_string_column(path, "large"), (std::vector<std::string>{"big1", "big2"}));
    EXPECT_EQ(baysor_test::read_string_column(path, "d8"), (std::vector<std::string>{"G1", "G2"}));
    EXPECT_EQ(baysor_test::read_string_column(path, "d16"), (std::vector<std::string>{"G2", "G1"}));
    EXPECT_EQ(baysor_test::read_string_column(path, "d32"), (std::vector<std::string>{"G1", "G1"}));
    EXPECT_EQ(baysor_test::read_string_column(path, "d64"), (std::vector<std::string>{"G2", "G2"}));
    EXPECT_EQ(baysor_test::read_string_column(path, "num"), (std::vector<std::string>{"101", "202"}));
}

TEST(Readers, TablesAreReadColumnByColumnInTheRequestedOrder) {
    TempDir dir("cov1_data");
    auto x = arr_f64({1.5, 2.5});
    auto y = arr_i32({3, 4});
    auto gene = arr_str({"G1", "G2"});
    auto path = write_parquet(dir, "cols.parquet", {{"x", x}, {"gene", gene}, {"y", y}});

    // One pass, the named columns in the order of the request (not the file's).
    const auto arrays = baysor::read_table_columns(path, {"y", "gene"});
    ASSERT_EQ(arrays.size(), 2u);
    EXPECT_EQ(baysor::column_numbers(arrays[0], "y"), (std::vector<double>{3.0, 4.0}));
    EXPECT_EQ(baysor::column_text(arrays[1]), (std::vector<std::string>{"G1", "G2"}));
    // A missing column is an error, not an empty result.
    EXPECT_THROW_MSG(baysor::read_table_columns(path, {"nope"}), std::runtime_error,
                     "Column 'nope' not found in the data");

    // The same for CSV, where the request also restricts what is decoded.
    const auto csv = dir.write("cols.csv", "x,gene,y\n1.5,G1,3\n2.5,G2,4\n");
    const auto from_csv = baysor::read_table_columns(csv, {"y", "gene"});
    ASSERT_EQ(from_csv.size(), 2u);
    EXPECT_EQ(baysor::column_numbers(from_csv[0], "y"), (std::vector<double>{3.0, 4.0}));
    EXPECT_EQ(baysor::column_text(from_csv[1]), (std::vector<std::string>{"G1", "G2"}));
    EXPECT_THROW_MSG(baysor::read_table_columns(csv, {"nope"}), std::runtime_error,
                     "Column 'nope' not found in the data");
}

TEST(Readers, OptionalColumnsFollowTheLoaderRule) {
    // A text `transcript_id` that holds numbers is kept by the loader (and is a
    // field of the chunk store's record); one with text values is ignored whole.
    TempDir dir("cov1_data");
    auto numeric_text = arr_str({"1000", "1001"});
    auto text = arr_str({"high", "low"});
    auto path = write_parquet(dir, "opt.parquet",
                              {{"transcript_id", numeric_text}, {"confidence", text}});
    const auto columns = baysor::probe_optional_columns(path);
    EXPECT_TRUE(columns.transcript_id);
    EXPECT_FALSE(columns.confidence);
    EXPECT_FALSE(columns.cluster);

    // A null marker is no text value; a CSV column of numbers is kept.
    const auto csv = dir.write("opt.csv", "x,y,gene,cluster,confidence\n1,1,G,NA,0.5\n2,2,G,2,0.6\n");
    const auto from_csv = baysor::probe_optional_columns(csv);
    EXPECT_TRUE(from_csv.cluster);
    EXPECT_TRUE(from_csv.confidence);
    EXPECT_FALSE(from_csv.transcript_id);
}

TEST(Readers, FloatLabelColumnTextIsTheScalarsText) {
    // A float-typed label column (pandas ids with missing values) is read
    // without a Scalar per cell; the text must be the one Scalar::ToString
    // gives, because the label names decide the numbering order.
    TempDir dir("cov1_data");
    const std::vector<double> values = {12.0, 1e16, -0.5, 0.0};
    auto ids = arr_f64(values);
    auto path = write_parquet(dir, "float_ids.parquet", {{"cell_id", ids}});
    const auto text = baysor_test::read_string_column(path, "cell_id");
    ASSERT_EQ(text.size(), values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        EXPECT_EQ(text[i], (*ids->GetScalar(static_cast<int64_t>(i)))->ToString()) << values[i];
    }
    // A NaN id is spelled as the Scalar spells it, too.
    auto with_nan = arr_f64({std::numeric_limits<double>::quiet_NaN()});
    auto nan_path = write_parquet(dir, "nan_ids.parquet", {{"cell_id", with_nan}});
    EXPECT_EQ(baysor_test::read_string_column(nan_path, "cell_id")[0],
              (*with_nan->GetScalar(0))->ToString());
}

// ============================================================================
// data.cpp — load_molecules (CSV)
// ============================================================================

TEST(LoadCsv, OptionalMetadataColumnsAndQvFilter) {
    TempDir dir("cov1_data");
    const auto path = dir.write("meta.csv",
        "x,y,gene,confidence,cluster,qv,transcript_id\n"
        "1,1,G1,0.9,1,30,1000\n"
        "2,2,G2,0.8,2,40,1001\n"
        "3,3,G1,0.7,1,10,1002\n");

    baysor::MoleculeInputOptions opts;
    opts.min_qv = 20.0;
    auto data = baysor::load_molecules(path, opts);

    // Third row has qv 10 < 20 and is filtered out before encoding.
    ASSERT_EQ(data.n_molecules(), 2);
    ASSERT_EQ(data.confidence.size(), 2u);
    EXPECT_DOUBLE_EQ(data.confidence[1], 0.8);
    ASSERT_EQ(data.cluster.size(), 2u);
    EXPECT_EQ(data.cluster[0], 1);
    EXPECT_EQ(data.cluster[1], 2);
    ASSERT_EQ(data.source_transcript_id.size(), 2u);
    EXPECT_EQ(data.source_transcript_id[1], 1001u);
    EXPECT_EQ(data.gene_names.size(), 2u);
}

TEST(LoadCsv, SpatialBoundsFilter) {
    TempDir dir("cov1_data");
    const auto path = dir.write("bounds.csv",
        "x,y,gene\n"
        "1,1,A\n"
        "50,1,A\n"
        "3,90,A\n"
        "2,2,B\n");
    baysor::MoleculeInputOptions opts;
    opts.x_max = 10.0;
    opts.y_max = 10.0;
    auto data = baysor::load_molecules(path, opts);
    ASSERT_EQ(data.n_molecules(), 2);
    EXPECT_DOUBLE_EQ(data.x[1], 2.0);
    EXPECT_DOUBLE_EQ(data.y[1], 2.0);
}

// ============================================================================
// data.cpp — load_molecules (Parquet)
// ============================================================================

TEST(LoadParquet, AllOptionalColumns) {
    TempDir dir("cov1_data");
    auto x = arr_f64({1, 2, 3, 4});
    auto y = arr_f64({1, 1, 2, 2});
    auto z = arr_f64({10, 20, 30, 40});
    auto gene = arr_str({"A", "A", "B", "B"});
    auto qv = arr_f32({30.0f, 40.0f, 50.0f, 10.0f});
    auto conf = arr_i16({9, 8, 7, 6});
    auto clus = arr_i8({1, 1, 2, 2});
    auto tx = arr_i64({100, 101, 102, 103});
    auto cell = arr_str({"c1", "c1", "c2", "0"});

    auto path = write_parquet(dir, "rich.parquet",
                              {{"x", x}, {"y", y}, {"z", z}, {"gene", gene}, {"qv", qv}, {"confidence", conf},
                               {"cluster", clus}, {"transcript_id", tx}, {"cell_id", cell}});

    baysor::MoleculeInputOptions opts;
    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Column;
    prior.column_name = "cell_id";
    prior.unassigned_label = "0";
    prior.min_molecules_per_segment = 1;

    auto data = baysor_test::load_with_prior(path, opts, prior);

    ASSERT_EQ(data.n_molecules(), 4);
    EXPECT_TRUE(data.is_3d());
    EXPECT_DOUBLE_EQ(data.z[3], 40.0);
    ASSERT_EQ(data.confidence.size(), 4u);
    EXPECT_DOUBLE_EQ(data.confidence[0], 9.0);
    ASSERT_EQ(data.cluster.size(), 4u);
    EXPECT_EQ(data.cluster[3], 2);
    ASSERT_EQ(data.source_transcript_id.size(), 4u);
    EXPECT_EQ(data.source_transcript_id[2], 102u);
    EXPECT_EQ(data.prior_segmentation, (std::vector<int>{1, 1, 2, 0}));
}

TEST(LoadParquet, CoordinateNumericTypes) {
    // Every numeric kind supported by the record-batch scan view is exercised
    // by typing the x column differently across loads.
    struct Case {
        const char* name;
        std::shared_ptr<arrow::Array> arr;
        double expect0;
    };
    TempDir dir("cov1_data");
    std::vector<Case> cases = {
        {"xf32", arr_f32({1.5f, 2.5f}), 1.5},
        {"xi64", arr_i64({7, 8}), 7.0},
        {"xi32", arr_i32({-3, 4}), -3.0},
        {"xi16", arr_i16({5, 6}), 5.0},
        {"xi8", arr_i8({-2, 3}), -2.0},
        {"xu64", arr_u64({11, 12}), 11.0},
        {"xu32", arr_u32({13, 14}), 13.0},
        {"xu16", arr_u16({15, 16}), 15.0},
        {"xu8", arr_u8({17, 18}), 17.0},
        {"xstr", arr_str({"1.25", "2.5"}), 1.25},
    };

    for (const auto& c : cases) {
        auto y = arr_f64({1, 2});
        auto gene = arr_str({"A", "A"});
        auto path = write_parquet(dir, std::string(c.name) + ".parquet",
                                  {{c.name, c.arr}, {"y", y}, {"gene", gene}});
        baysor::MoleculeInputOptions opts;
        opts.x_col = c.name;
        auto data = baysor::load_molecules(path, opts);
        ASSERT_EQ(data.n_molecules(), 2) << c.name;
        EXPECT_DOUBLE_EQ(data.x[0], c.expect0) << c.name;
    }

}

TEST(LoadParquet, TranscriptIdTypes) {
    struct Case {
        const char* name;
        std::shared_ptr<arrow::Array> arr;
        std::vector<std::uint64_t> expect;
    };
    TempDir dir("cov1_data");
    std::vector<Case> cases = {
        {"ti64", arr_i64({100, 101}), {100u, 101u}},
        {"ti32", arr_i32({200, 201}), {200u, 201u}},
        {"ti16", arr_i16({300, 301}), {300u, 301u}},
        {"ti8", arr_i8({100, 101}), {100u, 101u}},
        {"tu64", arr_u64({400, 401}), {400u, 401u}},
        {"tu32", arr_u32({500, 501}), {500u, 501u}},
        {"tu16", arr_u16({600, 601}), {600u, 601u}},
        {"tu8", arr_u8({70, 71}), {70u, 71u}},
        {"tdbl", arr_f64({800.0, 801.0}), {800u, 801u}},
        {"tflt", arr_f32({900.0f, 901.0f}), {900u, 901u}},
        {"tstr", arr_str({"1000", "1001"}), {1000u, 1001u}},
    };

    for (const auto& c : cases) {
        auto x = arr_f64({1, 2});
        auto y = arr_f64({1, 2});
        auto gene = arr_str({"A", "A"});
        auto path = write_parquet(dir, std::string(c.name) + ".parquet",
                                  {{"x", x}, {"y", y}, {"gene", gene}, {"transcript_id", c.arr}});
        auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
        ASSERT_EQ(data.n_molecules(), 2) << c.name;
        ASSERT_EQ(data.source_transcript_id.size(), 2u) << c.name;
        EXPECT_EQ(data.source_transcript_id, c.expect) << c.name;
    }

    // Null transcript ids become (uint64_t)-1.
    auto tnull = arr_i64_nulls({5, std::nullopt});
    auto x = arr_f64({1, 2});
    auto y = arr_f64({1, 2});
    auto gene = arr_str({"A", "A"});
    auto path = write_parquet(dir, "tnull.parquet",
                              {{"x", x}, {"y", y}, {"gene", gene}, {"transcript_id", tnull}});
    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
    ASSERT_EQ(data.source_transcript_id.size(), 2u);
    EXPECT_EQ(data.source_transcript_id[0], 5u);
    EXPECT_EQ(data.source_transcript_id[1], std::uint64_t(-1));
}

TEST(LoadParquet, DictionaryEncodedGene) {
    TempDir dir("cov1_data");
    auto x = arr_f64({1, 2, 3, 4, 5});
    auto y = arr_f64({1, 1, 1, 1, 1});
    // gene: [A, B, null, A, B]; cell_id: [c1, c1, null, c2, c2]
    auto gene = arr_dict(arr_str({"A", "B"}), {0, 1, -1, 0, 1});
    auto cell = arr_dict(arr_str({"c1", "c2"}), {0, 0, -1, 1, 1});

    auto path = write_parquet(dir, "dict.parquet",
                              {{"x", x}, {"y", y}, {"gene", gene}, {"cell_id", cell}},
                              /*store_schema=*/true);

    baysor::MoleculeInputOptions opts;
    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Column;
    prior.column_name = "cell_id";
    prior.unassigned_label = "";
    prior.min_molecules_per_segment = 1;

    auto data = baysor_test::load_with_prior(path, opts, prior);

    // The null-gene row is skipped (gene_id stays 0).
    ASSERT_EQ(data.n_molecules(), 4);
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"A", "B"}));
    EXPECT_EQ(data.gene, (std::vector<int>{1, 2, 1, 2}));
    ASSERT_EQ(data.prior_segmentation.size(), 4u);
    EXPECT_EQ(data.prior_segmentation[0], 1);
    EXPECT_EQ(data.prior_segmentation[2], 2);
}

TEST(LoadParquet, GeneColumnEncodings) {
    TempDir dir("cov1_data");
    const struct {
        const char* name;
        std::shared_ptr<arrow::Array> gene;
        std::vector<std::string> gene_names;
    } cases[] = {
        {"large_string", arr_lstr({"G1", "G2", "G1"}), {"G1", "G2"}},
        {"dict_large_string", arr_dict(arr_lstr({"G1", "G2"}), {0, 1, 0}), {"G1", "G2"}},
        // Binary dictionary values are decoded as text.
        {"dict_binary", arr_dict(arr_bin({"bin1", "bin2"}), {0, 1, 0}), {"bin1", "bin2"}},
        // Parquet keeps no numeric dictionaries: read back as int64 gene ids.
        {"dict_numeric", arr_dict(arr_i64({7, 9}), {0, 1, 0}), {"7", "9"}},
        {"int64", arr_i64({7, 9, 7}), {"7", "9"}},
    };
    for (const auto& c : cases) {
        const auto path = write_parquet(dir, std::string(c.name) + ".parquet",
                                        {{"x", arr_f64({1, 2, 3})}, {"y", arr_f64({1, 1, 1})}, {"gene", c.gene}},
                                        /*store_schema=*/true);
        const auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
        EXPECT_EQ(data.gene_names, c.gene_names) << c.name;
        EXPECT_EQ(data.gene, (std::vector<int>{1, 2, 1})) << c.name;
    }
}

TEST(LoadParquet, ExcludeGenePatternSpecialCharacters) {
    TempDir dir("cov1_data");
    auto x = arr_f64({1, 2, 3, 4});
    auto y = arr_f64({1, 1, 1, 1});
    auto gene = arr_str({"Blank-1", "GeneA", "GeneB", "MALAT1"});
    auto path = write_parquet(dir, "excl.parquet", {{"x", x}, {"y", y}, {"gene", gene}});

    baysor::MoleculeInputOptions opts;
    // One pattern containing every metacharacter the compiler escapes (none
    // of which match), plus patterns that actually match some genes.
    opts.exclude_genes = "Blank*,MALAT1,Q?rph,never[matches]^,$,x|y,(z)+,{2}\\.";
    auto data = baysor::load_molecules(path, opts);

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"GeneA", "GeneB"}));
}

TEST(LoadParquet, MissingRequiredColumn) {
    TempDir dir("cov1_data");
    auto x = arr_f64({1});
    auto gene = arr_str({"A"});
    auto path = write_parquet(dir, "nocol.parquet", {{"x", x}, {"gene", gene}});
    EXPECT_THROW_MSG(baysor::load_molecules(path, baysor::MoleculeInputOptions{}),
                     std::runtime_error, "Column 'y' not found in the data");
}

// ============================================================================
// prior_segmentation.cpp — spec parsing and label encoding
// ============================================================================

TEST(PriorInput, SpecParsingEdgeCases) {
    // Boundary detection covers the molecule-table formats (LOAD-8: .csv.gz,
    // .tsv and .zst were taken for TIFF masks); everything else is an image.
    EXPECT_EQ(baysor::parse_prior_input_spec("/x/mask.tiff").type,
              baysor::PriorInputType::Image);
    for (const char* table : {"/x/boundaries.pq", "/x/b.parquet", "/x/b.csv", "/x/b.CSV.GZ", "/x/b.tsv",
                              "/x/b.tsv.gz", "/x/b.csv.zst"}) {
        EXPECT_EQ(baysor::parse_prior_input_spec(table).type, baysor::PriorInputType::Boundary) << table;
    }
    EXPECT_EQ(baysor::parse_prior_input_spec(":col").column_name, "col");
    EXPECT_EQ(baysor::parse_prior_input_spec(":col").type, baysor::PriorInputType::Column);
    EXPECT_EQ(baysor::parse_prior_input_spec("").type, baysor::PriorInputType::None);
}

TEST(PriorInput, EncodePriorLabelsFiltering) {
    // Small segments are zeroed out.
    std::vector<std::string> raw = {"a", "a", "b", "0", "a", "c"};
    auto encoded = baysor_test::encode_prior_labels(raw, "0", /*min_molecules_per_segment=*/3);
    EXPECT_EQ(encoded, (std::vector<int>{1, 1, 0, 0, 1, 0}));

    // No unassigned values at all still encodes successfully.
    std::vector<std::string> all = {"x", "y", "x"};
    auto encoded2 = baysor_test::encode_prior_labels(all, "0", 1);
    EXPECT_EQ(encoded2, (std::vector<int>{1, 2, 1}));

    // Empty values count as unassigned.
    std::vector<std::string> with_empty = {"a", "", "a"};
    auto encoded3 = baysor_test::encode_prior_labels(with_empty, "UNASSIGNED", 0);
    EXPECT_EQ(encoded3, (std::vector<int>{1, 0, 1}));

    // Non-sorted input: the first appearance decides the encoding.
    std::vector<std::string> unsorted = {"cell2", "cell1", "cell2", "UNASSIGNED", "cell1"};
    auto encoded4 = baysor_test::encode_prior_labels(unsorted, "UNASSIGNED", 0);
    EXPECT_EQ(encoded4, (std::vector<int>{2, 1, 2, 0, 1}));
}

TEST(PriorInput, EstimateScaleFromImageAreas) {
    // Odd count works: radii = sqrt(area/pi).
    const double r = std::sqrt(100.0 / baysor::kPi);
    auto odd = baysor::estimate_scale_from_image_areas({100, 100, 100});
    EXPECT_NEAR(odd.first, r, 1e-12);
    EXPECT_NEAR(odd.second, 0.0, 1e-12);

    // Even count takes the average of the two middle radii.
    auto even = baysor::estimate_scale_from_image_areas({100, 100, 400, 400});
    const double r2 = std::sqrt(400.0 / baysor::kPi);
    EXPECT_NEAR(even.first, (r + r2) / 2.0, 1e-12);

    // Zero-area components are skipped before the n < 3 check.
    EXPECT_THROW_MSG(baysor::estimate_scale_from_image_areas({100, 100, 0, 0}),
                     std::runtime_error, "Not enough prior cells");
    EXPECT_THROW(baysor::estimate_scale_from_image_areas({}), std::runtime_error);
}

// ============================================================================
// prior_segmentation.cpp — boundary files
// ============================================================================


baysor::MoleculeData make_molecules(const std::vector<double>& x,
                                    const std::vector<double>& y) {
    baysor::MoleculeData data;
    data.x = x;
    data.y = y;
    data.gene.assign(x.size(), 1);
    data.gene_names = {"G1"};
    return data;
}

std::string write_boundary_csv(const TempDir& dir, const std::string& name,
                               const std::string& label_col, bool far_polygon) {
    std::ostringstream ss;
    ss << "vertex_x,vertex_y," << label_col << "\n";
    auto square = [&](double x0, double y0, const std::string& lab) {
        ss << x0 << "," << y0 << "," << lab << "\n"
           << (x0 + 3) << "," << y0 << "," << lab << "\n"
           << (x0 + 3) << "," << (y0 + 3) << "," << lab << "\n"
           << x0 << "," << (y0 + 3) << "," << lab << "\n";
    };
    square(0, 0, "1");
    square(5, 0, "2");
    square(10, 0, "3");
    if (far_polygon) square(1000, 1000, "4");
    return dir.write(name, ss.str());
}


TEST(PriorInput, BoundaryWithLabelIdColumn) {
    TempDir dir("cov1_data");
    const auto path = write_boundary_csv(dir, "b.csv", "label_id", /*far_polygon=*/true);

    std::vector<double> x{1, 1.5, 2, 2.5, 1.2, 6, 6.5, 7, 7.5, 6.2, 11, 11.5, 12, 12.5, 11.2};
    std::vector<double> y{1, 1.5, 2, 2.5, 1.2, 1, 1.5, 2, 2.5, 1.2, 1, 1.5, 2, 2.5, 1.2};
    auto data = make_molecules(x, y);

    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Boundary;
    prior.path = path;
    prior.min_molecules_per_segment = 2;
    prior.estimate_scale_from_prior = true;

    auto [scale, scale_std] = baysor_test::direct_load_prior_segmentation(data, prior, /*min_cells=*/2);

    // The far-away polygon (outside molecule bounds) is filtered out; the
    // three overlapping squares keep their labels.
    EXPECT_EQ(data.prior_segmentation,
              (std::vector<int>{1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3}));
    EXPECT_GT(scale, 0.0);
    EXPECT_GE(scale_std, 0.0);
}

TEST(PriorInput, BoundaryLabelsAreFilteredPerSegment) {
    TempDir dir("cov1_data");
    const auto path = write_boundary_csv(dir, "b2.csv", "label_id", /*far_polygon=*/false);

    std::vector<double> x{1, 1.5, 2, 6, 6.5, 7, 11, 11.5, 12};
    std::vector<double> y{1, 1.5, 2, 1, 1.5, 2, 1, 1.5, 2};
    auto data = make_molecules(x, y);

    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Boundary;
    prior.path = path;
    prior.min_molecules_per_segment = 1;

    // TESTB3-1: the labels of every segment survive the load (the scale half
    // of the old name tested the helper's own throw, not the run's rule; the
    // run's -1 sentinel below three qualifying labels is asserted by
    // PriorSegmentation.LoadFromBoundaryCsv).
    baysor_test::direct_load_prior_segmentation(data, prior, /*min_cells=*/5);
    EXPECT_EQ(data.prior_segmentation, (std::vector<int>{1, 1, 1, 2, 2, 2, 3, 3, 3}));
}

// ============================================================================
// prior_segmentation.cpp — TIFF images
// ============================================================================

TEST(PriorInput, TiffMultiChannelRejected) {
    TempDir dir("cov1_data");
    std::vector<uint8_t> rgb(8 * 8 * 3, 255);
    const auto path = baysor_test::write_tiff(dir.path / "rgb.tif", rgb.data(), 8 * 3, 8, 8, 8, /*spp=*/3);
    EXPECT_THROW_MSG(baysor_test::direct_load_prior_from_image(path, {2}, {2}, 1),
                     std::runtime_error, "Only single-channel TIFF masks");
}

TEST(PriorInput, TiffUnsupportedBitsPerSample) {
    TempDir dir("cov1_data");
    // 8 pixels wide at 4 bits/sample = 4 bytes per row.
    std::vector<uint8_t> rows(4 * 8, 0xF0);
    const auto path = baysor_test::write_tiff(dir.path / "bps4.tif", rows.data(), 4, 8, 8, /*bps=*/4);
    EXPECT_THROW_MSG(baysor_test::direct_load_prior_from_image(path, {2, 3}, {2, 3}, 1),
                     std::runtime_error, "Unsupported TIFF bits/sample: 4");
}

TEST(PriorInput, TiffCorruptScanlineThrows) {
    TempDir dir("cov1_data");
    // Deflate-compressed mask whose pixel data is corrupted after writing:
    // the directory still parses, but decoding a scanline fails.
    std::vector<uint8_t> px(8 * 8, 255);
    const auto path = baysor_test::write_tiff(dir.path / "corrupt.tif", px.data(), 8, 8, 8,
                                 /*bps=*/8, /*spp=*/1, /*deflate=*/true);
    corrupt_tiff_pixel_data(path);

    EXPECT_THROW_MSG(baysor_test::direct_load_prior_from_image(path, {2, 3}, {2, 3}, 1),
                     std::runtime_error, "Error reading TIFF scanline");
}

TEST(PriorInput, TiffWithoutMoleculesInBounds) {
    TempDir dir("cov1_data");
    const auto path = write_tiff_mask(dir, "m8.tif", std::vector<uint8_t>(8 * 8, 255), 8, 8);

    // No molecules at all.
    auto res = baysor_test::direct_load_prior_from_image(path, {}, {}, 1);
    EXPECT_TRUE(res.segment_per_molecule.empty());
    EXPECT_TRUE(res.component_pixel_areas.empty());

    // All molecules outside the image -> nothing to load.
    res = baysor_test::direct_load_prior_from_image(path, {100, 200}, {100, 200}, 1);
    EXPECT_EQ(res.segment_per_molecule, (std::vector<int>{0, 0}));

    // Mixed: only the in-bounds molecule is considered (and lands on mask).
    res = baysor_test::direct_load_prior_from_image(path, {2, 100}, {2, 100}, 1);
    ASSERT_EQ(res.segment_per_molecule.size(), 2u);
    EXPECT_GT(res.segment_per_molecule[0], 0);
    EXPECT_EQ(res.segment_per_molecule[1], 0);
}

TEST(PriorInput, TiffFullImageWindow) {
    TempDir dir("cov1_data");
    // Molecules at the extreme corners -> window equals the full image.
    std::vector<uint8_t> px(6 * 6, 255);
    const auto path = write_tiff_mask(dir, "full.tif", px, 6, 6);
    auto res = baysor_test::direct_load_prior_from_image(path, {1, 6, 3}, {1, 6, 3}, 1);
    ASSERT_EQ(res.segment_per_molecule.size(), 3u);
    EXPECT_GT(res.segment_per_molecule[0], 0);
    // Binary mask -> one connected component with area 36.
    ASSERT_EQ(res.component_pixel_areas.size(), 1u);
    EXPECT_EQ(res.component_pixel_areas[0], 36u);
}

TEST(PriorInput, Tiff16And32BitMultiLabel) {
    TempDir dir("cov1_data");
    const std::vector<double> x{2, 2, 2, 6, 6, 6};
    const std::vector<double> y{2, 3, 4, 2, 3, 4};
    auto check = [&](const std::string& path, int left, int right) {
        auto res = baysor_test::direct_load_prior_from_image(path, x, y, /*min=*/1);
        EXPECT_EQ(res.segment_per_molecule, (std::vector<int>{left, left, left, right, right, right}));
        auto areas = res.component_pixel_areas;
        std::sort(areas.begin(), areas.end());
        EXPECT_EQ(areas, (std::vector<size_t>{6, 9}));
        // Molecule-count filtering zeroes every label when min is too large.
        EXPECT_EQ(baysor_test::direct_load_prior_from_image(path, x, y, /*min=*/4).segment_per_molecule, std::vector<int>(6, 0));
    };
    // 8x8 masks: label `left` in columns 0-3, `right` in columns 4-7.
    auto mask = [](auto left, auto right) {
        std::vector<decltype(left)> px(8 * 8);
        for (size_t i = 0; i < px.size(); ++i) px[i] = (i % 8 < 4) ? left : right;
        return px;
    };
    check(write_tiff_mask(dir, "m16.tif", mask(uint16_t{10}, uint16_t{20}), 8, 8), 10, 20);
    check(write_tiff_mask(dir, "m32.tif", mask(uint32_t{100}, uint32_t{200}), 8, 8), 100, 200);
}

TEST(PriorInput, ImageMaskWithoutMoleculesLabelsNothing) {
    TempDir dir("cov1_data");
    // Valid image but molecules only sit on background pixels: every label
    // stays unassigned (TESTB3-1: the old name and the scale half described
    // the helper's centroid fallback, which the run does not have).
    std::vector<uint8_t> px(8 * 8, 0);
    const auto path = write_tiff_mask(dir, "empty_mask.tif", px, 8, 8);

    auto data = make_molecules({2, 3, 4}, {2, 3, 4});
    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Image;
    prior.path = path;
    prior.min_molecules_per_segment = 1;
    prior.estimate_scale_from_prior = true;

    baysor_test::direct_load_prior_segmentation(data, prior, 2);
    EXPECT_EQ(data.prior_segmentation, (std::vector<int>{0, 0, 0}));
}

TEST(PriorInput, ImageScaleFromComponents) {
    TempDir dir("cov1_data");
    // Binary mask with three separate 2x2 blobs (area 4 each), two molecules
    // per blob -> the area-based estimator has 3 components and succeeds.
    std::vector<uint8_t> px(8 * 8, 0);
    auto blob = [&](uint32_t r0, uint32_t c0) {
        for (uint32_t r = r0; r <= r0 + 1; ++r)
            for (uint32_t c = c0; c <= c0 + 1; ++c) px[r * 8 + c] = 255;
    };
    blob(1, 1);  // molecules (2,2), (2,3)
    blob(5, 5);  // molecules (6,6), (6,7)
    blob(5, 1);  // molecules (2,6), (2,7)
    const auto path = write_tiff_mask(dir, "three_blobs.tif", px, 8, 8);

    auto data = make_molecules({2, 2, 6, 6, 2, 2}, {2, 3, 6, 7, 6, 7});
    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Image;
    prior.path = path;
    prior.min_molecules_per_segment = 1;
    prior.estimate_scale_from_prior = true;

    auto [scale, scale_std] = baysor_test::direct_load_prior_segmentation(data, prior, 2);
    // Every component has area 4 -> radius sqrt(4/pi), zero MAD.
    EXPECT_NEAR(scale, std::sqrt(4.0 / baysor::kPi), 1e-9);
    EXPECT_NEAR(scale_std, 0.0, 1e-9);
    EXPECT_EQ(data.prior_segmentation, (std::vector<int>{1, 1, 2, 2, 3, 3}));
}

TEST(StreamingCsv, BatchBoundaryValidationProjectionAndPriorOrdering) {
    TempDir tmp("stream_csv");
    // The invalid coordinate and exponent are beyond the 8 MiB batch boundary.
    // An unused text column must not be materialised past the current batch.
    std::ofstream f(tmp.file("t.csv"));
    f << "x,y,z,gene,qv,cell,fov,confidence,cluster,unused\n";
    for (int i = 0; i < 130000; ++i) f << "999,999,0,A,30,0,1,1,0.3," << std::string(65, 'x') << '\n';
    f << "bad,0,0,A,30,0,1,1,0.3,x\n";
    f << "1e+01,0,1,A,30,10,2,0.7,2,x\n";
    f << "11,0,2,A,10,10,2,0.7,2,x\n"; // QV rejection
    f << "12,0,3,Blank-1,30,2,2,0.7,2,x\n";
    f << "13,0,4,Blank-1,30,10,2,0.7,2,x\n";
    f << "14,0,5,Rare,30,10,2,0.7,2,x\n";
    f << "15,0,6,A,30,10,2,0.7,2,x\n";
    f.close();
    baysor::MoleculeInputOptions m;
    m.x_max = 20; m.min_qv = 20; m.exclude_genes = "Blank-*"; m.min_molecules_per_gene = 2;
    baysor::PriorInputOptions p;
    p.type = baysor::PriorInputType::Column; p.column_name = "cell"; p.fov_column = "fov";
    // The prior labels are counted over the kept molecules (D-13 O1): "2_10"
    // has two of them (its excluded and rare-gene rows do not count) and "2_2"
    // none, so "2_10" is label 1 with a threshold of 2 and dropped with 3.
    p.min_molecules_per_segment = 2;
    const auto d = baysor_test::load_with_prior(tmp.file("t.csv"), m, p);
    EXPECT_EQ(d.x, (std::vector<double>{10, 15}));
    EXPECT_EQ(d.z, (std::vector<double>{1, 6}));
    EXPECT_EQ(d.gene_names, (std::vector<std::string>{"A"}));
    EXPECT_EQ(d.prior_segmentation, (std::vector<int>{1, 1}));
    EXPECT_EQ(d.cluster, (std::vector<int>{2, 2}));
    EXPECT_EQ(d.confidence, (std::vector<double>{0.7, 0.7}));
    p.min_molecules_per_segment = 3;
    EXPECT_EQ(baysor_test::load_with_prior(tmp.file("t.csv"), m, p).prior_segmentation, (std::vector<int>{0, 0}));
}

// LOAD-6 (D-13 O1): CSV decides 3D after the gene filter, as Parquet does: a
// z that varies only on excluded genes makes the data 2D.
TEST(StreamingCsv, GeneFilteringPrecedesZCollapse) {
    TempDir tmp("csv_z_order");
    const auto path = tmp.write("t.csv", "x,y,z,gene\n1,1,0,A\n2,2,0,A\n3,3,1,Blank-1\n");
    baysor::MoleculeInputOptions m;
    m.exclude_genes = "Blank-*";
    m.min_molecules_per_gene = 1;
    const auto d = baysor::load_molecules(path, m);
    EXPECT_TRUE(d.z.empty());
}


/// Write `content` gzip-compressed to `path`.
void write_gzip(const fs::path& path, const std::string& content) {
    gzFile f = gzopen(path.string().c_str(), "wb");
    ASSERT_NE(f, nullptr);
    gzwrite(f, content.data(), static_cast<unsigned>(content.size()));
    gzclose(f);
}


TEST(LoadCsv, CsvGzMatchesPlainCsv) {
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

TEST(PriorInput, UnassignedSpellingsAreUnassigned) {
    const std::vector<std::string> raw = {
        "UNASSIGNED", "unassigned", "NaN", "nan", "NA", "null", "none", "", "0",
        "cellA", "cellA", "cellB"};
    const auto labels = baysor_test::encode_prior_labels(raw, "0", 1);
    ASSERT_EQ(labels.size(), raw.size());
    for (std::size_t i = 0; i < 9; ++i) EXPECT_EQ(labels[i], 0) << raw[i];
    EXPECT_GT(labels[9], 0);
    EXPECT_EQ(labels[9], labels[10]);
    EXPECT_GT(labels[11], 0);
}


using baysor_test::CapturingSink;
using baysor_test::LoggerGuard;
using baysor_test::TempDir;
using namespace baysor_test::arrow_test;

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



// ---------------------------------------------------------------------------
// CSV validation
// ---------------------------------------------------------------------------

/// Input-validation tests share one log capture: the fixture installs the
/// sink for the test and restores the default logger afterwards.
class InputValidation : public ::testing::Test {
protected:
    std::string log_text() const { return sink_->data(); }
    void clear_log() { sink_->clear(); }

private:
    std::shared_ptr<CapturingSink> sink_ = std::make_shared<CapturingSink>();
    LoggerGuard guard_{sink_};
};

TEST_F(InputValidation, CsvFewBadRowsDroppedWithWarning) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "few.csv", /*n_good=*/20, /*n_bad=*/1, "");

    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
    const std::string log = log_text();

    EXPECT_EQ(data.n_molecules(), 20);
    EXPECT_NE(log.find("Dropped 1 invalid rows out of 21"), std::string::npos) << log;
    EXPECT_NE(log.find("x: 1 null (row 21)"), std::string::npos) << log;
}

TEST_F(InputValidation, CsvManyBadRowsStopWithOverrideHint) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "many.csv", /*n_good=*/2, /*n_bad=*/11, "");

    // One load: the override hint and the threshold are both in the message.
    try {
        baysor::load_molecules(path, baysor::MoleculeInputOptions{});
        FAIL() << "expected InputValidationError";
    } catch (const baysor::InputValidationError& e) {
        EXPECT_NE(std::string(e.what()).find("--ignore-input-errors"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("x: 11 null"), std::string::npos) << e.what();
    }
}

TEST_F(InputValidation, IgnoreFlagContinuesAndDrops) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "flag.csv", /*n_good=*/2, /*n_bad=*/11, "");

    baysor::MoleculeInputOptions opts;
    opts.ignore_input_errors = true;

    auto data = baysor::load_molecules(path, opts);

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_NE(log_text().find("Dropped 11 invalid rows out of 13"), std::string::npos)
        << log_text();
}

TEST_F(InputValidation, CsvUnparsableValueDropped) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "unparsable.csv", /*n_good=*/5, /*n_bad=*/1, "abc");

    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 5);
    EXPECT_NE(log_text().find("x: 1 unparsable"), std::string::npos) << log_text();
}

TEST_F(InputValidation, EmptyGeneDropped) {
    TempDir dir("input_val");
    const auto path = dir.write("empty_gene.csv",
        "x,y,gene\n"
        "1,1,G1\n"
        "2,2,\n"
        "3,3,G2\n");

    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"G1", "G2"}));
    EXPECT_NE(log_text().find("gene: 1 empty (row 2)"), std::string::npos) << log_text();
}

TEST_F(InputValidation, ValidInputProducesNoWarning) {
    TempDir dir("input_val");
    const auto path = write_csv_with_bad_x(dir, "valid.csv", /*n_good=*/5, /*n_bad=*/0, "");

    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 5);
    EXPECT_EQ(log_text().find("Dropped"), std::string::npos) << log_text();
    EXPECT_EQ(log_text().find("Input problems"), std::string::npos) << log_text();
}

TEST_F(InputValidation, AllBadRowsStopEvenWithFlag) {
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

TEST_F(InputValidation, EmptyTableStops) {
    TempDir dir("input_val");
    const auto path = dir.write("empty.csv", "x,y,gene\n");
    EXPECT_THROW_MSG(baysor::load_molecules(path, baysor::MoleculeInputOptions{}),
                     baysor::InputValidationError, "no data rows");
}

TEST_F(InputValidation, CsvNullConfidenceReportedButKept) {
    TempDir dir("input_val");
    const auto path = dir.write("conf.csv",
        "x,y,gene,confidence\n"
        "1,1,G1,0.9\n"
        "2,2,G1,\n"
        "3,3,G2,0.8\n");

    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    // Confidence is recomputed internally, so a missing value is reported but
    // the molecule is kept.
    EXPECT_EQ(data.n_molecules(), 3);
    EXPECT_NE(log_text().find("confidence: 1 null (row 2)"), std::string::npos) << log_text();
    EXPECT_NE(log_text().find("rows kept"), std::string::npos) << log_text();
}

// ---------------------------------------------------------------------------
// Parquet validation
// ---------------------------------------------------------------------------

TEST_F(InputValidation, ParquetNullCoordinateDropped) {
    TempDir dir("input_val");
    auto x = arr_f64_nulls({1.0, std::nullopt, 3.0});
    auto y = arr_f64({1, 2, 3});
    auto gene = arr_str({"A", "B", "A"});
    const auto path = write_parquet(dir, "null_x.parquet", {{"x", x}, {"y", y}, {"gene", gene}});

    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_NE(log_text().find("x: 1 null (row 2)"), std::string::npos) << log_text();
}

TEST_F(InputValidation, ParquetNullGeneDropped) {
    TempDir dir("input_val");
    auto x = arr_f64({1, 2, 3});
    auto y = arr_f64({1, 2, 3});
    auto gene = arr_str_nulls({"A", std::nullopt, "B"});
    const auto path = write_parquet(dir, "null_gene.parquet", {{"x", x}, {"y", y}, {"gene", gene}});

    auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"A", "B"}));
    EXPECT_NE(log_text().find("gene: 1 null (row 2)"), std::string::npos) << log_text();
}

TEST_F(InputValidation, ParquetManyBadRowsStop) {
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

TEST_F(InputValidation, ParquetPriorColumnNullsKeptAsUnassigned) {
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

    baysor::ChunkTableResult tables;
    auto data = baysor_test::load_with_prior(path, baysor::MoleculeInputOptions{}, prior, &tables);

    // A null label means "unassigned" (LOAD-OD-2, E-20): the molecule is kept
    // and counted as unassigned, and it is not reported as an input problem.
    EXPECT_EQ(data.n_molecules(), 4);
    ASSERT_EQ(data.prior_segmentation.size(), 4u);
    EXPECT_EQ(data.prior_segmentation[1], 0);
    ASSERT_EQ(tables.sections.size(), 1u);
    EXPECT_EQ(tables.sections[0].prior_names.size(), 2u);
    std::int64_t labelled = 0;
    for (const auto count : tables.sections[0].prior_counts) labelled += count;
    EXPECT_EQ(tables.n_rows - labelled, 1);
    EXPECT_EQ(log_text().find("cell_id: 1 null"), std::string::npos) << log_text();
    EXPECT_EQ(log_text().find("Input problems (rows kept)"), std::string::npos) << log_text();

    // The same in CSV, with an empty label.
    const std::string csv = dir.write("prior_empty.csv", "x,y,gene,cell_id\n1,1,A,c1\n2,2,A,\n3,3,B,c2\n4,4,B,c2\n");
    data = baysor_test::load_with_prior(csv, baysor::MoleculeInputOptions{}, prior);
    EXPECT_EQ(data.prior_segmentation, (std::vector<int>{1, 0, 2, 2}));
    EXPECT_EQ(log_text().find("Input problems (rows kept)"), std::string::npos) << log_text();
}

// ---------------------------------------------------------------------------
// Optional columns read automatically when present (issue #189)
//
// `transcript_id`, `cluster` and `confidence` are all-or-nothing: one text
// value makes Baysor ignore the whole column, as if it were absent. The
// decision covers every input row, including rows outside the crop and rows
// dropped by filters, so a crop never changes whether a column is used. The
// quality column is read only when --min-qv is on and keeps the old behaviour
// there.
// ---------------------------------------------------------------------------


const char* const kOptionalColumns[] = {"transcript_id", "cluster", "confidence"};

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
}


TEST_F(InputValidation, CsvTextOptionalColumnsAreIgnored) {
    TempDir dir("input_val");
    const auto plain = dir.write("plain.csv", "x,y,z,gene\n1,1,0,A\n2,2,0,A\n3,3,1,B\n");
    const auto baseline = baysor::load_molecules(plain, baysor::MoleculeInputOptions{});

    const std::vector<std::string> text = {"ENST000001", "B cell", "low"};
    for (size_t c = 0; c < 3; ++c) {
        clear_log();
        const std::string name = kOptionalColumns[c];
        const auto path = dir.write("text_" + name + ".csv",
            "x,y,z,gene," + name + "\n"
            "1,1,0,A," + text[c] + "\n"
            "2,2,0,A," + text[c] + "\n"
            "3,3,1,B," + text[c] + "\n");
        const auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
        const std::string log = log_text();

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

TEST_F(InputValidation, CsvTextOptionalColumnsIgnoredFromLateRowsOutsideCrop) {
    TempDir dir("input_val");
    const std::string pad(65, 'x');
    std::ofstream f(dir.file("late.csv"));
    f << "x,y,gene,transcript_id,cluster,confidence,pad\n";
    f << "1,1,A,1,1,0.9," << pad << "\n";
    f << "2,2,A,2,1,0.9," << pad << "\n";
    // Far outside the crop and numeric: this fills the first blocks.
    for (int i = 0; i < 130000; ++i) {
        f << "999,999,A," << i + 3 << ",1,0.9," << pad << "\n";
    }
    // Text only in the last rows, all outside the crop and past the first block.
    // "12ab" starts with a number: a complete parse is required to use it.
    f << "999,999,A,ENST1,1,0.9," << pad << "\n";
    f << "999,999,A,3,B cell,0.9," << pad << "\n";
    f << "999,999,A,4,1,12ab," << pad << "\n";
    f.close();

    baysor::MoleculeInputOptions opts;
    opts.x_max = 10;
    const auto data = baysor::load_molecules(dir.file("late.csv"), opts);
    const std::string log = log_text();

    EXPECT_EQ(data.n_molecules(), 2);
    EXPECT_EQ(data.x, (std::vector<double>{1, 2}));
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"A"}));
    expect_optional_columns_absent(data, "late csv");
    for (const char* name : kOptionalColumns) expect_ignored_column_log(log, name);
}

TEST_F(InputValidation, ParquetNumericOptionalColumnsStayUsed) {
    TempDir dir("input_val");
    auto path = write_parquet(dir, "numeric.parquet",
                              {{"x", arr_f64({1, 2, 3, 4})},
                               {"y", arr_f64({1, 1, 2, 2})},
                               {"gene", arr_str({"A", "A", "B", "B"})},
                               {"transcript_id", arr_i64({100, 101, 102, 103})},
                               {"cluster", arr_i64({1, 1, 2, 2})},
                               {"confidence", arr_f64_nulls({0.9, std::nullopt, 0.7, 0.8})}});
    const auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
    const std::string log = log_text();

    EXPECT_EQ(data.source_transcript_id, (std::vector<std::uint64_t>{100, 101, 102, 103}));
    EXPECT_EQ(data.cluster, (std::vector<int>{1, 1, 2, 2}));
    ASSERT_EQ(data.confidence.size(), 4u);
    EXPECT_DOUBLE_EQ(data.confidence[0], 0.9);
    EXPECT_TRUE(std::isnan(data.confidence[1]));
    // Nulls keep the old soft warning; the column is still used.
    EXPECT_NE(log.find("confidence: 1 null (row 2)"), std::string::npos) << log;
}

TEST_F(InputValidation, ParquetTextOptionalColumnsIgnoredFromLateRowGroupOutsideCrop) {
    TempDir dir("input_val");
    const std::vector<double> xs = {1, 2, 3, 4, 5, 999};
    const std::vector<std::string> genes = {"A", "A", "A", "B", "B", "B"};
    const std::vector<std::string> texts = {"ENST1", "B cell", "12ab"};
    for (size_t c = 0; c < 3; ++c) {
        clear_log();
        const std::string name = kOptionalColumns[c];
        const std::vector<std::string> values = {"1", "2", "3", "4", "5", texts[c]};
        const auto path = write_parquet(dir, "late_" + name + ".parquet",
                                        {{"x", arr_f64(xs)},
                                         {"y", arr_f64({1, 1, 1, 1, 1, 999})},
                                         {"gene", arr_str(genes)},
                                         {name, arr_str(values)}});
        baysor::MoleculeInputOptions opts;
        opts.x_max = 10;
        const auto data = baysor::load_molecules(path, opts);
        const std::string log = log_text();

        EXPECT_EQ(data.n_molecules(), 5) << name;
        EXPECT_EQ(data.x, (std::vector<double>{1, 2, 3, 4, 5})) << name;
        expect_optional_columns_absent(data, name);
        expect_ignored_column_log(log, name);
        EXPECT_EQ(log.find("Input problems"), std::string::npos) << name << ": " << log;
    }
}

TEST_F(InputValidation, PartiallyParsableOptionalValuesAreText) {
    TempDir dir("input_val");
    for (size_t c = 0; c < 3; ++c) {
        clear_log();
        const std::string name = kOptionalColumns[c];
        // "12ab" starts with digits: stoll would accept 12, a complete numeric
        // parse does not.
        const auto csv = dir.write("partial_" + name + ".csv",
            "x,y,gene," + name + "\n1,1,A,12ab\n2,2,A,3\n");
        const auto csv_data = baysor::load_molecules(csv, baysor::MoleculeInputOptions{});
        EXPECT_EQ(csv_data.n_molecules(), 2) << name;
        expect_optional_columns_absent(csv_data, name);
        expect_ignored_column_log(log_text(), name);
    }
    for (size_t c = 0; c < 3; ++c) {
        clear_log();
        const std::string name = kOptionalColumns[c];
        const auto path = write_parquet(dir, "partial_" + name + ".parquet",
                                        {{"x", arr_f64({1, 2})},
                                         {"y", arr_f64({1, 2})},
                                         {"gene", arr_str({"A", "A"})},
                                         {name, arr_str({"12ab", "3"})}});
        const auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
        EXPECT_EQ(data.n_molecules(), 2) << name;
        expect_optional_columns_absent(data, name);
        expect_ignored_column_log(log_text(), name);
    }
}

TEST_F(InputValidation, TextQvColumnNotReadWhenQualityFilterIsOff) {
    TempDir dir("input_val");
    // Parquet used to parse the qv column even without --min-qv.
    const auto path = write_parquet(dir, "qv_text.parquet",
                                    {{"x", arr_f64({1, 2, 3})},
                                     {"y", arr_f64({1, 1, 1})},
                                     {"gene", arr_str({"A", "A", "A"})},
                                     {"qv", arr_str({"bad", "good", "worse"})}});
    const auto data = baysor::load_molecules(path, baysor::MoleculeInputOptions{});
    EXPECT_EQ(data.n_molecules(), 3);
    EXPECT_EQ(data.x, (std::vector<double>{1, 2, 3}));
    EXPECT_EQ(log_text().find("Input problems"), std::string::npos) << log_text();

    // CSV already behaved so.
    const auto csv = dir.write("qv_text.csv", "x,y,gene,qv\n1,1,A,bad\n2,2,A,good\n3,3,A,worse\n");
    const auto csv_data = baysor::load_molecules(csv, baysor::MoleculeInputOptions{});
    EXPECT_EQ(csv_data.x, data.x);
}

TEST_F(InputValidation, TextQvWithQualityFilterIsInputProblemInBothFormats) {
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

TEST_F(InputValidation, BinaryGeneAndIntegerPriorColumnsReadAsText) {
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
    const auto a = baysor_test::load_with_prior(text, baysor::MoleculeInputOptions{}, prior);
    const auto b = baysor_test::load_with_prior(typed, baysor::MoleculeInputOptions{}, prior);
    EXPECT_EQ(b.gene_names, (std::vector<std::string>{"GeneA", "GeneB", "GeneC"}));
    EXPECT_EQ(b.gene_names, a.gene_names);
    EXPECT_EQ(b.gene, a.gene);
    EXPECT_EQ(b.prior_segmentation, (std::vector<int>{0, 2, 2, 1}));
    EXPECT_EQ(b.prior_segmentation, a.prior_segmentation);
    EXPECT_EQ(b.x, a.x);
}

TEST_F(InputValidation, TsvIsTabSeparated) {
    // A .tsv input is read with tabs, by the loader and by the scan (dry run,
    // crop, tissue sections, chunk store), and gives what its CSV spelling gives.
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
    const auto a = baysor_test::load_with_prior(csv_path, baysor::MoleculeInputOptions{}, prior);
    const auto b = baysor_test::load_with_prior(tsv_path, baysor::MoleculeInputOptions{}, prior);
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
    EXPECT_EQ(summary.n_molecules, 12);
    EXPECT_EQ(summary.n_genes, 2);
}


// LOAD-5: transcript ids are parsed exactly in every format: ids above 2^53
// and above 2^63 stay distinct (CSV went through double: 43,418 ids became
// 171), and a null id is UINT64_MAX in CSV as in Parquet.
TEST(TranscriptIds, ExactAbove2To53And2To63InCsvGzAndParquet) {
    TempDir dir("exact_ids");
    const std::vector<std::uint64_t> ids = {(1ULL << 53) + 1, (1ULL << 53) + 2, (1ULL << 60) + 3,
                                            (1ULL << 63) + 7, 18446744073709551000ULL};
    constexpr std::uint64_t kNoId = std::numeric_limits<std::uint64_t>::max();
    std::string csv = "x,y,gene,transcript_id\n";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        csv += std::to_string(i) + ",1,A," + std::to_string(ids[i]) + "\n";
    }
    csv += "9,1,A,\n";  // a null id
    const std::string plain = dir.write("ids.csv", csv);
    write_gzip(dir.path / "ids.csv.gz", csv);
    std::vector<std::string> text_ids;
    for (auto id : ids) text_ids.push_back(std::to_string(id));
    text_ids.push_back("NA");
    std::vector<double> xs = {0, 1, 2, 3, 4, 9};
    const std::string parquet_u64 = write_parquet(dir, "ids.parquet",
        {{"x", arr_f64(xs)}, {"y", arr_f64(std::vector<double>(6, 1.0))},
         {"gene", arr_str(std::vector<std::string>(6, "A"))},
         {"transcript_id", build<arrow::UInt64Builder>(std::vector<std::optional<std::uint64_t>>{
             ids[0], ids[1], ids[2], ids[3], ids[4], std::nullopt})}});
    const std::string parquet_text = write_parquet(dir, "ids_text.parquet",
        {{"x", arr_f64(xs)}, {"y", arr_f64(std::vector<double>(6, 1.0))},
         {"gene", arr_str(std::vector<std::string>(6, "A"))}, {"transcript_id", arr_str(text_ids)}});
    std::vector<std::uint64_t> expected = ids;
    expected.push_back(kNoId);
    baysor::MoleculeInputOptions opts;
    opts.min_molecules_per_gene = 1;
    for (const std::string& path : {plain, (dir.path / "ids.csv.gz").string(), parquet_u64, parquet_text}) {
        const auto d = baysor::load_molecules(path, opts);
        EXPECT_EQ(d.source_transcript_id, expected) << path;
    }
}


// LOAD-4: CSV text columns are read as text, whatever their first block holds:
// a prior column that is empty for the first 8 MiB (unassigned molecules
// first) failed with "CSV conversion error to null", and a gene column of
// integers followed by "G14" failed too.
TEST(StreamingCsv, TextColumnsDoNotKeepTheFirstBlockType) {
    TempDir dir("csv_first_block");
    std::ofstream f(dir.file("t.csv"));
    f << "x,y,gene,cell_id\n";
    const int n_empty = 500000;  // about 10 MB: more than one 8 MiB block
    for (int i = 0; i < n_empty; ++i) f << i % 1000 << ".5," << i % 977 << ".25," << 1 + i % 13 << ",\n";
    for (int i = 0; i < 30; ++i) f << i << ",1,G14," << 583 + i % 3 << "\n";
    f.close();
    baysor::MoleculeInputOptions m;
    m.min_molecules_per_gene = 1;
    baysor::PriorInputOptions p;
    p.type = baysor::PriorInputType::Column;
    p.column_name = "cell_id";
    p.min_molecules_per_segment = 1;
    const auto d = baysor_test::load_with_prior(dir.file("t.csv"), m, p);
    EXPECT_EQ(d.n_molecules(), n_empty + 30);
    EXPECT_EQ(d.n_genes(), 14);
    EXPECT_EQ(d.gene_names.back(), "G14");
    EXPECT_EQ(*std::max_element(d.prior_segmentation.begin(), d.prior_segmentation.end()), 3);
    EXPECT_EQ(std::count(d.prior_segmentation.begin(), d.prior_segmentation.end(), 0), n_empty);
}


// LOAD-11: a missing column gives one message for CSV and Parquet, in the
// loader and in the scans (CSV gave a raw Arrow key error, the scan "Cannot
// read ..." after up to 32 attempts).
TEST(MissingColumn, SameMessageForCsvAndParquetLoaderAndScan) {
    TempDir dir("missing_column");
    const std::string csv = dir.write("m.csv", "x,y,gene\n1,2,A\n3,4,B\n");
    const std::string parquet = write_parquet(dir, "m.parquet",
        {{"x", arr_f64({1, 3})}, {"y", arr_f64({2, 4})}, {"gene", arr_str({"A", "B"})}});
    for (const std::string& path : {csv, parquet}) {
        baysor::MoleculeInputOptions m;
        m.x_col = "xx";
        EXPECT_THROW_MSG(baysor::load_molecules(path, m), std::runtime_error,
                         "Column 'xx' not found in the data. Available columns: x:");
        EXPECT_THROW_MSG(baysor::summarize_dataset(path, m), std::runtime_error,
                         "Column 'xx' not found in the data. Available columns: x:");
        baysor::PriorInputOptions p;
        p.type = baysor::PriorInputType::Column;
        p.column_name = "nope";
        EXPECT_THROW_MSG(baysor_test::load_with_prior(path, baysor::MoleculeInputOptions{}, p), std::runtime_error,
                         "chunk tables: prior column 'nope' not found");
    }
}

// LOAD-6 (D-13 O1): one loading rule for every format. The same table as CSV,
// TSV, CSV.gz and Parquet gives the same molecules, prior labels (a label near
// the size threshold, a label only on an excluded gene) and dimensionality.
TEST(StreamingCsv, SameRulesForCsvTsvGzAndParquet) {
    TempDir tmp("csv_rules");
    const std::vector<std::string> genes = {"A", "A", "A", "Blank-1", "Blank-1", "B", "B", "B", "A", "Rare"};
    const std::vector<std::string> cells = {"c1", "c1", "c2", "c1", "c3", "c2", "c2", "0", "0", "c2"};
    const std::vector<double> zs = {1, 1, 1, 5, 5, 1, 1, 1, 1, 7};
    std::string csv = "x,y,z,gene,cell\n", tsv = "x\ty\tz\tgene\tcell\n";
    std::vector<double> xs, ys;
    for (std::size_t i = 0; i < genes.size(); ++i) {
        xs.push_back(static_cast<double>(i));
        ys.push_back(static_cast<double>(i % 3));
        const std::string row[] = {std::to_string(i), std::to_string(i % 3), std::to_string(zs[i]), genes[i], cells[i]};
        csv += row[0] + "," + row[1] + "," + row[2] + "," + row[3] + "," + row[4] + "\n";
        tsv += row[0] + "\t" + row[1] + "\t" + row[2] + "\t" + row[3] + "\t" + row[4] + "\n";
    }
    const std::string plain = tmp.write("m.csv", csv);
    const std::string tab = tmp.write("m.tsv", tsv);
    write_gzip(tmp.path / "m.csv.gz", csv);
    const std::string parquet = write_parquet(tmp, "m.parquet",
        {{"x", arr_f64(xs)}, {"y", arr_f64(ys)}, {"z", arr_f64(zs)}, {"gene", arr_str(genes)}, {"cell", arr_str(cells)}});
    baysor::MoleculeInputOptions m;
    m.exclude_genes = "Blank-*";
    m.min_molecules_per_gene = 2;
    baysor::PriorInputOptions p;
    p.type = baysor::PriorInputType::Column;
    p.column_name = "cell";
    p.min_molecules_per_segment = 3;
    const auto ref = baysor_test::load_with_prior(parquet, m, p);
    EXPECT_TRUE(ref.z.empty());  // z varies only on excluded and dropped genes
    // c1: two kept rows (< 3, dropped); c2: three kept rows ("c2" is label 2:
    // the numbering counts c1, which is present); c3 only on an excluded gene.
    EXPECT_EQ(ref.prior_segmentation, (std::vector<int>{0, 0, 2, 2, 2, 0, 0}));
    for (const std::string& path : {plain, tab, (tmp.path / "m.csv.gz").string()}) {
        const auto d = baysor_test::load_with_prior(path, m, p);
        EXPECT_EQ(d.x, ref.x) << path;
        EXPECT_EQ(d.z, ref.z) << path;
        EXPECT_EQ(d.gene, ref.gene) << path;
        EXPECT_EQ(d.gene_names, ref.gene_names) << path;
        EXPECT_EQ(d.prior_segmentation, ref.prior_segmentation) << path;
    }
}

// A pass over a Parquet file holds the column chunks of the row group it is
// decoding, not those of every row group read so far: with Arrow's
// pre-buffering the reader kept all of them until the pass ended (4 bytes per
// input row, 2.5 GB on a 631 M-row slide, even under a crop window).
TEST(StreamingParquet, PassDoesNotHoldTheReadColumnChunks) {
    TempDir dir("parquet_pass_memory");
    constexpr int kGroups = 24;
    constexpr int kRowsPerGroup = 50000;
    const std::size_t n = static_cast<std::size_t>(kGroups) * kRowsPerGroup;
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> uniform(0.0, 1000.0);
    std::vector<double> xs(n), ys(n);
    std::vector<std::string> genes(n);
    for (std::size_t i = 0; i < n; ++i) {
        xs[i] = uniform(rng);  // incompressible: 16 bytes per row in the file
        ys[i] = uniform(rng);
        genes[i] = "g" + std::to_string(i % 50);
    }
    const std::string path = write_parquet(
        dir, "rows.parquet", {{"x", arr_f64(xs)}, {"y", arr_f64(ys)}, {"gene", arr_str(genes)}},
        false, kRowsPerGroup);
    const auto file_bytes = static_cast<std::int64_t>(fs::file_size(path));
    ASSERT_GT(file_bytes, static_cast<std::int64_t>(16 * n));

    arrow::MemoryPool* pool = arrow::default_memory_pool();
    const std::int64_t before = pool->bytes_allocated();
    std::int64_t held = 0;
    std::size_t rows = 0;
    baysor::MoleculeTable table(path, baysor::MoleculeInputOptions{});
    table.for_each_row({}, [&](const baysor::TableRow&) {
        ++rows;
        held = std::max(held, pool->bytes_allocated() - before);
    });
    EXPECT_EQ(rows, n);
    // One row group's chunks and the decoded batch (4.1 MB), not the 25 MB
    // file (27.9 MB held with pre-buffering).
    EXPECT_LT(held, file_bytes / 4) << "file " << file_bytes << " B";
}


// LOAD-7: the dry-run summary is 3D only when z varies over the kept molecules,
// as the loader decides (a constant z was reported and sized as 3D).
TEST(DatasetSummaryZ, ConstantZIs2DLikeTheLoader) {
    TempDir dir("summary_z");
    const std::string constant = dir.write("c.csv", "x,y,z,gene\n1,1,5,A\n2,2,5,A\n3,3,5,B\n");
    const std::string varied = dir.write("v.csv", "x,y,z,gene\n1,1,5,A\n2,2,5,A\n3,3,6,B\n");
    const std::string parquet = write_parquet(dir, "c.parquet",
        {{"x", arr_f64({1, 2, 3})}, {"y", arr_f64({1, 2, 3})}, {"z", arr_f64({5, 5, 5})},
         {"gene", arr_str({"A", "A", "B"})}});
    baysor::MoleculeInputOptions m;
    m.min_molecules_per_gene = 1;
    EXPECT_FALSE(baysor::summarize_dataset(constant, m).has_z);
    EXPECT_FALSE(baysor::summarize_dataset(parquet, m).has_z);
    EXPECT_TRUE(baysor::summarize_dataset(varied, m).has_z);
    // z varies only on a gene the loader drops.
    m.exclude_genes = "B";
    EXPECT_FALSE(baysor::summarize_dataset(varied, m).has_z);
    EXPECT_TRUE(baysor::load_molecules(varied, m).z.empty());
    m.exclude_genes.clear();
    m.min_molecules_per_gene = 2;
    EXPECT_FALSE(baysor::summarize_dataset(varied, m).has_z);
    EXPECT_TRUE(baysor::load_molecules(varied, m).z.empty());
}


// LOAD-8: a compressed or tab-separated boundary table is read as a table
// ("Cannot open TIFF mask file: bounds.csv.gz" before).
TEST(PriorInput, CompressedAndTabSeparatedBoundaryTables) {
    TempDir dir("boundary_gz");
    const std::string csv = baysor_test::read_text_file(write_boundary_csv(dir, "b.csv", "label_id", false));
    write_gzip(dir.path / "b.csv.gz", csv);
    std::string tsv = csv;
    std::replace(tsv.begin(), tsv.end(), ',', '\t');
    dir.write("b.tsv", tsv);
    for (const std::string name : {"b.csv.gz", "b.tsv"}) {
        auto data = make_molecules({1, 1.5, 2, 6, 6.5, 7}, {1, 1.5, 2, 1, 1.5, 2});
        auto prior = baysor::parse_prior_input_spec(dir.file(name));
        ASSERT_EQ(prior.type, baysor::PriorInputType::Boundary) << name;
        prior.min_molecules_per_segment = 1;
        baysor_test::direct_load_prior_segmentation(data, prior, 1);
        EXPECT_EQ(data.prior_segmentation, (std::vector<int>{1, 1, 1, 2, 2, 2})) << name;
    }
}


// LOAD-9 (E-20): a tiled TIFF mask is refused with a clear message (libtiff
// cannot read it by scanlines: "Error reading TIFF scanline N" before).
TEST(PriorInput, TiledTiffMaskIsRefusedWithAMessage) {
    TempDir dir("tiled_tiff");
    const std::string path = dir.file("tiled.tif");
    TIFF* tif = TIFFOpen(path.c_str(), "w");
    ASSERT_NE(tif, nullptr);
    const uint32_t side = 32, tile = 16;
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, side);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, side);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_TILEWIDTH, tile);
    TIFFSetField(tif, TIFFTAG_TILELENGTH, tile);
    std::vector<uint16_t> data(tile * tile, 0);
    for (uint32_t ty = 0; ty < side; ty += tile) {
        for (uint32_t tx = 0; tx < side; tx += tile) {
            std::fill(data.begin(), data.end(), static_cast<uint16_t>(1 + tx / tile + 2 * (ty / tile)));
            ASSERT_GE(TIFFWriteTile(tif, data.data(), tx, ty, 0, 0), 0);
        }
    }
    TIFFClose(tif);
    auto molecules = make_molecules({2, 20, 2, 20}, {2, 2, 20, 20});
    baysor::PriorInputOptions prior = baysor::parse_prior_input_spec(path);
    ASSERT_EQ(prior.type, baysor::PriorInputType::Image);
    prior.min_molecules_per_segment = 1;
    EXPECT_THROW_MSG(baysor_test::direct_load_prior_segmentation(molecules, prior, 1), std::runtime_error,
                     "Tiled TIFF masks are not supported");
}


// LOAD-10: boundary label_id values are read as exact integers and numbered
// 1..n in ascending order: an id above 2^31 no longer wraps, adjacent 19-digit
// ids stay distinct, and the counting arrays are sized by the number of
// segments, not by the largest id. A read error is no longer taken for "no
// label_id column".
TEST(PriorInput, BoundaryLabelIdsAreExactAndNumberedDensely) {
    TempDir dir("boundary_ids");
    std::ostringstream ss;
    ss << "vertex_x,vertex_y,label_id\n";
    auto square = [&](double x0, const std::string& lab) {
        ss << x0 << ",0," << lab << "\n" << x0 + 3 << ",0," << lab << "\n"
           << x0 + 3 << ",3," << lab << "\n" << x0 << ",3," << lab << "\n";
    };
    square(0, "1007090637102200036");
    square(5, "1000000000000");
    square(10, "1007090637102200035");
    square(15, "5");
    const std::string path = dir.write("b.csv", ss.str());
    auto data = make_molecules({1, 1.5, 6, 6.5, 11, 11.5, 16, 16.5}, {1, 1.5, 1, 1.5, 1, 1.5, 1, 1.5});
    auto prior = baysor::parse_prior_input_spec(path);
    prior.min_molecules_per_segment = 1;
    baysor_test::direct_load_prior_segmentation(data, prior, 1);
    // Ascending ids: 5 -> 1, 10^12 -> 2, ...035 -> 3, ...036 -> 4.
    EXPECT_EQ(data.prior_segmentation, (std::vector<int>{4, 4, 2, 2, 3, 3, 1, 1}));

    // A label_id that is not an integer is an error, not "use cell_id".
    const std::string bad = dir.write("bad.csv", "vertex_x,vertex_y,label_id,cell_id\n0,0,abc,c1\n3,0,abc,c1\n3,3,abc,c1\n");
    auto bad_prior = baysor::parse_prior_input_spec(bad);
    EXPECT_THROW_MSG(baysor_test::direct_load_prior_segmentation(data, bad_prior, 1), std::runtime_error,
                     "label_id value 'abc' is not an integer id");
}


// DATA3-3, replaced by -m auto: the scale/parameter check no longer reads the
// molecule density of the bounding box (2D area or 3D volume); it compares an
// explicit -m with 0.25 N of the run's estimate (x and y only, also for 3D
// data), and the scale/unit check stays as it was.
TEST(DatasetChecks, ScaleChecksUseTheEstimateAndTheSignalDistance) {
    auto sink = std::make_shared<baysor_test::CapturingSink>();
    baysor_test::LoggerGuard guard(sink);
    // 1000 molecules per disc of radius 10: 0.25 N = 250, far above -m 50.
    const auto estimate = baysor::estimate_min_molecules(10.0, 1000.0, true, false, {});
    baysor::warn_about_min_molecules(/*min_molecules_per_cell=*/50, estimate);
    EXPECT_NE(sink->data().find("Scale/parameter check"), std::string::npos) << sink->data();
    EXPECT_NE(sink->data().find("molecules per cell"), std::string::npos) << sink->data();
    sink->clear();
    // Within a factor of 3 of the estimate the check stays silent.
    baysor::warn_about_min_molecules(100, estimate);
    EXPECT_EQ(sink->data().find("Scale/parameter check"), std::string::npos) << sink->data();
    // The scale/unit check: the scale against the signal nearest-neighbour distance.
    baysor::warn_about_scale(/*scale=*/10.0, /*median_signal_nn=*/10.0);
    EXPECT_EQ(sink->data().find("Scale/unit check"), std::string::npos) << sink->data();
    baysor::warn_about_scale(100.0, 2.0);
    EXPECT_NE(sink->data().find("Scale/unit check"), std::string::npos) << sink->data();
}

}  // namespace
