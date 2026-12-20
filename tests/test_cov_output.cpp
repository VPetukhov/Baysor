// Tests for the writers of src/reporting/output.cpp: molecule table and cell
// statistics (CSV + Parquet), count matrices (Loom, TSV), GeoJSON/GeoParquet
// polygons, output paths and error paths.

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/file_reader.h>
#include <hdf5.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include "baysor/data_loading/data.h"
#include "baysor/reporting/output.h"

#include "test_cov_helpers.h"
#include "test_h5_helpers.h"

namespace {

namespace fs = std::filesystem;

using baysor_test::read_text_file;
using baysor_test::h5_numbers;
using baysor_test::h5_strings;

class Cov4OutputFiles : public ::testing::Test {
protected:
    std::string path(const std::string& name) const { return tmp_.file(name); }

    baysor_test::TempDir tmp_{"cov4_output"};
};

#ifndef _WIN32
/// Temporarily cap the maximum file size of this process and ignore SIGXFSZ
/// so that writes past the cap fail with an error instead of killing it.
/// Restore happens in the destructor (RAII); ok() reports whether both the
/// rlimit query and the update succeeded.
class ScopedFileSizeLimit {
public:
    explicit ScopedFileSizeLimit(rlim_t bytes) {
        ok_ = (::getrlimit(RLIMIT_FSIZE, &old_) == 0);
        if (!ok_) return;
        keep_ = old_;
        keep_.rlim_cur = bytes;
        ok_ = (::setrlimit(RLIMIT_FSIZE, &keep_) == 0);
        if (!ok_) return;
        old_handler_ = std::signal(SIGXFSZ, SIG_IGN);
    }
    ~ScopedFileSizeLimit() {
        if (!ok_) return;
        std::signal(SIGXFSZ, old_handler_);
        ::setrlimit(RLIMIT_FSIZE, &old_);
    }
    ScopedFileSizeLimit(const ScopedFileSizeLimit&) = delete;
    ScopedFileSizeLimit& operator=(const ScopedFileSizeLimit&) = delete;
    bool ok() const { return ok_; }

private:
    struct rlimit old_ {};
    struct rlimit keep_ {};
    bool ok_ = false;
    void (*old_handler_)(int) = nullptr;
};
#endif  // !_WIN32

template <typename T>
T unwrap_arrow(arrow::Result<T>&& result) {
    EXPECT_TRUE(result.ok()) << result.status().ToString();
    return std::move(*result);
}

std::shared_ptr<arrow::Table> read_parquet(const std::string& path) {
    auto infile = unwrap_arrow(arrow::io::ReadableFile::Open(path));
    auto reader = unwrap_arrow(parquet::arrow::OpenFile(infile, arrow::default_memory_pool()));
    std::shared_ptr<arrow::Table> table;
    auto status = reader->ReadTable(&table);
    EXPECT_TRUE(status.ok()) << status.ToString();
    return table;
}

// Values of column `name` (first chunk).
template <class ArrayT>
auto column(const arrow::Table& t, const std::string& name) {
    using Value = decltype(std::declval<ArrayT>().Value(0));
    std::vector<std::conditional_t<std::is_same_v<Value, std::string_view>, std::string, Value>> out;
    const auto col = t.GetColumnByName(name);
    EXPECT_NE(col, nullptr) << "missing column " << name;
    if (!col) return out;
    const auto& arr = static_cast<const ArrayT&>(*col->chunk(0));
    for (int64_t i = 0; i < arr.length(); ++i) out.emplace_back(arr.Value(i));
    return out;
}

auto string_column(const arrow::Table& t, const std::string& name) { return column<arrow::StringArray>(t, name); }
auto double_column(const arrow::Table& t, const std::string& name) { return column<arrow::DoubleArray>(t, name); }
auto int32_column(const arrow::Table& t, const std::string& name) { return column<arrow::Int32Array>(t, name); }
auto bool_column(const arrow::Table& t, const std::string& name) { return column<arrow::BooleanArray>(t, name); }

std::vector<std::string> field_names(const arrow::Table& t) {
    std::vector<std::string> names;
    for (const auto& f : t.schema()->fields()) names.push_back(f->name());
    return names;
}

/// Read a key/value metadata entry from the parquet file footer.
std::string parquet_footer_kv(const std::string& path, const std::string& key) {
    auto infile = unwrap_arrow(arrow::io::ReadableFile::Open(path));
    auto pq_reader = parquet::ParquetFileReader::Open(infile);
    auto kv = pq_reader->metadata()->key_value_metadata();
    if (!kv) return {};
    for (int i = 0; i < kv->size(); ++i) {
        if (kv->key(i) == key) return kv->value(i);
    }
    return {};
}

/// The loom /matrix dataset (genes x cells, row-major).
struct LoomMatrix {
    hsize_t rows = 0, cols = 0;
    std::vector<float> values;
};

LoomMatrix h5_read_matrix(hid_t fid) {
    LoomMatrix m;
    baysor_test::H5Handle ds(H5Dopen2(fid, "/matrix", H5P_DEFAULT), H5Dclose);
    EXPECT_GE(ds.id, 0);
    if (ds.id < 0) return m;
    baysor_test::H5Handle space(H5Dget_space(ds), H5Sclose);
    hsize_t dims[2] = {0, 0};
    EXPECT_EQ(H5Sget_simple_extent_dims(space, dims, nullptr), 2);
    m.rows = dims[0];
    m.cols = dims[1];
    m.values.assign(static_cast<size_t>(m.rows * m.cols), -1.0f);
    EXPECT_GE(H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, m.values.data()), 0);
    return m;
}

} // namespace

// ============================================================================
// Output style / paths
// ============================================================================

TEST(Cov4OutputStyle, ToStringAndParseRoundTrip) {
    EXPECT_EQ(baysor::to_string(baysor::OutputStyle::Legacy), "legacy");
    EXPECT_EQ(baysor::to_string(baysor::OutputStyle::Parquet), "parquet");
    EXPECT_EQ(baysor::to_string(baysor::parse_output_style("legacy")),
              baysor::to_string(baysor::OutputStyle::Legacy));
    EXPECT_EQ(baysor::to_string(baysor::parse_output_style("parquet")),
              baysor::to_string(baysor::OutputStyle::Parquet));

    EXPECT_THROW_MSG(baysor::parse_output_style("csv"), std::invalid_argument, "Unknown output style: csv");
    EXPECT_THROW_MSG(baysor::parse_output_style("xenium"), std::invalid_argument,
                     "Unknown output style: xenium");
}

TEST_F(Cov4OutputFiles, GetOutputPathsSupportsBothStyles) {
    auto p = baysor::get_output_paths("out", baysor::OutputStyle::Legacy, "loom");
    EXPECT_EQ(p.segmented_df, "out/segmentation.csv");
    EXPECT_EQ(p.cell_stats, "out/segmentation_cell_stats.csv");
    EXPECT_EQ(p.polygons_2d, "out/segmentation_polygons_2d.json");
    EXPECT_EQ(p.polygons_3d, "out/segmentation_polygons_3d.json");
    EXPECT_EQ(p.counts, "out/segmentation_counts.loom");
    EXPECT_EQ(p.params_dump, "out/segmentation_params.dump.toml");
    EXPECT_EQ(p.log_file, "out/segmentation_log.log");
    EXPECT_EQ(p.report, "out/report.html");

    // Trailing backslash is stripped as well as '/'.
    auto q = baysor::get_output_paths("out\\", baysor::OutputStyle::Legacy, "tsv");
    EXPECT_EQ(q.counts, "out/segmentation_counts.tsv");

    auto r = baysor::get_output_paths("out", baysor::OutputStyle::Parquet, "loom");
    EXPECT_EQ(r.segmented_df, "out/molecules.parquet");
    EXPECT_EQ(r.cell_stats, "out/cells.parquet");
    EXPECT_EQ(r.polygons_2d, "out/cell_boundaries.parquet");
    EXPECT_EQ(r.polygons_3d, "out/cell_boundaries_3d.parquet");
    EXPECT_EQ(r.counts, "out/feature_matrix.h5");
    EXPECT_EQ(r.params_dump, "out/run_params.toml");
    EXPECT_EQ(r.log_file, "out/run.log");
    EXPECT_EQ(r.report, "out/report.html");
}

// ============================================================================
// save_molecule_table (CSV)
// ============================================================================

TEST_F(Cov4OutputFiles, SaveSegmentedDf2DWithoutOptionalColumns) {
    baysor::MoleculeData data;
    data.x = {1.5, 2.5, 3.5};
    data.y = {4.5, 5.5, 6.5};
    data.gene = {1, 2, 5};
    data.gene_names = {"A", "B"};

    std::vector<int> assignment = {1, 0, 2};
    const std::string out = path("seg.csv");
    baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Legacy, out);

    const std::string content = read_text_file(out);
    EXPECT_EQ(content,
              "cell,gene,x,y,is_noise\n"
              "cell_1,A,1.5,4.5,false\n"
              "0,B,2.5,5.5,true\n"
              "cell_2,5,3.5,6.5,false\n");
}

TEST_F(Cov4OutputFiles, SaveSegmentedDf3DWithAllOptionalColumns) {
    baysor::MoleculeData data;
    data.x = {1.0, 2.0};
    data.y = {2.0, 3.0};
    data.z = {10.0, 20.0};
    data.gene = {1, 1};
    data.gene_names = {"A"};
    data.confidence = {0.95, 0.4};
    data.source_transcript_id = {101ULL, 102ULL};

    std::vector<int> assignment = {1, 0};
    std::vector<std::uint32_t> ncv_color = {0xff0000u, 0x00ff00u};
    std::vector<double> assign_conf = {0.9, 0.75};
    std::vector<int> cluster = {3, 0};

    const std::string out = path("seg3d.csv");
    baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Legacy, out,
                              &ncv_color, &assign_conf, &cluster);

    const std::string content = read_text_file(out);
    EXPECT_EQ(content,
              "transcript_id,cell,gene,x,y,z,confidence,cluster,ncv_color,"
              "assignment_confidence,is_noise\n"
              "101,cell_1,A,1,2,10,0.95,3,#FF0000,0.9,false\n"
              "102,0,A,2,3,20,0.4,0,#00FF00,0.75,true\n");
}

// Xenium transcript ids above 2^32 (2^48) are written as integers, not as
// exponent notation, in the legacy CSV.
TEST_F(Cov4OutputFiles, SaveSegmentedDfWritesWideTranscriptIds) {
    baysor::MoleculeData data;
    data.x = {1.0, 2.0};
    data.y = {3.0, 4.0};
    data.gene = {1, 1};
    data.gene_names = {"MALAT1"};
    data.source_transcript_id = {281474976710656ULL, 281474976710657ULL};

    std::vector<int> assignment = {1, 0};
    const std::string out = path("wide_ids.csv");
    baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Legacy, out);

    EXPECT_EQ(read_text_file(out),
              "transcript_id,cell,gene,x,y,is_noise\n"
              "281474976710656,cell_1,MALAT1,1,3,false\n"
              "281474976710657,0,MALAT1,2,4,true\n");
}

// The prior label each molecule was loaded with: written next to the other
// per-molecule columns, before `is_noise`, and absent without a prior.
TEST_F(Cov4OutputFiles, SaveSegmentedDfWritesPriorSegmentation) {
    baysor::MoleculeData data;
    data.x = {1.0, 2.0, 3.0};
    data.y = {4.0, 5.0, 6.0};
    data.gene = {1, 1, 2};
    data.gene_names = {"A", "B"};
    data.prior_segmentation = {2, 0, 1};

    std::vector<int> assignment = {1, 0, 2};
    std::vector<std::uint32_t> ncv_color = {0xff0000u, 0x00ff00u, 0x0000ffu};
    std::vector<double> assign_conf = {0.9, 0.75, 0.8};
    std::vector<int> cluster = {3, 0, 3};

    const std::string out = path("seg_prior.csv");
    baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Legacy, out,
                              &ncv_color, &assign_conf, &cluster);

    EXPECT_EQ(read_text_file(out),
              "cell,gene,x,y,cluster,ncv_color,assignment_confidence,"
              "prior_segmentation,is_noise\n"
              "cell_1,A,1,4,3,#FF0000,0.9,2,false\n"
              "0,A,2,5,0,#00FF00,0.75,0,true\n"
              "cell_2,B,3,6,3,#0000FF,0.8,1,false\n");
}

// ============================================================================
// save_molecule_table (Parquet)
// ============================================================================

TEST_F(Cov4OutputFiles, SaveSegmentedDfParquetWritesAllColumnsIn3D) {
    baysor::MoleculeData data;
    data.x = {1.0, 2.0};
    data.y = {2.0, 3.0};
    data.z = {10.0, 20.0};
    data.gene = {1, 2};
    data.gene_names = {"A", "B"};
    data.confidence = {0.95, 0.4};
    data.source_transcript_id = {101ULL, 102ULL};

    std::vector<int> assignment = {1, 0};
    std::vector<std::uint32_t> ncv_color = {0xff0000u, 0x00ff00u};
    std::vector<double> assign_conf = {0.9, 0.75};
    std::vector<int> cluster = {3, 0};

    const std::string out = path("molecules.parquet");
    baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Parquet, out,
                                      &ncv_color, &assign_conf, &cluster);

    auto table = read_parquet(out);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(table->num_rows(), 2);
    EXPECT_EQ(field_names(*table),
              (std::vector<std::string>{"transcript_id", "cell", "gene", "x", "y", "z",
                                        "confidence", "cluster", "ncv_color",
                                        "assignment_confidence", "is_noise"}));
    // D-15: the transcript ids in both styles, as uint64.
    const auto tid = std::static_pointer_cast<arrow::UInt64Array>(
        table->GetColumnByName("transcript_id")->chunk(0));
    ASSERT_NE(tid, nullptr);
    EXPECT_EQ(tid->Value(0), 101u);
    EXPECT_EQ(tid->Value(1), 102u);
    EXPECT_EQ(string_column(*table, "cell"), (std::vector<std::string>{"cell_1", "0"}));
    EXPECT_EQ(string_column(*table, "gene"), (std::vector<std::string>{"A", "B"}));
    EXPECT_EQ(string_column(*table, "ncv_color"),
              (std::vector<std::string>{"#FF0000", "#00FF00"}));
    EXPECT_EQ(double_column(*table, "x"), (std::vector<double>{1.0, 2.0}));
    EXPECT_EQ(double_column(*table, "z"), (std::vector<double>{10.0, 20.0}));
    EXPECT_EQ(double_column(*table, "confidence"), (std::vector<double>{0.95, 0.4}));
    EXPECT_EQ(double_column(*table, "assignment_confidence"),
              (std::vector<double>{0.9, 0.75}));
    EXPECT_EQ(int32_column(*table, "cluster"), (std::vector<int32_t>{3, 0}));
    EXPECT_EQ(bool_column(*table, "is_noise"), (std::vector<bool>{false, true}));
}

TEST_F(Cov4OutputFiles, SaveSegmentedDfParquetMinimal2D) {
    baysor::MoleculeData data;
    data.x = {1.0, 2.0};
    data.y = {3.0, 4.0};
    data.gene = {0, 5};
    data.gene_names = {"A"};

    std::vector<int> assignment = {0, 2};
    const std::string out = path("molecules_min.parquet");
    baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Parquet, out);

    auto table = read_parquet(out);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(table->num_rows(), 2);
    // No z/confidence/cluster/ncv_color/assignment_confidence columns.
    EXPECT_EQ(field_names(*table),
              (std::vector<std::string>{"cell", "gene", "x", "y", "is_noise"}));
    // Out-of-range gene id falls back to the numeric id.
    EXPECT_EQ(string_column(*table, "gene"), (std::vector<std::string>{"0", "5"}));
    EXPECT_EQ(string_column(*table, "cell"), (std::vector<std::string>{"0", "cell_2"}));
    EXPECT_EQ(bool_column(*table, "is_noise"), (std::vector<bool>{true, false}));
}

// The Parquet molecule table gets the same column, and `is_noise` stays last.
TEST_F(Cov4OutputFiles, SaveSegmentedDfParquetWritesPriorSegmentation) {
    baysor::MoleculeData data;
    data.x = {1.0, 2.0, 3.0};
    data.y = {4.0, 5.0, 6.0};
    data.gene = {1, 1, 2};
    data.gene_names = {"A", "B"};
    data.prior_segmentation = {2, 0, 1};

    std::vector<int> assignment = {1, 0, 2};
    std::vector<std::uint32_t> ncv_color = {0xff0000u, 0x00ff00u, 0x0000ffu};
    std::vector<double> assign_conf = {0.9, 0.75, 0.8};
    std::vector<int> cluster = {3, 0, 3};

    const std::string out = path("molecules_prior.parquet");
    baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Parquet, out,
                                      &ncv_color, &assign_conf, &cluster);

    auto table = read_parquet(out);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(field_names(*table),
              (std::vector<std::string>{"cell", "gene", "x", "y", "cluster",
                                        "ncv_color", "assignment_confidence",
                                        "prior_segmentation", "is_noise"}));
    EXPECT_EQ(int32_column(*table, "prior_segmentation"),
              (std::vector<int32_t>{2, 0, 1}));
    EXPECT_EQ(bool_column(*table, "is_noise"), (std::vector<bool>{false, true, false}));
}

// ============================================================================
// save_cell_stats_rows (CSV + Parquet, from the run's matrix)
// ============================================================================

TEST_F(Cov4OutputFiles, SaveCellStatDfCsvWritesHeaderAndRows) {
    Eigen::MatrixXd stats(2, 3);
    stats << 1.5, 2.0, 3.0,
             4.0, 5.0, 6.5;
    std::vector<std::string> cells = {"cell_1", "cell_2"};
    std::vector<std::string> cols = {"area", "density", "elongation"};

    const std::string out = path("stats.csv");
    baysor_test::MatrixCellStatsRows rows(stats, cells);
    baysor::save_cell_stats_rows(rows, cols, baysor::OutputStyle::Legacy, out);
    EXPECT_EQ(read_text_file(out),
              "cell,area,density,elongation,qc_flags\n"
              "cell_1,1.5,2,3,\n"
              "cell_2,4,5,6.5,\n");

    // Empty (zero-row) table writes only the header.
    Eigen::MatrixXd empty_stats(0, 2);
    const std::vector<std::string> no_names;
    const std::string out_empty = path("stats_empty.csv");
    baysor_test::MatrixCellStatsRows empty_rows(empty_stats, no_names);
    baysor::save_cell_stats_rows(empty_rows, {"area", "density"}, baysor::OutputStyle::Legacy,
                                 out_empty);
    EXPECT_EQ(read_text_file(out_empty), "cell,area,density,qc_flags\n");
}

TEST_F(Cov4OutputFiles, SaveCellStatDfParquetWritesColumns) {
    Eigen::MatrixXd stats(2, 2);
    stats << 10.0, 0.5,
             20.0, 1.5;
    std::vector<std::string> cells = {"cell_1", "cell_2"};
    std::vector<std::string> cols = {"area", "density"};

    const std::string out = path("cells.parquet");
    baysor_test::MatrixCellStatsRows rows(stats, cells);
    baysor::save_cell_stats_rows(rows, cols, baysor::OutputStyle::Parquet, out);

    auto table = read_parquet(out);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(table->num_rows(), 2);
    EXPECT_EQ(field_names(*table),
              (std::vector<std::string>{"cell", "area", "density", "qc_flags"}));
    EXPECT_EQ(string_column(*table, "cell"), cells);
    EXPECT_EQ(double_column(*table, "area"), (std::vector<double>{10.0, 20.0}));
    EXPECT_EQ(double_column(*table, "density"), (std::vector<double>{0.5, 1.5}));
}

// ============================================================================
// save_matrix_to_tsv
// ============================================================================

TEST_F(Cov4OutputFiles, SaveMatrixToTsvWritesDenseGeneRows) {
    // 3 cells x 2 genes; cell c2 is empty (no counts at all).
    Eigen::SparseMatrix<float, Eigen::RowMajor, int> matrix(3, 2);
    std::vector<Eigen::Triplet<float>> trips = {{0, 0, 2.0f}, {2, 1, 5.0f}};
    matrix.setFromTriplets(trips.begin(), trips.end());
    matrix.makeCompressed();

    std::vector<std::string> genes = {"G1", "G2"};
    std::vector<std::string> cells = {"c1", "c2", "c3"};

    const std::string out = path("counts.tsv");
    baysor_test::MatrixCountRows<decltype(matrix)> rows(matrix);
    baysor::save_matrix_rows_to_tsv(rows, matrix.rows(), static_cast<int>(matrix.cols()),
                                    genes, cells, out);
    EXPECT_EQ(read_text_file(out),
              "gene\tc1\tc2\tc3\n"
              "G1\t2\t0\t0\n"
              "G2\t0\t0\t5\n");
}

TEST_F(Cov4OutputFiles, SaveMatrixToTsvRejectsMismatchedNames) {
    Eigen::SparseMatrix<float, Eigen::RowMajor, int> matrix(2, 1);
    matrix.insert(0, 0) = 1.0f;
    matrix.makeCompressed();

    const std::string out = path("counts_bad.tsv");
    {
        baysor_test::MatrixCountRows<decltype(matrix)> rows(matrix);
        EXPECT_THROW_MSG(baysor::save_matrix_rows_to_tsv(rows, 2, 1, {"G1", "G2"}, {"c1", "c2"}, out),
                         std::runtime_error, "save_matrix_to_tsv: gene_names length mismatch");
    }
    {
        baysor_test::MatrixCountRows<decltype(matrix)> rows(matrix);
        EXPECT_THROW_MSG(baysor::save_matrix_rows_to_tsv(rows, 2, 1, {"G1"}, {"c1", "c2", "c3"}, out),
                         std::runtime_error, "save_matrix_to_tsv: cell_names length mismatch");
    }
    // Unwritable target (parent directory does not exist).
    {
        baysor_test::MatrixCountRows<decltype(matrix)> rows(matrix);
        EXPECT_THROW_MSG(baysor::save_matrix_rows_to_tsv(rows, 2, 1, {"G1"}, {"c1", "c2"},
                                                         path("no_such_dir/counts.tsv")),
                         std::runtime_error, "save_matrix_to_tsv: cannot open");
    }
}

// ============================================================================
// save_polygons_geojson
// ============================================================================

TEST_F(Cov4OutputFiles, SavePolygonsGeoJsonGeometryCollection) {
    auto coll = baysor_test::triangle_polygon(1);
    const std::string out = path("geom.json");
    baysor::save_polygons_geojson(coll, out, baysor::PolygonFormat::GeometryCollection);

    auto json = nlohmann::json::parse(read_text_file(out));
    EXPECT_EQ(json["type"], "GeometryCollection");
    ASSERT_TRUE(json.contains("geometries"));
    ASSERT_EQ(json["geometries"].size(), 1u);
    EXPECT_EQ(json["geometries"][0]["type"], "Polygon");
    EXPECT_EQ(json["geometries"][0]["cell"], "cell_1");
    // Ring is closed by appending the first vertex.
    EXPECT_EQ(json["geometries"][0]["coordinates"][0].size(), 4u);
    EXPECT_FALSE(json.contains("features"));
}

TEST_F(Cov4OutputFiles, SavePolygonsGeoJsonSkipsTinyFeaturesAndRingsAreClosed) {
    baysor::PolygonCollection coll;
    Eigen::MatrixXd tiny(2, 2);  // only 2 vertices -> skipped in FeatureCollection
    tiny << 0.0, 1.0,
            0.0, 1.0;
    coll.push_back(baysor_test::cell_polygon(1, tiny));
    Eigen::MatrixXd open_tri(2, 3);
    open_tri << 0.0, 1.0, 0.0,
                0.0, 0.0, 1.0;
    coll.push_back(baysor_test::cell_polygon(2, open_tri));
    Eigen::MatrixXd closed(2, 4);  // last vertex equals first -> not closed again
    closed << 0.0, 1.0, 1.0, 0.0,
              0.0, 0.0, 1.0, 0.0;
    coll.push_back(baysor_test::cell_polygon(3, closed));

    const std::string out = path("features.json");
    baysor::save_polygons_geojson(coll, out, baysor::PolygonFormat::FeatureCollection);

    auto json = nlohmann::json::parse(read_text_file(out));
    EXPECT_EQ(json["type"], "FeatureCollection");
    ASSERT_EQ(json["features"].size(), 2u);  // tiny feature skipped
    int n_open = 0, n_closed = 0;
    for (const auto& feat : json["features"]) {
        const std::string id = feat["id"];
        const auto& ring = feat["geometry"]["coordinates"][0];
        if (id == "cell_2") {
            n_open++;
            EXPECT_EQ(ring.size(), 4u);  // 3 + appended first vertex
        } else if (id == "cell_3") {
            n_closed++;
            EXPECT_EQ(ring.size(), 4u);  // already closed, no duplicate appended
        }
    }
    EXPECT_EQ(n_open, 1);
    EXPECT_EQ(n_closed, 1);
}

TEST_F(Cov4OutputFiles, SavePolygonsGeoJsonNoOpFormatsWriteNothing) {
    auto coll = baysor_test::triangle_polygon(1);
    for (const char* name : {"none.json", "none_upper.json"}) {
        const std::string none_out = path(name);
        baysor::save_polygons_geojson(coll, none_out, baysor::PolygonFormat::None);
        EXPECT_FALSE(fs::exists(none_out));
    }

    const std::string empty_out = path("empty.json");
    baysor::save_polygons_geojson(baysor::PolygonCollection{}, empty_out,
                                  baysor::PolygonFormat::FeatureCollection);
    EXPECT_FALSE(fs::exists(empty_out));
}

// ============================================================================
// save_polygons_geoparquet
// ============================================================================

TEST_F(Cov4OutputFiles, SavePolygonsGeoParquetSkipsDegenerate) {
    baysor::PolygonCollection coll;
    Eigen::MatrixXd tri(2, 3);
    tri << 0.0, 1.0, 0.0,
           0.0, 0.0, 1.0;
    coll.push_back(baysor_test::cell_polygon(7, tri));
    Eigen::MatrixXd bad(3, 3);  // not a 2 x n polygon -> dropped
    bad.setZero();
    coll.push_back(baysor_test::cell_polygon(8, bad));

    const std::string out = path("boundaries.parquet");
    baysor::save_polygons_geoparquet(coll, out, "geom");

    auto table = read_parquet(out);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(table->num_rows(), 1);
    EXPECT_EQ(field_names(*table), (std::vector<std::string>{"cell", "n_vertices", "geom"}));

    auto cells = string_column(*table, "cell");
    auto n_vertices = int32_column(*table, "n_vertices");
    ASSERT_EQ(cells.size(), 1u);
    EXPECT_EQ(cells[0], "cell_7");
    EXPECT_EQ(n_vertices[0], 3);

    // WKB geometry: little-endian polygon with one ring.
    int geom_idx = table->schema()->GetFieldIndex("geom");
    auto geom = std::static_pointer_cast<arrow::BinaryArray>(
        table->column(geom_idx)->chunk(0));
    ASSERT_GE(geom->length(), 1);
    for (int64_t i = 0; i < geom->length(); ++i) {
        auto bytes = geom->GetView(i);
        ASSERT_GE(bytes.size(), 9u);
        EXPECT_EQ(static_cast<uint8_t>(bytes[0]), 1u);  // little endian
        uint32_t type = 0;
        std::memcpy(&type, bytes.data() + 1, 4);
        EXPECT_EQ(type, 3u);  // Polygon
        uint32_t n_rings = 0;
        std::memcpy(&n_rings, bytes.data() + 5, 4);
        EXPECT_EQ(n_rings, 1u);
    }

    // GeoParquet metadata names the custom geometry column.
    const std::string geo = parquet_footer_kv(out, "geo");
    EXPECT_NE(geo.find("\"primary_column\":\"geom\""), std::string::npos);
    EXPECT_NE(geo.find("\"encoding\":\"WKB\""), std::string::npos);

    // The default call writes the same layout with its own column name.
    const std::string default_out = path("boundaries_default.parquet");
    baysor::save_polygons_geoparquet(coll, default_out);
    auto default_table = read_parquet(default_out);
    ASSERT_NE(default_table, nullptr);
    EXPECT_EQ(field_names(*default_table),
              (std::vector<std::string>{"cell", "n_vertices", "geometry"}));
    EXPECT_EQ(int32_column(*default_table, "n_vertices"), (std::vector<int32_t>{3}));
    EXPECT_NE(parquet_footer_kv(default_out, "geo").find("\"primary_column\":\"geometry\""),
              std::string::npos);
}

// The polygon files are streamed in record batches: a file above one batch
// (65,536 polygons, the old single Arrow binary array held about 3.2 M of the
// 40-vertex `smooth` polygons before it threw) keeps every row, and the 3D
// file above 2 GiB of WKB is no longer one array.
TEST_F(Cov4OutputFiles, SavePolygonsGeoParquetStreamsRecordBatches) {
    constexpr int k_cells = 70000;  // above one batch of 65,536
    baysor::PolygonCollection coll;
    Eigen::MatrixXd tri(2, 3);
    tri << 0.0, 1.0, 0.0,
           0.0, 0.0, 1.0;
    coll.reserve(static_cast<std::size_t>(k_cells));
    for (int i = 0; i < k_cells; ++i) {
        coll.push_back(baysor_test::cell_polygon(i + 1, tri));
    }

    const std::string out = path("batched.parquet");
    baysor::save_polygons_geoparquet(coll, out, "geom");
    auto table = read_parquet(out);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(table->num_rows(), static_cast<int64_t>(k_cells));
    EXPECT_EQ(field_names(*table), (std::vector<std::string>{"cell", "n_vertices", "geom"}));
    // More than one record batch, hence more than one row group.
    auto infile = unwrap_arrow(arrow::io::ReadableFile::Open(out));
    auto pq_reader = parquet::ParquetFileReader::Open(infile);
    EXPECT_GE(pq_reader->metadata()->num_row_groups(), 2);
    const auto cells = table->GetColumnByName("cell");
    ASSERT_NE(cells, nullptr);
    int64_t rows = 0, vertices = 0;
    for (const auto& chunk : cells->chunks()) rows += chunk->length();
    for (const auto& chunk : table->GetColumnByName("n_vertices")->chunks()) {
        const auto& n = static_cast<const arrow::Int32Array&>(*chunk);
        for (int64_t i = 0; i < n.length(); ++i) vertices += n.Value(i);
    }
    EXPECT_EQ(rows, static_cast<int64_t>(k_cells));
    EXPECT_EQ(vertices, 3 * static_cast<int64_t>(k_cells));
    EXPECT_NE(parquet_footer_kv(out, "geo").find("\"primary_column\":\"geom\""), std::string::npos);

    // The 3D file: two z layers of the same size span more than two batches.
    baysor::OutputPaths paths;
    paths.polygons_2d = path("batched_2d.parquet");
    paths.polygons_3d = path("batched_3d.parquet");
    baysor::PolygonStack stack = {{"2d", baysor_test::triangle_polygon(2)}, {"z0", coll}, {"z1", coll}};
    baysor::save_polygon_stack_geoparquet(stack, paths, "geom");
    auto t3d = read_parquet(paths.polygons_3d);
    ASSERT_NE(t3d, nullptr);
    EXPECT_EQ(t3d->num_rows(), 2 * static_cast<int64_t>(k_cells));
    EXPECT_EQ(field_names(*t3d), (std::vector<std::string>{"cell", "layer", "n_vertices", "geom"}));
    auto t2d = read_parquet(paths.polygons_2d);
    ASSERT_NE(t2d, nullptr);
    EXPECT_EQ(t2d->num_rows(), 1);
}

TEST_F(Cov4OutputFiles, SavePolygonsGeoParquetWritesNothingWithoutValidCells) {
    Eigen::MatrixXd bad(3, 3);
    bad.setZero();
    baysor::PolygonCollection only_bad;
    only_bad.push_back(baysor_test::cell_polygon(8, bad));

    const std::string out = path("nothing.parquet");
    baysor::save_polygons_geoparquet(only_bad, out);
    EXPECT_FALSE(fs::exists(out));

    const std::string out_empty = path("empty.parquet");
    baysor::save_polygons_geoparquet(baysor::PolygonCollection{}, out_empty);
    EXPECT_FALSE(fs::exists(out_empty));
}

// ============================================================================
// save_polygon_stack_geojson / save_polygon_stack_geoparquet
// ============================================================================

TEST_F(Cov4OutputFiles, SavePolygonStackGeoJsonWrites2dAnd3dOutputs) {
    auto coll2d = baysor_test::triangle_polygon(2);
    auto coll_z = baysor_test::triangle_polygon(3);

    baysor::OutputPaths paths;
    paths.polygons_2d = path("stack_2d.json");
    paths.polygons_3d = path("stack_3d.json");
    baysor::PolygonStack stack = {{"2d", coll2d}, {"z0", coll_z}};
    baysor::save_polygon_stack_geojson(stack, paths, baysor::PolygonFormat::FeatureCollection);

    auto j2d = nlohmann::json::parse(read_text_file(paths.polygons_2d));
    EXPECT_EQ(j2d["type"], "FeatureCollection");
    EXPECT_EQ(j2d["features"][0]["id"], "cell_2");

    auto j3d = nlohmann::json::parse(read_text_file(paths.polygons_3d));
    ASSERT_TRUE(j3d.contains("z0"));
    EXPECT_EQ(j3d["z0"]["type"], "FeatureCollection");
    EXPECT_EQ(j3d["z0"]["features"][0]["id"], "cell_3");
}

TEST_F(Cov4OutputFiles, SavePolygonStackGeoJsonEdgeCases) {
    auto coll2d = baysor_test::triangle_polygon(2);

    // 2D-only stack: 3D file must not be created.
    baysor::OutputPaths only2d;
    only2d.polygons_2d = path("only2d.json");
    only2d.polygons_3d = path("only2d_3d.json");
    baysor::save_polygon_stack_geojson({{"2d", coll2d}}, only2d,
                                       baysor::PolygonFormat::FeatureCollection);
    EXPECT_TRUE(fs::exists(only2d.polygons_2d));
    EXPECT_FALSE(fs::exists(only2d.polygons_3d));

    // Empty stack and format "none" write nothing at all.
    baysor::OutputPaths noop;
    noop.polygons_2d = path("noop_2d.json");
    noop.polygons_3d = path("noop_3d.json");
    baysor::save_polygon_stack_geojson({}, noop, baysor::PolygonFormat::FeatureCollection);
    EXPECT_FALSE(fs::exists(noop.polygons_2d));
    EXPECT_FALSE(fs::exists(noop.polygons_3d));
    baysor::save_polygon_stack_geojson({{"2d", coll2d}}, noop, baysor::PolygonFormat::None);
    EXPECT_FALSE(fs::exists(noop.polygons_2d));
    EXPECT_FALSE(fs::exists(noop.polygons_3d));
}

TEST_F(Cov4OutputFiles, SavePolygonStackGeoParquetSplitsLayers) {
    auto coll2d = baysor_test::triangle_polygon(2);
    auto coll_z = baysor_test::triangle_polygon(3);
    Eigen::MatrixXd bad(3, 3);
    bad.setZero();
    coll_z.push_back(baysor_test::cell_polygon(4, bad));

    baysor::OutputPaths paths;
    paths.polygons_2d = path("stack_2d.parquet");
    paths.polygons_3d = path("stack_3d.parquet");
    baysor::PolygonStack stack = {{"2d", coll2d}, {"z0", coll_z}};
    baysor::save_polygon_stack_geoparquet(stack, paths, "geom");

    auto t2d = read_parquet(paths.polygons_2d);
    ASSERT_NE(t2d, nullptr);
    EXPECT_EQ(t2d->num_rows(), 1);
    EXPECT_EQ(string_column(*t2d, "cell"), (std::vector<std::string>{"cell_2"}));
    EXPECT_NE(parquet_footer_kv(paths.polygons_2d, "geo")
                  .find("\"primary_column\":\"geom\""),
              std::string::npos);

    auto t3d = read_parquet(paths.polygons_3d);
    ASSERT_NE(t3d, nullptr);
    EXPECT_EQ(t3d->num_rows(), 1);  // degenerate cell dropped
    EXPECT_EQ(field_names(*t3d),
              (std::vector<std::string>{"cell", "layer", "n_vertices", "geom"}));
    EXPECT_EQ(string_column(*t3d, "cell"), (std::vector<std::string>{"cell_3"}));
    EXPECT_EQ(string_column(*t3d, "layer"), (std::vector<std::string>{"z0"}));
}

TEST_F(Cov4OutputFiles, SavePolygonStackGeoParquetEdgeCases) {
    auto coll2d = baysor_test::triangle_polygon(2);

    // 2D-only stack: no 3D parquet output.
    baysor::OutputPaths only2d;
    only2d.polygons_2d = path("p_only2d.parquet");
    only2d.polygons_3d = path("p_only2d_3d.parquet");
    baysor::save_polygon_stack_geoparquet({{"2d", coll2d}}, only2d);
    EXPECT_TRUE(fs::exists(only2d.polygons_2d));
    EXPECT_FALSE(fs::exists(only2d.polygons_3d));

    // Empty stack writes nothing.
    baysor::OutputPaths noop;
    noop.polygons_2d = path("p_noop_2d.parquet");
    noop.polygons_3d = path("p_noop_3d.parquet");
    baysor::save_polygon_stack_geoparquet({}, noop);
    EXPECT_FALSE(fs::exists(noop.polygons_2d));
    EXPECT_FALSE(fs::exists(noop.polygons_3d));
}

// ============================================================================
// save_matrix_to_loom (HDF5)
// ============================================================================

TEST_F(Cov4OutputFiles, SaveLoomWithColAttrsWritesStringAndDoubleDatasets) {
    // Row-major cells x genes; cell 2 is empty (all-zero row).
    Eigen::SparseMatrix<float, Eigen::RowMajor> matrix(2, 3);
    std::vector<Eigen::Triplet<float>> trips = {{0, 0, 2.0f}, {0, 2, 5.0f}};
    matrix.setFromTriplets(trips.begin(), trips.end());
    matrix.makeCompressed();

    std::vector<std::string> genes = {"G1", "G2", "G3"};
    std::vector<std::string> cells = {"cell_1", "cell_2"};
    baysor::LoomColAttrs col_attrs;
    col_attrs["ncv_color"] = std::vector<std::string>{"#aabbcc", "#ddeeff"};
    col_attrs["confidence"] = std::vector<double>{0.9, 0.1};

    const std::string out = path("counts.loom");
    baysor_test::MatrixCountRows<decltype(matrix)> rows(matrix);
    baysor::save_matrix_rows_to_loom(rows, {}, matrix.rows(), static_cast<int>(matrix.cols()),
                                     genes, cells, out, col_attrs);

    baysor_test::H5Handle fid = baysor_test::h5_open(out);
    ASSERT_GE(fid.id, 0);
    EXPECT_EQ(h5_strings(fid, "/attrs/LOOM_SPEC_VERSION"),
              std::vector<std::string>{"3.0.0"});
    EXPECT_EQ(h5_strings(fid, "/row_attrs/Name"), genes);
    EXPECT_EQ(h5_strings(fid, "/col_attrs/Name"), cells);
    EXPECT_EQ(h5_strings(fid, "/col_attrs/ncv_color"),
              (std::vector<std::string>{"#aabbcc", "#ddeeff"}));
    EXPECT_EQ(h5_numbers<double>(fid, "/col_attrs/confidence"),
              (std::vector<double>{0.9, 0.1}));
    EXPECT_EQ(h5_numbers<double>(fid, "/col_attrs/CellID"),
              (std::vector<double>{1.0, 2.0}));

    // Loom matrix is stored genes x cells; the empty cell is an all-zero column.
    const auto m = h5_read_matrix(fid);
    EXPECT_EQ(m.rows, 3u);
    EXPECT_EQ(m.cols, 2u);
    EXPECT_EQ(m.values, (std::vector<float>{2.0f, 0.0f,
                                            0.0f, 0.0f,
                                            5.0f, 0.0f}));
}

TEST_F(Cov4OutputFiles, SaveLoomColMajorOverloadWithColAttrs) {
    Eigen::SparseMatrix<float> matrix(2, 3);  // column-major cells x genes
    std::vector<Eigen::Triplet<float>> trips = {{1, 1, 7.0f}};
    matrix.setFromTriplets(trips.begin(), trips.end());
    matrix.makeCompressed();

    baysor::LoomColAttrs col_attrs;
    col_attrs["ncv_color"] = std::vector<std::string>{"x", "y"};

    const std::string out = path("counts_cm.loom");
    baysor::save_matrix_to_loom(matrix, {"G1", "G2", "G3"}, {"c1", "c2"}, out, col_attrs);

    baysor_test::H5Handle fid = baysor_test::h5_open(out);
    ASSERT_GE(fid.id, 0);
    EXPECT_EQ(h5_strings(fid, "/col_attrs/ncv_color"),
              (std::vector<std::string>{"x", "y"}));
    // Gene G2 in cell c2 only.
    const auto m = h5_read_matrix(fid);
    EXPECT_EQ(m.rows, 3u);
    EXPECT_EQ(m.cols, 2u);
    EXPECT_EQ(m.values, (std::vector<float>{0.0f, 0.0f,
                                            0.0f, 7.0f,
                                            0.0f, 0.0f}));
}

TEST_F(Cov4OutputFiles, SaveLoomRejectsMismatchedNames) {
    Eigen::SparseMatrix<float> matrix(2, 3);
    matrix.insert(0, 0) = 1.0f;
    matrix.makeCompressed();

    const std::string out = path("bad.loom");
    EXPECT_THROW_MSG(baysor::save_matrix_to_loom(matrix, {"G1", "G2"}, {"c1", "c2"}, out),
                     std::runtime_error, "gene_names length mismatch");
    EXPECT_THROW_MSG(baysor::save_matrix_to_loom(matrix, {"G1", "G2", "G3"}, {"c1", "c2", "c3"}, out),
                     std::runtime_error, "cell_names length mismatch");
    baysor::LoomColAttrs short_attr;
    short_attr["confidence"] = std::vector<double>{0.5};
    EXPECT_THROW(baysor::save_matrix_to_loom(matrix, {"G1", "G2", "G3"}, {"c1", "c2"}, path("bad_attr.loom"),
                                             short_attr),
                 std::runtime_error);
}

// The in-memory 10x writer: shape (genes x cells), one data value per nonzero
// and one name per gene.
TEST_F(Cov4OutputFiles, SaveMatrixTo10xH5WritesExpectedStructure) {
    Eigen::SparseMatrix<float, Eigen::RowMajor> matrix(2, 3);  // cells x genes
    std::vector<Eigen::Triplet<float>> trips = {{0, 0, 2.0f}, {0, 2, 5.0f}, {1, 1, 7.0f}};
    matrix.setFromTriplets(trips.begin(), trips.end());
    matrix.makeCompressed();

    const std::string out = path("counts.h5");
    baysor_test::MatrixCountRows<decltype(matrix)> rows(matrix);
    baysor::save_matrix_rows_to_10x_h5(rows, matrix.nonZeros(), matrix.rows(),
                                       static_cast<int>(matrix.cols()),
                                       {"G1", "G2", "G3"}, {"cell_1", "cell_2"}, out);

    baysor_test::H5Handle fid = baysor_test::h5_open(out);
    ASSERT_GE(fid.id, 0);
    EXPECT_EQ(h5_numbers<std::int64_t>(fid, "/matrix/shape"), (std::vector<std::int64_t>{3, 2}));
    EXPECT_EQ(h5_dims(fid, "/matrix/data"), (std::vector<hsize_t>{3}));
    EXPECT_EQ(h5_dims(fid, "/matrix/features/name"), (std::vector<hsize_t>{3}));
}

// ============================================================================
// Parquet writer error paths
// ============================================================================

TEST_F(Cov4OutputFiles, ParquetOpenFailureThrowsRuntimeError) {
    Eigen::MatrixXd stats(1, 1);
    stats << 1.0;
    const std::vector<std::string> cells{"c1"};
    baysor_test::MatrixCellStatsRows rows(stats, cells);
    EXPECT_THROW_MSG(baysor::save_cell_stats_rows(rows, {"area"}, baysor::OutputStyle::Parquet,
                                                  path("no_such_dir/cells.parquet")),
                     std::runtime_error,
                     "Could not write '" + path("no_such_dir/cells.parquet") + "': Open parquet output");
}

#ifndef _WIN32
TEST_F(Cov4OutputFiles, ParquetMidStreamWriteFailureThrowsRuntimeError) {
    // Cap the file size so the header write succeeds but a later write fails:
    // this exercises the arrow_check() error path (a failure during
    // FileWriter::Open itself would take the arrow_unwrap path instead).
    ScopedFileSizeLimit limit(4096);
    if (!limit.ok()) {
        GTEST_SKIP() << "cannot lower RLIMIT_FSIZE in this process";
    }

    // Random doubles do not compress away, so the parquet file is far larger
    // than the 4 KiB cap.
    Eigen::MatrixXd stats(5000, 1);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (int r = 0; r < 5000; ++r) stats(r, 0) = dist(rng);
    std::vector<std::string> cells(5000, "cell");

    const std::string out = path("too_big.parquet");
    baysor_test::MatrixCellStatsRows rows(stats, cells);
    try {
        baysor::save_cell_stats_rows(rows, {"area"}, baysor::OutputStyle::Parquet, out);
        FAIL() << "expected std::runtime_error once the file-size limit is hit";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        // Failure happened after the writer was opened -> arrow_check() path.
        EXPECT_EQ(msg.find("Open parquet"), std::string::npos) << msg;
        EXPECT_NE(msg.find("IOError"), std::string::npos) << msg;
        EXPECT_NE(msg.find("parquet"), std::string::npos) << msg;
    }
}
#endif  // !_WIN32

namespace {

/// Rows of a cells x genes matrix as a streaming source.
class MatrixRows : public baysor::CountMatrixRowSource {
public:
    explicit MatrixRows(const Eigen::SparseMatrix<float, Eigen::RowMajor>& m) : m_(m) {}
    bool next() override {
        if (at_ >= m_.rows()) return false;
        row_.cell = static_cast<std::int32_t>(at_) + 1;
        row_.genes.clear();
        row_.values.clear();
        for (Eigen::SparseMatrix<float, Eigen::RowMajor>::InnerIterator it(m_, at_); it; ++it) {
            row_.genes.push_back(static_cast<std::int32_t>(it.col()));
            row_.values.push_back(it.value());
        }
        ++at_;
        return true;
    }
    const baysor::CountMatrixRow& row() const override { return row_; }

private:
    const Eigen::SparseMatrix<float, Eigen::RowMajor>& m_;
    Eigen::Index at_ = 0;
    baysor::CountMatrixRow row_;
};

}  // namespace

// WRITE-1 / WRITE-18: the streaming 10x writer gives the same arrays from a
// matrix row source and from a hand-written source, with empty rows at the
// start, in the middle and at the end, and cell counts around the 65,536
// entries of its `indptr` block.
TEST_F(Cov4OutputFiles, StreamedTenXMatrixMatchesTheMatrixRowSource) {
    for (const int n_cells : {3, 65535, 65536, 70001}) {
        const int n_genes = 5;
        std::vector<Eigen::Triplet<float>> triplets;
        for (int cell = 0; cell < n_cells; ++cell) {
            const bool empty = cell == 0 || cell == n_cells - 1 || cell == n_cells / 2;
            if (empty) continue;
            triplets.emplace_back(cell, cell % n_genes, static_cast<float>(1 + cell % 7));
            if (cell % 3 == 0) triplets.emplace_back(cell, (cell + 2) % n_genes, 2.0f);
        }
        Eigen::SparseMatrix<float, Eigen::RowMajor> matrix(n_cells, n_genes);
        matrix.setFromTriplets(triplets.begin(), triplets.end());
        matrix.makeCompressed();
        std::vector<std::string> genes, cells;
        for (int g = 0; g < n_genes; ++g) genes.push_back("G" + std::to_string(g));
        for (int c = 0; c < n_cells; ++c) cells.push_back("cell_" + std::to_string(c + 1));

        const std::string dense = path("matrix_rows_" + std::to_string(n_cells) + ".h5");
        const std::string streamed = path("streamed_" + std::to_string(n_cells) + ".h5");
        baysor_test::MatrixCountRows<decltype(matrix)> matrix_rows(matrix);
        baysor::save_matrix_rows_to_10x_h5(matrix_rows, matrix.nonZeros(), n_cells, n_genes,
                                           genes, cells, dense);
        MatrixRows rows(matrix);
        baysor::save_matrix_rows_to_10x_h5(rows, matrix.nonZeros(), n_cells, n_genes, genes, cells,
                                           streamed);

        hid_t a = H5Fopen(dense.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        hid_t b = H5Fopen(streamed.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        ASSERT_GE(a, 0);
        ASSERT_GE(b, 0);
        const auto indptr = h5_numbers<std::int64_t>(b, "matrix/indptr", H5T_NATIVE_INT64);
        ASSERT_EQ(indptr.size(), static_cast<std::size_t>(n_cells) + 1) << n_cells;
        EXPECT_EQ(indptr.front(), 0) << n_cells;
        EXPECT_EQ(indptr.back(), matrix.nonZeros()) << n_cells;
        EXPECT_EQ(indptr, h5_numbers<std::int64_t>(a, "matrix/indptr", H5T_NATIVE_INT64))
            << n_cells;
        EXPECT_EQ(h5_numbers<std::int32_t>(a, "matrix/indices", H5T_NATIVE_INT32),
                  h5_numbers<std::int32_t>(b, "matrix/indices", H5T_NATIVE_INT32))
            << n_cells;
        EXPECT_EQ(h5_numbers<std::int32_t>(a, "matrix/data", H5T_NATIVE_INT32),
                  h5_numbers<std::int32_t>(b, "matrix/data", H5T_NATIVE_INT32))
            << n_cells;
        EXPECT_EQ(h5_numbers<std::int64_t>(a, "matrix/shape", H5T_NATIVE_INT64),
                  h5_numbers<std::int64_t>(b, "matrix/shape", H5T_NATIVE_INT64))
            << n_cells;
        H5Fclose(a);
        H5Fclose(b);
    }
}

namespace {

std::vector<std::int64_t> parquet_row_groups(const std::string& file) {
    const auto reader = parquet::ParquetFileReader::OpenFile(file);
    std::vector<std::int64_t> rows;
    for (int g = 0; g < reader->metadata()->num_row_groups(); ++g) {
        rows.push_back(reader->metadata()->RowGroup(g)->num_rows());
    }
    return rows;
}

/// `n` cells of one column, streamed in the writer's blocks.
class CountingCellRows : public baysor::CellStatsRowSource {
public:
    explicit CountingCellRows(std::int64_t n) : n_(n) {}
    bool next(std::vector<baysor::CellStatsTableRow>* rows, std::size_t max_rows) override {
        rows->clear();
        for (; at_ < n_ && rows->size() < max_rows; ++at_) {
            rows->push_back({"cell_" + std::to_string(at_ + 1), {static_cast<double>(at_)}, ""});
        }
        return !rows->empty();
    }

private:
    std::int64_t n_ = 0;
    std::int64_t at_ = 0;
};

}  // namespace

// E-26: the Parquet tables of both run modes have row groups of kParquetRowGroupRows rows: a
// table of exactly that many rows is one group, one more row opens a second group of one row.
TEST_F(Cov4OutputFiles, ParquetTablesHaveOneRowGroupLength) {
    constexpr std::int64_t k = baysor::kParquetRowGroupRows;
    ASSERT_EQ(k, 1048576);
    for (const std::int64_t n : {k, k + 1}) {
        const std::vector<std::int64_t> expected =
            n == k ? std::vector<std::int64_t>{k} : std::vector<std::int64_t>{k, 1};
        const Eigen::MatrixXd stats = Eigen::MatrixXd::Zero(n, 1);
        const std::vector<std::string> cells(static_cast<std::size_t>(n), "cell_1");
        const std::string in_memory = path("memory_" + std::to_string(n) + ".parquet");
        baysor_test::MatrixCellStatsRows matrix_rows(stats, cells);
        baysor::save_cell_stats_rows(matrix_rows, {"area"}, baysor::OutputStyle::Parquet, in_memory);
        EXPECT_EQ(parquet_row_groups(in_memory), expected) << n;

        CountingCellRows rows(n);
        const std::string streamed = path("streamed_" + std::to_string(n) + ".parquet");
        baysor::save_cell_stats_rows(rows, {"area"}, baysor::OutputStyle::Parquet, streamed);
        EXPECT_EQ(parquet_row_groups(streamed), expected) << n;
    }
}

// WRITE-10: the molecule table formats numbers with std::to_chars; the text is the stream's
// default `<<` (6 significant digits), including exponents, negative zero and NaN.
TEST_F(Cov4OutputFiles, MoleculeTableNumbersAreTheStreamText) {
    const std::vector<double> values = {1.19053e-23, 123456789.0, 0.1, -0.0, 1e+06, 999999.5,
                                        -2.5e-05, 3.0, std::numeric_limits<double>::quiet_NaN(),
                                        std::numeric_limits<double>::infinity()};
    baysor::MoleculeData data;
    data.x = values;
    data.y = values;
    data.confidence = values;
    data.gene.assign(values.size(), 1);
    data.gene_names = {"A"};
    const std::vector<int> assignment(values.size(), 1);
    const std::string out = path("numbers.csv");
    baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Legacy, out);

    std::ostringstream expected;
    expected << "cell,gene,x,y,confidence,is_noise\n";
    for (double v : values) expected << "cell_1,A," << v << ',' << v << ',' << v << ",false\n";
    EXPECT_EQ(read_text_file(out), expected.str());
}

// E-26: the molecule table of both run modes has row groups of kParquetRowGroupRows rows.
TEST_F(Cov4OutputFiles, MoleculeTableRowGroupsAtTheBoundary) {
    constexpr std::int64_t k = baysor::kParquetRowGroupRows;
    for (const std::int64_t n : {k, k + 1}) {
        baysor::MoleculeData data;
        data.x.assign(static_cast<std::size_t>(n), 1.0);
        data.y.assign(static_cast<std::size_t>(n), 2.0);
        data.gene.assign(static_cast<std::size_t>(n), 1);
        data.gene_names = {"A"};
        const std::vector<int> assignment(static_cast<std::size_t>(n), 0);
        const std::string out = path("rows_" + std::to_string(n) + ".parquet");
        baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Parquet, out);
        const std::vector<std::int64_t> expected =
            n == k ? std::vector<std::int64_t>{k} : std::vector<std::int64_t>{k, 1};
        EXPECT_EQ(parquet_row_groups(out), expected);
    }
}
