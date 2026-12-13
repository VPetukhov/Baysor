// Tests of the split run (a dataset with several tissue pieces is segmented
// one piece at a time): the merges of the per-component outputs
// (reporting/component_merge.h), the row filter of the loader, and the CLI:
// each component's outputs equal those of a separate run on its molecules,
// the merged outputs, --resume and --no-components.

#include <gtest/gtest.h>

#include <Eigen/Sparse>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <hdf5.h>
#include <parquet/arrow/writer.h>
#include <tiffio.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/platform.h"
#include "baysor/reporting/component_merge.h"
#include "baysor/reporting/output.h"
#include "test_components_helpers.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;
using baysor_test::read_text_file;
namespace fs = std::filesystem;

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

using CountMatrix = Eigen::SparseMatrix<float, Eigen::RowMajor, int>;

CountMatrix counts(int n_cells, int n_genes, const std::vector<std::tuple<int, int, float>>& entries) {
    std::vector<Eigen::Triplet<float, int>> t;
    for (const auto& [c, g, v] : entries) t.emplace_back(c, g, v);
    CountMatrix m(n_cells, n_genes);
    m.setFromTriplets(t.begin(), t.end());
    return m;
}

std::vector<std::string> h5_strings(hid_t f, const char* name) {
    hid_t ds = H5Dopen2(f, name, H5P_DEFAULT);
    hid_t space = H5Dget_space(ds);
    const auto n = static_cast<std::size_t>(H5Sget_simple_extent_npoints(space));
    hid_t type = H5Tcopy(H5T_C_S1);
    H5Tset_size(type, H5T_VARIABLE);
    H5Tset_cset(type, H5T_CSET_UTF8);
    std::vector<char*> buf(n);
    H5Dread(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
    std::vector<std::string> out(buf.begin(), buf.end());
    H5Treclaim(type, space, H5P_DEFAULT, buf.data());
    H5Tclose(type);
    H5Sclose(space);
    H5Dclose(ds);
    return out;
}

template<class T>
std::vector<T> h5_numbers(hid_t f, const char* name, hid_t type) {
    hid_t ds = H5Dopen2(f, name, H5P_DEFAULT);
    hid_t space = H5Dget_space(ds);
    std::vector<T> out(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space)));
    H5Dread(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(space);
    H5Dclose(ds);
    return out;
}

// ---------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------

TEST(ComponentMerge, CellNamesAndGeneUnion) {
    EXPECT_EQ(offset_cell_name("cell_7", 100), "cell_107");
    EXPECT_EQ(offset_cell_name("cell_7", 0), "cell_7");
    EXPECT_EQ(offset_cell_name("0", 100), "0");
    EXPECT_EQ(offset_cell_name("", 100), "");
    EXPECT_THROW(offset_cell_name("cell_x", 1), std::runtime_error);
    EXPECT_THROW(offset_cell_name("C1", 1), std::runtime_error);
    EXPECT_EQ(union_gene_names({{"B", "D"}, {"A", "B", "C"}, {}}),
              (std::vector<std::string>{"A", "B", "C", "D"}));
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

TEST(ComponentMerge, CsvTablesRenameCellsAndUniteColumns) {
    TempDir tmp("merge_csv");
    const auto a = tmp.write("a.csv", "transcript_id,cell,gene,x,y,is_noise\n"
                                      "11,cell_1,G1,1.5,2,false\n12,0,G2,3,4,true\n13,cell_2,G1,5,6,false\n");
    // Another column set (no transcript ids, a z column): the union is written.
    const auto b = tmp.write("b.csv", "cell,gene,x,y,z,is_noise\ncell_1,G3,7,8,9,0\n");
    const auto out = tmp.file("m.csv");
    EXPECT_EQ(merge_csv_tables({{a, 1, 0}, {b, 2, 2}}, out), 4);
    EXPECT_EQ(read_text_file(out),
              "transcript_id,cell,gene,x,y,z,component,is_noise\n"
              "11,cell_1,G1,1.5,2,,1,false\n12,0,G2,3,4,,1,true\n13,cell_2,G1,5,6,,1,false\n"
              ",cell_3,G3,7,8,9,2,0\n");
    // Identical headers with is_noise last (the fast path): the component
    // goes before it, is_noise stays last.
    EXPECT_EQ(merge_csv_tables({{a, 1, 0}, {a, 2, 5}}, out), 6);
    EXPECT_EQ(read_text_file(out),
              "transcript_id,cell,gene,x,y,component,is_noise\n"
              "11,cell_1,G1,1.5,2,1,false\n12,0,G2,3,4,1,true\n13,cell_2,G1,5,6,1,false\n"
              "11,cell_6,G1,1.5,2,2,false\n12,0,G2,3,4,2,true\n13,cell_7,G1,5,6,2,false\n");

    // Identical headers: only the cell field changes.
    const auto c = tmp.write("c.csv", "cell,x,qc_flags\ncell_1,1,admixed;merged_prior\ncell_2,2,\n");
    EXPECT_EQ(merge_csv_tables({{c, 3, 10}, {c, 4, 20}}, out), 4);
    EXPECT_EQ(read_text_file(out), "cell,x,qc_flags,component\ncell_11,1,admixed;merged_prior,3\ncell_12,2,,3\n"
                                   "cell_21,1,admixed;merged_prior,4\ncell_22,2,,4\n");

    const auto bad = tmp.write("bad.csv", "x,y\n1,2\n");
    EXPECT_THROW(merge_csv_tables({{bad, 1, 0}}, out), std::runtime_error);
}

TEST(ComponentMerge, ParquetTables) {
    TempDir tmp("merge_parquet");
    // Two molecule tables through the run's own writer, one without the
    // assignment confidence.
    MoleculeData d;
    d.x = {1, 2, 3};
    d.y = {4, 5, 6};
    d.gene = {1, 2, 1};
    d.gene_names = {"A", "B"};
    d.confidence = {0.5, 0.6, 0.7};
    const std::vector<double> ac = {0.9, 0.8, 0.7};
    save_molecule_table(d, {1, 0, 2}, d.gene_names, OutputStyle::Parquet, tmp.file("a.parquet"), nullptr,
                        &ac);
    save_molecule_table(d, {2, 2, 0}, d.gene_names, OutputStyle::Parquet, tmp.file("b.parquet"));
    const auto out = tmp.file("m.parquet");
    EXPECT_EQ(merge_parquet_tables({{tmp.file("a.parquet"), 1, 0}, {tmp.file("b.parquet"), 2, 5}}, out), 6);
    // Read back through the CSV-free path: the loader of the run reads Parquet.
    const auto cols = peek_table_columns(out);
    std::vector<std::string> names;
    for (const auto& c : cols) names.push_back(c.name);
    EXPECT_EQ(names, (std::vector<std::string>{"cell", "gene", "x", "y", "confidence",
                                               "assignment_confidence", "component", "is_noise"}));
    const auto cells = read_string_column(out, "cell");
    EXPECT_EQ(cells, (std::vector<std::string>{"cell_1", "0", "cell_2", "cell_7", "cell_7", "0"}));
    const auto comp = read_double_column(out, "component");
    EXPECT_EQ(comp, (std::vector<double>{1, 1, 1, 2, 2, 2}));
    const auto x = read_double_column(out, "x");
    EXPECT_EQ(x, (std::vector<double>{1, 2, 3, 1, 2, 3}));
}

// ---------------------------------------------------------------------------
// Polygons
// ---------------------------------------------------------------------------

PolygonCollection square(const std::string& cell, double x0) {
    Eigen::MatrixXd p(2, 4);
    p << x0, x0 + 1, x0 + 1, x0, 0, 0, 1, 1;
    PolygonCollection c;
    c.emplace(cell, p);
    return c;
}

/// (cell, first x) of every polygon of a collection, in file order.
std::vector<std::pair<std::string, double>> polygon_cells(const nlohmann::json& coll) {
    std::vector<std::pair<std::string, double>> out;
    if (coll.contains("features")) {
        for (const auto& f : coll["features"]) {
            EXPECT_EQ(f["id"], f["properties"]["cell"]);
            out.emplace_back(f["id"].get<std::string>(), f["geometry"]["coordinates"][0][0][0].get<double>());
        }
    } else {
        for (const auto& g : coll["geometries"]) {
            const std::string cell = g["cell"].is_string() ? g["cell"].get<std::string>()
                                                           : "cell_" + std::to_string(g["cell"].get<int>());
            out.emplace_back(cell, g["coordinates"][0][0][0].get<double>());
        }
    }
    return out;
}

TEST(ComponentMerge, GeoJsonPolygons) {
    TempDir tmp("merge_geojson");
    using Cells = std::vector<std::pair<std::string, double>>;
    for (const std::string format : {"FeatureCollection", "GeometryCollection", "GeometryCollectionLegacy"}) {
        const baysor::PolygonFormat fmt = baysor::parse_polygon_format(format);
        save_polygons_geojson(square("cell_1", 0), tmp.file("a.json"), fmt);
        save_polygons_geojson(square("cell_2", 10), tmp.file("b.json"), fmt);
        const auto out = tmp.file("m.json");
        merge_geojson_polygons({{tmp.file("a.json"), 1, 0}, {tmp.file("b.json"), 2, 3}}, out, fmt, false);
        const auto merged = nlohmann::json::parse(read_text_file(out));
        EXPECT_EQ(polygon_cells(merged), (Cells{{"cell_1", 0.0}, {"cell_5", 10.0}})) << format;
        // The layout of the writer: the one-polygon files differ only in the
        // member list.
        const auto single = nlohmann::json::parse(read_text_file(tmp.file("a.json")));
        EXPECT_EQ(merged.size(), single.size());
        EXPECT_EQ(merged["type"], single["type"]);
        if (format == "GeometryCollectionLegacy") EXPECT_TRUE(merged["geometries"][1]["cell"].is_number_integer());
    }

    // 3D stacks: layers are united, each layer keeps its components' polygons.
    OutputPaths pa, pb;
    pa.polygons_2d = tmp.file("a2.json");
    pa.polygons_3d = tmp.file("a3.json");
    pb.polygons_2d = tmp.file("b2.json");
    pb.polygons_3d = tmp.file("b3.json");
    PolygonStack a = {{"2d", square("cell_1", 0)}, {"1.5", square("cell_1", 0)}, {"2.5", square("cell_1", 0)}};
    PolygonStack b = {{"2d", square("cell_1", 5)}, {"2.5", square("cell_1", 5)}, {"3.5", square("cell_1", 5)}};
    save_polygon_stack_geojson(a, pa, baysor::PolygonFormat::FeatureCollection);
    save_polygon_stack_geojson(b, pb, baysor::PolygonFormat::FeatureCollection);
    merge_geojson_polygons({{pa.polygons_3d, 1, 0}, {pb.polygons_3d, 2, 2}}, tmp.file("m3.json"),
                           baysor::PolygonFormat::FeatureCollection, true);
    const auto merged = nlohmann::json::parse(read_text_file(tmp.file("m3.json")));
    ASSERT_EQ(merged.size(), 3u);
    EXPECT_EQ(polygon_cells(merged["1.5"]), (Cells{{"cell_1", 0.0}}));
    EXPECT_EQ(polygon_cells(merged["2.5"]), (Cells{{"cell_1", 0.0}, {"cell_3", 5.0}}));
    EXPECT_EQ(polygon_cells(merged["3.5"]), (Cells{{"cell_3", 5.0}}));
    EXPECT_EQ(merged["2.5"]["type"], "FeatureCollection");
    EXPECT_FALSE(fs::exists(tmp.file("m3.json.layer0.tmp")));
}

// ---------------------------------------------------------------------------
// Count matrices
// ---------------------------------------------------------------------------

TEST(ComponentMerge, LoomUnionGenesAndLayers) {
    TempDir tmp("merge_loom");
    // Component 1: genes A, C; component 2: genes B, C, D.
    const auto m1 = counts(2, 2, {{0, 0, 3}, {1, 1, 2}});
    const auto e1 = counts(2, 2, {{0, 0, 2.5f}, {1, 1, 1.5f}, {1, 0, 0.25f}});
    const auto m2 = counts(3, 3, {{0, 2, 1}, {2, 0, 4}});
    const auto e2 = counts(3, 3, {{0, 2, 0.5f}, {2, 0, 3.5f}});
    save_matrix_to_loom<int>(m1, {"A", "C"}, {"cell_1", "cell_2"}, tmp.file("a.loom"),
                             {{"qc_flags", std::vector<std::string>{"", "admixed"}}}, {{"expected", &e1}});
    save_matrix_to_loom<int>(m2, {"B", "C", "D"}, {"cell_1", "cell_2", "cell_3"}, tmp.file("b.loom"),
                             {{"qc_flags", std::vector<std::string>{"x", "", ""}}}, {{"expected", &e2}});
    const auto out = tmp.file("m.loom");
    merge_loom_files({{tmp.file("a.loom"), 1, 0}, {tmp.file("b.loom"), 2, 4}}, out);

    // The expected file: the same writer on the merged matrices.
    const auto m = counts(5, 4, {{0, 0, 3}, {1, 2, 2}, {2, 3, 1}, {4, 1, 4}});
    const auto e = counts(5, 4, {{0, 0, 2.5f}, {1, 2, 1.5f}, {1, 0, 0.25f}, {2, 3, 0.5f}, {4, 1, 3.5f}});
    hid_t f = H5Fopen(out.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    ASSERT_GE(f, 0);
    EXPECT_EQ(h5_strings(f, "row_attrs/Name"), (std::vector<std::string>{"A", "B", "C", "D"}));
    EXPECT_EQ(h5_strings(f, "col_attrs/Name"),
              (std::vector<std::string>{"cell_1", "cell_2", "cell_5", "cell_6", "cell_7"}));
    EXPECT_EQ(h5_strings(f, "col_attrs/qc_flags"), (std::vector<std::string>{"", "admixed", "x", "", ""}));
    EXPECT_EQ(h5_numbers<double>(f, "col_attrs/component", H5T_NATIVE_DOUBLE),
              (std::vector<double>{1, 1, 2, 2, 2}));
    EXPECT_EQ(h5_numbers<double>(f, "col_attrs/CellID", H5T_NATIVE_DOUBLE),
              (std::vector<double>{1, 2, 3, 4, 5}));
    for (const auto& [name, mat] : {std::pair<const char*, const CountMatrix*>{"matrix", &m},
                                    {"layers/expected", &e}}) {
        const auto values = h5_numbers<float>(f, name, H5T_NATIVE_FLOAT);  // genes x cells
        ASSERT_EQ(values.size(), 20u) << name;
        for (int g = 0; g < 4; ++g) {
            for (int c = 0; c < 5; ++c) {
                EXPECT_FLOAT_EQ(values[static_cast<std::size_t>(g * 5 + c)], mat->coeff(c, g)) << name << g << c;
            }
        }
    }
    H5Fclose(f);
    EXPECT_EQ(count_matrix_gene_names(out), (std::vector<std::string>{"A", "B", "C", "D"}));
}

TEST(ComponentMerge, TenxH5AndTsv) {
    TempDir tmp("merge_10x");
    const auto m1 = counts(2, 2, {{0, 0, 3}, {1, 1, 2}, {1, 0, 1}});
    const auto m2 = counts(3, 3, {{0, 2, 1}, {2, 0, 4}, {2, 1, 5}});
    save_matrix_to_10x_h5<int>(m1, {"A", "C"}, {"cell_1", "cell_2"}, tmp.file("a.h5"));
    save_matrix_to_10x_h5<int>(m2, {"B", "C", "D"}, {"cell_1", "cell_2", "cell_3"}, tmp.file("b.h5"));
    merge_10x_h5_files({{tmp.file("a.h5"), 1, 0}, {tmp.file("b.h5"), 2, 2}}, tmp.file("m.h5"));
    const auto m = counts(5, 4, {{0, 0, 3}, {1, 2, 2}, {1, 0, 1}, {2, 3, 1}, {4, 1, 4}, {4, 2, 5}});
    save_matrix_to_10x_h5<int>(m, {"A", "B", "C", "D"}, {"cell_1", "cell_2", "cell_3", "cell_4", "cell_5"},
                               tmp.file("e.h5"));
    hid_t a = H5Fopen(tmp.file("m.h5").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    hid_t b = H5Fopen(tmp.file("e.h5").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    for (const char* s : {"matrix/barcodes", "matrix/features/name", "matrix/features/id",
                          "matrix/features/feature_type"}) {
        EXPECT_EQ(h5_strings(a, s), h5_strings(b, s)) << s;
    }
    EXPECT_EQ(h5_numbers<std::int32_t>(a, "matrix/data", H5T_NATIVE_INT32),
              h5_numbers<std::int32_t>(b, "matrix/data", H5T_NATIVE_INT32));
    EXPECT_EQ(h5_numbers<std::int32_t>(a, "matrix/indices", H5T_NATIVE_INT32),
              h5_numbers<std::int32_t>(b, "matrix/indices", H5T_NATIVE_INT32));
    for (const char* s : {"matrix/indptr", "matrix/shape"}) {
        EXPECT_EQ(h5_numbers<std::int64_t>(a, s, H5T_NATIVE_INT64), h5_numbers<std::int64_t>(b, s, H5T_NATIVE_INT64))
            << s;
    }
    H5Fclose(a);
    H5Fclose(b);

    // TSV: the same writer on the merged matrix.
    save_matrix_to_tsv(m1, {"A", "C"}, {"cell_1", "cell_2"}, tmp.file("a.tsv"));
    save_matrix_to_tsv(m2, {"B", "C", "D"}, {"cell_1", "cell_2", "cell_3"}, tmp.file("b.tsv"));
    save_matrix_to_tsv(m, {"A", "B", "C", "D"}, {"cell_1", "cell_2", "cell_3", "cell_4", "cell_5"},
                       tmp.file("e.tsv"));
    merge_tsv_count_matrices({{tmp.file("a.tsv"), 1, 0}, {tmp.file("b.tsv"), 2, 2}}, tmp.file("m.tsv"));
    EXPECT_EQ(read_text_file(tmp.file("m.tsv")), read_text_file(tmp.file("e.tsv")));
}

// ---------------------------------------------------------------------------
// Loader row filter
// ---------------------------------------------------------------------------

TEST(ComponentSplit, RowFilterEqualsAFilteredTable) {
    TempDir tmp("split_filter");
    std::ofstream all(tmp.path / "all.csv"), part(tmp.path / "part.csv");
    all << "x,y,gene\n";
    part << "x,y,gene\n";
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(0, 100);
    // Gene "Only" exists only outside the kept half: the filtered load must
    // not list it (its own gene list); "Few" has 3 molecules in the kept half.
    for (int k = 0; k < 2000; ++k) {
        const double x = u(rng), y = u(rng);
        std::string gene = k % 2 ? "A" : "B";
        if (x >= 50 && k % 7 == 0) gene = "Only";
        if (x < 50 && k < 40 && k % 13 == 0) gene = "Few";
        all << x << "," << y << "," << gene << "\n";
        if (x < 50) part << x << "," << y << "," << gene << "\n";
    }
    all.close();
    part.close();
    MoleculeInputOptions opts;
    opts.min_molecules_per_gene = 4;
    MoleculeInputOptions filtered = opts;
    filtered.keep_xy = [](double x, double) { return x < 50; };
    const MoleculeData a = load_molecules(tmp.file("all.csv"), filtered);
    const MoleculeData b = load_molecules(tmp.file("part.csv"), opts);
    EXPECT_EQ(a.x, b.x);
    EXPECT_EQ(a.y, b.y);
    EXPECT_EQ(a.gene, b.gene);
    EXPECT_EQ(a.gene_names, b.gene_names);
    EXPECT_EQ(std::count(a.gene_names.begin(), a.gene_names.end(), "Only"), 0);
}

void write_xy_gene_parquet(const std::string& path, const std::vector<double>& x, const std::vector<double>& y,
                           const std::vector<std::string>& gene) {
    arrow::DoubleBuilder bx, by;
    arrow::StringBuilder bg;
    ASSERT_TRUE(bx.AppendValues(x).ok());
    ASSERT_TRUE(by.AppendValues(y).ok());
    ASSERT_TRUE(bg.AppendValues(gene).ok());
    auto table = arrow::Table::Make(
        arrow::schema({arrow::field("x", arrow::float64()), arrow::field("y", arrow::float64()),
                       arrow::field("gene", arrow::utf8())}),
        {bx.Finish().ValueOrDie(), by.Finish().ValueOrDie(), bg.Finish().ValueOrDie()});
    auto sink = arrow::io::FileOutputStream::Open(path).ValueOrDie();
    // Small row groups and batches: the filter must hold across them.
    ASSERT_TRUE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, 300).ok());
    ASSERT_TRUE(sink->Close().ok());
}

TEST(ComponentSplit, RowFilterParquetAndAtera) {
    TempDir tmp("split_filter_pq");
    std::mt19937 rng(4);
    std::uniform_real_distribution<double> u(0, 100);
    std::vector<double> x, y, px, py;
    std::vector<std::string> g, pg;
    for (int k = 0; k < 3000; ++k) {
        x.push_back(u(rng));
        y.push_back(u(rng));
        g.push_back(x.back() >= 50 && k % 5 == 0 ? "Only" : (k % 3 ? "A" : "B"));
        if (x.back() < 50) {
            px.push_back(x.back());
            py.push_back(y.back());
            pg.push_back(g.back());
        }
    }
    write_xy_gene_parquet(tmp.file("all.parquet"), x, y, g);
    write_xy_gene_parquet(tmp.file("part.parquet"), px, py, pg);
    MoleculeInputOptions opts;
    MoleculeInputOptions filtered = opts;
    filtered.keep_xy = [](double vx, double) { return vx < 50; };
    const MoleculeData a = load_molecules(tmp.file("all.parquet"), filtered);
    const MoleculeData b = load_molecules(tmp.file("part.parquet"), opts);
    EXPECT_EQ(a.x, b.x);
    EXPECT_EQ(a.y, b.y);
    EXPECT_EQ(a.gene, b.gene);
    EXPECT_EQ(a.gene_names, (std::vector<std::string>{"A", "B"}));
    // The detection pass (scan) applies the same filter.
    std::int64_t n_scanned = 0;
    MoleculeTable(tmp.file("all.parquet"), filtered).for_each_row({}, [&](const TableRow&) { ++n_scanned; });
    EXPECT_EQ(n_scanned, static_cast<std::int64_t>(px.size()));

    // Atera: the filtered load is the subset of the full load in its order,
    // with the genes of that subset only.
    const std::string atera = (fs::path(BAYSOR_TEST_DATA_DIR) / "atera" / "none.zip").string();
    RunOptions ropts;
    apply_platform_preset(detect_platform_bundle(Platform::Atera, atera), ropts);
    ropts.molecules.min_molecules_per_gene = 1;
    const MoleculeData full = load_molecules(atera, ropts.molecules);
    ASSERT_GT(full.n_molecules(), 2);
    std::vector<double> xs = full.x;
    std::sort(xs.begin(), xs.end());
    const double cut = xs[xs.size() / 2];
    RunOptions fopts = ropts;
    fopts.molecules.keep_xy = [cut](double vx, double) { return vx < cut; };
    const MoleculeData part = load_molecules(atera, fopts.molecules);
    std::vector<std::uint64_t> ids;
    std::set<std::string> genes;
    for (std::int64_t i = 0; i < full.n_molecules(); ++i) {
        if (full.x[static_cast<std::size_t>(i)] >= cut) continue;
        ids.push_back(full.source_transcript_id[static_cast<std::size_t>(i)]);
        genes.insert(full.gene_names[static_cast<std::size_t>(full.gene[static_cast<std::size_t>(i)] - 1)]);
    }
    EXPECT_EQ(part.source_transcript_id, ids);
    EXPECT_EQ(part.gene_names, std::vector<std::string>(genes.begin(), genes.end()));
}

#if !defined(_WIN32) && defined(BAYSOR_CLI_PATH)

using baysor_test::cli::run_cli;

/// Two square pieces 400 µm apart with spatially structured genes.
std::string write_two_pieces(const TempDir& tmp, const std::string& name) {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(0, 1);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene,transcript_id\n";
    std::int64_t id = 1;
    auto piece = [&](double x0, int n, int gene_shift) {
        for (int k = 0; k < n; ++k) {
            const double x = x0 + 150 * u(rng), y = 150 * u(rng);
            // Cells on a 12 µm lattice with two cell types.
            const int type = (static_cast<int>(x / 12) + static_cast<int>(y / 12)) % 2;
            const int g = (u(rng) < 0.8 ? type * 3 : static_cast<int>(6 * u(rng))) % 6 + gene_shift;
            f << x << "," << y << ",G" << g << "," << id++ << "\n";
        }
    };
    piece(0, 6000, 0);
    piece(550, 4000, 2);  // genes G2..G7: G6, G7 only here, G0, G1 only in piece 1
    return tmp.file(name);
}

TEST(ComponentSplitCli, SplitRunEqualsSeparateRunsAndMerges) {
    TempDir tmp("split_cli");
    const std::string f = write_two_pieces(tmp, "m.csv");
    const std::string opts = " -m 10 -s 6 --iters 20 -t 1 --n-clusters 2";
    const std::string out = tmp.file("out");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    ASSERT_TRUE(fs::exists(o / "components" / "1" / "component.json"));
    ASSERT_TRUE(fs::exists(o / "components" / "2" / "component.json"));
    const ComponentMap map = baysor_test::component_map_from_json(read_text_file(o / "components.json"));
    ASSERT_EQ(map.n_components, 2);

    // Each component equals a separate run on a table of its rows.
    const auto in_lines = lines_of(read_text_file(f));
    std::vector<int> offset(3, 0);
    for (int c = 1; c <= 2; ++c) {
        const std::string part = tmp.file("part" + std::to_string(c) + ".csv");
        std::ofstream p(part);
        p << in_lines[0] << "\n";
        for (std::size_t k = 1; k < in_lines.size(); ++k) {
            std::istringstream row(in_lines[k]);
            double x, y;
            char comma;
            row >> x >> comma >> y;
            if (map.component_of(x, y) == c) p << in_lines[k] << "\n";
        }
        p.close();
        const std::string sep = tmp.file("sep" + std::to_string(c));
        r = run_cli(tmp, "run '" + part + "'" + opts + " -o '" + sep + "'");
        ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
        for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv", "segmentation_polygons_2d.json"}) {
            EXPECT_EQ(read_text_file(o / "components" / std::to_string(c) / file),
                      read_text_file(fs::path(sep) / file)) << "component " << c << " " << file;
        }
        if (c == 1) {
            offset[2] = static_cast<int>(lines_of(read_text_file(fs::path(sep) / "segmentation_cell_stats.csv")).size()) - 1;
        }
    }

    // The merged molecule table: every row has the component of its
    // coordinates, cells are unique over the dataset.
    const auto mol = lines_of(read_text_file(o / "segmentation.csv"));
    ASSERT_FALSE(mol.empty());
    EXPECT_EQ(mol[0], "transcript_id,cell,gene,x,y,confidence,cluster,ncv_color,assignment_confidence,"
                      "component,is_noise");
    std::map<std::string, int> cell_component;
    std::size_t n_rows = 0;
    for (std::size_t k = 1; k < mol.size(); ++k) {
        std::vector<std::string> fields;
        std::istringstream row(mol[k]);
        std::string field;
        while (std::getline(row, field, ',')) fields.push_back(field);
        ASSERT_EQ(fields.size(), 11u);
        EXPECT_TRUE(fields[10] == "true" || fields[10] == "false") << mol[k];
        const int c = std::stoi(fields[9]);
        EXPECT_EQ(map.component_of(std::stod(fields[3]), std::stod(fields[4])), c);
        if (fields[1] != "0") {
            auto [it, inserted] = cell_component.emplace(fields[1], c);
            EXPECT_EQ(it->second, c) << fields[1];
        }
        ++n_rows;
    }
    EXPECT_EQ(n_rows + 1, in_lines.size());  // no gene filter: every molecule
    const auto cells = lines_of(read_text_file(o / "segmentation_cell_stats.csv"));
    std::set<std::string> names;
    for (std::size_t k = 1; k < cells.size(); ++k) {
        const std::string name = cells[k].substr(0, cells[k].find(','));
        EXPECT_TRUE(names.insert(name).second) << name;
        const int c = std::stoi(cells[k].substr(cells[k].rfind(',') + 1));
        EXPECT_EQ(c, std::stoi(name.substr(5)) > offset[2] ? 2 : 1) << name;
    }
    EXPECT_EQ(count_matrix_gene_names((o / "segmentation_counts.loom").string()),
              (std::vector<std::string>{"G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7"}));
    const auto info = nlohmann::json::parse(read_text_file(o / "run_info.json"));
    EXPECT_EQ(info["components"]["count"], 2);
    EXPECT_EQ(info["components"]["list"][1]["cell_offset"], offset[2]);

    // --resume keeps the finished components and gives the same outputs.
    const std::string merged = read_text_file(o / "segmentation.csv");
    fs::remove(o / "segmentation.csv");
    fs::remove(o / "components" / "2" / "component.json");
    r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + out + "' --resume");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_EQ(read_text_file(o / "segmentation.csv"), merged);
    const std::string log = read_text_file(o / "segmentation_log.log");
    EXPECT_NE(log.find("Component 1/2: finished by an earlier run"), std::string::npos) << log;
    // Other parameters: the finished component is not reused.
    r = run_cli(tmp, "run '" + f + "' -m 10 -s 7 --iters 20 -t 1 --n-clusters 2 -o '" + out + "' --resume");
    EXPECT_NE(r.exit_code, 0);

    // --no-components: one run, no component directories, no column.
    const std::string single = tmp.file("single");
    r = run_cli(tmp, "run '" + f + "'" + opts + " --no-components -o '" + single + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_FALSE(fs::exists(fs::path(single) / "components"));
    EXPECT_EQ(lines_of(read_text_file(fs::path(single) / "segmentation.csv"))[0].find("component"),
              std::string::npos);

    // PIECES-4: a run that is not split, into the directory of the split run, removes the stale pieces.
    fs::create_directories(o / "components" / "notes");
    r = run_cli(tmp, "run '" + f + "'" + opts + " --no-components -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_FALSE(fs::exists(o / "components" / "1"));
    EXPECT_FALSE(fs::exists(o / "components" / "2"));
    EXPECT_TRUE(fs::exists(o / "components" / "notes"));  // not named by a number: not Baysor's
}

/// The two pieces of write_two_pieces with a prior column: cells on the 12 µm lattice in piece 1, label 0
/// for every molecule of piece 2 (outside the prior's field of view: coverage 0 %).
std::string write_two_pieces_prior_in_one(const TempDir& tmp, const std::string& name) {
    const auto lines = lines_of(read_text_file(write_two_pieces(tmp, "base_" + name)));
    std::ofstream f(tmp.path / name);
    f << lines[0] << ",cell\n";
    for (std::size_t k = 1; k < lines.size(); ++k) {
        double x, y;
        char comma;
        std::istringstream row(lines[k]);
        row >> x >> comma >> y;
        const double dx = std::fmod(x, 12) - 6, dy = std::fmod(y, 12) - 6;
        const bool in_prior = x < 300 && dx * dx + dy * dy <= 25;
        f << lines[k] << "," << (in_prior ? static_cast<int>(y / 12) * 13 + static_cast<int>(x / 12) + 1 : 0) << "\n";
    }
    return tmp.file(name);
}

// PIECES-1: a piece that fails a check meant for a whole dataset (here the prior coverage) is reported, the
// other pieces are merged, the exit code is 3, and --resume keeps the finished piece and tries the failed one.
TEST(ComponentSplitCli, PieceThatFailsADatasetCheckIsReportedAndTheOthersAreMerged) {
    TempDir tmp("split_cli_failed_piece");
    const std::string f = write_two_pieces_prior_in_one(tmp, "m.csv");
    const std::string args = " :cell -m 10 -s 6 --iters 10 -t 1 --skip-ncv-color --unassigned-prior-label 0";
    const std::string out = tmp.file("out");
    auto r = run_cli(tmp, "run '" + f + "'" + args + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 3) << r.out << r.err;
    const fs::path o(out);
    EXPECT_TRUE(fs::exists(o / "components" / "1" / "component.json"));
    EXPECT_FALSE(fs::exists(o / "components" / "2" / "component.json"));
    const auto mol = lines_of(read_text_file(o / "segmentation.csv"));
    ASSERT_GT(mol.size(), 1u);
    for (std::size_t k = 1; k < mol.size(); ++k) {
        EXPECT_NE(mol[k].find(",1,"), std::string::npos) << mol[k];  // the component column
    }
    const auto info = nlohmann::json::parse(read_text_file(o / "run_info.json"));
    ASSERT_EQ(info["components"]["count"], 2);
    EXPECT_EQ(info["components"]["list"][0]["status"], "complete");
    EXPECT_EQ(info["components"]["list"][1]["status"].get<std::string>().rfind("failed: Prior segmentation covers only", 0), 0u)
        << info["components"]["list"][1]["status"];

    r = run_cli(tmp, "run '" + f + "'" + args + " -o '" + out + "' --resume");
    EXPECT_EQ(r.exit_code, 3) << r.out << r.err;
    EXPECT_NE(read_text_file(o / "segmentation_log.log").find("Component 1/2: finished by an earlier run"),
              std::string::npos);
}

// PIECES-3 (E-17): --resume of a finished split run keeps the pieces with another thread count, segments
// them again when an output option changed (in the parameter dump or not) and refuses other parameters,
// naming them.
TEST(ComponentSplitCli, ResumeOfAFinishedRunComparesParametersLikeACheckpoint) {
    TempDir tmp("split_cli_resume_params");
    const std::string f = write_two_pieces(tmp, "m.csv");
    const std::string args = " -m 10 -s 6 --iters 10 --n-clusters 2";
    const std::string out = tmp.file("out");
    const fs::path o(out);
    auto r = run_cli(tmp, "run '" + f + "'" + args + " -t 1 -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string merged = read_text_file(o / "segmentation.csv");
    std::size_t log_seen = read_text_file(o / "segmentation_log.log").size();
    auto log_of_last_run = [&]() {
        const std::string log = read_text_file(o / "segmentation_log.log");
        const std::string last = log.substr(std::min(log_seen, log.size()));
        log_seen = log.size();
        return last;
    };

    r = run_cli(tmp, "run '" + f + "'" + args + " -t 2 --resume -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_EQ(read_text_file(o / "segmentation.csv"), merged);
    EXPECT_NE(log_of_last_run().find("Component 2/2: finished by an earlier run"), std::string::npos);

    r = run_cli(tmp, "run '" + f + "'" + args + " -t 1 --ncv-method no --resume -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_EQ(lines_of(read_text_file(o / "segmentation.csv"))[0].find("ncv_color"), std::string::npos);
    const std::string ncv_log = log_of_last_run();
    EXPECT_NE(ncv_log.find("plotting.ncv_method = \"fast\" in component 1, \"no\" now"), std::string::npos)
        << ncv_log;

    r = run_cli(tmp, "run '" + f + "'" + args + " -t 1 --ncv-method no -p --resume -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_TRUE(fs::exists(o / "components" / "2" / "report.html"));
    EXPECT_EQ(log_of_last_run().find("finished by an earlier run ("), std::string::npos);

    r = run_cli(tmp, "run '" + f + "' -m 10 -s 7 --iters 10 --n-clusters 2 -t 1 --ncv-method no -p --resume -o '" +
                     out + "'");
    EXPECT_EQ(r.exit_code, 1);
    EXPECT_NE(r.all().find("segmentation.scale = 6 in component 1, 7 now"), std::string::npos) << r.all();
}

// MAIN-2: pieces whose NCV colours failed (exit code 3) are not finished: --resume redoes the colours from
// their post-segmentation checkpoints, exits 0 and removes the checkpoints.
TEST(ComponentSplitCli, ResumeAfterFailedOptionalStepsRedoesThem) {
    TempDir tmp("split_cli_resume_exit3");
    const std::string f = write_two_pieces(tmp, "m.csv");
    const std::string args = " -m 10 -s 6 --iters 10 -t 1 --n-clusters 2";
    const std::string out = tmp.file("out");
    const fs::path o(out);
    auto r = run_cli(tmp, "run '" + f + "'" + args + " -o '" + out + "'", "BAYSOR_TEST_FAIL_AT=ncv");
    ASSERT_EQ(r.exit_code, 3) << r.out << r.err;
    for (const char* c : {"1", "2"}) {
        EXPECT_FALSE(fs::exists(o / "components" / c / "component.json")) << c;
        EXPECT_TRUE(fs::exists(o / "components" / c / "checkpoint" / "checkpoint.bin")) << c;
    }
    EXPECT_EQ(lines_of(read_text_file(o / "segmentation.csv"))[0].find("ncv_color"), std::string::npos);

    r = run_cli(tmp, "run '" + f + "'" + args + " -o '" + out + "' --resume");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_NE(lines_of(read_text_file(o / "segmentation.csv"))[0].find("ncv_color"), std::string::npos);
    for (const char* c : {"1", "2"}) {
        EXPECT_TRUE(fs::exists(o / "components" / c / "component.json")) << c;
        EXPECT_FALSE(fs::exists(o / "components" / c / "checkpoint" / "checkpoint.bin")) << c;
    }
    EXPECT_EQ(read_text_file(o / "segmentation_log.log").find("finished by an earlier run"), std::string::npos);
}

/// Separate runs of `args` on tables of each component's rows (filtered with
/// the split run's components.json) give the same molecule table and cell
/// stats as the split run's component directories.
void expect_components_equal_separate_runs(const TempDir& tmp, const std::string& input,
                                           const std::string& args, const fs::path& split_out) {
    const ComponentMap map = baysor_test::component_map_from_json(read_text_file(split_out / "components.json"));
    const auto in_lines = lines_of(read_text_file(input));
    for (int c = 1; c <= map.n_components; ++c) {
        const std::string part = tmp.file("part" + std::to_string(c) + ".csv");
        std::ofstream p(part);
        p << in_lines[0] << "\n";
        for (std::size_t k = 1; k < in_lines.size(); ++k) {
            std::istringstream row(in_lines[k]);
            double x, y;
            char comma;
            row >> x >> comma >> y;
            if (map.component_of(x, y) == c) p << in_lines[k] << "\n";
        }
        p.close();
        const std::string sep = tmp.file("sep" + std::to_string(c));
        const auto r = run_cli(tmp, "run '" + part + "' " + args + " -o '" + sep + "'");
        ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
        for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv"}) {
            EXPECT_EQ(read_text_file(split_out / "components" / std::to_string(c) / file),
                      read_text_file(fs::path(sep) / file)) << "component " << c << " " << file;
        }
    }
}

/// 16-bit labelled TIFF: a disc of radius 4 px around the centre of every
/// 12 px lattice cell (1 px = 1 µm, origin 0).
void write_label_tiff(const std::string& path, std::uint32_t width, std::uint32_t height) {
    std::vector<std::uint16_t> px(static_cast<std::size_t>(width) * height, 0);
    const int nx = static_cast<int>(width) / 12;
    for (std::uint32_t r = 0; r < height; ++r) {
        for (std::uint32_t c = 0; c < width; ++c) {
            const int i = static_cast<int>(c) / 12, j = static_cast<int>(r) / 12;
            const double dx = c - (i * 12 + 6.0), dy = r - (j * 12 + 6.0);
            if (dx * dx + dy * dy <= 16) px[r * width + c] = static_cast<std::uint16_t>(j * nx + i + 1);
        }
    }
    TIFF* tif = TIFFOpen(path.c_str(), "w");
    ASSERT_NE(tif, nullptr);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
    TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, height);
    for (std::uint32_t r = 0; r < height; ++r) TIFFWriteScanline(tif, px.data() + r * width, r, 0);
    TIFFClose(tif);
}

TEST(ComponentSplitCli, ImagePriorWithEstimatedScale) {
    TempDir tmp("split_cli_image");
    const std::string f = write_two_pieces(tmp, "m.csv");
    const std::string mask = tmp.file("mask.tif");
    write_label_tiff(mask, 720, 160);
    // No --scale: each component estimates it from its own part of the mask.
    const std::string args = "-m 10 --iters 15 -t 1 --n-clusters 2 --skip-ncv-color";
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f + "' '" + mask + "' " + args + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    ASSERT_TRUE(fs::exists(fs::path(out) / "components" / "2" / "component.json"));
    for (const char* c : {"1", "2"}) {
        const std::string log = read_text_file(fs::path(out) / "components" / c / "segmentation_log.log");
        EXPECT_NE(log.find("Estimated scale from prior segmentation"), std::string::npos) << log;
        EXPECT_NE(log.find("Prior diagnostics: type=image"), std::string::npos) << log;
    }
    expect_components_equal_separate_runs(tmp, f, "'" + mask + "' " + args, out);
}

TEST(ComponentSplitCli, ParquetStyleTsvAndReport) {
    TempDir tmp("split_cli_parquet");
    const std::string f = write_two_pieces(tmp, "m.csv");
    const std::string opts = " -m 10 -s 6 --iters 10 -t 2 --skip-ncv-color";
    const std::string out = tmp.file("out");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --output-style parquet -p -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    for (const char* file : {"molecules.parquet", "cells.parquet", "feature_matrix.h5", "feature_matrix_expected.h5",
                             "cell_boundaries.parquet", "report.html", "components.png"}) {
        EXPECT_TRUE(fs::exists(o / file)) << file;
    }
    const auto comp = read_double_column((o / "cells.parquet").string(), "component");
    EXPECT_EQ(std::set<double>(comp.begin(), comp.end()), (std::set<double>{1, 2}));
    const std::string html = read_text_file(o / "report.html");
    EXPECT_NE(html.find("data:image/png;base64,"), std::string::npos);
    EXPECT_NE(html.find("components/1/report.html"), std::string::npos);
    EXPECT_TRUE(fs::exists(o / "components" / "2" / "report.html"));
    EXPECT_FALSE(fs::exists(o / "dataset_report.html"));
    EXPECT_FALSE(fs::exists(o / "segmentation_report.html"));

    const std::string tsv = tmp.file("tsv");
    r = run_cli(tmp, "run '" + f + "'" + opts + " --count-matrix-format TSV --polygon-format none -p -o '" + tsv +
                     "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_EQ(count_matrix_gene_names((fs::path(tsv) / "segmentation_counts.tsv").string()).size(), 8u);
    // PIECES-5: the cell names of the overview report's last row end at the largest merged cell name.
    int max_cell = 0;
    const auto tsv_cells = lines_of(read_text_file(fs::path(tsv) / "segmentation_cell_stats.csv"));
    for (std::size_t k = 1; k < tsv_cells.size(); ++k) max_cell = std::max(max_cell, std::stoi(tsv_cells[k].substr(5)));
    const std::string tsv_html = read_text_file(fs::path(tsv) / "report.html");
    const std::size_t last_range = tsv_html.rfind("&ndash; cell_");
    ASSERT_NE(last_range, std::string::npos);
    EXPECT_EQ(std::stoi(tsv_html.substr(last_range + 13)), max_cell);
    EXPECT_TRUE(fs::exists(fs::path(tsv) / "segmentation_counts_expected.tsv"));
    EXPECT_FALSE(fs::exists(fs::path(tsv) / "segmentation_polygons_2d.json"));

    // --dry-run reports the split and the largest component.
    r = run_cli(tmp, "run '" + f + "'" + opts + " --dry-run");
    ASSERT_EQ(r.exit_code, 0) << r.err;
    EXPECT_NE(r.out.find("segments them one at a time"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("component 1, 6,"), std::string::npos) << r.out;
}

#endif

}  // namespace
