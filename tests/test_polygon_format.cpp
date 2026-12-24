// Tests for the `--polygon-format` handling (kharchenkolab/Baysor#165):
// case-insensitive parsing, rejection of unknown values, and the
// `GeometryCollectionLegacy` layout (integer cell ids) for older Xenium
// Ranger. The cell sets of segmentation.csv and the polygons JSON must stay
// identical for every format.

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <Eigen/Dense>

#include <filesystem>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/processing/utils/convex_hull.h"
#include "baysor/reporting/output.h"

#include "test_chunk_helpers.h"
#include "test_cov_helpers.h"

namespace {

using nlohmann::json;
using baysor_test::csv_column;
using baysor_test::read_text_file;
namespace fs = std::filesystem;

std::set<std::string> csv_assigned_cells(const std::string& path) {
    const auto cells = csv_column(path, "cell");
    const auto noise = csv_column(path, "is_noise");
    std::set<std::string> assigned;
    for (size_t i = 0; i < cells.size(); ++i) {
        if (!cells[i].empty() && noise[i] != "true" && noise[i] != "1") assigned.insert(cells[i]);
    }
    return assigned;
}

/// Polygon cell ids in the `cell-<n>` form the CSV uses.
std::set<std::string> json_polygon_cells(const std::string& path) {
    const json doc = json::parse(read_text_file(path));
    const bool features = doc.at("type") == "FeatureCollection";
    std::set<std::string> cells;
    for (const auto& item : doc.at(features ? "features" : "geometries")) {
        const json& cell = features ? item.at("properties").at("cell") : item.at("cell");
        cells.insert(cell.is_number_integer() ? "cell-" + std::to_string(cell.get<int>())
                                              : cell.get<std::string>());
    }
    return cells;
}

/// The 9-molecule, 3-cell fixture of the #165 contract: a square, a
/// collinear (degenerate) cell and a two-molecule cell.
baysor::MoleculeData make_consistency_data() {
    baysor::MoleculeData data;
    data.x = {0.0, 10.0, 10.0, 0.0,
              100.0, 105.0, 110.0,
              200.0, 210.0};
    data.y = {0.0, 0.0, 10.0, 10.0,
              0.0, 0.0, 0.0,
              0.0, 0.0};
    data.gene.assign(data.x.size(), 1);
    data.gene_names = {"G1"};
    return data;
}

const std::vector<int> kAssignment = {1, 1, 1, 1, 2, 2, 2, 3, 3};
const std::vector<std::string> kCellNames = {"cell-1", "cell-2", "cell-3"};

}  // namespace

TEST(PolygonFiles, ParsingIsCaseInsensitiveAndValidated) {
    using baysor::PolygonFormat;
    const std::pair<const char*, PolygonFormat> cases[] = {
        {"FeatureCollection", PolygonFormat::FeatureCollection},
        {"featurecollection", PolygonFormat::FeatureCollection},
        {"GeometryCollection", PolygonFormat::GeometryCollection},
        {"geometrycollectionlegacy", PolygonFormat::GeometryCollectionLegacy},
        {"GeometryCollectionLegacy", PolygonFormat::GeometryCollectionLegacy},
        {"NONE", PolygonFormat::None},
    };
    for (const auto& [name, format] : cases) EXPECT_EQ(baysor::parse_polygon_format(name), format) << name;

    EXPECT_THROW(baysor::parse_polygon_format("geometry"), std::invalid_argument);
    EXPECT_THROW(baysor::parse_polygon_format(""), std::invalid_argument);
}

// The #165 contract on the in-memory writer, for every format and its
// lower-case spelling: the polygon cell set equals the CSV's (TESTB3-2
// merged test_xenium_consistency.cpp's all-formats test into this one).
TEST(PolygonFiles, LegacyWritesIntegerCellIdsAndKeepsCellSetConsistent) {
    baysor_test::TempDir tmp("cov165_format");
    const baysor::MoleculeData data = make_consistency_data();
    const auto& assignment = kAssignment;

    const std::string csv_path = tmp.file("segmentation.csv");
    baysor_test::write_molecule_table(data, assignment, data.gene_names, baysor::OutputStyle::Legacy, csv_path);
    const auto csv_cells = csv_assigned_cells(csv_path);
    ASSERT_EQ(csv_cells, std::set<std::string>(kCellNames.begin(), kCellNames.end()));

    const auto joined = baysor::boundary_polygons_auto(
        data.position_matrix(), assignment, /*estimate_per_z=*/false,
        baysor::PolygonStyle::Compact, {}).front().second;

    const std::vector<std::pair<std::string, std::string>> formats = {
        {"FeatureCollection", "FeatureCollection"},
        {"featurecollection", "FeatureCollection"},
        {"GeometryCollection", "GeometryCollection"},
        {"geometrycollection", "GeometryCollection"},
        {"GeometryCollectionLegacy", "GeometryCollection"},
        {"geometrycollectionlegacy", "GeometryCollection"},
    };
    for (const auto& [format, expected_type] : formats) {
        const std::string json_path = tmp.file(format + ".json");
        baysor::save_polygons_geojson(joined, json_path, baysor::parse_polygon_format(format));
        EXPECT_EQ(json_polygon_cells(json_path), csv_cells) << "format=" << format;
        EXPECT_EQ(json::parse(read_text_file(json_path)).at("type"), expected_type)
            << "format=" << format;
    }

    // The legacy layout is a GeometryCollection with integer ids.
    const json legacy_doc = json::parse(read_text_file(tmp.file("GeometryCollectionLegacy.json")));
    EXPECT_EQ(legacy_doc.at("type"), "GeometryCollection");
    ASSERT_EQ(legacy_doc.at("geometries").size(), 3u);
    for (const auto& geom : legacy_doc.at("geometries")) {
        EXPECT_TRUE(geom.at("cell").is_number_integer()) << geom.dump();
        EXPECT_GE(geom.at("coordinates").at(0).size(), 4u) << geom.dump();
    }
}

TEST(PolygonFiles, LegacyRejectsNonPositiveCellIds) {
    baysor_test::TempDir tmp("cov165_legacy_bad");
    EXPECT_THROW_MSG(baysor::save_polygons_geojson(baysor_test::triangle_polygon(0), tmp.file("bad.json"),
                                                   baysor::PolygonFormat::GeometryCollectionLegacy),
                     std::runtime_error, "GeometryCollectionLegacy requires positive cell ids, got: 0");
}


// ============================================================================
// Moved from test_xenium_consistency.cpp (TESTB3-2): the #165 contract's 3D
// handoff, the degenerate-cell fallback and the shared cell names.
// ============================================================================

TEST(PolygonFiles, CsvAndPolygonsCellSetsMatchIn3D) {
    baysor_test::TempDir tmp("cov165_3d");
    baysor::MoleculeData data = make_consistency_data();
    // Give every molecule a per-cell z so the input is 3D; the collinear cell
    // stays collinear in the pooled 2D projection.
    for (size_t i = 0; i < data.x.size(); ++i) data.z.push_back(i % 2 == 0 ? 0.0 : 5.0);

    const std::string csv_path = tmp.file("segmentation.csv");
    baysor_test::write_molecule_table(data, kAssignment, data.gene_names,
                                      baysor::OutputStyle::Legacy, csv_path);
    const auto csv_cells = csv_assigned_cells(csv_path);

    auto stack = baysor::boundary_polygons_auto(
        data.position_matrix(), kAssignment, /*estimate_per_z=*/true,
        baysor::PolygonStyle::Compact, {});
    const auto& joined = stack.front().second;

    baysor::OutputPaths paths;
    paths.polygons_2d = tmp.file("polygons_2d.json");
    paths.polygons_3d = tmp.file("polygons_3d.json");
    baysor::save_polygon_stack_geojson(stack, paths, baysor::PolygonFormat::FeatureCollection);

    // The 2D handoff file must contain every assigned cell.
    EXPECT_EQ(json_polygon_cells(paths.polygons_2d), csv_cells);
    EXPECT_EQ(joined.size(), csv_cells.size());
}

TEST(PolygonFiles, DegenerateCellGetsFallbackPolygon) {
    Eigen::MatrixXd pos(2, 5);
    pos << 100.0, 105.0, 110.0, 115.0, 120.0,
            0.0,   0.0,   0.0,   0.0,   0.0;
    std::vector<int> labels(5, 1);

    auto polys = baysor::boundary_polygons(pos, labels, 0.01, baysor::PolygonStyle::Compact);
    const baysor::CellPolygon* cell1 = baysor_test::find_cell_polygon(polys, 1);
    ASSERT_NE(cell1, nullptr);
    EXPECT_GE(cell1->polygon.cols(), 3);
    EXPECT_GT(baysor::polygon_area(cell1->polygon), 0.0);
}

TEST(PolygonFiles, PolygonFilesUseTheCsvCellNames) {
    // Two separated 2x2 squares: the files name them `cell-<id>`, the same as
    // the molecule table.
    baysor_test::TempDir tmp("cov165_names");
    Eigen::MatrixXd pos(2, 8);
    pos << 0.0, 2.0, 2.0, 0.0, 10.0, 12.0, 12.0, 10.0,
           0.0, 0.0, 2.0, 2.0,  0.0,  0.0,  2.0,  2.0;
    std::vector<int> labels = {1, 1, 1, 1, 2, 2, 2, 2};

    auto polys = baysor::boundary_polygons(pos, labels, 0.01, baysor::PolygonStyle::Compact);
    ASSERT_EQ(polys.size(), 2u);
    ASSERT_EQ(polys[0].cell, 1);
    ASSERT_EQ(polys[1].cell, 2);
    const std::string path = tmp.file("polygons.json");
    baysor::save_polygons_geojson(polys, path, baysor::PolygonFormat::FeatureCollection);
    EXPECT_EQ(json_polygon_cells(path), (std::set<std::string>{"cell-1", "cell-2"}));
}

// TESTB3-2: the contract Xenium Ranger needs on the path every run takes —
// the chunk finalisation and the polygon merge — not only on the test-only
// writers: a run cut into chunks keeps the CSV, polygon and cell-stats cell
// sets equal, in the default format and in the integer-id legacy format.
// Xenium Ranger 4 reads every non-empty cell as `cell-<n>` and an unassigned
// molecule as an empty cell with `is_noise` true.
TEST(PolygonFilesCli, ChunkedRunHasOneCellSetInEveryFile) {
    baysor_test::TempDir tmp("polygon_chunked_cellset");
    // Ambient molecules make the run assign some molecules to no cell.
    const std::string field = baysor_test::write_field(tmp, "field.csv", 20, 12, 17, 400);
    const std::string cfg = tmp.write("molecules2500.toml", "[chunks]\nmolecules = 2500\n");
    int i = 0;
    for (const std::string format : {"", " --polygon-format GeometryCollectionLegacy"}) {
        SCOPED_TRACE(format);
        const std::string out = tmp.file("out_" + std::to_string(i++));
        const auto r = baysor_test::cli::run_cli(
            tmp, "run '" + field + "' -m 10 -s 4 --iters 10 -t 2 --skip-ncv-color"
                 " -c '" + cfg + "'" + format + " -o '" + out + "'");
        ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
        const auto info = nlohmann::json::parse(
            baysor_test::read_text_file(fs::path(out) / "run_info.json"));
        ASSERT_TRUE(info.contains("chunks"));
        EXPECT_GE(info["chunks"]["sections"][0]["chunks"].size(), 2u) << info["chunks"].dump();

        const fs::path seg = fs::path(out) / "segmentation.csv";
        const auto mol_cells = baysor_test::csv_column(seg, "cell");
        const auto mol_noise = baysor_test::csv_column(seg, "is_noise");
        ASSERT_EQ(mol_cells.size(), mol_noise.size());
        const std::regex cell_name("^cell-[1-9][0-9]*$");
        std::set<std::string> cells;
        std::size_t unassigned = 0;
        for (std::size_t k = 0; k < mol_cells.size(); ++k) {
            const bool noise = mol_noise[k] == "true" || mol_noise[k] == "1";
            if (mol_cells[k].empty()) {
                ++unassigned;
                EXPECT_TRUE(noise) << "row " << k;
            } else {
                EXPECT_TRUE(std::regex_match(mol_cells[k], cell_name)) << mol_cells[k];
                EXPECT_FALSE(noise) << mol_cells[k];
                cells.insert(mol_cells[k]);
            }
        }
        EXPECT_GT(unassigned, 0u);
        ASSERT_FALSE(cells.empty());
        EXPECT_EQ(csv_assigned_cells(seg.string()), cells);
        EXPECT_EQ(json_polygon_cells((fs::path(out) / "segmentation_polygons_2d.json").string()),
                  cells);
        const auto polygons = nlohmann::json::parse(
            baysor_test::read_text_file(fs::path(out) / "segmentation_polygons_2d.json"));
        if (format.empty()) {
            EXPECT_EQ(polygons.at("type"), "FeatureCollection");
            std::set<std::string> polygon_cells;
            for (const auto& feature : polygons.at("features")) {
                EXPECT_EQ(feature.at("id").get<std::string>(),
                          feature.at("properties").at("cell").get<std::string>());
                polygon_cells.insert(feature.at("id").get<std::string>());
            }
            EXPECT_EQ(polygon_cells, cells);
        } else {
            EXPECT_EQ(polygons.at("type"), "GeometryCollection");
            std::set<int> polygon_ids;
            for (const auto& geometry : polygons.at("geometries")) {
                ASSERT_TRUE(geometry.at("cell").is_number_integer());
                polygon_ids.insert(geometry.at("cell").get<int>());
            }
            std::set<int> csv_ids;
            for (const auto& name : cells) csv_ids.insert(std::stoi(name.substr(5)));
            EXPECT_EQ(polygon_ids, csv_ids);
        }
        const auto stats = baysor_test::csv_column(
            fs::path(out) / "segmentation_cell_stats.csv", "cell");
        EXPECT_EQ(std::set<std::string>(stats.begin(), stats.end()), cells);
    }
}
