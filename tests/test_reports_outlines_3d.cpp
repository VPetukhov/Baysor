// 3D runs draw their cell outlines as a 2D run would: the polygons of the
// molecules projected onto x/y, estimated with the same assignment. The
// per-layer outlines joined over z (the stored 3D polygon stack) must not
// reach the reports.

#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/reporting/report_raster.h"
#include "baysor/reporting/reports.h"

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {

using baysor::MoleculeData;

// Two cells, 3 z layers each, plus noise; deterministic, no duplicate x/y.
struct Data3d {
    MoleculeData data;
    std::vector<int> assignment;
};

Data3d make_data(bool with_z) {
    Data3d d;
    d.data.gene_names = {"G1", "G2"};
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> jitter(-1.2, 1.2);
    for (int c = 0; c < 2; ++c) {
        const double cx = 20.0 + 30.0 * c, cy = 20.0;
        for (int layer = 0; layer < 3; ++layer) {
            for (int k = 0; k < 30; ++k) {
                d.data.x.push_back(cx + jitter(rng));
                d.data.y.push_back(cy + jitter(rng));
                if (with_z) d.data.z.push_back(2.0 + 4.0 * layer);
                d.data.gene.push_back(1 + (k % 2));
                d.data.confidence.push_back(0.9);
                d.assignment.push_back(c + 1);
            }
        }
    }
    return d;
}

Eigen::MatrixXd positions_2d(const MoleculeData& d) {
    Eigen::MatrixXd pos(2, d.n_molecules());
    for (int i = 0; i < d.n_molecules(); ++i) {
        pos(0, i) = d.x[i];
        pos(1, i) = d.y[i];
    }
    return pos;
}

Eigen::MatrixXd positions_3d(const MoleculeData& d) {
    Eigen::MatrixXd pos(3, d.n_molecules());
    pos.topRows(2) = positions_2d(d);
    for (int i = 0; i < d.n_molecules(); ++i) pos(2, i) = d.z[i];
    return pos;
}

void expect_same_polygons(const baysor::PolygonCollection& a, const baysor::PolygonCollection& b) {
    ASSERT_EQ(a.size(), b.size());
    for (const auto& [name, poly] : a) {
        const auto it = b.find(name);
        ASSERT_NE(it, b.end()) << name;
        ASSERT_EQ(poly.rows(), it->second.rows()) << name;
        ASSERT_EQ(poly.cols(), it->second.cols()) << name;
        EXPECT_EQ((poly - it->second).cwiseAbs().maxCoeff(), 0.0) << name;
    }
}

} // namespace

TEST(ReportOutlines3d, ProjectedPolygonsEqualThe2dEstimate) {
    const Data3d d = make_data(/*with_z=*/true);
    const Eigen::MatrixXd xy = positions_2d(d.data);

    const auto report = baysor::projected_polygons_2d(d.data.x, d.data.y, d.assignment);
    const auto two_d = baysor::boundary_polygons(xy, d.assignment);
    ASSERT_EQ(report.size(), 2u);
    expect_same_polygons(report, two_d);

    // Passing the 3D positions to the boundary estimate changes nothing:
    // exactly what a 2D run on the projected molecules produces.
    const auto three_d = baysor::boundary_polygons(positions_3d(d.data), d.assignment);
    expect_same_polygons(report, three_d);
}

TEST(ReportOutlines3d, InvalidInputsGiveNoPolygons) {
    const std::vector<double> x = {0.0, 1.0, 2.0, 3.0};
    const std::vector<double> y = {0.0, 1.0, 2.0, 3.0};
    const std::vector<int> labels = {1, 1, 1, 1};
    EXPECT_TRUE(baysor::projected_polygons_2d({}, {}, {}).empty());
    EXPECT_TRUE(baysor::projected_polygons_2d(x, {0.0, 1.0}, labels).empty());
    EXPECT_TRUE(baysor::projected_polygons_2d(x, y, {1, 1}).empty());
}

// The reports recompute the outlines of 3D runs. Pass a "joined over z"
// polygon set far outside the data: it must not be drawn.
TEST(ReportOutlines3d, ReportIgnoresStoredPolygonsFor3dData) {
    Data3d d = make_data(/*with_z=*/true);
    baysor::PolygonCollection stored;
    Eigen::MatrixXd far(2, 4);
    far << 1000, 1010, 1010, 1000,
           1000, 1000, 1010, 1010;
    stored["cell_1"] = far;
    stored["cell_2"] = far;

    baysor::ReportInputs in;
    in.data = &d.data;
    in.assignment = &d.assignment;
    in.polygons = &stored;
    in.settings.inset_px = 96;
    in.settings.inset_target_molecules = 100;
    const auto out = baysor::generate_reports(in, /*with_segmentation_report=*/false);

    // The recomputed outlines lie in the data, so the insets carry a path.
    EXPECT_NE(out.dataset_html.find("svg class=\"poly\""), std::string::npos);
    // ... and the stored polygons at x/y ~ 1000 are not drawn (their pixel
    // coordinates are far outside every 96 px inset).
    EXPECT_EQ(out.dataset_html.find("M999"), std::string::npos);
}

// The 3D report draws the same outlines as a 2D report of the same projected
// molecules with the same assignment.
TEST(ReportOutlines3d, ReportOutlinesMatchA2dReport) {
    const Data3d d3 = make_data(/*with_z=*/true);
    Data3d d2 = make_data(/*with_z=*/false);
    const auto projected = baysor::projected_polygons_2d(d2.data.x, d2.data.y, d2.assignment);

    baysor::ReportInputs a;
    a.data = &d3.data;
    a.assignment = &d3.assignment;
    a.settings.inset_px = 96;
    a.settings.inset_target_molecules = 100;
    baysor::ReportInputs b = a;
    b.data = &d2.data;
    b.assignment = &d2.assignment;
    b.polygons = &projected;

    const auto three = baysor::generate_reports(a, false);
    const auto two = baysor::generate_reports(b, false);

    auto svg_paths = [](const std::string& html) {
        std::vector<std::string> paths;
        const std::string tag = "<svg class=\"poly\"";
        for (size_t p = html.find(tag); p != std::string::npos; p = html.find(tag, p + 1)) {
            const size_t d = html.find(" d=\"", p);
            if (d == std::string::npos) continue;
            const size_t begin = d + 4, end = html.find('"', begin);
            if (end == std::string::npos) continue;
            paths.push_back(html.substr(begin, end - begin));
        }
        return paths;
    };
    const auto p3 = svg_paths(three.dataset_html);
    const auto p2 = svg_paths(two.dataset_html);
    ASSERT_FALSE(p3.empty());
    ASSERT_EQ(p3.size(), p2.size());
    EXPECT_EQ(p3, p2);
}

// Outlines do not depend on the polygon files: a 3D report still draws them
// when the run wrote none (e.g. a failed polygon stage).
TEST(ReportOutlines3d, ReportComputesOutlinesWithoutStoredPolygons) {
    Data3d d = make_data(/*with_z=*/true);
    baysor::ReportInputs in;
    in.data = &d.data;
    in.assignment = &d.assignment;
    in.settings.inset_px = 96;
    in.settings.inset_target_molecules = 100;
    const auto out = baysor::generate_reports(in, /*with_segmentation_report=*/false);
    EXPECT_NE(out.dataset_html.find("svg class=\"poly\""), std::string::npos);
}

// 2D data keeps using the polygons the run already wrote.
TEST(ReportOutlines3d, ReportKeepsStoredPolygonsFor2dData) {
    Data3d d = make_data(/*with_z=*/false);
    baysor::PolygonCollection stored;
    Eigen::MatrixXd far(2, 4);
    far << 1000, 1010, 1010, 1000,
           1000, 1000, 1010, 1010;
    stored["cell_1"] = far;
    stored["cell_2"] = far;

    baysor::ReportInputs in;
    in.data = &d.data;
    in.assignment = &d.assignment;
    in.polygons = &stored;
    in.settings.inset_px = 96;
    in.settings.inset_target_molecules = 100;
    const auto out = baysor::generate_reports(in, /*with_segmentation_report=*/false);
    EXPECT_EQ(out.dataset_html.find("svg class=\"poly\""), std::string::npos);
}
