// Tests of the whole-run HTML report of a chunked piece: the per-chunk summary
// round trip, the one-chunk report against the monolith's, and a multi-chunk
// report with the split schematic.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <regex>
#include <string>
#include <vector>

#include "baysor/reporting/chunk_report.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;
using baysor_test::read_text_file;
using baysor_test::cli::run_cli;
namespace fs = std::filesystem;

std::string write_field(const TempDir& tmp, const std::string& name) {
    std::mt19937 rng(11);
    std::normal_distribution<double> jitter(0.0, 3.0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene\n";
    for (int cj = 0; cj < 15; ++cj) {
        for (int ci = 0; ci < 20; ++ci) {
            const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
            for (int m = 0; m < 40; ++m) {
                f << ci * 20.0 + 10.0 + jitter(rng) << ','
                  << cj * 20.0 + 10.0 + jitter(rng) << ",G"
                  << g0 + (u(rng) < 0.2 ? 1 : 0) << "\n";
            }
        }
    }
    for (int m = 0; m < 800; ++m) {
        f << 400.0 * u(rng) << ',' << 300.0 * u(rng) << ",G"
          << (1 + static_cast<int>(4 * u(rng))) << "\n";
    }
    return tmp.file(name);
}

/// The parts of the chunk report that are not the run's data: the split
/// section (schematic and plan notes) and the command line.
std::string report_body(std::string html) {
    html = std::regex_replace(html, std::regex("<h2 id=\"split\">.*?(?=</main>)"),
                              "");
    html = std::regex_replace(html,
                              std::regex("<td>Command</td><td>.*?</td></tr>"),
                              "<td>Command</td><td>CMD</td></tr>");
    return html;
}

TEST(ChunkReport, SummaryRoundTrip) {
    TempDir tmp("chunk_report_summary");
    ChunkReportSummary s;
    s.chunk_id = 7;
    s.component = 2;
    s.local_id = 3;
    s.n_genes = 2;
    s.n_rows = 12;
    s.n_core = 10;
    s.x_min = -1; s.x_max = 4; s.y_min = 2; s.y_max = 8;
    s.sample_stride = 2;
    s.gene_counts = {6, 4};
    ChunkReportMolecule m;
    m.x = 1.5; m.y = 2.5; m.z = 3.5; m.gene = 1; m.confidence = 0.25f;
    m.cluster = 2; m.assignment_confidence = 0.75f; m.prior = 9; m.cell = 4;
    m.ncv_rgb = 0x112233; m.input_row = 42;
    s.molecules.push_back(m);
    s.distances = {0.5, 1.5};
    s.confidence_sum = 2.5;
    s.n_min_noise = 1;
    s.n_noise = 3;
    s.prior_totals[9] = 4;
    ChunkReportCell c;
    c.id = 4; c.x = 1; c.y = 2; c.n = 5; c.area = 6; c.elongation = 7;
    c.density = 8; c.purity = 0.9; c.assign_conf = 0.8; c.cluster = 2;
    c.second_cluster_count = 1;
    c.prior_counts = {{9, 3}};
    s.cells.push_back(c);
    s.polygons.push_back({4, {0, 0, 1, 0, 1, 1, 0, 0}});
    s.qc.n_cells = 1;
    s.qc.n_flagged_cells = 1;
    s.qc.per_flag["fragment_prior"] = 1;
    s.has_qc = true;
    s.trace.n_components = {{{10, 3}, {50, 1}}, {{10, 4}, {50, 1}}};
    s.trace.stability.history_window = 20;
    s.trace.stability.change_frac = 0.125;
    s.trace.stability.cell_drift = 0.02;
    s.has_trace = true;
    s.flags = 1 | 2 | 4 | 8;

    const std::string path = tmp.file("chunk-7.report");
    write_chunk_report_summary(path, s);
    const ChunkReportSummary r = read_chunk_report_summary(path);
    EXPECT_EQ(r.chunk_id, 7);
    EXPECT_EQ(r.component, 2);
    EXPECT_EQ(r.n_core, 10);
    EXPECT_EQ(r.gene_counts, s.gene_counts);
    ASSERT_EQ(r.molecules.size(), 1u);
    EXPECT_DOUBLE_EQ(r.molecules[0].x, 1.5);
    EXPECT_EQ(r.molecules[0].ncv_rgb, 0x112233u);
    ASSERT_EQ(r.cells.size(), 1u);
    EXPECT_DOUBLE_EQ(r.cells[0].purity, 0.9);
    ASSERT_EQ(r.polygons.size(), 1u);
    EXPECT_EQ(r.polygons[0].xy.size(), 8u);
    EXPECT_EQ(r.qc.per_flag.at("fragment_prior"), 1);
    ASSERT_EQ(r.trace.n_components.size(), 2u);
    EXPECT_EQ(r.trace.n_components[1].at(10), 4);
    EXPECT_DOUBLE_EQ(r.trace.stability.change_frac, 0.125);
    EXPECT_TRUE(r.has_cells());
    EXPECT_TRUE(r.has_polygons());
    EXPECT_TRUE(r.has_qc);
    EXPECT_TRUE(r.has_trace);
}

TEST(ChunkReportCli, OneChunkPlotReportMatchesTheMonoliths) {
    TempDir tmp("chunk_report_one");
    const std::string f = write_field(tmp, "field.csv");
    const std::string opts = " -m 5 -s 6 --iters 20 -t 1 --skip-ncv-color -p";
    const std::string mono = tmp.file("mono");
    const std::string chunk = tmp.file("chunk");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --no-chunks -o '" + mono + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, "run '" + f + "'" + opts + " --chunks-force -o '" + chunk + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    for (const char* file : {"dataset_report.html", "segmentation_report.html"}) {
        const std::string a = report_body(read_text_file(fs::path(mono) / file));
        const std::string b = report_body(read_text_file(fs::path(chunk) / file));
        EXPECT_EQ(a, b) << file;
    }
}

TEST(ChunkReportCli, SeveralChunksWriteOneReportWithTheSchematic) {
    TempDir tmp("chunk_report_multi");
    const std::string f = write_field(tmp, "field.csv");
    const std::string opts =
        " -m 5 -s 4 --iters 15 -t 1 --n-clusters 2 --chunk-size 5000 -p";
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
                               "' --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    const std::string dataset = read_text_file(o / "dataset_report.html");
    const std::string seg = read_text_file(o / "segmentation_report.html");
    EXPECT_NE(dataset, seg);
    for (const std::string& html : {dataset, seg}) {
        EXPECT_NE(html.find("id=\"split\""), std::string::npos);
        EXPECT_NE(html.find("Tissue pieces and chunks"), std::string::npos);
        EXPECT_NE(html.find("data:image/png;base64,"), std::string::npos);
        EXPECT_NE(html.find("Report sample"), std::string::npos);
    }
    for (const char* section : {"ds-summary", "ds-overview", "ds-insets", "ds-artifacts",
                                "ds-genes", "ds-structure"}) {
        EXPECT_NE(dataset.find(std::string("id=\"") + section + "\""), std::string::npos) << section;
    }
    for (const char* section : {"qc-summary", "qc-maps", "qc-gallery", "qc-dist", "qc-conv",
                                "qc-manifold"}) {
        EXPECT_NE(seg.find(std::string("id=\"") + section + "\""), std::string::npos) << section;
    }
    // The summaries of every chunk were left next to the scratch results.
    int reports = 0;
    for (const auto& entry : fs::directory_iterator(scratch)) {
        if (entry.path().extension() == ".report") ++reports;
    }
    EXPECT_GE(reports, 2);
}

}  // namespace
