// Tests of the whole-run HTML report of a chunked piece: the per-chunk summary
// round trip, the one-chunk report against the monolith's, and a multi-chunk
// report with the split schematic.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <random>
#include <regex>
#include <string>
#include <vector>

#include "baysor/chunked/chunks.h"
#include "baysor/chunked/chunk_report.h"
#include "test_chunk_helpers.h"
#include "test_cov_helpers.h"

#include <nlohmann/json.hpp>

namespace {

using namespace baysor;
using baysor_test::TempDir;
using baysor_test::read_text_file;
using baysor_test::write_field;
using baysor_test::cli::run_cli;
namespace fs = std::filesystem;

/// Remove one <details> section (with its nested sections) by element id.
std::string remove_section(std::string html, const std::string& id) {
    const std::string key = "id=\"" + id + "\"";
    const std::size_t at = html.find(key);
    if (at == std::string::npos) return html;
    const std::size_t start = html.rfind("<details", at);
    if (start == std::string::npos) return html;
    int depth = 0;
    std::size_t i = start;
    while (i < html.size()) {
        if (html.compare(i, 8, "<details") == 0) {
            ++depth;
            i += 8;
        } else if (html.compare(i, 10, "</details>") == 0) {
            --depth;
            i += 10;
            if (depth == 0) break;
        } else {
            ++i;
        }
    }
    return html.erase(start, i - start);
}

/// The parts of the chunk report that are not the run's data: the split
/// section (schematic and plan notes), its section link and the command line.
std::string report_body(std::string html) {
    html = remove_section(std::move(html), "split");
    html = std::regex_replace(html, std::regex("<a href=\"#split\">Split run</a>"), "");
    html = std::regex_replace(html,
                              std::regex("<td>Command</td><td>.*?</td></tr>"),
                              "<td>Command</td><td>CMD</td></tr>");
    // The split schematic is one more interned image before the QC maps, so
    // the ids of the images after it shift; the payloads do not.
    html = std::regex_replace(html, std::regex("data-image-id=\"[0-9]+\""),
                              "data-image-id=\"ID\"");
    html = std::regex_replace(html, std::regex("data-image-ref=\"[0-9]+\""),
                              "data-image-ref=\"ID\"");
    return html;
}

/// The gene-manifold payload: one point per gene with at least one molecule.
nlohmann::json manifold_payload(const std::string& html) {
    const std::string begin = "<script type=\"application/json\" class=\"mf-data\">";
    const std::size_t at = html.find(begin);
    if (at == std::string::npos) return nlohmann::json();
    const std::size_t from = at + begin.size();
    const std::size_t to = html.find("</script>", from);
    if (to == std::string::npos) return nlohmann::json();
    return nlohmann::json::parse(html.substr(from, to - from));
}


/// Two tissue blobs far enough apart for two pieces (`[sections] gap = 50`). `extra_gene`: a
/// gene "A0" (sorting before G1) that only the second piece has. 5 x 5 cells
/// of 40 molecules per blob: 1,000 rows each (TCHUNK-2).
std::string write_two_blobs(const TempDir& tmp, const std::string& name, bool extra_gene = false) {
    std::mt19937 rng(7);
    std::normal_distribution<double> jitter(0.0, 2.5);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene\n";
    for (int blob = 0; blob < 2; ++blob) {
        const double x0 = 240.0 * blob;
        for (int cj = 0; cj < 5; ++cj) {
            for (int ci = 0; ci < 5; ++ci) {
                const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
                for (int m = 0; m < 40; ++m) {
                    f << x0 + ci * 12.0 + 6.0 + jitter(rng) << ','
                      << cj * 12.0 + 6.0 + jitter(rng) << ",";
                    if (extra_gene && blob == 1 && m % 8 == 0) f << "A0\n";
                    else f << "G" << g0 << "\n";
                }
            }
        }
    }
    return tmp.file(name);
}

TEST(ChunkReport, SummaryRoundTrip) {
    TempDir tmp("chunk_report_summary");
    ChunkReportSummary s;
    s.chunk_id = 7;
    s.section = 2;
    s.n_core = 10;
    ChunkReportMolecule m;
    m.x = 1.5; m.y = 2.5; m.z = 3.5; m.gene = 1; m.confidence = 0.25f;
    m.cluster = 2; m.assignment_confidence = 0.75f; m.prior = 9; m.cell = 4;
    m.ncv_rgb = 0x112233;
    s.molecules.push_back(m);
    s.distances = {0.5, 1.5};
    s.trace.n_components = {{10, 50}, {3, 1, 4, 1}};
    s.trace.stability.history_window = 20;
    s.trace.stability.change_frac = 0.125;
    s.trace.stability.cell_drift = 0.02;
    s.has_trace = true;

    const std::string path = tmp.file("chunk-7.report");
    write_chunk_report_summary(path, s);
    const ChunkReportSummary r = read_chunk_report_summary(path);
    EXPECT_EQ(r.chunk_id, 7);
    EXPECT_EQ(r.section, 2);
    EXPECT_EQ(r.n_core, 10);
    ASSERT_EQ(r.molecules.size(), 1u);
    EXPECT_DOUBLE_EQ(r.molecules[0].x, 1.5);
    EXPECT_EQ(r.molecules[0].ncv_rgb, 0x112233u);
    ASSERT_EQ(r.trace.n_components.size(), 2u);
    EXPECT_EQ(r.trace.n_components, s.trace.n_components);
    EXPECT_EQ(r.trace.n_components.count(1, 0), 4);
    EXPECT_DOUBLE_EQ(r.trace.stability.change_frac, 0.125);
    EXPECT_TRUE(r.has_trace);
}

// The scratch prefix carries the format version: the current one is read
// back, another one is refused with the one message.
TEST(ChunkReport, FormatVersionIsChecked) {
    TempDir tmp("chunk_report_version");
    ChunkReportSummary s;
    s.chunk_id = 1;
    s.trace.n_components = {{10}, {5}};
    s.has_trace = true;
    const std::string path = tmp.file("chunk-1.report");
    write_chunk_report_summary(path, s);
    EXPECT_EQ(read_chunk_report_summary(path).chunk_id, 1);

    // The version is a little-endian int32 right after the 12-byte magic.
    const std::string bytes = read_text_file(path);
    ASSERT_GE(bytes.size(), 16u);
    EXPECT_EQ(static_cast<unsigned char>(bytes[12]), static_cast<unsigned char>(kScratchVersion));
    EXPECT_EQ(bytes[13] | bytes[14] | bytes[15], 0);
    for (int version : {kScratchVersion - 1, kScratchVersion + 1}) {
        std::string other = bytes;
        other[12] = static_cast<char>(version);
        const std::string vpath = tmp.file("chunk-v" + std::to_string(version) + ".report");
        std::ofstream(vpath, std::ios::binary)
            .write(other.data(), static_cast<std::streamsize>(other.size()));
        try {
            read_chunk_report_summary(vpath);
            FAIL() << "expected a format-version refusal of version " << version;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("written by another build; run without --resume"),
                      std::string::npos) << e.what();
        }
    }
}

// The report streams the outline sidecars and keeps only the polygons of the
// windows it draws: a piece with a million cells never materialises them.
TEST(ChunkReport, OutlinesAreReadForTheWindowsOnly) {
    TempDir tmp("chunk_report_outlines");
    PolygonCollection all;
    auto add = [&](int cell, double x0, double y0) {
        Eigen::MatrixXd m(2, 4);
        m << x0, x0 + 1, x0 + 1, x0,
             y0, y0, y0 + 1, y0 + 1;
        all.push_back(baysor_test::cell_polygon(cell, std::move(m)));
    };
    add(1, 0, 0);
    add(2, 10, 0);
    add(3, 1000, 1000);
    const std::string path = tmp.file("final.outline");
    write_chunk_outlines(path, all);
    // The two windows' outlines, plus the component's cell-id offset.
    std::vector<BBox> windows = {{-5, -5, 5, 5}, {990, 990, 1010, 1010}};
    PolygonCollection kept;
    EXPECT_EQ(read_chunk_outlines_in_windows(path, windows, /*cell_offset=*/100, &kept), 2u);
    ASSERT_EQ(kept.size(), 2u);
    const auto* p101 = baysor_test::find_cell_polygon(kept, 101);
    const auto* p103 = baysor_test::find_cell_polygon(kept, 103);
    ASSERT_NE(p101, nullptr);
    ASSERT_NE(p103, nullptr);
    EXPECT_EQ(p101->polygon.cols(), 4);
    // A window that holds no cell keeps none.
    PolygonCollection none;
    EXPECT_EQ(read_chunk_outlines_in_windows(path, {{500, 500, 600, 600}}, 0, &none), 0u);
    EXPECT_TRUE(none.empty());
    // The reader expects the caller to have checked the sidecar's presence;
    // the report warns about a missing sidecar and continues.
    PolygonCollection absent;
    EXPECT_THROW(read_chunk_outlines_in_windows(tmp.file("absent.outline"), windows, 0, &absent),
                 std::runtime_error);
}

// STORE-5 (report side): a store opened from disk knows its chunks' boxes, and
// the inset reader finds the chunks of a window away from the origin. The box is
// the territory's, so it is padded by the halo: a chunk whose territory box no
// longer reaches the window is still read.
TEST(ChunkReport, StoreInsetsReadTheChunkBoxesFromDisk) {
    TempDir tmp("chunk_report_store_insets");
    const std::string f = write_field(tmp, "field.csv", 10, 8, 11, 200);
    const std::string cfg = tmp.write("molecules1200.toml", "[chunks]\nmolecules = 1200\n");
    const std::string opts =
        " -m 5 -s 6 --iters 10 -t 1 --n-clusters 2 -c '" + cfg + "' --skip-ncv-color";
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
                               "' --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const ChunkStore store(scratch);
    const ChunkStoreMeta& meta = store.meta();
    ASSERT_GE(meta.chunks.size(), 2u);
    ASSERT_GT(meta.halo_um, 20.0);
    const auto mol_path = [&](int id) {
        return (fs::path(scratch) / ("chunk-" + std::to_string(id) + ".mol")).string();
    };
    const auto count_core_in_window = [&](const BBox& w) {
        std::size_t n = 0;
        for (const auto& c : meta.chunks) {
            ChunkRowStream rows(store, c.id);
            while (rows.next()) {
                const ChunkStoreRow& row = rows.row();
                if (!row.core) continue;
                if (row.x < w.x_min || row.x > w.x_max || row.y < w.y_min || row.y > w.y_max) {
                    continue;
                }
                ++n;
            }
        }
        return n;
    };
    const auto read = [&](const ChunkStore& s, const BBox& w) {
        const std::vector<BBox> windows{w};
        const std::vector<BBox> drawn{w};
        ChunkInsetMoleculeOptions options;
        options.n_report_genes = 4;
        options.n_clusters = 2;
        InsetMolecules rows;
        const std::vector<int> sections{1};
        const std::string no_table;  // no molecule table: the store is the fallback
        const std::size_t kept =
            read_inset_molecules(s, no_table, sections, windows, drawn, options, &rows);
        EXPECT_EQ(rows.x.size(), kept);
        for (std::size_t i = 0; i < rows.x.size(); ++i) {
            EXPECT_GE(rows.x[i], w.x_min);
            EXPECT_LE(rows.x[i], w.x_max);
        }
        return kept;
    };
    // A window in the middle of the field, far from the origin: a store whose
    // boxes were all (0, 0, 0, 0) skipped every chunk here.
    const ChunkStoreChunk& c = meta.chunks[1];
    const BBox middle{(c.box.x_min + c.box.x_max) / 2 - 10, (c.box.y_min + c.box.y_max) / 2 - 10,
                      (c.box.x_min + c.box.x_max) / 2 + 10, (c.box.y_min + c.box.y_max) / 2 + 10};
    const std::size_t expected = count_core_in_window(middle);
    ASSERT_GT(expected, 0u);
    EXPECT_EQ(read(store, middle), expected);

    // The pad: shrink the first chunk's box by less than the halo on its right
    // edge and read a window inside the removed sliver. Its rows are outside the
    // box and are still found.
    const double shrink = meta.halo_um / 2.0;
    nlohmann::json j = nlohmann::json::parse(
        read_text_file(fs::path(scratch) / "chunks.json"));
    const int id = meta.chunks.front().id;
    double x_max = 0;
    for (auto& chunk : j["chunks"]) {
        if (chunk.at("id").get<int>() != id) continue;
        x_max = chunk.at("box").at(2).get<double>();
        chunk["box"][2] = x_max - shrink;
    }
    ASSERT_GT(x_max, shrink + 1.0);
    {
        std::ofstream f(fs::path(scratch) / "chunks.json", std::ios::binary | std::ios::trunc);
        f << j.dump() << "\n";
    }
    const ChunkStore shrunk(scratch);
    const BBox sliver{x_max - shrink + 1.0, shrunk.meta().chunks.front().box.y_min + 1.0,
                      x_max - 1.0, shrunk.meta().chunks.front().box.y_max - 1.0};
    const std::size_t sliver_expected = count_core_in_window(sliver);
    ASSERT_GT(sliver_expected, 0u);
    EXPECT_EQ(read(shrunk, sliver), sliver_expected);

    // Two overlapping windows: a molecule in both is counted in each window's
    // stats once, but its row is pushed once into the drawn set.
    const BBox overlap_a{middle.x_min, middle.y_min, middle.x_max, middle.y_max};
    const BBox overlap_b{middle.x_min + 8, middle.y_min, middle.x_max + 8, middle.y_max};
    const auto count_core_in_union = [&](const BBox& a, const BBox& b) {
        std::size_t n = 0;
        for (const auto& chunk : meta.chunks) {
            ChunkRowStream rows(store, chunk.id);
            while (rows.next()) {
                const ChunkStoreRow& row = rows.row();
                if (!row.core) continue;
                const bool in_a = row.x >= a.x_min && row.x <= a.x_max &&
                                  row.y >= a.y_min && row.y <= a.y_max;
                const bool in_b = row.x >= b.x_min && row.x <= b.x_max &&
                                  row.y >= b.y_min && row.y <= b.y_max;
                if (in_a || in_b) ++n;
            }
        }
        return n;
    };
    const std::size_t in_a = count_core_in_window(overlap_a);
    const std::size_t in_b = count_core_in_window(overlap_b);
    const std::size_t in_union = count_core_in_union(overlap_a, overlap_b);
    ASSERT_GT(in_union, 0u);
    ASSERT_LT(in_union, in_a + in_b);  // the windows really overlap
    InsetMolecules overlap_rows;
    ChunkInsetMoleculeOptions overlap_options;
    overlap_options.n_report_genes = 4;
    overlap_options.n_clusters = 2;
    const std::vector<int> overlap_sections{1};
    const std::vector<BBox> overlap_windows{overlap_a, overlap_b};
    const std::size_t overlap_kept = read_inset_molecules(
        store, "", overlap_sections, overlap_windows, overlap_windows, overlap_options,
        &overlap_rows);
    EXPECT_EQ(overlap_rows.x.size(), overlap_kept);
    EXPECT_EQ(overlap_kept, in_union);
    EXPECT_EQ(overlap_rows.windows[0].molecules, static_cast<std::int64_t>(in_a));
    EXPECT_EQ(overlap_rows.windows[1].molecules, static_cast<std::int64_t>(in_b));

    // A section set that leaves out a chunk whose .seg is deleted must not
    // read it (a failed section keeps no .seg).
    const ChunkStoreChunk& excluded_chunk = meta.chunks.back();
    fs::remove(fs::path(scratch) / ("chunk-" + std::to_string(excluded_chunk.id) + ".seg"));
    InsetMolecules excluded_rows;
    ChunkInsetMoleculeOptions excluded_options;
    excluded_options.n_report_genes = 4;
    excluded_options.n_clusters = 2;
    const std::vector<int> excluded_sections{excluded_chunk.section + 1};
    EXPECT_NO_THROW(read_inset_molecules(store, "", excluded_sections, {middle}, {middle},
                                         excluded_options, &excluded_rows));
    EXPECT_TRUE(excluded_rows.x.empty());
}

// A one-chunk section has no Split section or nav link, and its full NCV
// colours carry the gene manifold.
TEST(ChunkReportCli, OneChunkSectionHasNoSplitSection) {
    TempDir tmp("chunk_report_one");
    const std::string f = write_field(tmp, "field.csv", 10, 8, 11, 200);
    const std::string opts = " -m 5 -s 6 --iters 10 -t 1 -p --ncv-method full";
    const std::string run = tmp.file("run");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + run + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string html = read_text_file(fs::path(run) / "report.html");
    // R1: a single one-chunk piece has no Split section or nav link.
    EXPECT_EQ(html.find("id=\"split\""), std::string::npos);
    EXPECT_EQ(html.find("<a href=\"#split\">Split run</a>"), std::string::npos);
    for (const char* section : {"ds-summary", "ds-overview", "ds-insets", "ds-artifacts",
                                "ds-genes", "qc-maps", "qc-dist", "qc-conv", "qc-manifold"}) {
        EXPECT_NE(html.find(std::string("id=\"") + section + "\""), std::string::npos) << section;
    }
    EXPECT_EQ(html.find("no data"), std::string::npos);
    // The manifold payload of the full NCV colours is present and covers every gene.
    const nlohmann::json mb = manifold_payload(html);
    ASSERT_FALSE(mb.is_null());
    ASSERT_EQ(mb.at("m").get<int>(), 4);
    ASSERT_EQ(mb.at("q").size(), mb.at("m").get<std::size_t>());
}

TEST(ChunkReportCli, SeveralChunksWriteOneReportWithTheSchematic) {
    TempDir tmp("chunk_report_multi");
    const std::string f = write_field(tmp, "field.csv", 10, 8, 11, 200);
    // --ncv-method full: the NCV manifold and its per-gene sums are the full
    // colours' (the fast colours draw no NCV manifold, as in a monolith run).
    const std::string cfg = tmp.write("molecules1200.toml", "[chunks]\nmolecules = 1200\n");
    const std::string opts =
        " -m 5 -s 4 --iters 10 -t 1 --n-clusters 2 -c '" + cfg + "' -p --ncv-method full";
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
                               "' --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    const std::string html = read_text_file(o / "report.html");
    EXPECT_FALSE(fs::exists(o / "dataset_report.html"));
    EXPECT_FALSE(fs::exists(o / "segmentation_report.html"));
    EXPECT_NE(html.find("id=\"split\""), std::string::npos);
    EXPECT_NE(html.find("Tissue sections and chunks"), std::string::npos);
    EXPECT_NE(html.find("data:image/png;base64,"), std::string::npos);
    EXPECT_NE(html.find("Report sample"), std::string::npos);
    // One page with the three tabs and their sections.
    for (const char* tab : {"tab-stats", "tab-dataset", "tab-qc"}) {
        EXPECT_NE(html.find(std::string("id=\"") + tab + "\""), std::string::npos) << tab;
    }
    for (const char* section : {"ds-summary", "ds-overview", "ds-insets", "ds-artifacts",
                                "ds-genes", "qc-maps", "qc-dist", "qc-conv",
                                "qc-manifold"}) {
        EXPECT_NE(html.find(std::string("id=\"") + section + "\""), std::string::npos) << section;
    }
    EXPECT_EQ(html.find("no data"), std::string::npos);
    // The outlines come from the chunks' sidecars, not a whole-piece GeoJSON.
    EXPECT_NE(html.find("<path d="), std::string::npos);
    // The convergence chart plots the stop statistic: a true log axis and the
    // 0.1 % line.
    const std::size_t conv = html.find("data-fig=\"qc-convergence\"");
    ASSERT_NE(conv, std::string::npos);
    const std::string conv_html = html.substr(conv, 20000);
    EXPECT_NE(conv_html.find("0.1 %"), std::string::npos);
    EXPECT_NE(conv_html.find("data-chart"), std::string::npos);
    // The gene manifold covers every gene with molecules, across all chunks.
    const nlohmann::json mf = manifold_payload(html);
    ASSERT_FALSE(mf.is_null());
    ASSERT_EQ(mf.at("m").get<int>(), 4);  // G1..G4, none dropped at a boundary
    ASSERT_EQ(mf.at("q").size(), mf.at("m").get<std::size_t>());
    std::int64_t in_manifold = 0;
    for (const auto& q : mf.at("q")) in_manifold += q.get<std::int64_t>();
    // The summaries, traces and NCV gene sums of every chunk were left next
    // to the scratch results, and the report's molecule total is exact.
    const nlohmann::json chunks =
        nlohmann::json::parse(read_text_file(fs::path(scratch) / "chunks.json"));
    const auto& list = chunks.at("chunks");
    ASSERT_GE(list.size(), 2u);
    std::int64_t total_core = 0;
    for (const auto& c : list) total_core += c.at("core_rows").get<std::int64_t>();
    EXPECT_EQ(in_manifold, total_core);
    int reports = 0, traces = 0, sums = 0, outlines = 0;
    for (const auto& entry : fs::directory_iterator(scratch)) {
        if (entry.path().extension() == ".report") ++reports;
        if (entry.path().extension() == ".conv") ++traces;
        if (entry.path().extension() == ".ncs") ++sums;
    }
    for (const auto& entry : fs::directory_iterator(fs::path(scratch) / "final")) {
        if (entry.path().extension() == ".outline") ++outlines;
    }
    EXPECT_EQ(reports, static_cast<int>(list.size()));
    EXPECT_EQ(traces, static_cast<int>(list.size()));
    EXPECT_EQ(sums, static_cast<int>(list.size()));
    EXPECT_EQ(outlines, static_cast<int>(list.size()));
    EXPECT_NE(html.find(" (" + std::to_string(total_core) + ")<"), std::string::npos);
}

TEST(ChunkReportCli, TwoSectionsWriteOneReportForTheWholeRun) {
    TempDir tmp("chunk_report_two_sections");
    const std::string f = write_two_blobs(tmp, "two.csv");
    const std::string cfg = tmp.write("cfg600.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 600\n");
    const std::string opts =
        " -m 5 -s 4 --iters 8 -t 1 --n-clusters 2 -c '" + cfg + "' -p"
        " --ncv-method full";
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
                               "' --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    // The pieces share the run's files: there are no per-piece directories.
    EXPECT_FALSE(fs::exists(o / "sections"));
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_counts.loom", "report.html"}) {
        EXPECT_TRUE(fs::exists(o / file)) << file;
    }
    const std::string html = read_text_file(o / "report.html");
    // One report for the whole run, covering both pieces and their chunks.
    const std::size_t split = html.find("id=\"split\"");
    ASSERT_NE(split, std::string::npos);
    EXPECT_NE(html.find("<td><b>1</b></td>", split), std::string::npos);
    EXPECT_NE(html.find("<td><b>2</b></td>", split), std::string::npos);
    EXPECT_NE(html.find("Tissue sections and chunks"), std::string::npos);
    // PIECES-2: run_info.json of the chunked run of two pieces has the chunk block and the process peak.
    const auto info = nlohmann::json::parse(read_text_file(o / "run_info.json"));
    EXPECT_TRUE(info.contains("chunks") && info["chunks"].is_object()) << info.dump();
    EXPECT_GT(info.value("peak_rss_bytes", std::int64_t{0}), 0) << info.dump();
    EXPECT_EQ(info["sections"]["count"], 2);
    // Every chunk of both pieces left a summary and a trace, and the report's
    // total is the whole run's core-molecule count.
    const nlohmann::json chunks =
        nlohmann::json::parse(read_text_file(fs::path(scratch) / "chunks.json"));
    const auto& list = chunks.at("chunks");
    ASSERT_GE(list.size(), 4u);
    std::int64_t total_core = 0;
    for (const auto& c : list) total_core += c.at("core_rows").get<std::int64_t>();
    int reports = 0;
    for (const auto& entry : fs::directory_iterator(scratch)) {
        if (entry.path().extension() == ".report") ++reports;
    }
    EXPECT_EQ(reports, static_cast<int>(list.size()));
    EXPECT_NE(html.find(" (" + std::to_string(total_core) + ")<"), std::string::npos);
    // The cell table holds both pieces' cells (their ids are offset).
    EXPECT_NE(html.find("Cell statistics</td><td>"), std::string::npos);
    // The gene manifold of one piece is drawn (the report has one).
    EXPECT_FALSE(manifold_payload(html).is_null());
    // E-27 (CHUNKOUT-OD-4): the noise model, the convergence and the manifold
    // are the fits of the piece with the most molecules, and the split section
    // names it.
    std::int64_t per_section[3] = {0, 0, 0};
    for (const auto& c : list) {
        const int section = c.at("section").get<int>();
        if (section >= 1 && section <= 2) {
            per_section[section] += c.at("core_rows").get<std::int64_t>();
        }
    }
    const int largest = per_section[2] > per_section[1] ? 2 : 1;
    const std::string charts = "Charts from</td><td>section " + std::to_string(largest);
    EXPECT_NE(html.find(charts, split), std::string::npos) << html.substr(split, 4000);
}

// REPORT3-4: the Summary's Scale row takes scale_std from the same section as
// its scale (the "Charts from" largest section), not from the first section.
TEST(ChunkReportCli, ScaleRowUsesTheLargestSectionsScaleStd) {
    TempDir tmp("chunk_report_scale_std");
    std::mt19937 rng(9);
    std::normal_distribution<double> jitter(0.0, 1.5);
    std::ofstream f(tmp.path / "two_prior.csv");
    f.precision(10);
    f << "x,y,gene,prior\n";
    int cell = 0;
    for (int blob = 0; blob < 2; ++blob) {
        const double step = blob == 0 ? 12.0 : 24.0;
        const int side = blob == 0 ? 6 : 8;
        const int per_cell = blob == 0 ? 20 : 90;
        for (int cj = 0; cj < side; ++cj) {
            for (int ci = 0; ci < side; ++ci) {
                ++cell;
                const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
                for (int m = 0; m < per_cell; ++m) {
                    f << 400.0 * blob + ci * step + step / 2 + jitter(rng) << ','
                      << cj * step + step / 2 + jitter(rng) << ",G" << g0 + m % 2 << ',' << cell
                      << "\n";
                }
            }
        }
    }
    f.close();
    const std::string csv = tmp.file("two_prior.csv");
    const std::string cfg = tmp.write("cfg.toml", "[sections]\ngap = 50\n");
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    auto r = run_cli(tmp, "run '" + csv + "' :prior --unassigned-prior-label 0 -m 5 --iters 8"
                                " -t 1 --n-clusters 2 --skip-ncv-color -p -c '" + cfg +
                                "' --chunk-scratch '" + scratch + "' --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string html = read_text_file(fs::path(out) / "report.html");
    const std::size_t split = html.find("id=\"split\"");
    ASSERT_NE(split, std::string::npos);
    const std::size_t charts = html.find("Charts from</td><td>section ", split);
    ASSERT_NE(charts, std::string::npos) << html.substr(split, 2000);
    const std::string charts_prefix = "Charts from</td><td>section ";
    const int largest = std::stoi(html.substr(charts + charts_prefix.size(), 1));
    const nlohmann::json largest_params = nlohmann::json::parse(
        read_text_file(fs::path(scratch) / ("global-params-" + std::to_string(largest) + ".json")));
    const int other = largest == 1 ? 2 : 1;
    const nlohmann::json other_params = nlohmann::json::parse(
        read_text_file(fs::path(scratch) / ("global-params-" + std::to_string(other) + ".json")));
    const std::string largest_std = largest_params.at("scale_std").get<std::string>();
    const std::string other_std = other_params.at("scale_std").get<std::string>();
    ASSERT_FALSE(largest_std.empty());
    ASSERT_NE(largest_std, other_std);
    const std::string scale_key = "Scale</td><td>";
    const std::size_t row = html.find(scale_key);
    ASSERT_NE(row, std::string::npos);
    const std::size_t end = html.find("</td>", row + scale_key.size());
    const std::string scale_row = html.substr(row, end - row);
    EXPECT_NE(scale_row.find(largest_std), std::string::npos) << scale_row;
    EXPECT_EQ(scale_row.find(other_std), std::string::npos) << scale_row;
}

TEST(ChunkReportCli, ResumeKeepsTheChunksOfTheFinishedSections) {
    // RUNNER-1: starting piece 2 deleted the .seg files of piece 1, so a resumed run
    // segmented the finished piece again.
    TempDir tmp("chunk_two_sections_resume");
    const std::string f = write_two_blobs(tmp, "two.csv");
    const std::string cfg = tmp.write("cfg600.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 600\n");
    const std::string opts =
        " -m 5 -s 4 --iters 12 -t 1 --n-clusters 2 -c '" + cfg + "'"
        " --ncv-method no";
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    const std::string run = "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
                            "' --keep-scratch -o '" + out + "'";
    // Chunks 1-2 are piece 1, chunks 3-4 piece 2: stop in the first chunk of piece 2.
    auto first = run_cli(tmp, run, "BAYSOR_TEST=interrupt_at=chunk:3");
    ASSERT_EQ(first.exit_code, 143) << first.out << first.err;
    for (int chunk : {1, 2, 3}) {
        EXPECT_TRUE(fs::exists(fs::path(scratch) / ("chunk-" + std::to_string(chunk) + ".seg")))
            << chunk;
    }
    const auto resumed = run_cli(tmp, run + " --resume");
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out << resumed.err;
    const std::string log = resumed.out + resumed.err;
    // The runner numbers the chunks within their piece, as the finalisation
    // does: piece 1's two chunks and piece 2's first were finished by run 1 and
    // are kept, and only the interrupted chunk is segmented again.
    std::size_t kept = 0;
    for (std::size_t at = log.find("finished by an earlier run"); at != std::string::npos;
         at = log.find("finished by an earlier run", at + 1)) {
        ++kept;
    }
    EXPECT_EQ(kept, 3u) << log;
    EXPECT_NE(log.find("Chunk 2/2 (section 2"), std::string::npos) << log;
    EXPECT_EQ(log.find("(section 1"), std::string::npos) << log;
}

TEST(ChunkReportCli, AFailedReportKeepsTheScratchAndResumeWritesIt) {
    // MAIN-3: a chunked run that ended with exit code 3 deleted its scratch, so the failed step
    // could only be redone by running everything again.
    TempDir tmp("chunk_failed_report");
    const std::string f = write_two_blobs(tmp, "two.csv");
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("molecules600.toml", "[chunks]\nmolecules = 600\n");
    const std::string run = "run '" + f + "' -m 5 -s 4 --iters 12 -t 1 --n-clusters 2 "
                            "-c '" + cfg + "' --ncv-method no -p -o '" + out + "'";
    fs::create_directories(fs::path(out) / "report.html");  // report.html cannot be written
    const auto first = run_cli(tmp, run);
    ASSERT_EQ(first.exit_code, 3) << first.out << first.err;
    const std::string log = first.out + first.err;
    EXPECT_NE(log.find("Error during the HTML report: Could not write"), std::string::npos);
    EXPECT_NE(log.find("report.html is not written."), std::string::npos);
    EXPECT_NE(log.find("--resume"), std::string::npos) << log;
    EXPECT_TRUE(fs::exists(fs::path(out) / "chunks"));
    fs::remove_all(fs::path(out) / "report.html");
    const auto resumed = run_cli(tmp, run + " --resume");
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out << resumed.err;
    EXPECT_TRUE(fs::is_regular_file(fs::path(out) / "report.html"));
    EXPECT_FALSE(fs::exists(fs::path(out) / "chunks"));
}

TEST(ChunkReportCli, AnInterruptionDuringTheLastChunkStopsTheRun) {
    // RUNCTL-4: a signal that arrived while the last chunk was being segmented was never
    // checked, and the run went on to the stitch and the outputs and exited 0.
    TempDir tmp("chunk_last_interrupt");
    const std::string f = write_two_blobs(tmp, "two.csv");
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("cfg600.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 600\n");
    const std::string run = "run '" + f + "' -m 5 -s 4 --iters 12 -t 1 --n-clusters 2 "
                            "-c '" + cfg + "' --ncv-method no -o '" + out + "'";
    const auto first = run_cli(tmp, run, "BAYSOR_TEST=interrupt_at=chunk:4");
    ASSERT_EQ(first.exit_code, 143) << first.out << first.err;
    EXPECT_FALSE(fs::exists(fs::path(out) / "segmentation.csv"));
    const auto resumed = run_cli(tmp, run + " --resume");
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out << resumed.err;
    EXPECT_TRUE(fs::exists(fs::path(out) / "segmentation.csv"));
}

// R1: more than one piece gets the Split section even when every piece is one
// chunk (the condition is >1 piece or >1 chunk).
TEST(ChunkReportCli, TwoSectionsOneChunkEachHasTheSplitSection) {
    TempDir tmp("chunk_report_two_sections_one_chunk");
    const std::string f = write_two_blobs(tmp, "two.csv");
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("gap50.toml", "[sections]\ngap = 50\n");
    auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 8 -t 1 --n-clusters 2"
                               " -c '" + cfg + "' --ncv-method no -p"
                               " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string html = read_text_file(fs::path(out) / "report.html");
    EXPECT_NE(html.find("id=\"split\""), std::string::npos);
    EXPECT_NE(html.find("<a href=\"#split\">Split run</a>"), std::string::npos);
    EXPECT_NE(html.find("Tissue sections and chunks"), std::string::npos);
}

// R8/O11: the report failure of a one-chunk piece uses the monolith's optional
// stage wording, exits with code 3, keeps the scratch and resumes.
TEST(ChunkReportCli, AFailedReportOfAOneChunkSectionEndsWithExitCode3) {
    TempDir tmp("chunk_report_one_fail");
    const std::string f = write_field(tmp, "field.csv", 8, 6, 15, 80);
    const std::string out = tmp.file("out");
    const std::string run = "run '" + f + "' -m 5 -s 4 --iters 8 -t 1"
                            " --ncv-method no -p -o '" + out + "'";
    const auto first = run_cli(tmp, run, "BAYSOR_TEST=fail_at=report");
    ASSERT_EQ(first.exit_code, 3) << first.out << first.err;
    const std::string log = first.out + first.err;
    EXPECT_NE(log.find("Error during the HTML report: simulated failure"), std::string::npos)
        << log;
    EXPECT_NE(log.find("report.html is not written."), std::string::npos) << log;
    EXPECT_TRUE(fs::exists(fs::path(out) / "chunks"));
    EXPECT_FALSE(fs::exists(fs::path(out) / "report.html"));
    for (const char* core : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_counts.loom"}) {
        EXPECT_TRUE(fs::exists(fs::path(out) / core)) << core;
    }
    const auto resumed = run_cli(tmp, run + " --resume");
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out << resumed.err;
    EXPECT_TRUE(fs::is_regular_file(fs::path(out) / "report.html"));
    EXPECT_FALSE(fs::exists(fs::path(out) / "chunks"));
}

TEST(ChunkReportCli, TheGeneManifoldColoursAreInTheReportsGeneOrder) {
    // CHUNKOUT-5: the cluster colours of the gene manifold were read with the first piece's gene
    // columns while the points are numbered in the union of the pieces' genes: a gene that only
    // the second piece has shifted every later gene by one.
    TempDir tmp("chunk_report_manifold_genes");
    const std::string cfg = tmp.write("cfg600.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 600\n");
    const std::string opts =
        " -m 5 -s 4 --iters 8 -t 1 --n-clusters 2 -c '" + cfg + "' -p"
        " --ncv-method full";
    std::map<std::string, std::map<std::string, int>> cluster_of_gene;  // run -> gene -> k
    for (const bool extra : {false, true}) {
        const std::string name = extra ? "extra" : "plain";
        const std::string f = write_two_blobs(tmp, name + ".csv", extra);
        const auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + tmp.file(name) + "'");
        ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
        const nlohmann::json mf =
            manifold_payload(read_text_file(fs::path(tmp.file(name)) / "report.html"));
        ASSERT_FALSE(mf.is_null());
        for (std::size_t i = 0; i < mf.at("g").size(); ++i) {
            cluster_of_gene[name][mf.at("g")[i].get<std::string>()] = mf.at("k")[i].get<int>();
        }
    }
    ASSERT_TRUE(cluster_of_gene["plain"].count("G1") && cluster_of_gene["plain"].count("G3"));
    EXPECT_NE(cluster_of_gene["plain"]["G1"], cluster_of_gene["plain"]["G3"]);
    for (const char* gene : {"G1", "G3"}) {
        ASSERT_TRUE(cluster_of_gene["extra"].count(gene)) << gene;
        EXPECT_EQ(cluster_of_gene["extra"][gene], cluster_of_gene["plain"][gene]) << gene;
    }
}

// REPORT3-16: the sampled report's inset reader reads the run's
// molecules.parquet through its row-group statistics and the chunk store as
// the fallback; both give the same rows and window statistics.
TEST(ChunkReport, ParquetInsetsMatchTheStoreFallback) {
    TempDir tmp("chunk_report_parquet_insets");
    const std::string f = write_field(tmp, "field.csv", 10, 8, 11, 200);
    const std::string cfg = tmp.write("molecules1200.toml", "[chunks]\nmolecules = 1200\n");
    const std::string opts =
        " -m 5 -s 6 --iters 10 -t 1 --n-clusters 2 -c '" + cfg +
        "' --skip-ncv-color --output-style parquet";
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
                               "' --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string table = (fs::path(out) / "molecules.parquet").string();
    ASSERT_TRUE(fs::is_regular_file(table));
    const ChunkStore store(scratch);
    const ChunkStoreMeta& meta = store.meta();
    ASSERT_GE(meta.chunks.size(), 2u);
    const ChunkStoreChunk& first = meta.chunks.front();
    const ChunkStoreChunk& last = meta.chunks.back();
    const std::vector<BBox> windows{
        {first.box.x_min + 1.0, first.box.y_min + 1.0, first.box.x_min + 25.0, first.box.y_min + 25.0},
        {last.box.x_min + 1.0, last.box.y_min + 1.0, last.box.x_min + 25.0, last.box.y_min + 25.0}};
    const std::vector<int> sections{1};
    ChunkInsetMoleculeOptions options;
    options.n_report_genes = 4;
    options.n_clusters = 2;
    options.gene_of = [](int, int gene) { return gene >= 1 && gene <= 4 ? gene : 0; };
    options.gene_of_name = [](const std::string& name) {
        return name.size() == 2 && name[0] == 'G' ? name[1] - '0' : 0;
    };
    InsetMolecules from_table, from_store;
    const std::size_t kept_table =
        read_inset_molecules(store, table, sections, windows, windows, options, &from_table);
    const std::size_t kept_store =
        read_inset_molecules(store, "", sections, windows, windows, options, &from_store);
    ASSERT_GT(kept_table, 0u);
    EXPECT_EQ(kept_table, kept_store);
    ASSERT_EQ(from_table.windows.size(), windows.size());
    ASSERT_EQ(from_store.windows.size(), windows.size());
    for (std::size_t i = 0; i < windows.size(); ++i) {
        EXPECT_EQ(from_table.windows[i].molecules, from_store.windows[i].molecules) << i;
        EXPECT_EQ(from_table.windows[i].drawn, from_store.windows[i].drawn) << i;
        EXPECT_EQ(from_table.windows[i].noise, from_store.windows[i].noise) << i;
        EXPECT_EQ(from_table.windows[i].gene_counts, from_store.windows[i].gene_counts) << i;
        EXPECT_EQ(from_table.windows[i].cluster_counts, from_store.windows[i].cluster_counts) << i;
    }
}

}  // namespace
