// Tests of the chunked CLI path (chunked/chunk_outputs.h and the run
// wiring): a section forced into one chunk writes one set of outputs, and a
// section cut into several chunks writes one set of outputs whose molecules,
// cells and counts add up, with a chunks block in run_info.json and a resume
// that keeps the chunk work.

#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <hdf5.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/reader.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "baysor/chunked/chunk_polygon_merge.h"
#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/sections.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/resource_estimate.h"
#include "test_sections_helpers.h"
#include "test_cov_helpers.h"
#include "test_chunk_helpers.h"
#include "test_image_helpers.h"
#include "test_arrow_helpers.h"
#include "test_h5_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;
using baysor_test::lines_of;
using baysor_test::csv_column;
using baysor_test::read_text_file;
using baysor_test::write_field;
using baysor_test::write_two_blobs;
using baysor_test::toml_value;
using baysor_test::cli::run_cli;
using baysor_test::h5_strings;
namespace fs = std::filesystem;


/// Two tissue blobs far enough apart for two sections (`[sections] gap = 50`), 4,000
/// molecules each.
/// The same field with a numeric transcript id column.
std::string with_transcript_ids(const TempDir& tmp, const std::string& from,
                                const std::string& name) {
    const std::vector<std::string> lines = lines_of(read_text_file(from));
    std::ofstream f(tmp.path / name);
    f << "transcript_id," << lines.front() << "\n";
    for (std::size_t i = 1; i < lines.size(); ++i) f << 1000000 + i << ',' << lines[i] << '\n';
    return tmp.file(name);
}

// WRITE-3 / D-15: the molecule table has one schema in every run: the
// input's transcript ids stay in the first column, `is_noise` is one boolean
// format, and both output styles name the columns alike (WRITE-18: the
// schema of a one-chunk run in both styles).
TEST(ChunkCli, OneChunkSectionWritesTheOutputSchemas) {
    TempDir tmp("chunk_schema");
    const std::string f = with_transcript_ids(tmp, write_field(tmp, "field.csv", 20, 15, 13, 400), "ids.csv");
    const std::string opts = " -m 5 -s 6 --iters 20 -t 1 --skip-ncv-color";
    for (const char* style : {"legacy", "parquet"}) {
        const std::string o = std::string(" --output-style ") + style;
        const std::string out = tmp.file(std::string("out_") + style);
        const auto r = run_cli(tmp, "run '" + f + "'" + opts + o + " -o '" + out + "'");
        ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
        if (std::string(style) == "legacy") {
            for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv"}) {
                EXPECT_TRUE(fs::exists(fs::path(out) / file)) << style << ' ' << file;
            }
            // D-15: the transcript id is the first column of the text table.
            const auto header = lines_of(read_text_file(fs::path(out) / "segmentation.csv")).front();
            EXPECT_EQ(header.substr(0, header.find(',')), "transcript_id") << header;
            continue;
        }
        for (const char* file : {"molecules.parquet", "cells.parquet", "cell_boundaries.parquet"}) {
            const auto table = baysor_test::arrow_test::read_parquet_table((fs::path(out) / file).string());
            ASSERT_NE(table, nullptr) << file;
            EXPECT_GT(table->num_rows(), 0) << file;
        }
        // D-15: the transcript id is the first column, uint64.
        const auto molecules = baysor_test::arrow_test::read_parquet_table((fs::path(out) / "molecules.parquet").string());
        ASSERT_NE(molecules, nullptr);
        ASSERT_GT(molecules->num_columns(), 0);
        EXPECT_EQ(molecules->field(0)->name(), "transcript_id");
        EXPECT_TRUE(molecules->field(0)->type()->Equals(*arrow::uint64()));
    }
}

/// A 3D field of 300 cells on a 20 µm lattice with copied molecules: the
/// graph of 3D data is a kNN graph, so the confidence stage's and the graph
/// stage's jitter draws give graphs with different edge counts.
std::string write_field_3d_with_copies(const TempDir& tmp, const std::string& name,
                                       unsigned seed, int copies) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> jitter(0.0, 3.0), height(3.0, 1.0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::string> rows;
    char buffer[160];
    for (int cj = 0; cj < 15; ++cj) {
        for (int ci = 0; ci < 20; ++ci) {
            const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
            for (int m = 0; m < 30; ++m) {
                std::snprintf(buffer, sizeof(buffer), "%.10g,%.10g,%.10g,G%d",
                              ci * 20.0 + 10.0 + jitter(rng), cj * 20.0 + 10.0 + jitter(rng),
                              height(rng), g0 + (u(rng) < 0.2 ? 1 : 0));
                rows.push_back(buffer);
            }
        }
    }
    const std::size_t original = rows.size();
    for (int c = 0; c < copies; ++c) rows.push_back(rows[rng() % original]);
    std::ofstream f(tmp.path / name);
    f << "x,y,z,gene\n";
    for (const auto& row : rows) f << row << "\n";
    return tmp.file(name);
}

// E-31: a section that is one chunk fits the MRF on the confidence adjacency;
// with copied molecules the 3D graph is a kNN graph and the run still
// completes and writes its tables.
TEST(ChunkCli, OneChunkSectionOf3dDataWithCopiedMoleculesRuns) {
    TempDir tmp("chunk_3d_copies");
    const std::string f = write_field_3d_with_copies(tmp, "field.csv", 5, 1000);
    const std::string opts = " -x x -y y -z z -g gene -m 5 -s 6 --iters 20 -t 1 --skip-ncv-color";
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_TRUE(fs::exists(fs::path(out) / "segmentation.csv"));
    EXPECT_TRUE(fs::exists(fs::path(out) / "segmentation_cell_stats.csv"));
}

// E3 follow-up boundary: the minimum workable limit of a section is the larger
// of the per-chunk minimum and the section-wide stages charged on what they
// hold for it (the streamed quantiles stage for this --skip-ncv-color field,
// about 130 MiB). One MiB below it is refused with the existing message; at
// the exact minimum the dry run plans.
TEST(ChunkCli, ABelowSectionMinimumLimitIsRefusedAndTheMinimumPlans) {
    TempDir tmp("chunk_small_limit");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 14, 400);
    ChunkModelInputs inputs;
    inputs.n_genes = 4;
    inputs.dims = 2;
    inputs.ncv_colors = false;
    const ChunkMinMemoryLimit need =
        chunk_min_memory_limit_for_section(12400, 0.4, 2, 4, 0, inputs);
    ASSERT_NE(need.stage, nullptr);
    const std::string below = std::to_string(need.bytes - (1LL << 20)) + "B";
    for (const char* mode : {" --dry-run", ""}) {
        const std::string out = tmp.file(std::string("out") + (mode[0] ? "_dry" : "_run"));
        const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 6 --iters 5 -t 1 --skip-ncv-color "
                                    "--memory-limit " + below + mode + " -o '" + out + "'");
        // CLI3-1: a refused dry-run plan exits 1 like the run itself.
        EXPECT_EQ(r.exit_code, 1) << below << mode << "\n" << r.out << r.err;
        if (mode[0] != '\0')
            EXPECT_NE(r.err.find("Error:"), std::string::npos) << below << "\n" << r.err;
        EXPECT_NE((r.out + r.err).find("below the smallest workable limit"), std::string::npos)
            << below << mode << "\n" << r.out << r.err;
        EXPECT_NE((r.out + r.err).find(need.stage->stage), std::string::npos)
            << below << mode << "\n" << r.out << r.err;
    }
    const std::string at = std::to_string(need.bytes) + "B";
    const std::string out = tmp.file("out_at_min");
    const auto ok = run_cli(tmp, "run '" + f + "' -m 5 -s 6 --iters 5 -t 1 --skip-ncv-color "
                                 "--memory-limit " + at + " --dry-run -o '" + out + "'");
    ASSERT_EQ(ok.exit_code, 0) << at << "\n" << ok.out << ok.err;
    EXPECT_NE(ok.all().find("Chunk plan (dry run"), std::string::npos)
        << at << "\n" << ok.all();
    EXPECT_EQ(ok.all().find("smallest workable limit"), std::string::npos)
        << at << "\n" << ok.all();
}

// PLAN-OVER-LIMIT: a plan whose predicted peak is above --memory-limit is
// never accepted: with a core cap that forces many chunk streams the
// molecule-table peak exceeds 200M, so the dry run refuses the plan (exit 1,
// naming the smallest workable limit) instead of printing a plan above the limit.
TEST(ChunkCli, APlanPredictedAboveTheLimitIsNeverAccepted) {
    TempDir tmp("chunk_plan_over_limit");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 14, 400);
    const std::string cfg = tmp.write("small_chunks.toml",
                                      "[chunks]\nmolecules = 100\n");
    const std::string out = tmp.file("out_over");
    const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 6 --iters 5 -t 1 "
                                 "--skip-ncv-color -c '" + cfg + "' "
                                 "--memory-limit 200M --dry-run -o '" + out + "'");
    EXPECT_EQ(r.exit_code, 1) << r.out << r.err;
    const std::string text = r.out + r.err;
    EXPECT_EQ(text.find("Chunk plan (dry run"), std::string::npos) << text;
    EXPECT_NE(text.find("below the smallest workable limit"), std::string::npos) << text;
}

// TESTA3-3: a real run cut into chunks by --memory-limit: the limit reaches
// the row cap, the plan's predicted peaks and the fits' EM budgets, not only
// the refusal at the minimum above.
TEST(ChunkCli, AMemoryLimitAboveTheMinimumCutsTheSectionAndRuns) {
    TempDir tmp("chunk_limit_cuts");
    // The field must hold more rows than the limit's core cap allows: the
    // section minimum carries the section-wide stages (about 91-114 MiB
    // fixed), so a small field's cap would hold it whole (TESTA3-3).
    const std::string f = write_field(tmp, "field.csv", 100, 100, 14, 400);
    constexpr std::int64_t kRows = 400400;  // 100 x 100 cells x 40 + 400 ambient
    ChunkModelInputs inputs;
    inputs.n_genes = 4;
    inputs.dims = 2;
    inputs.ncv_colors = false;
    const ChunkMinMemoryLimit need =
        chunk_min_memory_limit_for_section(kRows, 0.4, 2, 4, 0, inputs);
    ASSERT_NE(need.stage, nullptr);
    // The binding stage's row cap lands below the 400,400 rows, so the plan
    // cuts the section while every chunk's peak still fits the limit. The
    // margin (32,000 rows) also covers the halo of the smallest chunk the
    // planner may make, which the exact minimum of the run includes.
    const std::int64_t limit = need.bytes +
        static_cast<std::int64_t>(8 * 4000 * need.row_bytes);
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 6 --iters 5 -t 1 --skip-ncv-color"
                                   " --memory-limit " + std::to_string(limit) + "B"
                                   " --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << limit << "\n" << r.out << r.err;
    const fs::path o(out);
    const auto info = nlohmann::json::parse(read_text_file(o / "run_info.json"));
    ASSERT_TRUE(info.contains("chunks"));
    EXPECT_GE(info["chunks"]["n_chunks"].get<int>(), 2) << info["chunks"].dump();
    for (const auto& section : info["chunks"]["sections"]) {
        for (const auto& chunk : section["chunks"]) {
            EXPECT_LE(chunk["predicted_peak_bytes"].get<std::int64_t>(), limit)
                << chunk.dump();
        }
    }
    // The limit reached the fits: their EM budgets are derived from this
    // limit (clamped at 0 below the residency reserve), never the default
    // 6 GiB's multi-GiB ones.
    const auto fits = nlohmann::json::parse(read_text_file(o / "chunks" / "fits.json"));
    ASSERT_TRUE(fits.contains("sections")) << fits.dump();
    ASSERT_TRUE(fits["sections"].is_array());
    ASSERT_FALSE(fits["sections"].empty());
    for (const auto& fit : fits["sections"]) {
        EXPECT_LT(fit["noise_em_budget_bytes"].get<std::int64_t>(), limit) << fit.dump();
        EXPECT_LT(fit["profile_em_budget_bytes"].get<std::int64_t>(), limit) << fit.dump();
    }
    // The fill rule logged its budget line.
    const std::string log = r.out + r.err;
    EXPECT_NE(log.find("read per iteration; budget"), std::string::npos) << log;
    // Every molecule of the input is in the table.
    EXPECT_EQ(lines_of(read_text_file(o / "segmentation.csv")).size(),
              lines_of(read_text_file(f)).size());
}

// FITSB-2: the scratch of an earlier run (`--keep-scratch`, or an interrupted
// one) holds `chunk-<id>.labels` and the centres of its MRF fit. A later run
// into the same scratch that fits without MRF clustering must not segment with
// them: its outputs are those of a run into an empty scratch.
TEST(ChunkCli, FitFilesOfAnEarlierRunInTheSameScratchAreNotUsed) {
    TempDir tmp("chunk_stale_fits");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 13, 400);
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    const std::string common = " -m 5 -s 4 --iters 20 -t 1 --skip-ncv-color -c '" + cfg + "'";
    const std::string stale = tmp.file("stale");
    const std::string fresh = tmp.file("fresh");
    const std::string scratch = tmp.file("scratch");
    const std::string scratch_fresh = tmp.file("scratch_fresh");
    auto r = run_cli(tmp, "run '" + f + "'" + common + " --n-clusters 2 --chunk-scratch '" +
                              scratch + "' --keep-scratch -o '" + stale + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    // A second run without molecule clustering, into the same output and scratch.
    r = run_cli(tmp, "run '" + f + "'" + common + " --cluster-method none --chunk-scratch '" +
                         scratch + "' --keep-scratch -o '" + stale + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, "run '" + f + "'" + common + " --cluster-method none --chunk-scratch '" +
                         scratch_fresh + "' --keep-scratch -o '" + fresh + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv"}) {
        EXPECT_EQ(read_text_file(fs::path(stale) / file), read_text_file(fs::path(fresh) / file))
            << file;
    }
}

// STORE-7: the store pass keeps two files open per chunk, so a plan of about 500
// chunks needs more than the usual soft limit of 1,024 open files. The soft limit
// is raised when the hard one allows it, and a hard limit that is too low stops the
// run with the number to set instead of "cannot write 'chunk-31.mol'".
TEST(ChunkCli, ThePlanRaisesTheSoftLimitOfOpenFilesForTheStore) {
    TempDir tmp("chunk_open_files");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 15, 400);
    // About 80 chunks ([chunks] molecules = 200 on the 12,400-row field): the
    // store and the stitch keep up to three files open per chunk, and the plan
    // raises the soft limit of 48 to what both passes need.
    const std::string cfg = tmp.write("molecules200.toml", "[chunks]\nmolecules = 200\n");
    const std::string opts = " -m 5 -s 4 --iters 2 -t 1 --skip-ncv-color -c '" + cfg + "'";
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + tmp.file("soft") + "'", "",
                     "ulimit -Sn 48");
    EXPECT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + tmp.file("hard") + "'", "",
                "ulimit -n 48");
    EXPECT_NE(r.exit_code, 0) << r.out << r.err;
    EXPECT_NE((r.out + r.err).find("ulimit -n"), std::string::npos) << r.out << r.err;
}


/// Copy a CSV and append exact copies of its first `n_dup` data rows, so the
/// polygon stage sees duplicate points inside the tissue.
std::string with_duplicate_rows(const TempDir& tmp, const std::string& csv,
                                const std::string& name, int n_dup) {
    std::ifstream in(csv);
    std::ofstream out(tmp.path / name);
    std::string line;
    EXPECT_TRUE(std::getline(in, line));
    out << line << "\n";
    std::vector<std::string> rows;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        out << line << "\n";
        if (static_cast<int>(rows.size()) < n_dup) rows.push_back(line);
    }
    for (const auto& row : rows) out << row << "\n";
    return (tmp.path / name).string();
}

TEST(ChunkCli, ResumeInFinalisationGivesTheSamePolygons) {
    // E-24 / RUNNER-OD-2 (a): a chunk interrupted inside the finalisation
    // resumes to the polygon files of the uninterrupted run.
    TempDir tmp("chunk_final_polygons");
    const std::string field = write_field(tmp, "field.csv", 10, 8, 12, 200);
    const std::string f = with_duplicate_rows(tmp, field, "field_dup.csv", 200);
    const std::string cfg = tmp.write("molecules1000.toml", "[chunks]\nmolecules = 1000\n");
    const std::string opts =
        " -m 5 -s 4 --iters 12 -t 1 --skip-ncv-color --n-clusters 2 -c '" + cfg + "'";
    const std::string ref_out = tmp.file("ref_out");
    const std::string ref_scratch = tmp.file("ref_scratch");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --chunk-scratch '" + ref_scratch +
                               "' --keep-scratch -o '" + ref_out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    const std::string run = "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
                            "' --keep-scratch -o '" + out + "'";
    auto first = run_cli(tmp, run, "BAYSOR_TEST=interrupt_at=finalize:2");
    ASSERT_EQ(first.exit_code, 143) << first.out << first.err;
    ASSERT_TRUE(fs::exists(fs::path(scratch) / "final" / "final-1.json"));
    const auto resumed = run_cli(tmp, run + " --resume");
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out << resumed.err;
    EXPECT_EQ(read_text_file(fs::path(ref_out) / "segmentation_polygons_2d.json"),
              read_text_file(fs::path(out) / "segmentation_polygons_2d.json"));
    // The first chunk was kept by its finalisation marker; the second was redone.
    const std::string log = resumed.out + resumed.err;
    EXPECT_NE(log.find("finalised by an earlier run"), std::string::npos) << log;
}

TEST(ChunkCli, SeveralChunksWriteOneSetOfOutputsAndResume) {
    TempDir tmp("chunk_multi");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 12, 400);
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    const std::string opts =
        " -m 5 -s 4 --iters 20 -t 1 --skip-ncv-color --n-clusters 2 -c '" + cfg + "'";
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
                               "' --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    const auto info = nlohmann::json::parse(read_text_file(o / "run_info.json"));
    ASSERT_TRUE(info.contains("chunks"));
    const auto& chunks = info["chunks"]["sections"][0]["chunks"];
    EXPECT_GE(chunks.size(), 2u);
    // Every molecule of the input is in the table, once.
    const auto mol = lines_of(read_text_file(o / "segmentation.csv"));
    ASSERT_GT(mol.size(), 1u);
    EXPECT_EQ(mol.size() - 1, lines_of(read_text_file(f)).size() - 1);
    std::map<std::string, int> cell_rows;
    const auto mol_cells = csv_column(o / "segmentation.csv", "cell");
    ASSERT_EQ(mol_cells.size(), mol.size() - 1);
    for (const auto& cell : mol_cells) {
        if (!cell.empty()) ++cell_rows[cell];
    }
    // The cell stats: one row per cell, each with the molecules of the table.
    const auto stat_cells = csv_column(o / "segmentation_cell_stats.csv", "cell");
    const auto stat_n = csv_column(o / "segmentation_cell_stats.csv", "n_transcripts");
    ASSERT_GT(stat_cells.size(), 1u);
    ASSERT_EQ(stat_cells.size(), stat_n.size());
    std::set<std::string> names;
    std::int64_t counted = 0;
    for (std::size_t k = 0; k < stat_cells.size(); ++k) {
        EXPECT_TRUE(names.insert(stat_cells[k]).second) << stat_cells[k];
        const auto n = static_cast<std::int64_t>(std::stod(stat_n[k]));
        counted += n;
        EXPECT_GT(n, 0) << stat_cells[k] << " has no molecule";  // CHUNKOUT-2
        const auto it = cell_rows.find(stat_cells[k]);
        EXPECT_TRUE(it != cell_rows.end())
            << stat_cells[k] << " has " << n << " molecules in the stats";
        if (it != cell_rows.end()) EXPECT_EQ(it->second, n) << stat_cells[k];
    }
    std::int64_t assigned = 0;
    for (const auto& kv : cell_rows) assigned += kv.second;
    // The Loom matrix holds exactly those molecules: the fragment merge
    // writes the sparse matrix through its own API.
    {
        const auto f = baysor_test::h5_open((o / "segmentation_counts.loom").string());
        ASSERT_GE(f.id, 0);
        const auto dims = baysor_test::h5_dims(f, "matrix");
        double sum = 0;
        for (float v : baysor_test::h5_numbers<float>(f, "matrix")) sum += v;
        EXPECT_DOUBLE_EQ(sum, static_cast<double>(assigned));
        // The expected layer is streamed by the same block-wise merge.
        EXPECT_EQ(baysor_test::h5_dims(f, "layers/expected"), dims);
        double layer_sum = 0;
        for (float v : baysor_test::h5_numbers<float>(f, "layers/expected")) layer_sum += v;
        EXPECT_GT(layer_sum, 0.0);
    }
    // The cell stats count the cells' molecules; a molecule whose kept cell is
    // in another chunk (the design's halo assumption) is not in the stats.
    EXPECT_LE(counted, assigned);
    EXPECT_GE(counted, assigned - assigned / 100);
    // The polygons name a subset of the cells.
    const auto poly = nlohmann::json::parse(read_text_file(o / "segmentation_polygons_2d.json"));
    for (const auto& feature : poly["features"]) {
        const std::string name = feature["properties"]["cell"];
        EXPECT_EQ(names.count(name), 1u) << name;
    }
    // --resume: the chunk work is kept and the shared output files are
    // rewritten from the fragments byte for byte.
    const std::string molecules = read_text_file(o / "segmentation.csv");
    const std::string stats = read_text_file(o / "segmentation_cell_stats.csv");
    r = run_cli(tmp, "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
                               "' --keep-scratch --resume -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    // The resumed run keeps every chunk's fragments and the stitch, and
    // rewrites the run's shared files from them (no per-section copy or marker).
    const std::string log = r.out + r.err;
    std::size_t kept_chunks = 0;
    for (std::size_t at = log.find("finished by an earlier run"); at != std::string::npos;
         at = log.find("finished by an earlier run", at + 1)) {
        ++kept_chunks;
    }
    EXPECT_EQ(kept_chunks, chunks.size()) << log;
    EXPECT_NE(log.find("finalised by an earlier run"), std::string::npos) << log;
    EXPECT_NE(log.find("stitched by an earlier run"), std::string::npos) << log;
    EXPECT_EQ(read_text_file(o / "segmentation.csv"), molecules);
    EXPECT_EQ(read_text_file(o / "segmentation_cell_stats.csv"), stats);
    // A section of several chunks writes no chunk cell column: the tables are
    // the run's own.
    EXPECT_EQ(mol[0].find("chunk"), std::string::npos);
}

TEST(ChunkCli, SeveralChunksCarryTheSharedNcvColours) {
    // The default run (NCV on): every chunk projects its core molecules with
    // the section's model and the merged table carries the colour of every
    // molecule, in the monolith's column position.
    TempDir tmp("chunk_ncv");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 13, 400);
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 20 -t 1 --n-clusters 2 "
                          "-c '" + cfg + "' -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    const auto info = nlohmann::json::parse(read_text_file(o / "run_info.json"));
    ASSERT_TRUE(info.contains("chunks"));
    EXPECT_GE(info["chunks"]["sections"][0]["chunks"].size(), 2u);
    const auto mol = lines_of(read_text_file(o / "segmentation.csv"));
    ASSERT_GT(mol.size(), 1u);
    EXPECT_EQ(mol[0], "cell,gene,x,y,confidence,cluster,ncv_color,assignment_confidence,is_noise");
    EXPECT_EQ(mol.size() - 1, lines_of(read_text_file(f)).size() - 1);
    std::set<std::string> colours;
    const auto colour_col = csv_column(o / "segmentation.csv", "ncv_color");
    ASSERT_EQ(colour_col.size(), mol.size() - 1);
    for (const auto& colour : colour_col) {
        ASSERT_EQ(colour.size(), 7u) << colour;
        EXPECT_EQ(colour[0], '#') << colour;
        EXPECT_EQ(colour.find_first_not_of("0123456789ABCDEFabcdef", 1), std::string::npos)
            << colour;
        colours.insert(colour);
    }
    // The halo's placeholder never reaches the table, and the colours vary.
    EXPECT_EQ(colours.count("#808080"), 0u);
    EXPECT_GT(colours.size(), 10u);
}

TEST(ChunkCli, SeveralChunksWriteTsvAndParquetCountMatrices) {
    TempDir tmp("chunk_formats");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 14, 400);
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    const std::string opts = " -m 5 -s 4 --iters 20 -t 1 --skip-ncv-color --n-clusters 2 "
                             "-c '" + cfg + "'";
    const std::string tsv = tmp.file("tsv");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --count-matrix-format tsv -o '" + tsv + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path t(tsv);
    const auto counts = lines_of(read_text_file(t / "segmentation_counts.tsv"));
    const auto expected = lines_of(read_text_file(t / "segmentation_counts_expected.tsv"));
    ASSERT_GT(counts.size(), 1u);
    EXPECT_EQ(counts.size(), expected.size());
    const auto n_cells = lines_of(read_text_file(t / "segmentation_cell_stats.csv")).size() - 1;
    EXPECT_EQ(static_cast<std::int64_t>(std::count(counts[0].begin(), counts[0].end(), '\t')) + 1,
              n_cells + 1);
    std::int64_t assigned = 0;
    for (const auto& line : lines_of(read_text_file(t / "segmentation.csv"))) {
        if (line.empty() || line.rfind("cell,", 0) == 0) continue;
        if (line.rfind(",", 0) != 0) ++assigned;
    }
    double total = 0;
    for (const auto& line : counts) {
        if (line.rfind("gene\t", 0) == 0) continue;
        std::istringstream row(line);
        std::string field;
        std::getline(row, field, '\t');  // gene name
        while (std::getline(row, field, '\t')) {
            if (!field.empty()) total += std::stod(field);
        }
    }
    EXPECT_DOUBLE_EQ(total, static_cast<double>(assigned));

    const std::string pq = tmp.file("pq");
    r = run_cli(tmp, "run '" + f + "'" + opts + " --output-style parquet -o '" + pq + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path p(pq);
    for (const char* file : {"feature_matrix.h5", "feature_matrix_expected.h5"}) {
        const auto h = baysor_test::h5_open((p / file).string());
        ASSERT_GE(h.id, 0) << file;
        const auto shape = baysor_test::h5_numbers<std::int64_t>(h, "matrix/shape");
        ASSERT_EQ(shape.size(), 2u) << file;
        EXPECT_EQ(shape[0], 4);
        EXPECT_EQ(shape[1], n_cells);
    }
}


TEST(ChunkCli, CountMatricesAreSizedByTheFinalisationMarkers) {
    // The 10x layout needs the section's non-zero total before its first row is
    // written; the finalisation records it per chunk and `write_count_matrices`
    // rebuilds the rows from the chunk streams. The dataset lengths must be
    // exactly the markers' sum (the writer throws otherwise, this checks it
    // from the outside and that both matrices agree with the chunks).
    TempDir tmp("chunk_matrix_markers");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 15, 400);
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 20 -t 1 --skip-ncv-color "
                          "--n-clusters 2 -c '" + cfg + "' --output-style parquet "
                          "--chunk-scratch '" + scratch + "' --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    std::int64_t counts = 0, expected = 0, n_kept = 0;
    for (const auto& entry : fs::directory_iterator(fs::path(scratch) / "final")) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("final-", 0) != 0 || entry.path().extension() != ".json") continue;
        const auto marker = nlohmann::json::parse(read_text_file(entry.path()));
        counts += marker.value("counts", std::int64_t{0});
        expected += marker.value("expected", std::int64_t{0});
        n_kept += marker.value("n_kept", std::int64_t{0});
        EXPECT_GT(marker.value("first_cell", 0), 0);
    }
    ASSERT_GT(counts, 0);
    ASSERT_GT(expected, 0);
    // The markers' kept cells are the section's cells (the parquet style writes
    // cells.parquet, so the count is the markers').
    const auto n_cells = n_kept;
    EXPECT_GT(n_cells, 0);
    auto dataset_length = [](const std::string& path, const char* name) {
        const auto f = baysor_test::h5_open(path);
        EXPECT_GE(f.id, 0) << name;
        std::int64_t n = 1;
        for (hsize_t d : baysor_test::h5_dims(f, name)) n *= static_cast<std::int64_t>(d);
        return n;
    };
    EXPECT_EQ(dataset_length((fs::path(out) / "feature_matrix.h5").string(), "matrix/data"),
              counts);
    EXPECT_EQ(dataset_length((fs::path(out) / "feature_matrix.h5").string(), "matrix/indptr"),
              static_cast<std::int64_t>(n_cells) + 1);
    EXPECT_EQ(dataset_length((fs::path(out) / "feature_matrix_expected.h5").string(),
                             "matrix/data"),
              expected);
}

TEST(ChunkCli, SplitChunkedParquetMergesThePolygons) {
    // CHUNKOUT-1: the polygon fragments of a chunked section carried a `component` column that the
    // section merge of a split run refused, so the run ended with exit code 3 and no top-level
    // polygon file.
    TempDir tmp("chunk_split_parquet");
    const std::string f = write_two_blobs(tmp, "two.csv");
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("cfg3000.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 3000\n");
    const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 12 -t 1 --n-clusters 2 "
                                "-c '" + cfg + "' --ncv-method no "
                                "--output-style parquet -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    const auto top = baysor_test::arrow_test::read_parquet_table((o / "cell_boundaries.parquet").string());
    ASSERT_TRUE(top);
    std::set<std::int32_t> sections;
    const auto section = top->GetColumnByName("section");
    ASSERT_TRUE(section);
    for (const auto& chunk : section->chunks()) {
        const auto& values = static_cast<const arrow::Int32Array&>(*chunk);
        for (std::int64_t i = 0; i < values.length(); ++i) sections.insert(values.Value(i));
    }
    EXPECT_EQ(sections, (std::set<std::int32_t>{1, 2}));
    // The cells and polygons of the two sections are written straight into the
    // run's files: no per-section directories, one polygon per cell.
    const auto cells = baysor_test::arrow_test::read_parquet_table((o / "cells.parquet").string());
    ASSERT_TRUE(cells);
    const auto cell_section = cells->GetColumnByName("section");
    ASSERT_TRUE(cell_section);
    std::set<std::int32_t> cell_sections;
    for (const auto& chunk : cell_section->chunks()) {
        const auto& values = static_cast<const arrow::Int32Array&>(*chunk);
        for (std::int64_t i = 0; i < values.length(); ++i) cell_sections.insert(values.Value(i));
    }
    EXPECT_EQ(cell_sections, (std::set<std::int32_t>{1, 2}));
    EXPECT_GT(top->num_rows(), 0);
    EXPECT_EQ(top->num_rows(), cells->num_rows());
    // Cell ids are the merged numbering: cell-1 .. cell-<cells>.
    const auto cell_ids = top->GetColumnByName("cell");
    ASSERT_TRUE(cell_ids);
    EXPECT_EQ(cell_ids->length(), cells->num_rows());
    std::set<std::string> cell_names;
    for (const auto& chunk : cell_ids->chunks()) {
        const auto& values = static_cast<const arrow::StringArray&>(*chunk);
        for (std::int64_t i = 0; i < values.length(); ++i) {
            const std::string name(values.GetView(i));
            cell_names.insert(name);
        }
    }
    EXPECT_EQ(cell_names.size(), cells->num_rows());
    for (std::int64_t i = 0; i < cells->num_rows(); ++i) {
        EXPECT_EQ(cell_names.count("cell-" + std::to_string(i + 1)), 1u)
            << "missing merged cell-" << (i + 1);
    }
    // The merged molecule table has both sections and only existing cells.
    const auto molecules = baysor_test::arrow_test::read_parquet_table((o / "molecules.parquet").string());
    ASSERT_TRUE(molecules);
    ASSERT_GE(molecules->schema()->GetFieldIndex("section"), 0);
    ASSERT_GE(molecules->schema()->GetFieldIndex("is_noise"), 0);
    EXPECT_GT(molecules->schema()->GetFieldIndex("is_noise"),
              molecules->schema()->GetFieldIndex("section"));
    const auto mol_section = molecules->GetColumnByName("section");
    const auto mol_cell = molecules->GetColumnByName("cell");
    ASSERT_TRUE(mol_section);
    ASSERT_TRUE(mol_cell);
    std::set<std::int32_t> mol_sections;
    for (const auto& chunk : mol_section->chunks()) {
        const auto& values = static_cast<const arrow::Int32Array&>(*chunk);
        for (std::int64_t i = 0; i < values.length(); ++i) mol_sections.insert(values.Value(i));
    }
    EXPECT_EQ(mol_sections, (std::set<std::int32_t>{1, 2}));
    for (const auto& chunk : mol_cell->chunks()) {
        const auto& values = static_cast<const arrow::StringArray&>(*chunk);
        for (std::int64_t i = 0; i < values.length(); ++i) {
            const std::string cell(values.GetView(i));
            if (!cell.empty()) EXPECT_EQ(cell_names.count(cell), 1u) << cell;
        }
    }
    // The 10x HDF5 count matrix carries the same merged cell names and shape.
    const auto h5_matrix = [&](const char* file) {
        const auto h = baysor_test::h5_open((o / file).string());
        EXPECT_GE(h.id, 0) << file;
        const auto barcodes = h5_strings(h, "matrix/barcodes");
        EXPECT_EQ(barcodes.size(), cell_names.size()) << file;
        for (std::size_t i = 0; i < barcodes.size(); ++i) {
            EXPECT_EQ(barcodes[i], "cell-" + std::to_string(i + 1)) << file;
        }
        const auto shape = baysor_test::h5_numbers<std::int64_t>(h, "matrix/shape");
        EXPECT_EQ(shape.size(), 2u) << file;
        if (shape.size() == 2) {
            EXPECT_GT(shape[0], 0) << file;
            EXPECT_EQ(shape[1], static_cast<std::int64_t>(cell_names.size())) << file;
        }
        const auto indptr = baysor_test::h5_numbers<std::int64_t>(h, "matrix/indptr");
        EXPECT_EQ(indptr.size(), cell_names.size() + 1) << file;
        return indptr.empty() ? std::int64_t{0} : indptr.back();
    };
    EXPECT_GT(h5_matrix("feature_matrix.h5"), 0);
    EXPECT_GT(h5_matrix("feature_matrix_expected.h5"), 0);
}

/// `write_field` with a z column of 25 distinct values (uniform in [0, 12]).
std::string write_field_3d(const TempDir& tmp, const std::string& name, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> jitter(0.0, 3.0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,z,gene\n";
    const auto z = [&]() { return 0.5 * static_cast<int>(25 * u(rng)); };
    for (int cj = 0; cj < 30; ++cj) {
        for (int ci = 0; ci < 40; ++ci) {
            const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
            for (int m = 0; m < 40; ++m) {
                f << ci * 20.0 + 10.0 + jitter(rng) << ',' << cj * 20.0 + 10.0 + jitter(rng) << ','
                  << z() << ",G" << g0 + (u(rng) < 0.2 ? 1 : 0) << "\n";
            }
        }
    }
    return tmp.file(name);
}

// DATA3-3 / OD-6: a 3D run reads the section's z extent from the store and
// logs the documented scale/density check (before, the chunked caller never
// set dz and the check silently returned).
TEST(ChunkCli, ThreeDRunLogsTheScaleDensityCheck) {
    TempDir tmp("chunk_3d_density");
    const std::string f = write_two_blobs(tmp, "two3d.csv", 5, true);
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f + "' -z z -m 20 -s 4 --iters 8 -t 1 "
                                "--skip-ncv-color -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string log = read_text_file(fs::path(out) / "segmentation_log.log");
    EXPECT_NE(log.find("Scale/parameter check"), std::string::npos) << log;
}

TEST(ChunkCli, ThreeDChunksShareTheZLayersOfTheInMemory) {
    // CHUNKOUT-3: every chunk binned its own rows by its own z quantiles, so the 3D polygon file
    // of a chunked run had one set of layers per chunk (50 for 5 chunks, a monolith has 10).
    TempDir tmp("chunk_3d_layers");
    const std::string f = write_field_3d(tmp, "field3d.csv", 21);
    const std::string opts = " -z z -m 5 -s 4 --iters 12 -t 1 --skip-ncv-color --n-clusters 2";
    const std::string mono = tmp.file("mono");
    const std::string chunked = tmp.file("chunked");
    const std::string cfg = tmp.write("molecules8000.toml", "[chunks]\nmolecules = 8000\n");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + mono + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, "run '" + f + "'" + opts + " -c '" + cfg + "' -o '" + chunked + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const auto info = nlohmann::json::parse(read_text_file(fs::path(chunked) / "run_info.json"));
    ASSERT_GE(info["chunks"]["sections"][0]["chunks"].size(), 2u);
    const auto layers = [](const std::string& dir) {
        const auto stack =
            nlohmann::json::parse(read_text_file(fs::path(dir) / "segmentation_polygons_3d.json"));
        std::vector<std::string> names;
        for (const auto& [name, collection] : stack.items()) names.push_back(name);
        return names;
    };
    const auto expected = layers(mono);
    EXPECT_GT(expected.size(), 2u);
    EXPECT_EQ(layers(chunked), expected);
}

TEST(ChunkCli, TheCountMatrixIsTheLastOutputOfAChunkedSection) {
    // CHUNKOUT-6: the count matrix of a chunked section was written before the molecule table
    // and the polygons; a run that stops at it has every other file.
    TempDir tmp("chunk_counts_last");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 17, 400);
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 12 -t 1 --skip-ncv-color "
                                "--n-clusters 2 -c '" + cfg + "' -o '" + out + "'",
                           "BAYSOR_TEST=fail_at=counts");
    EXPECT_NE(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    EXPECT_TRUE(fs::exists(o / "segmentation.csv"));
    EXPECT_TRUE(fs::exists(o / "segmentation_cell_stats.csv"));
    EXPECT_TRUE(fs::exists(o / "segmentation_polygons_2d.json"));
    EXPECT_FALSE(fs::exists(o / "segmentation_counts.loom"));
}

TEST(ChunkCli, AnErrorInAChunkedRunPrintsTheResumeHint) {
    // MAIN-7: only the interruption printed the note that the finished chunks are kept; a failed
    // or out-of-memory chunked run ended without a word about --resume.
    TempDir tmp("chunk_error_hint");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 18, 400);
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 12 -t 1 --skip-ncv-color "
                                "--n-clusters 2 -c '" + cfg + "' -o '" + out + "'",
                           "BAYSOR_TEST=fail_at=molecule_table");
    EXPECT_EQ(r.exit_code, 1) << r.out << r.err;
    const std::string log = r.out + r.err;
    EXPECT_NE(log.find("Error during"), std::string::npos) << log;
    EXPECT_NE(log.find("--resume"), std::string::npos) << log;
}

/// Two tissue sections whose prior cells differ in size (12 and 24 µm apart), `prior` = the cell.
std::string write_two_prior_blobs(const TempDir& tmp, const std::string& name) {
    std::mt19937 rng(9);
    std::normal_distribution<double> jitter(0.0, 1.5);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene,prior\n";
    int cell = 0;
    for (int blob = 0; blob < 2; ++blob) {
        const double step = blob == 0 ? 12.0 : 24.0;
        const int side = blob == 0 ? 10 : 6;
        const int per_cell = blob == 0 ? 40 : 110;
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
    return tmp.file(name);
}

TEST(ChunkCli, EveryChunkedSectionHasItsOwnScaleFromItsPriorCells) {
    // MAIN-1: the sections after the first got the first section's scale (and the default
    // scale_std); MAIN-8: the parameter dumps of the sections did not state the effective values.
    TempDir tmp("chunk_section_scales");
    const std::string f = write_two_prior_blobs(tmp, "two.csv");
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("cfg3000.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 3000\n");
    const auto r = run_cli(tmp, "run '" + f + "' :prior -m 5 --iters 8 -t 1 --n-clusters 2 "
                                "-c '" + cfg + "' --ncv-method no "
                                "--unassigned-prior-label 0 -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    // The chunk line logs the effective scale and scale_std of every section.
    const std::string log = r.out + r.err;
    std::vector<std::pair<std::string, std::string>> scales;
    const std::string key = "Initializing algorithm. Scale: ";
    for (std::size_t at = log.find(key); at != std::string::npos;
         at = log.find(key, at + key.size())) {
        const std::size_t end = log.find('\n', at);
        const std::string line = log.substr(at, end == std::string::npos ? std::string::npos
                                                                        : end - at);
        const std::size_t comma = line.find(", scale_std: ");
        if (comma == std::string::npos) continue;
        scales.emplace_back(line.substr(key.size(), comma - key.size()),
                            line.substr(comma + std::string(", scale_std: ").size()));
    }
    ASSERT_GE(scales.size(), 2u) << log;
    // OUT3-1: every section with molecules has its plan line, including the
    // second whose cells-per-molecule ratio is below the first's maximum.
    EXPECT_NE(log.find("Chunk plan: section 1 has"), std::string::npos) << log;
    EXPECT_NE(log.find("Chunk plan: section 2 has"), std::string::npos) << log;
    const auto section1 = scales.front();
    std::string section2_scale, section2_std;
    for (const auto& [scale, std] : scales) {
        if (scale != section1.first) {
            section2_scale = scale;
            section2_std = std;
        }
    }
    ASSERT_FALSE(section2_scale.empty()) << log;
    EXPECT_GT(std::stod(section2_scale), std::stod(section1.first) * 1.3)
        << section1.first << " vs " << section2_scale;
    EXPECT_NE(section1.second, section2_std);
    EXPECT_EQ(section2_std.find('%'), std::string::npos) << section2_std;
}

TEST(ChunkCli, TheMemoryTraceFollowsTheValueOfItsVariable) {
    // XCUT-4: BAYSOR_CHUNK_MEM_TRACE=0 switched the trace on (any value did).
    TempDir tmp("chunk_mem_trace");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 19, 400);
    const std::string args = "run '" + f + "' -m 5 -s 4 --iters 6 -t 1 --skip-ncv-color "
                             "-o '" + tmp.file("out") + "'";
    auto r = run_cli(tmp, args, "BAYSOR_CHUNK_MEM_TRACE=0");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_EQ((r.out + r.err).find("Memory stage"), std::string::npos);
    r = run_cli(tmp, args, "BAYSOR_CHUNK_MEM_TRACE=1");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_NE((r.out + r.err).find("Memory stage"), std::string::npos);
}

// PLAN3-2: the store fingerprint covers the plan's geometry, not the memory
// model's predictions, so changing only the plan prediction (--ncv-method on
// resume) reuses the byte-identical store instead of rewriting it.
TEST(ChunkCli, ResumeWithChangedNcvMethodReusesTheChunkStore) {
    TempDir tmp("chunk_resume_ncv_store");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 21, 400);
    const std::string out = tmp.file("out");
    const std::string base = "run '" + f + "' -m 5 -s 4 --iters 8 -t 1 --n-clusters 2 "
                             "--keep-scratch -o '" + out + "'";
    auto r = run_cli(tmp, base);
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, base + " --ncv-method full --resume");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string log = r.out + r.err;
    EXPECT_NE(log.find("Chunk store of the earlier attempt reused"), std::string::npos) << log;
    EXPECT_EQ(log.find("Chunk store: writing the core and halo rows"), std::string::npos) << log;
}

TEST(ChunkCli, AResumeWithPlotFinalisesTheChunksThatHaveNoOutlines) {
    // CHUNKOUT-8: a chunk finalised without --plot was kept by a resumed run with --plot, and
    // its outline sidecar and report summary were missing.
    TempDir tmp("chunk_resume_plot");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 20, 400);
    const std::string out = tmp.file("out");
    const std::string scratch = tmp.file("scratch");
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    const std::string run = "run '" + f + "' -m 5 -s 4 --iters 12 -t 1 --skip-ncv-color "
                            "--n-clusters 2 -c '" + cfg + "' --chunk-scratch '" + scratch +
                            "' --keep-scratch -o '" + out + "'";
    auto r = run_cli(tmp, run);
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, run + " --resume -p");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    int outlines = 0, finals = 0;
    for (const auto& entry : fs::directory_iterator(fs::path(scratch) / "final")) {
        if (entry.path().extension() == ".outline") ++outlines;
        if (entry.path().extension() == ".cells") ++finals;
    }
    EXPECT_GE(finals, 2);
    EXPECT_EQ(outlines, finals);
    EXPECT_TRUE(fs::exists(fs::path(out) / "report.html"));
}

TEST(ChunkCli, SingleCutSectionWithGraphClusteringRunsAsOneChunk) {
    // A9: a single section above the chunk cap with Leiden or Louvain clustering
    // runs whole as one chunk with the multi-section rule's warning (one code
    // path for both).
    TempDir tmp("chunk_graph_one_chunk_single");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 22, 400);
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    for (const char* method : {"leiden", "louvain"}) {
        const std::string out = tmp.file(std::string("out_") + method);
        const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 6 -t 1 --skip-ncv-color "
                                    "-c '" + cfg + "' --cluster-method " + method +
                                    " -o '" + out + "'");
        ASSERT_EQ(r.exit_code, 0) << method << r.out << r.err;
        const std::string log = r.out + r.err;
        EXPECT_NE(log.find("The run would be chunked, but " + std::string(method) +
                           " clustering is not supported for a tissue section cut into several chunks"),
                  std::string::npos) << method << log;
        EXPECT_NE(log.find("Section 1 runs as one chunk, predicted to peak at"), std::string::npos)
            << method << log;
        EXPECT_TRUE(fs::exists(fs::path(out) / "segmentation.csv"));
        const auto info = nlohmann::json::parse(read_text_file(fs::path(out) / "run_info.json"));
        ASSERT_TRUE(info.contains("chunks"));
        EXPECT_EQ(info["chunks"]["n_chunks"], 1);
        EXPECT_EQ(info["chunks"]["sections"].size(), 1u);
        EXPECT_EQ(info["chunks"]["sections"][0]["chunks"].size(), 1u);
        EXPECT_FALSE(fs::exists(fs::path(out) / "chunks"));
    }
}

// A small lattice field with a labelled-image prior or a boundary-table prior.
struct PriorFixture {
    std::string csv;
    std::string mask;
    std::string boundaries;
};

PriorFixture write_prior_fixture(const TempDir& tmp) {
    PriorFixture out;
    const int nx = 4, ny = 3;
    const int width = nx * 20 + 20, height = ny * 20 + 20;
    std::mt19937 rng(41);
    std::normal_distribution<double> jitter(0.0, 2.0);
    std::ofstream f(tmp.path / "prior_field.csv");
    f.precision(10);
    f << "x,y,gene\n";
    for (int cj = 0; cj < ny; ++cj) {
        for (int ci = 0; ci < nx; ++ci) {
            const int label = cj * nx + ci + 1;
            for (int m = 0; m < 20; ++m) {
                f << ci * 20.0 + 10.0 + jitter(rng) << ',' << cj * 20.0 + 10.0 + jitter(rng)
                  << ",G" << (m % 2 == 0 ? 1 : 2) << '\n';
            }
            (void)label;
        }
    }
    out.csv = tmp.file("prior_field.csv");
    std::vector<std::uint16_t> labels(static_cast<std::size_t>(width) * height, 0);
    for (int cj = 0; cj < ny; ++cj) {
        for (int ci = 0; ci < nx; ++ci) {
            const int label = cj * nx + ci + 1;
            const int cx = ci * 20 + 10, cy = cj * 20 + 10;
            for (int y = cy - 8; y <= cy + 8; ++y) {
                for (int x = cx - 8; x <= cx + 8; ++x) {
                    if (y >= 0 && y < height && x >= 0 && x < width) {
                        labels[static_cast<std::size_t>(y) * width + x] =
                            static_cast<std::uint16_t>(label);
                    }
                }
            }
        }
    }
    out.mask = tmp.file("prior_mask.tif");
    baysor_test::write_tiff_mask(out.mask, labels, static_cast<std::uint32_t>(width),
                                 static_cast<std::uint32_t>(height));
    std::ofstream b(tmp.path / "prior_boundaries.csv");
    b << "vertex_x,vertex_y,label_id\n";
    for (int cj = 0; cj < ny; ++cj) {
        for (int ci = 0; ci < nx; ++ci) {
            const int label = cj * nx + ci + 1;
            const double x0 = ci * 20.0 + 2.0, y0 = cj * 20.0 + 2.0;
            const double x1 = x0 + 17.0, y1 = y0 + 17.0;
            b << x0 << ',' << y0 << ',' << label << '\n'
              << x1 << ',' << y0 << ',' << label << '\n'
              << x1 << ',' << y1 << ',' << label << '\n'
              << x0 << ',' << y1 << ',' << label << '\n';
        }
    }
    out.boundaries = tmp.file("prior_boundaries.csv");
    return out;
}

// D1: a one-chunk section accepts an image label mask and a boundary table; the
// estimated scale comes from the mask areas / centroids (no --scale here).
TEST(ChunkCli, OneChunkSectionAcceptsImageOrBoundaryPrior) {
    TempDir tmp("chunk_identity_file_prior");
    const PriorFixture fixture = write_prior_fixture(tmp);
    for (const char* kind : {"image", "boundary"}) {
        const std::string prior = std::string(kind) == "image" ? fixture.mask : fixture.boundaries;
        const std::string opts = " -m 5 --iters 8 -t 1 --skip-ncv-color";
        const std::string out = tmp.file(std::string("out_") + kind);
        const auto r = run_cli(tmp, "run '" + fixture.csv + "' '" + prior + "'" + opts +
                              " -o '" + out + "'");
        ASSERT_EQ(r.exit_code, 0) << kind << r.out << r.err;
        EXPECT_TRUE(fs::exists(fs::path(out) / "segmentation.csv")) << kind;
        // The estimated scale (image areas / centroids) is positive.
        std::string scale =
            toml_value(read_text_file(fs::path(out) / "segmentation_params.dump.toml"), "scale");
        if (!scale.empty() && scale.front() == '"') scale = scale.substr(1, scale.size() - 2);
        ASSERT_FALSE(scale.empty()) << kind;
        EXPECT_GT(std::stod(scale), 0.0) << kind << ' ' << scale;
    }
}

// Every run prints the chunk plan of the one path; the old monolith-estimate
// routing line and text are gone for a single section, whatever the limit.
TEST(ChunkCli, DryRunPrintsTheChunkPlanForEveryMemoryLimit) {
    TempDir tmp("chunk_limit_window");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 17, 400);
    const std::string opts = " -m 5 -s 6 --iters 8 -t 1 --skip-ncv-color --cluster-method leiden";
    for (const char* limit : {"250M", "6G"}) {
        const std::string out = tmp.file(std::string("dry_") + limit);
        const auto r = run_cli(tmp, "run '" + f + "'" + opts + " --memory-limit " + limit +
                                   " --dry-run -o '" + out + "'");
        ASSERT_EQ(r.exit_code, 0) << limit << r.all();
        EXPECT_NE(r.all().find("Chunk plan (dry run"), std::string::npos) << limit << r.all();
        EXPECT_NE(r.all().find("1 chunk for "), std::string::npos) << limit << r.all();
        EXPECT_EQ(r.all().find("is above --memory-limit"), std::string::npos) << limit << r.all();
    }
}

// mem3d: the same chunk-plan dry run for a 3D section: a single section is one
// chunk without halo and the plan names the dimension's rows and predicted peak.
TEST(ChunkCli, DryRunPrintsTheThreeDChunkPlanForEveryMemoryLimit) {
    TempDir tmp("chunk_limit_window_3d");
    const std::string f = write_field_3d(tmp, "field3d.csv", 21);
    const std::string opts =
        " -z z -m 5 -s 4 --iters 8 -t 1 --skip-ncv-color --cluster-method leiden";
    for (const char* limit : {"250M", "6G"}) {
        const std::string out = tmp.file(std::string("dry_") + limit);
        const auto r = run_cli(tmp, "run '" + f + "'" + opts + " --memory-limit " + limit +
                                   " --dry-run -o '" + out + "'");
        ASSERT_EQ(r.exit_code, 0) << limit << r.all();
        EXPECT_NE(r.all().find("dimensions       3D"), std::string::npos) << limit << r.all();
        EXPECT_NE(r.all().find("1 chunk for 48,000 molecules"), std::string::npos) << limit << r.all();
        const std::regex peak_re(R"(\n\s*1\s+1\s+48,000\s+0\s+[\d,]+\s+(\d+) MiB)");
        std::smatch m;
        const std::string text = r.all();
        ASSERT_TRUE(std::regex_search(text, m, peak_re)) << text;
        EXPECT_GT(std::stoi(m[1].str()), 0) << text;
        // The run peak is the one model's maximum over the chunk and the
        // section-wide stages (here the graph-clustering stage).
        EXPECT_NE(text.find("Predicted peak RSS"), std::string::npos) << text;
        EXPECT_NE(text.find("(binding stage: graph clustering)"), std::string::npos) << text;
    }
}

/// Two 3D tissue blobs far enough apart for two sections, with 25 distinct z
/// values so the 3D polygons use the layer breaks.
// D3 (PIECES-OD-1): an interrupted multi-section chunked run resumes at every
// named point (the store pass, a section's fit, the stitch, the finalisation of
// the second section) and writes the bytes of an uninterrupted run. The shared
// output files are written once for the whole run, so resume reuses the kept
// chunk fragments and rewrites them. TESTA3-4 adds the paths only a cut
// section with a prior column or with z takes: prior-cell snapping, the
// prior's halo bins and the 3D layer breaks shared across chunks.
TEST(ChunkCli, ResumeOfInterruptedMultiSectionChunkedRunsGivesTheUninterruptedBytes) {
    TempDir tmp("chunk_multi_resume_points");
    const std::string cfg = tmp.write("cfg600.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 600\n");
    const std::string opts =
        " -m 5 -s 4 --iters 8 -t 1 --n-clusters 2 -c '" + cfg + "' "
        "--ncv-method no --count-matrix-format tsv";
    const std::vector<std::string> files = {
        "segmentation.csv", "segmentation_cell_stats.csv", "segmentation_polygons_2d.json",
        "segmentation_polygons_3d.json", "segmentation_counts.tsv",
        "segmentation_counts_expected.tsv",
    };
    struct Variant {
        const char* name;
        std::string csv;
        std::string extra;  // prior / z arguments of both runs
    };
    const std::vector<Variant> variants = {
        {"base", write_two_blobs(tmp, "two.csv"), ""},
        {"prior", write_two_prior_blobs(tmp, "prior.csv"),
         " :prior --unassigned-prior-label 0"},
        {"3d", write_two_blobs(tmp, "two3d.csv", 5, true), " -z z"},
    };
    for (const auto& v : variants) {
        SCOPED_TRACE(v.name);
        const auto make_run = [&](const std::string& out, const std::string& scratch,
                                  const std::string& resume) -> std::string {
            return "run '" + v.csv + "'" + opts + v.extra + " --chunk-scratch '" + scratch +
                   "' --keep-scratch " + resume + " -o '" + out + "'";
        };
        const std::string ref_out = tmp.file(std::string("ref_out_") + v.name);
        const std::string ref_scratch = tmp.file(std::string("ref_scratch_") + v.name);
        const auto r = run_cli(tmp, make_run(ref_out, ref_scratch, ""));
        ASSERT_EQ(r.exit_code, 0) << v.name << r.out << r.err;
        const fs::path ro(ref_out);
        const auto info = nlohmann::json::parse(read_text_file(ro / "run_info.json"));
        ASSERT_TRUE(info.contains("chunks"));
        const auto& chunk_sections = info["chunks"]["sections"];
        ASSERT_EQ(chunk_sections.size(), 2u) << info["chunks"].dump();
        std::vector<int> section2_chunks;
        for (const auto& section : chunk_sections) {
            if (section["id"].get<int>() != 2) continue;
            for (const auto& chunk : section["chunks"]) section2_chunks.push_back(chunk["id"].get<int>());
        }
        ASSERT_GE(section2_chunks.size(), 2u) << info["chunks"].dump();
        std::vector<std::string> points;
        if (std::string(v.name) == "base") {
            points = {"store", "fit:1", "fit:2", "stitch:1", "stitch:2",
                      "finalize:" + std::to_string(section2_chunks.front()),
                      "finalize:" + std::to_string(section2_chunks.back())};
        } else {
            points = {"fit:2", "stitch:2",
                      "finalize:" + std::to_string(section2_chunks.back())};
        }
        for (const std::string& point : points) {
            std::string tag = std::string(v.name) + "_" + point;
            std::replace(tag.begin(), tag.end(), ':', '_');
            const std::string out = tmp.file("out_" + tag);
            const std::string scratch = tmp.file("scratch_" + tag);
            const auto first = run_cli(tmp, make_run(out, scratch, ""),
                                       "BAYSOR_TEST=interrupt_at=" + point);
            EXPECT_EQ(first.exit_code, 143) << point << first.out << first.err;
            EXPECT_FALSE(fs::exists(fs::path(out) / "segmentation.csv")) << point;
            const auto resumed = run_cli(tmp, make_run(out, scratch, "--resume"));
            ASSERT_EQ(resumed.exit_code, 0) << point << resumed.out << resumed.err;
            for (const auto& file : files) {
                // A file the reference does not have (the 2-D polygons of a
                // 3-D run) is not part of this variant's contract.
                if (!fs::exists(ro / file)) continue;
                EXPECT_EQ(read_text_file(fs::path(out) / file), read_text_file(ro / file))
                    << v.name << ' ' << point << ' ' << file;
            }
        }
    }
}

// D3: a 3D multi-section chunked run writes the merged 3D polygons and tables
// with contiguous cell numbering and the sections' component values.
TEST(ChunkCli, ThreeDimensionalMultiSectionChunkedRunReadsBackMergedCells) {
    TempDir tmp("chunk_3d_sections");
    const std::string f = write_two_blobs(tmp, "two3d.csv", 5, true);
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("cfg800.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 800\n");
    const auto r = run_cli(tmp, "run '" + f + "' -z z -m 5 -s 4 --iters 10 -t 1 "
                                "--skip-ncv-color --n-clusters 2 "
                                "-c '" + cfg + "' --ncv-method no -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    const auto mol = lines_of(read_text_file(o / "segmentation.csv"));
    ASSERT_GT(mol.size(), 1u);
    EXPECT_NE(mol[0].find(",z,"), std::string::npos) << mol[0];
    EXPECT_NE(mol[0].find(",section,is_noise"), std::string::npos) << mol[0];
    EXPECT_EQ(mol.size() - 1, lines_of(read_text_file(f)).size() - 1);
    const auto cell_names = csv_column(o / "segmentation_cell_stats.csv", "cell");
    const auto cell_sections = csv_column(o / "segmentation_cell_stats.csv", "section");
    ASSERT_GT(cell_names.size(), 1u);
    ASSERT_EQ(cell_names.size(), cell_sections.size());
    std::set<int> sections;
    for (std::size_t k = 0; k < cell_names.size(); ++k) {
        EXPECT_EQ(cell_names[k], "cell-" + std::to_string(k + 1)) << cell_names[k];
        ASSERT_FALSE(cell_sections[k].empty());
        sections.insert(std::stoi(cell_sections[k]));
    }
    EXPECT_EQ(sections, (std::set<int>{1, 2}));
    const std::set<std::string> names(cell_names.begin(), cell_names.end());
    const auto stack =
        nlohmann::json::parse(read_text_file(o / "segmentation_polygons_3d.json"));
    ASSERT_TRUE(stack.is_object());
    EXPECT_GT(stack.size(), 1u);
    // Every section shares one set of z layers across its chunks: at most
    // max_z_slices layers per section (the old per-chunk bisection gave one set
    // per chunk).
    EXPECT_LE(stack.size(), 20u);
    std::size_t polygons = 0;
    for (const auto& [layer, collection] : stack.items()) {
        ASSERT_TRUE(collection.contains("features")) << layer;
        for (const auto& feature : collection["features"]) {
            EXPECT_EQ(names.count(feature["properties"]["cell"].get<std::string>()), 1u)
                << layer;
            ++polygons;
        }
    }
    EXPECT_GT(polygons, 0u);
}



// ---------------------------------------------------------------------------
// Surviving polygon/Parquet merge helpers and multi-section runs through the
// chunk store (moved from the removed split-run tests).
// ---------------------------------------------------------------------------

TEST(ChunkPolygonMerge, CellNamesAndGeneUnion) {
    EXPECT_EQ(offset_cell_name("cell-7", 100), "cell-107");
    EXPECT_EQ(offset_cell_name("cell-7", 0), "cell-7");
    EXPECT_EQ(offset_cell_name("", 100), "");
    EXPECT_THROW(offset_cell_name("0", 100), std::runtime_error);
    EXPECT_THROW(offset_cell_name("cell_7", 1), std::runtime_error);
    EXPECT_THROW(offset_cell_name("cell_x", 1), std::runtime_error);
    EXPECT_THROW(offset_cell_name("C1", 1), std::runtime_error);
    EXPECT_EQ(union_gene_names({{"B", "D"}, {"A", "B", "C"}, {}}),
              (std::vector<std::string>{"A", "B", "C", "D"}));
}

PolygonCollection square_polygon(std::int64_t cell, double x0) {
    Eigen::MatrixXd p(2, 4);
    p << x0, x0 + 1, x0 + 1, x0, 0, 0, 1, 1;
    PolygonCollection c;
    c.push_back(baysor_test::cell_polygon(cell, p));
    return c;
}

std::vector<std::pair<std::string, double>> polygon_cells(const nlohmann::json& coll) {
    std::vector<std::pair<std::string, double>> out;
    if (coll.contains("features")) {
        for (const auto& f : coll["features"]) {
            EXPECT_EQ(f["id"], f["properties"]["cell"]);
            out.emplace_back(f["id"].get<std::string>(),
                             f["geometry"]["coordinates"][0][0][0].get<double>());
        }
    } else {
        for (const auto& g : coll["geometries"]) {
            const std::string cell = g["cell"].is_string()
                ? g["cell"].get<std::string>() : "cell-" + std::to_string(g["cell"].get<int>());
            out.emplace_back(cell, g["coordinates"][0][0][0].get<double>());
        }
    }
    return out;
}

TEST(ChunkPolygonMerge, ParquetTables) {
    TempDir tmp("merge_parquet");
    save_polygons_geoparquet(square_polygon(1, 0), tmp.file("a.parquet"));
    save_polygons_geoparquet(square_polygon(2, 5), tmp.file("b.parquet"));
    const auto out = tmp.file("m.parquet");
    EXPECT_EQ(write_polygon_table({{tmp.file("a.parquet"), 1, 0}, {tmp.file("b.parquet"), 2, 5}},
                                  out, /*with_section=*/true), 2);
    const auto cols = peek_table_columns(out);
    std::vector<std::string> names;
    for (const auto& c : cols) names.push_back(c.name);
    EXPECT_EQ(names, (std::vector<std::string>{"cell", "n_vertices", "geometry", "section"}));
    EXPECT_EQ(baysor_test::read_string_column(out, "cell"),
              (std::vector<std::string>{"cell-1", "cell-7"}));
    EXPECT_EQ(baysor_test::read_double_column(out, "section"),
              (std::vector<double>{1, 2}));
    // One input with no offset and no section column is copied byte for byte.
    const auto single = tmp.file("one.parquet");
    EXPECT_EQ(write_polygon_table({{tmp.file("b.parquet"), 3, 0}}, single, /*with_section=*/false), 1);
    EXPECT_EQ(read_text_file(single), read_text_file(tmp.file("b.parquet")));
}

TEST(ChunkPolygonMerge, GeoJsonPolygons) {
    TempDir tmp("merge_geojson");
    using Cells = std::vector<std::pair<std::string, double>>;
    for (const std::string format : {"FeatureCollection", "GeometryCollection", "GeometryCollectionLegacy"}) {
        const baysor::PolygonFormat fmt = baysor::parse_polygon_format(format);
        save_polygons_geojson(square_polygon(1, 0), tmp.file("a.json"), fmt);
        save_polygons_geojson(square_polygon(2, 10), tmp.file("b.json"), fmt);
        const auto out = tmp.file("m.json");
        merge_geojson_polygons({{tmp.file("a.json"), 1, 0}, {tmp.file("b.json"), 2, 3}}, out, fmt, false);
        const auto merged = nlohmann::json::parse(read_text_file(out));
        EXPECT_EQ(polygon_cells(merged), (Cells{{"cell-1", 0.0}, {"cell-5", 10.0}})) << format;
        const auto single = nlohmann::json::parse(read_text_file(tmp.file("a.json")));
        EXPECT_EQ(merged.size(), single.size());
        EXPECT_EQ(merged["type"], single["type"]);
        if (format == "GeometryCollectionLegacy") EXPECT_TRUE(merged["geometries"][1]["cell"].is_number_integer());
    }
    OutputPaths pa, pb;
    pa.polygons_2d = tmp.file("a2.json");
    pa.polygons_3d = tmp.file("a3.json");
    pb.polygons_2d = tmp.file("b2.json");
    pb.polygons_3d = tmp.file("b3.json");
    PolygonStack a = {{"2d", square_polygon(1, 0)}, {"1.5", square_polygon(1, 0)},
                      {"2.5", square_polygon(1, 0)}};
    PolygonStack b = {{"2d", square_polygon(1, 5)}, {"2.5", square_polygon(1, 5)},
                      {"3.5", square_polygon(1, 5)}};
    save_polygon_stack_geojson(a, pa, baysor::PolygonFormat::FeatureCollection);
    save_polygon_stack_geojson(b, pb, baysor::PolygonFormat::FeatureCollection);
    merge_geojson_polygons({{pa.polygons_3d, 1, 0}, {pb.polygons_3d, 2, 2}}, tmp.file("m3.json"),
                           baysor::PolygonFormat::FeatureCollection, true);
    const auto merged = nlohmann::json::parse(read_text_file(tmp.file("m3.json")));
    ASSERT_EQ(merged.size(), 3u);
    EXPECT_EQ(polygon_cells(merged["1.5"]), (Cells{{"cell-1", 0.0}}));
    EXPECT_EQ(polygon_cells(merged["2.5"]), (Cells{{"cell-1", 0.0}, {"cell-3", 5.0}}));
    EXPECT_EQ(polygon_cells(merged["3.5"]), (Cells{{"cell-3", 5.0}}));
    EXPECT_EQ(merged["2.5"]["type"], "FeatureCollection");
    EXPECT_FALSE(fs::exists(tmp.file("m3.json.layer0.tmp")));
}

/// Two square sections 400 um apart with spatially structured genes.
std::string write_two_sections_split(const TempDir& tmp, const std::string& name) {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(0, 1);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene,transcript_id\n";
    std::int64_t id = 1;
    auto section = [&](double x0, int n, int gene_shift) {
        for (int k = 0; k < n; ++k) {
            const double x = x0 + 150 * u(rng), y = 150 * u(rng);
            const int type = (static_cast<int>(x / 12) + static_cast<int>(y / 12)) % 2;
            const int g = (u(rng) < 0.8 ? type * 3 : static_cast<int>(6 * u(rng))) % 6 + gene_shift;
            f << x << "," << y << ",G" << g << "," << id++ << "\n";
        }
    };
    section(0, 6000, 0);
    section(550, 4000, 2);
    return tmp.file(name);
}

TEST(ChunkCli, MultiSectionRunsGoThroughTheChunkStoreAndMergeDirectly) {
    TempDir tmp("chunk_multi_sections");
    const std::string f = write_two_sections_split(tmp, "m.csv");
    const std::string opts = " -m 10 -s 6 --iters 20 -t 1 --n-clusters 2";
    const std::string out = tmp.file("out");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    const SectionMap map = baysor_test::section_map_from_json(read_text_file(o / "sections.json"));
    ASSERT_EQ(map.n_sections, 2);

    // The merged table has both sections, the component column and unique cells.
    const auto mol = lines_of(read_text_file(o / "segmentation.csv"));
    ASSERT_GT(mol.size(), 1u);
    EXPECT_NE(mol[0].find(",section,is_noise"), std::string::npos) << mol[0];
    const auto mol_cell = csv_column(o / "segmentation.csv", "cell");
    const auto mol_x = csv_column(o / "segmentation.csv", "x");
    const auto mol_y = csv_column(o / "segmentation.csv", "y");
    const auto mol_section = csv_column(o / "segmentation.csv", "section");
    const auto mol_noise = csv_column(o / "segmentation.csv", "is_noise");
    std::map<std::string, int> cell_section;
    for (std::size_t k = 0; k < mol_cell.size(); ++k) {
        EXPECT_TRUE(mol_noise[k] == "true" || mol_noise[k] == "false") << mol[k + 1];
        const int c = std::stoi(mol_section[k]);
        EXPECT_EQ(map.section_of(std::stod(mol_x[k]), std::stod(mol_y[k])), c);
        if (!mol_cell[k].empty()) {
            auto [it, inserted] = cell_section.emplace(mol_cell[k], c);
            EXPECT_EQ(it->second, c) << mol_cell[k];
        }
    }
    EXPECT_EQ(mol_cell.size() + 1, lines_of(read_text_file(f)).size());
    const auto cells = lines_of(read_text_file(o / "segmentation_cell_stats.csv"));
    std::set<std::string> names;
    std::int64_t cells1 = 0, cells2 = 0;
    for (std::size_t k = 1; k < cells.size(); ++k) {
        const std::string name = cells[k].substr(0, cells[k].find(','));
        EXPECT_TRUE(names.insert(name).second) << name;
        const int c = std::stoi(cells[k].substr(cells[k].rfind(',') + 1));
        if (c == 1) ++cells1; else ++cells2;
    }
    EXPECT_GT(cells1, 0);
    EXPECT_GT(cells2, 0);
    // The union gene list of both sections (section 1 has G0..G5, section 2 G2..G7).
    {
        const auto h = baysor_test::h5_open((o / "segmentation_counts.loom").string());
        ASSERT_GE(h.id, 0);
        EXPECT_EQ(h5_strings(h, "row_attrs/Name"),
                  (std::vector<std::string>{"G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7"}));
    }
    const auto info = nlohmann::json::parse(read_text_file(o / "run_info.json"));
    ASSERT_EQ(info["sections"]["count"], 2);
    const auto& list = info["sections"]["list"];
    ASSERT_EQ(list.size(), 2u);
    for (std::size_t k = 0; k < 2; ++k) {
        EXPECT_EQ(list[k]["status"], "complete");
        EXPECT_TRUE(list[k].contains("molecules"));
        EXPECT_TRUE(list[k].contains("cells"));
        EXPECT_TRUE(list[k].contains("genes"));
        EXPECT_TRUE(list[k].contains("scale"));
        EXPECT_TRUE(list[k].contains("iterations"));
        EXPECT_TRUE(list[k].contains("seconds"));
        EXPECT_TRUE(list[k].contains("cell_offset"));
        EXPECT_FALSE(list[k].contains("directory"));
    }
    EXPECT_EQ(list[1]["cell_offset"], cells1);
    EXPECT_TRUE(info.contains("chunks"));

    // --no-independent-sections: no section detection, the whole dataset is one section
    // planned by --memory-limit like any other, no components files and
    // run_info.json as for one section (no components list).
    const std::string single = tmp.file("single");
    r = run_cli(tmp, "run '" + f + "'" + opts + " --no-independent-sections -o '" + single + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_FALSE(fs::exists(fs::path(single) / "sections.json"));
    EXPECT_FALSE(fs::exists(fs::path(single) / "sections.png"));
    EXPECT_EQ(lines_of(read_text_file(fs::path(single) / "segmentation.csv"))[0].find("section"),
              std::string::npos);
    {
        const auto one = nlohmann::json::parse(read_text_file(fs::path(single) / "run_info.json"));
        ASSERT_TRUE(one.contains("chunks"));
        EXPECT_EQ(one["chunks"]["n_chunks"], 1);
        EXPECT_EQ(one["chunks"]["sections"].size(), 1u);
        EXPECT_EQ(one["chunks"]["sections"][0]["chunks"][0]["halo_molecules"], 0);
        EXPECT_FALSE(one.contains("sections"));
    }
    // Above the cap the same one section is cut by the plan.
    const std::string cut_single = tmp.file("single_cut");
    const std::string molecules1000 = tmp.write("molecules1000.toml", "[chunks]\nmolecules = 1000\n");
    r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 8 -t 1 --skip-ncv-color"
                       " --no-independent-sections -c '" + molecules1000 + "' -o '" + cut_single + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_FALSE(fs::exists(fs::path(cut_single) / "sections.json"));
    EXPECT_FALSE(fs::exists(fs::path(cut_single) / "sections.png"));
    {
        const auto cut = nlohmann::json::parse(read_text_file(fs::path(cut_single) / "run_info.json"));
        ASSERT_TRUE(cut.contains("chunks"));
        EXPECT_GT(cut["chunks"]["n_chunks"].get<int>(), 1);
        EXPECT_EQ(cut["chunks"]["sections"].size(), 1u);
        EXPECT_FALSE(cut.contains("sections"));
    }

    // A [chunks] molecules above both sections runs each section as one chunk
    // without cutting, and writes the same merged files.
    const std::string one_chunk_each = tmp.file("one_chunk_each");
    const std::string molecules_large = tmp.write("molecules_large.toml",
                                                  "[chunks]\nmolecules = 100000\n");
    r = run_cli(tmp, "run '" + f + "'" + opts + " -c '" + molecules_large +
                       "' -o '" + one_chunk_each + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path nc(one_chunk_each);
    const auto nc_info = nlohmann::json::parse(read_text_file(nc / "run_info.json"));
    ASSERT_TRUE(nc_info.contains("chunks"));
    EXPECT_EQ(nc_info["chunks"]["sections"].size(), 2u);
    for (const auto& c : nc_info["chunks"]["sections"]) EXPECT_EQ(c["chunks"].size(), 1u);
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_polygons_2d.json"}) {
        EXPECT_EQ(read_text_file(nc / file), read_text_file(o / file)) << file;
    }

    // OUT3-3: no build writes <output>/sections/<id>/; a fresh run leaves the
    // user's numbered directories there.
    fs::create_directories(o / "sections" / "1");
    fs::create_directories(o / "sections" / "2");
    fs::create_directories(o / "sections" / "notes");
    r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_TRUE(fs::exists(o / "sections" / "1"));
    EXPECT_TRUE(fs::exists(o / "sections" / "2"));
    EXPECT_TRUE(fs::exists(o / "sections" / "notes"));
}

/// The two sections of write_two_pieces_split with a prior column: cells on the
/// 12 um lattice in section 1, label 0 for every molecule of section 2.
std::string write_two_sections_prior_in_one_split(const TempDir& tmp, const std::string& name) {
    const auto lines = lines_of(read_text_file(write_two_sections_split(tmp, "base_" + name)));
    std::ofstream f(tmp.path / name);
    f << lines[0] << ",cell\n";
    for (std::size_t k = 1; k < lines.size(); ++k) {
        double x, y;
        char comma;
        std::istringstream row(lines[k]);
        row >> x >> comma >> y;
        const double dx = std::fmod(x, 12) - 6, dy = std::fmod(y, 12) - 6;
        const bool in_prior = x < 300 && dx * dx + dy * dy <= 25;
        f << lines[k] << ","
          << (in_prior ? static_cast<int>(y / 12) * 13 + static_cast<int>(x / 12) + 1 : 0) << "\n";
    }
    return tmp.file(name);
}

/// Two tissue sections with a text prior: distinct labels plus one label
/// ("shared") in both sections with different molecule counts, and "tiny" with
/// one molecule (filtered by min_molecules_per_segment). Labels sorted over the
/// dataset: alpha=1, beta=2, gamma=3, shared=4, tiny=5 (filtered -> 0), zeta=6.
std::string write_two_sections_shared_prior(const TempDir& tmp, const std::string& name) {
    std::mt19937 rng(43);
    std::normal_distribution<double> jitter(0.0, 2.0);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "transcript_id,x,y,gene,prior\n";
    int tid = 0;
    auto add_cell = [&](double cx, double cy, const char* prior, const char* g0, const char* g1,
                        int molecules) {
        for (int m = 0; m < molecules; ++m) {
            ++tid;
            f << tid << ',' << cx + jitter(rng) << ',' << cy + jitter(rng) << ','
              << (m % 2 == 0 ? g0 : g1) << ',' << prior << "\n";
        }
    };
    add_cell(60.0, 60.0, "alpha", "G1", "G2", 80);
    add_cell(74.0, 60.0, "shared", "G3", "G4", 60);
    add_cell(88.0, 60.0, "zeta", "G1", "G3", 80);
    add_cell(460.0, 60.0, "beta", "G5", "G6", 80);
    add_cell(474.0, 60.0, "shared", "G3", "G4", 100);
    add_cell(488.0, 60.0, "gamma", "G5", "G7", 80);
    ++tid;
    f << tid << ",60,60,G1,tiny\n";
    return tmp.file(name);
}

/// The molecule table's transcript_id -> prior_segmentation and the sections
/// each prior number occurs in, read from a run's segmentation.csv.
void read_prior_numbers(const fs::path& out, std::map<int, int>* by_id,
                        std::map<int, std::set<int>>* sections) {
    const auto lines = lines_of(read_text_file(out / "segmentation.csv"));
    ASSERT_GT(lines.size(), 1u);
    auto fields = [](const std::string& line) {
        std::vector<std::string> out;
        std::stringstream ss(line);
        for (std::string field; std::getline(ss, field, ',');) out.push_back(field);
        return out;
    };
    const auto names = fields(lines.front());
    auto col = [&](const std::string& name) {
        const auto it = std::find(names.begin(), names.end(), name);
        EXPECT_NE(it, names.end()) << name;
        return static_cast<std::size_t>(it - names.begin());
    };
    const std::size_t id_col = col("transcript_id");
    const std::size_t prior_col = col("prior_segmentation");
    const auto section_it = std::find(names.begin(), names.end(), "section");
    const std::size_t section_col =
        section_it == names.end() ? names.size()
                                  : static_cast<std::size_t>(section_it - names.begin());
    for (std::size_t k = 1; k < lines.size(); ++k) {
        const auto row = fields(lines[k]);
        const int id = std::stoi(row[id_col]);
        const int prior = std::stoi(row[prior_col]);
        (*by_id)[id] = prior;
        if (sections != nullptr && section_col < row.size() && prior > 0) {
            (*sections)[prior].insert(std::stoi(row[section_col]));
        }
    }
}

TEST(ChunkCli, PriorLabelsAreNumberedOverTheWholeDataset) {
    TempDir tmp("chunk_prior_global_numbers");
    const std::string f = write_two_sections_shared_prior(tmp, "m.csv");
    const std::string cfg = tmp.write("cfg.toml", "[sections]\ngap = 50\n");
    // Section 1 has a large section in x > 400, section 2 the one in x < 300:
    // read the label of every transcript id from the input.
    std::map<int, std::string> label_of;
    {
        const auto lines = lines_of(read_text_file(f));
        for (std::size_t k = 1; k < lines.size(); ++k) {
            const std::size_t last = lines[k].rfind(',');
            label_of[std::stoi(lines[k].substr(0, lines[k].find(',')))] =
                lines[k].substr(last + 1);
        }
    }
    const std::map<std::string, int> expected{{"alpha", 1}, {"beta", 2}, {"gamma", 3},
                                              {"shared", 4}, {"tiny", 0}, {"zeta", 6}};
    const std::string base = "run '" + f + "' :prior --unassigned-prior-label 0 -m 10 -s 8 "
                             "--iters 10 -t 1 --n-clusters 2 --skip-ncv-color -c '" + cfg + "'";
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, base + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    std::map<int, int> by_id;
    std::map<int, std::set<int>> sections_by_prior;
    read_prior_numbers(fs::path(out), &by_id, &sections_by_prior);
    ASSERT_EQ(by_id.size(), label_of.size());
    std::set<int> present;
    for (const auto& [id, label] : label_of) {
        ASSERT_TRUE(by_id.count(id)) << id;
        EXPECT_EQ(by_id[id], expected.at(label)) << "transcript " << id << " label " << label;
        if (by_id[id] > 0) present.insert(by_id[id]);
    }
    EXPECT_EQ(present, (std::set<int>{1, 2, 3, 4, 6}));
    // The shared label has one number and occurs in both sections.
    EXPECT_EQ(sections_by_prior[4], (std::set<int>{1, 2}));

    // --no-independent-sections numbers the same label over the whole dataset:
    // the column is the same for every molecule.
    const std::string single = tmp.file("single");
    const auto rs = run_cli(tmp, base + " --no-independent-sections -o '" + single + "'");
    ASSERT_EQ(rs.exit_code, 0) << rs.out << rs.err;
    std::map<int, int> single_by_id;
    read_prior_numbers(fs::path(single), &single_by_id, nullptr);
    EXPECT_EQ(single_by_id, by_id);
}

/// The qc_flags recipe of docs/output_files.md, recomputed from the merged
/// molecule and cell tables: cell -> flag string.
std::map<std::string, std::string> recompute_qc_flags(const fs::path& out) {
    auto fields = [](const std::string& line) {
        std::vector<std::string> out;
        std::stringstream ss(line);
        for (std::string field; std::getline(ss, field, ',');) out.push_back(field);
        return out;
    };
    auto columns = [&](const std::string& line) {
        std::map<std::string, std::size_t> at;
        const auto names = fields(line);
        for (std::size_t i = 0; i < names.size(); ++i) at[names[i]] = i;
        return at;
    };
    const auto mol_lines = lines_of(read_text_file(out / "segmentation.csv"));
    const auto mol_col = columns(mol_lines.front());
    std::map<std::string, int> n;
    std::map<std::string, std::map<int, int>> cell_prior;
    std::map<std::string, std::map<int, int>> cell_cluster;
    std::map<int, long long> totals;
    const auto has_cluster = mol_col.count("cluster") != 0;
    for (std::size_t k = 1; k < mol_lines.size(); ++k) {
        const auto row = fields(mol_lines[k]);
        const int prior = std::stoi(row.at(mol_col.at("prior_segmentation")));
        if (prior > 0) ++totals[prior];
        const std::string& cell = row.at(mol_col.at("cell"));
        if (cell.empty()) continue;
        ++n[cell];
        if (prior > 0) ++cell_prior[cell][prior];
        if (has_cluster) {
            const int cluster = std::stoi(row.at(mol_col.at("cluster")));
            if (cluster > 0) ++cell_cluster[cell][cluster];
        }
    }
    const auto cell_lines = lines_of(read_text_file(out / "segmentation_cell_stats.csv"));
    const auto cell_col = columns(cell_lines.front());
    const auto has_ac = cell_col.count("avg_assignment_confidence") != 0;
    std::map<std::string, std::string> flags;
    for (std::size_t k = 1; k < cell_lines.size(); ++k) {
        const auto row = fields(cell_lines[k]);
        const std::string& cell = row.at(cell_col.at("cell"));
        const double nc = static_cast<double>(n[cell]);
        int dominant = 0, dominant_count = 0, merged_labels = 0;
        for (const auto& [label, count] : cell_prior[cell]) {
            if (count > dominant_count) {
                dominant_count = count;
                dominant = label;
            }
            if (nc > 0 && static_cast<double>(count) / nc >= 0.2) ++merged_labels;
        }
        bool fragment_prior = false;
        if (dominant > 0 && nc > 0 &&
            static_cast<double>(dominant_count) / nc >= 0.5) {
            const auto it = totals.find(dominant);
            const long long total = it == totals.end() ? 0 : it->second;
            fragment_prior = total > 0 &&
                static_cast<double>(dominant_count) / static_cast<double>(total) < 0.5;
        }
        bool fragment_unstable = false;
        if (has_ac) {
            const std::string& text = row.at(cell_col.at("avg_assignment_confidence"));
            if (!text.empty()) fragment_unstable = std::stod(text) < 0.7;
        }
        int first = 0, second = 0;
        for (const auto& [cluster, count] : cell_cluster[cell]) {
            (void)cluster;
            if (count > first) {
                second = first;
                first = count;
            } else if (count > second) {
                second = count;
            }
        }
        const bool admixed = has_cluster && nc > 0 && second >= 10 &&
                             static_cast<double>(second) / nc >= 0.3;
        std::vector<const char*> cell_flags;
        if (fragment_prior) cell_flags.push_back("fragment_prior");
        if (fragment_unstable) cell_flags.push_back("fragment_unstable");
        if (merged_labels >= 2) cell_flags.push_back("merged_prior");
        if (admixed) cell_flags.push_back("admixed");
        std::string joined;
        for (const char* flag : cell_flags) {
            if (!joined.empty()) joined += ';';
            joined += flag;
        }
        flags[cell] = joined;
    }
    return flags;
}

TEST(ChunkCli, QcFlagsUseThePriorLabelTotalsOfTheWholeTable) {
    TempDir tmp("chunk_qc_global_totals");
    const std::string f = write_two_sections_shared_prior(tmp, "m.csv");
    const std::string cfg = tmp.write("cfg.toml", "[sections]\ngap = 50\n");
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f + "' :prior --unassigned-prior-label 0 -m 10 -s 8 "
                                "--iters 10 -t 1 --n-clusters 2 --skip-ncv-color -c '" + cfg +
                                "' -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    const auto recipe = recompute_qc_flags(o);
    const auto cell_lines = lines_of(read_text_file(o / "segmentation_cell_stats.csv"));
    auto fields = [](const std::string& line) {
        std::vector<std::string> out;
        std::stringstream ss(line);
        for (std::string field; std::getline(ss, field, ',');) out.push_back(field);
        return out;
    };
    const auto names = fields(cell_lines.front());
    const std::size_t cell_at = static_cast<std::size_t>(
        std::find(names.begin(), names.end(), "cell") - names.begin());
    const std::size_t flags_at = static_cast<std::size_t>(
        std::find(names.begin(), names.end(), "qc_flags") - names.begin());
    ASSERT_LT(flags_at, names.size());
    int fragment_prior_cells = 0;
    for (std::size_t k = 1; k < cell_lines.size(); ++k) {
        const auto row = fields(cell_lines[k]);
        const std::string cell = row[cell_at];
        const std::string flags = flags_at < row.size() ? row[flags_at] : "";
        EXPECT_EQ(flags, recipe.at(cell)) << cell;
        if (flags.find("fragment_prior") != std::string::npos) ++fragment_prior_cells;
    }
    // The 60-molecule piece of the shared label is a smaller piece once the
    // label's 160 molecules of both sections are the total; per-section totals
    // (60) would not flag it.
    EXPECT_GT(fragment_prior_cells, 0);
}

TEST(ChunkCli, SectionThatFailsADatasetCheckIsReportedAndTheOthersAreMerged) {
    TempDir tmp("chunk_cli_failed_section");
    const std::string f = write_two_sections_prior_in_one_split(tmp, "m.csv");
    const std::string args = " :cell -m 10 -s 6 --iters 10 -t 1 --skip-ncv-color --unassigned-prior-label 0";
    const std::string out = tmp.file("out");
    auto r = run_cli(tmp, "run '" + f + "'" + args + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 3) << r.out << r.err;
    const fs::path o(out);
    const auto mol = lines_of(read_text_file(o / "segmentation.csv"));
    ASSERT_GT(mol.size(), 1u);
    for (std::size_t k = 1; k < mol.size(); ++k) {
        EXPECT_NE(mol[k].find(",1,"), std::string::npos) << mol[k];
    }
    const auto info = nlohmann::json::parse(read_text_file(o / "run_info.json"));
    ASSERT_EQ(info["sections"]["count"], 2);
    EXPECT_EQ(info["sections"]["list"][0]["status"], "complete");
    EXPECT_EQ(info["sections"]["list"][1]["status"].get<std::string>()
                  .rfind("failed: Prior segmentation covers only", 0), 0u)
        << info["sections"]["list"][1]["status"];
    EXPECT_GT(info["sections"]["list"][1]["molecules"].get<std::int64_t>(), 0);

    // --resume keeps the finished work (the scratch and finished chunks) and
    // retries the failed section, which fails again.
    const std::string merged = read_text_file(o / "segmentation.csv");
    r = run_cli(tmp, "run '" + f + "'" + args + " -o '" + out + "' --resume");
    EXPECT_EQ(r.exit_code, 3) << r.out << r.err;
    EXPECT_EQ(read_text_file(o / "segmentation.csv"), merged);
    EXPECT_NE((r.out + r.err).find("finished by an earlier run"), std::string::npos) << r.all();
}

TEST(ChunkCli, ResumedRunPrintsTheSamePriorDiagnosticsAsAFreshRun) {
    // PLAN3-4: the store keeps the molecule and section boxes, so a resumed
    // run prints the prior diagnostics from chunks.json instead of re-reading
    // the whole store.
    TempDir tmp("chunk_cli_resume_prior_bounds");
    const std::string f = write_two_prior_blobs(tmp, "two.csv");
    const std::string cfg = tmp.write("cfg3000.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 3000\n");
    const std::string args = "run '" + f + "' :prior -m 5 --iters 8 -t 1 --n-clusters 2 "
                             "-c '" + cfg + "' --ncv-method no --unassigned-prior-label 0";
    const std::string fresh = tmp.file("fresh");
    const auto r1 = run_cli(tmp, args + " --keep-scratch -o '" + fresh + "'",
                            "BAYSOR_TEST=interrupt_at=fit:1");
    ASSERT_EQ(r1.exit_code, 143) << r1.out << r1.err;
    const std::string fresh_log = r1.out + r1.err;
    const std::size_t fresh_at = fresh_log.find("Prior diagnostics: type=column");
    ASSERT_NE(fresh_at, std::string::npos) << fresh_log;
    const std::string fresh_line =
        fresh_log.substr(fresh_at, fresh_log.find('\n', fresh_at) - fresh_at);
    const auto r2 = run_cli(tmp, args + " --resume --keep-scratch -o '" + fresh + "'");
    ASSERT_EQ(r2.exit_code, 0) << r2.out << r2.err;
    const std::string resumed_log = r2.out + r2.err;
    EXPECT_NE(resumed_log.find("Chunk store of the earlier attempt reused"), std::string::npos)
        << resumed_log;
    const std::size_t resumed_at = resumed_log.find("Prior diagnostics: type=column");
    ASSERT_NE(resumed_at, std::string::npos) << resumed_log;
    const std::string resumed_line =
        resumed_log.substr(resumed_at, resumed_log.find('\n', resumed_at) - resumed_at);
    EXPECT_EQ(resumed_line, fresh_line);
}

TEST(ChunkCli, ResumeOfAFinishedMultiSectionRunComparesScratchParameters) {
    TempDir tmp("chunk_cli_resume_params");
    const std::string f = write_two_sections_split(tmp, "m.csv");
    const std::string args = " -m 10 -s 6 --iters 10 --n-clusters 2";
    const std::string out = tmp.file("out");
    const fs::path o(out);
    auto r = run_cli(tmp, "run '" + f + "'" + args + " -t 1 --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string merged = read_text_file(o / "segmentation.csv");
    std::size_t log_seen = read_text_file(o / "segmentation_log.log").size();
    auto log_of_last_run = [&]() {
        const std::string log = read_text_file(o / "segmentation_log.log");
        const std::string last = log.substr(std::min(log_seen, log.size()));
        log_seen = log.size();
        return last;
    };
    r = run_cli(tmp, "run '" + f + "'" + args + " -t 2 --resume --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_EQ(read_text_file(o / "segmentation.csv"), merged);
    EXPECT_NE(log_of_last_run().find("finished by an earlier run"), std::string::npos);

    // E-17: an output-only option changed on resume re-runs the output steps
    // (the NCV method is part of the chunk colour result, so the chunks are
    // segmented with the new fits) and the outputs match it.
    r = run_cli(tmp, "run '" + f + "'" + args + " -t 1 --ncv-method no --resume --keep-scratch -o '" +
                     out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_EQ(lines_of(read_text_file(o / "segmentation.csv"))[0].find("ncv_color"), std::string::npos);
    const std::string ncv_log = log_of_last_run();
    EXPECT_NE(ncv_log.find("Output options changed ("), std::string::npos) << ncv_log;
    EXPECT_NE(ncv_log.find("plotting.ncv_method = \"fast\" in the chunk scratch, \"no\" now"),
              std::string::npos) << ncv_log;
    const std::string fresh = tmp.file("fresh_ncv_no");
    r = run_cli(tmp, "run '" + f + "'" + args + " -t 1 --ncv-method no -o '" + fresh + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv"}) {
        EXPECT_EQ(read_text_file(o / file), read_text_file(fs::path(fresh) / file)) << file;
    }

    r = run_cli(tmp, "run '" + f + "'" + args + " -t 1 --ncv-method no -p --resume --keep-scratch -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_TRUE(fs::exists(o / "report.html"));
    EXPECT_NE(read_text_file(o / "report.html").find("Tissue sections and chunks"), std::string::npos);

    // A result-affecting parameter still refuses the resume and names it.
    r = run_cli(tmp, "run '" + f + "' -m 10 -s 7 --iters 10 --n-clusters 2 -t 1 --ncv-method no -p --resume --keep-scratch -o '" +
                     out + "'");
    EXPECT_EQ(r.exit_code, 1);
    EXPECT_NE(r.all().find("segmentation.scale = 6 in the chunk scratch, 7 now"), std::string::npos)
        << r.all();
}

TEST(ChunkCli, ResumeAfterFailedOptionalStepsRedoesThem) {
    TempDir tmp("chunk_cli_resume_exit3");
    const std::string f = write_two_sections_split(tmp, "m.csv");
    const std::string args = " -m 10 -s 6 --iters 10 -t 1 --n-clusters 2";
    const std::string out = tmp.file("out");
    const fs::path o(out);
    auto r = run_cli(tmp, "run '" + f + "'" + args + " -o '" + out + "'",
                     "BAYSOR_TEST=fail_at=polygons");
    ASSERT_EQ(r.exit_code, 3) << r.out << r.err;
    // Moved here from the deleted one-chunk/chunked polygon-failure tests
    // (TESTA3-6): the stage's own message and the count matrix that is
    // written before the polygons.
    EXPECT_NE((r.out + r.err).find("The polygon files are not written."), std::string::npos)
        << r.all();
    EXPECT_TRUE(fs::exists(o / "segmentation_counts.loom"));
    EXPECT_TRUE(fs::exists(o / "segmentation.csv"));
    EXPECT_FALSE(fs::exists(o / "segmentation_polygons_2d.json"));
    EXPECT_TRUE(fs::exists(o / "chunks"));
    r = run_cli(tmp, "run '" + f + "'" + args + " -o '" + out + "' --resume");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_TRUE(fs::exists(o / "segmentation_polygons_2d.json"));
    EXPECT_FALSE(fs::exists(o / "chunks"));
}

void write_label_tiff_split(const std::string& path, std::uint32_t width, std::uint32_t height) {
    std::vector<std::uint16_t> px(static_cast<std::size_t>(width) * height, 0);
    const int nx = static_cast<int>(width) / 12;
    for (std::uint32_t r = 0; r < height; ++r) {
        for (std::uint32_t c = 0; c < width; ++c) {
            const int i = static_cast<int>(c) / 12, j = static_cast<int>(r) / 12;
            const double dx = c - (i * 12 + 6.0), dy = r - (j * 12 + 6.0);
            if (dx * dx + dy * dy <= 16) px[r * width + c] = static_cast<std::uint16_t>(j * nx + i + 1);
        }
    }
    baysor_test::write_tiff_mask(path, px, width, height);
}

TEST(ChunkCli, MultiSectionImagePriorWithEstimatedScale) {
    TempDir tmp("chunk_cli_image");
    const std::string f = write_two_sections_split(tmp, "m.csv");
    const std::string mask = tmp.file("mask.tif");
    write_label_tiff_split(mask, 720, 160);
    const std::string args = "-m 10 --iters 15 -t 1 --n-clusters 2 --skip-ncv-color";
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f + "' '" + mask + "' " + args + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    const auto comp = baysor_test::read_double_column((o / "segmentation_cell_stats.csv").string(), "section");
    EXPECT_EQ(std::set<double>(comp.begin(), comp.end()), (std::set<double>{1, 2}));
    const std::string log = r.out + r.err;
    std::size_t diagnostics = 0;
    for (std::size_t at = log.find("Prior diagnostics: type=image"); at != std::string::npos;
         at = log.find("Prior diagnostics: type=image", at + 1)) {
        ++diagnostics;
    }
    EXPECT_GE(diagnostics, 2u) << log;
}

TEST(ChunkCli, MultiSectionParquetTsvAndReport) {
    TempDir tmp("chunk_cli_parquet");
    const std::string f = write_two_sections_split(tmp, "m.csv");
    const std::string opts = " -m 10 -s 6 --iters 10 -t 2 --skip-ncv-color";
    const std::string out = tmp.file("out");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " --output-style parquet -p -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    for (const char* file : {"molecules.parquet", "cells.parquet", "feature_matrix.h5",
                             "feature_matrix_expected.h5", "cell_boundaries.parquet",
                             "report.html", "sections.png"}) {
        EXPECT_TRUE(fs::exists(o / file)) << file;
    }
    const auto comp = baysor_test::read_double_column((o / "cells.parquet").string(), "section");
    EXPECT_EQ(std::set<double>(comp.begin(), comp.end()), (std::set<double>{1, 2}));
    const std::string html = read_text_file(o / "report.html");
    EXPECT_NE(html.find("data:image/png;base64,"), std::string::npos);
    EXPECT_NE(html.find("Tissue sections and chunks"), std::string::npos);
    EXPECT_FALSE(fs::exists(o / "sections" / "1" / "report.html"));

    const std::string tsv = tmp.file("tsv");
    r = run_cli(tmp, "run '" + f + "'" + opts +
                     " --count-matrix-format TSV --polygon-format none -p -o '" + tsv + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string tsv_matrix = read_text_file(fs::path(tsv) / "segmentation_counts.tsv");
    const auto header = tsv_matrix.substr(0, tsv_matrix.find('\n'));
    EXPECT_NE(header.find("cell-1"), std::string::npos) << header;
    EXPECT_TRUE(fs::exists(fs::path(tsv) / "segmentation_counts_expected.tsv"));
    EXPECT_FALSE(fs::exists(fs::path(tsv) / "segmentation_polygons_2d.json"));

    // --dry-run of a multi-section dataset prints the plan of the path that runs.
    r = run_cli(tmp, "run '" + f + "'" + opts + " --dry-run");
    ASSERT_EQ(r.exit_code, 0) << r.err;
    EXPECT_NE(r.out.find("Chunk plan (dry run"), std::string::npos) << r.out;
}

TEST(ChunkCli, MultiSectionCutWithGraphClusteringRunsEachCutSectionAsOneChunk) {
    TempDir tmp("chunk_cli_graph_one_chunk");
    const std::string f = write_two_blobs(tmp, "two.csv");
    const std::string cfg = tmp.write("cfg600.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 600\n");
    for (const char* method : {"leiden", "louvain"}) {
        const std::string out = tmp.file(std::string("out_") + method);
        const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 8 -t 1 --n-clusters 2 "
                                    "-c '" + cfg + "' --ncv-method no "
                                    "--cluster-basis-sample-size 200 --cluster-method " +
                                    std::string(method) + " -o '" + out + "'");
        ASSERT_EQ(r.exit_code, 0) << method << r.out << r.err;
        const std::string log = r.out + r.err;
        EXPECT_NE(log.find("runs as one chunk, predicted to peak at"), std::string::npos)
            << method << log;
        EXPECT_NE(log.find(std::string(method) +
                           " clustering is not supported for a tissue section cut into several chunks"),
                  std::string::npos) << method << log;
        const auto info = nlohmann::json::parse(read_text_file(fs::path(out) / "run_info.json"));
        ASSERT_TRUE(info.contains("chunks"));
        EXPECT_EQ(info["chunks"]["sections"].size(), 2u);
        for (const auto& c : info["chunks"]["sections"]) EXPECT_EQ(c["chunks"].size(), 1u);
    }
}


// P6: a prior-estimated scale whose standard deviation is 0 sets scale_std to
// "0.000000" (xen-fixture is the identity case; this fixture makes the std
// exactly 0).
TEST(ChunkCli, OneChunkSectionTakesAStdZeroPriorScale) {
    TempDir tmp("chunk_std_zero");
    std::ofstream f(tmp.path / "prior.csv");
    f << "x,y,gene,prior\n";
    const double centres[4][2] = {{0, 0}, {10, 0}, {0, 10}, {10, 10}};
    const int off[20][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                            {1, 1}, {1, -1}, {-1, 1}, {-1, -1},
                            {2, 0}, {-2, 0}, {0, 2}, {0, -2},
                            {2, 1}, {2, -1}, {-2, 1}, {-2, -1},
                            {1, 2}, {1, -2}, {-1, 2}, {-1, -2}};
    for (int c = 0; c < 4; ++c) {
        const double cx = centres[c][0], cy = centres[c][1];
        for (int k = 0; k < 20; ++k) {
            f << cx + off[k][0] << ',' << cy + off[k][1] << ",G" << (k % 4 + 1)
              << ',' << (c + 1) << "\n";
        }
    }
    f.close();
    const std::string csv = tmp.file("prior.csv");
    const std::string opts = " -m 5 --iters 5 -t 1 --skip-ncv-color";
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + csv + "' :prior --unassigned-prior-label 0" + opts +
                           " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string dump = read_text_file(fs::path(out) / "segmentation_params.dump.toml");
    EXPECT_EQ(toml_value(dump, "scale_std"), "\"0.000000\"");
    EXPECT_NE((r.out + r.err).find("Using scale=5.00, scale_std=0.000000"), std::string::npos)
        << r.all();
}

// O3/O4: a single one-chunk section writes a sections.json without a chunk
// layer, chunk id or plan notes; the run prints the one-section summary
// lines (OUT3-2, moved here with TESTA3-2).
TEST(ChunkCli, OneChunkSectionsHaveNoChunkLayer) {
    TempDir tmp("chunk_sections_one");
    const std::string f = write_field(tmp, "field.csv", 10, 8, 12, 120);
    const std::string opts = " -m 5 -s 5 --iters 5 -t 1 --skip-ncv-color";
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string json = read_text_file(fs::path(out) / "sections.json");
    EXPECT_EQ(json.find("\"chunks\""), std::string::npos) << json;
    EXPECT_TRUE(fs::exists(fs::path(out) / "sections.png"));
    const std::string log = r.out + r.err;
    EXPECT_NE(log.find("); stitch "), std::string::npos) << log;
    EXPECT_NE(log.find(" s, section "), std::string::npos) << log;
    EXPECT_EQ(log.find("matched group(s) hold two cells"), std::string::npos) << log;
    EXPECT_NE(log.find("Output files of 1 section(s) written in"), std::string::npos) << log;
}


/// OD-8 fixture: a normal tissue blob at x=0 and, optionally, a noisy section
/// at x=240 whose positions hold 20 exact copies each, so every molecule's 10th
/// neighbour distance is 0 and confidence is below 0.25 everywhere.
std::string write_normal_and_noisy_sections(const TempDir& tmp, const std::string& name,
                                            bool with_normal, bool with_noisy) {
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene\n";
    if (with_normal) {
        std::mt19937 rng(7);
        std::normal_distribution<double> jitter(0.0, 2.5);
        for (int cj = 0; cj < 10; ++cj) {
            for (int ci = 0; ci < 10; ++ci) {
                const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
                for (int m = 0; m < 40; ++m) {
                    f << ci * 12.0 + 6.0 + jitter(rng) << ','
                      << cj * 12.0 + 6.0 + jitter(rng) << ",G" << g0 << "\n";
                }
            }
        }
    }
    if (with_noisy) {
        for (int cj = 0; cj < 10; ++cj) {
            for (int ci = 0; ci < 10; ++ci) {
                const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
                for (int m = 0; m < 20; ++m) {
                    f << 240.0 + ci * 12.0 + 6.0 << ',' << cj * 12.0 + 6.0
                      << ",G" << g0 << "\n";
                }
            }
        }
    }
    return tmp.file(name);
}

std::vector<std::vector<std::string>> parse_csv_rows(const std::string& path) {
    std::vector<std::vector<std::string>> rows;
    for (const std::string& line : lines_of(read_text_file(path))) {
        if (line.empty()) continue;
        std::vector<std::string> fields;
        std::size_t begin = 0;
        for (;;) {
            const std::size_t comma = line.find(',', begin);
            if (comma == std::string::npos) {
                fields.push_back(line.substr(begin));
                break;
            }
            fields.push_back(line.substr(begin, comma - begin));
            begin = comma + 1;
        }
        rows.push_back(std::move(fields));
    }
    return rows;
}

// OD-8: one section with no molecule at confidence >= 0.25 is skipped with a
// warning naming it, and its molecules stay noise in every output; the normal
// section's molecules and cells are those of a run without the noisy section.
// Both a one-chunk section and a cut section are covered.
TEST(ChunkCli, OD8SkippedSectionAmongNormalSectionsOneChunkAndCut) {
    TempDir tmp("od8_skip_section");
    const std::string normal = write_normal_and_noisy_sections(tmp, "normal.csv", true, false);
    const std::string both = write_normal_and_noisy_sections(tmp, "both.csv", true, true);
    const std::string one_chunk = tmp.write("one_chunk.toml", "[sections]\ngap = 50\n");
    const std::string cut = tmp.write("cut.toml",
                                      "[sections]\ngap = 50\n[chunks]\nmolecules = 1500\n");
    const std::string base_opts =
        " -m 5 -s 6 --iters 8 -t 1 --skip-ncv-color --n-clusters 2 -c '";
    for (const std::string& cfg : {one_chunk, cut}) {
        SCOPED_TRACE(cfg);
        const std::string out_both = tmp.file("out_both_" + std::to_string(cfg.size()));
        const auto r = run_cli(tmp, "run '" + both + "'" + base_opts + cfg + "' -o '" + out_both + "'");
        ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
        const std::string log = r.out + r.err;
        EXPECT_NE(log.find("Section 2: skipped; no molecule has a confidence of at least 0.25"),
                  std::string::npos) << log;
        const fs::path o(out_both);
        const auto info = nlohmann::json::parse(read_text_file(o / "run_info.json"));
        ASSERT_TRUE(info.contains("sections")) << info.dump();
        const auto& list = info["sections"]["list"];
        ASSERT_EQ(list.size(), 2u);
        EXPECT_EQ(list[0]["status"], "complete") << list[0].dump();
        EXPECT_GT(list[0]["cells"].get<int>(), 0) << list[0].dump();
        EXPECT_EQ(list[1]["status"].get<std::string>().rfind("skipped:", 0), 0u) << list[1].dump();
        EXPECT_EQ(list[1]["cells"].get<int>(), 0) << list[1].dump();
        EXPECT_EQ(list[1]["molecules"].get<std::int64_t>(), 2000) << list[1].dump();

        const auto rows = parse_csv_rows((o / "segmentation.csv").string());
        ASSERT_FALSE(rows.empty());
        const auto header = rows.front();
        auto col = [&](const std::string& name) -> std::size_t {
            for (std::size_t k = 0; k < header.size(); ++k) if (header[k] == name) return k;
            ADD_FAILURE() << "missing column " << name;
            return 0;
        };
        const std::size_t cell_col = col("cell"), sec_col = col("section"),
                          noise_col = col("is_noise");
        std::int64_t n_normal = 0, n_noisy = 0, normal_assigned = 0, noisy_not_noise = 0;
        for (std::size_t i = 1; i < rows.size(); ++i) {
            const auto& row = rows[i];
            ASSERT_GT(row.size(), noise_col);
            if (row[sec_col] == "1") {
                ++n_normal;
                if (!row[cell_col].empty()) ++normal_assigned;
            } else if (row[sec_col] == "2") {
                ++n_noisy;
                if (!row[cell_col].empty() || row[noise_col] != "true") ++noisy_not_noise;
            }
        }
        EXPECT_EQ(n_normal, 4000);
        EXPECT_EQ(n_noisy, 2000);
        EXPECT_GT(normal_assigned, 0);
        EXPECT_EQ(noisy_not_noise, 0);

        if (cfg == one_chunk) {
            // The normal section equals a run of the normal input alone.
            const std::string out_normal = tmp.file("out_normal_one");
            const auto rn = run_cli(tmp, "run '" + normal + "'" + base_opts + cfg +
                                         "' -o '" + out_normal + "'");
            ASSERT_EQ(rn.exit_code, 0) << rn.out << rn.err;
            const auto single = parse_csv_rows((fs::path(out_normal) / "segmentation.csv").string());
            ASSERT_FALSE(single.empty());
            const auto sh = single.front();
            auto scol = [&](const std::string& name) -> std::size_t {
                for (std::size_t k = 0; k < sh.size(); ++k) if (sh[k] == name) return k;
                ADD_FAILURE() << "missing single column " << name;
                return 0;
            };
            ASSERT_EQ(single.size() - 1, 4000u);
            for (const char* name : {"cell", "gene", "x", "y", "confidence", "cluster",
                                     "is_noise"}) {
                const std::size_t a = scol(name), b = col(name);
                for (std::size_t i = 1; i < single.size(); ++i) {
                    ASSERT_EQ(single[i][a], rows[i][b])
                        << name << " row " << i - 1 << " differs";
                }
            }
            const auto stats = parse_csv_rows((o / "segmentation_cell_stats.csv").string());
            const auto single_stats =
                parse_csv_rows((fs::path(out_normal) / "segmentation_cell_stats.csv").string());
            ASSERT_EQ(stats.front().size(), single_stats.front().size() + 1);
            EXPECT_EQ(stats.front().back(), "section");
            for (std::size_t i = 0; i < single_stats.size(); ++i) {
                for (std::size_t k = 0; k < single_stats.front().size(); ++k) {
                    ASSERT_EQ(stats[i][k], single_stats[i][k])
                        << "cell stats row " << i << " column " << single_stats.front()[k];
                }
            }
        }
    }
}

// OD-8: an input where every section has no molecule at confidence >= 0.25
// stops with a clear input error (exit 1) and writes no outputs, for the
// one-chunk and the cut-section paths.
TEST(ChunkCli, OD8AllNoiseInputStopsWithInputError) {
    TempDir tmp("od8_all_noise");
    const std::string noisy = write_normal_and_noisy_sections(tmp, "noisy.csv", false, true);
    const std::string one_chunk = tmp.write("one_chunk.toml", "[sections]\ngap = 50\n");
    const std::string cut = tmp.write("cut.toml",
                                      "[sections]\ngap = 50\n[chunks]\nmolecules = 500\n");
    for (const std::string& cfg : {one_chunk, cut}) {
        SCOPED_TRACE(cfg);
        const std::string out = tmp.file("out_" + std::to_string(cfg.size()));
        const auto r = run_cli(tmp, "run '" + noisy + "' -m 5 -s 6 --iters 5 -t 1 "
                                     "--skip-ncv-color -c '" + cfg + "' -o '" + out + "'");
        EXPECT_EQ(r.exit_code, 1) << r.out << r.err;
        const std::string text = r.all();
        EXPECT_NE(text.find("Every tissue section has no molecule with a confidence of at "
                            "least 0.25"), std::string::npos) << text;
        EXPECT_NE(text.find("nothing to segment"), std::string::npos) << text;
        EXPECT_FALSE(fs::exists(fs::path(out) / "segmentation.csv"));
    }
}

}
