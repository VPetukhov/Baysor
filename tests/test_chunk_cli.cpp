// Tests of the chunked CLI path (data_loading/chunk_outputs.h and the run
// wiring): a piece forced into one chunk writes the monolith's bytes, and a
// piece cut into several chunks writes one set of outputs whose molecules,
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
#include "test_h5_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;
using baysor_test::lines_of;
using baysor_test::csv_column;
using baysor_test::read_text_file;
using baysor_test::write_field;
using baysor_test::cli::run_cli;
using baysor_test::h5_strings;
namespace fs = std::filesystem;


/// Two tissue blobs far enough apart for two pieces (`[sections] gap = 50`), 4,000
/// molecules each.
std::string write_two_blobs(const TempDir& tmp, const std::string& name) {
    std::mt19937 rng(7);
    std::normal_distribution<double> jitter(0.0, 2.5);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene\n";
    for (int blob = 0; blob < 2; ++blob) {
        for (int cj = 0; cj < 10; ++cj) {
            for (int ci = 0; ci < 10; ++ci) {
                const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
                for (int m = 0; m < 40; ++m) {
                    f << 240.0 * blob + ci * 12.0 + 6.0 + jitter(rng) << ','
                      << cj * 12.0 + 6.0 + jitter(rng) << ",G" << g0 << "\n";
                }
            }
        }
    }
    return tmp.file(name);
}

/// The same field with a numeric transcript id column.
std::string with_transcript_ids(const TempDir& tmp, const std::string& from,
                                const std::string& name) {
    const std::vector<std::string> lines = lines_of(read_text_file(from));
    std::ofstream f(tmp.path / name);
    f << "transcript_id," << lines.front() << "\n";
    for (std::size_t i = 1; i < lines.size(); ++i) f << 1000000 + i << ',' << lines[i] << '\n';
    return tmp.file(name);
}

std::shared_ptr<arrow::Table> read_parquet_table(const std::string& path) {
    auto infile = arrow::io::ReadableFile::Open(path);
    EXPECT_TRUE(infile.ok()) << path;
    auto reader = parquet::arrow::OpenFile(*infile, arrow::default_memory_pool());
    EXPECT_TRUE(reader.ok()) << path;
    std::shared_ptr<arrow::Table> table;
    EXPECT_TRUE((*reader)->ReadTable(&table).ok()) << path;
    return table;
}

TEST(ChunkCli, OneChunkSectionWritesTheMonolithsOutputs) {
    TempDir tmp("chunk_identity");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 11, 400);
    const std::string opts = " -m 5 -s 6 --iters 20 -t 1 --skip-ncv-color";
    const std::string mono = tmp.file("mono");
    const std::string chunk = tmp.file("chunk");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + mono + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + chunk + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    {
        const std::string log = r.out + r.err;
        EXPECT_NE(log.find("); stitch "), std::string::npos) << log;
        EXPECT_NE(log.find(" s, section "), std::string::npos) << log;
        EXPECT_EQ(log.find("matched group(s) hold two cells"), std::string::npos) << log;
        EXPECT_NE(log.find("Output files of 1 section(s) written in"), std::string::npos) << log;
    }
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_polygons_2d.json"}) {
        EXPECT_EQ(read_text_file(fs::path(mono) / file), read_text_file(fs::path(chunk) / file))
            << file;
    }
    // The loom's values (h5dump would be a second binary; compare the names and
    // the matrix data sizes and the cell names).
    hid_t a = H5Fopen((fs::path(mono) / "segmentation_counts.loom").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    hid_t b = H5Fopen((fs::path(chunk) / "segmentation_counts.loom").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    ASSERT_GE(a, 0);
    ASSERT_GE(b, 0);
    EXPECT_EQ(h5_strings(a, "row_attrs/Name"), h5_strings(b, "row_attrs/Name"));
    EXPECT_EQ(h5_strings(a, "col_attrs/Name"), h5_strings(b, "col_attrs/Name"));
    EXPECT_EQ(h5_strings(a, "col_attrs/qc_flags"), h5_strings(b, "col_attrs/qc_flags"));
    // The dense matrices have the same shape and the same values: compare the
    // /matrix datasets as float blobs.
    auto matrix_of = [](hid_t f) {
        hid_t ds = H5Dopen2(f, "matrix", H5P_DEFAULT);
        hid_t space = H5Dget_space(ds);
        std::vector<hsize_t> dims(H5Sget_simple_extent_ndims(space));
        H5Sget_simple_extent_dims(space, dims.data(), nullptr);
        const auto n = static_cast<std::size_t>(H5Sget_simple_extent_npoints(space));
        std::vector<float> values(n);
        H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
        H5Sclose(space);
        H5Dclose(ds);
        return std::make_pair(dims, values);
    };
    EXPECT_EQ(matrix_of(a), matrix_of(b));
    H5Fclose(a);
    H5Fclose(b);
    // run_info.json records the chunks block (the mono run records none).
    const auto info = nlohmann::json::parse(read_text_file(fs::path(chunk) / "run_info.json"));
    ASSERT_TRUE(info.contains("chunks"));
    EXPECT_EQ(info["chunks"]["sections"].size(), 1u);
    EXPECT_EQ(info["chunks"]["sections"][0]["chunks"].size(), 1u);
    // The default scratch directory is removed when it is empty.
    EXPECT_FALSE(fs::exists(fs::path(chunk) / "chunks"));
}

// WRITE-3 / D-15: the molecule table has the same columns in every run: the monolith keeps the
// input's transcript ids, `is_noise` is one boolean format and both styles name the columns alike.
// The cell table and the polygons are the monolith's too (WRITE-18: the schema of a monolith and a
// chunked run of the same input in both styles).
TEST(ChunkCli, OneChunkSectionHasTheMonolithsOutputSchemas) {
    TempDir tmp("chunk_schema");
    const std::string f = with_transcript_ids(tmp, write_field(tmp, "field.csv", 20, 15, 13, 400), "ids.csv");
    const std::string opts = " -m 5 -s 6 --iters 20 -t 1 --skip-ncv-color";
    for (const char* style : {"legacy", "parquet"}) {
        const std::string o = std::string(" --output-style ") + style;
        const std::string mono = tmp.file(std::string("mono_") + style);
        const std::string chunk = tmp.file(std::string("chunk_") + style);
        auto r = run_cli(tmp, "run '" + f + "'" + opts + o + " -o '" + mono + "'");
        ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
        r = run_cli(tmp, "run '" + f + "'" + opts + o + " -o '" + chunk + "'");
        ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
        for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv"}) {
            EXPECT_EQ(read_text_file(fs::path(mono) / file), read_text_file(fs::path(chunk) / file))
                << style << ' ' << file;
        }
        if (std::string(style) == "legacy") continue;
        for (const char* file : {"molecules.parquet", "cells.parquet", "cell_boundaries.parquet"}) {
            const auto a = read_parquet_table((fs::path(mono) / file).string());
            const auto b = read_parquet_table((fs::path(chunk) / file).string());
            ASSERT_NE(a, nullptr) << file;
            ASSERT_NE(b, nullptr) << file;
            EXPECT_TRUE(a->schema()->Equals(*b->schema())) << file;
            EXPECT_TRUE(a->Equals(*b)) << file;
        }
        // D-15: the transcript id is the first column, uint64, in the monolith's table too.
        const auto molecules = read_parquet_table((fs::path(mono) / "molecules.parquet").string());
        ASSERT_NE(molecules, nullptr);
        ASSERT_GT(molecules->num_columns(), 0);
        EXPECT_EQ(molecules->field(0)->name(), "transcript_id");
        EXPECT_TRUE(molecules->field(0)->type()->Equals(*arrow::uint64()));
    }
}

// E-31 / XCUT-1: with coincident molecules one adjacency serves the confidence
// stage and the graph stage, so a one-chunk piece writes the monolith's bytes,
// at several threads and for enough iterations that a drift of the E-step
// shows in the labels.
TEST(ChunkCli, OneChunkSectionWithCoincidentMoleculesWritesTheMonolithsOutputs) {
    TempDir tmp("chunk_identity_dup");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 11, 400, /*coincident_pairs=*/2);
    const std::string opts = " -m 5 -s 6 --iters 60 -t 2 --skip-ncv-color";
    const std::string mono = tmp.file("mono");
    const std::string chunk = tmp.file("chunk");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + mono + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + chunk + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_polygons_2d.json", "segmentation_counts.tsv"}) {
        EXPECT_EQ(read_text_file(fs::path(mono) / file), read_text_file(fs::path(chunk) / file))
            << file;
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

// E-31: a piece that is one chunk fits the MRF on the confidence adjacency,
// the same graph the monolith fits in 3D when molecules share their
// coordinates; the old second adjacency with a different edge count is gone.
TEST(ChunkCli, OneChunkSectionOf3dDataWithCopiedMoleculesRunsAndWritesTheMonolithsOutputs) {
    TempDir tmp("chunk_3d_copies");
    const std::string f = write_field_3d_with_copies(tmp, "field.csv", 5, 1000);
    const std::string opts = " -x x -y y -z z -g gene -m 5 -s 6 --iters 20 -t 1 --skip-ncv-color";
    const std::string mono = tmp.file("mono");
    const std::string chunk = tmp.file("chunk");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + mono + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + chunk + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv"}) {
        EXPECT_EQ(read_text_file(fs::path(mono) / file), read_text_file(fs::path(chunk) / file))
            << file;
    }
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
    for (std::size_t k = 1; k < mol.size(); ++k) {
        std::vector<std::string> fields;
        std::istringstream row(mol[k]);
        std::string field;
        while (std::getline(row, field, ',')) fields.push_back(field);
        ASSERT_GE(fields.size(), 7u) << mol[k];
        if (fields[0] != "0") ++cell_rows[fields[0]];
    }
    // The cell stats: one row per cell, each with the molecules of the table.
    const auto cells = lines_of(read_text_file(o / "segmentation_cell_stats.csv"));
    ASSERT_GT(cells.size(), 1u);
    std::vector<std::string> cell_cols;
    {
        std::istringstream head(cells[0]);
        std::string field;
        while (std::getline(head, field, ',')) cell_cols.push_back(field);
    }
    const auto n_at = static_cast<std::size_t>(
        std::find(cell_cols.begin(), cell_cols.end(), "n_transcripts") - cell_cols.begin());
    ASSERT_LT(n_at, cell_cols.size());
    std::set<std::string> names;
    std::int64_t counted = 0;
    for (std::size_t k = 1; k < cells.size(); ++k) {
        std::vector<std::string> fields;
        std::istringstream row(cells[k]);
        std::string field;
        while (std::getline(row, field, ',')) fields.push_back(field);
        if (!cells[k].empty() && cells[k].back() == ',') fields.emplace_back();
        ASSERT_EQ(fields.size(), cell_cols.size()) << cells[k];
        EXPECT_TRUE(names.insert(fields[0]).second) << fields[0];
        const auto n = static_cast<std::int64_t>(std::stod(fields[n_at]));
        counted += n;
        EXPECT_GT(n, 0) << fields[0] << " has no molecule";  // CHUNKOUT-2
        const auto it = cell_rows.find(fields[0]);
        EXPECT_TRUE(it != cell_rows.end()) << fields[0] << " has " << n << " molecules in the stats";
        if (it != cell_rows.end()) EXPECT_EQ(it->second, n) << fields[0];
    }
    std::int64_t assigned = 0;
    for (const auto& kv : cell_rows) assigned += kv.second;
    // The Loom matrix holds exactly those molecules: the fragment merge
    // writes the sparse matrix through its own API.
    {
        hid_t f = H5Fopen((o / "segmentation_counts.loom").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        ASSERT_GE(f, 0);
        hid_t ds = H5Dopen2(f, "matrix", H5P_DEFAULT);
        hid_t space = H5Dget_space(ds);
        std::vector<hsize_t> dims(H5Sget_simple_extent_ndims(space));
        H5Sget_simple_extent_dims(space, dims.data(), nullptr);
        const auto n = static_cast<std::size_t>(H5Sget_simple_extent_npoints(space));
        std::vector<float> values(n);
        H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
        double sum = 0;
        for (float v : values) sum += v;
        EXPECT_DOUBLE_EQ(sum, static_cast<double>(assigned));
        H5Sclose(space);
        H5Dclose(ds);
        // The expected layer is streamed by the same block-wise merge.
        hid_t layer = H5Dopen2(f, "layers/expected", H5P_DEFAULT);
        ASSERT_GE(layer, 0);
        hid_t layer_space = H5Dget_space(layer);
        std::vector<hsize_t> layer_dims(H5Sget_simple_extent_ndims(layer_space));
        H5Sget_simple_extent_dims(layer_space, layer_dims.data(), nullptr);
        EXPECT_EQ(layer_dims, dims);
        const auto layer_n =
            static_cast<std::size_t>(H5Sget_simple_extent_npoints(layer_space));
        std::vector<float> layer_values(layer_n);
        H5Dread(layer, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, layer_values.data());
        double layer_sum = 0;
        for (float v : layer_values) layer_sum += v;
        EXPECT_GT(layer_sum, 0.0);
        H5Sclose(layer_space);
        H5Dclose(layer);
        H5Fclose(f);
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
    // rewrites the run's shared files from them (no per-piece copy or marker).
    const std::string log = r.out + r.err;
    std::size_t kept_chunks = 0;
    for (std::size_t at = log.find("finished by an earlier run"); at != std::string::npos;
         at = log.find("finished by an earlier run", at + 1)) {
        ++kept_chunks;
    }
    EXPECT_EQ(kept_chunks, chunks.size()) << log;
    EXPECT_NE(log.find("finalised by an earlier run"), std::string::npos) << log;
    EXPECT_NE(log.find("stitched by an earlier run"), std::string::npos) << log;
    EXPECT_FALSE(fs::exists(o / "sections"));
    EXPECT_EQ(read_text_file(o / "segmentation.csv"), molecules);
    EXPECT_EQ(read_text_file(o / "segmentation_cell_stats.csv"), stats);
    // A piece of several chunks writes no chunk cell column: the tables are
    // the run's own.
    EXPECT_EQ(mol[0].find("chunk"), std::string::npos);
}

TEST(ChunkCli, SeveralChunksCarryTheSharedNcvColours) {
    // The default run (NCV on): every chunk projects its core molecules with
    // the piece's model and the merged table carries the colour of every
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
    for (std::size_t k = 1; k < mol.size(); ++k) {
        std::vector<std::string> fields;
        std::istringstream row(mol[k]);
        std::string field;
        while (std::getline(row, field, ',')) fields.push_back(field);
        ASSERT_EQ(fields.size(), 9u) << mol[k];
        const std::string& colour = fields[6];
        ASSERT_EQ(colour.size(), 7u) << mol[k];
        EXPECT_EQ(colour[0], '#') << mol[k];
        EXPECT_EQ(colour.find_first_not_of("0123456789ABCDEFabcdef", 1), std::string::npos)
            << mol[k];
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
        if (line.rfind("0,", 0) != 0) ++assigned;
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
        hid_t h = H5Fopen((p / file).c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        ASSERT_GE(h, 0) << file;
        hid_t shape_ds = H5Dopen2(h, "matrix/shape", H5P_DEFAULT);
        ASSERT_GE(shape_ds, 0) << file;
        std::int64_t shape[2] = {0, 0};
        H5Dread(shape_ds, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, shape);
        EXPECT_EQ(shape[0], 4);
        EXPECT_EQ(shape[1], n_cells);
        H5Dclose(shape_ds);
        H5Fclose(h);
    }
}


TEST(ChunkCli, CountMatricesAreSizedByTheFinalisationMarkers) {
    // The 10x layout needs the piece's non-zero total before its first row is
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
    // The markers' kept cells are the piece's cells (the parquet style writes
    // cells.parquet, so the count is the markers').
    const auto n_cells = n_kept;
    EXPECT_GT(n_cells, 0);
    auto dataset_length = [](hid_t f, const char* name) {
        hid_t ds = H5Dopen2(f, name, H5P_DEFAULT);
        EXPECT_GE(ds, 0) << name;
        hid_t space = H5Dget_space(ds);
        const auto n = static_cast<std::int64_t>(H5Sget_simple_extent_npoints(space));
        H5Sclose(space);
        H5Dclose(ds);
        return n;
    };
    hid_t h = H5Fopen((fs::path(out) / "feature_matrix.h5").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    ASSERT_GE(h, 0);
    EXPECT_EQ(dataset_length(h, "matrix/data"), counts);
    EXPECT_EQ(dataset_length(h, "matrix/indptr"), static_cast<std::int64_t>(n_cells) + 1);
    H5Fclose(h);
    hid_t e = H5Fopen((fs::path(out) / "feature_matrix_expected.h5").c_str(), H5F_ACC_RDONLY,
                      H5P_DEFAULT);
    ASSERT_GE(e, 0);
    EXPECT_EQ(dataset_length(e, "matrix/data"), expected);
    H5Fclose(e);
}

TEST(ChunkCli, SplitChunkedParquetMergesThePolygons) {
    // CHUNKOUT-1: the polygon fragments of a chunked piece carried a `component` column that the
    // piece merge of a split run refused, so the run ended with exit code 3 and no top-level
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
    const auto top = read_parquet_table((o / "cell_boundaries.parquet").string());
    ASSERT_TRUE(top);
    std::set<std::int32_t> sections;
    const auto section = top->GetColumnByName("section");
    ASSERT_TRUE(section);
    for (const auto& chunk : section->chunks()) {
        const auto& values = static_cast<const arrow::Int32Array&>(*chunk);
        for (std::int64_t i = 0; i < values.length(); ++i) sections.insert(values.Value(i));
    }
    EXPECT_EQ(sections, (std::set<std::int32_t>{1, 2}));
    // The cells and polygons of the two pieces are written straight into the
    // run's files: no per-piece directories, one polygon per cell.
    const auto cells = read_parquet_table((o / "cells.parquet").string());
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
    EXPECT_FALSE(fs::exists(o / "sections"));
    // Cell ids are the merged numbering: cell_1 .. cell_<cells>.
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
        EXPECT_EQ(cell_names.count("cell_" + std::to_string(i + 1)), 1u)
            << "missing merged cell_" << (i + 1);
    }
    // The merged molecule table has both pieces and only existing cells.
    const auto molecules = read_parquet_table((o / "molecules.parquet").string());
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
            if (cell != "0") EXPECT_EQ(cell_names.count(cell), 1u) << cell;
        }
    }
    // The 10x HDF5 count matrix carries the same merged cell names and shape.
    const auto h5_matrix = [&](const char* file) {
        const auto h = baysor_test::h5_open((o / file).string());
        EXPECT_GE(h.id, 0) << file;
        const auto barcodes = h5_strings(h, "matrix/barcodes");
        EXPECT_EQ(barcodes.size(), cell_names.size()) << file;
        for (std::size_t i = 0; i < barcodes.size(); ++i) {
            EXPECT_EQ(barcodes[i], "cell_" + std::to_string(i + 1)) << file;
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

TEST(ChunkCli, ThreeDChunksShareTheZLayersOfTheMonolith) {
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

TEST(ChunkCli, AFailedPolygonStageOfAChunkedSectionEndsWithExitCode3) {
    // CHUNKOUT-7: the polygons of a multi-chunk piece were not an optional stage, so a failure
    // ended the run with exit code 1 after every chunk had been segmented.
    TempDir tmp("chunk_fail_polygons");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 16, 400);
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 12 -t 1 --skip-ncv-color "
                                "--n-clusters 2 -c '" + cfg + "' -o '" + out + "'",
                           "BAYSOR_TEST=fail_at=polygons");
    ASSERT_EQ(r.exit_code, 3) << r.out << r.err;
    const fs::path o(out);
    EXPECT_TRUE(fs::exists(o / "segmentation.csv"));
    EXPECT_TRUE(fs::exists(o / "segmentation_cell_stats.csv"));
    EXPECT_TRUE(fs::exists(o / "segmentation_counts.loom"));
    EXPECT_FALSE(fs::exists(o / "segmentation_polygons_2d.json"));
    EXPECT_NE((r.out + r.err).find("The polygon files are not written"), std::string::npos);
}

TEST(ChunkCli, TheCountMatrixIsTheLastOutputOfAChunkedSection) {
    // CHUNKOUT-6: the count matrix of a chunked piece was written before the molecule table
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

/// Two tissue pieces whose prior cells differ in size (12 and 24 µm apart), `prior` = the cell.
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

std::string toml_value(const std::string& text, const std::string& key) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(key + " = ", 0) == 0) return line.substr(key.size() + 3);
    }
    return "";
}

TEST(ChunkCli, EveryChunkedSectionHasItsOwnScaleFromItsPriorCells) {
    // MAIN-1: the pieces after the first got the first piece's scale (and the default
    // scale_std); MAIN-8: the parameter dumps of the pieces did not state the effective values.
    TempDir tmp("chunk_section_scales");
    const std::string f = write_two_prior_blobs(tmp, "two.csv");
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("cfg3000.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 3000\n");
    const auto r = run_cli(tmp, "run '" + f + "' :prior -m 5 --iters 8 -t 1 --n-clusters 2 "
                                "-c '" + cfg + "' --ncv-method no "
                                "--unassigned-prior-label 0 -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    EXPECT_FALSE(fs::exists(o / "sections"));
    // The chunk line logs the effective scale and scale_std of every piece.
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
    // OUT3-1: every piece with molecules has its plan line, including the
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
    EXPECT_EQ((r.out + r.err).find("memory after"), std::string::npos);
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
    // A9: a single piece above the chunk cap with Leiden or Louvain clustering
    // runs whole as one chunk with the multi-piece rule's warning (one code
    // path for both), and writes the same data as the default one-chunk run.
    TempDir tmp("chunk_graph_one_chunk_single");
    const std::string f = write_field(tmp, "field.csv", 20, 15, 22, 400);
    const std::string ref = tmp.file("ref");
    const std::string cfg = tmp.write("molecules2000.toml", "[chunks]\nmolecules = 2000\n");
    auto rr = run_cli(tmp, "run '" + f + "' -m 5 -s 4 --iters 6 -t 1 --skip-ncv-color "
                               "--cluster-method none -o '" + ref + "'");
    ASSERT_EQ(rr.exit_code, 0) << rr.out << rr.err;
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
        EXPECT_EQ(log.find("It falls back to segmenting"), std::string::npos) << method << log;
        EXPECT_TRUE(fs::exists(fs::path(out) / "segmentation.csv"));
        const auto info = nlohmann::json::parse(read_text_file(fs::path(out) / "run_info.json"));
        ASSERT_TRUE(info.contains("chunks"));
        EXPECT_EQ(info["chunks"]["n_chunks"], 1);
        EXPECT_EQ(info["chunks"]["sections"].size(), 1u);
        EXPECT_EQ(info["chunks"]["sections"][0]["chunks"].size(), 1u);
        EXPECT_FALSE(fs::exists(fs::path(out) / "chunks"));
    }
    // The graph-clustering one-chunk run has the same shape of outputs and cells
    // as the other one-chunk run (labels differ, the data files exist).
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_polygons_2d.json", "segmentation_counts.loom"}) {
        EXPECT_TRUE(fs::exists(fs::path(ref) / file)) << file;
    }
}

// D1: a one-chunk piece accepts Leiden and Louvain and writes the monolith's
// data outputs (the graph clustering runs on the loaded chunk and its NCV
// basis is shared with the colours, as in the monolith).
TEST(ChunkCli, OneChunkSectionWithGraphClusteringWritesTheMonolithsOutputs) {
    TempDir tmp("chunk_identity_graph_clustering");
    const std::string f = write_field(tmp, "field.csv", 8, 6, 31, 120);
    for (const char* method : {"leiden", "louvain"}) {
        const std::string opts = " -m 5 -s 6 --iters 8 -t 1 --cluster-basis-sample-size 200 "
                                 "--n-clusters 3 --cluster-method " + std::string(method);
        const std::string mono = tmp.file(std::string("mono_") + method);
        const std::string chunk = tmp.file(std::string("chunk_") + method);
        auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + mono + "'");
        ASSERT_EQ(r.exit_code, 0) << method << r.out << r.err;
        r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + chunk + "'");
        ASSERT_EQ(r.exit_code, 0) << method << r.out << r.err;
        EXPECT_EQ((r.out + r.err).find("It falls back to segmenting"), std::string::npos)
            << method;
        for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv",
                                 "segmentation_polygons_2d.json", "segmentation_counts.tsv"}) {
            EXPECT_EQ(read_text_file(fs::path(mono) / file),
                      read_text_file(fs::path(chunk) / file)) << method << ' ' << file;
        }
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

// D1: a one-chunk piece accepts an image label mask and a boundary table and
// writes the monolith's data outputs; the image scale comes from the mask
// areas exactly as in the monolith (no --scale here).
TEST(ChunkCli, OneChunkSectionWithImageOrBoundaryPriorWritesTheMonolithsOutputs) {
    TempDir tmp("chunk_identity_file_prior");
    const PriorFixture fixture = write_prior_fixture(tmp);
    for (const char* kind : {"image", "boundary"}) {
        const std::string prior = std::string(kind) == "image" ? fixture.mask : fixture.boundaries;
        const std::string opts = " -m 5 --iters 8 -t 1 --skip-ncv-color";
        const std::string mono = tmp.file(std::string("mono_") + kind);
        const std::string chunk = tmp.file(std::string("chunk_") + kind);
        auto r = run_cli(tmp, "run '" + fixture.csv + "' '" + prior + "'" + opts +
                              " -o '" + mono + "'");
        ASSERT_EQ(r.exit_code, 0) << kind << r.out << r.err;
        r = run_cli(tmp, "run '" + fixture.csv + "' '" + prior + "'" + opts +
                              " -o '" + chunk + "'");
        ASSERT_EQ(r.exit_code, 0) << kind << r.out << r.err;
        EXPECT_EQ((r.out + r.err).find("It falls back to segmenting"), std::string::npos)
            << kind;
        for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv",
                                 "segmentation_polygons_2d.json", "segmentation_counts.tsv"}) {
            EXPECT_EQ(read_text_file(fs::path(mono) / file),
                      read_text_file(fs::path(chunk) / file)) << kind << ' ' << file;
        }
        // The same estimated scale in both run modes (image areas / centroids).
        const std::string mono_dump = read_text_file(fs::path(mono) / "segmentation_params.dump.toml");
        const std::string chunk_dump = read_text_file(fs::path(chunk) / "segmentation_params.dump.toml");
        EXPECT_EQ(toml_value(mono_dump, "scale"), toml_value(chunk_dump, "scale")) << kind;
        EXPECT_EQ(toml_value(mono_dump, "scale_std"), toml_value(chunk_dump, "scale_std")) << kind;
    }
}

// Every run prints the chunk plan of the one path; the old monolith-estimate
// routing line and text are gone for a single piece, whatever the limit.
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
        EXPECT_EQ(r.all().find("Section 1 runs as one chunk: its monolith estimate"),
                  std::string::npos) << limit << r.all();
        EXPECT_EQ(r.all().find("is above --memory-limit"), std::string::npos) << limit << r.all();
    }
}

// mem3d: the same chunk-plan dry run for a 3D piece: a single piece is one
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
        EXPECT_EQ(r.all().find("Section 1 runs as one chunk: its monolith estimate"),
                  std::string::npos) << limit << r.all();
        const std::regex peak_re(R"(\n\s*1\s+1\s+48,000\s+0\s+[\d,]+\s+(\d+) MiB)");
        std::smatch m;
        const std::string text = r.all();
        ASSERT_TRUE(std::regex_search(text, m, peak_re)) << text;
        EXPECT_GT(std::stoi(m[1].str()), 0) << text;
        // The run peak is the one model's maximum over the chunk and the
        // piece-wide stages (here the graph-clustering stage).
        EXPECT_NE(text.find("Predicted peak RSS"), std::string::npos) << text;
        EXPECT_NE(text.find("(binding stage: graph clustering)"), std::string::npos) << text;
    }
}

/// Two 3D tissue blobs far enough apart for two pieces, with 25 distinct z
/// values so the 3D polygons use the layer breaks.
std::string write_two_blobs_3d(const TempDir& tmp, const std::string& name) {
    std::mt19937 rng(13);
    std::normal_distribution<double> jitter(0.0, 2.5);
    std::uniform_int_distribution<int> z_index(0, 24);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,z,gene\n";
    for (int blob = 0; blob < 2; ++blob) {
        const double x0 = 240.0 * blob;
        for (int cj = 0; cj < 5; ++cj) {
            for (int ci = 0; ci < 5; ++ci) {
                const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
                for (int m = 0; m < 40; ++m) {
                    f << x0 + ci * 12.0 + 6.0 + jitter(rng) << ','
                      << cj * 12.0 + 6.0 + jitter(rng) << ','
                      << 0.5 * static_cast<double>(z_index(rng)) << ",G" << g0 << "\n";
                }
            }
        }
    }
    return tmp.file(name);
}

// D3 (PIECES-OD-1): an interrupted multi-piece chunked run resumes at every
// named point (the store pass, a piece's fit, the stitch, the finalisation of
// the second piece) and writes the bytes of an uninterrupted run. The shared
// output files are written once for the whole run, so resume reuses the kept
// chunk fragments and rewrites them.
TEST(ChunkCli, ResumeOfInterruptedMultiSectionChunkedRunsGivesTheUninterruptedBytes) {
    TempDir tmp("chunk_multi_resume_points");
    const std::string f = write_two_blobs(tmp, "two.csv");
    const std::string cfg = tmp.write("cfg600.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 600\n");
    const std::string opts =
        " -m 5 -s 4 --iters 8 -t 1 --n-clusters 2 -c '" + cfg + "' "
        "--ncv-method no --count-matrix-format tsv";
    const std::string ref_out = tmp.file("ref_out");
    const std::string ref_scratch = tmp.file("ref_scratch");
    const auto make_run = [&](const std::string& out, const std::string& scratch,
                              const std::string& extra) -> std::string {
        return "run '" + f + "'" + opts + " --chunk-scratch '" + scratch +
               "' --keep-scratch " + extra + " -o '" + out + "'";
    };
    auto r = run_cli(tmp, make_run(ref_out, ref_scratch, ""));
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path ro(ref_out);
    const auto info = nlohmann::json::parse(read_text_file(ro / "run_info.json"));
    ASSERT_TRUE(info.contains("chunks"));
    const auto& chunk_sections = info["chunks"]["sections"];
    ASSERT_EQ(chunk_sections.size(), 2u);
    std::vector<int> section2_chunks;
    for (const auto& section : chunk_sections) {
        if (section["id"].get<int>() != 2) continue;
        for (const auto& chunk : section["chunks"]) section2_chunks.push_back(chunk["id"].get<int>());
    }
    ASSERT_GE(section2_chunks.size(), 2u) << info["chunks"].dump();
    const std::vector<std::string> points = {
        "store", "fit:1", "fit:2", "stitch:1", "stitch:2",
        "finalize:" + std::to_string(section2_chunks.front()),
        "finalize:" + std::to_string(section2_chunks.back()),
    };
    const std::vector<std::string> files = {
        "segmentation.csv", "segmentation_cell_stats.csv", "segmentation_polygons_2d.json",
        "segmentation_counts.tsv", "segmentation_counts_expected.tsv",
    };
    for (const std::string& point : points) {
        std::string tag = point;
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
            EXPECT_EQ(read_text_file(fs::path(out) / file), read_text_file(ro / file))
                << point << ' ' << file;
        }
        EXPECT_FALSE(fs::exists(fs::path(out) / "sections")) << point;
    }
}

// D3: a 3D multi-piece chunked run writes the merged 3D polygons and tables
// with contiguous cell numbering and the pieces' component values.
TEST(ChunkCli, ThreeDimensionalMultiSectionChunkedRunReadsBackMergedCells) {
    TempDir tmp("chunk_3d_sections");
    const std::string f = write_two_blobs_3d(tmp, "two3d.csv");
    const std::string out = tmp.file("out");
    const std::string cfg = tmp.write("cfg800.toml", "[sections]\ngap = 50\n[chunks]\nmolecules = 800\n");
    const auto r = run_cli(tmp, "run '" + f + "' -z z -m 5 -s 4 --iters 10 -t 1 "
                                "--skip-ncv-color --n-clusters 2 "
                                "-c '" + cfg + "' --ncv-method no -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path o(out);
    EXPECT_FALSE(fs::exists(o / "sections"));
    const auto mol = lines_of(read_text_file(o / "segmentation.csv"));
    ASSERT_GT(mol.size(), 1u);
    EXPECT_NE(mol[0].find(",z,"), std::string::npos) << mol[0];
    EXPECT_NE(mol[0].find(",section,is_noise"), std::string::npos) << mol[0];
    EXPECT_EQ(mol.size() - 1, lines_of(read_text_file(f)).size() - 1);
    const auto cells = lines_of(read_text_file(o / "segmentation_cell_stats.csv"));
    ASSERT_GT(cells.size(), 1u);
    std::vector<std::string> cell_names;
    std::set<int> sections;
    for (std::size_t k = 1; k < cells.size(); ++k) {
        std::vector<std::string> fields;
        std::istringstream row(cells[k]);
        std::string field;
        while (std::getline(row, field, ',')) fields.push_back(field);
        if (!cells[k].empty() && cells[k].back() == ',') fields.emplace_back();
        ASSERT_FALSE(fields.empty());
        cell_names.push_back(fields.front());
        EXPECT_EQ(fields.front(), "cell_" + std::to_string(k)) << cells[k];
        ASSERT_FALSE(fields.back().empty());
        sections.insert(std::stoi(fields.back()));
    }
    EXPECT_EQ(sections, (std::set<int>{1, 2}));
    const std::set<std::string> names(cell_names.begin(), cell_names.end());
    const auto stack =
        nlohmann::json::parse(read_text_file(o / "segmentation_polygons_3d.json"));
    ASSERT_TRUE(stack.is_object());
    EXPECT_GT(stack.size(), 1u);
    // Every piece shares one set of z layers across its chunks: at most
    // max_z_slices layers per piece (the old per-chunk bisection gave one set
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
// Surviving polygon/Parquet merge helpers and multi-piece runs through the
// chunk store (moved from the removed split-run tests).
// ---------------------------------------------------------------------------

TEST(ChunkPolygonMerge, CellNamesAndGeneUnion) {
    EXPECT_EQ(offset_cell_name("cell_7", 100), "cell_107");
    EXPECT_EQ(offset_cell_name("cell_7", 0), "cell_7");
    EXPECT_EQ(offset_cell_name("0", 100), "0");
    EXPECT_EQ(offset_cell_name("", 100), "");
    EXPECT_THROW(offset_cell_name("cell_x", 1), std::runtime_error);
    EXPECT_THROW(offset_cell_name("C1", 1), std::runtime_error);
    EXPECT_EQ(union_gene_names({{"B", "D"}, {"A", "B", "C"}, {}}),
              (std::vector<std::string>{"A", "B", "C", "D"}));
}

TEST(ChunkPolygonMerge, ParquetTables) {
    TempDir tmp("merge_parquet");
    MoleculeData d;
    d.x = {1, 2, 3};
    d.y = {4, 5, 6};
    d.gene = {1, 2, 1};
    d.gene_names = {"A", "B"};
    d.confidence = {0.5, 0.6, 0.7};
    const std::vector<double> ac = {0.9, 0.8, 0.7};
    save_molecule_table(d, {1, 0, 2}, d.gene_names, OutputStyle::Parquet,
                        tmp.file("a.parquet"), nullptr, &ac);
    save_molecule_table(d, {2, 2, 0}, d.gene_names, OutputStyle::Parquet, tmp.file("b.parquet"));
    const auto out = tmp.file("m.parquet");
    EXPECT_EQ(merge_parquet_tables({{tmp.file("a.parquet"), 1, 0}, {tmp.file("b.parquet"), 2, 5}}, out), 6);
    const auto cols = peek_table_columns(out);
    std::vector<std::string> names;
    for (const auto& c : cols) names.push_back(c.name);
    EXPECT_EQ(names, (std::vector<std::string>{"cell", "gene", "x", "y", "confidence",
                                               "assignment_confidence", "section", "is_noise"}));
    EXPECT_EQ(baysor_test::read_string_column(out, "cell"),
              (std::vector<std::string>{"cell_1", "0", "cell_2", "cell_7", "cell_7", "0"}));
    EXPECT_EQ(baysor_test::read_double_column(out, "section"),
              (std::vector<double>{1, 1, 1, 2, 2, 2}));
    EXPECT_EQ(baysor_test::read_double_column(out, "x"), (std::vector<double>{1, 2, 3, 1, 2, 3}));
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
                ? g["cell"].get<std::string>() : "cell_" + std::to_string(g["cell"].get<int>());
            out.emplace_back(cell, g["coordinates"][0][0][0].get<double>());
        }
    }
    return out;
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
        EXPECT_EQ(polygon_cells(merged), (Cells{{"cell_1", 0.0}, {"cell_5", 10.0}})) << format;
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
    EXPECT_EQ(polygon_cells(merged["1.5"]), (Cells{{"cell_1", 0.0}}));
    EXPECT_EQ(polygon_cells(merged["2.5"]), (Cells{{"cell_1", 0.0}, {"cell_3", 5.0}}));
    EXPECT_EQ(polygon_cells(merged["3.5"]), (Cells{{"cell_3", 5.0}}));
    EXPECT_EQ(merged["2.5"]["type"], "FeatureCollection");
    EXPECT_FALSE(fs::exists(tmp.file("m3.json.layer0.tmp")));
}

/// Two square pieces 400 um apart with spatially structured genes.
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
    EXPECT_FALSE(fs::exists(o / "sections"));
    const SectionMap map = baysor_test::section_map_from_json(read_text_file(o / "sections.json"));
    ASSERT_EQ(map.n_sections, 2);

    // The merged table has both pieces, the component column and unique cells.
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
        if (mol_cell[k] != "0") {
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
    // The union gene list of both pieces (piece 1 has G0..G5, piece 2 G2..G7).
    {
        hid_t h = H5Fopen((o / "segmentation_counts.loom").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        ASSERT_GE(h, 0);
        EXPECT_EQ(h5_strings(h, "row_attrs/Name"),
                  (std::vector<std::string>{"G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7"}));
        H5Fclose(h);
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

    // --no-independent-sections: no piece detection, the whole dataset is one piece
    // planned by --memory-limit like any other, no components files and
    // run_info.json as for one piece (no components list).
    const std::string single = tmp.file("single");
    r = run_cli(tmp, "run '" + f + "'" + opts + " --no-independent-sections -o '" + single + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_FALSE(fs::exists(fs::path(single) / "sections"));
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
    // Above the cap the same one piece is cut by the plan.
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

    // A [chunks] molecules above both pieces runs each piece as one chunk
    // without cutting, and writes the same merged files.
    const std::string one_chunk_each = tmp.file("one_chunk_each");
    const std::string molecules_large = tmp.write("molecules_large.toml",
                                                  "[chunks]\nmolecules = 100000\n");
    r = run_cli(tmp, "run '" + f + "'" + opts + " -c '" + molecules_large +
                       "' -o '" + one_chunk_each + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const fs::path nc(one_chunk_each);
    EXPECT_FALSE(fs::exists(nc / "sections"));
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

/// The two pieces of write_two_pieces_split with a prior column: cells on the
/// 12 um lattice in piece 1, label 0 for every molecule of piece 2.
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

TEST(ChunkCli, SectionThatFailsADatasetCheckIsReportedAndTheOthersAreMerged) {
    TempDir tmp("chunk_cli_failed_section");
    const std::string f = write_two_sections_prior_in_one_split(tmp, "m.csv");
    const std::string args = " :cell -m 10 -s 6 --iters 10 -t 1 --skip-ncv-color --unassigned-prior-label 0";
    const std::string out = tmp.file("out");
    auto r = run_cli(tmp, "run '" + f + "'" + args + " -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 3) << r.out << r.err;
    const fs::path o(out);
    EXPECT_FALSE(fs::exists(o / "sections"));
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
    // retries the failed piece, which fails again.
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
    EXPECT_FALSE(fs::exists(o / "sections"));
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
    EXPECT_FALSE(fs::exists(o / "sections"));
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
    EXPECT_NE(header.find("cell_1"), std::string::npos) << header;
    EXPECT_TRUE(fs::exists(fs::path(tsv) / "segmentation_counts_expected.tsv"));
    EXPECT_FALSE(fs::exists(fs::path(tsv) / "segmentation_polygons_2d.json"));

    // --dry-run of a multi-piece dataset prints the plan of the path that runs.
    r = run_cli(tmp, "run '" + f + "'" + opts + " --dry-run");
    ASSERT_EQ(r.exit_code, 0) << r.err;
    EXPECT_NE(r.out.find("Chunk plan (dry run"), std::string::npos) << r.out;
    EXPECT_EQ(r.out.find("segments them one at a time"), std::string::npos) << r.out;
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
        EXPECT_FALSE(fs::exists(fs::path(out) / "sections"));
        const auto info = nlohmann::json::parse(read_text_file(fs::path(out) / "run_info.json"));
        ASSERT_TRUE(info.contains("chunks"));
        EXPECT_EQ(info["chunks"]["sections"].size(), 2u);
        for (const auto& c : info["chunks"]["sections"]) EXPECT_EQ(c["chunks"].size(), 1u);
    }
}


// P6: a prior-estimated scale whose standard deviation is 0 sets scale_std to
// "0.000000" on the chunk line as in the monolith (xen-fixture is the identity
// case; this fixture makes the std exactly 0).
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
    const std::string mono = tmp.file("mono");
    const std::string chunk = tmp.file("chunk");
    auto r = run_cli(tmp, "run '" + csv + "' :prior --unassigned-prior-label 0" + opts +
                               " -o '" + mono + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, "run '" + csv + "' :prior --unassigned-prior-label 0" + opts +
                          " -o '" + chunk + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string mono_dump = read_text_file(fs::path(mono) / "segmentation_params.dump.toml");
    const std::string chunk_dump = read_text_file(fs::path(chunk) / "segmentation_params.dump.toml");
    EXPECT_EQ(toml_value(mono_dump, "scale"), toml_value(chunk_dump, "scale"));
    EXPECT_EQ(toml_value(mono_dump, "scale_std"), "\"0.000000\"");
    EXPECT_EQ(toml_value(chunk_dump, "scale_std"), "\"0.000000\"");
    EXPECT_NE((r.out + r.err).find("Using scale=5.00, scale_std=0.000000"), std::string::npos)
        << r.all();
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_polygons_2d.json"}) {
        EXPECT_EQ(read_text_file(fs::path(mono) / file), read_text_file(fs::path(chunk) / file))
            << file;
    }
}

// O3/O4: a single one-chunk piece writes the monolith's sections.json and
// sections.png: no chunk layer, chunk id or plan notes.
TEST(ChunkCli, OneChunkSectionsHaveNoChunkLayer) {
    TempDir tmp("chunk_sections_one");
    const std::string f = write_field(tmp, "field.csv", 10, 8, 12, 120);
    const std::string opts = " -m 5 -s 5 --iters 5 -t 1 --skip-ncv-color";
    const std::string mono = tmp.file("mono");
    const std::string chunk = tmp.file("chunk");
    auto r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + mono + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = run_cli(tmp, "run '" + f + "'" + opts + " -o '" + chunk + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string json = read_text_file(fs::path(chunk) / "sections.json");
    EXPECT_EQ(json.find("\"chunks\""), std::string::npos) << json;
    EXPECT_EQ(json, read_text_file(fs::path(mono) / "sections.json"));
    EXPECT_EQ(read_text_file(fs::path(chunk) / "sections.png"),
              read_text_file(fs::path(mono) / "sections.png"));
}

// O11: the NCV stage of a one-chunk piece is optional like the monolith's: a
// failure is logged with the monolith's wording, the molecule table loses the
// ncv_color column and the run exits with code 3.
TEST(ChunkCli, AFailedNcvStageOfAOneChunkSectionEndsWithExitCode3) {
    TempDir tmp("chunk_fail_ncv");
    const std::string f = write_field(tmp, "field.csv", 10, 8, 14, 100);
    struct Failure {
        const char* point;
        const char* message;
    };
    const Failure failures[] = {
        {"ncv", "Error during neighborhood composition colors: simulated failure"},
        {"ncv:oom", "Out of memory during neighborhood composition colors."},
    };
    int i = 0;
    for (const auto& failure : failures) {
        SCOPED_TRACE(failure.point);
        const std::string out = tmp.file("out_" + std::to_string(i++));
        const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --iters 8 -t 1"
                                    " -o '" + out + "'",
                               std::string("BAYSOR_TEST=fail_at=") + failure.point);
        ASSERT_EQ(r.exit_code, 3) << r.out << r.err;
        EXPECT_NE((r.out + r.err).find(failure.message), std::string::npos) << r.all();
        EXPECT_NE((r.out + r.err).find("The molecule table is written without the ncv_color "
                                      "column; --ncv-method no skips this step."),
                  std::string::npos) << r.all();
        for (const char* core : {"segmentation.csv", "segmentation_cell_stats.csv",
                                 "segmentation_counts.loom"}) {
            EXPECT_TRUE(fs::exists(fs::path(out) / core)) << core;
        }
        const std::string header = read_text_file(fs::path(out) / "segmentation.csv").substr(0, 300);
        EXPECT_EQ(header.find("ncv_color"), std::string::npos) << header;
        EXPECT_TRUE(fs::exists(fs::path(out) / "chunks"));
    }
}

// O11: the polygon stage failure of a one-chunk piece has the monolith's
// message, exit code 3 and keeps the other outputs.
TEST(ChunkCli, AFailedPolygonStageOfAOneChunkSectionEndsWithExitCode3) {
    TempDir tmp("chunk_fail_polygons_one");
    const std::string f = write_field(tmp, "field.csv", 10, 8, 16, 100);
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --iters 8 -t 1"
                                " --skip-ncv-color -o '" + out + "'",
                           "BAYSOR_TEST=fail_at=polygons");
    ASSERT_EQ(r.exit_code, 3) << r.out << r.err;
    const std::string log = r.out + r.err;
    EXPECT_NE(log.find("Error during cell polygons: simulated failure"), std::string::npos) << log;
    EXPECT_NE(log.find("The polygon files are not written."), std::string::npos) << log;
    EXPECT_TRUE(fs::exists(fs::path(out) / "segmentation.csv"));
    EXPECT_FALSE(fs::exists(fs::path(out) / "segmentation_polygons_2d.json"));
    EXPECT_TRUE(fs::exists(fs::path(out) / "chunks"));
}

}
