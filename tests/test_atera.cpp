#include <gtest/gtest.h>
#include "baysor/data_loading/atera.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/platform.h"
#include "baysor/reporting/output.h"
#include <cmath>
#include "test_cov_helpers.h"

#include <filesystem>
#include <fstream>
#include <set>

namespace {
namespace fs = std::filesystem;
const auto kData = fs::path(BAYSOR_TEST_DATA_DIR) / "atera";
using baysor_test::TempDir;

std::vector<baysor::AteraRow> rows(const std::string& name) {
    baysor::AteraReader r((kData / (name + ".zip")).string());
    std::vector<baysor::AteraRow> out;
    r.scan([&](const baysor::AteraRow& row) { out.push_back(row); });
    return out;
}
baysor::RunOptions options(const std::string& name = "none") {
    baysor::RunOptions opts;
    baysor::apply_platform_preset(baysor::detect_platform_bundle(baysor::Platform::Atera,
        (kData / (name + ".zip")).string()), opts);
    opts.molecules.min_molecules_per_gene = 1;
    return opts;
}
}

TEST(Atera, GridOrderEmptyTilesGenesCoordinatesAndPackedCells) {
    const auto r = rows("none");
    ASSERT_EQ(r.size(), 9u);
    const std::vector<std::size_t> genes{0, 0, 1, 2, 4, 1, 1, 4, 4};
    for (std::size_t i = 0; i < r.size(); ++i) {
        EXPECT_EQ(r[i].transcript_id, i); EXPECT_EQ(r[i].gene, genes[i]);
    }
    EXPECT_DOUBLE_EQ(r[0].x, .25); EXPECT_DOUBLE_EQ(r[1].y, 2.5);
    EXPECT_DOUBLE_EQ(r[2].z, 6.75); EXPECT_DOUBLE_EQ(r[5].x, 20.25);
    EXPECT_DOUBLE_EQ(r[1].qv, 19); EXPECT_DOUBLE_EQ(r[4].qv, 0);
    EXPECT_EQ(r[0].cell_id, (1ULL << 53) + 1); EXPECT_EQ(r[1].cell_id, (1ULL << 53) + 2);
    EXPECT_EQ(r[3].cell_id, 0); EXPECT_EQ(r[4].cell_id, UINT64_MAX);
    EXPECT_EQ(r[7].cell_id, (1ULL << 63) + 1);
    EXPECT_TRUE(r[0].overlaps_nucleus);
}

TEST(Atera, Float16SubnormalSignedZeroInfinityAndNan) {
    const auto r = rows("half_special");
    ASSERT_EQ(r.size(), 9u);
    EXPECT_DOUBLE_EQ(r[0].qv, std::ldexp(1.0, -24));
    EXPECT_EQ(r[1].qv, 0); EXPECT_TRUE(std::signbit(r[1].qv));
    EXPECT_TRUE(std::isinf(r[2].qv)); EXPECT_TRUE(std::isnan(r[3].qv));
    EXPECT_DOUBLE_EQ(r[4].qv, -1.5);
}

TEST(Atera, LegacyCoordinatesRoundTripWhileOtherFormatsKeepOldFormatting) {
    auto opts = options();
    auto d = baysor::load_molecules((kData / "none.zip").string(), opts.molecules);
    ASSERT_TRUE(d.source_coordinates_exact);
    d.x[0] = std::nextafter(1.0f, 2.0f);
    TempDir tmp("atera_exact");
    baysor::save_segmented_df(d, std::vector<int>(d.x.size()), d.gene_names, tmp.file("exact.csv"));
    EXPECT_EQ(baysor::read_double_column(tmp.file("exact.csv"), "x")[0], d.x[0]);
    d.source_coordinates_exact = false;
    baysor::save_segmented_df(d, std::vector<int>(d.x.size()), d.gene_names, tmp.file("old.csv"));
    EXPECT_EQ(baysor::read_double_column(tmp.file("old.csv"), "x")[0], 1.0);
}

TEST(Atera, UnsupportedCodecNamesTheArrayAndCodecProblem) {
    try { rows("bad_compressor"); FAIL(); }
    catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("grid/9,1/location"), std::string::npos);
        EXPECT_NE(std::string(e.what()).find("unsupported compressor"), std::string::npos);
    }
}

TEST(Atera, StoredUint64AndMixedIdsNeverMixEvenForEmptyTile) {
    const auto stored = rows("all");
    ASSERT_EQ(stored.size(), 9u);
    EXPECT_EQ(stored[0].transcript_id, UINT64_MAX);
    EXPECT_EQ(stored[4].transcript_id, UINT64_MAX - 4);
    EXPECT_EQ(stored[5].transcript_id, (1ULL << 63) + 100);
    for (const auto* file : {"partial", "missing_empty"}) {
        const auto r = rows(file);
        for (std::size_t i = 0; i < r.size(); ++i) EXPECT_EQ(r[i].transcript_id, i) << file;
    }
}

TEST(Atera, DeltaIdsDecodeWithinEachChunkBeforeFiltering) {
    const std::vector<std::uint64_t> expected{11, UINT64_MAX, 7, 3, 29, 90, (1ULL << 63) + 50, 25, 4};
    const auto plain = rows("raw");
    for (const auto* file : {"delta", "delta_raw", "delta_integer_arrays", "delta_integer_c"}) {
        const auto r = rows(file);
        ASSERT_EQ(r.size(), expected.size()) << file;
        for (std::size_t i = 0; i < r.size(); ++i) {
            EXPECT_EQ(r[i].transcript_id, expected[i]) << file << " row " << i;
            EXPECT_EQ(r[i].gene, plain[i].gene); EXPECT_EQ(r[i].cell_id, plain[i].cell_id);
            EXPECT_EQ(r[i].x, plain[i].x); EXPECT_EQ(r[i].y, plain[i].y); EXPECT_EQ(r[i].z, plain[i].z);
            EXPECT_EQ(r[i].qv, plain[i].qv); EXPECT_EQ(r[i].overlaps_nucleus, plain[i].overlaps_nucleus);
        }
        auto opts = options(file); opts.molecules.min_qv = 20; opts.molecules.min_molecules_per_gene = 2;
        const auto d = baysor::load_molecules((kData / (std::string(file) + ".zip")).string(), opts.molecules, opts.prior);
        EXPECT_EQ(d.source_transcript_id, (std::vector<std::uint64_t>{7, 90, (1ULL << 63) + 50}));
    }
}

TEST(Atera, DeltaAbsoluteHighBitAndNarrowSignedAstype) {
    const std::vector<std::uint64_t> high{UINT64_MAX, (1ULL << 63) + 17, 5, (1ULL << 63) - 1,
        (1ULL << 63) + 7, (1ULL << 63) + 100, 2, 90, 4};
    const std::vector<std::uint64_t> narrow{125, 120, 4, 0, 63, 80, 5, 122, 13};
    for (const auto& test : {std::make_pair("delta_high_first", high), std::make_pair("delta_i1", narrow)}) {
        const auto r = rows(test.first);
        ASSERT_EQ(r.size(), test.second.size());
        for (std::size_t i = 0; i < r.size(); ++i) EXPECT_EQ(r[i].transcript_id, test.second[i]);
    }
}

TEST(Atera, DeltaMissingChunksAreLogicalFillAndPartialIdsAreIgnored) {
    const auto fill = rows("delta_fill");
    ASSERT_EQ(fill.size(), 9u);
    EXPECT_EQ(fill[0].transcript_id, 7); EXPECT_EQ(fill[1].transcript_id, 7); // not a cumsum of fill
    const auto partial = rows("delta_partial");
    for (std::size_t i = 0; i < partial.size(); ++i) EXPECT_EQ(partial[i].transcript_id, i);
}

TEST(Atera, DeltaRejectsOtherFiltersDtypesAndBadEncodedLengths) {
    for (const auto* file : {"bad_delta_dtype", "bad_delta_astype", "bad_delta_endian", "bad_filter_other", "bad_filter_chain", "bad_delta_length"}) {
        try { rows(file); FAIL() << file; }
        catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("Atera:"), std::string::npos) << e.what();
            EXPECT_NE(std::string(e.what()).find("grid/9,1/id"), std::string::npos) << e.what();
        }
    }
}

TEST(Atera, DeltaFixtureFromUnmodifiedPinnedTenXWriter) {
    const auto r = rows("tenx_delta");
    const std::vector<std::uint64_t> ids{40, 7, (1ULL << 63) + 11, 5, UINT64_MAX, 9,
        13, (1ULL << 63) + 99, 2, 101, 88, 17, UINT64_MAX - 1};
    ASSERT_EQ(r.size(), ids.size());
    for (std::size_t i = 0; i < r.size(); ++i) EXPECT_EQ(r[i].transcript_id, ids[i]);
}

class AteraCodecs : public testing::TestWithParam<std::string> {};
TEST_P(AteraCodecs, MultiRowAndColumnChunksBothOrdersPaddedEdges) {
    const auto a = rows(GetParam()), b = rows("raw");
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].transcript_id, b[i].transcript_id);
        EXPECT_EQ(a[i].gene, b[i].gene); EXPECT_EQ(a[i].cell_id, b[i].cell_id);
        EXPECT_EQ(a[i].x, b[i].x); EXPECT_EQ(a[i].y, b[i].y); EXPECT_EQ(a[i].z, b[i].z);
        EXPECT_EQ(a[i].qv, b[i].qv);
    }
}
INSTANTIATE_TEST_SUITE_P(All, AteraCodecs, testing::Values(
    "zstd-0", "zstd-1", "zstd-2", "lz4-0", "lz4-1", "lz4-2", "lz4hc-0", "lz4hc-1", "lz4hc-2",
    "zlib-0", "zlib-1", "zlib-2", "blosclz-0", "blosclz-1", "blosclz-2", "none", "list_names", "duplicate_metadata"));

TEST(Atera, FiltersNeverRenumberAndPriorLabelsNeverLose64BitPrecision) {
    auto opts = options();
    auto load = [&]() { return baysor::load_molecules((kData / "none.zip").string(), opts.molecules, opts.prior); };
    const auto full = load();
    EXPECT_EQ(full.source_transcript_id, (std::vector<std::uint64_t>{0, 1, 2, 4, 5, 6, 7, 8}));
    EXPECT_EQ(full.n_prior_units_input, 4); // zero is assigned, UINT64_MAX is not
    EXPECT_EQ(full.prior_segmentation[0], full.prior_segmentation[2]);
    EXPECT_NE(full.prior_segmentation[0], full.prior_segmentation[1]);
    EXPECT_EQ(full.prior_segmentation[1], full.prior_segmentation[4]);
    EXPECT_EQ(full.prior_segmentation[3], 0);
    opts.molecules.min_qv = 20;
    EXPECT_EQ(load().source_transcript_id, (std::vector<std::uint64_t>{0, 2, 5, 6, 8}));
    opts.molecules.min_molecules_per_gene = 2;
    EXPECT_EQ(load().source_transcript_id, (std::vector<std::uint64_t>{2, 5, 6}));
    opts.molecules.x_min = 20;
    opts.molecules.exclude_genes = "Z";
    const auto crop = load();
    EXPECT_EQ(crop.source_transcript_id, (std::vector<std::uint64_t>{5, 6}));
    opts.molecules.force_2d = true;
    EXPECT_TRUE(load().z.empty());
    opts.prior.min_molecules_per_segment = 2;
    EXPECT_EQ(load().prior_segmentation, (std::vector<int>{0, 0}));
}

TEST(Atera, StoredIdsSurviveFilteringAndNoPrior) {
    auto opts = options("all");
    opts.molecules.x_min = 20; opts.molecules.min_qv = 20;
    opts.prior = {};
    const auto d = baysor::load_molecules((kData / "all.zip").string(), opts.molecules, opts.prior);
    EXPECT_EQ(d.source_transcript_id, (std::vector<std::uint64_t>{(1ULL << 63) + 100, (1ULL << 63) + 101, (1ULL << 63) + 103}));
    EXPECT_TRUE(d.prior_segmentation.empty());
}

TEST(Atera, SummaryScanAndLoadUseTheSameFilters) {
    auto opts = options(); opts.molecules.min_qv = 20; opts.molecules.min_molecules_per_gene = 2;
    const auto p = (kData / "none.zip").string();
    const auto s = baysor::summarize_dataset(p, opts.molecules);
    EXPECT_EQ(s.n_rows, 9); EXPECT_EQ(s.n_molecules, 3); EXPECT_EQ(s.n_genes, 1);
    auto d = baysor::load_molecules(p, opts.molecules);
    EXPECT_EQ(s.n_molecules, d.n_molecules());
}

TEST(Atera, ResolveManifestDirectoryStoreAndNativeLog) {
    TempDir tmp("atera_bundle");
    fs::copy_file(kData / "none.zip", tmp.path / "custom.zip");
    tmp.write("experiment.spatial", R"({"analysis_sw_version":"atera-1.0.0.0","pixel_size":0.2,"z_step_size":3,"explorer_files":{"transcripts_zarr_filepath":"custom.zip"}})");
    for (const auto& p : {tmp.path, tmp.path / "experiment.spatial", tmp.path / "custom.zip"}) {
        const auto preset = baysor::detect_platform_bundle(baysor::Platform::Atera, p.string());
        EXPECT_EQ(fs::path(preset.transcripts_path), tmp.path / "custom.zip");
        EXPECT_EQ(preset.min_qv, -1); EXPECT_EQ(preset.min_molecules_per_cell, 50);
        EXPECT_EQ(preset.min_molecules_per_gene, 10); EXPECT_EQ(preset.prior_segmentation_confidence, .5);
        EXPECT_EQ(preset.coordinate_scale, 1); EXPECT_EQ(preset.z_coordinate_scale, 1);
        EXPECT_NE(baysor::platform_summary(preset).find("Detected 10x Atera"), std::string::npos);
        EXPECT_NE(baysor::platform_explicit_args(preset, true, false).find("no CSV-column equivalent"), std::string::npos);
    }
}

TEST(Atera, MalformedInputsFailClearly) {
    for (const char* name : {"bad_dtype", "bad_shape", "bad_compressor", "bad_separator", "bad_filter",
                            "bad_version", "bad_genes", "bad_units", "bad_grid", "missing_chunk", "bad_blosc", "bad_offsets", "zip_deflate"}) {
        try { rows(name); FAIL() << name; }
        catch (const std::exception& e) { EXPECT_NE(std::string(e.what()).find("Atera:"), std::string::npos) << name << ": " << e.what(); }
    }
    TempDir tmp("atera_truncated");
    fs::copy_file(kData / "all.zip", tmp.path / "truncated.zip");
    fs::resize_file(tmp.path / "truncated.zip", 100);
    EXPECT_THROW(baysor::AteraReader(tmp.file("truncated.zip")), std::runtime_error);
    auto opts = options(); opts.molecules.x_col = "not_a_column";
    EXPECT_THROW(baysor::load_molecules((kData / "none.zip").string(), opts.molecules), std::runtime_error);
    opts = options(); opts.prior.column_name = "not_a_prior";
    EXPECT_THROW(baysor::load_molecules((kData / "none.zip").string(), opts.molecules, opts.prior), std::runtime_error);
}

#if !defined(_WIN32) && defined(BAYSOR_CLI_PATH)
TEST(AteraCli, DryRunLayeringConflictsAndAllCommandsRecognizeFlag) {
    TempDir tmp("atera_cli");
    const auto input = (kData / "none.zip").string();
    auto r = baysor_test::cli::run_cli(tmp, "run --atera '" + input + "' --dry-run --min-molecules-per-gene 1 --min-qv 20 -o '" + tmp.file("out") + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_NE(r.out.find("Detected 10x Atera"), std::string::npos);
    EXPECT_NE(r.out.find("Equivalent explicit arguments: none:"), std::string::npos);
    r = baysor_test::cli::run_cli(tmp, "run --atera '" + input + "' --xenium nowhere");
    EXPECT_NE(r.exit_code, 0); EXPECT_NE((r.out + r.err).find("excludes"), std::string::npos);
    for (const auto* cmd : {"preview", "segfree"}) {
        r = baysor_test::cli::run_cli(tmp, std::string(cmd) + " --atera '" + input + "' extra.csv");
        EXPECT_NE(r.exit_code, 0); EXPECT_NE((r.out + r.err).find("replaces the coordinates"), std::string::npos);
    }
}
#endif
