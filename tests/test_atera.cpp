// Reading Atera zarr v2 archives from the fixtures in tests/data/atera
// (written by generate.py; the formats and edge cases of every archive are
// listed in its README.md).

#include <gtest/gtest.h>

#include "baysor/data_loading/atera.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/platform.h"
#include "baysor/reporting/output.h"
#include "test_cov_helpers.h"
#include "test_prior_helpers.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <utility>
#include <vector>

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

std::vector<std::uint64_t> ids(const std::vector<baysor::AteraRow>& rows) {
    std::vector<std::uint64_t> out;
    for (const auto& row : rows) out.push_back(row.transcript_id);
    return out;
}

/// Every field of two row lists is equal; `with_ids = false` leaves the
/// transcript ids to the caller (the delta fixtures check them separately).
void expect_same_rows(const std::vector<baysor::AteraRow>& a,
                      const std::vector<baysor::AteraRow>& b, bool with_ids = true) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (with_ids) EXPECT_EQ(a[i].transcript_id, b[i].transcript_id) << i;
        EXPECT_EQ(a[i].gene, b[i].gene) << i;
        EXPECT_EQ(a[i].cell_id, b[i].cell_id) << i;
        EXPECT_EQ(a[i].x, b[i].x) << i;
        EXPECT_EQ(a[i].y, b[i].y) << i;
        EXPECT_EQ(a[i].z, b[i].z) << i;
        EXPECT_EQ(a[i].qv, b[i].qv) << i;
    }
}

baysor::RunOptions options(const std::string& name = "none") {
    baysor::RunOptions opts;
    baysor::apply_platform_preset(
        baysor::detect_platform_bundle(baysor::Platform::Atera, (kData / (name + ".zip")).string()),
        opts);
    opts.molecules.min_molecules_per_gene = 1;
    return opts;
}

baysor::MoleculeData load(const std::string& name, const baysor::RunOptions& opts) {
    if (opts.prior.type == baysor::PriorInputType::None)
        return baysor::load_molecules((kData / (name + ".zip")).string(), opts.molecules);
    return baysor_test::load_with_prior((kData / (name + ".zip")).string(), opts.molecules, opts.prior);
}

}  // namespace

TEST(Atera, GridOrderEmptyTileGenesCoordinatesPackedCells) {
    const auto r = rows("none");
    ASSERT_EQ(r.size(), 9u);
    const std::vector<std::size_t> genes{0, 0, 1, 2, 4, 1, 1, 4, 4};
    for (std::size_t i = 0; i < r.size(); ++i) {
        EXPECT_EQ(r[i].transcript_id, i);
        EXPECT_EQ(r[i].gene, genes[i]);
    }
    EXPECT_DOUBLE_EQ(r[0].x, .25);
    EXPECT_DOUBLE_EQ(r[1].y, 2.5);
    EXPECT_DOUBLE_EQ(r[2].z, 6.75);
    EXPECT_DOUBLE_EQ(r[5].x, 20.25);
    EXPECT_DOUBLE_EQ(r[1].qv, 19);
    EXPECT_DOUBLE_EQ(r[4].qv, 0);
    EXPECT_EQ(r[0].cell_id, (1ULL << 53) + 1);
    EXPECT_EQ(r[1].cell_id, (1ULL << 53) + 2);
    EXPECT_EQ(r[3].cell_id, 0);
    EXPECT_EQ(r[4].cell_id, UINT64_MAX);
    EXPECT_EQ(r[7].cell_id, (1ULL << 63) + 1);
}

TEST(Atera, MixedBloscCodecsMatchUncompressedChunks) {
    expect_same_rows(rows("none"), rows("raw"));
}

TEST(Atera, Float16SubnormalSignedZeroInfinityAndNan) {
    const auto r = rows("half_special");
    ASSERT_EQ(r.size(), 9u);
    EXPECT_DOUBLE_EQ(r[0].qv, std::ldexp(1.0, -24));
    EXPECT_EQ(r[1].qv, 0);
    EXPECT_TRUE(std::signbit(r[1].qv));
    EXPECT_TRUE(std::isinf(r[2].qv));
    EXPECT_TRUE(std::isnan(r[3].qv));
    EXPECT_DOUBLE_EQ(r[4].qv, -1.5);
}

TEST(Atera, StoredIdsNeedEveryTileAndPartialIdsFallBackToGenerated) {
    EXPECT_EQ(ids(rows("none")), (std::vector<std::uint64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}));
    // all.zip: stored ids in every tile, including the empty one (ZIP64).
    EXPECT_EQ(ids(rows("all")),
              (std::vector<std::uint64_t>{UINT64_MAX, UINT64_MAX - 1, UINT64_MAX - 2,
                                          UINT64_MAX - 3, UINT64_MAX - 4, (1ULL << 63) + 100,
                                          (1ULL << 63) + 101, (1ULL << 63) + 102,
                                          (1ULL << 63) + 103}));
    for (const auto* name : {"partial", "missing_empty"}) {
        EXPECT_EQ(ids(rows(name)), (std::vector<std::uint64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}))
            << name;
    }
}

TEST(Atera, DeltaIdsDecodePerChunkBeforeFiltering) {
    const std::vector<std::uint64_t> expected{40, 7, 5, 9, 13, 101, 88, 17, 2};
    const auto plain = rows("none");
    for (const auto* name : {"delta", "delta_raw"}) {
        const auto r = rows(name);
        ASSERT_EQ(ids(r), expected) << name;
        expect_same_rows(r, plain, /*with_ids=*/false);
        auto opts = options(name);
        opts.molecules.min_qv = 20;
        opts.molecules.min_molecules_per_gene = 2;
        EXPECT_EQ(load(name, opts).source_transcript_id, (std::vector<std::uint64_t>{5, 101, 88}));
    }
    // High first values, descending runs and crossings of bit 63 stay exact.
    EXPECT_EQ(ids(rows("delta_high")),
              (std::vector<std::uint64_t>{UINT64_MAX, (1ULL << 63) + 17, 5, (1ULL << 63) - 1,
                                          (1ULL << 63) + 7, (1ULL << 63) + 100, 2, 90, 4}));
    // A missing id array in one non-empty tile discards the stored ids entirely.
    EXPECT_EQ(ids(rows("delta_partial")),
              (std::vector<std::uint64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}));
}

TEST(Atera, DeltaFixtureFromUnmodifiedPinnedTenXWriter) {
    EXPECT_EQ(ids(rows("tenx_delta")),
              (std::vector<std::uint64_t>{40, 7, (1ULL << 63) + 11, 5, UINT64_MAX, 9, 13,
                                          (1ULL << 63) + 99, 2, 101, 88, 17, UINT64_MAX - 1}));
}

TEST(Atera, FiltersNeverRenumberAndPriorLabelsKeep64BitPrecision) {
    auto opts = options();
    auto load_none = [&]() { return load("none", opts); };
    const auto full = load_none();
    EXPECT_EQ(full.source_transcript_id, (std::vector<std::uint64_t>{0, 1, 2, 4, 5, 6, 7, 8}));
    std::set<int> units(full.prior_segmentation.begin(), full.prior_segmentation.end());
    units.erase(0);
    EXPECT_EQ(units.size(), 4u);  // zero is assigned, UINT64_MAX is not
    EXPECT_EQ(full.prior_segmentation[0], full.prior_segmentation[2]);
    EXPECT_NE(full.prior_segmentation[0], full.prior_segmentation[1]);
    EXPECT_EQ(full.prior_segmentation[1], full.prior_segmentation[4]);
    EXPECT_EQ(full.prior_segmentation[3], 0);
    opts.molecules.min_qv = 20;
    EXPECT_EQ(load_none().source_transcript_id, (std::vector<std::uint64_t>{0, 2, 5, 6, 8}));
    opts.molecules.min_molecules_per_gene = 2;
    EXPECT_EQ(load_none().source_transcript_id, (std::vector<std::uint64_t>{2, 5, 6}));
    opts.molecules.x_min = 20;
    opts.molecules.exclude_genes = "Z";
    EXPECT_EQ(load_none().source_transcript_id, (std::vector<std::uint64_t>{5, 6}));
    opts.molecules.force_2d = true;
    EXPECT_TRUE(load_none().z.empty());
    opts.prior.min_molecules_per_segment = 2;
    EXPECT_EQ(load_none().prior_segmentation, (std::vector<int>{0, 0}));
}

TEST(Atera, StoredIdsSurviveFilteringWithoutPrior) {
    auto opts = options("all");
    opts.molecules.x_min = 20;
    opts.molecules.min_qv = 20;
    opts.prior = {};
    const auto data = load("all", opts);
    EXPECT_EQ(data.source_transcript_id,
              (std::vector<std::uint64_t>{(1ULL << 63) + 100, (1ULL << 63) + 101,
                                          (1ULL << 63) + 103}));
    EXPECT_TRUE(data.prior_segmentation.empty());
}

TEST(Atera, MetadataVariantsAndSummaryUseTheSameFilters) {
    // A duplicate stale .zattrs must lose to the last entry, and gene_names
    // may be encoded as a JSON string instead of a list.
    EXPECT_EQ(rows("duplicate_metadata").size(), 9u);
    EXPECT_EQ(rows("string_names").size(), 9u);
    auto opts = options();
    opts.molecules.min_qv = 20;
    opts.molecules.min_molecules_per_gene = 2;
    const auto path = (kData / "none.zip").string();
    const auto summary = baysor::summarize_dataset(path, opts.molecules);
    EXPECT_EQ(summary.n_molecules, 3);
    EXPECT_EQ(summary.n_genes, 1);
    EXPECT_EQ(summary.n_molecules, baysor::load_molecules(path, opts.molecules).n_molecules());
}

TEST(Atera, PresetResolvesManifestLogsAndCliCanRunIt) {
    TempDir tmp("atera_bundle");
    fs::copy_file(kData / "none.zip", tmp.path / "custom.zip");
    tmp.write("experiment.spatial",
              R"({"analysis_sw_version":"atera-1.0.0.0","pixel_size":0.2,"z_step_size":3,)"
              R"("explorer_files":{"transcripts_zarr_filepath":"custom.zip"}})");
    for (const auto& p : {tmp.path, tmp.path / "experiment.spatial", tmp.path / "custom.zip"}) {
        const auto preset = baysor::detect_platform_bundle(baysor::Platform::Atera, p.string());
        EXPECT_EQ(fs::path(preset.transcripts_path), tmp.path / "custom.zip");
        EXPECT_EQ(preset.min_qv, -1);
        // -m auto: the presets no longer set -m 50.
        EXPECT_EQ(preset.min_molecules_per_cell, baysor::kMinMoleculesAuto);
        EXPECT_EQ(preset.min_molecules_per_gene, 10);
        EXPECT_EQ(preset.prior_segmentation_confidence, .5);
        EXPECT_EQ(preset.coordinate_scale, 1);
        EXPECT_EQ(preset.z_coordinate_scale, 1);
        EXPECT_NE(baysor::platform_summary(preset).find("Detected 10x Atera"), std::string::npos);
        EXPECT_NE(baysor::platform_explicit_args(preset, true, false).find("no CSV-column equivalent"),
                  std::string::npos);
    }
    const auto input = (kData / "none.zip").string();
    auto r = baysor_test::cli::run_cli(tmp, "run --atera '" + input +
                                                "' --dry-run --min-molecules-per-gene 1 --min-qv 20"
                                                " -o '" + tmp.file("out") + "'");
    // CLI3-1: no plan fits (no scale from the remaining prior cells) -> exit 1.
    ASSERT_EQ(r.exit_code, 1) << r.out << r.err;
    EXPECT_NE(r.out.find("Detected 10x Atera"), std::string::npos);
    EXPECT_NE(r.out.find("Equivalent explicit arguments: none:"), std::string::npos);
    r = baysor_test::cli::run_cli(tmp, "run --atera '" + input + "' --xenium nowhere");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE((r.out + r.err).find("excludes"), std::string::npos);
    for (const auto* cmd : {"preview", "segfree"}) {
        r = baysor_test::cli::run_cli(tmp, std::string(cmd) + " --atera '" + input + "' extra.csv");
        EXPECT_NE(r.exit_code, 0);
        EXPECT_NE((r.out + r.err).find("replaces the coordinates"), std::string::npos);
    }
}

// DATA3-1: every command and pass enforces the fixed Atera fields and the one
// native prior column, and the run logs the control-gene list.
TEST(Atera, OverriddenFieldsAndOtherPriorColumnsAreRejected) {
    TempDir tmp("atera_fixed_fields");
    const auto input = (kData / "all.zip").string();
    const std::string base = "run --atera '" + input + "' --dry-run --min-molecules-per-gene 1 -s 5 -o '" +
                             tmp.file("out") + "'";
    {
        const auto r = baysor_test::cli::run_cli(tmp, base);
        ASSERT_EQ(r.exit_code, 0) << r.all();
        EXPECT_NE(r.all().find("Atera: 9 rows; transcript IDs"), std::string::npos) << r.all();
        EXPECT_NE(r.all().find("gene_category excludes"), std::string::npos) << r.all();
    }
    for (const char* extra : {" -x foo", " :nucleus_id", " --prior-fov-column fov"}) {
        SCOPED_TRACE(extra);
        const auto r = baysor_test::cli::run_cli(tmp, base + extra);
        EXPECT_NE(r.exit_code, 0) << r.all();
        const std::string text = r.all();
        const std::string want = std::string(extra) == " -x foo"
                                     ? "fixed native fields"
                                     : "only supported native prior column";
        EXPECT_NE(text.find(want), std::string::npos) << text;
    }
}

TEST(Atera, MalformedInputsFailClearly) {
    const std::pair<const char*, const char*> cases[] = {
        {"bad_dtype", "expected zarr v2 <f2"},
        {"bad_shape", "grid_number_objects count mismatch"},
        {"bad_compressor", "unsupported compressor"},
        {"bad_separator", "expected zarr v2 <f4"},
        {"bad_fill", "unsupported fill_value"},
        {"bad_filter", "unsupported filters"},
        {"bad_delta_astype", "unsupported filters"},
        {"bad_delta_length", "corrupt blosc frame"},
        {"bad_version", "major_version 6"},
        {"bad_genes", "gene_names/number_genes"},
        {"bad_units", "micron units"},
        {"bad_grid", "grid key"},
        {"missing_chunk", "missing chunk"},
        {"bad_blosc", "corrupt blosc frame"},
        {"bad_offsets", "gene_offset"},
        {"zip_deflate", "STORED"},
    };
    for (const auto& [name, message] : cases) {
        try {
            rows(name);
            FAIL() << name;
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("Atera:"), std::string::npos) << e.what();
            EXPECT_NE(std::string(e.what()).find(message), std::string::npos)
                << name << ": " << e.what();
        }
    }
    TempDir tmp("atera_truncated");
    fs::copy_file(kData / "none.zip", tmp.path / "truncated.zip");
    fs::resize_file(tmp.path / "truncated.zip", 100);
    EXPECT_THROW(baysor::AteraReader(tmp.file("truncated.zip")), std::runtime_error);
    auto opts = options();
    opts.molecules.x_col = "not_a_column";
    EXPECT_THROW(baysor::load_molecules((kData / "none.zip").string(), opts.molecules),
                 std::runtime_error);
    opts = options();
    opts.prior.column_name = "not_a_prior";
    EXPECT_THROW(baysor_test::load_with_prior((kData / "none.zip").string(), opts.molecules, opts.prior),
                 std::runtime_error);
}

TEST(Atera, ZipExtensionIsDetectedCaseInsensitively) {
    EXPECT_TRUE(baysor::is_atera_transcripts("transcripts.zarr.zip"));
    EXPECT_TRUE(baysor::is_atera_transcripts("NONE.ZIP"));
    EXPECT_FALSE(baysor::is_atera_transcripts("molecules.csv"));
    EXPECT_FALSE(baysor::is_atera_transcripts("notes.zip.txt"));
    EXPECT_FALSE(baysor::is_atera_transcripts("store.v2/transcripts"));

    // An uppercase archive reaches the Atera reader instead of failing the
    // input-format check.
    TempDir tmp("atera_upper");
    fs::copy_file(kData / "none.zip", tmp.path / "NONE.ZIP");
    baysor::RunOptions opts;
    baysor::apply_platform_preset(
        baysor::detect_platform_bundle(baysor::Platform::Atera, tmp.file("NONE.ZIP")), opts);
    opts.molecules.min_molecules_per_gene = 1;
    const auto data = baysor_test::load_with_prior(tmp.file("NONE.ZIP"), opts.molecules, opts.prior);
    EXPECT_EQ(data.n_molecules(), 8);  // the control gene "Missing" is excluded
}
