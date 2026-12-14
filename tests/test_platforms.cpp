// Platform presets: `--xenium`, `--merscope`, `--cosmx` (src/data_loading/platform.cpp).
//
// The fixtures in tests/data/platforms are excerpts of real vendor bundles with
// their schemas unchanged (see tests/data/platforms/README.md): Xenium Onboard
// Analysis 1.0.2 (parquet and csv.gz) and 2.0.0, a Xenium Ranger 3.1 bundle,
// CosMx flat files before AtoMx (NSCLC) and from AtoMx (WTx), a stitched CosMx
// micron table and MERSCOPE detected transcripts with and without cell_id.
// The expected counts were computed independently from the fixture files.

#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <tiffio.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "baysor/data_loading/data.h"
#include "baysor/data_loading/platform.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/utils/jpeg2000.h"
#include "baysor/utils/options.h"
#include "test_arrow_helpers.h"
#include "test_cov_helpers.h"

namespace {

namespace fs = std::filesystem;
using baysor::Platform;
using baysor::PlatformPreset;
using baysor_test::TempDir;
using namespace baysor_test::arrow_test;

const fs::path kData = fs::path(BAYSOR_TEST_DATA_DIR) / "platforms";

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

/// Molecules of the fixture loaded with the preset; every gene kept so that
/// the counts do not depend on the gene-count filter of the tiny excerpts.
baysor::MoleculeData load_with(const PlatformPreset& preset, bool with_prior = true) {
    baysor::RunOptions opts;
    baysor::apply_platform_preset(preset, opts);
    opts.molecules.min_molecules_per_gene = 1;
    if (!with_prior) opts.prior = baysor::PriorInputOptions{};
    return baysor::load_molecules(preset.transcripts_path, opts.molecules, opts.prior);
}

size_t n_prior_cells(const baysor::MoleculeData& data) {
    std::set<int> labels;
    for (int l : data.prior_segmentation) {
        if (l > 0) labels.insert(l);
    }
    return labels.size();
}

bool has_control_gene(const baysor::MoleculeData& data) {
    for (const auto& g : data.gene_names) {
        for (const char* prefix : {"NegControl", "BLANK", "Unassigned", "Deprecated", "Intergenic", "antisense",
                                   "NegPrb", "Negative", "SystemControl", "FalseCode", "Blank-"}) {
            if (g.rfind(prefix, 0) == 0) return true;
        }
    }
    return false;
}

/// A 4 x 4 uncompressed 8-bit TIFF.
void write_small_tiff(const fs::path& path) {
    TIFF* tif = TIFFOpen(path.string().c_str(), "w");
    ASSERT_NE(tif, nullptr);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, 4);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, 4);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, 4);
    uint8_t row[4] = {0, 64, 128, 255};
    for (uint32_t r = 0; r < 4; ++r) TIFFWriteScanline(tif, row, r, 0);
    TIFFClose(tif);
}

/// A 1 x 1 TIFF whose compression tag says JPEG 2000 (34712), like the
/// morphology images of Xenium Onboard Analysis 2.0+. Written byte by byte:
/// libtiff cannot encode it.
void write_jpeg2000_tagged_tiff(const fs::path& path) {
    std::vector<uint8_t> b = {'I', 'I', 42, 0, 8, 0, 0, 0};
    auto u16 = [&](uint16_t v) { b.push_back(v & 0xff); b.push_back(v >> 8); };
    auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((v >> (8 * i)) & 0xff); };
    const uint16_t n = 8;
    const uint32_t data_offset = 8 + 2 + n * 12 + 4;
    u16(n);
    auto entry = [&](uint16_t tag, uint16_t type, uint32_t value) {
        u16(tag); u16(type); u32(1);
        if (type == 3) { u16(static_cast<uint16_t>(value)); u16(0); } else { u32(value); }
    };
    entry(256, 3, 1);            // ImageWidth
    entry(257, 3, 1);            // ImageLength
    entry(258, 3, 8);            // BitsPerSample
    entry(259, 3, 34712);        // Compression: JPEG 2000
    entry(262, 3, 1);            // Photometric: min-is-black
    entry(273, 4, data_offset);  // StripOffsets
    entry(278, 3, 1);            // RowsPerStrip
    entry(279, 4, 1);            // StripByteCounts
    u32(0);
    b.push_back(0);
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), b.size());
}

void copy_dir(const fs::path& from, const fs::path& to) {
    fs::create_directories(to);
    fs::copy(from, to, fs::copy_options::recursive);
}

}  // namespace

// ---------------------------------------------------------------------------
// Xenium
// ---------------------------------------------------------------------------

TEST(PlatformXenium, Onboard1xParquetIntegerCellIds) {
    const auto p = baysor::detect_platform_bundle(Platform::Xenium, (kData / "xenium_1.0.2").string());
    EXPECT_TRUE(contains(p.description, "Xenium Onboard Analysis 1.0.2")) << p.description;
    EXPECT_EQ(fs::path(p.transcripts_path).filename(), "transcripts.parquet");
    EXPECT_EQ(p.x_col, "x_location");
    EXPECT_EQ(p.y_col, "y_location");
    EXPECT_EQ(p.z_col, "z_location");
    EXPECT_EQ(p.gene_col, "feature_name");
    EXPECT_EQ(p.qv_col, "qv");
    EXPECT_EQ(p.min_qv, 20.0);
    EXPECT_EQ(p.coordinate_scale, 1.0);
    EXPECT_EQ(p.prior_column, "cell_id");
    EXPECT_EQ(p.unassigned_label, "-1");  // integer ids before 2.0
    EXPECT_TRUE(p.prior_fov_column.empty());
    EXPECT_FALSE(p.has_image);  // the excerpt has no morphology_focus image

    // 406 rows: 298 pass qv >= 20 and are genes (binary feature_name column);
    // 5 vendor cells among them.
    const auto data = load_with(p);
    EXPECT_EQ(data.n_molecules(), 298);
    EXPECT_FALSE(has_control_gene(data));
    EXPECT_EQ(n_prior_cells(data), 5u);
    EXPECT_FALSE(data.source_transcript_id.empty());
}

TEST(PlatformXenium, Onboard2xStringCellIdsFromManifestPath) {
    const auto p = baysor::detect_platform_bundle(
        Platform::Xenium, (kData / "xenium_2.0.0" / "experiment.xenium").string());
    EXPECT_TRUE(contains(p.description, "Xenium Onboard Analysis 2.0.0 bundle (xenium-2.0.0.6")) << p.description;
    EXPECT_EQ(p.unassigned_label, "UNASSIGNED");
    const auto data = load_with(p);
    EXPECT_EQ(data.n_molecules(), 370);  // UnassignedCodeword / NegControl* dropped
    EXPECT_FALSE(has_control_gene(data));
    EXPECT_EQ(n_prior_cells(data), 11u);
}

TEST(PlatformXenium, RangerBundleControlsMatchIsGene) {
    const auto p = baysor::detect_platform_bundle(Platform::Xenium, (kData / "xenium_ranger_3.1.0").string());
    EXPECT_TRUE(contains(p.description, "Xenium Ranger 3.1.0 bundle (xenium-3.1.0.5, onboard analysis "
                                        "xenium-3.0.0.15)")) << p.description;
    EXPECT_EQ(p.unassigned_label, "UNASSIGNED");
    // The 10 rows with is_gene == false (deprecated / unassigned codewords,
    // negative controls, an intergenic probe) are exactly the excluded ones:
    // 400 of the 410 rows pass qv >= 20 and the control patterns.
    const auto data = load_with(p);
    EXPECT_EQ(data.n_molecules(), 400);
    EXPECT_FALSE(has_control_gene(data));
    EXPECT_EQ(n_prior_cells(data), 10u);
}

TEST(PlatformXenium, CsvGzWithoutManifest) {
    const auto p = baysor::detect_platform_bundle(Platform::Xenium, (kData / "xenium_1.0.2_csv").string());
    EXPECT_EQ(fs::path(p.transcripts_path).filename(), "transcripts.csv.gz");
    EXPECT_TRUE(contains(p.description, "no experiment.xenium; version from the columns: 1.x")) << p.description;
    EXPECT_EQ(p.unassigned_label, "-1");
    const auto data = load_with(p);
    EXPECT_EQ(data.n_molecules(), 298);  // the same rows as the parquet excerpt
    EXPECT_EQ(n_prior_cells(data), 5u);
}

TEST(PlatformXenium, OutsSubdirectoryAndFocusImage) {
    TempDir tmp("platform_xenium");
    copy_dir(kData / "xenium_2.0.0", tmp.path / "outs");
    fs::create_directories(tmp.path / "outs" / "morphology_focus");
    write_small_tiff(tmp.path / "outs" / "morphology_focus" / "morphology_focus_0000.ome.tif");
    const auto p = baysor::detect_platform_bundle(Platform::Xenium, tmp.path.string());
    EXPECT_EQ(fs::path(p.bundle_dir).filename(), "outs");
    ASSERT_TRUE(p.has_image);
    EXPECT_EQ(p.image.name, "dapi");
    EXPECT_EQ(fs::path(p.image.path).filename(), "morphology_focus_0000.ome.tif");
    EXPECT_DOUBLE_EQ(p.image.pixel_size, 0.2125);
    EXPECT_EQ(p.image.origin_x, 0.0);
    EXPECT_TRUE(contains(baysor::platform_explicit_args(p, true, true), "--image-pixel-size 0.2125"));

    // Striped JPEG 2000 (not produced by Xenium, which writes tiled images)
    // is attached only when libtiff can decode it; otherwise the hint names
    // the reason.
    write_jpeg2000_tagged_tiff(tmp.path / "outs" / "morphology_focus" / "morphology_focus_0000.ome.tif");
    const auto j2k = baysor::detect_platform_bundle(Platform::Xenium, tmp.path.string());
    if (!TIFFIsCODECConfigured(34712)) {
        EXPECT_FALSE(j2k.has_image);
        EXPECT_TRUE(contains(j2k.image_hint, "JPEG 2000")) << j2k.image_hint;
        EXPECT_TRUE(contains(j2k.image_hint, "--image-pixel-size 0.2125")) << j2k.image_hint;
    } else {
        EXPECT_TRUE(j2k.has_image);
    }
}

// ---------------------------------------------------------------------------
// CosMx
// ---------------------------------------------------------------------------

TEST(PlatformCosmx, PreAtomxPixelsAndPerFovCellIds) {
    const auto p = baysor::detect_platform_bundle(Platform::Cosmx, (kData / "cosmx_legacy").string());
    EXPECT_TRUE(contains(p.description, "pre-AtoMx")) << p.description;
    EXPECT_EQ(fs::path(p.transcripts_path).filename(), "Lung5_Rep1_tx_file.csv");
    EXPECT_EQ(p.x_col, "x_global_px");
    EXPECT_EQ(p.gene_col, "target");
    EXPECT_EQ(p.z_col, "z");
    EXPECT_DOUBLE_EQ(p.coordinate_scale, 0.18);
    EXPECT_EQ(p.min_qv, -1.0);
    EXPECT_EQ(p.prior_column, "cell_ID");
    EXPECT_EQ(p.unassigned_label, "0");
    EXPECT_EQ(p.prior_fov_column, "fov");

    // 248 rows, 8 negative probes; cell_ID 1..5 in FOV 1 and FOV 2 are ten cells.
    const auto data = load_with(p);
    EXPECT_EQ(data.n_molecules(), 240);
    EXPECT_FALSE(has_control_gene(data));
    EXPECT_EQ(n_prior_cells(data), 10u);
    EXPECT_NEAR(*std::min_element(data.x.begin(), data.x.end()), 3290.638889 * 0.18, 1e-4);

    // Without the FOV column the ids of the two FOVs would merge.
    baysor::RunOptions opts;
    baysor::apply_platform_preset(p, opts);
    opts.molecules.min_molecules_per_gene = 1;
    opts.prior.fov_column.clear();
    EXPECT_EQ(n_prior_cells(baysor::load_molecules(p.transcripts_path, opts.molecules, opts.prior)), 5u);
}

TEST(PlatformCosmx, FovLabelsKeepMissingValuesUnassigned) {
    TempDir tmp("platform_fov_labels");
    const auto csv = tmp.write("t.csv",
        "x,y,gene,fov,cell\n"
        "1,1,A,1,5\n2,1,A,1,5\n1,2,A,2,5\n2,2,A,2,5\n"
        "3,3,A,1,0\n3,4,A,2,NaN\n4,4,A,2,UNASSIGNED\n5,5,A,1,\n");
    baysor::MoleculeInputOptions mol;
    baysor::PriorInputOptions prior;
    prior.type = baysor::PriorInputType::Column;
    prior.column_name = "cell";
    prior.fov_column = "fov";
    const auto data = baysor::load_molecules(csv, mol, prior);
    ASSERT_EQ(data.prior_segmentation.size(), 8u);
    EXPECT_EQ(n_prior_cells(data), 2u);  // 1_5 and 2_5
    EXPECT_NE(data.prior_segmentation[0], data.prior_segmentation[2]);
    for (size_t i = 4; i < 8; ++i) EXPECT_EQ(data.prior_segmentation[i], 0) << i;
}

TEST(PlatformCosmx, IntegerCoordinatesWithExponentLaterInTheFile) {
    // The WTx AtoMx export writes integer pixel coordinates and, far into the
    // file, "1e+05"; Arrow infers int64 from the first block only (8 MB for
    // the streaming scan, 1 MB for the full read).
    TempDir tmp("platform_exp");
    std::string csv = "x,y,gene\n";
    for (int i = 0; i < 800000; ++i) csv += std::to_string(99000 + i % 1000) + "," + std::to_string(i % 977) + ",A\n";
    csv += "1e+05,5,A\n";
    const auto path = tmp.write("t.csv", csv);
    baysor::MoleculeInputOptions mol;
    const auto data = baysor::load_molecules(path, mol);
    ASSERT_EQ(data.n_molecules(), 800001);
    EXPECT_EQ(data.x.back(), 100000.0);
    double max_x = 0.0;
    baysor::MoleculeTable table(path, mol);
    table.for_each_row({}, [&](const baysor::TableRow& r) { max_x = std::max(max_x, r.x); });
    EXPECT_EQ(table.n_rows(), 800001);
    EXPECT_EQ(max_x, 100000.0);
}

TEST(PlatformCosmx, AtomxPixelSizeFromFovPositions) {
    const auto p = baysor::detect_platform_bundle(Platform::Cosmx, (kData / "cosmx_atomx").string());
    EXPECT_TRUE(contains(p.description, "AtoMx flat-file export")) << p.description;
    EXPECT_DOUBLE_EQ(p.coordinate_scale, 0.12028);
    EXPECT_TRUE(contains(p.coordinate_note, "S0_fov_positions_file.csv.gz")) << p.coordinate_note;
    const auto data = load_with(p);
    EXPECT_EQ(data.n_molecules(), 240);
    EXPECT_EQ(n_prior_cells(data), 10u);
    EXPECT_NEAR(*std::min_element(data.x.begin(), data.x.end()), 76081.0 * 0.12028, 1e-6);
    // Coordinate bounds are in micrometres.
    baysor::RunOptions opts;
    baysor::apply_platform_preset(p, opts);
    opts.molecules.min_molecules_per_gene = 1;
    opts.molecules.x_max = 76081.0 * 0.12028 + 1.0;
    const auto cropped = baysor::load_molecules(p.transcripts_path, opts.molecules, opts.prior);
    EXPECT_GT(cropped.n_molecules(), 0);
    EXPECT_LT(cropped.n_molecules(), 240);
}

TEST(PlatformCosmx, PixelSizeFallbacksWithoutFovPositions) {
    TempDir tmp("platform_cosmx");
    fs::copy(kData / "cosmx_atomx" / "S0_tx_file.csv.gz", tmp.path / "S0_tx_file.csv.gz");
    fs::create_directories(tmp.path / "legacy");
    fs::copy(kData / "cosmx_legacy" / "Lung5_Rep1_tx_file.csv", tmp.path / "legacy" / "Lung5_Rep1_tx_file.csv");
    const auto atomx = baysor::detect_platform_bundle(Platform::Cosmx, (tmp.path / "S0_tx_file.csv.gz").string());
    EXPECT_DOUBLE_EQ(atomx.coordinate_scale, 0.12028);
    EXPECT_TRUE(contains(atomx.coordinate_note, "AtoMx pixel size")) << atomx.coordinate_note;
    const auto legacy = baysor::detect_platform_bundle(Platform::Cosmx, (tmp.path / "legacy").string());
    EXPECT_DOUBLE_EQ(legacy.coordinate_scale, 0.18);
}

TEST(PlatformCosmx, MicronTable) {
    const auto p = baysor::detect_platform_bundle(
        Platform::Cosmx, (kData / "cosmx_micron" / "stitched_transcripts.csv").string());
    EXPECT_EQ(p.x_col, "x");
    EXPECT_EQ(p.coordinate_scale, 1.0);
    const auto data = load_with(p);
    EXPECT_EQ(data.n_molecules(), 240);
    EXPECT_EQ(n_prior_cells(data), 10u);
    EXPECT_NEAR(*std::min_element(data.x.begin(), data.x.end()), 9151.0227, 1e-6);
}

// ---------------------------------------------------------------------------
// MERSCOPE
// ---------------------------------------------------------------------------

TEST(PlatformMerscope, RegionWithCellIdAndMosaicHint) {
    // The experiment directory with its single region_0.
    const auto p = baysor::detect_platform_bundle(Platform::Merscope, (kData / "merscope").string());
    EXPECT_EQ(fs::path(p.bundle_dir).filename(), "region_0");
    EXPECT_EQ(p.x_col, "global_x");
    EXPECT_EQ(p.z_col, "global_z");
    EXPECT_EQ(p.gene_col, "gene");
    EXPECT_EQ(p.exclude_genes, "Blank-*");
    EXPECT_EQ(p.prior_column, "cell_id");
    EXPECT_EQ(p.unassigned_label, "-1");
    EXPECT_FALSE(p.has_image);
    // micron_to_mosaic (fixture values): pixel = 8 * um - 16000 (x), 8 * um - 32000 (y)
    // ->  0.125 um/px, image corner at (2000, 4000) um.
    EXPECT_TRUE(contains(p.image_hint, "mosaic_DAPI_z3.tif")) << p.image_hint;
    EXPECT_TRUE(contains(p.image_hint, "--image-pixel-size 0.125 --image-origin 2000,4000")) << p.image_hint;

    const auto data = load_with(p);
    EXPECT_EQ(data.n_molecules(), 300);
    EXPECT_FALSE(has_control_gene(data));
    EXPECT_EQ(n_prior_cells(data), 90u);
    // transcript_id holds the gene's transcript (ENST...), not a molecule id.
    EXPECT_TRUE(data.source_transcript_id.empty());
}

TEST(PlatformMerscope, NonNumericTranscriptIdInParquetIsIgnored) {
    TempDir tmp("platform_tid");
    const std::vector<double> coords = {0, 1, 2};
    const std::vector<std::string> genes(3, "MOG"), ids(3, "ENST00000376917");
    const std::string path = write_parquet(tmp, "detected_transcripts.parquet",
                                           {{"global_x", arr_f64(coords)},
                                            {"global_y", arr_f64(coords)},
                                            {"gene", arr_str(genes)},
                                            {"transcript_id", arr_str(ids)}});

    const auto p = baysor::detect_platform_bundle(Platform::Merscope, tmp.path.string());
    EXPECT_EQ(p.transcripts_path, path);
    const auto data = load_with(p);
    EXPECT_EQ(data.n_molecules(), 3);
    EXPECT_TRUE(data.source_transcript_id.empty());
}

TEST(PlatformMerscope, WithoutCellId) {
    const auto p = baysor::detect_platform_bundle(
        Platform::Merscope, (kData / "merscope_no_cell_id" / "detected_transcripts.csv").string());
    EXPECT_TRUE(p.prior_column.empty());
    EXPECT_TRUE(contains(p.description, "without cell_id")) << p.description;
    EXPECT_TRUE(contains(baysor::platform_summary(p), "no vendor cell assignment"));
    baysor::RunOptions opts;
    baysor::apply_platform_preset(p, opts);
    EXPECT_EQ(opts.prior.type, baysor::PriorInputType::None);
    EXPECT_EQ(load_with(p).n_molecules(), 300);
}

// ---------------------------------------------------------------------------
// Errors, layering, dump
// ---------------------------------------------------------------------------

TEST(PlatformDetect, ErrorsNameTheProblem) {
    TempDir tmp("platform_errors");
    auto expect_error = [](Platform platform, const std::string& path, const std::string& message) {
        try {
            baysor::detect_platform_bundle(platform, path);
            ADD_FAILURE() << "no error for " << path;
        } catch (const std::runtime_error& e) {
            EXPECT_TRUE(contains(e.what(), message)) << e.what();
            EXPECT_TRUE(contains(e.what(), "platforms/")) << e.what();
        }
    };
    expect_error(Platform::Xenium, (tmp.path / "missing").string(), "does not exist");
    expect_error(Platform::Xenium, tmp.path.string(), "no transcripts.parquet");
    expect_error(Platform::Merscope, tmp.path.string(), "no detected_transcripts.csv");
    expect_error(Platform::Cosmx, tmp.path.string(), "no *_tx_file.csv(.gz)");

    copy_dir(kData / "merscope" / "region_0", tmp.path / "exp" / "region_0");
    copy_dir(kData / "merscope" / "region_0", tmp.path / "exp" / "region_1");
    expect_error(Platform::Merscope, (tmp.path / "exp").string(), "several regions (region_0, region_1)");

    fs::create_directories(tmp.path / "two");
    fs::copy(kData / "cosmx_legacy" / "Lung5_Rep1_tx_file.csv", tmp.path / "two" / "a_tx_file.csv");
    fs::copy(kData / "cosmx_legacy" / "Lung5_Rep1_tx_file.csv", tmp.path / "two" / "b_tx_file.csv");
    expect_error(Platform::Cosmx, (tmp.path / "two").string(), "several transcript files");

    // A table without the platform's columns.
    tmp.write("plain.csv", "x,y,gene\n1,2,A\n");
    expect_error(Platform::Xenium, tmp.file("plain.csv"), "has no column 'x_location'");
}

TEST(PlatformLayering, ConfigOnTopOfPreset) {
    TempDir tmp("platform_config");
    const auto p = baysor::detect_platform_bundle(Platform::Xenium, (kData / "xenium_2.0.0").string());
    baysor::RunOptions base;
    baysor::apply_platform_preset(p, base);
    // A [prior] section without `type` keeps the preset prior.
    const auto cfg = tmp.write("c.toml", "[molecules]\nmin_qv = 30\n\n[prior]\nunassigned_label = \"X\"\n");
    const auto opts = baysor::load_config(cfg, base);
    EXPECT_EQ(opts.molecules.min_qv, 30.0);
    EXPECT_EQ(opts.molecules.x_col, "x_location");
    EXPECT_EQ(opts.molecules.min_molecules_per_cell, 50);
    EXPECT_EQ(opts.prior.type, baysor::PriorInputType::Column);
    EXPECT_EQ(opts.prior.column_name, "cell_id");
    EXPECT_EQ(opts.prior.unassigned_label, "X");
    // From the defaults the same file still means no prior.
    EXPECT_EQ(baysor::load_config(cfg).prior.type, baysor::PriorInputType::None);
    // `type = "none"` drops the preset prior.
    const auto none = tmp.write("n.toml", "[prior]\ntype = \"none\"\n");
    EXPECT_EQ(baysor::load_config(none, base).prior.type, baysor::PriorInputType::None);
}

TEST(PlatformLayering, CoordinateScaleAndFovColumnInConfigAndDump) {
    TempDir tmp("platform_dump");
    const auto cfg = tmp.write("c.toml", "[molecules]\ncoordinate_scale = 0.12028\n\n[prior]\nfov_column = \"fov\"\n");
    const auto opts = baysor::load_config(cfg);
    EXPECT_DOUBLE_EQ(opts.molecules.coordinate_scale, 0.12028);
    EXPECT_EQ(opts.prior.fov_column, "fov");
    const std::string dump = baysor::params_toml_string(opts, "cmd");
    EXPECT_TRUE(contains(dump, "coordinate_scale = 0.12028\n")) << dump;
    EXPECT_TRUE(contains(dump, "fov_column = \"fov\"\n")) << dump;
    // Defaults: neither key is written, so earlier dumps are unchanged.
    const std::string plain = baysor::params_toml_string(baysor::RunOptions{}, "cmd");
    EXPECT_FALSE(contains(plain, "coordinate_scale"));
    EXPECT_FALSE(contains(plain, "fov_column"));
    // The dump reads back.
    const auto again = baysor::load_config(tmp.write("dump.toml", dump));
    EXPECT_DOUBLE_EQ(again.molecules.coordinate_scale, 0.12028);
    EXPECT_EQ(again.prior.fov_column, "fov");
}

TEST(PlatformSummary, LogLineAndExplicitArguments) {
    const auto p = baysor::detect_platform_bundle(Platform::Cosmx, (kData / "cosmx_legacy").string());
    const auto line = baysor::platform_summary(p);
    EXPECT_TRUE(contains(line, "Detected CosMx flat-file export (pre-AtoMx); using Lung5_Rep1_tx_file.csv")) << line;
    EXPECT_TRUE(contains(line, "prior :cell_ID (unassigned '0', ids per fov")) << line;
    const auto args = baysor::platform_explicit_args(p, true, false);
    for (const char* part : {":cell_ID -x x_global_px -y y_global_px -z z -g target",
                             "Scales are config keys, not CLI flags: [molecules] coordinate_scale = 0.18, z_coordinate_scale = 0.8",
                             "--exclude-genes 'NegPrb*,Negative*,SystemControl*,FalseCode*'",
                             "--unassigned-prior-label=0", "--prior-fov-column fov"}) {
        EXPECT_TRUE(contains(args, part)) << args;
    }
    // The coordinate scales have no CLI flags.
    EXPECT_FALSE(contains(args, "--coordinate-scale")) << args;
    EXPECT_FALSE(contains(args, "--z-coordinate-scale")) << args;
    EXPECT_FALSE(contains(baysor::platform_explicit_args(p, false, false), "cell_ID"));
}

TEST(PlatformZUnits, SpacingFractionalAndExplicitMicronColumns) {
    TempDir tmp("z_units");
    auto check = [&](baysor::Platform platform, const std::string& csv, double step, const std::string& name) {
        const auto path = tmp.write("tx.csv", csv);
        const auto p = baysor::detect_platform_bundle(platform, path);
        EXPECT_DOUBLE_EQ(p.z_coordinate_scale, step);
        EXPECT_EQ(p.z_col, name);
        baysor::RunOptions opts;
        baysor::apply_platform_preset(p, opts);
        opts.molecules.min_molecules_per_gene = 1;
        const auto d = baysor::load_molecules(path, opts.molecules);
        ASSERT_EQ(d.z.size(), 3u);
        EXPECT_DOUBLE_EQ(d.z.back(), 3.0);
        opts.molecules.z_min = 1.6;
        const auto cropped = baysor::load_molecules(path, opts.molecules);
        EXPECT_EQ(cropped.n_molecules(), 1);
        const auto summary = baysor::summarize_dataset(path, opts.molecules);
        EXPECT_EQ(summary.n_molecules, 1);
        opts.molecules.z_min = -std::numeric_limits<double>::infinity();
        opts.molecules.z_coordinate_scale = 1;
        EXPECT_DOUBLE_EQ(baysor::load_molecules(path, opts.molecules).z.back(), 3.0 / step);
    };
    check(baysor::Platform::Merscope, "global_x,global_y,global_z,gene\n1,1,0,A\n2,2,1,A\n3,3,2,A\n", 1.5, "global_z");
    check(baysor::Platform::Merscope, "global_x,global_y,global_z,gene\n1,1,0,A\n2,2,1.5,A\n3,3,3,A\n", 1, "global_z");
    check(baysor::Platform::Merscope, "global_x,global_y,global_z,global_z_um,gene\n1,1,0,0,A\n2,2,1,1.5,A\n3,3,2,3,A\n", 1, "global_z_um");
    const auto cos = tmp.write("cos.csv", "x,y,z,target\n1,1,0,A\n2,2,1,A\n3,3,2,A\n");
    EXPECT_DOUBLE_EQ(baysor::detect_platform_bundle(baysor::Platform::Cosmx, cos).z_coordinate_scale, 0.8);
    const auto micron = tmp.write("micron.csv", "x,y,z,target\n1,1,0,A\n2,2,0.8,A\n3,3,1.6,A\n");
    EXPECT_DOUBLE_EQ(baysor::detect_platform_bundle(baysor::Platform::Cosmx, micron).z_coordinate_scale, 1);
    auto opts = baysor::load_config(tmp.write("c.toml", "[molecules]\nz_coordinate_scale = 0.8\n"));
    EXPECT_DOUBLE_EQ(opts.molecules.z_coordinate_scale, 0.8);
    EXPECT_NE(baysor::params_toml_string(opts, "cmd").find("z_coordinate_scale = 0.8\n"), std::string::npos);
}

TEST(Jpeg2000Stain, TilesEdgesEndianProjectionAndRgb) {
    const auto root = fs::path(BAYSOR_TEST_DATA_DIR) / "jpeg2000";
    for (const char* name : {"gray16.tif", "gray16be.tif"}) {
        baysor::StainImageInfo info;
        const auto v = baysor::read_stain_windows({"dapi", (root / name).string(), 1.0, 0, 0},
            {{0, 0, 1, 35, 33}, {33, 31, 1, 4, 4}, {0, 0, 2, 2, 2}}, &info);
        EXPECT_EQ(info.n_pages, 2);
        ASSERT_EQ(v[0].size(), 35u * 33u);
        for (int y = 0; y < 33; ++y) for (int x = 0; x < 35; ++x) EXPECT_FLOAT_EQ(v[0][y * 35 + x], 2000 + x * 3 + y * 50);
        EXPECT_FLOAT_EQ(v[1][0], 2000 + 33 * 3 + 31 * 50);
        EXPECT_FLOAT_EQ(v[1][15], 0);
        EXPECT_FLOAT_EQ(v[2][0], 2000 + 0.5 * 3 + 0.5 * 50);
    }
    const auto rgb = baysor::read_stain_windows({"rgb", (root / "rgb8.tif").string(), 1, 0, 0}, {{18, 16, 1, 1, 1}});
    EXPECT_FLOAT_EQ(rgb[0][0], 18 + 16 + 20);
    std::vector<uint8_t> decoded;
    EXPECT_THROW(baysor::decode_jpeg2000({1, 2, 3}, decoded, 16, 16, 1, 16, SAMPLEFORMAT_UINT), std::runtime_error);
}

// WRITE-OD-1 (E-27): pyramid levels stored as the SubIFDs of the first page,
// as OME-TIFF and Xenium morphology images carry them. A window at least 2x
// coarser than the image reads the coarsest level that is no larger than its
// output pixels; a finer window reads the full-resolution page.
TEST(Jpeg2000Stain, SubIfdPyramidLevels) {
    const auto path = (fs::path(BAYSOR_TEST_DATA_DIR) / "jpeg2000" / "pyramid16.tif").string();
    const baysor::StainImageSpec spec{"dapi", path, 1.0, 0.0, 0.0};
    // One image pixel per output pixel: the 64 x 48 page.
    {
        baysor::StainImageInfo info;
        const auto out = baysor::read_stain_windows(spec, {{0, 0, 1.0, 4, 3}}, &info);
        EXPECT_EQ(info.n_pages, 1);
        EXPECT_EQ(info.bits_per_sample, 16);
        EXPECT_TRUE(info.tiled);
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(out[0][j * 4 + i], 100.0f + 3 * i + 50 * j) << i << "," << j;
    }
    // Two image pixels per output pixel: the 32 x 24 SubIFD.
    {
        const auto out = baysor::read_stain_windows(spec, {{0, 0, 2.0, 4, 3}});
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(out[0][j * 4 + i], 2000.0f + 7 * i + 11 * j) << i << "," << j;
    }
    // Four and sixteen image pixels per output pixel: the 16 x 12 SubIFD.
    {
        const auto out = baysor::read_stain_windows(spec, {{0, 0, 4.0, 4, 3}});
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(out[0][j * 4 + i], 3000.0f + 9 * i + 13 * j) << i << "," << j;
    }
    {
        const auto out = baysor::read_stain_windows(spec, {{0, 0, 16.0, 1, 1}});
        // 4 x 4 level pixels of 4 um: the mean of the linear level values.
        EXPECT_NEAR(out[0][0], 3000.0 + 9 * 1.5 + 13 * 1.5, 1e-3);
    }
}

TEST(Jpeg2000Stain, XeniumPresetAttachesJpeg2000Dapi) {
    TempDir tmp("xenium_j2k");
    fs::copy(fs::path(BAYSOR_TEST_DATA_DIR) / "platforms/xenium_2.0.0", tmp.path / "outs", fs::copy_options::recursive);
    fs::create_directories(tmp.path / "outs/morphology_focus");
    fs::copy(fs::path(BAYSOR_TEST_DATA_DIR) / "jpeg2000/gray16.tif", tmp.path / "outs/morphology_focus/morphology_focus_0000.ome.tif");
    const auto p = baysor::detect_platform_bundle(baysor::Platform::Xenium, tmp.path.string());
    EXPECT_TRUE(p.has_image);
    EXPECT_EQ(p.image.pixel_size, 0.2125);
    EXPECT_TRUE(p.image_hint.empty());
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#if !defined(_WIN32) && defined(BAYSOR_CLI_PATH)

using baysor_test::cli::run_cli;

TEST(PlatformCli, FlagConflictsAndPositionals) {
    TempDir tmp("platform_cli");
    const std::string xen = "'" + (kData / "xenium_2.0.0").string() + "'";
    const std::string cosmx = "'" + (kData / "cosmx_legacy").string() + "'";
    const std::string out = " -o '" + (tmp.path / "out").string() + "'";
    const struct {
        std::string args;
        std::string message;
    } cases[] = {
        {"run --xenium " + xen + " --cosmx " + cosmx + out, "excludes"},
        {"run --xenium " + xen + " a.csv b.csv" + out, "pass at most one positional argument"},
        {"run --xenium " + xen + " '" + (kData / "xenium_2.0.0" / "transcripts.parquet").string() + "'" + out,
         "already loads"},
        {"preview --cosmx " + cosmx + " extra.csv -o '" + tmp.file("p.html") + "'", "replaces the coordinates"},
        {"segfree --merscope '" + tmp.path.string() + "'", "no detected_transcripts.csv"},
        {"run --xenium " + xen + " --xenium " + xen + out, "--xenium: At Most 1"},
        // Without a platform flag the coordinates stay required.
        {"run -m 10 -s 2.5", "coordinates"},
    };
    for (const auto& c : cases) {
        const auto r = run_cli(tmp, c.args);
        EXPECT_NE(r.exit_code, 0) << c.args;
        EXPECT_TRUE(contains(r.out + r.err, c.message)) << c.args << "\n" << r.out << r.err;
    }
    EXPECT_FALSE(fs::exists(tmp.path / "out"));
}

// The Xenium preset's vendor cells are a prior: every molecule table row
// carries the loaded label (not the final cell) in input row order, next to
// the other columns and before `is_noise`.
TEST(PlatformCli, XeniumPresetMoleculeTableCarriesLoadedPriorLabels) {
    TempDir tmp("platform_prior_column");
    const std::string bundle = (kData / "xenium_1.0.2").string();

    // Expected labels, as the preset + `-m 5` load them.
    const auto preset = baysor::detect_platform_bundle(baysor::Platform::Xenium, bundle);
    ASSERT_FALSE(preset.prior_column.empty());
    baysor::RunOptions opts;
    baysor::apply_platform_preset(preset, opts);
    opts.molecules.min_molecules_per_gene = 1;
    opts.molecules.min_molecules_per_cell = 5;
    baysor::fill_and_check_molecule_input_options(opts.molecules);
    baysor::fill_and_check_prior_input_options(opts.prior, opts.molecules.min_molecules_per_cell);
    const auto data = baysor::load_molecules(preset.transcripts_path, opts.molecules, opts.prior);
    ASSERT_FALSE(data.prior_segmentation.empty());

    const std::string common = "run --xenium '" + bundle +
        "' -m 5 --min-molecules-per-gene 1 --iters 20 --no-checkpoints -t 1 -o '";

    const fs::path legacy = tmp.path / "legacy";
    const auto r = run_cli(tmp, common + legacy.string() + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const std::string text = baysor_test::read_text_file(legacy / "segmentation.csv");
    EXPECT_NE(text.find(",prior_segmentation,is_noise\n"), std::string::npos)
        << text.substr(0, text.find('\n'));
    const auto csv_prior = baysor_test::csv_column(legacy / "segmentation.csv", "prior_segmentation");
    ASSERT_EQ(csv_prior.size(), data.prior_segmentation.size());
    for (std::size_t i = 0; i < csv_prior.size(); ++i) {
        EXPECT_EQ(csv_prior[i], std::to_string(data.prior_segmentation[i])) << "row " << i;
    }

    const fs::path parquet = tmp.path / "parquet";
    const auto pq = run_cli(tmp, common + parquet.string() + "' --output-style parquet");
    ASSERT_EQ(pq.exit_code, 0) << pq.out << pq.err;
    const auto pq_prior = baysor::read_double_column((parquet / "molecules.parquet").string(),
                                                     "prior_segmentation");
    ASSERT_EQ(pq_prior.size(), data.prior_segmentation.size());
    for (std::size_t i = 0; i < pq_prior.size(); ++i) {
        EXPECT_DOUBLE_EQ(pq_prior[i], data.prior_segmentation[i]) << "row " << i;
    }
}

TEST(PlatformCli, DryRunLogsDetectionAndEquivalentArguments) {
    TempDir tmp("platform_dry");
    const auto r = run_cli(tmp, "run --cosmx='" + (kData / "cosmx_atomx").string() + "' --dry-run -o '" +
                                    tmp.file("out") + "'");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    EXPECT_TRUE(contains(r.out, "Detected CosMx AtoMx flat-file export")) << r.out;
    EXPECT_TRUE(contains(r.out, "Equivalent explicit arguments:")) << r.out;
    EXPECT_TRUE(contains(r.out, "coordinate_scale = 0.12028")) << r.out;
}

TEST(PlatformCli, PresetRunEqualsExplicitRun) {
    TempDir tmp("platform_run");
    const fs::path tx = kData / "cosmx_legacy" / "Lung5_Rep1_tx_file.csv";
    const std::string common = " -m 5 --min-molecules-per-gene 1 --iters 20 --no-checkpoints -t 1";
    const auto a = run_cli(tmp, "run --cosmx '" + tx.string() + "'" + common + " -o '" + tmp.file("preset") + "'");
    ASSERT_EQ(a.exit_code, 0) << a.out << a.err;
    // The scales are config keys only, so the explicit equivalent passes them
    // in a config file.
    const auto units = tmp.write("units.toml",
                                 "[molecules]\ncoordinate_scale = 0.18\nz_coordinate_scale = 0.8\n");
    const auto b = run_cli(tmp, "run '" + tx.string() + "' :cell_ID -x x_global_px -y y_global_px -z z -g target "
                                "-c '" + units + "' "
                                "--exclude-genes 'NegPrb*,Negative*,SystemControl*,FalseCode*' "
                                "--prior-segmentation-confidence 0.5 --unassigned-prior-label 0 "
                                "--prior-fov-column fov" + common + " -o '" + tmp.file("explicit") + "'");
    ASSERT_EQ(b.exit_code, 0) << b.out << b.err;
    for (const char* f : {"segmentation.csv", "segmentation_cell_stats.csv", "segmentation_polygons_3d.json"}) {
        const auto pa = baysor_test::read_text_file(tmp.path / "preset" / f);
        EXPECT_FALSE(pa.empty()) << f;
        EXPECT_EQ(pa, baysor_test::read_text_file(tmp.path / "explicit" / f)) << f;
    }
    // Naming the vendor column keeps its FOV column and unassigned label.
    const auto d = run_cli(tmp, "run --cosmx '" + tx.string() + "' :cell_ID" + common + " -o '" +
                                    tmp.file("same_column") + "'");
    ASSERT_EQ(d.exit_code, 0) << d.out << d.err;
    EXPECT_EQ(baysor_test::read_text_file(tmp.path / "same_column" / "segmentation.csv"),
              baysor_test::read_text_file(tmp.path / "preset" / "segmentation.csv"));
    // The log file records the detection.
    EXPECT_TRUE(contains(baysor_test::read_text_file(tmp.path / "preset" / "segmentation_log.log"),
                         "Detected CosMx flat-file export (pre-AtoMx)"));
    // `none` drops the vendor prior; then -s is required.
    const auto c = run_cli(tmp, "run --cosmx '" + tx.string() + "' none" + common + " -o '" + tmp.file("none") + "'");
    EXPECT_EQ(c.exit_code, 1);
    EXPECT_TRUE(contains(c.out + c.err, "Either prior_segmentation or --scale must be provided")) << c.out << c.err;
}

#endif  // !defined(_WIN32) && defined(BAYSOR_CLI_PATH)
