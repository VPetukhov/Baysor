#include <gtest/gtest.h>
#include <tiffio.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>

#include "baysor/data_loading/data.h"
#include "baysor/data_loading/platform.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/utils/jpeg2000.h"
#include "test_cov_helpers.h"

namespace fs = std::filesystem;
using baysor_test::TempDir;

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
    auto opts = baysor::load_config(tmp.write("c.toml", "[molecules]\nz_coordinate_scale = 0.8\n"), true);
    EXPECT_DOUBLE_EQ(opts.molecules.z_coordinate_scale, 0.8);
    EXPECT_NE(baysor::params_toml_string(opts, "cmd").find("z_coordinate_scale = 0.8\n"), std::string::npos);
}

TEST(StreamingCsv, BatchBoundaryValidationProjectionAndPriorOrdering) {
    TempDir tmp("stream_csv");
    // The invalid coordinate and exponent are beyond the 8 MiB batch boundary.
    // An unused text column must not be materialised past the current batch.
    std::ofstream f(tmp.file("t.csv"));
    f << "x,y,z,gene,qv,cell,fov,confidence,cluster,nuclei_probs,unused\n";
    for (int i = 0; i < 130000; ++i) f << "999,999,0,A,30,0,1,1,1,0.3," << std::string(65, 'x') << '\n';
    f << "bad,0,0,A,30,0,1,1,1,0.3,x\n";
    f << "1e+01,0,1,A,30,10,2,0.7,2,0.4,x\n";
    f << "11,0,2,A,10,10,2,0.7,2,0.4,x\n"; // QV rejection
    f << "12,0,3,Blank-1,30,2,2,0.7,2,0.4,x\n";
    f << "13,0,4,Blank-1,30,10,2,0.7,2,0.4,x\n";
    f << "14,0,5,Rare,30,10,2,0.7,2,0.4,x\n";
    f << "15,0,6,A,30,10,2,0.7,2,0.4,x\n";
    f.close();
    baysor::MoleculeInputOptions m;
    m.x_max = 20; m.min_qv = 20; m.exclude_genes = "Blank-*"; m.min_molecules_per_gene = 2;
    baysor::PriorInputOptions p;
    p.type = baysor::PriorInputType::Column; p.column_name = "cell"; p.fov_column = "fov";
    p.min_molecules_per_segment = 4; // count includes the excluded/rare genes
    const auto d = baysor::load_molecules(tmp.file("t.csv"), m, p);
    EXPECT_EQ(d.x, (std::vector<double>{10, 15}));
    EXPECT_EQ(d.z, (std::vector<double>{1, 6}));
    EXPECT_EQ(d.gene_names, (std::vector<std::string>{"A"}));
    EXPECT_EQ(d.prior_segmentation, (std::vector<int>{1, 1})); // sorted "2_10" before "2_2"
    EXPECT_EQ(d.cluster, (std::vector<int>{2, 2}));
    EXPECT_EQ(d.confidence, (std::vector<double>{0.7, 0.7}));
    EXPECT_EQ(d.nuclei_probs, (std::vector<double>{0.4, 0.4}));
}

TEST(StreamingCsv, GeneFilteringKeepsLegacyZCollapseOrder) {
    TempDir tmp("csv_z_order");
    const auto path = tmp.write("t.csv", "x,y,z,gene\n1,1,0,A\n2,2,0,A\n3,3,1,Blank-1\n");
    baysor::MoleculeInputOptions m;
    m.exclude_genes = "Blank-*";
    m.min_molecules_per_gene = 1;
    const auto d = baysor::load_molecules(path, m);
    EXPECT_EQ(d.z, (std::vector<double>{0, 0})); // collapse precedes gene filtering, as before
}

TEST(StreamingCsv, LateTextTranscriptIdsAreIgnoredEvenOutsideCrop) {
    TempDir tmp("csv_late_ids");
    std::ofstream f(tmp.file("t.csv"));
    f << "x,y,gene,transcript_id,unused\n1,1,A,42,x\n2,2,A,43,x\n";
    for (int i = 0; i < 140000; ++i) f << "999,999,A,123," << std::string(65, 'x') << '\n';
    f << "999,999,A,ENST000001,x\n";
    f.close();
    baysor::MoleculeInputOptions m;
    m.x_max = 10;
    m.min_molecules_per_gene = 1;
    const auto d = baysor::load_molecules(tmp.file("t.csv"), m);
    EXPECT_EQ(d.n_molecules(), 2);
    EXPECT_TRUE(d.source_transcript_id.empty());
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
