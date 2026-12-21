// Tests for src/utils/{general,options}.cpp and
// include/baysor/utils/{general,julia_int_dict,xoshiro}.h.

#include <gtest/gtest.h>

#include "baysor/cli/run_driver.h"
#include "baysor/data_loading/platform.h"
#include "baysor/utils/general.h"
#include "baysor/utils/julia_int_dict.h"
#include "baysor/utils/options.h"
#include "baysor/utils/strings.h"
#include "baysor/utils/xoshiro.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/bmm_data.h"
#include "baysor/processing/models/component.h"
#include "baysor/processing/distributions/mv_normal.h"
#include "baysor/processing/distributions/categorical_smoothed.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_cov_helpers.h"

using baysor_test::TempDir;

// ============================================================================
// src/utils/general.cpp
// ============================================================================

TEST(Cov1Utils_General, FsampleXoshiro) {
    double w0[] = {0.0, 1.0};
    baysor::Xoshiro256pp rng(1);

    EXPECT_EQ(baysor::fsample(w0, 0, rng), -1);

    // total = 1 and weights[0] = 0, so the while loop body is entered and the
    // second bin (the only one with weight) is returned.
    EXPECT_EQ(baysor::fsample(w0, 2, rng), 1);

    // Deterministic draws stay in range for generic weights.
    double w1[] = {10.0, 1.0, 1.0};
    for (int i = 0; i < 20; ++i) {
        int idx = baysor::fsample(w1, 3, rng);
        ASSERT_GE(idx, 0);
        ASSERT_LT(idx, 3);
    }

    // arr overload from the header.
    const int arr[] = {7, 8, 9};
    const int picked = baysor::fsample(arr, w1, 3, rng);
    EXPECT_GE(picked, 7);
    EXPECT_LE(picked, 9);
}

TEST(Cov1Utils_General, GlobalXoshiroResetIsDeterministic) {
    // Reseeds the global RNG: restore the default stream afterwards so later
    // tests cannot observe this state (order independence).
    baysor_test::GlobalRngGuard rng_guard;
    baysor::reset_global_xoshiro_rng(123);
    double first = baysor::global_xoshiro_rng().rand_float64();
    baysor::reset_global_xoshiro_rng(123);
    double second = baysor::global_xoshiro_rng().rand_float64();
    EXPECT_EQ(first, second);
    EXPECT_GE(first, 0.0);
    EXPECT_LT(first, 1.0);
}

// ============================================================================
// include/baysor/utils/strings.h and the checked sizes
// ============================================================================

TEST(Cov1Utils_Strings, LowerCaseSuffixAndExtension) {
    EXPECT_EQ(baysor::to_lower("Kept-Xenium OME"), "kept-xenium ome");
    EXPECT_EQ(baysor::to_lower(""), "");
    EXPECT_EQ(baysor::to_lower("a1_-/"), "a1_-/");

    EXPECT_TRUE(baysor::ends_with("outs/morphology.xenium", ".xenium"));
    EXPECT_FALSE(baysor::ends_with("outs/morphology.xenium", ".XENIUM"));
    EXPECT_FALSE(baysor::ends_with("x", "yx"));
    EXPECT_TRUE(baysor::ends_with("", ""));

    EXPECT_EQ(baysor::file_extension("a/b/c.OME.TIF"), "tif");
    EXPECT_EQ(baysor::file_extension("/data/sample.csv"), "csv");
    EXPECT_EQ(baysor::file_extension("no_extension"), "");
    EXPECT_EQ(baysor::file_extension("trailing."), "");
}

TEST(Cov1Utils_Format, NumberKeepsTheStreamBytes) {
    // The dry-run and crop texts are compared byte for byte by the tests.
    EXPECT_EQ(baysor::format_number(3.14159265358979, 6), "3.14159");
    EXPECT_EQ(baysor::format_number(3.14159265358979, 10), "3.141592654");
    EXPECT_EQ(baysor::format_number(2.0, 10), "2");
    EXPECT_EQ(baysor::format_number(-0.25, 6), "-0.25");
    EXPECT_EQ(baysor::format_number(1234567.0, 6), "1.23457e+06");
    EXPECT_EQ(baysor::format_number(1e10, 10), "1e+10");
    // The shared snprintf helper accepts one double and keeps its exact bytes.
    EXPECT_EQ(baysor::fmt("%.2f", 1.234), "1.23");
    EXPECT_EQ(baysor::fmt("%g", 1e-5), "1e-05");
    EXPECT_EQ(baysor::fmt("%.0f", 123.0), "123");
}

TEST(Cov1Utils_General, LogLevelNamesMatchTheAcceptedSet) {
    using Level = spdlog::level::level_enum;
    const std::pair<const char*, Level> accepted[] = {
        {"trace", Level::trace},     {"debug", Level::debug},
        {"info", Level::info},       {"warn", Level::warn},
        {"warning", Level::warn},    {"error", Level::err},
        {"critical", Level::critical}, {"off", Level::off},
        {"DEBUG", Level::debug},     {"Warning", Level::warn},
    };
    for (const auto& [name, expected] : accepted) {
        baysor_test::ScopedEnv guard("BAYSOR_LOG_LEVEL", name);
        EXPECT_EQ(baysor::resolve_log_level(), expected) << name;
    }
    for (const char* name : {"", "err", "verbose", "Info2"}) {
        baysor_test::ScopedEnv guard("BAYSOR_LOG_LEVEL", name);
        EXPECT_EQ(baysor::resolve_log_level(), Level::info) << name;
    }
}

TEST(Cov1Utils_General, EnvFlagTruthyValues) {
    // The one truth rule of the hidden switches: 1/true/yes/on, any case.
    const char* name = "BAYSOR_TEST_ENV_FLAG";
    ::unsetenv(name);
    EXPECT_FALSE(baysor::env_flag(name));
    for (const char* value : {"1", "true", "TRUE", "yes", "Yes", "on", "ON"}) {
        ::setenv(name, value, 1);
        EXPECT_TRUE(baysor::env_flag(name)) << value;
    }
    for (const char* value : {"", "0", "false", "no", "off", "2"}) {
        ::setenv(name, value, 1);
        EXPECT_FALSE(baysor::env_flag(name)) << value;
    }
    ::unsetenv(name);
}

TEST(Cov1Utils_General, CheckedSizesThrowOnOverflow) {
    EXPECT_EQ(baysor::checked_add_i64(1, 2, "slots"), 3);
    EXPECT_EQ(baysor::checked_add_i64(0, 0, "slots"), 0);
    EXPECT_THROW(baysor::checked_add_i64(std::numeric_limits<std::int64_t>::max(), 1, "slots"),
                 std::length_error);
    // A negative operand is a caller bug, not a size.
    EXPECT_THROW(baysor::checked_add_i64(5, -1, "slots"), std::length_error);

    EXPECT_EQ(baysor::checked_mul_i64(3, 4, "records"), 12);
    EXPECT_EQ(baysor::checked_mul_i64(0, std::numeric_limits<std::int64_t>::max(), "records"), 0);
    EXPECT_THROW(baysor::checked_mul_i64(std::numeric_limits<std::int64_t>::max(), 2, "records"),
                 std::length_error);
    EXPECT_THROW(baysor::checked_mul_i64(-1, 2, "records"), std::length_error);
}

// ============================================================================
// src/utils/options.cpp
// ============================================================================
TEST(Cov1Utils_Options, ClusterMethodNamesAndDefaults) {
    using baysor::ClusterMethod;
    const std::pair<const char*, ClusterMethod> parsed[] = {
        {"none", ClusterMethod::None},       {" MRf ", ClusterMethod::Mrf},
        {"ica-mrf", ClusterMethod::Mrf},     {"ica_mrf", ClusterMethod::Mrf},
        {"ICA", ClusterMethod::Mrf},
        {"louvain", ClusterMethod::Louvain}, {"LOUVAIN", ClusterMethod::Louvain},
        {"leiden", ClusterMethod::Leiden},
    };
    for (const auto& [name, method] : parsed) EXPECT_EQ(baysor::parse_cluster_method(name), method) << name;
    EXPECT_THROW_MSG(baysor::parse_cluster_method("kmeans"), std::runtime_error, "cluster_method must be one of");

    const struct {
        ClusterMethod method;
        const char* name;
        int n_clusters;
    } methods[] = {
        {ClusterMethod::None, "none", 0},
        {ClusterMethod::Mrf, "mrf", 4},
        {ClusterMethod::Louvain, "louvain", 10},
        {ClusterMethod::Leiden, "leiden", 10},
    };
    for (const auto& m : methods) {
        EXPECT_EQ(baysor::cluster_method_to_string(m.method), m.name);
        EXPECT_EQ(baysor::default_cluster_count(m.method), m.n_clusters) << m.name;
    }
}

TEST(Cov1Utils_Options, DefaultParamValueErrors) {
    // min_molecules_per_cell <= 0 is a hard error.
    EXPECT_THROW_MSG(baysor::default_param_value("confidence_nn_id", 0),
                     std::runtime_error, "min_molecules_per_cell");

    // n_cells_init requires n_molecules.
    EXPECT_THROW(baysor::default_param_value("n_cells_init", 10, 0, -1), std::runtime_error);
    // Unknown parameter name.
    EXPECT_THROW_MSG(baysor::default_param_value("no_such_param", 10, 100, 10),
                     std::runtime_error, "Unknown parameter: no_such_param");
}

TEST(Cov1Utils_Options, DefaultParamValueGeneDrivenBranches) {
    // composition_neighborhood without genes falls back to min_molecules_per_cell.
    EXPECT_EQ(baysor::default_param_value("composition_neighborhood", 10, -1, 0), 10);
    // ... and with genes takes max(min(n_genes/10, 400), min_molecules_per_cell, 3).
    EXPECT_EQ(baysor::default_param_value("composition_neighborhood", 10, -1, 250), 25);
    EXPECT_EQ(baysor::default_param_value("composition_neighborhood", 30, -1, 50), 30);
    // The genes/10 term is capped at 400 for whole-transcriptome panels.
    EXPECT_EQ(baysor::default_param_value("composition_neighborhood", 10, -1, 15150), 400);
    EXPECT_EQ(baysor::default_param_value("composition_neighborhood", 10, -1, 3000), 300);
    // A larger min_molecules_per_cell still wins over the cap.
    EXPECT_EQ(baysor::default_param_value("composition_neighborhood", 500, -1, 15150), 500);
    // No genes: the min_molecules_per_cell fallback is unchanged.
    EXPECT_EQ(baysor::default_param_value("composition_neighborhood", 500, -1, 0), 500);

    // n_cells_init value path.
    EXPECT_EQ(baysor::default_param_value("n_cells_init", 10, 100, -1), 20);
}

TEST(Cov1Utils_Options, FillAndCheckMoleculeInputRejectsNonPositive) {
    baysor::MoleculeInputOptions opts;
    opts.min_molecules_per_cell = 0;
    EXPECT_THROW_MSG(baysor::fill_and_check_molecule_input_options(opts),
                     std::runtime_error, "'min_molecules_per_cell' must be positive");
    EXPECT_THROW_MSG(baysor::fill_and_check_molecule_input_options(opts),
                     std::runtime_error, "-m");

    // A valid option set gets its derived values (the old Options.FillInputOptions).
    baysor::MoleculeInputOptions ok;
    ok.min_molecules_per_cell = 20;
    baysor::fill_and_check_molecule_input_options(ok);
    EXPECT_GT(ok.confidence_nn_id, 0);
}

TEST(Cov1Utils_Options, FillAndCheckPriorInputValidation) {
    // Column type without a column name.
    baysor::PriorInputOptions col;
    col.type = baysor::PriorInputType::Column;
    EXPECT_THROW_MSG(baysor::fill_and_check_prior_input_options(col, 10),
                     std::runtime_error, "non-empty column_name");

    // Image type without a path.
    baysor::PriorInputOptions img;
    img.type = baysor::PriorInputType::Image;
    EXPECT_THROW(baysor::fill_and_check_prior_input_options(img, 10), std::runtime_error);

    // Boundary type without a path.
    baysor::PriorInputOptions bnd;
    bnd.type = baysor::PriorInputType::Boundary;
    EXPECT_THROW_MSG(baysor::fill_and_check_prior_input_options(bnd, 10),
                     std::runtime_error, "non-empty path");

    // Valid column fills the derived min_molecules_per_segment
    // (default_param_value("min_molecules_per_segment", 10) == max(10/4, 2) == 2).
    baysor::PriorInputOptions ok;
    ok.type = baysor::PriorInputType::Column;
    ok.column_name = "cell_id";
    baysor::fill_and_check_prior_input_options(ok, 10);
    EXPECT_EQ(ok.min_molecules_per_segment, 2);

    // None never fills min_molecules_per_segment.
    baysor::PriorInputOptions none;
    baysor::fill_and_check_prior_input_options(none, 10);
    EXPECT_EQ(none.min_molecules_per_segment, 0);
}

TEST(Cov1Utils_Options, FillAndCheckPlottingOptions) {
    baysor::PlottingOptions opts;
    opts.ncv_method = "full";
    baysor::fill_and_check_plotting_options(opts, 10, 250);
    EXPECT_EQ(opts.gene_composition_neighborhood, 25);

    // Without genes the neighbourhood falls back to min_molecules_per_cell.
    baysor::PlottingOptions opts2;
    opts2.ncv_method = "no";
    baysor::fill_and_check_plotting_options(opts2, 12, -1);
    EXPECT_EQ(opts2.gene_composition_neighborhood, 12);

    // Invalid ncv_method.
    baysor::PlottingOptions bad;
    bad.ncv_method = "nope";
    EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(bad, 10, 10), std::runtime_error, "ncv_method");

    // The Julia NCV methods are an error that names the valid values.
    baysor::PlottingOptions legacy;
    legacy.ncv_method = "dense";
    EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(legacy, 10, 10), std::runtime_error,
                     "'fast' (default), 'full' or 'no'");

    // A non-positive min_molecules_per_cell makes the default lookup throw.
    baysor::PlottingOptions zero;
    EXPECT_THROW(baysor::fill_and_check_plotting_options(zero, 0, 10), std::runtime_error);

    // max_z_slices must be at least 1.
    baysor::PlottingOptions bad_z;
    bad_z.max_z_slices = 0;
    EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(bad_z, 10, 10),
                     std::runtime_error, "max_z_slices");
}

// ----------------------------------------------------------------------------
// load_config / save_params_toml
// ----------------------------------------------------------------------------

TEST(Cov1Utils_Options, LoadConfigMissingFileThrows) {
    EXPECT_THROW_MSG(baysor::load_config("/nonexistent/dir/config.toml"),
                     std::runtime_error, "Cannot open config file");
    // Empty path returns defaults without touching the filesystem: absent keys
    // keep their defaults (matching Julia, where missing TOML keys fall back
    // to the @option defaults).
    auto defaults = baysor::load_config("");
    EXPECT_EQ(defaults.molecules.x_col, "x");
    EXPECT_DOUBLE_EQ(defaults.molecules.min_qv, -1.0);
    EXPECT_EQ(defaults.segmentation.iters, 500);        // default cap
    EXPECT_TRUE(defaults.segmentation.iters_auto);      // key absent -> automatic
}

TEST(Cov1Utils_Options, LoadConfigDataSectionAndTypedValues) {
    TempDir dir("cov1_utils");
    const auto path = dir.write("cfg.toml",
        "# comment line\n"
        "\n"
        "[DATA]\n"
        "x = 'pos_x'\n"
        "y = \"pos_y\"\n"
        "gene = \"feature\"\n"
        "min_molecules_per_gene = 2\n"
        "min_molecules_per_cell = 5\n"
        "min_qv = 10.5\n"
        "force_2d = 1\n"
        "\n"
        "[segmentation]\n"
        "scale = 25.0\n"
        "scale_std = 10%\n"
        "cluster_method = \"louvain\"\n"
        "estimate_scale_from_centers = true\n"
        "unassigned_prior_label = \"EMPTY\"\n"
        "\n"
        "[prior]\n"
        "type = \"column\"\n"
        "column_name = \"cell\"\n"
        "estimate_scale_from_prior = false\n"
        "\n"
        "[plotting]\n"
        "gene_composition_neigborhood = 15\n"
        "gene_composition_neighborhood = 25\n"
        "max_z_slices = 20\n"
        "polygon_style = \"strict\"\n"
        "ncv_method = \"full\"\n");

    auto opts = baysor::load_config(path);

    // [data] section (header is lowercased) applies molecule keys.
    EXPECT_EQ(opts.molecules.x_col, "pos_x");
    EXPECT_EQ(opts.molecules.y_col, "pos_y");
    EXPECT_EQ(opts.molecules.gene_col, "feature");
    EXPECT_EQ(opts.molecules.min_molecules_per_gene, 2);
    // Well-formed int/float values parse (unparsable ones now raise an error,
    // see ConfigValues below).
    EXPECT_EQ(opts.molecules.min_molecules_per_cell, 5);
    EXPECT_DOUBLE_EQ(opts.molecules.min_qv, 10.5);
    // force_2d = "1" parses as true.
    EXPECT_TRUE(opts.molecules.force_2d);

    EXPECT_DOUBLE_EQ(opts.segmentation.scale, 25.0);
    EXPECT_EQ(opts.segmentation.scale_std, "10%");
    EXPECT_EQ(opts.segmentation.cluster_method, baysor::ClusterMethod::Louvain);
    // n_clusters is filled with the method's default after the CLI method is
    // known (main.cpp), not by load_config (CLI-3).
    EXPECT_EQ(opts.segmentation.n_clusters, 0);
    // Backward-compatible keys from [segmentation]: the value maps onto
    // estimate_scale_from_prior, which the [prior] section below then
    // overwrites to false.
    EXPECT_EQ(opts.prior.unassigned_label, "EMPTY");
    // [prior] section wins afterwards.
    EXPECT_EQ(opts.prior.type, baysor::PriorInputType::Column);
    EXPECT_EQ(opts.prior.column_name, "cell");
    EXPECT_FALSE(opts.prior.estimate_scale_from_prior);

    // [plotting]: both spellings parsed, correct one wins.
    EXPECT_EQ(opts.plotting.gene_composition_neighborhood, 25);
    EXPECT_EQ(opts.plotting.max_z_slices, 20);
    EXPECT_EQ(opts.plotting.polygon_style, "strict");
    EXPECT_EQ(opts.plotting.ncv_method, "full");

    // An explicit n_clusters in the config is kept (the CLI only fills the
    // default of the method).
    const auto explicit_count = dir.write("count.toml",
        "[segmentation]\ncluster_method = \"louvain\"\nn_clusters = 6\n");
    EXPECT_EQ(baysor::load_config(explicit_count).segmentation.n_clusters, 6);
}

// RUNCTL-6: a '#' inside a quoted value is part of the value; a comment after it is not; a value with an
// opening quote and no closing one is an error.
TEST(Cov1Utils_Options, LoadConfigHashInsideQuotes) {
    TempDir dir("cov1_utils");
    const auto opts = baysor::load_config(dir.write("hash.toml",
        "[data]\n"
        "exclude_genes = \"BLANK#1,Neg*\"  # controls\n"
        "[prior]\n"
        "type = 'image' # a mask\n"
        "path = \"/data/run#2/cells.tif\"\n"));
    EXPECT_EQ(opts.molecules.exclude_genes, "BLANK#1,Neg*");
    EXPECT_EQ(opts.prior.type, baysor::PriorInputType::Image);
    EXPECT_EQ(opts.prior.path, "/data/run#2/cells.tif");
    EXPECT_THROW_MSG(baysor::load_config(dir.write("open.toml", "[prior]\npath = \"/data/run\n")),
                     std::runtime_error, "no closing quote");
}

TEST(Cov1Utils_Options, LoadConfigPriorTypes) {
    TempDir dir("cov1_utils");
    const auto img = baysor::load_config(dir.write("img.toml", "[prior]\ntype = \"IMAGE\"\npath = \"mask.tiff\"\n"));
    EXPECT_EQ(img.prior.type, baysor::PriorInputType::Image);
    EXPECT_EQ(img.prior.path, "mask.tiff");

    const auto bnd = baysor::load_config(dir.write(
        "bnd.toml", "[prior]\ntype = \"boundary\"\npath = \"b.csv\"\nmin_molecules_per_segment = 7\n"));
    EXPECT_EQ(bnd.prior.type, baysor::PriorInputType::Boundary);
    EXPECT_EQ(bnd.prior.min_molecules_per_segment, 7);

    const auto none = baysor::load_config(dir.write("none.toml", "[prior]\ntype = \"none\"\n"));
    EXPECT_EQ(none.prior.type, baysor::PriorInputType::None);
}

TEST(Cov1Utils_Options, LoadConfigBooleanParsing) {
    TempDir dir("cov1_utils");
    // "true"/"false" cover both accepting branches of the TOML bool parser;
    // unrecognised bool text now raises an error instead of silently keeping
    // the default (see ConfigValues below).
    const auto path = dir.write("bools.toml",
        "[molecules]\n"
        "force_2d = true\n"
        "[segmentation]\n"
        "estimate_scale_from_centers = false\n");
    auto opts = baysor::load_config(path);
    EXPECT_TRUE(opts.molecules.force_2d); // "true" branch of the bool parser
    // "false" branch: [segmentation]'s backward-compatible
    // estimate_scale_from_centers key maps onto estimate_scale_from_prior.
    EXPECT_FALSE(opts.prior.estimate_scale_from_prior);
}

TEST(Cov1Utils_Options, SaveParamsTomlRoundtripAndError) {
    baysor::RunOptions opts;
    opts.molecules.x_col = "x_location";
    opts.molecules.y_col = "y_location";
    opts.molecules.z_col = "z_location";
    opts.molecules.gene_col = "feature_name";
    opts.molecules.qv_col = "qv";
    opts.molecules.force_2d = true;
    opts.molecules.min_molecules_per_gene = 3;
    opts.molecules.exclude_genes = "Blank*";
    opts.molecules.min_molecules_per_cell = 12;
    opts.molecules.confidence_nn_id = 7;
    opts.molecules.min_qv = 20.0;
    opts.molecules.x_min = 0.0;
    opts.molecules.x_max = 100.0;
    opts.molecules.y_min = -5.0;
    opts.molecules.y_max = 50.0;
    opts.molecules.z_min = -1.0;
    opts.molecules.z_max = 1.0;
    opts.prior.type = baysor::PriorInputType::Column;
    opts.prior.path = "some_path";
    opts.prior.column_name = "cell_id";
    opts.prior.unassigned_label = "UNASSIGNED";
    opts.prior.min_molecules_per_segment = 4;
    opts.prior.estimate_scale_from_prior = false;
    opts.segmentation.scale = 30.0;
    opts.segmentation.scale_std = "50%";
    opts.segmentation.cluster_method = baysor::ClusterMethod::Leiden;
    opts.segmentation.n_clusters = 12;
    opts.segmentation.cluster_resolution = 0.5;
    opts.segmentation.cluster_graph_k = 11;
    opts.segmentation.cluster_n_dims = 7;
    opts.segmentation.cluster_basis_sample_size = 1234;
    opts.segmentation.prior_segmentation_confidence = 0.4;
    baysor::parse_iters_spec("250", opts.segmentation);
    opts.segmentation.n_cells_init = 60;
    opts.plotting.gene_composition_neighborhood = 33;
    opts.plotting.max_z_slices = 42;
    opts.plotting.polygon_style = "compact";
    opts.plotting.ncv_method = "no";

    TempDir dir("cov1_utils");
    const auto out = dir.file("params.toml");
    baysor::save_params_toml(opts, "baysor run -d data.csv", out);

    const std::string content = baysor_test::read_text_file(out);

    EXPECT_NE(content.find("# CLI params: `baysor run -d data.csv`"), std::string::npos);
    EXPECT_NE(content.find("[molecules]"), std::string::npos);
    EXPECT_NE(content.find("x = \"x_location\""), std::string::npos);
    EXPECT_NE(content.find("force_2d = true"), std::string::npos);
    EXPECT_NE(content.find("exclude_genes = \"Blank*\""), std::string::npos);
    EXPECT_NE(content.find("min_qv = 20"), std::string::npos);
    EXPECT_NE(content.find("type = \"column\""), std::string::npos);
    EXPECT_NE(content.find("unassigned_label = \"UNASSIGNED\""), std::string::npos);
    EXPECT_NE(content.find("estimate_scale_from_prior = false"), std::string::npos);
    EXPECT_NE(content.find("cluster_method = \"leiden\""), std::string::npos);
    EXPECT_NE(content.find("scale_std = \"50%\""), std::string::npos);
    EXPECT_NE(content.find("ncv_method = \"no\""), std::string::npos);

    // Roundtrip: everything we wrote comes back through load_config.
    auto back = baysor::load_config(out);
    EXPECT_EQ(back.molecules.x_col, "x_location");
    EXPECT_EQ(back.molecules.gene_col, "feature_name");
    EXPECT_TRUE(back.molecules.force_2d);
    EXPECT_EQ(back.molecules.min_molecules_per_gene, 3);
    EXPECT_EQ(back.molecules.min_molecules_per_cell, 12);
    EXPECT_DOUBLE_EQ(back.molecules.min_qv, 20.0);
    EXPECT_DOUBLE_EQ(back.molecules.x_max, 100.0);
    EXPECT_DOUBLE_EQ(back.molecules.y_min, -5.0);
    EXPECT_EQ(back.prior.type, baysor::PriorInputType::Column);
    EXPECT_EQ(back.prior.column_name, "cell_id");
    EXPECT_EQ(back.prior.unassigned_label, "UNASSIGNED");
    EXPECT_EQ(back.prior.min_molecules_per_segment, 4);
    EXPECT_FALSE(back.prior.estimate_scale_from_prior);
    EXPECT_DOUBLE_EQ(back.segmentation.scale, 30.0);
    EXPECT_EQ(back.segmentation.cluster_method, baysor::ClusterMethod::Leiden);
    EXPECT_EQ(back.segmentation.n_clusters, 12);
    EXPECT_EQ(back.segmentation.iters, 250);
    EXPECT_FALSE(back.segmentation.iters_auto);
    EXPECT_EQ(back.plotting.max_z_slices, 42);
    EXPECT_EQ(back.plotting.polygon_style, "compact");
    EXPECT_EQ(back.plotting.ncv_method, "no");

    // The prior-type switch in save_params_toml covers every enum value.
    const struct {
        baysor::PriorInputType type;
        const char* label;
    } kTypes[] = {
        {baysor::PriorInputType::None, "none"},
        {baysor::PriorInputType::Image, "image"},
        {baysor::PriorInputType::Boundary, "boundary"},
    };
    int i = 0;
    for (const auto& t : kTypes) {
        baysor::RunOptions o;
        o.prior.type = t.type;
        const auto p = dir.file("type_" + std::to_string(i++) + ".toml");
        baysor::save_params_toml(o, "cmd", p);
        EXPECT_NE(baysor_test::read_text_file(p).find(std::string("type = \"") + t.label + "\""),
                  std::string::npos) << t.label;
    }

    // Error path: unwritable destination.
    EXPECT_THROW_MSG(baysor::save_params_toml(opts, "cmd", dir.file("no_such_dir/params.toml")),
                     std::runtime_error, "cannot open");
}

TEST(Cov1Utils_Options, ShippedConfigsLoadValidateAndMatchDefaults) {
    const std::filesystem::path dir =
        std::filesystem::path(BAYSOR_SOURCE_DIR) / "configs";
    int n_configs = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() != ".toml") continue;
        ++n_configs;
        const std::string path = entry.path().string();
        baysor::RunOptions opts;
        ASSERT_NO_THROW(opts = baysor::load_config(path)) << path;
        // The value checks a run applies reject unknown values in a shipped
        // config (for example a bad polygon_style, ncv_method, chunks limit or
        // scale_std). The template's min_molecules_per_cell = 0 means "required
        // on the command line", so validate a copy with a positive value.
        baysor::RunOptions checked = opts;
        if (checked.molecules.min_molecules_per_cell <= 0)
            checked.molecules.min_molecules_per_cell = 1;
        EXPECT_NO_THROW(baysor::fill_and_check_molecule_input_options(checked.molecules)) << path;
        EXPECT_NO_THROW(baysor::fill_and_check_prior_input_options(
            checked.prior, checked.molecules.min_molecules_per_cell)) << path;
        EXPECT_NO_THROW(baysor::fill_and_check_plotting_options(
            checked.plotting, checked.molecules.min_molecules_per_cell, 1000)) << path;
        EXPECT_NO_THROW(baysor::parse_scale_std(checked.segmentation.scale_std, 1.0)) << path;
        EXPECT_NO_THROW(baysor::check_run_options(checked)) << path;
    }
    EXPECT_EQ(n_configs, 5);

    const auto example = baysor::load_config((dir / "example_config.toml").string());
    EXPECT_EQ(baysor::params_toml_string(example, ""),
              baysor::params_toml_string(baysor::RunOptions{}, ""));
}

// ============================================================================
// Xenium manifests (src/data_loading/platform.cpp)
// ============================================================================

TEST(Cov1Utils_Xenium, ManifestResolution) {
    TempDir dir("cov1_utils");
    EXPECT_TRUE(baysor::is_xenium_manifest(dir.file("experiment.xenium")));
    EXPECT_FALSE(baysor::is_xenium_manifest(dir.file("transcripts.parquet")));

    // No transcripts file next to the manifest -> error.
    EXPECT_THROW_MSG(baysor::xenium_transcripts_beside(dir.file("experiment.xenium")),
                     std::runtime_error, "Could not locate transcripts.parquet");

    // Only transcripts.csv.gz present -> fallback is used.
    dir.write("transcripts.csv.gz", "stub");
    EXPECT_EQ(baysor::xenium_transcripts_beside(dir.file("experiment.xenium")),
              dir.file("transcripts.csv.gz"));

    // transcripts.parquet wins when both exist; an uncompressed table is found too.
    dir.write("transcripts.parquet", "stub");
    EXPECT_EQ(baysor::xenium_transcripts_beside(dir.file("experiment.xenium")),
              dir.file("transcripts.parquet"));
    std::filesystem::remove(dir.file("transcripts.parquet"));
    std::filesystem::remove(dir.file("transcripts.csv.gz"));
    dir.write("transcripts.csv", "x,y,gene\n");
    EXPECT_EQ(baysor::xenium_transcripts_beside(dir.file("experiment.xenium")),
              dir.file("transcripts.csv"));
}

// ============================================================================
// include/baysor/utils/julia_int_dict.h
// ============================================================================

TEST(Cov1Utils_JuliaIntDict, GrowAndCollisionProbing) {
    baysor::JuliaIntDoubleDict dict;
    EXPECT_EQ(dict.size(), 0);

    // 100 distinct keys must force multiple grow() cycles and, by the
    // pigeonhole principle over the 16-slot initial table, probe past
    // occupied slots (linear probing) along the way.
    for (int i = 0; i < 100; ++i) dict.add(i, 1.0);
    EXPECT_EQ(dict.size(), 100);

    int seen = 0;
    double total = 0.0;
    dict.for_each([&](int key, double value) {
        ++seen;
        total += value;
        EXPECT_GE(key, 0);
        EXPECT_LT(key, 100);
    });
    EXPECT_EQ(seen, 100);
    EXPECT_DOUBLE_EQ(total, 100.0);

    // Adding an existing key accumulates instead of inserting.
    dict.add(50, 2.5);
    EXPECT_EQ(dict.size(), 100);
    double v50 = -1.0;
    dict.for_each([&](int key, double value) {
        if (key == 50) v50 = value;
    });
    EXPECT_DOUBLE_EQ(v50, 3.5);

    // Negative keys work too (julia hash on sign-extended values).
    dict.add(-7, 4.0);
    EXPECT_EQ(dict.size(), 101);

    dict.clear();
    EXPECT_EQ(dict.size(), 0);
    seen = 0;
    dict.for_each([&](int, double) { ++seen; });
    EXPECT_EQ(seen, 0);
}

TEST(Cov1Utils_JuliaIntDict, EStep3DCoversBmmInstance) {
    // The 3-D E-step instantiates JuliaIntDoubleDict::for_each inside
    // expect_dirichlet_spatial<3>; exercise it through the public template.
    using AdjList = baysor::AdjList<>;
    using baysor::BmmData;
    using baysor::CategoricalSmoothed;
    using baysor::Component;
    using baysor::MvNormal;
    using baysor::ShapePrior;

    BmmData<3> data;
    data.position_data.resize(3, 6);
    data.position_data <<
        0.0, 0.1, 10.0, 10.1, 20.0, 20.1,
        0.0, 0.0,  0.0,  0.0,  0.0,  0.0,
        0.0, 0.1,  0.0,  0.1,  0.0,  0.1;
    data.composition_data = {0, 0, 1, 1, 0, 1};
    data.confidence.assign(6, 1.0);

    const int edge_src[] = {0, 1, 3, 4};
    const int edge_dst[] = {1, 2, 4, 5};
    const double edge_wt[] = {1.0, 1.0, 1.0, 1.0};
    data.adj_list = baysor_test::as_graph(AdjList::from_edge_list(edge_src, edge_dst, edge_wt, 4, 6));

    ShapePrior<3> prior;
    prior.std_values << 0.25, 0.25, 0.25;
    prior.std_value_stds << 0.05, 0.05, 0.05;
    prior.n_samples = 3;

    const Eigen::Matrix3d sigma = Eigen::Matrix3d::Identity() * 0.05;
    const Eigen::Vector3d centers[] = {
        (Eigen::Vector3d() << 0.05, 0.0, 0.05).finished(),
        (Eigen::Vector3d() << 10.05, 0.0, 0.05).finished(),
        (Eigen::Vector3d() << 20.05, 0.0, 0.05).finished()
    };
    for (int ci = 0; ci < 3; ++ci) {
        MvNormal<3> pos_params(centers[ci], sigma);
        CategoricalSmoothed comp_params(2);
        data.components.emplace_back(pos_params, comp_params, prior, ci + 1);
    }
    data.assignment = {1, 1, 2, 2, 3, 3};
    data.noise_position_density = 1e-6;
    data.noise_density = 1e-6;
    data.prior_seg_confidence = 0.2;
    data.cluster_penalty_mult = 0.25;
    data.use_gene_smoothing = true;
    data.mrf_strength = 0.1;

    auto stats = baysor::expect_dirichlet_spatial<3>(data, /*stochastic=*/false);

    // Candidate components come only from direct graph neighbours. Molecules
    // 3 and 4 (0-based 2, 3) sit at the end of their chains, so their only
    // candidate is the far-away component across the gap; its position
    // density underflows to zero and they fall to noise. Everything else
    // stays with its own spatial group.
    EXPECT_EQ(data.assignment, (std::vector<int>{1, 1, 0, 0, 3, 3}));
    EXPECT_EQ(stats.n_changed, 2);
}

TEST(Cov1Utils_Config, UnknownKeyAndSectionAreErrors) {
    TempDir dir("robust_cfg");
    // Julia-era dashed key: an error with a did-you-mean.
    const std::string dashed = dir.write("dashed.toml",
        "[Data]\nmin-molecules-per-cell = 20\nscale = 4\n");
    EXPECT_THROW_MSG(baysor::load_config(dashed), std::runtime_error,
                     "Unknown config key 'min-molecules-per-cell'");
    EXPECT_THROW_MSG(baysor::load_config(dashed), std::runtime_error,
                     "did you mean 'min_molecules_per_cell'");

    // Unknown section names the closest known one.
    const std::string bad_section = dir.write("badsec.toml", "[segmentationx]\nscale = 4\n");
    EXPECT_THROW_MSG(baysor::load_config(bad_section), std::runtime_error,
                     "Unknown config section [segmentationx]");

    // A valid config passes.
    const std::string valid = dir.write("valid.toml",
        "threads = 2\n"
        "[molecules]\nmin_molecules_per_cell = 20\n"
        "[segmentation]\nscale = 4\n");
    auto valid_sink = std::make_shared<baysor_test::CapturingSink>();
    {
        baysor_test::LoggerGuard guard(valid_sink);
        EXPECT_NO_THROW(baysor::load_config(valid));
        EXPECT_EQ(valid_sink->data(), "") << valid_sink->data();
    }
}

TEST(Cov1Utils_Config, ParamsDumpMemoryLimitRoundTripsExactly) {
    // CLI3-3: the dump wrote non-GiB limits rounded to 0.001 GiB, so rerunning
    // from the dump planned with another limit.
    TempDir dir("config_memory_roundtrip");
    int i = 0;
    for (const std::int64_t bytes : {std::int64_t{1500} << 20, std::int64_t{512} << 20,
                                     std::int64_t{6} << 30, std::int64_t{123456789}}) {
        baysor::RunOptions opts;
        opts.chunks.memory_limit = bytes;
        const std::string text = baysor::params_toml_string(opts, "baysor run");
        const std::string path = dir.write("p" + std::to_string(i++) + ".toml", text);
        EXPECT_EQ(baysor::load_config(path).chunks.memory_limit, bytes) << text;
    }
    baysor::RunOptions opts;
    opts.chunks.memory_limit = std::int64_t{1500} << 20;
    EXPECT_NE(baysor::params_toml_string(opts, "baysor run").find("memory_limit = \"1500M\""),
              std::string::npos);
}

TEST(Cov1Utils_Config, MalformedLinesAreRejected) {
    TempDir dir("config_malformed");
    const struct {
        std::string text;
        std::string expect;
    } cases[] = {
        {"[molecules]\nexclude_genes \"Blank*\"\n",
         "Invalid config line 2 'exclude_genes \"Blank*\"': expected [table] or key = value"},
        {"[molecules]\nmin_molecules_per_gene: 5\n",
         "Invalid config line 2 'min_molecules_per_gene: 5': expected [table] or key = value"},
        {"[molecules\nscale = 4\n",
         "Invalid config line 1 '[molecules': expected [table] or key = value"},
    };
    int i = 0;
    for (const auto& c : cases) {
        const std::string path = dir.write("bad" + std::to_string(i++) + ".toml", c.text);
        EXPECT_THROW_MSG(baysor::load_config(path), std::runtime_error, c.expect);
    }
}

// ----------------------------------------------------------------------------
// Config value parsing (moved from test_bugfix_config_ints.cpp and
// test_config_errors.cpp; the suites moved and were renamed).
// ----------------------------------------------------------------------------

namespace {

baysor::RunOptions load_config_text(const std::string& content) {
    baysor_test::TempDir dir("config_text");
    return baysor::load_config(dir.write("cfg.toml", content));
}

}  // namespace

TEST(ConfigValues, IntegralFloatsAndDigitSeparatorsAreAccepted) {
    const std::pair<const char*, int> int_cases[] = {
        {"50.0", 50}, {"1e2", 100}, {"1_000", 1000},
    };
    for (const auto& [value, expected] : int_cases) {
        const auto opts = load_config_text(std::string("[molecules]\nmin_molecules_per_cell = ") + value + "\n");
        EXPECT_EQ(opts.molecules.min_molecules_per_cell, expected) << value;
    }
    // The separator grammar applies to float keys as well.
    EXPECT_DOUBLE_EQ(load_config_text("[molecules]\nx_min = 1_234.5\n").molecules.x_min, 1234.5);
}

TEST(ConfigValues, RemovedChunkAndComponentKeysAreRejected) {
    // Keys of options removed after cpp-0.9.0 are unknown keys, not aliases:
    // the error names the key.
    const struct {
        const char* toml;
        const char* key;
    } cases[] = {
        {"[chunks]\nscratch = \"/tmp/scratch\"\n", "scratch"},
        {"[chunks]\nenabled = false\n", "enabled"},
        {"[chunks]\ntarget = 0.8\n", "target"},
        {"[chunks]\nprior_cells = false\n", "prior_cells"},
        {"[sections]\nmask = false\n", "mask"},
    };
    for (const auto& c : cases) {
        EXPECT_THROW_MSG(load_config_text(c.toml), std::runtime_error,
                         std::string("Unknown config key '") + c.key + "'");
    }
}

TEST(ConfigValues, ChunkSizeIsAConfigKeyNotACliFlag) {
    // The chunk size is [chunks] molecules only: the CLI flag is gone, and
    // the config key still parses.
    const auto opts = load_config_text("[chunks]\nmolecules = 1234\n");
    EXPECT_EQ(opts.chunks.molecules, 1234);
    baysor_test::TempDir tmp("chunk_size_flag");
    const auto r = baysor_test::cli::run_cli(
        tmp, "run '" + tmp.write("m.csv", "x,y,gene\n0,0,G1\n") + "' -s 5 -m 1 --chunk-size 1000");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.all().find("--chunk-size"), std::string::npos) << r.all();
}

TEST(ConfigValues, ChunkHaloIsAConfigKeyNotACliFlag) {
    const auto opts = load_config_text("[chunks]\nhalo = 25.5\n");
    EXPECT_DOUBLE_EQ(opts.chunks.halo, 25.5);
    baysor_test::TempDir tmp("chunk_halo_flag");
    const auto r = baysor_test::cli::run_cli(
        tmp, "run '" + tmp.write("m.csv", "x,y,gene\n0,0,G1\n") + "' -s 5 -m 1 --chunk-halo 25");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.all().find("--chunk-halo"), std::string::npos) << r.all();
}

TEST(ConfigValues, NoChunksFlagAndKeyAreRemoved) {
    baysor_test::TempDir tmp("no_chunks_removed");
    const auto r = baysor_test::cli::run_cli(
        tmp, "run '" + tmp.write("m.csv", "x,y,gene\n0,0,G1\n") + "' -s 5 -m 1 --no-chunks");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.all().find("--no-chunks"), std::string::npos) << r.all();
}

TEST(ConfigValues, ChunkTargetFlagIsRemoved) {
    baysor_test::TempDir tmp("chunk_target_removed");
    const auto r = baysor_test::cli::run_cli(
        tmp, "run '" + tmp.write("m.csv", "x,y,gene\n0,0,G1\n") + "' -s 5 -m 1 --chunk-target 1");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.all().find("--chunk-target"), std::string::npos) << r.all();
}

TEST(ConfigValues, NoChunkPriorCellsFlagIsRemoved) {
    baysor_test::TempDir tmp("chunk_prior_cells_removed");
    const auto r = baysor_test::cli::run_cli(
        tmp, "run '" + tmp.write("m.csv", "x,y,gene\n0,0,G1\n") + "' -s 5 -m 1 --no-chunk-prior-cells");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.all().find("--no-chunk-prior-cells"), std::string::npos) << r.all();
}

TEST(ConfigValues, NonIntegralOutOfRangeAndMalformedValuesAreRejected) {
    const struct {
        std::string section, key, value;
    } cases[] = {
        {"molecules", "min_molecules_per_cell", "50.5"},
        {"segmentation", "n_clusters", "2147483648.0"},  // one past INT_MAX
        {"molecules", "min_molecules_per_cell", "1__000"},  // separators must sit between digits
    };
    for (const auto& c : cases) {
        EXPECT_THROW_MSG(load_config_text("[" + c.section + "]\n" + c.key + " = " + c.value + "\n"),
                         std::runtime_error,
                         "Invalid value '" + c.value + "' for config key '" + c.key + "': expected an integer");
    }
}

// Values that fail to parse raise a clear error naming the key, the value and
// the expected type.
TEST(ConfigValues, UnparsableValuesNameKeyValueAndType) {
    // `12abc`: std::stoi would return 12, but Julia's TOML parser rejects it.
    const struct {
        const char* toml;
        std::vector<std::string> expected;  // substrings of the error message
    } cases[] = {
        {"[molecules]\nmin_molecules_per_cell = notanint\n",
         {"min_molecules_per_cell", "notanint", "integer"}},
        {"[segmentation]\niters = 12abc\n", {"iters", "12abc", "integer"}},
        {"[segmentation]\nn_clusters = 99999999999\n", {"n_clusters", "99999999999", "integer"}},
        {"[molecules]\nmin_qv = notafloat\n", {"min_qv", "notafloat", "number"}},
        {"[segmentation]\nestimate_scale_from_centers = bogus\n",
         {"estimate_scale_from_centers", "bogus", "boolean"}},
        {"[prior]\ntype = \"bogus\"\n", {"'type'", "bogus", "'column'", "'boundary'"}},
    };
    for (const auto& c : cases) {
        bool threw = false;
        try {
            (void)load_config_text(c.toml);
        } catch (const std::runtime_error& e) {
            threw = true;
            for (const auto& part : c.expected) {
                EXPECT_NE(std::string(e.what()).find(part), std::string::npos) << e.what();
            }
        }
        EXPECT_TRUE(threw) << "silently kept the default: " << c.toml;
    }
}
