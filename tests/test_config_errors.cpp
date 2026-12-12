// Config values that fail to parse raise a clear error naming the key, the
// value and the expected type; absent keys keep their defaults. Integer-key
// forms (integral floats, digit separators) are in test_bugfix_config_ints.cpp.

#include <gtest/gtest.h>

#include "baysor/utils/options.h"

#include <stdexcept>
#include <string>
#include <vector>

#include "test_cov_helpers.h"

namespace {

using TempDir = baysor_test::TempDir;

// Load `content` as a TOML config; return the runtime_error message, or an
// empty string if load_config did not throw.
std::string config_error(const std::string& content) {
    TempDir dir("bug3_cfg");
    const auto path = dir.write("cfg.toml", content);
    try {
        (void)baysor::load_config(path);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return std::string();
}

} // namespace

TEST(Bug3_ConfigErrors, UnparsableValuesNameKeyValueAndType) {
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
        const std::string msg = config_error(c.toml);
        ASSERT_FALSE(msg.empty()) << "silently kept the default: " << c.toml;
        for (const auto& part : c.expected) {
            EXPECT_NE(msg.find(part), std::string::npos) << msg;
        }
    }
}

TEST(Bug3_ConfigErrors, ValidConfigAndMissingKeysStillUseDefaults) {
    // Keys that are absent keep their defaults (matching Julia, where missing
    // TOML keys fall back to the @option defaults), and well-formed values
    // keep parsing.
    TempDir dir("bug3_cfg");
    const auto path = dir.write("ok.toml",
        "[molecules]\nmin_molecules_per_cell = 7\n");
    const auto opts = baysor::load_config(path);
    EXPECT_EQ(opts.molecules.min_molecules_per_cell, 7);
    EXPECT_DOUBLE_EQ(opts.molecules.min_qv, -1.0);  // key absent -> default
    EXPECT_EQ(opts.segmentation.iters, 500);        // default cap
    EXPECT_TRUE(opts.segmentation.iters_auto);      // key absent -> automatic
}
