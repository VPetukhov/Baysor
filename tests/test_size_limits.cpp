// Size-limit regression tests for buffers and molecule counts.
//
// The products and limits are tested directly: a 2^31-molecule input or a
// 10^10-pixel mask cannot be allocated in a unit test.

#include <gtest/gtest.h>

#include "baysor/data_loading/data.h"
#include "baysor/utils/general.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/processing/models/bmm_workspace.h"

#include <cstdint>
#include <limits>
#include <string>

TEST(SizeLimits, KnnBufferArithmeticAboveInt32) {
    // 2.2 billion query points x 6 neighbours: 13.2 billion entries. The
    // product must not wrap through int.
    EXPECT_EQ(baysor::checked_mul(2200000000ULL, 6, "KNN result"), 13200000000ULL);
    // 2 billion molecules x 100 clusters of the dense MRF probability matrix.
    EXPECT_EQ(baysor::checked_mul(2000000000ULL, 100, "MRF probs"), 200000000000ULL);
    EXPECT_EQ(baysor::checked_mul(0, std::numeric_limits<std::size_t>::max(), "zero"),
              static_cast<std::size_t>(0));
    EXPECT_THROW(
        baysor::checked_mul(std::numeric_limits<std::size_t>::max(), 2, "overflow"),
        std::length_error);
}

TEST(SizeLimits, ImagePixelCountAboveUint32) {
    // 100000 x 100000 = 10^10 pixels; a uint32 product wraps to 1.41e9.
    EXPECT_EQ(baysor::image_pixel_count(100000, 100000), 10000000000ULL);
    EXPECT_EQ(baysor::image_pixel_count(11488, 10868), 124851584ULL);
    EXPECT_EQ(baysor::image_pixel_count(0, 123), 0ULL);
}

TEST(SizeLimits, MoleculeLimitIsAnArithmeticBound) {
    // The 2^31 - 1 molecule limit is gone: IDs are 32- or 64-bit by data size
    // (molecule_index.h). What remains is an int64 arithmetic bound far above
    // any machine.
    EXPECT_GT(baysor::kMaxMolecules, 2147483647LL);
    EXPECT_GT(baysor::kMaxMolecules, 3220000000LL);  // one 10x Atera CRC slide
    EXPECT_LE(baysor::kMaxMolecules * baysor::kMaxBytesPerMolecule,
              std::numeric_limits<std::int64_t>::max());
    EXPECT_GE(baysor::kMaxMolecules, std::numeric_limits<std::int64_t>::max() / 8192);

    const std::string message = baysor::molecule_limit_message(baysor::kMaxMolecules + 1);
    EXPECT_NE(message.find("Split the slide"), std::string::npos);
    EXPECT_NE(message.find(std::to_string(baysor::kMaxMolecules)), std::string::npos);
}

TEST(SizeLimits, LoadLimitGuardThrowsBeforeAllocating) {
    // The loader guard is exercised with a small explicit limit: a 2^31-row
    // input cannot be materialised in a unit test.
    EXPECT_NO_THROW(baysor::check_molecule_count(100, 100));
    EXPECT_NO_THROW(baysor::check_molecule_count(0, 100));
    try {
        baysor::check_molecule_count(101, 100);
        FAIL() << "expected InputValidationError";
    } catch (const baysor::InputValidationError& e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("above 100"), std::string::npos);
        EXPECT_NE(what.find("101"), std::string::npos);
        EXPECT_NE(what.find("Split the slide"), std::string::npos);
    }
}

TEST(SizeLimits, SplitIdsAcrossIdTypes) {
    // split_ids stores molecule IDs. The 64-bit path must give exactly the
    // 32-bit grouping (same groups, same order) and must not truncate the
    // molecule count.
    std::vector<int> factor = {1, 2, 1, 0, 2, 1};
    const auto g32 = baysor::split_ids<std::int32_t>(factor, 2, /*drop_zero=*/true);
    const auto g64 = baysor::split_ids<std::int64_t>(factor, 2, /*drop_zero=*/true);
    ASSERT_EQ(g32.size(), g64.size());
    for (std::size_t k = 0; k < g32.size(); ++k) {
        ASSERT_EQ(g32[k].size(), g64[k].size());
        for (std::size_t i = 0; i < g32[k].size(); ++i) {
            EXPECT_EQ(static_cast<std::int64_t>(g32[k][i]), g64[k][i]);
        }
    }
    // Group 0 = molecules 0, 2, 5; group 1 = molecules 1, 4 (0 is noise).
    EXPECT_EQ(g64[0], (std::vector<std::int64_t>{0, 2, 5}));
    EXPECT_EQ(g64[1], (std::vector<std::int64_t>{1, 4}));
    // The default is the narrow type.
    const auto g_default = baysor::split_ids(factor, 2, true);
    EXPECT_EQ(g_default.size(), g32.size());
}

TEST(SizeLimits, NoiseQuantileIndexAboveInt32) {
    // The confidence fit takes quantiles of one value per molecule. The index
    // arithmetic is 64-bit: above 2^31 molecules an int index went negative
    // and read outside the vector. Checked without allocating.
    constexpr std::int64_t n = 3220000000LL;
    // q0.9 = 2.898e9, above INT32_MAX: an int index was negative there.
    const auto q = baysor::quantile_interpolation(n, 0.9);
    EXPECT_GE(q.lo, 0);
    EXPECT_LT(q.lo, n);
    EXPECT_EQ(q.hi, q.lo + 1);
    EXPECT_GE(q.frac, 0.0);
    EXPECT_LE(q.frac, 1.0);
    EXPECT_GT(q.lo, static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()));
    // Same rule as before, just in 64 bits: lo = floor(p (n - 1)).
    EXPECT_EQ(q.lo, static_cast<std::int64_t>(std::floor(0.9 * static_cast<double>(n - 1))));
    const auto q10 = baysor::quantile_interpolation(n, 0.1);
    EXPECT_EQ(q10.lo, static_cast<std::int64_t>(std::floor(0.1 * static_cast<double>(n - 1))));
    const auto edges = baysor::quantile_interpolation(n, 0.0);
    EXPECT_EQ(edges.lo, 0);
    EXPECT_EQ(edges.frac, 0.0);   // takes vals[0]
    EXPECT_EQ(edges.hi, 1);       // interpolation weight 0 on the next value
    const auto top = baysor::quantile_interpolation(n, 1.0);
    EXPECT_EQ(top.lo, n - 1);
    EXPECT_EQ(top.hi, n - 1);
    EXPECT_EQ(baysor::quantile_interpolation(0, 0.5).lo, 0);
    EXPECT_EQ(baysor::quantile_interpolation(1, 0.5).lo, 0);
    EXPECT_EQ(baysor::quantile_interpolation(1, 0.5).hi, 0);
}

TEST(SizeLimits, CountMatrixAndCountingSortBounds) {
    // The count-matrix index width switches at 2^31 non-zeros; the counting
    // sort histogram at the type's range (2^31 for the narrow ID type).
    EXPECT_TRUE(baysor::count_matrix_index_fits_int32(2147483647LL));
    EXPECT_FALSE(baysor::count_matrix_index_fits_int32(2147483648LL));
    EXPECT_TRUE(baysor::counting_sort_group_fits<baysor::NarrowMoleculeIndex>(2147483647LL));
    EXPECT_FALSE(baysor::counting_sort_group_fits<baysor::NarrowMoleculeIndex>(2147483648LL));
    EXPECT_TRUE(baysor::counting_sort_group_fits<baysor::WideMoleculeIndex>(
        4294967296LL));  // above 2^32
    EXPECT_TRUE(baysor::counting_sort_group_fits<std::int16_t>(32767));
    EXPECT_FALSE(baysor::counting_sort_group_fits<std::int16_t>(32768));
}
