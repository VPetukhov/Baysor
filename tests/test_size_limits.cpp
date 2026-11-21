// Size-limit regression tests for buffers and molecule counts.
//
// The products and limits are tested directly: a 2^31-molecule input or a
// 10^10-pixel mask cannot be allocated in a unit test.

#include <gtest/gtest.h>

#include "baysor/data_loading/data.h"
#include "baysor/utils/general.h"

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

TEST(SizeLimits, MoleculeLimitIsInt32) {
    EXPECT_EQ(baysor::kMaxMolecules,
              static_cast<std::int64_t>(std::numeric_limits<int>::max()));
    EXPECT_EQ(baysor::kMaxMolecules, 2147483647LL);
    const std::string message = baysor::molecule_limit_message(baysor::kMaxMolecules + 1);
    EXPECT_NE(message.find("2147483647"), std::string::npos);
    EXPECT_NE(message.find("32-bit"), std::string::npos);
    EXPECT_NE(message.find("Split the slide"), std::string::npos);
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
        EXPECT_NE(what.find("at most 100"), std::string::npos);
        EXPECT_NE(what.find("101"), std::string::npos);
        EXPECT_NE(what.find("Split the slide"), std::string::npos);
    }
}
