// Size-limit regression tests for buffers and molecule counts.
//
// The products and limits are tested directly: a 2^31-molecule input or a
// 10^10-pixel mask cannot be allocated in a unit test.

#include <gtest/gtest.h>

#include "baysor/processing/models/adj_list.h"
#include "baysor/utils/general.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/models/expected_counts.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

// from_edge_list must throw E naming `arg` on the arguments alone, before
// allocating or touching the (null) edge arrays.
template<class E>
void expect_guard_throws(std::int64_t n_edges, std::int64_t n_verts, const char* arg) {
    try {
        baysor::AdjList<>::from_edge_list(nullptr, nullptr, nullptr, n_edges, n_verts);
        FAIL() << "expected throw for n_edges=" << n_edges << ", n_verts=" << n_verts;
    } catch (const E& e) {
        EXPECT_NE(std::string(e.what()).find(arg), std::string::npos) << e.what();
    }
}

} // namespace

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
    EXPECT_EQ(baysor::checked_mul(100000, 100000, "image pixels"), 10000000000ULL);
    EXPECT_EQ(baysor::checked_mul(11488, 10868, "image pixels"), 124851584ULL);
    EXPECT_EQ(baysor::checked_mul(0, 123, "image pixels"), 0ULL);
}

TEST(SizeLimits, SplitIdsAcrossIdTypes) {
    // split_ids stores molecule IDs. The 64-bit path must give exactly the
    // 32-bit grouping (same groups, same order) and must not truncate the
    // molecule count.
    std::vector<int> factor = {1, 2, 1, 0, 2, 1};
    const auto g32 = baysor::split_ids<std::int32_t>(factor, 2);
    const auto g64 = baysor::split_ids<std::int64_t>(factor, 2);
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
    const auto g_default = baysor::split_ids(factor, 2);
    EXPECT_EQ(g_default.size(), g32.size());
    // A nonpositive max_factor is inferred; three values give three groups in
    // value order (the old test_main Utils.SplitIds).
    std::vector<int> three = {2, 1, 3, 1, 2};
    EXPECT_EQ(baysor::split_ids(three),
              (std::vector<std::vector<std::int32_t>>{{1, 3}, {0, 4}, {2}}));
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

TEST(SizeLimits, CountMatrixIndexBound) {
    // The count-matrix index width switches at 2^31 non-zeros.
    EXPECT_TRUE(baysor::count_matrix_index_fits_int32(2147483647LL));
    EXPECT_FALSE(baysor::count_matrix_index_fits_int32(2147483648LL));
}

TEST(SizeLimits, AdjListGuardsRejectOversizedOrNegativeCounts) {
    // The default (narrow) AdjList limits the molecule count to the int32
    // range and the directed edge count to int64; negative counts are invalid.
    // Edge counts above 2^31 are valid, so only the wider limits throw.
    expect_guard_throws<std::length_error>(
        0, static_cast<std::int64_t>(std::numeric_limits<int>::max()) + 1, "n_verts");
    expect_guard_throws<std::length_error>(
        std::numeric_limits<std::int64_t>::max() / 2 + 1, 1, "int64");
    expect_guard_throws<std::invalid_argument>(0, -1, "n_verts");
    expect_guard_throws<std::invalid_argument>(-1, 4, "n_edges");
}

static_assert(std::is_same<decltype(baysor::AdjList<>::indptr)::value_type, std::int64_t>::value,
              "CSR offsets must be 64-bit");
static_assert(std::is_same<decltype(std::declval<baysor::AdjList<>>().nnz()), std::int64_t>::value,
              "nnz must be 64-bit");

TEST(SizeLimits, CsrDirectedEdgeCountIs64Bit) {
    // 1.5 billion undirected edges: 3 billion directed edges, above INT_MAX.
    EXPECT_EQ(baysor::csr_directed_edges(1500000000LL), 3000000000LL);
    EXPECT_EQ(baysor::csr_directed_edges(0), 0);
    EXPECT_THROW(baysor::csr_directed_edges(-1), std::invalid_argument);
    EXPECT_THROW(
        baysor::csr_directed_edges(std::numeric_limits<std::int64_t>::max() / 2 + 1),
        std::length_error);
}
