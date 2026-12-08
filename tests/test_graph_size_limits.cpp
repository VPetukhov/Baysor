// Graph size-limit regression tests.
//
// Whole Xenium/Atera slides have more than 2^31 Delaunay edges. The graphs
// cannot be allocated in a unit test, so the size arithmetic and the builder
// guards are tested directly.

#include <gtest/gtest.h>

#include "baysor/processing/models/adj_list.h"

#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

TEST(SizeLimits, CsrDirectedEdgeCountIs64Bit) {
    // 1.5 billion undirected edges: 3 billion directed edges, above INT_MAX.
    EXPECT_EQ(baysor::csr_directed_edges(1500000000LL), 3000000000LL);
    EXPECT_EQ(baysor::csr_directed_edges(0), 0);
    EXPECT_THROW(baysor::csr_directed_edges(-1), std::invalid_argument);
    EXPECT_THROW(
        baysor::csr_directed_edges(std::numeric_limits<std::int64_t>::max() / 2 + 1),
        std::length_error);
}

TEST(SizeLimits, AdjListRejectsVerticesAboveMoleculeIdLimit) {
    EXPECT_THROW(
        baysor::AdjList<>::from_edge_list(
            nullptr, nullptr, nullptr, 0,
            static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) + 1),
        std::length_error);
}

TEST(SizeLimits, AdjListOffsetsAndNnzAre64Bit) {
    static_assert(std::is_same<decltype(baysor::AdjList<>::indptr)::value_type,
                               std::int64_t>::value,
                  "CSR offsets must be 64-bit");
    static_assert(std::is_same<decltype(std::declval<baysor::AdjList<>>().nnz()),
                               std::int64_t>::value,
                  "nnz must be 64-bit");
}
