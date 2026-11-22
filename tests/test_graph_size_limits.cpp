// Graph size-limit regression tests.
//
// Whole Xenium/Atera slides have more than 2^31 Delaunay edges. The graphs
// cannot be allocated in a unit test, so the size arithmetic is tested
// directly, and the narrow/wide CSR builders are exercised on a small edge
// list (including a uint16 offset type and the BAYSOR_FORCE_WIDE_INDICES
// switch).

#include <gtest/gtest.h>

#include "baysor/processing/models/adj_list.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

struct TestEdges {
    std::vector<int32_t> src;
    std::vector<int32_t> dst;
    std::vector<double> weights;
};

// Path 0-1-2-3 plus the chord 1-3: 8 directed edges, same edge order as the
// Delaunay pipeline produces (sorted by (src, dst)).
TestEdges sample_edges() {
    return {
        {0, 1, 1, 2},
        {1, 2, 3, 3},
        {1.0, 2.0, 0.5, 3.0},
    };
}

void expect_same_adj(const baysor::AdjList<>& a, const baysor::AdjList<>& b) {
    EXPECT_EQ(a.indptr, b.indptr);
    EXPECT_EQ(a.indices, b.indices);
    EXPECT_EQ(a.weights, b.weights);
    EXPECT_EQ(a.n_molecules(), b.n_molecules());
    EXPECT_EQ(a.nnz(), b.nnz());
    for (int i = 0; i < a.n_molecules(); ++i) {
        EXPECT_EQ(a.neighbor_count(i), b.neighbor_count(i)) << "molecule " << i;
    }
}

class EnvGuard {
public:
    explicit EnvGuard(const char* name) : name_(name) {
        const char* value = std::getenv(name);
        if (value != nullptr) {
            had_value_ = true;
            old_value_ = value;
        }
    }
    ~EnvGuard() {
        if (had_value_) {
            ::setenv(name_.c_str(), old_value_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }

private:
    std::string name_;
    std::string old_value_;
    bool had_value_ = false;
};

} // namespace

TEST(SizeLimits, CsrDirectedEdgeCountIs64Bit) {
    // 1.5 billion undirected edges: 3 billion directed edges, above INT_MAX.
    EXPECT_EQ(baysor::csr_directed_edges(1500000000LL), 3000000000LL);
    EXPECT_EQ(baysor::csr_directed_edges(0), 0);
    EXPECT_THROW(baysor::csr_directed_edges(-1), std::invalid_argument);
    EXPECT_THROW(
        baysor::csr_directed_edges(std::numeric_limits<std::int64_t>::max() / 2 + 1),
        std::length_error);
}

TEST(SizeLimits, CsrOffsetTypeDispatchBoundary) {
    // A 6.4-billion-edge graph (2 billion molecules, ~3n Delaunay edges) does
    // not fit int32 write positions; 2^31 - 1 still does.
    EXPECT_TRUE(baysor::csr_offsets_fit_int32(0));
    EXPECT_TRUE(baysor::csr_offsets_fit_int32(2147483647LL));
    EXPECT_FALSE(baysor::csr_offsets_fit_int32(2147483648LL));
    EXPECT_FALSE(baysor::csr_offsets_fit_int32(12800000000LL));
}

TEST(SizeLimits, NarrowAndWideCsrWritersAgree) {
    const TestEdges e = sample_edges();
    const auto normal = baysor::AdjList<>::from_edge_list(
        e.src.data(), e.dst.data(), e.weights.data(),
        static_cast<std::int64_t>(e.src.size()), 4);
    const auto narrow = baysor::AdjList<>::from_edge_list_with_offset<std::int32_t>(
        e.src.data(), e.dst.data(), e.weights.data(),
        static_cast<std::int64_t>(e.src.size()), 4);
    const auto wide = baysor::AdjList<>::from_edge_list_with_offset<std::int64_t>(
        e.src.data(), e.dst.data(), e.weights.data(),
        static_cast<std::int64_t>(e.src.size()), 4);
    const auto smallest = baysor::AdjList<>::from_edge_list_with_offset<std::uint16_t>(
        e.src.data(), e.dst.data(), e.weights.data(),
        static_cast<std::int64_t>(e.src.size()), 4);
    expect_same_adj(normal, narrow);
    expect_same_adj(normal, wide);
    expect_same_adj(normal, smallest);
    EXPECT_EQ(normal.nnz(), 8);
    EXPECT_EQ(normal.indptr.front(), 0);
    EXPECT_EQ(normal.indptr.back(), normal.nnz());
}

TEST(SizeLimits, ForceWideIndicesSwitchKeepsResult) {
    const TestEdges e = sample_edges();
    const auto normal = baysor::AdjList<>::from_edge_list(
        e.src.data(), e.dst.data(), e.weights.data(),
        static_cast<std::int64_t>(e.src.size()), 4);
    {
        EnvGuard guard("BAYSOR_FORCE_WIDE_INDICES");
        ::setenv("BAYSOR_FORCE_WIDE_INDICES", "1", 1);
        const auto forced = baysor::AdjList<>::from_edge_list(
            e.src.data(), e.dst.data(), e.weights.data(),
            static_cast<std::int64_t>(e.src.size()), 4);
        expect_same_adj(normal, forced);
    }
}

TEST(SizeLimits, CsrOffsetTypeRejectsTooManyDirectedEdges) {
    // 40000 undirected edges = 80000 directed, above the uint16 offset range.
    // The check runs before any edge buffer is read.
    constexpr std::size_t n_edges = 40000;
    EXPECT_THROW(
        baysor::AdjList<>::from_edge_list_with_offset<std::uint16_t>(
            nullptr, nullptr, nullptr, static_cast<std::int64_t>(n_edges), 2),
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
