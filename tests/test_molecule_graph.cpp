// Compact molecule graph: the builder from the
// sorted edge list, both count widths, the fallbacks, every reader on both
// forms, and the memory ratio against the plain list.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/reporting/gene_structure.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"
#include "test_cov_helpers.h"

namespace {

using baysor::AdjList;
using baysor::GraphImageArrays;
using baysor::MoleculeGraph;
using baysor::NarrowMoleculeIndex;
using baysor::WideMoleculeIndex;

using Edges = std::vector<std::pair<std::int64_t, std::int64_t>>;

bool same_double(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

template<class IdxT>
AdjList<IdxT> plain_from(const Edges& edges, const std::vector<double>& weights,
                         std::int64_t n) {
    std::vector<IdxT> src, dst;
    src.reserve(edges.size());
    dst.reserve(edges.size());
    for (const auto& e : edges) {
        src.push_back(static_cast<IdxT>(e.first));
        dst.push_back(static_cast<IdxT>(e.second));
    }
    return AdjList<IdxT>::from_edge_list(
        src.empty() ? nullptr : src.data(), src.empty() ? nullptr : dst.data(),
        weights.empty() ? nullptr : weights.data(),
        static_cast<std::int64_t>(edges.size()), n);
}

template<class IdxT>
MoleculeGraph<IdxT> graph_from(const Edges& edges, const std::vector<double>& weights,
                               std::int64_t n, bool force_wide = false) {
    std::vector<IdxT> src, dst;
    src.reserve(edges.size());
    dst.reserve(edges.size());
    for (const auto& e : edges) {
        src.push_back(static_cast<IdxT>(e.first));
        dst.push_back(static_cast<IdxT>(e.second));
    }
    if (force_wide) setenv("BAYSOR_FORCE_WIDE_INDICES", "1", 1);
    auto weight_of = [&weights](std::int64_t i) { return weights[static_cast<std::size_t>(i)]; };
    auto graph = MoleculeGraph<IdxT>::from_sorted_edges(
        src.empty() ? nullptr : src.data(), src.empty() ? nullptr : dst.data(),
        weight_of, static_cast<std::int64_t>(edges.size()), n);
    if (force_wide) unsetenv("BAYSOR_FORCE_WIDE_INDICES");
    return graph;
}

void expect_same_rows(const AdjList<NarrowMoleculeIndex>& a,
                      const AdjList<NarrowMoleculeIndex>& b) {
    ASSERT_EQ(a.indptr, b.indptr);
    ASSERT_EQ(a.indices, b.indices);
    ASSERT_EQ(a.weights.size(), b.weights.size());
    for (std::size_t i = 0; i < a.weights.size(); ++i)
        ASSERT_TRUE(same_double(a.weights[i], b.weights[i])) << "entry " << i;
}

void expect_same_rows(const AdjList<WideMoleculeIndex>& a,
                      const AdjList<WideMoleculeIndex>& b) {
    ASSERT_EQ(a.indptr, b.indptr);
    ASSERT_EQ(a.indices, b.indices);
    ASSERT_EQ(a.weights.size(), b.weights.size());
    for (std::size_t i = 0; i < a.weights.size(); ++i)
        ASSERT_TRUE(same_double(a.weights[i], b.weights[i])) << "entry " << i;
}

template<class IdxT>
void check_round_trip(const Edges& edges, const std::vector<double>& weights,
                      std::int64_t n, bool expect_compact, bool force_wide = false) {
    const auto plain = plain_from<IdxT>(edges, weights, n);
    const auto graph = graph_from<IdxT>(edges, weights, n, force_wide);
    EXPECT_EQ(graph.is_compact(), expect_compact);
    const auto back = graph.to_adj_list();
    expect_same_rows(plain, back);

    EXPECT_EQ(graph.n_molecules(), plain.n_molecules());
    EXPECT_EQ(graph.nnz(), plain.nnz());
    std::int64_t max_degree = 0;
    for (std::int64_t i = 0; i < n; ++i)
        max_degree = std::max(max_degree, plain.neighbor_count(i));
    EXPECT_EQ(graph.max_degree(), max_degree);

    // Running cursor and random access give the same rows, ids and weights.
    typename MoleculeGraph<IdxT>::Cursor run;
    if (n > 0) run = graph.cursor(0);
    for (std::int64_t i = 0; i < n; ++i) {
        const typename MoleculeGraph<IdxT>::Cursor random = graph.cursor(i);
        EXPECT_EQ(run.word, random.word) << "row " << i;
        EXPECT_EQ(run.slot, random.slot) << "row " << i;
        EXPECT_EQ(graph.neighbor_count(i), plain.neighbor_count(i)) << "row " << i;

        std::vector<std::pair<IdxT, double>> row_run, row_random;
        graph.for_each_neighbor(i, run, [&](IdxT nb, double w) { row_run.emplace_back(nb, w); });
        graph.for_each_neighbor(i, random,
                                [&](IdxT nb, double w) { row_random.emplace_back(nb, w); });
        ASSERT_EQ(row_run.size(), static_cast<std::size_t>(plain.neighbor_count(i)));
        for (std::size_t k = 0; k < row_run.size(); ++k) {
            EXPECT_EQ(row_run[k].first, plain.indices[static_cast<std::size_t>(plain.indptr[i]) + k]);
            EXPECT_TRUE(same_double(row_run[k].second,
                                    plain.weights[static_cast<std::size_t>(plain.indptr[i]) + k]));
            EXPECT_EQ(row_random[k].first, row_run[k].first);
            EXPECT_TRUE(same_double(row_random[k].second, row_run[k].second));
        }

        std::vector<IdxT> ids_run, ids_random;
        graph.for_each_neighbor_id(i, run, [&](IdxT nb) { ids_run.push_back(nb); });
        graph.for_each_neighbor_id(i, random, [&](IdxT nb) { ids_random.push_back(nb); });
        ASSERT_EQ(ids_run.size(), row_run.size());
        for (std::size_t k = 0; k < ids_run.size(); ++k) {
            EXPECT_EQ(ids_run[k], row_run[k].first);
            EXPECT_EQ(ids_random[k], ids_run[k]);
        }
        graph.advance(run, i);
    }
}

Edges knn_like_edges(std::int64_t n, int k) {
    Edges e;
    for (std::int64_t i = 0; i < n; ++i) {
        for (int d = 1; d <= k && i + d < n; ++d) e.emplace_back(i, i + d);
    }
    return e;
}

std::vector<double> weights_of(const Edges& e, double base = 0.7) {
    std::vector<double> w(e.size());
    for (std::size_t i = 0; i < e.size(); ++i)
        w[i] = (i % 3 == 0) ? 1.0 : base + 0.001 * static_cast<double>(i % 17);
    return w;
}

struct SmallFixture {
    Edges edges;
    std::vector<double> weights;
    std::vector<int> genes;
    std::vector<double> confidence;
    std::int64_t n = 0;
};

SmallFixture make_small_fixture(int side = 18) {
    SmallFixture f;
    f.n = static_cast<std::int64_t>(side) * side;
    f.genes.resize(static_cast<std::size_t>(f.n));
    f.confidence.resize(static_cast<std::size_t>(f.n));
    for (std::int64_t i = 0; i < f.n; ++i) {
        f.genes[static_cast<std::size_t>(i)] = 1 + static_cast<int>(i % 7);
        f.confidence[static_cast<std::size_t>(i)] = 0.85 + 0.01 * static_cast<double>(i % 10);
    }
    for (std::int64_t y = 0; y < side; ++y) {
        for (std::int64_t x = 0; x < side; ++x) {
            const std::int64_t i = y * side + x;
            if (x + 1 < side) f.edges.emplace_back(i, i + 1);
            if (y + 1 < side) f.edges.emplace_back(i, i + side);
            if (x + 1 < side && y + 1 < side) f.edges.emplace_back(i, i + side + 1);
        }
    }
    f.weights = weights_of(f.edges);
    return f;
}

std::string clustering_digest(const baysor::ClusteringResult& r) {
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* data, std::size_t n) {
        const auto* b = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    };
    mix(r.assignment.data(), r.assignment.size() * sizeof(int));
    mix(r.assignment_probs.data(), static_cast<std::size_t>(r.assignment_probs.size()) * sizeof(float));
    mix(r.exprs.data(), static_cast<std::size_t>(r.exprs.size()) * sizeof(double));
    mix(r.diffs.data(), r.diffs.size() * sizeof(double));
    mix(r.change_fracs.data(), r.change_fracs.size() * sizeof(double));
    mix(r.above_tol_fracs.data(), r.above_tol_fracs.size() * sizeof(double));
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

void expect_same_matrix(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    for (Eigen::Index i = 0; i < a.size(); ++i)
        ASSERT_TRUE(same_double(a.data()[i], b.data()[i])) << "element " << i;
}

void expect_same_sparse(const Eigen::SparseMatrix<double>& a,
                        const Eigen::SparseMatrix<double>& b) {
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    ASSERT_EQ(a.nonZeros(), b.nonZeros());
    for (int c = 0; c < a.cols(); ++c) {
        auto ia = a.innerIndexPtr() + a.outerIndexPtr()[c];
        auto ib = b.innerIndexPtr() + b.outerIndexPtr()[c];
        auto va = a.valuePtr() + a.outerIndexPtr()[c];
        auto vb = b.valuePtr() + b.outerIndexPtr()[c];
        const auto nnz = a.outerIndexPtr()[c + 1] - a.outerIndexPtr()[c];
        for (auto k = 0; k < nnz; ++k) {
            EXPECT_EQ(ia[k], ib[k]);
            EXPECT_TRUE(same_double(va[k], vb[k]));
        }
    }
}

std::string bmm_digest(const baysor::BmmData<2>& d) {
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* data, std::size_t n) {
        const auto* b = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    };
    mix(d.assignment.data(), d.assignment.size() * sizeof(int));
    mix(d.assignment_confidence.data(), d.assignment_confidence.size() * sizeof(double));
    for (const auto& m : d.n_components_trace)
        for (const auto& kv : m) {
            mix(&kv.first, sizeof(kv.first));
            mix(&kv.second, sizeof(kv.second));
        }
    for (const auto& c : d.components) mix(&c.guid, sizeof(c.guid));
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

} // namespace

// ============================================================================
// 1. Round trip
// ============================================================================

TEST(MoleculeGraph, RoundTripMatchesThePlainList) {
    check_round_trip<NarrowMoleculeIndex>({}, {}, 0, false);
    check_round_trip<WideMoleculeIndex>({}, {}, 0, false);
    check_round_trip<NarrowMoleculeIndex>({}, {}, 100, true);
    check_round_trip<WideMoleculeIndex>({}, {}, 100, true);
    check_round_trip<NarrowMoleculeIndex>({{0, 1}}, {0.5}, 100, true);
    check_round_trip<WideMoleculeIndex>({{0, 1}}, {0.5}, 100, true);
    check_round_trip<NarrowMoleculeIndex>({{1, 2}, {3, 4}}, {1.0, 0.0}, 100, true);

    {
        const Edges e = knn_like_edges(10, 5);
        check_round_trip<NarrowMoleculeIndex>(e, weights_of(e), 10, true);
        check_round_trip<WideMoleculeIndex>(e, weights_of(e), 10, true);
    }
    {
        const Edges e = knn_like_edges(100000, 5);
        check_round_trip<NarrowMoleculeIndex>(e, weights_of(e), 100000, true);
        check_round_trip<WideMoleculeIndex>(e, weights_of(e), 100000, true);
    }

    // Weights exactly 1.0, 0.0, denormals and values next to 1.0.
    {
        Edges e;
        for (int i = 0; i + 1 < 40; ++i) e.emplace_back(i, i + 1);
        const double w[] = {1.0, 0.0, std::numeric_limits<double>::denorm_min(),
                            std::nextafter(1.0, 0.0), std::nextafter(1.0, 2.0),
                            -0.0};
        std::vector<double> weights(e.size());
        for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = w[i % 6];
        check_round_trip<NarrowMoleculeIndex>(e, weights, 40, true);
        check_round_trip<WideMoleculeIndex>(e, weights, 40, true);
    }

    // Deltas exactly at the 15-bit edges and in the escape range.
    {
        Edges e = {{0, 16383}, {0, 16384}, {0, 100000},
                   {100000, 199999}, {100001, 200000}};
        const std::vector<double> weights(e.size(), 0.75);
        check_round_trip<NarrowMoleculeIndex>(e, weights, 200001, true);
        check_round_trip<WideMoleculeIndex>(e, weights, 200001, true);
    }

    // Row sizes 127, 128 and 300 (the last two need the wide count record).
    for (int degree : {127, 128, 300}) {
        Edges e;
        for (int i = 1; i <= degree; ++i) e.emplace_back(0, i);
        const std::vector<double> weights(e.size(), 1.0);
        check_round_trip<NarrowMoleculeIndex>(e, weights, degree + 1, true);
        check_round_trip<WideMoleculeIndex>(e, weights, degree + 1, true);
    }

    // A star of 70,000 leaves: a long escape row of 70,000 entries.
    {
        Edges e;
        for (std::int64_t i = 1; i <= 70000; ++i) e.emplace_back(0, i);
        const std::vector<double> weights(e.size(), 1.0);
        check_round_trip<NarrowMoleculeIndex>(e, weights, 70001, true);
        check_round_trip<WideMoleculeIndex>(e, weights, 70001, true);
    }
}

/// Every row of two graphs, the running and the random cursors, ids and
/// bit-equal weights.
template<class IdxT>
void expect_same_graph(const MoleculeGraph<IdxT>& a, const MoleculeGraph<IdxT>& b) {
    EXPECT_EQ(a.is_compact(), b.is_compact());
    EXPECT_EQ(a.n_molecules(), b.n_molecules());
    EXPECT_EQ(a.nnz(), b.nnz());
    EXPECT_EQ(a.max_degree(), b.max_degree());
    EXPECT_EQ(a.wide_counts(), b.wide_counts());
    if (a.n_molecules() == 0) return;
    typename MoleculeGraph<IdxT>::Cursor ca = a.cursor(0);
    typename MoleculeGraph<IdxT>::Cursor cb = b.cursor(0);
    for (std::int64_t i = 0; i < a.n_molecules(); ++i) {
        EXPECT_EQ(ca.word, cb.word) << "row " << i;
        EXPECT_EQ(ca.slot, cb.slot) << "row " << i;
        std::vector<std::pair<IdxT, double>> ra, rb;
        a.for_each_neighbor(i, ca, [&](IdxT nb, double w) { ra.emplace_back(nb, w); });
        b.for_each_neighbor(i, cb, [&](IdxT nb, double w) { rb.emplace_back(nb, w); });
        ASSERT_EQ(ra.size(), rb.size()) << "row " << i;
        for (std::size_t k = 0; k < ra.size(); ++k) {
            EXPECT_EQ(ra[k].first, rb[k].first) << "row " << i << " neighbour " << k;
            EXPECT_TRUE(same_double(ra[k].second, rb[k].second))
                << "row " << i << " neighbour " << k;
        }
        a.advance(ca, i);
        b.advance(cb, i);
    }
    expect_same_rows(a.to_adj_list(), b.to_adj_list());
}

// The compact graph's byte image (the noise fit's scratch cache skips the
// builder on a reload): the deserialized graph is bit-for-bit the same rows,
// and a malformed image is refused.
TEST(MoleculeGraph, ImageRoundTripMatchesTheGraph) {
    auto check = [](const Edges& edges, const std::vector<double>& weights, std::int64_t n,
                    bool force_wide) {
        if (force_wide) {
            setenv("BAYSOR_FORCE_WIDE_INDICES", "1", 1);
        }
        const MoleculeGraph<NarrowMoleculeIndex> graph =
            graph_from<NarrowMoleculeIndex>(edges, weights, n, force_wide);
        if (force_wide) unsetenv("BAYSOR_FORCE_WIDE_INDICES");
        const std::vector<char> image = graph.serialize();
        ASSERT_FALSE(image.empty());
        const MoleculeGraph<NarrowMoleculeIndex> back =
            MoleculeGraph<NarrowMoleculeIndex>::deserialize(image);
        expect_same_graph(graph, back);
        // The cache path: the arrays move out of the graph, are read into
        // again (a cache keeps their storage) and are adopted without a copy.
        MoleculeGraph<NarrowMoleculeIndex> owned = graph;
        GraphImageArrays arrays = owned.take_image_arrays();
        if (graph.is_compact()) {
            EXPECT_EQ(owned.n_molecules(), 0);
            EXPECT_EQ(arrays.n, graph.n_molecules());
            EXPECT_EQ(arrays.nnz, graph.nnz());
            EXPECT_EQ(arrays.wide_counts, graph.wide_counts());
            const MoleculeGraph<NarrowMoleculeIndex> adopted =
                MoleculeGraph<NarrowMoleculeIndex>::deserialize(std::move(arrays));
            expect_same_graph(graph, adopted);
            // A truncated array set is refused, not read past its end.
            MoleculeGraph<NarrowMoleculeIndex> again = graph;
            GraphImageArrays short_arrays = again.take_image_arrays();
            ASSERT_FALSE(short_arrays.records.empty());
            short_arrays.records.pop_back();
            EXPECT_THROW(MoleculeGraph<NarrowMoleculeIndex>::deserialize(
                             std::move(short_arrays)),
                         std::runtime_error);
        } else {
            EXPECT_EQ(arrays.n, 0);
        }
        // Every byte participates: a flip anywhere in the header is refused,
        // and so is a truncated body.
        std::vector<char> bad = image;
        bad[0] = 'X';
        EXPECT_THROW(MoleculeGraph<NarrowMoleculeIndex>::deserialize(bad), std::runtime_error);
        bad = image;
        bad.resize(image.size() - 1);
        EXPECT_THROW(MoleculeGraph<NarrowMoleculeIndex>::deserialize(bad), std::runtime_error);
        bad = image;
        bad[8] = 99;  // the version
        EXPECT_THROW(MoleculeGraph<NarrowMoleculeIndex>::deserialize(bad), std::runtime_error);
    };

    check({}, {}, 0, false);
    check({}, {}, 100, false);
    {
        // The plain form (an owned AdjList; the hidden BAYSOR_PLAIN_GRAPH
        // switch that forced it in the builder is gone): the image carries
        // the plain arrays and the same rows come back.
        Edges e;
        for (int i = 0; i + 2 < 60; ++i) e.emplace_back(i, i + 2);
        const std::vector<double> w(e.size(), 0.5);
        const MoleculeGraph<NarrowMoleculeIndex> plain(
            plain_from<NarrowMoleculeIndex>(e, w, 60));
        ASSERT_FALSE(plain.is_compact());
        const std::vector<char> image = plain.serialize();
        ASSERT_FALSE(image.empty());
        expect_same_graph(plain,
                          MoleculeGraph<NarrowMoleculeIndex>::deserialize(image));
        // Another index width is refused rather than read as garbage.
        EXPECT_THROW(MoleculeGraph<WideMoleculeIndex>::deserialize(image),
                     std::runtime_error);
    }
    {
        const Edges e = knn_like_edges(100000, 5);
        check(e, weights_of(e), 100000, false);
        check(e, weights_of(e), 100000, true);
    }
    {
        Edges e;
        for (int i = 1; i <= 300; ++i) e.emplace_back(0, i);
        check(e, std::vector<double>(e.size(), 1.0), 301, false);
        check(e, std::vector<double>(e.size(), 0.75), 301, false);
    }
    {
        // Far deltas and far back-offsets.
        Edges e = {{0, 16383}, {0, 16384}, {0, 100000},
                   {100000, 199999}, {100001, 200000}};
        check(e, std::vector<double>(e.size(), 0.75), 200001, true);
    }
}

TEST(MoleculeGraph, LongEntryCodecCarriesA40BitDelta) {
    for (std::int64_t delta : {std::int64_t{1} << 31, -(std::int64_t{1} << 31),
                               (std::int64_t{1} << 40) + 12345, -((std::int64_t{1} << 40) + 1)}) {
        for (bool unit : {false, true}) {
            std::uint16_t words[5] = {};
            ASSERT_EQ(MoleculeGraph<NarrowMoleculeIndex>::encode_entry(words, delta, unit), 5u);
            std::int64_t back = 0;
            bool back_unit = false;
            ASSERT_EQ(MoleculeGraph<WideMoleculeIndex>::decode_entry(words, back, back_unit), 5u);
            EXPECT_EQ(back, delta);
            EXPECT_EQ(back_unit, unit);
        }
    }
    std::uint16_t words[5] = {};
    ASSERT_EQ(MoleculeGraph<NarrowMoleculeIndex>::encode_entry(words, 16383, true), 1u);
    ASSERT_EQ(MoleculeGraph<NarrowMoleculeIndex>::encode_entry(words, -16383, false), 1u);
}

TEST(MoleculeGraph, ScalarAndSseRowPrefixesAgree) {
    // Every row offset of byte records, on random counts: the SSE2 reader
    // (x86-64 builds) and the portable loop (MSVC and arm64 builds).
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uint8_t record[64];
    for (int trial = 0; trial < 100; ++trial) {
        for (std::uint8_t& b : record) b = static_cast<std::uint8_t>(byte(rng));
        for (unsigned off : {16u, 32u, 48u}) {
            for (unsigned r = 0; r < 16; ++r) {
                ASSERT_EQ(MoleculeGraph<NarrowMoleculeIndex>::prefix_bytes(record + off, r),
                          MoleculeGraph<NarrowMoleculeIndex>::prefix_bytes_scalar(record + off, r))
                    << "offset " << off << ", row " << r;
            }
        }
    }
}

TEST(MoleculeGraph, BackOffsetCodecCarriesAFarSlot) {
    for (std::uint64_t q : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{65534},
                            std::uint64_t{65535}, (std::uint64_t{1} << 40) + 7}) {
        std::uint16_t words[5] = {};
        const std::size_t written =
            MoleculeGraph<NarrowMoleculeIndex>::encode_back_offset(words, q);
        ASSERT_EQ(written, q < 65535 ? 1u : 5u);
        std::uint64_t back = 0;
        ASSERT_EQ(MoleculeGraph<WideMoleculeIndex>::decode_back_offset(words, back), written);
        EXPECT_EQ(back, q);
    }
}

TEST(MoleculeGraph, FarBackOffsetsAndLongRows) {
    // Rows 1..1100 carry 63 non-unit edges each, so row 1101 has a
    // back-offset 1 + 1100 * 63 = 69301 to the slot of edge (0, 1101). That
    // row is long through the q escape only; its delta is 1101 (no delta
    // escape). The graph stays inside the byte counts: rows have at most 127
    // entries, 255 words and 63 slots, so the forced-wide run covers the same
    // rows with the 32-bit record.
    const std::int64_t n = 1200;
    Edges e;
    e.emplace_back(0, 1101);
    for (std::int64_t r = 1; r <= 1100; ++r)
        for (std::int64_t d = r + 1; d <= r + 63; ++d) e.emplace_back(r, d);
    const std::vector<double> weights(e.size(), 0.65);
    check_round_trip<NarrowMoleculeIndex>(e, weights, n, true);
    check_round_trip<WideMoleculeIndex>(e, weights, n, true);
    check_round_trip<NarrowMoleculeIndex>(e, weights, n, true, true);
    check_round_trip<WideMoleculeIndex>(e, weights, n, true, true);
}

// ============================================================================
// 3. Both count widths
// ============================================================================

TEST(MoleculeGraph, BothCountWidthsGiveTheSameRows) {
    const Edges narrow_edges = knn_like_edges(500, 6);
    const std::vector<double> weights = weights_of(narrow_edges);
    const auto byte_graph = graph_from<NarrowMoleculeIndex>(narrow_edges, weights, 500);
    EXPECT_TRUE(byte_graph.is_compact());
    EXPECT_FALSE(byte_graph.wide_counts());

    Edges wide_edges = narrow_edges;
    for (int i = 1; i <= 300; ++i) wide_edges.emplace_back(0, i);
    std::sort(wide_edges.begin(), wide_edges.end());
    wide_edges.erase(std::unique(wide_edges.begin(), wide_edges.end()), wide_edges.end());
    const std::vector<double> wide_weights(wide_edges.size(), 0.5);
    const auto wide_graph = graph_from<NarrowMoleculeIndex>(wide_edges, wide_weights, 500);
    EXPECT_TRUE(wide_graph.is_compact());
    EXPECT_TRUE(wide_graph.wide_counts());
    expect_same_rows(plain_from<NarrowMoleculeIndex>(wide_edges, wide_weights, 500),
                     wide_graph.to_adj_list());

    setenv("BAYSOR_FORCE_WIDE_INDICES", "1", 1);
    const auto forced = graph_from<NarrowMoleculeIndex>(narrow_edges, weights, 500);
    unsetenv("BAYSOR_FORCE_WIDE_INDICES");
    EXPECT_TRUE(forced.is_compact());
    EXPECT_TRUE(forced.wide_counts());
    expect_same_rows(plain_from<NarrowMoleculeIndex>(narrow_edges, weights, 500),
                     forced.to_adj_list());
}

// ============================================================================
// 4. Builder guards
// ============================================================================

TEST(MoleculeGraph, BuilderRejectsMalformedEdgeLists) {
    const std::int64_t n = 10;
    auto weight = [](std::int64_t) { return 1.0; };
    const NarrowMoleculeIndex good_src[] = {0, 1};
    const NarrowMoleculeIndex good_dst[] = {1, 2};

    EXPECT_NO_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
        nullptr, nullptr, weight, 0, n)));
    EXPECT_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
        nullptr, nullptr, weight, 1, n)), std::invalid_argument);
    EXPECT_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
        nullptr, nullptr, weight, 1, 0)), std::invalid_argument);
    EXPECT_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges_with_distances(
        good_src, good_dst, nullptr, 1.0, 2, n)), std::invalid_argument);
    EXPECT_EQ((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
                   good_src, good_dst, weight, 2, 0)).n_molecules(), 0);
    EXPECT_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
        good_src, good_dst, weight, -1, n)), std::invalid_argument);
    EXPECT_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
        good_src, good_dst, weight, 2, -1)), std::invalid_argument);

    const NarrowMoleculeIndex unsorted_src[] = {1, 0};
    const NarrowMoleculeIndex unsorted_dst[] = {2, 1};
    EXPECT_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
        unsorted_src, unsorted_dst, weight, 2, n)), std::invalid_argument);

    const NarrowMoleculeIndex same_src[] = {2};
    const NarrowMoleculeIndex same_dst[] = {2};
    EXPECT_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
        same_src, same_dst, weight, 1, n)), std::invalid_argument);

    const NarrowMoleculeIndex dup_src[] = {0, 0};
    const NarrowMoleculeIndex dup_dst[] = {1, 1};
    EXPECT_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
        dup_src, dup_dst, weight, 2, n)), std::invalid_argument);

    const NarrowMoleculeIndex out_src[] = {0};
    const NarrowMoleculeIndex out_dst[] = {10};
    EXPECT_THROW((MoleculeGraph<NarrowMoleculeIndex>::from_sorted_edges(
        out_src, out_dst, weight, 1, n)), std::invalid_argument);
}

// ============================================================================
// 5. Fallbacks
// ============================================================================

TEST(MoleculeGraph, FallsBackToThePlainForm) {
    // Random molecule IDs: every entry is an escape, so the long form is
    // larger than the plain list.
    const std::int64_t n = 200000;
    std::mt19937 rng(11);
    std::uniform_int_distribution<std::int64_t> id(0, n - 20001);
    std::uniform_int_distribution<std::int64_t> gap(20000, 199999);
    std::set<std::pair<std::int64_t, std::int64_t>> unique;
    while (unique.size() < 300000) {
        const std::int64_t a = id(rng);
        const std::int64_t b = std::min(n - 1, a + gap(rng));
        if (a != b) unique.emplace(a, b);
    }
    Edges edges(unique.begin(), unique.end());
    const std::vector<double> weights(edges.size(), 0.5);
    const auto shuffled = graph_from<NarrowMoleculeIndex>(edges, weights, n);
    EXPECT_FALSE(shuffled.is_compact());
    expect_same_rows(plain_from<NarrowMoleculeIndex>(edges, weights, n),
                     shuffled.to_adj_list());
}

// ============================================================================
// 6. Real builder path
// ============================================================================

namespace {

baysor::MoleculeData make_point_data(int dims, int side, bool duplicates) {
    baysor::MoleculeData d;
    const int gene_names = 6;
    d.gene_names = {"G0", "G1", "G2", "G3", "G4", "G5"};
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            d.x.push_back(0.25 * x + 0.013 * ((x * 7 + y) % 5));
            d.y.push_back(0.25 * y + 0.011 * ((x + y * 3) % 7));
            if (dims == 3) d.z.push_back(0.1 * ((x * 3 + y) % 11));
            d.gene.push_back(1 + (x + 2 * y) % gene_names);
        }
    }
    if (duplicates) {
        const std::size_t n = d.x.size();
        for (std::size_t i = 0; i < n; i += 17) {
            d.x.push_back(d.x[i]);
            d.y.push_back(d.y[i]);
            if (dims == 3) d.z.push_back(d.z[i]);
            d.gene.push_back(1 + static_cast<int>((i + 2) % gene_names));
        }
    }
    return d;
}

template<int N, class IdxT>
void check_real_builder(int dims, bool duplicates, bool filter, bool reused,
                        bool force_wide) {
    const auto data = make_point_data(dims, 14, duplicates);
    const std::int64_t n = data.n_molecules();
    if (force_wide) setenv("BAYSOR_FORCE_WIDE_INDICES", "1", 1);

    // The edge list and thresholds of the graph stage: the unfiltered
    // adjacency, then the edge-length filter.
    baysor::reset_global_xoshiro_rng();
    baysor::AdjacencyResult<IdxT> edges =
        baysor::adjacency_list<IdxT>(data.position_matrix(), /*filter=*/false);
    if (filter) {
        baysor::filter_long_edges(edges, /*n_mads=*/2.0, nullptr,
                                  edges.normalization_factor, nullptr);
    }

    // The graph of those edges, and the plain list of the same edges (the
    // weight expression and the quantile are shared).
    baysor::GraphParams recorded;
    const auto compact = baysor::build_molecule_graph_compact_from_edges<IdxT>(
        edges, n, nullptr, &recorded);
    const auto plain = AdjList<IdxT>::from_edge_list_with_distances(
        edges.edge_src.data(), edges.edge_dst.data(), edges.edge_dists.data(),
        recorded.min_edge_length, static_cast<std::int64_t>(edges.edge_src.size()), n);

    if (force_wide) unsetenv("BAYSOR_FORCE_WIDE_INDICES");
    expect_same_rows(plain, compact.to_adj_list());
    ASSERT_EQ(compact.n_molecules(), n);

    // A direct build gives the same graph (without duplicate coordinates the
    // triangulation draws no RNG, so its edges equal the one computed above).
    if (reused && !duplicates) {
        baysor::reset_global_xoshiro_rng();
        const auto direct = baysor::build_molecule_graph_compact<IdxT>(
            data, filter, baysor::AdjacencyType::Auto);
        expect_same_rows(direct.to_adj_list(), compact.to_adj_list());
    }
}

} // namespace

TEST(MoleculeGraph, RealBuilderMatchesThePlainForm) {
    for (int threads : {1, 4}) {
        baysor_test::PoolSizeGuard pool(threads);
        for (int dims : {2, 3}) {
            for (bool duplicates : {false, true}) {
                for (bool filter : {false, true}) {
                    for (bool reused : {false, true}) {
                        for (bool force_wide : {false, true}) {
                            SCOPED_TRACE("dims " + std::to_string(dims) +
                                         " duplicates " + std::to_string(duplicates) +
                                         " filter " + std::to_string(filter) +
                                         " reused " + std::to_string(reused) +
                                         " wide " + std::to_string(force_wide));
                            if (dims == 2) {
                                check_real_builder<2, NarrowMoleculeIndex>(
                                    dims, duplicates, filter, reused, force_wide);
                                check_real_builder<2, WideMoleculeIndex>(
                                    dims, duplicates, filter, reused, force_wide);
                            } else {
                                check_real_builder<3, NarrowMoleculeIndex>(
                                    dims, duplicates, filter, reused, force_wide);
                                check_real_builder<3, WideMoleculeIndex>(
                                    dims, duplicates, filter, reused, force_wide);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 7. Every reader on both forms
// ============================================================================

TEST(MoleculeGraph, ReadersAreIdenticalOnTheCompactAndPlainForms) {
    const SmallFixture f = make_small_fixture();
    const auto compact = graph_from<NarrowMoleculeIndex>(f.edges, f.weights, f.n);
    ASSERT_TRUE(compact.is_compact());
    const auto plain = MoleculeGraph<NarrowMoleculeIndex>(compact.to_adj_list());
    ASSERT_FALSE(plain.is_compact());

    const std::vector<double> edge_lengths(static_cast<std::size_t>(f.n), 0.5);
    for (int threads : {1, 2, 6}) {
        baysor_test::PoolSizeGuard pool(threads);
        SCOPED_TRACE("threads " + std::to_string(threads));

        const auto noise_compact = baysor::fit_noise_probabilities(
            edge_lengths, compact, nullptr, 100, 0.005, false);
        const auto noise_plain = baysor::fit_noise_probabilities(
            edge_lengths, plain, nullptr, 100, 0.005, false);
        expect_same_matrix(noise_compact.assignment_probs, noise_plain.assignment_probs);
        EXPECT_EQ(noise_compact.assignment, noise_plain.assignment);
        EXPECT_EQ(noise_compact.diffs, noise_plain.diffs);
        EXPECT_TRUE(same_double(noise_compact.signal_mu, noise_plain.signal_mu));
        EXPECT_TRUE(same_double(noise_compact.noise_mu, noise_plain.noise_mu));

        const auto mrf_compact = baysor::cluster_molecules_on_mrf(
            f.genes, compact, f.confidence, 4, 0.01, 1.0, 200, false);
        const auto mrf_plain = baysor::cluster_molecules_on_mrf(
            f.genes, plain, f.confidence, 4, 0.01, 1.0, 200, false);
        EXPECT_EQ(clustering_digest(mrf_compact), clustering_digest(mrf_plain));

        const auto ica_compact = baysor::cluster_molecules_ica(
            f.genes, compact, f.confidence, 4, 0.01, 1.0, 200, false);
        const auto ica_plain = baysor::cluster_molecules_ica(
            f.genes, plain, f.confidence, 4, 0.01, 1.0, 200, false);
        EXPECT_EQ(clustering_digest(ica_compact), clustering_digest(ica_plain));

        expect_same_sparse(
            baysor::detail::sparse_gene_spatial_cor(f.genes, f.confidence, compact),
            baysor::detail::sparse_gene_spatial_cor(f.genes, f.confidence, plain));
        expect_same_matrix(
            baysor::pairwise_gene_spatial_cor(f.genes, f.confidence, compact),
            baysor::pairwise_gene_spatial_cor(f.genes, f.confidence, plain));
    }

    // bmm(): the same loop state on both forms, at 1, 2 and 6 threads.
    const auto make_bmm = [&](baysor::MoleculeGraph<NarrowMoleculeIndex> graph) {
        baysor::BmmData<2> data;
        data.position_data.resize(2, f.n);
        for (std::int64_t i = 0; i < f.n; ++i) {
            data.position_data(0, i) = 0.01 * static_cast<double>(i % 18);
            data.position_data(1, i) = 0.01 * static_cast<double>(i / 18);
        }
        data.composition_data.assign(static_cast<std::size_t>(f.n), 0);
        data.confidence.assign(static_cast<std::size_t>(f.n), 0.95);
        data.adj_list = std::move(graph);
        data.assignment.assign(static_cast<std::size_t>(f.n), 1);

        baysor::ShapePrior<2> prior;
        prior.std_values << 0.2, 0.2;
        prior.std_value_stds << 0.05, 0.05;
        prior.n_samples = 5;
        const Eigen::Matrix2d sigma = Eigen::Matrix2d::Identity() * 0.02;
        for (int c = 0; c < 2; ++c) {
            Eigen::Vector2d center;
            center << (c == 0 ? 0.05 : 0.14), 0.05;
            baysor::CategoricalSmoothed comp_params(2, 1.0);
            comp_params.set_uniform_counts(1.0f);
            data.components.emplace_back(baysor::MvNormal<2>(center, sigma),
                                         comp_params, prior, c + 1);
        }
        data.max_component_guid = 2;
        data.noise_position_density = 1e-6;
        data.noise_density = 1e-6;
        data.prior_seg_confidence = 0.2;
        data.cluster_penalty_mult = 0.25;
        data.use_gene_smoothing = true;
        data.mrf_strength = 0.1;
        return data;
    };
    for (int threads : {1, 2, 6}) {
        baysor_test::PoolSizeGuard pool(threads);
        auto a = make_bmm(compact);
        auto b = make_bmm(plain);
        baysor::BmmOptions opts;
        opts.n_iters = 2;
        opts.assignment_history_depth = 2;
        opts.verbose = false;
        opts.min_molecules_display = 3;
        baysor_test::GlobalRngGuard rng;
        baysor::bmm(a, opts);
        baysor_test::GlobalRngGuard rng2;
        baysor::bmm(b, opts);
        EXPECT_EQ(bmm_digest(a), bmm_digest(b)) << "threads " << threads;
    }
}

// ============================================================================
// 8. Memory
// ============================================================================

TEST(MoleculeGraph, CompactFormIsBelowSeventyPercentOfPlain) {
    const std::int64_t n = 100000;
    const Edges e = knn_like_edges(n, 6);
    const std::vector<double> w(e.size(), 1.0);
    const auto graph = graph_from<NarrowMoleculeIndex>(e, w, n);
    ASSERT_TRUE(graph.is_compact());
    const std::size_t plain_bytes = static_cast<std::size_t>(8 * (n + 1)) +
        (sizeof(NarrowMoleculeIndex) + sizeof(double)) * static_cast<std::size_t>(2 * e.size());
    EXPECT_LT(graph.memory_bytes(), plain_bytes * 7 / 10)
        << "compact " << graph.memory_bytes() << ", plain " << plain_bytes;
}
