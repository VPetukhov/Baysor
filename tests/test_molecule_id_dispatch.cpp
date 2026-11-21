// The molecule-ID type dispatch: 32-bit IDs up to 2^31 - 1 molecules, 64-bit
// above or with BAYSOR_FORCE_WIDE_INDICES=1 (see molecule_index.h).
//
// The wide instantiation is always compared against the narrow one on small
// data, so the 64-bit path is tested without a >2^31-molecule input. The
// arithmetic tests cover the sizes above 2^31 without allocating them.

#include <gtest/gtest.h>

#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/bmm_data.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/triangulation.h"

#include <Eigen/Dense>

#include <cstdlib>
#include <type_traits>
#include <limits>
#include <string>
#include <vector>

namespace {

using baysor::NarrowMoleculeIndex;
using baysor::WideMoleculeIndex;

/// Sets BAYSOR_FORCE_WIDE_INDICES for the lifetime of the object.
class ForceWideGuard {
public:
    explicit ForceWideGuard(const char* value) {
        const char* old = std::getenv("BAYSOR_FORCE_WIDE_INDICES");
        if (old != nullptr) old_ = old;
        if (value == nullptr) {
            unsetenv("BAYSOR_FORCE_WIDE_INDICES");
        } else {
            setenv("BAYSOR_FORCE_WIDE_INDICES", value, 1);
        }
    }
    ~ForceWideGuard() {
        if (old_.empty()) {
            unsetenv("BAYSOR_FORCE_WIDE_INDICES");
        } else {
            setenv("BAYSOR_FORCE_WIDE_INDICES", old_.c_str(), 1);
        }
    }

private:
    std::string old_;
};

// A 20x20 jittered grid: enough points for a non-trivial Delaunay graph.
Eigen::MatrixXd grid_points(int side) {
    Eigen::MatrixXd pts(2, side * side);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const int i = y * side + x;
            pts(0, i) = x + 0.1 * ((i * 37) % 7) / 7.0;
            pts(1, i) = y + 0.1 * ((i * 53) % 5) / 5.0;
        }
    }
    return pts;
}

/// Minimal BmmData with two well separated blobs and a path graph, the same
/// fixture shape as the other BMM tests.
template<class IdxT>
baysor::BmmData<2, IdxT> make_blob_data() {
    baysor::BmmData<2, IdxT> data;
    constexpr int n = 12;
    data.position_data.resize(2, n);
    data.composition_data.assign(n, 0);
    data.confidence.assign(n, 1.0);

    std::vector<IdxT> src, dst;
    std::vector<double> wt;
    for (int i = 0; i < n; ++i) {
        const double blob = (i < n / 2) ? 0.0 : 5.0;
        data.position_data(0, i) = blob + 0.1 * (i % (n / 2));
        data.position_data(1, i) = 0.05 * (i % 3);
        data.composition_data[static_cast<std::size_t>(i)] = (i % 2);
        if (i + 1 < n) {
            src.push_back(static_cast<IdxT>(i));
            dst.push_back(static_cast<IdxT>(i + 1));
            wt.push_back(1.0);
        }
        if (i + 2 < n) {
            src.push_back(static_cast<IdxT>(i));
            dst.push_back(static_cast<IdxT>(i + 2));
            wt.push_back(0.5);
        }
    }
    data.adj_list = baysor::AdjList<IdxT>::from_edge_list(
        src.data(), dst.data(), wt.data(), static_cast<std::int64_t>(src.size()), n);
    data.assignment.assign(n, 1);
    data.max_component_guid = 1;
    data.noise_position_density = 1e-6;
    data.noise_density = 1e-6;
    data.prior_seg_confidence = 0.5;

    baysor::ShapePrior<2> prior;
    prior.std_values << 0.5, 0.5;
    prior.std_value_stds << 0.1, 0.1;
    prior.n_samples = 3;
    const Eigen::Vector2d center(2.0, 0.1);
    baysor::MvNormal<2> pos(center, Eigen::Matrix2d::Identity() * 0.25);
    baysor::CategoricalSmoothed comp(2, 1.0);
    comp.set_uniform_counts(1.0f);
    data.components.emplace_back(pos, comp, prior, 1);
    return data;
}

} // namespace

// ============================================================================
// Dispatch threshold and hidden switch
// ============================================================================

TEST(MoleculeIdDispatch, ThresholdIsInt32Max) {
    ForceWideGuard guard(nullptr);
    EXPECT_FALSE(baysor::use_wide_molecule_ids(0));
    EXPECT_FALSE(baysor::use_wide_molecule_ids(1000));
    EXPECT_FALSE(baysor::use_wide_molecule_ids(baysor::kMaxNarrowMolecules));
    // The largest narrow ID (n - 1) must fit int32.
    EXPECT_EQ(baysor::kMaxNarrowMolecules,
              static_cast<std::int64_t>(std::numeric_limits<NarrowMoleculeIndex>::max()));
    EXPECT_EQ(baysor::kMaxNarrowMolecules, 2147483647LL);
    // One past it, and the Atera CRC slide, are wide.
    EXPECT_TRUE(baysor::use_wide_molecule_ids(baysor::kMaxNarrowMolecules + 1));
    EXPECT_TRUE(baysor::use_wide_molecule_ids(3220000000LL));
}

TEST(MoleculeIdDispatch, ForceSwitchSelectsWide) {
    {
        ForceWideGuard guard("1");
        EXPECT_TRUE(baysor::force_wide_indices());
        EXPECT_TRUE(baysor::use_wide_molecule_ids(0));
        EXPECT_TRUE(baysor::use_wide_molecule_ids(1000));
    }
    {
        ForceWideGuard guard("0");
        EXPECT_FALSE(baysor::force_wide_indices());
        EXPECT_FALSE(baysor::use_wide_molecule_ids(1000));
    }
    {
        ForceWideGuard guard(nullptr);
        EXPECT_FALSE(baysor::force_wide_indices());
    }
}

// ============================================================================
// The wide instantiation gives the same structures as the narrow one
// ============================================================================

TEST(MoleculeIdDispatch, AdjListLayoutMatches) {
    const NarrowMoleculeIndex src32[] = {0, 1, 2, 5};
    const NarrowMoleculeIndex dst32[] = {1, 2, 3, 6};
    const WideMoleculeIndex src64[] = {0, 1, 2, 5};
    const WideMoleculeIndex dst64[] = {1, 2, 3, 6};
    const double wt[] = {1.0, 0.5, 2.0, 0.25};

    const auto narrow =
        baysor::AdjList<NarrowMoleculeIndex>::from_edge_list(src32, dst32, wt, 4, 7);
    const auto wide =
        baysor::AdjList<WideMoleculeIndex>::from_edge_list(src64, dst64, wt, 4, 7);

    EXPECT_EQ(narrow.indptr, wide.indptr);
    EXPECT_EQ(narrow.weights, wide.weights);
    ASSERT_EQ(narrow.indices.size(), wide.indices.size());
    for (std::size_t i = 0; i < narrow.indices.size(); ++i) {
        EXPECT_EQ(static_cast<std::int64_t>(narrow.indices[i]),
                  static_cast<std::int64_t>(wide.indices[i]));
    }
    EXPECT_EQ(narrow.nnz(), wide.nnz());
    EXPECT_EQ(wide.n_molecules(), 7);
    EXPECT_EQ(wide.neighbor_count(3), narrow.neighbor_count(3));
}

TEST(MoleculeIdDispatch, KnnResultMatches) {
    const Eigen::MatrixXd pts = grid_points(6);
    const auto narrow = baysor::knn_parallel<NarrowMoleculeIndex>(pts, pts, 4, true);
    const auto wide = baysor::knn_parallel<WideMoleculeIndex>(pts, pts, 4, true);
    ASSERT_EQ(narrow.n, wide.n);
    ASSERT_EQ(narrow.k, wide.k);
    ASSERT_EQ(narrow.distances.size(), wide.distances.size());
    ASSERT_EQ(narrow.indices.size(), wide.indices.size());
    for (std::size_t i = 0; i < narrow.indices.size(); ++i) {
        EXPECT_EQ(static_cast<std::int64_t>(narrow.indices[i]),
                  static_cast<std::int64_t>(wide.indices[i]));
        EXPECT_EQ(narrow.distances[i], wide.distances[i]);
    }
}

TEST(MoleculeIdDispatch, AdjacencyAndGraphMatch) {
    const Eigen::MatrixXd pts = grid_points(20);
    const auto narrow = baysor::adjacency_list<NarrowMoleculeIndex>(pts, true);
    const auto wide = baysor::adjacency_list<WideMoleculeIndex>(pts, true);
    ASSERT_EQ(narrow.edge_src.size(), wide.edge_src.size());
    for (std::size_t i = 0; i < narrow.edge_src.size(); ++i) {
        EXPECT_EQ(static_cast<std::int64_t>(narrow.edge_src[i]),
                  static_cast<std::int64_t>(wide.edge_src[i]));
        EXPECT_EQ(static_cast<std::int64_t>(narrow.edge_dst[i]),
                  static_cast<std::int64_t>(wide.edge_dst[i]));
        EXPECT_EQ(narrow.edge_dists[i], wide.edge_dists[i]);
    }

    const auto narrow_graph =
        baysor::build_molecule_graph_from_edges<NarrowMoleculeIndex>(narrow, pts.cols());
    const auto wide_graph =
        baysor::build_molecule_graph_from_edges<WideMoleculeIndex>(wide, pts.cols());
    EXPECT_EQ(narrow_graph.indptr, wide_graph.indptr);
    EXPECT_EQ(narrow_graph.weights, wide_graph.weights);
    ASSERT_EQ(narrow_graph.indices.size(), wide_graph.indices.size());
    for (std::size_t i = 0; i < narrow_graph.indices.size(); ++i) {
        EXPECT_EQ(static_cast<std::int64_t>(narrow_graph.indices[i]),
                  static_cast<std::int64_t>(wide_graph.indices[i]));
    }
}

// ============================================================================
// Whole pipeline: identical segmentation with 64-bit molecule IDs
// ============================================================================

TEST(MoleculeIdDispatch, BmmMatchesNarrow) {
    auto narrow = make_blob_data<NarrowMoleculeIndex>();
    auto wide = make_blob_data<WideMoleculeIndex>();

    // Split into two cells first, then run the same loop on both.
    baysor::expect_dirichlet_spatial<2, NarrowMoleculeIndex>(narrow, true, 1);
    baysor::expect_dirichlet_spatial<2, WideMoleculeIndex>(wide, true, 1);
    EXPECT_EQ(narrow.assignment, wide.assignment);

    baysor::bmm(narrow, /*min_molecules_drop=*/2, /*n_iters=*/6,
                /*assignment_history_depth=*/3, /*verbose=*/false);
    baysor::bmm(wide, /*min_molecules_drop=*/2, /*n_iters=*/6,
                /*assignment_history_depth=*/3, /*verbose=*/false);

    EXPECT_EQ(narrow.assignment, wide.assignment);
    EXPECT_EQ(narrow.assignment_confidence, wide.assignment_confidence);
    EXPECT_EQ(narrow.n_components(), wide.n_components());
    EXPECT_EQ(narrow.assignment_history.rows(), wide.assignment_history.rows());
    EXPECT_EQ(narrow.change_frac_trace, wide.change_frac_trace);
    EXPECT_EQ(narrow.components[0].guid, wide.components[0].guid);

    const auto narrow_result = baysor::make_segmentation_result(narrow);
    const auto wide_result = baysor::make_segmentation_result(wide);
    EXPECT_EQ(narrow_result.assignment, wide_result.assignment);
    EXPECT_EQ(narrow_result.n_cells, wide_result.n_cells);
}

TEST(MoleculeIdDispatch, IdsByComponentAndWorkspaceAreTyped) {
    // The per-cell grouping and the per-molecule scratch of the loop store
    // molecule IDs: their element type must follow the molecule-ID type.
    static_assert(sizeof(typename baysor::IdsByComponent<NarrowMoleculeIndex>::MolIdx) == 4,
                  "narrow grouping must stay 32-bit");
    static_assert(sizeof(typename baysor::IdsByComponent<WideMoleculeIndex>::MolIdx) == 8,
                  "wide grouping must be 64-bit");
    static_assert(sizeof(typename baysor::AssignmentHistory<NarrowMoleculeIndex>::Change) == 8,
                  "narrow history change stays 8 bytes (int32 id + int32 value)");
    static_assert(sizeof(typename baysor::AssignmentHistory<WideMoleculeIndex>::Change) == 16,
                  "wide history change holds a 64-bit molecule id");
}

// ============================================================================
// Size arithmetic above 2^31 (nothing is allocated)
// ============================================================================

TEST(MoleculeIdDispatch, CsrAndSparseSizesAboveInt32) {
    // 3.22e9 molecules, ~3 Delaunay edges each: 2 * n_edges directed entries.
    const std::int64_t n = 3220000000LL;
    const std::int64_t n_edges = 3 * n;
    const std::int64_t directed = baysor::csr_directed_edges(n_edges);
    EXPECT_EQ(directed, 2 * n_edges);
    EXPECT_GT(directed, std::numeric_limits<std::int32_t>::max());
    EXPECT_FALSE(baysor::csr_offsets_fit_int32(directed));
    EXPECT_TRUE(baysor::csr_offsets_fit_int32(std::numeric_limits<std::int32_t>::max()));

    // The wide CSR builder writes 64-bit positions; the narrow one would need
    // int32 positions for 2 * n_edges entries. Both are checked without
    // allocating: the builder's guard rejects a position type that is too
    // small for the edge count.
    const NarrowMoleculeIndex src[] = {0};
    const NarrowMoleculeIndex dst[] = {1};
    const double wt[] = {1.0};
    // The guard fires before any buffer is touched: 200000 directed entries do
    // not fit a uint16 position, so the builder throws without allocating.
    EXPECT_THROW(
        (baysor::AdjList<NarrowMoleculeIndex>::from_edge_list_with_offset<std::uint16_t>(
            src, dst, wt, 100000, 2)),
        std::length_error);
    // The int64 positions handle the same edge count (one real edge here; the
    // edge buffers are indexed by n_edges, so the test cannot pass a lying
    // count).
    const WideMoleculeIndex src64[] = {0};
    const WideMoleculeIndex dst64[] = {1};
    EXPECT_NO_THROW(
        (baysor::AdjList<WideMoleculeIndex>::from_edge_list_with_offset<std::int64_t>(
            src64, dst64, wt, 1, 2)));

    // n_molecules > int32 is rejected by the *narrow* builder (its ID type
    // cannot hold the ids) and accepted by the wide one.
    EXPECT_THROW(
        (baysor::AdjList<NarrowMoleculeIndex>::from_edge_list_with_offset<std::int64_t>(
            src, dst, wt, 1, baysor::kMaxNarrowMolecules + 1)),
        std::length_error);
    // The wide builder's only limit is the allocation itself: check the guard
    // arithmetic it uses (2 * n_edges and ids in int64).
    EXPECT_EQ(baysor::csr_directed_edges(baysor::kMaxNarrowMolecules + 1),
              2 * (baysor::kMaxNarrowMolecules + 1));
}

TEST(MoleculeIdDispatch, CountMatrixUsesSixtyFourBitIndices) {
    // The count matrices of `run` are CountMatrix: 64-bit sparse indices, so
    // the number of non-zeros is memory-bound, not 2^31-bound.
    static_assert(sizeof(baysor::CountMatrix::StorageIndex) == 8,
                  "the count matrix must use 64-bit sparse indices");
    static_assert(std::is_same<baysor::CountMatrix::StorageIndex, std::int64_t>::value,
                  "StorageIndex must be int64");
    baysor::CountMatrix m(2, 3);
    m.insert(0, 0) = 1.0f;
    m.insert(1, 2) = 2.0f;
    m.makeCompressed();
    EXPECT_EQ(m.nonZeros(), 2);
    EXPECT_EQ(static_cast<std::int64_t>(m.innerIndexPtr()[1]), 2);
}
