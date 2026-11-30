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
#include "baysor/processing/models/bmm_workspace.h"
#include "baysor/reporting/output.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/reporting/color_utils.h"
#include "test_cov_helpers.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/triangulation.h"

#include <Eigen/Dense>
#include <hdf5.h>

#include <cstdlib>
#include <type_traits>
#include <limits>
#include <string>
#include <vector>

namespace {

using baysor::NarrowMoleculeIndex;
using baysor::TypeTag;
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
    ASSERT_EQ(narrow.assignment_history.size(), wide.assignment_history.size());
    for (std::size_t t = 0; t + 1 < narrow.assignment_history.size(); ++t) {
        EXPECT_EQ(narrow.assignment_history.n_changed_after(t), wide.assignment_history.n_changed_after(t));
    }
    auto values_of = [](const baysor::AssignmentVoteTable& h, std::int64_t i) {
        std::vector<std::pair<int, int>> v;
        h.for_each_value(i, [&](int g, int c) { v.push_back({g, c}); });
        return v;
    };
    for (std::int64_t i = 0; i < narrow.n_molecules(); ++i) {
        EXPECT_EQ(values_of(narrow.assignment_history, i), values_of(wide.assignment_history, i));
    }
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
    static_assert(std::is_same_v<decltype(baysor::BmmData<2, NarrowMoleculeIndex>::assignment_history),
                                 decltype(baysor::BmmData<2, WideMoleculeIndex>::assignment_history)>,
                  "the assignment history (vote table) stores no molecule IDs");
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

// ============================================================================
// Counting sort with narrow histograms (relative write positions)
// ============================================================================

TEST(MoleculeIdDispatch, RelativeCountingSortFitsNarrowHistogram) {
    // 40 blocks x 3 groups, 1000 elements per block: 40000 elements in total
    // (above INT16_MAX) while every group stays far below it. The absolute
    // write positions do not fit an int16 histogram; the relative positions of
    // counting_sort_offsets do, which is what lets the BMM loop keep its
    // per-block histogram 32-bit at whole-slide scale (and int64 in the dense
    // prior-segmentation pass without a second buffer).
    constexpr int n_blocks = 40;
    constexpr int n_groups = 3;
    constexpr int per_block = 1000;

    // Elements per block and their groups; the element id encodes the block.
    std::vector<std::vector<int>> elems(n_blocks);
    std::vector<std::vector<int>> group_of(n_blocks);
    for (int blk = 0; blk < n_blocks; ++blk) {
        for (int k = 0; k < per_block; ++k) {
            elems[blk].push_back(blk * per_block + k);
            group_of[blk].push_back((blk + k) % n_groups);
        }
    }

    // Reference: per group, the elements of blocks in index order, then of the
    // block in insertion order (a stable counting sort).
    std::vector<std::vector<int>> reference(n_groups);
    for (int blk = 0; blk < n_blocks; ++blk) {
        for (int k = 0; k < per_block; ++k) {
            reference[group_of[blk][k]].push_back(elems[blk][k]);
        }
    }

    // Runs the production offset computation and the scatter convention
    // `out[offsets[c] + hist[blk * n_groups + c]++] = element` with hist type H.
    auto sort_with = [&](auto hist_type_tag) {
        using H = typename decltype(hist_type_tag)::type;
        std::vector<H> hist(static_cast<std::size_t>(n_blocks) * n_groups, H{0});
        for (int blk = 0; blk < n_blocks; ++blk) {
            for (int k = 0; k < per_block; ++k) {
                hist[static_cast<std::size_t>(blk) * n_groups + group_of[blk][k]]++;
            }
        }
        std::vector<std::int64_t> offsets(n_groups + 1);
        baysor::counting_sort_offsets<H>(hist.data(), n_blocks, n_groups, offsets.data());
        std::vector<int> out(static_cast<std::size_t>(offsets[n_groups]), -1);
        for (int blk = 0; blk < n_blocks; ++blk) {
            for (int k = 0; k < per_block; ++k) {
                const int c = group_of[blk][k];
                const std::size_t pos = static_cast<std::size_t>(
                    offsets[c] + hist[static_cast<std::size_t>(blk) * n_groups + c]++);
                out[pos] = elems[blk][k];
            }
        }
        return out;
    };

    const std::vector<int> narrow =
        sort_with(baysor::MoleculeIndexTag<std::int16_t>{});
    const std::vector<int> wide =
        sort_with(baysor::MoleculeIndexTag<std::int64_t>{});
    ASSERT_EQ(narrow.size(), static_cast<std::size_t>(n_blocks * per_block));
    ASSERT_EQ(wide.size(), narrow.size());

    std::vector<int> flat_reference;
    for (const auto& g : reference) flat_reference.insert(flat_reference.end(), g.begin(), g.end());
    EXPECT_EQ(wide, flat_reference);
    EXPECT_EQ(narrow, flat_reference);   // int16 histogram gives the same order

    // The bound is explicit: a group of 32768 elements does not fit int16, and
    // a group that does fit is accepted.
    EXPECT_TRUE(baysor::counting_sort_group_fits<std::int16_t>(32767));
    EXPECT_FALSE(baysor::counting_sort_group_fits<std::int16_t>(32768));
    EXPECT_TRUE(baysor::counting_sort_group_fits<NarrowMoleculeIndex>(2147483647LL));
    EXPECT_FALSE(baysor::counting_sort_group_fits<NarrowMoleculeIndex>(2147483648LL));
}

// ============================================================================
// Count-matrix writers and the NCV path: both index widths agree
// ============================================================================

namespace {

/// Reads a float dataset from an HDF5 file, or {} when it does not exist.
std::vector<float> read_h5_floats(const std::string& path, const char* name) {
    hid_t f = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) return {};
    std::vector<float> out;
    if (H5Lexists(f, name, H5P_DEFAULT) > 0) {
        hid_t ds = H5Dopen2(f, name, H5P_DEFAULT);
        if (ds >= 0) {
            hid_t space = H5Dget_space(ds);
            const hsize_t n = static_cast<hsize_t>(H5Sget_simple_extent_npoints(space));
            out.assign(static_cast<std::size_t>(n), 0.0f);
            H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
            H5Sclose(space);
            H5Dclose(ds);
        }
    }
    H5Fclose(f);
    return out;
}

} // namespace

TEST(MoleculeIdDispatch, Int64CountMatrixWritersMatchInt32) {
    baysor_test::TempDir dir("count_matrix_widths");
    const std::vector<std::string> genes = {"G1", "G2", "G3"};
    const std::vector<std::string> cells = {"cell_1", "cell_2"};

    auto fill = [&](auto si_tag) {
        using SI = typename decltype(si_tag)::type;
        Eigen::SparseMatrix<float, Eigen::RowMajor, SI> m(2, 3);
        m.insert(0, 0) = 2.0f;
        m.insert(0, 2) = 5.0f;
        m.insert(1, 1) = 7.0f;
        m.makeCompressed();
        return m;
    };
    const auto m32 = fill(TypeTag<std::int32_t>{});
    const auto m64 = fill(TypeTag<std::int64_t>{});

    // Loom (+ an expected layer), 10x HDF5 and TSV: same values, same order.
    baysor::LoomLayersT<std::int32_t> layers32;
    layers32.emplace_back("expected", &m32);
    baysor::LoomLayersT<std::int64_t> layers64;
    layers64.emplace_back("expected", &m64);
    const std::string loom32 = dir.file("a.loom"), loom64 = dir.file("b.loom");
    baysor::save_matrix_to_loom(m32, genes, cells, loom32, {}, layers32);
    baysor::save_matrix_to_loom(m64, genes, cells, loom64, {}, layers64);
    EXPECT_EQ(read_h5_floats(loom32, "/matrix"), read_h5_floats(loom64, "/matrix"));
    EXPECT_EQ(read_h5_floats(loom32, "/layers/expected"),
              read_h5_floats(loom64, "/layers/expected"));
    EXPECT_FALSE(read_h5_floats(loom64, "/matrix").empty());

    const std::string h5_32 = dir.file("a.h5"), h5_64 = dir.file("b.h5");
    baysor::save_matrix_to_10x_h5(m32, genes, cells, h5_32, /*integer_values=*/false);
    baysor::save_matrix_to_10x_h5(m64, genes, cells, h5_64, /*integer_values=*/false);
    EXPECT_EQ(read_h5_floats(h5_32, "/matrix/data"), read_h5_floats(h5_64, "/matrix/data"));

    const std::string tsv32 = dir.file("a.tsv"), tsv64 = dir.file("b.tsv");
    baysor::save_matrix_to_tsv(m32.cast<double>(), genes, cells, tsv32);
    baysor::save_matrix_to_tsv(m64.cast<double>(), genes, cells, tsv64);
    const auto read_text = [](const std::string& p) {
        std::ifstream in(p);
        return std::string(std::istreambuf_iterator<char>(in),
                           std::istreambuf_iterator<char>());
    };
    EXPECT_EQ(read_text(tsv32), read_text(tsv64));

    // as_count_matrix: promoting the narrow matrix keeps every entry.
    baysor::AnyCountMatrix any = m32;
    const auto promoted = baysor::as_count_matrix<std::int64_t>(any);
    ASSERT_EQ(promoted.nonZeros(), m32.nonZeros());
    for (int r = 0; r < m32.rows(); ++r) {
        for (int c = 0; c < m32.cols(); ++c) {
            EXPECT_EQ(promoted.coeff(r, c), m32.coeff(r, c)) << r << "," << c;
        }
    }
}

TEST(MoleculeIdDispatch, WideNcvMatchesNarrow) {
    // The NCV colour step is part of every default run. Its forced-wide
    // instantiation must give the same neighbours and colours.
    const Eigen::MatrixXd pts = grid_points(12);
    const std::vector<int> genes = [] {
        std::vector<int> g(144);
        for (int i = 0; i < 144; ++i) g[static_cast<std::size_t>(i)] = (i % 5) + 1;
        return g;
    }();
    const std::vector<double> conf(144, 0.99);

    const auto narrow_cm = baysor::neighborhood_count_matrix_subset(
        pts, genes, std::vector<std::int64_t>{0, 5, 130}, 6, 5, &conf, true, true, -1.0);
    const auto narrow_floor = baysor::neighborhood_distance_floor(pts);
    const auto narrow_vecs = baysor::project_neighborhood_vectors(
        pts, genes, 6, Eigen::MatrixXf::Constant(3, 5, 0.5f), 5, nullptr, &conf);

    ForceWideGuard guard("1");
    const auto wide_cm = baysor::neighborhood_count_matrix_subset(
        pts, genes, std::vector<std::int64_t>{0, 5, 130}, 6, 5, &conf, true, true, -1.0);
    const auto wide_floor = baysor::neighborhood_distance_floor(pts);
    const auto wide_vecs = baysor::project_neighborhood_vectors(
        pts, genes, 6, Eigen::MatrixXf::Constant(3, 5, 0.5f), 5, nullptr, &conf);

    ASSERT_EQ(narrow_cm.rows(), wide_cm.rows());
    ASSERT_EQ(narrow_cm.cols(), wide_cm.cols());
    for (int c = 0; c < narrow_cm.cols(); ++c) {
        for (int r = 0; r < narrow_cm.rows(); ++r) {
            EXPECT_EQ(narrow_cm.coeff(r, c), wide_cm.coeff(r, c)) << r << "," << c;
        }
    }
    EXPECT_EQ(narrow_floor, wide_floor);
    ASSERT_EQ(narrow_vecs.rows(), wide_vecs.rows());
    ASSERT_EQ(narrow_vecs.cols(), wide_vecs.cols());
    for (int i = 0; i < narrow_vecs.size(); ++i) {
        EXPECT_EQ(narrow_vecs.data()[i], wide_vecs.data()[i]) << i;
    }
}

