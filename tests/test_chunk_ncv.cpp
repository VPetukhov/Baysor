// The shared NCV colour model: the finalisation/projection used by a chunked
// section, and its storage in the section's GlobalParams.

#include <gtest/gtest.h>

#include "baysor/chunked/chunk_ncv.h"
#include "baysor/processing/global_params.h"
#include "baysor/processing/ncv_model.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/processing/color_utils.h"
#include "baysor/utils/thread_pool.h"

#include "test_cov_helpers.h"

#include <Eigen/Dense>

#include <algorithm>
#include <random>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using baysor_test::PoolSizeGuard;
using baysor_test::TempDir;

struct ThreeGroups {
    Eigen::MatrixXd pos;
    std::vector<int> genes;
    std::vector<double> confidence;
};

ThreeGroups three_groups() {
    constexpr int groups = 3;
    constexpr int per_group = 32;
    constexpr int n = groups * per_group;
    ThreeGroups data;
    data.pos = Eigen::MatrixXd(2, n);
    data.genes.resize(static_cast<std::size_t>(n));
    data.confidence.assign(static_cast<std::size_t>(n), 0.99);
    for (int g = 0; g < groups; ++g) {
        for (int i = 0; i < per_group; ++i) {
            const int idx = g * per_group + i;
            data.pos(0, idx) = 30.0 * g + 0.5 * i;
            data.pos(1, idx) = 5.0 * (i % 6);
            data.genes[static_cast<std::size_t>(idx)] = 1 + g;
        }
    }
    return data;
}

}  // namespace

TEST(ChunkNcv, FinalizedModelProjectsTheInMemoryColors) {
    PoolSizeGuard pool(1);
    const ThreeGroups data = three_groups();
    const auto basis = baysor::fit_ncv_basis_model(
        data.pos, data.genes, /*n_genes=*/3, data.confidence,
        /*k_neighbors=*/8, /*basis_sample_size=*/100000, /*n_components=*/20);
    ASSERT_GT(basis.basis_ids.size(), 1u);

    std::vector<double> basis_confidence(basis.basis_ids.size());
    for (std::size_t i = 0; i < basis.basis_ids.size(); ++i) {
        basis_confidence[i] = data.confidence[static_cast<std::size_t>(basis.basis_ids[i])];
    }
    baysor::NcvColorModel model = baysor::finalize_ncv_color_model(
        basis.basis_ids, basis_confidence, basis.basis_vecs,
        /*sample_size=*/24, /*seed=*/7, /*n_pca_dims=*/3, /*graph_k=*/15,
        /*include_report_umap=*/true);
    model.spatial_k = basis.spatial_k;
    model.n_components = static_cast<int>(basis.gene_emb_t.rows());
    model.distance_floor = basis.distance_floor;
    model.gene_emb_t = basis.gene_emb_t;
    ASSERT_TRUE(model.usable());
    EXPECT_EQ(model.sample_ids.size(), model.sample_umap_x.size());
    EXPECT_EQ(model.sample_ids.size(), model.sample_umap_y.size());
    EXPECT_GT(model.sample_ids.size(), 0u);

    std::vector<std::int64_t> query_ids(static_cast<std::size_t>(data.genes.size()));
    for (std::size_t i = 0; i < query_ids.size(); ++i) query_ids[i] = static_cast<std::int64_t>(i);
    std::vector<std::uint32_t> ours(query_ids.size());
    baysor::project_ncv_colors_streaming(
        model, data.pos, data.genes, /*n_genes=*/3, &query_ids,
        [&](std::int64_t first, const std::vector<std::uint32_t>& block) {
            std::copy(block.begin(), block.end(), ours.begin() + first);
        });

    baysor::NcvFullOptions opts;
    opts.sample_size = 24;
    opts.seed = 7;
    opts.n_pca_dims = 3;
    const std::vector<std::uint32_t> reference = baysor::ncv_full_colors(
        data.pos, data.genes, /*n_genes=*/3, data.confidence, /*k_neighbors=*/8, opts);
    EXPECT_EQ(ours, reference);

    // The report data is the sample of the model, in the basis' global ids.
    for (std::int64_t id : model.sample_ids) EXPECT_LT(id, static_cast<std::int64_t>(data.genes.size()));
    for (double x : model.sample_umap_x) EXPECT_TRUE(std::isfinite(x));
    for (double y : model.sample_umap_y) EXPECT_TRUE(std::isfinite(y));
}

TEST(ChunkNcv, ModelRoundTripsThroughGlobalParams) {
    baysor::GlobalParams params;
    params.genes = {"A", "B", "C"};
    params.gene_counts = {3, 2, 1};
    baysor::NcvColorModel model;
    model.spatial_k = 7;
    model.n_components = 2;
    model.distance_floor = 0.25;
    model.anchor_ids = {10, 20, 30};
    model.anchor_confidence = {0.99, 0.9, 0.8};
    model.gene_emb_t = Eigen::MatrixXf(2, 3);
    model.gene_emb_t << 1.0f, 2.0f, 3.0f,
                        4.0f, 5.0f, 6.0f;
    model.basis_vecs = Eigen::MatrixXf(2, 3);
    model.basis_vecs << 7.0f, 8.0f, 9.0f,
                        10.0f, 11.0f, 12.0f;
    model.sample_ids = {10, 30};
    model.sample_umap_x = {0.1, 0.2};
    model.sample_umap_y = {-0.1, -0.2};
    model.interp_k = 2;
    model.interp_sample_mean = Eigen::VectorXf(2);
    model.interp_sample_mean << 0.3f, 0.4f;
    model.interp_pca_basis = Eigen::MatrixXf(2, 2);
    model.interp_pca_basis << 1.0f, 0.0f,
                              0.0f, 1.0f;
    model.interp_anchor_pca = Eigen::MatrixXd(2, 2);
    model.interp_anchor_pca << 0.5, 0.6,
                               0.7, 0.8;
    model.interp_anchor_emb = Eigen::MatrixXd(3, 2);
    model.interp_anchor_emb << 1.5, 2.5,
                               3.5, 4.5,
                               5.5, 6.5;
    model.lab.l_min = 11.0;
    model.lab.l_max = 89.0;
    model.lab.trim_frac = 0.02;
    model.lab.row_q_lo = {0.1, 0.2, 0.3};
    model.lab.max_val = 1.25;
    params.ncv = model;

    TempDir tmp("chunk_ncv_params");
    const std::string path = tmp.file("params.json");
    baysor::write_global_params(path, params);
    EXPECT_TRUE(std::filesystem::exists(baysor::global_params_ncv_path(path)));
    {
        // A relative parameters path (a run with a relative -o, including the
        // default `segmentation`) writes the companion next to the JSON and
        // reads it back (BMM3-1).
        TempDir rel("chunk_ncv_params_rel");
        std::filesystem::create_directories(rel.file("sub"));
        const std::filesystem::path cwd = std::filesystem::current_path();
        std::filesystem::current_path(rel.file(""));
        baysor::write_global_params("sub/global-params-1.json", params);
        const bool written = std::filesystem::exists("sub/global-params-1.ncv.bin");
        const baysor::GlobalParams back = baysor::read_global_params("sub/global-params-1.json");
        std::filesystem::current_path(cwd);
        EXPECT_TRUE(written);
        ASSERT_TRUE(back.ncv.has_value());
        EXPECT_EQ(back.ncv->anchor_ids, model.anchor_ids);
    }
    const baysor::GlobalParams read = baysor::read_global_params(path);

    ASSERT_TRUE(read.ncv.has_value());
    const baysor::NcvColorModel& got = *read.ncv;
    EXPECT_EQ(got.spatial_k, model.spatial_k);
    EXPECT_EQ(got.n_components, model.n_components);
    EXPECT_DOUBLE_EQ(got.distance_floor, model.distance_floor);
    EXPECT_EQ(got.anchor_ids, model.anchor_ids);
    EXPECT_EQ(got.anchor_confidence, model.anchor_confidence);
    EXPECT_EQ(std::memcmp(got.gene_emb_t.data(), model.gene_emb_t.data(),
                          static_cast<std::size_t>(model.gene_emb_t.size()) * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(got.basis_vecs.data(), model.basis_vecs.data(),
                          static_cast<std::size_t>(model.basis_vecs.size()) * sizeof(float)), 0);
    EXPECT_EQ(got.sample_ids, model.sample_ids);
    EXPECT_EQ(got.sample_umap_x, model.sample_umap_x);
    EXPECT_EQ(got.sample_umap_y, model.sample_umap_y);
    EXPECT_EQ(std::memcmp(got.interp_sample_mean.data(), model.interp_sample_mean.data(),
                          static_cast<std::size_t>(model.interp_sample_mean.size()) * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(got.interp_pca_basis.data(), model.interp_pca_basis.data(),
                          static_cast<std::size_t>(model.interp_pca_basis.size()) * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(got.interp_anchor_pca.data(), model.interp_anchor_pca.data(),
                          static_cast<std::size_t>(model.interp_anchor_pca.size()) * sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(got.interp_anchor_emb.data(), model.interp_anchor_emb.data(),
                          static_cast<std::size_t>(model.interp_anchor_emb.size()) * sizeof(double)), 0);
    EXPECT_DOUBLE_EQ(got.lab.l_min, model.lab.l_min);
    EXPECT_DOUBLE_EQ(got.lab.max_val, model.lab.max_val);
    EXPECT_EQ(got.lab.row_q_lo, model.lab.row_q_lo);
}


// The fast colours' model fields survive the parameters file (format version 2).
TEST(ChunkNcv, FastModelRoundTripsThroughGlobalParams) {
    baysor::GlobalParams params;
    params.genes = {"A", "B"};
    baysor::NcvColorModel model;
    model.spatial_k = 11;
    model.n_components = 2;
    model.distance_floor = 0.125;
    model.gene_emb_t = Eigen::MatrixXf(2, 2);
    model.gene_emb_t << 1.5f, -2.5f,
                        0.5f, 3.5f;
    model.fast = true;
    model.fast_gene_coords = Eigen::MatrixXf(3, 2);
    model.fast_gene_coords << 1.0f, 2.0f,
                              3.0f, 4.0f,
                              5.0f, 6.0f;
    model.fast_gene_fallback << 0.25f, -0.5f, 0.75f;
    model.fast_gene_used = {1, 0};
    model.fast_gene_used_count = 1;
    model.fast_gene_pca = true;
    model.fast_rounds = 17;
    model.fast_target_spread = 2.25;
    model.fast_graph_spread = 2.5;
    model.fast_calibration_molecules = 1234;
    params.ncv = model;
    ASSERT_TRUE(params.ncv->usable());

    TempDir tmp("chunk_ncv_fast_params");
    const std::string path = tmp.file("params.json");
    baysor::write_global_params(path, params);
    const baysor::GlobalParams read = baysor::read_global_params(path);
    ASSERT_TRUE(read.ncv.has_value());
    const baysor::NcvColorModel& got = *read.ncv;
    EXPECT_TRUE(got.fast);
    EXPECT_EQ(got.spatial_k, 11);
    EXPECT_EQ(got.fast_rounds, 17);
    EXPECT_EQ(got.fast_gene_used_count, 1);
    EXPECT_TRUE(got.fast_gene_pca);
    EXPECT_DOUBLE_EQ(got.fast_target_spread, 2.25);
    EXPECT_DOUBLE_EQ(got.fast_graph_spread, 2.5);
    EXPECT_EQ(got.fast_calibration_molecules, 1234);
    EXPECT_EQ(got.fast_gene_used, model.fast_gene_used);
    EXPECT_EQ(got.fast_gene_fallback, model.fast_gene_fallback);
    ASSERT_EQ(got.fast_gene_coords.rows(), 3);
    ASSERT_EQ(got.fast_gene_coords.cols(), 2);
    EXPECT_EQ(std::memcmp(got.fast_gene_coords.data(), model.fast_gene_coords.data(),
                          static_cast<std::size_t>(model.fast_gene_coords.size()) * sizeof(float)), 0);
    EXPECT_TRUE(got.usable());
    // A fast model projects nothing: the interpolation is absent.
    EXPECT_EQ(got.interp_anchor_emb.cols(), 0);
}

// Every run's Lab-map sample follows the processing (spatial) order, mapped
// back to the averaged file's store-row columns. The same helper serves one
// chunk and each chunk of a cut section, at either molecule-ID width of the
// chunk's row map.
template <class IdxT>
void check_lab_sample() {
    using Rows = std::vector<IdxT>;
    // Processing rows 0..5 map to store rows 3, 0, 5, 1, 4, 2. Three of the
    // six positions are sampled: 0, 2, 4 (processing rows -> store rows 3, 5,
    // 4); the averaged file is in store order, so its columns are those rows.
    std::vector<std::uint8_t> core = {1, 1, 1, 1, 1, 1};
    Rows store_row = {3, 0, 5, 1, 4, 2};
    auto columns_of = [](std::int64_t core_rows, const std::vector<std::int64_t>& positions,
                         std::int64_t offset, const std::vector<std::uint8_t>& core,
                         const Rows& store_row) {
        return baysor::chunk_lab_sample_columns(core_rows, positions.data(), positions.size(),
                                                offset, core, store_row);
    };
    auto columns = columns_of(6, {0, 2, 4}, 0, core, store_row);
    EXPECT_EQ(columns, (std::vector<std::int64_t>{3, 5, 4}));
    // Positions chosen by a section-wide sample need not be evenly spaced in
    // one chunk (here a cut section's local positions 1 and 4), and come with
    // the chunk's offset in the section's processing order.
    columns = columns_of(6, {11, 14}, 10, core, store_row);
    EXPECT_EQ(columns, (std::vector<std::int64_t>{0, 4}));

    // With halo rows only the core rows are candidates, and their columns are
    // the ranks of their store rows among the core rows.
    core = {1, 0, 1, 1, 0, 1};
    store_row = {2, 0, 5, 1, 3, 4};
    columns = columns_of(4, {0, 2}, 0, core, store_row);
    EXPECT_EQ(columns, (std::vector<std::int64_t>{1, 0}));

    // All rows sample in processing order; bad maps and positions are refused.
    core = {1, 1, 1, 1, 1, 1};
    columns = columns_of(6, {0, 1, 2, 3, 4, 5}, 0, core, {3, 0, 5, 1, 4, 2});
    EXPECT_EQ(columns, (std::vector<std::int64_t>{3, 0, 5, 1, 4, 2}));
    core = {1, 0, 1, 1, 0, 1};
    EXPECT_THROW(columns_of(4, {0, 2}, 0, core, {2, 0, 1, 1, 3, 4}), std::runtime_error);
    EXPECT_THROW(columns_of(4, {0, 2}, 0, core, {2, 0, 5, 1, 3, 4, 4}), std::invalid_argument);
    EXPECT_THROW(columns_of(4, {4}, 0, core, {2, 0, 5, 1, 3, 4}), std::invalid_argument);
}

TEST(ChunkNcv, LabSampleFollowsTheProcessingOrder) {
    check_lab_sample<baysor::NarrowMoleculeIndex>();
    check_lab_sample<baysor::WideMoleculeIndex>();
}

// `chunk-<id>.ncvavg`: the averaged gene coordinates of the core rows.
TEST(ChunkNcv, AveragedCoordinatesRoundTrip) {
    TempDir tmp("chunk_ncv_average");
    Eigen::MatrixXf averaged(3, 4);
    averaged << 1.0f, 2.0f, 3.0f, 4.0f,
                -1.0f, -2.0f, -3.0f, -4.0f,
                0.5f, 0.25f, 0.125f, 0.0625f;
    baysor::write_chunk_ncv_average(tmp.path.string(), 7, averaged);
    EXPECT_TRUE(std::filesystem::exists(baysor::chunk_ncv_average_path(tmp.path.string(), 7)));
    const Eigen::MatrixXf read = baysor::read_chunk_ncv_average(tmp.path.string(), 7, 4);
    ASSERT_EQ(read.rows(), 3);
    ASSERT_EQ(read.cols(), 4);
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 3; ++r) EXPECT_FLOAT_EQ(read(r, c), averaged(r, c));
    }
    // A wrong core count and a foreign chunk are refused.
    EXPECT_THROW_MSG(baysor::read_chunk_ncv_average(tmp.path.string(), 7, 5),
                     std::runtime_error, "core rows");
    EXPECT_THROW_MSG(baysor::read_chunk_ncv_average(tmp.path.string(), 8, 4),
                     std::runtime_error, "cannot open");
}

// The reusable anchor index gives the same neighbours as a knn_parallel call:
// the NCV projection queries every block of a chunk against the same anchors,
// and a fresh index per block (the KD-tree build of 100 k anchors, a hundred
// times per chunk) is what the reuse removes.
TEST(ChunkNcv, ReusableAnchorIndexMatchesKnnParallel) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> coord(-1.0, 1.0);
    constexpr int kAnchors = 5000;
    constexpr int kDim = 4;
    Eigen::MatrixXd anchors(kDim, kAnchors);
    for (int i = 0; i < kAnchors; ++i) {
        for (int d = 0; d < kDim; ++d) anchors(d, i) = coord(rng);
    }
    // Duplicate anchors: equal distances, so the tie order matters.
    for (int i = 0; i < 200; ++i) anchors.col(kAnchors - 1 - i) = anchors.col(i);
    Eigen::MatrixXd queries(kDim, 1000);
    for (int i = 0; i < queries.cols(); ++i) {
        for (int d = 0; d < kDim; ++d) queries(d, i) = coord(rng);
    }
    const baysor::KnnIndex index(anchors);
    for (int k : {1, 3, 15, 40}) {
        const auto reference = baysor::knn_parallel(anchors, queries, k);
        const auto got = index.knn(queries, k);
        ASSERT_EQ(got.n, reference.n);
        ASSERT_EQ(got.k, reference.k);
        for (std::int64_t i = 0; i < got.n; ++i) {
            for (int j = 0; j < got.k; ++j) {
                EXPECT_EQ(got.idx_row(i)[j], reference.idx_row(i)[j])
                    << "k=" << k << " row " << i << " neighbour " << j;
                EXPECT_EQ(std::memcmp(&got.dist_row(i)[j], &reference.dist_row(i)[j],
                                      sizeof(double)), 0)
                    << "k=" << k << " row " << i << " neighbour " << j;
            }
        }
    }
}

// The hash-keyed per-bin anchor sample (NCV-OD-2) is order-free and streams:
// the same candidates in another order, or in chunks, give the same anchors.
TEST(ChunkNcv, AnchorSampleIsOrderFreeAndStreaming) {
    std::mt19937 rng(19);
    std::uniform_real_distribution<double> coord(0.0, 100.0);
    std::vector<baysor::NcvAnchorCandidate> candidates;
    for (std::int64_t i = 0; i < 5000; ++i) {
        const double x = std::floor(coord(rng) * 2.0) / 2.0;
        const double y = std::floor(coord(rng) * 2.0) / 2.0;
        const int gene = 1 + static_cast<int>(i % 7);
        candidates.push_back(baysor::make_ncv_anchor_candidate(i, x, y, 0.0, gene));
    }
    const baysor::NcvAnchorGrid grid(0.0, 100.0, 0.0, 100.0, 200);
    auto run = [&](const std::vector<baysor::NcvAnchorCandidate>& order) {
        baysor::NcvAnchorSampler sampler(grid, 200);
        for (const auto& c : order) sampler.count(c.x, c.y);
        sampler.finish_counts();
        for (const auto& c : order) sampler.add(c);
        return sampler.finish();
    };
    const auto a = run(candidates);
    std::vector<baysor::NcvAnchorCandidate> shuffled = candidates;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    const auto b = run(shuffled);
    ASSERT_EQ(a.size(), b.size());
    ASSERT_EQ(a.size(), 200u);
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].key, b[i].key);
        EXPECT_EQ(a[i].row, b[i].row);
    }
}
