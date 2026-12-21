// Tests for color_utils.cpp and gene_structure.cpp: NCV colour embeddings and
// the gene-structure analysis.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <filesystem>

#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/color_utils.h"
#include "baysor/processing/bmm_algorithm/gene_structure.h"
#include "baysor/reporting/report_image.h"

#include "test_cov_helpers.h"
#include "test_mrf_reference.h"

namespace {

baysor::MoleculeGraph chain_adj_list(int n_molecules) {
    return baysor_test::as_graph(baysor_test::chain_adj(n_molecules));
}

// 3 spatially separated groups of 24 molecules, one gene per group.
struct GeneGroups {
    Eigen::MatrixXd pos;
    std::vector<int> genes;
    std::vector<double> confidence;
};

GeneGroups three_gene_groups() {
    constexpr int per_group = 24;
    GeneGroups d{Eigen::MatrixXd(2, 3 * per_group), {}, std::vector<double>(3 * per_group, 0.99)};
    for (int g = 0; g < 3; ++g) {
        for (int i = 0; i < per_group; ++i) {
            d.pos.col(g * per_group + i) << 30.0 * g + 0.5 * i, 5.0 * (i % 6);
            d.genes.push_back(1 + g);
        }
    }
    return d;
}

Eigen::MatrixXf random_vecs(int rows, int cols, unsigned seed) {
    Eigen::MatrixXf m(rows, cols);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) m(r, c) = dist(rng);
    return m;
}

} // namespace

// ============================================================================
// color_utils: NCV colour embedding variants
// ============================================================================

TEST(ColorUtils, ReportEmbeddingReturnsAnchorDiagnostics) {
    Eigen::MatrixXf mol_vecs = random_vecs(8, 60, /*seed=*/42);
    std::vector<double> confidence(60, 0.99);
    std::vector<std::int64_t> ids(60);
    for (int i = 0; i < 60; ++i) ids[static_cast<std::size_t>(i)] = i;

    Eigen::MatrixXd lab;
    const auto model = baysor::finalize_ncv_color_model(
        ids, confidence, mol_vecs, /*sample_size=*/30, /*seed=*/5,
        /*n_pca_dims=*/4, /*graph_k=*/10, /*include_report_umap=*/true, &lab);

    const auto colors = baysor::embedding_to_hex(lab);
    ASSERT_EQ(colors.size(), 60u);
    for (const auto& c : colors) {
        ASSERT_EQ(c.size(), 7u);
        EXPECT_EQ(c[0], '#');
    }
    ASSERT_EQ(model.sample_ids.size(), 30u);
    ASSERT_EQ(model.sample_umap_x.size(), model.sample_ids.size());
    ASSERT_EQ(model.sample_umap_y.size(), model.sample_ids.size());
    EXPECT_EQ(model.anchor_count, 60);
    EXPECT_DOUBLE_EQ(model.chosen_threshold, 0.95);
    for (std::int64_t id : model.sample_ids) {
        EXPECT_GE(id, 0);
        EXPECT_LT(id, 60);
    }
    for (double v : model.sample_umap_x) EXPECT_TRUE(std::isfinite(v));
    for (double v : model.sample_umap_y) EXPECT_TRUE(std::isfinite(v));
}

TEST(ColorUtils, ColorEmbeddingFallsBackWithTooFewComponents) {
    // n_components < 3 -> UMAP cannot run, everything falls back to grey.
    Eigen::MatrixXf mol_vecs = random_vecs(2, 10, /*seed=*/7);
    std::vector<double> confidence(10, 0.99);

    baysor::NcvFullOptions opts;
    opts.sample_size = 5;
    auto colors = baysor::ncv_colors_of_vectors(mol_vecs, confidence, opts);
    ASSERT_EQ(colors.size(), 10u);
    for (const auto& c : colors) EXPECT_EQ(c, 0x808080u);
}

namespace {

baysor::NcvFullOptions small_full_options() {
    baysor::NcvFullOptions opts;
    opts.basis_sample_size = 48;
    opts.sample_size = 24;
    opts.seed = 7;
    opts.n_pca_dims = 3;
    opts.graph_k = 15;
    return opts;
}

// The chunk path's report projection: project the vectors, sum them per gene
// and fill the report points from the model.
void project_with_report(const baysor::NcvColorModel& model,
                         const Eigen::MatrixXd& pos, const std::vector<int>& genes,
                         int n_genes, std::vector<std::uint32_t>* colors,
                         baysor::NcvReportEmbedding* res) {
    Eigen::MatrixXd gene_sum = Eigen::MatrixXd::Zero(model.n_components, model.gene_emb_t.cols());
    std::vector<std::int64_t> gene_molecules(static_cast<std::size_t>(n_genes), 0);
    if (colors) colors->assign(pos.cols(), baysor::kNcvFallbackColor);
    baysor::project_ncv_colors_streaming(
        model, pos, genes, n_genes, nullptr,
        [&](std::int64_t first, const std::vector<std::uint32_t>& block) {
            if (colors) std::copy(block.begin(), block.end(),
                                  colors->begin() + static_cast<std::ptrdiff_t>(first));
        },
        [&](std::int64_t, const std::vector<std::int64_t>& ids,
            const Eigen::MatrixXf& vecs) {
            for (std::size_t j = 0; j < ids.size(); ++j) {
                const int g = genes[static_cast<std::size_t>(ids[j])] - 1;
                if (g < 0 || g >= n_genes) continue;
                gene_sum.col(g) += vecs.col(static_cast<Eigen::Index>(j)).cast<double>();
                ++gene_molecules[static_cast<std::size_t>(g)];
            }
        },
        /*block_size=*/32768);
    if (res) baysor::fill_gene_report_points(model, gene_sum, gene_molecules, *res);
}

baysor::NcvColorModel color_model_from_basis(const baysor::NcvBasisModel& basis,
                                             const std::vector<double>& confidence,
                                             const baysor::NcvFullOptions& opts,
                                             int k_neighbors) {
    std::vector<double> basis_conf(basis.basis_ids.size());
    for (std::size_t i = 0; i < basis.basis_ids.size(); ++i) {
        basis_conf[i] = confidence[static_cast<std::size_t>(basis.basis_ids[i])];
    }
    baysor::NcvColorModel model = baysor::finalize_ncv_color_model(
        basis.basis_ids, basis_conf, basis.basis_vecs, opts.sample_size, opts.seed,
        opts.n_pca_dims, opts.graph_k, /*include_report_umap=*/true);
    model.spatial_k = k_neighbors;
    model.distance_floor = basis.distance_floor;
    model.gene_emb_t = basis.gene_emb_t;
    return model;
}

} // namespace

TEST(ColorUtils, ReportEmbeddingStreamsWithFreshBasisFit) {
    const auto [pos, genes, confidence] = three_gene_groups();
    const size_t n = genes.size();
    const auto opts = small_full_options();

    const auto basis = baysor::fit_ncv_basis_model(
        pos, genes, /*n_genes=*/3, confidence, /*k_neighbors=*/8,
        opts.basis_sample_size, /*n_components=*/20);
    ASSERT_GT(basis.basis_ids.size(), 1u);
    const auto model = color_model_from_basis(basis, confidence, opts, /*k_neighbors=*/8);
    ASSERT_TRUE(model.usable());

    baysor::NcvReportEmbedding res;
    std::vector<std::uint32_t> colors;
    project_with_report(model, pos, genes, /*n_genes=*/3, &colors, &res);

    ASSERT_EQ(colors.size(), n);
    std::set<std::uint32_t> unique(colors.begin(), colors.end());
    EXPECT_GT(unique.size(), 1u);

    // One point per gene with molecules, in the same space, with a colour and
    // a molecule count. The three gene groups cover every molecule.
    ASSERT_EQ(res.gene_ids.size(), 3u);
    ASSERT_EQ(res.gene_molecules.size(), res.gene_ids.size());
    ASSERT_EQ(res.gene_umap_x.size(), res.gene_ids.size());
    ASSERT_EQ(res.gene_umap_y.size(), res.gene_ids.size());
    ASSERT_EQ(res.gene_colors.size(), res.gene_ids.size());
    long long gene_total = 0;
    for (size_t i = 0; i < res.gene_ids.size(); ++i) {
        EXPECT_GE(res.gene_ids[i], 0);
        EXPECT_LT(res.gene_ids[i], 3);
        EXPECT_GT(res.gene_molecules[i], 0);
        gene_total += res.gene_molecules[i];
        EXPECT_TRUE(std::isfinite(res.gene_umap_x[i]));
        EXPECT_TRUE(std::isfinite(res.gene_umap_y[i]));
        ASSERT_EQ(baysor::hex_color(res.gene_colors[i]).size(), 7u);
        EXPECT_EQ(baysor::hex_color(res.gene_colors[i])[0], '#');
    }
    EXPECT_EQ(gene_total, static_cast<long long>(n));
}

TEST(ColorUtils, ReportEmbeddingFillsGenesFromAProjectedModel) {
    const auto [pos, genes, confidence] = three_gene_groups();
    const auto opts = small_full_options();

    const auto projected = baysor::fit_ncv_projected_model(
        pos, genes, /*n_genes=*/3, confidence,
        /*k_neighbors=*/8, /*basis_sample_size=*/48, /*n_components=*/20,
        /*include_full_projection=*/false);
    ASSERT_GT(projected.basis.basis_ids.size(), 1u);
    const auto model = color_model_from_basis(projected.basis, confidence, opts, /*k_neighbors=*/8);
    ASSERT_TRUE(model.usable());

    baysor::NcvReportEmbedding res;
    project_with_report(model, pos, genes, /*n_genes=*/3, nullptr, &res);

    ASSERT_EQ(res.gene_ids.size(), 3u);
    for (size_t i = 0; i < res.gene_ids.size(); ++i) {
        EXPECT_GT(res.gene_molecules[i], 0);
        EXPECT_TRUE(std::isfinite(res.gene_umap_x[i]));
        EXPECT_TRUE(std::isfinite(res.gene_umap_y[i]));
        EXPECT_EQ(baysor::hex_color(res.gene_colors[i]).size(), 7u);
    }
}

TEST(ColorUtils, ReportEmbeddingStreamsFallsBackWhenAnchorsBelowThreshold) {
    constexpr int n = 4;
    Eigen::MatrixXd pos(2, n);
    pos << 0.0, 1.0, 0.0, 1.0,
           0.0, 0.0, 1.0, 1.0;
    std::vector<int> genes = {1, 2, 1, 2};
    std::vector<double> confidence(n, 0.1);  // nothing passes the 0.5 floor

    baysor::NcvFullOptions opts;
    opts.basis_sample_size = 100;
    opts.sample_size = 20;
    opts.seed = 1;
    opts.n_pca_dims = 3;
    opts.graph_k = 10;
    const auto colors = baysor::ncv_full_colors(pos, genes, /*n_genes=*/2, confidence,
                                                /*k_neighbors=*/6, opts);
    ASSERT_EQ(colors.size(), static_cast<size_t>(n));
    for (const auto& c : colors) EXPECT_EQ(c, 0x808080u);

    baysor::NcvColorModel empty_model;
    baysor::NcvReportEmbedding res;
    baysor::fill_gene_report_points(empty_model, Eigen::MatrixXd(), {}, res);
    EXPECT_TRUE(res.gene_ids.empty());
}

TEST(ColorUtils, FitNcvBasisModelDownsamplesSpatialGridSelection) {
    // 60 candidates spread over only 3 of 4 grid bins (top-right is empty):
    // the grid pass overshoots basis_sample_size=4 (6 ids), so the explicit
    // downsampling pass runs.
    constexpr int n = 60;
    Eigen::MatrixXd pos(2, n);
    std::vector<int> genes(n);
    std::vector<double> confidence(n, 0.99);
    for (int i = 0; i < n; ++i) {
        const int q = i % 3;
        if (q == 0) {          // top-left: x < 5, y >= 5
            pos(0, i) = (i % 5) * 0.9;
            pos(1, i) = 5.0 + (i % 4) * 1.1;
        } else if (q == 1) {   // bottom-left: x < 5, y < 5
            pos(0, i) = (i % 5) * 0.9;
            pos(1, i) = (i % 4) * 1.1;
        } else {               // bottom-right: x >= 5, y < 5
            pos(0, i) = 5.0 + (i % 5) * 0.9;
            pos(1, i) = (i % 4) * 1.1;
        }
        genes[i] = 1 + (i % 3);
    }

    auto model = baysor::fit_ncv_basis_model(pos, genes, /*n_genes=*/3, confidence,
                                             /*k_neighbors=*/2, /*basis_sample_size=*/4, /*n_components=*/6);

    EXPECT_EQ(model.basis_ids.size(), 4u);  // exactly the requested budget
    EXPECT_EQ(model.spatial_k, 2);
    EXPECT_GT(model.distance_floor, 0.0);
    EXPECT_GT(model.gene_emb_t.size(), 0);
    std::set<std::int64_t> unique(model.basis_ids.begin(), model.basis_ids.end());
    EXPECT_EQ(unique.size(), model.basis_ids.size());  // no duplicates
}

// ============================================================================
// gene_structure.cpp
// ============================================================================

TEST(GeneStructure, PairwiseCorrelationRespectsConfidenceThreshold) {
    constexpr int n = 8;
    std::vector<int> genes = {1, 2, 1, 2, 1, 2, 1, 2};
    auto adj = chain_adj_list(n);

    std::vector<double> high(n, 0.99);
    auto cor = baysor::pairwise_gene_spatial_cor(genes, high, adj);
    ASSERT_EQ(cor.rows(), 2);
    ASSERT_EQ(cor.cols(), 2);
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
            EXPECT_GE(cor(r, c), 0.0);
            EXPECT_LE(cor(r, c), 1.0 + 1e-9);
        }
    }
    // On a strictly alternating chain each gene only neighbours the other one.
    EXPECT_GT(cor(0, 1), 0.0);
    EXPECT_GT(cor(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(cor(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(cor(1, 1), 0.0);

    // Everything below the 0.95 default threshold is skipped.
    std::vector<double> low(n, 0.9);
    auto zero = baysor::pairwise_gene_spatial_cor(genes, low, adj);
    ASSERT_EQ(zero.rows(), 2);
    EXPECT_DOUBLE_EQ(zero.sum(), 0.0);
}

TEST(GeneStructure, EstimateEmbeddingWithPositiveCorrelations) {
    constexpr int n = 12;
    std::vector<int> genes = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    std::vector<std::string> names = {"A", "B", "C", "D"};
    std::vector<double> confidence(n, 1.0);
    auto adj = chain_adj_list(n);

    auto emb = baysor::estimate_gene_structure_embedding(genes, names, confidence, adj,
                                                         /*seed=*/7);

    EXPECT_EQ(emb.gene_names, names);
    ASSERT_EQ(emb.x.size(), 4u);
    ASSERT_EQ(emb.y.size(), 4u);
    ASSERT_EQ(emb.marker_sizes.size(), 4u);
    const double log3 = std::log(3.0);  // each gene has exactly 3 molecules
    for (int i = 0; i < 4; ++i) {
        EXPECT_TRUE(std::isfinite(emb.x[i]));
        EXPECT_TRUE(std::isfinite(emb.y[i]));
        EXPECT_NEAR(emb.marker_sizes[i], log3, 1e-12);
    }
}

// A crop that leaves zero molecules reaches the gene-structure step with no
// genes at all: `baysor preview` on such a window used to dereference the end
// of the empty gene vector (SIGSEGV after "Estimating gene structure...").
TEST(GeneStructure, EmptyInputGivesAnEmptyEmbedding) {
    const baysor::MoleculeGraph empty;
    const auto emb = baysor::estimate_gene_structure_embedding({}, {}, {}, empty);
    EXPECT_TRUE(emb.x.empty());
    EXPECT_TRUE(emb.y.empty());
    EXPECT_TRUE(emb.gene_names.empty());
    EXPECT_TRUE(emb.marker_sizes.empty());
    // Gene names but no molecules: the names stay, at the zero count.
    const std::vector<std::string> names = {"A", "B"};
    const auto emb2 = baysor::estimate_gene_structure_embedding({}, names, {}, empty);
    EXPECT_EQ(emb2.gene_names, names);
    ASSERT_EQ(emb2.x.size(), 2u);
    EXPECT_EQ(emb2.marker_sizes[0], 0.0);
}

TEST(GeneStructure, EstimateEmbeddingWithoutPositiveCorrelations) {
    constexpr int n = 12;
    // Last molecule carries gene id 0 (ignored by the counting loop) and all
    // confidences are below the 0.95 threshold, so no positive correlations
    // exist and min_cor/max_cor keep their defaults.
    std::vector<int> genes = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 0};
    std::vector<std::string> names = {"A", "B", "C", "D"};
    std::vector<double> confidence(n, 0.5);
    auto adj = chain_adj_list(n);

    auto emb = baysor::estimate_gene_structure_embedding(genes, names, confidence, adj,
                                                         /*seed=*/7);

    EXPECT_EQ(emb.gene_names, names);
    ASSERT_EQ(emb.x.size(), 4u);
    ASSERT_EQ(emb.y.size(), 4u);
    ASSERT_EQ(emb.marker_sizes.size(), 4u);
    const double log3 = std::log(3.0);
    const double log2 = std::log(2.0);  // gene D only has 2 valid molecules
    EXPECT_NEAR(emb.marker_sizes[0], log3, 1e-12);
    EXPECT_NEAR(emb.marker_sizes[1], log3, 1e-12);
    EXPECT_NEAR(emb.marker_sizes[2], log3, 1e-12);
    EXPECT_NEAR(emb.marker_sizes[3], log2, 1e-12);
    for (int i = 0; i < 4; ++i) {
        EXPECT_TRUE(std::isfinite(emb.x[i]));
        EXPECT_TRUE(std::isfinite(emb.y[i]));
    }
}

// ============================================================================
// BUG-5: tiny datasets in the NCV colour embedding
// ============================================================================
//
// `baysor run` and `segfree` aborted on tiny datasets: the PCA truncation
// n_pca = min(n_pca_dims, n_components) could exceed the columns of the thin
// SVD basis (fewer anchors than n_pca_dims), and graph_k <= 0 left the
// interpolation k-NN empty. The truncation is clamped by the number of
// anchors and the k-NN k to >= 1. The out-of-bounds reads abort only with
// Eigen assertions (Debug builds).

namespace {

// 9 molecules spread over a 20x20 window; positions only feed the neighbourhood
// graphs, but keep them well separated so kNN results are stable.
Eigen::MatrixXd tiny_positions(int n) {
    Eigen::MatrixXd pos(2, n);
    for (int i = 0; i < n; ++i) {
        pos(0, i) = 2.5 * (i % 4);
        pos(1, i) = 2.0 * (i / 4) + 0.3 * (i % 3);
    }
    return pos;
}

// The BUG-5 reproducer table: 10 molecules / 5 genes giving 9 NCV anchors.
std::string tiny_csv_content() {
    return
        "x,y,gene\n"
        "2.687,16.949,A\n"
        "5.101,9.909,D\n"
        "9.445,7.592,B\n"
        "1.877,0.567,D\n"
        "8.655,15.246,A\n"
        "13.917,5.327,B\n"
        "11.823,2.045,C\n"
        "0.612,0.509,E\n"
        "0.184,17.625,B\n"
        "19.381,14.517,E\n";
}

} // namespace

// The reproducer shape: 20 components, 9 anchors, default n_pca_dims=10.
TEST(NcvColorTinyInput, EmbeddingWithFewerAnchorsThanPcaDimsExitsCleanly) {
    const Eigen::MatrixXf mol_vecs = random_vecs(20, 9, 42);
    const std::vector<double> confidence(9, 0.99);

    auto colors = baysor::ncv_colors_of_vectors(mol_vecs, confidence);

    baysor_test::expect_valid_hex_colors(colors, 9u);
}

// The same anchors with the 2D report UMAP (include_report_umap=true).
TEST(NcvColorTinyInput, ReportEmbeddingWithFewerAnchorsThanPcaDimsExitsCleanly) {
    const Eigen::MatrixXf mol_vecs = random_vecs(20, 9, 42);
    const std::vector<double> confidence(9, 0.99);
    std::vector<std::int64_t> ids(9);
    for (int i = 0; i < 9; ++i) ids[static_cast<std::size_t>(i)] = i;

    Eigen::MatrixXd lab;
    const auto model = baysor::finalize_ncv_color_model(ids, confidence, mol_vecs, 20000, 42, 10, 15,
                                                        /*include_report_umap=*/true, &lab);

    baysor_test::expect_valid_hex_colors(baysor::embedding_to_hex(lab), 9u);
    EXPECT_GT(model.anchor_count, 1);
    ASSERT_EQ(model.sample_ids.size(), 9u);
    ASSERT_EQ(model.sample_umap_x.size(), model.sample_ids.size());
    ASSERT_EQ(model.sample_umap_y.size(), model.sample_ids.size());
    for (double v : model.sample_umap_x) EXPECT_TRUE(std::isfinite(v));
    for (double v : model.sample_umap_y) EXPECT_TRUE(std::isfinite(v));
}

// The streaming entry point used by `baysor run` / `baysor preview`: all 9
// molecules become anchors.
TEST(NcvColorTinyInput, StreamingWithFewerAnchorsThanPcaDimsExitsCleanly) {
    constexpr int n = 9;
    const Eigen::MatrixXd pos = tiny_positions(n);
    std::vector<int> genes(n);
    for (int i = 0; i < n; ++i) genes[i] = i % 5;  // 5 genes, as in tiny.csv
    const std::vector<double> confidence(n, 0.99);

    baysor::NcvFullOptions opts;
    opts.basis_sample_size = 20000;
    auto colors = baysor::ncv_full_colors(pos, genes, /*n_genes=*/5, confidence,
                                          /*k_neighbors=*/8, opts);

    baysor_test::expect_valid_hex_colors(colors, n);
}

// Extreme case: the basis is capped at 2 anchors -> UMAP runs with
// n_neighbors=1 and the PCA basis is clamped to 2 columns.
TEST(NcvColorTinyInput, StreamingWithTwoAnchorsExitsCleanly) {
    constexpr int n = 4;
    const Eigen::MatrixXd pos = tiny_positions(n);
    std::vector<int> genes(n);
    for (int i = 0; i < n; ++i) genes[i] = i % 2;
    const std::vector<double> confidence(n, 0.99);

    baysor::NcvFullOptions opts;
    opts.basis_sample_size = 2;
    opts.sample_size = 2;
    auto colors = baysor::ncv_full_colors(pos, genes, /*n_genes=*/2, confidence,
                                          /*k_neighbors=*/3, opts);

    baysor_test::expect_valid_hex_colors(colors, n);
}

// graph_k=0 must not leave the interpolation k-NN empty.
TEST(NcvColorTinyInput, ZeroGraphKDoesNotReadPastEmptyKnnResults) {
    const Eigen::MatrixXf mol_vecs = random_vecs(10, 30, 42);
    const std::vector<double> confidence(30, 0.99);

    baysor::NcvFullOptions opts;
    opts.graph_k = 0;
    auto colors = baysor::ncv_colors_of_vectors(mol_vecs, confidence, opts);

    baysor_test::expect_valid_hex_colors(colors, 30u);
}

// The original reproducer `baysor run tiny.csv -m 2 -s 2.5 -o out`; --iters 10
// keeps every cluster method cheap.
TEST(NcvColorCli, TinyDatasetRunExitsCleanlyForAllClusterMethods) {
    namespace fs = std::filesystem;
    baysor_test::TempDir tmp("nvccolor_run");
    const std::string csv = tmp.write("tiny.csv", tiny_csv_content());

    for (const char* method : {"mrf", "louvain", "leiden", "none"}) {
        const std::string out = (tmp.path / ("seg_" + std::string(method))).string();
        auto r = baysor_test::cli::run_cli(tmp, "run '" + csv + "' -m 2 -s 2.5 --iters 10 "
                                                "--cluster-method " + method + " -o '" + out + "'");
        EXPECT_EQ(r.exit_code, 0) << "cluster-method=" << method
                                  << " must exit cleanly, not crash"
                                  << "\n--- stdout ---\n" << r.out
                                  << "\n--- stderr ---\n" << r.err;
        EXPECT_TRUE(fs::exists(fs::path(out) / "segmentation.csv"))
            << "cluster-method=" << method << " produced no segmentation.csv";
    }
}

// `baysor segfree` colours the NCV vectors it has computed (ncv_colors_of_vectors).
TEST(NcvColorCli, TinyDatasetSegfreeExitsCleanly) {
    namespace fs = std::filesystem;
    baysor_test::TempDir tmp("nvccolor_segfree");
    const std::string csv = tmp.write("tiny.csv", tiny_csv_content());
    const std::string out = (tmp.path / "ncvs.loom").string();

    auto r = baysor_test::cli::run_cli(tmp, "segfree '" + csv + "' -m 2 -o '" + out + "'");

    EXPECT_EQ(r.exit_code, 0) << "segfree must exit cleanly, not crash"
                              << "\n--- stdout ---\n" << r.out
                              << "\n--- stderr ---\n" << r.err;
    EXPECT_TRUE(fs::exists(out)) << "segfree produced no output loom";
}

// ============================================================================
// Color embedding
// ============================================================================

TEST(ColorUtils, EmbeddingToHex) {
    // Middle gray in LAB: L=50, a=0, b=0
    Eigen::MatrixXd lab(3, 2);
    lab.col(0) << 50.0, 0.0, 0.0;  // neutral gray
    lab.col(1) << 90.0, 0.0, 0.0;  // light gray

    auto hexes = baysor::embedding_to_hex(lab);

    ASSERT_EQ(hexes.size(), 2u);
    // Should start with '#' and be 7 chars
    EXPECT_EQ(hexes[0].size(), 7u);
    EXPECT_EQ(hexes[0][0], '#');
    EXPECT_EQ(hexes[1].size(), 7u);
    EXPECT_EQ(hexes[1][0], '#');
}


TEST(ColorUtils, GeneCompositionColorEmbeddingFallsBackWithoutHighConfidenceAnchors) {
    Eigen::MatrixXf mol_vecs(10, 8);
    std::mt19937 rng(7);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (int i = 0; i < mol_vecs.rows(); ++i) {
        for (int j = 0; j < mol_vecs.cols(); ++j) {
            mol_vecs(i, j) = static_cast<float>(dist(rng));
        }
    }

    std::vector<double> confidence(mol_vecs.cols(), 0.20);
    baysor::NcvFullOptions opts;
    opts.sample_size = 30;
    auto colors = baysor::ncv_colors_of_vectors(mol_vecs, confidence, opts);

    ASSERT_EQ(colors.size(), static_cast<size_t>(mol_vecs.cols()));
    for (const auto& c : colors) {
        EXPECT_EQ(c, 0x808080u);
    }
}

TEST(ColorUtils, GeneCompositionColorEmbeddingLowersThresholdWhenNeeded) {
    Eigen::MatrixXf mol_vecs(10, 50);
    std::mt19937 rng(11);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (int i = 0; i < mol_vecs.rows(); ++i) {
        for (int j = 0; j < mol_vecs.cols(); ++j) {
            mol_vecs(i, j) = static_cast<float>(dist(rng));
        }
    }

    // No molecule reaches the historical 0.95 cutoff, but all molecules qualify
    // once the adaptive ladder relaxes to 0.90.
    std::vector<double> confidence(mol_vecs.cols(), 0.92);
    baysor::NcvFullOptions opts;
    opts.sample_size = 30;
    auto colors = baysor::ncv_colors_of_vectors(mol_vecs, confidence, opts);

    ASSERT_EQ(colors.size(), static_cast<size_t>(mol_vecs.cols()));
    bool saw_non_fallback = false;
    for (const auto& c : colors) {
        EXPECT_EQ(baysor::hex_color(c).size(), 7u);
        EXPECT_EQ(baysor::hex_color(c)[0], '#');
        if (c != 0x808080u) saw_non_fallback = true;
    }
    EXPECT_TRUE(saw_non_fallback);
}

TEST(ColorUtils, GeneCompositionColorEmbeddingStreamingDoesNotCollapseToSingleColor) {
    constexpr int groups = 3;
    constexpr int per_group = 30;
    constexpr int n = groups * per_group;

    Eigen::MatrixXd pos(2, n);
    std::vector<int> genes(n, 1);
    std::vector<double> confidence(n, 0.99);

    for (int g = 0; g < groups; ++g) {
        for (int i = 0; i < per_group; ++i) {
            const int idx = g * per_group + i;
            pos(0, idx) = 50.0 * g + 0.25 * i;
            pos(1, idx) = 10.0 * (i % 5);
            genes[idx] = 1 + g;
        }
    }

    baysor::NcvFullOptions opts;
    opts.basis_sample_size = 60;
    opts.sample_size = 30;
    opts.seed = 1;
    opts.n_pca_dims = 3;
    auto colors = baysor::ncv_full_colors(pos, genes, /*n_genes=*/3, confidence,
                                          /*k_neighbors=*/8, opts);

    ASSERT_EQ(colors.size(), static_cast<size_t>(n));
    std::set<std::uint32_t> unique(colors.begin(), colors.end());
    EXPECT_GT(unique.size(), 1u);
    for (const auto& c : colors) {
        EXPECT_EQ(baysor::hex_color(c).size(), 7u);
        EXPECT_EQ(baysor::hex_color(c)[0], '#');
    }
}
