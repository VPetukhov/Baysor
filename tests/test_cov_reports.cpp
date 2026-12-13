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

#include "baysor/processing/models/adj_list.h"
#include "baysor/reporting/color_utils.h"
#include "baysor/reporting/gene_structure.h"

namespace {

baysor::MoleculeGraph<> chain_adj_list(int n_molecules) {
    std::vector<int> src, dst;
    std::vector<double> wts;
    for (int i = 0; i < n_molecules - 1; ++i) {
        src.push_back(i);
        dst.push_back(i + 1);
        wts.push_back(1.0);
    }
    return baysor::AdjList<>::from_edge_list(src.data(), dst.data(), wts.data(),
                                           static_cast<int>(src.size()), n_molecules);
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
// color_utils: normalize_embedding_to_lab_range
// ============================================================================

TEST(Cov4ColorUtils, NormalizeEmbeddingWithLogColors) {
    Eigen::MatrixXd emb(3, 60);
    std::mt19937 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 60; ++j) emb(i, j) = dist(rng);

    baysor::normalize_embedding_to_lab_range(emb, 10.0, 90.0, 0.0125, /*log_colors=*/true);

    for (int j = 0; j < 60; ++j) {
        EXPECT_GE(emb(0, j), 10.0 - 1e-6);
        EXPECT_LE(emb(0, j), 90.0 + 1e-6);
        EXPECT_GE(emb(1, j), -100.0 - 1e-6);
        EXPECT_LE(emb(1, j), 100.0 + 1e-6);
        EXPECT_GE(emb(2, j), -100.0 - 1e-6);
        EXPECT_LE(emb(2, j), 100.0 + 1e-6);
    }
    EXPECT_TRUE(emb.allFinite());
}

TEST(Cov4ColorUtils, NormalizeEmbeddingDegenerateAndEmptyInputs) {
    // All-zero embedding: max quantile is 0 and per-row log range is 0.
    Eigen::MatrixXd zeros = Eigen::MatrixXd::Zero(3, 10);
    baysor::normalize_embedding_to_lab_range(zeros, 10.0, 90.0, 0.0125, true);
    EXPECT_TRUE(zeros.allFinite());
    for (int j = 0; j < 10; ++j) {
        EXPECT_DOUBLE_EQ(zeros(0, j), 10.0);
        EXPECT_DOUBLE_EQ(zeros(1, j), -100.0);
        EXPECT_DOUBLE_EQ(zeros(2, j), -100.0);
    }

    Eigen::MatrixXd empty(3, 0);
    baysor::normalize_embedding_to_lab_range(empty, 10.0, 90.0, 0.0125, true);
    EXPECT_EQ(empty.cols(), 0);
}

// ============================================================================
// color_utils: NCV colour embedding variants
// ============================================================================

TEST(Cov4ColorUtils, ReportEmbeddingReturnsAnchorDiagnostics) {
    Eigen::MatrixXf mol_vecs = random_vecs(8, 60, /*seed=*/42);
    std::vector<double> confidence(60, 0.99);

    auto res = baysor::gene_composition_report_embedding(
        mol_vecs, confidence, /*sample_size=*/30, /*seed=*/5,
        /*n_pca_dims=*/4, /*graph_k=*/10);

    ASSERT_EQ(res.colors.size(), 60u);
    for (const auto& c : res.colors) {
        ASSERT_EQ(c.size(), 7u);
        EXPECT_EQ(c[0], '#');
    }
    ASSERT_EQ(res.sample_ids.size(), 30u);
    ASSERT_EQ(res.sample_umap_x.size(), res.sample_ids.size());
    ASSERT_EQ(res.sample_umap_y.size(), res.sample_ids.size());
    EXPECT_EQ(res.anchor_count, 60);
    EXPECT_DOUBLE_EQ(res.chosen_threshold, 0.95);
    for (std::int64_t id : res.sample_ids) {
        EXPECT_GE(id, 0);
        EXPECT_LT(id, 60);
    }
    for (double v : res.sample_umap_x) EXPECT_TRUE(std::isfinite(v));
    for (double v : res.sample_umap_y) EXPECT_TRUE(std::isfinite(v));
}

TEST(Cov4ColorUtils, ColorEmbeddingFallsBackWithTooFewComponents) {
    // n_components < 3 -> UMAP cannot run, everything falls back to grey.
    Eigen::MatrixXf mol_vecs = random_vecs(2, 10, /*seed=*/7);
    std::vector<double> confidence(10, 0.99);

    auto colors = baysor::gene_composition_color_embedding(mol_vecs, confidence,
                                                           /*sample_size=*/5);
    ASSERT_EQ(colors.size(), 10u);
    for (const auto& c : colors) EXPECT_EQ(c, "#808080");
}

TEST(Cov4ColorUtils, ReportEmbeddingStreamsWithFreshBasisFit) {
    const auto [pos, genes, confidence] = three_gene_groups();
    const size_t n = genes.size();

    auto res = baysor::gene_composition_report_embedding_streaming(
        pos, genes, /*n_genes=*/3, confidence,
        /*k_neighbors=*/8, /*basis_sample_size=*/48, /*sample_size=*/24, /*seed=*/7, /*n_pca_dims=*/3,
        /*graph_k=*/15);

    ASSERT_EQ(res.colors.size(), n);
    std::set<std::string> unique(res.colors.begin(), res.colors.end());
    EXPECT_GT(unique.size(), 1u);
    ASSERT_EQ(res.sample_ids.size(), res.sample_umap_x.size());
    ASSERT_EQ(res.sample_ids.size(), res.sample_umap_y.size());
    EXPECT_GT(res.sample_ids.size(), 0u);
    EXPECT_GT(res.anchor_count, 0);
    for (double v : res.sample_umap_x) EXPECT_TRUE(std::isfinite(v));
    for (double v : res.sample_umap_y) EXPECT_TRUE(std::isfinite(v));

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
        ASSERT_EQ(res.gene_colors[i].size(), 7u);
        EXPECT_EQ(res.gene_colors[i][0], '#');
    }
    EXPECT_EQ(gene_total, static_cast<long long>(n));
}

TEST(Cov4ColorUtils, ReportEmbeddingFillsGenesFromAProjectedModel) {
    const auto [pos, genes, confidence] = three_gene_groups();
    const size_t n = genes.size();

    auto model = baysor::fit_ncv_projected_model(
        pos, genes, /*n_genes=*/3, confidence,
        /*k_neighbors=*/8, /*basis_sample_size=*/48, /*n_components=*/20, /*include_full_projection=*/true);
    ASSERT_EQ(model.mol_vecs.cols(), static_cast<Eigen::Index>(n));

    auto res = baysor::gene_composition_report_embedding_streaming(
        pos, genes, /*n_genes=*/3, confidence,
        /*k_neighbors=*/8, /*basis_sample_size=*/48, /*sample_size=*/24, /*seed=*/7, /*n_pca_dims=*/3,
        /*graph_k=*/15, &model);

    ASSERT_EQ(res.gene_ids.size(), 3u);
    for (size_t i = 0; i < res.gene_ids.size(); ++i) {
        EXPECT_GT(res.gene_molecules[i], 0);
        EXPECT_TRUE(std::isfinite(res.gene_umap_x[i]));
        EXPECT_TRUE(std::isfinite(res.gene_umap_y[i]));
        EXPECT_EQ(res.gene_colors[i].size(), 7u);
    }
}

TEST(Cov4ColorUtils, ReportEmbeddingStreamsFallsBackWhenAnchorsBelowThreshold) {
    constexpr int n = 4;
    Eigen::MatrixXd pos(2, n);
    pos << 0.0, 1.0, 0.0, 1.0,
           0.0, 0.0, 1.0, 1.0;
    std::vector<int> genes = {1, 2, 1, 2};
    std::vector<double> confidence(n, 0.1);  // nothing passes the 0.5 floor

    baysor::NcvProjectedModel model;
    model.basis.spatial_k = 6;
    model.basis.basis_ids = {0, 1};
    model.basis.basis_vecs = Eigen::MatrixXf::Ones(3, 2);
    model.basis.gene_emb_t = Eigen::MatrixXf::Ones(3, 3);
    model.basis.distance_floor = 1.0;
    model.mol_vecs = Eigen::MatrixXf::Ones(3, n);

    auto res = baysor::gene_composition_report_embedding_streaming(
        pos, genes, /*n_genes=*/2, confidence,
        /*k_neighbors=*/6, /*basis_sample_size=*/100, /*sample_size=*/20, /*seed=*/1, /*n_pca_dims=*/3,
        /*graph_k=*/10, &model);

    ASSERT_EQ(res.colors.size(), static_cast<size_t>(n));
    for (const auto& c : res.colors) EXPECT_EQ(c, "#808080");
    EXPECT_TRUE(res.sample_ids.empty());
    EXPECT_EQ(res.anchor_count, 0);
    EXPECT_DOUBLE_EQ(res.chosen_threshold, 0.5);
}

TEST(Cov4ColorUtils, ReportEmbeddingStreamsRefitsWhenPrecomputedKDiffers) {
    const auto [pos, genes, confidence] = three_gene_groups();
    const size_t n = genes.size();

    auto model = baysor::fit_ncv_projected_model(
        pos, genes, /*n_genes=*/3, confidence,
        /*k_neighbors=*/8, /*basis_sample_size=*/48, /*n_components=*/20, /*include_full_projection=*/true);
    ASSERT_GT(model.basis.basis_ids.size(), 1u);
    ASSERT_EQ(model.basis.spatial_k, 8);

    // Requested k differs from the precomputed model -> it is ignored and a
    // fresh basis is fitted.
    auto res = baysor::gene_composition_report_embedding_streaming(
        pos, genes, /*n_genes=*/3, confidence,
        /*k_neighbors=*/10, /*basis_sample_size=*/48, /*sample_size=*/24, /*seed=*/7, /*n_pca_dims=*/3,
        /*graph_k=*/15, &model);

    ASSERT_EQ(res.colors.size(), n);
    std::set<std::string> unique(res.colors.begin(), res.colors.end());
    EXPECT_GT(unique.size(), 1u);
    EXPECT_GT(res.anchor_count, 0);
}

TEST(Cov4ColorUtils, FitNcvBasisModelDownsamplesSpatialGridSelection) {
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

TEST(Cov4GeneStructure, PairwiseCorrelationRespectsConfidenceThreshold) {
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

TEST(Cov4GeneStructure, EstimateEmbeddingWithPositiveCorrelations) {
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
TEST(Cov4GeneStructure, EmptyInputGivesAnEmptyEmbedding) {
    const baysor::MoleculeGraph<> empty;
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

TEST(Cov4GeneStructure, EstimateEmbeddingWithoutPositiveCorrelations) {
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
