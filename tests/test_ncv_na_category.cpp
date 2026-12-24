// NCV gene categories: molecules whose gene is hidden (NA, id 0) are counted as
// one extra category appended to the model labels instead of being skipped.
// Only the NCV code paths see that category; the model label count is unchanged
// everywhere else.

#include <gtest/gtest.h>

#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/color_utils.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>
#include <vector>

namespace {

// Eight molecules on a line; every second molecule has a hidden gene (NA).
// Model genes: 1, 0, 2, 0, 3, 0, 1, 0.
struct LineInput {
    Eigen::MatrixXd pos;
    std::vector<int> genes;
    int n_labels = 3;
};

LineInput make_line_input() {
    LineInput in;
    const int n = 8;
    in.pos.resize(2, n);
    in.genes.resize(n);
    for (int i = 0; i < n; ++i) {
        in.pos(0, i) = static_cast<double>(i);
        in.pos(1, i) = 0.0;
        in.genes[i] = (i % 2 == 1) ? 0 : (1 + (i / 2) % 3);
    }
    return in;
}

std::vector<std::int64_t> all_ids(int n) {
    std::vector<std::int64_t> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = i;
    return ids;
}

/// The categories of per-molecule model genes.
baysor::NcvGeneCategories categories_of(const std::vector<int>& genes, int n_labels) {
    return baysor::ncv_gene_categories(n_labels, std::count(genes.begin(), genes.end(), 0));
}

float entry(const Eigen::SparseMatrix<float>& m, int row, int col) {
    for (Eigen::SparseMatrix<float>::InnerIterator it(m, col); it; ++it) {
        if (it.row() == row) return it.value();
    }
    return 0.0f;
}

double column_sum(const Eigen::SparseMatrix<float>& m, int col) {
    double sum = 0.0;
    for (Eigen::SparseMatrix<float>::InnerIterator it(m, col); it; ++it) sum += it.value();
    return sum;
}

// Molecules are 1 apart, so this floor gives every neighbour up to that
// distance the same weight.
constexpr double kFloor = 1.0;

} // namespace

TEST(NcvNaCategory, CategoriesFollowTheModelGeneView) {
    // No NA molecules: nothing changes.
    const baysor::NcvGeneCategories plain = categories_of({1, 2, 3, 1}, 3);
    EXPECT_EQ(plain.n_labels, 3);
    EXPECT_EQ(plain.n_categories, 3);
    EXPECT_EQ(plain.na_category, -1);
    EXPECT_EQ(plain.n_na_molecules, 0);
    EXPECT_EQ(baysor::ncv_gene_ids({1, 2, 3, 1}, plain), (std::vector<int>{1, 2, 3, 1}));

    // NA molecules: one extra category appended to the labels.
    const baysor::NcvGeneCategories with_na = categories_of({1, 0, 2, 0, 3}, 3);
    EXPECT_EQ(with_na.n_labels, 3);
    EXPECT_EQ(with_na.n_categories, 4);
    EXPECT_EQ(with_na.na_category, 3);
    EXPECT_EQ(with_na.n_na_molecules, 2);
    EXPECT_EQ(baysor::ncv_gene_ids({1, 0, 2, 0, 3}, with_na), (std::vector<int>{1, 4, 2, 4, 3}));

    // A geometry-only model (all labels hidden) has no categories at all.
    const baysor::NcvGeneCategories geometry = categories_of({0, 0}, 0);
    EXPECT_EQ(geometry.n_categories, 0);
    EXPECT_EQ(geometry.na_category, -1);
}

// The same categories from a section's view and its per-gene molecule counts,
// and the NCV ids of original genes under that view.
TEST(NcvNaCategory, CategoriesAndIdsOfASectionView) {
    baysor::GeneView view;
    view.model_genes = {"M"};
    view.model_of_gene = {0, 1, 0, 1};  // genes 1 and 3 -> M, gene 2 hidden
    const baysor::NcvGeneCategories cat = baysor::ncv_gene_categories(view, {5, 7, 2});
    EXPECT_EQ(cat.n_labels, 1);
    EXPECT_EQ(cat.n_categories, 2);
    EXPECT_EQ(cat.n_na_molecules, 7);
    std::vector<int> genes = {1, 2, 3, 2, 0};
    baysor::to_ncv_gene_ids(genes, view, cat);
    EXPECT_EQ(genes, (std::vector<int>{1, 2, 1, 2, 2}));

    // Without a view the genes are the model's genes.
    std::vector<int> untouched = {1, 2, 3};
    baysor::to_ncv_gene_ids(untouched, baysor::GeneView{}, cat);
    EXPECT_EQ(untouched, (std::vector<int>{1, 2, 3}));
}

TEST(NcvNaCategory, NeighborhoodCountsAddTheNaRowAndKeepTheGeneRows) {
    const LineInput in = make_line_input();
    const std::vector<std::int64_t> ids = all_ids(static_cast<int>(in.genes.size()));
    const int k = 3;

    // NA skipped: three gene rows.
    const Eigen::SparseMatrix<float> skipped = baysor::neighborhood_count_matrix_subset(
        in.pos, in.genes, ids, k, in.n_labels, kFloor);
    // NA counted: one more row, the NA category.
    const baysor::NcvGeneCategories cat = categories_of(in.genes, in.n_labels);
    ASSERT_EQ(cat.n_categories, 4);
    const Eigen::SparseMatrix<float> counted = baysor::neighborhood_count_matrix_subset(
        in.pos, baysor::ncv_gene_ids(in.genes, cat), ids, k, cat.n_categories, kFloor);

    ASSERT_EQ(skipped.rows(), 3);
    ASSERT_EQ(counted.rows(), 4);
    ASSERT_EQ(counted.cols(), 8);

    double na_share_total = 0.0;
    for (int col = 0; col < counted.cols(); ++col) {
        const float na = entry(counted, cat.na_category, col);
        EXPECT_GE(na, 0.0f);
        na_share_total += na;
        // The NA neighbours only take their share of the composition: the model
        // rows keep their proportions.
        for (int row = 0; row < 3; ++row) {
            EXPECT_NEAR(entry(counted, row, col), entry(skipped, row, col) * (1.0 - na), 1e-6)
                << "col " << col << " row " << row;
        }
    }
    EXPECT_GT(na_share_total, 0.0);
}

TEST(NcvNaCategory, NormalizedNeighborhoodVectorsIncludeTheNaShare) {
    const LineInput in = make_line_input();
    const std::vector<std::int64_t> ids = all_ids(static_cast<int>(in.genes.size()));
    const baysor::NcvGeneCategories cat = categories_of(in.genes, in.n_labels);

    const Eigen::SparseMatrix<float> counted = baysor::neighborhood_count_matrix_subset(
        in.pos, baysor::ncv_gene_ids(in.genes, cat), ids, 3, cat.n_categories, kFloor);
    const Eigen::SparseMatrix<float> skipped = baysor::neighborhood_count_matrix_subset(
        in.pos, in.genes, ids, 3, cat.n_labels, kFloor);

    // The composition is normalized over all categories, so it now sums to 1
    // and the NA share takes part in it.
    for (int col = 0; col < counted.cols(); ++col) {
        EXPECT_NEAR(column_sum(counted, col), 1.0, 1e-5) << "col " << col;
    }
    // Molecule 2 (neighbours 1, 2, 3 = NA, gene 2, NA) is two thirds NA; it
    // used to be a one-hot vector for gene 2.
    EXPECT_NEAR(entry(counted, cat.na_category, 2), 2.0 / 3.0, 1e-5);
    EXPECT_NEAR(entry(counted, 1, 2), 1.0 / 3.0, 1e-5);
    EXPECT_EQ(entry(skipped, 1, 2), 1.0f);
    EXPECT_NEAR(column_sum(skipped, 2), 1.0, 1e-5);
}

TEST(NcvNaCategory, ProjectionUsesTheNaGeneVector) {
    const LineInput in = make_line_input();
    const std::vector<std::int64_t> ids = all_ids(static_cast<int>(in.genes.size()));
    const baysor::NcvGeneCategories cat = categories_of(in.genes, in.n_labels);
    const std::vector<int> genes = baysor::ncv_gene_ids(in.genes, cat);

    // Gene vectors that only the NA category populates.
    Eigen::MatrixXf na_only = Eigen::MatrixXf::Zero(2, cat.n_categories);
    na_only(0, cat.na_category) = 1.0f;
    Eigen::MatrixXf genes_only = Eigen::MatrixXf::Zero(2, cat.n_categories);
    genes_only(1, 1) = 1.0f;  // gene 2, which molecule 2 does see

    const Eigen::MatrixXf with_na = baysor::project_neighborhood_vectors(
        in.pos, genes, 3, na_only, cat.n_categories, &ids, kFloor);
    ASSERT_EQ(with_na.cols(), 8);
    // Molecule 2 sees NA molecules, so its projected vector carries the NA
    // gene vector; without the NA category the same projection is empty.
    EXPECT_GT(with_na(0, 2), 0.0f);
    EXPECT_GT(with_na.col(2).norm(), 0.0f);

    const Eigen::MatrixXf gene_view = baysor::project_neighborhood_vectors(
        in.pos, genes, 3, genes_only, cat.n_categories, &ids, kFloor);
    EXPECT_GT(gene_view(1, 2), 0.0f);
    // Molecule 4 (neighbours 3, 4, 5 = NA, gene 3, NA) sees NA molecules too.
    EXPECT_GT(with_na(0, 4), 0.0f);
}

TEST(NcvNaCategory, NcvModelHasOneExtraGeneVectorWithNa) {
    const LineInput in = make_line_input();
    const std::vector<double> confidence(in.genes.size(), 0.99);
    const baysor::NcvGeneCategories cat = categories_of(in.genes, in.n_labels);

    const baysor::NcvProjectedModel model = baysor::fit_ncv_projected_model(
        in.pos, baysor::ncv_gene_ids(in.genes, cat), cat.n_categories, confidence,
        /*k_neighbors=*/3, /*basis_sample_size=*/8, /*n_components=*/4,
        /*include_full_projection=*/true);
    ASSERT_GT(model.basis.basis_ids.size(), 1u);
    // The randomized-indexing gene vectors are one per NCV category: the three
    // model labels plus NA, and the per-molecule vectors cover all molecules.
    EXPECT_EQ(model.basis.gene_emb_t.cols(), cat.n_categories);
    ASSERT_EQ(model.mol_vecs.cols(), 8);

    // The same model without NA molecules has no extra vector.
    std::vector<int> genes_no_na = in.genes;
    for (int& g : genes_no_na) {
        if (g == 0) g = 2;
    }
    const baysor::NcvGeneCategories plain = categories_of(genes_no_na, in.n_labels);
    ASSERT_EQ(plain.n_categories, 3);
    const baysor::NcvProjectedModel no_na_model = baysor::fit_ncv_projected_model(
        in.pos, baysor::ncv_gene_ids(genes_no_na, plain), plain.n_categories, confidence,
        /*k_neighbors=*/3, /*basis_sample_size=*/8, /*n_components=*/4,
        /*include_full_projection=*/true);
    EXPECT_EQ(no_na_model.basis.gene_emb_t.cols(), 3);
}

// The graph clustering backend builds its NCV model from the same categories
// (the run hands it the NCV gene ids).
TEST(NcvNaCategory, GraphClusteringNcvModelIncludesNa) {
    const LineInput in = make_line_input();
    const std::vector<double> confidence(in.genes.size(), 0.99);
    const baysor::NcvGeneCategories cat = categories_of(in.genes, in.n_labels);

    const auto model = baysor::fit_graph_clustering_ncv_model(
        in.pos, baysor::ncv_gene_ids(in.genes, cat), confidence, /*spatial_k=*/3, /*n_dims=*/3,
        /*basis_sample_size=*/8);
    ASSERT_TRUE(model != nullptr);
    EXPECT_EQ(model->basis.gene_emb_t.cols(), cat.n_categories);
    EXPECT_EQ(model->mol_vecs.cols(), 8);
}
