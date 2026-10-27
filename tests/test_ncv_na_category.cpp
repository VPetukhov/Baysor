// NCV gene categories (algo-v2): molecules whose gene is hidden (NA, id 0) are
// counted as one extra category appended to the model labels instead of being
// skipped. Only the NCV code paths see that category; the model label count is
// unchanged everywhere else.

#include <gtest/gtest.h>

#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/reporting/color_utils.h"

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

std::vector<int> all_ids(int n) {
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = i;
    return ids;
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

} // namespace

TEST(NcvNaCategory, CategoriesFollowTheModelGeneView) {
    // No NA molecules: nothing changes.
    const baysor::NcvGeneCategories plain = baysor::ncv_gene_categories({1, 2, 3, 1}, 3);
    EXPECT_EQ(plain.n_labels, 3);
    EXPECT_EQ(plain.n_categories, 3);
    EXPECT_EQ(plain.na_category, -1);
    EXPECT_EQ(plain.n_na_molecules, 0);

    // NA molecules: one extra category appended to the labels.
    const baysor::NcvGeneCategories with_na = baysor::ncv_gene_categories({1, 0, 2, 0, 3}, 3);
    EXPECT_EQ(with_na.n_labels, 3);
    EXPECT_EQ(with_na.n_categories, 4);
    EXPECT_EQ(with_na.na_category, 3);
    EXPECT_EQ(with_na.n_na_molecules, 2);

    // A geometry-only model (all labels hidden) has no categories at all.
    const baysor::NcvGeneCategories geometry = baysor::ncv_gene_categories({0, 0}, 0);
    EXPECT_EQ(geometry.n_categories, 0);
    EXPECT_EQ(geometry.na_category, -1);
}

TEST(NcvNaCategory, NeighborhoodCountsAddTheNaRowAndKeepTheGeneRows) {
    const LineInput in = make_line_input();
    const std::vector<int> ids = all_ids(static_cast<int>(in.genes.size()));
    const int k = 3;

    // NA skipped (historic behaviour): three gene rows.
    const Eigen::SparseMatrix<float> skipped = baysor::neighborhood_count_matrix_subset(
        in.pos, in.genes, ids, k, in.n_labels, nullptr, false, false);
    // NA counted: one more row, the NA category.
    const baysor::NcvGeneCategories cat = baysor::ncv_gene_categories(in.genes, in.n_labels);
    ASSERT_EQ(cat.n_categories, 4);
    const Eigen::SparseMatrix<float> counted = baysor::neighborhood_count_matrix_subset(
        in.pos, in.genes, ids, k, cat.n_categories, nullptr, false, false, -1.0, cat.na_category);

    ASSERT_EQ(skipped.rows(), 3);
    ASSERT_EQ(counted.rows(), 4);
    ASSERT_EQ(counted.cols(), 8);

    int n_na_slots = 0;
    for (int col = 0; col < counted.cols(); ++col) {
        // The model rows are untouched: NA molecules only fill kNN slots.
        for (int row = 0; row < 3; ++row) {
            EXPECT_EQ(entry(counted, row, col), entry(skipped, row, col))
                << "col " << col << " row " << row;
        }
        // The NA row holds the NA neighbours of the neighbourhood.
        const float na = entry(counted, cat.na_category, col);
        EXPECT_GE(na, 0.0f);
        n_na_slots += static_cast<int>(na);
        // Counting NA only adds mass.
        EXPECT_NEAR(column_sum(counted, col), column_sum(skipped, col) + na, 1e-6);
    }
    // Molecule 2 has neighbours 1, 2, 3 -> exactly two NA molecules.
    EXPECT_EQ(entry(counted, cat.na_category, 2), 2.0f);
    EXPECT_GT(n_na_slots, 0);
}

TEST(NcvNaCategory, NormalizedNeighborhoodVectorsIncludeTheNaShare) {
    const LineInput in = make_line_input();
    const std::vector<int> ids = all_ids(static_cast<int>(in.genes.size()));
    const baysor::NcvGeneCategories cat = baysor::ncv_gene_categories(in.genes, in.n_labels);

    const Eigen::SparseMatrix<float> counted = baysor::neighborhood_count_matrix_subset(
        in.pos, in.genes, ids, 3, cat.n_categories, nullptr, false, true, -1.0, cat.na_category);
    const Eigen::SparseMatrix<float> skipped = baysor::neighborhood_count_matrix_subset(
        in.pos, in.genes, ids, 3, cat.n_labels, nullptr, false, true);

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
    const std::vector<int> ids = all_ids(static_cast<int>(in.genes.size()));
    const baysor::NcvGeneCategories cat = baysor::ncv_gene_categories(in.genes, in.n_labels);
    const double floor = baysor::neighborhood_distance_floor(in.pos);

    // Gene vectors that only the NA category populates.
    Eigen::MatrixXf na_only = Eigen::MatrixXf::Zero(2, cat.n_categories);
    na_only(0, cat.na_category) = 1.0f;
    Eigen::MatrixXf genes_only = Eigen::MatrixXf::Zero(2, cat.n_categories);
    genes_only(1, 1) = 1.0f;  // gene 2, which molecule 2 does see

    const Eigen::MatrixXf with_na = baysor::project_neighborhood_vectors(
        in.pos, in.genes, 3, na_only, cat.n_categories, &ids, nullptr, true, true, floor, false,
        cat.na_category);
    ASSERT_EQ(with_na.cols(), 8);
    // Molecule 2 sees NA molecules, so its projected vector carries the NA
    // gene vector; without the NA category the same projection is empty.
    EXPECT_GT(with_na(0, 2), 0.0f);
    EXPECT_GT(with_na.col(2).norm(), 0.0f);

    const Eigen::MatrixXf gene_view = baysor::project_neighborhood_vectors(
        in.pos, in.genes, 3, genes_only, cat.n_categories, &ids, nullptr, true, true, floor, false,
        cat.na_category);
    EXPECT_GT(gene_view(1, 2), 0.0f);
    // Molecule 4 (neighbours 3, 4, 5 = NA, gene 3, NA) sees NA molecules too.
    EXPECT_GT(with_na(0, 4), 0.0f);
}

TEST(NcvNaCategory, NcvModelHasOneExtraGeneVectorWithNa) {
    const LineInput in = make_line_input();
    const std::vector<double> confidence(in.genes.size(), 0.99);
    const baysor::NcvGeneCategories cat = baysor::ncv_gene_categories(in.genes, in.n_labels);

    const baysor::NcvProjectedModel model = baysor::fit_ncv_projected_model(
        in.pos, in.genes, cat.n_labels, confidence, /*k_neighbors=*/3,
        /*basis_sample_size=*/8, /*n_components=*/4, /*include_full_projection=*/true);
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
    const baysor::NcvGeneCategories plain = baysor::ncv_gene_categories(genes_no_na, in.n_labels);
    ASSERT_EQ(plain.n_categories, 3);
    const baysor::NcvProjectedModel no_na_model = baysor::fit_ncv_projected_model(
        in.pos, genes_no_na, plain.n_labels, confidence, /*k_neighbors=*/3,
        /*basis_sample_size=*/8, /*n_components=*/4, /*include_full_projection=*/true);
    EXPECT_EQ(no_na_model.basis.gene_emb_t.cols(), 3);
}

// The graph clustering backend builds its NCV model from the same categories.
TEST(NcvNaCategory, GraphClusteringNcvModelIncludesNa) {
    const LineInput in = make_line_input();
    const std::vector<double> confidence(in.genes.size(), 0.99);
    const baysor::NcvGeneCategories cat = baysor::ncv_gene_categories(in.genes, in.n_labels);

    const auto model = baysor::fit_graph_clustering_ncv_model(
        in.pos, in.genes, confidence, /*spatial_k=*/3, /*n_dims=*/3, /*basis_sample_size=*/8);
    ASSERT_TRUE(model != nullptr);
    EXPECT_EQ(model->basis.gene_emb_t.cols(), cat.n_categories);
    EXPECT_EQ(model->mol_vecs.cols(), 8);
}
