// Tests of models and distributions:
//   src/processing/models/{adj_list,bmm_data,component}.cpp
//   src/processing/distributions/{mv_normal,categorical_smoothed}.cpp
//   plus the inline accessors in include/baysor/processing/{models,distributions}
#include <gtest/gtest.h>
#include "test_cov_helpers.h"

#include "baysor/processing/distributions/categorical_smoothed.h"
#include "baysor/utils/general.h"
#include "baysor/processing/distributions/mv_normal.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/bmm_data.h"
#include "baysor/processing/models/component.h"

#include <Eigen/Dense>
#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using AdjList = baysor::AdjList<>;
using baysor::BmmData;
using baysor::CategoricalSmoothed;
using baysor::Component;
using baysor::MvNormal;

// Standard-normal component over two genes with one count each
template<int N>
Component<N> cov2_make_component(int guid) {
    CategoricalSmoothed comp_params(2);
    baysor_test::set_dense_counts(comp_params, {1.0f, 1.0f});
    return Component<N>(MvNormal<N>(), comp_params, std::nullopt, guid);
}

// N x n position matrix of a row-per-point buffer, and the IDs 0..n-1.
Eigen::MatrixXd cov2_points(const double* rows, int dims, int n) {
    return Eigen::Map<const Eigen::MatrixXd>(rows, dims, n);
}

std::vector<int> cov2_all_ids(int n) {
    std::vector<int> ids(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) ids[static_cast<std::size_t>(i)] = i;
    return ids;
}

} // namespace

// ============================================================================
// AdjList
// ============================================================================

TEST(Models, FromEdgeListWithoutVerticesIgnoresEdges) {
    // (n_edges == 0 is covered by AdjList.EmptyGraph in test_main.cpp)
    const int src[] = {0, 1};
    const int dst[] = {1, 0};
    const double wts[] = {1.0, 1.0};
    auto empty = AdjList::from_edge_list(src, dst, wts, /*n_edges=*/2,
                                          /*n_verts=*/0);
    EXPECT_EQ(empty.indptr, (std::vector<baysor::AdjList<>::Offset>{0}));
    EXPECT_EQ(empty.n_molecules(), 0);
}


TEST(Models, UpdateNMolsPerSegmentBreaksTiesByLargerSegment) {
    BmmData<2> data;
    data.position_data.resize(2, 3);
    data.position_data.setZero();
    data.composition_data = {0, 0, 0};
    data.confidence = {1.0, 1.0, 1.0};
    data.assignment = {1, 1, 1};
    data.components.push_back(cov2_make_component<2>(1));

    // Segment 1 is fully inside the cell (1/1) and so is segment 2 (2/2):
    // equal fractions, but the larger segment must win the tie-break.
    data.segment_per_molecule = {1, 2, 2};
    data.n_molecules_per_segment = {1, 2};
    data.update_n_mols_per_segment();

    const auto& seg_map = data.components[0].n_molecules_per_segment;
    ASSERT_EQ(seg_map.size(), 2u);
    EXPECT_EQ(seg_map.at(1), 1);
    EXPECT_EQ(seg_map.at(2), 2);

    ASSERT_EQ(data.main_segment_per_cell.size(), 1u);
    EXPECT_EQ(data.main_segment_per_cell[0], 2);
}

TEST(Models, UpdateNMolsPerSegmentBreaksEqualFractionsBySmallerSegment) {
    BmmData<2> data;
    data.position_data.resize(2, 4);
    data.position_data.setZero();
    data.composition_data = {0, 0, 0, 0};
    data.confidence = {1.0, 1.0, 1.0, 1.0};
    data.assignment = {1, 1, 1, 1};
    data.components.push_back(cov2_make_component<2>(1));

    // Segments 2 and 5 are both complete in the cell and have the same size:
    // the exact tie resolves to the smaller segment id, not map order.
    data.segment_per_molecule = {2, 5, 2, 5};
    data.n_molecules_per_segment = {0, 2, 0, 0, 2};
    data.update_n_mols_per_segment();
    ASSERT_EQ(data.main_segment_per_cell.size(), 1u);
    EXPECT_EQ(data.main_segment_per_cell[0], 2);

    // Equal partial fractions (1 of 2 each) also resolve to the smaller id.
    data.components[0].n_molecules_per_segment.clear();
    data.main_segment_per_cell.assign(1, 0);
    baysor::IdsByComponent<> ids;
    ids.offsets = {0, 2};
    ids.ids = {0, 1};
    data.update_n_mols_per_segment_of(0, ids);
    EXPECT_EQ(data.main_segment_per_cell[0], 2);
}

// ============================================================================
// Component
// ============================================================================


TEST(Models, Component2DMaximizeWeighsEveryMoleculeEqually) {
    auto comp = cov2_make_component<2>(/*guid=*/1);

    const double pos[] = {0.0, 0.0,   1.0, 2.0,   2.0, 4.0};
    const std::vector<int> genes = {0, 1, 0};

    comp.maximize_indexed(cov2_points(pos, 2, 3), genes, cov2_all_ids(3).data(), /*n_points=*/3);

    EXPECT_EQ(comp.n_samples, 3);
    // The cell centre is the plain mean of its molecules: 3/3 and 6/3.
    EXPECT_NEAR(comp.position_params.mu(0), 1.0, 1e-12);
    EXPECT_NEAR(comp.position_params.mu(1), 2.0, 1e-12);
    const auto dense = baysor_test::dense_counts(comp.composition_params);
    ASSERT_EQ(dense.size(), 2u);
    EXPECT_NEAR(dense[0], 2.0f, 1e-6);
    EXPECT_NEAR(dense[1], 1.0f, 1e-6);
}

TEST(Models, Component3DMaximizeFitsTheSample) {
    auto comp = cov2_make_component<3>(/*guid=*/3);

    const double pos[] = {0.0, 0.0, 0.0,
                          1.0, 1.0, 1.0,
                          2.0, 2.0, 2.0,
                          3.0, 3.0, 3.0};
    const std::vector<int> genes = {0, 0, 1, 1};

    comp.maximize_indexed(cov2_points(pos, 3, 4), genes, cov2_all_ids(4).data(), /*n_points=*/4);

    EXPECT_EQ(comp.n_samples, 4);
    EXPECT_NEAR(comp.position_params.mu(0), 1.5, 1e-12);
    EXPECT_NEAR(comp.position_params.mu(1), 1.5, 1e-12);
    EXPECT_NEAR(comp.position_params.mu(2), 1.5, 1e-12);
    const auto dense = baysor_test::dense_counts(comp.composition_params);
    ASSERT_EQ(dense.size(), 2u);
    EXPECT_NEAR(dense[0], 2.0f, 1e-6);
    EXPECT_NEAR(dense[1], 2.0f, 1e-6);
    // Degenerate (collinear) sample covariance is repaired to be usable.
    EXPECT_TRUE(std::isfinite(comp.position_params.sigma(0, 0)));
    EXPECT_GT(comp.position_params.sigma.determinant(), 0.0);
}

// ============================================================================
// MvNormal
// ============================================================================

TEST(Distributions, MaximizeWithTooFewPointsKeepsCovariance) {
    Eigen::Vector2d mu;
    mu << 5.0, 5.0;
    Eigen::Matrix2d sigma = Eigen::Vector2d(2.0, 3.0).asDiagonal();
    MvNormal<2> mv(mu, sigma);

    // Two points in 2D: not enough to estimate a covariance.
    const double pts[] = {0.0, 0.0,   2.0, 2.0};
    mv.maximize_indexed(cov2_points(pts, 2, 2), cov2_all_ids(2).data(), /*n_points=*/2);

    EXPECT_NEAR(mv.mu(0), 1.0, 1e-12);
    EXPECT_NEAR(mv.mu(1), 1.0, 1e-12);
    EXPECT_DOUBLE_EQ(mv.sigma(0, 0), 2.0);
    EXPECT_DOUBLE_EQ(mv.sigma(1, 1), 3.0);
    EXPECT_DOUBLE_EQ(mv.sigma(0, 1), 0.0);
    // The cache still matches the retained covariance.
    EXPECT_DOUBLE_EQ(mv.sigma_inv(0, 0), 0.5);
    EXPECT_DOUBLE_EQ(mv.sigma_inv(1, 1), 1.0 / 3.0);
}

TEST(Distributions, MaximizeWithoutShapePriorKeepsSampleCovariance) {
    MvNormal<2> mv;
    const double pts[] = {0.0, 0.0,   1.0, 0.0,   0.0, 1.0,   1.0, 1.0};
    mv.maximize_indexed(cov2_points(pts, 2, 4), cov2_all_ids(4).data(), /*n_points=*/4,
                        /*shape_prior=*/nullptr);

    EXPECT_NEAR(mv.mu(0), 0.5, 1e-12);
    EXPECT_NEAR(mv.mu(1), 0.5, 1e-12);
    EXPECT_NEAR(mv.sigma(0, 0), 0.25, 1e-12);
    EXPECT_NEAR(mv.sigma(1, 1), 0.25, 1e-12);
    EXPECT_NEAR(mv.sigma(0, 1), 0.0, 1e-12);
    EXPECT_NEAR(mv.sigma_inv(0, 0), 4.0, 1e-12);
}

TEST(Distributions, MaximizeIndexedDoesNotDependOnTheIdOrder) {
    Eigen::MatrixXd pm(2, 4);
    pm << 0.0, 1.0, 0.0, 1.0,
          0.0, 0.0, 1.0, 1.0;
    // Process the points in reverse order; the moments are order-invariant.
    const int ids[] = {3, 2, 1, 0};

    MvNormal<2> indexed;
    indexed.maximize_indexed(pm, ids, /*n_points=*/4,
                             /*shape_prior=*/nullptr);

    MvNormal<2> contiguous;
    contiguous.maximize_indexed(pm, cov2_all_ids(4).data(), /*n_points=*/4);

    EXPECT_NEAR(indexed.mu(0), contiguous.mu(0), 1e-12);
    EXPECT_NEAR(indexed.mu(1), contiguous.mu(1), 1e-12);
    EXPECT_NEAR(indexed.sigma(0, 0), contiguous.sigma(0, 0), 1e-12);
    EXPECT_NEAR(indexed.sigma(1, 1), contiguous.sigma(1, 1), 1e-12);
    EXPECT_NEAR(indexed.sigma(0, 1), contiguous.sigma(0, 1), 1e-12);
    EXPECT_NEAR(indexed.mu(0), 0.5, 1e-12);
    EXPECT_NEAR(indexed.sigma(0, 0), 0.25, 1e-12);
}

TEST(Distributions, MaximizeDegeneratePointsYieldsPositiveDefiniteCovariance) {
    MvNormal<2> mv;
    // All four points are identical: the sample covariance is exactly zero
    // and must be nudged to positive definiteness.
    const double pts[] = {3.0, 3.0,   3.0, 3.0,   3.0, 3.0,   3.0, 3.0};
    mv.maximize_indexed(cov2_points(pts, 2, 4), cov2_all_ids(4).data(), /*n_points=*/4);

    EXPECT_NEAR(mv.mu(0), 3.0, 1e-12);
    EXPECT_NEAR(mv.mu(1), 3.0, 1e-12);
    EXPECT_GT(mv.sigma(0, 0), 0.0);
    EXPECT_GT(mv.sigma(1, 1), 0.0);
    EXPECT_DOUBLE_EQ(mv.sigma(0, 1), 0.0);
    EXPECT_GT(mv.sigma.determinant(), 0.0);
    Eigen::LLT<Eigen::Matrix2d> llt(mv.sigma);
    EXPECT_EQ(llt.info(), Eigen::Success);
    EXPECT_TRUE(std::isfinite(mv.sigma_inv(0, 0)));
}

TEST(Distributions, AdjustCovMatrixRepairsIndefiniteMatrix) {
    Eigen::Matrix2d sigma;
    sigma << 1.0, 2.0,
             2.0, 1.0;  // eigenvalues 3 and -1: not positive definite

    baysor::adjust_cov_matrix<2>(sigma);

    // Only the diagonal may change; the off-diagonal stays put while the
    // diagonal grows until LLT succeeds with a positive determinant.
    EXPECT_DOUBLE_EQ(sigma(0, 1), 2.0);
    EXPECT_DOUBLE_EQ(sigma(1, 0), 2.0);
    EXPECT_GT(sigma(0, 0), 1.0);
    EXPECT_GT(sigma(1, 1), 1.0);
    EXPECT_GT(sigma.determinant(), 0.0);
    Eigen::LLT<Eigen::Matrix2d> llt(sigma);
    EXPECT_EQ(llt.info(), Eigen::Success);
}

// ============================================================================
// CategoricalSmoothed
// ============================================================================

TEST(Distributions, SmoothedCategoricalUninformedPriorIsUniform) {
    CategoricalSmoothed fresh(5);
    EXPECT_EQ(fresh.size(), 5);
    EXPECT_DOUBLE_EQ(fresh.pdf(0), 0.2);
    EXPECT_DOUBLE_EQ(fresh.pdf(4), 0.2);
    EXPECT_DOUBLE_EQ(fresh.pdf(-1), 1.0);  // missing gene is uninformative

    CategoricalSmoothed empty_panel(0);
    EXPECT_EQ(empty_panel.size(), 0);
    EXPECT_DOUBLE_EQ(empty_panel.pdf(0), 1.0);
}

TEST(Distributions, SmoothedCategoricalPdfWithoutSmoothingUsesRawFractions) {
    CategoricalSmoothed params(3);
    baysor_test::set_dense_counts(params, {2.0f, 0.0f, 1.0f});

    EXPECT_DOUBLE_EQ(params.pdf(0, /*use_smoothing=*/false), 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(params.pdf(2, /*use_smoothing=*/false), 1.0 / 3.0);
    EXPECT_DOUBLE_EQ(params.pdf(1, /*use_smoothing=*/false), 0.0);

    // Laplace smoothing lifts only zero counts up to `smooth`.
    EXPECT_DOUBLE_EQ(params.pdf(1, /*use_smoothing=*/true), 1.0 / 4.0);
    EXPECT_DOUBLE_EQ(params.pdf(0, /*use_smoothing=*/true), 2.0 / 4.0);
}

// ============================================================================
// Merged here with the file renames of TESTB3-8.
// ============================================================================

// BUG-4: inconsistent normalising constant in MvNormal.
//
// Julia (src/processing/distributions/MvNormal.jl) uses
// norm_pdf_divider(Σ) = 0.5 * log((2π)^3 * det(Σ)) -- power 3 even for 2D --
// in the constructor and in update_cache!. The C++ default constructor used
// (2π)^(N/2) instead, a constant 0.5*log(2π) log-density offset in 2D. Every
// construction path must use (2π)^3.

#include <gtest/gtest.h>

#include "baysor/processing/distributions/mv_normal.h"

#include <cmath>

namespace {

using baysor::MvNormal;

// Independent transcription of Julia's norm_pdf_divider + log_pdf:
//   log_pdf(d, x) = -0.5 * (x-μ)' * inv(Σ) * (x-μ) - 0.5 * log((2π)^3 * det(Σ))
template<int N>
double julia_log_pdf(const Eigen::Matrix<double, N, 1>& mu,
                     const Eigen::Matrix<double, N, N>& sigma,
                     const Eigen::Matrix<double, N, 1>& x) {
    const Eigen::Matrix<double, N, 1> dx = x - mu;
    const double mahalanobis = dx.dot(sigma.inverse() * dx);
    const double divider = 0.5 * std::log(std::pow(2.0 * baysor::kPi, 3) * sigma.determinant());
    return -0.5 * mahalanobis - divider;
}

template<int N>
void expect_julia_log_pdf(const MvNormal<N>& mv, const Eigen::Matrix<double, N, 1>& x) {
    const double expected = julia_log_pdf<N>(mv.mu, mv.sigma, x);
    EXPECT_NEAR(mv.log_pdf(x.data()), expected, 1e-12);
    EXPECT_NEAR(std::exp(mv.log_pdf(x.data())), std::exp(expected), 1e-12);
}

template<int N>
void expect_default_is_standard_normal(const Eigen::Matrix<double, N, 1>& x) {
    const MvNormal<N> def;
    EXPECT_TRUE(def.mu.isZero());
    EXPECT_TRUE(def.sigma.isIdentity());
    EXPECT_TRUE(def.sigma_inv.isIdentity());
    // Julia: MvNormalF(μ) with default Σ = I -> divider = 0.5*log((2π)^3)
    EXPECT_NEAR(def.pdf_divider, 1.5 * std::log(2.0 * baysor::kPi), 1e-12);
    expect_julia_log_pdf<N>(def, x);

    // Same as the explicit constructor and as update_cache()
    MvNormal<N> updated;
    updated.update_cache();
    const MvNormal<N> explicit_ctor(def.mu, def.sigma);
    EXPECT_DOUBLE_EQ(def.log_pdf(x.data()), explicit_ctor.log_pdf(x.data()));
    EXPECT_DOUBLE_EQ(def.log_pdf(x.data()), updated.log_pdf(x.data()));
}

} // namespace

// Fails for N=2 without the fix, where the default constructor used (2π)^(N/2).
TEST(MvNormal, DefaultConstructedAgreesWithExplicitAndUpdated) {
    expect_default_is_standard_normal<2>(Eigen::Vector2d(0.4, -0.7));
    expect_default_is_standard_normal<3>(Eigen::Vector3d(0.4, -0.7, 1.1));
    // The mode of the 2D standard normal (the old Julia parity literal).
    const MvNormal<2> def;
    const Eigen::Vector2d zero = Eigen::Vector2d::Zero();
    EXPECT_NEAR(def.log_pdf(zero.data()), -2.756815599614018, 1e-12);
    EXPECT_NEAR(std::exp(def.log_pdf(zero.data())), 0.06349363593424098, 1e-12);
}

// Expected literals computed from Julia's MvNormalF log_pdf formula.
TEST(MvNormal, JuliaFormulaAgreement) {
    Eigen::Matrix2d sigma2;
    sigma2 << 2.0, 0.5,
              0.5, 1.5;
    const MvNormal<2> mv2(Eigen::Vector2d(1.0, -0.5), sigma2);
    const Eigen::Vector2d x2(1.5, 0.5);
    EXPECT_NEAR(mv2.log_pdf(x2.data()), -3.6035251463623488, 1e-12);
    expect_julia_log_pdf<2>(mv2, x2);

    Eigen::Matrix3d sigma3;
    sigma3 << 2.0, 0.3, 0.1,
              0.3, 1.2, 0.2,
              0.1, 0.2, 0.9;
    const MvNormal<3> mv3(Eigen::Vector3d(0.5, -1.0, 2.0), sigma3);
    const Eigen::Vector3d x3(0.0, 0.0, 1.0);
    EXPECT_NEAR(mv3.log_pdf(x3.data()), -4.426300708163545, 1e-12);
    expect_julia_log_pdf<3>(mv3, x3);
}
