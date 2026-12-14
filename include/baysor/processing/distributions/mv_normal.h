#pragma once

#include <cstdint>

#include "baysor/utils/general.h"

#include <Eigen/Dense>
#include <cmath>
#include <vector>

namespace baysor {

/// Shape prior for cell size regularization.
/// Template parameter N = spatial dimensionality (2 or 3).
template<int N>
struct ShapePrior {
    Eigen::Matrix<double, N, 1> std_values;
    Eigen::Matrix<double, N, 1> std_value_stds;
    int n_samples;
};

/// Multivariate normal with cached inverse and pdf divider.
/// Fixed-size for 2D or 3D — no heap allocation per component.
template<int N>
struct MvNormal {
    using Vec = Eigen::Matrix<double, N, 1>;
    using Mat = Eigen::Matrix<double, N, N>;

    Vec mu;
    Mat sigma;
    Mat sigma_inv;
    double pdf_divider;  // 0.5 * log((2*pi)^3 * det(sigma)), exponent 3 in 2D too (as Julia)

    MvNormal() : MvNormal(Vec::Zero(), Mat::Identity()) {}

    MvNormal(const Vec& mu, const Mat& sigma);

    /// Recompute sigma_inv and pdf_divider from current sigma
    void update_cache();

    double log_pdf(const double* x) const;

    /// M-step: re-estimate mean and covariance from the molecules `ids`
    /// (molecule-ID element type IdxT: 32- or 64-bit by data size, see
    /// molecule_index.h).
    template<class IdxT>
    void maximize_indexed(const Eigen::MatrixXd& pos_data, const IdxT* ids,
                          std::int64_t n_points,
                          const ShapePrior<N>* shape_prior = nullptr);
};

// Explicit instantiations declared (defined in .cpp)
extern template struct MvNormal<2>;
extern template struct MvNormal<3>;

/// Adjust covariance matrix to ensure positive-definiteness: symmetrize, then
/// add a growing ridge (1e-4, x1.5 per step) to the diagonal until the
/// Cholesky factorization succeeds and the determinant exceeds 1e-10.
template<int N>
void adjust_cov_matrix(Eigen::Matrix<double, N, N>& sigma);

/// Adjust covariance by shape prior (shrinkage toward expected cell size)
template<int N>
void adjust_cov_by_prior(Eigen::Matrix<double, N, N>& sigma, const ShapePrior<N>& prior,
                         std::int64_t n_samples);

} // namespace baysor
