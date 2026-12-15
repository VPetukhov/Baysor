// ICA initialisation of the MRF molecule clustering (cluster_molecules_ica):
// gene co-occurrence matrix -> whitening -> FastICA -> initial expression
// profiles. Kept apart from the MRF EM (molecule_clustering.cpp) so that the
// irlba templates do not change how the EM loop is compiled.

#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/bmm_algorithm/gene_pair_matrix.h"
#include "baysor/processing/bmm_algorithm/gene_structure.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <irlba/compute.hpp>
#include <irlba/wrappers.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace baysor {

namespace {

using SpMat = Eigen::SparseMatrix<double>;

// irlba matrix interface (irlba/MockMatrix.hpp) for A = X' with X sparse
// (CSC, plus its transpose so that both products are column dot products).
// irlba centres the columns of A, i.e. the rows of X, so the right singular
// vectors of the centred A are the eigenvectors of the row covariance of X.
// Every output entry is summed in a fixed order by one task, so the products
// do not depend on the thread count.
class SparseTransposeOperator {
public:
    SparseTransposeOperator(const SpMat& x, const SpMat& x_t) : x_(x), x_t_(x_t) {}

    Eigen::Index rows() const { return x_.cols(); }
    Eigen::Index cols() const { return x_.rows(); }

    struct Workspace {};
    struct AdjointWorkspace {};
    Workspace workspace() const { return {}; }
    AdjointWorkspace adjoint_workspace() const { return {}; }

    // out = X' * rhs
    template <class Right>
    void multiply(const Right& rhs, Workspace&, Eigen::VectorXd& out) const {
        column_dots(x_, rhs, out);
    }

    // out = X * rhs
    template <class Right>
    void adjoint_multiply(const Right& rhs, AdjointWorkspace&, Eigen::VectorXd& out) const {
        column_dots(x_t_, rhs, out);
    }

    template <class EigenMatrix>
    EigenMatrix realize() const { return EigenMatrix(x_t_); }

private:
    // out(j) = sum over the stored entries (i, j) of m of m(i, j) * rhs(i)
    template <class Right>
    static void column_dots(const SpMat& m, const Right& rhs, Eigen::VectorXd& out) {
        out.resize(m.cols());
        parallel_for(0, m.cols(), 64, [&](std::int64_t j) {
            double sum = 0.0;
            for (SpMat::InnerIterator it(m, static_cast<Eigen::Index>(j)); it; ++it)
                sum += it.value() * rhs.coeff(it.row());
            out(j) = sum;
        });
    }

    const SpMat& x_;
    const SpMat& x_t_;
};

// Row means of X, each summed in column order.
Eigen::VectorXd row_means(const SpMat& x) {
    Eigen::VectorXd sums = Eigen::VectorXd::Zero(x.rows());
    for (Eigen::Index j = 0; j < x.cols(); ++j)
        for (SpMat::InnerIterator it(x, j); it; ++it) sums(it.row()) += it.value();
    return sums / static_cast<double>(std::max<Eigen::Index>(1, x.cols()));
}

// Julia's fit(ICA, X, k) rejects k > min(m, n) with an error, on which the
// clustering falls back to the hash initialisation.
void check_ica_components(Eigen::Index n_features, Eigen::Index n_samples, int n_components) {
    if (n_components > std::min(n_features, n_samples))
        throw std::invalid_argument("k must not exceed min(m, n).");
}

// W0 = P * diag(1 / sqrt(lambda)), with tiny eigenvalues clamped.
Eigen::MatrixXd whitening_matrix(detail::IcaWhitening wh) {
    for (Eigen::Index i = 0; i < wh.eigenvalues.size(); ++i)
        if (wh.eigenvalues(i) < 1e-10) wh.eigenvalues(i) = 1e-10;
    return wh.eigenvectors * wh.eigenvalues.cwiseSqrt().cwiseInverse().asDiagonal(); // m × k
}

// Symmetric FastICA (tanh nonlinearity) on whitened data Z (k × n_samples),
// as in Julia's MultivariateStats.ICA. Returns the rotation W (k × k).
Eigen::MatrixXd fast_ica_rotation(const Eigen::MatrixXd& Z) {
    constexpr int max_iter = 1000;
    constexpr double tolerance = 1e-5;
    const int n_components = static_cast<int>(Z.rows());
    const int n_samples = static_cast<int>(Z.cols());
    std::mt19937 rng(static_cast<std::mt19937::result_type>(42 + test_seed_offset()));
    std::normal_distribution<double> ndist(0.0, 1.0);
    Eigen::MatrixXd W(n_components, n_components);
    for (int c = 0; c < n_components; ++c) {
        for (int r = 0; r < n_components; ++r) {
            W(r, c) = ndist(rng);
        }
        double norm = W.col(c).norm();
        if (norm > 0.0) W.col(c) /= norm;
    }

    Eigen::MatrixXd W_prev(n_components, n_components);
    Eigen::MatrixXd U(n_samples, n_components);
    Eigen::MatrixXd Y(n_components, n_components);
    Eigen::VectorXd E1(n_components);

    for (int iter = 0; iter < max_iter; ++iter) {
        W_prev = W;

        // U <- W' * X, stored as (n_samples × n_components)
        U.noalias() = Z.transpose() * W;

        // Tanh nonlinearity with a=1 and mean derivative per component.
        for (int c = 0; c < n_components; ++c) {
            double deriv_sum = 0.0;
            for (int i = 0; i < n_samples; ++i) {
                double t = std::tanh(U(i, c));
                U(i, c) = t;
                deriv_sum += 1.0 - t * t;
            }
            E1(c) = deriv_sum / static_cast<double>(n_samples);
        }

        // Y <- E{x g(w'x)}
        Y.noalias() = (Z * U) / static_cast<double>(n_samples);

        // W <- Y - E{g'(w'x)} * W
        for (int c = 0; c < n_components; ++c) {
            W.col(c) = Y.col(c) - E1(c) * W.col(c);
        }

        // Symmetric decorrelation: W <- W * (W'W)^(-1/2)
        Eigen::MatrixXd gram = W.transpose() * W;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> gram_eig(gram);
        Eigen::VectorXd gram_vals = gram_eig.eigenvalues();
        for (int i = 0; i < gram_vals.size(); ++i) {
            if (gram_vals(i) < 1e-10) gram_vals(i) = 1e-10;
        }
        Eigen::MatrixXd invsqrt =
            gram_eig.eigenvectors() *
            gram_vals.cwiseSqrt().cwiseInverse().asDiagonal() *
            gram_eig.eigenvectors().transpose();
        W = W * invsqrt;

        Eigen::MatrixXd prod = W * W_prev.transpose();
        double chg = 0.0;
        for (int i = 0; i < n_components; ++i) {
            chg = std::max(chg, std::abs(std::abs(prod(i, i)) - 1.0));
        }
        if (chg < tolerance) break;
    }
    return W;
}

// Eigen's GEMM must stay inline inside a Baysor pool worker: its own pool
// would schedule work while the Baysor pool is busy.
class EigenSingleThreadScope {
public:
    EigenSingleThreadScope() : previous_(std::max(1, Eigen::nbThreads())) {
        Eigen::setNbThreads(1);
    }
    ~EigenSingleThreadScope() { Eigen::setNbThreads(previous_); }
    EigenSingleThreadScope(const EigenSingleThreadScope&) = delete;
    EigenSingleThreadScope& operator=(const EigenSingleThreadScope&) = delete;

private:
    int previous_;
};

// C = Xc * Xc' / (n_samples - 1) on the Baysor pool: fixed 128x128 tiles of
// the symmetric covariance, lower tiles computed and mirrored. Each tile is
// one task and sums its columns in the same order at every thread count.
Eigen::MatrixXd dense_covariance(const Eigen::MatrixXd& Xc, std::int64_t n_samples) {
    const Eigen::Index n_features = Xc.rows();
    constexpr Eigen::Index kTile = 128;
    const std::int64_t n_tiles =
        static_cast<std::int64_t>((n_features + kTile - 1) / kTile);
    Eigen::MatrixXd cov(n_features, n_features);
    EigenSingleThreadScope single_threaded;
    run_parallel_chunks(0, n_tiles * n_tiles, 1, Scheduling::Dynamic,
                        [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            const std::int64_t ti = t / n_tiles;
            const std::int64_t tj = t % n_tiles;
            if (tj > ti) continue;
            const Eigen::Index ri = static_cast<Eigen::Index>(ti * kTile);
            const Eigen::Index cj = static_cast<Eigen::Index>(tj * kTile);
            const Eigen::Index rows = std::min<Eigen::Index>(kTile, n_features - ri);
            const Eigen::Index cols = std::min<Eigen::Index>(kTile, n_features - cj);
            const Eigen::MatrixXd block =
                Xc.middleRows(ri, rows) * Xc.middleRows(cj, cols).transpose();
            cov.block(ri, cj, rows, cols) = block;
            if (ti != tj) cov.block(cj, ri, cols, rows) = block.transpose();
        }
    });
    cov /= static_cast<double>(std::max<std::int64_t>(1, n_samples - 1));
    return cov;
}

} // namespace

namespace detail {

// Julia's MultivariateStats.ICA whitening: full covariance
// C = Xc * Xc' / (n - 1), Xc = X - rowmean(X), and its complete symmetric
// eigen-decomposition, of which the top k pairs are kept. `centred`, when
// given, receives Xc so that the caller does not centre X a second time.
IcaWhitening dense_whitening_with_centred(const Eigen::MatrixXd& X, int k,
                                          Eigen::MatrixXd* centred) {
    check_ica_components(X.rows(), X.cols(), k);
    const int n_features = static_cast<int>(X.rows());
    const int n_samples  = static_cast<int>(X.cols());
    Eigen::VectorXd mean_vec = X.rowwise().mean();
    Eigen::MatrixXd Xc = X.colwise() - mean_vec;
    Eigen::MatrixXd cov = dense_covariance(Xc, n_samples);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(cov);
    IcaWhitening out;
    out.eigenvalues.resize(k);
    out.eigenvectors.resize(n_features, k);
    for (int i = 0; i < k; ++i) {
        int src_idx = n_features - 1 - i;
        out.eigenvalues(i) = eig.eigenvalues()(src_idx);
        out.eigenvectors.col(i) = eig.eigenvectors().col(src_idx);
    }
    if (centred != nullptr) *centred = std::move(Xc);
    return out;
}

// Truncated SVD of the implicitly centred A = X': eigenvalues d^2 / (n - 1),
// eigenvectors the right singular vectors. The sign of each vector is fixed
// (largest-magnitude entry positive, the first one on ties) so that the
// FastICA start does not depend on the solver's sign choice.
IcaWhitening ica_whitening_truncated(const SpMat& X, int k) {
    check_ica_components(X.rows(), X.cols(), k);
    const SpMat X_t = X.transpose();
    const SparseTransposeOperator op(X, X_t);
    const Eigen::VectorXd means = row_means(X);
    irlba::Centered<SparseTransposeOperator, Eigen::VectorXd> centered(op, means);
    irlba::Options opt;
    opt.convergence_tolerance = 1e-10;
    opt.max_iterations = 10000;
    opt.seed = static_cast<int>(42 + test_seed_offset());
    Eigen::MatrixXd U, V;
    Eigen::VectorXd D;
    const auto stats = irlba::compute(centered, k, U, V, D, opt);
    if (!stats.first)
        throw std::runtime_error("truncated eigen-decomposition for the ICA whitening did not converge");
    spdlog::debug("ICA whitening: truncated eigen-decomposition converged after {} restarts.", stats.second);

    const double denom = static_cast<double>(std::max<Eigen::Index>(1, X.cols() - 1));
    IcaWhitening out{D.head(k).cwiseAbs2() / denom, V.leftCols(k)};
    for (int i = 0; i < k; ++i) {
        Eigen::Index imax = 0;
        out.eigenvectors.col(i).cwiseAbs().maxCoeff(&imax);
        if (out.eigenvectors(imax, i) < 0) out.eigenvectors.col(i) *= -1.0;
    }
    return out;
}

template<class IdxT>
SpMat sparse_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    double confidence_threshold
) {
    SpMat x = detail::sparse_gene_pair_weights<IdxT>(
        genes, confidence, adj_list, nullptr, confidence_threshold);
    const std::vector<double> sum_weight = detail::sparse_gene_pair_sum_weight(x);
    detail::normalize_gene_pair_weights(&x, sum_weight);
    return x;
}

} // namespace detail

namespace {

// FastICA on the rows of X (n_features × n_samples): whitening
// W0 = P * diag(1 / sqrt(lambda)) of the top-k covariance eigenpairs, then the
// rotation. Returns the unmixing matrix W0 * W (n_features × k), Julia's
// ica_fit.W.
Eigen::MatrixXd fast_ica(const Eigen::MatrixXd& X, int k) {
    Eigen::MatrixXd Xc;
    const Eigen::MatrixXd W0 =
        whitening_matrix(detail::dense_whitening_with_centred(X, k, &Xc));
    // Z = W0' * Xc in fixed column chunks on the pool (thread-independent).
    const Eigen::Index n_samples = Xc.cols();
    Eigen::MatrixXd Z(k, n_samples);
    constexpr Eigen::Index kCols = 256;
    {
        EigenSingleThreadScope single_threaded;
        run_parallel_chunks(0, static_cast<std::int64_t>(n_samples), kCols,
                            Scheduling::Dynamic, [&](std::int64_t b, std::int64_t e, int) {
            Z.middleCols(b, e - b) =
                W0.transpose() * Xc.middleCols(b, e - b);
        });
    }
    return W0 * fast_ica_rotation(Z);
}

// The same with the truncated whitening of a sparse X: O(nnz * k) per Lanczos
// step instead of O(n^3). Equal to the dense result up to rounding and the
// eigenvector signs, which change the FastICA start point.
Eigen::MatrixXd fast_ica(const SpMat& X, int k) {
    const Eigen::MatrixXd W0 = whitening_matrix(detail::ica_whitening_truncated(X, k));

    // Z = W0' * (X - mean 1') without forming the dense centred X.
    const Eigen::VectorXd shift = W0.transpose() * row_means(X);
    Eigen::MatrixXd Z(k, X.cols());
    parallel_for(0, X.cols(), 64, [&](std::int64_t j) {
        Eigen::VectorXd col = -shift;
        for (SpMat::InnerIterator it(X, static_cast<Eigen::Index>(j)); it; ++it)
            col.noalias() += it.value() * W0.row(it.row()).transpose();
        Z.col(j) = col;
    });
    return W0 * fast_ica_rotation(Z);
}

} // namespace

namespace detail {

namespace {

// The ICA start of the EM: the absolute loadings of the FastICA unmixing
// matrix, normalised per component, for either the dense or the sparse
// co-occurrence matrix.
template<class Matrix>
Eigen::MatrixXd ica_initial_profiles_impl(const Matrix& cor_mat, int n_genes,
                                         int n_clusters, bool verbose) {
    try {
        Eigen::MatrixXd W = fast_ica(cor_mat, n_clusters);
        // Julia: (abs.(ica_fit.W) ./ sum(abs.(ica_fit.W), dims=1))'
        Eigen::MatrixXd exprs(n_clusters, n_genes);
        for (int k = 0; k < n_clusters; ++k) {
            double col_sum = W.col(k).cwiseAbs().sum();
            if (col_sum < 1e-10) col_sum = 1.0;
            for (int g = 0; g < n_genes; ++g)
                exprs(k, g) = std::abs(W(g, k)) / col_sum;
        }
        if (verbose) spdlog::info("ICA initialization succeeded ({} components).", n_clusters);
        return exprs;
    } catch (const std::exception& e) {
        spdlog::warn("ICA did not converge ({}), falling back to hash initialization.", e.what());
    } catch (...) {
        spdlog::warn("ICA failed, falling back to hash initialization."); // GCOVR_EXCL_LINE: nothing throws non-std exceptions
    }
    return {};
}

}  // namespace

Eigen::MatrixXd ica_initial_profiles(const Eigen::MatrixXd& cor_mat, int n_genes,
                                    int n_clusters, bool verbose) {
    return ica_initial_profiles_impl(cor_mat, n_genes, n_clusters, verbose);
}

Eigen::MatrixXd ica_initial_profiles(const SpMat& cor_mat, int n_genes,
                                    int n_clusters, bool verbose) {
    return ica_initial_profiles_impl(cor_mat, n_genes, n_clusters, verbose);
}

} // namespace detail

// Port of Julia's DataFrame-based wrapper for cluster_molecules_on_mrf:
// FastICA of the gene co-occurrence matrix initialises the EM, with the hash
// initialisation as fallback if ICA throws.
template<class IdxT>
ClusteringResult cluster_molecules_ica(
    const std::vector<int>& genes,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<double>& confidence,
    int n_clusters,
    double tolerance,
    double mrf_weight,
    int max_iters,
    bool verbose,
    int dense_whitening_max_genes,
    std::vector<Eigen::MatrixXd>* recorded_trajectory
) {
    if (n_clusters <= 1) return {};

    int n_genes = 0;
    for (int g : genes) if (g > n_genes) n_genes = g;

    // Gene co-occurrence matrix (n_genes × n_genes, 0-based genes) and its
    // FastICA unmixing matrix (n_genes × n_clusters). Large panels use a
    // sparse matrix (on whole-transcriptome panels ~0.1 % of the gene pairs
    // are neighbours) and the truncated whitening, as the dense one is cubic
    // in the number of genes.
    const bool truncated = n_genes > dense_whitening_max_genes;
    Eigen::MatrixXd cor_mat;
    SpMat sparse_cor_mat;
    if (truncated) {
        sparse_cor_mat = detail::sparse_gene_spatial_cor<IdxT>(genes, confidence, adj_list);
        if (verbose)
            spdlog::info("ICA whitening: truncated eigen-decomposition ({} genes > {}, {} non-zero co-occurrences).",
                         n_genes, dense_whitening_max_genes, sparse_cor_mat.nonZeros());
    } else {
        cor_mat = pairwise_gene_spatial_cor<IdxT>(genes, confidence, adj_list);
    }

    Eigen::MatrixXd initial = truncated
        ? detail::ica_initial_profiles(sparse_cor_mat, n_genes, n_clusters, verbose)
        : detail::ica_initial_profiles(cor_mat, n_genes, n_clusters, verbose);
    std::unique_ptr<Eigen::MatrixXd> exprs_init_ptr;
    if (initial.size() > 0)
        exprs_init_ptr = std::make_unique<Eigen::MatrixXd>(std::move(initial));

    // The gene-pair matrices are not read by the EM: release them (and return
    // the pages of their construction to the OS) before its arrays exist.
    cor_mat = Eigen::MatrixXd();
    SpMat().swap(sparse_cor_mat);
    release_free_heap();

    // Core EM with ICA init (or nullptr → hash fallback)
    return cluster_molecules_on_mrf(
        genes, adj_list, confidence,
        n_clusters, tolerance, mrf_weight, max_iters, verbose,
        exprs_init_ptr.get(), recorded_trajectory
    );
}

namespace detail {
template SpMat sparse_gene_spatial_cor<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    double);
template SpMat sparse_gene_spatial_cor<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&, const MoleculeGraph<WideMoleculeIndex>&,
    double);
} // namespace detail

template ClusteringResult cluster_molecules_ica<NarrowMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<NarrowMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, int,
    std::vector<Eigen::MatrixXd>*);
template ClusteringResult cluster_molecules_ica<WideMoleculeIndex>(
    const std::vector<int>&, const MoleculeGraph<WideMoleculeIndex>&,
    const std::vector<double>&, int, double, double, int, bool, int,
    std::vector<Eigen::MatrixXd>*);

} // namespace baysor
