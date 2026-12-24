// Molecule clustering: the MRF EM and its ICA initialisation
// (molecule_clustering*.cpp), the Louvain/Leiden graph backends and the
// cluster_molecules dispatcher.
#include <gtest/gtest.h>

#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/color_utils.h"
#include "baysor/processing/bmm_algorithm/gene_structure.h"
#include "baysor/utils/thread_pool.h"

#include "test_compare_helpers.h"
#include "test_cov_helpers.h"
#include "test_mrf_reference.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using AdjList = baysor::AdjList<>;
using baysor::ClusterMethod;
using baysor::ClusteringOptions;
using baysor_test::CapturingSink;
using baysor_test::LoggerGuard;
using baysor_test::expect_same_clustering;
using baysor_test::chain_adj;

using baysor_test::PoolSizeGuard;

// 4-neighbour grid over side x side molecules (row-major ids).
AdjList grid_adj(int side, const std::function<double()>& weight) {
    const int n = side * side;
    std::vector<int> src, dst;
    std::vector<double> wts;
    for (int i = 0; i < n; ++i) {
        if (i % side + 1 < side) { src.push_back(i); dst.push_back(i + 1); wts.push_back(weight()); }
        if (i + side < n) { src.push_back(i); dst.push_back(i + side); wts.push_back(weight()); }
    }
    return AdjList::from_edge_list(src.data(), dst.data(), wts.data(), static_cast<int>(src.size()), n);
}

struct GridInput {
    std::vector<int> genes;  // 1-based; 0 = unknown gene
    std::vector<double> confidence;
    AdjList adj;
};

// Two spatial domains with different gene preferences, a few unknown genes,
// random confidences and edge weights.
GridInput make_mrf_grid(int side, int n_genes, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    GridInput in;
    for (int i = 0; i < side * side; ++i) {
        int g = 1 + static_cast<int>(unif(rng) * (n_genes / 2));
        if (i % side >= side / 2) g += n_genes / 2;
        if (unif(rng) < 0.2) g = 1 + static_cast<int>(unif(rng) * n_genes);
        if (unif(rng) < 0.01) g = 0;
        in.genes.push_back(std::min(g, n_genes));
        in.confidence.push_back(0.3 + 0.7 * unif(rng));
    }
    in.genes[0] = n_genes;  // make sure the largest gene id is present
    in.adj = grid_adj(side, [&] { return 0.5 + unif(rng); });
    return in;
}

// Four spatial domains with their own gene sets, unit weights and confidences.
GridInput make_ica_domains(int side, int n_genes, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    GridInput in;
    for (int i = 0; i < side * side; ++i) {
        const int domain = (i % side < side / 2 ? 0 : 1) + (i / side < side / 2 ? 0 : 2);
        int g = 1 + domain * (n_genes / 4) + static_cast<int>(unif(rng) * (n_genes / 4));
        if (unif(rng) < 0.1) g = 1 + static_cast<int>(unif(rng) * n_genes);
        in.genes.push_back(std::min(g, n_genes));
    }
    in.genes[0] = n_genes;
    in.confidence.assign(in.genes.size(), 1.0);
    in.adj = grid_adj(side, [] { return 1.0; });
    return in;
}

// Three spatial patches of 20 molecules with patch-specific gene mixtures.
struct PatchData {
    Eigen::MatrixXd pos;               // 2 x 60
    std::vector<int> genes;            // 1-based, max 4
    std::vector<double> confidence;    // all 1.0
    AdjList adj;                       // chain over all molecules
    int n = 60;
};

PatchData make_patch_data() {
    PatchData data;
    data.pos.resize(2, data.n);
    for (int i = 0; i < data.n; ++i) {
        const int patch = i / 20;
        const int local = i % 20;
        data.pos(0, i) = 5.0 * patch + 0.2 * ((local % 4) - 1.5);
        data.pos(1, i) = 0.2 * ((local / 4) - 2.0) + 0.05 * (local % 3);
        data.genes.push_back((i % 7 == 0) ? 4 : patch + 1);
        data.confidence.push_back(1.0);
    }
    data.adj = chain_adj(data.n, [](int i) { return 1.0 + 0.2 * (i % 3); });
    return data;
}

int assert_labels_in_range(const std::vector<int>& labels, int lo, int hi) {
    std::set<int> unique(labels.begin(), labels.end());
    for (int v : unique) {
        EXPECT_GE(v, lo);
        EXPECT_LE(v, hi);
    }
    return static_cast<int>(unique.size());
}

// Level of `p` in the 16-bit neighbour copy; a double is rounded the same way
// as the float the EM stores.
template <class Scalar>
std::uint16_t reference_level(Scalar p) {
    if (!(p > 0)) return 0;
    if (p >= 1) return 65535;
    return static_cast<std::uint16_t>(static_cast<double>(p) * 65535.0 + 0.5);
}

// Serial reference for the MRF EM: every molecule is updated from its
// neighbours' values of the previous iteration, read from a 16-bit copy, with
// the same double arithmetic and the same per-gene M-step accumulation order,
// and the probabilities stored as `Scalar`. It checks that the parallel E-step
// does not change any value and that float storage keeps the hard labels of
// the double run.
template <class Scalar>
struct MrfReference {
    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> probs;
    Eigen::MatrixXd exprs;
    std::vector<int> assignment;
    std::vector<double> diffs;
    std::vector<double> change_fracs;
    std::vector<double> above_tol_fracs;
};

template <class Scalar>
MrfReference<Scalar> mrf_reference(
    const std::vector<int>& genes, const AdjList& adj_list,
    const std::vector<double>& confidence, int n_clusters, double tolerance,
    double mrf_weight, int max_iters, const Eigen::MatrixXd& exprs_init) {
    const int n_mols = static_cast<int>(genes.size());
    int n_genes = 0;
    for (int g : genes) n_genes = std::max(n_genes, g);

    std::vector<double> adj_w_conf(static_cast<size_t>(adj_list.nnz()));
    for (int i = 0; i < n_mols; ++i) {
        for (std::int64_t p = adj_list.indptr[i]; p < adj_list.indptr[i + 1]; ++p) {
            adj_w_conf[static_cast<size_t>(p)] =
                adj_list.weights[static_cast<size_t>(p)] *
                confidence[static_cast<size_t>(adj_list.indices[static_cast<size_t>(p)])];
        }
    }

    Eigen::MatrixXd exprs = exprs_init;
    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> probs(n_clusters, n_mols);
    for (int i = 0; i < n_mols; ++i) {
        const int g0 = genes[i] - 1;
        double col_sum = 0.0;
        for (int k = 0; k < n_clusters; ++k) {
            const double p = (g0 >= 0) ? exprs(k, g0) : (1.0 / n_clusters);
            probs(k, i) = static_cast<Scalar>(p);
            col_sum += p;
        }
        if (col_sum > 1e-100) {
            for (int k = 0; k < n_clusters; ++k)
                probs(k, i) = static_cast<Scalar>(probs(k, i) / col_sum);
        } else {
            for (int k = 0; k < n_clusters; ++k)
                probs(k, i) = static_cast<Scalar>(1.0 / n_clusters);
        }
    }

    Eigen::Matrix<std::uint16_t, Eigen::Dynamic, Eigen::Dynamic> levels(n_clusters, n_mols);
    std::vector<double> p_new(static_cast<size_t>(n_clusters));
    MrfReference<Scalar> out;
    std::vector<std::int64_t> above_tol_counts;
    for (int iter = 0; iter < max_iters; ++iter) {
        double max_diff = 0.0;
        int n_changed = 0;
        int n_above_tol = 0;
        for (int i = 0; i < n_mols; ++i)
            for (int k = 0; k < n_clusters; ++k)
                levels(k, i) = reference_level(probs(k, i));
        for (int i = 0; i < n_mols; ++i) {
            const int g0 = genes[i] - 1;
            const std::int64_t start = adj_list.indptr[i];
            const std::int64_t end = adj_list.indptr[i + 1];
            double col_sum = 0.0;
            for (int k = 0; k < n_clusters; ++k) {
                double c_d = 0.0;
                for (std::int64_t p = start; p < end; ++p) {
                    const int j = adj_list.indices[static_cast<size_t>(p)];
                    c_d += adj_w_conf[static_cast<size_t>(p)] * levels(k, j);
                }
                c_d /= 65535.0;
                const double expr_ll = (g0 >= 0) ? exprs(k, g0) : 1.0;
                p_new[static_cast<size_t>(k)] =
                    expr_ll * std::exp(mrf_weight * c_d);
                col_sum += p_new[static_cast<size_t>(k)];
            }
            if (col_sum > 1e-100) {
                for (int k = 0; k < n_clusters; ++k)
                    p_new[static_cast<size_t>(k)] /= col_sum;
            } else {
                for (int k = 0; k < n_clusters; ++k)
                    p_new[static_cast<size_t>(k)] = 1.0 / n_clusters;
            }
            double mol_max = 0.0;
            for (int k = 0; k < n_clusters; ++k) {
                const double d =
                    std::abs(p_new[static_cast<size_t>(k)] - probs(k, i)) * confidence[i];
                if (d > mol_max) mol_max = d;
                probs(k, i) = static_cast<Scalar>(p_new[static_cast<size_t>(k)]);
            }
            if (mol_max > max_diff) max_diff = mol_max;
            if (mol_max > 1e-7) ++n_changed;
            if (mol_max >= tolerance) ++n_above_tol;
        }

        exprs.setZero();
        for (int i = 0; i < n_mols; ++i) {
            const int g0 = genes[i] - 1;
            if (g0 < 0) continue;
            for (int k = 0; k < n_clusters; ++k)
                exprs(k, g0) += confidence[i] * probs(k, i);
        }
        for (int k = 0; k < n_clusters; ++k) {
            const double norm = exprs.row(k).sum() + 1.0;
            for (int g = 0; g < n_genes; ++g)
                exprs(k, g) = (exprs(k, g) + 1.0) / norm;
        }
        out.diffs.push_back(max_diff);
        out.change_fracs.push_back(static_cast<double>(n_changed) / n_mols);
        above_tol_counts.push_back(n_above_tol);
        out.above_tol_fracs.push_back(static_cast<double>(n_above_tol) / n_mols);
        if (baysor::detail::mrf_quantile_stop_reached(above_tol_counts, n_mols, 21)) break;
    }

    exprs.setZero();
    for (int i = 0; i < n_mols; ++i) {
        const int g0 = genes[i] - 1;
        if (g0 < 0) continue;
        for (int k = 0; k < n_clusters; ++k)
            exprs(k, g0) += confidence[i] * probs(k, i);
    }
    for (int k = 0; k < n_clusters; ++k) {
        const double row_sum = exprs.row(k).sum();
        if (row_sum > 0) exprs.row(k) /= row_sum;
    }

    out.exprs = std::move(exprs);
    out.probs = std::move(probs);
    out.assignment.resize(static_cast<size_t>(n_mols));
    for (int i = 0; i < n_mols; ++i) {
        int best_k = 0;
        for (int k = 1; k < n_clusters; ++k)
            if (out.probs(k, i) > out.probs(best_k, i)) best_k = k;
        out.assignment[static_cast<size_t>(i)] = best_k + 1;
    }
    return out;
}

template <class Scalar>
void expect_reference_matches(const MrfReference<Scalar>& ref,
                              const baysor::ClusteringResult& res) {
    ASSERT_EQ(ref.assignment, res.assignment);
    ASSERT_EQ(ref.diffs, res.diffs);
    ASSERT_EQ(ref.change_fracs, res.change_fracs);
    ASSERT_EQ(ref.above_tol_fracs, res.above_tol_fracs);
    ASSERT_EQ(ref.probs.rows(), res.assignment_probs.rows());
    ASSERT_EQ(ref.probs.cols(), res.assignment_probs.cols());
    for (Eigen::Index i = 0; i < ref.probs.size(); ++i)
        ASSERT_EQ(static_cast<float>(ref.probs.data()[i]), res.assignment_probs.data()[i])
            << "prob " << i;
    ASSERT_EQ(ref.exprs.rows(), res.exprs.rows());
    ASSERT_EQ(ref.exprs.cols(), res.exprs.cols());
    for (Eigen::Index i = 0; i < ref.exprs.size(); ++i)
        ASSERT_EQ(ref.exprs.data()[i], res.exprs.data()[i]) << "expr " << i;
}

// Non-negative, mostly sparse "co-occurrence-like" matrix with a few dominant,
// well separated directions.
Eigen::MatrixXd structured_matrix(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    Eigen::MatrixXd x = Eigen::MatrixXd::Zero(n, n);
    const int n_blocks = 6;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            const bool same_block = (r * n_blocks / n) == (c * n_blocks / n);
            const double scale = same_block ? 1.0 + (r * n_blocks / n) : 0.05;
            if (unif(rng) < (same_block ? 0.3 : 0.02)) x(r, c) = scale * unif(rng);
        }
    }
    return x;
}

// Same eigenvalues and eigenvectors up to sign; the truncated vectors have a
// positive largest-magnitude entry.
void expect_same_eigenpairs(const baysor::detail::IcaWhitening& dense,
                            const baysor::detail::IcaWhitening& trunc) {
    ASSERT_EQ(dense.eigenvalues.size(), trunc.eigenvalues.size());
    ASSERT_EQ(dense.eigenvectors.rows(), trunc.eigenvectors.rows());
    for (Eigen::Index i = 0; i < dense.eigenvalues.size(); ++i) {
        EXPECT_NEAR(trunc.eigenvalues(i), dense.eigenvalues(i), 1e-9 * dense.eigenvalues(0)) << i;
        const double dot = trunc.eigenvectors.col(i).dot(dense.eigenvectors.col(i));
        EXPECT_NEAR(std::abs(dot), 1.0, 1e-8) << i;
        Eigen::Index imax = 0;
        trunc.eigenvectors.col(i).cwiseAbs().maxCoeff(&imax);
        EXPECT_GT(trunc.eigenvectors(imax, i), 0.0) << i;
    }
}

// 12 molecules on a chain cycling through exactly 3 genes.
const std::vector<int> kThreeGenes = {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3};

} // namespace

// ============================================================================
// cluster_molecules_on_mrf
// ============================================================================

TEST(Clustering, MrfAutoIterationsHashInitConvergesVerbosely) {
    const std::vector<int> genes = {1, 1, 1, 1, 1, 2, 2, 2, 2, 2};
    const std::vector<double> confidence(10, 1.0);
    auto adj = chain_adj(10, [](int i) { return 1.0 + 0.2 * (i % 3); });

    // max_iters = -1 selects the automatic budget; tol = 1.0 guarantees the
    // convergence check (first evaluated after 20+ iterations) triggers.
    auto result = baysor::cluster_molecules_on_mrf(
        genes, baysor_test::as_graph(adj), confidence, /*n_clusters=*/2,
        /*tol=*/1.0, /*mrf_weight=*/1.0, /*max_iters=*/-1,
        /*verbose=*/true, /*exprs_init=*/nullptr);

    ASSERT_EQ(result.assignment.size(), 10u);
    assert_labels_in_range(result.assignment, 1, 2);
    ASSERT_EQ(result.diffs.size(), 21u);       // converged at iteration 21
    EXPECT_LT(result.diffs.back(), 1.0);
    ASSERT_EQ(result.change_fracs.size(), 21u);
    ASSERT_EQ(result.above_tol_fracs.size(), result.diffs.size());
    EXPECT_EQ(result.stop_tolerance, 1.0);
    EXPECT_EQ(result.stop_window, 21);
    EXPECT_TRUE(result.converged);
    EXPECT_FALSE(result.stopped_at_max_iters);
    EXPECT_EQ(result.stop_iteration, 21);
    ASSERT_EQ(result.exprs.rows(), 2);
    ASSERT_EQ(result.exprs.cols(), 2);
    for (int k = 0; k < result.exprs.rows(); ++k) {
        EXPECT_NEAR(result.exprs.row(k).sum(), 1.0, 1e-9);
    }
    ASSERT_EQ(result.assignment_probs.rows(), 2);
    EXPECT_EQ(result.assignment_probs.cols(), 10);
}

TEST(Clustering, MrfZeroInitGeneColumnProducesUniformProbabilities) {
    const std::vector<int> genes = {1, 1, 2, 2};
    const std::vector<double> confidence(4, 1.0);
    auto adj = chain_adj(4, [](int i) { return 1.0 + 0.2 * (i % 3); });

    // Gene column 1 is all zeros: molecules carrying gene 1 get a uniform
    // initialization (col_sum == 0 branch) and later win the argmax tie by
    // landing in cluster 1, while gene 2 molecules follow the 0.9 profile.
    Eigen::MatrixXd exprs_init(2, 2);
    exprs_init <<
        0.0, 0.1,
        0.0, 0.9;

    auto result = baysor::cluster_molecules_on_mrf(
        genes, baysor_test::as_graph(adj), confidence, /*n_clusters=*/2,
        /*tol=*/0.0, /*mrf_weight=*/0.0, /*max_iters=*/1,
        /*verbose=*/false, &exprs_init);

    EXPECT_EQ(result.assignment, (std::vector<int>{1, 1, 2, 2}));
    ASSERT_EQ(result.diffs.size(), 1u);
    // Column-normalized probabilities for the zero-profile gene are uniform.
    EXPECT_NEAR(result.assignment_probs(0, 0), 0.5, 1e-12);
    EXPECT_NEAR(result.assignment_probs(1, 0), 0.5, 1e-12);
}

// FITSB-3: the hash start is the gene frequency of the rows the fit sees. The
// monolith counts its molecules' genes and the chunk fit its core rows; both
// pass the same count vector, so a one-chunk section starts where the monolith
// does (it used to pass one id per gene, i.e. a uniform frequency).
TEST(MrfHashInit, TheStartFollowsTheMoleculeGeneFrequencies) {
    // One count per gene, built the way the monolith builds it.
    std::vector<std::int64_t> counts(3, 0);
    for (int g : kThreeGenes) counts[static_cast<std::size_t>(g - 1)] += 1;
    ASSERT_EQ(counts, (std::vector<std::int64_t>{4, 4, 4}));
    const Eigen::MatrixXd uniforms = baysor::detail::hash_initial_profiles(counts, 3);
    // Frequencies, not totals: doubling every count gives the same matrix.
    const Eigen::MatrixXd doubled =
        baysor::detail::hash_initial_profiles({8, 8, 8}, 3);
    EXPECT_EQ((uniforms - doubled).cwiseAbs().maxCoeff(), 0.0);
    ASSERT_EQ(uniforms.rows(), 3);
    ASSERT_EQ(uniforms.cols(), 3);
    // An even panel gives nearly the same profile for every gene (the hash
    // perturbation is up to 5 %); a skewed one does not.
    for (int k = 0; k < 3; ++k) {
        EXPECT_NEAR(uniforms(k, 0), uniforms(k, 1), 1e-4) << k;
        EXPECT_NEAR(uniforms(k, 0), uniforms(k, 2), 1e-4) << k;
    }
    // A skewed panel is not the uniform one, and the frequent gene leads in
    // every cluster (the hash perturbation is at most 5 % of the frequency).
    const Eigen::MatrixXd skewed = baysor::detail::hash_initial_profiles({8, 1, 1}, 3);
    EXPECT_GT((skewed - uniforms).cwiseAbs().maxCoeff(), 0.1);
    for (int k = 0; k < 3; ++k) {
        EXPECT_GT(skewed(k, 0), skewed(k, 1)) << k;
        EXPECT_GT(skewed(k, 0), skewed(k, 2)) << k;
    }
}

// Storing the probabilities as float must not change the hard labels of a
// small fixture relative to the same algorithm with double storage.
TEST(MrfNeighbourCopy, FloatProbabilitiesKeepDoubleHardLabels) {
    for (unsigned seed : {3u, 77u, 2026u}) {
        const GridInput in = make_mrf_grid(20, 10, seed);
        const int n_clusters = 4;
        Eigen::MatrixXd init(n_clusters, 10);
        for (int k = 0; k < n_clusters; ++k)
            for (int g = 0; g < 10; ++g)
                init(k, g) = 0.02 + 0.03 * (1 + (k * 10 + g) % 13);

        const auto double_ref = mrf_reference<double>(
            in.genes, in.adj, in.confidence, n_clusters, 0.01, 1.0, 30, init);
        const auto float_ref = mrf_reference<float>(
            in.genes, in.adj, in.confidence, n_clusters, 0.01, 1.0, 30, init);
        PoolSizeGuard pool(4);
        const auto result = baysor::cluster_molecules_on_mrf(
            in.genes, baysor_test::as_graph(in.adj), in.confidence, n_clusters, 0.01, 1.0, 30,
            /*verbose=*/false, &init);

        SCOPED_TRACE(seed);
        EXPECT_EQ(double_ref.assignment, float_ref.assignment);
        EXPECT_EQ(result.assignment, double_ref.assignment);
        expect_reference_matches(float_ref, result);
    }
}

TEST(MrfNeighbourCopy, QuantiseRoundsToNearestLevel) {
    using baysor::detail::mrf_quantise;
    EXPECT_EQ(mrf_quantise(0.0f), 0);
    EXPECT_EQ(mrf_quantise(1.0f), 65535);
    EXPECT_EQ(mrf_quantise(0.5f), 32768);
    EXPECT_EQ(mrf_quantise(7.6e-6f), 0);
    EXPECT_EQ(mrf_quantise(7.7e-6f), 1);
    EXPECT_EQ(mrf_quantise(1.0000001f), 65535);
    EXPECT_EQ(mrf_quantise(-1e-9f), 0);
    EXPECT_EQ(mrf_quantise(std::numeric_limits<float>::quiet_NaN()), 0);
}

// The E-step reads edge weight x neighbour confidence per visit. Run to
// convergence, the EM must equal the serial reference (which keeps a per-edge
// mirror of the weights) bit for bit at 1, 2, 3, 6 and 8 threads, with narrow
// and wide molecule IDs; the hash-initialised and the ICA-initialised runs
// must not depend on the thread count or the ID type either.
TEST(MrfClusteringIdentity, NeighbourWeightsOnTheFlyMatchTheMirrorReference) {
    const int thread_counts[] = {1, 2, 3, 6, 8};
    struct Case { int side, n_genes; unsigned seed; int n_clusters; double mrf_weight; };
    const Case cases[] = {{80, 40, 17, 3, 1.0}, {40, 12, 5, 4, 1.3}};
    for (const auto& c : cases) {
        const GridInput in = make_mrf_grid(c.side, c.n_genes, c.seed);
        Eigen::MatrixXd init(c.n_clusters, c.n_genes);
        for (int k = 0; k < c.n_clusters; ++k)
            for (int g = 0; g < c.n_genes; ++g)
                init(k, g) = 0.03 + 0.05 * (1 + (k * c.n_genes + g) % 11);
        const auto reference = mrf_reference<float>(
            in.genes, in.adj, in.confidence, c.n_clusters, 0.01, c.mrf_weight, 400, init);
        ASSERT_LT(reference.diffs.size(), 400u);  // converged by the quantile stop
        std::optional<baysor::ClusteringResult> first_hash;
        for (int threads : thread_counts) {
            PoolSizeGuard pool(threads);
            SCOPED_TRACE("side " + std::to_string(c.side) + ", threads " + std::to_string(threads));
            const auto narrow = baysor::cluster_molecules_on_mrf(
                in.genes, baysor_test::as_graph(in.adj), in.confidence, c.n_clusters, 0.01, c.mrf_weight, 400, false, &init);
            expect_reference_matches(reference, narrow);

            const auto hash_narrow = baysor::cluster_molecules_on_mrf(
                in.genes, baysor_test::as_graph(in.adj), in.confidence, c.n_clusters, 0.01, c.mrf_weight, 400, false);
            if (!first_hash) first_hash = hash_narrow;
            expect_same_clustering(*first_hash, hash_narrow);
        }
    }

    const GridInput ica = make_ica_domains(40, 16, 3);
    std::optional<baysor::ClusteringResult> first_ica;
    for (int threads : {1, 2, 6}) {
        PoolSizeGuard pool(threads);
        SCOPED_TRACE("ICA, threads " + std::to_string(threads));
        const auto narrow = baysor::cluster_molecules_ica(
            ica.genes, baysor_test::as_graph(ica.adj), ica.confidence, 4, 0.01, 1.0, 400, false);
        if (!first_ica) first_ica = narrow;
        expect_same_clustering(*first_ica, narrow);
        EXPECT_GT(assert_labels_in_range(narrow.assignment, 1, 4), 1);
    }
}


// The quantile stop reads the share of molecules changing by >= tolerance.
// A trajectory whose maximum stays above the tolerance still stops once at
// most 0.1 % of the molecules change (1 of 1000); 0.2 % (2 of 1000) does not.
TEST(MrfQuantileStop, CountsMoleculesAtOrAboveTolerance) {
    using Counts = std::vector<std::int64_t>;
    const Counts one_of_1000(21, 1);
    const Counts two_of_1000(21, 2);
    EXPECT_TRUE(baysor::detail::mrf_quantile_stop_reached(one_of_1000, 1000, 21));
    EXPECT_FALSE(baysor::detail::mrf_quantile_stop_reached(two_of_1000, 1000, 21));
    // The boundary is exact: floor(0.1 % of n) molecules are allowed.
    EXPECT_TRUE(baysor::detail::mrf_quantile_stop_reached(Counts(21, 1), 1001, 21));
    EXPECT_FALSE(baysor::detail::mrf_quantile_stop_reached(Counts(21, 2), 1001, 21));
    EXPECT_TRUE(baysor::detail::mrf_quantile_stop_reached(Counts(21, 0), 999, 21));
    EXPECT_FALSE(baysor::detail::mrf_quantile_stop_reached(Counts(21, 1), 999, 21));
    // Wide mode: counts and the molecule number beyond 2^31.
    const std::int64_t n_wide = 3'000'000'000LL;
    EXPECT_TRUE(baysor::detail::mrf_quantile_stop_reached(Counts(21, n_wide / 1000), n_wide, 21));
    EXPECT_FALSE(baysor::detail::mrf_quantile_stop_reached(Counts(21, n_wide / 1000 + 1), n_wide, 21));
}

// The rule requires stop_window consecutive low-share iterations: a high
// iteration inside the window resets it.
TEST(MrfQuantileStop, RequiresTwentyOneConsecutiveIterations) {
    using baysor::detail::mrf_quantile_stop_reached;
    using Counts = std::vector<std::int64_t>;
    EXPECT_FALSE(mrf_quantile_stop_reached(Counts(20, 0), 1000, 21));
    EXPECT_TRUE(mrf_quantile_stop_reached(Counts(21, 0), 1000, 21));

    Counts twenty_low_then_high(21, 0);
    twenty_low_then_high.back() = 2;
    EXPECT_FALSE(mrf_quantile_stop_reached(twenty_low_then_high, 1000, 21));

    // One high iteration followed by 21 low ones stops; a high one at the end
    // of an otherwise low run does not.
    Counts low_after_high(22, 0);
    low_after_high.front() = 2;
    EXPECT_TRUE(mrf_quantile_stop_reached(low_after_high, 1000, 21));
    Counts high_at_end(22, 0);
    high_at_end.back() = 2;
    EXPECT_FALSE(mrf_quantile_stop_reached(high_at_end, 1000, 21));
}

// The EM stops exactly when its own trace first ends a 21-iteration window of
// shares <= 0.1 %, and cutting it there does not change the earlier trace.
TEST(MrfQuantileStop, EmStopsAtTheFirstConvergedWindow) {
    const GridInput in = make_mrf_grid(80, 40, 31);
    PoolSizeGuard pool(4);
    auto res = baysor::cluster_molecules_on_mrf(in.genes, baysor_test::as_graph(in.adj), in.confidence, 3, 0.01, 1.0, 3000, false);
    ASSERT_LT(res.diffs.size(), 3000u);
    ASSERT_EQ(res.above_tol_fracs.size(), res.diffs.size());

    int expected = 0;
    for (size_t t = 20; t < res.above_tol_fracs.size(); ++t) {
        bool all_low = true;
        for (size_t u = t - 20; u <= t; ++u)
            if (res.above_tol_fracs[u] > 0.001) { all_low = false; break; }
        if (all_low) { expected = static_cast<int>(t) + 1; break; }
    }
    ASSERT_GT(expected, 0);
    EXPECT_EQ(res.diffs.size(), static_cast<size_t>(expected));
    EXPECT_EQ(res.stop_iteration, static_cast<int>(res.diffs.size()));
    EXPECT_EQ(res.stop_window, 21);
    EXPECT_DOUBLE_EQ(res.stop_tolerance, 0.01);

    auto cut = baysor::cluster_molecules_on_mrf(
        in.genes, baysor_test::as_graph(in.adj), in.confidence, 3, 0.01, 1.0, expected, false);
    expect_same_clustering(res, cut);
}

// ============================================================================
// MRF neighbour weight per cluster count and the damped E-step (the only mode;
// the chunked fit's use of them is in test_chunk_fits.cpp)
// ============================================================================

namespace {

double mrf_weight_of(const AdjList& adj, const std::vector<double>& confidence, int n_clusters,
                     double floor, bool verbose = false) {
    const std::int64_t n = static_cast<std::int64_t>(confidence.size());
    const double sum = baysor::mrf_neighbour_weight_sum(baysor_test::as_graph(adj),
                                                        confidence.data(), n);
    return baysor::mrf_weight_for_clusters(sum, n, n_clusters, floor, verbose);
}

}  // namespace

// d̄ is the mean over molecules of sum_j w_ij * confidence_j; the weight is
// always max(mrf_weight, kMrfWeightPerCluster * K / d̄), never a switch.
TEST(MrfWeight, FormulaAndFloor) {
    // Chain 0-1-2-3, unit weights (both directions stored).
    const AdjList adj = chain_adj(4);
    const std::vector<double> conf = {1.0, 0.5, 0.5, 1.0};
    // Row sums of w_ij * conf_j: 0.5, 1.5, 1.5, 0.5 -> d̄ = 1.
    EXPECT_DOUBLE_EQ(mrf_weight_of(adj, conf, 6, 1.0), 6.0);
    // K / d̄ below the floor: the configured weight wins.
    EXPECT_DOUBLE_EQ(mrf_weight_of(adj, conf, 2, 4.0), 4.0);
    EXPECT_DOUBLE_EQ(mrf_weight_of(adj, conf, 6, 8.0), 8.0);
    // K = 2 with d̄ = 1: K / d̄ already lifts the default floor of 1.
    EXPECT_DOUBLE_EQ(mrf_weight_of(adj, conf, 2, 1.0), 2.0);
    // No molecules: the floor is returned unchanged.
    EXPECT_DOUBLE_EQ(baysor::mrf_weight_for_clusters(0.0, 0, 6, 2.5, false), 2.5);
}

// Only the counted molecules (a chunk's core rows) enter the sum, each with
// every neighbour.
TEST(MrfWeight, TheSumRunsOverTheCountedMolecules) {
    const AdjList adj = chain_adj(4);
    const std::vector<double> conf = {1.0, 0.5, 0.5, 1.0};
    const std::vector<std::uint8_t> counted = {1, 0, 0, 1};
    EXPECT_DOUBLE_EQ(baysor::mrf_neighbour_weight_sum(baysor_test::as_graph(adj), conf.data(), 4,
                                                      counted.data()),
                     1.0);
}

TEST(MrfWeight, LogsMeanNeighbourWeightAndEffectiveWeight) {
    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    const AdjList adj = chain_adj(4);
    const std::vector<double> conf = {1.0, 0.5, 0.5, 1.0};
    mrf_weight_of(adj, conf, 6, 1.0, true);
    const std::string log = sink->data();
    EXPECT_NE(log.find("d=1.0000"), std::string::npos) << log;
    EXPECT_NE(log.find("= 6.0000"), std::string::npos) << log;
}

// The undamped kernel (damping 0) is still available and equals the historical
// update; the run always uses kMrfDamping.
TEST(MrfDamping, ZeroDampingIsTheUndampedUpdate) {
    const GridInput in = make_mrf_grid(40, 20, 5);
    const auto graph = baysor_test::as_graph(in.adj);
    const auto ref = baysor::cluster_molecules_on_mrf(in.genes, graph, in.confidence, 3, 0.01,
                                                      1.0, 200, false);
    expect_same_clustering(ref, baysor::cluster_molecules_on_mrf(
        in.genes, graph, in.confidence, 3, 0.01, 1.0, 200, false, nullptr, nullptr, 0.0));
    // The damped run is a different trajectory, so the default is not a no-op.
    const auto damped = baysor::cluster_molecules_on_mrf(
        in.genes, graph, in.confidence, 3, 0.01, 1.0, 200, false, nullptr, nullptr,
        baysor::kMrfDamping);
    EXPECT_NE(ref.diffs, damped.diffs);
}

// One damped step from the initial probabilities halves every change, and a
// damped run is the same as the undamped one with the damped probabilities.
TEST(MrfDamping, FirstStepIsTheDampedMix) {
    const GridInput in = make_mrf_grid(30, 10, 29);
    const auto graph = baysor_test::as_graph(in.adj);
    const auto one = baysor::cluster_molecules_on_mrf(in.genes, graph, in.confidence, 3, 0.0, 6.0,
                                                      1, false, nullptr, nullptr,
                                                      baysor::kMrfDamping);
    const auto one_plain = baysor::cluster_molecules_on_mrf(in.genes, graph, in.confidence, 3, 0.0,
                                                            6.0, 1, false, nullptr, nullptr, 0.0);
    ASSERT_EQ(one.diffs.size(), 1u);
    // The float storage of the previous probabilities rounds the damped mix.
    EXPECT_NEAR(one.diffs[0], baysor::kMrfDamping * one_plain.diffs[0], 1e-6);
}

TEST(MrfDamping, ResultsDoNotDependOnThreadCount) {
    const GridInput in = make_mrf_grid(80, 40, 31);
    const auto graph = baysor_test::as_graph(in.adj);
    baysor::ClusteringResult ref;
    {
        PoolSizeGuard pool(1);
        ref = baysor::cluster_molecules_on_mrf(in.genes, graph, in.confidence, 3, 0.01, 4.0, 300,
                                               false, nullptr, nullptr, baysor::kMrfDamping);
    }
    for (int threads : {2, 5}) {
        PoolSizeGuard pool(threads);
        SCOPED_TRACE(threads);
        expect_same_clustering(ref, baysor::cluster_molecules_on_mrf(
            in.genes, graph, in.confidence, 3, 0.01, 4.0, 300, false, nullptr, nullptr,
            baysor::kMrfDamping));
    }
}

// ============================================================================
// cluster_molecules_ica
// ============================================================================

// Like Julia's fit(ICA, X, k), the ICA rejects k > min(m, n) (here 4 clusters
// for 3 genes) on the dense and on the truncated whitening path, and the
// clustering falls back to the hash initialisation.
TEST(IcaFallback, FewerGenesThanClustersFallsBackToHashInit) {
    const std::vector<double> confidence(kThreeGenes.size(), 1.0);
    auto adj = chain_adj(static_cast<int>(kThreeGenes.size()));
    const auto expected = baysor::cluster_molecules_on_mrf(
        kThreeGenes, baysor_test::as_graph(adj), confidence, 4, /*tol=*/0.0, 1.0, /*max_iters=*/10, /*verbose=*/false, nullptr);

    for (int dense_max_genes : {baysor::ica_dense_whitening_max_genes, 0}) {
        SCOPED_TRACE(dense_max_genes);
        auto sink = std::make_shared<CapturingSink>();
        LoggerGuard guard(sink);
        auto result = baysor::cluster_molecules_ica(
            kThreeGenes, baysor_test::as_graph(adj), confidence, /*n_clusters=*/4,
            /*tol=*/0.0, /*mrf_weight=*/1.0, /*max_iters=*/10, /*verbose=*/true, dense_max_genes);

        const std::string logs = sink->data();
        EXPECT_NE(logs.find("falling back to hash initialization"), std::string::npos) << logs;
        EXPECT_NE(logs.find("k must not exceed min(m, n)"), std::string::npos) << logs;
        EXPECT_EQ(logs.find("ICA initialization succeeded"), std::string::npos) << logs;

        ASSERT_EQ(result.assignment.size(), kThreeGenes.size());
        assert_labels_in_range(result.assignment, 1, 4);
        ASSERT_EQ(result.exprs.rows(), 4);
        ASSERT_EQ(result.exprs.cols(), 3);
        EXPECT_TRUE(result.exprs.allFinite());
        for (int k = 0; k < 4; ++k) EXPECT_NEAR(result.exprs.row(k).sum(), 1.0, 1e-9);
        ASSERT_EQ(result.assignment_probs.rows(), 4);
        ASSERT_EQ(result.assignment_probs.cols(), static_cast<int>(kThreeGenes.size()));
        EXPECT_EQ(result.assignment, expected.assignment);
        EXPECT_NEAR((result.exprs - expected.exprs).cwiseAbs().maxCoeff(), 0.0, 1e-12);
    }
}

// n_clusters == n_genes is allowed (only k > min(m, n) is rejected).
TEST(IcaFallback, EqualGenesAndClustersStillUsesIca) {
    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    const std::vector<double> confidence(kThreeGenes.size(), 1.0);

    auto result = baysor::cluster_molecules_ica(
        kThreeGenes, baysor_test::as_graph(chain_adj(static_cast<int>(kThreeGenes.size()))), confidence, /*n_clusters=*/3,
        /*tol=*/0.0, /*mrf_weight=*/1.0, /*max_iters=*/10, /*verbose=*/true);

    const std::string logs = sink->data();
    EXPECT_NE(logs.find("ICA initialization succeeded (3 components)"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("falling back to hash initialization"), std::string::npos) << logs;
    ASSERT_EQ(result.assignment.size(), kThreeGenes.size());
    ASSERT_EQ(result.exprs.rows(), 3);
    ASSERT_EQ(result.exprs.cols(), 3);
    ASSERT_EQ(result.assignment_probs.rows(), 3);
    ASSERT_EQ(result.assignment_probs.cols(), static_cast<int>(kThreeGenes.size()));
}

TEST(IcaTruncatedWhitening, MatchesDenseEigenDecomposition) {
    const Eigen::MatrixXd x = structured_matrix(300, 1);
    for (int k : {1, 4, 6}) {
        SCOPED_TRACE(k);
        expect_same_eigenpairs(baysor::detail::dense_whitening_with_centred(x, k, nullptr),
                               baysor::detail::ica_whitening_truncated(x.sparseView(), k));
    }
}

TEST(IcaTruncatedWhitening, SmallMatricesUseTheExactFallback) {
    // irlba switches to an exact SVD when 2k >= min(rows, cols).
    const Eigen::MatrixXd x = structured_matrix(6, 2);
    expect_same_eigenpairs(baysor::detail::dense_whitening_with_centred(x, 3, nullptr),
                           baysor::detail::ica_whitening_truncated(x.sparseView(), 3));
    EXPECT_THROW(baysor::detail::ica_whitening_truncated(x.sparseView(), 7), std::invalid_argument);
}

TEST(IcaTruncatedWhitening, ClusteringUsesTruncatedPathAboveThreshold) {
    const GridInput in = make_ica_domains(60, 40, 4);
    auto sink = std::make_shared<CapturingSink>();
    baysor::ClusteringResult ref;
    {
        LoggerGuard guard(sink);
        PoolSizeGuard pool(1);
        ref = baysor::cluster_molecules_ica(in.genes, baysor_test::as_graph(in.adj), in.confidence, 4, 0.01, 1.0, 300,
                                            /*verbose=*/true, /*dense_whitening_max_genes=*/39);
    }
    const std::string logs = sink->data();
    EXPECT_NE(logs.find("ICA whitening: truncated eigen-decomposition (40 genes > 39, "), std::string::npos) << logs;
    EXPECT_NE(logs.find("ICA initialization succeeded (4 components)"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("falling back"), std::string::npos) << logs;
    ASSERT_EQ(ref.assignment.size(), in.genes.size());

    // At or below the threshold: dense path, no truncated-whitening message.
    sink->clear();
    {
        LoggerGuard guard(sink);
        baysor::cluster_molecules_ica(in.genes, baysor_test::as_graph(in.adj), in.confidence, 4, 0.01, 1.0, 5,
                                      /*verbose=*/true, /*dense_whitening_max_genes=*/40);
    }
    EXPECT_EQ(sink->data().find("truncated eigen-decomposition"), std::string::npos) << sink->data();

    // The truncated path is deterministic and independent of the thread count.
    for (int threads : {3, 8}) {
        PoolSizeGuard pool(threads);
        auto res = baysor::cluster_molecules_ica(in.genes, baysor_test::as_graph(in.adj), in.confidence, 4, 0.01, 1.0, 300,
                                                 /*verbose=*/false, /*dense_whitening_max_genes=*/39);
        EXPECT_EQ(res.assignment, ref.assignment) << threads;
        EXPECT_EQ(res.diffs, ref.diffs) << threads;
    }
}

TEST(IcaTruncatedWhitening, SparseCoOccurrenceMatchesDenseBuilder) {
    GridInput in = make_ica_domains(50, 60, 8);
    std::mt19937 rng(2);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    for (double& c : in.confidence) c = unif(rng) < 0.2 ? 0.5 : 0.97;  // threshold 0.95
    const Eigen::MatrixXd dense = baysor::pairwise_gene_spatial_cor(
        in.genes, in.confidence, baysor_test::as_graph(in.adj));
    for (int threads : {1, 4}) {
        PoolSizeGuard pool(threads);
        const Eigen::SparseMatrix<double> sparse =
            baysor::detail::sparse_gene_spatial_cor(in.genes, in.confidence, baysor_test::as_graph(in.adj));
        ASSERT_EQ(sparse.rows(), dense.rows());
        ASSERT_EQ(sparse.cols(), dense.cols());
        const Eigen::MatrixXd as_dense = Eigen::MatrixXd(sparse);
        int nnz_dense = 0;
        for (Eigen::Index c = 0; c < dense.cols(); ++c) {
            for (Eigen::Index r = 0; r < dense.rows(); ++r) {
                if (dense(r, c) != 0.0) ++nnz_dense;
                EXPECT_EQ(dense(r, c) == 0.0, as_dense(r, c) == 0.0) << r << "," << c;
                EXPECT_NEAR(as_dense(r, c), dense(r, c), 1e-14 * std::abs(dense(r, c))) << r << "," << c;
            }
        }
        EXPECT_EQ(sparse.nonZeros(), nnz_dense);
        EXPECT_GT(nnz_dense, 0);
    }
    // Whitening of both matrices agrees.
    const Eigen::SparseMatrix<double> sparse =
        baysor::detail::sparse_gene_spatial_cor(in.genes, in.confidence, baysor_test::as_graph(in.adj));
    expect_same_eigenpairs(baysor::detail::dense_whitening_with_centred(dense, 4, nullptr),
                           baysor::detail::ica_whitening_truncated(sparse, 4));
}

// ============================================================================
// cluster_molecules dispatcher
// ============================================================================

TEST(Clustering, DispatcherRoutesEveryMethodAndRejectsUnknownValues) {
    auto data = make_patch_data();
    auto run = [&](ClusterMethod method, int n_clusters, int graph_k = 15) {
        ClusteringOptions opts;
        opts.method = method;
        opts.n_clusters = n_clusters;
        opts.graph_k = graph_k;
        return baysor::cluster_molecules(data.pos, data.genes, data.confidence, opts, /*verbose=*/false);
    };

    // A method the graph dispatcher does not serve gives an empty result.
    auto none = run(ClusterMethod::None, 2);
    EXPECT_TRUE(none.assignment.empty());

    for (ClusterMethod method : {ClusterMethod::Louvain, ClusterMethod::Leiden}) {
        auto graph = run(method, 3, /*graph_k=*/4);
        ASSERT_EQ(graph.assignment.size(), static_cast<size_t>(data.n));
        assert_labels_in_range(graph.assignment, 1, 3);
        ASSERT_NE(graph.ncv_projected_model, nullptr);
    }
}

// ============================================================================
// Louvain / Leiden graph backend
// ============================================================================

TEST(Clustering, LouvainBackendLogsAnchorDiagnostics) {
    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);

    auto data = make_patch_data();
    baysor::ClusteringOptions options;
    options.method = ClusterMethod::Louvain;
    options.n_clusters = 3;
    options.graph_k = 4;
    options.n_dims = 20;
    options.basis_sample_size = 100000;

    auto result = baysor::cluster_molecules(
        data.pos, data.genes, data.confidence, options, /*verbose=*/true);

    ASSERT_EQ(result.assignment.size(), static_cast<size_t>(data.n));
    assert_labels_in_range(result.assignment, 1, 3);
    ASSERT_NE(result.ncv_projected_model, nullptr);
    EXPECT_TRUE(result.diffs.empty());

    EXPECT_NE(sink->data().find("Louvain clustering: using"), std::string::npos);
    EXPECT_NE(sink->data().find("Louvain clustering complete"), std::string::npos);
}

TEST(Clustering, LeidenBackendWithZeroGraphKWarnsAboutIsolatedAnchors) {
    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);

    auto data = make_patch_data();
    baysor::ClusteringOptions options;
    options.method = ClusterMethod::Leiden;
    options.n_clusters = 3;
    options.graph_k = 0;
    options.n_dims = 20;
    options.basis_sample_size = 100000;

    // graph_k = 0 makes build_knn_similarity_graph return an edgeless graph,
    // so every anchor is isolated and the backend logs its warning.
    auto result = baysor::cluster_molecules(
        data.pos, data.genes, data.confidence, options, /*verbose=*/true);

    ASSERT_EQ(result.assignment.size(), static_cast<size_t>(data.n));
    assert_labels_in_range(result.assignment, 1, 3);
    EXPECT_NE(sink->data().find("isolated anchors"), std::string::npos);
    EXPECT_NE(sink->data().find("Leiden clustering complete"), std::string::npos);
}

TEST(Clustering, GraphPartitionToTargetEdgeCases) {
    Eigen::MatrixXf vecs(2, 6);
    for (int i = 0; i < 6; ++i) {
        vecs(0, i) = static_cast<float>(i);
        vecs(1, i) = 1.0f;
    }
    const std::vector<double> confidence(6, 1.0);
    auto adj6 = chain_adj(6, [](int i) { return 1.0 + 0.2 * (i % 3); });

    // target_clusters <= 1: everything is a single cluster and the summary
    // records the seed resolution.
    baysor::GraphClusteringSummary summary_one;
    auto all_one = baysor::graph_partition_to_target(
        adj6, vecs, confidence, ClusterMethod::Louvain,
        /*target_clusters=*/1, /*resolution_seed=*/1.0, /*max_passes=*/100,
        &summary_one);
    EXPECT_EQ(all_one, (std::vector<int>(6, 1)));
    EXPECT_EQ(summary_one.micro_clusters, 1);
    EXPECT_EQ(summary_one.final_clusters, 1);
    EXPECT_DOUBLE_EQ(summary_one.chosen_resolution, 1.0);

    // No resolution reaches the micro target (12) on a six-node chain, but
    // several reach the final target of 2: second-choice fallback path.
    baysor::GraphClusteringSummary summary_two;
    auto two = baysor::graph_partition_to_target(
        adj6, vecs, confidence, ClusterMethod::Louvain,
        /*target_clusters=*/2, /*resolution_seed=*/1.0, /*max_passes=*/100,
        &summary_two);
    EXPECT_EQ(assert_labels_in_range(two, 1, 2), 2);
    EXPECT_EQ(summary_two.final_clusters, 2);
    EXPECT_GE(summary_two.micro_clusters, 2);

    // A single-node graph can never reach the requested count: the final
    // fallback keeps the attempt with the most communities (one).
    auto adj1 = AdjList::from_edge_list(nullptr, nullptr, nullptr, 0, 1);
    Eigen::MatrixXf vec1(2, 1);
    vec1 << 1.0f, 0.0f;
    const std::vector<double> conf1(1, 1.0);
    baysor::GraphClusteringSummary summary_solo;
    auto solo = baysor::graph_partition_to_target(
        adj1, vec1, conf1, ClusterMethod::Louvain,
        /*target_clusters=*/2, /*resolution_seed=*/1.0, /*max_passes=*/100,
        &summary_solo);
    EXPECT_EQ(solo, (std::vector<int>{1}));
    EXPECT_EQ(summary_solo.micro_clusters, 1);
    EXPECT_EQ(summary_solo.final_clusters, 1);

    // Empty graph short-circuits before any partitioning.
    auto empty_graph = AdjList::from_edge_list(nullptr, nullptr, nullptr, 0, 0);
    auto none = baysor::graph_partition_to_target(
        empty_graph, vecs, confidence, ClusterMethod::Louvain,
        /*target_clusters=*/3, /*resolution_seed=*/1.0, /*max_passes=*/100,
        nullptr);
    EXPECT_TRUE(none.empty());
}

// OD-10: the Louvain/Leiden aggregation builds each adjacency list in sorted
// neighbour order and gives the same graph for any input edge order.
TEST(Clustering, LouvainAggregationIsSortedAndOrderIndependent) {
    struct E { int s, d; double w; };
    const std::vector<E> edges = {
        {0, 1, 1.0}, {0, 2, 2.0}, {1, 3, 3.0}, {2, 3, 1.0},
        {3, 4, 2.0}, {4, 5, 4.0}, {0, 5, 5.0}, {2, 5, 1.0},
    };
    std::vector<E> reversed(edges.rbegin(), edges.rend());
    for (auto& e : reversed) std::swap(e.s, e.d);
    const std::vector<int> membership = {0, 0, 1, 1, 2, 2};

    auto build = [](const std::vector<E>& es) {
        std::vector<int> src, dst;
        std::vector<double> wt;
        for (const auto& e : es) {
            src.push_back(e.s);
            dst.push_back(e.d);
            wt.push_back(e.w);
        }
        return AdjList::from_edge_list(src.data(), dst.data(), wt.data(),
                                       static_cast<int>(src.size()), 6);
    };
    const auto a = baysor::detail::aggregate_louvain_graph(build(edges), membership, 3);
    const auto b = baysor::detail::aggregate_louvain_graph(build(reversed), membership, 3);

    EXPECT_EQ(a.indptr, b.indptr);
    EXPECT_EQ(a.indices, b.indices);
    EXPECT_EQ(a.weights, b.weights);

    const std::vector<int> expected_indices = {
        0, 1, 2,
        0, 1, 2,
        0, 1, 2,
    };
    const std::vector<double> expected_weights = {
        2.0, 5.0, 5.0,
        5.0, 2.0, 3.0,
        5.0, 3.0, 8.0,
    };
    EXPECT_EQ(a.indices, expected_indices);
    EXPECT_EQ(a.weights, expected_weights);
    for (int i = 0; i < a.n_molecules(); ++i) {
        const std::int64_t nc = a.neighbor_count(i);
        const std::int32_t* ids = a.neighbor_ids(i);
        for (std::int64_t j = 1; j < nc; ++j) {
            EXPECT_LT(ids[j - 1], ids[j]) << "node " << i << " entry " << j;
        }
    }
}

TEST(Clustering, LeidenPartitionSeparatesWeaklyConnectedCliques) {
    const int edge_src[] = {0, 1, 0, 3, 4, 3, 2};
    const int edge_dst[] = {1, 2, 2, 4, 5, 5, 3};
    const double edge_wt[] = {3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 0.05};
    auto adj = AdjList::from_edge_list(edge_src, edge_dst, edge_wt, 7, 6);

    auto membership = baysor::leiden_partition(adj, /*resolution=*/1.0, /*max_passes=*/100);

    ASSERT_EQ(membership.size(), 6u);
    EXPECT_EQ(membership[0], membership[1]);
    EXPECT_EQ(membership[1], membership[2]);
    EXPECT_EQ(membership[3], membership[4]);
    EXPECT_EQ(membership[4], membership[5]);
    EXPECT_NE(membership[2], membership[3]);
}

// ============================================================================
// CLI: a 3-gene dataset with the default --n-clusters (4) runs to completion
// on the hash-initialisation fallback.
// ============================================================================

TEST(IcaFallbackCli, ThreeGeneDatasetWithDefaultOptionsExitsZero) {
    baysor_test::TempDir tmp("bug2_cli_3gene");
    // 4 clumps x 30 molecules, exactly 3 genes (cycling), no prior column.
    std::ostringstream csv;
    csv << "x,y,gene\n";
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> jit(-2.0, 2.0);
    for (int idx = 0; idx < 120; ++idx) {
        const int c = idx / 30;
        csv << (10.0 + 20.0 * (c % 2) + jit(rng)) << "," << (10.0 + 20.0 * (c / 2) + jit(rng)) << ","
            << "Gene" << char('A' + idx % 3) << "\n";
    }
    const std::string csv_path = tmp.write("mols_3gene.csv", csv.str());
    const auto out = tmp.path / "seg";

    auto r = baysor_test::cli::run_cli(tmp, "run '" + csv_path + "' -m 10 -s 2.5 -o '" + out.string() + "'");
    EXPECT_EQ(r.exit_code, 0) << "--- stdout ---\n" << r.out << "\n--- stderr ---\n" << r.err;

    const std::string logs = r.out + r.err;
    EXPECT_NE(logs.find("Clustering molecules into 4 types"), std::string::npos) << logs;
    EXPECT_NE(logs.find("falling back to hash initialization"), std::string::npos) << logs;
    EXPECT_NE(logs.find("Segmentation complete"), std::string::npos) << logs;

    const auto seg_csv = out / "segmentation.csv";
    ASSERT_TRUE(std::filesystem::is_regular_file(seg_csv)) << seg_csv;
    EXPECT_GT(std::filesystem::file_size(seg_csv), 0u);
}
