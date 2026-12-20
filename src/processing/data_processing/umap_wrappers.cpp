#include "baysor/processing/data_processing/umap_wrappers.h"
#include "baysor/utils/thread_pool.h"

// Run the dependencies' parallel loops on the Baysor thread pool. The macros
// must precede the subpar/umappp includes.
#define SUBPAR_CUSTOM_PARALLELIZE_RANGE baysor::subpar_parallelize_range
#define SUBPAR_CUSTOM_PARALLELIZE_RANGE_NOTHROW baysor::subpar_parallelize_range
#define SUBPAR_CUSTOM_PARALLELIZE_SIMPLE baysor::subpar_parallelize_simple
#define SUBPAR_CUSTOM_PARALLELIZE_SIMPLE_NOTHROW baysor::subpar_parallelize_simple
#define UMAPPP_CUSTOM_PARALLEL baysor::umappp_parallel_range

#include "knncolle/knncolle.hpp"
#include "umappp/umappp.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace baysor {

// ============================================================================
// Shared UMAP setup
// ============================================================================

namespace {

using NeighborList = knncolle::NeighborList<int, double>;

/// The k-nearest-neighbour graph of every column of `data` (Vantage-point
/// tree, Euclidean), in column order.
NeighborList umap_neighbors(const Eigen::MatrixXd& data, int n_neighbors) {
    const int ndim_in = static_cast<int>(data.rows());
    const int nobs = static_cast<int>(data.cols());
    n_neighbors = std::min(n_neighbors, std::max(0, nobs - 1));

    knncolle::SimpleMatrix<int, int, double> mat(ndim_in, nobs, data.data());
    auto index = knncolle::VptreeBuilder<knncolle::EuclideanDistance>().build_unique(mat);

    NeighborList neighbors(static_cast<std::size_t>(nobs));
    run_parallel_chunks(0, nobs, 256, Scheduling::Dynamic,
        [&](std::int64_t b, std::int64_t e, int) {
        auto searcher = index->initialize();
        std::vector<int> out_idx;
        std::vector<double> out_dist;
        for (int i = static_cast<int>(b); i < static_cast<int>(e); ++i) {
            searcher->search(i, n_neighbors, &out_idx, &out_dist);
            neighbors[static_cast<std::size_t>(i)].reserve(out_idx.size());
            for (std::size_t j = 0; j < out_idx.size(); ++j) {
                neighbors[static_cast<std::size_t>(i)].push_back({out_idx[j], out_dist[j]});
            }
        }
    });
    return neighbors;
}

/// One UMAP run over a neighbour graph: random initialization in [-10, 10],
/// then umappp's optimization on the Baysor thread pool.
Eigen::MatrixXd run_umap(
    NeighborList neighbors,
    int ndim_out,
    int n_epochs,
    int seed,
    double spread,
    double min_dist
) {
    const int nobs = static_cast<int>(neighbors.size());
    if (nobs == 0) return Eigen::MatrixXd(ndim_out, 0);

    std::vector<double> emb_buf(static_cast<std::size_t>(ndim_out) * nobs);
    {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> ud(-10.0, 10.0);
        for (auto& v : emb_buf) v = ud(rng);
    }

    umappp::Options opt;
    opt.num_epochs = n_epochs;
    opt.seed = static_cast<uint64_t>(seed);
    opt.spread = spread;
    opt.min_dist = min_dist;
    opt.num_threads = thread_pool_size();
    // umappp's parallel layout optimizer spawns its own busy-waiting threads,
    // which are slower on a loaded host; the rest runs on the Baysor pool.
    opt.parallel_optimization = false;
    opt.initialize = umappp::InitializeMethod::NONE;  // use our pre-filled buffer

    auto status = umappp::initialize(std::move(neighbors), ndim_out, emb_buf.data(), opt);
    status.run();
    return Eigen::Map<Eigen::MatrixXd>(emb_buf.data(), ndim_out, nobs);
}

} // namespace

// ============================================================================
// umap_embed — from raw data matrix
// ============================================================================

std::vector<Eigen::MatrixXd> umap_embeddings(
    const Eigen::MatrixXd& data,
    const std::vector<int>& ndim_outs,
    int n_neighbors,
    int seed
) {
    std::vector<Eigen::MatrixXd> out;
    out.reserve(ndim_outs.size());
    if (ndim_outs.empty()) return out;
    if (data.cols() == 0 || data.rows() == 0) {
        for (int ndim_out : ndim_outs) out.emplace_back(ndim_out, 0);
        return out;
    }
    NeighborList neighbors = umap_neighbors(data, n_neighbors);
    for (std::size_t i = 0; i < ndim_outs.size(); ++i) {
        NeighborList current;
        if (i + 1 < ndim_outs.size()) current = neighbors;  // copy before the run moves it
        else current = std::move(neighbors);
        out.push_back(run_umap(std::move(current), ndim_outs[i], 200, seed, 2.0, 0.1));
    }
    return out;
}

Eigen::MatrixXd umap_embed(
    const Eigen::MatrixXd& data,
    int ndim_out,
    int n_neighbors,
    int seed
) {
    const int nobs = static_cast<int>(data.cols());
    if (nobs == 0 || data.rows() == 0) return Eigen::MatrixXd(ndim_out, 0);
    return run_umap(umap_neighbors(data, n_neighbors), ndim_out, 200, seed, 2.0, 0.1);
}

// ============================================================================
// umap_embed_precomputed — from symmetric distance matrix
// ============================================================================

Eigen::MatrixXd umap_embed_precomputed(
    const Eigen::MatrixXd& dist_mat,
    int ndim_out,
    int n_neighbors,
    int n_epochs,
    int seed
) {
    int n = static_cast<int>(dist_mat.rows());
    if (n == 0) return Eigen::MatrixXd(ndim_out, 0);
    n_neighbors = std::min(n_neighbors, n - 1);

    // Extract k-nearest neighbors per row from the distance matrix.
    NeighborList neighbors(static_cast<std::size_t>(n));
    std::vector<int> order(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        std::iota(order.begin(), order.end(), 0);
        // Partial sort to find the k smallest distances (excluding self).
        std::nth_element(order.begin(), order.begin() + n_neighbors, order.end(),
            [&](int a, int b) {
                return dist_mat(i, a) < dist_mat(i, b);
            });
        neighbors[static_cast<std::size_t>(i)].reserve(n_neighbors);
        for (int j = 0; j < n_neighbors; ++j) {
            int nb = order[j];
            if (nb == i) {
                // Include the next closest instead — keep exactly n_neighbors.
                nb = order[n_neighbors]; // one past the partition boundary
            }
            neighbors[static_cast<std::size_t>(i)].push_back({nb, dist_mat(i, nb)});
        }
        // Sort by distance ascending (expected by umappp).
        std::sort(neighbors[static_cast<std::size_t>(i)].begin(),
                  neighbors[static_cast<std::size_t>(i)].end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });
    }
    return run_umap(std::move(neighbors), ndim_out, n_epochs, seed, 1.0, 0.1);
}

} // namespace baysor
