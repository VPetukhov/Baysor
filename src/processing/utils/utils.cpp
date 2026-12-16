#include "baysor/processing/utils/utils.h"
#include "baysor/processing/utils/kdtree.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"
#include <third_party/nanoflann.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

namespace baysor {

// ============================================================================
// knn_parallel (nanoflann-based)
// ============================================================================

template<class IdxT>
int knn_block_size(int k) {
    constexpr std::size_t budget_bytes = std::size_t(32) << 20;
    constexpr std::size_t min_block = 2048;  // keeps the 256-query parallel chunks fed
    constexpr std::size_t max_block = 32768;
    const std::size_t per_query = static_cast<std::size_t>(std::max(k, 1)) *
                                  (sizeof(IdxT) + sizeof(double));
    return static_cast<int>(std::clamp(budget_bytes / per_query, min_block, max_block));
}

template<class IdxT>
void sort_tied_runs_by_index(IdxT* indices, const double* distances, int k) {
    for (int begin = 0, end; begin < k; begin = end) {
        for (end = begin + 1; end < k && distances[end] == distances[begin]; ++end) {}
        if (end - begin > 1) std::sort(indices + begin, indices + end);
    }
}

namespace {

/// The k nearest tree points of `point` into `indices` / `distances`, by
/// distance (nanoflann's order); with `sort_ties` ordered by (distance, index).
/// Euclidean distances.
template<class IdxT>
void query_row(const KDTree<IdxT>& tree, const double* point, int k, bool sort_ties,
               IdxT* indices, double* distances) {
    nanoflann::KNNResultSet<double, IdxT> result_set(k);
    result_set.init(indices, distances);
    tree.findNeighbors(result_set, point, nanoflann::SearchParameters(/*eps=*/0.0f, sort_ties));
    if (sort_ties) sort_tied_runs_by_index(indices, distances, k);
    // nanoflann returns squared distances
    for (int j = 0; j < k; ++j) distances[j] = std::sqrt(distances[j]);
}

template<class IdxT>
KDTree<IdxT> make_tree(const EigenColMajorAdaptor& adaptor) {
    return KDTree<IdxT>(static_cast<int>(adaptor.mat.rows()), adaptor,
                        nanoflann::KDTreeSingleIndexAdaptorParams(/* max_leaf = */ 10));
}

/// The rows of every column of `queries` against `tree` (`n_tree` points),
/// ordered by (distance, index).
template<class IdxT>
KnnResult<IdxT> knn_rows(const KDTree<IdxT>& tree, std::int64_t n_tree,
                         const Eigen::MatrixXd& queries, int k) {
    const std::int64_t n_query = static_cast<std::int64_t>(queries.cols());
    KnnResult<IdxT> result;
    result.n = n_query;
    result.k = static_cast<int>(std::min<std::int64_t>(k, n_tree));
    const std::size_t result_size = checked_mul(
        static_cast<std::size_t>(n_query), static_cast<std::size_t>(result.k), "KNN result");
    result.indices.resize(result_size);
    result.distances.resize(result_size);
    parallel_for(0, n_query, 256, [&](std::int64_t i) {
        const std::size_t offset = static_cast<std::size_t>(i) * static_cast<std::size_t>(result.k);
        query_row(tree, queries.col(i).data(), result.k, /*sort_ties=*/true,
                  result.indices.data() + offset, result.distances.data() + offset);
    });
    return result;
}

/// Runs `row_fn(i, indices, distances)` for every column of `queries` against
/// the tree over `points`, in blocks of knn_block_size<IdxT>(k) queries: one
/// tree and one checked scratch buffer of one block. Rows as query_row gives
/// them. k is clamped to the number of tree points; nothing runs for an empty
/// cloud or an empty query set.
template<class IdxT, class RowFn>
void knn_blocks(const Eigen::MatrixXd& points, const Eigen::MatrixXd& queries, int k,
                bool sort_ties, RowFn&& row_fn) {
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    const std::int64_t n_query = static_cast<std::int64_t>(queries.cols());
    if (n == 0 || n_query == 0 || k <= 0) return;
    k = static_cast<int>(std::min<std::int64_t>(k, n));

    EigenColMajorAdaptor adaptor(points);
    const KDTree<IdxT> tree = make_tree<IdxT>(adaptor);

    const int block = static_cast<int>(std::min<std::int64_t>(knn_block_size<IdxT>(k), n_query));
    const std::size_t scratch_size = checked_mul(
        static_cast<std::size_t>(block), static_cast<std::size_t>(k), "KNN scratch");
    std::vector<IdxT> scratch_indices(scratch_size);
    std::vector<double> scratch_distances(scratch_size);

    for (std::int64_t block_begin = 0; block_begin < n_query; block_begin += block) {
        parallel_for(block_begin, std::min(block_begin + block, n_query), 256, [&](std::int64_t i) {
            const std::size_t offset = static_cast<std::size_t>(i - block_begin) * k;
            query_row(tree, queries.col(i).data(), k, sort_ties, scratch_indices.data() + offset,
                      scratch_distances.data() + offset);
            row_fn(i, scratch_indices.data() + offset, scratch_distances.data() + offset);
        });
    }
}

} // namespace

template<class IdxT>
KnnResult<IdxT> knn_parallel(
    const Eigen::MatrixXd& tree_points,
    const Eigen::MatrixXd& query_points,
    int k
) {
    if (tree_points.cols() == 0 || query_points.cols() == 0 || k <= 0) return {};
    EigenColMajorAdaptor adaptor(tree_points);
    return knn_rows(make_tree<IdxT>(adaptor), tree_points.cols(), query_points, k);
}

template<class IdxT>
std::vector<double> knn_kth_distances(
    const Eigen::MatrixXd& points,
    int k,
    int kth
) {
    if (points.cols() == 0 || k <= 0) return {};
    kth = std::min(kth, static_cast<int>(std::min<std::int64_t>(k, points.cols())) - 1);

    std::vector<double> out(static_cast<std::size_t>(points.cols()));
    // The kth distance does not depend on the order of tied neighbors.
    knn_blocks<IdxT>(points, points, k, /*sort_ties=*/false,
                     [&](std::int64_t i, const IdxT*, const double* distances) {
        out[static_cast<std::size_t>(i)] = distances[kth];
    });
    return out;
}

template<class IdxT>
void knn_distance_rows(
    const Eigen::MatrixXd& tree_points,
    const Eigen::MatrixXd& query_points,
    int k,
    const std::function<void(std::int64_t, const double*, int)>& row_fn
) {
    const int k_used = static_cast<int>(std::min<std::int64_t>(k, tree_points.cols()));
    knn_blocks<IdxT>(tree_points, query_points, k, /*sort_ties=*/true,
                     [&](std::int64_t i, const IdxT*, const double* distances) {
        row_fn(i, distances, k_used);
    });
}

// The (lo, hi) pairs of every point with its k - 1 nearest neighbours, without
// the n x k neighbour table. The tree, the per-block scratch, the tie rule and
// the sort are those of knn_parallel.
template<class IdxT>
void knn_append_edge_pairs(const Eigen::MatrixXd& points, int k,
                           std::vector<std::pair<IdxT, IdxT>>& edges) {
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    if (n == 0 || k <= 0) return;
    k = static_cast<int>(std::min<std::int64_t>(k, n));

    // Every point contributes k - 1 pairs: the slots are reserved before the
    // parallel queries, so the pairs are emitted in parallel and keep the
    // query order within a block.
    const std::size_t base = edges.size();
    const std::size_t per_row = static_cast<std::size_t>(k - 1);
    edges.resize(base + static_cast<std::size_t>(n) * per_row);

    knn_blocks<IdxT>(points, points, k, /*sort_ties=*/true, [&](std::int64_t i, const IdxT* indices, const double*) {
        std::pair<IdxT, IdxT>* row = edges.data() + base + static_cast<std::size_t>(i) * per_row;
        for (int j = 1; j < k; ++j) {
            const IdxT nb = indices[j];
            row[j - 1] = {std::min(static_cast<IdxT>(i), nb), std::max(static_cast<IdxT>(i), nb)};
        }
    });
}

// ============================================================================
// KnnIndex (a reusable tree over a fixed point set)
// ============================================================================

struct KnnIndex::Impl {
    Eigen::MatrixXd points;  ///< owned: the tree's adaptor points into it
    EigenColMajorAdaptor adaptor;
    std::unique_ptr<KDTree<NarrowMoleculeIndex>> tree;

    explicit Impl(const Eigen::MatrixXd& p)
        : points(p), adaptor(points),
          tree(std::make_unique<KDTree<NarrowMoleculeIndex>>(
              static_cast<int>(points.rows()), adaptor,
              nanoflann::KDTreeSingleIndexAdaptorParams(/* max_leaf = */ 10))) {}
};

KnnIndex::KnnIndex(const Eigen::MatrixXd& points)
    : impl_(std::make_unique<Impl>(points)) {}

KnnIndex::~KnnIndex() = default;

std::int64_t KnnIndex::size() const { return impl_->points.cols(); }

KnnResult<NarrowMoleculeIndex> KnnIndex::knn(const Eigen::MatrixXd& query_points, int k) const {
    if (impl_->points.cols() == 0 || query_points.cols() == 0 || k <= 0) return {};
    return knn_rows(*impl_->tree, impl_->points.cols(), query_points, k);
}

template struct KnnResult<NarrowMoleculeIndex>;
template struct KnnResult<WideMoleculeIndex>;
template KnnResult<NarrowMoleculeIndex> knn_parallel<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int);
template KnnResult<WideMoleculeIndex> knn_parallel<WideMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int);
template std::vector<double> knn_kth_distances<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, int, int);
template std::vector<double> knn_kth_distances<WideMoleculeIndex>(
    const Eigen::MatrixXd&, int, int);
template void knn_append_edge_pairs<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, int, std::vector<std::pair<NarrowMoleculeIndex, NarrowMoleculeIndex>>&);
template void knn_append_edge_pairs<WideMoleculeIndex>(
    const Eigen::MatrixXd&, int, std::vector<std::pair<WideMoleculeIndex, WideMoleculeIndex>>&);
template void knn_distance_rows<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int,
    const std::function<void(std::int64_t, const double*, int)>&);
template void knn_distance_rows<WideMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int,
    const std::function<void(std::int64_t, const double*, int)>&);
template int knn_block_size<NarrowMoleculeIndex>(int);
template int knn_block_size<WideMoleculeIndex>(int);
template void sort_tied_runs_by_index<NarrowMoleculeIndex>(
    NarrowMoleculeIndex*, const double*, int);
template void sort_tied_runs_by_index<WideMoleculeIndex>(
    WideMoleculeIndex*, const double*, int);

} // namespace baysor
