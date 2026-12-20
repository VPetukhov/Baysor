#pragma once

#include "baysor/processing/models/molecule_index.h"

#include <Eigen/Dense>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace baysor {

/// Parallel KNN query: for each column of query_points, find k nearest neighbors in tree_points.
/// Row i of the result lives at [i*k, (i+1)*k) of `indices` / `distances`, ordered
/// by (distance, index).
///
/// The neighbour indices are molecule IDs, so their element type is IdxT (see
/// molecule_index.h): the KD-tree and the result arrays hold one index per
/// query row times k. `k` itself stays a 32-bit neighbour count.
template<class IdxT = NarrowMoleculeIndex>
struct KnnResult {
    std::vector<IdxT> indices;      // n * k
    std::vector<double> distances;  // n * k, Euclidean distances
    std::int64_t n = 0;             // query rows (0 for an empty tree or query, or k <= 0)
    int k = 0;                      // neighbors per row, clamped to the number of tree points

    const IdxT* idx_row(std::int64_t i) const {
        return indices.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(k);
    }
    const double* dist_row(std::int64_t i) const {
        return distances.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(k);
    }
};

template<class IdxT = NarrowMoleculeIndex>
KnnResult<IdxT> knn_parallel(
    const Eigen::MatrixXd& tree_points,
    const Eigen::MatrixXd& query_points,
    int k
);

/// Distance from each point to its kth (0-based) neighbor among `points`
/// itself (the point is neighbor 0), as in knn_parallel(points, points, k),
/// but computed in blocks without the n x k result. k is clamped to
/// the number of points, kth to k - 1; returns {} for no points or k <= 0.
/// The index type only sizes the KD-tree's own index array.
template<class IdxT = NarrowMoleculeIndex>
std::vector<double> knn_kth_distances(
    const Eigen::MatrixXd& points,
    int k,
    int kth
);

/// The k nearest-neighbour distances of every column of `query_points`
/// against `tree_points`, as knn_parallel(tree_points, query_points, k)'s
/// distance rows (ordered by (distance, index)), but computed in blocks of
/// knn_block_size<IdxT>(k) queries without the n_query x k table.
/// `row_fn(i, distances, k_used)` is called once per query, in parallel and in
/// no particular order (k_used = k clamped to the number of tree points).
template<class IdxT = NarrowMoleculeIndex>
void knn_distance_rows(const Eigen::MatrixXd& tree_points, const Eigen::MatrixXd& query_points,
                       int k, const std::function<void(std::int64_t, const double*, int)>& row_fn);

/// Appends the (lo, hi) pairs of every point with its k - 1 nearest
/// neighbours (entry 0 of each row is the point itself) to `edges`, without
/// building the n x k neighbour table. Queries run in blocks of
/// knn_block_size<IdxT>(k) with the same tree, tie rule and sort as
/// knn_parallel(points, points, k); the pairs are appended in query
/// order within a block, so callers that need the canonical edge list sort it.
template<class IdxT = NarrowMoleculeIndex>
void knn_append_edge_pairs(const Eigen::MatrixXd& points, int k,
                           std::vector<std::pair<IdxT, IdxT>>& edges);


/// Runs `callback(block_start, block_n, k_used, indices, distances)` for blocks
/// of queries against the KD-tree over `points`, ordered by (distance, index).
/// `query_ids == nullptr`: the queries are the columns of `queries`;
/// otherwise query i is `points.col((*query_ids)[i])`. `indices` and
/// `distances` hold `block_n * k_used` entries (row i at i * k_used). The
/// heap result set is used for k >= 33.
template<class IdxT = NarrowMoleculeIndex>
void knn_blocks(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& queries,
    const std::vector<IdxT>* query_ids,
    int k,
    bool sort_ties,
    int block_size,
    const std::function<void(std::int64_t, int, int, const std::vector<IdxT>&,
                             const std::vector<double>&)>& callback);

/// Queries per k-NN block, bounding the block's neighbor indices and
/// distances to about 32 MiB so that memory does not grow with k.
template<class IdxT = NarrowMoleculeIndex>
int knn_block_size(int k);

/// Orders a k-NN row that is sorted by distance (as nanoflann returns it) by
/// (distance, index): only the indices inside runs of equal distances move.
template<class IdxT>
void sort_tied_runs_by_index(IdxT* indices, const double* distances, int k);

extern template struct KnnResult<NarrowMoleculeIndex>;
extern template struct KnnResult<WideMoleculeIndex>;
extern template KnnResult<NarrowMoleculeIndex> knn_parallel<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int);
extern template KnnResult<WideMoleculeIndex> knn_parallel<WideMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int);
extern template std::vector<double> knn_kth_distances<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, int, int);
extern template std::vector<double> knn_kth_distances<WideMoleculeIndex>(
    const Eigen::MatrixXd&, int, int);
extern template void knn_append_edge_pairs<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, int, std::vector<std::pair<NarrowMoleculeIndex, NarrowMoleculeIndex>>&);
extern template void knn_append_edge_pairs<WideMoleculeIndex>(
    const Eigen::MatrixXd&, int, std::vector<std::pair<WideMoleculeIndex, WideMoleculeIndex>>&);
extern template void knn_distance_rows<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int,
    const std::function<void(std::int64_t, const double*, int)>&);
extern template void knn_distance_rows<WideMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int,
    const std::function<void(std::int64_t, const double*, int)>&);
extern template int knn_block_size<NarrowMoleculeIndex>(int);
extern template int knn_block_size<WideMoleculeIndex>(int);
extern template void sort_tied_runs_by_index<NarrowMoleculeIndex>(
    NarrowMoleculeIndex*, const double*, int);
extern template void sort_tied_runs_by_index<WideMoleculeIndex>(
    WideMoleculeIndex*, const double*, int);
extern template void knn_blocks<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, const std::vector<NarrowMoleculeIndex>*,
    int, bool, int,
    const std::function<void(std::int64_t, int, int, const std::vector<NarrowMoleculeIndex>&,
                             const std::vector<double>&)>&);
extern template void knn_blocks<WideMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, const std::vector<WideMoleculeIndex>*,
    int, bool, int,
    const std::function<void(std::int64_t, int, int, const std::vector<WideMoleculeIndex>&,
                             const std::vector<double>&)>&);

/// A k-NN index over a fixed point set, for repeated queries: the NCV
/// interpolation queries every block of a chunk's molecules against the same
/// anchors, and a `knn_parallel` call per block rebuilt that tree each time.
/// The tree is built once (the anchors are small: thousands, not molecules),
/// and `knn()` gives the same rows as `knn_parallel(points, queries, k)`.
class KnnIndex {
public:
    /// `points` is dims x n; it is copied, so the caller may release it.
    explicit KnnIndex(const Eigen::MatrixXd& points);
    ~KnnIndex();
    KnnIndex(const KnnIndex&) = delete;
    KnnIndex& operator=(const KnnIndex&) = delete;

    std::int64_t size() const;
    /// The k nearest points of every column of `query_points`, ordered by
    /// (distance, index) like knn_parallel(...).
    KnnResult<NarrowMoleculeIndex> knn(const Eigen::MatrixXd& query_points, int k) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace baysor
