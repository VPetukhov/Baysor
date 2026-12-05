#include "baysor/processing/utils/utils.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"
#include <third_party/nanoflann.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace baysor {

// ============================================================================
// count_array_sparse
// ============================================================================

Eigen::SparseVector<float> count_array_sparse(
    const int* values, int n, int total,
    const double* weights,
    bool normalize
) {
    if (n == 0) return Eigen::SparseVector<float>(total);

    // Sort indices by gene ID
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) {
        return values[a] < values[b];
    });

    // Accumulate counts grouped by gene ID
    std::vector<int> indices;
    std::vector<float> counts;
    constexpr double min_val = 1e-5;

    int last_id = values[perm[0]];
    double cnt = 0.0;
    int id = 0;

    for (int pi = 0; pi < n; ++pi) {
        int i = perm[pi];
        id = values[i];
        if (id != last_id) {
            if (cnt > min_val) {
                counts.push_back(static_cast<float>(cnt));
                indices.push_back(last_id - 1); // 1-based gene IDs -> 0-based sparse index
            }
            cnt = 0.0;
            last_id = id;
        }
        cnt += weights ? weights[i] : 1.0;
    }
    if (cnt > min_val) {
        counts.push_back(static_cast<float>(cnt));
        indices.push_back(id - 1); // 1-based -> 0-based
    }

    if (normalize && !counts.empty()) {
        float s = 0.0f;
        for (float c : counts) s += c;
        if (s > 0.0f) {
            for (float& c : counts) c /= s;
        }
    }

    // Build SparseVector
    Eigen::SparseVector<float> sv(total);
    sv.reserve(static_cast<int>(indices.size()));
    for (size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= 0 && indices[i] < total) {
            sv.insert(indices[i]) = counts[i];
        }
    }
    return sv;
}

// ============================================================================
// knn_parallel (nanoflann-based)
// ============================================================================

// Adaptor for dims x N Eigen matrix (columns = points)
struct EigenColMajorAdaptor {
    const Eigen::MatrixXd& mat;
    EigenColMajorAdaptor(const Eigen::MatrixXd& m) : mat(m) {}

    inline size_t kdtree_get_point_count() const { return static_cast<size_t>(mat.cols()); }

    inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
        return mat(static_cast<Eigen::Index>(dim), static_cast<Eigen::Index>(idx));
    }

    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

/// nanoflann KD-tree with the molecule-ID type as its index type: the tree
/// stores one index per point, so a >2^31-point cloud needs a 64-bit index.
/// The distance adaptor takes the same index type: its default is uint32_t,
/// which would compute distances against the wrong point above 2^32 points.
template<class IdxT>
using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, EigenColMajorAdaptor, double, IdxT>,
    EigenColMajorAdaptor,
    -1,   // dynamic dimensionality
    IdxT  // index type
>;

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

template<class IdxT>
KnnResult<IdxT> knn_parallel(
    const Eigen::MatrixXd& tree_points,
    const Eigen::MatrixXd& query_points,
    int k,
    bool sorted
) {
    const int n_dims = static_cast<int>(tree_points.rows());
    const std::int64_t n_tree = static_cast<std::int64_t>(tree_points.cols());
    const std::int64_t n_query = static_cast<std::int64_t>(query_points.cols());

    if (n_tree == 0 || n_query == 0 || k <= 0) {
        return {};
    }

    // Clamp k to available points
    k = static_cast<int>(std::min<std::int64_t>(k, n_tree));

    KnnResult<IdxT> result;
    result.n = n_query;
    result.k = k;
    const std::size_t result_size = checked_mul(
        static_cast<std::size_t>(n_query), static_cast<std::size_t>(k), "KNN result");
    result.indices.resize(result_size);
    result.distances.resize(result_size);

    // Build KD-tree
    EigenColMajorAdaptor adaptor(tree_points);
    KDTree<IdxT> tree(n_dims, adaptor,
                      nanoflann::KDTreeSingleIndexAdaptorParams(/* max_leaf = */ 10));

    parallel_for(0, n_query, 256, [&](std::int64_t i) {
        IdxT* row_indices = result.indices.data() + static_cast<std::size_t>(i) * k;
        double* row_distances = result.distances.data() + static_cast<std::size_t>(i) * k;

        nanoflann::KNNResultSet<double, IdxT> resultSet(k);
        resultSet.init(row_indices, row_distances);
        tree.findNeighbors(
            resultSet,
            query_points.col(i).data(),
            nanoflann::SearchParameters(/*eps=*/0.0f, /*sorted=*/sorted)
        );

        // Keep sorted=true deterministic even when the backend does not define
        // a stable tie order for equal-distance neighbors.
        if (sorted) {
            sort_tied_runs_by_index(row_indices, row_distances, k);
        }

        // nanoflann returns squared distances; convert to actual distances.
        for (int j = 0; j < k; ++j) {
            row_distances[j] = std::sqrt(row_distances[j]);
        }
    });

    return result;
}

template<class IdxT>
std::vector<double> knn_kth_distances(
    const Eigen::MatrixXd& points,
    int k,
    int kth
) {
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    if (n == 0 || k <= 0) {
        return {};
    }
    k = static_cast<int>(std::min<std::int64_t>(k, n));
    kth = std::min(kth, k - 1);

    EigenColMajorAdaptor adaptor(points);
    KDTree<IdxT> tree(static_cast<int>(points.rows()), adaptor,
                      nanoflann::KDTreeSingleIndexAdaptorParams(/* max_leaf = */ 10));

    const int block = static_cast<int>(std::min<std::int64_t>(knn_block_size<IdxT>(k), n));
    const std::size_t scratch_size = checked_mul(
        static_cast<std::size_t>(block), static_cast<std::size_t>(k), "KNN scratch");
    std::vector<IdxT> scratch_indices(scratch_size);
    std::vector<double> scratch_distances(scratch_size);
    std::vector<double> out(static_cast<std::size_t>(n));

    for (std::int64_t block_begin = 0; block_begin < n; block_begin += block) {
        parallel_for(block_begin, std::min(block_begin + block, n), 256, [&](std::int64_t i) {
            const std::size_t offset = static_cast<std::size_t>(i - block_begin) * k;
            nanoflann::KNNResultSet<double, IdxT> resultSet(k);
            resultSet.init(scratch_indices.data() + offset, scratch_distances.data() + offset);
            tree.findNeighbors(
                resultSet,
                points.col(i).data(),
                nanoflann::SearchParameters(/*eps=*/0.0f, /*sorted=*/true)
            );
            // The kth distance does not depend on the order of tied neighbors.
            out[static_cast<std::size_t>(i)] = std::sqrt(scratch_distances[offset + kth]);
        });
    }

    return out;
}

// Item 10 of the memory plan (step 4): the (lo, hi) pairs of every point with
// its k - 1 nearest neighbours, without the n x k neighbour table. The tree,
// the per-block scratch, the tie rule and the sort are those of knn_parallel;
// only the loop that turns a block's rows into pairs is serial, and the pairs
// are sorted by the caller anyway.
template<class IdxT>
void knn_append_edge_pairs(const Eigen::MatrixXd& points, int k,
                           std::vector<std::pair<IdxT, IdxT>>& edges) {
    const std::int64_t n = static_cast<std::int64_t>(points.cols());
    if (n == 0 || k <= 0) return;
    k = static_cast<int>(std::min<std::int64_t>(k, n));

    EigenColMajorAdaptor adaptor(points);
    KDTree<IdxT> tree(static_cast<int>(points.rows()), adaptor,
                      nanoflann::KDTreeSingleIndexAdaptorParams(/* max_leaf = */ 10));

    const int block = static_cast<int>(std::min<std::int64_t>(knn_block_size<IdxT>(k), n));
    const std::size_t scratch_size = checked_mul(
        static_cast<std::size_t>(block), static_cast<std::size_t>(k), "KNN scratch");
    std::vector<IdxT> scratch_indices(scratch_size);
    std::vector<double> scratch_distances(scratch_size);

    for (std::int64_t block_begin = 0; block_begin < n; block_begin += block) {
        const std::int64_t block_end = std::min<std::int64_t>(block_begin + block, n);
        parallel_for(block_begin, block_end, 256, [&](std::int64_t i) {
            const std::size_t offset = static_cast<std::size_t>(i - block_begin) * k;
            nanoflann::KNNResultSet<double, IdxT> resultSet(k);
            resultSet.init(scratch_indices.data() + offset, scratch_distances.data() + offset);
            tree.findNeighbors(
                resultSet,
                points.col(i).data(),
                nanoflann::SearchParameters(/*eps=*/0.0f, /*sorted=*/true)
            );
            sort_tied_runs_by_index(scratch_indices.data() + offset,
                                    scratch_distances.data() + offset, k);
        });
        for (std::int64_t i = block_begin; i < block_end; ++i) {
            const IdxT* row = scratch_indices.data() +
                              static_cast<std::size_t>(i - block_begin) * static_cast<std::size_t>(k);
            for (int j = 1; j < k; ++j) {
                const IdxT nb = row[j];
                edges.emplace_back(std::min(static_cast<IdxT>(i), nb),
                                   std::max(static_cast<IdxT>(i), nb));
            }
        }
    }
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
    const std::int64_t n_query = static_cast<std::int64_t>(query_points.cols());
    KnnResult<NarrowMoleculeIndex> result;
    if (impl_->points.cols() == 0 || n_query == 0 || k <= 0) return result;
    k = static_cast<int>(std::min<std::int64_t>(k, impl_->points.cols()));
    result.n = n_query;
    result.k = k;
    result.indices.resize(static_cast<std::size_t>(n_query) * static_cast<std::size_t>(k));
    result.distances.resize(static_cast<std::size_t>(n_query) * static_cast<std::size_t>(k));

    const KDTree<NarrowMoleculeIndex>* tree = impl_->tree.get();
    parallel_for(0, n_query, 256, [&](std::int64_t i) {
        NarrowMoleculeIndex* row_indices =
            result.indices.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(k);
        double* row_distances =
            result.distances.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(k);
        nanoflann::KNNResultSet<double, NarrowMoleculeIndex> resultSet(k);
        resultSet.init(row_indices, row_distances);
        tree->findNeighbors(resultSet, query_points.col(i).data(),
                            nanoflann::SearchParameters(/*eps=*/0.0f, /*sorted=*/true));
        sort_tied_runs_by_index(row_indices, row_distances, k);
        for (int j = 0; j < k; ++j) row_distances[j] = std::sqrt(row_distances[j]);
    });
    return result;
}

template struct KnnResult<NarrowMoleculeIndex>;
template struct KnnResult<WideMoleculeIndex>;
template KnnResult<NarrowMoleculeIndex> knn_parallel<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int, bool);
template KnnResult<WideMoleculeIndex> knn_parallel<WideMoleculeIndex>(
    const Eigen::MatrixXd&, const Eigen::MatrixXd&, int, bool);
template std::vector<double> knn_kth_distances<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, int, int);
template std::vector<double> knn_kth_distances<WideMoleculeIndex>(
    const Eigen::MatrixXd&, int, int);
template void knn_append_edge_pairs<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, int, std::vector<std::pair<NarrowMoleculeIndex, NarrowMoleculeIndex>>&);
template void knn_append_edge_pairs<WideMoleculeIndex>(
    const Eigen::MatrixXd&, int, std::vector<std::pair<WideMoleculeIndex, WideMoleculeIndex>>&);
template int knn_block_size<NarrowMoleculeIndex>(int);
template int knn_block_size<WideMoleculeIndex>(int);
template void sort_tied_runs_by_index<NarrowMoleculeIndex>(
    NarrowMoleculeIndex*, const double*, int);
template void sort_tied_runs_by_index<WideMoleculeIndex>(
    WideMoleculeIndex*, const double*, int);

} // namespace baysor
