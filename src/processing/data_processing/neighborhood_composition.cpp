#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/heap_knn_result_set.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/thread_pool.h"

#include <third_party/nanoflann.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <random>

namespace baysor {

namespace {

struct EigenColMajorAdaptor {
    const Eigen::MatrixXd& mat;
    explicit EigenColMajorAdaptor(const Eigen::MatrixXd& m) : mat(m) {}

    inline size_t kdtree_get_point_count() const { return static_cast<size_t>(mat.cols()); }

    inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
        return mat(static_cast<Eigen::Index>(dim), static_cast<Eigen::Index>(idx));
    }

    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

/// The molecules a neighbourhood pass queries. `explicit_ids == nullptr`
/// means "all molecules in index order", which is *not* materialised: a whole
/// slide would need 4-8 bytes per molecule for a list that is just 0..n-1.
template<class IndexT>
struct QueryIds {
    const std::vector<IndexT>* explicit_ids = nullptr;
    std::int64_t n = 0;

    IndexT at(std::int64_t i) const {
        return explicit_ids != nullptr
                   ? (*explicit_ids)[static_cast<std::size_t>(i)]
                   : static_cast<IndexT>(i);
    }
};

/// The typed query list of a pass: the (small) basis/anchor list when given,
/// otherwise the implicit all-molecules list. `basis` must outlive the view.
template<class IndexT>
QueryIds<IndexT> make_query_view(const std::vector<std::int64_t>* query_ids,
                                 std::vector<IndexT>& basis,
                                 std::int64_t n_total) {
    if (query_ids == nullptr) return {nullptr, n_total};
    basis.resize(query_ids->size());
    if (basis.empty()) return {&basis, 0};   // an explicit empty list stays empty
    for (std::size_t i = 0; i < query_ids->size(); ++i) {
        basis[i] = static_cast<IndexT>((*query_ids)[i]);
    }
    return {&basis, static_cast<std::int64_t>(basis.size())};
}

/// nanoflann KD-tree over all molecules; IndexT follows the run's molecule-ID
/// type so that a slide above 2^31 molecules can be indexed.
template<class IndexT>
using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, EigenColMajorAdaptor, double, IndexT>,
    EigenColMajorAdaptor,
    -1,
    IndexT
>;

template<class IndexT>
class KnnBlockSearcher {
public:
    explicit KnnBlockSearcher(const Eigen::MatrixXd& tree_points)
        : n_dims_(static_cast<int>(tree_points.rows()))
        , n_tree_(static_cast<std::int64_t>(tree_points.cols()))
        , adaptor_(tree_points)
        , tree_(n_dims_, adaptor_, nanoflann::KDTreeSingleIndexAdaptorParams(/* max_leaf = */ 10)) {}

    template<class Callback>
    void for_each_index_block(
        const Eigen::MatrixXd& query_points,
        const QueryIds<IndexT>& query_ids,
        int k,
        int block_size,
        Callback&& callback
    ) const {
        const std::int64_t n_query = query_ids.n;
        if (n_tree_ == 0 || n_query == 0 || k <= 0) return;

        k = static_cast<int>(std::min<std::int64_t>(k, n_tree_));
        for (std::int64_t block_start = 0; block_start < n_query; block_start += block_size) {
            const int block_n = static_cast<int>(
                std::min<std::int64_t>(block_size, n_query - block_start));
            std::vector<IndexT> indices(static_cast<size_t>(block_n) * static_cast<size_t>(k));
            std::vector<double> distances(static_cast<size_t>(block_n) * static_cast<size_t>(k));

            parallel_for(0, block_n, 256, [&](int local_i) {
                search_one(
                    query_points.col(query_ids.at(block_start + local_i)).data(), k,
                    indices.data() + static_cast<size_t>(local_i) * static_cast<size_t>(k),
                    distances.data() + static_cast<size_t>(local_i) * static_cast<size_t>(k)
                );
            });

            callback(block_start, block_n, k, indices, distances);
        }
    }

private:
    // From this k on, the heap result set is cheaper than KNNResultSet's
    // insertion shift; both return the same neighbours.
    static constexpr int heap_min_k = 33;

    // k nearest tree points of one query: indices and Euclidean distances,
    // ordered by (distance, index).
    void search_one(const double* query, int k, IndexT* idx_ptr, double* dist_ptr) const {
        const nanoflann::SearchParameters params(/* eps = */ 0.0f, /* sorted = */ true);
        if (k >= heap_min_k) {
            thread_local std::vector<HeapKnnEntry<IndexT>> heap_buf;
            if (heap_buf.size() < static_cast<size_t>(k)) heap_buf.resize(static_cast<size_t>(k));
            HeapKnnResultSet<IndexT> result_set(static_cast<size_t>(k), heap_buf.data());
            tree_.findNeighbors(result_set, query, params);
            result_set.extract_sorted(idx_ptr, dist_ptr);
        } else {
            nanoflann::KNNResultSet<double, IndexT> result_set(k);
            result_set.init(idx_ptr, dist_ptr);
            tree_.findNeighbors(result_set, query, params);
            sort_tied_runs_by_index(idx_ptr, dist_ptr, k);
        }

        for (int j = 0; j < k; ++j) {
            dist_ptr[j] = std::sqrt(dist_ptr[j]);
        }
    }

    int n_dims_;
    std::int64_t n_tree_;
    EigenColMajorAdaptor adaptor_;
    KDTree<IndexT> tree_;
};

struct NeighborhoodScratch {
    std::vector<int> marks;
    std::vector<int> bucket_marks;
    std::vector<int> touched_buckets;
    std::vector<float> counts;
    int current_mark = 1;
    static constexpr int bucket_width = 64;

    void ensure(int n_genes) {
        if (static_cast<int>(marks.size()) != n_genes) {
            marks.assign(n_genes, 0);
            counts.assign(n_genes, 0.0f);
            bucket_marks.assign((n_genes + bucket_width - 1) / bucket_width, 0);
            touched_buckets.clear();
            current_mark = 1;
        }
    }

    int next_mark() {
        if (current_mark == std::numeric_limits<int>::max()) {
            std::fill(marks.begin(), marks.end(), 0); // GCOVR_EXCL_LINE: impractical to test: needs >= 2^31 queries on one thread
            current_mark = 1; // GCOVR_EXCL_LINE: impractical to test: needs >= 2^31 queries on one thread
        }
        return current_mark++;
    }
};

template<class IndexT>
std::vector<double> exact_closest_nonzero_distances(
    const KnnBlockSearcher<IndexT>& searcher,
    const Eigen::MatrixXd& pos_data,
    const QueryIds<IndexT>& query_ids,
    int block_size
) {
    const std::int64_t n_query = query_ids.n;
    const std::int64_t n_total = static_cast<std::int64_t>(pos_data.cols());
    std::vector<double> closest_nonzero(static_cast<std::size_t>(n_query), 1e-15);
    std::vector<std::int64_t> unresolved(static_cast<std::size_t>(n_query));
    std::iota(unresolved.begin(), unresolved.end(), std::int64_t{0});

    int current_k = static_cast<int>(std::min<std::int64_t>(2, n_total));
    while (!unresolved.empty()) {
        std::vector<std::int64_t> next_unresolved;
        next_unresolved.reserve(unresolved.size() / 8 + 1);

        std::vector<IndexT> unresolved_query_ids(unresolved.size());
        for (size_t i = 0; i < unresolved.size(); ++i) {
            unresolved_query_ids[i] = query_ids.at(unresolved[i]);
        }
        const QueryIds<IndexT> unresolved_view{
            &unresolved_query_ids, static_cast<std::int64_t>(unresolved.size())};

        searcher.for_each_index_block(pos_data, unresolved_view, current_k, block_size,
            [&](std::int64_t block_start, int block_n, int block_k,
                const std::vector<IndexT>& indices,
                const std::vector<double>& distances) {
                // Unresolved queries are flagged in parallel and collected in
                // index order, independent of the thread count.
                std::vector<unsigned char> is_unresolved(static_cast<std::size_t>(block_n), 0);
                parallel_for(0, block_n, 256, [&](int local_i) {
                    const std::int64_t global_i = unresolved[static_cast<std::size_t>(block_start) +
                                                             static_cast<std::size_t>(local_i)];
                    const double* dist_ptr = distances.data() + static_cast<size_t>(local_i) * static_cast<size_t>(block_k);

                    double closest = 1e-15;
                    for (int j = 0; j < block_k; ++j) {
                        if (dist_ptr[j] > 1e-15) {
                            closest = dist_ptr[j];
                            break;
                        }
                    }

                    if (closest > 1e-15 || current_k == n_total) {
                        closest_nonzero[static_cast<std::size_t>(global_i)] = closest;
                    } else {
                        is_unresolved[static_cast<std::size_t>(local_i)] = 1;
                    }
                });
                for (int local_i = 0; local_i < block_n; ++local_i) {
                    if (is_unresolved[static_cast<std::size_t>(local_i)]) {
                        next_unresolved.push_back(unresolved[static_cast<std::size_t>(block_start) +
                                                             static_cast<std::size_t>(local_i)]);
                    }
                }
            });

        if (next_unresolved.empty() || current_k == n_total) break;
        unresolved.swap(next_unresolved);
        current_k = static_cast<int>(std::min<std::int64_t>(n_total, current_k * 2));
    }

    return closest_nonzero;
}

template<class IndexT, class Callback>
void for_each_neighborhood_block_with_searcher(
    const KnnBlockSearcher<IndexT>& searcher,
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const QueryIds<IndexT>& query_ids,
    int k,
    int n_genes,
    const std::vector<double>* confidences,
    bool normalize_by_dist,
    bool normalize,
    double distance_floor,
    Callback&& callback
) {
    const int block_size = knn_block_size(k);
    double med_closest_dist = distance_floor;
    if (normalize_by_dist && med_closest_dist <= 0.0) {
        std::vector<double> closest_nonzero =
            exact_closest_nonzero_distances<IndexT>(searcher, pos_data, query_ids, block_size);
        std::vector<double> positives;
        positives.reserve(closest_nonzero.size());
        for (double d : closest_nonzero) {
            if (d > 1e-15) positives.push_back(d);
        }
        med_closest_dist = 1e-15;
        if (!positives.empty()) {
            auto mid = positives.begin() + static_cast<std::ptrdiff_t>(positives.size() / 2);
            std::nth_element(positives.begin(), mid, positives.end());
            med_closest_dist = *mid;
        }
    }

    searcher.for_each_index_block(pos_data, query_ids, k, block_size,
        [&](std::int64_t block_start, int block_n, int block_k,
            const std::vector<IndexT>& indices,
            const std::vector<double>& distances) {
            using StorageIndex = Eigen::SparseMatrix<float>::StorageIndex;
            std::vector<std::vector<StorageIndex>> block_rows(block_n);
            std::vector<std::vector<float>> block_vals(block_n);

            parallel_for(0, block_n, 256, [&](int local_i) {
                thread_local NeighborhoodScratch scratch;
                scratch.ensure(n_genes);
                const int mark = scratch.next_mark();
                scratch.touched_buckets.clear();
                int nnz = 0;

                const IndexT* idx_ptr = indices.data() + static_cast<size_t>(local_i) * static_cast<size_t>(block_k);
                const double* dist_ptr = distances.data() + static_cast<size_t>(local_i) * static_cast<size_t>(block_k);

                for (int j = 0; j < block_k; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(idx_ptr[j]);
                    const int gene = genes[idx] - 1;
                    if (gene < 0 || gene >= n_genes) continue;

                    if (scratch.marks[gene] != mark) {
                        scratch.marks[gene] = mark;
                        scratch.counts[gene] = 0.0f;
                        ++nnz;
                        const int bucket = gene / NeighborhoodScratch::bucket_width;
                        if (scratch.bucket_marks[bucket] != mark) {
                            scratch.bucket_marks[bucket] = mark;
                            scratch.touched_buckets.push_back(bucket);
                        }
                    }

                    float weight = 1.0f;
                    if (normalize_by_dist) {
                        weight = static_cast<float>(1.0 / std::max(dist_ptr[j], med_closest_dist));
                    } else if (confidences) {
                        weight = static_cast<float>((*confidences)[idx]);
                    }
                    scratch.counts[gene] += weight;
                }

                float total = 0.0f;
                if (normalize) {
                    for (int bucket : scratch.touched_buckets) {
                        const int g0 = bucket * NeighborhoodScratch::bucket_width;
                        const int g1 = std::min(n_genes, g0 + NeighborhoodScratch::bucket_width);
                        for (int gene = g0; gene < g1; ++gene) {
                            if (scratch.marks[gene] == mark) total += scratch.counts[gene];
                        }
                    }
                }

                std::sort(scratch.touched_buckets.begin(), scratch.touched_buckets.end());
                auto& rows = block_rows[local_i];
                auto& vals = block_vals[local_i];
                rows.reserve(static_cast<size_t>(nnz));
                vals.reserve(static_cast<size_t>(nnz));

                for (int bucket : scratch.touched_buckets) {
                    const int g0 = bucket * NeighborhoodScratch::bucket_width;
                    const int g1 = std::min(n_genes, g0 + NeighborhoodScratch::bucket_width);
                    for (int gene = g0; gene < g1; ++gene) {
                        if (scratch.marks[gene] != mark) continue;
                        float value = scratch.counts[gene];
                        scratch.counts[gene] = 0.0f;
                        if (normalize && total > 0.0f) value /= total;
                        if (value > 1e-5f) {
                            rows.push_back(static_cast<StorageIndex>(gene));
                            vals.push_back(value);
                        }
                    }
                }
            });

            callback(block_start, block_rows, block_vals);
        });
}

/// One dispatch on the molecule-ID type: the KD-tree stores one index per
/// molecule, so a slide above 2^31 molecules needs 64-bit indices.
template<class IndexT, class Callback>
void for_each_neighborhood_block_typed(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const std::vector<std::int64_t>* query_ids,
    int k,
    int n_genes,
    const std::vector<double>* confidences,
    bool normalize_by_dist,
    bool normalize,
    double distance_floor,
    Callback&& callback
) {
    std::vector<IndexT> basis;
    const QueryIds<IndexT> view =
        make_query_view<IndexT>(query_ids, basis,
                                static_cast<std::int64_t>(pos_data.cols()));
    KnnBlockSearcher<IndexT> searcher(pos_data);
    for_each_neighborhood_block_with_searcher<IndexT>(
        searcher, pos_data, genes, view, k, n_genes, confidences,
        normalize_by_dist, normalize, distance_floor,
        std::forward<Callback>(callback)
    );
}

template<class Callback>
void for_each_neighborhood_block(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const std::vector<std::int64_t>* query_ids,
    int k,
    int n_genes,
    const std::vector<double>* confidences,
    bool normalize_by_dist,
    bool normalize,
    double distance_floor,
    Callback&& callback
) {
    if (!use_wide_molecule_ids(static_cast<std::int64_t>(pos_data.cols()))) {
        for_each_neighborhood_block_typed<NarrowMoleculeIndex>(
            pos_data, genes, query_ids, k, n_genes, confidences, normalize_by_dist,
            normalize, distance_floor, std::forward<Callback>(callback));
    } else {
        for_each_neighborhood_block_typed<WideMoleculeIndex>(
            pos_data, genes, query_ids, k, n_genes, confidences, normalize_by_dist,
            normalize, distance_floor, std::forward<Callback>(callback));
    }
}

Eigen::MatrixXf dense_times_sparse(
    const Eigen::MatrixXf& left,
    const Eigen::SparseMatrix<float>& right
) {
    const int n_components = static_cast<int>(left.rows());
    const int n_cols = static_cast<int>(right.cols());
    Eigen::MatrixXf out = Eigen::MatrixXf::Zero(n_components, n_cols);

    parallel_for(0, n_cols, 256, [&](int col) {
        auto out_col = out.col(col);
        for (Eigen::SparseMatrix<float>::InnerIterator it(right, col); it; ++it) {
            out_col.noalias() += it.value() * left.col(it.row());
        }
    });
    return out;
}

Eigen::MatrixXf dense_times_sparse_transpose(
    const Eigen::MatrixXf& left,
    const Eigen::SparseMatrix<float>& right
) {
    const int n_components = static_cast<int>(left.rows());
    const int n_rows = static_cast<int>(right.rows());
    const int n_cols = static_cast<int>(right.cols());

    // Deterministic chunked reduction: per-bucket accumulators merged in index order.
    Eigen::MatrixXf out = parallel_reduce<Eigen::MatrixXf>(
        0, n_cols, /*bucket_size=*/256, Eigen::MatrixXf::Zero(n_components, n_rows),
        [&](std::int64_t b, std::int64_t e, Eigen::MatrixXf& local) {
            for (std::int64_t col = b; col < e; ++col) {
                auto left_col = left.col(col);
                for (Eigen::SparseMatrix<float>::InnerIterator it(right, static_cast<int>(col)); it; ++it) {
                    local.col(it.row()).noalias() += it.value() * left_col;
                }
            }
        },
        [](const Eigen::MatrixXf& a, const Eigen::MatrixXf& b) -> Eigen::MatrixXf { return a + b; }
    );
    return out;
}

void compute_diag_and_total_var(
    const Eigen::SparseMatrix<float>& count_matrix,
    Eigen::VectorXf& diag_vals,
    Eigen::VectorXf& total_var
) {
    const int n_genes = static_cast<int>(count_matrix.rows());
    // The matrix is 32-bit-indexed (its builders reject >2^31 molecules or
    // non-zeros), but the column loop counter is a molecule count: 64-bit.
    const std::int64_t n_mols = static_cast<std::int64_t>(count_matrix.cols());

    std::vector<float> col_sums(static_cast<std::size_t>(n_mols), 0.0f);
    parallel_for(0, n_mols, 256, [&](std::int64_t col) {
        float sum = 0.0f;
        for (Eigen::SparseMatrix<float>::InnerIterator it(count_matrix, static_cast<int>(col));
             it; ++it) {
            sum += it.value();
        }
        col_sums[static_cast<std::size_t>(col)] = sum;
    });

    // Deterministic chunked reduction, as in dense_times_sparse_transpose.
    struct Acc { Eigen::VectorXf diag, total; };
    Acc totals = parallel_reduce<Acc>(
        0, n_mols, /*bucket_size=*/256,
        Acc{Eigen::VectorXf::Zero(n_genes), Eigen::VectorXf::Zero(n_genes)},
        [&](std::int64_t b, std::int64_t e, Acc& acc) {
            for (std::int64_t col = b; col < e; ++col) {
                const float col_sum = col_sums[col];
                for (Eigen::SparseMatrix<float>::InnerIterator it(count_matrix, static_cast<int>(col)); it; ++it) {
                    acc.diag(it.row()) += it.value() * it.value();
                    acc.total(it.row()) += it.value() * col_sum;
                }
            }
        },
        [](const Acc& a, const Acc& b) { return Acc{a.diag + b.diag, a.total + b.total}; }
    );

    diag_vals = std::move(totals.diag);
    total_var = std::move(totals.total);
}

} // namespace

// ============================================================================
// neighborhood_count_matrix
// ============================================================================

namespace {

/// Shared body of the two public builders: `query_ids == nullptr` means all
/// molecules, generated per block instead of materialised. Returns an
/// n_genes x n_query matrix with 32-bit sparse indices.
Eigen::SparseMatrix<float> neighborhood_count_matrix_impl(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const std::vector<std::int64_t>* query_ids,
    int k,
    int n_genes,
    const std::vector<double>* confidences,
    bool normalize_by_dist,
    bool normalize,
    double distance_floor
) {
    const std::int64_t n_total = static_cast<std::int64_t>(pos_data.cols());
    const std::int64_t n_query =
        query_ids == nullptr ? n_total : static_cast<std::int64_t>(query_ids->size());
    if (n_query == 0) return Eigen::SparseMatrix<float>(n_genes, 0);

    if (k < 3) k = 3;
    if (!normalize) normalize_by_dist = false;
    if (confidences && normalize_by_dist) confidences = nullptr;

    k = static_cast<int>(std::min<std::int64_t>(k, n_total));
    if (n_genes <= 0) n_genes = *std::max_element(genes.begin(), genes.end());

    // CSC arrays assembled directly in the result's storage, growing it
    // geometrically across blocks.
    Eigen::SparseMatrix<float> result(n_genes, static_cast<Eigen::Index>(n_query));
    Eigen::Index nnz = 0;

    for_each_neighborhood_block(
        pos_data, genes, query_ids, k, n_genes, confidences,
        normalize_by_dist, normalize, distance_floor,
        [&](std::int64_t block_start, const auto& block_rows, const auto& block_vals) {
            size_t block_nnz = 0;
            for (const auto& rows : block_rows) block_nnz += rows.size();
            result.data().resize(nnz + static_cast<Eigen::Index>(block_nnz), /* reserveSizeFactor = */ 1.0);
            auto* outer = result.outerIndexPtr();
            for (size_t local_i = 0; local_i < block_rows.size(); ++local_i) {
                const size_t query_idx = static_cast<size_t>(block_start) + local_i;
                const auto& rows = block_rows[local_i];
                const auto& vals = block_vals[local_i];
                std::copy(rows.begin(), rows.end(), result.innerIndexPtr() + nnz);
                std::copy(vals.begin(), vals.end(), result.valuePtr() + nnz);
                nnz += static_cast<Eigen::Index>(rows.size());
                if (nnz > static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
                    throw std::length_error(
                        "neighborhood count matrix needs more than 2,147,483,647 "
                        "(2^31 - 1) non-zeros, the limit of its 32-bit sparse "
                        "indices; use --crop to run on a window");
                }
                outer[query_idx + 1] = static_cast<Eigen::SparseMatrix<float>::StorageIndex>(nnz);
            }
        });

    return result;
}

} // namespace

Eigen::SparseMatrix<float> neighborhood_count_matrix(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    int n_genes,
    const std::vector<double>* confidences,
    bool normalize_by_dist,
    bool normalize
) {
    const std::int64_t n = static_cast<std::int64_t>(pos_data.cols());
    if (n == 0) return Eigen::SparseMatrix<float>(n_genes, 0);
    // The result is a 32-bit sparse matrix (n_genes x n_molecules); the
    // streaming NCV colour path above handles whole slides, this dense-matrix
    // builder does not.
    if (n > kMaxNarrowMolecules) {
        throw std::length_error(
            "the neighbourhood count matrix has one column per molecule with "
            "32-bit sparse indices, so it supports at most " +
            std::to_string(kMaxNarrowMolecules) + " molecules; this input has " +
            std::to_string(n) + " molecules. Use --crop to run on a window.");
    }
    return neighborhood_count_matrix_impl(pos_data, genes, nullptr, k, n_genes, confidences,
                                          normalize_by_dist, normalize, -1.0);
}

Eigen::SparseMatrix<float> neighborhood_count_matrix_subset(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const std::vector<std::int64_t>& query_ids,
    int k,
    int n_genes,
    const std::vector<double>* confidences,
    bool normalize_by_dist,
    bool normalize,
    double distance_floor
) {
    return neighborhood_count_matrix_impl(pos_data, genes, &query_ids, k, n_genes,
                                          confidences, normalize_by_dist, normalize,
                                          distance_floor);
}


double neighborhood_distance_floor(
    const Eigen::MatrixXd& pos_data,
    const std::vector<std::int64_t>* query_ids
) {
    const std::int64_t n = static_cast<std::int64_t>(pos_data.cols());
    if (n == 0) return 1e-15;
    constexpr int block_size = 32768;
    std::vector<double> closest_nonzero;
    if (!use_wide_molecule_ids(n)) {
        KnnBlockSearcher<NarrowMoleculeIndex> searcher(pos_data);
        std::vector<NarrowMoleculeIndex> basis;
        closest_nonzero = exact_closest_nonzero_distances<NarrowMoleculeIndex>(
            searcher, pos_data, make_query_view<NarrowMoleculeIndex>(query_ids, basis, n),
            block_size);
    } else {
        KnnBlockSearcher<WideMoleculeIndex> searcher(pos_data);
        std::vector<WideMoleculeIndex> basis;
        closest_nonzero = exact_closest_nonzero_distances<WideMoleculeIndex>(
            searcher, pos_data, make_query_view<WideMoleculeIndex>(query_ids, basis, n),
            block_size);
    }
    std::vector<double> positives;
    positives.reserve(closest_nonzero.size());
    for (double d : closest_nonzero) if (d > 1e-15) positives.push_back(d);
    if (positives.empty()) return 1e-15;
    auto mid = positives.begin() + static_cast<std::ptrdiff_t>(positives.size() / 2);
    std::nth_element(positives.begin(), mid, positives.end());
    return *mid;
}

// ============================================================================
// estimate_gene_vectors (randomized indexing)
// ============================================================================

Eigen::MatrixXf estimate_gene_vectors(
    const Eigen::SparseMatrix<float>& count_matrix,
    const std::vector<int>& gene_ids,
    int n_components,
    const std::string& method,
    bool per_molecule
) {
    int n_genes = static_cast<int>(count_matrix.rows());
    int n_mols = static_cast<int>(count_matrix.cols());
    (void)gene_ids;
    (void)method;

    if (n_genes == 0 || n_mols == 0) return Eigen::MatrixXf();

    // Random projection matrix, stored as components x genes so dense_times_sparse
    // can work column-wise against the sparse count matrix.
    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    Eigen::MatrixXf random_vectors_t(n_components, n_genes);
    for (int i = 0; i < n_genes; ++i)
        for (int j = 0; j < n_components; ++j)
            random_vectors_t(j, i) = normal(rng);

    // Avoid explicitly forming coexpr = count_matrix * count_matrix.transpose().
    // We only need:
    //   1. diag(coexpr)
    //   2. row_sums(coexpr)
    //   3. coexpr * random_vectors
    // All of those can be derived by streaming over sparse columns.
    Eigen::VectorXf diag_vals;
    Eigen::VectorXf total_var;
    compute_diag_and_total_var(count_matrix, diag_vals, total_var);

    constexpr float var_clip = 0.05f;
    Eigen::VectorXf clipped_diag = diag_vals;
    if (var_clip > 0 && n_genes > 1) {
        std::vector<float> df_sorted(n_genes);
        for (int i = 0; i < n_genes; ++i)
            df_sorted[i] = (total_var(i) > 0) ? diag_vals(i) / total_var(i) : 0.0f;
        std::sort(df_sorted.begin(), df_sorted.end());
        float q = df_sorted[static_cast<int>((1.0f - var_clip) * (n_genes - 1))];

        for (int i = 0; i < n_genes; ++i)
            clipped_diag(i) = std::min(q * total_var(i), diag_vals(i));
    }

    Eigen::VectorXf delta = diag_vals - clipped_diag;
    Eigen::VectorXf row_sums = total_var - delta;

    // Unclipped coexpr * random_vectors = count_matrix * (count_matrix^T * random_vectors).
    Eigen::MatrixXf proj_mol = dense_times_sparse(random_vectors_t, count_matrix); // k x n_mols
    Eigen::MatrixXf gene_emb_t = dense_times_sparse_transpose(proj_mol, count_matrix); // k x n_genes

    // Diagonal clipping only changes the diagonal of coexpr, so subtract the removed
    // diagonal mass directly from each gene vector, then normalize by the clipped row sums.
    for (int i = 0; i < n_genes; ++i) {
        gene_emb_t.col(i).noalias() -= delta(i) * random_vectors_t.col(i);
        if (row_sums(i) > 0) gene_emb_t.col(i) /= row_sums(i);
    }

    if (per_molecule) {
        return dense_times_sparse(gene_emb_t, count_matrix);
    }

    return gene_emb_t;  // n_components x n_genes
}

Eigen::MatrixXf project_gene_vectors(
    const Eigen::MatrixXf& gene_emb_t,
    const Eigen::SparseMatrix<float>& count_matrix
) {
    return dense_times_sparse(gene_emb_t, count_matrix);
}

Eigen::MatrixXf project_neighborhood_vectors(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    const Eigen::MatrixXf& gene_emb_t,
    int n_genes,
    const std::vector<std::int64_t>* query_ids,
    const std::vector<double>* confidences,
    bool normalize_by_dist,
    bool normalize,
    double distance_floor,
    bool log_transform
) {
    const std::int64_t n_total = static_cast<std::int64_t>(pos_data.cols());
    const std::int64_t n_query =
        query_ids == nullptr ? n_total : static_cast<std::int64_t>(query_ids->size());
    if (n_query == 0) return Eigen::MatrixXf(gene_emb_t.rows(), 0);
    Eigen::MatrixXf out = Eigen::MatrixXf::Zero(gene_emb_t.rows(),
                                               static_cast<Eigen::Index>(n_query));
    stream_projected_neighborhood_vectors(
        pos_data, genes, k, gene_emb_t, n_genes, query_ids, confidences,
        normalize_by_dist, normalize, distance_floor, log_transform, knn_block_size(k),
        [&](std::int64_t block_start, const std::vector<std::int64_t>&,
            const Eigen::MatrixXf& block_vecs) {
            out.middleCols(block_start, block_vecs.cols()) = block_vecs;
        }
    );
    return out;
}

/// Streaming NCV projection with an explicit molecule-ID type for the KD-tree
/// and the neighbour indices (the tree stores one index per molecule).
template<class IndexT>
void stream_projected_typed(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    const Eigen::MatrixXf& gene_emb_t,
    int n_genes,
    const QueryIds<IndexT>& ids,
    const std::vector<double>* confidences,
    bool normalize_by_dist,
    bool normalize,
    double med_closest_dist,
    bool log_transform,
    int block_size,
    const std::function<void(std::int64_t, const std::vector<std::int64_t>&,
                             const Eigen::MatrixXf&)>& callback
) {
    KnnBlockSearcher<IndexT> searcher(pos_data);

    searcher.for_each_index_block(pos_data, ids, k, block_size,
        [&](std::int64_t block_start, int block_n, int block_k,
            const std::vector<IndexT>& indices,
            const std::vector<double>& distances) {
            Eigen::MatrixXf block_vecs = Eigen::MatrixXf::Zero(gene_emb_t.rows(), block_n);

            parallel_for(0, block_n, 256, [&](int local_i) {
                thread_local NeighborhoodScratch scratch;
                scratch.ensure(n_genes);
                const int mark = scratch.next_mark();
                scratch.touched_buckets.clear();

                const IndexT* idx_ptr = indices.data() + static_cast<size_t>(local_i) * static_cast<size_t>(block_k);
                const double* dist_ptr = distances.data() + static_cast<size_t>(local_i) * static_cast<size_t>(block_k);

                for (int j = 0; j < block_k; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(idx_ptr[j]);
                    const int gene = genes[idx] - 1;
                    if (gene < 0 || gene >= n_genes) continue;
                    if (scratch.marks[gene] != mark) {
                        scratch.marks[gene] = mark;
                        scratch.counts[gene] = 0.0f;
                        const int bucket = gene / NeighborhoodScratch::bucket_width;
                        if (scratch.bucket_marks[bucket] != mark) {
                            scratch.bucket_marks[bucket] = mark;
                            scratch.touched_buckets.push_back(bucket);
                        }
                    }

                    float weight = 1.0f;
                    if (normalize_by_dist) {
                        weight = static_cast<float>(1.0 / std::max(dist_ptr[j], med_closest_dist));
                    } else if (confidences) {
                        weight = static_cast<float>((*confidences)[idx]);
                    }
                    scratch.counts[gene] += weight;
                }

                float total = 0.0f;
                if (normalize) {
                    for (int bucket : scratch.touched_buckets) {
                        const int g0 = bucket * NeighborhoodScratch::bucket_width;
                        const int g1 = std::min(n_genes, g0 + NeighborhoodScratch::bucket_width);
                        for (int gene = g0; gene < g1; ++gene) {
                            if (scratch.marks[gene] == mark) total += scratch.counts[gene];
                        }
                    }
                }

                std::sort(scratch.touched_buckets.begin(), scratch.touched_buckets.end());
                Eigen::VectorXf col = Eigen::VectorXf::Zero(gene_emb_t.rows());
                for (int bucket : scratch.touched_buckets) {
                    const int g0 = bucket * NeighborhoodScratch::bucket_width;
                    const int g1 = std::min(n_genes, g0 + NeighborhoodScratch::bucket_width);
                    for (int gene = g0; gene < g1; ++gene) {
                        if (scratch.marks[gene] != mark) continue;
                        float value = scratch.counts[gene];
                        scratch.counts[gene] = 0.0f;
                        if (normalize && total > 0.0f) value /= total;
                        if (log_transform) value = static_cast<float>(std::log(value * 10000.0f + 1e-5f));
                        if (value > 1e-5f) col.noalias() += value * gene_emb_t.col(gene);
                    }
                }
                block_vecs.col(local_i) = col;
            });

            std::vector<std::int64_t> block_ids(static_cast<std::size_t>(block_n));
            for (int i = 0; i < block_n; ++i) {
                block_ids[static_cast<std::size_t>(i)] = ids.at(block_start + i);
            }
            callback(block_start, block_ids, block_vecs);
        });
}

void stream_projected_neighborhood_vectors(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int k,
    const Eigen::MatrixXf& gene_emb_t,
    int n_genes,
    const std::vector<std::int64_t>* query_ids,
    const std::vector<double>* confidences,
    bool normalize_by_dist,
    bool normalize,
    double distance_floor,
    bool log_transform,
    int block_size,
    const std::function<void(std::int64_t, const std::vector<std::int64_t>&,
                             const Eigen::MatrixXf&)>& callback
) {
    const std::int64_t n_total = static_cast<std::int64_t>(pos_data.cols());
    const std::int64_t n_query =
        query_ids == nullptr ? n_total : static_cast<std::int64_t>(query_ids->size());
    if (n_query == 0 || !callback) return;
    if (n_genes <= 0) n_genes = *std::max_element(genes.begin(), genes.end());
    if (confidences && normalize_by_dist) confidences = nullptr;
    k = static_cast<int>(std::min<std::int64_t>(std::max(k, 3), n_total));

    // One dispatch: the KD-tree index type follows the molecule-ID type.
    const bool narrow = !use_wide_molecule_ids(n_total);
    double med_closest_dist = distance_floor;
    if (normalize_by_dist && med_closest_dist <= 0.0) {
        std::vector<double> closest_nonzero;
        if (narrow) {
            KnnBlockSearcher<NarrowMoleculeIndex> searcher(pos_data);
            std::vector<NarrowMoleculeIndex> basis;
            closest_nonzero = exact_closest_nonzero_distances<NarrowMoleculeIndex>(
                searcher, pos_data,
                make_query_view<NarrowMoleculeIndex>(query_ids, basis, n_total), block_size);
        } else {
            KnnBlockSearcher<WideMoleculeIndex> searcher(pos_data);
            std::vector<WideMoleculeIndex> basis;
            closest_nonzero = exact_closest_nonzero_distances<WideMoleculeIndex>(
                searcher, pos_data,
                make_query_view<WideMoleculeIndex>(query_ids, basis, n_total), block_size);
        }
        std::vector<double> positives;
        positives.reserve(closest_nonzero.size());
        for (double d : closest_nonzero) if (d > 1e-15) positives.push_back(d);
        med_closest_dist = 1e-15;
        if (!positives.empty()) {
            auto mid = positives.begin() + static_cast<std::ptrdiff_t>(positives.size() / 2);
            std::nth_element(positives.begin(), mid, positives.end());
            med_closest_dist = *mid;
        }
    }

    if (narrow) {
        std::vector<NarrowMoleculeIndex> basis;
        stream_projected_typed<NarrowMoleculeIndex>(
            pos_data, genes, k, gene_emb_t, n_genes,
            make_query_view<NarrowMoleculeIndex>(query_ids, basis, n_total), confidences,
            normalize_by_dist, normalize, med_closest_dist, log_transform, block_size,
            callback);
    } else {
        std::vector<WideMoleculeIndex> basis;
        stream_projected_typed<WideMoleculeIndex>(
            pos_data, genes, k, gene_emb_t, n_genes,
            make_query_view<WideMoleculeIndex>(query_ids, basis, n_total), confidences,
            normalize_by_dist, normalize, med_closest_dist, log_transform, block_size,
            callback);
    }
}

} // namespace baysor
