#pragma once

#include <Eigen/Sparse>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <variant>
#include <unordered_map>
#include <vector>

namespace baysor {

/// Expected counts: running sums of the per-molecule E-step posterior over the
/// assignment-history window (the iterations whose samples feed the final
/// history vote).
///
/// Every molecule has kSlots (component GUID, summed probability) slots plus a
/// summed noise probability: 4 x (4 + 4) + 4 = 36 bytes per molecule. A new
/// GUID takes a free slot; when all slots are taken it replaces the slot with
/// the smallest sum if its probability is larger, and the replaced mass is
/// dropped (in the evaluation, 4 slots kept the full posterior to 4 decimals).
///
/// add_* calls for different molecules may run concurrently (the E-step works
/// on disjoint molecules); calls for the same molecule must not.
///
/// Checkpoints: the accumulator is not saved. BMM checkpoints are never
/// written inside the history window (the last `assignment_history_depth`
/// iterations), so a run resumed from one rebuilds
/// it from scratch like the history itself. The post-segmentation checkpoint
/// stores the final expected-count matrix instead (SegmentationResult).
class ExpectedCountsAccumulator {
public:
    static constexpr int kSlots = 4;

    /// Allocate and zero the slots of n molecules.
    void reset(std::int64_t n);
    void clear() { guid_.clear(); sum_.clear(); noise_.clear(); }
    bool empty() const { return noise_.empty(); }
    std::int64_t size() const { return static_cast<std::int64_t>(noise_.size()); }

    void add_noise(std::int64_t mol, float p) { noise_[static_cast<size_t>(mol)] += p; }
    void add_component(std::int64_t mol, std::int32_t guid, float p);

    /// Add all sums of `other` (same size) into this accumulator, slot rules
    /// as in add_component.
    void merge(const ExpectedCountsAccumulator& other);

    float noise_sum(std::int64_t mol) const { return noise_[static_cast<size_t>(mol)]; }
    std::int32_t slot_guid(std::int64_t mol, int k) const {
        return guid_[static_cast<size_t>(mol) * kSlots + k];
    }
    float slot_sum(std::int64_t mol, int k) const {
        return sum_[static_cast<size_t>(mol) * kSlots + k];
    }

    /// Bytes held by the accumulator.
    size_t memory_bytes() const {
        return guid_.size() * sizeof(std::int32_t) + sum_.size() * sizeof(float)
             + noise_.size() * sizeof(float);
    }

private:
    std::vector<std::int32_t> guid_;   // n * kSlots, 0 = empty slot (GUIDs are > 0)
    std::vector<float> sum_;           // n * kSlots
    std::vector<float> noise_;         // n
};

/// Rules of the final expected-count matrix.
struct ExpectedCountsParams {
    double prune_below = 0.2;          ///< cell weights below this are removed (noise is kept)
    bool hard_prior = false;           ///< prior_segmentation_confidence >= 1
};

/// Final weights of one molecule: (1-based final cell or 0 = noise, weight),
/// summing to 1. Normalised over the surviving cells (`guid_to_cell`, GUID ->
/// 1-based cell) and noise; mass of GUIDs that no longer exist is dropped.
/// Cell weights below prune_below are removed and the rest renormalised; if
/// nothing positive is left, the molecule gets its largest candidate. Without
/// any recorded mass the molecule gets its hard assignment. With hard_prior a
/// molecule with a prior segment gets a point mass on its hard assignment
/// (the segment owner enforced by the hard prior).
void expected_molecule_weights(const ExpectedCountsAccumulator& acc, std::int64_t mol,
                               const std::unordered_map<int, int>& guid_to_cell,
                               int hard_cell, bool has_prior_segment,
                               const ExpectedCountsParams& params,
                               std::vector<std::pair<int, float>>& out);

/// Count matrix with a signed 64-bit sparse index. A whole slide has more
/// than 2^31 molecules and up to kSlots entries per molecule, so the default
/// 32-bit Eigen StorageIndex is not enough; the 64-bit one costs 4 bytes more
/// per non-zero than the 32-bit layout. Entry values, order and therefore the
/// written files are unchanged.
using CountMatrix = Eigen::SparseMatrix<float, Eigen::RowMajor, std::int64_t>;
/// The same matrix with the default 32-bit index: used whenever the non-zero
/// count fits, so data below 2^31 non-zeros pays nothing for the wide case.
using CountMatrix32 = Eigen::SparseMatrix<float, Eigen::RowMajor, std::int32_t>;

/// A count matrix of either index width. The type is chosen once, from the
/// number of non-zeros (see count_matrix_index_fits_int32).
using AnyCountMatrix = std::variant<CountMatrix32, CountMatrix>;

/// True when a count matrix with `nnz` non-zeros uses 32-bit sparse indices.
inline bool count_matrix_index_fits_int32(std::int64_t nnz) {
    return nnz <= static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max());
}

/// Non-zeros of either matrix type.
inline std::int64_t count_matrix_nnz(const AnyCountMatrix& m) {
    return std::visit([](const auto& x) { return static_cast<std::int64_t>(x.nonZeros()); }, m);
}

/// The same matrix with the sparse index width SI (a copy; entries, their
/// order and the values are unchanged). Writers that save several matrices
/// together need one width for all of them, so above 2^31 non-zeros the
/// smaller matrix is promoted to 64-bit here.
template<class SI>
Eigen::SparseMatrix<float, Eigen::RowMajor, SI> as_count_matrix(const AnyCountMatrix& m) {
    const auto copy_from = [](const auto& src) {
        Eigen::SparseMatrix<float, Eigen::RowMajor, SI> dst(src.rows(), src.cols());
        dst.resizeNonZeros(static_cast<SI>(src.nonZeros()));
        std::copy(src.outerIndexPtr(), src.outerIndexPtr() + src.outerSize() + 1,
                  dst.outerIndexPtr());
        std::copy(src.innerIndexPtr(), src.innerIndexPtr() + src.nonZeros(),
                  dst.innerIndexPtr());
        std::copy(src.valuePtr(), src.valuePtr() + src.nonZeros(), dst.valuePtr());
        dst.makeCompressed();
        return dst;
    };
    return std::visit(copy_from, m);
}

/// Expected cell x gene matrix (n_cells x n_genes, row-major): the sum of the
/// final weights of all molecules over cells; noise mass is not counted.
/// `assignment` is the final hard assignment (1-based, 0 = noise), `genes`
/// the 0-based gene per molecule (< 0: none), `segment` the prior segment per
/// molecule (empty without a prior). `acc` is released once it is read, so
/// that it is not alive next to the sort and the matrix.
AnyCountMatrix expected_count_matrix(
    ExpectedCountsAccumulator& acc,
    const std::unordered_map<int, int>& guid_to_cell,
    const std::vector<int>& assignment, const std::vector<int>& genes,
    const std::vector<int>& segment, int n_cells, int n_genes,
    const ExpectedCountsParams& params);

} // namespace baysor
