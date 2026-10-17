#pragma once

#include <Eigen/Sparse>

#include <cstdint>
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
/// With `tol > 0` the end of the run is not known in advance, so bmm() keeps
/// two accumulators (the current and the previous block of iterations) and
/// the memory doubles.
///
/// add_* calls for different molecules may run concurrently (the E-step works
/// on disjoint molecules); calls for the same molecule must not.
///
/// Checkpoints: the accumulator is not saved. BMM checkpoints are never
/// written inside the history window (the last `assignment_history_depth`
/// iterations; none at all with `tol > 0`), so a run resumed from one rebuilds
/// it from scratch like the history itself. The post-segmentation checkpoint
/// stores the final expected-count matrix instead (SegmentationResult).
class ExpectedCountsAccumulator {
public:
    static constexpr int kSlots = 4;

    /// Allocate and zero the slots of n molecules.
    void reset(int n);
    void clear() { guid_.clear(); sum_.clear(); noise_.clear(); }
    bool empty() const { return noise_.empty(); }
    int size() const { return static_cast<int>(noise_.size()); }

    void add_noise(int mol, float p) { noise_[mol] += p; }
    void add_component(int mol, std::int32_t guid, float p);

    /// Add all sums of `other` (same size) into this accumulator, slot rules
    /// as in add_component.
    void merge(const ExpectedCountsAccumulator& other);

    float noise_sum(int mol) const { return noise_[mol]; }
    std::int32_t slot_guid(int mol, int k) const { return guid_[static_cast<size_t>(mol) * kSlots + k]; }
    float slot_sum(int mol, int k) const { return sum_[static_cast<size_t>(mol) * kSlots + k]; }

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
void expected_molecule_weights(const ExpectedCountsAccumulator& acc, int mol,
                               const std::unordered_map<int, int>& guid_to_cell,
                               int hard_cell, bool has_prior_segment,
                               const ExpectedCountsParams& params,
                               std::vector<std::pair<int, float>>& out);

/// Expected cell x gene matrix (n_cells x n_genes, row-major): the sum of the
/// final weights of all molecules over cells; noise mass is not counted.
/// `assignment` is the final hard assignment (1-based, 0 = noise), `genes`
/// the 0-based gene per molecule (< 0: none), `segment` the prior segment per
/// molecule (empty without a prior).
Eigen::SparseMatrix<float, Eigen::RowMajor> expected_count_matrix(
    const ExpectedCountsAccumulator& acc,
    const std::unordered_map<int, int>& guid_to_cell,
    const std::vector<int>& assignment, const std::vector<int>& genes,
    const std::vector<int>& segment, int n_cells, int n_genes,
    const ExpectedCountsParams& params);

} // namespace baysor
