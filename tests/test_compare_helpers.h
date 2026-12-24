// Bit-for-bit comparisons of algorithm results, shared by the tests that
// check one code path against another.
#pragma once

#include <cstddef>
#include <cstring>

#include <gtest/gtest.h>

#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/models/adj_list.h"

namespace baysor_test {

/// True when the two doubles have the same bit pattern (NaN and -0.0 included).
inline bool same_bits(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

/// Same CSR rows: indptr, indices and weights bit for bit.
template<class IdxT>
void expect_same_adj(const baysor::AdjList<IdxT>& a, const baysor::AdjList<IdxT>& b) {
    ASSERT_EQ(a.indptr, b.indptr);
    ASSERT_EQ(a.indices, b.indices);
    ASSERT_EQ(a.weights.size(), b.weights.size());
    for (std::size_t i = 0; i < a.weights.size(); ++i)
        ASSERT_TRUE(same_bits(a.weights[i], b.weights[i])) << "weight " << i;
}

/// Same clustering result, bit for bit; reports the first differing element.
inline void expect_same_clustering(const baysor::ClusteringResult& a, const baysor::ClusteringResult& b) {
    ASSERT_EQ(a.assignment, b.assignment);
    ASSERT_EQ(a.diffs, b.diffs);
    ASSERT_EQ(a.change_fracs, b.change_fracs);
    ASSERT_EQ(a.above_tol_fracs, b.above_tol_fracs);
    ASSERT_EQ(a.assignment_probs.rows(), b.assignment_probs.rows());
    ASSERT_EQ(a.assignment_probs.cols(), b.assignment_probs.cols());
    for (Eigen::Index i = 0; i < a.assignment_probs.size(); ++i)
        ASSERT_EQ(a.assignment_probs.data()[i], b.assignment_probs.data()[i]) << "prob " << i;
    ASSERT_EQ(a.exprs.rows(), b.exprs.rows());
    ASSERT_EQ(a.exprs.cols(), b.exprs.cols());
    for (Eigen::Index i = 0; i < a.exprs.size(); ++i)
        ASSERT_EQ(a.exprs.data()[i], b.exprs.data()[i]) << "expr " << i;
}

}  // namespace baysor_test
