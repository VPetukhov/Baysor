#pragma once

// The KD-tree every kNN pass in processing uses: a nanoflann adaptor over a
// dims x n Eigen matrix (columns = points) and the tree type over it.

#include <third_party/nanoflann.hpp>

#include <Eigen/Dense>

#include <cstddef>

namespace baysor {

/// nanoflann adaptor over a dims x n Eigen matrix, columns = points.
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

/// nanoflann KD-tree with `IdxT` as its index type: the tree stores one index
/// per point, so a cloud above 2^32 points needs a 64-bit index. The distance
/// adaptor takes the same index type: its default is uint32_t, which would
/// compute distances against the wrong point above 2^32 points.
template<class IdxT>
using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, EigenColMajorAdaptor, double, IdxT>,
    EigenColMajorAdaptor,
    -1,   // dynamic dimensionality
    IdxT  // index type
>;

} // namespace baysor
