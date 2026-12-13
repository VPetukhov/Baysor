#pragma once

// Internals of boundary_estimation.cpp, exposed for unit tests only.

#include "baysor/utils/thread_pool.h"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace baysor {
namespace internal {

/// A cell's bounding box: xmin, xmax, ymin, ymax (as `BBox` in the caller).
using BoundaryBox = std::array<double, 4>;

/// Every molecule inside a cell's bounding box, in the x order of the rows
/// (`order[rank]`: the molecule at ascending x rank `rank`). `coords` is the 2
/// x n position matrix (column j is row j).
///
/// The rows are sorted by x once and split into horizontal bands of about four
/// cell heights; a cell then walks only the bands its y range overlaps and
/// binary-searches each band's x range, so a cell pays for its own box instead
/// of for a strip of the whole slice. The bands hold the ranks in ascending
/// order, and a cell with more than one band sorts its collected ranks, so
/// every list is the ascending-rank list of the plain strip scan (the tests
/// compare the two).
template<class IdxT>
std::vector<std::vector<IdxT>> extract_ids_per_bbox(const Eigen::MatrixXd& coords,
                                                    const std::vector<BoundaryBox>& bboxes) {
    const std::int64_t n = static_cast<std::int64_t>(coords.cols());
    std::vector<IdxT> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), IdxT{0});
    std::sort(order.begin(), order.end(), [&](IdxT a, IdxT b) {
        return coords(0, a) < coords(0, b);
    });

    // Horizontal bands: about four mean cell heights each, so a cell touches
    // one or two of them. The band lists hold the ranks in ascending order
    // (the counting sort fills them in rank order).
    double y_min = std::numeric_limits<double>::infinity();
    double y_max = -std::numeric_limits<double>::infinity();
    for (std::int64_t i = 0; i < n; ++i) {
        const double y = coords(1, i);
        y_min = std::min(y_min, y);
        y_max = std::max(y_max, y);
    }
    double sum_height = 0.0;
    std::int64_t n_boxes = 0;
    for (const auto& bb : bboxes) {
        if (!std::isfinite(bb[0])) continue;
        sum_height += bb[3] - bb[2];
        ++n_boxes;
    }
    std::int64_t n_bands = 1;
    const double mean_height = n_boxes > 0 ? sum_height / static_cast<double>(n_boxes) : 0.0;
    if (mean_height > 0.0 && y_max > y_min) {
        const double wanted = (y_max - y_min) / (4.0 * mean_height);
        if (wanted >= 1.0) n_bands = std::min<std::int64_t>(65536, static_cast<std::int64_t>(wanted));
    }
    const double band_height = (y_max - y_min) / static_cast<double>(n_bands);
    auto band_of = [&](double y) {
        if (n_bands <= 1 || !(band_height > 0.0)) return std::int64_t{0};
        const double rel = (y - y_min) / band_height;
        if (!(rel > 0.0)) return std::int64_t{0};
        const auto band = static_cast<std::int64_t>(rel);
        return band < n_bands ? band : n_bands - 1;
    };

    // The band of every row, computed once on the pool from the contiguous
    // y column: the counting sort below then reads 4 bytes per row instead of
    // the position matrix through the x order.
    std::vector<std::int32_t> row_band(static_cast<std::size_t>(n));
    parallel_for_static(0, n, [&](std::int64_t i) {
        row_band[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(band_of(coords(1, i)));
    });
    std::vector<std::int64_t> band_start(static_cast<std::size_t>(n_bands) + 1, 0);
    for (std::int64_t rank = 0; rank < n; ++rank) {
        const std::size_t row = static_cast<std::size_t>(order[static_cast<std::size_t>(rank)]);
        ++band_start[static_cast<std::size_t>(row_band[row]) + 1];
    }
    for (std::int64_t b = 0; b < n_bands; ++b) band_start[b + 1] += band_start[b];
    std::vector<IdxT> band_ranks(static_cast<std::size_t>(n));
    {
        std::vector<std::int64_t> next(band_start.begin(), band_start.end() - 1);
        for (std::int64_t rank = 0; rank < n; ++rank) {
            const std::size_t row = static_cast<std::size_t>(order[static_cast<std::size_t>(rank)]);
            const auto b = static_cast<std::size_t>(row_band[row]);
            band_ranks[static_cast<std::size_t>(next[b]++)] = static_cast<IdxT>(rank);
        }
    }

    std::vector<std::vector<IdxT>> ids_per_cell(bboxes.size());
    // One cell per task: a cell's list does not depend on any other cell's.
    parallel_for(0, static_cast<std::int64_t>(bboxes.size()), 1, [&](std::int64_t cid) {
        const auto& bb = bboxes[static_cast<std::size_t>(cid)];
        if (!std::isfinite(bb[0])) return;
        auto& ids = ids_per_cell[static_cast<std::size_t>(cid)];
        const std::int64_t first_band = band_of(bb[2]);
        const std::int64_t last_band = band_of(bb[3]);
        for (std::int64_t b = first_band; b <= last_band; ++b) {
            const auto begin = band_ranks.begin() + band_start[static_cast<std::size_t>(b)];
            const auto end = band_ranks.begin() + band_start[static_cast<std::size_t>(b) + 1];
            const auto it = std::lower_bound(begin, end, bb[0], [&](IdxT rank, double x) {
                return coords(0, order[static_cast<std::size_t>(rank)]) < x;
            });
            for (auto jt = it; jt != end; ++jt) {
                const auto rank = static_cast<std::size_t>(*jt);
                const double x = coords(0, order[rank]);
                if (x > bb[1]) break;
                const double y = coords(1, order[rank]);
                if (y >= bb[2] && y <= bb[3]) ids.push_back(static_cast<IdxT>(rank));
            }
        }
        // The concatenation of the bands is the x order only after this; one
        // band is already ascending in rank.
        if (last_band > first_band) std::sort(ids.begin(), ids.end());
        for (auto& rank : ids) rank = order[static_cast<std::size_t>(rank)];
    });

    return ids_per_cell;
}

/// Border edges of a triangulated cell after excluding, for up to max_iters
/// passes, the border triangles that contain admixture points.
std::vector<std::pair<int, int>> find_border_without_admixture(
    const std::vector<std::array<int, 3>>& triangles,
    const Eigen::MatrixXd& pos_data,
    const Eigen::MatrixXd& non_cell_pos,
    int max_iters = 100);

/// Vertex cycle walked along the border edges; {} if they do not close into
/// one within max_border_len steps.
std::vector<int> border_edges_to_poly(
    const std::vector<std::pair<int, int>>& border_edges,
    int max_border_len = 10000);

}  // namespace internal
}  // namespace baysor
