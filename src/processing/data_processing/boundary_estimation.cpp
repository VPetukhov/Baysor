#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/processing/data_processing/boundary_estimation_internal.h"

#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/utils/stats.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Delaunay_triangulation_2.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>
#include <CGAL/Triangulation_face_base_with_info_2.h>
#include <CGAL/Spatial_sort_traits_adapter_2.h>
#include <CGAL/property_map.h>
#include <CGAL/hilbert_sort.h>
#include <CGAL/convex_hull_2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <limits>
#include <memory>
#include <numeric>
#include <spdlog/spdlog.h>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace baysor {

namespace detail {

void check_partition_polygon_size(std::int64_t n_molecules, std::int64_t n_faces) {
    constexpr std::int64_t k_max = std::numeric_limits<int>::max();
    if (n_molecules > k_max || 6 * n_faces > k_max) {
        throw std::length_error(
            "the partition cell polygons (polygon_style smooth, compact or strict) keep vertex and "
            "triangle ids and their adjacency offsets in 32-bit integers: this call has " +
            std::to_string(n_molecules) + " molecules and " + std::to_string(n_faces) +
            " triangles, more than the " + std::to_string(k_max / 6) +
            " adjacency entries they can hold. Use polygon_style = \"legacy\" or split the slide.");
    }
}

}  // namespace detail

namespace {

using BBox = internal::BoundaryBox; // xmin, xmax, ymin, ymax
using Edge = std::pair<int, int>;
using Triangle = std::array<int, 3>;

using CgalKernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using CgalVertexBase = CGAL::Triangulation_vertex_base_with_info_2<int, CgalKernel>;
using CgalFaceBase = CGAL::Triangulation_face_base_2<CgalKernel>;
using CgalTds = CGAL::Triangulation_data_structure_2<CgalVertexBase, CgalFaceBase>;
using CgalDelaunay = CGAL::Delaunay_triangulation_2<CgalKernel, CgalTds>;
using CgalPoint = CgalKernel::Point_2;
using CgalPointWithInfo = std::pair<CgalPoint, int>;

inline Edge canonical_edge(int a, int b) {
    return {std::min(a, b), std::max(a, b)};
}

/// Rotate a polygon to its lexicographically smallest vertex and orient it so
/// the forward vertex sequence is the smaller of the two directions.
void canonicalize_polygon(Eigen::MatrixXd& poly) {
    const int n = static_cast<int>(poly.cols());
    if (poly.rows() != 2 || n < 2) return;
    int start = 0;
    for (int j = 1; j < n; ++j) {
        if (poly(0, j) < poly(0, start) ||
            (poly(0, j) == poly(0, start) && poly(1, j) < poly(1, start))) {
            start = j;
        }
    }
    auto vertex = [&](int i) {
        return std::pair<double, double>(poly(0, i), poly(1, i));
    };
    bool reverse = false;
    for (int k = 1; k < n; ++k) {
        const auto forward = vertex((start + k) % n);
        const auto backward = vertex((start - k + n) % n);
        if (backward < forward) {
            reverse = true;
            break;
        }
        if (forward < backward) break;
    }
    Eigen::MatrixXd ordered(2, n);
    for (int k = 0; k < n; ++k) {
        ordered.col(k) = poly.col(reverse ? (start - k + n) % n : (start + k) % n);
    }
    poly.swap(ordered);
}

/// The positive labels of a call renumbered densely in ascending order (a
/// chunk keeps the global ids of its piece, possibly far above its own cell
/// count); the internal tables are sized by `n_cells`, and the original ids
/// come back at the end.
struct DenseLabels {
    const std::vector<int>* labels = nullptr;
    std::vector<int> dense;
    std::vector<int> raw_ids;
    int n_cells = 0;

    std::int64_t cell_id(int dense_cid) const {
        return raw_ids.empty() ? dense_cid : raw_ids[static_cast<std::size_t>(dense_cid - 1)];
    }
};

DenseLabels compress_labels(const std::vector<int>& cell_labels) {
    DenseLabels out;
    int lo = std::numeric_limits<int>::max();
    int hi = 0;
    for (int l : cell_labels) {
        if (l > 0) {
            lo = std::min(lo, l);
            hi = std::max(hi, l);
        }
    }
    if (hi <= 0) {
        out.labels = &cell_labels;
        return out;
    }
    const std::int64_t range64 = static_cast<std::int64_t>(hi) - lo + 1;
    if (range64 > std::numeric_limits<int>::max()) {
        throw std::length_error("cell polygon: the cell label range is too large");
    }
    const int range = static_cast<int>(range64);
    std::vector<int> remap(static_cast<std::size_t>(range), 0);
    for (int l : cell_labels) {
        if (l > 0) remap[static_cast<std::size_t>(l - lo)] = 1;
    }
    std::vector<int> raw_at;
    for (int j = 0; j < range; ++j) {
        if (!remap[static_cast<std::size_t>(j)]) continue;
        raw_at.push_back(lo + j);
        remap[static_cast<std::size_t>(j)] = static_cast<int>(raw_at.size());
    }
    out.n_cells = static_cast<int>(raw_at.size());
    if (lo == 1 && out.n_cells == hi) {
        out.labels = &cell_labels;
    } else {
        out.dense.resize(cell_labels.size());
        for (std::size_t i = 0; i < cell_labels.size(); ++i) {
            const int l = cell_labels[i];
            out.dense[i] = l > 0 ? remap[static_cast<std::size_t>(l - lo)] : 0;
        }
        out.labels = &out.dense;
        out.raw_ids = std::move(raw_at);
    }
    return out;
}

/// The polygon of a cell that has no free-form one: its bounding box, padded
/// by the offset, so that the segmentation CSV and the polygons agree and
/// Xenium Ranger accepts the import.
Eigen::MatrixXd padded_bbox_polygon(Eigen::Vector2d lo, Eigen::Vector2d hi, double offset) {
    const double pad = std::max(offset, 1e-6);
    lo.array() -= pad;
    hi.array() += pad;
    Eigen::MatrixXd poly(2, 4);
    poly << lo.x(), hi.x(), hi.x(), lo.x(),
            lo.y(), lo.y(), hi.y(), hi.y();
    return poly;
}

/// `offset_rel` times the mean nearest-neighbour distance of the rows: the
/// padding of a cell's fallback polygon. Computed only when a cell needs it.
template<class IdxT = NarrowMoleculeIndex>
double mean_nn_offset(const Eigen::MatrixXd& pos2d, double offset_rel) {
    const std::vector<double> nn_dists = knn_kth_distances<IdxT>(pos2d, 2, 1);
    return std::accumulate(nn_dists.begin(), nn_dists.end(), 0.0) /
           static_cast<double>(pos2d.cols()) * offset_rel;
}

std::string format_double(double x) {
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(6);
    oss << x;
    std::string s = oss.str();
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s.empty() ? "0" : s;
}

/// Columns `ids` of `mat`; the IDs are molecule IDs (template on the run's type).
template<class IdxT>
Eigen::MatrixXd subset_columns(const Eigen::MatrixXd& mat, const std::vector<IdxT>& ids) {
    Eigen::MatrixXd out(mat.rows(), static_cast<Eigen::Index>(ids.size()));
    const std::int64_t n = static_cast<std::int64_t>(ids.size());
    for (std::int64_t i = 0; i < n; ++i) {
        out.col(i) = mat.col(ids[static_cast<std::size_t>(i)]);
    }
    return out;
}

/// The bounding box of every cell from the cell's molecule ids (one pass over
/// the rows, in cell order).
template<class IdxT>
std::vector<BBox> boundary_boxes_per_cell(
    const Eigen::MatrixXd& pos_data,
    const std::vector<std::vector<IdxT>>& ids_per_cell
) {
    const int max_label = static_cast<int>(ids_per_cell.size());
    std::vector<BBox> bboxes(max_label, {
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()
    });

    for (int cid = 0; cid < max_label; ++cid) {
        const auto& ids = ids_per_cell[static_cast<std::size_t>(cid)];
        if (ids.empty()) continue;
        for (IdxT idx : ids) {
            const double x = pos_data(0, idx);
            const double y = pos_data(1, idx);
            bboxes[cid][0] = std::min(bboxes[cid][0], x);
            bboxes[cid][1] = std::max(bboxes[cid][1], x);
            bboxes[cid][2] = std::min(bboxes[cid][2], y);
            bboxes[cid][3] = std::max(bboxes[cid][3], y);
        }
    }

    return bboxes;
}

int get_n_points_in_triangle(const Eigen::MatrixXd& points, const Eigen::Matrix<double, 2, 3>& tri) {
    if (points.cols() == 0) return 0;

    const Eigen::Vector2d a = tri.col(0);
    const Eigen::Vector2d v0 = tri.col(2) - a;
    const Eigen::Vector2d v1 = tri.col(1) - a;

    const double dot00 = v0.dot(v0);
    const double dot01 = v0.dot(v1);
    const double dot11 = v1.dot(v1);
    const double denom = dot00 * dot11 - dot01 * dot01;
    if (std::abs(denom) < 1e-12) return 0;
    const double inv_denom = 1.0 / denom;

    int n_inner = 0;
    for (int i = 0; i < points.cols(); ++i) {
        const Eigen::Vector2d v2 = points.col(i) - a;
        const double dot02 = v0.dot(v2);
        const double dot12 = v1.dot(v2);
        const double u = (dot11 * dot02 - dot01 * dot12) * inv_denom;
        const double v = (dot00 * dot12 - dot01 * dot02) * inv_denom;
        if ((u >= 0.0) && (v >= 0.0) && (u + v < 1.0)) {
            ++n_inner;
        }
    }
    return n_inner;
}

std::vector<Triangle> extract_triangle_verts(CgalDelaunay& dt) {
    std::vector<Triangle> triangles;
    triangles.reserve(static_cast<size_t>(dt.number_of_faces()));
    for (auto fit = dt.finite_faces_begin(); fit != dt.finite_faces_end(); ++fit) {
        triangles.push_back({fit->vertex(0)->info(), fit->vertex(1)->info(), fit->vertex(2)->info()});
    }
    return triangles;
}

} // namespace

namespace internal {

std::vector<Edge> find_border_without_admixture(
    const std::vector<Triangle>& triangles,
    const Eigen::MatrixXd& pos_data,
    const Eigen::MatrixXd& non_cell_pos,
    int max_iters
) {
    const int n_tri = static_cast<int>(triangles.size());
    // The unique edges of the triangulation in sorted order and, per triangle,
    // the three edge indices: the filter loop indexes the count arrays
    // directly instead of hashing every edge on every iteration.
    std::vector<Edge> all_edges;
    all_edges.reserve(static_cast<std::size_t>(n_tri) * 3);
    int max_vertex = -1;
    for (const auto& tri : triangles) {
        all_edges.push_back(canonical_edge(tri[0], tri[1]));
        all_edges.push_back(canonical_edge(tri[1], tri[2]));
        all_edges.push_back(canonical_edge(tri[2], tri[0]));
        max_vertex = std::max({max_vertex, tri[0], tri[1], tri[2]});
    }
    std::vector<Edge> unique_edges = all_edges;
    std::sort(unique_edges.begin(), unique_edges.end());
    unique_edges.erase(std::unique(unique_edges.begin(), unique_edges.end()), unique_edges.end());

    std::vector<std::array<int, 3>> edge_ids(static_cast<std::size_t>(n_tri));
    std::vector<int> edge_counts(unique_edges.size(), 0);
    for (int i = 0; i < n_tri; ++i) {
        for (int k = 0; k < 3; ++k) {
            const int id = static_cast<int>(
                std::lower_bound(unique_edges.begin(), unique_edges.end(),
                                 all_edges[static_cast<std::size_t>(i) * 3 + static_cast<std::size_t>(k)]) -
                unique_edges.begin());
            edge_ids[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = id;
            ++edge_counts[static_cast<std::size_t>(id)];
        }
    }

    std::vector<int> n_borders_per_node(static_cast<std::size_t>(std::max(max_vertex + 1, 0)), 0);
    for (std::size_t id = 0; id < unique_edges.size(); ++id) {
        if (edge_counts[id] != 1) continue;
        ++n_borders_per_node[static_cast<std::size_t>(unique_edges[id].first)];
        ++n_borders_per_node[static_cast<std::size_t>(unique_edges[id].second)];
    }

    std::vector<char> excluded(static_cast<std::size_t>(n_tri), 0);
    // The admixture test of a triangle depends only on the triangle's corners,
    // which do not move between the iterations: compute it once per triangle.
    std::vector<signed char> n_admix_per_tri(static_cast<std::size_t>(n_tri), -1);
    for (int iter = 0; iter < max_iters; ++iter) {
        bool converged = true;
        for (int i = 0; i < n_tri; ++i) {
            if (excluded[static_cast<std::size_t>(i)]) continue;
            const auto& ids = edge_ids[static_cast<std::size_t>(i)];

            const int n_borders = (edge_counts[static_cast<std::size_t>(ids[0])] == 1) +
                                  (edge_counts[static_cast<std::size_t>(ids[1])] == 1) +
                                  (edge_counts[static_cast<std::size_t>(ids[2])] == 1);
            if (n_borders == 0) continue;
            if (n_borders > 1) continue;

            if (n_admix_per_tri[static_cast<std::size_t>(i)] < 0) {
                Eigen::Matrix<double, 2, 3> tri_pts;
                tri_pts.col(0) = pos_data.col(triangles[static_cast<std::size_t>(i)][0]);
                tri_pts.col(1) = pos_data.col(triangles[static_cast<std::size_t>(i)][1]);
                tri_pts.col(2) = pos_data.col(triangles[static_cast<std::size_t>(i)][2]);
                const int n_admix = get_n_points_in_triangle(non_cell_pos, tri_pts);
                n_admix_per_tri[static_cast<std::size_t>(i)] = static_cast<signed char>(
                    std::min(n_admix, 127));
            }
            if (n_admix_per_tri[static_cast<std::size_t>(i)] <= 0) continue;

            bool skip = false;
            for (int k = 0; k < 3; ++k) {
                const int id = ids[static_cast<std::size_t>(k)];
                if (edge_counts[static_cast<std::size_t>(id)] != 2) continue;
                const Edge& e = unique_edges[static_cast<std::size_t>(id)];
                const bool both_have_other_border_edges =
                    (n_borders_per_node[static_cast<std::size_t>(e.first)] == 2) &&
                    (n_borders_per_node[static_cast<std::size_t>(e.second)] == 2);
                if (both_have_other_border_edges) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;

            converged = false;
            excluded[static_cast<std::size_t>(i)] = 1;
            for (int k = 0; k < 3; ++k) {
                const int id = ids[static_cast<std::size_t>(k)];
                const Edge& e = unique_edges[static_cast<std::size_t>(id)];
                const int new_count = --edge_counts[static_cast<std::size_t>(id)];
                if (new_count == 0) {
                    --n_borders_per_node[static_cast<std::size_t>(e.first)];
                    --n_borders_per_node[static_cast<std::size_t>(e.second)];
                } else if (new_count == 1) {
                    ++n_borders_per_node[static_cast<std::size_t>(e.first)];
                    ++n_borders_per_node[static_cast<std::size_t>(e.second)];
                }
            }
        }

        if (converged) break;
        if (iter == max_iters - 1) {
            spdlog::warn("Polygon filtering did not converge within {} iterations", max_iters);
        }
    }

    std::vector<Edge> border_edges;
    for (std::size_t id = 0; id < unique_edges.size(); ++id) {
        if (edge_counts[id] == 1) border_edges.push_back(unique_edges[id]);
    }
    return border_edges;
}

std::vector<int> border_edges_to_poly(const std::vector<Edge>& border_edges, int max_border_len) {
    if (border_edges.size() <= 2) return {};

    int max_vertex = -1;
    for (const auto& [a, b] : border_edges) max_vertex = std::max({max_vertex, a, b});
    std::vector<std::pair<int, int>> adjacency(static_cast<std::size_t>(std::max(max_vertex + 1, 0)),
                                               {-1, -1});
    auto add_neighbour = [&](int v, int other) {
        auto& a = adjacency[static_cast<std::size_t>(v)];
        if (a.first < 0) a.first = other;
        else a.second = other;
    };
    for (const auto& [a, b] : border_edges) {
        add_neighbour(a, b);
        add_neighbour(b, a);
    }

    int start = -1;
    for (int v = 0; v <= max_vertex; ++v) {
        if (adjacency[static_cast<std::size_t>(v)].first >= 0) {
            start = v;
            break;
        }
    }
    if (start < 0) return {};
    int cur = start;
    int prev = -1;

    std::vector<int> poly;
    poly.reserve(border_edges.size() + 1);
    poly.push_back(start);

    for (int iter = 0; iter < max_border_len; ++iter) {
        const auto [a, b] = adjacency[static_cast<std::size_t>(cur)];
        const int next = (a == prev) ? b : a;
        if (next < 0) return {};
        prev = cur;
        cur = next;
        if (cur == start) {
            return poly;
        }
        poly.push_back(cur);
    }

    spdlog::warn("Could not build a polygon border of size {}", border_edges.size());
    return {};
}

} // namespace internal

namespace {

template<class IdxT>
PolygonCollection build_polygons_for_cells(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& cell_labels,
    double offset_rel
) {
    const std::int64_t n = static_cast<std::int64_t>(pos_data.cols());
    if (n < 3) return {};

    // Cell labels are 32-bit by design; a slide has far fewer cells than 2^31.
    // Renumber the labels present so the per-cell tables are sized by the
    // cells of this call, not by the largest id (a chunk's ids are its
    // piece's).
    const DenseLabels label_space = compress_labels(cell_labels);
    const std::vector<int>& labels = *label_space.labels;
    const int n_cells = label_space.n_cells;
    if (n_cells <= 0) return {};

    // Two-dimensional positions for the polygon stage. 2D data (the usual
    // case) is read in place: the caller hands over a matrix of its own.
    Eigen::MatrixXd pos2d_copy;
    if (pos_data.rows() != 2) pos2d_copy = pos_data.topRows(2);
    const Eigen::MatrixXd& pos2d = pos_data.rows() == 2 ? pos_data : pos2d_copy;
    double mean_nn_distance = 0.0;
    const Eigen::MatrixXd norm_pts = normalize_points(pos2d, nullptr, &mean_nn_distance);

    auto mids_per_cell = split_ids<IdxT>(labels, n_cells);
    auto bboxes = boundary_boxes_per_cell<IdxT>(pos2d, mids_per_cell);
    auto ids_per_bbox = internal::extract_ids_per_bbox<IdxT>(pos2d, bboxes);

    // The padding of the 1- and 2-molecule cells and of the bounding-box
    // fallback comes from the jitter's kNN above (`offset_rel` times its mean
    // second-nearest-neighbour distance), with no second kNN pass.
    const double offset = mean_nn_distance * offset_rel;

    // Free-form polygon of one cell; empty if the estimation fails.
    auto cell_polygon = [&](std::int64_t cid) -> Eigen::MatrixXd {
        const auto& cell_ids = mids_per_cell[cid - 1];
        if (cell_ids.size() == 1) {
            const Eigen::Vector2d p = pos2d.col(cell_ids[0]);
            Eigen::MatrixXd poly(2, 4);
            poly.col(0) = p + Eigen::Vector2d(offset, 0.0);
            poly.col(1) = p + Eigen::Vector2d(-offset, 0.0);
            poly.col(2) = p + Eigen::Vector2d(0.0, offset);
            poly.col(3) = p + Eigen::Vector2d(0.0, -offset);
            return poly;
        }
        if (cell_ids.size() == 2) {
            const Eigen::Vector2d p1 = pos2d.col(cell_ids[0]);
            const Eigen::Vector2d p2 = pos2d.col(cell_ids[1]);
            const Eigen::Vector2d center = (p1 + p2) / 2.0;
            Eigen::MatrixXd poly(2, 4);
            poly.col(0) = p1;
            poly.col(1) = p2;
            poly.col(2) = center + Eigen::Vector2d(offset, 0.0);
            poly.col(3) = center + Eigen::Vector2d(-offset, 0.0);
            return poly;
        }

        const auto& mids = ids_per_bbox[static_cast<std::size_t>(cid - 1)];
        if (mids.empty()) return {};

        const Eigen::MatrixXd bbox_pos = subset_columns<IdxT>(pos2d, mids);
        const Eigen::MatrixXd bbox_norm = subset_columns<IdxT>(norm_pts, mids);

        // Local (bbox) positions: bounded by the cell's bounding box.
        const std::int64_t n_bbox = static_cast<std::int64_t>(mids.size());
        std::vector<int> bbox_labels(static_cast<std::size_t>(n_bbox));
        std::int64_t n_cell_pts = 0;
        for (std::int64_t i = 0; i < n_bbox; ++i) {
            bbox_labels[static_cast<std::size_t>(i)] =
                labels[static_cast<std::size_t>(mids[static_cast<std::size_t>(i)])];
            n_cell_pts += (bbox_labels[static_cast<std::size_t>(i)] == cid);
        }
        if (n_cell_pts < 3) return {};

        std::vector<CgalPointWithInfo> cell_points;
        cell_points.reserve(static_cast<std::size_t>(n_cell_pts));
        std::vector<int> non_cell_ids;
        non_cell_ids.reserve(static_cast<std::size_t>(n_bbox - n_cell_pts));

        for (std::int64_t i = 0; i < n_bbox; ++i) {
            if (bbox_labels[static_cast<std::size_t>(i)] == cid) {
                cell_points.push_back({CgalPoint(bbox_norm(0, i), bbox_norm(1, i)),
                                       static_cast<int>(i)});
            } else {
                non_cell_ids.push_back(static_cast<int>(i));
            }
        }

        CgalDelaunay dt;
        dt.insert(cell_points.begin(), cell_points.end());
        auto triangles = extract_triangle_verts(dt);
        if (triangles.empty()) return {};

        Eigen::MatrixXd non_cell_pos(2, static_cast<Eigen::Index>(non_cell_ids.size()));
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(non_cell_ids.size()); ++i) {
            non_cell_pos.col(i) = bbox_pos.col(non_cell_ids[static_cast<std::size_t>(i)]);
        }

        auto border_edges = internal::find_border_without_admixture(triangles, bbox_pos, non_cell_pos);
        return subset_columns<int>(bbox_pos, internal::border_edges_to_poly(border_edges));
    };

    auto bbox_polygon = [&](std::int64_t cid) {
        const Eigen::MatrixXd pts =
            subset_columns<IdxT>(pos2d, mids_per_cell[static_cast<std::size_t>(cid - 1)]);
        return padded_bbox_polygon(pts.rowwise().minCoeff(), pts.rowwise().maxCoeff(), offset);
    };

    std::vector<Eigen::MatrixXd> polygons_by_cell(static_cast<std::size_t>(n_cells));
    parallel_for(1, n_cells + 1, 32, [&](std::int64_t cid) {
        if (mids_per_cell[static_cast<std::size_t>(cid - 1)].empty()) return;
        polygons_by_cell[static_cast<std::size_t>(cid - 1)] = cell_polygon(cid);
    });
    // The cells whose estimation failed keep the padded bounding box (every
    // cell with a molecule needs a polygon).
    for (int cid = 1; cid <= n_cells; ++cid) {
        if (mids_per_cell[static_cast<std::size_t>(cid - 1)].empty()) continue;
        if (polygons_by_cell[static_cast<std::size_t>(cid - 1)].cols() >= 3) continue;
        polygons_by_cell[static_cast<std::size_t>(cid - 1)] = bbox_polygon(cid);
    }

    PolygonCollection polygons;
    polygons.reserve(static_cast<std::size_t>(n_cells));
    for (int cid = 1; cid <= n_cells; ++cid) {
        if (polygons_by_cell[static_cast<std::size_t>(cid - 1)].cols() == 0) continue;
        CellPolygon entry;
        entry.cell = label_space.cell_id(cid);
        entry.polygon = std::move(polygons_by_cell[static_cast<std::size_t>(cid - 1)]);
        canonicalize_polygon(entry.polygon);
        polygons.push_back(std::move(entry));
    }

    return polygons;
}

// ---------------------------------------------------------------------------
// Partition polygons
//
// One Delaunay triangulation of all molecules of the slice (plus a far frame
// of background points) is cut into labelled regions: every edge between
// vertices of different labels (cell ids; 0 = noise, frame and helper points)
// carries one crossing point strictly inside the edge, and every triangle is
// split along the segments that join its crossing points (two labels), or
// that join them to an interior junction point (three labels). The pieces
// tile the triangle whatever the crossing positions are, so the regions of
// different cells never overlap, for any labelling of the vertices.
//
// - Triangles that touch a cell and have an edge longer than the gap limit
//   are fanned around a background centroid (long cell edges are cut at the
//   midpoint), so a cell does not bridge empty gaps and ends close to its
//   outer molecules.
// - For drawing only, the vertex labels may pass a majority filter first, so
//   boundaries do not zigzag around single molecules of the neighbour.
// - Each cell keeps the outer boundary of its piece with most molecules;
//   holes are filled. A hole that holds another cell is first opened to the
//   outside by turning a shortest corridor of the cell's vertices into
//   background, so the filled polygon cannot cover the other cell.
// - Smoothing never leaves the triangles a boundary runs through: crossing
//   points slide along their edges, and every boundary chain (shared by the
//   two cells on its sides) is simplified, smoothed and corner-cut once,
//   accepting only segments that cross the chain's edges in order inside
//   their allowed part (see Chains).
// ---------------------------------------------------------------------------

namespace partition {

using FaceBaseWithInfo = CGAL::Triangulation_face_base_with_info_2<int, CgalKernel>;
using Tds = CGAL::Triangulation_data_structure_2<CgalVertexBase, FaceBaseWithInfo>;
using Delaunay = CGAL::Delaunay_triangulation_2<CgalKernel, Tds>;

using Tri = std::array<int, 3>;

struct Mesh {
    std::vector<Eigen::Vector2d> pts;
    std::vector<int> lab;        // 0 = background
    std::vector<int> n_mol;      // molecules of the vertex label at the vertex
    std::vector<Tri> tri;        // counter-clockwise; edge i = (tri[i], tri[i+1])
    std::vector<Tri> nbr;        // triangle across edge i, -1 at the hull
};

inline int next3(int i) { return i == 2 ? 0 : i + 1; }
inline int prev3(int i) { return i == 0 ? 2 : i - 1; }

// Vertex adjacency of the mesh (CSR), built once for the two label passes
// below. The offsets are 64-bit: their 32-bit sum is what wrapped above about
// 358 M molecules, and `check_partition_polygon_size` bounds it below that.
struct VertexAdjacency {
    std::vector<std::int64_t> off;  // n_vert + 1 offsets
    std::vector<int> adj;           // the next vertex of every triangle corner
};

VertexAdjacency vertex_adjacency(const Mesh& m) {
    VertexAdjacency a;
    const std::size_t n_vert = m.pts.size();
    a.off.assign(n_vert + 1, 0);
    for (const auto& tr : m.tri) for (int i = 0; i < 3; ++i) a.off[static_cast<std::size_t>(tr[i]) + 1]++;
    for (std::size_t v = 0; v < n_vert; ++v) a.off[v + 1] += a.off[v];
    a.adj.resize(static_cast<std::size_t>(a.off[n_vert]));
    std::vector<std::int64_t> fill(a.off.begin(), a.off.end() - 1);
    for (const auto& tr : m.tri) {
        for (int i = 0; i < 3; ++i) a.adj[static_cast<std::size_t>(fill[tr[i]]++)] = tr[next3(i)];
    }
    return a;
}

int mirror_edge(const Mesh& m, int t, int i) {
    const int n = m.nbr[t][i];
    const int u = m.tri[t][i];
    for (int j = 0; j < 3; ++j) {
        if (m.tri[n][j] == m.tri[t][next3(i)] && m.tri[n][next3(j)] == u) return j;
    }
    return -1; // GCOVR_EXCL_LINE: unreachable for a valid triangulation
}

// Delaunay triangulation of the molecules with a background frame around them.
struct BaseTriangulation {
    Mesh mesh;
    double gap = 1.0;            // gap limit L
};

BaseTriangulation triangulate(const Eigen::MatrixXd& pos2d, const std::vector<int>& labels,
                              double gap_factor) {
    BaseTriangulation out;
    const int n = static_cast<int>(pos2d.cols());
    std::vector<CgalPoint> points(n);
    for (int i = 0; i < n; ++i) points[i] = CgalPoint(pos2d(0, i), pos2d(1, i));

    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    using SortTraits = CGAL::Spatial_sort_traits_adapter_2<
        CgalKernel, CGAL::Pointer_property_map<CgalPoint>::type>;
    // Explicit Hilbert order with hinted insertion, so that the triangulation
    // numbering depends on the input only and every duplicate point records
    // its vertex.
    CGAL::hilbert_sort(order.begin(), order.end(), SortTraits(CGAL::make_property_map(points)));

    Delaunay dt;
    // `mol_vertex[i]` is the vertex of molecule i (duplicates share one vertex).
    std::vector<int> mol_vertex(n, -1);
    Delaunay::Face_handle hint;
    int n_vert = 0;
    for (std::size_t idx : order) {
        const auto n_before = dt.number_of_vertices();
        auto vh = dt.insert(points[idx], hint);
        if (dt.number_of_vertices() != n_before) vh->info() = n_vert++;
        mol_vertex[idx] = vh->info();
        hint = vh->face();
    }

    // Vertex labels: a position shared by several molecules belongs to the
    // cell with most molecules there (ties: smaller id), noise if none.
    Mesh& m = out.mesh;
    m.lab.assign(n_vert, 0);
    m.n_mol.assign(n_vert, 0);
    {
        std::vector<int> n_at(n_vert, 0);
        for (int i = 0; i < n; ++i) n_at[mol_vertex[i]]++;
        std::vector<std::pair<int, int>> shared; // (vertex, label)
        for (int i = 0; i < n; ++i) {
            const int v = mol_vertex[i];
            if (n_at[v] == 1) {
                m.lab[v] = std::max(labels[i], 0);
                m.n_mol[v] = 1;
            } else {
                shared.push_back({v, std::max(labels[i], 0)});
            }
        }
        std::sort(shared.begin(), shared.end());
        for (size_t b = 0; b < shared.size();) {
            const int v = shared[b].first;
            int best_lab = 0, best_n = 0;
            size_t e = b;
            while (e < shared.size() && shared[e].first == v) {
                size_t f = e;
                while (f < shared.size() && shared[f] == shared[e]) ++f;
                const int l = shared[e].second, cnt = static_cast<int>(f - e);
                if (l > 0 && cnt > best_n) { best_lab = l; best_n = cnt; }
                if (best_lab == 0 && l == 0) best_n = std::max(best_n, cnt);
                e = f;
            }
            m.lab[v] = best_lab;
            m.n_mol[v] = best_n;
            b = e;
        }
    }

    // Gap limit: a multiple of the median length of edges inside cells,
    // sampled at every fourth vertex. CGAL's internal face order varies
    // between runs, so nothing here may depend on it.
    std::vector<Delaunay::Vertex_handle> handles(n_vert);
    for (auto v = dt.finite_vertices_begin(); v != dt.finite_vertices_end(); ++v) handles[v->info()] = v;
    std::vector<double> lens;
    std::vector<double> all_lens;
    for (int vi = 0; vi < n_vert; vi += 4) {
        const auto v = handles[vi];
        auto c = dt.incident_vertices(v), done = c;
        if (c == nullptr) continue;
        do {
            if (dt.is_infinite(c)) continue;
            const double len = std::sqrt(CGAL::to_double(CGAL::squared_distance(v->point(), c->point())));
            const int la = m.lab[vi], lb = m.lab[c->info()];
            if (la > 0 && la == lb) lens.push_back(len);
            all_lens.push_back(len);
        } while (++c != done);
    }
    if (lens.empty()) lens.swap(all_lens);
    double med = lens.empty() ? 1.0 : upper_median(std::move(lens));
    if (!(med > 0.0)) med = 1.0;
    out.gap = gap_factor * med;

    // Background frame, far enough to make every edge to it a long edge.
    double xmin = pos2d.row(0).minCoeff(), xmax = pos2d.row(0).maxCoeff();
    double ymin = pos2d.row(1).minCoeff(), ymax = pos2d.row(1).maxCoeff();
    const double margin = 2.0 * out.gap + 1e-6 * std::max({1.0, xmax - xmin, ymax - ymin});
    xmin -= margin; xmax += margin; ymin -= margin; ymax += margin;
    const double xm = 0.5 * (xmin + xmax), ym = 0.5 * (ymin + ymax);
    const std::array<std::array<double, 2>, 8> frame = {{
        {xmin, ymin}, {xm, ymin}, {xmax, ymin}, {xmax, ym},
        {xmax, ymax}, {xm, ymax}, {xmin, ymax}, {xmin, ym}}};
    for (const auto& p : frame) {
        auto vh = dt.insert(CgalPoint(p[0], p[1]));
        vh->info() = n_vert++;
        m.lab.push_back(0);
        m.n_mol.push_back(0);
    }

    m.pts.resize(n_vert);
    for (auto v = dt.finite_vertices_begin(); v != dt.finite_vertices_end(); ++v) {
        m.pts[v->info()] = Eigen::Vector2d(v->point().x(), v->point().y());
    }
    // Faces in canonical order: rotated to start at their smallest vertex
    // and sorted by vertex ids.
    std::vector<Tri> faces;
    std::vector<Tri> face_nbr;
    faces.reserve(dt.number_of_faces());
    int n_faces = 0;
    for (auto f = dt.finite_faces_begin(); f != dt.finite_faces_end(); ++f) {
        f->info() = n_faces++;
        Tri tr{f->vertex(0)->info(), f->vertex(1)->info(), f->vertex(2)->info()};
        const int r = tr[0] < tr[1] ? (tr[0] < tr[2] ? 0 : 2) : (tr[1] < tr[2] ? 1 : 2);
        faces.push_back({tr[r], tr[(r + 1) % 3], tr[(r + 2) % 3]});
    }
    face_nbr.resize(n_faces);
    for (auto f = dt.finite_faces_begin(); f != dt.finite_faces_end(); ++f) {
        const int t = f->info();
        for (int i = 0; i < 3; ++i) {
            // Edge i starts at faces[t][i]; CGAL's neighbor(j) is opposite vertex j.
            int j = 0;
            while (f->vertex(j)->info() != faces[t][i]) ++j;
            const auto nf = f->neighbor((j + 2) % 3);
            face_nbr[t][i] = dt.is_infinite(nf) ? -1 : nf->info();
        }
    }
    dt.clear();
    std::vector<int> by_first(n_vert + 1, 0);
    for (const auto& tr : faces) by_first[tr[0] + 1]++;
    for (int v = 0; v < n_vert; ++v) by_first[v + 1] += by_first[v];
    std::vector<int> order_f(n_faces), new_index(n_faces);
    {
        std::vector<int> pos(by_first.begin(), by_first.end() - 1);
        for (int t = 0; t < n_faces; ++t) order_f[pos[faces[t][0]]++] = t;
    }
    for (int v = 0; v < n_vert; ++v) {
        std::sort(order_f.begin() + by_first[v], order_f.begin() + by_first[v + 1],
                  [&](int a, int b) { return faces[a] < faces[b]; });
    }
    for (int k = 0; k < n_faces; ++k) new_index[order_f[k]] = k;
    m.tri.resize(n_faces);
    m.nbr.resize(n_faces);
    for (int k = 0; k < n_faces; ++k) {
        const int t = order_f[k];
        m.tri[k] = faces[t];
        for (int i = 0; i < 3; ++i) m.nbr[k][i] = face_nbr[t][i] < 0 ? -1 : new_index[face_nbr[t][i]];
    }
    return out;
}

// Majority filter of the vertex labels over the Delaunay neighbours closer
// than `gap`, for drawing only: a molecule vertex takes the label that most
// of its neighbourhood (itself counted `self_weight` times) carries. A cell
// left without any of its own vertices gets all of them back; this only
// resets vertices to their own labels, so no other cell disappears with it.
void smooth_labels(Mesh& m, double gap, int iterations, double self_weight) {
    if (iterations <= 0) return;
    const std::int64_t n_vert = static_cast<std::int64_t>(m.pts.size());
    const double gap2 = gap * gap;
    const VertexAdjacency nb = vertex_adjacency(m);
    const std::vector<int> orig = m.lab;
    std::vector<int> next(static_cast<std::size_t>(n_vert));
    for (int it = 0; it < iterations; ++it) {
        parallel_for(0, n_vert, 4096, [&](std::int64_t v) {
            next[static_cast<std::size_t>(v)] = m.lab[static_cast<std::size_t>(v)];
            if (m.n_mol[static_cast<std::size_t>(v)] == 0) return;
            std::array<std::pair<int, double>, 32> tally;
            int n_t = 0;
            auto add = [&](int l, double w) {
                for (int k = 0; k < n_t; ++k) if (tally[k].first == l) { tally[k].second += w; return; }
                if (n_t < 32) tally[n_t++] = {l, w};
            };
            add(m.lab[static_cast<std::size_t>(v)], self_weight);
            for (std::int64_t k = nb.off[static_cast<std::size_t>(v)];
                 k < nb.off[static_cast<std::size_t>(v) + 1]; ++k) {
                const int u = nb.adj[static_cast<std::size_t>(k)];
                if (m.n_mol[static_cast<std::size_t>(u)] == 0 ||
                    (m.pts[static_cast<std::size_t>(u)] - m.pts[static_cast<std::size_t>(v)]).squaredNorm() > gap2) {
                    continue;
                }
                add(m.lab[static_cast<std::size_t>(u)], 1.0);
            }
            int best = 0;
            for (int k = 1; k < n_t; ++k) if (tally[k].second > tally[best].second) best = k;
            next[static_cast<std::size_t>(v)] = tally[best].first;
        });
        m.lab.swap(next);
    }
    int max_label = 0;
    for (int l : orig) max_label = std::max(max_label, l);
    std::vector<std::uint8_t> present(static_cast<std::size_t>(max_label) + 1, 0);
    for (std::int64_t v = 0; v < n_vert; ++v) {
        const std::size_t iv = static_cast<std::size_t>(v);
        if (orig[iv] > 0 && m.lab[iv] == orig[iv]) present[static_cast<std::size_t>(orig[iv])] = 1;
    }
    for (std::int64_t v = 0; v < n_vert; ++v) {
        const std::size_t iv = static_cast<std::size_t>(v);
        if (orig[iv] > 0 && !present[static_cast<std::size_t>(orig[iv])]) m.lab[iv] = orig[iv];
    }
}

// Envelope of a cell (`compact` style): the convex hull of its molecules
// grown by a margin with rounded joins, as a counter-clockwise polygon. It
// only bounds where the cell's crossing points may go; the partition itself
// keeps the cells apart.
struct Envelopes {
    std::vector<int> off;                 // cell id c: [off[c - 1], off[c])
    std::vector<Eigen::Vector2d> pts;     // vertex j
    std::vector<Eigen::Vector2d> nrm;     // outward normal of edge (j, j + 1)

    bool empty(int cell) const { return off[cell - 1] == off[cell]; }
    bool contains(int cell, const Eigen::Vector2d& x) const {
        for (int j = off[cell - 1]; j < off[cell]; ++j) {
            if (nrm[j].dot(x - pts[j]) > 0.0) return false;
        }
        return !empty(cell);
    }
    // Fraction of the segment a -> b at which it leaves the envelope; 0 if
    // `a` is outside it.
    double exit(int cell, const Eigen::Vector2d& a, const Eigen::Vector2d& b) const {
        if (empty(cell)) return 1.0;
        const Eigen::Vector2d d = b - a;
        double t = std::numeric_limits<double>::infinity();
        for (int j = off[cell - 1]; j < off[cell]; ++j) {
            const double num = nrm[j].dot(pts[j] - a);
            if (num < 0.0) return 0.0;
            const double den = nrm[j].dot(d);
            if (den > 0.0) t = std::min(t, num / den);
        }
        return t;
    }
};

// Margin: `margin_factor` times the cell's molecule spacing (median over its
// molecules of the mean length of their edges to the same cell), at least
// the slice median and at most the gap limit.
Envelopes build_envelopes(const Eigen::MatrixXd& pos2d, const std::vector<int>& labels,
                          const Mesh& base, int max_label, double edge_len, double gap,
                          double margin_factor) {
    const int n_vert = static_cast<int>(base.lab.size());
    std::vector<float> sum(n_vert, 0.0f);
    std::vector<int> cnt(n_vert, 0);
    for (const auto& tr : base.tri) {
        for (int i = 0; i < 3; ++i) {
            const int u = tr[i], v = tr[next3(i)];
            if (base.lab[u] <= 0 || base.lab[u] != base.lab[v]) continue;
            sum[u] += static_cast<float>((base.pts[u] - base.pts[v]).norm());
            cnt[u]++;
        }
    }
    auto ids = split_ids(labels, max_label);
    std::vector<std::vector<int>> verts(max_label);
    for (int v = 0; v < n_vert; ++v) if (base.lab[v] > 0 && cnt[v] > 0) verts[base.lab[v] - 1].push_back(v);

    std::vector<std::vector<Eigen::Vector2d>> polys(max_label);
    parallel_for(0, max_label, 64, [&](std::int64_t c) {
        if (ids[c].empty()) return;
        std::vector<double> sp;
        for (int v : verts[c]) sp.push_back(sum[v] / cnt[v]);
        double spacing = edge_len;
        if (!sp.empty()) spacing = std::clamp(upper_median(std::move(sp)), edge_len, gap);
        const double margin = margin_factor * spacing;
        std::vector<CgalPoint> pts, hull;
        for (int i : ids[c]) pts.emplace_back(pos2d(0, i), pos2d(1, i));
        CGAL::convex_hull_2(pts.begin(), pts.end(), std::back_inserter(hull));
        const int k = static_cast<int>(hull.size());
        auto& out = polys[c];
        auto arc = [&](const Eigen::Vector2d& h, double a0, double a1) {
            const int steps = std::max(1, static_cast<int>(std::ceil((a1 - a0) / (M_PI / 6.0))));
            for (int s = 0; s <= steps; ++s) {
                const double a = a0 + (a1 - a0) * s / steps;
                out.push_back(h + margin * Eigen::Vector2d(std::cos(a), std::sin(a)));
            }
        };
        if (k == 1) {
            const Eigen::Vector2d h(hull[0].x(), hull[0].y());
            arc(h, 0.0, 2.0 * M_PI * 11.0 / 12.0);
            return;
        }
        for (int i = 0; i < k; ++i) {
            const Eigen::Vector2d hp(hull[(i + k - 1) % k].x(), hull[(i + k - 1) % k].y());
            const Eigen::Vector2d h(hull[i].x(), hull[i].y());
            const Eigen::Vector2d hn(hull[(i + 1) % k].x(), hull[(i + 1) % k].y());
            const Eigen::Vector2d d_in = h - hp, d_out = hn - h;
            const double a0 = std::atan2(-d_in.x(), d_in.y());
            double a1 = std::atan2(-d_out.x(), d_out.y());
            while (a1 < a0) a1 += 2.0 * M_PI;
            arc(h, a0, a1);
        }
    });

    Envelopes env;
    env.off.assign(max_label + 1, 0);
    for (int c = 0; c < max_label; ++c) env.off[c + 1] = env.off[c] + static_cast<int>(polys[c].size());
    env.pts.resize(env.off[max_label]);
    env.nrm.resize(env.off[max_label]);
    parallel_for(0, max_label, 256, [&](std::int64_t c) {
        const auto& pl = polys[c];
        const int k = static_cast<int>(pl.size());
        for (int j = 0; j < k; ++j) {
            const Eigen::Vector2d d = pl[(j + 1) % k] - pl[j];
            env.pts[env.off[c] + j] = pl[j];
            env.nrm[env.off[c] + j] = Eigen::Vector2d(d.y(), -d.x());
        }
    });
    return env;
}

// Noise molecules inside the envelope of exactly one neighbouring cell join
// that cell for drawing, so they do not dent it.
void absorb_noise(Mesh& m, const Envelopes& env) {
    const std::int64_t n_vert = static_cast<std::int64_t>(m.pts.size());
    const VertexAdjacency nb = vertex_adjacency(m);
    std::vector<int> next(m.lab);
    parallel_for(0, n_vert, 4096, [&](std::int64_t v) {
        const std::size_t iv = static_cast<std::size_t>(v);
        if (m.lab[iv] != 0 || m.n_mol[iv] == 0) return;
        int found = 0, n_found = 0;
        for (std::int64_t k = nb.off[iv]; k < nb.off[iv + 1]; ++k) {
            const int l = m.lab[static_cast<std::size_t>(nb.adj[static_cast<std::size_t>(k)])];
            if (l <= 0 || l == found) continue;
            bool seen = false;
            for (std::int64_t k2 = nb.off[iv]; k2 < k; ++k2) {
                seen |= m.lab[static_cast<std::size_t>(nb.adj[static_cast<std::size_t>(k2)])] == l;
            }
            if (seen || !env.contains(l, m.pts[iv])) continue;
            found = l;
            ++n_found;
        }
        if (n_found == 1) next[iv] = found;
    });
    m.lab.swap(next);
}

// Splits every triangle that touches a cell and has an edge longer than `gap`:
// a fan around a background centroid, with long cell edges cut at the
// midpoint. Labels decide which triangles split, so this runs per labelling.
Mesh subdivide(const Mesh& base, double gap, const Envelopes* env) {
    const int n_tri = static_cast<int>(base.tri.size());
    const double gap2 = gap * gap;
    std::vector<int> void_idx(n_tri, -1);
    std::vector<std::uint8_t> split(n_tri, 0); // bit i: edge i is cut
    parallel_for(0, n_tri, 4096, [&](std::int64_t t) {
        const auto& tr = base.tri[t];
        const bool has_cell = base.lab[tr[0]] > 0 || base.lab[tr[1]] > 0 || base.lab[tr[2]] > 0;
        if (!has_cell) return;
        bool is_void = false;
        std::uint8_t bits = 0;
        for (int i = 0; i < 3; ++i) {
            const int u = tr[i], v = tr[next3(i)];
            const int lu = base.lab[u], lv = base.lab[v];
            bool cut = (base.pts[u] - base.pts[v]).squaredNorm() > gap2;
            if (env) {
                // Compact: a cell spans its own hull; two cells whose
                // envelopes do not meet along the edge leave a gap there.
                if (lu > 0 && lu == lv) cut = false;
                else if (lu > 0 && lv > 0 && lu != lv &&
                         env->exit(lu, base.pts[u], base.pts[v]) + env->exit(lv, base.pts[v], base.pts[u]) < 1.0) {
                    cut = true;
                }
            }
            if (!cut) continue;
            is_void = true;
            if (lu > 0 || lv > 0) bits |= static_cast<std::uint8_t>(1u << i);
        }
        if (is_void) { void_idx[t] = 1; split[t] = bits; }
    });

    Mesh m;
    m.pts = base.pts;
    m.lab = base.lab;
    m.n_mol = base.n_mol;
    std::vector<int> offset(n_tri + 1, 0);
    std::vector<int> voids;
    for (int t = 0; t < n_tri; ++t) {
        int cnt = 1;
        if (void_idx[t] >= 0) {
            void_idx[t] = static_cast<int>(voids.size());
            voids.push_back(t);
            cnt = 3 + __builtin_popcount(split[t]);
        }
        offset[t + 1] = offset[t] + cnt;
    }
    // Helper vertices: one centroid per split triangle, one midpoint per cut edge.
    std::vector<std::array<int, 4>> helper(voids.size()); // centroid, mid[3]
    for (size_t k = 0; k < voids.size(); ++k) {
        const int t = voids[k];
        const auto& tr = base.tri[t];
        helper[k][0] = static_cast<int>(m.pts.size());
        m.pts.push_back((base.pts[tr[0]] + base.pts[tr[1]] + base.pts[tr[2]]) / 3.0);
        for (int i = 0; i < 3; ++i) {
            helper[k][i + 1] = -1;
            if (!(split[t] >> i & 1u)) continue;
            const int nb = base.nbr[t][i];
            if (nb >= 0 && nb < t) continue; // the neighbour owns the midpoint
            helper[k][i + 1] = static_cast<int>(m.pts.size());
            m.pts.push_back(0.5 * (base.pts[tr[i]] + base.pts[tr[next3(i)]]));
        }
    }
    for (size_t k = 0; k < voids.size(); ++k) {
        const int t = voids[k];
        for (int i = 0; i < 3; ++i) {
            if (!(split[t] >> i & 1u) || helper[k][i + 1] >= 0) continue;
            const int nb = base.nbr[t][i];
            helper[k][i + 1] = helper[void_idx[nb]][mirror_edge(base, t, i) + 1];
        }
    }
    m.lab.resize(m.pts.size(), 0);
    m.n_mol.resize(m.pts.size(), 0);

    auto sub_first = [&](int t, int i) {
        int s = i;
        for (int j = 0; j < i; ++j) s += (split[t] >> j) & 1;
        return s;
    };
    // Final index of the triangle that holds the given half of edge i of t
    // (half: 0 = whole edge, 1 = the half at tri[i], 2 = the other half),
    // seen from the triangle across the edge.
    auto across = [&](int t, int i, int half) -> int {
        const int nb = base.nbr[t][i];
        if (nb < 0) return -1;
        if (void_idx[nb] < 0) return offset[nb];
        const int j = mirror_edge(base, t, i);
        const int base_sub = offset[nb] + sub_first(nb, j);
        return half == 1 ? base_sub + 1 : base_sub;
    };

    const int n_final = offset[n_tri];
    m.tri.resize(n_final);
    m.nbr.resize(n_final);
    parallel_for(0, n_tri, 4096, [&](std::int64_t t) {
        const auto& tr = base.tri[t];
        const int o = offset[t];
        if (void_idx[t] < 0) {
            m.tri[o] = tr;
            for (int i = 0; i < 3; ++i) m.nbr[o][i] = across(static_cast<int>(t), i, 0);
            return;
        }
        const auto& h = helper[void_idx[t]];
        std::array<int, 6> b{}, b_edge{}, b_half{};
        int k = 0;
        for (int i = 0; i < 3; ++i) {
            if (split[t] >> i & 1u) {
                b[k] = tr[i]; b_edge[k] = i; b_half[k] = 1; ++k;
                b[k] = h[i + 1]; b_edge[k] = i; b_half[k] = 2; ++k;
            } else {
                b[k] = tr[i]; b_edge[k] = i; b_half[k] = 0; ++k;
            }
        }
        for (int s = 0; s < k; ++s) {
            m.tri[o + s] = {b[s], b[(s + 1) % k], h[0]};
            m.nbr[o + s] = {across(static_cast<int>(t), b_edge[s], b_half[s]),
                            o + (s + 1) % k, o + (s + k - 1) % k};
        }
    });
    return m;
}

struct Params {
    double gap_factor = 3.0;   // gap limit, in median same-cell edge lengths
    double outset = 0.4;       // max outset beyond the outer molecules, in gap limits
    double min_share = 0.05;   // each side keeps at least this share of an edge
    int slide_iterations = 10; // crossing points sliding along their edges
    double slide_step = 0.5;
    double rest_weight = 0.02;
    int label_iterations = 1;  // majority filter of the vertex labels
    double self_weight = 2.0;
    double tolerance = 0.15;   // chain simplification, in median edge lengths
    int smooth_iterations = 10;
    double smooth_step = 0.5;
    int chaikin_rounds = 1;
    double reach = 1.0;        // max outset reached by smoothing, in gap limits
    double min_cut_turn = 10.0; // degrees
    double envelope_margin = 0.5; // compact: hull margin, in molecule spacings
    double max_tip_turn = 90.0;   // compact: sharper convex tips are cut off
};

struct Partition {
    const Mesh* m = nullptr;
    // Mixed edges (vertex labels differ, at least one is a cell).
    std::vector<int> eu, ev;
    std::vector<double> t, lo, hi, rest;
    std::vector<std::array<int, 2>> nb;   // neighbour point per side: >= 0 edge, < 0 -(junction+1)
    std::vector<std::array<int, 2>> tri;  // triangle per side (side 0: the one where eu comes first)
    std::vector<std::array<std::int8_t, 2>> loc; // local edge index in that triangle
    std::vector<Tri> mid;                 // mixed edge id per triangle edge, -1 if none
    std::vector<int> junctions;           // triangles with three labels, ascending
    std::vector<Eigen::Vector2d> x, q;    // crossing and junction positions
    std::vector<Tri> junction_edges;      // crossing points of each junction

    int junction_of(int tr) const {
        auto it = std::lower_bound(junctions.begin(), junctions.end(), tr);
        return (it != junctions.end() && *it == tr) ? static_cast<int>(it - junctions.begin()) : -1;
    }
    void update_positions(bool junctions_too) {
        parallel_for(0, static_cast<std::int64_t>(eu.size()), 8192, [&](std::int64_t e) {
            x[e] = m->pts[eu[e]] + t[e] * (m->pts[ev[e]] - m->pts[eu[e]]);
        });
        if (!junctions_too) return;
        parallel_for(0, static_cast<std::int64_t>(junctions.size()), 8192, [&](std::int64_t j) {
            const auto& md = junction_edges[j];
            q[j] = (x[md[0]] + x[md[1]] + x[md[2]]) / 3.0;
        });
    }
    const Eigen::Vector2d& point(int ref) const { return ref >= 0 ? x[ref] : q[-ref - 1]; }
};

Partition build_partition(const Mesh& m, double max_outset, double max_reach, const Params& prm,
                          const Envelopes* env) {
    Partition p;
    p.m = &m;
    const int n_tri = static_cast<int>(m.tri.size());
    p.mid.assign(n_tri, {-1, -1, -1});
    auto is_mixed = [&](int u, int v) {
        return m.lab[u] != m.lab[v] && (m.lab[u] > 0 || m.lab[v] > 0);
    };
    std::vector<int> n_canon(n_tri + 1, 0);
    parallel_for(0, n_tri, 4096, [&](std::int64_t t) {
        int c = 0;
        for (int i = 0; i < 3; ++i) {
            const int u = m.tri[t][i], v = m.tri[t][next3(i)];
            if (is_mixed(u, v) && (m.nbr[t][i] < 0 || m.nbr[t][i] > t)) ++c;
        }
        n_canon[t + 1] = c;
    });
    for (int t = 0; t < n_tri; ++t) n_canon[t + 1] += n_canon[t];
    const int n_edges = n_canon[n_tri];
    p.eu.resize(n_edges); p.ev.resize(n_edges);
    p.t.resize(n_edges); p.lo.resize(n_edges); p.hi.resize(n_edges); p.rest.resize(n_edges);
    p.nb.assign(n_edges, {0, 0});
    p.tri.assign(n_edges, {-1, -1});
    p.loc.assign(n_edges, {0, 0});
    p.x.resize(n_edges);
    parallel_for(0, n_tri, 4096, [&](std::int64_t t) {
        int id = n_canon[t];
        for (int i = 0; i < 3; ++i) {
            const int u = m.tri[t][i], v = m.tri[t][next3(i)];
            if (!(is_mixed(u, v) && (m.nbr[t][i] < 0 || m.nbr[t][i] > t))) continue;
            p.mid[t][i] = id;
            p.eu[id] = u; p.ev[id] = v;
            const double len = (m.pts[u] - m.pts[v]).norm();
            const int lu = m.lab[u], lv = m.lab[v];
            double lo = prm.min_share, hi = 1.0 - prm.min_share, rest = 0.5;
            if (lu == 0 || lv == 0) {
                // Cell to background, measured from the cell vertex: at most
                // `max_outset` away; helper points pull it there, noise
                // molecules to the middle.
                const bool helper = (lu == 0 ? m.n_mol[u] : m.n_mol[v]) == 0;
                const double h = std::min(hi * len, helper ? max_reach : max_outset) / len;
                const double l = std::min(lo, h);
                const double r = std::clamp(std::min(helper ? len : 0.5 * len, max_outset) / len, l, h);
                if (lu == 0) { lo = 1.0 - h; hi = 1.0 - l; rest = 1.0 - r; }
                else { lo = l; hi = h; rest = r; }
            }
            if (env) {
                // Compact: the crossing stays inside the cell's envelope.
                if (lu > 0) hi = std::min(hi, env->exit(lu, m.pts[u], m.pts[v]));
                if (lv > 0) lo = std::max(lo, 1.0 - env->exit(lv, m.pts[v], m.pts[u]));
                lo = std::clamp(lo, prm.min_share, 1.0 - prm.min_share);
                hi = std::clamp(hi, prm.min_share, 1.0 - prm.min_share);
                if (lo > hi) lo = hi = 0.5 * (lo + hi);
                rest = std::clamp(rest, lo, hi);
            }
            p.lo[id] = lo; p.hi[id] = hi; p.rest[id] = rest; p.t[id] = rest;
            ++id;
        }
    });
    parallel_for(0, n_tri, 4096, [&](std::int64_t t) {
        for (int i = 0; i < 3; ++i) {
            if (p.mid[t][i] >= 0) continue;
            const int u = m.tri[t][i], v = m.tri[t][next3(i)];
            if (!is_mixed(u, v)) continue;
            p.mid[t][i] = p.mid[m.nbr[t][i]][mirror_edge(m, static_cast<int>(t), i)];
        }
    });
    for (int t = 0; t < n_tri; ++t) {
        if (p.mid[t][0] >= 0 && p.mid[t][1] >= 0 && p.mid[t][2] >= 0) p.junctions.push_back(t);
    }
    p.q.resize(p.junctions.size());
    p.junction_edges.resize(p.junctions.size());
    for (size_t j = 0; j < p.junctions.size(); ++j) p.junction_edges[j] = p.mid[p.junctions[j]];
    // Neighbours along the boundary network: in each triangle of the edge,
    // the other crossing point (two labels) or the junction (three labels).
    parallel_for(0, n_tri, 4096, [&](std::int64_t t) {
        const auto& md = p.mid[t];
        const int n_mixed = (md[0] >= 0) + (md[1] >= 0) + (md[2] >= 0);
        if (n_mixed < 2) return;
        const int junction = n_mixed == 3 ? p.junction_of(static_cast<int>(t)) : -1;
        for (int i = 0; i < 3; ++i) {
            const int e = md[i];
            if (e < 0) continue;
            int other = 0;
            if (junction >= 0) other = -(junction + 1);
            else other = md[next3(i)] >= 0 ? md[next3(i)] : md[prev3(i)];
            const int side = (m.tri[t][i] == p.eu[e]) ? 0 : 1;
            p.nb[e][side] = other;
            p.tri[e][side] = static_cast<int>(t);
            p.loc[e][side] = static_cast<std::int8_t>(i);
        }
    });
    p.update_positions(true);
    return p;
}

// Slides the crossing points along their edges towards the middle of their
// two neighbours (Jacobi steps, clamped to the allowed part of the edge).
void slide(Partition& p, const Params& prm) {
    const Mesh& m = *p.m;
    const std::int64_t n_edges = static_cast<std::int64_t>(p.eu.size());
    std::vector<double> t_new(n_edges);
    for (int it = 0; it < prm.slide_iterations; ++it) {
        parallel_for(0, n_edges, 8192, [&](std::int64_t e) {
            const Eigen::Vector2d& pu = m.pts[p.eu[e]];
            const Eigen::Vector2d d = m.pts[p.ev[e]] - pu;
            const Eigen::Vector2d target = 0.5 * (p.point(p.nb[e][0]) + p.point(p.nb[e][1]));
            Eigen::Vector2d y = p.x[e] + prm.slide_step * (target - p.x[e]);
            y += prm.rest_weight * (pu + p.rest[e] * d - y);
            t_new[e] = std::clamp((y - pu).dot(d) / d.squaredNorm(), p.lo[e], p.hi[e]);
        });
        p.t.swap(t_new);
        p.update_positions(true);
    }
}

inline double cross2(const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    return a.x() * b.y() - a.y() * b.x();
}

// Boundary chains: the crossing points between two junctions, or closed loops
// without junctions. Each chain is shared by the two cells on its sides and
// is turned into its final polyline once.
//
// A chain with points r_0..r_k runs through triangles T_0..T_{k-1}
// (T_i between r_i and r_{i+1}); only it passes through the two-label
// triangles among them. Polyline vertices carry a position: 2i on the edge of
// r_i, 2i+1 inside T_i. A segment between two vertices is valid if it crosses
// every edge between them in order and inside the allowed part of the edge:
// it then stays in the same triangles, so any polyline of valid segments
// keeps the cells tiling the plane. Simplification, smoothing and corner
// cutting only ever produce valid segments.
struct Chains {
    std::vector<int> off;      // refs of chain c: [off[c], off[c + 1])
    std::vector<int> refs;
    std::vector<int> tris;     // tris[off[c] + i] = T_i
    std::vector<int> chain_of; // per crossing point
    std::vector<int> v_off;    // polyline of chain c: [v_off[c], v_off[c + 1])
    std::vector<Eigen::Vector2d> verts;
};

Chains build_chains(const Partition& p, const Params& prm, double tol) {
    const Mesh& m = *p.m;
    const int n_edges = static_cast<int>(p.eu.size());
    Chains ch;
    ch.off.push_back(0);
    ch.chain_of.assign(n_edges, -1);
    auto tri_between = [&](int a, int b) {
        if (a < 0) return p.junctions[-a - 1];
        return p.tri[a][p.nb[a][0] == b ? 0 : 1];
    };
    auto walk = [&](int start_ref, int first) {
        const int c = static_cast<int>(ch.off.size()) - 1;
        ch.refs.push_back(start_ref);
        int prev = start_ref, cur = first;
        while (true) {
            ch.tris.push_back(tri_between(prev, cur));
            ch.refs.push_back(cur);
            ch.chain_of[cur] = c;
            const int nxt = p.nb[cur][0] == prev ? p.nb[cur][1] : p.nb[cur][0];
            prev = cur;
            cur = nxt;
            if (cur < 0 || cur == start_ref) {
                ch.tris.push_back(tri_between(prev, cur));
                ch.refs.push_back(cur);
                break;
            }
        }
        ch.tris.push_back(-1);
        ch.off.push_back(static_cast<int>(ch.refs.size()));
    };
    for (int e = 0; e < n_edges; ++e) {
        for (int s = 0; s < 2; ++s) {
            if (p.nb[e][s] < 0 && ch.chain_of[e] < 0) walk(p.nb[e][s], e);
        }
    }
    for (int e = 0; e < n_edges; ++e) {
        if (ch.chain_of[e] >= 0) continue;
        // Closed loop: anchored at its first point, which stays fixed.
        ch.chain_of[e] = static_cast<int>(ch.off.size()) - 1;
        walk(e, p.nb[e][0]);
    }

    const int n_chains = static_cast<int>(ch.off.size()) - 1;
    std::vector<std::vector<Eigen::Vector2d>> polylines(n_chains);
    parallel_for(0, n_chains, 64, [&](std::int64_t c) {
        const int b = ch.off[c];
        const int k = ch.off[c + 1] - 1 - b;
        const bool loop = ch.refs[b] >= 0;
        const int* refs = ch.refs.data() + b;
        const int* tris = ch.tris.data() + b;
        // Interior vertices stay out of junction triangles.
        const int t_min = loop ? 0 : 1, t_max = loop ? k - 1 : k - 2;

        struct V { Eigen::Vector2d x; int pos; };
        std::vector<V> poly(k + 1);
        for (int i = 0; i <= k; ++i) poly[i] = {p.point(refs[i]), 2 * i};
        if (!loop) { poly[0].pos = 1; poly[k].pos = 2 * k - 1; }

        // Crossing parameters of segment a -> b with the edges between them.
        std::vector<double> cross_s;
        auto crossings = [&](const V& va, const V& vb) {
            cross_s.clear();
            if (vb.pos < va.pos) return false;
            const Eigen::Vector2d d = vb.x - va.x;
            const double len2 = d.squaredNorm();
            double s_prev = 0.0;
            for (int i = va.pos / 2 + 1; 2 * i < vb.pos; ++i) {
                const int e = refs[i];
                const Eigen::Vector2d& u = m.pts[p.eu[e]];
                const Eigen::Vector2d w = m.pts[p.ev[e]] - u;
                const double den = cross2(d, w);
                if (!(std::abs(den) > 1e-12 * std::sqrt(len2 * w.squaredNorm()))) return false;
                const double s = cross2(u - va.x, w) / den;
                const double f = cross2(u - va.x, d) / den;
                if (!(s > s_prev && s < 1.0 && f >= p.lo[e] && f <= p.hi[e])) return false;
                cross_s.push_back(s);
                s_prev = s;
            }
            return true;
        };
        auto inside = [&](int tr, const Eigen::Vector2d& x) {
            const auto& v = m.tri[tr];
            for (int i = 0; i < 3; ++i) {
                const Eigen::Vector2d& a = m.pts[v[i]];
                const Eigen::Vector2d& bb = m.pts[v[next3(i)]];
                const Eigen::Vector2d ab = bb - a;
                if (!(cross2(ab, x - a) > 1e-9 * ab.squaredNorm())) return false;
            }
            return true;
        };
        // Position of the point at fraction f of a valid segment a -> b.
        auto pos_at = [&](const V& va, const V& vb, double f) {
            crossings(va, vb);
            int pos = va.pos;
            int i = va.pos / 2 + 1;
            for (double s : cross_s) {
                if (s < f) pos = 2 * i;
                ++i;
            }
            return pos % 2 == 0 ? pos + 1 : pos;
        };

        // 1. Simplification: greedy longest valid segments within `tol`.
        std::vector<V> out;
        out.push_back(poly[0]);
        for (int i = 0; i < k;) {
            int best = i + 1;
            for (int j = i + 2; j <= k && j - i <= 64; ++j) {
                if (!crossings(poly[i], poly[j])) break;
                const Eigen::Vector2d d = poly[j].x - poly[i].x;
                bool close = true;
                for (int r = i + 1; r < j && close; ++r) {
                    const double f = std::clamp((poly[r].x - poly[i].x).dot(d) / d.squaredNorm(), 0.0, 1.0);
                    close = (poly[i].x + f * d - poly[r].x).squaredNorm() <= tol * tol;
                }
                if (!close) break;
                best = j;
            }
            out.push_back(poly[best]);
            i = best;
        }
        poly.swap(out);

        // 2. Smoothing: vertices move towards the middle of their neighbours
        // when both new segments are valid.
        for (int it = 0; it < prm.smooth_iterations; ++it) {
            for (size_t j = 1; j + 1 < poly.size(); ++j) {
                const V& a = poly[j - 1];
                const V& c2 = poly[j + 1];
                const Eigen::Vector2d target = 0.5 * (a.x + c2.x);
                for (double step : {prm.smooth_step, 0.5 * prm.smooth_step}) {
                    V cand{poly[j].x + step * (target - poly[j].x), -1};
                    const int i_lo = std::max(t_min, a.pos / 2), i_hi = std::min(t_max, (c2.pos - 1) / 2);
                    for (int i = i_lo; i <= i_hi; ++i) {
                        if (inside(tris[i], cand.x)) { cand.pos = 2 * i + 1; break; }
                    }
                    if (cand.pos < 0 || !crossings(a, cand) || !crossings(cand, c2)) continue;
                    poly[j] = cand;
                    break;
                }
            }
        }

        // 3. Corner cutting (Chaikin) where the cut is valid and the corner
        // turns by more than `min_cut_turn`.
        const double min_cut_sin2 = std::pow(std::sin(prm.min_cut_turn * M_PI / 180.0), 2);
        for (int round = 0; round < prm.chaikin_rounds; ++round) {
            out.clear();
            out.push_back(poly[0]);
            for (size_t j = 1; j + 1 < poly.size(); ++j) {
                const V& a = poly[j - 1];
                const V& v = poly[j];
                const V& c2 = poly[j + 1];
                const Eigen::Vector2d d_in = v.x - a.x, d_out = c2.x - v.x;
                if (cross2(d_in, d_out) * cross2(d_in, d_out) <=
                    min_cut_sin2 * d_in.squaredNorm() * d_out.squaredNorm() && d_in.dot(d_out) > 0.0) {
                    out.push_back(v); // nearly straight: nothing to round
                    continue;
                }
                V pa{v.x + 0.25 * (a.x - v.x), 0}, pc{v.x + 0.25 * (c2.x - v.x), 0};
                pa.pos = pos_at(a, v, 0.75);
                pc.pos = pos_at(v, c2, 0.25);
                if (!crossings(pa, pc)) { out.push_back(v); continue; }
                out.push_back(pa);
                out.push_back(pc);
            }
            out.push_back(poly.back());
            poly.swap(out);
        }

        auto& pl = polylines[c];
        pl.reserve(poly.size());
        for (const auto& v : poly) pl.push_back(v.x);
    });
    ch.v_off.assign(n_chains + 1, 0);
    for (int c = 0; c < n_chains; ++c) ch.v_off[c + 1] = ch.v_off[c] + static_cast<int>(polylines[c].size());
    ch.verts.resize(ch.v_off[n_chains]);
    parallel_for(0, n_chains, 256, [&](std::int64_t c) {
        std::copy(polylines[c].begin(), polylines[c].end(), ch.verts.begin() + ch.v_off[c]);
    });
    return ch;
}

// Compact: blunts tips where a cell turns by more than `max_turn` degrees
// (mostly where two cells touch briefly and their envelopes part) by cutting
// the tip vertex off as an ear: the vertex is convex and no other ring vertex
// lies in the triangle it forms with its neighbours (exact predicates on the
// existing coordinates). Tips holding one of the cell's own molecules stay.
// The ring only loses that triangle, so it stays a simple subset of the
// cell's region.
void trim_tips(std::vector<Eigen::Vector2d>& ring, const std::vector<Eigen::Vector2d>& own,
               double max_turn, int passes) {
    const double cos_max = std::cos(max_turn * M_PI / 180.0);
    auto pt = [](const Eigen::Vector2d& v) { return CgalPoint(v.x(), v.y()); };
    for (int pass = 0; pass < passes; ++pass) {
        bool changed = false;
        for (size_t j = 0; ring.size() > 3 && j < ring.size();) {
            const size_t n = ring.size();
            const Eigen::Vector2d& a = ring[(j + n - 1) % n];
            const Eigen::Vector2d& v = ring[j];
            const Eigen::Vector2d& b = ring[(j + 1) % n];
            const Eigen::Vector2d d_in = v - a, d_out = b - v;
            const double norm = std::sqrt(d_in.squaredNorm() * d_out.squaredNorm());
            if (!(norm > 0.0) || d_in.dot(d_out) >= cos_max * norm ||
                CGAL::orientation(pt(a), pt(v), pt(b)) != CGAL::LEFT_TURN) {
                ++j;
                continue;
            }
            auto in_triangle = [&](const Eigen::Vector2d& x) {
                const CgalPoint r = pt(x);
                return CGAL::orientation(pt(a), pt(v), r) != CGAL::RIGHT_TURN &&
                       CGAL::orientation(pt(v), pt(b), r) != CGAL::RIGHT_TURN &&
                       CGAL::orientation(pt(b), pt(a), r) != CGAL::RIGHT_TURN;
            };
            bool ear = true;
            for (size_t k = 0; k < n && ear; ++k) {
                if (k == j || k == (j + n - 1) % n || k == (j + 1) % n) continue;
                ear = !in_triangle(ring[k]);
            }
            for (size_t k = 0; k < own.size() && ear; ++k) ear = !in_triangle(own[k]);
            if (!ear) { ++j; continue; }
            ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(j));
            changed = true;
        }
        if (!changed) break;
    }
}

struct UnionFind {
    std::vector<int> parent;
    explicit UnionFind(int n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int a) {
        while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; }
        return a;
    }
    void unite(int a, int b) {
        a = find(a); b = find(b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
};

// Outer boundary of every cell, as crossing points and junctions in walking
// order (cell on the left), plus the vertices to turn into background so
// that no cell encloses another one.
struct CellBoundaries {
    std::vector<std::vector<int>> outer;  // per cell id - 1
    std::vector<int> corridors;
};

CellBoundaries trace_cells(const Mesh& mesh, const Partition& part, int max_label, bool cut_corridors) {
    const int n_vert = static_cast<int>(mesh.pts.size());
    const int n_edges = static_cast<int>(part.eu.size());

    // Connected pieces of every cell: vertices joined by same-label edges.
    UnionFind uf(n_vert);
    for (const auto& tr : mesh.tri) {
        for (int i = 0; i < 3; ++i) {
            const int u = tr[i], v = tr[next3(i)];
            if (mesh.lab[u] > 0 && mesh.lab[u] == mesh.lab[v]) uf.unite(u, v);
        }
    }
    std::vector<int> root(n_vert);
    for (int v = 0; v < n_vert; ++v) root[v] = uf.find(v);

    // Mixed edges and vertices of each cell (counting sort by label).
    std::vector<int> e_off(max_label + 2, 0), v_off(max_label + 2, 0);
    for (int e = 0; e < n_edges; ++e) {
        if (mesh.lab[part.eu[e]] > 0) e_off[mesh.lab[part.eu[e]] + 1]++;
        if (mesh.lab[part.ev[e]] > 0) e_off[mesh.lab[part.ev[e]] + 1]++;
    }
    for (int v = 0; v < n_vert; ++v) if (mesh.lab[v] > 0) v_off[mesh.lab[v] + 1]++;
    for (int c = 0; c <= max_label; ++c) { e_off[c + 1] += e_off[c]; v_off[c + 1] += v_off[c]; }
    std::vector<int> cell_edges(e_off[max_label + 1]), cell_verts(v_off[max_label + 1]);
    {
        std::vector<int> e_pos(e_off.begin(), e_off.end() - 1), v_pos(v_off.begin(), v_off.end() - 1);
        for (int e = 0; e < n_edges; ++e) {
            if (mesh.lab[part.eu[e]] > 0) cell_edges[e_pos[mesh.lab[part.eu[e]]]++] = e;
            if (mesh.lab[part.ev[e]] > 0) cell_edges[e_pos[mesh.lab[part.ev[e]]]++] = e;
        }
        for (int v = 0; v < n_vert; ++v) if (mesh.lab[v] > 0) cell_verts[v_pos[mesh.lab[v]]++] = v;
    }

    // One triangle per vertex, to walk around it (holes only, so lazily).
    std::vector<int> v_tri;
    std::once_flag v_tri_once;
    auto neighbours = [&](int v, std::vector<int>& out) {
        out.clear();
        int t = v_tri[v];
        const int t0 = t;
        do {
            int k = 0;
            while (mesh.tri[t][k] != v) ++k;
            out.push_back(mesh.tri[t][next3(k)]);
            t = mesh.nbr[t][k];
        } while (t >= 0 && t != t0);
    };

    CellBoundaries out;
    out.outer.resize(max_label);
    std::vector<std::vector<int>> corridors(max_label);
    std::vector<std::uint8_t> visited(static_cast<size_t>(n_edges) * 2, 0);
    parallel_for(1, max_label + 1, 16, [&](std::int64_t cid64) {
        const int cid = static_cast<int>(cid64);
        if (v_off[cid] == v_off[cid + 1]) return;
        struct Ring { std::vector<int> refs; int root; double area; };
        std::vector<Ring> rings;
        for (int k = e_off[cid]; k < e_off[cid + 1]; ++k) {
            const int e0 = cell_edges[k];
            const int side0 = mesh.lab[part.eu[e0]] == cid ? 0 : 1;
            if (visited[2 * e0 + side0]) continue;
            Ring ring{{}, root[side0 == 0 ? part.eu[e0] : part.ev[e0]], 0.0};
            int tr = part.tri[e0][side0], loc = part.loc[e0][side0];
            const int start_tr = tr, start_loc = loc;
            do {
                const int e = part.mid[tr][loc];
                visited[2 * e + (mesh.tri[tr][loc] == part.eu[e] ? 0 : 1)] = 1;
                ring.refs.push_back(e);
                int exit = -1;
                if (part.mid[tr][0] >= 0 && part.mid[tr][1] >= 0 && part.mid[tr][2] >= 0) {
                    ring.refs.push_back(-(part.junction_of(tr) + 1));
                    exit = prev3(loc);
                } else {
                    exit = part.mid[tr][next3(loc)] >= 0 ? next3(loc) : prev3(loc);
                }
                const int nt = mesh.nbr[tr][exit];
                loc = mirror_edge(mesh, tr, exit);
                tr = nt;
            } while (tr != start_tr || loc != start_loc);
            double a = 0.0;
            for (size_t i = 0; i < ring.refs.size(); ++i) {
                const auto& p0 = part.point(ring.refs[i]);
                const auto& p1 = part.point(ring.refs[(i + 1) % ring.refs.size()]);
                a += cross2(p0, p1);
            }
            ring.area = 0.5 * a;
            rings.push_back(std::move(ring));
        }
        // The piece with most molecules; its outer boundary encloses the
        // others, so it is its largest ring. Holes without other cells are
        // filled by keeping the outer boundary only.
        std::vector<std::pair<int, int>> weight; // (root, molecules)
        for (int k = v_off[cid]; k < v_off[cid + 1]; ++k) {
            weight.push_back({root[cell_verts[k]], mesh.n_mol[cell_verts[k]]});
        }
        std::sort(weight.begin(), weight.end());
        int best_root = -1, best_w = -1;
        for (size_t b = 0; b < weight.size();) {
            size_t e = b; int w = 0;
            while (e < weight.size() && weight[e].first == weight[b].first) w += weight[e++].second;
            if (w > best_w) { best_w = w; best_root = weight[b].first; }
            b = e;
        }
        int outer = -1;
        for (int r = 0; r < static_cast<int>(rings.size()); ++r) {
            if (rings[r].root != best_root) continue;
            if (outer < 0 || std::abs(rings[r].area) > std::abs(rings[outer].area)) outer = r;
        }
        if (outer < 0) return; // GCOVR_EXCL_LINE: every piece has a boundary

        // Holes that hold another cell: cut the shortest corridor of the
        // cell's vertices from the hole to the outer boundary.
        auto cell_end = [&](int e) { return mesh.lab[part.eu[e]] == cid ? part.eu[e] : part.ev[e]; };
        auto other_end = [&](int e) { return mesh.lab[part.eu[e]] == cid ? part.ev[e] : part.eu[e]; };
        std::vector<int> nbrs;
        for (int r = 0; r < static_cast<int>(rings.size()); ++r) {
            if (!cut_corridors || r == outer || rings[r].root != best_root) continue;
            std::call_once(v_tri_once, [&]() {
                v_tri.assign(n_vert, -1);
                for (int t = static_cast<int>(mesh.tri.size()) - 1; t >= 0; --t) {
                    for (int i = 0; i < 3; ++i) v_tri[mesh.tri[t][i]] = t;
                }
            });
            // Flood the hole through vertices of other labels.
            std::vector<int> stack;
            for (int ref : rings[r].refs) if (ref >= 0) stack.push_back(other_end(ref));
            std::sort(stack.begin(), stack.end());
            stack.erase(std::unique(stack.begin(), stack.end()), stack.end());
            std::unordered_map<int, char> in_hole;
            for (int v : stack) in_hole[v] = 1;
            bool occupied = false;
            while (!stack.empty() && !occupied) {
                const int v = stack.back();
                stack.pop_back();
                if (mesh.lab[v] > 0) { occupied = true; break; }
                neighbours(v, nbrs);
                for (int u : nbrs) {
                    if (mesh.lab[u] == cid || in_hole.count(u)) continue;
                    in_hole[u] = 1;
                    stack.push_back(u);
                }
            }
            if (!occupied) continue;
            // Breadth-first search over the cell's vertices.
            std::unordered_map<int, int> parent;
            std::vector<int> queue;
            for (int ref : rings[r].refs) {
                if (ref < 0) continue;
                const int v = cell_end(ref);
                if (parent.emplace(v, -1).second) queue.push_back(v);
            }
            std::unordered_map<int, char> target;
            for (int ref : rings[outer].refs) if (ref >= 0) target[cell_end(ref)] = 1;
            int hit = -1;
            for (size_t qi = 0; qi < queue.size() && hit < 0; ++qi) {
                const int v = queue[qi];
                if (target.count(v)) { hit = v; break; }
                neighbours(v, nbrs);
                for (int u : nbrs) {
                    if (mesh.lab[u] != cid || parent.count(u)) continue;
                    parent[u] = v;
                    queue.push_back(u);
                }
            }
            for (int v = hit; v >= 0; v = parent[v]) corridors[cid - 1].push_back(v);
        }
        if (corridors[cid - 1].empty()) out.outer[cid - 1] = std::move(rings[outer].refs);
    });
    for (const auto& c : corridors) out.corridors.insert(out.corridors.end(), c.begin(), c.end());
    return out;
}

} // namespace partition

PolygonCollection build_partition_polygons(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& cell_labels,
    double offset_rel,
    bool filter_labels,
    bool compact
) {
    using namespace partition;
    const std::int64_t n = pos_data.cols();
    if (n == 0) return {};
    detail::check_partition_polygon_size(n, 0);  // the triangulation's vertex ids
    const DenseLabels label_space = compress_labels(cell_labels);
    const std::vector<int>& labels = *label_space.labels;
    const int max_label = label_space.n_cells;
    if (max_label <= 0) return {};
    Params prm;
    if (!filter_labels) prm.label_iterations = 0;
    const Eigen::MatrixXd pos2d = pos_data.topRows(2);
    BaseTriangulation base = triangulate(pos2d, labels, prm.gap_factor);
    // The subdivided mesh has up to 6 triangles per triangle of the base.
    detail::check_partition_polygon_size(n, static_cast<std::int64_t>(base.mesh.tri.size()));
    const double edge_len = base.gap / prm.gap_factor;
    std::unique_ptr<Envelopes> env;
    if (compact) {
        env = std::make_unique<Envelopes>(build_envelopes(pos2d, labels, base.mesh, max_label,
                                                          edge_len, base.gap, prm.envelope_margin));
    }
    smooth_labels(base.mesh, base.gap, prm.label_iterations, prm.self_weight);
    if (env) absorb_noise(base.mesh, *env);

    Mesh mesh;
    Partition part;
    CellBoundaries cells;
    for (int round = 0; ; ++round) {
        // Release the previous round first: the structures are large.
        cells = CellBoundaries{};
        part = Partition{};
        mesh = Mesh{};
        mesh = subdivide(base.mesh, base.gap, env.get());
        part = build_partition(mesh, prm.outset * base.gap, std::max(prm.outset, prm.reach) * base.gap, prm,
                               env.get());
        cells = trace_cells(mesh, part, max_label, /*cut_corridors=*/round < 8);
        if (cells.corridors.empty() || round == 8) break;
        for (int v : cells.corridors) base.mesh.lab[v] = 0;
    }
    // Only the geometry is needed from here on.
    base.mesh = Mesh{};
    env.reset();
    mesh.nbr = {};
    part.mid = {};
    part.loc = {};
    slide(part, prm);
    const Chains chains = build_chains(part, prm, prm.tolerance * edge_len);

    const auto mids_per_cell = split_ids(labels, max_label);
    std::vector<Eigen::MatrixXd> polygons_by_cell(max_label);
    parallel_for(0, max_label, 16, [&](std::int64_t c) {
        // Final vertices: the junctions and, for every run of crossing points
        // between them (one chain), the chain polyline in walking order.
        const auto& refs = cells.outer[c];
        const int nr = static_cast<int>(refs.size());
        if (nr == 0) return;
        int start = 0;
        while (start < nr && refs[start] >= 0) ++start;
        std::vector<Eigen::Vector2d> verts;
        auto index_in = [&](int ch, int ref) {
            const int cb = chains.off[ch], ck = chains.off[ch + 1] - 1 - cb;
            for (int i = 1; i < ck; ++i) if (chains.refs[cb + i] == ref) return i;
            return -1; // GCOVR_EXCL_LINE: every crossing point is on its chain
        };
        if (start == nr) {
            // A single closed loop.
            const int ch = chains.chain_of[refs[0]];
            const int cb = chains.off[ch];
            int i0 = 0;
            while (chains.refs[cb + i0] != refs[0]) ++i0;
            const bool forward = chains.refs[cb + i0 + 1] == refs[1 % nr];
            const int vb = chains.v_off[ch], ve = chains.v_off[ch + 1];
            if (forward) for (int i = vb; i < ve - 1; ++i) verts.push_back(chains.verts[i]);
            else for (int i = ve - 1; i > vb; --i) verts.push_back(chains.verts[i]);
        } else {
            for (int k = 0; k < nr;) {
                const int i = (start + k) % nr;
                if (refs[i] < 0) { verts.push_back(part.point(refs[i])); ++k; continue; }
                int run = 0;
                while (k + run < nr && refs[(start + k + run) % nr] >= 0) ++run;
                const int first = i, last = (start + k + run - 1) % nr;
                const int ch = chains.chain_of[refs[first]];
                const int i_first = index_in(ch, refs[first]), i_last = index_in(ch, refs[last]);
                bool forward = i_first < i_last;
                if (i_first == i_last) forward = chains.refs[chains.off[ch]] == refs[(first + nr - 1) % nr];
                const int vb = chains.v_off[ch], ve = chains.v_off[ch + 1];
                if (forward) for (int j = vb + 1; j < ve - 1; ++j) verts.push_back(chains.verts[j]);
                else for (int j = ve - 2; j > vb; --j) verts.push_back(chains.verts[j]);
                k += run;
            }
        }
        if (compact) {
            std::vector<Eigen::Vector2d> own;
            own.reserve(mids_per_cell[c].size());
            for (int i : mids_per_cell[c]) own.push_back(pos2d.col(i));
            trim_tips(verts, own, prm.max_tip_turn, 3);
        }
        Eigen::MatrixXd poly(2, static_cast<int>(verts.size()));
        for (size_t i = 0; i < verts.size(); ++i) poly.col(static_cast<int>(i)) = verts[i];
        polygons_by_cell[c] = std::move(poly);
    });

    // Cells whose molecules all share positions with other cells' molecules
    // keep the padded bounding box, so every cell still gets a polygon.
    double offset = -1.0;
    PolygonCollection polygons;
    polygons.reserve(max_label);
    for (int cid = 1; cid <= max_label; ++cid) {
        if (mids_per_cell[cid - 1].empty()) continue;
        Eigen::MatrixXd poly = std::move(polygons_by_cell[cid - 1]);
        if (poly.cols() < 3) {
            if (offset < 0.0) offset = mean_nn_offset(pos2d, offset_rel);
            const Eigen::MatrixXd pts = subset_columns(pos2d, mids_per_cell[cid - 1]);
            poly = padded_bbox_polygon(pts.rowwise().minCoeff(), pts.rowwise().maxCoeff(),
                                       offset);
        }
        canonicalize_polygon(poly);
        CellPolygon entry;
        entry.cell = label_space.cell_id(cid);
        entry.polygon = std::move(poly);
        polygons.push_back(std::move(entry));
    }
    return polygons;
}

} // namespace

PolygonStyle parse_polygon_style(const std::string& name) {
    if (name == "smooth") return PolygonStyle::Smooth;
    if (name == "strict") return PolygonStyle::Strict;
    if (name == "compact") return PolygonStyle::Compact;
    if (name == "legacy") return PolygonStyle::Legacy;
    throw std::invalid_argument("Unknown polygon style '" + name +
                                "'. Expected one of: smooth, compact, strict, legacy");
}

template<class IdxT>
PolygonCollection boundary_polygons(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& cell_labels,
    double offset_rel,
    PolygonStyle style
) {
    if (pos_data.rows() != 2 && pos_data.rows() != 3) {
        spdlog::error("Only 2D and 3D data are supported for boundary estimation");
        return {};
    }
    if (style == PolygonStyle::Legacy) {
        return build_polygons_for_cells<IdxT>(pos_data, cell_labels, offset_rel);
    }
    return build_partition_polygons(pos_data, cell_labels, offset_rel,
                                    /*filter_labels=*/style != PolygonStyle::Strict,
                                    /*compact=*/style == PolygonStyle::Compact);
}

template<class IdxT>
PolygonStack boundary_polygons_auto(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& assignment,
    bool estimate_per_z,
    bool verbose,
    int max_z_slices,
    PolygonStyle style,
    const std::vector<double>* z_breaks
) {
    if (verbose) {
        spdlog::info("Estimating boundary polygons...");
    }

    PolygonCollection poly_joined =
        boundary_polygons<IdxT>(pos_data, assignment, 0.01, style);

    // The joined collection is the stack's first entry: a 2D run reads it
    // alone, a 3D run writes the stack - one copy less of the collection.
    PolygonStack poly_stack;
    poly_stack.push_back({"2d", std::move(poly_joined)});
    if (!estimate_per_z) return poly_stack;
    if (pos_data.rows() == 2) return poly_stack;

    const std::int64_t n_molecules = pos_data.cols();

    // The distinct z values, sorted, at most max_z_slices + 1 of them: more
    // than that already means "too many layers", so a full copy is never
    // sorted. Continuous z (Atera, Xenium) stops the collection at once.
    std::vector<double> unique_z;
    unique_z.reserve(static_cast<std::size_t>(max_z_slices) + 1);
    for (std::int64_t i = 0; i < n_molecules; ++i) {
        if (static_cast<int>(unique_z.size()) > max_z_slices) break;
        const double z = pos_data(2, i);
        const auto it = std::lower_bound(unique_z.begin(), unique_z.end(), z);
        if (it == unique_z.end() || *it != z) unique_z.insert(it, z);
    }

    std::vector<int> z_bins(static_cast<std::size_t>(n_molecules), 0);
    std::vector<std::string> layer_names;

    if (z_breaks || static_cast<int>(unique_z.size()) > max_z_slices) {
        std::vector<double> breaks;
        if (z_breaks) {
            breaks = *z_breaks;
        } else {
            if (verbose) {
                spdlog::warn("Too many z values (more than {}). Binning z-stack into {} layers " // GCOVR_EXCL_LINE: gcov dead block
                             "for polygon estimation. Increase the [plotting] max_z_slices "
                             "option to use more layers.",
                             max_z_slices, max_z_slices);
            }
            // The two clip quantiles from one copy of the column.
            std::vector<double> z_all(static_cast<std::size_t>(n_molecules));
            for (std::int64_t i = 0; i < n_molecules; ++i) {
                z_all[static_cast<std::size_t>(i)] = pos_data(2, i);
            }
            const double clip = std::min(1.0 / max_z_slices / 4.0, 0.025);
            const auto [lo, hi] = quantiles(std::move(z_all), clip, 1.0 - clip);
            breaks.assign(max_z_slices + 1, lo);
            const double step = (hi - lo) / max_z_slices;
            for (int i = 0; i <= max_z_slices; ++i) {
                breaks[i] = lo + step * i;
            }
        }

        layer_names.resize(max_z_slices);
        for (int i = 0; i < max_z_slices; ++i) {
            layer_names[i] = "[" + format_double(breaks[i]) + "," + format_double(breaks[i + 1]) + "]";
        }

        for (std::int64_t i = 0; i < n_molecules; ++i) {
            int bin = static_cast<int>(std::upper_bound(breaks.begin() + 1, breaks.end() - 1,
                                                        pos_data(2, i)) -
                                       (breaks.begin() + 1));
            bin = std::max(0, std::min(max_z_slices - 1, bin));
            z_bins[static_cast<std::size_t>(i)] = bin;
        }
    } else {
        layer_names.resize(unique_z.size());
        for (int i = 0; i < static_cast<int>(unique_z.size()); ++i) {
            layer_names[i] = format_double(unique_z[i]);
        }
        for (std::int64_t i = 0; i < n_molecules; ++i) {
            z_bins[static_cast<std::size_t>(i)] =
                static_cast<int>(std::lower_bound(unique_z.begin(), unique_z.end(),
                                                  pos_data(2, i)) - unique_z.begin());
        }
    }

    // The layers are independent: each is a function of its own molecules and
    // labels only, so they can be built in parallel (PREP-OD-4).
    const int n_layers = static_cast<int>(layer_names.size());
    std::vector<std::vector<IdxT>> layer_ids(static_cast<std::size_t>(n_layers));
    for (std::int64_t i = 0; i < n_molecules; ++i) {
        layer_ids[static_cast<std::size_t>(z_bins[static_cast<std::size_t>(i)])].push_back(static_cast<IdxT>(i));
    }
    // The layers are independent functions of their molecules and labels, so
    // they run on the pool: one layer per task (one mesh per layer in memory
    // at a time). A single layer keeps the pool for the layer itself.
    std::vector<PolygonCollection> layer_polygons(static_cast<std::size_t>(n_layers));
    auto build_layer = [&](std::int64_t layer) {
        const auto& ids = layer_ids[static_cast<std::size_t>(layer)];
        if (ids.empty()) return;
        const Eigen::MatrixXd pos_layer = subset_columns<IdxT>(pos_data, ids);
        std::vector<int> ass_layer(ids.size());
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(ids.size()); ++i) {
            ass_layer[static_cast<std::size_t>(i)] =
                assignment[static_cast<std::size_t>(ids[static_cast<std::size_t>(i)])];
        }
        layer_polygons[static_cast<std::size_t>(layer)] =
            boundary_polygons<IdxT>(pos_layer, ass_layer, 0.01, style);
    };
    if (n_layers == 1) build_layer(0);
    else parallel_for(0, n_layers, 1, build_layer);
    for (int layer = 0; layer < n_layers; ++layer) {
        if (layer_ids[static_cast<std::size_t>(layer)].empty()) continue;
        poly_stack.push_back({layer_names[static_cast<std::size_t>(layer)],
                              std::move(layer_polygons[static_cast<std::size_t>(layer)])});
    }

    return poly_stack;
}

template PolygonCollection boundary_polygons<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, const std::vector<int>&, double, PolygonStyle);
template PolygonCollection boundary_polygons<WideMoleculeIndex>(
    const Eigen::MatrixXd&, const std::vector<int>&, double, PolygonStyle);
template PolygonStack
boundary_polygons_auto<NarrowMoleculeIndex>(
    const Eigen::MatrixXd&, const std::vector<int>&, bool, bool, int, PolygonStyle,
    const std::vector<double>*);
template PolygonStack
boundary_polygons_auto<WideMoleculeIndex>(
    const Eigen::MatrixXd&, const std::vector<int>&, bool, bool, int, PolygonStyle,
    const std::vector<double>*);

} // namespace baysor
