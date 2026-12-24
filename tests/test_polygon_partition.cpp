// Tests for the partition cell polygons (PolygonStyle::Compact / Strict):
// polygons of cells that share no molecule position never overlap, checked
// with exact geometry (CGAL Epeck) on adversarial layouts; every cell with
// molecules gets a simple polygon; the result does not depend on the thread
// count; Strict keeps every molecule of a compact cell inside its polygon.

#include <gtest/gtest.h>

#include <CGAL/Boolean_set_operations_2.h>
#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <CGAL/Polygon_2.h>
#include <CGAL/Polygon_with_holes_2.h>

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/processing/utils/convex_hull.h"
#include "baysor/utils/options.h"
#include "baysor/utils/thread_pool.h"

#include "test_cov_helpers.h"

namespace {

using Kernel = CGAL::Exact_predicates_exact_constructions_kernel;
using ExactPolygon = CGAL::Polygon_2<Kernel>;
using ExactPolygonWithHoles = CGAL::Polygon_with_holes_2<Kernel>;
using baysor::PolygonCollection;
using baysor::PolygonStyle;

struct Layout {
    Eigen::MatrixXd pos;      // 2 x n (or 3 x n)
    std::vector<int> labels;  // 0 = noise
};

using baysor_test::PoolSizeGuard;

/// A Layout from rows of {x, y, label}; label 0 is noise.
Layout layout_of(const std::vector<std::array<double, 3>>& pts) {
    Layout d;
    d.pos.resize(2, static_cast<int>(pts.size()));
    for (size_t i = 0; i < pts.size(); ++i) {
        d.pos(0, i) = pts[i][0];
        d.pos(1, i) = pts[i][1];
        d.labels.push_back(static_cast<int>(pts[i][2]));
    }
    return d;
}

ExactPolygon to_exact(const Eigen::MatrixXd& poly) {
    ExactPolygon p;
    for (int j = 0; j < poly.cols(); ++j) p.push_back(Kernel::Point_2(poly(0, j), poly(1, j)));
    if (p.orientation() == CGAL::CLOCKWISE) p.reverse_orientation();
    return p;
}

// Cells that share a molecule position intersect in space; their polygons may
// overlap. Returns the label pairs that do.
std::set<std::pair<int, int>> cells_sharing_positions(const Layout& d) {
    std::map<std::pair<double, double>, std::set<int>> at;
    for (int i = 0; i < d.pos.cols(); ++i) {
        if (d.labels[i] > 0) at[{d.pos(0, i), d.pos(1, i)}].insert(d.labels[i]);
    }
    std::set<std::pair<int, int>> out;
    for (const auto& [p, ls] : at) {
        for (int a : ls) for (int b : ls) if (a < b) out.insert({a, b});
    }
    return out;
}

const Eigen::MatrixXd& polygon_of(const PolygonCollection& polys, int cell) {
    const auto* entry = baysor_test::find_cell_polygon(polys, cell);
    EXPECT_NE(entry, nullptr) << "missing cell " << cell;
    return entry->polygon;
}

// Exact checks of one polygon collection: every cell with molecules has a
// simple polygon of at least three vertices, and the regularised intersection
// of every two polygons of cells sharing no position has exactly zero area.
void expect_valid_partition(const Layout& d, const PolygonCollection& polys,
                            bool neighbours_touch = true) {
    std::set<int> cells;
    for (int l : d.labels) if (l > 0) cells.insert(l);
    ASSERT_EQ(polys.size(), cells.size());
    const auto sharing = cells_sharing_positions(d);

    std::vector<std::pair<int, ExactPolygon>> exact;
    for (const auto& entry : polys) {
        const Eigen::MatrixXd& poly = entry.polygon;
        ASSERT_EQ(poly.rows(), 2) << entry.cell;
        ASSERT_GE(poly.cols(), 3) << entry.cell;
        ExactPolygon p = to_exact(poly);
        ASSERT_TRUE(p.is_simple()) << entry.cell;
        exact.emplace_back(static_cast<int>(entry.cell), std::move(p));
    }
    int n_pairs = 0;
    for (size_t i = 0; i < exact.size(); ++i) {
        for (size_t j = i + 1; j < exact.size(); ++j) {
            const int a = std::min(exact[i].first, exact[j].first);
            const int b = std::max(exact[i].first, exact[j].first);
            if (sharing.count({a, b})) continue;
            const auto bi = exact[i].second.bbox(), bj = exact[j].second.bbox();
            if (!CGAL::do_overlap(bi, bj)) continue;
            ++n_pairs;
            std::vector<ExactPolygonWithHoles> inter;
            CGAL::intersection(exact[i].second, exact[j].second, std::back_inserter(inter));
            Kernel::FT area = 0;
            for (const auto& pw : inter) {
                area += pw.outer_boundary().area();
                for (auto h = pw.holes_begin(); h != pw.holes_end(); ++h) area += h->area();
            }
            EXPECT_EQ(area, Kernel::FT(0)) << "cells " << a << " and " << b << " overlap by "
                                           << CGAL::to_double(area);
        }
    }
    if (neighbours_touch) EXPECT_GT(n_pairs, 0);
}

// Gaussian blobs whose centres are closer than their spread, so molecules of
// neighbouring cells interleave, plus uniform noise.
Layout interleaved_blobs(unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> g(0.0, 2.2);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::array<double, 3>> pts;
    int cell = 0;
    for (int cx = 0; cx < 5; ++cx) {
        for (int cy = 0; cy < 5; ++cy) {
            ++cell;
            const double x0 = cx * 5.0 + 2.0 * u(rng), y0 = cy * 5.0 + 2.0 * u(rng);
            const int n = 5 + static_cast<int>(60 * u(rng));
            for (int k = 0; k < n; ++k) pts.push_back({x0 + g(rng), y0 + g(rng), double(cell)});
        }
    }
    for (int k = 0; k < 150; ++k) pts.push_back({-4.0 + 32.0 * u(rng), -4.0 + 32.0 * u(rng), 0.0});
    return layout_of(pts);
}

// Integer lattice (every unit square is cocircular) with random labels in
// small patches, duplicated positions with different cells, single- and
// two-molecule cells, and a cell spread over far-apart fragments.
Layout degenerate_lattice(unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pick(0, 99);
    std::vector<std::array<double, 3>> pts;
    for (int x = 0; x < 24; ++x) {
        for (int y = 0; y < 24; ++y) {
            int l = 1 + (x / 4) + 6 * (y / 4);
            const int r = pick(rng);
            if (r < 8) l = 0;
            else if (r < 16) l = 1 + pick(rng) % 36;
            pts.push_back({double(x), double(y), double(l)});
        }
    }
    pts.push_back({3.0, 3.0, 40.0});    // duplicate of a lattice point, other cell
    pts.push_back({30.0, 30.0, 41.0});  // single-molecule cell far away
    pts.push_back({30.0, 32.0, 42.0});  // two-molecule cell
    pts.push_back({31.0, 32.5, 42.0});
    for (int k = 0; k < 4; ++k) pts.push_back({40.0 + 9.0 * k, -6.0, 43.0});  // fragments
    return layout_of(pts);
}

// Cell 1 is a ring around cell 2, with noise inside and outside: the hole of
// cell 1 holds cell 2, so filling it would cover cell 2.
Layout ring_around_cell() {
    std::vector<std::array<double, 3>> pts;
    for (int k = 0; k < 120; ++k) {
        const double a = 2.0 * baysor::kPi * k / 120.0;
        for (double r : {6.0, 7.0, 8.0}) pts.push_back({r * std::cos(a + r), r * std::sin(a + r), 1.0});
    }
    for (int k = 0; k < 40; ++k) {
        const double a = 2.0 * baysor::kPi * k / 40.0;
        for (double r : {0.5, 1.5, 2.5}) pts.push_back({r * std::cos(a), r * std::sin(a), 2.0});
    }
    for (int k = 0; k < 24; ++k) {
        const double a = 2.0 * baysor::kPi * k / 24.0;
        pts.push_back({4.2 * std::cos(a), 4.2 * std::sin(a), 0.0});
        pts.push_back({10.5 * std::cos(a), 10.5 * std::sin(a), 0.0});
    }
    return layout_of(pts);
}

bool same_polygons(const PolygonCollection& a, const PolygonCollection& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].cell != b[i].cell || a[i].polygon.cols() != b[i].polygon.cols()) return false;
        if ((a[i].polygon - b[i].polygon).cwiseAbs().maxCoeff() != 0.0) return false;
    }
    return true;
}

} // namespace

TEST(PolygonPartition, InterleavedBlobsNeverOverlap) {
    for (unsigned seed : {1u, 2u, 3u}) {
        SCOPED_TRACE(seed);
        const Layout d = interleaved_blobs(seed);
        for (PolygonStyle style : {PolygonStyle::Compact, PolygonStyle::Strict}) {
            expect_valid_partition(d, baysor::boundary_polygons(d.pos, d.labels, 0.01, style));
        }
    }
}

TEST(PolygonPartition, DegenerateLatticeNeverOverlaps) {
    for (unsigned seed : {7u, 8u}) {
        SCOPED_TRACE(seed);
        const Layout d = degenerate_lattice(seed);
        for (PolygonStyle style : {PolygonStyle::Compact, PolygonStyle::Strict}) {
            expect_valid_partition(d, baysor::boundary_polygons(d.pos, d.labels, 0.01, style));
        }
    }
}

TEST(PolygonPartition, EnclosingCellLeavesTheEnclosedCellUncovered) {
    const Layout d = ring_around_cell();
    for (PolygonStyle style : {PolygonStyle::Compact, PolygonStyle::Strict}) {
        const auto polys = baysor::boundary_polygons(d.pos, d.labels, 0.01, style);
        expect_valid_partition(d, polys);
        // The ring keeps most of its area: a narrow corridor, not a cut-off.
        const double ring = std::abs(baysor::polygon_area(polygon_of(polys, 1)));
        EXPECT_GT(ring, 0.6 * baysor::kPi * (8.0 * 8.0 - 6.0 * 6.0));
    }
}


TEST(PolygonPartition, ZLayersNeverOverlap) {
    Layout d2 = interleaved_blobs(5);
    Layout d;
    const int n = static_cast<int>(d2.pos.cols());
    d.pos.resize(3, 3 * n);
    for (int z = 0; z < 3; ++z) {
        for (int i = 0; i < n; ++i) {
            d.pos(0, z * n + i) = d2.pos(0, i) + 0.3 * z;
            d.pos(1, z * n + i) = d2.pos(1, i) - 0.2 * z;
            d.pos(2, z * n + i) = double(z);
            d.labels.push_back(d2.labels[i]);
        }
    }
    for (PolygonStyle style : {PolygonStyle::Compact, PolygonStyle::Strict}) {
        const auto stack =
            baysor::boundary_polygons_auto(d.pos, d.labels, true, style, {});
        ASSERT_EQ(stack.size(), 4u);
        for (int z = 0; z < 3; ++z) {
            Layout layer;
            layer.pos = d.pos.block(0, z * n, 2, n);
            layer.labels.assign(d.labels.begin() + z * n, d.labels.begin() + (z + 1) * n);
            SCOPED_TRACE(stack[z + 1].first);
            expect_valid_partition(layer, stack[z + 1].second);
        }
    }
}

TEST(PolygonPartition, CompactCellStaysNearItsHullAndIgnoresNoiseInside) {
    // One disc-shaped cell with noise sprinkled inside and around it, and a
    // neighbour far enough that only noise lies between them.
    std::mt19937 rng(21);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::array<double, 3>> pts;
    for (int k = 0; k < 300; ++k) {
        const double r = 5.0 * std::sqrt(u(rng)), a = 2.0 * baysor::kPi * u(rng);
        pts.push_back({r * std::cos(a), r * std::sin(a), 1.0});
        pts.push_back({20.0 + r * std::cos(a), r * std::sin(a), 2.0});
    }
    for (int k = 0; k < 400; ++k) pts.push_back({-10.0 + 40.0 * u(rng), -12.0 + 24.0 * u(rng), 0.0});
    const Layout d = layout_of(pts);
    const auto compact = baysor::boundary_polygons(d.pos, d.labels, 0.01, PolygonStyle::Compact);
    expect_valid_partition(d, compact, /*neighbours_touch=*/false);

    const ExactPolygon cell = to_exact(polygon_of(compact, 1));
    double max_r = 0.0;
    for (const auto& v : cell.vertices()) max_r = std::max(max_r, std::hypot(CGAL::to_double(v.x()), CGAL::to_double(v.y())));
    // The molecules reach radius ~5 with ~0.5 spacing: the outline stays
    // within about a spacing of them instead of reaching into the noise.
    EXPECT_LT(max_r, 6.0);
    // Noise well inside the cell does not dent it.
    int noise_inside = 0, noise_outside = 0;
    for (int i = 0; i < d.pos.cols(); ++i) {
        if (d.labels[i] != 0 || std::hypot(d.pos(0, i), d.pos(1, i)) > 4.0) continue;
        const auto side = cell.bounded_side(Kernel::Point_2(d.pos(0, i), d.pos(1, i)));
        (side == CGAL::ON_UNBOUNDED_SIDE ? noise_outside : noise_inside)++;
    }
    EXPECT_GT(noise_inside, 0);
    EXPECT_EQ(noise_outside, 0);
}

TEST(PolygonPartition, ResultDoesNotDependOnTheThreadCount) {
    const Layout d = interleaved_blobs(4);
    for (PolygonStyle style : {PolygonStyle::Compact, PolygonStyle::Strict}) {
        SCOPED_TRACE(static_cast<int>(style));
        PolygonCollection one, three;
        {
            PoolSizeGuard g(1);
            one = baysor::boundary_polygons(d.pos, d.labels, 0.01, style);
        }
        {
            PoolSizeGuard g(3);
            three = baysor::boundary_polygons(d.pos, d.labels, 0.01, style);
        }
        EXPECT_TRUE(same_polygons(one, three));
    }
}

TEST(PolygonPartition, CellPolygonDoesNotDependOnOtherCellsLabels) {
    // Three cells with a duplicate pair inside the first one; relabelling the
    // other cells (keeping their grouping and order) leaves the first
    // cell's polygon unchanged in every style.
    const Layout d = layout_of({
        {0.0, 0.0, 1.0}, {2.0, 0.0, 1.0}, {2.0, 2.0, 1.0}, {0.0, 2.0, 1.0},
        {1.0, 1.0, 1.0}, {1.0, 1.0, 1.0}, {3.0, 1.0, 1.0},
        {10.0, 0.0, 2.0}, {12.0, 0.0, 2.0}, {12.0, 2.0, 2.0}, {10.0, 2.0, 2.0},
        {11.0, 1.0, 2.0},
        {20.0, 0.0, 3.0}, {22.0, 0.0, 3.0}, {22.0, 2.0, 3.0},
    });
    Layout relabelled = d;
    for (int& l : relabelled.labels) {
        if (l != 1) l += 100;
    }
    for (PolygonStyle style : {PolygonStyle::Compact, PolygonStyle::Strict}) {
        SCOPED_TRACE(static_cast<int>(style));
        const auto base = baysor::boundary_polygons(d.pos, d.labels, 0.01, style);
        const auto other = baysor::boundary_polygons(relabelled.pos, relabelled.labels, 0.01, style);
        const auto* a = baysor_test::find_cell_polygon(base, 1);
        const auto* b = baysor_test::find_cell_polygon(other, 1);
        ASSERT_NE(a, nullptr);
        ASSERT_NE(b, nullptr);
        ASSERT_EQ(a->polygon.cols(), b->polygon.cols());
        EXPECT_EQ(a->polygon, b->polygon);
    }
}

TEST(PolygonPartition, StrictKeepsCompactCellsMoleculesInside) {
    // Well separated compact cells: one section each, so Strict puts every
    // molecule inside (or on) its own polygon and none inside another one.
    std::mt19937 rng(11);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<std::array<double, 3>> pts;
    for (int c = 0; c < 9; ++c) {
        for (int k = 0; k < 40; ++k) pts.push_back({(c % 3) * 7.0 + g(rng), (c / 3) * 7.0 + g(rng), double(c + 1)});
    }
    const Layout d = layout_of(pts);
    const auto polys = baysor::boundary_polygons(d.pos, d.labels, 0.01, PolygonStyle::Strict);
    expect_valid_partition(d, polys, /*neighbours_touch=*/false);
    std::map<int, ExactPolygon> exact;
    for (const auto& entry : polys) exact.emplace(static_cast<int>(entry.cell), to_exact(entry.polygon));
    for (int i = 0; i < d.pos.cols(); ++i) {
        const Kernel::Point_2 p(d.pos(0, i), d.pos(1, i));
        for (const auto& [c, poly] : exact) {
            const auto side = poly.bounded_side(p);
            if (c == d.labels[i]) EXPECT_NE(side, CGAL::ON_UNBOUNDED_SIDE) << "molecule " << i;
            else EXPECT_NE(side, CGAL::ON_BOUNDED_SIDE) << "molecule " << i << " in cell " << c;
        }
    }
}

// The partition mesh keeps its vertex, triangle and edge ids and their
// offsets at 32 bits while a call fits them (about 179 M molecules: two
// triangles per molecule and up to six adjacency entries per subdivided
// triangle) and at 64 bits above: the width follows the call's size alone,
// known before the triangulation, and no size is refused.
TEST(PolygonPartition, IdWidthFollowsTheCallSize) {
    using baysor::detail::partition_ids_are_wide;
    constexpr std::int64_t k_max = std::numeric_limits<int>::max();
    baysor_test::ScopedEnv width("BAYSOR_FORCE_WIDE_INDICES", nullptr);
    EXPECT_EQ(baysor::kMaxNarrowPartitionMolecules, k_max / 12);
    EXPECT_FALSE(partition_ids_are_wide(0));
    EXPECT_FALSE(partition_ids_are_wide(1000000));
    EXPECT_FALSE(partition_ids_are_wide(k_max / 12 - 1));
    EXPECT_FALSE(partition_ids_are_wide(k_max / 12));
    EXPECT_TRUE(partition_ids_are_wide(k_max / 12 + 1));
    EXPECT_TRUE(partition_ids_are_wide(k_max));
    EXPECT_TRUE(partition_ids_are_wide(std::int64_t{3'000'000'000}));
    {
        baysor_test::ScopedEnv forced("BAYSOR_FORCE_WIDE_INDICES", "1");
        EXPECT_TRUE(partition_ids_are_wide(10));
    }
}

// The 64-bit partition draws exactly the 32-bit one's polygons (2D calls and
// the per-layer calls of a 3D stack), in both styles.
TEST(PolygonPartition, WideIdsDrawTheSamePolygons) {
    auto both = [](const auto& draw) {
        baysor_test::ScopedEnv width("BAYSOR_FORCE_WIDE_INDICES", nullptr);
        const auto narrow = draw();
        baysor_test::ScopedEnv forced("BAYSOR_FORCE_WIDE_INDICES", "1");
        return std::make_pair(narrow, draw());
    };
    std::vector<Layout> layouts = {interleaved_blobs(1), degenerate_lattice(7),
                                   ring_around_cell()};
    for (std::size_t k = 0; k < layouts.size(); ++k) {
        const Layout& d = layouts[k];
        for (PolygonStyle style : {PolygonStyle::Compact, PolygonStyle::Strict}) {
            SCOPED_TRACE("layout " + std::to_string(k) + " style " +
                         std::to_string(static_cast<int>(style)));
            const auto [narrow, wide] = both(
                [&]() { return baysor::boundary_polygons(d.pos, d.labels, 0.01, style); });
            ASSERT_FALSE(narrow.empty());
            EXPECT_TRUE(same_polygons(narrow, wide));
        }
    }
    const Layout d2 = interleaved_blobs(5);
    Layout d;
    const int n = static_cast<int>(d2.pos.cols());
    d.pos.resize(3, 2 * n);
    for (int z = 0; z < 2; ++z) {
        for (int i = 0; i < n; ++i) {
            d.pos(0, z * n + i) = d2.pos(0, i) + 0.3 * z;
            d.pos(1, z * n + i) = d2.pos(1, i);
            d.pos(2, z * n + i) = double(z);
            d.labels.push_back(d2.labels[i]);
        }
    }
    const auto [narrow, wide] = both(
        [&]() { return baysor::boundary_polygons_auto(d.pos, d.labels, true,
                                                      PolygonStyle::Compact, {}); });
    ASSERT_EQ(narrow.size(), 3u);
    ASSERT_EQ(wide.size(), narrow.size());
    for (std::size_t l = 0; l < narrow.size(); ++l) {
        EXPECT_EQ(narrow[l].first, wide[l].first);
        EXPECT_TRUE(same_polygons(narrow[l].second, wide[l].second)) << narrow[l].first;
    }
}

TEST(PolygonPartition, StyleNamesParseAndValidate) {
    EXPECT_EQ(baysor::parse_polygon_style("compact"), PolygonStyle::Compact);
    EXPECT_EQ(baysor::parse_polygon_style("strict"), PolygonStyle::Strict);
    EXPECT_THROW(baysor::parse_polygon_style("hull"), std::invalid_argument);
    // The removed styles are refused, naming the two that exist.
    EXPECT_THROW_MSG(baysor::parse_polygon_style("legacy"), std::invalid_argument, "compact");
    EXPECT_THROW_MSG(baysor::parse_polygon_style("smooth"), std::invalid_argument, "strict");

    baysor::PlottingOptions opts;
    EXPECT_EQ(opts.polygon_style, "compact");  // the chunk line keeps its polygons by default
    opts.polygon_style = "hull";
    EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(opts, 10, 10), std::runtime_error,
                     "compact");
    EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(opts, 10, 10), std::runtime_error,
                     "strict");
    // Values no released key accepted are ordinary unknown values: the
    // generic error refuses them.
    opts.polygon_style = "legacy";
    EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(opts, 10, 10), std::runtime_error,
                     "polygon_style");
    opts.polygon_style = "smooth";
    EXPECT_THROW_MSG(baysor::fill_and_check_plotting_options(opts, 10, 10), std::runtime_error,
                     "polygon_style");
}
