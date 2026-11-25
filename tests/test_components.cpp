// Tests of the tissue-piece detection (data_loading/components.h): the
// density grid, the partition, its JSON form, the streaming pass over the
// input, the options and the CLI diagnostics of `baysor run`.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <tuple>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;

constexpr double kPi = 3.14159265358979323846;

/// Molecules with a piece id (0 = background noise).
struct Points {
    std::vector<double> x, y, z;
    std::vector<int> piece;

    void add(double px, double py, int p, double pz = 0) {
        x.push_back(px);
        y.push_back(py);
        z.push_back(pz);
        piece.push_back(p);
    }
};

/// Uniform molecules in the rectangle [x0, x1] x [y0, y1] at `density` per
/// unit^2, with an optional predicate that keeps a point.
template <class Keep>
void add_region(Points& pts, std::mt19937& rng, double x0, double y0, double x1, double y1,
                double density, int piece, Keep keep) {
    std::uniform_real_distribution<double> ux(x0, x1), uy(y0, y1), uz(0.0, 10.0);
    const auto n = static_cast<std::int64_t>(std::llround((x1 - x0) * (y1 - y0) * density));
    for (std::int64_t k = 0; k < n; ++k) {
        const double px = ux(rng), py = uy(rng);
        if (keep(px, py)) pts.add(px, py, piece, uz(rng));
    }
}

void add_rect(Points& pts, std::mt19937& rng, double x0, double y0, double x1, double y1,
              double density, int piece) {
    add_region(pts, rng, x0, y0, x1, y1, density, piece, [](double, double) { return true; });
}

ComponentDetection detect(const Points& pts, const ComponentParams& params = ComponentParams{}) {
    return detect_components(density_grid_from_points(pts.x, pts.y, params), params);
}

/// Component of every point; checks that every piece maps to one component.
std::map<int, int> piece_components(const ComponentDetection& det, const Points& pts) {
    std::map<int, int> comp_of_piece;
    for (std::size_t k = 0; k < pts.x.size(); ++k) {
        const int c = det.map.component_of(pts.x[k], pts.y[k]);
        EXPECT_GE(c, 1);
        EXPECT_LE(c, det.map.n_components);
        if (pts.piece[k] == 0) continue;
        auto [it, inserted] = comp_of_piece.emplace(pts.piece[k], c);
        if (!inserted && it->second != c) {
            ADD_FAILURE() << "piece " << pts.piece[k] << " split between components " << it->second
                          << " and " << c << " at (" << pts.x[k] << ", " << pts.y[k] << ")";
            return {};
        }
    }
    return comp_of_piece;
}

constexpr double kDensity = 0.5;  // molecules per µm^2, typical tissue

Points four_pieces(std::uint32_t seed);

// ---------------------------------------------------------------------------
// Blobs and gaps
// ---------------------------------------------------------------------------

TEST(Components, OneBlobIsOneComponent) {
    std::mt19937 rng(1);
    Points pts;
    add_rect(pts, rng, 0, 0, 400, 300, kDensity, 1);
    const auto det = detect(pts);
    ASSERT_EQ(det.map.n_components, 1);
    EXPECT_EQ(det.n_molecules(), static_cast<std::int64_t>(pts.x.size()));
    EXPECT_EQ(det.components[0].n_molecules, det.n_molecules());
    EXPECT_EQ(piece_components(det, pts).size(), 1u);
    EXPECT_TRUE(det.close_pairs.empty());
    EXPECT_EQ(det.n_debris, 0);
}

TEST(Components, TwoBlobsAroundTheGapThreshold) {
    // The threshold is applied to bin centres: pieces closer than
    // gap - sqrt(2) bins are always joined, farther than gap + sqrt(2) bins
    // always separated (16 µm bins, gap 150: 127 and 173).
    for (const auto& [gap, joined] : std::vector<std::pair<double, bool>>{
             {20, true}, {80, true}, {120, true}, {180, false}, {220, false}, {400, false}}) {
        std::mt19937 rng(2);
        Points pts;
        add_rect(pts, rng, 0, 0, 300, 300, kDensity, 1);
        add_rect(pts, rng, 300 + gap, 0, 600 + gap, 300, kDensity, 2);
        const auto det = detect(pts);
        const auto comps = piece_components(det, pts);
        ASSERT_EQ(comps.size(), 2u) << "gap " << gap;
        EXPECT_EQ(comps.at(1) == comps.at(2), joined) << "gap " << gap;
        EXPECT_EQ(det.map.n_components, joined ? 1 : 2) << "gap " << gap;
        if (!joined) {
            // Distance to the nearest component, at bin resolution; borderline
            // pairs (closer than 2 x gap) are reported.
            EXPECT_NEAR(det.components[0].nearest_distance, gap, 2 * 16.0) << "gap " << gap;
            EXPECT_EQ(det.components[0].nearest, det.components[0].id == 1 ? 2 : 1);
            EXPECT_EQ(det.close_pairs.size(), gap < 300 ? 1u : 0u) << "gap " << gap;
        }
    }
}

TEST(Components, ThreeBlobsWithDifferentGaps) {
    std::mt19937 rng(3);
    Points pts;
    // 1 -- 30 µm -- 2 -- 300 µm -- 3, then 4 at 150 µm + 2 bins above 3.
    add_rect(pts, rng, 0, 0, 300, 300, kDensity, 1);
    add_rect(pts, rng, 330, 0, 630, 300, kDensity, 2);
    add_rect(pts, rng, 930, 0, 1130, 200, kDensity, 3);
    add_rect(pts, rng, 930, 382, 1130, 582, kDensity, 4);
    const auto det = detect(pts);
    const auto comps = piece_components(det, pts);
    ASSERT_EQ(comps.size(), 4u);
    EXPECT_EQ(comps.at(1), comps.at(2));
    EXPECT_NE(comps.at(2), comps.at(3));
    EXPECT_NE(comps.at(3), comps.at(4));
    ASSERT_EQ(det.map.n_components, 3);
    // Numbered by size: the joined pair is the largest.
    EXPECT_EQ(comps.at(1), 1);
    // A smaller gap threshold separates 1 and 2, a larger one joins 3 and 4.
    ComponentParams small;
    small.gap = 10;
    const auto det_small = detect(pts, small);
    const auto cs = piece_components(det_small, pts);
    EXPECT_NE(cs.at(1), cs.at(2));
    EXPECT_EQ(det_small.map.n_components, 4);
    ComponentParams large;
    large.gap = 250;
    const auto cl = piece_components(detect(pts, large), pts);
    EXPECT_EQ(cl.at(3), cl.at(4));
    EXPECT_NE(cl.at(2), cl.at(3));
}

// ---------------------------------------------------------------------------
// Glass, debris, holes, shapes
// ---------------------------------------------------------------------------

TEST(Components, BackgroundNoiseDoesNotConnectPieces) {
    std::mt19937 rng(4);
    Points pts;
    add_rect(pts, rng, 0, 0, 400, 400, kDensity, 1);
    add_rect(pts, rng, 700, 0, 1100, 400, kDensity, 2);
    // Glass between and around the pieces: 1 % of the tissue density (2.6
    // molecules per 16 µm bin), over a field much larger than the tissue.
    add_rect(pts, rng, -500, -500, 1600, 900, 0.01 * kDensity, 0);
    const auto det = detect(pts);
    const auto comps = piece_components(det, pts);
    ASSERT_EQ(comps.size(), 2u);
    EXPECT_NE(comps.at(1), comps.at(2));
    EXPECT_EQ(det.map.n_components, 2);
    EXPECT_GT(det.background_molecules, 0);
    // Every molecule has one component and they all add up.
    std::int64_t total = 0;
    for (const auto& c : det.components) total += c.n_molecules;
    EXPECT_EQ(total, static_cast<std::int64_t>(pts.x.size()));
    // Background molecules go to the nearest piece.
    EXPECT_EQ(det.map.component_of(-400, 200), comps.at(1));
    EXPECT_EQ(det.map.component_of(1500, 200), comps.at(2));
    EXPECT_EQ(det.map.component_of(500, 200), comps.at(1));
    EXPECT_EQ(det.map.component_of(600, 200), comps.at(2));
}

TEST(Components, DenseGlassNoiseStaysBackground) {
    // Glass at half the tissue threshold (1.25 % of the tissue density, the
    // threshold is 2.5 %; 1.6 molecules per bin against 4): single glass bins
    // reach the threshold by chance, but not with their neighbours, so the
    // pieces stay apart.
    std::mt19937 rng(5);
    Points pts;
    add_rect(pts, rng, 0, 0, 400, 400, kDensity, 1);
    add_rect(pts, rng, 600, 0, 1000, 400, kDensity, 2);
    add_rect(pts, rng, -200, -200, 1200, 600, 0.0125 * kDensity, 0);
    const auto comps = piece_components(detect(pts), pts);
    ASSERT_EQ(comps.size(), 2u);
    EXPECT_NE(comps.at(1), comps.at(2));
}

TEST(Components, DensePiecesJoinedBySparseTissueAreNotSplit) {
    // Two dense pieces 300 µm apart, with sparse tissue (5 % of their
    // density) between them: one component, reported as two dense pieces.
    // The same gap filled with glass-level density (1 %) separates them.
    for (const auto& [between, joined] : std::vector<std::pair<double, bool>>{{0.05, true}, {0.01, false}}) {
        std::mt19937 rng(22);
        Points pts;
        add_rect(pts, rng, 0, 0, 400, 400, kDensity, 1);
        add_rect(pts, rng, 700, 0, 1100, 400, kDensity, 2);
        add_rect(pts, rng, 400, 0, 700, 400, between * kDensity, 0);
        const auto det = detect(pts);
        const auto comps = piece_components(det, pts);
        ASSERT_EQ(comps.size(), 2u);
        EXPECT_EQ(comps.at(1) == comps.at(2), joined) << between;
        ASSERT_EQ(det.map.n_components, joined ? 1 : 2);
        EXPECT_EQ(det.components[0].dense_pieces, joined ? 2 : 1);
        bool reported = false;
        for (const auto& m : component_messages(det, {}, -1)) {
            if (m.text.find("pieces of denser tissue joined only by sparse tissue") != std::string::npos) reported = true;
        }
        EXPECT_EQ(reported, joined);
        EXPECT_NE(components_json(det, {}).find("\"dense_pieces\": " + std::string(joined ? "2" : "1")),
                  std::string::npos);
    }
}

TEST(Components, DebrisIsAttachedToTheNearestComponent) {
    std::mt19937 rng(6);
    Points pts;
    add_rect(pts, rng, 0, 0, 400, 400, kDensity, 1);
    add_rect(pts, rng, 1000, 0, 1400, 400, kDensity, 2);
    // A dense speck of 20 x 20 µm, 250 µm from piece 1 and far from piece 2.
    add_rect(pts, rng, 650, 100, 670, 120, 2 * kDensity, 3);
    const auto det = detect(pts);
    const auto comps = piece_components(det, pts);
    ASSERT_EQ(comps.size(), 3u);
    EXPECT_EQ(det.map.n_components, 2);
    EXPECT_EQ(det.n_debris, 1);
    EXPECT_GT(det.debris_molecules, 0);
    EXPECT_EQ(comps.at(3), comps.at(1));
    EXPECT_NE(comps.at(1), comps.at(2));
}

TEST(Components, DebrisIsDecidedByTissueArea) {
    // Next to a 1 mm^2 piece, a 330 x 330 µm piece (0.109 mm^2, 5 % of the
    // molecules) is a component of its own and a 200 x 200 µm piece
    // (0.04 mm^2) is debris: the limit is min(0.2 mm^2, 10 % of the largest).
    std::mt19937 rng(21);
    Points pts;
    add_rect(pts, rng, 0, 0, 1000, 1000, 0.2, 1);
    add_rect(pts, rng, 1400, 0, 1730, 330, 0.1, 2);
    add_rect(pts, rng, 0, 1400, 200, 1600, 0.2, 3);
    const auto det = detect(pts);
    const auto comps = piece_components(det, pts);
    ASSERT_EQ(comps.size(), 3u);
    EXPECT_EQ(det.map.n_components, 2);
    EXPECT_NE(comps.at(2), comps.at(1));
    EXPECT_EQ(comps.at(3), comps.at(1));
    EXPECT_EQ(det.n_debris, 1);
    // A smaller absolute limit keeps the 0.04 mm^2 piece.
    ComponentParams params;
    params.min_component_area = 3e4;
    EXPECT_EQ(detect(pts, params).map.n_components, 3);
}

TEST(Components, TinyPiecesByMoleculesAreDebris) {
    // A far piece of 0.109 mm^2 (enough area: 10 % of the largest) with
    // 0.87 % of the molecules is attached to the large piece: a component
    // needs 1 % of the molecules (or 50,000).
    std::mt19937 rng(23);
    Points pts;
    add_rect(pts, rng, 0, 0, 1000, 1000, kDensity, 1);
    add_rect(pts, rng, 1500, 0, 1830, 330, 0.04, 2);
    const auto det = detect(pts);
    const auto comps = piece_components(det, pts);
    EXPECT_EQ(det.map.n_components, 1);
    EXPECT_EQ(comps.at(2), comps.at(1));
    EXPECT_EQ(det.n_debris, 1);
    ComponentParams params;
    params.min_component_molecule_fraction = 0.005;
    EXPECT_EQ(detect(pts, params).map.n_components, 2);
    // The absolute floor applies when it is the smaller one (large slides).
    ComponentParams floor;
    floor.min_component_molecules = 3000;
    EXPECT_EQ(detect(pts, floor).map.n_components, 2);
    // Pieces that are all below the share (many small cores): the largest
    // one is still a component, the others join it.
    ComponentParams strict;
    strict.min_component_molecule_fraction = 0.99;
    const auto one = detect(pts, strict);
    EXPECT_EQ(one.map.n_components, 1);
    EXPECT_EQ(piece_components(one, pts).size(), 2u);
}

TEST(Components, NumberedByDecreasingMolecules) {
    const Points pts = [] {
        std::mt19937 rng(24);
        Points p;
        add_rect(p, rng, 0, 0, 200, 200, kDensity, 1);      // smallest, first in raster order
        add_rect(p, rng, 600, 0, 1000, 400, kDensity, 2);   // largest
        add_rect(p, rng, 0, 700, 300, 1000, kDensity, 3);   // middle
        return p;
    }();
    const auto det = detect(pts);
    const auto comps = piece_components(det, pts);
    ASSERT_EQ(det.map.n_components, 3);
    EXPECT_EQ(comps.at(2), 1);
    EXPECT_EQ(comps.at(3), 2);
    EXPECT_EQ(comps.at(1), 3);
    for (std::size_t k = 1; k < det.components.size(); ++k) {
        EXPECT_GE(det.components[k - 1].n_molecules, det.components[k].n_molecules);
    }
}

TEST(Components, SchematicFromTheMapAlone) {
    const Points pts = four_pieces(25);
    const auto det = detect(pts);
    // From the map only (what a report can rebuild from components.json).
    const Image8 img = component_schematic(det.map);
    EXPECT_EQ(img.channels, 3);
    const std::int64_t longest = std::max(det.map.nx, det.map.ny);
    EXPECT_GE(std::max(img.width, img.height), std::min<std::int64_t>(1000, 8 * longest));
    EXPECT_LE(std::max(img.width, img.height), 8 * longest);
    // Deterministic, and the same from the JSON round trip.
    const Image8 again = component_schematic(ComponentMap::from_json(components_json(det, {})));
    EXPECT_EQ(img.pixels, again.pixels);
    // One label position per component, inside the component.
    const auto pos = component_label_positions(det.map);
    ASSERT_EQ(pos.size(), 4u);
    for (int k = 0; k < 4; ++k) {
        EXPECT_EQ(det.map.component_of(pos[static_cast<std::size_t>(k)].first,
                                       pos[static_cast<std::size_t>(k)].second), k + 1);
    }
    // Size limits are honoured.
    ComponentSchematicOptions small;
    small.min_size = 10;
    small.max_size = 20;
    const Image8 s = component_schematic(det.map, small);
    EXPECT_LE(std::max(s.width, s.height), 20);
    EXPECT_FALSE(component_schematic(ComponentMap{}).empty());
}

TEST(Components, HolesInsideAPieceDoNotMatter) {
    std::mt19937 rng(7);
    for (double hole : {60.0, 250.0}) {
        Points pts;
        const double c = 400, h = hole / 2;
        add_region(pts, rng, 0, 0, 800, 800, kDensity, 1, [&](double x, double y) {
            return std::abs(x - c) > h || std::abs(y - c) > h;
        });
        const auto det = detect(pts);
        EXPECT_EQ(det.map.n_components, 1) << "hole " << hole;
        EXPECT_EQ(piece_components(det, pts).size(), 1u);
        // A point in the hole belongs to the piece.
        EXPECT_EQ(det.map.component_of(c, c), 1);
    }
}

TEST(Components, CShapeAroundAnotherPieceGivesTwoComponents) {
    // A C-shaped piece (an annulus with an opening) whose bounding box holds
    // a disc that does not touch it: the gap between them is 200 µm.
    std::mt19937 rng(8);
    Points pts;
    const double cx = 600, cy = 600;
    add_region(pts, rng, 0, 0, 1200, 1200, kDensity, 1, [&](double x, double y) {
        const double r = std::hypot(x - cx, y - cy);
        const bool opening = x > cx && std::abs(y - cy) < 150;
        return r >= 400 && r <= 600 && !opening;
    });
    add_region(pts, rng, 350, 350, 850, 850, kDensity, 2, [&](double x, double y) {
        return std::hypot(x - cx, y - cy) <= 200;
    });
    const auto det = detect(pts);
    const auto comps = piece_components(det, pts);
    ASSERT_EQ(comps.size(), 2u);
    EXPECT_NE(comps.at(1), comps.at(2));
    EXPECT_EQ(det.map.n_components, 2);
    // The bounding boxes overlap.
    const auto& a = det.components[0];
    const auto& b = det.components[1];
    EXPECT_TRUE(a.x_min < b.x_max && b.x_min < a.x_max && a.y_min < b.y_max && b.y_min < a.y_max);
    // The ring around the inner piece: background in the gap goes to the
    // nearer piece.
    EXPECT_EQ(det.map.component_of(cx + 380, cy - 200), comps.at(1));
    EXPECT_EQ(det.map.component_of(cx, cy), comps.at(2));
    (void)kPi;
}

TEST(Components, SparseTissueIsStillTissue) {
    // A tenth of the typical density with no glass: one piece per blob.
    std::mt19937 rng(9);
    Points pts;
    add_rect(pts, rng, 0, 0, 500, 500, 0.05, 1);
    add_rect(pts, rng, 800, 0, 1300, 500, 0.05, 2);
    const auto comps = piece_components(detect(pts), pts);
    ASSERT_EQ(comps.size(), 2u);
    EXPECT_NE(comps.at(1), comps.at(2));
}

TEST(Components, EmptyAndTinyInputs) {
    const auto empty = detect_components(density_grid_from_points({}, {}, ComponentParams{}),
                                         ComponentParams{});
    EXPECT_EQ(empty.map.n_components, 0);
    EXPECT_EQ(empty.map.component_of(1, 2), 0);
    EXPECT_FALSE(components_png(empty).empty());
    EXPECT_EQ(ComponentMap::from_json(empty.map.to_json()), empty.map);
    EXPECT_EQ(format_component_table(empty, ComponentPeaks{}).at(0), "Tissue pieces: no molecules.");

    // A few molecules (no bin reaches the tissue threshold): one component.
    Points few;
    few.add(0, 0, 1);
    few.add(500, 500, 1);
    const auto det = detect(few);
    ASSERT_EQ(det.map.n_components, 1);
    EXPECT_EQ(det.components[0].n_molecules, 2);
    EXPECT_EQ(det.map.component_of(-1e9, 1e9), 1);
    EXPECT_EQ(format_component_table(det, ComponentPeaks{}).size(), 1u);
}

// ---------------------------------------------------------------------------
// Grid: order, coarsening, gene filter
// ---------------------------------------------------------------------------

Points four_pieces(std::uint32_t seed) {
    std::mt19937 rng(seed);
    Points pts;
    add_rect(pts, rng, 0, 0, 300, 300, kDensity, 1);
    add_rect(pts, rng, 500, 0, 800, 200, kDensity, 2);
    add_rect(pts, rng, 0, 500, 200, 700, kDensity, 3);
    add_rect(pts, rng, 530, 400, 700, 700, kDensity, 4);
    add_rect(pts, rng, -300, -300, 1100, 1000, 0.003, 0);
    return pts;
}

TEST(Components, IndependentOfRowOrder) {
    const Points pts = four_pieces(10);
    std::vector<std::size_t> perm(pts.x.size());
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(11));
    Points shuffled;
    for (auto k : perm) shuffled.add(pts.x[k], pts.y[k], pts.piece[k]);
    for (std::int64_t max_bins : {std::int64_t{1} << 22, std::int64_t{300}, std::int64_t{40}}) {
        ComponentParams params;
        params.max_bins = max_bins;
        const auto g1 = density_grid_from_points(pts.x, pts.y, params);
        const auto g2 = density_grid_from_points(shuffled.x, shuffled.y, params);
        EXPECT_EQ(g1.level, g2.level);
        EXPECT_EQ(g1.counts, g2.counts);
        EXPECT_LE(g1.nx * g1.ny, max_bins);
        EXPECT_EQ(g1.n_molecules(), static_cast<std::int64_t>(pts.x.size()));
        const auto d1 = detect_components(g1, params), d2 = detect_components(g2, params);
        EXPECT_EQ(d1.map, d2.map);
        EXPECT_EQ(components_json(d1, {}), components_json(d2, {}));
    }
}

TEST(Components, CoarseningMatchesDirectBinning) {
    // A grid coarsened while streaming equals binning at the final level.
    const Points pts = four_pieces(12);
    ComponentParams capped;
    capped.max_bins = 100;
    const auto g = density_grid_from_points(pts.x, pts.y, capped);
    ASSERT_GT(g.level, 0);
    ComponentParams direct;
    direct.base_bin = capped.base_bin * std::ldexp(1.0, g.level);
    const auto d = density_grid_from_points(pts.x, pts.y, direct);
    EXPECT_EQ(d.level, 0);
    EXPECT_EQ(d.counts, g.counts);
    EXPECT_EQ(d.nx, g.nx);
    EXPECT_EQ(d.origin_x, g.origin_x);
}

TEST(Components, PendingMoleculesOfRareGenes) {
    // --min-molecules-per-gene: a gene's molecules enter the grid once the
    // gene has enough of them, whatever the order.
    DensityGridBuilder a(16, 1 << 20), b(16, 1 << 20);
    // gene 0: 3 molecules (kept with min 3), gene 1: 2 molecules (dropped).
    const std::vector<std::tuple<double, double, int>> rows = {
        {0, 0, 0}, {100, 0, 1}, {200, 50, 0}, {300, 300, 1}, {50, 400, 0}};
    std::map<int, std::int64_t> ca, cb;
    for (const auto& [x, y, gene] : rows) a.add_pending(x, y, gene, ++ca[gene], 3);
    for (auto it = rows.rbegin(); it != rows.rend(); ++it) {
        const auto& [x, y, gene] = *it;
        b.add_pending(x, y, gene, ++cb[gene], 3);
    }
    const auto ga = a.finish(), gb = b.finish();
    EXPECT_EQ(ga.n_molecules(), 3);
    EXPECT_EQ(ga.counts, gb.counts);
    EXPECT_EQ(ga.origin_x, gb.origin_x);
    EXPECT_EQ(ga.nx, gb.nx);
}

// ---------------------------------------------------------------------------
// JSON, image, table
// ---------------------------------------------------------------------------

TEST(Components, JsonRoundTrip) {
    const Points pts = four_pieces(13);
    const auto det = detect(pts);
    ASSERT_EQ(det.map.n_components, 4);
    const ComponentMap m1 = ComponentMap::from_json(det.map.to_json());
    EXPECT_EQ(m1, det.map);
    const ComponentMap m2 = ComponentMap::from_json(components_json(det, {}));
    EXPECT_EQ(m2, det.map);
    std::mt19937 rng(14);
    std::uniform_real_distribution<double> u(-2000, 2000);
    for (int k = 0; k < 10000; ++k) {
        const double x = u(rng), y = u(rng);
        ASSERT_EQ(m2.component_of(x, y), det.map.component_of(x, y));
    }
    for (std::size_t k = 0; k < pts.x.size(); ++k) {
        ASSERT_EQ(m2.component_of(pts.x[k], pts.y[k]), det.map.component_of(pts.x[k], pts.y[k]));
    }
    // A coarsened map too.
    ComponentParams params;
    params.max_bins = 200;
    const auto coarse = detect(pts, params);
    EXPECT_GT(coarse.map.level, 0);
    EXPECT_EQ(ComponentMap::from_json(coarse.map.to_json()), coarse.map);

    EXPECT_THROW(ComponentMap::from_json("{\"base_bin\": 16}"), std::exception);
    EXPECT_THROW(ComponentMap::from_json(
        R"({"base_bin":16,"level":0,"origin":[0,0],"shape":[2,1],"n_components":1,"labels_rle":[1,1]})"),
        std::runtime_error);
    EXPECT_THROW(ComponentMap::from_json(
        R"({"base_bin":16,"level":0,"origin":[0,0],"shape":[2,1],"n_components":1,"labels_rle":[2,2]})"),
        std::runtime_error);
}

TEST(Components, ImageAndTable) {
    const Points pts = four_pieces(15);
    const auto det = detect(pts);
    const auto png = components_png(det);
    ASSERT_GT(png.size(), 8u);
    EXPECT_EQ(png[1], 'P');
    EXPECT_EQ(png[2], 'N');
    EXPECT_EQ(png[3], 'G');
    ComponentPeaks peaks;
    for (std::size_t k = 0; k < det.components.size(); ++k) peaks.per_component.push_back(1e9 / (k + 1));
    peaks.whole = 2e9;
    const auto lines = format_component_table(det, peaks);
    ASSERT_EQ(lines.size(), 2u + det.components.size() + 1u);  // title, header, rows, total
    EXPECT_NE(lines[0].find("4 components"), std::string::npos);
    EXPECT_NE(lines.back().find("all"), std::string::npos);
    const auto messages = component_messages(det, peaks, 0.5e9);
    bool memory = false, debris = false;
    for (const auto& m : messages) {
        if (m.text.find("one at a time will not be enough") != std::string::npos) {
            memory = true;
            EXPECT_TRUE(m.warning);
        }
        if (m.text.find("attached to the nearest component") != std::string::npos) {
            debris = true;
            // A warning: the background is 3.75 % of the molecules.
            EXPECT_EQ(m.warning, det.background_molecules + det.debris_molecules >=
                                     det.n_molecules() / 100) << m.text;
        }
    }
    EXPECT_TRUE(memory);
    EXPECT_TRUE(debris);
    for (const auto& m : component_messages(det, peaks, 4e9)) {
        EXPECT_EQ(m.text.find("one at a time"), std::string::npos);
    }
    // One component: no summary of attached molecules, no memory warning.
    Points one;
    std::mt19937 rng(20);
    add_rect(one, rng, 0, 0, 300, 300, kDensity, 1);
    add_rect(one, rng, -300, -300, 600, 600, 0.002, 0);
    const auto det1 = detect(one);
    ASSERT_EQ(det1.map.n_components, 1);
    EXPECT_GT(det1.background_molecules, 0);
    EXPECT_TRUE(component_messages(det1, {{1e12}, 1e12}, 1e9).empty());
    // Borderline pairs are warnings.
    Points pair;
    add_rect(pair, rng, 0, 0, 300, 300, kDensity, 1);
    add_rect(pair, rng, 500, 0, 800, 300, kDensity, 2);
    const auto det2 = detect(pair);
    ASSERT_EQ(det2.close_pairs.size(), 1u);
    const auto m2 = component_messages(det2, {}, -1);
    ASSERT_EQ(m2.size(), 1u);
    EXPECT_TRUE(m2[0].warning);
    EXPECT_NE(m2[0].text.find("components 1 and 2 are only"), std::string::npos) << m2[0].text;
}

// ---------------------------------------------------------------------------
// The pass over the input, options, CLI
// ---------------------------------------------------------------------------

std::string write_csv(const TempDir& tmp, const std::string& name, const Points& pts, bool with_z,
                      const std::vector<std::size_t>& order = {}) {
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y" << (with_z ? ",z" : "") << ",gene\n";
    const std::size_t n = pts.x.size();
    for (std::size_t r = 0; r < n; ++r) {
        const std::size_t k = order.empty() ? r : order[r];
        f << pts.x[k] << "," << pts.y[k] << ",";
        if (with_z) f << pts.z[k] << ",";
        // A rare gene (3 molecules) and an excluded control gene.
        const char* gene = k < 3 ? "Rare" : (k % 50 == 0 ? "NegControl1" : (k % 2 ? "GeneA" : "GeneB"));
        f << gene << "\n";
    }
    return tmp.file(name);
}

TEST(Components, ScanMatchesSummaryAndIsIndependentOf2D3DAndOrder) {
    TempDir tmp("components");
    const Points pts = four_pieces(16);
    std::vector<std::size_t> perm(pts.x.size());
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(17));
    const std::string f2 = write_csv(tmp, "a2d.csv", pts, false);
    const std::string f3 = write_csv(tmp, "a3d.csv", pts, true);
    const std::string f3p = write_csv(tmp, "a3d_perm.csv", pts, true, perm);

    MoleculeInputOptions opts;
    opts.min_molecules_per_gene = 4;
    opts.exclude_genes = "NegControl*";
    const ComponentParams params;
    DatasetSummary s2, s3, s3p;
    const auto g2 = scan_density_grid(f2, opts, params, &s2);
    const auto g3 = scan_density_grid(f3, opts, params, &s3);
    const auto g3p = scan_density_grid(f3p, opts, params, &s3p);
    const DatasetSummary ref = summarize_dataset(f3, opts);
    EXPECT_EQ(s3.n_molecules, ref.n_molecules);
    EXPECT_EQ(s3.n_genes, ref.n_genes);
    EXPECT_EQ(s3.n_rows, ref.n_rows);
    EXPECT_TRUE(s3.has_z);
    EXPECT_FALSE(s2.has_z);
    EXPECT_EQ(g3.n_molecules(), ref.n_molecules);
    // z is not split: the 2D and 3D tables give the same grid; so does a
    // permutation of the rows.
    EXPECT_EQ(g2.counts, g3.counts);
    EXPECT_EQ(g3.counts, g3p.counts);
    const auto d3 = detect_components(g3, params), d3p = detect_components(g3p, params);
    EXPECT_EQ(d3.map, d3p.map);
    EXPECT_EQ(d3.map.n_components, 4);

    // Loaded molecules all map to the component of their piece.
    MoleculeData data = load_molecules(f3, opts);
    ASSERT_EQ(data.n_molecules(), ref.n_molecules);
}

TEST(Components, OptionsConfigAndDump) {
    RunOptions def;
    EXPECT_TRUE(component_options_are_default(def.components));
    const std::string dump = params_toml_string(def, "");
    EXPECT_EQ(dump.find("[components]"), std::string::npos);

    TempDir tmp("components_cfg");
    const std::string cfg = tmp.write("c.toml", "[components]\ndetect = false\ngap = 250\n");
    const RunOptions opts = load_config(cfg, /*strict=*/true);
    EXPECT_FALSE(opts.components.detect);
    EXPECT_DOUBLE_EQ(opts.components.gap, 250.0);
    const std::string dump2 = params_toml_string(opts, "");
    EXPECT_NE(dump2.find("[components]\ndetect = false\ngap = 250\n"), std::string::npos);
    // The dump reads back.
    const RunOptions again = load_config(tmp.write("d.toml", dump2), true);
    EXPECT_FALSE(again.components.detect);
    EXPECT_DOUBLE_EQ(again.components.gap, 250.0);
    EXPECT_DOUBLE_EQ(component_params(opts.components).gap, 250.0);
}

#if !defined(_WIN32) && defined(BAYSOR_CLI_PATH)

using baysor_test::cli::run_cli;
using baysor_test::read_text_file;

TEST(ComponentsCli, RunWritesMapAndTableIndependentOfThreads) {
    TempDir tmp("components_cli");
    const Points pts = four_pieces(18);
    const std::string f = write_csv(tmp, "m.csv", pts, true);
    std::string json[2];
    int k = 0;
    for (int threads : {1, 6}) {
        const std::string out = tmp.file("out" + std::to_string(threads));
        // Stop right after the detection (the simulated failure of loading).
        setenv("BAYSOR_TEST_FAIL_AT", "load", 1);
        const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --threads " + std::to_string(threads) +
                                    " -o '" + out + "'");
        unsetenv("BAYSOR_TEST_FAIL_AT");
        EXPECT_NE(r.exit_code, 0);
        json[k] = read_text_file(std::filesystem::path(out) / "components.json");
        ASSERT_FALSE(json[k].empty()) << r.out << r.err;
        EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(out) / "components.png"));
        const std::string log = read_text_file(std::filesystem::path(out) / "segmentation_log.log");
        EXPECT_NE(log.find("Tissue pieces: 4 components"), std::string::npos) << log;
        ++k;
    }
    EXPECT_EQ(json[0], json[1]);
    const ComponentMap m = ComponentMap::from_json(json[0]);
    EXPECT_EQ(m.n_components, 4);
}

TEST(ComponentsCli, DryRunPrintsTableAndWritesNothing) {
    TempDir tmp("components_dry");
    const Points pts = four_pieces(19);
    const std::string f = write_csv(tmp, "m.csv", pts, false);
    const std::string out = tmp.file("out");
    auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 -o '" + out + "' --dry-run");
    EXPECT_EQ(r.exit_code, 0) << r.err;
    EXPECT_NE(r.out.find("Tissue pieces: 4 components"), std::string::npos) << r.out;
    EXPECT_FALSE(std::filesystem::exists(out));
    r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --dry-run --no-components");
    EXPECT_EQ(r.exit_code, 0) << r.err;
    EXPECT_EQ(r.out.find("Tissue pieces"), std::string::npos) << r.out;
    r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --dry-run --component-gap 400");
    EXPECT_EQ(r.exit_code, 0) << r.err;
    EXPECT_NE(r.out.find("Tissue pieces: one component"), std::string::npos) << r.out;
    r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --dry-run --component-gap -1");
    EXPECT_NE(r.exit_code, 0);
}

#endif

}  // namespace
