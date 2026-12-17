// Tests of the tissue-piece detection (data_loading/components.h): the
// density grid, the partition, its JSON form, the streaming pass over the
// input, the options and the CLI diagnostics of `baysor run`.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <tuple>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "baysor/data_loading/sections.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"
#include "test_sections_helpers.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::section_map_from_json;
using baysor_test::density_grid_from_points;
using baysor_test::TempDir;

constexpr double kPi = 3.14159265358979323846;

/// Molecules with a piece id (0 = background noise).
struct Points {
    std::vector<double> x, y, z;
    std::vector<int> section;

    void add(double px, double py, int p, double pz = 0) {
        x.push_back(px);
        y.push_back(py);
        z.push_back(pz);
        section.push_back(p);
    }
};

/// Uniform molecules in the rectangle [x0, x1] x [y0, y1] at `density` per
/// unit^2, with an optional predicate that keeps a point.
template <class Keep>
void add_region(Points& pts, std::mt19937& rng, double x0, double y0, double x1, double y1,
                double density, int section, Keep keep) {
    std::uniform_real_distribution<double> ux(x0, x1), uy(y0, y1), uz(0.0, 10.0);
    const auto n = static_cast<std::int64_t>(std::llround((x1 - x0) * (y1 - y0) * density));
    for (std::int64_t k = 0; k < n; ++k) {
        const double px = ux(rng), py = uy(rng);
        if (keep(px, py)) pts.add(px, py, section, uz(rng));
    }
}

void add_rect(Points& pts, std::mt19937& rng, double x0, double y0, double x1, double y1,
              double density, int section) {
    add_region(pts, rng, x0, y0, x1, y1, density, section, [](double, double) { return true; });
}

SectionDetection detect(const Points& pts, const SectionParams& params = SectionParams{}) {
    return detect_sections(density_grid_from_points(pts.x, pts.y, params), nullptr, params);
}

/// Component of every point; checks that every piece maps to one component.
std::map<int, int> sections_of_points(const SectionDetection& det, const Points& pts) {
    std::map<int, int> comp_of_section;
    for (std::size_t k = 0; k < pts.x.size(); ++k) {
        const int c = det.map.section_of(pts.x[k], pts.y[k]);
        EXPECT_GE(c, 1);
        EXPECT_LE(c, det.map.n_sections);
        if (pts.section[k] == 0) continue;
        auto [it, inserted] = comp_of_section.emplace(pts.section[k], c);
        if (!inserted && it->second != c) {
            ADD_FAILURE() << "section " << pts.section[k] << " split between sections " << it->second
                          << " and " << c << " at (" << pts.x[k] << ", " << pts.y[k] << ")";
            return {};
        }
    }
    return comp_of_section;
}

constexpr double kDensity = 0.5;  // molecules per µm^2, typical tissue

Points four_sections(std::uint32_t seed) {
    std::mt19937 rng(seed);
    Points pts;
    add_rect(pts, rng, 0, 0, 300, 300, kDensity, 1);
    add_rect(pts, rng, 500, 0, 800, 200, kDensity, 2);
    add_rect(pts, rng, 0, 500, 200, 700, kDensity, 3);
    add_rect(pts, rng, 530, 400, 700, 700, kDensity, 4);
    add_rect(pts, rng, -300, -300, 1100, 1000, 0.003, 0);
    return pts;
}

// ---------------------------------------------------------------------------
// Blobs and gaps
// ---------------------------------------------------------------------------

TEST(Sections, OneBlobIsOneSection) {
    std::mt19937 rng(1);
    Points pts;
    add_rect(pts, rng, 0, 0, 400, 300, kDensity, 1);
    const auto det = detect(pts);
    ASSERT_EQ(det.map.n_sections, 1);
    EXPECT_EQ(det.n_molecules(), static_cast<std::int64_t>(pts.x.size()));
    EXPECT_EQ(det.sections[0].n_molecules, det.n_molecules());
    EXPECT_EQ(sections_of_points(det, pts).size(), 1u);
    EXPECT_TRUE(det.close_pairs.empty());
    EXPECT_EQ(det.n_debris, 0);
}

TEST(Sections, TwoBlobsAroundTheGapThreshold) {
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
        const auto comps = sections_of_points(det, pts);
        ASSERT_EQ(comps.size(), 2u) << "gap " << gap;
        EXPECT_EQ(comps.at(1) == comps.at(2), joined) << "gap " << gap;
        EXPECT_EQ(det.map.n_sections, joined ? 1 : 2) << "gap " << gap;
        if (!joined) {
            // Distance to the nearest component, at bin resolution; borderline
            // pairs (closer than 2 x gap) are reported.
            EXPECT_NEAR(det.sections[0].nearest_distance, gap, 2 * 16.0) << "gap " << gap;
            EXPECT_EQ(det.sections[0].nearest, det.sections[0].id == 1 ? 2 : 1);
            EXPECT_EQ(det.close_pairs.size(), gap < 300 ? 1u : 0u) << "gap " << gap;
        }
    }
}

TEST(Sections, ThreeBlobsWithDifferentGaps) {
    std::mt19937 rng(3);
    Points pts;
    // 1 -- 30 µm -- 2 -- 300 µm -- 3, then 4 at 150 µm + 2 bins above 3.
    add_rect(pts, rng, 0, 0, 300, 300, kDensity, 1);
    add_rect(pts, rng, 330, 0, 630, 300, kDensity, 2);
    add_rect(pts, rng, 930, 0, 1130, 200, kDensity, 3);
    add_rect(pts, rng, 930, 382, 1130, 582, kDensity, 4);
    const auto det = detect(pts);
    const auto comps = sections_of_points(det, pts);
    ASSERT_EQ(comps.size(), 4u);
    EXPECT_EQ(comps.at(1), comps.at(2));
    EXPECT_NE(comps.at(2), comps.at(3));
    EXPECT_NE(comps.at(3), comps.at(4));
    ASSERT_EQ(det.map.n_sections, 3);
    // Numbered by size: the joined pair is the largest.
    EXPECT_EQ(comps.at(1), 1);
    // A smaller gap threshold separates 1 and 2, a larger one joins 3 and 4.
    SectionParams small;
    small.gap = 10;
    const auto det_small = detect(pts, small);
    const auto cs = sections_of_points(det_small, pts);
    EXPECT_NE(cs.at(1), cs.at(2));
    EXPECT_EQ(det_small.map.n_sections, 4);
    SectionParams large;
    large.gap = 250;
    const auto cl = sections_of_points(detect(pts, large), pts);
    EXPECT_EQ(cl.at(3), cl.at(4));
    EXPECT_NE(cl.at(2), cl.at(3));
}

// ---------------------------------------------------------------------------
// Glass, debris, holes, shapes
// ---------------------------------------------------------------------------

TEST(Sections, BackgroundNoiseDoesNotConnectSections) {
    std::mt19937 rng(4);
    Points pts;
    add_rect(pts, rng, 0, 0, 400, 400, kDensity, 1);
    add_rect(pts, rng, 700, 0, 1100, 400, kDensity, 2);
    // Glass between and around the pieces: 1 % of the tissue density (2.6
    // molecules per 16 µm bin), over a field much larger than the tissue.
    add_rect(pts, rng, -500, -500, 1600, 900, 0.01 * kDensity, 0);
    const auto det = detect(pts);
    const auto comps = sections_of_points(det, pts);
    ASSERT_EQ(comps.size(), 2u);
    EXPECT_NE(comps.at(1), comps.at(2));
    EXPECT_EQ(det.map.n_sections, 2);
    EXPECT_GT(det.background_molecules, 0);
    // Every molecule has one component and they all add up.
    std::int64_t total = 0;
    for (const auto& c : det.sections) total += c.n_molecules;
    EXPECT_EQ(total, static_cast<std::int64_t>(pts.x.size()));
    // Background molecules go to the nearest piece.
    EXPECT_EQ(det.map.section_of(-400, 200), comps.at(1));
    EXPECT_EQ(det.map.section_of(1500, 200), comps.at(2));
    EXPECT_EQ(det.map.section_of(500, 200), comps.at(1));
    EXPECT_EQ(det.map.section_of(600, 200), comps.at(2));
}

TEST(Sections, DenseGlassNoiseStaysBackground) {
    // Glass at half the tissue threshold (1.25 % of the tissue density, the
    // threshold is 2.5 %; 1.6 molecules per bin against 4): single glass bins
    // reach the threshold by chance, but not with their neighbours, so the
    // pieces stay apart.
    std::mt19937 rng(5);
    Points pts;
    add_rect(pts, rng, 0, 0, 400, 400, kDensity, 1);
    add_rect(pts, rng, 600, 0, 1000, 400, kDensity, 2);
    add_rect(pts, rng, -200, -200, 1200, 600, 0.0125 * kDensity, 0);
    const auto comps = sections_of_points(detect(pts), pts);
    ASSERT_EQ(comps.size(), 2u);
    EXPECT_NE(comps.at(1), comps.at(2));
}

TEST(Sections, DenseSectionsJoinedBySparseTissueAreNotSplit) {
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
        const auto comps = sections_of_points(det, pts);
        ASSERT_EQ(comps.size(), 2u);
        EXPECT_EQ(comps.at(1) == comps.at(2), joined) << between;
        ASSERT_EQ(det.map.n_sections, joined ? 1 : 2);
        EXPECT_EQ(det.sections[0].dense_sections, joined ? 2 : 1);
        bool reported = false;
        for (const auto& m : section_messages(det, {}, -1)) {
            if (m.text.find("sections of denser tissue joined only by sparse tissue") != std::string::npos) reported = true;
        }
        EXPECT_EQ(reported, joined);
        EXPECT_NE(sections_json(det, {}).find("\"dense_sections\": " + std::string(joined ? "2" : "1")),
                  std::string::npos);
    }
}

TEST(Sections, DebrisIsAttachedToTheNearestSection) {
    std::mt19937 rng(6);
    Points pts;
    add_rect(pts, rng, 0, 0, 400, 400, kDensity, 1);
    add_rect(pts, rng, 1000, 0, 1400, 400, kDensity, 2);
    // A dense speck of 20 x 20 µm, 250 µm from piece 1 and far from piece 2.
    add_rect(pts, rng, 650, 100, 670, 120, 2 * kDensity, 3);
    const auto det = detect(pts);
    const auto comps = sections_of_points(det, pts);
    ASSERT_EQ(comps.size(), 3u);
    EXPECT_EQ(det.map.n_sections, 2);
    EXPECT_EQ(det.n_debris, 1);
    EXPECT_GT(det.debris_molecules, 0);
    EXPECT_EQ(comps.at(3), comps.at(1));
    EXPECT_NE(comps.at(1), comps.at(2));
}

TEST(Sections, DebrisAcrossTheBorderGoesWholeToOneSection) {
    // The reviewer's synthetic case: two pieces of 30,000 and 28,800 molecules
    // 1,000 units apart and a blob of 600 molecules (56 x 56 units) on the
    // midline. The blob is debris (0.31 mm^2 < 10 % of the pieces' area) and
    // sits across the border; its bins used to split between the pieces, now
    // the whole piece takes the component of the bin closest to tissue.
    std::mt19937 rng(26);
    Points pts;
    add_rect(pts, rng, 0, 0, 300, 200, kDensity, 1);        // 30,000 molecules
    add_rect(pts, rng, 1300, 0, 1588, 200, kDensity, 2);    // 28,800 molecules
    add_rect(pts, rng, 772, 72, 828, 128, 600.0 / (56.0 * 56.0), 3);  // 600
    const auto det = detect(pts);
    ASSERT_EQ(det.map.n_sections, 2);
    ASSERT_EQ(det.n_debris, 1);
    EXPECT_GT(det.debris_molecules, 550);
    EXPECT_LE(det.debris_molecules, 600);
    const auto comps = sections_of_points(det, pts);
    ASSERT_EQ(comps.size(), 3u);
    EXPECT_NE(comps.at(1), comps.at(2));
    EXPECT_TRUE(comps.at(3) == comps.at(1) || comps.at(3) == comps.at(2));
    // The blob did cross both sides of the old bin border (x = 800).
    bool left = false, right = false;
    for (std::size_t k = 0; k < pts.x.size(); ++k) {
        if (pts.section[k] != 3) continue;
        if (pts.x[k] < 800.0) left = true;
        if (pts.x[k] > 800.0) right = true;
    }
    EXPECT_TRUE(left && right);
}

TEST(Sections, DebrisIsDecidedByTissueArea) {
    // Next to a 1 mm^2 piece, a 330 x 330 µm piece (0.109 mm^2, 5 % of the
    // molecules) is a component of its own and a 200 x 200 µm piece
    // (0.04 mm^2) is debris: the limit is min(0.2 mm^2, 10 % of the largest).
    std::mt19937 rng(21);
    Points pts;
    add_rect(pts, rng, 0, 0, 1000, 1000, 0.2, 1);
    add_rect(pts, rng, 1400, 0, 1730, 330, 0.1, 2);
    add_rect(pts, rng, 0, 1400, 200, 1600, 0.2, 3);
    const auto det = detect(pts);
    const auto comps = sections_of_points(det, pts);
    ASSERT_EQ(comps.size(), 3u);
    EXPECT_EQ(det.map.n_sections, 2);
    EXPECT_NE(comps.at(2), comps.at(1));
    EXPECT_EQ(comps.at(3), comps.at(1));
    EXPECT_EQ(det.n_debris, 1);
    // A smaller absolute limit keeps the 0.04 mm^2 piece.
    SectionParams params;
    params.min_section_area = 3e4;
    EXPECT_EQ(detect(pts, params).map.n_sections, 3);
}

TEST(Sections, TinySectionsByMoleculesAreDebris) {
    // A far piece of 0.109 mm^2 (enough area: 10 % of the largest) with
    // 0.87 % of the molecules is attached to the large piece: a component
    // needs 1 % of the molecules (or 50,000).
    std::mt19937 rng(23);
    Points pts;
    add_rect(pts, rng, 0, 0, 1000, 1000, kDensity, 1);
    add_rect(pts, rng, 1500, 0, 1830, 330, 0.04, 2);
    const auto det = detect(pts);
    const auto comps = sections_of_points(det, pts);
    EXPECT_EQ(det.map.n_sections, 1);
    EXPECT_EQ(comps.at(2), comps.at(1));
    EXPECT_EQ(det.n_debris, 1);
    SectionParams params;
    params.min_section_molecule_fraction = 0.005;
    EXPECT_EQ(detect(pts, params).map.n_sections, 2);
    // The absolute floor applies when it is the smaller one (large slides).
    SectionParams floor;
    floor.min_section_molecules = 3000;
    EXPECT_EQ(detect(pts, floor).map.n_sections, 2);
    // Pieces that are all below the share (many small cores): the largest
    // one is still a component, the others join it.
    SectionParams strict;
    strict.min_section_molecule_fraction = 0.99;
    const auto one = detect(pts, strict);
    EXPECT_EQ(one.map.n_sections, 1);
    EXPECT_EQ(sections_of_points(one, pts).size(), 2u);
}

TEST(Sections, NumberedByDecreasingMolecules) {
    const Points pts = [] {
        std::mt19937 rng(24);
        Points p;
        add_rect(p, rng, 0, 0, 200, 200, kDensity, 1);      // smallest, first in raster order
        add_rect(p, rng, 600, 0, 1000, 400, kDensity, 2);   // largest
        add_rect(p, rng, 0, 700, 300, 1000, kDensity, 3);   // middle
        return p;
    }();
    const auto det = detect(pts);
    const auto comps = sections_of_points(det, pts);
    ASSERT_EQ(det.map.n_sections, 3);
    EXPECT_EQ(comps.at(2), 1);
    EXPECT_EQ(comps.at(3), 2);
    EXPECT_EQ(comps.at(1), 3);
    for (std::size_t k = 1; k < det.sections.size(); ++k) {
        EXPECT_GE(det.sections[k - 1].n_molecules, det.sections[k].n_molecules);
    }
}

TEST(Sections, SchematicOfTheDetection) {
    const Points pts = four_sections(25);
    const auto det = detect(pts);
    const Image8 img = section_schematic(det);
    EXPECT_EQ(img.channels, 3);
    const std::int64_t longest = std::max(det.map.nx, det.map.ny);
    EXPECT_GE(std::max(img.width, img.height), std::min<std::int64_t>(1000, 8 * longest));
    EXPECT_LE(std::max(img.width, img.height), 8 * longest);
    // Deterministic, and the PNG of the same detection is its encoding.
    const Image8 again = section_schematic(det);
    EXPECT_EQ(img.pixels, again.pixels);
    EXPECT_EQ(sections_png(det), encode_png_image(img));
    // One label position per component, inside the component.
    ASSERT_EQ(det.sections.size(), 4u);
    for (int k = 0; k < 4; ++k) {
        const auto& c = det.sections[static_cast<std::size_t>(k)];
        EXPECT_EQ(det.map.section_of(c.label_x, c.label_y), k + 1);
    }
    // A detection without molecules still gives an image.
    EXPECT_FALSE(sections_png(detect_sections(DensityGrid{}, nullptr, SectionParams{})).empty());
}

TEST(Sections, HolesInsideASectionDoNotMatter) {
    std::mt19937 rng(7);
    for (double hole : {60.0, 250.0}) {
        Points pts;
        const double c = 400, h = hole / 2;
        add_region(pts, rng, 0, 0, 800, 800, kDensity, 1, [&](double x, double y) {
            return std::abs(x - c) > h || std::abs(y - c) > h;
        });
        const auto det = detect(pts);
        EXPECT_EQ(det.map.n_sections, 1) << "hole " << hole;
        EXPECT_EQ(sections_of_points(det, pts).size(), 1u);
        // A point in the hole belongs to the piece.
        EXPECT_EQ(det.map.section_of(c, c), 1);
    }
}

TEST(Sections, CShapeAroundAnotherSectionGivesTwoSections) {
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
    const auto comps = sections_of_points(det, pts);
    ASSERT_EQ(comps.size(), 2u);
    EXPECT_NE(comps.at(1), comps.at(2));
    EXPECT_EQ(det.map.n_sections, 2);
    // The bounding boxes overlap.
    const auto& a = det.sections[0];
    const auto& b = det.sections[1];
    EXPECT_TRUE(a.box.intersects(b.box));
    // The ring around the inner piece: background in the gap goes to the
    // nearer piece.
    EXPECT_EQ(det.map.section_of(cx + 380, cy - 200), comps.at(1));
    EXPECT_EQ(det.map.section_of(cx, cy), comps.at(2));
}

TEST(Sections, SparseTissueIsStillTissue) {
    // A tenth of the typical density with no glass: one piece per blob.
    std::mt19937 rng(9);
    Points pts;
    add_rect(pts, rng, 0, 0, 500, 500, 0.05, 1);
    add_rect(pts, rng, 800, 0, 1300, 500, 0.05, 2);
    const auto comps = sections_of_points(detect(pts), pts);
    ASSERT_EQ(comps.size(), 2u);
    EXPECT_NE(comps.at(1), comps.at(2));
}

TEST(Sections, EmptyAndTinyInputs) {
    const auto empty = detect_sections(density_grid_from_points({}, {}, SectionParams{}),
                                         nullptr, SectionParams{});
    EXPECT_EQ(empty.map.n_sections, 0);
    EXPECT_EQ(empty.map.section_of(1, 2), 0);
    EXPECT_FALSE(sections_png(empty).empty());
    EXPECT_EQ(section_map_from_json(empty.map.to_json()), empty.map);
    EXPECT_EQ(format_section_table(empty, SectionPeaks{}).at(0), "Tissue sections: no molecules.");

    // A few molecules (no bin reaches the tissue threshold): one component.
    Points few;
    few.add(0, 0, 1);
    few.add(500, 500, 1);
    const auto det = detect(few);
    ASSERT_EQ(det.map.n_sections, 1);
    EXPECT_EQ(det.sections[0].n_molecules, 2);
    EXPECT_EQ(det.map.section_of(-1e9, 1e9), 1);
    EXPECT_EQ(format_section_table(det, SectionPeaks{}).size(), 1u);
}

// ---------------------------------------------------------------------------
/// The indices 0..n-1 in a shuffled order, fixed by `seed`.
std::vector<std::size_t> shuffled_order(const Points& pts, unsigned seed) {
    std::vector<std::size_t> perm(pts.x.size());
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(seed));
    return perm;
}

/// `pts` with its rows in the shuffled order of `seed`.
Points shuffled_points(const Points& pts, unsigned seed) {
    Points shuffled;
    for (auto k : shuffled_order(pts, seed)) shuffled.add(pts.x[k], pts.y[k], pts.section[k]);
    return shuffled;
}

// ---------------------------------------------------------------------------
// Grid: order, coarsening, gene filter
// ---------------------------------------------------------------------------

TEST(Sections, IndependentOfRowOrder) {
    const Points pts = four_sections(10);
    const Points shuffled = shuffled_points(pts, 11);
    for (std::int64_t max_bins : {std::int64_t{1} << 22, std::int64_t{300}, std::int64_t{40}}) {
        SectionParams params;
        params.max_bins = max_bins;
        const auto g1 = density_grid_from_points(pts.x, pts.y, params);
        const auto g2 = density_grid_from_points(shuffled.x, shuffled.y, params);
        EXPECT_EQ(g1.level, g2.level);
        EXPECT_EQ(g1.counts, g2.counts);
        EXPECT_LE(g1.nx * g1.ny, max_bins);
        EXPECT_EQ(g1.n_molecules(), static_cast<std::int64_t>(pts.x.size()));
        const auto d1 = detect_sections(g1, nullptr, params), d2 = detect_sections(g2, nullptr, params);
        EXPECT_EQ(d1.map, d2.map);
        EXPECT_EQ(sections_json(d1, {}), sections_json(d2, {}));
    }
}

TEST(Sections, CoarseningMatchesDirectBinning) {
    // A grid coarsened while streaming equals binning at the final level.
    const Points pts = four_sections(12);
    SectionParams capped;
    capped.max_bins = 100;
    const auto g = density_grid_from_points(pts.x, pts.y, capped);
    ASSERT_GT(g.level, 0);
    SectionParams direct;
    direct.base_bin = capped.base_bin * std::ldexp(1.0, g.level);
    const auto d = density_grid_from_points(pts.x, pts.y, direct);
    EXPECT_EQ(d.level, 0);
    EXPECT_EQ(d.counts, g.counts);
    EXPECT_EQ(d.nx, g.nx);
    EXPECT_EQ(d.origin_x, g.origin_x);
}

TEST(Sections, PendingMoleculesOfRareGenes) {
    // --min-molecules-per-gene: a gene's molecules enter the grid once the gene
    // has enough of them, whatever the order of the rows (the scan holds them
    // back by their cell, not the builder).
    TempDir tmp("sections_pending");
    // A: 3 molecules (kept with min 3), B: 2 molecules (dropped).
    const std::string forward = "x,y,gene\n0,0,A\n100,0,B\n200,50,A\n300,300,B\n50,400,A\n";
    const std::string backward = "x,y,gene\n50,400,A\n300,300,B\n200,50,A\n100,0,B\n0,0,A\n";
    MoleculeInputOptions opts;
    opts.min_molecules_per_gene = 3;
    const SectionParams params;
    const auto ga = scan_density_grid(tmp.write("a.csv", forward), opts, params);
    const auto gb = scan_density_grid(tmp.write("b.csv", backward), opts, params);
    EXPECT_EQ(ga.n_molecules(), 3);
    EXPECT_EQ(ga.counts, gb.counts);
    EXPECT_EQ(ga.origin_x, gb.origin_x);
    EXPECT_EQ(ga.nx, gb.nx);
}

// ---------------------------------------------------------------------------
// JSON, image, table
// ---------------------------------------------------------------------------

TEST(Sections, JsonRoundTrip) {
    const Points pts = four_sections(13);
    const auto det = detect(pts);
    ASSERT_EQ(det.map.n_sections, 4);
    const SectionMap m1 = section_map_from_json(det.map.to_json());
    EXPECT_EQ(m1, det.map);
    const SectionMap m2 = section_map_from_json(sections_json(det, {}));
    EXPECT_EQ(m2, det.map);
    std::mt19937 rng(14);
    std::uniform_real_distribution<double> u(-2000, 2000);
    for (int k = 0; k < 10000; ++k) {
        const double x = u(rng), y = u(rng);
        ASSERT_EQ(m2.section_of(x, y), det.map.section_of(x, y));
    }
    for (std::size_t k = 0; k < pts.x.size(); ++k) {
        ASSERT_EQ(m2.section_of(pts.x[k], pts.y[k]), det.map.section_of(pts.x[k], pts.y[k]));
    }
    // A coarsened map too.
    SectionParams params;
    params.max_bins = 200;
    const auto coarse = detect(pts, params);
    EXPECT_GT(coarse.map.level, 0);
    EXPECT_EQ(section_map_from_json(coarse.map.to_json()), coarse.map);

    EXPECT_THROW(section_map_from_json("{\"base_bin\": 16}"), std::exception);
    EXPECT_THROW(section_map_from_json(
        R"({"base_bin":16,"level":0,"origin":[0,0],"shape":[2,1],"n_sections":1,"labels_rle":[1,1]})"),
        std::runtime_error);
    EXPECT_THROW(section_map_from_json(
        R"({"base_bin":16,"level":0,"origin":[0,0],"shape":[2,1],"n_sections":1,"labels_rle":[2,2]})"),
        std::runtime_error);
}

TEST(Sections, ImageAndTable) {
    const Points pts = four_sections(15);
    const auto det = detect(pts);
    const auto png = sections_png(det);
    ASSERT_GT(png.size(), 8u);
    EXPECT_EQ(png[1], 'P');
    EXPECT_EQ(png[2], 'N');
    EXPECT_EQ(png[3], 'G');
    SectionPeaks peaks;
    for (std::size_t k = 0; k < det.sections.size(); ++k) peaks.per_section.push_back(1e9 / (k + 1));
    peaks.whole = 2e9;
    const auto lines = format_section_table(det, peaks);
    ASSERT_EQ(lines.size(), 2u + det.sections.size() + 1u);  // title, header, rows, total
    EXPECT_NE(lines[0].find("4 sections"), std::string::npos);
    EXPECT_NE(lines.back().find("all"), std::string::npos);
    const auto messages = section_messages(det, peaks, 0.5e9);
    bool memory = false, debris = false;
    for (const auto& m : messages) {
        if (m.text.find("one at a time will not be enough") != std::string::npos) {
            memory = true;
            EXPECT_TRUE(m.warning);
        }
        if (m.text.find("attached to the nearest section") != std::string::npos) {
            debris = true;
            // A warning: the background is 3.75 % of the molecules.
            EXPECT_EQ(m.warning, det.background_molecules + det.debris_molecules >=
                                     det.n_molecules() / 100) << m.text;
        }
    }
    EXPECT_TRUE(memory);
    EXPECT_TRUE(debris);
    for (const auto& m : section_messages(det, peaks, 4e9)) {
        EXPECT_EQ(m.text.find("one at a time"), std::string::npos);
    }
    // One component: no summary of attached molecules, no memory warning.
    Points one;
    std::mt19937 rng(20);
    add_rect(one, rng, 0, 0, 300, 300, kDensity, 1);
    add_rect(one, rng, -300, -300, 600, 600, 0.002, 0);
    const auto det1 = detect(one);
    ASSERT_EQ(det1.map.n_sections, 1);
    EXPECT_GT(det1.background_molecules, 0);
    EXPECT_TRUE(section_messages(det1, {{1e12}, 1e12}, 1e9).empty());
    // Borderline pairs are warnings.
    Points pair;
    add_rect(pair, rng, 0, 0, 300, 300, kDensity, 1);
    add_rect(pair, rng, 500, 0, 800, 300, kDensity, 2);
    const auto det2 = detect(pair);
    ASSERT_EQ(det2.close_pairs.size(), 1u);
    const auto m2 = section_messages(det2, {}, -1);
    ASSERT_EQ(m2.size(), 1u);
    EXPECT_TRUE(m2[0].warning);
    EXPECT_NE(m2[0].text.find("sections 1 and 2 are only"), std::string::npos) << m2[0].text;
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

TEST(Sections, ScanMatchesSummaryAndIsIndependentOf2D3DAndOrder) {
    TempDir tmp("sections");
    const Points pts = four_sections(16);
    const std::vector<std::size_t> perm = shuffled_order(pts, 17);
    const std::string f2 = write_csv(tmp, "a2d.csv", pts, false);
    const std::string f3 = write_csv(tmp, "a3d.csv", pts, true);
    const std::string f3p = write_csv(tmp, "a3d_perm.csv", pts, true, perm);

    MoleculeInputOptions opts;
    opts.min_molecules_per_gene = 4;
    opts.exclude_genes = "NegControl*";
    const SectionParams params;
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
    const auto d3 = detect_sections(g3, nullptr, params), d3p = detect_sections(g3p, nullptr, params);
    EXPECT_EQ(d3.map, d3p.map);
    EXPECT_EQ(d3.map.n_sections, 4);

    // Loaded molecules all map to the component of their piece: every
    // molecule inside one of the four rectangles gets its piece's component,
    // and one piece never maps to two components.
    MoleculeData data = load_molecules(f3, opts);
    ASSERT_EQ(data.n_molecules(), ref.n_molecules);
    std::map<int, int> comp_of_section;
    for (std::int64_t i = 0; i < data.n_molecules(); ++i) {
        const double x = data.x[i], y = data.y[i];
        int section = 0;
        if (x >= 0 && x <= 300 && y >= 0 && y <= 300) section = 1;
        else if (x >= 500 && x <= 800 && y >= 0 && y <= 200) section = 2;
        else if (x >= 0 && x <= 200 && y >= 500 && y <= 700) section = 3;
        else if (x >= 530 && x <= 700 && y >= 400 && y <= 700) section = 4;
        if (section == 0) continue;  // background
        const int comp = d3.map.section_of(x, y);
        ASSERT_GT(comp, 0) << "molecule at " << x << ", " << y << " is in no section";
        auto [it, inserted] = comp_of_section.emplace(section, comp);
        EXPECT_TRUE(inserted || it->second == comp)
            << "section " << section << " maps to sections " << it->second << " and " << comp;
    }
    EXPECT_EQ(comp_of_section.size(), 4u);
}

TEST(Sections, OptionsConfigAndDump) {
    RunOptions def;
    EXPECT_TRUE(section_options_are_default(def.sections));
    const std::string dump = params_toml_string(def, "");
    EXPECT_EQ(dump.find("[sections]"), std::string::npos);

    TempDir tmp("sections_cfg");
    const std::string cfg = tmp.write("c.toml", "[sections]\nindependent = false\ngap = 250\n");
    const RunOptions opts = load_config(cfg);
    EXPECT_FALSE(opts.sections.independent);
    EXPECT_DOUBLE_EQ(opts.sections.gap, 250.0);
    const std::string dump2 = params_toml_string(opts, "");
    EXPECT_NE(dump2.find("[sections]\nindependent = false\ngap = 250\n"), std::string::npos);
    // The dump reads back.
    const RunOptions again = load_config(tmp.write("d.toml", dump2));
    EXPECT_FALSE(again.sections.independent);
    EXPECT_DOUBLE_EQ(again.sections.gap, 250.0);
    EXPECT_DOUBLE_EQ(section_params(opts.sections).gap, 250.0);
    // The old [components] table is not an alias: it stops with the unknown-table error.
    const std::string old_cfg = tmp.write("old.toml", "[components]\nindependent = false\ngap = 250\n");
    EXPECT_THROW_MSG(load_config(old_cfg), std::runtime_error,
                     "Unknown config section [components]");
}

// ---------------------------------------------------------------------------
// Grid-only tissue mask
// ---------------------------------------------------------------------------

/// The 16 µm grid and the mask's 2 µm grid of the same molecules, from the same
/// pass (the buffers scan_density_grid fills).
struct BothGrids {
    DensityGrid coarse;
    FineGrid fine;
};

BothGrids grids_from_points(const Points& pts, const SectionParams& params) {
    DensityGridBuilder coarse(params.base_bin, params.max_bins);
    FineGridBuilder fine(params.mask_bin, params.mask_max_bins);
    for (std::size_t k = 0; k < pts.x.size(); ++k) {
        coarse.add(pts.x[k], pts.y[k]);
        fine.add(pts.x[k], pts.y[k]);
    }
    return BothGrids{coarse.finish(), fine.finish()};
}

SectionDetection detect_masked(const Points& pts, const SectionParams& params = SectionParams{}) {
    const BothGrids g = grids_from_points(pts, params);
    return detect_sections(g.coarse, &g.fine, params);
}

/// A 2 µm grid of `nx` x `ny` cells with `value(x / cell, y / cell)` molecules
/// per cell.
FineGrid fine_grid(std::int64_t nx, std::int64_t ny,
                   const std::function<std::uint32_t(std::int64_t, std::int64_t)>& value) {
    FineGrid g;
    g.base_bin = 2.0;
    g.nx = nx;
    g.ny = ny;
    g.counts.resize(static_cast<std::size_t>(nx * ny));
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            g.counts[static_cast<std::size_t>(j * nx + i)] = value(i, j);
        }
    }
    return g;
}

/// A 16 µm grid of `nx` x `ny` bins with the given counts per bin.
DensityGrid coarse_grid(std::int64_t nx, std::int64_t ny,
                        const std::function<std::int64_t(std::int64_t, std::int64_t)>& value) {
    DensityGrid g;
    g.base_bin = 16.0;
    g.nx = nx;
    g.ny = ny;
    g.counts.resize(static_cast<std::size_t>(nx * ny));
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            g.counts[static_cast<std::size_t>(j * nx + i)] = value(i, j);
        }
    }
    return g;
}

TEST(SectionsMask, CutLandsBetweenTwoModes) {
    // Two modes: 7 molecules per 2 µm cell in a 200 x 200-cell block, and 1 in
    // every third cell outside it. The dense mode's local count is 63, so the
    // cut is ceil(63 / f^2) = 4 and the fitted signal mean is the dense mode's
    // equivalent k-NN distance sqrt(k A / (pi * 63)).
    const FineGrid fine = fine_grid(600, 600, [](std::int64_t i, std::int64_t j) {
        if (i < 200 && j < 200) return std::uint32_t{7};
        return (i + j) % 3 == 0 ? std::uint32_t{1} : std::uint32_t{0};
    });
    const SectionParams params;
    const MaskCut cut = mask_cut(fine, params);
    ASSERT_TRUE(cut.applied);
    const double d_dense = std::sqrt(params.mask_nn_k * 36.0 / (kPi * 63.0));
    EXPECT_NEAR(cut.signal_mean_um, d_dense, 0.05 * d_dense);
    EXPECT_EQ(cut.local_cut, 4);
    EXPECT_NEAR(cut.rho_cut * 36.0, static_cast<double>(cut.local_cut), 1e-9);
    EXPECT_DOUBLE_EQ(cut.factor, 4.0);
    EXPECT_DOUBLE_EQ(cut.bin_um, 2.0);
    // The sparse cells are dropped, the dense ones kept: the 16 µm grid of the
    // dense block keeps 8 x 8 cells of 7 molecules, the sparse region keeps a
    // fraction of its cells.
    const DensityGrid all = coarse_grid(75, 75, [](std::int64_t, std::int64_t) { return 64; });
    const DensityGrid masked = masked_grid(all, fine, cut);
    EXPECT_EQ(masked.counts[0], 8 * 8 * 7);
    // The sparse region (local count 3) is dropped entirely.
    const std::size_t far = static_cast<std::size_t>(74 * 75 + 74);
    EXPECT_EQ(masked.counts[far], 0u);
}

TEST(SectionsMask, SingleModeIsNotApplied) {
    // One local count everywhere: the fit returns a single component, so no
    // mask is applied and the partition equals the unmasked one.
    const FineGrid fine = fine_grid(160, 160, [](std::int64_t, std::int64_t) { return std::uint32_t{1}; });
    const SectionParams params;
    const MaskCut cut = mask_cut(fine, params);
    EXPECT_FALSE(cut.applied);
    EXPECT_EQ(cut.local_cut, 0);
    // A block of tissue with coarsened bins (the 16 µm grid is 20 x 20).
    const DensityGrid coarse = coarse_grid(20, 20, [](std::int64_t i, std::int64_t j) {
        return (i < 5 || i >= 15 || j < 5 || j >= 15) ? 0 : 300;
    });
    const SectionDetection masked = detect_sections(coarse, &fine, params);
    const SectionDetection plain = detect_sections(coarse, nullptr, params);
    EXPECT_TRUE(masked.mask.computed);
    EXPECT_FALSE(masked.mask.applied);
    EXPECT_EQ(masked.map, plain.map);
    EXPECT_EQ(masked.sections.size(), plain.sections.size());
    for (std::size_t k = 0; k < masked.sections.size(); ++k) {
        EXPECT_EQ(masked.sections[k].n_molecules, plain.sections[k].n_molecules);
        EXPECT_DOUBLE_EQ(masked.sections[k].tissue_area, plain.sections[k].tissue_area);
    }
    // The JSON gains the mask block (with "applied": false) and nothing else.
    const std::string masked_json = sections_json(masked, {});
    EXPECT_NE(masked_json.find("\"mask\""), std::string::npos);
    EXPECT_NE(masked_json.find("\"applied\": false"), std::string::npos);
    EXPECT_EQ(sections_json(plain, {}).find("\"mask\""), std::string::npos);
}

TEST(SectionsMask, CloudOnTheGlassDoesNotJoinSections) {
    // Two discs of dense tissue 800 µm apart, in a cloud of 3 % of their
    // density: one component without the mask, two with it (the cloud stays in
    // the data but leaves the tissue map).
    std::mt19937 rng(31);
    Points pts;
    add_rect(pts, rng, 0, 0, 600, 600, 2.0, 1);
    add_rect(pts, rng, 800, 0, 1400, 600, 2.0, 2);
    add_rect(pts, rng, -300, -300, 1700, 900, 0.06, 0);
    const SectionParams params;
    const auto g = grids_from_points(pts, params);
    const SectionDetection plain = detect_sections(g.coarse, nullptr, params);
    const SectionDetection masked = detect_sections(g.coarse, &g.fine, params);
    ASSERT_TRUE(masked.mask.applied);
    EXPECT_EQ(plain.map.n_sections, 1);
    EXPECT_EQ(masked.map.n_sections, 2);
    const auto comps = sections_of_points(masked, pts);
    ASSERT_EQ(comps.size(), 2u);
    EXPECT_NE(comps.at(1), comps.at(2));
    // The cloud is not removed from the data: a fraction of its cells leaves
    // the tissue map, the rest is attached to the nearer disc.
    EXPECT_GT(masked.mask.dropped_fraction, 0.0);
    EXPECT_LT(masked.mask.dropped_fraction, 0.5);
    EXPECT_EQ(masked.n_molecules(), static_cast<std::int64_t>(pts.x.size()));
}

/// The slide both rules are tested on: a dense reference blob (7 ± 3 molecules
/// per 2 µm cell), a moderate second mode of the mask fit (3 molecules in every
/// other cell) and a sparse piece or clump whose 16 µm bins sit between the
/// mask cut and the dense threshold. `piece_molecules` is per 2 µm cell.
struct RuleSlide {
    static constexpr std::int64_t kNx = 240, kNy = 180;  // 16 µm bins

    static bool in_blob(std::int64_t i, std::int64_t j) { return i >= 10 && i < 130 && j >= 10 && j < 130; }
    static bool in_moderate(std::int64_t i, std::int64_t j) { return i >= 160 && i < 240 && j >= 10 && j < 110; }
    static bool in_wide(std::int64_t i, std::int64_t j) { return i >= 160 && i < 204 && j >= 130 && j < 174; }
    static bool in_small(std::int64_t i, std::int64_t j) { return i >= 160 && i < 196 && j >= 130 && j < 166; }

    /// `wide`: the 44 x 44-bin clump of the dense-tissue rule; otherwise the
    /// 36 x 36-bin piece of the size-rule test.
    explicit RuleSlide(bool wide) : wide_(wide) {}

    FineGrid fine() const {
        return fine_grid(kNx * 8, kNy * 8, [this](std::int64_t i, std::int64_t j) {
            const std::int64_t bi = i / 8, bj = j / 8, ci = i % 8, cj = j % 8;
            if (in_blob(bi, bj)) return static_cast<std::uint32_t>(3 + (bi * 7 + bj * 11) % 6);
            if (in_moderate(bi, bj)) return (ci + cj) % 2 == 0 ? std::uint32_t{3} : std::uint32_t{0};
            const bool inside = wide_ ? in_wide(bi, bj) : in_small(bi, bj);
            if (inside) {
                // 30 molecules per 16 µm bin in clusters whose local count is
                // above the cut, and isolated molecules the mask drops.
                if ((ci < 3 && cj < 3) || (ci == 5 && cj == 5)) return std::uint32_t{3};
                return (ci == 7 && cj == 0) ? std::uint32_t{3} : std::uint32_t{0};
            }
            return (i + j) % 6 == 0 ? std::uint32_t{1} : std::uint32_t{0};
        });
    }

    /// The all-molecule grid: 352 molecules per blob bin, 96 per moderate bin
    /// and 45 per bin of the piece (more than the 2 µm grid keeps).
    DensityGrid coarse() const {
        return coarse_grid(kNx, kNy, [this](std::int64_t i, std::int64_t j) -> std::int64_t {
            if (in_blob(i, j)) return 352;
            if (in_moderate(i, j)) return 96;
            const bool inside = wide_ ? in_wide(i, j) : in_small(i, j);
            return inside ? 45 : 0;
        });
    }

  private:
    bool wide_;
};

TEST(SectionsMask, SizeRuleCountsAllMolecules) {
    // A piece whose masked tissue holds 38 K molecules and whose all-molecule
    // count is 58 K: the size rule reads the all-molecule grid, so the piece is
    // a component; counting the masked molecules only makes it debris.
    SectionParams params;
    params.mask_require_dense_tissue = false;  // this test isolates the size rule
    const RuleSlide slide(/*wide=*/false);
    const FineGrid fine = slide.fine();
    const DensityGrid all = slide.coarse();
    const MaskCut cut = mask_cut(fine, params);
    ASSERT_TRUE(cut.applied);
    const DensityGrid masked = masked_grid(all, fine, cut);
    const SectionDetection det = detect_sections(all, &fine, params);
    EXPECT_EQ(det.sections.size(), 3u);  // the blob, the moderate region, the piece
    std::int64_t section_all = 0, section_masked = 0, section_tissue_bins = 0;
    for (std::int64_t j = 0; j < RuleSlide::kNy; ++j) for (std::int64_t i = 0; i < RuleSlide::kNx; ++i) {
        if (!RuleSlide::in_small(i, j)) continue;
        const std::size_t b = static_cast<std::size_t>(j * RuleSlide::kNx + i);
        section_all += all.counts[b];
        section_masked += masked.counts[b];
        if (masked.counts[b] >= det.tissue_threshold) ++section_tissue_bins;
    }
    EXPECT_LT(section_masked, 50000);
    EXPECT_GT(section_all, 50000);
    EXPECT_EQ(section_tissue_bins, 36 * 36);
    // The same detection with the masked molecules as the size-rule source: the
    // piece falls under the floor and becomes debris.
    const SectionDetection masked_only = detect_sections(masked, &fine, params);
    EXPECT_EQ(masked_only.sections.size(), 2u);
}

TEST(SectionsMask, SectionWithoutDenseTissueIsDebris) {
    // A 44 x 44-bin clump of 30 molecules per bin (58 K molecules, 0.32 mm^2)
    // passes the size rule but holds no tissue at the dense threshold: with the
    // dense-tissue rule it joins the nearest component, without it, it is a
    // component of its own.
    const RuleSlide slide(/*wide=*/true);
    const FineGrid fine = slide.fine();
    const DensityGrid all = slide.coarse();
    const SectionParams params;
    const SectionDetection det = detect_sections(all, &fine, params);
    ASSERT_TRUE(det.mask.applied);
    EXPECT_EQ(det.demoted_sections, 1);
    EXPECT_EQ(det.map.n_sections, 2);
    SectionParams no_rule = params;
    no_rule.mask_require_dense_tissue = false;
    const SectionDetection three = detect_sections(all, &fine, no_rule);
    EXPECT_EQ(three.demoted_sections, 0);
    EXPECT_EQ(three.map.n_sections, 3);
    EXPECT_GT(det.demoted_molecules, 50000);
    EXPECT_LT(det.demoted_molecules, 3 * 50000);
    // The demoted piece is reported in the log.
    bool reported = false;
    for (const auto& m : section_messages(det, {}, -1)) {
        if (m.text.find("without the size rule's area of tissue at the dense threshold") != std::string::npos) {
            reported = true;
        }
    }
    EXPECT_TRUE(reported);
}

TEST(Sections, GapLinkingMatchesTheBruteForcePartition) {
    // Only the tissue runs of the rows are linked, not every bin of a half
    // disc: the partition must equal a union of every pair of tissue bins
    // within the gap. Sixteen 15 x 15-bin clusters of 100 molecules per bin with
    // holes, so that the runs have their own boundaries.
    const std::int64_t kC = 15, kSide = 120;
    std::mt19937 rng(41);
    const auto occupied = [&](std::int64_t i, std::int64_t j) {
        return (i / 30) % 2 == 0 && (j / 30) % 2 == 0 && (i % 30) < kC && (j % 30) < kC;
    };
    std::vector<std::int64_t> holes(static_cast<std::size_t>(kSide * kSide), 0);
    for (auto& h : holes) h = static_cast<std::int64_t>(rng() % 5 == 0);
    const DensityGrid grid = coarse_grid(kSide, kSide, [&](std::int64_t i, std::int64_t j) {
        return occupied(i, j) && !holes[static_cast<std::size_t>(j * kSide + i)] ? std::int64_t{100}
                                                                                : std::int64_t{0};
    });
    std::vector<std::size_t> bins;  // the occupied bins
    for (std::int64_t j = 0; j < kSide; ++j) {
        for (std::int64_t i = 0; i < kSide; ++i) {
            if (grid.counts[static_cast<std::size_t>(j * kSide + i)] == 0) continue;
            bins.push_back(static_cast<std::size_t>(j * kSide + i));
        }
    }
    for (double gap_bins : {0.5, 3.0, 16.0, 40.0}) {
        SectionParams params;
        params.gap = gap_bins * grid.bin_size();
        const SectionDetection det = detect_sections(grid, nullptr, params);
        // The reference: every pair of tissue bins within the gap, union-find.
        std::map<std::size_t, std::size_t> parent;
        for (auto b : bins) parent[b] = b;
        std::function<std::size_t(std::size_t)> find = [&](std::size_t a) {
            while (parent[a] != a) a = parent[a] = parent[parent[a]];
            return a;
        };
        const double r = std::max(gap_bins, std::sqrt(2.0));
        const auto ri = static_cast<std::int64_t>(std::floor(r));
        for (auto a : bins) {
            const std::int64_t ai = static_cast<std::int64_t>(a % kSide), aj = static_cast<std::int64_t>(a / kSide);
            for (std::int64_t dj = 0; dj <= ri; ++dj) {
                for (std::int64_t di = -ri; di <= ri; ++di) {
                    if (dj == 0 && di <= 0) continue;
                    if (static_cast<double>(di * di + dj * dj) > r * r + 1e-9) continue;
                    const std::int64_t i2 = ai + di, j2 = aj + dj;
                    if (i2 < 0 || i2 >= kSide || j2 >= kSide) continue;
                    const auto b2 = static_cast<std::size_t>(j2 * kSide + i2);
                    if (grid.counts[b2] == 0) continue;
                    parent[find(a)] = find(b2);
                }
            }
        }
        std::map<std::size_t, int> reference;  // group -> component of the detection
        for (auto b : bins) {
            const std::size_t root = find(b);
            const int label = det.map.labels[b];
            const auto it = reference.find(root);
            if (it == reference.end()) reference.emplace(root, label);
            else EXPECT_EQ(it->second, label) << "gap " << gap_bins << " bin " << b;
        }
        std::set<int> labels;
        for (auto b : bins) labels.insert(det.map.labels[b]);
        EXPECT_EQ(labels.size(), reference.size()) << "gap " << gap_bins;
    }
}

TEST(Sections, LargeGapLinksTheRunsOfTheRows) {
    // 25 blobs of 20 x 20 bins over a 2000 x 2000-bin extent (32 mm at 16 um),
    // 400 bins apart: with [sections] gap = 5000 um (312 bins) the neighbours
    // stay separate; the linking walks the runs of the rows, so the cost does
    // not grow with the square of the gap.
    const std::int64_t kBlob = 20, kPitch = 400;
    std::vector<double> x, y;
    for (std::int64_t bj = 0; bj < 5; ++bj) {
        for (std::int64_t bi = 0; bi < 5; ++bi) {
            for (std::int64_t j = 0; j < kBlob; ++j) {
                for (std::int64_t i = 0; i < kBlob; ++i) {
                    for (int m = 0; m < 8; ++m) {
                        x.push_back((static_cast<double>(bi * kPitch + i) + 0.5 * (m % 2 + 0.5)) * 16.0);
                        y.push_back((static_cast<double>(bj * kPitch + j) + 0.5 * (m / 2 + 0.5)) * 16.0);
                    }
                }
            }
        }
    }
    SectionParams params;
    params.gap = 5000.0;
    const auto t0 = std::chrono::steady_clock::now();
    const auto det = detect_sections(density_grid_from_points(x, y, params), nullptr, params);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_EQ(det.map.n_sections, 25);
    EXPECT_LT(seconds, 10.0);
    // A gap that reaches the next blob joins the row of blobs.
    SectionParams wide = params;
    wide.gap = 1.1 * 16.0 * static_cast<double>(kPitch - kBlob);  // reaches the next blob
    const auto joined = detect_sections(density_grid_from_points(x, y, wide), nullptr, wide);
    EXPECT_LT(joined.map.n_sections, det.map.n_sections);
}

TEST(SectionsMask, GridCapAndDeterminism) {
    // The fine grid never exceeds the cap; a coarsened grid still gives a cut in
    // coordinate units, and the mask does not depend on the row order.
    const Points pts = four_sections(33);
    const Points shuffled = shuffled_points(pts, 34);
    for (std::int64_t max_bins : {std::int64_t{1} << 26, std::int64_t{300}, std::int64_t{40}}) {
        SectionParams params;
        params.mask_max_bins = max_bins;
        const auto g = grids_from_points(pts, params);
        const auto gs = grids_from_points(shuffled, params);
        EXPECT_EQ(g.fine.counts, gs.fine.counts);
        EXPECT_LE(g.fine.nx * g.fine.ny, max_bins);
        EXPECT_EQ(g.fine.n_molecules(), static_cast<std::int64_t>(pts.x.size()));
        const MaskCut cut = mask_cut(g.fine, params);
        const MaskCut cut_shuffled = mask_cut(gs.fine, params);
        EXPECT_EQ(cut.applied, cut_shuffled.applied);
        EXPECT_EQ(cut.local_cut, cut_shuffled.local_cut);
        EXPECT_DOUBLE_EQ(cut.signal_mean_um, cut_shuffled.signal_mean_um);
        // The effective bin follows the coarsening level.
        EXPECT_DOUBLE_EQ(cut.bin_um, params.mask_bin * std::ldexp(1.0, g.fine.level));
        const DensityGrid m1 = masked_grid(g.coarse, g.fine, cut);
        const DensityGrid m2 = masked_grid(gs.coarse, gs.fine, cut_shuffled);
        EXPECT_EQ(m1.counts, m2.counts);
        EXPECT_EQ(m1.nx, g.coarse.nx);
        EXPECT_EQ(m1.ny, g.coarse.ny);
        const SectionDetection d1 = detect_sections(g.coarse, &g.fine, params);
        const SectionDetection d2 = detect_sections(gs.coarse, &gs.fine, params);
        EXPECT_EQ(d1.map, d2.map);
        EXPECT_EQ(sections_json(d1, {}), sections_json(d2, {}));
        EXPECT_EQ(d1.demoted_sections, d2.demoted_sections);
    }
}

TEST(SectionsMask, JsonAndMessages) {
    const Points pts = four_sections(35);
    SectionParams params;
    params.mask_require_dense_tissue = false;
    const BothGrids g = grids_from_points(pts, params);
    const SectionDetection det = detect_sections(g.coarse, &g.fine, params);
    ASSERT_TRUE(det.mask.computed);
    const std::string json = sections_json(det, {});
    EXPECT_NE(json.find("\"local_count_cut\""), std::string::npos);
    EXPECT_NE(json.find("\"signal_mean_um\""), std::string::npos);
    EXPECT_NE(json.find("\"dropped_fraction\""), std::string::npos);
    bool mask_line = false;
    for (const auto& m : section_messages(det, {}, -1)) {
        if (m.text.find("Tissue mask: ") != std::string::npos &&
            m.text.find("local count") != std::string::npos) {
            mask_line = true;
            EXPECT_FALSE(m.warning);
        }
    }
    EXPECT_TRUE(mask_line);
}


using baysor_test::cli::run_cli;
using baysor_test::read_text_file;

TEST(SectionsCli, RunWritesMapAndTableIndependentOfThreads) {
    TempDir tmp("sections_cli");
    const Points pts = four_sections(18);
    const std::string f = write_csv(tmp, "m.csv", pts, true);
    std::string json[2];
    int k = 0;
    for (int threads : {1, 6}) {
        const std::string out = tmp.file("out" + std::to_string(threads));
        // Stop right after the detection (the simulated failure of loading).
        const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --threads " + std::to_string(threads) +
                                    " -o '" + out + "'", "BAYSOR_TEST=fail_at=load");
        EXPECT_NE(r.exit_code, 0);
        json[k] = read_text_file(std::filesystem::path(out) / "sections.json");
        ASSERT_FALSE(json[k].empty()) << r.out << r.err;
        EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(out) / "sections.png"));
        const std::string log = read_text_file(std::filesystem::path(out) / "segmentation_log.log");
        EXPECT_NE(log.find("Tissue sections: 4 sections"), std::string::npos) << log;
        ++k;
    }
    EXPECT_EQ(json[0], json[1]);
    const SectionMap m = section_map_from_json(json[0]);
    EXPECT_EQ(m.n_sections, 4);
}

TEST(SectionsCli, NoSectionMaskOptionIsRemoved) {
    // The mask is always on; the flag is gone (the config key too, see
    // ConfigValues.RemovedChunkAndComponentKeysAreRejected).
    TempDir tmp("sections_mask_cli");
    const Points pts = four_sections(20);
    const std::string f = write_csv(tmp, "m.csv", pts, false);
    const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --no-component-mask");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE(r.all().find("--no-component-mask"), std::string::npos) << r.all();
}

TEST(SectionsCli, ResumeReproducesTheMap) {
    // The mask is a function of the kept molecules and the parameters, so a
    // resumed run finds the same cut and writes the same sections.json.
    TempDir tmp("sections_resume");
    const Points pts = four_sections(21);
    const std::string f = write_csv(tmp, "m.csv", pts, false);
    const std::string out = tmp.file("out");
    std::string json[2];
    for (int run = 0; run < 2; ++run) {
        const auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 -o '" + out + "'" +
                                    (run == 0 ? "" : " --resume"), "BAYSOR_TEST=fail_at=load");
        EXPECT_NE(r.exit_code, 0);
        json[run] = read_text_file(std::filesystem::path(out) / "sections.json");
        ASSERT_FALSE(json[run].empty()) << r.out << r.err;
    }
    EXPECT_EQ(json[0], json[1]);
    EXPECT_NE(json[0].find("\"local_count_cut\""), std::string::npos);
}

TEST(SectionsCli, DryRunPrintsTableAndWritesNothing) {
    TempDir tmp("sections_dry");
    const Points pts = four_sections(19);
    const std::string f = write_csv(tmp, "m.csv", pts, false);
    const std::string out = tmp.file("out");
    auto r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 -o '" + out + "' --dry-run");
    EXPECT_EQ(r.exit_code, 0) << r.err;
    EXPECT_NE(r.out.find("Tissue sections: 4 sections"), std::string::npos) << r.out;
    // The dry run sees the same pieces as the run: the same table title and the
    // same tissue-mask line (the mask is fitted in the counting pass).
    {
        const std::string run_out = tmp.file("run");
        const auto rr = run_cli(tmp, "run '" + f + "' -m 5 -s 5 -o '" + run_out + "'",
                                "BAYSOR_TEST=fail_at=load");
        EXPECT_NE(rr.exit_code, 0);
        const std::string log = read_text_file(std::filesystem::path(run_out) / "segmentation_log.log");
        const std::string title = log.substr(log.find("Tissue sections: "),
                                            log.find('\n', log.find("Tissue sections: ")) - log.find("Tissue sections: "));
        EXPECT_NE(r.out.find(title), std::string::npos) << r.out << "\n--- log ---\n" << log;
        EXPECT_EQ(r.out.find("Tissue mask: ") != std::string::npos,
                  log.find("Tissue mask: ") != std::string::npos)
            << r.out << "\n--- log ---\n" << log;
    }
    EXPECT_FALSE(std::filesystem::exists(out));
    r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --dry-run --no-independent-sections");
    EXPECT_EQ(r.exit_code, 0) << r.err;
    EXPECT_EQ(r.out.find("Tissue sections"), std::string::npos) << r.out;
    const std::string gap400 = tmp.write("gap400.toml", "[sections]\ngap = 400\n");
    r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --dry-run -c '" + gap400 + "'");
    EXPECT_EQ(r.exit_code, 0) << r.err;
    EXPECT_NE(r.out.find("Tissue sections: one section"), std::string::npos) << r.out;
    const std::string gap_bad = tmp.write("gap_bad.toml", "[sections]\ngap = -1\n");
    r = run_cli(tmp, "run '" + f + "' -m 5 -s 5 --dry-run -c '" + gap_bad + "'");
    EXPECT_NE(r.exit_code, 0);
}

}  // namespace
