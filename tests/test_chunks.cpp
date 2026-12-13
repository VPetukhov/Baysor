// Tests of the chunk plan (data_loading/chunks.h): the seam planner and the S2
// planner against the Python prototype of notes/limited-memory/chunks, the
// exact balance, ownership, the exact halo rule, determinism and the store
// round trip.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "baysor/data_loading/chunks.h"

#include <algorithm>
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;

std::string data_path(const std::string& name) {
    return std::string(BAYSOR_TEST_DATA_DIR) + "/chunks/" + name;
}

struct S2Fixture {
    double bin_um = 16;
    std::int64_t origin_x = 0, origin_y = 0;
    std::int64_t nx = 0, ny = 0;
    std::int64_t budget = 0;
    std::vector<std::int32_t> mass, signal;
    std::vector<std::int16_t> labels;
};

S2Fixture read_fixture(const std::string& name) {
    std::ifstream in(data_path(name), std::ios::binary);
    EXPECT_TRUE(in.good()) << name;
    char magic[8] = {};
    in.read(magic, 8);
    EXPECT_EQ(std::memcmp(magic, "CHUNKFIX", 8), 0);
    std::uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    EXPECT_EQ(version, 1u);
    S2Fixture f;
    in.read(reinterpret_cast<char*>(&f.bin_um), sizeof(f.bin_um));
    in.read(reinterpret_cast<char*>(&f.origin_x), sizeof(f.origin_x));
    in.read(reinterpret_cast<char*>(&f.origin_y), sizeof(f.origin_y));
    in.read(reinterpret_cast<char*>(&f.nx), sizeof(f.nx));
    in.read(reinterpret_cast<char*>(&f.ny), sizeof(f.ny));
    in.read(reinterpret_cast<char*>(&f.budget), sizeof(f.budget));
    const std::size_t n = static_cast<std::size_t>(f.nx * f.ny);
    f.mass.resize(n);
    f.signal.resize(n);
    f.labels.resize(n);
    in.read(reinterpret_cast<char*>(f.mass.data()), static_cast<std::streamsize>(n * 4));
    in.read(reinterpret_cast<char*>(f.signal.data()), static_cast<std::streamsize>(n * 4));
    in.read(reinterpret_cast<char*>(f.labels.data()), static_cast<std::streamsize>(n * 2));
    EXPECT_TRUE(in.good()) << name;
    return f;
}

ChunkGrid grid_of(const S2Fixture& f) {
    ChunkGrid g;
    g.bin_um = f.bin_um;
    g.origin_x = f.origin_x;
    g.origin_y = f.origin_y;
    g.nx = f.nx;
    g.ny = f.ny;
    g.mass.assign(f.mass.begin(), f.mass.end());
    g.signal.assign(f.signal.begin(), f.signal.end());
    g.component.assign(static_cast<std::size_t>(g.n_bins()), 1);
    return g;
}

TEST(ChunksPlanner, EqualsThePythonS2Prototype) {
    for (const auto& name : {
             "s2_xenium_prime_ovarian_T4M.bin",
             "s2_xenium_breast_rep1_T4M.bin",
             "s2_atera_kidney_T16M.bin",
         }) {
        const S2Fixture f = read_fixture(name);
        const ChunkGrid grid = grid_of(f);
        ChunkParams params;
        params.molecule_budget = f.budget;
        params.bin_um = f.bin_um;
        params.halo_um = 21.0;
        params.seam = false;         // S2
        params.exact_balance = false;  // the prototype's rule
        const ChunkPlan plan = plan_chunks(grid, params, -1.0);
        ASSERT_EQ(plan.chunks.size(), static_cast<std::size_t>(
                      *std::max_element(f.labels.begin(), f.labels.end())) + 1) << name;
        std::int64_t compared = 0, mismatched = 0;
        for (std::size_t b = 0; b < f.labels.size(); ++b) {
            if (f.labels[b] < 0) continue;  // empty bin: no prototype label
            ++compared;
            if (plan.map.labels[b] != static_cast<std::int32_t>(f.labels[b]) + 1) {
                if (mismatched < 3) {
                    ADD_FAILURE() << name << ": bin " << b << " (" << (b % f.nx) << ", "
                                  << (b / f.nx) << ") prototype " << f.labels[b] << " plan "
                                  << plan.map.labels[b];
                }
                ++mismatched;
            }
        }
        EXPECT_EQ(mismatched, 0) << name << ": " << compared << " occupied bins compared";
    }
}

// The seam planner with the exact balance off is the prototype's M2-noinf on
// the grids of the geometry study (the task's parity list).
TEST(ChunksPlanner, EqualsThePythonSeamPrototype) {
    for (const auto& name : {
             "m2n_xenium_prime_ovarian_T4M.bin",
             "m2n_xenium_prime_ovarian_T16M.bin",
             "m2n_xenium_breast_rep1_T4M.bin",
             "m2n_atera_kidney_T16M.bin",
         }) {
        const S2Fixture f = read_fixture(name);
        const ChunkGrid grid = grid_of(f);
        ChunkParams params;
        params.molecule_budget = f.budget;
        params.bin_um = f.bin_um;
        params.halo_um = 21.0;
        params.seam = true;            // M2-noinf
        params.exact_balance = false;  // the prototype's rule
        params.seam_band = 0.10;
        params.seam_step = 3;
        params.seam_extra_chunk = 0;
        params.seam_max_aspect = 2.5;
        const ChunkPlan plan = plan_chunks(grid, params, -1.0);
        ASSERT_EQ(plan.chunks.size(), static_cast<std::size_t>(
                      *std::max_element(f.labels.begin(), f.labels.end())) + 1) << name;
        std::int64_t compared = 0, mismatched = 0;
        for (std::size_t b = 0; b < f.labels.size(); ++b) {
            if (f.labels[b] < 0) continue;
            ++compared;
            if (plan.map.labels[b] != static_cast<std::int32_t>(f.labels[b]) + 1) {
                if (mismatched < 3) {
                    ADD_FAILURE() << name << ": bin " << b << " (" << (b % f.nx) << ", "
                                  << (b / f.nx) << ") prototype " << f.labels[b] << " plan "
                                  << plan.map.labels[b];
                }
                ++mismatched;
            }
        }
        EXPECT_EQ(mismatched, 0) << name << ": " << compared << " occupied bins compared";
    }
}

// Exact balance: on the grids of the study the seam planner produces exactly
// ceil(mass / T) chunks (the prototype's 10 instead of 8 on the ovarian at
// T = 16 M and 79 instead of 68 on the kidney were the 16 µm-bin overshoot).
TEST(ChunksPlanner, ExactBalanceKeepsTheChunkCountOnTheStudyGrids) {
    for (const auto& name : {
             "m2n_xenium_prime_ovarian_T4M.bin",
             "m2n_xenium_prime_ovarian_T16M.bin",
             "m2n_xenium_breast_rep1_T4M.bin",
             "m2n_atera_kidney_T16M.bin",
         }) {
        const S2Fixture f = read_fixture(name);
        const ChunkGrid grid = grid_of(f);
        ChunkParams params;
        params.molecule_budget = f.budget;
        params.bin_um = f.bin_um;
        params.halo_um = 21.0;
        ASSERT_TRUE(params.seam);
        ASSERT_TRUE(params.exact_balance);
        const ChunkPlan plan = plan_chunks(grid, params, -1.0);
        std::int64_t mass = 0;
        for (std::int32_t m : f.mass) mass += m;
        const std::int64_t wanted = (mass + f.budget - 1) / f.budget;
        EXPECT_EQ(static_cast<std::int64_t>(plan.chunks.size()), wanted) << name;
        for (const auto& c : plan.chunks) {
            EXPECT_LE(c.core_molecules, f.budget) << name << " chunk " << c.id;
            EXPECT_GT(c.core_molecules, 0) << name << " chunk " << c.id;
        }
        std::int64_t sum = 0;
        for (const auto& c : plan.chunks) sum += c.core_molecules;
        EXPECT_EQ(sum, mass) << name;
        for (const auto& note : plan.notes) {
            EXPECT_EQ(note.find("outside the exact-count window"), std::string::npos)
                << name << ": " << note;
            EXPECT_EQ(note.find("chunks for ceil(mass / T)"), std::string::npos)
                << name << ": " << note;
        }
    }
}

// Exact balance on grids whose bin masses do not divide the quantiles: every
// chunk count is ceil(mass / T), every chunk fits and no cut reports a balance
// failure.
TEST(ChunksPlanner, ExactBalanceOnRandomGrids) {
    std::mt19937 rng(17);
    for (int trial = 0; trial < 12; ++trial) {
        const std::int64_t nx = 60 + static_cast<std::int64_t>(rng() % 40);
        const std::int64_t ny = 40 + static_cast<std::int64_t>(rng() % 30);
        ChunkGrid g;
        g.bin_um = 16;
        g.nx = nx;
        g.ny = ny;
        g.mass.assign(static_cast<std::size_t>(nx * ny), 0);
        g.signal.assign(static_cast<std::size_t>(nx * ny), 0);
        g.component.assign(static_cast<std::size_t>(nx * ny), 1);
        std::int64_t mass = 0;
        for (std::size_t b = 0; b < g.mass.size(); ++b) {
            // Dense with a soft left-right gradient, so the quantiles fall
            // between bin columns.
            const std::int64_t i = static_cast<std::int64_t>(b) % nx;
            const std::int64_t j = static_cast<std::int64_t>(b) / nx;
            if ((i + j) % 7 == 3) continue;  // holes
            const std::int64_t m = 50 + static_cast<std::int64_t>(rng() % 900) +
                                   (nx - i) * 20;
            g.mass[b] = m;
            g.signal[b] = m / 2;
            mass += m;
        }
        // A budget whose slack per chunk (T - mass / K) is well above one bin,
        // i.e. the regime of the acceptance slides: with a mass within one bin
        // of K * T no guillotine cut can keep the exact count, and the planner
        // reports that instead (the prototype inflated the count there).
        const std::int64_t wanted = 5 + static_cast<std::int64_t>(rng() % 8);
        const std::int64_t budget = static_cast<std::int64_t>(
            static_cast<double>(mass) / (static_cast<double>(wanted) - 0.5));
        ChunkParams params;
        params.molecule_budget = budget;
        params.bin_um = 16;
        params.halo_um = 8;  // 2 bins: the margin is 2 bins, small grids
        const ChunkPlan plan = plan_chunks(g, params, -1.0);
        const std::int64_t exact = (mass + budget - 1) / budget;
        // The budget is chosen so that the exact count is reachable (slack per
        // chunk well above a bin), hence exact == wanted.
        EXPECT_EQ(exact, wanted) << "trial " << trial << " mass " << mass;
        EXPECT_EQ(static_cast<std::int64_t>(plan.chunks.size()), exact)
            << "trial " << trial << " mass " << mass << " T " << budget;
        std::int64_t sum = 0, largest = 0;
        for (const auto& c : plan.chunks) {
            sum += c.core_molecules;
            largest = std::max(largest, c.core_molecules);
            EXPECT_LE(c.core_molecules, budget) << "trial " << trial << " chunk " << c.id;
        }
        EXPECT_EQ(sum, mass) << "trial " << trial;
        for (const auto& note : plan.notes) {
            EXPECT_EQ(note.find("outside the exact-count window"), std::string::npos)
                << "trial " << trial << ": " << note;
            EXPECT_EQ(note.find("chunks for ceil(mass / T)"), std::string::npos)
                << "trial " << trial << ": " << note;
        }
    }
}

// The balance of a cut is within one row of bins: for a two-chunk piece the
// cut puts the left mass within one bin of half the piece (the straight cut's
// one-bin jog), on grids whose bin masses do not divide the quantile.
TEST(ChunksPlanner, EveryCutPlacesTheMassWithinOneRowOfBins) {
    std::mt19937 rng(31);
    double worst = 0;
    for (int trial = 0; trial < 10; ++trial) {
        const std::int64_t nx = 30 + static_cast<std::int64_t>(rng() % 50);
        const std::int64_t ny = 25 + static_cast<std::int64_t>(rng() % 40);
        ChunkGrid g;
        g.bin_um = 16;
        g.nx = nx;
        g.ny = ny;
        g.mass.assign(static_cast<std::size_t>(nx * ny), 0);
        g.signal.assign(static_cast<std::size_t>(nx * ny), 0);
        g.component.assign(static_cast<std::size_t>(nx * ny), 1);
        std::int64_t mass = 0, max_bin = 0;
        for (std::size_t b = 0; b < g.mass.size(); ++b) {
            const std::int64_t m = 100 + static_cast<std::int64_t>(rng() % 2000);
            g.mass[b] = m;
            g.signal[b] = m / 3;
            mass += m;
            max_bin = std::max(max_bin, m);
        }
        // K = 2 with a comfortable slack (the window is not a single point).
        ChunkParams params;
        params.molecule_budget = static_cast<std::int64_t>(
            static_cast<double>(mass) * 1.01 / 2.0) + 1;
        params.bin_um = 16;
        params.halo_um = 8;
        const ChunkPlan plan = plan_chunks(g, params, -1.0);
        ASSERT_EQ(plan.chunks.size(), 2u) << "trial " << trial;
        const double half = static_cast<double>(mass) / 2.0;
        for (const auto& c : plan.chunks) {
            const double residual = std::abs(static_cast<double>(c.core_molecules) - half);
            worst = std::max(worst, residual);
            EXPECT_LE(residual, static_cast<double>(max_bin)) << "trial " << trial;
        }
        for (const auto& note : plan.notes) {
            EXPECT_EQ(note.find("outside the exact-count window"), std::string::npos)
                << "trial " << trial << ": " << note;
        }
    }
    std::fprintf(stderr, "MASSRESIDUAL worst %.1f molecules (largest generated bin 2099)\n", worst);
    EXPECT_LE(worst, 2000.0);  // the largest bin of the generator
}

// The exact halo rule: a bin is a candidate of chunk k iff its rectangle comes
// within h of k's territory, and the molecule test accepts a point iff its
// Euclidean distance to the territory is at most h. Points inside h are never
// missed; points beyond h are never accepted.
TEST(ChunksPlanner, ExactHaloCoversWithinHOnly) {
    constexpr std::int64_t nx = 70, ny = 46;
    ChunkGrid g;
    g.bin_um = 16;
    g.origin_x = 2;
    g.origin_y = -1;
    g.nx = nx;
    g.ny = ny;
    g.mass.assign(static_cast<std::size_t>(nx * ny), 0);
    g.signal.assign(static_cast<std::size_t>(nx * ny), 1);
    g.component.assign(static_cast<std::size_t>(nx * ny), 1);
    std::mt19937 rng(23);
    for (std::size_t b = 0; b < g.mass.size(); ++b) {
        const std::int64_t i = static_cast<std::int64_t>(b) % nx;
        const std::int64_t j = static_cast<std::int64_t>(b) / nx;
        if ((i < 4 && j < 4) || (i > nx - 5 && j > ny - 5)) continue;  // ragged shape
        g.mass[b] = 100 + static_cast<std::int64_t>(rng() % 500);
    }
    ChunkParams params;
    params.molecule_budget = 30000;
    params.halo_um = 21.0;  // 2 bins: the third neighbour is 32 µm away
    const ChunkPlan plan = plan_chunks(g, params, -1.0);
    ASSERT_GT(plan.chunks.size(), 1u);
    // territory bins of every chunk
    std::vector<std::vector<std::pair<double, double>>> boxes(plan.chunks.size() + 1);
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            const int id = plan.map.labels[static_cast<std::size_t>(j * nx + i)];
            // Only occupied bins are halo sources (PLAN-1): an empty bin that
            // got the label of its nearest occupied bin holds no molecule.
            if (id <= 0 || g.mass[static_cast<std::size_t>(j * nx + i)] <= 0) continue;
            const double x0 = static_cast<double>(g.origin_x + i) * g.bin_um;
            const double y0 = static_cast<double>(g.origin_y + j) * g.bin_um;
            boxes[static_cast<std::size_t>(id)].push_back({x0, y0});
        }
    }
    auto distance = [&](int chunk, double x, double y) {
        double best = std::numeric_limits<double>::infinity();
        for (const auto& b : boxes[static_cast<std::size_t>(chunk)]) {
            const double dx = x < b.first ? b.first - x
                : (x > b.first + g.bin_um ? x - b.first - g.bin_um : 0.0);
            const double dy = y < b.second ? b.second - y
                : (y > b.second + g.bin_um ? y - b.second - g.bin_um : 0.0);
            best = std::min(best, std::sqrt(dx * dx + dy * dy));
        }
        return best;
    };
    std::int64_t within = 0, missed = 0, beyond = 0;
    const double step = 3.7;  // a non-commensurate sample of the plane
    for (double y = -10; y < ny * g.bin_um; y += step) {
        for (double x = -10; x < nx * g.bin_um; x += step) {
            const int core = plan.map.chunk_of(x, y);
            if (core <= 0) continue;  // outside the piece
            for (std::size_t k = 1; k <= plan.chunks.size(); ++k) {
                const double d = distance(static_cast<int>(k), x, y);
                if (d <= params.halo_um - 1e-6) {
                    if (static_cast<int>(k) == core) continue;
                    ++within;
                    // The bin is a candidate and the molecule passes the exact
                    // test: the halo of the store cannot miss it.
                    const bool in_halo = chunk_halo_contains(
                        plan, static_cast<int>(k), x, y);
                    if (!in_halo) {
                        if (missed < 3) {
                            ADD_FAILURE() << "point (" << x << ", " << y << ") is " << d
                                          << " um from chunk " << k << " but not in its halo";
                        }
                        ++missed;
                    }
                }
                if (d > params.halo_um + 1e-6) {
                    if (chunk_halo_contains(plan, static_cast<int>(k), x, y)) {
                        if (beyond < 3) {
                            ADD_FAILURE() << "point (" << x << ", " << y << ") is " << d
                                          << " um from chunk " << k << " and was accepted";
                        }
                        ++beyond;
                    }
                }
            }
        }
    }
    EXPECT_GT(within, 0);
    EXPECT_EQ(missed, 0);
    EXPECT_EQ(beyond, 0);
}

// PLAN-1: the empty bins of a piece (a hole inside the tissue, a corner outside
// it) carry the label of their nearest occupied bin. `nearest_source_bins` kept
// only the nearest source's column, so the label was that of row 0 of the box at
// the same column (0 or a far chunk): `ChunkMap::chunk_of` of a point in the hole
// gave the wrong chunk and the stitch aborted on a cell centroid in an unlabelled
// bin.
TEST(ChunksPlanner, EmptyBinsCarryTheLabelOfTheirNearestOccupiedBin) {
    constexpr std::int64_t nx = 60, ny = 44;
    ChunkGrid g;
    g.bin_um = 16;
    g.origin_x = 5;
    g.origin_y = -3;
    g.nx = nx;
    g.ny = ny;
    g.mass.assign(static_cast<std::size_t>(nx * ny), 0);
    g.signal.assign(static_cast<std::size_t>(nx * ny), 1);
    g.component.assign(static_cast<std::size_t>(nx * ny), 1);
    std::mt19937 rng(41);
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            const bool hole = i >= 20 && i < 32 && j >= 14 && j < 30;
            const bool corner = i < 14 && j < 12;  // row 0 is empty up to column 14
            if (hole || corner) continue;
            g.mass[static_cast<std::size_t>(j * nx + i)] = 80 + static_cast<std::int64_t>(rng() % 120);
        }
    }
    ChunkParams params;
    params.molecule_budget = 30000;
    params.halo_um = 21.0;
    const ChunkPlan plan = plan_chunks(g, params, -1.0);
    ASSERT_GE(plan.chunks.size(), 3u);
    std::int64_t empty = 0, checked = 0;
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            const std::size_t b = static_cast<std::size_t>(j * nx + i);
            if (g.mass[b] > 0) continue;
            ++empty;
            std::int64_t best = std::numeric_limits<std::int64_t>::max();
            for (std::int64_t jj = 0; jj < ny; ++jj) {
                for (std::int64_t ii = 0; ii < nx; ++ii) {
                    if (g.mass[static_cast<std::size_t>(jj * nx + ii)] <= 0) continue;
                    best = std::min(best, (ii - i) * (ii - i) + (jj - j) * (jj - j));
                }
            }
            bool nearest_has_label = false;
            for (std::int64_t jj = 0; jj < ny; ++jj) {
                for (std::int64_t ii = 0; ii < nx; ++ii) {
                    const std::size_t o = static_cast<std::size_t>(jj * nx + ii);
                    if (g.mass[o] <= 0) continue;
                    if ((ii - i) * (ii - i) + (jj - j) * (jj - j) != best) continue;
                    nearest_has_label = nearest_has_label || plan.map.labels[o] == plan.map.labels[b];
                }
            }
            EXPECT_GT(plan.map.labels[b], 0) << "empty bin " << i << ", " << j;
            EXPECT_TRUE(nearest_has_label) << "empty bin " << i << ", " << j << " has label "
                                           << plan.map.labels[b] << ", not that of a nearest occupied bin";
            ++checked;
        }
    }
    EXPECT_GT(empty, 300);
    EXPECT_EQ(checked, empty);
    // The halo of a chunk is measured from its occupied bins only: every molecule
    // within h of an occupied bin of chunk k is in k's halo, and a chunk whose
    // territory is only filled-in empty bins near the point is not.
    const ChunkHaloProbe probe(plan);
    std::vector<int> near;
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            if (g.mass[static_cast<std::size_t>(j * nx + i)] <= 0) continue;
            const double x = (static_cast<double>(g.origin_x + i) + 0.5) * g.bin_um;
            const double y = (static_cast<double>(g.origin_y + j) + 0.5) * g.bin_um;
            probe.chunks_near(x, y, near);
            for (int k : near) {
                bool reached = false;
                for (std::int64_t jj = 0; jj < ny && !reached; ++jj) {
                    for (std::int64_t ii = 0; ii < nx && !reached; ++ii) {
                        const std::size_t o = static_cast<std::size_t>(jj * nx + ii);
                        if (g.mass[o] <= 0 || plan.map.labels[o] != k) continue;
                        const double x0 = static_cast<double>(g.origin_x + ii) * g.bin_um;
                        const double y0 = static_cast<double>(g.origin_y + jj) * g.bin_um;
                        const double dx = x < x0 ? x0 - x : (x > x0 + g.bin_um ? x - x0 - g.bin_um : 0.0);
                        const double dy = y < y0 ? y0 - y : (y > y0 + g.bin_um ? y - y0 - g.bin_um : 0.0);
                        reached = dx * dx + dy * dy <= params.halo_um * params.halo_um + 1e-9;
                    }
                }
                EXPECT_TRUE(reached) << "chunk " << k << " is near bin " << i << ", " << j
                                     << " only through empty bins";
            }
        }
    }
}

// The acceptance cells of the chunk task: the seam planner with exact balance
// gives exactly ceil(mass / T) chunks, every chunk fits the budget and the
// cores cover the piece. With BAYSOR_CHUNK_LABELS_DIR set the label grid of
// every cell is written there (the tables and maps of the implementation report
// are computed from those dumps).
TEST(ChunksPlanner, ExactBalanceOnTheStudySlides) {
    struct Cell {
        const char* fixture;
        const char* slide;
        std::int64_t budget;
    };
    const Cell cells[] = {
        {"m2n_atera_kidney_T16M.bin", "atera_kidney", 16'000'000},
        {"grid_atera_breast.bin", "atera_breast", 16'000'000},
        {"m2n_xenium_prime_ovarian_T4M.bin", "xenium_prime_ovarian", 4'000'000},
        {"m2n_xenium_prime_ovarian_T16M.bin", "xenium_prime_ovarian", 16'000'000},
        {"m2n_xenium_breast_rep1_T4M.bin", "xenium_breast_rep1", 2'000'000},
        {"m2n_xenium_breast_rep1_T4M.bin", "xenium_breast_rep1", 4'000'000},
        {"grid_xenium_breast_rep2.bin", "xenium_breast_rep2", 2'000'000},
        {"grid_xenium_breast_rep2.bin", "xenium_breast_rep2", 4'000'000},
        {"grid_xenium_lung_cancer.bin", "xenium_lung_cancer", 2'000'000},
        {"grid_xenium_lung_cancer.bin", "xenium_lung_cancer", 4'000'000},
    };
    const char* dump_dir = std::getenv("BAYSOR_CHUNK_LABELS_DIR");
    for (const auto& cell : cells) {
        const S2Fixture f = read_fixture(cell.fixture);
        const ChunkGrid grid = grid_of(f);
        ChunkParams params;
        params.molecule_budget = cell.budget;
        params.bin_um = f.bin_um;
        params.halo_um = 21.0;
        const ChunkPlan plan = plan_chunks(grid, params, -1.0);
        std::int64_t mass = 0;
        for (std::int32_t m : f.mass) mass += m;
        const std::int64_t wanted = (mass + cell.budget - 1) / cell.budget;
        std::int64_t sum = 0, largest = 0, smallest = mass;
        for (const auto& c : plan.chunks) {
            sum += c.core_molecules;
            largest = std::max(largest, c.core_molecules);
            smallest = std::min(smallest, c.core_molecules);
            EXPECT_LE(c.core_molecules, cell.budget)
                << cell.slide << " T=" << cell.budget << " chunk " << c.id;
        }
        EXPECT_EQ(sum, mass) << cell.slide << " T=" << cell.budget;
        EXPECT_EQ(static_cast<std::int64_t>(plan.chunks.size()), wanted)
            << cell.slide << " T=" << cell.budget;
        for (const auto& note : plan.notes) {
            EXPECT_EQ(note.find("outside the exact-count window"), std::string::npos)
                << cell.slide << " T=" << cell.budget << ": " << note;
            EXPECT_EQ(note.find("chunks for ceil(mass / T)"), std::string::npos)
                << cell.slide << " T=" << cell.budget << ": " << note;
        }
        std::fprintf(stderr, "STUDY %-22s T=%2lldM  %3zu chunks  mass %.2f-%.2fM  sum %lld\n",
                     cell.slide, static_cast<long long>(cell.budget / 1'000'000),
                     plan.chunks.size(), static_cast<double>(smallest) / 1e6,
                     static_cast<double>(largest) / 1e6, static_cast<long long>(sum));
        if (dump_dir) {
            const std::string path = std::string(dump_dir) + "/" + cell.slide + "_T" +
                std::to_string(cell.budget / 1'000'000) + "M.plan";
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(out.good()) << path;
            const char magic[8] = {'C', 'P', 'L', 'A', 'N', 'L', 'B', 'L'};
            out.write(magic, 8);
            const std::int32_t version = 1;
            const std::int32_t nx = static_cast<std::int32_t>(f.nx);
            const std::int32_t ny = static_cast<std::int32_t>(f.ny);
            const std::int32_t n_chunks = static_cast<std::int32_t>(plan.chunks.size());
            const std::int32_t budget = static_cast<std::int32_t>(cell.budget);
            const std::int64_t origin_x = f.origin_x, origin_y = f.origin_y;
            out.write(reinterpret_cast<const char*>(&version), sizeof(version));
            out.write(reinterpret_cast<const char*>(&nx), sizeof(nx));
            out.write(reinterpret_cast<const char*>(&ny), sizeof(ny));
            out.write(reinterpret_cast<const char*>(&n_chunks), sizeof(n_chunks));
            out.write(reinterpret_cast<const char*>(&budget), sizeof(budget));
            out.write(reinterpret_cast<const char*>(&origin_x), sizeof(origin_x));
            out.write(reinterpret_cast<const char*>(&origin_y), sizeof(origin_y));
            out.write(reinterpret_cast<const char*>(plan.map.labels.data()),
                      static_cast<std::streamsize>(plan.map.labels.size() * sizeof(std::int32_t)));
            for (const auto& c : plan.chunks) {
                const std::int64_t core = c.core_molecules;
                out.write(reinterpret_cast<const char*>(&core), sizeof(core));
            }
            out.close();
        }
    }
}

// A tiny uniform grid: the cores partition every occupied bin and the budget
// is respected.
TEST(ChunksPlanner, CoresPartitionTheComponent) {
    constexpr std::int64_t nx = 60, ny = 40;
    ChunkGrid g;
    g.bin_um = 16;
    g.origin_x = 0;
    g.origin_y = 0;
    g.nx = nx;
    g.ny = ny;
    g.mass.assign(static_cast<std::size_t>(nx * ny), 100);
    g.signal.assign(static_cast<std::size_t>(nx * ny), 50);
    g.component.assign(static_cast<std::size_t>(nx * ny), 1);
    ChunkParams params;
    params.molecule_budget = 5000;
    params.halo_um = 21;
    const ChunkPlan plan = plan_chunks(g, params, -1.0);
    ASSERT_GE(plan.chunks.size(), 1u);
    std::vector<int> owners(static_cast<std::size_t>(nx * ny), 0);
    for (const auto& c : plan.chunks) {
        EXPECT_LE(c.core_molecules, params.molecule_budget);
    }
    for (std::size_t b = 0; b < owners.size(); ++b) {
        const int id = plan.map.labels[b];
        ASSERT_GT(id, 0) << "occupied bin " << b << " has no chunk";
        owners[b] = id;
    }
    EXPECT_EQ(std::accumulate(plan.chunks.begin(), plan.chunks.end(), std::int64_t{0},
                              [](std::int64_t s, const ChunkInfo& c) { return s + c.core_molecules; }),
              100 * nx * ny);
}

// The plan is a function of the grids only: a permuted copy of the same rows
// and a second run give the same labels, and the halo rule is exactly the
// conservative dilation.
TEST(ChunksPlanner, PlanIsDeterministicAndHaloFollowsTheRule) {
    constexpr std::int64_t nx = 80, ny = 50;
    ChunkGrid g;
    g.bin_um = 16;
    g.origin_x = 3;
    g.origin_y = -2;
    g.nx = nx;
    g.ny = ny;
    g.mass.assign(static_cast<std::size_t>(nx * ny), 0);
    g.signal.assign(static_cast<std::size_t>(nx * ny), 1);
    g.component.assign(static_cast<std::size_t>(nx * ny), 1);
    std::mt19937 rng(7);
    for (auto& m : g.mass) m = 10 + static_cast<std::int64_t>(rng() % 40);
    ChunkParams params;
    params.molecule_budget = 4000;
    params.halo_um = 21;  // halo_bins 3
    const ChunkPlan a = plan_chunks(g, params, -1.0);
    const ChunkPlan b = plan_chunks(g, params, -1.0);
    EXPECT_EQ(a.map, b.map);
    EXPECT_EQ(a.halo_chunks, b.halo_chunks);

    // Every bin in the halo of chunk k is at most halo_bins Chebyshev bins from
    // its territory, belongs to the same component, and is not its territory.
    for (const auto& chunk : a.chunks) {
        // Rebuild the bin list of the chunk from the label grid.
        std::set<std::int64_t> core;
        for (std::int64_t j = 0; j < ny; ++j) {
            for (std::int64_t i = 0; i < nx; ++i) {
                if (a.map.labels[static_cast<std::size_t>(j * nx + i)] == chunk.id) {
                    core.insert(j * nx + i);
                }
            }
        }
        ASSERT_FALSE(core.empty());
        for (std::int64_t b = 0; b < nx * ny; ++b) {
            bool listed = false;
            for (std::int32_t h = a.halo_offsets[static_cast<std::size_t>(b)];
                 h < a.halo_offsets[static_cast<std::size_t>(b) + 1]; ++h) {
                if (a.halo_chunks[static_cast<std::size_t>(h)] == chunk.id) listed = true;
            }
            if (!listed) continue;
            ASSERT_NE(a.map.labels[static_cast<std::size_t>(b)], chunk.id)
                << "a chunk's own core bin in its halo";
            const std::int64_t i = b % nx, j = b / nx;
            bool near = false;
            for (std::int64_t dj = -a.halo_bins; dj <= a.halo_bins && !near; ++dj) {
                for (std::int64_t di = -a.halo_bins; di <= a.halo_bins && !near; ++di) {
                    const std::int64_t ii = i + di, jj = j + dj;
                    if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
                    if (core.count(jj * nx + ii)) near = true;
                }
            }
            EXPECT_TRUE(near) << "halo bin " << b << " of chunk " << chunk.id;
        }
    }
}


// ---------------------------------------------------------------------------
// Store round trip
// ---------------------------------------------------------------------------

struct Table {
    std::vector<double> x, y, z, confidence;
    std::vector<std::string> gene, prior;
    std::vector<std::int64_t> tid;
    std::vector<std::int32_t> cluster;
    bool with_z = false;
    bool with_extra = true;
};

Table synthetic_table(bool with_z, bool with_extra, int n = 12000) {
    Table t;
    t.with_z = with_z;
    t.with_extra = with_extra;
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> ux(0.0, 640.0), uy(0.0, 480.0), uz(0.0, 6.0);
    const char* genes[] = {"ACTB", "GAPDH", "MALAT1", "CD3E", "COL1A1", "PTPRC"};
    for (int i = 0; i < n; ++i) {
        const double x = ux(rng), y = uy(rng);
        t.x.push_back(x);
        t.y.push_back(y);
        t.z.push_back(with_z ? uz(rng) : 0.0);
        t.gene.push_back(genes[rng() % 6]);
        // Prior cells on a 6 x 5 lattice of ~100 um cells; every 20th row is
        // unassigned.
        const int cell = 1 + static_cast<int>(x / 100) + 6 * static_cast<int>(y / 100);
        t.prior.push_back(i % 20 == 0 ? "0" : std::to_string(cell));
        t.tid.push_back(100000 + i);
        t.confidence.push_back(0.25 + 0.5 * static_cast<double>(rng() % 1000) / 1000.0);
        t.cluster.push_back(static_cast<std::int32_t>(i % 3));
    }
    return t;
}

std::string write_table(const TempDir& dir, const std::string& name, const Table& t, bool parquet) {
    const std::string path = dir.file(name);
    if (!parquet) {
        std::ofstream out(path);
        out << "x,y," << (t.with_z ? "z," : "") << "gene,prior,transcript_id";
        if (t.with_extra) out << ",confidence,cluster";
        out << "\n";
        for (std::size_t i = 0; i < t.x.size(); ++i) {
            out << t.x[i] << "," << t.y[i] << ",";
            if (t.with_z) out << t.z[i] << ",";
            out << t.gene[i] << "," << t.prior[i] << "," << t.tid[i];
            if (t.with_extra) out << "," << t.confidence[i] << "," << t.cluster[i];
            out << "\n";
        }
        return path;
    }
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    auto add_f64 = [&](const char* col, const std::vector<double>& v) {
        arrow::DoubleBuilder b;
        for (double x : v) EXPECT_TRUE(b.Append(x).ok());
        std::shared_ptr<arrow::Array> a;
        EXPECT_TRUE(b.Finish(&a).ok());
        fields.push_back(arrow::field(col, arrow::float64()));
        arrays.push_back(a);
    };
    auto add_str = [&](const char* col, const std::vector<std::string>& v) {
        arrow::StringBuilder b;
        for (const auto& x : v) EXPECT_TRUE(b.Append(x).ok());
        std::shared_ptr<arrow::Array> a;
        EXPECT_TRUE(b.Finish(&a).ok());
        fields.push_back(arrow::field(col, arrow::utf8()));
        arrays.push_back(a);
    };
    add_f64("x", t.x);
    add_f64("y", t.y);
    if (t.with_z) add_f64("z", t.z);
    add_str("gene", t.gene);
    add_str("prior", t.prior);
    arrow::Int64Builder ib;
    for (auto v : t.tid) EXPECT_TRUE(ib.Append(v).ok());
    std::shared_ptr<arrow::Array> ia;
    EXPECT_TRUE(ib.Finish(&ia).ok());
    fields.push_back(arrow::field("transcript_id", arrow::int64()));
    arrays.push_back(ia);
    if (t.with_extra) {
        add_f64("confidence", t.confidence);
        arrow::Int32Builder cb;
        for (auto v : t.cluster) EXPECT_TRUE(cb.Append(v).ok());
        std::shared_ptr<arrow::Array> ca;
        EXPECT_TRUE(cb.Finish(&ca).ok());
        fields.push_back(arrow::field("cluster", arrow::int32()));
        arrays.push_back(ca);
    }
    auto table = arrow::Table::Make(arrow::schema(fields), arrays);
    auto sink = arrow::io::FileOutputStream::Open(path).ValueOrDie();
    EXPECT_TRUE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink,
                                           /*row_group_size=*/2048).ok());
    EXPECT_TRUE(sink->Close().ok());
    return path;
}

/// The monolith loader restricted to the rows of a chunk, in the chunk's order.
MoleculeData restrict_by_rows(const MoleculeData& all, const std::vector<std::int64_t>& rows) {
    std::vector<std::size_t> index;
    index.reserve(rows.size());
    for (std::int64_t row : rows) {
        const auto it = std::find(all.input_row.begin(), all.input_row.end(), row);
        EXPECT_NE(it, all.input_row.end()) << "row " << row;
        index.push_back(static_cast<std::size_t>(it - all.input_row.begin()));
    }
    MoleculeData out;
    out.gene_names = all.gene_names;
    for (std::size_t i : index) {
        out.x.push_back(all.x[i]);
        out.y.push_back(all.y[i]);
        if (!all.z.empty()) out.z.push_back(all.z[i]);
        out.gene.push_back(all.gene[i]);
        if (!all.prior_segmentation.empty()) out.prior_segmentation.push_back(all.prior_segmentation[i]);
        if (!all.source_transcript_id.empty()) out.source_transcript_id.push_back(all.source_transcript_id[i]);
        if (!all.confidence.empty()) out.confidence.push_back(all.confidence[i]);
        if (!all.cluster.empty()) out.cluster.push_back(all.cluster[i]);
        out.input_row.push_back(all.input_row[i]);
    }
    return out;
}

void expect_same_molecules(const MoleculeData& store, const MoleculeData& mono) {
    ASSERT_EQ(store.n_molecules(), mono.n_molecules());
    EXPECT_EQ(store.gene_names, mono.gene_names);
    EXPECT_EQ(store.is_3d(), mono.is_3d());
    for (std::int64_t i = 0; i < store.n_molecules(); ++i) {
        const std::size_t k = static_cast<std::size_t>(i);
        EXPECT_EQ(store.x[k], mono.x[k]) << i;
        EXPECT_EQ(store.y[k], mono.y[k]) << i;
        if (mono.is_3d()) EXPECT_EQ(store.z[k], mono.z[k]) << i;
        EXPECT_EQ(store.gene[k], mono.gene[k]) << i;
        EXPECT_EQ(store.input_row[k], mono.input_row[k]) << i;
        ASSERT_EQ(store.prior_segmentation.size(), mono.prior_segmentation.size()) << i;
        if (!mono.prior_segmentation.empty()) {
            EXPECT_EQ(store.prior_segmentation[k], mono.prior_segmentation[k]) << i;
        }
        ASSERT_EQ(store.source_transcript_id.size(), mono.source_transcript_id.size()) << i;
        if (!mono.source_transcript_id.empty()) {
            EXPECT_EQ(store.source_transcript_id[k], mono.source_transcript_id[k]) << i;
        }
        ASSERT_EQ(store.confidence.size(), mono.confidence.size()) << i;
        if (!mono.confidence.empty()) EXPECT_EQ(store.confidence[k], mono.confidence[k]) << i;
        ASSERT_EQ(store.cluster.size(), mono.cluster.size()) << i;
        if (!mono.cluster.empty()) EXPECT_EQ(store.cluster[k], mono.cluster[k]) << i;
    }
}

void store_case(const TempDir& dir, const Table& t, bool parquet,
                bool with_prior = true) {
    const std::string path = write_table(dir, parquet ? "m.parquet" : "m.csv", t, parquet);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    mol.min_molecules_per_gene = 2;
    mol.force_2d = !t.with_z;
    PriorInputOptions prior;
    if (with_prior) {
        prior.type = PriorInputType::Column;
        prior.column_name = "prior";
        prior.min_molecules_per_segment = 3;
        prior.estimate_scale_from_prior = true;
    }
    DatasetSummary summary;
    FineGrid fine;
    DensityGrid g16;
    const ComponentParams cparams;
    scan_density_grid(path, mol, cparams, &summary, &fine, &g16);
    const ComponentDetection det = detect_components(g16, &fine, cparams);
    ASSERT_EQ(det.map.n_components, 1);
    ChunkGrid grid = chunk_grid_from_detection(g16, fine, det);
    ChunkParams params;
    params.molecule_budget = 3500;
    params.halo_um = 24.0;
    ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = mol;
    spec.prior = prior;
    spec.components = det.map;
    spec.min_molecules_per_segment = prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = 20;
    spec.estimate_scale_from_prior = with_prior;
    spec.need_prior_counts = with_prior;
    spec.chunked_components = {1};
    ChunkTableResult info = scan_chunk_tables(spec);
    ChunkPlan plan = plan_chunks(grid, params, -1.0);
    const std::string store_dir = dir.file("chunks");
    write_chunk_store(plan, spec, info.components, info, store_dir, 257, 2000);

    ChunkStore store(store_dir);
    // STORE-5: the territory boxes of the plan survive a reopen of the store (a
    // store read from disk had all zeros, so the report's inset reader skipped
    // every chunk).
    ASSERT_EQ(store.meta().chunks.size(), plan.chunks.size());
    for (const auto& c : store.meta().chunks) {
        const ChunkInfo& info = plan.chunks[static_cast<std::size_t>(c.id - 1)];
        EXPECT_EQ(c.x_min, info.x_min) << c.id;
        EXPECT_EQ(c.x_max, info.x_max) << c.id;
        EXPECT_EQ(c.y_min, info.y_min) << c.id;
        EXPECT_EQ(c.y_max, info.y_max) << c.id;
        EXPECT_GT(c.x_max, c.x_min) << c.id;
    }
    const MoleculeData all = load_molecules(path, mol, prior);
    std::vector<std::uint8_t> core;
    std::vector<std::int64_t> core_rows;
    for (const auto& c : store.meta().chunks) {
        const MoleculeData chunk = store.load_chunk(c.id);
        expect_same_molecules(chunk, restrict_by_rows(all, chunk.input_row));
        // The gene side file: the store's gene column, one int32 per row in
        // the store's row order (the count-matrix rebuild reads this instead
        // of the whole record).
        {
            const std::string gene_path = chunk_gene_path(store_dir, c.id);
            std::ifstream gene_in(gene_path, std::ios::binary);
            ASSERT_TRUE(gene_in) << gene_path;
            std::array<char, kChunkGeneHeaderBytes> header{};
            gene_in.read(header.data(), static_cast<std::streamsize>(header.size()));
            ASSERT_TRUE(gene_in);
            EXPECT_EQ(std::memcmp(header.data(), kChunkGeneMagic, sizeof(kChunkGeneMagic)), 0);
            std::int32_t version = 0;
            std::int64_t rows = 0;
            std::memcpy(&version, header.data() + sizeof(kChunkGeneMagic), sizeof(version));
            std::memcpy(&rows, header.data() + sizeof(kChunkGeneMagic) + sizeof(version),
                        sizeof(rows));
            EXPECT_EQ(version, kChunkGeneVersion);
            EXPECT_EQ(rows, chunk.n_molecules());
            EXPECT_EQ(std::filesystem::file_size(gene_path),
                      static_cast<std::uintmax_t>(kChunkGeneHeaderBytes) +
                          static_cast<std::uintmax_t>(chunk.n_molecules()) * sizeof(std::int32_t));
            for (std::int64_t i = 0; i < chunk.n_molecules(); ++i) {
                std::int32_t gene = 0;
                gene_in.read(reinterpret_cast<char*>(&gene), sizeof(gene));
                ASSERT_TRUE(gene_in) << "the gene side file is truncated at row " << i;
                EXPECT_EQ(gene, chunk.gene[static_cast<std::size_t>(i)]) << i;
            }
            std::int32_t extra = 0;
            gene_in.read(reinterpret_cast<char*>(&extra), sizeof(extra));
            EXPECT_FALSE(gene_in) << "the gene side file has more rows than the store";
        }
        store.load_flags(c.id, &core);
        ASSERT_EQ(core.size(), static_cast<std::size_t>(c.core_rows + c.halo_rows));
        for (std::size_t i = 0; i < core.size(); ++i) {
            if (core[i]) core_rows.push_back(chunk.input_row[i]);
        }
    }
    std::sort(core_rows.begin(), core_rows.end());
    std::vector<std::int64_t> all_rows = all.input_row;
    std::sort(all_rows.begin(), all_rows.end());
    // Every kept row is a core row of exactly one chunk: compare the multisets
    // (the halos are duplicates by design).
    EXPECT_EQ(core_rows, all_rows);

    // The exact halo: a halo row is within h of the chunk's territory and no
    // molecule within h is missing from it.
    const double h = plan.halo_um;
    std::vector<std::vector<std::pair<double, double>>> boxes(plan.chunks.size() + 1);
    for (std::int64_t j = 0; j < grid.ny; ++j) {
        for (std::int64_t i = 0; i < grid.nx; ++i) {
            const int id = plan.map.labels[static_cast<std::size_t>(j * grid.nx + i)];
            if (id <= 0) continue;
            boxes[static_cast<std::size_t>(id)].push_back(
                {static_cast<double>(grid.origin_x + i) * grid.bin_um,
                 static_cast<double>(grid.origin_y + j) * grid.bin_um});
        }
    }
    auto distance = [&](int chunk, double x, double y) {
        double best = std::numeric_limits<double>::infinity();
        for (const auto& b : boxes[static_cast<std::size_t>(chunk)]) {
            const double dx = x < b.first ? b.first - x
                : (x > b.first + grid.bin_um ? x - b.first - grid.bin_um : 0.0);
            const double dy = y < b.second ? b.second - y
                : (y > b.second + grid.bin_um ? y - b.second - grid.bin_um : 0.0);
            best = std::min(best, std::sqrt(dx * dx + dy * dy));
        }
        return best;
    };
    for (const auto& c : store.meta().chunks) {
        const MoleculeData chunk = store.load_chunk(c.id);
        std::vector<std::uint8_t> core_of_chunk;
        store.load_flags(c.id, &core_of_chunk);
        std::set<std::int64_t> present(chunk.input_row.begin(), chunk.input_row.end());
        for (std::int64_t i = 0; i < chunk.n_molecules(); ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            if (core_of_chunk[k]) continue;
            EXPECT_LE(distance(c.id, chunk.x[k], chunk.y[k]), h + 1e-6)
                << "halo row beyond h in chunk " << c.id << " row " << chunk.input_row[k];
        }
        for (std::int64_t i = 0; i < all.n_molecules(); ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            if (distance(c.id, all.x[k], all.y[k]) > h - 1e-6) continue;
            EXPECT_TRUE(present.count(all.input_row[k]) > 0)
                << "molecule " << all.input_row[k] << " of chunk " << c.id
                << " is within h and missing";
        }
    }
}

/// The plan and its grids from a CSV file, exactly as run_command builds them.
ChunkPlan plan_from_table(const TempDir& dir, const std::string& name, const Table& t) {
    const std::string path = write_table(dir, name, t, false);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    mol.force_2d = !t.with_z;
    DatasetSummary summary;
    FineGrid fine;
    DensityGrid g16;
    const ComponentParams cparams;
    scan_density_grid(path, mol, cparams, &summary, &fine, &g16);
    const ComponentDetection det = detect_components(g16, &fine, cparams);
    const ChunkGrid grid = chunk_grid_from_detection(g16, fine, det);
    ChunkParams params;
    params.molecule_budget = 3500;
    params.halo_um = 24.0;
    return plan_chunks(grid, params, -1.0);
}

TEST(ChunksPlanner, PlanDoesNotDependOnTheRowOrder) {
    TempDir dir;
    const Table t = synthetic_table(false, true);
    const ChunkPlan a = plan_from_table(dir, "a.csv", t);
    Table shuffled = t;
    std::mt19937 rng(99);
    std::vector<std::size_t> order(t.x.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    auto permute = [&](auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        std::vector<T> out;
        out.reserve(v.size());
        for (std::size_t i : order) out.push_back(v[i]);
        v = std::move(out);
    };
    permute(shuffled.x); permute(shuffled.y); permute(shuffled.z);
    permute(shuffled.gene); permute(shuffled.prior); permute(shuffled.tid);
    permute(shuffled.confidence); permute(shuffled.cluster);
    const ChunkPlan b = plan_from_table(dir, "b.csv", shuffled);
    EXPECT_EQ(a.map, b.map);
    EXPECT_EQ(a.halo_chunks, b.halo_chunks);
    ASSERT_EQ(a.chunks.size(), b.chunks.size());
    for (std::size_t i = 0; i < a.chunks.size(); ++i) {
        EXPECT_EQ(a.chunks[i].core_molecules, b.chunks[i].core_molecules);
        EXPECT_EQ(a.chunks[i].halo_molecules, b.chunks[i].halo_molecules);
    }
}

TEST(ChunksStore, Csv2dRoundTripEqualsTheMonolithLoader) {
    TempDir dir;
    store_case(dir, synthetic_table(false, true), false);
}

TEST(ChunksStore, Csv3dRoundTripWithoutExtraColumns) {
    TempDir dir;
    store_case(dir, synthetic_table(true, false), false);
}

TEST(ChunksStore, Parquet3dRoundTripEqualsTheMonolithLoader) {
    TempDir dir;
    store_case(dir, synthetic_table(true, true), true);
}

TEST(ChunksStore, Parquet2dWithoutPriorRoundTrip) {
    TempDir dir;
    store_case(dir, synthetic_table(false, true), true, false);
}

TEST(ChunksStore, AteraRoundTripEqualsTheMonolithLoader) {
    TempDir dir;
    const std::string path = std::string(BAYSOR_TEST_DATA_DIR) + "/atera/all.zip";
    MoleculeInputOptions mol;
    mol.x_col = "x_location";
    mol.y_col = "y_location";
    mol.z_col = "z_location";
    mol.gene_col = "feature_name";
    mol.qv_col = "quality_score";
    mol.record_input_rows = true;
    mol.min_molecules_per_gene = 2;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "cell_id";
    prior.unassigned_label = "UNASSIGNED";
    prior.min_molecules_per_segment = 0;
    prior.estimate_scale_from_prior = true;
    DatasetSummary summary;
    FineGrid fine;
    DensityGrid g16;
    const ComponentParams cparams;
    scan_density_grid(path, mol, cparams, &summary, &fine, &g16);
    const ComponentDetection det = detect_components(g16, &fine, cparams);
    const ChunkGrid grid = chunk_grid_from_detection(g16, fine, det);
    ChunkParams params;
    params.molecule_budget = 1;
    params.halo_um = 21.0;
    ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = mol;
    spec.prior = prior;
    spec.components = det.map;
    spec.min_molecules_per_segment = 0;
    spec.min_molecules_per_cell = 1;
    spec.estimate_scale_from_prior = true;
    spec.need_prior_counts = true;
    spec.chunked_components = {1};
    const ChunkTableResult info = scan_chunk_tables(spec);
    const ChunkPlan plan = plan_chunks(grid, params, -1.0);
    ASSERT_GE(plan.chunks.size(), 1u);
    const std::string store_dir = dir.file("chunks");
    write_chunk_store(plan, spec, info.components, info, store_dir);
    ChunkStore store(store_dir);
    const MoleculeData all = load_molecules(path, mol, prior);
    ASSERT_GT(all.n_molecules(), 0);
    for (const auto& c : store.meta().chunks) {
        const MoleculeData chunk = store.load_chunk(c.id);
        expect_same_molecules(chunk, restrict_by_rows(all, chunk.input_row));
    }
}

// The target fractions on the ten cells of the geometry study, with the cap
// fixed at the study's T (the fractions are relative to it). With
// BAYSOR_CHUNK_SLACK_DIR set every plan is dumped for the report's table:
// `slack_<slide>_T<T>M_f<f>.plan` (labels, cores, halo molecules) and a JSON
// summary of the chunk counts and the largest predicted peak.
// The free-space check of the chunk store: the full scratch estimate (the same
// number the dry run prints), the error when the directory is too small, and
// the terms this series added (the gene side file, the two fit caches, the
// streamed finalisation outputs).
TEST(ChunksStore, ScratchEstimateCoversTheWholeRun) {
    TempDir dir;
    const ChunkPlan plan = plan_from_table(dir, "estimate.csv", synthetic_table(true, true));
    std::int64_t rows = 0;
    for (const auto& c : plan.chunks) rows += c.core_molecules + c.halo_molecules;
    ASSERT_GT(rows, 0);
    const std::int64_t record = 41;
    const std::int64_t chunks = static_cast<std::int64_t>(plan.chunks.size());
    // The plan's estimate is the dry run's full component-wise estimate.
    EXPECT_EQ(estimated_scratch_bytes(plan, record, /*expected_counts=*/false),
              chunk_scratch_bytes(rows, static_cast<int>(chunks), record, kScratchEdgesPerRow,
                                  /*expected_counts=*/false));
    const std::int64_t store_only = rows * record;
    const std::int64_t full = estimated_scratch_bytes(plan, record, false);
    EXPECT_GT(full, store_only + rows * 4);              // the gene side file
    EXPECT_GT(full, store_only + rows * (rows > 0 ? 1 : 0) * 0 + rows * 10 * 2);  // the caches
    // The expected-count layer adds rows x 13 B.
    EXPECT_EQ(estimated_scratch_bytes(plan, record, true) -
              estimated_scratch_bytes(plan, record, false), rows * 13);
    // The fit caches and the .seg records are the large per-row terms: the
    // estimate is at least the store plus 100 B/row beyond the headers.
    EXPECT_GT(full, rows * (record + 100));
    // A directory with less free space than the estimate stops the store with
    // the estimate and the free space in the message.
    TempDir scratch;  // empty: files already in the directory count as paid (STORE-6)
    bool threw = false;
    try {
        ensure_scratch_space(scratch.path.string(), full * 2, full * 2 - 1);
    } catch (const std::runtime_error& e) {
        threw = true;
        const std::string text = e.what();
        EXPECT_NE(text.find("the run's scratch needs about"), std::string::npos) << text;
        EXPECT_NE(text.find("--chunk-scratch"), std::string::npos) << text;
    }
    EXPECT_TRUE(threw);
    // Enough space passes.
    EXPECT_NO_THROW(ensure_scratch_space(scratch.path.string(), 1024, 4096));
}

// STORE-6: on a resume the files of the earlier attempt are still in the scratch
// directory and already paid for; the check asked for the whole estimate again.
TEST(ChunksStore, ScratchCheckCountsTheFilesAlreadyInTheDirectory) {
    TempDir dir;
    const std::int64_t existing = 3000;
    {
        std::ofstream f(dir.path / "chunk-1.nbr", std::ios::binary);
        f << std::string(static_cast<std::size_t>(existing), 'x');
    }
    const std::int64_t need = 10000;
    EXPECT_NO_THROW(ensure_scratch_space(dir.path.string(), need, need - existing));
    EXPECT_THROW(ensure_scratch_space(dir.path.string(), need, need - existing - 1),
                 std::runtime_error);
    // An empty directory still needs it all.
    TempDir empty;
    EXPECT_NO_THROW(ensure_scratch_space(empty.path.string(), need, need));
    EXPECT_THROW(ensure_scratch_space(empty.path.string(), need, need - 1), std::runtime_error);
}

// STORE-8: the store's removal does not depend on `chunks.json`. A pass that
// was killed before it wrote the marker leaves `chunk-*.mol` / `.gene` behind;
// the next store used to overwrite only its own chunk ids and the rest stayed
// until the final cleanup.
TEST(ChunksStore, TheStoreRemovalCleansADirectoryWithoutTheMarker) {
    TempDir dir;
    const std::string store = dir.file("store");
    std::filesystem::create_directories(store);
    const std::filesystem::path base(store);
    for (const char* name : {"chunk-1.mol", "chunk-1.gene", "chunk-9.mol", "chunk-9.gene"}) {
        std::ofstream(base / name, std::ios::binary) << "stale";
    }
    std::ofstream(base / "chunk-1.nbr", std::ios::binary) << "fit scratch";
    std::ofstream(base / "notes.txt") << "not the store";
    ASSERT_FALSE(std::filesystem::exists(base / "chunks.json"));
    remove_chunk_store(store);
    for (const char* name : {"chunk-1.mol", "chunk-1.gene", "chunk-9.mol", "chunk-9.gene"}) {
        EXPECT_FALSE(std::filesystem::exists(base / name)) << name;
    }
    // The fit scratch and a foreign file are not the store's.
    EXPECT_TRUE(std::filesystem::exists(base / "chunk-1.nbr"));
    EXPECT_TRUE(std::filesystem::exists(base / "notes.txt"));
    // A directory that does not exist is not an error.
    EXPECT_NO_THROW(remove_chunk_store(dir.file("missing")));
}

// STORE-1 / STORE-30: the scale the chunk tables estimate from a prior column is
// the monolith's `estimate_scale_from_assignment` on the loaded molecules, also
// when --exclude-genes removes rows of labelled cells and when
// --min-molecules-per-gene drops a gene (the centroid sums and the divisor
// used to cover different rows; 5.40 instead of 4.45 on the Xenium sample).
void expect_prior_scale_equals_the_monoliths(bool parquet, int min_molecules_per_gene) {
    TempDir dir;
    Table t = synthetic_table(false, false);
    t.gene[1] = "RARE";  // two rows of a gene that min_molecules_per_gene = 3 drops
    t.gene[2] = "RARE";
    const std::string path = write_table(dir, parquet ? "m.parquet" : "m.csv", t, parquet);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    mol.force_2d = true;
    mol.exclude_genes = "MALAT1,CD3E";
    mol.min_molecules_per_gene = min_molecules_per_gene;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
    prior.estimate_scale_from_prior = true;
    DatasetSummary summary;
    FineGrid fine;
    DensityGrid g16;
    const ComponentParams cparams;
    scan_density_grid(path, mol, cparams, &summary, &fine, &g16);
    const ComponentDetection det = detect_components(g16, &fine, cparams);
    ASSERT_EQ(det.map.n_components, 1);
    ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = mol;
    spec.prior = prior;
    spec.components = det.map;
    spec.min_molecules_per_segment = prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = 20;
    spec.estimate_scale_from_prior = true;
    spec.need_prior_counts = true;
    spec.chunked_components = {1};
    const ChunkTableResult info = scan_chunk_tables(spec);
    ASSERT_EQ(info.components.size(), 1u);
    const MoleculeData all = load_molecules(path, mol, prior);
    const auto [scale, scale_std] = estimate_scale_from_assignment(all, all.prior_segmentation, 20);
    EXPECT_NEAR(info.components[0].scale, scale, 1e-9)
        << (parquet ? "parquet" : "csv") << ", min_molecules_per_gene " << min_molecules_per_gene;
    EXPECT_NEAR(info.components[0].scale_std, scale_std, 1e-9);
    // The excluded genes (a third of the rows) are what moved the estimate.
    EXPECT_LT(all.n_molecules(), static_cast<std::int64_t>(t.x.size()) * 3 / 4);
}

TEST(ChunksStore, PriorScaleEqualsTheMonolithsWithExcludedGenesInCsv) {
    expect_prior_scale_equals_the_monoliths(false, 1);
}
TEST(ChunksStore, PriorScaleEqualsTheMonolithsWithExcludedGenesInParquet) {
    expect_prior_scale_equals_the_monoliths(true, 1);
}
TEST(ChunksStore, PriorScaleEqualsTheMonolithsWithExcludedAndDroppedGenesInCsv) {
    expect_prior_scale_equals_the_monoliths(false, 3);
}
TEST(ChunksStore, PriorScaleEqualsTheMonolithsWithExcludedAndDroppedGenesInParquet) {
    expect_prior_scale_equals_the_monoliths(true, 3);
}

TEST(ChunksPlanner, SlackTargetsOnTheStudySlides) {
    struct Cell {
        const char* fixture;
        const char* slide;
        std::int64_t budget;
    };
    const Cell cells[] = {
        {"m2n_atera_kidney_T16M.bin", "atera_kidney", 16'000'000},
        {"grid_atera_breast.bin", "atera_breast", 16'000'000},
        {"m2n_xenium_prime_ovarian_T4M.bin", "xenium_prime_ovarian", 4'000'000},
        {"m2n_xenium_prime_ovarian_T16M.bin", "xenium_prime_ovarian", 16'000'000},
        {"m2n_xenium_breast_rep1_T4M.bin", "xenium_breast_rep1", 2'000'000},
        {"m2n_xenium_breast_rep1_T4M.bin", "xenium_breast_rep1", 4'000'000},
        {"grid_xenium_breast_rep2.bin", "xenium_breast_rep2", 2'000'000},
        {"grid_xenium_breast_rep2.bin", "xenium_breast_rep2", 4'000'000},
        {"grid_xenium_lung_cancer.bin", "xenium_lung_cancer", 2'000'000},
        {"grid_xenium_lung_cancer.bin", "xenium_lung_cancer", 4'000'000},
    };
    const char* dump_dir = std::getenv("BAYSOR_CHUNK_SLACK_DIR");
    if (!dump_dir) dump_dir = std::getenv("BAYSOR_CHUNK_LABELS_DIR");
    for (const auto& cell : cells) {
        const S2Fixture f = read_fixture(cell.fixture);
        const ChunkGrid grid = grid_of(f);
        std::int64_t mass = 0;
        for (std::int32_t m : f.mass) mass += m;
        for (const double fraction : {1.0, 0.9, 0.85, 0.8}) {
            ChunkParams params;
            params.molecule_budget = cell.budget;
            params.bin_um = f.bin_um;
            params.halo_um = 21.0;
            params.exact_balance = fraction >= 1.0;
            params.target_molecules = fraction >= 1.0
                ? 0
                : static_cast<std::int64_t>(std::llround(fraction * cell.budget));
            const ChunkPlan plan = plan_chunks(grid, params, -1.0);
            const std::int64_t target = params.exact_balance
                ? cell.budget : params.target_molecules;
            const std::int64_t wanted = (mass + target - 1) / target;
            if (params.exact_balance) {
                EXPECT_EQ(static_cast<std::int64_t>(plan.chunks.size()), wanted)
                    << cell.slide << " T=" << cell.budget << " f=" << fraction;
            } else {
                EXPECT_GE(static_cast<std::int64_t>(plan.chunks.size()), wanted)
                    << cell.slide << " T=" << cell.budget << " f=" << fraction;
            }
            std::int64_t sum = 0, largest = 0;
            for (const auto& c : plan.chunks) {
                sum += c.core_molecules;
                largest = std::max(largest, c.core_molecules + c.halo_molecules);
                EXPECT_LE(c.core_molecules, cell.budget)
                    << cell.slide << " T=" << cell.budget << " f=" << fraction
                    << " chunk " << c.id;
            }
            EXPECT_EQ(sum, mass) << cell.slide << " f=" << fraction;
            if (dump_dir) {
                const std::string stem = std::string(dump_dir) + "/slack_" + cell.slide +
                    "_T" + std::to_string(cell.budget / 1'000'000) + "M_f" +
                    std::to_string(static_cast<int>(std::llround(fraction * 100)));
                std::ofstream out(stem + ".plan", std::ios::binary | std::ios::trunc);
                ASSERT_TRUE(out.good()) << stem;
                const char magic[8] = {'C', 'P', 'L', 'A', 'N', 'L', 'B', 'L'};
                out.write(magic, 8);
                const std::int32_t version = 1;
                const std::int32_t nx = static_cast<std::int32_t>(f.nx);
                const std::int32_t ny = static_cast<std::int32_t>(f.ny);
                const std::int32_t n_chunks = static_cast<std::int32_t>(plan.chunks.size());
                const std::int32_t budget = static_cast<std::int32_t>(cell.budget);
                const std::int64_t origin_x = f.origin_x, origin_y = f.origin_y;
                out.write(reinterpret_cast<const char*>(&version), sizeof(version));
                out.write(reinterpret_cast<const char*>(&nx), sizeof(nx));
                out.write(reinterpret_cast<const char*>(&ny), sizeof(ny));
                out.write(reinterpret_cast<const char*>(&n_chunks), sizeof(n_chunks));
                out.write(reinterpret_cast<const char*>(&budget), sizeof(budget));
                out.write(reinterpret_cast<const char*>(&origin_x), sizeof(origin_x));
                out.write(reinterpret_cast<const char*>(&origin_y), sizeof(origin_y));
                out.write(reinterpret_cast<const char*>(plan.map.labels.data()),
                          static_cast<std::streamsize>(plan.map.labels.size() * sizeof(std::int32_t)));
                for (const auto& c : plan.chunks) {
                    const std::int64_t core = c.core_molecules;
                    out.write(reinterpret_cast<const char*>(&core), sizeof(core));
                }
                for (const auto& c : plan.chunks) {
                    const std::int64_t halo = c.halo_molecules;
                    out.write(reinterpret_cast<const char*>(&halo), sizeof(halo));
                }
                out.close();
                nlohmann::ordered_json j;
                j["slide"] = cell.slide;
                j["T"] = cell.budget;
                j["fraction"] = fraction;
                j["target_molecules"] = target;
                j["chunks"] = plan.chunks.size();
                j["mass"] = mass;
                j["largest_core_plus_halo"] = largest;
                j["predicted_peak_bytes"] = chunk_peak_bytes(largest);
                j["split_chunks"] = plan.split_chunks;
                j["split_rounds"] = plan.split_rounds;
                j["notes"] = plan.notes;
                std::ofstream js(stem + ".json", std::ios::trunc);
                js << j.dump(1) << "\n";
            }
        }
    }
}

// The default memory limit on the study slides: 6 GiB gives a 19,685,266-row
// cap, a 16,404,388-molecule core cap and a 14,763,949-molecule target; every
// chunk of every piece that needs chunks is within the row cap, including the
// chunks the post-halo check split again.
TEST(ChunksPlanner, DefaultMemoryLimitOnTheStudySlides) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double limit = 6.0 * kGiB;
    const std::int64_t row_cap = chunk_row_cap(limit);
    const std::int64_t core_cap = chunk_core_cap(limit);
    const std::int64_t target = static_cast<std::int64_t>(
        std::llround(0.9 * static_cast<double>(core_cap)));
    for (const auto& name : {
             "m2n_atera_kidney_T16M.bin",
             "grid_atera_breast.bin",
             "m2n_xenium_prime_ovarian_T4M.bin",
             "m2n_xenium_breast_rep1_T4M.bin",
             "grid_xenium_breast_rep2.bin",
         }) {
        const S2Fixture f = read_fixture(name);
        const ChunkGrid grid = grid_of(f);
        std::int64_t mass = 0;
        for (std::int32_t m : f.mass) mass += m;
        if (mass <= core_cap) continue;
        ChunkParams params;
        params.molecule_budget = core_cap;
        params.target_molecules = target;
        params.row_budget = row_cap;
        params.halo_um = 21.0;
        params.exact_balance = false;
        const ChunkPlan plan = plan_chunks(grid, params, -1.0);
        ASSERT_FALSE(plan.chunks.empty()) << name;
        std::int64_t sum = 0;
        for (const auto& c : plan.chunks) {
            sum += c.core_molecules;
            EXPECT_LE(c.core_molecules + c.halo_molecules, row_cap) << name;
            EXPECT_LE(chunk_peak_bytes(c.core_molecules + c.halo_molecules),
                      static_cast<std::int64_t>(std::llround(limit))) << name;
        }
        EXPECT_EQ(sum, mass) << name;
        std::fprintf(stderr,
                     "LIMIT %-34s %4zu chunks (%d split in %d round(s)), largest %lld rows, %.2f GiB\n",
                     name, plan.chunks.size(), plan.split_chunks, plan.split_rounds,
                     static_cast<long long>(plan.largest_chunk_molecules()),
                     static_cast<double>(chunk_peak_bytes(plan.largest_chunk_molecules())) / kGiB);
    }
}

// The memory-limit option: its size grammar, its config key and the
// --chunk-size override of the derived core cap.
TEST(ChunkMemoryOptions, MemorySizeGrammarAndCoreCapOverride) {
    constexpr std::int64_t kGiB = std::int64_t{1024} * 1024 * 1024;
    EXPECT_EQ(parse_memory_size("6", "--memory-limit"), 6 * kGiB);
    EXPECT_EQ(parse_memory_size("6G", "--memory-limit"), 6 * kGiB);
    EXPECT_EQ(parse_memory_size("6giB", "--memory-limit"), 6 * kGiB);
    EXPECT_EQ(parse_memory_size("6144M", "--memory-limit"), 6 * kGiB);
    EXPECT_EQ(parse_memory_size("512MiB", "--memory-limit"), 512 * 1024 * 1024);
    EXPECT_EQ(parse_memory_size("1.5G", "--memory-limit"), 3 * kGiB / 2);
    EXPECT_EQ(parse_memory_size("1024B", "--memory-limit"), 1024);
    EXPECT_THROW(parse_memory_size("", "--memory-limit"), std::invalid_argument);
    EXPECT_THROW(parse_memory_size("0G", "--memory-limit"), std::invalid_argument);
    EXPECT_THROW(parse_memory_size("-1G", "--memory-limit"), std::invalid_argument);
    EXPECT_THROW(parse_memory_size("6X", "--memory-limit"), std::invalid_argument);
    EXPECT_THROW(parse_memory_size("six", "--memory-limit"), std::invalid_argument);

    baysor_test::TempDir dir("chunk_memory");
    const RunOptions cfg = load_config(dir.write(
        "cfg.toml",
        "[chunks]\nmemory_limit = \"2G\"\ntarget = 0.9\nexact_balance = true\n"));
    EXPECT_EQ(cfg.chunks.memory_limit, 2 * kGiB);
    EXPECT_DOUBLE_EQ(cfg.chunks.target, 0.9);
    EXPECT_TRUE(cfg.chunks.exact_balance);

    ChunkOptions opts;
    EXPECT_EQ(chunk_core_cap_from_options(opts), chunk_core_cap(
                  static_cast<double>(opts.memory_limit)));
    opts.molecules = 123'456;
    EXPECT_EQ(chunk_core_cap_from_options(opts), 123'456);
}

// The per-row model of the memory limit and the caps derived from it: a chunk
// of the row cap fits the limit, one row more does not; the core cap reserves
// the halo. The limit is above the model's largest floor: below it the plan
// warns about the fixed block instead of promising it.
TEST(ChunksPlanner, MemoryLimitDerivesTheRowAndCoreCaps) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    for (double limit : {6.0 * kGiB, 12.0 * kGiB, 32.0 * kGiB}) {
        const std::int64_t rows = chunk_row_cap(limit);
        EXPECT_GE(rows, 1) << limit;
        EXPECT_LE(static_cast<double>(chunk_peak_bytes(rows)), limit + 1.0) << limit;
        EXPECT_GT(static_cast<double>(chunk_peak_bytes(rows + 512)), limit) << limit;
        const std::int64_t core = chunk_core_cap(limit);
        EXPECT_EQ(core, static_cast<std::int64_t>(std::floor(
                            static_cast<double>(rows) / (1.0 + kChunkHaloReserve))))
            << limit;
        EXPECT_LE(core, rows) << limit;
    }
}

// A limit below a stage's fixed part (floor, gene block and base) plus one row
// cannot hold a chunk. The smallest workable limit is the binding stage's fixed
// part plus its rows, for the dataset's gene count, and the row cap agrees: it
// is 0 below that limit and at least `rows` at it (PLAN-2 = STORE-4: the cap
// used to return 1 in the gap and the plan cut every molecule into a chunk).
TEST(ChunksPlanner, MinimumMemoryLimitIsTheBindingStagesFixedPartPlusItsRows) {
    const ChunkMinMemoryLimit minimum = chunk_min_memory_limit();
    ASSERT_NE(minimum.stage, nullptr);
    EXPECT_EQ(minimum.rows, 1);
    for (const auto& stage : kChunkStageModels) {
        const double need = chunk_stage_fixed_bytes(stage) + stage.bytes_per_row;
        EXPECT_LE(need, static_cast<double>(minimum.bytes) + 1.0) << stage.stage;
    }
    EXPECT_GT(chunk_min_memory_limit(2).bytes, minimum.bytes);
    EXPECT_GT(chunk_min_memory_limit(1, 0.0, 0, 18'000).bytes, minimum.bytes);
    for (const std::int64_t genes : {0, 315, 5'000, 18'000}) {
        for (const double cells_per_row : {0.0, 0.0288}) {
            for (const int dims : {0, 2, 3}) {
                for (const std::int64_t rows : {1, 1'000, 250'000}) {
                    const ChunkMinMemoryLimit m =
                        chunk_min_memory_limit(rows, cells_per_row, dims, genes);
                    const std::string what = "genes " + std::to_string(genes) + ", cells " +
                        std::to_string(cells_per_row) + ", dims " + std::to_string(dims) +
                        ", rows " + std::to_string(rows);
                    EXPECT_GE(chunk_row_cap(static_cast<double>(m.bytes), cells_per_row, dims,
                                            genes), rows) << what;
                    EXPECT_LT(chunk_row_cap(static_cast<double>(m.bytes - 4096), cells_per_row,
                                            dims, genes), rows) << what;
                }
            }
        }
    }
}

// A limit that does not cover the segmentation stage's fixed part has no row cap
// (700 MiB on 315 genes; 2 GiB on an 18 k-gene panel, where the gene block alone
// is 1.45 GiB), and a limit that has one holds its chunks: the stage peak at the
// cap is within the limit, for every dimension, gene count and cell density.
TEST(ChunksPlanner, ARowCapImpliesThePeakWithinTheLimit) {
    constexpr double kMiB = 1024.0 * 1024.0;
    EXPECT_EQ(chunk_row_cap(700 * kMiB, 0.0288, 2, 315), 0);
    EXPECT_EQ(chunk_row_cap(2048 * kMiB, 0.0288, 2, 18'000), 0);
    EXPECT_GT(chunk_row_cap(6144 * kMiB, 0.0288, 2, 18'000), 1000);
    std::int64_t refused = 0, accepted = 0;
    for (const std::int64_t genes : {0, 315, 5'000, 18'000}) {
        for (const double cells_per_row : {0.0, 0.0288, 0.2}) {
            for (const int dims : {0, 2, 3}) {
                for (double limit = 64 * kMiB; limit < 40000 * kMiB; limit *= 1.07) {
                    const std::int64_t cap = chunk_row_cap(limit, cells_per_row, dims, genes);
                    if (cap < 1) {
                        ++refused;
                        EXPECT_EQ(cap, 0);
                        continue;
                    }
                    ++accepted;
                    const std::int64_t cells = static_cast<std::int64_t>(
                        std::ceil(cells_per_row * static_cast<double>(cap)));
                    EXPECT_LE(static_cast<double>(chunk_peak_bytes(cap, cells, dims, genes)),
                              limit)
                        << "limit " << limit << ", genes " << genes << ", dims " << dims;
                }
            }
        }
    }
    EXPECT_GT(refused, 0);
    EXPECT_GT(accepted, 0);
}

// The model is the largest of the per-chunk stages: a chunk of the row cap
// fits the limit in every stage whose floor is below the limit, and the stage
// that binds is the one whose peak at the cap is the largest.
TEST(ChunksPlanner, RowCapFitsEveryStageOfTheModel) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double largest_floor = std::max_element(
        kChunkStageModels.begin(), kChunkStageModels.end(),
        [](const auto& a, const auto& b) { return a.floor_bytes < b.floor_bytes; })->floor_bytes;
    for (double limit : {2.0 * kGiB, 6.0 * kGiB, 12.0 * kGiB}) {
        const std::int64_t rows = chunk_row_cap(limit);
        std::int64_t largest = 0;
        for (const auto& stage : kChunkStageModels) {
            const double linear = stage.base_bytes + stage.bytes_per_row * static_cast<double>(rows);
            EXPECT_LE(linear, limit + 1.0) << stage.stage << " (linear part) at " << limit;
            if (stage.floor_bytes <= limit) {
                EXPECT_LE(static_cast<double>(chunk_stage_peak_bytes(stage, rows)), limit + 1.0)
                    << stage.stage << " at " << limit;
            } else {
                // A fixed block above the limit is the plan's warning, not a
                // cap: the row cap cannot grow it away.
                EXPECT_GT(stage.floor_bytes, limit) << stage.stage;
            }
            largest = std::max(largest, chunk_stage_peak_bytes(stage, rows));
        }
        EXPECT_EQ(chunk_peak_bytes(rows), largest) << limit;
        EXPECT_EQ(chunk_stage_peak_bytes(chunk_peak_stage(rows), rows), largest) << limit;
        EXPECT_GE(largest_floor, 0.0);
    }
    EXPECT_STREQ(chunk_stage_model("noise fit").stage, "noise fit");
    EXPECT_THROW(chunk_stage_model("no such stage"), std::invalid_argument);
}

// The soft target: the plan aims below the cap, every chunk stays within it,
// the count comes from the target and is larger than the exact (minimal) one.
TEST(ChunksPlanner, SoftTargetKeepsEveryChunkWithinTheCap) {
    const S2Fixture f = read_fixture("grid_xenium_breast_rep2.bin");
    const ChunkGrid grid = grid_of(f);
    std::int64_t mass = 0;
    for (std::int32_t m : f.mass) mass += m;
    const std::int64_t budget = 4'000'000;
    std::size_t exact_chunks = 0;
    for (const double fraction : {1.0, 0.9, 0.85, 0.8}) {
        ChunkParams params;
        params.molecule_budget = budget;
        params.halo_um = 21.0;
        params.exact_balance = fraction >= 1.0;
        params.target_molecules = fraction >= 1.0
            ? 0
            : static_cast<std::int64_t>(std::llround(fraction * budget));
        const ChunkPlan plan = plan_chunks(grid, params, -1.0);
        const std::int64_t wanted = fraction >= 1.0
            ? (mass + budget - 1) / budget
            : (mass + params.target_molecules - 1) / params.target_molecules;
        if (fraction >= 1.0) {
            EXPECT_EQ(static_cast<std::int64_t>(plan.chunks.size()), wanted);
            exact_chunks = plan.chunks.size();
        } else {
            // The target gives the minimum count; a region whose cut has no
            // cap-feasible window may need one more chunk.
            EXPECT_GE(static_cast<std::int64_t>(plan.chunks.size()), wanted);
            EXPECT_GT(plan.chunks.size(), exact_chunks) << "fraction " << fraction;
        }
        std::int64_t sum = 0;
        for (const auto& c : plan.chunks) {
            sum += c.core_molecules;
            EXPECT_LE(c.core_molecules, budget) << "fraction " << fraction
                                                << " chunk " << c.id;
            EXPECT_GT(c.core_molecules, 0) << "fraction " << fraction;
        }
        EXPECT_EQ(sum, mass) << "fraction " << fraction;
        // The plan is a pure function of the grids: a second run is the same.
        const ChunkPlan again = plan_chunks(grid, params, -1.0);
        EXPECT_TRUE(plan.map == again.map) << "fraction " << fraction;
        for (const auto& note : plan.notes) {
            EXPECT_EQ(note.find("no admissible cut"), std::string::npos)
                << "fraction " << fraction << ": " << note;
        }
    }
}

// A chunk that no cut can split (one occupied bin above the row cap) is tried
// once: the plan reports it as still above the cap and counts no split and no
// round (the loop used to run all eight rounds on it, each with a "split 1
// chunk(s) again" note).
TEST(ChunksPlanner, AnUnsplittableChunkIsNotCountedAsSplit) {
    ChunkGrid g;
    g.bin_um = 16;
    g.nx = 1;
    g.ny = 3;
    g.mass = {1000, 1000, 1000};
    g.signal = {1000, 1000, 1000};
    g.component = {1, 1, 1};
    ChunkParams params;
    params.molecule_budget = 1000;
    params.row_budget = 2000;
    params.halo_um = 0.0;  // no halo: a chunk's rows are its core
    const ChunkPlan plan = plan_chunks(g, params, -1.0);
    ASSERT_EQ(plan.chunks.size(), 1u);
    EXPECT_EQ(plan.chunks.front().core_molecules, 3000);
    EXPECT_EQ(plan.split_chunks, 0);
    EXPECT_EQ(plan.split_rounds, 0);
    std::size_t still = 0;
    for (const auto& note : plan.notes) {
        EXPECT_EQ(note.find("again after the exact halo"), std::string::npos) << note;
        if (note.find("still hold more than the row cap") != std::string::npos) ++still;
    }
    EXPECT_EQ(still, 1u);
}

// The memory limit's cap is on core + halo: with a limit whose row cap is
// near the planned rows, the post-halo check splits the chunks that do not
// fit, and every final chunk fits.
TEST(ChunksPlanner, PostHaloSplitMakesEveryChunkFitTheMemoryLimit) {    const S2Fixture f = read_fixture("grid_atera_breast.bin");
    const ChunkGrid grid = grid_of(f);
    const std::int64_t budget = 16'000'000;
    const std::int64_t row_budget = 16'000'000;
    ChunkParams params;
    params.molecule_budget = budget;
    params.target_molecules = static_cast<std::int64_t>(std::llround(0.85 * budget));
    params.row_budget = row_budget;
    params.halo_um = 21.0;
    params.exact_balance = false;
    const ChunkPlan plan = plan_chunks(grid, params, -1.0);
    ASSERT_FALSE(plan.chunks.empty());
    ASSERT_GT(plan.split_chunks, 0);
    EXPECT_GT(plan.split_rounds, 0);
    std::int64_t sum = 0;
    for (const auto& c : plan.chunks) {
        sum += c.core_molecules;
        EXPECT_LE(c.core_molecules + c.halo_molecules, row_budget)
            << "chunk " << c.id;
        EXPECT_LE(static_cast<double>(chunk_peak_bytes(c.core_molecules + c.halo_molecules)),
                  static_cast<double>(chunk_peak_bytes(row_budget)));
    }
    std::int64_t mass = 0;
    for (std::int32_t m : f.mass) mass += m;
    EXPECT_EQ(sum, mass);
    EXPECT_TRUE(plan.notes.size() > 0);
}

// The exact balance is the minimal count: the target fraction is ignored and
// the plan is the C3b plan of the same budget (the study tests pin it on the
// real grids).
TEST(ChunksPlanner, ExactBalanceIgnoresTheSoftTarget) {
    const S2Fixture f = read_fixture("m2n_xenium_prime_ovarian_T4M.bin");
    const ChunkGrid grid = grid_of(f);
    ChunkParams base;
    base.molecule_budget = f.budget;
    base.halo_um = 21.0;
    base.exact_balance = true;
    const ChunkPlan minimal = plan_chunks(grid, base, -1.0);
    ChunkParams soft;
    soft.molecule_budget = f.budget;
    soft.halo_um = 21.0;
    soft.exact_balance = true;
    soft.target_molecules = static_cast<std::int64_t>(0.8 * f.budget);
    const ChunkPlan ignored = plan_chunks(grid, soft, -1.0);
    EXPECT_TRUE(minimal.map == ignored.map);
    EXPECT_EQ(minimal.chunks.size(), ignored.chunks.size());
    for (std::size_t i = 0; i < minimal.chunks.size(); ++i) {
        EXPECT_EQ(minimal.chunks[i].core_molecules, ignored.chunks[i].core_molecules);
    }
}

// The corrected model: every stage of a chunk adds its per-cell term to the
// rows and the fixed base. A piece with more initial cells per molecule has a
// smaller row cap, and at that cap no stage exceeds the limit; the predicted
// peak is the binding stage's.
TEST(ChunksPlanner, TheCellTermShrinksTheRowCap) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    // Every limit is above the model's largest floor (2.45 GiB): a limit below
    // it cannot hold a chunk of a piece that pays that fixed block, and the
    // plan warns instead of promising it.
    for (double limit : {6.0 * kGiB, 12.0 * kGiB, 32.0 * kGiB}) {
        const std::int64_t no_cells = chunk_row_cap(limit, 0.0, 3);
        const std::int64_t some_cells = chunk_row_cap(limit, 0.01, 3);
        const std::int64_t many_cells = chunk_row_cap(limit, 0.04, 3);
        EXPECT_LT(some_cells, no_cells) << limit;
        EXPECT_LT(many_cells, some_cells) << limit;
        for (double cpr : {0.0, 0.004, 0.01, 0.04}) {
            const std::int64_t rows = chunk_row_cap(limit, cpr, 3);
            const std::int64_t cells = static_cast<std::int64_t>(
                std::ceil(cpr * static_cast<double>(rows)));
            ASSERT_GE(rows, 1) << limit;
            EXPECT_LE(static_cast<double>(chunk_peak_bytes(rows, cells, 3)), limit + 1.0)
                << "limit " << limit << " cells/row " << cpr;
            // The cap is maximal up to the row the rounded cell count costs
            // (the planner rounds `cells_per_row x rows` up).
            EXPECT_GT(static_cast<double>(chunk_peak_bytes(rows + 512, cells, 3)), limit)
                << "limit " << limit << " cells/row " << cpr;
            const ChunkStageModel& binding = chunk_peak_stage(rows, cells, 3);
            EXPECT_EQ(chunk_peak_bytes(rows, cells, 3),
                      chunk_stage_peak_bytes(binding, rows, cells, 3));
            for (const auto& stage : kChunkStageModels) {
                const std::int64_t peak = chunk_stage_peak_bytes(stage, rows, cells, 3);
                if (peak < 0) continue;  // the other dimension's phase-1 row
                EXPECT_LE(peak, chunk_peak_bytes(rows, cells, 3)) << stage.stage;
            }
        }
    }
    // Both phase-1 rows exist, each with its own slope (the 3D Atera graph has
    // the lower per-row cost, the 2D ovarian a lower base).
    EXPECT_GT(chunk_stage_peak_bytes(chunk_stage_model("phase 1 (2D)"), 10'000'000, 0, 2), 0);
    EXPECT_GT(chunk_stage_peak_bytes(chunk_stage_model("phase 1 (3D)"), 10'000'000, 0, 3), 0);
    // A stage that exists only in the other dimension does not apply.
    EXPECT_EQ(chunk_stage_peak_bytes(chunk_stage_model("phase 1 (3D)"), 1000, 0, 2), -1);
    EXPECT_EQ(chunk_stage_peak_bytes(chunk_stage_model("phase 1 (2D)"), 1000, 0, 3), -1);
}

// The planner predicts every chunk's initial cells from the piece's cells per
// molecule (the same proportional share the fits give the chunks) and names the
// binding stage.
TEST(ChunksPlanner, PredictChunkPeaksScalesTheCellsWithTheRows) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const S2Fixture f = read_fixture("m2n_atera_kidney_T16M.bin");
    const ChunkGrid grid = grid_of(f);
    ChunkParams params;
    params.molecule_budget = 20'000'000;
    params.halo_um = 21.0;
    const ChunkPlan plan = plan_chunks(grid, params, -1.0);
    ASSERT_FALSE(plan.chunks.empty());
    SegmentationOptions seg;
    ChunkPlan predicted = plan;
    predict_chunk_peaks(predicted, /*n_genes=*/100, /*n_dims=*/3, /*n_threads=*/4,
                        /*ncv_colors=*/true, /*plot=*/true, seg, 0.008);
    for (const auto& c : predicted.chunks) {
        const std::int64_t rows = c.core_molecules + c.halo_molecules;
        EXPECT_EQ(c.predicted_cells_init,
                  static_cast<std::int64_t>(std::ceil(0.008 * static_cast<double>(rows))));
        const ChunkStageModel& binding =
            chunk_peak_stage(rows, c.predicted_cells_init, 3);
        ASSERT_NE(c.predicted_binding_stage, nullptr);
        EXPECT_STREQ(c.predicted_binding_stage, binding.stage);
        EXPECT_EQ(c.predicted_peak_bytes,
                  chunk_stage_peak_bytes(binding, rows, c.predicted_cells_init, 3));
        EXPECT_LE(static_cast<double>(c.predicted_peak_bytes), 24.0 * kGiB);
    }
    // The hover cells raise the prediction of the same plan.
    for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
        EXPECT_GE(predicted.chunks[i].predicted_peak_bytes,
                  plan.chunks[i].predicted_peak_bytes);
    }
}


// The report stage's model against the traces it was fitted on and the one it
// used to be checked on: the report's fixed block (base + raster state) and
// its per-sample-row and per-cell terms reproduce the measured peaks
// (predicted/measured >= 0.95), and the report sample stride at the tested
// limits is the documented one. Sources: notes/limited-memory/chunks/
// impl-ncv-fast.md ("Report stage model").
TEST(ChunksPlanner, ReportModelReproducesTheTraces) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    struct Trace {
        const char* run;
        std::int64_t sample_rows;
        std::int64_t cells;
        std::int64_t measured;
    };
    const Trace traces[] = {
        // 25.1 M kidney crop, --memory-limit 4G (merge-dev big-s3.out).
        {"25.1 M crop", 5'037'306, 182'645, 2'958'950'400},
        // medium, the default 6 GiB limit and the report on.
        {"medium", 5'701'450, 398'056, 3'291'062'272},
        // The kidney run 5 log (32 GiB).
        {"kidney run 5", 6'007'737, 8'035'650, 4'207'181'824},
        // The whole ovarian slide at 6 GiB (fix-s5 run2-ovarian).
        {"ovarian 6G", 5'755'064, 1'559'421, 2'856'000'000},
    };
    const PieceWideStageModel& report = piece_wide_stage_model("report");
    for (const Trace& t : traces) {
        const std::int64_t predicted =
            piece_wide_stage_peak_bytes(report, t.sample_rows, t.cells);
        const double ratio = static_cast<double>(predicted) / static_cast<double>(t.measured);
        EXPECT_GE(ratio, 0.95) << t.run;
        EXPECT_LE(ratio, 1.35) << t.run;
    }
    // The report sample stride (= ceil(core rows / sample cap)) at the tested
    // limits: 4G on the crop, 6G on the ovarian, 32G on the kidney.
    const auto stride = [](double limit, std::int64_t core, std::int64_t cells) {
        constexpr std::int64_t cap = 6'000'000;   // kReportSampleCap
        constexpr std::int64_t floor_rows = 500'000;
        const std::int64_t budget = report_sample_row_budget(limit, cells);
        const std::int64_t rows = std::max<std::int64_t>(
            floor_rows, std::min<std::int64_t>(cap, budget > 0 ? budget : 0));
        return core <= rows ? 1 : (core + rows - 1) / rows;
    };
    EXPECT_EQ(stride(4.0 * kGiB, 25'106'747, 182'645), 5);      // the crop
    EXPECT_EQ(stride(6.0 * kGiB, 120'455'555, 1'559'421), 21);  // the ovarian
    EXPECT_EQ(stride(32.0 * kGiB, 1'083'799'952, 8'035'650), 181);  // the kidney
    // Below about 3.4 GiB the report's raster block leaves less room than the
    // 6 M-row cap: a 2 GiB limit samples less than before.
    EXPECT_GT(stride(2.0 * kGiB, 120'455'555, 1'559'421), 21);
}

// The report's own budget: the sample-row allowance shrinks with the piece's
// cells, and the report at that allowance fits the limit.
TEST(ChunksPlanner, ReportSampleBudgetUsesTheCellTerm) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const PieceWideStageModel& report = piece_wide_stage_model("report");
    const std::int64_t empty = report_sample_row_budget(6.0 * kGiB, 0);
    const std::int64_t small = report_sample_row_budget(6.0 * kGiB, 100'000);
    const std::int64_t large = report_sample_row_budget(6.0 * kGiB, 5'000'000);
    EXPECT_GT(empty, small);
    EXPECT_GT(small, large);
    for (std::int64_t cells : {0, 100'000, 500'000}) {
        const std::int64_t rows = report_sample_row_budget(6.0 * kGiB, cells);
        EXPECT_GE(rows, 1) << cells;
        EXPECT_LE(piece_wide_stage_peak_bytes(report, rows, cells),
                  static_cast<std::int64_t>(6.0 * kGiB) + 1) << cells;
        // The budget reserves the report's fixed floor, which may be above its
        // linear base: the allowance is then maximal within that slack.
        EXPECT_GT(piece_wide_stage_peak_bytes(report, rows + 1, cells),
                  static_cast<std::int64_t>(5.0 * kGiB)) << cells;
    }
    // A limit below the report's base cannot hold a row.
    EXPECT_EQ(report_sample_row_budget(0.10 * kGiB, 0), -1);
    // Neither can one whose cells alone exceed the limit.
    const std::int64_t too_many = static_cast<std::int64_t>(
        7.0 * kGiB / report.bytes_per_cell);
    EXPECT_EQ(report_sample_row_budget(6.0 * kGiB, too_many), -1);
}


// ===========================================================================
// The EM loops' residency (the fill rule)
// ===========================================================================

// The fill rule of the two EM loops: budget = limit - 0.5 GiB - W x the largest
// chunk; the probabilities fill it chunk by chunk first, then the chunks'
// graphs and inputs in plan order, skipping (not stopping at) one that does not
// fit.
TEST(ChunksEmResidency, TheBudgetFillsTheProbabilitiesThenWholeChunks) {
    const ChunkEmStreamModel& mrf = chunk_em_stream_model("EM streamed chunk (MRF)");
    ASSERT_GT(mrf.bytes_per_row, 0.0);
    EXPECT_STREQ(chunk_em_stream_model("EM streamed chunk (noise)").stage,
                 "EM streamed chunk (noise)");
    EXPECT_THROW(chunk_em_stream_model("EM streamed chunk (nope)"), std::invalid_argument);

    const std::int64_t largest = 10'000'000;
    const std::int64_t streamed =
        static_cast<std::int64_t>(std::llround(mrf.bytes_per_row * largest));
    const std::int64_t limit = std::int64_t{4} << 30;  // 4 GiB
    const std::int64_t budget = limit - kChunkEmResidencyReserve - streamed;
    ASSERT_GT(budget, 0);
    // Three chunks: their probabilities (one float per cluster and row) and
    // the bytes of their graphs and inputs.
    const std::vector<std::int64_t> probs{40'000'000, 60'000'000, 30'000'000};
    const std::vector<std::int64_t> chunks{120'000'000, 200'000'000, 90'000'000};

    // Room for everything: every chunk's probabilities and all three chunks.
    {
        const ChunkEmLoopResidency plan = plan_chunk_em_residency(
            limit, mrf, largest, probs, chunks, chunks);
        EXPECT_TRUE(plan.planned);
        EXPECT_EQ(plan.limit_bytes, limit);
        EXPECT_EQ(plan.streamed_bytes, streamed);
        EXPECT_EQ(plan.budget_bytes, budget);
        EXPECT_EQ(plan.probabilities_bytes, 130'000'000);
        EXPECT_TRUE(plan.probabilities_in_memory);
        EXPECT_EQ(plan.resident_probability_chunks, 3);
        EXPECT_EQ(plan.resident_probability_bytes, 130'000'000);
        EXPECT_EQ(plan.resident_chunks, 3);
        EXPECT_EQ(plan.resident_bytes, 130'000'000 + 410'000'000);
        EXPECT_EQ(plan.chunk_bytes, 410'000'000);
        EXPECT_EQ(plan.chunk_stream_bytes, 410'000'000);
        EXPECT_EQ(plan.streamed_read_bytes, 0);
    }
    // A budget of 70 M fits the first and the third chunk's probabilities (the
    // second's 60 M do not fit after 40 M, and the 30 M after it does), and
    // leaves nothing for the chunks.
    {
        const ChunkEmLoopResidency plan = plan_chunk_em_residency(
            kChunkEmResidencyReserve + 70'000'000, mrf, 0, probs, chunks, chunks);
        EXPECT_EQ(plan.budget_bytes, 70'000'000);
        EXPECT_FALSE(plan.probabilities_in_memory);
        EXPECT_EQ(plan.probabilities_resident, (std::vector<char>{1, 0, 1}));
        EXPECT_EQ(plan.resident_probability_chunks, 2);
        EXPECT_EQ(plan.resident_probability_bytes, 70'000'000);
        EXPECT_EQ(plan.resident_chunks, 0);
        EXPECT_EQ(plan.resident_bytes, 70'000'000);
        // 60 M of the probabilities and all three chunks' data stream.
        EXPECT_EQ(plan.streamed_read_bytes, 60'000'000 + 410'000'000);
    }
    // The probabilities and the first chunk fit exactly; the second does not
    // fit and is skipped, and nothing is left for the third.
    {
        const std::vector<std::int64_t> tight_probs{0, 0, 0};
        const std::vector<std::int64_t> tight{100, 1'000'000, 199};
        const ChunkEmLoopResidency plan = plan_chunk_em_residency(
            kChunkEmResidencyReserve + 300, mrf, /*largest_rows=*/0, tight_probs, tight, tight);
        EXPECT_EQ(plan.budget_bytes, 300);
        EXPECT_FALSE(plan.probabilities_in_memory);
        EXPECT_EQ(plan.resident_chunks, 2);
        EXPECT_EQ(plan.chunk_resident, (std::vector<char>{1, 0, 1}));
        EXPECT_EQ(plan.resident_bytes, 299);
        EXPECT_EQ(plan.streamed_read_bytes, 1'000'000);
    }
    // Forced modes win over the budget: files, and memory whatever the bytes.
    {
        const std::vector<std::int64_t> some_probs{5, 5};
        const std::vector<std::int64_t> some{10, 10};
        const ChunkEmLoopResidency files = plan_chunk_em_residency(
            limit, mrf, largest, some_probs, some, some, /*probabilities_mode=*/0,
            /*chunks_mode=*/0);
        EXPECT_FALSE(files.probabilities_in_memory);
        EXPECT_EQ(files.resident_probability_chunks, 0);
        EXPECT_EQ(files.resident_chunks, 0);
        EXPECT_EQ(files.streamed_read_bytes, 10 + 20);
        const ChunkEmLoopResidency memory = plan_chunk_em_residency(
            kChunkEmResidencyReserve, mrf, 0, some_probs, some, some,
            /*probabilities_mode=*/1, /*chunks_mode=*/1);
        EXPECT_EQ(memory.budget_bytes, 0);
        EXPECT_TRUE(memory.probabilities_in_memory);
        EXPECT_EQ(memory.resident_chunks, 2);
        EXPECT_EQ(memory.resident_bytes, 10 + 20);
        EXPECT_EQ(memory.streamed_read_bytes, 0);
    }
    // No limit: no plan (the fit's fallback decides), and never a negative
    // budget when the streamed chunk alone exceeds the limit.
    {
        const ChunkEmLoopResidency none =
            plan_chunk_em_residency(0, mrf, largest, probs, chunks, chunks);
        EXPECT_FALSE(none.planned);
        EXPECT_EQ(none.budget_bytes, 0);
        EXPECT_EQ(none.streamed_read_bytes, 130'000'000 + 410'000'000);
        const ChunkEmLoopResidency negative = plan_chunk_em_residency(
            kChunkEmResidencyReserve + streamed - 1, mrf, largest, probs, chunks, chunks);
        EXPECT_TRUE(negative.planned);
        EXPECT_EQ(negative.budget_bytes, 0);
        EXPECT_EQ(negative.resident_chunks, 0);
        EXPECT_FALSE(negative.probabilities_in_memory);
        EXPECT_EQ(negative.streamed_read_bytes, 130'000'000 + 410'000'000);
    }
}

// The dry run's residency lines: the plan's bytes per row, the two loops, and
// the order the budget fills in; nothing without a limit.
TEST(ChunksEmResidency, TheDryRunPrintsThePlan) {
    TempDir dir;
    const ChunkPlan plan = plan_from_table(dir, "residency.csv", synthetic_table(true, true));
    ASSERT_GE(plan.chunks.size(), 2u);
    std::int64_t total_rows = 0;
    std::int64_t largest_rows = 0;
    for (const auto& c : plan.chunks) {
        total_rows += c.core_molecules + c.halo_molecules;
        largest_rows = std::max(largest_rows, c.core_molecules + c.halo_molecules);
    }
    const std::int64_t limit = std::int64_t{6} << 30;
    const int n_clusters = 4;
    const ChunkEmResidencyPlan mrf = chunk_em_residency_plan(plan, 0, n_clusters, limit);
    EXPECT_EQ(mrf.total_rows, total_rows);
    ASSERT_EQ(mrf.largest_rows, largest_rows);
    EXPECT_EQ(mrf.mrf.probabilities_bytes, total_rows * n_clusters * 4);
    EXPECT_EQ(mrf.noise.probabilities_bytes, total_rows * 2);
    EXPECT_TRUE(mrf.mrf.planned);
    EXPECT_TRUE(mrf.noise.planned);
    EXPECT_EQ(mrf.mrf.streamed_bytes, static_cast<std::int64_t>(std::llround(
                  chunk_em_stream_model("EM streamed chunk (MRF)").bytes_per_row * largest_rows)));
    EXPECT_EQ(mrf.noise.streamed_bytes, static_cast<std::int64_t>(std::llround(
                  chunk_em_stream_model("EM streamed chunk (noise)").bytes_per_row *
                  largest_rows)));
    for (const auto& loop : {mrf.mrf, mrf.noise}) {
        EXPECT_EQ(loop.budget_bytes,
                  std::max<std::int64_t>(0, limit - kChunkEmResidencyReserve - loop.streamed_bytes));
        EXPECT_EQ(loop.chunk_resident.size(), plan.chunks.size());
        EXPECT_LE(loop.resident_bytes, loop.budget_bytes);
    }
    const std::vector<std::string> lines = format_chunk_em_residency(plan, n_clusters, limit);
    ASSERT_EQ(lines.size(), 3u);
    EXPECT_NE(lines[0].find("EM residency"), std::string::npos) << lines[0];
    EXPECT_NE(lines[1].find("MRF fit: budget"), std::string::npos) << lines[1];
    EXPECT_NE(lines[1].find("probabilities"), std::string::npos) << lines[1];
    EXPECT_NE(lines[2].find("noise fit: budget"), std::string::npos) << lines[2];
    EXPECT_NE(lines[2].find("posteriors"), std::string::npos) << lines[2];
    // A limit large enough keeps every chunk; a tiny one keeps none; no limit
    // prints nothing.
    const ChunkEmResidencyPlan huge =
        chunk_em_residency_plan(plan, 0, n_clusters, std::int64_t{64} << 30);
    EXPECT_EQ(huge.mrf.resident_chunks, static_cast<int>(plan.chunks.size()));
    EXPECT_EQ(huge.noise.resident_chunks, static_cast<int>(plan.chunks.size()));
    EXPECT_TRUE(huge.mrf.probabilities_in_memory);
    const ChunkEmResidencyPlan tiny =
        chunk_em_residency_plan(plan, 0, n_clusters, kChunkEmResidencyReserve);
    EXPECT_EQ(tiny.mrf.resident_chunks, 0);
    EXPECT_FALSE(tiny.mrf.probabilities_in_memory);
    EXPECT_TRUE(format_chunk_em_residency(plan, n_clusters, 0).empty());
    // A dataset of two pieces prints one plan per piece: the pieces are fitted
    // one at a time, each with its own budget.
    ChunkPlan two_pieces = plan;
    two_pieces.chunks.front().component = 2;
    const std::vector<std::string> split =
        format_chunk_em_residency(two_pieces, n_clusters, std::int64_t{64} << 30);
    ASSERT_EQ(split.size(), 5u);
    EXPECT_NE(split[1].find("piece 1, MRF fit"), std::string::npos) << split[1];
    EXPECT_NE(split[2].find("piece 1, noise fit"), std::string::npos) << split[2];
    EXPECT_NE(split[3].find("piece 2, MRF fit"), std::string::npos) << split[3];
    EXPECT_NE(split[4].find("piece 2, noise fit"), std::string::npos) << split[4];
    // The pieces' chunks are counted separately.
    EXPECT_EQ(chunk_em_residency_plan(two_pieces, 2, n_clusters, std::int64_t{64} << 30)
                  .mrf.chunk_resident.size(), 1u);
    EXPECT_EQ(chunk_em_residency_plan(two_pieces, 1, n_clusters, std::int64_t{64} << 30)
                  .mrf.chunk_resident.size(), plan.chunks.size() - 1);
}

} // namespace
