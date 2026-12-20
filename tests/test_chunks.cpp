// Tests of the chunk plan (data_loading/chunks.h): the seam planner on the
// grids of the chunk-geometry study, the soft target, ownership, the exact halo
// rule, determinism and the store round trip.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "baysor/chunked/chunks.h"

#include "baysor/data_loading/sections.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include "test_chunk_grid_fixtures.h"
#include "test_cov_helpers.h"

namespace {

const ChunkStageModel& test_peak_stage(std::int64_t rows, std::int64_t cells = 0,
                                       int dims = 0, std::int64_t n_genes = 0) {
    ChunkModelInputs inputs;
    inputs.dims = dims;
    return chunk_peak_stage_for(rows, cells, inputs, n_genes);
}

std::int64_t test_peak_bytes(std::int64_t rows, std::int64_t cells = 0, int dims = 0,
                             std::int64_t n_genes = 0) {
    return chunk_stage_peak_bytes(test_peak_stage(rows, cells, dims, n_genes), rows, cells, dims,
                                 n_genes);
}

/// The tests' form of ChunkHaloProbe::chunks_near: whether (x, y) is in the
/// halo of chunk.
bool chunk_halo_contains(const ChunkPlan& plan, int chunk, double x, double y) {
    std::vector<int> near;
    ChunkHaloProbe(plan).chunks_near(x, y, near);
    return std::find(near.begin(), near.end(), chunk) != near.end();
}

using namespace baysor;
using baysor_test::TempDir;
using baysor_test::GridFixture;
using baysor_test::grid_of;
using baysor_test::read_fixture;



// The target at the cap on grids whose bin masses do not divide the quantiles:
// every chunk fits the cap, the cores cover the piece, the count is at least
// ceil(mass / T), and no cut reports a cap window whose bounds cross.
TEST(ChunksPlanner, TargetAtTheCapKeepsEveryChunkWithinTheBudget) {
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
        g.section.assign(static_cast<std::size_t>(nx * ny), 1);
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
        // i.e. the regime of the acceptance slides.
        const std::int64_t wanted = 5 + static_cast<std::int64_t>(rng() % 8);
        const std::int64_t budget = static_cast<std::int64_t>(
            static_cast<double>(mass) / (static_cast<double>(wanted) - 0.5));
        ChunkParams params;
        params.molecule_budget = budget;
        params.target_molecules = budget;  // the soft target at the cap
        params.halo_um = 8;  // 2 bins: the margin is 2 bins, small grids
        const ChunkPlan plan = plan_chunks(g, params, -1.0);
        const std::int64_t exact = (mass + budget - 1) / budget;
        EXPECT_GE(static_cast<std::int64_t>(plan.chunks.size()), exact)
            << "trial " << trial << " mass " << mass << " T " << budget;
        std::int64_t sum = 0;
        for (const auto& c : plan.chunks) {
            sum += c.core_molecules;
            EXPECT_LE(c.core_molecules, budget) << "trial " << trial << " chunk " << c.id;
        }
        EXPECT_EQ(sum, mass) << "trial " << trial;
        for (const auto& note : plan.notes) {
            const std::size_t at = note.find("outside the cap window [");
            if (at == std::string::npos) continue;
            const std::size_t lo_at = note.find('[', at) + 1;
            const std::size_t comma = note.find(',', lo_at);
            ASSERT_NE(comma, std::string::npos) << note;
            const double lo = std::stod(note.substr(lo_at, comma - lo_at));
            const double hi = std::stod(note.substr(comma + 1, note.find(']', comma) - comma - 1));
            EXPECT_LE(lo, hi) << "trial " << trial << ": " << note;
        }
    }
}


// PLAN-7: an over-full region (one a parent cut left with more mass than its
// planned chunks hold) gets ceil(mass / target) chunks, not ceil(mass / cap):
// its chunks keep the soft target's slack and no cut reports a crossed cap
// window. The kidney grid at target 0.7 (11.2 M for a 16 M cap) used to leave
// cores at the cap and cap windows with lo > hi.
TEST(ChunksPlanner, SoftTargetKeepsEveryChunkWithinTheCap) {
    const GridFixture f = read_fixture("atera_kidney.bin");
    const ChunkGrid grid = grid_of(f);
    std::int64_t mass = 0;
    for (std::int32_t m : f.mass) mass += m;
    ChunkParams params;
    params.molecule_budget = 16'000'000;
    params.target_molecules = 11'200'000;  // 0.7 of the cap
    params.halo_um = 21.0;
    const ChunkPlan plan = plan_chunks(grid, params, -1.0);
    ASSERT_GT(plan.chunks.size(), 1u);
    const std::int64_t wanted = (mass + params.target_molecules - 1) / params.target_molecules;
    EXPECT_GE(static_cast<std::int64_t>(plan.chunks.size()), wanted);
    std::int64_t sum = 0;
    for (const auto& c : plan.chunks) {
        sum += c.core_molecules;
        EXPECT_LE(c.core_molecules, params.molecule_budget) << "chunk " << c.id;
        EXPECT_LE(c.core_molecules, params.target_molecules * 3 / 2) << "chunk " << c.id;
    }
    EXPECT_EQ(sum, mass);
    for (const auto& note : plan.notes) {
        const std::size_t at = note.find("outside the cap window [");
        if (at == std::string::npos) continue;
        const std::size_t lo_at = note.find('[', at) + 1;
        const std::size_t comma = note.find(',', lo_at);
        ASSERT_NE(comma, std::string::npos) << note;
        const double lo = std::stod(note.substr(lo_at, comma - lo_at));
        const double hi = std::stod(note.substr(comma + 1, note.find(']', comma) - comma - 1));
        EXPECT_LE(lo, hi) << note;
    }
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
    g.section.assign(static_cast<std::size_t>(nx * ny), 1);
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
    std::int64_t within = 0, missed = 0, beyond = 0, skipped = 0;
    const ChunkHaloProbe probe(plan);
    std::vector<int> near;
    const double step = 3.7;  // a non-commensurate sample of the plane
    for (double y = -10; y < ny * g.bin_um; y += step) {
        for (double x = -10; x < nx * g.bin_um; x += step) {
            const int core = plan.map.chunk_of(x, y);
            if (core <= 0) continue;  // outside the piece
            // The store skips the exact test in a bin not flagged as near
            // another chunk: there, no chunk but the core one is within h.
            const std::int64_t bin = g.index_of(x, y);
            if (bin >= 0 && !plan.near_other_chunk[static_cast<std::size_t>(bin)]) {
                ++skipped;
                probe.chunks_near(x, y, near);
                for (int k : near) EXPECT_EQ(k, core) << "(" << x << ", " << y << ")";
            }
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
    EXPECT_GT(skipped, 0);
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
    g.section.assign(static_cast<std::size_t>(nx * ny), 1);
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

// The study slides of the chunk-geometry study: for every cell (a slide grid
// at one molecule budget) the plan at the cap (target = budget) and at the
// three target fractions the study used (0.9 is kChunkSoftTarget, the planner default).
// Every chunk fits the cap, the cores cover the piece and the count is at
// least ceil(mass / target). On the cell marked `soft_target` the plan is
// also a pure function of the grids, every chunk holds molecules and no cut
// reports "no admissible cut".
TEST(ChunksPlanner, PlansOnTheStudySlides) {
    struct Cell {
        const char* fixture;
        const char* slide;
        std::int64_t budget;
        bool soft_target;
    };
    const Cell cells[] = {
        {"atera_kidney.bin", "atera_kidney", 16'000'000, false},
        {"atera_breast.bin", "atera_breast", 16'000'000, false},
        {"xenium_prime_ovarian.bin", "xenium_prime_ovarian", 4'000'000, true},
        {"xenium_prime_ovarian.bin", "xenium_prime_ovarian", 16'000'000, false},
    };
    for (const auto& cell : cells) {
        const GridFixture f = read_fixture(cell.fixture);
        const ChunkGrid grid = grid_of(f);
        std::int64_t mass = 0;
        for (std::int32_t m : f.mass) mass += m;
        for (const double fraction : {1.0, 0.9, 0.85, 0.8}) {
            ChunkParams params;
            params.molecule_budget = cell.budget;
            params.halo_um = 21.0;
            params.target_molecules = static_cast<std::int64_t>(
                std::llround(fraction * static_cast<double>(cell.budget)));
            const ChunkPlan plan = plan_chunks(grid, params, -1.0);
            const std::int64_t wanted =
                (mass + params.target_molecules - 1) / params.target_molecules;
            EXPECT_GE(static_cast<std::int64_t>(plan.chunks.size()), wanted)
                << cell.slide << " T=" << cell.budget << " f=" << fraction;
            std::int64_t sum = 0;
            for (const auto& c : plan.chunks) {
                sum += c.core_molecules;
                EXPECT_LE(c.core_molecules, cell.budget)
                    << cell.slide << " T=" << cell.budget << " f=" << fraction
                    << " chunk " << c.id;
            }
            EXPECT_EQ(sum, mass) << cell.slide << " f=" << fraction;
            if (!cell.soft_target || fraction == 1.0) continue;
            for (const auto& c : plan.chunks) {
                EXPECT_GT(c.core_molecules, 0) << cell.slide << " f=" << fraction
                                               << " chunk " << c.id;
            }
            const ChunkPlan again = plan_chunks(grid, params, -1.0);
            EXPECT_TRUE(plan.map == again.map) << cell.slide << " f=" << fraction;
            for (const auto& note : plan.notes) {
                EXPECT_EQ(note.find("no admissible cut"), std::string::npos)
                    << cell.slide << " f=" << fraction << ": " << note;
            }
        }
    }
}

// A tiny uniform grid: the cores partition every occupied bin and the budget
// is respected.
TEST(ChunksPlanner, CoresPartitionTheSection) {
    constexpr std::int64_t nx = 60, ny = 40;
    ChunkGrid g;
    g.bin_um = 16;
    g.origin_x = 0;
    g.origin_y = 0;
    g.nx = nx;
    g.ny = ny;
    g.mass.assign(static_cast<std::size_t>(nx * ny), 100);
    g.signal.assign(static_cast<std::size_t>(nx * ny), 50);
    g.section.assign(static_cast<std::size_t>(nx * ny), 1);
    ChunkParams params;
    params.molecule_budget = 5000;
    params.halo_um = 21;
    const ChunkPlan plan = plan_chunks(g, params, -1.0);
    ASSERT_GE(plan.chunks.size(), 1u);
    for (const auto& c : plan.chunks) {
        EXPECT_LE(c.core_molecules, params.molecule_budget);
    }
    for (std::size_t b = 0; b < static_cast<std::size_t>(nx * ny); ++b) {
        ASSERT_GT(plan.map.labels[b], 0) << "occupied bin " << b << " has no chunk";
    }
    EXPECT_EQ(std::accumulate(plan.chunks.begin(), plan.chunks.end(), std::int64_t{0},
                              [](std::int64_t s, const ChunkInfo& c) { return s + c.core_molecules; }),
              100 * nx * ny);
}

// The plan is a function of the grids only: a second run on the same grid
// gives the same labels and the same near-chunk flags, and the halo rule is
// exactly the conservative dilation. (A permuted copy of the rows is checked
// by PlanDoesNotDependOnTheRowOrder.)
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
    g.section.assign(static_cast<std::size_t>(nx * ny), 1);
    std::mt19937 rng(7);
    for (auto& m : g.mass) m = 10 + static_cast<std::int64_t>(rng() % 40);
    ChunkParams params;
    params.molecule_budget = 4000;
    params.halo_um = 21;  // halo_bins 3
    const ChunkPlan a = plan_chunks(g, params, -1.0);
    const ChunkPlan b = plan_chunks(g, params, -1.0);
    EXPECT_EQ(a.map, b.map);
    EXPECT_EQ(a.near_other_chunk, b.near_other_chunk);

    // Every bin flagged as near another chunk is at most halo_bins Chebyshev
    // bins from the territory of a chunk other than its own.
    std::vector<char> near_some(static_cast<std::size_t>(nx * ny), 0);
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
            if (a.map.labels[static_cast<std::size_t>(b)] == chunk.id) continue;
            const std::int64_t i = b % nx, j = b / nx;
            bool near = false;
            for (std::int64_t dj = -a.halo_bins; dj <= a.halo_bins && !near; ++dj) {
                for (std::int64_t di = -a.halo_bins; di <= a.halo_bins && !near; ++di) {
                    const std::int64_t ii = i + di, jj = j + dj;
                    if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
                    if (core.count(jj * nx + ii)) near = true;
                }
            }
            if (near) near_some[static_cast<std::size_t>(b)] = 1;
        }
    }
    for (std::int64_t b = 0; b < nx * ny; ++b) {
        if (a.near_other_chunk[static_cast<std::size_t>(b)]) {
            EXPECT_TRUE(near_some[static_cast<std::size_t>(b)]) << "flagged bin " << b;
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
    const SectionParams cparams;
    const DensityGrid density = scan_density_grid(path, mol, cparams, &summary, &fine);
    const SectionDetection det = detect_sections(density, &fine, cparams);
    ASSERT_EQ(det.map.n_sections, 1);
    ChunkGrid grid = chunk_grid_from_detection(density, det);
    ChunkParams params;
    params.molecule_budget = 3500;
    params.halo_um = 24.0;
    ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = mol;
    spec.prior = prior;
    spec.sections = det.map;
    spec.min_molecules_per_segment = prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = 20;
    spec.estimate_scale_from_prior = with_prior;
    spec.need_prior_counts = with_prior;
    ChunkTableResult info = scan_chunk_tables(spec);
    ChunkPlan plan = plan_chunks(grid, params, -1.0);
    const std::string store_dir = dir.file("chunks");
    write_chunk_store(plan, spec, info, store_dir, 257, 2000);

    // STORE-11: a resumed run finds the store of the same input, options and
    // plan and keeps it; another option, a changed input, a truncated chunk
    // file or a missing fingerprint make it write the store again.
    {
        namespace fs = std::filesystem;
        const fs::path first = fs::path(store_dir) / "chunk-1.mol";
        const auto written = fs::last_write_time(first);
        const std::optional<ChunkStoreMeta> same = reuse_chunk_store(plan, spec, info, store_dir);
        ASSERT_TRUE(same.has_value());
        EXPECT_EQ(same->n_molecules, ChunkStore(store_dir).meta().n_molecules);
        EXPECT_EQ(same->scratch_bytes, ChunkStore(store_dir).meta().scratch_bytes);
        EXPECT_EQ(fs::last_write_time(first), written);
        ChunkScanSpec other = spec;
        other.molecules.exclude_genes = "no-such-gene";
        EXPECT_FALSE(reuse_chunk_store(plan, other, info, store_dir).has_value());
        const std::string copy = dir.file("chunks-copy");
        fs::copy(store_dir, copy, fs::copy_options::recursive);
        ASSERT_TRUE(reuse_chunk_store(plan, spec, info, copy).has_value());
        fs::resize_file(fs::path(copy) / "chunk-1.mol", fs::file_size(first) - 1);
        EXPECT_FALSE(reuse_chunk_store(plan, spec, info, copy).has_value());
        fs::remove_all(copy);
        fs::copy(store_dir, copy, fs::copy_options::recursive);
        fs::remove(fs::path(copy) / "chunks.fingerprint");
        EXPECT_FALSE(reuse_chunk_store(plan, spec, info, copy).has_value());
        const auto input_time = fs::last_write_time(path);
        fs::last_write_time(path, input_time + std::chrono::seconds(5));
        EXPECT_FALSE(reuse_chunk_store(plan, spec, info, store_dir).has_value());
        fs::last_write_time(path, input_time);
        EXPECT_TRUE(reuse_chunk_store(plan, spec, info, store_dir).has_value());
    }

    ChunkStore store(store_dir);
    // STORE-5: the territory boxes of the plan survive a reopen of the store (a
    // store read from disk had all zeros, so the report's inset reader skipped
    // every chunk).
    ASSERT_EQ(store.meta().chunks.size(), plan.chunks.size());
    for (const auto& c : store.meta().chunks) {
        const ChunkInfo& info = plan.chunks[static_cast<std::size_t>(c.id - 1)];
        EXPECT_EQ(c.box.x_min, info.x_min) << c.id;
        EXPECT_EQ(c.box.x_max, info.x_max) << c.id;
        EXPECT_EQ(c.box.y_min, info.y_min) << c.id;
        EXPECT_EQ(c.box.y_max, info.y_max) << c.id;
        EXPECT_GT(c.box.x_max, c.box.x_min) << c.id;
    }
    const MoleculeData all = load_molecules(path, mol, prior);
    std::vector<std::uint8_t> core;
    std::vector<std::int64_t> core_rows;
    for (const auto& c : store.meta().chunks) {
        const MoleculeData chunk = store.load_chunk(c.id, &core);
        expect_same_molecules(chunk, restrict_by_rows(all, chunk.input_row));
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
        std::vector<std::uint8_t> core_of_chunk;
        const MoleculeData chunk = store.load_chunk(c.id, &core_of_chunk);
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
    const SectionParams cparams;
    const DensityGrid density = scan_density_grid(path, mol, cparams, &summary, &fine);
    const SectionDetection det = detect_sections(density, &fine, cparams);
    const ChunkGrid grid = chunk_grid_from_detection(density, det);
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
    EXPECT_EQ(a.near_other_chunk, b.near_other_chunk);
    ASSERT_EQ(a.chunks.size(), b.chunks.size());
    for (std::size_t i = 0; i < a.chunks.size(); ++i) {
        EXPECT_EQ(a.chunks[i].core_molecules, b.chunks[i].core_molecules);
        EXPECT_EQ(a.chunks[i].halo_molecules, b.chunks[i].halo_molecules);
    }
}

// The record layout of every combination of the store's optional columns: the
// size is the sum of the fields, and a record decodes to what was encoded.
TEST(ChunksStore, RecordLayoutRoundTripsEveryFlagCombination) {
    const int all = kChunkHasZ | kChunkHasPrior | kChunkHasTranscriptId | kChunkHasConfidence |
                    kChunkHasCluster;
    for (int flags = 0; flags <= all; ++flags) {
        const ChunkRecordLayout layout = ChunkRecordLayout::from_flags(flags);
        const std::int64_t expected = 8 + 8 + ((flags & kChunkHasZ) ? 8 : 0) + 4 +
            ((flags & kChunkHasPrior) ? 4 : 0) + 8 + 1 + ((flags & kChunkHasTranscriptId) ? 8 : 0) +
            ((flags & kChunkHasConfidence) ? 8 : 0) + ((flags & kChunkHasCluster) ? 4 : 0);
        EXPECT_EQ(layout.bytes, expected) << flags;
        for (const bool core : {true, false}) {
            ChunkStoreRow in;
            in.x = 1.25; in.y = -3.5; in.z = 7.0; in.gene = 42; in.prior = 17;
            in.input_row = (std::int64_t{1} << 40) + 3; in.core = core;
            in.transcript_id = ~std::uint64_t{0} - 5; in.confidence = 0.75; in.cluster = -2;
            std::vector<char> bytes(static_cast<std::size_t>(layout.bytes) + 1, '\x7f');
            layout.encode(in, bytes.data());
            EXPECT_EQ(bytes.back(), '\x7f') << "the encoder wrote past the record, flags " << flags;
            ChunkStoreRow out;
            layout.decode(bytes.data(), out);
            EXPECT_EQ(out.x, in.x);
            EXPECT_EQ(out.y, in.y);
            EXPECT_EQ(out.z, (flags & kChunkHasZ) ? in.z : 0.0);
            EXPECT_EQ(out.gene, in.gene);
            EXPECT_EQ(out.prior, (flags & kChunkHasPrior) ? in.prior : 0);
            EXPECT_EQ(out.input_row, in.input_row);
            EXPECT_EQ(out.core, core);
            EXPECT_EQ(out.transcript_id, (flags & kChunkHasTranscriptId) ? in.transcript_id : 0u);
            EXPECT_EQ(out.confidence, (flags & kChunkHasConfidence) ? in.confidence : 0.0);
            EXPECT_EQ(out.cluster, (flags & kChunkHasCluster) ? in.cluster : 0);
        }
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
    const SectionParams cparams;
    const DensityGrid density = scan_density_grid(path, mol, cparams, &summary, &fine);
    const SectionDetection det = detect_sections(density, &fine, cparams);
    const ChunkGrid grid = chunk_grid_from_detection(density, det);
    ChunkParams params;
    params.molecule_budget = 1;
    params.halo_um = 21.0;
    ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = mol;
    spec.prior = prior;
    spec.sections = det.map;
    spec.min_molecules_per_segment = 0;
    spec.min_molecules_per_cell = 1;
    spec.estimate_scale_from_prior = true;
    spec.need_prior_counts = true;
    const ChunkTableResult info = scan_chunk_tables(spec);
    const ChunkPlan plan = plan_chunks(grid, params, -1.0);
    ASSERT_GE(plan.chunks.size(), 1u);
    const std::string store_dir = dir.file("chunks");
    write_chunk_store(plan, spec, info, store_dir);
    ChunkStore store(store_dir);
    const MoleculeData all = load_molecules(path, mol, prior);
    ASSERT_GT(all.n_molecules(), 0);
    for (const auto& c : store.meta().chunks) {
        const MoleculeData chunk = store.load_chunk(c.id);
        expect_same_molecules(chunk, restrict_by_rows(all, chunk.input_row));
    }
}

// The free-space check of the chunk store: the full scratch estimate (the same
// number the dry run prints), the error when the directory is too small, the
// expected-count layer and the estimate's floor of store + 100 B/row.
TEST(ChunksStore, ScratchEstimateCoversTheWholeRun) {
    TempDir dir;
    const ChunkPlan plan = plan_from_table(dir, "estimate.csv", synthetic_table(true, true));
    std::int64_t rows = 0;
    for (const auto& c : plan.chunks) rows += c.core_molecules + c.halo_molecules;
    ASSERT_GT(rows, 0);
    const std::int64_t record = 41;
    const std::int64_t full = estimated_scratch_bytes(plan, record, false);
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
    for (const char* name : {"chunk-1.mol", "chunk-9.mol", "chunks.fingerprint"}) {
        std::ofstream(base / name, std::ios::binary) << "stale";
    }
    std::ofstream(base / "chunk-1.nbr", std::ios::binary) << "fit scratch";
    std::ofstream(base / "notes.txt") << "not the store";
    ASSERT_FALSE(std::filesystem::exists(base / "chunks.json"));
    remove_scratch_files(store, kScratchStore);
    for (const char* name : {"chunk-1.mol", "chunk-9.mol", "chunks.fingerprint"}) {
        EXPECT_FALSE(std::filesystem::exists(base / name)) << name;
    }
    // The fit scratch and a foreign file are not the store's.
    EXPECT_TRUE(std::filesystem::exists(base / "chunk-1.nbr"));
    EXPECT_TRUE(std::filesystem::exists(base / "notes.txt"));
    // A directory that does not exist is not an error.
    EXPECT_NO_THROW(remove_scratch_files(dir.file("missing"), kScratchStore));
}

// STORE-1 / STORE-30: the scale the chunk tables estimate from a prior column is
// the shared centroid scale estimator on the loaded molecules, also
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
    const SectionParams cparams;
    const DensityGrid density = scan_density_grid(path, mol, cparams, &summary, &fine);
    const SectionDetection det = detect_sections(density, &fine, cparams);
    ASSERT_EQ(det.map.n_sections, 1);
    ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = mol;
    spec.prior = prior;
    spec.sections = det.map;
    spec.min_molecules_per_segment = prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = 20;
    spec.estimate_scale_from_prior = true;
    spec.need_prior_counts = true;
    const ChunkTableResult info = scan_chunk_tables(spec);
    ASSERT_EQ(info.sections.size(), 1u);
    const MoleculeData all = load_molecules(path, mol, prior);
    const auto [scale, scale_std] = baysor_test::direct_scale_from_assignment(all, all.prior_segmentation, 20);
    EXPECT_NEAR(info.sections[0].scale, scale, 1e-9)
        << (parquet ? "parquet" : "csv") << ", min_molecules_per_gene " << min_molecules_per_gene;
    EXPECT_NEAR(info.sections[0].scale_std, scale_std, 1e-9);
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
    g.section = {1, 1, 1};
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
TEST(ChunksPlanner, PostHaloSplitMakesEveryChunkFitTheMemoryLimit) {
    const GridFixture f = read_fixture("atera_breast.bin");
    const ChunkGrid grid = grid_of(f);
    const std::int64_t budget = 16'000'000;
    const std::int64_t row_budget = 16'000'000;
    ChunkParams params;
    params.molecule_budget = budget;
    params.target_molecules = static_cast<std::int64_t>(std::llround(0.85 * budget));
    params.row_budget = row_budget;
    params.halo_um = 21.0;
    const ChunkPlan plan = plan_chunks(grid, params, -1.0);
    ASSERT_FALSE(plan.chunks.empty());
    ASSERT_GT(plan.split_chunks, 0);
    EXPECT_GT(plan.split_rounds, 0);
    std::int64_t sum = 0;
    for (const auto& c : plan.chunks) {
        sum += c.core_molecules;
        EXPECT_LE(c.core_molecules + c.halo_molecules, row_budget)
            << "chunk " << c.id;
        EXPECT_LE(static_cast<double>(test_peak_bytes(c.core_molecules + c.halo_molecules)),
                  static_cast<double>(test_peak_bytes(row_budget)));
    }
    std::int64_t mass = 0;
    for (std::int32_t m : f.mass) mass += m;
    EXPECT_EQ(sum, mass);
    EXPECT_TRUE(plan.notes.size() > 0);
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
                  std::max<std::int64_t>(0, limit - kChunkEmResidencyReserve -
                                             chunk_em_retained_bytes(total_rows) - loop.streamed_bytes));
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
        chunk_em_residency_plan(plan, 0, n_clusters,
                                kChunkEmResidencyReserve + chunk_em_retained_bytes(total_rows));
    EXPECT_EQ(tiny.mrf.resident_chunks, 0);
    EXPECT_FALSE(tiny.mrf.probabilities_in_memory);
    EXPECT_TRUE(format_chunk_em_residency(plan, n_clusters, 0).empty());
    // A dataset of two pieces prints one plan per piece: the pieces are fitted
    // one at a time, each with its own budget.
    ChunkPlan two_sections = plan;
    two_sections.chunks.front().section = 2;
    const std::vector<std::string> split =
        format_chunk_em_residency(two_sections, n_clusters, std::int64_t{64} << 30);
    ASSERT_EQ(split.size(), 5u);
    EXPECT_NE(split[1].find("section 1, MRF fit"), std::string::npos) << split[1];
    EXPECT_NE(split[2].find("section 1, noise fit"), std::string::npos) << split[2];
    EXPECT_NE(split[3].find("section 2, MRF fit"), std::string::npos) << split[3];
    EXPECT_NE(split[4].find("section 2, noise fit"), std::string::npos) << split[4];
    // The pieces' chunks are counted separately.
    EXPECT_EQ(chunk_em_residency_plan(two_sections, 2, n_clusters, std::int64_t{64} << 30)
                  .mrf.chunk_resident.size(), 1u);
    EXPECT_EQ(chunk_em_residency_plan(two_sections, 1, n_clusters, std::int64_t{64} << 30)
                  .mrf.chunk_resident.size(), plan.chunks.size() - 1);
}

// P7: the active-label count used by the single-piece and the per-piece prior
// checks counts index 0 as a label, ignores labels below min_molecules_per_segment,
// and the coverage check fires strictly below 1 %.
TEST(ChunkPriorChecks, ActiveCountAtTheOnePercentBoundary) {
    // 10 labelled molecules of 1,000 = exactly 1 %: the check passes; the label
    // at index 0 counts even when its count is the one that makes 1 %.
    const PriorFigures at_boundary = count_active_prior_labels({10, 4}, 5, 1000);
    EXPECT_EQ(at_boundary.labelled, 10);
    EXPECT_EQ(at_boundary.segments, 1);
    EXPECT_EQ(at_boundary.total, 1000);
    EXPECT_FALSE(check_prior_coverage(at_boundary, 5.0, false));
    // 9 of 1,000 is below 1 %: the same figures stop the run.
    const PriorFigures below = count_active_prior_labels({9, 4}, 5, 1000);
    EXPECT_EQ(below.labelled, 9);
    EXPECT_THROW(check_prior_coverage(below, 5.0, false), InputValidationError);
    EXPECT_TRUE(check_prior_coverage(below, 5.0, /*ignore_input_errors=*/true));
}

} // namespace
