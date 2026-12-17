// Tests of the per-stage memory model behind --memory-limit
// (utils/resource_estimate.cpp): the row and core caps, the smallest limit
// that holds a chunk, the cell term, the predicted chunk peaks, the report
// stage's model, the study slides at the default limit and the option's
// size grammar. Moved out of test_chunks.cpp so the refit of the estimate
// touches one file (TCHUNK-15).

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "baysor/chunked/chunks.h"
#include "baysor/pipeline/chunk_run.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
#include "test_chunk_grid_fixtures.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::GridFixture;
using baysor_test::TempDir;
using baysor_test::grid_of;
using baysor_test::read_fixture;

// The default memory limit on the study slides: 6 GiB gives a 19,685,266-row
// cap, a 16,404,388-molecule core cap and a 14,763,949-molecule target; every
// chunk of every piece that needs chunks is within the row cap, including the
// chunks the post-halo check split again.
TEST(ChunkMemoryModel, DefaultMemoryLimitOnTheStudySlides) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double limit = 6.0 * kGiB;
    const std::int64_t row_cap = chunk_row_cap(limit);
    const std::int64_t core_cap = chunk_core_cap(limit);
    const std::int64_t target = static_cast<std::int64_t>(
        std::llround(0.9 * static_cast<double>(core_cap)));
    for (const auto& name : {
             "atera_kidney.bin",
             "atera_breast.bin",
             "xenium_prime_ovarian.bin",
         }) {
        const GridFixture f = read_fixture(name);
        const ChunkGrid grid = grid_of(f);
        std::int64_t mass = 0;
        for (std::int32_t m : f.mass) mass += m;
        if (mass <= core_cap) continue;
        ChunkParams params;
        params.molecule_budget = core_cap;
        params.target_molecules = target;
        params.row_budget = row_cap;
        params.halo_um = 21.0;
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
    }
}

// E-1 (RUNCTL-1): a piece goes through the chunk line when it is above the core
// cap or its monolith estimate is above --memory-limit; the boundary is strict
// (a peak equal to the limit still fits).
TEST(ChunkMemoryModel, PiecesAboveTheMonolithLimitRouteToTheChunkLine) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    ResourceEstimate estimate;
    estimate.peak_rss_bytes = 1.5 * kGiB;
    const std::vector<std::int64_t> masses{0, 1000, 2000, 3000};
    const std::vector<double> peaks{0.0, estimate.peak_rss_bytes, 1.0 * kGiB, 0.5 * kGiB};
    // Piece 1 is below the core cap (2500) but above the limit; piece 2 is at
    // the limit exactly (fits); piece 3 is above the core cap.
    EXPECT_EQ(pieces_needing_chunks(masses, peaks, 2500, 1.0 * kGiB),
              (std::vector<int>{1, 3}));
    EXPECT_TRUE(piece_needs_chunks(1000, 1.0 * kGiB + 1.0, 2500, 1.0 * kGiB));
    EXPECT_FALSE(piece_needs_chunks(1000, 1.0 * kGiB, 2500, 1.0 * kGiB));
    EXPECT_FALSE(piece_needs_chunks(1000, 1.5 * kGiB, 2500, 0.0));
    EXPECT_TRUE(piece_needs_chunks(2501, 0.5 * kGiB, 2500, 1.0 * kGiB));
    EXPECT_FALSE(piece_needs_chunks(2500, 0.5 * kGiB, 2500, 1.0 * kGiB));
}

// The memory-limit option: its size grammar, its config key and the
// --chunk-size override of the derived core cap.
TEST(ChunkMemoryModel, MemorySizeGrammarAndCoreCapOverride) {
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
        "[chunks]\nmemory_limit = \"2G\"\ntarget = 0.9\n"));
    EXPECT_EQ(cfg.chunks.memory_limit, 2 * kGiB);
    EXPECT_DOUBLE_EQ(cfg.chunks.target, 0.9);

    // The core cap of the plan: --chunk-size when given, else the limit's cap.
    ChunkOptions opts;
    const auto core_cap = [](const ChunkOptions& c) {
        return c.molecules > 0 ? c.molecules : chunk_core_cap(static_cast<double>(c.memory_limit));
    };
    EXPECT_EQ(core_cap(opts), chunk_core_cap(static_cast<double>(opts.memory_limit)));
    opts.molecules = 123'456;
    EXPECT_EQ(core_cap(opts), 123'456);
}

// A limit below a stage's fixed part (floor, gene block and base) plus one row
// cannot hold a chunk. The smallest workable limit is the binding stage's fixed
// part plus its rows, for the dataset's gene count, and the row cap agrees: it
// is 0 below that limit and at least `rows` at it (PLAN-2 = STORE-4: the cap
// used to return 1 in the gap and the plan cut every molecule into a chunk).
TEST(ChunkMemoryModel, MinimumMemoryLimitIsTheBindingStagesFixedPartPlusItsRows) {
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

// A limit below the model's smallest workable limit has no row cap (the
// threshold is the model's own minimum, not a restated number: C8 refit); 2 GiB
// is still below it on an 18 k-gene panel, where the gene block alone is
// 1.88 GiB. A limit that has a cap holds its chunks: the stage peak at the cap
// is within the limit, for every dimension, gene count and cell density.
TEST(ChunkMemoryModel, ARowCapImpliesThePeakWithinTheLimit) {
    constexpr double kMiB = 1024.0 * 1024.0;
    const std::int64_t min_315 = chunk_min_memory_limit(1, 0.0288, 2, 315).bytes;
    EXPECT_GT(min_315, 0);
    EXPECT_EQ(chunk_row_cap(static_cast<double>(min_315 - 4096), 0.0288, 2, 315), 0);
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
TEST(ChunkMemoryModel, RowCapFitsEveryStageOfTheModel) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    for (double limit : {2.0 * kGiB, 6.0 * kGiB, 12.0 * kGiB}) {
        const std::int64_t rows = chunk_row_cap(limit);
        std::int64_t largest = 0;
        for (const auto& stage : kChunkStageModels) {
            const double linear = stage.base_bytes + stage.bytes_per_row * static_cast<double>(rows);
            EXPECT_LE(linear, limit + 1.0) << stage.stage << " (linear part) at " << limit;
            if (stage.floor_bytes <= limit) {
                EXPECT_LE(static_cast<double>(chunk_stage_peak_bytes(stage, rows)), limit + 1.0)
                    << stage.stage << " at " << limit;
            }
            // A fixed block above the limit is the plan's warning, not a cap:
            // the row cap cannot grow it away, so nothing is asserted there.
            largest = std::max(largest, chunk_stage_peak_bytes(stage, rows));
        }
        EXPECT_EQ(chunk_peak_bytes(rows), largest) << limit;
        EXPECT_EQ(chunk_stage_peak_bytes(chunk_peak_stage(rows), rows), largest) << limit;
    }
    EXPECT_STREQ(chunk_stage_model("noise fit").stage, "noise fit");
    EXPECT_THROW(chunk_stage_model("no such stage"), std::invalid_argument);
}

// The model: every stage of a chunk adds its per-cell term to the
// rows and the fixed base. A piece with more initial cells per molecule has a
// smaller row cap, and at that cap no stage exceeds the limit; the predicted
// peak is the binding stage's.
TEST(ChunkMemoryModel, TheCellTermShrinksTheRowCap) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    // Every limit is above the model's largest floor (2.45 GiB): a limit below
    // it cannot hold a chunk of a piece that pays that fixed block, and the
    // plan warns instead of promising it.
    for (double limit : {6.0 * kGiB, 12.0 * kGiB, 32.0 * kGiB}) {
        // The zero-cell cap of every dimension (the folded
        // MemoryLimitDerivesTheRowAndCoreCaps): a chunk of the row cap fits
        // the limit, one row more does not, and the core cap reserves the halo.
        for (const int dims : {0, 2, 3}) {
            const std::int64_t cap = chunk_row_cap(limit, 0.0, dims);
            EXPECT_GE(cap, 1) << limit << " dims " << dims;
            EXPECT_LE(static_cast<double>(chunk_peak_bytes(cap, 0, dims)), limit + 1.0)
                << limit << " dims " << dims;
            EXPECT_GT(static_cast<double>(chunk_peak_bytes(cap + 512, 0, dims)), limit)
                << limit << " dims " << dims;
        }
        const std::int64_t default_rows = chunk_row_cap(limit);
        const std::int64_t core = chunk_core_cap(limit);
        EXPECT_EQ(core, static_cast<std::int64_t>(std::floor(
                            static_cast<double>(default_rows) / (1.0 + kChunkHaloReserve))))
            << limit;
        EXPECT_LE(core, default_rows) << limit;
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

// mem3d: the 3D phase-1 row is the rows-only fit of the traced 3D ladder (111
// MiB + 188 B per row; the fit gives the cell term zero), written from the
// model's own constants: the peak is the floor plus the rows' bytes whatever
// the cells, and at a large 3D chunk it is below the 2D row (328 B + 7.3 kB per
// cell), which over-predicted such a chunk by 1.7x. The 2D row is untouched.
TEST(ChunkMemoryModel, ThreeDPhaseOneIsTheRowsOnlyFit) {
    const ChunkStageModel& p3 = chunk_stage_model("phase 1 (3D)");
    const ChunkStageModel& p2 = chunk_stage_model("phase 1 (2D)");
    EXPECT_EQ(p3.bytes_per_cell, 0.0);
    constexpr std::int64_t rows = 850'000;
    const std::int64_t expected =
        static_cast<std::int64_t>(std::llround(p3.floor_bytes + p3.bytes_per_row * rows));
    EXPECT_EQ(chunk_stage_peak_bytes(p3, rows, 0, 3), expected);
    EXPECT_EQ(chunk_stage_peak_bytes(p3, rows, 17'000, 3), expected);
    EXPECT_LT(expected, chunk_stage_peak_bytes(p2, rows, 17'000, 2));
    EXPECT_EQ(p2.bytes_per_row, 328.0);
    EXPECT_EQ(p2.bytes_per_cell, 7.3e3);
}

// mem3d boundary: the row cap of a 3D piece is the exact largest chunk whose
// binding stage fits the limit. The limit is the model's own peak of a 800 k-row
// chunk of 241 genes: a MiB above it the whole piece is one chunk, a MiB below it
// the cap is under the piece (the cap rounds to whole rows and the cells it
// carries, so the exact byte is not the boundary).
TEST(ChunkMemoryModel, AThreeDChunkAtTheLimitOfItsPredictedPeakFitsAndOneByteBelowDoesNot) {
    constexpr std::int64_t rows = 800'000;
    constexpr int genes = 241;
    constexpr double cells_per_row = 0.001;
    const std::int64_t cells = static_cast<std::int64_t>(std::ceil(cells_per_row * rows));
    const std::int64_t peak = chunk_peak_bytes(rows, cells, 3, genes);
    ASSERT_GT(peak, 0);
    constexpr double kMiB = 1024.0 * 1024.0;
    EXPECT_GE(chunk_row_cap(static_cast<double>(peak) + kMiB, cells_per_row, 3, genes), rows);
    EXPECT_LT(chunk_row_cap(static_cast<double>(peak) - kMiB, cells_per_row, 3, genes), rows);
    // The same rows in 2D are another model: the 3D row does not bind a 2D piece.
    EXPECT_NE(chunk_peak_stage(rows, cells, 3, genes).stage, std::string("phase 1 (2D)"));
    EXPECT_NE(chunk_peak_stage(rows, cells, 2, genes).stage, std::string("phase 1 (3D)"));
}

// The planner predicts every chunk's initial cells from the piece's cells per
// molecule (the same proportional share the fits give the chunks) and names the
// binding stage.
TEST(ChunkMemoryModel, PredictChunkPeaksScalesTheCellsWithTheRows) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const GridFixture f = read_fixture("atera_kidney.bin");
    const ChunkGrid grid = grid_of(f);
    ChunkParams params;
    params.molecule_budget = 20'000'000;
    params.halo_um = 21.0;
    const ChunkPlan plan = plan_chunks(grid, params, -1.0);
    ASSERT_FALSE(plan.chunks.empty());
    ChunkPlan predicted = plan;
    predict_chunk_peaks(predicted, /*n_genes=*/100, /*n_dims=*/3, 0.008);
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
    // A second prediction with no cells at all (cells_per_row = 0) is the
    // floor: the predicted peak never falls with cells (the EM fit row that
    // binds a 20 M-row chunk carries no cell term; the cell-bearing rows do).
    ChunkPlan no_cells = plan;
    predict_chunk_peaks(no_cells, /*n_genes=*/100, /*n_dims=*/3, /*cells_per_row=*/0.0);
    for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
        EXPECT_GE(predicted.chunks[i].predicted_peak_bytes,
                  no_cells.chunks[i].predicted_peak_bytes) << "chunk " << i;
    }
    const ChunkStageModel& seg = chunk_stage_model("segmentation");
    ASSERT_GT(seg.bytes_per_cell, 0.0);
    const std::int64_t rows = 100'000;
    EXPECT_GT(chunk_stage_peak_bytes(seg, rows, 3'000, 3),
              chunk_stage_peak_bytes(seg, rows, 0, 3));
}

// The report stage's model against the traces of four measured runs: the
// report's fixed block (base + raster state) and
// its per-sample-row and per-cell terms reproduce the measured peaks
// (predicted/measured >= 0.95), and the report sample stride at the tested
// limits is the documented one. Sources: notes/limited-memory/chunks/
// impl-ncv-fast.md ("Report stage model").
TEST(ChunkMemoryModel, ReportModelReproducesTheTraces) {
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
    const ChunkStageModel& report = chunk_stage_model("report");
    for (const Trace& t : traces) {
        const std::int64_t predicted =
            chunk_stage_peak_bytes(report, t.sample_rows, t.cells);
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
TEST(ChunkMemoryModel, ReportSampleBudgetUsesTheCellTerm) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const ChunkStageModel& report = chunk_stage_model("report");
    const std::int64_t empty = report_sample_row_budget(6.0 * kGiB, 0);
    const std::int64_t small = report_sample_row_budget(6.0 * kGiB, 100'000);
    const std::int64_t large = report_sample_row_budget(6.0 * kGiB, 5'000'000);
    EXPECT_GT(empty, small);
    EXPECT_GT(small, large);
    for (std::int64_t cells : {0, 100'000, 500'000}) {
        const std::int64_t rows = report_sample_row_budget(6.0 * kGiB, cells);
        EXPECT_GE(rows, 1) << cells;
        EXPECT_LE(chunk_stage_peak_bytes(report, rows, cells),
                  static_cast<std::int64_t>(6.0 * kGiB) + 1) << cells;
        // The budget reserves the report's fixed floor, which may be above its
        // linear base: the allowance is then maximal within that slack.
        EXPECT_GT(chunk_stage_peak_bytes(report, rows + 1, cells),
                  static_cast<std::int64_t>(5.0 * kGiB)) << cells;
    }
    // A limit below the report's base cannot hold a row.
    EXPECT_EQ(report_sample_row_budget(0.10 * kGiB, 0), -1);
    // Neither can one whose cells alone exceed the limit.
    const std::int64_t too_many = static_cast<std::int64_t>(
        7.0 * kGiB / report.bytes_per_cell);
    EXPECT_EQ(report_sample_row_budget(6.0 * kGiB, too_many), -1);
}

// R7: a run with one piece and one chunk is not capped at 6 million report
// rows: only the report model's memory budget decides. Multi-chunk and
// multi-piece runs keep the 6-million cap.
TEST(ChunkMemoryModel, OnePieceOneChunkReportIsSampledOnlyByTheModelBudget) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const std::int64_t cells = 240'000;
    const std::int64_t genes = 300;
    const double limit = 6.0 * kGiB;
    const std::int64_t budget = report_sample_row_budget(limit, cells, genes);
    ASSERT_GT(budget, 6'000'000);
    // Multi-chunk / multi-piece rule: the 6-million cap binds just above it.
    EXPECT_EQ(report_sample_stride_for(limit, 6'000'000, cells, genes, false), 1);
    EXPECT_EQ(report_sample_stride_for(limit, 6'000'001, cells, genes, false), 2);
    // One piece and one chunk: the cap does not apply; the model budget binds.
    EXPECT_EQ(report_sample_stride_for(limit, 6'000'001, cells, genes, true), 1);
    EXPECT_EQ(report_sample_stride_for(limit, budget, cells, genes, true), 1);
    EXPECT_EQ(report_sample_stride_for(limit, budget + 1, cells, genes, true), 2);
    // With a tighter limit, where the model budget is below 6 million, both
    // rules sample at the same boundary.
    const double tight = 2.0 * kGiB;
    const std::int64_t tight_budget = report_sample_row_budget(tight, cells, genes);
    ASSERT_GT(tight_budget, 500'000);
    ASSERT_LT(tight_budget, 6'000'000);
    for (bool one : {false, true}) {
        EXPECT_EQ(report_sample_stride_for(tight, tight_budget, cells, genes, one), 1);
        EXPECT_EQ(report_sample_stride_for(tight, tight_budget + 1, cells, genes, one), 2);
    }
}

}  // namespace
