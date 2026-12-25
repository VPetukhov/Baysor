// Tests of the per-stage memory model behind --memory-limit
// (utils/resource_estimate.cpp): the row and core caps, the smallest limit
// that holds a chunk, the cell term, the predicted chunk peaks, the report
// stage's model, the study slides at the default limit and the option's
// size grammar.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "baysor/chunked/chunks.h"
#include "baysor/processing/models/molecule_index.h"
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

// The per-chunk binding stage of the production model for a given dimension.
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

// The default memory limit on the study slides: 6 GiB gives a 19,685,266-row
// cap, a 16,404,388-molecule core cap and a 14,763,949-molecule target; every
// chunk of every section that needs chunks is within the row cap, including the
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
            EXPECT_LE(test_peak_bytes(c.core_molecules + c.halo_molecules),
                      static_cast<std::int64_t>(std::llround(limit))) << name;
        }
        EXPECT_EQ(sum, mass) << name;
    }
}

// OD-1/OD-9: a chunk's molecule-ID width follows its rows. Up to 2^31 - 1 rows
// its ID arrays are 32-bit; one row more and every row of the chunk holds them
// at 64 bits, so the prediction jumps by exactly the stage's wide bytes on all
// its rows. The polygon partition does the same at its own limit
// (kMaxNarrowPartitionMolecules). The size rule alone charges the wide rows:
// forcing the width (BAYSOR_FORCE_WIDE_INDICES) changes no prediction.
TEST(ChunkMemoryModel, WideChunksChargeTheirIdArraysAtTheWidthLimits) {
    constexpr std::int64_t kNarrow = kMaxNarrowMolecules;
    constexpr std::int64_t kPartition = kMaxNarrowPartitionMolecules;
    ASSERT_EQ(kNarrow, std::int64_t{2147483647});
    ASSERT_EQ(kPartition, std::int64_t{2147483647} / 12);
    // The difference of two predictions, at most one byte off for the rounding
    // of each.
    auto expect_step = [](std::int64_t lo, std::int64_t hi, double expected,
                          const std::string& what) {
        EXPECT_NEAR(static_cast<double>(hi - lo), expected, 1.0) << what;
    };
    int wide_id_stages = 0, wide_partition_stages = 0;
    for (const auto& stage : kChunkStageModels) {
        const int dims = stage.dims;
        auto peak = [&](std::int64_t rows) {
            return chunk_stage_peak_bytes(stage, rows, 0, dims, 300);
        };
        const double row = stage.bytes_per_row;
        const double id = stage.wide_id_bytes_per_row;
        const double part = stage.wide_partition_bytes_per_row;
        wide_id_stages += id > 0.0;
        wide_partition_stages += part > 0.0;
        const std::string name = stage.stage;
        // 2^31 - 2 -> 2^31 - 1: one narrow row (the partition is wide already).
        expect_step(peak(kNarrow - 1), peak(kNarrow), row + part, name + " narrow row");
        // 2^31 - 1 -> 2^31: one row more and every row of the chunk wide.
        expect_step(peak(kNarrow), peak(kNarrow + 1),
                    row + part + id * static_cast<double>(kNarrow + 1), name + " wide jump");
        // The partition limit - 1 -> limit -> limit + 1.
        expect_step(peak(kPartition - 1), peak(kPartition), row, name + " partition row");
        expect_step(peak(kPartition), peak(kPartition + 1),
                    row + part * static_cast<double>(kPartition + 1), name + " partition jump");
        EXPECT_EQ(chunk_stage_wide_row_bytes(stage, kNarrow), part) << name;
        EXPECT_EQ(chunk_stage_wide_row_bytes(stage, kNarrow + 1), part + id) << name;
        // Forcing the width changes no prediction.
        const std::int64_t small = peak(1000), at_limit = peak(kNarrow);
        baysor_test::ScopedEnv forced("BAYSOR_FORCE_WIDE_INDICES", "1");
        EXPECT_EQ(peak(1000), small) << name;
        EXPECT_EQ(peak(kNarrow), at_limit) << name;
    }
    // Every per-chunk stage holds molecule-ID arrays at its peak, except the
    // finalisation, whose peak is the polygon partition (the cells' molecule
    // lists are released before it).
    EXPECT_EQ(wide_id_stages, static_cast<int>(kChunkStageModels.size()) - 2);
    EXPECT_EQ(wide_partition_stages, 2);
    EXPECT_GT(chunk_stage_model("finalisation (2D)").wide_partition_bytes_per_row, 0.0);
    EXPECT_GT(chunk_stage_model("finalisation (3D)").wide_partition_bytes_per_row, 0.0);
    // A section-wide stage charges its largest chunk's width.
    const ChunkStageModel& mrf = chunk_stage_model("MRF fit");
    ASSERT_GT(mrf.wide_id_bytes_per_row, 0.0);
    const std::int64_t section_rows = std::int64_t{5'000'000'000};
    const std::int64_t narrow = chunk_stage_peak_bytes(mrf, section_rows, 0, 2, 300, kNarrow);
    const std::int64_t wide = chunk_stage_peak_bytes(mrf, section_rows, 0, 2, 300, kNarrow + 1);
    expect_step(narrow, wide,
                mrf.bytes_per_chunk_row +
                    mrf.wide_id_bytes_per_row * static_cast<double>(kNarrow + 1),
                "MRF fit");
}

// The row cap stops at neither width limit; it is the largest chunk whose
// predicted peak (wide rows included) fits. Just above the partition limit's
// narrow peak the finalisation's jump binds and the cap is exactly that limit;
// at 2^31 - 1 rows the binding 2D finalisation has no ID jump (its wide cost is
// the partition's, paid above its own limit), so the cap goes past 2^31 - 1.
TEST(ChunkMemoryModel, RowCapCrossesTheWidthLimitsOnlyWhenTheWideRowsFit) {
    constexpr std::int64_t kNarrow = kMaxNarrowMolecules;
    constexpr std::int64_t kPartition = kMaxNarrowPartitionMolecules;
    ChunkModelInputs inputs;
    inputs.n_genes = 300;
    inputs.dims = 2;
    auto largest_peak = [&](std::int64_t rows) {
        std::int64_t best = 0;
        for (const auto& stage : kChunkStageModels) {
            if (stage.dims != 0 && stage.dims != 2) continue;
            if (!chunk_stage_gate_open(stage, inputs, false, false)) continue;
            best = std::max(best, chunk_stage_peak_bytes(stage, rows, 0, 2, 300));
        }
        return best;
    };
    for (const std::int64_t width_limit : {kPartition, kNarrow}) {
        SCOPED_TRACE(width_limit);
        // Room for a few more narrow rows than the limit.
        const double just_above = static_cast<double>(largest_peak(width_limit)) + 4000.0;
        const std::int64_t cap = chunk_row_cap(just_above, 0.0, 2, 300, &inputs);
        EXPECT_LE(static_cast<double>(largest_peak(cap)), just_above);
        EXPECT_GT(static_cast<double>(largest_peak(cap + 1)), just_above);
        if (width_limit == kPartition) {
            EXPECT_GT(static_cast<double>(largest_peak(width_limit + 1)), just_above);
            EXPECT_EQ(cap, width_limit);
        } else {
            EXPECT_GT(cap, width_limit);
        }
        // Room for many wide rows: the cap is above the limit and its peak fits.
        const double roomy = static_cast<double>(largest_peak(width_limit + 1000));
        const std::int64_t roomy_cap = chunk_row_cap(roomy, 0.0, 2, 300, &inputs);
        EXPECT_GE(roomy_cap, width_limit + 1000);
        EXPECT_LE(static_cast<double>(largest_peak(roomy_cap)), roomy);
    }
}

// A 2 TB server segments a whole slide of 3 x 10^9 molecules as one chunk:
// no rule caps a chunk at 2^31 - 1 rows or at the polygon partition limit, and
// the plan's prediction (which charges the chunk's 64-bit IDs) is within the
// limit.
TEST(ChunkMemoryModel, TwoTerabytesHoldThreeBillionMoleculesInOneChunk) {
    const double limit = 2.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0;
    constexpr std::int64_t nx = 1000, ny = 1000, per_bin = 3000;
    ChunkGrid g;
    g.bin_um = 16;
    g.nx = nx;
    g.ny = ny;
    g.mass.assign(static_cast<std::size_t>(nx * ny), per_bin);
    g.signal.assign(static_cast<std::size_t>(nx * ny), per_bin / 2);
    g.section.assign(static_cast<std::size_t>(nx * ny), 1);
    const std::int64_t molecules = nx * ny * per_bin;
    ASSERT_EQ(molecules, std::int64_t{3'000'000'000});
    ChunkModelInputs inputs;
    inputs.n_genes = 300;
    inputs.dims = 2;
    const double cells_per_row = 0.02;
    const std::int64_t row_cap = chunk_row_cap(limit, cells_per_row, 2, 300, &inputs);
    const std::int64_t core_cap = chunk_core_cap(limit, cells_per_row, 2, 300, &inputs);
    EXPECT_GT(row_cap, molecules);
    EXPECT_GE(core_cap, molecules);
    ChunkParams params;
    params.molecule_budget = core_cap;
    params.target_molecules = core_cap;
    params.row_budget = row_cap;
    params.halo_um = 21.0;
    params.chunk_every_section = true;
    ChunkPlan plan = plan_chunks(g, params, -1.0);
    ASSERT_EQ(plan.chunks.size(), 1u);
    const ChunkInfo& chunk = plan.chunks.front();
    EXPECT_EQ(chunk.core_molecules, molecules);
    const ChunkPlanPrediction pred =
        predict_chunk_peaks(plan, inputs, cells_per_row, static_cast<std::int64_t>(limit));
    EXPECT_LE(static_cast<double>(pred.whole.bytes), limit);
    // The chunk is charged at its 64-bit width: its peak exceeds the same
    // stage's narrow terms by the stage's wide bytes on every row.
    const ChunkStageModel& binding = chunk_stage_model(plan.chunks.front().predicted_binding_stage);
    const std::int64_t rows = chunk.core_molecules + chunk.halo_molecules;
    ChunkStageModel narrow = binding;
    narrow.wide_id_bytes_per_row = 0.0;
    narrow.wide_partition_bytes_per_row = 0.0;
    EXPECT_NEAR(static_cast<double>(plan.chunks.front().predicted_peak_bytes -
                                    chunk_stage_peak_bytes(narrow, rows,
                                                           plan.chunks.front().predicted_cells_init,
                                                           2, 300)),
                (binding.wide_id_bytes_per_row + binding.wide_partition_bytes_per_row) *
                    static_cast<double>(rows),
                1.0);
    // The scratch estimate holds a wide chunk's 64-bit .nbr ids: one chunk of
    // 2^31 rows against two narrow chunks of the same rows differs by 4 B per
    // row and 8 B per edge, less the second chunk's cell and header allowance.
    const std::int64_t r = kMaxNarrowMolecules + 1;
    ChunkPlan one, two;
    one.chunks.resize(1);
    one.chunks[0].core_molecules = r;
    two.chunks.resize(2);
    two.chunks[0].core_molecules = r / 2;
    two.chunks[1].core_molecules = r / 2;
    const std::int64_t edges =
        static_cast<std::int64_t>(static_cast<double>(r) * kScratchEdgesPerRow + 0.5);
    EXPECT_EQ(estimated_scratch_bytes(one, 32, true) - estimated_scratch_bytes(two, 32, true),
              4 * r + 8 * edges - (4 + 2304) - 4096);
}

// E3 boundary: a one-chunk section's prediction is one model's peak (its
// per-chunk stages and the once-per-section stages); the early warning is on
// each side of --memory-limit and of the host's available memory.
TEST(ChunkMemoryModel, OneChunkPredictionAtTheLimitWarnsOnEachSide) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    ChunkPlan plan;
    ChunkInfo chunk;
    chunk.id = 1;
    chunk.section = 1;
    chunk.core_molecules = 100'000;
    chunk.halo_molecules = 0;
    plan.chunks.push_back(chunk);
    ChunkModelInputs inputs;
    inputs.n_genes = 300;
    inputs.dims = 2;
    inputs.plot = true;
    const ChunkPlanPrediction pred =
        predict_chunk_peaks(plan, inputs, 0.03, static_cast<std::int64_t>(6 * kGiB));
    ASSERT_GT(pred.whole.bytes, 0);
    ASSERT_NE(pred.section(1), nullptr);
    EXPECT_EQ(pred.section(1)->bytes, pred.whole.bytes);   // one section, one chunk
    EXPECT_GE(pred.whole.bytes, plan.chunks.front().predicted_peak_bytes);
    EXPECT_FALSE(pred.whole.stage.empty());

    RunOptions opts;
    MemoryBudget budget;
    budget.known = true;
    budget.available_bytes = 2.0 * static_cast<double>(pred.whole.bytes);
    opts.chunks.memory_limit = pred.whole.bytes;
    EXPECT_TRUE(chunk_plan_warnings(plan, opts, pred, budget).empty());
    // One byte below the limit: the plan warns that the run exceeds the limit.
    opts.chunks.memory_limit = pred.whole.bytes - 1;
    auto w = chunk_plan_warnings(plan, opts, pred, budget);
    ASSERT_EQ(w.size(), 1u);
    EXPECT_NE(w[0].find("above the memory limit"), std::string::npos) << w[0];
    // One byte above the limit but above the host's memory: warns against the host.
    opts.chunks.memory_limit = pred.whole.bytes + 1;
    budget.available_bytes = static_cast<double>(pred.whole.bytes) - 1.0;
    w = chunk_plan_warnings(plan, opts, pred, budget);
    ASSERT_EQ(w.size(), 2u);   // the limit is above the host too
    EXPECT_NE(w[0].find("limit"), std::string::npos) << w[0];
    EXPECT_NE(w[1].find("against"), std::string::npos) << w[1];
    // At the exact boundary (peak = limit = available) there is no warning.
    opts.chunks.memory_limit = pred.whole.bytes;
    budget.available_bytes = static_cast<double>(pred.whole.bytes);
    EXPECT_TRUE(chunk_plan_warnings(plan, opts, pred, budget).empty());
}

// The memory-limit option: its size grammar, its config key and the
// [chunks] molecules override of the derived core cap.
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
        "[chunks]\nmemory_limit = \"2G\"\n"));
    EXPECT_EQ(cfg.chunks.memory_limit, 2 * kGiB);
    // The [chunks] molecules override of the derived core cap is exercised
    // end to end by every ChunkCli test whose config sets molecules and
    // asserts n_chunks >= 2 (TESTA3-7: the lambda restated the production
    // ternary and never reached it).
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
    const ChunkModelInputs defaults;
    for (const auto& stage : kChunkStageModels) {
        if (!chunk_stage_gate_open(stage, defaults, false, false)) continue;
        const double need = chunk_stage_fixed_bytes(stage) + stage.bytes_per_row;
        EXPECT_LE(need, static_cast<double>(minimum.bytes) + 1.0) << stage.stage;
    }
    EXPECT_GT(chunk_min_memory_limit(2).bytes, minimum.bytes);
    // The per-chunk rows are what the row cap charges: the gene panel of the
    // section's shared fits is not a per-chunk stage.
    EXPECT_EQ(chunk_min_memory_limit(1, 0.0, 0, 18'000).bytes, minimum.bytes);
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

// The minimum workable limit of a section is the larger of the one-row per-chunk
// minimum and the section-wide stages' peaks of a whole-section one-chunk plan (the
// same numbers predict_chunk_peaks gives). For the 130 k Xenium prior crop the
// section-wide NCV fit sets it, above the per-chunk phase-1/seg-write minimum.
TEST(ChunkMemoryModel, SectionMinimumCoversTheSectionWideStages) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    const double cpr = 3752.0 / 130055.0;
    ChunkModelInputs inputs;
    inputs.n_genes = 315;
    inputs.dims = 2;
    inputs.prior = true;
    const ChunkMinMemoryLimit per_chunk =
        chunk_min_memory_limit(1, cpr, 2, 315, &inputs);
    const ChunkMinMemoryLimit section = chunk_min_memory_limit_for_section(
        130055, cpr, 2, 315, 578, inputs);
    ASSERT_NE(section.stage, nullptr);
    EXPECT_GT(section.bytes, per_chunk.bytes);
    EXPECT_STREQ(section.stage->stage, "NCV fit");
    ChunkPlan plan;
    ChunkInfo chunk;
    chunk.id = 1;
    chunk.section = 1;
    chunk.core_molecules = 130055;
    plan.chunks.push_back(chunk);
    plan.prior_stats.cells = 578;
    const ChunkPlanPrediction predicted = predict_chunk_peaks(
        plan, inputs, cpr, static_cast<std::int64_t>(6 * kGiB));
    EXPECT_EQ(section.bytes, predicted.whole.bytes);
    EXPECT_STREQ(section.stage->stage, predicted.whole.stage.c_str());
    if (predicted.whole.bytes > predicted.largest_chunk.bytes) {
        std::int64_t largest_stage = 0;
        for (const auto& stage : predicted.stages)
            largest_stage = std::max(largest_stage, stage.bytes);
        ASSERT_FALSE(predicted.stages.empty());
        EXPECT_EQ(largest_stage, predicted.whole.bytes);
    }
    // The molecule table charges one stream buffer per chunk: 58 chunks add
    // 57 x 3.4 MiB to the one-chunk peak (the 116M trace's binding stage).
    const ChunkStageModel& molecule = chunk_stage_model("molecule table");
    const std::int64_t one = chunk_stage_peak_bytes(
        molecule, 130055, 3752, 2, 315, 130055, true, 0, 1);
    const std::int64_t many = chunk_stage_peak_bytes(
        molecule, 130055, 3752, 2, 315, 130055, true, 0, 58);
    EXPECT_NEAR(static_cast<double>(many - one),
                static_cast<double>(std::llround(3.4 * kMiB)) * 57.0, 64.0);
}

// A limit below the model's smallest workable limit has no row cap (the
// threshold is the model's own minimum, not a restated number); a limit above
// it holds its chunks: the stage peak at the cap is within the limit, for
// every dimension, gene count and cell density.
TEST(ChunkMemoryModel, ARowCapImpliesThePeakWithinTheLimit) {
    constexpr double kMiB = 1024.0 * 1024.0;
    const std::int64_t min_315 = chunk_min_memory_limit(1, 0.0288, 2, 315).bytes;
    EXPECT_GT(min_315, 0);
    EXPECT_EQ(chunk_row_cap(static_cast<double>(min_315 - 4096), 0.0288, 2, 315), 0);
    EXPECT_GT(chunk_row_cap(2048 * kMiB, 0.0288, 2, 18'000), 1000);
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
                    ChunkModelInputs in;
                    in.n_genes = static_cast<int>(genes);
                    in.dims = dims;
                    const ChunkStageModel& binding =
                        chunk_peak_stage_for(cap, cells, in, genes);
                    EXPECT_LE(static_cast<double>(chunk_stage_peak_bytes(
                                  binding, cap, cells, dims, genes, -1, in.prior, 0)),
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
            const double linear = stage.floor_bytes + stage.bytes_per_row * static_cast<double>(rows);
            EXPECT_LE(linear, limit + 1.0) << stage.stage << " (linear part) at " << limit;
            if (stage.floor_bytes <= limit) {
                EXPECT_LE(static_cast<double>(chunk_stage_peak_bytes(stage, rows)), limit + 1.0)
                    << stage.stage << " at " << limit;
            }
            // A fixed block above the limit is the plan's warning, not a cap:
            // the row cap cannot grow it away, so nothing is asserted there.
            largest = std::max(largest, chunk_stage_peak_bytes(stage, rows));
        }
        EXPECT_EQ(test_peak_bytes(rows), largest) << limit;
        EXPECT_EQ(chunk_stage_peak_bytes(test_peak_stage(rows), rows), largest) << limit;
    }
    EXPECT_STREQ(chunk_stage_model("noise fit").stage, "noise fit");
    EXPECT_THROW(chunk_stage_model("no such stage"), std::invalid_argument);
}

// The model: every stage of a chunk adds its per-cell term to the
// rows and the fixed base. A section with more initial cells per molecule has a
// smaller row cap, and at that cap no stage exceeds the limit; the predicted
// peak is the binding stage's.
TEST(ChunkMemoryModel, TheCellTermShrinksTheRowCap) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    // Every limit is above the model's largest floor (2.45 GiB): a limit below
    // it cannot hold a chunk of a section that pays that fixed block, and the
    // plan warns instead of promising it.
    for (double limit : {6.0 * kGiB, 12.0 * kGiB, 32.0 * kGiB}) {
        // The zero-cell cap of every dimension (the folded
        // MemoryLimitDerivesTheRowAndCoreCaps): a chunk of the row cap fits
        // the limit, one row more does not, and the core cap reserves the halo.
        for (const int dims : {0, 2, 3}) {
            const std::int64_t cap = chunk_row_cap(limit, 0.0, dims);
            EXPECT_GE(cap, 1) << limit << " dims " << dims;
            EXPECT_LE(static_cast<double>(test_peak_bytes(cap, 0, dims)), limit + 1.0)
                << limit << " dims " << dims;
            EXPECT_GT(static_cast<double>(test_peak_bytes(cap + 512, 0, dims)), limit)
                << limit << " dims " << dims;
        }
        const std::int64_t default_rows = chunk_row_cap(limit);
        const std::int64_t core = chunk_core_cap(limit);
        EXPECT_EQ(core, static_cast<std::int64_t>(std::floor(
                            static_cast<double>(default_rows) / (1.0 + kChunkHaloReserve))))
            << limit;
        EXPECT_LE(core, default_rows) << limit;
        const std::int64_t no_cells = chunk_row_cap(limit, 0.0, 3);
        const std::int64_t some_cells = chunk_row_cap(limit, 0.02, 3);
        const std::int64_t many_cells = chunk_row_cap(limit, 0.06, 3);
        EXPECT_LT(some_cells, no_cells) << limit;
        EXPECT_LT(many_cells, some_cells) << limit;
        // The 3D finalisation charges at most its cap of cells per row.
        const double cap = chunk_stage_model("finalisation (3D)").cap_cells_per_row;
        ASSERT_GT(cap, 0.06);
        EXPECT_LT(chunk_row_cap(limit, cap, 3), many_cells) << limit;
        EXPECT_EQ(chunk_row_cap(limit, 0.25, 3), chunk_row_cap(limit, cap, 3)) << limit;
        for (double cpr : {0.0, 0.004, 0.01, 0.04, 0.25}) {
            const std::int64_t rows = chunk_row_cap(limit, cpr, 3);
            const std::int64_t cells = static_cast<std::int64_t>(
                std::ceil(cpr * static_cast<double>(rows)));
            ASSERT_GE(rows, 1) << limit;
            EXPECT_LE(static_cast<double>(test_peak_bytes(rows, cells, 3)), limit + 1.0)
                << "limit " << limit << " cells/row " << cpr;
            // The cap is maximal up to the row the rounded cell count costs
            // (the planner rounds `cells_per_row x rows` up).
            EXPECT_GT(static_cast<double>(test_peak_bytes(rows + 512, cells, 3)), limit)
                << "limit " << limit << " cells/row " << cpr;
            const ChunkStageModel& binding = test_peak_stage(rows, cells, 3);
            EXPECT_EQ(test_peak_bytes(rows, cells, 3),
                      chunk_stage_peak_bytes(binding, rows, cells, 3));
            for (const auto& stage : kChunkStageModels) {
                const std::int64_t peak = chunk_stage_peak_bytes(stage, rows, cells, 3);
                if (peak < 0) continue;  // the other dimension's phase-1 row
                EXPECT_LE(peak, test_peak_bytes(rows, cells, 3)) << stage.stage;
            }
        }
    }
    // Both phase-1 rows exist, each with its own slope and its dimension gate.
    EXPECT_EQ(chunk_stage_model("phase 1 (2D)").dims, 2);
    EXPECT_EQ(chunk_stage_model("phase 1 (3D)").dims, 3);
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
    EXPECT_GT(p2.bytes_per_row, 0.0);
    // The cell-bearing per-chunk stages charge cells.
    EXPECT_GT(chunk_stage_model("ncv average").bytes_per_cell, 0.0);
    EXPECT_GT(chunk_stage_model("seg write").bytes_per_cell, 0.0);
}

// mem3d boundary: the row cap of a 3D section is the exact largest chunk whose
// binding stage fits the limit. The limit is the model's own peak of a 800 k-row
// chunk of 241 genes: a MiB above it the whole section is one chunk, a MiB below it
// the cap is under the section (the cap rounds to whole rows and the cells it
// carries, so the exact byte is not the boundary).
TEST(ChunkMemoryModel, AThreeDChunkAtTheLimitOfItsPredictedPeakFitsAndOneByteBelowDoesNot) {
    constexpr std::int64_t rows = 800'000;
    constexpr int genes = 241;
    constexpr double cells_per_row = 0.001;
    const std::int64_t cells = static_cast<std::int64_t>(std::ceil(cells_per_row * rows));
    ChunkModelInputs inputs;
    inputs.n_genes = genes;
    inputs.dims = 3;
    const ChunkStageModel& binding = chunk_peak_stage_for(rows, cells, inputs, genes);
    const std::int64_t peak =
        chunk_stage_peak_bytes(binding, rows, cells, 3, genes, -1, false, 0);
    ASSERT_GT(peak, 0);
    constexpr double kMiB = 1024.0 * 1024.0;
    EXPECT_GE(chunk_row_cap(static_cast<double>(peak) + kMiB, cells_per_row, 3, genes, &inputs),
              rows);
    EXPECT_LT(chunk_row_cap(static_cast<double>(peak) - kMiB, cells_per_row, 3, genes, &inputs),
              rows);
    // The same rows in 2D are another model: the 3D row does not bind a 2D section.
    EXPECT_NE(test_peak_stage(rows, cells, 3, genes).stage, std::string("phase 1 (2D)"));
    EXPECT_NE(test_peak_stage(rows, cells, 2, genes).stage, std::string("phase 1 (3D)"));
}

// The planner predicts every chunk's initial cells from the section's cells per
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
    ChunkModelInputs inputs;
    inputs.n_genes = 100;
    inputs.dims = 3;
    ChunkPlan predicted = plan;
    const ChunkPlanPrediction pred =
        predict_chunk_peaks(predicted, inputs, 0.008, static_cast<std::int64_t>(6 * kGiB));
    for (const auto& c : predicted.chunks) {
        const std::int64_t rows = c.core_molecules + c.halo_molecules;
        EXPECT_EQ(c.predicted_cells_init,
                  static_cast<std::int64_t>(std::ceil(0.008 * static_cast<double>(rows))));
        std::int64_t best = 0;
        const char* best_stage = nullptr;
        for (const auto& stage : kChunkStageModels) {
            if (stage.dims != 0 && stage.dims != 3) continue;
            if (!chunk_stage_gate_open(stage, inputs, false, false)) continue;
            const std::int64_t peak = chunk_stage_peak_bytes(
                stage, rows, c.predicted_cells_init, 3, inputs.n_genes);
            if (best_stage == nullptr || peak > best) { best = peak; best_stage = stage.stage; }
        }
        ASSERT_NE(c.predicted_binding_stage, nullptr);
        EXPECT_STREQ(c.predicted_binding_stage, best_stage);
        EXPECT_EQ(c.predicted_peak_bytes, best);
        EXPECT_LE(static_cast<double>(c.predicted_peak_bytes), 32.0 * kGiB);
    }
    EXPECT_GE(pred.whole.bytes, pred.largest_chunk.bytes);
    // A second prediction with no cells at all (cells_per_row = 0) can only
    // lower the peak of every per-chunk stage that charges cells.
    ChunkPlan no_cells = plan;
    predict_chunk_peaks(no_cells, inputs, /*cells_per_row=*/0.0,
                        static_cast<std::int64_t>(6 * kGiB));
    for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
        EXPECT_GE(predicted.chunks[i].predicted_peak_bytes,
                  no_cells.chunks[i].predicted_peak_bytes) << "chunk " << i;
    }
    const ChunkStageModel& seg = chunk_stage_model("seg write");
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
    // The report stage's traces of the current code: the 130 k Xenium crop
    // --plot and the 2 M full crop --plot (E3 ladder, BAYSOR_CHUNK_MEM_TRACE).
    struct Trace {
        const char* run;
        std::int64_t sample_rows;
        std::int64_t cells;
        std::int64_t measured;
    };
    const Trace traces[] = {
        {"xq-plot", 129'786, 3'748, 191'967'232},       // 183.07 MiB
        {"breast2m-plot", 1'990'535, 61'112, 639'860'736},  // 610.22 MiB
    };
    const ChunkStageModel& report = chunk_stage_model("report");
    for (const Trace& t : traces) {
        const std::int64_t predicted =
            chunk_stage_peak_bytes(report, t.sample_rows, t.cells);
        const double ratio = static_cast<double>(predicted) / static_cast<double>(t.measured);
        EXPECT_GE(ratio, 0.95) << t.run;
        EXPECT_LE(ratio, 1.05) << t.run;
    }
    // The model grows with the sample rows and the section's cells; the report
    // sample stride uses the budget it leaves (the production rule, TESTA3-7:
    // no test-side copy of it).
    EXPECT_EQ(report_sample_stride_for(6.0 * 1024.0 * 1024.0 * 1024.0, 5'000'000,
                                       50'000, /*n_genes=*/0),
              1);
    EXPECT_GT(report_sample_stride_for(1.0 * 1024.0 * 1024.0 * 1024.0, 120'455'555,
                                       1'559'421, /*n_genes=*/0),
              1);
}

// The count-matrix stage row after OUT3-6: the streamed rows are charged per
// largest-chunk row and per cell against four traced runs of the code (the
// 15.4 M ovarian crop and three traced M2 ladder rows).
TEST(ChunkMemoryModel, CountMatrixRowMatchesTheTracedPeaks) {
    struct Trace {
        const char* run;
        std::int64_t rows;
        std::int64_t cells;
        std::int64_t genes;
        std::int64_t measured;
    };
    const Trace traces[] = {
        {"crop15.4M", 15'387'419, 383'985, 5099, 678'604'800},
        {"xq", 129'786, 3'748, 262, 123'559'936},
        {"breast2m", 1'990'535, 61'112, 312, 192'000'000},
        {"sf-4.4M", 4'396'076, 87'920, 351, 271'810'560},
    };
    const ChunkStageModel& count = chunk_stage_model("count matrices");
    EXPECT_GT(count.bytes_per_chunk_row, 0.0);
    for (const Trace& t : traces) {
        const std::int64_t predicted = chunk_stage_peak_bytes(
            count, t.rows, t.cells, 0, t.genes, t.rows);
        const double ratio = static_cast<double>(predicted) / static_cast<double>(t.measured);
        EXPECT_GE(ratio, 0.90) << t.run;
        EXPECT_LE(ratio, 1.15) << t.run;
    }
}

// The report's own budget: the sample-row allowance shrinks with the section's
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

// Whole-slide terms: phase 1's retained prior tables (1 kB per prior label)
// and the cut-section EM residency fields.
TEST(ChunkMemoryModel, WholeSlideTermsChargePriorTablesAndEmResidency) {
    const ChunkStageModel& phase1 = chunk_stage_model("phase 1 (2D)");
    const std::int64_t no_prior =
        chunk_stage_peak_bytes(phase1, 1'000'000, 0, 2, 300, -1, false, 0, 0, 0);
    const std::int64_t with_prior =
        chunk_stage_peak_bytes(phase1, 1'000'000, 0, 2, 300, -1, true, 0, 0, 50'000);
    EXPECT_GE(with_prior - no_prior, 50'000'000);
    const ChunkStageModel& noise = chunk_stage_model("noise fit");
    const ChunkStageModel& mrf = chunk_stage_model("MRF fit");
    EXPECT_GT(noise.em_resident_bytes, 0.0);
    EXPECT_GT(noise.em_working_bytes, 0.0);
    EXPECT_GT(noise.em_all_resident_working, 0.0);
    EXPECT_GT(noise.em_floor_bytes_per_chunk_row, 0.0);
    EXPECT_GT(mrf.em_resident_bytes, 0.0);
    EXPECT_GT(mrf.em_working_bytes, 0.0);
    EXPECT_GT(mrf.em_all_resident_working, 0.0);
    // The streamed EM fits keep the phase-1 retained baseline (3 B per
    // planned core+halo row) out of the cache budget and charge it in the
    // streamed peak; an all-resident fit adds no retained peak term.
    EXPECT_EQ(chunk_em_retained_bytes(0), 0);
    EXPECT_EQ(chunk_em_retained_bytes(1'000'000), 3'000'000);
    // A cut section whose caches fit entirely is predicted with the
    // all-resident working set, not the streamed one.
    ChunkPlan plan;
    for (int i = 0; i < 3; ++i) {
        ChunkInfo c;
        c.id = i + 1;
        c.section = 1;
        c.core_molecules = 50'000;
        plan.chunks.push_back(c);
    }
    ChunkModelInputs inputs;
    inputs.n_genes = 300;
    inputs.dims = 2;
    inputs.ncv_colors = false;
    inputs.mrf_clustering = true;
    inputs.n_clusters = 4;
    const ChunkPlanPrediction roomy =
        predict_chunk_peaks(plan, inputs, 0.03, std::int64_t{6} << 30);
    EXPECT_GT(roomy.whole.bytes, 0);
    EXPECT_FALSE(roomy.whole.stage.empty());
}

// M2: the finalisation of a one-chunk section traces the compact partition
// polygons (the default style since 805c3838), which the old finalisation row
// (fitted on the legacy per-cell hulls) under-predicted by up to 2x. Three
// one-chunk rows of the memory ladder and the HybISS slide's largest section,
// which peak in the finalisation, with their dry-run inputs and the peak RSS
// /usr/bin/time measured
// (notes/code-review/dev-2026-12-20/waveF/report-M2.md), are predicted within
// the ladder's band, and the finalisation binds.
TEST(ChunkMemoryModel, OneChunkFinalisationOfTheCompactPolygonsIsPredictedWithinTheLadderBand) {
    struct Row {
        const char* name;
        int dims;
        int genes;
        std::int64_t molecules;
        double cells_per_row;
        std::int64_t prior_labels;  // 0: no prior
        std::int64_t measured_kb;
        const char* binding;
    };
    const Row rows[] = {
        {"sf-4.4M", 3, 351, 4'396'076, 87'920.0 / 4'396'076.0, 0, 1'957'516, "finalisation (3D)"},
        {"breast2m", 2, 312, 1'990'535, 61'112.0 / 1'990'535.0, 9'783, 714'068,
         "finalisation (2D)"},
        {"prime5k2m", 2, 4'840, 1'998'370, 71'157.0 / 1'998'370.0, 11'009, 843'016,
         "finalisation (2D)"},
        // The largest section of the whole HybISS lung: small, densely packed
        // cells without a prior, the costliest polygons per row of the ladder.
        {"hybiss section 1", 2, 161, 832'679, 0.1, 0, 556'604, "finalisation (2D)"},
    };
    for (const Row& r : rows) {
        ChunkPlan plan;
        ChunkInfo c;
        c.id = 1;
        c.section = 1;
        c.core_molecules = r.molecules;
        plan.chunks.push_back(c);
        ChunkModelInputs inputs;
        inputs.n_genes = r.genes;
        inputs.dims = r.dims;
        inputs.prior = r.prior_labels > 0;
        inputs.prior_labels = r.prior_labels;
        inputs.n_clusters = 4;
        const ChunkPlanPrediction p = predict_chunk_peaks(plan, inputs, r.cells_per_row);
        const double ratio =
            static_cast<double>(p.whole.bytes) / (1024.0 * static_cast<double>(r.measured_kb));
        EXPECT_GE(ratio, 0.90) << r.name << ": " << p.whole.bytes << " B, " << p.whole.stage;
        EXPECT_LE(ratio, 1.25) << r.name << ": " << p.whole.bytes << " B, " << p.whole.stage;
        EXPECT_EQ(p.whole.stage, r.binding) << r.name;
    }
}

// OD-4: the report keeps every molecule when the report model allows, for a
// multi-chunk or multi-section plan too, and samples only when the model's
// budget does not hold all rows. Before, multi-chunk and multi-section plans
// capped the sample at 6 million rows.
TEST(ChunkMemoryModel, ReportSampleFollowsTheModelForMultiChunkAndMultiSectionPlans) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const std::int64_t cells = 240'000;
    const std::int64_t genes = 300;
    const std::int64_t total_rows = 8'000'000;
    const double limit = 6.0 * kGiB;
    const std::int64_t budget = report_sample_row_budget(limit, cells, genes);
    ASSERT_GT(budget, total_rows);
    EXPECT_EQ(report_sample_stride_for(limit, 6'000'001, cells, genes), 1);
    EXPECT_EQ(report_sample_stride_for(limit, budget, cells, genes), 1);
    EXPECT_EQ(report_sample_stride_for(limit, budget + 1, cells, genes), 2);

    auto stage_bytes = [](const ChunkPlanPrediction& p, const char* name) {
        for (const auto& stage : p.stages) {
            if (stage.stage == name) return stage.bytes;
        }
        return std::int64_t{-1};
    };
    const ChunkStageModel& report = chunk_stage_model("report");
    const double cpr = static_cast<double>(cells) / static_cast<double>(total_rows);
    ChunkModelInputs inputs;
    inputs.n_genes = static_cast<int>(genes);
    inputs.dims = 2;
    inputs.plot = true;
    inputs.ncv_colors = false;
    inputs.mrf_clustering = false;
    inputs.n_clusters = 4;

    // Multi-chunk plan, roomy limit: all 8 M rows are charged to the report.
    ChunkPlan multi_chunk;
    for (int i = 0; i < 2; ++i) {
        ChunkInfo c;
        c.id = i + 1;
        c.section = 1;
        c.core_molecules = total_rows / 2;
        multi_chunk.chunks.push_back(c);
    }
    const ChunkPlanPrediction roomy =
        predict_chunk_peaks(multi_chunk, inputs, cpr, static_cast<std::int64_t>(limit));
    const std::int64_t full_report =
        chunk_stage_peak_bytes(report, total_rows, cells, 2, genes);
    EXPECT_EQ(stage_bytes(roomy, "report"), full_report);
    // Not the 6-million-capped sample (two in eight million -> 4 M rows).
    EXPECT_NE(full_report,
              chunk_stage_peak_bytes(report, 4'000'000, cells, 2, genes));

    // Multi-chunk plan, tight limit: the model budget decides, so it samples.
    const double tight = 1.0 * kGiB;
    const std::int64_t tight_budget = report_sample_row_budget(tight, cells, genes);
    ASSERT_GT(tight_budget, 500'000);
    ASSERT_LT(tight_budget, total_rows);
    ChunkPlan tight_plan = multi_chunk;
    const ChunkPlanPrediction sampled =
        predict_chunk_peaks(tight_plan, inputs, cpr, static_cast<std::int64_t>(tight));
    const std::int64_t stride = (total_rows + tight_budget - 1) / tight_budget;
    ASSERT_GT(stride, 1);
    const std::int64_t sampled_rows = (total_rows + stride - 1) / stride;
    EXPECT_EQ(stage_bytes(sampled, "report"),
              chunk_stage_peak_bytes(report, sampled_rows, cells, 2, genes));

    // Multi-section plan with one chunk per section, roomy limit: every row.
    ChunkPlan multi_section;
    for (int i = 0; i < 2; ++i) {
        ChunkInfo c;
        c.id = i + 1;
        c.section = i + 1;
        c.core_molecules = total_rows / 2;
        multi_section.chunks.push_back(c);
    }
    const ChunkPlanPrediction split =
        predict_chunk_peaks(multi_section, inputs, cpr, static_cast<std::int64_t>(limit));
    EXPECT_EQ(stage_bytes(split, "report"), full_report);
}


// The minimum of a large section is not the whole-section one-chunk
// prediction: the per-chunk stages are charged on the smallest chunk the
// planner may make at that limit, never on the section's rows; only the
// section-wide stages are charged on what they hold for the section. For a
// 40 M-row section in 2D and 3D the minimum is therefore far below the
// one-chunk phase-1 prediction and equals the largest section-wide stage
// (here the stitch output's per-cell state).
TEST(ChunkMemoryModel, LargeSectionMinimumIsNotTheOneChunkPrediction) {
    constexpr std::int64_t rows = 40'000'000;
    constexpr double cpr = 0.03;
    constexpr int genes = 315;
    ChunkModelInputs inputs;
    inputs.n_genes = genes;
    for (int dims : {2, 3}) {
        inputs.dims = dims;
        const ChunkMinMemoryLimit per_chunk =
            chunk_min_memory_limit(1, cpr, dims, genes, &inputs);
        const ChunkMinMemoryLimit section =
            chunk_min_memory_limit_for_section(rows, cpr, dims, genes, 0, inputs);
        ASSERT_NE(section.stage, nullptr);
        EXPECT_GT(section.bytes, per_chunk.bytes);
        EXPECT_STREQ(section.stage->stage, "stitch");
        const std::int64_t section_cells =
            static_cast<std::int64_t>(std::ceil(cpr * static_cast<double>(rows)));
        // The stitch output stream holds state per cell, not per section row:
        // its peak is its floor plus the cell term.
        const ChunkStageModel& stitch = chunk_stage_model("stitch");
        const std::int64_t expected = static_cast<std::int64_t>(std::ceil(
            chunk_stage_fixed_bytes(stitch, genes) +
            stitch.bytes_per_cell * static_cast<double>(section_cells)));
        EXPECT_EQ(section.bytes, expected);
        // The whole-section one-chunk plan is far above it (phase 1).
        ChunkPlan one;
        ChunkInfo chunk;
        chunk.id = 1;
        chunk.section = 1;
        chunk.core_molecules = rows;
        one.chunks.push_back(chunk);
        const ChunkPlanPrediction predicted =
            predict_chunk_peaks(one, inputs, cpr, static_cast<std::int64_t>(8) << 30);
        EXPECT_GT(predicted.whole.bytes, section.bytes * 4);
        // The streamed chunk terms in the minimum are charged on the smallest
        // chunk the planner may make at that limit, not on the section's rows:
        // even the streamed fit's section-wide fixed/bounded part fits below
        // the minimum.
        const std::int64_t row_cap =
            chunk_row_cap(static_cast<double>(section.bytes), cpr, dims, genes, &inputs);
        ASSERT_GT(row_cap, 0);
        EXPECT_LT(row_cap, rows);
        const ChunkStageModel& ncv = chunk_stage_model("NCV fit");
        const std::int64_t ncv_peak =
            chunk_stage_peak_bytes(ncv, rows, section_cells, dims, genes, 1, false, 0, 1);
        EXPECT_LE(ncv_peak, section.bytes);
    }
}

// The graph-clustering row reads the resolved automatic NCV neighbourhood and
// --cluster-basis-sample-size from the options, as the run does.
TEST(ChunkMemoryModel, GraphClusteringModelResolvesItsOptionInputs) {
    RunOptions opts;
    opts.molecules.min_molecules_per_cell = 20;
    opts.segmentation.cluster_method = ClusterMethod::Louvain;
    opts.segmentation.cluster_basis_sample_size = 12345;
    const ChunkModelInputs big = chunk_model_inputs(opts, 17'533, 2, false);
    EXPECT_TRUE(big.graph_clustering);
    EXPECT_EQ(big.spatial_k, 400);  // min(17,533 / 10, kNcvMaxAutoNeighbors)
    EXPECT_EQ(big.basis_sample_size, 12345);
    const ChunkModelInputs small = chunk_model_inputs(opts, 250, 2, false);
    EXPECT_EQ(small.spatial_k, 25);
    opts.plotting.gene_composition_neighborhood = 37;
    EXPECT_EQ(chunk_model_inputs(opts, 17'533, 2, false).spatial_k, 37);
    const ChunkStageModel& graph = chunk_stage_model("graph clustering");
    const std::int64_t low =
        chunk_stage_peak_bytes(graph, 336'884, 0, 2, 18'914, -1, false, 0, 0, 0, 400, 20'000);
    const std::int64_t high =
        chunk_stage_peak_bytes(graph, 336'884, 0, 2, 18'914, -1, false, 0, 0, 0, 400, 300'000);
    EXPECT_GT(high, low);
}

// A large one-chunk section (the 2.97 M-molecule CosMx colon slide, 18,935
// genes, spatial_k=1893): the graph-clustering row follows the anchor count
// (capped at --cluster-basis-sample-size) and not the section's molecules
// times the old flat 3,750 B/row, and predicts within the fitted 12-24
// thread band (1.00-1.55) of the measured 1.26 GiB peak.
TEST(ChunkMemoryModel, GraphClusteringPredictsTheLargeSectionWithinTheBand) {
    ChunkPlan plan;
    ChunkInfo chunk;
    chunk.id = 1;
    chunk.section = 1;
    chunk.core_molecules = 2'969'193;
    plan.chunks.push_back(chunk);
    ChunkModelInputs inputs;
    inputs.n_genes = 18'935;
    inputs.dims = 2;
    inputs.graph_clustering = true;
    inputs.ncv_colors = false;
    inputs.spatial_k = 1'893;
    inputs.basis_sample_size = 100'000;
    const ChunkPlanPrediction predicted = predict_chunk_peaks(plan, inputs, 0.0);
    constexpr double kMeasured = 1'354'031'104.0;  // traced peak RSS of the current code
    const double ratio = static_cast<double>(predicted.whole.bytes) / kMeasured;
    EXPECT_STREQ(predicted.whole.stage.c_str(), "graph clustering");
    EXPECT_GE(ratio, 1.00) << predicted.whole.bytes;
    EXPECT_LE(ratio, 1.55) << predicted.whole.bytes;
}

// A small section with a large spatial neighbourhood (the 150 k CosMx colon
// crop, 17,533 genes, spatial_k=1900 at 12 threads): the anchor neighbourhood
// term grows with min(spatial_k, genes), as measured (1,105,199,104 B); the
// old flat row under-predicted it by about half. Also checks the 24-thread
// quick ladder point (the fitted worst case) and the 1-thread allowance
// (ratio at most 1.55 or excess at most 350 MiB, whichever is larger).
TEST(ChunkMemoryModel, GraphClusteringPredictsTheSmallSectionLargeSpatialK) {
    ChunkPlan plan;
    ChunkInfo chunk;
    chunk.id = 1;
    chunk.section = 1;
    chunk.core_molecules = 149'771;
    plan.chunks.push_back(chunk);
    ChunkModelInputs inputs;
    inputs.n_genes = 17'533;
    inputs.dims = 2;
    inputs.graph_clustering = true;
    inputs.ncv_colors = false;
    inputs.spatial_k = 1'900;
    inputs.basis_sample_size = 100'000;
    const ChunkPlanPrediction predicted = predict_chunk_peaks(plan, inputs, 0.0);
    constexpr double kMeasured = 1'105'199'104.0;
    const double ratio = static_cast<double>(predicted.whole.bytes) / kMeasured;
    EXPECT_STREQ(predicted.whole.stage.c_str(), "graph clustering");
    EXPECT_GE(ratio, 1.00) << predicted.whole.bytes;
    EXPECT_LE(ratio, 1.55) << predicted.whole.bytes;

    // 24 threads, quick (149,771 molecules, 17,533 genes, spatial_k=400).
    ChunkPlan quick;
    ChunkInfo quick_chunk;
    quick_chunk.id = 1;
    quick_chunk.section = 1;
    quick_chunk.core_molecules = 149'771;
    quick.chunks.push_back(quick_chunk);
    ChunkModelInputs quick_inputs;
    quick_inputs.n_genes = 17'533;
    quick_inputs.dims = 2;
    quick_inputs.graph_clustering = true;
    quick_inputs.ncv_colors = false;
    quick_inputs.spatial_k = 400;
    quick_inputs.basis_sample_size = 100'000;
    const ChunkPlanPrediction quick_24 =
        predict_chunk_peaks(quick, quick_inputs, 0.0);
    constexpr double kQuick24 = 500'363'264.0;
    EXPECT_STREQ(quick_24.whole.stage.c_str(), "graph clustering");
    EXPECT_GE(static_cast<double>(quick_24.whole.bytes), kQuick24);
    EXPECT_LE(static_cast<double>(quick_24.whole.bytes) / kQuick24, 1.55)
        << quick_24.whole.bytes;

    // 1 thread, quick: the real peak is lower; the wider lower-thread band is
    // ratio at most 1.55 or excess at most 350 MiB, whichever is larger.
    constexpr double kQuick1 = 398'311'424.0;
    constexpr double kLowerExcess = 350.0 * 1024.0 * 1024.0;
    const double quick_1_ratio =
        static_cast<double>(quick_24.whole.bytes) / kQuick1;
    EXPECT_GE(quick_1_ratio, 1.00);
    EXPECT_TRUE(quick_1_ratio <= 1.55 ||
                static_cast<double>(quick_24.whole.bytes) - kQuick1 <=
                    kLowerExcess)
        << quick_24.whole.bytes;
}

// The basis-sample ladder on the 336,884-molecule strec section (18,914 genes,
// spatial_k=400 at 12 threads): the peak follows the anchors at the three
// measured sample sizes (20 k, 100 k, 300 k anchors).
TEST(ChunkMemoryModel, GraphClusteringChargesTheBasisAnchors) {
    struct Row {
        int basis;
        double measured;
    };
    const Row rows[] = {
        {20'000, 262'885'376.0},
        {100'000, 636'674'048.0},
        {300'000, 1'124'720'640.0},
    };
    const ChunkStageModel& graph = chunk_stage_model("graph clustering");
    for (const Row& r : rows) {
        const std::int64_t predicted = chunk_stage_peak_bytes(
            graph, 336'884, 0, 2, 18'914, -1, false, 0, 0, 0, 400, r.basis);
        const double ratio = static_cast<double>(predicted) / r.measured;
        EXPECT_GE(ratio, 1.00) << r.basis << ": " << predicted;
        EXPECT_LE(ratio, 1.55) << r.basis << ": " << predicted;
    }
}

}  // namespace
