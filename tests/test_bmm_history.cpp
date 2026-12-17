// Vote table of the assignment history window (AssignmentVoteTable) and its
// readers: the per-molecule values, the change counts, the component
// lifespans and the history vote must match row-based reference
// implementations of the full history exactly.
#include <gtest/gtest.h>

#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/segmentation_stage.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/models/assignment_vote_table.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/utils/thread_pool.h"
#include "test_cov_helpers.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

using AssignmentVoteTable = baysor::AssignmentVoteTable;
using baysor::BmmData;

using baysor_test::PoolSizeGuard;

// Rows with ~15 % of the molecules changing per step, guids in [0, n_guids).
std::vector<std::vector<int>> random_rows(int n_rows, int n, int n_guids, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> guid(0, n_guids - 1);
    std::bernoulli_distribution change(0.15);
    std::vector<std::vector<int>> rows(n_rows, std::vector<int>(n));
    for (int i = 0; i < n; ++i) rows[0][i] = guid(rng);
    for (int t = 1; t < n_rows; ++t) {
        for (int i = 0; i < n; ++i) rows[t][i] = change(rng) ? guid(rng) : rows[t - 1][i];
    }
    return rows;
}

// Row-based reference implementations of the history readers: the vote of
// the delta-encoded history (counting entry by entry into a hash map), the
// lifespans and the stability line.
std::pair<std::vector<int>, std::vector<double>> reference_vote(
    const std::vector<std::vector<int>>& rows, const std::vector<int>& component_guids
) {
    const int n = static_cast<int>(rows.back().size());
    std::unordered_map<int, int> guid_map;
    for (int i = 0; i < static_cast<int>(component_guids.size()); ++i) guid_map[component_guids[i]] = i + 1;

    std::vector<int> reassignment(n, 0);
    std::vector<double> match_frac(n, 0.0);
    for (int i = 0; i < n; ++i) {
        std::unordered_map<int, int> freq;
        int valid = 0;
        for (const auto& row : rows) {
            int g = row[i];
            if (g == 0 || guid_map.count(g)) {
                freq[g]++;
                valid++;
            }
        }
        int best_guid = 0, best_cnt = 0;
        bool any = false;
        for (auto& [g, c] : freq) {
            if (!any || c > best_cnt || (c == best_cnt && g < best_guid)) {
                any = true;
                best_cnt = c;
                best_guid = g;
            }
        }
        reassignment[i] = guid_map.count(best_guid) ? guid_map[best_guid] : 0;
        match_frac[i] = (valid > 0) ? static_cast<double>(best_cnt) / valid : 0.0;
    }
    return {reassignment, match_frac};
}

// Lifespan of a guid of the newest entry: the number of newest entries in a
// row that contain it.
std::unordered_map<int, int> reference_lifespan(const std::vector<std::vector<int>>& rows) {
    std::unordered_map<int, int> life;
    for (int g : rows.back()) {
        if (g == 0 || life.count(g)) continue;
        int t = static_cast<int>(rows.size()) - 1;
        while (t >= 0 && std::count(rows[t].begin(), rows[t].end(), g) > 0) --t;
        life[g] = static_cast<int>(rows.size()) - 1 - t;
    }
    return life;
}

// AssignmentVoteTable::lifespans() as GUID -> lifespan of the GUIDs it lists.
std::unordered_map<int, int> lifespan_map(const std::vector<int>& by_guid) {
    std::unordered_map<int, int> out;
    for (std::size_t g = 0; g < by_guid.size(); ++g) {
        if (by_guid[g] >= 0) out[static_cast<int>(g)] = by_guid[g];
    }
    return out;
}

// The loop's per-iteration change fractions of a row-based history: entry t
// is the fraction of molecules whose value differs between rows[t - 1] and
// rows[t]; entry 0 is outside the window the stability reads.
std::vector<double> reference_change_trace(const std::vector<std::vector<int>>& rows) {
    std::vector<double> out(rows.size(), 1.0);
    const double n = static_cast<double>(rows.back().size());
    for (std::size_t t = 1; t < rows.size(); ++t) {
        std::int64_t changed = 0;
        for (std::size_t i = 0; i < rows[t].size(); ++i) changed += rows[t][i] != rows[t - 1][i];
        out[t] = static_cast<double>(changed) / n;
    }
    return out;
}

// Mean change fraction over the last multiple-of-3 steps (NAN below 2 rows).
double reference_change_frac(const std::vector<std::vector<int>>& rows) {
    if (rows.size() < 2) return NAN;
    const std::size_t steps = rows.size() - 1;
    const std::size_t use = (steps / 3) * 3;
    const std::size_t n = rows.back().size();
    if (use == 0 || n == 0) return NAN;
    std::int64_t changed = 0;
    for (std::size_t t = steps - use; t < steps; ++t) {
        for (std::size_t i = 0; i < n; ++i) changed += rows[t][i] != rows[t + 1][i];
    }
    return static_cast<double>(changed) / (static_cast<double>(use) * static_cast<double>(n));
}

// Rows in which every molecule takes k distinct guids (k divides n_rows),
// each in n_rows / k entries, in random order: every vote over all values is
// a k-way tie, and with some guids not current, ties among the valid ones.
// Guids come from a wide range so that hash order differs from insertion
// order, and k = n_rows makes the vote map rehash. A tenth of the molecules
// follow random_rows-style changes instead.
std::vector<std::vector<int>> rows_with_ties(int n_rows, int n, int max_guid, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<int> ks;
    for (int k = 1; k <= n_rows; ++k) {
        if (n_rows % k == 0) ks.push_back(k);
    }
    std::uniform_int_distribution<int> pick_k(0, static_cast<int>(ks.size()) - 1);
    std::uniform_int_distribution<int> guid(0, max_guid);
    std::bernoulli_distribution free_molecule(0.1), change(0.3);
    std::vector<std::vector<int>> rows(n_rows, std::vector<int>(n));
    std::vector<int> column(n_rows);
    for (int i = 0; i < n; ++i) {
        if (free_molecule(rng)) {
            column[0] = guid(rng);
            for (int t = 1; t < n_rows; ++t) column[t] = change(rng) ? guid(rng) : column[t - 1];
        } else {
            const int k = ks[pick_k(rng)];
            std::vector<int> values;
            while (static_cast<int>(values.size()) < k) {
                const int g = guid(rng);
                if (std::find(values.begin(), values.end(), g) == values.end()) values.push_back(g);
            }
            for (int t = 0; t < n_rows; ++t) column[t] = values[t % k];
            std::shuffle(column.begin(), column.end(), rng);
        }
        for (int t = 0; t < n_rows; ++t) rows[t][i] = column[t];
    }
    return rows;
}

// Distinct values of molecule i in first-seen order, with their counts.
std::vector<std::pair<int, int>> reference_values(const std::vector<std::vector<int>>& rows, int i) {
    std::vector<std::pair<int, int>> out;
    for (const auto& row : rows) {
        auto it = std::find_if(out.begin(), out.end(), [&](const auto& p) { return p.first == row[i]; });
        if (it == out.end()) out.push_back({row[i], 1});
        else ++it->second;
    }
    return out;
}

std::vector<std::pair<int, int>> table_values(const AssignmentVoteTable& table, int i) {
    std::vector<std::pair<int, int>> out;
    table.for_each_value(i, [&](int g, int c) { out.push_back({g, c}); });
    return out;
}

template<class IdxT = baysor::NarrowMoleculeIndex>
BmmData<2, IdxT> data_with_components(int n, const std::vector<int>& guids) {
    BmmData<2, IdxT> data;
    data.position_data = Eigen::MatrixXd::Zero(2, n);
    data.composition_data.assign(n, 0);
    data.confidence.assign(n, 1.0);
    data.assignment.assign(n, 0);
    for (int g : guids) {
        baysor::MvNormal<2> pos(Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity());
        baysor::CategoricalSmoothed comp(2, 1.0);
        data.components.emplace_back(pos, comp, std::nullopt, g);
    }
    return data;
}

constexpr int kIters = 40;
constexpr int kDepth = 4;

// 9 cells on a grid, 5 genes with cell-type-specific frequencies, uniform
// noise; prior labels for the molecules of the cells (some unassigned).
baysor::MoleculeData make_molecules(int per_cell, bool with_prior) {
    std::mt19937 rng(7);
    std::normal_distribution<double> jitter(0.0, 1.6);
    std::uniform_real_distribution<double> unif(0.0, 36.0);
    std::uniform_int_distribution<int> any_gene(1, 5);
    baysor::MoleculeData d;
    d.gene_names = {"A", "B", "C", "D", "E"};
    for (int c = 0; c < 9; ++c) {
        const double cx = 6.0 + 12.0 * (c % 3), cy = 6.0 + 12.0 * (c / 3);
        for (int i = 0; i < per_cell; ++i) {
            d.x.push_back(cx + jitter(rng));
            d.y.push_back(cy + jitter(rng));
            d.gene.push_back((i % 3 == 0) ? any_gene(rng) : 1 + (c % 3) + (i % 2));
            if (with_prior) d.prior_segmentation.push_back(i % 4 == 0 ? 0 : c + 1);
        }
    }
    for (int i = 0; i < per_cell; ++i) {
        d.x.push_back(unif(rng));
        d.y.push_back(unif(rng));
        d.gene.push_back(any_gene(rng));
        if (with_prior) d.prior_segmentation.push_back(0);
    }
    d.confidence.assign(d.x.size(), 0.9);
    return d;
}

baysor::BmmData<2> init_bmm(const baysor::MoleculeData& mols, double prior_confidence) {
    auto adj = baysor_test::build_graph_for_test(mols, /*filter=*/true);
    auto data = baysor::initialize_bmm_data<2>(mols, std::move(adj), /*n_cells_init=*/30, /*scale=*/3.0,
                                               "25%", prior_confidence, /*min_molecules_per_cell=*/10,
                                               /*verbose=*/false);
    data.cluster_per_molecule.resize(mols.n_molecules());
    for (int i = 0; i < mols.n_molecules(); ++i) data.cluster_per_molecule[i] = 1 + (mols.gene[i] % 2);
    return data;
}

/// bmm() options of these tests: kIters iterations, vote window kDepth.
baysor::BmmOptions bmm_options() {
    baysor::BmmOptions opts;
    opts.n_iters = kIters;
    opts.assignment_history_depth = kDepth;
    opts.verbose = false;
    opts.min_molecules_display = 10;
    return opts;
}

struct BmmOutcome {
    baysor::SegmentationResult result;
    std::vector<int> guids;
    std::vector<double> mu_x;
    std::vector<int> n_samples;
};

BmmOutcome outcome_of(baysor::BmmData<2>& data, const baysor::BmmHistorySummary& summary) {
    BmmOutcome o;
    o.result = baysor::make_segmentation_result(data, summary.cell_lifespan);
    for (const auto& c : data.components) {
        o.guids.push_back(c.guid);
        o.mu_x.push_back(c.position_params.mu(0));
        o.n_samples.push_back(c.n_samples);
    }
    return o;
}

void expect_same(const BmmOutcome& a, const BmmOutcome& b) {
    EXPECT_EQ(a.result.assignment, b.result.assignment);
    EXPECT_EQ(a.result.assignment_confidence, b.result.assignment_confidence);
    EXPECT_EQ(a.result.cluster_per_cell, b.result.cluster_per_cell);
    EXPECT_EQ(a.result.cell_lifespan, b.result.cell_lifespan);
    EXPECT_EQ(a.result.n_components_trace, b.result.n_components_trace);
    EXPECT_EQ(a.guids, b.guids);
    EXPECT_EQ(a.mu_x, b.mu_x);
    EXPECT_EQ(a.n_samples, b.n_samples);
}

// Short windows that fire at the first check from iteration 15 on (the change
// fraction can never fall by more than 100 %).
baysor::PlateauRule quick_plateau() {
    baysor::PlateauRule r;
    r.change_window = 6;
    r.change_tol = 1.0;
    r.cell_window = 9;
    r.cell_tol = 10.0;
    r.min_iter = 15;
    return r;
}

} // namespace

TEST(AssignmentVoteTable, HoldsFirstSeenValuesWithCounts) {
    for (int n_threads : {1, 4}) {
        PoolSizeGuard guard(n_threads);
        // Three blocks of the table, the last one partial.
        const int n = 2 * static_cast<int>(AssignmentVoteTable::kBlock) + 1234;
        const auto rows = random_rows(12, n, 9, 7u);
        const AssignmentVoteTable table = baysor_test::vote_table(rows);
        ASSERT_EQ(table.size(), rows.size());
        ASSERT_EQ(table.n_molecules(), n);
        for (int i = 0; i < n; ++i) {
            ASSERT_EQ(table_values(table, i), reference_values(rows, i)) << "molecule " << i;
        }
    }
}

TEST(AssignmentVoteTable, CountsUpToTheMaximumNumberOfEntries) {
    // The counts and slot ordinals are 8-bit: 255 entries with a constant
    // molecule (count 255) and one that takes a new value in every entry.
    const int n_rows = static_cast<int>(AssignmentVoteTable::kMaxEntries);
    std::vector<std::vector<int>> rows(n_rows, std::vector<int>(3, 0));
    for (int t = 0; t < n_rows; ++t) {
        rows[t][0] = 5;
        rows[t][1] = 1000 + t;
        rows[t][2] = t % 2 ? 7 : 0;
    }
    const AssignmentVoteTable table = baysor_test::vote_table(rows);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(table_values(table, i), reference_values(rows, i)) << i;
}

TEST(AssignmentVoteTable, RejectsMoreEntriesThanTheWindow) {
    // The table cannot drop its oldest entry, so it refuses an entry beyond
    // the window instead of trimming.
    AssignmentVoteTable table;
    for (int t = 0; t < 2; ++t) {
        table.begin_push(3, /*max_size=*/2);
        baysor::parallel_region([&](baysor::ParallelRegion& region) {
            table.push_rows(region, 3, [&](std::int64_t i) { return static_cast<int>(i) + t; });
        });
        table.end_push();
    }
    EXPECT_EQ(table.size(), 2u);
    EXPECT_THROW(table.begin_push(3, /*max_size=*/2), std::logic_error);
    EXPECT_EQ(table_values(table, 2), (std::vector<std::pair<int, int>>{{2, 1}, {3, 1}}));
}

TEST(AssignmentVoteTable, RejectsRowsOfDifferentLength) {
    AssignmentVoteTable h;
    baysor_test::push_row(h, {1, 2, 3});
    EXPECT_THROW(baysor_test::push_row(h, {1, 2}), std::invalid_argument);
}

TEST(AssignmentVoteTable, LifespanMatchesRowBasedComputation) {
    for (unsigned seed : {1u, 2u, 3u}) {
        // Few guids that come and go, so streaks break at different depths.
        auto rows = random_rows(20, 300, 30, seed);
        EXPECT_EQ(lifespan_map(baysor_test::vote_table(rows).lifespans()),
                  reference_lifespan(rows)) << "seed " << seed;
    }
    EXPECT_TRUE(AssignmentVoteTable().lifespans().empty());
}

// bmm() releases the loop scratch and the assignment before the vote; the
// vote must not depend on either (narrow and wide molecule IDs).
template<class IdxT>
void check_vote_without_assignment_and_workspace() {
    const std::vector<int> current = {1, 3, 4, 6};
    for (int n_threads : {1, 4}) {
        PoolSizeGuard guard(n_threads);
        for (unsigned seed : {21u, 22u}) {
            SCOPED_TRACE("threads " + std::to_string(n_threads) + " seed " + std::to_string(seed));
            const int n = 20000;
            auto rows = random_rows(10, n, 7, seed);
            auto data = data_with_components<IdxT>(n, current);
            data.assignment_history = baysor_test::vote_table(rows);
            // A current assignment and filled loop scratch, as at the end of the loop.
            data.assignment = rows.back();
            data.workspace.new_assignment.assign(n, 3);
            data.workspace.ids_by_comp.offsets = {0, n};
            data.workspace.ids_by_comp.ids.assign(n, IdxT{1});

            const auto [full_reassign, full_frac] = baysor::estimate_assignment_by_history(data.assignment_history, data.cell_of_guid());

            data.workspace = decltype(data.workspace)();
            std::vector<int>().swap(data.assignment);
            const auto [reassign, frac] = baysor::estimate_assignment_by_history(data.assignment_history, data.cell_of_guid());
            EXPECT_EQ(reassign, full_reassign);
            EXPECT_EQ(frac, full_frac);

            const auto [ref_reassign, ref_frac] = reference_vote(rows, current);
            EXPECT_EQ(reassign, ref_reassign);
            EXPECT_EQ(frac, ref_frac);
        }
    }
}

TEST(AssignmentVoteTable, HistoryVoteTieGoesToLowestGuid) {
    // Component order differs from GUID order; equal vote counts resolve to
    // the smaller GUID (2 beats 7, and noise GUID 0 beats a cell GUID).
    const std::vector<int> guids = {7, 2};
    auto data = data_with_components<>(2, guids);
    data.assignment_history = baysor_test::vote_table({
        {7, 0},
        {2, 2},
    });
    const auto [reassign, frac] = baysor::estimate_assignment_by_history(
        data.assignment_history, data.cell_of_guid());
    ASSERT_EQ(reassign.size(), 2u);
    EXPECT_EQ(data.cell_of_guid()[2], 2);
    EXPECT_EQ(reassign[0], 2);
    EXPECT_EQ(reassign[1], 0);
    EXPECT_NEAR(frac[0], 0.5, 1e-12);
    EXPECT_NEAR(frac[1], 0.5, 1e-12);
}

TEST(AssignmentVoteTable, HistoryVoteIgnoresAssignmentAndWorkspace) {
    check_vote_without_assignment_and_workspace<baysor::NarrowMoleculeIndex>();
    check_vote_without_assignment_and_workspace<baysor::WideMoleculeIndex>();
}

// The table against the reference history readers on random histories with
// forced ties: the vote, the stability line and the lifespans must be equal.
template<class IdxT>
void check_table_against_reference_history(const std::vector<std::pair<int, unsigned>>& cases) {
    for (const auto& [n_rows, seed] : cases) {
        SCOPED_TRACE("rows " + std::to_string(n_rows) + " seed " + std::to_string(seed));
        const int n = 40000;
        const int max_guid = 400;
        const auto rows = rows_with_ties(n_rows, n, max_guid, seed);
        // Current components: every third guid (in a shuffled order,
        // so local ids differ from guid order); the others are gone.
        std::vector<int> current;
        for (int g = 1; g <= max_guid; g += 3) current.push_back(g);
        std::shuffle(current.begin(), current.end(), std::mt19937(seed));

        // The references do not depend on the thread count.
        const auto [ref_reassign, ref_frac] = reference_vote(rows, current);
        const auto change_trace = reference_change_trace(rows);
        const double ref_change_frac = reference_change_frac(rows);
        const auto ref_lifespan = reference_lifespan(rows);

        for (int n_threads : {1, 4}) {
            PoolSizeGuard guard(n_threads);
            SCOPED_TRACE("threads " + std::to_string(n_threads));
            auto data = data_with_components<IdxT>(n, current);
            data.assignment_history = baysor_test::vote_table(rows);
            const auto [reassign, frac] = baysor::estimate_assignment_by_history(data.assignment_history, data.cell_of_guid());
            EXPECT_EQ(reassign, ref_reassign);
            EXPECT_EQ(frac, ref_frac);

            const baysor::ComponentTrace trace{{2}, std::vector<int>(30, 10)};
            const auto s = baysor::estimate_stability(change_trace, n_rows, trace,
                                                      /*min_molecules_display=*/2);
            EXPECT_EQ(s.history_window, n_rows);
            EXPECT_EQ(s.change_iters, (n_rows - 1) / 3 * 3);
            // The series holds fractions, the reference counts molecules: the
            // two sum in different orders, so compare to the last bits.
            EXPECT_DOUBLE_EQ(s.change_frac, ref_change_frac);

            EXPECT_EQ(lifespan_map(data.assignment_history.lifespans()), ref_lifespan);
        }
    }
}

TEST(AssignmentVoteTable, MatchesReferenceHistoryWithForcedTies) {
    // The table stores no molecule IDs: the wide instantiation only re-tests
    // the loop index type of the vote, so one case is enough.
    check_table_against_reference_history<baysor::NarrowMoleculeIndex>(
        {{12, 31u}, {12, 32u}, {24, 31u}, {24, 32u}, {50, 31u}, {50, 32u}});
    check_table_against_reference_history<baysor::WideMoleculeIndex>({{24, 32u}});
}

// ============================================================================
// End-of-run stability diagnostics
// ============================================================================

TEST(BmmStability, VoteWindowIsFixedAt50Above50Iterations) {
    // Explicit --iters 500 keeps the historical depth of 50; every longer
    // run uses the same window and every shorter run votes over all of it.
    EXPECT_EQ(baysor::vote_window_depth(500), 50);
    EXPECT_EQ(baysor::vote_window_depth(1000), 50);
    EXPECT_EQ(baysor::vote_window_depth(200), 50);
    EXPECT_EQ(baysor::vote_window_depth(51), 50);
    EXPECT_EQ(baysor::vote_window_depth(50), 50);
    EXPECT_EQ(baysor::vote_window_depth(30), 30);
    EXPECT_EQ(baysor::vote_window_depth(1), 1);
    EXPECT_EQ(baysor::vote_window_depth(0), 1);
}

TEST(BmmStability, ChangeFractionAveragesWholeSplitPeriods) {
    // The change average comes from the loop's per-iteration series, over the
    // last whole split periods of the vote window (8 entries = 7 steps, so the
    // last 6 entries of the series).
    const auto change = [](const std::vector<double>& series, int window) {
        return baysor::estimate_stability(series, window, baysor::ComponentTrace{},
                                          /*min_molecules_display=*/2);
    };

    // Only the steps outside the whole periods changed molecules.
    EXPECT_DOUBLE_EQ(change({1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, 8).change_frac, 0.0);

    // Every averaged entry changes a quarter of the molecules.
    const auto quarter = change({1.0, 1.0, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25}, 8);
    EXPECT_DOUBLE_EQ(quarter.change_frac, 0.25);
    EXPECT_EQ(quarter.change_iters, 6);

    // A vote of fewer than two entries has no step; fewer than one whole
    // period of steps has no change statistic either.
    EXPECT_FALSE(change({}, 0).has_change());
    EXPECT_FALSE(change({0.5}, 1).has_change());
    EXPECT_FALSE(change({0.5, 0.5}, 3).has_change());
    // A window longer than the series uses as much of it as forms a whole period.
    const auto longer = change({0.5, 0.5, 0.5}, 100);
    EXPECT_DOUBLE_EQ(longer.change_frac, 0.5);
    EXPECT_EQ(longer.change_iters, 3);
}

TEST(BmmStability, CellCountDriftUsesTheRequestedLookback) {
    baysor::ComponentTrace trace{{1, 2}, {}};
    for (int i = 0; i <= 150; ++i) trace.counts.insert(trace.counts.end(), {1, i});
    int n_cells_end = -1;
    const double drift = baysor::cell_count_drift(trace, /*min_molecules_display=*/2,
                                                  /*lookback=*/100, &n_cells_end);
    EXPECT_EQ(n_cells_end, 150);
    EXPECT_DOUBLE_EQ(drift, 100.0 / 150.0);
    // A negative/zero lookback and a trace without a second entry give no drift.
    EXPECT_TRUE(std::isnan(baysor::cell_count_drift(trace, 2, 0, nullptr)));
    const baysor::ComponentTrace one{{2}, {5}};
    EXPECT_TRUE(std::isnan(baysor::cell_count_drift(one, 2, 100, nullptr)));
}

TEST(BmmStability, EstimateCombinesChangeSeriesAndTrace) {
    std::vector<double> change(11, 0.0);
    baysor::ComponentTrace trace{{2}, {}};
    for (int i = 0; i < 60; ++i) trace.counts.push_back(10 + i);
    const auto s = baysor::estimate_stability(change, 11, trace, /*min_molecules_display=*/2,
                                              /*drift_lookback=*/100);
    EXPECT_EQ(s.history_window, 11);
    EXPECT_EQ(s.change_iters, 9);  // (11 - 1) / 3 * 3
    EXPECT_TRUE(s.has_change());
    EXPECT_DOUBLE_EQ(s.change_frac, 0.0);
    EXPECT_TRUE(s.has_drift());
    EXPECT_EQ(s.drift_iters, 59);
    EXPECT_EQ(s.n_cells_end, 69);
    EXPECT_DOUBLE_EQ(s.cell_drift, 59.0 / 69.0);
}

TEST(BmmStability, WordingDescribesNoiseAndDriftWithoutClaimingConvergence) {
    baysor::BmmStabilityStats s;
    s.history_window = 50;
    s.change_iters = 48;
    s.change_frac = 0.183;
    s.drift_iters = 100;
    s.n_cells_end = 434;
    s.cell_drift = 0.018;
    const std::string reass = baysor::format_reassignment(s);
    EXPECT_NE(reass.find("sampling noise"), std::string::npos) << reass;
    EXPECT_NE(reass.find("18.3%"), std::string::npos) << reass;
    const std::string stable = baysor::format_cell_drift(s);
    EXPECT_NE(stable.find("Cell count stable"), std::string::npos) << stable;
    EXPECT_EQ(stable.find("not expected to improve"), std::string::npos) << stable;
    s.cell_drift = 0.084;
    s.n_cells_end = 1013;
    const std::string drifting = baysor::format_cell_drift(s);
    EXPECT_NE(drifting.find("Cell count still drifting"), std::string::npos) << drifting;
    EXPECT_NE(drifting.find("not expected to improve it"), std::string::npos) << drifting;
}

// ============================================================================
// --iters auto: plateau rule
// ============================================================================

namespace {

// Change fractions of iterations 1..n and a cell-count trace (initial entry +
// one per iteration) at the display threshold 10.
struct PlateauSeries {
    std::vector<double> change;
    baysor::ComponentTrace trace{{5, 10}, {}};
};

// The first `n` entries of `t`.
baysor::ComponentTrace trace_head(const baysor::ComponentTrace& t, std::size_t n) {
    return {t.thresholds, std::vector<int>(t.counts.begin(), t.counts.begin() + n * t.thresholds.size())};
}

PlateauSeries plateau_series(int n, const std::function<double(int)>& change_at,
                             const std::function<int(int)>& cells_at) {
    PlateauSeries s;
    s.trace.counts = {cells_at(0), cells_at(0)};
    for (int it = 1; it <= n; ++it) {
        s.change.push_back(change_at(it));
        s.trace.counts.insert(s.trace.counts.end(), {cells_at(it) + 7, cells_at(it)});
    }
    return s;
}

bool plateau_at(const PlateauSeries& s, int iter) {
    PlateauSeries cut;
    cut.change.assign(s.change.begin(), s.change.begin() + iter);
    cut.trace = trace_head(s.trace, static_cast<std::size_t>(iter) + 1);
    return baysor::plateau_reached(cut.change, cut.trace, iter, /*min_molecules_display=*/10);
}

}  // namespace

TEST(BmmPlateau, FiresAtTheFirstSplitIterationFromTheMinimum) {
    // Flat change floor with the period-3 split oscillation and a constant
    // cell count: the rule holds as soon as it may be checked.
    const auto s = plateau_series(300, [](int it) { return it % 3 == 0 ? 0.15 : 0.13; },
                                  [](int) { return 400; });
    const baysor::PlateauRule rule;
    EXPECT_EQ(rule.min_iter, 150);
    EXPECT_FALSE(plateau_at(s, 147));  // before the minimum
    EXPECT_FALSE(plateau_at(s, 151));  // not a split iteration
    EXPECT_FALSE(plateau_at(s, 152));
    EXPECT_TRUE(plateau_at(s, 150));
    EXPECT_TRUE(plateau_at(s, 153));
}

TEST(BmmPlateau, WaitsForTheChangeFractionToLevelOff) {
    // The change fraction falls by 0.5 % of its value per iteration until
    // iteration 200, then stays flat: the two 48-iteration windows differ by
    // more than 1 % until the earlier one has nearly levelled off too
    // (iterations 187-234 vs 235-282: 0.96 %).
    auto change = [](int it) { return 0.2 * std::pow(0.995, std::min(it, 200)); };
    const auto s = plateau_series(400, change, [](int) { return 400; });
    int first = 0;
    for (int it = 1; it <= 400 && !first; ++it) {
        if (plateau_at(s, it)) first = it;
    }
    EXPECT_EQ(first, 282);
    // A rising change fraction is no obstacle (only a decrease means the fast
    // phase is still under way).
    const auto rising = plateau_series(300, [](int it) { return 0.1 + 0.001 * it; }, [](int) { return 400; });
    EXPECT_TRUE(plateau_at(rising, 150));
}

TEST(BmmPlateau, WaitsForTheCellCountToSettle) {
    // Constant change; the cell count falls by 3 per iteration from 1500 to
    // 750 at iteration 250, then stays there. The rule compares the count
    // with the one 99 iterations back and allows 2 % (15 of 750 cells).
    auto cells = [](int it) { return 1500 - 3 * std::min(it, 250); };
    const auto s = plateau_series(500, [](int) { return 0.1; }, cells);
    EXPECT_FALSE(plateau_at(s, 249));  // 753 vs 1050 at 150
    EXPECT_FALSE(plateau_at(s, 324));  // 750 vs 825 at 225: 10 %
    // 342 reaches back to 243 (771: 2.8 %), 345 to 246 (762: 1.6 %).
    EXPECT_FALSE(plateau_at(s, 342));
    EXPECT_TRUE(plateau_at(s, 345));
}

TEST(BmmPlateau, RejectsInconsistentInputs) {
    const auto s = plateau_series(200, [](int) { return 0.1; }, [](int) { return 100; });
    // The change series must end at the checked iteration.
    EXPECT_FALSE(baysor::plateau_reached(s.change, s.trace, 150, 10));
    // A zero change fraction (nothing moves) cannot be compared relatively.
    const auto frozen = plateau_series(200, [](int) { return 0.0; }, [](int) { return 100; });
    EXPECT_FALSE(plateau_at(frozen, 150));
    // A custom rule: shorter windows and an earlier minimum.
    baysor::PlateauRule quick;
    quick.change_window = 6;
    quick.cell_window = 9;
    quick.min_iter = 12;
    std::vector<double> ch(s.change.begin(), s.change.begin() + 12);
    const baysor::ComponentTrace tr = trace_head(s.trace, 13);
    EXPECT_TRUE(baysor::plateau_reached(ch, tr, 12, 10, quick));
}

TEST(BmmPlateau, AutoStopWording) {
    baysor::BmmStabilityStats s;
    s.history_window = 50;
    EXPECT_EQ(baysor::format_auto_stop(s), "");  // fixed --iters
    s.plateau_iter = 276;
    s.n_iters_run = 326;
    s.iters_cap = 500;
    const std::string fired = baysor::format_auto_stop(s);
    EXPECT_NE(fired.find("plateau reached at iteration 276"), std::string::npos) << fired;
    EXPECT_NE(fired.find("at iteration 326 of at most 500"), std::string::npos) << fired;
    s.plateau_iter = 0;
    s.n_iters_run = 500;
    const std::string capped = baysor::format_auto_stop(s);
    EXPECT_NE(capped.find("no plateau before iteration 450"), std::string::npos) << capped;
    EXPECT_NE(capped.find("ran all 500 iterations"), std::string::npos) << capped;
}


// ============================================================================
// BMM loop: history window, history summary and auto stop
// ============================================================================

// The iteration hook reports an empty assignment history only outside the
// final vote window, so the expected-count accumulation starts at the window.
TEST(BmmHistoryWindow, AfterIterationIsOutsideTheHistoryOnlyBeforeTheWindow) {
    PoolSizeGuard pool(2);
    const auto mols = make_molecules(30, false);
    auto data = init_bmm(mols, 0.5);
    std::vector<int> outside_window;
    baysor::BmmOptions opts = bmm_options();
    opts.after_iteration = [&](int iter, bool outside_history_window) {
        if (outside_history_window) outside_window.push_back(iter);
        if (iter == kIters) EXPECT_FALSE(outside_history_window);
    };
    baysor::bmm(data, opts);
    ASSERT_FALSE(outside_window.empty());
    EXPECT_EQ(outside_window.back(), kIters - kDepth);
    EXPECT_EQ(outside_window.size(), static_cast<std::size_t>(kIters - kDepth));
}

// bmm() derives the stability line from the loop's change series and the cell
// lifespans from the assignment history right after the vote, then releases the
// history; nothing below the vote reads it. The summary must equal the values
// derived from those two.
TEST(BmmHistorySummary, MatchesTheHistoryItReleases) {
    baysor_test::GlobalRngGuard rng_guard;
    for (int threads : {1, 4}) {
        for (bool prior : {false, true}) {
            SCOPED_TRACE("threads " + std::to_string(threads) + ", prior " + std::to_string(prior));
            PoolSizeGuard pool(threads);
            const auto mols = make_molecules(60, prior);

            baysor::reset_global_xoshiro_rng(11);
            auto data = init_bmm(mols, 0.5);
            // A copy of the history the vote reads: the one of the last iteration.
            baysor::AssignmentVoteTable history;
            std::vector<double> change_fracs;
            baysor::BmmOptions opts = bmm_options();
            opts.after_iteration = [&](int iter, bool) {
                if (iter == kIters) {
                    history = data.assignment_history;
                    change_fracs = data.change_frac_trace;
                }
            };
            const auto summary = baysor::bmm(data, opts);
            EXPECT_TRUE(data.assignment_history.empty());
            ASSERT_FALSE(history.empty());
            EXPECT_EQ(summary.stability.history_window, static_cast<int>(history.size()));

            const auto ref_stability = baysor::estimate_stability(
                change_fracs, static_cast<int>(history.size()), data.n_components_trace,
                /*min_molecules_display=*/10);
            const auto& st = summary.stability;
            EXPECT_EQ(st.history_window, ref_stability.history_window);
            EXPECT_EQ(st.change_iters, ref_stability.change_iters);
            EXPECT_EQ(st.drift_iters, ref_stability.drift_iters);
            EXPECT_EQ(st.n_cells_end, ref_stability.n_cells_end);
            EXPECT_TRUE(st.change_frac == ref_stability.change_frac ||
                        (std::isnan(st.change_frac) && std::isnan(ref_stability.change_frac)));
            EXPECT_TRUE(st.cell_drift == ref_stability.cell_drift ||
                        (std::isnan(st.cell_drift) && std::isnan(ref_stability.cell_drift)));
            EXPECT_TRUE(st.has_change());

            const auto lifespans = history.lifespans();
            ASSERT_FALSE(lifespans.empty());
            ASSERT_EQ(summary.cell_lifespan.size(), static_cast<std::size_t>(data.n_components()));
            for (int ci = 0; ci < data.n_components(); ++ci) {
                const int g = data.components[ci].guid;
                EXPECT_EQ(summary.cell_lifespan[static_cast<std::size_t>(ci)],
                          g < static_cast<int>(lifespans.size()) ? lifespans[g] : -1);
            }
        }
    }
}

// ============================================================================
// --iters auto: the plateau stop at the library level
// ============================================================================

// The plateau fires at iteration t: the loop runs the vote window after it and
// stops at t + depth, exactly like a fixed run of t + depth iterations (same
// history window, expected-count window and forced last split).
TEST(BmmAutoStop, StopsAfterTheVoteWindowLikeTheFixedIterationCount) {
    baysor_test::GlobalRngGuard rng_guard;
    PoolSizeGuard pool(2);
    const auto mols = make_molecules(60, true);

    baysor::reset_global_xoshiro_rng(11);
    auto fixed = init_bmm(mols, 0.5);
    baysor::ExpectedCountsAccumulator acc_fixed;
    fixed.expected_counts = &acc_fixed;
    baysor::BmmOptions fixed_opts = bmm_options();
    fixed_opts.n_iters = 15 + kDepth;
    const auto fixed_summary = baysor::bmm(fixed, fixed_opts);

    baysor::reset_global_xoshiro_rng(11);
    auto data = init_bmm(mols, 0.5);
    baysor::ExpectedCountsAccumulator acc_auto;
    data.expected_counts = &acc_auto;
    baysor::BmmOptions opts = bmm_options();
    opts.plateau = quick_plateau();
    std::vector<int> outside_window, seen;
    opts.after_iteration = [&](int iter, bool outside_history_window) {
        seen.push_back(iter);
        if (outside_history_window) outside_window.push_back(iter);
    };
    const auto data_summary = baysor::bmm(data, opts);  // cap kIters = 40
    EXPECT_EQ(opts.plateau_iter, 15);
    EXPECT_EQ(opts.end_iter, 15 + kDepth);
    ASSERT_FALSE(seen.empty());
    EXPECT_EQ(seen.back(), 15 + kDepth);
    // The plateau iteration is the last one outside the history window.
    ASSERT_FALSE(outside_window.empty());
    EXPECT_EQ(outside_window.back(), 15);
    EXPECT_EQ(data.change_frac_trace.size(), static_cast<size_t>(15 + kDepth));
    expect_same(outcome_of(fixed, fixed_summary), outcome_of(data, data_summary));
    ASSERT_EQ(acc_auto.size(), acc_fixed.size());
    for (int m = 0; m < acc_fixed.size(); ++m) {
        ASSERT_EQ(acc_fixed.noise_sum(m), acc_auto.noise_sum(m)) << m;
        for (int k = 0; k < baysor::ExpectedCountsAccumulator::kSlots; ++k) {
            ASSERT_EQ(acc_fixed.slot_sum(m, k), acc_auto.slot_sum(m, k)) << m;
        }
    }
}

// Without a plateau before cap - depth the run is the fixed run of `cap`
// iterations; a plateau exactly at cap - depth ends at the cap as well.
TEST(BmmAutoStop, WithoutAPlateauRunsToTheCap) {
    baysor_test::GlobalRngGuard rng_guard;
    PoolSizeGuard pool(2);
    const auto mols = make_molecules(60, false);
    baysor::reset_global_xoshiro_rng(11);
    auto fixed = init_bmm(mols, 0.5);
    baysor::BmmOptions fixed_opts = bmm_options();
    const auto ref = outcome_of(fixed, baysor::bmm(fixed, fixed_opts));

    baysor::PlateauRule never = quick_plateau();
    never.cell_tol = -1.0;  // a relative change is never below -1
    baysor::PlateauRule late = quick_plateau();
    late.min_iter = kIters - kDepth;
    baysor::PlateauRule too_late = quick_plateau();
    too_late.min_iter = kIters - kDepth + 3;
    const std::pair<baysor::PlateauRule, int> cases[] = {{never, 0}, {late, kIters - kDepth}, {too_late, 0}};
    for (const auto& [rule, expected_plateau] : cases) {
        SCOPED_TRACE("min_iter " + std::to_string(rule.min_iter));
        baysor::reset_global_xoshiro_rng(11);
        auto data = init_bmm(mols, 0.5);
        baysor::BmmOptions opts = bmm_options();
        opts.plateau = rule;
        const auto summary = baysor::bmm(data, opts);
        EXPECT_EQ(opts.plateau_iter, expected_plateau);
        EXPECT_EQ(opts.end_iter, kIters);
        expect_same(ref, outcome_of(data, summary));
    }
}
