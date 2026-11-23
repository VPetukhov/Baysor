// Delta-encoded assignment history (AssignmentHistory) and its readers:
// row reconstruction, trimming, component lifespans and the history vote
// must match row-based reference implementations exactly.
#include <gtest/gtest.h>

#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/models/assignment_history.h"
#include "baysor/utils/thread_pool.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

using AssignmentHistory = baysor::AssignmentHistory<>;
using baysor::BmmData;

class PoolSizeGuard {
public:
    explicit PoolSizeGuard(int n) : old_(baysor::thread_pool_size()) {
        baysor::set_thread_pool_size(n);
    }
    ~PoolSizeGuard() { baysor::set_thread_pool_size(old_); }

private:
    int old_;
};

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

// Row-based reference implementations of the delta-encoded readers.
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
        for (auto& [g, c] : freq) {
            if (c > best_cnt) { best_cnt = c; best_guid = g; }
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

} // namespace

TEST(AssignmentHistory, RoundTripsRowsAndTrimsOldestEntries) {
    for (int n_threads : {1, 4}) {
        PoolSizeGuard guard(n_threads);
        const auto rows = random_rows(12, 50000, 9, 7u);
        AssignmentHistory h(rows);
        ASSERT_EQ(h.size(), rows.size());
        EXPECT_EQ(h.rows(), rows);
        EXPECT_EQ(h.back(), rows.back());

        // Deltas hold exactly the changed molecules, ascending, older values.
        for (size_t t = 0; t + 1 < rows.size(); ++t) {
            const auto& d = h.changes_after(t);
            size_t k = 0;
            for (int i = 0; i < 50000; ++i) {
                if (rows[t][i] == rows[t + 1][i]) continue;
                ASSERT_LT(k, d.size());
                EXPECT_EQ(d[k].mol, i);
                EXPECT_EQ(d[k].value, rows[t][i]);
                ++k;
            }
            EXPECT_EQ(k, d.size());
        }

        h.pop_front();
        h.pop_front();
        std::vector<std::vector<int>> rest(rows.begin() + 2, rows.end());
        EXPECT_EQ(h.rows(), rest);
        // Pushing after a pop reuses the evicted buffer and stays exact.
        h.push_back(rows[0]);
        rest.push_back(rows[0]);
        EXPECT_EQ(h.rows(), rest);

        while (!h.empty()) h.pop_front();
        EXPECT_TRUE(h.rows().empty());
    }
}

TEST(AssignmentHistory, RejectsRowsOfDifferentLength) {
    AssignmentHistory h;
    h.push_back({1, 2, 3});
    EXPECT_THROW(h.push_back({1, 2}), std::invalid_argument);
}

TEST(AssignmentHistory, LifespanMatchesRowBasedComputation) {
    for (unsigned seed : {1u, 2u, 3u}) {
        // Few guids that come and go, so streaks break at different depths.
        auto rows = random_rows(20, 300, 30, seed);
        EXPECT_EQ(baysor::estimate_component_lifespan(AssignmentHistory(rows)),
                  reference_lifespan(rows)) << "seed " << seed;
    }
    EXPECT_TRUE(baysor::estimate_component_lifespan(AssignmentHistory()).empty());
}

TEST(AssignmentHistory, HistoryVoteMatchesRowBasedComputation) {
    // Guid 0..6 occur in the history; guids 2 and 5 are not current, so they
    // are ignored; many ties exercise the hash-map iteration-order tie-break.
    const std::vector<int> current = {1, 3, 4, 6};
    for (int n_threads : {1, 4}) {
        PoolSizeGuard guard(n_threads);
        for (unsigned seed : {11u, 12u}) {
            const int n = 20000;
            auto rows = random_rows(10, n, 7, seed);
            auto data = data_with_components(n, current);
            data.assignment_history = AssignmentHistory(rows);

            auto [reassign, frac] = baysor::estimate_assignment_by_history(data);
            auto [ref_reassign, ref_frac] = reference_vote(rows, current);
            EXPECT_EQ(reassign, ref_reassign) << "threads " << n_threads << " seed " << seed;
            EXPECT_EQ(frac, ref_frac) << "threads " << n_threads << " seed " << seed;
        }
    }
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
            data.assignment_history = baysor::AssignmentHistory<IdxT>(rows);
            // A current assignment and filled loop scratch, as at the end of the loop.
            data.assignment = rows.back();
            data.workspace.new_assignment.assign(n, 3);
            data.workspace.mol_pos.assign(n, IdxT{7});
            data.workspace.ids_by_comp.offsets = {0, n};
            data.workspace.ids_by_comp.ids.assign(n, IdxT{1});

            const auto [full_reassign, full_frac] = baysor::estimate_assignment_by_history(data);

            data.workspace = decltype(data.workspace)();
            std::vector<int>().swap(data.assignment);
            const auto [reassign, frac] = baysor::estimate_assignment_by_history(data);
            EXPECT_EQ(reassign, full_reassign);
            EXPECT_EQ(frac, full_frac);

            const auto [ref_reassign, ref_frac] = reference_vote(rows, current);
            EXPECT_EQ(reassign, ref_reassign);
            EXPECT_EQ(frac, ref_frac);
        }
    }
}

TEST(AssignmentHistory, HistoryVoteIgnoresAssignmentAndWorkspace) {
    check_vote_without_assignment_and_workspace<baysor::NarrowMoleculeIndex>();
    check_vote_without_assignment_and_workspace<baysor::WideMoleculeIndex>();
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
    // 8 rows -> 7 steps; only the first step changes molecules. The average
    // over the last multiple-of-3 steps (steps 1..6, two whole periods) is 0.
    const int n = 100;
    std::vector<std::vector<int>> rows(8, std::vector<int>(n, 0));
    for (int t = 1; t < 8; ++t) rows[t].assign(n, 1);
    EXPECT_DOUBLE_EQ(baysor::mean_change_frac_period3(AssignmentHistory(rows)), 0.0);

    // Every step changes a quarter of the molecules; 8 rows -> 7 steps, the
    // last 6 of which are averaged. Every whole period changes 3 * 25.
    std::vector<std::vector<int>> toggling(8, std::vector<int>(n, 0));
    for (int t = 1; t < 8; ++t) {
        for (int i = 0; i < 25; ++i) toggling[t][i] = t % 2;
    }
    EXPECT_DOUBLE_EQ(baysor::mean_change_frac_period3(AssignmentHistory(toggling)), 0.25);

    // Fewer than two entries: no change statistic.
    EXPECT_TRUE(std::isnan(baysor::mean_change_frac_period3(AssignmentHistory())));
    AssignmentHistory one;
    one.push_back({1, 0, 0});
    EXPECT_TRUE(std::isnan(baysor::mean_change_frac_period3(one)));
}

TEST(BmmStability, CellCountDriftUsesTheRequestedLookback) {
    std::vector<std::unordered_map<int, int>> trace;
    for (int i = 0; i <= 150; ++i) trace.push_back({{1, 1}, {2, i}});
    int n_cells_end = -1;
    const double drift = baysor::cell_count_drift(trace, /*min_molecules_display=*/2,
                                                  /*lookback=*/100, &n_cells_end);
    EXPECT_EQ(n_cells_end, 150);
    EXPECT_DOUBLE_EQ(drift, 100.0 / 150.0);
    // A negative/zero lookback and a trace without a second entry give no drift.
    EXPECT_TRUE(std::isnan(baysor::cell_count_drift(trace, 2, 0, nullptr)));
    std::vector<std::unordered_map<int, int>> one;
    one.push_back({{2, 5}});
    EXPECT_TRUE(std::isnan(baysor::cell_count_drift(one, 2, 100, nullptr)));
}

TEST(BmmStability, EstimateCombinesHistoryAndTrace) {
    std::vector<std::vector<int>> rows(11, std::vector<int>(40, 0));
    std::vector<std::unordered_map<int, int>> trace;
    for (int i = 0; i < 60; ++i) trace.push_back({{2, 10 + i}});
    const auto s = baysor::estimate_stability(AssignmentHistory(rows), trace, /*min_molecules_display=*/2,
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
    std::vector<std::unordered_map<int, int>> trace;
};

PlateauSeries plateau_series(int n, const std::function<double(int)>& change_at,
                             const std::function<int(int)>& cells_at) {
    PlateauSeries s;
    s.trace.push_back({{5, cells_at(0)}, {10, cells_at(0)}});
    for (int it = 1; it <= n; ++it) {
        s.change.push_back(change_at(it));
        s.trace.push_back({{5, cells_at(it) + 7}, {10, cells_at(it)}});
    }
    return s;
}

bool plateau_at(const PlateauSeries& s, int iter) {
    PlateauSeries cut;
    cut.change.assign(s.change.begin(), s.change.begin() + iter);
    cut.trace.assign(s.trace.begin(), s.trace.begin() + iter + 1);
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
    std::vector<std::unordered_map<int, int>> tr(s.trace.begin(), s.trace.begin() + 13);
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
