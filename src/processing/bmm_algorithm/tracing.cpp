#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/utils/docs_links.h"

#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>

namespace baysor {

int vote_window_depth(int n_iters) {
    // Fixed 50-iteration vote window; shorter runs vote over all their
    // iterations. Explicit --iters 500 keeps the historical depth of 50.
    constexpr int kFixedVoteWindow = 50;
    return std::max(1, std::min(kFixedVoteWindow, n_iters));
}

template<int N, class IdxT>
void trace_n_components(BmmData<N, IdxT>& data, int min_molecules_per_cell,
                        const IdsByComponent<IdxT>& ids_by_comp) {
    // Compute unique thresholds: {max(round(0.5*min),1), max(min,1), max(2*min,1), max(5*min,1)}
    std::set<int> thresh_set;
    for (double mult : {0.5, 1.0, 2.0, 5.0}) {
        thresh_set.insert(std::max(static_cast<int>(std::round(mult * min_molecules_per_cell)), 1));
    }

    const int nc = data.n_components();
    std::unordered_map<int, int> entry;
    for (int t : thresh_set) {
        int cnt = 0;
        for (int c = 0; c < nc; ++c) {
            if (ids_by_comp.size(c) >= t) cnt++;
        }
        entry[t] = cnt;
    }

    data.n_components_trace.push_back(std::move(entry));
}

template<int N, class IdxT>
void trace_assignment_history(BmmData<N, IdxT>& data, int assignment_history_depth) {
    if (assignment_history_depth <= 0) return;

    // Global assignment: local 1-based IDs replaced with component GUIDs,
    // pushed after trimming the history to depth - 1 entries
    const std::int64_t n = data.n_molecules();
    auto& history = data.assignment_history;
    history.begin_push(n, static_cast<size_t>(assignment_history_depth));
    parallel_region([&](ParallelRegion& region) {
        history.push_rows(region, n, [&](std::int64_t i) {
            const int a = data.assignment[i];
            return (a > 0) ? data.components[a - 1].guid : 0;
        });
    });
    history.end_push();
}

template<class IdxT>
std::unordered_map<int, int> estimate_component_lifespan(
    const AssignmentHistory<IdxT>& history
) {
    std::unordered_map<int, int> lifespans;
    if (history.empty()) return lifespans;

    // Walk the entries backward from the newest one, keeping the current row
    // and the number of molecules per guid up to date with the deltas.
    std::vector<int> cur = history.back();
    int max_guid = 0;
    for (int g : cur) max_guid = std::max(max_guid, g);
    for (std::size_t t = 0; t + 1 < history.size(); ++t) {
        for (const auto& c : history.changes_after(t)) max_guid = std::max(max_guid, c.value);
    }
    std::vector<int> count(static_cast<size_t>(max_guid) + 1, 0);
    std::vector<int> tracking;  // guids whose streak is still unbroken
    for (int guid : cur) {
        if (count[guid]++ == 0 && guid > 0) {
            lifespans[guid] = 1;
            tracking.push_back(guid);
        }
    }

    // Extend the lifespan only while the consecutive streak is unbroken
    for (int t = static_cast<int>(history.size()) - 2; t >= 0 && !tracking.empty(); --t) {
        for (const auto& c : history.changes_after(t)) {
            --count[cur[c.mol]];
            ++count[c.value];
            cur[c.mol] = c.value;
        }
        tracking.erase(std::remove_if(tracking.begin(), tracking.end(),
                                      [&](int guid) { return count[guid] == 0; }),
                       tracking.end());
        for (int guid : tracking) lifespans[guid]++;
    }
    return lifespans;
}

// ============================================================================
// End-of-run stability diagnostics
// ============================================================================

template<class IdxT>
double mean_change_frac_period3(const AssignmentHistory<IdxT>& history) {
    if (history.size() < 2) return NAN;
    const std::size_t steps = history.size() - 1;
    const std::size_t use = (steps / 3) * 3;
    const std::int64_t n = static_cast<std::int64_t>(history.back().size());
    if (use == 0 || n <= 0) return NAN;

    // The connected-component split runs every 3rd iteration, so the
    // per-iteration change fraction oscillates with period 3. Averaging over
    // a whole number of periods removes the phase bias.
    std::int64_t changed = 0;
    for (std::size_t t = steps - use; t < steps; ++t) {
        changed += static_cast<std::int64_t>(history.changes_after(t).size());
    }
    return static_cast<double>(changed) / (static_cast<double>(use) * static_cast<double>(n));
}

double cell_count_drift(const std::vector<std::unordered_map<int, int>>& trace,
                        int min_molecules_display, int lookback, int* n_cells_end) {
    if (n_cells_end) *n_cells_end = 0;
    if (trace.size() < 2) return NAN;
    const auto& newest = trace.back();
    if (newest.empty()) return NAN;

    // Threshold closest to the requested display threshold (the trace stores a
    // few fixed multiples of it).
    int thr = newest.begin()->first;
    for (const auto& [t, _] : newest) {
        if (std::abs(t - min_molecules_display) < std::abs(thr - min_molecules_display)) thr = t;
    }

    const std::size_t end = trace.size() - 1;
    const std::size_t look = std::min<std::size_t>(
        lookback > 0 ? static_cast<std::size_t>(lookback) : 0, end);
    if (look == 0) return NAN;
    auto count_at = [&](std::size_t i) -> int {
        const auto it = trace[i].find(thr);
        return it == trace[i].end() ? 0 : it->second;
    };
    const int c_end = count_at(end);
    const int c_start = count_at(end - look);
    if (n_cells_end) *n_cells_end = c_end;
    return static_cast<double>(std::abs(c_end - c_start)) / std::max(1, c_end);
}

bool plateau_reached(const std::vector<double>& change_fracs,
                     const std::vector<std::unordered_map<int, int>>& trace,
                     int iter, int min_molecules_display, const PlateauRule& rule) {
    if (iter < rule.min_iter || iter % 3 != 0) return false;
    const int w = rule.change_window;
    if (w <= 0 || static_cast<int>(change_fracs.size()) != iter || iter < 2 * w) return false;
    if (static_cast<int>(trace.size()) <= rule.cell_window) return false;

    // Change fraction: the decrease of the mean over the last window relative
    // to the window before. Both windows are whole split periods, so the
    // period-3 oscillation does not bias the comparison.
    double prev = 0.0, last = 0.0;
    for (int k = iter - 2 * w; k < iter - w; ++k) prev += change_fracs[k];
    for (int k = iter - w; k < iter; ++k) last += change_fracs[k];
    if (prev <= 0.0) return false;
    if ((prev - last) / prev > rule.change_tol) return false;

    // Cell count above the display threshold over the last cell_window iterations.
    const double drift = cell_count_drift(trace, min_molecules_display, rule.cell_window, nullptr);
    return std::isfinite(drift) && drift <= rule.cell_tol;
}

template<class IdxT>
BmmStabilityStats estimate_stability(const AssignmentHistory<IdxT>& history,
                                     const std::vector<std::unordered_map<int, int>>& trace,
                                     int min_molecules_display, int drift_lookback) {
    BmmStabilityStats s;
    s.history_window = static_cast<int>(history.size());
    s.change_frac = mean_change_frac_period3<IdxT>(history);
    if (std::isfinite(s.change_frac)) {
        s.change_iters = static_cast<int>(((history.size() - 1) / 3) * 3);
    }
    s.cell_drift = cell_count_drift(trace, min_molecules_display, drift_lookback, &s.n_cells_end);
    if (std::isfinite(s.cell_drift) && trace.size() >= 2) {
        s.drift_iters = static_cast<int>(std::min<std::size_t>(
            static_cast<std::size_t>(drift_lookback), trace.size() - 1));
    }
    return s;
}

std::string format_reassignment(const BmmStabilityStats& s) {
    if (!s.has_change()) return {};
    return fmt::format(
        "Per-iteration reassignment (sampling noise, averaged over 3-iteration periods): {:.1f}%",
        100.0 * s.change_frac);
}

std::string format_cell_drift(const BmmStabilityStats& s) {
    if (!s.has_drift()) return {};
    const std::string amount = fmt::format("changed by {:.1f}% over the last {} iterations ({} cells)",
                                           100.0 * s.cell_drift, s.drift_iters, s.n_cells_end);
    if (s.cell_drift <= 0.02) return "Cell count stable: " + amount;
    return "Cell count still drifting: " + amount +
           ". This is normal for Baysor's stochastic optimisation; more iterations change the result "
           "but are not expected to improve it (see " + docs_url("run", "choosing-iters") + ")";
}

std::string format_auto_stop(const BmmStabilityStats& s) {
    if (s.plateau_iter < 0) return {};
    if (s.plateau_iter == 0) {
        return fmt::format("--iters auto: no plateau before iteration {}; ran all {} iterations (the cap)",
                           s.iters_cap - s.history_window, s.n_iters_run);
    }
    return fmt::format("--iters auto: plateau reached at iteration {}; stopped after the {}-iteration vote "
                       "window at iteration {} of at most {}",
                       s.plateau_iter, s.history_window, s.n_iters_run, s.iters_cap);
}

template void trace_n_components<2, NarrowMoleculeIndex>(
    BmmData<2, NarrowMoleculeIndex>&, int, const IdsByComponent<NarrowMoleculeIndex>&);
template void trace_n_components<3, NarrowMoleculeIndex>(
    BmmData<3, NarrowMoleculeIndex>&, int, const IdsByComponent<NarrowMoleculeIndex>&);
template void trace_n_components<2, WideMoleculeIndex>(
    BmmData<2, WideMoleculeIndex>&, int, const IdsByComponent<WideMoleculeIndex>&);
template void trace_n_components<3, WideMoleculeIndex>(
    BmmData<3, WideMoleculeIndex>&, int, const IdsByComponent<WideMoleculeIndex>&);
template void trace_assignment_history<2, NarrowMoleculeIndex>(
    BmmData<2, NarrowMoleculeIndex>&, int);
template void trace_assignment_history<3, NarrowMoleculeIndex>(
    BmmData<3, NarrowMoleculeIndex>&, int);
template void trace_assignment_history<2, WideMoleculeIndex>(
    BmmData<2, WideMoleculeIndex>&, int);
template void trace_assignment_history<3, WideMoleculeIndex>(
    BmmData<3, WideMoleculeIndex>&, int);

template std::unordered_map<int, int> estimate_component_lifespan<NarrowMoleculeIndex>(
    const AssignmentHistory<NarrowMoleculeIndex>&);
template std::unordered_map<int, int> estimate_component_lifespan<WideMoleculeIndex>(
    const AssignmentHistory<WideMoleculeIndex>&);
template double mean_change_frac_period3<NarrowMoleculeIndex>(
    const AssignmentHistory<NarrowMoleculeIndex>&);
template double mean_change_frac_period3<WideMoleculeIndex>(
    const AssignmentHistory<WideMoleculeIndex>&);
template BmmStabilityStats estimate_stability<NarrowMoleculeIndex>(
    const AssignmentHistory<NarrowMoleculeIndex>&,
    const std::vector<std::unordered_map<int, int>>&, int, int);
template BmmStabilityStats estimate_stability<WideMoleculeIndex>(
    const AssignmentHistory<WideMoleculeIndex>&,
    const std::vector<std::unordered_map<int, int>>&, int, int);

} // namespace baysor
