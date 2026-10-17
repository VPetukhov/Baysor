#include "baysor/reporting/qc_flags.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace baysor {

namespace {

constexpr const char* FLAG_LOW_CONFIDENCE  = "low_confidence";
constexpr const char* FLAG_MIXED           = "mixed";
constexpr const char* FLAG_SIZE_OUTLIER    = "size_outlier";
constexpr const char* FLAG_SHAPE_OUTLIER   = "shape_outlier";
constexpr const char* FLAG_NEAR_MIN        = "near_min";
constexpr const char* FLAG_PRIOR_SPLIT     = "prior_split";
constexpr const char* FLAG_PRIOR_MERGED    = "prior_merged";

/// Median of a copy; NaN for an empty input.
double median(std::vector<double> values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    const size_t n = values.size();
    std::nth_element(values.begin(), values.begin() + n / 2, values.end());
    double hi = values[n / 2];
    if (n % 2 == 1) return hi;
    // Even length: nth_element left the lower middle at n/2 - 1 only as a
    // maximum of the lower half, so take the max there explicitly.
    double lo = *std::max_element(values.begin(), values.begin() + n / 2);
    return 0.5 * (lo + hi);
}

/// Median absolute deviation around `center`; NaN for an empty input.
double median_abs_deviation(const std::vector<double>& values, double center) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::vector<double> dev;
    dev.reserve(values.size());
    for (double v : values) dev.push_back(std::abs(v - center));
    return median(std::move(dev));
}

/// Median and MAD of log-transformed finite positive values.
struct RobustSpread {
    double median = std::numeric_limits<double>::quiet_NaN();
    double mad = std::numeric_limits<double>::quiet_NaN();
};

RobustSpread robust_spread_of_logs(const std::vector<double>& raw) {
    std::vector<double> logs;
    logs.reserve(raw.size());
    for (double v : raw) {
        if (std::isfinite(v) && v > 0.0) logs.push_back(std::log(v));
    }
    RobustSpread s;
    if (logs.empty()) return s;
    s.median = median(logs);
    s.mad = median_abs_deviation(logs, s.median);
    return s;
}

bool is_outlier(double value, const RobustSpread& spread, double k) {
    if (!std::isfinite(value) || value <= 0.0) return false;
    if (!std::isfinite(spread.median) || !std::isfinite(spread.mad) || spread.mad <= 0.0) {
        return false;
    }
    const double log_value = std::log(value);
    return std::abs(log_value - spread.median) > k * spread.mad;
}

} // namespace

bool qc_options_are_default(const QcOptions& opts) {
    return opts.low_confidence == 0.8 &&
           opts.mixed_max_cluster_frac == 0.6 &&
           opts.outlier_k == 3.0 &&
           opts.near_min_factor == 1.05 &&
           opts.prior_dominant_frac == 0.5 &&
           opts.prior_split_share == 0.5 &&
           opts.prior_merge_frac == 0.25 &&
           opts.separator == ";";
}

std::vector<std::string> compute_qc_flags(
    const std::vector<QcCellStats>& cells,
    const QcOptions& opts,
    int min_molecules_per_cell,
    const std::map<int, long long>& prior_totals,
    QcFlagSummary* summary
) {
    // Dataset-wide global prior label sizes; fall back to the sum over cells.
    std::map<int, long long> totals = prior_totals;
    if (totals.empty()) {
        for (const auto& cell : cells) {
            for (const auto& [label, count] : cell.prior_counts) {
                if (label > 0 && count > 0) totals[label] += count;
            }
        }
    } else {
        // Make sure labels that only appear in cells are counted even if the
        // caller passed an incomplete map.
        for (const auto& cell : cells) {
            for (const auto& [label, count] : cell.prior_counts) {
                if (label > 0 && count > 0 && totals.count(label) == 0) {
                    totals[label] += count;
                }
            }
        }
    }

    std::vector<double> areas;
    std::vector<double> elongations;
    areas.reserve(cells.size());
    elongations.reserve(cells.size());
    for (const auto& cell : cells) {
        areas.push_back(cell.area);
        elongations.push_back(cell.elongation);
    }
    const RobustSpread area_spread = robust_spread_of_logs(areas);
    const RobustSpread shape_spread = robust_spread_of_logs(elongations);

    std::vector<std::string> flags(cells.size());
    if (summary) *summary = QcFlagSummary{};
    if (summary) summary->n_cells = static_cast<int>(cells.size());

    for (size_t i = 0; i < cells.size(); ++i) {
        const QcCellStats& cell = cells[i];
        std::vector<std::string> cell_flags;

        if (std::isfinite(cell.avg_assignment_confidence) &&
            cell.avg_assignment_confidence < opts.low_confidence) {
            cell_flags.emplace_back(FLAG_LOW_CONFIDENCE);
        }

        if (std::isfinite(cell.max_cluster_frac) &&
            cell.max_cluster_frac < opts.mixed_max_cluster_frac) {
            cell_flags.emplace_back(FLAG_MIXED);
        }

        if (is_outlier(cell.area, area_spread, opts.outlier_k)) {
            cell_flags.emplace_back(FLAG_SIZE_OUTLIER);
        }

        if (is_outlier(cell.elongation, shape_spread, opts.outlier_k)) {
            cell_flags.emplace_back(FLAG_SHAPE_OUTLIER);
        }

        if (min_molecules_per_cell > 0 &&
            cell.n_transcripts <= opts.near_min_factor * min_molecules_per_cell) {
            cell_flags.emplace_back(FLAG_NEAR_MIN);
        }

        if (cell.n_transcripts > 0 && !cell.prior_counts.empty()) {
            // Dominant prior label.
            int dominant_label = 0;
            int dominant_count = 0;
            for (const auto& [label, count] : cell.prior_counts) {
                if (label > 0 && count > dominant_count) {
                    dominant_count = count;
                    dominant_label = label;
                }
            }
            const double dominant_frac =
                static_cast<double>(dominant_count) / static_cast<double>(cell.n_transcripts);

            if (dominant_label > 0 && dominant_frac >= opts.prior_dominant_frac) {
                const auto total_it = totals.find(dominant_label);
                const long long label_total = (total_it == totals.end()) ? 0 : total_it->second;
                if (label_total > 0 &&
                    static_cast<double>(dominant_count) / static_cast<double>(label_total) <
                        opts.prior_split_share) {
                    cell_flags.emplace_back(FLAG_PRIOR_SPLIT);
                }
            }

            int merged_labels = 0;
            for (const auto& [label, count] : cell.prior_counts) {
                if (label <= 0 || count <= 0) continue;
                if (static_cast<double>(count) / static_cast<double>(cell.n_transcripts) >=
                    opts.prior_merge_frac) {
                    ++merged_labels;
                }
            }
            if (merged_labels >= 2) {
                cell_flags.emplace_back(FLAG_PRIOR_MERGED);
            }
        }

        if (cell_flags.empty()) {
            flags[i].clear();
        } else {
            std::ostringstream joined;
            for (size_t f = 0; f < cell_flags.size(); ++f) {
                if (f > 0) joined << opts.separator;
                joined << cell_flags[f];
            }
            flags[i] = joined.str();
        }

        if (summary) {
            if (!cell_flags.empty()) ++summary->n_flagged_cells;
            for (const auto& flag : cell_flags) ++summary->per_flag[flag];
        }
    }

    return flags;
}

} // namespace baysor
