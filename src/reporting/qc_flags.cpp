#include "baysor/reporting/qc_flags.h"

#include <cmath>
#include <sstream>

namespace baysor {

bool qc_options_are_default(const QcOptions& opts) {
    const QcOptions def;
    return opts.prior_dominant_frac == def.prior_dominant_frac &&
           opts.prior_split_share == def.prior_split_share &&
           opts.unstable_confidence == def.unstable_confidence &&
           opts.prior_merge_frac == def.prior_merge_frac &&
           opts.admixed_cluster_frac == def.admixed_cluster_frac &&
           opts.admixed_min_molecules == def.admixed_min_molecules &&
           opts.separator == def.separator;
}

std::vector<std::string> compute_qc_flags(
    const std::vector<QcCellStats>& cells,
    const QcOptions& opts,
    const std::map<int, long long>& prior_totals,
    QcFlagSummary* summary
) {
    // Dataset-wide prior label sizes; labels missing from `prior_totals` (or
    // all labels, when it is empty) are summed over the cells instead.
    std::map<int, long long> totals = prior_totals;
    std::map<int, long long> cell_sums;
    for (const auto& cell : cells) {
        for (const auto& [label, count] : cell.prior_counts) {
            if (label > 0 && count > 0) cell_sums[label] += count;
        }
    }
    for (const auto& [label, sum] : cell_sums) {
        if (totals.count(label) == 0) totals[label] = sum;
    }

    std::vector<std::string> flags(cells.size());
    if (summary) {
        *summary = QcFlagSummary{};
        summary->n_cells = static_cast<int>(cells.size());
    }

    for (size_t i = 0; i < cells.size(); ++i) {
        const QcCellStats& cell = cells[i];
        std::vector<const char*> cell_flags;

        // Prior shares: dominant label and the number of labels that each
        // supply at least prior_merge_frac of the cell.
        int dominant_label = 0;
        int dominant_count = 0;
        int merged_labels = 0;
        if (cell.n_transcripts > 0) {
            for (const auto& [label, count] : cell.prior_counts) {
                if (label <= 0 || count <= 0) continue;
                if (count > dominant_count) {
                    dominant_count = count;
                    dominant_label = label;
                }
                if (static_cast<double>(count) / static_cast<double>(cell.n_transcripts) >=
                    opts.prior_merge_frac) {
                    ++merged_labels;
                }
            }
        }

        // --- fragment-type flags ---
        if (dominant_label > 0 &&
            static_cast<double>(dominant_count) / static_cast<double>(cell.n_transcripts) >=
                opts.prior_dominant_frac) {
            const auto total_it = totals.find(dominant_label);
            const long long label_total = (total_it == totals.end()) ? 0 : total_it->second;
            if (label_total > 0 &&
                static_cast<double>(dominant_count) / static_cast<double>(label_total) <
                    opts.prior_split_share) {
                cell_flags.push_back(QC_FLAG_FRAGMENT_PRIOR);
            }
        }

        if (std::isfinite(cell.avg_assignment_confidence) &&
            cell.avg_assignment_confidence < opts.unstable_confidence) {
            cell_flags.push_back(QC_FLAG_FRAGMENT_UNSTABLE);
        }

        // --- merge / contamination-type flags ---
        if (merged_labels >= 2) {
            cell_flags.push_back(QC_FLAG_MERGED_PRIOR);
        }

        if (cell.second_cluster_count >= 0 && cell.n_transcripts > 0 &&
            cell.second_cluster_count >= opts.admixed_min_molecules &&
            static_cast<double>(cell.second_cluster_count) /
                    static_cast<double>(cell.n_transcripts) >= opts.admixed_cluster_frac) {
            cell_flags.push_back(QC_FLAG_ADMIXED);
        }

        if (!cell_flags.empty()) {
            std::ostringstream joined;
            for (size_t f = 0; f < cell_flags.size(); ++f) {
                if (f > 0) joined << opts.separator;
                joined << cell_flags[f];
            }
            flags[i] = joined.str();
        }

        if (summary) {
            if (!cell_flags.empty()) ++summary->n_flagged_cells;
            for (const char* flag : cell_flags) ++summary->per_flag[flag];
        }
    }

    return flags;
}

} // namespace baysor
