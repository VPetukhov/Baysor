#include "baysor/reporting/qc_flags.h"

#include <cmath>

namespace baysor {

std::vector<const char*> qc_flags_of_cell(const QcCellStats& cell,
                                          const std::map<int, long long>& totals) {
    std::vector<const char*> cell_flags;

    // Prior shares: dominant label and the number of labels that each
    // supply at least prior_merge_frac of the cell. A tie goes to the
    // smallest label, as the documented recipe and the chunked path do.
    int dominant_label = 0;
    int dominant_count = 0;
    int merged_labels = 0;
    if (cell.n_transcripts > 0) {
        for (const auto& [label, count] : cell.prior_counts) {
            if (label <= 0 || count <= 0) continue;
            if (count > dominant_count || (count == dominant_count && label < dominant_label)) {
                dominant_count = count;
                dominant_label = label;
            }
            if (static_cast<double>(count) / static_cast<double>(cell.n_transcripts) >=
                kQcPriorMergeFrac) {
                ++merged_labels;
            }
        }
    }

    // --- fragment-type flags ---
    if (dominant_label > 0 &&
        static_cast<double>(dominant_count) / static_cast<double>(cell.n_transcripts) >=
            kQcPriorDominantFrac) {
        const auto total_it = totals.find(dominant_label);
        const long long label_total = (total_it == totals.end()) ? 0 : total_it->second;
        if (label_total > 0 &&
            static_cast<double>(dominant_count) / static_cast<double>(label_total) <
                kQcPriorSplitShare) {
            cell_flags.push_back(kQcFlagFragmentPrior);
        }
    }

    if (std::isfinite(cell.avg_assignment_confidence) &&
        cell.avg_assignment_confidence < kQcUnstableConfidence) {
        cell_flags.push_back(kQcFlagFragmentUnstable);
    }

    // --- merge / contamination-type flags ---
    if (merged_labels >= 2) {
        cell_flags.push_back(kQcFlagMergedPrior);
    }

    if (cell.second_cluster_count >= 0 && cell.n_transcripts > 0 &&
        cell.second_cluster_count >= kQcAdmixedMinMolecules &&
        static_cast<double>(cell.second_cluster_count) /
                static_cast<double>(cell.n_transcripts) >= kQcAdmixedClusterFrac) {
        cell_flags.push_back(kQcFlagAdmixed);
    }
    return cell_flags;
}

std::string qc_flag_string(const std::vector<const char*>& flags) {
    std::string joined;
    for (const char* flag : flags) {
        if (!joined.empty()) joined += kQcSeparator;
        joined += flag;
    }
    return joined;
}

void add_to_summary(QcFlagSummary* summary, const std::vector<const char*>& flags) {
    if (summary == nullptr) return;
    if (!flags.empty()) ++summary->n_flagged_cells;
    for (const char* flag : flags) ++summary->per_flag[flag];
}

} // namespace baysor
