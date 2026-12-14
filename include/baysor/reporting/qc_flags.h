#pragma once

#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

/// Thresholds for the flags. All flags are computed from statistics Baysor
/// already produces, so they never change segmentation. The values are fixed:
/// the flags are computed after the run from the molecule table and the cell
/// statistics, so a different threshold is a post-processing recipe (see
/// docs/output_files.md) rather than an option.
inline constexpr double kQcPriorDominantFrac = 0.5;
inline constexpr double kQcPriorSplitShare = 0.5;
/// `fragment_unstable`: avg_assignment_confidence below this value.
inline constexpr double kQcUnstableConfidence = 0.7;
/// `merged_prior`: two or more prior labels each supply at least this
/// share of the cell's molecules.
inline constexpr double kQcPriorMergeFrac = 0.2;
/// `admixed`: the second most frequent molecule cluster holds at least
/// this share of the cell's molecules ...
inline constexpr double kQcAdmixedClusterFrac = 0.3;
/// ... and at least this many molecules.
inline constexpr int kQcAdmixedMinMolecules = 10;
/// Separator used to join flag names in the `qc_flags` column.
inline constexpr const char* kQcSeparator = ";";

/// Flag names, in the order they appear in the `qc_flags` column. The
/// `fragment_*` flags mark over-segmentation (the cell is a piece of a larger
/// cell); `merged_prior` and `admixed` mark under-segmentation or
/// contamination (the cell holds molecules of more than one cell).
inline constexpr const char* QC_FLAG_FRAGMENT_PRIOR    = "fragment_prior";
inline constexpr const char* QC_FLAG_FRAGMENT_UNSTABLE = "fragment_unstable";
inline constexpr const char* QC_FLAG_MERGED_PRIOR      = "merged_prior";
inline constexpr const char* QC_FLAG_ADMIXED           = "admixed";

/// Per-cell inputs for the QC flag rules. All statistics already exist in the
/// cell-stats pipeline; this struct only repackages them so the rules can be
/// unit-tested on synthetic cells.
struct QcCellStats {
    int n_transcripts = 0;

    /// Mean assignment stability; NaN when the run stores no history.
    double avg_assignment_confidence = std::numeric_limits<double>::quiet_NaN();
    /// Number of the cell's molecules in its second most frequent molecule
    /// cluster (0 for a single-cluster cell); -1 when molecule clustering did
    /// not run.
    int second_cluster_count = -1;

    /// (prior label, molecule count) pairs for labels > 0; ties for the
    /// dominant label are broken by the smallest label.
    std::vector<std::pair<int, int>> prior_counts;
};

/// Per-run flag counts for the log summary.
struct QcFlagSummary {
    int n_cells = 0;
    int n_flagged_cells = 0;
    std::map<std::string, int> per_flag;  ///< flag -> number of flagged cells
};

/// The dataset-wide prior label totals the flag rules compare against: the
/// `prior_totals` given (the piece's core-row counts) plus, for every label a
/// cell carries but `prior_totals` does not know, the sum over `cells` (the
/// documented fallback).
std::map<int, long long> qc_prior_label_totals(
    const std::vector<QcCellStats>& cells,
    const std::map<int, long long>& prior_totals);

/// The same from the cells' label sums, which a streaming caller accumulates
/// without holding the cells (a label already in `prior_totals` keeps its
/// value).
std::map<int, long long> qc_prior_label_totals(
    const std::map<int, long long>& cell_sums,
    const std::map<int, long long>& prior_totals);

/// The flags of one cell against `totals` (a `qc_prior_label_totals()` map),
/// in the order of the flag constants above.
std::vector<const char*> qc_flags_of_cell(const QcCellStats& cell,
                                          const std::map<int, long long>& totals);

/// The `qc_flags` column value of one cell: the flags joined by `kQcSeparator`
/// (empty for a clean cell).
std::string qc_flag_string(const std::vector<const char*>& flags);

/// Count one cell's flags into the run's summary (the one place that turns a
/// cell's flags into `n_flagged_cells` and `per_flag`).
void add_to_summary(QcFlagSummary* summary, const std::vector<const char*>& flags);

/// Compute the `qc_flags` string for each cell (empty when the cell is clean).
/// The thresholds are the fixed `kQc*` constants above, so the
/// documented pandas recipe can reproduce this function exactly.
///
/// \param cells            one entry per final cell, in output order
/// \param prior_totals     global molecule count per prior label (labels > 0);
///                         when empty, totals are summed from `cells` instead
/// \param summary          optional; receives per-flag counts
std::vector<std::string> compute_qc_flags(
    const std::vector<QcCellStats>& cells,
    const std::map<int, long long>& prior_totals,
    QcFlagSummary* summary = nullptr);

} // namespace baysor
