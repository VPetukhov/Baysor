#include "baysor/data_loading/dataset_checks.h"

#include "baysor/data_loading/data.h"
#include "baysor/utils/general.h"

#include <spdlog/spdlog.h>
#include <fmt/format.h>

#include <cstdio>
#include <sstream>
#include <string>

namespace baysor {

PriorFigures count_active_prior_labels(const std::vector<std::int64_t>& per_label,
                                       int min_molecules_per_segment,
                                       std::int64_t total) {
    PriorFigures figures;
    figures.total = total;
    for (const std::int64_t count : per_label) {
        if (count <= 0) continue;
        if (min_molecules_per_segment > 0 && count < min_molecules_per_segment) continue;
        figures.labelled += count;
        ++figures.segments;
    }
    return figures;
}

std::string format_molecule_bbox(const MoleculeBox& box, bool include_z) {
    if (!box.valid) return {};
    std::ostringstream bbox;
    bbox << ", molecule bbox x=[" << fmt::format("{:.4g}", box.x_min) << ", "
         << fmt::format("{:.4g}", box.x_max) << "], y=[" << fmt::format("{:.4g}", box.y_min)
         << ", " << fmt::format("{:.4g}", box.y_max) << "]";
    if (include_z) bbox << ", z=[" << box.z_min << ", " << box.z_max << "]";
    return bbox.str();
}

void log_prior_diagnostics(PriorInputType type, const PriorFigures& figures,
                           const std::string& extent) {
    const double pct = figures.total > 0
        ? 100.0 * static_cast<double>(figures.labelled) / static_cast<double>(figures.total)
        : 0.0;
    spdlog::info(
        "Prior diagnostics: type={}, segments={}, molecules inside the prior={}/{} "
        "({:.2f}%){}",
        to_string(type), figures.segments, figures.labelled, figures.total, pct, extent);
}

bool check_prior_coverage(const PriorFigures& figures, double scale, bool ignore_input_errors) {
    const bool coverage_low =
        figures.total > 0 &&
        static_cast<double>(figures.labelled) < 0.01 * static_cast<double>(figures.total);
    if (!coverage_low) return false;

    char pct_buf[32];
    std::snprintf(pct_buf, sizeof(pct_buf), "%.2f",
                  100.0 * static_cast<double>(figures.labelled) /
                      static_cast<double>(figures.total));
    std::string msg =
        "Prior segmentation covers only " + std::to_string(figures.labelled) +
        " of " + std::to_string(figures.total) + " molecules (" + pct_buf +
        "%). This usually means the prior and the molecule coordinates use "
        "different units (um vs pixels) or a different origin. Check the prior "
        "file, or pass --ignore-input-errors to continue with this prior anyway.";
    if (scale <= 0) {
        msg = "Scale could not be determined. " + msg;
    }
    if (!ignore_input_errors) {
        throw InputValidationError(msg);
    }
    spdlog::warn("{}", msg);
    return true;
}

void warn_about_scale(double scale, double median_signal_nn) {
    if (median_signal_nn > 0 && scale > 0) {
        const double ratio = scale / median_signal_nn;
        if (ratio < 0.3 || ratio > 30.0) {
            spdlog::warn(
                "Scale/unit check: scale={:.4g} is {:.4g}x the median signal nearest-neighbour "
                "distance ({:.4g}). A ratio outside 0.3-30 usually means the scale and the "
                "coordinates use different units (um vs pixels) or the prior is misaligned. "
                "Check --scale and the coordinate units.",
                scale, ratio, median_signal_nn);
        }
    }
}

void warn_about_min_molecules(int min_molecules_per_cell, const MinMoleculesEstimate& estimate) {
    if (!estimate.computed || estimate.automatic || min_molecules_per_cell <= 0) return;
    const double expected = kMinMoleculesFactor * estimate.n;
    if (!(expected > 0)) return;
    const double ratio = static_cast<double>(min_molecules_per_cell) / expected;
    if (ratio <= kMinMoleculesDisagreement && ratio >= 1.0 / kMinMoleculesDisagreement) return;
    spdlog::warn(
        "Scale/parameter check: -m {} is {:.3g}x the {:g} x N = {:.1f} the data suggest (N = "
        "{:.1f} molecules per cell of radius {:.4g}, method {}). {}",
        min_molecules_per_cell, ratio, kMinMoleculesFactor, expected, estimate.n, estimate.scale,
        estimate.method,
        ratio > 1.0
            ? "Many real cells may fall below -m (they stay in the output as small cells) and "
              "the run starts with few cells; check -m and the scale, or use -m auto."
            : "The run starts with many cells and keeps many small fragments; check -m and the "
              "scale, or use -m auto.");
}

} // namespace baysor
