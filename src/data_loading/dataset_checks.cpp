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
    figures.labels_read = true;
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
        figures.labels_read && figures.total > 0 &&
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

void warn_about_scale(double scale, double median_signal_nn, std::int64_t n_molecules,
                      const MoleculeExtent& extent, int min_molecules_per_cell) {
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

    if (!extent.known || scale <= 0 || extent.dx <= 0 || extent.dy <= 0) return;
    double cell_volume = 0.0, bbox_volume = 0.0;
    if (extent.is_3d) {
        if (extent.dz <= 0) return;  // no z extent: the density is unknown
        cell_volume = (4.0 / 3.0) * kPi * scale * scale * scale;
        bbox_volume = extent.dx * extent.dy * extent.dz;
    } else {
        cell_volume = kPi * scale * scale;
        bbox_volume = extent.dx * extent.dy;
    }
    if (bbox_volume <= 0) return;
    const double expected = static_cast<double>(n_molecules) * cell_volume / bbox_volume;
    const double m = static_cast<double>(min_molecules_per_cell);
    if (expected < 0.5 * m || expected > 20.0 * m) {
        spdlog::warn(
            "Scale/parameter check: scale={:.4g} and the molecule density imply about "
            "{:.4g} molecules per cell, while -m is {}. {}",
            scale, expected, min_molecules_per_cell,
            expected < 0.5 * m
                ? "Cells will often fall below -m; the scale may be too small."
                : "The scale may be too large (cells merge) or -m too low.");
    }
}

} // namespace baysor
