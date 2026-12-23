#include "baysor/data_loading/min_molecules.h"

#include "baysor/data_loading/dataset_checks.h"
#include "baysor/utils/general.h"
#include "baysor/utils/strings.h"

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace baysor {

namespace {

std::int64_t floor_div(std::int64_t v, std::int64_t d) {
    const std::int64_t q = v / d;
    return (v % d != 0 && ((v < 0) != (d < 0))) ? q - 1 : q;
}

/// numpy's median: the middle value, or the mean of the two middle values.
double median_of(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    if (n % 2 == 1) return values[n / 2];
    return (values[n / 2 - 1] + values[n / 2]) / 2.0;
}

/// The count the median molecule sees: the molecule-weighted median of the
/// non-empty block counts (the first count whose cumulative molecules reach
/// half of all molecules).
std::uint64_t molecule_weighted_median(std::vector<std::uint64_t> counts) {
    std::sort(counts.begin(), counts.end());
    std::uint64_t total = 0;
    for (const std::uint64_t c : counts) total += c;
    const double half = 0.5 * static_cast<double>(total);
    std::uint64_t cumulative = 0;
    for (const std::uint64_t c : counts) {
        cumulative += c;
        if (static_cast<double>(cumulative) >= half) return c;
    }
    return counts.empty() ? 0 : counts.back();
}

std::string format_n(double n) { return fmt::format("{:.1f}", n); }

}  // namespace

int parse_min_molecules_spec(const std::string& spec_raw) {
    std::string spec = to_lower(spec_raw);
    spec.erase(0, spec.find_first_not_of(" \t"));
    spec.erase(spec.find_last_not_of(" \t") + 1);
    if (spec == "auto") return kMinMoleculesAuto;
    errno = 0;
    char* end = nullptr;
    const long long value = std::strtoll(spec.c_str(), &end, 10);
    if (spec.empty() || end == nullptr || *end != '\0' || errno == ERANGE ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("invalid -m / min_molecules_per_cell value '" + spec_raw +
                                    "': expected a positive integer or \"auto\"");
    }
    return value > 0 ? static_cast<int>(value) : 0;
}

std::string min_molecules_spec_string(int min_molecules_per_cell) {
    return is_auto_min_molecules(min_molecules_per_cell) ? std::string("auto")
                                                         : std::to_string(min_molecules_per_cell);
}

double density_counter_cell(double scale) { return 0.5 * (scale * std::sqrt(kPi)); }

template <class Count>
double density_cell_molecules(const CountGrid<Count>& grid, double scale) {
    if (!(scale > 0) || grid.counts.empty() || grid.nx <= 0 || grid.ny <= 0) return 0.0;
    const double side = scale * std::sqrt(kPi);
    const double cell = grid.bin_size();
    const std::int64_t k = std::max<std::int64_t>(1, std::llround(side / cell));
    const double block = static_cast<double>(k) * cell;
    double sum = 0.0;
    for (const std::int64_t offset : {std::int64_t{0}, k / 2}) {
        const std::int64_t bx0 = floor_div(grid.origin_x + offset, k);
        const std::int64_t by0 = floor_div(grid.origin_y + offset, k);
        const std::int64_t bw = floor_div(grid.origin_x + grid.nx - 1 + offset, k) - bx0 + 1;
        const std::int64_t bh = floor_div(grid.origin_y + grid.ny - 1 + offset, k) - by0 + 1;
        std::vector<std::uint64_t> blocks(static_cast<std::size_t>(bw * bh), 0);
        for (std::int64_t j = 0; j < grid.ny; ++j) {
            const std::int64_t bj = floor_div(grid.origin_y + j + offset, k) - by0;
            for (std::int64_t i = 0; i < grid.nx; ++i) {
                const Count c = grid.counts[static_cast<std::size_t>(j * grid.nx + i)];
                if (c <= 0) continue;
                const std::int64_t bi = floor_div(grid.origin_x + i + offset, k) - bx0;
                blocks[static_cast<std::size_t>(bj * bw + bi)] += static_cast<std::uint64_t>(c);
            }
        }
        blocks.erase(std::remove(blocks.begin(), blocks.end(), std::uint64_t{0}), blocks.end());
        sum += static_cast<double>(molecule_weighted_median(std::move(blocks)));
    }
    double n = sum / 2.0;
    if (block != side) n *= (side / block) * (side / block);
    return n;
}

template double density_cell_molecules(const CountGrid<std::uint32_t>&, double);
template double density_cell_molecules(const CountGrid<std::int64_t>&, double);

MinMoleculesEstimate estimate_min_molecules(double scale, double n_density, bool density_exact,
                                            bool has_prior,
                                            const std::vector<PriorSegmentMoments>& segments) {
    MinMoleculesEstimate e;
    if (!(scale > 0) || !std::isfinite(scale)) return e;
    e.computed = true;
    e.scale = scale;
    e.n_density = n_density;
    e.density_exact = density_exact;
    e.has_prior = has_prior;
    if (has_prior) {
        std::vector<double> scaled, radii;
        scaled.reserve(segments.size());
        radii.reserve(segments.size());
        for (const PriorSegmentMoments& s : segments) {
            if (s.n < static_cast<double>(kMinMoleculesSegmentSize)) continue;
            // A uniform disc of radius r has the variance r^2 / 4 per axis.
            const double r = std::max(std::sqrt(2.0 * s.var), 1e-6);
            const double q = scale / r;
            radii.push_back(r);
            scaled.push_back(s.n * (q * q));
        }
        e.prior_segments = static_cast<std::int64_t>(scaled.size());
        if (!scaled.empty()) {
            e.n_prior = median_of(std::move(scaled));
            e.prior_radius = median_of(std::move(radii));
        }
    }
    if (has_prior && e.prior_segments >= kMinMoleculesPriorSegments) {
        e.method = "prior";
        e.n = e.n_prior;
        const double ratio = e.n / std::max(n_density, 1e-9);
        if (ratio > kMinMoleculesDisagreement || ratio < 1.0 / kMinMoleculesDisagreement) {
            e.warnings.push_back(fmt::format(
                "the prior-based and the density-based estimates differ by more than {:g}x "
                "(N = {} from the prior segments, {} from the molecule density): the prior "
                "may not represent the tissue. The prior-based value is used; set -m to "
                "override it.",
                kMinMoleculesDisagreement, format_n(e.n), format_n(n_density)));
        }
        if (e.prior_radius > kMinMoleculesSegmentRadius * scale) {
            e.warnings.push_back(fmt::format(
                "the prior segments (median radius {:.2f}) are more than {:g}x the scale {:.4g}: "
                "the scale and the prior describe different objects; check --scale.",
                e.prior_radius, kMinMoleculesSegmentRadius, scale));
        }
    } else {
        e.method = "density";
        e.n = n_density;
    }
    // Python's round(): half to even (the default rounding mode).
    const double rounded = std::nearbyint(kMinMoleculesFactor * e.n);
    const int m = rounded > static_cast<double>(std::numeric_limits<int>::max())
        ? std::numeric_limits<int>::max() : static_cast<int>(rounded);
    if (m < kMinMoleculesLow) {
        e.warnings.push_back(fmt::format(
            "only {} molecules per cell-sized area (a disc of radius {:.4g}): sparse data or a "
            "scale that is too small.",
            format_n(e.n), scale));
    }
    e.m = std::max(m, kMinMoleculesFloor);
    return e;
}

std::string min_molecules_summary(const MinMoleculesEstimate& e) {
    if (!e.computed) return "-m auto: not estimated (no scale)";
    std::string s = fmt::format(
        "min_molecules_per_cell = {} = max({}, round({:g} x N)), N = {} molecules per cell of "
        "radius {:.4g}, method {}",
        e.m, kMinMoleculesFloor, kMinMoleculesFactor, format_n(e.n), e.scale, e.method);
    if (e.method == "prior") {
        s += fmt::format(" (the median over {} prior segments of at least {} molecules; the "
                         "density method gives N = {})",
                         format_count(e.prior_segments), kMinMoleculesSegmentSize,
                         format_n(e.n_density));
    } else {
        s += fmt::format(" (the molecules in a disc of radius {:.4g} around the median molecule",
                         e.scale);
        if (!e.density_exact) s += ", from the coarse grid of the tissue-section pass";
        if (e.has_prior) {
            s += fmt::format("; the prior has {} segments of at least {} molecules, fewer than {}",
                             format_count(e.prior_segments), kMinMoleculesSegmentSize,
                             kMinMoleculesPriorSegments);
        }
        s += ")";
    }
    if (e.scale_cutoff_max > 0) {
        s += e.scale_cutoff_min == e.scale_cutoff_max
            ? fmt::format("; the scale from the prior segments of at least {} molecules",
                          e.scale_cutoff_max)
            : fmt::format("; the scale from the prior segments of at least {} to {} molecules "
                          "(per section)", e.scale_cutoff_min, e.scale_cutoff_max);
    }
    return s;
}

nlohmann::json min_molecules_json(const MinMoleculesEstimate& e) {
    nlohmann::json j;
    j["value"] = e.m;
    j["mode"] = e.automatic ? "auto" : "explicit";
    j["method"] = e.method;
    j["N"] = e.n;
    j["scale"] = e.scale;
    j["N_density"] = e.n_density;
    j["density_exact"] = e.density_exact;
    if (e.has_prior) {
        j["prior_segments"] = e.prior_segments;
        if (e.prior_segments > 0) {
            j["N_prior"] = e.n_prior;
            j["prior_segment_radius"] = e.prior_radius;
        }
    }
    if (e.scale_cutoff_max > 0) {
        j["scale_segment_cutoff"] = e.scale_cutoff_min == e.scale_cutoff_max
            ? nlohmann::json(e.scale_cutoff_max)
            : nlohmann::json::array({e.scale_cutoff_min, e.scale_cutoff_max});
    }
    j["warnings"] = e.warnings;
    return j;
}

void apply_min_molecules(RunOptions& opts, const MinMoleculesEstimate& estimate) {
    if (!is_auto_min_molecules(opts.molecules.min_molecules_per_cell) || !estimate.computed) return;
    const int m = estimate.m;
    opts.molecules.min_molecules_per_cell = m;
    if (opts.molecules.confidence_nn_id == 0) {
        opts.molecules.confidence_nn_id = default_param_value("confidence_nn_id", m);
    }
    if (opts.prior.type != PriorInputType::None && opts.prior.min_molecules_per_segment == 0) {
        opts.prior.min_molecules_per_segment = default_param_value("min_molecules_per_segment", m);
    }
}

MinMoleculesEstimate estimate_min_molecules_of_points(const std::vector<double>& x,
                                                      const std::vector<double>& y,
                                                      double scale) {
    if (!(scale > 0) || !std::isfinite(scale)) return {};
    FineGridBuilder counter(density_counter_cell(scale), kMinMoleculesDensityMaxBins);
    const std::size_t n = std::min(x.size(), y.size());
    for (std::size_t i = 0; i < n; ++i) counter.add(x[i], y[i]);
    const FineGrid grid = counter.finish();
    return estimate_min_molecules(scale, density_cell_molecules(grid, scale), grid.level == 0,
                                  /*has_prior=*/false, {});
}

void log_min_molecules(const MinMoleculesEstimate& estimate, int min_molecules_per_cell) {
    if (!estimate.computed) return;
    if (estimate.automatic) {
        spdlog::info("-m auto: {}.", min_molecules_summary(estimate));
        for (const auto& w : estimate.warnings) spdlog::warn("-m auto: {}", w);
        return;
    }
    spdlog::info("-m {} given; the data suggest -m auto = {} (N = {} molecules per cell of "
                 "radius {:.4g}, method {}).",
                 min_molecules_per_cell, estimate.m, format_n(estimate.n), estimate.scale,
                 estimate.method);
    warn_about_min_molecules(min_molecules_per_cell, estimate);
}

}  // namespace baysor
