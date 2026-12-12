#pragma once

// Sample statistics shared by the graph, noise and polygon stages.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace baysor {

/// Linear-interpolation indices of the p-quantile of a sample with `n`
/// entries: the value is vals[lo] * (1 - frac) + vals[hi] * frac. 64-bit, so a
/// per-molecule vector (the edge lengths) works above 2^31 entries; tested
/// without allocating (see SizeLimits.NoiseQuantileIndexAboveInt32).
struct QuantileInterpolation {
    std::int64_t lo = 0;
    std::int64_t hi = 0;
    double frac = 0.0;
};

inline QuantileInterpolation quantile_interpolation(std::int64_t n, double p) {
    QuantileInterpolation out;
    if (n <= 1) return out;
    const double idx = p * static_cast<double>(n - 1);
    out.lo = std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor(idx)), 0, n - 1);
    out.hi = std::min(out.lo + 1, n - 1);
    out.frac = idx - static_cast<double>(out.lo);
    return out;
}

/// Linear-interpolated quantile of a sample, reordered instead of sorted: the
/// two order statistics come from nth_element, so the cost is linear (a
/// whole-slide edge list holds billions of distances).
inline double quantile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    const QuantileInterpolation q =
        quantile_interpolation(static_cast<std::int64_t>(v.size()), p);
    const auto lo_it = v.begin() + static_cast<std::ptrdiff_t>(q.lo);
    std::nth_element(v.begin(), lo_it, v.end());
    const double lo = *lo_it;
    if (q.lo == q.hi) return lo;
    // After nth_element(lo) every later entry is >= lo, so the minimum of the
    // rest is the next order statistic.
    const double hi = *std::min_element(lo_it + 1, v.end());
    return lo * (1.0 - q.frac) + hi * q.frac;
}

} // namespace baysor
