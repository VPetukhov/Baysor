#pragma once

// Sample statistics shared by the graph, noise and polygon stages.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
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

namespace detail {

/// The quantile `q` (indices into the whole sample) from [first, last), which
/// holds at least the q.hi + 1 smallest values of the sample; reorders it.
inline double select_quantile(double* first, double* last, const QuantileInterpolation& q) {
    double* const lo_it = first + q.lo;
    std::nth_element(first, lo_it, last);
    const double lo = *lo_it;
    if (q.lo == q.hi || q.frac == 0.0) return lo;
    // After nth_element(lo) every later entry is >= lo, so the minimum of the
    // rest is the next order statistic.
    const double hi = *std::min_element(lo_it + 1, last);
    return lo * (1.0 - q.frac) + hi * q.frac;
}

} // namespace detail

/// Linear-interpolated quantile of a sample, reordered instead of sorted: the
/// two order statistics come from nth_element, so the cost is linear (a
/// whole-slide edge list holds billions of distances). 0 for an empty sample.
inline double quantile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    return detail::select_quantile(v.data(), v.data() + v.size(),
                                   quantile_interpolation(static_cast<std::int64_t>(v.size()), p));
}

/// quantile() at p_a and p_b with one copy of the sample: the second
/// selection runs in the part the first one left below its order statistic.
inline std::pair<double, double> quantiles(std::vector<double> v, double p_a, double p_b) {
    if (v.empty()) return {0.0, 0.0};
    const std::int64_t n = static_cast<std::int64_t>(v.size());
    const QuantileInterpolation qa = quantile_interpolation(n, p_a);
    const QuantileInterpolation qb = quantile_interpolation(n, p_b);
    const bool a_first = qa.lo >= qb.lo;
    const QuantileInterpolation& upper = a_first ? qa : qb;
    const QuantileInterpolation& lower = a_first ? qb : qa;
    double* const first = v.data();
    const double u = detail::select_quantile(first, first + n, upper);
    // first[0 .. upper.lo] are now the upper.lo + 1 smallest values.
    const double l = detail::select_quantile(first, lower.hi <= upper.lo ? first + upper.lo + 1 : first + n,
                                             lower);
    return a_first ? std::pair{u, l} : std::pair{l, u};
}

/// The median: quantile() at 0.5 (the mean of the two middle values of an
/// even sample).
inline double median(std::vector<double> v) { return quantile(std::move(v), 0.5); }

/// The upper middle value (index n / 2 of the sorted sample, no
/// interpolation). The sample must not be empty.
inline double upper_median(std::vector<double> v) {
    const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
    std::nth_element(v.begin(), mid, v.end());
    return *mid;
}

/// median() and the normalized median absolute deviation
/// 1.4826 * median(|v - median|) (a consistent estimator of the standard
/// deviation of a normal sample), with one copy of the sample.
inline std::pair<double, double> median_and_mad(std::vector<double> v) {
    if (v.empty()) return {0.0, 0.0};
    double* const first = v.data();
    double* const last = first + v.size();
    const QuantileInterpolation q = quantile_interpolation(static_cast<std::int64_t>(v.size()), 0.5);
    const double med = detail::select_quantile(first, last, q);
    for (double& x : v) x = std::abs(x - med);
    return {med, detail::select_quantile(first, last, q) * 1.4826};
}


/// `m` evenly spaced positions round(i (n - 1) / (m - 1)), i < m, of n items.
inline std::vector<std::size_t> even_subsample(std::size_t n, std::int64_t m) {
    std::vector<std::size_t> positions;
    positions.reserve(static_cast<std::size_t>(std::max<std::int64_t>(m, 0)));
    for (std::int64_t i = 0; i < m; ++i) {
        positions.push_back(static_cast<std::size_t>(std::round(
            static_cast<double>(i) * static_cast<double>(n - 1) /
            static_cast<double>(std::max<std::int64_t>(1, m - 1)))));
    }
    return positions;
}

} // namespace baysor
