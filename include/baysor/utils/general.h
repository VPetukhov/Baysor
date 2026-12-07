#pragma once

#include <vector>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <unordered_map>

#include "baysor/utils/strings.h"
#include "baysor/utils/xoshiro.h"

namespace baysor {

inline constexpr double kPi = 3.141592653589793238462643383279502884;

// --- Fast math inlines (match Julia @fastmath fmax/fmin/fsort) ---
inline double fmax(double a, double b) { return a > b ? a : b; }
inline double fmin(double a, double b) { return a < b ? a : b; }
inline float fmax(float a, float b) { return a > b ? a : b; }
inline float fmin(float a, float b) { return a < b ? a : b; }
inline int imax(int a, int b) { return a > b ? a : b; }
inline int imin(int a, int b) { return a < b ? a : b; }

// --- Memory ---

/// Return freed heap pages to the OS. The pipeline frees large per-molecule
/// arrays at stage boundaries; the allocator otherwise keeps their pages
/// resident and every later stage runs that much higher. A no-op where the
/// allocator has no such call (outside glibc).
void release_free_heap();

// --- Environment ---

/// True when `name` is `1`, `true`, `yes` or `on` (case-insensitive).
inline bool env_flag(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) return false;
    const std::string value = to_lower(raw);
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

// --- Checked buffer sizes ---

/// `width * height` pixels of an image window as std::size_t, without the
/// 32-bit overflow of `width * height` (a 100000 x 100000 mask is 10^10
/// pixels, four times the uint32 range). Throws std::length_error when the
/// product does not fit std::size_t (32-bit builds).
std::size_t image_pixel_count(std::uint32_t width, std::uint32_t height);

/// `a * b` for buffer element counts. Throws std::length_error naming `what`
/// when it does not fit std::size_t; callers can use the result for vector
/// sizes without narrowing.
std::size_t checked_mul(std::size_t a, std::size_t b, const char* what);

// The same guard in 64-bit signed arithmetic; a negative operand throws too.
std::int64_t checked_add_i64(std::int64_t a, std::int64_t b, const char* what);
std::int64_t checked_mul_i64(std::int64_t a, std::int64_t b, const char* what);

// --- Counting / histogramming ---

/// Count occurrences of each value in [1..max_value]. Index 0 of result = count of value 1.
/// If max_value <= 0, it's inferred from the data.
/// If drop_zero is true, zero-valued entries in `values` are silently skipped.
std::vector<int> count_array(const std::vector<int>& values, int max_value = -1, bool drop_zero = false);

/// Count with float weights
std::vector<double> count_array_weighted(const std::vector<int>& values,
                                         const std::vector<double>& weights,
                                         int max_value = -1, bool drop_zero = false);

// --- Group-by / split ---

/// Group indices 0..N-1 by factor[i], returning vector-of-vectors.
/// Result[k] = indices where factor[i] == k+1 (1-based factor values).
/// If drop_zero, factor values of 0 are skipped.
/// Group the positions [0, factor.size()) by their `factor` value (1-based;
/// 0 / out-of-range are dropped with drop_zero). The positions are molecule
/// IDs, so the element type is a template parameter: std::int32_t (default)
/// below 2^31 molecules, std::int64_t above. `max_factor` bounds the groups.
template<class IdxT = std::int32_t>
std::vector<std::vector<IdxT>> split_ids(const std::vector<int>& factor,
                                         int max_factor = -1,
                                         bool drop_zero = false);

extern template std::vector<std::vector<std::int32_t>> split_ids<std::int32_t>(
    const std::vector<int>&, int, bool);
extern template std::vector<std::vector<std::int64_t>> split_ids<std::int64_t>(
    const std::vector<int>&, int, bool);

// --- Weighted sampling ---

/// Weighted categorical sample from weights[0..n-1], returns index
int fsample(const double* weights, int n, std::mt19937& rng);
int fsample(const double* weights, int n, Xoshiro256pp& rng);
Xoshiro256pp& global_xoshiro_rng();
void reset_global_xoshiro_rng(std::uint64_t seed = 1);

/// Sample from arr[weights], returns arr[sampled_index]
inline int fsample(const int* arr, const double* weights, int n, std::mt19937& rng) {
    return arr[fsample(weights, n, rng)];
}
inline int fsample(const int* arr, const double* weights, int n, Xoshiro256pp& rng) {
    return arr[fsample(weights, n, rng)];
}

// --- Weighted statistics ---
double wmean(const double* values, const double* weights, int n);
std::pair<double, double> wmean_std(const double* values, const double* weights, std::int64_t n);

// --- Convergence ---
struct ConvergenceResult {
    double max_diff;
    double change_frac;
};

ConvergenceResult estimate_difference_l0(
    const double* m1, const double* m2, int rows, int cols,
    const double* col_weights = nullptr, double change_threshold = 1e-7
);

// --- String utilities ---
std::vector<std::string> split_string_list(const std::string& s, char sep = ',');
std::string strip(const std::string& s);

} // namespace baysor
