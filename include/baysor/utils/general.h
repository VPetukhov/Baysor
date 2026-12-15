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

/// `a * b` for buffer element counts. Throws std::length_error naming `what`
/// when it does not fit std::size_t; callers can use the result for vector
/// sizes without narrowing.
std::size_t checked_mul(std::size_t a, std::size_t b, const char* what);

// The same guard in 64-bit signed arithmetic; a negative operand throws too.
std::int64_t checked_add_i64(std::int64_t a, std::int64_t b, const char* what);
std::int64_t checked_mul_i64(std::int64_t a, std::int64_t b, const char* what);

// --- Counting / histogramming ---

/// Count occurrences of each value in [1..max_value]. Index 0 of result = count of value 1.
/// Zero-valued entries in `values` are skipped; if max_value <= 0, it's inferred from the data.
std::vector<int> count_array(const std::vector<int>& values, int max_value = -1);

// --- Group-by / split ---

/// Group molecule positions by positive 1-based `factor`; values outside
/// [1, max_factor] are ignored and nonpositive `max_factor` is inferred.
/// `IdxT` defaults to std::int32_t; use std::int64_t above 2^31 molecules.
template<class IdxT = std::int32_t>
std::vector<std::vector<IdxT>> split_ids(const std::vector<int>& factor,
                                         int max_factor = -1);

extern template std::vector<std::vector<std::int32_t>> split_ids<std::int32_t>(
    const std::vector<int>&, int);
extern template std::vector<std::vector<std::int64_t>> split_ids<std::int64_t>(
    const std::vector<int>&, int);

// --- Weighted sampling ---

/// Weighted categorical sample from weights[0..n-1], returns index
int fsample(const double* weights, int n, std::mt19937& rng);
int fsample(const double* weights, int n, Xoshiro256pp& rng);
Xoshiro256pp& global_xoshiro_rng();
void reset_global_xoshiro_rng(std::uint64_t seed = 1);
/// Test hook `BAYSOR_TEST=seed=<n>` (benchmark replicates): n is added to every
/// seed of the run's random streams (global stream, E-step streams, ICA start).
/// 0 without the hook, so a run without it is unchanged.
std::uint64_t test_seed_offset();

/// Sample from arr[weights], returns arr[sampled_index]
inline int fsample(const int* arr, const double* weights, int n, std::mt19937& rng) {
    return arr[fsample(weights, n, rng)];
}
inline int fsample(const int* arr, const double* weights, int n, Xoshiro256pp& rng) {
    return arr[fsample(weights, n, rng)];
}

// --- String utilities ---
std::vector<std::string> split_string_list(const std::string& s, char sep = ',');
std::string strip(const std::string& s);

} // namespace baysor
