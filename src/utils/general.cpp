#include "baysor/utils/general.h"
#include "baysor/utils/run_control.h"

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace baysor {

void release_free_heap() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

namespace {
Xoshiro256pp& global_rng_storage() {
    static Xoshiro256pp rng(1 + test_seed_offset());
    return rng;
}

[[noreturn]] void throw_size_overflow(const char* what) {
    throw std::length_error(std::string("size overflow computing ") + what);
}
}

// --- Checked buffer sizes ---

std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) throw_size_overflow(what);
    return a * b;
}

std::int64_t checked_add_i64(std::int64_t a, std::int64_t b, const char* what) {
    if (b < 0 || a > std::numeric_limits<std::int64_t>::max() - b) throw_size_overflow(what);
    return a + b;
}

std::int64_t checked_mul_i64(std::int64_t a, std::int64_t b, const char* what) {
    if (a < 0 || b < 0 || (a != 0 && b > std::numeric_limits<std::int64_t>::max() / a))
        throw_size_overflow(what);
    return a * b;
}

// --- Counting ---

std::vector<int> count_array(const std::vector<int>& values, int max_value) {
    if (values.empty()) return {};

    if (max_value <= 0) {
        max_value = *std::max_element(values.begin(), values.end());
    }
    if (max_value <= 0) return {};

    std::vector<int> counts(max_value, 0);
    for (int v : values) {
        if (v > 0 && v <= max_value) {
            counts[v - 1]++;
        }
    }
    return counts;
}

// --- Group-by / split ---

template<class IdxT>
std::vector<std::vector<IdxT>> split_ids(const std::vector<int>& factor, int max_factor) {
    if (factor.empty()) return {};

    if (max_factor <= 0) {
        max_factor = *std::max_element(factor.begin(), factor.end());
    }
    if (max_factor <= 0) return {};

    // First pass: count elements per group (per group, not per molecule)
    std::vector<std::int64_t> counts(static_cast<std::size_t>(max_factor), 0);
    for (int f : factor) {
        if (f > 0 && f <= max_factor) {
            counts[static_cast<std::size_t>(f - 1)]++;
        }
    }

    // Allocate
    std::vector<std::vector<IdxT>> result(static_cast<std::size_t>(max_factor));
    for (int k = 0; k < max_factor; ++k) {
        result[static_cast<std::size_t>(k)].reserve(static_cast<std::size_t>(counts[static_cast<std::size_t>(k)]));
    }

    // Second pass: fill. The loop bound is the number of molecules, so it is
    // 64-bit: an int bound silently kept only the first int(n) molecules above
    // 2^31 and made every group empty when the cast was negative.
    const std::int64_t n = static_cast<std::int64_t>(factor.size());
    for (std::int64_t i = 0; i < n; ++i) {
        int f = factor[static_cast<std::size_t>(i)];
        if (f > 0 && f <= max_factor) {
            result[static_cast<std::size_t>(f - 1)].push_back(static_cast<IdxT>(i));
        }
    }

    return result;
}

template std::vector<std::vector<std::int32_t>> split_ids<std::int32_t>(
    const std::vector<int>&, int);
template std::vector<std::vector<std::int64_t>> split_ids<std::int64_t>(
    const std::vector<int>&, int);

// --- Weighted sampling ---

int fsample(const double* weights, int n, std::mt19937& rng) {
    if (n == 0) return -1;

    double total = 0.0;
    for (int i = 0; i < n; ++i) total += weights[i];

    std::uniform_real_distribution<double> dist(0.0, total);
    double t = dist(rng);

    double cw = weights[0];
    int i = 0;
    while (cw < t && i < n - 1) {
        ++i;
        cw += weights[i];
    }
    return i;
}

int fsample(const double* weights, int n, Xoshiro256pp& rng) {
    if (n == 0) return -1;

    double total = 0.0;
    for (int i = 0; i < n; ++i) total += weights[i];

    double t = rng.rand_float64() * total;

    double cw = weights[0];
    int i = 0;
    while (cw < t && i < n - 1) {
        ++i;
        cw += weights[i];
    }
    return i;
}

Xoshiro256pp& global_xoshiro_rng() {
    return global_rng_storage();
}

void reset_global_xoshiro_rng(std::uint64_t seed) {
    global_rng_storage().seed(seed + test_seed_offset());
}

std::uint64_t test_seed_offset() {
    static const std::uint64_t offset = [] {
        const std::optional<std::string> v = run_control::test_option("seed");
        return v ? static_cast<std::uint64_t>(std::stoull(*v)) : std::uint64_t{0};
    }();
    return offset;
}

// --- String utilities ---

std::string strip(const std::string& s) {
    auto start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

std::vector<std::string> split_string_list(const std::string& s, char sep) {
    std::vector<std::string> result;
    if (s.empty()) return result;

    size_t start = 0;
    while (start < s.size()) {
        size_t end = s.find(sep, start);
        if (end == std::string::npos) end = s.size();
        std::string token = strip(s.substr(start, end - start));
        if (!token.empty()) {
            result.push_back(std::move(token));
        }
        start = end + 1;
    }
    return result;
}

} // namespace baysor
