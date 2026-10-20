#pragma once

#include "baysor/utils/sha256.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace baysor {

class Xoshiro256pp {
public:
    using result_type = std::uint64_t;

    explicit Xoshiro256pp(std::uint64_t seed_value = 1) {
        seed(seed_value);
    }

    void seed(std::uint64_t seed_value) {
        std::vector<std::uint32_t> seed_words;
        do {
            seed_words.push_back(static_cast<std::uint32_t>(seed_value & 0xffffffffULL));
            seed_value >>= 32;
        } while (seed_value != 0);

        const auto digest = sha256_digest(
            reinterpret_cast<const unsigned char*>(seed_words.data()),
            seed_words.size() * sizeof(std::uint32_t)
        );

        for (int i = 0; i < 4; ++i) {
            state_[i] = load_le64(digest.data() + 8 * i);
        }

        if ((state_[0] | state_[1] | state_[2] | state_[3]) == 0) {
            state_[0] = 0x9e3779b97f4a7c15ULL; // GCOVR_EXCL_LINE: a SHA-256 digest is never all-zero
        }
    }

    static constexpr result_type min() {
        return std::numeric_limits<result_type>::min();
    }

    static constexpr result_type max() {
        return std::numeric_limits<result_type>::max();
    }

    result_type operator()() {
        return next_uint64();
    }

    double rand_float64() {
        return static_cast<double>(next_uint64() >> 11) * 0x1.0p-53;
    }

    /// Raw generator state, for checkpoints.
    std::array<std::uint64_t, 4> state() const {
        return {state_[0], state_[1], state_[2], state_[3]};
    }
    void set_state(const std::array<std::uint64_t, 4>& s) {
        for (int i = 0; i < 4; ++i) state_[i] = s[i];
    }

private:
    std::uint64_t state_[4] = {0, 0, 0, 0};

    static inline std::uint64_t rotl(const std::uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    static std::uint64_t load_le64(const unsigned char* p) {
        return (static_cast<std::uint64_t>(p[0])      ) |
               (static_cast<std::uint64_t>(p[1]) <<  8) |
               (static_cast<std::uint64_t>(p[2]) << 16) |
               (static_cast<std::uint64_t>(p[3]) << 24) |
               (static_cast<std::uint64_t>(p[4]) << 32) |
               (static_cast<std::uint64_t>(p[5]) << 40) |
               (static_cast<std::uint64_t>(p[6]) << 48) |
               (static_cast<std::uint64_t>(p[7]) << 56);
    }

    std::uint64_t next_uint64() {
        const std::uint64_t result = rotl(state_[0] + state_[3], 23) + state_[0];
        const std::uint64_t t = state_[1] << 17;

        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];

        state_[2] ^= t;
        state_[3] = rotl(state_[3], 45);

        return result;
    }
};

} // namespace baysor
