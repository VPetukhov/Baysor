// The chunk-plan fixtures of tests/data/chunks: one grid per slide
// (format 2, see the README) and the reader that throws on a missing or
// broken file instead of crashing the test binary (TCHUNK-12).
#ifndef BAYSOR_TEST_CHUNK_GRID_FIXTURES_H
#define BAYSOR_TEST_CHUNK_GRID_FIXTURES_H

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "baysor/data_loading/chunks.h"

namespace baysor_test {

using baysor::ChunkGrid;

inline std::string data_path(const std::string& name) {
    return std::string(BAYSOR_TEST_DATA_DIR) + "/chunks/" + name;
}

struct GridFixture {
    double bin_um = 16;
    std::int64_t origin_x = 0, origin_y = 0;
    std::int64_t nx = 0, ny = 0;
    std::vector<std::int32_t> mass, signal;
};

inline GridFixture read_fixture(const std::string& name) {
    // A missing or broken fixture fails this one test: the reader throws
    // instead of continuing with empty vectors (TCHUNK-12).
    auto fail = [&](const std::string& what) -> std::runtime_error {
        return std::runtime_error("fixture " + name + ": " + what);
    };
    std::ifstream in(data_path(name), std::ios::binary);
    if (!in.good()) throw fail("cannot open");
    char magic[8] = {};
    in.read(magic, 8);
    if (!in.good() || std::memcmp(magic, "CHUNKFIX", 8) != 0) throw fail("wrong magic");
    std::uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (!in.good()) throw fail("short header");
    if (version != 2u) throw fail("wrong version " + std::to_string(version));
    GridFixture f;
    in.read(reinterpret_cast<char*>(&f.bin_um), sizeof(f.bin_um));
    in.read(reinterpret_cast<char*>(&f.origin_x), sizeof(f.origin_x));
    in.read(reinterpret_cast<char*>(&f.origin_y), sizeof(f.origin_y));
    in.read(reinterpret_cast<char*>(&f.nx), sizeof(f.nx));
    in.read(reinterpret_cast<char*>(&f.ny), sizeof(f.ny));
    if (!in.good() || f.nx <= 0 || f.ny <= 0 || f.nx > 1'000'000 || f.ny > 1'000'000) {
        throw fail("bad header");
    }
    const std::size_t n = static_cast<std::size_t>(f.nx * f.ny);
    f.mass.resize(n);
    f.signal.resize(n);
    in.read(reinterpret_cast<char*>(f.mass.data()), static_cast<std::streamsize>(n * 4));
    in.read(reinterpret_cast<char*>(f.signal.data()), static_cast<std::streamsize>(n * 4));
    if (!in.good()) throw fail("short data");
    return f;
}

inline ChunkGrid grid_of(const GridFixture& f) {
    ChunkGrid g;
    g.bin_um = f.bin_um;
    g.origin_x = f.origin_x;
    g.origin_y = f.origin_y;
    g.nx = f.nx;
    g.ny = f.ny;
    g.mass.assign(f.mass.begin(), f.mass.end());
    g.signal.assign(f.signal.begin(), f.signal.end());
    g.component.assign(static_cast<std::size_t>(g.n_bins()), 1);
    return g;
}

}  // namespace baysor_test

#endif  // BAYSOR_TEST_CHUNK_GRID_FIXTURES_H
