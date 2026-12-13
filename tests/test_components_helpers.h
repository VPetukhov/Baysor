#pragma once

// Helpers shared by the tests of the tissue-piece detection: the map reader of
// components.json (production has no reader of the map: the chunk plan is read
// by ChunkMap::from_json) and the density grid of a point set.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "baysor/data_loading/components.h"

namespace baysor_test {

/// The map of a components.json text, or of its `map` block alone.
inline baysor::ComponentMap component_map_from_json(const std::string& text) {
    nlohmann::json j = nlohmann::json::parse(text);
    if (j.contains("map")) j = j.at("map");
    baysor::ComponentMap m;
    m.base_bin = j.at("base_bin").get<double>();
    m.level = j.at("level").get<int>();
    m.origin_x = j.at("origin").at(0).get<std::int64_t>();
    m.origin_y = j.at("origin").at(1).get<std::int64_t>();
    m.nx = j.at("shape").at(0).get<std::int64_t>();
    m.ny = j.at("shape").at(1).get<std::int64_t>();
    m.n_components = j.at("n_components").get<int>();
    if (!(m.base_bin > 0) || m.level < 0 || m.level > 40 || m.nx < 0 || m.ny < 0) {
        throw std::runtime_error("components map: invalid grid geometry");
    }
    const auto& rle = j.at("labels_rle");
    if (rle.size() % 2 != 0) throw std::runtime_error("components map: odd run-length list");
    const std::int64_t n = m.nx * m.ny;
    m.labels.reserve(static_cast<std::size_t>(n));
    for (std::size_t k = 0; k < rle.size(); k += 2) {
        const auto label = rle[k].get<std::int32_t>();
        const auto run = rle[k + 1].get<std::int64_t>();
        if (label < 0 || label > m.n_components || run <= 0 ||
            static_cast<std::int64_t>(m.labels.size()) + run > n) {
            throw std::runtime_error("components map: invalid run");
        }
        m.labels.insert(m.labels.end(), static_cast<std::size_t>(run), label);
    }
    if (static_cast<std::int64_t>(m.labels.size()) != n) {
        throw std::runtime_error("components map: the runs do not cover the grid");
    }
    return m;
}

/// Density grid of a point set.
inline baysor::DensityGrid density_grid_from_points(const std::vector<double>& x,
                                                    const std::vector<double>& y,
                                                    const baysor::ComponentParams& params) {
    baysor::DensityGridBuilder builder(params.base_bin, params.max_bins);
    for (std::size_t k = 0; k < x.size(); ++k) builder.add(x[k], y[k]);
    return builder.finish();
}

}  // namespace baysor_test
