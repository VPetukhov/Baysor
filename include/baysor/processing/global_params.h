#pragma once

// Global parameters of a tissue section: the values every molecule of the
// section shares, estimated once from the data. The chunked run writes them
// into its scratch (`global-params-<section>.json`, plus its `.ncv.bin`
// companion for the NCV colour model) and its chunks read them.

#include "baysor/data_loading/gene_map.h"
#include "baysor/processing/ncv_model.h"

#include <Eigen/Dense>
#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace baysor {

/// Format version of the parameters JSON.
inline constexpr int kGlobalParamsVersion = 1;

/// Two-component noise model of the confidence stage. `signal_count` and
/// `molecule_count` are the mixture weights the posterior was computed with;
/// a chunk reads the section's stored weights, so it gets the same posterior
/// function as the section the model came from.
struct NoiseParams {
    double signal_mu = 0.0;
    double signal_sigma = 0.0;
    double noise_mu = 0.0;
    double noise_sigma = 0.0;
    double signal_count = 0.0;
    double molecule_count = 0.0;
    double q10 = 0.0;
    double q90 = 0.0;
};

/// Graph thresholds in the normalised coordinates of `normalization_factor`
/// (the divisor normalize_points_only() applied). A chunk scales them by
/// (source factor / its own factor), so the same section reproduces its own
/// values exactly (ratio 1) and a chunk gets the same length in micrometres.
struct GraphParams {
    /// Long-edge filter threshold, log10 of the normalised edge length.
    double long_edge_threshold_log = 0.0;
    /// The 30 % quantile of the kept edge lengths, normalised.
    double min_edge_length = 0.0;
    /// Divisor normalize_points_only() applied to the coordinates.
    double normalization_factor = 1.0;
};

/// Everything a run estimates from its molecules and can share with another
/// run. Optional parts are absent for stages that did not run (e.g. no MRF
/// clustering or a graph from another run).
struct GlobalParams {
    int version = kGlobalParamsVersion;

    /// Gene list after the `min_molecules_per_gene` filter, with the molecule
    /// count of every gene and the configured filter threshold.
    std::vector<std::string> genes;
    std::vector<std::int64_t> gene_counts;
    int min_molecules_per_gene = 1;
    /// The model's view of these genes (--gene-map, the gene filter); inactive
    /// without one. Its NCV model has one column per NCV category.
    GeneView view;

    double scale = -1.0;
    std::string scale_std;
    int n_cells_init = 0;
    /// Molecule count `n_cells_init` refers to.
    std::int64_t molecule_count = 0;

    std::optional<NoiseParams> noise;
    std::optional<GraphParams> graph;
    /// The NCV colour model of the section (absent with --skip-ncv-color).
    std::optional<NcvColorModel> ncv;
};

/// Write the JSON file at `path` and its companion NCV model next to it when
/// present. Throws std::runtime_error on I/O or serialisation errors.
void write_global_params(const std::string& path, const GlobalParams& params);

/// Read a file written by write_global_params(). The version must not be
/// newer than kGlobalParamsVersion. Throws std::runtime_error with the path
/// in the message on any error.
GlobalParams read_global_params(const std::string& path);

/// The `noise` and `graph` JSON objects of a parameters file, as
/// `write_global_params()` writes them; `fits.json` uses the same objects.
nlohmann::ordered_json noise_params_json(const NoiseParams& noise);
nlohmann::ordered_json graph_params_json(const GraphParams& graph);

/// Path of the NCV model binary written next to `json_path`:
/// `foo.json` -> `foo.ncv.bin`, `foo` -> `foo.ncv.bin`.
std::string global_params_ncv_path(const std::string& json_path);

}  // namespace baysor
