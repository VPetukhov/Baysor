#pragma once

// Global parameters of a tissue piece: the values every molecule of the piece
// shares, estimated once from the data. The chunked run writes them into its
// scratch (`global-params-<piece>.json`, plus up to two binary files next to
// it: `<name>.profiles.bin` for the cluster-profile trajectory and
// `<name>.ncv.bin` for the NCV colour model) and its chunks read them.

#include "baysor/processing/ncv_model.h"

#include <Eigen/Dense>
#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace baysor {

/// Current format version, stored in the JSON and in the trajectory file.
inline constexpr int kGlobalParamsVersion = 1;

/// Two-component noise model of the confidence stage. `signal_count` and
/// `molecule_count` are the mixture weights the posterior was computed with;
/// a run that injects the model keeps the source's weights, so a chunk gets
/// the same posterior function as the tissue piece it came from.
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
/// (the divisor normalize_points_inplace() applied). A run that injects them
/// multiplies them by (source factor / its own factor), so the same run
/// reproduces its own values exactly (ratio 1) and a chunk gets the same
/// length in micrometres.
struct GraphParams {
    /// Long-edge filter threshold, log10 of the normalised edge length.
    double long_edge_threshold_log = 0.0;
    /// The 30 % quantile of the kept edge lengths, normalised.
    double min_edge_length = 0.0;
    /// Divisor normalize_points_inplace() applied to the coordinates.
    double normalization_factor = 1.0;
};

/// Cluster profiles of every E-step of the MRF EM, in the gene order of
/// `gene_names` (the source run's gene list).
struct ProfileTrajectory {
    std::vector<std::string> gene_names;
    std::vector<Eigen::MatrixXd> steps;  // each n_clusters x gene_names.size()
};

/// Everything a run estimates from its molecules and can share with another
/// run. Optional parts are absent for stages that did not run (e.g. no MRF
/// clustering or a graph restored from a checkpoint).
struct GlobalParams {
    int version = kGlobalParamsVersion;

    /// Gene list after the `min_molecules_per_gene` filter, with the molecule
    /// count of every gene and the configured filter threshold.
    std::vector<std::string> genes;
    std::vector<std::int64_t> gene_counts;
    int min_molecules_per_gene = 1;

    double scale = -1.0;
    std::string scale_std;
    int n_cells_init = 0;
    /// Molecule count `n_cells_init` refers to. An injecting run scales the
    /// count by its own molecule count.
    std::int64_t molecule_count = 0;

    std::optional<NoiseParams> noise;
    std::optional<GraphParams> graph;
    std::optional<ProfileTrajectory> cluster_profiles;
    /// The NCV colour model of the piece (absent with --skip-ncv-color).
    std::optional<NcvColorModel> ncv;
};

/// Write the JSON file at `path` and, when cluster profiles are present, the
/// companion binary trajectory next to it. Throws std::runtime_error on I/O
/// or serialisation errors.
void write_global_params(const std::string& path, const GlobalParams& params);

/// Read a file written by write_global_params(). The version must not be
/// newer than kGlobalParamsVersion. Throws std::runtime_error with the path
/// in the message on any error.
GlobalParams read_global_params(const std::string& path);

/// The `noise` and `graph` JSON objects of a parameters file, as
/// `write_global_params()` writes them; `fits.json` uses the same objects.
nlohmann::ordered_json noise_params_json(const NoiseParams& noise);
nlohmann::ordered_json graph_params_json(const GraphParams& graph);

/// Path of the binary trajectory written next to `json_path`:
/// `foo.json` -> `foo.profiles.bin`, `foo` -> `foo.profiles.bin`.
std::string global_params_trajectory_path(const std::string& json_path);

/// Path of the NCV model binary written next to `json_path`:
/// `foo.json` -> `foo.ncv.bin`, `foo` -> `foo.ncv.bin`.
std::string global_params_ncv_path(const std::string& json_path);

}  // namespace baysor
