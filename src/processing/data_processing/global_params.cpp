#include "baysor/processing/global_params.h"

#include "baysor/utils/checkpoint_io.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace baysor {

namespace {

namespace fs = std::filesystem;
using ojson = nlohmann::ordered_json;

constexpr char kTrajectoryMagic[8] = {'B', 'G', 'P', 'T', 'R', 'A', 'J', '\0'};

std::string trajectory_file_name(const std::string& json_path) {
    fs::path p(json_path);
    p.replace_extension();
    return p.filename().string() + ".profiles.bin";
}

template<class T>
void write_pod(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template<class T>
T read_pod(std::istream& in, const std::string& path) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("global params: truncated trajectory file '" + path + "'");
    return value;
}

void write_trajectory(const std::string& path, const ProfileTrajectory& trajectory) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("global params: cannot open trajectory file '" + path + "'");
    out.write(kTrajectoryMagic, sizeof(kTrajectoryMagic));
    write_pod(out, static_cast<std::uint32_t>(kGlobalParamsVersion));
    write_pod(out, static_cast<std::uint32_t>(0));
    write_pod(out, static_cast<std::int64_t>(trajectory.steps.size()));
    for (const auto& m : trajectory.steps) {
        write_pod(out, static_cast<std::int64_t>(m.rows()));
        write_pod(out, static_cast<std::int64_t>(m.cols()));
        out.write(reinterpret_cast<const char*>(m.data()),
                  static_cast<std::streamsize>(sizeof(double) *
                                               static_cast<std::size_t>(m.size())));
    }
    out.flush();
    if (!out) throw std::runtime_error("global params: cannot write trajectory file '" + path + "'");
}

ProfileTrajectory read_trajectory(const std::string& path,
                                  const std::vector<std::string>& gene_names) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("global params: cannot open trajectory file '" + path + "'");
    char magic[sizeof(kTrajectoryMagic)]{};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kTrajectoryMagic, sizeof(magic)) != 0)
        throw std::runtime_error("global params: '" + path + "' is not a Baysor profile trajectory");
    const auto version = read_pod<std::uint32_t>(in, path);
    if (version > static_cast<std::uint32_t>(kGlobalParamsVersion))
        throw std::runtime_error("global params: trajectory file '" + path + "' has version " +
                                 std::to_string(version) + ", newer than this Baysor (" +
                                 std::to_string(kGlobalParamsVersion) + ")");
    (void)read_pod<std::uint32_t>(in, path);  // reserved
    const auto n_steps = read_pod<std::int64_t>(in, path);
    if (n_steps < 0) throw std::runtime_error("global params: negative step count in '" + path + "'");

    ProfileTrajectory trajectory;
    trajectory.gene_names = gene_names;
    trajectory.steps.reserve(static_cast<std::size_t>(n_steps));
    for (std::int64_t step = 0; step < n_steps; ++step) {
        const auto rows = read_pod<std::int64_t>(in, path);
        const auto cols = read_pod<std::int64_t>(in, path);
        if (rows < 0 || cols < 0 ||
            (rows > 0 && cols > 0 &&
             static_cast<std::uint64_t>(rows) >
                 std::numeric_limits<std::size_t>::max() /
                     (static_cast<std::uint64_t>(cols) * sizeof(double)))) {
            throw std::runtime_error("global params: invalid matrix size in '" + path + "'");
        }
        Eigen::MatrixXd m(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
        in.read(reinterpret_cast<char*>(m.data()),
                static_cast<std::streamsize>(sizeof(double) *
                                             static_cast<std::size_t>(m.size())));
        if (!in) throw std::runtime_error("global params: truncated trajectory file '" + path + "'");
        if (cols != static_cast<std::int64_t>(gene_names.size()))
            throw std::runtime_error("global params: trajectory file '" + path + "' has " +
                                     std::to_string(cols) + " genes, the JSON lists " +
                                     std::to_string(gene_names.size()));
        trajectory.steps.push_back(std::move(m));
    }
    return trajectory;
}

ojson noise_json(const NoiseParams& noise) {
    return ojson{
        {"signal_mu", noise.signal_mu},
        {"signal_sigma", noise.signal_sigma},
        {"noise_mu", noise.noise_mu},
        {"noise_sigma", noise.noise_sigma},
        {"signal_count", noise.signal_count},
        {"molecule_count", noise.molecule_count},
        {"q10", noise.q10},
        {"q90", noise.q90},
    };
}

NoiseParams read_noise(const ojson& j) {
    NoiseParams noise;
    noise.signal_mu = j.at("signal_mu").get<double>();
    noise.signal_sigma = j.at("signal_sigma").get<double>();
    noise.noise_mu = j.at("noise_mu").get<double>();
    noise.noise_sigma = j.at("noise_sigma").get<double>();
    noise.signal_count = j.at("signal_count").get<double>();
    noise.molecule_count = j.at("molecule_count").get<double>();
    noise.q10 = j.at("q10").get<double>();
    noise.q90 = j.at("q90").get<double>();
    return noise;
}

ojson graph_json(const GraphParams& graph) {
    // edge_quantile is the quantile of the graph stage that defines
    // min_edge_length (0.3); it is recorded for a reader of the file.
    return ojson{
        {"edge_quantile", 0.3},
        {"long_edge_threshold_log", graph.long_edge_threshold_log},
        {"min_edge_length", graph.min_edge_length},
        {"normalization_factor", graph.normalization_factor},
    };
}

GraphParams read_graph(const ojson& j) {
    GraphParams graph;
    graph.long_edge_threshold_log = j.at("long_edge_threshold_log").get<double>();
    graph.min_edge_length = j.at("min_edge_length").get<double>();
    graph.normalization_factor = j.at("normalization_factor").get<double>();
    return graph;
}

}  // namespace

std::string global_params_trajectory_path(const std::string& json_path) {
    fs::path p(json_path);
    p.replace_extension();
    return (p.parent_path() / (p.filename().string() + ".profiles.bin")).string();
}

void write_global_params(const std::string& path, const GlobalParams& params) {
    ojson j;
    j["format"] = "baysor-global-params";
    j["version"] = params.version;

    j["genes"] = params.genes;
    j["gene_counts"] = params.gene_counts;
    j["min_molecules_per_gene"] = params.min_molecules_per_gene;
    j["scale"] = params.scale;
    j["scale_std"] = params.scale_std;
    j["n_cells_init"] = params.n_cells_init;
    j["molecule_count"] = params.molecule_count;

    if (params.noise) j["noise"] = noise_json(*params.noise);
    else j["noise"] = nullptr;
    if (params.graph) j["graph"] = graph_json(*params.graph);
    else j["graph"] = nullptr;

    if (params.cluster_profiles && !params.cluster_profiles->steps.empty()) {
        const std::string file_name = trajectory_file_name(path);
        write_trajectory((fs::path(path).parent_path() / file_name).string(),
                         *params.cluster_profiles);
        j["cluster_profiles"] = {
            {"gene_names", params.cluster_profiles->gene_names},
            {"steps", static_cast<std::int64_t>(params.cluster_profiles->steps.size())},
            {"trajectory_file", file_name},
        };
    } else {
        j["cluster_profiles"] = nullptr;
    }

    const std::string text = j.dump(2) + "\n";
    write_text_file_atomically(path, text);
}

GlobalParams read_global_params(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("global params: cannot open '" + path + "'");
    std::ostringstream ss;
    ss << in.rdbuf();
    ojson j;
    try {
        j = ojson::parse(ss.str());
    } catch (const std::exception& e) {
        throw std::runtime_error("global params: cannot parse '" + path + "': " + e.what());
    }

    GlobalParams params;
    try {
        params.version = j.value("version", kGlobalParamsVersion);
        if (params.version < 1)
            throw std::runtime_error("invalid version " + std::to_string(params.version));
        if (params.version > kGlobalParamsVersion)
            throw std::runtime_error("version " + std::to_string(params.version) +
                                     " is newer than this Baysor (" +
                                     std::to_string(kGlobalParamsVersion) + ")");

        params.genes = j.value("genes", std::vector<std::string>{});
        params.gene_counts = j.value("gene_counts", std::vector<std::int64_t>{});
        params.min_molecules_per_gene = j.value("min_molecules_per_gene", 1);
        params.scale = j.value("scale", -1.0);
        params.scale_std = j.value("scale_std", std::string());
        params.n_cells_init = j.value("n_cells_init", 0);
        params.molecule_count = j.value("molecule_count", std::int64_t{0});

        if (j.contains("noise") && !j["noise"].is_null()) params.noise = read_noise(j["noise"]);
        if (j.contains("graph") && !j["graph"].is_null()) params.graph = read_graph(j["graph"]);

        if (j.contains("cluster_profiles") && !j["cluster_profiles"].is_null()) {
            const auto& cp = j["cluster_profiles"];
            ProfileTrajectory trajectory;
            trajectory.gene_names = cp.value("gene_names", std::vector<std::string>{});
            const std::string file_name = cp.at("trajectory_file").get<std::string>();
            const fs::path trajectory_path = fs::path(path).parent_path() / file_name;
            trajectory = read_trajectory(trajectory_path.string(), trajectory.gene_names);
            const auto expected = cp.value("steps", static_cast<std::int64_t>(trajectory.steps.size()));
            if (expected != static_cast<std::int64_t>(trajectory.steps.size()))
                throw std::runtime_error("the JSON lists " + std::to_string(expected) +
                                         " profile steps, the trajectory file has " +
                                         std::to_string(trajectory.steps.size()));
            if (!trajectory.steps.empty()) params.cluster_profiles = std::move(trajectory);
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("global params: invalid '" + path + "': " + e.what());
    }
    return params;
}

}  // namespace baysor
