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
    if (!in) throw std::runtime_error("global params: truncated file '" + path + "'");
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

constexpr char kNcvMagic[8] = {'B', 'N', 'C', 'V', 'M', 'O', 'D', '\0'};

std::string ncv_file_name(const std::string& json_path) {
    fs::path p(json_path);
    p.replace_extension();
    return p.filename().string() + ".ncv.bin";
}

template<class T>
void write_vector(std::ostream& out, const std::vector<T>& values) {
    if (!values.empty()) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(T)));
    }
}

template<class T>
void read_vector(std::istream& in, std::vector<T>& values, std::int64_t n,
                 const std::string& path, const char* what) {
    if (n < 0 || (n > 0 && static_cast<std::uint64_t>(n) >
                          std::numeric_limits<std::size_t>::max() / sizeof(T))) {
        throw std::runtime_error("global params: invalid " + std::string(what) +
                                 " size in '" + path + "'");
    }
    values.resize(static_cast<std::size_t>(n));
    if (!values.empty()) {
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(values.size() * sizeof(T)));
        if (!in) throw std::runtime_error("global params: truncated " + std::string(what) +
                                          " in '" + path + "'");
    }
}

template<class MatrixT>
void write_eigen_matrix(std::ostream& out, const MatrixT& matrix) {
    const std::int64_t rows = matrix.rows();
    const std::int64_t cols = matrix.cols();
    write_pod(out, rows);
    write_pod(out, cols);
    if (matrix.size() > 0) {
        out.write(reinterpret_cast<const char*>(matrix.data()),
                  static_cast<std::streamsize>(matrix.size() * sizeof(typename MatrixT::Scalar)));
    }
}

template<class MatrixT>
MatrixT read_eigen_matrix(std::istream& in, const std::string& path, const char* what) {
    const std::int64_t rows = read_pod<std::int64_t>(in, path);
    const std::int64_t cols = read_pod<std::int64_t>(in, path);
    if (rows < 0 || cols < 0 ||
        (rows > 0 && cols > 0 &&
         static_cast<std::uint64_t>(rows) >
             std::numeric_limits<std::size_t>::max() /
                 (static_cast<std::uint64_t>(cols) * sizeof(typename MatrixT::Scalar)))) {
        throw std::runtime_error("global params: invalid " + std::string(what) +
                                 " size in '" + path + "'");
    }
    MatrixT matrix(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
    if (matrix.size() > 0) {
        in.read(reinterpret_cast<char*>(matrix.data()),
                static_cast<std::streamsize>(matrix.size() * sizeof(typename MatrixT::Scalar)));
        if (!in) throw std::runtime_error("global params: truncated " + std::string(what) +
                                          " in '" + path + "'");
    }
    return matrix;
}

void write_float_vector(std::ostream& out, const Eigen::VectorXf& values) {
    const std::int64_t n = values.size();
    write_pod(out, n);
    if (n > 0) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(n * sizeof(float)));
    }
}

Eigen::VectorXf read_float_vector(std::istream& in, const std::string& path, const char* what) {
    const std::int64_t n = read_pod<std::int64_t>(in, path);
    if (n < 0 || static_cast<std::uint64_t>(n) >
                    std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::runtime_error("global params: invalid " + std::string(what) +
                                 " size in '" + path + "'");
    }
    Eigen::VectorXf values(static_cast<Eigen::Index>(n));
    if (n > 0) {
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(n * sizeof(float)));
        if (!in) throw std::runtime_error("global params: truncated " + std::string(what) +
                                          " in '" + path + "'");
    }
    return values;
}

void write_ncv_model(const std::string& path, const NcvColorModel& model) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("global params: cannot open NCV model file '" + path + "'");
    out.write(kNcvMagic, sizeof(kNcvMagic));
    write_pod(out, static_cast<std::uint32_t>(model.version));
    write_pod(out, static_cast<std::uint32_t>(0));  // reserved
    write_pod(out, model.spatial_k);
    write_pod(out, model.n_components);
    write_pod(out, model.sample_size);
    write_pod(out, model.seed);
    write_pod(out, model.n_pca_dims);
    write_pod(out, model.graph_k);
    write_pod(out, model.anchor_count);
    write_pod(out, model.interp_k);
    write_pod(out, model.distance_floor);
    write_pod(out, model.chosen_threshold);

    write_pod(out, model.lab.l_min);
    write_pod(out, model.lab.l_max);
    write_pod(out, model.lab.trim_frac);
    write_pod(out, model.lab.max_val);
    write_pod(out, model.lab.q05);
    write_pod(out, static_cast<std::uint32_t>(model.lab.log_colors ? 1 : 0));
    write_pod(out, static_cast<std::uint32_t>(0));  // reserved
    for (double v : model.lab.row_q_lo) write_pod(out, v);
    for (double v : model.lab.log_row_min) write_pod(out, v);
    for (double v : model.lab.log_row_scale) write_pod(out, v);

    write_pod(out, static_cast<std::int64_t>(model.anchor_ids.size()));
    write_vector(out, model.anchor_ids);
    write_vector(out, model.anchor_confidence);
    write_eigen_matrix(out, model.gene_emb_t);
    write_eigen_matrix(out, model.basis_vecs);

    write_pod(out, static_cast<std::int64_t>(model.sample_ids.size()));
    write_vector(out, model.sample_ids);
    write_vector(out, model.sample_umap_x);
    write_vector(out, model.sample_umap_y);
    write_float_vector(out, model.interp_sample_mean);
    write_eigen_matrix(out, model.interp_pca_basis);
    write_eigen_matrix(out, model.interp_anchor_pca);
    write_eigen_matrix(out, model.interp_anchor_emb);

    // Fast colours (version 2): the gene coordinates, the used genes and the
    // calibrated rounds.
    write_pod(out, static_cast<std::uint32_t>(model.fast ? 1 : 0));
    write_pod(out, static_cast<std::uint32_t>(model.fast_gene_pca ? 1 : 0));
    write_pod(out, model.fast_gene_used_count);
    write_pod(out, model.fast_rounds);
    write_pod(out, model.fast_target_spread);
    write_pod(out, model.fast_graph_spread);
    write_pod(out, model.fast_calibration_molecules);
    write_eigen_matrix(out, model.fast_gene_coords);
    write_pod(out, static_cast<std::int64_t>(model.fast_gene_used.size()));
    write_vector(out, model.fast_gene_used);
    out.flush();
    if (!out) throw std::runtime_error("global params: cannot write NCV model file '" + path + "'");
}

NcvColorModel read_ncv_model(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("global params: cannot open NCV model file '" + path + "'");
    char magic[sizeof(kNcvMagic)]{};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kNcvMagic, sizeof(magic)) != 0) {
        throw std::runtime_error("global params: '" + path + "' is not a Baysor NCV model");
    }
    const auto version = read_pod<std::uint32_t>(in, path);
    if (version != static_cast<std::uint32_t>(kNcvModelVersion)) {
        throw std::runtime_error("global params: NCV model file '" + path + "' has version " +
                                 std::to_string(version) + ", this Baysor writes version " +
                                 std::to_string(kNcvModelVersion) + "; run without --resume");
    }
    (void)read_pod<std::uint32_t>(in, path);  // reserved
    NcvColorModel model;
    model.version = static_cast<int>(version);
    model.spatial_k = read_pod<std::int32_t>(in, path);
    model.n_components = read_pod<std::int32_t>(in, path);
    model.sample_size = read_pod<std::int32_t>(in, path);
    model.seed = read_pod<std::int32_t>(in, path);
    model.n_pca_dims = read_pod<std::int32_t>(in, path);
    model.graph_k = read_pod<std::int32_t>(in, path);
    model.anchor_count = read_pod<std::int32_t>(in, path);
    model.interp_k = read_pod<std::int32_t>(in, path);
    model.distance_floor = read_pod<double>(in, path);
    model.chosen_threshold = read_pod<double>(in, path);

    model.lab.l_min = read_pod<double>(in, path);
    model.lab.l_max = read_pod<double>(in, path);
    model.lab.trim_frac = read_pod<double>(in, path);
    model.lab.max_val = read_pod<double>(in, path);
    model.lab.q05 = read_pod<double>(in, path);
    const auto log_colors = read_pod<std::uint32_t>(in, path);
    (void)read_pod<std::uint32_t>(in, path);  // reserved
    model.lab.log_colors = log_colors != 0;
    for (double& v : model.lab.row_q_lo) v = read_pod<double>(in, path);
    for (double& v : model.lab.log_row_min) v = read_pod<double>(in, path);
    for (double& v : model.lab.log_row_scale) v = read_pod<double>(in, path);

    const std::int64_t n_anchors = read_pod<std::int64_t>(in, path);
    read_vector(in, model.anchor_ids, n_anchors, path, "NCV anchor ids");
    read_vector(in, model.anchor_confidence, n_anchors, path, "NCV anchor confidences");
    model.gene_emb_t = read_eigen_matrix<Eigen::MatrixXf>(in, path, "NCV gene embedding");
    model.basis_vecs = read_eigen_matrix<Eigen::MatrixXf>(in, path, "NCV anchor vectors");

    const std::int64_t n_samples = read_pod<std::int64_t>(in, path);
    read_vector(in, model.sample_ids, n_samples, path, "NCV sample ids");
    read_vector(in, model.sample_umap_x, n_samples, path, "NCV sample UMAP x");
    read_vector(in, model.sample_umap_y, n_samples, path, "NCV sample UMAP y");
    model.interp_sample_mean = read_float_vector(in, path, "NCV interpolation mean");
    model.interp_pca_basis = read_eigen_matrix<Eigen::MatrixXf>(in, path, "NCV PCA basis");
    model.interp_anchor_pca = read_eigen_matrix<Eigen::MatrixXd>(in, path, "NCV anchor PCA");
    model.interp_anchor_emb = read_eigen_matrix<Eigen::MatrixXd>(in, path, "NCV anchor UMAP");

    model.fast = read_pod<std::uint32_t>(in, path) != 0;
    model.fast_gene_pca = read_pod<std::uint32_t>(in, path) != 0;
    model.fast_gene_used_count = read_pod<std::int32_t>(in, path);
    model.fast_rounds = read_pod<std::int32_t>(in, path);
    model.fast_target_spread = read_pod<double>(in, path);
    model.fast_graph_spread = read_pod<double>(in, path);
    model.fast_calibration_molecules = read_pod<std::int64_t>(in, path);
    model.fast_gene_coords = read_eigen_matrix<Eigen::MatrixXf>(in, path, "NCV fast gene coords");
    const std::int64_t n_used = read_pod<std::int64_t>(in, path);
    read_vector(in, model.fast_gene_used, n_used, path, "NCV fast gene flags");
    return model;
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

std::string global_params_ncv_path(const std::string& json_path) {
    fs::path p(json_path);
    p.replace_extension();
    return (p.parent_path() / (p.filename().string() + ".ncv.bin")).string();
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
        // A trajectory of an earlier write would sit next to the parameters as
        // a stale companion (the NCV branch removes its own).
        std::error_code ec;
        fs::remove(global_params_trajectory_path(path), ec);
    }

    if (params.ncv) {
        const std::string file_name = ncv_file_name(path);
        const std::string model_path = (fs::path(path).parent_path() / file_name).string();
        write_ncv_model(model_path, *params.ncv);
        j["ncv"] = {
            {"version", params.ncv->version},
            {"spatial_k", params.ncv->spatial_k},
            {"n_components", params.ncv->n_components},
            {"distance_floor", params.ncv->distance_floor},
            {"anchors", static_cast<std::int64_t>(params.ncv->anchor_ids.size())},
            {"anchor_count", params.ncv->anchor_count},
            {"chosen_threshold", params.ncv->chosen_threshold},
            {"sample_size", params.ncv->sample_size},
            {"seed", params.ncv->seed},
            {"n_pca_dims", params.ncv->n_pca_dims},
            {"graph_k", params.ncv->graph_k},
            {"samples", static_cast<std::int64_t>(params.ncv->sample_ids.size())},
            {"fast", params.ncv->fast},
            {"fast_rounds", params.ncv->fast_rounds},
            {"model_file", file_name},
        };
    } else {
        j["ncv"] = nullptr;
        std::error_code ec;
        fs::remove(global_params_ncv_path(path), ec);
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

        if (j.contains("ncv") && !j["ncv"].is_null()) {
            const auto& ncv = j["ncv"];
            const std::string file_name = ncv.at("model_file").get<std::string>();
            const fs::path model_path = fs::path(path).parent_path() / file_name;
            NcvColorModel model = read_ncv_model(model_path.string());
            if (!params.genes.empty() && model.gene_emb_t.size() > 0 &&
                model.gene_emb_t.cols() != static_cast<Eigen::Index>(params.genes.size())) {
                throw std::runtime_error("NCV model has " +
                                         std::to_string(model.gene_emb_t.cols()) +
                                         " genes, the JSON lists " +
                                         std::to_string(params.genes.size()));
            }
            params.ncv = std::move(model);
        }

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
