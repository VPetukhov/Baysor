#include "baysor/processing/global_params.h"

#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/scratch_file.h"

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

template<class MatrixT>
void write_eigen_matrix(ScratchWriter& out, const MatrixT& matrix) {
    const std::int64_t rows = matrix.rows();
    const std::int64_t cols = matrix.cols();
    out.put(rows);
    out.put(cols);
    if (matrix.size() > 0) {
        out.write(matrix.data(),
                  static_cast<std::size_t>(matrix.size()) * sizeof(typename MatrixT::Scalar));
    }
}

template<class MatrixT>
MatrixT read_eigen_matrix(ScratchReader& in, const std::string& path, const char* what) {
    const std::int64_t rows = in.get<std::int64_t>(what);
    const std::int64_t cols = in.get<std::int64_t>(what);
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
        in.read(matrix.data(),
                static_cast<std::size_t>(matrix.size()) *
                    sizeof(typename MatrixT::Scalar),
                what);
    }
    return matrix;
}

void write_trajectory(const std::string& path, const ProfileTrajectory& trajectory) {
    ScratchWriter out(path, std::size_t{1} << 20);
    out.prefix(ScratchKind::PieceTrajectory);
    out.put(static_cast<std::int64_t>(trajectory.steps.size()));
    for (const auto& m : trajectory.steps) write_eigen_matrix(out, m);
    out.commit();
}

ProfileTrajectory read_trajectory(const std::string& path,
                                  const std::vector<std::string>& gene_names) {
    ScratchReader in(path);
    in.prefix(ScratchKind::PieceTrajectory);
    const auto n_steps = in.get<std::int64_t>("trajectory file");
    if (n_steps < 0) throw std::runtime_error("global params: negative step count in '" + path + "'");

    ProfileTrajectory trajectory;
    trajectory.gene_names = gene_names;
    trajectory.steps.reserve(static_cast<std::size_t>(n_steps));
    for (std::int64_t step = 0; step < n_steps; ++step) {
        Eigen::MatrixXd m = read_eigen_matrix<Eigen::MatrixXd>(in, path, "trajectory matrix");
        if (m.cols() != static_cast<Eigen::Index>(gene_names.size()))
            throw std::runtime_error("global params: trajectory file '" + path + "' has " +
                                     std::to_string(m.cols()) + " genes, the JSON lists " +
                                     std::to_string(gene_names.size()));
        trajectory.steps.push_back(std::move(m));
    }
    in.expect_end("the trajectory");
    return trajectory;
}

template<class T>
void write_vector(ScratchWriter& out, const std::vector<T>& values) {
    if (!values.empty()) out.write(values.data(), values.size() * sizeof(T));
}

template<class T>
void read_vector(ScratchReader& in, std::vector<T>& values, std::int64_t n,
                 const std::string& path, const char* what) {
    if (n < 0 || (n > 0 && static_cast<std::uint64_t>(n) >
                          std::numeric_limits<std::size_t>::max() / sizeof(T))) {
        throw std::runtime_error("global params: invalid " + std::string(what) +
                                 " size in '" + path + "'");
    }
    values = in.get_vector<T>(static_cast<std::size_t>(n), what);
}

Eigen::VectorXf read_float_vector(ScratchReader& in, const std::string& path, const char* what) {
    const std::int64_t n = in.get<std::int64_t>(what);
    if (n < 0 || static_cast<std::uint64_t>(n) >
                    std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::runtime_error("global params: invalid " + std::string(what) +
                                 " size in '" + path + "'");
    }
    Eigen::VectorXf values(static_cast<Eigen::Index>(n));
    if (n > 0) in.read(values.data(), static_cast<std::size_t>(n) * sizeof(float), what);
    return values;
}

void write_ncv_model(const std::string& path, const NcvColorModel& model) {
    ScratchWriter out(path, std::size_t{1} << 20);
    out.prefix(ScratchKind::PieceNcvModel);
    out.put(model.version);
    out.put(model.spatial_k);
    out.put(model.n_components);
    out.put(model.sample_size);
    out.put(model.seed);
    out.put(model.n_pca_dims);
    out.put(model.graph_k);
    out.put(model.anchor_count);
    out.put(model.interp_k);
    out.put(model.distance_floor);
    out.put(model.chosen_threshold);

    out.put(model.lab.l_min);
    out.put(model.lab.l_max);
    out.put(model.lab.trim_frac);
    out.put(model.lab.max_val);
    out.put(model.lab.q05);
    out.put(static_cast<std::uint32_t>(model.lab.log_colors ? 1 : 0));
    for (double v : model.lab.row_q_lo) out.put(v);
    for (double v : model.lab.log_row_min) out.put(v);
    for (double v : model.lab.log_row_scale) out.put(v);

    out.put(static_cast<std::int64_t>(model.anchor_ids.size()));
    write_vector(out, model.anchor_ids);
    write_vector(out, model.anchor_confidence);
    write_eigen_matrix(out, model.gene_emb_t);
    write_eigen_matrix(out, model.basis_vecs);

    out.put(static_cast<std::int64_t>(model.sample_ids.size()));
    write_vector(out, model.sample_ids);
    write_vector(out, model.sample_umap_x);
    write_vector(out, model.sample_umap_y);
    out.put(static_cast<std::int64_t>(model.interp_sample_mean.size()));
    if (model.interp_sample_mean.size() > 0) {
        out.write(model.interp_sample_mean.data(),
                  static_cast<std::size_t>(model.interp_sample_mean.size()) * sizeof(float));
    }
    write_eigen_matrix(out, model.interp_pca_basis);
    write_eigen_matrix(out, model.interp_anchor_pca);
    write_eigen_matrix(out, model.interp_anchor_emb);

    out.put(static_cast<std::uint32_t>(model.fast ? 1 : 0));
    out.put(static_cast<std::uint32_t>(model.fast_gene_pca ? 1 : 0));
    out.put(model.fast_gene_used_count);
    out.put(model.fast_rounds);
    out.put(model.fast_target_spread);
    out.put(model.fast_graph_spread);
    out.put(model.fast_calibration_molecules);
    write_eigen_matrix(out, model.fast_gene_coords);
    for (int i = 0; i < 3; ++i) out.put(model.fast_gene_fallback(i));
    out.put(static_cast<std::int64_t>(model.fast_gene_used.size()));
    write_vector(out, model.fast_gene_used);
    out.commit();
}

NcvColorModel read_ncv_model(const std::string& path) {
    ScratchReader in(path);
    in.prefix(ScratchKind::PieceNcvModel);
    NcvColorModel model;
    model.version = in.get<std::int32_t>("NCV model file");
    if (model.version != kNcvModelVersion) {
        throw std::runtime_error("NCV model version " + std::to_string(model.version) +
                                 " is not supported by this Baysor (expected " +
                                 std::to_string(kNcvModelVersion) + ")");
    }
    model.spatial_k = in.get<std::int32_t>("NCV model file");
    model.n_components = in.get<std::int32_t>("NCV model file");
    model.sample_size = in.get<std::int32_t>("NCV model file");
    model.seed = in.get<std::int32_t>("NCV model file");
    model.n_pca_dims = in.get<std::int32_t>("NCV model file");
    model.graph_k = in.get<std::int32_t>("NCV model file");
    model.anchor_count = in.get<std::int32_t>("NCV model file");
    model.interp_k = in.get<std::int32_t>("NCV model file");
    model.distance_floor = in.get<double>("NCV model file");
    model.chosen_threshold = in.get<double>("NCV model file");

    model.lab.l_min = in.get<double>("NCV model file");
    model.lab.l_max = in.get<double>("NCV model file");
    model.lab.trim_frac = in.get<double>("NCV model file");
    model.lab.max_val = in.get<double>("NCV model file");
    model.lab.q05 = in.get<double>("NCV model file");
    model.lab.log_colors = in.get<std::uint32_t>("NCV model file") != 0;
    for (double& v : model.lab.row_q_lo) v = in.get<double>("NCV model file");
    for (double& v : model.lab.log_row_min) v = in.get<double>("NCV model file");
    for (double& v : model.lab.log_row_scale) v = in.get<double>("NCV model file");

    const std::int64_t n_anchors = in.get<std::int64_t>("NCV model file");
    read_vector(in, model.anchor_ids, n_anchors, path, "NCV anchor ids");
    read_vector(in, model.anchor_confidence, n_anchors, path, "NCV anchor confidences");
    model.gene_emb_t = read_eigen_matrix<Eigen::MatrixXf>(in, path, "NCV gene embedding");
    model.basis_vecs = read_eigen_matrix<Eigen::MatrixXf>(in, path, "NCV anchor vectors");

    const std::int64_t n_samples = in.get<std::int64_t>("NCV model file");
    read_vector(in, model.sample_ids, n_samples, path, "NCV sample ids");
    read_vector(in, model.sample_umap_x, n_samples, path, "NCV sample UMAP x");
    read_vector(in, model.sample_umap_y, n_samples, path, "NCV sample UMAP y");
    model.interp_sample_mean = read_float_vector(in, path, "NCV interpolation mean");
    model.interp_pca_basis = read_eigen_matrix<Eigen::MatrixXf>(in, path, "NCV PCA basis");
    model.interp_anchor_pca = read_eigen_matrix<Eigen::MatrixXd>(in, path, "NCV anchor PCA");
    model.interp_anchor_emb = read_eigen_matrix<Eigen::MatrixXd>(in, path, "NCV anchor UMAP");

    model.fast = in.get<std::uint32_t>("NCV model file") != 0;
    model.fast_gene_pca = in.get<std::uint32_t>("NCV model file") != 0;
    model.fast_gene_used_count = in.get<std::int32_t>("NCV model file");
    model.fast_rounds = in.get<std::int32_t>("NCV model file");
    model.fast_target_spread = in.get<double>("NCV model file");
    model.fast_graph_spread = in.get<double>("NCV model file");
    model.fast_calibration_molecules = in.get<std::int64_t>("NCV model file");
    model.fast_gene_coords = read_eigen_matrix<Eigen::MatrixXf>(in, path, "NCV fast gene coords");
    for (int i = 0; i < 3; ++i) {
        model.fast_gene_fallback(i) = in.get<float>("NCV model file");
    }
    const std::int64_t n_used = in.get<std::int64_t>("NCV model file");
    read_vector(in, model.fast_gene_used, n_used, path, "NCV fast gene flags");
    in.expect_end("the NCV model");
    return model;
}

}  // namespace

ojson noise_params_json(const NoiseParams& noise) {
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

ojson graph_params_json(const GraphParams& graph) {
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

    if (params.noise) j["noise"] = noise_params_json(*params.noise);
    else j["noise"] = nullptr;
    if (params.graph) j["graph"] = graph_params_json(*params.graph);
    else j["graph"] = nullptr;

    if (params.cluster_profiles && !params.cluster_profiles->steps.empty()) {
        const std::string file_name = global_params_trajectory_path(path);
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
        const std::string file_name = global_params_ncv_path(path);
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
            const int ncv_version = ncv.value("version", 1);
            if (ncv_version != kNcvModelVersion) {
                throw std::runtime_error("NCV model version " + std::to_string(ncv_version) +
                                         " is not supported by this Baysor (expected " +
                                         std::to_string(kNcvModelVersion) + ")");
            }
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
