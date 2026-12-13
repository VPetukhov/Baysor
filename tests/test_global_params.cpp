// Global parameters: the noise posterior, graph thresholds and the MRF
// profile trajectory are reproducible from the file another run writes.
#include <gtest/gtest.h>

#include "baysor/processing/global_params.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/utils/thread_pool.h"

#include "test_cov_helpers.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {

using baysor::AdjList;
using baysor::AdjacencyResult;

class PoolGuard {
public:
    explicit PoolGuard(int n) : old_(baysor::thread_pool_size()) { baysor::set_thread_pool_size(n); }
    ~PoolGuard() { baysor::set_thread_pool_size(old_); }

    PoolGuard(const PoolGuard&) = delete;
    PoolGuard& operator=(const PoolGuard&) = delete;

private:
    int old_;
};

AdjList<> chain_adj(int n) {
    std::vector<int> src, dst;
    std::vector<double> weights;
    for (int i = 0; i + 1 < n; ++i) {
        src.push_back(i);
        dst.push_back(i + 1);
        weights.push_back(0.6 + 0.1 * (i % 4));
    }
    return AdjList<>::from_edge_list(src.data(), dst.data(), weights.data(),
                                     static_cast<int>(src.size()), n);
}

struct GridInput {
    std::vector<int> genes;
    std::vector<double> confidence;
    AdjList<> adj;
};

GridInput make_grid(int side, int n_genes, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    GridInput in;
    for (int i = 0; i < side * side; ++i) {
        int g = 1 + static_cast<int>(unif(rng) * n_genes);
        if (i % side >= side / 2) g = 1 + (g + n_genes / 2 - 1) % n_genes;
        in.genes.push_back(std::min(g, n_genes));
        in.confidence.push_back(0.25 + 0.75 * unif(rng));
    }
    in.genes[0] = n_genes;

    std::vector<int> src, dst;
    std::vector<double> weights;
    for (int i = 0; i < side * side; ++i) {
        if (i % side + 1 < side) {
            src.push_back(i); dst.push_back(i + 1); weights.push_back(0.5 + unif(rng));
        }
        if (i + side < side * side) {
            src.push_back(i); dst.push_back(i + side); weights.push_back(0.5 + unif(rng));
        }
    }
    in.adj = AdjList<>::from_edge_list(src.data(), dst.data(), weights.data(),
                                       static_cast<int>(src.size()), side * side);
    return in;
}

void expect_probs_bitwise(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    EXPECT_EQ(std::memcmp(a.data(), b.data(),
                          static_cast<std::size_t>(a.size()) * sizeof(double)), 0);
}

void expect_float_probs_bitwise(const Eigen::MatrixXf& a, const Eigen::MatrixXf& b) {
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    EXPECT_EQ(std::memcmp(a.data(), b.data(),
                          static_cast<std::size_t>(a.size()) * sizeof(float)), 0);
}

std::vector<std::tuple<int, int, std::uint64_t>> graph_entries(
    const baysor::MoleculeGraph<>& graph
) {
    std::vector<std::tuple<int, int, std::uint64_t>> entries;
    for (std::int64_t i = 0; i < graph.n_molecules(); ++i) {
        auto cursor = graph.cursor(i);
        graph.for_each_neighbor(i, cursor, [&](std::int64_t nb, double w) {
            std::uint64_t bits = 0;
            std::memcpy(&bits, &w, sizeof(bits));
            entries.emplace_back(static_cast<int>(i), static_cast<int>(nb), bits);
        });
    }
    return entries;
}

}  // namespace

TEST(GlobalParamsNoise, PosteriorEqualsTheFitsFinalProbabilitiesBitwise) {
    std::mt19937 rng(20261127u);
    std::normal_distribution<double> signal(1.3, 0.35);
    std::normal_distribution<double> noise(7.5, 1.8);
    std::bernoulli_distribution pick_signal(0.7);
    std::vector<double> distances;
    distances.reserve(1200);
    for (int i = 0; i < 1200; ++i)
        distances.push_back(std::max(0.0, pick_signal(rng) ? signal(rng) : noise(rng)));

    const auto adj = chain_adj(static_cast<int>(distances.size()));
    std::vector<double> min_confidence(distances.size());
    for (std::size_t i = 0; i < min_confidence.size(); ++i)
        min_confidence[i] = (i % 11 == 0) ? 0.2 * 0.2 : 0.0;

    const std::vector<double>* const floors[] = {
        static_cast<const std::vector<double>*>(nullptr), &min_confidence};
    for (const std::vector<double>* floor : floors) {
        const auto fit = baysor::fit_noise_probabilities(
            distances, baysor_test::as_graph(adj), floor, /*max_iters=*/200, /*tolerance=*/1e-6, /*verbose=*/false);
        const auto posterior = baysor::noise_posterior(
            distances, fit.noise_params(), floor);
        expect_probs_bitwise(posterior, fit.assignment_probs);
        ASSERT_EQ(fit.noise_params().molecule_count, static_cast<double>(distances.size()));
        ASSERT_EQ(fit.noise_params().signal_count, fit.signal_count);
    }
}

TEST(GlobalParamsGraph, RecordedThresholdsRebuildTheSameGraphBitwise) {
    const int n = 400;
    std::mt19937 rng(17u);
    std::uniform_real_distribution<double> unif(0.0, 100.0);
    Eigen::MatrixXd points(2, n);
    for (int i = 0; i < n; ++i) {
        points(0, i) = unif(rng);
        points(1, i) = unif(rng);
    }

    for (bool filter : {false, true}) {
        SCOPED_TRACE(filter);
        AdjacencyResult<> estimated_edges = baysor::adjacency_list(points, /*filter=*/false);
        baysor::GraphParams recorded;
        if (filter) {
            baysor::filter_long_edges(estimated_edges, /*n_mads=*/2.0, nullptr,
                                      estimated_edges.normalization_factor, &recorded);
        }
        const auto expected = baysor::build_molecule_graph_compact_from_edges<>(
            estimated_edges, n, nullptr, filter ? &recorded : nullptr);
        ASSERT_GT(expected.nnz(), 0);

        AdjacencyResult<> replay_edges = baysor::adjacency_list(points, /*filter=*/false);
        if (filter) {
            baysor::filter_long_edges(replay_edges, /*n_mads=*/2.0, &recorded,
                                      replay_edges.normalization_factor, nullptr);
        }
        const auto got = baysor::build_molecule_graph_compact_from_edges<>(
            replay_edges, n, filter ? &recorded : nullptr, nullptr);
        EXPECT_EQ(graph_entries(got), graph_entries(expected));
    }
}

TEST(GlobalParamsClustering, ReplayingTheRecordedTrajectoryEqualsTheEmBitwise) {
    const GridInput in = make_grid(32, 24, 7u);
    const int n_clusters = 3;
    Eigen::MatrixXd init(n_clusters, 24);
    for (int k = 0; k < n_clusters; ++k)
        for (int g = 0; g < 24; ++g)
            init(k, g) = 0.02 + 0.04 * (1 + (k * 24 + g) % 17);

    baysor::ClusteringResult full;
    std::vector<Eigen::MatrixXd> recorded;
    {
        PoolGuard pool(1);
        full = baysor::cluster_molecules_on_mrf(
            in.genes, baysor_test::as_graph(in.adj), in.confidence, n_clusters,
            /*tolerance=*/0.01, /*mrf_weight=*/1.0, /*max_iters=*/600,
            /*verbose=*/false, &init, /*fixed_trajectory=*/nullptr, &recorded);
    }
    ASSERT_FALSE(recorded.empty());
    ASSERT_GT(full.assignment.size(), 0u);

    for (int threads : {1, 2, 6}) {
        PoolGuard pool(threads);
        std::vector<Eigen::MatrixXd> replayed;
        const auto got = baysor::cluster_molecules_on_mrf(
            in.genes, baysor_test::as_graph(in.adj), in.confidence, n_clusters,
            /*tolerance=*/0.01, /*mrf_weight=*/1.0, /*max_iters=*/1,
            /*verbose=*/false, /*exprs_init=*/nullptr, &recorded, &replayed);
        SCOPED_TRACE(threads);
        EXPECT_EQ(got.assignment, full.assignment);
        expect_float_probs_bitwise(got.assignment_probs, full.assignment_probs);
        EXPECT_EQ(got.diffs, full.diffs);
        EXPECT_EQ(got.change_fracs, full.change_fracs);
        EXPECT_EQ(got.above_tol_fracs, full.above_tol_fracs);
        ASSERT_EQ(replayed.size(), recorded.size());
    }
}

TEST(GlobalParamsClustering, IcaRunRecordsAReplayableTrajectory) {
    const GridInput in = make_grid(24, 16, 31u);
    baysor::ClusteringResult full;
    std::vector<Eigen::MatrixXd> recorded;
    {
        PoolGuard pool(2);
        full = baysor::cluster_molecules_ica(
            in.genes, baysor_test::as_graph(in.adj), in.confidence, /*n_clusters=*/4,
            /*tolerance=*/0.01, /*mrf_weight=*/1.0, /*max_iters=*/300,
            /*verbose=*/false, baysor::ica_dense_whitening_max_genes,
            /*recorded_trajectory=*/&recorded);
    }
    ASSERT_FALSE(recorded.empty());

    PoolGuard pool(6);
    const auto replay = baysor::cluster_molecules_on_mrf(
        in.genes, baysor_test::as_graph(in.adj), in.confidence, /*n_clusters=*/4,
        /*tolerance=*/0.01, /*mrf_weight=*/1.0, /*max_iters=*/300,
        /*verbose=*/false, /*exprs_init=*/nullptr, &recorded);
    EXPECT_EQ(replay.assignment, full.assignment);
    expect_float_probs_bitwise(replay.assignment_probs, full.assignment_probs);
}

TEST(GlobalParamsIo, JsonAndTrajectoryRoundTripIncludesTheVersion) {
    baysor_test::TempDir tmp("global_params");
    const std::string path = tmp.file("params.json");

    baysor::GlobalParams params;
    params.version = baysor::kGlobalParamsVersion;
    params.genes = {"ACTB", "CD3E", "MALAT1"};
    params.gene_counts = {120, 7, 2000};
    params.min_molecules_per_gene = 2;
    params.scale = 18.25;
    params.scale_std = "30%";
    params.n_cells_init = 1234;
    params.molecule_count = 987654;
    params.noise = baysor::NoiseParams{1.25, 0.4, 9.5, 2.0, 700.5, 1000.0, 0.7, 8.0};
    params.graph = baysor::GraphParams{-0.375, 0.0125, 84.0};

    baysor::ProfileTrajectory trajectory;
    trajectory.gene_names = params.genes;
    Eigen::MatrixXd first(2, 3);
    first << 0.1, 0.2, 0.7,
             0.6, 0.3, 0.1;
    Eigen::MatrixXd second = first;
    second(0, 0) = 0.123456789012345;
    trajectory.steps = {first, second};
    params.cluster_profiles = trajectory;

    baysor::write_global_params(path, params);
    ASSERT_TRUE(std::filesystem::exists(path));
    ASSERT_TRUE(std::filesystem::exists(baysor::global_params_trajectory_path(path)));

    const std::string text = baysor_test::read_text_file(path);
    EXPECT_NE(text.find("\"version\": 1"), std::string::npos);
    EXPECT_NE(text.find("baysor-global-params"), std::string::npos);

    const baysor::GlobalParams read = baysor::read_global_params(path);
    EXPECT_EQ(read.version, params.version);
    EXPECT_EQ(read.genes, params.genes);
    EXPECT_EQ(read.gene_counts, params.gene_counts);
    EXPECT_EQ(read.min_molecules_per_gene, params.min_molecules_per_gene);
    EXPECT_EQ(read.scale, params.scale);
    EXPECT_EQ(read.scale_std, params.scale_std);
    EXPECT_EQ(read.n_cells_init, params.n_cells_init);
    EXPECT_EQ(read.molecule_count, params.molecule_count);

    ASSERT_TRUE(read.noise.has_value());
    EXPECT_EQ(std::memcmp(&*read.noise, &*params.noise, sizeof(baysor::NoiseParams)), 0);
    ASSERT_TRUE(read.graph.has_value());
    EXPECT_EQ(std::memcmp(&*read.graph, &*params.graph, sizeof(baysor::GraphParams)), 0);
    ASSERT_TRUE(read.cluster_profiles.has_value());
    EXPECT_EQ(read.cluster_profiles->gene_names, params.cluster_profiles->gene_names);
    ASSERT_EQ(read.cluster_profiles->steps.size(), 2u);
    for (std::size_t i = 0; i < 2; ++i)
        expect_probs_bitwise(read.cluster_profiles->steps[i], params.cluster_profiles->steps[i]);
}

// FITSB-5: the parameters written without a trajectory remove the one of an
// earlier write, and a truncated NCV model is reported as a truncated file
// (`read_pod` called every payload a "trajectory file").
TEST(GlobalParamsIo, ParametersWithoutATrajectoryRemoveTheOldFile) {
    baysor_test::TempDir tmp("global_params_stale");
    const std::string path = tmp.file("params.json");
    baysor::GlobalParams params;
    params.version = baysor::kGlobalParamsVersion;
    params.genes = {"ACTB", "CD3E"};
    baysor::ProfileTrajectory trajectory;
    trajectory.gene_names = params.genes;
    trajectory.steps = {Eigen::MatrixXd::Constant(2, 2, 0.5)};
    params.cluster_profiles = trajectory;
    baysor::write_global_params(path, params);
    const std::string profiles = baysor::global_params_trajectory_path(path);
    ASSERT_TRUE(std::filesystem::exists(profiles));
    params.cluster_profiles.reset();
    baysor::write_global_params(path, params);
    EXPECT_FALSE(std::filesystem::exists(profiles));
    EXPECT_NE(baysor_test::read_text_file(path).find("\"cluster_profiles\": null"),
              std::string::npos);
}

TEST(GlobalParamsIo, ATruncatedNcvModelIsReportedAsATruncatedFile) {
    baysor_test::TempDir tmp("global_params_ncv_truncated");
    const std::string path = tmp.file("params.json");
    baysor::GlobalParams params;
    params.version = baysor::kGlobalParamsVersion;
    params.genes = {"ACTB"};
    baysor::NcvColorModel model;
    model.spatial_k = 5;
    model.n_components = 3;
    params.ncv = model;
    baysor::write_global_params(path, params);
    const std::string ncv = baysor::global_params_ncv_path(path);
    ASSERT_TRUE(std::filesystem::exists(ncv));
    // The magic, the version and the first field: the next one is cut.
    std::filesystem::resize_file(ncv, 20);
    EXPECT_THROW_MSG(baysor::read_global_params(path), std::runtime_error, "truncated file");
}

TEST(GlobalParamsIo, NewerVersionIsRejected) {
    baysor_test::TempDir tmp("global_params_version");
    const std::string path = tmp.write("params.json",
        "{\"format\": \"baysor-global-params\", \"version\": 999, \"genes\": []}\n");
    EXPECT_THROW_MSG(baysor::read_global_params(path), std::runtime_error, "newer than this Baysor");
}
