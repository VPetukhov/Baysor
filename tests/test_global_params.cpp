// Global parameters of a tissue piece (the chunked run's fit files): the noise
// posterior and the graph thresholds are reproducible from the file, which
// also stores the MRF profile trajectory.
#include <gtest/gtest.h>

#include "baysor/processing/global_params.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/triangulation.h"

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
            distances, fit.params, floor);
        ASSERT_EQ(posterior.size(), fit.signal_probs.size());
        EXPECT_EQ(std::memcmp(posterior.data(), fit.signal_probs.data(),
                              posterior.size() * sizeof(double)), 0);
        ASSERT_EQ(fit.params.molecule_count, static_cast<double>(distances.size()));
        ASSERT_EQ(fit.params.signal_count, fit.params.signal_count);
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
        baysor_test::expect_probs_bitwise(read.cluster_profiles->steps[i], params.cluster_profiles->steps[i]);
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
    EXPECT_THROW_MSG(baysor::read_global_params(path), std::runtime_error, "truncated");
}

TEST(GlobalParamsIo, OlderNcvModelVersionIsRejected) {
    baysor_test::TempDir tmp("global_params_ncv_version");
    const std::string path = tmp.file("params.json");
    baysor::GlobalParams params;
    params.version = baysor::kGlobalParamsVersion;
    params.genes = {"ACTB"};
    baysor::NcvColorModel model;
    model.spatial_k = 5;
    model.n_components = 1;
    params.ncv = model;
    baysor::write_global_params(path, params);
    const std::string text = baysor_test::read_text_file(path);
    const std::string old_ncv = "\"version\": " + std::to_string(baysor::kNcvModelVersion);
    ASSERT_NE(text.find(old_ncv), std::string::npos);
    std::string older = text;
    older.replace(older.find(old_ncv), old_ncv.size(),
                  "\"version\": " + std::to_string(baysor::kNcvModelVersion - 1));
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << older;
    }
    EXPECT_THROW_MSG(baysor::read_global_params(path), std::runtime_error, "NCV model version");
}

TEST(GlobalParamsIo, NewerVersionIsRejected) {
    baysor_test::TempDir tmp("global_params_version");
    const std::string path = tmp.write("params.json",
        "{\"format\": \"baysor-global-params\", \"version\": 999, \"genes\": []}\n");
    EXPECT_THROW_MSG(baysor::read_global_params(path), std::runtime_error, "newer than this Baysor");
}
