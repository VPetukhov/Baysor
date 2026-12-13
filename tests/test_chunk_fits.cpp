// Tests of the chunked fits (data_loading/chunk_fits.h,
// processing/data_processing/noise_blocks.h): phase 1, the exact global
// quantiles, the block-list noise EM, the single-chunk control against the
// monolith and the independent mode against a run on one chunk.

#include <gtest/gtest.h>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "baysor/data_loading/chunk_fits.h"
#include "baysor/data_loading/chunk_io.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/noise_blocks.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/bmm_algorithm/gene_pair_matrix.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/global_params.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/reporting/gene_structure.h"
#include "baysor/utils/options.h"
#include "baysor/utils/thread_pool.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::PoolSizeGuard;
using baysor_test::TempDir;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The 30 % quantile of a vector, as `graph_min_edge_length()` computes it.
double quantile_of(std::vector<double> values, double p) {
    std::sort(values.begin(), values.end());
    const auto q = quantile_interpolation(static_cast<std::int64_t>(values.size()), p);
    if (q.lo == q.hi) return values[static_cast<std::size_t>(q.lo)];
    return values[static_cast<std::size_t>(q.lo)] * (1.0 - q.frac) +
           values[static_cast<std::size_t>(q.hi)] * q.frac;
}

void expect_noise_bitwise(const NoiseParams& a, const NoiseParams& b, const char* what) {
    EXPECT_EQ(std::memcmp(&a.signal_mu, &b.signal_mu, sizeof(double)), 0) << what;
    EXPECT_EQ(std::memcmp(&a.signal_sigma, &b.signal_sigma, sizeof(double)), 0) << what;
    EXPECT_EQ(std::memcmp(&a.noise_mu, &b.noise_mu, sizeof(double)), 0) << what;
    EXPECT_EQ(std::memcmp(&a.noise_sigma, &b.noise_sigma, sizeof(double)), 0) << what;
    EXPECT_EQ(std::memcmp(&a.signal_count, &b.signal_count, sizeof(double)), 0) << what;
    EXPECT_EQ(std::memcmp(&a.molecule_count, &b.molecule_count, sizeof(double)), 0) << what;
    EXPECT_EQ(std::memcmp(&a.q10, &b.q10, sizeof(double)), 0) << what;
    EXPECT_EQ(std::memcmp(&a.q90, &b.q90, sizeof(double)), 0) << what;
}

void expect_probs_bitwise(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    EXPECT_EQ(std::memcmp(a.data(), b.data(),
                          static_cast<std::size_t>(a.size()) * sizeof(double)), 0);
}

// ---------------------------------------------------------------------------
// Blocks for the noise-EM tests
// ---------------------------------------------------------------------------

/// A block of `n` molecules: random points in a box with a dense cluster, the
/// k-th neighbour distances and the unfiltered graph.
struct BlockData {
    std::vector<double> distances;
    std::vector<double> min_confidence;
    MoleculeGraph<NarrowMoleculeIndex> graph;
};

BlockData make_block(std::int64_t n, unsigned seed, int nn_id) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::normal_distribution<double> tight(0.0, 0.03);
    Eigen::MatrixXd pos(2, static_cast<Eigen::Index>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        if (i % 3 == 0) {
            pos(0, i) = 0.5 + tight(rng);
            pos(1, i) = 0.5 + tight(rng);
        } else {
            pos(0, i) = unif(rng);
            pos(1, i) = unif(rng);
        }
    }
    BlockData block;
    block.distances = knn_kth_distances<NarrowMoleculeIndex>(pos, nn_id + 1, nn_id);
    auto edges = adjacency_list<NarrowMoleculeIndex>(pos, /*filter=*/false);
    block.graph = build_molecule_graph_compact_from_edges<NarrowMoleculeIndex>(
        edges, n, nullptr, nullptr);
    block.min_confidence.assign(static_cast<std::size_t>(n), 0.0);
    return block;
}

// ---------------------------------------------------------------------------
// A synthetic tissue piece and its store
// ---------------------------------------------------------------------------

/// A CSV of cells on a jittered lattice plus a little uniform background.
std::string write_tissue(const TempDir& dir, int n_side, double step, double jitter,
                         int molecules_per_cell, unsigned seed, int n_gene_names = 7,
                         double quantum = 0.0, int n_isolated = 0) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> offset(0.0, jitter);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::vector<std::string> genes;
    for (int g = 0; g < n_gene_names; ++g) {
        genes.push_back("G" + std::to_string(g + 1));
    }
    std::vector<std::string> lines;
    lines.push_back("x,y,gene,prior");
    auto add = [&](double x, double y, int prior) {
        // A grid of `quantum`: many molecules share a coordinate sum.
        if (quantum > 0.0) {
            x = std::round(x / quantum) * quantum;
            y = std::round(y / quantum) * quantum;
        }
        char buffer[160];
        std::snprintf(buffer, sizeof(buffer), "%.17g,%.17g,%s,%d", x, y,
                      genes[static_cast<std::size_t>(rng() % genes.size())].c_str(), prior);
        lines.push_back(buffer);
    };
    for (int cj = 0; cj < n_side; ++cj) {
        for (int ci = 0; ci < n_side; ++ci) {
            const int prior = 1 + ci + n_side * cj;
            const double cx = static_cast<double>(ci) * step + unif(rng) * 0.2 * step;
            const double cy = static_cast<double>(cj) * step + unif(rng) * 0.2 * step;
            for (int m = 0; m < molecules_per_cell; ++m) {
                add(cx + offset(rng), cy + offset(rng), prior);
            }
        }
    }
    for (int i = 0; i < 300; ++i) {
        add(unif(rng) * step * static_cast<double>(n_side),
            unif(rng) * step * static_cast<double>(n_side), 0);
    }
    // Isolated molecules beside the tissue (glass): their neighbourhoods are
    // wider than a chunk's halo.
    for (int i = 0; i < n_isolated; ++i) {
        add(-45.0 - 9.0 * static_cast<double>(i % 3),
            step * static_cast<double>(n_side) * (static_cast<double>(i) + 0.5) /
                static_cast<double>(n_isolated), 0);
    }
    std::string text;
    for (const auto& line : lines) text += line + "\n";
    return dir.write("molecules.csv", text);
}

struct StoreFixture {
    std::string csv;
    std::string store;
    std::int64_t budget = 0;
    double halo_um = 0;
};

/// Plan and write a chunk store for the one piece of the CSV. `single_chunk`
/// uses a planner that never cuts (the piece stays one chunk). `halo_um`
/// larger than the piece makes every halo cover the whole piece.
StoreFixture build_store(const TempDir& dir, int n_side, double step, bool single_chunk,
                         double halo_um, std::int64_t budget, int min_molecules_per_gene = 1,
                         int n_gene_names = 7, double quantum = 0.0, int n_isolated = 0,
                         bool with_prior = true) {
    StoreFixture fixture;
    fixture.csv = write_tissue(dir, n_side, step, 1.2, 12, 7u, n_gene_names, quantum, n_isolated);
    fixture.budget = budget;
    fixture.halo_um = halo_um;
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    mol.min_molecules_per_gene = min_molecules_per_gene;
    PriorInputOptions prior;
    if (with_prior) {
        prior.type = PriorInputType::Column;
        prior.column_name = "prior";
        prior.min_molecules_per_segment = 3;
    }
    DatasetSummary summary;
    FineGrid fine;
    DensityGrid g16;
    const ComponentParams cparams;
    scan_density_grid(fixture.csv, mol, cparams, &summary, &fine, &g16);
    const ComponentDetection det = detect_components(g16, &fine, cparams);
    EXPECT_EQ(det.map.n_components, 1);
    const ChunkGrid grid = chunk_grid_from_detection(g16, fine, det);
    ChunkParams params;
    params.molecule_budget = single_chunk ? 1 : budget;
    params.halo_um = halo_um;
    ChunkScanSpec spec;
    spec.input = fixture.csv;
    spec.molecules = mol;
    spec.prior = prior;
    spec.components = det.map;
    spec.min_molecules_per_segment = prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = 20;
    spec.need_prior_counts = true;
    spec.chunked_components = {1};
    const ChunkTableResult info = scan_chunk_tables(spec);
    class NoCutPlanner : public ChunkCutPlanner {
    public:
        std::vector<ChunkCut> plan_region(const ChunkRegionView&, std::int64_t) const override {
            return {};
        }
    } no_cut;
    const ChunkPlan plan =
        plan_chunks(grid, params, /*scale=*/-1.0, single_chunk ? &no_cut : nullptr);
    EXPECT_FALSE(plan.chunks.empty());
    if (single_chunk) EXPECT_EQ(plan.chunks.size(), 1u);
    fixture.store = dir.file("store");
    write_chunk_store(plan, spec, info.components, info, fixture.store);
    return fixture;
}

/// What a monolith run on `data` computes: the confidence stage's fit and the
/// graph thresholds (the sequence of `cmd_run`).
struct MonolithRun {
    NoiseFitResult fit;
    GraphParams graph;
    std::vector<NarrowMoleculeIndex> order;
    MoleculeData data;
    /// The filtered graph today's clustering receives.
    MoleculeGraph<NarrowMoleculeIndex> molecule_graph;
    /// The unfiltered graph's edge lengths (the noise model's graph scale is
    /// their 30 % quantile).
    std::vector<double> unfiltered_lengths;
};

MonolithRun run_monolith(MoleculeData data, int nn_id, double prior_confidence) {
    MonolithRun out;
    out.order = spatial_molecule_order<NarrowMoleculeIndex>(data);
    if (!out.order.empty()) {
        permute_molecules(data, out.order);
        // Phase 1 moves the input row with the molecule; the monolith's data
        // keeps it for the output table.
        permute_to_order(data.input_row, out.order);
    }
    auto details = estimate_confidence_details<NarrowMoleculeIndex>(
        data, nn_id, prior_confidence);
    out.unfiltered_lengths = details.adjacency.edge_dists;
    out.fit = std::move(details.fit_result);
    GraphParams graph;
    MoleculeGraph<NarrowMoleculeIndex> adj = build_molecule_graph_compact<NarrowMoleculeIndex>(
        data, /*filter=*/true, AdjacencyType::Auto, std::move(details.adjacency),
        nullptr, &graph);
    out.graph = graph;
    out.molecule_graph = std::move(adj);
    // What cmd_run() hands to the clustering: the posterior of the fit.
    data.confidence.resize(static_cast<std::size_t>(out.fit.molecule_count));
    for (std::int64_t i = 0; i < out.fit.molecule_count; ++i)
        data.confidence[static_cast<std::size_t>(i)] = out.fit.assignment_probs(i, 0);
    out.data = std::move(data);
    return out;
}

ChunkFitOptions fit_options(int nn_id, bool shared) {
    ChunkFitOptions opts;
    opts.nn_id = nn_id;
    opts.prior_confidence = 0.2;
    opts.min_molecules_per_cell = 20;
    opts.min_molecules_per_gene = 1;
    opts.scale = 6.0;
    opts.scale_std = "25%";
    opts.shared = shared;
    opts.log = false;
    return opts;
}

std::vector<double> read_conf(const std::string& path, std::size_t n) {
    std::vector<double> out(n);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(sizeof(double) * n));
    EXPECT_TRUE(in.good()) << path;
    return out;
}

/// The store row of every processing-order row, from the `.nbr` header.
std::vector<std::int32_t> read_store_rows(const std::string& path, std::size_t n) {
    std::vector<std::int32_t> out(n);
    std::ifstream in(path, std::ios::binary);
    std::array<char, 256> header{};
    in.read(header.data(), static_cast<std::streamsize>(header.size()));
    EXPECT_TRUE(in.good()) << path;
    // The fixed header: magic, 6 int32, then 12 int64 (row_offset is the
    // twelfth).
    std::int64_t row_offset = 0;
    std::memcpy(&row_offset, header.data() + 12 + 6 * 4 + 11 * 8, 8);
    in.seekg(row_offset);
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(sizeof(std::int32_t) * n));
    EXPECT_TRUE(in.good()) << path;
    return out;
}

std::vector<std::int32_t> read_labels(const std::string& path, std::size_t n) {
    std::vector<std::int32_t> out(n);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(sizeof(std::int32_t) * n));
    EXPECT_TRUE(in.good()) << path;
    return out;
}

void expect_trajectory_bitwise(const std::vector<Eigen::MatrixXd>& a,
                               const std::vector<Eigen::MatrixXd>& b, const char* what) {
    ASSERT_EQ(a.size(), b.size()) << what;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ASSERT_EQ(a[i].rows(), b[i].rows()) << what << " step " << i;
        ASSERT_EQ(a[i].cols(), b[i].cols()) << what << " step " << i;
        EXPECT_EQ(std::memcmp(a[i].data(), b[i].data(),
                              static_cast<std::size_t>(a[i].size()) * sizeof(double)), 0)
            << what << " step " << i;
    }
}

/// Compare the fit's labels (store order) with the monolith's assignment
/// (processing order) by input row number.
void expect_labels_match(const std::string& dir, int chunk_id, const MoleculeData& monolith,
                         const std::vector<int>& assignment) {
    ChunkStore store(dir);
    const MoleculeData stored = store.load_chunk(chunk_id);
    const std::vector<std::int32_t> labels =
        read_labels(chunk_labels_path(dir, chunk_id), static_cast<std::size_t>(stored.n_molecules()));
    std::int64_t max_row = 0;
    for (std::int64_t row : stored.input_row) max_row = std::max(max_row, row);
    for (std::int64_t row : monolith.input_row) max_row = std::max(max_row, row);
    std::vector<std::int32_t> by_row(static_cast<std::size_t>(max_row) + 1, -1);
    for (std::int64_t i = 0; i < stored.n_molecules(); ++i)
        by_row[static_cast<std::size_t>(stored.input_row[static_cast<std::size_t>(i)])] =
            labels[static_cast<std::size_t>(i)];
    for (std::int64_t i = 0; i < monolith.n_molecules(); ++i) {
        ASSERT_EQ(assignment[static_cast<std::size_t>(i)],
                  by_row[static_cast<std::size_t>(monolith.input_row[static_cast<std::size_t>(i)])])
            << "molecule " << i;
    }
}

ChunkFitOptions mrf_fit_options(bool shared, bool keep = true) {
    ChunkFitOptions opts = fit_options(10, shared);
    opts.keep_probabilities = keep;
    opts.n_clusters = 4;
    opts.cluster_method = ClusterMethod::Mrf;
    return opts;
}

/// The bytes of a file (empty when it does not exist), for the byte-identity
/// checks of the residency modes.
std::string read_file_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::string();
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

/// What the EM fits write: the MRF trajectory, the labels and confidence files
/// of every chunk (concatenated in the caller's id order) and the parameters
/// file, for the byte-identity checks of the residency modes.
struct FitOutputs {
    std::vector<Eigen::MatrixXd> trajectory;
    std::vector<std::int32_t> labels;
    std::string confidences;
    std::string profiles;
};

FitOutputs collect_outputs(const std::string& dir, const ChunkStore& store,
                           const std::vector<int>& ids) {
    FitOutputs out;
    const GlobalParams params = read_global_params(chunk_component_params_path(dir, 1));
    if (params.cluster_profiles) out.trajectory = params.cluster_profiles->steps;
    out.profiles = read_file_text(chunk_component_params_path(dir, 1));
    for (int id : ids) {
        const MoleculeData data = store.load_chunk(id);
        const std::vector<std::int32_t> part = read_labels(
            chunk_labels_path(dir, id), static_cast<std::size_t>(data.n_molecules()));
        out.labels.insert(out.labels.end(), part.begin(), part.end());
        out.confidences += read_file_text(chunk_confidence_path(dir, id));
    }
    return out;
}


}  // namespace

// ===========================================================================
// The block-list noise EM
// ===========================================================================

TEST(NoiseBlocks, OneBlockEqualsTheHistoricalFitBitwise) {
    const BlockData block = make_block(4000, 11u, /*nn_id=*/7);
    for (int threads : {1, 6}) {
        // The historical fit's class-size sum depends on the thread count; the
        // block fit must reproduce it at the same count.
        PoolSizeGuard guard(threads);
        const auto reference = fit_noise_probabilities(
            block.distances, block.graph, &block.min_confidence,
            /*max_iters=*/10000, /*tolerance=*/0.005, /*verbose=*/false);
        InMemoryNoiseBlock<NarrowMoleculeIndex> source(block.distances, block.graph,
                                                       &block.min_confidence);
        std::vector<NoiseFitBlock<NarrowMoleculeIndex>*> blocks{&source};
        BlockNoiseFitOptions options;
        options.q10 = reference.q10;
        options.q90 = reference.q90;
        const BlockNoiseFitResult hit =
            fit_noise_probabilities_blocks<NarrowMoleculeIndex>(blocks, options);
        expect_noise_bitwise(hit.params, reference.noise_params(), "one block");
        EXPECT_EQ(hit.n_iters, static_cast<int>(reference.diffs.size()));
        ASSERT_EQ(hit.diffs.size(), reference.diffs.size());
        for (std::size_t i = 0; i < hit.diffs.size(); ++i) {
            EXPECT_EQ(std::memcmp(&hit.diffs[i], &reference.diffs[i], sizeof(double)), 0) << i;
        }
        expect_probs_bitwise(noise_posterior(block.distances, hit.params, &block.min_confidence),
                             reference.assignment_probs);
    }
}

TEST(NoiseBlocks, SeveralBlocksDoNotDependOnTheThreadCount) {
    std::vector<std::unique_ptr<BlockData>> data;
    for (int i = 0; i < 3; ++i) data.push_back(std::make_unique<BlockData>(make_block(
        1500 + 300 * i, 21u + static_cast<unsigned>(i), /*nn_id=*/5)));
    // The piece's start quantiles from all distances (the caller's job).
    std::vector<double> all_distances;
    for (const auto& block : data) {
        all_distances.insert(all_distances.end(), block->distances.begin(),
                             block->distances.end());
    }
    const double q10 = quantile_of(all_distances, 0.1);
    const double q90 = quantile_of(all_distances, 0.9);

    BlockNoiseFitResult first;
    for (int threads : {1, 2, 6}) {
        PoolSizeGuard guard(threads);
        std::vector<InMemoryNoiseBlock<NarrowMoleculeIndex>> sources;
        for (const auto& block : data) {
            sources.emplace_back(block->distances, block->graph, &block->min_confidence);
        }
        std::vector<NoiseFitBlock<NarrowMoleculeIndex>*> blocks;
        for (auto& source : sources) blocks.push_back(&source);
        BlockNoiseFitOptions options;
        options.q10 = q10;
        options.q90 = q90;
        const BlockNoiseFitResult hit =
            fit_noise_probabilities_blocks<NarrowMoleculeIndex>(blocks, options);
        if (threads == 1) {
            first = hit;
            continue;
        }
        expect_noise_bitwise(hit.params, first.params, "threads");
        EXPECT_EQ(hit.n_iters, first.n_iters);
        ASSERT_EQ(hit.diffs.size(), first.diffs.size());
        for (std::size_t i = 0; i < hit.diffs.size(); ++i) {
            EXPECT_EQ(hit.diffs[i], first.diffs[i]) << i;
        }
    }
}

TEST(NoiseBlocks, InMemoryAndFileProbabilitiesAgree) {
    std::vector<std::unique_ptr<BlockData>> data;
    for (int i = 0; i < 2; ++i) data.push_back(std::make_unique<BlockData>(make_block(
        1200, 31u + static_cast<unsigned>(i), /*nn_id=*/5)));
    std::vector<double> all_distances;
    for (const auto& block : data) {
        all_distances.insert(all_distances.end(), block->distances.begin(),
                             block->distances.end());
    }
    const double q10 = quantile_of(all_distances, 0.1);
    const double q90 = quantile_of(all_distances, 0.9);

    auto run = [&](bool in_memory) {
        TempDir scratch("noise_probs");
        std::vector<InMemoryNoiseBlock<NarrowMoleculeIndex>> sources;
        for (const auto& block : data) {
            sources.emplace_back(block->distances, block->graph, &block->min_confidence);
        }
        std::vector<std::unique_ptr<NoiseFitBlock<NarrowMoleculeIndex>>> storage;
        std::vector<NoiseFitBlock<NarrowMoleculeIndex>*> blocks;
        for (std::size_t i = 0; i < sources.size(); ++i) {
            if (in_memory) {
                blocks.push_back(&sources[i]);
            } else {
                // A block whose probabilities live in a file: the same arrays,
                // the file path instead of the in-memory matrix.
                class FileBlock : public InMemoryNoiseBlock<NarrowMoleculeIndex> {
                public:
                    FileBlock(const std::vector<double>& d, const MoleculeGraph<NarrowMoleculeIndex>& g,
                              const std::vector<double>* c, std::string path)
                        : InMemoryNoiseBlock<NarrowMoleculeIndex>(d, g, c),
                          path_(std::move(path)) {}
                    const std::string& probabilities_path() const override { return path_; }
                private:
                    std::string path_;
                };
                storage.push_back(std::make_unique<FileBlock>(
                    data[i]->distances, data[i]->graph, &data[i]->min_confidence,
                    scratch.file("block-" + std::to_string(i) + ".probs")));
                blocks.push_back(storage.back().get());
            }
        }
        BlockNoiseFitOptions options;
        options.q10 = q10;
        options.q90 = q90;
        return fit_noise_probabilities_blocks<NarrowMoleculeIndex>(blocks, options);
    };
    const BlockNoiseFitResult memory = run(true);
    const BlockNoiseFitResult files = run(false);
    expect_noise_bitwise(memory.params, files.params, "memory vs files");
    EXPECT_EQ(memory.n_iters, files.n_iters);
    ASSERT_EQ(memory.diffs.size(), files.diffs.size());
    for (std::size_t i = 0; i < memory.diffs.size(); ++i) {
        EXPECT_EQ(memory.diffs[i], files.diffs[i]) << i;
    }
}

// ===========================================================================
// Phase 1 and the exact quantiles
// ===========================================================================

TEST(ChunkFits, ExactQuantilesMatchTheMonolith) {
    TempDir dir("chunk_quantiles");
    // A halo far larger than the piece: every chunk sees the whole graph, so
    // every edge is counted exactly once and the quantiles must be the
    // monolith's own values, bit for bit.
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/1000.0, /*budget=*/300);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
    MoleculeData all = load_molecules(fixture.csv, mol, prior);
    const MonolithRun mono = run_monolith(std::move(all), /*nn_id=*/10, 0.2);

    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);
    const std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(fixture.store, ids, 10);
    const double piece_factor = piece_normalization_factor(phase1);
    EXPECT_EQ(std::memcmp(&piece_factor, &mono.graph.normalization_factor, sizeof(double)), 0);
    const ChunkQuantiles q = compute_chunk_quantiles(fixture.store, phase1, piece_factor,
                                                     /*all_rows_core=*/false);
    EXPECT_EQ(std::memcmp(&q.q10, &mono.fit.q10, sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(&q.q90, &mono.fit.q90, sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(&q.long_edge_threshold_log, &mono.graph.long_edge_threshold_log,
                          sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(&q.min_edge_length, &mono.graph.min_edge_length, sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(&q.normalization_factor, &mono.graph.normalization_factor,
                          sizeof(double)), 0);
    // The noise model's graph scale: the 30 % quantile of the unfiltered
    // lengths of the whole data.
    const double noise_scale = quantile_of(mono.unfiltered_lengths, 0.3);
    EXPECT_EQ(std::memcmp(&q.noise_min_edge_length, &noise_scale, sizeof(double)), 0);
    // Each molecule and each edge of the piece exactly once.
    EXPECT_EQ(q.n_distances, static_cast<std::int64_t>(mono.fit.molecule_count));
    EXPECT_EQ(q.n_edges, static_cast<std::int64_t>(mono.unfiltered_lengths.size()));
}

TEST(ChunkFits, SingleChunkReproducesTheMonolithParamsAndConfidences) {
    TempDir dir("chunk_single");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
    MoleculeData all = load_molecules(fixture.csv, mol, prior);
    ASSERT_GT(all.n_molecules(), 0);
    const std::int64_t n = all.n_molecules();
    const MonolithRun mono = run_monolith(std::move(all), /*nn_id=*/10, 0.2);

    const ChunkFitOptions opts = fit_options(10, /*shared=*/true);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
    ASSERT_EQ(fit.chunks.size(), 1u);

    const GlobalParams params = read_global_params(chunk_component_params_path(fixture.store, 1));
    ASSERT_TRUE(params.noise.has_value());
    ASSERT_TRUE(params.graph.has_value());
    expect_noise_bitwise(*params.noise, mono.fit.noise_params(), "piece noise");
    EXPECT_EQ(std::memcmp(&params.graph->long_edge_threshold_log,
                          &mono.graph.long_edge_threshold_log, sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(&params.graph->min_edge_length, &mono.graph.min_edge_length,
                          sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(&params.graph->normalization_factor,
                          &mono.graph.normalization_factor, sizeof(double)), 0);
    EXPECT_EQ(params.molecule_count, n);
    EXPECT_EQ(params.scale, 6.0);
    EXPECT_EQ(params.scale_std, "25%");

    // The n_cells_init is the monolith's rule on the same data.
    std::int64_t max_label = 0;
    for (int label : mono.data.prior_segmentation) {
        max_label = std::max<std::int64_t>(max_label, label);
    }
    std::vector<std::int64_t> prior_counts(static_cast<std::size_t>(max_label) + 1, 0);
    for (int label : mono.data.prior_segmentation) ++prior_counts[static_cast<std::size_t>(label)];
    EXPECT_EQ(params.n_cells_init, piece_n_cells_init(n, prior_counts, 20));

    // The confidences: the monolith's posterior in input order equals the
    // chunk's stored confidence.
    std::vector<double> expected(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        expected[static_cast<std::size_t>(i)] = mono.fit.assignment_probs(i, 0);
    }
    if (!mono.order.empty()) {
        permute_to_input_order(expected, mono.order);
    }
    const std::vector<double> stored = read_conf(chunk_confidence_path(fixture.store, 1),
                                                 static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        EXPECT_EQ(std::memcmp(&stored[static_cast<std::size_t>(i)],
                              &expected[static_cast<std::size_t>(i)], sizeof(double)), 0) << i;
    }
}

// XCUT-1: coordinates on a grid make duplicate points, so the monolith records
// its graph thresholds on the second adjacency (the one it segments on). The
// piece's `GraphParams` must be those, not the confidence graph's.
TEST(ChunkFits, SingleChunkWithDuplicatePointsRecordsTheSecondAdjacencysThresholds) {
    TempDir dir("chunk_single_dup");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1,
                                             /*min_molecules_per_gene=*/1, /*n_gene_names=*/7,
                                             /*quantum=*/2.0);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
    MoleculeData all = load_molecules(fixture.csv, mol, prior);
    const MonolithRun mono = run_monolith(std::move(all), /*nn_id=*/10, 0.2);

    const ChunkFitOptions opts = fit_options(10, /*shared=*/true);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
    ASSERT_EQ(fit.chunks.size(), 1u);
    EXPECT_TRUE(std::filesystem::exists(chunk_mrf_graph_path(fixture.store, 1)))
        << "the fixture has no duplicate point";
    const GlobalParams params = read_global_params(chunk_component_params_path(fixture.store, 1));
    ASSERT_TRUE(params.graph.has_value());
    EXPECT_EQ(std::memcmp(&params.graph->long_edge_threshold_log,
                          &mono.graph.long_edge_threshold_log, sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(&params.graph->min_edge_length, &mono.graph.min_edge_length,
                          sizeof(double)), 0);
    // The fit graph of a piece that is not read from `.mgraph` keeps the first
    // adjacency's thresholds: the two sets differ here.
    EXPECT_NE(std::memcmp(&fit.quantiles.long_edge_threshold_log,
                          &fit.quantiles.clustering_long_edge_threshold_log, sizeof(double)), 0);
}

TEST(ChunkFits, NoiseCacheStorageModesAgreeAndReportTheirIo) {
    TempDir dir("noise_cache_modes");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);

    auto run = [&](int graphs_in_memory, int probs_in_memory) {
        ChunkFitOptions opts = fit_options(10, /*shared=*/true);
        opts.noise_graphs_in_memory = graphs_in_memory;
        opts.probabilities_in_memory = probs_in_memory;
        const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
        const GlobalParams params =
            read_global_params(chunk_component_params_path(fixture.store, 1));
        return std::make_pair(fit, params.noise);
    };

    // Resident graph and distances: the E-step does no I/O at all.
    const auto [resident_fit, resident_noise] = run(1, 1);
    // Files: one cache read per chunk per iteration, plus the probability
    // read and write.
    const auto [file_fit, file_noise] = run(0, 0);
    ASSERT_TRUE(resident_noise.has_value());
    ASSERT_TRUE(file_noise.has_value());
    expect_noise_bitwise(*resident_noise, *file_noise, "noise cache storage");
    EXPECT_EQ(resident_fit.chunks.front().iterations, file_fit.chunks.front().iterations);
    EXPECT_TRUE(resident_fit.noise_graphs_in_memory);
    EXPECT_FALSE(file_fit.noise_graphs_in_memory);
    EXPECT_EQ(resident_fit.noise_bytes_per_iteration, 0);

    std::int64_t rows = 0;
    std::int64_t cache_bytes = 0;
    std::int64_t probs_file_bytes = 0;
    for (const auto& chunk : file_fit.chunks) {
        rows += chunk.rows;
        probs_file_bytes += noise_probability_file_bytes(chunk.rows);
        std::error_code ec;
        cache_bytes += static_cast<std::int64_t>(
            std::filesystem::file_size(chunk_noise_cache_path(fixture.store, chunk.chunk_id), ec));
    }
    const std::int64_t iterations = file_fit.chunks.front().iterations;
    EXPECT_EQ(file_fit.noise_bytes_per_iteration,
              cache_bytes + 2 * probs_file_bytes)
        << "rows=" << rows << " blocks=" << file_fit.chunks.size() << " iters=" << iterations;
    EXPECT_EQ(file_fit.noise_bytes_read,
              (cache_bytes + probs_file_bytes) * iterations);
    EXPECT_EQ(file_fit.noise_bytes_written, probs_file_bytes * iterations);

    // The cache is the compact image plus the distance dictionary and the
    // core and prior bitmaps, far below the phase-1 file the fit used to
    // re-read. This fixture's graph is all unit weights and its distances are
    // nearly all distinct, so the weight table saves nothing and the three
    // per-row counts are pure overhead here: the cache is a little above the
    // 49 B/row a v2 cache of the same image stored, and above the crop's
    // 28 B/row, where the weight indices pay for themselves 2.5 times over.
    ASSERT_GT(rows, 0);
    const double bytes_per_row = static_cast<double>(cache_bytes) / static_cast<double>(rows);
    EXPECT_LT(bytes_per_row, 55.0) << "cache bytes/row: " << bytes_per_row;
    std::int64_t nbr_bytes = 0;
    for (const auto& chunk : file_fit.chunks) {
        std::error_code ec;
        nbr_bytes += static_cast<std::int64_t>(
            std::filesystem::file_size(chunk_nbr_path(fixture.store, chunk.chunk_id), ec));
    }
    EXPECT_LT(cache_bytes, nbr_bytes) << "cache " << cache_bytes << " vs nbr " << nbr_bytes;
}

TEST(ChunkFits, SharedPieceCellsAreSplitOverTheChunks) {
    TempDir dir("chunk_cells");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    const ChunkFitOptions opts = fit_options(10, /*shared=*/true);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
    ASSERT_GE(fit.chunks.size(), 2u);
    std::int64_t core_sum = 0;
    int cells_sum = 0;
    for (const auto& chunk : fit.chunks) {
        core_sum += chunk.core_rows;
        cells_sum += chunk.n_cells_init;
        EXPECT_GE(chunk.n_cells_init, 1);
        // Every chunk has the piece's model in the shared mode.
        expect_noise_bitwise(chunk.noise, *fit.params.noise, "shared chunk model");
    }
    EXPECT_EQ(core_sum, fit.n_molecules);
    // A chunk starts from the piece's initial cells among its core and halo
    // rows: every centre is in exactly one core, the halos repeat some.
    ASSERT_GT(fit.centres, 0);
    EXPECT_EQ(fit.centres, std::min<std::int64_t>(fit.n_cells_init, fit.centre_candidates));
    EXPECT_GE(cells_sum, fit.centres);
    EXPECT_EQ(static_cast<std::int64_t>(
                  read_piece_centres(chunk_component_centres_path(fixture.store, 1)).size()),
              fit.centres);
}

namespace {

void expect_monolith_initial_cells(double quantum) {
    TempDir dir("chunk_centres");
    const StoreFixture fixture = build_store(dir, 4, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300,
                                             /*min_molecules_per_gene=*/1, /*n_gene_names=*/7,
                                             quantum);
    const ChunkFitOptions opts = fit_options(10, /*shared=*/true);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
    ASSERT_GE(fit.chunks.size(), 2u);
    const std::vector<PieceCentre> centres =
        read_piece_centres(chunk_component_centres_path(fixture.store, 1));
    ASSERT_EQ(static_cast<std::int64_t>(centres.size()), fit.centres);
    ASSERT_GT(fit.centres, 1);

    // The monolith's selection on the piece: its processing order, the stored
    // (piece) confidence of every molecule, today's cell_centers_uniformly().
    ChunkStore store(fixture.store);
    MoleculeData piece;
    std::vector<double> piece_conf;
    std::vector<std::uint8_t> core;
    for (const auto& chunk : store.meta().chunks) {
        MoleculeData data = store.load_chunk(chunk.id);
        store.load_flags(chunk.id, &core);
        const std::vector<double> conf = read_conf(chunk_confidence_path(fixture.store, chunk.id),
                                                   static_cast<std::size_t>(data.n_molecules()));
        for (std::int64_t i = 0; i < data.n_molecules(); ++i) {
            const auto k = static_cast<std::size_t>(i);
            if (!core[k]) continue;
            piece.x.push_back(data.x[k]);
            piece.y.push_back(data.y[k]);
            piece.gene.push_back(data.gene[k]);
            piece.input_row.push_back(data.input_row[k]);
            piece_conf.push_back(conf[k]);
        }
    }
    // The monolith's rows are in input order.
    std::vector<std::size_t> by_row(piece.x.size());
    std::iota(by_row.begin(), by_row.end(), std::size_t{0});
    std::sort(by_row.begin(), by_row.end(), [&](std::size_t a, std::size_t b) {
        return piece.input_row[a] < piece.input_row[b];
    });
    MoleculeData mono;
    for (std::size_t k : by_row) {
        mono.x.push_back(piece.x[k]);
        mono.y.push_back(piece.y[k]);
        mono.gene.push_back(piece.gene[k]);
        mono.input_row.push_back(piece.input_row[k]);
        mono.confidence.push_back(piece_conf[k]);
    }
    ASSERT_EQ(mono.n_molecules(), fit.n_molecules);
    const std::vector<NarrowMoleculeIndex> order = spatial_molecule_order<NarrowMoleculeIndex>(mono);
    if (!order.empty()) {
        permute_molecules(mono, order);
        permute_to_order(mono.input_row, order);
    }
    const InitialParams<2> init = cell_centers_uniformly<2, NarrowMoleculeIndex>(
        mono.position_matrix(), fit.n_cells_init, &mono.confidence, opts.scale);
    ASSERT_EQ(static_cast<std::int64_t>(init.centers.rows()), fit.centres);

    // The same molecules in the same order (rank = the monolith's cell order).
    std::vector<PieceCentre> by_rank = centres;
    std::sort(by_rank.begin(), by_rank.end(),
              [](const PieceCentre& a, const PieceCentre& b) { return a.rank < b.rank; });
    std::map<std::int64_t, std::size_t> row_index;
    for (std::int64_t i = 0; i < mono.n_molecules(); ++i)
        row_index[mono.input_row[static_cast<std::size_t>(i)]] = static_cast<std::size_t>(i);
    for (std::size_t r = 0; r < by_rank.size(); ++r) {
        ASSERT_EQ(by_rank[r].rank, static_cast<std::int64_t>(r));
        const std::size_t i = row_index.at(by_rank[r].input_row);
        EXPECT_EQ(mono.x[i], init.centers(static_cast<Eigen::Index>(r), 0)) << "rank " << r;
        EXPECT_EQ(mono.y[i], init.centers(static_cast<Eigen::Index>(r), 1)) << "rank " << r;
    }

    // Each chunk starts from the centres among its core and halo rows.
    for (const auto& chunk : fit.chunks) {
        MoleculeData data = store.load_chunk(chunk.chunk_id);
        int count = 0;
        for (std::int64_t row : data.input_row) {
            const auto it = std::lower_bound(
                centres.begin(), centres.end(), row,
                [](const PieceCentre& c, std::int64_t v) { return c.input_row < v; });
            if (it != centres.end() && it->input_row == row) ++count;
        }
        EXPECT_EQ(chunk.n_cells_init, std::max(count, 1)) << "chunk " << chunk.chunk_id;
    }
}

}  // namespace

TEST(ChunkFits, SeveralChunksStartFromTheMonolithsInitialCells) {
    expect_monolith_initial_cells(/*quantum=*/0.0);
}

TEST(ChunkFits, SeveralChunksStartFromTheMonolithsInitialCellsOnAGrid) {
    // Coordinates on a coarse grid (as Atera's 1/32 um grid is on a whole
    // slide) tie many coordinate sums: the monolith's processing order (Morton
    // key, then input row) decides which molecule of a tie is a centre.
    expect_monolith_initial_cells(/*quantum=*/2.0);
}

TEST(ChunkFits, ASingleChunkSelectsItsOwnInitialCells) {
    TempDir dir("chunk_centres_single");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, fit_options(10, true));
    ASSERT_EQ(fit.chunks.size(), 1u);
    // The monolith's own selection runs in the chunk: no centres file, the
    // piece's count.
    EXPECT_EQ(fit.centres, 0);
    EXPECT_FALSE(std::filesystem::exists(chunk_component_centres_path(fixture.store, 1)));
    EXPECT_EQ(fit.chunks[0].n_cells_init, fit.n_cells_init);
}

TEST(ChunkFits, IsolatedMoleculesGetTheMonolithsDistance) {
    TempDir dir("chunk_far");
    const StoreFixture fixture = build_store(dir, 4, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/12.0, /*budget=*/300,
                                             /*min_molecules_per_gene=*/1, /*n_gene_names=*/7,
                                             /*quantum=*/0.0, /*n_isolated=*/12);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
    const MoleculeData all = load_molecules(fixture.csv, mol, prior);
    const int nn_id = 10;
    // The monolith's k-th neighbour distance of every molecule, by input row.
    const std::vector<double> mono = knn_kth_distances<NarrowMoleculeIndex>(
        all.position_matrix(), nn_id + 1, nn_id);
    std::map<std::int64_t, double> mono_by_row;
    for (std::int64_t i = 0; i < all.n_molecules(); ++i)
        mono_by_row[all.input_row[static_cast<std::size_t>(i)]] = mono[static_cast<std::size_t>(i)];

    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, fit_options(nn_id, true));
    ASSERT_GE(fit.chunks.size(), 2u);
    EXPECT_GT(fit.far_distances, 0);
    // Every core distance of every chunk is the monolith's, bit for bit.
    ChunkStore store(fixture.store);
    std::int64_t checked = 0;
    for (const auto& chunk : fit.chunks) {
        const ChunkEdgeFile edges = load_chunk_edge_file(fixture.store, chunk.chunk_id);
        const MoleculeData data = store.load_chunk(chunk.chunk_id);
        // The .nbr distances, in the chunk's processing order.
        const std::vector<NarrowMoleculeIndex> order = spatial_molecule_order<NarrowMoleculeIndex>(data);
        std::vector<std::int64_t> rows = data.input_row;
        if (!order.empty()) permute_to_order(rows, order);
        const std::vector<double> distances = chunk_phase1_distances(fixture.store, chunk.chunk_id);
        ASSERT_EQ(distances.size(), rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (!edges.core[i]) continue;
            const double expected = mono_by_row.at(rows[i]);
            EXPECT_EQ(std::memcmp(&distances[i], &expected, sizeof(double)), 0)
                << "chunk " << chunk.chunk_id << " row " << rows[i] << ": " << distances[i]
                << " vs " << expected;
            ++checked;
        }
    }
    EXPECT_EQ(checked, fit.n_molecules);
}

TEST(ChunkFits, IndependentModeMatchesASeparateRunOnTheChunk) {
    TempDir dir("chunk_independent");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    const ChunkFitOptions opts = fit_options(10, /*shared=*/false);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
    ASSERT_GE(fit.chunks.size(), 2u);
    ChunkStore store(fixture.store);
    for (const auto& chunk : fit.chunks) {
        // A separate run on the chunk's core + halo: the store's rows, the
        // monolith's pipeline.
        MoleculeData data = store.load_chunk(chunk.chunk_id);
        ASSERT_EQ(data.n_molecules(), chunk.rows);
        const MonolithRun mono = run_monolith(std::move(data), /*nn_id=*/10, 0.2);
        const GlobalParams params =
            read_global_params(chunk_params_path(fixture.store, chunk.chunk_id));
        ASSERT_TRUE(params.noise.has_value());
        ASSERT_TRUE(params.graph.has_value());
        expect_noise_bitwise(*params.noise, mono.fit.noise_params(), "independent chunk noise");
        EXPECT_EQ(std::memcmp(&params.graph->long_edge_threshold_log,
                              &mono.graph.long_edge_threshold_log, sizeof(double)), 0);
        EXPECT_EQ(std::memcmp(&params.graph->min_edge_length, &mono.graph.min_edge_length,
                              sizeof(double)), 0);
        EXPECT_EQ(std::memcmp(&params.graph->normalization_factor,
                              &mono.graph.normalization_factor, sizeof(double)), 0);
        EXPECT_EQ(params.molecule_count, chunk.rows);
    }
}

// ===========================================================================
// The synchronous MRF profile fit over the chunks
// ===========================================================================

TEST(MrfChunks, SingleChunkMatchesMonolithTrajectoryLabelsAndMatrix) {
    TempDir dir("mrf_single");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
    MoleculeData all = load_molecules(fixture.csv, mol, prior);
    const MonolithRun mono = run_monolith(std::move(all), /*nn_id=*/10, 0.2);

    ClusteringOptions clustering;
    clustering.method = ClusterMethod::Mrf;
    clustering.n_clusters = 4;
    std::vector<Eigen::MatrixXd> monolith_trajectory;
    clustering.recorded_trajectory = &monolith_trajectory;
    const ClusteringResult expected = cluster_molecules(
        Eigen::MatrixXd(), mono.data.gene, mono.molecule_graph, mono.data.confidence, clustering,
        /*verbose=*/false);
    ASSERT_FALSE(expected.assignment.empty());

    const ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
    ASSERT_EQ(fit.chunks.size(), 1u);

    const GlobalParams params = read_global_params(chunk_component_params_path(fixture.store, 1));
    ASSERT_TRUE(params.cluster_profiles.has_value());
    expect_trajectory_bitwise(params.cluster_profiles->steps, monolith_trajectory,
                              "single chunk trajectory");
    EXPECT_EQ(fit.profile_iterations, static_cast<int>(monolith_trajectory.size()));
    expect_labels_match(fixture.store, fit.chunks.front().chunk_id, mono.data,
                        expected.assignment);

    // The summed gene-pair matrix of the single chunk is the monolith's own.
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    const std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(fixture.store, ids, 10);
    const double piece_factor = piece_normalization_factor(phase1);
    const ChunkQuantiles quantiles = compute_chunk_quantiles(
        fixture.store, phase1, piece_factor, /*all_rows_core=*/false);
    const Eigen::MatrixXd chunk_matrix = chunk_gene_pair_matrix_dense(
        fixture.store, phase1, quantiles);
    const Eigen::MatrixXd monolith_matrix = pairwise_gene_spatial_cor(
        mono.data.gene, mono.data.confidence, mono.molecule_graph);
    ASSERT_EQ(chunk_matrix.rows(), monolith_matrix.rows());
    ASSERT_EQ(chunk_matrix.cols(), monolith_matrix.cols());
    EXPECT_EQ(std::memcmp(chunk_matrix.data(), monolith_matrix.data(),
                          static_cast<std::size_t>(chunk_matrix.size()) * sizeof(double)), 0);
}

TEST(MrfChunks, SeveralChunksDoNotDependOnThreadsOrProbabilityStorage) {
    TempDir dir("mrf_threads");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);

    auto run = [&](int threads, int in_memory) {
        PoolSizeGuard guard(threads);
        ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
        opts.profile_probabilities_in_memory = in_memory;
        const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
        const GlobalParams params =
            read_global_params(chunk_component_params_path(fixture.store, 1));
        EXPECT_TRUE(params.cluster_profiles.has_value());
        std::vector<std::int32_t> labels;
        for (int id : ids) {
            const MoleculeData data = store.load_chunk(id);
            const std::vector<std::int32_t> part =
                read_labels(chunk_labels_path(fixture.store, id),
                            static_cast<std::size_t>(data.n_molecules()));
            labels.insert(labels.end(), part.begin(), part.end());
        }
        return std::make_pair(
            params.cluster_profiles ? params.cluster_profiles->steps
                                    : std::vector<Eigen::MatrixXd>{},
            labels);
    };

    const auto first = run(1, 1);
    ASSERT_FALSE(first.first.empty());
    for (const auto& [threads, in_memory] :
         std::vector<std::pair<int, int>>{{2, 1}, {6, 1}, {1, 0}, {6, 0}}) {
        const auto other = run(threads, in_memory);
        expect_trajectory_bitwise(other.first, first.first, "several chunks");
        EXPECT_EQ(other.second, first.second)
            << "threads=" << threads << " memory=" << in_memory;
    }
}

TEST(MrfChunks, GraphStorageModesMatchAndReportTheNewIo) {
    TempDir dir("mrf_graph_modes");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);

    auto run = [&](int graphs_in_memory, int probs_in_memory) {
        ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
        opts.profile_graphs_in_memory = graphs_in_memory;
        opts.profile_probabilities_in_memory = probs_in_memory;
        const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
        const GlobalParams params =
            read_global_params(chunk_component_params_path(fixture.store, 1));
        EXPECT_TRUE(params.cluster_profiles.has_value());
        std::vector<std::int32_t> labels;
        for (int id : ids) {
            const MoleculeData data = store.load_chunk(id);
            const std::vector<std::int32_t> part =
                read_labels(chunk_labels_path(fixture.store, id),
                            static_cast<std::size_t>(data.n_molecules()));
            labels.insert(labels.end(), part.begin(), part.end());
        }
        return std::make_tuple(
            params.cluster_profiles ? params.cluster_profiles->steps
                                    : std::vector<Eigen::MatrixXd>{},
            labels, fit);
    };

    const auto [resident_trajectory, resident_labels, resident_fit] = run(1, 1);
    const auto [file_trajectory, file_labels, file_fit] = run(0, 0);
    expect_trajectory_bitwise(file_trajectory, resident_trajectory, "graph storage");
    EXPECT_EQ(file_labels, resident_labels);
    EXPECT_TRUE(resident_fit.profile_graphs_in_memory);
    EXPECT_FALSE(file_fit.profile_graphs_in_memory);

    // The per-iteration read model of the fallback: the compact fit graph and
    // the MRF input once, plus the probability file read and write. It does
    // not contain the phase-1 `.nbr` or `.mgraph`.
    std::int64_t rows = 0;
    std::int64_t graph_bytes = 0;
    std::int64_t input_bytes = 0;
    std::error_code ec;
    for (const auto& chunk : file_fit.chunks) {
        rows += chunk.rows;
        graph_bytes += static_cast<std::int64_t>(std::filesystem::file_size(
            chunk_mrf_fit_graph_path(fixture.store, chunk.chunk_id), ec));
        input_bytes += static_cast<std::int64_t>(std::filesystem::file_size(
            chunk_mrf_input_path(fixture.store, chunk.chunk_id), ec));
    }
    const std::int64_t probs_bytes = rows * 4 * static_cast<std::int64_t>(sizeof(float));
    EXPECT_EQ(file_fit.profile_bytes_per_iteration,
              graph_bytes + input_bytes + 2 * probs_bytes);
    // Both the graphs and the probabilities stay resident: no EM-loop I/O.
    EXPECT_EQ(resident_fit.profile_bytes_per_iteration, 0);
}

TEST(MrfChunks, MrfInputStoresTheExactGenesAndConfidences) {
    TempDir dir("mrf_input_v2");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);
    const std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(fixture.store, ids, 10);
    ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
    opts.cluster_max_iters = 1;
    fit_chunk_component(fixture.store, 1, opts);

    // The input file is version 2: uint16 genes (this panel numbers fewer than
    // 65536 of them) and a 2-byte confidence index per row, so the file is far
    // below the 12 B/row of the raw columns.
    std::int64_t file_bytes = 0;
    std::int64_t rows = 0;
    for (const auto& info : phase1) {
        const std::string path = chunk_mrf_input_path(fixture.store, info.chunk_id);
        std::ifstream in(path, std::ios::binary);
        ASSERT_TRUE(in) << path;
        std::array<char, 96> header{};
        in.read(header.data(), static_cast<std::streamsize>(header.size()));
        ASSERT_TRUE(in) << path;
        std::int32_t version = 0, chunk_id = 0, gene_bytes = 0, index_bytes = 0;
        std::int64_t n_rows = 0, n_confidence = 0, gene_offset = 0, conf_offset = 0;
        std::int64_t table_offset = 0, stored_bytes = 0;
        std::memcpy(&version, header.data() + 12, 4);
        std::memcpy(&chunk_id, header.data() + 16, 4);
        std::memcpy(&gene_bytes, header.data() + 20, 4);
        std::memcpy(&index_bytes, header.data() + 24, 4);
        std::memcpy(&n_rows, header.data() + 28, 8);
        std::memcpy(&n_confidence, header.data() + 36, 8);
        std::memcpy(&gene_offset, header.data() + 44, 8);
        std::memcpy(&conf_offset, header.data() + 52, 8);
        std::memcpy(&table_offset, header.data() + 60, 8);
        std::memcpy(&stored_bytes, header.data() + 68, 8);
        EXPECT_EQ(version, 2) << path;
        EXPECT_EQ(gene_bytes, 2) << path;
        EXPECT_EQ(index_bytes, 2) << path;
        EXPECT_EQ(chunk_id, info.chunk_id) << path;
        EXPECT_EQ(n_rows, info.rows) << path;
        EXPECT_GT(n_confidence, 1) << path;
        EXPECT_EQ(gene_offset, 96) << path;
        std::error_code ec;
        EXPECT_EQ(stored_bytes, static_cast<std::int64_t>(
                                    std::filesystem::file_size(path, ec)))
            << path;
        file_bytes += stored_bytes;
        rows += n_rows;

        // Decode the file and compare every row with the store's gene and the
        // fitted confidence, bit for bit.
        std::vector<std::uint16_t> genes(static_cast<std::size_t>(n_rows));
        std::vector<std::uint16_t> indices(static_cast<std::size_t>(n_rows));
        std::vector<double> table(static_cast<std::size_t>(n_confidence));
        in.clear();
        in.seekg(gene_offset);
        in.read(reinterpret_cast<char*>(genes.data()),
                static_cast<std::streamsize>(genes.size() * sizeof(std::uint16_t)));
        ASSERT_TRUE(in) << path;
        in.seekg(conf_offset);
        in.read(reinterpret_cast<char*>(indices.data()),
                static_cast<std::streamsize>(indices.size() * sizeof(std::uint16_t)));
        ASSERT_TRUE(in) << path;
        in.seekg(table_offset);
        in.read(reinterpret_cast<char*>(table.data()),
                static_cast<std::streamsize>(table.size() * sizeof(double)));
        ASSERT_TRUE(in) << path;
        const MoleculeData data = store.load_chunk(info.chunk_id);
        const std::vector<double> confidence =
            read_conf(chunk_confidence_path(fixture.store, info.chunk_id),
                      static_cast<std::size_t>(n_rows));
        // The file is in the chunk's processing order; the store and the
        // confidence are in the store's row order, so the comparison goes
        // through the `.nbr`'s store-row map.
        const std::vector<std::int32_t> store_row =
            read_store_rows(chunk_nbr_path(fixture.store, info.chunk_id),
                            static_cast<std::size_t>(n_rows));
        for (std::int64_t i = 0; i < n_rows; ++i) {
            const std::size_t j = static_cast<std::size_t>(i);
            const std::int64_t row = store_row[j];
            ASSERT_GE(row, 0) << path;
            ASSERT_LT(indices[j], table.size()) << path;
            const double from_table = table[indices[j]];
            EXPECT_EQ(std::memcmp(&from_table, &confidence[static_cast<std::size_t>(row)],
                                  sizeof(double)), 0)
                << "chunk " << info.chunk_id << " row " << i;
            EXPECT_EQ(genes[j], static_cast<std::uint16_t>(
                                    data.gene[static_cast<std::size_t>(row)]))
                << "chunk " << info.chunk_id << " row " << i;
        }
    }
    ASSERT_GT(rows, 0);
    // The file is the genes at 2 B and the confidence indices at 2 B plus the
    // dictionary, so it is below the raw columns' 12 B/row whenever the chunk
    // repeats confidences (the crop's 42-54 thousand distinct values against
    // 4.8-6.8 M rows; this fixture's are nearly all distinct).
    const double bytes_per_row = static_cast<double>(file_bytes) / static_cast<double>(rows);
    EXPECT_LT(bytes_per_row, 12.0) << "input bytes/row: " << bytes_per_row;
}

TEST(MrfChunks, ImageCacheHoldsTheBuildersGraphExactly) {
    TempDir dir("mrf_image");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);
    const std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(fixture.store, ids, 10);
    const double piece_factor = piece_normalization_factor(phase1);
    const ChunkQuantiles quantiles = compute_chunk_quantiles(
        fixture.store, phase1, piece_factor, /*all_rows_core=*/false);

    // Write the caches, then check every chunk's image against the CSR the
    // standard builder makes from the same filtered edge list: offsets,
    // neighbour order and every weight must be bitwise the same.
    ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
    opts.profile_graphs_in_memory = 0;
    opts.profile_probabilities_in_memory = 1;
    opts.cluster_max_iters = 1;
    fit_chunk_component(fixture.store, 1, opts);
    for (const auto& info : phase1) {
        std::string detail;
        EXPECT_TRUE(mrf_fit_graph_matches_reference(fixture.store, info, quantiles,
                                                    /*second_graph=*/false, &detail))
            << "chunk " << info.chunk_id << ": " << detail;
    }

    // The cache is the encoded half list: the core bitmap, the row counts,
    // the gap varints, the weight indices and the table. That is well below
    // both the compact image a v3 cache stored (38 B/row) and the plain
    // symmetric CSR the fit would otherwise rebuild (~78 B/row).
    std::int64_t cache_bytes = 0;
    std::int64_t rows = 0;
    std::int64_t edges = 0;
    for (const auto& info : phase1) {
        std::error_code ec;
        cache_bytes += static_cast<std::int64_t>(
            std::filesystem::file_size(chunk_mrf_fit_graph_path(fixture.store, info.chunk_id), ec));
        rows += info.rows;
        edges += info.edges;
    }
    ASSERT_GT(rows, 0);
    const double bytes_per_row = static_cast<double>(cache_bytes) / static_cast<double>(rows);
    EXPECT_LT(bytes_per_row, 55.0) << "cache bytes/row: " << bytes_per_row;
    const std::int64_t plain_bytes = (rows + phase1.size()) *
            static_cast<std::int64_t>(sizeof(std::int64_t)) +
        edges * static_cast<std::int64_t>(sizeof(std::int32_t) + sizeof(double));
    EXPECT_LT(cache_bytes, plain_bytes) << "encoded " << cache_bytes << " vs plain " << plain_bytes;
}

TEST(MrfChunks, TheCacheStoresTheImageAndItsCounts) {
    TempDir dir("mrf_stored_image");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);
    const std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(fixture.store, ids, 10);
    ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
    opts.cluster_max_iters = 1;
    fit_chunk_component(fixture.store, 1, opts);

    // The `.mrfg` v5 sections: the core bitmap, the record blocks, the image's
    // words, one weight index per slot and the table. The record blocks are
    // the image's own (64 B per 16 rows, 208 B once a row needs the wide
    // counts), so their size is what the reader picks the layout by; the
    // sections must tile the file.
    for (const auto& info : phase1) {
        const std::string path = chunk_mrf_fit_graph_path(fixture.store, info.chunk_id);
        std::ifstream in(path, std::ios::binary);
        ASSERT_TRUE(in) << path;
        std::vector<char> header(256, '\0');
        in.read(header.data(), 256);
        ASSERT_TRUE(in) << path;
        auto at_i32 = [&](std::size_t off) {
            std::int32_t v = 0;
            std::memcpy(&v, header.data() + off, 4);
            return v;
        };
        auto at_i64 = [&](std::size_t off) {
            std::int64_t v = 0;
            std::memcpy(&v, header.data() + off, 8);
            return v;
        };
        const std::int32_t version = at_i32(12);
        const std::int64_t n_rows = at_i64(28);
        const std::int64_t n_edges = at_i64(36);
        const std::int64_t file_bytes = at_i64(76);
        const std::int32_t index_bytes = at_i32(92);
        const std::int64_t n_weights = at_i64(112);
        const std::int64_t max_degree = at_i64(120);
        const std::int64_t core_offset = at_i64(128);
        const std::int64_t core_bytes = at_i64(136);
        const std::int64_t records_offset = at_i64(144);
        const std::int64_t records_bytes = at_i64(152);
        const std::int64_t words_offset = at_i64(160);
        const std::int64_t words_bytes = at_i64(168);
        const std::int64_t slots_offset = at_i64(176);
        const std::int64_t slots_bytes = at_i64(184);
        const std::int64_t table_offset = at_i64(192);
        const std::int64_t table_bytes = at_i64(200);
        const std::int64_t end_offset = at_i64(208);
        EXPECT_EQ(version, 5) << path;
        EXPECT_EQ(n_rows, info.rows) << path;
        EXPECT_GT(n_edges, 0) << path;
        EXPECT_GE(index_bytes, 2) << path;
        EXPECT_LE(index_bytes, 4) << path;
        EXPECT_GT(max_degree, 0) << path;
        EXPECT_EQ(core_offset, 256) << path;
        EXPECT_EQ(core_bytes, (n_rows + 7) / 8) << path;
        EXPECT_EQ(records_offset, core_offset + core_bytes) << path;
        const std::int64_t blocks = (n_rows + 15) / 16;
        EXPECT_TRUE(records_bytes == blocks * 64 || records_bytes == blocks * 208)
            << path << " records " << records_bytes << " blocks " << blocks;
        EXPECT_EQ(words_offset, records_offset + records_bytes) << path;
        EXPECT_EQ(words_bytes % 2, 0) << path;
        EXPECT_EQ(slots_offset, words_offset + words_bytes) << path;
        EXPECT_EQ(slots_bytes % index_bytes, 0) << path;
        EXPECT_EQ(table_offset, slots_offset + slots_bytes) << path;
        EXPECT_EQ(table_bytes, n_weights * 8) << path;
        EXPECT_EQ(end_offset, table_offset + table_bytes) << path;
        EXPECT_EQ(end_offset, file_bytes) << path;
        std::error_code ec;
        EXPECT_EQ(file_bytes,
                  static_cast<std::int64_t>(std::filesystem::file_size(path, ec)))
            << path;
        // The image's own words: the entries of both directions plus the
        // back-offsets of the non-unit ones, at least one word per edge and
        // four more for every escaped delta.
        EXPECT_GE(words_bytes / 2, 2 * n_edges) << path;
        // Every non-unit edge has one slot, and the table holds index 0 plus
        // the distinct non-unit weights.
        EXPECT_LE(slots_bytes / index_bytes * 2, 2 * n_edges) << path;
        EXPECT_GE(n_weights, 1) << path;
    }
}

TEST(MrfChunks, TheStoredImageRoundTripsEveryCodecPath) {
    // A chunk the fixture chunks are too small for: 20,000 rows, a row of
    // 2,000 entries (the wide record counts), an edge that jumps further than
    // the entry delta's 16,383 (an escaped delta, and a long row at both ends)
    // and more than 65,535 weight slots between two rows (the back-offset's
    // escape). Every path of the writer and of the reader's rebuild runs.
    const std::int64_t n_rows = 20000;
    std::vector<std::int32_t> src, dst;
    std::vector<double> weights;
    auto add = [&](std::int32_t s_value, std::int32_t d_value, double w) {
        src.push_back(s_value);
        dst.push_back(d_value);
        weights.push_back(w);
    };
    // 35 x 2,000 non-unit edges over the low rows: more than 65,535 slots fall
    // before row 19,998, so the back-offset of its edge from row 0 escapes.
    for (std::int32_t i = 0; i < 35; ++i)
        for (std::int32_t k = 1; k <= 2000; ++k)
            add(i, i + k, 0.5 + 0.25 * static_cast<double>(k % 7));
    add(0, 19998, 0.125);   // delta 19,998: an escaped delta, down and up
    add(19990, 19999, 1.0); // a unit edge
    // The writer needs the list sorted by (src, dst), src < dst.
    std::vector<std::size_t> order(src.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return src[a] < src[b] || (src[a] == src[b] && dst[a] < dst[b]);
    });
    std::vector<std::int32_t> s2(src.size()), d2(dst.size());
    std::vector<double> w2(weights.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        s2[i] = src[order[i]];
        d2[i] = dst[order[i]];
        w2[i] = weights[order[i]];
    }
    std::string detail;
    EXPECT_TRUE(graph_image_round_trip_for_tests(n_rows, s2, d2, w2, &detail)) << detail;

    // A dense chunk whose deltas stay inside the one-word codec: the short
    // rows and the byte record counts (the fixture chunks' case).
    std::vector<std::int32_t> s3, d3;
    std::vector<double> w3;
    for (std::int32_t i = 0; i < 5000; ++i) {
        for (std::int32_t k = 1; k <= 3; ++k) {
            s3.push_back(i);
            d3.push_back(i + k);
            w3.push_back(k == 2 ? 1.0 : 0.75 + 0.5 * static_cast<double>(i % 5));
        }
    }
    EXPECT_TRUE(graph_image_round_trip_for_tests(10000, s3, d3, w3, &detail)) << detail;

    // Rows without edges: the empty adjacency still round-trips.
    EXPECT_TRUE(graph_image_round_trip_for_tests(1000, {}, {}, {}, &detail)) << detail;
}

TEST(MrfChunks, TheWeightIndexImageKeepsTheBuildersGraphAndTheResults) {
    TempDir dir("mrf_weight_index");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);
    const std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(fixture.store, ids, 10);
    const double piece_factor = piece_normalization_factor(phase1);
    const ChunkQuantiles quantiles = compute_chunk_quantiles(
        fixture.store, phase1, piece_factor, /*all_rows_core=*/false);

    // The weight-index form of the image (the slots hold indices into the
    // chunk's table, which the E-step and the sweep read through it) is the
    // builder's graph too, and the fit keeps its bytes.
    auto run = [&](bool weight_indices) {
        if (weight_indices) setenv("BAYSOR_TEST_WEIGHT_INDEX_IMAGE", "1", 1);
        else unsetenv("BAYSOR_TEST_WEIGHT_INDEX_IMAGE");
        ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
        opts.profile_graphs_in_memory = 0;
        opts.profile_probabilities_in_memory = 1;
        opts.cluster_max_iters = 2;
        const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
        const GlobalParams params =
            read_global_params(chunk_component_params_path(fixture.store, 1));
        std::vector<std::int32_t> labels;
        for (int id : ids) {
            const MoleculeData data = store.load_chunk(id);
            const std::vector<std::int32_t> part =
                read_labels(chunk_labels_path(fixture.store, id),
                            static_cast<std::size_t>(data.n_molecules()));
            labels.insert(labels.end(), part.begin(), part.end());
        }
        return std::make_tuple(
            params.cluster_profiles ? params.cluster_profiles->steps
                                    : std::vector<Eigen::MatrixXd>{},
            labels);
    };
    const auto [double_trajectory, double_labels] = run(false);
    for (const auto& info : phase1) {
        std::string detail;
        EXPECT_TRUE(mrf_fit_graph_matches_reference(fixture.store, info, quantiles,
                                                    /*second_graph=*/false, &detail))
            << "chunk " << info.chunk_id << ": " << detail;
    }
    const auto [index_trajectory, index_labels] = run(true);
    expect_trajectory_bitwise(index_trajectory, double_trajectory, "weight-index image");
    EXPECT_EQ(index_labels, double_labels);
    unsetenv("BAYSOR_TEST_WEIGHT_INDEX_IMAGE");
    for (const auto& info : phase1) {
        std::string detail;
        EXPECT_TRUE(mrf_fit_graph_matches_reference(fixture.store, info, quantiles,
                                                    /*second_graph=*/false, &detail))
            << "chunk " << info.chunk_id << ": " << detail;
    }
}

TEST(MrfChunks, ACacheOfAnOlderVersionIsRebuilt) {
    TempDir dir("mrf_version");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);
    const std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(fixture.store, ids, 10);
    const double piece_factor = piece_normalization_factor(phase1);
    const ChunkQuantiles quantiles = compute_chunk_quantiles(
        fixture.store, phase1, piece_factor, /*all_rows_core=*/false);
    ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
    opts.profile_graphs_in_memory = 0;
    opts.profile_probabilities_in_memory = 1;
    opts.cluster_max_iters = 1;
    fit_chunk_component(fixture.store, 1, opts);

    // Rewrite the version field (the 12-byte magic, then the int32) to the
    // previous format's number: a resumed store holds such caches (version 4
    // held the encoded half list), and the fit must rebuild them rather than
    // read an image as a half list.
    const std::int32_t old_version = 4;
    for (const auto& info : phase1) {
        const std::string path = chunk_mrf_fit_graph_path(fixture.store, info.chunk_id);
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(file) << path;
        file.seekp(12);
        file.write(reinterpret_cast<const char*>(&old_version), sizeof(old_version));
        file.close();
        ASSERT_TRUE(file) << path;
    }
    // The next fit rewrites every cache: the graph still matches the builder
    // and the file carries the current version again.
    fit_chunk_component(fixture.store, 1, opts);
    for (const auto& info : phase1) {
        std::string detail;
        EXPECT_TRUE(mrf_fit_graph_matches_reference(fixture.store, info, quantiles,
                                                    /*second_graph=*/false, &detail))
            << "chunk " << info.chunk_id << ": " << detail;
        const std::string path = chunk_mrf_fit_graph_path(fixture.store, info.chunk_id);
        std::ifstream file(path, std::ios::binary);
        ASSERT_TRUE(file) << path;
        file.seekg(12);
        std::int32_t version = 0;
        file.read(reinterpret_cast<char*>(&version), sizeof(version));
        EXPECT_EQ(version, 5) << path;
    }
}

TEST(MrfChunks, ProfileAndNoiseLogEveryIterationWithoutVerbose) {
    TempDir dir("mrf_iteration_log");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
    opts.verbose = false;
    opts.log = true;
    opts.profile_graphs_in_memory = 0;
    opts.profile_probabilities_in_memory = 0;

    auto sink = std::make_shared<baysor_test::CapturingSink>();
    ChunkComponentFit fit;
    {
        baysor_test::LoggerGuard guard(sink);
        fit = fit_chunk_component(fixture.store, 1, opts);
    }
    const std::string logs = sink->data();
    auto count = [&](const std::string& needle) {
        std::size_t n = 0;
        for (std::size_t at = logs.find(needle); at != std::string::npos;
             at = logs.find(needle, at + needle.size())) {
            ++n;
        }
        return n;
    };
    ASSERT_GT(fit.profile_iterations, 0);
    ASSERT_EQ(fit.profile_above_tol_fracs.size(),
              static_cast<std::size_t>(fit.profile_iterations));
    EXPECT_EQ(fit.profile_above_tol_fracs.size(), fit.profile_max_diffs.size());
    EXPECT_EQ(fit.profile_above_tol_fracs.size(), fit.profile_change_fracs.size());
    for (double frac : fit.profile_above_tol_fracs) {
        EXPECT_GE(frac, 0.0);
        EXPECT_LE(frac, 1.0);
    }
    // The change fraction counts core rows only, like its denominator: a
    // piece with halos repeats the halo's molecules, so counting them too made
    // the share exceed 1 on every iteration.
    ASSERT_FALSE(fit.profile_change_fracs.empty());
    for (double frac : fit.profile_change_fracs) {
        EXPECT_GE(frac, 0.0);
        EXPECT_LE(frac, 1.0);
    }
    ASSERT_FALSE(fit.chunks.empty());
    ASSERT_GT(fit.chunks.front().iterations, 0);
    EXPECT_EQ(count("Profile iteration "), static_cast<std::size_t>(fit.profile_iterations));
    EXPECT_EQ(count("Noise iteration "),
              static_cast<std::size_t>(fit.chunks.front().iterations));
    EXPECT_NE(logs.find("MB read"), std::string::npos) << logs;
    EXPECT_NE(logs.find("GB read"), std::string::npos) << logs;
    // The prefetch runs in the file mode and reports its wait in both loops.
    EXPECT_NE(logs.find("prefetch wait"), std::string::npos) << logs;
}

#if defined(__linux__)
TEST(ChunkIo, PrefetchWarmsThePageCache) {
    TempDir dir("chunk_io_prefetch");
    const std::string path = dir.file("warm.bin");
    const std::size_t bytes = 8u << 20;
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out) << path;
        std::vector<char> data(bytes, 0x5a);
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
#if defined(__linux__)
    // tmpfs keeps every page resident (its pages are the page cache), so the
    // drop and the warm-up cannot be observed there.
    struct statfs fs {};
    if (::statfs(dir.path.c_str(), &fs) == 0 && static_cast<long>(fs.f_type) == 0x01021994)
        GTEST_SKIP() << "the temp directory is tmpfs, whose pages cannot be dropped";
#endif
    // Open for writing so that the file's dirty pages can be flushed before
    // the drop (a read-only descriptor cannot fsync on every platform).
    const int fd = ::open(path.c_str(), O_RDWR);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::fsync(fd), 0);
    const std::size_t page = 4096;
    auto resident_pages = [&]() {
        void* map = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        EXPECT_NE(map, MAP_FAILED);
        std::vector<unsigned char> flags((bytes + page - 1) / page);
        const int rc = ::mincore(map, bytes, flags.data());
        EXPECT_EQ(rc, 0);
        std::int64_t resident = 0;
        for (unsigned char value : flags) resident += value & 1u;
        ::munmap(map, bytes);
        return resident;
    };
    // Drop the file's pages, then ask the helper to warm it.
    ASSERT_EQ(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), 0);
    const std::int64_t cold = resident_pages();
    PageCachePrefetcher prefetcher;
    prefetcher.start({path});
    EXPECT_LT(prefetcher.wait(), 1.0) << "issuing the read requests must not block";
    // WILLNEED starts the reads and returns; the kernel fills the cache in the
    // background, so poll for the pages the helper asked for.
    // Every page of the file, not half of them: one request is clamped to the
    // device's read-ahead size (128 KiB on the Projects disk), and the helper
    // issues requests of that size.
    const std::int64_t all_pages = static_cast<std::int64_t>(bytes / page);
    std::int64_t warm = 0;
    for (int attempt = 0; attempt < 250 && warm < all_pages; ++attempt) {
        warm = resident_pages();
        if (warm < all_pages) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ::close(fd);
    EXPECT_GE(warm, all_pages)
        << "prefetch warmed " << warm << " of " << (bytes / page) << " pages (cold " << cold
        << ")";
}
#endif

TEST(MrfChunks, IndependentModeMatchesARunOnEveryChunk) {
    TempDir dir("mrf_independent");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    const ChunkFitOptions opts = mrf_fit_options(/*shared=*/false);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
    ASSERT_GE(fit.chunks.size(), 2u);
    ChunkStore store(fixture.store);
    for (const auto& chunk : fit.chunks) {
        MoleculeData data = store.load_chunk(chunk.chunk_id);
        const MonolithRun mono = run_monolith(std::move(data), /*nn_id=*/10, 0.2);
        ClusteringOptions clustering;
        clustering.method = ClusterMethod::Mrf;
        clustering.n_clusters = 4;
        std::vector<Eigen::MatrixXd> trajectory;
        clustering.recorded_trajectory = &trajectory;
        const ClusteringResult expected = cluster_molecules(
            Eigen::MatrixXd(), mono.data.gene, mono.molecule_graph, mono.data.confidence, clustering,
            /*verbose=*/false);

        const GlobalParams params =
            read_global_params(chunk_params_path(fixture.store, chunk.chunk_id));
        ASSERT_TRUE(params.cluster_profiles.has_value());
        expect_trajectory_bitwise(params.cluster_profiles->steps, trajectory,
                                  "independent chunk trajectory");
        expect_labels_match(fixture.store, chunk.chunk_id, mono.data, expected.assignment);
    }
}

TEST(MrfChunks, SingleChunkSparseMatrixMatchesMonolith) {
    TempDir dir("mrf_sparse");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1,
                                             /*min_molecules_per_gene=*/1,
                                             /*n_gene_names=*/3500);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
    MoleculeData all = load_molecules(fixture.csv, mol, prior);
    const MonolithRun mono = run_monolith(std::move(all), /*nn_id=*/10, 0.2);
    const ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
    ASSERT_EQ(fit.chunks.size(), 1u);

    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    const std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(fixture.store, ids, 10);
    const double piece_factor = piece_normalization_factor(phase1);
    const ChunkQuantiles quantiles = compute_chunk_quantiles(
        fixture.store, phase1, piece_factor, /*all_rows_core=*/false);
    const Eigen::SparseMatrix<double> chunk_matrix =
        chunk_gene_pair_matrix_sparse(fixture.store, phase1, quantiles);
    const Eigen::SparseMatrix<double> monolith_matrix = detail::sparse_gene_spatial_cor(
        mono.data.gene, mono.data.confidence, mono.molecule_graph);
    ASSERT_EQ(chunk_matrix.rows(), monolith_matrix.rows());
    ASSERT_EQ(chunk_matrix.cols(), monolith_matrix.cols());
    ASSERT_EQ(chunk_matrix.nonZeros(), monolith_matrix.nonZeros());
    for (int c = 0; c < chunk_matrix.cols(); ++c) {
        Eigen::SparseMatrix<double>::InnerIterator a(chunk_matrix, c);
        Eigen::SparseMatrix<double>::InnerIterator b(monolith_matrix, c);
        for (; a; ++a, ++b) {
            ASSERT_TRUE(static_cast<bool>(b)) << "missing entry in column " << c;
            ASSERT_EQ(a.row(), b.row());
            EXPECT_EQ(std::memcmp(&a.value(), &b.value(), sizeof(double)), 0)
                << "entry " << a.row() << "," << c;
        }
        EXPECT_FALSE(static_cast<bool>(b)) << "extra entry in column " << c;
    }
}

// ===========================================================================
// The exact quantiles at computed bin edges
// ===========================================================================
//
// `chunk_fits.cpp` counts a stream value into a bin with one floating-point
// expression (`histogram_bin` / `sub_bin`) and, in an earlier version,
// collected the refinement pass with a range test built from another one
// (`[bin_log_lo, bin_log_hi)`). Near a bin edge the two disagree by one
// rounding: a value counted in one bin was collected from its neighbour,
// which threw "a refinement bin changed between passes" on a whole-slide run
// -- or, when the counts cancelled, silently picked a wrong rank. The tests
// below put values exactly on the computed edges and their nextafter
// neighbours and require the streamed quantiles to equal a full sort.

/// The exact-quantile bin arithmetic of `data_loading/chunk_fits.cpp`,
/// replicated: the implementation keeps it internal and the tests need the
/// same edges to build the adversarial streams.
constexpr std::int64_t kQBins = 1 << 20;
constexpr double kQLogLo = -30.0;
constexpr double kQLogHi = 30.0;

double q_clamp_log(double v) {
    if (!(v > kQLogLo)) return kQLogLo;
    const double hi = std::nextafter(kQLogHi, kQLogLo);
    return v < hi ? v : hi;
}

std::int64_t q_histogram_bin(double logv) {
    const double x = (q_clamp_log(logv) - kQLogLo) / (kQLogHi - kQLogLo) *
                     static_cast<double>(kQBins);
    return std::clamp<std::int64_t>(static_cast<std::int64_t>(x), 0, kQBins - 1);
}

double q_bin_log_lo(std::int64_t bin) {
    return kQLogLo + (kQLogHi - kQLogLo) * static_cast<double>(bin) /
                     static_cast<double>(kQBins);
}

double q_bin_log_hi(std::int64_t bin) {
    return kQLogLo + (kQLogHi - kQLogLo) * static_cast<double>(bin + 1) /
                     static_cast<double>(kQBins);
}

std::int64_t q_sub_bin(double logv, double lo, double hi) {
    const double v = q_clamp_log(logv);
    if (!(v > lo)) return 0;
    if (!(v < hi)) return kQBins - 1;
    const double x = (v - lo) / (hi - lo) * static_cast<double>(kQBins);
    return std::clamp<std::int64_t>(static_cast<std::int64_t>(x), 0, kQBins - 1);
}

/// A raw value whose `log10(max(v, 1e-30))` is exactly `target`, so the
/// pipeline feeds exactly that log value to the quantile machinery. Not every
/// double is in the image of `log10`; search a few ulps around `10^target`
/// and return -1 when the target is unreachable.
double raw_for_log(double target) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    double up = std::pow(10.0, target);
    double down = up;
    for (int i = 0; i <= 32; ++i) {
        if (std::log10(up) == target) return up;
        if (std::log10(down) == target) return down;
        up = std::nextafter(up, kInf);
        down = std::nextafter(down, -kInf);
    }
    return -1.0;
}

/// A synthetic `chunk-1.nbr` holding exactly these distances and edge
/// lengths (every row core, every edge counted, normalisation factor 1), so
/// a test can place values exactly where the quantile arithmetic looks.
void write_nbr_quantiles(const std::string& dir, const std::vector<double>& distances,
                         const std::vector<double>& lengths) {
    const std::int64_t n = static_cast<std::int64_t>(distances.size());
    const std::int64_t e = static_cast<std::int64_t>(lengths.size());
    const std::string path = chunk_nbr_path(dir, 1);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(static_cast<bool>(out)) << "cannot write " << path;
    std::array<char, 256> header{};
    const char magic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'N', 'B', 'R', '\0', '\0', '\0'};
    std::memcpy(header.data(), magic, sizeof(magic));
    std::size_t off = sizeof(magic);
    auto put = [&](const void* p, std::size_t bytes) {
        std::memcpy(header.data() + off, p, bytes);
        off += bytes;
    };
    const std::int32_t version = 1, chunk_id = 1, zero32 = 0, nn_id = 10;
    put(&version, sizeof(version));
    put(&chunk_id, sizeof(chunk_id));
    put(&zero32, sizeof(zero32));          // component
    put(&zero32, sizeof(zero32));          // local_id
    put(&zero32, sizeof(zero32));          // flags (2-D)
    put(&nn_id, sizeof(nn_id));
    const std::int64_t n_core = n, n_counted = e;
    put(&n, sizeof(n));
    put(&n_core, sizeof(n_core));
    put(&e, sizeof(e));
    put(&n_counted, sizeof(n_counted));
    const std::int64_t distance_offset = 256;
    const std::int64_t core_offset = distance_offset + n * 8;
    const std::int64_t prior_offset = core_offset + n;
    const std::int64_t src_offset = prior_offset + n * 4;
    const std::int64_t dst_offset = src_offset + e * 4;
    const std::int64_t length_offset = dst_offset + e * 4;
    const std::int64_t counted_offset = length_offset + e * 8;
    const std::int64_t row_offset = counted_offset + e;
    for (std::int64_t v : {distance_offset, core_offset, prior_offset, src_offset, dst_offset,
                           length_offset, counted_offset, row_offset}) {
        put(&v, sizeof(v));
    }
    const double normalization_factor = 1.0;
    put(&normalization_factor, sizeof(normalization_factor));
    const double bbox[6] = {0, 0, 0, 0, 0, 0};
    put(bbox, sizeof(bbox));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    auto write_section = [&](const void* data, std::int64_t bytes) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    };
    write_section(distances.data(), n * 8);
    std::vector<std::uint8_t> flags(static_cast<std::size_t>(n), 1);
    write_section(flags.data(), n);
    std::vector<std::int32_t> prior(static_cast<std::size_t>(n), 0);
    write_section(prior.data(), n * 4);
    std::vector<std::int32_t> endpoints(static_cast<std::size_t>(e), 0);
    write_section(endpoints.data(), e * 4);   // src
    write_section(endpoints.data(), e * 4);   // dst
    write_section(lengths.data(), e * 8);
    std::vector<std::uint8_t> counted(static_cast<std::size_t>(e), 1);
    write_section(counted.data(), e);
    std::vector<std::int32_t> store_row(static_cast<std::size_t>(n), 0);
    write_section(store_row.data(), n * 4);
    out.flush();
    ASSERT_TRUE(static_cast<bool>(out)) << "cannot write " << path;
}

/// The streamed quantiles of these values (one synthetic chunk).
ChunkQuantiles quantiles_of_values(const std::string& dir,
                                   const std::vector<double>& distances,
                                   const std::vector<double>& lengths) {
    write_nbr_quantiles(dir, distances, lengths);
    ChunkPhase1Info info;
    info.chunk_id = 1;
    return compute_chunk_quantiles(dir, {info}, 1.0, /*all_rows_core=*/true);
}

/// The same quantiles from a full `std::sort` of the values, with
/// `quantile_interpolation()`'s ranks -- the definition the streamed result
/// must equal.
void reference_quantiles(const std::vector<double>& distances,
                         const std::vector<double>& lengths, ChunkQuantiles* out) {
    out->q10 = quantile_of(distances, 0.1);
    out->q90 = quantile_of(distances, 0.9);
    out->noise_min_edge_length = quantile_of(lengths, 0.3);
    std::vector<double> logs(lengths.size());
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        logs[i] = std::log10(std::max(lengths[i], 1e-30));
    }
    const double median_log = quantile_of(logs, 0.5);
    std::vector<double> devs(logs.size());
    for (std::size_t i = 0; i < logs.size(); ++i) {
        devs[i] = std::abs(logs[i] - median_log);
    }
    const double mad = quantile_of(devs, 0.5) * 1.4826;
    out->long_edge_threshold_log = median_log + 2.0 * mad;

    std::vector<double> kept;
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        if (logs[i] < out->long_edge_threshold_log) kept.push_back(lengths[i]);
    }
    out->min_edge_length = kept.empty()
        ? out->noise_min_edge_length
        : quantile_of(kept, 0.3);
    out->n_distances = static_cast<std::int64_t>(distances.size());
    out->n_edges = static_cast<std::int64_t>(lengths.size());
    out->n_kept_edges = static_cast<std::int64_t>(kept.size());
    out->normalization_factor = 1.0;
}

void expect_quantiles_equal(const ChunkQuantiles& got, const ChunkQuantiles& ref,
                            const char* what) {
    EXPECT_EQ(std::memcmp(&got.q10, &ref.q10, sizeof(double)), 0) << what << ": q10";
    EXPECT_EQ(std::memcmp(&got.q90, &ref.q90, sizeof(double)), 0) << what << ": q90";
    EXPECT_EQ(std::memcmp(&got.noise_min_edge_length, &ref.noise_min_edge_length,
                          sizeof(double)), 0) << what << ": noise_min_edge_length";
    EXPECT_EQ(std::memcmp(&got.long_edge_threshold_log, &ref.long_edge_threshold_log,
                          sizeof(double)), 0)
        << what << ": long_edge_threshold_log " << std::setprecision(17)
        << got.long_edge_threshold_log << " vs " << ref.long_edge_threshold_log
        << " (diff " << (got.long_edge_threshold_log - ref.long_edge_threshold_log) << ")";
    EXPECT_EQ(std::memcmp(&got.min_edge_length, &ref.min_edge_length, sizeof(double)), 0)
        << what << ": min_edge_length " << std::setprecision(17) << got.min_edge_length << " vs "
        << ref.min_edge_length;
    EXPECT_EQ(got.n_distances, ref.n_distances) << what;
    EXPECT_EQ(got.n_edges, ref.n_edges) << what;
    EXPECT_EQ(got.n_kept_edges, ref.n_kept_edges) << what;
}

/// RAII: restore the production collect cap even after a failed ASSERT.
struct CollectCapGuard {
    explicit CollectCapGuard(std::int64_t cap) { set_collect_cap_for_tests(cap); }
    ~CollectCapGuard() { set_collect_cap_for_tests(0); }
    CollectCapGuard(const CollectCapGuard&) = delete;
    CollectCapGuard& operator=(const CollectCapGuard&) = delete;
};

// Values exactly on the computed top-level bin edges and their nextafter
// neighbours. The default cap collects at the top level, where the old range
// test disagreed with the counting index and threw "a refinement bin changed
// between passes"; the fix defines membership by the counting index itself,
// so the result is exactly the full sort.
TEST(ChunkFits, ExactQuantilesAtComputedBinEdges) {
    TempDir dir("chunk_quant_edges");
    // log10 ≈ -14: pow/log10 round-trip exactly here (near 0 the ulps of the
    // log are far finer than the gap between consecutive log10 outputs, so
    // most edge values would be unreachable as a log10 of a double).
    const std::int64_t bin = 279620;
    std::vector<double> logs;
    std::vector<std::int64_t> edge_bins;
    int disagreeing = 0;
    for (std::int64_t b : {bin - 1, bin, bin + 1}) {
        for (double edge : {q_bin_log_lo(b), q_bin_log_hi(b)}) {
            for (double t : {std::nextafter(edge, -std::numeric_limits<double>::infinity()),
                             edge,
                             std::nextafter(edge, std::numeric_limits<double>::infinity())}) {
                const bool known =
                    std::find(logs.begin(), logs.end(), t) != logs.end();
                if (!known) {
                    logs.push_back(t);
                    edge_bins.push_back(b);
                }
            }
        }
    }
    std::vector<double> distances;
    for (std::size_t i = 0; i < logs.size(); ++i) {
        const double raw = raw_for_log(logs[i]);
        ASSERT_GE(raw, 0.0) << "log10 value " << std::setprecision(20) << logs[i]
                            << " is not representable";
        ASSERT_EQ(std::log10(std::max(raw, 1e-30)), logs[i]);
        distances.push_back(raw);
        // This construction must actually exercise the disagreement: the
        // value is inside the edge's bin by the range form but counted into
        // a different bin by the counting form (or vice versa).
        const std::int64_t b = edge_bins[i];
        const bool in_range = logs[i] >= q_bin_log_lo(b) && logs[i] < q_bin_log_hi(b);
        if (in_range != (q_histogram_bin(logs[i]) == b)) ++disagreeing;
    }
    ASSERT_GT(disagreeing, 0) << "no edge value where the two index forms disagree";

    const std::vector<double> lengths = {1e-3, 1e-2, 1e-1};
    const ChunkQuantiles q = quantiles_of_values(dir.path.string(), distances, lengths);
    ChunkQuantiles ref;
    reference_quantiles(distances, lengths, &ref);
    expect_quantiles_equal(q, ref, "bin edges");
}

// The same edge values with the collect cap forced down: the request has to
// narrow through sub-bins, where the old code dropped a value counted in the
// bin from the refinement pass and threw "a refinement rank is outside its
// bin". The sub-bin edge values are included so the narrow arithmetic sees
// values on `lo + (hi - lo) * k / N` as well.
TEST(ChunkFits, ExactQuantilesAtComputedBinEdgesNarrowMode) {
    TempDir dir("chunk_quant_edges_narrow");
    std::vector<double> logs;
    std::int64_t bin = 0;
    constexpr double kInf = std::numeric_limits<double>::infinity();
    for (std::int64_t b = 279621; b <= 279684 && logs.empty(); ++b) {
        const double lo = q_bin_log_lo(b);
        const double hi = q_bin_log_hi(b);
        std::vector<double> cand;
        for (double edge : {lo, hi}) {
            for (double t : {std::nextafter(edge, -kInf), edge,
                             std::nextafter(edge, kInf)}) {
                if (q_histogram_bin(t) != b) continue;
                if (std::find(cand.begin(), cand.end(), t) == cand.end()) {
                    cand.push_back(t);
                }
            }
        }
        // Two values on a sub-bin edge inside the bin: they exercise the
        // narrow-mode arithmetic and stay consistent for both versions.
        const std::int64_t sub = kQBins / 2;
        const double s = lo + (hi - lo) * static_cast<double>(sub) /
                              static_cast<double>(kQBins);
        for (double t : {s, std::nextafter(s, kInf)}) {
            if (q_histogram_bin(t) == b && t >= lo && t < hi &&
                std::find(cand.begin(), cand.end(), t) == cand.end()) {
                cand.push_back(t);
            }
        }
        std::int64_t missing = 0;
        for (double t : cand) {
            if (t < lo || !(t < hi)) ++missing;
        }
        // `missing` values are counted in bin b but lie outside the old
        // range test's [lo, hi): the old narrow pass lost them, and with at
        // most 11 values the q90 rank n-1 lands beyond what it counted.
        if (missing >= 1 && cand.size() >= 4 && cand.size() <= 11) {
            bin = b;
            logs = cand;
        }
    }
    ASSERT_GT(bin, 0) << "no bin with an edge value counted inside it from outside";
    // The interior values sit on the sub-bin edge of sub = kQBins / 2, so the
    // narrow pass sees values exactly on `lo + (hi - lo) * k / N` too.
    {
        const double lo = q_bin_log_lo(bin);
        const double hi = q_bin_log_hi(bin);
        const double sub_edge = lo + (hi - lo) * static_cast<double>(kQBins / 2) /
                                    static_cast<double>(kQBins);
        EXPECT_EQ(q_sub_bin(sub_edge, lo, hi), kQBins / 2);
    }
    std::vector<double> distances;
    for (double t : logs) {
        const double raw = raw_for_log(t);
        ASSERT_GE(raw, 0.0) << "log10 value is not representable";
        ASSERT_EQ(std::log10(std::max(raw, 1e-30)), t);
        distances.push_back(raw);
    }
    ASSERT_GT(static_cast<std::int64_t>(distances.size()), 3);

    const std::vector<double> lengths = {1e-3, 1e-2, 1e-1};
    // Cap 3: the narrowed bin holds at most the three values of one edge
    // group, so the fixed code collects at depth 1 (a sub-bin count above
    // the cap would narrow forever -- the same for the old code), while the
    // old code has already lost the `missing` value and the q90 rank falls
    // outside what it counted.
    const CollectCapGuard cap(3);   // forces the requests through narrow mode
    const ChunkQuantiles q = quantiles_of_values(dir.path.string(), distances, lengths);
    ChunkQuantiles ref;
    reference_quantiles(distances, lengths, &ref);
    expect_quantiles_equal(q, ref, "narrow bin edges");
}

// The streamed quantiles of random streams equal a full sort over many
// seeds: heavy ties (a pool of magnitudes repeated five times) and values
// clamped at kLogLo/kLogHi (0, 1e-300, 1e40, 1e300). Half the seeds run
// with a collect cap of 16, under which the dense cluster of 70 distinct
// values in one histogram bin forces the q90 requests through the narrow
// path while every tie group (5 values) still collects directly -- a tie
// group larger than the cap would narrow forever, the same for the old code.
TEST(ChunkFits, StreamedQuantilesMatchFullSortOverSeeds) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    for (unsigned seed = 1; seed <= 12; ++seed) {
        TempDir dir("chunk_quant_random");
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> magnitude(-30.0, 10.0);
        std::vector<double> pool;
        for (int i = 0; i < 12; ++i) pool.push_back(std::pow(10.0, magnitude(rng)));

        std::vector<double> distances;
        // Heavy ties: twelve magnitudes, five copies each, all below the
        // cluster, plus ten fresh values and the clamped-at-kLogLo sentinels.
        for (double v : pool) {
            for (int copy = 0; copy < 5; ++copy) distances.push_back(v);
        }
        for (int i = 0; i < 10; ++i) distances.push_back(std::pow(10.0, magnitude(rng)));
        for (double v : {0.0, 1e-30, 1e-300}) distances.push_back(v);
        // A dense cluster: 70 distinct values inside one histogram bin
        // (log10 in [15, 16), spread 4e-5 around the bin centre, spacing far
        // above a sub-bin width so each value sits in its own sub-bin). The
        // q90 ranks land in the cluster, so with the cap the requests must
        // narrow; without it they collect at the top level.
        const double u_c = 15.0 + static_cast<double>(rng() % 1000) / 1000.0;
        const std::int64_t cluster_bin = q_histogram_bin(u_c);
        const double centre = 0.5 * (q_bin_log_lo(cluster_bin) + q_bin_log_hi(cluster_bin));
        const double spacing = 4e-5 / 69.0;
        bool cluster_reachable = false;
        std::vector<double> cluster;
        for (int attempt = 0; attempt < 4 && !cluster_reachable; ++attempt) {
            cluster.clear();
            cluster_reachable = true;
            for (int j = 0; j < 70; ++j) {
                const double t = centre + (static_cast<double>(j) - 34.5) * spacing;
                const double raw = raw_for_log(t);
                if (raw < 0.0 || std::log10(std::max(raw, 1e-30)) != t ||
                    q_histogram_bin(t) != cluster_bin) {
                    cluster_reachable = false;
                    break;
                }
                cluster.push_back(raw);
            }
        }
        ASSERT_TRUE(cluster_reachable) << "cluster logs are not representable";
        distances.insert(distances.end(), cluster.begin(), cluster.end());
        // The clamped-at-kLogHi sentinels above the cluster.
        for (double v : {1e30, 1e40, 1e300}) distances.push_back(v);
        ASSERT_EQ(distances.size(), 146u);

        std::vector<double> lengths;
        for (double v : pool) {
            for (int copy = 0; copy < 5; ++copy) lengths.push_back(v);
        }
        for (int i = 0; i < 40; ++i) lengths.push_back(std::pow(10.0, magnitude(rng)));
        for (double v : {1e-30, 1e-300, 1e30, 1e40}) lengths.push_back(v);

        // Odd seeds: cap 16 (the cluster's 70 values narrow, tie groups of
        // 5 and every other bin collect); even seeds: the production cap.
        const CollectCapGuard cap(seed % 2 == 1 ? 16 : 0);
        const ChunkQuantiles q = quantiles_of_values(dir.path.string(), distances, lengths);
        ChunkQuantiles ref;
        reference_quantiles(distances, lengths, &ref);
        expect_quantiles_equal(q, ref, ("seed " + std::to_string(seed)).c_str());
    }
}

// The prepared adjacency: the normalize + duplicate search is shared by the
// confidence stage's graph and the graph stage's recomputation, which the
// monolith takes with fresh jitter draws. The result must stay bitwise the one
// `adjacency_list` builds twice, and the draws must be the same.
TEST(ChunkFits, PreparedAdjacencyMatchesTheFullBuild) {
    for (const bool duplicates : {false, true}) {
        for (const bool three_d : {false, true}) {
            TempDir dir("chunk_adjacency");
            std::mt19937 rng(duplicates ? 5 : 6);
            std::uniform_real_distribution<double> coord(0.0, 100.0);
            const int dims = three_d ? 3 : 2;
            Eigen::MatrixXd points(dims, 2000);
            for (int i = 0; i < points.cols(); ++i) {
                for (int d = 0; d < dims; ++d) points(d, i) = coord(rng);
            }
            if (duplicates) {
                // Duplicate points exactly: the jitter moves them.
                for (int i = 0; i < 200; ++i) points.col(i) = points.col(2000 - 1 - i);
            }
            baysor_test::GlobalRngGuard guard;
            const std::array<std::uint64_t, 4> saved = global_xoshiro_rng().state();

            // The two builds as phase 1 makes them: the same draws, the same
            // positions, the same edge order.
            reset_global_xoshiro_rng();
            AdjacencyResult<baysor::NarrowMoleculeIndex> first =
                adjacency_list<baysor::NarrowMoleculeIndex>(points, /*filter=*/false);
            const std::array<std::uint64_t, 4> after_first = global_xoshiro_rng().state();
            AdjacencyResult<baysor::NarrowMoleculeIndex> second =
                adjacency_list<baysor::NarrowMoleculeIndex>(points, /*filter=*/false);
            global_xoshiro_rng().set_state(saved);

            reset_global_xoshiro_rng();
            Eigen::MatrixXd normalized = points;
            double normalization_factor = 1.0;
            normalize_points_only(normalized, &normalization_factor);
            const AdjacencyPreparation preparation = prepare_adjacency(normalized);
            Eigen::MatrixXd first_points = normalized;
            AdjacencyResult<baysor::NarrowMoleculeIndex> prepared_first =
                adjacency_list_normalized<baysor::NarrowMoleculeIndex>(
                    std::move(first_points), preparation, /*filter=*/false,
                    /*n_mads=*/2.0, /*k_adj=*/5, AdjacencyType::Auto, normalization_factor);
            const std::array<std::uint64_t, 4> after_prepared_first =
                global_xoshiro_rng().state();
            Eigen::MatrixXd second_points = points;
            normalize_points_only(second_points);
            AdjacencyResult<baysor::NarrowMoleculeIndex> prepared_second =
                adjacency_list_normalized<baysor::NarrowMoleculeIndex>(
                    std::move(second_points), preparation, /*filter=*/false,
                    /*n_mads=*/2.0, /*k_adj=*/5, AdjacencyType::Auto, normalization_factor);
            global_xoshiro_rng().set_state(saved);

            EXPECT_EQ(after_prepared_first, after_first);
            EXPECT_DOUBLE_EQ(normalization_factor, first.normalization_factor);
            // Both graphs record the same normalization factor (the `.mgraph`
            // header and the segmentation's thresholds read it).
            EXPECT_DOUBLE_EQ(prepared_first.normalization_factor, first.normalization_factor);
            EXPECT_DOUBLE_EQ(prepared_second.normalization_factor, second.normalization_factor);
            EXPECT_EQ(prepared_first.normalize_rng_draws, first.normalize_rng_draws);
            EXPECT_EQ(preparation.rng_draws, first.normalize_rng_draws);
            EXPECT_EQ(prepared_first.edge_src, first.edge_src);
            EXPECT_EQ(prepared_first.edge_dst, first.edge_dst);
            EXPECT_EQ(std::memcmp(prepared_first.edge_dists.data(), first.edge_dists.data(),
                                  first.edge_dists.size() * sizeof(double)), 0);
            EXPECT_EQ(prepared_second.edge_src, second.edge_src);
            EXPECT_EQ(prepared_second.edge_dst, second.edge_dst);
            EXPECT_EQ(std::memcmp(prepared_second.edge_dists.data(), second.edge_dists.data(),
                                  second.edge_dists.size() * sizeof(double)), 0);
            if (duplicates) {
                EXPECT_GT(first.normalize_rng_draws, 0);
                // The second build is a different graph (fresh draws).
                EXPECT_GT(second.edge_src.size(), 0u);
                EXPECT_FALSE(second.edge_src == first.edge_src &&
                             second.edge_dists == first.edge_dists);
            } else {
                EXPECT_EQ(first.normalize_rng_draws, 0);
            }
        }
    }
}

// The fast path (three passes) against the refinement path (six or more) on
// the same values: every quantile must be bitwise equal and both must equal the
// full sort. The collect cap is the switch between the two paths: with cap 1 no
// bin qualifies for the fast collect and `compute_chunk_quantiles` falls back to
// the refinement, with the production cap it takes the fast path.
TEST(ChunkFits, FastQuantilesEqualTheRefinementOverSeeds) {
    for (unsigned seed = 1; seed <= 16; ++seed) {
        TempDir dir("chunk_quant_fast");
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> magnitude(-30.0, 10.0);
        std::vector<double> distances;
        std::vector<double> lengths;
        // A wide spread, many distinct values and heavy ties, plus the clamped
        // sentinels: the MAD bracket, the threshold and the kept rank all get
        // exercised in different places of the log range.
        for (int i = 0; i < 400; ++i) {
            const double v = std::pow(10.0, magnitude(rng));
            distances.push_back(v);
            lengths.push_back(v);
            if (i % 7 == 0) {
                for (int copy = 0; copy < 3; ++copy) {
                    distances.push_back(v);
                    lengths.push_back(v);
                }
            }
        }
        for (double v : {0.0, 1e-30, 1e-300, 1e30, 1e300}) lengths.push_back(v);
        for (double v : {0.0, 1e-30, 1e-300, 1e30, 1e300}) distances.push_back(v);

        const ChunkQuantiles fast = quantiles_of_values(dir.path.string(), distances, lengths);
        ChunkPhase1Info info;
        info.chunk_id = 1;
        const ChunkQuantiles refined = compute_chunk_quantiles_refined_for_tests(
            dir.path.string(), {info}, 1.0, /*all_rows_core=*/true);
        ChunkQuantiles reference;
        reference_quantiles(distances, lengths, &reference);
        const std::string what = "seed " + std::to_string(seed);
        // The fast path needs three passes (histogram, plain collect, derived
        // collect), and one more when the MAD window's edges need a bin the
        // first derived collect did not read; the refinement path needs six or
        // more.
        EXPECT_GE(fast.passes, 2) << what;
        EXPECT_LE(fast.passes, 4) << what;
        EXPECT_GE(refined.passes, 6) << what;
        expect_quantiles_equal(fast, reference, what.c_str());
        expect_quantiles_equal(refined, reference, what.c_str());
    }
}

// A stream with a single repeated length: the MAD is 0 and no length is kept.
// The fast path resolves it from the bins the plain collect already read (two
// passes); the refinement path must agree bitwise.
// A rank whose bin holds more values than the collect cap: the fast path
// refines the bin instead of handing the whole stream to the narrowing path.
// The cluster's 6,000 values sit in one fine bin and agree to ~1e-12 in log,
// so the first refinement level still holds them all and the second level is
// what separates them: the fast path needs the histogram, the two refinement
// passes and the collect pass (four), where the narrowing path answers with
// one pass per level and stream (more than four on this stream).
TEST(ChunkFits, FastQuantilesRefineAboveTheCollectCap) {
    TempDir dir("chunk_quant_heavy");
    std::vector<double> distances, lengths;
    // A background over 22 decades: the median, its MAD and their derived
    // quantities sit in ordinary (sparse) bins, away from the cluster. Every
    // value is distinct (a repeated value above the cap could not be refined).
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> log_background(-20.0, 2.0);
    for (int i = 0; i < 20000; ++i) {
        const double v = std::pow(10.0, log_background(rng));
        distances.push_back(v);
        lengths.push_back(v);
    }
    // 6,000 distinct values below the background, inside one fine bin (log10
    // about -25), two ulps apart: their whole log range is far narrower than
    // a level-1 sub-bin, so the first refinement still holds them all. They
    // are the lowest ranks, so q10 falls in them and the median does not.
    const double base = std::pow(10.0, -25.0);
    for (int i = 0; i < 6000; ++i) {
        const double v = base * (1.0 + 2.0 * static_cast<double>(i) * 2.2204460492503131e-16);
        distances.push_back(v);
        lengths.push_back(v);
    }
    ASSERT_EQ(static_cast<int>(distances.size()), 26000);

    const CollectCapGuard cap(64);
    const ChunkQuantiles fast = quantiles_of_values(dir.path.string(), distances, lengths);
    ChunkPhase1Info info;
    info.chunk_id = 1;
    const ChunkQuantiles refined =
        compute_chunk_quantiles_refined_for_tests(dir.path.string(), {info}, 1.0,
                                                  /*all_rows_core=*/true);
    ChunkQuantiles ref;
    reference_quantiles(distances, lengths, &ref);
    expect_quantiles_equal(fast, ref, "fast above the collect cap");
    expect_quantiles_equal(refined, ref, "narrowing path");
    // The bound: the histogram, a refinement pass, a second refinement pass
    // and the collect pass.
    EXPECT_LE(fast.passes, 4) << "fast passes: " << fast.passes;
    EXPECT_GT(refined.passes, 4) << "narrowing passes: " << refined.passes;
    std::fprintf(stderr, "FastQuantilesRefineAboveTheCollectCap: fast %d pass(es), narrowing %d\n",
                 fast.passes, refined.passes);
    // The production cap must take the same path with the same values.
    set_collect_cap_for_tests(0);
    const ChunkQuantiles production = quantiles_of_values(dir.path.string(), distances, lengths);
    expect_quantiles_equal(production, ref, "fast at the production cap");
    EXPECT_LE(production.passes, 2) << "production passes: " << production.passes;
    std::fprintf(stderr, "FastQuantilesRefineAboveTheCollectCap: production %d pass(es)\n",
                 production.passes);
}

TEST(ChunkFits, FastQuantilesAgreeOnADegenerateStream) {
    TempDir dir("chunk_quant_degenerate");
    std::vector<double> distances(1000, 0.5);
    std::vector<double> lengths(2000, 0.25);
    const ChunkQuantiles fast = quantiles_of_values(dir.path.string(), distances, lengths);
    ChunkPhase1Info info;
    info.chunk_id = 1;
    const ChunkQuantiles refined = compute_chunk_quantiles_refined_for_tests(
        dir.path.string(), {info}, 1.0, /*all_rows_core=*/true);
    ChunkQuantiles reference;
    reference_quantiles(distances, lengths, &reference);
    expect_quantiles_equal(fast, reference, "degenerate");
    expect_quantiles_equal(refined, reference, "degenerate");
    EXPECT_LE(fast.passes, 3);
}

// FITSA-1: a value repeated more often than the collect cap at a wanted rank. The
// refinement of a bin ends at cells that agree to ~15 digits, so the repeats of one
// value stay in one cell above the cap; the fast path failed there and the
// narrowing path, which cannot separate identical values, ran 128 passes over
// all phase-1 files and threw "a quantile refinement did not converge". A cell
// above the cap is now collected as distinct values with counts.
void expect_ties_above_the_cap(std::int64_t copies, int distinct, bool tie_lengths,
                               const char* what) {
    TempDir dir("chunk_quant_ties");
    std::mt19937 rng(static_cast<unsigned>(copies));
    std::uniform_real_distribution<double> magnitude(-8.0, 4.0);
    std::vector<double> distances, lengths;
    for (int i = 0; i < distinct; ++i) {
        distances.push_back(std::pow(10.0, magnitude(rng)));
        lengths.push_back(std::pow(10.0, magnitude(rng)));
    }
    distances.insert(distances.end(), static_cast<std::size_t>(copies), 0.5);
    if (tie_lengths) lengths.insert(lengths.end(), static_cast<std::size_t>(copies), 0.25);
    const ChunkQuantiles q = quantiles_of_values(dir.path.string(), distances, lengths);
    ChunkQuantiles ref;
    reference_quantiles(distances, lengths, &ref);
    expect_quantiles_equal(q, ref, what);
    // The narrowing path would have needed 128 passes over all phase-1 files.
    EXPECT_LE(q.passes, 8) << what << ": " << q.passes << " passes";
}

TEST(ChunkFits, FastQuantilesCollectRepeatedValuesAboveTheCollectCap) {
    const CollectCapGuard cap(16);
    expect_ties_above_the_cap(2000, 300, /*tie_lengths=*/true, "ties above a cap of 16");
    expect_ties_above_the_cap(40, 300, /*tie_lengths=*/true, "ties just above a cap of 16");
}

TEST(ChunkFits, MoreThanFourMillionIdenticalValuesAtAWantedRank) {
    // The rank of q10 and q90 sits in 4,000,001 copies of one distance (500 k
    // distinct values around them), the median and the 30 % length in as many
    // copies of one length.
    expect_ties_above_the_cap(4'000'001, 499'000, /*tie_lengths=*/true,
                              "4,000,001 identical values");
}

// ===========================================================================
// The real phase-1 files of a whole-slide run (test-only entry)
// ===========================================================================

/// Read the header of a `chunk-<id>.nbr` (the layout `write_nbr_quantiles`
/// writes above) to rebuild a `ChunkPhase1Info` without re-running phase 1.
struct NbrHeaderView {
    std::int32_t flags = 0;
    std::int64_t n_rows = 0, n_core = 0, n_edges = 0, n_counted = 0;
    double normalization_factor = 1.0;
    double bbox[6] = {0, 0, 0, 0, 0, 0};
};

NbrHeaderView read_nbr_header_view(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    EXPECT_TRUE(static_cast<bool>(in)) << "cannot open " << path;
    std::array<char, 256> bytes{};
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    EXPECT_TRUE(static_cast<bool>(in)) << "cannot read " << path;
    const char magic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'N', 'B', 'R', '\0', '\0', '\0'};
    EXPECT_EQ(std::memcmp(bytes.data(), magic, sizeof(magic)), 0) << path << " is not a .nbr";
    NbrHeaderView h;
    std::size_t off = sizeof(magic);
    auto take = [&](void* p, std::size_t n) {
        std::memcpy(p, bytes.data() + off, n);
        off += n;
    };
    std::int32_t version = 0, chunk_id = 0, component = 0, local_id = 0, nn_id = 0;
    take(&version, sizeof(version));
    take(&chunk_id, sizeof(chunk_id));
    take(&component, sizeof(component));
    take(&local_id, sizeof(local_id));
    take(&h.flags, sizeof(h.flags));
    take(&nn_id, sizeof(nn_id));
    take(&h.n_rows, sizeof(h.n_rows));
    take(&h.n_core, sizeof(h.n_core));
    take(&h.n_edges, sizeof(h.n_edges));
    take(&h.n_counted, sizeof(h.n_counted));
    std::int64_t offsets[8];
    for (std::int64_t& v : offsets) take(&v, sizeof(v));
    take(&h.normalization_factor, sizeof(h.normalization_factor));
    take(h.bbox, sizeof(h.bbox));
    EXPECT_EQ(version, 1) << path;
    return h;
}

// The real check: `compute_chunk_quantiles` on the stored phase-1 files of a
// whole-slide run. Set BAYSOR_TEST_PHASE1_DIR to a store directory holding
// `chunk-<id>.nbr` files (the run's `chunks/` directory); the chunk infos
// and the piece factor are rebuilt from the `.nbr` headers, which carry the
// same per-chunk normalisation factors and bounding boxes the run logged.
// Skipped when the variable is unset, so the ordinary suite is unaffected.
TEST(ChunkFitsRealData, QuantilesOnStoredPhase1Files) {
    const char* dir_env = std::getenv("BAYSOR_TEST_PHASE1_DIR");
    if (dir_env == nullptr || *dir_env == '\0') {
        GTEST_SKIP() << "BAYSOR_TEST_PHASE1_DIR is not set";
    }
    const std::string dir(dir_env);
    std::vector<ChunkPhase1Info> infos;
    std::int64_t expect_distances = 0, expect_edges = 0;
    for (int id = 1; id <= 10000; ++id) {
        const std::string path = chunk_nbr_path(dir, id);
        if (!std::filesystem::exists(path)) break;
        const NbrHeaderView h = read_nbr_header_view(path);
        ChunkPhase1Info info;
        info.chunk_id = id;
        info.rows = h.n_rows;
        info.core_rows = h.n_core;
        info.edges = h.n_edges;
        info.counted_edges = h.n_counted;
        info.normalization_factor = h.normalization_factor;
        info.x_min = h.bbox[0];
        info.x_max = h.bbox[1];
        info.y_min = h.bbox[2];
        info.y_max = h.bbox[3];
        info.z_min = h.bbox[4];
        info.z_max = h.bbox[5];
        info.has_z = (h.flags & 1) != 0;
        infos.push_back(info);
        expect_distances += h.n_core;
        expect_edges += h.n_counted;
        std::cout << "chunk " << id << ": " << h.n_rows << " rows (" << h.n_core
                  << " core), " << h.n_edges << " edges (" << h.n_counted
                  << " counted), factor " << std::setprecision(10)
                  << h.normalization_factor << std::endl;
    }
    ASSERT_GE(infos.size(), 2u) << "no chunk-*.nbr in " << dir;
    const double piece_factor = piece_normalization_factor(infos);
    std::cout << "piece factor: " << std::setprecision(10) << piece_factor
              << ", " << infos.size() << " chunks" << std::endl;

    const auto t0 = std::chrono::steady_clock::now();
    const ChunkQuantiles q = compute_chunk_quantiles(dir, infos, piece_factor,
                                                     /*all_rows_core=*/false);
    const double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::cout << std::setprecision(17)
              << "q10=" << q.q10 << "\nq90=" << q.q90
              << "\nnoise_min_edge_length=" << q.noise_min_edge_length
              << "\nlong_edge_threshold_log=" << q.long_edge_threshold_log
              << "\nmin_edge_length=" << q.min_edge_length
              << "\nn_distances=" << q.n_distances
              << "\nn_edges=" << q.n_edges
              << "\nn_kept_edges=" << q.n_kept_edges
              << "\npasses=" << q.passes
              << "\nreported seconds=" << q.seconds
              << "\nwall seconds=" << wall << std::endl;

    EXPECT_EQ(q.n_distances, expect_distances);
    EXPECT_EQ(q.n_edges, expect_edges);
    EXPECT_GT(q.n_kept_edges, 0);
    EXPECT_TRUE(std::isfinite(q.q10) && q.q10 > 0.0);
    EXPECT_TRUE(std::isfinite(q.q90) && q.q90 > q.q10);
    EXPECT_TRUE(std::isfinite(q.noise_min_edge_length) && q.noise_min_edge_length > 0.0);
    EXPECT_TRUE(std::isfinite(q.long_edge_threshold_log));
    EXPECT_TRUE(std::isfinite(q.min_edge_length) && q.min_edge_length > 0.0);
    EXPECT_GT(q.passes, 1);
}

// The automatic in-memory/file decision of the two shared fits: with a
// --memory-limit it follows the limit and the caller's model, never the host's
// free memory, so two runs of the same plan choose the same mode on machines
// with different free memory (step 3 of the S-fixes found the choice flipping).
TEST(ChunkFits, InMemoryDecisionFollowsTheLimitNotTheHost) {
    constexpr std::int64_t kMiB = std::int64_t{1} << 20;
    MemoryBudget tight;
    tight.known = true;
    tight.available_bytes = 32 * kMiB;   // half of it is 16 MiB
    MemoryBudget roomy;
    roomy.known = true;
    roomy.available_bytes = 64 * 1024 * kMiB;
    const std::int64_t limit = 512 * kMiB;
    // With a limit: the same answer on both hosts, from bytes + reserve alone.
    for (std::int64_t bytes : {4 * kMiB, 16 * kMiB, 300 * kMiB, 600 * kMiB}) {
        for (std::int64_t reserve : {std::int64_t{0}, 100 * kMiB}) {
            const bool on_tight = decide_probabilities_in_memory(-1, bytes, reserve, limit, &tight);
            const bool on_roomy = decide_probabilities_in_memory(-1, bytes, reserve, limit, &roomy);
            EXPECT_EQ(on_tight, on_roomy)
                << bytes << " + " << reserve << " under " << limit;
            // A resident intermediate may not take more than a quarter
            // of the limit (the per-chunk stages need the rest).
            EXPECT_EQ(on_tight, bytes + reserve <= limit && bytes <= limit / 4);
        }
    }
    // Without a limit (only an explicit --chunk-size): half of the machine's
    // available memory is the documented fallback.
    EXPECT_FALSE(decide_probabilities_in_memory(-1, 20 * kMiB, 0, 0, &tight));
    EXPECT_TRUE(decide_probabilities_in_memory(-1, 20 * kMiB, 0, 0, &roomy));
    // Forced modes win over both.
    EXPECT_TRUE(decide_probabilities_in_memory(1, 1 << 30, 0, limit, &tight));
    EXPECT_FALSE(decide_probabilities_in_memory(0, 1, 0, limit, &roomy));
    // An unknown budget keeps the 2 GiB default.
    MemoryBudget unknown;
    EXPECT_TRUE(decide_probabilities_in_memory(-1, kMiB, 0, 0, &unknown));
    EXPECT_FALSE(decide_probabilities_in_memory(-1, 3 * 1024 * kMiB, 0, 0, &unknown));
}

// ===========================================================================
// The EM loops' residency: the fill rule at the fit level
// ===========================================================================

// The MRF fit's residency under the fill rule: all of it resident, a partial
// set (the probabilities and the first chunk) and files only give bitwise the
// same trajectory, labels, confidences and parameters, and the reported
// budget, resident chunks and per-iteration bytes follow the plan.
TEST(MrfChunks, TheFillRuleFillsTheBudgetAndKeepsTheResults) {
    TempDir dir("mrf_fill");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);

    // One short fit writes the caches; the fill rule's per-chunk bytes are the
    // files that fit reads.
    ChunkComponentFit first;
    {
        ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
        opts.profile_probabilities_in_memory = 1;
        opts.cluster_max_iters = 1;
        first = fit_chunk_component(fixture.store, 1, opts);
    }
    ASSERT_EQ(first.chunks.size(), ids.size());
    const int n_clusters = 4;  // mrf_fit_options
    std::int64_t rows = 0;
    std::int64_t largest_rows = 0;
    std::int64_t resident_total = 0;
    std::int64_t stream_total = 0;
    std::vector<std::int64_t> chunk_resident;
    for (const auto& chunk : first.chunks) {
        rows += chunk.rows;
        largest_rows = std::max(largest_rows, chunk.rows);
        const ChunkEmDataBytes bytes = mrf_fit_data_bytes(fixture.store, chunk.chunk_id);
        ASSERT_GT(bytes.resident_bytes, 0);
        ASSERT_GT(bytes.stream_bytes, 0);
        chunk_resident.push_back(bytes.resident_bytes);
        resident_total += bytes.resident_bytes;
        stream_total += bytes.stream_bytes;
    }
    const std::int64_t probs_bytes = rows * n_clusters * 4;
    std::vector<std::int64_t> chunk_probs;
    for (const auto& chunk : first.chunks)
        chunk_probs.push_back(chunk.rows * n_clusters * 4);
    const std::int64_t streamed = static_cast<std::int64_t>(std::llround(
        chunk_em_stream_model("EM streamed chunk (MRF)").bytes_per_row *
        static_cast<double>(largest_rows)));
    const auto limit_for_budget = [&](std::int64_t budget) {
        return kChunkEmResidencyReserve + streamed + budget;
    };

    auto run = [&](std::int64_t memory_limit) {
        ChunkFitOptions opts = mrf_fit_options(/*shared=*/true);
        opts.memory_limit_bytes = memory_limit;
        const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
        return std::make_pair(fit, collect_outputs(fixture.store, store, ids));
    };

    const auto [all_resident, resident_out] =
        run(limit_for_budget(probs_bytes + resident_total + 1024));
    const auto [partial, partial_out] =
        run(limit_for_budget(probs_bytes + chunk_resident.front()));
    // A budget that holds the first chunk's probabilities and nothing else.
    const auto [partial_probs, partial_probs_out] = run(limit_for_budget(chunk_probs[0]));
    const auto [files, files_out] = run(limit_for_budget(0));

    expect_trajectory_bitwise(partial_out.trajectory, resident_out.trajectory, "partial");
    expect_trajectory_bitwise(partial_probs_out.trajectory, resident_out.trajectory,
                              "partial probabilities");
    expect_trajectory_bitwise(files_out.trajectory, resident_out.trajectory, "files");
    EXPECT_EQ(partial_out.labels, resident_out.labels);
    EXPECT_EQ(partial_probs_out.labels, resident_out.labels);
    EXPECT_EQ(files_out.labels, resident_out.labels);
    EXPECT_EQ(partial_out.confidences, resident_out.confidences);
    EXPECT_EQ(partial_probs_out.confidences, resident_out.confidences);
    EXPECT_EQ(files_out.confidences, resident_out.confidences);
    EXPECT_EQ(partial_out.profiles, resident_out.profiles);
    EXPECT_EQ(partial_probs_out.profiles, resident_out.profiles);
    EXPECT_EQ(files_out.profiles, resident_out.profiles);

    // Everything resident: the probabilities and every chunk, nothing read.
    EXPECT_TRUE(all_resident.profile_probabilities_in_memory);
    EXPECT_TRUE(all_resident.profile_graphs_in_memory);
    EXPECT_EQ(all_resident.profile_resident_chunks, static_cast<int>(ids.size()));
    EXPECT_EQ(all_resident.profile_resident_probability_chunks,
              static_cast<int>(ids.size()));
    EXPECT_EQ(all_resident.profile_resident_bytes, probs_bytes + resident_total);
    EXPECT_EQ(all_resident.profile_em_budget_bytes,
              probs_bytes + resident_total + 1024);
    EXPECT_EQ(all_resident.profile_bytes_per_iteration, 0);
    // The probabilities and the first chunk; the second does not fit (and the
    // budget is exactly spent, so nothing else does either).
    EXPECT_TRUE(partial.profile_probabilities_in_memory);
    EXPECT_FALSE(partial.profile_graphs_in_memory);
    EXPECT_EQ(partial.profile_resident_probability_chunks, static_cast<int>(ids.size()));
    EXPECT_EQ(partial.profile_resident_chunks, 1);
    EXPECT_EQ(partial.profile_resident_bytes, probs_bytes + chunk_resident.front());
    EXPECT_EQ(partial.profile_em_budget_bytes, probs_bytes + chunk_resident.front());
    // The probabilities are in memory (no read, no write); only the streamed
    // chunks' files are read.
    EXPECT_EQ(partial.profile_bytes_per_iteration,
              stream_total - mrf_fit_data_bytes(fixture.store, ids.front()).stream_bytes);
    // Only the first chunk's probabilities: no graphs, and the rest of the
    // probabilities are read and written every pass.
    EXPECT_FALSE(partial_probs.profile_probabilities_in_memory);
    EXPECT_EQ(partial_probs.profile_resident_probability_chunks, 1);
    EXPECT_EQ(partial_probs.profile_resident_chunks, 0);
    EXPECT_EQ(partial_probs.profile_resident_bytes, chunk_probs[0]);
    // The streamed probabilities are read and written every pass.
    EXPECT_EQ(partial_probs.profile_bytes_per_iteration,
              stream_total + 2 * (probs_bytes - chunk_probs[0]));
    // Files: no residency; the probabilities are read and written every pass.
    EXPECT_FALSE(files.profile_probabilities_in_memory);
    EXPECT_FALSE(files.profile_graphs_in_memory);
    EXPECT_EQ(files.profile_resident_chunks, 0);
    EXPECT_EQ(files.profile_resident_probability_chunks, 0);
    EXPECT_EQ(files.profile_resident_bytes, 0);
    EXPECT_EQ(files.profile_em_budget_bytes, 0);
    EXPECT_EQ(files.profile_bytes_per_iteration, stream_total + 2 * probs_bytes);
}

// The same for the noise fit: the posteriors and the `.nzg` caches under the
// fill rule. All resident, partial (the posteriors and the first cache) and
// files give bitwise the same model and confidences.
TEST(ChunkFits, TheNoiseFillRuleFillsTheBudgetAndKeepsTheResults) {
    TempDir dir("noise_fill");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/40.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    ASSERT_GE(ids.size(), 2u);

    ChunkComponentFit first;
    {
        ChunkFitOptions opts = fit_options(10, /*shared=*/true);
        opts.probabilities_in_memory = 1;
        first = fit_chunk_component(fixture.store, 1, opts);
    }
    ASSERT_EQ(first.chunks.size(), ids.size());
    std::int64_t rows = 0;
    std::int64_t largest_rows = 0;
    std::int64_t resident_total = 0;
    std::int64_t stream_total = 0;
    std::vector<std::int64_t> chunk_resident;
    for (const auto& chunk : first.chunks) {
        rows += chunk.rows;
        largest_rows = std::max(largest_rows, chunk.rows);
        const ChunkEmDataBytes bytes = noise_fit_data_bytes(fixture.store, chunk.chunk_id);
        ASSERT_GT(bytes.resident_bytes, 0);
        ASSERT_GT(bytes.stream_bytes, 0);
        chunk_resident.push_back(bytes.resident_bytes);
        resident_total += bytes.resident_bytes;
        stream_total += bytes.stream_bytes;
    }
    const std::int64_t probs_bytes = rows * 2;  // one 16-bit signal posterior per row
    std::vector<std::int64_t> chunk_probs;
    for (const auto& chunk : first.chunks) chunk_probs.push_back(chunk.rows * 2);
    const std::int64_t streamed = static_cast<std::int64_t>(std::llround(
        chunk_em_stream_model("EM streamed chunk (noise)").bytes_per_row *
        static_cast<double>(largest_rows)));
    const auto limit_for_budget = [&](std::int64_t budget) {
        return kChunkEmResidencyReserve + streamed + budget;
    };

    auto run = [&](std::int64_t memory_limit) {
        ChunkFitOptions opts = fit_options(10, /*shared=*/true);
        opts.memory_limit_bytes = memory_limit;
        opts.keep_probabilities = true;
        const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, opts);
        std::string confidences;
        for (int id : ids)
            confidences += read_file_text(chunk_confidence_path(fixture.store, id));
        return std::make_pair(fit, confidences);
    };

    const auto [all_resident, resident_conf] =
        run(limit_for_budget(probs_bytes + resident_total + 1024));
    const auto [partial, partial_conf] =
        run(limit_for_budget(probs_bytes + chunk_resident.front()));
    const auto [partial_probs, partial_probs_conf] = run(limit_for_budget(chunk_probs[0]));
    const auto [files, files_conf] = run(limit_for_budget(0));

    EXPECT_EQ(partial_conf, resident_conf);
    EXPECT_EQ(partial_probs_conf, resident_conf);
    EXPECT_EQ(files_conf, resident_conf);
    const auto same_noise = [](const GlobalParams& a, const GlobalParams& b) {
        ASSERT_TRUE(a.noise.has_value());
        ASSERT_TRUE(b.noise.has_value());
        EXPECT_EQ(std::memcmp(&a.noise->signal_mu, &b.noise->signal_mu, sizeof(double)), 0);
        EXPECT_EQ(std::memcmp(&a.noise->signal_sigma, &b.noise->signal_sigma, sizeof(double)), 0);
        EXPECT_EQ(std::memcmp(&a.noise->noise_mu, &b.noise->noise_mu, sizeof(double)), 0);
        EXPECT_EQ(std::memcmp(&a.noise->noise_sigma, &b.noise->noise_sigma, sizeof(double)), 0);
        EXPECT_EQ(std::memcmp(&a.noise->signal_count, &b.noise->signal_count, sizeof(double)), 0);
    };
    same_noise(partial.params, all_resident.params);
    same_noise(files.params, all_resident.params);

    EXPECT_TRUE(all_resident.probabilities_in_memory);
    EXPECT_TRUE(all_resident.noise_graphs_in_memory);
    EXPECT_EQ(all_resident.noise_resident_chunks, static_cast<int>(ids.size()));
    EXPECT_EQ(all_resident.noise_resident_probability_chunks,
              static_cast<int>(ids.size()));
    EXPECT_EQ(all_resident.noise_resident_bytes, probs_bytes + resident_total);
    EXPECT_EQ(all_resident.noise_em_budget_bytes, probs_bytes + resident_total + 1024);
    EXPECT_EQ(all_resident.noise_bytes_per_iteration, 0);
    EXPECT_TRUE(partial.probabilities_in_memory);
    EXPECT_FALSE(partial.noise_graphs_in_memory);
    EXPECT_EQ(partial.noise_resident_probability_chunks, static_cast<int>(ids.size()));
    EXPECT_EQ(partial.noise_resident_chunks, 1);
    EXPECT_EQ(partial.noise_resident_bytes, probs_bytes + chunk_resident.front());
    EXPECT_EQ(partial.noise_em_budget_bytes, probs_bytes + chunk_resident.front());
    EXPECT_EQ(partial.noise_bytes_per_iteration,
              stream_total - noise_fit_data_bytes(fixture.store, ids.front()).stream_bytes);
    EXPECT_FALSE(partial_probs.probabilities_in_memory);
    EXPECT_EQ(partial_probs.noise_resident_probability_chunks, 1);
    EXPECT_EQ(partial_probs.noise_resident_chunks, 0);
    EXPECT_EQ(partial_probs.noise_resident_bytes, chunk_probs[0]);
    // The probability files carry a header each: a pass reads and writes them.
    std::int64_t probs_file_total = 0;
    std::int64_t resident_probs_file = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::int64_t size = static_cast<std::int64_t>(
            std::filesystem::file_size(chunk_probabilities_path(fixture.store, ids[i])));
        probs_file_total += size;
        if (i == 0) resident_probs_file = size;
    }
    // The streamed posteriors are read and written; the first chunk's are
    // resident (the fill's order).
    EXPECT_EQ(partial_probs.noise_bytes_per_iteration,
              stream_total + 2 * (probs_file_total - resident_probs_file));
    EXPECT_FALSE(files.probabilities_in_memory);
    EXPECT_FALSE(files.noise_graphs_in_memory);
    EXPECT_EQ(files.noise_resident_chunks, 0);
    EXPECT_EQ(files.noise_resident_bytes, 0);
    EXPECT_EQ(files.noise_em_budget_bytes, 0);
    EXPECT_EQ(files.noise_bytes_per_iteration, stream_total + 2 * probs_file_total);
}

// The resident `.nzg` cache holds the distances, the core flags, the prior
// floor and the graph image; a prior costs one double per row (the confidence
// floor) and no second per-row mask: the reader builds the floor from the
// file's bitmap and the mask itself is not kept.
TEST(ChunkFits, TheResidentNoiseCacheCountsThePriorFloorButNotAMask) {
    TempDir plain_dir("noise_cache_plain");
    TempDir prior_dir("noise_cache_prior");
    const StoreFixture plain = build_store(plain_dir, 3, 60.0, /*single_chunk=*/false,
                                           /*halo_um=*/40.0, /*budget=*/300, 1, 7, 0.0, 0,
                                           /*with_prior=*/false);
    const StoreFixture prior = build_store(prior_dir, 3, 60.0, /*single_chunk=*/false,
                                           /*halo_um=*/40.0, /*budget=*/300, 1, 7, 0.0, 0,
                                           /*with_prior=*/true);
    const ChunkStore plain_store(plain.store);
    const ChunkStore prior_store(prior.store);
    ASSERT_FALSE((plain_store.meta().flags & kChunkHasPrior) != 0);
    ASSERT_TRUE((prior_store.meta().flags & kChunkHasPrior) != 0);
    ASSERT_GT(plain_store.meta().chunks.size(), 1u);
    ASSERT_EQ(plain_store.meta().chunks.size(), prior_store.meta().chunks.size());
    ChunkFitOptions opts = fit_options(10, /*shared=*/true);
    opts.probabilities_in_memory = 1;
    const ChunkComponentFit plain_fit = fit_chunk_component(plain.store, 1, opts);
    const ChunkComponentFit prior_fit = fit_chunk_component(prior.store, 1, opts);
    ASSERT_EQ(plain_fit.chunks.size(), prior_fit.chunks.size());
    for (const auto& chunk : plain_fit.chunks) {
        const std::int64_t rows = chunk.rows;
        const auto prior_chunk = std::find_if(
            prior_fit.chunks.begin(), prior_fit.chunks.end(),
            [&](const ChunkFitChunk& c) { return c.chunk_id == chunk.chunk_id; });
        ASSERT_NE(prior_chunk, prior_fit.chunks.end()) << chunk.chunk_id;
        // The prior does not change the plan: the chunk's rows are the same.
        ASSERT_EQ(prior_chunk->rows, rows) << chunk.chunk_id;
        const ChunkEmDataBytes without_prior = noise_fit_data_bytes(plain.store, chunk.chunk_id);
        const ChunkEmDataBytes with_prior = noise_fit_data_bytes(prior.store, chunk.chunk_id);
        ASSERT_GT(without_prior.resident_bytes, 0) << chunk.chunk_id;
        // The same graph image in both; the prior adds its floor only.
        EXPECT_EQ(with_prior.resident_bytes - without_prior.resident_bytes,
                  rows * static_cast<std::int64_t>(sizeof(double)))
            << "chunk " << chunk.chunk_id;
    }
}
