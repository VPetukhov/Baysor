// Tests of the chunked fits (data_loading/chunk_fits.h,
// processing/data_processing/noise_blocks.h): phase 1, the exact global
// quantiles, the block-list noise EM, the single-chunk control against the
// monolith and the independent mode against a run on one chunk.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "baysor/data_loading/chunk_fits.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/noise_blocks.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/global_params.h"
#include "baysor/processing/utils/utils.h"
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
                         int molecules_per_cell, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> offset(0.0, jitter);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const char* genes[] = {"ACTB", "GAPDH", "MALAT1", "CD3E", "COL1A1", "PTPRC", "EPCAM"};
    std::vector<std::string> lines;
    lines.push_back("x,y,gene,prior");
    auto add = [&](double x, double y, int prior) {
        char buffer[160];
        std::snprintf(buffer, sizeof(buffer), "%.17g,%.17g,%s,%d", x, y,
                      genes[static_cast<std::size_t>(rng() % 7)], prior);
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
                         double halo_um, std::int64_t budget, int min_molecules_per_gene = 1) {
    StoreFixture fixture;
    fixture.csv = write_tissue(dir, n_side, step, 1.2, 12, 7u);
    fixture.budget = budget;
    fixture.halo_um = halo_um;
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    mol.min_molecules_per_gene = min_molecules_per_gene;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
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
    /// The unfiltered graph's edge lengths (the noise model's graph scale is
    /// their 30 % quantile).
    std::vector<double> unfiltered_lengths;
};

MonolithRun run_monolith(MoleculeData data, int nn_id, double prior_confidence) {
    MonolithRun out;
    out.order = spatial_molecule_order<NarrowMoleculeIndex>(data);
    if (!out.order.empty()) permute_molecules(data, out.order);
    auto details = estimate_confidence_details<NarrowMoleculeIndex>(
        data, nn_id, prior_confidence);
    out.unfiltered_lengths = details.adjacency.edge_dists;
    out.fit = std::move(details.fit_result);
    GraphParams graph;
    MoleculeGraph<NarrowMoleculeIndex> adj = build_molecule_graph_compact<NarrowMoleculeIndex>(
        data, /*filter=*/true, /*use_local_gene_similarities=*/false, AdjacencyType::Auto,
        /*composition_neighborhood=*/0, /*n_gene_pcs=*/0, std::move(details.adjacency),
        nullptr, &graph);
    (void)adj;
    out.graph = graph;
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
            fit_noise_probabilities_blocks<NarrowMoleculeIndex>(blocks, true, options);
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
            fit_noise_probabilities_blocks<NarrowMoleculeIndex>(blocks, true, options);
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
        return fit_noise_probabilities_blocks<NarrowMoleculeIndex>(blocks, in_memory, options);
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
    // The rounded shares add up to the piece's count up to one per chunk.
    EXPECT_LE(std::abs(cells_sum - fit.n_cells_init), static_cast<int>(fit.chunks.size()));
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
