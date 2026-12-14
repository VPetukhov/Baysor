// Tests of the chunk runner (data_loading/chunk_runner.h): the .seg file, the
// single-chunk control against a monolith run of the same segmentation stage,
// and resume (a finished chunk is kept, a truncated or foreign one is not).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "baysor/data_loading/chunk_fits.h"
#include "baysor/data_loading/chunk_outputs.h"
#include "baysor/data_loading/chunk_stitch.h"
#include "baysor/data_loading/chunk_runner.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/models/cell_stats.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/reporting/chunk_report.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/color_utils.h"
#include "baysor/processing/global_params.h"
#include "baysor/utils/general.h"
#include "baysor/utils/options.h"
#include "baysor/utils/thread_pool.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::PoolSizeGuard;
using baysor_test::TempDir;

// ---------------------------------------------------------------------------
// A synthetic tissue piece and its store (the fixture of test_chunk_fits.cpp)
// ---------------------------------------------------------------------------

std::string write_tissue(const TempDir& dir, int n_side, double step, double jitter,
                         int molecules_per_cell, unsigned seed, int n_gene_names = 7) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> offset(0.0, jitter);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::vector<std::string> genes;
    for (int g = 0; g < n_gene_names; ++g) genes.push_back("G" + std::to_string(g + 1));
    std::vector<std::string> lines;
    lines.push_back("x,y,gene,prior");
    auto add = [&](double x, double y, int prior) {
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
    std::string text;
    for (const auto& line : lines) text += line + "\n";
    return dir.write("molecules.csv", text);
}

struct StoreFixture {
    std::string csv;
    std::string store;
};

MoleculeInputOptions fixture_molecule_options() {
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    mol.min_molecules_per_gene = 1;
    return mol;
}

PriorInputOptions fixture_prior_options() {
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
    return prior;
}

StoreFixture build_store(const TempDir& dir, int n_side, double step, bool single_chunk,
                         double halo_um, std::int64_t budget) {
    StoreFixture fixture;
    fixture.csv = write_tissue(dir, n_side, step, 1.2, 12, 7u);
    const MoleculeInputOptions mol = fixture_molecule_options();
    const PriorInputOptions prior = fixture_prior_options();
    DatasetSummary summary;
    FineGrid fine;
    const ComponentParams cparams;
    const DensityGrid density = scan_density_grid(fixture.csv, mol, cparams, &summary, &fine);
    const ComponentDetection det = detect_components(density, &fine, cparams);
    EXPECT_EQ(det.map.n_components, 1);
    const ChunkGrid grid = chunk_grid_from_detection(density, fine, det);
    ChunkParams params;
    params.molecule_budget = single_chunk ? 1 : budget;
    params.single_chunk = single_chunk;
    params.halo_um = halo_um;
    ChunkScanSpec spec;
    spec.input = fixture.csv;
    spec.molecules = mol;
    spec.prior = prior;
    spec.components = det.map;
    spec.min_molecules_per_segment = prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = 20;
    spec.need_prior_counts = true;
    const ChunkTableResult info = scan_chunk_tables(spec);
    const ChunkPlan plan = plan_chunks(grid, params, /*scale=*/-1.0);
    EXPECT_FALSE(plan.chunks.empty());
    if (single_chunk) EXPECT_EQ(plan.chunks.size(), 1u);
    fixture.store = dir.file("store");
    write_chunk_store(plan, spec, info, fixture.store);
    return fixture;
}

ChunkFitOptions mrf_fit_options() {
    ChunkFitOptions opts;
    opts.nn_id = 10;
    opts.prior_confidence = 0.2;
    opts.min_molecules_per_cell = 20;
    opts.min_molecules_per_gene = 1;
    opts.scale = 6.0;
    opts.scale_std = "25%";
    opts.n_clusters = 4;
    opts.cluster_method = ClusterMethod::Mrf;
    opts.cluster_tolerance = 0.01;
    opts.cluster_mrf_weight = 1.0;
    opts.ncv = false;  // the NCV test below enables the shared colour model explicitly
    opts.log = false;
    return opts;
}

ChunkSegOptions seg_options(int iters = 20) {
    ChunkSegOptions opts;
    opts.scale = 6.0;
    opts.scale_std = "25%";
    opts.prior_confidence = 0.2;
    opts.min_molecules_per_cell = 20;
    opts.iters = iters;
    opts.iters_auto = false;
    opts.expected_counts = true;
    opts.ncv = false;
    opts.resume = false;
    opts.verbose = false;
    opts.log = false;
    return opts;
}

std::string read_file(const std::string& path) {
    return baysor_test::read_text_file(path);
}

// ---------------------------------------------------------------------------
// A monolith reference: the same sequence of calls as cmd_run() between the
// loaded molecules and the cell stats, with the piece's fitted parameters.
// ---------------------------------------------------------------------------

struct MonolithReference {
    std::vector<double> order;
    SegmentationResult seg;
    std::vector<int> labels;       // input/store order after the restore
    std::vector<double> confidence;  // input/store order after the restore
    std::vector<CellStatsRow> stats;
};

MonolithReference run_monolith(MoleculeData data, int nn_id, double psc, int n_cells,
                               double scale, const std::string& scale_std, int min_mols,
                               int iters) {
    MonolithReference out;
    reset_global_xoshiro_rng();
    std::vector<NarrowMoleculeIndex> order = spatial_molecule_order<NarrowMoleculeIndex>(data);
    if (!order.empty()) {
        permute_molecules(data, order);
        permute_to_order(data.input_row, order);
    }
    const std::int64_t n = data.n_molecules();
    auto details = estimate_confidence_details<NarrowMoleculeIndex>(data, nn_id, psc);
    data.confidence.resize(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        data.confidence[static_cast<std::size_t>(i)] = details.fit_result.assignment_probs(i, 0);
    }
    GraphParams graph_params;
    MoleculeGraph<NarrowMoleculeIndex> graph = build_molecule_graph_compact<NarrowMoleculeIndex>(
        data, /*filter=*/true, AdjacencyType::Auto, std::move(details.adjacency),
        nullptr, &graph_params);

    ClusteringOptions clustering_opts;
    clustering_opts.method = ClusterMethod::Mrf;
    clustering_opts.n_clusters = 4;
    clustering_opts.tolerance = 0.01;
    clustering_opts.mrf_weight = 1.0;
    ClusteringResult clustering = cluster_molecules<NarrowMoleculeIndex>(
        Eigen::MatrixXd(), data.gene, graph, data.confidence, clustering_opts, /*verbose=*/false);
    if (clustering.assignment.empty()) throw std::runtime_error("the MRF clustering is empty");

    BmmData<2, NarrowMoleculeIndex> bm_data = initialize_bmm_data<2, NarrowMoleculeIndex>(
        data, std::move(graph), n_cells, scale, scale_std, psc, min_mols, /*verbose=*/false);
    bm_data.cluster_per_molecule = clustering.assignment;

    std::optional<ExpectedCountsAccumulator> expected_acc;
    expected_acc.emplace();
    bm_data.expected_counts = &*expected_acc;
    BmmOptions bmm_options;
    bmm_options.n_iters = iters;
    bmm_options.assignment_history_depth = vote_window_depth(iters);
    bmm_options.verbose = false;
    bmm_options.min_molecules_display = min_mols;
    // The stream continues from the confidence and graph stages, exactly as in
    // a fresh monolith run (the runner resets it only because it skips them).
    const BmmHistorySummary history = bmm(bm_data, bmm_options);
    out.seg = make_segmentation_result(bm_data, history.cell_lifespan);
    {
        ExpectedCountsParams ec_params;
        ec_params.hard_prior = bm_data.prior_seg_confidence >= 1.0 && !data.prior_segmentation.empty();
        out.seg.expected_counts = expected_count_matrix(
            *expected_acc, bm_data.cell_of_guid(), out.seg.assignment, bm_data.composition_data,
            data.prior_segmentation, out.seg.n_cells, data.n_genes(), ec_params);
    }

    if (!order.empty()) {
        restore_molecule_order(data, order);
        permute_to_input_order(out.seg.assignment, order);
        permute_to_input_order(out.seg.assignment_confidence, order);
        permute_to_input_order(clustering.assignment, order);
    }
    out.order.assign(order.begin(), order.end());
    out.labels = clustering.assignment;
    out.confidence = data.confidence;
    const std::vector<double>* ac = out.seg.assignment_confidence.empty()
        ? nullptr : &out.seg.assignment_confidence;
    const std::vector<std::vector<NarrowMoleculeIndex>> ids =
        split_ids<NarrowMoleculeIndex>(out.seg.assignment, out.seg.n_cells, /*drop_zero=*/true);
    out.stats = compute_cell_stats_rows<NarrowMoleculeIndex>(
        data, ids, ac, clustering.assignment, out.seg.cluster_per_cell, out.seg.cell_lifespan);
    return out;
}

}  // namespace

// ===========================================================================
// The single-chunk control
// ===========================================================================

TEST(ChunkRunner, SingleChunkSegmentationMatchesTheMonolith) {
    PoolSizeGuard guard(1);
    TempDir dir("chunk_runner_single");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1);
    const ChunkFitOptions fit_opts = mrf_fit_options();
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, fit_opts);
    write_chunk_fits_json(fixture.store, {fit});
    const ChunkSegOptions opts = seg_options();
    const std::vector<ChunkSegResult> results = segment_chunks(fixture.store, opts);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_FALSE(results.front().skipped);

    const ChunkSegFile seg = read_chunk_seg(chunk_seg_path(fixture.store, 1));
    const ChunkSegMeta meta = read_chunk_seg_meta(chunk_seg_path(fixture.store, 1));
    EXPECT_EQ(meta.chunk_id, 1);
    EXPECT_EQ(meta.n_rows, seg.n_rows);
    EXPECT_EQ(meta.fingerprint, results.front().fingerprint);
    EXPECT_TRUE(seg.has_cluster());
    EXPECT_TRUE(seg.has_cell_cluster());
    EXPECT_TRUE(seg.has_expected_counts());
    EXPECT_EQ(seg.n_rows, results.front().rows);
    EXPECT_EQ(seg.n_cells, results.front().n_cells);
    ASSERT_EQ(seg.molecules.size(), static_cast<std::size_t>(seg.n_rows));
    ASSERT_EQ(seg.cells.size(), static_cast<std::size_t>(seg.n_cells));

    // The expected-count section read on its own (the piece's expected layer
    // is written from it) holds the same entries.
    ChunkSegMeta expected_meta;
    std::vector<ChunkSegExpected> expected;
    read_chunk_seg_expected(chunk_seg_path(fixture.store, 1), &expected_meta, &expected);
    EXPECT_EQ(expected_meta.n_expected, seg.expected.size());
    EXPECT_EQ(expected_meta.fingerprint, meta.fingerprint);
    ASSERT_EQ(expected.size(), seg.expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i].cell, seg.expected[i].cell);
        EXPECT_EQ(expected[i].gene, seg.expected[i].gene);
        EXPECT_EQ(expected[i].weight, seg.expected[i].weight);
    }

    // The monolith reference: the same molecules, its own confidence, graph
    // and MRF clustering, and the fitted n_cells_init.
    MoleculeData all = load_molecules(fixture.csv, fixture_molecule_options(),
                                      fixture_prior_options());
    const MonolithReference mono = run_monolith(
        std::move(all), fit_opts.nn_id, fit_opts.prior_confidence, fit.n_cells_init,
        fit_opts.scale, fit_opts.scale_std, fit_opts.min_molecules_per_cell, opts.iters);
    ASSERT_EQ(mono.seg.n_cells, seg.n_cells);
    ASSERT_EQ(mono.labels.size(), seg.molecules.size());

    // Per molecule: local cell, assignment confidence, confidence, cluster.
    // The .seg is in the store's row order, which for one chunk is the input
    // order of the loaded rows (the reference's restored order).
    std::int64_t bad_cell = 0, bad_ac = 0, bad_conf = 0, bad_cluster = 0, bad_core = 0;
    for (std::int64_t i = 0; i < seg.n_rows; ++i) {
        const ChunkSegMolecule& mol = seg.molecules[static_cast<std::size_t>(i)];
        if (mol.local_cell != mono.seg.assignment[static_cast<std::size_t>(i)]) ++bad_cell;
        if (std::memcmp(&mol.assignment_confidence,
                        &mono.seg.assignment_confidence[static_cast<std::size_t>(i)],
                        sizeof(double)) != 0) ++bad_ac;
        if (std::memcmp(&mol.confidence, &mono.confidence[static_cast<std::size_t>(i)],
                        sizeof(double)) != 0) ++bad_conf;
        if (mol.cluster != mono.labels[static_cast<std::size_t>(i)]) ++bad_cluster;
        if (mol.core != 1) ++bad_core;
    }
    EXPECT_EQ(bad_cell, 0);
    EXPECT_EQ(bad_ac, 0);
    EXPECT_EQ(bad_conf, 0);
    EXPECT_EQ(bad_cluster, 0);
    EXPECT_EQ(bad_core, 0);  // the whole piece is core

    // Per cell: the five values the stitch and the finalisation read, bit for
    // bit (the other cell stats are recomputed by the finalisation from the
    // final labels; the finalisation tests cover the outputs).
    ASSERT_EQ(mono.stats.size(), seg.cells.size());
    for (std::size_t ci = 0; ci < seg.cells.size(); ++ci) {
        const ChunkSegCell& cell = seg.cells[ci];
        const CellStatsRow& row = mono.stats[ci];
        EXPECT_EQ(cell.n_transcripts, row.n_transcripts) << ci;
        EXPECT_EQ(cell.cluster, row.cluster) << ci;
        EXPECT_EQ(cell.lifespan, static_cast<std::int32_t>(row.lifespan)) << ci;
        EXPECT_EQ(std::memcmp(&cell.x, &row.x, sizeof(double)), 0) << ci;
        EXPECT_EQ(std::memcmp(&cell.y, &row.y, sizeof(double)), 0) << ci;
    }

    // Expected counts: the same (cell, gene, weight) entries, bitwise.
    const auto& mono_expected = *mono.seg.expected_counts;
    std::size_t n_entries = 0;
    std::vector<std::tuple<int, int, float>> reference;
    std::visit([&](const auto& matrix) {
        for (std::int64_t row = 0; row < matrix.rows(); ++row) {
            for (typename std::decay_t<decltype(matrix)>::InnerIterator it(matrix, row); it; ++it) {
                reference.emplace_back(static_cast<int>(row + 1), static_cast<int>(it.col()),
                                       static_cast<float>(it.value()));
            }
        }
    }, mono_expected);
    n_entries = reference.size();
    ASSERT_EQ(seg.expected.size(), n_entries);
    for (std::size_t i = 0; i < n_entries; ++i) {
        EXPECT_EQ(seg.expected[i].cell, std::get<0>(reference[i])) << i;
        EXPECT_EQ(seg.expected[i].gene, std::get<1>(reference[i])) << i;
        EXPECT_EQ(std::memcmp(&seg.expected[i].weight, &std::get<2>(reference[i]),
                              sizeof(float)), 0) << i;
    }
}

// ===========================================================================
// NCV colours
// ===========================================================================

template <class T>
std::vector<T> read_binary_file(const std::string& path, std::int64_t n) {
    std::vector<T> out(static_cast<std::size_t>(n));
    std::ifstream in(path, std::ios::binary);
    EXPECT_TRUE(in.good()) << path;
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(out.size() * sizeof(T)));
    EXPECT_TRUE(in.good()) << path;
    return out;
}

TEST(ChunkRunner, SingleChunkNcvColorsMatchTheMonolith) {
    PoolSizeGuard guard(1);
    TempDir dir("chunk_runner_ncv_single");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1);
    ChunkFitOptions fit_opts = mrf_fit_options();
    fit_opts.ncv = true;
    fit_opts.ncv_sample_size = 64;
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, fit_opts);
    ASSERT_TRUE(fit.params.ncv.has_value());
    ASSERT_TRUE(fit.params.ncv->usable());
    write_chunk_fits_json(fixture.store, {fit});

    ChunkSegOptions opts = seg_options();
    opts.ncv = true;
    const std::vector<ChunkSegResult> results = segment_chunks(fixture.store, opts);
    ASSERT_EQ(results.size(), 1u);
    const ChunkSegFile seg = read_chunk_seg(chunk_seg_path(fixture.store, 1));
    ASSERT_TRUE(seg.has_ncv());

    // The reference: the same fitted confidence and the monolith's full NCV fit on
    // the whole piece in its processing order, then back to the input order.
    ChunkStore store(fixture.store);
    MoleculeData data = store.load_chunk(1);
    const std::int64_t n = data.n_molecules();
    data.confidence = read_binary_file<double>(chunk_confidence_path(fixture.store, 1), n);
    std::vector<NarrowMoleculeIndex> order = spatial_molecule_order<NarrowMoleculeIndex>(data);
    if (!order.empty()) permute_molecules(data, order);
    const int k = default_param_value("composition_neighborhood",
                                      fit_opts.min_molecules_per_cell, -1, data.n_genes());
    NcvFullOptions full_opts;
    full_opts.sample_size = 64;
    std::vector<std::string> reference = ncv_full_colors(
        data.position_matrix(), data.gene, data.n_genes(), data.confidence, k, full_opts);
    if (!order.empty()) permute_to_input_order(reference, order);

    ASSERT_EQ(reference.size(), seg.molecules.size());
    std::int64_t different = 0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const std::string got(seg.molecules[i].ncv_color.data(), seg.molecules[i].ncv_color.size());
        if (got != reference[i]) ++different;
    }
    EXPECT_EQ(different, 0);
}

TEST(ChunkRunner, NcvAnchorsDoNotDependOnTheChunking) {
    PoolSizeGuard guard(1);
    TempDir dir1("chunk_runner_ncv_anchors_1");
    TempDir dir2("chunk_runner_ncv_anchors_2");
    const StoreFixture first = build_store(dir1, 3, 60.0, /*single_chunk=*/false,
                                           /*halo_um=*/1000.0, /*budget=*/200);
    const StoreFixture second = build_store(dir2, 3, 60.0, /*single_chunk=*/false,
                                            /*halo_um=*/1000.0, /*budget=*/300);
    ASSERT_NE(ChunkStore(first.store).meta().chunks.size(),
              ChunkStore(second.store).meta().chunks.size());

    ChunkFitOptions fit_opts = mrf_fit_options();
    fit_opts.cluster_method = ClusterMethod::None;
    fit_opts.n_clusters = 1;
    fit_opts.ncv = true;
    fit_opts.ncv_basis_sample_size = 200;
    fit_opts.ncv_sample_size = 64;
    fit_opts.ncv_n_components = 6;
    const ChunkComponentFit a = fit_chunk_component(first.store, 1, fit_opts);
    const ChunkComponentFit b = fit_chunk_component(second.store, 1, fit_opts);
    ASSERT_TRUE(a.params.ncv.has_value());
    ASSERT_TRUE(b.params.ncv.has_value());
    std::vector<std::int64_t> anchors_a = a.params.ncv->anchor_ids;
    std::vector<std::int64_t> anchors_b = b.params.ncv->anchor_ids;
    std::sort(anchors_a.begin(), anchors_a.end());
    std::sort(anchors_b.begin(), anchors_b.end());
    EXPECT_EQ(anchors_a, anchors_b);
    EXPECT_EQ(a.params.ncv->spatial_k, b.params.ncv->spatial_k);
}

// ===========================================================================
// Resume
// ===========================================================================

TEST(ChunkRunner, ResumeKeepsFinishedChunksAndRecomputesIdentically) {
    PoolSizeGuard guard(1);
    TempDir dir("chunk_runner_resume");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/false,
                                             /*halo_um=*/1000.0, /*budget=*/300);
    ChunkStore store(fixture.store);
    ASSERT_GE(store.meta().chunks.size(), 2u);
    const ChunkFitOptions fit_opts = mrf_fit_options();
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, fit_opts);
    write_chunk_fits_json(fixture.store, {fit});

    const ChunkSegOptions fresh = seg_options();
    const std::vector<ChunkSegResult> first = segment_chunks(fixture.store, fresh);
    ASSERT_EQ(first.size(), store.meta().chunks.size());
    std::vector<std::string> first_bytes;
    for (const auto& result : first) {
        ASSERT_FALSE(result.skipped);
        first_bytes.push_back(read_file(chunk_seg_path(fixture.store, result.chunk_id)));
    }

    std::map<int, std::string> first_by_id;
    for (std::size_t i = 0; i < first.size(); ++i) first_by_id[first[i].chunk_id] = first_bytes[i];

    // A second run with --resume keeps every finished chunk untouched.
    ChunkSegOptions resumed = seg_options();
    resumed.resume = true;
    const std::vector<ChunkSegResult> kept = segment_chunks(fixture.store, resumed);
    ASSERT_EQ(kept.size(), first.size());
    for (const auto& result : kept) {
        EXPECT_TRUE(result.skipped) << result.chunk_id;
        EXPECT_EQ(read_file(chunk_seg_path(fixture.store, result.chunk_id)),
                  first_by_id[result.chunk_id]);
    }

    // Delete one chunk's result: --resume segments exactly that chunk again,
    // and its bytes do not depend on the chunks that ran before it.
    const int missing = first.front().chunk_id;
    std::error_code ec;
    std::filesystem::remove(chunk_seg_path(fixture.store, missing), ec);
    ASSERT_FALSE(ec);
    const std::vector<ChunkSegResult> recomputed = segment_chunks(fixture.store, resumed);
    ASSERT_EQ(recomputed.size(), first.size());
    int n_done = 0;
    for (const auto& result : recomputed) {
        if (result.chunk_id == missing) {
            EXPECT_FALSE(result.skipped);
            ++n_done;
        } else {
            EXPECT_TRUE(result.skipped);
        }
    }
    EXPECT_EQ(n_done, 1);
    EXPECT_EQ(read_file(chunk_seg_path(fixture.store, missing)), first_by_id[missing]);

    // A truncated file is not a finished chunk: it is segmented again.
    {
        std::ofstream out(chunk_seg_path(fixture.store, missing),
                          std::ios::binary | std::ios::trunc);
        const std::string& bytes = first_by_id[missing];
        out.write(bytes.data(), 64);
    }
    const std::vector<ChunkSegResult> repaired = segment_chunks(fixture.store, resumed);
    for (const auto& result : repaired) {
        if (result.chunk_id == missing) EXPECT_FALSE(result.skipped);
    }
    EXPECT_EQ(read_file(chunk_seg_path(fixture.store, missing)), first_by_id[missing]);
}

TEST(ChunkRunner, ResumeRejectsResultsOfAnotherRun) {
    PoolSizeGuard guard(1);
    TempDir dir("chunk_runner_fingerprint");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1);
    const ChunkFitOptions fit_opts = mrf_fit_options();
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, fit_opts);
    write_chunk_fits_json(fixture.store, {fit});

    const ChunkSegOptions fresh = seg_options();
    segment_chunks(fixture.store, fresh);
    const std::string before = read_file(chunk_seg_path(fixture.store, 1));

    ChunkSegOptions other = seg_options(/*iters=*/21);
    other.resume = true;
    EXPECT_THROW_MSG(segment_chunks(fixture.store, other), std::runtime_error,
                     "run without --resume");

    // Without --resume the chunk is segmented again with the new options.
    other.resume = false;
    segment_chunks(fixture.store, other);
    EXPECT_NE(read_file(chunk_seg_path(fixture.store, 1)), before);
}

// CHUNKOUT-4: the summary of a one-chunk piece in a chunked run is sampled with the run's
// stride like the cut pieces' (it held every molecule, and the report weighted them as if it
// were sampled).
TEST(ChunkRunner, OneChunkPieceReportSummaryIsSampledWithTheRunsStride) {
    PoolSizeGuard guard(1);
    TempDir dir("chunk_runner_sample");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1);
    const ChunkComponentFit fit = fit_chunk_component(fixture.store, 1, mrf_fit_options());
    write_chunk_fits_json(fixture.store, {fit});
    segment_chunks(fixture.store, seg_options());
    ChunkStitchOptions stitch;
    stitch.verbose = false;
    stitch_chunks(fixture.store, 1, stitch);

    for (const std::int64_t stride : {std::int64_t{1}, std::int64_t{10}}) {
        ChunkFinalizeOptions options;
        options.plot = true;
        options.report_sample_stride = stride;
        options.log = false;
        options.verbose = false;
        options.paths = get_output_paths(dir.file("out_" + std::to_string(stride)),
                                         OutputStyle::Legacy, "");
        std::filesystem::create_directories(dir.file("out_" + std::to_string(stride)));
        finalize_chunks(fixture.store, 1, options);
        const ChunkReportSummary summary =
            read_chunk_report_summary(chunk_report_summary_path(fixture.store, 1));
        ASSERT_GT(summary.n_core, 0);
        EXPECT_EQ(summary.sample_stride, stride);
        EXPECT_EQ(static_cast<std::int64_t>(summary.molecules.size()),
                  (summary.n_core + stride - 1) / stride) << stride;
        std::filesystem::remove(chunk_report_summary_path(fixture.store, 1));
        remove_chunk_final(fixture.store);
    }
}

// The .seg format version at its boundary: this build reads its own file back
// and refuses a file of the previous version (the cell table and the record
// layout changed once, in wave B) instead of reading its bytes as the new
// layout.
TEST(ChunkRunner, TheSegFormatVersionIsChecked) {
    PoolSizeGuard guard(1);
    TempDir dir("chunk_seg_version");
    const StoreFixture fixture = build_store(dir, 3, 60.0, /*single_chunk=*/true,
                                             /*halo_um=*/100.0, /*budget=*/1);
    const ChunkFitOptions fit_opts = mrf_fit_options();
    write_chunk_fits_json(fixture.store, {fit_chunk_component(fixture.store, 1, fit_opts)});
    segment_chunks(fixture.store, seg_options());
    const std::string path = chunk_seg_path(fixture.store, 1);
    const std::string bytes = read_file(path);

    // This build reads its own file back whole.
    const ChunkSegFile seg = read_chunk_seg(path);
    EXPECT_EQ(seg.version, kChunkSegVersion);
    EXPECT_EQ(static_cast<std::int64_t>(seg.molecules.size()), seg.n_rows);
    EXPECT_EQ(static_cast<std::int64_t>(seg.cells.size()), seg.n_cells);
    EXPECT_EQ(static_cast<std::int64_t>(seg.expected.size()), seg.n_expected);
    EXPECT_EQ(read_chunk_seg_meta(path).fingerprint, seg.fingerprint);

    // One byte short of the header's size: a truncated file, not a short read.
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() - 1));
    }
    EXPECT_THROW_MSG(read_chunk_seg_meta(path), std::runtime_error,
                     "is truncated or has a size that does not match its header");

    // The previous format version (2): refused with both version numbers.
    {
        std::string old = bytes;
        const std::int32_t version = 2;
        std::memcpy(old.data() + offsetof(ChunkSegMeta, version), &version, sizeof(version));
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(old.data(), static_cast<std::streamsize>(old.size()));
    }
    EXPECT_THROW_MSG(read_chunk_seg_meta(path), std::runtime_error,
                     "has .seg format version 2; this Baysor reads version 3");
    EXPECT_THROW_MSG(read_chunk_seg(path), std::runtime_error, "has .seg format version 2");
}
