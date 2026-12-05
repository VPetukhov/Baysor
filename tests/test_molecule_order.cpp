// Spatial (Morton) processing order of the molecules: the permutation itself
// (stable, deterministic, thread- and ID-width-independent) and the end-to-end
// contract around it: per-molecule outputs stay in the input row order, and a
// checkpoint written before the spatial order (or with the removed input
// order) is refused on resume.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/utils/options.h"
#include "test_cov_helpers.h"

#if !defined(BAYSOR_CLI_PATH) || defined(_WIN32)

TEST(MoleculeOrderCli, SubprocessTestsNeedPosixAndCliPath) {
    GTEST_SKIP() << "CLI tests need BAYSOR_CLI_PATH and a POSIX shell";
}

#else

#include <sys/wait.h>

namespace {

namespace fs = std::filesystem;
using baysor_test::PoolSizeGuard;
using baysor_test::TempDir;
using baysor_test::csv_column;
using baysor_test::read_text_file;
using baysor_test::cli::CliResult;
using baysor_test::cli::run_cli;

// A 2D table with all MoleculeData columns filled with distinct values, so
// that a wrong permutation is visible in every column.
baysor::MoleculeData make_molecules() {
    baysor::MoleculeData d;
    d.gene_names = {"A", "B", "C"};
    const int n = 40;
    for (int i = 0; i < n; ++i) {
        d.x.push_back(0.25 * i);
        d.y.push_back(0.25 * ((i * 7) % 11));
        d.gene.push_back(1 + i % 3);
        d.confidence.push_back(0.01 * (i + 1));
        d.cluster.push_back(100 + i);
        d.prior_segmentation.push_back(i % 5);
        d.nuclei_probs.push_back(0.5 + 0.01 * i);
        d.source_transcript_id.push_back(9000u + static_cast<unsigned>(i));
    }
    return d;
}

} // namespace

// ============================================================================
// The removed option and config key
// ============================================================================

TEST(MoleculeOrder, RemovedConfigKeyIsAnUnknownKey) {
    TempDir tmp("morder_cfg");
    // A config that still has the removed key takes the generic unknown-key
    // path: an error.
    const std::string config = tmp.write("c.toml", "[molecules]\nmolecule_order = \"input\"\n");
    EXPECT_THROW_MSG(baysor::load_config(config), std::runtime_error,
                     "Unknown config key 'molecule_order' in [molecules]");
    // And the parameter dump never mentions the order.
    baysor::RunOptions defaults;
    EXPECT_EQ(baysor::params_toml_string(defaults, "").find("molecule_order"), std::string::npos);
}

// ============================================================================
// The cell size: a density, not a physical unit
// ============================================================================

TEST(MoleculeOrder, CellSizeFollowsTheDensityNotTheUnit) {
    baysor::MoleculeData d;
    // 100 molecules on a 10 x 10 grid with 10-unit spacing: the bounding box
    // is 90 x 90, so cell = sqrt(area * 64 / n) = 72.
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            d.x.push_back(10.0 * i);
            d.y.push_back(10.0 * j);
            d.gene.push_back(1);
        }
    }
    const double cell = baysor::molecule_order_cell_size(d);
    EXPECT_NEAR(cell, std::sqrt(90.0 * 90.0 * 64.0 / 100.0), 1e-9);

    // The same data in another unit gives the cell size in that unit, and the
    // order does not change.
    auto scaled = d;
    for (double& v : scaled.x) v *= 1000.0;
    for (double& v : scaled.y) v *= 1000.0;
    EXPECT_NEAR(baysor::molecule_order_cell_size(scaled), 1000.0 * cell, 1e-6);
    const auto order = baysor::spatial_molecule_order<std::int32_t>(d);
    const auto order_scaled = baysor::spatial_molecule_order<std::int32_t>(scaled);
    ASSERT_EQ(order.size(), order_scaled.size());
    for (std::size_t i = 0; i < order.size(); ++i) EXPECT_EQ(order[i], order_scaled[i]) << i;

    // A line of molecules: one cell row, the line density decides.
    baysor::MoleculeData line;
    for (int i = 0; i < 20; ++i) {
        line.x.push_back(2.0 * i);
        line.y.push_back(5.0);
        line.gene.push_back(1);
    }
    EXPECT_NEAR(baysor::molecule_order_cell_size(line), 2.0 * 19.0 * 64.0 / 20.0, 1e-9);

    // Degenerate data: the input order is the order.
    baysor::MoleculeData point;
    for (int i = 0; i < 5; ++i) {
        point.x.push_back(1.5);
        point.y.push_back(2.5);
        point.gene.push_back(1);
    }
    EXPECT_EQ(baysor::molecule_order_cell_size(point), 0.0);
    EXPECT_TRUE(baysor::spatial_molecule_order<std::int32_t>(point).empty());
    baysor::MoleculeData single;
    single.x.push_back(0.0);
    single.y.push_back(0.0);
    single.gene.push_back(1);
    EXPECT_TRUE(baysor::spatial_molecule_order<std::int64_t>(single).empty());
    EXPECT_TRUE(baysor::spatial_molecule_order<std::int64_t>(baysor::MoleculeData{}).empty());
}

// ============================================================================
// The permutation: Z order, input order within a cell
// ============================================================================

namespace {

// Four clusters of `per_corner` molecules at the corners of a 100 x 100 box,
// interleaved in the input: molecule i belongs to corner i % 4. The jitter is
// smaller than the 100-unit spacing, and the density-derived cell size
// (sqrt(100*100*64/(4*per_corner)) = 80 at per_corner = 25) splits the corners
// into four different cells.
baysor::MoleculeData four_corners(int per_corner, bool four_d = false) {
    baysor::MoleculeData d;
    for (int i = 0; i < 4 * per_corner; ++i) {
        const int corner = i % 4;
        const int within = i / 4;
        d.x.push_back((corner % 2 == 0 ? 0.0 : 100.0) + 0.01 * within);
        d.y.push_back((corner / 2 == 0 ? 0.0 : 100.0) + 0.005 * within);
        d.gene.push_back(1);
        if (four_d) d.z.push_back(0.1 * (i % 7));
    }
    return d;
}

// The expected Z order of the four corner cells: (0,0), (x=1,y=0), (0,1),
// (1,1), i.e. corners 0, 1, 2, 3, each block in input order.
std::vector<std::int32_t> expected_corner_order(int per_corner) {
    std::vector<std::int32_t> expected;
    for (int corner : {0, 1, 2, 3}) {
        for (int within = 0; within < per_corner; ++within) {
            expected.push_back(static_cast<std::int32_t>(within * 4 + corner));
        }
    }
    return expected;
}

} // namespace

TEST(MoleculeOrder, MortonOrderIsTheZOrderOfTheCells) {
    const auto d = four_corners(25);
    const auto order = baysor::spatial_molecule_order<std::int32_t>(d);
    ASSERT_EQ(order.size(), 100u);
    EXPECT_EQ(order, expected_corner_order(25));
    // The order is a permutation of 0..n-1.
    auto sorted = order;
    std::sort(sorted.begin(), sorted.end());
    ASSERT_EQ(sorted.size(), 100u);
    for (int i = 0; i < 100; ++i) EXPECT_EQ(sorted[static_cast<std::size_t>(i)], i);
}

TEST(MoleculeOrder, InputOrderWithinACell) {
    // Interleaved input: the cells are the four corners, so every cell's block
    // of the spatial order is the input order of that corner's molecules.
    const auto d = four_corners(25);
    const auto order = baysor::spatial_molecule_order<std::int32_t>(d);
    ASSERT_EQ(order.size(), 100u);
    for (const auto& expected : {expected_corner_order(25)}) {
        EXPECT_EQ(order, expected);
    }

    // The same property on a uniform grid, stated for the grid the function
    // actually uses: molecules of one cell keep the input order.
    baysor::MoleculeData grid;
    for (int i = 0; i < 400; ++i) {
        grid.x.push_back(0.5 * (i % 20) + 0.1 * (i / 20));
        grid.y.push_back(0.5 * ((i * 7) % 20) + 0.1 * (i / 20));
        grid.gene.push_back(1 + i % 4);
    }
    const double cell = baysor::molecule_order_cell_size(grid);
    ASSERT_GT(cell, 0.0);
    double min_x = *std::min_element(grid.x.begin(), grid.x.end());
    double min_y = *std::min_element(grid.y.begin(), grid.y.end());
    const auto grid_order = baysor::spatial_molecule_order<std::int32_t>(grid);
    ASSERT_EQ(grid_order.size(), grid.x.size());
    std::map<std::pair<std::int64_t, std::int64_t>, std::vector<std::int32_t>> per_cell;
    for (std::int32_t i : grid_order) {
        const auto ix = static_cast<std::int64_t>(std::floor((grid.x[static_cast<std::size_t>(i)] - min_x) / cell));
        const auto iy = static_cast<std::int64_t>(std::floor((grid.y[static_cast<std::size_t>(i)] - min_y) / cell));
        per_cell[{ix, iy}].push_back(i);
    }
    for (const auto& [cell_xy, ids] : per_cell) {
        auto ascending = ids;
        std::sort(ascending.begin(), ascending.end());
        EXPECT_EQ(ids, ascending) << "cell " << cell_xy.first << "," << cell_xy.second;
    }
}

TEST(MoleculeOrder, MortonOrderIsSpatiallyLocal) {
    // 2000 molecules uniformly spread over 200 x 200, in a non-spatial
    // (gene-sorted) input order: the 5 nearest neighbours of a molecule are
    // then close in the processing order and random rows apart in the input
    // order. That is the property every stage reads (neighbours, not the next
    // row), so it is measured over the neighbours.
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> unif(0.0, 200.0);
    baysor::MoleculeData d;
    for (int i = 0; i < 2000; ++i) {
        d.x.push_back(unif(rng));
        d.y.push_back(unif(rng));
        d.gene.push_back(1 + i % 3);
    }
    std::vector<int> input_ids(d.x.size());
    for (std::size_t i = 0; i < input_ids.size(); ++i) input_ids[i] = static_cast<int>(i);
    std::stable_sort(input_ids.begin(), input_ids.end(), [&](int a, int b) {
        return d.gene[static_cast<std::size_t>(a)] < d.gene[static_cast<std::size_t>(b)];
    });
    baysor::MoleculeData shuffled;
    for (int id : input_ids) {
        shuffled.x.push_back(d.x[static_cast<std::size_t>(id)]);
        shuffled.y.push_back(d.y[static_cast<std::size_t>(id)]);
        shuffled.gene.push_back(d.gene[static_cast<std::size_t>(id)]);
    }
    const auto order = baysor::spatial_molecule_order<std::int32_t>(shuffled);
    ASSERT_EQ(order.size(), shuffled.x.size());
    // Position of input row i in the processing order.
    std::vector<std::int64_t> processing_row(shuffled.x.size());
    for (std::size_t j = 0; j < order.size(); ++j) {
        processing_row[static_cast<std::size_t>(order[j])] = static_cast<std::int64_t>(j);
    }
    const int k = 5;
    std::vector<std::int64_t> distances_input, distances_spatial;
    for (std::size_t i = 0; i < shuffled.x.size(); i += 50) {
        std::vector<std::pair<double, std::size_t>> by_distance;
        for (std::size_t j = 0; j < shuffled.x.size(); ++j) {
            if (j == i) continue;
            by_distance.emplace_back(std::hypot(shuffled.x[i] - shuffled.x[j],
                                                shuffled.y[i] - shuffled.y[j]), j);
        }
        std::partial_sort(by_distance.begin(), by_distance.begin() + k, by_distance.end());
        for (int e = 0; e < k; ++e) {
            const auto j = by_distance[static_cast<std::size_t>(e)].second;
            distances_input.push_back(std::llabs(static_cast<std::int64_t>(j) -
                                                 static_cast<std::int64_t>(i)));
            distances_spatial.push_back(std::llabs(processing_row[j] - processing_row[i]));
        }
    }
    auto median = [](std::vector<std::int64_t> v) {
        const std::size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
        return v[mid];
    };
    const std::int64_t input_median = median(distances_input);
    const std::int64_t spatial_median = median(distances_spatial);
    EXPECT_LT(spatial_median, input_median / 10) << "input " << input_median
                                                 << ", spatial " << spatial_median;
    EXPECT_LT(spatial_median, 200);
}

TEST(MoleculeOrder, OrderIsDeterministicThreadAndWidthIndependent) {
    baysor::MoleculeData d = make_molecules();
    std::vector<std::int32_t> narrow;
    std::vector<std::int64_t> wide;
    {
        PoolSizeGuard pool(1);
        narrow = baysor::spatial_molecule_order<std::int32_t>(d);
    }
    {
        PoolSizeGuard pool(6);
        narrow = baysor::spatial_molecule_order<std::int32_t>(d);
        wide = baysor::spatial_molecule_order<std::int64_t>(d);
    }
    ASSERT_EQ(narrow.size(), d.x.size());
    ASSERT_EQ(wide.size(), d.x.size());
    for (std::size_t i = 0; i < narrow.size(); ++i) {
        EXPECT_EQ(static_cast<std::int64_t>(narrow[i]), wide[i]) << i;
    }
    // Twice the same call: the same order.
    const auto again = baysor::spatial_molecule_order<std::int32_t>(d);
    EXPECT_EQ(again, narrow);
}

TEST(MoleculeOrder, ThreeDimensionalDataIsOrderedByXY) {
    const auto flat = four_corners(25);
    const auto spatial_3d = four_corners(25, /*four_d=*/true);
    ASSERT_EQ(spatial_3d.z.size(), spatial_3d.x.size());
    const auto order_2d = baysor::spatial_molecule_order<std::int32_t>(flat);
    const auto order_3d = baysor::spatial_molecule_order<std::int32_t>(spatial_3d);
    EXPECT_EQ(order_3d, order_2d);
}

// ============================================================================
// Permutation helpers and MoleculeData
// ============================================================================

TEST(MoleculeOrder, VectorPermutationRoundTrip) {
    std::vector<int> v = {10, 20, 30, 40, 50};
    const std::vector<std::int32_t> order = {4, 0, 3, 1, 2};
    auto permuted = v;
    baysor::permute_to_order(permuted, order);
    EXPECT_EQ(permuted, (std::vector<int>{50, 10, 40, 20, 30}));
    baysor::permute_to_input_order(permuted, order);
    EXPECT_EQ(permuted, v);
    // An empty array is an optional per-molecule column; an empty order is the
    // identity.
    std::vector<double> empty;
    baysor::permute_to_order(empty, order);
    EXPECT_TRUE(empty.empty());
    baysor::permute_to_input_order(empty, std::vector<std::int32_t>{});
    EXPECT_EQ(v, (std::vector<int>{10, 20, 30, 40, 50}));
    EXPECT_THROW(baysor::permute_to_order(v, std::vector<std::int32_t>{0, 1}),
                 std::invalid_argument);
}

TEST(MoleculeOrder, MoleculeDataRoundTrip) {
    const baysor::MoleculeData original = make_molecules();
    const auto order = baysor::spatial_molecule_order<std::int32_t>(original);
    ASSERT_FALSE(order.empty());

    baysor::MoleculeData d = original;
    baysor::permute_molecules(d, order);
    for (std::size_t j = 0; j < order.size(); ++j) {
        const auto i = static_cast<std::size_t>(order[j]);
        EXPECT_EQ(d.x[j], original.x[i]) << j;
        EXPECT_EQ(d.y[j], original.y[i]) << j;
        EXPECT_EQ(d.gene[j], original.gene[i]) << j;
        EXPECT_EQ(d.confidence[j], original.confidence[i]) << j;
        EXPECT_EQ(d.cluster[j], original.cluster[i]) << j;
        EXPECT_EQ(d.prior_segmentation[j], original.prior_segmentation[i]) << j;
        EXPECT_EQ(d.nuclei_probs[j], original.nuclei_probs[i]) << j;
        EXPECT_EQ(d.source_transcript_id[j], original.source_transcript_id[i]) << j;
    }
    // The gene vocabulary is not per molecule.
    EXPECT_EQ(d.gene_names, original.gene_names);

    baysor::restore_molecule_order(d, order);
    EXPECT_EQ(d.x, original.x);
    EXPECT_EQ(d.y, original.y);
    EXPECT_EQ(d.z, original.z);
    EXPECT_EQ(d.gene, original.gene);
    EXPECT_EQ(d.confidence, original.confidence);
    EXPECT_EQ(d.cluster, original.cluster);
    EXPECT_EQ(d.prior_segmentation, original.prior_segmentation);
    EXPECT_EQ(d.nuclei_probs, original.nuclei_probs);
    EXPECT_EQ(d.source_transcript_id, original.source_transcript_id);
}

// ============================================================================
// End to end: the outputs are in the input row order
// ============================================================================

namespace {

// Coordinates and genes on a grid, written with a formatting that both the
// input writer and the CSV writer of the molecule table reproduce exactly.
// The rows are grouped by gene (as Atera stores them), so the row order is as
// far from spatial as it gets.
std::string write_gene_sorted_csv(const TempDir& tmp, int per_cell) {
    const fs::path path = tmp.path / "mols.csv";
    std::ofstream f(path);
    f << "x,y,gene,cell_id\n";
    for (int gene = 0; gene < 3; ++gene) {
        for (int c = 0; c < 4; ++c) {
            const double cx = 8.0 + 16.0 * (c % 2), cy = 8.0 + 16.0 * (c / 2);
            for (int i = 0; i < per_cell; ++i) {
                const double x = cx + 0.25 * (i % 8), y = cy + 0.25 * (i / 8);
                f << x << "," << y << ",G" << gene << "," << (c + 1) << "\n";
            }
        }
    }
    return path.string();
}

CliResult run_with_env(const TempDir& tmp, const std::string& args, const std::string& env) {
    const fs::path out_p = tmp.path / "stdout.txt";
    const fs::path err_p = tmp.path / "stderr.txt";
    const std::string cmd = env + " '" + std::string(BAYSOR_CLI_PATH) + "' " + args +
                            " > '" + out_p.string() + "' 2> '" + err_p.string() + "'";
    const int status = std::system(cmd.c_str());
    CliResult r;
    if (status >= 0 && WIFEXITED(status)) r.exit_code = WEXITSTATUS(status);
    r.out = read_text_file(out_p) + read_text_file(err_p);
    return r;
}

std::string toy_run_args(const std::string& csv, const fs::path& out, const std::string& extra,
                         int threads = 2, int iters = 12) {
    return "run '" + csv + "' :cell_id --prior-segmentation-confidence 0.5 -m 10 -s 3"
           " --n-clusters 2 --iters " + std::to_string(iters) + " -t " +
           std::to_string(threads) + " -o '" + out.string() + "'" + extra;
}

// The `cell_id` column of write_gene_sorted_csv, in input row order: the prior
// labels the run must write back unchanged.
std::vector<std::string> input_prior_labels(const std::string& csv) {
    std::vector<std::string> labels;
    std::ifstream f(csv);
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        const auto last = line.rfind(',');
        labels.push_back(line.substr(last + 1));
    }
    return labels;
}

// A checkpoint header as an older build wrote it: magic, payload format, byte
// order, the JSON manifest and a newline. `order` is the molecule order
// recorded in the manifest (empty: none, as before the spatial order). The
// payload is left empty: a resume refuses the order right after the header.
void write_checkpoint_header(const fs::path& path, int format, const std::string& order) {
    std::string json = std::string("{\"baysor_version\":\"") + BAYSOR_VERSION +
                       "\",\"checkpoint_format\":" + std::to_string(format) +
                       ",\"stage\":\"clustering\"";
    if (!order.empty()) json += ",\"molecule_order\":\"" + order + "\"";
    json += "}";

    fs::create_directories(path.parent_path());
    std::ofstream f(path, std::ios::binary);
    const char magic[8] = {'B', 'A', 'Y', 'S', 'C', 'K', 'P', 'T'};
    // The current file version (kFormatVersion in checkpoint_io.cpp): the
    // header must pass the version check so that the order check runs.
    const std::uint32_t payload_format = 6, byte_order_mark = 0x01020304U;
    const std::uint64_t len = json.size();
    f.write(magic, sizeof(magic));
    f.write(reinterpret_cast<const char*>(&payload_format), sizeof(payload_format));
    f.write(reinterpret_cast<const char*>(&byte_order_mark), sizeof(byte_order_mark));
    f.write(reinterpret_cast<const char*>(&len), sizeof(len));
    f.write(json.data(), static_cast<std::streamsize>(json.size()));
    f.put('\n');
}

} // namespace

TEST(MoleculeOrderCli, PerMoleculeOutputsAreInInputRowOrder) {
    TempDir tmp("morder_rows");
    const std::string csv = write_gene_sorted_csv(tmp, 24);
    const auto input_rows = [&]() {
        // (gene, x, y) of every input row, as written.
        std::vector<std::string> rows;
        std::ifstream f(csv);
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line)) {
            // x,y,gene,cell_id -> gene,x,y as the molecule table writes them.
            const auto a = line.find(',');
            const auto b = line.find(',', a + 1);
            const auto c = line.find(',', b + 1);
            rows.push_back(line.substr(b + 1, c - b - 1) + "," + line.substr(0, a) + "," +
                           line.substr(a + 1, b - a - 1));
        }
        return rows;
    }();

    const fs::path out = tmp.path / "out";
    const auto r = run_cli(tmp, toy_run_args(csv, out, " --no-checkpoints"));
    ASSERT_EQ(r.exit_code, 0) << r.out;
    EXPECT_NE(r.out.find("Processing molecules in spatial (Morton) order"),
              std::string::npos) << r.out;
    // segmentation.csv: cell,gene,x,y,... in the input row order.
    const auto genes = csv_column(out / "segmentation.csv", "gene");
    const auto xs = csv_column(out / "segmentation.csv", "x");
    const auto ys = csv_column(out / "segmentation.csv", "y");
    ASSERT_EQ(genes.size(), input_rows.size());
    for (std::size_t i = 0; i < genes.size(); ++i) {
        EXPECT_EQ(genes[i] + "," + xs[i] + "," + ys[i], input_rows[i]) << "row " << i;
    }
    // The prior label (the input `cell_id`) is restored with the other columns.
    const auto prior = csv_column(out / "segmentation.csv", "prior_segmentation");
    const auto expected_prior = input_prior_labels(csv);
    ASSERT_EQ(prior.size(), expected_prior.size());
    for (std::size_t i = 0; i < prior.size(); ++i) {
        EXPECT_EQ(prior[i], expected_prior[i]) << "row " << i;
    }
}

TEST(MoleculeOrderCli, ParquetPriorSegmentationIsInInputRowOrder) {
    TempDir tmp("morder_prior_pq");
    const std::string csv = write_gene_sorted_csv(tmp, 24);
    const auto expected_prior = input_prior_labels(csv);
    const fs::path out = tmp.path / "out";
    const auto r = run_cli(tmp, toy_run_args(csv, out,
                                             " --no-checkpoints --output-style parquet", 1));
    ASSERT_EQ(r.exit_code, 0) << r.out;
    const auto prior = baysor::read_double_column((out / "molecules.parquet").string(),
                                                  "prior_segmentation");
    ASSERT_EQ(prior.size(), expected_prior.size());
    for (std::size_t i = 0; i < prior.size(); ++i) {
        EXPECT_EQ(prior[i], std::stod(expected_prior[i])) << "row " << i;
    }
}

TEST(MoleculeOrderCli, RunsAreDeterministicAndWidthIndependent) {
    TempDir tmp("morder_det");
    const std::string csv = write_gene_sorted_csv(tmp, 24);
    const fs::path narrow = tmp.path / "narrow";
    const fs::path narrow2 = tmp.path / "narrow2";
    const fs::path wide = tmp.path / "wide";
    ASSERT_EQ(run_cli(tmp, toy_run_args(csv, narrow, " --no-checkpoints")).exit_code, 0);
    ASSERT_EQ(run_cli(tmp, toy_run_args(csv, narrow2, " --no-checkpoints")).exit_code, 0);
    const auto w = run_with_env(tmp, toy_run_args(csv, wide, " --no-checkpoints"),
                                "BAYSOR_FORCE_WIDE_INDICES=1");
    ASSERT_EQ(w.exit_code, 0) << w.out;
    for (const char* name : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_polygons_2d.json"}) {
        const std::string a = read_text_file(narrow / name);
        EXPECT_FALSE(a.empty()) << name;
        EXPECT_EQ(a, read_text_file(narrow2 / name)) << name << " (repeat run)";
        EXPECT_EQ(a, read_text_file(wide / name)) << name << " (wide molecule ids)";
    }
}

TEST(MoleculeOrderCli, ResumeOfASpatialCheckpointMatchesTheUninterruptedRun) {
    TempDir tmp("morder_resume");
    const std::string csv = write_gene_sorted_csv(tmp, 24);

    const fs::path full = tmp.path / "full";
    ASSERT_EQ(run_cli(tmp, toy_run_args(csv, full, " --no-checkpoints")).exit_code, 0);

    // Interrupted after the clustering, resumed in the (only) spatial order.
    const fs::path out = tmp.path / "run";
    const auto first = run_with_env(tmp, toy_run_args(csv, out, ""),
                                    "BAYSOR_TEST_INTERRUPT_AT=clustering");
    ASSERT_EQ(first.exit_code, 143) << first.out;
    const auto resumed = run_cli(tmp, toy_run_args(csv, out, "") + " --resume");
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
    for (const char* name : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_polygons_2d.json"}) {
        const std::string expected = read_text_file(full / name);
        EXPECT_FALSE(expected.empty()) << name;
        EXPECT_EQ(expected, read_text_file(out / name)) << name;
    }
}

TEST(MoleculeOrderCli, InputOrderCheckpointIsRefused) {
    TempDir tmp("morder_ckpt");
    const std::string csv = write_gene_sorted_csv(tmp, 24);

    // A checkpoint of a build that kept the input row order: format 3 with the
    // removed input order recorded, and format 2, which predates the order
    // field. The payload is empty: the order is checked right after the
    // header, before any of it is read.
    struct Case {
        int format;
        std::string order;
        std::string expected;
    };
    const Case cases[] = {
        {3, "input", "input molecule order that this build removed"},
        {2, "", "checkpoint format 2"},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.format);
        const fs::path out = tmp.path / ("out" + std::to_string(c.format));
        write_checkpoint_header(out / "checkpoint" / "checkpoint.bin", c.format, c.order);
        const auto r = run_cli(tmp, toy_run_args(csv, out, "") + " --resume");
        const std::string all = r.out + r.err;
        EXPECT_EQ(r.exit_code, 1) << all;
        EXPECT_NE(all.find("processed the molecules in the input row order"),
                  std::string::npos) << all;
        EXPECT_NE(all.find(c.expected), std::string::npos) << all;
        EXPECT_NE(all.find("without --resume"), std::string::npos) << all;
    }
}

TEST(MoleculeOrderCli, RemovedOptionIsRejected) {
    TempDir tmp("morder_removed");
    const std::string csv = write_gene_sorted_csv(tmp, 4);
    const auto r = run_cli(tmp, toy_run_args(csv, tmp.path / "out", " --molecule-order input"));
    EXPECT_NE(r.exit_code, 0);
    const std::string all = r.out + r.err;
    EXPECT_NE(all.find("--molecule-order"), std::string::npos) << all;
}

#endif // !defined(BAYSOR_CLI_PATH) || defined(_WIN32)
