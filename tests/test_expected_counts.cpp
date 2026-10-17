// Expected counts (Loom layer `expected`): the per-molecule accumulator of
// E-step posteriors, the final weights (survivors + noise, prune < 0.2, hard
// prior), the cell x gene matrix, the BMM integration (read-only: the
// segmentation does not change) and the writers / config key.
#include <gtest/gtest.h>

#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/distributions/categorical_smoothed.h"
#include "baysor/processing/distributions/mv_normal.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/bmm_data.h"
#include "baysor/processing/models/component.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/reporting/output.h"
#include "baysor/utils/options.h"
#include "baysor/utils/thread_pool.h"

#include <hdf5.h>

#include <cmath>
#include <fstream>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

#include "test_cov_helpers.h"

using baysor::ExpectedCountsAccumulator;
using baysor::ExpectedCountsParams;

namespace {

float weight_of(const std::vector<std::pair<int, float>>& w, int cell) {
    for (const auto& [c, v] : w) if (c == cell) return v;
    return 0.0f;
}

float total(const std::vector<std::pair<int, float>>& w) {
    float s = 0.0f;
    for (const auto& e : w) s += e.second;
    return s;
}

struct PoolSizeGuard {
    explicit PoolSizeGuard(int n) { baysor::set_thread_pool_size(n); }
    ~PoolSizeGuard() { baysor::set_thread_pool_size(old); }
    int old = baysor::thread_pool_size();
};

// Three overlapping blobs, two genes, chain edges across blob borders and
// partial noise confidence, so that molecules have several candidates.
baysor::BmmData<2> make_overlapping_blobs(int n_per_blob) {
    const int n = 3 * n_per_blob;
    baysor::BmmData<2> data;
    data.position_data.resize(2, n);
    data.assignment.resize(n);
    data.composition_data.resize(n);
    data.confidence.resize(n);
    std::vector<int> src, dst;
    for (int b = 0; b < 3; ++b) {
        for (int j = 0; j < n_per_blob; ++j) {
            const int i = b * n_per_blob + j;
            const double u = static_cast<double>((i * 2654435761u) % 1000u) / 1000.0 - 0.5;
            const double v = static_cast<double>((i * 40503u) % 1000u) / 1000.0 - 0.5;
            data.position_data.col(i) << 3.0 * b + 4.0 * u, 2.0 * v;
            data.assignment[i] = b + 1;
            data.composition_data[i] = (i * 7) % 2;
            data.confidence[i] = 0.9;
            if (i + 1 < n) { src.push_back(i); dst.push_back(i + 1); }
        }
        Eigen::Vector2d center;
        center << 3.0 * b, 0.0;
        baysor::MvNormal<2> pos(center, Eigen::Matrix2d::Identity());
        baysor::CategoricalSmoothed comp(2, 1.0);
        comp.set_dense_counts({b == 0 ? 3.0f : 1.0f, b == 0 ? 1.0f : 3.0f});
        baysor::Component<2> c(pos, comp, std::nullopt, b + 1);
        c.prior_probability = 1.0;
        c.n_samples = n_per_blob;
        c.confidence = 1.0;
        data.components.push_back(c);
    }
    const std::vector<double> wt(src.size(), 1.0);
    data.adj_list = baysor::AdjList::from_edge_list(src.data(), dst.data(), wt.data(),
                                                    static_cast<int>(src.size()), n);
    data.max_component_guid = 3;
    data.noise_density = 1e-3;
    return data;
}

void run_bmm(baysor::BmmData<2>& data, double tol = 0.0) {
    baysor::bmm(data, /*min_molecules_drop=*/2, /*n_iters=*/9,
                /*assignment_history_depth=*/4, /*verbose=*/false,
                /*component_split_step=*/3, /*refine=*/true,
                /*freeze_composition=*/false, /*freeze_position=*/false,
                /*freeze_components=*/false, tol);
}

} // namespace

TEST(ExpectedCounts, SlotsAccumulateFillAndEvictTheSmallest) {
    ExpectedCountsAccumulator acc;
    acc.reset(2);
    EXPECT_EQ(acc.memory_bytes(), 2u * (4 * 8 + 4));
    acc.add_component(0, 11, 0.5f);
    acc.add_component(0, 11, 0.25f);          // same GUID: summed
    acc.add_component(0, 12, 0.1f);
    acc.add_component(0, 13, 0.3f);
    acc.add_component(0, 14, 0.05f);          // 4 slots full now
    acc.add_noise(0, 0.2f);
    acc.add_component(0, 15, 0.01f);          // smaller than every slot: dropped
    acc.add_component(0, 16, 0.2f);           // replaces GUID 14 (0.05)
    std::unordered_map<int, float> slots;
    for (int k = 0; k < ExpectedCountsAccumulator::kSlots; ++k) slots[acc.slot_guid(0, k)] = acc.slot_sum(0, k);
    EXPECT_FLOAT_EQ(slots.at(11), 0.75f);
    EXPECT_FLOAT_EQ(slots.at(12), 0.1f);
    EXPECT_FLOAT_EQ(slots.at(13), 0.3f);
    EXPECT_FLOAT_EQ(slots.at(16), 0.2f);
    EXPECT_EQ(slots.count(14), 0u);
    EXPECT_EQ(slots.count(15), 0u);
    EXPECT_FLOAT_EQ(acc.noise_sum(0), 0.2f);
    // molecule 1 untouched
    EXPECT_FLOAT_EQ(acc.noise_sum(1), 0.0f);
    EXPECT_EQ(acc.slot_guid(1, 0), 0);

    ExpectedCountsAccumulator other;
    other.reset(2);
    other.add_component(1, 21, 1.0f);
    other.add_noise(0, 0.5f);
    other.add_component(0, 11, 0.25f);
    acc.merge(other);
    EXPECT_FLOAT_EQ(acc.noise_sum(0), 0.7f);
    EXPECT_FLOAT_EQ(acc.slot_guid(1, 0), 21);
    float s11 = 0.0f;
    for (int k = 0; k < 4; ++k) if (acc.slot_guid(0, k) == 11) s11 = acc.slot_sum(0, k);
    EXPECT_FLOAT_EQ(s11, 1.0f);
}

TEST(ExpectedCounts, WeightsNormaliseOverSurvivorsAndPruneSmallCells) {
    ExpectedCountsAccumulator acc;
    acc.reset(1);
    // window of 10 iterations: cell A (guid 7) 6, cell B (guid 8) 2.5,
    // cell C (guid 9) 0.5, vanished guid 99 0.5, noise 0.5
    acc.add_component(0, 7, 6.0f);
    acc.add_component(0, 8, 2.5f);
    acc.add_component(0, 9, 0.5f);
    acc.add_component(0, 99, 0.5f);
    acc.add_noise(0, 0.5f);
    const std::unordered_map<int, int> g2c = {{7, 1}, {8, 2}, {9, 3}};
    std::vector<std::pair<int, float>> w;

    ExpectedCountsParams no_prune;
    no_prune.prune_below = 0.0;
    baysor::expected_molecule_weights(acc, 0, g2c, 1, false, no_prune, w);
    // survivors + noise total 9.5; the vanished GUID is dropped
    EXPECT_NEAR(weight_of(w, 1), 6.0 / 9.5, 1e-6);
    EXPECT_NEAR(weight_of(w, 2), 2.5 / 9.5, 1e-6);
    EXPECT_NEAR(weight_of(w, 3), 0.5 / 9.5, 1e-6);
    EXPECT_NEAR(weight_of(w, 0), 0.5 / 9.5, 1e-6);
    EXPECT_NEAR(total(w), 1.0, 1e-6);

    ExpectedCountsParams params;   // prune < 0.2
    baysor::expected_molecule_weights(acc, 0, g2c, 1, false, params, w);
    // C (0.053) is removed; noise (0.053) is kept although small
    EXPECT_EQ(weight_of(w, 3), 0.0f);
    EXPECT_NEAR(weight_of(w, 1), 6.0 / 9.0, 1e-6);
    EXPECT_NEAR(weight_of(w, 2), 2.5 / 9.0, 1e-6);
    EXPECT_NEAR(weight_of(w, 0), 0.5 / 9.0, 1e-6);
    EXPECT_NEAR(total(w), 1.0, 1e-6);
}

TEST(ExpectedCounts, FallbacksAndHardPrior) {
    ExpectedCountsAccumulator acc;
    acc.reset(3);
    // molecule 0: six-way split without noise, all below 0.2 after the
    // 4-slot cap -> keeps its largest candidate
    for (int g = 1; g <= 4; ++g) acc.add_component(0, g, g == 2 ? 0.26f : 0.245f);
    // molecule 1: only a vanished GUID -> hard assignment
    acc.add_component(1, 50, 1.0f);
    // molecule 2: split, but has a prior segment
    acc.add_component(2, 1, 0.6f);
    acc.add_component(2, 2, 0.4f);
    const std::unordered_map<int, int> g2c = {{1, 1}, {2, 2}, {3, 3}, {4, 4}};
    std::vector<std::pair<int, float>> w;
    ExpectedCountsParams params;
    params.prune_below = 0.3;
    baysor::expected_molecule_weights(acc, 0, g2c, 3, false, params, w);
    ASSERT_EQ(w.size(), 1u);
    EXPECT_EQ(w[0].first, 2);
    EXPECT_FLOAT_EQ(w[0].second, 1.0f);

    params.prune_below = 0.2;
    baysor::expected_molecule_weights(acc, 1, g2c, 4, false, params, w);
    ASSERT_EQ(w.size(), 1u);
    EXPECT_EQ(w[0].first, 4);

    baysor::expected_molecule_weights(acc, 2, g2c, 2, true, params, w);
    EXPECT_EQ(w.size(), 2u);   // no hard prior: soft
    params.hard_prior = true;
    baysor::expected_molecule_weights(acc, 2, g2c, 2, true, params, w);
    ASSERT_EQ(w.size(), 1u);   // hard prior: point mass on the enforced owner
    EXPECT_EQ(w[0].first, 2);
    EXPECT_FLOAT_EQ(w[0].second, 1.0f);
    baysor::expected_molecule_weights(acc, 2, g2c, 0, true, params, w);
    ASSERT_EQ(w.size(), 1u);   // segment without a surviving cell -> noise
    EXPECT_EQ(w[0].first, 0);
}

TEST(ExpectedCounts, MatrixSumsCellWeightsPerGeneAndSkipsNoise) {
    ExpectedCountsAccumulator acc;
    acc.reset(4);
    acc.add_component(0, 1, 0.7f); acc.add_component(0, 2, 0.3f);   // gene 0
    acc.add_component(1, 1, 1.0f);                                  // gene 1
    acc.add_noise(2, 1.0f);                                         // gene 0, noise
    acc.add_component(3, 2, 0.5f); acc.add_noise(3, 0.5f);          // no gene
    const std::unordered_map<int, int> g2c = {{1, 1}, {2, 2}};
    const std::vector<int> assignment = {1, 1, 0, 2};
    const std::vector<int> genes = {0, 1, 0, -1};
    const auto m = baysor::expected_count_matrix(acc, g2c, assignment, genes, {}, 2, 2,
                                                 ExpectedCountsParams{});
    ASSERT_EQ(m.rows(), 2);
    ASSERT_EQ(m.cols(), 2);
    EXPECT_NEAR(m.coeff(0, 0), 0.7, 1e-6);
    EXPECT_NEAR(m.coeff(0, 1), 1.0, 1e-6);
    EXPECT_NEAR(m.coeff(1, 0), 0.3, 1e-6);
    EXPECT_NEAR(m.coeff(1, 1), 0.0, 1e-6);
    EXPECT_NEAR(m.sum(), 2.0, 1e-6);
}

TEST(ExpectedCounts, BmmAccumulationDoesNotChangeTheSegmentation) {
    PoolSizeGuard guard(3);
    for (double tol : {0.0, 1e-9}) {
        auto plain = make_overlapping_blobs(400);
        run_bmm(plain, tol);

        auto with = make_overlapping_blobs(400);
        ExpectedCountsAccumulator acc;
        with.expected_counts = &acc;
        run_bmm(with, tol);

        EXPECT_EQ(with.assignment, plain.assignment) << "tol " << tol;
        EXPECT_EQ(with.assignment_confidence, plain.assignment_confidence) << "tol " << tol;
        EXPECT_FALSE(with.expected_counts_active);
        ASSERT_EQ(acc.size(), with.n_molecules());
        // Every window iteration adds one normalised vector per molecule:
        // the sums are the window length (4 with tol = 0; 4..7 with tol > 0
        // and two blocks; nothing is evicted with <= 3 candidates)
        bool split = false;
        for (int i = 0; i < acc.size(); ++i) {
            double s = acc.noise_sum(i);
            int n_slots = 0;
            for (int k = 0; k < ExpectedCountsAccumulator::kSlots; ++k) {
                s += acc.slot_sum(i, k);
                n_slots += acc.slot_guid(i, k) != 0;
            }
            if (tol == 0.0) EXPECT_NEAR(s, 4.0, 1e-4);
            else { EXPECT_GE(s, 4.0 - 1e-4); EXPECT_LE(s, 7.0 + 1e-4); }
            split |= n_slots > 1;
        }
        EXPECT_TRUE(split);

        std::unordered_map<int, int> g2c;
        for (int c = 0; c < with.n_components(); ++c) g2c[with.components[c].guid] = c + 1;
        const auto m = baysor::expected_count_matrix(acc, g2c, with.assignment, with.composition_data,
                                                     {}, with.n_components(), 2, ExpectedCountsParams{});
        // Expected cell mass is close to the hard cell mass
        int n_hard = 0;
        for (int a : with.assignment) n_hard += a > 0;
        EXPECT_GT(m.sum(), 0.8 * n_hard);
        EXPECT_LT(m.sum(), 1.2 * n_hard);
    }
}

TEST(ExpectedCounts, LoomLayerAndFloat10xH5) {
    baysor_test::TempDir dir("expected_writers");
    Eigen::SparseMatrix<float, Eigen::RowMajor> hard(2, 3), exp(2, 3);
    hard.insert(0, 0) = 2; hard.insert(1, 2) = 1;
    exp.insert(0, 0) = 1.75f; exp.insert(0, 1) = 0.25f; exp.insert(1, 2) = 0.5f;
    const std::vector<std::string> genes = {"G1", "G2", "G3"}, cells = {"cell_1", "cell_2"};

    const std::string with_layer = (dir.path / "with.loom").string();
    const std::string without = (dir.path / "without.loom").string();
    baysor::save_matrix_to_loom(hard, genes, cells, with_layer, {}, {{"expected", &exp}});
    baysor::save_matrix_to_loom(hard, genes, cells, without);

    auto read_2d = [](const std::string& path, const char* ds_name) {
        std::vector<float> v;
        hid_t f = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        EXPECT_GE(f, 0);
        if (H5Lexists(f, "layers", H5P_DEFAULT) <= 0 && std::string(ds_name).rfind("/layers", 0) == 0) {
            H5Fclose(f);
            return v;
        }
        hid_t ds = H5Dopen2(f, ds_name, H5P_DEFAULT);
        EXPECT_GE(ds, 0) << ds_name;
        v.assign(6, -1.0f);
        H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        H5Dclose(ds);
        H5Fclose(f);
        return v;
    };
    // genes x cells on disk
    EXPECT_EQ(read_2d(with_layer, "/matrix"), (std::vector<float>{2, 0, 0, 0, 0, 1}));
    EXPECT_EQ(read_2d(without, "/matrix"), read_2d(with_layer, "/matrix"));
    EXPECT_EQ(read_2d(with_layer, "/layers/expected"), (std::vector<float>{1.75f, 0, 0.25f, 0, 0, 0.5f}));
    EXPECT_TRUE(read_2d(without, "/layers/expected").empty());   // no /layers group

    Eigen::SparseMatrix<float, Eigen::RowMajor> bad(3, 3);
    EXPECT_THROW(baysor::save_matrix_to_loom(hard, genes, cells, without, {}, {{"expected", &bad}}),
                 std::runtime_error);

    const std::string h5 = (dir.path / "expected.h5").string();
    Eigen::SparseMatrix<float> exp_cm(exp);
    baysor::save_matrix_to_10x_h5(exp_cm, genes, cells, h5, /*integer_values=*/false);
    hid_t f = H5Fopen(h5.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    ASSERT_GE(f, 0);
    hid_t ds = H5Dopen2(f, "/matrix/data", H5P_DEFAULT);
    hid_t type = H5Dget_type(ds);
    EXPECT_EQ(H5Tget_class(type), H5T_FLOAT);
    std::vector<float> data(3);
    H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
    EXPECT_EQ(data, (std::vector<float>{1.75f, 0.25f, 0.5f}));   // column (cell) major
    H5Tclose(type);
    H5Dclose(ds);
    H5Fclose(f);

    const auto p = baysor::get_output_paths("out", baysor::OutputStyle::Parquet, "loom");
    EXPECT_EQ(p.counts_expected, "out/feature_matrix_expected.h5");
    EXPECT_EQ(baysor::get_output_paths("out", baysor::OutputStyle::Legacy, "tsv").counts_expected,
              "out/segmentation_counts_expected.tsv");
    EXPECT_EQ(baysor::get_output_paths("out", baysor::OutputStyle::Legacy, "loom").counts_expected, "");
}

TEST(ExpectedCounts, ConfigKeyAndParamsDump) {
    baysor_test::TempDir dir("expected_cfg");
    EXPECT_TRUE(baysor::RunOptions{}.segmentation.expected_counts);
    auto opts = baysor::load_config(dir.write("cfg.toml", "[segmentation]\nexpected_counts = false\n"));
    EXPECT_FALSE(opts.segmentation.expected_counts);

    auto dump_of = [&](const baysor::RunOptions& o) {
        const std::string path = (dir.path / "dump.toml").string();
        baysor::save_params_toml(o, "baysor run", path);
        std::ifstream in(path);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    // Default: the key is not written (dumps stay as in cpp-0.9.0)
    EXPECT_EQ(dump_of(baysor::RunOptions{}).find("expected_counts"), std::string::npos);
    const std::string off = dump_of(opts);
    EXPECT_NE(off.find("expected_counts = false"), std::string::npos) << off;
    // and the dump reads back
    auto again = baysor::load_config(dir.write("dump2.toml", off));
    EXPECT_FALSE(again.segmentation.expected_counts);
}
