// Tests for the built-in gene filter of `run` (algo-v2, --gene-filter-*): the
// per-cluster rule (ranks, depth cap, first-pass clusters), top-n, their
// combination, the flag resolution, the segmentation gene view and the CLI
// outputs.

#include <gtest/gtest.h>

#include "baysor/data_loading/data.h"
#include "baysor/data_loading/gene_map.h"
#include "baysor/processing/data_processing/gene_filter.h"
#include "baysor/utils/options.h"
#include "baysor/utils/thread_pool.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "test_cov_helpers.h"
#include "test_chunk_helpers.h"

namespace {

using baysor::GeneFilterOptions;
using baysor::GeneFilterResult;
using baysor::MoleculeData;
using baysor_test::PoolSizeGuard;
using baysor_test::TempDir;

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Gene names and 1-based ids of `data` from one name per molecule: the unique
/// names in alphabetical order, as the loader numbers them.
void set_genes(MoleculeData& data, const std::vector<std::string>& genes) {
    const std::set<std::string> names(genes.begin(), genes.end());
    data.gene_names.assign(names.begin(), names.end());
    data.gene.clear();
    for (const std::string& g : genes) {
        data.gene.push_back(static_cast<int>(std::distance(names.begin(), names.find(g))) + 1);
    }
}

/// Two spatial domains (left / right half of a 60 x 60 square): 6 marker
/// genes per domain, `n_uniform` (<= 900) genes spread uniformly and 3 genes
/// below the floor. Gene names sort as A* (left markers), B* (right markers),
/// R* (rare), U*.
MoleculeData two_domain_data(unsigned seed = 7, int n_mols = 6000, int n_uniform = 30) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::vector<std::string> genes;
    MoleculeData data;
    for (int i = 0; i < n_mols; ++i) {
        const double x = 60.0 * unif(rng), y = 60.0 * unif(rng);
        data.x.push_back(x);
        data.y.push_back(y);
        const bool left = x < 30.0;
        std::string g;
        if (unif(rng) < 0.6) {
            g = std::string(left ? "A" : "B") + std::to_string(static_cast<int>(unif(rng) * 6));
        } else {
            g = "U" + std::to_string(100 + static_cast<int>(unif(rng) * n_uniform));
        }
        genes.push_back(g);
    }
    // Rare genes: 3, 5 and 9 molecules (< the floor of 10).
    int r = 0;
    for (int count : {3, 5, 9}) {
        for (int c = 0; c < count; ++c) genes[static_cast<size_t>(r++ * 7)] = "R" + std::to_string(count);
    }
    set_genes(data, genes);
    return data;
}

/// What the filter reads of `data` as one tissue section in one block: the
/// run builds the same from a chunk store. Prior cells are the distinct
/// positive labels.
baysor::GeneFilterInput filter_input(const MoleculeData& data) {
    baysor::GeneFilterInput in;
    in.gene_counts.assign(static_cast<size_t>(data.n_genes()), 0);
    for (int g : data.gene)
        if (g >= 1) ++in.gene_counts[static_cast<size_t>(g - 1)];
    in.n_molecules = data.n_molecules();
    const auto [min_x, max_x] = std::minmax_element(data.x.begin(), data.x.end());
    const auto [min_y, max_y] = std::minmax_element(data.y.begin(), data.y.end());
    in.area = (*max_x - *min_x) * (*max_y - *min_y);
    std::set<int> cells;
    for (int label : data.prior_segmentation)
        if (label > 0) cells.insert(label);
    in.prior_units = static_cast<int>(cells.size());
    in.n_blocks = 1;
    in.load_block = [x = data.x, y = data.y, genes = data.gene](int) {
        baysor::GeneFilterBlock block;
        block.x = x;
        block.y = y;
        block.genes = genes;
        return block;
    };
    return in;
}

GeneFilterResult filter_of(const MoleculeData& data, double scale, const GeneFilterOptions& opts,
                           bool has_gene_map = false) {
    return baysor::compute_gene_filter(filter_input(data), scale, opts, has_gene_map);
}

/// The segmentation view of the result on `data`, as the run gives its chunks.
void apply_filter(MoleculeData& data, const GeneFilterResult& result) {
    const baysor::GeneView view = baysor::gene_filter_view(data.gene_names, result);
    if (!view.active()) return;
    data.model_gene = view.apply(data.gene);
    data.model_gene_names = view.model_genes;
}

int gene_id(const MoleculeData& data, const std::string& name) {
    for (int g = 0; g < data.n_genes(); ++g)
        if (data.gene_names[static_cast<size_t>(g)] == name) return g;
    return -1;
}

}  // namespace

// ---------------------------------------------------------------------------
// Options and mode resolution
// ---------------------------------------------------------------------------

TEST(GeneFilterOptions, PerClusterValuesRoundTrip) {
    using baysor::gene_filter_per_cluster_auto;
    using baysor::gene_filter_per_cluster_to_string;
    using baysor::parse_gene_filter_per_cluster;
    EXPECT_EQ(parse_gene_filter_per_cluster(""), gene_filter_per_cluster_auto);
    EXPECT_EQ(parse_gene_filter_per_cluster(" AUTO "), gene_filter_per_cluster_auto);
    EXPECT_EQ(parse_gene_filter_per_cluster("100"), 100);
    EXPECT_EQ(parse_gene_filter_per_cluster("1_000"), 1000);
    EXPECT_EQ(parse_gene_filter_per_cluster("0"), 0);
    EXPECT_EQ(parse_gene_filter_per_cluster(" off "), 0);
    EXPECT_EQ(parse_gene_filter_per_cluster("none"), 0);
    for (int v : {gene_filter_per_cluster_auto, 0, 1, 100, 5000})
        EXPECT_EQ(parse_gene_filter_per_cluster(gene_filter_per_cluster_to_string(v)), v);
    for (const char* bad : {"coexp", "-5", "1.5", "100x"})
        EXPECT_THROW(parse_gene_filter_per_cluster(bad), std::runtime_error) << bad;
}

TEST(GeneFilterOptions, RangeChecks) {
    GeneFilterOptions o;
    EXPECT_NO_THROW(baysor::check_gene_filter_options(o));
    o = {};
    o.per_cluster = 0;  // both filters off is valid
    EXPECT_NO_THROW(baysor::check_gene_filter_options(o));
    o = {};
    o.top_n = 0;
    EXPECT_NO_THROW(baysor::check_gene_filter_options(o));
    o = {};
    o.per_cluster = -2;
    EXPECT_THROW(baysor::check_gene_filter_options(o), std::runtime_error);
    o = {};
    o.top_n = -1;
    EXPECT_THROW(baysor::check_gene_filter_options(o), std::runtime_error);
    o = {};
    o.cell_target = 0.0;
    EXPECT_THROW(baysor::check_gene_filter_options(o), std::runtime_error);
    o = {};
    o.min_molecules = -1;
    EXPECT_THROW(baysor::check_gene_filter_options(o), std::runtime_error);
}

TEST(GeneFilterOptions, Defaults) {
    GeneFilterOptions o;
    EXPECT_EQ(o.per_cluster, baysor::gene_filter_per_cluster_auto);  // auto
    EXPECT_EQ(o.top_n, 0);                                          // off
    EXPECT_EQ(o.min_molecules, 10);
    EXPECT_DOUBLE_EQ(o.cell_target, 50.0);
    EXPECT_EQ(o.seed, 0);
}

TEST(GeneFilterOptions, ConfigKeysAndParamsDump) {
    TempDir dir("gene_filter");
    const std::string cfg = dir.write("c.toml",
        "[molecules]\ngene_filter_per_cluster = 7\ngene_filter_top_n = 123\n"
        "gene_filter_min_molecules = 4\n"
        "gene_filter_cell_target = 30.5\ngene_filter_seed = 3\n");
    const baysor::RunOptions o = baysor::load_config(cfg);
    EXPECT_EQ(o.molecules.gene_filter.per_cluster, 7);
    EXPECT_EQ(o.molecules.gene_filter.top_n, 123);
    EXPECT_EQ(o.molecules.gene_filter.min_molecules, 4);
    EXPECT_DOUBLE_EQ(o.molecules.gene_filter.cell_target, 30.5);
    EXPECT_EQ(o.molecules.gene_filter.seed, 3);
    const std::string dump = baysor::params_toml_string(o, "");
    EXPECT_NE(dump.find("gene_filter_per_cluster = 7"), std::string::npos) << dump;
    EXPECT_NE(dump.find("gene_filter_top_n = 123"), std::string::npos) << dump;
    // The dump reads back to the same options.
    const baysor::RunOptions back = baysor::load_config(dir.write("d.toml", dump));
    EXPECT_EQ(back.molecules.gene_filter.per_cluster, 7);
    EXPECT_EQ(back.molecules.gene_filter.seed, 3);
    // `auto` is dumped as a string and reads back as auto; a quoted number works too.
    const std::string dump_auto = baysor::params_toml_string(baysor::RunOptions{}, "");
    EXPECT_NE(dump_auto.find("gene_filter_per_cluster = \"auto\""), std::string::npos) << dump_auto;
    const baysor::RunOptions back_auto = baysor::load_config(dir.write("e.toml", dump_auto));
    EXPECT_EQ(back_auto.molecules.gene_filter.per_cluster,
              baysor::gene_filter_per_cluster_auto);
    const baysor::RunOptions quoted = baysor::load_config(
        dir.write("f.toml", "[molecules]\ngene_filter_per_cluster = \"50\"\n"));
    EXPECT_EQ(quoted.molecules.gene_filter.per_cluster, 50);
}

TEST(GeneFilterResolution, AutoDependsOnThePanelSizeAndAGeneMapTurnsBothOff) {
    using baysor::gene_filter_per_cluster_auto;
    using baysor::resolve_gene_filter_per_cluster;
    using baysor::resolve_gene_filter_top_n;
    // auto: 100 genes per cluster for panels of >= 1000 genes, off otherwise.
    EXPECT_EQ(resolve_gene_filter_per_cluster(gene_filter_per_cluster_auto, 999, false), 0);
    EXPECT_EQ(resolve_gene_filter_per_cluster(gene_filter_per_cluster_auto, 1000, false), 100);
    EXPECT_EQ(resolve_gene_filter_per_cluster(0, 5000, false), 0);
    EXPECT_EQ(resolve_gene_filter_per_cluster(50, 10, false), 50);
    // A gene map turns both filters off.
    EXPECT_EQ(resolve_gene_filter_per_cluster(gene_filter_per_cluster_auto, 5000, true), 0);
    EXPECT_EQ(resolve_gene_filter_per_cluster(100, 5000, true), 0);
    EXPECT_EQ(resolve_gene_filter_top_n(2000, false), 2000);
    EXPECT_EQ(resolve_gene_filter_top_n(0, false), 0);
    EXPECT_EQ(resolve_gene_filter_top_n(2000, true), 0);

    const MoleculeData data = two_domain_data();
    GeneFilterOptions o;  // auto on a 45-gene panel -> both off
    const GeneFilterResult r = filter_of(data, 2.0, o);
    EXPECT_FALSE(r.any_enabled());
    EXPECT_EQ(r.per_cluster, 0);
    EXPECT_EQ(r.top_n, 0);
    EXPECT_NE(r.off_reason.find("auto"), std::string::npos);
    EXPECT_EQ(r.n_kept, data.n_genes());
    // An explicit top-n still runs on a small panel.
    o.top_n = 5;
    const GeneFilterResult n = filter_of(data, 2.0, o);
    EXPECT_TRUE(n.top_n_filter.enabled);
    EXPECT_EQ(n.top_n, 5);
    // Both off explicitly.
    o = {};
    o.per_cluster = 0;
    const GeneFilterResult off = filter_of(data, 2.0, o);
    EXPECT_FALSE(off.any_enabled());
    EXPECT_NE(off.off_reason.find("--gene-filter-per-cluster 0"), std::string::npos) << off.off_reason;
    EXPECT_NE(off.off_reason.find("--gene-filter-top-n 0"), std::string::npos) << off.off_reason;
    // A gene map has precedence.
    o = {};
    o.per_cluster = 100;
    o.top_n = 2000;
    const GeneFilterResult m = filter_of(data, 2.0, o, /*has_gene_map=*/true);
    EXPECT_FALSE(m.any_enabled());
    EXPECT_NE(m.off_reason.find("--gene-map"), std::string::npos);
}

// ---------------------------------------------------------------------------
// Pieces of the per-cluster rule
// ---------------------------------------------------------------------------

TEST(GeneFilterPieces, DepthCapIsClipped) {
    using baysor::detail::gene_filter_depth_cap;
    EXPECT_DOUBLE_EQ(gene_filter_depth_cap(100.0, 50.0), 0.5);
    EXPECT_DOUBLE_EQ(gene_filter_depth_cap(40.0, 50.0), 0.10);   // 1 - 50/40 < 0
    EXPECT_DOUBLE_EQ(gene_filter_depth_cap(1000.0, 50.0), 0.70);
    EXPECT_DOUBLE_EQ(gene_filter_depth_cap(0.0, 50.0), 0.10);    // unknown depth
}

TEST(GeneFilterPieces, DepthFromPriorUnitsOrDensity) {
    // 400 molecules on a 10 x 10 square: density 4 per unit area.
    const double dens = 400.0 / 100.0 * 3.14159265358979323846 * 2.0 * 2.0;
    auto st = baysor::detail::gene_filter_depth(400, 100.0, /*prior_units=*/0, 2.0);
    EXPECT_EQ(st.source, "density");
    EXPECT_DOUBLE_EQ(st.molecules_per_cell, dens);

    // A prior with 8 units: 50 molecules per unit.
    st = baysor::detail::gene_filter_depth(400, 100.0, 8, 2.0);
    EXPECT_EQ(st.source, "prior");
    EXPECT_EQ(st.prior_units, 8);
    EXPECT_DOUBLE_EQ(st.molecules_per_cell, 50.0);
    st = baysor::detail::gene_filter_depth(400, 100.0, 10, 2.0);
    EXPECT_DOUBLE_EQ(st.molecules_per_cell, 40.0);
    // Units below 25 % of the density depth (nuclei) are ignored.
    st = baysor::detail::gene_filter_depth(400, 100.0, 200, 2.0);
    EXPECT_EQ(st.source, "density (prior units too small)");
    EXPECT_DOUBLE_EQ(st.molecules_per_cell, dens);
}

TEST(GeneFilterPieces, PerClusterRanksBreakTiesByCountThenGeneOrder) {
    // 4 genes x 2 clusters, gene-major counts; pi = (0.5, 0.5).
    const std::vector<double> counts = {
        10, 0,    // g0: all in k0, e = 2
        20, 0,    // g1: all in k0, e = 2, more molecules -> before g0
        5, 5,     // g2: e = 1 in both
        4, 6,     // g3: 4 < support in k0; e(k1) = 1.2
    };
    const std::vector<double> n = {10, 20, 10, 10};
    const std::vector<double> pi = {0.5, 0.5};
    const std::vector<char> elig = {1, 1, 1, 1};
    const auto best = baysor::detail::per_cluster_best_rank(counts, 2, n, pi, elig, 5);
    // k0: g1 (e 2, O 20), g0 (e 2, O 10), g2 (e 1); k1: g3 (1.2), g2 (1).
    EXPECT_EQ(best, (std::vector<double>{2, 1, 2, 1}));
    // Ineligible genes and genes without support get no rank.
    const auto best2 = baysor::detail::per_cluster_best_rank(counts, 2, n, pi, {1, 0, 1, 1}, 7);
    EXPECT_EQ(best2[0], 1.0);
    EXPECT_EQ(best2[1], kInf);
    EXPECT_EQ(best2[2], kInf);
    EXPECT_EQ(best2[3], kInf);
}

TEST(GeneFilterPieces, CapUnhidesInOrderUntilTheCapHolds) {
    std::vector<char> keep = {1, 0, 0, 0};
    const std::vector<double> n = {50, 20, 20, 10};
    // total 110 (10 molecules of floor genes): hidden 60 > 0.3 * 110 = 33.
    const int un = baysor::detail::cap_keep(keep, {2, 1, 3, 0}, n, 110.0, 0.3);
    EXPECT_EQ(un, 2);  // g2 (hidden 40), then g1 (hidden 20 <= 33)
    EXPECT_EQ(keep, (std::vector<char>{1, 1, 1, 0}));
    // Not bound: nothing changes.
    std::vector<char> keep2 = {1, 1, 0, 0};
    EXPECT_EQ(baysor::detail::cap_keep(keep2, {2, 3}, n, 110.0, 0.5), 0);
    EXPECT_EQ(keep2, (std::vector<char>{1, 1, 0, 0}));
}

TEST(GeneFilterPieces, KMeansSeparatesBlobsAndIsDeterministic) {
    std::mt19937 rng(3);
    std::normal_distribution<double> noise(0.0, 0.05);
    std::vector<double> pts;
    const int n = 600, d = 2;
    for (int i = 0; i < n; ++i) {
        const int b = i % 3;
        pts.push_back(b + noise(rng));
        pts.push_back((b == 1 ? 2.0 : 0.0) + noise(rng));
    }
    const auto c1 = baysor::detail::kmeans_lloyd(pts, n, d, 3, 3, 11);
    const auto c2 = baysor::detail::kmeans_lloyd(pts, n, d, 3, 3, 11);
    ASSERT_EQ(c1.size(), 6u);
    EXPECT_EQ(c1, c2);
    std::set<std::pair<long, long>> centres;
    for (int c = 0; c < 3; ++c)
        centres.emplace(std::lround(c1[static_cast<size_t>(c) * 2]), std::lround(c1[static_cast<size_t>(c) * 2 + 1]));
    EXPECT_EQ(centres, (std::set<std::pair<long, long>>{{0, 0}, {1, 2}, {2, 0}}));
}

TEST(GeneFilterPieces, FirstPassClustersFollowTheDomains) {
    const MoleculeData data = two_domain_data();
    std::vector<int> labels;
    baysor::detail::first_pass_clusters(
        filter_input(data), 0,
        [&](const baysor::GeneFilterBlock&, const std::vector<int>& block) { labels = block; },
        30, 30, 40000, 4);
    ASSERT_EQ(labels.size(), data.gene.size());
    // Clusters are almost pure in the domain (left / right), apart from the border.
    std::vector<std::array<int, 2>> by_cluster(4, {0, 0});
    for (size_t i = 0; i < labels.size(); ++i) {
        ASSERT_GE(labels[i], 0);
        ASSERT_LT(labels[i], 4);
        ++by_cluster[static_cast<size_t>(labels[i])][data.x[i] < 30.0 ? 0 : 1];
    }
    int mixed = 0, total = 0;
    for (const auto& c : by_cluster) {
        mixed += std::min(c[0], c[1]);
        total += c[0] + c[1];
    }
    EXPECT_LT(mixed, total / 10);
}

// ---------------------------------------------------------------------------
// The filter end to end
// ---------------------------------------------------------------------------

TEST(GeneFilterPerCluster, KeepsMarkersHidesTheFloorAndExplainsEveryGene) {
    // 200 uniform genes: more than 30 clusters x 6 ranks can keep.
    const MoleculeData data = two_domain_data(7, 16000, 200);
    GeneFilterOptions o;
    o.per_cluster = 6;
    o.cell_target = 1.0;  // cap 70 %: not bound here
    const GeneFilterResult r = filter_of(data, 2.0, o);
    ASSERT_TRUE(r.per_cluster_filter.enabled);
    EXPECT_EQ(r.per_cluster, 6);
    EXPECT_FALSE(r.top_n_filter.enabled);
    ASSERT_EQ(static_cast<int>(r.keep.size()), data.n_genes());
    EXPECT_GE(r.n_floor, 3);
    for (const char* name : {"R3", "R5", "R9"}) {
        const int g = gene_id(data, name);
        ASSERT_GE(g, 0) << name;
        EXPECT_FALSE(r.keep[static_cast<size_t>(g)]) << name;
        EXPECT_EQ(r.reason[static_cast<size_t>(g)], "floor");
        EXPECT_TRUE(std::isnan(r.per_cluster_filter.score[static_cast<size_t>(g)]));
    }
    for (int m = 0; m < 6; ++m) {
        for (const char* side : {"A", "B"}) {
            const int g = gene_id(data, side + std::to_string(m));
            ASSERT_GE(g, 0);
            EXPECT_TRUE(r.keep[static_cast<size_t>(g)]) << side << m;
            EXPECT_EQ(r.reason[static_cast<size_t>(g)], "top-per-cluster");
        }
    }
    int hidden_uniform = 0;
    std::int64_t hidden = 0;
    for (int g = 0; g < data.n_genes(); ++g) {
        const auto gi = static_cast<size_t>(g);
        if (data.gene_names[gi][0] == 'U' && !r.keep[gi]) ++hidden_uniform;
        if (!r.keep[gi]) hidden += r.n_molecules[gi];
        if (r.reason[gi] == "top-per-cluster") EXPECT_LE(r.per_cluster_filter.score[gi], 6.0);
        if (r.reason[gi] == "not-top-per-cluster") EXPECT_GT(r.per_cluster_filter.score[gi], 6.0);
    }
    EXPECT_GT(hidden_uniform, 0);
    EXPECT_EQ(r.hidden_molecules, hidden);
    EXPECT_FALSE(r.cap_bound);
    EXPECT_EQ(r.unhidden_genes, 0);
    EXPECT_EQ(r.depth.source, "density");
}

TEST(GeneFilterPerCluster, TheDepthCapUnhidesTheBestRankedSurvivors) {
    const MoleculeData data = two_domain_data();
    GeneFilterOptions o;
    o.per_cluster = 1;
    o.cell_target = 1e9;  // cap 10 %
    const GeneFilterResult r = filter_of(data, 2.0, o);
    EXPECT_DOUBLE_EQ(r.cap, 0.10);
    EXPECT_TRUE(r.cap_bound);
    EXPECT_GT(r.uncapped_hidden_fraction, 0.10);
    EXPECT_GT(r.unhidden_genes, 0);
    EXPECT_LE(r.hidden_fraction(), 0.10 + 1e-12);
    // Every un-hidden gene ranks no worse than every survivor still hidden.
    double worst_unhidden = 0.0, best_hidden = kInf;
    for (size_t g = 0; g < r.keep.size(); ++g) {
        if (r.reason[g] == "cap") worst_unhidden = std::max(worst_unhidden, r.per_cluster_filter.score[g]);
        if (r.reason[g] == "not-top-per-cluster")
            best_hidden = std::min(best_hidden, r.per_cluster_filter.score[g]);
    }
    EXPECT_LE(worst_unhidden, best_hidden);
    // The floor stays hidden.
    EXPECT_FALSE(r.keep[static_cast<size_t>(gene_id(data, "R9"))]);
}

TEST(GeneFilterPerCluster, ResultsDoNotDependOnThreadCount) {
    const MoleculeData data = two_domain_data(11, 9000);
    GeneFilterOptions o;
    o.per_cluster = 4;
    GeneFilterResult ref;
    {
        PoolSizeGuard pool(1);
        ref = filter_of(data, 2.0, o);
    }
    for (int threads : {3, 8}) {
        PoolSizeGuard pool(threads);
        const GeneFilterResult r = filter_of(data, 2.0, o);
        SCOPED_TRACE(threads);
        EXPECT_EQ(r.keep, ref.keep);
        EXPECT_EQ(r.reason, ref.reason);
        EXPECT_EQ(r.per_cluster_filter.score.size(), ref.per_cluster_filter.score.size());
        for (size_t g = 0; g < r.per_cluster_filter.score.size(); ++g)
            if (!std::isnan(ref.per_cluster_filter.score[g]))
                EXPECT_EQ(r.per_cluster_filter.score[g], ref.per_cluster_filter.score[g]) << g;
    }
}

// On quantized coordinates many molecules are equally far from a query. Which
// of them a k-d tree returns depends on its points, so on the chunk cut: the
// filter takes the first in input order.
TEST(GeneFilterPerCluster, TiedNeighboursDoNotDependOnTheBlocks) {
    MoleculeData data = two_domain_data(3, 6000);
    for (size_t i = 0; i < data.x.size(); ++i) {
        data.x[i] = std::round(data.x[i]);
        data.y[i] = std::round(data.y[i]);
    }
    const baysor::GeneFilterInput whole = filter_input(data);

    // The same section in two blocks, each with a halo of 10 around its half:
    // wider than any molecule's 30th neighbour here. Rows stay in input order.
    baysor::GeneFilterInput cut = filter_input(data);
    cut.n_blocks = 2;
    cut.load_block = [x = data.x, y = data.y, genes = data.gene](int b) {
        baysor::GeneFilterBlock block;
        for (size_t i = 0; i < x.size(); ++i) {
            const bool core = b == 0 ? x[i] < 30.0 : x[i] >= 30.0;
            const bool halo = b == 0 ? x[i] < 40.0 : x[i] >= 20.0;
            if (!halo) continue;
            block.x.push_back(x[i]);
            block.y.push_back(y[i]);
            block.genes.push_back(genes[i]);
            block.core.push_back(core ? 1 : 0);
            block.rank.push_back(static_cast<std::int64_t>(i));
        }
        return block;
    };

    auto labels_of = [&](const baysor::GeneFilterInput& input) {
        std::vector<int> labels(data.x.size(), -2);
        baysor::detail::first_pass_clusters(
            input, /*seed=*/0,
            [&](const baysor::GeneFilterBlock& block, const std::vector<int>& of_block) {
                for (size_t i = 0; i < of_block.size(); ++i) {
                    if (of_block[i] < 0) continue;
                    const std::int64_t row =
                        block.rank.empty() ? static_cast<std::int64_t>(i) : block.rank[i];
                    labels[static_cast<size_t>(row)] = of_block[i];
                }
            });
        return labels;
    };
    EXPECT_EQ(labels_of(cut), labels_of(whole));
}

TEST(GeneFilterTopN, KeepsTheMostAbundantFloorSurvivors) {
    MoleculeData data;
    std::vector<std::string> genes;
    // A: 30, B: 20, C: 20, D: 12, E: 9 molecules
    for (auto [name, count] : std::vector<std::pair<std::string, int>>{
             {"A", 30}, {"B", 20}, {"C", 20}, {"D", 12}, {"E", 9}}) {
        for (int c = 0; c < count; ++c) genes.push_back(name);
    }
    for (size_t i = 0; i < genes.size(); ++i) {
        data.x.push_back(static_cast<double>(i));
        data.y.push_back(0.0);
    }
    set_genes(data, genes);
    GeneFilterOptions o;
    o.per_cluster = 0;
    o.top_n = 2;
    const GeneFilterResult r = filter_of(data, 1.0, o);
    ASSERT_TRUE(r.top_n_filter.enabled);
    EXPECT_FALSE(r.per_cluster_filter.enabled);
    // Tie B/C at 20: gene order keeps B.
    EXPECT_EQ(r.keep, (std::vector<char>{1, 1, 0, 0, 0}));
    EXPECT_EQ(r.reason, (std::vector<std::string>{"top-n", "top-n", "below-top-n", "below-top-n", "floor"}));
    EXPECT_EQ(r.top_n_filter.score[0], 1.0);
    EXPECT_EQ(r.top_n_filter.score[2], 3.0);
    EXPECT_TRUE(std::isnan(r.top_n_filter.score[4]));
    EXPECT_EQ(r.hidden_molecules, 41);
    o.top_n = 100;  // more than the survivors: only the floor is hidden
    const GeneFilterResult all = filter_of(data, 1.0, o);
    EXPECT_EQ(all.keep, (std::vector<char>{1, 1, 1, 1, 0}));
}

// ---------------------------------------------------------------------------
// Both filters together
// ---------------------------------------------------------------------------

TEST(GeneFilterCombination, KeepsTheIntersectionAndUnionsTheHiddenGenes) {
    // 200 uniform genes: more than 30 clusters x 6 ranks can keep, and more
    // genes than the 50 most abundant ones.
    const MoleculeData data = two_domain_data(7, 16000, 200);
    GeneFilterOptions o;
    o.per_cluster = 6;
    o.cell_target = 1.0;  // cap 70 %: not bound here
    o.top_n = 50;
    const GeneFilterResult r = filter_of(data, 2.0, o);
    ASSERT_TRUE(r.per_cluster_filter.enabled);
    ASSERT_TRUE(r.top_n_filter.enabled);
    ASSERT_EQ(r.per_cluster, 6);
    ASSERT_EQ(r.top_n, 50);
    int kept_pc = 0, kept_tn = 0, kept_both = 0, hidden_pc = 0, hidden_tn = 0, hidden_union = 0;
    int pc_only = 0, tn_only = 0, both_hidden = 0;
    std::int64_t hidden_mols_pc = 0, hidden_mols_tn = 0, hidden_mols_union = 0;
    for (int g = 0; g < data.n_genes(); ++g) {
        const auto gi = static_cast<size_t>(g);
        const bool pc = r.per_cluster_filter.keep[gi] != 0;
        const bool tn = r.top_n_filter.keep[gi] != 0;
        const bool both = r.keep[gi] != 0;
        // The combination is the intersection of the two kept sets.
        EXPECT_EQ(both, pc && tn) << data.gene_names[gi];
        kept_pc += pc;
        kept_tn += tn;
        kept_both += both;
        hidden_pc += !pc;
        hidden_tn += !tn;
        hidden_union += !both;
        if (pc && !tn) ++pc_only;
        if (!pc && tn) ++tn_only;
        if (!pc && !tn) ++both_hidden;
        if (!pc) hidden_mols_pc += r.n_molecules[gi];
        if (!tn) hidden_mols_tn += r.n_molecules[gi];
        if (!both) hidden_mols_union += r.n_molecules[gi];
        // Every gene gets a reason from the enabled filters.
        EXPECT_FALSE(r.reason[gi].empty()) << data.gene_names[gi];
    }
    // The hidden set is the union of the filters' hidden sets, not one of them.
    EXPECT_EQ(hidden_union, hidden_pc + hidden_tn - both_hidden);
    EXPECT_EQ(data.n_genes() - r.n_kept, hidden_union);
    EXPECT_EQ(r.n_kept, kept_both);
    EXPECT_EQ(r.per_cluster_filter.n_kept, kept_pc);
    EXPECT_EQ(r.per_cluster_filter.n_hidden_genes, hidden_pc);
    EXPECT_EQ(r.per_cluster_filter.hidden_molecules, hidden_mols_pc);
    EXPECT_EQ(r.top_n_filter.n_kept, kept_tn);
    EXPECT_EQ(r.top_n_filter.n_hidden_genes, hidden_tn);
    EXPECT_EQ(r.top_n_filter.hidden_molecules, hidden_mols_tn);
    EXPECT_EQ(r.hidden_molecules, hidden_mols_union);
    EXPECT_GT(pc_only, 0);  // the filters disagree, so this is a real combination
    EXPECT_GT(tn_only, 0);
    EXPECT_GT(kept_both, 0);

    // The reason names both filters' reasons (kept or hidden), so a gene kept
    // by one filter and hidden by the other says which did what.
    for (int g = 0; g < data.n_genes(); ++g) {
        const auto gi = static_cast<size_t>(g);
        const bool pc = r.per_cluster_filter.keep[gi] != 0;
        const bool tn = r.top_n_filter.keep[gi] != 0;
        if (pc && !tn) EXPECT_EQ(r.reason[gi], "top-per-cluster; below-top-n") << data.gene_names[gi];
        if (!pc && tn) EXPECT_EQ(r.reason[gi], "not-top-per-cluster; top-n") << data.gene_names[gi];
        if (pc && tn) EXPECT_EQ(r.reason[gi], "top-per-cluster; top-n") << data.gene_names[gi];
    }
    // The floor is hidden by both filters and reported once.
    for (const char* name : {"R3", "R5", "R9"}) {
        const int g = gene_id(data, name);
        ASSERT_GE(g, 0);
        EXPECT_FALSE(r.keep[static_cast<size_t>(g)]) << name;
        EXPECT_EQ(r.reason[static_cast<size_t>(g)], "floor") << name;
    }
    EXPECT_GE(r.n_floor, 3);
    EXPECT_LT(r.n_floor, hidden_union);
}

TEST(GeneFilterCombination, FloorGenesAreHiddenWheneverAnyFilterIsOn) {
    const MoleculeData data = two_domain_data();
    GeneFilterOptions o;
    o.per_cluster = 0;
    o.top_n = 1000;  // keeps every floor survivor
    const GeneFilterResult r = filter_of(data, 2.0, o);
    ASSERT_TRUE(r.top_n_filter.enabled);
    EXPECT_FALSE(r.per_cluster_filter.enabled);
    for (const char* name : {"R3", "R5", "R9"}) {
        const int g = gene_id(data, name);
        ASSERT_GE(g, 0);
        EXPECT_FALSE(r.keep[static_cast<size_t>(g)]) << name;
        EXPECT_EQ(r.reason[static_cast<size_t>(g)], "floor") << name;
        EXPECT_FALSE(r.top_n_filter.keep[static_cast<size_t>(g)]) << name;
    }
    // Without a floor the same filter keeps every gene.
    o.min_molecules = 0;
    const GeneFilterResult all = filter_of(data, 2.0, o);
    EXPECT_TRUE(all.any_enabled());
    EXPECT_EQ(all.n_floor, 0);
    EXPECT_EQ(all.n_kept, data.n_genes());
    EXPECT_EQ(all.hidden_molecules, 0);
}

// The filter's view is exactly the view of an NA-only gene map hiding the
// same genes, so a run with the filter equals a run with its map.
TEST(GeneFilterView, MatchesAnEquivalentNaGeneMap) {
    TempDir dir("gene_filter");
    MoleculeData data = two_domain_data();
    GeneFilterOptions o;
    o.per_cluster = 3;
    const GeneFilterResult r = filter_of(data, 2.0, o);
    ASSERT_LT(r.n_kept, data.n_genes());

    std::string map_text = "gene\tmetagene\n";
    for (int g = 0; g < data.n_genes(); ++g) {
        const auto& name = data.gene_names[static_cast<size_t>(g)];
        map_text += name + "\t" + (r.keep[static_cast<size_t>(g)] ? name : std::string("NA")) + "\n";
    }
    MoleculeData via_map = data;
    baysor::apply_gene_map(via_map, baysor::load_gene_map(dir.write("map.tsv", map_text)));
    apply_filter(data, r);
    EXPECT_TRUE(data.has_gene_map());
    EXPECT_EQ(data.model_gene, via_map.model_gene);
    EXPECT_EQ(data.model_gene_names, via_map.model_gene_names);
    EXPECT_EQ(data.n_model_genes(), r.n_kept);

    // The table lists every gene in gene order.
    const std::string tsv = dir.file("gene_filter.tsv");
    baysor::write_gene_filter_tsv(tsv, {{1, &data.gene_names, &r}}, /*section_column=*/false);
    std::ifstream f(tsv);
    std::string line;
    std::getline(f, line);
    EXPECT_EQ(line,
              "gene\tper_cluster\tper_cluster_score\ttop_n\ttop_n_score\tstatus\treason\tn_molecules");
    int rows = 0, na_rows = 0;
    while (std::getline(f, line)) {
        std::istringstream ss(line);
        std::string gene, per_cluster, per_cluster_score, top_n, top_n_score, status;
        std::getline(ss, gene, '\t');
        std::getline(ss, per_cluster, '\t');
        std::getline(ss, per_cluster_score, '\t');
        std::getline(ss, top_n, '\t');
        std::getline(ss, top_n_score, '\t');
        std::getline(ss, status, '\t');
        EXPECT_EQ(gene, data.gene_names[static_cast<size_t>(rows)]);
        EXPECT_EQ(per_cluster, r.per_cluster_filter.keep[static_cast<size_t>(rows)] ? "kept" : "hidden");
        EXPECT_EQ(top_n, "off");  // the top-n filter is off here
        EXPECT_EQ(top_n_score, "NA");
        EXPECT_EQ(status, r.keep[static_cast<size_t>(rows)] ? "kept" : "NA");
        na_rows += status == "NA";
        ++rows;
    }
    EXPECT_EQ(rows, data.n_genes());
    EXPECT_EQ(na_rows, data.n_genes() - r.n_kept);
}

TEST(GeneFilterView, NothingHiddenLeavesTheOriginalView) {
    MoleculeData data = two_domain_data();
    GeneFilterOptions o;
    o.per_cluster = 0;
    o.min_molecules = 0;
    o.top_n = 1000;
    const GeneFilterResult r = filter_of(data, 2.0, o);
    EXPECT_EQ(r.n_kept, data.n_genes());
    apply_filter(data, r);
    EXPECT_FALSE(data.has_gene_map());
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#if !defined(_WIN32) && defined(BAYSOR_CLI_PATH)
TEST(GeneFilterCli, RunWritesTheTableAndRunInfo) {
    TempDir dir("gene_filter_cli");
    const MoleculeData data = two_domain_data(5, 3000);
    std::string csv = "x,y,gene\n";
    for (int i = 0; i < data.n_molecules(); ++i) {
        csv += std::to_string(data.x[static_cast<size_t>(i)]) + "," + std::to_string(data.y[static_cast<size_t>(i)]) +
               "," + data.gene_names[static_cast<size_t>(data.gene[static_cast<size_t>(i)] - 1)] + "\n";
    }
    const std::string in = dir.write("mols.csv", csv);
    const std::string out = dir.file("out");
    auto r = baysor_test::cli::run_cli(dir, "run '" + in + "' -m 10 -s 2 --iters 3 "
                                            "--gene-filter-per-cluster 0 --gene-filter-top-n 5 -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.err << r.out;
    const std::string table = baysor_test::read_text_file(out + "/gene_filter.tsv");
    EXPECT_NE(table.find(
                  "gene\tper_cluster\tper_cluster_score\ttop_n\ttop_n_score\tstatus\treason\tn_molecules"),
              std::string::npos);
    EXPECT_NE(table.find("\tfloor\t"), std::string::npos);
    const std::string info = baysor_test::read_text_file(out + "/run_info.json");
    EXPECT_NE(info.find("\"gene_filter\""), std::string::npos) << info;
    EXPECT_NE(info.find("\"per_cluster_requested\": \"0\""), std::string::npos) << info;
    EXPECT_NE(info.find("\"top_n_requested\": 5"), std::string::npos) << info;
    EXPECT_NE(info.find("\"applied\": true"), std::string::npos) << info;
    EXPECT_NE(info.find("\"kept_genes\": 5"), std::string::npos) << info;
    const std::string log = baysor_test::read_text_file(out + "/segmentation_log.log");
    EXPECT_NE(log.find("Gene filter top-n (5): 5 of"), std::string::npos) << log;

    // auto on a 45-gene panel: off, no table.
    const std::string out2 = dir.file("out2");
    r = baysor_test::cli::run_cli(dir, "run '" + in + "' -m 10 -s 2 --iters 3 -o '" + out2 + "'");
    ASSERT_EQ(r.exit_code, 0) << r.err;
    EXPECT_FALSE(std::filesystem::exists(out2 + "/gene_filter.tsv"));
    const std::string log2 = baysor_test::read_text_file(out2 + "/segmentation_log.log");
    EXPECT_NE(log2.find("Gene filter: off (auto: the panel has"), std::string::npos) << log2;

    // A gene map turns both filters off.
    const std::string map = dir.write("map.tsv", "gene\tmetagene\nU100\tNA\n");
    const std::string out3 = dir.file("out3");
    r = baysor_test::cli::run_cli(dir, "run '" + in + "' -m 10 -s 2 --iters 3 "
                                       "--gene-filter-per-cluster 100 --gene-filter-top-n 2000 "
                                       "--gene-map '" + map + "' -o '" + out3 + "'");
    ASSERT_EQ(r.exit_code, 0) << r.err;
    EXPECT_FALSE(std::filesystem::exists(out3 + "/gene_filter.tsv"));
    const std::string log3 = baysor_test::read_text_file(out3 + "/segmentation_log.log");
    EXPECT_NE(log3.find("Gene filter: off (--gene-map is given)"), std::string::npos) << log3;

    // Both filters together: the table has both columns, the log the combination.
    const std::string out4 = dir.file("out4");
    r = baysor_test::cli::run_cli(dir, "run '" + in + "' -m 10 -s 2 --iters 3 "
                                       "--gene-filter-per-cluster 100 --gene-filter-top-n 5 -o '" + out4 + "'");
    ASSERT_EQ(r.exit_code, 0) << r.err << r.out;
    const std::string table4 = baysor_test::read_text_file(out4 + "/gene_filter.tsv");
    EXPECT_EQ(table4.substr(0, table4.find('\n')),
              "gene\tper_cluster\tper_cluster_score\ttop_n\ttop_n_score\tstatus\treason\tn_molecules");
    EXPECT_NE(table4.find("\thidden\t"), std::string::npos) << table4;
    const std::string log4 = baysor_test::read_text_file(out4 + "/segmentation_log.log");
    EXPECT_NE(log4.find("Gene filter per-cluster (100):"), std::string::npos) << log4;
    EXPECT_NE(log4.find("Gene filter top-n (5):"), std::string::npos) << log4;
    EXPECT_NE(log4.find("Gene filter combined (per-cluster 100, top-n 5):"), std::string::npos) << log4;
    EXPECT_NE(log4.find("per-cluster hid"), std::string::npos) << log4;

    // Bad values are rejected.
    r = baysor_test::cli::run_cli(dir, "run '" + in + "' -m 10 -s 2 --gene-filter-per-cluster coexp -o '" + out + "'");
    EXPECT_NE(r.exit_code, 0);
    r = baysor_test::cli::run_cli(dir, "run '" + in + "' -m 10 -s 2 --gene-filter-per-cluster=-5 -o '" + out + "'");
    EXPECT_NE(r.exit_code, 0);
    r = baysor_test::cli::run_cli(dir, "run '" + in + "' -m 10 -s 2 --gene-filter-top-n=-1 -o '" + out + "'");
    EXPECT_NE(r.exit_code, 0);
}

// The filter of a cut section reads its chunks: the table, the kept genes and
// the genes hidden per section are those of the one-chunk run.
TEST(GeneFilterCli, CutSectionsGiveTheOneChunkTable) {
    TempDir dir("gene_filter_cut");
    const std::string input = baysor_test::write_typed_sections(dir, "molecules.csv");
    for (const std::string filter : {"--gene-filter-top-n 6", "--gene-filter-per-cluster 2"}) {
        SCOPED_TRACE(filter);
        std::array<std::string, 2> tables;
        for (const bool cut : {false, true}) {
            const std::string out = dir.file((cut ? "cut" : "whole") + filter.substr(14, 3));
            const auto r = baysor_test::cli::run_cli(
                dir, "run '" + input + "' " + filter + " -m 10 -s 5 --iters 5 -t 1 -c '" +
                         baysor_test::typed_sections_config(dir, cut) + "' -o '" + out + "'");
            ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
            tables[cut] = baysor_test::read_text_file(out + "/gene_filter.tsv");
        }
        EXPECT_EQ(tables[0], tables[1]);
        EXPECT_EQ(tables[0].rfind("section\tgene\t", 0), 0u) << tables[0];
        EXPECT_NE(tables[0].find("\n1\t"), std::string::npos) << tables[0];
        EXPECT_NE(tables[0].find("\n2\t"), std::string::npos) << tables[0];
        EXPECT_NE(tables[0].find("\tNA\t"), std::string::npos) << tables[0];
    }
}

// A run with the filter is the run with the NA-only gene map of its hidden
// genes, on a cut section.
TEST(GeneFilterCli, TheFilterSegmentsLikeTheGeneMapOfItsHiddenGenes) {
    TempDir dir("gene_filter_vs_map");
    const std::string input = baysor_test::write_typed_sections(dir, "molecules.csv", 1);
    const std::string config = baysor_test::typed_sections_config(dir, /*cut=*/true);
    const std::string map = dir.write("map.tsv", "gene\tmetagene\nJ1\tNA\nJ2\tNA\n");
    const std::string filtered = dir.file("filtered"), mapped = dir.file("mapped");
    for (const auto& [extra, out] : {std::pair{std::string("--gene-filter-top-n 6"), filtered},
                                     std::pair{"--gene-map '" + map + "'", mapped}}) {
        const auto r = baysor_test::cli::run_cli(
            dir, "run '" + input + "' " + extra + " -m 10 -s 5 --iters 20 -t 1 --n-clusters 3 -c '" +
                     config + "' -o '" + out + "'");
        ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    }
    for (const char* column :
         {"cell", "cluster", "confidence", "assignment_confidence", "ncv_color"}) {
        EXPECT_EQ(baysor_test::csv_column(filtered + "/segmentation.csv", column),
                  baysor_test::csv_column(mapped + "/segmentation.csv", column))
            << column;
    }
}

// The depth of the per-cluster rule counts every label of the prior column,
// and the filter's options are part of the resume check.
TEST(GeneFilterCli, DepthCountsEveryPriorLabelAndResumeChecksTheFilter) {
    TempDir dir("gene_filter_resume");
    const std::string input = baysor_test::write_typed_sections(dir, "molecules.csv", 1);
    const std::vector<std::string> column = baysor_test::csv_column(input, "prior");
    const std::size_t n_labels = std::set<std::string>(column.begin(), column.end()).size();
    ASSERT_GT(n_labels, 64u);  // the lattice cells and the single-molecule labels
    const std::string out = dir.file("out");
    const std::string base = "run '" + input + "' :prior -m 10 -s 5 --iters 5 -t 1 -c '" +
                             baysor_test::typed_sections_config(dir, /*cut=*/true) +
                             "' --chunk-scratch '" + dir.file("scratch") + "' --keep-scratch -o '" +
                             out + "'";
    auto r = baysor_test::cli::run_cli(dir, base + " --gene-filter-per-cluster 2");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    const auto info = nlohmann::json::parse(baysor_test::read_text_file(out + "/run_info.json"));
    EXPECT_EQ(info["gene_filter"]["per_cluster"]["prior_units"], n_labels) << info["gene_filter"];

    r = baysor_test::cli::run_cli(dir, base + " --gene-filter-per-cluster 2 --resume");
    ASSERT_EQ(r.exit_code, 0) << r.out << r.err;
    r = baysor_test::cli::run_cli(dir, base + " --gene-filter-per-cluster 3 --resume");
    EXPECT_NE(r.exit_code, 0);
    EXPECT_NE((r.out + r.err).find("gene_filter_per_cluster"), std::string::npos) << r.out << r.err;
}
#endif
