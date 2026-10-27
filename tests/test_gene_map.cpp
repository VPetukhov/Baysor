// Tests for the experimental gene map (--gene-map): parsing, the reduced
// segmentation gene view, untouched original-gene outputs, and the NA
// semantics of the BMM (noise composition, cluster compatibility prior).

#include <gtest/gtest.h>

#include <arrow/buffer.h>
#include <arrow/io/api.h>
#include <arrow/util/compression.h>

#include "baysor/data_loading/data.h"
#include "baysor/data_loading/gene_map.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/models/bmm_data.h"
#include "baysor/utils/options.h"
#include "baysor/utils/sha256.h"

#include <Eigen/Dense>

#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "test_cov_helpers.h"

namespace {

using baysor::AdjList;
using baysor::BmmData;
using baysor::CategoricalSmoothed;
using baysor::MvNormal;
using baysor_test::CapturingSink;
using baysor_test::LoggerGuard;
using baysor_test::TempDir;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// `n_molecules` molecules of the genes in `genes`, one molecule per row.
std::string write_molecules_csv(const TempDir& dir, const std::vector<std::string>& genes) {
    std::string csv = "x,y,gene\n";
    for (std::size_t i = 0; i < genes.size(); ++i) {
        csv += std::to_string(i) + ".0," + std::to_string(i % 3) + ".0," + genes[i] + "\n";
    }
    return dir.write("molecules.csv", csv);
}

/// gzip `text` into `name` inside `dir` with Arrow's codec (no shell).
std::string write_gzip(const TempDir& dir, const std::string& name, const std::string& text) {
    auto codec = arrow::util::Codec::Create(arrow::Compression::GZIP).ValueOrDie();
    auto sink = arrow::io::FileOutputStream::Open(dir.file(name)).ValueOrDie();
    auto out = arrow::io::CompressedOutputStream::Make(codec.get(), sink).ValueOrDie();
    EXPECT_TRUE(out->Write(text.data(), static_cast<std::int64_t>(text.size())).ok());
    EXPECT_TRUE(out->Close().ok());
    EXPECT_TRUE(sink->Close().ok());
    return dir.file(name);
}

baysor::GeneMap map_from_text(const TempDir& dir, const std::string& name,
                              const std::string& text) {
    return baysor::load_gene_map(dir.write(name, text));
}

// ---------------------------------------------------------------------------
// SHA-256 (provenance of the map file)
// ---------------------------------------------------------------------------

TEST(GeneMapSha256, KnownVectors) {
    EXPECT_EQ(baysor::sha256_hex(""),
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(baysor::sha256_hex("abc"),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(baysor::sha256_hex(std::string(1000, 'a')),
              "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
}

TEST(GeneMapSha256, FileHashMatchesContentHash) {
    TempDir dir("gene_map");
    const std::string path = dir.write("map.tsv", "gene\tmetagene\nA\tM1\n");
    EXPECT_EQ(baysor::sha256_file(path),
              baysor::sha256_hex("gene\tmetagene\nA\tM1\n"));
    EXPECT_EQ(baysor::sha256_file(dir.file("does_not_exist")), "");
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

TEST(GeneMapParse, TsvWithNaEmptyAndNamedMetagenes) {
    TempDir dir("gene_map");
    auto map = map_from_text(dir, "map.tsv",
                             "gene\tmetagene\n"
                             "A\tM1\n"
                             "B\tNA\n"
                             "C\t\n"
                             "D\tM1\n");
    ASSERT_EQ(map.size(), 4u);
    EXPECT_EQ(map.rows[0].gene, "A");
    EXPECT_EQ(map.rows[0].metagene, "M1");
    EXPECT_EQ(map.rows[1].metagene, "");
    EXPECT_EQ(map.rows[2].metagene, "");
    EXPECT_EQ(map.rows[3].metagene, "M1");
    EXPECT_EQ(map.sha256.size(), 64u);
    EXPECT_EQ(map.sha256, baysor::sha256_file(dir.file("map.tsv")));
    EXPECT_TRUE(baysor::GeneMap::is_missing("NA"));
    EXPECT_TRUE(baysor::GeneMap::is_missing(" na "));
    EXPECT_TRUE(baysor::GeneMap::is_missing(""));
    EXPECT_FALSE(baysor::GeneMap::is_missing("M1"));
}

TEST(GeneMapParse, ExtraColumnsAnyOrderQuotedCsvAndCrLf) {
    TempDir dir("gene_map");
    // metagene comes first, an extra column follows, one name is quoted.
    auto map = map_from_text(dir, "map.csv",
                             "metagene,note,gene\r\n"
                             "\"M,1\",x,\"A\"\r\n"
                             "M2,y,B\r\n");
    ASSERT_EQ(map.size(), 2u);
    EXPECT_EQ(map.rows[0].gene, "A");
    EXPECT_EQ(map.rows[0].metagene, "M,1");
    EXPECT_EQ(map.rows[1].gene, "B");
    EXPECT_EQ(map.rows[1].metagene, "M2");
}

TEST(GeneMapParse, DelimiterSniffedFromHeaderForUnknownExtension) {
    TempDir dir("gene_map");
    auto map = map_from_text(dir, "map.txt", "gene,metagene\nA,M\n");
    ASSERT_EQ(map.size(), 1u);
    EXPECT_EQ(map.rows[0].metagene, "M");
    auto tsv = map_from_text(dir, "map2.txt", "gene\tmetagene\nA\tM\n");
    ASSERT_EQ(tsv.size(), 1u);
    EXPECT_EQ(tsv.rows[0].metagene, "M");
}

TEST(GeneMapParse, GzippedTsv) {
    TempDir dir("gene_map");
    const auto path = write_gzip(dir, "map.tsv.gz", "gene\tmetagene\nA\tM1\nB\tNA\n");
    auto map = baysor::load_gene_map(path);
    ASSERT_EQ(map.size(), 2u);
    EXPECT_EQ(map.rows[0].gene, "A");
    EXPECT_EQ(map.rows[1].metagene, "");
}

TEST(GeneMapParse, DuplicateGeneIsAnError) {
    TempDir dir("gene_map");
    const auto path = dir.write("dup.tsv", "gene\tmetagene\nA\tM1\nA\tM2\n");
    EXPECT_THROW_MSG(baysor::load_gene_map(path), std::runtime_error, "duplicate gene 'A'");
}

TEST(GeneMapParse, DuplicateGeneIsCaseInsensitive) {
    TempDir dir("gene_map");
    const auto path = dir.write("dup.tsv", "gene\tmetagene\nA\tM1\na\tM2\n");
    EXPECT_THROW_MSG(baysor::load_gene_map(path), std::runtime_error, "duplicate gene 'a'");
}

TEST(GeneMapParse, MissingColumnsIsAnError) {
    TempDir dir("gene_map");
    const auto path = dir.write("bad.tsv", "gene\tlabel\nA\tM1\n");
    EXPECT_THROW_MSG(baysor::load_gene_map(path), std::runtime_error, "'metagene'");
}

TEST(GeneMapParse, EmptyFileAndEmptyGeneAreErrors) {
    TempDir dir("gene_map");
    const auto empty = dir.write("empty.tsv", "");
    EXPECT_THROW_MSG(baysor::load_gene_map(empty), std::runtime_error, "the file is empty");
    const auto no_gene = dir.write("no_gene.tsv", "gene\tmetagene\n\tM1\n");
    EXPECT_THROW_MSG(baysor::load_gene_map(no_gene), std::runtime_error, "empty gene name");
}

TEST(GeneMapParse, MissingFileIsAnError) {
    TempDir dir("gene_map");
    EXPECT_THROW_MSG(baysor::load_gene_map(dir.file("nope.tsv")), std::runtime_error,
                     "cannot open the gene map file");
}

// ---------------------------------------------------------------------------
// labels + apply: two gene views
// ---------------------------------------------------------------------------

TEST(GeneMapApply, MetagenesNaAndUnlistedGenes) {
    TempDir dir("gene_map");
    auto map = map_from_text(dir, "map.tsv",
                             "gene\tmetagene\nA\tM1\nB\tM1\nC\tNA\n");
    auto csv = write_molecules_csv(dir, {"A", "A", "B", "C", "C", "D"});

    baysor::MoleculeInputOptions opts;
    opts.gene_map = dir.file("map.tsv");
    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(csv, opts);
    const std::string log = sink->data();

    // Molecules never move and the original gene view is untouched.
    EXPECT_EQ(data.n_molecules(), 6);
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"A", "B", "C", "D"}));
    EXPECT_EQ(data.gene, (std::vector<int>{1, 1, 2, 3, 3, 4}));
    EXPECT_EQ(data.n_genes(), 4);

    // Reduced alphabet: "D" (unlisted, keeps its name) and "M1", sorted.
    EXPECT_TRUE(data.has_gene_map());
    EXPECT_EQ(data.model_gene_name_list(), (std::vector<std::string>{"D", "M1"}));
    EXPECT_EQ(data.n_model_genes(), 2);
    // A->M1(2), B->M1(2), C->NA(0), D->D(1)
    EXPECT_EQ(data.model_genes(), (std::vector<int>{2, 2, 2, 0, 0, 1}));

    EXPECT_EQ(data.gene_map.path, dir.file("map.tsv"));
    EXPECT_EQ(data.gene_map.sha256, baysor::sha256_file(dir.file("map.tsv")));
    EXPECT_EQ(data.gene_map.summary.n_map_rows, 3);
    EXPECT_EQ(data.gene_map.summary.n_original_genes, 4);
    EXPECT_EQ(data.gene_map.summary.n_model_labels, 2);
    EXPECT_EQ(data.gene_map.summary.n_na_genes, 1);
    EXPECT_EQ(data.gene_map.summary.n_unlisted_genes, 1);
    EXPECT_EQ(data.gene_map.summary.n_absent_map_genes, 0);
    EXPECT_EQ(data.gene_map.summary.n_na_molecules, 2);

    EXPECT_NE(log.find("1 genes hidden as NA"), std::string::npos) << log;
    EXPECT_NE(log.find("2/6 molecules hidden"), std::string::npos) << log;
}

TEST(GeneMapApply, IdentityMapKeepsTheGeneIDs) {
    TempDir dir("gene_map");
    map_from_text(dir, "map.tsv", "gene\tmetagene\nA\tA\nB\tB\nC\tC\nD\tD\n");
    auto csv = write_molecules_csv(dir, {"A", "B", "C", "D", "A"});

    baysor::MoleculeInputOptions opts;
    opts.gene_map = dir.file("map.tsv");
    auto data = baysor::load_molecules(csv, opts);

    EXPECT_EQ(data.model_gene_name_list(), data.gene_names);
    EXPECT_EQ(data.model_genes(), data.gene);
    EXPECT_EQ(data.n_model_genes(), data.n_genes());
    EXPECT_EQ(data.gene_map.summary.n_na_molecules, 0);
    EXPECT_EQ(data.gene_map.summary.n_na_genes, 0);
}

TEST(GeneMapApply, MapIsAppliedAfterTheGeneCountFilter) {
    TempDir dir("gene_map");
    // D has one molecule and is removed by --min-molecules-per-gene 2, so its
    // map row becomes an absent map gene; C (two molecules) is hidden.
    map_from_text(dir, "map.tsv", "gene\tmetagene\nA\tM1\nD\tM2\nC\tNA\n");
    auto csv = write_molecules_csv(dir, {"A", "A", "B", "C", "C", "D"});

    baysor::MoleculeInputOptions opts;
    opts.gene_map = dir.file("map.tsv");
    opts.min_molecules_per_gene = 2;
    auto data = baysor::load_molecules(csv, opts);

    // A (2 molecules) and C (2) survive; B (1) is filtered, so only A's map
    // row applies, D's row is an absent map gene and C stays hidden.
    EXPECT_EQ(data.gene_names, (std::vector<std::string>{"A", "C"}));
    EXPECT_EQ(data.n_molecules(), 4);
    EXPECT_EQ(data.gene_map.summary.n_absent_map_genes, 1);   // D
    EXPECT_EQ(data.gene_map.summary.n_na_genes, 1);           // C
    EXPECT_EQ(data.gene_map.summary.n_model_labels, 1);       // "M1"
    EXPECT_EQ(data.gene_map.summary.n_na_molecules, 2);
}

TEST(GeneMapApply, AllNaMapWarnsAndHidesEverything) {
    TempDir dir("gene_map");
    map_from_text(dir, "map.tsv", "gene\tmetagene\nA\tNA\nB\tNA\nC\tNA\nD\tNA\n");
    auto csv = write_molecules_csv(dir, {"A", "B", "C", "D"});

    baysor::MoleculeInputOptions opts;
    opts.gene_map = dir.file("map.tsv");
    auto sink = std::make_shared<CapturingSink>();
    LoggerGuard guard(sink);
    auto data = baysor::load_molecules(csv, opts);

    EXPECT_TRUE(data.has_gene_map());
    EXPECT_EQ(data.n_model_genes(), 0);
    EXPECT_EQ(data.model_genes(), (std::vector<int>{0, 0, 0, 0}));
    EXPECT_EQ(data.n_genes(), 4);   // outputs still see the original genes
    EXPECT_NE(sink->data().find("geometry-only segmentation"), std::string::npos)
        << sink->data();
}

TEST(GeneMapApply, WithoutAMapTheModelUsesTheOriginalGenes) {
    TempDir dir("gene_map");
    auto csv = write_molecules_csv(dir, {"A", "B", "C"});
    auto data = baysor::load_molecules(csv, baysor::MoleculeInputOptions{});
    EXPECT_FALSE(data.has_gene_map());
    EXPECT_TRUE(data.model_gene.empty());
    EXPECT_TRUE(data.model_gene_names.empty());
    EXPECT_EQ(data.model_genes(), data.gene);
    EXPECT_EQ(data.model_gene_name_list(), data.gene_names);
    EXPECT_EQ(data.n_model_genes(), data.n_genes());
    EXPECT_EQ(data.gene_map.sha256, "");
}

TEST(GeneMapApply, DatasetSummaryReportsTheReducedAlphabet) {
    TempDir dir("gene_map");
    map_from_text(dir, "map.tsv", "gene\tmetagene\nA\tM1\nB\tM1\nC\tNA\nD\tD\n");
    auto csv = write_molecules_csv(dir, {"A", "B", "C", "D"});

    baysor::MoleculeInputOptions opts;
    opts.gene_map = dir.file("map.tsv");
    const auto summary = baysor::summarize_dataset(csv, opts);
    EXPECT_EQ(summary.n_genes, 4);
    EXPECT_EQ(summary.n_model_genes, 2);   // "D" and "M1"
    EXPECT_EQ(summary.n_molecules, 4);

    const auto plain = baysor::summarize_dataset(csv, baysor::MoleculeInputOptions{});
    EXPECT_EQ(plain.n_genes, 4);
    EXPECT_EQ(plain.n_model_genes, -1);    // no map
}

// ---------------------------------------------------------------------------
// NA semantics 5a: the noise alternative has no composition factor
// ---------------------------------------------------------------------------

namespace {

/// Probe molecule 0 at the origin with confidence 0.5 (so the noise
/// alternative exists) and one neighbour assigned to the only component.
BmmData<2> make_noise_probe_data(int probe_gene) {
    BmmData<2> data;
    data.position_data.resize(2, 2);
    data.position_data << 0.0, 0.5, 0.0, 0.0;
    data.composition_data = {probe_gene, 0};
    data.confidence = {0.5, 1.0};

    const int edge_src[] = {0};
    const int edge_dst[] = {1};
    const double edge_wt[] = {1.0};
    data.adj_list = AdjList::from_edge_list(edge_src, edge_dst, edge_wt, 1, 2);

    Eigen::Vector2d mu = Eigen::Vector2d::Zero();
    CategoricalSmoothed comp_params(1, 1.0);
    comp_params.set_dense_counts({1.0f});
    data.components.emplace_back(MvNormal<2>(mu, Eigen::Matrix2d::Identity() * 0.25),
                                 comp_params, std::nullopt, 1);

    data.assignment = {1, 1};
    data.max_component_guid = 1;
    // Deliberately contradictory: the composition factor is huge, the
    // position-only density is negligible.
    data.noise_position_density = 1e-30;
    data.noise_density = 1e30;
    data.mrf_strength = 0.1;
    data.use_gene_smoothing = true;
    return data;
}

}  // namespace

TEST(GeneMapNaSemantics, MissingGeneNoiseTermOmitsTheCompositionFactor) {
    auto informative = make_noise_probe_data(0);
    baysor::expect_dirichlet_spatial(informative, /*stochastic=*/false);
    EXPECT_EQ(informative.assignment[0], 0) << "an informative gene sees the full noise density";

    auto missing = make_noise_probe_data(-1);
    baysor::expect_dirichlet_spatial(missing, /*stochastic=*/false);
    EXPECT_EQ(missing.assignment[0], 1)
        << "a missing gene must use the position part of the noise density";
}

// ---------------------------------------------------------------------------
// NA semantics 5b: the cluster compatibility prior
// ---------------------------------------------------------------------------

namespace {

/// Probe molecule 0 at the origin, neighbours at x = -0.5 (assigned to A) and
/// x = +0.5 (assigned to B). Components A (index 0, at x = +0.05) and B
/// (index 1, at x = -0.1) frame the probe, so A is slightly closer: a 0.25
/// cluster penalty on A flips the winner to B. A is not the last component,
/// so it is not skipped by the Julia-parity guard of the penalty path.
BmmData<2> make_cluster_penalty_data(int probe_gene, int cluster_of_a) {
    BmmData<2> data;
    data.position_data.resize(2, 3);
    data.position_data << 0.0, -0.5, 0.5, 0.0, 0.0, 0.0;
    data.composition_data = {probe_gene, 0, 0};
    data.confidence = {1.0, 1.0, 1.0};

    const int edge_src[] = {0, 0};
    const int edge_dst[] = {1, 2};
    const double edge_wt[] = {1.0, 1.0};
    data.adj_list = AdjList::from_edge_list(edge_src, edge_dst, edge_wt, 2, 3);

    Eigen::Vector2d mu_a, mu_b;
    mu_a << 0.05, 0.0;
    mu_b << -0.1, 0.0;
    const Eigen::Matrix2d sigma = Eigen::Matrix2d::Identity() * 0.09;
    CategoricalSmoothed comp_params(2, 1.0);
    comp_params.set_dense_counts({1.0f, 1.0f});   // identical for both cells
    data.components.emplace_back(MvNormal<2>(mu_a, sigma), comp_params, std::nullopt, 1);
    data.components.emplace_back(MvNormal<2>(mu_b, sigma), comp_params, std::nullopt, 2);

    data.assignment = {1, 1, 2};
    data.max_component_guid = 2;
    // Molecule cluster 1 for all three: that is B's cell mode, so B always
    // matches the probe; A matches only when cluster_of_a == 1.
    data.cluster_per_molecule = {1, 1, 1};
    data.cluster_per_cell = {cluster_of_a, 1};
    data.cluster_penalty_mult = 0.25;
    data.noise_position_density = 1e-12;
    data.noise_density = 1e-12;
    data.mrf_strength = 0.1;
    data.use_gene_smoothing = true;
    return data;
}

}  // namespace

TEST(GeneMapNaSemantics, InformativeMoleculeStillGetsTheClusterMismatchPenalty) {
    auto data = make_cluster_penalty_data(/*probe_gene=*/0, /*cluster_of_a=*/3);
    baysor::expect_dirichlet_spatial(data, /*stochastic=*/false);
    EXPECT_EQ(data.assignment[0], 2)
        << "A is closer, but its cell mode 3 mismatches the probe's cluster, so the "
           "penalty lets B win";
}

TEST(GeneMapNaSemantics, MissingGeneMoleculeGetsNoClusterMismatchPenalty) {
    auto data = make_cluster_penalty_data(/*probe_gene=*/-1, /*cluster_of_a=*/3);
    baysor::expect_dirichlet_spatial(data, /*stochastic=*/false);
    EXPECT_EQ(data.assignment[0], 1)
        << "a missing gene carries no type evidence, so the closer A is not penalized";
}

TEST(GeneMapNaSemantics, CellWithoutInformativeVotesHasNoPenalty) {
    // kNoClusterVote: no informative molecules voted in A.
    auto data = make_cluster_penalty_data(/*probe_gene=*/0,
                                          /*cluster_of_a=*/baysor::kNoClusterVote);
    baysor::expect_dirichlet_spatial(data, /*stochastic=*/false);
    EXPECT_EQ(data.assignment[0], 1) << "a cell without informative votes has no cluster penalty";
}

TEST(GeneMapNaSemantics, MissingGenesDoNotVoteForTheCellClusterMode) {
    BmmData<2> data;
    data.position_data.resize(2, 3);
    data.position_data << 0.0, 0.1, 0.2, 0.0, 0.0, 0.0;
    data.composition_data = {-1, -1, 0};   // two missing, one informative
    data.confidence.assign(3, 1.0);

    const int edge_src[] = {0, 1};
    const int edge_dst[] = {1, 2};
    const double edge_wt[] = {1.0, 1.0};
    data.adj_list = AdjList::from_edge_list(edge_src, edge_dst, edge_wt, 2, 3);

    Eigen::Vector2d mu = Eigen::Vector2d(0.1, 0.0);
    CategoricalSmoothed comp_params(1, 1.0);
    comp_params.set_dense_counts({1.0f});
    data.components.emplace_back(MvNormal<2>(mu, Eigen::Matrix2d::Identity() * 0.25),
                                 comp_params, std::nullopt, 1);
    data.assignment = {1, 1, 1};
    data.cluster_per_molecule = {1, 1, 2};
    data.noise_position_density = 1e-12;
    data.noise_density = 1e-12;
    data.use_gene_smoothing = true;

    baysor::maximize(data, /*freeze_composition=*/false, /*freeze_position=*/false);

    // Only molecule 2 (cluster 2) votes; the two missing-gene molecules (1)
    // do not.
    ASSERT_EQ(data.cluster_per_cell.size(), 1u);
    EXPECT_EQ(data.cluster_per_cell[0], 2);

    // With only missing-gene molecules the mode is "no votes".
    BmmData<2> all_missing = data;
    all_missing.composition_data = {-1, -1, -1};
    all_missing.cluster_per_cell.clear();
    baysor::maximize(all_missing, /*freeze_composition=*/false, /*freeze_position=*/false);
    ASSERT_EQ(all_missing.cluster_per_cell.size(), 1u);
    EXPECT_EQ(all_missing.cluster_per_cell[0], baysor::kNoClusterVote);
}

}  // namespace
