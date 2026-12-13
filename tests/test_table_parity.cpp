// LOAD-32: the passes of a chunked run (tissue-piece detection, chunk tables,
// chunk store) and the monolith loader read the same molecules, labels and ids
// from every input format: CSV, TSV, CSV.gz, Parquet and Atera. The tables
// carry 19-digit prior labels and transcript ids above 2^63, a text optional
// column (ignored by both, issue #189), and optionally invalid rows.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <zlib.h>

#include "baysor/data_loading/chunks.h"
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/crop.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;

constexpr std::uint64_t kFirstCell = 1007090637102200035ULL;  // a MERSCOPE cell id
constexpr std::uint64_t kFirstId = (1ULL << 63) + 5;          // above 2^63

/// A molecule table as text, one string per cell.
struct TextTable {
    std::vector<std::string> header = {"x", "y", "gene", "cell_id", "transcript_id",
                                       "confidence", "cluster"};
    std::vector<std::vector<std::string>> rows;
};

/// Prior cells on a lattice of 100-unit cells, 31 of them (every 20th molecule
/// unassigned), six genes, a text `cluster` column. `bad_every` > 0 writes
/// `x = abc` in every bad_every-th row.
TextTable synthetic(int n = 12000, int bad_every = 0) {
    TextTable t;
    std::mt19937 rng(17);
    std::uniform_real_distribution<double> ux(0.0, 640.0), uy(0.0, 480.0);
    const char* genes[] = {"ACTB", "GAPDH", "MALAT1", "CD3E", "COL1A1", "PTPRC"};
    for (int i = 0; i < n; ++i) {
        const double x = ux(rng), y = uy(rng);
        const int cell = static_cast<int>(x / 100) + 6 * static_cast<int>(y / 100);
        char xs[32], ys[32];
        std::snprintf(xs, sizeof(xs), "%.6f", x);
        std::snprintf(ys, sizeof(ys), "%.6f", y);
        const bool bad = bad_every > 0 && i % bad_every == bad_every / 2;
        t.rows.push_back({bad ? "abc" : xs, ys, genes[rng() % 6],
                          i % 20 == 0 ? "0" : std::to_string(kFirstCell + static_cast<std::uint64_t>(cell)),
                          std::to_string(kFirstId + static_cast<std::uint64_t>(i)),
                          std::to_string(0.25 + 0.5 * static_cast<double>(rng() % 1000) / 1000.0),
                          "c" + std::to_string(i % 3)});
    }
    return t;
}

/// The number of distinct assigned labels of the table (as written).
int n_labels(const TextTable& t) {
    std::set<std::string> labels;
    for (const auto& r : t.rows) {
        if (r[3] != "0") labels.insert(r[3]);
    }
    return static_cast<int>(labels.size());
}

std::string as_text(const TextTable& t, char sep) {
    std::string out;
    auto line = [&](const std::vector<std::string>& cells) {
        for (std::size_t i = 0; i < cells.size(); ++i) {
            if (i) out += sep;
            out += cells[i];
        }
        out += '\n';
    };
    line(t.header);
    for (const auto& r : t.rows) line(r);
    return out;
}

/// Parquet with typed columns: x and y double (text when a value is not a
/// number), cell_id int64, transcript_id uint64, confidence double, and the
/// gene and cluster as text; with `all_text` every column but x and y is text.
void write_parquet(const std::string& path, const TextTable& t, bool all_text) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    auto finish = [&](const std::string& name, arrow::ArrayBuilder& b) {
        std::shared_ptr<arrow::Array> a;
        ASSERT_TRUE(b.Finish(&a).ok());
        fields.push_back(arrow::field(name, a->type()));
        arrays.push_back(a);
    };
    for (std::size_t c = 0; c < t.header.size(); ++c) {
        const std::string& name = t.header[c];
        bool numbers = true;
        for (const auto& r : t.rows) numbers = numbers && r[c].find_first_of("abcdefghijklmnopqrstuvwxyzACDEGHILMOPRST") == std::string::npos;
        if (all_text && name != "x" && name != "y") {
            arrow::StringBuilder b;
            for (const auto& r : t.rows) ASSERT_TRUE(b.Append(r[c]).ok());
            finish(name, b);
        } else if (name == "cell_id") {
            arrow::Int64Builder b;
            for (const auto& r : t.rows) ASSERT_TRUE(b.Append(static_cast<std::int64_t>(std::stoull(r[c]))).ok());
            finish(name, b);
        } else if (name == "transcript_id") {
            arrow::UInt64Builder b;
            for (const auto& r : t.rows) ASSERT_TRUE(b.Append(std::stoull(r[c])).ok());
            finish(name, b);
        } else if ((name == "x" || name == "y" || name == "confidence") && numbers) {
            arrow::DoubleBuilder b;
            for (const auto& r : t.rows) ASSERT_TRUE(b.Append(std::stod(r[c])).ok());
            finish(name, b);
        } else {
            arrow::StringBuilder b;
            for (const auto& r : t.rows) ASSERT_TRUE(b.Append(r[c]).ok());
            finish(name, b);
        }
    }
    auto table = arrow::Table::Make(arrow::schema(fields), arrays);
    auto sink = arrow::io::FileOutputStream::Open(path).ValueOrDie();
    ASSERT_TRUE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, 2048).ok());
    ASSERT_TRUE(sink->Close().ok());
}

/// The table in `format` (csv, tsv, csv.gz, parquet) under `dir`.
std::string write_table(const TempDir& dir, const TextTable& t, const std::string& format,
                        bool all_text = false) {
    const std::string path = dir.file("m." + format);
    if (format == "parquet") {
        write_parquet(path, t, all_text);
    } else if (format == "csv.gz") {
        const std::string text = as_text(t, ',');
        gzFile f = gzopen(path.c_str(), "wb");
        gzwrite(f, text.data(), static_cast<unsigned>(text.size()));
        gzclose(f);
    } else {
        std::ofstream(path) << as_text(t, format == "tsv" ? '\t' : ',');
    }
    return path;
}

PriorInputOptions column_prior(const std::string& column, const std::string& unassigned) {
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = column;
    prior.unassigned_label = unassigned;
    prior.min_molecules_per_segment = 3;
    return prior;
}

/// The core rows of every chunk of a chunked run, in input order, as one
/// MoleculeData (the store's gene and prior numbering is the piece's, which
/// for one piece is the loader's). `summary` receives the detection pass's.
MoleculeData store_molecules(const TempDir& dir, const std::string& path, const MoleculeInputOptions& mol,
                             const PriorInputOptions& prior, DatasetSummary& summary) {
    FineGrid fine;
    const ComponentParams cparams;
    const DensityGrid density = scan_density_grid(path, mol, cparams, &summary, &fine);
    const ComponentDetection det = detect_components(density, &fine, cparams);
    EXPECT_EQ(det.map.n_components, 1);
    const ChunkGrid grid = chunk_grid_from_detection(density, fine, det);
    ChunkParams params;
    params.molecule_budget = std::max<std::int64_t>(1, summary.n_molecules / 3);
    params.halo_um = 24.0;
    ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = mol;
    spec.prior = prior;
    spec.components = det.map;
    spec.min_molecules_per_segment = prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = 1;
    spec.need_prior_counts = true;
    spec.chunked_components = {1};
    const ChunkTableResult info = scan_chunk_tables(spec);
    const ChunkPlan plan = plan_chunks(grid, params, -1.0);
    if (summary.n_molecules > 1000) EXPECT_GE(plan.chunks.size(), 2u);
    const std::string store_dir = dir.file("chunks");
    write_chunk_store(plan, spec, info.components, info, store_dir);
    ChunkStore store(store_dir);

    struct Row {
        std::int64_t input_row;
        double x, y, z, confidence;
        int gene, prior, cluster;
        std::uint64_t id;
    };
    std::vector<Row> rows;
    MoleculeData out;
    std::vector<std::uint8_t> core;
    for (const auto& c : store.meta().chunks) {
        const MoleculeData chunk = store.load_chunk(c.id);
        store.load_flags(c.id, &core);
        out.gene_names = chunk.gene_names;
        if (chunk.is_3d()) out.z.assign(1, 0.0);
        for (std::size_t i = 0; i < core.size(); ++i) {
            if (!core[i]) continue;
            rows.push_back({chunk.input_row[i], chunk.x[i], chunk.y[i], chunk.is_3d() ? chunk.z[i] : 0.0,
                            chunk.confidence.empty() ? 0.0 : chunk.confidence[i], chunk.gene[i],
                            chunk.prior_segmentation.empty() ? -1 : chunk.prior_segmentation[i],
                            chunk.cluster.empty() ? -1 : chunk.cluster[i],
                            chunk.source_transcript_id.empty() ? 0 : chunk.source_transcript_id[i]});
        }
        if (!chunk.source_transcript_id.empty()) out.source_transcript_id.assign(1, 0);
        if (!chunk.confidence.empty()) out.confidence.assign(1, 0.0);
        if (!chunk.cluster.empty()) out.cluster.assign(1, 0);
        if (!chunk.prior_segmentation.empty()) out.prior_segmentation.assign(1, 0);
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.input_row < b.input_row; });
    const bool z = !out.z.empty(), ids = !out.source_transcript_id.empty(), conf = !out.confidence.empty(),
               cl = !out.cluster.empty(), pr = !out.prior_segmentation.empty();
    out.z.clear();
    out.source_transcript_id.clear();
    out.confidence.clear();
    out.cluster.clear();
    out.prior_segmentation.clear();
    for (const Row& r : rows) {
        out.input_row.push_back(r.input_row);
        out.x.push_back(r.x);
        out.y.push_back(r.y);
        out.gene.push_back(r.gene);
        if (z) out.z.push_back(r.z);
        if (ids) out.source_transcript_id.push_back(r.id);
        if (conf) out.confidence.push_back(r.confidence);
        if (cl) out.cluster.push_back(r.cluster);
        if (pr) out.prior_segmentation.push_back(r.prior);
    }
    return out;
}

/// The loader and the chunked run on `path`: the same rows, genes, prior
/// labels, ids and optional columns. Returns the loader's molecules.
MoleculeData expect_parity(const TempDir& dir, const std::string& path, MoleculeInputOptions mol,
                           const PriorInputOptions& prior) {
    mol.record_input_rows = true;
    const MoleculeData mono = load_molecules(path, mol, prior);
    DatasetSummary summary;
    const MoleculeData chunked = store_molecules(dir, path, mol, prior, summary);
    EXPECT_EQ(summary.n_molecules, mono.n_molecules());
    EXPECT_EQ(summary.n_genes, mono.n_genes());
    EXPECT_EQ(chunked.input_row, mono.input_row);
    EXPECT_EQ(chunked.x, mono.x);
    EXPECT_EQ(chunked.y, mono.y);
    EXPECT_EQ(chunked.z, mono.z);
    EXPECT_EQ(chunked.gene_names, mono.gene_names);
    EXPECT_EQ(chunked.gene, mono.gene);
    EXPECT_EQ(chunked.prior_segmentation, mono.prior_segmentation);
    EXPECT_EQ(chunked.source_transcript_id, mono.source_transcript_id);
    EXPECT_EQ(chunked.confidence, mono.confidence);
    EXPECT_EQ(chunked.cluster, mono.cluster);
    return mono;
}

class TableParity : public ::testing::TestWithParam<std::string> {};

TEST_P(TableParity, SameMoleculesLabelsAndIds) {
    TempDir dir("parity");
    const TextTable t = synthetic();
    const std::string path = write_table(dir, t, GetParam());
    MoleculeInputOptions mol;
    mol.min_molecules_per_gene = 2;
    const MoleculeData mono = expect_parity(dir, path, mol, column_prior("cell_id", "0"));
    ASSERT_EQ(mono.n_molecules(), static_cast<std::int64_t>(t.rows.size()));
    // 31 prior cells with adjacent 19-digit ids: none merged.
    ASSERT_EQ(n_labels(t), 31);
    EXPECT_EQ(*std::max_element(mono.prior_segmentation.begin(), mono.prior_segmentation.end()), 31);
    // Transcript ids above 2^63, exact.
    ASSERT_EQ(mono.source_transcript_id.size(), t.rows.size());
    for (std::size_t i = 0; i < t.rows.size(); ++i) {
        EXPECT_EQ(mono.source_transcript_id[i], kFirstId + i) << i;
    }
    // The text column is ignored by both (#189); the numeric one is kept.
    EXPECT_TRUE(mono.cluster.empty());
    EXPECT_EQ(mono.confidence.size(), t.rows.size());
}

// LOAD-2 (= STORE-3): a text `confidence` (and `cluster`) column is ignored
// by the chunked run as by the loader (the chunked run stopped with "not a
// number"), and a text-typed Parquet `transcript_id` that holds numbers is
// used by both (the chunked run dropped it).
TEST_P(TableParity, TextOptionalColumnsFollowTheLoader) {
    TempDir dir("parity_text");
    TextTable t = synthetic(6000);
    for (std::size_t i = 0; i < t.rows.size(); ++i) t.rows[i][5] = i % 2 ? "high" : "0.5";
    const std::string path = write_table(dir, t, GetParam(), /*all_text=*/true);
    MoleculeInputOptions mol;
    mol.min_molecules_per_gene = 2;
    const MoleculeData mono = expect_parity(dir, path, mol, column_prior("cell_id", "0"));
    EXPECT_TRUE(mono.confidence.empty());
    EXPECT_TRUE(mono.cluster.empty());
    EXPECT_EQ(mono.source_transcript_id.size(), t.rows.size());
}

TEST_P(TableParity, OneBadRowIsDroppedByBothPaths) {
    TempDir dir("parity_bad");
    const TextTable t = synthetic(12000, 12000);
    const std::string path = write_table(dir, t, GetParam());
    MoleculeInputOptions mol;
    mol.min_molecules_per_gene = 2;
    const MoleculeData mono = expect_parity(dir, path, mol, column_prior("cell_id", "0"));
    EXPECT_EQ(mono.n_molecules(), static_cast<std::int64_t>(t.rows.size()) - 1);
    EXPECT_EQ(std::count(mono.input_row.begin(), mono.input_row.end(), 6001), 0);
    // --dry-run and --crop auto read past it too (they stopped with an Arrow
    // conversion error or "not a number").
    EXPECT_EQ(summarize_dataset(path, mol).n_molecules, mono.n_molecules());
    AutoCropRequest request;
    request.target_molecules = 2000;
    EXPECT_TRUE(select_auto_crop(path, mol, request).cropped);
}

// LOAD-3 (= STORE-2; E-18): 5 % invalid rows stop the loader and every pass
// of a chunked run with the loader's message (the chunked run went on
// silently), unless --ignore-input-errors.
TEST_P(TableParity, FivePercentBadRowsStopBothPaths) {
    TempDir dir("parity_bad5");
    const TextTable t = synthetic(6000, 20);
    const std::string path = write_table(dir, t, GetParam());
    MoleculeInputOptions mol;
    EXPECT_THROW_MSG(load_molecules(path, mol), InputValidationError, "300 of 6000 rows are invalid");
    DatasetSummary summary;
    EXPECT_THROW_MSG(scan_density_grid(path, mol, ComponentParams{}, &summary), InputValidationError,
                     "300 of 6000 rows are invalid");
    EXPECT_THROW_MSG(summarize_dataset(path, mol), InputValidationError, "300 of 6000 rows are invalid");
    mol.ignore_input_errors = true;
    const MoleculeData mono = expect_parity(dir, path, mol, column_prior("cell_id", "0"));
    EXPECT_EQ(mono.n_molecules(), 5700);
}

INSTANTIATE_TEST_SUITE_P(Formats, TableParity, ::testing::Values("csv", "tsv", "csv.gz", "parquet"),
                         [](const auto& info) {
                             std::string name = info.param;
                             std::replace(name.begin(), name.end(), '.', '_');
                             return name;
                         });

TEST(TableParity, Atera) {
    TempDir dir("parity_atera");
    MoleculeInputOptions mol;
    mol.x_col = "x_location";
    mol.y_col = "y_location";
    mol.z_col = "z_location";
    mol.gene_col = "feature_name";
    mol.qv_col = "quality_score";
    mol.min_molecules_per_gene = 2;
    PriorInputOptions prior = column_prior("cell_id", "UNASSIGNED");
    prior.min_molecules_per_segment = 0;
    const MoleculeData mono = expect_parity(dir, std::string(BAYSOR_TEST_DATA_DIR) + "/atera/all.zip", mol, prior);
    EXPECT_GT(mono.n_molecules(), 0);
    EXPECT_FALSE(mono.source_transcript_id.empty());
}

// LOAD-OD-3 (E-20): float-looking CSV labels keep their text in a chunked run
// as in the loader: "12.0" and "12" are two cells, "007" stays "007" (the
// scan read the column as float64 and merged them).
TEST(TableParity, FloatLookingCsvLabelsKeepTheirText) {
    TempDir dir("parity_labels");
    TextTable t = synthetic(6000);
    for (std::size_t i = 0; i < t.rows.size(); ++i) {
        if (t.rows[i][3] == "0") continue;
        const auto cell = std::stoull(t.rows[i][3]) - kFirstCell;
        // Cells 1 and 2 as "1.0"/"1" and "002"/"2" spellings by row parity.
        t.rows[i][3] = cell == 1 ? (i % 2 ? "1.0" : "1") : cell == 2 ? (i % 2 ? "002" : "2")
                                                         : std::to_string(cell) + ".0";
    }
    const std::string path = write_table(dir, t, "csv");
    MoleculeInputOptions mol;
    mol.min_molecules_per_gene = 2;
    PriorInputOptions prior = column_prior("cell_id", "0");
    prior.min_molecules_per_segment = 1;
    const MoleculeData mono = expect_parity(dir, path, mol, prior);
    // 31 cells, two of them written two ways: 33 labels.
    ASSERT_EQ(n_labels(t), 33);
    EXPECT_EQ(*std::max_element(mono.prior_segmentation.begin(), mono.prior_segmentation.end()), 33);
}

}  // namespace
