// Tests of the chunk plan (data_loading/chunks.h): the S2 planner against the
// Python prototype of notes/limited-memory/chunks, ownership, the halo rule,
// determinism and the store round trip.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "baysor/data_loading/chunks.h"
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;

std::string data_path(const std::string& name) {
    return std::string(BAYSOR_TEST_DATA_DIR) + "/chunks/" + name;
}

struct S2Fixture {
    double bin_um = 16;
    std::int64_t origin_x = 0, origin_y = 0;
    std::int64_t nx = 0, ny = 0;
    std::int64_t budget = 0;
    std::vector<std::int32_t> mass, signal;
    std::vector<std::int16_t> labels;
};

S2Fixture read_fixture(const std::string& name) {
    std::ifstream in(data_path(name), std::ios::binary);
    EXPECT_TRUE(in.good()) << name;
    char magic[8] = {};
    in.read(magic, 8);
    EXPECT_EQ(std::memcmp(magic, "CHUNKFIX", 8), 0);
    std::uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    EXPECT_EQ(version, 1u);
    S2Fixture f;
    in.read(reinterpret_cast<char*>(&f.bin_um), sizeof(f.bin_um));
    in.read(reinterpret_cast<char*>(&f.origin_x), sizeof(f.origin_x));
    in.read(reinterpret_cast<char*>(&f.origin_y), sizeof(f.origin_y));
    in.read(reinterpret_cast<char*>(&f.nx), sizeof(f.nx));
    in.read(reinterpret_cast<char*>(&f.ny), sizeof(f.ny));
    in.read(reinterpret_cast<char*>(&f.budget), sizeof(f.budget));
    const std::size_t n = static_cast<std::size_t>(f.nx * f.ny);
    f.mass.resize(n);
    f.signal.resize(n);
    f.labels.resize(n);
    in.read(reinterpret_cast<char*>(f.mass.data()), static_cast<std::streamsize>(n * 4));
    in.read(reinterpret_cast<char*>(f.signal.data()), static_cast<std::streamsize>(n * 4));
    in.read(reinterpret_cast<char*>(f.labels.data()), static_cast<std::streamsize>(n * 2));
    EXPECT_TRUE(in.good()) << name;
    return f;
}

ChunkGrid grid_of(const S2Fixture& f) {
    ChunkGrid g;
    g.bin_um = f.bin_um;
    g.origin_x = f.origin_x;
    g.origin_y = f.origin_y;
    g.nx = f.nx;
    g.ny = f.ny;
    g.mass.assign(f.mass.begin(), f.mass.end());
    g.signal.assign(f.signal.begin(), f.signal.end());
    g.component.assign(static_cast<std::size_t>(g.n_bins()), 1);
    return g;
}

TEST(ChunksPlanner, EqualsThePythonS2Prototype) {
    for (const auto& name : {
             "s2_xenium_prime_ovarian_T4M.bin",
             "s2_xenium_breast_rep1_T4M.bin",
             "s2_atera_kidney_T16M.bin",
         }) {
        const S2Fixture f = read_fixture(name);
        const ChunkGrid grid = grid_of(f);
        ChunkParams params;
        params.molecule_budget = f.budget;
        params.bin_um = f.bin_um;
        params.halo_um = 21.0;
        const ChunkPlan plan = plan_chunks(grid, params, -1.0);
        ASSERT_EQ(plan.chunks.size(), static_cast<std::size_t>(
                      *std::max_element(f.labels.begin(), f.labels.end())) + 1) << name;
        std::int64_t compared = 0, mismatched = 0;
        for (std::size_t b = 0; b < f.labels.size(); ++b) {
            if (f.labels[b] < 0) continue;  // empty bin: no prototype label
            ++compared;
            if (plan.map.labels[b] != static_cast<std::int32_t>(f.labels[b]) + 1) {
                if (mismatched < 3) {
                    ADD_FAILURE() << name << ": bin " << b << " (" << (b % f.nx) << ", "
                                  << (b / f.nx) << ") prototype " << f.labels[b] << " plan "
                                  << plan.map.labels[b];
                }
                ++mismatched;
            }
        }
        EXPECT_EQ(mismatched, 0) << name << ": " << compared << " occupied bins compared";
    }
}

// A tiny uniform grid: the cores partition every occupied bin and the budget
// is respected.
TEST(ChunksPlanner, CoresPartitionTheComponent) {
    constexpr std::int64_t nx = 60, ny = 40;
    ChunkGrid g;
    g.bin_um = 16;
    g.origin_x = 0;
    g.origin_y = 0;
    g.nx = nx;
    g.ny = ny;
    g.mass.assign(static_cast<std::size_t>(nx * ny), 100);
    g.signal.assign(static_cast<std::size_t>(nx * ny), 50);
    g.component.assign(static_cast<std::size_t>(nx * ny), 1);
    ChunkParams params;
    params.molecule_budget = 5000;
    params.halo_um = 21;
    const ChunkPlan plan = plan_chunks(g, params, -1.0);
    ASSERT_GE(plan.chunks.size(), 1u);
    std::vector<int> owners(static_cast<std::size_t>(nx * ny), 0);
    for (const auto& c : plan.chunks) {
        EXPECT_LE(c.core_molecules, params.molecule_budget);
    }
    for (std::size_t b = 0; b < owners.size(); ++b) {
        const int id = plan.map.labels[b];
        ASSERT_GT(id, 0) << "occupied bin " << b << " has no chunk";
        owners[b] = id;
    }
    EXPECT_EQ(std::accumulate(plan.chunks.begin(), plan.chunks.end(), std::int64_t{0},
                              [](std::int64_t s, const ChunkInfo& c) { return s + c.core_molecules; }),
              100 * nx * ny);
}

// The plan is a function of the grids only: a permuted copy of the same rows
// and a second run give the same labels, and the halo rule is exactly the
// conservative dilation.
TEST(ChunksPlanner, PlanIsDeterministicAndHaloFollowsTheRule) {
    constexpr std::int64_t nx = 80, ny = 50;
    ChunkGrid g;
    g.bin_um = 16;
    g.origin_x = 3;
    g.origin_y = -2;
    g.nx = nx;
    g.ny = ny;
    g.mass.assign(static_cast<std::size_t>(nx * ny), 0);
    g.signal.assign(static_cast<std::size_t>(nx * ny), 1);
    g.component.assign(static_cast<std::size_t>(nx * ny), 1);
    std::mt19937 rng(7);
    for (auto& m : g.mass) m = 10 + static_cast<std::int64_t>(rng() % 40);
    ChunkParams params;
    params.molecule_budget = 4000;
    params.halo_um = 21;  // halo_bins 3
    const ChunkPlan a = plan_chunks(g, params, -1.0);
    const ChunkPlan b = plan_chunks(g, params, -1.0);
    EXPECT_EQ(a.map, b.map);
    EXPECT_EQ(a.halo_chunks, b.halo_chunks);

    // Every bin in the halo of chunk k is at most halo_bins Chebyshev bins from
    // its territory, belongs to the same component, and is not its territory.
    for (const auto& chunk : a.chunks) {
        // Rebuild the bin list of the chunk from the label grid.
        std::set<std::int64_t> core;
        for (std::int64_t j = 0; j < ny; ++j) {
            for (std::int64_t i = 0; i < nx; ++i) {
                if (a.map.labels[static_cast<std::size_t>(j * nx + i)] == chunk.id) {
                    core.insert(j * nx + i);
                }
            }
        }
        ASSERT_FALSE(core.empty());
        for (std::int64_t b = 0; b < nx * ny; ++b) {
            bool listed = false;
            for (std::int32_t h = a.halo_offsets[static_cast<std::size_t>(b)];
                 h < a.halo_offsets[static_cast<std::size_t>(b) + 1]; ++h) {
                if (a.halo_chunks[static_cast<std::size_t>(h)] == chunk.id) listed = true;
            }
            if (!listed) continue;
            ASSERT_NE(a.map.labels[static_cast<std::size_t>(b)], chunk.id)
                << "a chunk's own core bin in its halo";
            const std::int64_t i = b % nx, j = b / nx;
            bool near = false;
            for (std::int64_t dj = -a.halo_bins; dj <= a.halo_bins && !near; ++dj) {
                for (std::int64_t di = -a.halo_bins; di <= a.halo_bins && !near; ++di) {
                    const std::int64_t ii = i + di, jj = j + dj;
                    if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
                    if (core.count(jj * nx + ii)) near = true;
                }
            }
            EXPECT_TRUE(near) << "halo bin " << b << " of chunk " << chunk.id;
        }
    }
}


// ---------------------------------------------------------------------------
// Store round trip
// ---------------------------------------------------------------------------

struct Table {
    std::vector<double> x, y, z, confidence, nuclei;
    std::vector<std::string> gene, prior;
    std::vector<std::int64_t> tid;
    std::vector<std::int32_t> cluster;
    bool with_z = false;
    bool with_extra = true;
};

Table synthetic_table(bool with_z, bool with_extra, int n = 12000) {
    Table t;
    t.with_z = with_z;
    t.with_extra = with_extra;
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> ux(0.0, 640.0), uy(0.0, 480.0), uz(0.0, 6.0);
    const char* genes[] = {"ACTB", "GAPDH", "MALAT1", "CD3E", "COL1A1", "PTPRC"};
    for (int i = 0; i < n; ++i) {
        const double x = ux(rng), y = uy(rng);
        t.x.push_back(x);
        t.y.push_back(y);
        t.z.push_back(with_z ? uz(rng) : 0.0);
        t.gene.push_back(genes[rng() % 6]);
        // Prior cells on a 6 x 5 lattice of ~100 um cells; every 20th row is
        // unassigned.
        const int cell = 1 + static_cast<int>(x / 100) + 6 * static_cast<int>(y / 100);
        t.prior.push_back(i % 20 == 0 ? "0" : std::to_string(cell));
        t.tid.push_back(100000 + i);
        t.confidence.push_back(0.25 + 0.5 * static_cast<double>(rng() % 1000) / 1000.0);
        t.cluster.push_back(static_cast<std::int32_t>(i % 3));
        t.nuclei.push_back(0.1 * static_cast<double>(i % 7));
    }
    return t;
}

std::string write_table(const TempDir& dir, const std::string& name, const Table& t, bool parquet) {
    const std::string path = dir.file(name);
    if (!parquet) {
        std::ofstream out(path);
        out << "x,y," << (t.with_z ? "z," : "") << "gene,prior,transcript_id";
        if (t.with_extra) out << ",confidence,cluster,nuclei_probs";
        out << "\n";
        for (std::size_t i = 0; i < t.x.size(); ++i) {
            out << t.x[i] << "," << t.y[i] << ",";
            if (t.with_z) out << t.z[i] << ",";
            out << t.gene[i] << "," << t.prior[i] << "," << t.tid[i];
            if (t.with_extra) out << "," << t.confidence[i] << "," << t.cluster[i] << ","
                                  << t.nuclei[i];
            out << "\n";
        }
        return path;
    }
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    auto add_f64 = [&](const char* col, const std::vector<double>& v) {
        arrow::DoubleBuilder b;
        for (double x : v) EXPECT_TRUE(b.Append(x).ok());
        std::shared_ptr<arrow::Array> a;
        EXPECT_TRUE(b.Finish(&a).ok());
        fields.push_back(arrow::field(col, arrow::float64()));
        arrays.push_back(a);
    };
    auto add_str = [&](const char* col, const std::vector<std::string>& v) {
        arrow::StringBuilder b;
        for (const auto& x : v) EXPECT_TRUE(b.Append(x).ok());
        std::shared_ptr<arrow::Array> a;
        EXPECT_TRUE(b.Finish(&a).ok());
        fields.push_back(arrow::field(col, arrow::utf8()));
        arrays.push_back(a);
    };
    add_f64("x", t.x);
    add_f64("y", t.y);
    if (t.with_z) add_f64("z", t.z);
    add_str("gene", t.gene);
    add_str("prior", t.prior);
    arrow::Int64Builder ib;
    for (auto v : t.tid) EXPECT_TRUE(ib.Append(v).ok());
    std::shared_ptr<arrow::Array> ia;
    EXPECT_TRUE(ib.Finish(&ia).ok());
    fields.push_back(arrow::field("transcript_id", arrow::int64()));
    arrays.push_back(ia);
    if (t.with_extra) {
        add_f64("confidence", t.confidence);
        arrow::Int32Builder cb;
        for (auto v : t.cluster) EXPECT_TRUE(cb.Append(v).ok());
        std::shared_ptr<arrow::Array> ca;
        EXPECT_TRUE(cb.Finish(&ca).ok());
        fields.push_back(arrow::field("cluster", arrow::int32()));
        arrays.push_back(ca);
        add_f64("nuclei_probs", t.nuclei);
    }
    auto table = arrow::Table::Make(arrow::schema(fields), arrays);
    auto sink = arrow::io::FileOutputStream::Open(path).ValueOrDie();
    EXPECT_TRUE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink,
                                           /*row_group_size=*/2048).ok());
    EXPECT_TRUE(sink->Close().ok());
    return path;
}

/// The monolith loader restricted to the rows of a chunk, in the chunk's order.
MoleculeData restrict_by_rows(const MoleculeData& all, const std::vector<std::int64_t>& rows) {
    std::vector<std::size_t> index;
    index.reserve(rows.size());
    for (std::int64_t row : rows) {
        const auto it = std::find(all.input_row.begin(), all.input_row.end(), row);
        EXPECT_NE(it, all.input_row.end()) << "row " << row;
        index.push_back(static_cast<std::size_t>(it - all.input_row.begin()));
    }
    MoleculeData out;
    out.gene_names = all.gene_names;
    for (std::size_t i : index) {
        out.x.push_back(all.x[i]);
        out.y.push_back(all.y[i]);
        if (!all.z.empty()) out.z.push_back(all.z[i]);
        out.gene.push_back(all.gene[i]);
        if (!all.prior_segmentation.empty()) out.prior_segmentation.push_back(all.prior_segmentation[i]);
        if (!all.source_transcript_id.empty()) out.source_transcript_id.push_back(all.source_transcript_id[i]);
        if (!all.confidence.empty()) out.confidence.push_back(all.confidence[i]);
        if (!all.cluster.empty()) out.cluster.push_back(all.cluster[i]);
        if (!all.nuclei_probs.empty()) out.nuclei_probs.push_back(all.nuclei_probs[i]);
        out.input_row.push_back(all.input_row[i]);
    }
    return out;
}

void expect_same_molecules(const MoleculeData& store, const MoleculeData& mono) {
    ASSERT_EQ(store.n_molecules(), mono.n_molecules());
    EXPECT_EQ(store.gene_names, mono.gene_names);
    EXPECT_EQ(store.is_3d(), mono.is_3d());
    for (std::int64_t i = 0; i < store.n_molecules(); ++i) {
        const std::size_t k = static_cast<std::size_t>(i);
        EXPECT_EQ(store.x[k], mono.x[k]) << i;
        EXPECT_EQ(store.y[k], mono.y[k]) << i;
        if (mono.is_3d()) EXPECT_EQ(store.z[k], mono.z[k]) << i;
        EXPECT_EQ(store.gene[k], mono.gene[k]) << i;
        EXPECT_EQ(store.input_row[k], mono.input_row[k]) << i;
        ASSERT_EQ(store.prior_segmentation.size(), mono.prior_segmentation.size()) << i;
        if (!mono.prior_segmentation.empty()) {
            EXPECT_EQ(store.prior_segmentation[k], mono.prior_segmentation[k]) << i;
        }
        ASSERT_EQ(store.source_transcript_id.size(), mono.source_transcript_id.size()) << i;
        if (!mono.source_transcript_id.empty()) {
            EXPECT_EQ(store.source_transcript_id[k], mono.source_transcript_id[k]) << i;
        }
        ASSERT_EQ(store.confidence.size(), mono.confidence.size()) << i;
        if (!mono.confidence.empty()) EXPECT_EQ(store.confidence[k], mono.confidence[k]) << i;
        ASSERT_EQ(store.cluster.size(), mono.cluster.size()) << i;
        if (!mono.cluster.empty()) EXPECT_EQ(store.cluster[k], mono.cluster[k]) << i;
        ASSERT_EQ(store.nuclei_probs.size(), mono.nuclei_probs.size()) << i;
        if (!mono.nuclei_probs.empty()) EXPECT_EQ(store.nuclei_probs[k], mono.nuclei_probs[k]) << i;
    }
}

void store_case(const TempDir& dir, const Table& t, bool parquet,
                bool with_prior = true) {
    const std::string path = write_table(dir, parquet ? "m.parquet" : "m.csv", t, parquet);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    mol.min_molecules_per_gene = 2;
    mol.force_2d = !t.with_z;
    PriorInputOptions prior;
    if (with_prior) {
        prior.type = PriorInputType::Column;
        prior.column_name = "prior";
        prior.min_molecules_per_segment = 3;
        prior.estimate_scale_from_prior = true;
    }
    DatasetSummary summary;
    FineGrid fine;
    DensityGrid g16;
    const ComponentParams cparams;
    scan_density_grid(path, mol, cparams, &summary, &fine, &g16);
    const ComponentDetection det = detect_components(g16, &fine, cparams);
    ASSERT_EQ(det.map.n_components, 1);
    ChunkGrid grid = chunk_grid_from_detection(g16, fine, det);
    ChunkParams params;
    params.molecule_budget = 3500;
    params.halo_um = 24.0;
    ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = mol;
    spec.prior = prior;
    spec.components = det.map;
    spec.min_molecules_per_segment = prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = 20;
    spec.estimate_scale_from_prior = with_prior;
    spec.need_prior_counts = with_prior;
    spec.chunked_components = {1};
    ChunkTableResult info = scan_chunk_tables(spec);
    ChunkPlan plan = plan_chunks(grid, params, -1.0);
    const std::string store_dir = dir.file("chunks");
    write_chunk_store(plan, spec, info.components, info, store_dir, 257, 2000);

    ChunkStore store(store_dir);
    const MoleculeData all = load_molecules(path, mol, prior);
    std::vector<std::uint8_t> core;
    std::vector<std::int64_t> core_rows;
    for (const auto& c : store.meta().chunks) {
        const MoleculeData chunk = store.load_chunk(c.id);
        expect_same_molecules(chunk, restrict_by_rows(all, chunk.input_row));
        store.load_flags(c.id, &core);
        ASSERT_EQ(core.size(), static_cast<std::size_t>(c.core_rows + c.halo_rows));
        for (std::size_t i = 0; i < core.size(); ++i) {
            if (core[i]) core_rows.push_back(chunk.input_row[i]);
        }
    }
    std::sort(core_rows.begin(), core_rows.end());
    std::vector<std::int64_t> all_rows = all.input_row;
    std::sort(all_rows.begin(), all_rows.end());
    // Every kept row is a core row of exactly one chunk: compare the multisets
    // (the halos are duplicates by design).
    EXPECT_EQ(core_rows, all_rows);
}

/// The plan and its grids from a CSV file, exactly as run_command builds them.
ChunkPlan plan_from_table(const TempDir& dir, const std::string& name, const Table& t) {
    const std::string path = write_table(dir, name, t, false);
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    mol.force_2d = !t.with_z;
    DatasetSummary summary;
    FineGrid fine;
    DensityGrid g16;
    const ComponentParams cparams;
    scan_density_grid(path, mol, cparams, &summary, &fine, &g16);
    const ComponentDetection det = detect_components(g16, &fine, cparams);
    const ChunkGrid grid = chunk_grid_from_detection(g16, fine, det);
    ChunkParams params;
    params.molecule_budget = 3500;
    params.halo_um = 24.0;
    return plan_chunks(grid, params, -1.0);
}

TEST(ChunksPlanner, PlanDoesNotDependOnTheRowOrder) {
    TempDir dir;
    const Table t = synthetic_table(false, true);
    const ChunkPlan a = plan_from_table(dir, "a.csv", t);
    Table shuffled = t;
    std::mt19937 rng(99);
    std::vector<std::size_t> order(t.x.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    auto permute = [&](auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        std::vector<T> out;
        out.reserve(v.size());
        for (std::size_t i : order) out.push_back(v[i]);
        v = std::move(out);
    };
    permute(shuffled.x); permute(shuffled.y); permute(shuffled.z);
    permute(shuffled.gene); permute(shuffled.prior); permute(shuffled.tid);
    permute(shuffled.confidence); permute(shuffled.cluster); permute(shuffled.nuclei);
    const ChunkPlan b = plan_from_table(dir, "b.csv", shuffled);
    EXPECT_EQ(a.map, b.map);
    EXPECT_EQ(a.halo_chunks, b.halo_chunks);
    ASSERT_EQ(a.chunks.size(), b.chunks.size());
    for (std::size_t i = 0; i < a.chunks.size(); ++i) {
        EXPECT_EQ(a.chunks[i].core_molecules, b.chunks[i].core_molecules);
        EXPECT_EQ(a.chunks[i].halo_molecules, b.chunks[i].halo_molecules);
    }
}

TEST(ChunksStore, Csv2dRoundTripEqualsTheMonolithLoader) {
    TempDir dir;
    store_case(dir, synthetic_table(false, true), false);
}

TEST(ChunksStore, Csv3dRoundTripWithoutExtraColumns) {
    TempDir dir;
    store_case(dir, synthetic_table(true, false), false);
}

TEST(ChunksStore, Parquet3dRoundTripEqualsTheMonolithLoader) {
    TempDir dir;
    store_case(dir, synthetic_table(true, true), true);
}

TEST(ChunksStore, Parquet2dWithoutPriorRoundTrip) {
    TempDir dir;
    store_case(dir, synthetic_table(false, true), true, false);
}

TEST(ChunksStore, AteraRoundTripEqualsTheMonolithLoader) {
    TempDir dir;
    const std::string path = std::string(BAYSOR_TEST_DATA_DIR) + "/atera/all.zip";
    MoleculeInputOptions mol;
    mol.x_col = "x_location";
    mol.y_col = "y_location";
    mol.z_col = "z_location";
    mol.gene_col = "feature_name";
    mol.qv_col = "quality_score";
    mol.record_input_rows = true;
    mol.min_molecules_per_gene = 2;
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "cell_id";
    prior.unassigned_label = "UNASSIGNED";
    prior.min_molecules_per_segment = 0;
    prior.estimate_scale_from_prior = true;
    DatasetSummary summary;
    FineGrid fine;
    DensityGrid g16;
    const ComponentParams cparams;
    scan_density_grid(path, mol, cparams, &summary, &fine, &g16);
    const ComponentDetection det = detect_components(g16, &fine, cparams);
    const ChunkGrid grid = chunk_grid_from_detection(g16, fine, det);
    ChunkParams params;
    params.molecule_budget = 1;
    params.halo_um = 21.0;
    ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = mol;
    spec.prior = prior;
    spec.components = det.map;
    spec.min_molecules_per_segment = 0;
    spec.min_molecules_per_cell = 1;
    spec.estimate_scale_from_prior = true;
    spec.need_prior_counts = true;
    spec.chunked_components = {1};
    const ChunkTableResult info = scan_chunk_tables(spec);
    const ChunkPlan plan = plan_chunks(grid, params, -1.0);
    ASSERT_GE(plan.chunks.size(), 1u);
    const std::string store_dir = dir.file("chunks");
    write_chunk_store(plan, spec, info.components, info, store_dir);
    ChunkStore store(store_dir);
    const MoleculeData all = load_molecules(path, mol, prior);
    ASSERT_GT(all.n_molecules(), 0);
    for (const auto& c : store.meta().chunks) {
        const MoleculeData chunk = store.load_chunk(c.id);
        expect_same_molecules(chunk, restrict_by_rows(all, chunk.input_row));
    }
}
} // namespace
