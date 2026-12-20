// Tests of prior-cell snapping (data_loading/chunks.h): eligible prior cells
// are core in exactly one chunk, the halo of a snapped cell is complete, and
// an empty prior keeps the plan unchanged.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/sections.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;

/// The tests' form of ChunkHaloProbe::chunks_near: whether (x, y) is in the
/// halo of chunk.
bool chunk_halo_contains(const ChunkPlan& plan, int chunk, double x, double y) {
    std::vector<int> near;
    ChunkHaloProbe(plan).chunks_near(x, y, near);
    return std::find(near.begin(), near.end(), chunk) != near.end();
}

/// A dense grid of prior cells: 8 x 8 cells on a 40 unit lattice, 100
/// molecules each with a Gaussian jitter, plus unassigned noise. The cells
/// straddle the 16 unit bins, so the geometric seams cannot pass between them.
struct CellTable {
    std::vector<double> x, y;
    std::vector<std::string> gene, prior;
    std::vector<std::int64_t> input_row;

    std::int64_t n_rows() const { return static_cast<std::int64_t>(x.size()); }
};

CellTable make_cell_table() {
    CellTable t;
    std::mt19937 rng(19);
    std::normal_distribution<double> jitter(0.0, 3.0);
    std::uniform_real_distribution<double> noise(0.0, 320.0);
    const char* genes[] = {"G1", "G2", "G3", "G4", "G5"};
    std::int64_t row = 0;
    for (int cj = 0; cj < 8; ++cj) {
        for (int ci = 0; ci < 8; ++ci) {
            const int id = 1 + ci + 8 * cj;
            const double cx = 20.0 + 40.0 * ci, cy = 20.0 + 40.0 * cj;
            for (int m = 0; m < 100; ++m) {
                t.x.push_back(cx + jitter(rng));
                t.y.push_back(cy + jitter(rng));
                t.gene.push_back(genes[(m + ci + cj) % 5]);
                t.prior.push_back(std::to_string(id));
                t.input_row.push_back(++row);
            }
        }
    }
    for (int m = 0; m < 400; ++m) {
        t.x.push_back(noise(rng));
        t.y.push_back(noise(rng));
        t.gene.push_back(genes[m % 5]);
        t.prior.push_back("0");
        t.input_row.push_back(++row);
    }
    return t;
}

std::string write_cell_table(const TempDir& dir, const CellTable& t) {
    const std::string path = dir.file("cells.csv");
    std::ofstream out(path);
    out.precision(17);
    out << "x,y,gene,prior\n";
    for (std::size_t i = 0; i < t.x.size(); ++i) {
        out << t.x[i] << "," << t.y[i] << "," << t.gene[i] << "," << t.prior[i] << "\n";
    }
    return path;
}

/// The grid, component map and table scan a run would build for the CSV.
struct Fixture {
    std::string path;
    ChunkGrid grid;
    SectionDetection det;
    ChunkScanSpec spec;
    ChunkTableResult tables;
    ChunkPlan plan;
    ChunkPriorInput cells;
};

Fixture make_fixture(const TempDir& dir, const CellTable& t) {
    Fixture f;
    f.path = write_cell_table(dir, t);
    f.spec.input = f.path;
    f.spec.molecules.min_molecules_per_gene = 1;
    f.spec.molecules.force_2d = true;
    f.spec.prior.type = PriorInputType::Column;
    f.spec.prior.column_name = "prior";
    f.spec.prior.unassigned_label = "0";
    f.spec.prior.min_molecules_per_segment = 0;
    f.spec.prior.estimate_scale_from_prior = true;
    f.spec.estimate_scale_from_prior = true;
    f.spec.min_molecules_per_segment = 0;
    f.spec.min_molecules_per_cell = 3;
    f.spec.need_prior_counts = true;
    f.spec.need_prior_cells = true;
    DatasetSummary summary;
    FineGrid fine;
    const SectionParams cparams;
    const DensityGrid density = scan_density_grid(f.path, f.spec.molecules, cparams, &summary, &fine);
    f.det = detect_sections(density, &fine, cparams);
    f.grid = chunk_grid_from_detection(density, f.det);
    f.spec.sections = f.det.map;
    f.spec.plan_grid = &f.grid;
    f.tables = scan_chunk_tables(f.spec);
    f.cells = collect_chunk_prior_cells(f.tables.sections,
                                        f.tables.unassigned_prior_rows);
    return f;
}

ChunkParams cell_params(const ChunkGrid& grid) {
    ChunkParams params;
    params.molecule_budget = 2000;
    // A target at half the budget: the seams of this fixture cut through the
    // gaps between cells and cross some of them, which is what the snapping
    // guarantee is about.
    params.target_molecules = 1000;
    params.row_budget = 0;
    params.halo_um = 40.0;
    params.chunk_every_section = true;
    return params;
}

// The prior-cell geometry of a scan that drops rows (--min-molecules-per-gene)
// equals the geometry of a scan of a table that never had them: the second pass
// of the dropped-row scan and the first pass of the reduced table walk the same
// rows in the same order. This is what lets the scan take one pass whenever
// nothing is dropped.
TEST(ChunkPriorCells, TheRescanGeometryMatchesAScanWithoutTheDroppedRows) {
    TempDir full_dir;
    TempDir reduced_dir;
    CellTable full = make_cell_table();
    // One molecule of a gene that --min-molecules-per-gene 2 drops (its count
    // is 1) in a cell that keeps all its counts otherwise.
    full.x.push_back(full.x[0] + 0.5);
    full.y.push_back(full.y[0] + 0.5);
    full.gene.push_back("RARE");
    full.prior.push_back(full.prior[0]);
    full.input_row.push_back(full.n_rows() + 1);
    CellTable reduced = full;
    reduced.x.pop_back(); reduced.y.pop_back(); reduced.gene.pop_back();
    reduced.prior.pop_back(); reduced.input_row.pop_back();
    const std::string full_path = full_dir.file("cells.csv");
    const std::string reduced_path = reduced_dir.file("cells.csv");
    for (const auto& write : {std::make_pair(full_path, &full),
                              std::make_pair(reduced_path, &reduced)}) {
        std::ofstream out(write.first);
        out.precision(17);
        out << "x,y,gene,prior\n";
        for (std::size_t i = 0; i < write.second->x.size(); ++i) {
            out << write.second->x[i] << "," << write.second->y[i] << ","
                << write.second->gene[i] << "," << write.second->prior[i] << "\n";
        }
    }
    // The grids come from the full table for both scans, so the component map
    // and the plan grid are identical; only the rows differ.
    DatasetSummary summary;
    FineGrid fine;
    const SectionParams cparams;
    const DensityGrid density = scan_density_grid(full_path, [&] {
        MoleculeInputOptions mol;
        mol.min_molecules_per_gene = 1;
        mol.force_2d = true;
        return mol;
    }(), cparams, &summary, &fine);
    const SectionDetection det = detect_sections(density, &fine, cparams);
    const ChunkGrid grid = chunk_grid_from_detection(density, det);

    auto scan = [&](const std::string& path, std::int64_t min_genes) {
        ChunkScanSpec spec;
        spec.input = path;
        spec.molecules.min_molecules_per_gene = min_genes;
        spec.molecules.force_2d = true;
        spec.prior.type = PriorInputType::Column;
        spec.prior.column_name = "prior";
        spec.prior.unassigned_label = "0";
        spec.prior.min_molecules_per_segment = 0;
        spec.prior.estimate_scale_from_prior = true;
        spec.estimate_scale_from_prior = true;
        spec.min_molecules_per_segment = 0;
        spec.min_molecules_per_cell = 3;
        spec.need_prior_counts = true;
        spec.need_prior_cells = true;
        spec.sections = det.map;
        spec.plan_grid = &grid;
        return scan_chunk_tables(spec);
    };
    const ChunkTableResult dropped = scan(full_path, 2);
    const ChunkTableResult reduced_scan = scan(reduced_path, 1);
    EXPECT_EQ(dropped.passes, 2);
    EXPECT_EQ(reduced_scan.passes, 1);
    ASSERT_EQ(dropped.sections.size(), reduced_scan.sections.size());
    for (std::size_t c = 0; c < dropped.sections.size(); ++c) {
        const auto& a = dropped.sections[c];
        const auto& b = reduced_scan.sections[c];
        EXPECT_EQ(a.gene_names, b.gene_names);
        EXPECT_EQ(a.gene_counts, b.gene_counts);
        EXPECT_TRUE(a.prior_geometry_set);
        EXPECT_TRUE(b.prior_geometry_set);
        EXPECT_EQ(a.prior_names, b.prior_names);
        EXPECT_EQ(a.prior_geometry.cx, b.prior_geometry.cx);
        EXPECT_EQ(a.prior_geometry.cy, b.prior_geometry.cy);
        EXPECT_EQ(a.prior_geometry.x_min, b.prior_geometry.x_min);
        EXPECT_EQ(a.prior_geometry.x_max, b.prior_geometry.x_max);
        EXPECT_EQ(a.prior_geometry.y_min, b.prior_geometry.y_min);
        EXPECT_EQ(a.prior_geometry.y_max, b.prior_geometry.y_max);
        EXPECT_EQ(a.prior_geometry.molecules, b.prior_geometry.molecules);
        EXPECT_EQ(a.prior_geometry.bins, b.prior_geometry.bins);
        EXPECT_EQ(a.prior_geometry.bin_counts, b.prior_geometry.bin_counts);
        EXPECT_EQ(a.prior_geometry.bin_offsets, b.prior_geometry.bin_offsets);
    }
    EXPECT_EQ(dropped.unassigned_prior_rows, reduced_scan.unassigned_prior_rows);
}

TEST(ChunkPriorCells, SnapsEligibleCellsWhole) {
    TempDir dir;
    const CellTable t = make_cell_table();
    Fixture f = make_fixture(dir, t);
    ASSERT_GT(f.cells.cells.size(), 0u);
    const ChunkParams params = cell_params(f.grid);
    f.plan = plan_chunks(f.grid, params, -1.0, &f.cells);
    ASSERT_GE(f.plan.chunks.size(), 4u);
    EXPECT_GT(f.plan.prior_stats.cells, 0);
    EXPECT_GT(f.plan.prior_stats.snapped, 0);
    EXPECT_GT(f.plan.prior_stats.crossed, 0);
    EXPECT_EQ(f.plan.prior_stats.snapped + f.plan.prior_stats.left_too_large +
                  f.plan.prior_stats.left_too_many_molecules +
                  f.plan.prior_stats.left_crossing_sections +
                  f.plan.prior_stats.left_no_molecules +
                  f.plan.prior_stats.left_no_chunk,
              f.plan.prior_stats.cells);
    for (const auto& r : f.plan.prior_results) {
        if (r.status != ChunkPriorStatus::Snapped) continue;
        ASSERT_GT(r.chunk, 0);
        ASSERT_LE(r.chunk, static_cast<int>(f.plan.chunks.size()));
    }
    // The store sees the same cell -> chunk map: every core row of an
    // eligible prior cell is in exactly one chunk.
    const std::string store_dir = dir.file("chunks");
    const ChunkStoreMeta meta = write_chunk_store(f.plan, f.spec, f.tables, store_dir);
    std::unordered_map<int, std::set<int>> core_chunks;
    std::unordered_map<int, int> expected_chunk;
    for (const auto& r : f.plan.prior_results) {
        if (r.status != ChunkPriorStatus::Snapped) continue;
        const ChunkSectionTable& table = f.tables.sections[0];
        const int prior_id = table.prior_ids[static_cast<std::size_t>(r.prior_index)];
        EXPECT_GT(prior_id, 0);
        expected_chunk[prior_id] = r.chunk;
    }
    const ChunkStore prior_store(store_dir);
    for (const auto& c : meta.chunks) {
        ChunkRowStream stream(prior_store, c.id);
        while (stream.next()) {
            if (!stream.row().core) continue;
            const int prior = stream.row().prior;
            if (prior <= 0) continue;
            core_chunks[prior].insert(c.id);
        }
    }
    for (const auto& [prior, chunks] : core_chunks) {
        const auto it = expected_chunk.find(prior);
        if (it == expected_chunk.end()) continue;  // an ineligible cell
        EXPECT_EQ(chunks.size(), 1u) << "prior cell " << prior << " is core in "
                                     << chunks.size() << " chunks";
        if (chunks.size() == 1) EXPECT_EQ(*chunks.begin(), it->second);
    }
}

TEST(ChunkPriorCells, HaloCoversEverySnappedCore) {
    TempDir dir;
    const CellTable t = make_cell_table();
    Fixture f = make_fixture(dir, t);
    const ChunkParams params = cell_params(f.grid);
    f.plan = plan_chunks(f.grid, params, -1.0, &f.cells);
    ASSERT_GT(f.plan.prior_stats.snapped, 0);
    ASSERT_GT(f.plan.prior_stats.crossed, 0);
    const std::string store_dir = dir.file("chunks");
    const ChunkStoreMeta meta = write_chunk_store(f.plan, f.spec, f.tables, store_dir);
    const double h = f.plan.halo_um;

    // A spatial hash of every input molecule.
    struct Point {
        double x, y;
        std::int64_t row;
    };
    std::vector<Point> points;
    std::unordered_map<std::int64_t, std::size_t> index_of_row;
    for (std::size_t i = 0; i < t.x.size(); ++i) {
        points.push_back({t.x[i], t.y[i], t.input_row[i]});
        index_of_row.emplace(t.input_row[i], i);
    }
    std::unordered_map<std::int64_t, std::vector<std::size_t>> cells;
    auto key = [&](std::int64_t i, std::int64_t j) { return i * 1'000'003 + j; };
    for (std::size_t i = 0; i < points.size(); ++i) {
        cells[key(static_cast<std::int64_t>(std::floor(points[i].x / h)),
                  static_cast<std::int64_t>(std::floor(points[i].y / h)))].push_back(i);
    }

    const ChunkStore halo_store(store_dir);
    for (const auto& c : meta.chunks) {
        ChunkRowStream stream(halo_store, c.id);
        std::unordered_set<std::int64_t> present;
        std::vector<std::size_t> core;
        while (stream.next()) {
            present.insert(stream.row().input_row);
            if (stream.row().core) {
                const auto it = index_of_row.find(stream.row().input_row);
                ASSERT_NE(it, index_of_row.end());
                core.push_back(it->second);
            }
        }
        ASSERT_FALSE(core.empty());
        for (std::size_t k : core) {
            const std::int64_t ci = static_cast<std::int64_t>(std::floor(points[k].x / h));
            const std::int64_t cj = static_cast<std::int64_t>(std::floor(points[k].y / h));
            for (std::int64_t dj = -1; dj <= 1; ++dj) {
                for (std::int64_t di = -1; di <= 1; ++di) {
                    const auto it = cells.find(key(ci + di, cj + dj));
                    if (it == cells.end()) continue;
                    for (std::size_t j : it->second) {
                        const double dx = points[j].x - points[k].x;
                        const double dy = points[j].y - points[k].y;
                        if (dx * dx + dy * dy > h * h + 1e-9) continue;
                        EXPECT_TRUE(present.count(points[j].row) > 0)
                            << "chunk " << c.id << ": molecule " << points[j].row
                            << " is within h of core molecule " << points[k].row
                            << " but is neither core nor halo";
                    }
                }
            }
        }
    }
}

// The halo source of a snapped cell is its own extent, not one of its bins and
// not a point such as its centroid: a molecule next to the far end of the cell
// must be in the halo of the cell's chunk.
TEST(ChunkPriorCells, HaloSourceIsTheSnappedCellBoxNotItsCentroid) {
    ChunkPlan plan;
    plan.grid.bin_um = 16.0;
    plan.grid.origin_x = 0;
    plan.grid.origin_y = 0;
    plan.grid.nx = 16;
    plan.grid.ny = 12;
    const std::size_t n_bins =
        static_cast<std::size_t>(plan.grid.nx * plan.grid.ny);
    plan.grid.mass.assign(n_bins, 1);
    plan.grid.signal.assign(n_bins, 1);
    plan.grid.section.assign(n_bins, 1);
    plan.map.base_bin = plan.grid.bin_um;
    plan.map.origin_x = plan.grid.origin_x;
    plan.map.origin_y = plan.grid.origin_y;
    plan.map.nx = plan.grid.nx;
    plan.map.ny = plan.grid.ny;
    plan.map.n_chunks = 1;
    plan.map.labels.assign(n_bins, 0);  // no territory: the snapped box is the source
    plan.halo_um = 5.0;
    plan.halo_bins = static_cast<int>(std::ceil(plan.halo_um / plan.grid.bin_um)) + 1;
    plan.margin_bins = static_cast<int>(std::ceil(4.0 * plan.halo_um / plan.grid.bin_um));
    ChunkInfo info;
    info.id = 1;
    info.section = 1;
    plan.chunks.push_back(info);

    // One cell spanning x 100..120, y 100..101: bins (6..7, 6).
    ChunkHaloBox box;
    box.chunk = 1;
    box.box.x_min = 100.0;
    box.box.x_max = 120.0;
    box.box.y_min = 100.0;
    box.box.y_max = 101.0;
    plan.snapped_offsets.assign(n_bins + 1, 0);
    for (std::int64_t j = 6; j <= 6; ++j) {
        for (std::int64_t i = 6; i <= 7; ++i) {
            plan.snapped_offsets[static_cast<std::size_t>(j * plan.grid.nx + i) + 1]++;
        }
    }
    for (std::size_t b = 0; b < n_bins; ++b) {
        plan.snapped_offsets[b + 1] += plan.snapped_offsets[b];
    }
    plan.snapped_chunks.assign(
        static_cast<std::size_t>(plan.snapped_offsets.back()), 1);
    plan.snapped_boxes.assign(
        static_cast<std::size_t>(plan.snapped_offsets.back()), box);

    // Next to the right end of the cell, within the halo.
    EXPECT_TRUE(chunk_halo_contains(plan, 1, 119.5, 100.5));
    EXPECT_TRUE(chunk_halo_contains(plan, 1, 119.5, 104.5));
    // The centroid (110, 100.5) is 9.5 away: a source narrowed to it would
    // report the first point missing.
    EXPECT_FALSE(chunk_halo_contains(plan, 1, 119.5, 107.0));
}

TEST(ChunkPriorCells, PostSnapRowsStayWithinTheCap) {
    TempDir dir;
    const CellTable t = make_cell_table();
    Fixture f = make_fixture(dir, t);
    ChunkParams params = cell_params(f.grid);
    params.row_budget = 3000;
    f.plan = plan_chunks(f.grid, params, -1.0, &f.cells);
    ASSERT_FALSE(f.plan.chunks.empty());
    for (const auto& c : f.plan.chunks) {
        EXPECT_LE(c.core_molecules + c.halo_molecules, params.row_budget)
            << "chunk " << c.id << " after snapping";
    }
}

// PLAN3-1: the halo of a plan with a prior grows from occupied bins only, as
// without one. The seam lies in an empty strip whose bins finalize_plan labels
// as territory; a snapped cell deep inside the left chunk adds nothing near the
// seam, so the snapped plan's halo is the plain plan's.
TEST(ChunkPriorCells, SnappedPlanHaloGrowsFromOccupiedBinsOnly) {
    constexpr std::int64_t nx = 60, ny = 20;
    ChunkGrid g;
    g.bin_um = 16;
    g.nx = nx;
    g.ny = ny;
    g.mass.assign(static_cast<std::size_t>(nx * ny), 100);
    g.signal.assign(static_cast<std::size_t>(nx * ny), 50);
    g.section.assign(static_cast<std::size_t>(nx * ny), 1);
    // An empty strip of 4 bins (64 um) along the seam: wider than the halo
    // from the occupied bins, but each half of it is within the halo of the
    // other side's occupied bins.
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 28; i < 32; ++i) {
            g.mass[static_cast<std::size_t>(j * nx + i)] = 0;
            g.signal[static_cast<std::size_t>(j * nx + i)] = 0;
        }
    }
    ChunkParams params;
    params.molecule_budget = 60000;
    params.row_budget = 0;
    params.halo_um = 40.0;
    const ChunkPlan plain = plan_chunks(g, params, -1.0);
    ASSERT_EQ(plain.chunks.size(), 2u);
    const auto label = [&](std::int64_t i) {
        return plain.map.labels[static_cast<std::size_t>(10 * nx + i)];
    };
    ASSERT_NE(label(27), label(32)) << "the seam is not in the empty strip";
    for (const auto& c : plain.chunks) ASSERT_EQ(c.halo_molecules, 0) << "chunk " << c.id;

    // One small cell of 5 molecules in bin (5, 10).
    ChunkPriorInput prior;
    ChunkPriorCell cell;
    cell.section = 1;
    cell.molecules = 5;
    cell.x_min = 5 * 16 + 4.0;
    cell.x_max = 5 * 16 + 8.0;
    cell.y_min = 10 * 16 + 4.0;
    cell.y_max = 10 * 16 + 8.0;
    cell.cx = 5 * 16 + 6.0;
    cell.cy = 10 * 16 + 6.0;
    cell.bin_begin = 0;
    cell.bin_end = 1;
    prior.cells.push_back(cell);
    prior.bins.push_back(static_cast<std::int32_t>(10 * nx + 5));
    prior.bin_counts.push_back(5);
    const ChunkPlan snapped = plan_chunks(g, params, -1.0, &prior);
    ASSERT_EQ(snapped.prior_stats.snapped, 1);
    EXPECT_EQ(snapped.map, plain.map);
    EXPECT_EQ(snapped.near_other_chunk, plain.near_other_chunk);
    ASSERT_EQ(snapped.chunks.size(), plain.chunks.size());
    for (std::size_t i = 0; i < plain.chunks.size(); ++i) {
        EXPECT_EQ(snapped.chunks[i].core_molecules, plain.chunks[i].core_molecules) << i;
        EXPECT_EQ(snapped.chunks[i].halo_molecules, plain.chunks[i].halo_molecules) << i;
        EXPECT_EQ(snapped.chunks[i].halo_bins, plain.chunks[i].halo_bins) << i;
    }
}

TEST(ChunkPriorCells, EmptyPriorKeepsThePlanUnchanged) {
    TempDir dir;
    const CellTable t = make_cell_table();
    Fixture f = make_fixture(dir, t);
    const ChunkParams params = cell_params(f.grid);
    const ChunkPlan without = plan_chunks(f.grid, params, -1.0);
    const ChunkPriorInput empty;
    const ChunkPlan with = plan_chunks(f.grid, params, -1.0, &empty);
    EXPECT_EQ(without.map, with.map);
    EXPECT_EQ(without.near_other_chunk, with.near_other_chunk);
    EXPECT_EQ(without.snapped_offsets, with.snapped_offsets);
    EXPECT_EQ(without.snapped_chunks, with.snapped_chunks);
    EXPECT_EQ(without.snapped_boxes.size(), with.snapped_boxes.size());
    ASSERT_EQ(without.chunks.size(), with.chunks.size());
    for (std::size_t i = 0; i < without.chunks.size(); ++i) {
        EXPECT_EQ(without.chunks[i].core_molecules, with.chunks[i].core_molecules);
        EXPECT_EQ(without.chunks[i].halo_molecules, with.chunks[i].halo_molecules);
    }
    EXPECT_EQ(with.prior_stats.cells, 0);
    EXPECT_TRUE(with.prior_results.empty());
}

} // namespace
