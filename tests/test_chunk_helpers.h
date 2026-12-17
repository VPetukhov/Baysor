// Shared fixtures of the chunk-store tests: a synthetic tissue CSV, the
// planner → store sequence that turns it into a ChunkStore, the loader
// options of the fixture and the small readers of the store files.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"

#include "test_cov_helpers.h"

namespace baysor_test {

using namespace baysor;

/// A CSV of cells on a jittered lattice plus a little uniform background.
/// `quantum` rounds the coordinates so that many molecules share one;
/// `n_isolated` adds molecules beside the tissue (glass) whose neighbourhoods
/// are wider than a chunk's halo.
inline std::string write_tissue(const TempDir& dir, int n_side, double step, double jitter,
                                int molecules_per_cell, unsigned seed, int n_gene_names = 7,
                                double quantum = 0.0, int n_isolated = 0) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> offset(0.0, jitter);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::vector<std::string> genes;
    for (int g = 0; g < n_gene_names; ++g) genes.push_back("G" + std::to_string(g + 1));
    std::vector<std::string> lines;
    lines.push_back("x,y,gene,prior");
    auto add = [&](double x, double y, int prior) {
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
    for (int i = 0; i < n_isolated; ++i) {
        add(-45.0 - 9.0 * static_cast<double>(i % 3),
            step * static_cast<double>(n_side) * (static_cast<double>(i) + 0.5) /
                static_cast<double>(n_isolated), 0);
    }
    std::string text;
    for (const auto& line : lines) text += line + "\n";
    return dir.write("molecules.csv", text);
}

/// A field of cells on a 20-unit lattice plus uniform ambient molecules;
/// `coincident_pairs` pairs of molecules share their coordinates exactly.
inline std::string write_field(const TempDir& tmp, const std::string& name, int nx, int ny,
                               unsigned seed, int n_ambient, int coincident_pairs = 0) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> jitter(0.0, 3.0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene\n";
    for (int cj = 0; cj < ny; ++cj) {
        for (int ci = 0; ci < nx; ++ci) {
            const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
            for (int m = 0; m < 40; ++m) {
                f << ci * 20.0 + 10.0 + jitter(rng) << ',' << cj * 20.0 + 10.0 + jitter(rng)
                  << ",G" << g0 + (u(rng) < 0.2 ? 1 : 0) << "\n";
            }
        }
    }
    for (int m = 0; m < n_ambient; ++m) {
        f << 20.0 * nx * u(rng) << ',' << 20.0 * ny * u(rng) << ",G"
          << (1 + static_cast<int>(4 * u(rng))) << "\n";
    }
    for (int pair = 0; pair < coincident_pairs; ++pair) {
        for (int copy = 0; copy < 2; ++copy) {
            f << 100.5 + 37.25 * pair << ',' << 100.5 + 21.5 * pair << ",G1\n";
        }
    }
    return tmp.file(name);
}

struct StoreFixture {
    std::string csv;
    std::string store;
    std::int64_t budget = 0;
    double halo_um = 0;
};

/// The loader options of the fixture molecules: the prior comes from the
/// `prior` column, three molecules per segment at least.
inline MoleculeInputOptions fixture_molecule_options(int min_molecules_per_gene = 1) {
    MoleculeInputOptions mol;
    mol.record_input_rows = true;
    mol.min_molecules_per_gene = min_molecules_per_gene;
    return mol;
}

inline PriorInputOptions fixture_prior_options() {
    PriorInputOptions prior;
    prior.type = PriorInputType::Column;
    prior.column_name = "prior";
    prior.min_molecules_per_segment = 3;
    return prior;
}

/// Plan and write a chunk store for the one piece of the CSV. `single_chunk`
/// uses a budget above the piece's mass so the piece stays one chunk.
/// `halo_um` larger than the piece makes every halo cover the whole piece.
inline StoreFixture build_store(const TempDir& dir, int n_side, double step, bool single_chunk,
                                double halo_um, std::int64_t budget,
                                int min_molecules_per_gene = 1, int n_gene_names = 7,
                                double quantum = 0.0, int n_isolated = 0,
                                bool with_prior = true) {
    StoreFixture fixture;
    fixture.csv = write_tissue(dir, n_side, step, 1.2, 12, 7u, n_gene_names, quantum, n_isolated);
    fixture.budget = budget;
    fixture.halo_um = halo_um;
    const MoleculeInputOptions mol = fixture_molecule_options(min_molecules_per_gene);
    PriorInputOptions prior;
    if (with_prior) prior = fixture_prior_options();
    DatasetSummary summary;
    FineGrid fine;
    const ComponentParams cparams;
    const DensityGrid density = scan_density_grid(fixture.csv, mol, cparams, &summary, &fine);
    const ComponentDetection det = detect_components(density, &fine, cparams);
    EXPECT_EQ(det.map.n_components, 1);
    const ChunkGrid grid = chunk_grid_from_detection(density, det);
    ChunkParams params;
    const std::int64_t total_mass = std::accumulate(grid.mass.begin(), grid.mass.end(),
                                                    std::int64_t{0});
    params.molecule_budget = single_chunk ? total_mass : budget;
    params.chunk_every_component = true;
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

/// The ids of the chunks of `store`, in plan order.
inline std::vector<int> chunk_ids(const ChunkStore& store) {
    std::vector<int> ids;
    for (const auto& chunk : store.meta().chunks) ids.push_back(chunk.id);
    return ids;
}

/// `n` values of `T` from the raw binary file `path`.
template<class T>
std::vector<T> read_binary(const std::string& path, std::int64_t n) {
    std::vector<T> out(static_cast<std::size_t>(n));
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(sizeof(T) * static_cast<std::size_t>(n)));
    EXPECT_TRUE(in.good()) << path;
    return out;
}

} // namespace baysor_test
