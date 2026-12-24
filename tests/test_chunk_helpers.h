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
#include <map>
#include <random>
#include <string>
#include <vector>

#include "baysor/chunked/chunk_fits.h"
#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/sections.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"

#include "test_cov_helpers.h"

namespace baysor_test {

using namespace baysor;

/// Two tissue blobs `side` x `side` cells (40 molecules each), 240 um apart,
/// seed 7: the two-section fixture of the CLI tests (TESTA3-9: the copies in
/// test_chunk_cli.cpp and test_chunk_report.cpp, and the 3D twin).
/// `with_z` adds a z column of 25 distinct values, `extra_gene` gives some
/// molecules of the second blob the gene A0 (a gene only one section has).
inline std::string write_two_blobs(const TempDir& tmp, const std::string& name,
                                   int side = 10, bool with_z = false,
                                   bool extra_gene = false) {
    std::mt19937 rng(7);
    std::normal_distribution<double> jitter(0.0, 2.5);
    std::uniform_int_distribution<int> z_index(0, 24);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << (with_z ? "x,y,z,gene\n" : "x,y,gene\n");
    for (int blob = 0; blob < 2; ++blob) {
        const double x0 = 240.0 * blob;
        for (int cj = 0; cj < side; ++cj) {
            for (int ci = 0; ci < side; ++ci) {
                const int g0 = (ci + cj) % 2 == 0 ? 1 : 3;
                for (int m = 0; m < 40; ++m) {
                    f << x0 + ci * 12.0 + 6.0 + jitter(rng) << ','
                      << cj * 12.0 + 6.0 + jitter(rng) << ',';
                    if (with_z) f << 0.5 * static_cast<double>(z_index(rng)) << ',';
                    if (extra_gene && blob == 1 && m % 8 == 0) f << "A0\n";
                    else f << "G" << g0 << "\n";
                }
            }
        }
    }
    return tmp.file(name);
}

/// The fit options of the synthetic-store tests: the fixture's scale and a
/// small MRF (TESTA3-9: the copies in test_chunk_fits.cpp and
/// test_chunk_runner.cpp; the runner's tests turn `keep` and `ncv` off).
inline ChunkFitOptions fit_options(int nn_id) {
    ChunkFitOptions opts;
    opts.nn_id = nn_id;
    opts.prior_confidence = 0.2;
    opts.min_molecules_per_cell = 20;
    opts.min_molecules_per_gene = 1;
    opts.scale = 6.0;
    opts.scale_std = "25%";
    opts.log = false;
    return opts;
}

inline ChunkFitOptions mrf_fit_options(bool keep = true, bool ncv = true) {
    ChunkFitOptions opts = fit_options(10);
    opts.keep_probabilities = keep;
    opts.n_clusters = 4;
    opts.cluster_method = ClusterMethod::Mrf;
    opts.cluster_tolerance = 0.01;
    opts.cluster_mrf_weight = 1.0;
    opts.ncv = ncv;
    return opts;
}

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

/// Tissue sections of 8 x 8 cells on a 14-unit lattice, 150 apart: the cells
/// alternate between two types (genes A1-A3 and B1-B3) and the genes J1 and J2
/// are everywhere (8 % of the molecules). A second section also has the gene
/// A0, which shifts that section's gene ids. Columns x,y,gene,prior: the prior
/// is the lattice cell, but every 400th molecule has a label of its own.
/// `rename` replaces gene names in the written file.
inline std::string write_typed_sections(const TempDir& dir, const std::string& name,
                                        int n_sections = 2,
                                        const std::map<std::string, std::string>& rename = {}) {
    std::mt19937 rng(11);
    std::normal_distribution<double> jitter(0.0, 2.2);
    std::string text = "x,y,gene,prior\n";
    int molecule = 0, own_label = 100000;
    for (int section = 0; section < n_sections; ++section) {
        for (int cj = 0; cj < 8; ++cj) {
            for (int ci = 0; ci < 8; ++ci) {
                const std::string type = (ci + cj) % 2 == 0 ? "A" : "B";
                for (int m = 0; m < 40; ++m) {
                    const unsigned kind = rng() % 100;
                    std::string gene = type + std::to_string(1 + rng() % 3);
                    if (kind < 8) gene = kind < 4 ? "J1" : "J2";
                    else if (kind < 20 && section == 1 && type == "A") gene = "A0";
                    const auto it = rename.find(gene);
                    if (it != rename.end()) gene = it->second;
                    const int prior = ++molecule % 400 == 0 ? ++own_label
                                                            : 1 + ci + 8 * cj + 64 * section;
                    char buffer[160];
                    std::snprintf(buffer, sizeof(buffer), "%.10g,%.10g,%s,%d\n",
                                  262.0 * section + 14.0 * ci + 7.0 + jitter(rng),
                                  14.0 * cj + 7.0 + jitter(rng), gene.c_str(), prior);
                    text += buffer;
                }
            }
        }
    }
    return dir.write(name, text);
}

/// The config of a run over write_typed_sections: its sections apart and,
/// with `cut`, several chunks per section.
inline std::string typed_sections_config(const TempDir& dir, bool cut) {
    return dir.write(cut ? "cut.toml" : "whole.toml",
                     std::string("[sections]\ngap = 50\n") +
                         (cut ? "[chunks]\nmolecules = 1000\n" : ""));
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

/// Plan and write a chunk store for the one section of the CSV. `single_chunk`
/// uses a budget above the section's mass so the section stays one chunk.
/// `halo_um` larger than the section makes every halo cover the whole section.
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
    const SectionParams cparams;
    const DensityGrid density = scan_density_grid(fixture.csv, mol, cparams, &summary, &fine);
    const SectionDetection det = detect_sections(density, &fine, cparams);
    EXPECT_EQ(det.map.n_sections, 1);
    const ChunkGrid grid = chunk_grid_from_detection(density, det);
    ChunkParams params;
    const std::int64_t total_mass = std::accumulate(grid.mass.begin(), grid.mass.end(),
                                                    std::int64_t{0});
    params.molecule_budget = single_chunk ? total_mass : budget;
    params.chunk_every_section = true;
    params.halo_um = halo_um;
    ChunkScanSpec spec;
    spec.input = fixture.csv;
    spec.molecules = mol;
    spec.prior = prior;
    spec.sections = det.map;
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
