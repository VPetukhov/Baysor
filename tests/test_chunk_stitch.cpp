// Tests of the chunk stitcher (data_loading/chunk_stitch.h): the rules of
// notes/limited-memory/design.md §3.5 on synthetic label fields — every
// molecule gets one label, a matched cell appears once, two identical runs
// stitch to themselves, the result does not depend on the chunk order, and a
// corner processed by 3-4 chunks becomes one cell.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "baysor/data_loading/chunk_stitch.h"
#include "baysor/utils/thread_pool.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;

/// A synthetic problem: the cell tables of the chunks and the memberships of
/// every molecule.
struct Problem {
    int n_chunks = 2;
    std::vector<int> cells_per_chunk;
    /// (chunk, local cell) -> centroid.
    std::map<std::pair<int, int>, std::pair<double, double>> centroids;
    /// One entry per molecule: (chunk, local cell) for every chunk that
    /// processed it (cell 0 = that run called it noise). The core row's chunk
    /// is `owners[i]`.
    std::vector<std::vector<std::pair<int, int>>> members;
    std::vector<int> owners;
};

void add_molecule(Problem& p, int owner, std::vector<std::pair<int, int>> members) {
    p.owners.push_back(owner);
    p.members.push_back(std::move(members));
}

/// The chunk of a point for the two-chunk tests: the left half of the plane is
/// chunk 0, the right chunk 1 (centroids avoid x = 50).
int chunk_of_x(double x, double) { return x < 50.0 ? 0 : 1; }

/// The version index of a (chunk, local cell) pair.
std::int64_t version_of(const Problem& p, int chunk, int cell) {
    std::int64_t offset = 0;
    for (int c = 0; c < chunk; ++c) offset += p.cells_per_chunk[static_cast<std::size_t>(c)];
    return offset + (cell - 1);
}

/// Sets the members of a test molecule (the members are a fixed array now).
void set_members(StitchMolecule& m, const std::vector<std::pair<int, int>>& members) {
    m.n = static_cast<int>(members.size());
    std::copy(members.begin(), members.end(), m.members.begin());
}

StitchMolecule molecule_of(const Problem& p, std::size_t i) {
    StitchMolecule m;
    m.key = static_cast<std::int64_t>(i);
    m.owner = p.owners[i];
    set_members(m, p.members[i]);
    return m;
}

/// A molecule source over a vector: the tests' rows, restartable.
class VectorSource : public StitchMoleculeSource {
public:
    explicit VectorSource(std::vector<StitchMolecule> molecules)
        : molecules_(std::move(molecules)) {}
    bool next(StitchMolecule* molecule) override {
        if (at_ >= molecules_.size()) return false;
        *molecule = molecules_[at_++];
        return true;
    }
    void restart() override { at_ = 0; }

private:
    std::vector<StitchMolecule> molecules_;
    std::size_t at_ = 0;
};

StitchLabeling run_stitch(const Problem& p,
                          const std::function<int(double, double)>& chunk_of,
                          StitchRules rules = {}) {
    std::vector<StitchVersion> versions;
    for (int c = 0; c < p.n_chunks; ++c) {
        for (int cell = 1; cell <= p.cells_per_chunk[static_cast<std::size_t>(c)]; ++cell) {
            const auto [x, y] = p.centroids.at({c, cell});
            StitchVersion v;
            v.chunk = c;
            v.cell = cell;
            v.x = x;
            v.y = y;
            std::int64_t size = 0;
            for (const auto& mol : p.members) {
                for (const auto& member : mol) {
                    if (member.first == c && member.second == cell) ++size;
                }
            }
            v.size = size;
            versions.push_back(v);
        }
    }
    std::vector<StitchMolecule> molecules;
    molecules.reserve(p.members.size());
    for (std::size_t i = 0; i < p.members.size(); ++i) molecules.push_back(molecule_of(p, i));
    VectorSource source(std::move(molecules));
    return stitch_labeling(versions, p.n_chunks, source, chunk_of, rules);
}

/// The final label of every molecule (which the store's `.fin` holds).
std::vector<std::int32_t> molecule_labels(const Problem& p, const StitchLabeling& l) {
    std::vector<std::int32_t> labels;
    for (std::size_t i = 0; i < p.members.size(); ++i) {
        labels.push_back(stitch_molecule_label(l, molecule_of(p, i)));
    }
    return labels;
}

/// The molecules whose final cell is not their owner's own version's cell.
std::int64_t translated_molecules(const Problem& p, const StitchLabeling& l,
                                  const std::vector<std::int32_t>& labels) {
    std::int64_t n = 0;
    for (std::size_t i = 0; i < p.members.size(); ++i) {
        int cell = 0;
        for (const auto& member : p.members[i]) {
            if (member.first == p.owners[i]) cell = member.second;
        }
        if (cell <= 0) continue;
        const std::int32_t own = l.version_global[static_cast<std::size_t>(
            version_of(p, p.owners[i], cell))];
        if (labels[i] > 0 && labels[i] != own) ++n;
    }
    return n;
}

/// The sets of molecules of the cells plus the noise set: two labellings are
/// the same stitch when their partitions are equal (ids may differ).
std::set<std::vector<std::int64_t>> partition_of(const std::vector<std::int32_t>& labels) {
    std::set<std::vector<std::int64_t>> out;
    std::map<std::int32_t, std::vector<std::int64_t>> by_cell;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        by_cell[labels[i]].push_back(static_cast<std::int64_t>(i));
    }
    for (auto& [cell, mols] : by_cell) out.insert(mols);
    return out;
}

// ---------------------------------------------------------------------------
// A two-chunk field: a cell split across the seam, a cell seen in both runs
// from its own core and the neighbour's halo, and noise.
// ---------------------------------------------------------------------------

Problem two_chunk_problem() {
    Problem p;
    p.n_chunks = 2;
    p.cells_per_chunk = {2, 2};
    p.centroids[{0, 1}] = {40.0, 20.0};
    p.centroids[{0, 2}] = {10.0, 20.0};
    p.centroids[{1, 1}] = {60.0, 20.0};
    p.centroids[{1, 2}] = {10.0, 20.0};
    // The split cell: 80 molecules, chunk 0 sees 0..79, chunk 1 sees 20..99;
    // the Jaccard index on the shared 60 molecules is 60 / (80 + 80 - 60) = 0.6.
    for (int i = 0; i < 80; ++i) add_molecule(p, 0, {{0, 1}});
    for (int i = 20; i < 100; ++i) {
        if (i < 80) p.members[static_cast<std::size_t>(i)].push_back({1, 1});
        else add_molecule(p, 1, {{1, 1}});
    }
    // A cell wholly in chunk 0's core, which chunk 1 also processes in its
    // halo with the same molecules (its own cell 2).
    for (int i = 0; i < 30; ++i) add_molecule(p, 0, {{0, 2}, {1, 2}});
    // Two noise molecules: one is noise in both runs, one is noise in chunk 0
    // and part of chunk 1's cell 1.
    add_molecule(p, 0, {{0, 0}, {1, 0}});
    add_molecule(p, 0, {{0, 0}, {1, 1}});
    return p;
}

TEST(ChunkStitch, TwoChunksGlueASplitCellAndKeepTheHaloCellOnce) {
    const Problem p = two_chunk_problem();
    const StitchLabeling l = run_stitch(p, chunk_of_x);
    EXPECT_EQ(l.n_cells, 2);
    const std::vector<std::int32_t> labels = molecule_labels(p, l);
    // The split cell's halves share one label.
    EXPECT_GT(labels[0], 0);
    EXPECT_EQ(labels[0], labels[99]);
    // The group's mean centroid (50, 20) is in chunk 1, so chunk 1's version
    // of the split cell is kept and chunk 0's is translated, not dropped.
    EXPECT_EQ(labels[0], l.version_global[static_cast<std::size_t>(version_of(p, 1, 1))]);
    // The halo cell is one cell (chunk 0's version is kept: its home is 0).
    EXPECT_GT(labels[100], 0);
    EXPECT_EQ(labels[100], labels[129]);
    EXPECT_NE(labels[100], labels[0]);
    // The noise molecules stay noise; a molecule its owner called noise is not
    // rescued by another run.
    EXPECT_EQ(labels[130], 0);
    EXPECT_EQ(labels[131], 0);
    // The partition: 3 cells (100 + 30 + ... molecules) and the noise.
    const auto part = partition_of(labels);
    std::size_t largest = 0;
    for (const auto& mols : part) largest = std::max(largest, mols.size());
    EXPECT_EQ(largest, 100u);
    EXPECT_EQ(part.size(), 3u);  // 2 cells + noise
    // Two mutual best pairs: the split cell and the halo cell.
    EXPECT_EQ(l.diag.matched_pairs, 2);
    EXPECT_EQ(translated_molecules(p, l, labels), 80);  // the non-kept split-cell version
    // Every matched cell appears once: no molecule has a label of a version
    // that is not kept.
    std::set<std::int32_t> kept;
    for (std::size_t v = 0; v < l.version_global.size(); ++v) {
        if (l.version_global[v] > 0) kept.insert(l.version_global[v]);
    }
    EXPECT_EQ(kept.size(), 2u);
    for (std::int32_t label : labels) {
        if (label > 0) EXPECT_TRUE(kept.count(label) == 1);
    }
}

TEST(ChunkStitch, TwoIdenticalRunsStitchToThemselves) {
    // Both chunks process the same six cells with the same molecules, and each
    // run numbers the cells the same way.
    Problem p;
    p.n_chunks = 2;
    p.cells_per_chunk = {6, 6};
    for (int c = 0; c < 2; ++c) {
        for (int cell = 1; cell <= 6; ++cell) {
            p.centroids[{c, cell}] = {10.0 + 10.0 * (cell - 1), 20.0};
        }
    }
    for (int cell = 1; cell <= 6; ++cell) {
        for (int m = 0; m < 20; ++m) add_molecule(p, cell % 2, {{0, cell}, {1, cell}});
    }
    const StitchLabeling l = run_stitch(p, chunk_of_x);
    EXPECT_EQ(l.n_cells, 6);
    EXPECT_EQ(l.diag.matched_versions, 12);
    const std::vector<std::int32_t> labels = molecule_labels(p, l);
    for (int cell = 1; cell <= 6; ++cell) {
        for (int m = 0; m < 20; ++m) {
            const std::size_t i = static_cast<std::size_t>((cell - 1) * 20 + m);
            EXPECT_EQ(labels[i], labels[static_cast<std::size_t>(cell * 20 - 20)]) << "cell " << cell;
        }
    }
    EXPECT_EQ(partition_of(labels).size(), 6u);
    // Every molecule keeps its own run's cell (the kept version may be the
    // chunk-0 or the chunk-1 one, depending on where the cell's centre is).
    for (int cell = 1; cell <= 6; ++cell) {
        EXPECT_EQ(labels[static_cast<std::size_t>((cell - 1) * 20)],
                  l.version_final[static_cast<std::size_t>(version_of(p, 0, cell))]);
        EXPECT_EQ(labels[static_cast<std::size_t>((cell - 1) * 20)],
                  l.version_final[static_cast<std::size_t>(version_of(p, 1, cell))]);
    }
}

TEST(ChunkStitch, ResultIsIndependentOfTheChunkOrder) {
    const Problem p = two_chunk_problem();
    const StitchLabeling a = run_stitch(p, chunk_of_x);
    // The same problem with the chunk numbers swapped (and the chunk_of map
    // with them).
    Problem q = p;
    std::swap(q.cells_per_chunk[0], q.cells_per_chunk[1]);
    std::map<std::pair<int, int>, std::pair<double, double>> swapped;
    for (const auto& [key, value] : q.centroids) swapped[{1 - key.first, key.second}] = value;
    q.centroids = swapped;
    for (auto& mol : q.members) {
        for (auto& member : mol) member.first = 1 - member.first;
    }
    for (auto& owner : q.owners) owner = 1 - owner;
    const StitchLabeling b = run_stitch(q, [](double x, double) { return x < 50.0 ? 1 : 0; });
    EXPECT_EQ(a.n_cells, b.n_cells);
    EXPECT_EQ(a.diag.matched_pairs, b.diag.matched_pairs);
    EXPECT_EQ(partition_of(molecule_labels(p, a)), partition_of(molecule_labels(q, b)));
}

TEST(ChunkStitch, CornerOfFourChunksBecomesOneCell) {
    // Four chunks meet at the corner (50, 50); a cell at the corner is
    // processed by all four, with identical versions.
    Problem p;
    p.n_chunks = 4;
    p.cells_per_chunk = {1, 1, 1, 1};
    p.centroids[{0, 1}] = {49.0, 49.0};
    p.centroids[{1, 1}] = {51.0, 49.0};
    p.centroids[{2, 1}] = {49.0, 51.0};
    p.centroids[{3, 1}] = {51.0, 51.0};
    for (int m = 0; m < 60; ++m) add_molecule(p, 0, {{0, 1}, {1, 1}, {2, 1}, {3, 1}});
    const auto chunk_of = [](double x, double y) {
        return (x < 50.0 ? 0 : 1) + (y < 50.0 ? 0 : 2);
    };
    const StitchLabeling l = run_stitch(p, chunk_of);
    EXPECT_EQ(l.n_cells, 1);
    EXPECT_EQ(l.diag.matched_versions, 4);
    // The group's mean centroid (50, 50) is in chunk 3; that version is kept.
    EXPECT_EQ(l.version_global[static_cast<std::size_t>(version_of(p, 3, 1))], 1);
    for (const auto& label : molecule_labels(p, l)) EXPECT_EQ(label, 1);

    // Three chunks at one point: also one cell.
    Problem t;
    t.n_chunks = 3;
    t.cells_per_chunk = {1, 1, 1};
    t.centroids[{0, 1}] = {49.0, 40.0};
    t.centroids[{1, 1}] = {51.0, 40.0};
    t.centroids[{2, 1}] = {40.0, 60.0};
    for (int m = 0; m < 60; ++m) add_molecule(t, 0, {{0, 1}, {1, 1}, {2, 1}});
    const auto chunk_of_three = [](double x, double y) {
        if (y >= 50.0) return 2;
        return x < 50.0 ? 0 : 1;
    };
    const StitchLabeling lt = run_stitch(t, chunk_of_three);
    EXPECT_EQ(lt.n_cells, 1);
    EXPECT_EQ(lt.diag.matched_versions, 3);
}

TEST(ChunkStitch, EveryMoleculeOneLabelAndEveryCellOnce) {
    // A synthetic field of three chunks: 40 cells in three bands, every chunk
    // that sees a cell sees all its molecules, and 5 % of the molecules are
    // ambient noise in every run.
    constexpr int kChunks = 3;
    constexpr int kCells = 40;
    constexpr int kPerCell = 75;
    Problem p;
    p.n_chunks = kChunks;
    p.cells_per_chunk.assign(kChunks, 0);
    std::vector<std::vector<int>> cells_of_chunk(kChunks);
    std::vector<std::pair<double, double>> centroid(kCells);
    std::vector<int> home(kCells);
    for (int cell = 0; cell < kCells; ++cell) {
        centroid[static_cast<std::size_t>(cell)] = {10.0 + 15.0 * cell, 20.0 + 10.0 * (cell % 3)};
        home[static_cast<std::size_t>(cell)] =
            std::min(kChunks - 1, static_cast<int>(centroid[static_cast<std::size_t>(cell)].first / 200.0));
    }
    std::vector<std::array<int, kChunks>> version(static_cast<std::size_t>(kCells));
    for (auto& v : version) v.fill(0);
    for (int c = 0; c < kChunks; ++c) {
        for (int cell = 0; cell < kCells; ++cell) {
            if (std::abs(home[static_cast<std::size_t>(cell)] - c) > 1) continue;
            cells_of_chunk[static_cast<std::size_t>(c)].push_back(cell);
            version[static_cast<std::size_t>(cell)][static_cast<std::size_t>(c)] =
                static_cast<int>(cells_of_chunk[static_cast<std::size_t>(c)].size());
        }
    }
    for (int c = 0; c < kChunks; ++c) {
        p.cells_per_chunk[static_cast<std::size_t>(c)] =
            static_cast<int>(cells_of_chunk[static_cast<std::size_t>(c)].size());
        for (std::size_t i = 0; i < cells_of_chunk[static_cast<std::size_t>(c)].size(); ++i) {
            const int cell = cells_of_chunk[static_cast<std::size_t>(c)][i];
            p.centroids[{c, static_cast<int>(i) + 1}] = centroid[static_cast<std::size_t>(cell)];
        }
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::vector<int> truth;
    for (int cell = 0; cell < kCells; ++cell) {
        for (int m = 0; m < kPerCell; ++m) {
            std::vector<std::pair<int, int>> members;
            int owner = -1;
            for (int c = 0; c < kChunks; ++c) {
                const int v = version[static_cast<std::size_t>(cell)][static_cast<std::size_t>(c)];
                if (v > 0) {
                    members.emplace_back(c, v);
                    if (owner < 0) owner = c;
                }
            }
            if (unif(rng) < 0.05) {
                for (auto& member : members) member.second = 0;
            }
            add_molecule(p, owner, members);
            truth.push_back(cell);
        }
    }
    const auto chunk_of = [](double x, double) {
        return std::max(0, std::min(2, static_cast<int>(x / 200.0)));
    };
    const StitchLabeling l = run_stitch(p, chunk_of, StitchRules{0.5});
    const std::vector<std::int32_t> labels = molecule_labels(p, l);
    // Every label is in range and every kept cell has molecules.
    std::set<std::int32_t> used;
    for (std::int32_t label : labels) {
        EXPECT_GE(label, 0);
        EXPECT_LE(label, l.n_cells);
        if (label > 0) used.insert(label);
    }
    EXPECT_EQ(static_cast<int>(used.size()), l.n_cells);
    // Every physical cell appears once: most of its molecules share a label.
    int cells_found_once = 0;
    for (int cell = 0; cell < kCells; ++cell) {
        std::map<std::int32_t, int> counts;
        for (int m = 0; m < kPerCell; ++m) {
            counts[labels[static_cast<std::size_t>(cell * kPerCell + m)]]++;
        }
        int best_count = 0;
        for (const auto& [label, count] : counts) {
            if (label > 0) best_count = std::max(best_count, count);
        }
        if (best_count > kPerCell / 2) ++cells_found_once;
    }
    EXPECT_EQ(cells_found_once, kCells);
    // A cell owns a set of molecules, not several: no two kept cells share a
    // molecule (the labels are a function of the molecule).
    std::map<std::int32_t, int> sizes;
    for (std::int32_t label : labels) if (label > 0) ++sizes[label];
    std::int64_t total = 0;
    for (const auto& [label, n] : sizes) total += n;
    EXPECT_EQ(total, std::count_if(labels.begin(), labels.end(),
                                   [](std::int32_t x) { return x > 0; }));
}

TEST(ChunkStitch, TheFallbackTakesAnotherRunsKeptCell) {
    // Chunk 0's cell 1 lives mostly across the seam (centroid in chunk 1) and
    // matches nothing: chunk 1 splits its molecules between two cells, one of
    // which prefers another chunk-0 cell, so neither is its mutual best. Its
    // molecules are rescued from the kept cell another run assigned them to;
    // the ones assigned to a dropped version become noise.
    Problem p;
    p.n_chunks = 2;
    p.cells_per_chunk = {2, 2};
    p.centroids[{0, 1}] = {60.0, 20.0};   // home 1 -> not kept
    p.centroids[{0, 2}] = {40.0, 10.0};   // home 0 -> kept
    p.centroids[{1, 1}] = {20.0, 10.0};   // X1, translated to cell 2
    p.centroids[{1, 2}] = {20.0, 20.0};   // X2, home 0, unmatched -> dropped
    // cell 1: 10 molecules; chunk 1 assigns 6 to X1 and 4 to X2.
    for (int m = 0; m < 6; ++m) add_molecule(p, 0, {{0, 1}, {1, 1}});
    for (int m = 6; m < 10; ++m) add_molecule(p, 0, {{0, 1}, {1, 2}});
    // cell 2: 40 molecules, all also in X1 (so X1's best partner is cell 2).
    for (int m = 0; m < 40; ++m) add_molecule(p, 0, {{0, 2}, {1, 1}});
    // The two chunk-1 cells also hold molecules only their own run sees.
    for (int m = 0; m < 10; ++m) add_molecule(p, 1, {{1, 1}});
    for (int m = 0; m < 20; ++m) add_molecule(p, 1, {{1, 2}});
    const StitchLabeling l = run_stitch(p, chunk_of_x);
    EXPECT_EQ(l.version_final[static_cast<std::size_t>(version_of(p, 0, 1))], 0);
    EXPECT_EQ(l.n_cells, 1);
    const std::vector<std::int32_t> labels = molecule_labels(p, l);
    const std::int32_t cell2 = l.version_global[static_cast<std::size_t>(version_of(p, 0, 2))];
    EXPECT_GT(cell2, 0);
    // The 6 molecules chunk 1 gave X1 take X1's group's kept cell (cell 2).
    for (int m = 0; m < 6; ++m) EXPECT_EQ(labels[static_cast<std::size_t>(m)], cell2);
    // The 4 molecules chunk 1 gave the dropped X2 have no kept cell.
    for (int m = 6; m < 10; ++m) EXPECT_EQ(labels[static_cast<std::size_t>(m)], 0);
}

TEST(ChunkStitch, TheFallbackTakesTheLargestKeptCell) {
    // The molecule-label rule when two runs offer kept cells of different
    // sizes: the larger one wins. (Built from a hand-made labelling: the
    // matching itself is covered above.)
    StitchLabeling l;
    l.n_cells = 3;
    l.version_offsets = {0, 2, 3};          // chunk 0: 2 cells, chunk 1: 1
    l.version_final = {1, 0, 2};            // chunk 0 cell 1 -> 1; cell 1 keeps 1, cell 2 keeps 2
    l.version_global = {1, 0, 2};
    l.global_size = {10, 100};
    StitchMolecule m;
    m.owner = 0;
    set_members(m, {{0, 1}, {1, 1}});
    // The owner's version is kept: its own label, whatever the other run says.
    EXPECT_EQ(stitch_molecule_label(l, m), 1);
    // The owner's version has no kept cell: the other run's kept cell is used.
    l.version_final[0] = 0;
    l.version_global[0] = 0;
    EXPECT_EQ(stitch_molecule_label(l, m), 2);
    // A noise owner (cell 0) is not rescued.
    set_members(m, {{0, 0}, {1, 1}});
    EXPECT_EQ(stitch_molecule_label(l, m), 0);
    // With two candidates, the larger kept cell wins: global 1 keeps 100
    // molecules, global 2 keeps 30.
    l.n_cells = 2;
    l.version_offsets = {0, 2, 3, 4};
    l.version_final = {0, 0, 1, 2};
    l.version_global = {0, 0, 1, 2};
    l.global_size = {100, 30};
    m.owner = 0;
    set_members(m, {{0, 1}, {1, 1}, {2, 1}});
    EXPECT_EQ(stitch_molecule_label(l, m), 1);
    // ... and the other one when it is larger.
    l.global_size = {10, 300};
    EXPECT_EQ(stitch_molecule_label(l, m), 2);
}

TEST(ChunkStitch, AnUnmatchedVersionWhoseHomeIsItsOwnChunkIsKept) {
    // Two chunks, one cell each, no molecule in common: both cells are kept
    // (each home is its own chunk) and every molecule has a label.
    Problem p;
    p.n_chunks = 2;
    p.cells_per_chunk = {1, 1};
    p.centroids[{0, 1}] = {10.0, 20.0};
    p.centroids[{1, 1}] = {90.0, 20.0};
    for (int m = 0; m < 20; ++m) add_molecule(p, 0, {{0, 1}});
    for (int m = 0; m < 30; ++m) add_molecule(p, 1, {{1, 1}});
    const StitchLabeling l = run_stitch(p, chunk_of_x);
    EXPECT_EQ(l.n_cells, 2);
    EXPECT_EQ(l.diag.matched_versions, 0);
    const std::vector<std::int32_t> labels = molecule_labels(p, l);
    EXPECT_EQ(labels[0], 1);
    EXPECT_EQ(labels[20], 2);
    // And the opposite: a version whose home is another chunk and which
    // matches nothing is dropped (and its molecules, which no other run saw,
    // become noise). Chunk 1's own cell keeps its 5 molecules.
    Problem q;
    q.n_chunks = 2;
    q.cells_per_chunk = {1, 1};
    q.centroids[{0, 1}] = {60.0, 20.0};   // home 1 -> not kept
    q.centroids[{1, 1}] = {90.0, 20.0};   // home 1 -> kept
    for (int m = 0; m < 20; ++m) add_molecule(q, 0, {{0, 1}});
    for (int m = 0; m < 5; ++m) add_molecule(q, 1, {{1, 1}});
    const StitchLabeling ql = run_stitch(q, chunk_of_x);
    EXPECT_EQ(ql.n_cells, 1);
    EXPECT_EQ(ql.diag.unmatched_versions, 1);
    const std::vector<std::int32_t> qlabels = molecule_labels(q, ql);
    for (int m = 0; m < 20; ++m) EXPECT_EQ(qlabels[static_cast<std::size_t>(m)], 0);
    for (int m = 20; m < 25; ++m) EXPECT_EQ(qlabels[static_cast<std::size_t>(m)], 1);
}

// The version groups of a large field: the group loop was O(versions x groups)
// before (a 58-minute share of the whole-kidney stitch), it now walks one
// bucket list and runs the per-group work in parallel. The result must not
// depend on the thread count, and every version must end in its group's
// representative.
// CHUNKOUT-2: a kept version none of whose molecules ends in it (here all its rows are halo
// rows that their own chunk called noise) gets no number, and the numbers stay consecutive.
TEST(ChunkStitch, AKeptVersionWithoutMoleculesGetsNoNumber) {
    Problem p;
    p.n_chunks = 2;
    p.cells_per_chunk = {2, 1};
    p.centroids[{0, 1}] = {10.0, 20.0};  // the empty one
    p.centroids[{0, 2}] = {20.0, 20.0};
    p.centroids[{1, 1}] = {60.0, 20.0};
    for (int i = 0; i < 5; ++i) add_molecule(p, 1, {{0, 1}, {1, 0}});
    for (int i = 0; i < 10; ++i) add_molecule(p, 0, {{0, 2}});
    for (int i = 0; i < 10; ++i) add_molecule(p, 1, {{1, 1}});
    const StitchLabeling l = run_stitch(p, chunk_of_x);
    EXPECT_EQ(l.n_cells, 2);
    EXPECT_EQ(l.diag.kept_cells, 2);
    EXPECT_EQ(l.diag.empty_cells, 1);
    EXPECT_EQ(l.version_global[static_cast<std::size_t>(version_of(p, 0, 1))], 0);
    EXPECT_EQ(l.version_global[static_cast<std::size_t>(version_of(p, 0, 2))], 1);
    EXPECT_EQ(l.version_global[static_cast<std::size_t>(version_of(p, 1, 1))], 2);
    ASSERT_EQ(l.global_size.size(), 2u);
    EXPECT_EQ(l.global_size[0], 10);
    EXPECT_EQ(l.global_chunk, (std::vector<std::int32_t>{0, 1}));
    const std::vector<std::int32_t> labels = molecule_labels(p, l);
    for (int i = 0; i < 5; ++i) EXPECT_EQ(labels[static_cast<std::size_t>(i)], 0);
    for (int i = 5; i < 15; ++i) EXPECT_EQ(labels[static_cast<std::size_t>(i)], 1);
    for (int i = 15; i < 25; ++i) EXPECT_EQ(labels[static_cast<std::size_t>(i)], 2);
    // Every numbered cell has a molecule the run of its keeper processed.
    std::set<std::int32_t> used(labels.begin(), labels.end());
    used.erase(0);
    EXPECT_EQ(used.size(), static_cast<std::size_t>(l.n_cells));
}

// RUNNER-2: a centroid that the plan puts in no chunk (a hole in the tissue, a bin of another
// piece) stopped the whole run after every chunk had been segmented.
int chunk_of_left_half(double x, double) { return x < 100.0 ? (x < 50.0 ? 0 : 1) : -1; }

TEST(ChunkStitch, AnUnmatchedVersionOutsideThePlanIsKeptByItsOwnRun) {
    Problem p;
    p.n_chunks = 2;
    p.cells_per_chunk = {2, 0};
    p.centroids[{0, 1}] = {10.0, 20.0};
    p.centroids[{0, 2}] = {500.0, 20.0};  // in no chunk
    for (int i = 0; i < 10; ++i) add_molecule(p, 0, {{0, 1}});
    for (int i = 0; i < 10; ++i) add_molecule(p, 0, {{0, 2}});
    const StitchLabeling l = run_stitch(p, chunk_of_left_half);
    EXPECT_EQ(l.n_cells, 2);
    const std::vector<std::int32_t> labels = molecule_labels(p, l);
    EXPECT_GT(labels[0], 0);
    EXPECT_GT(labels[10], 0);
    EXPECT_NE(labels[0], labels[10]);
}

TEST(ChunkStitch, AMatchedPairWhoseMeanIsOutsideThePlanKeepsTheLargerVersion) {
    Problem p;
    p.n_chunks = 2;
    p.cells_per_chunk = {1, 1};
    p.centroids[{0, 1}] = {400.0, 20.0};
    p.centroids[{1, 1}] = {600.0, 20.0};
    for (int i = 0; i < 8; ++i) add_molecule(p, 0, {{0, 1}, {1, 1}});
    for (int i = 0; i < 2; ++i) add_molecule(p, 0, {{0, 1}});  // version (0, 1) is larger
    add_molecule(p, 1, {{1, 1}});
    const StitchLabeling l = run_stitch(p, chunk_of_left_half);
    EXPECT_EQ(l.n_cells, 1);
    EXPECT_EQ(l.diag.matched_pairs, 1);
    EXPECT_EQ(l.version_global[static_cast<std::size_t>(version_of(p, 0, 1))], 1);
    EXPECT_EQ(l.version_global[static_cast<std::size_t>(version_of(p, 1, 1))], 0);
    for (std::int32_t label : molecule_labels(p, l)) EXPECT_EQ(label, 1);
}

// RUNNER-3: the number of chunks is the caller's: a chunk without cells at the end of the piece
// used to leave the offsets of a molecule that it processed past the end of the table.
TEST(ChunkStitch, AChunkWithoutVersionsAtTheEndIsNotPastTheOffsets) {
    Problem p;
    p.n_chunks = 3;
    p.cells_per_chunk = {1, 1, 0};
    p.centroids[{0, 1}] = {10.0, 20.0};
    p.centroids[{1, 1}] = {60.0, 20.0};
    for (int i = 0; i < 10; ++i) add_molecule(p, 0, {{0, 1}});
    for (int i = 0; i < 10; ++i) add_molecule(p, 1, {{1, 1}, {2, 0}});  // chunk 3 calls it noise
    const StitchLabeling l = run_stitch(p, chunk_of_x);
    EXPECT_EQ(l.n_cells, 2);
    ASSERT_EQ(l.version_offsets.size(), 4u);
    EXPECT_EQ(l.version_offsets.back(), 2);
    const std::vector<std::int32_t> labels = molecule_labels(p, l);
    for (int i = 0; i < 10; ++i) EXPECT_EQ(labels[static_cast<std::size_t>(i)], 1);
    for (int i = 10; i < 20; ++i) EXPECT_EQ(labels[static_cast<std::size_t>(i)], 2);
}

TEST(ChunkStitch, ManyVersionsGroupDeterministicallyAcrossThreadCounts) {
    constexpr int kChunks = 8;
    constexpr int kCells = 2500;
    constexpr int kMatched = 250;   // matched cells per seam
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> jitter(-2.0, 2.0);
    std::vector<StitchVersion> versions;
    for (int c = 0; c < kChunks; ++c) {
        for (int cell = 1; cell <= kCells; ++cell) {
            StitchVersion v;
            v.chunk = c;
            v.cell = cell;
            v.x = 50.0 * static_cast<double>(c) + 10.0 * static_cast<double>(cell % 5) + jitter(rng);
            v.y = 20.0 + jitter(rng);
            v.size = 100;
            versions.push_back(v);
        }
    }
    auto version_index = [](int chunk, int cell) {
        return static_cast<std::size_t>(chunk) * kCells + static_cast<std::size_t>(cell - 1);
    };
    // Molecules: one core row per version, 60 shared by each matched pair of
    // cells (Jaccard 0.6 against the 40 unshared each keeps) and 30 seen by
    // four chunks at a corner.
    std::vector<std::vector<std::pair<int, int>>> molecules;
    molecules.reserve(versions.size() + 7 * kMatched * 60 + 30);
    for (std::size_t i = 0; i < versions.size(); ++i) {
        molecules.push_back({{versions[i].chunk, versions[i].cell}});
    }
    for (int c = 0; c + 1 < kChunks; ++c) {
        for (int cell = 1; cell <= kMatched; ++cell) {
            for (int m = 0; m < 60; ++m) molecules.push_back({{c, cell}, {c + 1, cell}});
        }
    }
    for (int m = 0; m < 30; ++m) {
        molecules.push_back({{0, 1}, {1, 1}, {2, 1}, {3, 1}});
    }
    const auto chunk_of = [](double x, double) {
        return std::clamp(static_cast<int>(x / 50.0), 0, kChunks - 1);
    };
    std::vector<StitchMolecule> rows;
    rows.reserve(molecules.size());
    for (std::size_t i = 0; i < molecules.size(); ++i) {
        StitchMolecule molecule;
        molecule.key = static_cast<std::int64_t>(i);
        set_members(molecule, molecules[i]);
        molecule.owner = molecules[i].front().first;
        rows.push_back(molecule);
    }
    const StitchRules rules;
    VectorSource source(rows);
    const StitchLabeling many = stitch_labeling(versions, kChunks, source, chunk_of, rules);
    StitchLabeling single;
    {
        baysor_test::PoolSizeGuard guard(1);
        source.restart();
        single = stitch_labeling(versions, kChunks, source, chunk_of, rules);
    }
    EXPECT_EQ(many.n_cells, single.n_cells);
    EXPECT_EQ(many.version_final, single.version_final);
    EXPECT_EQ(many.version_global, single.version_global);
    EXPECT_EQ(many.version_rep, single.version_rep);
    EXPECT_EQ(many.global_size, single.global_size);
    EXPECT_EQ(many.global_chunk, single.global_chunk);
    EXPECT_EQ(many.diag.groups, single.diag.groups);
    EXPECT_EQ(many.diag.matched_versions, single.diag.matched_versions);
    EXPECT_EQ(many.diag.unmatched_versions, single.diag.unmatched_versions);

    // The grouping's invariants: a version's final id is its representative's
    // kept id (0 when the representative is dropped), the matched count is the
    // number of versions in groups larger than one, and the kept ids are
    // consecutive in version order.
    const std::int64_t total = static_cast<std::int64_t>(versions.size());
    // A group's representative is -1 when its only version did not survive
    // (it matched nothing and its centroid is in another chunk); every such
    // group is a singleton, and all of them share the -1 key.
    std::map<std::int32_t, std::int64_t> group_sizes;
    std::int64_t unmatched = 0;
    for (std::int64_t i = 0; i < total; ++i) {
        const std::int32_t rep = many.version_rep[static_cast<std::size_t>(i)];
        if (rep < 0) {
            ++unmatched;
            continue;
        }
        ++group_sizes[rep];
    }
    std::int64_t matched_in_groups = 0;
    for (const auto& [rep, size] : group_sizes) {
        (void)rep;
        if (size > 1) matched_in_groups += size;
    }
    EXPECT_EQ(matched_in_groups, many.diag.matched_versions);
    EXPECT_EQ(unmatched, many.diag.unmatched_versions);
    EXPECT_EQ(static_cast<std::int64_t>(group_sizes.size()) + unmatched, many.diag.groups);
    std::int32_t expected_id = 0;
    for (std::int64_t i = 0; i < total; ++i) {
        const std::int32_t rep = many.version_rep[static_cast<std::size_t>(i)];
        if (rep < 0) {
            EXPECT_EQ(many.version_final[static_cast<std::size_t>(i)], 0) << i;
            continue;
        }
        EXPECT_EQ(many.version_rep[static_cast<std::size_t>(rep)], rep) << i;
        const std::int32_t global = many.version_global[static_cast<std::size_t>(rep)];
        EXPECT_EQ(many.version_final[static_cast<std::size_t>(i)], global) << i;
        if (global != 0 && static_cast<std::int64_t>(i) == rep) {
            EXPECT_EQ(global, ++expected_id) << i;
            EXPECT_EQ(many.global_size[static_cast<std::size_t>(global - 1)],
                      versions[static_cast<std::size_t>(rep)].size);
        }
    }
    EXPECT_EQ(expected_id, many.n_cells);
}

// The streaming label reader of the report's inset loader: the labels come
// row by row, and a file of another stitch or a truncated one is refused.
TEST(ChunkStitch, FinStreamReadsLabelsRowByRow) {
    TempDir tmp("fin_stream");
    const std::string path = tmp.file("chunk-1.fin");
    const std::vector<std::int32_t> labels = {3, 0, 7, 7, 1, 0};
    {
        std::ofstream out(path, std::ios::binary);
        ASSERT_TRUE(out);
        const char magic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'L', 'A', 'B', 'E', 'L', '\0'};
        const std::int32_t version = 1;
        const std::int64_t count = static_cast<std::int64_t>(labels.size());
        const std::uint64_t fingerprint = 42;
        out.write(magic, sizeof magic);
        out.write(reinterpret_cast<const char*>(&version), sizeof version);
        out.write(reinterpret_cast<const char*>(&count), sizeof count);
        out.write(reinterpret_cast<const char*>(&fingerprint), sizeof fingerprint);
        out.write(reinterpret_cast<const char*>(labels.data()),
                  static_cast<std::streamsize>(labels.size() * sizeof(std::int32_t)));
    }
    ChunkFinStream fin(path, 42);
    EXPECT_EQ(fin.rows(), 6);
    EXPECT_EQ(fin.fingerprint(), 42u);
    for (std::int32_t want : labels) EXPECT_EQ(fin.next(), want);
    EXPECT_THROW(fin.next(), std::runtime_error);  // no label past the last row
    // A file of another stitch is refused when a fingerprint is given.
    EXPECT_THROW(ChunkFinStream(path, 7), std::runtime_error);
}

// A microbenchmark of the version grouping, only with BAYSOR_STITCH_BENCH set:
// the old group collection (the O(versions x groups) scan the stitcher used)
// on a small version set, whose per-iteration rate extrapolates to the
// whole-kidney piece, and the current stitch on a kidney-sized set.
TEST(ChunkStitch, BenchmarkGroupsAtKidneyScale) {
    if (std::getenv("BAYSOR_STITCH_BENCH") == nullptr) GTEST_SKIP();
    const auto build_roots = [](int chunks, int cells) {
        const std::int64_t total = static_cast<std::int64_t>(chunks) * cells;
        std::vector<std::int32_t> parent(static_cast<std::size_t>(total));
        for (std::int64_t i = 0; i < total; ++i) {
            parent[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i);
        }
        std::mt19937 rng(17);
        std::uniform_int_distribution<std::int64_t> pick(0, total - 1);
        auto find = [&](std::int32_t i) {
            while (parent[static_cast<std::size_t>(i)] != i) {
                parent[static_cast<std::size_t>(i)] =
                    parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(i)])];
                i = parent[static_cast<std::size_t>(i)];
            }
            return i;
        };
        const int pairs = static_cast<int>(43196.0 * static_cast<double>(total) / 1902809.0);
        for (int pair = 0; pair < pairs; ++pair) {
            const std::int32_t a = find(static_cast<std::int32_t>(pick(rng)));
            const std::int32_t b = find(static_cast<std::int32_t>(pick(rng)));
            if (a != b) parent[static_cast<std::size_t>(a)] = b;
        }
        std::vector<std::int32_t> root(static_cast<std::size_t>(total));
        for (std::int64_t i = 0; i < total; ++i) {
            root[static_cast<std::size_t>(i)] = find(static_cast<std::int32_t>(i));
        }
        return root;
    };
    // The old group collection: every root scans all the versions.
    const std::vector<std::int32_t> small = build_roots(4, 25000);
    const auto t_old = std::chrono::steady_clock::now();
    std::int64_t n_groups = 0;
    std::vector<std::int64_t> members;
    for (std::int64_t r = 0; r < static_cast<std::int64_t>(small.size()); ++r) {
        if (small[static_cast<std::size_t>(r)] != r) continue;
        ++n_groups;
        members.clear();
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(small.size()); ++i) {
            if (small[static_cast<std::size_t>(i)] == r) members.push_back(i);
        }
    }
    const double old_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_old).count();
    const double old_ops = static_cast<double>(small.size()) * static_cast<double>(small.size());

    // The current stitch on the kidney's 14 x 136 k versions.
    constexpr int kChunks = 14;
    constexpr int kCells = 136000;
    std::mt19937 rng(19);
    std::uniform_real_distribution<double> jitter(-2.0, 2.0);
    std::vector<StitchVersion> versions;
    const std::int64_t total = static_cast<std::int64_t>(kChunks) * kCells;
    versions.reserve(static_cast<std::size_t>(total));
    for (std::int64_t i = 0; i < total; ++i) {
        StitchVersion v;
        v.chunk = static_cast<int>(i / kCells);
        v.cell = static_cast<int>(i % kCells) + 1;
        v.x = 300.0 * static_cast<double>(v.chunk) + 10.0 * static_cast<double>(v.cell % 5) +
              jitter(rng);
        v.y = 20.0 + jitter(rng);
        v.size = 100;
        versions.push_back(v);
    }
    const auto chunk_of = [](double x, double) {
        return std::clamp(static_cast<int>(x / 300.0), 0, kChunks - 1);
    };
    // One molecule per version, a core row of its own chunk: every version
    // holds a molecule of its keeper (the .seg cell table no longer counts the
    // core molecules per cell, the pass derives them from the molecules).
    std::vector<StitchMolecule> rows;
    rows.reserve(versions.size());
    for (const StitchVersion& v : versions) {
        StitchMolecule m;
        m.key = static_cast<std::int64_t>(v.chunk) * 1000000 + v.cell;
        m.owner = v.chunk;
        set_members(m, {{v.chunk, v.cell}});
        rows.push_back(m);
    }
    VectorSource source(std::move(rows));
    const auto t_new = std::chrono::steady_clock::now();
    const StitchLabeling labeling =
        stitch_labeling(versions, kChunks, source, chunk_of, StitchRules{});
    const double new_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_new).count();
    std::cout << "STITCH BENCH: old scan " << small.size() << " versions " << old_seconds
              << " s (" << (old_ops / old_seconds / 1e9) << " G-iterations/s, groups "
              << n_groups << "); current stitch " << total << " versions " << new_seconds
              << " s (" << labeling.n_cells << " cells)" << std::endl;
}

}  // namespace
