#include "baysor/processing/models/expected_counts.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/utils/thread_pool.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace baysor {

void ExpectedCountsAccumulator::reset(std::int64_t n) {
    guid_.assign(static_cast<size_t>(n) * kSlots, 0);
    sum_.assign(static_cast<size_t>(n) * kSlots, 0.0f);
    noise_.assign(static_cast<size_t>(n), 0.0f);
}

void ExpectedCountsAccumulator::add_component(std::int64_t mol, std::int32_t guid, float p) {
    std::int32_t* g = guid_.data() + static_cast<size_t>(mol) * kSlots;
    float* s = sum_.data() + static_cast<size_t>(mol) * kSlots;
    int free_slot = -1, min_slot = 0;
    for (int k = 0; k < kSlots; ++k) {
        if (g[k] == guid) { s[k] += p; return; }
        if (g[k] == 0) {
            if (free_slot < 0) free_slot = k;
        } else if (s[k] < s[min_slot] || g[min_slot] == 0) {
            min_slot = k;
        }
    }
    if (free_slot >= 0) {
        g[free_slot] = guid;
        s[free_slot] = p;
    } else if (p > s[min_slot]) {
        g[min_slot] = guid;
        s[min_slot] = p;
    }
}

void expected_molecule_weights(const ExpectedCountsAccumulator& acc, std::int64_t mol,
                               const std::vector<int>& cell_of_guid,
                               int hard_cell, bool has_prior_segment,
                               const ExpectedCountsParams& params,
                               std::vector<std::pair<int, float>>& out) {
    out.clear();
    if (params.hard_prior && has_prior_segment) {
        out.emplace_back(hard_cell, 1.0f);
        return;
    }
    // Survivors + noise
    double total = acc.noise_sum(mol);
    if (acc.noise_sum(mol) > 0.0f) out.emplace_back(0, acc.noise_sum(mol));
    for (int k = 0; k < ExpectedCountsAccumulator::kSlots; ++k) {
        const std::int32_t g = acc.slot_guid(mol, k);
        const int cell = g > 0 && g < static_cast<std::int32_t>(cell_of_guid.size())
                             ? cell_of_guid[static_cast<std::size_t>(g)] : 0;
        if (cell == 0) continue;   // empty slot or the component vanished
        const float s = acc.slot_sum(mol, k);
        if (s <= 0.0f) continue;
        out.emplace_back(cell, s);
        total += s;
    }
    if (total <= 0.0) {
        out.clear();
        out.emplace_back(hard_cell, 1.0f);
        return;
    }
    // Normalise, prune small cell weights, renormalise
    size_t best = 0;
    for (size_t j = 0; j < out.size(); ++j) {
        out[j].second = static_cast<float>(out[j].second / total);
        if (out[j].second > out[best].second) best = j;
    }
    const auto best_entry = out[best];
    double kept = 0.0;
    size_t m = 0;
    for (size_t j = 0; j < out.size(); ++j) {
        if (out[j].first == 0 || out[j].second >= params.prune_below) {
            kept += out[j].second;
            out[m++] = out[j];
        }
    }
    out.resize(m);
    if (!(kept > 0.0)) {
        out.assign(1, {best_entry.first, 1.0f});
        return;
    }
    for (auto& e : out) e.second = static_cast<float>(e.second / kept);
}

AnyCountMatrix expected_count_matrix(
    ExpectedCountsAccumulator& acc,
    const std::vector<int>& cell_of_guid,
    const std::vector<int>& assignment, const std::vector<int>& genes,
    const std::vector<int>& segment, int n_cells, int n_genes,
    const ExpectedCountsParams& params) {
    const std::int64_t n = acc.size();
    constexpr std::int64_t kBlock = 16384;
    const int n_blocks = static_cast<int>((n + kBlock - 1) / kBlock);

    // Pass 1: final weights per molecule into per-block (cell, gene, w) lists
    struct Entry { std::int32_t cell; std::int32_t gene; float w; };
    std::vector<std::vector<Entry>> block_entries(static_cast<std::size_t>(n_blocks));
    parallel_for(0, n_blocks, 1, [&](std::int64_t blk) {
        std::vector<std::pair<int, float>> wts;
        auto& out = block_entries[static_cast<std::size_t>(blk)];
        const std::int64_t b = blk * kBlock;
        const std::int64_t e = std::min<std::int64_t>(n, b + kBlock);
        for (std::int64_t i = b; i < e; ++i) {
            const int g = genes[i];
            if (g < 0 || g >= n_genes) continue;
            const bool has_seg = !segment.empty() && segment[i] > 0;
            expected_molecule_weights(acc, i, cell_of_guid, assignment[i], has_seg, params, wts);
            for (const auto& [c, w] : wts) {
                if (c > 0 && c <= n_cells && w > 0.0f) out.push_back({c - 1, g, w});
            }
        }
    });
    acc = ExpectedCountsAccumulator();

    // Pass 2: bucket by cell (counting sort), then sum per (cell, gene)
    std::vector<std::int64_t> offsets(static_cast<size_t>(n_cells) + 1, 0);
    for (const auto& be : block_entries)
        for (const auto& en : be) offsets[en.cell + 1]++;
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<std::pair<std::int32_t, float>> by_cell(static_cast<size_t>(offsets.back()));
    {
        std::vector<std::int64_t> pos(offsets.begin(), offsets.end() - 1);
        for (auto& be : block_entries) {
            for (const auto& en : be) by_cell[pos[en.cell]++] = {en.gene, en.w};
            std::vector<Entry>().swap(be);
        }
        std::vector<std::int64_t>().swap(pos);
    }

    // Sum each cell's run of equal genes and compact the sums into the front
    // of the cell's own range, so no second per-nonzero array is allocated.
    // A cell's non-zeros are bounded by the gene count, so 32 bits suffice.
    std::vector<std::int32_t> nnz(static_cast<size_t>(n_cells), 0);
    parallel_for(0, n_cells, 64, [&](std::int64_t c) {
        auto first = by_cell.begin() + offsets[c];
        auto last = by_cell.begin() + offsets[c + 1];
        std::sort(first, last, [](const auto& x, const auto& y) { return x.first < y.first; });
        std::size_t out = 0;
        for (auto it = first; it != last;) {
            const std::int32_t g = it->first;
            double s = 0.0;
            for (; it != last && it->first == g; ++it) s += it->second;
            *(first + static_cast<std::ptrdiff_t>(out)) = {g, static_cast<float>(s)};
            ++out;
        }
        nnz[static_cast<std::size_t>(c)] = static_cast<std::int32_t>(out);
    });

    // The sparse index width follows the number of non-zeros: 32-bit below
    // 2^31, 64-bit above. The hidden force switch selects the 64-bit layout so
    // that forced-wide runs exercise the marker-2 checkpoint path and the
    // 64-bit writers end to end.
    const std::int64_t total = std::accumulate(nnz.begin(), nnz.end(), std::int64_t{0});
    const bool narrow = count_matrix_index_fits_int32(total) && !force_wide_indices();

    // The compressed arrays directly: row starts from nnz, then every cell's
    // merged run (genes ascending) copied in parallel.
    auto fill = [&](auto& mat) {
        using SI = typename std::decay_t<decltype(mat)>::StorageIndex;
        mat.resizeNonZeros(static_cast<Eigen::Index>(total));
        SI* outer = mat.outerIndexPtr();
        outer[0] = 0;
        for (int c = 0; c < n_cells; ++c) outer[c + 1] = outer[c] + nnz[static_cast<std::size_t>(c)];
        parallel_for(0, n_cells, 64, [&](std::int64_t c) {
            const auto* row = by_cell.data() + offsets[c];
            SI* inner = mat.innerIndexPtr() + outer[c];
            float* values = mat.valuePtr() + outer[c];
            for (std::int32_t k = 0; k < nnz[static_cast<std::size_t>(c)]; ++k) {
                inner[k] = row[k].first;
                values[k] = row[k].second;
            }
        });
    };
    if (narrow) {
        CountMatrix32 mat(n_cells, n_genes);
        fill(mat);
        return mat;
    }
    CountMatrix mat(n_cells, n_genes);
    fill(mat);
    return mat;
}

} // namespace baysor
