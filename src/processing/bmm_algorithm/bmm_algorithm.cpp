#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/utils/general.h"
#include "baysor/utils/progress.h"
#include "baysor/utils/thread_pool.h"

#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <cmath>
#include <numeric>
#include <unordered_map>
#include <type_traits>
#include <utility>
#include <vector>

namespace baysor {

// ============================================================================
// Internal helpers
// ============================================================================

// noise_composition_density: mean of 1/n_genes over components with non-trivial
// composition mass, matching Julia's noise_composition_density.
template<int N, class IdxT>
static double noise_composition_density(const BmmData<N, IdxT>& data) {
    if (data.components.empty()) return 0.0;
    double acc = 0.0;
    double n_comps = 0.0;
    for (const auto& comp : data.components) {
        if (comp.composition_params.sum_counts <= 1e-3) continue;
        acc += 1.0 / std::max(comp.composition_params.n_genes, 1);
        n_comps += 1.0;
    }
    return acc / std::max(n_comps, 1.0);
}

// Sizes the workspace for the current data and thread count, so that the
// region phases below need no set-up barriers. Serial; call before entering
// a region that runs them. `estep_and_split`: also size the per-molecule
// scratch of the E-step and the split; the M-step and the drop do not read it.
template<int N, class IdxT>
static void prepare_workspace(BmmData<N, IdxT>& data, bool estep_and_split = true) {
    BmmWorkspace<IdxT>& ws = data.workspace;
    const std::int64_t n = data.n_molecules();
    const int nc = data.n_components();
    const int n_threads = thread_pool_size();

    if (estep_and_split) {
        ws.new_assignment.resize(static_cast<std::size_t>(n));  // every molecule is written by the E-step
        ws.estep.resize(n_threads);
        ws.split_scratch.resize(n_threads);
    }

    if (!data.cluster_per_molecule.empty() &&
        (!ws.cluster_mode_ready || static_cast<int>(ws.cluster_mode.size()) != n_threads)) {
        const auto [lo, hi] = std::minmax_element(data.cluster_per_molecule.begin(),
                                                  data.cluster_per_molecule.end());
        ws.cluster_mode_min = *lo;
        ws.cluster_mode_span = *hi - *lo + 1;
        ws.cluster_mode.resize(static_cast<std::size_t>(n_threads));
        for (auto& sc : ws.cluster_mode) {
            sc.counts.assign(static_cast<std::size_t>(ws.cluster_mode_span), 0);
        }
        ws.cluster_mode_ready = true;
    }

    ws.prior_scratch.resize(static_cast<std::size_t>(n_threads));
    for (auto& sc : ws.prior_scratch) {
        if (static_cast<int>(sc.counts.size()) < nc + 1)
            sc.counts.resize(static_cast<std::size_t>(nc) + 1, 0);
    }

    // O(n) loops run over fixed molecule blocks claimed dynamically (a
    // preempted worker then delays a barrier by one small block at most):
    // up to 4 per thread and at least 4096 molecules each, but no more than
    // keep the n_blocks x nc histogram at one cell per molecule (with at
    // least one block per thread). The block layout depends on the thread
    // count and the component count, the results do not.
    const std::int64_t n_blocks = std::clamp<std::int64_t>(
        std::min<std::int64_t>(4LL * n_threads, std::max<std::int64_t>(n_threads, n / std::max(nc, 1))),
        1, std::max<std::int64_t>(1, (n + 4095) / 4096));
    ws.n_blocks = static_cast<int>(n_blocks);
    ws.block_len = std::max<std::int64_t>(1, (n + n_blocks - 1) / n_blocks);
    // nc only shrinks until the next call; the capacity follows it down.
    const std::size_t hist_size = static_cast<std::size_t>(n_blocks) * nc;
    if (ws.group_hist.capacity() > 2 * hist_size) std::vector<IdxT>(hist_size).swap(ws.group_hist);
    else ws.group_hist.resize(hist_size);
    ws.block_count.resize(n_blocks);
    ws.ids_by_comp.offsets.resize(static_cast<std::size_t>(nc) + 1);
}

// Counting-sort offsets of a n_blocks x nc histogram: counting_sort_positions
// shared by the workers, then the prefix over the group sizes (`offsets` gets
// the group starts) and `after` in one single block. The scatter is
// `out[offsets[c] + hist[blk * nc + c]++] = element`.
// `offsets` must hold at least nc + 1 entries. Work-shared.
template<class IdxT, class After>
static void counting_sort_phase(ParallelRegion& region, IdxT* hist, int n_blocks, int nc,
                                std::vector<std::int64_t>& offsets, const After& after) {
    region.for_chunks(0, nc, 256, Scheduling::Dynamic,
        [&](std::int64_t c0, std::int64_t c1, int) {
            counting_sort_positions<IdxT>(hist, n_blocks, nc, static_cast<int>(c0),
                                          static_cast<int>(c1), offsets.data() + 1);
        });
    region.single([&]() {
        offsets.resize(static_cast<std::size_t>(nc) + 1);
        offsets[0] = 0;
        for (int c = 0; c < nc; ++c) offsets[c + 1] += offsets[c];
        after();
    });
}

// Group molecule ids by component into workspace.ids_by_comp: ascending
// molecule IDs per component, noise left out.
// Parallel counting sort: per-block histograms, prefix sums, then each block
// scatters its molecules in ascending order, so the result does not depend
// on the number of workers. `after_prefix` runs in the single block of the
// prefix sums (the group sizes are final there). Work-shared.
template<int N, class IdxT>
static void group_phase(ParallelRegion& region, BmmData<N, IdxT>& data,
                        const std::function<void()>& after_prefix = nullptr) {
    BmmWorkspace<IdxT>& ws = data.workspace;
    IdsByComponent<IdxT>& out = ws.ids_by_comp;
    const std::vector<int>& assignment = data.assignment;
    const std::int64_t n = static_cast<std::int64_t>(assignment.size());
    const int nc = data.n_components();
    const std::int64_t len = ws.block_len;
    IdxT* hist = ws.group_hist.data();
    region.for_each(0, ws.n_blocks, 1, [&](std::int64_t blk) {
        IdxT* h = hist + static_cast<size_t>(blk) * nc;
        std::fill(h, h + nc, 0);
        const std::int64_t e = std::min(n, (blk + 1) * len);
        for (std::int64_t i = blk * len; i < e; ++i) {
            const int f = assignment[i];
            if (f > 0 && f <= nc) h[f - 1]++;
        }
    });
    counting_sort_phase(region, hist, ws.n_blocks, nc, out.offsets, [&]() {
        out.ids.resize(static_cast<std::size_t>(out.offsets[nc]));
        if (after_prefix) after_prefix();
    });
    region.for_each(0, ws.n_blocks, 1, [&](std::int64_t blk) {
        IdxT* h = hist + static_cast<size_t>(blk) * nc;
        const std::int64_t e = std::min(n, (blk + 1) * len);
        for (std::int64_t i = blk * len; i < e; ++i) {
            const int f = assignment[i];
            if (f > 0 && f <= nc) {
                // hist cell: this block's write position inside the group,
                // relative to out.offsets[f - 1]
                out.ids[static_cast<std::size_t>(out.offsets[f - 1] + h[f - 1]++)] =
                    static_cast<IdxT>(i);
            }
        }
    });
}

// ============================================================================
// maximize (M-step)
// ============================================================================

// After an M-step. Serial.
template<int N, class IdxT>
static void update_noise_density(BmmData<N, IdxT>& data) {
    data.noise_density = data.noise_position_density * noise_composition_density(data);
    if (std::isinf(data.noise_density) || std::isnan(data.noise_density)) {
        spdlog::warn("Unexpected noise density: {}", data.noise_density);
        data.noise_density = 0.0;
    }
}

// M-step from workspace.ids_by_comp, the grouping of the current assignment;
// cluster_per_cell must have one entry per component when molecule clusters
// are used, and update_noise_density() must follow. Work-shared.
template<int N, class IdxT>
static void maximize_phase(ParallelRegion& region, BmmData<N, IdxT>& data) {
    BmmWorkspace<IdxT>& ws = data.workspace;

    // Small chunks of a few cells: per-cell work varies widely with the cell
    // size, and preemption on shared hosts is the dominant source of imbalance.
    region.for_each(0, data.n_components(), 2, [&](int ci, int w) {
        const IdxT* mol_ids = ws.ids_by_comp.begin(ci);
        const std::int64_t np = ws.ids_by_comp.size(ci);

        data.components[ci].maximize_indexed(data.position_data, data.composition_data, mol_ids, np);

        // cluster_per_cell: mode of cluster_per_molecule for this component,
        // dense counts over the cluster-id range and the lowest id on a tie.
        // Molecules without a gene label (hidden by --gene-map or the gene
        // filter) do not vote: their molecule cluster is a spatial
        // interpolation, not expression evidence. A component without any
        // informative vote gets kNoClusterVote, which the E-step reads as
        // "no mismatch penalty"; 0 stays the mode of a real cluster 0.
        if (!data.cluster_per_molecule.empty()) {
            auto& sc = ws.cluster_mode[static_cast<std::size_t>(w)];
            auto& counts = sc.counts;
            auto& touched = sc.touched;
            touched.clear();
            const int min_cluster = ws.cluster_mode_min;
            const std::size_t n_composition = data.composition_data.size();
            for (std::int64_t k = 0; k < np; ++k) {
                const std::size_t mol = static_cast<std::size_t>(mol_ids[k]);
                if (mol < n_composition && data.composition_data[mol] < 0) continue;
                const int cl = data.cluster_per_molecule[mol];
                const std::size_t idx = static_cast<std::size_t>(cl - min_cluster);
                if (counts[idx] == 0) touched.push_back(cl);
                ++counts[idx];
            }
            int best = 0, best_cnt = -1;
            for (int cl : touched) {
                const std::size_t idx = static_cast<std::size_t>(cl - min_cluster);
                const int c = counts[idx];
                if (c > best_cnt || (c == best_cnt && cl < best)) {
                    best_cnt = c;
                    best = cl;
                }
                counts[idx] = 0;
            }
            data.cluster_per_cell[ci] = touched.empty() ? kNoClusterVote : best;
        }
    });
}

template<int N, class IdxT>
void maximize(BmmData<N, IdxT>& data) {
    data.workspace.cluster_mode_ready = false;
    prepare_workspace(data, /*estep_and_split=*/false);
    if (!data.cluster_per_molecule.empty()) {
        data.cluster_per_cell.resize(data.n_components());
    }
    parallel_region([&](ParallelRegion& region) {
        group_phase(region, data);
        maximize_phase(region, data);
    });
    update_noise_density(data);
}

// ============================================================================
// adjust_densities_by_prior_segmentation (E-step helper)
// Port of Julia lines 81-102 in bmm_algorithm.jl
// ============================================================================

// `seg_info[j]`: the main segment of candidate j and its molecules in
// `segment_id` (-1: not looked up yet); `largest` is the index of the
// candidate with the most molecules of the segment (its count is known).
template<int N, class IdxT>
static void adjust_densities_by_prior_segmentation(
    std::vector<double>& denses,
    const std::vector<int>& adj_classes,
    const std::vector<std::pair<int, int>>& seg_info,
    int segment_id,
    int largest,
    const BmmData<N, IdxT>& data,
    double seg_prior_pow,     // psc * exp(3 psc), loop-invariant
    double sqrt_one_m_psc     // pow(1 - psc, 0.5), loop-invariant
) {
    const int seg_size = data.n_molecules_per_segment[segment_id - 1];  // segment_id is 1-based
    const int largest_cell_size = std::min(seg_info[largest].second + 1, seg_size);

    for (int j = 0; j < static_cast<int>(adj_classes.size()); ++j) {
        if (j == largest) continue;
        const auto [main_seg, known_mols] = seg_info[j];
        int n_cell_mols = known_mols;
        if (n_cell_mols < 0) {
            const auto& per_segment = data.components[adj_classes[j] - 1].n_molecules_per_segment;
            const auto it = per_segment.find(segment_id);
            n_cell_mols = (it != per_segment.end()) ? it->second : 0;
        }
        const int n_cell_mols_per_seg = std::min(n_cell_mols + 1, seg_size);

        if (main_seg == segment_id || main_seg == 0) {
            // Part against over-segmentation
            denses[j] *= sqrt_one_m_psc
                         * std::pow(static_cast<double>(n_cell_mols_per_seg)
                                    / largest_cell_size, data.prior_seg_confidence);
        } else {
            // Part against under-segmentation and overlap
            denses[j] *= sqrt_one_m_psc
                         * std::pow(1.0 - static_cast<double>(n_cell_mols_per_seg)
                                    / seg_size, seg_prior_pow);
        }
    }
}

// ============================================================================
// expect_dirichlet_spatial (E-step)
// ============================================================================

// Seed for the per-chunk RNG stream of the E-step. Streams are keyed by
// (iteration, fixed-size chunk index), so the outcome is independent of
// scheduling and of the thread count, and differs between iterations.
static std::uint64_t estep_stream_seed(std::uint64_t rng_salt, std::int64_t chunk_idx) {
    auto mix = [](std::uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    return mix(mix(rng_salt + 1 + test_seed_offset()) ^ mix(static_cast<std::uint64_t>(chunk_idx) + 0x100000001B3ULL));
}

// Fixed chunk size of the E-step loop. Chunk boundaries must not depend on
// the thread count: the RNG stream is keyed by chunk index. 256 balances
// per-chunk RNG setup against load balance on shared hosts.
static constexpr std::int64_t kEstepChunkSize = 256;

// Add the normalised E-step probabilities of one molecule to the expected
// counts. `classes` are 1-based components (0 = noise); a molecule with no
// candidate or a vanishing total counts as noise. Reads the scores only.
template<int N, class IdxT>
static void add_expected_counts(const BmmData<N, IdxT>& data, std::int64_t mol_id,
                                const std::vector<int>& classes,
                                const std::vector<double>& denses, double sum_d,
                                ExpectedCountsAccumulator* acc_ptr) {
    ExpectedCountsAccumulator& acc = *acc_ptr;
    if (classes.empty() || !(sum_d >= 1e-100)) {
        acc.add_noise(mol_id, 1.0f);
        return;
    }
    for (size_t j = 0; j < classes.size(); ++j) {
        const float p = static_cast<float>(denses[j] / sum_d);
        const int c = classes[j];
        if (c == 0) acc.add_noise(mol_id, p);
        else acc.add_component(mol_id, data.components[c - 1].guid, p);
    }
}

// E-step over all molecules into workspace.new_assignment. Work-shared:
// every participant of the region must call it.
template<int N, class IdxT>
static void estep_phase(ParallelRegion& region, BmmData<N, IdxT>& data, bool stochastic,
                        std::uint64_t rng_salt, ExpectedCountsAccumulator* expected_acc) {
    const std::int64_t n = data.n_molecules();
    bool has_segments = !data.segment_per_molecule.empty();
    bool has_clusters  = !data.cluster_per_molecule.empty();

    // Jacobi update: data.assignment is not written during the parallel
    // phase (results go to new_assignment), so it is read in place.
    const std::vector<int>& old_assignment = data.assignment;
    BmmWorkspace<IdxT>& ws = data.workspace;
    std::vector<int>& new_assignment = ws.new_assignment;

    // Loop-invariant factors of adjust_densities_by_prior_segmentation
    const double psc = data.prior_seg_confidence;
    const double seg_prior_pow = psc * std::exp(3.0 * psc);
    const double sqrt_one_m_psc = std::pow(1.0 - psc, 0.5);

    region.for_chunks(0, n, kEstepChunkSize, Scheduling::Dynamic,
        [&](std::int64_t chunk_begin, std::int64_t chunk_end, int ti) {
        Xoshiro256pp rng(estep_stream_seed(rng_salt, chunk_begin / kEstepChunkSize));
        auto& adj_classes  = ws.estep[ti].adj_classes;
        auto& adj_weights  = ws.estep[ti].adj_weights;
        auto& denses       = ws.estep[ti].denses;
        auto& seg_info     = ws.estep[ti].seg_info;
        auto graph_cursor = data.adj_list.cursor(chunk_begin);

        for (std::int64_t mol_id = chunk_begin; mol_id < chunk_end; ++mol_id) {
            // ---- aggregate_adjacent_component_weights ----
            // Sum the neighbour weights per class in first-seen order (linear
            // search; typically 1-3 classes). The candidates stay in that
            // order.
            adj_classes.clear();
            adj_weights.clear();

            double bg_comp_weight = 0.0;
            auto on_neighbor = [&](std::int64_t nb, double cw) {
                int c_id = old_assignment[static_cast<std::size_t>(nb)];
                if (c_id == 0) {
                    bg_comp_weight += cw;
                } else {
                    const int m = static_cast<int>(adj_classes.size());
                    int j = 0;
                    while (j < m && adj_classes[j] != c_id) ++j;
                    if (j == m) {
                        adj_classes.push_back(c_id);
                        adj_weights.push_back(cw);
                    } else {
                        adj_weights[static_cast<std::size_t>(j)] += cw;
                    }
                }
            };
            data.adj_list.for_each_neighbor(mol_id, graph_cursor, on_neighbor);
            data.adj_list.advance(graph_cursor, mol_id);

            const int n_adj = static_cast<int>(adj_classes.size());
            if (n_adj == 0 && data.confidence[mol_id] >= 1.0) {
                // No adjacent cells and high confidence → stays noise
                new_assignment[mol_id] = 0;
                if (expected_acc) {
                    expected_acc->add_noise(mol_id, 1.0f);
                }
                continue;
            }

            // ---- expect_density_for_molecule ----
            const double* x = data.position_data.col(mol_id).data();
            int gene         = data.composition_data[mol_id];
            double conf      = data.confidence[mol_id];
            int mol_cluster  = has_clusters ? data.cluster_per_molecule[mol_id] : -1;
            int segment_id   = has_segments ? data.segment_per_molecule[mol_id] : 0;

            denses.resize(n_adj);
            const bool with_segment = has_segments && segment_id > 0;
            if (with_segment) seg_info.resize(n_adj);
            int largest = -1;  // candidate index
            int largest_cell_size = 0;

            for (int j = 0; j < n_adj; ++j) {
                int c_adj = adj_classes[j];    // 1-based
                int c_idx = c_adj - 1;         // 0-based
                const auto& comp = data.components[c_idx];

                // conf * exp(mrf * w) * Component::pdf, with one exp of the
                // summed exponents (may differ from two exps in the last bits)
                double comp_p = comp.prior_probability
                    * std::exp(data.mrf_strength * adj_weights[j]
                               + comp.position_params.log_pdf(x));
                if (gene >= 0) comp_p *= comp.composition_params.pdf(gene, data.use_gene_smoothing);
                double c_dens = conf * comp_p;

                // Cluster penalty (every component, including the last one).
                // A molecule without a gene label carries no expression
                // evidence about its type, and a cell without informative
                // votes has no mode: both are exempt (see maximize_phase).
                if (has_clusters
                    && gene >= 0
                    && c_adj > 0
                    && data.cluster_per_cell[c_idx] != kNoClusterVote
                    && data.cluster_per_cell[c_idx] != mol_cluster) {
                    c_dens *= data.cluster_penalty_mult;
                }

                // Track largest cell for prior segmentation
                if (with_segment) {
                    const int main_seg = data.main_segment_per_cell[c_idx];
                    seg_info[j] = {main_seg, -1};
                    if (main_seg == segment_id || main_seg == 0) {
                        const auto it = comp.n_molecules_per_segment.find(segment_id);
                        const int cur_mols = (it != comp.n_molecules_per_segment.end()) ? it->second : 0;
                        seg_info[j].second = cur_mols;
                        const int cur_mols_per_seg =
                            std::min(cur_mols + 1, data.n_molecules_per_segment[segment_id - 1]);

                        if (cur_mols_per_seg > largest_cell_size
                            || (cur_mols_per_seg == largest_cell_size
                                && comp.n_samples > (largest >= 0
                                    ? data.components[adj_classes[largest] - 1].n_samples : 0))) {
                            largest_cell_size = cur_mols_per_seg;
                            largest = j;
                        }
                    }
                }

                denses[j] = c_dens;
            }

            // Prior segmentation adjustment
            if (largest >= 0) {
                adjust_densities_by_prior_segmentation<N, IdxT>(
                    denses, adj_classes, seg_info, segment_id, largest, data,
                    seg_prior_pow, sqrt_one_m_psc);
            }

            // Noise term: only added when confidence < 1.0. A molecule without
            // a gene label has no composition evidence, so its noise density
            // keeps the position part only -- matching the cell side, where
            // the composition factor of a missing gene is 1.
            if (conf < 1.0) {
                denses.push_back(
                    (1.0 - conf)
                    * std::exp(data.mrf_strength * bg_comp_weight)
                    * (gene >= 0 ? data.noise_density : data.noise_position_density));
                adj_classes.push_back(0);
            }

            // ---- estimate_molecule_cell_assignment ----
            int n_total = static_cast<int>(adj_classes.size());
            double sum_d = 0.0;
            for (double d : denses) sum_d += d;

            if (expected_acc) {
                add_expected_counts<N, IdxT>(data, mol_id, adj_classes, denses, sum_d, expected_acc);
            }

            if (sum_d < 1e-100) {
                new_assignment[mol_id] = 0;
            } else if (!stochastic) {
                int best = 0;
                double best_d = -1.0;
                for (int j = 0; j < n_total; ++j) {
                    if (denses[j] > best_d) { best_d = denses[j]; best = j; }
                }
                new_assignment[mol_id] = adj_classes[best];
            } else {
                new_assignment[mol_id] = fsample(adj_classes.data(), denses.data(), n_total, rng);
            }
        }
    });
}

// Apply workspace.new_assignment; returns the number of changed molecules
// (the same value on every participant). Work-shared. The per-segment maps
// are not updated here: the loop rebuilds them from the grouping before the
// next E-step, and enforce_prior_consistency() counts its own pairs.
template<int N, class IdxT>
static std::int64_t apply_phase(ParallelRegion& region, BmmData<N, IdxT>& data) {
    BmmWorkspace<IdxT>& ws = data.workspace;
    const std::int64_t n = data.n_molecules();
    const int n_blocks = ws.n_blocks;
    const std::int64_t len = ws.block_len;

    region.for_each(0, n_blocks, 1, [&](std::int64_t blk) {
        std::int64_t cnt = 0;
        const std::int64_t e = std::min(n, (blk + 1) * len);
        for (std::int64_t i = blk * len; i < e; ++i) {
            cnt += (data.assignment[i] != ws.new_assignment[i]);
        }
        ws.block_count[blk] = cnt;
    });
    region.single([&]() {
        ws.n_changed = std::accumulate(ws.block_count.begin(), ws.block_count.end(),
                                       std::int64_t{0});
        data.assignment.swap(ws.new_assignment);
    });
    return ws.n_changed;
}

template<int N, class IdxT>
EstepStats expect_dirichlet_spatial(BmmData<N, IdxT>& data, bool stochastic,
                                    std::uint64_t rng_salt) {
    std::int64_t n_changed = 0;
    prepare_workspace(data);
    // The E-step reads one main segment per component (0: none), as the loop
    // provides it.
    if (!data.segment_per_molecule.empty()) data.main_segment_per_cell.resize(data.n_components());
    parallel_region([&](ParallelRegion& region) {
        estep_phase(region, data, stochastic, rng_salt, nullptr);
        const std::int64_t c = apply_phase(region, data);
        if (region.is_master()) n_changed = c;
    });
    return {n_changed};
}

// ============================================================================
// drop_unused_components
// ============================================================================

// Decide which components to drop (fewer than min_n_samples molecules in
// workspace.ids_by_comp, the grouping of the current assignment): fills
// workspace.id_map (old 1-based → new 1-based, 0 = dropped) and returns true
// when anything is dropped. Serial.
template<int N, class IdxT>
static bool drop_decide(BmmData<N, IdxT>& data, int min_n_samples) {
    BmmWorkspace<IdxT>& ws = data.workspace;
    const int nc = data.n_components();
    ws.id_map.assign(nc, 0);
    int new_idx = 0;
    for (int i = 0; i < nc; ++i) {
        if (ws.ids_by_comp.size(i) >= min_n_samples) {
            ws.id_map[i] = ++new_idx;
        }
    }
    return new_idx != nc;
}

// Drop the components selected by drop_decide when workspace.dropping:
// remap the assignment, compact the components and regroup, so that on
// return workspace.ids_by_comp is again the grouping of the current
// assignment. Work-shared.
template<int N, class IdxT>
static void drop_apply_phase(ParallelRegion& region, BmmData<N, IdxT>& data) {
    BmmWorkspace<IdxT>& ws = data.workspace;
    if (!ws.dropping) return;
    const int nc = data.n_components();
    const std::int64_t n = data.n_molecules();
    const std::int64_t len = ws.block_len;

    // Remap assignment
    region.for_each(0, ws.n_blocks, 1, [&](std::int64_t blk) {
        const std::int64_t e = std::min(n, (blk + 1) * len);
        for (std::int64_t i = blk * len; i < e; ++i) {
            int& a = data.assignment[i];
            if (a > 0) a = ws.id_map[a - 1];
        }
    });

    region.single([&]() {
        // Compact components vector
        int wi = 0;
        for (int i = 0; i < nc; ++i) {
            if (ws.id_map[i] > 0) {
                if (wi != i) data.components[wi] = std::move(data.components[i]);
                ++wi;
            }
        }
        data.components.erase(data.components.begin() + wi, data.components.end());

        // Resize bookkeeping arrays
        if (!data.main_segment_per_cell.empty()) {
            data.main_segment_per_cell.resize(wi);
        }
        if (!data.cluster_per_cell.empty()) {
            data.cluster_per_cell.resize(wi);
        }
    });

    group_phase(region, data);
}

template<int N, class IdxT>
void drop_unused_components(BmmData<N, IdxT>& data, int min_n_samples) {
    prepare_workspace(data, /*estep_and_split=*/false);
    parallel_region([&](ParallelRegion& region) {
        group_phase(region, data, [&]() {
            data.workspace.dropping = drop_decide(data, min_n_samples);
        });
        drop_apply_phase(region, data);
    });
}

// ============================================================================
// Connected-component split
// ============================================================================

// Reassign all but the largest connected component of every cell to noise.
// workspace.ids_by_comp must be the grouping of the current assignment; on
// return it is stale. Work-shared.
template<int N, class IdxT>
static void split_phase(ParallelRegion& region, BmmData<N, IdxT>& data) {
    BmmWorkspace<IdxT>& ws = data.workspace;

    // Position of each molecule inside its cell's id list. Every molecule
    // belongs to one cell, so the writes of different cells are disjoint and
    // one shared array replaces a per-cell hash map. A neighbour passes the
    // assignment check below only if it is in the same cell, i.e. in
    // mol_ids, so the lookup always hits. The array is new_assignment: the
    // E-step result is applied, and the next E-step rewrites every entry.
    int* const mol_pos = ws.new_assignment.data();  // sized by prepare_workspace

    // At confidence 1 molecules with a prior label are never detached here:
    // enforce_prior_consistency() keeps their segment in one piece.
    const bool keep_prior =
        data.prior_seg_confidence >= 1.0 && !data.segment_per_molecule.empty();

    // data.assignment is only read in this loop: the molecules to drop are
    // collected per worker and reset after it.
    region.for_each(0, data.n_components(), 1, [&](int cell_id_0, int ti) {
        auto& scratch = ws.split_scratch[ti];
        auto& label = scratch.label;
        auto& queue = scratch.queue;
        auto& cc_size = scratch.cc_size;

        const IdxT* mol_ids = ws.ids_by_comp.begin(cell_id_0);
        const std::int64_t nm = ws.ids_by_comp.size(cell_id_0);
        if (nm <= 1) return;
        if (nm > std::numeric_limits<int>::max()) {
            throw std::length_error("a cell component has more than 2,147,483,647 molecules; split the "
                                    "slide into spatial subsets (for example with --crop).");
        }

        int cell_id_1 = cell_id_0 + 1;  // 1-based

        // Fast lookup: mol_id → position in mol_ids
        for (std::int64_t k = 0; k < nm; ++k) {
            mol_pos[static_cast<std::size_t>(mol_ids[k])] = static_cast<int>(k);
        }

        // BFS to find connected components among mol_ids
        label.assign(static_cast<std::size_t>(nm), -1);
        int n_cc = 0;

        for (std::int64_t start = 0; start < nm; ++start) {
            if (label[start] >= 0) continue;
            label[start] = n_cc;
            queue.clear();
            queue.push_back(static_cast<IdxT>(start));  // a cell holds at most nm <= n molecules

            for (std::size_t head = 0; head < queue.size(); ++head) {
                const IdxT k = queue[head];
                const std::int64_t mol = mol_ids[k];
                auto on_neighbor = [&](IdxT nb) {
                    if (data.assignment[static_cast<std::size_t>(nb)] != cell_id_1) return;
                    const IdxT nk = static_cast<IdxT>(mol_pos[static_cast<std::size_t>(nb)]);
                    if (label[static_cast<std::size_t>(nk)] >= 0) return;
                    label[static_cast<std::size_t>(nk)] = static_cast<IdxT>(n_cc);
                    queue.push_back(nk);
                };
                data.adj_list.for_each_neighbor_id(mol, data.adj_list.cursor(mol), on_neighbor);
            }
            ++n_cc;
        }

        if (n_cc <= 1) return;

        // Find largest connected component
        cc_size.assign(static_cast<std::size_t>(n_cc), 0);
        for (IdxT l : label) cc_size[static_cast<std::size_t>(l)]++;
        const IdxT largest_cc = static_cast<IdxT>(
            std::max_element(cc_size.begin(), cc_size.end()) - cc_size.begin());

        // Reassign non-largest CC molecules to noise
        for (std::int64_t k = 0; k < nm; ++k) {
            if (label[static_cast<std::size_t>(k)] != largest_cc) {
                if (keep_prior &&
                    data.segment_per_molecule[static_cast<std::size_t>(mol_ids[k])] > 0) continue;
                scratch.dropped.push_back(mol_ids[k]);
            }
        }
    });

    region.for_each(0, region.n_workers(), 1, [&](int w) {
        auto& dropped = ws.split_scratch[w].dropped;
        for (IdxT mol : dropped) data.assignment[static_cast<std::size_t>(mol)] = 0;
        dropped.clear();
    });
}

// ============================================================================
// enforce_prior_consistency
// ============================================================================

// The prior segments grouped by segment id (CSR): segment s (1..n_segs) owns
// the molecules in [offsets[s - 1], offsets[s]), in ascending molecule order.
// Molecules with seg > n_segs are listed separately; seg <= 0 is untouched.
template<class IdxT>
struct PriorConsistency {
    std::vector<std::int64_t> offsets;
    std::vector<IdxT> mols;
    std::vector<IdxT> out_of_range;
};

template<int N, class IdxT>
static PriorConsistency<IdxT> build_prior_consistency(const BmmData<N, IdxT>& data) {
    PriorConsistency<IdxT> out;
    const std::size_t n_segs = data.n_molecules_per_segment.size();
    out.offsets.assign(n_segs + 1, 0);
    const std::int64_t n_mols = data.n_molecules();
    for (std::int64_t i = 0; i < n_mols; ++i) {
        const int seg = data.segment_per_molecule[static_cast<std::size_t>(i)];
        if (seg <= 0) continue;
        if (static_cast<std::size_t>(seg) <= n_segs) ++out.offsets[static_cast<std::size_t>(seg)];
        else out.out_of_range.push_back(static_cast<IdxT>(i));
    }
    for (std::size_t s = 1; s <= n_segs; ++s) out.offsets[s] += out.offsets[s - 1];
    out.mols.resize(static_cast<std::size_t>(out.offsets[n_segs]));
    std::vector<std::int64_t> next(out.offsets.begin(), out.offsets.end() - 1);
    for (std::int64_t i = 0; i < n_mols; ++i) {
        const int seg = data.segment_per_molecule[static_cast<std::size_t>(i)];
        if (seg <= 0 || static_cast<std::size_t>(seg) > n_segs) continue;
        out.mols[static_cast<std::size_t>(next[static_cast<std::size_t>(seg - 1)]++)] =
            static_cast<IdxT>(i);
    }
    return out;
}

// With prior_seg_confidence == 1 the prior is a hard constraint: every prior
// segment must end up in exactly one component. The E-step decides per
// molecule, so a segment can get spread over several components or partly
// into noise (issue #117). This pass counts the molecules of every prior
// segment per component in a per-worker dense array, moves all molecules of
// the segment to the component holding most of them (ties: lowest component
// index); a segment with no molecule in any component goes to noise.
// Work-shared; writes are disjoint because each molecule has one segment.
template<int N, class IdxT>
static void enforce_prior_consistency(ParallelRegion& region, BmmData<N, IdxT>& data,
                                      const PriorConsistency<IdxT>& csr) {
    const int nc = data.n_components();
    const std::int64_t n_segs = static_cast<std::int64_t>(data.n_molecules_per_segment.size());
    auto& ws = data.workspace;
    region.for_each(0, n_segs, 2, [&](std::int64_t seg0, int w) {
        auto& scratch = ws.prior_scratch[static_cast<std::size_t>(w)];
        auto& counts = scratch.counts;
        auto& touched = scratch.touched;
        touched.clear();
        const std::int64_t b = csr.offsets[static_cast<std::size_t>(seg0)];
        const std::int64_t e = csr.offsets[static_cast<std::size_t>(seg0) + 1];
        for (std::int64_t k = b; k < e; ++k) {
            const int comp = data.assignment[static_cast<std::size_t>(csr.mols[static_cast<std::size_t>(k)])];
            if (comp <= 0 || comp > nc) continue;
            if (counts[static_cast<std::size_t>(comp)] == 0) touched.push_back(comp);
            ++counts[static_cast<std::size_t>(comp)];
        }
        int best_comp = 0, best_count = 0;
        for (int comp : touched) {
            const int count = counts[static_cast<std::size_t>(comp)];
            if (count > best_count ||
                (count == best_count && (best_comp == 0 || comp < best_comp))) {
                best_count = count;
                best_comp = comp;
            }
            counts[static_cast<std::size_t>(comp)] = 0;
        }
        for (std::int64_t k = b; k < e; ++k) {
            data.assignment[static_cast<std::size_t>(csr.mols[static_cast<std::size_t>(k)])] = best_comp;
        }
    });
    if (!csr.out_of_range.empty()) {
        region.for_each(0, static_cast<std::int64_t>(csr.out_of_range.size()), 1, [&](std::int64_t k) {
            data.assignment[static_cast<std::size_t>(csr.out_of_range[static_cast<std::size_t>(k)])] = 0;
        });
    }
}

// ============================================================================
// estimate_assignment_by_history
// ============================================================================

#ifndef BAYSOR_BMM_WIDE_UNIT  // not a template: compiled in the narrow unit only
std::pair<std::vector<int>, std::vector<double>>
estimate_assignment_by_history(const AssignmentVoteTable& votes, const std::vector<int>& cell_of_guid) {
    const std::int64_t n = votes.n_molecules();
    const auto cell = [&cell_of_guid](int g) {
        return g > 0 && g < static_cast<int>(cell_of_guid.size()) ? cell_of_guid[static_cast<std::size_t>(g)] : 0;
    };

    // Current component ids are contiguous 1..n_cells; keep each component's
    // GUID for the lowest-GUID tie-break of the dense vote counts.
    int n_cells = 0;
    for (int c : cell_of_guid) n_cells = std::max(n_cells, c);
    std::vector<int> guid_of_cell(static_cast<std::size_t>(n_cells) + 1, 0);
    for (std::size_t g = 1; g < cell_of_guid.size(); ++g) {
        const int c = cell_of_guid[g];
        if (c > 0) guid_of_cell[static_cast<std::size_t>(c)] = static_cast<int>(g);
    }

    std::vector<int> reassignment(static_cast<std::size_t>(n), 0);
    std::vector<double> match_frac(static_cast<std::size_t>(n), 0.0);

    // Parallel over fixed blocks of molecules. The vote counts go into a
    // per-worker dense count array over the current components (index 0 is
    // noise), cleared through the touched list; an exact tie goes to the
    // smallest GUID.
    constexpr std::int64_t kBlock = 4096;
    const int n_workers = thread_pool_size();
    std::vector<std::vector<int>> worker_counts(static_cast<std::size_t>(n_workers));
    std::vector<std::vector<int>> worker_touched(static_cast<std::size_t>(n_workers));
    parallel_for(0, (n + kBlock - 1) / kBlock, 1, [&](std::int64_t blk, int worker) {
        auto& counts = worker_counts[static_cast<std::size_t>(worker)];
        if (counts.empty()) counts.assign(static_cast<std::size_t>(n_cells) + 1, 0);
        auto& touched = worker_touched[static_cast<std::size_t>(worker)];
        const std::int64_t b = blk * kBlock;
        const std::int64_t e = std::min<std::int64_t>(n, b + kBlock);

        for (std::int64_t i = b; i < e; ++i) {
            // Count frequency of each GUID across history (restricted to the
            // current components and noise)
            int valid = 0;
            touched.clear();
            votes.for_each_value(i, [&](int g, int count) {
                const int c = (g == 0) ? 0 : cell(g);
                if (g == 0 || c > 0) {
                    if (counts[static_cast<std::size_t>(c)] == 0) touched.push_back(c);
                    counts[static_cast<std::size_t>(c)] += count;
                    valid += count;
                }
            });

            int best_cell = 0, best_guid = 0, best_cnt = 0;
            bool any = false;
            for (int c : touched) {
                const int cnt = counts[static_cast<std::size_t>(c)];
                const int guid = (c == 0) ? 0 : guid_of_cell[static_cast<std::size_t>(c)];
                if (!any || cnt > best_cnt || (cnt == best_cnt && guid < best_guid)) {
                    any = true;
                    best_cnt = cnt;
                    best_guid = guid;
                    best_cell = c;
                }
                counts[static_cast<std::size_t>(c)] = 0;
            }

            reassignment[static_cast<std::size_t>(i)] = best_cell;
            match_frac[static_cast<std::size_t>(i)] =
                (valid > 0) ? static_cast<double>(best_cnt) / valid : 0.0;
        }
    });

    // Moved, not copied: a braced return of two named vectors copy-constructs
    // the pair, and at the vote both copies would be alive at once.
    return {std::move(reassignment), std::move(match_frac)};
}
#endif  // BAYSOR_BMM_WIDE_UNIT

// ============================================================================
// bmm — main EM loop
// ============================================================================

template<int N, class IdxT>
BmmHistorySummary bmm(BmmData<N, IdxT>& data, BmmOptions& options)
{
    // Display threshold: Julia's min_molecules_per_cell for the progress bar.
    // Drop threshold: Julia's min_n_samples=2 of drop_unused_components!.
    constexpr int kDropThreshold = 2;
    const int disp_thresh = (options.min_molecules_display > 0) ? options.min_molecules_display
                                                                : kDropThreshold;

    BmmWorkspace<IdxT>& ws = data.workspace;

    // Per-iteration diagnostics, from the grouping of the last M-step: the
    // noise fraction and the number of cells with at least 1, the drop
    // threshold and the display threshold molecules (duplicate thresholds are
    // omitted). They feed the debug log line and the progress bar.
    struct DiagStats {
        double noise_pct = 0.0;
        int n1 = 0;
        int nd = 0;
        int ndisp = 0;
    };
    auto compute_diag = [&]() -> DiagStats {
        DiagStats st;
        for (int c = 0; c < data.n_components(); ++c) {
            const std::int64_t m = ws.ids_by_comp.size(c);
            if (m >= 1)                   ++st.n1;
            if (m >= kDropThreshold)      ++st.nd;
            if (m >= disp_thresh)         ++st.ndisp;
        }
        const std::int64_t n_noise =
            data.n_molecules() - static_cast<std::int64_t>(ws.ids_by_comp.ids.size());
        st.noise_pct = 100.0 * static_cast<double>(n_noise) /
                      static_cast<double>(std::max<std::int64_t>(data.n_molecules(), 1));
        return st;
    };
    auto format_diag = [&](const DiagStats& st) -> std::string {
        // Format: "noise=X%, total=N, >=drop=N, >=disp=N"
        // Omit redundant columns when thresholds coincide.
        std::string s = fmt::format("noise={:.1f}%", st.noise_pct);
        s += fmt::format(", total={}", st.n1);
        s += fmt::format(", >={}_segs={}", kDropThreshold, st.nd);
        if (disp_thresh != kDropThreshold)
            s += fmt::format(", >={}_cells={}", disp_thresh, st.ndisp);
        return s;
    };

    std::vector<double>& change_fracs = data.change_frac_trace;
    change_fracs.clear();
    change_fracs.reserve(options.n_iters);

    // --iters auto: the loop ends at end_iter, n_iters (the cap) until the
    // plateau rule fires at some t <= n_iters - assignment_history_depth; it
    // then becomes t + assignment_history_depth, so that the vote window (and
    // the expected-count window and the forced last split) follow the
    // plateau, exactly as `--iters t + depth` would run.
    const PlateauRule* const plateau = options.plateau ? &*options.plateau : nullptr;
    const int last_plateau_iter = options.n_iters - options.assignment_history_depth;
    int end_iter = options.n_iters;
    int plateau_iter = 0;
    std::function<void(int)> progress_bar_set_total;  // set with the progress bar below
    auto check_plateau = [&](int iter) {
        if (!plateau || plateau_iter > 0 || iter > last_plateau_iter) return;
        if (!plateau_reached(change_fracs, data.n_components_trace, iter, disp_thresh, *plateau)) return;
        plateau_iter = iter;
        end_iter = iter + options.assignment_history_depth;
        if (progress_bar_set_total) progress_bar_set_total(end_iter);
        spdlog::info("Plateau reached at iteration {} (--iters auto): running the {}-iteration vote window, "
                     "stopping at iteration {}.", iter, options.assignment_history_depth, end_iter);
    };
    // Initial maximize to warm-start parameters + trace
    maximize(data);
    trace_n_components(data.n_components_trace, ws.ids_by_comp.offsets, disp_thresh);

    const bool has_segments = !data.segment_per_molecule.empty();
    std::optional<PriorConsistency<IdxT>> prior_consistency;
    if (has_segments && data.prior_seg_confidence >= 1.0) {
        prior_consistency = build_prior_consistency(data);
    }

    // Expected counts accumulate over the iterations of the history window.
    // This is the last assignment_history_depth iterations, after the
    // plateau (auto) or just before the cap (fixed or no plateau).
    ExpectedCountsAccumulator* const expected = data.expected_counts;

    auto guid_of = [&](std::int64_t i) {
        const int a = data.assignment[i];
        return (a > 0) ? data.components[a - 1].guid : 0;
    };

    // Interactive progress bar (stderr is a terminal and verbose is on).
    // Stats are averaged over the last split period: noise % and cell counts
    // oscillate with it.
    std::unique_ptr<progress::Bar> progress_bar;
    if (options.verbose) {
        progress_bar = std::make_unique<progress::Bar>("Segmentation", end_iter);
        progress_bar_set_total = [&](int total) { progress_bar->set_total(total); };
    }
    std::vector<DiagStats> recent_stats;
    recent_stats.reserve(kSplitPeriod);
    auto averaged_values = [&]() -> std::string {
        if (recent_stats.empty()) return {};
        double cells = 0.0, noise = 0.0;
        for (const auto& st : recent_stats) {
            cells += st.ndisp;
            noise += st.noise_pct;
        }
        const double n = static_cast<double>(recent_stats.size());
        return fmt::format("cells={:.0f} noise={:.1f}%", cells / n, noise / n);
    };

    int iters_done = 0;
    bool window_started = false;
    for (int iter = 1; iter <= end_iter; ++iter) {
        iters_done = iter;
        const bool split_now = (iter % kSplitPeriod == 0) || (iter == end_iter);
        // Only the last assignment_history_depth entries feed the vote.
        const bool record_history = iter > end_iter - options.assignment_history_depth;
        std::int64_t n_changed = 0;

        if (record_history && !window_started) {
            // Start of the vote window. The table records exactly the window
            // (it cannot drop entries of an earlier run). The scratch that
            // holds changed molecules keeps the capacity of the first
            // iterations, when far more molecules change: let it regrow to
            // what the window needs.
            window_started = true;
            data.assignment_history = AssignmentVoteTable();
            if (expected) expected->reset(data.n_molecules());
            ws.split_scratch.clear();
        }

        // Serial set-up, so that the region needs no set-up barriers.
        prepare_workspace(data);
        if (has_segments) {
            data.main_segment_per_cell.resize(data.n_components());
        } else {
            // Update prior probabilities: each component's prior = n_samples
            for (auto& comp : data.components) {
                comp.prior_probability = static_cast<double>(comp.n_samples);
            }
        }
        ExpectedCountsAccumulator* const window_acc =
            (expected && record_history) ? expected : nullptr;
        if (record_history) {
            data.assignment_history.begin_push(data.n_molecules(),
                                               static_cast<size_t>(options.assignment_history_depth));
        }

        // One parallel region per iteration: the pool wakes once, and the
        // phases are separated by barriers. Serial work in between runs in
        // `single` blocks, in the order of the serial loop.
        parallel_region([&](ParallelRegion& region) {
            if (has_segments) {
                // Prior probabilities and prior-segmentation bookkeeping, per
                // component, from the grouping of the last M-step: it is
                // still the grouping of the current assignment.
                region.for_each(0, data.n_components(), 2, [&](int ci) {
                    auto& comp = data.components[ci];
                    comp.prior_probability = static_cast<double>(comp.n_samples);
                    data.update_n_mols_per_segment_of(ci, ws.ids_by_comp);
                });
            }

            // E-step — track assignment changes for convergence
            estep_phase(region, data, /*stochastic=*/true,
                        /*rng_salt=*/static_cast<std::uint64_t>(iter), window_acc);
            const std::int64_t changed = apply_phase(region, data);
            if (region.is_master()) n_changed = changed;

            // Periodic connected component splitting
            if (split_now) {
                group_phase(region, data);
                split_phase(region, data);
            }

            // Hard prior constraint at confidence 1, after the E-step and the
            // split, so that the dropped, recorded and maximized assignment is
            // consistent.
            if (prior_consistency) {
                enforce_prior_consistency(region, data, *prior_consistency);
            }

            // Drop components with fewer than kDropThreshold molecules. The
            // grouping is also the one of the M-step.
            group_phase(region, data, [&]() {
                ws.dropping = drop_decide(data, kDropThreshold);
            });
            drop_apply_phase(region, data);

            // History entry (global GUIDs) of the final assignment and
            // components of this iteration
            if (record_history) {
                data.assignment_history.push_rows(region, data.n_molecules(), guid_of);
            }

            // M-step
            maximize_phase(region, data);
        });
        update_noise_density(data);
        if (record_history) data.assignment_history.end_push();

        // Tracing
        trace_n_components(data.n_components_trace, ws.ids_by_comp.offsets, disp_thresh);

        // Fraction of changed assignments (plateau rule)
        change_fracs.push_back(static_cast<double>(n_changed) /
                                static_cast<double>(std::max<std::int64_t>(data.n_molecules(), 1)));
        check_plateau(iter);

        if (options.verbose) {
            const DiagStats diag = compute_diag();
            if (recent_stats.size() == kSplitPeriod) recent_stats.erase(recent_stats.begin());
            recent_stats.push_back(diag);
            if (progress_bar) {
                progress_bar->set_values(averaged_values());
                progress_bar->update(iter);
            }
            if (spdlog::default_logger_raw()->should_log(spdlog::level::debug)) {
                spdlog::debug("Iter {:4d}/{}: {}", iter, end_iter, format_diag(diag));
            }
        }

        if (options.after_iteration) {
            options.plateau_iter = plateau_iter;
            options.end_iter = end_iter;
            options.after_iteration(iter, data.assignment_history.empty());
        }

    }

    options.plateau_iter = plateau_iter;
    options.end_iter = end_iter;
    if (expected && !window_started) expected->reset(data.n_molecules());

    // Refinement phase
    BmmHistorySummary summary;
    // The refinement reads neither the MRF graph nor the loop scratch
    // (drop_unused_components() and maximize() below size and regroup only
    // what they need). Callers read the assignment, its confidence, the
    // cell clusters and the traces, not the component parameters: one
    // M-step after the last change of the assignment gives cluster_per_cell.
    data.adj_list = MoleculeGraph();
    data.workspace = decltype(data.workspace)();
    // Lifespan per GUID; the per-component vector of the summary is filled
    // after the last maximize(), when the component list is final.
    std::vector<int> lifespans;
    if (!data.assignment_history.empty()) {
        // The vote reads the history, the components and the molecule
        // count only. Release the assignment it replaces first, so that
        // it is not alive next to the history and the vote result.
        std::vector<int>().swap(data.assignment);
        auto [new_assign, conf] =
            estimate_assignment_by_history(data.assignment_history, data.cell_of_guid());
        data.assignment = std::move(new_assign);
        data.assignment_confidence = std::move(conf);

        // The lifespans and the vote-window length are the only things read
        // from the assignment history (the largest per-molecule array alive at
        // the end of the loop; nothing below reads it); the change fraction is
        // the loop's own per-iteration series, over the same number of steps.
        summary.stability = estimate_stability(
            data.change_frac_trace, static_cast<int>(data.assignment_history.size()),
            data.n_components_trace, disp_thresh);
        lifespans = data.assignment_history.lifespans();
        data.assignment_history = decltype(data.assignment_history)();

    }

    drop_unused_components(data, 1);  // keep any cell with >= 1 molecule (matches Julia)
    // The history vote and the connectivity heuristic are not aware of
    // the hard prior constraint; re-apply it to the final assignment.
    if (prior_consistency) {
        parallel_region([&](ParallelRegion& region) {
            enforce_prior_consistency(region, data, *prior_consistency);
        });
    }
    maximize(data);

    if (!lifespans.empty()) {
        summary.cell_lifespan.resize(data.n_components(), -1);
        for (int ci = 0; ci < data.n_components(); ++ci) {
            const int g = data.components[ci].guid;
            if (g > 0 && g < static_cast<int>(lifespans.size())) summary.cell_lifespan[ci] = lifespans[g];
        }
    }

    if (options.verbose) {
        spdlog::info("Post-refine: {}", format_diag(compute_diag()));
    }

    // Close the interactive bar and log the stage summary (iterations, wall
    // time, final stats) in both terminal and non-interactive runs.
    if (progress_bar) {
        const DiagStats final_diag = compute_diag();
        progress_bar->finish(iters_done,
            fmt::format("cells={} noise={:.1f}%", final_diag.ndisp, final_diag.noise_pct));
    }

    // Release the BMM loop scratch, which no caller reads.
    data.workspace = decltype(data.workspace)();
    return summary;
}

// Explicit instantiations: dimensionality (2, 3) x molecule-ID type. This
// unit instantiates the narrow type; bmm_algorithm_wide.cpp includes this file
// and instantiates the wide one. One unit per width keeps GCC's per-unit
// inlining budget (--param inline-unit-growth) of the narrow E-step as it was
// with one width: with both in one unit GCC stopped inlining the E-step's
// helpers (add_expected_counts) and the E-step ran 3 % more instructions.
#define BAYSOR_INSTANTIATE_BMM(IDXT)                                                     \
    template BmmHistorySummary bmm<2, IDXT>(BmmData<2, IDXT>&, BmmOptions&);             \
    template BmmHistorySummary bmm<3, IDXT>(BmmData<3, IDXT>&, BmmOptions&);             \
    template EstepStats expect_dirichlet_spatial<2, IDXT>(BmmData<2, IDXT>&, bool,        \
                                                         std::uint64_t);                 \
    template EstepStats expect_dirichlet_spatial<3, IDXT>(BmmData<3, IDXT>&, bool,        \
                                                         std::uint64_t);                 \
    template void maximize<2, IDXT>(BmmData<2, IDXT>&);                                   \
    template void maximize<3, IDXT>(BmmData<3, IDXT>&);                                   \
    template void drop_unused_components<2, IDXT>(BmmData<2, IDXT>&, int);                \
    template void drop_unused_components<3, IDXT>(BmmData<3, IDXT>&, int);

#ifdef BAYSOR_BMM_WIDE_UNIT
BAYSOR_INSTANTIATE_BMM(WideMoleculeIndex)
#else
BAYSOR_INSTANTIATE_BMM(NarrowMoleculeIndex)
#endif

#undef BAYSOR_INSTANTIATE_BMM

} // namespace baysor
