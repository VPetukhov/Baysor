#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/utils/general.h"
#include "baysor/utils/julia_int_dict.h"
#include "baysor/utils/progress.h"
#include "baysor/utils/thread_pool.h"

#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <memory_resource>
#include <optional>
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
        // Fresh 16-slot dictionaries per E-step call: the table size persists
        // after a grow() and determines the slot order, so it must not leak
        // from one E-step call into the next.
        for (auto& sc : ws.estep) sc.component_weights.reset();
        ws.split_scratch.resize(n_threads);
        ws.mol_pos.resize(static_cast<std::size_t>(n));
    }

    if (static_cast<int>(ws.cluster_mode_arena.size()) != n_threads) {
        ws.cluster_mode_arena.assign(n_threads, std::vector<std::byte>(16384));
    }

    // O(n) loops run over fixed molecule blocks claimed dynamically (a
    // preempted worker then delays a barrier by one small block at most).
    // The block layout depends on the thread count, the results do not.
    const std::int64_t n_blocks = std::clamp<std::int64_t>(
        (n + 4095) / 4096, 1, 4LL * n_threads);
    ws.n_blocks = static_cast<int>(n_blocks);
    ws.block_len = std::max<std::int64_t>(1, (n + n_blocks - 1) / n_blocks);
    ws.group_hist.resize(static_cast<size_t>(n_blocks) * nc);  // nc only shrinks until the next call
    ws.block_count.resize(n_blocks);
    ws.changed.resize(n_blocks);
    ws.seg_op_offsets.resize(nc + 1);
    ws.ids_by_comp.offsets.resize(static_cast<std::size_t>(nc) + 1);
}

// counting_sort_offsets() with the per-group pass shared by the workers; the
// prefix over the group sizes and then `after` run in one single block.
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

// Group molecule ids by component into workspace.ids_by_comp (ids ascending
// inside each group, i.e. the same groups as split_ids(assignment, nc,
// drop_zero=true)) instead of nc freshly allocated vectors per call.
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
static void maximize_phase(ParallelRegion& region, BmmData<N, IdxT>& data,
                           bool freeze_composition, bool freeze_position) {
    BmmWorkspace<IdxT>& ws = data.workspace;
    const std::vector<double>* nuc_probs =
        data.nuclei_prob_per_molecule.empty() ? nullptr : &data.nuclei_prob_per_molecule;

    // Small chunks of a few cells: per-cell work varies widely with the cell
    // size, and preemption on shared hosts is the dominant source of imbalance.
    region.for_each(0, data.n_components(), 2, [&](int ci, int w) {
        const IdxT* mol_ids = ws.ids_by_comp.begin(ci);
        const std::int64_t np = ws.ids_by_comp.size(ci);

        data.components[ci].maximize_indexed(
            data.position_data,
            data.composition_data,
            mol_ids, np,
            nuc_probs,
            data.min_nuclei_frac,
            freeze_position,
            freeze_composition
        );

        // cluster_per_cell: mode of cluster_per_molecule for this component
        // (0 for an empty one)
        if (!data.cluster_per_molecule.empty()) {
            // A std::unordered_map on a per-worker arena instead of the heap:
            // libstdc++'s hashing, bucket policy and iteration order do not
            // depend on the allocator, so ties resolve as with the heap.
            auto& arena = ws.cluster_mode_arena[w];
            std::pmr::monotonic_buffer_resource res(arena.data(), arena.size());
            std::pmr::unordered_map<int, int> cnt(&res);
            for (std::int64_t k = 0; k < np; ++k) {
                cnt[data.cluster_per_molecule[mol_ids[k]]]++;
            }
            int best = 0, best_cnt = 0;
            for (auto& [cl, c] : cnt) {
                if (c > best_cnt) { best_cnt = c; best = cl; }
            }
            data.cluster_per_cell[ci] = best;
        }
    });
}

template<int N, class IdxT>
void maximize(BmmData<N, IdxT>& data, bool freeze_composition, bool freeze_position) {
    prepare_workspace(data, /*estep_and_split=*/false);
    if (!data.cluster_per_molecule.empty()) {
        data.cluster_per_cell.resize(data.n_components());
    }
    parallel_region([&](ParallelRegion& region) {
        group_phase(region, data);
        maximize_phase(region, data, freeze_composition, freeze_position);
    });
    update_noise_density(data);
}

// ============================================================================
// adjust_densities_by_prior_segmentation (E-step helper)
// Port of Julia lines 81-102 in bmm_algorithm.jl
// ============================================================================

template<int N, class IdxT>
static void adjust_densities_by_prior_segmentation(
    std::vector<double>& denses,
    const std::vector<int>& adj_classes,
    int segment_id,
    int largest_cell_id,      // 1-based component ID
    const BmmData<N, IdxT>& data,
    double seg_prior_pow,     // psc * exp(3 psc), loop-invariant
    double sqrt_one_m_psc     // pow(1 - psc, 0.5), loop-invariant
) {
    int seg_size = data.n_molecules_per_segment[segment_id - 1];  // segment_id is 1-based

    // largest_cell_size: min(mols of largest_cell in this segment + 1, seg_size)
    int lc_idx = largest_cell_id - 1;
    int lc_in_seg = 0;
    {
        auto it = data.components[lc_idx].n_molecules_per_segment.find(segment_id);
        if (it != data.components[lc_idx].n_molecules_per_segment.end()) {
            lc_in_seg = it->second;
        }
    }
    int largest_cell_size = std::min(lc_in_seg + 1, seg_size);

    for (int j = 0; j < static_cast<int>(adj_classes.size()); ++j) {
        int c_adj = adj_classes[j];  // 1-based
        if (c_adj == largest_cell_id) continue;

        int c_idx = c_adj - 1;
        int main_seg = (c_idx < static_cast<int>(data.main_segment_per_cell.size()))
                       ? data.main_segment_per_cell[c_idx] : 0;

        int n_cell_mols = 0;
        {
            auto it = data.components[c_idx].n_molecules_per_segment.find(segment_id);
            if (it != data.components[c_idx].n_molecules_per_segment.end()) {
                n_cell_mols = it->second;
            }
        }
        int n_cell_mols_per_seg = std::min(n_cell_mols + 1, seg_size);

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

// Seed for the per-chunk RNG stream of the multi-threaded E-step. Streams are
// keyed by (iteration, fixed-size chunk index), so the outcome is independent
// of scheduling and of the thread count, and differs between iterations.
static std::uint64_t estep_stream_seed(std::uint64_t rng_salt, std::int64_t chunk_idx) {
    auto mix = [](std::uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    return mix(mix(rng_salt + 1) ^ mix(static_cast<std::uint64_t>(chunk_idx) + 0x100000001B3ULL));
}

// Fixed chunk size of the E-step loop. Chunk boundaries must not depend on
// the thread count: the multi-threaded RNG stream is keyed by chunk index.
// 256 balances per-chunk RNG setup against load balance on shared hosts.
static constexpr std::int64_t kEstepChunkSize = 256;

// Add the normalised E-step probabilities of one molecule to the expected
// counts. `classes` are 1-based components (0 = noise); a molecule with no
// candidate or a vanishing total counts as noise. Reads the scores only.
template<int N, class IdxT>
static void add_expected_counts(const BmmData<N, IdxT>& data, std::int64_t mol_id,
                                const std::vector<int>& classes,
                                const std::vector<double>& denses, double sum_d) {
    ExpectedCountsAccumulator& acc = *data.expected_counts;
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
                        std::uint64_t rng_salt) {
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

    // For single-thread parity, continue the same RNG stream used by earlier
    // preprocessing steps such as duplicate-point jitter in normalize_points.
    const bool single_threaded = (thread_pool_size() <= 1);

    region.for_chunks(0, n, kEstepChunkSize, Scheduling::Dynamic,
        [&](std::int64_t chunk_begin, std::int64_t chunk_end, int ti) {
        std::optional<Xoshiro256pp> chunk_rng;
        Xoshiro256pp& rng = single_threaded ? global_xoshiro_rng()
            : chunk_rng.emplace(estep_stream_seed(rng_salt, chunk_begin / kEstepChunkSize));
        auto& comp_weights = ws.estep[ti].component_weights;
        auto& adj_classes  = ws.estep[ti].adj_classes;
        auto& adj_weights  = ws.estep[ti].adj_weights;
        auto& denses       = ws.estep[ti].denses;
        auto graph_cursor = data.adj_list.cursor(chunk_begin);

        for (std::int64_t mol_id = chunk_begin; mol_id < chunk_end; ++mol_id) {
            // ---- aggregate_adjacent_component_weights ----
            // Sum the neighbour weights per class in first-seen order (linear
            // search; typically 1-3 classes). The Julia Dict slot order
            // depends only on the insertion order of the keys, so feeding
            // these sums to the dict in the same order reproduces its slot
            // order and values bitwise; single-class molecules skip it.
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
            if (adj_classes.size() > 1) {
                comp_weights.clear();
                for (size_t j = 0; j < adj_classes.size(); ++j) {
                    comp_weights.add(adj_classes[j], adj_weights[j]);
                }
                adj_classes.clear();
                adj_weights.clear();
                comp_weights.for_each([&](int c_id, double cw) {
                    adj_classes.push_back(c_id);
                    adj_weights.push_back(cw);
                });
            }

            const int n_adj = static_cast<int>(adj_classes.size());
            if (n_adj == 0 && data.confidence[mol_id] >= 1.0) {
                // No adjacent cells and high confidence → stays noise
                new_assignment[mol_id] = 0;
                if (data.expected_counts_active) {
                    data.expected_counts->add_noise(mol_id, 1.0f);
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
            int largest_cell_id   = 0;
            int largest_cell_size = 0;

            for (int j = 0; j < n_adj; ++j) {
                int c_adj = adj_classes[j];    // 1-based
                int c_idx = c_adj - 1;         // 0-based
                const auto& comp = data.components[c_idx];

                // conf * exp(mrf * w) * Component::pdf, with one exp of the
                // summed exponents (may differ from two exps in the last bits)
                double comp_p = comp.prior_probability * comp.confidence
                    * std::exp(data.mrf_strength * adj_weights[j]
                               + comp.position_params.log_pdf(x));
                if (gene >= 0) comp_p *= comp.composition_params.pdf(gene, data.use_gene_smoothing);
                double c_dens = conf * comp_p;

                // TODO(parity): Julia currently uses `< length(cluster_per_cell)`
                // here, which skips the last component from this penalty path.
                // That looks like an indexing quirk rather than intended model
                // behavior, but we keep it for parity for now.
                // Cluster penalty
                if (has_clusters
                    && c_adj > 0
                    && c_adj < static_cast<int>(data.cluster_per_cell.size())
                    && data.cluster_per_cell[c_idx] != mol_cluster) {
                    c_dens *= data.cluster_penalty_mult;
                }

                // Track largest cell for prior segmentation
                if (has_segments && segment_id > 0) {
                    int main_seg = (c_idx < static_cast<int>(data.main_segment_per_cell.size()))
                                   ? data.main_segment_per_cell[c_idx] : 0;
                    if (main_seg == segment_id || main_seg == 0) {
                        int cur_mols = 0;
                        auto it = comp.n_molecules_per_segment.find(segment_id);
                        if (it != comp.n_molecules_per_segment.end()) cur_mols = it->second;
                        int seg_size = (segment_id <= static_cast<int>(data.n_molecules_per_segment.size()))
                                       ? data.n_molecules_per_segment[segment_id - 1] : 1;
                        int cur_mols_per_seg = std::min(cur_mols + 1, seg_size);

                        if (cur_mols_per_seg > largest_cell_size
                            || (cur_mols_per_seg == largest_cell_size
                                && comp.n_samples > (largest_cell_id > 0
                                    ? data.components[largest_cell_id-1].n_samples : 0))) {
                            largest_cell_size = cur_mols_per_seg;
                            largest_cell_id   = c_adj;
                        }
                    }
                }

                denses[j] = c_dens;
            }

            // Prior segmentation adjustment
            if (has_segments && segment_id > 0 && largest_cell_id > 0) {
                adjust_densities_by_prior_segmentation<N, IdxT>(
                    denses, adj_classes, segment_id, largest_cell_id, data,
                    seg_prior_pow, sqrt_one_m_psc);
            }

            // Noise term: only added when confidence < 1.0
            if (conf < 1.0) {
                denses.push_back(
                    (1.0 - conf)
                    * std::exp(data.mrf_strength * bg_comp_weight)
                    * data.noise_density);
                adj_classes.push_back(0);
            }

            // ---- estimate_molecule_cell_assignment ----
            int n_total = static_cast<int>(adj_classes.size());
            double sum_d = 0.0;
            for (double d : denses) sum_d += d;

            if (data.expected_counts_active) {
                add_expected_counts<N, IdxT>(data, mol_id, adj_classes, denses, sum_d);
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
// (the same value on every participant). Work-shared.
template<int N, class IdxT>
static std::int64_t apply_phase(ParallelRegion& region, BmmData<N, IdxT>& data) {
    BmmWorkspace<IdxT>& ws = data.workspace;
    const std::int64_t n = data.n_molecules();
    const int n_blocks = ws.n_blocks;
    const std::int64_t len = ws.block_len;

    if (data.segment_per_molecule.empty()) {
        // Without prior segments assign() only stores the value: count the
        // changes in parallel and swap the vectors.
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

    // BmmData::assign() for a changed molecule with a prior segment does ++
    // in the new component's per-segment map and -- (erasing at 0) in the old
    // one's. Each map must receive its operations in ascending molecule
    // order, as in the serial loop; different maps are independent. So: find
    // the changed molecules per block (ascending), bucket their map
    // operations by component (counting sort, stable), then replay every
    // component's operations in parallel.
    const int nc = data.n_components();
    // The histogram cells hold write positions into seg_ops *relative to the
    // component's start* (counting_sort_offsets). A molecule whose assignment
    // changes contributes at most one operation to a given component (++ when
    // it enters it, -- when it leaves it, never both, since old != new), so a
    // component's operation count is at most the number of molecules, n. In
    // narrow mode n <= INT32_MAX by definition, so the relative positions fit
    // the IdxT (int32) histogram; in wide mode IdxT is int64. No second
    // buffer is needed in either mode.
    IdxT* hist = ws.group_hist.data();
    region.for_each(0, n_blocks, 1, [&](std::int64_t blk) {
        auto& out = ws.changed[static_cast<std::size_t>(blk)].ids;
        IdxT* h = hist + static_cast<size_t>(blk) * nc;
        out.clear();
        std::fill(h, h + nc, IdxT{0});
        const std::int64_t e = std::min(n, (blk + 1) * len);
        for (std::int64_t i = blk * len; i < e; ++i) {
            const int old_c = data.assignment[i];
            const int new_c = ws.new_assignment[i];
            if (old_c == new_c) continue;
            out.push_back(static_cast<IdxT>(i));
            if (data.segment_per_molecule[i] <= 0) continue;
            if (new_c > 0) h[new_c - 1]++;
            if (old_c > 0) h[old_c - 1]++;
        }
    });
    counting_sort_phase(region, hist, n_blocks, nc, ws.seg_op_offsets, [&]() {
        ws.seg_ops.resize(static_cast<std::size_t>(ws.seg_op_offsets[nc]));
        ws.n_changed = 0;
        for (const auto& c : ws.changed) ws.n_changed += static_cast<std::int64_t>(c.ids.size());
    });
    // Operation code: mol + 1 for ++ (molecule enters), -(mol + 1) for --.
    region.for_each(0, n_blocks, 1, [&](std::int64_t blk) {
        IdxT* h = hist + static_cast<size_t>(blk) * nc;
        for (IdxT mol : ws.changed[static_cast<std::size_t>(blk)].ids) {
            const int old_c = data.assignment[static_cast<std::size_t>(mol)];
            const int new_c = ws.new_assignment[static_cast<std::size_t>(mol)];
            if (data.segment_per_molecule[static_cast<std::size_t>(mol)] > 0) {
                // h: this block's write position inside the component,
                // relative to seg_op_offsets[c]
                if (new_c > 0) {
                    ws.seg_ops[static_cast<std::size_t>(ws.seg_op_offsets[new_c - 1] +
                                                        h[new_c - 1]++)] = mol + 1;
                }
                if (old_c > 0) {
                    ws.seg_ops[static_cast<std::size_t>(ws.seg_op_offsets[old_c - 1] +
                                                        h[old_c - 1]++)] = -(mol + 1);
                }
            }
            data.assignment[static_cast<std::size_t>(mol)] = new_c;
        }
    });
    region.for_each(0, nc, 4, [&](int c) {
        auto& seg_map = data.components[c].n_molecules_per_segment;
        for (std::int64_t k = ws.seg_op_offsets[c]; k < ws.seg_op_offsets[c + 1]; ++k) {
            const IdxT op = ws.seg_ops[static_cast<std::size_t>(k)];
            const std::int64_t mol = (op > 0 ? op : -op) - 1;
            const int seg_id = data.segment_per_molecule[static_cast<std::size_t>(mol)];
            if (op > 0) {
                seg_map[seg_id]++;
            } else {
                auto it = seg_map.find(seg_id);
                if (it != seg_map.end()) {
                    it->second--;
                    if (it->second <= 0) seg_map.erase(it);
                }
            }
        }
    });
    return ws.n_changed;
}

template<int N, class IdxT>
EstepStats expect_dirichlet_spatial(BmmData<N, IdxT>& data, bool stochastic,
                                    std::uint64_t rng_salt) {
    std::int64_t n_changed = 0;
    prepare_workspace(data);
    parallel_region([&](ParallelRegion& region) {
        estep_phase(region, data, stochastic, rng_salt);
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
// split_cells_by_connected_components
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
    // mol_ids, so the lookup always hits.
    std::vector<IdxT>& mol_pos = ws.mol_pos;  // sized by prepare_workspace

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

        int cell_id_1 = cell_id_0 + 1;  // 1-based

        // Fast lookup: mol_id → position in mol_ids
        for (std::int64_t k = 0; k < nm; ++k) {
            mol_pos[static_cast<std::size_t>(mol_ids[k])] = static_cast<IdxT>(k);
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
                    const IdxT nk = mol_pos[static_cast<std::size_t>(nb)];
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

template<int N, class IdxT>
void split_cells_by_connected_components(BmmData<N, IdxT>& data) {
    if (data.n_components() == 0) return;
    prepare_workspace(data);
    parallel_region([&](ParallelRegion& region) {
        group_phase(region, data);
        split_phase(region, data);
    });
}

// ============================================================================
// enforce_prior_consistency
// ============================================================================

// With prior_seg_confidence == 1 the prior is a hard constraint: every prior
// segment must end up in exactly one component. The E-step decides per
// molecule, so a segment can get spread over several components or partly
// into noise (issue #117). This pass moves all molecules of every prior
// segment to the component holding most of them (ties: lowest index); a
// segment with no molecule in any component goes to noise. Serial, so the
// result does not depend on the thread count. No-op at psc < 1 or without a
// prior.
template<int N, class IdxT>
static void enforce_prior_consistency(BmmData<N, IdxT>& data) {
    if (data.prior_seg_confidence < 1.0 || data.segment_per_molecule.empty()) return;

    std::unordered_map<int, std::pair<int, int>> best;  // seg -> (component, count)
    for (int ci = 0; ci < data.n_components(); ++ci) {
        for (const auto& [seg, cnt] : data.components[ci].n_molecules_per_segment) {
            auto it = best.find(seg);
            if (it == best.end() || cnt > it->second.second) {
                best[seg] = {ci + 1, cnt};
            }
        }
    }

    const std::int64_t n_mols = data.n_molecules();
    for (std::int64_t i = 0; i < n_mols; ++i) {
        const int seg = data.segment_per_molecule[static_cast<std::size_t>(i)];
        if (seg <= 0) continue;
        auto it = best.find(seg);
        data.assign(i, (it == best.end()) ? 0 : it->second.first);
    }
}

// ============================================================================
// estimate_assignment_by_history
// ============================================================================

template<int N, class IdxT>
std::pair<std::vector<int>, std::vector<double>>
estimate_assignment_by_history(const BmmData<N, IdxT>& data) {
    const std::int64_t n = data.n_molecules();

    if (data.assignment_history.empty()) {
        // Fallback: return current assignment with 0.5 confidence
        std::vector<double> conf(static_cast<std::size_t>(n), 0.5);
        return {data.assignment, std::move(conf)};
    }

    // Build guid → local 1-based ID map
    std::unordered_map<int,int> guid_map;
    for (int i = 0; i < data.n_components(); ++i) {
        guid_map[data.components[i].guid] = i + 1;
    }

    const AssignmentVoteTable& votes = data.assignment_history;

    std::vector<int> reassignment(static_cast<std::size_t>(n), 0);
    std::vector<double> match_frac(static_cast<std::size_t>(n), 0.0);

    // Parallel over fixed blocks of molecules. The vote counts go into a hash
    // map that receives each valid GUID once, in the order in which the
    // history first showed it, with its final count: the same keys inserted
    // in the same order as counting entry by entry, so the map, its iteration
    // order and hence the tie-break are the same. The map lives on a
    // per-block arena (libstdc++'s iteration order does not depend on the
    // allocator).
    constexpr std::int64_t kBlock = 4096;
    parallel_for(0, (n + kBlock - 1) / kBlock, 1, [&](std::int64_t blk) {
        const std::int64_t b = blk * kBlock;
        const std::int64_t e = std::min<std::int64_t>(n, b + kBlock);
        std::vector<std::byte> arena(4096);

        for (std::int64_t i = b; i < e; ++i) {
            // Count frequency of each GUID across history (restricted to the
            // current components and noise)
            std::pmr::monotonic_buffer_resource res(arena.data(), arena.size());
            std::pmr::unordered_map<int, int> freq(&res);
            int valid = 0;
            votes.for_each_value(i, [&](int g, int count) {
                if (g == 0 || guid_map.count(g)) {
                    freq[g] = count;
                    valid += count;
                }
            });

            int best_guid = 0, best_cnt = 0;
            for (auto& [g, c] : freq) {
                if (c > best_cnt) { best_cnt = c; best_guid = g; }
            }

            auto it = guid_map.find(best_guid);
            reassignment[static_cast<std::size_t>(i)] = (it != guid_map.end()) ? it->second : 0;
            match_frac[static_cast<std::size_t>(i)] =
                (valid > 0) ? static_cast<double>(best_cnt) / valid : 0.0;
        }
    });

    // Moved, not copied: a braced return of two named vectors copy-constructs
    // the pair, and at the vote both copies would be alive at once.
    return {std::move(reassignment), std::move(match_frac)};
}

// ============================================================================
// bmm — main EM loop
// ============================================================================

template<int N, class IdxT>
void bmm(BmmData<N, IdxT>& data,
         int min_molecules_drop, int n_iters,
         int assignment_history_depth, bool verbose,
         int component_split_step, bool refine,
         bool freeze_composition, bool freeze_position, bool freeze_components,
         int min_molecules_display, BmmLoopControl* control,
         BmmHistorySummary* history_summary)
{
    // Display threshold: matches Julia's min_molecules_per_cell for the progress bar.
    // Drop threshold: matches Julia's hardcoded min_n_samples=2 in drop_unused_components!
    const int disp_thresh = (min_molecules_display > 0) ? min_molecules_display : min_molecules_drop;

    // Multi-level diagnostic thresholds (mirrors Julia's trace_nums):
    // [max(round(t * min_molecules_per_cell), 1) for t in [0.5, 1.0, 2.0, 5.0]]
    // but we use the display threshold as the "1.0" level.
    // Simplified: report at >=1, >=drop_thresh, >=disp_thresh (omit duplicates).
    // This gives comparable output to Julia's tracer thresholds.
    // Called right after an M-step: the per-cell counts come from its grouping.
    BmmWorkspace<IdxT>& ws = data.workspace;

    // Per-iteration diagnostics. The values are shared by the debug log line
    // and the progress bar; `format_diag` keeps the historical text format.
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
            if (m >= min_molecules_drop)  ++st.nd;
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
        if (min_molecules_drop > 1)
            s += fmt::format(", >={}_segs={}", min_molecules_drop, st.nd);
        if (disp_thresh != min_molecules_drop)
            s += fmt::format(", >={}_cells={}", disp_thresh, st.ndisp);
        return s;
    };

    std::vector<double>& change_fracs = data.change_frac_trace;

    const int start_iter = control ? std::max(control->start_iter, 1) : 1;
    if (start_iter <= 1) change_fracs.clear();
    change_fracs.reserve(n_iters);

    // --iters auto: the loop ends at end_iter, n_iters (the cap) until the
    // plateau rule fires at some t <= n_iters - assignment_history_depth; it
    // then becomes t + assignment_history_depth, so that the vote window (and
    // the expected-count window and the forced last split) follow the
    // plateau, exactly as `--iters t + depth` would run.
    const PlateauRule* const plateau = (control && control->plateau) ? &*control->plateau : nullptr;
    const int last_plateau_iter = n_iters - assignment_history_depth;
    int end_iter = n_iters;
    int plateau_iter = 0;
    std::function<void(int)> progress_bar_set_total;  // set with the progress bar below
    auto check_plateau = [&](int iter) {
        if (!plateau || plateau_iter > 0 || iter > last_plateau_iter) return;
        if (!plateau_reached(change_fracs, data.n_components_trace, iter, disp_thresh, *plateau)) return;
        plateau_iter = iter;
        end_iter = iter + assignment_history_depth;
        if (progress_bar_set_total) progress_bar_set_total(end_iter);
        spdlog::info("Plateau reached at iteration {} (--iters auto): running the {}-iteration vote window, "
                     "stopping at iteration {}.", iter, assignment_history_depth, end_iter);
    };
    if (start_iter > 1) {
        // Resumed from a checkpoint: parameters and trace are restored, only
        // the grouping of the M-step has to be rebuilt.
        prepare_workspace(data);
        parallel_region([&](ParallelRegion& region) { group_phase(region, data); });
        // A checkpoint can be taken at the iteration where the plateau rule
        // fired (its history is still empty): re-evaluate the rule there.
        check_plateau(start_iter - 1);
    } else {
        // Initial maximize to warm-start parameters + trace
        maximize(data, freeze_composition, freeze_position);
        trace_n_components(data, disp_thresh, ws.ids_by_comp);
    }

    const bool has_segments = !data.segment_per_molecule.empty();

    // Expected counts accumulate over the iterations of the history window.
    // This is the last assignment_history_depth iterations, after the
    // plateau (auto) or just before the cap (fixed or no plateau).
    ExpectedCountsAccumulator* const expected = data.expected_counts;
    if (expected) expected->reset(data.n_molecules());

    auto guid_of = [&](std::int64_t i) {
        const int a = data.assignment[i];
        return (a > 0) ? data.components[a - 1].guid : 0;
    };

    // Interactive progress bar (stderr is a terminal and verbose is on).
    // Stats are averaged over the last 3 iterations: cells are split every
    // 3rd iteration, so noise % and cell counts oscillate with that period.
    std::unique_ptr<progress::Bar> progress_bar;
    // A resumed run starts at start_iter; the ETA counts only this run's iterations.
    if (verbose) {
        progress_bar = std::make_unique<progress::Bar>("Segmentation", end_iter, start_iter - 1);
        progress_bar_set_total = [&](int total) { progress_bar->set_total(total); };
    }
    constexpr int kStatWindow = 3;
    std::vector<DiagStats> recent_stats;
    recent_stats.reserve(kStatWindow);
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

    int iters_done = start_iter - 1;
    bool window_started = false;
    for (int iter = start_iter; iter <= end_iter; ++iter) {
        iters_done = iter;
        const bool split_now = (iter % component_split_step == 0) || (iter == end_iter);
        // Only the last assignment_history_depth entries feed the vote.
        const bool record_history = iter > end_iter - assignment_history_depth;
        std::int64_t n_changed = 0;

        if (record_history && !window_started) {
            // Start of the vote window. The table records exactly the window
            // (it cannot drop entries of an earlier run). The scratch that
            // holds changed molecules keeps the capacity of the first
            // iterations, when far more molecules change: let it regrow to
            // what the window needs.
            window_started = true;
            data.assignment_history = AssignmentVoteTable();
            ws.changed.clear();
            std::vector<IdxT>().swap(ws.seg_ops);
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
        if (expected) data.expected_counts_active = record_history;
        if (record_history) {
            data.assignment_history.begin_push(data.n_molecules(),
                                               static_cast<size_t>(assignment_history_depth));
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
            estep_phase(region, data, /*stochastic=*/true, /*rng_salt=*/static_cast<std::uint64_t>(iter));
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
            if (has_segments && data.prior_seg_confidence >= 1.0) {
                region.single([&]() { enforce_prior_consistency(data); });
            }

            // Drop components with fewer than min_molecules_drop molecules
            // (matches Julia's drop_unused_components!(data), which has
            // hardcoded default min_n_samples=2). The grouping is also the one
            // of the M-step.
            group_phase(region, data, [&]() {
                ws.dropping = !freeze_components && drop_decide(data, min_molecules_drop);
            });
            drop_apply_phase(region, data);

            // History entry (global GUIDs) of the final assignment and
            // components of this iteration
            if (record_history) {
                data.assignment_history.push_rows(region, data.n_molecules(), guid_of);
            }

            // M-step
            maximize_phase(region, data, freeze_composition, freeze_position);
        });
        update_noise_density(data);
        if (record_history) data.assignment_history.end_push();
        data.expected_counts_active = false;

        // Tracing
        trace_n_components(data, disp_thresh, ws.ids_by_comp);

        // Fraction of changed assignments (plateau rule)
        change_fracs.push_back(static_cast<double>(n_changed) /
                                static_cast<double>(std::max<std::int64_t>(data.n_molecules(), 1)));
        check_plateau(iter);

        if (verbose) {
            const DiagStats diag = compute_diag();
            if (recent_stats.size() == kStatWindow) recent_stats.erase(recent_stats.begin());
            recent_stats.push_back(diag);
            if (progress_bar) {
                progress_bar->set_values(averaged_values());
                progress_bar->update(iter);
            }
            if (spdlog::default_logger_raw()->should_log(spdlog::level::debug)) {
                spdlog::debug("Iter {:4d}/{}: {}", iter, end_iter, format_diag(diag));
            }
        }

        if (control) {
            control->plateau_iter = plateau_iter;
            control->end_iter = end_iter;
            if (control->after_iteration) control->after_iteration(iter, data.assignment_history.empty());
        }

    }

    if (control) {
        control->plateau_iter = plateau_iter;
        control->end_iter = end_iter;
    }

    // Refinement phase
    if (refine) {
        // The refinement reads neither the MRF graph nor the loop scratch
        // (maximize() below sizes and regroups only what the M-step needs).
        data.adj_list = MoleculeGraph<IdxT>();
        data.workspace = decltype(data.workspace)();
        // GUID -> lifespan of the history summary; the per-component vector is
        // filled after the last maximize(), when the component list is final.
        std::unordered_map<int, int> lifespans;
        if (history_summary != nullptr) history_summary->from_history = !data.assignment_history.empty();
        if (!data.assignment_history.empty()) {
            // The vote reads the history, the components and the molecule
            // count only. Release the assignment it replaces first, so that
            // it is not alive next to the history and the vote result.
            std::vector<int>().swap(data.assignment);
            auto [new_assign, conf] = estimate_assignment_by_history(data);
            data.assignment = std::move(new_assign);
            data.assignment_confidence = std::move(conf);

            // Everything the caller needs from the assignment history is
            // derived here, so that the history can be released before the run
            // continues (it is the largest per-molecule array alive at the end
            // of the loop; nothing below reads it).
            if (history_summary != nullptr) {
                history_summary->stability = estimate_stability(
                    data.assignment_history, data.n_components_trace, disp_thresh);
                lifespans = estimate_component_lifespan(data.assignment_history);
                data.assignment_history = decltype(data.assignment_history)();
            }

            // Prior bookkeeping of the new assignment, for the enforcement below
            data.update_n_mols_per_segment();
            maximize(data);
        }

        if (!freeze_components) {
            drop_unused_components(data, 1);  // keep any cell with >= 1 molecule (matches Julia)
        }
        // The history vote and the connectivity heuristic are not aware of
        // the hard prior constraint; re-apply it to the final assignment.
        enforce_prior_consistency(data);
        maximize(data);

        if (history_summary != nullptr && !lifespans.empty()) {
            history_summary->cell_lifespan.resize(data.n_components(), -1);
            for (int ci = 0; ci < data.n_components(); ++ci) {
                const auto it = lifespans.find(data.components[ci].guid);
                if (it != lifespans.end()) history_summary->cell_lifespan[ci] = it->second;
            }
        }

        if (verbose) {
            spdlog::info("Post-refine: {}", format_diag(compute_diag()));
        }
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
}

// Explicit instantiations: dimensionality (2, 3) x molecule-ID type
// (narrow, wide). The narrow instantiation is the one every run below 2^31
// molecules uses; nothing in it changed except the 64-bit counters.
#define BAYSOR_INSTANTIATE_BMM(IDXT)                                                     \
    template void bmm<2, IDXT>(BmmData<2, IDXT>&, int, int, int, bool, int, bool, bool,  \
                               bool, bool, int, BmmLoopControl*, BmmHistorySummary*);    \
    template void bmm<3, IDXT>(BmmData<3, IDXT>&, int, int, int, bool, int, bool, bool,  \
                               bool, bool, int, BmmLoopControl*, BmmHistorySummary*);    \
    template EstepStats expect_dirichlet_spatial<2, IDXT>(BmmData<2, IDXT>&, bool,        \
                                                         std::uint64_t);                 \
    template EstepStats expect_dirichlet_spatial<3, IDXT>(BmmData<3, IDXT>&, bool,        \
                                                         std::uint64_t);                 \
    template void maximize<2, IDXT>(BmmData<2, IDXT>&, bool, bool);                       \
    template void maximize<3, IDXT>(BmmData<3, IDXT>&, bool, bool);                       \
    template void drop_unused_components<2, IDXT>(BmmData<2, IDXT>&, int);                \
    template void drop_unused_components<3, IDXT>(BmmData<3, IDXT>&, int);                \
    template void split_cells_by_connected_components<2, IDXT>(BmmData<2, IDXT>&);        \
    template void split_cells_by_connected_components<3, IDXT>(BmmData<3, IDXT>&);        \
    template std::pair<std::vector<int>, std::vector<double>>                             \
    estimate_assignment_by_history<2, IDXT>(const BmmData<2, IDXT>&);                     \
    template std::pair<std::vector<int>, std::vector<double>>                             \
    estimate_assignment_by_history<3, IDXT>(const BmmData<3, IDXT>&);

BAYSOR_INSTANTIATE_BMM(NarrowMoleculeIndex)
BAYSOR_INSTANTIATE_BMM(WideMoleculeIndex)

#undef BAYSOR_INSTANTIATE_BMM

} // namespace baysor
