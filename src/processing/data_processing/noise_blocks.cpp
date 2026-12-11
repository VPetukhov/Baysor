#include "baysor/processing/data_processing/noise_blocks.h"

#include "baysor/data_loading/chunk_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace baysor {

namespace {

constexpr char kProbsMagic[8] = {'B', 'N', 'P', 'R', 'O', 'B', 'S', '\0'};
/// Version 2: one quantised signal probability per molecule (version 1 stored
/// both posteriors as doubles).
constexpr std::int32_t kProbsVersion = 2;
/// magic + version + n + one reserved int32 + two reserved int64 words
constexpr std::int64_t kProbsHeaderBytes = 8 + 4 + 4 + 8 + 8 + 8;

/// The in-place E-step sweep of one block. This is the kernel of
/// `fit_noise_probabilities()`: `n1` and `n2` are the global class sizes (the
/// sums over the core molecules of every block), and only `updating_ids`
/// (ascending: the molecules not hard-assigned to noise) are swept, so later
/// molecules of the same pass see the already-updated neighbours.
template<class IdxT>
void sweep_block(
    NoisePosteriors& posteriors,
    const std::vector<double>& pdf1,
    const std::vector<double>& pdf2,
    const MoleculeGraph<IdxT>& adj_list,
    const std::vector<IdxT>& updating_ids,
    const std::vector<double>* min_confidence,
    double n1, double n2
) {
    const bool compact = adj_list.is_compact();
    typename MoleculeGraph<IdxT>::Cursor graph_cursor;
    std::int64_t cursor_row = 0;
    if (compact && adj_list.n_molecules() > 0) graph_cursor = adj_list.cursor(0);

    const std::int64_t m = static_cast<std::int64_t>(updating_ids.size());
    for (std::int64_t ui = 0; ui < m; ++ui) {
        const std::int64_t i = static_cast<std::int64_t>(updating_ids[static_cast<std::size_t>(ui)]);
        double c_d1 = 0.0, c_d2 = 0.0;
        auto on_neighbor = [&](std::int64_t nb, double w) {
            // Parity note (kept from the historical implementation): this is
            // Julia's in-place sweep; later molecules of the same pass see the
            // already-updated neighbours.
            const double ap = posteriors.signal(nb);
            c_d1 += w * ap;
            c_d2 += w * (1.0 - ap);
        };
        if (compact) {
            // updating_ids is ascending: advance the running cursor over the
            // rows that are not updated.
            while (cursor_row < i) {
                adj_list.advance(graph_cursor, cursor_row);
                ++cursor_row;
            }
            adj_list.for_each_neighbor(i, graph_cursor, on_neighbor);
        } else {
            const AdjList<IdxT>& plain = adj_list.plain_list();
            const std::int64_t nc = plain.neighbor_count(i);
            const IdxT* nb_ids = plain.neighbor_ids(i);
            const double* nb_wts = plain.neighbor_weights(i);
            for (std::int64_t j = 0; j < nc; ++j) on_neighbor(nb_ids[j], nb_wts[j]);
        }

        double d1_val = n1 * std::exp(c_d1) * pdf1[static_cast<std::size_t>(i)];
        double d2_val = n2 * std::exp(c_d2) * pdf2[static_cast<std::size_t>(i)];
        double denom = std::max(d1_val + d2_val, 1e-20);
        double p1 = d1_val / denom;

        if (min_confidence) {
            p1 = (*min_confidence)[static_cast<std::size_t>(i)] +
                 p1 * (1.0 - (*min_confidence)[static_cast<std::size_t>(i)]);
        }

        posteriors.set_signal(i, p1);
    }
}

/// Core molecules among the first `n` of a block's mask (the fit's load
/// buffers may be larger than the block: they are sized to the largest one).
std::int64_t count_core(const std::vector<std::uint8_t>& core, std::int64_t n) {
    return static_cast<std::int64_t>(
        std::count(core.begin(), core.begin() + n, static_cast<std::uint8_t>(1)));
}

/// The signal weight of a block: the sum of the signal probabilities over its
/// core molecules, in ascending row order. One pass over the block, no
/// parallel bucketing, so the total does not depend on the thread count.
double core_signal_sum(const NoisePosteriors& posteriors,
                       const std::vector<std::uint8_t>* core,
                       std::int64_t n) {
    if (core == nullptr) {
        double sum = 0.0;
        for (std::int64_t i = 0; i < n; ++i) sum += posteriors.signal(i);
        return sum;
    }
    double sum = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        if ((*core)[static_cast<std::size_t>(i)]) sum += posteriors.signal(i);
    }
    return sum;
}

/// The signal weight of the one-block fit: the historical `parallel_reduce`
/// over the whole block, so that `fit_noise_probabilities()` keeps its bytes
/// at every thread count.
double whole_block_signal_sum(const NoisePosteriors& posteriors, std::int64_t n) {
    return parallel_reduce<double>(0, n, /*bucket_size=*/1024, 0.0,
        [&](std::int64_t b, std::int64_t e, double& acc) {
            for (std::int64_t i = b; i < e; ++i) acc += posteriors.signal(i);
        },
        std::plus<double>());
}

/// Weighted mean and standard deviation from three sums, the arithmetic of
/// `wmean_std()` (which the one-block fit must reproduce bitwise).
std::pair<double, double> mean_std_from_sums(double w, double wx, double wxx) {
    if (w <= 0.0) return {0.0, 0.0};
    double m = wx / w;
    double s2 = (wxx / w) - m * m;
    return {m, std::sqrt(std::max(s2, 0.0))};
}

}  // namespace

std::int64_t noise_probability_bytes(const std::vector<std::int64_t>& block_sizes) {
    std::int64_t total = 0;
    for (std::int64_t n : block_sizes) {
        total += static_cast<std::int64_t>(sizeof(std::uint16_t)) * n;
    }
    return total;
}

std::int64_t noise_probability_file_bytes(std::int64_t n) {
    return kProbsHeaderBytes + static_cast<std::int64_t>(sizeof(std::uint16_t)) * n;
}

void write_noise_probabilities(const std::string& path,
                               const std::vector<std::uint16_t>& signal) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("noise fit: cannot write probabilities to '" + path + "'");
    char header[kProbsHeaderBytes] = {};
    std::memcpy(header, kProbsMagic, sizeof(kProbsMagic));
    std::size_t off = sizeof(kProbsMagic);
    auto put = [&](const void* p, std::size_t n) {
        std::memcpy(header + off, p, n);
        off += n;
    };
    const std::int32_t version = kProbsVersion;
    put(&version, sizeof(version));
    const std::int32_t reserved32 = 0;
    put(&reserved32, sizeof(reserved32));
    const std::int64_t n = static_cast<std::int64_t>(signal.size());
    put(&n, sizeof(n));
    const std::int64_t reserved64a = 0;
    put(&reserved64a, sizeof(reserved64a));
    const std::int64_t reserved64b = 0;
    put(&reserved64b, sizeof(reserved64b));
    out.write(header, static_cast<std::streamsize>(sizeof(header)));
    out.write(reinterpret_cast<const char*>(signal.data()),
              static_cast<std::streamsize>(signal.size() * sizeof(std::uint16_t)));
    out.flush();
    if (!out) throw std::runtime_error("noise fit: cannot write probabilities to '" + path + "'");
}

void read_noise_probabilities(const std::string& path, std::int64_t n,
                              std::vector<std::uint16_t>* signal) {
    if (signal == nullptr) throw std::invalid_argument("noise fit: null posterior vector");
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("noise fit: cannot read probabilities from '" + path + "'");
    char header[kProbsHeaderBytes] = {};
    in.read(header, static_cast<std::streamsize>(sizeof(header)));
    if (!in || std::memcmp(header, kProbsMagic, sizeof(kProbsMagic)) != 0) {
        throw std::runtime_error("noise fit: '" + path + "' is not a noise probability file");
    }
    std::size_t off = sizeof(kProbsMagic);
    auto get = [&](void* p, std::size_t size) {
        std::memcpy(p, header + off, size);
        off += size;
    };
    std::int32_t version = 0;
    get(&version, sizeof(version));
    std::int32_t reserved32 = 0;
    get(&reserved32, sizeof(reserved32));
    std::int64_t stored_n = 0, reserved64a = 0, reserved64b = 0;
    get(&stored_n, sizeof(stored_n));
    get(&reserved64a, sizeof(reserved64a));
    get(&reserved64b, sizeof(reserved64b));
    if (version != kProbsVersion) {
        throw std::runtime_error("noise fit: '" + path + "' has an unsupported format");
    }
    if (stored_n != n) {
        throw std::runtime_error("noise fit: '" + path + "' holds " + std::to_string(stored_n) +
                                 " molecules, the block has " + std::to_string(n));
    }
    signal->resize(static_cast<std::size_t>(n));
    in.read(reinterpret_cast<char*>(signal->data()),
            static_cast<std::streamsize>(signal->size() * sizeof(std::uint16_t)));
    if (!in) throw std::runtime_error("noise fit: truncated probability file '" + path + "'");
}

template<class IdxT>
BlockNoiseFitResult fit_noise_probabilities_blocks(
    const std::vector<NoiseFitBlock<IdxT>*>& blocks,
    const BlockNoiseFitOptions& options
) {
    BlockNoiseFitResult result;
    if (blocks.empty()) return result;

    std::int64_t n_molecules = 0;
    std::int64_t n_core = 0;
    std::vector<std::int64_t> sizes;
    sizes.reserve(blocks.size());
    for (const auto* block : blocks) {
        if (block == nullptr) throw std::invalid_argument("noise fit: null block");
        const std::int64_t n = block->n_molecules();
        sizes.push_back(n);
        n_molecules += n;
    }
    (void)n_molecules;
    // A block keeps its posteriors in memory when it has no probability file;
    // the fill rule of the caller decides that per block.
    const auto in_memory = [&](std::size_t bi) {
        return blocks[bi]->probabilities_path().empty();
    };

    const double q10 = options.q10;
    const double q90 = options.q90;
    result.q10 = q10;
    result.q90 = q90;
    const double init_std = (q90 - q10) / 4.0;
    double mu1 = q10, sigma1 = init_std;
    double mu2 = q90, sigma2 = init_std;
    const double outlier_threshold = q90 + 3.0 * init_std;

    std::vector<NoisePosteriors> memory;   // in-memory posteriors per block
    memory.resize(blocks.size());
    NoisePosteriors workspace;             // the current block in file mode
    std::vector<double> pdf1, pdf2;
    std::vector<IdxT> updating_ids;
    // The streamed reads' buffers: one set for the whole fit, sized once to
    // the largest streamed block. A resident block ignores it, so a fit with
    // everything resident allocates none.
    NoiseLoadBuffers load_buffers;
    std::int64_t largest_block = 0;
    bool any_streamed = false;
    for (const auto* block : blocks) {
        largest_block = std::max(largest_block, block->n_molecules());
        any_streamed = any_streamed || !block->resident();
    }
    if (any_streamed) {
        load_buffers.distances.resize(static_cast<std::size_t>(largest_block));
        load_buffers.core.resize(static_cast<std::size_t>(largest_block));
    }
    // Warm the next streamed block's files on a helper thread while this one
    // computes (see data_loading/chunk_io.h).
    PageCachePrefetcher prefetcher;
    auto prefetch_next = [&](std::size_t bi) {
        for (std::size_t k = 1; k <= blocks.size(); ++k) {
            std::vector<std::string> paths = blocks[(bi + k) % blocks.size()]->prefetch_paths();
            if (paths.empty()) continue;
            prefetcher.start(std::move(paths));
            return;
        }
    };

    // The one-block case is today's in-memory fit: its single class-size sum
    // goes through the historical parallel reduction, so the bytes do not
    // change. Every other block list sums core molecules in a fixed order.
    bool historical_sums = false;

    // ---------------------------------------------------------------- init
    // The initial assignment probabilities: two unweighted Gaussians from the
    // quantiles, the hard assignment of the outliers to noise, one row
    // normalisation. Then the signal weight of the whole fit (the class size
    // the first E-step uses).
    double n1 = 0.0;
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
        NoiseFitBlock<IdxT>& block = *blocks[bi];
        block.load(&load_buffers);
        const std::int64_t n = block.n_molecules();
        const std::vector<double>& distances = block.distances();
        if (static_cast<std::int64_t>(distances.size()) < n ||
            block.graph().n_molecules() != n) {
            throw std::runtime_error("noise fit: a block's arrays disagree on the molecule count");
        }
        if (block.core() != nullptr && static_cast<std::int64_t>(block.core()->size()) < n) {
            throw std::runtime_error("noise fit: the core mask and the distances differ in size");
        }
        n_core += (block.core() == nullptr) ? n : count_core(*block.core(), n);
        if (bi == 0) historical_sums = blocks.size() == 1 && block.core() == nullptr;

        NoisePosteriors* probs = nullptr;
        if (in_memory(bi)) {
            memory[bi].assign(n);
            probs = &memory[bi];
        } else {
            workspace.assign(n);
            probs = &workspace;
        }
        std::vector<double> row1(static_cast<std::size_t>(n));
        std::vector<double> row2(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            const double d = distances[static_cast<std::size_t>(i)];
            row1[static_cast<std::size_t>(i)] = noise_normal_pdf(d, mu1, sigma1);
            row2[static_cast<std::size_t>(i)] = noise_normal_pdf(d, mu2, sigma2);
        }
        for (std::int64_t i = 0; i < n; ++i) {
            if (distances[static_cast<std::size_t>(i)] > outlier_threshold) {
                row1[static_cast<std::size_t>(i)] = 0.0;
                row2[static_cast<std::size_t>(i)] = 1.0;
            }
        }
        for (std::int64_t i = 0; i < n; ++i) {
            const double p1 = row1[static_cast<std::size_t>(i)];
            const double p2 = row2[static_cast<std::size_t>(i)];
            const double row_sum = p1 + p2;
            probs->set_signal(i, row_sum > 0.0 ? p1 / row_sum : p1);
        }
        if (historical_sums) n1 = whole_block_signal_sum(*probs, n);
        else n1 += core_signal_sum(*probs, block.core(), n);
        if (!in_memory(bi))
            write_noise_probabilities(block.probabilities_path(), probs->stored());
        block.release();
    }

    result.n_molecules = n_core;

    // ------------------------------------------------------------- the EM
    int n_iters = options.max_iters;
    std::int64_t total_read_bytes = 0;
    std::int64_t total_write_bytes = 0;
    for (int iter = 0; iter < options.max_iters; ++iter) {
        const auto iter_t0 = std::chrono::steady_clock::now();
        double prefetch_wait = 0.0;
        std::int64_t iter_read_bytes = 0;
        std::int64_t iter_write_bytes = 0;
        std::int64_t loads_bytes = 0;
        double w1 = 0.0, wx1 = 0.0, wxx1 = 0.0;
        double w2 = 0.0, wx2 = 0.0, wxx2 = 0.0;
        double next_n1 = 0.0;
        for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
            NoiseFitBlock<IdxT>& block = *blocks[bi];
            prefetch_wait += prefetcher.wait();
            block.load(&load_buffers);
            loads_bytes += block.load_bytes();
            const std::int64_t n = static_cast<std::int64_t>(block.n_molecules());
            const std::vector<double>& distances = block.distances();
            NoisePosteriors* probs = nullptr;
            if (in_memory(bi)) {
                probs = &memory[bi];
            } else {
                read_noise_probabilities(block.probabilities_path(), n, &workspace.stored());
                drop_page_cache(block.probabilities_path());
                iter_read_bytes += noise_probability_file_bytes(n);
                probs = &workspace;
            }
            // Warm the next streamed block after this one's files are read
            // (see the same note in the MRF loop).
            prefetch_next(bi);

            // The two component densities (order-independent: one entry each).
            pdf1.resize(static_cast<std::size_t>(n));
            pdf2.resize(static_cast<std::size_t>(n));
            parallel_for_static(0, n, [&](std::int64_t i) {
                const double d = distances[static_cast<std::size_t>(i)];
                pdf1[static_cast<std::size_t>(i)] = noise_normal_pdf(d, mu1, sigma1);
                pdf2[static_cast<std::size_t>(i)] = noise_normal_pdf(d, mu2, sigma2);
            });

            updating_ids.clear();
            updating_ids.reserve(static_cast<std::size_t>(n));
            for (std::int64_t i = 0; i < n; ++i) {
                if (!(distances[static_cast<std::size_t>(i)] > outlier_threshold)) {
                    updating_ids.push_back(static_cast<IdxT>(i));
                }
            }

            sweep_block(*probs, pdf1, pdf2, block.graph(), updating_ids,
                        block.min_confidence(), n1, static_cast<double>(n_core) - n1);

            // The M-step sums over the core molecules, ascending: the order of
            // `wmean_std()` over one block.
            const std::vector<std::uint8_t>* core = block.core();
            for (std::int64_t i = 0; i < n; ++i) {
                if (core != nullptr && !(*core)[static_cast<std::size_t>(i)]) continue;
                const double d = distances[static_cast<std::size_t>(i)];
                const double p1 = probs->signal(i);
                const double p2 = probs->noise(i);
                w1 += p1;
                wx1 += p1 * d;
                wxx1 += p1 * d * d;
                w2 += p2;
                wx2 += p2 * d;
                wxx2 += p2 * d * d;
            }
            // The class size of the next E-step. The one-block fit keeps the
            // historical parallel bucketing; several blocks are summed in a
            // fixed order, so the fit does not depend on the thread count.
            if (historical_sums) next_n1 = whole_block_signal_sum(*probs, n);
            else next_n1 += core_signal_sum(*probs, core, n);

            if (!in_memory(bi)) {
                write_noise_probabilities(block.probabilities_path(), probs->stored());
                drop_page_cache(block.probabilities_path());
                iter_write_bytes += noise_probability_file_bytes(n);
            }
            block.release();
        }
        iter_read_bytes += loads_bytes;
        total_read_bytes += iter_read_bytes;
        total_write_bytes += iter_write_bytes;
        result.bytes_per_iteration = iter_read_bytes + iter_write_bytes;

        const auto [new_mu1, raw_sigma1] = mean_std_from_sums(w1, wx1, wxx1);
        const auto [new_mu2, raw_sigma2] = mean_std_from_sums(w2, wx2, wxx2);
        // Prevent degenerate sigma
        const double new_sigma1 = std::max(raw_sigma1, 1e-10);
        const double new_sigma2 = std::max(raw_sigma2, 1e-10);

        // Convergence: max relative parameter change
        const double param_diff = std::max({
            std::abs(new_mu1 - mu1) / std::max(std::abs(mu1), 1e-20),
            std::abs(new_mu2 - mu2) / std::max(std::abs(mu2), 1e-20),
            std::abs(new_sigma1 - sigma1) / std::max(std::abs(sigma1), 1e-20),
            std::abs(new_sigma2 - sigma2) / std::max(std::abs(sigma2), 1e-20),
        });
        result.diffs.push_back(param_diff);
        if (options.log) {
            const double iter_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - iter_t0).count();
            spdlog::info("Noise iteration {}: max_rel_change={:.4g}, {:.1f} s, {:.1f} MB read, "
                         "prefetch wait {:.2f} s.",
                         iter + 1, param_diff, iter_seconds,
                         static_cast<double>(iter_read_bytes) / 1e6, prefetch_wait);
        }
        mu1 = new_mu1;
        sigma1 = new_sigma1;
        mu2 = new_mu2;
        sigma2 = new_sigma2;

        if (param_diff < options.tolerance) {
            n_iters = iter + 1;
            break;
        }
        n1 = next_n1;
    }
    result.n_iters = n_iters;
    result.bytes_read = total_read_bytes;
    result.bytes_written = total_write_bytes;

    if (options.verbose) {
        if (!result.diffs.empty()) {
            spdlog::info("Noise estimation stopped after {} iterations. Error: {:.4g}. Converged: {}.",
                         n_iters, result.diffs.back(), result.diffs.back() <= options.tolerance);
        } else {
            spdlog::info("Noise estimation ran no iteration (max_iters={}).", options.max_iters);
        }
    }

    // Ensure the lower mean is the signal component. The mixture weights are
    // the last E-step's signal sum and the fit's molecule count, as today.
    if (mu1 > mu2) {
        std::swap(mu1, mu2);
        std::swap(sigma1, sigma2);
    }
    double signal_count = 0.0;
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
        NoiseFitBlock<IdxT>& block = *blocks[bi];
        block.load(&load_buffers);
        const std::int64_t n = block.n_molecules();
        if (in_memory(bi)) {
            signal_count += core_signal_sum(memory[bi], block.core(), n);
        } else {
            read_noise_probabilities(block.probabilities_path(), n, &workspace.stored());
            signal_count += core_signal_sum(workspace, block.core(), n);
        }
        block.release();
    }
    result.params = NoiseParams{mu1, sigma1, mu2, sigma2, signal_count,
                                static_cast<double>(n_core), q10, q90};
    return result;
}

#define BAYSOR_INSTANTIATE_NOISE_BLOCKS(IDXT)                                         \
    template BlockNoiseFitResult fit_noise_probabilities_blocks<IDXT>(                \
        const std::vector<NoiseFitBlock<IDXT>*>&, const BlockNoiseFitOptions&);

BAYSOR_INSTANTIATE_NOISE_BLOCKS(NarrowMoleculeIndex)
BAYSOR_INSTANTIATE_NOISE_BLOCKS(WideMoleculeIndex)

#undef BAYSOR_INSTANTIATE_NOISE_BLOCKS

}  // namespace baysor
