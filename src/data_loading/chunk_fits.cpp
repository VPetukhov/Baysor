#include "baysor/data_loading/chunk_fits.h"

#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/noise_blocks.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/xoshiro.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"

#include <nlohmann/json.hpp>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace baysor {

namespace {

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;

double seconds_since(const clock_type::time_point& t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// ============================================================================
// The phase-1 neighbour file (`chunk-<id>.nbr`)
// ============================================================================

constexpr char kNbrMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'N', 'B', 'R', '\0', '\0', '\0'};
constexpr std::int64_t kNbrHeaderBytes = 256;
constexpr std::int32_t kNbrVersion = 1;
constexpr std::int32_t kNbrFlagHasZ = 1 << 0;

/// Sections, in file order: distances (double), core flags (byte), prior
/// labels (int32), edge sources (int32), edge targets (int32), edge lengths
/// (double), counted flags (byte), store rows (int32). All of them are in the
/// chunk's processing (spatial) order; `store_row` maps back to the store
/// file's row order.
struct NbrHeader {
    std::int32_t version = kNbrVersion;
    std::int32_t chunk_id = 0;
    std::int32_t component = 0;
    std::int32_t local_id = 0;
    std::int32_t flags = 0;
    std::int32_t nn_id = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int64_t n_edges = 0;
    std::int64_t n_counted = 0;
    std::int64_t distance_offset = 0;
    std::int64_t core_offset = 0;
    std::int64_t prior_offset = 0;
    std::int64_t src_offset = 0;
    std::int64_t dst_offset = 0;
    std::int64_t length_offset = 0;
    std::int64_t counted_offset = 0;
    std::int64_t row_offset = 0;
    double normalization_factor = 1.0;
    double bbox[6] = {0, 0, 0, 0, 0, 0};
};

void write_nbr_header(std::ofstream& out, const NbrHeader& h) {
    std::array<char, kNbrHeaderBytes> bytes{};
    std::memcpy(bytes.data(), kNbrMagic, sizeof(kNbrMagic));
    std::size_t off = sizeof(kNbrMagic);
    auto put = [&](const void* p, std::size_t n) {
        std::memcpy(bytes.data() + off, p, n);
        off += n;
    };
    put(&h.version, sizeof(h.version));
    put(&h.chunk_id, sizeof(h.chunk_id));
    put(&h.component, sizeof(h.component));
    put(&h.local_id, sizeof(h.local_id));
    put(&h.flags, sizeof(h.flags));
    put(&h.nn_id, sizeof(h.nn_id));
    put(&h.n_rows, sizeof(h.n_rows));
    put(&h.n_core, sizeof(h.n_core));
    put(&h.n_edges, sizeof(h.n_edges));
    put(&h.n_counted, sizeof(h.n_counted));
    put(&h.distance_offset, sizeof(h.distance_offset));
    put(&h.core_offset, sizeof(h.core_offset));
    put(&h.prior_offset, sizeof(h.prior_offset));
    put(&h.src_offset, sizeof(h.src_offset));
    put(&h.dst_offset, sizeof(h.dst_offset));
    put(&h.length_offset, sizeof(h.length_offset));
    put(&h.counted_offset, sizeof(h.counted_offset));
    put(&h.row_offset, sizeof(h.row_offset));
    put(&h.normalization_factor, sizeof(h.normalization_factor));
    put(h.bbox, sizeof(h.bbox));
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

NbrHeader read_nbr_header(std::ifstream& in, const std::string& path) {
    std::array<char, kNbrHeaderBytes> bytes{};
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in || std::memcmp(bytes.data(), kNbrMagic, sizeof(kNbrMagic)) != 0) {
        throw std::runtime_error("chunk fits: '" + path + "' is not a phase-1 neighbour file");
    }
    NbrHeader h;
    std::size_t off = sizeof(kNbrMagic);
    auto get = [&](void* p, std::size_t n) {
        std::memcpy(p, bytes.data() + off, n);
        off += n;
    };
    get(&h.version, sizeof(h.version));
    get(&h.chunk_id, sizeof(h.chunk_id));
    get(&h.component, sizeof(h.component));
    get(&h.local_id, sizeof(h.local_id));
    get(&h.flags, sizeof(h.flags));
    get(&h.nn_id, sizeof(h.nn_id));
    get(&h.n_rows, sizeof(h.n_rows));
    get(&h.n_core, sizeof(h.n_core));
    get(&h.n_edges, sizeof(h.n_edges));
    get(&h.n_counted, sizeof(h.n_counted));
    get(&h.distance_offset, sizeof(h.distance_offset));
    get(&h.core_offset, sizeof(h.core_offset));
    get(&h.prior_offset, sizeof(h.prior_offset));
    get(&h.src_offset, sizeof(h.src_offset));
    get(&h.dst_offset, sizeof(h.dst_offset));
    get(&h.length_offset, sizeof(h.length_offset));
    get(&h.counted_offset, sizeof(h.counted_offset));
    get(&h.row_offset, sizeof(h.row_offset));
    get(&h.normalization_factor, sizeof(h.normalization_factor));
    get(h.bbox, sizeof(h.bbox));
    if (h.version != kNbrVersion || h.n_rows < 0 || h.n_edges < 0 || h.n_core < 0 ||
        h.n_core > h.n_rows || !(h.normalization_factor > 0.0)) {
        throw std::runtime_error("chunk fits: '" + path + "' has an invalid header");
    }
    return h;
}

/// One open `.nbr` file; the section reads seek.
class NbrFile {
public:
    explicit NbrFile(const std::string& path)
        : path_(path), in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("chunk fits: cannot open '" + path + "'");
        header_ = read_nbr_header(in_, path);
    }

    const NbrHeader& header() const { return header_; }
    const std::string& path() const { return path_; }

    template <class T>
    void read(std::int64_t offset, std::int64_t begin, std::int64_t count,
              std::vector<T>* out) {
        out->resize(static_cast<std::size_t>(count));
        if (count == 0) return;
        in_.clear();
        in_.seekg(offset + begin * static_cast<std::int64_t>(sizeof(T)));
        in_.read(reinterpret_cast<char*>(out->data()),
                 static_cast<std::streamsize>(count * static_cast<std::int64_t>(sizeof(T))));
        if (!in_) throw std::runtime_error("chunk fits: truncated phase-1 file '" + path_ + "'");
    }

private:
    std::string path_;
    std::ifstream in_;
    NbrHeader header_;
};

std::int64_t count_ones(const std::vector<std::uint8_t>& flags) {
    return static_cast<std::int64_t>(
        std::count(flags.begin(), flags.end(), static_cast<std::uint8_t>(1)));
}

// ============================================================================
// Value streams and exact quantiles
// ============================================================================

constexpr std::int64_t kHistogramBins = 1 << 20;
constexpr double kLogLo = -30.0;
constexpr double kLogHi = 30.0;
/// A refinement bin larger than this narrows before collecting (a degenerate
/// value set: all distances equal, ...).
constexpr std::int64_t kCollectCap = 4'000'000;
constexpr std::int64_t kReadBlock = 1 << 20;

double clamp_log(double v) {
    if (!(v > kLogLo)) return kLogLo;
    const double hi = std::nextafter(kLogHi, kLogLo);
    return v < hi ? v : hi;
}

std::int64_t histogram_bin(double logv) {
    const double x = (clamp_log(logv) - kLogLo) / (kLogHi - kLogLo) *
                     static_cast<double>(kHistogramBins);
    const auto b = static_cast<std::int64_t>(x);
    return std::clamp<std::int64_t>(b, 0, kHistogramBins - 1);
}

double bin_log_lo(std::int64_t bin) {
    return kLogLo + (kLogHi - kLogLo) * static_cast<double>(bin) /
                    static_cast<double>(kHistogramBins);
}

double bin_log_hi(std::int64_t bin) {
    return kLogLo + (kLogHi - kLogLo) * static_cast<double>(bin + 1) /
                    static_cast<double>(kHistogramBins);
}

std::int64_t sub_bin(double logv, double lo, double hi) {
    const double v = clamp_log(logv);
    if (!(v > lo)) return 0;
    if (!(v < hi)) return kHistogramBins - 1;
    const double x = (v - lo) / (hi - lo) * static_cast<double>(kHistogramBins);
    return std::clamp<std::int64_t>(static_cast<std::int64_t>(x), 0, kHistogramBins - 1);
}

/// Walk every value of the phase-1 files, one chunk at a time:
///  - `on_distance(log10(max(d, 1e-30)), d)` for the k-th neighbour distances
///    of the core molecules (all molecules in the independent mode);
///  - `on_edge(log10(max(v, 1e-30)), v)` for the length `v` of every canonical
///    edge in the piece's normalised units (every edge in the independent
///    mode).
template <class DistSink, class EdgeSink>
void walk_chunk_values(const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
                       double piece_factor, bool all_rows_core,
                       DistSink&& on_distance, EdgeSink&& on_edge) {
    std::vector<double> buffer;
    std::vector<std::uint8_t> flags;
    for (const auto& chunk : chunks) {
        NbrFile file(chunk_nbr_path(dir, chunk.chunk_id));
        const NbrHeader& h = file.header();
        const double ratio = all_rows_core ? 1.0 : chunk.normalization_factor / piece_factor;
        if (h.n_rows > 0) {
            if (!all_rows_core) file.read(h.core_offset, 0, h.n_rows, &flags);
            for (std::int64_t begin = 0; begin < h.n_rows; begin += kReadBlock) {
                const std::int64_t count = std::min(kReadBlock, h.n_rows - begin);
                file.read(h.distance_offset, begin, count, &buffer);
                for (std::int64_t i = 0; i < count; ++i) {
                    if (!all_rows_core && flags[static_cast<std::size_t>(begin + i)] == 0) continue;
                    const double d = buffer[static_cast<std::size_t>(i)];
                    on_distance(std::log10(std::max(d, 1e-30)), d);
                }
            }
        }
        if (h.n_edges > 0) {
            if (!all_rows_core) file.read(h.counted_offset, 0, h.n_edges, &flags);
            for (std::int64_t begin = 0; begin < h.n_edges; begin += kReadBlock) {
                const std::int64_t count = std::min(kReadBlock, h.n_edges - begin);
                file.read(h.length_offset, begin, count, &buffer);
                for (std::int64_t i = 0; i < count; ++i) {
                    if (!all_rows_core && flags[static_cast<std::size_t>(begin + i)] == 0) continue;
                    const double v = buffer[static_cast<std::size_t>(i)] * ratio;
                    on_edge(std::log10(std::max(v, 1e-30)), v);
                }
            }
        }
    }
}

/// The kinds of value stream the fits need.
enum class ValueKind { Distances, LogLengths, LogDeviations, KeptLengths };

/// One stream over the phase-1 files.
struct ValueStream {
    const std::string* dir = nullptr;
    const std::vector<ChunkPhase1Info>* chunks = nullptr;
    double piece_factor = 1.0;
    bool all_rows_core = false;
    ValueKind kind = ValueKind::Distances;
    /// The median (LogDeviations) or the threshold (KeptLengths).
    double origin = 0.0;

    ValueStream with_kind(ValueKind k) const {
        ValueStream s = *this;
        s.kind = k;
        return s;
    }
};

/// Emit the stream's (log value, value) pairs, transformed to its kind.
template <class Sink>
void walk_stream(const ValueStream& stream, Sink&& sink) {
    auto no_distance = [](double, double) {};
    auto no_edge = [](double, double) {};
    auto distance_sink = [&](double logv, double v) {
        if (stream.kind == ValueKind::Distances) sink(logv, v);
    };
    auto edge_sink = [&](double logv, double v) {
        switch (stream.kind) {
            case ValueKind::LogLengths:
                sink(logv, v);
                break;
            case ValueKind::LogDeviations: {
                const double dev = std::abs(logv - stream.origin);
                sink(dev, dev);
                break;
            }
            case ValueKind::KeptLengths:
                if (logv < stream.origin) sink(logv, v);
                break;
            case ValueKind::Distances:
                break;
        }
    };
    if (stream.kind == ValueKind::Distances) {
        walk_chunk_values(*stream.dir, *stream.chunks, stream.piece_factor,
                          stream.all_rows_core, distance_sink, no_edge);
    } else {
        walk_chunk_values(*stream.dir, *stream.chunks, stream.piece_factor,
                          stream.all_rows_core, no_distance, edge_sink);
    }
}

/// A rank of a stream that is being located: the value at `rank` lies in
/// [lo, hi).
struct RankRequest {
    std::int64_t rank = 0;
    std::int64_t below = 0;   ///< values below [lo, hi)
    double lo = kLogLo;
    double hi = kLogHi;
    std::int64_t in_range = 0;
    bool exact = false;
    bool collect = false;     ///< the next pass gathers the values of [lo, hi)
    double log_value = 0.0;
    double raw_value = 0.0;
    std::vector<std::uint64_t> sub_counts;
    std::vector<std::pair<double, double>> collected;
};

/// Locate the bin of a rank in a finished histogram.
RankRequest request_from_histogram(const std::vector<std::uint64_t>& counts,
                                   std::int64_t rank) {
    RankRequest request;
    request.rank = rank;
    std::int64_t below = 0;
    for (std::int64_t bin = 0; bin < kHistogramBins; ++bin) {
        const std::int64_t count = static_cast<std::int64_t>(counts[static_cast<std::size_t>(bin)]);
        if (rank < below + count) {
            request.below = below;
            request.lo = bin_log_lo(bin);
            request.hi = bin_log_hi(bin);
            request.in_range = count;
            request.collect = count <= kCollectCap;
            return request;
        }
        below += count;
    }
    throw std::runtime_error("chunk fits: a quantile rank is outside its histogram");
}

/// Feed one value of a pass to a request.
void feed_request(RankRequest& request, double logv, double value) {
    if (request.exact) return;
    const double v = clamp_log(logv);
    if (v < request.lo || !(v < request.hi)) return;
    if (request.collect) {
        request.collected.emplace_back(logv, value);
    } else {
        if (request.sub_counts.empty()) request.sub_counts.assign(kHistogramBins, 0);
        ++request.sub_counts[static_cast<std::size_t>(sub_bin(logv, request.lo, request.hi))];
    }
}

/// Finish a pass: collect mode sorts and reads the exact value; narrow mode
/// moves to the sub-bin that holds the rank.
void finish_request(RankRequest& request) {
    if (request.exact) return;
    if (request.collect) {
        if (static_cast<std::int64_t>(request.collected.size()) != request.in_range) {
            throw std::runtime_error("chunk fits: a refinement bin changed between passes");
        }
        // (log value, raw value): the order of the raw values (log10 is
        // monotone), ties in the log broken by the value itself.
        std::sort(request.collected.begin(), request.collected.end());
        const auto& hit = request.collected[static_cast<std::size_t>(request.rank - request.below)];
        request.log_value = hit.first;
        request.raw_value = hit.second;
        request.exact = true;
        std::vector<std::pair<double, double>>().swap(request.collected);
        std::vector<std::uint64_t>().swap(request.sub_counts);
        return;
    }
    // Narrow to the sub-bin that holds the rank.
    const std::int64_t rel = request.rank - request.below;
    std::int64_t below = 0;
    for (std::int64_t bin = 0; bin < kHistogramBins; ++bin) {
        const std::int64_t count =
            static_cast<std::int64_t>(request.sub_counts[static_cast<std::size_t>(bin)]);
        if (rel < below + count) {
            const double lo = request.lo;
            const double hi = request.hi;
            request.below += below;
            request.lo = lo + (hi - lo) * static_cast<double>(bin) /
                               static_cast<double>(kHistogramBins);
            request.hi = lo + (hi - lo) * static_cast<double>(bin + 1) /
                               static_cast<double>(kHistogramBins);
            request.in_range = count;
            request.collect = count <= kCollectCap;
            if (request.collect) std::vector<std::uint64_t>().swap(request.sub_counts);
            else std::fill(request.sub_counts.begin(), request.sub_counts.end(), 0u);
            return;
        }
        below += count;
    }
    throw std::runtime_error("chunk fits: a refinement rank is outside its bin");
}

bool any_pending(const std::vector<RankRequest>& requests) {
    for (const auto& r : requests) if (!r.exact) return true;
    return false;
}

/// Resolve the requests of two streams that are both the plain value streams
/// (distances, log lengths) with shared passes.
void resolve_pair(const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
                  double piece_factor, bool all_rows_core,
                  std::vector<RankRequest>* distance_requests,
                  std::vector<RankRequest>* edge_requests, int* passes) {
    for (int round = 0; round < 128; ++round) {
        const bool want_distance = any_pending(*distance_requests);
        const bool want_edge = any_pending(*edge_requests);
        if (!want_distance && !want_edge) return;
        auto dist_sink = [&](double logv, double v) {
            for (auto& r : *distance_requests) feed_request(r, logv, v);
        };
        auto edge_sink = [&](double logv, double v) {
            for (auto& r : *edge_requests) feed_request(r, logv, v);
        };
        auto no_distance = [](double, double) {};
        auto no_edge = [](double, double) {};
        if (want_distance && want_edge) {
            walk_chunk_values(dir, chunks, piece_factor, all_rows_core, dist_sink, edge_sink);
        } else if (want_distance) {
            walk_chunk_values(dir, chunks, piece_factor, all_rows_core, dist_sink, no_edge);
        } else {
            walk_chunk_values(dir, chunks, piece_factor, all_rows_core, no_distance, edge_sink);
        }
        ++*passes;
        for (auto* list : {distance_requests, edge_requests}) {
            for (auto& r : *list) finish_request(r);
        }
    }
    throw std::runtime_error("chunk fits: a quantile refinement did not converge");
}

/// Resolve the requests of one (possibly derived) stream.
void resolve_stream(const ValueStream& stream, std::vector<RankRequest>* requests, int* passes) {
    for (int round = 0; round < 128; ++round) {
        if (!any_pending(*requests)) return;
        walk_stream(stream, [&](double logv, double v) {
            for (auto& r : *requests) feed_request(r, logv, v);
        });
        ++*passes;
        for (auto& r : *requests) finish_request(r);
    }
    throw std::runtime_error("chunk fits: a quantile refinement did not converge");
}

/// The histogram of a stream.
std::vector<std::uint64_t> stream_histogram(const ValueStream& stream, std::int64_t* total,
                                            int* passes) {
    std::vector<std::uint64_t> counts(kHistogramBins, 0);
    std::int64_t n = 0;
    walk_stream(stream, [&](double logv, double) {
        ++counts[static_cast<std::size_t>(histogram_bin(logv))];
        ++n;
    });
    ++*passes;
    *total = n;
    return counts;
}

/// One quantile of a stream: the rank interpolation and the requests that
/// resolve its two values.
struct QuantileRequest {
    QuantileInterpolation interpolation;
    int first = 0;   ///< index in the request list
    int count = 1;   ///< 1 when both ranks are the same value
    bool log_space = false;
};

QuantileRequest make_quantile(const std::vector<std::uint64_t>& counts, std::int64_t total,
                              double p, bool log_space, std::vector<RankRequest>* requests) {
    QuantileRequest out;
    out.interpolation = quantile_interpolation(total, p);
    out.log_space = log_space;
    out.first = static_cast<int>(requests->size());
    requests->push_back(request_from_histogram(counts, out.interpolation.lo));
    if (out.interpolation.lo != out.interpolation.hi) {
        requests->push_back(request_from_histogram(counts, out.interpolation.hi));
        out.count = 2;
    }
    return out;
}

/// The quantile value with `quantile_sorted()`'s interpolation.
double interpolate_quantile(const std::vector<RankRequest>& requests,
                            const QuantileRequest& q) {
    const RankRequest& lo = requests[static_cast<std::size_t>(q.first)];
    const double lo_value = q.log_space ? lo.log_value : lo.raw_value;
    if (q.count == 1) return lo_value;
    const RankRequest& hi = requests[static_cast<std::size_t>(q.first + 1)];
    const double hi_value = q.log_space ? hi.log_value : hi.raw_value;
    return lo_value * (1.0 - q.interpolation.frac) + hi_value * q.interpolation.frac;
}

// ============================================================================
// Phase 1
// ============================================================================

template <class IdxT>
ChunkPhase1Info phase1_one(const std::string& dir, const ChunkStore& store, int chunk_id,
                           int nn_id) {
    const auto t0 = clock_type::now();
    ChunkPhase1Info info;
    info.chunk_id = chunk_id;
    info.nn_id = nn_id;

    MoleculeData data = store.load_chunk(chunk_id);
    std::vector<std::uint8_t> core;
    store.load_flags(chunk_id, &core);
    const std::int64_t n = data.n_molecules();
    if (n <= 0) {
        throw std::runtime_error("chunk fits: chunk " + std::to_string(chunk_id) + " has no rows");
    }
    if (data.input_row.empty()) {
        throw std::runtime_error("chunk fits: chunk " + std::to_string(chunk_id) +
                                 " has no input rows (the store must record them)");
    }
    if (n > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("chunk fits: chunk " + std::to_string(chunk_id) +
                                 " is too large for a phase-1 file");
    }
    for (const auto& chunk : store.meta().chunks) {
        if (chunk.id != chunk_id) continue;
        info.component = chunk.component;
        info.local_id = chunk.local_id;
    }
    info.rows = n;
    info.core_rows = count_ones(core);
    info.has_z = data.is_3d();

    // The monolith's processing order, so that a piece that fits one chunk
    // reproduces the monolith's confidence stage bitwise.
    std::vector<IdxT> order = spatial_molecule_order<IdxT>(data);
    if (!order.empty()) {
        permute_molecules(data, order);
        permute_to_order(core, order);
        permute_to_order(data.input_row, order);
    }
    std::vector<std::int32_t> store_row(static_cast<std::size_t>(n));
    for (std::int64_t j = 0; j < n; ++j) {
        store_row[static_cast<std::size_t>(j)] =
            static_cast<std::int32_t>(order.empty() ? j : order[static_cast<std::size_t>(j)]);
    }

    // Today's confidence stage: the k-th neighbour distances and the
    // unfiltered graph. The graph's duplicate-point jitter draws from the
    // global RNG; phase 1 starts it from the process's initial seed and
    // restores the state afterwards, so a chunk's graph is a function of the
    // chunk's molecules only. A piece that fits one chunk then gets exactly
    // the monolith's graph, and the order the chunks are processed in does not
    // matter.
    Eigen::MatrixXd pos = data.position_matrix();
    std::vector<double> distances = knn_kth_distances<IdxT>(pos, nn_id + 1, nn_id);
    const std::array<std::uint64_t, 4> saved_rng_state = global_xoshiro_rng().state();
    reset_global_xoshiro_rng();
    AdjacencyResult<IdxT> edges =
        adjacency_list<IdxT>(std::move(pos), /*filter=*/false, /*n_mads=*/2.0,
                             /*k_adj=*/5, AdjacencyType::Auto);
    global_xoshiro_rng().set_state(saved_rng_state);

    // The exact bounding box of the chunk: the union over the chunks is the
    // piece's, which fixes the normalisation factor of the piece's quantiles.
    {
        const auto [x0, x1] = std::minmax_element(data.x.begin(), data.x.end());
        const auto [y0, y1] = std::minmax_element(data.y.begin(), data.y.end());
        info.x_min = *x0;
        info.x_max = *x1;
        info.y_min = *y0;
        info.y_max = *y1;
        if (info.has_z) {
            const auto [z0, z1] = std::minmax_element(data.z.begin(), data.z.end());
            info.z_min = *z0;
            info.z_max = *z1;
        }
    }
    info.normalization_factor = edges.normalization_factor;

    // The canonical edges: an edge is counted by the chunk that owns its
    // smaller input row, so every edge of the piece is counted exactly once
    // and an edge between two chunks is not counted twice.
    const std::int64_t n_edges = static_cast<std::int64_t>(edges.edge_src.size());
    std::vector<std::uint8_t> counted(static_cast<std::size_t>(n_edges), 0);
    std::int64_t n_counted = 0;
    for (std::int64_t e = 0; e < n_edges; ++e) {
        const std::size_t lo = static_cast<std::size_t>(edges.edge_src[static_cast<std::size_t>(e)]);
        const std::size_t hi = static_cast<std::size_t>(edges.edge_dst[static_cast<std::size_t>(e)]);
        const bool smaller_is_lo = data.input_row[lo] <= data.input_row[hi];
        if (core[smaller_is_lo ? lo : hi]) {
            counted[static_cast<std::size_t>(e)] = 1;
            ++n_counted;
        }
    }
    info.edges = n_edges;
    info.counted_edges = n_counted;

    // The prior labels (for the confidence floor) and the core molecules'
    // per-label counts (for the piece's prior-aware n_cells_init).
    std::vector<std::int32_t> prior(static_cast<std::size_t>(n), 0);
    if (!data.prior_segmentation.empty()) {
        int max_label = 0;
        for (int label : data.prior_segmentation) max_label = std::max(max_label, label);
        info.prior_counts.assign(static_cast<std::size_t>(max_label) + 1, 0);
        for (std::int64_t i = 0; i < n; ++i) {
            const int label = data.prior_segmentation[static_cast<std::size_t>(i)];
            prior[static_cast<std::size_t>(i)] = label;
            if (core[static_cast<std::size_t>(i)] && label >= 0) {
                ++info.prior_counts[static_cast<std::size_t>(label)];
            }
        }
    }

    // The file: header, then the sections.
    NbrHeader header;
    header.chunk_id = chunk_id;
    header.component = info.component;
    header.local_id = info.local_id;
    header.flags = info.has_z ? kNbrFlagHasZ : 0;
    header.nn_id = nn_id;
    header.n_rows = n;
    header.n_core = info.core_rows;
    header.n_edges = n_edges;
    header.n_counted = n_counted;
    header.normalization_factor = info.normalization_factor;
    header.bbox[0] = info.x_min;
    header.bbox[1] = info.x_max;
    header.bbox[2] = info.y_min;
    header.bbox[3] = info.y_max;
    header.bbox[4] = info.z_min;
    header.bbox[5] = info.z_max;
    header.distance_offset = kNbrHeaderBytes;
    header.core_offset = header.distance_offset + n * static_cast<std::int64_t>(sizeof(double));
    header.prior_offset = header.core_offset + n * static_cast<std::int64_t>(sizeof(std::uint8_t));
    header.src_offset = header.prior_offset + n * static_cast<std::int64_t>(sizeof(std::int32_t));
    header.dst_offset = header.src_offset + n_edges * static_cast<std::int64_t>(sizeof(std::int32_t));
    header.length_offset = header.dst_offset + n_edges * static_cast<std::int64_t>(sizeof(std::int32_t));
    header.counted_offset = header.length_offset + n_edges * static_cast<std::int64_t>(sizeof(double));
    header.row_offset = header.counted_offset + n_edges * static_cast<std::int64_t>(sizeof(std::uint8_t));

    std::vector<std::int32_t> src(static_cast<std::size_t>(n_edges));
    std::vector<std::int32_t> dst(static_cast<std::size_t>(n_edges));
    for (std::int64_t e = 0; e < n_edges; ++e) {
        src[static_cast<std::size_t>(e)] =
            static_cast<std::int32_t>(edges.edge_src[static_cast<std::size_t>(e)]);
        dst[static_cast<std::size_t>(e)] =
            static_cast<std::int32_t>(edges.edge_dst[static_cast<std::size_t>(e)]);
    }
    std::vector<IdxT>().swap(edges.edge_src);
    std::vector<IdxT>().swap(edges.edge_dst);

    const std::string path = chunk_nbr_path(dir, chunk_id);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    write_nbr_header(out, header);
    auto write_section = [&](const void* data, std::int64_t bytes) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    };
    write_section(distances.data(), n * static_cast<std::int64_t>(sizeof(double)));
    write_section(core.data(), n * static_cast<std::int64_t>(sizeof(std::uint8_t)));
    write_section(prior.data(), n * static_cast<std::int64_t>(sizeof(std::int32_t)));
    write_section(src.data(), n_edges * static_cast<std::int64_t>(sizeof(std::int32_t)));
    write_section(dst.data(), n_edges * static_cast<std::int64_t>(sizeof(std::int32_t)));
    write_section(edges.edge_dists.data(), n_edges * static_cast<std::int64_t>(sizeof(double)));
    write_section(counted.data(), n_edges * static_cast<std::int64_t>(sizeof(std::uint8_t)));
    write_section(store_row.data(), n * static_cast<std::int64_t>(sizeof(std::int32_t)));
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");

    info.seconds = seconds_since(t0);
    return info;
}

// ============================================================================
// The chunk's noise-fit block: one chunk loaded per E-step
// ============================================================================

template <class IdxT>
class ChunkNoiseBlock : public NoiseFitBlock<IdxT> {
public:
    /// `every_row_core` makes the fit treat the chunk's rows as a run of their
    /// own (the independent mode: the halo rows are the run's molecules).
    ChunkNoiseBlock(std::string nbr_path, std::int64_t n, double ratio,
                    double noise_min_edge_length, bool has_prior,
                    double prior_confidence, std::string probs_path,
                    bool every_row_core)
        : nbr_path_(std::move(nbr_path)), n_(n), ratio_(ratio),
          noise_min_edge_length_(noise_min_edge_length), has_prior_(has_prior),
          prior_confidence_(prior_confidence), probs_path_(std::move(probs_path)),
          every_row_core_(every_row_core) {}

    std::int64_t n_molecules() const override { return n_; }

    void load() override {
        NbrFile file(nbr_path_);
        const NbrHeader& h = file.header();
        if (h.n_rows != n_) {
            throw std::runtime_error("chunk fits: '" + nbr_path_ + "' has " +
                                     std::to_string(h.n_rows) + " rows, expected " +
                                     std::to_string(n_));
        }
        file.read(h.distance_offset, 0, h.n_rows, &distances_);
        file.read(h.core_offset, 0, h.n_rows, &core_);
        all_core_ = every_row_core_ || count_ones(core_) == h.n_rows;
        if (has_prior_) {
            std::vector<std::int32_t> prior;
            file.read(h.prior_offset, 0, h.n_rows, &prior);
            const double floor = prior_confidence_ * prior_confidence_;
            min_confidence_.resize(static_cast<std::size_t>(h.n_rows));
            for (std::int64_t i = 0; i < h.n_rows; ++i) {
                min_confidence_[static_cast<std::size_t>(i)] =
                    prior[static_cast<std::size_t>(i)] > 0 ? floor : 0.0;
            }
        } else {
            min_confidence_.clear();
        }
        std::vector<std::int32_t> src, dst;
        file.read(h.src_offset, 0, h.n_edges, &src);
        file.read(h.dst_offset, 0, h.n_edges, &dst);
        std::vector<double> lengths;
        file.read(h.length_offset, 0, h.n_edges, &lengths);
        // The graph weights are in this chunk's normalised units: the piece's
        // quantile times the piece-to-chunk ratio, the same conversion
        // filter_long_edges() applies to a stored threshold.
        const double min_edge_length = noise_min_edge_length_ * ratio_;
        graph_ = MoleculeGraph<IdxT>();
        if (h.n_edges > 0) {
            if constexpr (std::is_same<IdxT, std::int32_t>::value) {
                graph_ = MoleculeGraph<IdxT>::from_sorted_edges_with_distances(
                    src.data(), dst.data(), lengths.data(), min_edge_length, h.n_edges, h.n_rows);
            } else {
                std::vector<IdxT> wide_src(src.begin(), src.end());
                std::vector<IdxT> wide_dst(dst.begin(), dst.end());
                graph_ = MoleculeGraph<IdxT>::from_sorted_edges_with_distances(
                    wide_src.data(), wide_dst.data(), lengths.data(), min_edge_length,
                    h.n_edges, h.n_rows);
            }
        }
    }

    void release() override {
        std::vector<double>().swap(distances_);
        std::vector<std::uint8_t>().swap(core_);
        std::vector<double>().swap(min_confidence_);
        graph_ = MoleculeGraph<IdxT>();
    }

    const std::vector<double>& distances() const override { return distances_; }
    const MoleculeGraph<IdxT>& graph() const override { return graph_; }
    const std::vector<double>* min_confidence() const override {
        return has_prior_ ? &min_confidence_ : nullptr;
    }
    const std::vector<std::uint8_t>* core() const override {
        return all_core_ ? nullptr : &core_;
    }
    const std::string& probabilities_path() const override { return probs_path_; }

private:
    std::string nbr_path_;
    std::int64_t n_ = 0;
    double ratio_ = 1.0;
    double noise_min_edge_length_ = 0.0;
    bool has_prior_ = false;
    double prior_confidence_ = 0.0;
    std::string probs_path_;
    bool every_row_core_ = false;

    std::vector<double> distances_;
    std::vector<std::uint8_t> core_;
    std::vector<double> min_confidence_;
    bool all_core_ = true;
    MoleculeGraph<IdxT> graph_;
};

// ============================================================================
// The final confidence of a chunk (`chunk-<id>.conf`, store row order)
// ============================================================================

void write_chunk_confidence(const std::string& dir, int chunk_id, const NoiseParams& params,
                            bool has_prior, double prior_confidence) {
    NbrFile file(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = file.header();
    std::vector<double> distances;
    file.read(h.distance_offset, 0, h.n_rows, &distances);
    std::vector<std::int32_t> prior, store_row;
    file.read(h.prior_offset, 0, h.n_rows, &prior);
    file.read(h.row_offset, 0, h.n_rows, &store_row);
    std::vector<double> min_confidence;
    const std::vector<double>* floor = nullptr;
    if (has_prior) {
        const double pc2 = prior_confidence * prior_confidence;
        min_confidence.resize(static_cast<std::size_t>(h.n_rows));
        for (std::int64_t i = 0; i < h.n_rows; ++i) {
            min_confidence[static_cast<std::size_t>(i)] =
                prior[static_cast<std::size_t>(i)] > 0 ? pc2 : 0.0;
        }
        floor = &min_confidence;
    }
    const Eigen::MatrixXd probs = noise_posterior(distances, params, floor);
    std::vector<double> confidence(static_cast<std::size_t>(h.n_rows));
    for (std::int64_t i = 0; i < h.n_rows; ++i) {
        const std::int64_t row = store_row[static_cast<std::size_t>(i)];
        if (row < 0 || row >= h.n_rows) {
            throw std::runtime_error("chunk fits: '" + file.path() + "' has a bad store row");
        }
        confidence[static_cast<std::size_t>(row)] = probs(i, 0);
    }
    const std::string path = chunk_confidence_path(dir, chunk_id);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
    out.write(reinterpret_cast<const char*>(confidence.data()),
              static_cast<std::streamsize>(sizeof(double) * confidence.size()));
    out.flush();
    if (!out) throw std::runtime_error("chunk fits: cannot write '" + path + "'");
}

// ============================================================================
// Piece inputs and helpers
// ============================================================================

struct PieceInputs {
    std::vector<std::string> gene_names;
    std::vector<std::int64_t> gene_counts;
    double scale = -1.0;
    bool has_prior = false;
};

PieceInputs piece_inputs(const ChunkStore& store, int component) {
    PieceInputs inputs;
    for (const auto& c : store.meta().components) {
        if (c.id != component) continue;
        inputs.gene_names = c.gene_names;
        inputs.gene_counts = c.gene_counts;
        inputs.scale = c.scale;
    }
    inputs.has_prior = (store.meta().flags & kChunkHasPrior) != 0;
    if (inputs.gene_names.empty()) {
        throw std::runtime_error("chunk fits: the store has no component " +
                                 std::to_string(component));
    }
    return inputs;
}

std::vector<int> component_chunks(const ChunkStore& store, int component) {
    std::vector<int> ids;
    for (const auto& c : store.meta().chunks) {
        if (c.component == component) ids.push_back(c.id);
    }
    if (ids.empty()) {
        throw std::runtime_error("chunk fits: the store has no chunk of component " +
                                 std::to_string(component));
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::vector<std::int64_t> sum_prior_counts(const std::vector<ChunkPhase1Info>& phase1) {
    std::size_t size = 1;
    for (const auto& c : phase1) size = std::max(size, c.prior_counts.size());
    std::vector<std::int64_t> counts(size, 0);
    for (const auto& c : phase1) {
        for (std::size_t label = 0; label < c.prior_counts.size(); ++label) {
            counts[label] += c.prior_counts[label];
        }
    }
    return counts;
}

bool decide_probabilities_in_memory(int mode, std::int64_t bytes, std::int64_t reserve) {
    if (mode == 1) return true;
    if (mode == 0) return false;
    const MemoryBudget budget = query_memory_budget();
    if (!budget.known) return bytes <= (std::int64_t{2} << 30);
    return static_cast<double>(bytes + reserve) <= 0.5 * budget.available_bytes;
}

int round_share(std::int64_t part, std::int64_t whole, int total) {
    if (whole <= 0 || total <= 0) return std::max(total, 1);
    const long double scaled = static_cast<long double>(total) *
                               static_cast<long double>(part) /
                               static_cast<long double>(whole);
    return std::max(1, static_cast<int>(std::llround(scaled)));
}

/// The prior counts of one chunk over all its rows: what a run on the chunk's
/// core + halo would count (the independent mode).
std::vector<std::int64_t> chunk_prior_counts_all(const std::string& dir, int chunk_id) {
    NbrFile file(chunk_nbr_path(dir, chunk_id));
    const NbrHeader& h = file.header();
    std::vector<std::int32_t> prior;
    file.read(h.prior_offset, 0, h.n_rows, &prior);
    int max_label = 0;
    for (int label : prior) max_label = std::max(max_label, label);
    std::vector<std::int64_t> counts(static_cast<std::size_t>(max_label) + 1, 0);
    for (int label : prior) {
        if (label >= 0) ++counts[static_cast<std::size_t>(label)];
    }
    return counts;
}

/// The chunk's `ChunkFitChunk` entry with the piece's shared model.
ChunkFitChunk shared_chunk_entry(const ChunkPhase1Info& info, int n_cells_init,
                                 const NoiseParams& noise) {
    ChunkFitChunk out;
    out.chunk_id = info.chunk_id;
    out.component = info.component;
    out.local_id = info.local_id;
    out.rows = info.rows;
    out.core_rows = info.core_rows;
    out.edges = info.edges;
    out.n_cells_init = n_cells_init;
    out.normalization_factor = info.normalization_factor;
    out.noise = noise;
    return out;
}

/// The per-chunk cells of a shared piece.
std::vector<ChunkFitChunk> shared_chunks(const std::vector<ChunkPhase1Info>& phase1,
                                         std::int64_t n_core, int piece_cells,
                                         const NoiseParams& noise) {
    std::vector<ChunkFitChunk> out;
    out.reserve(phase1.size());
    for (const auto& info : phase1) {
        out.push_back(shared_chunk_entry(info, round_share(info.core_rows, n_core, piece_cells),
                                         noise));
    }
    return out;
}

template <class IdxT>
BlockNoiseFitResult fit_shared_blocks(const std::string& dir,
                                      const std::vector<ChunkPhase1Info>& phase1,
                                      const ChunkQuantiles& quantiles, double piece_factor,
                                      bool in_memory, const ChunkFitOptions& options,
                                      double prior_confidence, bool has_prior,
                                      std::vector<ChunkFitChunk>* chunks) {
    std::vector<std::unique_ptr<ChunkNoiseBlock<IdxT>>> storage;
    std::vector<NoiseFitBlock<IdxT>*> blocks;
    storage.reserve(phase1.size());
    blocks.reserve(phase1.size());
    for (std::size_t i = 0; i < phase1.size(); ++i) {
        const ChunkPhase1Info& info = phase1[i];
        const double ratio = piece_factor / info.normalization_factor;
        std::string probs_path;
        if (!in_memory) probs_path = chunk_probabilities_path(dir, info.chunk_id);
        storage.push_back(std::make_unique<ChunkNoiseBlock<IdxT>>(
            chunk_nbr_path(dir, info.chunk_id), info.rows, ratio,
            quantiles.noise_min_edge_length, has_prior, prior_confidence,
            std::move(probs_path), /*every_row_core=*/false));
        blocks.push_back(storage.back().get());
    }

    BlockNoiseFitOptions fit_options;
    fit_options.max_iters = options.max_iters;
    fit_options.tolerance = options.tolerance;
    fit_options.verbose = options.verbose;
    fit_options.q10 = quantiles.q10;
    fit_options.q90 = quantiles.q90;
    BlockNoiseFitResult result =
        fit_noise_probabilities_blocks<IdxT>(blocks, in_memory, fit_options);
    for (auto& chunk : *chunks) chunk.iterations = result.n_iters;
    return result;
}

/// One chunk fitted on its own rows (the independent mode).
template <class IdxT>
BlockNoiseFitResult fit_independent_block(const std::string& dir, const ChunkPhase1Info& info,
                                         const ChunkQuantiles& quantiles, bool in_memory,
                                         const ChunkFitOptions& options,
                                         double prior_confidence, bool has_prior,
                                         ChunkFitChunk* chunk) {
    std::string probs_path;
    if (!in_memory) probs_path = chunk_probabilities_path(dir, info.chunk_id);
    ChunkNoiseBlock<IdxT> block(chunk_nbr_path(dir, info.chunk_id), info.rows,
                                /*ratio=*/1.0, quantiles.noise_min_edge_length, has_prior,
                                prior_confidence, std::move(probs_path),
                                /*every_row_core=*/true);
    std::vector<NoiseFitBlock<IdxT>*> blocks{&block};
    BlockNoiseFitOptions fit_options;
    fit_options.max_iters = options.max_iters;
    fit_options.tolerance = options.tolerance;
    fit_options.verbose = options.verbose;
    fit_options.q10 = quantiles.q10;
    fit_options.q90 = quantiles.q90;
    BlockNoiseFitResult result = fit_noise_probabilities_blocks<IdxT>(blocks, in_memory, fit_options);
    chunk->iterations = result.n_iters;
    return result;
}

/// `global-params-<component>.json` (or `chunk-<id>.params.json`).
void write_piece_params(const std::string& path, const GlobalParams& params) {
    write_global_params(path, params);
}

GlobalParams piece_global_params(const PieceInputs& inputs, const ChunkFitOptions& options,
                                 std::int64_t n_molecules, int n_cells_init,
                                 const NoiseParams& noise, const ChunkQuantiles& quantiles) {
    GlobalParams params;
    params.version = kGlobalParamsVersion;
    params.genes = inputs.gene_names;
    params.gene_counts = inputs.gene_counts;
    params.min_molecules_per_gene = options.min_molecules_per_gene;
    params.scale = options.scale > 0 ? options.scale : inputs.scale;
    params.scale_std = options.scale_std;
    params.n_cells_init = n_cells_init;
    params.molecule_count = n_molecules;
    params.noise = noise;
    GraphParams graph;
    graph.long_edge_threshold_log = quantiles.long_edge_threshold_log;
    graph.min_edge_length = quantiles.min_edge_length;
    graph.normalization_factor = quantiles.normalization_factor;
    params.graph = graph;
    return params;
}

void remove_if_exists(const std::string& path) {
    std::error_code ec;
    fs::remove(path, ec);
}

void log_quantiles(const ChunkQuantiles& q) {
    spdlog::info("Chunk quantiles ({} distances, {} edges with {} kept): q10={:.6g}, q90={:.6g}, "
                 "long-edge threshold={:.6g} (log10, {:.6g} in length), min_edge_length={:.6g}, "
                 "noise graph scale={:.6g}, piece normalisation factor={:.6g}; {} pass(es), {:.1f} s.",
                 format_count(q.n_distances), format_count(q.n_edges),
                 format_count(q.n_kept_edges), q.q10, q.q90, q.long_edge_threshold_log,
                 std::pow(10.0, q.long_edge_threshold_log), q.min_edge_length,
                 q.noise_min_edge_length, q.normalization_factor, q.passes, q.seconds);
}

void log_noise(const std::string& prefix, const NoiseParams& noise, int iterations) {
    spdlog::info("{} signal mu={:.6g}, sigma={:.6g}; noise mu={:.6g}, sigma={:.6g}; "
                 "signal_count={:.6g} of {:.0f}{}.", prefix, noise.signal_mu, noise.signal_sigma,
                 noise.noise_mu, noise.noise_sigma, noise.signal_count, noise.molecule_count,
                 iterations > 0 ? ", " + std::to_string(iterations) + " iteration(s)" : "");
}

}  // namespace

// ============================================================================
// Public entry points
// ============================================================================

std::string chunk_nbr_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".nbr")).string();
}

std::string chunk_confidence_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".conf")).string();
}

std::string chunk_probabilities_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".probs")).string();
}

std::string chunk_component_params_path(const std::string& dir, int component) {
    return (fs::path(dir) / ("global-params-" + std::to_string(component) + ".json")).string();
}

std::string chunk_params_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".params.json")).string();
}

int piece_n_cells_init(std::int64_t n_molecules,
                       const std::vector<std::int64_t>& prior_counts,
                       int min_molecules_per_cell) {
    int inferred = default_param_value("n_cells_init", min_molecules_per_cell, n_molecules);
    if (prior_counts.size() <= 1) return inferred;
    const std::int64_t unassigned = prior_counts[0];
    int active = 0;
    for (std::size_t label = 1; label < prior_counts.size(); ++label) {
        if (prior_counts[label] > 0) ++active;
    }
    if (active <= 0) return inferred;
    constexpr double prior_segment_multiplier = 2.25;
    constexpr double unassigned_multiplier = 2.0;
    int prior_based = static_cast<int>(std::ceil(
        prior_segment_multiplier * static_cast<double>(active) +
        unassigned_multiplier * static_cast<double>(unassigned) /
            std::max(min_molecules_per_cell, 1)));
    prior_based = std::max(prior_based, active);
    return std::min(inferred, prior_based);
}

std::vector<ChunkPhase1Info> write_chunk_phase1(const std::string& dir,
                                                const std::vector<int>& chunk_ids,
                                                int nn_id) {
    ChunkStore store(dir);
    std::vector<ChunkPhase1Info> out;
    out.reserve(chunk_ids.size());
    for (int chunk_id : chunk_ids) {
        std::int64_t rows = 0;
        for (const auto& c : store.meta().chunks) {
            if (c.id == chunk_id) rows = c.core_rows + c.halo_rows;
        }
        if (rows <= 0) {
            throw std::runtime_error("chunk fits: the store has no chunk " + std::to_string(chunk_id));
        }
        if (use_wide_molecule_ids(rows)) {
            out.push_back(phase1_one<WideMoleculeIndex>(dir, store, chunk_id, nn_id));
        } else {
            out.push_back(phase1_one<NarrowMoleculeIndex>(dir, store, chunk_id, nn_id));
        }
    }
    return out;
}

double piece_normalization_factor(const std::vector<ChunkPhase1Info>& chunks) {
    if (chunks.empty()) return 1.0;
    bool has_z = false;
    double x_min = chunks[0].x_min, x_max = chunks[0].x_max;
    double y_min = chunks[0].y_min, y_max = chunks[0].y_max;
    double z_min = chunks[0].z_min, z_max = chunks[0].z_max;
    for (const auto& c : chunks) {
        has_z = has_z || c.has_z;
        x_min = std::min(x_min, c.x_min);
        x_max = std::max(x_max, c.x_max);
        y_min = std::min(y_min, c.y_min);
        y_max = std::max(y_max, c.y_max);
        z_min = std::min(z_min, c.z_min);
        z_max = std::max(z_max, c.z_max);
    }
    double mx = std::max(x_max - x_min, y_max - y_min);
    if (has_z) mx = std::max(mx, z_max - z_min);
    return mx > 0.0 ? mx * 1.1 : 1.0;
}

ChunkQuantiles compute_chunk_quantiles(const std::string& dir,
                                       const std::vector<ChunkPhase1Info>& chunks,
                                       double piece_factor, bool all_rows_core) {
    const auto t0 = clock_type::now();
    ChunkQuantiles out;
    out.normalization_factor = piece_factor;
    int passes = 0;

    ValueStream distances;
    distances.dir = &dir;
    distances.chunks = &chunks;
    distances.piece_factor = piece_factor;
    distances.all_rows_core = all_rows_core;
    distances.kind = ValueKind::Distances;
    const ValueStream lengths = distances.with_kind(ValueKind::LogLengths);

    // One pass over the distance and the edge sections: the two coarse
    // histograms.
    std::vector<std::uint64_t> distance_counts(kHistogramBins, 0);
    std::vector<std::uint64_t> length_counts(kHistogramBins, 0);
    std::int64_t n_distances = 0, n_edges = 0;
    walk_chunk_values(dir, chunks, piece_factor, all_rows_core,
        [&](double logv, double) {
            ++distance_counts[static_cast<std::size_t>(histogram_bin(logv))];
            ++n_distances;
        },
        [&](double logv, double) {
            ++length_counts[static_cast<std::size_t>(histogram_bin(logv))];
            ++n_edges;
        });
    ++passes;
    out.n_distances = n_distances;
    out.n_edges = n_edges;
    if (n_distances == 0) throw std::runtime_error("chunk fits: the piece has no molecule");
    if (n_edges == 0) throw std::runtime_error("chunk fits: the piece has no graph edge");

    // The start quantiles of the noise fit and the edge quantiles of the
    // noise graph and of the segmentation graph.
    std::vector<RankRequest> distance_requests;
    std::vector<RankRequest> length_requests;
    const QuantileRequest q10 =
        make_quantile(distance_counts, n_distances, 0.1, false, &distance_requests);
    const QuantileRequest q90 =
        make_quantile(distance_counts, n_distances, 0.9, false, &distance_requests);
    const QuantileRequest q30 =
        make_quantile(length_counts, n_edges, 0.3, false, &length_requests);
    const QuantileRequest log_median =
        make_quantile(length_counts, n_edges, 0.5, true, &length_requests);
    resolve_pair(dir, chunks, piece_factor, all_rows_core, &distance_requests,
                 &length_requests, &passes);
    out.q10 = interpolate_quantile(distance_requests, q10);
    out.q90 = interpolate_quantile(distance_requests, q90);
    out.noise_min_edge_length = interpolate_quantile(length_requests, q30);
    const double median_log = interpolate_quantile(length_requests, log_median);

    // The long-edge threshold: median + 2 MAD of the log lengths, the rule of
    // filter_long_edges() (MAD normalised by 1.4826).
    ValueStream deviations = lengths.with_kind(ValueKind::LogDeviations);
    deviations.origin = median_log;
    std::int64_t n_deviations = 0;
    const std::vector<std::uint64_t> deviation_counts =
        stream_histogram(deviations, &n_deviations, &passes);
    std::vector<RankRequest> deviation_requests;
    const QuantileRequest mad =
        make_quantile(deviation_counts, n_deviations, 0.5, false, &deviation_requests);
    resolve_stream(deviations, &deviation_requests, &passes);
    double mad_value = interpolate_quantile(deviation_requests, mad);
    mad_value *= 1.4826;
    out.long_edge_threshold_log = median_log + 2.0 * mad_value;

    // The 30 % quantile of the kept lengths (the segmentation graph's
    // min_edge_length).
    ValueStream kept = lengths.with_kind(ValueKind::KeptLengths);
    kept.origin = out.long_edge_threshold_log;
    std::int64_t n_kept = 0;
    const std::vector<std::uint64_t> kept_counts = stream_histogram(kept, &n_kept, &passes);
    out.n_kept_edges = n_kept;
    if (n_kept > 0) {
        std::vector<RankRequest> kept_requests;
        const QuantileRequest kept_q =
            make_quantile(kept_counts, n_kept, 0.3, false, &kept_requests);
        resolve_stream(kept, &kept_requests, &passes);
        out.min_edge_length = interpolate_quantile(kept_requests, kept_q);
    } else {
        out.min_edge_length = out.noise_min_edge_length;
    }

    out.passes = passes;
    out.seconds = seconds_since(t0);
    return out;
}

ChunkComponentFit fit_chunk_component(const std::string& dir, int component,
                                      const ChunkFitOptions& options) {
    ChunkStore store(dir);
    ChunkComponentFit out;
    out.component = component;
    out.shared = options.shared;
    const PieceInputs inputs = piece_inputs(store, component);
    const std::vector<int> ids = component_chunks(store, component);

    ChunkFitOptions opts = options;
    if (opts.nn_id <= 0) {
        opts.nn_id = std::max(static_cast<int>(inputs.gene_names.size()) / 10, 10);
    }

    // ------------------------------------------------------------- phase 1
    const auto t1 = clock_type::now();
    std::vector<ChunkPhase1Info> phase1 = write_chunk_phase1(dir, ids, opts.nn_id);
    out.phase1_seconds = seconds_since(t1);
    if (opts.log) {
        for (const auto& info : phase1) {
            spdlog::info("Chunk {} of piece {} ({} of {}): {} molecules ({} core, {} halo), "
                         "{} edges ({} counted), normalisation factor {:.6g}, {:.1f} s.",
                         info.chunk_id, component, info.local_id, static_cast<int>(phase1.size()),
                         format_count(info.rows), format_count(info.core_rows),
                         format_count(info.rows - info.core_rows), format_count(info.edges),
                         format_count(info.counted_edges), info.normalization_factor,
                         info.seconds);
        }
    }

    std::int64_t n_core = 0;
    for (const auto& info : phase1) n_core += info.core_rows;
    out.n_molecules = n_core;
    const std::vector<std::int64_t> prior_counts = sum_prior_counts(phase1);
    const int piece_cells = opts.n_cells_init > 0
        ? opts.n_cells_init
        : piece_n_cells_init(n_core, prior_counts, opts.min_molecules_per_cell);
    out.n_cells_init = piece_cells;

    if (options.shared) {
        // -------------------------------------------------- the piece's fits
        const double piece_factor = piece_normalization_factor(phase1);
        const auto t2 = clock_type::now();
        out.quantiles = compute_chunk_quantiles(dir, phase1, piece_factor,
                                                /*all_rows_core=*/false);
        out.quantiles_seconds = seconds_since(t2);
        if (opts.log) log_quantiles(out.quantiles);

        std::vector<std::int64_t> sizes;
        sizes.reserve(phase1.size());
        for (const auto& info : phase1) sizes.push_back(info.rows);
        const std::int64_t probs_bytes = noise_probability_bytes(sizes);
        const bool in_memory = decide_probabilities_in_memory(
            opts.probabilities_in_memory, probs_bytes, opts.memory_reserve_bytes);
        out.probabilities_in_memory = in_memory;
        if (opts.log) {
            spdlog::info("Noise fit of piece {}: {} chunk(s), {} of probabilities, kept {}.",
                         component, static_cast<int>(phase1.size()),
                         format_bytes(static_cast<double>(probs_bytes)),
                         in_memory ? "in memory" : "in files");
        }

        std::vector<ChunkFitChunk> chunks =
            shared_chunks(phase1, n_core, piece_cells, NoiseParams{});
        const auto t3 = clock_type::now();
        BlockNoiseFitResult fit;
        if (use_wide_molecule_ids(phase1.front().rows)) {
            fit = fit_shared_blocks<WideMoleculeIndex>(dir, phase1, out.quantiles, piece_factor,
                                                       in_memory, opts, opts.prior_confidence,
                                                       inputs.has_prior, &chunks);
        } else {
            fit = fit_shared_blocks<NarrowMoleculeIndex>(dir, phase1, out.quantiles, piece_factor,
                                                         in_memory, opts, opts.prior_confidence,
                                                         inputs.has_prior, &chunks);
        }
        out.fit_seconds = seconds_since(t3);
        out.params = piece_global_params(inputs, opts, n_core, piece_cells, fit.params,
                                        out.quantiles);
        out.chunks = std::move(chunks);
        for (auto& chunk : out.chunks) chunk.noise = fit.params;
        out.params_path = chunk_component_params_path(dir, component);
        write_piece_params(out.params_path, out.params);
        if (opts.log) {
            log_noise("Noise model of piece " + std::to_string(component) + ":",
                      fit.params, fit.n_iters);
            spdlog::info("Piece {}: {} molecules in {} chunk(s), n_cells_init={} "
                         "({} prior label(s)), parameters written to '{}'.", component,
                         format_count(n_core), static_cast<int>(phase1.size()), piece_cells,
                         prior_counts.size() > 1 ? static_cast<int>(prior_counts.size()) - 1 : 0,
                         out.params_path);
        }
    } else {
        // --------------------------------------------------- each chunk alone
        out.chunks.reserve(phase1.size());
        double quantile_seconds = 0.0;
        double fit_seconds = 0.0;
        for (const auto& info : phase1) {
            const double chunk_factor = piece_normalization_factor({info});
            const auto t2 = clock_type::now();
            const ChunkQuantiles quantiles =
                compute_chunk_quantiles(dir, {info}, chunk_factor, /*all_rows_core=*/true);
            quantile_seconds += seconds_since(t2);
            if (opts.log) log_quantiles(quantiles);
            const std::vector<std::int64_t> chunk_prior =
                chunk_prior_counts_all(dir, info.chunk_id);
            const int cells = opts.n_cells_init > 0
                ? opts.n_cells_init
                : piece_n_cells_init(info.rows, chunk_prior, opts.min_molecules_per_cell);
            std::vector<std::int64_t> sizes{info.rows};
            const bool in_memory = decide_probabilities_in_memory(
                opts.probabilities_in_memory, noise_probability_bytes(sizes),
                opts.memory_reserve_bytes);
            out.probabilities_in_memory = in_memory;

            ChunkFitChunk chunk;
            chunk.chunk_id = info.chunk_id;
            chunk.component = info.component;
            chunk.local_id = info.local_id;
            chunk.rows = info.rows;
            chunk.core_rows = info.core_rows;
            chunk.edges = info.edges;
            chunk.n_cells_init = cells;
            chunk.normalization_factor = info.normalization_factor;
            const auto t3 = clock_type::now();
            BlockNoiseFitResult fit;
            if (use_wide_molecule_ids(info.rows)) {
                fit = fit_independent_block<WideMoleculeIndex>(
                    dir, info, quantiles, in_memory, opts, opts.prior_confidence,
                    inputs.has_prior, &chunk);
            } else {
                fit = fit_independent_block<NarrowMoleculeIndex>(
                    dir, info, quantiles, in_memory, opts, opts.prior_confidence,
                    inputs.has_prior, &chunk);
            }
            fit_seconds += seconds_since(t3);
            chunk.noise = fit.params;
            const GlobalParams params =
                piece_global_params(inputs, opts, info.rows, cells, fit.params, quantiles);
            write_piece_params(chunk_params_path(dir, info.chunk_id), params);
            if (opts.log) {
                log_noise("Noise model of chunk " + std::to_string(info.chunk_id) + ":",
                          fit.params, fit.n_iters);
                spdlog::info("Chunk {}: {} molecules, n_cells_init={}, parameters written to "
                             "'{}'.", info.chunk_id, format_count(info.rows), cells,
                             chunk_params_path(dir, info.chunk_id));
            }
            out.chunks.push_back(std::move(chunk));
        }
        out.quantiles_seconds = quantile_seconds;
        out.fit_seconds = fit_seconds;
    }

    // The final confidence of every row (today's `data.confidence`, in the
    // store's row order) and the E-step scratch.
    const auto t4 = clock_type::now();
    for (const auto& chunk : out.chunks) {
        write_chunk_confidence(dir, chunk.chunk_id, chunk.noise, inputs.has_prior,
                               opts.prior_confidence);
        if (!opts.keep_probabilities) {
            remove_if_exists(chunk_probabilities_path(dir, chunk.chunk_id));
        }
    }
    out.fit_seconds += seconds_since(t4);
    return out;
}

void remove_chunk_fit_files(const std::string& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        const std::string ext = entry.path().extension().string();
        const bool chunk_file = name.rfind("chunk-", 0) == 0 &&
            (ext == ".nbr" || ext == ".probs" || ext == ".conf");
        const bool chunk_params = name.rfind("chunk-", 0) == 0 &&
            (name.find(".params.") != std::string::npos);
        const bool piece_params = name.rfind("global-params-", 0) == 0;
        if (chunk_file || chunk_params || piece_params) fs::remove(entry.path(), ec);
    }
    remove_if_exists((fs::path(dir) / "fits.json").string());
}

void write_chunk_fits_json(const std::string& dir, const std::vector<ChunkComponentFit>& fits) {
    nlohmann::ordered_json pieces = nlohmann::ordered_json::array();
    for (const auto& fit : fits) {
        nlohmann::ordered_json chunks = nlohmann::ordered_json::array();
        for (const auto& chunk : fit.chunks) {
            chunks.push_back({
                {"id", chunk.chunk_id},
                {"local_id", chunk.local_id},
                {"core_molecules", chunk.core_rows},
                {"halo_molecules", chunk.rows - chunk.core_rows},
                {"n_cells_init", chunk.n_cells_init},
                {"iterations", chunk.iterations},
                {"normalization_factor", chunk.normalization_factor},
                {"noise", {
                    {"signal_mu", chunk.noise.signal_mu},
                    {"signal_sigma", chunk.noise.signal_sigma},
                    {"noise_mu", chunk.noise.noise_mu},
                    {"noise_sigma", chunk.noise.noise_sigma},
                    {"signal_count", chunk.noise.signal_count},
                    {"molecule_count", chunk.noise.molecule_count},
                }},
            });
        }
        nlohmann::ordered_json noise = nullptr;
        if (fit.params.noise) {
            noise = {
                {"signal_mu", fit.params.noise->signal_mu},
                {"signal_sigma", fit.params.noise->signal_sigma},
                {"noise_mu", fit.params.noise->noise_mu},
                {"noise_sigma", fit.params.noise->noise_sigma},
                {"signal_count", fit.params.noise->signal_count},
                {"molecule_count", fit.params.noise->molecule_count},
                {"q10", fit.params.noise->q10},
                {"q90", fit.params.noise->q90},
            };
        }
        nlohmann::ordered_json graph = nullptr;
        if (fit.params.graph) {
            graph = {
                {"long_edge_threshold_log", fit.params.graph->long_edge_threshold_log},
                {"min_edge_length", fit.params.graph->min_edge_length},
                {"normalization_factor", fit.params.graph->normalization_factor},
            };
        }
        pieces.push_back({
            {"component", fit.component},
            {"shared_parameters", fit.shared},
            {"probabilities_in_memory", fit.probabilities_in_memory},
            {"n_molecules", fit.n_molecules},
            {"n_cells_init", fit.n_cells_init},
            {"phase1_seconds", fit.phase1_seconds},
            {"quantiles_seconds", fit.quantiles_seconds},
            {"fit_seconds", fit.fit_seconds},
            {"quantiles", {
                {"q10", fit.quantiles.q10},
                {"q90", fit.quantiles.q90},
                {"long_edge_threshold_log", fit.quantiles.long_edge_threshold_log},
                {"min_edge_length", fit.quantiles.min_edge_length},
                {"noise_min_edge_length", fit.quantiles.noise_min_edge_length},
                {"normalization_factor", fit.quantiles.normalization_factor},
                {"n_distances", fit.quantiles.n_distances},
                {"n_edges", fit.quantiles.n_edges},
                {"n_kept_edges", fit.quantiles.n_kept_edges},
                {"passes", fit.quantiles.passes},
            }},
            {"noise", noise},
            {"graph", graph},
            {"chunks", chunks},
        });
    }
    const nlohmann::ordered_json j{
        {"format", "baysor-chunk-fits"},
        {"version", 1},
        {"pieces", pieces},
    };
    write_text_file_atomically((fs::path(dir) / "fits.json").string(), j.dump(2) + "\n");
}

} // namespace baysor
