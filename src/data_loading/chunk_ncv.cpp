// The shared NCV colour model of a chunked tissue piece (see chunk_ncv.h and
// notes/limited-memory/chunks/impl-ncv.md).

#include "baysor/data_loading/chunk_ncv.h"

#include "baysor/data_loading/chunk_fits.h"
#include "baysor/data_loading/chunk_runner.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/reporting/color_utils.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/reporting/ncv_fast.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/options.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace baysor {

namespace {

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;

double seconds_since(const clock_type::time_point& t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

struct NcvRows {
    MoleculeData data;
    std::vector<std::uint8_t> core;      // processing order
    std::vector<double> confidence;      // processing order, the fitted posterior
};

std::vector<double> read_confidence(const std::string& path, std::int64_t n) {
    std::vector<double> values(static_cast<std::size_t>(n));
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk ncv: cannot open the confidence '" + path + "'");
    in.read(reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(double)));
    if (!in) throw std::runtime_error("chunk ncv: truncated confidence '" + path + "'");
    return values;
}

/// Load one chunk's rows in the phase-1 processing order, with its core flags
/// and the fitted confidence. One chunk is in memory at a time.
NcvRows load_rows(const ChunkStore& store, const std::string& dir, int chunk_id) {
    NcvRows rows;
    rows.data = store.load_chunk(chunk_id);
    store.load_flags(chunk_id, &rows.core);
    const std::int64_t n = rows.data.n_molecules();
    rows.confidence = read_confidence(chunk_confidence_path(dir, chunk_id), n);
    std::vector<NarrowMoleculeIndex> order = spatial_molecule_order<NarrowMoleculeIndex>(rows.data);
    if (!order.empty()) {
        permute_molecules(rows.data, order);
        permute_to_order(rows.data.input_row, order);
        permute_to_order(rows.core, order);
        permute_to_order(rows.confidence, order);
    }
    return rows;
}

std::vector<std::int64_t> core_ids(const NcvRows& rows) {
    std::vector<std::int64_t> ids;
    ids.reserve(rows.data.n_molecules());
    for (std::int64_t i = 0; i < rows.data.n_molecules(); ++i) {
        if (rows.core[static_cast<std::size_t>(i)]) ids.push_back(i);
    }
    return ids;
}

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct Candidate {
    std::int64_t row = 0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    int gene = 0;
    std::uint64_t key = 0;
};

/// A stable per-molecule key: the input row alone is not unique in every
/// input format (Parquet tiles can restart their row numbers), so the
/// coordinates and the gene id break the ties. The key is only an identity;
/// the fit order uses the same fields explicitly.
std::uint64_t candidate_hash(std::int64_t row, double x, double y, double z, int gene) {
    auto bits = [](double v) {
        std::uint64_t b = 0;
        std::memcpy(&b, &v, sizeof(b));
        return b;
    };
    std::uint64_t h = splitmix64(static_cast<std::uint64_t>(row));
    h = splitmix64(h ^ bits(x));
    h = splitmix64(h ^ bits(y));
    h = splitmix64(h ^ bits(z));
    h = splitmix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(gene)));
    return h;
}

double row_z(const NcvRows& rows, std::int64_t i) {
    return rows.data.z.empty() ? 0.0 : rows.data.z[static_cast<std::size_t>(i)];
}

std::uint64_t row_key(const NcvRows& rows, std::int64_t i) {
    return candidate_hash(rows.data.input_row[static_cast<std::size_t>(i)],
                          rows.data.x[static_cast<std::size_t>(i)],
                          rows.data.y[static_cast<std::size_t>(i)],
                          row_z(rows, i),
                          rows.data.gene[static_cast<std::size_t>(i)]);
}

struct PieceBox {
    double x_min = 0.0;
    double x_max = 0.0;
    double y_min = 0.0;
    double y_max = 0.0;
    std::int64_t n_core = 0;
};

PieceBox piece_box(const std::vector<ChunkPhase1Info>& chunks) {
    PieceBox box;
    box.x_min = chunks.front().x_min;
    box.x_max = chunks.front().x_max;
    box.y_min = chunks.front().y_min;
    box.y_max = chunks.front().y_max;
    for (const auto& c : chunks) {
        box.x_min = std::min(box.x_min, c.x_min);
        box.x_max = std::max(box.x_max, c.x_max);
        box.y_min = std::min(box.y_min, c.y_min);
        box.y_max = std::max(box.y_max, c.y_max);
        box.n_core += c.core_rows;
    }
    return box;
}

/// The weighted median of the chunks' own core-distance medians. A piece that
/// fits one chunk gets exactly today's neighborhood_distance_floor(); for a
/// cut piece the weights are the chunks' core counts.
double global_distance_floor(const std::vector<std::pair<double, std::int64_t>>& floors,
                             std::int64_t n_core) {
    if (floors.empty()) return 1e-15;
    std::vector<std::pair<double, std::int64_t>> sorted = floors;
    std::sort(sorted.begin(), sorted.end());
    const std::int64_t half = std::max<std::int64_t>(1, (n_core + 1) / 2);
    std::int64_t seen = 0;
    for (const auto& [value, weight] : sorted) {
        seen += weight;
        if (seen >= half) return value;
    }
    return sorted.back().first;
}

std::uint64_t anchor_key(const Candidate& c, const PieceBox& box, double cell) {
    return molecule_order_key(c.x, c.y, box.x_min, box.y_min, cell);
}

}  // namespace

namespace {

/// The fast colours' calibration over the chunks of one piece: per chunk, an
/// even sample of its core rows (the chunk's share of the piece's calibration
/// sample) gets its k-neighbour target spread and its per-round spread sums from
/// the chunk's filtered graph -- the graph the chunk's segmentation averages
/// over. The totals give one T for the whole piece.
struct CalibrationTotals {
    FastNcvCalibrationCurve curve;
    std::int64_t chunks = 0;
};

/// The graph the chunk's segmentation builds: the phase-1 unfiltered edges,
/// filtered with the piece's thresholds in the chunk's normalised units.
MoleculeGraph<NarrowMoleculeIndex> chunk_filtered_graph(const std::string& dir, int chunk_id,
                                                        std::int64_t n,
                                                        const GraphParams* graph_params) {
    ChunkEdgeFile edge_file = load_chunk_edge_file(dir, chunk_id);
    if (edge_file.n_rows != n) {
        throw std::runtime_error("chunk ncv: the .nbr file of chunk " + std::to_string(chunk_id) +
                                 " does not match its rows");
    }
    AdjacencyResult<NarrowMoleculeIndex> edges;
    edges.edge_src = std::move(edge_file.src);
    edges.edge_dst = std::move(edge_file.dst);
    edges.edge_dists = std::move(edge_file.lengths);
    edges.normalization_factor = edge_file.normalization_factor;
    filter_long_edges(edges, /*n_mads=*/2.0, graph_params, edges.normalization_factor, nullptr);
    return build_molecule_graph_compact_from_edges<NarrowMoleculeIndex>(edges, n, graph_params,
                                                                       nullptr);
}

}  // namespace

ChunkNcvFitResult fit_chunk_ncv_model(const std::string& dir, int component,
                                      const std::vector<ChunkPhase1Info>& phase1,
                                      const std::vector<std::string>& gene_names,
                                      const ChunkNcvOptions& options) {
    ChunkNcvFitResult result;
    if (!options.enabled || phase1.empty() || gene_names.empty()) return result;
    const auto t_all = clock_type::now();
    const int n_genes = static_cast<int>(gene_names.size());
    const int spatial_k = options.spatial_k > 0
        ? options.spatial_k
        : default_param_value("composition_neighborhood",
                              std::max(3, options.min_molecules_per_cell), -1, n_genes);
    result.spatial_k = spatial_k;

    ChunkStore store(dir);
    const PieceBox box = piece_box(phase1);
    const std::int64_t n_core = box.n_core;
    if (n_core <= 1) {
        spdlog::warn("Chunk NCV: piece {} has {} core molecule(s); no colour model is fitted.",
                     component, n_core);
        return result;
    }
    // The fast colours fit their gene vectors on the pair budget's anchors
    // (k_g = spatial_k), not on the full colours' 100k.
    std::int64_t basis_sample_size = options.basis_sample_size;
    if (options.fast) {
        basis_sample_size = fast_ncv_basis_anchors(n_core, spatial_k);
    }

    // ---------------------------------------------------------- confidence ladder
    const std::array<double, 8> ladder = {0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50};
    std::array<std::int64_t, 8> counts{};
    std::array<std::array<double, 4>, 8> boxes{};
    for (auto& b : boxes) b = {std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()};
    std::vector<std::pair<double, std::int64_t>> chunk_floors;
    chunk_floors.reserve(phase1.size());
    std::vector<std::int64_t> gene_counts(static_cast<std::size_t>(n_genes), 0);

    const auto t_anchor = clock_type::now();
    for (const auto& info : phase1) {
        NcvRows rows = load_rows(store, dir, info.chunk_id);
        const std::vector<std::int64_t> ids = core_ids(rows);
        chunk_floors.emplace_back(
            neighborhood_distance_floor(rows.data.position_matrix(), &ids), info.core_rows);
        for (std::int64_t i = 0; i < rows.data.n_molecules(); ++i) {
            if (!rows.core[static_cast<std::size_t>(i)]) continue;
            const int gene = rows.data.gene[static_cast<std::size_t>(i)];
            if (gene >= 1 && gene <= n_genes) ++gene_counts[static_cast<std::size_t>(gene - 1)];
            const double c = rows.confidence[static_cast<std::size_t>(i)];
            const double x = rows.data.x[static_cast<std::size_t>(i)];
            const double y = rows.data.y[static_cast<std::size_t>(i)];
            for (std::size_t t = 0; t < ladder.size(); ++t) {
                if (c < ladder[t]) continue;
                ++counts[t];
                boxes[t][0] = std::min(boxes[t][0], x);
                boxes[t][1] = std::max(boxes[t][1], x);
                boxes[t][2] = std::min(boxes[t][2], y);
                boxes[t][3] = std::max(boxes[t][3], y);
            }
        }
    }
    const double distance_floor = global_distance_floor(chunk_floors, n_core);
    result.distance_floor = distance_floor;

    // Today's threshold ladder: the first threshold with at least
    // min(basis_sample_size, molecules) candidates; 0.50 when none reaches it.
    const std::int64_t target = std::min<std::int64_t>(basis_sample_size, n_core);
    int chosen = static_cast<int>(ladder.size()) - 1;
    for (std::size_t t = 0; t < ladder.size(); ++t) {
        if (counts[t] >= target) {
            chosen = static_cast<int>(t);
            break;
        }
    }
    const double threshold = ladder[static_cast<std::size_t>(chosen)];
    const std::int64_t n_candidates = counts[static_cast<std::size_t>(chosen)];
    result.chosen_threshold = threshold;
    result.n_candidates = static_cast<int>(n_candidates);
    if (n_candidates <= 1) {
        spdlog::warn("Chunk NCV: piece {} has {} anchor candidate(s) at confidence >= {:.2f}; "
                     "no colour model is fitted.", component, n_candidates, threshold);
        return result;
    }

    const double cell = molecule_order_cell_size(box.x_max - box.x_min, box.y_max - box.y_min,
                                                 n_core);
    auto sort_by_key = [&](std::vector<Candidate>& candidates) {
        std::sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
            const std::uint64_t ka = anchor_key(a, box, cell);
            const std::uint64_t kb = anchor_key(b, box, cell);
            if (ka != kb) return ka < kb;
            if (a.row != b.row) return a.row < b.row;
            if (a.x != b.x) return a.x < b.x;
            if (a.y != b.y) return a.y < b.y;
            if (a.z != b.z) return a.z < b.z;
            return a.gene < b.gene;
        });
        candidates.erase(std::unique(candidates.begin(), candidates.end(),
                                     [](const Candidate& a, const Candidate& b) {
                                         return a.key == b.key;
                                     }), candidates.end());
    };
    auto collect_candidates = [&]() {
        std::vector<Candidate> candidates;
        candidates.reserve(static_cast<std::size_t>(n_candidates));
        for (const auto& info : phase1) {
            NcvRows rows = load_rows(store, dir, info.chunk_id);
            for (std::int64_t i = 0; i < rows.data.n_molecules(); ++i) {
                if (!rows.core[static_cast<std::size_t>(i)]) continue;
                if (rows.confidence[static_cast<std::size_t>(i)] < threshold) continue;
                const std::int64_t row = rows.data.input_row[static_cast<std::size_t>(i)];
                const double x = rows.data.x[static_cast<std::size_t>(i)];
                const double y = rows.data.y[static_cast<std::size_t>(i)];
                const double z = row_z(rows, i);
                const int gene = rows.data.gene[static_cast<std::size_t>(i)];
                candidates.push_back({row, x, y, z, gene,
                                      candidate_hash(row, x, y, z, gene)});
            }
        }
        return candidates;
    };
    // Today's spatial-bin selection, exactly: candidates are already in the
    // global Morton order, so the bin contents and their order are the
    // monolith's for a piece that fits one chunk.
    auto select_exact = [&](const std::vector<Candidate>& candidates) {
        if (static_cast<std::int64_t>(candidates.size()) <= target) return candidates;
        double x_min = candidates.front().x, x_max = candidates.front().x;
        double y_min = candidates.front().y, y_max = candidates.front().y;
        for (const auto& c : candidates) {
            x_min = std::min(x_min, c.x); x_max = std::max(x_max, c.x);
            y_min = std::min(y_min, c.y); y_max = std::max(y_max, c.y);
        }
        const double width = std::max(x_max - x_min, 1.0);
        const double height = std::max(y_max - y_min, 1.0);
        const int nx = std::max(1, static_cast<int>(
            std::round(std::sqrt(static_cast<double>(target) * width / height))));
        const int ny = std::max(1, static_cast<int>(
            std::ceil(static_cast<double>(target) / nx)));
        std::vector<std::vector<std::size_t>> bins(
            static_cast<std::size_t>(static_cast<std::int64_t>(nx) * ny));
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const int bx = std::min(nx - 1, std::max(0, static_cast<int>(
                ((candidates[i].x - x_min) / width) * nx)));
            const int by = std::min(ny - 1, std::max(0, static_cast<int>(
                ((candidates[i].y - y_min) / height) * ny)));
            bins[static_cast<std::size_t>(by) * static_cast<std::size_t>(nx) +
                 static_cast<std::size_t>(bx)].push_back(i);
        }
        std::int64_t occupied = 0;
        for (const auto& bin : bins) if (!bin.empty()) ++occupied;
        const int per_bin = std::max(1, static_cast<int>(
            std::ceil(static_cast<double>(target) / std::max<std::int64_t>(1, occupied))));
        std::vector<Candidate> selected;
        selected.reserve(static_cast<std::size_t>(target));
        for (const auto& bin : bins) {
            if (bin.empty()) continue;
            if (static_cast<int>(bin.size()) <= per_bin) {
                for (std::size_t index : bin) selected.push_back(candidates[index]);
            } else {
                for (int i = 0; i < per_bin; ++i) {
                    const std::size_t index = static_cast<std::size_t>(std::round(
                        static_cast<double>(i) * static_cast<double>(bin.size() - 1) /
                        std::max(1, per_bin - 1)));
                    selected.push_back(candidates[bin[index]]);
                }
            }
        }
        if (static_cast<std::int64_t>(selected.size()) <= target) return selected;
        std::vector<Candidate> downsampled;
        downsampled.reserve(static_cast<std::size_t>(target));
        for (std::int64_t i = 0; i < target; ++i) {
            const std::size_t index = static_cast<std::size_t>(std::round(
                static_cast<double>(i) * static_cast<double>(selected.size() - 1) /
                std::max<std::int64_t>(1, target - 1)));
            downsampled.push_back(selected[index]);
        }
        return downsampled;
    };

    // Up to this many candidates the selection is today's exact spatial-bin
    // rule (a quick piece is 100-200k). Above it only the bin counts are kept
    // and the per-bin sample is keyed by the input row hash: the sample is
    // still deterministic and chunking-independent, but its representatives
    // inside a bin are not the monolith's.
    constexpr std::int64_t kExactAnchorCandidateCap = 16'000'000;
    std::vector<Candidate> anchors;
    if (n_candidates <= kExactAnchorCandidateCap) {
        anchors = collect_candidates();
        sort_by_key(anchors);
        anchors = select_exact(anchors);
    } else {
        const auto& cb = boxes[static_cast<std::size_t>(chosen)];
        const double width = std::max(cb[1] - cb[0], 1.0);
        const double height = std::max(cb[3] - cb[2], 1.0);
        const int nx = std::max(1, static_cast<int>(
            std::round(std::sqrt(static_cast<double>(target) * width / height))));
        const int ny = std::max(1, static_cast<int>(
            std::ceil(static_cast<double>(target) / nx)));
        const std::int64_t n_bins = static_cast<std::int64_t>(nx) * ny;
        if (n_bins <= 0 || n_bins > 8'000'000) {
            throw std::runtime_error("chunk ncv: the anchor grid has " + std::to_string(n_bins) +
                                     " bins; check the piece's bounding box");
        }
        std::vector<std::int64_t> bin_counts(static_cast<std::size_t>(n_bins), 0);
        auto bin_of = [&](double x, double y) -> std::int64_t {
            const int bx = std::min(nx - 1, std::max(0, static_cast<int>(((x - cb[0]) / width) * nx)));
            const int by = std::min(ny - 1, std::max(0, static_cast<int>(((y - cb[2]) / height) * ny)));
            return static_cast<std::int64_t>(by) * nx + bx;
        };
        for (const auto& info : phase1) {
            NcvRows rows = load_rows(store, dir, info.chunk_id);
            for (std::int64_t i = 0; i < rows.data.n_molecules(); ++i) {
                if (!rows.core[static_cast<std::size_t>(i)]) continue;
                if (rows.confidence[static_cast<std::size_t>(i)] < threshold) continue;
                ++bin_counts[static_cast<std::size_t>(bin_of(
                    rows.data.x[static_cast<std::size_t>(i)],
                    rows.data.y[static_cast<std::size_t>(i)]))];
            }
        }
        std::int64_t occupied = 0;
        for (std::int64_t c : bin_counts) if (c > 0) ++occupied;
        const int per_bin = std::max(1, static_cast<int>(
            std::ceil(static_cast<double>(target) / std::max<std::int64_t>(1, occupied))));
        std::vector<std::vector<Candidate>> bins(static_cast<std::size_t>(n_bins));
        for (const auto& info : phase1) {
            NcvRows rows = load_rows(store, dir, info.chunk_id);
            for (std::int64_t i = 0; i < rows.data.n_molecules(); ++i) {
                if (!rows.core[static_cast<std::size_t>(i)]) continue;
                if (rows.confidence[static_cast<std::size_t>(i)] < threshold) continue;
                const std::int64_t row = rows.data.input_row[static_cast<std::size_t>(i)];
                const double x = rows.data.x[static_cast<std::size_t>(i)];
                const double y = rows.data.y[static_cast<std::size_t>(i)];
                const double z = row_z(rows, i);
                const int gene = rows.data.gene[static_cast<std::size_t>(i)];
                Candidate c{row, x, y, z, gene, candidate_hash(row, x, y, z, gene)};
                std::vector<Candidate>& bin = bins[static_cast<std::size_t>(bin_of(c.x, c.y))];
                if (static_cast<int>(bin.size()) < per_bin) {
                    bin.push_back(c);
                } else {
                    std::size_t worst = 0;
                    for (std::size_t j = 1; j < bin.size(); ++j) {
                        if (std::make_pair(bin[j].key, bin[j].row) >
                            std::make_pair(bin[worst].key, bin[worst].row)) {
                            worst = j;
                        }
                    }
                    if (std::make_pair(c.key, c.row) <
                        std::make_pair(bin[worst].key, bin[worst].row)) {
                        bin[worst] = c;
                    }
                }
            }
        }
        for (auto& bin : bins) {
            sort_by_key(bin);
            anchors.insert(anchors.end(), bin.begin(), bin.end());
        }
        if (static_cast<std::int64_t>(anchors.size()) > target) {
            std::vector<Candidate> downsampled;
            downsampled.reserve(static_cast<std::size_t>(target));
            for (std::int64_t i = 0; i < target; ++i) {
                const std::size_t index = static_cast<std::size_t>(std::round(
                    static_cast<double>(i) * static_cast<double>(anchors.size() - 1) /
                    std::max<std::int64_t>(1, target - 1)));
                downsampled.push_back(anchors[index]);
            }
            anchors = std::move(downsampled);
        }
        sort_by_key(anchors);
    }

    result.n_anchors = static_cast<int>(anchors.size());
    result.anchors_seconds = seconds_since(t_anchor);
    if (anchors.size() <= 1) {
        spdlog::warn("Chunk NCV: piece {} selected {} anchor(s); no colour model is fitted.",
                     component, anchors.size());
        return result;
    }
    if (options.log) {
        spdlog::info("Chunk NCV: piece {}: {} candidate(s) at confidence >= {:.2f}, {} anchor(s), "
                     "spatial k={}, distance floor {:.6g}.", component, n_candidates, threshold,
                     anchors.size(), spatial_k, distance_floor);
    }

    // ------------------------------------------------------- anchor vectors
    const auto t_basis = clock_type::now();
    std::vector<std::pair<std::uint64_t, std::size_t>> by_key;
    by_key.reserve(anchors.size());
    for (std::size_t i = 0; i < anchors.size(); ++i) by_key.emplace_back(anchors[i].key, i);
    std::sort(by_key.begin(), by_key.end());
    std::unordered_map<std::uint64_t, std::size_t> anchor_index;
    anchor_index.reserve(by_key.size() * 2);
    for (const auto& [key, index] : by_key) anchor_index.emplace(key, index);

    std::vector<std::vector<int>> column_genes(anchors.size());
    std::vector<std::vector<float>> column_values(anchors.size());
    std::vector<double> anchor_confidence(anchors.size(), 0.0);
    std::vector<int> gene_ids(static_cast<std::size_t>(n_genes));
    for (int g = 0; g < n_genes; ++g) gene_ids[static_cast<std::size_t>(g)] = g + 1;

    for (const auto& info : phase1) {
        NcvRows rows = load_rows(store, dir, info.chunk_id);
        std::vector<std::int64_t> local_ids;
        std::vector<std::size_t> global_ids;
        for (std::int64_t i = 0; i < rows.data.n_molecules(); ++i) {
            if (!rows.core[static_cast<std::size_t>(i)]) continue;
            const auto it = anchor_index.find(row_key(rows, i));
            if (it == anchor_index.end()) continue;
            local_ids.push_back(i);
            global_ids.push_back(it->second);
            anchor_confidence[it->second] = rows.confidence[static_cast<std::size_t>(i)];
        }
        if (local_ids.empty()) continue;

        Eigen::SparseMatrix<float> anchor_cm = neighborhood_count_matrix_subset(
            rows.data.position_matrix(), rows.data.gene, local_ids, spatial_k, n_genes,
            nullptr, /*normalize_by_dist=*/true, /*normalize=*/true, distance_floor
        );
        for (int col = 0; col < anchor_cm.outerSize(); ++col) {
            const std::size_t global = global_ids[static_cast<std::size_t>(col)];
            for (Eigen::SparseMatrix<float>::InnerIterator it(anchor_cm, col); it; ++it) {
                column_genes[global].push_back(static_cast<int>(it.row()));
                column_values[global].push_back(static_cast<float>(
                    std::log(it.value() * 10000.0f + 1e-5f)));
            }
        }
    }

    std::int64_t nnz = 0;
    for (const auto& column : column_genes) nnz += static_cast<std::int64_t>(column.size());
    if (nnz <= 0) {
        spdlog::warn("Chunk NCV: the anchor vectors of piece {} are empty; no colour model is "
                     "fitted.", component);
        return result;
    }
    Eigen::SparseMatrix<float> anchor_cm(n_genes, static_cast<Eigen::Index>(anchors.size()));
    anchor_cm.reserve(nnz);
    for (std::size_t col = 0; col < anchors.size(); ++col) {
        const int c = static_cast<int>(col);
        anchor_cm.startVec(c);
        for (std::size_t j = 0; j < column_genes[col].size(); ++j) {
            anchor_cm.insertBack(column_genes[col][j], c) = column_values[col][j];
        }
    }
    anchor_cm.finalize();

    Eigen::MatrixXf gene_emb_t = estimate_gene_vectors(
        anchor_cm, gene_ids, options.n_components, "ri", /*per_molecule=*/false
    );
    Eigen::MatrixXf basis_vecs = project_gene_vectors(gene_emb_t, anchor_cm);
    std::vector<std::int64_t> anchor_ids(anchors.size());
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        anchor_ids[i] = static_cast<std::int64_t>(anchors[i].key);
    }
    result.basis_seconds = seconds_since(t_basis);

    // ------------------------------------------------------- the fast colours
    if (options.fast) {
        // The gene coordinates: a UMAP (PCA below 100 used genes) of the gene
        // vectors, once per piece, exactly as the monolith's fast colours.
        const auto t_coords = clock_type::now();
        FastNcvGeneCoordinates gene_coords =
            fast_ncv_gene_coordinates(gene_emb_t, gene_counts, 42);
        if (gene_coords.n_used == 0) {
            spdlog::warn("Chunk NCV: the gene vectors of piece {} are empty; no fast colour "
                         "model is fitted.", component);
            return result;
        }
        NcvColorModel model;
        model.spatial_k = spatial_k;
        model.n_components = static_cast<int>(gene_emb_t.rows());
        model.distance_floor = distance_floor;
        model.gene_emb_t = std::move(gene_emb_t);
        model.fast = true;
        model.fast_gene_coords = gene_coords.coords;
        model.fast_gene_used = gene_coords.used;
        model.fast_gene_used_count = gene_coords.n_used;
        model.fast_gene_pca = gene_coords.pca;
        model.fast_rounds = 0;  // the calibration of T fills it
        result.colour_seconds = seconds_since(t_coords);
        result.usable = model.usable();
        result.model = std::move(model);
        result.seconds = seconds_since(t_all);
        if (options.log) {
            spdlog::info("Chunk NCV: piece {}: fast gene coordinates of {} genes ({} with a "
                         "vector, {}) in {:.1f} s; the averaging rounds are calibrated over the "
                         "chunks' graphs.", component, n_genes, gene_coords.n_used,
                         gene_coords.pca ? "PCA" : "UMAP", result.colour_seconds);
        }
        return result;
    }

    // ------------------------------------------------------- the colour model
    const auto t_colour = clock_type::now();
    NcvColorModel model = finalize_ncv_color_model(
        anchor_ids, anchor_confidence, basis_vecs, options.sample_size, options.seed,
        options.n_pca_dims, options.graph_k, options.report_umap
    );
    model.spatial_k = spatial_k;
    model.n_components = static_cast<int>(gene_emb_t.rows());
    model.distance_floor = distance_floor;
    model.gene_emb_t = std::move(gene_emb_t);
    // The model keeps the stable anchor keys; the report's sample ids are the
    // input rows of the same anchors.
    for (std::int64_t& sample : model.sample_ids) {
        const auto it = anchor_index.find(static_cast<std::uint64_t>(sample));
        if (it != anchor_index.end()) sample = anchors[it->second].row;
    }
    result.colour_seconds = seconds_since(t_colour);
    result.usable = model.usable();
    result.model = std::move(model);
    result.seconds = seconds_since(t_all);

    if (options.log) {
        const NcvColorModel& m = result.model;
        spdlog::info("Chunk NCV: piece {}: {} anchors, {} sample(s), {:.1f} s (anchors {:.1f}, "
                     "basis {:.1f}, colours {:.1f}); model {}.",
                     component, m.anchor_ids.size(), m.sample_ids.size(), result.seconds,
                     result.anchors_seconds, result.basis_seconds, result.colour_seconds,
                     result.usable ? "fitted" : "not usable");
    }
    if (!result.usable) {
        spdlog::warn("Chunk NCV: piece {} did not get a usable colour model "
                     "(insufficient anchors after the confidence ladder).", component);
    }
    return result;
}

// ============================================================================
// The fast colours of a chunked piece
// ============================================================================

namespace {

constexpr char kNcvAverageMagic[10] = {'B', 'A', 'Y', 'S', 'O', 'R', 'A', 'V', 'G', '\0'};
constexpr std::int32_t kNcvAverageVersion = 1;

}  // namespace

std::string chunk_ncv_average_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".ncvavg")).string();
}

std::string chunk_ncv_colours_path(const std::string& dir, int component) {
    return (fs::path(dir) / ("ncv-colours-" + std::to_string(component) + ".json")).string();
}

void write_chunk_ncv_average(const std::string& dir, int chunk_id,
                             const Eigen::MatrixXf& averaged) {
    const std::string path = chunk_ncv_average_path(dir, chunk_id);
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk ncv: cannot write '" + tmp + "'");
    out.write(kNcvAverageMagic, sizeof(kNcvAverageMagic));
    out.write(reinterpret_cast<const char*>(&kNcvAverageVersion), sizeof(kNcvAverageVersion));
    out.write(reinterpret_cast<const char*>(&chunk_id), sizeof(chunk_id));
    const std::int64_t core = static_cast<std::int64_t>(averaged.cols());
    out.write(reinterpret_cast<const char*>(&core), sizeof(core));
    if (averaged.rows() != 3) {
        throw std::runtime_error("chunk ncv: the averaged coordinates must have 3 rows");
    }
    if (averaged.size() > 0) {
        // Eigen stores a column-major 3 x n matrix as one contiguous block, the
        // per-row order the reader expects.
        out.write(reinterpret_cast<const char*>(averaged.data()),
                  static_cast<std::streamsize>(averaged.size() * sizeof(float)));
    }
    out.flush();
    if (!out) throw std::runtime_error("chunk ncv: cannot write '" + tmp + "'");
    out.close();
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        throw std::runtime_error("chunk ncv: cannot rename '" + tmp + "' to '" + path + "'");
    }
}

Eigen::MatrixXf read_chunk_ncv_average(const std::string& dir, int chunk_id,
                                       std::int64_t expected_core) {
    const std::string path = chunk_ncv_average_path(dir, chunk_id);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk ncv: cannot open '" + path + "'");
    char magic[sizeof(kNcvAverageMagic)]{};
    in.read(magic, sizeof(magic));
    std::int32_t version = 0;
    int id = -1;
    std::int64_t core = -1;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    in.read(reinterpret_cast<char*>(&id), sizeof(id));
    in.read(reinterpret_cast<char*>(&core), sizeof(core));
    if (!in || std::memcmp(magic, kNcvAverageMagic, sizeof(magic)) != 0 ||
        version != kNcvAverageVersion || id != chunk_id || core < 0) {
        throw std::runtime_error("chunk ncv: '" + path + "' is not a version " +
                                 std::to_string(kNcvAverageVersion) +
                                 " averaged-coordinate file of chunk " + std::to_string(chunk_id));
    }
    if (expected_core >= 0 && core != expected_core) {
        throw std::runtime_error("chunk ncv: '" + path + "' has " + std::to_string(core) +
                                 " core rows, the .seg " + std::to_string(expected_core));
    }
    Eigen::MatrixXf out(3, static_cast<Eigen::Index>(core));
    if (core > 0) {
        in.read(reinterpret_cast<char*>(out.data()),
                static_cast<std::streamsize>(core * 3 * sizeof(float)));
        if (!in) throw std::runtime_error("chunk ncv: truncated '" + path + "'");
    }
    return out;
}

namespace {

/// The marker of a piece's colour stage: the Lab map, the sample size and the
/// fingerprint of the inputs (the model's rounds and gene coordinates and the
/// chunks' .seg fingerprints).
std::uint64_t chunk_colours_fingerprint(const NcvColorModel& model,
                                        const std::vector<ChunkSegMeta>& segments) {
    Hasher64 h;
    h.update_string("baysor-chunk-ncv-colours");
    h.update(&kNcvAverageVersion, sizeof(kNcvAverageVersion));
    h.update(&model.fast_rounds, sizeof(model.fast_rounds));
    h.update(&model.fast_gene_used_count, sizeof(model.fast_gene_used_count));
    const std::int64_t n_genes = static_cast<std::int64_t>(model.fast_gene_coords.cols());
    h.update(&n_genes, sizeof(n_genes));
    if (model.fast_gene_coords.size() > 0) {
        h.update(model.fast_gene_coords.data(),
                 model.fast_gene_coords.size() * sizeof(float));
    }
    for (const auto& seg : segments) {
        h.update(&seg.chunk_id, sizeof(seg.chunk_id));
        h.update(&seg.fingerprint, sizeof(seg.fingerprint));
        h.update(&seg.n_rows, sizeof(seg.n_rows));
        h.update(&seg.n_core, sizeof(seg.n_core));
    }
    return h.digest();
}

}  // namespace

ChunkNcvColoursResult apply_chunk_ncv_colours(const std::string& dir, int component,
                                              const NcvColorModel& model, bool resume, bool log) {
    ChunkNcvColoursResult result;
    const auto t0 = clock_type::now();
    ChunkStore store(dir);
    std::vector<ChunkStoreChunk> chunks;
    for (const auto& c : store.meta().chunks) {
        if (c.component == component) chunks.push_back(c);
    }
    std::sort(chunks.begin(), chunks.end(),
              [](const ChunkStoreChunk& a, const ChunkStoreChunk& b) { return a.id < b.id; });
    if (chunks.empty()) {
        throw std::runtime_error("chunk ncv: the store has no chunk of tissue piece " +
                                 std::to_string(component));
    }
    result.n_chunks = static_cast<int>(chunks.size());
    std::vector<ChunkSegMeta> segments;
    segments.reserve(chunks.size());
    for (const auto& c : chunks) {
        const ChunkSegMeta seg = read_chunk_seg_meta(chunk_seg_path(dir, c.id));
        if (seg.n_core != c.core_rows) {
            throw std::runtime_error("chunk ncv: chunk " + std::to_string(c.id) + " has " +
                                     std::to_string(seg.n_core) + " core rows in its .seg and " +
                                     std::to_string(c.core_rows) + " in the store");
        }
        result.core_rows += seg.n_core;
        segments.push_back(seg);
    }
    const std::uint64_t fingerprint = chunk_colours_fingerprint(model, segments);
    const std::string marker = chunk_ncv_colours_path(dir, component);
    if (resume) {
        try {
            std::ifstream f(marker);
            if (f) {
                const nlohmann::json j = nlohmann::json::parse(f);
                if (j.value("fingerprint", std::uint64_t{0}) == fingerprint) {
                    result.skipped = true;
                    result.sample_rows = j.value("sample_rows", std::int64_t{0});
                    result.seconds = seconds_since(t0);
                    if (log) {
                        spdlog::info("Piece {}: the fast NCV colours of an earlier run are kept "
                                     "({} sample molecules).", component, result.sample_rows);
                    }
                    return result;
                }
            }
        } catch (const std::exception& e) {
            if (log) spdlog::warn("Piece {}: the NCV colour marker cannot be kept ({}); the "
                                  "colours are written again.", component, e.what());
        }
    }

    // The Lab map is fitted on a deterministic sample of the piece's core rows:
    // every stride-th core row in chunk order, about kFastNcvLabSample of them.
    // The monolith fits it on every molecule; the sample's error is stated in
    // notes/limited-memory/chunks/impl-ncv-fast.md.
    const auto t_fit = clock_type::now();
    const std::int64_t stride = std::max<std::int64_t>(
        1, (result.core_rows + kFastNcvLabSample - 1) / kFastNcvLabSample);
    result.sample_rows = (result.core_rows + stride - 1) / stride;
    Eigen::MatrixXf sample(3, static_cast<Eigen::Index>(result.sample_rows));
    std::int64_t n_sample = 0;
    std::int64_t global = 0;
    for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
        const Eigen::MatrixXf averaged =
            read_chunk_ncv_average(dir, chunks[ci].id, segments[ci].n_core);
        for (Eigen::Index i = 0; i < averaged.cols(); ++i, ++global) {
            if (global % stride != 0) continue;
            sample.col(static_cast<Eigen::Index>(n_sample++)) = averaged.col(i);
        }
    }
    if (n_sample != result.sample_rows) sample.conservativeResize(3, n_sample);
    result.sample_rows = n_sample;
    if (n_sample <= 0) {
        throw std::runtime_error("chunk ncv: the fast Lab map of piece " +
                                 std::to_string(component) + " has no sample");
    }
    result.map = fit_fast_ncv_colour_map(sample);
    result.outside_share = fast_ncv_outside_gamut_share(
        apply_fast_ncv_colour_map(sample, result.map));
    sample = Eigen::MatrixXf();
    result.fit_seconds = seconds_since(t_fit);
    if (log) {
        spdlog::info("Piece {}: fast NCV Lab map from {} of {} core molecules (one in {}): "
                     "rotation {} deg, L sign {:+d}, shared scale {:.6g}, {:.1f}% of the sample "
                     "outside sRGB before clipping (target <= {:g}%); {:.1f} s.",
                     component, n_sample, result.core_rows, stride, result.map.angle_degrees,
                     result.map.light_sign, result.map.scale, 100.0 * result.outside_share,
                     100.0 * kFastNcvGamutOutsideShare, result.fit_seconds);
    }

    // The hex colours into every chunk's .seg.
    const auto t_write = clock_type::now();
    for (const auto& c : chunks) {
        const std::int64_t coloured = patch_chunk_seg_ncv_colors(dir, c.id, result.map);
        if (log) {
            spdlog::debug("Piece {}: chunk {}: {} core rows coloured.", component, c.id, coloured);
        }
    }
    result.write_seconds = seconds_since(t_write);

    nlohmann::ordered_json j;
    j["component"] = component;
    j["fingerprint"] = fingerprint;
    j["sampled_core_rows"] = result.sample_rows;
    j["core_rows"] = result.core_rows;
    j["rounds"] = model.fast_rounds;
    j["angle_degrees"] = result.map.angle_degrees;
    j["light_sign"] = result.map.light_sign;
    j["l0"] = result.map.l0;
    j["scale"] = result.map.scale;
    j["middle"] = {result.map.middle(0), result.map.middle(1), result.map.middle(2)};
    j["center"] = {result.map.center(0), result.map.center(1), result.map.center(2)};
    j["outside_share"] = result.outside_share;
    j["fit_seconds"] = result.fit_seconds;
    j["write_seconds"] = result.write_seconds;
    std::vector<double> axes(result.map.axes.data(), result.map.axes.data() + 9);
    j["axes"] = axes;
    write_text_file_atomically(marker, j.dump(2) + "\n");
    result.seconds = seconds_since(t0);
    return result;
}

void remove_chunk_ncv_colours(const std::string& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("ncv-colours-", 0) == 0 && entry.path().extension() == ".json") {
            fs::remove(entry.path(), ec);
        }
    }
}

double calibrate_chunk_ncv_fast(const std::string& dir, int component,
                                   const std::vector<ChunkPhase1Info>& phase1,
                                   const ChunkNcvOptions& options, NcvColorModel& model) {
    const auto t0 = clock_type::now();
    if (!model.fast || model.fast_gene_coords.cols() <= 0) {
        throw std::invalid_argument("chunk ncv: the fast calibration needs a fast colour model");
    }
    ChunkStore store(dir);
    std::int64_t n_core = 0;
    for (const auto& info : phase1) n_core += info.core_rows;
    CalibrationTotals totals;
    for (const auto& info : phase1) {
        NcvRows rows = load_rows(store, dir, info.chunk_id);
        const std::int64_t n = rows.data.n_molecules();
        std::vector<std::int64_t> ids = core_ids(rows);
        if (ids.empty()) continue;
        MoleculeGraph<NarrowMoleculeIndex> graph =
            chunk_filtered_graph(dir, info.chunk_id, n, options.graph);
        const std::int64_t want = std::max<std::int64_t>(
            1, static_cast<std::int64_t>(std::llround(
                   static_cast<double>(kFastNcvCalibrationSample) *
                   static_cast<double>(ids.size()) / static_cast<double>(n_core))));
        const std::vector<std::int64_t> positions =
            fast_ncv_rotation_sample_ids(static_cast<std::int64_t>(ids.size()), want);
        std::vector<std::int64_t> sample;
        sample.reserve(positions.size());
        for (std::int64_t p : positions) sample.push_back(ids[static_cast<std::size_t>(p)]);
        const Eigen::MatrixXd pos = rows.data.position_matrix();
        totals.curve.target_sum +=
            fast_ncv_target_spread_sum(pos, sample, model.spatial_k, model.distance_floor);
        if (rows.data.is_3d()) {
            accumulate_fast_ncv_calibration<NarrowMoleculeIndex>(
                graph, rows.data.x, rows.data.y, rows.data.z, sample, totals.curve);
        } else {
            static const std::vector<double> kNoZ;
            accumulate_fast_ncv_calibration<NarrowMoleculeIndex>(
                graph, rows.data.x, rows.data.y, kNoZ, sample, totals.curve);
        }
        ++totals.chunks;
    }
    const FastNcvCalibration cal = fast_ncv_calibration_from_curve(totals.curve);
    if (cal.sample_size == 0 || cal.rounds <= 0) {
        throw std::runtime_error("chunk ncv: the calibration of piece " +
                                 std::to_string(component) + " has no sample");
    }
    model.fast_rounds = cal.rounds;
    model.fast_target_spread = cal.target_spread;
    model.fast_graph_spread = cal.graph_spread;
    model.fast_calibration_molecules = cal.sample_size;
    const double seconds = seconds_since(t0);
    if (options.log) {
        const double ratio = cal.target_spread > 0 ? cal.graph_spread / cal.target_spread : 0.0;
        spdlog::info("Chunk NCV: piece {}: T={} averaging rounds from {} molecules of {} chunk(s) "
                     "over the chunks' graphs (spread {:.4g} vs {:.4g}, ratio {:.3f}); {:.1f} s.",
                     component, cal.rounds, cal.sample_size, totals.chunks, cal.graph_spread,
                     cal.target_spread, ratio, seconds);
        if (cal.overshoot) {
            spdlog::warn("Chunk NCV: piece {}: one averaging round already spreads {:.1f}x wider "
                         "than the k={} neighbourhood (sparse data whose graph edges cross gaps); "
                         "using T=1.", component, ratio, model.spatial_k);
        } else if (cal.capped) {
            spdlog::info("Chunk NCV: piece {}: the neighbourhood spread is not reached within {} "
                         "rounds; using T={}.", component, kFastNcvMaxRounds, cal.rounds);
        }
    }
    return seconds;
}

}  // namespace baysor
