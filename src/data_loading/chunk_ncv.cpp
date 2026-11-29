// The shared NCV colour model of a chunked tissue piece (see chunk_ncv.h and
// notes/limited-memory/chunks/impl-ncv.md).

#include "baysor/data_loading/chunk_ncv.h"

#include "baysor/data_loading/chunks.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/reporting/color_utils.h"
#include "baysor/utils/options.h"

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

    const auto t_anchor = clock_type::now();
    for (const auto& info : phase1) {
        NcvRows rows = load_rows(store, dir, info.chunk_id);
        const std::vector<std::int64_t> ids = core_ids(rows);
        chunk_floors.emplace_back(
            neighborhood_distance_floor(rows.data.position_matrix(), &ids), info.core_rows);
        for (std::int64_t i = 0; i < rows.data.n_molecules(); ++i) {
            if (!rows.core[static_cast<std::size_t>(i)]) continue;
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
    const std::int64_t target = std::min<std::int64_t>(options.basis_sample_size, n_core);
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

}  // namespace baysor
