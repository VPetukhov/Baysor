// The shared NCV colour model of a chunked tissue piece (see chunk_ncv.h).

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
    std::vector<std::uint8_t> core;
    std::vector<double> confidence;      // the fitted posterior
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

/// Load one chunk's rows with its core flags and the fitted confidence, in the
/// store's row order or, with `processing_order`, in the phase-1 processing
/// order (the order of the chunk's edge file and of its neighbour ties). One
/// chunk is in memory at a time.
NcvRows load_rows(const ChunkStore& store, const std::string& dir, int chunk_id,
                  bool processing_order) {
    NcvRows rows;
    rows.data = store.load_chunk(chunk_id);
    store.load_flags(chunk_id, &rows.core);
    const std::int64_t n = rows.data.n_molecules();
    rows.confidence = read_confidence(chunk_confidence_path(dir, chunk_id), n);
    if (!processing_order) return rows;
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

Candidate candidate(const NcvRows& rows, std::int64_t i) {
    const std::size_t k = static_cast<std::size_t>(i);
    Candidate c{rows.data.input_row[k], rows.data.x[k], rows.data.y[k],
                rows.data.z.empty() ? 0.0 : rows.data.z[k], rows.data.gene[k], 0};
    c.key = candidate_hash(c.row, c.x, c.y, c.z, c.gene);
    return c;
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
/// fits one chunk gets exactly the monolith's neighborhood_distance_floor();
/// for a cut piece the weights are the chunks' core counts.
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

/// The chunk's share of the piece's calibration sample: evenly spaced core
/// rows, round(kFastNcvCalibrationSample x core / piece core) of them.
std::vector<std::int64_t> calibration_sample(const std::vector<std::int64_t>& ids,
                                             std::int64_t piece_core) {
    const std::int64_t want = std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::llround(
               static_cast<double>(kFastNcvCalibrationSample) *
               static_cast<double>(ids.size()) / static_cast<double>(piece_core))));
    std::vector<std::int64_t> sample;
    for (std::int64_t p : even_sample_ids(static_cast<std::int64_t>(ids.size()), want)) {
        sample.push_back(ids[static_cast<std::size_t>(p)]);
    }
    return sample;
}

}  // namespace

ChunkNcvFitResult fit_chunk_ncv_model(const std::string& dir, int component,
                                      const std::vector<ChunkPhase1Info>& phase1,
                                      const std::vector<std::string>& gene_names,
                                      const ChunkNcvOptions& options) {
    ChunkNcvFitResult result;
    if (phase1.empty() || gene_names.empty()) return result;
    const auto t_all = clock_type::now();
    const int n_genes = static_cast<int>(gene_names.size());
    const int spatial_k = options.spatial_k > 0
        ? options.spatial_k
        : default_param_value("composition_neighborhood",
                              std::max(3, options.min_molecules_per_cell), -1, n_genes);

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

    // ------------------------------------------- confidence ladder (pass 1)
    // With the fast colours this pass also runs the calibration rounds of T
    // over every chunk's segmentation graph (the rows are in processing
    // order, the order of the edge file); the target spread needs the
    // piece's distance floor and is added in the vector pass.
    std::array<std::int64_t, 8> counts{};
    std::array<std::array<double, 4>, 8> boxes{};
    for (auto& b : boxes) b = {std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()};
    std::vector<std::pair<double, std::int64_t>> chunk_floors;
    chunk_floors.reserve(phase1.size());
    std::vector<std::int64_t> gene_counts(static_cast<std::size_t>(n_genes), 0);
    FastNcvCalibrationCurve curve;
    std::int64_t calibration_chunks = 0;
    double calibration_seconds = 0.0;

    const auto t_anchor = clock_type::now();
    for (const auto& info : phase1) {
        NcvRows rows = load_rows(store, dir, info.chunk_id, /*processing_order=*/options.fast);
        const std::vector<std::int64_t> ids = core_ids(rows);
        chunk_floors.emplace_back(
            neighborhood_distance_floor(rows.data.position_matrix(), &ids), info.core_rows);
        for (std::int64_t i : ids) {
            const int gene = rows.data.gene[static_cast<std::size_t>(i)];
            if (gene >= 1 && gene <= n_genes) ++gene_counts[static_cast<std::size_t>(gene - 1)];
            const double c = rows.confidence[static_cast<std::size_t>(i)];
            const double x = rows.data.x[static_cast<std::size_t>(i)];
            const double y = rows.data.y[static_cast<std::size_t>(i)];
            for (std::size_t t = 0; t < kNcvConfidenceLadder.size(); ++t) {
                if (c < kNcvConfidenceLadder[t]) continue;
                ++counts[t];
                boxes[t][0] = std::min(boxes[t][0], x);
                boxes[t][1] = std::max(boxes[t][1], x);
                boxes[t][2] = std::min(boxes[t][2], y);
                boxes[t][3] = std::max(boxes[t][3], y);
            }
        }
        if (options.fast && !ids.empty()) {
            const auto t_cal = clock_type::now();
            const MoleculeGraph<NarrowMoleculeIndex> graph =
                chunk_filtered_graph(dir, info.chunk_id, rows.data.n_molecules(), options.graph);
            static const std::vector<double> kNoZ;
            accumulate_fast_ncv_calibration<NarrowMoleculeIndex>(
                graph, rows.data.x, rows.data.y, rows.data.is_3d() ? rows.data.z : kNoZ,
                calibration_sample(ids, n_core), curve);
            ++calibration_chunks;
            calibration_seconds += seconds_since(t_cal);
        }
    }
    const double distance_floor = global_distance_floor(chunk_floors, n_core);

    // The ladder of the monolith: the first threshold with at least
    // min(basis_sample_size, molecules) candidates; 0.50 when none reaches it.
    const std::int64_t target = std::min<std::int64_t>(basis_sample_size, n_core);
    const int chosen = ncv_ladder_level(counts, target);
    const double threshold = kNcvConfidenceLadder[static_cast<std::size_t>(chosen)];
    const std::int64_t n_candidates = counts[static_cast<std::size_t>(chosen)];
    result.n_candidates = n_candidates;
    if (n_candidates <= 1) {
        spdlog::warn("Chunk NCV: piece {} has {} anchor candidate(s) at confidence >= {:.2f}; "
                     "no colour model is fitted.", component, n_candidates, threshold);
        return result;
    }

    const double cell = molecule_order_cell_size(box.x_max - box.x_min, box.y_max - box.y_min,
                                                 n_core);
    auto sort_by_key = [&](std::vector<Candidate>& candidates) {
        std::sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
            const std::uint64_t ka = molecule_order_key(a.x, a.y, box.x_min, box.y_min, cell);
            const std::uint64_t kb = molecule_order_key(b.x, b.y, box.x_min, box.y_min, cell);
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
    // The candidates of one chunk, in the store's row order: they are sorted
    // by the piece's Morton key afterwards.
    auto for_each_candidate = [&](const auto& fn) {
        for (const auto& info : phase1) {
            const NcvRows rows = load_rows(store, dir, info.chunk_id, /*processing_order=*/false);
            for (std::int64_t i = 0; i < rows.data.n_molecules(); ++i) {
                if (!rows.core[static_cast<std::size_t>(i)]) continue;
                if (rows.confidence[static_cast<std::size_t>(i)] < threshold) continue;
                fn(rows, i);
            }
        }
    };
    auto subset = [](const std::vector<Candidate>& all, const std::vector<std::size_t>& positions) {
        std::vector<Candidate> out;
        out.reserve(positions.size());
        for (std::size_t p : positions) out.push_back(all[p]);
        return out;
    };

    // Up to this many candidates the selection is the monolith's exact
    // spatial-bin rule over the candidates in the piece's Morton order (a
    // quick piece is 100-200k). Above it only the bin counts are kept and the
    // per-bin sample is keyed by the molecule hash: the sample is still
    // deterministic and chunking-independent, but its representatives inside
    // a bin are not the monolith's.
    constexpr std::int64_t kExactAnchorCandidateCap = 16'000'000;
    std::vector<Candidate> anchors;
    if (n_candidates <= kExactAnchorCandidateCap) {
        anchors.reserve(static_cast<std::size_t>(n_candidates));
        for_each_candidate([&](const NcvRows& rows, std::int64_t i) {
            anchors.push_back(candidate(rows, i));
        });
        sort_by_key(anchors);
        const std::vector<std::size_t> selected = select_spatial_bins(
            anchors.size(), [&](std::size_t i) { return anchors[i].x; },
            [&](std::size_t i) { return anchors[i].y; }, target);
        if (selected.size() < anchors.size()) anchors = subset(anchors, selected);
    } else {
        const auto& cb = boxes[static_cast<std::size_t>(chosen)];
        const NcvAnchorGrid grid(cb[0], cb[1], cb[2], cb[3], target);
        if (grid.n_bins() <= 0 || grid.n_bins() > 8'000'000) {
            throw std::runtime_error("chunk ncv: the anchor grid has " +
                                     std::to_string(grid.n_bins()) +
                                     " bins; check the piece's bounding box");
        }
        std::vector<std::int64_t> bin_counts(static_cast<std::size_t>(grid.n_bins()), 0);
        for_each_candidate([&](const NcvRows& rows, std::int64_t i) {
            ++bin_counts[static_cast<std::size_t>(grid.bin_of(
                rows.data.x[static_cast<std::size_t>(i)], rows.data.y[static_cast<std::size_t>(i)]))];
        });
        std::int64_t occupied = 0;
        for (std::int64_t c : bin_counts) if (c > 0) ++occupied;
        const int per_bin = ncv_anchors_per_bin(target, occupied);
        std::vector<std::vector<Candidate>> bins(static_cast<std::size_t>(grid.n_bins()));
        for_each_candidate([&](const NcvRows& rows, std::int64_t i) {
            const Candidate c = candidate(rows, i);
            std::vector<Candidate>& bin = bins[static_cast<std::size_t>(grid.bin_of(c.x, c.y))];
            if (static_cast<int>(bin.size()) < per_bin) {
                bin.push_back(c);
                return;
            }
            std::size_t worst = 0;
            for (std::size_t j = 1; j < bin.size(); ++j) {
                if (std::make_pair(bin[j].key, bin[j].row) >
                    std::make_pair(bin[worst].key, bin[worst].row)) {
                    worst = j;
                }
            }
            if (std::make_pair(c.key, c.row) < std::make_pair(bin[worst].key, bin[worst].row)) {
                bin[worst] = c;
            }
        });
        for (auto& bin : bins) {
            sort_by_key(bin);
            anchors.insert(anchors.end(), bin.begin(), bin.end());
        }
        if (static_cast<std::int64_t>(anchors.size()) > target) {
            anchors = subset(anchors, even_subsample(anchors.size(), target));
        }
        sort_by_key(anchors);
    }

    result.n_anchors = static_cast<int>(anchors.size());
    result.anchors_seconds = seconds_since(t_anchor) - calibration_seconds;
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

    // ------------------------------------------------- anchor vectors (pass 2)
    const auto t_basis = clock_type::now();
    std::unordered_map<std::uint64_t, std::size_t> anchor_index;
    anchor_index.reserve(anchors.size() * 2);
    for (std::size_t i = 0; i < anchors.size(); ++i) anchor_index.emplace(anchors[i].key, i);

    std::vector<std::vector<int>> column_genes(anchors.size());
    std::vector<std::vector<float>> column_values(anchors.size());
    std::vector<double> anchor_confidence(anchors.size(), 0.0);
    std::vector<int> gene_ids(static_cast<std::size_t>(n_genes));
    for (int g = 0; g < n_genes; ++g) gene_ids[static_cast<std::size_t>(g)] = g + 1;

    for (const auto& info : phase1) {
        NcvRows rows = load_rows(store, dir, info.chunk_id, /*processing_order=*/true);
        const Eigen::MatrixXd pos = rows.data.position_matrix();
        const std::vector<std::int64_t> ids = core_ids(rows);
        if (options.fast && !ids.empty()) {
            // The calibration's target: the k-neighbourhood spread of the
            // chunk's sample molecules (core + halo neighbours).
            curve.target_sum += fast_ncv_target_spread_sum(pos, calibration_sample(ids, n_core),
                                                           spatial_k, distance_floor);
        }
        std::vector<std::int64_t> local_ids;
        std::vector<std::size_t> global_ids;
        for (std::int64_t i : ids) {
            const auto it = anchor_index.find(candidate(rows, i).key);
            if (it == anchor_index.end()) continue;
            local_ids.push_back(i);
            global_ids.push_back(it->second);
            anchor_confidence[it->second] = rows.confidence[static_cast<std::size_t>(i)];
        }
        if (local_ids.empty()) continue;

        Eigen::SparseMatrix<float> anchor_cm = neighborhood_count_matrix_subset(
            pos, rows.data.gene, local_ids, spatial_k, n_genes,
            nullptr, /*normalize_by_dist=*/true, /*normalize=*/true, distance_floor
        );
        for (int col = 0; col < anchor_cm.outerSize(); ++col) {
            const std::size_t global = global_ids[static_cast<std::size_t>(col)];
            for (Eigen::SparseMatrix<float>::InnerIterator it(anchor_cm, col); it; ++it) {
                column_genes[global].push_back(static_cast<int>(it.row()));
                column_values[global].push_back(ncv_log_transform(it.value()));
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
    column_genes = {};
    column_values = {};

    Eigen::MatrixXf gene_emb_t = estimate_gene_vectors(
        anchor_cm, gene_ids, options.n_components, "ri", /*per_molecule=*/false
    );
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
        const FastNcvCalibration cal = fast_ncv_calibration_from_curve(curve);
        if (cal.sample_size == 0 || cal.rounds <= 0) {
            throw std::runtime_error("chunk ncv: the calibration of piece " +
                                     std::to_string(component) + " has no sample");
        }
        NcvColorModel model;
        model.spatial_k = spatial_k;
        model.n_components = static_cast<int>(gene_emb_t.rows());
        model.distance_floor = distance_floor;
        model.gene_emb_t = std::move(gene_emb_t);
        model.fast = true;
        model.fast_gene_coords = std::move(gene_coords.coords);
        model.fast_gene_used = std::move(gene_coords.used);
        model.fast_gene_used_count = gene_coords.n_used;
        model.fast_gene_pca = gene_coords.pca;
        model.fast_rounds = cal.rounds;
        model.fast_target_spread = cal.target_spread;
        model.fast_graph_spread = cal.graph_spread;
        model.fast_calibration_molecules = cal.sample_size;
        result.colour_seconds = seconds_since(t_coords);
        result.calibration_seconds = calibration_seconds;
        result.usable = model.usable();
        result.model = std::move(model);
        result.seconds = seconds_since(t_all);
        if (options.log) {
            spdlog::info("Chunk NCV: piece {}: fast gene coordinates of {} genes ({} with a "
                         "vector, {}) in {:.1f} s.", component, n_genes, result.model.fast_gene_used_count,
                         result.model.fast_gene_pca ? "PCA" : "UMAP", result.colour_seconds);
            const double ratio = cal.target_spread > 0 ? cal.graph_spread / cal.target_spread : 0.0;
            spdlog::info("Chunk NCV: piece {}: T={} averaging rounds from {} molecules of {} "
                         "chunk(s) over the chunks' graphs (spread {:.4g} vs {:.4g}, ratio "
                         "{:.3f}); {:.1f} s.", component, cal.rounds, cal.sample_size,
                         calibration_chunks, cal.graph_spread, cal.target_spread, ratio,
                         calibration_seconds);
            if (cal.overshoot) {
                spdlog::warn("Chunk NCV: piece {}: one averaging round already spreads {:.1f}x "
                             "wider than the k={} neighbourhood (sparse data whose graph edges "
                             "cross gaps); using T=1.", component, ratio, spatial_k);
            } else if (cal.capped) {
                spdlog::info("Chunk NCV: piece {}: the neighbourhood spread is not reached within "
                             "{} rounds; using T={}.", component, kFastNcvMaxRounds, cal.rounds);
            }
        }
        return result;
    }

    // ------------------------------------------------------- the colour model
    const auto t_colour = clock_type::now();
    Eigen::MatrixXf basis_vecs = project_gene_vectors(gene_emb_t, anchor_cm);
    std::vector<std::int64_t> anchor_rows(anchors.size());
    std::vector<std::int64_t> anchor_ids(anchors.size());
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        anchor_rows[i] = anchors[i].row;
        anchor_ids[i] = static_cast<std::int64_t>(anchors[i].key);
    }
    // The report's sample ids are the input rows of the sampled anchors.
    NcvColorModel model = finalize_ncv_color_model(
        anchor_rows, anchor_confidence, basis_vecs, options.sample_size, 42, 10, options.graph_k,
        /*include_report_umap=*/true
    );
    model.spatial_k = spatial_k;
    model.n_components = static_cast<int>(gene_emb_t.rows());
    model.distance_floor = distance_floor;
    model.gene_emb_t = std::move(gene_emb_t);
    model.anchor_ids = std::move(anchor_ids);
    model.anchor_confidence = std::move(anchor_confidence);
    model.basis_vecs = std::move(basis_vecs);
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

ChunkNcvColorsResult apply_chunk_ncv_colors(const std::string& dir, int component,
                                              const NcvColorModel& model, bool log) {
    ChunkNcvColorsResult result;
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
    // The `.seg` header flag is the marker of the stage: a chunk segmented again (its `.seg` lost
    // or unreadable) has none, and then the map is fitted again from the `.ncvavg` files of all
    // the chunks and every `.seg` is patched (the colours of the chunks done are unchanged).
    if (std::all_of(segments.begin(), segments.end(),
                    [](const ChunkSegMeta& seg) { return (seg.flags & kSegHasNcv) != 0; })) {
        result.skipped = true;
        result.seconds = seconds_since(t0);
        return result;
    }

    // The Lab map is fitted on a deterministic sample of the piece's core rows:
    // every stride-th core row in chunk order, about kFastNcvLabSample of them
    // (the monolith fits it on every molecule).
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
    const FastNcvColorMap map = fit_fast_ncv_color_map(sample);
    const double outside_share = fast_ncv_outside_gamut_share(apply_fast_ncv_color_map(sample, map));
    sample = Eigen::MatrixXf();
    result.fit_seconds = seconds_since(t_fit);
    if (log) {
        spdlog::info("Piece {}: fast NCV Lab map from {} of {} core molecules (one in {}): "
                     "rotation {} deg, L sign {:+d}, shared scale {:.6g}, {:.1f}% of the sample "
                     "outside sRGB before clipping (target <= {:g}%); {:.1f} s.",
                     component, n_sample, result.core_rows, stride, map.angle_degrees,
                     map.light_sign, map.scale, 100.0 * outside_share,
                     100.0 * kFastNcvGamutOutsideShare, result.fit_seconds);
    }

    // The hex colours into every chunk's .seg.
    const auto t_write = clock_type::now();
    for (const auto& c : chunks) {
        const std::int64_t coloured = patch_chunk_seg_ncv_colors(dir, c.id, map);
        if (log) {
            spdlog::debug("Piece {}: chunk {}: {} core rows coloured.", component, c.id, coloured);
        }
    }
    result.write_seconds = seconds_since(t_write);

    result.seconds = seconds_since(t0);
    return result;
}

double calibrate_chunk_ncv_fast(const std::string&, int, const std::vector<ChunkPhase1Info>&,
                                const ChunkNcvOptions&, NcvColorModel& model) {
    if (!model.fast || model.fast_rounds <= 0) {
        throw std::invalid_argument("chunk ncv: the fast colour model has no calibrated T");
    }
    return 0.0;
}

}  // namespace baysor
