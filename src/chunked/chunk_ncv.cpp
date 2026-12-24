// The shared NCV colour model of a chunked tissue section (see chunk_ncv.h).

#include "baysor/chunked/chunk_ncv.h"

#include "baysor/chunked/chunk_fits.h"
#include "baysor/chunked/chunk_runner.h"
#include "baysor/chunked/chunks.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/color_utils.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/ncv_fast.h"
#include "baysor/processing/utils/stats.h"
#include "baysor/utils/file_io.h"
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
#include <utility>

namespace baysor {

namespace {

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;

double seconds_since(const clock_type::time_point& t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}


std::vector<std::int64_t> core_ids(const ChunkProcessingRows& rows) {
    std::vector<std::int64_t> ids;
    ids.reserve(rows.data.n_molecules());
    for (std::int64_t i = 0; i < rows.data.n_molecules(); ++i) {
        if (rows.core[static_cast<std::size_t>(i)]) ids.push_back(i);
    }
    return ids;
}

template <class IdxT>
MoleculeGraph chunk_filtered_graph(const std::string& dir, int chunk_id, std::int64_t n,
                                   const GraphParams* graph_params) {
    ChunkEdgeFile<IdxT> edge_file = load_chunk_edge_file<IdxT>(dir, chunk_id);
    if (edge_file.n_rows != n) {
        throw std::runtime_error("chunk ncv: the .nbr file of chunk " + std::to_string(chunk_id) +
                                 " does not match its rows");
    }
    AdjacencyResult<IdxT> edges;
    edges.edge_src = std::move(edge_file.src);
    edges.edge_dst = std::move(edge_file.dst);
    edges.edge_dists = std::move(edge_file.lengths);
    edges.normalization_factor = edge_file.normalization_factor;
    filter_long_edges(edges, /*n_mads=*/2.0, graph_params, edges.normalization_factor, nullptr);
    return build_molecule_graph_compact_from_edges<IdxT>(edges, n, graph_params, nullptr);
}

/// The chunk's share of the section's calibration sample: evenly spaced core
/// rows, round(kFastNcvCalibrationSample x core / section core) of them.
std::vector<std::int64_t> calibration_sample(const std::vector<std::int64_t>& ids,
                                             std::int64_t section_core) {
    const std::int64_t want = std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::llround(
               static_cast<double>(kFastNcvCalibrationSample) *
               static_cast<double>(ids.size()) / static_cast<double>(section_core))));
    std::vector<std::int64_t> sample;
    for (std::int64_t p : even_sample_ids(static_cast<std::int64_t>(ids.size()), want)) {
        sample.push_back(ids[static_cast<std::size_t>(p)]);
    }
    return sample;
}

}  // namespace

ChunkNcvFitResult fit_chunk_ncv_model(const std::string& dir, int section,
                                      const std::vector<ChunkPhase1Info>& phase1,
                                      const std::vector<std::string>& gene_names,
                                      const ChunkNcvOptions& options,
                                      const NcvBasisModel* shared_basis,
                                      const GeneView& view) {
    ChunkNcvFitResult result;
    if (phase1.empty() || gene_names.empty()) return result;
    const auto t_all = clock_type::now();
    ChunkStore store(dir);
    std::vector<std::int64_t> section_counts;
    for (const auto& c : store.meta().sections) {
        if (c.id == section) section_counts = c.gene_counts;
    }
    // The model's genes: the section's, or the view's NCV categories (hidden
    // molecules count as one more gene).
    const NcvGeneCategories categories = ncv_gene_categories(view, section_counts);
    const int n_genes = view.active() ? categories.n_categories
                                      : static_cast<int>(gene_names.size());
    if (n_genes <= 0) return result;
    const int spatial_k = options.spatial_k > 0
        ? options.spatial_k
        : default_param_value("composition_neighborhood",
                              std::max(3, options.min_molecules_per_cell), -1, n_genes);
    const bool shared_fast = shared_basis != nullptr &&
        shared_basis->spatial_k == spatial_k && shared_basis->gene_emb_t.cols() > 0;
    const bool shared_full = shared_basis != nullptr &&
        shared_basis->spatial_k == spatial_k && shared_basis->basis_ids.size() > 1 &&
        shared_basis->gene_emb_t.cols() > 0 && shared_basis->basis_vecs.cols() > 0;

    std::int64_t n_core = 0;
    for (const auto& info : phase1) n_core += info.core_rows;
    bool section_is_3d = false;
    for (const auto& c : store.meta().sections) {
        if (c.id == section) section_is_3d = c.is_3d;
    }
    const bool one_chunk_log = options.log && phase1.size() == 1;
    if (one_chunk_log) spdlog::info("Computing neighborhood composition colors...");
    if (n_core <= 1) {
        spdlog::warn("Chunk NCV: section {} has {} core molecule(s); no colour model is fitted.",
                     section, n_core);
        return result;
    }
    std::int64_t basis_sample_size = options.basis_sample_size;
    if (options.fast) {
        basis_sample_size = fast_ncv_basis_anchors(n_core, spatial_k);
        if (one_chunk_log && !shared_fast) {
            const int gene_k = std::max(spatial_k, 1);
            const int anchors = fast_ncv_basis_anchors(n_core, gene_k);
            spdlog::info("NCV colours (fast): gene vectors from k_g={} neighbours (NCV k={}); "
                         "{} basis anchors x {} = {:.3g}M pairs.", gene_k, spatial_k, anchors,
                         gene_k, static_cast<double>(anchors) * gene_k / 1e6);
        }
    }

    auto finish_full = [&](std::vector<std::int64_t> anchor_ids,
                           std::vector<double> anchor_confidence,
                           Eigen::MatrixXf basis_vecs, Eigen::MatrixXf gene_emb_t,
                           double floor, double colour_seconds,
                           std::vector<std::int64_t> model_ids) {
        NcvColorModel model = finalize_ncv_color_model(
            anchor_ids, anchor_confidence, basis_vecs, options.sample_size, 42, 10, options.graph_k,
            /*include_report_umap=*/true);
        model.spatial_k = spatial_k;
        model.n_components = static_cast<int>(gene_emb_t.rows());
        model.distance_floor = floor;
        model.gene_emb_t = std::move(gene_emb_t);
        model.anchor_ids = std::move(model_ids);
        model.anchor_confidence = std::move(anchor_confidence);
        model.basis_vecs = std::move(basis_vecs);
        result.colour_seconds = colour_seconds;
        result.usable = model.usable();
        result.model = std::move(model);
        result.seconds = seconds_since(t_all);
        if (options.log) {
            const NcvColorModel& m = result.model;
            spdlog::info("Chunk NCV: section {}: {} anchors, {} sample(s), {:.1f} s (anchors {:.1f}, "
                         "basis {:.1f}, colours {:.1f}); model {}.", section,
                         m.anchor_ids.size(), m.sample_ids.size(), result.seconds,
                         result.anchors_seconds, result.basis_seconds, result.colour_seconds,
                         result.usable ? "fitted" : "not usable");
        }
        if (!result.usable) {
            spdlog::warn("Chunk NCV: section {} did not get a usable colour model "
                         "(insufficient anchors after the confidence ladder).", section);
        }
    };

    // A shared basis exists only for graph clustering, whose section is one
    // chunk.
    if (!options.fast && shared_full) {
        // The graph clustering's NCV model (one chunk): its basis anchors,
        // gene vectors and distance floor are the one-chunk section's colour basis.
        const auto t_basis = clock_type::now();
        ChunkProcessingRows rows = with_molecule_index(phase1.front().rows, [&](auto tag) {
            return load_chunk_processing_rows<typename decltype(tag)::type>(
                store, dir, phase1.front().chunk_id, /*processing_order=*/true);
        });
        const std::int64_t n = rows.data.n_molecules();
        const std::size_t n_anchors = shared_basis->basis_ids.size();
        std::vector<double> anchor_conf(n_anchors);
        std::vector<std::int64_t> anchor_ids(n_anchors);
        for (std::size_t i = 0; i < n_anchors; ++i) {
            const std::int64_t id = shared_basis->basis_ids[i];
            if (id < 0 || id >= n) {
                throw std::runtime_error("chunk ncv: the shared basis anchor is outside the chunk");
            }
            anchor_conf[i] = rows.confidence[static_cast<std::size_t>(id)];
            anchor_ids[i] = rows.data.input_row.empty()
                ? id : rows.data.input_row[static_cast<std::size_t>(id)];
        }
        result.n_anchors = static_cast<int>(n_anchors);
        result.n_candidates = static_cast<std::int64_t>(n_anchors);
        result.basis_seconds = seconds_since(t_basis);
        std::vector<std::int64_t> model_ids = anchor_ids;
        finish_full(std::move(anchor_ids), std::move(anchor_conf), shared_basis->basis_vecs,
                    shared_basis->gene_emb_t, shared_basis->distance_floor, 0.0,
                    std::move(model_ids));
        return result;
    }

    // ------------------------------------------- confidence ladder (pass 1)
    // With the fast colours this pass also runs the calibration rounds of T
    // over the selected chunks' segmentation graphs (the rows are in
    // processing order, the order of the edge file) and takes the raw kNN
    // distances of their calibration sample for the target spread.
    std::array<std::int64_t, 8> counts{};
    std::array<std::array<double, 4>, 8> boxes{};
    for (auto& b : boxes) b = {std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()};
    std::vector<double> pooled_floor_distances;
    std::vector<std::int64_t> gene_counts(static_cast<std::size_t>(n_genes), 0);
    FastNcvCalibrationCurve curve;
    std::int64_t calibration_chunks = 0;
    double calibration_seconds = 0.0;
    static const std::vector<std::int64_t> kNoIds;

    constexpr std::int64_t kMaxCalibrationChunks = 8;
    std::vector<char> calibration_selected(phase1.size(), 0);
    if (options.fast) {
        if (static_cast<std::int64_t>(phase1.size()) <= kMaxCalibrationChunks) {
            calibration_selected.assign(phase1.size(), 1);
        } else {
            for (std::size_t p : even_subsample(phase1.size(), kMaxCalibrationChunks)) {
                calibration_selected[p] = 1;
            }
        }
    }
    std::int64_t calibration_core = 0;
    for (std::size_t ci = 0; ci < phase1.size(); ++ci) {
        if (calibration_selected[ci]) calibration_core += phase1[ci].core_rows;
    }

    const bool one_chunk = phase1.size() == 1;
    const auto t_anchor = clock_type::now();
    for (std::size_t ci = 0; ci < phase1.size(); ++ci) {
        const auto& info = phase1[ci];
        const bool calibrate = options.fast && calibration_selected[ci] != 0;
        with_molecule_index(info.rows, [&](auto tag) {
            using IdxT = typename decltype(tag)::type;
            ChunkProcessingRows rows = load_chunk_processing_rows<IdxT>(
                store, dir, info.chunk_id, /*processing_order=*/true);
            to_ncv_gene_ids(rows.data.gene, view, categories);
            std::vector<std::int64_t> ids = core_ids(rows);
            const std::int64_t floor_want = std::max<std::int64_t>(
                0, static_cast<std::int64_t>(std::llround(
                       static_cast<double>(kNcvFloorSample) * static_cast<double>(ids.size()) /
                       static_cast<double>(n_core))));
            std::vector<std::int64_t> floor_sample;
            if (floor_want > 0) {
                for (std::int64_t p : even_sample_ids(static_cast<std::int64_t>(ids.size()), floor_want)) {
                    floor_sample.push_back(ids[static_cast<std::size_t>(p)]);
                }
            }
            const std::vector<std::int64_t> cal_sample =
                calibrate && !ids.empty() ? calibration_sample(ids, calibration_core) : kNoIds;
            if (!shared_fast && !floor_sample.empty()) {
                const Eigen::MatrixXd pos = rows.data.position_matrix();
                for (double d : closest_nonzero_distances<IdxT>(pos, floor_sample)) {
                    pooled_floor_distances.push_back(d);
                }
            }
            for (std::int64_t i : ids) {
                const std::size_t k = static_cast<std::size_t>(i);
                const int gene = rows.data.gene[k];
                if (gene >= 1 && gene <= n_genes) ++gene_counts[static_cast<std::size_t>(gene - 1)];
                const double c = rows.confidence[k];
                const double x = rows.data.x[k];
                const double y = rows.data.y[k];
                for (std::size_t t = 0; t < kNcvConfidenceLadder.size(); ++t) {
                    if (c < kNcvConfidenceLadder[t]) continue;
                    ++counts[t];
                    boxes[t][0] = std::min(boxes[t][0], x);
                    boxes[t][1] = std::max(boxes[t][1], x);
                    boxes[t][2] = std::min(boxes[t][2], y);
                    boxes[t][3] = std::max(boxes[t][3], y);
                }
            }
            if (calibrate && !ids.empty()) {
                const auto t_cal = clock_type::now();
                if (one_chunk_log)
                    spdlog::info("NCV colours (fast): building the molecule graph...");
                const MoleculeGraph graph =
                    chunk_filtered_graph<IdxT>(dir, info.chunk_id, rows.data.n_molecules(), options.graph);
                if (one_chunk_log)
                    spdlog::info("NCV colours (fast): calibrating the number of averaging rounds...");
                // A one-chunk section's calibration sample is the whole curve, so its
                // target spread is known before the rounds and they stop at it
                // (the one-chunk section's stop); a cut section adds the chunks' per-round
                // sums, so every chunk runs all the rounds.
                double stop_at = -1.0;
                if (one_chunk) {
                    const double floor = shared_fast
                        ? shared_basis->distance_floor
                        : median_closest_nonzero_distances(pooled_floor_distances);
                    const Eigen::MatrixXd pos = rows.data.position_matrix();
                    const double target_sum =
                        fast_ncv_target_spread_sum<IdxT>(pos, cal_sample, spatial_k, floor);
                    curve.target_sum += target_sum;
                    stop_at = target_sum / static_cast<double>(cal_sample.size());
                }
                static const std::vector<double> kNoZ;
                accumulate_fast_ncv_calibration(
                    graph, rows.data.x, rows.data.y, rows.data.is_3d() ? rows.data.z : kNoZ,
                    cal_sample, curve, kFastNcvMaxRounds, stop_at);
                ++calibration_chunks;
                calibration_seconds += seconds_since(t_cal);
                // The graph and the rounds' moment buffers of this chunk are gone:
                // hand their pages back, as a stage boundary between chunks would.
                release_free_heap();
            }
        });
    }
    const double distance_floor = shared_fast
        ? shared_basis->distance_floor
        : median_closest_nonzero_distances(std::move(pooled_floor_distances));

    auto finish_fast = [&](Eigen::MatrixXf gene_emb_t, const FastNcvCalibration& cal) {
        const auto t_coords = clock_type::now();
        if (one_chunk_log)
            spdlog::info("NCV colours (fast): embedding the gene vectors into 3-D...");
        FastNcvGeneCoordinates gene_coords =
            fast_ncv_gene_coordinates(gene_emb_t, gene_counts, 42);
        if (one_chunk_log) {
            spdlog::info("NCV colours (fast): {} gene coordinates from {} ({} genes without a "
                         "vector).", gene_coords.n_used,
                         gene_coords.pca ? "PCA" : "UMAP", n_genes - gene_coords.n_used);
        }
        if (gene_coords.n_used == 0) {
            spdlog::warn("Chunk NCV: the gene vectors of section {} are empty; no fast colour "
                         "model is fitted.", section);
            return;
        }
        if (cal.sample_size == 0 || cal.rounds <= 0) {
            throw std::runtime_error("chunk ncv: the calibration of section " +
                                     std::to_string(section) + " has no sample");
        }
        NcvColorModel model;
        model.spatial_k = spatial_k;
        model.n_components = static_cast<int>(gene_emb_t.rows());
        model.distance_floor = distance_floor;
        model.gene_emb_t = std::move(gene_emb_t);
        model.fast = true;
        model.fast_gene_coords = std::move(gene_coords.coords);
        model.fast_gene_fallback = gene_coords.fallback;
        model.fast_gene_used = std::move(gene_coords.used);
        model.fast_gene_used_count = gene_coords.n_used;
        model.fast_gene_pca = gene_coords.pca;
        model.fast_rounds = cal.rounds;
        model.fast_target_spread = cal.target_spread;
        model.fast_graph_spread = cal.graph_spread;
        model.fast_calibration_molecules = cal.sample_size;
        result.colour_seconds = seconds_since(t_coords);
        result.usable = model.usable();
        result.model = std::move(model);
        result.seconds = seconds_since(t_all);
        if (options.log) {
            spdlog::info("Chunk NCV: section {}: fast gene coordinates of {} genes ({} with a "
                         "vector, {}) in {:.1f} s.", section, n_genes,
                         result.model.fast_gene_used_count,
                         result.model.fast_gene_pca ? "PCA" : "UMAP", result.colour_seconds);
            const double ratio = cal.target_spread > 0 ? cal.graph_spread / cal.target_spread : 0.0;
            if (one_chunk_log) {
                spdlog::info("NCV colours (fast): T={} averaging rounds; mean squared spread "
                             "{:.4g} (averaging) vs {:.4g} (k={} neighbourhood), ratio {:.3f}, "
                             "over {} molecules.", cal.rounds, cal.graph_spread,
                             cal.target_spread, spatial_k, ratio, cal.sample_size);
            } else {
                spdlog::info("Chunk NCV: section {}: T={} averaging rounds from {} molecules of {} "
                             "chunk(s) over the chunks' graphs (spread {:.4g} vs {:.4g}, ratio "
                             "{:.3f}); {:.1f} s.", section, cal.rounds, cal.sample_size,
                             calibration_chunks, cal.graph_spread, cal.target_spread, ratio,
                             calibration_seconds);
            }
        }
    };

    if (options.fast && shared_fast) {
        // The graph clustering's gene vectors and distance floor: the
        // one-chunk section's `fast_ncv_colors()` with its shared NCV basis.
        if (one_chunk_log)
            spdlog::info("NCV colours (fast): using the gene vectors of the molecule clustering.");
        result.n_anchors = static_cast<int>(shared_basis->basis_ids.size());
        result.n_candidates = static_cast<std::int64_t>(result.n_anchors);
        result.anchors_seconds = seconds_since(t_anchor) - calibration_seconds;
        finish_fast(shared_basis->gene_emb_t, fast_ncv_calibration_from_curve(curve));
        return result;
    }

    const std::int64_t target = std::min<std::int64_t>(basis_sample_size, n_core);
    const int chosen = ncv_ladder_level(counts, target);
    const double threshold = kNcvConfidenceLadder[static_cast<std::size_t>(chosen)];
    const std::int64_t n_candidates = counts[static_cast<std::size_t>(chosen)];
    result.n_candidates = n_candidates;
    if (n_candidates <= 1) {
        spdlog::warn("Chunk NCV: section {} has {} anchor candidate(s) at confidence >= {:.2f}; "
                     "no colour model is fitted.", section, n_candidates, threshold);
        return result;
    }

    const auto& cb = boxes[static_cast<std::size_t>(chosen)];
    const NcvAnchorGrid grid(cb[0], cb[1], cb[2], cb[3], target);
    NcvAnchorSampler sampler(grid, target);
    auto stream_candidates = [&](auto&& fn) {
        for (const auto& info : phase1) {
            ChunkRowStream rows(store, info.chunk_id);
            const std::vector<double> confidence =
                read_chunk_confidence(dir, info.chunk_id, rows.rows());
            std::int64_t i = 0;
            while (rows.next()) {
                const ChunkStoreRow& row = rows.row();
                if (row.core && confidence[static_cast<std::size_t>(i)] >= threshold) {
                    fn(row, confidence[static_cast<std::size_t>(i)]);
                }
                ++i;
            }
        }
    };
    stream_candidates([&](const ChunkStoreRow& row, double) {
        sampler.count(row.x, row.y);
    });
    sampler.finish_counts();
    stream_candidates([&](const ChunkStoreRow& row, double) {
        sampler.add(make_ncv_anchor_candidate(
            row.input_row, row.x, row.y, section_is_3d ? row.z : 0.0, row.gene));
    });
    std::vector<NcvAnchorCandidate> anchors = sampler.finish();

    const std::size_t n_anchors = anchors.size();
    result.n_anchors = static_cast<int>(n_anchors);
    result.anchors_seconds = seconds_since(t_anchor) - calibration_seconds;
    if (anchors.size() <= 1) {
        spdlog::warn("Chunk NCV: section {} selected {} anchor(s); no colour model is fitted.",
                     section, anchors.size());
        return result;
    }
    if (options.log) {
        spdlog::info("Chunk NCV: section {}: {} candidate(s) at confidence >= {:.2f}, {} anchor(s), "
                     "spatial k={}, distance floor {:.6g}.", section, n_candidates, threshold,
                     anchors.size(), spatial_k, distance_floor);
    }
    if (one_chunk_log) {
        spdlog::info("NCV basis anchors: selected {} molecules for basis learning.",
                     anchors.size());
    }

    // ------------------------------------------------- anchor vectors (pass 2)
    const auto t_basis = clock_type::now();
    // `anchors` is sorted by its candidate fields: look each core row's
    // candidate up in that order instead of holding a second identity map
    // (the map was ~6 MiB on the quick crop, all of it during the peak).
    auto anchor_of = [&](const NcvAnchorCandidate& c) -> std::size_t {
        const auto it = std::lower_bound(anchors.begin(), anchors.end(), c);
        if (it == anchors.end() || *it < c || c < *it) return n_anchors;
        return static_cast<std::size_t>(it - anchors.begin());
    };

    // A one-chunk section builds its anchor matrix directly in anchor order:
    // the general path's per-anchor column lists and the rebuilt matrix would
    // otherwise hold two extra copies of it.
    std::vector<std::vector<int>> column_genes;
    std::vector<std::vector<float>> column_values;
    if (!one_chunk) {
        column_genes.resize(n_anchors);
        column_values.resize(n_anchors);
    }
    std::vector<double> anchor_confidence(options.fast ? 0 : n_anchors, 0.0);
    std::vector<std::int64_t> one_chunk_anchor_rows(one_chunk ? n_anchors : 0, -1);
    Eigen::SparseMatrix<float> one_chunk_anchor_cm;

    for (std::size_t ci = 0; ci < phase1.size(); ++ci) {
        const auto& info = phase1[ci];
        with_molecule_index(info.rows, [&](auto tag) {
            using IdxT = typename decltype(tag)::type;
            ChunkProcessingRows rows = load_chunk_processing_rows<IdxT>(
                store, dir, info.chunk_id, /*processing_order=*/true);
            const Eigen::MatrixXd pos = rows.data.position_matrix();
            std::vector<std::int64_t> ids = core_ids(rows);
            if (!one_chunk && options.fast && calibration_selected[ci] != 0 && !ids.empty()) {
                curve.target_sum += fast_ncv_target_spread_sum<IdxT>(
                    pos, calibration_sample(ids, calibration_core), spatial_k, distance_floor);
            }
            std::vector<std::int64_t> local_ids;
            std::vector<std::size_t> global_ids;
            for (std::int64_t i : ids) {
                const std::size_t k = static_cast<std::size_t>(i);
                const NcvAnchorCandidate c = make_ncv_anchor_candidate(
                    rows.data.input_row[k], rows.data.x[k], rows.data.y[k],
                    rows.data.z.empty() ? 0.0 : rows.data.z[k], rows.data.gene[k]);
                const std::size_t anchor = anchor_of(c);
                if (anchor == n_anchors) continue;
                local_ids.push_back(i);
                global_ids.push_back(anchor);
                if (!options.fast) anchor_confidence[anchor] = rows.confidence[k];
                if (one_chunk) one_chunk_anchor_rows[anchor] = i;
            }
            if (local_ids.empty()) return;
            // The anchors' identity above is the molecule's (its own gene);
            // the neighbourhood counts below are over the model's genes.
            to_ncv_gene_ids(rows.data.gene, view, categories);

            if (one_chunk &&
                std::none_of(one_chunk_anchor_rows.begin(), one_chunk_anchor_rows.end(),
                             [](std::int64_t id) { return id < 0; })) {
                // The rows are mapped: the sorted candidates and their confidence
                // vector are not read again by the fast fit, so drop them before
                // the neighbourhood matrix's 32 MiB query block.
                if (options.fast) {
                    std::vector<NcvAnchorCandidate>().swap(anchors);
                    std::vector<double>().swap(anchor_confidence);
                    // Only the genes and positions are read by the matrix builder;
                    // the row copies (3D z, confidence, input rows, ids) are not.
                    std::vector<std::int64_t>().swap(local_ids);
                    std::vector<std::size_t>().swap(global_ids);
                    std::vector<std::int64_t>().swap(ids);
                    std::vector<double>().swap(rows.confidence);
                    std::vector<std::uint8_t>().swap(rows.core);
                    std::vector<double>().swap(rows.data.x);
                    std::vector<double>().swap(rows.data.y);
                    std::vector<double>().swap(rows.data.z);
                    std::vector<double>().swap(rows.data.confidence);
                    std::vector<int>().swap(rows.data.cluster);
                    std::vector<int>().swap(rows.data.prior_segmentation);
                    std::vector<std::uint64_t>().swap(rows.data.source_transcript_id);
                    std::vector<std::int64_t>().swap(rows.data.input_row);
                }
                one_chunk_anchor_cm = neighborhood_count_matrix_subset<IdxT>(
                    pos, rows.data.gene, one_chunk_anchor_rows, spatial_k, n_genes, distance_floor);
                for (int col = 0; col < one_chunk_anchor_cm.outerSize(); ++col) {
                    for (Eigen::SparseMatrix<float>::InnerIterator it(one_chunk_anchor_cm, col); it; ++it) {
                        it.valueRef() = ncv_log_transform(it.value());
                    }
                }
                if (options.fast)
                    std::vector<std::int64_t>().swap(one_chunk_anchor_rows);
                return;
            }
            column_genes.resize(n_anchors);
            column_values.resize(n_anchors);
            Eigen::SparseMatrix<float> anchor_cm = neighborhood_count_matrix_subset<IdxT>(
                pos, rows.data.gene, local_ids, spatial_k, n_genes, distance_floor
            );
            for (int col = 0; col < anchor_cm.outerSize(); ++col) {
                const std::size_t global = global_ids[static_cast<std::size_t>(col)];
                for (Eigen::SparseMatrix<float>::InnerIterator it(anchor_cm, col); it; ++it) {
                    column_genes[global].push_back(static_cast<int>(it.row()));
                    column_values[global].push_back(ncv_log_transform(it.value()));
                }
            }
        });
    }

    std::int64_t nnz = 0;
    if (one_chunk && one_chunk_anchor_cm.cols() == static_cast<Eigen::Index>(n_anchors)) {
        nnz = one_chunk_anchor_cm.nonZeros();
        if (nnz <= 0) {
            spdlog::warn("Chunk NCV: the anchor vectors of section {} are empty; no colour model is "
                         "fitted.", section);
            return result;
        }
    } else {
        for (const auto& column : column_genes) nnz += static_cast<std::int64_t>(column.size());
        if (nnz <= 0) {
            spdlog::warn("Chunk NCV: the anchor vectors of section {} are empty; no colour model is "
                         "fitted.", section);
            return result;
        }
    }
    Eigen::SparseMatrix<float> anchor_cm;
    if (one_chunk && one_chunk_anchor_cm.cols() == static_cast<Eigen::Index>(n_anchors)) {
        anchor_cm = std::move(one_chunk_anchor_cm);
    } else {
        anchor_cm.resize(n_genes, static_cast<Eigen::Index>(n_anchors));
        anchor_cm.reserve(nnz);
        for (std::size_t col = 0; col < n_anchors; ++col) {
            const int c = static_cast<int>(col);
            anchor_cm.startVec(c);
            for (std::size_t j = 0; j < column_genes[col].size(); ++j) {
                anchor_cm.insertBack(column_genes[col][j], c) = column_values[col][j];
            }
        }
        anchor_cm.finalize();
    }
    column_genes = {};
    column_values = {};

    if (options.fast) {
        // The fast colours need only the anchor matrix from here: release the
        // candidate list and anchor rows before the dense projection so a
        // one-chunk section does not peak above the full section.
        std::vector<NcvAnchorCandidate>().swap(anchors);
        std::vector<double>().swap(anchor_confidence);
        std::vector<std::int64_t>().swap(one_chunk_anchor_rows);
        release_free_heap();
    }
    Eigen::MatrixXf gene_emb_t =
        estimate_gene_vectors(anchor_cm, options.n_components, /*per_molecule=*/false);
    result.basis_seconds = seconds_since(t_basis);

    // ------------------------------------------------------- the fast colours
    if (options.fast) {
        // The fast path never reads the matrix again: release it before the
        // gene-coordinate UMAP, so it does not sit under that stage's peak.
        Eigen::SparseMatrix<float>().swap(anchor_cm);
        release_free_heap();
        finish_fast(std::move(gene_emb_t), fast_ncv_calibration_from_curve(curve));
        return result;
    }

    // ------------------------------------------------------- the colour model
    const auto t_colour = clock_type::now();
    Eigen::MatrixXf basis_vecs = dense_times_sparse(gene_emb_t, anchor_cm);
    std::vector<std::int64_t> anchor_rows(n_anchors);
    std::vector<std::int64_t> anchor_ids(n_anchors);
    for (std::size_t i = 0; i < n_anchors; ++i) {
        anchor_rows[i] = anchors[i].row;
        anchor_ids[i] = static_cast<std::int64_t>(ncv_anchor_identity(anchors[i]));
    }
    finish_full(std::move(anchor_rows), std::move(anchor_confidence), std::move(basis_vecs),
                std::move(gene_emb_t), distance_floor, seconds_since(t_colour),
                std::move(anchor_ids));
    return result;
}

// ============================================================================
// The fast colours of a chunked section
// ============================================================================

namespace {

struct NcvAverageHeader {
    std::int64_t chunk_id = 0;
    std::int64_t n_core = 0;
};
static_assert(std::is_trivially_copyable_v<NcvAverageHeader>,
              "the .ncvavg header is a POD block");
static_assert(sizeof(NcvAverageHeader) == 2 * 8, "the .ncvavg header has no padding");

}  // namespace

std::string chunk_ncv_average_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkNcvAverage, chunk_id);
}

void write_chunk_ncv_average(const std::string& dir, int chunk_id,
                             const Eigen::MatrixXf& averaged) {
    if (averaged.rows() != 3) {
        throw std::runtime_error("chunk ncv: the averaged coordinates must have 3 rows");
    }
    const std::string path = chunk_ncv_average_path(dir, chunk_id);
    NcvAverageHeader header;
    header.chunk_id = chunk_id;
    header.n_core = static_cast<std::int64_t>(averaged.cols());
    ScratchWriter out(path, std::size_t{1} << 20);
    out.header(ScratchKind::ChunkNcvAverage, header);
    // Eigen stores a column-major 3 x n matrix as one contiguous block, the
    // per-row order the reader expects.
    out.write(averaged.data(), static_cast<std::size_t>(averaged.size()) * sizeof(float));
    out.set_expected_bytes(static_cast<std::int64_t>(sizeof(ScratchPrefix) + sizeof(header)) +
                           header.n_core * 3 * static_cast<std::int64_t>(sizeof(float)));
    out.commit();
}

Eigen::MatrixXf read_chunk_ncv_average(const std::string& dir, int chunk_id,
                                       std::int64_t expected_core) {
    const std::string path = chunk_ncv_average_path(dir, chunk_id);
    ScratchReader in(path);
    const NcvAverageHeader header = in.header<NcvAverageHeader>(ScratchKind::ChunkNcvAverage);
    if (header.chunk_id != chunk_id || header.n_core < 0 ||
        in.bytes() != static_cast<std::int64_t>(sizeof(ScratchPrefix) + sizeof(header)) +
                           header.n_core * 3 * static_cast<std::int64_t>(sizeof(float))) {
        throw std::runtime_error("chunk ncv: '" + path +
                                 "' is not an averaged-coordinate file of chunk " +
                                 std::to_string(chunk_id));
    }
    const std::int64_t core = header.n_core;
    if (expected_core >= 0 && core != expected_core) {
        throw std::runtime_error("chunk ncv: '" + path + "' has " + std::to_string(core) +
                                 " core rows, the .seg " + std::to_string(expected_core));
    }
    Eigen::MatrixXf out(3, static_cast<Eigen::Index>(core));
    if (core > 0) {
        in.read(out.data(), static_cast<std::size_t>(core * 3 * sizeof(float)),
                "averaged coordinates");
    }
    return out;
}

template <class IdxT>
std::vector<std::int64_t> chunk_lab_sample_columns(
    std::int64_t core_rows, const std::int64_t* positions, std::size_t count,
    std::int64_t offset, const std::vector<std::uint8_t>& core,
    const std::vector<IdxT>& store_row) {
    if (core_rows < 0 || core.size() != store_row.size()) {
        throw std::invalid_argument("chunk ncv: invalid Lab-map sample arguments");
    }
    const std::int64_t n_rows = static_cast<std::int64_t>(core.size());
    std::vector<IdxT> core_store_rows;
    core_store_rows.reserve(static_cast<std::size_t>(core_rows));
    std::vector<IdxT> column_of_store(static_cast<std::size_t>(n_rows), -1);
    for (std::int64_t i = 0; i < n_rows; ++i) {
        if (!core[static_cast<std::size_t>(i)]) continue;
        const IdxT row = store_row[static_cast<std::size_t>(i)];
        if (row < 0 || row >= n_rows || column_of_store[static_cast<std::size_t>(row)] >= 0) {
            throw std::runtime_error("chunk ncv: the chunk's store rows are not a core-row map");
        }
        column_of_store[static_cast<std::size_t>(row)] = 0;
        core_store_rows.push_back(row);
    }
    if (static_cast<std::int64_t>(core_store_rows.size()) != core_rows) {
        throw std::runtime_error("chunk ncv: the chunk's core-row map has the wrong size");
    }
    IdxT column = 0;
    for (std::int64_t row = 0; row < n_rows; ++row) {
        if (column_of_store[static_cast<std::size_t>(row)] >= 0) {
            column_of_store[static_cast<std::size_t>(row)] = column++;
        }
    }
    std::vector<std::int64_t> columns;
    columns.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::int64_t position = positions[i] - offset;
        if (position < 0 || position >= core_rows) {
            throw std::invalid_argument("chunk ncv: Lab-map sample position outside the core rows");
        }
        const IdxT row = core_store_rows[static_cast<std::size_t>(position)];
        columns.push_back(column_of_store[static_cast<std::size_t>(row)]);
    }
    return columns;
}

template std::vector<std::int64_t> chunk_lab_sample_columns<NarrowMoleculeIndex>(
    std::int64_t, const std::int64_t*, std::size_t, std::int64_t,
    const std::vector<std::uint8_t>&, const std::vector<NarrowMoleculeIndex>&);
template std::vector<std::int64_t> chunk_lab_sample_columns<WideMoleculeIndex>(
    std::int64_t, const std::int64_t*, std::size_t, std::int64_t,
    const std::vector<std::uint8_t>&, const std::vector<WideMoleculeIndex>&);

ChunkNcvColorsResult apply_chunk_ncv_colors(const std::string& dir, int section,
                                              const NcvColorModel& model, bool log) {
    ChunkNcvColorsResult result;
    const auto t0 = clock_type::now();
    ChunkStore store(dir);
    std::vector<ChunkStoreChunk> chunks;
    for (const auto& c : store.meta().chunks) {
        if (c.section == section) chunks.push_back(c);
    }
    std::sort(chunks.begin(), chunks.end(),
              [](const ChunkStoreChunk& a, const ChunkStoreChunk& b) { return a.id < b.id; });
    if (chunks.empty()) {
        throw std::runtime_error("chunk ncv: the store has no chunk of tissue section " +
                                 std::to_string(section));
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

    const auto t_fit = clock_type::now();
    result.sample_rows = std::min<std::int64_t>(result.core_rows, kFastNcvLabSample);
    Eigen::MatrixXf sample;
    std::int64_t n_sample = 0;
    // Every run samples in processing order: the chunks in order, each chunk's
    // core rows in its processing (spatial) order. The `.ncvavg` files are in
    // store row order, so the sample positions map through the `.nbr` row maps.
    const std::vector<std::int64_t> sample_positions =
        even_sample_ids(result.core_rows, result.sample_rows);
    sample.resize(3, static_cast<Eigen::Index>(sample_positions.size()));
    std::size_t position_at = 0;
    std::int64_t global = 0;
    for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
        const ChunkStoreChunk& chunk = chunks[ci];
        const std::int64_t core = segments[ci].n_core;
        const std::size_t position_begin = position_at;
        while (position_at < sample_positions.size() &&
               sample_positions[position_at] < global + core) {
            ++position_at;
        }
        if (position_at > position_begin) {
            const std::int64_t rows = chunk.core_rows + chunk.halo_rows;
            const std::vector<std::int64_t> columns = with_molecule_index(rows, [&](auto tag) {
                using IdxT = typename decltype(tag)::type;
                const ChunkProcessingRowOrder<IdxT> order =
                    load_chunk_processing_row_order<IdxT>(dir, chunk.id, rows, chunk.core_rows);
                return chunk_lab_sample_columns(core, sample_positions.data() + position_begin,
                                                position_at - position_begin, global,
                                                order.core, order.store_row);
            });
            const Eigen::MatrixXf averaged =
                read_chunk_ncv_average(dir, chunk.id, core);
            for (const std::int64_t column : columns) {
                sample.col(static_cast<Eigen::Index>(n_sample++)) =
                    averaged.col(static_cast<Eigen::Index>(column));
            }
        }
        global += core;
    }
    if (position_at != sample_positions.size()) {
        throw std::runtime_error("chunk ncv: the core rows of section " +
                                 std::to_string(section) + " do not match the chunks");
    }
    if (n_sample != result.sample_rows) sample.conservativeResize(3, n_sample);
    result.sample_rows = n_sample;
    if (n_sample <= 0) {
        throw std::runtime_error("chunk ncv: the fast Lab map of section " +
                                 std::to_string(section) + " has no sample");
    }
    const FastNcvColorMap map = fit_fast_ncv_color_map(sample);
    const double outside_share = fast_ncv_outside_gamut_share(apply_fast_ncv_color_map(sample, map));
    sample = Eigen::MatrixXf();
    result.fit_seconds = seconds_since(t_fit);
    if (log) {
        const bool one_chunk_section =
            chunks.size() == 1 && store.meta().sections.size() == 1;
        if (one_chunk_section) {
            spdlog::info("NCV colours (fast): Lab map rotated by {} deg, L sign {:+d}, shared "
                         "scale {:.6g}; {:.1f}% of the molecules outside sRGB before clipping "
                         "(target <= {:g}%); an even sample of {} of {} core molecules, {:.1f} s.",
                         map.angle_degrees, map.light_sign, map.scale,
                         100.0 * outside_share, 100.0 * kFastNcvGamutOutsideShare,
                         n_sample, result.core_rows, result.fit_seconds);
        } else {
            spdlog::info("Section {}: fast NCV Lab map from an even sample of {} of {} core "
                         "molecules: rotation {} deg, L sign {:+d}, shared scale {:.6g}, {:.1f}% "
                         "of the sample outside sRGB before clipping (target <= {:g}%); {:.1f} s.",
                         section, n_sample, result.core_rows, map.angle_degrees,
                         map.light_sign, map.scale, 100.0 * outside_share,
                         100.0 * kFastNcvGamutOutsideShare, result.fit_seconds);
        }
    }

    // The hex colours into every chunk's .seg.
    const auto t_write = clock_type::now();
    for (const auto& c : chunks) {
        const std::int64_t coloured = patch_chunk_seg_ncv_colors(dir, c.id, map);
        if (log) {
            spdlog::debug("Section {}: chunk {}: {} core rows coloured.", section, c.id, coloured);
        }
    }
    result.write_seconds = seconds_since(t_write);

    result.seconds = seconds_since(t0);
    return result;
}

}  // namespace baysor
