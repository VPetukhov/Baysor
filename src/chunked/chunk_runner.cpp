// Phase 2 of a chunked section: the segmentation of one chunk with the section's
// fitted parameters, and the per-chunk result file (see chunk_runner.h).

#include "baysor/chunked/chunk_runner.h"

#include "baysor/chunked/chunk_fits.h"
#include "baysor/chunked/chunk_ncv.h"
#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/segmentation_stage.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/global_params.h"
#include "baysor/processing/models/cell_stats.h"
#include "baysor/chunked/chunk_report.h"
#include "baysor/reporting/report_image.h"
#include "baysor/processing/color_utils.h"
#include "baysor/utils/file_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/run_control.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace baysor {

namespace {

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;

double seconds_since(const clock_type::time_point& t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// ============================================================================
// The .seg file
// ============================================================================

constexpr std::int64_t kSegHeaderBytes = sizeof(ScratchPrefix) + sizeof(ChunkSegMeta);
constexpr std::int64_t kSegMoleculeBytes = sizeof(ChunkSegMolecule);
constexpr std::int64_t kSegCellBytes = sizeof(ChunkSegCell);
constexpr std::int64_t kSegExpectedBytes = sizeof(ChunkSegExpected);
constexpr std::int64_t kSegFlagsOffset = sizeof(ScratchPrefix) + offsetof(ChunkSegMeta, flags);
constexpr std::size_t kSegCoreOffset = offsetof(ChunkSegMolecule, core);
constexpr std::size_t kSegColorOffset = offsetof(ChunkSegMolecule, ncv_color);

/// The byte size of a `.seg` file of `h`'s counts: the sections' sizes follow
/// from the counts, so the header carries no offsets.
std::int64_t seg_file_bytes(const ChunkSegMeta& h) {
    return kSegHeaderBytes + h.n_rows * kSegMoleculeBytes + h.n_cells * kSegCellBytes +
           h.n_expected * kSegExpectedBytes;
}

std::int64_t seg_cell_offset(const ChunkSegMeta& h) {
    return kSegHeaderBytes + h.n_rows * kSegMoleculeBytes;
}

std::int64_t seg_expected_offset(const ChunkSegMeta& h) {
    return seg_cell_offset(h) + h.n_cells * kSegCellBytes;
}

/// Read and validate a `.seg` header: the prefix (magic and version) and the
/// file size against the header's counts. Throws std::runtime_error on a
/// missing, truncated or foreign file.
ChunkSegMeta read_seg_header(std::istream& in, const std::string& path) {
    read_scratch_prefix(in, ScratchKind::ChunkSeg, path);
    ChunkSegMeta h{};
    in.read(reinterpret_cast<char*>(&h), static_cast<std::streamsize>(sizeof(h)));
    if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
    if (h.n_rows < 0 || h.n_cells < 0 || h.n_genes < 0 || h.n_expected < 0 || h.n_core < 0) {
        throw std::runtime_error("chunk runner: '" + path + "' has an invalid header");
    }
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    if (ec) throw std::runtime_error("chunk runner: cannot stat '" + path + "'");
    if (static_cast<std::int64_t>(size) != seg_file_bytes(h)) {
        throw std::runtime_error("chunk runner: '" + path +
                                 "' is truncated or has a size that does not match its header");
    }
    return h;
}

/// Read `count` records of `T` at `offset` into `out`.
template <class T>
void read_records(std::istream& in, const std::string& path, std::int64_t offset, std::int64_t count,
                  std::vector<T>* out) {
    out->resize(static_cast<std::size_t>(count));
    if (count == 0) return;
    in.clear();
    in.seekg(offset);
    in.read(reinterpret_cast<char*>(out->data()),
            static_cast<std::streamsize>(count * static_cast<std::int64_t>(sizeof(T))));
    if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
}

void check_expected_entries(const std::string& path, const ChunkSegMeta& h,
                            const std::vector<ChunkSegExpected>& expected) {
    for (const ChunkSegExpected& entry : expected) {
        if (entry.cell < 1 || entry.cell > h.n_cells || entry.gene < 0 || entry.gene >= h.n_genes) {
            throw std::runtime_error("chunk runner: '" + path +
                                     "' has a bad expected-count entry");
        }
    }
}
// ============================================================================
// The run's inputs
// ============================================================================

/// The per-chunk fields of fits.json: `n_cells_init` and the duplicate points
/// the confidence stage's jitter moved (the BMM loop consumes their draws). A
/// chunk of a section with centres starts from the centres among its rows (see
/// segment_one); a section of one chunk selects its cells itself, and
/// `n_cells_init` is its count.
struct ChunkFitsFields {
    int n_cells_init = 0;
    bool skipped = false;
    std::uint64_t nbr_digest = 0;
    std::uint64_t confidence_digest = 0;
    std::uint64_t labels_digest = 0;
};

std::map<int, ChunkFitsFields> read_chunk_fits_fields(const std::string& dir) {
    const std::string path = (fs::path(dir) / "fits.json").string();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(
            "chunk runner: '" + path + "' is missing; the chunk parameters must be fitted "
            "before the chunks are segmented");
    }
    nlohmann::json j;
    try {
        in >> j;
    } catch (const std::exception& e) {
        throw std::runtime_error("chunk runner: cannot read '" + path + "': " + e.what());
    }
    std::map<int, ChunkFitsFields> out;
    if (!j.contains("sections") || !j["sections"].is_array()) {
        throw std::runtime_error("chunk runner: '" + path + "' has no sections");
    }
    for (const auto& section : j["sections"]) {
        if (!section.contains("chunks") || !section["chunks"].is_array()) continue;
        const bool skipped = section.value("skipped", false);
        for (const auto& chunk : section["chunks"]) {
            ChunkFitsFields fields;
            fields.n_cells_init = chunk.value("n_cells_init", 0);
            fields.skipped = skipped;
            fields.nbr_digest = chunk.value("nbr_digest", std::uint64_t{0});
            fields.confidence_digest = chunk.value("confidence_digest", std::uint64_t{0});
            fields.labels_digest = chunk.value("labels_digest", std::uint64_t{0});
            out[chunk.value("id", 0)] = fields;
        }
    }
    return out;
}

/// The parameters and options the chunk's run uses.
struct ChunkParamsInput {
    GlobalParams params;
    int n_cells = 0;
    double scale = 0.0;
    std::string scale_std;
};

bool has_file(const std::string& path) {
    std::error_code ec;
    return fs::is_regular_file(path, ec);
}

/// Hash the contents of a file (a rewritten but identical file keeps its
/// fingerprint, which is what a re-run of the fits gives). The path is not
/// hashed: a store copied to another directory keeps its chunks' fingerprints.
/// A missing file hashes as -1.
void hash_file_contents(Hasher64& h, const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        const std::int64_t missing = -1;
        h.update(&missing, sizeof(missing));
        return;
    }
    std::error_code ec;
    const std::int64_t bytes = static_cast<std::int64_t>(fs::file_size(path, ec));
    h.update(&bytes, sizeof(bytes));
    std::vector<char> buffer(1 << 20);
    while (in) {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize got = in.gcount();
        if (got > 0) h.update(buffer.data(), static_cast<std::size_t>(got));
    }
}

/// The store files of one section that every chunk of it shares: the parameter
/// file with its NCV model, the centres and the digest of those files; they are
/// read and hashed once per section.
class SectionInputs {
public:
    /// The inputs of `section`: parsed and digested on the first chunk of the
    /// section, kept for the next ones.
    void load(const std::string& dir, const ChunkStoreMeta& meta, int section,
              int n_cells, const ChunkSegOptions& options) {
        section_ = section;
        const std::string path = chunk_section_params_path(dir, section);
        params.params = read_global_params(path);
        if (!params.params.graph) {
            throw std::runtime_error("chunk runner: '" + path + "' has no graph thresholds");
        }
        if (n_cells <= 0) {
            throw std::runtime_error("chunk runner: section " + std::to_string(section) +
                                     " has no n_cells_init in fits.json");
        }
        params.scale = params.params.scale > 0 ? params.params.scale : options.scale;
        params.scale_std = !params.params.scale_std.empty() ? params.params.scale_std
                                                          : options.scale_std;
        const std::string centres_path = chunk_section_centres_path(dir, section);
        const bool has_centres = has_file(centres_path);
        centres = has_centres ? read_section_centres(centres_path)
                              : std::vector<SectionCentre>{};
        // A chunk of a section with centres that holds none of them starts
        // from one cell of its own.
        params.n_cells = has_centres ? 1 : n_cells;
        for (const auto& c : meta.sections) {
            if (c.id == section) is_3d_ = c.is_3d;
        }
        // The section's files (the parameter file, its NCV model and, when the
        // section selected them, the centres) are hashed once per section.
        Hasher64 hasher;
        hash_file_contents(hasher, path);
        hash_file_contents(hasher, global_params_ncv_path(path));
        if (!centres.empty()) hash_file_contents(hasher, centres_path);
        files_digest = hasher.digest();
    }

    bool loaded(int section) const { return section_ == section; }

    int section() const { return section_; }
    const ChunkParamsInput& chunk_params() const { return params; }
    const std::vector<SectionCentre>& section_centres() const { return centres; }
    bool is_3d() const { return is_3d_; }
    std::uint64_t digest() const { return files_digest; }

private:
    int section_ = -1;
    ChunkParamsInput params;
    std::vector<SectionCentre> centres;
    bool is_3d_ = false;
    std::uint64_t files_digest = 0;
};

std::uint64_t chunk_seg_fingerprint(const std::string& dir, const ChunkStoreMeta& meta,
                                    const ChunkStoreChunk& chunk, const ChunkParamsInput& params,
                                    const ChunkSegOptions& options,
                                    std::uint64_t section_files_digest,
                                    const ChunkFitsFields& fits_fields) {
    Hasher64 h;
    const std::int32_t version = kScratchVersion;
    h.update(&version, sizeof(version));
    h.update(&meta.format_version, sizeof(meta.format_version));
    h.update(&chunk.id, sizeof(chunk.id));
    h.update(&chunk.section, sizeof(chunk.section));
    h.update(&chunk.local_id, sizeof(chunk.local_id));
    h.update(&chunk.core_rows, sizeof(chunk.core_rows));
    h.update(&chunk.halo_rows, sizeof(chunk.halo_rows));
    h.update(&meta.record_bytes, sizeof(meta.record_bytes));
    h.update(&meta.flags, sizeof(meta.flags));
    // The store's fingerprint covers the .mol rows; the fits recorded the
    // digests of the .nbr, .conf and .labels bytes they wrote.
    hash_file_contents(h, scratch_path(dir, ScratchKind::StoreFingerprint));
    h.update(&fits_fields.nbr_digest, sizeof(fits_fields.nbr_digest));
    h.update(&fits_fields.confidence_digest, sizeof(fits_fields.confidence_digest));
    h.update(&fits_fields.labels_digest, sizeof(fits_fields.labels_digest));
    h.update(&fits_fields.skipped, sizeof(fits_fields.skipped));
    // The section's files, digested once when the section's inputs were loaded.
    h.update(&section_files_digest, sizeof(section_files_digest));

    const std::int64_t n_genes = static_cast<std::int64_t>(params.params.genes.size());
    h.update(&n_genes, sizeof(n_genes));
    const std::int64_t n_molecules = params.params.molecule_count;
    h.update(&n_molecules, sizeof(n_molecules));
    const int n_cells = params.n_cells;
    h.update(&n_cells, sizeof(n_cells));
    const GraphParams& graph = *params.params.graph;
    h.update(&graph.long_edge_threshold_log, sizeof(graph.long_edge_threshold_log));
    h.update(&graph.min_edge_length, sizeof(graph.min_edge_length));
    h.update(&graph.normalization_factor, sizeof(graph.normalization_factor));
    h.update(&params.scale, sizeof(params.scale));
    h.update_string(params.scale_std);
    h.update(&options.prior_confidence, sizeof(options.prior_confidence));
    const int min_mols = options.min_molecules_per_cell;
    h.update(&min_mols, sizeof(min_mols));
    h.update(&options.iters, sizeof(options.iters));
    h.update(&options.iters_auto, sizeof(options.iters_auto));
    h.update(&options.expected_counts, sizeof(options.expected_counts));
    h.update(&options.ncv, sizeof(options.ncv));
    return h.digest();
}

// ============================================================================
// One chunk
// ============================================================================

template <class T>
std::vector<T> read_pod_file(const std::string& path, ScratchKind kind, std::int64_t n,
                             const char* what) {
    ScratchReader in(path);
    in.prefix(kind);
    if (in.bytes() != static_cast<std::int64_t>(sizeof(ScratchPrefix)) +
                          n * static_cast<std::int64_t>(sizeof(T))) {
        throw std::runtime_error("chunk runner: truncated " + std::string(what) + " '" +
                                 path + "'");
    }
    return in.get_vector<T>(static_cast<std::size_t>(n), what);
}

using NcvHex = std::array<char, 7>;

/// The chunk's rows in their processing order, the phase-1 core flags, the
/// section's centres among the rows and the graph the segmentation uses.
/// `IdxT` is the chunk's molecule-ID type (one rule on its core + halo rows,
/// molecule_index.h); every step below runs at it.
template <class IdxT>
struct ChunkInputs {
    MoleculeData data;
    std::vector<std::uint8_t> core;
    std::vector<IdxT> order;
    std::vector<IdxT> centre_ids;
    MoleculeGraph graph;
    bool has_labels = false;

    std::int64_t n() const { return data.n_molecules(); }
};

/// Step 1: the chunk's rows, its fitted confidence and the section's MRF labels
/// (both in the store's order), the chunk's processing order, the section's
/// centres among its rows and the graph built from the phase-1 edges.
template <class IdxT>
ChunkInputs<IdxT> load_chunk_inputs(const std::string& dir, const ChunkStore& store,
                                    const ChunkStoreChunk& chunk,
                                    const std::vector<SectionCentre>& centres,
                                    const GraphParams& graph_params, ChunkSegResult* result) {
    ChunkInputs<IdxT> in;
    in.data = store.load_chunk(chunk.id);
    const std::int64_t n = in.n();
    if (n <= 0) {
        throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk.id) +
                                 " has no rows");
    }
    if (n != chunk.core_rows + chunk.halo_rows) {
        throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk.id) +
                                 " does not match the store's metadata");
    }
    result->rows = n;

    // The phase-1 graph: the core flags and the unfiltered edges, in the
    // chunk's processing order. The edge arrays are moved (not copied), so a
    // 3D chunk's three edges per molecule exist once while the graph is built.
    ChunkEdgeFile<IdxT> edge_file = load_chunk_edge_file<IdxT>(dir, chunk.id);
    if (edge_file.n_rows != n || edge_file.n_core != chunk.core_rows) {
        throw std::runtime_error("chunk runner: the .nbr file of chunk " +
                                 std::to_string(chunk.id) + " does not match the store");
    }
    in.core = std::move(edge_file.core);
    result->core_rows = static_cast<std::int64_t>(std::count_if(
        in.core.begin(), in.core.end(), [](std::uint8_t c) { return c != 0; }));
    // The section's initial cells (a section of several chunks): the chunk's rows
    // that are centres of the one-chunk section's selection, by input row, with
    // their rank (the order of the one-chunk section's initial cells).
    std::vector<std::int64_t> centre_rank;
    if (!centres.empty()) {
        centre_rank.assign(static_cast<std::size_t>(n), -1);
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int64_t row = in.data.input_row[static_cast<std::size_t>(i)];
            const auto it = std::lower_bound(
                centres.begin(), centres.end(), row,
                [](const SectionCentre& c, std::int64_t r) { return c.input_row < r; });
            if (it != centres.end() && it->input_row == row) {
                centre_rank[static_cast<std::size_t>(i)] = it->rank;
            }
        }
    }
    // The input row of every molecule is not read by phase 2: the .seg is
    // written in the store's row order and nothing maps back to the input.
    std::vector<std::int64_t>().swap(in.data.input_row);

    // The fitted confidence and the section's final MRF labels, both in the
    // store's row order. A section without molecule clustering has no .labels.
    in.data.confidence =
        read_pod_file<double>(chunk_confidence_path(dir, chunk.id), ScratchKind::ChunkConfidence,
                              n, "confidence");
    in.has_labels = has_file(chunk_labels_path(dir, chunk.id));
    if (in.has_labels) {
        const std::vector<std::int32_t> labels = read_pod_file<std::int32_t>(
            chunk_labels_path(dir, chunk.id), ScratchKind::ChunkLabels, n, "cluster labels");
        in.data.cluster.assign(labels.begin(), labels.end());
    }

    // The chunk's processing order, the order phase 1 used: the .nbr graph and
    // the .seg's per-molecule arrays are indexed in it, and a one-chunk
    // section's segmentation sees its molecules in it. The core flags of the .nbr
    // are already in it.
    in.order = spatial_molecule_order<IdxT>(in.data);
    if (!in.order.empty()) permute_molecules(in.data, in.order);
    if (!centre_rank.empty()) {
        std::vector<std::pair<std::int64_t, IdxT>> ranked;
        for (std::int64_t k = 0; k < n; ++k) {
            const std::size_t row = in.order.empty() ? static_cast<std::size_t>(k)
                : static_cast<std::size_t>(in.order[static_cast<std::size_t>(k)]);
            if (centre_rank[row] >= 0) ranked.emplace_back(centre_rank[row], static_cast<IdxT>(k));
        }
        std::sort(ranked.begin(), ranked.end());
        in.centre_ids.reserve(ranked.size());
        for (const auto& [rank, k] : ranked) in.centre_ids.push_back(k);
    }

    // The graph: the unfiltered phase-1 edges, filtered and weighted with the
    // section's thresholds in the chunk's normalised units (ratio 1 for a section
    // that fits one chunk, so that case is the one-chunk section's graph bitwise).
    AdjacencyResult<IdxT> edges;
    edges.edge_src = std::move(edge_file.src);
    edges.edge_dst = std::move(edge_file.dst);
    edges.edge_dists = std::move(edge_file.lengths);
    edges.normalization_factor = edge_file.normalization_factor;
    filter_long_edges(edges, /*n_mads=*/2.0, &graph_params, edges.normalization_factor, nullptr);
    in.graph = build_molecule_graph_compact_from_edges<IdxT>(edges, n, &graph_params, nullptr);
    return in;
}

/// The genes the NCV steps read: the chunk's own, or under a view its NCV ids
/// (built in `storage`; hidden molecules are one more gene).
const std::vector<int>& ncv_genes_of(const std::vector<int>& genes, const GeneView& view,
                                     const NcvGeneCategories& categories,
                                     std::vector<int>& storage) {
    if (!view.active()) return genes;
    storage = genes;
    to_ncv_gene_ids(storage, view, categories);
    return storage;
}

/// Step 2 (fast colours): average the gene coordinates over the chunk's graph
/// with the section's calibrated number of rounds and write the core rows to
/// `chunk-<id>.ncvavg` in the store's row order.
template <class IdxT>
void average_fast_colours(const std::string& dir, const ChunkStoreChunk& chunk,
                          const NcvColorModel& model, const ChunkInputs<IdxT>& in,
                          const std::vector<int>& ncv_genes, bool log,
                          bool one_chunk_log, ChunkSegResult* result) {
    const auto t0 = clock_type::now();
    const std::int64_t n = in.n();
    if (one_chunk_log) {
        spdlog::info("NCV colours (fast): averaging the gene coordinates over the molecule "
                     "graph...");
    }
    FastNcvGeneCoordinates gene_coords;
    gene_coords.coords = model.fast_gene_coords;
    gene_coords.fallback = model.fast_gene_fallback;
    gene_coords.used = model.fast_gene_used;
    gene_coords.n_used = model.fast_gene_used_count;
    gene_coords.pca = model.fast_gene_pca;
    FastNcvAverageStats average_stats;
    const Eigen::MatrixXf averaged = average_gene_coordinates(
        in.graph, ncv_genes, gene_coords, model.fast_rounds, &average_stats);
    // The core rows in the store's row order: `core` is in the processing
    // order and order[j] is the store row of processing row j.
    Eigen::MatrixXf core_averaged(3, result->core_rows);
    {
        std::vector<IdxT> processing_of(static_cast<std::size_t>(n));
        for (std::int64_t j = 0; j < n; ++j) {
            processing_of[static_cast<std::size_t>(in.order.empty() ? j : in.order[j])] =
                static_cast<IdxT>(j);
        }
        Eigen::Index col = 0;
        for (std::int64_t row = 0; row < n; ++row) {
            const std::int64_t i = processing_of[static_cast<std::size_t>(row)];
            if (in.core[static_cast<std::size_t>(i)]) {
                core_averaged.col(col++) = averaged.col(static_cast<Eigen::Index>(i));
            }
        }
    }
    write_chunk_ncv_average(dir, chunk.id, core_averaged);
    result->ncv_average_seconds = seconds_since(t0);
    if (log) {
        spdlog::info("Chunk {}: averaged the gene coordinates over {} rows with T={} in {:.1f} s "
                     "(the averaging keeps {:.1f}% of the variance).", chunk.id, n,
                     model.fast_rounds, result->ncv_average_seconds, 100.0 * average_stats.kept());
    }
    if (one_chunk_log) {
        const auto ratio = [&](int axis) {
            return std::sqrt(average_stats.end_var(axis) /
                             std::max(average_stats.start_var(axis), 1e-300));
        };
        spdlog::info("NCV colours (fast): the averaging keeps {:.1f}% of the gene-coordinate "
                     "variance (sd ratio per axis {:.2f} / {:.2f} / {:.2f}).",
                     100.0 * average_stats.kept(), ratio(0), ratio(1), ratio(2));
    }
}

/// Step 2 (full colours): project the section's fixed model on the chunk's core
/// molecules, a block of molecules at a time. With `plot`, also accumulate and
/// write the per-gene sums of the report's whole-section manifold.
template <class IdxT>
std::vector<NcvHex> project_full_ncv(const std::string& dir, const ChunkStoreChunk& chunk,
                                     const NcvColorModel& model, const ChunkInputs<IdxT>& in,
                                     const std::vector<int>& ncv_genes, int n_ncv_genes,
                                     bool plot, double* seconds) {
    const auto t0 = clock_type::now();
    const std::int64_t n = in.n();
    std::vector<std::int64_t> core_ids;
    core_ids.reserve(static_cast<std::size_t>(std::count_if(
        in.core.begin(), in.core.end(), [](std::uint8_t c) { return c != 0; })));
    for (std::int64_t i = 0; i < n; ++i) {
        if (in.core[static_cast<std::size_t>(i)]) core_ids.push_back(i);
    }
    NcvHex halo_color{};
    std::memcpy(halo_color.data(), "#808080", halo_color.size());
    std::vector<NcvHex> colors(static_cast<std::size_t>(n), halo_color);
    const Eigen::MatrixXd pos = in.data.position_matrix();
    const int n_genes = static_cast<int>(in.data.gene_names.size());
    Eigen::MatrixXd gene_sums;
    std::vector<std::int64_t> gene_molecules;
    if (plot) {
        gene_sums = Eigen::MatrixXd::Zero(model.n_components, n_genes);
        gene_molecules.assign(static_cast<std::size_t>(n_genes), 0);
    }
    project_ncv_colors_streaming<IdxT>(
        model, pos, ncv_genes, n_ncv_genes, &core_ids,
        [&](std::int64_t first, const std::vector<std::uint32_t>& block) {
            for (std::size_t j = 0; j < block.size(); ++j) {
                const std::int64_t row = core_ids[static_cast<std::size_t>(first) + j];
                NcvHex& hex = colors[static_cast<std::size_t>(row)];
                const std::string text = hex_color(block[j]);
                hex.fill('\0');
                std::memcpy(hex.data(), text.data(), std::min(text.size(), hex.size()));
            }
        },
        plot ? NcvVectorSink([&](std::int64_t, const std::vector<std::int64_t>& ids,
                                 const Eigen::MatrixXf& vecs) {
                   for (std::size_t j = 0; j < ids.size(); ++j) {
                       const std::int64_t row = ids[j];
                       const int g = in.data.gene[static_cast<std::size_t>(row)] - 1;
                       if (g < 0 || g >= n_genes) continue;
                       gene_sums.col(g) += vecs.col(static_cast<Eigen::Index>(j)).cast<double>();
                       ++gene_molecules[static_cast<std::size_t>(g)];
                   }
               })
             : NcvVectorSink());
    if (plot) {
        write_chunk_ncv_gene_sums(chunk_ncv_gene_sums_path(dir, chunk.id), gene_sums,
                                  gene_molecules);
    }
    *seconds = seconds_since(t0);
    return colors;
}

/// Step 4: the `.seg` file: the cell table and one record per row. The cell
/// centroid is summed in the same per-cell order as the one-chunk section's cell
/// stats, so the stitch's home decisions are the one-chunk section's.
template <class IdxT>
void write_chunk_seg(const std::string& dir, const ChunkStoreChunk& chunk,
                     const ChunkInputs<IdxT>& in,
                     const SegmentationResult& seg, const std::vector<NcvHex>& ncv_colors,
                     std::uint64_t fingerprint, ChunkSegResult* result) {
    const std::int64_t n = in.n();
    const bool has_lifespan = !seg.cell_lifespan.empty();
    const bool has_ac = !seg.assignment_confidence.empty();
    const bool has_cell_cluster = !seg.cluster_per_cell.empty();
    std::vector<ChunkSegCell> cells(static_cast<std::size_t>(seg.n_cells));
    std::vector<double> sum_x(cells.size(), 0.0);
    std::vector<double> sum_y(cells.size(), 0.0);
    for (std::int64_t i = 0; i < n; ++i) {
        const int cell = seg.assignment[static_cast<std::size_t>(i)];
        if (cell < 1 || cell > seg.n_cells) continue;
        const std::size_t k = static_cast<std::size_t>(cell - 1);
        sum_x[k] += in.data.x[static_cast<std::size_t>(i)];
        sum_y[k] += in.data.y[static_cast<std::size_t>(i)];
        ++cells[k].n_transcripts;
    }
    for (std::size_t k = 0; k < cells.size(); ++k) {
        // A cell without molecules has the zero centroid, as its cell-stats row
        // had.
        const double denom = cells[k].n_transcripts > 0
            ? static_cast<double>(cells[k].n_transcripts) : 1.0;
        cells[k].x = sum_x[k] / denom;
        cells[k].y = sum_y[k] / denom;
        // kNoClusterVote (every molecule of the cell has a missing gene) is
        // reported as 0, no cluster.
        const int cell_cluster = has_cell_cluster ? seg.cluster_per_cell[k] : 0;
        cells[k].cluster = cell_cluster == kNoClusterVote ? 0 : cell_cluster;
        cells[k].lifespan = has_lifespan ? seg.cell_lifespan[k] : 0;
    }

    ChunkSegMeta meta;
    meta.chunk_id = chunk.id;
    meta.section = chunk.section;
    meta.local_id = chunk.local_id;
    meta.fingerprint = fingerprint;
    meta.n_rows = n;
    meta.n_cells = seg.n_cells;
    meta.n_genes = in.data.n_genes();
    meta.n_expected = seg.expected_counts ? count_matrix_nnz(*seg.expected_counts) : 0;
    meta.n_core = result->core_rows;
    meta.flags = (in.has_labels ? kSegHasCluster : 0) |
                 (seg.expected_counts ? kSegHasExpectedCounts : 0) |
                 (has_lifespan ? kSegHasLifespan : 0) |
                 (has_ac ? kSegHasAssignmentConfidence : 0) |
                 (!ncv_colors.empty() ? kSegHasNcv : 0) |
                 (has_cell_cluster ? kSegHasCellCluster : 0);
    ScratchWriter writer(chunk_seg_path(dir, chunk.id), std::size_t{1} << 20);
    writer.header(ScratchKind::ChunkSeg, meta);
    writer.set_expected_bytes(seg_file_bytes(meta));
    for (std::int64_t i = 0; i < n; ++i) {
        ChunkSegMolecule mol;
        mol.local_cell = seg.assignment[static_cast<std::size_t>(i)];
        mol.cluster = in.has_labels ? in.data.cluster[static_cast<std::size_t>(i)] : 0;
        mol.assignment_confidence =
            has_ac ? seg.assignment_confidence[static_cast<std::size_t>(i)] : 0.0;
        mol.confidence = in.data.confidence[static_cast<std::size_t>(i)];
        mol.core = in.core[static_cast<std::size_t>(i)] ? 1 : 0;
        if (!ncv_colors.empty()) mol.ncv_color = ncv_colors[static_cast<std::size_t>(i)];
        writer.put(mol);
    }
    writer.write(cells.data(), cells.size() * sizeof(ChunkSegCell));
    if (seg.expected_counts) {
        std::visit([&](const auto& matrix) {
            using M = std::decay_t<decltype(matrix)>;
            for (std::int64_t row = 0; row < matrix.rows(); ++row) {
                for (typename M::InnerIterator it(matrix, row); it; ++it) {
                    const ChunkSegExpected entry{static_cast<std::int32_t>(row + 1),
                                                 static_cast<std::int32_t>(it.col()),
                                                 static_cast<float>(it.value())};
                    writer.put(entry);
                }
            }
        }, *seg.expected_counts);
    }
    writer.commit();
    result->n_expected = meta.n_expected;
    result->seg_bytes = seg_file_bytes(meta);
}

template <int N, class IdxT>
ChunkSegResult segment_one(const std::string& dir, const ChunkStore& store,
                           const ChunkStoreChunk& chunk, const ChunkParamsInput& params,
                           const std::vector<SectionCentre>& centres,
                           const ChunkSegOptions& options,
                           bool one_chunk_log, std::uint64_t fingerprint) {
    ChunkSegResult result;
    result.chunk_id = chunk.id;
    result.section = chunk.section;
    result.local_id = chunk.local_id;
    result.fingerprint = fingerprint;

    // A new segmentation invalidates the chunk's report summary and trace
    // (before the trace of this run is written).
    std::error_code stale;
    fs::remove(chunk_report_summary_path(dir, chunk.id), stale);
    fs::remove(chunk_convergence_path(dir, chunk.id), stale);
    fs::remove(chunk_ncv_gene_sums_path(dir, chunk.id), stale);

    // The previous chunk's pages belong to the allocator, not to this chunk:
    // hand them back before the next one allocates (a chunk is the peak).
    release_free_heap();
    const auto t_start = clock_type::now();
    std::optional<MemoryStage> stage;
    stage.emplace("segmentation", chunk.section, chunk.id,
                  chunk.core_rows + chunk.halo_rows);
    const auto t_load = clock_type::now();
    ChunkInputs<IdxT> in =
        load_chunk_inputs<IdxT>(dir, store, chunk, centres, *params.params.graph, &result);
    const std::int64_t n = in.n();
    result.load_seconds = seconds_since(t_load);
    release_free_heap();

    const auto t_seg = clock_type::now();
    const bool has_ncv_model = options.ncv && params.params.ncv && params.params.ncv->usable();
    const GeneView& view = params.params.view;
    const NcvGeneCategories ncv_categories =
        ncv_gene_categories(view, params.params.gene_counts);
    if (has_ncv_model && params.params.ncv->fast) {
        stage.emplace("ncv average", chunk.section, chunk.id, n);
        std::vector<int> storage;
        average_fast_colours(dir, chunk, *params.params.ncv, in,
                             ncv_genes_of(in.data.gene, view, ncv_categories, storage),
                             options.log, one_chunk_log, &result);
        release_free_heap();
    }

    // The segmentation stage, exactly the calls of a one-chunk section after its
    // graph stage; the parameters the section fitted replace the estimates. The
    // chunk's random stream starts where a separate run's does, so a .seg does
    // not depend on the chunks before it: reset it after the state is built
    // and consume the duplicate-point jitter draws a one-chunk section's
    // confidence stage made before its loop.
    BmmStageParams stage_params;
    // The chunk's initial cells: the section's centres among its rows, one cell
    // for a chunk without any, or the section's own count for a section that
    // selected no centres (one chunk).
    stage_params.n_cells = in.centre_ids.empty() ? params.n_cells
                                                 : static_cast<int>(in.centre_ids.size());
    stage_params.scale = params.scale;
    stage_params.scale_std = params.scale_std;
    stage_params.prior_confidence = options.prior_confidence;
    stage_params.min_molecules_per_cell = options.min_molecules_per_cell;
    stage_params.iters = options.iters;
    stage_params.iters_auto = options.iters_auto;
    stage_params.expected_counts = options.expected_counts;
    stage_params.verbose = options.verbose;
    // A one-chunk section logs its own stage lines; a cut section logs the
    // runner's per-chunk lines instead.
    stage_params.log = one_chunk_log;
    stage_params.after_iteration = []() { run_control::throw_if_stopped(); };
    // Under a gene view the BMM counts the model's labels; the chunk keeps its
    // own genes for the expected counts and the NCV steps.
    if (view.active()) {
        in.data.model_gene = view.apply(in.data.gene);
        in.data.model_gene_names = view.model_genes;
    }
    SegmentationResult seg = run_bmm_stage<N, IdxT>(
        in.data, std::move(in.graph), stage_params,
        in.centre_ids.empty() ? nullptr : &in.centre_ids, in.data.cluster);
    result.n_cells = seg.n_cells;
    if (seg.n_cells <= 0) {
        throw InputValidationError(
            "segmentation finished with 0 cells. This usually means --scale does not match the "
            "coordinate units (for example a scale in pixels for coordinates in um, or the "
            "reverse). Check --scale and the input units, or provide a valid prior segmentation. "
            "Stopping before writing the segmentation outputs.");
    }
    // The per-chunk convergence trace of the HTML report (the report sums the
    // chunks' traces; a one-chunk section gets the one-chunk section's trace exactly).
    try {
        ChunkReportTrace trace;
        trace.n_components = seg.n_components_trace;
        trace.stability = seg.stability;
        write_chunk_convergence(chunk_convergence_path(dir, chunk.id), trace);
    } catch (const std::exception& e) {
        spdlog::warn("Chunk {}: cannot write the report convergence trace: {}", chunk.id, e.what());
    }

    // The shared NCV colour of the section, projected for this chunk's core
    // molecules with the section's fixed model (`--ncv-method full`). It runs
    // after the loop, as in a one-chunk section (the loop owns the position matrix
    // and hands it back); the fast colours averaged the gene coordinates
    // before the loop and take the section-wide Lab map later.
    std::vector<NcvHex> ncv_colors;
    if (has_ncv_model && !params.params.ncv->fast) {
        stage.emplace("ncv projection", chunk.section, chunk.id, n);
        std::vector<int> storage;
        ncv_colors = project_full_ncv(
            dir, chunk, *params.params.ncv, in,
            ncv_genes_of(in.data.gene, view, ncv_categories, storage),
            view.active() ? ncv_categories.n_categories : in.data.n_genes(), options.plot,
            &result.ncv_seconds);
    }
    std::vector<int>().swap(in.data.gene);
    result.segmentation_seconds =
        seconds_since(t_seg) - result.ncv_seconds - result.ncv_average_seconds;

    // Back to the store's row order: the .seg is written in it and the
    // colours are the rows' (a one-chunk section restores the input order before its
    // outputs too).
    if (!in.order.empty()) {
        restore_segmentation_order(in.data, seg, in.order);
        permute_to_input_order(in.core, in.order);
        permute_to_input_order(ncv_colors, in.order);
    }
    if (one_chunk_log) spdlog::info("Restored the input row order for the outputs.");

    stage.emplace("seg write", chunk.section, chunk.id, n);
    const auto t_write = clock_type::now();
    write_chunk_seg(dir, chunk, in, seg, ncv_colors, fingerprint, &result);
    result.write_seconds = seconds_since(t_write);
    result.seconds = seconds_since(t_start);
    return result;
}

}  // namespace

// ============================================================================
// The fast colours of a chunk's .seg
// ============================================================================

std::int64_t patch_chunk_seg_ncv_colors(const std::string& dir, int chunk_id,
                                        const FastNcvColorMap& map) {
    const std::string path = chunk_seg_path(dir, chunk_id);
    std::fstream io(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!io) {
        throw std::runtime_error("chunk runner: cannot open '" + path + "' for the NCV colours");
    }
    const ChunkSegMeta header = read_seg_header(io, path);
    Eigen::MatrixXf averaged = read_chunk_ncv_average(dir, chunk_id, header.n_core);

    // The colour bytes of the molecule records are overwritten in place, one
    // block of records at a time: the core rows of a block are mapped to Lab
    // and written as hex, the halo rows take the placeholder. The header's
    // kSegHasNcv is written last, so an interrupted patch leaves a .seg
    // without it, which the colour stage patches again.
    std::array<char, 7> halo{};
    std::memcpy(halo.data(), "#808080", halo.size());
    constexpr std::int64_t kBlock = 1 << 15;
    std::vector<char> block(static_cast<std::size_t>(kBlock) * kSegMoleculeBytes);
    std::int64_t core_seen = 0;
    for (std::int64_t rows = 0; rows < header.n_rows;) {
        const std::int64_t n = std::min(kBlock, header.n_rows - rows);
        const std::streamoff offset = kSegHeaderBytes + rows * kSegMoleculeBytes;
        io.clear();
        io.seekg(offset);
        io.read(block.data(), static_cast<std::streamsize>(n * kSegMoleculeBytes));
        if (!io) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
        std::int64_t n_core_block = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            if (block[static_cast<std::size_t>(i * kSegMoleculeBytes) + kSegCoreOffset] != 0) {
                ++n_core_block;
            }
        }
        if (core_seen + n_core_block > averaged.cols()) {
            throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk_id) +
                                     " has more core rows than averaged coordinates");
        }
        const std::vector<std::string> colors = embedding_to_hex(apply_fast_ncv_color_map(
            averaged.middleCols(static_cast<Eigen::Index>(core_seen),
                                static_cast<Eigen::Index>(n_core_block)),
            map));
        core_seen += n_core_block;
        Eigen::Index next = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            char* rec = block.data() + i * kSegMoleculeBytes;
            std::memcpy(rec + kSegColorOffset,
                        rec[kSegCoreOffset] == 0 ? halo.data()
                                                 : colors[static_cast<std::size_t>(next++)].data(),
                        halo.size());
        }
        io.clear();
        io.seekp(offset);
        io.write(block.data(), static_cast<std::streamsize>(n * kSegMoleculeBytes));
        rows += n;
    }
    if (core_seen != header.n_core) {
        throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk_id) + " has " +
                                 std::to_string(core_seen) + " core rows in its .seg and " +
                                 std::to_string(header.n_core) + " in its header");
    }
    io.clear();
    io.seekp(kSegFlagsOffset);
    const std::int64_t flags = header.flags | kSegHasNcv;
    io.write(reinterpret_cast<const char*>(&flags), sizeof(flags));
    io.flush();
    if (!io) throw std::runtime_error("chunk runner: cannot write the NCV colours to '" + path + "'");
    return core_seen;
}

// ============================================================================
// Public entry points
// ============================================================================

std::string chunk_seg_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkSeg, chunk_id);
}

ChunkSegMeta read_chunk_seg_meta(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    return read_seg_header(in, path);
}

void read_chunk_seg_cells(const std::string& path, ChunkSegMeta* meta,
                          std::vector<ChunkSegCell>* cells) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    const ChunkSegMeta h = read_seg_header(in, path);
    if (meta) *meta = h;
    if (cells) read_records(in, path, seg_cell_offset(h), h.n_cells, cells);
}

void read_chunk_seg_expected(const std::string& path, ChunkSegMeta* meta,
                             std::vector<ChunkSegExpected>* expected) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    const ChunkSegMeta h = read_seg_header(in, path);
    if (meta) *meta = h;
    if (!expected) return;
    read_records(in, path, seg_expected_offset(h), h.n_expected, expected);
    check_expected_entries(path, h, *expected);
}

ChunkSegMoleculeStream::ChunkSegMoleculeStream(const std::string& path,
                                               std::int64_t block_records)
    : path_(path), block_records_(std::max<std::int64_t>(1, block_records)) {
    file_.open(path, std::ios::binary);
    if (!file_) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    meta_ = read_seg_header(file_, path);
    molecule_offset_ = kSegHeaderBytes;
    rows_total_ = meta_.n_rows;
    block_.resize(static_cast<std::size_t>(block_records_ * kSegMoleculeBytes));
    file_.clear();
    file_.seekg(molecule_offset_);
    if (!file_) throw std::runtime_error("chunk runner: cannot seek into '" + path + "'");
}

bool ChunkSegMoleculeStream::next() {
    if (block_pos_ >= block_rows_) {
        block_rows_ = 0;
        block_pos_ = 0;
        if (loaded_ < rows_total_) {
            const std::int64_t want = std::min(block_records_, rows_total_ - loaded_);
            file_.read(block_.data(), static_cast<std::streamsize>(want * kSegMoleculeBytes));
            if (!file_ || file_.gcount() != want * kSegMoleculeBytes) {
                throw std::runtime_error("chunk runner: '" + path_ + "' is truncated");
            }
            block_rows_ = want;
            loaded_ += want;
        }
        if (block_rows_ == 0) return false;
    }
    const char* rec = block_.data() + block_pos_ * kSegMoleculeBytes;
    ++block_pos_;
    std::memcpy(&row_, rec, sizeof(row_));
    return true;
}

ChunkSegFile read_chunk_seg(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    ChunkSegFile out;
    static_cast<ChunkSegMeta&>(out) = read_seg_header(in, path);
    read_records(in, path, kSegHeaderBytes, out.n_rows, &out.molecules);
    read_records(in, path, seg_cell_offset(out), out.n_cells, &out.cells);
    read_records(in, path, seg_expected_offset(out), out.n_expected, &out.expected);
    check_expected_entries(path, out, out.expected);
    return out;
}

/// A skipped section (no molecule reaches confidence 0.25): write the chunk's
/// `.seg` with every row marked noise and no cells, without loading the graph
/// or running the segmentation loop.
void write_noise_chunk_seg(const std::string& dir, const ChunkStore& store,
                           const ChunkStoreChunk& chunk, int n_genes,
                           const ChunkSegOptions& options, std::uint64_t fingerprint,
                           ChunkSegResult* result) {
    const std::int64_t n = chunk.core_rows + chunk.halo_rows;
    const std::vector<double> confidence = read_chunk_confidence(dir, chunk.id, n);
    ChunkSegMeta meta;
    meta.chunk_id = chunk.id;
    meta.section = chunk.section;
    meta.local_id = chunk.local_id;
    meta.fingerprint = fingerprint;
    meta.n_rows = n;
    meta.n_cells = 0;
    meta.n_genes = n_genes;
    meta.n_expected = 0;
    meta.n_core = chunk.core_rows;
    meta.flags = options.expected_counts ? kSegHasExpectedCounts : 0;
    ScratchWriter writer(chunk_seg_path(dir, chunk.id), std::size_t{1} << 16);
    writer.header(ScratchKind::ChunkSeg, meta);
    writer.set_expected_bytes(seg_file_bytes(meta));
    ChunkRowStream rows(store, chunk.id);
    std::int64_t i = 0;
    while (rows.next()) {
        ChunkSegMolecule mol;
        mol.local_cell = 0;
        mol.cluster = 0;
        mol.confidence = confidence[static_cast<std::size_t>(i)];
        mol.core = rows.row().core ? 1 : 0;
        writer.put(mol);
        ++i;
    }
    if (i != n) {
        throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk.id) +
                                 " has " + std::to_string(i) + " rows, expected " +
                                 std::to_string(n));
    }
    writer.commit();
    result->chunk_id = chunk.id;
    result->section = chunk.section;
    result->local_id = chunk.local_id;
    result->fingerprint = fingerprint;
    result->rows = n;
    result->core_rows = chunk.core_rows;
    result->n_cells = 0;
    result->n_expected = 0;
    result->seg_bytes = seg_file_bytes(meta);
}

std::vector<ChunkSegResult> segment_chunks(const std::string& dir,
                                           const ChunkSegOptions& options) {
    ChunkStore store(dir);
    const ChunkStoreMeta& meta = store.meta();
    const std::map<int, ChunkFitsFields> chunk_fits_fields = read_chunk_fits_fields(dir);
    SectionInputs section;
    // The chunks this call segments (one section) and their local numbering: the
    // finalisation numbers a section's chunks the same way.
    std::size_t n_section_chunks = 0;
    for (const auto& c : meta.chunks) {
        if (options.section == 0 || c.section == options.section) ++n_section_chunks;
    }
    if (n_section_chunks == 0) {
        throw std::runtime_error("chunk runner: the store '" + dir + "' has no chunk of" +
                                 (options.section > 0
                                      ? " section " + std::to_string(options.section)
                                      : std::string(" any section")));
    }
    if (options.ncv) {
        spdlog::info("Neighborhood composition colors (NCV): the chunks share the section's colour "
                     "model (fast: the averaging over each chunk's graph; full: the projection of "
                     "its core molecules).");
    }
    if (options.section > 0) {
        spdlog::info("Segmenting the {} chunk(s) of section {} in the store '{}', one at a time.",
                     n_section_chunks, options.section, dir);
    } else {
        spdlog::info("Segmenting {} chunk(s) of {} section(s) in the store '{}', one at a time.",
                     n_section_chunks, meta.sections.size(), dir);
    }

    // A signal between two chunks stops the run at the next chunk boundary. The
    // chunk loop is never entered inside a deferrable stage, so the flag is
    // false again on the way out, whether the loop returns or throws.
    struct DeferrableScope {
        DeferrableScope() { run_control::set_deferrable(true); }
        ~DeferrableScope() { run_control::set_deferrable(false); }
    } deferrable_scope;
    std::vector<ChunkSegResult> results;
    results.reserve(meta.chunks.size());
    bool warned_no_ncv = false;
    for (std::size_t ci = 0; ci < meta.chunks.size(); ++ci) {
        const ChunkStoreChunk& chunk = meta.chunks[ci];
        if (options.section > 0 && chunk.section != options.section) continue;
        run_control::throw_if_stopped();
        // The section's own files are read and digested once per section, not
        // once per chunk (the set-up used to grow with the section's size).
        const auto fields = chunk_fits_fields.find(chunk.id);
        if (fields == chunk_fits_fields.end()) {
            throw std::runtime_error("chunk runner: fits.json has no n_cells_init for "
                                     "chunk " + std::to_string(chunk.id));
        }
        if (!section.loaded(chunk.section)) {
            section.load(dir, meta, chunk.section, fields->second.n_cells_init, options);
        }
        const ChunkParamsInput& params = section.chunk_params();
        if (options.ncv && (!params.params.ncv || !params.params.ncv->usable()) &&
            !warned_no_ncv) {
            spdlog::warn(
                "Chunk NCV: the parameters of section {} carry no usable NCV colour model "
                "(were the fits run with --ncv-method no?); the .seg files get no "
                "ncv_color.", chunk.section);
            warned_no_ncv = true;
        }
        const std::uint64_t fingerprint = chunk_seg_fingerprint(
            dir, meta, chunk, params, options, section.digest(), fields->second);
        const bool has_labels = has_file(chunk_labels_path(dir, chunk.id));

        run_control::set_stage("segmenting chunk " + std::to_string(chunk.local_id) + "/" +
                               std::to_string(n_section_chunks));

        if (options.resume) {
            // A finished .seg is kept when it is this chunk's and was
            // written with this run's parameters. A file that is not this
            // chunk's (a stale or foreign file) is segmented again with a
            // warning; a fingerprint mismatch is the one error, because
            // segmenting on other fits is not what the user asked for.
            std::optional<ChunkSegMeta> seg;
            std::error_code ec;
            if (fs::is_regular_file(chunk_seg_path(dir, chunk.id), ec)) {
                try {
                    seg = read_chunk_seg_meta(chunk_seg_path(dir, chunk.id));
                } catch (const std::exception& e) {
                    spdlog::warn("Chunk {}/{}: the finished file cannot be kept ({}); "
                                 "segmenting the chunk again.",
                                 chunk.local_id, n_section_chunks, e.what());
                }
            }
            if (seg && (seg->chunk_id != chunk.id ||
                        seg->n_rows != chunk.core_rows + chunk.halo_rows)) {
                spdlog::warn("Chunk {}/{}: the finished file belongs to another chunk; "
                             "segmenting the chunk again.", chunk.local_id, n_section_chunks);
                seg.reset();
            }
            if (seg) {
                if (seg->fingerprint != fingerprint) {
                    throw std::runtime_error(
                        "chunk runner: '" + chunk_seg_path(dir, chunk.id) +
                        "' was written with other parameters or another store; run "
                        "without --resume to segment the chunks again");
                }
                ChunkSegResult skipped;
                skipped.chunk_id = chunk.id;
                skipped.section = chunk.section;
                skipped.local_id = chunk.local_id;
                skipped.rows = seg->n_rows;
                skipped.core_rows = seg->n_core;
                skipped.n_cells = seg->n_cells;
                skipped.n_expected = seg->n_expected;
                skipped.skipped = true;
                skipped.seg_bytes = seg_file_bytes(*seg);
                skipped.fingerprint = fingerprint;
                spdlog::info("Chunk {}/{}: finished by an earlier run ({} cells), kept.",
                             chunk.local_id, n_section_chunks, seg->n_cells);
                results.push_back(skipped);
                continue;
            }
        }

        if (fields->second.skipped) {
            ChunkSegResult result;
            const auto t0 = clock_type::now();
            int n_genes = 0;
            for (const auto& s : meta.sections) {
                if (s.id == chunk.section) n_genes = static_cast<int>(s.gene_names.size());
            }
            write_noise_chunk_seg(dir, store, chunk, n_genes, options, fingerprint, &result);
            result.seconds = seconds_since(t0);
            result.write_seconds = result.seconds;
            if (options.log) {
                spdlog::info("Chunk {}/{} (section {}): skipped (no confident molecules), {} "
                             "rows written as noise.", chunk.local_id, n_section_chunks,
                             chunk.section, static_cast<std::int64_t>(result.rows));
            }
            results.push_back(result);
            continue;
        }
        if (options.log) {
            spdlog::info("Chunk {}/{} (section {}, {} rows: {} core + {} halo): segmenting with "
                         "the section's parameters ({} initial cells, {}).",
                         chunk.local_id, n_section_chunks, chunk.section,
                         static_cast<std::int64_t>(chunk.core_rows + chunk.halo_rows),
                         chunk.core_rows, chunk.halo_rows, params.n_cells,
                         has_labels ? "MRF cluster labels" : "no molecule clustering");
        }
        const bool one_chunk_log = options.log && n_section_chunks == 1;
        const ChunkSegResult result =
            with_molecule_index(chunk.core_rows + chunk.halo_rows, [&](auto tag) {
                using IdxT = typename decltype(tag)::type;
                return section.is_3d()
                    ? segment_one<3, IdxT>(dir, store, chunk, params, section.section_centres(),
                                           options, one_chunk_log, fingerprint)
                    : segment_one<2, IdxT>(dir, store, chunk, params, section.section_centres(),
                                           options, one_chunk_log, fingerprint);
            });
        if (options.log) {
            const std::int64_t peak = process_peak_rss_bytes();
            spdlog::info("Chunk {}/{}: {} cells, {} expected-count entries; {:.1f} s "
                         "(load {:.1f}, NCV {:.1f}, averaging {:.1f}, segment {:.1f}, "
                         "write {:.1f}); .seg {}{}.",
                         chunk.local_id, n_section_chunks, result.n_cells, result.n_expected,
                         result.seconds, result.load_seconds, result.ncv_seconds,
                         result.ncv_average_seconds, result.segmentation_seconds,
                         result.write_seconds,
                         format_bytes(static_cast<double>(result.seg_bytes)),
                         peak > 0 ? ", process peak RSS " +
                             format_bytes(static_cast<double>(peak)) : "");
        }
        results.push_back(result);
        release_free_heap();
        run_control::test_interrupt_point("chunk:" + std::to_string(chunk.id));
    }
    // A signal that arrived during the last chunk (after its BMM loop) is not lost.
    run_control::throw_if_stopped();
    return results;
}

}  // namespace baysor
