// Phase 2 of a chunked piece: the segmentation of one chunk with the piece's
// fitted parameters, and the per-chunk result file (see chunk_runner.h).

#include "baysor/data_loading/chunk_runner.h"

#include "baysor/data_loading/chunk_fits.h"
#include "baysor/data_loading/chunk_ncv.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/bmm_algorithm/segmentation_stage.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/global_params.h"
#include "baysor/processing/models/cell_stats.h"
#include "baysor/reporting/chunk_report.h"
#include "baysor/reporting/color_utils.h"
#include "baysor/utils/checkpoint_io.h"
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

constexpr char kSegMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'S', 'E', 'G', '\0', '\0', '\0'};
constexpr std::int64_t kSegHeaderBytes = sizeof(ChunkSegMeta);
constexpr std::int64_t kSegMoleculeBytes = sizeof(ChunkSegMolecule);
constexpr std::int64_t kSegCellBytes = sizeof(ChunkSegCell);
constexpr std::int64_t kSegExpectedBytes = sizeof(ChunkSegExpected);
constexpr std::int64_t kSegFlagsOffset = offsetof(ChunkSegMeta, flags);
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

/// A buffered binary writer of a `.seg` file: the header first, then the
/// sections; finish() checks the written size against the header and renames
/// the temporary file to the final name, so a truncated file never appears
/// under a final name.
class SegWriter {
public:
    SegWriter(std::string tmp_path, std::string path, ChunkSegMeta header)
        : tmp_path_(std::move(tmp_path)), path_(std::move(path)) {
        std::memcpy(header.magic, kSegMagic, sizeof(kSegMagic));
        header_ = header;
        out_.open(tmp_path_, std::ios::binary | std::ios::trunc);
        if (!out_) fail();
        buffer_.reserve(kBufferBytes);
        write(&header_, sizeof(header_));
    }

    void write(const void* data, std::size_t n) {
        if (n == 0) return;
        if (buffer_.size() + n > buffer_.capacity()) flush();
        if (n > buffer_.capacity()) {
            out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
            if (!out_) fail();
        } else {
            const char* p = static_cast<const char*>(data);
            buffer_.insert(buffer_.end(), p, p + n);
        }
        offset_ += static_cast<std::int64_t>(n);
    }

    template <class T>
    void pod(const T& v) {
        write(&v, sizeof(v));
    }

    void finish() {
        flush();
        out_.flush();
        if (!out_) fail();
        out_.close();
        if (!out_) fail();
        const std::int64_t want = seg_file_bytes(header_);
        if (offset_ != want) {
            throw std::runtime_error("chunk runner: the .seg sections of '" + tmp_path_ + "' take " +
                                     std::to_string(offset_) + " bytes, the header says " +
                                     std::to_string(want));
        }
        std::error_code ec;
        fs::rename(tmp_path_, path_, ec);
        if (ec) {
            fs::remove(tmp_path_, ec);
            throw std::runtime_error("chunk runner: cannot rename '" + tmp_path_ + "' to '" + path_ +
                                     "': " + ec.message());
        }
    }

private:
    static constexpr std::size_t kBufferBytes = 1 << 20;

    void flush() {
        if (buffer_.empty()) return;
        out_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
        buffer_.clear();
        if (!out_) fail();
    }

    [[noreturn]] void fail() const {
        throw std::runtime_error("chunk runner: cannot write '" + tmp_path_ + "'");
    }

    std::string tmp_path_;
    std::string path_;
    ChunkSegMeta header_;
    std::ofstream out_;
    std::vector<char> buffer_;
    std::int64_t offset_ = 0;
};

/// Read and validate a `.seg` header: the magic, the version and the file size
/// against the header's counts. Throws std::runtime_error on a missing,
/// truncated or foreign file.
ChunkSegMeta read_seg_header(std::istream& in, const std::string& path) {
    ChunkSegMeta h;
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
    if (std::memcmp(h.magic, kSegMagic, sizeof(kSegMagic)) != 0) {
        throw std::runtime_error("chunk runner: '" + path + "' is not a .seg file");
    }
    if (h.version != kChunkSegVersion) {
        throw std::runtime_error("chunk runner: '" + path + "' has .seg format version " +
                                 std::to_string(h.version) + "; this Baysor reads version " +
                                 std::to_string(kChunkSegVersion));
    }
    if (h.n_rows < 0 || h.n_cells < 0 || h.n_genes < 0 || h.n_expected < 0) {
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

/// The `n_cells_init` of every chunk, from fits.json (chunk id -> count). A
/// chunk of several chunks starts from the piece's centres and its own count
/// replaces this one (see segment_one); a piece of one chunk selects its cells
/// itself, exactly as the monolith does, and this is its count.
std::map<int, int> read_chunk_cells_init(const std::string& dir) {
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
    std::map<int, int> out;
    if (!j.contains("pieces") || !j["pieces"].is_array()) {
        throw std::runtime_error("chunk runner: '" + path + "' has no pieces");
    }
    for (const auto& piece : j["pieces"]) {
        if (!piece.contains("chunks") || !piece["chunks"].is_array()) continue;
        for (const auto& chunk : piece["chunks"]) {
            out[chunk.value("id", 0)] = chunk.value("n_cells_init", 0);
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

/// The store files of one piece that every chunk of it shares: the parameter
/// file with its NCV model, the centres and the digest of those files. They
/// used to be read and hashed once per chunk, so the set-up of a chunk grew
/// with the size of its piece (the kidney's 7.7 M centres twice per chunk).
class PieceInputs {
public:
    /// The inputs of `component`: parsed and digested on the first chunk of the
    /// piece, kept for the next ones.
    void load(const std::string& dir, const ChunkStoreMeta& meta, int component,
              int n_cells, const ChunkSegOptions& options) {
        component_ = component;
        const std::string path = chunk_component_params_path(dir, component);
        params.params = read_global_params(path);
        if (!params.params.graph) {
            throw std::runtime_error("chunk runner: '" + path + "' has no graph thresholds");
        }
        if (n_cells <= 0) {
            throw std::runtime_error("chunk runner: piece " + std::to_string(component) +
                                     " has no n_cells_init in fits.json");
        }
        params.n_cells = n_cells;
        params.scale = params.params.scale > 0 ? params.params.scale : options.scale;
        params.scale_std = !params.params.scale_std.empty() ? params.params.scale_std
                                                          : options.scale_std;
        const std::string centres_path = chunk_component_centres_path(dir, component);
        if (has_file(centres_path)) centres = read_piece_centres(centres_path);
        for (const auto& c : meta.components) {
            if (c.id == component) is_3d_ = c.is_3d;
        }
        // The piece's files (the parameter file, its NCV model and, when the
        // piece selected them, the centres) are hashed once per piece.
        Hasher64 hasher;
        hash_file_contents(hasher, path);
        hash_file_contents(hasher, global_params_ncv_path(path));
        if (!centres.empty()) hash_file_contents(hasher, centres_path);
        files_digest = hasher.digest();
    }

    bool loaded(int component) const { return component_ == component; }

    int component() const { return component_; }
    const ChunkParamsInput& chunk_params() const { return params; }
    const std::vector<PieceCentre>& piece_centres() const { return centres; }
    bool is_3d() const { return is_3d_; }
    std::uint64_t digest() const { return files_digest; }

private:
    int component_ = -1;
    ChunkParamsInput params;
    std::vector<PieceCentre> centres;
    bool is_3d_ = false;
    std::uint64_t files_digest = 0;
};

std::uint64_t chunk_seg_fingerprint(const std::string& dir, const ChunkStoreMeta& meta,
                                    const ChunkStoreChunk& chunk, const ChunkParamsInput& params,
                                    const ChunkSegOptions& options,
                                    std::uint64_t piece_files_digest) {
    Hasher64 h;
    const std::int32_t version = kChunkSegVersion;
    h.update(&version, sizeof(version));
    h.update(&meta.format_version, sizeof(meta.format_version));
    h.update(&chunk.id, sizeof(chunk.id));
    h.update(&chunk.component, sizeof(chunk.component));
    h.update(&chunk.local_id, sizeof(chunk.local_id));
    h.update(&chunk.core_rows, sizeof(chunk.core_rows));
    h.update(&chunk.halo_rows, sizeof(chunk.halo_rows));
    h.update(&meta.record_bytes, sizeof(meta.record_bytes));
    h.update(&meta.flags, sizeof(meta.flags));
    hash_file_contents(h, (fs::path(dir) / ("chunk-" + std::to_string(chunk.id) + ".mol")).string());
    hash_file_contents(h, chunk_nbr_path(dir, chunk.id));
    hash_file_contents(h, chunk_confidence_path(dir, chunk.id));
    hash_file_contents(h, chunk_labels_path(dir, chunk.id));
    hash_file_contents(h, chunk_mrf_graph_path(dir, chunk.id));
    // The piece's files, digested once when the piece's inputs were loaded.
    h.update(&piece_files_digest, sizeof(piece_files_digest));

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
std::vector<T> read_pod_file(const std::string& path, std::int64_t n, const char* what) {
    std::vector<T> out(static_cast<std::size_t>(n));
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk runner: cannot open the " + std::string(what) +
                                      " '" + path + "'");
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(n * static_cast<std::int64_t>(sizeof(T))));
    if (!in) throw std::runtime_error("chunk runner: truncated " + std::string(what) + " '" +
                                      path + "'");
    return out;
}

// A chunk has at most 2^31 - 1 rows (the width of the phase-1 files), so the
// runner is narrow-index only.
using IdxT = NarrowMoleculeIndex;
using NcvHex = std::array<char, 7>;

/// The chunk's rows in their processing order, the phase-1 core flags, the
/// piece's centres among the rows and the graph the segmentation uses.
struct ChunkInputs {
    MoleculeData data;
    std::vector<std::uint8_t> core;
    std::vector<IdxT> order;
    std::vector<IdxT> centre_ids;
    MoleculeGraph<IdxT> graph;
    bool has_labels = false;
    bool replay_jitter = false;  ///< the graph is the second (jittered) adjacency

    std::int64_t n() const { return data.n_molecules(); }
};

/// Step 1: the chunk's rows, its fitted confidence and the piece's MRF labels
/// (both in the store's order), the chunk's processing order, the piece's
/// centres among its rows and the graph built from the phase-1 edges.
ChunkInputs load_chunk_inputs(const std::string& dir, const ChunkStore& store,
                              const ChunkStoreChunk& chunk,
                              const std::vector<PieceCentre>& centres,
                              const GraphParams& graph_params, ChunkSegResult* result) {
    ChunkInputs in;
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
    if (n > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk.id) +
                                 " is too large for the phase-1 files");
    }
    result->rows = n;

    // The phase-1 graph: the core flags and the unfiltered edges, in the
    // chunk's processing order. The edge arrays are moved (not copied), so a
    // 3D chunk's three edges per molecule exist once while the graph is built.
    ChunkEdgeFile edge_file = load_chunk_edge_file(dir, chunk.id);
    if (edge_file.n_rows != n || edge_file.n_core != chunk.core_rows) {
        throw std::runtime_error("chunk runner: the .nbr file of chunk " +
                                 std::to_string(chunk.id) + " does not match the store");
    }
    in.replay_jitter = edge_file.second_graph;
    in.core = std::move(edge_file.core);
    result->core_rows = static_cast<std::int64_t>(std::count_if(
        in.core.begin(), in.core.end(), [](std::uint8_t c) { return c != 0; }));
    // The piece's initial cells (a piece of several chunks): the chunk's rows
    // that are centres of the monolith's selection, by input row, with their
    // rank (the order of the monolith's initial cells).
    std::vector<std::int64_t> centre_rank;
    if (!centres.empty()) {
        centre_rank.assign(static_cast<std::size_t>(n), -1);
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int64_t row = in.data.input_row[static_cast<std::size_t>(i)];
            const auto it = std::lower_bound(
                centres.begin(), centres.end(), row,
                [](const PieceCentre& c, std::int64_t r) { return c.input_row < r; });
            if (it != centres.end() && it->input_row == row) {
                centre_rank[static_cast<std::size_t>(i)] = it->rank;
            }
        }
    }
    // The input row of every molecule is not read by phase 2: the .seg is
    // written in the store's row order and nothing maps back to the input.
    std::vector<std::int64_t>().swap(in.data.input_row);

    // The fitted confidence and the piece's final MRF labels, both in the
    // store's row order. A piece without molecule clustering has no .labels.
    in.data.confidence =
        read_pod_file<double>(chunk_confidence_path(dir, chunk.id), n, "confidence");
    in.has_labels = has_file(chunk_labels_path(dir, chunk.id));
    if (in.has_labels) {
        const std::vector<std::int32_t> labels = read_pod_file<std::int32_t>(
            chunk_labels_path(dir, chunk.id), n, "cluster labels");
        in.data.cluster.assign(labels.begin(), labels.end());
    }

    // The chunk's processing order, the order phase 1 used: the .nbr graph and
    // the .seg's per-molecule arrays are indexed in it, and the monolith's
    // segmentation sees its molecules in it. The core flags of the .nbr are
    // already in it.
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
    // piece's thresholds in the chunk's normalised units (ratio 1 for a piece
    // that fits one chunk, so that case is the monolith's graph bitwise).
    AdjacencyResult<IdxT> edges;
    edges.edge_src = std::move(edge_file.src);
    edges.edge_dst = std::move(edge_file.dst);
    edges.edge_dists = std::move(edge_file.lengths);
    edges.normalization_factor = edge_file.normalization_factor;
    filter_long_edges(edges, /*n_mads=*/2.0, &graph_params, edges.normalization_factor, nullptr);
    in.graph = build_molecule_graph_compact_from_edges<IdxT>(edges, n, &graph_params, nullptr);
    return in;
}

/// Step 2 (fast colours): average the gene coordinates over the chunk's graph
/// with the piece's calibrated number of rounds and write the core rows to
/// `chunk-<id>.ncvavg` in the store's row order.
void average_fast_colours(const std::string& dir, const ChunkStoreChunk& chunk,
                          const NcvColorModel& model, const ChunkInputs& in, bool log,
                          ChunkSegResult* result) {
    const auto t0 = clock_type::now();
    const std::int64_t n = in.n();
    FastNcvGeneCoordinates gene_coords;
    gene_coords.coords = model.fast_gene_coords;
    gene_coords.used = model.fast_gene_used;
    gene_coords.n_used = model.fast_gene_used_count;
    gene_coords.pca = model.fast_gene_pca;
    FastNcvAverageStats average_stats;
    const Eigen::MatrixXf averaged = average_gene_coordinates<IdxT>(
        in.graph, in.data.gene, gene_coords, model.fast_rounds, &average_stats);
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
}

/// Step 2 (full colours): project the piece's fixed model on the chunk's core
/// molecules, a block of molecules at a time. With `plot`, also accumulate and
/// write the per-gene sums of the report's whole-piece manifold.
std::vector<NcvHex> project_full_ncv(const std::string& dir, const ChunkStoreChunk& chunk,
                                     const NcvColorModel& model, const ChunkInputs& in,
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
    project_ncv_colors_streaming(
        model, pos, in.data.gene, n_genes, &core_ids,
        [&](std::int64_t first, const std::vector<std::string>& block) {
            for (std::size_t j = 0; j < block.size(); ++j) {
                const std::int64_t row = core_ids[static_cast<std::size_t>(first) + j];
                NcvHex& hex = colors[static_cast<std::size_t>(row)];
                hex.fill('\0');
                std::memcpy(hex.data(), block[j].data(), std::min(block[j].size(), hex.size()));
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
/// centroid is summed in the same per-cell order as the monolith's cell stats,
/// so the stitch's home decisions are the monolith's.
void write_chunk_seg(const std::string& dir, const ChunkStoreChunk& chunk, const ChunkInputs& in,
                     const SegmentationResult& seg, const std::vector<NcvHex>& ncv_colors,
                     std::uint64_t fingerprint, ChunkSegResult* result) {
    const std::int64_t n = in.n();
    const bool has_z = in.data.is_3d();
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
        cells[k].cluster = has_cell_cluster ? seg.cluster_per_cell[k] : 0;
        cells[k].lifespan = has_lifespan ? seg.cell_lifespan[k] : 0;
    }

    ChunkSegMeta meta;
    meta.chunk_id = chunk.id;
    meta.component = chunk.component;
    meta.local_id = chunk.local_id;
    meta.fingerprint = fingerprint;
    meta.n_rows = n;
    meta.n_cells = seg.n_cells;
    meta.n_genes = in.data.n_genes();
    meta.n_expected = seg.expected_counts ? count_matrix_nnz(*seg.expected_counts) : 0;
    meta.n_core = result->core_rows;
    meta.flags = (has_z ? kSegHasZ : 0) | (in.has_labels ? kSegHasCluster : 0) |
                 (seg.expected_counts ? kSegHasExpectedCounts : 0) |
                 (has_lifespan ? kSegHasLifespan : 0) |
                 (has_ac ? kSegHasAssignmentConfidence : 0) |
                 (!ncv_colors.empty() ? kSegHasNcv : 0) |
                 (has_cell_cluster ? kSegHasCellCluster : 0);
    SegWriter writer(chunk_seg_temp_path(dir, chunk.id), chunk_seg_path(dir, chunk.id), meta);
    for (std::int64_t i = 0; i < n; ++i) {
        ChunkSegMolecule mol;
        mol.local_cell = seg.assignment[static_cast<std::size_t>(i)];
        mol.cluster = in.has_labels ? in.data.cluster[static_cast<std::size_t>(i)] : 0;
        mol.assignment_confidence =
            has_ac ? seg.assignment_confidence[static_cast<std::size_t>(i)] : 0.0;
        mol.confidence = in.data.confidence[static_cast<std::size_t>(i)];
        mol.core = in.core[static_cast<std::size_t>(i)] ? 1 : 0;
        if (!ncv_colors.empty()) mol.ncv_color = ncv_colors[static_cast<std::size_t>(i)];
        writer.pod(mol);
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
                    writer.pod(entry);
                }
            }
        }, *seg.expected_counts);
    }
    writer.finish();
    result->n_expected = meta.n_expected;
    result->seg_bytes =
        static_cast<std::int64_t>(fs::file_size(chunk_seg_path(dir, chunk.id)));
}

template <int N>
ChunkSegResult segment_one(const std::string& dir, const ChunkStore& store,
                           const ChunkStoreChunk& chunk, const ChunkParamsInput& params,
                           const std::vector<PieceCentre>& centres, bool is_3d,
                           const ChunkSegOptions& options, std::uint64_t fingerprint) {
    ChunkSegResult result;
    result.chunk_id = chunk.id;
    result.component = chunk.component;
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
    stage.emplace("segmentation", chunk.component, chunk.id,
                  chunk.core_rows + chunk.halo_rows);
    const auto t_load = clock_type::now();
    ChunkInputs in = load_chunk_inputs(dir, store, chunk, centres, *params.params.graph, &result);
    const std::int64_t n = in.n();
    result.load_seconds = seconds_since(t_load);
    release_free_heap();

    const auto t_seg = clock_type::now();
    const bool has_ncv_model = options.ncv && params.params.ncv && params.params.ncv->usable();
    if (has_ncv_model && params.params.ncv->fast) {
        stage.emplace("ncv average", chunk.component, chunk.id, n);
        average_fast_colours(dir, chunk, *params.params.ncv, in, options.log, &result);
        release_free_heap();
    }

    // The segmentation stage, exactly the calls of the monolith after its
    // graph stage; the parameters the piece fitted replace the estimates. The
    // chunk's random stream starts where a separate run's does, so a .seg does
    // not depend on the chunks before it: reset it after the state is built
    // and replay the duplicate-point jitter passes the monolith's confidence
    // and graph stages made before its loop.
    BmmStageParams stage_params;
    // The chunk's initial cells: the piece's centres among its rows (their
    // count is the chunk's `n_cells_init`), or the piece's own count for a
    // piece that selected no centres (one chunk, exactly as the monolith).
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
    // The stage's own lines are the monolith's; the runner logs per chunk.
    stage_params.log = false;
    const bool replay_jitter = in.replay_jitter;
    SegmentationResult seg = run_bmm_stage<N, IdxT>(
        in.data, std::move(in.graph), stage_params,
        in.centre_ids.empty() ? nullptr : &in.centre_ids, &in.data.cluster,
        [&](BmmOptions& bmm_options, BmmData<N, IdxT>& bm_data) {
            reset_global_xoshiro_rng();
            if (replay_jitter) {
                replay_confidence_jitter_rng(bm_data.position_data);
                replay_confidence_jitter_rng(bm_data.position_data);
            }
            bmm_options.after_iteration = [&](int, bool) {
                if (run_control::stop_requested()) {
                    throw RunInterrupted{run_control::stop_signal()};
                }
            };
        });
    result.n_cells = seg.n_cells;
    if (seg.n_cells <= 0) {
        throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk.id) +
                                 " finished with 0 cells. This usually means the scale does not "
                                 "match the coordinate units (for example a scale in pixels for "
                                 "coordinates in um, or the reverse): check --scale and the input "
                                 "units.");
    }
    // The per-chunk convergence trace of the HTML report (the report sums the
    // chunks' traces; a one-chunk piece gets the monolith's trace exactly).
    try {
        ChunkReportTrace trace;
        trace.n_components = seg.n_components_trace;
        trace.stability = seg.stability;
        write_chunk_convergence(chunk_convergence_path(dir, chunk.id), trace);
    } catch (const std::exception& e) {
        spdlog::warn("Chunk {}: cannot write the report convergence trace: {}", chunk.id, e.what());
    }

    // The shared NCV colour of the piece, projected for this chunk's core
    // molecules with the piece's fixed model (`--ncv-method full`). It runs
    // after the loop, as in the monolith (the loop owns the position matrix
    // and hands it back); the fast colours averaged the gene coordinates
    // before the loop and take the piece-wide Lab map later.
    std::vector<NcvHex> ncv_colors;
    if (has_ncv_model && !params.params.ncv->fast) {
        stage.emplace("ncv projection", chunk.component, chunk.id, n);
        ncv_colors = project_full_ncv(dir, chunk, *params.params.ncv, in, options.plot,
                                      &result.ncv_seconds);
    }
    std::vector<int>().swap(in.data.gene);
    result.segmentation_seconds =
        seconds_since(t_seg) - result.ncv_seconds - result.ncv_average_seconds;

    // Back to the store's row order: the .seg is written in it and the
    // colours are the rows' (the monolith restores the input order before its
    // outputs too).
    if (!in.order.empty()) {
        restore_segmentation_order(in.data, seg, in.order);
        permute_to_input_order(in.core, in.order);
        permute_to_input_order(ncv_colors, in.order);
    }

    stage.emplace("seg write", chunk.component, chunk.id, n);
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
    if (core_seen != averaged.cols()) {
        throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk_id) + " has " +
                                 std::to_string(core_seen) + " core rows in its .seg and " +
                                 std::to_string(averaged.cols()) + " averaged coordinates");
    }
    io.clear();
    io.seekp(kSegFlagsOffset);
    const std::int32_t flags = header.flags | kSegHasNcv;
    io.write(reinterpret_cast<const char*>(&flags), sizeof(flags));
    io.flush();
    if (!io) throw std::runtime_error("chunk runner: cannot write the NCV colours to '" + path + "'");
    return core_seen;
}

// ============================================================================
// Public entry points
// ============================================================================

std::string chunk_seg_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".seg")).string();
}

std::string chunk_seg_temp_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".seg.tmp")).string();
}

void remove_chunk_segments(const std::string& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("chunk-", 0) != 0) continue;
        const std::string ext = entry.path().extension().string();
        if (ext == ".seg" || ext == ".tmp" || ext == ".ncvavg") fs::remove(entry.path(), ec);
    }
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
    {
        std::vector<ChunkSegMolecule> molecules;
        read_records(in, path, kSegHeaderBytes, out.n_rows, &molecules);
        out.molecules = std::move(molecules);
    }
    read_records(in, path, seg_cell_offset(out), out.n_cells, &out.cells);
    read_records(in, path, seg_expected_offset(out), out.n_expected, &out.expected);
    check_expected_entries(path, out, out.expected);
    return out;
}

std::vector<ChunkSegResult> segment_chunks(const std::string& dir,
                                           const ChunkSegOptions& options) {
    ChunkStore store(dir);
    const ChunkStoreMeta& meta = store.meta();
    const std::map<int, int> chunk_cells_init = read_chunk_cells_init(dir);
    PieceInputs piece;
    // The chunks this call segments (one piece) and their local numbering: the
    // finalisation numbers a piece's chunks the same way.
    std::size_t n_piece_chunks = 0;
    for (const auto& c : meta.chunks) {
        if (options.component == 0 || c.component == options.component) ++n_piece_chunks;
    }
    if (n_piece_chunks == 0) {
        throw std::runtime_error("chunk runner: the store '" + dir + "' has no chunk of" +
                                 (options.component > 0
                                      ? " piece " + std::to_string(options.component)
                                      : std::string(" any piece")));
    }
    if (options.ncv) {
        spdlog::info("Neighborhood composition colors (NCV): the chunks share the piece's colour "
                     "model (fast: the averaging over each chunk's graph; full: the projection of "
                     "its core molecules).");
    }
    if (options.component > 0) {
        spdlog::info("Segmenting the {} chunk(s) of piece {} in the store '{}', one at a time.",
                     n_piece_chunks, options.component, dir);
    } else {
        spdlog::info("Segmenting {} chunk(s) of {} piece(s) in the store '{}', one at a time.",
                     n_piece_chunks, meta.components.size(), dir);
    }

    const bool was_deferrable = run_control::deferrable();
    run_control::set_deferrable(true);
    std::vector<ChunkSegResult> results;
    results.reserve(meta.chunks.size());
    bool warned_no_ncv = false;
    try {
        for (std::size_t ci = 0; ci < meta.chunks.size(); ++ci) {
            const ChunkStoreChunk& chunk = meta.chunks[ci];
            if (options.component > 0 && chunk.component != options.component) continue;
            if (run_control::stop_requested()) throw RunInterrupted{run_control::stop_signal()};
            // The piece's own files are read and digested once per piece, not
            // once per chunk (the set-up used to grow with the piece's size).
            if (!piece.loaded(chunk.component)) {
                const auto cells = chunk_cells_init.find(chunk.id);
                if (cells == chunk_cells_init.end()) {
                    throw std::runtime_error("chunk runner: fits.json has no n_cells_init for "
                                             "chunk " + std::to_string(chunk.id));
                }
                piece.load(dir, meta, chunk.component, cells->second, options);
            }
            const ChunkParamsInput& params = piece.chunk_params();
            if (options.ncv && (!params.params.ncv || !params.params.ncv->usable()) &&
                !warned_no_ncv) {
                spdlog::warn(
                    "Chunk NCV: the parameters of piece {} carry no usable NCV colour model "
                    "(were the fits run with --ncv-method no?); the .seg files get no "
                    "ncv_color.", chunk.component);
                warned_no_ncv = true;
            }
            const std::uint64_t fingerprint =
                chunk_seg_fingerprint(dir, meta, chunk, params, options, piece.digest());
            const bool has_labels = has_file(chunk_labels_path(dir, chunk.id));

            run_control::set_stage("segmenting chunk " + std::to_string(chunk.local_id) + "/" +
                                   std::to_string(n_piece_chunks));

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
                                     chunk.local_id, n_piece_chunks, e.what());
                    }
                }
                if (seg && (seg->chunk_id != chunk.id ||
                            seg->n_rows != chunk.core_rows + chunk.halo_rows)) {
                    spdlog::warn("Chunk {}/{}: the finished file belongs to another chunk; "
                                 "segmenting the chunk again.", chunk.local_id, n_piece_chunks);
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
                    skipped.component = chunk.component;
                    skipped.local_id = chunk.local_id;
                    skipped.rows = seg->n_rows;
                    skipped.core_rows = seg->n_core;
                    skipped.n_cells = seg->n_cells;
                    skipped.n_expected = seg->n_expected;
                    skipped.skipped = true;
                    skipped.seg_bytes = seg_file_bytes(*seg);
                    skipped.fingerprint = fingerprint;
                    spdlog::info("Chunk {}/{}: finished by an earlier run ({} cells), kept.",
                                 chunk.local_id, n_piece_chunks, seg->n_cells);
                    results.push_back(skipped);
                    continue;
                }
            }

            release_free_heap();
            if (options.log) {
                spdlog::info("Chunk {}/{} (piece {}, {} rows: {} core + {} halo): segmenting with "
                             "the piece's parameters ({} initial cells, {}).",
                             chunk.local_id, n_piece_chunks, chunk.component,
                             static_cast<std::int64_t>(chunk.core_rows + chunk.halo_rows),
                             chunk.core_rows, chunk.halo_rows, params.n_cells,
                             has_labels ? "MRF cluster labels" : "no molecule clustering");
            }
            ChunkSegResult result;
            if (piece.is_3d()) {
                result = segment_one<3>(dir, store, chunk, params, piece.piece_centres(),
                                        piece.is_3d(), options, fingerprint);
            } else {
                result = segment_one<2>(dir, store, chunk, params, piece.piece_centres(),
                                        piece.is_3d(), options, fingerprint);
            }
            if (options.log) {
                const std::int64_t peak = process_peak_rss_bytes();
                spdlog::info("Chunk {}/{}: {} cells, {} expected-count entries; {:.1f} s "
                             "(load {:.1f}, NCV {:.1f}, averaging {:.1f}, segment {:.1f}, "
                             "write {:.1f}); .seg {}{}.",
                             chunk.local_id, n_piece_chunks, result.n_cells, result.n_expected,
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
        if (run_control::stop_requested()) throw RunInterrupted{run_control::stop_signal()};
    } catch (...) {
        run_control::set_deferrable(was_deferrable);
        throw;
    }
    run_control::set_deferrable(was_deferrable);
    return results;
}

}  // namespace baysor
