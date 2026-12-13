// Phase 2 of a chunked piece: today's segmentation of one chunk with the
// piece's fitted parameters, and the per-chunk result file (see
// chunk_runner.h and notes/limited-memory/chunks/impl-runner.md).

#include "baysor/data_loading/chunk_runner.h"

#include "baysor/data_loading/chunk_fits.h"
#include "baysor/data_loading/chunk_ncv.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/global_params.h"
#include "baysor/processing/models/cell_stats.h"
#include "baysor/processing/models/expected_counts.h"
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
#include <type_traits>

namespace baysor {

namespace {

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;

double seconds_since(const clock_type::time_point& t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// The true process peak (`process_peak_rss_bytes`): the largest RSS so far,
/// including the peaks the stage trace's VmHWM resets cleared.

/// `BAYSOR_CHUNK_MEM_TRACE=1`: log the process peak RSS after each stage of a
/// chunk (the runner's memory report; VmHWM, so a value that does not grow
/// means the peak was earlier).
void memory_trace(const char* what, int chunk_id) {
    static const bool enabled = std::getenv("BAYSOR_CHUNK_MEM_TRACE") != nullptr;
    if (!enabled) return;
    spdlog::info("Chunk {} memory after {}: peak RSS {}.", chunk_id, what,
                 format_bytes(static_cast<double>(process_peak_rss_bytes())));
}

// ============================================================================
// The .seg file
// ============================================================================

constexpr char kSegMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'S', 'E', 'G', '\0', '\0', '\0'};
constexpr std::int64_t kSegHeaderBytes = 256;
constexpr char kSegEndMagic[16] = {'B', 'A', 'Y', 'S', 'O', 'R', 'S', 'E', 'G', 'E', 'N', 'D',
                                   '\0', '\0', '\0', '\0'};
constexpr std::int64_t kSegTrailerBytes = 40;
constexpr std::int64_t kSegMoleculeBytes = 32;
constexpr std::int64_t kSegCellFixedBytes = 108;

/// Serialised header of one `.seg` file.
struct SegHeader {
    std::int32_t version = kChunkSegVersion;
    std::int32_t chunk_id = 0;
    std::int32_t component = 0;
    std::int32_t local_id = 0;
    std::int32_t flags = 0;
    std::uint64_t fingerprint = 0;
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int32_t n_cells = 0;
    std::int32_t n_genes = 0;
    std::int64_t n_expected = 0;
    std::int64_t molecule_offset = kSegHeaderBytes;
    std::int64_t cell_offset = kSegHeaderBytes;
    std::int64_t expected_offset = kSegHeaderBytes;
    std::int64_t end_offset = kSegHeaderBytes;
    std::int64_t molecule_bytes = kSegMoleculeBytes;
    std::int64_t cell_bytes = kSegCellFixedBytes;
    std::int64_t reserved = 0;
};

std::array<char, kSegHeaderBytes> serialise_header(const SegHeader& h) {
    std::array<char, kSegHeaderBytes> bytes{};
    std::memcpy(bytes.data(), kSegMagic, sizeof(kSegMagic));
    std::size_t off = sizeof(kSegMagic);
    auto put = [&](const void* p, std::size_t n) {
        std::memcpy(bytes.data() + off, p, n);
        off += n;
    };
    put(&h.version, sizeof(h.version));
    put(&h.chunk_id, sizeof(h.chunk_id));
    put(&h.component, sizeof(h.component));
    put(&h.local_id, sizeof(h.local_id));
    put(&h.flags, sizeof(h.flags));
    put(&h.fingerprint, sizeof(h.fingerprint));
    put(&h.n_rows, sizeof(h.n_rows));
    put(&h.n_core, sizeof(h.n_core));
    put(&h.n_cells, sizeof(h.n_cells));
    put(&h.n_genes, sizeof(h.n_genes));
    put(&h.n_expected, sizeof(h.n_expected));
    put(&h.molecule_offset, sizeof(h.molecule_offset));
    put(&h.cell_offset, sizeof(h.cell_offset));
    put(&h.expected_offset, sizeof(h.expected_offset));
    put(&h.end_offset, sizeof(h.end_offset));
    put(&h.molecule_bytes, sizeof(h.molecule_bytes));
    put(&h.cell_bytes, sizeof(h.cell_bytes));
    put(&h.reserved, sizeof(h.reserved));
    return bytes;
}

SegHeader parse_header(const std::array<char, kSegHeaderBytes>& bytes, const std::string& path) {
    if (std::memcmp(bytes.data(), kSegMagic, sizeof(kSegMagic)) != 0) {
        throw std::runtime_error("chunk runner: '" + path + "' is not a .seg file");
    }
    SegHeader h;
    std::size_t off = sizeof(kSegMagic);
    auto get = [&](void* p, std::size_t n) {
        std::memcpy(p, bytes.data() + off, n);
        off += n;
    };
    get(&h.version, sizeof(h.version));
    get(&h.chunk_id, sizeof(h.chunk_id));
    get(&h.component, sizeof(h.component));
    get(&h.local_id, sizeof(h.local_id));
    get(&h.flags, sizeof(h.flags));
    get(&h.fingerprint, sizeof(h.fingerprint));
    get(&h.n_rows, sizeof(h.n_rows));
    get(&h.n_core, sizeof(h.n_core));
    get(&h.n_cells, sizeof(h.n_cells));
    get(&h.n_genes, sizeof(h.n_genes));
    get(&h.n_expected, sizeof(h.n_expected));
    get(&h.molecule_offset, sizeof(h.molecule_offset));
    get(&h.cell_offset, sizeof(h.cell_offset));
    get(&h.expected_offset, sizeof(h.expected_offset));
    get(&h.end_offset, sizeof(h.end_offset));
    get(&h.molecule_bytes, sizeof(h.molecule_bytes));
    get(&h.cell_bytes, sizeof(h.cell_bytes));
    get(&h.reserved, sizeof(h.reserved));
    return h;
}

/// A buffered binary writer of the .seg sections.
class SegWriter {
public:
    explicit SegWriter(const std::string& path)
        : path_(path), out_(path, std::ios::binary | std::ios::trunc) {
        if (!out_) throw std::runtime_error("chunk runner: cannot write '" + path + "'");
        buffer_.reserve(kBufferBytes);
    }

    std::int64_t offset() const { return offset_; }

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

    void patch_header(const SegHeader& h) {
        flush();
        out_.flush();
        const auto bytes = serialise_header(h);
        out_.seekp(0);
        out_.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!out_) fail();
    }

    void close() {
        flush();
        out_.flush();
        if (!out_) fail();
        out_.close();
        if (!out_) fail();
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
        throw std::runtime_error("chunk runner: cannot write '" + path_ + "'");
    }

    std::string path_;
    std::ofstream out_;
    std::vector<char> buffer_;
    std::int64_t offset_ = 0;
};

std::int64_t cell_record_bytes(const ChunkSegCell& cell) {
    return kSegCellFixedBytes + static_cast<std::int64_t>(cell.prior_counts.size()) * 8;
}

void write_seg_file(const std::string& dir, const SegHeader& header,
                    const std::vector<ChunkSegMolecule>& molecules,
                    const std::vector<ChunkSegCell>& cells,
                    const std::vector<ChunkSegExpected>& expected) {
    SegHeader h = header;
    h.molecule_offset = kSegHeaderBytes;
    h.cell_offset = h.molecule_offset +
                    static_cast<std::int64_t>(molecules.size()) * kSegMoleculeBytes;
    std::int64_t cell_bytes_total = 0;
    for (const auto& cell : cells) cell_bytes_total += cell_record_bytes(cell);
    h.expected_offset = h.cell_offset + cell_bytes_total;
    h.end_offset = h.expected_offset + static_cast<std::int64_t>(expected.size()) * 12;
    h.n_rows = static_cast<std::int64_t>(molecules.size());
    h.n_cells = static_cast<std::int32_t>(cells.size());
    h.n_expected = static_cast<std::int64_t>(expected.size());

    const std::string path = chunk_seg_path(dir, header.chunk_id);
    const std::string tmp = chunk_seg_temp_path(dir, header.chunk_id);
    {
        SegWriter w(tmp);
        w.write(serialise_header(h).data(), kSegHeaderBytes);

        std::array<char, kSegMoleculeBytes> rec{};
        for (const auto& mol : molecules) {
            std::size_t off = 0;
            std::memcpy(rec.data() + off, &mol.local_cell, sizeof(mol.local_cell)); off += 4;
            std::memcpy(rec.data() + off, &mol.assignment_confidence,
                        sizeof(mol.assignment_confidence)); off += 8;
            std::memcpy(rec.data() + off, &mol.confidence, sizeof(mol.confidence)); off += 8;
            std::memcpy(rec.data() + off, &mol.cluster, sizeof(mol.cluster)); off += 4;
            rec[off] = static_cast<char>(mol.core); off += 1;
            std::memcpy(rec.data() + off, mol.ncv_color.data(), mol.ncv_color.size());
            w.write(rec.data(), rec.size());
        }

        for (const auto& cell : cells) {
            w.pod(cell.x);
            w.pod(cell.y);
            w.pod(cell.z);
            w.pod(cell.n_transcripts);
            w.pod(cell.n_core);
            w.pod(cell.area);
            w.pod(cell.density);
            w.pod(cell.elongation);
            w.pod(cell.avg_confidence);
            w.pod(cell.avg_assignment_confidence);
            w.pod(cell.max_cluster_frac);
            w.pod(cell.lifespan);
            w.pod(cell.cluster);
            w.pod(cell.second_cluster_count);
            const std::int32_t n_prior = static_cast<std::int32_t>(cell.prior_counts.size());
            w.pod(n_prior);
            for (const auto& [label, count] : cell.prior_counts) {
                w.pod(label);
                w.pod(count);
            }
        }

        for (const auto& entry : expected) {
            w.pod(entry.cell);
            w.pod(entry.gene);
            w.pod(entry.weight);
        }

        std::array<char, kSegTrailerBytes> trailer{};
        std::memcpy(trailer.data(), kSegEndMagic, sizeof(kSegEndMagic));
        std::size_t off = sizeof(kSegEndMagic);
        std::memcpy(trailer.data() + off, &h.version, sizeof(h.version)); off += 4;
        std::memcpy(trailer.data() + off, &h.fingerprint, sizeof(h.fingerprint)); off += 8;
        const std::int64_t file_bytes = h.end_offset + kSegTrailerBytes;
        std::memcpy(trailer.data() + off, &file_bytes, sizeof(file_bytes));
        w.write(trailer.data(), trailer.size());

        if (w.offset() != file_bytes) {
            throw std::runtime_error("chunk runner: the .seg section sizes do not add up");
        }
        w.patch_header(h);
        w.close();
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        throw std::runtime_error("chunk runner: cannot rename '" + tmp + "' to '" + path +
                                 "': " + ec.message());
    }
}

/// Read and validate the header and trailer of `.seg`; return the header.
SegHeader read_header_and_trailer(std::ifstream& in, const std::string& path,
                                  std::int64_t* file_bytes) {
    std::array<char, kSegHeaderBytes> bytes{};
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
    const SegHeader h = parse_header(bytes, path);
    if (h.version != kChunkSegVersion || h.n_rows < 0 || h.n_core < 0 || h.n_core > h.n_rows ||
        h.n_cells < 0 || h.n_genes < 0 || h.n_expected < 0 ||
        h.molecule_bytes != kSegMoleculeBytes || h.cell_bytes != kSegCellFixedBytes ||
        h.molecule_offset != kSegHeaderBytes ||
        h.cell_offset != h.molecule_offset + h.n_rows * kSegMoleculeBytes ||
        h.expected_offset < h.cell_offset || h.end_offset < h.expected_offset ||
        h.end_offset != h.expected_offset + h.n_expected * 12) {
        throw std::runtime_error("chunk runner: '" + path + "' has an invalid header");
    }
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    if (ec) throw std::runtime_error("chunk runner: cannot stat '" + path + "'");
    *file_bytes = static_cast<std::int64_t>(size);
    if (h.end_offset + kSegTrailerBytes != *file_bytes) {
        throw std::runtime_error("chunk runner: '" + path +
                                 "' is truncated or has a size that does not match its header");
    }
    in.clear();
    in.seekg(h.end_offset);
    std::array<char, kSegTrailerBytes> trailer{};
    in.read(trailer.data(), static_cast<std::streamsize>(trailer.size()));
    if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
    if (std::memcmp(trailer.data(), kSegEndMagic, sizeof(kSegEndMagic)) != 0) {
        throw std::runtime_error("chunk runner: '" + path + "' has no end marker");
    }
    std::size_t off = sizeof(kSegEndMagic);
    std::int32_t version = 0;
    std::uint64_t fingerprint = 0;
    std::int64_t trailer_bytes = 0;
    std::memcpy(&version, trailer.data() + off, sizeof(version)); off += 4;
    std::memcpy(&fingerprint, trailer.data() + off, sizeof(fingerprint)); off += 8;
    std::memcpy(&trailer_bytes, trailer.data() + off, sizeof(trailer_bytes));
    if (version != h.version || fingerprint != h.fingerprint || trailer_bytes != *file_bytes) {
        throw std::runtime_error("chunk runner: '" + path + "' has an inconsistent trailer");
    }
    return h;
}

// ============================================================================
// The run's inputs
// ============================================================================

/// The fitted `n_cells_init` of one piece and its chunks, from fits.json.
struct PieceFitInfo {
    bool shared = true;
    std::int64_t n_molecules = 0;
    int n_cells_init = 0;                  ///< the piece's own count
    std::map<int, int> chunk_cells_init;   ///< chunk id -> its share (shared mode)
};

std::map<int, PieceFitInfo> read_piece_fits(const std::string& dir) {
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
    std::map<int, PieceFitInfo> out;
    if (!j.contains("pieces") || !j["pieces"].is_array()) {
        throw std::runtime_error("chunk runner: '" + path + "' has no pieces");
    }
    for (const auto& piece : j["pieces"]) {
        PieceFitInfo info;
        info.shared = piece.value("shared_parameters", true);
        info.n_molecules = piece.value("n_molecules", std::int64_t{0});
        info.n_cells_init = piece.value("n_cells_init", 0);
        if (piece.contains("chunks") && piece["chunks"].is_array()) {
            for (const auto& chunk : piece["chunks"]) {
                info.chunk_cells_init[chunk.value("id", 0)] = chunk.value("n_cells_init", 0);
            }
        }
        out[piece.value("component", 0)] = std::move(info);
    }
    return out;
}

/// The parameters and options the chunk's run uses.
struct ChunkParamsInput {
    GlobalParams params;
    int n_cells = 0;
    double scale = 0.0;
    std::string scale_std;
    bool shared = true;
};

ChunkParamsInput read_chunk_params(const std::string& dir, const ChunkStoreChunk& chunk,
                                   const PieceFitInfo& fit, const ChunkSegOptions& options) {
    ChunkParamsInput out;
    out.shared = fit.shared;
    const std::string path = fit.shared
        ? chunk_component_params_path(dir, chunk.component)
        : chunk_params_path(dir, chunk.id);
    out.params = read_global_params(path);
    if (!out.params.graph) {
        throw std::runtime_error("chunk runner: '" + path + "' has no graph thresholds");
    }
    if (fit.shared) {
        const auto it = fit.chunk_cells_init.find(chunk.id);
        if (it == fit.chunk_cells_init.end()) {
            throw std::runtime_error("chunk runner: fits.json has no n_cells_init for chunk " +
                                     std::to_string(chunk.id));
        }
        out.n_cells = it->second;
    } else {
        out.n_cells = out.params.n_cells_init;
    }
    if (out.n_cells <= 0) {
        throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk.id) +
                                 " has no n_cells_init in its parameters");
    }
    out.scale = out.params.scale > 0 ? out.params.scale : options.scale;
    out.scale_std = !out.params.scale_std.empty() ? out.params.scale_std : options.scale_std;
    // The trajectory is not read by phase 2 (the labels are in .labels); drop
    // it so that a large piece does not keep it alive for every chunk.
    out.params.cluster_profiles.reset();
    return out;
}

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

std::uint64_t chunk_seg_fingerprint(const std::string& dir, const ChunkStoreMeta& meta,
                                    const ChunkStoreChunk& chunk, const ChunkParamsInput& params,
                                    const ChunkSegOptions& options) {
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
    hash_file_contents(h, chunk_component_params_path(dir, chunk.component));
    hash_file_contents(h, global_params_ncv_path(chunk_component_params_path(dir, chunk.component)));
    hash_file_contents(h, chunk_params_path(dir, chunk.id));
    hash_file_contents(h, global_params_ncv_path(chunk_params_path(dir, chunk.id)));
    // The piece's initial cells (several chunks only; a one-chunk piece
    // selects them itself and keeps its fingerprint).
    if (has_file(chunk_component_centres_path(dir, chunk.component))) {
        hash_file_contents(h, chunk_component_centres_path(dir, chunk.component));
    }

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

template <int N, class IdxT>
ChunkSegResult segment_one(const std::string& dir, const ChunkStoreChunk& chunk,
                           const ChunkParamsInput& params, const ChunkSegOptions& options,
                           std::uint64_t fingerprint) {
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
    std::optional<MemoryStage> stage;
    stage.emplace("segmentation", chunk.component, chunk.id,
                  chunk.core_rows + chunk.halo_rows);
    const auto t_load = clock_type::now();
    ChunkStore store(dir);
    MoleculeData data = store.load_chunk(chunk.id);
    const std::int64_t n = data.n_molecules();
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
    result.rows = n;

    // The phase-1 graph: the core flags and the unfiltered edges, in the
    // chunk's processing order. The edge arrays are moved (not copied), so a
    // 3D chunk's three edges per molecule exist once while the graph is built.
    ChunkEdgeFile edge_file = load_chunk_edge_file(dir, chunk.id);
    if (edge_file.n_rows != n || edge_file.n_core != chunk.core_rows) {
        throw std::runtime_error("chunk runner: the .nbr file of chunk " +
                                 std::to_string(chunk.id) + " does not match the store");
    }
    std::vector<std::uint8_t> core = std::move(edge_file.core);
    result.core_rows = static_cast<std::int64_t>(std::count_if(
        core.begin(), core.end(), [](std::uint8_t c) { return c != 0; }));
    // The piece's initial cells (a piece of several chunks): the chunk's rows
    // that are centres of the monolith's selection, by input row, with their
    // rank (the order of the monolith's initial cells).
    std::vector<std::int64_t> centre_rank;
    const std::string centres_path = chunk_component_centres_path(dir, chunk.component);
    if (has_file(centres_path)) {
        const std::vector<PieceCentre> centres = read_piece_centres(centres_path);
        centre_rank.assign(static_cast<std::size_t>(n), -1);
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int64_t row = data.input_row[static_cast<std::size_t>(i)];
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
    std::vector<std::int64_t>().swap(data.input_row);

    // The fitted confidence and the piece's final MRF labels, both in the
    // store's row order. A piece without molecule clustering has no .labels.
    data.confidence = read_pod_file<double>(chunk_confidence_path(dir, chunk.id), n, "confidence");
    const bool has_labels = has_file(chunk_labels_path(dir, chunk.id));
    if (has_labels) {
        const std::vector<std::int32_t> labels = read_pod_file<std::int32_t>(
            chunk_labels_path(dir, chunk.id), n, "cluster labels");
        data.cluster.assign(labels.begin(), labels.end());
    }

    // The chunk's processing order, the order phase 1 used: the .nbr graph and
    // the .seg's per-molecule arrays are indexed in it, and the monolith's
    // segmentation sees its molecules in it. The core flags of the .nbr are
    // already in it.
    const std::vector<IdxT> order = spatial_molecule_order<IdxT>(data);
    if (!order.empty()) permute_molecules(data, order);
    std::vector<IdxT> centre_ids;
    if (!centre_rank.empty()) {
        std::vector<std::pair<std::int64_t, IdxT>> ranked;
        for (std::int64_t k = 0; k < n; ++k) {
            const std::size_t row = order.empty() ? static_cast<std::size_t>(k)
                : static_cast<std::size_t>(order[static_cast<std::size_t>(k)]);
            if (centre_rank[row] >= 0) ranked.emplace_back(centre_rank[row], static_cast<IdxT>(k));
        }
        std::sort(ranked.begin(), ranked.end());
        centre_ids.reserve(ranked.size());
        for (const auto& [rank, k] : ranked) centre_ids.push_back(k);
        std::vector<std::int64_t>().swap(centre_rank);
        if (!centre_ids.empty() && static_cast<int>(centre_ids.size()) != params.n_cells) {
            throw std::runtime_error(
                "chunk runner: chunk " + std::to_string(chunk.id) + " has " +
                std::to_string(centre_ids.size()) + " of the piece's initial cells, fits.json " +
                std::to_string(params.n_cells) + "; the store's fits are stale (run without "
                "--resume)");
        }
    }

    // The graph: the unfiltered phase-1 edges, filtered and weighted with the
    // piece's thresholds in the chunk's normalised units (ratio 1 for a piece
    // that fits one chunk, so that case is the monolith's graph bitwise).
    AdjacencyResult<IdxT> edges;
    if constexpr (std::is_same_v<IdxT, std::int32_t>) {
        edges.edge_src = std::move(edge_file.src);
        edges.edge_dst = std::move(edge_file.dst);
    } else {
        edges.edge_src.assign(edge_file.src.begin(), edge_file.src.end());
        edges.edge_dst.assign(edge_file.dst.begin(), edge_file.dst.end());
    }
    edges.edge_dists = std::move(edge_file.lengths);
    edges.normalization_factor = edge_file.normalization_factor;
    filter_long_edges(edges, /*n_mads=*/2.0, &*params.params.graph,
                      edges.normalization_factor, nullptr);
    MoleculeGraph<IdxT> graph = build_molecule_graph_compact_from_edges<IdxT>(
        edges, n, &*params.params.graph, nullptr);
    std::vector<IdxT>().swap(edges.edge_src);
    std::vector<IdxT>().swap(edges.edge_dst);
    std::vector<double>().swap(edges.edge_dists);
    result.load_seconds = seconds_since(t_load);
    memory_trace("the inputs and the graph", chunk.id);

    // Today's segmentation stage, exactly the calls of the monolith after its
    // graph stage. The parameters the piece fitted replace the estimates.
    const auto t_seg = clock_type::now();
    const int n_iters = options.iters;
    const int history_depth = vote_window_depth(n_iters);
    auto bm_data = initialize_bmm_data<N, IdxT>(
        data, std::move(graph), params.n_cells, params.scale, params.scale_std,
        options.prior_confidence, options.min_molecules_per_cell, /*verbose=*/options.verbose,
        centre_ids.empty() ? nullptr : &centre_ids);

    // The BMM state owns the per-molecule inputs from here on (initialize_bmm_data
    // copied them): release the chunk's copies so that only one of each is alive
    // through the loop, exactly as the monolith lends its arrays to BmmData.
    const bool lend_xyz = bm_data.position_data.rows() == N &&
                          bm_data.position_data.cols() == static_cast<Eigen::Index>(n);
    if (lend_xyz) {
        std::vector<double>().swap(data.x);
        std::vector<double>().swap(data.y);
        if constexpr (N == 3) std::vector<double>().swap(data.z);
    }
    std::vector<double>().swap(data.confidence);
    std::vector<int>().swap(data.cluster);
    std::vector<int>().swap(data.prior_segmentation);
    // The NCV projection after the loop needs the gene ids; without a model
    // they are released with the rest of the inputs.
    if (!(options.ncv && params.params.ncv && params.params.ncv->usable())) {
        std::vector<int>().swap(data.gene);
    }
    std::vector<std::uint64_t>().swap(data.source_transcript_id);
    release_free_heap();
    memory_trace("the BMM state owns the inputs", chunk.id);

    // The monolith's single-threaded E-step continues the global random
    // stream; every chunk starts from the stream a separate run starts from,
    // so a chunk's result does not depend on the ones before it (a resumed
    // run skips them). With duplicate coordinates the monolith's stream has
    // passed the duplicate-point jitter of its confidence and graph stages;
    // replay those two passes on the BMM state's position matrix (the same
    // values, and it does not sit under another copy of them).
    reset_global_xoshiro_rng();
    if (edge_file.second_graph) {
        replay_confidence_jitter_rng(bm_data.position_data);
        replay_confidence_jitter_rng(bm_data.position_data);
    }

    BmmOptions bmm_options;
    bmm_options.verbose = options.verbose;
    bmm_options.min_molecules_display = options.min_molecules_per_cell;
    if (options.iters_auto) bmm_options.plateau = PlateauRule{};
    bmm_options.after_iteration = [&](int, bool) {
        if (run_control::stop_requested()) throw RunInterrupted{run_control::stop_signal()};
    };
    // The expected-count accumulator (36 B per molecule) is allocated after
    // the replay's position copy is gone, so the two do not overlap.
    std::optional<ExpectedCountsAccumulator> expected_acc;
    if (options.expected_counts) {
        expected_acc.emplace();
        bm_data.expected_counts = &*expected_acc;
    }
    memory_trace("the expected-count accumulator", chunk.id);

    bmm_options.n_iters = n_iters;
    bmm_options.assignment_history_depth = history_depth;
    const BmmHistorySummary history_summary = bmm(bm_data, bmm_options);

    memory_trace("the segmentation loop", chunk.id);

    // Take the per-molecule inputs back from the BMM state (the monolith does
    // the same), so that the cell stats and the .seg see the run's arrays in
    // the processing order and the restore below can permute them.
    if (lend_xyz) {
        const Eigen::MatrixXd& pos = bm_data.position_data;
        const std::size_t n_pos = static_cast<std::size_t>(pos.cols());
        data.x.resize(n_pos);
        data.y.resize(n_pos);
        if constexpr (N == 3) data.z.resize(n_pos);
        for (std::size_t i = 0; i < n_pos; ++i) {
            const auto c = static_cast<Eigen::Index>(i);
            data.x[i] = pos(0, c);
            data.y[i] = pos(1, c);
            if constexpr (N == 3) data.z[i] = pos(2, c);
        }
        bm_data.position_data = Eigen::MatrixXd();
    }
    data.confidence = std::move(bm_data.confidence);
    data.cluster = std::move(bm_data.cluster_per_molecule);
    data.prior_segmentation = std::move(bm_data.segment_per_molecule);

    SegmentationResult seg = make_segmentation_result(bm_data, history_summary.cell_lifespan);
    BmmStabilityStats stability = history_summary.stability;
    if (options.iters_auto) {
        stability.plateau_iter = bmm_options.plateau_iter;
        stability.n_iters_run = bmm_options.end_iter;
        stability.iters_cap = n_iters;
    }
    seg.stability = stability;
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

    // The BMM state is not read again after the result is copied out; release
    // it before the expected-count matrix is built, exactly as the monolith
    // does, so that the matrix does not sit under the loop's peak.
    bm_data.workspace = decltype(bm_data.workspace)();
    bm_data.adj_list = MoleculeGraph<IdxT>();
    release_free_heap();
    memory_trace("the BMM state is released", chunk.id);

    // Expected counts, in the processing order the monolith computes them in.
    if (expected_acc) {
        std::unordered_map<int, int> guid_to_cell;
        for (int c = 0; c < seg.n_cells; ++c) guid_to_cell[bm_data.components[c].guid] = c + 1;
        ExpectedCountsParams ec_params;
        const std::vector<int>& prior_labels = data.prior_segmentation;
        ec_params.hard_prior = bm_data.prior_seg_confidence >= 1.0 && !prior_labels.empty();
        seg.expected_counts = expected_count_matrix(
            *expected_acc, guid_to_cell, bm_data.assignment, bm_data.composition_data,
            prior_labels, seg.n_cells, data.n_genes(), ec_params);
        bm_data.expected_counts = nullptr;
        expected_acc.reset();
    }
    memory_trace("the expected-count matrix", chunk.id);

    // The fast colours: the averaging over the chunk's graph (core + halo) with
    // the piece's calibrated number of rounds. The BMM loop drops its graph in
    // its refinement phase, so the graph is rebuilt from the phase-1 edges --
    // the same filter, weights and order the segmentation used -- and released
    // with the averaging; 3 floats per core row go to `chunk-<id>.ncvavg`. The
    // piece-wide Lab map and the hex colours come after every chunk of the
    // piece is segmented (apply_chunk_ncv_colours).
    Eigen::MatrixXf ncv_averaged;
    if (options.ncv && params.params.ncv && params.params.ncv->usable() &&
        params.params.ncv->fast) {
        stage.emplace("ncv average", chunk.component, chunk.id, n);
        const auto t_average = clock_type::now();
        ChunkEdgeFile colour_edges = load_chunk_edge_file(dir, chunk.id);
        AdjacencyResult<IdxT> colour_adjacency;
        if constexpr (std::is_same_v<IdxT, std::int32_t>) {
            colour_adjacency.edge_src = std::move(colour_edges.src);
            colour_adjacency.edge_dst = std::move(colour_edges.dst);
        } else {
            colour_adjacency.edge_src.assign(colour_edges.src.begin(), colour_edges.src.end());
            colour_adjacency.edge_dst.assign(colour_edges.dst.begin(), colour_edges.dst.end());
        }
        colour_adjacency.edge_dists = std::move(colour_edges.lengths);
        colour_adjacency.normalization_factor = colour_edges.normalization_factor;
        filter_long_edges(colour_adjacency, /*n_mads=*/2.0, &*params.params.graph,
                          colour_adjacency.normalization_factor, nullptr);
        MoleculeGraph<IdxT> colour_graph = build_molecule_graph_compact_from_edges<IdxT>(
            colour_adjacency, n, &*params.params.graph, nullptr);
        std::vector<IdxT>().swap(colour_adjacency.edge_src);
        std::vector<IdxT>().swap(colour_adjacency.edge_dst);
        std::vector<double>().swap(colour_adjacency.edge_dists);
        if (colour_graph.n_molecules() != n) {
            throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk.id) + " has " +
                                     std::to_string(colour_graph.n_molecules()) +
                                     " graph molecules and " + std::to_string(n) + " rows");
        }
        FastNcvGeneCoordinates gene_coords;
        gene_coords.coords = params.params.ncv->fast_gene_coords;
        gene_coords.used = params.params.ncv->fast_gene_used;
        gene_coords.n_used = params.params.ncv->fast_gene_used_count;
        gene_coords.pca = params.params.ncv->fast_gene_pca;
        FastNcvAverageStats average_stats;
        ncv_averaged = average_gene_coordinates<IdxT>(
            colour_graph, data.gene, gene_coords, params.params.ncv->fast_rounds,
            &average_stats);
        colour_graph = MoleculeGraph<IdxT>();
        release_free_heap();
        result.ncv_average_seconds = seconds_since(t_average);
        if (options.log) {
            spdlog::info("Chunk {}: averaged the gene coordinates over {} rows with T={} in {:.1f} s "
                         "(the averaging keeps {:.1f}% of the variance).", chunk.id, n,
                         params.params.ncv->fast_rounds, result.ncv_average_seconds,
                         100.0 * average_stats.kept());
        }
        memory_trace("the NCV averaging", chunk.id);
    }

    // The shared NCV colour of the piece, projected for this chunk's core
    // molecules with the piece's fixed model (`--ncv-method full`). This runs
    // after the BMM loop for the same reason as in the monolith: the loop owns
    // the position matrix and hands it back there, and today's NCV stage runs
    // after that. The fast colours have already averaged the chunk's gene
    // coordinates (above) and take the piece-wide Lab map later, so they skip
    // this projection. The colours are streamed a block of molecules at a time
    // and kept as the .seg's seven bytes per row.
    using NcvHex = std::array<char, 7>;
    std::vector<NcvHex> ncv_colors;
    if (options.ncv && params.params.ncv && params.params.ncv->usable() &&
        !params.params.ncv->fast) {
        stage.emplace("ncv projection", chunk.component, chunk.id, n);
        const auto t_ncv = clock_type::now();
        std::vector<std::int64_t> core_ids;
        core_ids.reserve(static_cast<std::size_t>(result.core_rows));
        for (std::int64_t i = 0; i < n; ++i) {
            if (core[static_cast<std::size_t>(i)]) core_ids.push_back(i);
        }
        NcvHex halo_color{};
        std::memcpy(halo_color.data(), "#808080", halo_color.size());
        ncv_colors.assign(static_cast<std::size_t>(n), halo_color);
        const Eigen::MatrixXd pos = data.position_matrix();
        // The report's whole-piece gene manifold is the mean projected NCV
        // vector per gene. The sums are accumulated here, in the same pass
        // that colours the core molecules; every molecule is core in exactly
        // one chunk, so the chunks' sums add up to the piece.
        const int n_genes = static_cast<int>(data.gene_names.size());
        Eigen::MatrixXd gene_sums;
        std::vector<std::int64_t> gene_molecules;
        const bool report_gene_sums = options.plot;
        if (report_gene_sums) {
            gene_sums = Eigen::MatrixXd::Zero(params.params.ncv->n_components, n_genes);
            gene_molecules.assign(static_cast<std::size_t>(n_genes), 0);
        }
        project_ncv_colors_streaming(
            *params.params.ncv, pos, data.gene, n_genes,
            core_ids, [&](std::int64_t first, const std::vector<std::string>& block) {
                for (std::size_t j = 0; j < block.size(); ++j) {
                    const std::int64_t row = core_ids[static_cast<std::size_t>(first) + j];
                    NcvHex& hex = ncv_colors[static_cast<std::size_t>(row)];
                    hex.fill('\0');
                    std::memcpy(hex.data(), block[j].data(), std::min(block[j].size(), hex.size()));
                }
            },
            report_gene_sums
                ? NcvVectorSink([&](std::int64_t, const std::vector<std::int64_t>& ids,
                                    const Eigen::MatrixXf& vecs) {
                      for (std::size_t j = 0; j < ids.size(); ++j) {
                          const std::int64_t row = ids[j];
                          const int g = data.gene[static_cast<std::size_t>(row)] - 1;
                          if (g < 0 || g >= n_genes) continue;
                          gene_sums.col(g) += vecs.col(static_cast<Eigen::Index>(j)).cast<double>();
                          ++gene_molecules[static_cast<std::size_t>(g)];
                      }
                  })
                : NcvVectorSink());
        if (report_gene_sums) {
            write_chunk_ncv_gene_sums(chunk_ncv_gene_sums_path(dir, chunk.id), gene_sums,
                                      gene_molecules);
        }
        result.ncv_seconds = seconds_since(t_ncv);
        memory_trace("the NCV colours", chunk.id);
    }
    std::vector<int>().swap(data.gene);
    result.segmentation_seconds =
        seconds_since(t_seg) - result.ncv_seconds - result.ncv_average_seconds;

    // Back to the store's row order: the .seg is written in it and the cell
    // stats are today's arithmetic over ascending store rows (the monolith
    // restores the input order before its cell stats).
    if (!order.empty()) {
        restore_molecule_order(data, order);
        permute_to_input_order(seg.assignment, order);
        permute_to_input_order(seg.assignment_confidence, order);
        permute_to_input_order(core, order);
        permute_to_input_order(ncv_colors, order);
        if (ncv_averaged.cols() == static_cast<Eigen::Index>(n)) {
            Eigen::MatrixXf store_order(3, ncv_averaged.cols());
            for (std::int64_t j = 0; j < n; ++j) {
                store_order.col(static_cast<Eigen::Index>(order[static_cast<std::size_t>(j)])) =
                    ncv_averaged.col(static_cast<Eigen::Index>(j));
            }
            ncv_averaged.swap(store_order);
        }
    }
    if (ncv_averaged.cols() > 0) {
        // The fast colours' averaged coordinates of the core rows, in the
        // store's row order: the piece-wide stage fits the Lab map on them and
        // writes the hex colours into the .seg files.
        Eigen::MatrixXf core_averaged(3, result.core_rows);
        Eigen::Index col = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            if (core[static_cast<std::size_t>(i)]) {
                core_averaged.col(col++) = ncv_averaged.col(static_cast<Eigen::Index>(i));
            }
        }
        write_chunk_ncv_average(dir, chunk.id, core_averaged);
        ncv_averaged = Eigen::MatrixXf();
    }

    stage.emplace("seg write", chunk.component, chunk.id, n);
    const auto t_write = clock_type::now();
    const std::vector<std::vector<IdxT>> ids_by_cell =
        split_ids<IdxT>(seg.assignment, seg.n_cells, /*drop_zero=*/true);
    const std::vector<double>* ac = seg.assignment_confidence.empty()
        ? nullptr : &seg.assignment_confidence;
    const std::vector<CellStatsRow> rows = compute_cell_stats_rows<IdxT>(
        data, ids_by_cell, ac, data.cluster, seg.cluster_per_cell, seg.cell_lifespan);

    const bool has_z = data.is_3d();
    const bool has_lifespan = !seg.cell_lifespan.empty();
    const bool has_ac = !seg.assignment_confidence.empty();
    const bool has_cell_cluster = !seg.cluster_per_cell.empty();
    bool has_prior = false;
    for (const auto& row : rows) has_prior = has_prior || !row.prior_counts.empty();

    std::vector<ChunkSegMolecule> molecules(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        ChunkSegMolecule& mol = molecules[static_cast<std::size_t>(i)];
        mol.local_cell = seg.assignment[static_cast<std::size_t>(i)];
        mol.assignment_confidence = has_ac
            ? seg.assignment_confidence[static_cast<std::size_t>(i)] : 0.0;
        mol.confidence = data.confidence[static_cast<std::size_t>(i)];
        mol.cluster = has_labels ? data.cluster[static_cast<std::size_t>(i)] : 0;
        mol.core = core[static_cast<std::size_t>(i)] ? 1 : 0;
        if (!ncv_colors.empty()) mol.ncv_color = ncv_colors[static_cast<std::size_t>(i)];
    }

    std::vector<ChunkSegCell> cells(static_cast<std::size_t>(seg.n_cells));
    for (int ci = 0; ci < seg.n_cells; ++ci) {
        const CellStatsRow& row = rows[static_cast<std::size_t>(ci)];
        ChunkSegCell& cell = cells[static_cast<std::size_t>(ci)];
        cell.x = row.x;
        cell.y = row.y;
        cell.z = has_z ? row.z : std::numeric_limits<double>::quiet_NaN();
        cell.n_transcripts = row.n_transcripts;
        std::int64_t n_core_in_cell = 0;
        for (IdxT mol : ids_by_cell[static_cast<std::size_t>(ci)]) {
            if (core[static_cast<std::size_t>(mol)]) ++n_core_in_cell;
        }
        cell.n_core = n_core_in_cell;
        cell.area = row.area;
        cell.density = row.density;
        cell.elongation = row.elongation;
        cell.avg_confidence = row.avg_confidence;
        cell.avg_assignment_confidence = row.avg_assignment_confidence;
        cell.max_cluster_frac = row.max_cluster_frac;
        cell.lifespan = row.lifespan;
        cell.cluster = has_cell_cluster ? row.cluster : 0;
        cell.second_cluster_count = row.second_cluster_count;
        // The QC map's order is not stable; the file keeps the labels sorted.
        cell.prior_counts.reserve(row.prior_counts.size());
        for (const auto& [label, count] : row.prior_counts) {
            cell.prior_counts.emplace_back(static_cast<std::int32_t>(label),
                                           static_cast<std::int32_t>(count));
        }
        std::sort(cell.prior_counts.begin(), cell.prior_counts.end());
    }

    std::vector<ChunkSegExpected> expected;
    if (seg.expected_counts) {
        expected.reserve(static_cast<std::size_t>(count_matrix_nnz(*seg.expected_counts)));
        std::visit([&](const auto& matrix) {
            using M = std::decay_t<decltype(matrix)>;
            for (std::int64_t row = 0; row < matrix.rows(); ++row) {
                for (typename M::InnerIterator it(matrix, row); it; ++it) {
                    expected.push_back({static_cast<std::int32_t>(row + 1),
                                        static_cast<std::int32_t>(it.col()),
                                        static_cast<float>(it.value())});
                }
            }
        }, *seg.expected_counts);
    }
    result.n_expected = static_cast<int>(expected.size());

    SegHeader header;
    header.chunk_id = chunk.id;
    header.component = chunk.component;
    header.local_id = chunk.local_id;
    header.fingerprint = fingerprint;
    const bool has_ncv = !ncv_colors.empty();
    header.flags = (has_z ? kSegHasZ : 0) | (has_labels ? kSegHasCluster : 0) |
                   (seg.expected_counts ? kSegHasExpectedCounts : 0) |
                   (has_lifespan ? kSegHasLifespan : 0) |
                   (has_ac ? kSegHasAssignmentConfidence : 0) |
                   (has_prior ? kSegHasPriorCounts : 0) |
                   (has_ncv ? kSegHasNcv : 0) |
                   (has_cell_cluster ? kSegHasCellCluster : 0);
    header.n_core = result.core_rows;
    header.n_genes = data.n_genes();
    write_seg_file(dir, header, molecules, cells, expected);
    result.write_seconds = seconds_since(t_write);
    result.seconds = seconds_since(t_load);
    result.seg_bytes = static_cast<std::int64_t>(fs::file_size(chunk_seg_path(dir, chunk.id)));
    return result;
}

}  // namespace

// ============================================================================
// The fast colours of a chunk's .seg
// ============================================================================

std::int64_t patch_chunk_seg_ncv_colors(const std::string& dir, int chunk_id,
                                        const FastNcvColourMap& map) {
    const std::string path = chunk_seg_path(dir, chunk_id);
    const std::string tmp = chunk_seg_temp_path(dir, chunk_id);
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("chunk runner: cannot open '" + path + "' for the NCV colours");
    }
    std::int64_t file_bytes = 0;
    const SegHeader header = read_header_and_trailer(in, path, &file_bytes);
    Eigen::MatrixXf averaged = read_chunk_ncv_average(dir, chunk_id, header.n_core);
    if (averaged.cols() != static_cast<Eigen::Index>(header.n_core)) {
        throw std::runtime_error("chunk runner: the averaged coordinates of chunk " +
                                 std::to_string(chunk_id) + " do not match its .seg");
    }

    SegHeader patched = header;
    patched.flags |= kSegHasNcv;
    std::array<char, 7> halo{};
    std::memcpy(halo.data(), "#808080", halo.size());

    SegWriter w(tmp);
    w.write(serialise_header(patched).data(), kSegHeaderBytes);
    in.clear();
    in.seekg(header.molecule_offset);

    // One block of molecule records at a time: the core rows of the block are
    // mapped to Lab and written as hex, the halo rows take the placeholder.
    constexpr std::int64_t kBlock = 1 << 15;
    std::vector<char> block(static_cast<std::size_t>(kBlock) * kSegMoleculeBytes);
    std::int64_t core_seen = 0;
    for (std::int64_t rows = 0; rows < header.n_rows;) {
        const std::int64_t n = std::min(kBlock, header.n_rows - rows);
        in.read(block.data(), static_cast<std::streamsize>(n * kSegMoleculeBytes));
        if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
        std::int64_t n_core_block = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            if (block[static_cast<std::size_t>(i * kSegMoleculeBytes) + 24] != 0) ++n_core_block;
        }
        if (n_core_block > 0) {
            Eigen::MatrixXf coords(3, static_cast<Eigen::Index>(n_core_block));
            Eigen::Index col = 0;
            for (std::int64_t i = 0; i < n; ++i) {
                char* rec = block.data() + i * kSegMoleculeBytes;
                if (rec[24] == 0) continue;
                if (core_seen >= averaged.cols()) {
                    throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk_id) +
                                             " has more core rows than averaged coordinates");
                }
                coords.col(col++) = averaged.col(static_cast<Eigen::Index>(core_seen++));
            }
            const Eigen::MatrixXd lab = apply_fast_ncv_colour_map(coords, map);
            const std::vector<std::string> colors = embedding_to_hex(lab);
            Eigen::Index next = 0;
            for (std::int64_t i = 0; i < n; ++i) {
                char* rec = block.data() + i * kSegMoleculeBytes;
                if (rec[24] == 0) {
                    std::memcpy(rec + 25, halo.data(), halo.size());
                    continue;
                }
                std::memcpy(rec + 25, colors[static_cast<std::size_t>(next++)].data(), 7);
            }
        } else {
            for (std::int64_t i = 0; i < n; ++i) {
                std::memcpy(block.data() + i * kSegMoleculeBytes + 25, halo.data(), halo.size());
            }
        }
        w.write(block.data(), static_cast<std::size_t>(n * kSegMoleculeBytes));
        rows += n;
    }
    if (core_seen != averaged.cols()) {
        throw std::runtime_error("chunk runner: chunk " + std::to_string(chunk_id) + " has " +
                                 std::to_string(core_seen) + " core rows in its .seg and " +
                                 std::to_string(averaged.cols()) + " averaged coordinates");
    }
    // The cell and expected-count sections and the trailer are copied as they
    // are (the stream is at the end of the molecule section); the .seg's size
    // and fingerprint do not change.
    std::vector<char> rest(1 << 20);
    const std::int64_t rest_bytes =
        file_bytes - (header.molecule_offset + header.n_rows * kSegMoleculeBytes);
    for (std::int64_t left = rest_bytes; left > 0;) {
        const std::streamsize n =
            static_cast<std::streamsize>(std::min<std::int64_t>(left, rest.size()));
        in.read(rest.data(), n);
        if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
        w.write(rest.data(), static_cast<std::size_t>(n));
        left -= n;
    }
    w.close();
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        throw std::runtime_error("chunk runner: cannot rename '" + tmp + "' to '" + path +
                                 "': " + ec.message());
    }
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

/// Read the cell section of an open .seg file (after a validated header).
static void read_cell_section(std::ifstream& in, const SegHeader& h, const std::string& path,
                              std::vector<ChunkSegCell>* cells) {
    in.clear();
    in.seekg(h.cell_offset);
    cells->resize(static_cast<std::size_t>(h.n_cells));
    for (std::int32_t ci = 0; ci < h.n_cells; ++ci) {
        ChunkSegCell& cell = (*cells)[static_cast<std::size_t>(ci)];
        auto get = [&](void* p, std::size_t n) {
            in.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
            if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
        };
        get(&cell.x, sizeof(cell.x));
        get(&cell.y, sizeof(cell.y));
        get(&cell.z, sizeof(cell.z));
        get(&cell.n_transcripts, sizeof(cell.n_transcripts));
        get(&cell.n_core, sizeof(cell.n_core));
        get(&cell.area, sizeof(cell.area));
        get(&cell.density, sizeof(cell.density));
        get(&cell.elongation, sizeof(cell.elongation));
        get(&cell.avg_confidence, sizeof(cell.avg_confidence));
        get(&cell.avg_assignment_confidence, sizeof(cell.avg_assignment_confidence));
        get(&cell.max_cluster_frac, sizeof(cell.max_cluster_frac));
        get(&cell.lifespan, sizeof(cell.lifespan));
        get(&cell.cluster, sizeof(cell.cluster));
        get(&cell.second_cluster_count, sizeof(cell.second_cluster_count));
        std::int32_t n_prior = 0;
        get(&n_prior, sizeof(n_prior));
        if (n_prior < 0 || n_prior > (1 << 20)) {
            throw std::runtime_error("chunk runner: '" + path + "' has a bad cell record");
        }
        cell.prior_counts.resize(static_cast<std::size_t>(n_prior));
        for (auto& [label, count] : cell.prior_counts) {
            get(&label, sizeof(label));
            get(&count, sizeof(count));
        }
    }
}

ChunkSegMeta read_chunk_seg_meta(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    std::int64_t file_bytes = 0;
    const SegHeader h = read_header_and_trailer(in, path, &file_bytes);
    ChunkSegMeta meta;
    meta.version = h.version;
    meta.chunk_id = h.chunk_id;
    meta.component = h.component;
    meta.local_id = h.local_id;
    meta.flags = h.flags;
    meta.fingerprint = h.fingerprint;
    meta.n_rows = h.n_rows;
    meta.n_core = h.n_core;
    meta.n_cells = h.n_cells;
    meta.n_genes = h.n_genes;
    meta.n_expected = h.n_expected;
    meta.file_bytes = file_bytes;
    return meta;
}

void read_chunk_seg_cells(const std::string& path, ChunkSegMeta* meta,
                          std::vector<ChunkSegCell>* cells) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    std::int64_t file_bytes = 0;
    const SegHeader h = read_header_and_trailer(in, path, &file_bytes);
    if (meta) {
        meta->version = h.version;
        meta->chunk_id = h.chunk_id;
        meta->component = h.component;
        meta->local_id = h.local_id;
        meta->flags = h.flags;
        meta->fingerprint = h.fingerprint;
        meta->n_rows = h.n_rows;
        meta->n_core = h.n_core;
        meta->n_cells = h.n_cells;
        meta->n_genes = h.n_genes;
        meta->n_expected = h.n_expected;
        meta->file_bytes = file_bytes;
    }
    if (cells) read_cell_section(in, h, path, cells);
}

void read_chunk_seg_expected(const std::string& path, ChunkSegMeta* meta,
                             std::vector<ChunkSegExpected>* expected) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    std::int64_t file_bytes = 0;
    const SegHeader h = read_header_and_trailer(in, path, &file_bytes);
    if (meta) {
        meta->version = h.version;
        meta->chunk_id = h.chunk_id;
        meta->component = h.component;
        meta->local_id = h.local_id;
        meta->flags = h.flags;
        meta->fingerprint = h.fingerprint;
        meta->n_rows = h.n_rows;
        meta->n_core = h.n_core;
        meta->n_cells = h.n_cells;
        meta->n_genes = h.n_genes;
        meta->n_expected = h.n_expected;
        meta->file_bytes = file_bytes;
    }
    if (!expected) return;
    in.clear();
    in.seekg(h.expected_offset);
    expected->resize(static_cast<std::size_t>(h.n_expected));
    for (auto& entry : *expected) {
        in.read(reinterpret_cast<char*>(&entry), sizeof(entry));
        if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
        if (entry.cell < 1 || entry.cell > h.n_cells || entry.gene < 0 || entry.gene >= h.n_genes) {
            throw std::runtime_error("chunk runner: '" + path +
                                     "' has a bad expected-count entry");
        }
    }
}

ChunkSegMoleculeStream::ChunkSegMoleculeStream(const std::string& path,
                                               std::int64_t block_records)
    : path_(path), block_records_(std::max<std::int64_t>(1, block_records)) {
    file_.open(path, std::ios::binary);
    if (!file_) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    std::int64_t file_bytes = 0;
    const SegHeader h = read_header_and_trailer(file_, path, &file_bytes);
    meta_.version = h.version;
    meta_.chunk_id = h.chunk_id;
    meta_.component = h.component;
    meta_.local_id = h.local_id;
    meta_.flags = h.flags;
    meta_.fingerprint = h.fingerprint;
    meta_.n_rows = h.n_rows;
    meta_.n_core = h.n_core;
    meta_.n_cells = h.n_cells;
    meta_.n_genes = h.n_genes;
    meta_.n_expected = h.n_expected;
    meta_.file_bytes = file_bytes;
    molecule_offset_ = h.molecule_offset;
    rows_total_ = h.n_rows;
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
    row_ = ChunkSegMolecule{};
    std::memcpy(&row_.local_cell, rec, sizeof(row_.local_cell));
    std::memcpy(&row_.assignment_confidence, rec + 4, sizeof(row_.assignment_confidence));
    std::memcpy(&row_.confidence, rec + 12, sizeof(row_.confidence));
    std::memcpy(&row_.cluster, rec + 20, sizeof(row_.cluster));
    row_.core = static_cast<std::uint8_t>(rec[24]);
    std::memcpy(row_.ncv_color.data(), rec + 25, row_.ncv_color.size());
    return true;
}

ChunkSegFile read_chunk_seg(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk runner: cannot open '" + path + "'");
    std::int64_t file_bytes = 0;
    const SegHeader h = read_header_and_trailer(in, path, &file_bytes);

    ChunkSegFile out;
    out.version = h.version;
    out.chunk_id = h.chunk_id;
    out.component = h.component;
    out.local_id = h.local_id;
    out.flags = h.flags;
    out.fingerprint = h.fingerprint;
    out.n_rows = h.n_rows;
    out.n_core = h.n_core;
    out.n_cells = h.n_cells;
    out.n_genes = h.n_genes;

    in.clear();
    in.seekg(h.molecule_offset);
    std::array<char, kSegMoleculeBytes> rec{};
    out.molecules.resize(static_cast<std::size_t>(h.n_rows));
    for (std::int64_t i = 0; i < h.n_rows; ++i) {
        in.read(rec.data(), static_cast<std::streamsize>(rec.size()));
        if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
        ChunkSegMolecule& mol = out.molecules[static_cast<std::size_t>(i)];
        std::size_t off = 0;
        std::memcpy(&mol.local_cell, rec.data() + off, sizeof(mol.local_cell)); off += 4;
        std::memcpy(&mol.assignment_confidence, rec.data() + off,
                    sizeof(mol.assignment_confidence)); off += 8;
        std::memcpy(&mol.confidence, rec.data() + off, sizeof(mol.confidence)); off += 8;
        std::memcpy(&mol.cluster, rec.data() + off, sizeof(mol.cluster)); off += 4;
        mol.core = static_cast<std::uint8_t>(rec[off]); off += 1;
        std::memcpy(mol.ncv_color.data(), rec.data() + off, mol.ncv_color.size());
    }

    read_cell_section(in, h, path, &out.cells);

    in.clear();
    in.seekg(h.expected_offset);
    out.expected.resize(static_cast<std::size_t>(h.n_expected));
    for (auto& entry : out.expected) {
        in.read(reinterpret_cast<char*>(&entry.cell), sizeof(entry.cell));
        in.read(reinterpret_cast<char*>(&entry.gene), sizeof(entry.gene));
        in.read(reinterpret_cast<char*>(&entry.weight), sizeof(entry.weight));
        if (!in) throw std::runtime_error("chunk runner: '" + path + "' is truncated");
        if (entry.cell < 1 || entry.cell > h.n_cells || entry.gene < 0 || entry.gene >= h.n_genes) {
            throw std::runtime_error("chunk runner: '" + path +
                                     "' has a bad expected-count entry");
        }
    }
    return out;
}

std::vector<ChunkSegResult> segment_chunks(const std::string& dir,
                                           const ChunkSegOptions& options) {
    ChunkStore store(dir);
    const ChunkStoreMeta& meta = store.meta();
    const auto fits = read_piece_fits(dir);
    if (options.ncv) {
        spdlog::info("Neighborhood composition colors (NCV): every chunk applies the piece's "
                     "shared colour model (fast: the averaging over the chunk's graph; full: the "
                     "projection of its core molecules).");
    }
    if (!meta.chunks.empty()) {
        spdlog::info("Segmenting {} chunk(s) of {} piece(s) in the store '{}', one at a time.",
                     meta.chunks.size(), meta.components.size(), dir);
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
            const auto fit_it = fits.find(chunk.component);
            if (fit_it == fits.end()) {
                throw std::runtime_error("chunk runner: fits.json has no piece " +
                                         std::to_string(chunk.component));
            }
            const ChunkParamsInput params = read_chunk_params(dir, chunk, fit_it->second, options);
            if (options.ncv && (!params.params.ncv || !params.params.ncv->usable()) &&
                !warned_no_ncv) {
                spdlog::warn(
                    "Chunk NCV: the parameters of piece {} carry no usable NCV colour model "
                    "(were the fits run with --ncv-method no?); the .seg files get no "
                    "ncv_color.", chunk.component);
                warned_no_ncv = true;
            }
            const std::uint64_t fingerprint =
                chunk_seg_fingerprint(dir, meta, chunk, params, options);
            const bool has_labels = has_file(chunk_labels_path(dir, chunk.id));

            run_control::set_stage("segmenting chunk " + std::to_string(chunk.id) + "/" +
                                   std::to_string(meta.chunks.size()));

            if (options.resume) {
                std::error_code ec;
                if (fs::is_regular_file(chunk_seg_path(dir, chunk.id), ec)) {
                    try {
                        const ChunkSegMeta seg =
                            read_chunk_seg_meta(chunk_seg_path(dir, chunk.id));
                        if (seg.chunk_id != chunk.id ||
                            seg.n_rows != chunk.core_rows + chunk.halo_rows) {
                            throw std::runtime_error("the file belongs to another chunk");
                        }
                        if (seg.fingerprint != fingerprint) {
                            throw std::runtime_error(
                                "chunk runner: '" + chunk_seg_path(dir, chunk.id) +
                                "' was written with other parameters or another store; run "
                                "without --resume to segment the chunks again");
                        }
                        ChunkSegResult skipped;
                        skipped.chunk_id = chunk.id;
                        skipped.component = chunk.component;
                        skipped.local_id = chunk.local_id;
                        skipped.rows = seg.n_rows;
                        skipped.core_rows = seg.n_core;
                        skipped.n_cells = seg.n_cells;
                        skipped.n_expected = seg.n_expected;
                        skipped.skipped = true;
                        skipped.seg_bytes = seg.file_bytes;
                        skipped.fingerprint = fingerprint;
                        spdlog::info("Chunk {}/{}: finished by an earlier run ({} cells), kept.",
                                     chunk.id, meta.chunks.size(), seg.n_cells);
                        results.push_back(skipped);
                        continue;
                    } catch (const std::exception& e) {
                        if (std::string(e.what()).find("run without --resume") !=
                            std::string::npos) {
                            throw;
                        }
                        spdlog::warn("Chunk {}/{}: the finished file cannot be kept ({}); "
                                     "segmenting the chunk again.",
                                     chunk.id, meta.chunks.size(), e.what());
                    }
                }
            }

            release_free_heap();
            if (options.log) {
                spdlog::info("Chunk {}/{} (piece {}, {} rows: {} core + {} halo): segmenting with "
                             "the piece's parameters ({} initial cells, {}).",
                             chunk.id, meta.chunks.size(), chunk.component,
                             static_cast<std::int64_t>(chunk.core_rows + chunk.halo_rows),
                             chunk.core_rows, chunk.halo_rows, params.n_cells,
                             has_labels ? "MRF cluster labels" : "no molecule clustering");
            }
            bool is_3d = false;
            for (const auto& component : meta.components) {
                if (component.id == chunk.component) is_3d = component.is_3d;
            }
            ChunkSegResult result;
            if (is_3d) {
                result = segment_one<3, NarrowMoleculeIndex>(dir, chunk, params, options,
                                                             fingerprint);
            } else {
                result = segment_one<2, NarrowMoleculeIndex>(dir, chunk, params, options,
                                                             fingerprint);
            }
            if (options.log) {
                const std::int64_t peak = process_peak_rss_bytes();
                spdlog::info("Chunk {}/{}: {} cells, {} expected-count entries; {:.1f} s "
                             "(load {:.1f}, NCV {:.1f}, averaging {:.1f}, segment {:.1f}, "
                             "write {:.1f}); .seg {}{}.",
                             chunk.id, meta.chunks.size(), result.n_cells, result.n_expected,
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
