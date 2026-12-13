#include "baysor/data_loading/chunk_outputs.h"

#include "baysor/data_loading/chunk_runner.h"
#include "baysor/data_loading/chunk_stitch.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/models/cell_stats.h"
#include "baysor/processing/utils/stats.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/reporting/chunk_report.h"
#include "baysor/reporting/component_merge.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/output_stage.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/run_control.h"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace baysor {

namespace {

namespace fs = std::filesystem;

constexpr std::int32_t kFinalVersion = 1;

// ============================================================================
// Binary fragment files
// ============================================================================

constexpr char kCellsMagic[16] = {'B', 'A', 'Y', 'S', 'O', 'R', 'F', 'C',
                                  'E', 'L', 'L', 'S', '\0', '\0', '\0', '\0'};
constexpr std::int64_t kFragmentHeaderBytes = 48;

struct FragmentHeader {
    std::int32_t version = kFinalVersion;
    std::int32_t n_cells = 0;
    std::int32_t n_genes = 0;
    std::int32_t flags = 0;
    std::int64_t entries = 0;
    std::uint64_t fingerprint = 0;
};

std::array<char, kFragmentHeaderBytes> serialise_fragment_header(const char* magic,
                                                                 const FragmentHeader& h) {
    std::array<char, kFragmentHeaderBytes> bytes{};
    std::memcpy(bytes.data(), magic, 16);
    std::size_t off = 16;
    std::memcpy(bytes.data() + off, &h.version, sizeof(h.version)); off += 4;
    std::memcpy(bytes.data() + off, &h.n_cells, sizeof(h.n_cells)); off += 4;
    std::memcpy(bytes.data() + off, &h.n_genes, sizeof(h.n_genes)); off += 4;
    std::memcpy(bytes.data() + off, &h.flags, sizeof(h.flags)); off += 4;
    std::memcpy(bytes.data() + off, &h.entries, sizeof(h.entries)); off += 8;
    std::memcpy(bytes.data() + off, &h.fingerprint, sizeof(h.fingerprint)); off += 8;
    return bytes;
}

FragmentHeader parse_fragment_header(std::ifstream& in, const char* magic, const std::string& path) {
    std::array<char, kFragmentHeaderBytes> bytes{};
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in || std::memcmp(bytes.data(), magic, 16) != 0) {
        throw std::runtime_error("chunk finalize: '" + path + "' is not a fragment file");
    }
    FragmentHeader h;
    std::size_t off = 16;
    std::memcpy(&h.version, bytes.data() + off, sizeof(h.version)); off += 4;
    std::memcpy(&h.n_cells, bytes.data() + off, sizeof(h.n_cells)); off += 4;
    std::memcpy(&h.n_genes, bytes.data() + off, sizeof(h.n_genes)); off += 4;
    std::memcpy(&h.flags, bytes.data() + off, sizeof(h.flags)); off += 4;
    std::memcpy(&h.entries, bytes.data() + off, sizeof(h.entries)); off += 8;
    std::memcpy(&h.fingerprint, bytes.data() + off, sizeof(h.fingerprint)); off += 8;
    if (h.version != kFinalVersion) {
        throw std::runtime_error("chunk finalize: '" + path + "' is of another format version");
    }
    return h;
}

/// A buffered binary writer of a fragment body.
class BinWriter {
public:
    BinWriter(const std::string& path, const char* magic, const FragmentHeader& header)
        : path_(path), tmp_(path + ".tmp") {
        out_.open(tmp_, std::ios::binary | std::ios::trunc);
        if (!out_) throw std::runtime_error("chunk finalize: cannot write '" + tmp_ + "'");
        const auto bytes = serialise_fragment_header(magic, header);
        out_.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        buffer_.reserve(1 << 20);
    }

    template<class T>
    void pod(const T& v) {
        const char* p = reinterpret_cast<const char*>(&v);
        buffer_.insert(buffer_.end(), p, p + sizeof(T));
    }

    void finish() {
        flush();
        out_.flush();
        if (!out_) throw std::runtime_error("chunk finalize: cannot write '" + tmp_ + "'");
        out_.close();
        std::error_code ec;
        fs::rename(tmp_, path_, ec);
        if (ec) {
            fs::remove(tmp_, ec);
            throw std::runtime_error("chunk finalize: cannot rename '" + tmp_ + "' to '" + path_ +
                                     "': " + ec.message());
        }
    }

private:
    void flush() {
        if (buffer_.empty()) return;
        out_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
        buffer_.clear();
        if (!out_) throw std::runtime_error("chunk finalize: cannot write '" + tmp_ + "'");
    }

    std::string path_;
    std::string tmp_;
    std::ofstream out_;
    std::vector<char> buffer_;
};

/// One cell of a `final-<id>.cells` fragment: the cell-stats row plus the QC
/// inputs. `global` is the piece's cell id (1-based).
struct FinalCell {
    std::int32_t global = 0;
    double x = 0, y = 0, z = 0;
    std::int64_t n_transcripts = 0;
    double area = 0, density = 0, elongation = 0;
    double avg_confidence = 0, avg_assignment_confidence = 0;
    double max_cluster_frac = 0, lifespan = 0;
    std::int32_t cluster = 0;
    std::int32_t second_cluster_count = -1;
    std::vector<std::pair<std::int32_t, std::int32_t>> prior_counts;
};

void write_cells_fragment(const std::string& path, const std::vector<FinalCell>& cells,
                          int n_genes, std::uint64_t fingerprint) {
    FragmentHeader header;
    header.n_cells = static_cast<std::int32_t>(cells.size());
    header.n_genes = n_genes;
    header.entries = static_cast<std::int64_t>(cells.size());
    header.fingerprint = fingerprint;
    BinWriter w(path, kCellsMagic, header);
    for (const auto& c : cells) {
        w.pod(c.global);
        w.pod(c.x);
        w.pod(c.y);
        w.pod(c.z);
        w.pod(c.n_transcripts);
        w.pod(c.area);
        w.pod(c.density);
        w.pod(c.elongation);
        w.pod(c.avg_confidence);
        w.pod(c.avg_assignment_confidence);
        w.pod(c.max_cluster_frac);
        w.pod(c.lifespan);
        w.pod(c.cluster);
        w.pod(c.second_cluster_count);
        const std::int32_t n_prior = static_cast<std::int32_t>(c.prior_counts.size());
        w.pod(n_prior);
        for (const auto& [label, count] : c.prior_counts) {
            w.pod(label);
            w.pod(count);
        }
    }
    w.finish();
}

/// Reads the cell records of one `final-<id>.cells` fragment one at a time, so
/// the piece's cell table is never held in memory.
class CellFragmentReader {
public:
    CellFragmentReader(const std::string& path, std::uint64_t fingerprint) : path_(path) {
        in_.open(path, std::ios::binary);
        if (!in_) throw std::runtime_error("chunk finalize: no '" + path + "'");
        header_ = parse_fragment_header(in_, kCellsMagic, path);
        if (header_.fingerprint != fingerprint) {
            throw std::runtime_error("chunk finalize: '" + path + "' belongs to another stitch");
        }
    }

    bool next(FinalCell* cell) {
        if (rows_read_ >= header_.n_cells) return false;
        auto get = [&](void* p, std::size_t n) {
            in_.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
            if (!in_) throw std::runtime_error("chunk finalize: '" + path_ + "' is truncated");
        };
        get(&cell->global, sizeof(cell->global));
        get(&cell->x, sizeof(cell->x));
        get(&cell->y, sizeof(cell->y));
        get(&cell->z, sizeof(cell->z));
        get(&cell->n_transcripts, sizeof(cell->n_transcripts));
        get(&cell->area, sizeof(cell->area));
        get(&cell->density, sizeof(cell->density));
        get(&cell->elongation, sizeof(cell->elongation));
        get(&cell->avg_confidence, sizeof(cell->avg_confidence));
        get(&cell->avg_assignment_confidence, sizeof(cell->avg_assignment_confidence));
        get(&cell->max_cluster_frac, sizeof(cell->max_cluster_frac));
        get(&cell->lifespan, sizeof(cell->lifespan));
        get(&cell->cluster, sizeof(cell->cluster));
        get(&cell->second_cluster_count, sizeof(cell->second_cluster_count));
        std::int32_t n_prior = 0;
        get(&n_prior, sizeof(n_prior));
        if (n_prior < 0 || n_prior > (1 << 20)) {
            throw std::runtime_error("chunk finalize: '" + path_ + "' has a bad cell record");
        }
        cell->prior_counts.resize(static_cast<std::size_t>(n_prior));
        for (auto& [label, count] : cell->prior_counts) {
            get(&label, sizeof(label));
            get(&count, sizeof(count));
        }
        ++rows_read_;
        return true;
    }

    std::int32_t n_cells() const { return header_.n_cells; }

private:
    std::string path_;
    std::ifstream in_;
    FragmentHeader header_;
    std::int32_t rows_read_ = 0;
};

// ============================================================================
// Paths
// ============================================================================

std::string cell_name(std::int32_t cell) {
    return cell > 0 ? "cell_" + std::to_string(cell) : "0";
}

std::string polygon_fragment_path(const std::string& dir, int chunk_id, bool stack, bool parquet) {
    return (fs::path(chunk_final_dir(dir)) /
            ("final-" + std::to_string(chunk_id) + (stack ? ".polygons3d." : ".polygons2d.") +
             (parquet ? "parquet" : "json"))).string();
}

// ============================================================================
// The run output stage for a one-chunk piece
// ============================================================================

template<int N, class IdxT>
OutputStageResult run_output_stage(const ChunkFinalizeOptions& options, MoleculeData& data,
                                   const std::vector<int>& assignment, const std::vector<double>& ac,
                                   const std::vector<int>& cluster_per_molecule,
                                   const std::vector<int>& cluster_per_cell,
                                   const std::vector<int>& lifespan,
                                   const std::optional<AnyCountMatrix>& expected, int n_cells,
                                   const std::map<int, long long>& prior_totals,
                                   std::vector<std::string>& ncv_color) {
    OutputStageInputs in;
    in.data = &data;
    in.assignment = &assignment;
    in.assignment_confidence = &ac;
    in.cluster_per_molecule = &cluster_per_molecule;
    in.cluster_per_cell = &cluster_per_cell;
    in.cell_lifespan = &lifespan;
    in.ncv_color = &ncv_color;
    in.expected_counts = &expected;
    in.n_cells = n_cells;
    in.n_cell_names = n_cells;
    in.prior_totals = &prior_totals;
    in.output_style = options.output_style;
    in.polygon_format = options.polygon_format;
    in.count_matrix_format = options.count_matrix_format;
    in.paths = &options.paths;
    in.max_z_slices = options.max_z_slices;
    in.polygon_style = options.polygon_style;
    in.plot = options.plot;
    return write_output_stage<N, IdxT>(in);
}

int run_output_stage_dispatch(const ChunkFinalizeOptions& options, MoleculeData& data,
                              const std::vector<int>& assignment, const std::vector<double>& ac,
                              const std::vector<int>& cluster_per_molecule,
                              const std::vector<int>& cluster_per_cell,
                              const std::vector<int>& lifespan,
                              const std::optional<AnyCountMatrix>& expected, int n_cells,
                              const std::map<int, long long>& prior_totals,
                              std::vector<std::string>& ncv_color,
                              OutputStageResult* stage_out = nullptr) {
    auto finish = [&](OutputStageResult&& stage) {
        const int failures = stage.n_optional_failures;
        if (stage_out) *stage_out = std::move(stage);
        return failures;
    };
    if (data.is_3d()) {
        OutputStageResult stage = run_output_stage<3, NarrowMoleculeIndex>(
            options, data, assignment, ac, cluster_per_molecule, cluster_per_cell,
            lifespan, expected, n_cells, prior_totals, ncv_color);
        return finish(std::move(stage));
    }
    OutputStageResult stage = run_output_stage<2, NarrowMoleculeIndex>(
        options, data, assignment, ac, cluster_per_molecule, cluster_per_cell,
        lifespan, expected, n_cells, prior_totals, ncv_color);
    return finish(std::move(stage));
}

/// A piece of one chunk: write today's outputs from the chunk's stored
/// molecules. Returns false when the stitch's map is not the identity (the
/// fragment path then handles the piece).
bool finalize_direct(const std::string& dir, const ChunkStoreMeta& meta,
                     const ChunkStoreComponent& piece, const ChunkStoreChunk& chunk,
                     std::uint64_t stitch_fingerprint, const ChunkFinalizeOptions& options,
                     ChunkFinalizeResult* result) {
    MoleculeData data = ChunkStore(dir).load_chunk(chunk.id);
    const ChunkSegFile seg = read_chunk_seg(chunk_seg_path(dir, chunk.id));
    const std::vector<std::int32_t> fin =
        read_chunk_fin(dir, chunk.id, seg.n_rows, stitch_fingerprint);
    const std::vector<std::int32_t> map =
        read_chunk_map(dir, chunk.id, seg.n_cells, stitch_fingerprint);
    if (static_cast<std::int64_t>(fin.size()) != data.n_molecules()) return false;
    for (int ci = 0; ci < seg.n_cells; ++ci) {
        if (map[static_cast<std::size_t>(ci)] != ci + 1) return false;
    }
    for (const auto& mol : seg.molecules) {
        if (mol.core == 0) return false;
    }
    std::vector<int> assignment(fin.begin(), fin.end());
    std::vector<double> ac(fin.size(), 0.0);
    for (std::size_t i = 0; i < ac.size(); ++i) ac[i] = seg.molecules[i].assignment_confidence;
    std::vector<int> mol_cluster;
    if (seg.has_cluster()) {
        mol_cluster.resize(fin.size());
        for (std::size_t i = 0; i < fin.size(); ++i) mol_cluster[i] = seg.molecules[i].cluster;
    } else {
        mol_cluster = data.cluster;
    }
    std::vector<int> cluster_per_cell;
    if (seg.has_cell_cluster()) {
        cluster_per_cell.resize(static_cast<std::size_t>(seg.n_cells));
        for (int ci = 0; ci < seg.n_cells; ++ci) {
            cluster_per_cell[static_cast<std::size_t>(ci)] =
                seg.cells[static_cast<std::size_t>(ci)].cluster;
        }
    }
    std::vector<int> lifespan;
    if ((seg.flags & kSegHasLifespan) != 0) {
        lifespan.resize(static_cast<std::size_t>(seg.n_cells));
        for (int ci = 0; ci < seg.n_cells; ++ci) {
            lifespan[static_cast<std::size_t>(ci)] = static_cast<int>(
                std::llround(seg.cells[static_cast<std::size_t>(ci)].lifespan));
        }
    }
    // The molecule table's confidence is the noise posterior, which the .seg
    // stores (the store's own confidence column is the input's).
    data.confidence.resize(fin.size());
    for (std::size_t i = 0; i < fin.size(); ++i) data.confidence[i] = seg.molecules[i].confidence;
    std::optional<AnyCountMatrix> expected;
    if (seg.has_expected_counts()) {
        std::vector<Eigen::Triplet<float, std::int64_t>> triplets;
        triplets.reserve(seg.expected.size());
        for (const auto& e : seg.expected) triplets.emplace_back(e.cell - 1, e.gene, e.weight);
        CountMatrix matrix(seg.n_cells, seg.n_genes);
        matrix.setFromTriplets(triplets.begin(), triplets.end());
        expected = AnyCountMatrix(matrix);
    }
    std::map<int, long long> prior_totals;
    for (std::size_t i = 0; i < data.prior_segmentation.size(); ++i) {
        if (seg.molecules[i].core && data.prior_segmentation[i] > 0) {
            prior_totals[data.prior_segmentation[i]]++;
        }
    }
    // The NCV colours the chunk projected with the piece's model (the
    // monolith's colours for a one-chunk piece); none without a model.
    std::vector<std::string> ncv_color;
    if ((seg.flags & kSegHasNcv) != 0) {
        ncv_color.reserve(seg.molecules.size());
        for (const auto& mol : seg.molecules) {
            ncv_color.emplace_back(mol.ncv_color.data(), mol.ncv_color.size());
        }
    }
    spdlog::info("Piece {}: one chunk, {} molecules, {} cells; writing today's outputs.",
                 chunk.component, format_count(static_cast<std::int64_t>(data.n_molecules())),
                 seg.n_cells);
    OutputStageResult stage;
    result->n_optional_failures = run_output_stage_dispatch(
        options, data, assignment, ac, mol_cluster, cluster_per_cell, lifespan, expected,
        seg.n_cells, prior_totals, ncv_color, &stage);
    if (options.plot) {
        try {
            // The outlines as a sidecar, like a cut piece's finalisation: the
            // report streams it and never reads the summary's polygon block.
            write_chunk_outlines(chunk_outline_path(dir, chunk.id), stage.polygons);
            const std::vector<double> distances = chunk_phase1_distances(dir, chunk.id);
            // Sampled like a cut piece's summary (the run's stride and the manifold's extra
            // rows), so that the report's weights are the same for every piece.
            write_chunk_report_summary_direct(
                chunk_report_summary_path(dir, chunk.id), chunk.id, chunk.component, chunk.local_id,
                piece, data, seg, fin, stage.cell_stats, stage.cell_stat_col_names, stage.polygons,
                stage.qc_summary, distances, options.report_sample_stride,
                options.report_extra_rows);
        } catch (const std::exception& e) {
            spdlog::warn("Piece {}: cannot write the chunk report summary: {}", chunk.component,
                         e.what());
        }
    }
    result->n_cells = seg.n_cells;
    result->molecules = data.n_molecules();
    result->noise_molecules = static_cast<std::int64_t>(
        std::count(fin.begin(), fin.end(), std::int32_t{0}));
    result->qc_summary = stage.qc_summary;
    result->direct = true;
    return true;
}

// ============================================================================
// One chunk of a multi-chunk piece: the fragments
// ============================================================================

/// The fingerprint shared by every chunk of a piece's finalisation (the
/// stitch and the output options): a merge refuses fragments of another run.
std::uint64_t piece_final_fingerprint(std::uint64_t stitch_fingerprint,
                                      const ChunkFinalizeOptions& options) {
    Hasher64 hasher;
    hasher.update_string("baysor-chunk-final");
    hasher.update(&kFinalVersion, sizeof(kFinalVersion));
    hasher.update(&stitch_fingerprint, sizeof(stitch_fingerprint));
    const std::int32_t style = static_cast<std::int32_t>(options.output_style);
    hasher.update(&style, sizeof(style));
    hasher.update_string(options.polygon_format);
    const std::int32_t slices = options.max_z_slices;
    hasher.update(&slices, sizeof(slices));
    const std::int32_t poly_style = static_cast<std::int32_t>(options.polygon_style);
    hasher.update(&poly_style, sizeof(poly_style));
    return hasher.digest();
}

std::uint64_t final_fingerprint(std::uint64_t stitch_fingerprint, const ChunkSegMeta& seg,
                                int chunk_id, const ChunkFinalizeOptions& options) {
    Hasher64 hasher;
    hasher.update_string("baysor-chunk-fragment");
    const std::uint64_t piece = piece_final_fingerprint(stitch_fingerprint, options);
    hasher.update(&piece, sizeof(piece));
    hasher.update(&seg.fingerprint, sizeof(seg.fingerprint));
    hasher.update(&chunk_id, sizeof(chunk_id));
    return hasher.digest();
}

/// CHUNKOUT-3: the z layers of a 3D piece, so that every chunk bins its rows by the same
/// breaks. Empty when the piece has at most `max_z_slices` distinct z values (the chunks then
/// name a layer by its value, as the monolith does); otherwise the `max_z_slices + 1` breaks
/// the monolith derives from the clip quantiles of the piece's z values. The quantiles are
/// exact and need no more than a 2^20-bin histogram and the distinct values of its two bins
/// (three streaming passes over the core rows).
std::vector<double> piece_z_breaks(const std::string& dir, const std::vector<int>& chunk_ids,
                                   int max_z_slices) {
    const auto for_each_z = [&](const std::function<void(double)>& fn) {
        for (int id : chunk_ids) {
            ChunkRowStream rows((fs::path(dir) / ("chunk-" + std::to_string(id) + ".mol")).string());
            while (rows.next()) {
                if (rows.row().core) fn(rows.row().z);
            }
        }
    };
    std::set<double> distinct;
    double z_min = std::numeric_limits<double>::infinity(), z_max = -z_min;
    std::int64_t n = 0;
    for_each_z([&](double z) {
        ++n;
        z_min = std::min(z_min, z);
        z_max = std::max(z_max, z);
        if (static_cast<int>(distinct.size()) <= max_z_slices) distinct.insert(z);
    });
    if (static_cast<int>(distinct.size()) <= max_z_slices) return {};

    const double clip = std::min(1.0 / max_z_slices / 4.0, 0.025);
    const QuantileInterpolation lo_q = quantile_interpolation(n, clip);
    const QuantileInterpolation hi_q = quantile_interpolation(n, 1.0 - clip);
    // The order statistics needed: lo_q.lo/hi and hi_q.lo/hi (0-based ranks).
    constexpr std::int64_t kBins = std::int64_t{1} << 20;
    const double width = (z_max - z_min) / static_cast<double>(kBins);
    const auto bin_of = [&](double z) {
        return width > 0 ? std::min<std::int64_t>(kBins - 1,
                   static_cast<std::int64_t>((z - z_min) / width)) : std::int64_t{0};
    };
    std::vector<std::int64_t> counts(static_cast<std::size_t>(kBins), 0);
    for_each_z([&](double z) { ++counts[static_cast<std::size_t>(bin_of(z))]; });
    const std::array<std::int64_t, 4> ranks{lo_q.lo, lo_q.hi, hi_q.lo, hi_q.hi};
    std::array<std::int64_t, 4> rank_bin{}, below{};
    for (std::size_t k = 0; k < ranks.size(); ++k) {
        std::int64_t seen = 0, b = 0;
        while (b < kBins - 1 && seen + counts[static_cast<std::size_t>(b)] <= ranks[k]) {
            seen += counts[static_cast<std::size_t>(b++)];
        }
        rank_bin[k] = b;
        below[k] = seen;
    }
    // The distinct values (with their multiplicities) of the bins that hold the ranks.
    std::map<double, std::int64_t> in_bins;
    for_each_z([&](double z) {
        const std::int64_t b = bin_of(z);
        for (std::size_t k = 0; k < ranks.size(); ++k) {
            if (b == rank_bin[k]) { ++in_bins[z]; return; }
        }
    });
    const auto order_statistic = [&](std::size_t k) {
        std::int64_t seen = below[k];
        for (const auto& [z, count] : in_bins) {
            if (bin_of(z) != rank_bin[k]) continue;
            seen += count;
            if (seen > ranks[k]) return z;
        }
        throw std::runtime_error("chunk finalize: the z quantile of the piece was not found");
    };
    const auto interpolate = [&](const QuantileInterpolation& q, std::size_t k) {
        const double lo = order_statistic(k);
        return q.lo == q.hi ? lo : lo * (1.0 - q.frac) + order_statistic(k + 1) * q.frac;
    };
    const double lo = interpolate(lo_q, 0);
    const double hi = interpolate(hi_q, 2);
    std::vector<double> breaks(static_cast<std::size_t>(max_z_slices) + 1, lo);
    const double step = (hi - lo) / max_z_slices;
    for (int i = 0; i <= max_z_slices; ++i) breaks[static_cast<std::size_t>(i)] = lo + step * i;
    return breaks;
}

struct FinalChunkStats {
    std::int64_t assigned_rows = 0;
    std::int64_t noise_rows = 0;
    std::map<int, long long> prior_totals;
};

FinalChunkStats finalize_one_chunk(const std::string& dir, const ChunkStoreChunk& chunk,
                                   int n_genes, int n_chunks, std::uint64_t stitch_fingerprint,
                                   const ChunkFinalizeOptions& options,
                                   const std::vector<double>& z_breaks,
                                   ChunkFinalizeChunk* out) {
    const auto t0 = std::chrono::steady_clock::now();
    const ChunkSegMeta seg_meta = read_chunk_seg_meta(chunk_seg_path(dir, chunk.id));
    const std::uint64_t fingerprint =
        final_fingerprint(stitch_fingerprint, seg_meta, chunk.id, options);
    out->chunk_id = chunk.id;
    out->rows = seg_meta.n_rows;
    out->local_cells = seg_meta.n_cells;
    const std::string marker = chunk_final_marker_path(dir, chunk.id);
    if (options.resume && fs::exists(marker)) {
        try {
            std::ifstream f(marker);
            const nlohmann::json j = nlohmann::json::parse(f);
            // A chunk finalised without --plot has no outline sidecar: a resumed run with --plot
            // finalises it again.
            if (j.value("fingerprint", std::uint64_t{0}) == fingerprint &&
                fs::exists(chunk_final_cells_path(dir, chunk.id)) && j.value("polygons", true) &&
                (!options.plot || fs::exists(chunk_outline_path(dir, chunk.id)))) {
                out->skipped = true;
                if (options.log) {
                    spdlog::info("Chunk {}/{}: finalised by an earlier run ({} cells), kept.",
                                 chunk.local_id, n_chunks, j.value("n_kept", 0));
                }
                out->n_kept = j.value("n_kept", 0);
                out->first_cell = j.value("first_cell", std::int32_t{0});
                out->counts = j.value("counts", std::int64_t{0});
                out->expected = j.value("expected", std::int64_t{0});
                FinalChunkStats stats;
                stats.assigned_rows = j.value("assigned_rows", std::int64_t{0});
                stats.noise_rows = j.value("noise_rows", std::int64_t{0});
                // The object must outlive its items() view.
                const nlohmann::json prior = j.value("prior_totals", nlohmann::json::object());
                for (const auto& [key, value] : prior.items()) {
                    stats.prior_totals[std::stoi(key)] = value.get<long long>();
                }
                return stats;
            }
        } catch (const std::exception& e) {
            if (options.log) {
                spdlog::warn("Chunk {}/{}: the finalisation marker cannot be kept ({}); the chunk "
                             "is finalised again.", chunk.local_id, n_chunks, e.what());
            }
        }
    }
    if (options.log) {
        spdlog::info("Chunk {}/{} of piece {}: finalising {} rows ({} cells)...", chunk.local_id,
                     n_chunks, chunk.component, format_count(seg_meta.n_rows), seg_meta.n_cells);
    }
    // What the per-chunk finalisation cost, step by step: the log line below is
    // the only place the split of a chunk's seconds is visible.
    double t_load = 0, t_rows = 0, t_cells = 0, t_counts = 0, t_expected = 0, t_polygons = 0;
    auto since = [](std::chrono::steady_clock::time_point from) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
    };
    auto mark = std::chrono::steady_clock::now();
    MoleculeData data = ChunkStore(dir).load_chunk(chunk.id);
    ChunkSegFile seg = read_chunk_seg(chunk_seg_path(dir, chunk.id));
    const std::vector<std::int32_t> fin =
        read_chunk_fin(dir, chunk.id, seg.n_rows, stitch_fingerprint);
    const std::vector<std::int32_t> map =
        read_chunk_map(dir, chunk.id, seg.n_cells, stitch_fingerprint);
    // The cell stats read the noise posterior of every molecule; the store's
    // own confidence column is the input's.
    data.confidence.resize(fin.size());
    for (std::size_t i = 0; i < fin.size(); ++i) data.confidence[i] = seg.molecules[i].confidence;
    t_load = since(mark);
    mark = std::chrono::steady_clock::now();

    // The cells this chunk keeps: the kept versions that are its local cells.
    // Their global ids are consecutive.
    std::vector<int> kept_local;
    int g_first = 0;
    for (int ci = 0; ci < seg.n_cells; ++ci) {
        const std::int32_t g = map[static_cast<std::size_t>(ci)];
        if (g <= 0) continue;
        if (kept_local.empty()) g_first = g;
        else if (g != g_first + static_cast<int>(kept_local.size())) {
            throw std::runtime_error("chunk finalize: the kept cells of chunk " +
                                     std::to_string(chunk.id) + " are not consecutive");
        }
        kept_local.push_back(ci + 1);
    }
    const int m = static_cast<int>(kept_local.size());
    out->n_kept = m;
    if (m == 0) {
        throw std::runtime_error("chunk finalize: chunk " + std::to_string(chunk.id) +
                                 " keeps no cell");
    }
    const std::int32_t g_last = g_first + m - 1;

    std::vector<std::vector<NarrowMoleculeIndex>> ids_by_cell(static_cast<std::size_t>(m));
    std::vector<double> ac(fin.size(), 0.0);
    std::vector<int> mol_cluster(fin.size(), 0);
    const bool has_mol_cluster = seg.has_cluster();
    for (std::size_t i = 0; i < fin.size(); ++i) {
        ac[i] = seg.molecules[i].assignment_confidence;
        mol_cluster[i] = has_mol_cluster ? seg.molecules[i].cluster : 0;
        const std::int32_t g = fin[i];
        if (g >= g_first && g <= g_last) {
            ids_by_cell[static_cast<std::size_t>(g - g_first)].push_back(
                static_cast<NarrowMoleculeIndex>(i));
        }
    }
    for (int i = 0; i < m; ++i) {
        if (ids_by_cell[static_cast<std::size_t>(i)].empty()) {
            throw std::runtime_error("chunk finalize: cell " + std::to_string(g_first + i) +
                                     " kept by chunk " + std::to_string(chunk.id) +
                                     " has no molecule");
        }
    }
    if (!has_mol_cluster && !data.cluster.empty()) mol_cluster = data.cluster;
    std::vector<int> cluster_per_cell(static_cast<std::size_t>(m), 0);
    std::vector<int> lifespan(static_cast<std::size_t>(m), 0);
    const bool has_lifespan = (seg.flags & kSegHasLifespan) != 0;
    const bool has_cell_cluster = seg.has_cell_cluster();
    for (int i = 0; i < m; ++i) {
        const ChunkSegCell& cell =
            seg.cells[static_cast<std::size_t>(kept_local[static_cast<std::size_t>(i)] - 1)];
        cluster_per_cell[static_cast<std::size_t>(i)] = has_cell_cluster ? cell.cluster : 0;
        lifespan[static_cast<std::size_t>(i)] =
            has_lifespan ? static_cast<int>(std::llround(cell.lifespan)) : 0;
    }
    t_rows = since(mark);
    mark = std::chrono::steady_clock::now();
    std::vector<CellStatsRow> rows = compute_cell_stats_rows<NarrowMoleculeIndex>(
        data, ids_by_cell, &ac, mol_cluster,
        has_cell_cluster ? cluster_per_cell : std::vector<int>(),
        has_lifespan ? lifespan : std::vector<int>());

    // The cell fragment.
    std::vector<FinalCell> cells(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i) {
        const CellStatsRow& row = rows[static_cast<std::size_t>(i)];
        FinalCell& cell = cells[static_cast<std::size_t>(i)];
        cell.global = g_first + i;
        cell.x = row.x;
        cell.y = row.y;
        cell.z = row.z;
        cell.n_transcripts = row.n_transcripts;
        cell.area = row.area;
        cell.density = row.density;
        cell.elongation = row.elongation;
        cell.avg_confidence = row.avg_confidence;
        cell.avg_assignment_confidence = row.avg_assignment_confidence;
        cell.max_cluster_frac = row.max_cluster_frac;
        cell.lifespan = row.lifespan;
        cell.cluster = has_cell_cluster
            ? seg.cells[static_cast<std::size_t>(kept_local[static_cast<std::size_t>(i)] - 1)].cluster
            : 0;
        cell.second_cluster_count = row.second_cluster_count;
        for (const auto& [label, count] : row.prior_counts) {
            cell.prior_counts.emplace_back(static_cast<std::int32_t>(label),
                                           static_cast<std::int32_t>(count));
        }
        std::sort(cell.prior_counts.begin(), cell.prior_counts.end());
    }
    write_cells_fragment(chunk_final_cells_path(dir, chunk.id), cells, n_genes, fingerprint);
    t_cells = since(mark);
    mark = std::chrono::steady_clock::now();

    // The count matrix rows of the cells this chunk keeps: only their sizes are
    // recorded here. The rows themselves are written once, straight from the
    // chunk streams, after every chunk has told the piece how many non-zeros
    // its matrix has (chunk_counts_rows below).
    std::int64_t count_entries = 0;
    for (int i = 0; i < m; ++i) {
        std::unordered_map<std::int32_t, float> counts;
        for (const NarrowMoleculeIndex mol : ids_by_cell[static_cast<std::size_t>(i)]) {
            const int g = data.gene[static_cast<std::size_t>(mol)];
            if (g > 0 && g <= n_genes) counts[g - 1] += 1.0f;
        }
        count_entries += static_cast<std::int64_t>(counts.size());
    }
    out->counts = count_entries;
    t_counts = since(mark);
    mark = std::chrono::steady_clock::now();

    // The expected rows of the versions this chunk keeps, one gene row at a
    // time (only their sizes are recorded).
    std::int64_t expected_entries = 0;
    if (seg.has_expected_counts()) {
        std::size_t at = 0;
        std::map<std::int32_t, float> merged;
        for (int ci = 0; ci < seg.n_cells; ++ci) {
            merged.clear();
            while (at < seg.expected.size() &&
                   seg.expected[at].cell == static_cast<std::int32_t>(ci + 1)) {
                merged[seg.expected[at].gene] += seg.expected[at].weight;
                ++at;
            }
            if (map[static_cast<std::size_t>(ci)] <= 0) continue;
            expected_entries += static_cast<std::int64_t>(merged.size());
        }
    }
    out->expected = expected_entries;
    out->first_cell = g_first;
    t_expected = since(mark);
    mark = std::chrono::steady_clock::now();

    FinalChunkStats stats;
    for (std::size_t i = 0; i < fin.size(); ++i) {
        if (!seg.molecules[i].core) continue;
        if (fin[i] > 0) ++stats.assigned_rows;
        else ++stats.noise_rows;
        if (data.prior_segmentation.size() > i && data.prior_segmentation[i] > 0) {
            stats.prior_totals[data.prior_segmentation[i]]++;
        }
    }

    // The polygons need only the positions and the final labels: release the
    // rest of the chunk first (the polygon tracing is the stage's peak).
    const bool is_3d = data.is_3d();
    const Eigen::MatrixXd pos = data.position_matrix();
    data = MoleculeData();
    seg = ChunkSegFile();
    std::vector<std::vector<NarrowMoleculeIndex>>().swap(ids_by_cell);
    std::vector<double>().swap(ac);
    std::vector<int>().swap(mol_cluster);
    std::vector<CellStatsRow>().swap(rows);
    std::vector<FinalCell>().swap(cells);
    release_free_heap();

    // The polygons of the cells this chunk keeps. Molecules with another
    // chunk's kept cell are left out of the hulls here.
    std::vector<int> poly_assign(fin.size(), 0);
    for (std::size_t i = 0; i < fin.size(); ++i) {
        if (fin[i] >= g_first && fin[i] <= g_last) poly_assign[i] = fin[i];
    }
    const bool parquet = options.output_style == OutputStyle::Parquet;
    if (parquet || options.polygon_format != "none" || options.plot) {
        // An optional stage like the monolith's: a failure is logged and the piece's other
        // outputs are written; the marker then says so, and --resume traces the polygons of
        // the chunk again.
        const bool polygons_ok = run_optional_output_stage(
            "polygons", "cell polygons", "The polygon files are not written.", [&]() {
        std::vector<std::string> cell_names(static_cast<std::size_t>(g_last));
        for (int g = 1; g <= g_last; ++g) {
            cell_names[static_cast<std::size_t>(g - 1)] = "cell_" + std::to_string(g);
        }
        auto polys = boundary_polygons_auto<NarrowMoleculeIndex>(
            pos, poly_assign, /*estimate_per_z=*/is_3d, &cell_names, /*verbose=*/false,
            options.max_z_slices, options.polygon_style,
            z_breaks.empty() ? nullptr : &z_breaks);
        OutputPaths frag;
        frag.polygons_2d = polygon_fragment_path(dir, chunk.id, /*stack=*/false, parquet);
        frag.polygons_3d = polygon_fragment_path(dir, chunk.id, /*stack=*/true, parquet);
        if (parquet) {
            if (is_3d) save_polygon_stack_geoparquet(polys.second, frag);
            else save_polygons_geoparquet(polys.first, frag.polygons_2d);
        } else if (is_3d) {
            save_polygon_stack_geojson(polys.second, frag, options.polygon_format);
        } else {
            save_polygons_geojson(polys.first, frag.polygons_2d, options.polygon_format);
        }
        // The report's outlines: a compact per-chunk sidecar, so that the
        // report stage merges chunk outlines instead of parsing a whole
        // piece's GeoJSON (and it does not depend on the output style).
        if (options.plot) {
            try {
                write_chunk_outlines(chunk_outline_path(dir, chunk.id), polys.first);
            } catch (const std::exception& e) {
                spdlog::warn("Chunk {}: cannot write the report outlines: {}", chunk.id, e.what());
            }
        }
            });
        out->polygons_failed = !polygons_ok;
    }

    t_polygons = since(mark);
    nlohmann::json marker_json = {
        {"fingerprint", fingerprint},
        {"piece_fingerprint", piece_final_fingerprint(stitch_fingerprint, options)},
        {"chunk", chunk.id},
        {"local_id", chunk.local_id},
        {"polygons", !out->polygons_failed},
        {"n_kept", m},
        {"first_cell", g_first},
        {"last_cell", g_last},
        {"counts", out->counts},
        {"expected", out->expected},
        {"assigned_rows", stats.assigned_rows},
        {"noise_rows", stats.noise_rows},
        {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()},
        {"prior_totals", nlohmann::json::object()},
    };
    for (const auto& [label, count] : stats.prior_totals) {
        marker_json["prior_totals"][std::to_string(label)] = count;
    }
    write_text_file_atomically(marker, marker_json.dump(2) + "\n");
    if (options.log) {
        spdlog::info("Chunk {}/{}: kept {} cells, {} count entries, {} expected entries ({:.1f} s: "
                     "load {:.1f}, rows {:.1f}, cells {:.1f}, counts {:.1f}, expected {:.1f}, "
                     "polygons {:.1f}).",
                     chunk.local_id, n_chunks, m, format_count(out->counts),
                     format_count(out->expected),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     t_load, t_rows, t_cells, t_counts, t_expected, t_polygons);
    }
    return stats;
}

// ============================================================================
// The piece's files from the fragments
// ============================================================================

/// A buffered stream of the int32 genes of one `chunk-<id>.gene` file: the
/// store's gene column in the store's row order.
class GeneStream {
public:
    explicit GeneStream(const std::string& path) {
        in_.open(path, std::ios::binary);
        if (!in_) throw std::runtime_error("chunk finalize: no '" + path + "'");
        std::array<char, kChunkGeneHeaderBytes> header{};
        in_.read(header.data(), static_cast<std::streamsize>(header.size()));
        std::int32_t version = 0;
        std::memcpy(&version, header.data() + sizeof(kChunkGeneMagic), sizeof(version));
        std::memcpy(&rows_, header.data() + sizeof(kChunkGeneMagic) + sizeof(version),
                    sizeof(rows_));
        if (!in_ || std::memcmp(header.data(), kChunkGeneMagic, sizeof(kChunkGeneMagic)) != 0 ||
            version != kChunkGeneVersion || rows_ < 0) {
            throw std::runtime_error("chunk finalize: '" + path +
                                     "' is not a gene side file");
        }
        buffer_.resize(kBlock);
    }
    /// The next gene, or false after the last row (the row count is the
    /// header's).
    bool next(std::int32_t* gene) {
        if (at_ >= size_) {
            if (read_ >= rows_) return false;
            fill();
        }
        *gene = buffer_[at_++];
        return true;
    }
    std::int64_t rows() const { return rows_; }

private:
    void fill() {
        const std::size_t want = static_cast<std::size_t>(std::min<std::int64_t>(
            static_cast<std::int64_t>(kBlock), rows_ - read_));
        in_.read(reinterpret_cast<char*>(buffer_.data()),
                 static_cast<std::streamsize>(want * sizeof(std::int32_t)));
        size_ = static_cast<std::size_t>(in_.gcount()) / sizeof(std::int32_t);
        at_ = 0;
        read_ += static_cast<std::int64_t>(size_);
        if (size_ == 0) throw std::runtime_error("chunk finalize: a .gene file is truncated");
    }

    static constexpr std::size_t kBlock = 1 << 18;
    std::ifstream in_;
    std::vector<std::int32_t> buffer_;
    std::int64_t rows_ = 0;
    std::int64_t read_ = 0;
    std::size_t at_ = 0;
    std::size_t size_ = 0;
};

/// The core rows of every chunk of a piece in input row order.
class MoleculeTableStream {
public:
    MoleculeTableStream(const std::string& dir, const std::vector<int>& chunk_ids) {
        for (int id : chunk_ids) {
            Stream s;
            s.chunk_id = id;
            s.rows = std::make_unique<ChunkRowStream>(
                (fs::path(dir) / ("chunk-" + std::to_string(id) + ".mol")).string());
            s.seg = std::make_unique<ChunkSegMoleculeStream>(chunk_seg_path(dir, id));
            s.fin = std::make_unique<ChunkFinStream>(chunk_fin_path(dir, id));
            if (!advance(s)) continue;
            heap_.push(HeapItem{s.rows->row().input_row, static_cast<int>(streams_.size())});
            streams_.push_back(std::move(s));
        }
    }

    /// The next core row; false at the end. `row()`/`seg()` are its values
    /// (the stream advances behind them).
    bool next() {
        if (heap_.empty()) return false;
        const int c = heap_.top().stream;
        heap_.pop();
        Stream& s = streams_[static_cast<std::size_t>(c)];
        current_row_ = s.rows->row();
        current_seg_ = s.seg->row();
        current_cell_ = s.cell;
        current_chunk_ = s.chunk_id;
        const bool more = advance(s);
        if (more) heap_.push(HeapItem{s.rows->row().input_row, c});
        return true;
    }

    const ChunkStoreRow& row() const { return current_row_; }
    const ChunkSegMolecule& seg() const { return current_seg_; }
    std::int32_t cell() const { return current_cell_; }
    int chunk_id() const { return current_chunk_; }

private:
    struct Stream {
        int chunk_id = 0;
        std::unique_ptr<ChunkRowStream> rows;
        std::unique_ptr<ChunkSegMoleculeStream> seg;
        std::unique_ptr<ChunkFinStream> fin;
        std::int32_t cell = 0;
    };
    struct HeapItem {
        std::int64_t key = 0;
        int stream = 0;
        bool operator>(const HeapItem& o) const { return key > o.key; }
    };

    static bool advance(Stream& s) {
        while (s.rows->next()) {
            if (!s.seg->next()) throw std::runtime_error("chunk finalize: a .seg file is truncated");
            s.cell = s.fin->next();
            if (s.rows->row().core) return true;
        }
        return false;
    }

    std::vector<Stream> streams_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap_;
    ChunkStoreRow current_row_;
    ChunkSegMolecule current_seg_;
    std::int32_t current_cell_ = 0;
    int current_chunk_ = 0;
};

/// A streaming molecule-table writer (CSV or Parquet).
class MoleculeTableWriter {
public:
    virtual ~MoleculeTableWriter() = default;
    virtual void add(std::int32_t cell, int gene, double x, double y, double z, double confidence,
                     int cluster, const std::array<char, 7>& color, double ac,
                     std::uint64_t transcript_id, std::int32_t prior) = 0;
    virtual void finish() = 0;
};

class CsvMoleculeWriter : public MoleculeTableWriter {
public:
    CsvMoleculeWriter(const std::string& path, const std::vector<std::string>& genes, bool has_z,
                      bool has_cluster, bool has_color, bool has_ac, bool has_tid,
                      bool has_prior)
        : path_(path), genes_(genes), has_z_(has_z), has_cluster_(has_cluster),
          has_color_(has_color), has_ac_(has_ac), has_tid_(has_tid), has_prior_(has_prior) {
        tmp_ = path + ".tmp";
        out_.open(tmp_, std::ios::binary);
        if (!out_) throw std::runtime_error("chunk finalize: cannot write '" + tmp_ + "'");
        if (has_tid_) out_ << "transcript_id,";
        out_ << "cell,gene,x,y";
        if (has_z_) out_ << ",z";
        out_ << ",confidence";
        if (has_cluster_) out_ << ",cluster";
        if (has_color_) out_ << ",ncv_color";
        if (has_ac_) out_ << ",assignment_confidence";
        if (has_prior_) out_ << ",prior_segmentation";
        out_ << ",is_noise\n";
    }

    void add(std::int32_t cell, int gene, double x, double y, double z, double confidence,
             int cluster, const std::array<char, 7>& color, double ac,
             std::uint64_t transcript_id, std::int32_t prior) override {
        const std::string name = (gene > 0 && gene <= static_cast<int>(genes_.size()))
                                     ? genes_[static_cast<std::size_t>(gene - 1)]
                                     : std::to_string(gene);
        if (has_tid_) out_ << transcript_id << ',';
        out_ << cell_name(cell) << ',' << name << ',' << x << ',' << y;
        if (has_z_) out_ << ',' << z;
        out_ << ',' << confidence;
        if (has_cluster_) out_ << ',' << cluster;
        if (has_color_) out_ << ',' << std::string_view(color.data(), color.size());
        if (has_ac_) out_ << ',' << ac;
        if (has_prior_) out_ << ',' << prior;
        if (has_tid_) out_ << ',' << (cell == 0 ? "true" : "false") << '\n';
        else out_ << ',' << (cell == 0 ? 1 : 0) << '\n';
    }

    void finish() override {
        out_.flush();
        if (!out_) throw std::runtime_error("chunk finalize: cannot write '" + tmp_ + "'");
        out_.close();
        std::error_code ec;
        fs::rename(tmp_, path_, ec);
        if (ec) throw std::runtime_error("chunk finalize: cannot rename '" + tmp_ + "'");
    }

private:
    std::string path_;
    std::string tmp_;
    const std::vector<std::string>& genes_;
    bool has_z_ = false;
    bool has_cluster_ = false;
    bool has_color_ = false;
    bool has_ac_ = false;
    bool has_tid_ = false;
    bool has_prior_ = false;
    std::ofstream out_;
};

class ParquetMoleculeWriter : public MoleculeTableWriter {
public:
    ParquetMoleculeWriter(const std::string& path, const std::vector<std::string>& genes, bool has_z,
                          bool has_cluster, bool has_color, bool has_ac, bool has_tid,
                          bool has_prior)
        : path_(path), genes_(genes), has_z_(has_z), has_cluster_(has_cluster),
          has_color_(has_color), has_ac_(has_ac), has_tid_(has_tid), has_prior_(has_prior) {
        std::vector<std::shared_ptr<arrow::Field>> fields;
        if (has_tid_) fields.push_back(arrow::field("transcript_id", arrow::uint64()));
        fields.push_back(arrow::field("cell", arrow::utf8()));
        fields.push_back(arrow::field("gene", arrow::utf8()));
        fields.push_back(arrow::field("x", arrow::float64()));
        fields.push_back(arrow::field("y", arrow::float64()));
        if (has_z_) fields.push_back(arrow::field("z", arrow::float64()));
        fields.push_back(arrow::field("confidence", arrow::float64()));
        if (has_cluster_) fields.push_back(arrow::field("cluster", arrow::int32()));
        if (has_color_) fields.push_back(arrow::field("ncv_color", arrow::utf8()));
        if (has_ac_) fields.push_back(arrow::field("assignment_confidence", arrow::float64()));
        if (has_prior_) fields.push_back(arrow::field("prior_segmentation", arrow::int32()));
        fields.push_back(arrow::field("is_noise", arrow::boolean()));
        schema_ = std::make_shared<arrow::Schema>(fields);
        tmp_ = path + ".tmp";
        auto sink = arrow::io::FileOutputStream::Open(tmp_);
        if (!sink.ok()) throw std::runtime_error("chunk finalize: cannot write '" + tmp_ + "'");
        sink_ = *sink;
        auto writer = parquet::arrow::FileWriter::Open(
            *schema_, arrow::default_memory_pool(), sink_,
            parquet::WriterProperties::Builder().max_row_group_length(kParquetRowGroupRows)->build());
        if (!writer.ok()) throw std::runtime_error("chunk finalize: cannot write '" + tmp_ + "'");
        writer_ = std::move(*writer);
        clear();
    }

    void add(std::int32_t cell, int gene, double x, double y, double z, double confidence,
             int cluster, const std::array<char, 7>& color, double ac,
             std::uint64_t transcript_id, std::int32_t prior) override {
        const std::string name = (gene > 0 && gene <= static_cast<int>(genes_.size()))
                                     ? genes_[static_cast<std::size_t>(gene - 1)]
                                     : std::to_string(gene);
        if (has_tid_) check(tid_.Append(transcript_id));
        check(cell_builder_.Append(cell_name(cell)));
        check(gene_builder_.Append(name));
        check(x_.Append(x));
        check(y_.Append(y));
        if (has_z_) check(z_.Append(z));
        check(confidence_.Append(confidence));
        if (has_cluster_) check(cluster_.Append(cluster));
        if (has_color_) check(color_.Append(color.data(), static_cast<std::int32_t>(color.size())));
        if (has_ac_) check(ac_.Append(ac));
        if (has_prior_) check(prior_.Append(prior));
        check(noise_.Append(cell == 0));
        if (++buffered_ >= 65536) flush();
    }

    void finish() override {
        flush();
        check(writer_->Close());
        check(sink_->Close());
        std::error_code ec;
        fs::rename(tmp_, path_, ec);
        if (ec) throw std::runtime_error("chunk finalize: cannot rename '" + tmp_ + "'");
    }

private:
    static void check(const arrow::Status& s) {
        if (!s.ok()) throw std::runtime_error("chunk finalize: " + s.ToString());
    }

    void clear() {
        buffered_ = 0;
        cell_builder_.Reset();
        gene_builder_.Reset();
        x_.Reset();
        y_.Reset();
        z_.Reset();
        confidence_.Reset();
        cluster_.Reset();
        color_.Reset();
        ac_.Reset();
        prior_.Reset();
        noise_.Reset();
        tid_.Reset();
    }

    void flush() {
        if (buffered_ == 0) return;
        std::vector<std::shared_ptr<arrow::Array>> arrays;
        if (has_tid_) arrays.push_back(*tid_.Finish());
        arrays.push_back(*cell_builder_.Finish());
        arrays.push_back(*gene_builder_.Finish());
        arrays.push_back(*x_.Finish());
        arrays.push_back(*y_.Finish());
        if (has_z_) arrays.push_back(*z_.Finish());
        arrays.push_back(*confidence_.Finish());
        if (has_cluster_) arrays.push_back(*cluster_.Finish());
        if (has_color_) arrays.push_back(*color_.Finish());
        if (has_ac_) arrays.push_back(*ac_.Finish());
        if (has_prior_) arrays.push_back(*prior_.Finish());
        arrays.push_back(*noise_.Finish());
        auto batch = arrow::RecordBatch::Make(schema_, buffered_, arrays);
        check(writer_->WriteRecordBatch(*batch));
        clear();
    }

    std::string path_;
    std::string tmp_;
    const std::vector<std::string>& genes_;
    bool has_z_ = false;
    bool has_cluster_ = false;
    bool has_color_ = false;
    bool has_ac_ = false;
    bool has_tid_ = false;
    bool has_prior_ = false;
    std::shared_ptr<arrow::Schema> schema_;
    std::shared_ptr<arrow::io::FileOutputStream> sink_;
    std::unique_ptr<parquet::arrow::FileWriter> writer_;
    arrow::StringBuilder cell_builder_, gene_builder_, color_;
    arrow::DoubleBuilder x_, y_, z_, confidence_, ac_;
    arrow::Int32Builder cluster_, prior_;
    arrow::BooleanBuilder noise_;
    arrow::UInt64Builder tid_;
    std::int64_t buffered_ = 0;
};

/// The piece's molecule table: the chunks' core rows merged by input row.
void write_molecule_table(const std::string& dir, const ChunkStoreMeta& meta,
                          const ChunkStoreComponent& component, const std::vector<int>& chunk_ids,
                          const ChunkFinalizeOptions& options) {
    const bool parquet = options.output_style == OutputStyle::Parquet;
    const bool has_z = component.is_3d;
    const bool has_tid = (meta.flags & kChunkHasTranscriptId) != 0;
    const bool has_prior = (meta.flags & kChunkHasPrior) != 0;
    // The molecule table's `cluster` column is the molecule clustering's, as in
    // a run without --plot (the input cluster column is not printed).
    const ChunkSegMeta first =
        read_chunk_seg_meta(chunk_seg_path(dir, chunk_ids.front()));
    const bool has_cluster = (first.flags & kSegHasCluster) != 0;
    const bool has_ac = (first.flags & kSegHasAssignmentConfidence) != 0;
    // The NCV colour of the piece's shared model, projected by each chunk.
    const bool has_color = (first.flags & kSegHasNcv) != 0;
    std::unique_ptr<MoleculeTableWriter> writer;
    if (parquet) {
        writer = std::make_unique<ParquetMoleculeWriter>(options.paths.segmented_df,
                                                         component.gene_names, has_z, has_cluster,
                                                         has_color, has_ac, has_tid, has_prior);
    } else {
        writer = std::make_unique<CsvMoleculeWriter>(options.paths.segmented_df,
                                                     component.gene_names, has_z, has_cluster,
                                                     has_color, has_ac, has_tid, has_prior);
    }
    MoleculeTableStream stream(dir, chunk_ids);
    std::int64_t rows = 0;
    while (stream.next()) {
        const ChunkStoreRow& row = stream.row();
        const ChunkSegMolecule& mol = stream.seg();
        writer->add(stream.cell(), row.gene, row.x, row.y, has_z ? row.z : 0.0, mol.confidence,
                    has_cluster ? mol.cluster : 0, mol.ncv_color,
                    has_ac ? mol.assignment_confidence : 0.0,
                    has_tid ? row.transcript_id : 0,
                    has_prior ? row.prior : 0);
        ++rows;
    }
    writer->finish();
    spdlog::info("Merged the molecule table of {} chunks: {} rows.", chunk_ids.size(),
                 format_count(rows));
}

/// The piece's cell-stats columns: which of them the run has, in the order of
/// the run's own table.
struct CellStatColumns {
    std::vector<std::string> names;
    bool has_z = false;
    bool has_cluster = false;
    bool has_ac = false;
    bool has_clmol = false;
    bool has_lspan = false;
};

CellStatColumns cell_stat_columns(const ChunkSegMeta& first, const ChunkStoreMeta& meta,
                                  bool is_3d) {
    CellStatColumns out;
    out.has_z = is_3d;
    out.has_cluster = (first.flags & kSegHasCellCluster) != 0;
    out.has_ac = (first.flags & kSegHasAssignmentConfidence) != 0;
    out.has_clmol = (first.flags & kSegHasCluster) != 0 || (meta.flags & kChunkHasCluster) != 0;
    out.has_lspan = (first.flags & kSegHasLifespan) != 0;
    out.names = {"x", "y"};
    if (out.has_z) out.names.push_back("z");
    if (out.has_cluster) out.names.push_back("cluster");
    out.names.push_back("n_transcripts");
    out.names.push_back("density");
    out.names.push_back("elongation");
    out.names.push_back("area");
    out.names.push_back("avg_confidence");
    if (out.has_ac) out.names.push_back("avg_assignment_confidence");
    if (out.has_clmol) out.names.push_back("max_cluster_frac");
    if (out.has_lspan) out.names.push_back("lifespan");
    return out;
}

/// One pass over the chunks' `.cells` fragments, in cell order. Checks that
/// every cell of the piece appears exactly once; collects the per-label
/// molecule sums the QC rule's fallback needs when `collect_sums` is set.
class ChunkCellRows {
public:
    ChunkCellRows(const std::string& dir, const std::vector<int>& chunk_ids,
                  std::uint64_t piece_fingerprint, int n_cells, bool collect_sums)
        : dir_(dir), chunk_ids_(chunk_ids), piece_fingerprint_(piece_fingerprint),
          n_cells_(n_cells), collect_sums_(collect_sums) {}

    /// The next cell, or false at the end (after `finish()`).
    bool next(FinalCell* cell) {
        while (true) {
            if (reader_) {
                if (reader_->next(cell)) {
                    if (cell->global != expected_next_) {
                        throw std::runtime_error(
                            "chunk finalize: the fragments hold cell " +
                            std::to_string(cell->global) + " where cell " +
                            std::to_string(expected_next_) + " belongs");
                    }
                    ++expected_next_;
                    if (collect_sums_) {
                        for (const auto& [label, count] : cell->prior_counts) {
                            if (label > 0 && count > 0) label_sums_[label] += count;
                        }
                    }
                    return true;
                }
                reader_.reset();
            }
            if (chunk_at_ >= chunk_ids_.size()) return false;
            const int id = chunk_ids_[chunk_at_++];
            std::ifstream marker_in(chunk_final_marker_path(dir_, id));
            nlohmann::json marker;
            marker_in >> marker;
            if (marker.value("piece_fingerprint", std::uint64_t{0}) != piece_fingerprint_) {
                throw std::runtime_error("chunk finalize: the fragments of chunk " +
                                         std::to_string(id) + " are of another run");
            }
            reader_ = std::make_unique<CellFragmentReader>(
                chunk_final_cells_path(dir_, id), marker.value("fingerprint", std::uint64_t{0}));
        }
    }

    /// Validates that the fragments covered every cell of the piece.
    void finish() const {
        if (expected_next_ != n_cells_ + 1) {
            throw std::runtime_error("chunk finalize: " +
                                     std::to_string(n_cells_ + 1 - expected_next_) +
                                     " cells have no fragment; the stitch and the finalisation "
                                     "are out of step");
        }
    }

    const std::map<int, long long>& label_sums() const { return label_sums_; }

private:
    std::string dir_;
    const std::vector<int>& chunk_ids_;
    std::uint64_t piece_fingerprint_ = 0;
    int n_cells_ = 0;
    bool collect_sums_ = false;
    std::size_t chunk_at_ = 0;
    std::unique_ptr<CellFragmentReader> reader_;
    std::int32_t expected_next_ = 1;
    std::map<int, long long> label_sums_;
};

/// The piece's cell stats as a streaming row source: the rows are built from
/// the `.cells` fragments one block at a time, so the merge holds a block of
/// cells, not the piece's table.
class ChunkCellStatsRows : public CellStatsRowSource {
public:
    ChunkCellStatsRows(const std::string& dir, const std::vector<int>& chunk_ids,
                       std::uint64_t piece_fingerprint, int n_cells,
                       const CellStatColumns& columns, const std::map<int, long long>& totals,
                       const std::map<int, long long>& label_sums, QcFlagSummary* qc,
                       std::vector<std::string>* flags)
        : columns_(columns), totals_(totals), label_sums_(label_sums), qc_(qc), flags_(flags),
          rows_(dir, chunk_ids, piece_fingerprint, n_cells, /*collect_sums=*/false) {
        if (qc_) qc_->n_cells = n_cells;
        if (flags_) flags_->reserve(static_cast<std::size_t>(n_cells));
    }

    bool next(std::vector<CellStatsTableRow>* out, std::size_t max_rows) override {
        out->clear();
        while (out->size() < max_rows) {
            FinalCell cell;
            if (!rows_.next(&cell)) {
                rows_.finish();
                return !out->empty();
            }
            out->push_back(make_row(cell));
            if (qc_) count_flags(out->back().qc_flags);
            if (flags_) flags_->push_back(out->back().qc_flags);
        }
        return true;
    }

private:
    CellStatsTableRow make_row(const FinalCell& cell) const {
        CellStatsTableRow row;
        row.name = "cell_" + std::to_string(cell.global);
        // Every column starts at NaN, as the run's matrix does; a cell with two
        // molecules has no hull metrics.
        row.values.assign(columns_.names.size(), std::numeric_limits<double>::quiet_NaN());
        QcCellStats qc;
        qc.n_transcripts = static_cast<int>(cell.n_transcripts);
        qc.second_cluster_count = cell.second_cluster_count;
        if (columns_.has_ac) qc.avg_assignment_confidence = cell.avg_assignment_confidence;
        qc.prior_counts = cell.prior_counts;
        std::size_t at = 0;
        row.values[at++] = cell.x;
        row.values[at++] = cell.y;
        if (columns_.has_z) row.values[at++] = cell.z;
        if (columns_.has_cluster) row.values[at++] = cell.cluster;
        row.values[at++] = static_cast<double>(cell.n_transcripts);
        if (cell.n_transcripts > 2) {
            row.values[at++] = cell.density;
            row.values[at++] = cell.elongation;
            row.values[at++] = cell.area;
        } else {
            at += 3;
        }
        row.values[at++] = cell.avg_confidence;
        if (columns_.has_ac) row.values[at++] = cell.avg_assignment_confidence;
        if (columns_.has_clmol) row.values[at++] = cell.max_cluster_frac;
        if (columns_.has_lspan) row.values[at++] = cell.lifespan;
        row.qc_flags = qc_flag_string(qc_flags_of_cell(qc, totals_));
        return row;
    }

    void count_flags(const std::string& flags) {
        if (flags.empty()) return;
        ++qc_->n_flagged_cells;
        std::size_t from = 0;
        while (from <= flags.size()) {
            const std::size_t at = flags.find(kQcSeparator, from);
            const std::string flag = flags.substr(
                from, at == std::string::npos ? std::string::npos : at - from);
            if (!flag.empty()) ++qc_->per_flag[flag];
            if (at == std::string::npos) break;
            from = at + 1;
        }
    }

    const CellStatColumns& columns_;
    const std::map<int, long long>& totals_;
    const std::map<int, long long>& label_sums_;
    QcFlagSummary* qc_ = nullptr;
    std::vector<std::string>* flags_ = nullptr;
    ChunkCellRows rows_;
};

/// The piece's cell stats: the chunks' cell rows in cell order, the QC flags
/// with the piece's prior totals. The table is streamed: the fragments are
/// walked twice (once for the QC rule's label fallback, once for the rows) and
/// the writer holds one block of cells.
void write_cell_stats(const std::string& dir, const ChunkStoreMeta& meta,
                      const ChunkStoreComponent& component, const std::vector<int>& chunk_ids,
                      const std::map<int, long long>& prior_totals,
                      const ChunkFinalizeOptions& options, int n_cells, QcFlagSummary* qc_out,
                      std::vector<std::string>* flags_out) {
    const ChunkSegMeta first = read_chunk_seg_meta(chunk_seg_path(dir, chunk_ids.front()));
    const CellStatColumns columns = cell_stat_columns(first, meta, component.is_3d);
    const std::uint64_t piece_fingerprint =
        piece_final_fingerprint(stitched_fingerprint(dir, component.id), options);

    // The QC rule compares a cell's prior labels with the piece's label totals:
    // collect the cells' own sums for the labels the core rows do not cover.
    std::map<int, long long> label_sums;
    {
        ChunkCellRows cells(dir, chunk_ids, piece_fingerprint, n_cells, /*collect_sums=*/true);
        FinalCell cell;
        while (cells.next(&cell)) {
        }
        cells.finish();
        label_sums = cells.label_sums();
    }
    const std::map<int, long long> totals = qc_prior_label_totals(label_sums, prior_totals);
    QcFlagSummary qc_summary;
    qc_summary.n_cells = n_cells;
    ChunkCellStatsRows rows(dir, chunk_ids, piece_fingerprint, n_cells, columns, totals, label_sums,
                            &qc_summary, flags_out);
    save_cell_stats_rows(rows, columns.names, options.output_style, options.paths.cell_stats);
    if (qc_out) *qc_out = qc_summary;
    spdlog::info("QC flags: {}/{} cells flagged", qc_summary.n_flagged_cells, n_cells);
}

// ============================================================================
// The piece's count matrices, straight from the chunk streams
// ============================================================================

/// One chunk's kept cells: the range of final cell ids it owns (they are
/// consecutive) and the number of non-zeros its rows have.
struct ChunkStreamCellRange {
    int chunk_id = 0;
    std::int32_t first_cell = 0;
    int n_cells = 0;
};

/// The rows of the piece's count (or expected-count) matrix, rebuilt from the
/// chunk streams and written once: the finalisation records only how many
/// non-zeros each of its cells has (the 10x layout needs the total before the
/// first row), the rows themselves come from `chunk-<id>.fin` plus the store's
/// gene column, or from the `.seg` expected-count block.
class ChunkStreamMatrixRows : public CountMatrixRowSource {
public:
    enum class Kind { Counts, Expected };

    ChunkStreamMatrixRows(const std::string& dir, std::vector<ChunkStreamCellRange> ranges,
                          int n_genes, Kind kind, std::uint64_t stitch_fingerprint)
        : dir_(dir), ranges_(std::move(ranges)), n_genes_(n_genes), kind_(kind),
          stitch_fingerprint_(stitch_fingerprint) {}

    bool next() override {
        while (row_at_ == rows_.size()) {
            if (range_at_ >= ranges_.size()) return false;
            load_range(ranges_[range_at_++]);
            row_at_ = 0;
            if (rows_.empty()) continue;
        }
        row_ = rows_[row_at_++];
        return true;
    }

    const CountMatrixRow& row() const override { return row_; }

private:
    void load_range(const ChunkStreamCellRange& range) {
        rows_.clear();
        rows_.reserve(static_cast<std::size_t>(range.n_cells));
        if (kind_ == Kind::Counts) {
            // One (gene, 1) pair per molecule of the cells this chunk keeps;
            // the pairs are sorted and summed per cell afterwards. An 8-byte
            // pair is what the matrix costs anyway, so the accumulator is the
            // size of the chunk's non-zeros, not of a hash table over them.
            std::vector<std::vector<std::pair<std::int32_t, float>>> counts(
                static_cast<std::size_t>(range.n_cells));
            ChunkFinStream fin(chunk_fin_path(dir_, range.chunk_id), stitch_fingerprint_);
            // The gene column of the store, not the whole 49 B record: this
            // rebuild needs nothing else from it.
            GeneStream genes(chunk_gene_path(dir_, range.chunk_id));
            const std::int32_t first = range.first_cell;
            const std::int32_t last = range.first_cell + range.n_cells - 1;
            std::int32_t gene = 0;
            while (genes.next(&gene)) {
                const std::int32_t cell = fin.next();
                if (cell < first || cell > last) continue;
                if (gene > 0 && gene <= n_genes_) {
                    counts[static_cast<std::size_t>(cell - first)].emplace_back(gene - 1, 1.0f);
                }
            }
            for (int i = 0; i < range.n_cells; ++i) {
                auto& entries = counts[static_cast<std::size_t>(i)];
                std::sort(entries.begin(), entries.end());
                CountMatrixRow row;
                row.cell = first + i;
                for (std::size_t k = 0; k < entries.size();) {
                    const std::int32_t gene = entries[k].first;
                    float value = entries[k].second;
                    for (++k; k < entries.size() && entries[k].first == gene; ++k) {
                        value += entries[k].second;
                    }
                    row.genes.push_back(gene);
                    row.values.push_back(value);
                }
                rows_.push_back(std::move(row));
            }
            return;
        }
        // Expected counts: the `.seg` block of every version the chunk keeps,
        // summed per gene exactly as the dense merge summed the fragments.
        ChunkSegMeta seg_meta;
        std::vector<ChunkSegExpected> expected;
        read_chunk_seg_expected(chunk_seg_path(dir_, range.chunk_id), &seg_meta, &expected);
        const std::vector<std::int32_t> map =
            read_chunk_map(dir_, range.chunk_id, seg_meta.n_cells, stitch_fingerprint_);
        std::size_t at = 0;
        std::map<std::int32_t, float> merged;
        for (int ci = 0; ci < seg_meta.n_cells; ++ci) {
            merged.clear();
            while (at < expected.size() && expected[at].cell == ci + 1) {
                merged[expected[at].gene] += expected[at].weight;
                ++at;
            }
            const std::int32_t g = map[static_cast<std::size_t>(ci)];
            if (g <= 0) continue;
            CountMatrixRow row;
            row.cell = g;
            row.genes.reserve(merged.size());
            row.values.reserve(merged.size());
            for (const auto& [gene, value] : merged) {
                row.genes.push_back(gene);
                row.values.push_back(value);
            }
            rows_.push_back(std::move(row));
        }
    }

    std::string dir_;
    std::vector<ChunkStreamCellRange> ranges_;
    int n_genes_ = 0;
    Kind kind_ = Kind::Counts;
    std::uint64_t stitch_fingerprint_ = 0;
    std::size_t range_at_ = 0;
    std::size_t row_at_ = 0;
    std::vector<CountMatrixRow> rows_;
    CountMatrixRow row_;
};

/// The piece's count matrix and expected layer from the chunk streams.
void write_count_matrices(const std::string& dir, const ChunkStoreComponent& component,
                          const std::vector<ChunkFinalizeChunk>& chunks,
                          const std::vector<std::string>& qc_flags,
                          const ChunkFinalizeOptions& options, int n_cells) {
    const int n_genes = static_cast<int>(component.gene_names.size());
    const std::uint64_t stitch_fingerprint = stitched_fingerprint(dir, component.id);
    std::vector<ChunkStreamCellRange> ranges;
    std::int64_t counts_nnz = 0, expected_nnz = 0;
    for (const auto& chunk : chunks) {
        if (chunk.n_kept <= 0) continue;
        ranges.push_back(ChunkStreamCellRange{chunk.chunk_id, chunk.first_cell, chunk.n_kept});
        counts_nnz += chunk.counts;
        expected_nnz += chunk.expected;
    }
    bool has_expected = false;
    if (!chunks.empty()) {
        const ChunkSegMeta first = read_chunk_seg_meta(chunk_seg_path(dir, chunks.front().chunk_id));
        has_expected = (first.flags & kSegHasExpectedCounts) != 0;
    }
    auto counts_rows = [&]() {
        return std::make_unique<ChunkStreamMatrixRows>(dir, ranges, n_genes,
                                                       ChunkStreamMatrixRows::Kind::Counts,
                                                       stitch_fingerprint);
    };
    auto expected_rows = [&]() {
        return std::make_unique<ChunkStreamMatrixRows>(dir, ranges, n_genes,
                                                       ChunkStreamMatrixRows::Kind::Expected,
                                                       stitch_fingerprint);
    };
    std::vector<std::string> names(static_cast<std::size_t>(n_cells));
    for (int i = 0; i < n_cells; ++i) {
        names[static_cast<std::size_t>(i)] = "cell_" + std::to_string(i + 1);
    }
    if (options.output_style == OutputStyle::Parquet) {
        if (has_expected) {
            auto expected = expected_rows();
            save_matrix_rows_to_10x_h5(*expected, expected_nnz, n_cells, n_genes,
                                       component.gene_names, names,
                                       options.paths.counts_expected,
                                       /*integer_values=*/false);
        }
        auto counts = counts_rows();
        save_matrix_rows_to_10x_h5(*counts, counts_nnz, n_cells, n_genes, component.gene_names,
                                   names, options.paths.counts);
    } else if (options.count_matrix_format == "tsv") {
        if (has_expected) {
            auto expected = expected_rows();
            save_matrix_rows_to_tsv(*expected, n_cells, n_genes, component.gene_names, names,
                                    options.paths.counts_expected);
        }
        auto counts = counts_rows();
        save_matrix_rows_to_tsv(*counts, n_cells, n_genes, component.gene_names, names,
                                options.paths.counts);
    } else {
        LoomColAttrs col_attrs;
        col_attrs["qc_flags"] = qc_flags;
        auto counts = counts_rows();
        std::unique_ptr<ChunkStreamMatrixRows> expected;
        LoomLayerRows layers;
        if (has_expected) {
            expected = expected_rows();
            layers.emplace_back("expected", expected.get());
        }
        save_matrix_rows_to_loom(*counts, layers, n_cells, n_genes, component.gene_names, names,
                                 options.paths.counts, col_attrs);
    }
}

void merge_polygons(const std::string& dir, const std::vector<int>& chunk_ids, bool is_3d,
                    const ChunkFinalizeOptions& options) {
    const bool parquet = options.output_style == OutputStyle::Parquet;
    if (!parquet && options.polygon_format == "none") return;
    std::vector<ComponentFile> files_2d, files_3d;
    for (int id : chunk_ids) {
        const std::string p2 = polygon_fragment_path(dir, id, /*stack=*/false, parquet);
        if (fs::exists(p2)) files_2d.push_back({p2, 1, 0});
        if (is_3d) {
            const std::string p3 = polygon_fragment_path(dir, id, /*stack=*/true, parquet);
            if (fs::exists(p3)) files_3d.push_back({p3, 1, 0});
        }
    }
    if (files_2d.empty()) {
        spdlog::warn("Chunk finalize: no chunk wrote polygons; the polygon files are not written.");
        return;
    }
    if (parquet) {
        const auto paths_of = [](const std::vector<ComponentFile>& files) {
            std::vector<std::string> paths;
            for (const auto& file : files) paths.push_back(file.path);
            return paths;
        };
        concat_parquet_tables(paths_of(files_2d), options.paths.polygons_2d);
        if (!files_3d.empty()) concat_parquet_tables(paths_of(files_3d), options.paths.polygons_3d);
    } else {
        merge_geojson_polygons(files_2d, options.paths.polygons_2d, options.polygon_format,
                               /*stack=*/false);
        if (!files_3d.empty()) {
            merge_geojson_polygons(files_3d, options.paths.polygons_3d, options.polygon_format,
                                   /*stack=*/true);
        }
    }
    spdlog::info("Merged the polygons of {} chunks into '{}'.", files_2d.size(),
                 options.paths.polygons_2d);
}

}  // namespace

// ============================================================================
// Public entry points
// ============================================================================

std::string chunk_final_dir(const std::string& dir) {
    return (fs::path(dir) / "final").string();
}
std::string chunk_final_cells_path(const std::string& dir, int chunk_id) {
    return (fs::path(chunk_final_dir(dir)) / ("final-" + std::to_string(chunk_id) + ".cells"))
        .string();
}
std::string chunk_final_marker_path(const std::string& dir, int chunk_id) {
    return (fs::path(chunk_final_dir(dir)) / ("final-" + std::to_string(chunk_id) + ".json"))
        .string();
}

void remove_chunk_final(const std::string& dir) {
    std::error_code ec;
    fs::remove_all(chunk_final_dir(dir), ec);
}

ChunkFinalizeResult finalize_chunks(const std::string& dir, int component,
                                    const ChunkFinalizeOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    ChunkStore store(dir);
    const ChunkStoreMeta& meta = store.meta();
    std::vector<ChunkStoreChunk> chunks;
    for (const auto& c : meta.chunks) {
        if (c.component == component) chunks.push_back(c);
    }
    if (chunks.empty()) {
        throw std::runtime_error("chunk finalize: the store has no chunk of tissue piece " +
                                 std::to_string(component));
    }
    std::sort(chunks.begin(), chunks.end(),
              [](const ChunkStoreChunk& a, const ChunkStoreChunk& b) { return a.id < b.id; });
    const ChunkStoreComponent* piece = nullptr;
    for (const auto& c : meta.components) {
        if (c.id == component) piece = &c;
    }
    if (!piece) throw std::runtime_error("chunk finalize: no gene table of the piece");
    const std::uint64_t stitch_fingerprint = stitched_fingerprint(dir, component);
    if (stitch_fingerprint == 0) {
        throw std::runtime_error("chunk finalize: the chunks of piece " + std::to_string(component) +
                                 " are not stitched yet");
    }
    const int n_cells = stitched_cell_count(dir, component);
    const StitchDiagnostics stitch_diag = stitched_diagnostics(dir, component);

    ChunkFinalizeResult result;
    result.component = component;
    result.n_chunks = static_cast<int>(chunks.size());
    result.n_cells = n_cells;
    result.far_molecules = stitch_diag.far_molecules;
    fs::create_directories(chunk_final_dir(dir));
    if (chunks.size() == 1) {
        const ChunkStoreChunk& only = chunks.front();
        const MemoryStage stage("finalisation (one chunk)", component, only.id,
                                only.core_rows + only.halo_rows);
        if (finalize_direct(dir, meta, *piece, only, stitch_fingerprint, options, &result)) {
            result.seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            return result;
        }
        // Defensive: a one-chunk piece whose map is not the identity (a store
        // written by another tool) goes through the fragment path.
    }
    std::vector<double> z_breaks;
    if (piece->is_3d && (options.output_style == OutputStyle::Parquet ||
                         options.polygon_format != "none" || options.plot)) {
        std::vector<int> all_ids;
        for (const auto& chunk : chunks) all_ids.push_back(chunk.id);
        z_breaks = piece_z_breaks(dir, all_ids, options.max_z_slices);
    }
    std::vector<int> chunk_ids;
    std::map<int, long long> prior_totals;
    std::int64_t assigned = 0, noise = 0, molecules = 0;
    for (const auto& chunk : chunks) {
        ChunkFinalizeChunk info;
        const MemoryStage stage("finalisation", component, chunk.id,
                                chunk.core_rows + chunk.halo_rows);
        const FinalChunkStats stats =
            finalize_one_chunk(dir, chunk, static_cast<int>(piece->gene_names.size()),
                               static_cast<int>(chunks.size()), stitch_fingerprint, options, z_breaks,
                               &info);
        if (options.plot) {
            const std::string summary = chunk_report_summary_path(dir, chunk.id);
            std::error_code ec;
            // The summary of an earlier attempt holds the cell ids of an earlier stitch: it is
            // kept only with the fragments of the chunk it was written for.
            if (!info.skipped || !fs::exists(summary, ec)) {
                try {
                    write_chunk_report_summary_from_files(
                        dir, meta, chunk, *piece, options.report_sample_stride,
                        options.report_extra_rows);
                } catch (const std::exception& e) {
                    spdlog::warn("Chunk {}/{}: cannot write the report summary: {}", chunk.local_id,
                                 static_cast<int>(chunks.size()), e.what());
                }
            }
        }
        chunk_ids.push_back(chunk.id);
        result.chunks.push_back(info);
        for (const auto& [label, count] : stats.prior_totals) prior_totals[label] += count;
        assigned += stats.assigned_rows;
        noise += stats.noise_rows;
        molecules += chunk.core_rows;
        // The next chunk (and the merge) should not sit on this chunk's freed
        // pages.
        release_free_heap();
    }
    int total_kept = 0;
    for (const auto& c : result.chunks) total_kept += c.n_kept;
    if (total_kept != n_cells) {
        throw std::runtime_error("chunk finalize: the chunks keep " + std::to_string(total_kept) +
                                 " cells but the stitch numbered " + std::to_string(n_cells));
    }
    // The order of the monolith's output stage: the molecule table, the cell stats, the polygons
    // and the count matrix last (pipelines such as sopa take it as the sign of a finished run).
    // The merge stages hold the piece's cells, not a chunk's rows: the trace labels them with
    // the piece's molecules.
    std::optional<MemoryStage> stage;
    stage.emplace("molecule table", component, 0, molecules);
    run_control::set_stage("writing the molecule table");
    run_control::test_fail_point("molecule_table");
    write_molecule_table(dir, meta, *piece, chunk_ids, options);
    stage.emplace("cell stats", component, 0, molecules);
    run_control::set_stage("writing the cell stats");
    run_control::test_fail_point("cell_stats");
    std::vector<std::string> qc_flags;
    const bool loom_flags =
        options.output_style != OutputStyle::Parquet && options.count_matrix_format != "tsv";
    write_cell_stats(dir, meta, *piece, chunk_ids, prior_totals, options, n_cells,
                     &result.qc_summary, loom_flags ? &qc_flags : nullptr);
    stage.emplace("polygons", component, 0, molecules);
    const bool polygons_traced = std::none_of(
        result.chunks.begin(), result.chunks.end(),
        [](const ChunkFinalizeChunk& c) { return c.polygons_failed; });
    if (!polygons_traced) {
        // The chunks' own failure was logged; a file made of some of the chunks would be
        // wrong, so none is written.
        ++result.n_optional_failures;
    } else if (!run_optional_output_stage(
                   "polygons_merge", "merging the cell polygons",
                   "The polygon files are not written.",
                   [&]() { merge_polygons(dir, chunk_ids, piece->is_3d, options); })) {
        ++result.n_optional_failures;
    }
    stage.emplace("count matrices", component, 0, molecules);
    run_control::set_stage("writing the count matrix");
    run_control::test_fail_point("counts");
    write_count_matrices(dir, *piece, result.chunks, qc_flags, options, n_cells);
    stage.reset();
    result.molecules = molecules;
    result.noise_molecules = noise;
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (options.log) {
        spdlog::info("Piece {}: {} cells, {} molecules ({} noise) written to '{}' ({:.1f} s).",
                     component, n_cells, format_count(molecules), format_count(noise),
                     options.paths.segmented_df, result.seconds);
    }
    return result;
}

}  // namespace baysor
