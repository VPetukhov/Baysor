#include "baysor/chunked/chunk_outputs.h"

#include "baysor/chunked/chunk_runner.h"
#include "baysor/chunked/chunk_stitch.h"
#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/models/cell_stats.h"
#include "baysor/processing/utils/stats.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/chunked/chunk_report.h"
#include "baysor/chunked/chunk_polygon_merge.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/output_stage.h"
#include "baysor/reporting/report_image.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/utils/file_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/run_control.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace baysor {

namespace {

namespace fs = std::filesystem;

constexpr std::int32_t kFinalVersion = 1;

// ============================================================================
// Binary fragment files
// ============================================================================

/// The header of every finalisation fragment: one POD block after the
/// 16-byte scratch prefix.
struct FragmentHeader {
    std::int64_t n_cells = 0;
    std::int64_t n_genes = 0;
    std::int64_t flags = 0;
    std::int64_t entries = 0;
    std::uint64_t fingerprint = 0;
};
static_assert(std::is_trivially_copyable_v<FragmentHeader>,
              "the fragment header is a POD block");
static_assert(sizeof(FragmentHeader) == 5 * 8, "the fragment header has no padding");
constexpr std::int64_t kFragmentHeaderBytes = sizeof(ScratchPrefix) + sizeof(FragmentHeader);

FragmentHeader parse_fragment_header(std::ifstream& in, ScratchKind kind,
                                     const std::string& path) {
    read_scratch_prefix(in, kind, path);
    FragmentHeader h{};
    in.read(reinterpret_cast<char*>(&h), static_cast<std::streamsize>(sizeof(h)));
    if (!in) throw std::runtime_error("chunk finalize: '" + path + "' is truncated");
    if (h.n_cells < 0 || h.n_genes < 0 || h.entries < 0) {
        throw std::runtime_error("chunk finalize: '" + path + "' has an invalid header");
    }
    return h;
}

/// The fixed part of one `final-<id>.cells` record: the cell-stats row without
/// its prior-label counts, written as one block.
struct FinalCellRecord {
    std::int32_t global = 0;
    double x = 0, y = 0, z = 0;
    std::int64_t n_transcripts = 0;
    double area = 0, density = 0, elongation = 0;
    double avg_confidence = 0, avg_assignment_confidence = 0;
    double max_cluster_frac = 0, lifespan = 0;
    std::int32_t cluster = 0;
    std::int32_t second_cluster_count = -1;
};

/// One cell of a `final-<id>.cells` fragment: the cell-stats row plus the QC
/// inputs. `global` is the piece's cell id (1-based).
struct FinalCell : FinalCellRecord {
    std::vector<std::pair<std::int32_t, std::int32_t>> prior_counts;

    /// The fixed fields of `row` (the cell-stats stage's own fields).
    void set(const CellStatsRow& row) {
        x = row.x;
        y = row.y;
        z = row.z;
        n_transcripts = row.n_transcripts;
        area = row.area;
        density = row.density;
        elongation = row.elongation;
        avg_confidence = row.avg_confidence;
        avg_assignment_confidence = row.avg_assignment_confidence;
        max_cluster_frac = row.max_cluster_frac;
        lifespan = row.lifespan;
        cluster = row.cluster;
        second_cluster_count = row.second_cluster_count;
    }
};

void write_cells_fragment(const std::string& path, const std::vector<FinalCell>& cells,
                          int n_genes, std::uint64_t fingerprint) {
    static_assert(std::is_trivially_copyable_v<FinalCellRecord>,
                  "the .cells record is written as one block");
    static_assert(sizeof(FinalCellRecord) == 104, "the .cells record is a 104-byte block");
    FragmentHeader header;
    header.n_cells = static_cast<std::int64_t>(cells.size());
    header.n_genes = n_genes;
    header.entries = static_cast<std::int64_t>(cells.size());
    header.fingerprint = fingerprint;
    ScratchWriter w(path, std::size_t{1} << 20);
    w.header(ScratchKind::ChunkFinalCells, header);
    for (const auto& c : cells) {
        w.put(static_cast<const FinalCellRecord&>(c));
        const std::int32_t n_prior = static_cast<std::int32_t>(c.prior_counts.size());
        w.put(n_prior);
        for (const auto& [label, count] : c.prior_counts) {
            w.put(label);
            w.put(count);
        }
    }
    w.commit();
}

/// Reads the cell records of one `final-<id>.cells` fragment one at a time, so
/// the piece's cell table is never held in memory.
class CellFragmentReader {
public:
    CellFragmentReader(const std::string& path, std::uint64_t fingerprint) : path_(path) {
        in_.open(path, std::ios::binary);
        if (!in_) throw std::runtime_error("chunk finalize: no '" + path + "'");
        header_ = parse_fragment_header(in_, ScratchKind::ChunkFinalCells, path);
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
        get(static_cast<FinalCellRecord*>(cell), sizeof(FinalCellRecord));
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

    std::int32_t n_cells() const { return static_cast<std::int32_t>(header_.n_cells); }

private:
    std::string path_;
    std::ifstream in_;
    FragmentHeader header_;
    std::int64_t rows_read_ = 0;
};

// ============================================================================
// Paths
// ============================================================================

std::string polygon_fragment_path(const std::string& dir, int chunk_id, bool stack, bool parquet) {
    const ScratchKind kind = parquet
        ? (stack ? ScratchKind::ChunkPolygons3dParquet : ScratchKind::ChunkPolygons2dParquet)
        : (stack ? ScratchKind::ChunkPolygons3dJson : ScratchKind::ChunkPolygons2dJson);
    return scratch_path(dir, kind, chunk_id);
}

// ============================================================================
// One chunk of a multi-chunk piece: the fragments
// ============================================================================

/// The fingerprint shared by every chunk of a piece's finalisation (the
/// stitch and the output options): a merge refuses fragments of another run.
std::uint64_t section_final_fingerprint(std::uint64_t stitch_fingerprint,
                                      const ChunkFinalizeOptions& options) {
    Hasher64 hasher;
    hasher.update_string("baysor-chunk-final");
    hasher.update(&kFinalVersion, sizeof(kFinalVersion));
    hasher.update(&stitch_fingerprint, sizeof(stitch_fingerprint));
    const std::int32_t style = static_cast<std::int32_t>(options.output_style);
    hasher.update(&style, sizeof(style));
    const std::int32_t polygon_format = static_cast<std::int32_t>(options.polygon_format);
    hasher.update(&polygon_format, sizeof(polygon_format));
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
    const std::uint64_t section = section_final_fingerprint(stitch_fingerprint, options);
    hasher.update(&section, sizeof(section));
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
std::vector<double> section_z_breaks(const std::string& dir, const std::vector<int>& chunk_ids,
                                   int max_z_slices) {
    const ChunkStore store(dir);
    const auto for_each_z = [&](const std::function<void(double)>& fn) {
        for (int id : chunk_ids) {
            ChunkRowStream rows(store, id);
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
        throw std::runtime_error("chunk finalize: the z quantile of the section was not found");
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
    const std::string marker = chunk_final_marker_path(dir, chunk.id);
    if (options.resume && fs::exists(marker)) {
        try {
            std::ifstream f(marker);
            const nlohmann::json j = nlohmann::json::parse(f);
            // A chunk finalised without --plot has no outline sidecar or
            // report summary, and one whose summary has another sample
            // stride is finalised again; the run has to rewrite the summary.
            const bool summary_ok =
                !options.plot ||
                (j.value("report_sample_stride", std::int64_t{0}) == options.report_sample_stride &&
                 fs::exists(chunk_report_summary_path(dir, chunk.id)));
            if (j.value("fingerprint", std::uint64_t{0}) == fingerprint &&
                fs::exists(chunk_final_cells_path(dir, chunk.id)) && j.value("polygons", true) &&
                (!options.plot || fs::exists(chunk_outline_path(dir, chunk.id))) && summary_ok) {
                out->skipped = true;
                if (options.log) {
                    spdlog::info("Chunk {}/{}: finalised by an earlier run ({} cells), kept.",
                                 chunk.local_id, n_chunks, j.value("n_kept", 0));
                }
                out->n_kept = j.value("n_kept", 0);
                out->first_cell = j.value("first_cell", std::int32_t{0});
                out->report_sample_stride =
                    j.value("report_sample_stride", std::int64_t{0});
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
    run_control::test_interrupt_point("finalize:" + std::to_string(chunk.id));
    if (options.log) {
        spdlog::info("Chunk {}/{} of section {}: finalising {} rows ({} cells)...", chunk.local_id,
                     n_chunks, chunk.section, format_count(seg_meta.n_rows), seg_meta.n_cells);
    }
    // What the per-chunk finalisation cost, step by step: the log line below is
    // the only place the split of a chunk's seconds is visible.
    struct StepTimer {
        std::chrono::steady_clock::time_point at = std::chrono::steady_clock::now();
        /// The seconds since the previous step.
        double step() {
            const auto now = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(now - at).count();
            at = now;
            return seconds;
        }
    } timer;
    double t_load = 0, t_rows = 0, t_cells = 0, t_counts = 0, t_expected = 0, t_polygons = 0;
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
    t_load = timer.step();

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
    t_rows = timer.step();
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
        cell.set(row);
        cell.cluster = has_cell_cluster
            ? seg.cells[static_cast<std::size_t>(kept_local[static_cast<std::size_t>(i)] - 1)].cluster
            : 0;
        for (const auto& [label, count] : row.prior_counts) {
            cell.prior_counts.emplace_back(static_cast<std::int32_t>(label),
                                           static_cast<std::int32_t>(count));
        }
        std::sort(cell.prior_counts.begin(), cell.prior_counts.end());
    }
    write_cells_fragment(chunk_final_cells_path(dir, chunk.id), cells, n_genes, fingerprint);
    t_cells = timer.step();

    // The count matrix rows of the cells this chunk keeps: only their sizes are
    // recorded here. The rows themselves are written once, straight from the
    // chunk streams, after every chunk has told the piece how many non-zeros
    // its matrix has (chunk_counts_rows below). Only the 10x layout needs the
    // size before its first row; the distinct genes of a cell are counted with
    // a stamp array over the gene ids, in one pass.
    std::int64_t count_entries = 0;
    if (options.output_style == OutputStyle::Parquet) {
        std::vector<std::int32_t> seen(static_cast<std::size_t>(n_genes), 0);
        std::int32_t stamp = 0;
        for (int i = 0; i < m; ++i) {
            ++stamp;
            for (const NarrowMoleculeIndex mol : ids_by_cell[static_cast<std::size_t>(i)]) {
                const int g = data.gene[static_cast<std::size_t>(mol)];
                if (g > 0 && g <= n_genes && seen[static_cast<std::size_t>(g - 1)] != stamp) {
                    seen[static_cast<std::size_t>(g - 1)] = stamp;
                    ++count_entries;
                }
            }
        }
    }
    out->counts = count_entries;
    t_counts = timer.step();

    // The expected rows of the versions this chunk keeps, one gene row at a
    // time (only their sizes are recorded; only the 10x layout needs them).
    // The `.seg` block is the row-major matrix's, so a version's (cell, gene)
    // pairs are sorted and unique and its rows need no merge.
    std::int64_t expected_entries = 0;
    if (seg.has_expected_counts() && options.output_style == OutputStyle::Parquet) {
        for (const auto& e : seg.expected) {
            if (e.cell >= 1 && e.cell <= seg.n_cells &&
                map[static_cast<std::size_t>(e.cell - 1)] > 0) {
                ++expected_entries;
            }
        }
    }
    out->expected = expected_entries;
    out->first_cell = g_first;
    t_expected = timer.step();

    // The report summary is built here, while the row, its .seg record and
    // its final label are in hand: no second pass over the chunk files.
    ChunkReportSummary* report = options.plot ? options.report_summary : nullptr;
    std::vector<double> distances;
    if (report != nullptr) {
        report->chunk_id = chunk.id;
        report->section = chunk.section;
        report->is_3d = data.is_3d();
        distances = chunk_phase1_distances(dir, chunk.id);
    }
    FinalChunkStats stats;
    std::int64_t core_index = 0;
    for (std::size_t i = 0; i < fin.size(); ++i) {
        if (!seg.molecules[i].core) continue;
        if (fin[i] > 0) ++stats.assigned_rows;
        else ++stats.noise_rows;
        if (data.prior_segmentation.size() > i && data.prior_segmentation[i] > 0) {
            stats.prior_totals[data.prior_segmentation[i]]++;
        }
        if (report != nullptr) {
            ++report->n_core;
            if (report_sample_keeps(core_index, data.input_row[i],
                                    std::max<std::int64_t>(1, options.report_sample_stride),
                                    options.report_extra_rows)) {
                const ChunkSegMolecule& mol = seg.molecules[i];
                ChunkReportMolecule m;
                m.x = data.x[i];
                m.y = data.y[i];
                m.z = data.is_3d() ? data.z[i] : 0.0;
                m.gene = data.gene[i];
                m.confidence = static_cast<float>(mol.confidence);
                m.cluster = mol.cluster;
                m.assignment_confidence = static_cast<float>(mol.assignment_confidence);
                m.prior = data.prior_segmentation.size() > i ? data.prior_segmentation[i] : 0;
                m.cell = fin[i];
                m.ncv_rgb = packed_hex_color(
                    std::string_view(mol.ncv_color.data(), mol.ncv_color.size()));
                m.input_row = data.input_row[i];
                report->molecules.push_back(m);
                if (i < distances.size()) report->distances.push_back(distances[i]);
            }
            ++core_index;
        }
    }
    std::vector<double>().swap(distances);
    if (report != nullptr) {
        if (read_chunk_convergence(chunk_convergence_path(dir, chunk.id), &report->trace)) {
            report->has_trace = true;
        }
        try {
            write_chunk_report_summary(chunk_report_summary_path(dir, chunk.id), *report);
        } catch (const std::exception& e) {
            spdlog::warn("Chunk {}/{}: cannot write the report summary: {}",
                         chunk.local_id, n_chunks, e.what());
        }
        // The sample is on disk: do not hold it through the polygon stage.
        std::vector<ChunkReportMolecule>().swap(report->molecules);
        std::vector<double>().swap(report->distances);
        report->trace = ChunkReportTrace();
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
    if (parquet || options.polygon_format != PolygonFormat::None || options.plot) {
        if (options.log && n_chunks == 1 && !z_breaks.empty()) {
            spdlog::warn("Too many z values (more than {}). Binning z-stack into {} layers "
                         "for polygon estimation. Increase the [plotting] max_z_slices "
                         "option to use more layers.",
                         options.max_z_slices, options.max_z_slices);
        }
        // An optional stage like the monolith's: a failure is logged and the piece's other
        // outputs are written; the marker then says so, and --resume traces the polygons of
        // the chunk again.
        const bool polygons_ok = run_optional_output_stage(
            "polygons", "cell polygons", "The polygon files are not written.", [&]() {
        PolygonStack stack = boundary_polygons_auto<NarrowMoleculeIndex>(
            pos, poly_assign, /*estimate_per_z=*/is_3d,
            /*verbose=*/options.log && n_chunks == 1,
            options.max_z_slices, options.polygon_style,
            z_breaks.empty() ? nullptr : &z_breaks);
        const PolygonCollection& joined = stack.front().second;
        OutputPaths frag;
        frag.polygons_2d = polygon_fragment_path(dir, chunk.id, /*stack=*/false, parquet);
        frag.polygons_3d = polygon_fragment_path(dir, chunk.id, /*stack=*/true, parquet);
        if (parquet) {
            if (is_3d) save_polygon_stack_geoparquet(stack, frag);
            else save_polygons_geoparquet(joined, frag.polygons_2d);
        } else if (is_3d) {
            save_polygon_stack_geojson(stack, frag, options.polygon_format);
        } else {
            save_polygons_geojson(joined, frag.polygons_2d, options.polygon_format);
        }
        // The report's outlines: a compact per-chunk sidecar, so that the
        // report stage merges chunk outlines instead of parsing a whole
        // piece's GeoJSON (and it does not depend on the output style).
        if (options.plot) {
            try {
                write_chunk_outlines(chunk_outline_path(dir, chunk.id), joined);
            } catch (const std::exception& e) {
                spdlog::warn("Chunk {}: cannot write the report outlines: {}", chunk.id, e.what());
            }
        }
            });
        out->polygons_failed = !polygons_ok;
    }

    t_polygons = timer.step();
    nlohmann::json marker_json = {
        {"fingerprint", fingerprint},
        {"section_fingerprint", section_final_fingerprint(stitch_fingerprint, options)},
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
        {"report_sample_stride", options.report_sample_stride},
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

/// The core rows of every chunk of a piece in input row order.
class MoleculeTableStream {
public:
    MoleculeTableStream(const std::string& dir, const std::vector<int>& chunk_ids)
        : store_(dir) {
        for (int id : chunk_ids) {
            Stream s;
            s.chunk_id = id;
            s.rows = std::make_unique<ChunkRowStream>(store_, id);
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

    ChunkStore store_;
    std::vector<Stream> streams_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap_;
    ChunkStoreRow current_row_;
    ChunkSegMolecule current_seg_;
    std::int32_t current_cell_ = 0;
    int current_chunk_ = 0;
};

/// The piece's cell-stats columns: the run's shared column rules, from the
/// piece's own flags.
CellStatsColumns cell_stat_columns(const ChunkSegMeta& first, const ChunkStoreMeta& meta,
                                   bool is_3d) {
    CellStatsColumns out;
    out.is_3d = is_3d;
    out.cluster = (first.flags & kSegHasCellCluster) != 0;
    out.assignment_confidence = (first.flags & kSegHasAssignmentConfidence) != 0;
    out.molecule_clusters = (first.flags & kSegHasCluster) != 0 ||
                            (meta.flags & kChunkHasCluster) != 0;
    out.lifespan = (first.flags & kSegHasLifespan) != 0;
    return out;
}

/// One pass over the chunks' `.cells` fragments, in cell order. Checks that
/// every cell of the piece appears exactly once; collects the per-label
/// molecule sums the QC rule's fallback needs when `collect_sums` is set.
class ChunkCellRows {
public:
    ChunkCellRows(const std::string& dir, const std::vector<int>& chunk_ids,
                  std::uint64_t section_fingerprint, int n_cells, bool collect_sums)
        : dir_(dir), chunk_ids_(chunk_ids), section_fingerprint_(section_fingerprint),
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
            if (marker.value("section_fingerprint", std::uint64_t{0}) != section_fingerprint_) {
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
    std::uint64_t section_fingerprint_ = 0;
    int n_cells_ = 0;
    bool collect_sums_ = false;
    std::size_t chunk_at_ = 0;
    std::unique_ptr<CellFragmentReader> reader_;
    std::int32_t expected_next_ = 1;
    std::map<int, long long> label_sums_;
};

/// The cell-stats row of a fragment record (the QC inputs included).
CellStatsRow final_cell_row(const FinalCell& cell) {
    CellStatsRow row;
    row.x = cell.x;
    row.y = cell.y;
    row.z = cell.z;
    row.n_transcripts = cell.n_transcripts;
    row.area = cell.area;
    row.density = cell.density;
    row.elongation = cell.elongation;
    row.avg_confidence = cell.avg_confidence;
    row.avg_assignment_confidence = cell.avg_assignment_confidence;
    row.max_cluster_frac = cell.max_cluster_frac;
    row.lifespan = cell.lifespan;
    row.cluster = cell.cluster;
    row.second_cluster_count = cell.second_cluster_count;
    row.prior_counts.reserve(cell.prior_counts.size());
    for (const auto& [label, count] : cell.prior_counts) {
        row.prior_counts.emplace_back(label, count);
    }
    return row;
}

/// One piece's cell stats as a streaming row source: the rows are built from
/// the `.cells` fragments one block at a time, with the piece's cell id offset
/// and `component` value (the run's one table).
class ChunkCellStatsRows : public CellStatsRowSource {
public:
    ChunkCellStatsRows(const std::string& dir, const std::vector<int>& chunk_ids,
                       std::uint64_t section_fingerprint, int n_cells,
                       const CellStatsColumns& columns, const std::map<int, long long>& totals,
                       const std::map<int, long long>& label_sums, QcFlagSummary* qc,
                       std::vector<std::string>* flags, std::int64_t cell_offset = 0,
                       std::int32_t section = 0)
        : columns_(columns), totals_(totals), label_sums_(label_sums), qc_(qc), flags_(flags),
          cell_offset_(cell_offset), section_(section),
          rows_(dir, chunk_ids, section_fingerprint, n_cells, /*collect_sums=*/false) {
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
            std::vector<const char*> cell_flags;
            out->push_back(make_row(cell, &cell_flags));
            add_to_summary(qc_, cell_flags);
            if (flags_) flags_->push_back(out->back().qc_flags);
        }
        return true;
    }

private:
    CellStatsTableRow make_row(const FinalCell& cell, std::vector<const char*>* cell_flags) const {
        CellStatsTableRow row;
        row.name = cell_name(cell.global + cell_offset_);
        row.section = section_;
        const CellStatsRow values = final_cell_row(cell);
        row.values = cell_stats_values(values, columns_);
        QcCellStats qc;
        qc.n_transcripts = static_cast<int>(cell.n_transcripts);
        qc.second_cluster_count = cell.second_cluster_count;
        if (columns_.assignment_confidence) {
            qc.avg_assignment_confidence = cell.avg_assignment_confidence;
        }
        qc.prior_counts = values.prior_counts;
        *cell_flags = qc_flags_of_cell(qc, totals_);
        row.qc_flags = qc_flag_string(*cell_flags);
        return row;
    }

    const CellStatsColumns columns_;
    const std::map<int, long long> totals_;
    const std::map<int, long long> label_sums_;
    QcFlagSummary* qc_ = nullptr;
    std::vector<std::string>* flags_ = nullptr;
    std::int64_t cell_offset_ = 0;
    std::int32_t section_ = 0;
    ChunkCellRows rows_;
};

/// The cell-stats rows of every piece, piece after piece: one source for the
/// run's table writer. Each piece's QC prepass and its row source are created
/// when the writer reaches it.
class RunCellStatsRows : public CellStatsRowSource {
public:
    struct Section {
        std::string dir;
        std::vector<int> chunk_ids;
        std::uint64_t section_fingerprint = 0;
        int n_cells = 0;
        CellStatsColumns columns;
        std::map<int, long long> prior_totals;
        std::int64_t cell_offset = 0;
        int section = 0;
        QcFlagSummary* qc = nullptr;
        std::vector<std::string>* flags = nullptr;
    };

    explicit RunCellStatsRows(std::vector<Section> sections) {
        states_.reserve(sections.size());
        for (auto& section : sections) {
            auto state = std::make_unique<State>();
            state->section = std::move(section);
            states_.push_back(std::move(state));
        }
    }

    bool next(std::vector<CellStatsTableRow>* out, std::size_t max_rows) override {
        out->clear();
        while (out->empty() && state_at_ < states_.size()) {
            State& state = *states_[state_at_];
            if (!state.rows) start(state);
            if (state.rows->next(out, max_rows)) return true;
            state.rows.reset();
            std::map<int, long long>().swap(state.totals);
            std::map<int, long long>().swap(state.label_sums);
            ++state_at_;
        }
        return false;
    }

private:
    struct State {
        Section section;
        std::map<int, long long> totals;
        std::map<int, long long> label_sums;
        std::unique_ptr<ChunkCellStatsRows> rows;
    };

    void start(State& state) {
        Section& section = state.section;
        {
            ChunkCellRows cells(section.dir, section.chunk_ids, section.section_fingerprint,
                                section.n_cells, /*collect_sums=*/true);
            FinalCell cell;
            while (cells.next(&cell)) {
            }
            cells.finish();
            state.label_sums = cells.label_sums();
        }
        state.totals = qc_prior_label_totals(state.label_sums, section.prior_totals);
        state.rows = std::make_unique<ChunkCellStatsRows>(
            section.dir, section.chunk_ids, section.section_fingerprint, section.n_cells, section.columns,
            state.totals, state.label_sums, section.qc, section.flags, section.cell_offset,
            section.section);
    }

    std::vector<std::unique_ptr<State>> states_;
    std::size_t state_at_ = 0;
};

// ============================================================================
// The run's count matrices, straight from the chunks' streams
// ============================================================================

/// One chunk's kept cells: the range of final cell ids it owns (they are
/// consecutive) and the number of non-zeros its rows have.
struct ChunkStreamCellRange {
    int chunk_id = 0;
    std::int32_t first_cell = 0;
    int n_cells = 0;
};

/// The rows of one piece's count (or expected-count) matrix, rebuilt from the
/// chunk streams and written once: the finalisation records only how many
/// non-zeros each of its cells has (the 10x layout needs the total before the
/// first row), the rows themselves come from `chunk-<id>.fin` plus the store's
/// gene column, or from the `.seg` expected-count block. Gene ids are mapped
/// to the run's gene list and cells shifted by the piece's cell offset.
class ChunkStreamMatrixRows : public CountMatrixRowSource {
public:
    enum class Kind { Counts, Expected };

    ChunkStreamMatrixRows(const std::string& dir, std::vector<ChunkStreamCellRange> ranges,
                          int n_genes, Kind kind, std::uint64_t stitch_fingerprint,
                          std::vector<int> gene_pos, std::int64_t cell_offset)
        : dir_(dir), ranges_(std::move(ranges)), n_genes_(n_genes), kind_(kind),
          stitch_fingerprint_(stitch_fingerprint), gene_pos_(std::move(gene_pos)),
          cell_offset_(cell_offset) {}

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
            const ChunkStore store(dir_);
            ChunkRowStream rows(store, range.chunk_id);
            const std::int32_t first = range.first_cell;
            const std::int32_t last = range.first_cell + range.n_cells - 1;
            while (rows.next()) {
                const std::int32_t gene = rows.row().gene;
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
                row.cell = static_cast<std::int32_t>(first + i + cell_offset_);
                for (std::size_t k = 0; k < entries.size();) {
                    const std::int32_t gene = entries[k].first;
                    float value = entries[k].second;
                    for (++k; k < entries.size() && entries[k].first == gene; ++k) {
                        value += entries[k].second;
                    }
                    if (gene < 0 || static_cast<std::size_t>(gene) >= gene_pos_.size()) continue;
                    row.genes.push_back(gene_pos_[static_cast<std::size_t>(gene)]);
                    row.values.push_back(value);
                }
                rows_.push_back(std::move(row));
            }
            return;
        }
        // Expected counts: the `.seg` block of every version the chunk keeps.
        // The block is the row-major matrix's, so a version's (cell, gene)
        // pairs are sorted and unique: its rows are the entries themselves.
        ChunkSegMeta seg_meta;
        std::vector<ChunkSegExpected> expected;
        read_chunk_seg_expected(chunk_seg_path(dir_, range.chunk_id), &seg_meta, &expected);
        const std::vector<std::int32_t> map =
            read_chunk_map(dir_, range.chunk_id, seg_meta.n_cells, stitch_fingerprint_);
        std::size_t at = 0;
        for (int ci = 0; ci < seg_meta.n_cells; ++ci) {
            const std::size_t begin = at;
            while (at < expected.size() && expected[at].cell == ci + 1) ++at;
            const std::int32_t g = map[static_cast<std::size_t>(ci)];
            if (g <= 0) continue;
            CountMatrixRow row;
            row.cell = static_cast<std::int32_t>(g + cell_offset_);
            for (std::size_t k = begin; k < at; ++k) {
                const int gene = expected[k].gene;
                if (gene < 0 || static_cast<std::size_t>(gene) >= gene_pos_.size()) continue;
                row.genes.push_back(gene_pos_[static_cast<std::size_t>(gene)]);
                row.values.push_back(expected[k].weight);
            }
            rows_.push_back(std::move(row));
        }
    }

    std::string dir_;
    std::vector<ChunkStreamCellRange> ranges_;
    int n_genes_ = 0;
    Kind kind_ = Kind::Counts;
    std::uint64_t stitch_fingerprint_ = 0;
    std::vector<int> gene_pos_;
    std::int64_t cell_offset_ = 0;
    std::size_t range_at_ = 0;
    std::size_t row_at_ = 0;
    std::vector<CountMatrixRow> rows_;
    CountMatrixRow row_;
};

/// The count-matrix rows of every piece, piece after piece.
class RunMatrixRows : public CountMatrixRowSource {
public:
    explicit RunMatrixRows(std::vector<std::unique_ptr<ChunkStreamMatrixRows>> sources)
        : sources_(std::move(sources)) {}

    bool next() override {
        while (at_ < sources_.size()) {
            if (sources_[at_]->next()) return true;
            sources_[at_].reset();
            ++at_;
        }
        return false;
    }
    const CountMatrixRow& row() const override { return sources_[at_]->row(); }

private:
    std::vector<std::unique_ptr<ChunkStreamMatrixRows>> sources_;
    std::size_t at_ = 0;
};

/// One stitched piece prepared for the run's output stage.
struct FinalizeSectionState {
    int section = 0;
    const ChunkStoreSection* info = nullptr;
    std::vector<int> chunk_ids;
    ChunkFinalizeResult result;
    std::uint64_t stitch_fingerprint = 0;
    std::uint64_t section_fingerprint = 0;
    ChunkSegMeta first_seg;
    MoleculeTableColumns molecule_columns;
    CellStatsColumns cell_columns;
    bool seg_cluster = false;
    bool is_3d = false;
    bool polygons_traced = true;
    std::map<int, long long> prior_totals;
    std::int64_t assigned = 0;
    std::int64_t noise = 0;
    std::int64_t molecules = 0;
    std::int64_t cell_offset = 0;
    std::vector<std::string> qc_flags;
};

/// Finalise the chunks of every stitched piece, then write the run's output
/// files once from the fragments: molecule table, cell stats, polygons (when
/// requested) and the count matrices last.
ChunkFinalizeRunResult finalize_run_impl(const std::string& dir,
                                         const std::vector<int>& section_ids,
                                         const ChunkFinalizeOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    ChunkStore store(dir);
    const ChunkStoreMeta& meta = store.meta();
    fs::create_directories(chunk_final_dir(dir));
    std::vector<FinalizeSectionState> states;
    states.reserve(section_ids.size());
    ChunkFinalizeRunResult run_result;

    for (int section_id : section_ids) {
        const auto section_start = std::chrono::steady_clock::now();
        std::vector<ChunkStoreChunk> chunks;
        for (const auto& c : meta.chunks) {
            if (c.section == section_id) chunks.push_back(c);
        }
        if (chunks.empty()) {
            throw std::runtime_error("chunk finalize: the store has no chunk of tissue section " +
                                     std::to_string(section_id));
        }
        std::sort(chunks.begin(), chunks.end(),
                  [](const ChunkStoreChunk& a, const ChunkStoreChunk& b) { return a.id < b.id; });
        const ChunkStoreSection* info = nullptr;
        for (const auto& c : meta.sections) {
            if (c.id == section_id) info = &c;
        }
        if (!info) throw std::runtime_error("chunk finalize: no gene table of the section");
        const std::optional<ChunkStitchResult> stitch = read_stitch_record(dir, section_id);
        if (!stitch || stitch->fingerprint == 0) {
            throw std::runtime_error("chunk finalize: the chunks of section " +
                                     std::to_string(section_id) + " are not stitched yet");
        }
        const std::uint64_t stitch_fingerprint = stitch->fingerprint;
        const int n_cells = stitch->n_cells;
        const StitchDiagnostics stitch_diag = stitch->diag;

        std::vector<double> z_breaks;
        if (info->is_3d && (options.output_style == OutputStyle::Parquet ||
                             options.polygon_format != PolygonFormat::None || options.plot)) {
            std::vector<int> all_ids;
            for (const auto& chunk : chunks) all_ids.push_back(chunk.id);
            z_breaks = section_z_breaks(dir, all_ids, options.max_z_slices);
        }
        std::vector<int> chunk_ids;
        FinalizeSectionState p;
        p.section = section_id;
        p.info = info;
        p.stitch_fingerprint = stitch_fingerprint;
        p.section_fingerprint = section_final_fingerprint(stitch_fingerprint, options);
        p.is_3d = info->is_3d;
        p.result.section = section_id;
        p.result.n_cells = n_cells;
        p.result.far_molecules = stitch_diag.far_molecules;
        p.first_seg = read_chunk_seg_meta(chunk_seg_path(dir, chunks.front().id));
        p.seg_cluster = (p.first_seg.flags & kSegHasCluster) != 0;
        p.molecule_columns.transcript_id = (meta.flags & kChunkHasTranscriptId) != 0;
        p.molecule_columns.z = info->is_3d;
        p.molecule_columns.confidence = true;
        p.molecule_columns.cluster =
            p.seg_cluster || (meta.flags & kChunkHasCluster) != 0;
        p.molecule_columns.ncv_color = (p.first_seg.flags & kSegHasNcv) != 0;
        p.molecule_columns.assignment_confidence =
            (p.first_seg.flags & kSegHasAssignmentConfidence) != 0;
        p.molecule_columns.prior = (meta.flags & kChunkHasPrior) != 0;
        p.cell_columns = cell_stat_columns(p.first_seg, meta, info->is_3d);
        p.result.chunks.reserve(chunks.size());
        chunk_ids.reserve(chunks.size());
        std::int64_t prior_assigned = 0, prior_noise = 0, molecules = 0;
        for (const auto& chunk : chunks) {
            ChunkFinalizeChunk final_chunk;
            const MemoryStage stage("finalisation", section_id, chunk.id,
                                    chunk.core_rows + chunk.halo_rows);
            ChunkReportSummary summary;
            ChunkFinalizeOptions chunk_options = options;
            if (options.plot) chunk_options.report_summary = &summary;
            const FinalChunkStats stats =
                finalize_one_chunk(dir, chunk, static_cast<int>(info->gene_names.size()),
                                   static_cast<int>(chunks.size()), stitch_fingerprint,
                                   chunk_options, z_breaks, &final_chunk);
            chunk_ids.push_back(chunk.id);
            p.result.chunks.push_back(final_chunk);
            for (const auto& [label, count] : stats.prior_totals) p.prior_totals[label] += count;
            prior_assigned += stats.assigned_rows;
            prior_noise += stats.noise_rows;
            molecules += chunk.core_rows;
            release_free_heap();
        }
        int total_kept = 0;
        for (const auto& c : p.result.chunks) total_kept += c.n_kept;
        if (total_kept != n_cells) {
            throw std::runtime_error("chunk finalize: the chunks keep " +
                                     std::to_string(total_kept) +
                                     " cells but the stitch numbered " + std::to_string(n_cells));
        }
        p.polygons_traced = std::none_of(
            p.result.chunks.begin(), p.result.chunks.end(),
            [](const ChunkFinalizeChunk& c) { return c.polygons_failed; });
        if (!p.polygons_traced) p.result.n_optional_failures = 1;
        p.chunk_ids = std::move(chunk_ids);
        p.assigned = prior_assigned;
        p.noise = prior_noise;
        p.molecules = molecules;
        p.result.molecules = molecules;
        p.result.noise_molecules = p.noise;
        // The piece's summary line is written after the outputs (the old per-piece merge time).
        (void)section_start;
        states.push_back(std::move(p));
    }
    if (states.empty()) throw std::runtime_error("chunk finalize: no sections to write");

    const bool multi = options.multi_section || states.size() >= 2;
    std::int64_t cell_offset = 0;
    std::vector<std::vector<std::string>> section_genes;
    section_genes.reserve(states.size());
    std::int64_t total_molecules = 0;
    for (auto& p : states) {
        p.cell_offset = cell_offset;
        cell_offset += p.result.n_cells;
        section_genes.push_back(p.info->gene_names);
        total_molecules += p.molecules;
    }
    const std::int64_t total_cells = cell_offset;
    const std::vector<std::string> run_genes =
        multi ? union_gene_names(section_genes) : states.front().info->gene_names;
    std::vector<std::vector<int>> gene_pos(states.size());
    for (std::size_t i = 0; i < states.size(); ++i) {
        const auto& genes = states[i].info->gene_names;
        gene_pos[i].resize(genes.size());
        if (!multi) {
            for (std::size_t g = 0; g < genes.size(); ++g) gene_pos[i][g] = static_cast<int>(g);
        } else {
            for (std::size_t g = 0; g < genes.size(); ++g) {
                const auto it = std::lower_bound(run_genes.begin(), run_genes.end(), genes[g]);
                if (it == run_genes.end() || *it != genes[g]) {
                    throw std::runtime_error("chunk finalize: gene '" + genes[g] +
                                             "' is missing from the merged gene list");
                }
                gene_pos[i][g] = static_cast<int>(it - run_genes.begin());
            }
        }
    }

    // The order of the monolith's output stage: the molecule table, the cell
    // stats, the polygons and the count matrix last (pipelines such as sopa
    // take it as the sign of a finished run).
    int merge_failures = 0;
    {
        std::optional<MemoryStage> stage;
        stage.emplace("molecule table", states.front().section, 0, total_molecules);
        run_control::set_stage("writing the molecule table");
        if (options.log) spdlog::info("Saving segmented molecule table...");
        run_control::test_fail_point("molecule_table");
        MoleculeTableColumns columns = states.front().molecule_columns;
        for (const auto& p : states) {
            columns.transcript_id = columns.transcript_id || p.molecule_columns.transcript_id;
            columns.z = columns.z || p.molecule_columns.z;
            columns.confidence = columns.confidence || p.molecule_columns.confidence;
            columns.cluster = columns.cluster || p.molecule_columns.cluster;
            columns.ncv_color = columns.ncv_color || p.molecule_columns.ncv_color;
            columns.assignment_confidence =
                columns.assignment_confidence || p.molecule_columns.assignment_confidence;
            columns.prior = columns.prior || p.molecule_columns.prior;
        }
        columns.section = multi;
        MoleculeTableWriter writer(options.paths.segmented_df, options.output_style, run_genes,
                                   columns);
        MoleculeTableRow out;
        for (std::size_t pi = 0; pi < states.size(); ++pi) {
            FinalizeSectionState& p = states[pi];
            MoleculeTableStream stream(dir, p.chunk_ids);
            std::int64_t rows = 0;
            while (stream.next()) {
                const ChunkStoreRow& row = stream.row();
                const ChunkSegMolecule& mol = stream.seg();
                out.transcript_id = row.transcript_id;
                out.cell = stream.cell();
                if (out.cell > 0) out.cell += p.cell_offset;
                if (row.gene >= 1 && row.gene <= static_cast<int>(gene_pos[pi].size())) {
                    out.gene = gene_pos[pi][static_cast<std::size_t>(row.gene - 1)] + 1;
                } else {
                    out.gene = row.gene;
                }
                out.x = row.x;
                out.y = row.y;
                out.z = row.z;
                out.confidence = mol.confidence;
                out.cluster = p.seg_cluster ? mol.cluster : row.cluster;
                out.ncv_color =
                    packed_hex_color(std::string_view(mol.ncv_color.data(), mol.ncv_color.size()));
                out.assignment_confidence = mol.assignment_confidence;
                out.prior = row.prior;
                out.section = p.section;
                writer.add(out);
                ++rows;
            }
            writer.flush_batch();
            spdlog::info("Merged the molecule table of {} chunks: {} rows.", p.chunk_ids.size(),
                         format_count(rows));
        }
        writer.finish();
    }
    {
        std::optional<MemoryStage> stage;
        stage.emplace("cell stats", states.front().section, 0, total_molecules);
        run_control::set_stage("writing the cell stats");
        if (options.log) spdlog::info("Saving cell stats...");
        run_control::test_fail_point("cell_stats");
        CellStatsColumns columns = states.front().cell_columns;
        for (const auto& p : states) {
            columns.is_3d = columns.is_3d || p.cell_columns.is_3d;
            columns.cluster = columns.cluster || p.cell_columns.cluster;
            columns.assignment_confidence =
                columns.assignment_confidence || p.cell_columns.assignment_confidence;
            columns.molecule_clusters =
                columns.molecule_clusters || p.cell_columns.molecule_clusters;
            columns.lifespan = columns.lifespan || p.cell_columns.lifespan;
        }
        const bool loom_flags =
            options.output_style != OutputStyle::Parquet && options.count_matrix_format != "tsv";
        std::vector<RunCellStatsRows::Section> configs;
        configs.reserve(states.size());
        for (auto& p : states) {
            RunCellStatsRows::Section config;
            config.dir = dir;
            config.chunk_ids = p.chunk_ids;
            config.section_fingerprint = p.section_fingerprint;
            config.n_cells = p.result.n_cells;
            config.columns = columns;
            config.prior_totals = p.prior_totals;
            config.cell_offset = p.cell_offset;
            config.section = p.section;
            config.qc = &p.result.qc_summary;
            config.flags = loom_flags ? &p.qc_flags : nullptr;
            p.result.qc_summary.n_cells = p.result.n_cells;
            configs.push_back(std::move(config));
        }
        RunCellStatsRows rows(std::move(configs));
        save_cell_stats_rows(rows, columns.names(), options.output_style, options.paths.cell_stats,
                             multi);
        for (const auto& p : states) {
            spdlog::info("QC flags: {}/{} cells flagged", p.result.qc_summary.n_flagged_cells,
                         p.result.n_cells);
            for (const auto& [flag_name, flag_count] : p.result.qc_summary.per_flag) {
                spdlog::info("  QC flag '{}': {} cell(s) ({:.1f}%)", flag_name, flag_count,
                             100.0 * static_cast<double>(flag_count) /
                                 static_cast<double>(std::max(1, p.result.n_cells)));
            }
        }
    }
    {
        const bool parquet = options.output_style == OutputStyle::Parquet;
        const bool want_polygons = parquet || options.polygon_format != PolygonFormat::None;
        if (want_polygons) {
            if (options.log) spdlog::info("Saving cell polygons...");
            std::optional<MemoryStage> stage;
            stage.emplace("polygons", states.front().section, 0, total_molecules);
            std::vector<SectionFile> files_2d, files_3d;
            bool any_traced = false;
            for (const auto& p : states) {
                if (!p.polygons_traced) continue;
                any_traced = true;
                for (int id : p.chunk_ids) {
                    const std::string p2 = polygon_fragment_path(dir, id, /*stack=*/false, parquet);
                    if (fs::exists(p2)) files_2d.push_back({p2, p.section, p.cell_offset});
                    if (p.is_3d) {
                        const std::string p3 =
                            polygon_fragment_path(dir, id, /*stack=*/true, parquet);
                        if (fs::exists(p3)) files_3d.push_back({p3, p.section, p.cell_offset});
                    }
                }
            }
            if (files_2d.empty()) {
                if (any_traced) {
                    spdlog::warn("Chunk finalize: no chunk wrote polygons; the polygon files are "
                                 "not written.");
                }
            } else {
                const bool merge_ok = run_optional_output_stage(
                    "polygons_merge", "merging the cell polygons",
                    "The polygon files are not written.", [&]() {
                        if (parquet) {
                            if (multi) {
                                merge_parquet_tables(files_2d, options.paths.polygons_2d);
                                if (!files_3d.empty()) {
                                    merge_parquet_tables(files_3d, options.paths.polygons_3d);
                                }
                            } else {
                                const auto paths_of = [](const std::vector<SectionFile>& files) {
                                    std::vector<std::string> paths;
                                    for (const auto& file : files) paths.push_back(file.path);
                                    return paths;
                                };
                                concat_parquet_tables(paths_of(files_2d), options.paths.polygons_2d);
                                if (!files_3d.empty()) {
                                    concat_parquet_tables(paths_of(files_3d),
                                                          options.paths.polygons_3d);
                                }
                            }
                        } else {
                            merge_geojson_polygons(files_2d, options.paths.polygons_2d,
                                                   options.polygon_format, /*stack=*/false);
                            if (!files_3d.empty()) {
                                merge_geojson_polygons(files_3d, options.paths.polygons_3d,
                                                       options.polygon_format, /*stack=*/true);
                            }
                        }
                    });
                if (!merge_ok) {
                    ++merge_failures;
                } else {
                    spdlog::info("Merged the polygons of {} chunks into '{}'.", files_2d.size(),
                                 options.paths.polygons_2d);
                }
            }
        }
    }
    {
        std::optional<MemoryStage> stage;
        stage.emplace("count matrices", states.front().section, 0, total_molecules);
        run_control::set_stage("writing the count matrix");
        if (options.log) spdlog::info("Saving count matrix...");
        run_control::test_fail_point("counts");
        const bool loom_flags =
            options.output_style != OutputStyle::Parquet && options.count_matrix_format != "tsv";
        bool has_expected = true;
        for (const auto& p : states) {
            has_expected = has_expected &&
                           (p.first_seg.flags & kSegHasExpectedCounts) != 0;
        }
        struct MatrixSection {
            std::vector<ChunkStreamCellRange> ranges;
            std::int64_t counts_nnz = 0;
            std::int64_t expected_nnz = 0;
        };
        std::vector<MatrixSection> matrix_sections(states.size());
        std::int64_t counts_nnz_total = 0, expected_nnz_total = 0;
        for (std::size_t i = 0; i < states.size(); ++i) {
            for (const auto& chunk : states[i].result.chunks) {
                if (chunk.n_kept <= 0) continue;
                matrix_sections[i].ranges.push_back(
                    ChunkStreamCellRange{chunk.chunk_id, chunk.first_cell, chunk.n_kept});
                matrix_sections[i].counts_nnz += chunk.counts;
                matrix_sections[i].expected_nnz += chunk.expected;
            }
            counts_nnz_total += matrix_sections[i].counts_nnz;
            expected_nnz_total += matrix_sections[i].expected_nnz;
        }
        auto make_rows = [&](ChunkStreamMatrixRows::Kind kind) {
            std::vector<std::unique_ptr<ChunkStreamMatrixRows>> sources;
            sources.reserve(states.size());
            for (std::size_t i = 0; i < states.size(); ++i) {
                sources.push_back(std::make_unique<ChunkStreamMatrixRows>(
                    dir, matrix_sections[i].ranges,
                    static_cast<int>(states[i].info->gene_names.size()), kind,
                    states[i].stitch_fingerprint, gene_pos[i], states[i].cell_offset));
            }
            return std::make_unique<RunMatrixRows>(std::move(sources));
        };
        std::vector<std::string> names(static_cast<std::size_t>(total_cells));
        for (std::int64_t i = 0; i < total_cells; ++i) {
            names[static_cast<std::size_t>(i)] = cell_name(i + 1);
        }
        const int n_genes = static_cast<int>(run_genes.size());
        if (options.output_style == OutputStyle::Parquet) {
            if (has_expected) {
                auto expected = make_rows(ChunkStreamMatrixRows::Kind::Expected);
                save_matrix_rows_to_10x_h5(*expected, expected_nnz_total, total_cells, n_genes,
                                           run_genes, names, options.paths.counts_expected,
                                           /*integer_values=*/false);
            }
            auto counts = make_rows(ChunkStreamMatrixRows::Kind::Counts);
            save_matrix_rows_to_10x_h5(*counts, counts_nnz_total, total_cells, n_genes, run_genes,
                                       names, options.paths.counts);
        } else if (options.count_matrix_format == "tsv") {
            if (has_expected) {
                auto expected = make_rows(ChunkStreamMatrixRows::Kind::Expected);
                save_matrix_rows_to_tsv(*expected, total_cells, n_genes, run_genes, names,
                                        options.paths.counts_expected);
            }
            auto counts = make_rows(ChunkStreamMatrixRows::Kind::Counts);
            save_matrix_rows_to_tsv(*counts, total_cells, n_genes, run_genes, names,
                                    options.paths.counts);
        } else {
            LoomColAttrs col_attrs;
            if (loom_flags) {
                std::vector<std::string> all_flags;
                all_flags.reserve(static_cast<std::size_t>(total_cells));
                for (auto& p : states) {
                    all_flags.insert(all_flags.end(),
                                     std::make_move_iterator(p.qc_flags.begin()),
                                     std::make_move_iterator(p.qc_flags.end()));
                    std::vector<std::string>().swap(p.qc_flags);
                }
                col_attrs["qc_flags"] = std::move(all_flags);
                if (multi) {
                    std::vector<double> section_values;
                    section_values.reserve(static_cast<std::size_t>(total_cells));
                    for (const auto& p : states) {
                        section_values.insert(section_values.end(),
                                          static_cast<std::size_t>(p.result.n_cells),
                                          static_cast<double>(p.section));
                    }
                    col_attrs["section"] = std::move(section_values);
                }
            }
            auto counts = make_rows(ChunkStreamMatrixRows::Kind::Counts);
            std::unique_ptr<CountMatrixRowSource> expected;
            LoomLayerRows layers;
            if (has_expected) {
                expected = make_rows(ChunkStreamMatrixRows::Kind::Expected);
                layers.emplace_back("expected", expected.get());
            }
            save_matrix_rows_to_loom(*counts, layers, total_cells, n_genes, run_genes, names,
                                     options.paths.counts, col_attrs);
        }
    }

    for (auto& p : states) {
        spdlog::info("Section {}: {} cells, {} molecules ({} noise) written to '{}' ({:.1f} s).",
                     p.section, p.result.n_cells, format_count(p.molecules),
                     format_count(p.noise), options.paths.segmented_df,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        run_result.n_optional_failures += p.result.n_optional_failures;
        run_result.sections.push_back(std::move(p.result));
    }
    run_result.n_optional_failures += merge_failures;
    return run_result;
}

}  // namespace

// ============================================================================
// Public entry points
// ============================================================================

CellStatsColumns chunk_cell_stats_columns(const std::string& dir, int section) {
    ChunkStore store(dir);
    const ChunkStoreMeta& meta = store.meta();
    int first_chunk = 0;
    for (const auto& c : meta.chunks) {
        if (c.section == section && (first_chunk == 0 || c.id < first_chunk)) first_chunk = c.id;
    }
    if (first_chunk == 0) {
        throw std::runtime_error("chunk finalize: the store has no chunk of tissue section " +
                                 std::to_string(section));
    }
    bool is_3d = false;
    for (const auto& c : meta.sections) {
        if (c.id == section) is_3d = c.is_3d;
    }
    return cell_stat_columns(read_chunk_seg_meta(chunk_seg_path(dir, first_chunk)), meta, is_3d);
}

void for_each_final_cell(const std::string& dir, int section,
                         const std::function<void(const ChunkFinalCell&)>& fn) {
    ChunkStore store(dir);
    const ChunkStoreMeta& meta = store.meta();
    std::vector<int> ids;
    for (const auto& c : meta.chunks) {
        if (c.section == section) ids.push_back(c.id);
    }
    if (ids.empty()) {
        throw std::runtime_error("chunk finalize: the store has no chunk of tissue section " +
                                 std::to_string(section));
    }
    std::sort(ids.begin(), ids.end());
    std::ifstream marker_in(chunk_final_marker_path(dir, ids.front()));
    if (!marker_in) {
        throw std::runtime_error("chunk finalize: chunk " + std::to_string(ids.front()) +
                                 " has no finalisation marker");
    }
    nlohmann::json marker;
    marker_in >> marker;
    const std::uint64_t section_fingerprint = marker.value("section_fingerprint", std::uint64_t{0});
    const std::optional<ChunkStitchResult> stitch = read_stitch_record(dir, section);
    ChunkCellRows cells(dir, ids, section_fingerprint, stitch ? stitch->n_cells : 0,
                        /*collect_sums=*/false);
    FinalCell cell;
    while (cells.next(&cell)) {
        ChunkFinalCell out;
        out.id = cell.global;
        out.row = final_cell_row(cell);
        fn(out);
    }
    cells.finish();
}

std::string chunk_final_dir(const std::string& dir) {
    return (fs::path(dir) / "final").string();
}
std::string chunk_final_cells_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkFinalCells, chunk_id);
}
std::string chunk_final_marker_path(const std::string& dir, int chunk_id) {
    return scratch_path(dir, ScratchKind::ChunkFinalMarker, chunk_id);
}

ChunkFinalizeRunResult finalize_chunk_run(const std::string& dir,
                                          const std::vector<int>& section_ids,
                                          const ChunkFinalizeOptions& options) {
    return finalize_run_impl(dir, section_ids, options);
}

ChunkFinalizeResult finalize_chunks(const std::string& dir, int section,
                                    const ChunkFinalizeOptions& options) {
    ChunkFinalizeRunResult run = finalize_chunk_run(dir, {section}, options);
    if (run.sections.empty()) {
        throw std::runtime_error("chunk finalize: no result of tissue section " +
                                 std::to_string(section));
    }
    ChunkFinalizeResult result = std::move(run.sections.front());
    result.n_optional_failures = run.n_optional_failures;
    return result;
}

}  // namespace baysor
