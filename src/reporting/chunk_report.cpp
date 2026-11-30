// One pair of HTML reports for a run whose tissue pieces are cut into chunks
// (see chunk_report.h). The summary format is a small versioned binary file so
// that a report can be rebuilt from the scratch results without loading a
// whole piece.

#include "baysor/reporting/chunk_report.h"

#include "baysor/data_loading/chunk_stitch.h"
#include "baysor/reporting/report_image.h"
#include "baysor/utils/resource_estimate.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/io/api.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/reader.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace baysor {

namespace {

namespace fs = std::filesystem;

constexpr char kSummaryMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'R', 'E', 'P', '\0', '\0', '\0'};
constexpr std::int32_t kSummaryVersion = 1;
constexpr std::int32_t kHasCells = 1 << 0;
constexpr std::int32_t kHasPolygons = 1 << 1;
constexpr std::int32_t kHasQc = 1 << 2;
constexpr std::int32_t kHasTrace = 1 << 3;

template <class T>
void put(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!out) throw std::runtime_error("chunk report: cannot write the summary");
}

template <class T>
T get(std::ifstream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("chunk report: a summary is truncated");
    return value;
}

void put_string(std::ofstream& out, const std::string& s) {
    const std::int32_t n = static_cast<std::int32_t>(s.size());
    put(out, n);
    if (n > 0) out.write(s.data(), n);
    if (!out) throw std::runtime_error("chunk report: cannot write the summary");
}

std::string get_string(std::ifstream& in) {
    const std::int32_t n = get<std::int32_t>(in);
    if (n < 0 || n > (1 << 28)) throw std::runtime_error("chunk report: a summary string is invalid");
    std::string s(static_cast<std::size_t>(n), '\0');
    if (n > 0) in.read(s.data(), n);
    if (!in) throw std::runtime_error("chunk report: a summary is truncated");
    return s;
}

std::uint32_t ncv_rgb(const std::array<char, 7>& hex) {
    if (hex[0] != '#') return 0;
    auto digit = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    };
    return (static_cast<std::uint32_t>(digit(hex[1])) << 20) |
           (static_cast<std::uint32_t>(digit(hex[2])) << 16) |
           (static_cast<std::uint32_t>(digit(hex[3])) << 12) |
           (static_cast<std::uint32_t>(digit(hex[4])) << 8) |
           (static_cast<std::uint32_t>(digit(hex[5])) << 4) |
           static_cast<std::uint32_t>(digit(hex[6]));
}

int cell_id_from_name(const std::string& name) {
    const std::size_t at = name.find_last_of('_');
    const std::string digits = at == std::string::npos ? name : name.substr(at + 1);
    if (digits.empty() || digits.find_first_not_of("0123456789") != std::string::npos) return 0;
    try {
        return std::stoi(digits);
    } catch (...) {
        return 0;
    }
}

void write_trace(std::ofstream& out, const ChunkReportTrace& trace) {
    put<std::int32_t>(out, static_cast<std::int32_t>(trace.n_components.size()));
    for (const auto& step : trace.n_components) {
        put<std::int32_t>(out, static_cast<std::int32_t>(step.size()));
        for (const auto& [threshold, count] : step) {
            put<std::int32_t>(out, threshold);
            put<std::int32_t>(out, count);
        }
    }
    const BmmStabilityStats& s = trace.stability;
    put(out, s.history_window);
    put(out, s.change_iters);
    put(out, s.change_frac);
    put(out, s.drift_iters);
    put(out, s.n_cells_end);
    put(out, s.cell_drift);
    put(out, s.plateau_iter);
    put(out, s.n_iters_run);
    put(out, s.iters_cap);
}

ChunkReportTrace read_trace(std::ifstream& in) {
    ChunkReportTrace trace;
    const std::int32_t n_steps = get<std::int32_t>(in);
    if (n_steps < 0 || n_steps > (1 << 26)) throw std::runtime_error("chunk report: a trace is invalid");
    trace.n_components.resize(static_cast<std::size_t>(n_steps));
    for (auto& step : trace.n_components) {
        const std::int32_t n = get<std::int32_t>(in);
        if (n < 0 || n > (1 << 26)) throw std::runtime_error("chunk report: a trace is invalid");
        for (std::int32_t i = 0; i < n; ++i) {
            const std::int32_t threshold = get<std::int32_t>(in);
            const std::int32_t count = get<std::int32_t>(in);
            step[threshold] = count;
        }
    }
    BmmStabilityStats& s = trace.stability;
    s.history_window = get<std::int32_t>(in);
    s.change_iters = get<std::int32_t>(in);
    s.change_frac = get<double>(in);
    s.drift_iters = get<std::int32_t>(in);
    s.n_cells_end = get<std::int32_t>(in);
    s.cell_drift = get<double>(in);
    s.plateau_iter = get<std::int32_t>(in);
    s.n_iters_run = get<std::int32_t>(in);
    s.iters_cap = get<std::int32_t>(in);
    return trace;
}

void write_summary(const std::string& path, const ChunkReportSummary& s) {
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk report: cannot write '" + tmp + "'");
    out.write(kSummaryMagic, sizeof(kSummaryMagic));
    put<std::int32_t>(out, kSummaryVersion);
    put(out, s.chunk_id);
    put(out, s.component);
    put(out, s.local_id);
    put<std::int32_t>(out, s.flags);
    put(out, s.n_genes);
    put<std::int32_t>(out, s.is_3d ? 1 : 0);
    put(out, s.n_rows);
    put(out, s.n_core);
    put(out, s.x_min);
    put(out, s.x_max);
    put(out, s.y_min);
    put(out, s.y_max);
    put(out, s.sample_stride);
    put<std::int32_t>(out, static_cast<std::int32_t>(s.gene_counts.size()));
    for (std::int64_t v : s.gene_counts) put(out, v);
    put<std::int32_t>(out, static_cast<std::int32_t>(s.molecules.size()));
    for (const auto& m : s.molecules) {
        put(out, m.x);
        put(out, m.y);
        put(out, m.z);
        put(out, m.gene);
        put(out, m.confidence);
        put(out, m.cluster);
        put(out, m.assignment_confidence);
        put(out, m.prior);
        put(out, m.cell);
        put(out, m.ncv_rgb);
        put(out, m.input_row);
    }
    put<std::int32_t>(out, static_cast<std::int32_t>(s.distances.size()));
    for (double v : s.distances) put(out, v);
    put(out, s.confidence_sum);
    put(out, s.n_min_noise);
    put(out, s.n_noise);
    put<std::int32_t>(out, static_cast<std::int32_t>(s.prior_totals.size()));
    for (const auto& [label, count] : s.prior_totals) {
        put<std::int32_t>(out, label);
        put(out, count);
    }
    put<std::int32_t>(out, static_cast<std::int32_t>(s.cells.size()));
    for (const auto& c : s.cells) {
        put(out, c.id);
        put(out, c.x);
        put(out, c.y);
        put(out, c.z);
        put(out, c.n);
        put(out, c.area);
        put(out, c.elongation);
        put(out, c.density);
        put(out, c.purity);
        put(out, c.assign_conf);
        put(out, c.avg_confidence);
        put(out, c.lifespan);
        put(out, c.cluster);
        put(out, c.second_cluster_count);
        put<std::int32_t>(out, static_cast<std::int32_t>(c.prior_counts.size()));
        for (const auto& [label, count] : c.prior_counts) {
            put(out, label);
            put(out, count);
        }
    }
    put<std::int32_t>(out, static_cast<std::int32_t>(s.polygons.size()));
    for (const auto& p : s.polygons) {
        put(out, p.cell);
        put<std::int32_t>(out, static_cast<std::int32_t>(p.xy.size()));
        for (double v : p.xy) put(out, v);
    }
    put<std::int32_t>(out, s.qc.n_cells);
    put<std::int32_t>(out, s.qc.n_flagged_cells);
    put<std::int32_t>(out, static_cast<std::int32_t>(s.qc.per_flag.size()));
    for (const auto& [flag, count] : s.qc.per_flag) {
        put_string(out, flag);
        put<std::int32_t>(out, count);
    }
    write_trace(out, s.trace);
    out.flush();
    if (!out) throw std::runtime_error("chunk report: cannot write '" + tmp + "'");
    out.close();
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        throw std::runtime_error("chunk report: cannot rename '" + tmp + "' to '" + path + "'");
    }
}

}  // namespace

std::string chunk_report_summary_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".report")).string();
}

std::string chunk_convergence_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".conv")).string();
}

void write_chunk_report_summary(const std::string& path, const ChunkReportSummary& summary) {
    write_summary(path, summary);
}

ChunkReportSummary read_chunk_report_summary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk report: cannot read '" + path + "'");
    char magic[sizeof(kSummaryMagic)] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kSummaryMagic, sizeof(magic)) != 0) {
        throw std::runtime_error("chunk report: '" + path + "' is not a report summary");
    }
    const std::int32_t version = get<std::int32_t>(in);
    if (version != kSummaryVersion) {
        throw std::runtime_error("chunk report: '" + path + "' has another format version");
    }
    ChunkReportSummary s;
    s.version = version;
    s.chunk_id = get<std::int32_t>(in);
    s.component = get<std::int32_t>(in);
    s.local_id = get<std::int32_t>(in);
    s.flags = get<std::int32_t>(in);
    s.n_genes = get<std::int32_t>(in);
    s.is_3d = get<std::int32_t>(in) != 0;
    s.n_rows = get<std::int64_t>(in);
    s.n_core = get<std::int64_t>(in);
    s.x_min = get<double>(in);
    s.x_max = get<double>(in);
    s.y_min = get<double>(in);
    s.y_max = get<double>(in);
    s.sample_stride = get<std::int64_t>(in);
    const std::int32_t n_genes = get<std::int32_t>(in);
    if (n_genes < 0 || n_genes > (1 << 26)) throw std::runtime_error("chunk report: a gene table is invalid");
    s.gene_counts.resize(static_cast<std::size_t>(n_genes));
    for (auto& v : s.gene_counts) v = get<std::int64_t>(in);
    const std::int32_t n_molecules = get<std::int32_t>(in);
    if (n_molecules < 0 || n_molecules > (1 << 28)) throw std::runtime_error("chunk report: a sample is invalid");
    s.molecules.resize(static_cast<std::size_t>(n_molecules));
    for (auto& m : s.molecules) {
        m.x = get<double>(in);
        m.y = get<double>(in);
        m.z = get<double>(in);
        m.gene = get<std::int32_t>(in);
        m.confidence = get<float>(in);
        m.cluster = get<std::int32_t>(in);
        m.assignment_confidence = get<float>(in);
        m.prior = get<std::int32_t>(in);
        m.cell = get<std::int32_t>(in);
        m.ncv_rgb = get<std::uint32_t>(in);
        m.input_row = get<std::int64_t>(in);
    }
    const std::int32_t n_distances = get<std::int32_t>(in);
    if (n_distances < 0 || n_distances > (1 << 28)) throw std::runtime_error("chunk report: distances are invalid");
    s.distances.resize(static_cast<std::size_t>(n_distances));
    for (double& v : s.distances) v = get<double>(in);
    s.confidence_sum = get<double>(in);
    s.n_min_noise = get<std::int64_t>(in);
    s.n_noise = get<std::int64_t>(in);
    const std::int32_t n_prior = get<std::int32_t>(in);
    if (n_prior < 0 || n_prior > (1 << 26)) throw std::runtime_error("chunk report: prior totals are invalid");
    for (std::int32_t i = 0; i < n_prior; ++i) {
        const std::int32_t label = get<std::int32_t>(in);
        s.prior_totals[label] = get<long long>(in);
    }
    const std::int32_t n_cells = get<std::int32_t>(in);
    if (n_cells < 0 || n_cells > (1 << 26)) throw std::runtime_error("chunk report: cells are invalid");
    s.cells.resize(static_cast<std::size_t>(n_cells));
    for (auto& c : s.cells) {
        c.id = get<std::int32_t>(in);
        c.x = get<double>(in);
        c.y = get<double>(in);
        c.z = get<double>(in);
        c.n = get<double>(in);
        c.area = get<double>(in);
        c.elongation = get<double>(in);
        c.density = get<double>(in);
        c.purity = get<double>(in);
        c.assign_conf = get<double>(in);
        c.avg_confidence = get<double>(in);
        c.lifespan = get<double>(in);
        c.cluster = get<std::int32_t>(in);
        c.second_cluster_count = get<std::int32_t>(in);
        const std::int32_t n_counts = get<std::int32_t>(in);
        if (n_counts < 0 || n_counts > (1 << 26)) throw std::runtime_error("chunk report: prior counts are invalid");
        c.prior_counts.resize(static_cast<std::size_t>(n_counts));
        for (auto& [label, count] : c.prior_counts) {
            label = get<std::int32_t>(in);
            count = get<std::int32_t>(in);
        }
    }
    const std::int32_t n_polygons = get<std::int32_t>(in);
    if (n_polygons < 0 || n_polygons > (1 << 26)) throw std::runtime_error("chunk report: polygons are invalid");
    s.polygons.resize(static_cast<std::size_t>(n_polygons));
    for (auto& p : s.polygons) {
        p.cell = get<std::int32_t>(in);
        const std::int32_t n = get<std::int32_t>(in);
        if (n < 0 || n > (1 << 28)) throw std::runtime_error("chunk report: a polygon is invalid");
        p.xy.resize(static_cast<std::size_t>(n));
        for (double& v : p.xy) v = get<double>(in);
    }
    s.qc.n_cells = get<std::int32_t>(in);
    s.qc.n_flagged_cells = get<std::int32_t>(in);
    const std::int32_t n_flags = get<std::int32_t>(in);
    if (n_flags < 0 || n_flags > (1 << 26)) throw std::runtime_error("chunk report: QC flags are invalid");
    for (std::int32_t i = 0; i < n_flags; ++i) {
        const std::string flag = get_string(in);
        s.qc.per_flag[flag] = get<std::int32_t>(in);
    }
    s.trace = read_trace(in);
    s.has_qc = (s.flags & kHasQc) != 0;
    s.has_trace = (s.flags & kHasTrace) != 0;
    return s;
}

void write_chunk_convergence(const std::string& path, const ChunkReportTrace& trace) {
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk report: cannot write '" + tmp + "'");
    out.write(kSummaryMagic, sizeof(kSummaryMagic));
    put<std::int32_t>(out, kSummaryVersion);
    write_trace(out, trace);
    out.flush();
    if (!out) throw std::runtime_error("chunk report: cannot write '" + tmp + "'");
    out.close();
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        throw std::runtime_error("chunk report: cannot rename '" + tmp + "' to '" + path + "'");
    }
}

bool read_chunk_convergence(const std::string& path, ChunkReportTrace* trace) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[sizeof(kSummaryMagic)] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kSummaryMagic, sizeof(magic)) != 0) return false;
    if (get<std::int32_t>(in) != kSummaryVersion) return false;
    *trace = read_trace(in);
    return true;
}

void write_chunk_report_summary_from_files(const std::string& dir, const ChunkStoreMeta& meta,
                                           const ChunkStoreChunk& chunk,
                                           const ChunkStoreComponent& component,
                                           std::int64_t sample_stride) {
    const std::int64_t stride = std::max<std::int64_t>(1, sample_stride);
    ChunkReportSummary s;
    s.chunk_id = chunk.id;
    s.component = chunk.component;
    s.local_id = chunk.local_id;
    s.n_genes = static_cast<std::int32_t>(component.gene_names.size());
    s.is_3d = component.is_3d;
    s.sample_stride = stride;
    s.gene_counts.assign(static_cast<std::size_t>(s.n_genes), 0);
    s.x_min = s.y_min = std::numeric_limits<double>::infinity();
    s.x_max = s.y_max = -std::numeric_limits<double>::infinity();

    const std::int64_t n_rows = chunk.core_rows + chunk.halo_rows;
    const std::vector<std::int32_t> fin =
        read_chunk_fin(dir, chunk.id, n_rows, /*fingerprint=*/0);
    const std::vector<double> distances = chunk_phase1_distances(dir, chunk.id);

    ChunkRowStream rows((fs::path(dir) / ("chunk-" + std::to_string(chunk.id) + ".mol")).string());
    ChunkSegMoleculeStream seg(chunk_seg_path(dir, chunk.id));
    std::int64_t i = 0, core_index = 0;
    while (rows.next()) {
        if (!seg.next()) throw std::runtime_error("chunk report: a .seg file is truncated");
        const ChunkStoreRow& row = rows.row();
        const ChunkSegMolecule& mol = seg.row();
        if (row.core) {
            const int gene = row.gene;
            if (gene >= 1 && gene <= s.n_genes) s.gene_counts[static_cast<std::size_t>(gene - 1)]++;
            s.x_min = std::min(s.x_min, row.x);
            s.x_max = std::max(s.x_max, row.x);
            s.y_min = std::min(s.y_min, row.y);
            s.y_max = std::max(s.y_max, row.y);
            s.n_core++;
            s.confidence_sum += mol.confidence;
            s.n_min_noise += mol.confidence < 0.01;
            if (i < static_cast<std::int64_t>(fin.size()) && fin[static_cast<std::size_t>(i)] == 0) ++s.n_noise;
            if (row.prior > 0) s.prior_totals[row.prior]++;
            if (core_index % stride == 0) {
                ChunkReportMolecule m;
                m.x = row.x;
                m.y = row.y;
                m.z = row.z;
                m.gene = row.gene;
                m.confidence = static_cast<float>(mol.confidence);
                m.cluster = mol.cluster;
                m.assignment_confidence = static_cast<float>(mol.assignment_confidence);
                m.prior = row.prior;
                m.cell = i < static_cast<std::int64_t>(fin.size())
                             ? fin[static_cast<std::size_t>(i)] : 0;
                m.ncv_rgb = ncv_rgb(mol.ncv_color);
                m.input_row = row.input_row;
                s.molecules.push_back(m);
                if (i < static_cast<std::int64_t>(distances.size())) {
                    s.distances.push_back(distances[static_cast<std::size_t>(i)]);
                }
            }
            ++core_index;
        }
        ++i;
    }
    if (i != n_rows) throw std::runtime_error("chunk report: a chunk store is truncated");
    s.n_rows = n_rows;
    if (!std::isfinite(s.x_min)) {
        s.x_min = s.x_max = s.y_min = s.y_max = 0.0;
    }
    if (read_chunk_convergence(chunk_convergence_path(dir, chunk.id), &s.trace)) {
        s.has_trace = true;
    }
    s.flags = (s.has_qc ? kHasQc : 0) | (s.has_trace ? kHasTrace : 0);
    write_summary(chunk_report_summary_path(dir, chunk.id), s);
}

void write_chunk_report_summary_direct(const std::string& path, int chunk_id, int component,
                                       int local_id, const ChunkStoreComponent& component_meta,
                                       const MoleculeData& data, const ChunkSegFile& seg,
                                       const std::vector<std::int32_t>& fin,
                                       const Eigen::MatrixXd& cell_stats,
                                       const std::vector<std::string>& cell_stat_names,
                                       const PolygonCollection& polygons,
                                       const QcFlagSummary& qc_summary,
                                       const std::vector<double>& distances) {
    ChunkReportSummary s;
    s.chunk_id = chunk_id;
    s.component = component;
    s.local_id = local_id;
    s.n_genes = static_cast<std::int32_t>(component_meta.gene_names.size());
    s.is_3d = component_meta.is_3d;
    s.sample_stride = 1;
    s.gene_counts.assign(static_cast<std::size_t>(s.n_genes), 0);
    s.x_min = s.y_min = std::numeric_limits<double>::infinity();
    s.x_max = s.y_max = -std::numeric_limits<double>::infinity();
    s.n_rows = data.n_molecules();
    s.n_core = data.n_molecules();
    for (std::int64_t i = 0; i < data.n_molecules(); ++i) {
        const std::size_t iu = static_cast<std::size_t>(i);
        const int gene = data.gene[iu];
        if (gene >= 1 && gene <= s.n_genes) s.gene_counts[static_cast<std::size_t>(gene - 1)]++;
        s.x_min = std::min(s.x_min, data.x[iu]);
        s.x_max = std::max(s.x_max, data.x[iu]);
        s.y_min = std::min(s.y_min, data.y[iu]);
        s.y_max = std::max(s.y_max, data.y[iu]);
        const ChunkSegMolecule& mol = seg.molecules[iu];
        s.confidence_sum += mol.confidence;
        s.n_min_noise += mol.confidence < 0.01;
        if (i < static_cast<std::int64_t>(fin.size()) && fin[iu] == 0) ++s.n_noise;
        if (iu < data.prior_segmentation.size() && data.prior_segmentation[iu] > 0) {
            s.prior_totals[data.prior_segmentation[iu]]++;
        }
        ChunkReportMolecule m;
        m.x = data.x[iu];
        m.y = data.y[iu];
        m.z = data.is_3d() ? data.z[iu] : 0.0;
        m.gene = gene;
        m.confidence = static_cast<float>(mol.confidence);
        m.cluster = mol.cluster;
        m.assignment_confidence = static_cast<float>(mol.assignment_confidence);
        m.prior = iu < data.prior_segmentation.size() ? data.prior_segmentation[iu] : 0;
        m.cell = i < static_cast<std::int64_t>(fin.size()) ? fin[iu] : 0;
        m.ncv_rgb = ncv_rgb(mol.ncv_color);
        m.input_row = iu < data.input_row.size() ? data.input_row[iu] : i;
        s.molecules.push_back(m);
        if (i < static_cast<std::int64_t>(distances.size())) s.distances.push_back(distances[iu]);
    }
    if (!std::isfinite(s.x_min)) s.x_min = s.x_max = s.y_min = s.y_max = 0.0;

    auto col = [&](const std::string& name) {
        for (std::size_t k = 0; k < cell_stat_names.size(); ++k) {
            if (cell_stat_names[k] == name) return static_cast<int>(k);
        }
        return -1;
    };
    const int cx = col("x"), cy = col("y"), cz = col("z"), cn = col("n_transcripts");
    const int carea = col("area"), cel = col("elongation"), cdens = col("density");
    const int cpur = col("max_cluster_frac"), cac = col("avg_assignment_confidence");
    const int cconf = col("avg_confidence"), clife = col("lifespan"), ccl = col("cluster");
    auto value = [&](int row, int c) {
        return (c >= 0 && c < cell_stats.cols() && row < cell_stats.rows())
                   ? cell_stats(row, c) : std::numeric_limits<double>::quiet_NaN();
    };
    s.cells.resize(static_cast<std::size_t>(cell_stats.rows()));
    for (int r = 0; r < cell_stats.rows(); ++r) {
        ChunkReportCell& c = s.cells[static_cast<std::size_t>(r)];
        c.id = r + 1;
        c.x = value(r, cx); c.y = value(r, cy); c.z = value(r, cz);
        c.n = value(r, cn); c.area = value(r, carea); c.elongation = value(r, cel);
        c.density = value(r, cdens); c.purity = value(r, cpur); c.assign_conf = value(r, cac);
        c.avg_confidence = value(r, cconf); c.lifespan = value(r, clife);
        const double cluster = value(r, ccl);
        c.cluster = std::isfinite(cluster) ? static_cast<int>(cluster) : 0;
    }
    for (const auto& [name, poly] : polygons) {
        const int id = cell_id_from_name(name);
        if (id <= 0 || poly.size() == 0) continue;
        ChunkReportPolygon p;
        p.cell = id;
        const bool cols = poly.rows() == 2;
        const int n = static_cast<int>(cols ? poly.cols() : poly.rows());
        p.xy.reserve(static_cast<std::size_t>(2 * n));
        for (int k = 0; k < n; ++k) {
            p.xy.push_back(cols ? poly(0, k) : poly(k, 0));
            p.xy.push_back(cols ? poly(1, k) : poly(k, 1));
        }
        s.polygons.push_back(std::move(p));
    }
    s.qc = qc_summary;
    s.has_qc = true;
    s.flags = kHasCells | kHasPolygons | kHasQc;
    if (read_chunk_convergence(chunk_convergence_path(fs::path(path).parent_path().string(), chunk_id),
                               &s.trace)) {
        s.has_trace = true;
        s.flags |= kHasTrace;
    }
    write_summary(path, s);
}

// ============================================================================
// The report builder
// ============================================================================

namespace {

struct CellRow {
    int id = 0;
    int component = 0;
    ChunkReportCell cell;
    std::string qc_flags;
};

double parse_double(const std::string& s) {
    if (s.empty()) return std::numeric_limits<double>::quiet_NaN();
    try {
        std::size_t used = 0;
        const double v = std::stod(s, &used);
        return used == s.size() ? v : std::numeric_limits<double>::quiet_NaN();
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> out;
    std::string field;
    for (char c : line) {
        if (c == ',') {
            out.push_back(field);
            field.clear();
        } else {
            field += c;
        }
    }
    out.push_back(field);
    return out;
}

std::vector<CellRow> read_cell_stats_csv(const std::string& path, int component,
                                         std::int64_t offset) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("chunk report: cannot read the cell stats '" + path + "'");
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("chunk report: '" + path + "' is empty");
    const std::vector<std::string> head = split_csv(line);
    std::unordered_map<std::string, int> at;
    for (std::size_t k = 0; k < head.size(); ++k) at[head[k]] = static_cast<int>(k);
    auto column = [&](const char* name) {
        const auto it = at.find(name);
        return it == at.end() ? -1 : it->second;
    };
    const int cx = column("x"), cy = column("y"), cz = column("z");
    const int cn = column("n_transcripts"), carea = column("area");
    const int cel = column("elongation"), cdens = column("density");
    const int cpur = column("max_cluster_frac"), cac = column("avg_assignment_confidence");
    const int cconf = column("avg_confidence"), clife = column("lifespan");
    const int ccl = column("cluster"), cqc = column("qc_flags");
    std::vector<CellRow> rows;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const std::vector<std::string> f = split_csv(line);
        auto value = [&](int c) {
            return (c >= 0 && c < static_cast<int>(f.size())) ? parse_double(f[static_cast<std::size_t>(c)])
                                                              : std::numeric_limits<double>::quiet_NaN();
        };
        CellRow r;
        r.component = component;
        r.id = static_cast<int>(offset) + static_cast<int>(rows.size()) + 1;
        r.cell.id = r.id;
        r.cell.x = value(cx); r.cell.y = value(cy); r.cell.z = value(cz);
        r.cell.n = value(cn); r.cell.area = value(carea); r.cell.elongation = value(cel);
        r.cell.density = value(cdens); r.cell.purity = value(cpur); r.cell.assign_conf = value(cac);
        r.cell.avg_confidence = value(cconf); r.cell.lifespan = value(clife);
        const double cluster = value(ccl);
        r.cell.cluster = std::isfinite(cluster) ? static_cast<int>(cluster) : 0;
        if (cqc >= 0 && cqc < static_cast<int>(f.size())) r.qc_flags = f[static_cast<std::size_t>(cqc)];
        rows.push_back(std::move(r));
    }
    return rows;
}

std::vector<CellRow> read_cell_stats_parquet(const std::string& path, int component,
                                              std::int64_t offset) {
    auto input = arrow::io::ReadableFile::Open(path);
    if (!input.ok()) throw std::runtime_error("chunk report: cannot read the cell stats '" + path + "'");
    parquet::arrow::FileReaderBuilder builder;
    if (!builder.Open(input.ValueOrDie()).ok()) {
        throw std::runtime_error("chunk report: cannot open the cell stats '" + path + "'");
    }
    auto reader = builder.Build();
    if (!reader.ok()) throw std::runtime_error("chunk report: cannot read the cell stats '" + path + "'");
    std::shared_ptr<arrow::Table> table;
    if (!(*reader)->ReadTable(&table).ok() || !table) {
        throw std::runtime_error("chunk report: cannot read the cell stats '" + path + "'");
    }
    auto combined = table->CombineChunks(arrow::default_memory_pool());
    if (!combined.ok()) throw std::runtime_error("chunk report: cannot read the cell stats '" + path + "'");
    table = *combined;
    auto double_column = [&](const char* name) {
        std::vector<double> values;
        auto col = table->GetColumnByName(name);
        if (!col || col->num_chunks() == 0) return values;
        auto cast = arrow::compute::Cast(col->chunk(0), arrow::float64());
        if (!cast.ok()) return values;
        auto arr = std::static_pointer_cast<arrow::DoubleArray>((*cast).make_array());
        values.resize(static_cast<std::size_t>(arr->length()));
        for (std::int64_t i = 0; i < arr->length(); ++i) {
            values[static_cast<std::size_t>(i)] = arr->IsValid(i) ? arr->Value(i)
                                                                  : std::numeric_limits<double>::quiet_NaN();
        }
        return values;
    };
    std::vector<std::string> qc_flags;
    if (auto col = table->GetColumnByName("qc_flags"); col && col->num_chunks() > 0) {
        if (auto arr = std::dynamic_pointer_cast<arrow::StringArray>(col->chunk(0))) {
            qc_flags.resize(static_cast<std::size_t>(arr->length()));
            for (std::int64_t i = 0; i < arr->length(); ++i) {
                qc_flags[static_cast<std::size_t>(i)] = arr->IsValid(i) ? arr->GetString(i) : "";
            }
        }
    }
    const auto x = double_column("x"), y = double_column("y"), z = double_column("z");
    const auto n = double_column("n_transcripts"), area = double_column("area");
    const auto elongation = double_column("elongation"), density = double_column("density");
    const auto purity = double_column("max_cluster_frac");
    const auto ac = double_column("avg_assignment_confidence");
    const auto conf = double_column("avg_confidence"), life = double_column("lifespan");
    const auto cluster = double_column("cluster");
    const std::int64_t rows = table->num_rows();
    std::vector<CellRow> out(static_cast<std::size_t>(rows));
    auto at = [](const std::vector<double>& v, std::size_t i) {
        return i < v.size() ? v[i] : std::numeric_limits<double>::quiet_NaN();
    };
    for (std::int64_t i = 0; i < rows; ++i) {
        CellRow& r = out[static_cast<std::size_t>(i)];
        r.component = component;
        r.id = static_cast<int>(offset + i + 1);
        r.cell.id = r.id;
        r.cell.x = at(x, i); r.cell.y = at(y, i); r.cell.z = at(z, i);
        r.cell.n = at(n, i); r.cell.area = at(area, i);
        r.cell.elongation = at(elongation, i); r.cell.density = at(density, i);
        r.cell.purity = at(purity, i); r.cell.assign_conf = at(ac, i);
        r.cell.avg_confidence = at(conf, i); r.cell.lifespan = at(life, i);
        const double cl = at(cluster, i);
        r.cell.cluster = std::isfinite(cl) ? static_cast<int>(cl) : 0;
        if (i < static_cast<std::int64_t>(qc_flags.size())) r.qc_flags = qc_flags[static_cast<std::size_t>(i)];
    }
    return out;
}

std::string html_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            default: out += c; break;
        }
    }
    return out;
}

std::vector<ChunkReportPolygon> read_geojson_polygons(const std::string& path, int component,
                                                      std::int64_t offset) {
    std::vector<ChunkReportPolygon> out;
    std::ifstream in(path);
    if (!in) return out;
    nlohmann::json j;
    try {
        in >> j;
    } catch (const std::exception&) {
        spdlog::warn("Chunk report: '{}' cannot be parsed; the outlines are left out.", path);
        return out;
    }
    auto add_ring = [&](const std::string& name, const nlohmann::json& ring) {
        if (!ring.is_array() || ring.size() < 2) return;
        ChunkReportPolygon p;
        p.cell = cell_id_from_name(name);
        if (p.cell <= 0) return;
        p.cell += static_cast<std::int32_t>(offset);
        for (const auto& point : ring) {
            if (!point.is_array() || point.size() < 2) continue;
            p.xy.push_back(point[0].get<double>());
            p.xy.push_back(point[1].get<double>());
        }
        if (p.xy.size() >= 4) out.push_back(std::move(p));
    };
    auto cell_name = [](const nlohmann::json& v) -> std::string {
        if (v.is_string()) return v.get<std::string>();
        if (v.is_number_integer()) return "cell_" + std::to_string(v.get<std::int64_t>());
        return {};
    };
    if (j.value("type", "") == "FeatureCollection" && j.contains("features")) {
        for (const auto& f : j["features"]) {
            std::string name;
            if (f.contains("properties") && f["properties"].contains("cell")) {
                name = cell_name(f["properties"]["cell"]);
            } else if (f.contains("id")) {
                name = cell_name(f["id"]);
            }
            if (name.empty() || !f.contains("geometry")) continue;
            const auto& g = f["geometry"];
            if (g.value("type", "") != "Polygon" || !g.contains("coordinates") ||
                g["coordinates"].empty()) continue;
            add_ring(name, g["coordinates"][0]);
        }
    } else if (j.value("type", "") == "GeometryCollection" && j.contains("geometries")) {
        for (const auto& g : j["geometries"]) {
            if (g.value("type", "") != "Polygon" || !g.contains("coordinates") ||
                g["coordinates"].empty()) continue;
            std::string name;
            if (g.contains("cell")) name = cell_name(g["cell"]);
            if (name.empty()) continue;
            add_ring(name, g["coordinates"][0]);
        }
    }
    return out;
}

std::string split_section_html(const ChunkStoreMeta& meta, const ChunkedReportInputs& inputs,
                               std::int64_t total_core, std::size_t sample_rows, double weight) {
    std::string h = "<h2 id=\"split\">Split run: tissue pieces and chunks</h2>";
    const fs::path png = fs::path(inputs.output_dir) / "components.png";
    std::ifstream png_in(png, std::ios::binary);
    if (png_in) {
        std::vector<char> bytes((std::istreambuf_iterator<char>(png_in)),
                                std::istreambuf_iterator<char>());
        if (!bytes.empty()) {
            const std::string uri = "data:image/png;base64," +
                base64_encode(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
            h += "<p class=\"note\">The tissue pieces (component ids) and their chunks (chunk borders and ids), "
                 "also written as <code>components.png</code>.</p>";
            h += "<img class=\"plain\" alt=\"Tissue pieces and chunks\" src=\"" + uri + "\">";
        }
    } else {
        h += "<p class=\"note\">The schematic (<code>components.png</code>) is not available.</p>";
    }
    std::map<int, int> chunks_per_component;
    std::map<int, std::int64_t> rows_per_component;
    std::map<int, std::int64_t> core_per_component;
    for (const auto& c : meta.chunks) {
        ++chunks_per_component[c.component];
        rows_per_component[c.component] += c.core_rows + c.halo_rows;
        core_per_component[c.component] += c.core_rows;
    }
    h += "<div class=\"card\"><table class=\"kv\"><tr><td>piece</td><td>chunks</td><td>molecules</td>"
         "<td>genes</td><td>scale</td></tr>";
    char buf[160];
    for (const auto& c : meta.components) {
        if (chunks_per_component.find(c.id) == chunks_per_component.end()) continue;
        h += "<tr><td><b>" + std::to_string(c.id) + "</b></td><td>" +
             std::to_string(chunks_per_component[c.id]) + "</td><td>" +
             format_count(core_per_component[c.id]) + "</td><td>" +
             std::to_string(c.gene_names.size()) + "</td><td>";
        if (c.scale > 0) {
            std::snprintf(buf, sizeof buf, "%.2f", c.scale);
            h += buf;
        } else {
            h += "&ndash;";
        }
        h += "</td></tr>";
    }
    h += "</table></div>";
    std::vector<std::pair<std::string, std::string>> rows;
    rows.push_back({"Pieces / chunks", std::to_string(meta.components.size()) + " / " +
                                          std::to_string(meta.chunks.size())});
    rows.push_back({"Parameters", inputs.shared_parameters
                                      ? "shared by the chunks of each piece (one noise model, graph "
                                        "thresholds, MRF profiles and NCV model per piece)"
                                      : "fitted independently for every chunk"});
    if (inputs.memory_limit > 0) rows.push_back({"Memory limit", format_bytes(static_cast<double>(inputs.memory_limit))});
    if (total_core > 0) {
        std::snprintf(buf, sizeof buf, "%s of %s molecules (one in %.2f, weighted in the maps)",
                      format_count(static_cast<std::int64_t>(sample_rows)).c_str(),
                      format_count(total_core).c_str(), weight);
        rows.push_back({"Report sample", buf});
    }
    rows.push_back({"Convergence", "one trace per chunk; the chart sums the chunks' cell counts per iteration"});
    h += "<div class=\"card\"><table class=\"kv\">";
    for (const auto& [k, v] : rows) h += "<tr><td>" + html_escape(k) + "</td><td>" + html_escape(v) + "</td></tr>";
    h += "</table></div>";
    for (const auto& note : inputs.notes) h += "<div class=\"warn l1\">" + html_escape(note) + "</div>";
    return h;
}

}  // namespace

ChunkedReportOutputs generate_chunked_reports(const ChunkedReportInputs& inputs) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    ChunkStore store(inputs.scratch_dir);
    const ChunkStoreMeta& meta = store.meta();

    std::map<int, const ChunkStoreComponent*> components;
    for (const auto& c : meta.components) components[c.id] = &c;
    std::map<int, std::int64_t> offsets;
    for (const auto& c : inputs.components) offsets[c.component] = c.cell_offset;

    // The report's gene table: the piece's own for one piece, the sorted union
    // for several (the merged outputs' convention).
    const bool one_component = inputs.components.size() == 1;
    std::vector<std::string> global_genes;
    std::vector<std::map<int, int>> gene_maps(static_cast<std::size_t>(meta.components.size()) + 1);
    if (one_component && !meta.components.empty()) {
        global_genes = meta.components.front().gene_names;
        for (std::size_t g = 0; g < global_genes.size(); ++g) {
            gene_maps[static_cast<std::size_t>(meta.components.front().id)][static_cast<int>(g)] =
                static_cast<int>(g) + 1;
        }
    } else {
        std::set<std::string> names;
        for (const auto& c : meta.components) {
            if (!offsets.empty() && offsets.find(c.id) == offsets.end()) continue;
            names.insert(c.gene_names.begin(), c.gene_names.end());
        }
        global_genes.assign(names.begin(), names.end());
        std::map<std::string, int> index;
        for (std::size_t g = 0; g < global_genes.size(); ++g) index[global_genes[g]] = static_cast<int>(g) + 1;
        for (const auto& c : meta.components) {
            if (!offsets.empty() && offsets.find(c.id) == offsets.end()) continue;
            for (std::size_t g = 0; g < c.gene_names.size(); ++g) {
                gene_maps[static_cast<std::size_t>(c.id)][static_cast<int>(g)] = index[c.gene_names[g]];
            }
        }
    }

    std::vector<ChunkReportSummary> summaries;
    for (const auto& chunk : meta.chunks) {
        if (!offsets.empty() && offsets.find(chunk.component) == offsets.end()) continue;
        const std::string path = chunk_report_summary_path(inputs.scratch_dir, chunk.id);
        try {
            summaries.push_back(read_chunk_report_summary(path));
        } catch (const std::exception& e) {
            spdlog::warn("Chunk report: {}; the chunk is left out of the report sample.", e.what());
        }
    }
    if (summaries.empty()) {
        throw std::runtime_error("chunk report: no chunk report summary is readable in '" +
                                 inputs.scratch_dir + "'");
    }
    std::sort(summaries.begin(), summaries.end(), [](const auto& a, const auto& b) {
        return a.component != b.component ? a.component < b.component : a.chunk_id < b.chunk_id;
    });

    bool summary_cells = true;
    bool summary_polygons = true;
    for (const auto& s : summaries) {
        summary_cells = summary_cells && s.has_cells();
        summary_polygons = summary_polygons && s.has_polygons();
    }

    MoleculeData data;
    data.gene_names = global_genes;
    std::vector<int> assignment, clusters;
    std::vector<double> ac, prior;
    std::vector<std::string> ncv_color;
    bool any_ncv = false, any_cluster = false, any_ac = false;
    int n_clusters = 0;
    std::int64_t total_core = 0;
    std::vector<double> edge_lengths;
    for (const auto& s : summaries) {
        total_core += s.n_core;
        edge_lengths.insert(edge_lengths.end(), s.distances.begin(), s.distances.end());
        const auto& mapping = gene_maps[static_cast<std::size_t>(s.component)];
        const std::int64_t off = offsets.count(s.component) ? offsets[s.component] : 0;
        for (const auto& m : s.molecules) {
            data.x.push_back(m.x);
            data.y.push_back(m.y);
            if (s.is_3d) data.z.push_back(m.z);
            int gene = 0;
            if (m.gene >= 1) {
                const auto it = mapping.find(m.gene - 1);
                if (it != mapping.end()) gene = it->second;
            }
            data.gene.push_back(gene);
            data.confidence.push_back(m.confidence);
            data.cluster.push_back(m.cluster);
            data.prior_segmentation.push_back(m.prior);
            data.input_row.push_back(m.input_row);
            assignment.push_back(static_cast<int>(m.cell + off));
            ac.push_back(m.assignment_confidence);
            clusters.push_back(m.cluster);
            n_clusters = std::max(n_clusters, m.cluster);
            any_cluster = any_cluster || m.cluster > 0;
            any_ac = any_ac || m.assignment_confidence != 0;
            char hex[8];
            std::snprintf(hex, sizeof hex, "#%06x", m.ncv_rgb & 0xffffffu);
            ncv_color.emplace_back(hex);
            any_ncv = any_ncv || m.ncv_rgb != 0;
        }
    }
    if (data.z.size() != data.x.size()) data.z.clear();
    if (!any_ncv) ncv_color.clear();
    const std::size_t sample_rows = data.x.size();
    const double weight = sample_rows > 0
        ? static_cast<double>(total_core) / static_cast<double>(sample_rows) : 1.0;

    // Cells: the summaries of one-chunk pieces carry them; multi-chunk pieces
    // read the merged cell-stats table of their piece.
    std::vector<CellRow> cell_rows;
    QcFlagSummary qc;
    bool qc_from_summaries = summary_cells;
    bool qc_known = false;
    if (summary_cells) {
        qc_known = true;
        for (const auto& s : summaries) {
            if (!s.has_qc) { qc_from_summaries = false; qc_known = false; }
        }
    }
    if (summary_cells) {
        for (const auto& s : summaries) {
            const std::int64_t off = offsets.count(s.component) ? offsets[s.component] : 0;
            for (const auto& c : s.cells) {
                CellRow r;
                r.component = s.component;
                r.id = static_cast<int>(c.id + off);
                r.cell = c;
                r.cell.id = r.id;
                cell_rows.push_back(std::move(r));
            }
            if (qc_from_summaries) {
                qc.n_cells += s.qc.n_cells;
                qc.n_flagged_cells += s.qc.n_flagged_cells;
                for (const auto& [flag, count] : s.qc.per_flag) qc.per_flag[flag] += count;
            }
        }
    } else {
        for (const auto& c : inputs.components) {
            if (c.cell_stats.empty()) continue;
            std::vector<CellRow> rows;
            const std::string ext = fs::path(c.cell_stats).extension().string();
            if (ext == ".parquet" || ext == ".pq") {
                rows = read_cell_stats_parquet(c.cell_stats, c.component, c.cell_offset);
            } else {
                rows = read_cell_stats_csv(c.cell_stats, c.component, c.cell_offset);
            }
            for (const auto& r : rows) {
                if (!r.qc_flags.empty()) {
                    ++qc.n_flagged_cells;
                    std::string flag;
                    for (char ch : r.qc_flags) {
                        if (ch == ';') {
                            if (!flag.empty()) { ++qc.per_flag[flag]; flag.clear(); }
                        } else {
                            flag += ch;
                        }
                    }
                    if (!flag.empty()) ++qc.per_flag[flag];
                }
            }
            qc.n_cells += static_cast<int>(rows.size());
            qc_known = true;
            cell_rows.insert(cell_rows.end(), rows.begin(), rows.end());
        }
    }
    std::sort(cell_rows.begin(), cell_rows.end(), [](const auto& a, const auto& b) { return a.id < b.id; });

    // Cell stats matrix, in the usual column order of the cell-stats writer.
    bool has_cell_cluster = false, has_purity = any_cluster, has_cell_ac = any_ac, has_lifespan = false;
    bool has_z = data.is_3d();
    for (const auto& r : cell_rows) {
        has_cell_cluster = has_cell_cluster || r.cell.cluster != 0;
        has_lifespan = has_lifespan || (std::isfinite(r.cell.lifespan) && r.cell.lifespan != 0);
        if (std::isfinite(r.cell.z)) has_z = true;
    }
    std::vector<std::string> cell_names = {"x", "y"};
    if (has_z) cell_names.push_back("z");
    if (has_cell_cluster) cell_names.push_back("cluster");
    cell_names.push_back("n_transcripts");
    cell_names.push_back("density");
    cell_names.push_back("elongation");
    cell_names.push_back("area");
    cell_names.push_back("avg_confidence");
    if (has_cell_ac) cell_names.push_back("avg_assignment_confidence");
    if (has_purity) cell_names.push_back("max_cluster_frac");
    if (has_lifespan) cell_names.push_back("lifespan");
    Eigen::MatrixXd cell_stats(static_cast<Eigen::Index>(cell_rows.size()),
                               static_cast<Eigen::Index>(cell_names.size()));
    cell_stats.fill(std::numeric_limits<double>::quiet_NaN());
    std::unordered_map<std::string, int> col;
    for (std::size_t k = 0; k < cell_names.size(); ++k) col[cell_names[k]] = static_cast<int>(k);
    for (std::size_t i = 0; i < cell_rows.size(); ++i) {
        const ChunkReportCell& c = cell_rows[i].cell;
        const auto row = static_cast<Eigen::Index>(i);
        auto set = [&](const char* name, double v) {
            const auto it = col.find(name);
            if (it != col.end()) cell_stats(row, it->second) = v;
        };
        set("x", c.x); set("y", c.y); set("z", c.z); set("cluster", c.cluster);
        set("n_transcripts", c.n); set("density", c.density); set("elongation", c.elongation);
        set("area", c.area); set("avg_confidence", c.avg_confidence);
        set("avg_assignment_confidence", c.assign_conf); set("max_cluster_frac", c.purity);
        set("lifespan", c.lifespan);
    }

    // Outlines.
    std::vector<ChunkReportPolygon> polygons;
    if (summary_cells && summary_polygons) {
        for (const auto& s : summaries) {
            const std::int64_t off = offsets.count(s.component) ? offsets[s.component] : 0;
            for (const auto& p : s.polygons) {
                ChunkReportPolygon q = p;
                q.cell += static_cast<std::int32_t>(off);
                polygons.push_back(std::move(q));
            }
        }
    } else {
        for (const auto& c : inputs.components) {
            if (c.polygons_2d.empty()) continue;
            auto part = read_geojson_polygons(c.polygons_2d, c.component, c.cell_offset);
            polygons.insert(polygons.end(), part.begin(), part.end());
        }
    }
    PolygonCollection polygon_collection;
    for (const auto& p : polygons) {
        if (p.xy.size() < 6 || p.xy.size() % 2 != 0) continue;
        const int n = static_cast<int>(p.xy.size() / 2);
        Eigen::MatrixXd m(2, n);
        for (int k = 0; k < n; ++k) {
            m(0, k) = p.xy[static_cast<std::size_t>(2 * k)];
            m(1, k) = p.xy[static_cast<std::size_t>(2 * k + 1)];
        }
        polygon_collection["cell_" + std::to_string(p.cell)] = std::move(m);
    }

    // Per-chunk traces: the chart sums the chunks' cell counts per iteration.
    std::vector<const ChunkReportTrace*> traces;
    for (const auto& s : summaries) if (s.has_trace) traces.push_back(&s.trace);
    std::vector<std::unordered_map<int, int>> combined_trace;
    BmmStabilityStats stability;
    bool has_stability = false;
    if (traces.size() == 1) {
        stability = traces.front()->stability;
        has_stability = true;
    }
    if (!traces.empty()) {
        int n_steps = 0;
        std::set<int> thresholds;
        for (const auto* t : traces) {
            n_steps = std::max(n_steps, static_cast<int>(t->n_components.size()));
            for (const auto& step : t->n_components) {
                for (const auto& [thr, count] : step) { (void)count; thresholds.insert(thr); }
            }
        }
        combined_trace.resize(static_cast<std::size_t>(n_steps));
        for (int it = 0; it < n_steps; ++it) {
            for (const auto* t : traces) {
                if (t->n_components.empty()) continue;
                const auto& step = t->n_components[static_cast<std::size_t>(
                    std::min(it, static_cast<int>(t->n_components.size()) - 1))];
                for (int thr : thresholds) {
                    const auto f = step.find(thr);
                    if (f != step.end()) combined_trace[static_cast<std::size_t>(it)][thr] += f->second;
                }
            }
        }
    }

    // Noise model and the clustering convergence are piece-wide fits.
    NoiseFitResult noise;
    bool has_noise = false;
    ClusteringResult clustering;
    bool has_clustering = false;
    NcvReportEmbedding ncv_report;
    bool has_manifold = false;
    if (!inputs.fits.empty()) {
        const ChunkComponentFit& fit = inputs.fits.front();
        if (fit.params.noise) {
            noise.signal_mu = fit.params.noise->signal_mu;
            noise.signal_sigma = fit.params.noise->signal_sigma;
            noise.noise_mu = fit.params.noise->noise_mu;
            noise.noise_sigma = fit.params.noise->noise_sigma;
            noise.q10 = fit.params.noise->q10;
            noise.q90 = fit.params.noise->q90;
            noise.signal_count = fit.params.noise->signal_count;
            noise.molecule_count = fit.params.noise->molecule_count;
            has_noise = true;
        }
        if (!fit.profile_max_diffs.empty()) {
            clustering.diffs = fit.profile_max_diffs;
            clustering.change_fracs = fit.profile_change_fracs;
            has_clustering = true;
        }
        if (fit.params.ncv && fit.params.ncv->usable() &&
            fit.params.ncv->sample_ids.size() == fit.params.ncv->sample_umap_x.size() &&
            fit.params.ncv->sample_ids.size() == fit.params.ncv->sample_umap_y.size()) {
            std::unordered_map<std::int64_t, std::int64_t> row_of_input;
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(data.input_row.size()); ++i) {
                row_of_input.emplace(data.input_row[static_cast<std::size_t>(i)], i);
            }
            for (std::size_t k = 0; k < fit.params.ncv->sample_ids.size(); ++k) {
                const auto it = row_of_input.find(fit.params.ncv->sample_ids[k]);
                if (it == row_of_input.end()) continue;
                ncv_report.sample_ids.push_back(it->second);
                ncv_report.sample_umap_x.push_back(fit.params.ncv->sample_umap_x[k]);
                ncv_report.sample_umap_y.push_back(fit.params.ncv->sample_umap_y[k]);
                ncv_report.colors.push_back(ncv_color.empty()
                    ? std::string("#808080")
                    : ncv_color[static_cast<std::size_t>(it->second)]);
            }
            has_manifold = !ncv_report.sample_ids.empty();
        }
    }

    if (!qc_from_summaries && !qc_known) {
        std::vector<QcCellStats> qc_cells(cell_rows.size());
        std::map<int, long long> prior_totals;
        for (std::size_t i = 0; i < cell_rows.size(); ++i) {
            const ChunkReportCell& c = cell_rows[i].cell;
            qc_cells[i].n_transcripts = static_cast<int>(c.n);
            qc_cells[i].avg_assignment_confidence = c.assign_conf;
            qc_cells[i].second_cluster_count = c.second_cluster_count;
            for (const auto& [label, count] : c.prior_counts) {
                qc_cells[i].prior_counts.emplace_back(label, count);
                prior_totals[label] += count;
            }
        }
        compute_qc_flags(qc_cells, prior_totals, &qc);
    }

    ChunkedReportOutputs out;
    out.sample_rows = sample_rows;
    out.total_molecules = total_core;
    out.molecule_weight = weight;

    ReportInputs ri;
    ri.data = &data;
    if (any_ncv) ri.ncv_color = &ncv_color;
    ri.edge_lengths = edge_lengths.empty() ? nullptr : &edge_lengths;
    if (has_noise) {
        ri.noise = &noise;
        ri.confidence_nn_id = inputs.confidence_nn_id;
    }
    ri.input_path = inputs.input_path;
    ri.command = inputs.command;
    ri.assignment = &assignment;
    if (any_cluster) ri.molecule_clusters = &clusters;
    if (any_ac) ri.assignment_confidence = &ac;
    if (!polygon_collection.empty()) ri.polygons = &polygon_collection;
    ri.cell_stats = &cell_stats;
    ri.cell_stat_names = &cell_names;
    if (!combined_trace.empty()) ri.n_components_trace = &combined_trace;
    if (has_stability) ri.stability = &stability;
    if (has_clustering) ri.clustering = &clustering;
    if (has_manifold) ri.ncv_report = &ncv_report;
    ri.scale = inputs.scale > 0 ? inputs.scale
                                : (!inputs.fits.empty() ? inputs.fits.front().params.scale : 0.0);
    ri.scale_std = inputs.scale_std;
    ri.min_molecules_per_cell = inputs.min_molecules_per_cell;
    ri.qc_flags = &qc;
    ri.stains = inputs.stains;
    ri.settings = inputs.settings;
    ri.molecule_weight = weight;
    ri.total_molecules = total_core;
    ri.prefer_polygons = weight != 1.0;
    ri.extra_sections_html = split_section_html(meta, inputs, total_core, sample_rows, weight);

    const ReportOutputs reports = generate_reports(ri, /*with_segmentation_report=*/true);
    out.dataset_html = reports.dataset_html;
    out.segmentation_html = reports.segmentation_html;
    out.seconds = std::chrono::duration<double>(clock::now() - t0).count();
    return out;
}

}  // namespace baysor
