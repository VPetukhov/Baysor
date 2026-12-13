// One pair of HTML reports for a run whose tissue pieces are cut into chunks
// (see chunk_report.h). The summary format is a small versioned binary file so
// that a report can be rebuilt from the scratch results without loading a
// whole piece.

#include "baysor/reporting/chunk_report.h"

#include "baysor/data_loading/chunk_stitch.h"
#include "baysor/data_loading/chunk_outputs.h"
#include "baysor/reporting/report_image.h"
#include "baysor/utils/resource_estimate.h"

#include "report_internal.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/io/api.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/reader.h>
#include <parquet/statistics.h>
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
#include <string_view>
#include <utility>

namespace baysor {

namespace {

namespace fs = std::filesystem;

constexpr char kSummaryMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'R', 'E', 'P', '\0', '\0', '\0'};
constexpr std::int32_t kSummaryVersion = 2;
constexpr char kNcvSumsMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'N', 'C', 'S', '\0', '\0', '\0'};
constexpr std::int32_t kNcvSumsVersion = 1;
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
    put<std::int32_t>(out, static_cast<std::int32_t>(s.cell_stat_names.size()));
    for (const auto& name : s.cell_stat_names) put_string(out, name);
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

std::string chunk_ncv_gene_sums_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".ncs")).string();
}

void write_chunk_ncv_gene_sums(const std::string& path, const Eigen::MatrixXd& sums,
                               const std::vector<std::int64_t>& molecules) {
    if (sums.cols() != static_cast<Eigen::Index>(molecules.size())) {
        throw std::runtime_error("chunk report: the NCV gene sums do not match the gene table");
    }
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk report: cannot write '" + tmp + "'");
    out.write(kNcvSumsMagic, sizeof(kNcvSumsMagic));
    put<std::int32_t>(out, kNcvSumsVersion);
    put<std::int32_t>(out, static_cast<std::int32_t>(sums.rows()));
    put<std::int32_t>(out, static_cast<std::int32_t>(sums.cols()));
    for (std::int64_t n : molecules) put<std::int64_t>(out, n);
    // Row-major, gene by gene: the report reads one gene at a time.
    for (Eigen::Index g = 0; g < sums.cols(); ++g) {
        for (Eigen::Index k = 0; k < sums.rows(); ++k) put<double>(out, sums(k, g));
    }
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

ChunkNcvGeneSums read_chunk_ncv_gene_sums(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk report: cannot read '" + path + "'");
    char magic[sizeof(kNcvSumsMagic)] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kNcvSumsMagic, sizeof(magic)) != 0) {
        throw std::runtime_error("chunk report: '" + path + "' is not an NCV gene-sum file");
    }
    if (get<std::int32_t>(in) != kNcvSumsVersion) {
        throw std::runtime_error("chunk report: '" + path + "' has an unsupported version");
    }
    ChunkNcvGeneSums s;
    s.n_components = get<std::int32_t>(in);
    s.n_genes = get<std::int32_t>(in);
    if (s.n_components < 0 || s.n_components > 1000 || s.n_genes < 0 || s.n_genes > (1 << 26)) {
        throw std::runtime_error("chunk report: '" + path + "' has an invalid shape");
    }
    s.molecules.resize(static_cast<std::size_t>(s.n_genes));
    for (auto& n : s.molecules) n = get<std::int64_t>(in);
    s.sums.resize(s.n_components, s.n_genes);
    for (Eigen::Index g = 0; g < s.n_genes; ++g) {
        for (Eigen::Index k = 0; k < s.n_components; ++k) s.sums(k, g) = get<double>(in);
    }
    return s;
}

std::string chunk_outline_path(const std::string& dir, int chunk_id) {
    return (fs::path(chunk_final_dir(dir)) /
            ("final-" + std::to_string(chunk_id) + ".outline"))
        .string();
}

void write_chunk_outlines(const std::string& path, const PolygonCollection& polygons) {
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk report: cannot write '" + tmp + "'");
    out.write(kSummaryMagic, sizeof(kSummaryMagic));
    put<std::int32_t>(out, kSummaryVersion);
    put<std::int32_t>(out, static_cast<std::int32_t>(polygons.size()));
    for (const auto& [name, poly] : polygons) {
        const int cell = cell_id_from_name(name);
        if (cell <= 0 || poly.size() == 0) {
            put<std::int32_t>(out, 0);
            put<std::int32_t>(out, 0);
            continue;
        }
        const bool cols = poly.rows() == 2;
        const int n = static_cast<int>(cols ? poly.cols() : poly.rows());
        put<std::int32_t>(out, cell);
        put<std::int32_t>(out, n);
        for (int k = 0; k < n; ++k) {
            put(out, cols ? poly(0, k) : poly(k, 0));
            put(out, cols ? poly(1, k) : poly(k, 1));
        }
    }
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

namespace {

/// The file format check both outline readers share.
std::ifstream open_outline_file(const std::string& path, std::int32_t* n_polygons) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return in;
    char magic[sizeof(kSummaryMagic)] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kSummaryMagic, sizeof(magic)) != 0) {
        throw std::runtime_error("chunk report: '" + path + "' is not an outline file");
    }
    if (get<std::int32_t>(in) != kSummaryVersion) {
        throw std::runtime_error("chunk report: '" + path + "' has another format version");
    }
    *n_polygons = get<std::int32_t>(in);
    if (*n_polygons < 0 || *n_polygons > (1 << 26)) {
        throw std::runtime_error("chunk report: an outline file is invalid");
    }
    return in;
}

}  // namespace

std::vector<ChunkReportPolygon> read_chunk_outlines(const std::string& path) {
    std::vector<ChunkReportPolygon> out;
    std::int32_t n_polygons = 0;
    std::ifstream in = open_outline_file(path, &n_polygons);
    if (!in) return out;
    out.reserve(static_cast<std::size_t>(n_polygons));
    std::vector<double> xy;
    for (std::int32_t i = 0; i < n_polygons; ++i) {
        const std::int32_t cell = get<std::int32_t>(in);
        const std::int32_t n = get<std::int32_t>(in);
        if (n < 0 || n > (1 << 28)) throw std::runtime_error("chunk report: an outline is invalid");
        xy.resize(static_cast<std::size_t>(2 * std::max<std::int32_t>(n, 0)));
        for (double& v : xy) v = get<double>(in);
        if (cell <= 0 || n == 0) continue;
        ChunkReportPolygon p;
        p.cell = cell;
        p.xy = xy;
        out.push_back(std::move(p));
    }
    return out;
}

std::size_t read_chunk_outlines_in_windows(const std::string& path, const std::vector<BBox>& windows,
                                           std::int64_t cell_offset,
                                           PolygonCollection* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;
    std::int32_t n_polygons = 0;
    in = open_outline_file(path, &n_polygons);
    if (!in) return 0;
    std::size_t kept = 0;
    std::vector<double> xy;
    for (std::int32_t i = 0; i < n_polygons; ++i) {
        const std::int32_t cell = get<std::int32_t>(in);
        const std::int32_t n = get<std::int32_t>(in);
        if (n < 0 || n > (1 << 28)) throw std::runtime_error("chunk report: an outline is invalid");
        xy.resize(static_cast<std::size_t>(2 * std::max<std::int32_t>(n, 0)));
        for (double& v : xy) v = get<double>(in);
        if (cell <= 0 || n == 0) continue;
        // The polygon's own bbox against the drawn windows: only the insets
        // that show it need it.
        double x0 = xy[0], x1 = xy[0], y0 = xy[1], y1 = xy[1];
        for (std::int32_t k = 1; k < n; ++k) {
            x0 = std::min(x0, xy[static_cast<std::size_t>(2 * k)]);
            x1 = std::max(x1, xy[static_cast<std::size_t>(2 * k)]);
            y0 = std::min(y0, xy[static_cast<std::size_t>(2 * k) + 1]);
            y1 = std::max(y1, xy[static_cast<std::size_t>(2 * k) + 1]);
        }
        bool visible = false;
        for (const auto& w : windows) {
            if (x1 >= w.xmin && x0 <= w.xmax && y1 >= w.ymin && y0 <= w.ymax) {
                visible = true;
                break;
            }
        }
        if (!visible) continue;
        Eigen::MatrixXd m(2, n);
        for (std::int32_t k = 0; k < n; ++k) {
            m(0, k) = xy[static_cast<std::size_t>(2 * k)];
            m(1, k) = xy[static_cast<std::size_t>(2 * k) + 1];
        }
        (*out)["cell_" + std::to_string(static_cast<std::int64_t>(cell) + cell_offset)] =
            std::move(m);
        ++kept;
    }
    return kept;
}

namespace {

/// The per-window bookkeeping shared by the chunk-store and molecule-table
/// readers: window membership (the exact window counts, the widened one
/// draws), the caps and the per-window composition counters.
class InsetWindowAccumulator {
public:
    InsetWindowAccumulator(const std::vector<BBox>& windows, const std::vector<BBox>& drawn,
                           const ChunkInsetMoleculeOptions& options, InsetMolecules* out)
        : windows_(windows), drawn_(drawn), options_(options), out_(out) {}

    /// Add one core molecule of the piece; `gene` and `cluster` are the
    /// report's 1-based ids (0 = none), `ncv` the packed NCV colour.
    std::size_t rows() const { return out_->x.size(); }

    void add(double x, double y, int gene, int cluster, bool noise, std::uint32_t ncv) {
        for (std::size_t wi = 0; wi < windows_.size(); ++wi) {
            const BBox& w = windows_[wi];
            const bool exact = x >= w.xmin && x <= w.xmax && y >= w.ymin && y <= w.ymax;
            if (!exact) {
                const BBox& d = drawn_[wi];
                if (x < d.xmin || x > d.xmax || y < d.ymin || y > d.ymax) continue;
            }
            if (exact) {
                InsetWindowStats& st = out_->windows[wi];
                ++st.molecules;
                if (gene >= 1 && gene <= options_.n_report_genes) {
                    ++st.gene_counts[static_cast<std::size_t>(gene - 1)];
                }
                if (noise) ++st.noise;
                if (cluster >= 1 && cluster <= options_.n_clusters) {
                    ++st.cluster_counts[static_cast<std::size_t>(cluster - 1)];
                }
                if (st.drawn >= options_.window_cap) continue;
                ++st.drawn;
            }
            out_->x.push_back(x);
            out_->y.push_back(y);
            if (options_.want_ncv) out_->ncv_rgb.push_back(ncv);
            if (options_.want_clusters) {
                out_->cluster_rgb.push_back(
                    (noise || cluster <= 0)
                        ? pack_rgb(Rgb{160, 160, 160})
                        : pack_rgb(categorical_color(cluster - 1)));
            }
        }
    }

private:
    const std::vector<BBox>& windows_;
    const std::vector<BBox>& drawn_;
    const ChunkInsetMoleculeOptions& options_;
    InsetMolecules* out_;
};

void init_inset_molecules(const std::vector<BBox>& windows,
                          const ChunkInsetMoleculeOptions& options, InsetMolecules* out) {
    out->x.clear();
    out->y.clear();
    out->ncv_rgb.clear();
    out->cluster_rgb.clear();
    out->windows.assign(windows.size(), InsetWindowStats{});
    for (auto& s : out->windows) {
        s.gene_counts.assign(static_cast<std::size_t>(std::max(0, options.n_report_genes)), 0);
        s.cluster_counts.assign(static_cast<std::size_t>(std::max(0, options.n_clusters)), 0);
    }
}

/// True when one of the drawn windows may hold molecules of the chunk. The box
/// is the chunk territory's; a prior cell snapped into the chunk puts its core
/// rows up to the cell cap (at most the halo) outside that box, so the box is
/// padded by the halo.
bool chunk_meets_windows(const ChunkStoreChunk& chunk, double pad,
                         const std::vector<BBox>& drawn) {
    for (const auto& w : drawn) {
        if (chunk.x_max + pad < w.xmin || chunk.x_min - pad > w.xmax ||
            chunk.y_max + pad < w.ymin || chunk.y_min - pad > w.ymax) {
            continue;
        }
        return true;
    }
    return false;
}

/// The chunk store's rows of one piece (or of every piece for `component < 0`):
/// the store is the fallback when the piece has no readable molecule table.
std::size_t read_store_insets(const std::string& dir, const ChunkStoreMeta& meta, int component,
                              const std::vector<BBox>& windows, const std::vector<BBox>& drawn,
                              const ChunkInsetMoleculeOptions& options, InsetMolecules* out,
                              InsetWindowAccumulator* acc) {
    std::size_t kept = 0;
    const double pad = std::max(0.0, meta.halo_um);
    for (const auto& chunk : meta.chunks) {
        if (component >= 0 && chunk.component != component) continue;
        if (!chunk_meets_windows(chunk, pad, drawn)) continue;
        const std::int64_t n_rows = chunk.core_rows + chunk.halo_rows;
        ChunkRowStream rows((fs::path(dir) / ("chunk-" + std::to_string(chunk.id) + ".mol")).string());
        ChunkSegMoleculeStream seg(chunk_seg_path(dir, chunk.id));
        ChunkFinStream fin(chunk_fin_path(dir, chunk.id));
        std::int64_t i = 0;
        while (rows.next()) {
            if (!seg.next()) throw std::runtime_error("chunk report: a .seg file is truncated");
            const std::int32_t cell = fin.next();
            const ChunkStoreRow& row = rows.row();
            const ChunkSegMolecule& mol = seg.row();
            if (row.core) {
                const int gene = options.gene_of ? options.gene_of(chunk.component, row.gene) : 0;
                const std::size_t before = out->x.size();
                acc->add(row.x, row.y, gene, mol.cluster, cell == 0,
                         options.want_ncv ? ncv_rgb(mol.ncv_color) : 0);
                kept += out->x.size() - before;
            }
            ++i;
        }
        if (i != n_rows) throw std::runtime_error("chunk report: a chunk store is truncated");
    }
    return kept;
}

std::uint32_t ncv_hex(std::string_view s) {
    if (s.size() < 7 || s[0] != '#') return 0;
    std::array<char, 7> hex{};
    std::memcpy(hex.data(), s.data(), 7);
    return ncv_rgb(hex);
}

/// A string column as UTF-8: parquet may return it dictionary-encoded.
std::shared_ptr<arrow::Array> utf8_column(const std::shared_ptr<arrow::Array>& a) {
    if (a->type_id() == arrow::Type::STRING) return a;
    auto cast = arrow::compute::Cast(*a, arrow::utf8());
    if (!cast.ok()) {
        throw std::runtime_error("chunk report: a string column cannot be read as UTF-8: " +
                                 cast.status().ToString());
    }
    return *cast;
}

/// The piece's final molecule table: only the row groups whose x/y statistics
/// meet one of the drawn windows are read. The row groups are in input row
/// order, so a spatially narrow window can touch many of them; the statistics
/// still let the reader skip the groups outside the window.
std::size_t read_table_insets(const std::string& path, const std::vector<BBox>& drawn,
                              const ChunkInsetMoleculeOptions& options,
                              InsetWindowAccumulator* acc) {
    auto input = arrow::io::ReadableFile::Open(path);
    if (!input.ok()) throw std::runtime_error("cannot open the table");
    parquet::arrow::FileReaderBuilder builder;
    if (!builder.Open(input.ValueOrDie()).ok()) {
        throw std::runtime_error("cannot open the parquet reader");
    }
    // No coalesced pre-buffering: it would hold every selected row group's
    // column chunks at once (hundreds of MiB for a whole slide) next to the
    // report's rasters.
    parquet::ArrowReaderProperties properties;
    properties.set_pre_buffer(false);
    builder.properties(properties);
    auto reader = builder.Build();
    if (!reader.ok()) throw std::runtime_error("cannot read the parquet footer");
    const std::shared_ptr<parquet::FileMetaData> md = (*reader)->parquet_reader()->metadata();
    const parquet::SchemaDescriptor* schema = md->schema();

    enum Role { kX, kY, kGene, kCluster, kNcv, kNoise };
    std::vector<int> indices, roles;
    auto add = [&](const char* name, int role) {
        for (int c = 0; c < schema->num_columns(); ++c) {
            if (schema->Column(c)->name() == name) {
                indices.push_back(c);
                roles.push_back(role);
                return;
            }
        }
    };
    add("x", kX);
    add("y", kY);
    if (options.gene_of_name) add("gene", kGene);
    if (options.n_clusters > 0 || options.want_clusters) add("cluster", kCluster);
    if (options.want_ncv) add("ncv_color", kNcv);
    add("is_noise", kNoise);
    auto role_index = [&](int role) {
        for (std::size_t k = 0; k < roles.size(); ++k) {
            if (roles[k] == role) return static_cast<int>(k);
        }
        return -1;
    };
    const int at_x = role_index(kX), at_y = role_index(kY);
    if (at_x < 0 || at_y < 0) throw std::runtime_error("the table has no x/y columns");
    const int col_x = indices[static_cast<std::size_t>(at_x)];
    const int col_y = indices[static_cast<std::size_t>(at_y)];

    // Row groups by the x/y statistics of their columns; a group without
    // statistics is read.
    std::vector<int> groups;
    for (int g = 0; g < md->num_row_groups(); ++g) {
        const std::unique_ptr<parquet::RowGroupMetaData> rg = md->RowGroup(g);
        if (!rg || rg->num_columns() <= std::max(col_x, col_y)) {
            groups.push_back(g);
            continue;
        }
        const auto x_chunk = rg->ColumnChunk(col_x);
        const auto y_chunk = rg->ColumnChunk(col_y);
        const auto* sx = dynamic_cast<const parquet::DoubleStatistics*>(
            x_chunk->statistics().get());
        const auto* sy = dynamic_cast<const parquet::DoubleStatistics*>(
            y_chunk->statistics().get());
        if (!sx || !sy || !sx->HasMinMax() || !sy->HasMinMax()) {
            groups.push_back(g);
            continue;
        }
        for (const auto& w : drawn) {
            if (sx->max() >= w.xmin && sx->min() <= w.xmax && sy->max() >= w.ymin &&
                sy->min() <= w.ymax) {
                groups.push_back(g);
                break;
            }
        }
    }
    if (groups.empty()) return 0;
    auto batches_result = (*reader)->GetRecordBatchReader(groups, indices);
    if (!batches_result.ok()) throw std::runtime_error("cannot read the selected row groups");
    std::unique_ptr<arrow::RecordBatchReader> batches = std::move(batches_result).ValueOrDie();

    const int at_gene = role_index(kGene), at_cluster = role_index(kCluster);
    const int at_ncv = role_index(kNcv), at_noise = role_index(kNoise);
    std::size_t kept = 0;
    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
        const auto next = batches->Next();
        if (!next.ok()) throw std::runtime_error("cannot read a batch of the table");
        batch = *next;
        if (!batch) break;
        const std::int64_t n = batch->num_rows();
        const auto* x = dynamic_cast<const arrow::DoubleArray*>(batch->column(at_x).get());
        const auto* y = dynamic_cast<const arrow::DoubleArray*>(batch->column(at_y).get());
        if (!x || !y) throw std::runtime_error("the table's x/y are not doubles");
        std::shared_ptr<arrow::Array> gene_arr, ncv_arr, cluster_arr, noise_arr;
        const arrow::StringArray* gene = nullptr;
        const arrow::StringArray* ncv = nullptr;
        if (at_gene >= 0) {
            gene_arr = utf8_column(batch->column(at_gene));
            gene = static_cast<const arrow::StringArray*>(gene_arr.get());
        }
        if (at_ncv >= 0) {
            ncv_arr = utf8_column(batch->column(at_ncv));
            ncv = static_cast<const arrow::StringArray*>(ncv_arr.get());
        }
        if (at_cluster >= 0) {
            const auto& c = batch->column(at_cluster);
            if (c->type_id() == arrow::Type::INT32) cluster_arr = c;
            else {
                auto cast = arrow::compute::Cast(*c, arrow::int32());
                if (!cast.ok()) throw std::runtime_error("the cluster column cannot be read");
                cluster_arr = *cast;
            }
        }
        if (at_noise >= 0) {
            const auto& b = batch->column(at_noise);
            if (b->type_id() == arrow::Type::BOOL) noise_arr = b;
            else {
                auto cast = arrow::compute::Cast(*b, arrow::boolean());
                if (!cast.ok()) throw std::runtime_error("the is_noise column cannot be read");
                noise_arr = *cast;
            }
        }
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int64_t ii = i;
            const int g = gene ? options.gene_of_name(gene->GetString(ii)) : 0;
            const int cluster = cluster_arr
                ? static_cast<const arrow::Int32Array&>(*cluster_arr).Value(ii) : 0;
            const bool noise = noise_arr
                ? static_cast<const arrow::BooleanArray&>(*noise_arr).Value(ii) : false;
            const std::size_t before = acc->rows();
            acc->add(x->Value(ii), y->Value(ii), g, cluster, noise,
                     ncv ? ncv_hex(ncv->GetString(ii)) : 0);
            kept += acc->rows() - before;
        }
    }
    return kept;
}

}  // namespace

std::size_t read_inset_molecules(const std::string& dir, const ChunkStoreMeta& meta,
                                 const std::vector<ChunkInsetMoleculeSource>& sources,
                                 const std::vector<BBox>& windows,
                                 const std::vector<BBox>& drawn,
                                 const ChunkInsetMoleculeOptions& options,
                                 InsetMolecules* out) {
    init_inset_molecules(windows, options, out);
    if (windows.empty() || drawn.size() != windows.size()) return 0;
    InsetWindowAccumulator acc(windows, drawn, options, out);
    std::size_t kept = 0;
    for (const auto& source : sources) {
        bool from_table = false;
        const std::string ext = fs::path(source.molecules).extension().string();
        if (ext == ".parquet" || ext == ".pq") {
            try {
                kept += read_table_insets(source.molecules, drawn, options, &acc);
                from_table = true;
            } catch (const std::exception& e) {
                // The table is the run's own output; a store written next to
                // it holds the same molecules and is the fallback.
                spdlog::warn("Report insets: '{}' is not usable ({}); reading the chunk store "
                             "instead.", source.molecules, e.what());
            }
        }
        if (!from_table) {
            kept += read_store_insets(dir, meta, source.component, windows, drawn, options, out,
                                      &acc);
        }
    }
    // The parquet reader leaves its decompression buffers in Arrow's pool; the
    // report's rasters allocate next and would sit on them.
    arrow::default_memory_pool()->ReleaseUnused();
    return kept;
}

void remove_chunk_report_files(const std::string& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("chunk-", 0) != 0) continue;
        const std::string ext = entry.path().extension().string();
        if (ext == ".report" || ext == ".conv" || ext == ".ncs") fs::remove(entry.path(), ec);
    }
}

void write_chunk_report_summary(const std::string& path, const ChunkReportSummary& summary) {
    write_summary(path, summary);
}

ChunkReportSummary read_chunk_report_summary(const std::string& path, bool with_polygons) {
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
    const std::int32_t n_cell_names = get<std::int32_t>(in);
    if (n_cell_names < 0 || n_cell_names > (1 << 12)) {
        throw std::runtime_error("chunk report: the cell-stat names are invalid");
    }
    s.cell_stat_names.resize(static_cast<std::size_t>(n_cell_names));
    for (auto& name : s.cell_stat_names) name = get_string(in);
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
    for (std::int32_t i = 0; i < n_polygons; ++i) {
        const std::int32_t cell = get<std::int32_t>(in);
        const std::int32_t n = get<std::int32_t>(in);
        if (n < 0 || n > (1 << 28)) throw std::runtime_error("chunk report: a polygon is invalid");
        const std::streamoff bytes = static_cast<std::streamoff>(2) * n * sizeof(double);
        if (!with_polygons) {
            // The report streams the outline sidecars instead, so a summary's
            // polygons are read only by an explicit request (a one-chunk piece
            // of an older scratch).
            in.seekg(bytes, std::ios::cur);
            if (!in) throw std::runtime_error("chunk report: a summary is truncated");
            continue;
        }
        ChunkReportPolygon p;
        p.cell = cell;
        p.xy.resize(static_cast<std::size_t>(n));
        for (double& v : p.xy) v = get<double>(in);
        s.polygons.push_back(std::move(p));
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

bool report_sample_keeps(std::int64_t core_index, std::int64_t input_row, std::int64_t stride,
                         const std::vector<std::int64_t>* extra_rows) {
    if (stride < 1) stride = 1;
    if (core_index % stride == 0) return true;
    return extra_rows != nullptr && !extra_rows->empty() &&
           std::binary_search(extra_rows->begin(), extra_rows->end(), input_row);
}

void write_chunk_report_summary_from_files(const std::string& dir, const ChunkStoreMeta& meta,
                                           const ChunkStoreChunk& chunk,
                                           const ChunkStoreComponent& component,
                                           std::int64_t sample_stride,
                                           const std::vector<std::int64_t>* extra_rows) {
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
            if (report_sample_keeps(core_index, row.input_row, stride, extra_rows)) {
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
    // The outlines of the cells this chunk keeps are in the finalisation's
    // sidecar (`final-<id>.outline`); the report streams that file and keeps
    // only the polygons of the windows it draws, so the summary carries a flag
    // rather than the polygons.
    std::error_code outline_ec;
    if (fs::is_regular_file(chunk_outline_path(dir, chunk.id), outline_ec)) {
        s.flags |= kHasPolygons;
    }
    s.flags |= (s.has_qc ? kHasQc : 0) | (s.has_trace ? kHasTrace : 0);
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
                                       const std::vector<double>& distances,
                                       std::int64_t sample_stride,
                                       const std::vector<std::int64_t>* extra_rows) {
    const std::int64_t stride = std::max<std::int64_t>(1, sample_stride);
    ChunkReportSummary s;
    s.chunk_id = chunk_id;
    s.component = component;
    s.local_id = local_id;
    s.n_genes = static_cast<std::int32_t>(component_meta.gene_names.size());
    s.is_3d = component_meta.is_3d;
    s.sample_stride = stride;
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
        // The sample of a cut piece: every stride-th core row and the manifold's rows.
        const std::int64_t input_row = iu < data.input_row.size() ? data.input_row[iu] : i;
        if (!report_sample_keeps(i, input_row, stride, extra_rows)) continue;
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
        m.input_row = input_row;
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
    s.cell_stat_names = cell_stat_names;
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
    s.qc = qc_summary;
    s.has_qc = true;
    // The outlines are the finalisation's sidecar; the report streams them.
    std::error_code outline_ec;
    const bool has_outlines = fs::is_regular_file(
        chunk_outline_path(fs::path(path).parent_path().string(), chunk_id), outline_ec);
    s.flags = kHasCells | kHasQc | (has_outlines ? kHasPolygons : 0);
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

/// The cell-stats table of one piece: its columns' names and its row count. The
/// rows are never held here: the report reads the columns it needs with the
/// union of the pieces' names and streams every row straight into the final
/// matrix, so a 2 M-cell piece costs one matrix instead of a vector per cell.
struct CellTable {
    std::vector<std::string> names;
    std::int64_t rows = 0;
    std::string path;                      ///< the file (empty for a summary)
    const ChunkReportSummary* summary = nullptr;  ///< a one-chunk piece's summary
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

std::int64_t count_csv_rows(const std::string& path) {
    std::ifstream in(path);
    if (!in) return 0;
    std::string line;
    std::getline(in, line);  // the header
    std::int64_t rows = 0;
    while (std::getline(in, line)) {
        if (!line.empty()) ++rows;
    }
    return rows;
}

CellTable describe_cell_table_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("chunk report: cannot read the cell stats '" + path + "'");
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("chunk report: '" + path + "' is empty");
    const std::vector<std::string> head = split_csv(line);
    CellTable table;
    table.path = path;
    for (const auto& name : head) {
        if (name == "cell" || name == "qc_flags") continue;
        table.names.push_back(name);
    }
    table.rows = count_csv_rows(path);
    return table;
}

/// The columns of a parquet cell table that the report may use (the same
/// filter as the CSV: `cell` and `qc_flags` are not numeric data).
CellTable describe_cell_table_parquet(const std::string& path) {
    auto input = arrow::io::ReadableFile::Open(path);
    if (!input.ok()) throw std::runtime_error("chunk report: cannot read the cell stats '" + path + "'");
    parquet::arrow::FileReaderBuilder builder;
    if (!builder.Open(input.ValueOrDie()).ok()) {
        throw std::runtime_error("chunk report: cannot open the cell stats '" + path + "'");
    }
    auto reader = builder.Build();
    if (!reader.ok()) throw std::runtime_error("chunk report: cannot read the cell stats '" + path + "'");
    std::shared_ptr<arrow::Schema> schema;
    if (!(*reader)->GetSchema(&schema).ok() || !schema) {
        throw std::runtime_error("chunk report: cannot read the cell stats '" + path + "'");
    }
    CellTable table;
    table.path = path;
    table.rows = (*reader)->parquet_reader()->metadata()->num_rows();
    for (int c = 0; c < schema->num_fields(); ++c) {
        const std::string name = schema->field(c)->name();
        if (name == "cell" || name == "qc_flags") continue;
        table.names.push_back(name);
    }
    return table;
}

CellTable describe_cell_table(const std::string& path) {
    const std::string ext = fs::path(path).extension().string();
    if (ext == ".parquet" || ext == ".pq") return describe_cell_table_parquet(path);
    return describe_cell_table_csv(path);
}

/// Append a piece's rows to `cell_stats`, which the caller allocated with the
/// union's column order: `at` maps the piece's column index to the matrix's.
/// `qc_flags` (the piece's qc_flags strings) is only read when `count_qc` is
/// set, i.e. when the run has no exact QC summary (an older scratch).
void fill_cell_table(const CellTable& piece, const std::vector<int>& at,
                     Eigen::MatrixXd* cell_stats, std::int64_t row0, bool count_qc,
                     QcFlagSummary* qc) {
    const auto add_flags = [&](const std::string& flags) {
        if (flags.empty()) return;
        ++qc->n_flagged_cells;
        std::string flag;
        for (char ch : flags) {
            if (ch == ';') {
                if (!flag.empty()) {
                    ++qc->per_flag[flag];
                    flag.clear();
                }
            } else {
                flag += ch;
            }
        }
        if (!flag.empty()) ++qc->per_flag[flag];
    };
    if (piece.summary != nullptr) {
        const ChunkReportSummary& s = *piece.summary;
        const auto names = piece.names;
        auto col = [&](const std::string& name) {
            for (std::size_t k = 0; k < names.size(); ++k) {
                if (names[k] == name) return static_cast<int>(k);
            }
            return -1;
        };
        const int cx = col("x"), cy = col("y"), cz = col("z"), cn = col("n_transcripts");
        const int carea = col("area"), cel = col("elongation"), cdens = col("density");
        const int cpur = col("max_cluster_frac"), cac = col("avg_assignment_confidence");
        const int cconf = col("avg_confidence"), clife = col("lifespan"), ccl = col("cluster");
        auto value = [&](const ChunkReportCell& c, int k) {
            if (k == cx) return c.x;
            if (k == cy) return c.y;
            if (k == cz) return c.z;
            if (k == cn) return c.n;
            if (k == carea) return c.area;
            if (k == cel) return c.elongation;
            if (k == cdens) return c.density;
            if (k == cpur) return c.purity;
            if (k == cac) return c.assign_conf;
            if (k == cconf) return c.avg_confidence;
            if (k == clife) return c.lifespan;
            if (k == ccl) return static_cast<double>(c.cluster);
            return std::numeric_limits<double>::quiet_NaN();
        };
        for (std::size_t r = 0; r < s.cells.size(); ++r) {
            for (std::size_t k = 0; k < names.size(); ++k) {
                if (at[k] < 0) continue;
                (*cell_stats)(static_cast<Eigen::Index>(row0 + static_cast<std::int64_t>(r)),
                              at[k]) = value(s.cells[r], static_cast<int>(k));
            }
            // A one-chunk piece's summary carries the exact QC counts, not
            // per-cell flags: nothing to count here.
        }
        return;
    }
    const std::string ext = fs::path(piece.path).extension().string();
    if (ext == ".parquet" || ext == ".pq") {
        auto input = arrow::io::ReadableFile::Open(piece.path);
        if (!input.ok()) throw std::runtime_error("chunk report: cannot read the cell stats '" +
                                                  piece.path + "'");
        parquet::arrow::FileReaderBuilder builder;
        if (!builder.Open(input.ValueOrDie()).ok()) {
            throw std::runtime_error("chunk report: cannot open the cell stats '" + piece.path + "'");
        }
        auto reader = builder.Build();
        if (!reader.ok()) throw std::runtime_error("chunk report: cannot read the cell stats '" +
                                                   piece.path + "'");
        auto schema = (*reader)->parquet_reader()->metadata()->schema();
        // The columns this piece contributes to the union, by parquet index.
        std::vector<int> indices;
        std::vector<int> union_at;
        for (int c = 0; c < schema->num_columns(); ++c) {
            const std::string name = schema->Column(c)->name();
            for (std::size_t k = 0; k < piece.names.size(); ++k) {
                if (piece.names[k] == name && at[k] >= 0) {
                    indices.push_back(c);
                    union_at.push_back(at[k]);
                    break;
                }
            }
        }
        int qc_index = -1;
        if (count_qc) {
            for (int c = 0; c < schema->num_columns(); ++c) {
                if (schema->Column(c)->name() == "qc_flags") qc_index = c;
            }
            if (qc_index >= 0) indices.push_back(qc_index);
        }
        std::vector<int> row_groups;
        const int n_row_groups = (*reader)->parquet_reader()->metadata()->num_row_groups();
        for (int g = 0; g < n_row_groups; ++g) row_groups.push_back(g);
        auto batches_result = (*reader)->GetRecordBatchReader(row_groups, indices);
        if (!batches_result.ok()) {
            throw std::runtime_error("chunk report: cannot read the cell stats '" + piece.path + "'");
        }
        std::unique_ptr<arrow::RecordBatchReader> batches = std::move(batches_result).ValueOrDie();
        std::int64_t row = row0;
        std::shared_ptr<arrow::RecordBatch> batch;
        while (batches->ReadNext(&batch).ok() && batch) {
            for (int j = 0; j < batch->num_columns(); ++j) {
                const bool is_qc = qc_index >= 0 && indices[static_cast<std::size_t>(j)] == qc_index;
                const auto col = batch->column(j);
                if (is_qc) {
                    const auto arr = std::dynamic_pointer_cast<arrow::StringArray>(col);
                    if (!arr) continue;
                    for (std::int64_t i = 0; i < arr->length(); ++i) {
                        if (arr->IsValid(i)) add_flags(arr->GetString(i));
                    }
                    continue;
                }
                auto cast = arrow::compute::Cast(col, arrow::float64());
                if (!cast.ok()) continue;
                const auto arr = std::static_pointer_cast<arrow::DoubleArray>((*cast).make_array());
                const int target = union_at[static_cast<std::size_t>(j)];
                for (std::int64_t i = 0; i < arr->length(); ++i) {
                    if (!arr->IsValid(i)) continue;
                    (*cell_stats)(static_cast<Eigen::Index>(row + i), target) = arr->Value(i);
                }
            }
            row += batch->num_rows();
        }
        if (qc) qc->n_cells = std::max(qc->n_cells, static_cast<int>(row));
        return;
    }
    std::ifstream in(piece.path);
    if (!in) throw std::runtime_error("chunk report: cannot read the cell stats '" + piece.path + "'");
    std::string line;
    std::getline(in, line);  // the header
    const std::vector<std::string> head = split_csv(line);
    std::vector<int> numeric;
    int qc_at = -1;
    for (const auto& name : head) {
        if (name == "cell") continue;
        if (name == "qc_flags") { qc_at = static_cast<int>(&name - head.data()); continue; }
        numeric.push_back(static_cast<int>(&name - head.data()));
    }
    std::int64_t row = row0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const std::vector<std::string> f = split_csv(line);
        for (std::size_t k = 0; k < piece.names.size(); ++k) {
            if (at[k] < 0) continue;
            const std::size_t field = static_cast<std::size_t>(numeric[k]);
            if (field >= f.size()) continue;
            (*cell_stats)(static_cast<Eigen::Index>(row), at[k]) = parse_double(f[field]);
        }
        if (count_qc && qc_at >= 0 && static_cast<std::size_t>(qc_at) < f.size()) {
            add_flags(f[static_cast<std::size_t>(qc_at)]);
        }
        ++row;
    }
    if (qc) qc->n_cells = std::max(qc->n_cells, static_cast<int>(row));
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
    using namespace baysor::report;
    std::string h = section_start("split", "Split run: tissue pieces and chunks");

    // The schematic: one image with every piece id and chunk border/id.
    const fs::path png = fs::path(inputs.output_dir) / "components.png";
    std::ifstream png_in(png, std::ios::binary);
    std::string map_body;
    if (png_in) {
        std::vector<char> bytes((std::istreambuf_iterator<char>(png_in)),
                                std::istreambuf_iterator<char>());
        if (!bytes.empty()) {
            const std::string uri = "data:image/png;base64," +
                base64_encode(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
            map_body = "<img class=\"plain\" alt=\"Tissue pieces and chunks\" "
                       "style=\"width:min(100%,760px);height:auto;image-rendering:pixelated\" "
                       "src=\"" + uri + "\">";
        }
    }
    if (map_body.empty()) map_body = "<p class=\"note\">The schematic is not available.</p>";
    h += section_start("split-map", "Tissue pieces and chunks", true);
    h += figure_block(
        "split-map",
        "Each colour is one tissue piece, labelled with its id; the lines are the chunk borders, labelled "
        "with the chunk id. A good split covers the tissue with pieces of comparable size, and no piece "
        "spans two distant blobs. Pieces that touch only through a thin bridge cost halo molecules; a "
        "long, thin chunk costs more of them than a square one.",
        map_body,
        "The pieces were found from the molecule density; a piece with fewer molecules than the component "
        "size rule stays part of its neighbour. The image is also written as <code>components.png</code>.",
        "");
    h += "</details>";

    // Per-piece table.
    std::map<int, int> chunks_per_component;
    std::map<int, std::int64_t> rows_per_component;
    std::map<int, std::int64_t> core_per_component;
    for (const auto& c : meta.chunks) {
        ++chunks_per_component[c.component];
        rows_per_component[c.component] += c.core_rows + c.halo_rows;
        core_per_component[c.component] += c.core_rows;
    }
    std::string table = "<div class=\"card\"><table class=\"kv\"><tr><td>piece</td><td>chunks</td>"
                        "<td>molecules</td><td>genes</td><td>scale</td></tr>";
    char buf[160];
    for (const auto& c : meta.components) {
        if (chunks_per_component.find(c.id) == chunks_per_component.end()) continue;
        table += "<tr><td><b>" + std::to_string(c.id) + "</b></td><td>" +
                 std::to_string(chunks_per_component[c.id]) + "</td><td>" +
                 format_count(core_per_component[c.id]) + "</td><td>" +
                 std::to_string(c.gene_names.size()) + "</td><td>";
        if (c.scale > 0) {
            std::snprintf(buf, sizeof buf, "%.2f", c.scale);
            table += buf;
        } else {
            table += "&ndash;";
        }
        table += "</td></tr>";
    }
    table += "</table></div>";
    h += section_start("split-table", "Pieces and chunks", true);
    h += figure_block(
        "split-table",
        "Each row is one tissue piece: its chunks, molecules and gene panel. Pieces of very different "
        "sizes are expected on a slide with debris; a one-chunk piece keeps every molecule in the report, "
        "while a cut piece reports a weighted sample.",
        table,
        "Molecules are the core molecules (a molecule within a chunk halo is counted once, by the chunk "
        "that owns it). Scale is the run's cell scale for the piece.");
    h += "</details>";

    std::vector<std::pair<std::string, std::string>> rows;
    rows.push_back({"Pieces / chunks", std::to_string(meta.components.size()) + " / " +
                                          std::to_string(meta.chunks.size())});
    rows.push_back({"Parameters", inputs.shared_parameters
                                      ? "shared by the chunks of each piece (one noise model, graph "
                                        "thresholds, MRF profiles and NCV model per piece)"
                                      : "fitted independently for every chunk"});
    if (inputs.memory_limit > 0) {
        rows.push_back({"Memory limit", format_bytes(static_cast<double>(inputs.memory_limit))});
    }
    if (inputs.peak_rss_bytes > 0) {
        // Filled in by the run after the report stage, when its peak is known
        // (see run_chunked_run): the report itself is part of the run peak.
        rows.push_back({"Run peak RSS", "<!--run-peak--> (the whole process, report included)"});
    }
    if (total_core > 0 && weight > 1.0 + 1e-9) {
        std::snprintf(buf, sizeof buf, "%s of %s molecules (one in %.2f, weighted in the maps and charts; "
                                    "the dataset insets draw every molecule of their windows)",
                      format_count(static_cast<std::int64_t>(sample_rows)).c_str(),
                      format_count(total_core).c_str(), weight);
        rows.push_back({"Report sample", buf});
    } else if (total_core > 0) {
        rows.push_back({"Report sample", "all " + format_count(total_core) +
                                             " molecules (every inset and map draws every molecule)"});
    }
    rows.push_back({"Convergence",
                    "one trace per chunk for the cell counts; the molecule-clustering chart is the "
                    "shared MRF fit's per-iteration share of molecules above the stop tolerance"});
    h += "<div class=\"card\">" + kv_table(rows) + "</div>";
    std::vector<Warning> warnings;
    for (const auto& note : inputs.notes) warnings.push_back({1, note});
    if (!warnings.empty()) h += warnings_box(warnings);
    h += "</details>";
    return h;
}

}  // namespace

ChunkedReportOutputs generate_chunked_reports(const ChunkedReportInputs& inputs) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    ChunkStore store(inputs.scratch_dir);
    const ChunkStoreMeta& meta = store.meta();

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

    // The run's exact core-molecule count: every chunk's report sample is
    // weighted to it, whether the chunk kept one row in K or all of them.
    std::int64_t total_core = 0;
    for (const auto& chunk : meta.chunks) {
        if (!offsets.empty() && offsets.find(chunk.component) == offsets.end()) continue;
        total_core += chunk.core_rows;
    }

    // Every chunk's summary: a missing one would silently drop a part of the
    // run from the reports, so it is an error, not a warning.
    std::vector<ChunkReportSummary> summaries;
    for (const auto& chunk : meta.chunks) {
        if (!offsets.empty() && offsets.find(chunk.component) == offsets.end()) continue;
        const std::string path = chunk_report_summary_path(inputs.scratch_dir, chunk.id);
        try {
            summaries.push_back(read_chunk_report_summary(path, /*with_polygons=*/false));
        } catch (const std::exception& e) {
            throw std::runtime_error("chunk report: chunk " + std::to_string(chunk.id) +
                                     " has no readable report summary ('" + path + "'): " +
                                     e.what());
        }
    }
    if (summaries.empty()) {
        throw std::runtime_error("chunk report: the store '" + inputs.scratch_dir +
                                 "' has no chunk of this run");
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
    std::vector<double> ac;
    std::vector<std::string> ncv_color;
    bool any_ncv = false, any_cluster = false, any_ac = false;
    int n_clusters = 0;
    std::vector<double> edge_lengths;
    for (const auto& s : summaries) {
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
    // The samples are copied into `data`; release the summaries' rows before
    // the report rasters allocate.
    for (auto& s : summaries) {
        std::vector<ChunkReportMolecule>().swap(s.molecules);
        std::vector<double>().swap(s.distances);
        std::vector<std::int64_t>().swap(s.gene_counts);
    }

    std::function<void(const std::vector<BBox>&, PolygonCollection&)> ri_loader;

    // Cells: the summaries of one-chunk pieces carry them; a cut piece reads
    // its merged cell-stats table. Only the columns' names are collected
    // first; every piece's rows are then streamed straight into the one matrix
    // (column-major, so each column is written once), never into a vector per
    // cell.
    std::vector<CellTable> pieces;
    if (summary_cells) {
        for (const auto& s : summaries) {
            CellTable table;
            table.names = s.cell_stat_names;
            if (table.names.empty()) {
                table.names = {"x", "y", "n_transcripts", "density", "elongation", "area",
                               "avg_confidence"};
            }
            table.rows = static_cast<std::int64_t>(s.cells.size());
            table.summary = &s;
            pieces.push_back(std::move(table));
        }
    } else {
        for (const auto& c : inputs.components) {
            if (c.cell_stats.empty()) {
                spdlog::warn("Chunk report: piece {} has no cell-stats file.", c.component);
                continue;
            }
            pieces.push_back(describe_cell_table(c.cell_stats));
        }
    }
    std::vector<std::string> cell_names;
    std::unordered_map<std::string, int> col_at;
    for (const auto& piece : pieces) {
        for (const auto& name : piece.names) {
            if (col_at.emplace(name, static_cast<int>(cell_names.size())).second) {
                cell_names.push_back(name);
            }
        }
    }
    std::int64_t total_cells = 0;
    for (const auto& piece : pieces) total_cells += piece.rows;
    Eigen::MatrixXd cell_stats(static_cast<Eigen::Index>(total_cells),
                               static_cast<Eigen::Index>(cell_names.size()));
    cell_stats.fill(std::numeric_limits<double>::quiet_NaN());

    // QC: the pieces' exact summaries (the finalisation computed them from
    // every cell, sampled or not). Older scratch results only have the
    // per-cell qc_flags column, which the streaming pass counts.
    QcFlagSummary qc;
    for (const auto& c : inputs.components) {
        qc.n_cells += c.qc.n_cells;
        qc.n_flagged_cells += c.qc.n_flagged_cells;
        for (const auto& [flag, count] : c.qc.per_flag) qc.per_flag[flag] += count;
    }
    if (qc.n_cells == 0 && summary_cells) {
        for (const auto& s : summaries) {
            qc.n_cells += s.qc.n_cells;
            qc.n_flagged_cells += s.qc.n_flagged_cells;
            for (const auto& [flag, count] : s.qc.per_flag) qc.per_flag[flag] += count;
        }
    }
    const bool count_qc = qc.n_cells == 0;
    {
        std::int64_t row0 = 0;
        for (const auto& piece : pieces) {
            std::vector<int> at(piece.names.size(), -1);
            for (std::size_t k = 0; k < piece.names.size(); ++k) {
                at[k] = col_at[piece.names[k]];
            }
            fill_cell_table(piece, at, &cell_stats, row0, count_qc, &qc);
            row0 += piece.rows;
        }
    }
    // The rows are in the matrix: the summaries' per-cell structs can go
    // before the rasters allocate.
    for (auto& s : summaries) std::vector<ChunkReportCell>().swap(s.cells);
    if (count_qc) qc.n_cells = static_cast<int>(total_cells);

    // Outlines: from the per-chunk sidecars, filtered to the windows the
    // report draws (see `polygon_loader`); the summary no longer carries them.
    if (summary_polygons) {
        ri_loader = [&](const std::vector<BBox>& windows, PolygonCollection& out) {
            std::size_t kept = 0;
            std::int64_t missing = 0;
            for (const auto& chunk : meta.chunks) {
                if (!offsets.empty() && offsets.find(chunk.component) == offsets.end()) continue;
                const std::string path = chunk_outline_path(inputs.scratch_dir, chunk.id);
                std::error_code ec;
                if (!fs::is_regular_file(path, ec)) {
                    ++missing;
                    continue;
                }
                const std::int64_t off = offsets.count(chunk.component)
                    ? offsets[chunk.component] : 0;
                kept += read_chunk_outlines_in_windows(path, windows, off, &out);
            }
            if (missing > 0) {
                spdlog::warn("Chunk report: {} chunk(s) have no outline sidecar; their outlines "
                             "are left out of the insets.", missing);
            }
            spdlog::info("Report outlines: {} of {} cells kept from the sidecars.", format_count(
                             static_cast<std::int64_t>(kept)), format_count(total_cells));
        };
    } else {
        // An older scratch without outlines: the piece's merged GeoJSON (or
        // parquet) polygon file, filtered to the windows after it is read.
        std::vector<ChunkReportPolygon> polygons;
        for (const auto& c : inputs.components) {
            if (c.polygons_2d.empty()) continue;
            auto part = read_geojson_polygons(c.polygons_2d, c.component, c.cell_offset);
            polygons.insert(polygons.end(), part.begin(), part.end());
        }
        ri_loader = [polygons = std::move(polygons)](const std::vector<BBox>& windows,
                                                     PolygonCollection& out) {
            for (const auto& p : polygons) {
                if (p.xy.size() < 6 || p.xy.size() % 2 != 0) continue;
                double x0 = p.xy[0], x1 = p.xy[0], y0 = p.xy[1], y1 = p.xy[1];
                for (std::size_t k = 1; k < p.xy.size() / 2; ++k) {
                    x0 = std::min(x0, p.xy[2 * k]);
                    x1 = std::max(x1, p.xy[2 * k]);
                    y0 = std::min(y0, p.xy[2 * k + 1]);
                    y1 = std::max(y1, p.xy[2 * k + 1]);
                }
                bool visible = false;
                for (const auto& w : windows) {
                    if (x1 >= w.xmin && x0 <= w.xmax && y1 >= w.ymin && y0 <= w.ymax) {
                        visible = true;
                        break;
                    }
                }
                if (!visible) continue;
                const int n = static_cast<int>(p.xy.size() / 2);
                Eigen::MatrixXd m(2, n);
                for (int k = 0; k < n; ++k) {
                    m(0, k) = p.xy[static_cast<std::size_t>(2 * k)];
                    m(1, k) = p.xy[static_cast<std::size_t>(2 * k + 1)];
                }
                out["cell_" + std::to_string(p.cell)] = std::move(m);
            }
        };
    }

    // A report with every molecule (a one-chunk piece, or a cut piece that
    // sampled nothing) is the monolith's report: load all outlines, so the
    // whole-tissue outline layers match the monolith's bytes. A cut piece with
    // a sample streams only its inset windows (the step-5 memory bound).
    PolygonCollection all_outlines;
    if (weight == 1.0 && ri_loader) {
        const BBox everything{-1e300, -1e300, 1e300, 1e300};
        ri_loader({everything}, all_outlines);
    }

    // Per-chunk traces: the chart sums the chunks' cell counts per iteration.
    std::vector<const ChunkReportTrace*> traces;
    for (const auto& s : summaries) if (s.has_trace) traces.push_back(&s.trace);
    std::vector<std::unordered_map<int, int>> combined_trace;
    // The end-of-run stability of the chunk loops: the change fraction and the
    // cell drift are weighted by the chunk's core molecules, the windows and
    // the iteration counts are the maxima, and the auto-stop line says the
    // last plateau or that some chunk hit the cap.
    BmmStabilityStats stability;
    bool has_stability = false;
    bool any_cap = false;
    double change_sum = 0, change_weight = 0, drift_sum = 0, drift_weight = 0;
    for (const auto& s : summaries) {
        if (!s.has_trace) continue;
        const BmmStabilityStats& st = s.trace.stability;
        has_stability = true;
        stability.history_window = std::max(stability.history_window, st.history_window);
        stability.change_iters = std::max(stability.change_iters, st.change_iters);
        stability.drift_iters = std::max(stability.drift_iters, st.drift_iters);
        stability.n_cells_end += st.n_cells_end;
        stability.n_iters_run = std::max(stability.n_iters_run, st.n_iters_run);
        stability.iters_cap = std::max(stability.iters_cap, st.iters_cap);
        stability.plateau_iter = std::max(stability.plateau_iter, st.plateau_iter);
        if (st.plateau_iter == 0) any_cap = true;
        const double w = static_cast<double>(std::max<std::int64_t>(1, s.n_core));
        if (st.has_change()) {
            change_sum += w * st.change_frac;
            change_weight += w;
        }
        if (st.has_drift()) {
            drift_sum += w * st.cell_drift;
            drift_weight += w;
        }
    }
    if (any_cap) stability.plateau_iter = 0;
    if (change_weight > 0) stability.change_frac = change_sum / change_weight;
    if (drift_weight > 0) stability.cell_drift = drift_sum / drift_weight;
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

    // Noise model, the clustering convergence and the gene manifold are
    // piece-wide fits (a split run has one set of charts, from its first
    // piece).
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
        if (!fit.profile_above_tol_fracs.empty()) {
            // The chart plots the real stop statistic of this build: the
            // per-iteration share of core molecules whose confidence-weighted
            // probability changed by at least the tolerance. The caption needs
            // the rule's own facts, not a guess from the trace length.
            clustering.diffs = fit.profile_max_diffs;
            clustering.change_fracs = fit.profile_change_fracs;
            clustering.above_tol_fracs = fit.profile_above_tol_fracs;
            clustering.stop_tolerance = fit.profile_stop_tolerance;
            clustering.stop_window = fit.profile_stop_window;
            clustering.converged = fit.profile_converged;
            clustering.stop_iteration = fit.profile_stop_iteration;
            clustering.stopped_at_max_iters = fit.profile_stopped_at_max_iters;
            has_clustering = true;
        }
        if (fit.profile_final.rows() > 0) {
            // P(gene | cluster) for the gene manifold's colours, in the report's gene order (the
            // piece's columns are its own genes; the union of a split run has others).
            const auto& mapping = gene_maps[static_cast<std::size_t>(fit.component)];
            Eigen::MatrixXd exprs = Eigen::MatrixXd::Zero(
                fit.profile_final.rows(), static_cast<Eigen::Index>(global_genes.size()));
            for (Eigen::Index g = 0; g < fit.profile_final.cols(); ++g) {
                const auto it = mapping.find(static_cast<int>(g));
                if (it != mapping.end() && it->second > 0) {
                    exprs.col(it->second - 1) = fit.profile_final.col(g);
                }
            }
            clustering.exprs = std::move(exprs);
        }
        // The whole-piece gene manifold: the per-gene sums every chunk wrote
        // during its colour projection, added up here. The chunk boundaries
        // do not drop a gene: every core molecule counts in one chunk.
        // Only a `full` colour model has the anchor UMAP the manifold needs;
        // the fast colours are a direct gene-coordinate palette and draw no
        // manifold, as in a monolith run.
        if (fit.params.ncv && fit.params.ncv->usable() && !fit.params.ncv->fast) {
            const NcvColorModel& model = *fit.params.ncv;
            const int n_comp = model.n_components;
            const int n_piece_genes = static_cast<int>(model.gene_emb_t.cols());
            Eigen::MatrixXd sums = Eigen::MatrixXd::Zero(n_comp, n_piece_genes);
            std::vector<std::int64_t> counts(static_cast<std::size_t>(n_piece_genes), 0);
            bool complete = n_comp > 0 && n_piece_genes > 0;
            for (const auto& s : summaries) {
                if (s.component != fit.component) continue;
                try {
                    ChunkNcvGeneSums chunk =
                        read_chunk_ncv_gene_sums(chunk_ncv_gene_sums_path(inputs.scratch_dir, s.chunk_id));
                    if (chunk.n_components != n_comp || chunk.n_genes != n_piece_genes) {
                        throw std::runtime_error("the gene table or the NCV model changed");
                    }
                    sums += chunk.sums;
                    for (int g = 0; g < n_piece_genes; ++g) {
                        counts[static_cast<std::size_t>(g)] +=
                            chunk.molecules[static_cast<std::size_t>(g)];
                    }
                } catch (const std::exception& e) {
                    spdlog::warn("Chunk report: chunk {} has no usable NCV gene sums ('{}': {}); the "
                                 "gene manifold is not drawn.", s.chunk_id,
                                 chunk_ncv_gene_sums_path(inputs.scratch_dir, s.chunk_id), e.what());
                    complete = false;
                    break;
                }
            }
            if (complete) {
                // Map the piece's gene order onto the report's gene table (the
                // union for a split run; the piece's own for one piece).
                const auto& mapping = gene_maps[static_cast<std::size_t>(fit.component)];
                Eigen::MatrixXd global_sums = Eigen::MatrixXd::Zero(n_comp, global_genes.size());
                std::vector<std::int64_t> global_counts(global_genes.size(), 0);
                bool any = false;
                for (int g = 0; g < n_piece_genes; ++g) {
                    const auto it = mapping.find(g);
                    if (it == mapping.end() || it->second <= 0) continue;
                    const std::size_t col = static_cast<std::size_t>(it->second - 1);
                    global_sums.col(static_cast<Eigen::Index>(col)) =
                        sums.col(static_cast<Eigen::Index>(g));
                    global_counts[col] = counts[static_cast<std::size_t>(g)];
                    any = any || global_counts[col] > 0;
                }
                if (any) {
                    fill_gene_report_points(model, global_sums, global_counts, ncv_report);
                    has_manifold = !ncv_report.gene_ids.empty();
                }
            }
        }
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
    if (weight == 1.0 && !all_outlines.empty()) ri.polygons = &all_outlines;
    else if (ri_loader) ri.polygon_loader = std::move(ri_loader);
    if (weight > 1.0 + 1e-9) {
        // The insets of a sampled report draw every molecule of their windows:
        // each piece's final molecule table is read again, keeping only the row
        // groups (and rows) that meet a window (a few MB, bounded per window),
        // while the maps and charts keep the sample.
        ri.inset_molecule_loader = [&](const std::vector<BBox>& windows,
                                       const std::vector<BBox>& drawn, InsetMolecules& out) {
            std::unordered_map<std::string, int> gene_at;
            for (std::size_t g = 0; g < global_genes.size(); ++g) {
                gene_at.emplace(global_genes[g], static_cast<int>(g) + 1);
            }
            ChunkInsetMoleculeOptions opt;
            opt.gene_of = [&gene_maps](int component, int gene) {
                const auto& mapping = gene_maps[static_cast<std::size_t>(component)];
                const auto it = mapping.find(gene - 1);
                return it == mapping.end() ? 0 : it->second;
            };
            opt.gene_of_name = [&gene_at](const std::string& name) {
                const auto it = gene_at.find(name);
                return it == gene_at.end() ? 0 : it->second;
            };
            opt.n_report_genes = static_cast<int>(global_genes.size());
            opt.n_clusters = n_clusters;
            opt.want_ncv = any_ncv;
            opt.want_clusters = any_cluster;
            std::vector<ChunkInsetMoleculeSource> sources;
            for (const auto& c : inputs.components) {
                if (!offsets.empty() && offsets.find(c.component) == offsets.end()) continue;
                sources.push_back({c.component, c.molecules});
            }
            const auto t_inset = clock::now();
            const std::size_t rows = read_inset_molecules(inputs.scratch_dir, meta, sources,
                                                          windows, drawn, opt, &out);
            const double inset_seconds =
                std::chrono::duration<double>(clock::now() - t_inset).count();
            std::int64_t inside = 0;
            std::size_t capped = 0;
            for (const auto& s : out.windows) {
                inside += s.molecules;
                if (s.drawn < s.molecules) ++capped;
            }
            spdlog::info("Report insets: {} rows drawn for {} molecules in {} window(s){}, one in "
                         "{:.2f} of the map sample ({:.1f} s).",
                         format_count(static_cast<std::int64_t>(rows)), format_count(inside),
                         windows.size(),
                         capped > 0 ? " (" + std::to_string(capped) + " window(s) at the row cap)"
                                    : std::string(),
                         weight, inset_seconds);
        };
    }
    ri.cell_stats = &cell_stats;
    ri.cell_stat_names = &cell_names;
    if (!combined_trace.empty()) ri.n_components_trace = &combined_trace;
    if (has_stability) ri.stability = &stability;
    if (has_clustering) ri.clustering = &clustering;
    if (has_manifold) ri.ncv_report = &ncv_report;
    // The fast colours have no molecule UMAP: the NCV manifold section points
    // to --ncv-method full, as in a monolith report.
    ri.ncv_fast = !inputs.fits.empty() && inputs.fits.front().params.ncv &&
                  inputs.fits.front().params.ncv->fast;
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
    ri.polygon_style = inputs.polygon_style;
    ri.extra_sections_html = split_section_html(meta, inputs, total_core, sample_rows, weight);

    const ReportOutputs reports = generate_reports(ri, /*with_segmentation_report=*/true);
    out.html = reports.html;
    out.seconds = std::chrono::duration<double>(clock::now() - t0).count();
    return out;
}

}  // namespace baysor
