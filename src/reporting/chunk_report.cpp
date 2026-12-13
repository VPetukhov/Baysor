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

// One magic and one version per file format: a file of one kind must not pass
// the check of another.
constexpr char kSummaryMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'R', 'E', 'P', '\0', '\0', '\0'};
constexpr std::int32_t kSummaryVersion = 2;
constexpr char kConvMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'C', 'O', 'N', 'V', '\0', '\0'};
constexpr std::int32_t kConvVersion = 1;
constexpr char kOutlineMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'O', 'U', 'T', 'L', '\0', '\0'};
constexpr std::int32_t kOutlineVersion = 1;
constexpr char kNcvSumsMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'N', 'C', 'S', '\0', '\0', '\0'};
constexpr std::int32_t kNcvSumsVersion = 1;

/// The magic and version of one format.
struct FileKind {
    const char* magic;
    std::int32_t version;
};
constexpr FileKind kSummaryFile{kSummaryMagic, kSummaryVersion};
constexpr FileKind kConvFile{kConvMagic, kConvVersion};
constexpr FileKind kOutlineFile{kOutlineMagic, kOutlineVersion};
constexpr FileKind kNcvSumsFile{kNcvSumsMagic, kNcvSumsVersion};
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

void write_header(std::ofstream& out, const FileKind& kind) {
    out.write(kind.magic, 12);
    put<std::int32_t>(out, kind.version);
}

void check_header(std::ifstream& in, const FileKind& kind, const std::string& path,
                  const char* what) {
    char magic[12] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kind.magic, sizeof(magic)) != 0) {
        throw std::runtime_error("chunk report: '" + path + "' is not " + what);
    }
    if (get<std::int32_t>(in) != kind.version) {
        throw std::runtime_error("chunk report: '" + path + "' has another format version");
    }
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
    write_header(out, kSummaryFile);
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
    write_header(out, kNcvSumsFile);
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
    check_header(in, kNcvSumsFile, path, "an NCV gene-sum file");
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
    write_header(out, kOutlineFile);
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
    check_header(in, kOutlineFile, path, "an outline file");
    *n_polygons = get<std::int32_t>(in);
    if (*n_polygons < 0 || *n_polygons > (1 << 26)) {
        throw std::runtime_error("chunk report: an outline file is invalid");
    }
    return in;
}

}  // namespace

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

ChunkReportSummary read_chunk_report_summary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("chunk report: cannot read '" + path + "'");
    check_header(in, kSummaryFile, path, "a report summary");
    ChunkReportSummary s;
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
    s.trace = read_trace(in);
    s.has_trace = (s.flags & kHasTrace) != 0;
    return s;
}

void write_chunk_convergence(const std::string& path, const ChunkReportTrace& trace) {
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("chunk report: cannot write '" + tmp + "'");
    write_header(out, kConvFile);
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
    try {
        check_header(in, kConvFile, path, "a convergence file");
    } catch (const std::exception&) {
        return false;
    }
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
    s.flags |= (s.has_trace ? kHasTrace : 0);
    write_summary(chunk_report_summary_path(dir, chunk.id), s);
}

// ============================================================================
// The report builder
// ============================================================================

namespace {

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
    rows.push_back({"Parameters", "shared by the chunks of each piece (one noise model, graph "
                                  "thresholds, MRF profiles and NCV model per piece)"});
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
            summaries.push_back(read_chunk_report_summary(path));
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

    // Cells: every piece's exact finalisation records (`final-<id>.cells`),
    // streamed into the one matrix the report draws from. Only the columns'
    // names are collected first; then each piece's rows go straight into it
    // (column-major, so each column is written once), never into a vector per
    // cell.
    std::vector<std::string> cell_names;
    std::unordered_map<std::string, int> col_at;
    std::vector<CellStatsColumns> piece_columns;
    std::int64_t total_cells = 0;
    for (const auto& c : inputs.components) {
        if (!offsets.empty() && offsets.find(c.component) == offsets.end()) continue;
        const CellStatsColumns columns =
            chunk_cell_stats_columns(inputs.scratch_dir, c.component);
        for (const auto& name : columns.names()) {
            if (col_at.emplace(name, static_cast<int>(cell_names.size())).second) {
                cell_names.push_back(name);
            }
        }
        piece_columns.push_back(columns);
        total_cells += stitched_cell_count(inputs.scratch_dir, c.component);
    }
    Eigen::MatrixXd cell_stats(static_cast<Eigen::Index>(total_cells),
                               static_cast<Eigen::Index>(cell_names.size()));
    cell_stats.fill(std::numeric_limits<double>::quiet_NaN());
    {
        std::int64_t row = 0;
        std::size_t piece_at = 0;
        for (const auto& c : inputs.components) {
            if (!offsets.empty() && offsets.find(c.component) == offsets.end()) continue;
            const CellStatsColumns& columns = piece_columns[piece_at++];
            std::vector<int> at;
            for (const auto& name : columns.names()) at.push_back(col_at[name]);
            for_each_final_cell(inputs.scratch_dir, c.component, [&](const ChunkFinalCell& cell) {
                const std::vector<double> values = cell_stats_values(cell.row, columns);
                for (std::size_t k = 0; k < values.size(); ++k) {
                    cell_stats(static_cast<Eigen::Index>(row), at[k]) = values[k];
                }
                ++row;
            });
        }
        if (row != total_cells) {
            throw std::runtime_error("chunk report: the cell fragments hold " +
                                     std::to_string(row) + " cells where the stitch numbered " +
                                     std::to_string(total_cells));
        }
    }

    // QC: the pieces' exact summaries (the finalisation computed them from
    // every cell, sampled or not).
    QcFlagSummary qc;
    for (const auto& c : inputs.components) {
        qc.n_cells += c.qc.n_cells;
        qc.n_flagged_cells += c.qc.n_flagged_cells;
        for (const auto& [flag, count] : c.qc.per_flag) qc.per_flag[flag] += count;
    }

    // Outlines: from the per-chunk sidecars, filtered to the windows the
    // report draws (see `polygon_loader`).
    std::function<void(const std::vector<BBox>&, PolygonCollection&)> ri_loader =
        [&](const std::vector<BBox>& windows, PolygonCollection& out) {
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

    // A report with every molecule (a one-chunk piece, or a cut piece that
    // sampled nothing) is the monolith's report: load all outlines, so the
    // whole-tissue outline layers match the monolith's bytes. A cut piece with
    // a sample streams only its inset windows (the step-5 memory bound).
    PolygonCollection all_outlines;
    if (weight == 1.0) {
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
    else ri.polygon_loader = std::move(ri_loader);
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
