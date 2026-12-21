// Shared test helpers. The whole suite is POSIX-only: it runs on Linux
// (the CLI subprocess runner at the bottom needs BAYSOR_CLI_PATH).
#pragma once

#include <algorithm>
#include <csignal>
#include <cstdlib>
#include <functional>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <system_error>
#include <utility>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>

#include <gtest/gtest.h>

#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>

#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/distributions/mv_normal.h"
#include "baysor/processing/models/bmm_data.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/utils/stats.h"
#include "baysor/processing/distributions/categorical_smoothed.h"
#include "baysor/processing/models/assignment_vote_table.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/utils/general.h"
#include "baysor/reporting/report_image.h"
#include "baysor/reporting/output.h"
#include "baysor/utils/thread_pool.h"

#include <sys/wait.h>

/// Expects `statement` to throw `exception` whose what() contains `substr`.
#define EXPECT_THROW_MSG(statement, exception, substr)                            \
    EXPECT_THROW(                                                                 \
        try { statement; } catch (const exception& e_) {                          \
            EXPECT_NE(std::string(e_.what()).find(substr), std::string::npos)     \
                << "message: " << e_.what();                                      \
            throw;                                                                \
        },                                                                        \
        exception)

namespace baysor_test {

/// Explicit per-gene counts of `p` from a dense vector (one value per gene of
/// the panel; values below 1e-10 are left out).
inline void set_dense_counts(baysor::CategoricalSmoothed& p, const std::vector<float>& dense) {
    p.gene_ids.clear();
    p.counts.clear();
    p.sum_counts = 0.0;
    for (int g = 0; g < static_cast<int>(dense.size()); ++g) {
        if (dense[g] < 1e-10f) continue;
        p.gene_ids.push_back(g);
        p.counts.push_back(dense[g]);
        p.sum_counts += static_cast<double>(dense[g]);
    }
    p.n_genes = static_cast<int>(p.gene_ids.size());
}

/// Appends `row` (one value per molecule) to the vote table `t`.
inline void push_row(baysor::AssignmentVoteTable& t, const std::vector<int>& row) {
    const std::int64_t n = static_cast<std::int64_t>(row.size());
    t.begin_push(n, baysor::AssignmentVoteTable::kMaxEntries);
    baysor::parallel_region([&](baysor::ParallelRegion& region) {
        t.push_rows(region, n, [&row](std::int64_t i) { return row[static_cast<std::size_t>(i)]; });
    });
    t.end_push();
}

/// A vote table of `rows`, oldest first.
inline baysor::AssignmentVoteTable vote_table(const std::vector<std::vector<int>>& rows) {
    baysor::AssignmentVoteTable t;
    for (const auto& row : rows) push_row(t, row);
    return t;
}

/// The counts of every gene of the panel.
inline std::vector<float> dense_counts(const baysor::CategoricalSmoothed& p) {
    std::vector<float> dense(static_cast<std::size_t>(p.size()));
    for (int g = 0; g < p.size(); ++g) dense[static_cast<std::size_t>(g)] = p.count_for_gene(g);
    return dense;
}

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Graphs
// ---------------------------------------------------------------------------

/// The graph the production code passes, built from the rows of `adj`: the
/// compact form of the same undirected edges (src < dst, sorted), which is
/// what `MoleculeGraph::to_adj_list()` reads back. Test graphs are small, so
/// the extraction does not matter.
template<class IdxT>
baysor::MoleculeGraph as_graph(const baysor::AdjList<IdxT>& adj) {
    struct Edge {
        std::int64_t src, dst;
        double w;
    };
    std::vector<Edge> edges;
    const std::int64_t n = adj.n_molecules();
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t k = adj.indptr[static_cast<std::size_t>(i)];
             k < adj.indptr[static_cast<std::size_t>(i) + 1]; ++k) {
            const std::int64_t j = adj.indices[static_cast<std::size_t>(k)];
            if (i < j) edges.push_back({i, j, adj.weights[static_cast<std::size_t>(k)]});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
        return a.src < b.src || (a.src == b.src && a.dst < b.dst);
    });
    std::vector<std::int64_t> src(edges.size()), dst(edges.size());
    std::vector<double> w(edges.size());
    for (std::size_t e = 0; e < edges.size(); ++e) {
        src[e] = edges[e].src;
        dst[e] = edges[e].dst;
        w[e] = edges[e].w;
    }
    auto weight_of = [&w](std::int64_t e) { return w[static_cast<std::size_t>(e)]; };
    return baysor::MoleculeGraph::from_sorted_edges(
        src.empty() ? nullptr : src.data(), dst.empty() ? nullptr : dst.data(),
        weight_of, static_cast<std::int64_t>(src.size()), n);
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

/// Create a fresh, uniquely named directory under the system temp directory.
inline fs::path make_unique_dir(const std::string& tag) {
    std::random_device rd;
    for (;;) {
        const fs::path dir = fs::temp_directory_path() /
            ("baysor_" + tag + "_" + std::to_string(rd()) + std::to_string(rd()));
        if (fs::create_directories(dir)) return dir;
    }
}

/// Whole file as a string ("" when unreadable).
inline std::string read_text_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/// Values of column `name` of a simple (unquoted) CSV file.
inline std::vector<std::string> csv_column(const fs::path& p, const std::string& name) {
    auto split = [](const std::string& line) {
        std::vector<std::string> fields;
        std::stringstream ss(line);
        for (std::string field; std::getline(ss, field, ',');) fields.push_back(field);
        return fields;
    };
    std::ifstream f(p);
    std::string line;
    std::getline(f, line);
    const auto header = split(line);
    const size_t col = std::find(header.begin(), header.end(), name) - header.begin();
    if (col == header.size()) throw std::runtime_error("no column '" + name + "' in " + p.string());
    std::vector<std::string> values;
    while (std::getline(f, line)) {
        const auto fields = split(line);
        values.push_back(col < fields.size() ? fields[col] : "");
    }
    return values;
}

/// One molecule table written through the production row writer: the test
/// helper for the in-memory tables of the monolith (the columns follow the
/// same optional-column rules as the writer).
inline void write_molecule_table(const baysor::MoleculeData& data,
                                 const std::vector<int>& assignment,
                                 const std::vector<std::string>& gene_names,
                                 baysor::OutputStyle style, const std::string& path,
                                 const std::vector<std::uint32_t>* ncv_color = nullptr,
                                 const std::vector<double>* assignment_confidence = nullptr,
                                 const std::vector<int>* cluster = nullptr) {
    const std::size_t n = static_cast<std::size_t>(data.n_molecules());
    baysor::MoleculeTableColumns c;
    c.transcript_id = data.source_transcript_id.size() == n;
    c.z = data.is_3d();
    c.confidence = !data.confidence.empty();
    c.cluster = cluster && !cluster->empty();
    c.ncv_color = ncv_color && !ncv_color->empty();
    c.assignment_confidence = assignment_confidence && !assignment_confidence->empty();
    c.prior = !data.prior_segmentation.empty() && data.prior_segmentation.size() == n;
    baysor::MoleculeTableWriter writer(path, style, gene_names, c);
    baysor::MoleculeTableRow row;
    for (std::size_t i = 0; i < n; ++i) {
        if (c.transcript_id) row.transcript_id = data.source_transcript_id[i];
        row.cell = assignment[i];
        row.gene = data.gene[i];
        row.x = data.x[i];
        row.y = data.y[i];
        if (c.z) row.z = data.z[i];
        if (c.confidence) row.confidence = data.confidence[i];
        if (c.cluster) row.cluster = (*cluster)[i];
        if (c.ncv_color) row.ncv_color = (*ncv_color)[i];
        if (c.assignment_confidence) row.assignment_confidence = (*assignment_confidence)[i];
        if (c.prior) row.prior = data.prior_segmentation[i];
        writer.add(row);
    }
    writer.finish();
}

/// The rows of a dense Eigen cell-stats matrix, named by cell id.
class MatrixCellStatsRows : public baysor::CellStatsRowSource {
public:
    MatrixCellStatsRows(const Eigen::MatrixXd& stats, const std::vector<std::string>& names,
                        const std::vector<std::string>* qc_flags = nullptr)
        : stats_(stats), names_(names), qc_flags_(qc_flags) {}
    bool next(std::vector<baysor::CellStatsTableRow>* rows, std::size_t max_rows) override {
        rows->clear();
        while (row_ < stats_.rows() && rows->size() < max_rows) {
            baysor::CellStatsTableRow row;
            const std::size_t r = static_cast<std::size_t>(row_);
            row.name = r < names_.size() ? names_[r] : baysor::cell_name(row_ + 1);
            row.values.resize(static_cast<std::size_t>(stats_.cols()));
            for (Eigen::Index c = 0; c < stats_.cols(); ++c) {
                row.values[static_cast<std::size_t>(c)] = stats_(row_, c);
            }
            if (qc_flags_ != nullptr && r < qc_flags_->size()) row.qc_flags = (*qc_flags_)[r];
            rows->push_back(std::move(row));
            ++row_;
        }
        return !rows->empty();
    }

private:
    const Eigen::MatrixXd& stats_;
    const std::vector<std::string>& names_;
    const std::vector<std::string>* qc_flags_ = nullptr;
    Eigen::Index row_ = 0;
};

/// The rows of a row-major Eigen sparse matrix for the count-matrix writers.
template<class Matrix>
class MatrixCountRows : public baysor::CountMatrixRowSource {
public:
    explicit MatrixCountRows(const Matrix& matrix) : matrix_(matrix) {}
    bool next() override {
        if (at_ >= matrix_.rows()) return false;
        row_.cell = static_cast<std::int32_t>(at_ + 1);
        row_.genes.clear();
        row_.values.clear();
        for (typename Matrix::InnerIterator it(matrix_, at_); it; ++it) {
            row_.genes.push_back(static_cast<std::int32_t>(it.col()));
            row_.values.push_back(it.value());
        }
        ++at_;
        return true;
    }
    const baysor::CountMatrixRow& row() const override { return row_; }

private:
    const Matrix& matrix_;
    Eigen::Index at_ = 0;
    baysor::CountMatrixRow row_;
};

/// Value of a line-start "key = value" in a TOML dump ("" when absent; a
/// line-start match never finds the key inside a longer one).
inline std::string toml_value(const std::string& toml, const std::string& key) {
    std::istringstream in(toml);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(key + " = ", 0) == 0) return line.substr(key.size() + 3);
    }
    return "";
}

/// The lines of `text`, without line ends.
inline std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

/// Two double matrices are bitwise equal (NaN-safe).
inline void expect_probs_bitwise(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    EXPECT_EQ(std::memcmp(a.data(), b.data(),
                          static_cast<std::size_t>(a.size()) * sizeof(double)), 0);
}

/// `colors` holds `expected_n` packed 0xRRGGBB colours whose hex_color() is
/// "#rrggbb".
inline void expect_valid_hex_colors(const std::vector<std::uint32_t>& colors, std::size_t expected_n) {
    ASSERT_EQ(colors.size(), expected_n);
    for (const std::uint32_t c : colors) {
        const std::string hex = baysor::hex_color(c);
        ASSERT_EQ(hex.size(), 7u) << "bad colour: " << hex;
        EXPECT_EQ(hex[0], '#') << "bad colour: " << hex;
    }
}

/// `colors` holds `expected_n` strings of the form "#rrggbb".
inline void expect_valid_hex_colors(const std::vector<std::string>& colors, std::size_t expected_n) {
    ASSERT_EQ(colors.size(), expected_n);
    for (const auto& c : colors) {
        ASSERT_EQ(c.size(), 7u) << "bad colour: " << c;
        EXPECT_EQ(c[0], '#') << "bad colour: " << c;
    }
}

/// One (cell id, polygon) entry of a collection.
inline baysor::CellPolygon cell_polygon(std::int64_t cell, Eigen::MatrixXd polygon) {
    baysor::CellPolygon entry;
    entry.cell = cell;
    entry.polygon = std::move(polygon);
    return entry;
}

/// The polygon of `cell` in a collection, or null when absent.
inline const baysor::CellPolygon* find_cell_polygon(const baysor::PolygonCollection& polygons,
                                                    std::int64_t cell) {
    for (const auto& entry : polygons) {
        if (entry.cell == cell) return &entry;
    }
    return nullptr;
}

/// A one-cell collection with the unit triangle of cell `cell`.
inline baysor::PolygonCollection triangle_polygon(std::int64_t cell = 1) {
    Eigen::MatrixXd tri(2, 3);
    tri << 0.0, 1.0, 0.0,
           0.0, 0.0, 1.0;
    baysor::PolygonCollection coll;
    coll.push_back(cell_polygon(cell, tri));
    return coll;
}

/// Names of the output files of a run directory (logs skipped).
inline std::vector<std::string> output_files(const fs::path& dir) {
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.is_regular_file() && e.path().extension() != ".log") {
            names.push_back(e.path().filename().string());
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

/// The output files of two runs have the same names and the same content
/// after the masks of the parts that legitimately differ: the CLI comment and
/// the ``threads`` line of the parameter dump, the Command row of the HTML
/// reports, and the command and thread count of run_info.json. ``extra``
/// masks are applied to every text file (e.g. the ``iters`` line of two
/// ``--iters`` runs).
inline void expect_same_outputs(
    const fs::path& a, const fs::path& b,
    const std::vector<std::pair<std::regex, std::string>>& extra = {}) {
    const auto names = output_files(a);
    EXPECT_EQ(names, output_files(b));
    EXPECT_FALSE(names.empty());
    auto masked = [&extra](std::string text, const std::string& name) {
        text = std::regex_replace(text, std::regex("^# CLI params:[^\n]*"), "# CLI");
        text = std::regex_replace(text, std::regex("\nthreads = [0-9]+"), "\nthreads = X");
        text = std::regex_replace(text, std::regex("<tr><td>Command</td><td><code>[^<]*</code>"),
                                  "<tr><td>Command</td><td><code>X</code>");
        // The report states the run's process peak, which is runtime-dependent.
        text = std::regex_replace(text, std::regex("[0-9.,]+ (?:KiB|MiB|GiB) \\(the whole process"),
                                  "<RSS> (the whole process");
        if (name == "run_info.json") {
            text = std::regex_replace(text, std::regex("\"command\": \"[^\"]*\""),
                                      "\"command\": \"X\"");
            text = std::regex_replace(text, std::regex("\"threads\": [0-9]+"), "\"threads\": X");
            text = std::regex_replace(text, std::regex("\"peak_rss_bytes\": [0-9]+"),
                                      "\"peak_rss_bytes\": <RSS>");
        }
        for (const auto& [pattern, replacement] : extra) {
            text = std::regex_replace(text, pattern, replacement);
        }
        return text;
    };
    for (const auto& name : names) {
        if (!fs::exists(b / name)) continue;
        EXPECT_EQ(masked(read_text_file(a / name), name), masked(read_text_file(b / name), name))
            << name << " differs between " << a << " and " << b;
    }
}

/// Per-test unique directory, removed on destruction (RAII).
class TempDir {
public:
    fs::path path;

    explicit TempDir(const std::string& tag = "test") : path(make_unique_dir(tag)) {}
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    /// Path of a file inside the directory, as a string.
    std::string file(const std::string& name) const { return (path / name).string(); }

    /// Write `content` to the file `name` inside the directory; returns its path.
    std::string write(const std::string& name, const std::string& content) const {
        std::ofstream(path / name) << content;
        return file(name);
    }

    /// Write a config file: `extra` appended to the text of `base` (if any),
    /// so a test can merge a key such as `[chunks] molecules` into an
    /// existing config. Returns its path.
    std::string config(const std::string& name, const std::string& extra,
                       const std::string& base = "") const {
        std::string text = base.empty() ? std::string() : read_text_file(base);
        if (!text.empty() && text.back() != '\n') text += "\n";
        text += extra;
        return write(name, text);
    }
};

/// `nx` x `ny` cells of `per_cell` molecules on a 12-unit grid, 5 genes with
/// cell-type-specific frequencies, uniform noise and prior labels in
/// `cell_id`; the first molecule is shifted by `shift_first_x` and optional
/// z values are added.
inline std::string write_cells_csv(const TempDir& tmp, const std::string& name, int nx, int ny,
                                   int per_cell = 40, bool with_z = false,
                                   double shift_first_x = 0.0) {
    std::mt19937 rng(7);
    std::normal_distribution<double> jitter(0.0, 1.6);
    std::uniform_real_distribution<double> unif_x(0.0, 12.0 * nx), unif_y(0.0, 12.0 * ny);
    std::uniform_int_distribution<int> any_gene(0, 4);
    const char* genes[] = {"A", "B", "C", "D", "E"};
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene,cell_id" << (with_z ? ",z" : "") << "\n";
    int i_global = 0;
    for (int c = 0; c < nx * ny; ++c) {
        const double cx = 6.0 + 12.0 * (c % nx), cy = 6.0 + 12.0 * (c / nx);
        for (int i = 0; i < per_cell; ++i) {
            const int g = (i % 3 == 0) ? any_gene(rng) : (c % 3) + (i % 2);
            const double x = cx + jitter(rng) + (i_global++ == 0 ? shift_first_x : 0.0);
            f << x << "," << cy + jitter(rng) << "," << genes[g] << ","
              << (i % 4 == 0 ? 0 : c + 1);
            if (with_z) f << "," << 1.5 * (i % 3);
            f << "\n";
        }
    }
    for (int i = 0; i < 4 * nx * ny; ++i) {
        f << unif_x(rng) << "," << unif_y(rng) << "," << genes[any_gene(rng)] << ",0";
        if (with_z) f << "," << 1.5 * (i % 3);
        f << "\n";
    }
    return (tmp.path / name).string();
}

/// Arguments of a resumable `baysor run` on a write_cells_csv() file: 60
/// iterations by default, so the fixed 50-iteration vote window starts at
/// iteration 11; TSV counts, because
/// Loom (HDF5) files differ in metadata bytes between two runs.
inline std::string resume_run_args(const std::string& csv, const fs::path& out,
                                   const std::string& extra = "", int threads = 2,
                                   int iters = 60, bool prior = true) {
    return "run '" + csv + "'" + (prior ? " :cell_id --prior-segmentation-confidence 0.5" : "") +
           " -m 10 -s 3 --n-clusters 2 --count-matrix-format tsv --iters " + std::to_string(iters) +
           " -t " + std::to_string(threads) + " -o '" + out.string() + "'" + extra;
}

/// Sets the thread-pool size for the guard's lifetime.
class PoolSizeGuard {
public:
    explicit PoolSizeGuard(int n) : old_(baysor::thread_pool_size()) { baysor::set_thread_pool_size(n); }
    ~PoolSizeGuard() { baysor::set_thread_pool_size(old_); }
    PoolSizeGuard(const PoolSizeGuard&) = delete;
    PoolSizeGuard& operator=(const PoolSizeGuard&) = delete;

private:
    int old_;
};

/// Sets (value) or unsets (nullptr) an environment variable for the guard's
/// lifetime and restores the previous state, set-but-empty included.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name)) old_ = old;
        apply(value);
    }
    ~ScopedEnv() { apply(old_ ? old_->c_str() : nullptr); }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    void apply(const char* value) const {
        if (value) ::setenv(name_, value, 1); else ::unsetenv(name_);
    }
    const char* name_;
    std::optional<std::string> old_;
};

// ---------------------------------------------------------------------------
// Global RNG isolation
// ---------------------------------------------------------------------------

/// Restores the project's default global RNG stream (reset_global_xoshiro_rng
/// with its default seed) on construction *and* destruction. Tests that
/// reseed or advance the global xoshiro hold one of these so their results do
/// not depend on which tests ran before them.
struct GlobalRngGuard {
    GlobalRngGuard() { baysor::reset_global_xoshiro_rng(); }
    ~GlobalRngGuard() { baysor::reset_global_xoshiro_rng(); }

    GlobalRngGuard(const GlobalRngGuard&) = delete;
    GlobalRngGuard& operator=(const GlobalRngGuard&) = delete;
};

// ---------------------------------------------------------------------------
// Log capture
// ---------------------------------------------------------------------------

/// spdlog sink that records every payload (level and metadata stripped) so
/// tests can assert on the exact text of warnings/infos.
class CapturingSink : public spdlog::sinks::base_sink<std::mutex> {
protected:
    void sink_it_(const spdlog::details::log_msg& msg) override {
        data_.append(msg.payload.data(), msg.payload.size());
        data_.push_back('\n');
    }
    void flush_() override {}

public:
    std::string data() const { return data_; }
    void clear() { data_.clear(); }

private:
    std::string data_;
};

/// Swaps the spdlog default logger for one that feeds `sink`, and restores
/// the original logger on destruction (even when expectations fail).
struct LoggerGuard {
    std::shared_ptr<spdlog::logger> original;

    explicit LoggerGuard(std::shared_ptr<spdlog::sinks::sink> sink)
        : original(spdlog::default_logger()) {
        sink->set_level(spdlog::level::trace);
        auto logger = std::make_shared<spdlog::logger>("cov-capture", std::move(sink));
        logger->set_level(spdlog::level::trace);
        spdlog::set_default_logger(logger);
    }
    ~LoggerGuard() { spdlog::set_default_logger(original); }

    LoggerGuard(const LoggerGuard&) = delete;
    LoggerGuard& operator=(const LoggerGuard&) = delete;
};

// ---------------------------------------------------------------------------
// CLI subprocess runner (POSIX only)
// ---------------------------------------------------------------------------

namespace cli {

using baysor_test::read_text_file;

/// Exit code plus captured stdout/stderr of a CLI subprocess run.
struct CliResult {
    int exit_code = -1;  // -1 = process did not exit normally (e.g. signal)
    std::string out;     // stdout
    std::string err;     // stderr

    /// stdout and stderr in one string, for messages that may go either way.
    std::string all() const { return out + err; }
};

/// A 20 x 12-cell checkerboard (7,200 molecules, seed 17): two cell types
/// on a jittered lattice with one gene variant, for the chunked colour and
/// cell-set CLI tests (TESTB3-2 moved it here from test_ncv_fast.cpp).
inline std::string write_checkerboard_field(const TempDir& tmp, const std::string& name) {
    std::mt19937 rng(17);
    std::normal_distribution<double> jitter(0.0, 3.0);
    std::string csv = "x,y,gene\n";
    for (int cj = 0; cj < 12; ++cj) {
        for (int ci = 0; ci < 20; ++ci) {
            for (int m = 0; m < 30; ++m) {
                const int g = (ci + cj) % 2 == 0 ? 1 : 3;
                csv += std::to_string(ci * 20.0 + 10.0 + jitter(rng)) + "," +
                       std::to_string(cj * 20.0 + 10.0 + jitter(rng)) + ",G" +
                       std::to_string(g + (m % 7 == 0 ? 1 : 0)) + "\n";
            }
        }
    }
    return tmp.write(name, csv);
}

/// Run the `baysor` binary (BAYSOR_CLI_PATH) with `args` in a POSIX shell,
/// `env` inserted before the binary (e.g. "OMP_NUM_THREADS=3" or
/// "-u OMP_NUM_THREADS JULIA_NUM_THREADS=4") and `setup` run in the shell
/// first (e.g. "ulimit -f 256"). Each call gets its own script and log files
/// in `tmp`, so several calls keep their outputs.
inline CliResult run_cli(const TempDir& tmp, const std::string& args,
                         const std::string& env = "",
                         const std::string& setup = "") {
    static int counter = 0;
    const std::string id = std::to_string(counter++);
    const fs::path script = tmp.path / ("cmd_" + id + ".sh");
    const fs::path out_p = tmp.path / ("cmd_" + id + ".out");
    const fs::path err_p = tmp.path / ("cmd_" + id + ".err");
    {
        std::ofstream f(script);
        f << "cd '" << tmp.path.string() << "' || exit 125\n"
          << setup << "\n"
          << "exec env " << env << " '" << BAYSOR_CLI_PATH << "' " << args << " > '"
          << out_p.string() << "' 2> '" << err_p.string() << "'\n";
    }
    const int status = std::system(("sh '" + script.string() + "'").c_str());

    CliResult r;
    if (status >= 0 && WIFEXITED(status)) {
        r.exit_code = WEXITSTATUS(status);
    }
    r.out = read_text_file(out_p);
    r.err = read_text_file(err_p);
    return r;
}

}  // namespace cli


/// The chain 0-1-...-(n-1); `weight` gives edge i its weight (TESTB3-7: the
/// five per-file copies).
inline baysor::AdjList<> chain_adj(
    int n, const std::function<double(int)>& weight = [](int) { return 1.0; }) {
    std::vector<int> src, dst;
    std::vector<double> wts;
    for (int i = 0; i + 1 < n; ++i) {
        src.push_back(i);
        dst.push_back(i + 1);
        wts.push_back(weight(i));
    }
    return baysor::AdjList<>::from_edge_list(src.data(), dst.data(), wts.data(),
                                             static_cast<int>(src.size()), n);
}

/// Run `fn` in a child process whose file-size limit is `limit` bytes
/// (SIGXFSZ ignored, so writes past the limit fail like on a full disk) and
/// return the child's exit status (125 = the limit could not be set, -1 = the
/// child did not exit normally).
inline int run_with_file_size_limit(rlim_t limit, const std::function<int()>& fn) {
    const pid_t pid = fork();
    if (pid == 0) {
        std::signal(SIGXFSZ, SIG_IGN);
        rlimit rl{limit, limit};
        if (setrlimit(RLIMIT_FSIZE, &rl) != 0) _exit(125);
        _exit(fn());
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

/// Three disconnected spatial groups with sizes 3, 3 and 2: the BMM fixture
/// the core tests share (TESTB3-7: the copies in test_cov_bmm.cpp and
/// test_main.cpp).
inline baysor::BmmData<2> make_disconnected_bmm_data() {
    using AdjList = baysor::AdjList<>;
    using baysor::BmmData;
    using baysor::CategoricalSmoothed;
    using baysor::Component;
    using baysor::MvNormal;
    using baysor::ShapePrior;

    BmmData<2> data;
    data.position_data.resize(2, 8);
    data.position_data <<
        0.0,  0.1,  0.2,   10.0, 10.1, 10.2,   20.0, 20.1,
        0.0,  0.0,  0.1,    0.0,  0.0,  0.1,    0.0,  0.0;
    data.composition_data = {0, 0, 0, 1, 1, 1, 0, 0};
    data.confidence.assign(8, 1.0);  // disable the noise class in the E-step

    const int edge_src[] = {0, 1, 3, 4, 6};
    const int edge_dst[] = {1, 2, 4, 5, 7};
    const double edge_wt[] = {1.0, 1.0, 1.0, 1.0, 1.0};
    data.adj_list = baysor_test::as_graph(AdjList::from_edge_list(edge_src, edge_dst, edge_wt, 5, 8));

    ShapePrior<2> prior;
    prior.std_values << 0.25, 0.25;
    prior.std_value_stds << 0.05, 0.05;
    prior.n_samples = 3;

    const Eigen::Matrix2d sigma = Eigen::Matrix2d::Identity() * 0.05;
    const Eigen::Vector2d centers[] = {
        (Eigen::Vector2d() << 0.1, 0.03).finished(),
        (Eigen::Vector2d() << 10.1, 0.03).finished(),
        (Eigen::Vector2d() << 20.05, 0.0).finished()
    };

    for (int ci = 0; ci < 3; ++ci) {
        MvNormal<2> pos_params(centers[ci], sigma);
        CategoricalSmoothed comp_params(2);
        data.components.emplace_back(pos_params, comp_params, prior, ci + 1);
    }

    data.assignment = {1, 1, 1, 2, 2, 2, 3, 3};
    data.noise_position_density = 1e-6;
    data.noise_density = 1e-6;
    data.prior_seg_confidence = 0.2;
    data.cluster_penalty_mult = 0.25;
    data.use_gene_smoothing = true;
    data.mrf_strength = 0.1;

    return data;
}

// Builds the molecule graph the way the old monolith wrapper did (the same
// adjacency_list + filter + from_edges steps the chunk line uses); tests of the
// shared kernels call this instead of the removed wrapper.
template<class IdxT = baysor::NarrowMoleculeIndex>
baysor::MoleculeGraph build_graph_for_test(
    const baysor::MoleculeData& data, bool filter = true,
    std::optional<baysor::AdjacencyResult<IdxT>> precomputed_edges = std::nullopt,
    const baysor::GraphParams* fixed_graph = nullptr,
    baysor::GraphParams* recorded_graph = nullptr) {
    if (!precomputed_edges.has_value()) {
        precomputed_edges = baysor::adjacency_list<IdxT>(data.position_matrix(), /*filter=*/false);
    }
    if (filter) {
        baysor::filter_long_edges(*precomputed_edges, /*n_mads=*/2.0, fixed_graph,
                                  precomputed_edges->normalization_factor, recorded_graph);
    }
    return baysor::build_molecule_graph_compact_from_edges<IdxT>(
        *precomputed_edges, data.n_molecules(), fixed_graph, recorded_graph);
}

/// Read a string / numeric column of a CSV or Parquet table by name.
inline std::vector<std::string> read_string_column(const std::string& path, const std::string& col_name) {
    return baysor::column_text(baysor::read_table_columns(path, {col_name}).front());
}
inline std::vector<double> read_double_column(const std::string& path, const std::string& col_name) {
    return baysor::column_numbers(baysor::read_table_columns(path, {col_name}).front(), col_name);
}

/// Filter segments with too few molecules. Zeros out labels for small segments.
inline void filter_segmentation_labels(std::vector<int>& labels, int min_molecules_per_segment) {
    if (min_molecules_per_segment <= 0) return;
    if (labels.empty()) return;
    int max_label = *std::max_element(labels.begin(), labels.end());
    if (max_label <= 0) return;
    std::vector<std::int64_t> counts(static_cast<std::size_t>(max_label), 0);
    for (int lab : labels) {
        if (lab > 0 && lab <= max_label) ++counts[static_cast<std::size_t>(lab - 1)];
    }
    for (int& lab : labels) {
        if (lab > 0 && counts[static_cast<std::size_t>(lab - 1)] < min_molecules_per_segment) lab = 0;
    }
}

/// Parse prior labels from a column's raw values: the distinct non-unassigned
/// texts in lexical order numbered 1..n, small segments zeroed when requested.
inline std::vector<int> encode_prior_labels(
    const std::vector<std::string>& raw_values,
    const std::string& unassigned_label = "0",
    int min_molecules_per_segment = 0,
    bool log = true) {
    std::set<std::string> unique_labels;
    for (const auto& v : raw_values) {
        if (!baysor::is_unassigned_prior_value(v, unassigned_label)) unique_labels.insert(v);
    }
    std::vector<std::string> sorted_labels(unique_labels.begin(), unique_labels.end());
    std::unordered_map<std::string, int> label_map;
    for (int i = 0; i < static_cast<int>(sorted_labels.size()); ++i) {
        label_map[sorted_labels[i]] = i + 1;
    }
    std::vector<int> result(raw_values.size(), 0);
    std::int64_t n_unassigned = 0;
    for (std::size_t i = 0; i < raw_values.size(); ++i) {
        if (baysor::is_unassigned_prior_value(raw_values[i], unassigned_label)) {
            ++n_unassigned;
            continue;
        }
        const auto it = label_map.find(raw_values[i]);
        if (it != label_map.end()) result[i] = it->second;
    }
    if (log && n_unassigned == 0) {
        spdlog::warn("No unassigned molecules found in the prior segmentation. Did you specify the "
                     "unassigned label correctly ('{}')?", unassigned_label);
    }
    if (log) {
        spdlog::info("Parsed {} prior segments ({} unassigned molecules)",
                     sorted_labels.size(), n_unassigned);
    }
    filter_segmentation_labels(result, min_molecules_per_segment);
    return result;
}

// ---- prior-segmentation helpers used by the tests of the shared labelers ----
// (The old monolith wrappers were removed in wave E; these use the shared
// streaming labelers, the label filter and scale_from_centres directly.)

// The run's centroid-scale rule (chunks.cpp): the labels with at least
// `min_molecules_per_cell` molecules, and the {-1, -1} sentinel when fewer
// than three of them qualify or nothing is assigned (TESTB3-1: the helper
// used to throw where the run sets the sentinel).
inline std::pair<double, double> direct_scale_from_assignment(
    const baysor::MoleculeData& data, const std::vector<int>& assignment,
    int min_molecules_per_cell) {
    int max_label = assignment.empty() ? 0 : *std::max_element(assignment.begin(), assignment.end());
    if (max_label <= 0) {
        return {-1.0, -1.0};
    }
    const int n_dims = data.n_dims();
    Eigen::MatrixXd sums = Eigen::MatrixXd::Zero(n_dims, max_label);
    std::vector<std::int64_t> counts(static_cast<std::size_t>(max_label), 0);
    for (std::size_t i = 0; i < assignment.size(); ++i) {
        const int label = assignment[i];
        if (label <= 0 || label > max_label) continue;
        const auto col = static_cast<Eigen::Index>(label - 1);
        sums(0, col) += data.x[i];
        sums(1, col) += data.y[i];
        if (n_dims == 3) sums(2, col) += data.z[i];
        ++counts[static_cast<std::size_t>(label - 1)];
    }
    std::vector<int> kept;
    for (int k = 0; k < max_label; ++k) {
        if (counts[static_cast<std::size_t>(k)] >= min_molecules_per_cell) kept.push_back(k);
    }
    if (kept.size() < 3) return {-1.0, -1.0};
    Eigen::MatrixXd centers(n_dims, static_cast<Eigen::Index>(kept.size()));
    for (std::size_t i = 0; i < kept.size(); ++i) {
        const auto count = static_cast<double>(counts[static_cast<std::size_t>(kept[i])]);
        centers.col(static_cast<Eigen::Index>(i)) =
            sums.col(static_cast<Eigen::Index>(kept[i])) / count;
    }
    return baysor::scale_from_centres(centers);
}

struct DirectImagePriorResult {
    std::vector<int> segment_per_molecule;
    std::vector<std::size_t> component_pixel_areas;
};

inline DirectImagePriorResult direct_load_prior_from_image(
    const std::string& image_path, const std::vector<double>& mol_x,
    const std::vector<double>& mol_y, int min_molecules_per_segment) {
    baysor::ImagePriorLabeler labeler(image_path);
    baysor::PriorImageWindow window;
    window.full_width = labeler.full_width();
    window.full_height = labeler.full_height();
    for (std::size_t i = 0; i < mol_x.size() && i < mol_y.size(); ++i) {
        std::uint32_t row = 0, col = 0;
        if (!baysor::image_window_pixel(mol_x[i], mol_y[i], window.full_width,
                                        window.full_height, &row, &col)) continue;
        if (!window.valid) {
            window.valid = true;
            window.row0 = window.row1 = row;
            window.col0 = window.col1 = col;
            continue;
        }
        window.row0 = std::min(window.row0, row);
        window.row1 = std::max(window.row1, row);
        window.col0 = std::min(window.col0, col);
        window.col1 = std::max(window.col1, col);
    }
    labeler.prepare(window, false);
    const std::int64_t n = static_cast<std::int64_t>(mol_x.size());
    std::vector<int> labels(static_cast<std::size_t>(n), 0);
    if (labeler.empty()) return {labels, {}};
    for (std::int64_t i = 0; i < n; ++i) {
        labels[static_cast<std::size_t>(i)] =
            labeler.label(mol_x[static_cast<std::size_t>(i)], mol_y[static_cast<std::size_t>(i)]);
    }
    std::unordered_map<int, std::int64_t> counts;
    for (int lab : labels) if (lab > 0) ++counts[lab];
    filter_segmentation_labels(labels, min_molecules_per_segment);
    std::vector<std::size_t> pixel_areas;
    if (labeler.multi_label()) {
        std::vector<int> labels_seen;
        for (const auto& [lab, count] : counts) {
            if (lab > 0 && count >= min_molecules_per_segment) labels_seen.push_back(lab);
        }
        std::sort(labels_seen.begin(), labels_seen.end());
        pixel_areas.reserve(labels_seen.size());
        for (int lab : labels_seen) pixel_areas.push_back(labeler.area(lab));
    } else {
        int max_label = 0;
        for (const auto& [lab, count] : counts) max_label = std::max(max_label, lab);
        pixel_areas.assign(static_cast<std::size_t>(max_label), 0);
        for (int lab = 1; lab <= max_label; ++lab) {
            const auto it = counts.find(lab);
            const bool kept = min_molecules_per_segment <= 0 ||
                              (it != counts.end() && it->second >= min_molecules_per_segment);
            if (kept) pixel_areas[static_cast<std::size_t>(lab - 1)] = labeler.area(lab);
        }
    }
    return {labels, pixel_areas};
}

// Load a prior through the run's rule (chunks.cpp:2985-3031): the labeler
// of the type (column labels come from the caller's table), then the scale
// the run estimates — image areas for an image prior, the centroid scale of
// the labels with enough molecules for a column or boundary prior, and the
// {-1, -1} sentinel where the run sets it (TESTB3-1: no throw, no centroid
// fallback for images, no None branch).
inline std::pair<double, double> direct_load_prior_segmentation(
    baysor::MoleculeData& data, const baysor::PriorInputOptions& prior_opts,
    int min_molecules_per_cell) {
    const auto seg_type = prior_opts.type;
    std::vector<std::size_t> pixel_areas;
    if (seg_type == baysor::PriorInputType::Boundary) {
        baysor::PriorBounds bounds;
        if (!data.x.empty()) {
            const auto x = std::minmax_element(data.x.begin(), data.x.end());
            const auto y = std::minmax_element(data.y.begin(), data.y.end());
            bounds.valid = true;
            bounds.min_x = *x.first; bounds.max_x = *x.second;
            bounds.min_y = *y.first; bounds.max_y = *y.second;
        }
        baysor::BoundaryPriorLabeler labeler(prior_opts.path, &bounds, false);
        data.prior_segmentation.resize(data.x.size());
        for (std::size_t i = 0; i < data.x.size(); ++i) {
            data.prior_segmentation[i] = labeler.label(data.x[i], data.y[i]);
        }
        filter_segmentation_labels(data.prior_segmentation,
                                           prior_opts.min_molecules_per_segment);
    } else if (seg_type == baysor::PriorInputType::Image) {
        auto result = direct_load_prior_from_image(
            prior_opts.path, data.x, data.y, prior_opts.min_molecules_per_segment);
        data.prior_segmentation = std::move(result.segment_per_molecule);
        pixel_areas = std::move(result.component_pixel_areas);
    }
    if (!prior_opts.estimate_scale_from_prior) return {-1.0, -1.0};
    if (seg_type == baysor::PriorInputType::Image) {
        try {
            return baysor::estimate_scale_from_image_areas(pixel_areas);
        } catch (const std::exception&) {
            return {-1.0, -1.0};  // the run warns and sets the sentinel
        }
    }
    // Column and boundary: the centroid scale, or the sentinel below three
    // qualifying labels (the run's rule, no throw).
    return direct_scale_from_assignment(data, data.prior_segmentation,
                                        min_molecules_per_cell);
}

}  // namespace baysor_test
