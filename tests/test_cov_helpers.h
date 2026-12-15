// Shared test helpers. Everything except the CLI subprocess runner at the
// bottom (POSIX only, needs BAYSOR_CLI_PATH) is portable.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <gtest/gtest.h>

#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>

#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/processing/distributions/categorical_smoothed.h"
#include "baysor/processing/models/assignment_vote_table.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/utils/general.h"
#include "baysor/reporting/report_image.h"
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
    p.base_count = 0.0f;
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

/// Value of "key = value" in a TOML dump ("" when absent).
inline std::string toml_value(const std::string& toml, const std::string& key) {
    const std::string prefix = key + " = ";
    size_t pos = toml.find(prefix);
    if (pos == std::string::npos) return "";
    pos += prefix.size();
    return toml.substr(pos, toml.find('\n', pos) - pos);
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
        if (name == "run_info.json") {
            text = std::regex_replace(text, std::regex("\"command\": \"[^\"]*\""),
                                      "\"command\": \"X\"");
            text = std::regex_replace(text, std::regex("\"threads\": [0-9]+"), "\"threads\": X");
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
/// iteration 11 and iterations 1..10 can be checkpointed; TSV counts, because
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

inline std::string write_text(const TempDir& tmp, const std::string& name,
                              const std::string& content) {
    return tmp.write(name, content);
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
        f << setup << "\n"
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

}  // namespace baysor_test
