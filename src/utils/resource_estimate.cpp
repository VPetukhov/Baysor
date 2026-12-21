#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/general.h"
#include "baysor/utils/strings.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace baysor {

namespace {

/// Read a whole file, trimming whitespace. Returns false if it cannot be read.
bool read_small_file(const std::string& path, std::string& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' '))
        out.pop_back();
    return true;
}

} // namespace

// ============================================================================
// Memory budget
// ============================================================================

double parse_meminfo_mem_available(const std::string& text) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("MemAvailable:", 0) != 0) continue;
        std::istringstream ls(line.substr(std::string("MemAvailable:").size()));
        double kb = 0;
        std::string unit;
        if (!(ls >> kb)) return -1;
        ls >> unit;
        if (!unit.empty() && unit != "kB") return -1;
        return kb * 1024.0;
    }
    return -1;
}

double parse_cgroup_bytes(const std::string& text, double invalid) {
    const std::string s = strip(text);
    if (s == "max") return -1;
    try {
        size_t used = 0;
        const double v = std::stod(s, &used);
        if (used != s.size() || v < 0) return invalid;
        return v;
    } catch (...) {
        return invalid;
    }
}

MemoryBudget query_memory_budget(const std::string& meminfo_path,
                                 const std::string& cgroup_max_path,
                                 const std::string& cgroup_current_path) {
    MemoryBudget budget;
    std::string text;
    if (read_small_file(meminfo_path, text)) {
        budget.mem_available_bytes = parse_meminfo_mem_available(text);
    }
    if (read_small_file(cgroup_max_path, text)) {
        budget.cgroup_limit_bytes = parse_cgroup_bytes(text, -2);
    }
    if (read_small_file(cgroup_current_path, text)) {
        budget.cgroup_used_bytes = parse_cgroup_bytes(text, -1);
    }

    double available = budget.mem_available_bytes;
    if (budget.cgroup_limit_bytes > 0) {
        double headroom = budget.cgroup_limit_bytes;
        if (budget.cgroup_used_bytes >= 0) headroom -= budget.cgroup_used_bytes;
        available = (available >= 0) ? std::min(available, headroom) : headroom;
    }
    if (available >= 0) {
        budget.known = true;
        budget.available_bytes = std::max(available, 0.0);
    }
    return budget;
}

MemoryBudget query_memory_budget() {
    // The process's own cgroup v2, not the mount root: in a systemd user
    // scope (or a container with nested cgroups) the limit lives below
    // /sys/fs/cgroup, and reading the root would miss it.
    std::string max_path = "/sys/fs/cgroup/memory.max";
    std::string current_path = "/sys/fs/cgroup/memory.current";
    std::ifstream cgroup_file("/proc/self/cgroup");
    std::string line;
    while (std::getline(cgroup_file, line)) {
        if (line.rfind("0::", 0) != 0) continue;
        std::string relative = line.substr(3);
        if (relative.empty() || relative == "/") break;
        const std::string base = "/sys/fs/cgroup" + relative;
        std::ifstream probe(base + "/memory.max");
        if (probe) {
            max_path = base + "/memory.max";
            current_path = base + "/memory.current";
        }
        break;
    }
    return query_memory_budget("/proc/meminfo", max_path, current_path);
}

// ============================================================================
// Formatting
// ============================================================================

std::int64_t loom_dense_bytes(std::int64_t n_genes, std::int64_t n_cells,
                              bool expected_counts) {
    const std::int64_t genes = std::max<std::int64_t>(n_genes, 0);
    const std::int64_t cells = std::max<std::int64_t>(n_cells, 0);
    const std::int64_t layers = expected_counts ? 2 : 1;
    return genes * cells * 4 * layers;
}

std::string format_loom_dry_run(std::int64_t n_genes, std::int64_t n_cells,
                                bool expected_counts) {
    constexpr double kLoomWarningBytes = 50.0 * 1024.0 * 1024.0 * 1024.0;
    const std::int64_t dense = loom_dense_bytes(n_genes, n_cells, expected_counts);
    const int layers = expected_counts ? 2 : 1;
    std::ostringstream out;
    out << "Loom output          " << format_bytes(static_cast<double>(dense))
        << " predicted dense float32 (" << format_count(std::max<std::int64_t>(n_cells, 0))
        << " predicted cells x " << format_count(std::max<std::int64_t>(n_genes, 0))
        << " genes x " << layers << (layers == 1 ? " layer" : " layers") << ")";
    if (static_cast<double>(dense) > kLoomWarningBytes) {
        out << ".\n";
        out << "Warning: the predicted dense Loom output is above 50 GiB (float32, matrix"
            << (expected_counts ? " + expected" : "") << "); the dense layout deflates both"
            << " layers. Use --output-style parquet for the sparse 10x HDF5 matrix instead.\n";
    } else {
        out << ".\n";
    }
    return out.str();
}

std::string format_chunk_verdict(double peak_bytes, double limit_bytes,
                                 const MemoryBudget& budget) {
    const std::string label = "Chunk verdict        ";
    std::ostringstream os;
    if (limit_bytes > 0 && peak_bytes > limit_bytes &&
        (!budget.known || limit_bytes <= budget.available_bytes)) {
        os << label << "does not fit the memory limit: the predicted peak "
           << format_bytes(peak_bytes) << " is above --memory-limit "
           << format_bytes(limit_bytes) << ".\n";
        return os.str();
    }
    if (!budget.known) return "";
    if (peak_bytes > budget.available_bytes) {
        os << label << "does not fit: the run is predicted to peak at "
           << format_bytes(peak_bytes) << ", above the available memory ("
           << format_bytes(budget.available_bytes) << ").\n"
           << "                     Lower --memory-limit (smaller chunks) or skip the NCV colours "
              "(--ncv-method no).\n";
    } else if (peak_bytes > 0.9 * budget.available_bytes) {
        os << label << "tight: the predicted peak uses more than 90 % of "
              "the available memory.\n";
    } else {
        os << label << "fits: the run is predicted to peak at "
           << format_bytes(peak_bytes) << ", within the available memory ("
           << format_bytes(budget.available_bytes) << ").\n";
    }
    return os.str();
}

std::int64_t process_high_water_rss_bytes() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmHWM:", 0) != 0) continue;
        std::istringstream values(line.substr(6));
        std::int64_t kb = 0;
        values >> kb;
        if (!values.fail() && kb > 0) return kb * 1024;
    }
    return 0;
}

namespace {
/// The largest RSS the process reached, across every VmHWM reset of the stage
/// trace: VmHWM alone forgets the peaks a reset cleared.
std::int64_t g_true_peak_rss_bytes = 0;
}  // namespace

std::int64_t process_peak_rss_bytes() {
    const std::int64_t current = process_high_water_rss_bytes();
    g_true_peak_rss_bytes = std::max(g_true_peak_rss_bytes, current);
    return g_true_peak_rss_bytes;
}

bool reset_process_high_water_rss() {
    process_peak_rss_bytes();  // remember the peak the reset is about to clear
    std::ofstream clear("/proc/self/clear_refs");
    if (!clear) return false;
    clear << "5";
    return static_cast<bool>(clear);
}

bool MemoryStage::enabled() {
    static const bool on = env_flag("BAYSOR_CHUNK_MEM_TRACE");
    return on;
}

MemoryStage::MemoryStage(std::string name, int section, int chunk, std::int64_t rows)
    : name_(std::move(name)), section_(section), chunk_(chunk), rows_(rows) {
    if (!enabled()) return;
    open_ = true;
    // The peak since the previous stage ended (or since the start): the gaps
    // between stages are part of the run's peak too, and the reset keeps it.
    gap_peak_ = process_peak_rss_bytes();
    reset_process_high_water_rss();
    start_rss_ = process_high_water_rss_bytes();
}

MemoryStage::~MemoryStage() { end(); }

void MemoryStage::end() {
    if (!open_) return;
    open_ = false;
    // The stage's own peak: VmHWM since this stage's reset. The run's true peak
    // is kept separately (process_peak_rss_bytes) and must not be reported as
    // the stage's.
    const std::int64_t peak = process_high_water_rss_bytes();
    process_peak_rss_bytes();  // fold it into the run's peak
    spdlog::info("Memory stage '{}' (section {}, chunk {}, {} rows): peak RSS {} B ({}), "
                 "start RSS {} B, peak before the stage {} B.", name_, section_, chunk_, rows_, peak,
                 format_bytes(static_cast<double>(peak)), start_rss_, gap_peak_);
}

} // namespace baysor
