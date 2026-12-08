#include "baysor/utils/resource_estimate.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/utils/docs_links.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace baysor {

namespace {

constexpr double kMiB = 1048576.0;   // 2^20 bytes
constexpr double kGiB = 1073741824.0;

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

std::string trim(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string human(double value, const char* unit) {
    char buf[64];
    if (value >= 100.0) std::snprintf(buf, sizeof(buf), "%.0f %s", value, unit);
    else if (value >= 10.0) std::snprintf(buf, sizeof(buf), "%.1f %s", value, unit);
    else std::snprintf(buf, sizeof(buf), "%.2f %s", value, unit);
    return buf;
}

} // namespace

const ResourceModelConstants& resource_model_constants() {
    static const ResourceModelConstants constants;
    return constants;
}

// ============================================================================
// The model
// ============================================================================

double wide_per_molecule_bytes(int n_dims) {
    const ResourceModelConstants& c = resource_model_constants();
    return n_dims >= 3 ? c.rss_per_molecule_wide_3d_bytes : c.rss_per_molecule_wide_2d_bytes;
}

double expected_counts_bytes_per_molecule(const ResourceEstimateInputs& inputs) {
    if (!inputs.expected_counts) return 0.0;
    return resource_model_constants().rss_expected_counts_bytes_per_molecule;
}

ResourceEstimate estimate_for_run(std::int64_t n_molecules, int n_genes, int n_dims,
                                  int n_threads, const std::string& ncv_method, bool plot,
                                  const SegmentationOptions& seg_opts) {
    ResourceEstimateInputs inputs;
    inputs.n_molecules = n_molecules;
    inputs.n_genes = n_genes;
    inputs.n_dims = n_dims;
    inputs.threads = n_threads;
    inputs.ncv_colors = ncv_method != "no";
    inputs.ncv_full = ncv_method == "full";
    inputs.plot = plot;
    inputs.expected_counts = seg_opts.expected_counts;
    return estimate_resources(inputs);
}

ResourceEstimate estimate_resources(const ResourceEstimateInputs& inputs) {
    const ResourceModelConstants& c = resource_model_constants();
    ResourceEstimate e;
    e.inputs = inputs;

    const double n = static_cast<double>(std::max<std::int64_t>(inputs.n_molecules, 0));
    const double n_m = n / 1e6;                       // millions of molecules
    const double g = static_cast<double>(std::max(inputs.n_genes, 1));

    // --- Peak RSS ---------------------------------------------------------
    double rss = c.rss_base_bytes
               + n * (c.rss_per_molecule_bytes
                      + (inputs.n_dims >= 3 ? c.rss_per_molecule_z_bytes : 0.0)
                      + (use_wide_molecule_ids(inputs.n_molecules)
                             ? wide_per_molecule_bytes(inputs.n_dims) : 0.0));
    // Gene x gene matrices of the ICA initialisation: dense below the
    // threshold (three n_genes x n_genes doubles), sparse above it.
    if (inputs.n_genes > 0) {
        const double per_pair = (inputs.n_genes <= c.dense_ica_max_genes)
                                    ? c.dense_ica_bytes_per_gene_squared
                                    : c.sparse_ica_bytes_per_gene_squared;
        rss += per_pair * g * g;
        rss += c.gene_term_bytes_per_gene_squared * g * g;
    }
    if (inputs.ncv_colors && inputs.ncv_full) rss *= c.rss_ncv_color_factor;
    if (inputs.plot) rss *= c.rss_plot_factor;
    if (inputs.expected_counts) rss += n * expected_counts_bytes_per_molecule(inputs);
    e.peak_rss_bytes = rss;

    // --- CPU time ---------------------------------------------------------
    const int threads = std::max(inputs.threads, 1);
    const double panel = c.cpu_panel_minutes_per_million
                       * std::pow(g / 1000.0, c.cpu_panel_exponent);
    const double size = c.cpu_size_minutes_per_million * std::pow(n_m, c.cpu_size_exponent);
    double cpu = c.cpu_fixed_seconds + 60.0 * n_m * (panel + size);
    if (inputs.ncv_colors) {
        if (inputs.ncv_full) {
            cpu += c.cpu_ncv_fixed_seconds + c.cpu_ncv_seconds_per_million * n_m;
        } else {
            const double rotation_sample = std::min(n, c.cpu_ncv_fast_rotation_sample_molecules);
            const double fast_ncv = c.cpu_ncv_fast_seconds_per_million * n_m
                                  + c.cpu_ncv_fast_rotation_seconds * rotation_sample
                                        / c.cpu_ncv_fast_rotation_sample_molecules
                                  + c.cpu_ncv_fast_umap_seconds_per_thousand_genes
                                        * std::max(inputs.n_genes, 0) / 1000.0;
            cpu += fast_ncv;
        }
    }
    e.cpu_seconds = cpu;

    // --- Wall time --------------------------------------------------------
    // Serial share of the CPU time falls with the size of the run: small
    // crops are dominated by the (serial) NCV colour UMAP layout, large runs
    // are 90-95 % parallel.
    const double serial = std::min(0.95,
        c.wall_serial_floor
        + c.wall_serial_amplitude * std::exp(-n / c.wall_serial_scale_molecules));
    e.wall_seconds = cpu * (serial + (1.0 - serial) / static_cast<double>(threads));

    return e;
}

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

double parse_cgroup_memory_max(const std::string& text) {
    std::string s = trim(text);
    if (s.empty()) return -2;
    if (s == "max") return -1;
    try {
        size_t used = 0;
        double v = std::stod(s, &used);
        if (used != s.size() || v < 0) return -2;
        return v;
    } catch (...) {
        return -2;
    }
}

double parse_cgroup_memory_current(const std::string& text) {
    std::string s = trim(text);
    if (s.empty()) return -1;
    try {
        size_t used = 0;
        double v = std::stod(s, &used);
        if (used != s.size() || v < 0) return -1;
        return v;
    } catch (...) {
        return -1;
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
        budget.cgroup_limit_bytes = parse_cgroup_memory_max(text);
    }
    if (read_small_file(cgroup_current_path, text)) {
        budget.cgroup_used_bytes = parse_cgroup_memory_current(text);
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

std::string format_count(std::int64_t n) {
    const bool negative = n < 0;
    std::string digits = std::to_string(negative ? -n : n);
    std::string out;
    out.reserve(digits.size() + digits.size() / 3 + 1);
    for (std::size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out.push_back(',');
        out.push_back(digits[i]);
    }
    return negative ? "-" + out : out;
}

std::string format_bytes(double bytes) {
    if (bytes < 0) return "unknown";
    if (bytes < 1024.0) return human(bytes, "B");
    if (bytes < kMiB) return human(bytes / 1024.0, "KiB");
    if (bytes < kGiB) return human(bytes / kMiB, "MiB");
    return human(bytes / kGiB, "GiB");
}

std::string format_duration(double seconds) {
    if (seconds < 0) return "unknown";
    if (seconds < 120.0) return human(seconds, "s");
    if (seconds < 7200.0) return human(seconds / 60.0, "min");
    return human(seconds / 3600.0, "h");
}

std::string format_estimate_summary(const ResourceEstimate& e) {
    const ResourceEstimateInputs& in = e.inputs;
    std::ostringstream os;
    os << "Resource estimate: peak RSS " << format_bytes(e.peak_rss_bytes)
       << " (" << format_bytes(e.peak_rss_bytes * e.rss_band_low) << "-"
       << format_bytes(e.peak_rss_bytes * e.rss_band_high) << "), CPU "
       << format_duration(e.cpu_seconds) << " (" << format_duration(e.cpu_seconds * e.cpu_band_low)
       << "-" << format_duration(e.cpu_seconds * e.cpu_band_high) << "), wall "
       << format_duration(e.wall_seconds) << " at " << std::max(in.threads, 1)
       << " thread" << (std::max(in.threads, 1) == 1 ? "" : "s")
       << " for " << format_count(in.n_molecules) << " molecules, " << std::max(in.n_genes, 0)
       << " genes" << (in.n_dims >= 3 ? ", 3D" : "") << ".";
    return os.str();
}

std::string format_estimate_verdict(double peak_rss_bytes, double chunk_peak_bytes) {
    const MemoryBudget budget = query_memory_budget();
    if (!budget.known) return "";
    const bool chunked = chunk_peak_bytes >= 0.0;
    const double peak = chunked ? chunk_peak_bytes : peak_rss_bytes;
    const std::string label = chunked ? "Chunk verdict        " : "Verdict              ";
    std::ostringstream os;
    if (peak > budget.available_bytes) {
        if (chunked) {
            os << label << "does not fit: the largest chunk is predicted to peak at "
               << format_bytes(peak) << ", above the available memory ("
               << format_bytes(budget.available_bytes) << ").\n"
               << "                     Lower --memory-limit (smaller chunks), use fewer "
                  "threads (--threads), or skip the NCV colours (--ncv-method no).\n";
        } else {
            os << label << "does not fit: the predicted peak exceeds the "
                  "available memory.\n"
               << "                     Run on a crop (--crop auto), use fewer threads, "
                  "or skip the NCV colours (--ncv-method no).\n";
        }
    } else if (peak > 0.9 * budget.available_bytes) {
        os << label << "tight: the predicted peak uses more than 90 % of "
              "the available memory.\n";
    } else if (chunked) {
        os << label << "fits: the largest chunk is predicted to peak at "
           << format_bytes(peak) << ", within the available memory ("
           << format_bytes(budget.available_bytes) << ").\n";
    } else {
        os << label << "fits.\n";
    }
    return os.str();
}

std::string format_estimate_report(const ResourceEstimate& e, bool verdict) {
    const ResourceEstimateInputs& in = e.inputs;
    const ResourceModelConstants& c = resource_model_constants();
    const MemoryBudget budget = query_memory_budget();
    std::ostringstream os;

    os << "Dry run: estimating resources, no segmentation is performed.\n\n";
    os << "  molecules        " << format_count(in.n_molecules)
       << "  (kept after --min-qv, coordinate bounds and gene filters)\n";
    os << "  genes            " << format_count(std::max(in.n_genes, 0))
       << "  (after --min-molecules-per-gene and --exclude-genes)\n";
    os << "  dimensions       " << (in.n_dims >= 3 ? "3D" : "2D") << "\n";
    os << "  threads          " << std::max(in.threads, 1) << "\n";
    os << "  NCV colours      ";
    if (!in.ncv_colors) os << "off (--ncv-method no)";
    else os << (in.ncv_full ? "full" : "fast");
    os << "\n";
    os << "  plot report      " << (in.plot ? "on (-p)" : "off") << "\n";
    os << "  expected counts  ";
    if (in.expected_counts) {
        os << "on (" << expected_counts_bytes_per_molecule(in) << " B per molecule)\n\n";
    } else {
        os << "off (--no-expected-counts)\n\n";
    }

    os << "Time estimates assume 500 iterations (the default auto cap), not the typical plateau stop; "
          "they are not adjusted for --iters.\n\n";

    os << "Predicted peak RSS   " << format_bytes(e.peak_rss_bytes)
       << "   (band " << format_bytes(e.peak_rss_bytes * e.rss_band_low) << " - "
       << format_bytes(e.peak_rss_bytes * e.rss_band_high) << ")\n";
    os << "Predicted CPU time   " << format_duration(e.cpu_seconds)
       << "   (band " << format_duration(e.cpu_seconds * e.cpu_band_low) << " - "
       << format_duration(e.cpu_seconds * e.cpu_band_high) << ")\n";
    os << "Predicted wall time  " << format_duration(e.wall_seconds)
       << " at " << std::max(in.threads, 1) << " thread"
       << (std::max(in.threads, 1) == 1 ? "" : "s") << "   (band "
       << format_duration(e.wall_seconds * e.wall_band_low) << " - "
       << format_duration(e.wall_seconds * e.wall_band_high) << ")\n\n";

    os << "  Model: RSS = " << format_bytes(c.rss_base_bytes) << " + molecules x "
       << c.rss_per_molecule_bytes << " B"
       << (use_wide_molecule_ids(in.n_molecules)
               ? " (+ " + format_bytes(wide_per_molecule_bytes(in.n_dims)) + " in wide mode)"
               : "")
       << (in.n_dims >= 3 ? " (+8 B for z)" : "")
       << " + gene term";
    if (in.expected_counts) os << " + molecules x " << expected_counts_bytes_per_molecule(in) << " B expected counts";
    if (in.ncv_colors && in.ncv_full)
        os << "; full NCV colour embedding multiplies RSS by " << c.rss_ncv_color_factor;
    os << "; CPU = " << c.cpu_fixed_seconds << " s + per-molecule terms";
    if (in.ncv_colors) {
        if (in.ncv_full) {
            os << " + " << c.cpu_ncv_fixed_seconds << " s + "
               << c.cpu_ncv_seconds_per_million << " s x molecules/1e6 (full NCV colours)";
        } else {
            os << " + " << c.cpu_ncv_fast_seconds_per_million << " s x molecules/1e6 + "
               << c.cpu_ncv_fast_rotation_seconds << " s x min(molecules, "
               << c.cpu_ncv_fast_rotation_sample_molecules << ")/"
               << c.cpu_ncv_fast_rotation_sample_molecules << " + "
               << c.cpu_ncv_fast_umap_seconds_per_thousand_genes
               << " s x genes/1000 (fast NCV colours)";
        }
    }
    os << ". Fitted to cpp-0.9.0 measurements; see " << docs_url("resources") << "\n\n";

    if (budget.known) {
        os << "Memory available     " << format_bytes(budget.available_bytes);
        if (budget.mem_available_bytes >= 0)
            os << "   (MemAvailable " << format_bytes(budget.mem_available_bytes) << ")";
        if (budget.cgroup_limit_bytes > 0) {
            os << "\n                     cgroup limit " << format_bytes(budget.cgroup_limit_bytes);
            if (budget.cgroup_used_bytes >= 0)
                os << ", in use " << format_bytes(budget.cgroup_used_bytes);
        }
        os << "\n";
        if (verdict) os << format_estimate_verdict(e.peak_rss_bytes);
    } else {
        os << "Memory available     unknown (no /proc/meminfo or cgroup limit).\n";
    }
    return os.str();
}

std::int64_t chunk_scratch_bytes(std::int64_t rows, int n_chunks, std::int64_t record_bytes,
                                 double edges_per_row, bool expected_counts) {
    const std::int64_t edges = static_cast<std::int64_t>(
        static_cast<double>(rows) * edges_per_row + 0.5);
    const std::int64_t half_edges = 2 * edges;
    // Every file a chunked run leaves in the scratch directory at its peak
    // (the finalisation runs before the fit files and the store are removed):
    // the store, the phase-1 distance/edge files, the two adjacency files, the
    // fits' caches (the noise graph and the filtered MRF graph), the per-row
    // intermediates of the fits and of the segmentation, and the streams the
    // finalisation writes (the stitch labels and the cells/polygon fragments;
    // the count matrices are written straight into the piece's output, not
    // into the scratch). A file-mode fit's probability files are smaller than
    // the caches and are released before the segmentation.
    std::int64_t bytes = rows * (record_bytes + 4);   // .mol records + .gene side file
    bytes += (rows + edges) * 17;                     // .nbr: 17 B per row and per edge
    bytes += edges * 16;                              // .mgraph: the graph stage's adjacency
    // The half lists of the two caches (.nzg, .mrfg): a 4 B id per half-edge,
    // one unit-weight bit per 64 of them and a double for the quarter of the
    // edges that do not weigh exactly 1.0 (the measured whole-slide Atera
    // graphs: 6-9 %, so a quarter is the conservative case).
    constexpr std::int64_t kHalfEdgeBytes = 4 + 8 / 8 + 8 / 4;
    bytes += rows * 10 + half_edges * kHalfEdgeBytes;  // .nzg: distances, flags, half list
    bytes += rows * 5 + half_edges * kHalfEdgeBytes;   // .mrfg: core, offsets, half list
    bytes += rows * (8 + 12 + 4);                     // .conf, .mrf input, .labels
    bytes += rows * 32;                               // .seg molecule records
    if (expected_counts) bytes += rows * 13;          // .seg expected-count block
    bytes += rows * 4;                                // .fin stitch labels
    // The cell map and the finalisation's cells and polygon fragments: 2.2 kB
    // per cell on the measured 25.1 M crop (42 k cells).
    const std::int64_t cells = rows / 600 + static_cast<std::int64_t>(n_chunks);
    bytes += cells * (4 + 2304);                      // .map, final/<chunk>.*
    bytes += static_cast<std::int64_t>(n_chunks) * 4096 + 1048576;  // file headers
    return bytes;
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
    static const bool on = std::getenv("BAYSOR_CHUNK_MEM_TRACE") != nullptr;
    return on;
}

MemoryStage::MemoryStage(std::string name, int piece, int chunk, std::int64_t rows)
    : name_(std::move(name)), piece_(piece), chunk_(chunk), rows_(rows) {
    if (!enabled()) return;
    open_ = true;
    // The peak since the previous stage ended (or since the start): the gaps
    // between stages are part of the run's peak too. `process_peak_rss_bytes`
    // keeps the run's true peak over every reset.
    gap_peak_ = process_peak_rss_bytes();
    // "5" resets the high-water RSS to the current RSS (Linux >= 4.0).
    std::ofstream clear("/proc/self/clear_refs");
    if (clear) clear << "5";
    clear.close();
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
    spdlog::info("Memory stage '{}' (piece {}, chunk {}, {} rows): peak RSS {} B ({}), "
                 "start RSS {} B, peak before the stage {} B.", name_, piece_, chunk_, rows_, peak,
                 format_bytes(static_cast<double>(peak)), start_rss_, gap_peak_);
}

} // namespace baysor
