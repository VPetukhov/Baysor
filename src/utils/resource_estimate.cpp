#include "baysor/utils/resource_estimate.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/utils/docs_links.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
    return query_memory_budget("/proc/meminfo", "/sys/fs/cgroup/memory.max",
                               "/sys/fs/cgroup/memory.current");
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

std::string format_estimate_report(const ResourceEstimate& e) {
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
        if (e.peak_rss_bytes > budget.available_bytes) {
            os << "Verdict              does not fit: the predicted peak exceeds the "
                  "available memory.\n"
                  "                     Run on a crop (--crop auto), use fewer threads, "
                  "or skip the NCV colours (--ncv-method no).\n";
        } else if (e.peak_rss_bytes > 0.9 * budget.available_bytes) {
            os << "Verdict              tight: the predicted peak uses more than 90 % of "
                  "the available memory.\n";
        } else {
            os << "Verdict              fits.\n";
        }
    } else {
        os << "Memory available     unknown (no /proc/meminfo or cgroup limit).\n";
    }
    return os.str();
}

} // namespace baysor
