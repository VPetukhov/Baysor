#include "baysor/utils/resource_estimate.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/utils/docs_links.h"
#include "baysor/utils/general.h"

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
// The model
// ============================================================================

namespace {

double wide_per_molecule_bytes(int n_dims) {
    return n_dims >= 3 ? resource_model::rss_per_molecule_wide_3d_bytes
                       : resource_model::rss_per_molecule_wide_2d_bytes;
}

}  // namespace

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
    inputs.louvain_clustering = seg_opts.cluster_method == ClusterMethod::Louvain ||
                                seg_opts.cluster_method == ClusterMethod::Leiden;
    return estimate_resources(inputs);
}

bool piece_needs_chunks(std::int64_t molecules, double monolith_peak_bytes,
                        std::int64_t core_cap, double memory_limit_bytes) {
    return molecules > core_cap ||
           (memory_limit_bytes > 0 && monolith_peak_bytes > memory_limit_bytes);
}

std::vector<int> pieces_needing_chunks(const std::vector<std::int64_t>& masses,
                                       const std::vector<double>& monolith_peaks,
                                       std::int64_t core_cap,
                                       double memory_limit_bytes) {
    std::vector<int> out;
    for (std::size_t c = 1; c < masses.size(); ++c) {
        const double peak = c < monolith_peaks.size() ? monolith_peaks[c] : 0.0;
        if (piece_needs_chunks(masses[c], peak, core_cap, memory_limit_bytes))
            out.push_back(static_cast<int>(c));
    }
    return out;
}

ResourceEstimate estimate_resources(const ResourceEstimateInputs& inputs) {
    ResourceEstimate e;
    e.inputs = inputs;

    const double n = static_cast<double>(std::max<std::int64_t>(inputs.n_molecules, 0));
    const double n_m = n / 1e6;                       // millions of molecules
    const double g = static_cast<double>(std::max(inputs.n_genes, 1));

    // --- Peak RSS ---------------------------------------------------------
    double rss = resource_model::rss_base_bytes
               + (inputs.n_dims >= 3 ? resource_model::rss_3d_base_bytes : 0.0)
               + n * (resource_model::rss_per_molecule_bytes
                      + (inputs.n_dims >= 3 ? resource_model::rss_per_molecule_z_bytes : 0.0)
                      + (use_wide_molecule_ids(inputs.n_molecules)
                             ? wide_per_molecule_bytes(inputs.n_dims) : 0.0));
    // The NCV colour embedding and its gene x gene matrices: dense below the
    // threshold, sparse above it; no NCV colours, no gene block.
    if (inputs.ncv_colors) {
        rss += resource_model::rss_ncv_base_bytes + n * resource_model::rss_ncv_per_molecule_bytes;
        if (inputs.n_genes > 0) {
            const double per_pair = (inputs.n_genes <= resource_model::rss_ncv_dense_max_genes)
                                        ? resource_model::rss_ncv_dense_bytes_per_gene_squared
                                        : resource_model::rss_ncv_sparse_bytes_per_gene_squared;
            rss += per_pair * g * g;
        }
    }
    if (inputs.louvain_clustering) rss += resource_model::rss_louvain_bytes;
    if (inputs.plot) rss *= resource_model::rss_plot_factor;
    if (inputs.expected_counts) rss += n * resource_model::rss_expected_counts_bytes_per_molecule;
    e.peak_rss_bytes = rss;

    // --- CPU time ---------------------------------------------------------
    const int threads = std::max(inputs.threads, 1);
    const double panel = resource_model::cpu_panel_minutes_per_million
                       * std::pow(g / 1000.0, resource_model::cpu_panel_exponent);
    const double size = resource_model::cpu_size_minutes_per_million * std::pow(n_m, resource_model::cpu_size_exponent);
    double cpu = resource_model::cpu_fixed_seconds + 60.0 * n_m * (panel + size);
    if (inputs.n_dims >= 3) cpu += n_m * resource_model::cpu_3d_seconds_per_million;
    if (inputs.ncv_colors) {
        if (inputs.ncv_full) {
            cpu += resource_model::cpu_ncv_fixed_seconds + resource_model::cpu_ncv_seconds_per_million * n_m;
        } else {
            const double rotation_sample = std::min(n, resource_model::cpu_ncv_fast_rotation_sample_molecules);
            const double fast_ncv = resource_model::cpu_ncv_fast_rotation_seconds * rotation_sample
                                        / resource_model::cpu_ncv_fast_rotation_sample_molecules
                                  + resource_model::cpu_ncv_fast_umap_seconds_per_thousand_genes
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
        resource_model::wall_serial_floor
        + resource_model::wall_serial_amplitude * std::exp(-n / resource_model::wall_serial_scale_molecules));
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

std::string format_estimate_summary(const ResourceEstimate& e) {
    const ResourceEstimateInputs& in = e.inputs;
    std::ostringstream os;
    os << "Resource estimate: peak RSS " << format_bytes(e.peak_rss_bytes)
       << " (" << format_bytes(e.peak_rss_bytes * resource_model::rss_band_low) << "-"
       << format_bytes(e.peak_rss_bytes * resource_model::rss_band_high) << "), CPU "
       << format_duration(e.cpu_seconds) << " ("
       << format_duration(e.cpu_seconds * resource_model::cpu_band_low) << "-"
       << format_duration(e.cpu_seconds * resource_model::cpu_band_high) << "), wall "
       << format_duration(e.wall_seconds) << " at " << std::max(in.threads, 1)
       << " thread" << (std::max(in.threads, 1) == 1 ? "" : "s")
       << " for " << format_count(in.n_molecules) << " molecules, " << std::max(in.n_genes, 0)
       << " genes" << (in.n_dims >= 3 ? ", 3D" : "") << ".";
    return os.str();
}

std::string format_estimate_verdict(double peak_rss_bytes, double chunk_peak_bytes,
                                    double limit_bytes, const MemoryBudget& budget) {
    const bool chunked = chunk_peak_bytes >= 0.0;
    const double peak = chunked ? chunk_peak_bytes : peak_rss_bytes;
    const std::string label = chunked ? "Chunk verdict        " : "Verdict              ";
    std::ostringstream os;
    // A piece below the chunk cap runs in one piece; the limit binds it as much as the machine.
    if (!chunked && limit_bytes > 0 && peak > limit_bytes &&
        (!budget.known || limit_bytes <= budget.available_bytes)) {
        os << label << "does not fit the memory limit: the predicted peak " << format_bytes(peak)
           << " is above --memory-limit " << format_bytes(limit_bytes) << ".\n"
           << "                     The piece is below the chunk cap and runs in one piece: pass "
              "--chunk-size N or lower -m to cut it into chunks, or raise --memory-limit.\n";
        return os.str();
    }
    if (!budget.known) return "";
    if (peak > budget.available_bytes) {
        if (chunked) {
            os << label << "does not fit: the largest chunk is predicted to peak at "
               << format_bytes(peak) << ", above the available memory ("
               << format_bytes(budget.available_bytes) << ").\n"
               << "                     Lower --memory-limit (smaller chunks) or skip the NCV colours "
                  "(--ncv-method no).\n";
        } else {
            os << label << "does not fit: the predicted peak exceeds the "
                  "available memory.\n"
               << "                     Run on a crop (--crop auto) or skip the NCV colours "
                  "(--ncv-method no).\n";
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
        os << "on (" << resource_model::rss_expected_counts_bytes_per_molecule
           << " B per molecule)\n\n";
    } else {
        os << "off (--no-expected-counts)\n\n";
    }

    os << "Time estimates assume 500 iterations (the default auto cap), not the typical plateau stop; "
          "they are not adjusted for --iters.\n\n";

    os << "Predicted peak RSS   " << format_bytes(e.peak_rss_bytes)
       << "   (band " << format_bytes(e.peak_rss_bytes * resource_model::rss_band_low) << " - "
       << format_bytes(e.peak_rss_bytes * resource_model::rss_band_high) << ")\n";
    os << "Predicted CPU time   " << format_duration(e.cpu_seconds)
       << "   (band " << format_duration(e.cpu_seconds * resource_model::cpu_band_low) << " - "
       << format_duration(e.cpu_seconds * resource_model::cpu_band_high) << ")\n";
    os << "Predicted wall time  " << format_duration(e.wall_seconds)
       << " at " << std::max(in.threads, 1) << " thread"
       << (std::max(in.threads, 1) == 1 ? "" : "s") << "   (band "
       << format_duration(e.wall_seconds * resource_model::wall_band_low) << " - "
       << format_duration(e.wall_seconds * resource_model::wall_band_high) << ")\n\n";

    os << "  Model: RSS = " << format_bytes(resource_model::rss_base_bytes) << " + molecules x "
       << resource_model::rss_per_molecule_bytes << " B"
       << (use_wide_molecule_ids(in.n_molecules)
               ? " (+ " + format_bytes(wide_per_molecule_bytes(in.n_dims)) + " in wide mode)"
               : "")
       << (in.n_dims >= 3 ? " (3D: " + format_bytes(resource_model::rss_3d_base_bytes) + " more and " +
                                format_number(resource_model::rss_per_molecule_z_bytes, 10) +
                                " B per molecule)"
                          : "");
    if (in.ncv_colors) {
        os << " + NCV colours (" << (in.ncv_full ? "full" : "fast") << "): "
           << format_bytes(resource_model::rss_ncv_base_bytes) << " + molecules x "
           << resource_model::rss_ncv_per_molecule_bytes << " B + "
           << resource_model::rss_ncv_dense_bytes_per_gene_squared << " B x genes^2 (dense below "
           << resource_model::rss_ncv_dense_max_genes << " genes) or "
           << resource_model::rss_ncv_sparse_bytes_per_gene_squared << " B x genes^2 (sparse)";
    }
    if (in.louvain_clustering)
        os << " + " << format_bytes(resource_model::rss_louvain_bytes) << " for louvain/leiden clustering";
    if (in.expected_counts) {
        os << " + molecules x " << resource_model::rss_expected_counts_bytes_per_molecule
           << " B expected counts";
    }
    if (in.plot) os << "; -p multiplies RSS by " << resource_model::rss_plot_factor;
    os << "; CPU = " << resource_model::cpu_fixed_seconds << " s + per-molecule terms";
    if (in.n_dims >= 3)
        os << " (3D: +" << resource_model::cpu_3d_seconds_per_million << " s x molecules/1e6)";
    if (in.ncv_colors) {
        if (in.ncv_full) {
            os << " + " << resource_model::cpu_ncv_fixed_seconds << " s + "
               << resource_model::cpu_ncv_seconds_per_million << " s x molecules/1e6 (full NCV colours)";
        } else {
            os << " + " << resource_model::cpu_ncv_fast_rotation_seconds << " s x min(molecules, "
               << resource_model::cpu_ncv_fast_rotation_sample_molecules << ")/"
               << resource_model::cpu_ncv_fast_rotation_sample_molecules << " + "
               << resource_model::cpu_ncv_fast_umap_seconds_per_thousand_genes
               << " s x genes/1000 (fast NCV colours)";
        }
    }
    os << ". Fitted to measurements of the current code; see " << docs_url("resources") << "\n\n";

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
        if (verdict) os << format_estimate_verdict(e.peak_rss_bytes, -1.0, 0.0, budget);
    } else {
        os << "Memory available     unknown (no /proc/meminfo or cgroup limit).\n";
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

MemoryStage::MemoryStage(std::string name, int piece, int chunk, std::int64_t rows)
    : name_(std::move(name)), piece_(piece), chunk_(chunk), rows_(rows) {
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
    spdlog::info("Memory stage '{}' (piece {}, chunk {}, {} rows): peak RSS {} B ({}), "
                 "start RSS {} B, peak before the stage {} B.", name_, piece_, chunk_, rows_, peak,
                 format_bytes(static_cast<double>(peak)), start_rss_, gap_peak_);
}

} // namespace baysor
