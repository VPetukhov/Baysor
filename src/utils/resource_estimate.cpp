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

// The constants of the fitted model: they live here, where the model is, so
// that a refit touches one file. RUNCTL-26 drops the workspace paths below.
namespace resource_model {

// Peak RSS: base + n_molecules * per_molecule + gene term.
inline constexpr double rss_base_bytes = 115.0 * 1048576.0;
inline constexpr double rss_per_molecule_bytes = 517.0;
inline constexpr double rss_per_molecule_z_bytes = 8.0;  ///< extra per molecule for a z coordinate in 3D
/// Extra per molecule in wide mode (64-bit molecule IDs, i.e. above
/// 2^31 - 1 molecules or with BAYSOR_FORCE_WIDE_INDICES=1): the molecule-ID
/// arrays (kNN/Delaunay edge list, CSR neighbour IDs, per-cell groupings,
/// the all-molecule NCV query list) double from 4 to 8 bytes per element.
/// The cost is proportional to the edges per molecule: a 2D Delaunay graph
/// has ~3, a 3D Atera kNN graph 6. Measured: +32 B/molecule on a 2D Xenium
/// slide, +62 B on a 13.4 M 3D Atera crop, +74 B at 1.08e9 (the Atera
/// ladder, notes/size-limits/molecule-ids-64.md). 3D keeps the larger
/// term (an upper bound for 2D, whose Delaunay graph has half the edges).
inline constexpr double rss_per_molecule_wide_2d_bytes = 36.0;
inline constexpr double rss_per_molecule_wide_3d_bytes = 68.0;
/// Dense gene x gene ICA co-occurrence matrices (3 copies), only below
/// `dense_ica_max_genes`; above it the sparse truncated solver is used.
inline constexpr double dense_ica_bytes_per_gene_squared = 24.0;
inline constexpr double sparse_ica_bytes_per_gene_squared = 0.012;
inline constexpr int dense_ica_max_genes = 3000;
inline constexpr double gene_term_bytes_per_gene_squared = 2.5;
inline constexpr double rss_ncv_color_factor = 1.09;   ///< NCV colour embedding overhead
inline constexpr double rss_plot_factor = 1.05;        ///< -p diagnostic report overhead
/// Expected-count accumulator during the segmentation: 4 (GUID, sum)
/// slots and a noise sum per molecule.
inline constexpr double rss_expected_counts_bytes_per_molecule = 36.0;

// CPU time: fixed startup + per-molecule terms + NCV colour embedding.
inline constexpr double cpu_fixed_seconds = 20.0;
inline constexpr double cpu_panel_minutes_per_million = 3.2;      ///< gene-panel part at 1,000 genes
inline constexpr double cpu_panel_exponent = 0.55;
inline constexpr double cpu_size_minutes_per_million = 4.4;       ///< super-linear part (clustering)
inline constexpr double cpu_size_exponent = 0.47;
inline constexpr double cpu_ncv_fixed_seconds = 13.0;
inline constexpr double cpu_ncv_seconds_per_million = 75.0;
/// Deltas: 1.6 s at 19,297/141 and 14.8 s at 123,066/2,479 molecules/genes
/// (.bench-data/runs/ncv-merge/est-check/{pan,pro}_{fast,no}.time); 64-77 s
/// at 2.1 M/12,690 in notes/ncv-fast/perf_table.md; model splits capped
/// rotation and ~21 s gene-UMAP costs (notes/ncv-fast/merge/REPORT.md).
inline constexpr double cpu_ncv_fast_seconds_per_million = 20.0;
inline constexpr double cpu_ncv_fast_rotation_seconds = 15.0;
inline constexpr double cpu_ncv_fast_rotation_sample_molecules = 200000.0;
inline constexpr double cpu_ncv_fast_umap_seconds_per_thousand_genes = 1.7;

// Wall time: cpu * (serial + (1 - serial) / threads).
inline constexpr double wall_serial_floor = 0.07;
inline constexpr double wall_serial_amplitude = 0.5;
inline constexpr double wall_serial_scale_molecules = 200000.0;
// Multiplicative uncertainty band around each prediction.
inline constexpr double rss_band_low = 0.6;
inline constexpr double rss_band_high = 1.5;
inline constexpr double cpu_band_low = 0.55;
inline constexpr double cpu_band_high = 1.8;
inline constexpr double wall_band_low = 0.5;
inline constexpr double wall_band_high = 2.0;

} // namespace resource_model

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
    return estimate_resources(inputs);
}

ResourceEstimate estimate_resources(const ResourceEstimateInputs& inputs) {
    ResourceEstimate e;
    e.inputs = inputs;

    const double n = static_cast<double>(std::max<std::int64_t>(inputs.n_molecules, 0));
    const double n_m = n / 1e6;                       // millions of molecules
    const double g = static_cast<double>(std::max(inputs.n_genes, 1));

    // --- Peak RSS ---------------------------------------------------------
    double rss = resource_model::rss_base_bytes
               + n * (resource_model::rss_per_molecule_bytes
                      + (inputs.n_dims >= 3 ? resource_model::rss_per_molecule_z_bytes : 0.0)
                      + (use_wide_molecule_ids(inputs.n_molecules)
                             ? wide_per_molecule_bytes(inputs.n_dims) : 0.0));
    // Gene x gene matrices of the ICA initialisation: dense below the
    // threshold (three n_genes x n_genes doubles), sparse above it.
    if (inputs.n_genes > 0) {
        const double per_pair = (inputs.n_genes <= resource_model::dense_ica_max_genes)
                                    ? resource_model::dense_ica_bytes_per_gene_squared
                                    : resource_model::sparse_ica_bytes_per_gene_squared;
        rss += per_pair * g * g;
        rss += resource_model::gene_term_bytes_per_gene_squared * g * g;
    }
    if (inputs.ncv_colors && inputs.ncv_full) rss *= resource_model::rss_ncv_color_factor;
    if (inputs.plot) rss *= resource_model::rss_plot_factor;
    if (inputs.expected_counts) rss += n * resource_model::rss_expected_counts_bytes_per_molecule;
    e.peak_rss_bytes = rss;

    // --- CPU time ---------------------------------------------------------
    const int threads = std::max(inputs.threads, 1);
    const double panel = resource_model::cpu_panel_minutes_per_million
                       * std::pow(g / 1000.0, resource_model::cpu_panel_exponent);
    const double size = resource_model::cpu_size_minutes_per_million * std::pow(n_m, resource_model::cpu_size_exponent);
    double cpu = resource_model::cpu_fixed_seconds + 60.0 * n_m * (panel + size);
    if (inputs.ncv_colors) {
        if (inputs.ncv_full) {
            cpu += resource_model::cpu_ncv_fixed_seconds + resource_model::cpu_ncv_seconds_per_million * n_m;
        } else {
            const double rotation_sample = std::min(n, resource_model::cpu_ncv_fast_rotation_sample_molecules);
            const double fast_ncv = resource_model::cpu_ncv_fast_seconds_per_million * n_m
                                  + resource_model::cpu_ncv_fast_rotation_seconds * rotation_sample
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
       << (in.n_dims >= 3 ? " (+" + format_number(resource_model::rss_per_molecule_z_bytes, 10) + " B for z)" : "")
       << " + gene term";
    if (in.expected_counts) {
        os << " + molecules x " << resource_model::rss_expected_counts_bytes_per_molecule
           << " B expected counts";
    }
    if (in.ncv_colors && in.ncv_full)
        os << "; full NCV colour embedding multiplies RSS by " << resource_model::rss_ncv_color_factor;
    os << "; CPU = " << resource_model::cpu_fixed_seconds << " s + per-molecule terms";
    if (in.ncv_colors) {
        if (in.ncv_full) {
            os << " + " << resource_model::cpu_ncv_fixed_seconds << " s + "
               << resource_model::cpu_ncv_seconds_per_million << " s x molecules/1e6 (full NCV colours)";
        } else {
            os << " + " << resource_model::cpu_ncv_fast_seconds_per_million << " s x molecules/1e6 + "
               << resource_model::cpu_ncv_fast_rotation_seconds << " s x min(molecules, "
               << resource_model::cpu_ncv_fast_rotation_sample_molecules << ")/"
               << resource_model::cpu_ncv_fast_rotation_sample_molecules << " + "
               << resource_model::cpu_ncv_fast_umap_seconds_per_thousand_genes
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
