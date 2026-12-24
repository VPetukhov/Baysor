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

namespace {

// The compressed-size model, fitted on 83 measured `segmentation_counts.loom`
// files (35 to 17,533 genes plus a few small fixtures, 2D and 3D, with and
// without the expected layer) for the layer and attribute constants, and on 8
// whole-slide runs for the cells and distinct-genes parameters with 7
// whole-slide runs held out; see
// notes/code-review/dev-2026-12-20/loom-size/report.md.
//
//   m       = 20 x (tissue molecules / tissue area) x pi x scale^2
//   cells   = min(plan cells, plan_cells^0.45 x (n_molecules / m)^0.55)
//   nnz     = cells x 0.849 x sum_g (1 - (1 - p_g)^(n_molecules / cells))
//   bytes   = counts(U, nnz) + expected(U, 1.2 x nnz) + attrs(cells, ...)
// with U = genes x cells x 4 / 131072 the dense float32 payload in 128 KiB
// chunks (the writer's shuffle+deflate block), and
//   counts    = 1300 x U + 2.4 x nnz + 7000
//   expected  = 2300 x U + 7.53 x nnz_e
//   attrs     = 88.5 x cells + 31.9 x genes + 273 x chunks + 6.88 x cells (multi)
constexpr double kLoomCellsScale = 20.0;          ///< molecules per cell at density x pi x scale^2
constexpr double kLoomPi = 3.14159265358979323846;
constexpr double kLoomCellsPlanExponent = 0.45;   ///< cells = plan^a x (molecules/m)^(1-a)
constexpr double kLoomDistinctCalibration = 0.849;  ///< random mixing over-estimates distinct genes
constexpr double kLoomExpectedNnzRatio = 1.20;    ///< /layers/expected has more nonzeros
constexpr double kLoomCountsPerChunk = 1300.0;    ///< per 128 KiB chunk of /matrix
constexpr double kLoomCountsPerNnz = 2.4;
constexpr double kLoomCountsConstant = 7000.0;
constexpr double kLoomExpectedPerChunk = 2300.0;  ///< per 128 KiB chunk of /layers/expected
constexpr double kLoomExpectedPerNnz = 7.53;      ///< non-integer floats deflate worse
constexpr double kLoomAttrPerCell = 88.5;         ///< CellID, names, qc_flags, string heaps
constexpr double kLoomAttrPerGene = 31.9;
constexpr double kLoomAttrPerChunk = 273.0;       ///< HDF5 chunk index and object headers
constexpr double kLoomAttrSectionPerCell = 6.88;  ///< /col_attrs/section
constexpr double kLoomChunkBytes = 128.0 * 1024.0;

}  // namespace

double loom_estimated_cells(const LoomSizeInputs& in) {
    const double plan_cells = std::max(in.plan_cells, 0.0);
    const double molecules = std::max<double>(in.n_molecules, 0);
    if (in.tissue_area <= 0.0 || in.tissue_molecules <= 0.0 || in.scale_um <= 0.0 ||
        molecules <= 0.0 || plan_cells <= 0.0) {
        return plan_cells;  // no density or scale: the plan's own cells
    }
    const double density = in.tissue_molecules / in.tissue_area;
    const double per_cell = kLoomCellsScale * density * kLoomPi * in.scale_um * in.scale_um;
    if (!(per_cell > 0.0)) return plan_cells;
    const double from_density = molecules / per_cell;
    const double cells = std::pow(plan_cells, kLoomCellsPlanExponent) *
                         std::pow(from_density, 1.0 - kLoomCellsPlanExponent);
    // The plan's initial cells bound the final ones from above; never below one.
    return std::max(std::min(cells, plan_cells), 1.0);
}

std::int64_t loom_compressed_bytes_at_cells(const LoomSizeInputs& in, double cells) {
    const std::int64_t genes = std::max<std::int64_t>(in.n_genes, 0);
    cells = std::max(cells, 1.0);
    const double molecules = std::max<double>(in.n_molecules, 0);
    // Distinct genes per cell: the molecule shares p_g of the scan pass,
    // calibrated down from random mixing (a cell expresses a local subset of
    // the panel). Without the counts, the uniform shares over the panel.
    double distinct = 0.0;
    const double m = cells > 0.0 ? molecules / cells : 0.0;
    if (m > 0.0 && genes > 0) {
        if (in.gene_counts != nullptr && !in.gene_counts->empty()) {
            for (const std::int64_t count : *in.gene_counts) {
                const double p = molecules > 0.0
                                     ? std::min(std::max(static_cast<double>(count) / molecules,
                                                         0.0),
                                                1.0)
                                     : 0.0;
                if (p <= 0.0) continue;
                distinct += -std::expm1(m * std::log1p(-p));
            }
        } else {
            distinct = static_cast<double>(genes) * -std::expm1(m * std::log1p(-1.0 / genes));
        }
    }
    const double nnz = cells * kLoomDistinctCalibration * std::max(distinct, 0.0);
    const double nnz_expected = in.expected_counts ? kLoomExpectedNnzRatio * nnz : 0.0;
    // 128 KiB chunks: the writer's shuffle+deflate block, counted from the
    // dense payload (edge chunks are padded to the full chunk shape).
    const double dense_units = static_cast<double>(genes) * cells * 4.0 / kLoomChunkBytes;
    const double chunks = std::ceil(static_cast<double>(genes) / 256.0) *
                          std::ceil(cells / 128.0);
    double bytes = kLoomCountsPerChunk * dense_units + kLoomCountsPerNnz * nnz +
                   kLoomCountsConstant;
    if (in.expected_counts) {
        bytes += kLoomExpectedPerChunk * dense_units + kLoomExpectedPerNnz * nnz_expected;
    }
    bytes += kLoomAttrPerCell * cells + kLoomAttrPerGene * static_cast<double>(genes) +
             kLoomAttrPerChunk * chunks +
             (in.multi_section ? kLoomAttrSectionPerCell * cells : 0.0);
    return static_cast<std::int64_t>(std::llround(std::max(bytes, 0.0)));
}

std::int64_t loom_compressed_bytes(const LoomSizeInputs& in) {
    return loom_compressed_bytes_at_cells(in, loom_estimated_cells(in));
}

std::string format_loom_dry_run(const LoomSizeInputs& in) {
    constexpr double kLoomWarningBytes = 50.0 * 1024.0 * 1024.0 * 1024.0;
    const double cells = loom_estimated_cells(in);
    const std::int64_t point = loom_compressed_bytes_at_cells(in, cells);
    // The range: the low end is half the point estimate (the measured
    // over-prediction never exceeded 1.5x), the high end the smaller of five
    // times the point (the measured under-prediction never exceeded 3.4x) and
    // twice the same model at the plan's cells (the final cells never exceed
    // the initial ones; x2 for the model's own bias).
    const std::int64_t low = point / 2;
    std::int64_t high = point * 5;
    if (in.plan_cells > 0.0) {
        high = std::min(high, 2 * loom_compressed_bytes_at_cells(in, in.plan_cells));
    }
    const std::int64_t dense = loom_dense_bytes(
        in.n_genes, static_cast<std::int64_t>(std::llround(cells)), in.expected_counts);
    const int layers = in.expected_counts ? 2 : 1;
    std::ostringstream out;
    out << "Loom output          " << format_bytes(static_cast<double>(low)) << " - "
        << format_bytes(static_cast<double>(high)) << " predicted compressed ("
        << format_count(static_cast<std::int64_t>(std::llround(cells)))
        << " estimated cells x " << format_count(std::max<std::int64_t>(in.n_genes, 0))
        << " genes x " << layers << (layers == 1 ? " layer" : " layers") << "; "
        << format_bytes(static_cast<double>(dense)) << " dense float32).\n";
    if (static_cast<double>(high) > kLoomWarningBytes) {
        out << "Warning: the predicted Loom output is above 50 GiB on disk. "
               "Use --output-style parquet for the sparse 10x HDF5 matrix instead.\n";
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
