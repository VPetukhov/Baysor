#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "baysor/utils/options.h"
#include "baysor/utils/strings.h"   // format_count / format_bytes / format_duration

namespace baysor {

/// Inputs of the resource model. All counts are post-filter values, i.e. what
/// Baysor will actually load, not the raw file size.
struct ResourceEstimateInputs {
    std::int64_t n_molecules = 0;
    int n_genes = 0;
    int n_dims = 2;              ///< 3 when the input has a real z column
    int threads = 1;             ///< worker threads the run will use
    bool ncv_colors = true;      ///< NCV colours are enabled (fast by default; off with --ncv-method no)
    bool ncv_full = false;       ///< use the full NCV colour embedding rather than fast
    bool plot = false;           ///< -p / --plot (HTML diagnostic report)
    bool expected_counts = false;  ///< expected-count matrix (on unless --no-expected-counts)
    bool louvain_clustering = false;  ///< --cluster-method louvain or leiden
};

/// The constants of the fitted model: the dry-run report, the doc page and the
/// tests (TRUN-18) all state the model from here, so a refit touches this
/// header and the model in resource_estimate.cpp only.
namespace resource_model {

// Peak RSS: base + n_molecules * per_molecule + gene term.
inline constexpr double rss_base_bytes = 88.0 * 1048576.0;
inline constexpr double rss_per_molecule_bytes = 219.0;
/// 3D against 2D (mem3d): a fixed block plus a per-molecule term that is
/// negative, since the 3D k-nearest-neighbour graph is smaller than the 2D
/// Delaunay graph at the same molecules. Fitted to the 3D monolith runs of
/// 130 k (Xenium z crop), 149 k, 820 k (MERFISH ileum), 1.18 M (STARmap
/// spinal cord) and 4.4 M molecules (seqFISH embryo) against the 2D model:
/// residuals +16, +11, -39, -71, -236 MiB (the previous +120 B per molecule
/// over-predicted the last three by 1.44, 1.54 and 1.74; the 2D terms stay).
inline constexpr double rss_3d_base_bytes = 13.0 * 1048576.0;
inline constexpr double rss_per_molecule_z_bytes = -61.0;  ///< extra per molecule in 3D (negative)
/// Extra per molecule in wide mode (64-bit molecule IDs, i.e. above
/// 2^31 - 1 molecules or with BAYSOR_FORCE_WIDE_INDICES=1): the molecule-ID
/// arrays (kNN/Delaunay edge list, CSR neighbour IDs, per-cell groupings,
/// the all-molecule NCV query list) double from 4 to 8 bytes per element.
/// The cost is proportional to the edges per molecule: a 2D Delaunay graph
/// has ~3, a 3D Atera kNN graph 6. Measured: +32 B/molecule on a 2D Xenium
/// slide, +62 B on a 13.4 M 3D Atera crop, +74 B at 1.08e9 (the Atera
/// ladder). 3D keeps the larger term (an upper bound for 2D, whose Delaunay
/// graph has half the edges).
inline constexpr double rss_per_molecule_wide_2d_bytes = 36.0;
inline constexpr double rss_per_molecule_wide_3d_bytes = 68.0;
/// The NCV colour embedding (both methods): the fixed basis and colour-map
/// state, the Lab-map sample (3 floats per molecule, capped at 2 M) and the
/// gene x gene covariance matrices of the colour basis: dense below
/// `rss_ncv_dense_max_genes` (3 copies of a g x g double matrix) and the
/// sparse truncated solver above it. Measured on the C8 ladder: 44 MiB +
/// 11 B/molecule + 23 B/gene^2 (dense) or 0.36 B/gene^2 (sparse); the full
/// method adds no peak memory over fast (xq full 174.5 vs fast 170.1 MiB).
inline constexpr double rss_ncv_base_bytes = 44.0 * 1048576.0;
inline constexpr double rss_ncv_per_molecule_bytes = 12.0;
inline constexpr double rss_ncv_dense_bytes_per_gene_squared = 21.8;
inline constexpr double rss_ncv_sparse_bytes_per_gene_squared = 0.53;
inline constexpr int rss_ncv_dense_max_genes = 3000;
/// louvain / leiden clustering keeps its anchor graph and cluster arrays on
/// top of the mrf path: measured +192, +359, +273 and +278 MiB on four runs
/// (a dataset-dependent 190-360 MiB), modelled as a fixed block.
inline constexpr double rss_louvain_bytes = 305.0 * 1048576.0;
inline constexpr double rss_plot_factor = 1.02;   ///< -p diagnostic report overhead
/// Expected-count accumulator during the segmentation: 4 (GUID, sum)
/// slots and a noise sum per molecule.
inline constexpr double rss_expected_counts_bytes_per_molecule = 36.0;

// CPU time: fixed startup + per-molecule terms + NCV colour embedding.
inline constexpr double cpu_fixed_seconds = 4.1;
inline constexpr double cpu_panel_minutes_per_million = 3.74;      ///< gene-panel part at 1,000 genes
inline constexpr double cpu_panel_exponent = 0.20;
inline constexpr double cpu_size_minutes_per_million = 0.44;      ///< super-linear part (clustering)
inline constexpr double cpu_size_exponent = 0.50;
/// 3D costs more per molecule (the kNN/building graph): +3.1 s at 130k and
/// +8.1 s at 149k between the 3D run and the same data with --force-2d.
inline constexpr double cpu_3d_seconds_per_million = 39.0;
inline constexpr double cpu_ncv_fixed_seconds = 20.4;
inline constexpr double cpu_ncv_seconds_per_million = 57.8;
/// Fast NCV colours: the rotation/basis block (capped at 200k molecules) and
/// the gene UMAP (per 1,000 genes). Measured deltas over --ncv-method no:
/// 7.8 s at 130k/262 genes, 11.0 s at 150k/960, 9.8 s at 2 M/312: flat in
/// molecules, so the form has no per-molecule term.
inline constexpr double cpu_ncv_fast_rotation_seconds = 9.0;
inline constexpr double cpu_ncv_fast_rotation_sample_molecules = 200000.0;
inline constexpr double cpu_ncv_fast_umap_seconds_per_thousand_genes = 1.5;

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

/// Predicted resource use of a full `baysor run` and its uncertainty band.
///
/// The model is documented on the Resources page and was fitted to the C8
/// ladder measurements of the current code (docs/performance/).
struct ResourceEstimate {
    ResourceEstimateInputs inputs;
    double peak_rss_bytes = 0;
    double cpu_seconds = 0;
    double wall_seconds = 0;
};

/// Predict peak RSS, CPU time and wall time for the given inputs.
ResourceEstimate estimate_resources(const ResourceEstimateInputs& inputs);

/// The resource estimate of a run with these options: the single place that
/// fills ResourceEstimateInputs from the segmentation options. `ncv_method`
/// is `--ncv-method` (`fast`, `full` or `no`) of the run that is estimated.
ResourceEstimate estimate_for_run(std::int64_t n_molecules, int n_genes, int n_dims,
                                  int n_threads, const std::string& ncv_method, bool plot,
                                  const SegmentationOptions& seg_opts);

/// True when a piece goes through the chunk line: it holds more than the core
/// cap, or its monolith estimate is above the memory limit (strictly: at the
/// limit it still fits). `memory_limit_bytes` <= 0 disables the estimate rule.
bool piece_needs_chunks(std::int64_t molecules, double monolith_peak_bytes,
                        std::int64_t core_cap, double memory_limit_bytes);

/// The pieces that go through the chunk line (see piece_needs_chunks): above
/// the core cap or with a monolith estimate above the limit. `monolith_peaks`
/// is indexed like `masses` by component id.
std::vector<int> pieces_needing_chunks(const std::vector<std::int64_t>& masses,
                                       const std::vector<double>& monolith_peaks,
                                       std::int64_t core_cap,
                                       double memory_limit_bytes);

/// Parse `/proc/meminfo` text; returns MemAvailable in bytes or -1 if absent.
double parse_meminfo_mem_available(const std::string& text);
/// Parse a cgroup v2 `memory.max` or `memory.current` file; returns bytes.
/// The text "max" (an unset limit, `memory.max` only) is -1, unparsable text
/// is `invalid`: -2 for a limit, where -1 means "no limit", and -1 for a usage.
double parse_cgroup_bytes(const std::string& text, double invalid);

/// Memory the process may still allocate without swapping.
struct MemoryBudget {
    bool known = false;
    double available_bytes = 0;       ///< min(MemAvailable, cgroup headroom)
    double mem_available_bytes = -1;  ///< /proc/meminfo MemAvailable
    double cgroup_limit_bytes = -1;   ///< cgroup v2 memory.max (-1: unset)
    double cgroup_used_bytes = -1;    ///< cgroup v2 memory.current
};

/// Read the host memory budget: `/proc/meminfo` MemAvailable and, when the
/// process runs in a cgroup v2 with a limit, the remaining cgroup headroom.
MemoryBudget query_memory_budget();
/// Same as query_memory_budget(), with the file paths overridable for tests.
MemoryBudget query_memory_budget(const std::string& meminfo_path,
                                 const std::string& cgroup_max_path,
                                 const std::string& cgroup_current_path);

/// The process's high-water RSS (`VmHWM` of /proc/self/status) in bytes, 0
/// when it cannot be read.
std::int64_t process_high_water_rss_bytes();

/// The largest RSS this process reached since it started, in bytes: the maximum
/// of `VmHWM` and every value it held before a `MemoryStage` reset it. This is
/// the run's true peak, the number `/usr/bin/time` would print without the
/// trace. 0 only when /proc is unreadable.
std::int64_t process_peak_rss_bytes();

/// Reset `VmHWM` to the current RSS (Linux >= 4.0), keeping the peak for
/// `process_peak_rss_bytes()`. Returns false when /proc/self/clear_refs cannot
/// be written.
bool reset_process_high_water_rss();

/// The stage memory trace of a chunked run (`BAYSOR_CHUNK_MEM_TRACE=1`): a
/// stage resets the process's high-water RSS when it starts
/// (`/proc/self/clear_refs`) and logs it when it ends, so every stage of the
/// run gets its own peak:
///
///     Memory stage '<name>' (piece <p>, chunk <c>, <rows> rows): peak RSS <bytes> B
///     (...), start RSS <bytes> B, peak before the stage <bytes> B
///
/// (the start RSS is the high-water mark right after the reset, i.e. the RSS
/// the stage starts from; the peak before the stage is the high-water mark the
/// reset cleared, so the work between two stages is not lost from the run's
/// peak).
/// The stages are sequential (a stage ends before the next starts). Without
/// the variable this does nothing; with it, a VmHWM read elsewhere is the peak
/// since the last stage started.
class MemoryStage {
public:
    MemoryStage(std::string name, int piece, int chunk, std::int64_t rows);
    ~MemoryStage();
    MemoryStage(const MemoryStage&) = delete;
    MemoryStage& operator=(const MemoryStage&) = delete;
    /// Log the stage now (the destructor then does nothing).
    void end();
    static bool enabled();

private:
    std::string name_;
    int piece_ = 0;
    int chunk_ = 0;
    std::int64_t rows_ = 0;
    std::int64_t start_rss_ = 0;
    std::int64_t gap_peak_ = 0;
    bool open_ = false;
};

/// One-line estimate, used by every normal run after loading.
std::string format_estimate_summary(const ResourceEstimate& estimate);
/// Multi-line report printed by `baysor run --dry-run` (verbosity adds the
/// model breakdown and the memory budget verdict). `verdict` = false omits
/// the verdict lines: a chunked dry run prints `format_estimate_verdict()`
/// with the chunk peak after the chunk plan instead, so the monolith peak
/// never gets a "crop" verdict for a run that will be chunked.
std::string format_estimate_report(const ResourceEstimate& estimate, bool verdict = true);

/// The "Verdict ..." lines of the dry-run report: `peak_rss_bytes` against
/// `budget`'s available memory. `chunk_peak_bytes` >= 0 judges the chunked
/// plan's largest chunk instead ("Chunk verdict", no crop advice).
/// `limit_bytes` > 0 is the run's `--memory-limit`, which binds a piece that
/// is not chunked as the machine's memory does; the verdict names the bound
/// that is hit. Empty when the available memory is unknown and no limit
/// applies.
std::string format_estimate_verdict(double peak_rss_bytes, double chunk_peak_bytes,
                                    double limit_bytes, const MemoryBudget& budget);

} // namespace baysor
