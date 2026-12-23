#pragma once

#include <cstdint>
#include <string>
#include <vector>


namespace baysor {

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
///     Memory stage '<name>' (section <p>, chunk <c>, <rows> rows): peak RSS <bytes> B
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
    MemoryStage(std::string name, int section, int chunk, std::int64_t rows);
    ~MemoryStage();
    MemoryStage(const MemoryStage&) = delete;
    MemoryStage& operator=(const MemoryStage&) = delete;
    /// Log the stage now (the destructor then does nothing).
    void end();
    static bool enabled();

private:
    std::string name_;
    int section_ = 0;
    int chunk_ = 0;
    std::int64_t rows_ = 0;
    std::int64_t start_rss_ = 0;
    std::int64_t gap_peak_ = 0;
    bool open_ = false;
};

/// The "Chunk verdict ..." lines of the dry-run report: `peak_bytes` is the
/// chunk plan's predicted peak of the run (the largest chunk or a section-wide
/// stage) against `--memory-limit` (`limit_bytes` > 0) and `budget`'s available
/// memory. Empty when the available memory is unknown and no limit applies.
std::string format_chunk_verdict(double peak_bytes, double limit_bytes,
                                 const MemoryBudget& budget);

/// The dense float32 payload of a Loom count matrix file: `n_genes x n_cells`
/// floats for `/matrix`, and the same for `/layers/expected` when
/// `expected_counts` is on.
std::int64_t loom_dense_bytes(std::int64_t n_genes, std::int64_t n_cells,
                              bool expected_counts);

/// What `baysor run --dry-run` knows about the Loom count matrix it would
/// write: the kept molecules and genes, the plan's initial cells (not the
/// final cells), the tissue the detection found, the resolved cell scale and
/// the per-gene molecule counts of the scan pass (nullptr without them).
struct LoomSizeInputs {
    std::int64_t n_genes = 0;
    std::int64_t n_molecules = 0;    ///< kept molecules (the gene_counts sum)
    double plan_cells = 0;           ///< the chunk plan's initial cells
    double tissue_molecules = 0;     ///< molecules in the detected tissue bins
    double tissue_area = 0;          ///< tissue bins' area, coordinate units^2
    double scale_um = -1;            ///< the resolved cell scale, <= 0 unknown
    bool expected_counts = true;
    bool multi_section = false;      ///< the run writes /col_attrs/section
    const std::vector<std::int64_t>* gene_counts = nullptr;  ///< per kept gene
};

/// The final cells the Loom estimate assumes: the geometric blend of the
/// plan's initial cells and `n_molecules / m` with the molecules per cell
/// `m = 20 x tissue density x pi x scale^2`, capped at the plan's cells.
/// Falls back to the plan's cells when the density or the scale is unknown.
double loom_estimated_cells(const LoomSizeInputs& in);

/// The predicted on-disk (deflated) size in bytes of `segmentation_counts.loom`
/// at the given cell count: the shuffle+deflate chunks of `/matrix` and
/// `/layers/expected`, the column and row attributes and the HDF5 metadata.
/// The size grows with the cell count.
std::int64_t loom_compressed_bytes_at_cells(const LoomSizeInputs& in, double cells);
/// The predicted on-disk size at `loom_estimated_cells(in)` (the point
/// estimate the dry run's low end is half of).
std::int64_t loom_compressed_bytes(const LoomSizeInputs& in);

/// The dry run's Loom output line: the predicted size of
/// `segmentation_counts.loom` as a low-high range of the compressed file,
/// with the estimated cells and the dense float32 payload it comes from.
/// The final cells are unknown before segmentation (the plan's initial cells
/// run 1.1-33x the final ones and the density x scale estimate 0.1-11x), so
/// the point estimate is reported as a range: `low = point / 2` (the
/// validated over-prediction never exceeded 1.5x) to
/// `high = min(5 x point, 2 x the same model at the plan's cells)` (the plan
/// cells bound the file from above because the final cells never exceed the
/// initial ones, times 2 for the model's own bias; the 5x covers the
/// measured under-prediction, worst 3.4x).
/// Above about 50 GiB at the high end it warns naming `--output-style
/// parquet`. Ends with a newline.
std::string format_loom_dry_run(const LoomSizeInputs& in);

} // namespace baysor
