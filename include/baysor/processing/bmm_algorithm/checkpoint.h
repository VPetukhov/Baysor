#pragma once

// Checkpoints of `baysor run`: the serialized algorithm state at a stage
// boundary or at a BMM iteration boundary, and the policy of when to write,
// verify, resume from and remove them (RunCheckpoints).
//
// A checkpoint is one file, <checkpoint dir>/checkpoint.bin, replaced
// atomically by every save. Its payload holds, in order:
//   1. the molecule-clustering section (always);
//   2. for stage Bmm: the BMM loop state after an iteration;
//      for stage BmmFinal: the SegmentationResult of the finished BMM,
//      including the expected-count matrix (its accumulator only exists
//      inside the history window, after the last BMM checkpoint).

#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/models/bmm_data.h"
#include "baysor/utils/checkpoint_io.h"

#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace baysor {

struct MoleculeData;

/// What the post-segmentation stages need from the BMM run.
struct SegmentationResult {
    std::vector<int> assignment;                ///< per molecule, 0 = noise
    std::vector<double> assignment_confidence;  ///< empty without history
    std::vector<int> cluster_per_cell;          ///< empty without molecule clusters
    int n_cells = 0;
    /// Per cell: number of trailing history entries the cell survived
    /// (-1 if it is not in the history); empty without history.
    std::vector<int> cell_lifespan;
    std::vector<std::unordered_map<int, int>> n_components_trace;
    /// End-of-run stability of the BMM loop (diagnostics; see tracing.h).
    /// Stored so that a report generated after a BmmFinal resume matches the
    /// uninterrupted run.
    BmmStabilityStats stability;
    /// Expected cell x gene matrix (n_cells x n_genes); empty with
    /// --no-expected-counts. Set by the caller, not by make_segmentation_result.
    std::optional<AnyCountMatrix> expected_counts;
};

/// cell_lifespan: per-component lifespans from the assignment history, read
/// from the BmmHistorySummary of the run (empty without history).
template<int N, class IdxT = NarrowMoleculeIndex>
SegmentationResult make_segmentation_result(BmmData<N, IdxT>& data,
                                            const std::vector<int>& cell_lifespan);

void write_segmentation_result(CompressedWriter& w, const SegmentationResult& r);
SegmentationResult read_segmentation_result(CompressedReader& r, std::int64_t n_molecules);

/// The molecule-clustering result (an empty optional: no clustering ran).
/// The NCV model of graph clustering is not stored (see main.cpp).
void write_clustering_section(CompressedWriter& w, const std::optional<ClusteringResult>& clustering);
std::optional<ClusteringResult> read_clustering_section(CompressedReader& r,
                                                       std::int64_t n_molecules);

/// BMM loop state at an iteration boundary (outside the history window):
/// assignment, components, noise model, prior bookkeeping, the trace and
/// the global RNG state. read_bmm_state needs `data` initialized by
/// initialize_bmm_data with the same input (the static data).
template<int N, class IdxT = NarrowMoleculeIndex>
void write_bmm_state(CompressedWriter& w, const BmmData<N, IdxT>& data);
template<int N, class IdxT = NarrowMoleculeIndex>
void read_bmm_state(CompressedReader& r, BmmData<N, IdxT>& data);

extern template SegmentationResult make_segmentation_result<2, NarrowMoleculeIndex>(
    BmmData<2, NarrowMoleculeIndex>&, const std::vector<int>&);
extern template SegmentationResult make_segmentation_result<3, NarrowMoleculeIndex>(
    BmmData<3, NarrowMoleculeIndex>&, const std::vector<int>&);
extern template SegmentationResult make_segmentation_result<2, WideMoleculeIndex>(
    BmmData<2, WideMoleculeIndex>&, const std::vector<int>&);
extern template SegmentationResult make_segmentation_result<3, WideMoleculeIndex>(
    BmmData<3, WideMoleculeIndex>&, const std::vector<int>&);
extern template void write_bmm_state<2, NarrowMoleculeIndex>(
    CompressedWriter&, const BmmData<2, NarrowMoleculeIndex>&);
extern template void write_bmm_state<3, NarrowMoleculeIndex>(
    CompressedWriter&, const BmmData<3, NarrowMoleculeIndex>&);
extern template void write_bmm_state<2, WideMoleculeIndex>(
    CompressedWriter&, const BmmData<2, WideMoleculeIndex>&);
extern template void write_bmm_state<3, WideMoleculeIndex>(
    CompressedWriter&, const BmmData<3, WideMoleculeIndex>&);
extern template void read_bmm_state<2, NarrowMoleculeIndex>(
    CompressedReader&, BmmData<2, NarrowMoleculeIndex>&);
extern template void read_bmm_state<3, NarrowMoleculeIndex>(
    CompressedReader&, BmmData<3, NarrowMoleculeIndex>&);
extern template void read_bmm_state<2, WideMoleculeIndex>(
    CompressedReader&, BmmData<2, WideMoleculeIndex>&);
extern template void read_bmm_state<3, WideMoleculeIndex>(
    CompressedReader&, BmmData<3, WideMoleculeIndex>&);

/// Fingerprint of the loaded molecules (positions, genes, prior labels...).
std::uint64_t molecule_data_fingerprint(const MoleculeData& data);

/// The stage of the checkpoint; the manifest stores its name, not a number.
enum class CheckpointStage { None, Clustering, Bmm, BmmFinal };

std::string to_string(CheckpointStage stage);

struct CheckpointOptions {
    bool enabled = true;              ///< false with --no-checkpoints
    bool resume = false;              ///< --resume
    bool keep = false;                ///< --keep-checkpoints
    double interval_seconds = 1800;   ///< --checkpoint-interval; 0 = no periodic BMM checkpoints
    std::string dir;                  ///< --checkpoint-dir (resolved)
};

/// The checkpoint does not match the run (parameters, input or version).
struct CheckpointMismatch : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Differences between two parameter dumps (segmentation_params.dump.toml),
/// as "key = <saved> <where>, <current> now": `result` lists the keys that can
/// change the segmentation, `output` the output-only keys (`[plotting]`).
/// `threads` and the prior path are not compared.
struct ParamDiffs {
    std::vector<std::string> result;
    std::vector<std::string> output;
};
ParamDiffs compare_run_params(const std::string& saved_dump, const std::string& current_dump,
                              const std::string& where = "in the checkpoint");

class RunCheckpoints {
public:
    /// `resume_command`: the command line that resumes this run; `version`:
    /// the Baysor version (a checkpoint is resumed only by the same version).
    RunCheckpoints(CheckpointOptions options, std::string resume_command, std::string input_path,
                   std::string version);
    ~RunCheckpoints();

    const CheckpointOptions& options() const { return opts_; }
    std::string file_path() const;

    /// Called once the input and the effective parameters are known.
    /// `params_text`: the parameter dump (segmentation_params.dump.toml)
    /// of the effective parameters. With --resume, opens and verifies the
    /// checkpoint (throws CheckpointMismatch); without it, reports an
    /// existing checkpoint, which the first save replaces.
    void start(const MoleculeData& data, const std::string& params_text, int n_threads);

    /// With --resume, the parameter dump stored in the existing checkpoint
    /// (read from its header, before start()); empty without --resume, when
    /// there is no checkpoint or its header cannot be read (start() then
    /// reports the problem). Used to reuse the window of `--crop auto`.
    std::string resumable_params() const;

    /// The error of a resume that cannot work, naming the checkpoint and
    /// `why`: thrown by start(), and used by the caller for a corrupted
    /// payload found while reading the checkpoint.
    CheckpointMismatch refuse(const std::string& why) const;

    /// Stage of the checkpoint being resumed (None: start from the beginning).
    CheckpointStage resume_stage() const { return resume_stage_; }
    int resume_iteration() const { return resume_iteration_; }
    /// Reader positioned at the payload of the resumed checkpoint.
    CompressedReader& reader();
    /// Verifies the end of the payload and closes the reader.
    void finish_reading();

    /// Writes a checkpoint. The state is serialized to <file>.tmp here; a
    /// background thread then flushes it to disk and renames it over the
    /// previous checkpoint, so that a slow disk does not stall the run. On
    /// failure logs a warning and returns false: the run continues without
    /// it.
    bool save(CheckpointStage stage, int iteration, int n_iters,
              const std::function<void(CompressedWriter&)>& write_payload);

    /// Waits until the last saved checkpoint is on disk. Safe from any
    /// thread: the exit on a signal calls it from the signal thread.
    void sync();

    /// Seconds since the last checkpoint was written or loaded (since the
    /// start of the run if none).
    double seconds_since_last_save() const;

    /// Whether a usable checkpoint of this run exists (call sync() first to
    /// include a checkpoint being written).
    bool has_checkpoint() const;
    const std::string& resume_command() const { return resume_command_; }
    /// How to resume (empty if there is no checkpoint).
    std::string resume_hint() const;

    /// After the core outputs are written: removes the checkpoint unless
    /// --keep-checkpoints or `keep` (optional stages failed).
    void finish(bool keep);

private:
    void update_exit_hint() const;
    void commit(const std::string& tmp, const std::string& desc, double write_seconds,
                std::uint64_t size, std::uint64_t raw);

    CheckpointOptions opts_;
    std::string resume_command_;
    std::string input_path_;
    std::string version_;
    std::string params_text_;
    std::uint64_t data_hash_ = 0;
    std::int64_t n_molecules_ = 0;
    int n_genes_ = 0;
    int dim_ = 0;
    int n_threads_ = 0;
    std::chrono::steady_clock::time_point run_start_;
    std::chrono::steady_clock::time_point last_save_;
    CheckpointStage resume_stage_ = CheckpointStage::None;
    int resume_iteration_ = 0;
    std::unique_ptr<CompressedReader> reader_;
    bool announced_ = false;        ///< written by the commits, which run one at a time
    mutable std::mutex mutex_;      ///< guards the members below
    std::shared_future<void> commit_;  ///< the background part of the last save()
    bool have_checkpoint_ = false;
    std::string checkpoint_desc_;   ///< e.g. "after segmentation iteration 200/500"
};

} // namespace baysor
