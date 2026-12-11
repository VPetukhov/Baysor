#pragma once

// The noise model's EM over a list of blocks.
//
// `fit_noise_probabilities()` is the one-block case: a tissue piece whose
// molecules are in memory. A chunked piece fits the same model over its
// chunks (notes/limited-memory/design.md §3.4): one EM iteration loads a
// chunk's distances, its unfiltered neighbour graph and its probabilities,
// sweeps the chunk in place with the current parameters and the global class
// sizes, saves the probabilities, and adds the core molecules' weighted sums
// to one global M-step. A chunk's core and halo are both swept, so its core
// sees the same up-to-date neighbours as in a monolith's sweep; halo molecules
// repeat the sweep without contributing to the M-step.
//
// The fit calls NoiseFitBlock::load() before it touches a block and
// release() after it, so only one block's arrays are live, whatever the piece.
// The posteriors of every block live in memory when they fit next to one
// block and otherwise in one file per block, written after an E-step and read
// at the start of the next one. The result does not depend on which of the
// two, nor on whether a block's graph and distances are resident (a block's
// load() may read a compact cache or hand out resident arrays).
//
// A streamed fit reads the same block's arrays on every iteration, so the fit
// keeps one set of load buffers (`NoiseLoadBuffers`: the distances, the masks
// and the graph image's arrays) and hands it to every load(). A block fills
// it and hands its graph image to the block's graph; release() moves the
// arrays back, so the next read neither allocates nor copies them.
//
// It also does not depend on the thread count: the class sizes and the
// M-step sums are accumulated block by block, row by row, in a fixed order.
// The one exception is the one-block fit that `fit_noise_probabilities()`
// runs, which sums the class sizes with the historical `parallel_reduce` so
// that today's in-memory fit keeps its bytes (that sum is the one place where
// the historical result depends on the thread count).

#include "baysor/data_loading/chunk_graph_cache.h"
#include "baysor/processing/global_params.h"
#include "baysor/processing/models/molecule_graph.h"

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

/// The arrays one block's load() fills, reused across the blocks and the
/// iterations of a streamed fit (a resident block ignores it). The vectors
/// only grow: the fit sizes them to the largest block once, and every read
/// writes the current block's first n entries. `graph` holds the compact
/// graph image's arrays (see GraphImageArrays), which the block's graph adopts
/// and release() hands back. The per-row counts are the read's own buffers,
/// so they are not held while the sweep runs.
struct NoiseLoadBuffers {
    std::vector<double> distances;
    std::vector<std::uint8_t> core;
    std::vector<std::uint8_t> prior_mask;
    /// prior_confidence^2 where the molecule has a prior segment, 0 elsewhere.
    std::vector<double> min_confidence;
    GraphImageArrays graph;
    /// The distance dictionary's indices, decoded through its table.
    std::vector<std::uint8_t> distance_indices;

    bool has_compact_graph() const { return graph.n > 0; }
};

/// One block of the noise fit: one chunk's molecules, or the whole piece in
/// the one-block case.
template<class IdxT = NarrowMoleculeIndex>
class NoiseFitBlock {
public:
    virtual ~NoiseFitBlock() = default;

    /// Molecules of the block (the size of `distances()`); valid before load().
    virtual std::int64_t n_molecules() const = 0;

    /// Make the arrays below valid. Called once per E-step (and once for the
    /// initialisation); throws std::runtime_error on read errors. `buffers` is
    /// the fit's reusable load workspace (shared by every block and valid
    /// until the next load); a streamed block fills it, a resident block
    /// ignores it.
    virtual void load(NoiseLoadBuffers* buffers) = 0;
    /// Release what load() allocated. The fit holds no pointer afterwards.
    virtual void release() = 0;
    /// Bytes load() reads from disk (0 when the block's graph and distances
    /// are resident). The fit adds it to its per-iteration read count.
    virtual std::int64_t load_bytes() const { return 0; }
    /// The files load() will read for this block (empty when the block is
    /// resident or its probabilities are in memory): the fit's prefetch of the
    /// next streamed block warms them while this one computes.
    virtual std::vector<std::string> prefetch_paths() const { return {}; }
    /// The block's graph and distances stay in memory across the iterations
    /// (the fill rule kept it resident, or the caller owns the arrays): load()
    /// reads nothing and the fit keeps no streamed buffers for it.
    virtual bool resident() const { return false; }

    /// k-th neighbour distance of every molecule, valid after load().
    virtual const std::vector<double>& distances() const = 0;
    /// The unfiltered neighbour graph over the block's molecules.
    virtual const MoleculeGraph<IdxT>& graph() const = 0;
    /// Prior-confidence floor per molecule, or nullptr (no prior).
    virtual const std::vector<double>* min_confidence() const = 0;
    /// 1 for a core molecule, 0 for a halo molecule; nullptr means every
    /// molecule is core (the one-block case).
    virtual const std::vector<std::uint8_t>* core() const = 0;
    /// Where the block's probabilities live between E-steps. Empty keeps them
    /// in memory (only sensible when the block stays resident); otherwise the
    /// file is written after an E-step and read at the start of the next one.
    virtual const std::string& probabilities_path() const = 0;
};

/// The block of `fit_noise_probabilities()`: arrays the caller keeps resident.
template<class IdxT = NarrowMoleculeIndex>
class InMemoryNoiseBlock : public NoiseFitBlock<IdxT> {
public:
    InMemoryNoiseBlock(const std::vector<double>& distances,
                       const MoleculeGraph<IdxT>& graph,
                       const std::vector<double>* min_confidence)
        : distances_(&distances), graph_(&graph), min_confidence_(min_confidence) {}

    std::int64_t n_molecules() const override {
        return static_cast<std::int64_t>(distances_->size());
    }
    void load(NoiseLoadBuffers*) override {}
    void release() override {}
    bool resident() const override { return true; }
    const std::vector<double>& distances() const override { return *distances_; }
    const MoleculeGraph<IdxT>& graph() const override { return *graph_; }
    const std::vector<double>* min_confidence() const override { return min_confidence_; }
    const std::vector<std::uint8_t>* core() const override { return nullptr; }
    const std::string& probabilities_path() const override { return probabilities_path_; }

private:
    const std::vector<double>* distances_;
    const MoleculeGraph<IdxT>* graph_;
    const std::vector<double>* min_confidence_;
    std::string probabilities_path_;
};

struct BlockNoiseFitOptions {
    int max_iters = 10000;
    double tolerance = 0.005;
    bool verbose = false;
    /// Log one info line per EM iteration (the chunked fit sets this from the
    /// run; the one-block monolith path keeps its historical log).
    bool log = false;
    /// The exact 10 % and 90 % quantiles of the distances of the whole fit
    /// (the piece's histogram refinement). `fit_noise_probabilities()` passes
    /// its own; a block list has no other way to know them.
    double q10 = 0.0;
    double q90 = 0.0;
};

struct BlockNoiseFitResult {
    /// The fitted model. `signal_count` and `molecule_count` are the sums over
    /// the fit's molecules (every molecule once: the core molecules of all
    /// blocks), as the monolith's fit has them.
    NoiseParams params;
    double q10 = 0.0;
    double q90 = 0.0;
    /// The convergence trace: the largest relative parameter change of every
    /// iteration that ran.
    std::vector<double> diffs;
    int n_iters = 0;
    /// Distances in the fit (the core molecules).
    std::int64_t n_molecules = 0;
    /// The E-step loop's I/O: the bytes read (the blocks' graphs and
    /// distances when they are in files, plus the probability files) and
    /// written (the probability files) in one pass over the blocks, and the
    /// totals over the iterations.
    std::int64_t bytes_per_iteration = 0;
    std::int64_t bytes_read = 0;
    std::int64_t bytes_written = 0;
};

/// Run the two-component EM over `blocks`. A block whose
/// `NoiseFitBlock::probabilities_path()` is empty keeps its posteriors in
/// memory (one n x 2 matrix per block); the others are read from and written to
/// that file. The fill rule of the caller decides that per block, and both
/// paths produce the same model.
///
/// One block whose `core()` is nullptr (what `fit_noise_probabilities()`
/// builds) reproduces the historical in-memory fit bitwise, at any thread
/// count.
template<class IdxT = NarrowMoleculeIndex>
BlockNoiseFitResult fit_noise_probabilities_blocks(
    const std::vector<NoiseFitBlock<IdxT>*>& blocks,
    const BlockNoiseFitOptions& options
);

/// The signal probability of every molecule of a block, quantised to 16 bits
/// (the noise posterior is 1 - it, so one value per molecule is enough). The
/// EM keeps a block's posteriors as these values: 2 B/row instead of the two
/// doubles of the full matrix, which is what makes a whole slide's
/// probabilities fit in memory.
class NoisePosteriors {
public:
    static constexpr double kLevels = 65535.0;

    void assign(std::int64_t n) {
        signal_.assign(static_cast<std::size_t>(n), 0);
    }
    std::int64_t size() const { return static_cast<std::int64_t>(signal_.size()); }
    std::vector<std::uint16_t>& stored() { return signal_; }
    const std::vector<std::uint16_t>& stored() const { return signal_; }

    /// The signal probability, within 1 / 131070 of the double it came from.
    double signal(std::int64_t i) const {
        return static_cast<double>(signal_[static_cast<std::size_t>(i)]) * (1.0 / kLevels);
    }
    double noise(std::int64_t i) const { return 1.0 - signal(i); }
    void set_signal(std::int64_t i, double p) {
        signal_[static_cast<std::size_t>(i)] = quantise(p);
    }

    /// Round to the nearest level in [0, 65535] (1.0 and above saturate).
    static std::uint16_t quantise(double p) {
        if (!(p > 0.0)) return 0;  // also NaN
        if (p >= 1.0) return 65535;
        return static_cast<std::uint16_t>(p * kLevels + 0.5);
    }

private:
    std::vector<std::uint16_t> signal_;
};

/// Bytes of the per-block posteriors (n uint16 values).
std::int64_t noise_probability_bytes(const std::vector<std::int64_t>& block_sizes);

/// Length of the probability file of a block with `n` molecules.
std::int64_t noise_probability_file_bytes(std::int64_t n);

/// Write / read one block's n quantised signal posteriors. The file carries a
/// header so that a stale or truncated file is an error, not a silent mix of
/// two fits. Both are exposed for the tests.
void write_noise_probabilities(const std::string& path,
                               const std::vector<std::uint16_t>& signal);
void read_noise_probabilities(const std::string& path, std::int64_t n,
                              std::vector<std::uint16_t>* signal);

/// The standard normal density of the noise model. Shared by the posterior
/// (`noise_posterior`) and the EM so that both compute the same numbers.
inline double noise_normal_pdf(double x, double mu, double sigma) {
    if (sigma <= 0.0) return 0.0;
    const double z = (x - mu) / sigma;
    return std::exp(-0.5 * z * z) / (sigma * std::sqrt(2.0 * 3.14159265358979323846));
}

extern template BlockNoiseFitResult fit_noise_probabilities_blocks<NarrowMoleculeIndex>(
    const std::vector<NoiseFitBlock<NarrowMoleculeIndex>*>&, const BlockNoiseFitOptions&);
extern template BlockNoiseFitResult fit_noise_probabilities_blocks<WideMoleculeIndex>(
    const std::vector<NoiseFitBlock<WideMoleculeIndex>*>&, const BlockNoiseFitOptions&);

} // namespace baysor
