#pragma once

// The shared NCV colour model of a chunked tissue piece (notes/limited-memory/
// chunks/impl-ncv.md).
//
// The monolith fits the NCV colours after segmentation on a sample of anchor
// molecules of the whole run. A chunked piece cannot load the whole piece, so
// this stage samples the anchors deterministically over its core rows by input
// row number, lets every chunk compute the neighbourhood vectors of the
// anchors it owns (core + halo), assembles the piece's anchor matrix and runs
// today's colour fit once. The model is written into the piece's GlobalParams;
// the runner then projects every chunk's core molecules with it, so colours
// are comparable across the whole slide.
//
// Anchor selection is a pure function of the piece's core rows and their
// confidence: the confidence ladder of today's select_basis_anchor_ids(), then
// either all candidates (at most basis_sample_size) or a spatial-bin sample
// keyed by the input row hash. The chosen anchors are ordered by the global
// Morton key that spatial_molecule_order() would use for the whole piece, so a
// piece that fits one chunk gets today's order and a piece cut into any number
// of chunks gets the same anchors.

#include "baysor/data_loading/chunk_fits.h"
#include "baysor/processing/global_params.h"
#include "baysor/processing/ncv_model.h"
#include "baysor/reporting/ncv_fast.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

struct ChunkNcvOptions {
    bool enabled = true;
    /// `--ncv-method fast`: fit the fast colours' gene vectors (k_g = the NCV
    /// k), the gene coordinates and the piece-wide calibration of T. No anchor
    /// UMAP and no interpolation: every chunk averages its own molecules over
    /// its graph and a piece-wide pass fits the Lab map.
    bool fast = false;
    /// 0: today's automatic k, max(min(genes / 10, 400), min_molecules).
    int spatial_k = 0;
    int min_molecules_per_cell = 3;
    int basis_sample_size = 100000;
    int sample_size = 20000;
    int seed = 42;
    int n_pca_dims = 10;
    int graph_k = 15;
    int n_components = 20;
    /// The piece's graph thresholds: the fast calibration accumulates over the
    /// same filtered, weighted graph the chunks' segmentation averages over
    /// (null: the unfiltered phase-1 graph).
    const GraphParams* graph = nullptr;
    /// Fit and store the 2D report UMAP of the anchors (the HTML report needs
    /// it; the colour fit itself does not).
    bool report_umap = true;
    bool log = true;
};

struct ChunkNcvFitResult {
    NcvColorModel model;
    int spatial_k = 0;
    int n_anchors = 0;
    std::int64_t n_candidates = 0;
    double chosen_threshold = 0.95;
    double distance_floor = 0.0;
    double anchors_seconds = 0.0;
    double basis_seconds = 0.0;
    double colour_seconds = 0.0;
    /// The fast colours' calibration pass over the chunks' graphs (0 for the
    /// full colours).
    double calibration_seconds = 0.0;
    double seconds = 0.0;
    /// The fast colours' calibrated number of averaging rounds (0 for full).
    int rounds = 0;
    bool usable = false;
};

/// Fit the piece's NCV colour model from the anchors of `phase1` (all chunks of
/// one component). Reads `chunk-<id>.mol`, `.nbr` and `.conf` from `dir`; one
/// chunk is in memory at a time. `gene_names` is the piece's gene table, the
/// order of the model's gene embedding. With `enabled == false` the result is
/// empty.
ChunkNcvFitResult fit_chunk_ncv_model(const std::string& dir, int component,
                                      const std::vector<ChunkPhase1Info>& phase1,
                                      const std::vector<std::string>& gene_names,
                                      const ChunkNcvOptions& options);

/// The fast colours' calibration of T: `model` (from fit_chunk_ncv_model with
/// `options.fast`) must hold the gene coordinates; this pass reads the chunks'
/// first-neighbour files and their edges, rebuilds the filtered graph of every
/// chunk the segmentation averages over and accumulates the piece's calibration
/// sample. Fills the model's rounds and spreads; returns its seconds. The
/// caller wraps it in its own memory stage.
double calibrate_chunk_ncv_fast(const std::string& dir, int component,
                                const std::vector<ChunkPhase1Info>& phase1,
                                const ChunkNcvOptions& options, NcvColorModel& model);

// ============================================================================
// Fast colours of a chunked piece (--ncv-method fast)
// ============================================================================

/// `chunk-<id>.ncvavg`, version 1: the averaging's result of the chunk's core
/// rows (3 float32 each, the averaged gene coordinates), in the store's row
/// order. The runner writes it after the segmentation loop; the piece-wide
/// colour stage (apply_chunk_ncv_colours) fits the Lab map on it and converts
/// it to hex. Header: magic "BAYSORAVG\0" (10), uint32 version, int32 chunk id,
/// int64 core rows, then 12 B per core row.
std::string chunk_ncv_average_path(const std::string& dir, int chunk_id);

/// One chunk's averaged core coordinates, in store row order (3 x n_core).
Eigen::MatrixXf read_chunk_ncv_average(const std::string& dir, int chunk_id,
                                       std::int64_t expected_core);

/// Write it (3 x n_core floats, store row order).
void write_chunk_ncv_average(const std::string& dir, int chunk_id,
                             const Eigen::MatrixXf& averaged);

/// `ncv-colours-<component>.json`: the marker of the piece-wide colour stage
/// (its fingerprint, the Lab map and the sample size).
std::string chunk_ncv_colours_path(const std::string& dir, int component);
/// Remove the colour markers of a fresh run.
void remove_chunk_ncv_colours(const std::string& dir);

/// What the piece-wide colour stage of one piece measured. The Lab map is
/// fitted on a deterministic sample of the piece's core rows (about
/// kFastNcvLabSample of them, a stated approximation of the monolith's fit on
/// every molecule); `sample_rows` is that sample's size.
struct ChunkNcvColoursResult {
    bool skipped = false;      ///< --resume kept the piece's colours of an earlier run
    std::int64_t core_rows = 0;
    std::int64_t sample_rows = 0;
    double fit_seconds = 0.0;
    double write_seconds = 0.0;
    double seconds = 0.0;
    FastNcvColourMap map;
    double outside_share = 0.0;
    int n_chunks = 0;
};

/// Molecules the piece-wide Lab map is fitted on.
inline constexpr std::int64_t kFastNcvLabSample = 2000000;

/// Piece-wide fast colours of `component`: fit the Lab map over the averaged
/// coordinates of every chunk's core rows (the `.ncvavg` files) and write the
/// hex colours into each chunk's `.seg` (idempotent; the `.seg` is replaced by
/// an atomically renamed copy). `model` is the piece's fast NCV model. A
/// resumed run keeps the stage when `ncv-colours-<component>.json` matches.
ChunkNcvColoursResult apply_chunk_ncv_colours(const std::string& dir, int component,
                                              const NcvColorModel& model, bool resume, bool log);

}  // namespace baysor
