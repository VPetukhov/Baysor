#pragma once

// The shared NCV colour model of a chunked tissue piece.
//
// A chunked piece cannot load the whole piece, so this stage samples the
// anchors deterministically over its core rows, lets every chunk compute the
// neighbourhood vectors of the anchors it owns (core + halo), assembles the
// piece's anchor matrix and runs the monolith's colour fit once. The model is
// written into the piece's GlobalParams; the runner then colours every chunk's
// core molecules with it, so colours are comparable across the whole slide.
//
// Anchor selection is a pure function of the piece's core rows and their
// confidence: the monolith's confidence ladder, then either the monolith's
// spatial-bin selection over all candidates or, above a candidate cap, a
// spatial-bin sample keyed by the molecule hash. The anchors are ordered by
// the Morton key that spatial_molecule_order() would use for the whole piece,
// so a piece that fits one chunk gets the monolith's anchors and a piece cut
// into any number of chunks gets the same anchors.

#include "baysor/chunked/chunk_fits.h"
#include "baysor/processing/global_params.h"
#include "baysor/processing/color_utils.h"
#include "baysor/processing/ncv_model.h"
#include "baysor/processing/ncv_fast.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

struct ChunkNcvOptions {
    /// `--ncv-method fast`: fit the fast colours' gene vectors (k_g = the NCV
    /// k), the gene coordinates and the piece-wide calibration of T. No anchor
    /// UMAP and no interpolation: every chunk averages its own molecules over
    /// its graph and a piece-wide pass fits the Lab map.
    bool fast = false;
    /// 0: the automatic k, max(min(genes / 10, 400), min_molecules).
    int spatial_k = 0;
    int min_molecules_per_cell = 3;
    int basis_sample_size = 100000;
    int sample_size = 20000;
    int graph_k = 15;
    int n_components = 20;
    /// The piece's graph thresholds: the fast calibration accumulates over the
    /// same filtered, weighted graph the chunks' segmentation averages over
    /// (null: the unfiltered phase-1 graph).
    const GraphParams* graph = nullptr;
    bool log = true;
};

struct ChunkNcvFitResult {
    NcvColorModel model;
    int n_anchors = 0;
    std::int64_t n_candidates = 0;
    double anchors_seconds = 0.0;
    double basis_seconds = 0.0;
    double colour_seconds = 0.0;
    /// The fast colours' calibration rounds over the chunks' graphs (0 for
    /// the full colours); part of `seconds`.
    double calibration_seconds = 0.0;
    double seconds = 0.0;
    bool usable = false;
};

/// Fit the piece's NCV colour model from the anchors of `phase1` (all chunks of
/// one component). Reads `chunk-<id>.mol`, `.nbr` and `.conf` from `dir`; one
/// chunk is in memory at a time. `gene_names` is the piece's gene table, the
/// order of the model's gene embedding. With `options.fast` the model also
/// holds the calibrated number of averaging rounds.
ChunkNcvFitResult fit_chunk_ncv_model(const std::string& dir, int section,
                                      const std::vector<ChunkPhase1Info>& phase1,
                                      const std::vector<std::string>& gene_names,
                                      const ChunkNcvOptions& options,
                                      const NcvBasisModel* shared_basis = nullptr);

/// The fast colours' calibration of T, which fit_chunk_ncv_model() runs
/// within its passes: checks that `model` has it and returns 0 seconds.
double calibrate_chunk_ncv_fast(const std::string& dir, int section,
                                const std::vector<ChunkPhase1Info>& phase1,
                                const ChunkNcvOptions& options, NcvColorModel& model);

// ============================================================================
// Fast colours of a chunked piece (--ncv-method fast)
// ============================================================================

/// `chunk-<id>.ncvavg`, version 1: the averaging's result of the chunk's core
/// rows (3 float32 each, the averaged gene coordinates), in the store's row
/// order. The runner writes it after the segmentation loop; the piece-wide
/// colour stage (apply_chunk_ncv_colors) fits the Lab map on it and converts
/// it to hex. Header: magic "BAYSORAVG\0" (10), uint32 version, int32 chunk id,
/// int64 core rows, then 12 B per core row.
std::string chunk_ncv_average_path(const std::string& dir, int chunk_id);

/// One chunk's averaged core coordinates, in store row order (3 x n_core).
Eigen::MatrixXf read_chunk_ncv_average(const std::string& dir, int chunk_id,
                                       std::int64_t expected_core);

/// Write it (3 x n_core floats, store row order).
void write_chunk_ncv_average(const std::string& dir, int chunk_id,
                             const Eigen::MatrixXf& averaged);

/// Columns of a one-chunk section's averaged coordinates (`chunk-<id>.ncvavg`,
/// store row order) that make the fast Lab-map sample, in the monolith's
/// processing (spatial) order. `core` and `store_row` are the chunk's `.nbr`
/// row maps in processing order.
std::vector<std::int64_t> one_chunk_lab_sample_columns(
    std::int64_t core_rows, std::int64_t sample_rows,
    const std::vector<std::uint8_t>& core, const std::vector<std::int32_t>& store_row);

/// What the piece-wide colour stage of one piece measured. The Lab map is
/// fitted on a deterministic sample of the piece's core rows (at most
/// kFastNcvLabSample of them); a one-chunk single-section piece samples in the
/// monolith's processing order, a cut piece in the chunks' store order.
/// `sample_rows` is that sample's size.
struct ChunkNcvColorsResult {
    bool skipped = false;      ///< every `.seg` of the piece already had its colours (--resume)
    std::int64_t core_rows = 0;
    std::int64_t sample_rows = 0;
    double fit_seconds = 0.0;
    double write_seconds = 0.0;
    double seconds = 0.0;
};

/// Piece-wide fast colours of `component`: fit the Lab map over the averaged
/// coordinates of every chunk's core rows (the `.ncvavg` files) and write the
/// hex colours into each chunk's `.seg` (idempotent; the `.seg` is replaced by
/// an atomically renamed copy). `model` is the piece's fast NCV model. The stage
/// is skipped when every `.seg` of the piece has the colours (`kSegHasNcv`).
ChunkNcvColorsResult apply_chunk_ncv_colors(const std::string& dir, int section,
                                              const NcvColorModel& model, bool log);

}  // namespace baysor
