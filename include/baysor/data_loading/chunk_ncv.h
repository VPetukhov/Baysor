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

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

struct ChunkNcvOptions {
    bool enabled = true;
    /// 0: today's automatic k, max(min(genes / 10, 400), min_molecules).
    int spatial_k = 0;
    int min_molecules_per_cell = 3;
    int basis_sample_size = 100000;
    int sample_size = 20000;
    int seed = 42;
    int n_pca_dims = 10;
    int graph_k = 15;
    int n_components = 20;
    /// Fit and store the 2D report UMAP of the anchors (the HTML report needs
    /// it; the colour fit itself does not).
    bool report_umap = true;
    bool log = true;
};

struct ChunkNcvFitResult {
    NcvColorModel model;
    int spatial_k = 0;
    int n_anchors = 0;
    int n_candidates = 0;
    double chosen_threshold = 0.95;
    double distance_floor = 0.0;
    double anchors_seconds = 0.0;
    double basis_seconds = 0.0;
    double colour_seconds = 0.0;
    double seconds = 0.0;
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

}  // namespace baysor
