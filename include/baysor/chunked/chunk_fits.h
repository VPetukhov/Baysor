#pragma once

// Phase 1 of a chunked section and the shared fits: the k-th neighbour
// distances and the unfiltered graph of every chunk, the exact global
// quantiles from their histograms, the synchronous noise EM over the chunks,
// the section's initial-cell centres, the MRF profile fit, the NCV colour fit
// and the section's shared parameters.
//
// Phase 1 is today's confidence stage up to the fit: for every chunk, the
// k-th neighbour distance of every molecule and the unfiltered neighbour graph
// with its edge lengths, in the chunk's processing (spatial) order, written to
// `chunk-<id>.nbr` next to the chunk so that the EM passes -- and later the
// segmentation -- do not recompute it. The lengths are in the chunk's
// normalised coordinates (the divisor `normalize_points_only` applied),
// i.e. bitwise what the one-chunk section's graph has, together with the factor itself
// so that a reader can put the section's chunks on one scale.
//
// The graph thresholds and the noise model's start quantiles are exact: the
// histograms over the core molecules' distances and the canonical edges' log
// lengths (each undirected edge of the section once: the edge is counted by the
// chunk that owns its smaller input row) are refined to full precision by a
// second look at the bins that hold the quantiles.
//
// The noise model is today's two-component EM over a list of blocks
// (noise_blocks.h): one pass over the chunks per iteration, one global
// M-step. The graph thresholds of the GlobalParams file are the one-chunk section's:
// the long-edge threshold (median + 2 MAD of the log lengths) and the 30 %
// quantile of the kept lengths, in the normalised units of the section's
// `normalization_factor`, so that an injecting run gets the same length in
// micrometres (see global_params.h).

#include "baysor/chunked/chunks.h"
#include "baysor/processing/global_params.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/bbox.h"

#include <Eigen/Sparse>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace baysor {

/// What phase 1 measured for one chunk.
struct ChunkPhase1Info {
    int chunk_id = 0;
    int section = 0;
    int local_id = 0;
    std::int64_t rows = 0;        ///< core + halo molecules in the file
    std::int64_t core_rows = 0;
    std::int64_t edges = 0;       ///< unfiltered undirected edges
    std::int64_t counted_edges = 0;  ///< canonical edges (smaller input row is core)
    int nn_id = 0;
    double normalization_factor = 1.0;  ///< divisor normalize_points_only applied
    BBox box;
    double z_min = 0, z_max = 0;
    bool has_z = false;
    /// Core molecules per prior label (index = label, 0 = unassigned), for the
    /// section's prior-aware n_cells_init.
    std::vector<std::int64_t> prior_counts;
    double seconds = 0;
    /// The duplicate points the confidence stage's jitter moved.
    int jittered_points = 0;
    /// The digest of the `.nbr` file's bytes as written.
    std::uint64_t nbr_digest = 0;
};

/// Paths of the files a chunked run leaves in the store.
std::string chunk_nbr_path(const std::string& dir, int chunk_id);
std::string chunk_confidence_path(const std::string& dir, int chunk_id);
/// The MRF cluster fit's scratch: the per-row gene/confidence input, the
/// probabilities of an iteration and the
/// final cluster label of every row in the store's row order.
std::string chunk_mrf_input_path(const std::string& dir, int chunk_id);
/// The filtered weighted clustering graph of the MRF fit, written once after
/// the quantiles fix the thresholds (`chunk-<id>.mrfg`): the core flags and
/// the fit's compact graph image.
std::string chunk_mrf_fit_graph_path(const std::string& dir, int chunk_id);
/// The noise fit's graph and distances, written once when the fit starts
/// (`chunk-<id>.nzg`): the distances, the core flags, one prior bit per row and
/// the unfiltered graph as a compact image.
std::string chunk_noise_cache_path(const std::string& dir, int chunk_id);
std::string chunk_mrf_probabilities_path(const std::string& dir, int chunk_id);
std::string chunk_labels_path(const std::string& dir, int chunk_id);
/// `centres-<section>.bin` of a shared section with several chunks: the
/// initial cell centres a one-chunk section run of the section places (see
/// `SectionCentre`). A section of one chunk has none (it selects them itself, as
/// a one-chunk section does).
std::string chunk_section_centres_path(const std::string& dir, int section);
/// `<store>/global-params-<section>.json` (the section's parameters).
std::string chunk_section_params_path(const std::string& dir, int section);

/// The chunk's unfiltered graph as phase 1 wrote it, in the chunk's processing
/// order: the confidence adjacency (the one graph stage the run builds). The
/// lengths are in the chunk's normalised units and `normalization_factor` is
/// the divisor they refer to, so a reader applies the section's `GraphParams`
/// with the same ratio the fits use. `IdxT` is the chunk's molecule-ID type
/// (molecule_index.h: one rule on the chunk's core + halo rows); the file was
/// written at it.
template <class IdxT>
struct ChunkEdgeFile {
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int64_t n_edges = 0;
    double normalization_factor = 1.0;
    std::vector<std::uint8_t> core;       ///< 1 = core, processing order
    std::vector<IdxT> src;                ///< edge endpoints, processing order
    std::vector<IdxT> dst;
    std::vector<double> lengths;          ///< chunk-normalised edge lengths
};

/// Read one chunk's unfiltered graph (`ChunkEdgeFile`) from `chunk-<id>.nbr`.
/// Throws on a missing or inconsistent file.
template <class IdxT>
ChunkEdgeFile<IdxT> load_chunk_edge_file(const std::string& dir, int chunk_id);

/// A chunk's rows with its core flags and fitted confidence, in store order
/// (default) or in phase-1 processing order.
struct ChunkProcessingRows {
    MoleculeData data;
    std::vector<std::uint8_t> core;
    std::vector<double> confidence;
};
/// `IdxT` is the chunk's molecule-ID type (the processing order's IDs).
template <class IdxT>
ChunkProcessingRows load_chunk_processing_rows(const ChunkStore& store,
                                               const std::string& dir, int chunk_id,
                                               bool processing_order = true);
/// The `.nbr` row map of one chunk: the core flag and the store row of every
/// row, both in the chunk's processing (spatial) order.
template <class IdxT>
struct ChunkProcessingRowOrder {
    std::vector<std::uint8_t> core;
    std::vector<IdxT> store_row;
};
template <class IdxT>
ChunkProcessingRowOrder<IdxT> load_chunk_processing_row_order(const std::string& dir,
                                                              int chunk_id,
                                                              std::int64_t expected_rows,
                                                              std::int64_t expected_core);
std::vector<double> read_chunk_confidence(const std::string& dir, int chunk_id,
                                          std::int64_t n);

/// The k-th neighbour distance of every row of `chunk-<id>.nbr`, in the
/// chunk's processing order (after the fits' correction of the isolated core
/// molecules).
std::vector<double> chunk_phase1_distances(const std::string& dir, int chunk_id);

/// Phase 1 for `chunk_ids`: write `chunk-<id>.nbr` for every chunk and return
/// what was measured. `nn_id` is the confidence-stage neighbour count
/// (`--confidence-nn-id`); the chunks are processed one at a time, so the peak
/// is one chunk's confidence stage. Throws on store or I/O errors.
std::vector<ChunkPhase1Info> write_chunk_phase1(const std::string& dir,
                                                const std::vector<int>& chunk_ids,
                                                int nn_id);

/// The section's normalisation factor from the chunks' bounding boxes: the
/// divisor the one-chunk section's `normalize_points_only` would apply to the whole
/// section (`1.1 x` the largest side of its bounding box, 1.0 for a point).
double section_normalization_factor(const std::vector<ChunkPhase1Info>& chunks);

/// The exact global quantiles the fits need.
struct ChunkQuantiles {
    double q10 = 0.0;  ///< 10 % of the core molecules' k-th neighbour distances
    double q90 = 0.0;
    /// Long-edge filter threshold (log10 of the section-normalised length).
    double long_edge_threshold_log = 0.0;
    /// 30 % quantile of the kept edges (section-normalised), the segmentation
    /// graph's min_edge_length.
    double min_edge_length = 0.0;
    /// 30 % quantile of the unfiltered edges (section-normalised), the noise
    /// model's graph weight scale.
    double noise_min_edge_length = 0.0;
    double normalization_factor = 1.0;  ///< the section's
    std::int64_t n_distances = 0;
    std::int64_t n_edges = 0;
    std::int64_t n_kept_edges = 0;
    int passes = 0;  ///< reads of the stored values (the histogram and the collect passes)
    double seconds = 0;
};

/// Build the histograms of the phase-1 files and refine every quantile to full
/// precision. Only the core molecules' distances and the canonical edges (each
/// section edge once) count. `section_factor` is the normalisation factor the
/// quantiles are expressed in; the chunk values are multiplied by (chunk
/// factor / section factor), which is exactly 1.0 for a section that fits one
/// chunk.
ChunkQuantiles compute_chunk_quantiles(const std::string& dir,
                                       const std::vector<ChunkPhase1Info>& chunks,
                                       double section_factor);

/// Test-only: write one chunk's compact image (built from a sorted edge list
/// with `src < dst`) as the cache stores it and read it back, comparing the
/// rebuilt image with the writer's bit for bit: the records, every word, every
/// weight and the core flags. `detail` says what differed when the result is
/// false. The edge list must be sorted by (src, dst).
bool graph_image_round_trip_for_tests(std::int64_t n_rows,
                                     const std::vector<std::int32_t>& src,
                                     const std::vector<std::int32_t>& dst,
                                     const std::vector<double>& weights,
                                     std::string* detail = nullptr);

/// The bytes one chunk's EM data takes in the two modes the fill rule counts:
/// `resident_bytes` when the fit keeps it across the iterations (what the
/// budget spends) and `stream_bytes` when one iteration reads it from the
/// files. They differ by the files' headers and by the in-memory form of the
/// cache. Test-only: the residency tests choose their budgets from them.
struct ChunkEmDataBytes {
    std::int64_t resident_bytes = 0;
    std::int64_t stream_bytes = 0;
};
/// Test-only: the MRF fit's compact graph image, core flags, input and
/// resident gene index (`.mrfg` + `.mrf`).
ChunkEmDataBytes mrf_fit_data_bytes(const std::string& dir, int chunk_id,
                                    std::int64_t core_rows, int n_genes);
/// Test-only: the noise fit's graph, distances and masks (`.nzg`).
ChunkEmDataBytes noise_fit_data_bytes(const std::string& dir, int chunk_id);

/// The fitted parameters of one chunk.
struct ChunkFitChunk {
    int chunk_id = 0;
    int section = 0;
    int local_id = 0;
    std::int64_t rows = 0;
    std::int64_t core_rows = 0;
    std::int64_t edges = 0;
    int n_cells_init = 0;
    std::uint64_t nbr_digest = 0;
    std::uint64_t confidence_digest = 0;
    std::uint64_t labels_digest = 0;
    double normalization_factor = 1.0;
};

struct ChunkFitOptions {
    int nn_id = 0;                     ///< confidence-stage neighbour count
    double prior_confidence = 0.0;     ///< the prior-confidence floor (psc)
    int max_iters = 10000;
    double tolerance = 0.005;
    int min_molecules_per_cell = 50;   ///< for n_cells_init
    int min_molecules_per_gene = 1;    ///< recorded in the parameters
    /// The section's model view of its genes (--gene-map, the gene filter):
    /// the MRF and graph clustering and the NCV model read it, and it is stored
    /// with the section's parameters for the chunks. Inactive: the genes.
    GeneView view;
    double scale = -1.0;               ///< the section's scale (store / options)
    std::string scale_std;             ///< the run's scale_std spelling
    int n_cells_init = 0;              ///< --n-cells-init; 0 = infer per section
    /// The MRF cluster fit: method, cluster count and EM controls. A
    /// method other than MRF, or n_clusters <= 1, fits no profiles.
    ClusterMethod cluster_method = ClusterMethod::Mrf;
    int n_clusters = 4;
    double cluster_tolerance = 0.01;
    double cluster_mrf_weight = 1.0;  ///< floor of the neighbour weight (mrf_weight_for_clusters)
    int cluster_max_iters = -1;
    /// The graph clustering options (Louvain/Leiden); one-chunk sections run the
    /// one-chunk section's clustering on the loaded chunk and share its NCV basis.
    double cluster_resolution = 1.0;
    int cluster_graph_k = 15;
    int cluster_spatial_k = 0;
    int cluster_n_dims = 20;
    int cluster_basis_sample_size = 100000;
    /// Today's ICA switch: dense gene-pair matrix and dense whitening up to
    /// this many genes, the sparse matrix and truncated whitening above.
    int dense_whitening_max_genes = 3000;
    /// -1: keep the MRF probabilities in memory when the budget allows, else
    /// one file per chunk; 0: always files; 1: always memory. (The noise
    /// posteriors, 2 B/row, are always in memory.)
    int profile_probabilities_in_memory = -1;
    /// The same decision for the MRF filtered graph and inputs: -1 automatic,
    /// 0 files, 1 resident across the EM iterations.
    int profile_graphs_in_memory = -1;
    /// The same decision for the noise fit's graph and distances: -1
    /// automatic, 0 files, 1 resident across the noise EM iterations.
    int noise_graphs_in_memory = -1;
    /// The run's `--memory-limit` (the default 6 GiB; must be positive). The
    /// EM loops' residency is the fill rule of chunks.h: the probabilities
    /// first, then whole chunks' graphs and inputs (or `.nzg` caches), within
    /// `limit - 0.5 GiB - the retained baseline (3 B per planned core+halo row
    /// of a cut section) - one streamed chunk`. It depends on the limit and the
    /// model alone, so the same plan chooses the same residency on every
    /// machine.
    std::int64_t memory_limit_bytes = std::int64_t{6} << 30;
    /// Keep the MRF probability files after the fit (they are scratch).
    bool keep_probabilities = false;
    /// Fit and store the section's shared NCV colour model (the run did not ask
    /// for --skip-ncv-color).
    bool ncv = true;
    /// `--ncv-method fast`: fit the fast colours' gene vectors, gene
    /// coordinates and the section-wide calibration of T (no anchor UMAP).
    bool ncv_fast = false;
    int ncv_spatial_k = 0;          ///< 0 = the automatic k
    int ncv_basis_sample_size = 100000;
    int ncv_sample_size = 20000;
    int ncv_graph_k = 15;
    int ncv_n_components = 20;
    bool verbose = false;
    bool log = true;
    /// Test-only: when set, the MRF fit appends the profiles it enters every
    /// iteration with (the one-chunk section's `recorded_trajectory`). The fit does
    /// not record or store a trajectory otherwise.
    std::vector<Eigen::MatrixXd>* recorded_trajectory = nullptr;
};

/// One initial cell centre of a section: the molecule's input row and its
/// rank in the one-chunk section's selection (the order of the initial cells).
struct SectionCentre {
    std::int64_t input_row = 0;
    std::int64_t rank = 0;
};

/// The centres of `centres-<section>.bin`, sorted by input row.
std::vector<SectionCentre> read_section_centres(const std::string& path);

/// Result of one profile fit over a list of chunks (shared section or one chunk).
struct ProfileFitResult {
    int iterations = 0;
    bool probabilities_in_memory = true;
    bool graphs_in_memory = true;
    std::int64_t bytes_per_iteration = 0;
    std::int64_t bytes_read = 0;
    std::int64_t bytes_written = 0;
    /// The residency of the loop's graph, input and probability classes (the
    /// fill rule): the budget the limit left after the streamed chunk, how
    /// many chunks' data stayed resident and their bytes (with the resident
    /// probabilities).
    std::int64_t em_budget_bytes = 0;
    int resident_chunks = 0;
    int resident_probability_chunks = 0;
    std::int64_t resident_bytes = 0;
    std::vector<double> max_diffs;
    std::vector<double> change_fracs;
    std::vector<double> above_tol_fracs;
    Eigen::MatrixXd final_exprs;  ///< after the last M-step, no pseudocount
    double tolerance = 0.01;
    int stop_window = 21;
    bool converged = false;
    int iterations_run = 0;
    bool stopped_at_max_iters = false;
    std::map<int, std::uint64_t> labels_digests;
};

struct ChunkSectionFit {
    int section = 0;
    /// The noise fit's residency under the fill rule.
    ChunkEmLoopResidency noise_residency;
    int noise_iterations = 0;
    std::int64_t n_molecules = 0;  ///< core molecules of the section
    int n_cells_init = 0;          ///< the section's
    /// The section's parameters, shared by its chunks.
    GlobalParams params;
    ChunkQuantiles quantiles;
    std::vector<ChunkFitChunk> chunks;
    double phase1_seconds = 0.0;
    double quantiles_seconds = 0.0;
    double fit_seconds = 0.0;
    double profile_seconds = 0.0;
    ProfileFitResult profile;
    /// The section's NCV colour fit (0 when the run skipped it).
    double ncv_seconds = 0.0;
    double ncv_anchor_seconds = 0.0;
    double ncv_basis_seconds = 0.0;
    double ncv_colour_seconds = 0.0;
    int ncv_anchors = 0;
    std::int64_t ncv_candidates = 0;
    bool ncv_fitted = false;
    /// The section has no molecule with confidence >= 0.25: it was skipped, its
    /// molecules are noise and the expensive fits and segmentation are not run.
    bool skipped_no_confident = false;
    /// The optional NCV stage failed (logged as the one-chunk section's optional stage);
    /// the section is segmented without colours and the run exits with code 3.
    bool ncv_failed = false;
    /// The noise fit's I/O: the graph caches, distances and probabilities.
    std::int64_t noise_bytes_per_iteration = 0;
    std::int64_t noise_bytes_read = 0;
    std::string params_path;
    /// The section's initial cell centres (several chunks, shared mode): their
    /// number, the candidates (core molecules with confidence >= 0.25) and the
    /// time of the selection; 0 centres when the chunks select their own.
    std::int64_t centres = 0;
    std::int64_t centre_candidates = 0;
    double centres_seconds = 0.0;
    /// Core molecules whose k-th neighbour distance was beyond their chunk's
    /// halo and was recomputed over the section, and the time it took.
    std::int64_t far_distances = 0;
    double far_seconds = 0.0;
};

/// The dense gene-pair matrix of the ICA start, summed over the core
/// molecules of `chunks` and normalised exactly as today's
/// the dense gene-pair builder does. Throws when the section has more genes than
/// `dense_whitening_max_genes` (use the sparse path of the fit instead). This
/// is the small-gene path of the fit and the single-chunk control's handle on
/// the summed matrix.
Eigen::MatrixXd chunk_gene_pair_matrix_dense(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles, int n_genes, int dense_whitening_max_genes = 3000);

/// The same matrix in today's sparse form (the path for more than
/// `dense_whitening_max_genes` genes), normalised bitwise like
/// the sparse gene-pair builder. Used by the single-chunk control.
Eigen::SparseMatrix<double> chunk_gene_pair_matrix_sparse(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles, int n_genes);

/// Phase 1, the far distances, the exact quantiles, the noise EM, the
/// confidence, the initial cell centres, the MRF profile fit, the NCV colour
/// fit and the parameters of one chunked section. Writes the section's
/// `global-params-<section>.json` into `dir` and the final confidence of every
/// row to `chunk-<id>.conf`.
ChunkSectionFit fit_chunk_section(const std::string& dir, int section,
                                      const ChunkFitOptions& options);

/// `<store>/fits.json`: every section and chunk the fits measured (the fitted
/// model, the quantiles, n_cells_init, the per-chunk core/halo counts and the
/// phase timings).
void write_chunk_fits_json(const std::string& dir, const std::vector<ChunkSectionFit>& fits);


/// The n_cells_init a run computes for a section: the default from the molecule
/// count, then the prior-aware cap of a one-chunk section (2.25 x active prior
/// segments + 2 x unassigned / -m, never below the active segments). Exposed
/// so that a single-chunk control can be compared with a one-chunk section exactly.
int section_n_cells_init(std::int64_t n_molecules,
                       const std::vector<std::int64_t>& prior_counts,
                       int min_molecules_per_cell);

} // namespace baysor
