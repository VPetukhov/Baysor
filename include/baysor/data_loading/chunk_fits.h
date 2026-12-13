#pragma once

// Phase 1 of a chunked piece and the shared fits: the k-th neighbour
// distances and the unfiltered graph of every chunk, the exact global
// quantiles from their histograms, the synchronous noise EM over the chunks,
// the piece's initial-cell centres, the MRF profile fit, the NCV colour fit
// and the piece's shared parameters.
//
// Phase 1 is today's confidence stage up to the fit: for every chunk, the
// k-th neighbour distance of every molecule and the unfiltered neighbour graph
// with its edge lengths, in the chunk's processing (spatial) order, written to
// `chunk-<id>.nbr` next to the chunk so that the EM passes -- and later the
// segmentation -- do not recompute it. The lengths are in the chunk's
// normalised coordinates (the divisor `normalize_points_inplace` applied),
// i.e. bitwise what the monolith's graph has, together with the factor itself
// so that a reader can put the piece's chunks on one scale.
//
// The graph thresholds and the noise model's start quantiles are exact: the
// histograms over the core molecules' distances and the canonical edges' log
// lengths (each undirected edge of the piece once: the edge is counted by the
// chunk that owns its smaller input row) are refined to full precision by a
// second look at the bins that hold the quantiles.
//
// The noise model is today's two-component EM over a list of blocks
// (noise_blocks.h): one pass over the chunks per iteration, one global
// M-step. The graph thresholds of the GlobalParams file are the monolith's:
// the long-edge threshold (median + 2 MAD of the log lengths) and the 30 %
// quantile of the kept lengths, in the normalised units of the piece's
// `normalization_factor`, so that an injecting run gets the same length in
// micrometres (see global_params.h).

#include "baysor/data_loading/chunks.h"
#include "baysor/processing/global_params.h"
#include "baysor/utils/resource_estimate.h"

#include <Eigen/Sparse>

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

/// What phase 1 measured for one chunk.
struct ChunkPhase1Info {
    int chunk_id = 0;
    int component = 0;
    int local_id = 0;
    std::int64_t rows = 0;        ///< core + halo molecules in the file
    std::int64_t core_rows = 0;
    std::int64_t edges = 0;       ///< unfiltered undirected edges
    std::int64_t counted_edges = 0;  ///< canonical edges (smaller input row is core)
    int nn_id = 0;
    double normalization_factor = 1.0;  ///< divisor normalize_points_inplace applied
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;
    double z_min = 0, z_max = 0;
    bool has_z = false;
    /// Core molecules per prior label (index = label, 0 = unassigned), for the
    /// piece's prior-aware n_cells_init.
    std::vector<std::int64_t> prior_counts;
    double seconds = 0;
    /// Phase-1 sub-timers: the normalization and duplicate search shared by
    /// the two adjacencies, the confidence stage's graph, the graph stage's
    /// recomputation (0 when no point was jittered) and the number of jittered
    /// points.
    double prepare_seconds = 0;
    double confidence_adjacency_seconds = 0;
    double graph_adjacency_seconds = 0;
    int jittered_points = 0;
    /// Set on a copy by `compute_chunk_quantiles`: measure this chunk's edge
    /// lengths on its second adjacency (`.mgraph`) instead of `.nbr`.
    bool clustering_graph = false;
};

/// Paths of the files a chunked run leaves in the store.
std::string chunk_nbr_path(const std::string& dir, int chunk_id);
std::string chunk_confidence_path(const std::string& dir, int chunk_id);
std::string chunk_probabilities_path(const std::string& dir, int chunk_id);
/// The MRF cluster fit's scratch: the per-row gene/confidence input, the
/// probabilities of an iteration (never the noise fit's `.probs`) and the
/// final cluster label of every row in the store's row order.
std::string chunk_mrf_input_path(const std::string& dir, int chunk_id);
std::string chunk_mrf_graph_path(const std::string& dir, int chunk_id);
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
/// `centres-<component>.bin` of a shared piece with several chunks: the
/// initial cell centres a monolith run of the piece places (see
/// `PieceCentre`). A piece of one chunk has none (it selects them itself, as
/// the monolith does).
std::string chunk_component_centres_path(const std::string& dir, int component);
/// `<store>/global-params-<component>.json` (the piece's parameters).
std::string chunk_component_params_path(const std::string& dir, int component);
/// `<store>/chunk-<id>.params.json` (a chunk's own parameters, independent mode).
std::string chunk_params_path(const std::string& dir, int chunk_id);

/// The chunk's unfiltered graph as phase 1 wrote it, in the chunk's processing
/// order: the second (clustering) adjacency when phase 1 wrote one (the input
/// has duplicate coordinates), the confidence adjacency otherwise. The lengths
/// are in the chunk's normalised units and `normalization_factor` is the
/// divisor they refer to, so a reader applies the piece's `GraphParams` with
/// the same ratio the fits use.
struct ChunkEdgeFile {
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int64_t n_edges = 0;
    double normalization_factor = 1.0;
    bool second_graph = false;            ///< `.mgraph` was used
    std::vector<std::uint8_t> core;       ///< 1 = core, processing order
    std::vector<std::int32_t> src;        ///< edge endpoints, processing order
    std::vector<std::int32_t> dst;
    std::vector<double> lengths;          ///< chunk-normalised edge lengths
};

/// Read `load_chunk_edge_file`'s inputs from `chunk-<id>.nbr` and, when it
/// exists, `chunk-<id>.mgraph`. Throws on a missing or inconsistent file.
ChunkEdgeFile load_chunk_edge_file(const std::string& dir, int chunk_id);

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

/// The piece's normalisation factor from the chunks' bounding boxes: the
/// divisor the monolith's `normalize_points_inplace` would apply to the whole
/// piece (`1.1 x` the largest side of its bounding box, 1.0 for a point).
double piece_normalization_factor(const std::vector<ChunkPhase1Info>& chunks);

/// The exact global quantiles the fits need.
struct ChunkQuantiles {
    double q10 = 0.0;  ///< 10 % of the core molecules' k-th neighbour distances
    double q90 = 0.0;
    /// Long-edge filter threshold (log10 of the piece-normalised length).
    double long_edge_threshold_log = 0.0;
    /// 30 % quantile of the kept edges (piece-normalised), the segmentation
    /// graph's min_edge_length.
    double min_edge_length = 0.0;
    /// The same two thresholds measured on the graph the segmentation uses
    /// (the second adjacency of a chunk with duplicate points, which is the
    /// graph the monolith records them on); equal to the two above when no
    /// chunk of the piece has one. The fit graphs that read `.mgraph` and the
    /// piece's `GraphParams` use these.
    double clustering_long_edge_threshold_log = 0.0;
    double clustering_min_edge_length = 0.0;
    /// 30 % quantile of the unfiltered edges (piece-normalised), the noise
    /// model's graph weight scale.
    double noise_min_edge_length = 0.0;
    double normalization_factor = 1.0;  ///< the piece's
    std::int64_t n_distances = 0;
    std::int64_t n_edges = 0;
    std::int64_t n_kept_edges = 0;
    int passes = 0;  ///< reads of the stored values (histogram + refinements)
    double seconds = 0;
};

/// Build the histograms of the phase-1 files and refine every quantile to full
/// precision. With `all_rows_core` (the independent mode) every molecule and
/// every edge of every chunk counts; otherwise only the core molecules'
/// distances and the canonical edges (each piece edge once). `piece_factor`
/// is the normalisation factor the quantiles are expressed in; the chunk
/// values are multiplied by (chunk factor / piece factor), which is exactly
/// 1.0 for a piece that fits one chunk.
ChunkQuantiles compute_chunk_quantiles(const std::string& dir,
                                       const std::vector<ChunkPhase1Info>& chunks,
                                       double piece_factor, bool all_rows_core);

/// Test-only: the refinement path's quantiles (the fallback of
/// `compute_chunk_quantiles` when the fast path cannot certify a value), so a
/// test can compare the two paths on the same phase-1 files.
ChunkQuantiles compute_chunk_quantiles_refined_for_tests(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks, double piece_factor,
    bool all_rows_core);

/// Test-only: set the refinement collect cap (a refinement bin with at most
/// this many values is collected directly instead of narrowed) and return
/// the previous cap. Pass 0 to restore the production cap. Forces narrow
/// mode on small value sets in the quantile tests.
std::int64_t set_collect_cap_for_tests(std::int64_t cap);

/// Test-only: check a chunk's `.mrfg` image cache against the CSR the
/// standard builder makes from the same filtered edge list. The graph's
/// offsets, neighbour ids and weights must be bitwise equal; `detail` says
/// what differed when the result is false.
bool mrf_fit_graph_matches_reference(const std::string& dir, const ChunkPhase1Info& info,
                                     const ChunkQuantiles& quantiles, bool second_graph,
                                     std::string* detail = nullptr);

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
/// The MRF fit's compact graph image, core flags and input (`.mrfg` + `.mrf`).
ChunkEmDataBytes mrf_fit_data_bytes(const std::string& dir, int chunk_id);
/// The noise fit's graph, distances and masks (`.nzg`).
ChunkEmDataBytes noise_fit_data_bytes(const std::string& dir, int chunk_id);

/// The fitted parameters of one chunk.
struct ChunkFitChunk {
    int chunk_id = 0;
    int component = 0;
    int local_id = 0;
    std::int64_t rows = 0;
    std::int64_t core_rows = 0;
    std::int64_t edges = 0;
    int n_cells_init = 0;
    int iterations = 0;
    int profile_iterations = 0;  ///< MRF EM iterations of the piece/chunk
    double normalization_factor = 1.0;
    NoiseParams noise;
};

struct ChunkFitOptions {
    int nn_id = 0;                     ///< confidence-stage neighbour count
    double prior_confidence = 0.0;     ///< the prior-confidence floor (psc)
    int max_iters = 10000;
    double tolerance = 0.005;
    int min_molecules_per_cell = 50;   ///< for n_cells_init
    int min_molecules_per_gene = 1;    ///< recorded in the parameters
    double scale = -1.0;               ///< the piece's scale (store / options)
    std::string scale_std;             ///< the run's scale_std spelling
    int n_cells_init = 0;              ///< --n-cells-init; 0 = infer per piece
    bool shared = true;                ///< shared parameters over the piece
    /// The MRF cluster fit: today's method, cluster count and EM controls. A
    /// method other than MRF, or n_clusters <= 1, fits no profiles.
    ClusterMethod cluster_method = ClusterMethod::Mrf;
    int n_clusters = 4;
    double cluster_tolerance = 0.01;
    double cluster_mrf_weight = 1.0;
    int cluster_max_iters = -1;
    /// Today's ICA switch: dense gene-pair matrix and dense whitening up to
    /// this many genes, the sparse matrix and truncated whitening above.
    int dense_whitening_max_genes = 3000;
    /// -1: keep the probabilities in memory when the budget allows, else one
    /// file per chunk; 0: always files; 1: always memory.
    int probabilities_in_memory = -1;
    /// The same decision for the MRF probabilities.
    int profile_probabilities_in_memory = -1;
    /// The same decision for the MRF filtered graph and inputs: -1 automatic,
    /// 0 files, 1 resident across the EM iterations.
    int profile_graphs_in_memory = -1;
    /// The same decision for the noise fit's graph and distances: -1
    /// automatic, 0 files, 1 resident across the noise EM iterations.
    int noise_graphs_in_memory = -1;
    /// Bytes that must stay free for the rest of the fit when deciding.
    std::int64_t memory_reserve_bytes = 0;
    /// The run's `--memory-limit` (0 = none). With a limit the EM loops'
    /// residency is the fill rule of chunks.h: the probabilities first, then
    /// whole chunks' graphs and inputs (or `.nzg` caches), within `limit - 0.5
    /// GiB - one streamed chunk`. It depends on the limit and the model alone,
    /// so the same plan chooses the same residency on every machine; without a
    /// limit the historical all-or-nothing fallback uses half of the memory
    /// available.
    std::int64_t memory_limit_bytes = 0;
    /// Keep the E-step probability files after the fit (they are scratch).
    bool keep_probabilities = false;
    /// Fit and store the piece's shared NCV colour model (the run did not ask
    /// for --skip-ncv-color).
    bool ncv = true;
    /// `--ncv-method fast`: fit the fast colours' gene vectors, gene
    /// coordinates and the piece-wide calibration of T (no anchor UMAP).
    bool ncv_fast = false;
    int ncv_spatial_k = 0;          ///< 0 = today's automatic k
    int ncv_basis_sample_size = 100000;
    int ncv_sample_size = 20000;
    int ncv_graph_k = 15;
    int ncv_n_components = 20;
    bool verbose = false;
    bool log = true;
};

/// One initial cell centre of a piece: the molecule's input row and its
/// rank in the monolith's selection (the order of the initial cells).
struct PieceCentre {
    std::int64_t input_row = 0;
    std::int64_t rank = 0;
};

/// The centres of `centres-<component>.bin`, sorted by input row.
std::vector<PieceCentre> read_piece_centres(const std::string& path);

struct ChunkComponentFit {
    int component = 0;
    bool shared = true;
    bool probabilities_in_memory = true;
    /// The noise fit's graph and distances stayed resident across its
    /// iterations (otherwise one `.nzg` read per chunk per iteration).
    bool noise_graphs_in_memory = true;
    /// The noise fit's residency under the fill rule: the budget the limit
    /// left after one streamed chunk, how many chunks' posteriors and `.nzg`
    /// caches stayed resident and their bytes (with the posteriors).
    std::int64_t noise_em_budget_bytes = 0;
    int noise_resident_chunks = 0;
    int noise_resident_probability_chunks = 0;
    std::int64_t noise_resident_bytes = 0;
    std::int64_t n_molecules = 0;  ///< core molecules of the piece
    int n_cells_init = 0;          ///< the piece's
    /// The piece's parameters in the shared mode; empty in the independent
    /// mode (every chunk has its own, see `chunks`).
    GlobalParams params;
    ChunkQuantiles quantiles;
    std::vector<ChunkFitChunk> chunks;
    double phase1_seconds = 0.0;
    double quantiles_seconds = 0.0;
    double fit_seconds = 0.0;
    double profile_seconds = 0.0;
    bool profile_probabilities_in_memory = true;
    bool profile_graphs_in_memory = true;
    int profile_iterations = 0;
    /// The MRF fit's residency under the fill rule (see the noise fields).
    std::int64_t profile_em_budget_bytes = 0;
    int profile_resident_chunks = 0;
    int profile_resident_probability_chunks = 0;
    std::int64_t profile_resident_bytes = 0;
    /// The MRF EM's convergence trace (max probability difference and the
    /// fraction of molecules changed per iteration), for the HTML report.
    std::vector<double> profile_max_diffs;
    std::vector<double> profile_change_fracs;
    /// Per MRF iteration: share of core molecules whose confidence-weighted
    /// probability change reached `cluster_tolerance` (the stop statistic).
    std::vector<double> profile_above_tol_fracs;
    /// The stop rule of that loop, for the report's caption: the tolerance,
    /// the 0.1 % / 21-iteration quantile window, whether the rule fired, the
    /// iterations run and whether the iteration cap ended it.
    double profile_stop_tolerance = 0.01;
    int profile_stop_window = 21;
    bool profile_converged = false;
    int profile_stop_iteration = 0;
    bool profile_stopped_at_max_iters = false;
    /// The final P(gene | cluster) profiles (n_clusters x n_genes) of the
    /// shared MRF fit: the gene manifold colours genes by their arg max.
    Eigen::MatrixXd profile_final;
    /// The piece's NCV colour fit (0 when the run skipped it).
    double ncv_seconds = 0.0;
    double ncv_anchor_seconds = 0.0;
    double ncv_basis_seconds = 0.0;
    double ncv_colour_seconds = 0.0;
    int ncv_anchors = 0;
    std::int64_t ncv_candidates = 0;
    bool ncv_fitted = false;
    /// The MRF fit's I/O: bytes read and written in one pass over the chunks
    /// (the graph, the inputs and the probabilities), and the totals.
    std::int64_t profile_bytes_per_iteration = 0;
    std::int64_t profile_bytes_read = 0;
    std::int64_t profile_bytes_written = 0;
    /// The noise fit's I/O: the same, over its graph caches, distances and
    /// probabilities.
    std::int64_t noise_bytes_per_iteration = 0;
    std::int64_t noise_bytes_read = 0;
    std::int64_t noise_bytes_written = 0;
    std::string params_path;
    /// The piece's initial cell centres (several chunks, shared mode): their
    /// number, the candidates (core molecules with confidence >= 0.25) and the
    /// time of the selection; 0 centres when the chunks select their own.
    std::int64_t centres = 0;
    std::int64_t centre_candidates = 0;
    double centres_seconds = 0.0;
    /// Core molecules whose k-th neighbour distance was beyond their chunk's
    /// halo and was recomputed over the piece, and the time it took.
    std::int64_t far_distances = 0;
    double far_seconds = 0.0;
};

/// The dense gene-pair matrix of the ICA start, summed over the core
/// molecules of `chunks` and normalised exactly as today's
/// pairwise_gene_spatial_cor() does. Throws when the piece has more genes than
/// `dense_whitening_max_genes` (use the sparse path of the fit instead). This
/// is the small-gene path of the fit and the single-chunk control's handle on
/// the summed matrix.
Eigen::MatrixXd chunk_gene_pair_matrix_dense(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles, int dense_whitening_max_genes = 3000);

/// The same matrix in today's sparse form (the path for more than
/// `dense_whitening_max_genes` genes), normalised bitwise like
/// sparse_gene_spatial_cor(). Used by the single-chunk control.
Eigen::SparseMatrix<double> chunk_gene_pair_matrix_sparse(
    const std::string& dir, const std::vector<ChunkPhase1Info>& chunks,
    const ChunkQuantiles& quantiles);

/// Phase 1, the far distances, the exact quantiles, the noise EM, the
/// confidence, the initial cell centres, the MRF profile fit, the NCV colour
/// fit and the parameters of one chunked component. Writes
/// `global-params-<component>.json` (shared mode) or `chunk-<id>.params.json`
/// per chunk (independent mode) into `dir`, and the final confidence of every
/// row to `chunk-<id>.conf`.
ChunkComponentFit fit_chunk_component(const std::string& dir, int component,
                                      const ChunkFitOptions& options);

/// `<store>/fits.json`: every piece and chunk the fits measured (the fitted
/// model, the quantiles, n_cells_init, the per-chunk core/halo counts and the
/// phase timings).
void write_chunk_fits_json(const std::string& dir, const std::vector<ChunkComponentFit>& fits);

/// Remove the fit scratch and the fitted parameters of a store: every
/// `chunk-*` file with the extension `.nbr`, `.probs`, `.conf`, `.mrf`,
/// `.mgraph`, `.mrfg`, `.nzg`, `.mrfprobs`, `.labels` or `.centre-keys`, every
/// `chunk-*.params.*`, every `global-params-*` and `centres-*.bin`, and
/// `fits.json`; the store's own `chunk-*.mol` and `chunks.json` are left to
/// remove_chunk_store(). Used when a run discards its scratch.
void remove_chunk_fit_files(const std::string& dir);

/// Whether a fit without `--memory-limit` keeps its per-row intermediate (the
/// posteriors, the MRF probabilities, a graph cache) in memory or in files.
/// `mode` is the option: 1 always memory, 0 always files, -1 automatic. This is
/// the fallback of a run with no limit (only `--chunk-size`): the automatic
/// mode keeps the resident data when it fits in half of what the machine has
/// available, so it is not deterministic across machines -- a run with
/// `--memory-limit` uses the fill rule of chunks.h instead and depends on the
/// plan and the limit alone. `budget_override` exists for the tests.
bool decide_probabilities_in_memory(int mode, std::int64_t bytes, std::int64_t reserve,
                                    std::int64_t memory_limit,
                                    const MemoryBudget* budget_override = nullptr);

/// The n_cells_init a run computes for a piece: the default from the molecule
/// count, then the prior-aware cap of the monolith (2.25 x active prior
/// segments + 2 x unassigned / -m, never below the active segments). Exposed
/// so that a single-chunk control can be compared with the monolith exactly.
int piece_n_cells_init(std::int64_t n_molecules,
                       const std::vector<std::int64_t>& prior_counts,
                       int min_molecules_per_cell);

} // namespace baysor
