#pragma once

// One pair of HTML reports for a run whose tissue pieces are cut into chunks.
//
// The report stage never loads a whole piece. Every chunk leaves a small
// report summary next to its scratch results (`chunk-<id>.report`): the core
// molecules of a deterministic sample (all of them for a one-chunk piece),
// exact counters and, for a one-chunk piece, the final cells. The polygons are
// not in the summary: the finalisation writes them to the `<store>/final/`
// outline sidecar, and the summary only records that the sidecar exists. The
// summaries are merged into the regular ReportInputs of
// reports.h, with `molecule_weight` telling the report how many real molecules
// one sampled row stands for. The convergence traces are per chunk, stored in
// `chunk-<id>.conv`; the report sums them into the run's trace and documents
// that choice.
//
// The report also carries the schematic of the tissue pieces and chunks
// (`components.png`) and a short summary of the split: pieces, chunks, shared
// or independent parameters, the memory limit and the report sample.

#include "baysor/data_loading/chunk_fits.h"
#include "baysor/data_loading/chunk_runner.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/reporting/reports.h"

#include <Eigen/Dense>

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace baysor {

/// One sampled core molecule of a chunk's report summary.
struct ChunkReportMolecule {
    double x = 0, y = 0, z = 0;
    std::int32_t gene = 0;
    float confidence = 0;
    std::int32_t cluster = 0;
    float assignment_confidence = 0;
    std::int32_t prior = 0;
    std::int32_t cell = 0;  ///< final cell id in the piece (0 = noise)
    std::uint32_t ncv_rgb = 0;  ///< packed 0xRRGGBB, 0 = no colour
    std::int64_t input_row = 0;
};

/// One kept final cell of a one-chunk piece (a fallback when the piece's cell
/// table cannot be read).
struct ChunkReportCell {
    std::int32_t id = 0;
    double x = 0, y = 0, z = 0;
    double n = 0, area = 0, elongation = 0, density = 0;
    double purity = 0, assign_conf = 0, avg_confidence = 0, lifespan = 0;
    std::int32_t cluster = 0;
    std::int32_t second_cluster_count = -1;
    std::vector<std::pair<std::int32_t, std::int32_t>> prior_counts;
};

/// One polygon of a kept final cell (x0, y0, x1, y1, ...).
struct ChunkReportPolygon {
    std::int32_t cell = 0;
    std::vector<double> xy;
};

/// A chunk's convergence trace and end-of-run stability.
struct ChunkReportTrace {
    std::vector<std::unordered_map<int, int>> n_components;
    BmmStabilityStats stability;
};

/// A chunk's report summary, written during its finalisation.
struct ChunkReportSummary {
    std::int32_t version = 1;
    std::int32_t chunk_id = 0;
    std::int32_t component = 0;
    std::int32_t local_id = 0;
    std::int32_t flags = 0;
    std::int32_t n_genes = 0;
    bool is_3d = false;
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;
    std::int64_t sample_stride = 1;

    std::vector<std::int64_t> gene_counts;  ///< all core rows
    std::vector<ChunkReportMolecule> molecules;  ///< sample (all for one chunk)
    std::vector<double> distances;  ///< sampled k-th neighbour distances
    double confidence_sum = 0;
    std::int64_t n_min_noise = 0;
    std::int64_t n_noise = 0;
    std::map<int, long long> prior_totals;

    std::vector<std::string> cell_stat_names; ///< column names of `cells`
    std::vector<ChunkReportCell> cells;       ///< one-chunk pieces only
    std::vector<ChunkReportPolygon> polygons; ///< never filled: the outlines are in `final-<id>.outline`
    QcFlagSummary qc;                         ///< one-chunk pieces only
    bool has_qc = false;

    ChunkReportTrace trace;
    bool has_trace = false;

    bool has_cells() const { return (flags & 1) != 0; }
    bool has_polygons() const { return (flags & 2) != 0; }
};

/// `<store>/chunk-<id>.report` and `<store>/chunk-<id>.conv`.
std::string chunk_report_summary_path(const std::string& dir, int chunk_id);
std::string chunk_convergence_path(const std::string& dir, int chunk_id);

/// One chunk's per-gene sums of the projected NCV vectors (`chunk-<id>.ncs`):
/// what the whole-piece gene manifold is built from. Core molecules only, so
/// every molecule counts once across the chunks.
struct ChunkNcvGeneSums {
    int n_components = 0;
    int n_genes = 0;
    std::vector<std::int64_t> molecules;  ///< core molecules per gene
    Eigen::MatrixXd sums;                 ///< n_components x n_genes
};
std::string chunk_ncv_gene_sums_path(const std::string& dir, int chunk_id);
void write_chunk_ncv_gene_sums(const std::string& path, const Eigen::MatrixXd& sums,
                               const std::vector<std::int64_t>& molecules);
ChunkNcvGeneSums read_chunk_ncv_gene_sums(const std::string& path);

/// `<store>/final/final-<id>.outline`: the chunk's kept-cell outlines, a small
/// binary sidecar written by the finalisation for the report summary (the
/// report never parses a whole piece's GeoJSON).
std::string chunk_outline_path(const std::string& dir, int chunk_id);
void write_chunk_outlines(const std::string& path, const PolygonCollection& polygons);
std::vector<ChunkReportPolygon> read_chunk_outlines(const std::string& path);
/// Read the outlines of `path` that intersect one of `windows` into `out`
/// (named `cell_<id + cell_offset>`): the report's streaming outline path, so
/// that a piece with millions of cells never holds more than one polygon.
/// Returns the number of outlines kept.
std::size_t read_chunk_outlines_in_windows(const std::string& path,
                                           const std::vector<BBox>& windows,
                                           std::int64_t cell_offset, PolygonCollection* out);

/// Remove the report summaries, convergence traces and NCV gene sums
/// (`chunk-*.report`, `chunk-*.conv`, `chunk-*.ncs`) of a fresh run.
void remove_chunk_report_files(const std::string& dir);

/// Write/read one chunk summary (`*.report`). The writer is atomic. The
/// reader skips the polygon block unless `with_polygons` is set: the report
/// streams the outline sidecars (`read_chunk_outlines_in_windows`), and the
/// block is empty in a summary written by the current finalisation.
void write_chunk_report_summary(const std::string& path, const ChunkReportSummary& summary);
ChunkReportSummary read_chunk_report_summary(const std::string& path,
                                             bool with_polygons = true);

/// Write/read the convergence sidecar of one chunk (`*.conv`).
void write_chunk_convergence(const std::string& path, const ChunkReportTrace& trace);
bool read_chunk_convergence(const std::string& path, ChunkReportTrace* trace);

/// True when the summary of a chunk keeps the core row with `core_index` (its
/// rank among the chunk's core rows) and `input_row`: every `stride`-th row,
/// and every row listed in `extra_rows` (sorted) whether or not the stride
/// picked it -- the NCV manifold's UMAP sample must survive a one-in-K report
/// sample.
bool report_sample_keeps(std::int64_t core_index, std::int64_t input_row, std::int64_t stride,
                         const std::vector<std::int64_t>* extra_rows);

/// Write a chunk summary from the chunk's files (`.mol`, `.seg`, `.fin`,
/// `.nbr`, `.conv`): the sample is every `sample_stride`-th core row plus the
/// `extra_rows`. Used for every multi-chunk piece (one chunk is in memory at a
/// time).
void write_chunk_report_summary_from_files(const std::string& dir, const ChunkStoreMeta& meta,
                                           const ChunkStoreChunk& chunk,
                                           const ChunkStoreComponent& component,
                                           std::int64_t sample_stride,
                                           const std::vector<std::int64_t>* extra_rows = nullptr);

/// The options of `read_chunk_molecules_in_windows`.
struct ChunkInsetMoleculeOptions {
    /// Maps a chunk's 1-based gene of `component` to the report's 1-based gene
    /// (0 when the report's table does not hold it); the store fallback.
    std::function<int(int component, int gene)> gene_of;
    /// Maps a gene name of a piece's molecule table to the report's 1-based
    /// gene (0 when the report's table does not hold it).
    std::function<int(const std::string&)> gene_of_name;
    int n_report_genes = 0;
    int n_clusters = 0;          ///< molecule clusters of the report
    bool want_ncv = false;       ///< fill `InsetMolecules::ncv_rgb`
    bool want_clusters = false;  ///< fill `InsetMolecules::cluster_rgb`
    std::int64_t window_cap = kInsetWindowMoleculeCap;
};

/// One piece's molecule source for the insets.
struct ChunkInsetMoleculeSource {
    int component = 0;
    /// The piece's merged output table (`molecules.parquet`). Empty, or not a
    /// parquet file, when the insets fall back to the piece's chunk store.
    std::string molecules;
};

/// Fill `out` with every molecule inside the inset windows of a sampled
/// report: each piece's final molecule table, read with the row groups whose
/// x/y statistics meet a window, or the piece's chunk-store rows (`.mol`,
/// `.seg`, `.fin`) when the table is not a parquet file. `drawn` is each
/// window widened by the raster's disc radius; rows in a widened window are
/// kept for the raster, while `windows` (the exact windows) is counted for the
/// caption. At most `window_cap` exact rows of one window are kept
/// (`InsetWindowStats::drawn` says how many), so a pathological window cannot
/// grow the block without bound. Returns the rows kept (`out->x.size()`);
/// `out->windows` gets one entry per window.
std::size_t read_inset_molecules(const std::string& dir, const ChunkStoreMeta& meta,
                                 const std::vector<ChunkInsetMoleculeSource>& sources,
                                 const std::vector<BBox>& windows,
                                 const std::vector<BBox>& drawn,
                                 const ChunkInsetMoleculeOptions& options,
                                 InsetMolecules* out);

/// Write the summary of a one-chunk piece from the data the finalisation
/// already has; the sample is every `sample_stride`-th core molecule plus the
/// `extra_rows`, like a cut piece's, and the cells and polygons are the
/// finalisation's own values.
void write_chunk_report_summary_direct(const std::string& path, int chunk_id, int component,
                                       int local_id, const ChunkStoreComponent& component_meta,
                                       const MoleculeData& data, const ChunkSegFile& seg,
                                       const std::vector<std::int32_t>& fin,
                                       const Eigen::MatrixXd& cell_stats,
                                       const std::vector<std::string>& cell_stat_names,
                                       const PolygonCollection& polygons,
                                       const QcFlagSummary& qc_summary,
                                       const std::vector<double>& distances,
                                       std::int64_t sample_stride,
                                       const std::vector<std::int64_t>* extra_rows);

/// One piece's merged output files, used by the report builder when the
/// summaries do not carry cells (a multi-chunk piece).
struct ChunkReportComponentOutputs {
    int component = 0;
    std::int64_t cell_offset = 0;
    std::string cell_stats;
    std::string polygons_2d;  ///< fallback when the chunk summaries carry no outlines
    std::string molecules;    ///< the piece's merged molecule table (the inset source)
    QcFlagSummary qc;         ///< the piece's QC summary (exact)
};

struct ChunkedReportInputs {
    std::string scratch_dir;
    std::string output_dir;  ///< where components.png lives
    std::vector<ChunkReportComponentOutputs> components;
    std::vector<ChunkComponentFit> fits;  ///< noise model, NCV model, clustering trace
    std::string input_path;
    std::string command;
    std::vector<StainImageSpec> stains;
    double scale = -1.0;
    std::string scale_std;
    int min_molecules_per_cell = 3;
    int confidence_nn_id = 0;
    bool shared_parameters = true;
    std::int64_t memory_limit = 0;
    /// The run's true process peak (the report states it; 0 = unknown).
    std::int64_t peak_rss_bytes = 0;
    std::int64_t sample_stride = 1;
    PolygonStyle polygon_style = PolygonStyle::Legacy;
    std::vector<std::string> notes;
    ReportSettings settings;
};

struct ChunkedReportOutputs {
    std::string html;  ///< the run's one tabbed report
    double seconds = 0.0;
    std::size_t sample_rows = 0;
    std::int64_t total_molecules = 0;
    double molecule_weight = 1.0;
};

/// Build the whole-run report from the per-chunk summaries: the ui-v2 page
/// with a *Split run* section (the pieces/chunks schematic and table), the
/// whole-piece gene manifold accumulated over the chunks, and the shared MRF
/// fit's quantile stop chart.
ChunkedReportOutputs generate_chunked_reports(const ChunkedReportInputs& inputs);

}  // namespace baysor
