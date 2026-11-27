#pragma once

// Chunks of a tissue piece ("component") that is larger than a molecule budget.
//
// The plan is a pure function of two 16 µm grids of the piece -- the counts of
// all kept molecules (the mass the budget counts) and the counts of the
// ambient-RNA mask (the signal, used by the seam planner of a later task) --
// and of the budget. It does not depend on the input row order, the thread
// count or the machine. The shape-planned straight cut (S2 of
// notes/limited-memory/chunks/REPORT.md) is the current cut; the cut step is a
// virtual interface so that the edge-weight seam planner can replace it.
//
// Ownership is by 16 µm bin of the chunk label grid (`chunk_of`), like
// `ComponentMap::component_of`. Bins of a component without molecules get the
// label of the nearest occupied bin of the same component (the chunk
// "territory"), so every molecule of the component belongs to exactly one
// chunk. The halo of a chunk is every bin of the same component within the
// Chebyshev dilation radius of its territory (computed conservatively as
// ceil(h / 16) + 1 bins), so a molecule within h of the territory is never
// missed.
//
// The store writes, in one streaming pass over the input, one columnar row per
// core and per halo molecule of every chunk: coordinates, the global gene id of
// the piece, the prior label, the input row number, the core/halo flag and the
// columns the outputs keep (transcript id, confidence, ...). Loading a chunk
// gives a MoleculeData equal to the monolith loader's data restricted to its
// rows: the same gene ids (the whole piece's gene list), prior labels, row
// filters and coordinates.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "baysor/data_loading/components.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/options.h"

namespace baysor {

/// The budgets and geometry of the chunk plan.
struct ChunkParams {
    /// Molecules in a chunk core (T). A component with more molecules is
    /// chunked; a component with at most T runs as today.
    std::int64_t molecule_budget = 16'000'000;
    /// The plan's grid (design §3.3).
    double bin_um = 16.0;
    /// The halo is h = halo_factor x scale; an explicit `halo_um > 0` wins.
    double halo_factor = 6.0;
    double halo_um = -1.0;
    /// Chunks of one piece share their fitted parameters unless this is false
    /// (recorded in the store; the fits are a later task).
    bool shared_parameters = true;
};

/// 16 µm mass and signal grids and the component of every bin. Row-major, x
/// fastest; bin (i, j) is floor(x / bin_um) = origin_x + i.
struct ChunkGrid {
    double bin_um = 16.0;
    std::int64_t origin_x = 0;
    std::int64_t origin_y = 0;
    std::int64_t nx = 0;
    std::int64_t ny = 0;
    std::vector<std::int64_t> mass;       ///< all kept molecules per bin
    std::vector<std::int64_t> signal;     ///< masked molecules per bin
    std::vector<std::int32_t> component;  ///< component of the bin; 0 outside

    std::int64_t n_bins() const { return nx * ny; }
    std::int64_t mass_at(std::int64_t i, std::int64_t j) const {
        return mass[static_cast<std::size_t>(j * nx + i)];
    }
    std::int64_t signal_at(std::int64_t i, std::int64_t j) const {
        return signal[static_cast<std::size_t>(j * nx + i)];
    }
    std::int32_t component_at(std::int64_t i, std::int64_t j) const {
        return component[static_cast<std::size_t>(j * nx + i)];
    }
    std::int64_t index_of(double x, double y) const;
};

/// A region of a component: its occupied bounding box (absolute bins) and its
/// mass/signal/occupied mask, row-major over the box.
struct ChunkRegionView {
    std::int64_t width = 0;   ///< bins along x
    std::int64_t height = 0;  ///< bins along y
    const std::int64_t* mass = nullptr;
    const std::int64_t* signal = nullptr;  ///< null when nothing has a signal
    const std::uint8_t* occupied = nullptr;
    std::int64_t total_mass = 0;
};

/// One cut of a region. For axis 'x' the boundary has one entry per row of the
/// region (the first bin of the right strip); for axis 'y' one entry per
/// column (the first bin of the lower strip), in region-local coordinates.
struct ChunkCut {
    char axis = 'x';
    std::vector<std::int64_t> boundary;
};

/// The replaceable cut step of the planner. `plan_region` returns the cuts that
/// split a region holding `leaves = ceil(mass / T)` leaves into its strips, in
/// order; a cut takes everything before its boundary. The S2 straight cut is
/// `ShapeChunkCutter`; the edge-weight seam planner of the geometry report
/// plugs in as another implementation.
class ChunkCutPlanner {
public:
    virtual ~ChunkCutPlanner() = default;
    virtual std::vector<ChunkCut> plan_region(const ChunkRegionView& region,
                                              std::int64_t leaves) const = 0;
};

/// S2 of notes/limited-memory/chunks/REPORT.md: an aspect-planned guillotine
/// with straight cuts, at least `margin_bins` bins from either end of the
/// region's occupied bounding box.
class ShapeChunkCutter : public ChunkCutPlanner {
public:
    explicit ShapeChunkCutter(int margin_bins) : margin_bins_(margin_bins) {}
    std::vector<ChunkCut> plan_region(const ChunkRegionView& region,
                                      std::int64_t leaves) const override;

private:
    int margin_bins_;
};

/// One chunk of the plan.
struct ChunkInfo {
    int id = 0;            ///< global 1..n_chunks
    int component = 0;     ///< the tissue piece
    int local_id = 0;      ///< 1..n_chunks_of_component (depth-first)
    std::int64_t core_molecules = 0;   ///< grid mass of the territory
    std::int64_t core_bins = 0;
    std::int64_t halo_molecules = 0;   ///< grid mass of the halo bins (upper bound)
    std::int64_t halo_bins = 0;
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;  ///< territory bbox, µm
    std::int64_t predicted_peak_bytes = 0;  ///< filled by predict_chunk_peaks
};

/// The chunk label grid: one label per 16 µm bin (0 outside the chunked
/// components). Like ComponentMap, a coordinate outside the grid maps to the
/// nearest edge bin.
class ChunkMap {
public:
    double base_bin = 16.0;
    std::int64_t origin_x = 0, origin_y = 0;
    std::int64_t nx = 0, ny = 0;
    int n_chunks = 0;
    std::vector<std::int32_t> labels;  ///< row-major, x fastest

    double bin_size() const { return base_bin; }
    /// Chunk of a molecule at (x, y): 1..n_chunks, 0 when the map is empty.
    int chunk_of(double x, double y) const;
    /// The chunk of a bin (0 for an empty bin or an unlabelled one).
    int chunk_at(std::int64_t i, std::int64_t j) const;
    std::string to_json() const;
    static ChunkMap from_json(const std::string& text);
    bool operator==(const ChunkMap& other) const;
};

/// A chunk plan: the grids, the labels, the chunks and the halo of every bin
/// (a chunk id may appear in the halo of several bins; a bin is in the halo of
/// at most one chunk per chunk, i.e. no duplicates).
struct ChunkPlan {
    ChunkParams params;
    double halo_um = 0;
    int halo_bins = 0;    ///< dilation radius, ceil(halo_um / bin_um) + 1
    int margin_bins = 0;  ///< ceil(4 * halo_um / bin_um)
    ChunkGrid grid;
    ChunkMap map;
    std::vector<ChunkInfo> chunks;
    /// CSR over the grid bins: the chunks whose halo covers the bin (excluding
    /// the bin's own chunk).
    std::vector<std::int32_t> halo_offsets;  ///< n_bins + 1
    std::vector<std::int32_t> halo_chunks;
    std::vector<std::string> notes;  ///< unsplittable regions and checks

    std::int64_t total_molecules() const;            ///< all components of the grid
    std::int64_t chunked_molecules() const;          ///< the chunked components
    std::int64_t largest_chunk_molecules() const;    ///< core + halo
    std::size_t n_chunks_of_component(int component) const;
};

/// Plan the chunks of every component that holds more than
/// `params.molecule_budget` molecules. `grid.component` must assign every bin
/// to a component (0 only outside the detection). With `planner == nullptr`
/// the shape-planned straight cut (S2) is used. The halo needs a scale: pass
/// `params.halo_um > 0` or set `params`' `halo_factor` and the resolved scale
/// in `scale`.
ChunkPlan plan_chunks(const ChunkGrid& grid, const ChunkParams& params, double scale,
                      const ChunkCutPlanner* planner = nullptr);

/// True when at least one component of the grid holds more than the budget.
bool chunking_needed(const ChunkGrid& grid, std::int64_t molecule_budget);

/// Fill `predicted_peak_bytes` of every chunk with the resource model's peak of
/// that chunk run alone (core + halo molecules).
void predict_chunk_peaks(ChunkPlan& plan, int n_genes, int n_dims, int n_threads,
                         bool ncv_colors, bool plot, const SegmentationOptions& seg_opts);

/// Build the 16 µm plan grid from the detection: mass from the 16 µm density
/// grid of the same pass, signal from the masked fine grid, component from the
/// detection map.
ChunkGrid chunk_grid_from_detection(const DensityGrid& density16, const FineGrid& fine,
                                    const ComponentDetection& detection);

/// True when the given store directory looks like a chunk store.
bool is_chunk_store(const std::string& dir);

// ============================================================================
// Component tables of a chunked run
// ============================================================================

/// The gene and prior tables of one chunked component, exactly as the
/// monolith loader would build them from the component's rows.
struct ChunkComponentTable {
    int component = 0;
    std::int64_t n_molecules = 0;          ///< grid molecules of the component
    std::vector<std::string> gene_names;   ///< sorted; gene id = index + 1
    std::vector<std::int64_t> gene_counts;
    std::vector<std::string> prior_names;  ///< sorted labels seen by the loader
    /// Atera's packed cell ids, parallel to prior_names (empty for a column
    /// prior of a tabular input).
    std::vector<std::uint64_t> prior_keys;
    std::vector<std::int64_t> prior_counts;
    /// 0 when the label is filtered out by --min-molecules-per-segment.
    std::vector<int> prior_ids;
    double scale = -1;
    double scale_std = -1;
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;
    bool has_prior_column = false;
};

/// Which rows the loader counts for the prior label table: every row that
/// passes the static filters (CSV), or only rows of kept genes (Parquet,
/// Atera). The store reproduces the monolith loader of the input format.
enum class ChunkPriorCount { AllStaticRows, KeptGenes };

struct ChunkTableResult {
    std::vector<ChunkComponentTable> components;
    bool input_has_z = false;
    bool input_has_transcript_id = false;
    bool input_has_confidence = false;
    bool input_has_cluster = false;
    bool input_has_nuclei_probs = false;
    std::int64_t n_rows = 0;  ///< data rows of the input
};

/// The options of a streaming pass over the input for the chunk tables/store.
struct ChunkScanSpec {
    std::string input;
    MoleculeInputOptions molecules;
    PriorInputOptions prior;
    ComponentMap components;
    std::vector<int> chunked_components;  ///< components that need chunks
    int min_molecules_per_segment = 0;
    int min_molecules_per_cell = 3;
    /// Estimate the scale from the prior (column priors only): the radii of the
    /// segment centroids. When false, `table_scale` must be > 0 for the halo.
    bool estimate_scale_from_prior = false;
    double table_scale = -1;  ///< an explicit scale (not estimated)
    bool need_prior_counts = true;
};

/// One scan for the gene tables (and, when needed, the prior centroids) of the
/// chunked components. When the prior table needs the kept genes
/// (`ChunkPriorCount::KeptGenes`) and `--min-molecules-per-gene > 1`, the prior
/// labels are counted in a second pass, once the gene tables are known.
ChunkTableResult scan_chunk_tables(const ChunkScanSpec& spec);

/// The prior-count rule of an input format (CSV counts all static rows, the
/// tabular-native and Atera loaders only rows of kept genes).
ChunkPriorCount chunk_prior_count_rule(const std::string& path,
                                       const PriorInputOptions& prior);

// ============================================================================
// Chunk store
// ============================================================================

/// The header of one chunk file.
struct ChunkFileHeader {
    std::int32_t version = 1;
    std::int32_t record_bytes = 0;
    std::int32_t component = 0;
    std::int32_t chunk_id = 0;
    std::int32_t local_id = 0;
    std::int32_t flags = 0;  ///< ChunkStoreFlags
    std::int64_t n_rows = 0;
    std::int64_t n_core = 0;
    std::int64_t n_input_rows = 0;
};

/// Bit flags shared by every file of a store.
enum ChunkStoreFlags : int {
    kChunkHasZ = 1 << 0,
    kChunkHasPrior = 1 << 1,
    kChunkHasTranscriptId = 1 << 2,
    kChunkHasConfidence = 1 << 3,
    kChunkHasCluster = 1 << 4,
    kChunkHasNucleiProbs = 1 << 5,
};

/// One chunk as the store records it (the plan plus the measured rows).
struct ChunkStoreChunk {
    int id = 0;
    int component = 0;
    int local_id = 0;
    std::int64_t core_rows = 0;
    std::int64_t halo_rows = 0;
    std::int64_t predicted_peak_bytes = 0;
    std::int64_t scratch_bytes = 0;
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;
};

/// One component of the store and its whole-piece gene table.
struct ChunkStoreComponent {
    int id = 0;
    std::int64_t n_molecules = 0;  ///< all molecules of the component
    std::vector<std::string> gene_names;
    std::vector<std::int64_t> gene_counts;
    std::int64_t n_prior_labels = 0;
    double scale = -1;
    double scale_std = -1;
    bool has_prior = false;
    bool is_3d = false;
};

/// chunks.json of a store.
struct ChunkStoreMeta {
    std::int32_t format_version = 1;
    ChunkParams params;
    double halo_um = 0;
    int halo_bins = 0;
    int margin_bins = 0;
    std::int32_t flags = 0;
    bool has_z_column = false;  ///< the record layout has a z field
    bool is_3d = false;         ///< at least one component keeps z
    std::int32_t record_bytes = 0;
    std::int64_t n_molecules = 0;   ///< stored rows (core + halo)
    std::int64_t n_input_rows = 0;  ///< rows of the input table
    std::int64_t scratch_bytes = 0;
    ChunkGrid grid;
    ChunkMap map;
    std::vector<ChunkStoreComponent> components;
    std::vector<ChunkStoreChunk> chunks;
    std::vector<std::string> notes;
};

/// Write the store of `plan` into `dir` (one `chunk-<id>.mol` per chunk plus a
/// `chunks.json`) in one streaming pass over `spec.input`, through bounded
/// per-chunk buffers. The free space is checked first. Existing files of a
/// previous store in `dir` are replaced. Returns the store metadata.
ChunkStoreMeta write_chunk_store(const ChunkPlan& plan, const ChunkScanSpec& spec,
                                 const std::vector<ChunkComponentTable>& tables,
                                 const ChunkTableResult& table_info, const std::string& dir,
                                 std::int64_t buffer_rows = 4096,
                                 std::int64_t max_buffered_rows = 1'000'000);

/// Read access to a written store.
class ChunkStore {
public:
    explicit ChunkStore(const std::string& dir);
    const ChunkStoreMeta& meta() const { return meta_; }
    const std::string& dir() const { return dir_; }
    /// The chunk's rows as a MoleculeData equal to the monolith loader's data
    /// restricted to them.
    MoleculeData load_chunk(int chunk_id) const;
    /// The rows of a chunk with their core/halo flags (true = core).
    void load_flags(int chunk_id, std::vector<std::uint8_t>* core) const;

private:
    std::string dir_;
    ChunkStoreMeta meta_;
};

/// Remove the store files of `dir` (the chunks.json marker and the
/// chunk-*.mol files) when it is a chunk store; leaves other files alone.
void remove_chunk_store(const std::string& dir);

/// The estimated scratch bytes of a plan: every core and halo row of the
/// conservative grid halo at `record_bytes`, plus a header per chunk.
std::int64_t estimated_scratch_bytes(const ChunkPlan& plan, std::int64_t record_bytes);

/// A readable table of the plan for the log and --dry-run.
std::vector<std::string> format_chunk_table(const ChunkPlan& plan);
/// A one-line summary ("78 chunks for 1.08e9 molecules, 8.0-16.0M per core...").
std::string chunk_summary(const ChunkPlan& plan);
/// The chunk block of components.json (empty when the plan has no chunks).
std::string chunks_json(const ChunkPlan& plan, const ChunkStoreMeta* store = nullptr);
/// components.png with the chunk borders and ids (the same image as
/// components_png without a plan).
std::vector<std::uint8_t> chunks_png(const ComponentDetection& det, const ChunkPlan& plan);

} // namespace baysor
