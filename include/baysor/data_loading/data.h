#pragma once

#include <deque>
#include <functional>
#include <memory>
#include <string_view>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <Eigen/Dense>
#include "baysor/utils/options.h"
#include "baysor/data_loading/gene_map.h"

namespace arrow {
class ChunkedArray;
}

namespace baysor {

/// Provenance and effect of the experimental `--gene-map` (all zero/empty
/// without a map).
struct GeneMapInfo {
    std::string path;           ///< map file as given on the command line / config
    std::string sha256;         ///< SHA-256 of the map file
    GeneMapSummary summary;
};

/// Core molecule-level data. Struct-of-arrays layout for cache efficiency.
struct MoleculeData {
    // --- Spatial coordinates ---
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;   // empty if 2D

    // --- Gene identity ---
    // Original genes: the identity every output reports (molecule table,
    // count matrices, reports). Never changed by --gene-map or the gene filter.
    std::vector<int> gene;                      // encoded as integer IDs (1-based, matching Julia convention)
    std::vector<std::string> gene_names;        // gene_names[gene[i]-1] gives the string name

    // --- Segmentation gene view (--gene-map, built-in gene filter) ---
    // The labels the model parts read: BMM composition, noise composition,
    // molecule clustering and NCVs. 1-based into model_gene_names; 0 = missing
    // (NA). Empty without a view: model_genes() then returns `gene`.
    std::vector<int> model_gene;
    std::vector<std::string> model_gene_names;
    GeneMapInfo gene_map;                       // path, hash and counts of the map

    // --- Metadata columns (populated during processing) ---
    std::vector<double> confidence;
    std::vector<int> cluster;                    // MRF cluster assignment
    std::vector<int> prior_segmentation;         // prior segmentation labels (0 = unassigned)

    // --- Source-side transcript metadata (preserved when present, e.g. Xenium) ---
    std::vector<std::uint64_t> source_transcript_id;

    /// 1-based data row of every molecule in the input table, filled by a
    /// chunk store. Empty otherwise.
    std::vector<std::int64_t> input_row;

    std::int64_t n_molecules() const { return static_cast<std::int64_t>(x.size()); }
    bool is_3d() const { return !z.empty(); }
    int n_dims() const { return is_3d() ? 3 : 2; }
    int n_genes() const { return static_cast<int>(gene_names.size()); }

    /// True when a gene view replaced the model's gene labels.
    bool has_gene_map() const { return !model_gene.empty(); }
    /// Per-molecule segmentation gene IDs: the view's labels, the original IDs
    /// without one (1-based, 0 = missing).
    const std::vector<int>& model_genes() const { return model_gene.empty() ? gene : model_gene; }
    /// Names of the model's gene alphabet.
    const std::vector<std::string>& model_gene_name_list() const {
        return model_gene.empty() ? gene_names : model_gene_names;
    }
    /// Number of non-NA segmentation labels (0 = geometry-only model).
    int n_model_genes() const {
        return model_gene.empty() ? n_genes() : static_cast<int>(model_gene_names.size());
    }

    /// Return position data as Eigen matrix (dims x n_molecules), column-major.
    /// Each column is one molecule's coordinates.
    Eigen::MatrixXd position_matrix() const;

    /// Call `f(column)` for every per-molecule column, in this order: x, y, z,
    /// gene, model_gene, confidence, cluster, prior_segmentation,
    /// source_transcript_id, input_row (a column that is not filled is passed
    /// empty).
    template <class F>
    void for_each_column(F&& f) {
        f(x);
        f(y);
        f(z);
        f(gene);
        f(model_gene);
        f(confidence);
        f(cluster);
        f(prior_segmentation);
        f(source_transcript_id);
        f(input_row);
    }
};

/// Load molecule data from CSV, Parquet or a native Atera transcript ZIP.
/// Handles column remapping, read-time molecule filtering, gene encoding and
/// z-column handling. This is the main entry point for transcript/molecule
/// loading of `preview` and `segfree`; a `run` loads through the chunk tables.
/// Validates the columns Baysor uses: invalid rows are dropped with a warning
/// when they are few, and raise InputValidationError when they are many unless
/// opts.ignore_input_errors is set.
MoleculeData load_molecules(
    const std::string& path,
    const MoleculeInputOptions& opts
);

/// Thrown when the input molecule table contains more invalid rows than the
/// accepted threshold. The message names the problems and how to override.
class InputValidationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// The prior label of an Atera packed cell id: the decimal spelling of the
/// signed 64-bit id (adjacent ids above 2^53 stay distinct).
std::string atera_cell_label(std::uint64_t id);

/// Strings numbered in first-seen order. A lookup hashes and compares the
/// string_view without copying it; the stored keys stay valid while the
/// interner lives (they are not moved by `store_`).
class StringInterner {
public:
    int find_or_add(std::string_view s);
    const std::vector<std::string>& names() const { return names_; }
    std::size_t size() const { return names_.size(); }

private:
    std::deque<std::string> store_;  ///< stable storage of the keys
    std::vector<std::string> names_;
    std::unordered_map<std::string_view, int> index_;
};

/// The genes a per-gene molecule census keeps: those with enough molecules and
/// without a name --exclude-genes matches, in name order and numbered 1..N.
/// `counts` is indexed like `names` (the reader's gene indices).
struct KeptGenes {
    std::vector<std::string> names;
    std::vector<std::int64_t> molecules;  ///< molecules of each kept gene
    std::vector<int> id;                  ///< census index -> final id (0: dropped)
    std::int64_t total = 0;               ///< molecules of the kept genes
};
KeptGenes keep_genes(const std::vector<std::int64_t>& counts,
                     const std::vector<std::string>& names, int min_molecules_per_gene,
                     const std::function<bool(const std::string&)>& excluded = {});

/// Build the segmentation gene view from a gene map (see gene_map.h): fills
/// `data.model_gene` / `data.model_gene_names` and `data.gene_map`, leaving
/// `data.gene`, `data.gene_names` and every per-molecule count untouched.
/// Logs the map summary; warns when the map hides every gene.
GeneMapSummary apply_gene_map(MoleculeData& data, const GeneMap& map);

/// Sort the gene names and renumber the IDs (1-based) in that order, dropping
/// the genes with fewer than min_molecules_per_gene molecules (when it is
/// above 1) and their molecules.
void filter_genes_by_count(MoleculeData& data, int min_molecules_per_gene);

/// True for a path the table readers accept: CSV or TSV (plain, .gz or .zst)
/// and Parquet (.parquet, .pq).
bool is_table_path(const std::string& path);

/// The named columns of a CSV or Parquet table, decoded in one pass: only these
/// columns are read (Parquet projects them, CSV decodes only them). Throws when
/// one is absent, naming the columns the table has. A large side table such as
/// a boundary prior is read once instead of once per column.
std::vector<std::shared_ptr<arrow::ChunkedArray>> read_table_columns(
    const std::string& path, const std::vector<std::string>& names);

/// The values of a `read_table_columns` column: as text (any type is spelled;
/// empty for a null) and as numbers (NaN for a null or an unparsable value,
/// anything that is not numeric cast by Arrow).
std::vector<std::string> column_text(const std::shared_ptr<arrow::ChunkedArray>& column);
std::vector<double> column_numbers(const std::shared_ptr<arrow::ChunkedArray>& column,
                                   const std::string& name = "");

// ============================================================================
// One reader for every pass over the input table
// ============================================================================

/// What a pass over a `MoleculeTable` reads besides x, y and the gene (and z
/// and qv when they are present and used).
struct ScanColumns {
    /// A column prior: the column read, with its FOV column and unassigned
    /// label. Empty: no column prior.
    std::string prior_column;
    std::string prior_fov_column;
    std::string prior_unassigned_label = "0";
    /// The optional columns the loader keeps when present (`transcript_id`,
    /// `confidence`, `cluster`). One value that is not a number anywhere in
    /// the file makes the whole column absent (issue #189).
    bool transcript_id = false;
    bool confidence = false;
    bool cluster = false;
    /// A census pass: optional columns whose type already makes them numbers
    /// are not decoded; text-typed ones are, to check their values.
    bool census = false;
};

/// One row of a pass, valid during the callback only. Coordinates are scaled
/// (`coordinate_scale`, `z_coordinate_scale`); z and qv are 0 when absent.
struct TableRow {
    double x = 0;
    double y = 0;
    double z = 0;
    double qv = 0;
    /// 1-based data row of the input table (the validation numbering).
    std::int64_t row = 0;
    /// Index into `MoleculeTable::gene_names()`.
    int gene = 0;
    /// A column prior, combined with its FOV column when one is configured.
    std::string_view prior;
    bool has_prior = false;
    /// Atera's native prior: the packed cell id (UINT64_MAX = unassigned).
    bool has_prior_id = false;
    std::uint64_t prior_id = 0;
    /// An optional column, while it holds only numbers (see ScanColumns). A
    /// null transcript id is UINT64_MAX; a missing confidence is NaN.
    bool has_transcript_id = false;
    std::uint64_t transcript_id = 0;
    bool has_confidence = false;
    double confidence = 0;
    bool has_cluster = false;
    int cluster = 0;
};

/// The optional columns of ScanColumns, for `MoleculeTable::numeric`.
enum class OptionalColumn { TranscriptId, Confidence, Cluster };

/// A molecule table: CSV or TSV (plain, .gz or .zst), Parquet or an Atera
/// transcript store. Every pass reads the rows with the loader's rules: CSV
/// columns are read as text and parsed per value, every row is validated
/// (invalid rows are counted and dropped), the static filters of the options
/// are applied, and optional columns follow the #189 rule. `load_molecules`,
/// the --dry-run and --crop auto passes, the tissue-section detection, the
/// chunk tables and the chunk store all read through it.
class MoleculeTable {
public:
    MoleculeTable(const std::string& path, const MoleculeInputOptions& opts);
    ~MoleculeTable();
    MoleculeTable(const MoleculeTable&) = delete;
    MoleculeTable& operator=(const MoleculeTable&) = delete;

    /// One pass over the rows that survive validation and the static filters.
    /// A required column that is absent throws, naming the columns present.
    void for_each_row(const ScanColumns& columns,
                      const std::function<void(const TableRow&)>& callback);

    /// The gene names seen so far, in first-seen order (the native list for
    /// Atera); indices stay valid across passes.
    const std::vector<std::string>& gene_names() const;
    bool is_csv() const;
    bool is_atera() const;
    /// A z column is read (present and not --force-2d).
    bool has_z() const;
    /// The column is in the file.
    bool has_column(const std::string& name) const;
    /// The optional column is present and every value read so far is a number.
    bool numeric(OptionalColumn column) const;
    /// Data rows in the file, counted by the last pass.
    std::int64_t n_rows() const;
    /// The loader's verdict on the invalid rows of the last pass: throws
    /// InputValidationError when there are too many (unless
    /// --ignore-input-errors) or no data rows; otherwise logs the dropped rows
    /// when `warn` is set.
    void check_input(bool warn) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Whether z varies over the molecules of the kept genes, decided during one
/// pass without holding them (the loader drops a constant z): per gene, its
/// first z and whether another value was seen.
class ZVariation {
public:
    void add(int gene, double z);
    /// `kept(gene)` tells which genes the loader keeps.
    bool varies(const std::function<bool(int)>& kept) const;

private:
    std::vector<double> first_;
    std::vector<signed char> state_;  ///< 0: no row, 1: one value, 2: varies
};

/// Post-filter dataset size, used by `--dry-run` and the resource estimate.
struct DatasetSummary {
    std::int64_t n_molecules = 0;   ///< rows that survive the filters and gene selection
    int n_genes = 0;                ///< genes after --min-molecules-per-gene / --exclude-genes
    int n_model_genes = -1;         ///< non-NA segmentation labels with --gene-map; -1 = no map
    bool has_z = false;             ///< z varies over the kept molecules
    /// Molecule counts of the kept genes (kept order), filled by the density
    /// scan `--dry-run` runs through: the gene shares behind `n_molecules`,
    /// used by the Loom size estimate. Empty when the pass did not count them
    /// (`summarize_dataset`). Sums to `n_molecules`.
    std::vector<std::int64_t> gene_counts;
};

/// Count molecules and genes the way `load_molecules` would, without holding
/// the molecules in memory: one pass that decodes only the columns the filters
/// need. Too many invalid rows throw InputValidationError.
DatasetSummary summarize_dataset(const std::string& path, const MoleculeInputOptions& opts);

/// Predicate for --exclude-genes (comma-separated names with * and ?
/// wildcards): true for the genes `load_molecules` drops.
std::function<bool(const std::string&)> gene_exclusion_predicate(const std::string& exclude_genes);

/// Arrow's default pool is mimalloc in this build; its worker heaps retain
/// freed reader pages (the process baseline of every later stage varies with
/// thread timing). `main` selects the system pool when the user has not set
/// `ARROW_DEFAULT_MEMORY_POOL`, so memory is returned when a pass ends.
void configure_arrow_memory_pool();

/// Hand the memory the input readers freed back to the system: an Arrow pool
/// that keeps freed reader buffers would hold about 0.5 GB after a pass over a
/// 32 M-molecule Parquet file, and a run reads its input before segmenting it,
/// so those buffers would otherwise stay held.
void release_reader_memory();

/// Value kind of a table column, as `peek_table_columns` sees it.
enum class ColumnKind { Integer, Float, String, Other };

struct TableColumn {
    std::string name;
    ColumnKind kind = ColumnKind::Other;
};

/// Column names and kinds of a CSV(.gz) or Parquet table without loading it:
/// the Parquet schema, or the header and first block of a CSV (types inferred
/// from that block).
std::vector<TableColumn> peek_table_columns(const std::string& path);

/// True when the first decoded batch of `column` holds a finite non-integer
/// value (a bounded sample; unparsable values are skipped).
bool column_sample_has_fraction(const std::string& path, const std::string& column);

/// The optional columns a run keeps (`transcript_id`, `confidence`, `cluster`):
/// each is present and its first batch holds only numbers or null markers (the
/// loader's #189 rule ignores a column with a text value whole). A later text
/// value can still make the loader drop it, so a true here can overstate the
/// record of a memory estimate, never understate it.
struct OptionalColumns {
    bool transcript_id = false;
    bool confidence = false;
    bool cluster = false;
};
OptionalColumns probe_optional_columns(const std::string& path);

} // namespace baysor
