#pragma once

#include <functional>
#include <string>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <Eigen/Dense>
#include "baysor/utils/options.h"
#include "baysor/data_loading/gene_map.h"

namespace baysor {

/// Provenance and effect of the experimental `--gene-map` (all zero/empty
/// without a map).
struct GeneMapInfo {
    std::string path;           ///< map file as given on the command line / config
    std::string sha256;         ///< SHA-256 of the map file
    GeneMapSummary summary;
};

/// Core molecule-level data. Struct-of-arrays layout for cache efficiency.
/// Replaces Julia's df_spatial DataFrame.
struct MoleculeData {
    // --- Spatial coordinates ---
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;   // empty if 2D

    // --- Gene identity ---
    // Original genes: the identity every output reports (molecule table,
    // count matrices, reports). Never changed by --gene-map.
    std::vector<int> gene;                      // encoded as integer IDs (1-based, matching Julia convention)
    std::vector<std::string> gene_names;        // gene_names[gene[i]-1] gives the string name

    // --- Segmentation gene view (experimental --gene-map) ---
    // Reduced labels used by every model part: BMM composition, noise
    // composition, molecule clustering (ICA/MRF/Louvain), NCVs and their
    // colours, the default composition_neighborhood and the cell-type
    // compatibility prior. 1-based into model_gene_names; 0 = missing (NA).
    // Empty without a map: model_genes() then returns `gene`, i.e. the model
    // sees the original genes.
    std::vector<int> model_gene;
    std::vector<std::string> model_gene_names;
    GeneMapInfo gene_map;                       // path, hash and counts of the map

    // --- Metadata columns (populated during processing) ---
    std::vector<double> confidence;
    std::vector<int> cluster;                    // MRF cluster assignment
    std::vector<int> prior_segmentation;         // prior segmentation labels (0 = unassigned)
    // Distinct assigned values of an input prior column before the
    // min_molecules_per_segment filter (-1: no column prior). The built-in
    // gene filter's depth estimate counts prior units like the reference
    // implementation does, on the raw column.
    int n_prior_units_input = -1;
    std::vector<double> nuclei_probs;

    // --- Source-side transcript metadata (preserved when present, e.g. Xenium) ---
    std::vector<std::uint64_t> source_transcript_id;

    // --- Extra string columns from input (preserved for output) ---
    // Column name -> values. Only populated if the input had extra columns we want to keep.
    // Omitted for now; can add later if needed.

    int n_molecules() const { return static_cast<int>(x.size()); }
    bool is_3d() const { return !z.empty(); }
    int n_dims() const { return is_3d() ? 3 : 2; }
    int n_genes() const { return static_cast<int>(gene_names.size()); }

    /// True when --gene-map replaced the model's gene labels.
    bool has_gene_map() const { return !model_gene.empty(); }
    /// Per-molecule segmentation gene IDs: reduced labels with a map, the
    /// original IDs otherwise (1-based, 0 = missing).
    const std::vector<int>& model_genes() const { return model_gene.empty() ? gene : model_gene; }
    /// Per-molecule labels of the model's gene alphabet: metagene names with a
    /// map, the original names otherwise.
    const std::vector<std::string>& model_gene_name_list() const {
        return model_gene.empty() ? gene_names : model_gene_names;
    }
    /// Number of non-NA segmentation labels (0 = geometry-only model).
    int n_model_genes() const { return model_gene.empty() ? n_genes() : static_cast<int>(model_gene_names.size()); }

    /// Return position data as Eigen matrix (dims x n_molecules), column-major.
    /// Each column is one molecule's coordinates.
    Eigen::MatrixXd position_matrix() const;
};

/// Load molecule data from CSV or Parquet file.
/// Handles column remapping, read-time molecule filtering, gene encoding,
/// optional fused prior-column loading, and z-column handling.
/// This is the main entry point for transcript/molecule loading.
/// Validates the columns Baysor uses: invalid rows are dropped with a warning
/// when they are few, and raise InputValidationError when they are many unless
/// opts.ignore_input_errors is set.
MoleculeData load_molecules(
    const std::string& path,
    const MoleculeInputOptions& opts,
    const PriorInputOptions& prior_opts = PriorInputOptions{}
);

/// Thrown when the input molecule table contains more invalid rows than the
/// accepted threshold. The message names the problems and how to override.
class InputValidationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Internal: read a tabular file (CSV or Parquet) into raw column vectors.
/// Returns columns as named vectors. Detects format by file extension.
struct RawTableData {
    std::vector<double> x, y, z;       // z may be empty
    std::vector<std::string> gene_str; // raw gene strings
    bool has_z = false;
};
RawTableData read_tabular_file(const std::string& path, const MoleculeInputOptions& opts);

/// Encode gene name strings to integer IDs (1-based).
/// Sorts unique names alphabetically, assigns 1..N.
/// Populates data.gene and data.gene_names.
void encode_genes(MoleculeData& data, const std::vector<std::string>& gene_strings);

/// Build the segmentation gene view from a gene map (see gene_map.h): fills
/// `data.model_gene` / `data.model_gene_names` and `data.gene_map`, leaving
/// `data.gene`, `data.gene_names` and every per-molecule count untouched.
/// Logs the map summary; warns when the map hides every gene.
GeneMapSummary apply_gene_map(MoleculeData& data, const GeneMap& map);

/// Filter genes with fewer than min_molecules_per_gene total molecules.
/// Removes molecules of rare genes and re-encodes gene IDs.
void filter_genes_by_count(MoleculeData& data, int min_molecules_per_gene);

/// Filter genes matching any of the given patterns (supports * and ? wildcards).
/// Removes matching molecules and re-encodes gene IDs.
void filter_genes_by_pattern(MoleculeData& data, const std::vector<std::string>& patterns);

/// Read a string column from a CSV or Parquet file by name.
/// Used for loading prior segmentation from a column in the molecule file.
std::vector<std::string> read_string_column(const std::string& path, const std::string& col_name);

// ============================================================================
// Cheap passes over the input (resource estimate, --dry-run, --crop auto)
// ============================================================================

/// One row of the cheap scan. `gene` points into the Arrow batch that is alive
/// only during the callback.
struct ScannedRow {
    double x = 0;
    double y = 0;
    double z = 0;
    double qv = 0;
    bool has_z = false;
    bool has_qv = false;
    std::string gene;
};

/// Stream x, y, z (when present), gene and qv (only when a quality filter is
/// active) through a callback, applying the same static row filters as
/// `load_molecules`: non-finite coordinates and rows outside --min-qv / the
/// coordinate bounds are skipped. Rows with an empty gene name are passed
/// through; the caller decides what to do with them.
///
/// Nothing is materialised per molecule, so this is cheap enough for the
/// Parquet row count metadatum plus one decoded column to be the whole cost of
/// `baysor run --dry-run` on a whole slide.
/// `rows_out`, when given, receives the number of data rows in the file (from
/// the Parquet footer, or counted while streaming a CSV).
void scan_dataset(const std::string& path, const MoleculeInputOptions& opts,
                  const std::function<void(const ScannedRow&)>& callback,
                  std::int64_t* rows_out = nullptr);

/// Post-filter dataset size, used by `--dry-run` and the resource estimate.
struct DatasetSummary {
    std::int64_t n_rows = 0;        ///< data rows in the file before any filter
    std::int64_t n_molecules = 0;   ///< rows that survive the filters and gene selection
    int n_genes = 0;                ///< genes after --min-molecules-per-gene / --exclude-genes
    int n_model_genes = -1;         ///< non-NA segmentation labels with --gene-map; -1 = no map
    bool has_z = false;
    bool rows_from_metadata = false;  ///< n_rows came from the Parquet footer, not a scan
};

/// Count molecules and genes the way `load_molecules` would, without holding
/// the molecules in memory. For Parquet the row count comes from the file
/// footer and only the columns needed for the active filters are decoded.
DatasetSummary summarize_dataset(const std::string& path, const MoleculeInputOptions& opts);

/// Read a numeric column from a CSV or Parquet file by name.
std::vector<double> read_double_column(const std::string& path, const std::string& col_name);

/// Value kind of a table column, as `peek_table_columns` sees it.
enum class ColumnKind { Integer, Float, String, Bool, Other };

struct TableColumn {
    std::string name;
    ColumnKind kind = ColumnKind::Other;
};

/// Column names and kinds of a CSV(.gz) or Parquet table without loading it:
/// the Parquet schema, or the header and first block of a CSV (types inferred
/// from that block).
std::vector<TableColumn> peek_table_columns(const std::string& path);

/// Bounded sample (first decoded batch) for platform z-unit detection.
/// Explicit *_um columns are preferred; fractions in an index-named column
/// indicate a table already converted to physical coordinates.
bool column_sample_has_fraction(const std::string& path, const std::string& column);

} // namespace baysor
