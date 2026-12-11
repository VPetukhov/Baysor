#pragma once

#include <functional>
#include <limits>
#include <string>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <Eigen/Dense>
#include "baysor/utils/options.h"

namespace baysor {

/// Molecules are indexed with 64-bit counters, sizes and offsets, and with a
/// molecule-ID element type chosen from the data size (see
/// baysor/processing/models/molecule_index.h): int32_t up to 2^31 - 1
/// molecules, int64_t above. What remains is an arithmetic bound: the widest
/// per-molecule byte budget of a run is bounded by kMaxBytesPerMolecule, so a
/// count whose product with it overflows int64 is rejected. This is not a
/// practical limit (it is about 2.2e15 molecules, i.e. hundreds of petabytes
/// of RAM); it only stops size arithmetic from wrapping.
inline constexpr std::int64_t kMaxBytesPerMolecule = 4096;
inline constexpr std::int64_t kMaxMolecules =
    std::numeric_limits<std::int64_t>::max() / kMaxBytesPerMolecule;

/// User-facing error text for an input with `n` molecules, above `limit`
/// (names the limit and suggests splitting the slide).
std::string molecule_limit_message(std::int64_t n, std::int64_t limit = kMaxMolecules);

/// Throws InputValidationError when `n > limit`. The loader calls it with
/// kMaxMolecules before and after the per-molecule buffers are allocated;
/// the explicit limit makes the guard testable without a 2^15-row file.
void check_molecule_count(std::int64_t n, std::int64_t limit = kMaxMolecules);

/// Core molecule-level data. Struct-of-arrays layout for cache efficiency.
/// Replaces Julia's df_spatial DataFrame.
struct MoleculeData {
    // --- Spatial coordinates ---
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;   // empty if 2D

    // --- Gene identity ---
    std::vector<int> gene;                      // encoded as integer IDs (1-based, matching Julia convention)
    std::vector<std::string> gene_names;        // gene_names[gene[i]-1] gives the string name

    // --- Metadata columns (populated during processing) ---
    std::vector<double> confidence;
    std::vector<int> cluster;                    // MRF cluster assignment
    std::vector<int> prior_segmentation;         // prior segmentation labels (0 = unassigned)
    std::vector<double> nuclei_probs;

    // --- Source-side transcript metadata (preserved when present, e.g. Xenium) ---
    std::vector<std::uint64_t> source_transcript_id;

    /// 1-based data row of every molecule in the input table, filled only with
    /// MoleculeInputOptions::record_input_rows or by a chunk store. Empty
    /// otherwise.
    std::vector<std::int64_t> input_row;

    // --- Extra string columns from input (preserved for output) ---
    // Column name -> values. Only populated if the input had extra columns we want to keep.
    // Omitted for now; can add later if needed.

    std::int64_t n_molecules() const { return static_cast<std::int64_t>(x.size()); }
    bool is_3d() const { return !z.empty(); }
    int n_dims() const { return is_3d() ? 3 : 2; }
    int n_genes() const { return static_cast<int>(gene_names.size()); }

    /// Return position data as Eigen matrix (dims x n_molecules), column-major.
    /// Each column is one molecule's coordinates.
    Eigen::MatrixXd position_matrix() const;
};

/// Load molecule data from CSV, Parquet or a native Atera transcript ZIP.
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

/// The prior label of an Atera packed cell id: the decimal spelling of the
/// signed 64-bit id (adjacent ids above 2^53 stay distinct).
std::string atera_cell_label(std::uint64_t id);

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

/// Extra columns of a scan (`scan_dataset`). The chunk store and the chunk
/// tables scan the input with a prior column and the transcript id; the cheap
/// --dry-run/crop scan asks for neither.
struct ScanColumns {
    bool prior = false;
    std::string prior_column;
    std::string prior_fov_column;
    std::string prior_unassigned_label = "0";
    bool transcript_id = false;
    /// The extra numeric columns the loader preserves when present.
    bool confidence = false;
    bool cluster = false;
    bool nuclei_probs = false;
};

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
    /// 1-based data row of the input table (the loader's validation numbering).
    std::int64_t row = 0;
    /// A column prior, combined with its FOV column when one is configured.
    std::string prior;
    bool has_prior = false;
    /// Atera's native prior: the packed cell id (0/unassigned handled by the
    /// caller; `has_prior_id` distinguishes a real id from an absent column).
    bool has_prior_id = false;
    std::uint64_t prior_id = 0;
    /// A numeric transcript id column (or Atera's stored id).
    bool has_transcript_id = false;
    std::uint64_t transcript_id = 0;
    bool has_confidence = false;
    double confidence = 0;
    bool has_cluster = false;
    int cluster = 0;
    bool has_nuclei_probs = false;
    double nuclei_probs = 0;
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
                  std::int64_t* rows_out = nullptr,
                  const ScanColumns& columns = ScanColumns{});

/// Post-filter dataset size, used by `--dry-run` and the resource estimate.
struct DatasetSummary {
    std::int64_t n_rows = 0;        ///< data rows in the file before any filter
    std::int64_t n_molecules = 0;   ///< rows that survive the filters and gene selection
    int n_genes = 0;                ///< genes after --min-molecules-per-gene / --exclude-genes
    bool has_z = false;
    bool rows_from_metadata = false;  ///< n_rows came from the Parquet footer, not a scan
};

/// Count molecules and genes the way `load_molecules` would, without holding
/// the molecules in memory. For Parquet the row count comes from the file
/// footer and only the columns needed for the active filters are decoded.
DatasetSummary summarize_dataset(const std::string& path, const MoleculeInputOptions& opts);

/// Predicate for --exclude-genes (comma-separated names with * and ?
/// wildcards): true for the genes `load_molecules` drops.
std::function<bool(const std::string&)> gene_exclusion_predicate(const std::string& exclude_genes);

/// Hand the memory the input readers freed back to the system: Arrow's
/// default pool (jemalloc) keeps freed reader buffers, about 0.5 GB after a
/// pass over a 32 M-molecule Parquet file, and a split run reads its input
/// once per component before segmenting it.
void release_reader_memory();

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
