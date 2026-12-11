#pragma once

#include "baysor/processing/data_processing/boundary_estimation.h"
#include <Eigen/Sparse>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace baysor {

struct MoleculeData;

enum class OutputStyle {
    Legacy,
    Parquet
};

OutputStyle parse_output_style(const std::string& style);
std::string to_string(OutputStyle style);

/// Polygon format of the legacy GeoJSON bundle.
enum class PolygonFormat {
    FeatureCollection,          ///< GeoJSON FeatureCollection (Xenium Ranger >= 4.0)
    GeometryCollection,         ///< GeoJSON GeometryCollection with string cell ids
    GeometryCollectionLegacy,   ///< GeometryCollection with integer cell ids (Xenium Ranger 3.x)
    None                        ///< do not write polygon files
};

/// Parse a polygon format name (case-insensitive, like Baysor v0.7.1).
/// Throws std::invalid_argument for unknown values.
PolygonFormat parse_polygon_format(const std::string& format);

/// Output file paths (mirrors Julia OutputPaths)
struct OutputPaths {
    std::string segmented_df;
    std::string cell_stats;
    std::string counts;
    std::string report;              ///< unified HTML report (run --plot)
    std::string counts_expected;      ///< expected-count matrix file ("" = a layer of `counts`)
    std::string polygons_2d;
    std::string polygons_3d;
    std::string params_dump;   ///< segmentation_params.dump.toml
    std::string log_file;      ///< segmentation_log.log
    std::string run_info;      ///< run_info.json (provenance record)
};

OutputPaths get_output_paths(const std::string& base_path,
                             OutputStyle style,
                             const std::string& count_matrix_format);

/// Save segmented molecule table to CSV.
/// Optional columns: ncv_color (hex strings), assignment_confidence (0..1),
/// cluster (1-based integer cluster ID), transcript_id and prior_segmentation
/// (the source transcript IDs and prior labels, when the input has them).
void save_segmented_df(const MoleculeData& data,
                       const std::vector<int>& assignment,
                       const std::vector<std::string>& gene_names,
                       const std::string& path,
                       const std::vector<std::string>* ncv_color = nullptr,
                       const std::vector<double>* assignment_confidence = nullptr,
                       const std::vector<int>* cluster = nullptr);

void save_segmented_df_parquet(const MoleculeData& data,
                               const std::vector<int>& assignment,
                               const std::vector<std::string>& gene_names,
                               const std::string& path,
                               const std::vector<std::string>* ncv_color = nullptr,
                               const std::vector<double>* assignment_confidence = nullptr,
                               const std::vector<int>* cluster = nullptr);

/// Save cell statistics to CSV. When `qc_flags` is non-null it is appended as
/// a final `qc_flags` string column (empty for clean cells).
void save_cell_stat_df(const Eigen::MatrixXd& stats,
                       const std::vector<std::string>& cell_names,
                       const std::vector<std::string>& col_names,
                       const std::string& path,
                       const std::vector<std::string>* qc_flags = nullptr);

void save_cell_stat_df_parquet(const Eigen::MatrixXd& stats,
                               const std::vector<std::string>& cell_names,
                               const std::vector<std::string>& col_names,
                               const std::string& path,
                               const std::vector<std::string>* qc_flags = nullptr);

/// One cell of the streaming cell-stats writers: the `cell` name, the values
/// of `col_names` in their order and the `qc_flags` string.
struct CellStatsTableRow {
    std::string name;
    std::vector<double> values;
    std::string qc_flags;
};

/// A forward-only source of cell rows in output order (cell_1, cell_2, ...).
class CellStatsRowSource {
public:
    virtual ~CellStatsRowSource() = default;
    /// Append at most `max_rows` rows to `rows`, which is cleared first;
    /// false when the source is exhausted.
    virtual bool next(std::vector<CellStatsTableRow>* rows, std::size_t max_rows) = 0;
};

/// The streaming counterparts of the two writers above: the same columns, the
/// same row order and the same bytes, written block by block. The parquet row
/// groups are those `save_cell_stat_df_parquet` produces for the same rows
/// (the writer splits the table into 65536-row record batches).
void save_cell_stats_rows(CellStatsRowSource& rows, const std::vector<std::string>& col_names,
                          OutputStyle style, const std::string& path);

/// Per-column attributes that can be written into a Loom col_attrs group.
/// Each value is either a vector of strings or a vector of doubles.
using LoomColAttrs = std::map<std::string,
    std::variant<std::vector<std::string>, std::vector<double>>>;

/// Save count matrix to Loom (HDF5) format.
/// matrix  : n_cells × n_genes  (rows = cells/NCVs, cols = genes)
/// on disk : /matrix is n_genes × n_cells to match Loom row/column attributes
/// col_attrs: optional extra per-cell attributes (e.g. ncv_color, confidence)
void save_matrix_to_loom(const Eigen::SparseMatrix<float>& matrix,
                         const std::vector<std::string>& gene_names,
                         const std::vector<std::string>& cell_names,
                         const std::string& path,
                         const LoomColAttrs& col_attrs = {});

/// Extra Loom layers (/layers/<name>), each n_cells x n_genes like `matrix`.
/// The StorageIndex of the layers matches the main matrix: 32-bit for the
/// NCV/preview matrices, 64-bit for whole-slide count matrices.
template<class StorageIndex>
using LoomLayersT = std::vector<
    std::pair<std::string, const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>*>>;
using LoomLayers = LoomLayersT<int>;

/// One row of a count matrix from a streaming source: a 1-based cell id, genes
/// ascending, 0-based. The streaming writers below take rows in increasing
/// cell order, so a whole-slide matrix never has to be materialised.
struct CountMatrixRow {
    std::int32_t cell = 0;
    std::vector<std::int32_t> genes;
    std::vector<float> values;
};

class CountMatrixRowSource {
public:
    virtual ~CountMatrixRowSource() = default;
    /// Advance to the next row; false after the last one.
    virtual bool next() = 0;
    virtual const CountMatrixRow& row() const = 0;
};

/// The streaming counterparts of the writers above. `matrix` and, when given,
/// `expected` are consumed to the end; `nnz` is the number of non-zeros of the
/// matrix (the 10x layout needs it before the stream starts). The bytes are the
/// same as `save_matrix_to_*` for the same values.
void save_matrix_rows_to_loom(CountMatrixRowSource& matrix, CountMatrixRowSource* expected,
                              std::int64_t n_cells, int n_genes,
                              const std::vector<std::string>& gene_names,
                              const std::vector<std::string>& cell_names,
                              const std::string& path,
                              const LoomColAttrs& col_attrs = {});

void save_matrix_rows_to_10x_h5(CountMatrixRowSource& matrix, std::int64_t nnz,
                                std::int64_t n_cells, int n_genes,
                                const std::vector<std::string>& gene_names,
                                const std::vector<std::string>& cell_names,
                                const std::string& path,
                                bool integer_values = true);

void save_matrix_rows_to_tsv(CountMatrixRowSource& matrix, std::int64_t n_cells, int n_genes,
                             const std::vector<std::string>& gene_names,
                             const std::vector<std::string>& cell_names,
                             const std::string& path);

/// `layers`: optional /layers/<name> datasets with the same layout as /matrix
/// (the group is written only when there are layers).
///
/// The count-matrix entry type is the sparse StorageIndex: Eigen's default
/// int32 cannot hold more than 2^31 - 1 non-zeros, which whole slides with
/// ~5,000 transcripts per cell can exceed. `run` builds 64-bit count matrices
/// (12 bytes per cell, 4 more per non-zero than int32); results are identical.
template<class StorageIndex>
void save_matrix_to_loom(const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
                         const std::vector<std::string>& gene_names,
                         const std::vector<std::string>& cell_names,
                         const std::string& path,
                         const LoomColAttrs& col_attrs = {},
                         const LoomLayersT<StorageIndex>& layers = {});

/// Save a count matrix in the 10x Genomics HDF5 layout. With
/// `integer_values` (default) /matrix/data is int32 (values rounded); otherwise
/// float32 (used for fractional matrices such as expected counts).
template<class StorageIndex>
void save_matrix_to_10x_h5(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
    const std::vector<std::string>& gene_names,
    const std::vector<std::string>& cell_names,
    const std::string& path,
    bool integer_values = true);

/// Save count matrix to TSV as a dense gene x cell table.
/// Input matrix is n_cells x n_genes, matching the other count-matrix writers.
template<class StorageIndex>
void save_matrix_to_tsv(const Eigen::SparseMatrix<double, Eigen::RowMajor, StorageIndex>& matrix,
                        const std::vector<std::string>& gene_names,
                        const std::vector<std::string>& cell_names,
                        const std::string& path);
void save_matrix_to_tsv(const Eigen::SparseMatrix<double>& matrix,
                        const std::vector<std::string>& gene_names,
                        const std::vector<std::string>& cell_names,
                        const std::string& path);

/// Convert polygons to GeoJSON and save
void save_polygons_geojson(const PolygonCollection& polygons,
                           const std::string& path,
                           const std::string& format = "FeatureCollection");

void save_polygons_geoparquet(const PolygonCollection& polygons,
                              const std::string& path,
                              const std::string& geometry_name = "geometry");

/// Save a 3D polygon stack as Julia-style split outputs:
/// 2D polygons go to polygons_2d, per-z polygons go to polygons_3d.
void save_polygon_stack_geojson(const PolygonStack& polygons,
                                const OutputPaths& out_paths,
                                const std::string& format = "FeatureCollection");

void save_polygon_stack_geoparquet(const PolygonStack& polygons,
                                   const OutputPaths& out_paths,
                                   const std::string& geometry_name = "geometry");

} // namespace baysor
