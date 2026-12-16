#pragma once

#include "baysor/processing/data_processing/boundary_estimation.h"
#include <Eigen/Sparse>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace baysor {

struct MoleculeData;

enum class OutputStyle {
    Legacy,
    Parquet
};

OutputStyle parse_output_style(const std::string& style);

/// The row-group length of the Parquet tables of both run modes (E-26): the
/// molecule table and the cell stats of a monolith and of a chunked run.
constexpr std::int64_t kParquetRowGroupRows = std::int64_t{1} << 20;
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

/// The canonical name of a polygon format (the CLI's spelling: `FeatureCollection`,
/// `GeometryCollection`, `GeometryCollectionLegacy`, `none`).
const char* to_string(PolygonFormat format);

/// Output file paths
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

/// The optional columns of the molecule table, the same in both run modes and
/// both styles (D-15).
struct MoleculeTableColumns {
    bool transcript_id = false;
    bool z = false;
    bool confidence = false;
    bool cluster = false;
    bool ncv_color = false;
    bool assignment_confidence = false;
    bool prior = false;
    bool component = false;  ///< multi-piece run: the `component` column before `is_noise`
};

/// One molecule of the table; `cell` 0 is noise, `gene` is 1-based into the
/// writer's gene names (another value is written as its number).
struct MoleculeTableRow {
    std::uint64_t transcript_id = 0;
    std::int64_t cell = 0;
    int gene = 0;
    double x = 0, y = 0, z = 0;
    double confidence = 0;
    int cluster = 0;
    std::uint32_t ncv_color = 0;  ///< packed 0xRRGGBB; the writers format #RRGGBB
    double assignment_confidence = 0;
    std::int32_t prior = 0;
    std::int32_t component = 0;
};

/// The molecule table of both run modes, written row by row: `segmentation.csv`
/// (Legacy; numbers with 6 significant digits) or `molecules.parquet` (row
/// groups of kParquetRowGroupRows). Columns: [transcript_id,] cell, gene, x, y
/// [,z] [,confidence] [,cluster] [,ncv_color] [,assignment_confidence]
/// [,prior_segmentation], is_noise (`true`/`false`). The file is written as
/// `<path>.tmp` and renamed by finish(); the destructor removes an unfinished
/// file.
class MoleculeTableWriter {
public:
    MoleculeTableWriter(const std::string& path, OutputStyle style,
                        const std::vector<std::string>& gene_names,
                        const MoleculeTableColumns& columns);
    ~MoleculeTableWriter();
    MoleculeTableWriter(const MoleculeTableWriter&) = delete;
    MoleculeTableWriter& operator=(const MoleculeTableWriter&) = delete;

    void add(const MoleculeTableRow& row);
    /// Flush the buffered record batch (row-group rows are unaffected; the
    /// writer of a multi-piece run uses it at a piece boundary so its batches
    /// match the merge of the pieces' rows).
    void flush_batch() { flush(); }
    void finish();

private:
    struct ParquetColumns;
    void write_csv(const MoleculeTableRow& row);
    void flush();

    std::string path_;
    std::string tmp_;
    const std::vector<std::string>& gene_names_;
    MoleculeTableColumns columns_;
    std::ofstream csv_;
    std::string text_;
    std::unique_ptr<ParquetColumns> parquet_;
    bool finished_ = false;
};

/// The molecule table of a run held in memory (the molecules in input order).
/// `ncv_color` (packed 0xRRGGBB), `assignment_confidence` and `cluster` are
/// optional columns (null or empty: absent); `transcript_id`, `confidence`, `z`
/// and `prior_segmentation` come from `data` when it has them.
void save_molecule_table(const MoleculeData& data,
                         const std::vector<int>& assignment,
                         const std::vector<std::string>& gene_names,
                         OutputStyle style,
                         const std::string& path,
                         const std::vector<std::uint32_t>* ncv_color = nullptr,
                         const std::vector<double>* assignment_confidence = nullptr,
                         const std::vector<int>* cluster = nullptr);

/// `cell_<id>`, or `0` for noise (id 0): the cell names of every output.
std::string cell_name(std::int64_t id);

/// The id of a cell name (`cell_<id>`: the digits after the last '_'), 0 for
/// `0` and for anything that is not a cell name.
std::int64_t cell_id_from_name(const std::string& name);

/// One cell of the table: the `cell` name, the values of `col_names` in their
/// order and the `qc_flags` string.
struct CellStatsTableRow {
    std::string name;
    std::vector<double> values;
    std::string qc_flags;
    std::int32_t component = 0;
};

/// A forward-only source of cell rows in output order (cell_1, cell_2, ...).
class CellStatsRowSource {
public:
    virtual ~CellStatsRowSource() = default;
    /// Append at most `max_rows` rows to `rows`, which is cleared first;
    /// false when the source is exhausted.
    virtual bool next(std::vector<CellStatsTableRow>* rows, std::size_t max_rows) = 0;
};

/// The rows of an in-memory cell-stats matrix (the monolith's table), named by
/// cell id: `names[i]` is cell `i + 1` and may be longer than the table (the
/// polygons use the names of every assigned label). `qc_flags` is optional.
class CellStatsMatrixRows : public CellStatsRowSource {
public:
    CellStatsMatrixRows(const Eigen::MatrixXd& stats, const std::vector<std::string>& names,
                        const std::vector<std::string>* qc_flags = nullptr);
    bool next(std::vector<CellStatsTableRow>* rows, std::size_t max_rows) override;

private:
    const Eigen::MatrixXd& stats_;
    const std::vector<std::string>& names_;
    const std::vector<std::string>* qc_flags_ = nullptr;
    Eigen::Index row_ = 0;
};

/// The one cell-stats writer (the monolith's table and a piece's merged table):
/// the rows in cell order, the columns in `col_names` order, a final `qc_flags`
/// string column (empty for clean cells) and row groups of
/// `kParquetRowGroupRows`.
void save_cell_stats_rows(CellStatsRowSource& rows, const std::vector<std::string>& col_names,
                          OutputStyle style, const std::string& path,
                          bool with_component = false);

/// Per-column attributes that can be written into a Loom col_attrs group.
/// Each value is either a vector of strings or a vector of doubles.
using LoomColAttrs = std::map<std::string,
    std::variant<std::vector<std::string>, std::vector<double>>>;

/// One row of a count matrix: a 1-based cell id, genes ascending, 0-based.
/// The writers take rows in increasing cell order (cells without a row are
/// empty), so a whole-slide matrix never has to be materialised.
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

/// The rows of an Eigen row-major cells x genes matrix.
template<class StorageIndex>
class SparseMatrixRows : public CountMatrixRowSource {
public:
    using Matrix = Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>;
    explicit SparseMatrixRows(const Matrix& m) : m_(m) {}
    bool next() override {
        if (at_ >= m_.rows()) return false;
        row_.cell = static_cast<std::int32_t>(at_ + 1);
        row_.genes.clear();
        row_.values.clear();
        for (typename Matrix::InnerIterator it(m_, at_); it; ++it) {
            row_.genes.push_back(static_cast<std::int32_t>(it.col()));
            row_.values.push_back(it.value());
        }
        ++at_;
        return true;
    }
    const CountMatrixRow& row() const override { return row_; }

private:
    const Matrix& m_;
    Eigen::Index at_ = 0;
    CountMatrixRow row_;
};

/// Extra Loom layers (/layers/<name>), each a row source of the matrix's shape.
using LoomLayerRows = std::vector<std::pair<std::string, CountMatrixRowSource*>>;

/// Save a cells x genes count matrix as Loom (HDF5): /matrix is float32
/// n_genes x n_cells (chunked, shuffle + deflate 3) to match the Loom row and
/// column attributes; `col_attrs` are extra per-cell attributes; the /layers
/// group is written only when there are layers. The sources are consumed to
/// the end.
void save_matrix_rows_to_loom(CountMatrixRowSource& matrix, const LoomLayerRows& layers,
                              std::int64_t n_cells, int n_genes,
                              const std::vector<std::string>& gene_names,
                              const std::vector<std::string>& cell_names,
                              const std::string& path,
                              const LoomColAttrs& col_attrs = {});

/// Save a count matrix in the 10x Genomics HDF5 layout; `nnz` is the number of
/// non-zeros of the matrix (the layout needs it before the stream starts). With
/// `integer_values` (default) /matrix/data is int32 (values rounded); otherwise
/// float32 (fractional matrices such as expected counts).
void save_matrix_rows_to_10x_h5(CountMatrixRowSource& matrix, std::int64_t nnz,
                                std::int64_t n_cells, int n_genes,
                                const std::vector<std::string>& gene_names,
                                const std::vector<std::string>& cell_names,
                                const std::string& path,
                                bool integer_values = true);

/// Save a count matrix as a dense gene x cell TSV table.
void save_matrix_rows_to_tsv(CountMatrixRowSource& matrix, std::int64_t n_cells, int n_genes,
                             const std::vector<std::string>& gene_names,
                             const std::vector<std::string>& cell_names,
                             const std::string& path);

/// The same writers for an in-memory n_cells x n_genes matrix. The count-matrix
/// entry type is the sparse StorageIndex: Eigen's default int32 cannot hold more
/// than 2^31 - 1 non-zeros, which whole slides can exceed.
template<class StorageIndex>
using LoomLayersT = std::vector<
    std::pair<std::string, const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>*>>;

template<class StorageIndex>
void save_matrix_to_loom(const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
                         const std::vector<std::string>& gene_names,
                         const std::vector<std::string>& cell_names,
                         const std::string& path,
                         const LoomColAttrs& col_attrs = {},
                         const LoomLayersT<StorageIndex>& layers = {});

/// A column-major matrix (the neighbourhood matrix of `segfree`).
void save_matrix_to_loom(const Eigen::SparseMatrix<float>& matrix,
                         const std::vector<std::string>& gene_names,
                         const std::vector<std::string>& cell_names,
                         const std::string& path,
                         const LoomColAttrs& col_attrs = {});

template<class StorageIndex>
void save_matrix_to_10x_h5(
    const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
    const std::vector<std::string>& gene_names,
    const std::vector<std::string>& cell_names,
    const std::string& path,
    bool integer_values = true);

template<class StorageIndex>
void save_matrix_to_tsv(const Eigen::SparseMatrix<float, Eigen::RowMajor, StorageIndex>& matrix,
                        const std::vector<std::string>& gene_names,
                        const std::vector<std::string>& cell_names,
                        const std::string& path);

/// The text before the first and after the last member of a GeoJSON document
/// of `format` (nlohmann's sorted-key layout, the same as a split run's merge).
std::string geojson_head(PolygonFormat format);
std::string geojson_tail(PolygonFormat format);

/// Convert polygons to GeoJSON and save
void save_polygons_geojson(const PolygonCollection& polygons,
                           const std::string& path, PolygonFormat format);

void save_polygons_geoparquet(const PolygonCollection& polygons,
                              const std::string& path,
                              const std::string& geometry_name = "geometry");

/// Save a 3D polygon stack as split outputs:
/// 2D polygons go to polygons_2d, per-z polygons go to polygons_3d.
void save_polygon_stack_geojson(const PolygonStack& polygons,
                                const OutputPaths& out_paths, PolygonFormat format);

void save_polygon_stack_geoparquet(const PolygonStack& polygons,
                                   const OutputPaths& out_paths,
                                   const std::string& geometry_name = "geometry");

} // namespace baysor
