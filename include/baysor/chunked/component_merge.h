#pragma once

// Merging the outputs of a plain split run. A run on a dataset with several
// tissue pieces (components, data_loading/components.h) segments each piece on
// its own into <output>/components/<id>/; these functions combine the
// per-piece files into the top-level files of the run. A chunked multi-piece
// run writes its files directly from the chunk fragments and uses the Parquet
// polygon merge and the gene union helpers too.
//
// Every merge streams its inputs: the memory is bounded by a block of rows,
// cells or genes, or by one record batch, never by the whole dataset. Rows
// are written component by component (in the order of `inputs`), each
// component's rows in their own order. Every row gets the component id (a
// `component` column: right before `is_noise` in the molecule table, which
// keeps `is_noise` last, and last in the other tables; a column attribute of
// the count matrices), and the cells of each component are renumbered:
// `cell_<n>` becomes
// `cell_<n + cell_offset>`, so that the names are unique over the dataset and
// stay integers (GeometryCollectionLegacy). Noise (`0`) stays `0`.

#include "baysor/reporting/output.h"

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

/// One component's file of a given kind.
struct ComponentFile {
    std::string path;
    int component = 0;            ///< component id, written to the `component` column
    std::int64_t cell_offset = 0; ///< added to the component's cell numbers
};

/// `cell_<n>` -> `cell_<n + offset>`; `0` and the empty string stay as they
/// are. Throws std::runtime_error for any other name.
std::string offset_cell_name(const std::string& name, std::int64_t offset);

/// The sorted union of gene lists (the gene order of a run: byte order).
std::vector<std::string> union_gene_names(const std::vector<std::vector<std::string>>& lists);

/// CSV tables with a `cell` column (segmentation.csv,
/// segmentation_cell_stats.csv): one header, the union of the columns (empty
/// for a column a component does not have) and a column `component`, before
/// `is_noise` when the table has it (the molecule table), otherwise last.
/// Returns the number of data rows written.
std::int64_t merge_csv_tables(const std::vector<ComponentFile>& inputs, const std::string& out_path);

/// The same for Parquet tables with a `cell` column (molecules, cells and the
/// polygon tables of --output-style parquet). The schema metadata of the
/// first input is kept (the GeoParquet `geo` key).
std::int64_t merge_parquet_tables(const std::vector<ComponentFile>& inputs, const std::string& out_path);

/// Parquet files of one schema written one after the other (the polygon
/// fragments of the chunks of a piece): no `component` column, no renaming.
/// The schema metadata of the first file is kept. Returns the rows written.
std::int64_t concat_parquet_tables(const std::vector<std::string>& paths, const std::string& out_path);

/// GeoJSON polygons of --polygon-format (FeatureCollection,
/// GeometryCollection or GeometryCollectionLegacy) with renamed cells.
/// `stack`: the 3D file, an object of layer name -> collection; a layer gets
/// the polygons of every component that has it.
void merge_geojson_polygons(const std::vector<ComponentFile>& inputs, const std::string& out_path,
                            PolygonFormat format, bool stack);

/// Loom count matrices (and their /layers): genes are the union gene list, a
/// gene a component does not have counts 0 in its cells. Column attributes
/// present in every input are concatenated (Name renamed, CellID renumbered
/// 1..n) and `component` is added. A layer is written only when every input
/// has it.
void merge_loom_files(const std::vector<ComponentFile>& inputs, const std::string& out_path);

/// 10x HDF5 count matrices (feature_matrix.h5 and feature_matrix_expected.h5).
void merge_10x_h5_files(const std::vector<ComponentFile>& inputs, const std::string& out_path);

/// Dense gene x cell TSV count matrices (--count-matrix-format tsv).
void merge_tsv_count_matrices(const std::vector<ComponentFile>& inputs, const std::string& out_path);

/// Gene names of a count matrix file (Loom, 10x HDF5 or TSV, by extension).
std::vector<std::string> count_matrix_gene_names(const std::string& path);

} // namespace baysor
