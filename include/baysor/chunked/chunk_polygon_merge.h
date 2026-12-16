#pragma once

// Polygon fragments of the chunks of a piece, written into the run's output
// files: Parquet polygon tables (merged with the `component` column and cell
// offsets for several pieces, concatenated for one piece), GeoJSON polygons
// and the gene union of the count matrices. The run's writers take the merged
// output files from these helpers once, directly from the finalisation
// fragments.

#include "baysor/reporting/output.h"

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

/// One piece's polygon fragment of a given kind.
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

/// Parquet tables with a `cell` column (the polygon tables of --output-style
/// parquet): one schema, the union of the columns (empty for a column an input
/// does not have), the `component` column last, cells renamed by the offset.
/// The schema metadata of the first input is kept (the GeoParquet `geo` key).
std::int64_t merge_parquet_tables(const std::vector<ComponentFile>& inputs, const std::string& out_path);

/// Parquet files of one schema written one after the other (the polygon
/// fragments of the chunks of a single piece): no `component` column, no
/// renaming. The schema metadata of the first file is kept. Returns the rows
/// written.
std::int64_t concat_parquet_tables(const std::vector<std::string>& paths, const std::string& out_path);

/// GeoJSON polygons of --polygon-format (FeatureCollection,
/// GeometryCollection or GeometryCollectionLegacy) with renamed cells.
/// `stack`: the 3D file, an object of layer name -> collection; a layer gets
/// the polygons of every input that has it.
void merge_geojson_polygons(const std::vector<ComponentFile>& inputs, const std::string& out_path,
                            PolygonFormat format, bool stack);

} // namespace baysor
