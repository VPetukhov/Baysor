#pragma once

// Polygon fragments of the chunks of a section, written into the run's output
// files: Parquet polygon tables (merged with the `section` column and cell
// offsets for several sections, concatenated for one section), GeoJSON polygons
// and the gene union of the count matrices. The run's writers take the merged
// output files from these helpers once, directly from the finalisation
// fragments.

#include "baysor/reporting/output.h"

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

/// One section's polygon fragment of a given kind.
struct SectionFile {
    std::string path;
    int section = 0;            ///< section id, written to the `section` column
    std::int64_t cell_offset = 0; ///< added to the section's cell numbers
};

/// `cell_<n>` -> `cell_<n + offset>`; `0` and the empty string stay as they
/// are. Throws std::runtime_error for any other name.
std::string offset_cell_name(const std::string& name, std::int64_t offset);

/// The sorted union of gene lists (the gene order of a run: byte order).
std::vector<std::string> union_gene_names(const std::vector<std::vector<std::string>>& lists);

/// Polygon fragments of one schema written into one Parquet file: cells are
/// renamed by each input's offset and, with `with_section`, a `section` column
/// is appended last. The schema metadata of the first input is kept (the
/// GeoParquet `geo` key). One input with no offset and no section column is
/// copied byte for byte. Returns the rows written.
std::int64_t write_polygon_table(const std::vector<SectionFile>& inputs,
                                 const std::string& out_path, bool with_section);

/// GeoJSON polygons of --polygon-format (FeatureCollection,
/// GeometryCollection or GeometryCollectionLegacy) with renamed cells.
/// `stack`: the 3D file, an object of layer name -> collection; a layer gets
/// the polygons of every input that has it.
void merge_geojson_polygons(const std::vector<SectionFile>& inputs, const std::string& out_path,
                            PolygonFormat format, bool stack);

} // namespace baysor
