#pragma once

#include "baysor/processing/models/molecule_index.h"

#include <cstdint>
#include <vector>
#include <string>
#include <Eigen/Dense>

namespace baysor {

/// One cell polygon: the 1-based cell id and its 2 x n boundary vertices,
/// starting at the lexicographically smallest vertex in a fixed direction.
struct CellPolygon {
    std::int64_t cell = 0;
    Eigen::MatrixXd polygon;
};

/// Polygon collection: (cell id, polygon) entries in ascending cell order.
using PolygonCollection = std::vector<CellPolygon>;
using PolygonStack = std::vector<std::pair<std::string, PolygonCollection>>;

/// How cell polygons are drawn from the molecules of a 2D slice.
enum class PolygonStyle {
    /// Smoothed shared boundaries of one partition of the slice, so polygons
    /// of different cells never overlap; each cell stays within its convex
    /// hull grown by half a molecule spacing, does not reach into gaps or
    /// noise around it, and noise molecules inside that envelope do not dent
    /// it. The default.
    /// The values keep the numbers of the former four-style enum, so the
    /// fingerprints of a chunk scratch written by an older binary still match.
    Compact = 1,
    /// As Compact, but every molecule stays on its own cell's side of the
    /// boundaries, which then bend around single molecules.
    Strict = 2
};

/// Parses "compact" or "strict"; throws std::invalid_argument for "legacy",
/// "smooth" and anything else, naming the two styles that exist.
PolygonStyle parse_polygon_style(const std::string& name);

namespace detail {

/// Refuses a partition polygon run whose molecule or triangle ids, or whose
/// vertex-adjacency offsets, would not fit the 32-bit `int` the mesh uses. A
/// Delaunay triangulation of n molecules has at most 2n triangles and the
/// adjacency holds three offsets per triangle (six after the subdivision of a
/// long triangle), so the limit is k_max / 12 (about 179 M) molecules per call.
/// Throws std::length_error with the numbers and the way out. Call it once
/// before triangulating with `n_faces = 2 * n`.
void check_partition_polygon_size(std::int64_t n_molecules, std::int64_t n_faces);

}  // namespace detail

/// Estimate boundary polygons for all cells from molecule positions and
/// assignments. IdxT is the run's molecule-ID type (the per-cell molecule-ID
/// lists); the default is the narrow type.
template<class IdxT = NarrowMoleculeIndex>
PolygonCollection boundary_polygons(
    const Eigen::MatrixXd& pos_data,       // dims x n_molecules
    const std::vector<int>& cell_labels,
    double offset_rel = 0.01,
    /// The style is the caller's: the output stages and the reports pass the
    /// parsed `[plotting] polygon_style`; the default is the option's own
    /// (compact).
    PolygonStyle style = PolygonStyle::Compact
);

/// Auto boundary estimation with optional per-z-slice polygons for 3D data.
/// The stack's first entry is the joined collection ("2d"), which the callers
/// read for the report outlines; a 2D run gets a stack of that entry alone.
/// When the data has more distinct z values than `max_z_slices`, the z-stack
/// is binned into `max_z_slices` layers (`max_z_slices` must be >= 1).
/// `z_breaks` (`max_z_slices + 1` values): the layers of a whole piece, for a
/// part of it (a chunk of a chunked piece); the rows are binned by them
/// whatever their own z values are.
template<class IdxT = NarrowMoleculeIndex>
PolygonStack boundary_polygons_auto(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& assignment,
    bool estimate_per_z = false,
    bool verbose = true,
    int max_z_slices = 10,
    PolygonStyle style = PolygonStyle::Compact,
    const std::vector<double>* z_breaks = nullptr
);

} // namespace baysor
