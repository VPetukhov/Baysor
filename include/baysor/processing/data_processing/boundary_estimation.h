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
    Compact = 1,
    /// As Compact, but every molecule stays on its own cell's side of the
    /// boundaries, which then bend around single molecules.
    Strict = 2
};

/// Parses "compact" or "strict"; throws std::invalid_argument for "legacy",
/// "smooth" and anything else, naming the two styles that exist.
PolygonStyle parse_polygon_style(const std::string& name);

namespace detail {

/// True when a partition polygon call of `n_molecules` keeps its vertex,
/// triangle and edge ids and their offsets in 64-bit integers. A Delaunay
/// triangulation of n molecules has at most 2n triangles, and a subdivided
/// triangle up to six, so 32-bit ids hold a call of up to
/// kMaxNarrowPartitionMolecules (k_max / 12, about 179 M) molecules; a larger
/// call (or BAYSOR_FORCE_WIDE_INDICES) runs at 64 bits. The polygon entry
/// points decide it once per call, before the triangulation.
bool partition_ids_are_wide(std::int64_t n_molecules);

}  // namespace detail

/// Estimate boundary polygons for all cells from molecule positions and
/// assignments.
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
/// `z_breaks` are the layer breaks of the section; empty means one layer per
/// distinct z value.
PolygonStack boundary_polygons_auto(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& assignment,
    bool estimate_per_z,
    PolygonStyle style,
    const std::vector<double>& z_breaks
);

} // namespace baysor
