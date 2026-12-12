#pragma once

// Geometry and rasterization helpers of the HTML reports: windows in
// micrometres, a uniform-grid spatial index of molecules, mean-colour
// molecule rendering, binned grids and polygon outlines as SVG paths.
//
// Orientation: every raster uses the image convention, x to the right and y
// growing downwards, so pixel (0, 0) is the corner (x0, y0) of the window.
// This matches stain TIFFs whose pixel (0, 0) sits at the image origin.

#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/reporting/report_image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

struct BBox {
    double xmin = 0, ymin = 0, xmax = 0, ymax = 0;
    double width() const { return xmax - xmin; }
    double height() const { return ymax - ymin; }
};

/// Bounding box of the points; all zeros for empty input.
BBox points_bbox(const std::vector<double>& x, const std::vector<double>& y);

/// Raster window: `width` x `height` pixels of `um_per_px` micrometres whose
/// top-left corner is (x0, y0).
struct RasterWindow {
    double x0 = 0, y0 = 0;
    double um_per_px = 1.0;
    int width = 0, height = 0;

    double x1() const { return x0 + width * um_per_px; }
    double y1() const { return y0 + height * um_per_px; }
};

/// Window of the given pixel size that covers the box (at least 1 x 1 px).
RasterWindow window_for_bbox(const BBox& box, double um_per_px);

/// Square window of side_um micrometres and side_px pixels centred on (cx, cy).
RasterWindow centered_window(double cx, double cy, double side_um, int side_px);

/// Uniform-grid index of 2D points for rectangle queries.
class SpatialIndex {
public:
    SpatialIndex() = default;
    SpatialIndex(const std::vector<double>& x, const std::vector<double>& y, double cell_um);

    /// Ids of the points inside [xmin, xmax] x [ymin, ymax], in cell order
    /// (ascending within a cell). Point (molecule) IDs and the CSR offsets
    /// (cumulative over all points) are 64-bit.
    using Offset = std::int64_t;
    std::vector<std::int64_t> query(double xmin, double ymin, double xmax, double ymax) const;

    /// Call `f(id)` for the same points as query(), in the same order, without
    /// holding them: a scan can stream a rectangle's molecules.
    template <class F>
    void for_each_in(double xmin, double ymin, double xmax, double ymax, F&& f) const {
        if (!x_ || ids_.empty() || xmax < xmin || ymax < ymin) return;
        const auto& x = *x_;
        const auto& y = *y_;
        const int cx0 = std::clamp(static_cast<int>(std::floor((xmin - x0_) / cell_)), 0, nx_ - 1);
        const int cx1 = std::clamp(static_cast<int>(std::floor((xmax - x0_) / cell_)), 0, nx_ - 1);
        const int cy0 = std::clamp(static_cast<int>(std::floor((ymin - y0_) / cell_)), 0, ny_ - 1);
        const int cy1 = std::clamp(static_cast<int>(std::floor((ymax - y0_) / cell_)), 0, ny_ - 1);
        for (int cy = cy0; cy <= cy1; ++cy) {
            for (int cx = cx0; cx <= cx1; ++cx) {
                const std::size_t c = static_cast<std::size_t>(cy) * static_cast<std::size_t>(nx_) +
                                      static_cast<std::size_t>(cx);
                for (Offset k = start_[c]; k < start_[c + 1]; ++k) {
                    const std::int64_t i = ids_[static_cast<std::size_t>(k)];
                    const std::size_t iu = static_cast<std::size_t>(i);
                    if (x[iu] >= xmin && x[iu] <= xmax && y[iu] >= ymin && y[iu] <= ymax) f(i);
                }
            }
        }
    }

private:
    const std::vector<double>* x_ = nullptr;
    const std::vector<double>* y_ = nullptr;
    double x0_ = 0, y0_ = 0, cell_ = 1;
    int nx_ = 0, ny_ = 0;
    std::vector<Offset> start_;      // CSR offsets per grid cell (cumulative over points)
    std::vector<std::int64_t> ids_;  // point (molecule) IDs
};

/// Packed 0xRRGGBB colour.
inline uint32_t pack_rgb(Rgb c) {
    return (uint32_t(c.r) << 16) | (uint32_t(c.g) << 8) | uint32_t(c.b);
}

/// Render the molecules a scan yields into an RGBA image of the window:
/// `scan(paint)` must call `paint(id)` for each molecule to draw. Every
/// molecule paints a disc of radius_px pixels (0 = one pixel) in its colour;
/// where discs overlap, colours are averaged. Pixels without molecules stay
/// fully transparent. Integer accumulation makes the result independent of the
/// molecule order and of the thread count.
template <class Scan>
Image8 render_molecules_scan(const RasterWindow& win,
                        const std::vector<double>& x,
                        const std::vector<double>& y,
                        const std::vector<uint32_t>& rgb,
                        int radius_px,
                        Scan&& scan) {
    Image8 img(win.width, win.height, 4, 0);
    const size_t n_px = static_cast<size_t>(win.width) * win.height;
    std::vector<uint32_t> sr(n_px, 0), sg(n_px, 0), sb(n_px, 0), cnt(n_px, 0);
    const int r = radius_px > 0 ? radius_px : 0;
    const int r2 = r * r + r;  // slightly rounder discs than r*r for small radii
    scan([&](std::int64_t i) {
        const std::size_t iu = static_cast<std::size_t>(i);
        const int px = static_cast<int>(std::floor((x[iu] - win.x0) / win.um_per_px));
        const int py = static_cast<int>(std::floor((y[iu] - win.y0) / win.um_per_px));
        if (px < -r || py < -r || px >= win.width + r || py >= win.height + r) return;
        const uint32_t c = rgb[iu];
        const uint32_t cr = (c >> 16) & 255, cg = (c >> 8) & 255, cb = c & 255;
        for (int dy = -r; dy <= r; ++dy) {
            const int yy = py + dy;
            if (yy < 0 || yy >= win.height) continue;
            for (int dx = -r; dx <= r; ++dx) {
                if (dx * dx + dy * dy > r2) continue;
                const int xx = px + dx;
                if (xx < 0 || xx >= win.width) continue;
                const size_t o = static_cast<size_t>(yy) * win.width + xx;
                sr[o] += cr; sg[o] += cg; sb[o] += cb; cnt[o]++;
            }
        }
    });
    for (size_t o = 0; o < n_px; ++o) {
        if (cnt[o] == 0) continue;
        const uint32_t k = cnt[o];
        uint8_t* p = img.pixels.data() + 4 * o;
        p[0] = static_cast<uint8_t>((sr[o] + k / 2) / k);
        p[1] = static_cast<uint8_t>((sg[o] + k / 2) / k);
        p[2] = static_cast<uint8_t>((sb[o] + k / 2) / k);
        p[3] = 255;
    }
    return img;
}

/// Render these molecule IDs.
Image8 render_molecules(const RasterWindow& win,
                        const std::vector<double>& x,
                        const std::vector<double>& y,
                        const std::vector<uint32_t>& rgb,
                        const std::vector<std::int64_t>& ids,
                        int radius_px);

/// Bin budget of make_grid: a grid never holds more bins (a wrong-unit input
/// widens the bins instead of overflowing the flat index).
constexpr double kMaxGridBins = 16777216.0;

/// Regular grid of square bins over a box; bin (0, 0) holds (xmin, ymin).
struct Grid {
    double x0 = 0, y0 = 0, bin = 1;
    int nx = 0, ny = 0;

    std::int64_t size() const { return static_cast<std::int64_t>(nx) * ny; }
    /// Flat bin index of a point (64-bit: bin products can outgrow int), or
    /// -1 outside the grid.
    std::int64_t cell(double x, double y) const;
    double center_x(int i) const { return x0 + (i % nx + 0.5) * bin; }
    double center_y(int i) const { return y0 + (i / nx + 0.5) * bin; }
};

Grid make_grid(const BBox& box, double bin);

/// Bin index of every point (-1 outside).
std::vector<std::int64_t> grid_cells(const Grid& grid, const std::vector<double>& x, const std::vector<double>& y);

/// Quantile (linear interpolation) of the finite values; NaN when there are none.
double finite_quantile(const std::vector<double>& values, double q);

/// Cell polygons with their bounding boxes, ordered by cell id.
struct PolygonSet {
    std::vector<int> cell_id;     ///< numeric id parsed from names like "cell_12" (0 if none)
    std::vector<std::vector<double>> coords;  ///< x0, y0, x1, y1, ... per polygon
    std::vector<BBox> bbox;
    bool empty() const { return coords.empty(); }
};

PolygonSet make_polygon_set(const PolygonCollection& polygons);

/// Cell outlines of the molecules projected onto x/y: the boundary estimation
/// a 2D run would use on these points with the given assignment. Reports of 3D
/// runs draw these; the per-layer polygon stack is never drawn, so the outlines
/// look the same as in a 2D report.
PolygonCollection projected_polygons_2d(const std::vector<double>& x,
                                        const std::vector<double>& y,
                                        const std::vector<int>& assignment,
                                        const std::vector<std::string>* cell_names = nullptr,
                                        PolygonStyle style = PolygonStyle::Smooth);

/// SVG path data ("M x y L ... Z") of the polygons that intersect the
/// window, in window pixel coordinates rounded to 0.1 px.
std::string polygons_svg_path(const PolygonSet& polygons, const RasterWindow& win);

/// Cell outlines as one raster layer, for the whole-tissue overview and the
/// map views: the ring of every polygon that intersects the window, drawn
/// black on a transparent background in `line_px` px lines (1 = hairlines).
/// Polygons smaller than `min_cell_px` pixels are skipped, so that a whole
/// slide with millions of tiny cells does not turn into a solid tint. The
/// report shows the layer white on dark backgrounds with a CSS filter.
Image8 outline_raster(const PolygonSet& polygons, const RasterWindow& win, int line_px = 1,
                      double min_cell_px = 0.0);

/// Median cell size (longer side of the polygon bounding box) in window
/// pixels; 0 without polygons.
double median_cell_size_px(const PolygonSet& polygons, const RasterWindow& win);

/// Whether the outline layer of a whole-tissue view is worth drawing, and
/// whether its toggle starts on: cells must be at least 3 px wide for an
/// outline to show at that resolution, and 8 px wide for outlines on by
/// default (otherwise millions of tiny rings only tint the tissue).
bool outline_layer_state(const PolygonSet& polygons, const RasterWindow& win, bool& default_on);

} // namespace baysor
