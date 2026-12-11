#include "baysor/reporting/report_raster.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>

namespace baysor {

BBox points_bbox(const std::vector<double>& x, const std::vector<double>& y) {
    BBox b;
    if (x.empty() || y.empty()) return b;
    auto [xmn, xmx] = std::minmax_element(x.begin(), x.end());
    auto [ymn, ymx] = std::minmax_element(y.begin(), y.end());
    b.xmin = *xmn; b.xmax = *xmx;
    b.ymin = *ymn; b.ymax = *ymx;
    return b;
}

RasterWindow window_for_bbox(const BBox& box, double um_per_px) {
    RasterWindow w;
    w.x0 = box.xmin;
    w.y0 = box.ymin;
    w.um_per_px = um_per_px > 0 ? um_per_px : 1.0;
    w.width = std::max(1, static_cast<int>(std::ceil(box.width() / w.um_per_px)));
    w.height = std::max(1, static_cast<int>(std::ceil(box.height() / w.um_per_px)));
    return w;
}

RasterWindow centered_window(double cx, double cy, double side_um, int side_px) {
    RasterWindow w;
    w.width = w.height = std::max(1, side_px);
    w.um_per_px = side_um / w.width;
    w.x0 = cx - side_um / 2;
    w.y0 = cy - side_um / 2;
    return w;
}

// ---------------------------------------------------------------------------
// SpatialIndex
// ---------------------------------------------------------------------------

SpatialIndex::SpatialIndex(const std::vector<double>& x, const std::vector<double>& y, double cell_um)
    : x_(&x), y_(&y), cell_(cell_um > 0 ? cell_um : 1.0) {
    const BBox b = points_bbox(x, y);
    x0_ = b.xmin;
    y0_ = b.ymin;
    nx_ = std::max(1, static_cast<int>(b.width() / cell_) + 1);
    ny_ = std::max(1, static_cast<int>(b.height() / cell_) + 1);
    const std::int64_t n = static_cast<std::int64_t>(x.size());
    std::vector<int> cell_of(static_cast<std::size_t>(n));
    start_.assign(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_) + 1, 0);
    for (std::int64_t i = 0; i < n; ++i) {
        const int cx = std::clamp(static_cast<int>((x[i] - x0_) / cell_), 0, nx_ - 1);
        const int cy = std::clamp(static_cast<int>((y[i] - y0_) / cell_), 0, ny_ - 1);
        cell_of[static_cast<std::size_t>(i)] = cy * nx_ + cx;
        start_[static_cast<std::size_t>(cell_of[static_cast<std::size_t>(i)]) + 1]++;
    }
    std::partial_sum(start_.begin(), start_.end(), start_.begin());
    ids_.resize(static_cast<std::size_t>(n));
    std::vector<Offset> pos(start_.begin(), start_.end() - 1);
    for (std::int64_t i = 0; i < n; ++i) {
        ids_[static_cast<std::size_t>(pos[cell_of[static_cast<std::size_t>(i)]]++)] = i;
    }  // ascending within a cell
}

std::vector<std::int64_t> SpatialIndex::query(double xmin, double ymin, double xmax,
                                             double ymax) const {
    std::vector<std::int64_t> out;
    if (!x_ || ids_.empty() || xmax < xmin || ymax < ymin) return out;
    const int cx0 = std::clamp(static_cast<int>(std::floor((xmin - x0_) / cell_)), 0, nx_ - 1);
    const int cx1 = std::clamp(static_cast<int>(std::floor((xmax - x0_) / cell_)), 0, nx_ - 1);
    const int cy0 = std::clamp(static_cast<int>(std::floor((ymin - y0_) / cell_)), 0, ny_ - 1);
    const int cy1 = std::clamp(static_cast<int>(std::floor((ymax - y0_) / cell_)), 0, ny_ - 1);
    const auto& x = *x_;
    const auto& y = *y_;
    for (int cy = cy0; cy <= cy1; ++cy) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            const std::size_t c = static_cast<std::size_t>(cy) * static_cast<std::size_t>(nx_) +
                                  static_cast<std::size_t>(cx);
            for (Offset k = start_[c]; k < start_[c + 1]; ++k) {
                const std::int64_t i = ids_[static_cast<std::size_t>(k)];
                if (x[static_cast<std::size_t>(i)] >= xmin && x[static_cast<std::size_t>(i)] <= xmax &&
                    y[static_cast<std::size_t>(i)] >= ymin && y[static_cast<std::size_t>(i)] <= ymax) {
                    out.push_back(i);
                }
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// ---------------------------------------------------------------------------
// Molecule rendering
// ---------------------------------------------------------------------------

Image8 render_molecules(const RasterWindow& win,
                        const std::vector<double>& x,
                        const std::vector<double>& y,
                        const std::vector<uint32_t>& rgb,
                        const std::vector<std::int64_t>& ids,
                        int radius_px) {
    Image8 img(win.width, win.height, 4, 0);
    const size_t n_px = static_cast<size_t>(win.width) * win.height;
    std::vector<uint32_t> sr(n_px, 0), sg(n_px, 0), sb(n_px, 0), cnt(n_px, 0);
    const int r = std::max(0, radius_px);
    const int r2 = r * r + r;  // slightly rounder discs than r*r for small radii
    for (std::int64_t i : ids) {
        const std::size_t iu = static_cast<std::size_t>(i);
        const int px = static_cast<int>(std::floor((x[iu] - win.x0) / win.um_per_px));
        const int py = static_cast<int>(std::floor((y[iu] - win.y0) / win.um_per_px));
        if (px < -r || py < -r || px >= win.width + r || py >= win.height + r) continue;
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
    }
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

// ---------------------------------------------------------------------------
// Grids
// ---------------------------------------------------------------------------

int Grid::cell(double x, double y) const {
    const double fx = (x - x0) / bin, fy = (y - y0) / bin;
    if (!(fx >= 0) || !(fy >= 0)) return -1;
    const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
    if (ix >= nx || iy >= ny) return -1;
    return iy * nx + ix;
}

Grid make_grid(const BBox& box, double bin) {
    Grid g;
    g.bin = bin > 0 ? bin : 1.0;
    g.x0 = box.xmin;
    g.y0 = box.ymin;
    // +1e-9 keeps the points on the max edge inside the last bin.
    g.nx = std::max(1, static_cast<int>(std::floor(box.width() / g.bin + 1e-9)) + 1);
    g.ny = std::max(1, static_cast<int>(std::floor(box.height() / g.bin + 1e-9)) + 1);
    return g;
}

std::vector<int> grid_cells(const Grid& grid, const std::vector<double>& x, const std::vector<double>& y) {
    std::vector<int> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = grid.cell(x[i], y[i]);
    return out;
}

Image8 grid_to_image(const Grid& grid, const std::vector<double>& values,
                     double vmin, double vmax, bool reverse) {
    Image8 img(grid.nx, grid.ny, 4, 0);
    const double range = (vmax > vmin) ? (vmax - vmin) : 1.0;
    for (int i = 0; i < grid.size() && i < static_cast<int>(values.size()); ++i) {
        const double v = values[i];
        if (!std::isfinite(v)) continue;
        double t = (v - vmin) / range;
        if (reverse) t = 1.0 - t;
        const Rgb c = viridis(t);
        uint8_t* p = img.pixels.data() + 4 * static_cast<size_t>(i);
        p[0] = c.r; p[1] = c.g; p[2] = c.b; p[3] = 255;
    }
    return img;
}

Image8 grid_to_categorical_image(const Grid& grid, const std::vector<int>& values) {
    Image8 img(grid.nx, grid.ny, 4, 0);
    for (int i = 0; i < grid.size() && i < static_cast<int>(values.size()); ++i) {
        if (values[i] < 0) continue;
        const Rgb c = categorical_color(values[i]);
        uint8_t* p = img.pixels.data() + 4 * static_cast<size_t>(i);
        p[0] = c.r; p[1] = c.g; p[2] = c.b; p[3] = 255;
    }
    return img;
}

double finite_quantile(const std::vector<double>& values, double q) {
    std::vector<double> v;
    v.reserve(values.size());
    for (double x : values) if (std::isfinite(x)) v.push_back(x);
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    const double pos = std::clamp(q, 0.0, 1.0) * (v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (pos - lo) * (v[hi] - v[lo]);
}

// ---------------------------------------------------------------------------
// Polygons
// ---------------------------------------------------------------------------

PolygonCollection projected_polygons_2d(const std::vector<double>& x,
                                        const std::vector<double>& y,
                                        const std::vector<int>& assignment,
                                        const std::vector<std::string>* cell_names,
                                        PolygonStyle style) {
    const std::size_t n = x.size();
    if (n == 0 || y.size() != n || assignment.size() != n) return {};
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        // The polygon stage keeps per-molecule buffers indexed by 32-bit
        // per-cell bookkeeping (see Component::maximize_indexed). Report it as
        // the report limit it is, not as a bare length error.
        throw std::length_error(
            "the HTML report's cell outlines are not produced for more than "
            "2,147,483,647 molecules (the polygon stage's per-cell bookkeeping "
            "is 32-bit); the segmentation outputs themselves are complete. Use "
            "--no-plot or split the slide.");
    }
    Eigen::MatrixXd pos(2, static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        pos(0, static_cast<Eigen::Index>(i)) = x[i];
        pos(1, static_cast<Eigen::Index>(i)) = y[i];
    }
    return boundary_polygons(pos, assignment, cell_names, 0.01, style);
}

PolygonSet make_polygon_set(const PolygonCollection& polygons) {
    struct Item { int id; const std::string* name; const Eigen::MatrixXd* m; };
    std::vector<Item> items;
    items.reserve(polygons.size());
    for (const auto& [name, poly] : polygons) {
        int id = 0;
        const size_t us = name.find_last_of('_');
        const std::string digits = (us == std::string::npos) ? name : name.substr(us + 1);
        if (!digits.empty() && digits.find_first_not_of("0123456789") == std::string::npos && digits.size() < 10) {
            id = std::stoi(digits);
        }
        items.push_back({id, &name, &poly});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return a.id != b.id ? a.id < b.id : *a.name < *b.name;
    });

    PolygonSet set;
    for (const auto& it : items) {
        const Eigen::MatrixXd& p = *it.m;
        int n = 0;
        bool cols = false;
        if (p.rows() == 2 && p.cols() >= 2) { n = static_cast<int>(p.cols()); cols = true; }
        else if (p.cols() == 2 && p.rows() >= 2) { n = static_cast<int>(p.rows()); }
        else continue;
        std::vector<double> c;
        c.reserve(2 * n);
        BBox b{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
               -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
        for (int i = 0; i < n; ++i) {
            const double x = cols ? p(0, i) : p(i, 0);
            const double y = cols ? p(1, i) : p(i, 1);
            c.push_back(x);
            c.push_back(y);
            b.xmin = std::min(b.xmin, x); b.xmax = std::max(b.xmax, x);
            b.ymin = std::min(b.ymin, y); b.ymax = std::max(b.ymax, y);
        }
        set.cell_id.push_back(it.id);
        set.coords.push_back(std::move(c));
        set.bbox.push_back(b);
    }
    return set;
}

// ---------------------------------------------------------------------------
// Outline raster layer for the overview and map views
// ---------------------------------------------------------------------------

namespace {

// Pixel bounds of a polygon bbox in the window, clamped; false when the
// polygon misses the window.
bool pixel_bounds(const BBox& b, const RasterWindow& win, double& x0, double& y0, double& x1, double& y1) {
    if (!(b.xmax >= win.x0 && b.xmin <= win.x1() && b.ymax >= win.y0 && b.ymin <= win.y1())) return false;
    x0 = (b.xmin - win.x0) / win.um_per_px;
    y0 = (b.ymin - win.y0) / win.um_per_px;
    x1 = (b.xmax - win.x0) / win.um_per_px;
    y1 = (b.ymax - win.y0) / win.um_per_px;
    return x1 >= 0 && y1 >= 0 && x0 <= win.width && y0 <= win.height;
}

// Liang-Barsky clipping of a segment to the image rectangle [0, w-1] x [0, h-1].
bool clip_segment(double& x0, double& y0, double& x1, double& y1, int w, int h) {
    const double xmax = w - 1, ymax = h - 1;
    double t0 = 0, t1 = 1;
    const double dx = x1 - x0, dy = y1 - y0;
    const double p[4] = {-dx, dx, -dy, dy};
    const double q[4] = {x0, xmax - x0, y0, ymax - y0};
    for (int k = 0; k < 4; ++k) {
        if (p[k] == 0) {
            if (q[k] < 0) return false;
            continue;
        }
        const double r = q[k] / p[k];
        if (p[k] < 0) {
            if (r > t1) return false;
            if (r > t0) t0 = r;
        } else {
            if (r < t0) return false;
            if (r < t1) t1 = r;
        }
    }
    const double nx0 = x0 + t0 * dx, ny0 = y0 + t0 * dy;
    x1 = x0 + t1 * dx;
    y1 = y0 + t1 * dy;
    x0 = nx0;
    y0 = ny0;
    return true;
}

// Bresenham line into a black-on-transparent RGBA image; `thick` write one
// extra pixel to the right and down so that 2 px lines stay visible when the
// report is printed or scaled.
void draw_line(Image8& img, double fx0, double fy0, double fx1, double fy1, int thick) {
    if (!clip_segment(fx0, fy0, fx1, fy1, img.width, img.height)) return;
    int x0 = static_cast<int>(std::lround(fx0)), y0 = static_cast<int>(std::lround(fy0));
    const int x1 = static_cast<int>(std::lround(fx1)), y1 = static_cast<int>(std::lround(fy1));
    const int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    const int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    auto plot = [&](int x, int y) {
        if (x < 0 || y < 0 || x >= img.width || y >= img.height) return;
        for (int oy = 0; oy < thick; ++oy) {
            for (int ox = 0; ox < thick; ++ox) {
                if (x + ox >= img.width || y + oy >= img.height) continue;
                uint8_t* p = img.at(x + ox, y + oy);
                p[0] = 0; p[1] = 0; p[2] = 0; p[3] = 255;
            }
        }
    };
    for (;;) {
        plot(x0, y0);
        if (x0 == x1 && y0 == y1) break;
        const int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

} // namespace

Image8 outline_raster(const PolygonSet& polygons, const RasterWindow& win, int line_px, double min_cell_px) {
    Image8 img(win.width, win.height, 4);
    const int thick = std::clamp(line_px, 1, 3);
    for (size_t k = 0; k < polygons.coords.size(); ++k) {
        double px0, py0, px1, py1;
        if (!pixel_bounds(polygons.bbox[k], win, px0, py0, px1, py1)) continue;
        // Cells a pixel or two wide merge into a tint at this resolution.
        if (min_cell_px > 0 && std::max(px1 - px0, py1 - py0) < min_cell_px) continue;
        const auto& c = polygons.coords[k];
        const size_t n = c.size() / 2;
        if (n < 2) continue;
        for (size_t i = 0; i < n; ++i) {
            const size_t j = (i + 1) % n;
            draw_line(img, (c[2 * i] - win.x0) / win.um_per_px, (c[2 * i + 1] - win.y0) / win.um_per_px,
                      (c[2 * j] - win.x0) / win.um_per_px, (c[2 * j + 1] - win.y0) / win.um_per_px, thick);
        }
    }
    return img;
}

bool outline_layer_state(const PolygonSet& polygons, const RasterWindow& win, bool& default_on) {
    default_on = false;
    if (polygons.empty() || win.width <= 0 || win.height <= 0) return false;
    const double cell_px = median_cell_size_px(polygons, win);
    // Cells a couple of pixels wide merge into a tint at this resolution.
    if (cell_px < 3.0) return false;
    default_on = cell_px >= 8.0;
    return true;
}

double median_cell_size_px(const PolygonSet& polygons, const RasterWindow& win) {
    std::vector<double> sizes;
    for (size_t k = 0; k < polygons.coords.size(); ++k) {
        double px0, py0, px1, py1;
        if (!pixel_bounds(polygons.bbox[k], win, px0, py0, px1, py1)) continue;
        sizes.push_back(std::max(px1 - px0, py1 - py0));
    }
    if (sizes.empty()) return 0.0;
    return finite_quantile(sizes, 0.5);
}

std::string polygons_svg_path(const PolygonSet& polygons, const RasterWindow& win) {
    std::string d;
    char buf[64];
    const double x1 = win.x1(), y1 = win.y1();
    for (size_t k = 0; k < polygons.coords.size(); ++k) {
        const BBox& b = polygons.bbox[k];
        if (b.xmax < win.x0 || b.xmin > x1 || b.ymax < win.y0 || b.ymin > y1) continue;
        const auto& c = polygons.coords[k];
        for (size_t i = 0; i + 1 < c.size(); i += 2) {
            const double px = (c[i] - win.x0) / win.um_per_px;
            const double py = (c[i + 1] - win.y0) / win.um_per_px;
            std::snprintf(buf, sizeof buf, "%c%.1f %.1f", i == 0 ? 'M' : 'L', px, py);
            d += buf;
        }
        d += 'Z';
    }
    return d;
}

} // namespace baysor
