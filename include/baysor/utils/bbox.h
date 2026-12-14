#pragma once

// One bounding box type for the chunk pipeline and the reports: the four
// edges and the loops that grow or test a box.

#include <algorithm>
#include <cmath>

namespace baysor {

struct BBox {
    double x_min = 0.0, y_min = 0.0, x_max = 0.0, y_max = 0.0;

    double width() const { return x_max - x_min; }
    double height() const { return y_max - y_min; }

    /// Grow the box by the point (x, y).
    void add(double x, double y) {
        x_min = std::min(x_min, x);
        x_max = std::max(x_max, x);
        y_min = std::min(y_min, y);
        y_max = std::max(y_max, y);
    }
    /// Grow the box by `o`.
    void add(const BBox& o) {
        x_min = std::min(x_min, o.x_min);
        x_max = std::max(x_max, o.x_max);
        y_min = std::min(y_min, o.y_min);
        y_max = std::max(y_max, o.y_max);
    }
    bool contains(double x, double y) const {
        return x >= x_min && x <= x_max && y >= y_min && y <= y_max;
    }
    bool intersects(const BBox& o) const {
        return !(o.x_min > x_max || o.x_max < x_min || o.y_min > y_max || o.y_max < y_min);
    }
};

} // namespace baysor
