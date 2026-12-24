#pragma once

// Stain images (DAPI, membrane, ...) shown under the molecules in the HTML
// reports. Images are used only for display.
//
// A TIFF is read once (whole strips or rows of tiles) and resampled on the
// fly into a list of report windows: within a page every output pixel is the
// mean of the image pixels whose centres fall into it (the nearest pixel when
// the window is finer than the image), and pages are combined with a maximum
// projection. A window at least 2x coarser than the image reads the coarsest
// reduced level of the TIFF pyramid that is no larger than its output pixels
// (SubIFD levels, or reduced pages of the top-level chain); finer windows, and
// images without a pyramid, read the full-resolution pages. Memory is two
// float buffers per window plus one decoded strip (or one row of tiles), so a
// stack is never held in memory and only the strips that intersect the
// windows are decoded.

#include "baysor/reporting/report_image.h"
#include "baysor/reporting/report_raster.h"

#include <string>
#include <utility>
#include <vector>

namespace baysor {

/// One stain image and its registration to molecule coordinates: image
/// pixel (col, row) covers x in origin_x + [col, col + 1) * pixel_size and
/// y in origin_y + [row, row + 1) * pixel_size (micrometres).
struct StainImageSpec {
    std::string name;
    std::string path;
    double pixel_size_um = 0.0;
    double origin_x_um = 0.0;
    double origin_y_um = 0.0;
};

/// Split a `--image` argument "NAME=PATH". Throws std::invalid_argument when
/// the name or the path is empty or '=' is missing.
std::pair<std::string, std::string> parse_image_arg(const std::string& arg);

/// Parse "X,Y" (micrometres). Throws std::invalid_argument.
std::pair<double, double> parse_image_origin(const std::string& value);

struct StainImageInfo {
    int width = 0;
    int height = 0;
    int n_pages = 0;          ///< pages of the main image size that were projected (1 when only a pyramid level was read)
    int bits_per_sample = 0;
    int samples_per_pixel = 0;
    bool tiled = false;
};

/// Resample the image into each window (see the file comment). Returns one
/// row-major float buffer of width * height values per window; pixels
/// outside the image are 0. Supported: 8/16/32-bit unsigned or signed
/// integer and 32/64-bit float samples, any compression libtiff decodes,
/// strips or tiles; several samples per pixel are averaged. Throws
/// std::runtime_error when the file cannot be read.
std::vector<std::vector<float>> read_stain_windows(const StainImageSpec& spec,
                                                   const std::vector<RasterWindow>& windows,
                                                   StainImageInfo* info = nullptr);

/// Display range of a stain: the lo_q and hi_q quantiles of the positive
/// values (the report's quantile rule, finite_quantile).
struct StainContrast {
    double lo = 0.0;
    double hi = 1.0;
};

StainContrast estimate_stain_contrast(const std::vector<float>& values,
                                      double lo_q = 0.005, double hi_q = 0.998);

/// Map values linearly from [lo, hi] to 0..255 gray.
Image8 stain_to_gray(const std::vector<float>& values, int width, int height, const StainContrast& contrast);

} // namespace baysor
