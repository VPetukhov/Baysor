#pragma once

// Smoothed spatial maps of the HTML reports: Gaussian kernel estimates on a
// display raster.
//
// Points are splatted bilinearly onto the raster and blurred with a separable
// Gaussian (a cascade of three box filters), so a map costs O(pixels) however
// many points there are. With K_h the Gaussian of bandwidth h (standard
// deviation, um) normalised to integrate to 1:
//
//   density(x) = sum_i K_h(x - x_i)                      points per um^2
//   value(x)   = sum_i w_i K_h(x - x_i) / sum_i K_h(x - x_i)
//   n_eff(x)   = (sum_i K_h)^2 / sum_i K_h^2              effective points in the kernel
//
// sum_i K_h^2 is computed exactly from a second blur, using
// K_h(d)^2 = K_{h/sqrt 2}(d) / (4 pi h^2); for a uniform density rho,
// n_eff = 4 pi h^2 rho.

#include "baysor/reporting/report_image.h"
#include "baysor/reporting/report_raster.h"

#include <cstdint>
#include <vector>

namespace baysor {

/// In-place Gaussian blur with standard deviation sigma_px pixels of a
/// width x height raster, approximated by three box filters; values outside
/// the raster count as 0. Rows and columns are processed in parallel; the
/// result does not depend on the thread count. sigma_px <= 0 is a no-op.
void gaussian_blur(std::vector<float>& img, int width, int height, double sigma_px);

/// Add each point's weight (1 without weights) to the four pixels around it
/// (bilinear weights; pixel centres at x0 + (i + 0.5) * um_per_px). Points
/// with include[i] == 0 are skipped. `out` must have width * height values.
void splat_points(const RasterWindow& win, const std::vector<double>& x, const std::vector<double>& y,
                  const std::vector<float>* weights, const std::vector<uint8_t>* include,
                  std::vector<float>& out);

struct KernelEstimate {
    std::vector<float> value;    ///< weighted mean (NaN where the density is ~0); empty without weights
    std::vector<float> density;  ///< points per um^2
    std::vector<float> n_eff;    ///< effective number of points in the kernel; empty unless requested
};

/// Gaussian kernel estimate of bandwidth h_um on the raster (see the file
/// comment) over the points with include[i] != 0 (all without `include`).
KernelEstimate kernel_estimate(const RasterWindow& win, const std::vector<double>& x, const std::vector<double>& y,
                               const std::vector<float>* weights, const std::vector<uint8_t>* include,
                               double h_um, bool with_n_eff = true);

/// Palette of a map image: index 0..kMapLevels-1 encodes the value linearly
/// from lo to hi, kMapLowSupport is "too little support" (light grey) and
/// kMapOutside is transparent (outside tissue).
constexpr int kMapLevels = 254;
constexpr int kMapLowSupport = 254;
constexpr int kMapOutside = 255;

struct MapPalette {
    std::vector<Rgb> rgb;
    std::vector<uint8_t> alpha;
};

/// Viridis value palette (reversed: low values yellow) plus the two special entries.
MapPalette value_palette(bool reverse);

/// Categorical palette for k = 0..n-1 (categorical_color) plus the special entries.
MapPalette categorical_palette(int n);

/// Pixel states of a map.
enum MapState : uint8_t { kMapOk = 0, kMapLow = 1, kMapOut = 2 };

/// Index image of a map: values quantised to 0..kMapLevels-1 between lo and
/// hi (clamped), or the special indices by state. NaN values count as outside.
Image8 map_index_image(const std::vector<float>& values, const std::vector<uint8_t>& state,
                       int width, int height, double lo, double hi);

/// Value of index k of map_index_image (NaN for the special indices).
double map_index_value(int k, double lo, double hi);

/// Crop of a one-channel image (for tiles).
Image8 crop_image(const Image8& img, int x0, int y0, int w, int h);

/// Downscale a one-channel map index image by an integer factor (for
/// thumbnails). A block becomes special (low support / outside) when most of
/// its pixels are; otherwise it takes the mean of its value indices, or their
/// most frequent index when `categorical`.
Image8 downscale_index_image(const Image8& img, int factor, bool categorical);

} // namespace baysor
