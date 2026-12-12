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

/// Count rasters of one pass over the points: `total` counts every splatted
/// point, `channels[c]` accumulates the weights of channel c.
struct SplatCounts {
    std::vector<float> total;                    ///< empty when not requested
    std::vector<std::vector<float>> channels;    ///< one raster per channel
};

/// One pass writes several count rasters, so a map family that shares its
/// points (one base count plus several weighted sums, or a label per point)
/// needs one pass instead of one per map. Point i adds 1 to `total` (when
/// `count`), weight[c][i] to channel c, and 1 to channel weights.size() +
/// labels[i] when `labels` is given and labels[i] >= 0, for the points with
/// include[i] != 0 (all without `include`). A non-finite weight skips the point
/// for that channel only. Every raster receives its points in molecule order,
/// so it equals the splat of the single map it replaces.
void splat_rasters(const RasterWindow& win, const std::vector<double>& x, const std::vector<double>& y,
                   const std::vector<const std::vector<float>*>& weights, const std::vector<int>* labels,
                   int n_labels, bool count, const std::vector<uint8_t>* include, SplatCounts& out);

/// Blurred count rasters of SplatCounts (see the file comment).
struct BlurredCounts {
    std::vector<float> total;                     ///< blurred total (empty when not splatted)
    std::vector<std::vector<float>> channels;     ///< blurred channels
    std::vector<float> n_eff;                     ///< effective count of the total; empty unless requested
};
BlurredCounts blur_splats(const RasterWindow& win, SplatCounts counts, double h_um, bool with_n_eff);

/// Turn every channel into channel / total in place (NaN where the total is
/// ~0: the rule of kernel_estimate's `value`).
void channels_to_ratio(std::vector<std::vector<float>>& channels, const std::vector<float>& total);

/// Multiply a blurred count raster by 1 / pixel area, as kernel_estimate
/// returns its density.
void to_density(std::vector<float>& blurred, const RasterWindow& win);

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

/// Crop of a one-channel image (for tiles).
Image8 crop_image(const Image8& img, int x0, int y0, int w, int h);

/// Downscale a one-channel map index image by an integer factor (for
/// thumbnails). A block becomes special (low support / outside) when most of
/// its pixels are; otherwise it takes the mean of its value indices, or their
/// most frequent index when `categorical`.
Image8 downscale_index_image(const Image8& img, int factor, bool categorical);

} // namespace baysor
