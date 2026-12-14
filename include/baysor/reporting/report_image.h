#pragma once

// Small image helpers for the HTML reports: 8-bit images, PNG encoding,
// base64 data URIs and colour maps. No third-party dependency beyond zlib.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace baysor {

/// 8-bit image, row-major, `channels` bytes per pixel (1 = gray, 3 = RGB,
/// 4 = RGBA).
struct Image8 {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<uint8_t> pixels;

    Image8() = default;
    Image8(int w, int h, int c, uint8_t fill = 0)
        : width(w), height(h), channels(c),
          pixels(static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(c), fill) {}

    bool empty() const { return pixels.empty(); }
    uint8_t* at(int x, int y) {
        return pixels.data() + (static_cast<size_t>(y) * width + x) * channels;
    }
    const uint8_t* at(int x, int y) const {
        return pixels.data() + (static_cast<size_t>(y) * width + x) * channels;
    }
};

struct Rgb {
    uint8_t r = 0, g = 0, b = 0;
};

/// Encode an image as PNG (colour type gray, RGB or RGBA by `channels`).
/// Rows use the adaptive filter heuristic of the PNG specification (the
/// filter with the smallest sum of absolute differences); `level` is the
/// zlib compression level. Throws std::invalid_argument for empty images or
/// unsupported channel counts.
std::vector<uint8_t> encode_png_image(const Image8& image, int level = 6);

/// Encode a one-channel image of palette indices as an 8-bit indexed PNG
/// (PLTE, plus tRNS when `alpha` is not empty: alpha per palette entry).
/// Smooth maps quantised to a palette compress far better than RGBA.
std::vector<uint8_t> encode_png_indexed(const Image8& index, const std::vector<Rgb>& palette,
                                        const std::vector<uint8_t>& alpha = {}, int level = 9);

/// Data URI of encode_png_indexed ("" for an empty image).
std::string png_indexed_data_uri(const Image8& index, const std::vector<Rgb>& palette,
                                 const std::vector<uint8_t>& alpha = {}, int level = 9);

/// Standard base64 (RFC 4648) with padding.
std::string base64_encode(const uint8_t* data, size_t size);

/// "data:image/png;base64,..." for the image ("" for an empty image).
std::string png_data_uri(const Image8& image, int level = 6);

/// PNG data URIs of several images, encoded concurrently on the thread pool.
std::vector<std::string> png_data_uris(const std::vector<const Image8*>& images, int level = 6);

/// Encode a gray (1-channel) image as a baseline JPEG (JFIF, standard
/// luminance tables scaled to `quality` 1..100 as in libjpeg). Used for the
/// stain images, which compress poorly as PNG. Throws std::invalid_argument
/// for empty or non-gray images.
std::vector<uint8_t> encode_jpeg_gray(const Image8& image, int quality = 85);

/// "data:image/jpeg;base64,..." of a gray image ("" for an empty image).
std::string jpeg_data_uri(const Image8& image, int quality = 85);

/// JPEG data URIs of several gray images, encoded concurrently.
std::vector<std::string> jpeg_data_uris(const std::vector<const Image8*>& images, int quality = 85);

/// Parse "#RRGGBB" (case-insensitive). Returns false and leaves `out`
/// unchanged for anything else.
bool parse_hex_color(const std::string& hex, Rgb& out);

/// "#RRGGBB" as the packed 0xRRGGBB of `pack_rgb`; `fallback` when the string
/// is not a colour.
std::uint32_t packed_hex_color(std::string_view hex, std::uint32_t fallback = 0);

/// `#RRGGBB` (upper case) of a packed 0xRRGGBB colour: the text the molecule
/// table's `ncv_color` column gets when the row is written.
std::string hex_color(std::uint32_t rgb);

std::string to_hex(Rgb c);

/// Viridis colour map (polynomial approximation), t clamped to [0, 1].
Rgb viridis(double t);

/// Categorical colour for 0-based category k: 20 distinct colours, then
/// cycled with alternating lighter/darker variants.
Rgb categorical_color(int k);

} // namespace baysor
