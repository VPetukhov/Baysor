// Shared TIFF writers for the test suite: uncompressed / deflate scanline
// images (masks and label images) that the data-loading and reporting tests
// feed to the readers.
#pragma once

#include <tiffio.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace baysor_test {

/// Writes `h` rows of `bytes_per_row` bytes from `row_bytes` (row-major) as a
/// TIFF of `w` x `h` pixels, `bps` bits per sample and `spp` samples per
/// pixel (photometric RGB when `spp == 3`). Returns `path` for convenience.
inline std::string write_tiff(const std::filesystem::path& path,
                              const uint8_t* row_bytes, std::size_t bytes_per_row,
                              uint32_t w, uint32_t h, uint16_t bps, uint16_t spp = 1,
                              bool deflate = false) {
    TIFF* tif = TIFFOpen(path.string().c_str(), "w");
    EXPECT_NE(tif, nullptr) << path;
    if (!tif) return path.string();
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, w);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, h);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, spp);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, bps);
    TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, spp == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, h);
    if (deflate) TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_DEFLATE);
    for (uint32_t row = 0; row < h; ++row) {
        auto* row_ptr = const_cast<uint8_t*>(row_bytes + static_cast<std::size_t>(row) * bytes_per_row);
        EXPECT_EQ(TIFFWriteScanline(tif, row_ptr, row, 0), 1);
    }
    TIFFClose(tif);
    return path.string();
}

/// An 8*sizeof(T)-bit single-sample image of the `w` x `h` pixels.
template<class T>
std::string write_tiff_mask(const std::filesystem::path& path,
                            const std::vector<T>& pixels, uint32_t w, uint32_t h) {
    return write_tiff(path, reinterpret_cast<const uint8_t*>(pixels.data()),
                      static_cast<std::size_t>(w) * sizeof(T), w, h,
                      static_cast<uint16_t>(8 * sizeof(T)));
}

} // namespace baysor_test
