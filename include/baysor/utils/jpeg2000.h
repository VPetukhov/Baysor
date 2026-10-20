#pragma once

#include <cstdint>
#include <vector>

namespace baysor {

/// TIFF schemes used for JPEG 2000 (Adobe and Aperio variants).
bool is_jpeg2000_compression(uint16_t compression);

/// Decode a raw TIFF tile/strip with OpenJPEG, to native-endian interleaved
/// samples. OpenJPEG does not depend on libtiff having a JPEG 2000 codec.
/// Dimensions, component sampling, precision and signedness are checked against
/// the TIFF tags; edge tiles may be smaller and are zero-padded.
void decode_jpeg2000(const std::vector<uint8_t>& encoded, std::vector<uint8_t>& decoded,
                     uint32_t width, uint32_t height, uint16_t samples,
                     uint16_t bits, uint16_t sample_format);

} // namespace baysor
