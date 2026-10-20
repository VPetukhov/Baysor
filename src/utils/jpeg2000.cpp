#include "baysor/utils/jpeg2000.h"

#include <openjpeg.h>
#include <tiffio.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace baysor {

bool is_jpeg2000_compression(uint16_t compression) {
    return compression == 34712 || compression == 33003 || compression == 33005;
}

namespace {
struct Input {
    const std::vector<uint8_t>* bytes;
    size_t position = 0;
};
OPJ_SIZE_T read_bytes(void* dst, OPJ_SIZE_T count, void* user) {
    auto& in = *static_cast<Input*>(user);
    count = std::min(count, in.bytes->size() - in.position);
    if (count == 0) return static_cast<OPJ_SIZE_T>(-1);
    std::memcpy(dst, in.bytes->data() + in.position, count);
    in.position += count;
    return count;
}
OPJ_OFF_T skip_bytes(OPJ_OFF_T count, void* user) {
    auto& in = *static_cast<Input*>(user);
    if (count < 0 || static_cast<uint64_t>(count) > in.bytes->size() - in.position) return -1;
    in.position += static_cast<size_t>(count);
    return count;
}
OPJ_BOOL seek_bytes(OPJ_OFF_T position, void* user) {
    auto& in = *static_cast<Input*>(user);
    if (position < 0 || static_cast<uint64_t>(position) > in.bytes->size()) return OPJ_FALSE;
    in.position = static_cast<size_t>(position);
    return OPJ_TRUE;
}
void error_message(const char* message, void* user) {
    auto& error = *static_cast<std::string*>(user);
    if (error.size() < 2048) error += message;
}
void ignore_message(const char*, void*) {}
} // namespace

void decode_jpeg2000(const std::vector<uint8_t>& encoded, std::vector<uint8_t>& decoded,
                     uint32_t width, uint32_t height, uint16_t samples,
                     uint16_t bits, uint16_t sample_format) {
    auto fail = [](const std::string& why) { throw std::runtime_error("JPEG 2000: " + why); };
    if (encoded.empty()) fail("empty tile");
    if (!width || !height || !samples || (bits != 8 && bits != 16 && bits != 32) ||
        (sample_format != SAMPLEFORMAT_UINT && sample_format != SAMPLEFORMAT_INT)) {
        fail("unsupported TIFF sample layout");
    }
    const size_t stride = static_cast<size_t>(width) * samples * (bits / 8);
    if (stride / width / samples != bits / 8 || height > std::numeric_limits<size_t>::max() / stride) {
        fail("tile size overflow");
    }
    Input input{&encoded};
    std::unique_ptr<opj_stream_t, decltype(&opj_stream_destroy)> stream(
        opj_stream_create(65536, OPJ_TRUE), opj_stream_destroy);
    // Raw codestreams start FF 4F; JP2 files start with a signature box.
    const auto kind = encoded.size() >= 2 && encoded[0] == 0xff && encoded[1] == 0x4f ? OPJ_CODEC_J2K : OPJ_CODEC_JP2;
    std::unique_ptr<opj_codec_t, decltype(&opj_destroy_codec)> codec(opj_create_decompress(kind), opj_destroy_codec);
    if (!stream || !codec) fail("cannot allocate decoder");
    opj_stream_set_user_data(stream.get(), &input, nullptr);
    opj_stream_set_user_data_length(stream.get(), encoded.size());
    opj_stream_set_read_function(stream.get(), read_bytes);
    opj_stream_set_skip_function(stream.get(), skip_bytes);
    opj_stream_set_seek_function(stream.get(), seek_bytes);
    std::string error;
    opj_set_error_handler(codec.get(), error_message, &error);
    opj_set_warning_handler(codec.get(), ignore_message, nullptr);
    opj_set_info_handler(codec.get(), ignore_message, nullptr);
    opj_dparameters_t params;
    opj_set_default_decoder_parameters(&params);
    if (!opj_setup_decoder(codec.get(), &params)) fail("cannot set up decoder");
    opj_codec_set_threads(codec.get(), 1);
    opj_image_t* raw_image = nullptr;
    const bool header_ok = opj_read_header(stream.get(), codec.get(), &raw_image);
    std::unique_ptr<opj_image_t, decltype(&opj_image_destroy)> image(raw_image, opj_image_destroy);
    if (!header_ok || !image) fail("invalid header: " + error);
    // Check BEFORE decoding: do not allocate a malformed tile's huge output.
    if (image->numcomps != samples) fail("component count differs from TIFF tags");
    for (uint16_t k = 0; k < samples; ++k) {
        const auto& c = image->comps[k];
        if (!c.w || !c.h || c.w > width || c.h > height || c.dx != 1 || c.dy != 1 ||
            c.prec > bits || c.prec == 0 || c.sgnd != (sample_format == SAMPLEFORMAT_INT) ||
            c.w != image->comps[0].w || c.h != image->comps[0].h) {
            fail("component dimensions/precision differ from TIFF tags");
        }
    }
    if (!opj_decode(codec.get(), stream.get(), image.get()) || !opj_end_decompress(codec.get(), stream.get())) {
        fail("cannot decode tile: " + error);
    }
    decoded.assign(stride * height, 0);
    for (uint16_t k = 0; k < samples; ++k) {
        const auto& c = image->comps[k];
        for (uint32_t y = 0; y < c.h; ++y) for (uint32_t x = 0; x < c.w; ++x) {
            const auto v = c.data[static_cast<size_t>(y) * c.w + x];
            auto* dst = decoded.data() + y * stride + (static_cast<size_t>(x) * samples + k) * (bits / 8);
            // memcpy avoids alignment assumptions and emits host byte order,
            // just like TIFFReadTile (raw compressed bytes need no swapping).
            if (bits == 8) { const uint8_t s = static_cast<uint8_t>(v); std::memcpy(dst, &s, 1); }
            else if (bits == 16) { const uint16_t s = static_cast<uint16_t>(v); std::memcpy(dst, &s, 2); }
            else { const uint32_t s = static_cast<uint32_t>(v); std::memcpy(dst, &s, 4); }
        }
    }
}

} // namespace baysor
