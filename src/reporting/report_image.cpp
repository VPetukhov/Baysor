#include "baysor/reporting/report_image.h"

#include "baysor/utils/thread_pool.h"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace baysor {

namespace {

void put32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v >> 24));
    out.push_back(static_cast<uint8_t>(v >> 16));
    out.push_back(static_cast<uint8_t>(v >> 8));
    out.push_back(static_cast<uint8_t>(v));
}

void append_chunk(std::vector<uint8_t>& out, const char* type, const uint8_t* data, size_t size) {
    put32(out, static_cast<uint32_t>(size));
    const size_t type_pos = out.size();
    out.insert(out.end(), type, type + 4);
    if (size > 0) out.insert(out.end(), data, data + size);
    uLong crc = crc32(0L, Z_NULL, 0);
    crc = crc32(crc, out.data() + type_pos, static_cast<uInt>(4 + size));
    put32(out, static_cast<uint32_t>(crc));
}

inline uint8_t paeth(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

// Filter one row with filter type `f` into out[1..]; returns the heuristic
// cost (sum of the filtered bytes as signed values).
long filter_row(int f, const uint8_t* cur, const uint8_t* prev, size_t stride, int bpp, uint8_t* out) {
    long cost = 0;
    out[0] = static_cast<uint8_t>(f);
    for (size_t i = 0; i < stride; ++i) {
        const int a = (i >= static_cast<size_t>(bpp)) ? cur[i - bpp] : 0;
        const int b = prev ? prev[i] : 0;
        const int c = (prev && i >= static_cast<size_t>(bpp)) ? prev[i - bpp] : 0;
        uint8_t v = cur[i];
        switch (f) {
            case 1: v = static_cast<uint8_t>(v - a); break;
            case 2: v = static_cast<uint8_t>(v - b); break;
            case 3: v = static_cast<uint8_t>(v - ((a + b) >> 1)); break;
            case 4: v = static_cast<uint8_t>(v - paeth(a, b, c)); break;
            default: break;
        }
        out[1 + i] = v;
        cost += (v < 128) ? v : 256 - v;
    }
    return cost;
}

std::string data_uri(const char* mime, const std::vector<uint8_t>& bytes) {
    return std::string("data:") + mime + ";base64," + base64_encode(bytes.data(), bytes.size());
}

// Encode every non-empty image as a data URI on the thread pool, in input order.
template <class Enc>
std::vector<std::string> data_uris_of(const std::vector<const Image8*>& images, const char* mime,
                                      Enc encode) {
    std::vector<std::string> uris(images.size());
    parallel_for(0, static_cast<std::int64_t>(images.size()), 1, [&](std::int64_t i) {
        const Image8* img = images[static_cast<size_t>(i)];
        if (img && !img->empty()) uris[static_cast<size_t>(i)] = data_uri(mime, encode(*img));
    });
    return uris;
}

std::vector<uint8_t> encode_png_core(const Image8& image, int level, const std::vector<Rgb>* palette,
                                     const std::vector<uint8_t>* alpha) {
    if (image.empty() || image.width <= 0 || image.height <= 0) {
        throw std::invalid_argument("encode_png_image: empty image");
    }
    uint8_t colour_type = 0;
    switch (image.channels) {
        case 1: colour_type = palette ? 3 : 0; break;
        case 3: colour_type = 2; break;
        case 4: colour_type = 6; break;
        default: throw std::invalid_argument("encode_png_image: channels must be 1, 3 or 4");
    }
    if (palette && (image.channels != 1 || palette->empty() || palette->size() > 256)) {
        throw std::invalid_argument("encode_png_indexed: needs a one-channel image and 1..256 colours");
    }
    static const uint8_t signature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    std::vector<uint8_t> png(signature, signature + 8);

    uint8_t ihdr[13];
    const uint32_t w = static_cast<uint32_t>(image.width), h = static_cast<uint32_t>(image.height);
    for (int i = 0; i < 4; ++i) {
        ihdr[i] = static_cast<uint8_t>(w >> (24 - 8 * i));
        ihdr[4 + i] = static_cast<uint8_t>(h >> (24 - 8 * i));
    }
    ihdr[8] = 8;
    ihdr[9] = colour_type;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    append_chunk(png, "IHDR", ihdr, sizeof ihdr);
    if (palette) {
        std::vector<uint8_t> plte;
        for (const Rgb& c : *palette) { plte.push_back(c.r); plte.push_back(c.g); plte.push_back(c.b); }
        append_chunk(png, "PLTE", plte.data(), plte.size());
        if (alpha && !alpha->empty()) {
            const size_t na = std::min(alpha->size(), palette->size());
            append_chunk(png, "tRNS", alpha->data(), na);
        }
    }

    z_stream zs{};
    if (deflateInit(&zs, std::clamp(level, 0, 9)) != Z_OK) {
        throw std::runtime_error("PNG encoding: deflateInit failed");
    }
    std::vector<uint8_t> idat(size_t(1) << 20);
    zs.next_out = idat.data();
    zs.avail_out = static_cast<uInt>(idat.size());
    auto emit_idat = [&]() {
        const size_t n = idat.size() - zs.avail_out;
        if (n > 0) append_chunk(png, "IDAT", idat.data(), n);
        zs.next_out = idat.data();
        zs.avail_out = static_cast<uInt>(idat.size());
    };

    const int bpp = image.channels;
    const size_t stride = static_cast<size_t>(image.width) * bpp;
    std::vector<uint8_t> best(stride + 1), trial(stride + 1);
    for (int y = 0; y < image.height; ++y) {
        const uint8_t* cur = image.pixels.data() + static_cast<size_t>(y) * stride;
        const uint8_t* prev = (y > 0) ? cur - stride : nullptr;
        long best_cost = filter_row(0, cur, prev, stride, bpp, best.data());
        for (int f = 1; f <= 4; ++f) {
            const long cost = filter_row(f, cur, prev, stride, bpp, trial.data());
            if (cost < best_cost) {
                best_cost = cost;
                best.swap(trial);
            }
        }
        zs.next_in = best.data();
        zs.avail_in = static_cast<uInt>(best.size());
        const bool last = (y + 1 == image.height);
        while (true) {
            const int ret = deflate(&zs, last ? Z_FINISH : Z_NO_FLUSH);
            if (ret == Z_STREAM_ERROR) { // GCOVR_EXCL_START: zlib internal failure
                deflateEnd(&zs);
                throw std::runtime_error("PNG encoding: deflate failed");
            } // GCOVR_EXCL_STOP
            if (zs.avail_out == 0) emit_idat();
            if (last ? ret == Z_STREAM_END : zs.avail_in == 0) break;
        }
    }
    emit_idat();
    deflateEnd(&zs);
    append_chunk(png, "IEND", nullptr, 0);
    return png;
}

} // namespace

std::vector<uint8_t> encode_png_image(const Image8& image, int level) {
    return encode_png_core(image, level, nullptr, nullptr);
}

std::vector<uint8_t> encode_png_indexed(const Image8& index, const std::vector<Rgb>& palette,
                                        const std::vector<uint8_t>& alpha, int level) {
    return encode_png_core(index, level, &palette, &alpha);
}

std::string png_indexed_data_uri(const Image8& index, const std::vector<Rgb>& palette,
                                 const std::vector<uint8_t>& alpha, int level) {
    if (index.empty()) return "";
    return data_uri("image/png", encode_png_indexed(index, palette, alpha, level));
}

std::string base64_encode(const uint8_t* data, size_t size) {
    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(4 * ((size + 2) / 3));
    size_t i = 0;
    for (; i + 2 < size; i += 3) {
        const uint32_t v = (uint32_t(data[i]) << 16) | (uint32_t(data[i + 1]) << 8) | data[i + 2];
        out += b64[(v >> 18) & 63];
        out += b64[(v >> 12) & 63];
        out += b64[(v >> 6) & 63];
        out += b64[v & 63];
    }
    if (i < size) {
        uint32_t v = uint32_t(data[i]) << 16;
        if (i + 1 < size) v |= uint32_t(data[i + 1]) << 8;
        out += b64[(v >> 18) & 63];
        out += b64[(v >> 12) & 63];
        out += (i + 1 < size) ? b64[(v >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

std::string png_data_uri(const Image8& image, int level) {
    if (image.empty()) return "";
    return data_uri("image/png", encode_png_image(image, level));
}

std::vector<std::string> png_data_uris(const std::vector<const Image8*>& images, int level) {
    return data_uris_of(images, "image/png",
                        [level](const Image8& img) { return encode_png_image(img, level); });
}

// ---------------------------------------------------------------------------
// Baseline JPEG (gray)
// ---------------------------------------------------------------------------

namespace {

const int kZigzag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                         12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                         35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                         58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

// JPEG standard Annex K.1 luminance quantization table (natural order).
const int kLumaQuant[64] = {16, 11, 10, 16, 24,  40,  51,  61,  12, 12, 14, 19, 26,  58,  60,  55,
                            14, 13, 16, 24, 40,  57,  69,  56,  14, 17, 22, 29, 51,  87,  80,  62,
                            18, 22, 37, 56, 68,  109, 103, 77,  24, 35, 55, 64, 81,  104, 113, 92,
                            49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};

// Annex K.3 luminance Huffman tables: code counts per length 1..16 and values.
const uint8_t kDcBits[16] = {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
const uint8_t kDcVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
const uint8_t kAcBits[16] = {0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d};
const uint8_t kAcVals[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa};

struct HuffCode {
    uint16_t code = 0;
    uint8_t len = 0;
};

// Canonical Huffman codes (Annex C) indexed by symbol value.
std::array<HuffCode, 256> build_huffman(const uint8_t* bits, const uint8_t* vals) {
    std::array<HuffCode, 256> t{};
    uint16_t code = 0;
    int k = 0;
    for (int len = 1; len <= 16; ++len) {
        for (int i = 0; i < bits[len - 1]; ++i) t[vals[k++]] = HuffCode{code++, static_cast<uint8_t>(len)};
        code <<= 1;
    }
    return t;
}

class BitWriter {
public:
    explicit BitWriter(std::vector<uint8_t>& out) : out_(out) {}
    void put(uint32_t bits, int n) {
        acc_ = (acc_ << n) | (bits & ((1u << n) - 1));
        nbits_ += n;
        while (nbits_ >= 8) {
            const uint8_t b = static_cast<uint8_t>(acc_ >> (nbits_ - 8));
            out_.push_back(b);
            if (b == 0xff) out_.push_back(0x00);  // byte stuffing
            nbits_ -= 8;
        }
    }
    void flush() {
        if (nbits_ > 0) put(0x7f, 8 - nbits_);  // pad with 1-bits
    }

private:
    std::vector<uint8_t>& out_;
    uint32_t acc_ = 0;
    int nbits_ = 0;
};

void put16(std::vector<uint8_t>& o, int v) {
    o.push_back(static_cast<uint8_t>(v >> 8));
    o.push_back(static_cast<uint8_t>(v));
}

void put_dht(std::vector<uint8_t>& o, uint8_t cls_id, const uint8_t* bits, const uint8_t* vals) {
    int n = 0;
    for (int i = 0; i < 16; ++i) n += bits[i];
    o.push_back(0xff); o.push_back(0xc4);
    put16(o, 2 + 1 + 16 + n);
    o.push_back(cls_id);
    o.insert(o.end(), bits, bits + 16);
    o.insert(o.end(), vals, vals + n);
}

} // namespace

std::vector<uint8_t> encode_jpeg_gray(const Image8& image, int quality) {
    if (image.empty() || image.channels != 1 || image.width <= 0 || image.height <= 0 ||
        image.width > 65535 || image.height > 65535) {
        throw std::invalid_argument("encode_jpeg_gray: needs a non-empty gray image up to 65535 px");
    }
    quality = std::clamp(quality, 1, 100);
    const int scale = quality < 50 ? 5000 / quality : 200 - 2 * quality;
    int q[64];
    for (int i = 0; i < 64; ++i) q[i] = std::clamp((kLumaQuant[i] * scale + 50) / 100, 1, 255);

    std::vector<uint8_t> o;
    o.reserve(static_cast<size_t>(image.width) * image.height / 4 + 1024);
    o.push_back(0xff); o.push_back(0xd8);  // SOI
    static const uint8_t app0[] = {0xff, 0xe0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0};
    o.insert(o.end(), app0, app0 + sizeof app0);
    o.push_back(0xff); o.push_back(0xdb);  // DQT
    put16(o, 67);
    o.push_back(0x00);
    for (int k = 0; k < 64; ++k) o.push_back(static_cast<uint8_t>(q[kZigzag[k]]));
    o.push_back(0xff); o.push_back(0xc0);  // SOF0: baseline, one component
    put16(o, 11);
    o.push_back(8);
    put16(o, image.height);
    put16(o, image.width);
    o.push_back(1);
    o.push_back(1); o.push_back(0x11); o.push_back(0);
    put_dht(o, 0x00, kDcBits, kDcVals);
    put_dht(o, 0x10, kAcBits, kAcVals);
    static const uint8_t sos[] = {0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00};
    o.insert(o.end(), sos, sos + sizeof sos);

    static const auto dc_codes = build_huffman(kDcBits, kDcVals);
    static const auto ac_codes = build_huffman(kAcBits, kAcVals);
    // cos table of the separable 8-point DCT-II with the JPEG normalisation.
    double cosv[8][8];
    for (int u = 0; u < 8; ++u) {
        const double cu = (u == 0) ? std::sqrt(0.125) : 0.5;
        for (int x = 0; x < 8; ++x) cosv[u][x] = cu * std::cos((2 * x + 1) * u * 3.14159265358979323846 / 16.0);
    }
    auto category = [](int v) {
        int a = std::abs(v), n = 0;
        while (a) { ++n; a >>= 1; }
        return n;
    };
    auto put_value = [&](BitWriter& bw, int v, int n) {
        if (n == 0) return;
        bw.put(static_cast<uint32_t>(v < 0 ? v + (1 << n) - 1 : v), n);
    };

    BitWriter bw(o);
    int prev_dc = 0;
    double blk[64], tmp[64];
    for (int by = 0; by < image.height; by += 8) {
        for (int bx = 0; bx < image.width; bx += 8) {
            for (int y = 0; y < 8; ++y) {
                const int yy = std::min(by + y, image.height - 1);
                for (int x = 0; x < 8; ++x) {
                    const int xx = std::min(bx + x, image.width - 1);
                    blk[y * 8 + x] = image.pixels[static_cast<size_t>(yy) * image.width + xx] - 128.0;
                }
            }
            for (int y = 0; y < 8; ++y) {  // rows
                for (int u = 0; u < 8; ++u) {
                    double s = 0;
                    for (int x = 0; x < 8; ++x) s += cosv[u][x] * blk[y * 8 + x];
                    tmp[y * 8 + u] = s;
                }
            }
            int coef[64];
            for (int u = 0; u < 8; ++u) {  // columns
                for (int v = 0; v < 8; ++v) {
                    double s = 0;
                    for (int y = 0; y < 8; ++y) s += cosv[v][y] * tmp[y * 8 + u];
                    coef[v * 8 + u] = static_cast<int>(std::lround(s / q[v * 8 + u]));
                }
            }
            const int diff = coef[0] - prev_dc;
            prev_dc = coef[0];
            const int dn = category(diff);
            bw.put(dc_codes[dn].code, dc_codes[dn].len);
            put_value(bw, diff, dn);
            int run = 0;
            for (int k = 1; k < 64; ++k) {
                const int v = coef[kZigzag[k]];
                if (v == 0) { ++run; continue; }
                while (run >= 16) { bw.put(ac_codes[0xf0].code, ac_codes[0xf0].len); run -= 16; }
                const int n = category(v);
                const int sym = (run << 4) | n;
                bw.put(ac_codes[sym].code, ac_codes[sym].len);
                put_value(bw, v, n);
                run = 0;
            }
            if (run > 0) bw.put(ac_codes[0x00].code, ac_codes[0x00].len);  // EOB
        }
    }
    bw.flush();
    o.push_back(0xff); o.push_back(0xd9);  // EOI
    return o;
}

std::string jpeg_data_uri(const Image8& image, int quality) {
    if (image.empty()) return "";
    return data_uri("image/jpeg", encode_jpeg_gray(image, quality));
}

std::vector<std::string> jpeg_data_uris(const std::vector<const Image8*>& images, int quality) {
    return data_uris_of(images, "image/jpeg",
                        [quality](const Image8& img) { return encode_jpeg_gray(img, quality); });
}

bool parse_hex_color(const std::string& hex, Rgb& out) {
    if (hex.size() != 7 || hex[0] != '#') return false;
    int v[6];
    for (int i = 0; i < 6; ++i) {
        const char c = hex[1 + i];
        if (c >= '0' && c <= '9') v[i] = c - '0';
        else if (c >= 'a' && c <= 'f') v[i] = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v[i] = c - 'A' + 10;
        else return false;
    }
    out.r = static_cast<uint8_t>(v[0] * 16 + v[1]);
    out.g = static_cast<uint8_t>(v[2] * 16 + v[3]);
    out.b = static_cast<uint8_t>(v[4] * 16 + v[5]);
    return true;
}

std::uint32_t packed_hex_color(std::string_view hex, std::uint32_t fallback) {
    if (hex.size() != 7 || hex[0] != '#') return fallback;
    const std::string text(hex);
    Rgb c;
    if (!parse_hex_color(text, c)) return fallback;
    return (std::uint32_t(c.r) << 16) | (std::uint32_t(c.g) << 8) | std::uint32_t(c.b);
}

std::string hex_color(std::uint32_t rgb) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string s = "#000000";
    for (int i = 0; i < 3; ++i) {
        const unsigned v = (rgb >> (16 - 8 * i)) & 0xffu;
        s[1 + 2 * i] = kHex[v >> 4];
        s[2 + 2 * i] = kHex[v & 15];
    }
    return s;
}

std::string to_hex(Rgb c) {
    static const char d[] = "0123456789abcdef";
    std::string s = "#000000";
    const uint8_t v[3] = {c.r, c.g, c.b};
    for (int i = 0; i < 3; ++i) {
        s[1 + 2 * i] = d[v[i] >> 4];
        s[2 + 2 * i] = d[v[i] & 15];
    }
    return s;
}

Rgb viridis(double t) {
    if (!(t >= 0.0)) t = 0.0; // also maps NaN to 0
    if (t > 1.0) t = 1.0;
    // Polynomial fit of matplotlib's viridis (degree 6).
    static const double c[7][3] = {
        {0.2777273272234177, 0.005407344544966578, 0.3340998053353061},
        {0.1050930431085774, 1.404613529898575, 1.384590162594685},
        {-0.3308618287255563, 0.214847559468213, 0.09509516302823659},
        {-4.634230498983486, -5.799100973351585, -19.33244095627987},
        {6.228269936347081, 14.17993336680509, 56.69055260068105},
        {4.776384997670288, -13.74514537774601, -65.35303263337234},
        {-5.435455855934631, 4.645852612178535, 26.3124352495832}};
    double v[3];
    for (int k = 0; k < 3; ++k) {
        double acc = c[6][k];
        for (int i = 5; i >= 0; --i) acc = c[i][k] + t * acc;
        v[k] = std::clamp(acc, 0.0, 1.0);
    }
    return Rgb{static_cast<uint8_t>(std::lround(v[0] * 255)),
               static_cast<uint8_t>(std::lround(v[1] * 255)),
               static_cast<uint8_t>(std::lround(v[2] * 255))};
}

Rgb categorical_color(int k) {
    // Tableau 10 followed by a second set of well separated hues.
    static const std::array<uint32_t, 20> palette = {
        0x4e79a7, 0xf28e2b, 0xe15759, 0x76b7b2, 0x59a14f,
        0xedc948, 0xb07aa1, 0xff9da7, 0x9c755f, 0xbab0ac,
        0x1f3a93, 0x8cd17d, 0xd37295, 0x499894, 0xb6992d,
        0x6a3d9a, 0xff7f00, 0x86bcb6, 0xa50f15, 0x00a6d6};
    if (k < 0) k = 0;
    const uint32_t v = palette[static_cast<size_t>(k) % palette.size()];
    Rgb c{static_cast<uint8_t>(v >> 16), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v)};
    const int round = k / static_cast<int>(palette.size());
    if (round > 0) {
        // Alternate lighter / darker variants for more than 20 categories.
        const double f = (round % 2 == 1) ? 0.6 : 1.35;
        auto adj = [f](uint8_t x) {
            return static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(x * f)), 0, 255));
        };
        c = Rgb{adj(c.r), adj(c.g), adj(c.b)};
    }
    return c;
}

} // namespace baysor
