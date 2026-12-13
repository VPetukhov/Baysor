#include "baysor/reporting/stain_image.h"

#include "baysor/utils/general.h"
#include "baysor/reporting/report_raster.h"
#include "baysor/utils/jpeg2000.h"
#include "baysor/utils/thread_pool.h"

#include <tiffio.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <limits>
#include <stdexcept>

namespace baysor {

std::pair<std::string, std::string> parse_image_arg(const std::string& arg) {
    const size_t eq = arg.find('=');
    if (eq == std::string::npos) {
        throw std::invalid_argument("Image must be given as NAME=PATH, got '" + arg + "'");
    }
    std::string name = strip(arg.substr(0, eq));
    std::string path = strip(arg.substr(eq + 1));
    if (name.empty() || path.empty()) {
        throw std::invalid_argument("Image must be given as NAME=PATH with a non-empty name and path, got '" +
                                    arg + "'");
    }
    return {name, path};
}

std::pair<double, double> parse_image_origin(const std::string& value) {
    const size_t comma = value.find(',');
    auto fail = [&]() -> std::pair<double, double> {
        throw std::invalid_argument("Image origin must be 'X,Y' in micrometres, got '" + value + "'");
    };
    if (comma == std::string::npos) return fail();
    try {
        size_t p1 = 0, p2 = 0;
        const std::string sx = strip(value.substr(0, comma)), sy = strip(value.substr(comma + 1));
        const double x = std::stod(sx, &p1);
        const double y = std::stod(sy, &p2);
        if (p1 != sx.size() || p2 != sy.size() || !std::isfinite(x) || !std::isfinite(y)) return fail();
        return {x, y};
    } catch (const std::logic_error&) {
        return fail();
    }
}

namespace {

struct TiffCloser {
    void operator()(TIFF* t) const { if (t) TIFFClose(t); }
};

// Source-pixel range [lo, hi) of each output pixel along one axis: image
// pixels whose centre lies inside the output pixel, or the nearest pixel
// when there is none. Output pixels entirely outside the image get lo = hi = 0.
struct AxisMap {
    std::vector<int> lo, hi;
};

AxisMap make_axis_map(double w0, double w_px, int n_out, double img0, double img_px, int n_img) {
    AxisMap m;
    m.lo.assign(n_out, 0);
    m.hi.assign(n_out, 0);
    for (int i = 0; i < n_out; ++i) {
        const double a = (w0 + i * w_px - img0) / img_px;        // output pixel edges in image pixels
        const double b = (w0 + (i + 1) * w_px - img0) / img_px;
        if (b <= 0.0 || a >= n_img) continue;
        int lo = static_cast<int>(std::ceil(a - 0.5));
        int hi = static_cast<int>(std::ceil(b - 0.5));
        lo = std::clamp(lo, 0, n_img);
        hi = std::clamp(hi, 0, n_img);
        if (hi <= lo) {
            const int c = std::clamp(static_cast<int>(std::floor((a + b) / 2)), 0, n_img - 1);
            lo = c;
            hi = c + 1;
        }
        m.lo[i] = lo;
        m.hi[i] = hi;
    }
    return m;
}

struct WindowState {
    const RasterWindow* win = nullptr;
    AxisMap cols, rows;
    int r_first = 0, r_last = -1;           // image rows used by the window
    int c_first = 0, c_last = -1;           // image columns used by the window
    std::vector<int> out_lo, out_hi;        // per image row (offset r_first): output rows [lo, hi)
    std::vector<float> page_sum;
    std::vector<float> result;
};

double sample_value(const uint8_t* p, int bits, int format) {
    switch (format) {
        case SAMPLEFORMAT_IEEEFP:
            if (bits == 32) { float f; std::memcpy(&f, p, 4); return std::isfinite(f) ? f : 0.0; }
            if (bits == 64) { double d; std::memcpy(&d, p, 8); return std::isfinite(d) ? d : 0.0; }
            return 0.0;
        case SAMPLEFORMAT_INT:
            if (bits == 8) return static_cast<int8_t>(*p);
            if (bits == 16) { int16_t v; std::memcpy(&v, p, 2); return v; }
            if (bits == 32) { int32_t v; std::memcpy(&v, p, 4); return v; }
            return 0.0;
        default:
            if (bits == 8) return *p;
            if (bits == 16) { uint16_t v; std::memcpy(&v, p, 2); return v; }
            if (bits == 32) { uint32_t v; std::memcpy(&v, p, 4); return v; }
            return 0.0;
    }
}

} // namespace

std::vector<std::vector<float>> read_stain_windows(const StainImageSpec& spec,
                                                   const std::vector<RasterWindow>& windows,
                                                   StainImageInfo* info_out) {
    if (!(spec.pixel_size_um > 0.0)) {
        throw std::runtime_error("Image '" + spec.name + "': pixel size must be positive");
    }
    TIFFSetWarningHandler(nullptr);
    // "m": no memory mapping. A mapped stack would count fully towards the
    // resident memory while it is scanned; buffered reads keep one row.
    std::unique_ptr<TIFF, TiffCloser> tif(TIFFOpen(spec.path.c_str(), "rm"));
    if (!tif) throw std::runtime_error("Cannot open image '" + spec.name + "': " + spec.path);

    uint32_t width = 0, height = 0;
    TIFFGetField(tif.get(), TIFFTAG_IMAGEWIDTH, &width);
    TIFFGetField(tif.get(), TIFFTAG_IMAGELENGTH, &height);
    if (width == 0 || height == 0) throw std::runtime_error("Image '" + spec.name + "' is empty: " + spec.path);

    StainImageInfo info;
    info.width = static_cast<int>(width);
    info.height = static_cast<int>(height);

    std::vector<WindowState> states(windows.size());
    for (size_t k = 0; k < windows.size(); ++k) {
        WindowState& s = states[k];
        const RasterWindow& w = windows[k];
        s.win = &w;
        s.result.assign(static_cast<size_t>(w.width) * w.height, 0.0f);
        s.cols = make_axis_map(w.x0, w.um_per_px, w.width, spec.origin_x_um, spec.pixel_size_um, info.width);
        s.rows = make_axis_map(w.y0, w.um_per_px, w.height, spec.origin_y_um, spec.pixel_size_um, info.height);
        int r_first = info.height, r_last = -1;
        for (int j = 0; j < w.height; ++j) {
            if (s.rows.hi[j] <= s.rows.lo[j]) continue;
            r_first = std::min(r_first, s.rows.lo[j]);
            r_last = std::max(r_last, s.rows.hi[j] - 1);
        }
        s.r_first = r_first;
        s.r_last = r_last;
        int c_first = info.width, c_last = -1;
        for (int i = 0; i < w.width; ++i) {
            if (s.cols.hi[i] <= s.cols.lo[i]) continue;
            c_first = std::min(c_first, s.cols.lo[i]);
            c_last = std::max(c_last, s.cols.hi[i] - 1);
        }
        s.c_first = c_first;
        s.c_last = c_last;
        if (r_last < r_first) continue;
        const int n = r_last - r_first + 1;
        s.out_lo.assign(n, 0);
        s.out_hi.assign(n, 0);
        std::vector<bool> seen(n, false);
        for (int j = 0; j < w.height; ++j) {
            for (int r = s.rows.lo[j]; r < s.rows.hi[j]; ++r) {
                const int o = r - r_first;
                if (!seen[o]) { s.out_lo[o] = j; seen[o] = true; }
                s.out_hi[o] = j + 1;
            }
        }
        s.page_sum.assign(s.result.size(), 0.0f);
    }

    int row_first = info.height, row_last = -1;
    for (const auto& s : states) {
        if (s.r_last >= s.r_first) {
            row_first = std::min(row_first, s.r_first);
            row_last = std::max(row_last, s.r_last);
        }
    }

    std::vector<double> rowv(width), prefix(static_cast<size_t>(width) + 1);
    auto process_row = [&](int r) {
        prefix[0] = 0.0;
        for (uint32_t c = 0; c < width; ++c) prefix[c + 1] = prefix[c] + rowv[c];
        for (auto& s : states) {
            if (r < s.r_first || r > s.r_last) continue;
            const int o = r - s.r_first;
            const int w = s.win->width;
            for (int j = s.out_lo[o]; j < s.out_hi[o]; ++j) {
                if (r < s.rows.lo[j] || r >= s.rows.hi[j]) continue;
                float* dst = s.page_sum.data() + static_cast<size_t>(j) * w;
                for (int i = 0; i < w; ++i) {
                    const int c0 = s.cols.lo[i], c1 = s.cols.hi[i];
                    if (c1 > c0) dst[i] += static_cast<float>(prefix[c1] - prefix[c0]);
                }
            }
        }
    };

    std::vector<uint8_t> buf;
    do {
        uint32_t pw = 0, ph = 0, subfile = 0;
        TIFFGetField(tif.get(), TIFFTAG_IMAGEWIDTH, &pw);
        TIFFGetField(tif.get(), TIFFTAG_IMAGELENGTH, &ph);
        TIFFGetFieldDefaulted(tif.get(), TIFFTAG_SUBFILETYPE, &subfile);
        if (pw != width || ph != height || (subfile & FILETYPE_REDUCEDIMAGE)) continue;

        uint16_t compression = COMPRESSION_NONE;
        TIFFGetFieldDefaulted(tif.get(), TIFFTAG_COMPRESSION, &compression);
        const bool jpeg2000 = is_jpeg2000_compression(compression);
        uint16_t bits = 8, spp = 1, format = SAMPLEFORMAT_UINT, planar = PLANARCONFIG_CONTIG;
        TIFFGetFieldDefaulted(tif.get(), TIFFTAG_BITSPERSAMPLE, &bits);
        TIFFGetFieldDefaulted(tif.get(), TIFFTAG_SAMPLESPERPIXEL, &spp);
        TIFFGetFieldDefaulted(tif.get(), TIFFTAG_SAMPLEFORMAT, &format);
        TIFFGetFieldDefaulted(tif.get(), TIFFTAG_PLANARCONFIG, &planar);
        if (bits != 8 && bits != 16 && bits != 32 && bits != 64) {
            throw std::runtime_error("Image '" + spec.name + "': unsupported bits per sample " +
                                     std::to_string(bits));
        }
        // sample_value() reads 8/16/32-bit integers and 32/64-bit floats; other
        // pairs would render black without an error.
        const bool supported = format == SAMPLEFORMAT_IEEEFP ? (bits == 32 || bits == 64)
                                                            : (bits == 8 || bits == 16 || bits == 32);
        if (!supported) {
            throw std::runtime_error("Image '" + spec.name + "': unsupported sample format " +
                                     std::to_string(format) + " with " + std::to_string(bits) +
                                     " bits per sample");
        }
        if (spp < 1) spp = 1;
        info.bits_per_sample = bits;
        info.samples_per_pixel = spp;
        // Planar-separate images: only the first sample plane is read.
        const int used_spp = (planar == PLANARCONFIG_SEPARATE) ? 1 : spp;
        const int bytes = bits / 8;
        const size_t px_bytes = static_cast<size_t>(bytes) * used_spp;

        for (auto& s : states) std::fill(s.page_sum.begin(), s.page_sum.end(), 0.0f);

        auto decode_row = [&](const uint8_t* src) {
            for (uint32_t c = 0; c < width; ++c) {
                double v = 0.0;
                for (int k = 0; k < used_spp; ++k) {
                    v += sample_value(src + c * px_bytes + static_cast<size_t>(k) * bytes, bits, format);
                }
                rowv[c] = v / used_spp;
            }
        };

        if (row_last >= row_first) {
            if (TIFFIsTiled(tif.get())) {
                info.tiled = true;
                uint32_t tw = 0, th = 0;
                TIFFGetField(tif.get(), TIFFTAG_TILEWIDTH, &tw);
                TIFFGetField(tif.get(), TIFFTAG_TILELENGTH, &th);
                if (tw == 0 || th == 0) throw std::runtime_error("Image '" + spec.name + "': invalid tile size");
                const tmsize_t tile_size = TIFFTileSize(tif.get());
                std::vector<uint8_t> tile(static_cast<size_t>(tile_size));
                const size_t band_stride = static_cast<size_t>(width) * px_bytes;
                buf.assign(band_stride * th, 0);
                const uint32_t ty0 = (static_cast<uint32_t>(row_first) / th) * th;
                struct TileJob {
                    uint32_t tx = 0;
                    std::vector<uint8_t> raw, decoded;
                };
                std::vector<TileJob> jobs;
                for (uint32_t ty = ty0; ty <= static_cast<uint32_t>(row_last); ty += th) {
                    std::fill(buf.begin(), buf.end(), 0);
                    std::vector<uint32_t> cols;
                    for (uint32_t tx = 0; tx < width; tx += tw) {
                        for (const auto& s : states) {
                            if (s.r_last < static_cast<int>(ty) || s.r_first >= static_cast<int>(ty + th)) continue;
                            if (s.c_last < static_cast<int>(tx) || s.c_first >= static_cast<int>(tx + tw)) continue;
                            cols.push_back(tx);
                            break;
                        }
                    }
                    if (jpeg2000) {
                        // The TIFF handle is not thread-safe: read every raw
                        // tile of the band first, then decode them in parallel.
                        jobs.clear();
                        jobs.resize(cols.size());
                        for (size_t k = 0; k < cols.size(); ++k) {
                            TileJob& j = jobs[k];
                            j.tx = cols[k];
                            const ttile_t index = TIFFComputeTile(tif.get(), j.tx, ty, 0, 0);
                            const uint64_t size = TIFFGetStrileByteCount(tif.get(), index);
                            if (size == 0 || size > static_cast<uint64_t>(std::numeric_limits<tmsize_t>::max())) {
                                throw std::runtime_error("Image '" + spec.name + "': invalid JPEG 2000 tile size");
                            }
                            j.raw.resize(static_cast<size_t>(size));
                            if (TIFFReadRawTile(tif.get(), index, j.raw.data(), static_cast<tmsize_t>(size)) !=
                                static_cast<tmsize_t>(size)) {
                                throw std::runtime_error("Image '" + spec.name + "': cannot read raw JPEG 2000 tile");
                            }
                        }
                        parallel_for(0, static_cast<std::int64_t>(jobs.size()), 1, [&](std::int64_t ki) {
                            TileJob& j = jobs[static_cast<size_t>(ki)];
                            j.decoded.resize(static_cast<size_t>(tile_size));
                            decode_jpeg2000(j.raw, j.decoded, tw, th, static_cast<uint16_t>(used_spp), bits, format);
                            const uint32_t cw = std::min(tw, width - j.tx);
                            for (uint32_t yy = 0; yy < th; ++yy) {
                                std::memcpy(buf.data() + yy * band_stride + j.tx * px_bytes,
                                            j.decoded.data() + static_cast<size_t>(yy) * tw * px_bytes, cw * px_bytes);
                            }
                            std::vector<uint8_t>().swap(j.raw);
                            std::vector<uint8_t>().swap(j.decoded);
                        });
                    } else {
                        for (uint32_t tx : cols) {
                            if (TIFFReadTile(tif.get(), tile.data(), tx, ty, 0, 0) < 0) {
                                throw std::runtime_error("Image '" + spec.name + "': cannot read tile");
                            }
                            const uint32_t cw = std::min(tw, width - tx);
                            for (uint32_t yy = 0; yy < th; ++yy) {
                                std::memcpy(buf.data() + yy * band_stride + tx * px_bytes,
                                            tile.data() + static_cast<size_t>(yy) * tw * px_bytes, cw * px_bytes);
                            }
                        }
                    }
                    const uint32_t band_end = std::min(ty + th, height);
                    for (uint32_t r = ty; r < band_end; ++r) {
                        if (static_cast<int>(r) < row_first || static_cast<int>(r) > row_last) continue;
                        decode_row(buf.data() + (r - ty) * band_stride);
                        process_row(static_cast<int>(r));
                    }
                }
            } else {
                if (jpeg2000) throw std::runtime_error("Image '" + spec.name + "': JPEG 2000 requires tiled TIFF");
                const size_t scanline = static_cast<size_t>(TIFFScanlineSize(tif.get()));
                // A compressed strip can only be decoded from its first row:
                // TIFFReadScanline fails with "Compression algorithm does not
                // support random access" when the first needed row is inside a
                // strip. So read whole strips with TIFFReadEncodedStrip (which
                // seeks to the strip start, not into it), one strip at a time.
                uint32_t rows_per_strip = 0;
                TIFFGetFieldDefaulted(tif.get(), TIFFTAG_ROWSPERSTRIP, &rows_per_strip);
                if (rows_per_strip == 0 || rows_per_strip >= height) rows_per_strip = height;
                // One decoded strip in memory; a single-strip image that would
                // not fit is decoded sequentially from row 0 instead (libtiff
                // decompresses the whole strip anyway, but then it is the only
                // way to reach a row).
                const size_t max_strip_bytes = size_t{512} << 20;
                const size_t strip_bytes = scanline * rows_per_strip;
                if (rows_per_strip < height && strip_bytes <= max_strip_bytes) {
                    buf.resize(strip_bytes, 0);
                    const uint32_t s0 = static_cast<uint32_t>(row_first) / rows_per_strip;
                    const uint32_t s1 = static_cast<uint32_t>(row_last) / rows_per_strip;
                    for (uint32_t st = s0; st <= s1; ++st) {
                        const uint32_t r0 = st * rows_per_strip;
                        const tmsize_t got = TIFFReadEncodedStrip(
                            tif.get(), TIFFComputeStrip(tif.get(), r0, 0), buf.data(),
                            static_cast<tmsize_t>(strip_bytes));
                        if (got < 0) {
                            throw std::runtime_error("Image '" + spec.name + "': cannot read strip at row " +
                                                     std::to_string(r0));
                        }
                        const uint32_t r_end = static_cast<uint32_t>(
                            std::min<int64_t>(static_cast<int64_t>(r0) + rows_per_strip, height));
                        for (uint32_t r = r0; r < r_end; ++r) {
                            if (static_cast<int>(r) < row_first) continue;
                            if (static_cast<int>(r) > row_last) break;
                            decode_row(buf.data() + static_cast<size_t>(r - r0) * scanline);
                            process_row(static_cast<int>(r));
                        }
                    }
                } else {
                    buf.assign(scanline, 0);
                    for (int r = 0; r <= row_last; ++r) {
                        if (TIFFReadScanline(tif.get(), buf.data(), static_cast<uint32_t>(r), 0) < 0) {
                            throw std::runtime_error("Image '" + spec.name + "': cannot read row " + std::to_string(r));
                        }
                        if (r < row_first) continue;
                        decode_row(buf.data());
                        process_row(r);
                    }
                }
            }
        }

        // Page means, then the maximum over pages.
        for (auto& s : states) {
            const int w = s.win->width;
            for (int j = 0; j < s.win->height; ++j) {
                const int nr = s.rows.hi[j] - s.rows.lo[j];
                if (nr <= 0) continue;
                for (int i = 0; i < w; ++i) {
                    const int nc = s.cols.hi[i] - s.cols.lo[i];
                    if (nc <= 0) continue;
                    const size_t o = static_cast<size_t>(j) * w + i;
                    const float v = s.page_sum[o] / static_cast<float>(nr * nc);
                    if (info.n_pages == 0 || v > s.result[o]) s.result[o] = v;
                }
            }
        }
        info.n_pages++;
    } while (TIFFReadDirectory(tif.get()));

    if (info_out) *info_out = info;
    std::vector<std::vector<float>> out;
    out.reserve(states.size());
    for (auto& s : states) out.push_back(std::move(s.result));
    return out;
}

StainContrast estimate_stain_contrast(const std::vector<float>& values, double lo_q, double hi_q) {
    std::vector<double> v;
    const size_t step = std::max<size_t>(1, values.size() / 2000000);
    for (size_t i = 0; i < values.size(); i += step) {
        if (values[i] > 0.0f) v.push_back(values[i]);
    }
    StainContrast c;
    if (v.empty()) return c;
    // The report's one quantile rule (report_raster.h), not a floor index.
    const std::vector<double> qs = finite_quantiles(v, {lo_q, hi_q});
    c.lo = qs[0];
    c.hi = qs[1];
    if (!(c.hi > c.lo)) c.hi = c.lo + 1.0;
    return c;
}

Image8 stain_to_gray(const std::vector<float>& values, int width, int height, const StainContrast& contrast) {
    Image8 img(width, height, 1, 0);
    const double scale = 255.0 / (contrast.hi - contrast.lo);
    const size_t n = std::min(values.size(), img.pixels.size());
    for (size_t i = 0; i < n; ++i) {
        const double t = (values[i] - contrast.lo) * scale;
        img.pixels[i] = static_cast<uint8_t>(std::lround(std::clamp(t, 0.0, 255.0)));
    }
    return img;
}

} // namespace baysor
