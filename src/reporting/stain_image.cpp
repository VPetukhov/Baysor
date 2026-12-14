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

/// The part of one image page that one report window uses.
struct WindowMap {
    AxisMap cols, rows;
    int r_first = 0, r_last = -1;      ///< image rows the window needs
    int c_first = 0, c_last = -1;      ///< image columns the window needs
    std::vector<int> out_lo, out_hi;   ///< per used image row: output rows [lo, hi)
};

/// One TIFF directory to read: a page or a pyramid level, and its pixel size.
struct Page {
    uint64_t offset = 0;  ///< offset for TIFFSetSubDirectory()
    int width = 0, height = 0;
    double px_um = 0.0, py_um = 0.0;  ///< physical size of one pixel
};

struct WindowState {
    const RasterWindow* win = nullptr;
    std::vector<float> result;    ///< page means combined with a maximum
    std::vector<float> page_sum;  ///< sums of the page being read
    bool has_page = false;
};

/// Sample layout of one page.
struct PageFormat {
    int bits = 8;
    int bytes = 1;
    int spp = 1;      ///< samples per pixel in the file
    int samples = 1;  ///< samples averaged into one value
    int format = SAMPLEFORMAT_UINT;
    bool jpeg2000 = false;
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

/// Read and check the sample layout of the current directory.
PageFormat page_format(TIFF* tif, const StainImageSpec& spec) {
    uint16_t compression = COMPRESSION_NONE;
    TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &compression);
    uint16_t bits = 8, spp = 1, format = SAMPLEFORMAT_UINT, planar = PLANARCONFIG_CONTIG;
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &format);
    TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planar);
    if (bits != 8 && bits != 16 && bits != 32 && bits != 64) {
        throw std::runtime_error("Image '" + spec.name + "': unsupported bits per sample " + std::to_string(bits));
    }
    // sample_value() reads 8/16/32-bit integers and 32/64-bit floats; other
    // pairs would render black without an error.
    const bool supported = format == SAMPLEFORMAT_IEEEFP ? (bits == 32 || bits == 64)
                                                        : (bits == 8 || bits == 16 || bits == 32);
    if (!supported) {
        throw std::runtime_error("Image '" + spec.name + "': unsupported sample format " + std::to_string(format) +
                                 " with " + std::to_string(bits) + " bits per sample");
    }
    PageFormat f;
    f.bits = bits;
    f.bytes = bits / 8;
    f.spp = std::max<int>(1, spp);
    // Planar-separate images: only the first sample plane is read.
    f.samples = (planar == PLANARCONFIG_SEPARATE) ? 1 : f.spp;
    f.format = format;
    f.jpeg2000 = is_jpeg2000_compression(compression);
    return f;
}

/// Fill `m` with the rows, columns and output rows of window `w` on page `p`.
/// False when the window does not cover the page at all.
bool map_window(const RasterWindow& w, const Page& p, const StainImageSpec& spec, WindowMap& m) {
    m.cols = make_axis_map(w.x0, w.um_per_px, w.width, spec.origin_x_um, p.px_um, p.width);
    m.rows = make_axis_map(w.y0, w.um_per_px, w.height, spec.origin_y_um, p.py_um, p.height);
    m.r_first = p.height;
    m.r_last = -1;
    for (int j = 0; j < w.height; ++j) {
        if (m.rows.hi[j] <= m.rows.lo[j]) continue;
        m.r_first = std::min(m.r_first, m.rows.lo[j]);
        m.r_last = std::max(m.r_last, m.rows.hi[j] - 1);
    }
    m.c_first = p.width;
    m.c_last = -1;
    for (int i = 0; i < w.width; ++i) {
        if (m.cols.hi[i] <= m.cols.lo[i]) continue;
        m.c_first = std::min(m.c_first, m.cols.lo[i]);
        m.c_last = std::max(m.c_last, m.cols.hi[i] - 1);
    }
    if (m.r_last < m.r_first) return false;
    const int n = m.r_last - m.r_first + 1;
    m.out_lo.assign(n, 0);
    m.out_hi.assign(n, 0);
    std::vector<bool> seen(n, false);
    for (int j = 0; j < w.height; ++j) {
        for (int r = m.rows.lo[j]; r < m.rows.hi[j]; ++r) {
            const int o = r - m.r_first;
            if (!seen[o]) { m.out_lo[o] = j; seen[o] = true; }
            m.out_hi[o] = j + 1;
        }
    }
    return true;
}

/// Decode the current directory (page `p`) and add it to the page sums of
/// `used`, then fold the page means into their results (max over pages).
void read_page(TIFF* tif, const StainImageSpec& spec, const Page& p,
               const std::vector<std::pair<WindowState*, WindowMap*>>& used) {
    const PageFormat fmt = page_format(tif, spec);
    const int width = p.width, height = p.height;
    const size_t px_bytes = static_cast<size_t>(fmt.bytes) * fmt.samples;

    for (auto& [s, m] : used) std::fill(s->page_sum.begin(), s->page_sum.end(), 0.0f);

    int row_first = height, row_last = -1;
    for (const auto& [s, m] : used) {
        row_first = std::min(row_first, m->r_first);
        row_last = std::max(row_last, m->r_last);
    }

    std::vector<double> rowv(width), prefix(static_cast<size_t>(width) + 1);
    auto process_row = [&](int r) {
        prefix[0] = 0.0;
        for (uint32_t c = 0; c < width; ++c) prefix[c + 1] = prefix[c] + rowv[c];
        for (auto& [s, m] : used) {
            if (r < m->r_first || r > m->r_last) continue;
            const int o = r - m->r_first;
            const int w = s->win->width;
            for (int j = m->out_lo[o]; j < m->out_hi[o]; ++j) {
                if (r < m->rows.lo[j] || r >= m->rows.hi[j]) continue;
                float* dst = s->page_sum.data() + static_cast<size_t>(j) * w;
                for (int i = 0; i < w; ++i) {
                    const int c0 = m->cols.lo[i], c1 = m->cols.hi[i];
                    if (c1 > c0) dst[i] += static_cast<float>(prefix[c1] - prefix[c0]);
                }
            }
        }
    };

    std::vector<uint8_t> buf;
    auto decode_row = [&](const uint8_t* src) {
        for (uint32_t c = 0; c < width; ++c) {
            double v = 0.0;
            for (int k = 0; k < fmt.samples; ++k) {
                v += sample_value(src + c * px_bytes + static_cast<size_t>(k) * fmt.bytes, fmt.bits, fmt.format);
            }
            rowv[c] = v / fmt.samples;
        }
    };

    if (row_last >= row_first) {
        if (TIFFIsTiled(tif)) {
            uint32_t tw = 0, th = 0;
            TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
            TIFFGetField(tif, TIFFTAG_TILELENGTH, &th);
            if (tw == 0 || th == 0) throw std::runtime_error("Image '" + spec.name + "': invalid tile size");
            const tmsize_t tile_size = TIFFTileSize(tif);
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
                    for (const auto& [s, m] : used) {
                        if (m->r_last < static_cast<int>(ty) || m->r_first >= static_cast<int>(ty + th)) continue;
                        if (m->c_last < static_cast<int>(tx) || m->c_first >= static_cast<int>(tx + tw)) continue;
                        cols.push_back(tx);
                        break;
                    }
                }
                if (fmt.jpeg2000) {
                    // The TIFF handle is not thread-safe: read every raw
                    // tile of the band first, then decode them in parallel.
                    jobs.clear();
                    jobs.resize(cols.size());
                    for (size_t k = 0; k < cols.size(); ++k) {
                        TileJob& j = jobs[k];
                        j.tx = cols[k];
                        const ttile_t index = TIFFComputeTile(tif, j.tx, ty, 0, 0);
                        const uint64_t size = TIFFGetStrileByteCount(tif, index);
                        if (size == 0 || size > static_cast<uint64_t>(std::numeric_limits<tmsize_t>::max())) {
                            throw std::runtime_error("Image '" + spec.name + "': invalid JPEG 2000 tile size");
                        }
                        j.raw.resize(static_cast<size_t>(size));
                        if (TIFFReadRawTile(tif, index, j.raw.data(), static_cast<tmsize_t>(size)) !=
                            static_cast<tmsize_t>(size)) {
                            throw std::runtime_error("Image '" + spec.name + "': cannot read raw JPEG 2000 tile");
                        }
                    }
                    parallel_for(0, static_cast<std::int64_t>(jobs.size()), 1, [&](std::int64_t ki) {
                        TileJob& j = jobs[static_cast<size_t>(ki)];
                        j.decoded.resize(static_cast<size_t>(tile_size));
                        decode_jpeg2000(j.raw, j.decoded, tw, th, static_cast<uint16_t>(fmt.samples), fmt.bits,
                                        fmt.format);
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
                        if (TIFFReadTile(tif, tile.data(), tx, ty, 0, 0) < 0) {
                            throw std::runtime_error("Image '" + spec.name + "': cannot read tile");
                        }
                        const uint32_t cw = std::min(tw, width - tx);
                        for (uint32_t yy = 0; yy < th; ++yy) {
                            std::memcpy(buf.data() + yy * band_stride + tx * px_bytes,
                                        tile.data() + static_cast<size_t>(yy) * tw * px_bytes, cw * px_bytes);
                        }
                    }
                }
                const uint32_t band_end = std::min(ty + th, static_cast<uint32_t>(height));
                for (uint32_t r = ty; r < band_end; ++r) {
                    if (static_cast<int>(r) < row_first || static_cast<int>(r) > row_last) continue;
                    decode_row(buf.data() + (r - ty) * band_stride);
                    process_row(static_cast<int>(r));
                }
            }
        } else {
            if (fmt.jpeg2000) throw std::runtime_error("Image '" + spec.name + "': JPEG 2000 requires tiled TIFF");
            const size_t scanline = static_cast<size_t>(TIFFScanlineSize(tif));
            // A compressed strip can only be decoded from its first row:
            // TIFFReadScanline fails with "Compression algorithm does not
            // support random access" when the first needed row is inside a
            // strip. So read whole strips with TIFFReadEncodedStrip (which
            // seeks to the strip start, not into it), one strip at a time.
            uint32_t rows_per_strip = 0;
            TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rows_per_strip);
            if (rows_per_strip == 0 || rows_per_strip >= static_cast<uint32_t>(height)) rows_per_strip = height;
            // One decoded strip in memory; a single-strip image that would
            // not fit is decoded sequentially from row 0 instead (libtiff
            // decompresses the whole strip anyway, but then it is the only
            // way to reach a row).
            const size_t max_strip_bytes = size_t{512} << 20;
            const size_t strip_bytes = scanline * rows_per_strip;
            if (rows_per_strip < static_cast<uint32_t>(height) && strip_bytes <= max_strip_bytes) {
                buf.resize(strip_bytes, 0);
                const uint32_t s0 = static_cast<uint32_t>(row_first) / rows_per_strip;
                const uint32_t s1 = static_cast<uint32_t>(row_last) / rows_per_strip;
                for (uint32_t st = s0; st <= s1; ++st) {
                    const uint32_t r0 = st * rows_per_strip;
                    const tmsize_t got = TIFFReadEncodedStrip(tif, TIFFComputeStrip(tif, r0, 0), buf.data(),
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
                    if (TIFFReadScanline(tif, buf.data(), static_cast<uint32_t>(r), 0) < 0) {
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
    for (auto& [s, m] : used) {
        const int w = s->win->width;
        for (int j = 0; j < s->win->height; ++j) {
            const int nr = m->rows.hi[j] - m->rows.lo[j];
            if (nr <= 0) continue;
            for (int i = 0; i < w; ++i) {
                const int nc = m->cols.hi[i] - m->cols.lo[i];
                if (nc <= 0) continue;
                const size_t o = static_cast<size_t>(j) * w + i;
                const float v = s->page_sum[o] / static_cast<float>(nr * nc);
                if (!s->has_page || v > s->result[o]) s->result[o] = v;
            }
        }
        s->has_page = true;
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
    const PageFormat main_format = page_format(tif.get(), spec);
    info.bits_per_sample = main_format.bits;
    info.samples_per_pixel = main_format.spp;
    info.tiled = TIFFIsTiled(tif.get()) != 0;

    const Page main_page{TIFFCurrentDirOffset(tif.get()), static_cast<int>(width), static_cast<int>(height),
                         spec.pixel_size_um, spec.pixel_size_um};
    // Pages of the first page's size are the pages of a stack (one per z);
    // smaller directories are the reduced levels of a pyramid.
    std::vector<Page> stack{main_page}, levels;
    auto add_level = [&](uint64_t offset, uint32_t w, uint32_t h) {
        if (w == 0 || h == 0 || w >= width || h >= height || offset == 0 || offset == main_page.offset) return;
        for (const Page& p : levels) {
            if (p.offset == offset) return;
        }
        levels.push_back({offset, static_cast<int>(w), static_cast<int>(h),
                          spec.pixel_size_um * width / w, spec.pixel_size_um * height / h});
    };
    uint32_t page_w = 0, page_h = 0, subfile = 0;
    while (TIFFReadDirectory(tif.get())) {
        page_w = page_h = subfile = 0;
        TIFFGetField(tif.get(), TIFFTAG_IMAGEWIDTH, &page_w);
        TIFFGetField(tif.get(), TIFFTAG_IMAGELENGTH, &page_h);
        TIFFGetFieldDefaulted(tif.get(), TIFFTAG_SUBFILETYPE, &subfile);
        const uint64_t offset = TIFFCurrentDirOffset(tif.get());
        if (page_w == width && page_h == height && !(subfile & FILETYPE_REDUCEDIMAGE)) {
            stack.push_back({offset, static_cast<int>(page_w), static_cast<int>(page_h),
                             spec.pixel_size_um, spec.pixel_size_um});
        } else if (subfile & FILETYPE_REDUCEDIMAGE) {
            add_level(offset, page_w, page_h);
        }
    }
    // SubIFD levels of the first page (OME-TIFF and Xenium morphology images).
    // The offsets are copied out of the directory before another directory is
    // read, and each is visited once, so this loop always advances and ends.
    if (TIFFSetSubDirectory(tif.get(), main_page.offset)) {
        uint16_t n = 0;
        uint64_t* offsets = nullptr;
        if (TIFFGetField(tif.get(), TIFFTAG_SUBIFD, &n, &offsets) && n > 0 && offsets) {
            const std::vector<uint64_t> sub(offsets, offsets + n);
            for (uint64_t offset : sub) {
                if (!TIFFSetSubDirectory(tif.get(), offset)) continue;
                page_w = page_h = 0;
                TIFFGetField(tif.get(), TIFFTAG_IMAGEWIDTH, &page_w);
                TIFFGetField(tif.get(), TIFFTAG_IMAGELENGTH, &page_h);
                add_level(offset, page_w, page_h);
            }
        }
    }

    std::vector<WindowState> states(windows.size());
    for (size_t k = 0; k < windows.size(); ++k) {
        WindowState& s = states[k];
        s.win = &windows[k];
        const size_t n = static_cast<size_t>(windows[k].width) * windows[k].height;
        s.result.assign(n, 0.0f);
        s.page_sum.assign(n, 0.0f);
    }

    // A window reads a reduced level only when it is at least 2x coarser than
    // the image (insets keep the full resolution) and the level is no larger
    // than its output pixels; it then reads the coarsest such level.
    std::vector<size_t> full;
    std::vector<std::pair<size_t, std::vector<size_t>>> coarse;
    for (size_t k = 0; k < windows.size(); ++k) {
        const RasterWindow& w = windows[k];
        int best = -1;
        if (w.um_per_px >= 2.0 * spec.pixel_size_um) {
            for (size_t li = 0; li < levels.size(); ++li) {
                const Page& l = levels[li];
                if (l.px_um > w.um_per_px || l.py_um > w.um_per_px) continue;
                if (best < 0 || l.px_um > levels[static_cast<size_t>(best)].px_um) best = static_cast<int>(li);
            }
        }
        if (best < 0) {
            full.push_back(k);
            continue;
        }
        auto it = std::find_if(coarse.begin(), coarse.end(),
                               [&](const auto& e) { return e.first == static_cast<size_t>(best); });
        if (it == coarse.end()) coarse.push_back({static_cast<size_t>(best), {k}});
        else it->second.push_back(k);
    }

    auto render = [&](const Page& page, const std::vector<size_t>& ids) {
        std::vector<WindowMap> maps(ids.size());
        std::vector<std::pair<WindowState*, WindowMap*>> used;
        used.reserve(ids.size());
        for (size_t k = 0; k < ids.size(); ++k) {
            if (map_window(*states[ids[k]].win, page, spec, maps[k])) {
                used.emplace_back(&states[ids[k]], &maps[k]);
            }
        }
        if (used.empty()) return;
        if (TIFFCurrentDirOffset(tif.get()) != page.offset && !TIFFSetSubDirectory(tif.get(), page.offset)) {
            throw std::runtime_error("Image '" + spec.name + "': cannot read the page at offset " +
                                     std::to_string(page.offset));
        }
        read_page(tif.get(), spec, page, used);
    };
    info.n_pages = (full.empty() && !coarse.empty()) ? 1 : static_cast<int>(stack.size());
    for (const Page& page : stack) render(page, full);
    for (const auto& [li, ids] : coarse) render(levels[li], ids);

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
