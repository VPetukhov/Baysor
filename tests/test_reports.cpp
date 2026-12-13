// Offline HTML reports (dataset report, segmentation QC report): image
// encoding, rasterization, geometry, stain-image reading, SVG charts, option
// parsing, the generated pages and the outlines of 3D runs.

#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/reporting/kernel_maps.h"
#include "baysor/reporting/report_image.h"
#include "baysor/reporting/report_raster.h"
#include "baysor/reporting/reports.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/reporting/svg_charts.h"
#include "baysor/utils/options.h"

#include "test_cov_helpers.h"

#include <Eigen/Dense>
#include <gtest/gtest.h>
#include <tiffio.h>
#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using baysor_test::TempDir;

// ---------------------------------------------------------------------------
// Independent minimal PNG decoder (8-bit gray / RGB / RGBA, all filters)
// ---------------------------------------------------------------------------

struct Png {
    uint32_t width = 0, height = 0;
    int channels = 0;
    bool indexed = false;
    std::vector<uint8_t> px;
    std::vector<uint8_t> plte, trns;  // indexed images
};

uint32_t be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

std::vector<uint8_t> b64decode(const std::string& s) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<uint8_t> out;
    uint32_t acc = 0;
    int bits = 0;
    for (char c : s) {
        const int v = val(c);
        if (v < 0) break;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back(static_cast<uint8_t>(acc >> bits)); }
    }
    return out;
}

Png decode_png(const std::vector<uint8_t>& png) {
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    if (png.size() < 8 || !std::equal(sig, sig + 8, png.begin())) throw std::runtime_error("bad signature");
    Png out;
    std::vector<uint8_t> z;
    size_t pos = 8;
    bool iend = false;
    while (pos + 12 <= png.size()) {
        const uint32_t len = be32(&png[pos]);
        const std::string type(reinterpret_cast<const char*>(&png[pos + 4]), 4);
        const uint8_t* d = &png[pos + 8];
        const uint32_t crc = static_cast<uint32_t>(crc32(crc32(0L, Z_NULL, 0), &png[pos + 4], 4 + len));
        if (crc != be32(&png[pos + 8 + len])) throw std::runtime_error("bad CRC");
        if (type == "IHDR") {
            out.width = be32(d);
            out.height = be32(d + 4);
            out.channels = (d[9] == 0 || d[9] == 3) ? 1 : d[9] == 2 ? 3 : d[9] == 6 ? 4 : 0;
            out.indexed = d[9] == 3;
            if (d[8] != 8 || out.channels == 0) throw std::runtime_error("unsupported format");
        } else if (type == "PLTE") {
            out.plte.assign(d, d + len);
        } else if (type == "tRNS") {
            out.trns.assign(d, d + len);
        } else if (type == "IDAT") {
            z.insert(z.end(), d, d + len);
        } else if (type == "IEND") {
            iend = true;
        }
        pos += 12 + len;
    }
    if (!iend) throw std::runtime_error("no IEND");
    const size_t bpp = out.channels, stride = out.width * bpp;
    std::vector<uint8_t> raw((stride + 1) * out.height);
    uLongf n = static_cast<uLongf>(raw.size());
    if (uncompress(raw.data(), &n, z.data(), static_cast<uLong>(z.size())) != Z_OK || n != raw.size())
        throw std::runtime_error("inflate failed");
    out.px.assign(stride * out.height, 0);
    for (size_t y = 0; y < out.height; ++y) {
        const uint8_t f = raw[y * (stride + 1)];
        const uint8_t* src = &raw[y * (stride + 1) + 1];
        uint8_t* dst = &out.px[y * stride];
        const uint8_t* up = y ? &out.px[(y - 1) * stride] : nullptr;
        for (size_t i = 0; i < stride; ++i) {
            const int a = i >= bpp ? dst[i - bpp] : 0, b = up ? up[i] : 0, c = (up && i >= bpp) ? up[i - bpp] : 0;
            int pred = 0;
            switch (f) {
                case 0: pred = 0; break;
                case 1: pred = a; break;
                case 2: pred = b; break;
                case 3: pred = (a + b) / 2; break;
                case 4: {
                    const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
                    pred = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
                    break;
                }
                default: throw std::runtime_error("bad filter");
            }
            dst[i] = static_cast<uint8_t>(src[i] + pred);
        }
    }
    return out;
}

Png decode_uri(const std::string& uri) {
    const std::string prefix = "data:image/png;base64,";
    if (uri.rfind(prefix, 0) != 0) throw std::runtime_error("not a PNG data URI");
    return decode_png(b64decode(uri.substr(prefix.size())));
}


// Minimal baseline JPEG decoder for one-component images (tables are read
// from the stream).
std::vector<uint8_t> decode_gray_jpeg(const std::vector<uint8_t>& j, int& w, int& h) {
    size_t pos = 2;
    if (j.size() < 4 || j[0] != 0xff || j[1] != 0xd8) throw std::runtime_error("no SOI");
    int qt[64] = {0};
    struct Huff { std::vector<std::pair<std::pair<int, int>, int>> codes; };  // ((len, code), value)
    Huff dc, ac;
    static const int zz[64] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48,
                               41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
                               30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
    while (pos + 4 <= j.size()) {
        if (j[pos] != 0xff) throw std::runtime_error("bad marker");
        const int m = j[pos + 1];
        const int len = (j[pos + 2] << 8) | j[pos + 3];
        const uint8_t* d = &j[pos + 4];
        if (m == 0xdb) {
            for (int k = 0; k < 64; ++k) qt[zz[k]] = d[1 + k];
        } else if (m == 0xc0) {
            h = (d[1] << 8) | d[2];
            w = (d[3] << 8) | d[4];
            if (d[5] != 1) throw std::runtime_error("not gray");
        } else if (m == 0xc4) {
            Huff& t = (d[0] >> 4) ? ac : dc;
            int code = 0, k = 17;
            for (int l = 1; l <= 16; ++l) {
                for (int i = 0; i < d[l]; ++i) t.codes.push_back({{l, code++}, d[k++]});
                code <<= 1;
            }
        } else if (m == 0xda) {
            pos += 2 + len;
            break;
        }
        pos += 2 + len;
    }
    // Entropy-coded data with byte unstuffing.
    std::vector<uint8_t> data;
    for (; pos + 1 < j.size(); ++pos) {
        if (j[pos] == 0xff) {
            if (j[pos + 1] == 0x00) { data.push_back(0xff); ++pos; continue; }
            break;  // EOI
        }
        data.push_back(j[pos]);
    }
    size_t bit = 0;
    auto get = [&](int n) {
        int v = 0;
        for (int i = 0; i < n; ++i, ++bit) v = (v << 1) | ((data.at(bit / 8) >> (7 - bit % 8)) & 1);
        return v;
    };
    auto sym = [&](const Huff& t) {
        int code = 0;
        for (int l = 1; l <= 16; ++l) {
            code = (code << 1) | get(1);
            for (const auto& c : t.codes) if (c.first.first == l && c.first.second == code) return c.second;
        }
        throw std::runtime_error("bad Huffman code");
    };
    auto extend = [](int v, int n) { return (n && v < (1 << (n - 1))) ? v - (1 << n) + 1 : v; };
    std::vector<uint8_t> img(static_cast<size_t>(w) * h);
    int prev = 0;
    for (int by = 0; by < h; by += 8) {
        for (int bx = 0; bx < w; bx += 8) {
            double c[64] = {0};
            const int n = sym(dc);
            prev += extend(get(n), n);
            c[0] = prev * qt[0];
            for (int k = 1; k < 64;) {
                const int rs = sym(ac);
                if (rs == 0) break;
                if (rs == 0xf0) { k += 16; continue; }
                k += rs >> 4;
                const int s = rs & 15;
                c[zz[k]] = extend(get(s), s) * qt[zz[k]];
                ++k;
            }
            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    double v = 0;
                    for (int u = 0; u < 8; ++u)
                        for (int vv = 0; vv < 8; ++vv)
                            v += (u ? 0.5 : std::sqrt(0.125)) * (vv ? 0.5 : std::sqrt(0.125)) * c[vv * 8 + u] *
                                 std::cos((2 * x + 1) * u * M_PI / 16) * std::cos((2 * y + 1) * vv * M_PI / 16);
                    if (by + y < h && bx + x < w)
                        img[static_cast<size_t>(by + y) * w + bx + x] =
                            static_cast<uint8_t>(std::clamp(std::lround(v + 128), 0L, 255L));
                }
            }
        }
    }
    return img;
}

// ---------------------------------------------------------------------------
// TIFF writer for stain tests
// ---------------------------------------------------------------------------

struct TiffSpec {
    uint32_t width = 40, height = 30;
    int pages = 1;
    int bits = 8;
    int format = SAMPLEFORMAT_UINT;
    int spp = 1;
    bool tiled = false;
    uint16_t compression = COMPRESSION_NONE;
    bool reduced_last_page = false;  // append a half-size reduced-resolution page
};

void write_tiff(const std::string& path, const TiffSpec& s, const std::function<double(int, int, int, int)>& value) {
    TIFF* t = TIFFOpen(path.c_str(), "w");
    ASSERT_NE(t, nullptr);
    const int total = s.pages + (s.reduced_last_page ? 1 : 0);
    for (int pg = 0; pg < total; ++pg) {
        const bool reduced = pg == s.pages;
        const uint32_t w = reduced ? s.width / 2 : s.width, h = reduced ? s.height / 2 : s.height;
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, w);
        TIFFSetField(t, TIFFTAG_IMAGELENGTH, h);
        TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, s.spp);
        TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, s.bits);
        TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, s.format);
        TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(t, TIFFTAG_PHOTOMETRIC, s.spp == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
        TIFFSetField(t, TIFFTAG_COMPRESSION, s.compression);
        if (reduced) TIFFSetField(t, TIFFTAG_SUBFILETYPE, FILETYPE_REDUCEDIMAGE);
        const int bytes = s.bits / 8;
        auto put = [&](uint8_t* dst, int x, int y) {
            for (int k = 0; k < s.spp; ++k) {
                const double v = reduced ? 255.0 : value(pg, x, y, k);
                if (bytes == 1) dst[k] = static_cast<uint8_t>(v);
                else if (bytes == 2) { const uint16_t u = static_cast<uint16_t>(v); std::memcpy(dst + 2 * k, &u, 2); }
                else if (bytes == 4 && s.format == SAMPLEFORMAT_IEEEFP) {
                    const float u = static_cast<float>(v);
                    std::memcpy(dst + 4 * k, &u, 4);
                } else if (bytes == 4) { const uint32_t u = static_cast<uint32_t>(v); std::memcpy(dst + 4 * k, &u, 4); }
                else { const uint64_t u = static_cast<uint64_t>(v); std::memcpy(dst + 8 * k, &u, 8); }
            }
        };
        const size_t px_bytes = static_cast<size_t>(bytes) * s.spp;
        if (s.tiled && !reduced) {
            const uint32_t tw = 16, th = 16;
            TIFFSetField(t, TIFFTAG_TILEWIDTH, tw);
            TIFFSetField(t, TIFFTAG_TILELENGTH, th);
            std::vector<uint8_t> tile(tw * th * px_bytes);
            for (uint32_t ty = 0; ty < h; ty += th) {
                for (uint32_t tx = 0; tx < w; tx += tw) {
                    std::fill(tile.begin(), tile.end(), 0);
                    for (uint32_t yy = 0; yy < th; ++yy)
                        for (uint32_t xx = 0; xx < tw; ++xx)
                            if (tx + xx < w && ty + yy < h)
                                put(&tile[(yy * tw + xx) * px_bytes], tx + xx, ty + yy);
                    TIFFWriteTile(t, tile.data(), tx, ty, 0, 0);
                }
            }
        } else {
            TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 7);
            std::vector<uint8_t> row(w * px_bytes);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) put(&row[x * px_bytes], x, y);
                TIFFWriteScanline(t, row.data(), y, 0);
            }
        }
        TIFFWriteDirectory(t);
    }
    TIFFClose(t);
}

// ---------------------------------------------------------------------------
// Synthetic dataset for the report generators
// ---------------------------------------------------------------------------

struct Synthetic {
    baysor::MoleculeData data;
    std::vector<std::string> ncv;
    std::vector<double> edges;
    baysor::NoiseFitResult noise;
    std::vector<int> assignment, clusters;
    std::vector<double> assign_conf;
    baysor::PolygonCollection polygons;
    Eigen::MatrixXd cell_stats;
    std::vector<std::string> cell_names;
    std::vector<std::unordered_map<int, int>> trace;
    baysor::PriorInputOptions prior;
};

// Cells on a grid in a W x H um field; two "tissue types" left and right.
Synthetic make_synthetic(bool with_z = true, unsigned seed = 7, double W = 200, double H = 150) {
    Synthetic s;
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 2.0);
    std::uniform_real_distribution<double> ux(0.0, W), uy(0.0, H);
    const int n_genes = 12;
    for (int g = 0; g < n_genes; ++g) s.data.gene_names.push_back("G" + std::to_string(g + 1));
    int cell = 0;
    std::vector<double> cx, cy;
    for (double y = 6; y < H; y += 12) {
        for (double x = 6; x < W; x += 12) {
            ++cell;
            cx.push_back(x);
            cy.push_back(y);
            const int type = x < W / 2 ? 0 : 1;
            for (int k = 0; k < 40; ++k) {
                s.data.x.push_back(x + nd(rng));
                s.data.y.push_back(y + nd(rng));
                if (with_z) s.data.z.push_back(static_cast<double>(k % 3));
                s.data.gene.push_back(1 + type * 6 + static_cast<int>(rng() % 6));
                s.assignment.push_back(cell);
                s.clusters.push_back(type + 1);
                s.data.prior_segmentation.push_back(k < 30 ? cell : 0);
            }
        }
    }
    for (int k = 0; k < 300; ++k) {  // background noise
        s.data.x.push_back(ux(rng));
        s.data.y.push_back(uy(rng));
        if (with_z) s.data.z.push_back(1.0);
        s.data.gene.push_back(1 + static_cast<int>(rng() % n_genes));
        s.assignment.push_back(0);
        s.clusters.push_back(1 + static_cast<int>(rng() % 2));
        s.data.prior_segmentation.push_back(0);
    }
    const std::int64_t n = s.data.n_molecules();
    for (int i = 0; i < n; ++i) {
        s.data.confidence.push_back(s.assignment[i] > 0 ? 0.97 : 0.2);
        s.assign_conf.push_back(s.assignment[i] > 0 ? 0.9 : 0.4);
        s.ncv.push_back(s.data.x[i] < W / 2 ? "#d04030" : "#3060d0");
        s.edges.push_back(s.assignment[i] > 0 ? 1.5 + 0.1 * (i % 7) : 6.0 + (i % 5));
    }
    s.noise.params.signal_mu = 1.8; s.noise.params.signal_sigma = 0.3;
    s.noise.params.noise_mu = 7.0; s.noise.params.noise_sigma = 1.5;

    s.cell_names = {"x", "y", "cluster", "n_transcripts", "density", "elongation", "area", "avg_confidence",
                    "avg_assignment_confidence", "max_cluster_frac", "lifespan"};
    s.cell_stats.resize(cell, static_cast<int>(s.cell_names.size()));
    for (int c = 0; c < cell; ++c) {
        const int type = cx[c] < W / 2 ? 1 : 2;
        s.cell_stats.row(c) << cx[c], cy[c], type, 40, 0.8, 1.3, 50.0, 0.97, 0.9, (c % 5 == 0 ? 0.6 : 0.95), 20;
        Eigen::MatrixXd sq(2, 4);
        sq << cx[c] - 4, cx[c] + 4, cx[c] + 4, cx[c] - 4,
              cy[c] - 4, cy[c] - 4, cy[c] + 4, cy[c] + 4;
        s.polygons["cell_" + std::to_string(c + 1)] = sq;
    }
    for (int it = 0; it < 30; ++it) s.trace.push_back({{15, 300 - it}, {30, cell + (30 - it) / 3}});
    s.prior.type = baysor::PriorInputType::Column;
    s.prior.column_name = "prior";
    return s;
}

baysor::ReportInputs run_inputs(const Synthetic& s) {
    baysor::ReportInputs in;
    in.data = &s.data;
    in.ncv_color = &s.ncv;
    in.edge_lengths = &s.edges;
    in.noise = &s.noise;
    in.confidence_nn_id = 5;
    in.input_path = "synthetic <data>.csv";
    in.command = "baysor run --plot";
    in.assignment = &s.assignment;
    in.molecule_clusters = &s.clusters;
    in.assignment_confidence = &s.assign_conf;
    in.polygons = &s.polygons;
    in.cell_stats = &s.cell_stats;
    in.cell_stat_names = &s.cell_names;
    in.n_components_trace = &s.trace;
    in.prior = &s.prior;
    in.scale = 4.0;
    in.scale_std = "25%";
    in.min_molecules_per_cell = 30;
    in.settings.inset_px = 160;  // keep the tests fast
    in.settings.inset_target_molecules = 600;  // ~50 um insets in the 200 x 150 um field
    return in;
}

// Plain string scanning: std::regex recurses per character and overflows the
// stack on multi-megabyte data URIs.
bool loads_from_network(const std::string& html) {
    std::string lower(html.size(), ' ');
    std::transform(html.begin(), html.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
    for (const char* attr : {"src=\"http://", "src=\"https://", "url(http://", "url(https://", "url(\"http", "url('http"}) {
        if (lower.find(attr) != std::string::npos) return true;
    }
    // href on anything but a plain hyperlink (<a ...>) loads a resource, e.g. <link href=...>.
    for (const char* attr : {"href=\"http://", "href=\"https://"}) {
        for (size_t pos = lower.find(attr); pos != std::string::npos; pos = lower.find(attr, pos + 1)) {
            const size_t tag = lower.rfind('<', pos);
            if (tag == std::string::npos || lower.compare(tag, 3, "<a ") != 0) return true;
        }
    }
    return false;
}

TEST(Reports, NetworkCheckAllowsDocumentationHyperlinks) {
    EXPECT_FALSE(loads_from_network("<p>see <a href=\"https://kharchenkolab.github.io/Baysor/latest/reports/#maps\">Maps</a></p>"));
    EXPECT_TRUE(loads_from_network("<link rel=\"stylesheet\" href=\"https://cdn.example/x.css\">"));
    EXPECT_TRUE(loads_from_network("<script src=\"https://cdn.jsdelivr.net/npm/vega@5\"></script>"));
}

// The <main> of a report: the page body without the sticky header, the
// navigation and the lightbox of the tail.
std::string report_main(const std::string& html) {
    const size_t a = html.find("<main>"), b = html.find("</main>");
    if (a == std::string::npos || b == std::string::npos || b < a) return {};
    return html.substr(a + 6, b - a - 6);
}

std::string report_tab(const std::string& html, const std::string& id) {
    const std::string main = report_main(html);
    const size_t pos = main.find("id=\"" + id + "\"");
    if (pos == std::string::npos) return {};
    const size_t end = main.find("<div class=\"tabpanel\"", pos);
    return main.substr(pos, end == std::string::npos ? end : end - pos);
}

// Move every figure block (<div class="fig" ...> ... </div>, nested divs
// included) out of `body` and return them in page order.
std::vector<std::string> take_fig_blocks(std::string& body) {
    std::vector<std::string> blocks;
    size_t pos = 0;
    while ((pos = body.find("<div class=\"fig\"", pos)) != std::string::npos) {
        size_t depth = 0, i = pos, end = std::string::npos;
        while (i < body.size()) {
            const size_t open = body.find("<div", i), close = body.find("</div>", i);
            if (close == std::string::npos) break;
            if (open != std::string::npos && open < close) {
                ++depth;
                i = open + 4;
            } else {
                --depth;
                i = close + 6;
                if (depth == 0) { end = i; break; }
            }
        }
        if (end == std::string::npos) break;
        blocks.push_back(body.substr(pos, end - pos));
        body.erase(pos, end - pos);
    }
    return blocks;
}

// Sentences of a how-to paragraph: a '.', '!' or '?' ends a sentence when a
// space (or the end of the text) follows, so decimals and "µm" stay inside it.
std::vector<std::string> sentences_of(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (ch != '.' && ch != '!' && ch != '?') continue;
        if (i + 1 < text.size() && text[i + 1] != ' ') continue;
        out.push_back(text.substr(start, i - start + 1));
        start = i + 2;
    }
    return out;
}

size_t words_of(const std::string& text) {
    size_t n = 0;
    bool in_word = false;
    for (char ch : text) {
        const bool space = ch == ' ' || ch == '\n' || ch == '\t';
        if (!space && !in_word) ++n;
        in_word = !space;
    }
    return n;
}

size_t occurrences(const std::string& hay, const std::string& needle) {
    size_t n = 0;
    for (size_t pos = hay.find(needle); pos != std::string::npos; pos = hay.find(needle, pos + 1)) ++n;
    return n;
}

// http(s) URLs printed as plain text instead of an attribute of a tag. URLs
// inside the page script (the SVG namespace) are code, not text.
std::vector<std::string> bare_urls(const std::string& html) {
    std::vector<std::string> out;
    for (const char* scheme : {"http://", "https://"}) {
        for (size_t pos = html.find(scheme); pos != std::string::npos; pos = html.find(scheme, pos + 1)) {
            const size_t tag = html.rfind('<', pos), gt = html.rfind('>', pos);
            const bool in_tag = tag != std::string::npos && (gt == std::string::npos || tag > gt);
            if (in_tag) continue;
            const size_t script = html.rfind("<script", pos), script_end = html.rfind("</script>", pos);
            if (script != std::string::npos && (script_end == std::string::npos || script > script_end)) continue;
            out.push_back(html.substr(pos, 70));
        }
    }
    return out;
}

std::vector<std::string> data_uris(const std::string& html) {
    std::vector<std::string> out;
    const std::string key = "\"data:image/png;base64,";
    for (size_t pos = html.find(key); pos != std::string::npos; pos = html.find(key, pos + 1)) {
        const size_t end = html.find('"', pos + 1);
        out.push_back(html.substr(pos + 1, end - pos - 1));
    }
    return out;
}

} // namespace

// ===========================================================================
// report_image
// ===========================================================================

TEST(ReportImage, PngRoundTripForAllChannelCounts) {
    std::mt19937 rng(3);
    for (int ch : {1, 3, 4}) {
        baysor::Image8 img(37, 23, ch);
        for (size_t i = 0; i < img.pixels.size(); ++i) {
            // Smooth gradient plus noise so that every filter type is useful somewhere.
            img.pixels[i] = static_cast<uint8_t>((i % 97) * 2 + (rng() % 5));
        }
        const Png p = decode_png(baysor::encode_png_image(img));
        EXPECT_EQ(p.width, 37u);
        EXPECT_EQ(p.height, 23u);
        EXPECT_EQ(p.channels, ch);
        EXPECT_EQ(p.px, img.pixels) << "channels " << ch;
    }
}

TEST(ReportImage, PngRejectsEmptyAndBadChannels) {
    EXPECT_THROW(baysor::encode_png_image(baysor::Image8{}), std::invalid_argument);
    EXPECT_THROW(baysor::encode_png_image(baysor::Image8(2, 2, 2)), std::invalid_argument);
    EXPECT_EQ(baysor::png_data_uri(baysor::Image8{}), "");
}

TEST(ReportImage, ParallelDataUrisKeepOrder) {
    baysor_test::PoolSizeGuard g(4);
    std::vector<baysor::Image8> imgs;
    for (int k = 0; k < 6; ++k) imgs.emplace_back(5 + k, 4, 1, static_cast<uint8_t>(10 * k));
    std::vector<const baysor::Image8*> ptrs;
    for (const auto& im : imgs) ptrs.push_back(&im);
    ptrs.push_back(nullptr);
    const auto uris = baysor::png_data_uris(ptrs);
    ASSERT_EQ(uris.size(), 7u);
    for (int k = 0; k < 6; ++k) {
        const Png p = decode_uri(uris[k]);
        EXPECT_EQ(p.width, static_cast<uint32_t>(5 + k));
        EXPECT_EQ(p.px[0], 10 * k);
    }
    EXPECT_EQ(uris[6], "");
}

TEST(ReportImage, JpegRoundTripIsClose) {
    // Smooth blobs plus fine texture, odd size to exercise edge padding.
    baysor::Image8 img(53, 37, 1);
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x < img.width; ++x)
            img.pixels[y * img.width + x] = static_cast<uint8_t>(
                std::clamp(128 + 90 * std::sin(x / 7.0) * std::cos(y / 5.0) + ((x * 7 + y * 3) % 11) - 5, 0.0, 255.0));
    for (int quality : {50, 90}) {
        const auto jpg = baysor::encode_jpeg_gray(img, quality);
        ASSERT_GE(jpg.size(), 4u);
        EXPECT_EQ(jpg[0], 0xff); EXPECT_EQ(jpg[1], 0xd8);
        EXPECT_EQ(jpg[jpg.size() - 2], 0xff); EXPECT_EQ(jpg.back(), 0xd9);
        int w = 0, h = 0;
        const auto dec = decode_gray_jpeg(jpg, w, h);
        ASSERT_EQ(w, 53);
        ASSERT_EQ(h, 37);
        double mae = 0;
        int max_err = 0;
        for (size_t i = 0; i < dec.size(); ++i) {
            const int e = std::abs(int(dec[i]) - int(img.pixels[i]));
            mae += e;
            max_err = std::max(max_err, e);
        }
        mae /= dec.size();
        EXPECT_LT(mae, quality >= 90 ? 2.5 : 6.0) << quality;
        EXPECT_LT(max_err, quality >= 90 ? 20 : 45) << quality;
    }
    // A flat image compresses to almost nothing and decodes exactly.
    baysor::Image8 flat(64, 64, 1, 200);
    const auto fj = baysor::encode_jpeg_gray(flat, 85);
    EXPECT_LT(fj.size(), 1000u);
    int w = 0, h = 0;
    const auto fd = decode_gray_jpeg(fj, w, h);
    EXPECT_TRUE(std::all_of(fd.begin(), fd.end(), [](uint8_t v) { return std::abs(int(v) - 200) <= 1; }));
    EXPECT_THROW(baysor::encode_jpeg_gray(baysor::Image8(4, 4, 3)), std::invalid_argument);
    EXPECT_EQ(baysor::jpeg_data_uri(baysor::Image8{}), "");
    EXPECT_EQ(baysor::jpeg_data_uri(flat).rfind("data:image/jpeg;base64,/9j/", 0), 0u);
    const auto uris = baysor::jpeg_data_uris({&flat, nullptr});
    EXPECT_FALSE(uris[0].empty());
    EXPECT_TRUE(uris[1].empty());
}

TEST(ReportImage, Base64KnownVectors) {
    auto enc = [](const std::string& s) {
        return baysor::base64_encode(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    };
    EXPECT_EQ(enc(""), "");
    EXPECT_EQ(enc("f"), "Zg==");
    EXPECT_EQ(enc("fo"), "Zm8=");
    EXPECT_EQ(enc("foo"), "Zm9v");
    EXPECT_EQ(enc("foob"), "Zm9vYg==");
    EXPECT_EQ(enc("fooba"), "Zm9vYmE=");
    EXPECT_EQ(enc("foobar"), "Zm9vYmFy");
}

TEST(ReportImage, HexColoursAndColourMaps) {
    baysor::Rgb c{1, 2, 3};
    EXPECT_TRUE(baysor::parse_hex_color("#A0b1C2", c));
    EXPECT_EQ(c.r, 0xa0); EXPECT_EQ(c.g, 0xb1); EXPECT_EQ(c.b, 0xc2);
    EXPECT_EQ(baysor::to_hex(c), "#a0b1c2");
    for (const char* bad : {"", "#12345", "123456x", "#12345g", "#1234567"}) {
        baysor::Rgb d{9, 9, 9};
        EXPECT_FALSE(baysor::parse_hex_color(bad, d)) << bad;
        EXPECT_EQ(d.r, 9);
    }
    // Viridis: dark purple to yellow; NaN and out-of-range values are clamped.
    const auto v0 = baysor::viridis(0.0), v1 = baysor::viridis(1.0);
    EXPECT_NEAR(v0.r, 68, 4); EXPECT_NEAR(v0.g, 1, 4); EXPECT_NEAR(v0.b, 84, 4);
    EXPECT_NEAR(v1.r, 253, 4); EXPECT_NEAR(v1.g, 231, 4); EXPECT_NEAR(v1.b, 37, 6);
    EXPECT_EQ(baysor::to_hex(baysor::viridis(-3)), baysor::to_hex(v0));
    EXPECT_EQ(baysor::to_hex(baysor::viridis(NAN)), baysor::to_hex(v0));
    EXPECT_EQ(baysor::to_hex(baysor::viridis(7)), baysor::to_hex(v1));
    std::set<std::string> cats;
    for (int k = 0; k < 40; ++k) cats.insert(baysor::to_hex(baysor::categorical_color(k)));
    EXPECT_EQ(cats.size(), 40u);
    EXPECT_EQ(baysor::to_hex(baysor::categorical_color(-1)), baysor::to_hex(baysor::categorical_color(0)));
}

// ===========================================================================
// report_raster
// ===========================================================================

TEST(ReportRaster, SpatialIndexOffsetsAreSixtyFourBit) {
    // The CSR offsets are cumulative over all molecules: int32 would overflow
    // above 2^31. Checked as a type (the values need 2^31 points) and through a
    // query that spans several grid cells.
    static_assert(sizeof(baysor::SpatialIndex::Offset) == 8,
                  "SpatialIndex offsets are 64-bit");
    static_assert(std::is_same<baysor::SpatialIndex::Offset, std::int64_t>::value,
                  "SpatialIndex offsets are int64");
    std::vector<double> x, y;
    for (int i = 0; i < 100; ++i) {
        x.push_back(i * 3.0);
        y.push_back(i % 10);
    }
    const baysor::SpatialIndex idx(x, y, 5.0);
    auto hits = idx.query(0.0, -1.0, 300.0, 12.0);
    EXPECT_EQ(hits.size(), x.size());
    // query() returns the ids in cell order: sort before checking the set.
    std::sort(hits.begin(), hits.end());
    for (std::size_t k = 1; k < hits.size(); ++k) EXPECT_LT(hits[k - 1], hits[k]);
}

TEST(ReportRaster, SpatialIndexCapsTheGridForWrongUnitCoordinates) {
    // Coordinates in nanometres read as micrometres: a 10^7 x 10^7 box with
    // 200-unit cells would ask for 2.5e9 cells, a 20 GB offset array and a
    // 32-bit flat cell index that wraps. The cell is widened to the grid cap
    // instead, and every point is still found.
    std::vector<double> x, y;
    for (int i = 0; i < 100; ++i) {
        x.push_back(i * 99731.0);
        y.push_back(i * 79193.0);
    }
    const baysor::SpatialIndex idx(x, y, 200.0);
    const auto hits = idx.query(-1.0, -1.0, 1e7, 1e7);
    EXPECT_EQ(hits.size(), x.size());
    EXPECT_TRUE(idx.query(1e6, 2e6, 1.5e6, 2.5e6).size() < x.size());
}

TEST(ReportRaster, SpatialIndexMatchesBruteForce) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(-50, 150);
    std::vector<double> x(3000), y(3000);
    for (size_t i = 0; i < x.size(); ++i) { x[i] = u(rng); y[i] = u(rng) * 0.5; }
    const baysor::SpatialIndex idx(x, y, 7.0);
    for (int q = 0; q < 50; ++q) {
        double a = u(rng), b = u(rng), c = u(rng) * 0.5, d = u(rng) * 0.5;
        if (a > b) std::swap(a, b);
        if (c > d) std::swap(c, d);
        std::vector<std::int64_t> expected;
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(x.size()); ++i)
            if (x[i] >= a && x[i] <= b && y[i] >= c && y[i] <= d) expected.push_back(i);
        auto got = idx.query(a, c, b, d);
        std::sort(got.begin(), got.end());
        EXPECT_EQ(got, expected);
    }
    EXPECT_TRUE(idx.query(10, 10, 5, 5).empty());  // inverted rectangle
    EXPECT_TRUE(baysor::SpatialIndex().query(0, 0, 1, 1).empty());
}

TEST(ReportRaster, RenderAveragesOverlapsIndependentlyOfOrder) {
    baysor::RasterWindow w{0.0, 0.0, 1.0, 10, 8};
    const std::vector<double> x = {2.5, 2.5, 7.5, 100.0}, y = {2.5, 2.5, 5.5, 100.0};
    const std::vector<uint32_t> rgb = {0xff0000, 0x0000ff, 0x00ff00, 0xffffff};
    const auto a = baysor::render_molecules(w, x, y, rgb, {0, 1, 2, 3}, 0);
    const auto b = baysor::render_molecules(w, x, y, rgb, {3, 2, 1, 0}, 0);
    EXPECT_EQ(a.pixels, b.pixels);
    ASSERT_EQ(a.channels, 4);
    const uint8_t* p = a.at(2, 2);  // red and blue averaged
    EXPECT_EQ(p[0], 128); EXPECT_EQ(p[1], 0); EXPECT_EQ(p[2], 128); EXPECT_EQ(p[3], 255);
    const uint8_t* q = a.at(7, 5);
    EXPECT_EQ(q[1], 255); EXPECT_EQ(q[3], 255);
    EXPECT_EQ(a.at(0, 0)[3], 0);  // empty pixels stay transparent
    int opaque = 0;
    for (size_t i = 3; i < a.pixels.size(); i += 4) opaque += a.pixels[i] == 255;
    EXPECT_EQ(opaque, 2);  // the out-of-window molecule is skipped
    // Radius 1: a molecule covers its 3 x 3 neighbourhood.
    const auto r1 = baysor::render_molecules(w, x, y, rgb, {2}, 1);
    opaque = 0;
    for (size_t i = 3; i < r1.pixels.size(); i += 4) opaque += r1.pixels[i] == 255;
    EXPECT_EQ(opaque, 9);
}

TEST(ReportRaster, WindowsAndGrids) {
    const auto box = baysor::points_bbox({1.0, 11.0, 4.0}, {2.0, 3.0, 22.0});
    EXPECT_DOUBLE_EQ(box.xmin, 1.0); EXPECT_DOUBLE_EQ(box.xmax, 11.0);
    EXPECT_DOUBLE_EQ(box.ymin, 2.0); EXPECT_DOUBLE_EQ(box.ymax, 22.0);
    const auto w = baysor::window_for_bbox(box, 0.5);
    EXPECT_EQ(w.width, 20); EXPECT_EQ(w.height, 40);
    const auto c = baysor::centered_window(10, 20, 30, 60);
    EXPECT_DOUBLE_EQ(c.x0, -5); EXPECT_DOUBLE_EQ(c.y0, 5); EXPECT_DOUBLE_EQ(c.um_per_px, 0.5);
    EXPECT_DOUBLE_EQ(c.x1(), 25);

    const auto g = baysor::make_grid(box, 5.0);
    EXPECT_EQ(g.nx, 3); EXPECT_EQ(g.ny, 5);
    EXPECT_EQ(g.cell(1.0, 2.0), 0);
    EXPECT_EQ(g.cell(11.0, 22.0), 4 * 3 + 2);  // max corner is inside
    EXPECT_EQ(g.cell(0.9, 5.0), -1);
    EXPECT_EQ(g.cell(NAN, 5.0), -1);
    EXPECT_EQ(g.cell(100.0, 5.0), -1);
    EXPECT_DOUBLE_EQ(g.center_x(1), 8.5);
    EXPECT_DOUBLE_EQ(g.center_y(3), 9.5);  // bin 3 is in the second row
    EXPECT_EQ(baysor::grid_cells(g, {1.0, 50.0}, {2.0, 2.0}), (std::vector<std::int64_t>{0, -1}));

    // A wrong-unit box (1e7 x 1e7 um in 2 um bins) would need 2.5e13 bins: the
    // grid widens its bins instead of overflowing the flat bin index.
    const baysor::BBox huge{0.0, 0.0, 1e7, 1e7};
    const auto big = baysor::make_grid(huge, 2.0);
    EXPECT_GT(big.bin, 2.0);
    EXPECT_LE(static_cast<double>(big.nx) * big.ny, baysor::kMaxGridBins);
    EXPECT_GE(big.cell(1e7, 1e7), 0);      // the max corner is inside the last bin
    EXPECT_EQ(big.cell(3e7, 0.0), -1);        // beyond the last bin

    std::vector<float> v(g.size(), NAN);
    v[0] = 0.0f; v[1] = 1.0f;
    const auto img = baysor::map_index_image(v, {}, g.nx, g.ny, 0.0, 1.0);
    EXPECT_EQ(img.at(2, 0)[0], baysor::kMapOutside);
    EXPECT_EQ(img.at(0, 0)[0], 0);
    EXPECT_EQ(img.at(1, 0)[0], baysor::kMapLevels - 1);
    const auto rev = baysor::map_index_image(v, {}, g.nx, g.ny, 1.0, 0.0);
    EXPECT_EQ(rev.at(1, 0)[0], 0);

    EXPECT_DOUBLE_EQ(baysor::finite_quantile({3.0, NAN, 1.0, 2.0}, 0.5), 2.0);
    EXPECT_DOUBLE_EQ(baysor::finite_quantile({0.0, 10.0}, 0.25), 2.5);
    EXPECT_TRUE(std::isnan(baysor::finite_quantile({NAN}, 0.5)));
}

TEST(ReportRaster, OutlineRasterDrawsRingsAndSkipsTinyCells) {
    // Two 10 x 10 um squares at 1 um/px in a 24 x 24 px window.
    baysor::PolygonSet set;
    set.cell_id = {1, 2};
    set.coords = {{0, 0, 10, 0, 10, 10, 0, 10}, {12, 12, 22, 12, 22, 22, 12, 22}};
    set.bbox = {{0, 0, 10, 10}, {12, 12, 22, 22}};
    const baysor::RasterWindow w{0, 0, 1.0, 24, 24};
    EXPECT_DOUBLE_EQ(baysor::median_cell_size_px(set, w), 10.0);
    const auto img = baysor::outline_raster(set, w);
    ASSERT_EQ(img.width, 24);
    ASSERT_EQ(img.channels, 4);
    EXPECT_EQ(img.at(5, 0)[3], 255);    // top edge of the first square
    EXPECT_EQ(img.at(0, 5)[3], 255);    // its left edge
    EXPECT_EQ(img.at(5, 5)[3], 0);      // transparent inside
    EXPECT_EQ(img.at(15, 5)[3], 0);     // empty window area
    EXPECT_EQ(img.at(13, 12)[3], 255);  // second square
    // Cells smaller than a couple of pixels would only tint the tissue.
    EXPECT_EQ(baysor::outline_raster(set, w, 1, /*min_cell_px=*/11.0).at(5, 0)[3], 0);
    // The default of the toggle follows the cell size at that resolution.
    bool on = true;
    EXPECT_TRUE(baysor::outline_layer_state(set, w, on));
    EXPECT_TRUE(on);
    const baysor::RasterWindow coarse{0, 0, 5.0, 4, 4};  // 2 px cells: not drawn at all
    on = true;
    EXPECT_FALSE(baysor::outline_layer_state(set, coarse, on));
    EXPECT_FALSE(on);
    const baysor::RasterWindow small_px{0, 0, 1.6, 15, 15};  // 6 px cells: drawn, off by default
    on = true;
    EXPECT_TRUE(baysor::outline_layer_state(set, small_px, on));
    EXPECT_FALSE(on);
}

TEST(ReportRaster, PolygonPathsAreOrderedAndClipped) {    baysor::PolygonCollection polys;
    Eigen::MatrixXd a(2, 3), b(2, 3), bad(1, 1);
    a << 0, 4, 4,
         0, 0, 4;
    b << 20, 24, 24,
         20, 20, 24;
    polys["cell_10"] = b;
    polys["cell_2"] = a;
    polys["cell_bad"] = bad;
    const auto set = baysor::make_polygon_set(polys);
    ASSERT_EQ(set.coords.size(), 2u);
    EXPECT_EQ(set.cell_id, (std::vector<int>{2, 10}));
    EXPECT_DOUBLE_EQ(set.bbox[1].xmax, 24);

    baysor::RasterWindow w{0, 0, 0.5, 20, 20};  // covers 0..10 um: only cell_2
    EXPECT_EQ(baysor::polygons_svg_path(set, w), "M0.0 0.0L8.0 0.0L8.0 8.0Z");
    baysor::RasterWindow all{0, 0, 1.0, 30, 30};
    const auto d = baysor::polygons_svg_path(set, all);
    EXPECT_EQ(std::count(d.begin(), d.end(), 'Z'), 2);
    EXPECT_LT(d.find("M0.0"), d.find("M20.0"));
}

// ===========================================================================
// stain images
// ===========================================================================

TEST(StainImage, ParseImageArguments) {
    auto [n, p] = baysor::parse_image_arg(" dapi = /data/x=y.tif ");
    EXPECT_EQ(n, "dapi");
    EXPECT_EQ(p, "/data/x=y.tif");
    for (const char* bad : {"dapi", "=x.tif", "dapi=", " = "}) {
        EXPECT_THROW(baysor::parse_image_arg(bad), std::invalid_argument) << bad;
    }
    auto [x, y] = baysor::parse_image_origin("-3108.9, 12");
    EXPECT_DOUBLE_EQ(x, -3108.9);
    EXPECT_DOUBLE_EQ(y, 12);
    for (const char* bad : {"", "1", "1,", "a,2", "1,2,3", "1;2", "nan,1"}) {
        EXPECT_THROW(baysor::parse_image_origin(bad), std::invalid_argument) << bad;
    }
}

TEST(StainImage, AreaMeanWithinPagesAndMaxOverPages) {
    TempDir tmp("stain_basic");
    TiffSpec ts;
    ts.width = 40; ts.height = 30; ts.pages = 3; ts.reduced_last_page = true;
    // Page p is bright (200) in column band [10p, 10p + 10), 10 elsewhere;
    // the reduced-resolution page (255) must be ignored.
    write_tiff(tmp.file("s.tif"), ts, [](int p, int x, int, int) { return (x >= 10 * p && x < 10 * p + 10) ? 200 : 10; });
    baysor::StainImageSpec spec{"dapi", tmp.file("s.tif"), 0.5, 100.0, 50.0};

    // Window 1: 4 x 3 output pixels of 5 um = 10 x 10 image pixels each.
    baysor::RasterWindow w1{100.0, 50.0, 5.0, 4, 3};
    // Window 2: finer than the image (nearest pixel), partly outside it.
    baysor::RasterWindow w2{118.0, 50.0, 0.25, 16, 4};
    baysor::StainImageInfo info;
    const auto out = baysor::read_stain_windows(spec, {w1, w2}, &info);
    EXPECT_EQ(info.width, 40);
    EXPECT_EQ(info.height, 30);
    EXPECT_EQ(info.n_pages, 3);
    EXPECT_EQ(info.bits_per_sample, 8);
    ASSERT_EQ(out.size(), 2u);
    ASSERT_EQ(out[0].size(), 12u);
    // Columns 0..2 are bright in one page each -> max 200; column 3 never.
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) EXPECT_FLOAT_EQ(out[0][j * 4 + i], 200.0f) << i << "," << j;
        EXPECT_FLOAT_EQ(out[0][j * 4 + 3], 10.0f);
    }
    // w2: x from 118 um = image column 36 (0.25 um output pixels = half pixels),
    // so output column i maps to image column 36 + i / 2; columns >= 40 are outside.
    for (int i = 0; i < 16; ++i) {
        const int col = 36 + i / 2;
        const float expected = col < 40 ? 10.0f : 0.0f;
        EXPECT_FLOAT_EQ(out[1][i], expected) << i;
    }
}

TEST(StainImage, SixteenBitTiledCompressedAndRgb) {
    TempDir tmp("stain_formats");
    auto f = [](int p, int x, int y, int k) { return 1000.0 * (p + 1) + 10.0 * x + y + 100.0 * k; };
    baysor::RasterWindow w{0.0, 0.0, 2.0, 5, 4};  // 2 x 2 image pixels per output pixel
    auto expect_means = [&](const std::vector<float>& v, int spp, int pages) {
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < 5; ++i) {
                // mean over x in {2i, 2i+1}, y in {2j, 2j+1}, mean over samples, last page is max.
                const double e = 1000.0 * pages + 10.0 * (2 * i + 0.5) + (2 * j + 0.5) + 100.0 * (spp - 1) / 2.0;
                EXPECT_NEAR(v[j * 5 + i], e, 1e-3) << i << "," << j;
            }
        }
    };
    for (bool tiled : {false, true}) {
        for (uint16_t comp : {static_cast<uint16_t>(COMPRESSION_NONE), static_cast<uint16_t>(COMPRESSION_ADOBE_DEFLATE)}) {
            TiffSpec ts;
            ts.width = 20; ts.height = 18; ts.pages = 2; ts.bits = 16; ts.tiled = tiled; ts.compression = comp;
            const std::string path = tmp.file("t" + std::to_string(tiled) + std::to_string(comp) + ".tif");
            write_tiff(path, ts, f);
            baysor::StainImageInfo info;
            const auto out = baysor::read_stain_windows({"m", path, 1.0, 0.0, 0.0}, {w}, &info);
            EXPECT_EQ(info.tiled, tiled);
            EXPECT_EQ(info.bits_per_sample, 16);
            expect_means(out[0], 1, 2);
        }
    }
    TiffSpec rgb;
    rgb.width = 20; rgb.height = 18; rgb.spp = 3;
    write_tiff(tmp.file("rgb.tif"), rgb, [&](int p, int x, int y, int k) { return std::fmod(f(p, x, y, k), 256.0); });
    baysor::StainImageInfo info;
    const auto out = baysor::read_stain_windows({"he", tmp.file("rgb.tif"), 1.0, 0.0, 0.0}, {{0.0, 0.0, 1.0, 1, 1}}, &info);
    EXPECT_EQ(info.samples_per_pixel, 3);
    EXPECT_NEAR(out[0][0], (std::fmod(1000.0, 256.0) + std::fmod(1100.0, 256.0) + std::fmod(1200.0, 256.0)) / 3.0, 1e-3);
}

// A window that starts in the middle of a compressed strip: TIFFReadScanline
// cannot seek there ("Compression algorithm does not support random access"),
// so the reader decodes whole strips. This is the normal case for a
// whole-slide morphology image with a cropped or filtered molecule table.
TEST(StainImage, WindowInsideACompressedStrip) {
    TempDir tmp("stain_midstrip");
    auto value = [](int, int x, int y, int) { return 100.0 * x + y; };
    for (uint16_t comp : {static_cast<uint16_t>(COMPRESSION_ADOBE_DEFLATE),
                          static_cast<uint16_t>(COMPRESSION_NONE)}) {
        TiffSpec ts;
        ts.width = 20; ts.height = 40; ts.bits = 16; ts.compression = comp;
        const std::string path = tmp.file("strip" + std::to_string(comp) + ".tif");
        write_tiff(path, ts, value);  // 7 rows per strip
        // Image rows 10..17: strip 1 holds rows 7..13, the window starts inside it.
        baysor::RasterWindow w{0.0, 10.0, 1.0, 20, 8};
        baysor::StainImageInfo info;
        const auto out = baysor::read_stain_windows({"dapi", path, 1.0, 0.0, 0.0}, {w}, &info);
        ASSERT_EQ(out.size(), 1u);
        ASSERT_EQ(out[0].size(), 20u * 8u);
        for (int j = 0; j < 8; ++j) {
            for (int i = 0; i < 20; ++i) {
                // One output pixel per image pixel: row 10 + j of the image.
                EXPECT_NEAR(out[0][j * 20 + i], 100.0 * i + 10.0 + j, 1e-3) << i << "," << j;
            }
        }
        // A single row inside the strip, and one across the strip boundary.
        const auto one = baysor::read_stain_windows({"dapi", path, 1.0, 0.0, 0.0},
                                                     {baysor::RasterWindow{0.0, 12.0, 1.0, 20, 1}});
        for (int i = 0; i < 20; ++i) EXPECT_NEAR(one[0][i], 100.0 * i + 12.0, 1e-3) << i;
        const auto across = baysor::read_stain_windows({"dapi", path, 1.0, 0.0, 0.0},
                                                        {baysor::RasterWindow{0.0, 13.0, 1.0, 20, 2}});
        // Rows 13 and 14: the strip boundary is between them.
        for (int i = 0; i < 20; ++i) {
            EXPECT_NEAR(across[0][i], 100.0 * i + 13.0, 1e-3) << i;
            EXPECT_NEAR(across[0][20 + i], 100.0 * i + 14.0, 1e-3) << i;
        }
    }
}

TEST(StainImage, ErrorsAndContrast) {
    EXPECT_THROW(baysor::read_stain_windows({"x", "/nonexistent/x.tif", 1.0}, {}), std::runtime_error);
    EXPECT_THROW(baysor::read_stain_windows({"x", "/nonexistent/x.tif", 0.0}, {}), std::runtime_error);
    TempDir tmp("stain_err");
    tmp.write("not.tif", "this is not a tiff");
    EXPECT_THROW(baysor::read_stain_windows({"x", tmp.file("not.tif"), 1.0}, {}), std::runtime_error);

    // 64-bit integer and 8/16-bit float samples have no sample_value() case:
    // they are refused instead of rendering a black stain.
    for (const auto& [bits, format] : {std::pair{64, int(SAMPLEFORMAT_UINT)}, std::pair{64, int(SAMPLEFORMAT_INT)},
                                       std::pair{16, int(SAMPLEFORMAT_IEEEFP)}}) {
        TiffSpec ts;
        ts.width = 8; ts.height = 4; ts.bits = bits; ts.format = format;
        const std::string path = tmp.file("bad" + std::to_string(bits) + std::to_string(format) + ".tif");
        write_tiff(path, ts, [](int, int x, int, int) { return 1.0 * x; });
        EXPECT_THROW_MSG(baysor::read_stain_windows({"x", path, 1.0}, {}), std::runtime_error,
                         "unsupported sample format");
    }
    // 32-bit float samples are read.
    {
        TiffSpec ts;
        ts.width = 8; ts.height = 4; ts.bits = 32; ts.format = SAMPLEFORMAT_IEEEFP;
        write_tiff(tmp.file("f32.tif"), ts, [](int, int x, int, int) { return 10.0 * x; });
        const auto out = baysor::read_stain_windows({"f", tmp.file("f32.tif"), 1.0}, {{0.0, 0.0, 1.0, 8, 1}});
        ASSERT_EQ(out[0].size(), 8u);
        EXPECT_NEAR(out[0][3], 30.0, 1e-3);
    }

    std::vector<float> v;
    for (int i = 0; i <= 1000; ++i) v.push_back(static_cast<float>(i));
    v.push_back(0.0f);  // zeros (outside the image) are ignored
    // The report's quantile rule interpolates between the neighbouring order
    // statistics; a floor index would give exactly 100 and 900 here.
    const auto c = baysor::estimate_stain_contrast(v, 0.1, 0.9);
    EXPECT_NEAR(c.lo, 100.9, 1e-6);
    EXPECT_NEAR(c.hi, 900.1, 1e-6);
    const auto interp = baysor::estimate_stain_contrast({1.0f, 2.0f, 3.0f, 4.0f}, 0.5, 0.75);
    EXPECT_NEAR(interp.lo, 2.5, 1e-9);
    EXPECT_NEAR(interp.hi, 3.25, 1e-9);
    const auto flat = baysor::estimate_stain_contrast({5.0f, 5.0f});
    EXPECT_GT(flat.hi, flat.lo);
    const auto empty = baysor::estimate_stain_contrast({});
    EXPECT_DOUBLE_EQ(empty.lo, 0.0);
    const auto g = baysor::stain_to_gray({0.0f, 100.0f, 140.0f, 300.0f}, 2, 2, {100.0, 202.0});
    EXPECT_EQ(g.channels, 1);
    EXPECT_EQ(g.pixels, (std::vector<uint8_t>{0, 0, 100, 255}));
}

// ===========================================================================
// SVG charts
// ===========================================================================

TEST(SvgCharts, HistogramBinsAndCharts) {
    const auto b = baysor::histogram_bins({0.0, 1.0, 2.0, 3.0, NAN, 100.0}, 4, 0.0, 4.0);
    EXPECT_EQ(b.counts, (std::vector<double>{1, 1, 1, 2}));  // 100 is clamped into the last bin
    // A value far outside the range goes to the last bin, not the first (the
    // int conversion used to overflow).
    const auto far = baysor::histogram_bins({0.0, 0.0, 0.0, 5.4e7}, 4, 0.0, 0.5);
    EXPECT_EQ(far.counts, (std::vector<double>{3, 0, 0, 1}));
    const auto auto_range = baysor::histogram_bins({1.0, 1.0}, 3);
    ASSERT_EQ(auto_range.counts.size(), 3u);
    EXPECT_DOUBLE_EQ(auto_range.counts[1], 2.0);
    EXPECT_TRUE(baysor::histogram_bins({NAN}, 4).counts.empty());

    baysor::ChartOptions o;
    o.title = "A <b> & \"c\"";
    o.log_y = true;
    const auto h = baysor::svg_histogram(b, o, {{"fit", "#f00", {0, 4}, {1, 1}}}, {{2.0, "mark"}});
    EXPECT_EQ(h.rfind("<svg", 0), 0u);
    EXPECT_NE(h.find("A &lt;b&gt; &amp; &quot;c&quot;"), std::string::npos);
    EXPECT_NE(h.find("mark"), std::string::npos);
    EXPECT_NE(baysor::svg_histogram({}, o).find("no data"), std::string::npos);
    EXPECT_NE(baysor::svg_line_chart({}, o).find("no data"), std::string::npos);
    baysor::ChartOptions lo;
    lo.y_max = 5;
    const auto l = baysor::svg_line_chart({{"s", "#000", {1, 2, 3}, {1, 50, 2}}}, lo);
    EXPECT_NE(l.find("<polyline"), std::string::npos);
    EXPECT_NE(baysor::svg_stacked_bars({"g1", "g2"}, {{"a", "#111", {1, 2}}, {"b", "#222", {3, 4}}}, o).find("g2"),
              std::string::npos);
    EXPECT_NE(baysor::svg_stacked_bars({}, {}, o).find("no data"), std::string::npos);
    EXPECT_NE(baysor::svg_labeled_scatter({0, 1}, {0, 1}, {1, 2}, {"x<y", "z"}, o).find("x&lt;y"), std::string::npos);
    EXPECT_NE(baysor::svg_colorbar(0, 1, true).find("<rect"), std::string::npos);
    EXPECT_EQ(baysor::format_number(12345), "12.3k");
    EXPECT_EQ(baysor::format_number(2.5e6), "2.5M");
    EXPECT_EQ(baysor::format_number(0.123456), "0.123");
    EXPECT_EQ(baysor::format_number(42), "42");
    EXPECT_EQ(baysor::format_number(NAN), "NA");
    EXPECT_EQ(baysor::esc("<'&'>"), "&lt;&#39;&amp;&#39;&gt;");
}

// The interactive line chart keeps the static SVG and adds a JSON payload that
// the report script reads; everything the script needs must be in the markup.
TEST(SvgCharts, InteractiveLineChart) {
    auto count = [](const std::string& s, const std::string& sub) {
        size_t n = 0, at = 0;
        while ((at = s.find(sub, at)) != std::string::npos) { ++n; at += sub.size(); }
        return n;
    };
    baysor::ChartOptions o;
    o.title = "cells";
    o.x_label = "iteration";
    o.y_label = "cells";
    o.y_max = 100;
    const auto off = baysor::svg_line_chart({{"a", "#111111", {1, 2, 3}, {10, 40, 90}}}, o);
    EXPECT_EQ(off.rfind("<svg", 0), 0u);
    EXPECT_EQ(off.find("cbox"), std::string::npos);

    o.interactive = true;
    const auto on = baysor::svg_line_chart({{"one \"x\" & y", "#111111", {1, 2, 3}, {10, 40, 90}},
                                            {"b", "#222222", {1, 2, 3}, {5, 6, 7}}},
                                           o);
    EXPECT_EQ(on.rfind("<div class=\"cbox\" data-chart=\"", 0), 0u);
    EXPECT_NE(on.find("<svg class=\"chart\""), std::string::npos);
    EXPECT_NE(on.find("<polyline class=\"ser\""), std::string::npos);
    EXPECT_NE(on.find("data-cz=\"reset\""), std::string::npos);
    EXPECT_NE(on.find("<g class=\"cg\""), std::string::npos);
    EXPECT_NE(on.find("<g class=\"cl\""), std::string::npos);
    // The shared x vector is written once, not once per series.
    EXPECT_EQ(count(on, "&quot;x&quot;:[1,2,3]"), 1u);
    EXPECT_EQ(count(on, "&quot;y&quot;:"), 2u);
    // Ranges as drawn: y_max caps the axis and the 5 % headroom is included.
    EXPECT_NE(on.find("&quot;y0&quot;:0"), std::string::npos);
    EXPECT_NE(on.find("&quot;y1&quot;:94.5"), std::string::npos);
    EXPECT_NE(on.find("&quot;px&quot;:[58.0,26.0,"), std::string::npos);
    EXPECT_NE(on.find("&quot;xl&quot;:&quot;iteration&quot;"), std::string::npos);
    // Series names are JSON-escaped and then HTML-escaped in the attribute.
    EXPECT_NE(on.find("one \\&quot;x\\&quot; &amp; y"), std::string::npos);

    // Series with different x vectors carry their own x.
    const auto diff = baysor::svg_line_chart({{"a", "#1", {1, 2}, {1, 2}}, {"b", "#2", {1, 3}, {1, 2}}}, o);
    EXPECT_NE(diff.find("&quot;s&quot;:[{&quot;x&quot;:[1,2]"), std::string::npos);
    // Log-y charts say so, so the tooltip and the zoom use 10^v - 1 labels.
    o.log_y = true;
    EXPECT_NE(baysor::svg_line_chart({{"a", "#1", {1, 2}, {1, 2}}}, o).find("&quot;lg&quot;:1"), std::string::npos);
    // Other chart types ignore the flag, and an empty interactive chart stays
    // a plain SVG.
    EXPECT_EQ(baysor::svg_histogram({{0, 1, 2}, {1, 2}}, o).find("cbox"), std::string::npos);
    EXPECT_EQ(baysor::svg_line_chart({}, o).find("cbox"), std::string::npos);

    // A true log10 axis keeps small shares readable, and a stop window is
    // shaded in both the static SVG and the interactive payload.
    baysor::ChartOptions lg;
    lg.interactive = true;
    lg.log10_y = true;
    lg.y_floor = 1e-4;
    lg.x_band0 = 20;
    lg.x_band1 = 40;
    lg.x_band_label = "stop window";
    const auto logchart = baysor::svg_line_chart(
        {{"share", "#111111", {1, 40}, {100.0, 0.001}}}, lg);
    EXPECT_NE(logchart.find("&quot;lg10&quot;:1"), std::string::npos);
    EXPECT_NE(logchart.find("&quot;fl&quot;:0.0001"), std::string::npos);
    EXPECT_NE(logchart.find("&quot;b&quot;:[20,40,&quot;stop window&quot;]"), std::string::npos);
    EXPECT_NE(logchart.find(">0.0001</text>"), std::string::npos);
    EXPECT_NE(logchart.find("fill-opacity=\"0.10\""), std::string::npos);
    EXPECT_NE(logchart.find("stop window"), std::string::npos);
}

// ===========================================================================
// Options: --image (the images are CLI-only; there is no config section)
// ===========================================================================

TEST(ReportOptions, ImageOptionsAndDump) {
    TempDir tmp("report_opts");
    // [plotting] keeps the registration values; the images themselves have no
    // config key and are given with --image only.
    const auto cfg = tmp.write("c.toml",
                               "[plotting]\nimage_pixel_size = 0.25\nimage_origin_x = -10.5\nimage_origin_y = 3\n");
    auto opts = baysor::load_config(cfg);
    EXPECT_TRUE(opts.plotting.images.empty());
    EXPECT_DOUBLE_EQ(opts.plotting.image_pixel_size, 0.25);
    opts.plotting.images = {{"dapi", "/a/d.tif"}, {"membrane", "/a/m.tif"}};
    const auto specs = baysor::stain_specs_from_options(opts.plotting);
    ASSERT_EQ(specs.size(), 2u);
    EXPECT_EQ(specs[1].name, "membrane");
    EXPECT_DOUBLE_EQ(specs[1].origin_x_um, -10.5);
    EXPECT_DOUBLE_EQ(specs[1].origin_y_um, 3.0);

    // The dump records the registration, not the images; without images it
    // has no image keys.
    baysor::save_params_toml(opts, "cmd", tmp.file("dump.toml"));
    const std::string dump = baysor_test::read_text_file(tmp.file("dump.toml"));
    EXPECT_NE(dump.find("image_pixel_size = 0.25\n"), std::string::npos) << dump;
    // And the dump reads back.
    const auto back = baysor::load_config(tmp.file("dump.toml"));
    EXPECT_TRUE(back.plotting.images.empty());
    EXPECT_DOUBLE_EQ(back.plotting.image_origin_x, -10.5);
    // Registration values keep full precision in the dump.
    opts.plotting.image_origin_x = -3108.923657188209;
    baysor::save_params_toml(opts, "cmd", tmp.file("dump2.toml"));
    EXPECT_DOUBLE_EQ(baysor::load_config(tmp.file("dump2.toml")).plotting.image_origin_x, -3108.923657188209);
    baysor::RunOptions plain;
    baysor::save_params_toml(plain, "cmd", tmp.file("plain.toml"));
    EXPECT_EQ(baysor_test::read_text_file(tmp.file("plain.toml")).find("image"), std::string::npos);

    baysor::PlottingOptions no_px;
    no_px.images = {{"dapi", "/a/d.tif"}};
    EXPECT_THROW(baysor::stain_specs_from_options(no_px), std::invalid_argument);
    EXPECT_TRUE(baysor::stain_specs_from_options(baysor::PlottingOptions{}).empty());
}

// ===========================================================================
// Report generation
// ===========================================================================

TEST(Reports, TabInventoryFoldsAndMergedSummary) {
    Synthetic s = make_synthetic();
    std::fill(s.data.confidence.begin(), s.data.confidence.end(), 0.1);
    auto in = run_inputs(s);
    in.scale = 1;
    baysor::NcvReportEmbedding nr;
    nr.sample_ids = {0, 1, 2};
    nr.sample_umap_x = {0, 1, 2};
    nr.sample_umap_y = {1, 0, 1};
    nr.gene_ids = {0, 1, 2};
    nr.gene_molecules = {10, 20, 30};
    nr.gene_umap_x = {0.0, 1.0, 2.0};
    nr.gene_umap_y = {1.0, 0.0, 1.0};
    nr.gene_colors = {"#ff0000", "#00ff00", "#0000ff"};
    in.ncv_report = &nr;
    const auto out = baysor::generate_reports(in, true);
    const std::string& h = out.html;
    EXPECT_LT(h.find(">Segmentation Statistics</a>"), h.find(">Dataset Report</a>"));
    EXPECT_LT(h.find(">Dataset Report</a>"), h.find(">QC maps</a>"));
    EXPECT_NE(h.find("aria-controls=\"tab-stats\" aria-selected=\"true\""), std::string::npos);
    EXPECT_NE(h.find("id=\"tab-dataset\" aria-labelledby=\"tab-dataset-link\" hidden"), std::string::npos);
    EXPECT_NE(h.find("id=\"tab-qc\" aria-labelledby=\"tab-qc-link\" hidden"), std::string::npos);
    const std::string stats = report_tab(h, "tab-stats"), ds = report_tab(h, "tab-dataset"), qc = report_tab(h, "tab-qc");
    auto ordered = [](const std::string& tab, const std::vector<std::string>& ids) {
        size_t last = 0;
        for (const auto& id : ids) {
            const size_t at = tab.find("id=\"" + id + "\"");
            EXPECT_NE(at, std::string::npos) << id;
            EXPECT_GT(at, last) << id;
            last = at;
        }
    };
    ordered(stats, {"qc-dist", "qc-cells", "qc-conf", "qc-conv", "ds-artifacts"});
    ordered(ds, {"ds-overview", "ds-insets", "ds-clusters", "ds-genes", "ds-structure", "qc-manifold"});
    // The legacy Genes anchor has a real content box: zero-width inline
    // aliases can scroll to the wrong line on narrow screens.
    EXPECT_NE(ds.find("<div id=\"ds-structure\">"), std::string::npos);
    ordered(qc, {"qc-maps"});
    EXPECT_EQ(occurrences(stats, "<details "), 5u);
    EXPECT_EQ(occurrences(ds, "<details "), 5u);
    EXPECT_EQ(occurrences(qc, "<details "), 1u);
    for (const char* id : {"ds-overview", "qc-manifold", "ds-genes"}) EXPECT_EQ(stats.find("id=\"" + std::string(id) + "\""), std::string::npos);
    // The merged Summary sits under the title and the tabs, above the tab content.
    EXPECT_GT(h.find("id=\"ds-summary\""), h.find("</header>"));
    EXPECT_LT(h.find("id=\"ds-summary\""), h.find("<main>"));
    EXPECT_EQ(occurrences(h, "><h2>Summary</h2>"), 1u);
    EXPECT_NE(h.find("id=\"ds-summary\"><summary>"), std::string::npos);
    for (size_t p = h.find("<details "); p != std::string::npos; p = h.find("<details ", p + 1)) {
        const std::string tag = h.substr(p, h.find('>', p) - p);
        EXPECT_EQ(tag.find(" open") == std::string::npos, tag.find("ds-summary") != std::string::npos) << tag;
    }
    EXPECT_NE(h.find("Expected noise level is 90%"), std::string::npos);
    EXPECT_NE(h.find("scale may be off"), std::string::npos);
    EXPECT_EQ(occurrences(h, "<table class=\"kv\">"), 1u);
    const size_t warnings = occurrences(h, "<div class=\"warn l1\">");
    EXPECT_NE(h.find(std::to_string(warnings) + " warnings"), std::string::npos);
}

TEST(Reports, GeneManifoldHasOnePointPerGeneAndBothViews) {
    const Synthetic s = make_synthetic();
    auto in = run_inputs(s);
    baysor::NcvReportEmbedding nr;
    nr.sample_ids = {0, 1, 2};
    nr.sample_umap_x = {0.0, 1.0, 2.0};
    nr.sample_umap_y = {1.0, 0.0, 1.0};
    nr.gene_ids = {0, 1, 2};
    nr.gene_molecules = {10, 20, 30};
    nr.gene_umap_x = {0.5, 1.5, 2.5};
    nr.gene_umap_y = {1.5, 0.5, 1.5};
    nr.gene_colors = {"#ff0000", "#00ff00", "#0000ff"};
    in.ncv_report = &nr;

    baysor::ClusteringResult clustering;
    clustering.exprs = Eigen::MatrixXd::Zero(2, 12);
    clustering.exprs(0, 0) = 0.9; clustering.exprs(1, 0) = 0.1;
    clustering.exprs(0, 1) = 0.2; clustering.exprs(1, 1) = 0.8;
    clustering.exprs(0, 2) = 0.7; clustering.exprs(1, 2) = 0.3;
    in.clustering = &clustering;

    const auto out = baysor::generate_reports(in, true);
    const std::string ds = report_tab(out.html, "tab-dataset");
    EXPECT_NE(ds.find("data-fig=\"qc-manifold\""), std::string::npos);
    EXPECT_NE(ds.find("class=\"gene-manifold\""), std::string::npos);
    EXPECT_NE(ds.find("class=\"mf-canvas\""), std::string::npos);
    EXPECT_NE(ds.find("class=\"mf-data\""), std::string::npos);
    EXPECT_NE(ds.find("Molecule cluster"), std::string::npos);
    EXPECT_NE(ds.find("\"g\":[\"G1\",\"G2\",\"G3\"]"), std::string::npos);
    EXPECT_NE(ds.find("\"k\":[1,2,1]"), std::string::npos);
    EXPECT_NE(ds.find("3 of 12 genes have molecules"), std::string::npos);
    EXPECT_NE(ds.find("9 genes without molecules"), std::string::npos);
    EXPECT_NE(ds.find("r0 × √zoom, capped at 12 screen pixels"), std::string::npos);
    EXPECT_NE(ds.find("clamp(60 / √12, 0.75, 6.5)"), std::string::npos);
    EXPECT_NE(ds.find("baseRadius*Math.sqrt(Math.max(0.01,zoom))"), std::string::npos);
    EXPECT_NE(ds.find("var hit=Math.max(2,dotRadius()+1)"), std::string::npos);
    EXPECT_NE(ds.find("hover or tap a dot"), std::string::npos);
    EXPECT_NE(ds.find("ResizeObserver"), std::string::npos);
    EXPECT_FALSE(loads_from_network(out.html));
}

TEST(Reports, GeneManifoldFallbackUsesClusterShareNotRawCounts) {
    Synthetic s = make_synthetic();
    // Cluster 1 holds most molecules; G2 is the only gene enriched in cluster 2.
    for (size_t i = 0; i < s.clusters.size(); ++i) s.clusters[i] = s.data.gene[i] == 2 ? 2 : 1;
    auto in = run_inputs(s);
    baysor::NcvReportEmbedding nr;
    nr.gene_ids = {0, 1, 2};
    nr.gene_molecules = {10, 20, 30};
    nr.gene_umap_x = {0.0, 1.0, 2.0};
    nr.gene_umap_y = {0.0, 1.0, 2.0};
    nr.gene_colors = {"#ff0000", "#00ff00", "#0000ff"};
    in.ncv_report = &nr;

    const auto out = baysor::generate_reports(in, true);
    const std::string ds = report_tab(out.html, "tab-dataset");
    EXPECT_NE(ds.find("\"k\":[1,2,1]"), std::string::npos);
    EXPECT_NE(ds.find("\"kn\":2"), std::string::npos);
}

TEST(Reports, IterationsRowAndConvergenceChartsCountIterations) {
    // The cell-count trace holds the state before the first iteration and one
    // entry per iteration: 31 entries are 30 iterations, plotted at x = 0..30.
    Synthetic s = make_synthetic();
    s.trace.clear();
    for (int it = 0; it <= 30; ++it) s.trace.push_back({{15, 300 - it}, {30, 50 + it / 3}});
    const auto out = baysor::generate_reports(run_inputs(s), true);
    const std::string stats = report_tab(out.html, "tab-stats");
    // The merged Summary sits above the tabs.
    EXPECT_NE(out.html.find("<td>Iterations</td><td>30;"), std::string::npos);
    EXPECT_EQ(out.html.find("<td>Iterations</td><td>31"), std::string::npos);
    // Both thresholds have a point in every entry, so the chart payload shares
    // one x list, which starts at the initial state (0) and ends at iteration 30.
    EXPECT_NE(stats.find("&quot;x&quot;:[0,1,2,3,"), std::string::npos);
    EXPECT_NE(stats.find("&quot;x1&quot;:30"), std::string::npos);
    // The trace's own layout: the drift window is the last 10% (at least 3).
    EXPECT_NE(out.html.find("cell count change over the last 3 iterations"), std::string::npos);
}

TEST(Reports, ConvergenceChartUsesTheQuantileShareAndStopWindow) {
    const Synthetic s = make_synthetic();
    auto in = run_inputs(s);
    baysor::ClusteringResult clustering;
    clustering.above_tol_fracs = {0.8, 0.5, 0.2, 0.08, 0.04, 0.02, 0.001, 0.0005, 0.0};
    clustering.stop_tolerance = 0.01;
    clustering.stop_window = 3;
    clustering.stop_iteration = 9;
    clustering.converged = true;
    in.clustering = &clustering;

    const auto out = baysor::generate_reports(in, true);
    const std::string stats = report_tab(out.html, "tab-stats");
    EXPECT_NE(stats.find("Molecule clustering convergence"), std::string::npos);
    EXPECT_NE(stats.find("changed by ≥ tolerance"), std::string::npos);
    EXPECT_NE(stats.find("0.1 % threshold"), std::string::npos);
    EXPECT_NE(stats.find("% molecules (log)"), std::string::npos);
    EXPECT_NE(stats.find("stop window"), std::string::npos);
    EXPECT_NE(stats.find("The run stopped after 9 iterations"), std::string::npos);
    EXPECT_NE(stats.find("quantile criterion"), std::string::npos);
    EXPECT_EQ(stats.find("max prob. difference"), std::string::npos);
    EXPECT_EQ(stats.find("molecules changed"), std::string::npos);
}

TEST(Reports, PreviewReportIsOfflineAndHasTheViews) {
    const Synthetic s = make_synthetic();
    baysor::ReportInputs in;
    in.data = &s.data;
    in.ncv_color = &s.ncv;
    in.edge_lengths = &s.edges;
    in.noise = &s.noise;
    in.confidence_nn_id = 5;
    baysor::GeneStructureEmbedding gs;
    gs.x = {0, 1, 2};
    gs.y = {0, 1, 0};
    gs.gene_names = {"G1", "G2", "G3"};
    gs.marker_sizes = {1, 2, 3};
    in.gene_structure = &gs;
    in.settings.inset_px = 128;
    in.settings.n_dataset_insets = 4;
    const auto out = baysor::generate_reports(in, /*with_segmentation_report=*/true);
    EXPECT_EQ(out.html.find("id=\"tab-qc\""), std::string::npos); // no assignment: no QC tab
    const std::string& h = out.html;
    EXPECT_FALSE(loads_from_network(h));
    for (const char* text : {"id=\"ds-overview\"", "class=\"viewer\"", "data-k=\"ncv\"", "data-k=\"density\"",
                             "data-k=\"confidence\"", "data-k=\"z\"", "figure class=\"inset\"", "Gene structure",
                             "Molecules per z plane", "Noise model", "ds-inset-1"}) {
        EXPECT_NE(h.find(text), std::string::npos) << text;
    }
    EXPECT_EQ(h.find("svg class=\"poly\""), std::string::npos);  // no polygons in a preview
    EXPECT_EQ(h.find("Stain:"), std::string::npos);
    for (const auto& uri : data_uris(h)) EXPECT_NO_THROW(decode_uri(uri));
}

TEST(Reports, RunReportHasQcMapsAndMergedWarnings) {
    // A larger tissue field exercises the map raster and dataset insets.
    const Synthetic s = make_synthetic(true, 7, 400, 300);
    const auto in = run_inputs(s);
    const auto out = baysor::generate_reports(in, true);
    ASSERT_FALSE(out.html.empty());
    EXPECT_FALSE(loads_from_network(out.html));
    EXPECT_NE(out.html.find("svg class=\"poly\""), std::string::npos);
    EXPECT_NE(out.html.find("data-k=\"cluster\""), std::string::npos);
    EXPECT_NE(out.html.find("Molecule clusters"), std::string::npos);
    const std::string& q = out.html;
    for (const char* text : {"mapmeta\" hidden data-k=\"noise\"", "data-k=\"assign_conf\"", "data-k=\"purity\"",
                             "data-k=\"n_mols\"", "data-k=\"cell_density\"", "data-k=\"area\"", "data-k=\"prior\"",
                             "data-k=\"dominant\"", "Dominant cluster", "class=\"supmeta\" hidden data-sup=\"cell\"",
                             "h = 4.00 µm for molecule maps", "class=\"thumb",
                             "id=\"tab-qc\"", "Number of cells", "Cell area", "π·scale²",
                             "synthetic &lt;data&gt;.csv"}) {
        EXPECT_NE(q.find(text), std::string::npos) << text;
    }
    // Median area 50 um^2 vs pi * 4^2 = 50.3: no scale warning; 300 noise
    // molecules of ~10k: no noise warning.
    EXPECT_EQ(q.find("scale may be off"), std::string::npos);
    EXPECT_EQ(q.find("are noise"), std::string::npos);
    for (const auto& uri : data_uris(q)) EXPECT_NO_THROW(decode_uri(uri));

    // A wrong scale and a short run raise warnings.
    auto in2 = in;
    in2.scale = 1.0;
    const auto out2 = baysor::generate_reports(in2, true);
    EXPECT_NE(out2.html.find("scale may be off"), std::string::npos);
    EXPECT_NE(out2.html.find("larger than 4× the expected area"), std::string::npos);
}

// Every in-page link must resolve to an id of the page, also in a run without
// NCV colours and molecule clusters (the grey "molecules" fallback): a nav
// entry for a section that was not drawn is a dead link (REPORT-13/REPORT-26).
TEST(Reports, LocalLinksResolveWithoutNcvColoursAndClusters) {
    const Synthetic s = make_synthetic(false, 7, 300, 200);
    const auto in = run_inputs(s);
    auto check_links = [](const std::string& html) {
        std::set<std::string> ids;
        for (size_t pos = html.find(" id=\""); pos != std::string::npos; pos = html.find(" id=\"", pos + 1)) {
            const size_t start = pos + 5, end = html.find('"', start);
            ASSERT_NE(end, std::string::npos);
            ids.insert(html.substr(start, end - start));
        }
        int n_local = 0;
        for (size_t pos = html.find("href=\"#"); pos != std::string::npos; pos = html.find("href=\"#", pos + 1)) {
            const size_t start = pos + 7, end = html.find('"', start);
            ASSERT_NE(end, std::string::npos);
            const std::string target = html.substr(start, end - start);
            EXPECT_EQ(ids.count(target), 1u) << "dead link #" << target;
            ++n_local;
        }
        EXPECT_GT(n_local, 3);  // the tab and section links are checked
    };
    {
        auto in_run = in;
        in_run.ncv_color = nullptr;
        in_run.molecule_clusters = nullptr;
        const auto out = baysor::generate_reports(in_run, true);
        ASSERT_FALSE(out.html.empty());
        EXPECT_FALSE(loads_from_network(out.html));
        EXPECT_EQ(out.html.find("data-k=\"ncv\""), std::string::npos);
        EXPECT_EQ(out.html.find("data-k=\"cluster\""), std::string::npos);
        EXPECT_NE(out.html.find("data-k=\"gene\""), std::string::npos);  // grey molecules
        check_links(out.html);
    }
    {
        auto in_preview = in;
        in_preview.ncv_color = nullptr;
        in_preview.assignment = nullptr;
        in_preview.molecule_clusters = nullptr;
        const auto out = baysor::generate_reports(in_preview, true);
        ASSERT_FALSE(out.html.empty());
        check_links(out.html);
    }
}

// The whole-tissue views draw the cell outlines as one raster layer (not one
// SVG path per cell) behind the same "cell outlines" toggle as the insets.
TEST(Reports, OverviewAndMapViewsDrawCellOutlines) {
    const Synthetic s = make_synthetic(true, 7, 400, 300);
    const auto in = run_inputs(s);
    const auto out = baysor::generate_reports(in, true);
    auto count = [](const std::string& h, const std::string& needle) {
        size_t n = 0;
        for (size_t pos = h.find(needle); pos != std::string::npos; pos = h.find(needle, pos + 1)) ++n;
        return n;
    };
    // Whole overview, gene maps, cluster maps and the QC map viewer.
    EXPECT_EQ(count(out.html, "<img class=\"poly big\""), 4u);
    EXPECT_EQ(count(out.html, "data-g=\"poly\" data-k=\"on\""), 4u);
    EXPECT_EQ(out.html.find("qc-loc"), std::string::npos);
    for (const std::string* h : {&out.html}) {
        EXPECT_NE(h->find("<label><input type=\"checkbox\" data-g=\"poly\"> cell outlines</label>"),
                  std::string::npos);
        // The layer is one PNG data URI, not an SVG path per cell.
        const size_t img = h->find("<img class=\"poly big\"");
        ASSERT_NE(img, std::string::npos);
        // A shared payload reference is also a raster, not per-cell SVG.
        const size_t end = h->find('>', img);
        const std::string tag = h->substr(img, end - img);
        EXPECT_TRUE(tag.find("data-src=\"data:image/png;base64,") != std::string::npos ||
                    tag.find("data-image-ref=") != std::string::npos);
    }

    // Without polygons (preview) there are no outlines and no toggle.
    const Synthetic p = make_synthetic();
    baysor::ReportInputs prev;
    prev.data = &p.data;
    prev.ncv_color = &p.ncv;
    const auto out3 = baysor::generate_reports(prev, false);
    EXPECT_EQ(out3.html.find("<img class=\"poly big\""), std::string::npos);
    EXPECT_EQ(out3.html.find("data-g=\"poly\""), std::string::npos);
}

// The Summary states the two cell counts and what each counts: the cells with
// enough molecules (maps and statistics) and every row of the cell-stats
// table, including the fragments below the -m threshold.
TEST(Reports, PriorRowCountsTheMergedPriorFlag) {
    // The "Prior" row takes its merged-cell number from the merged_prior QC
    // flag of the same Summary, not from a second rule over prior-labelled
    // molecules only (the synthetic fixture labels 30 of every cell's 40).
    const Synthetic s = make_synthetic();
    baysor::QcFlagSummary qc;
    qc.n_cells = 40;
    qc.n_flagged_cells = 3;
    qc.per_flag[baysor::QC_FLAG_MERGED_PRIOR] = 3;
    qc.per_flag[baysor::QC_FLAG_ADMIXED] = 7;
    auto in = run_inputs(s);
    in.qc_flags = &qc;
    const auto out = baysor::generate_reports(in, true);
    EXPECT_NE(out.html.find("3 Baysor cells flagged <code>merged_prior</code>"), std::string::npos);
    EXPECT_EQ(out.html.find("Baysor cells merge ≥ 2 prior cells"), std::string::npos);
    // The row equals the flag count: another count changes the row.
    qc.per_flag[baysor::QC_FLAG_MERGED_PRIOR] = 11;
    const auto out2 = baysor::generate_reports(in, true);
    EXPECT_NE(out2.html.find("11 Baysor cells flagged <code>merged_prior</code>"), std::string::npos);
    EXPECT_NE(out2.html.find("<td>QC flags</td><td>3 of 40 cells"), std::string::npos);
}

TEST(Reports, SummaryStatesBothCellCounts) {
    // 42 x 25 cells: a four-digit count, so the thousands separator is checked.
    Synthetic s = make_synthetic(true, 7, 500, 300);
    // Three small cells: the cell-stats table keeps every final cell.
    s.cell_stats(0, 3) = 4;   // n_transcripts
    s.cell_stats(1, 3) = 12;
    s.cell_stats(2, 3) = 29;
    const int n_all = static_cast<int>(s.cell_stats.rows());
    const int n_ge = n_all - 3;
    ASSERT_GT(n_all, 1000);
    const int min_n = 30;
    const auto in = run_inputs(s);
    const auto out = baysor::generate_reports(in, true);
    const std::string all = "1,050", ge = "1,047", frag = "3";
    ASSERT_EQ(std::to_string(n_all), "1050");
    EXPECT_NE(out.html.find(ge + " cells with ≥ " + std::to_string(min_n) + " molecules"),
              std::string::npos);
    EXPECT_NE(out.html.find(all + " rows in <code>segmentation_cell_stats.csv</code>"),
              std::string::npos);
    EXPECT_NE(out.html.find(frag + " smaller fragments with fewer than " + std::to_string(min_n) +
                                    " molecules"),
              std::string::npos);
    EXPECT_NE(out.html.find("The count matrix and the loom hold the same " + all + " cells"),
              std::string::npos);
    // One merged Summary: no repeated cell counts or global rows.
    EXPECT_EQ(occurrences(out.html, all + " rows in <code>segmentation_cell_stats.csv</code>"), 1u);
    for (const char* key : {"Cells", "Molecules", "Genes", "Input", "Command", "Maps"})
        EXPECT_EQ(occurrences(out.html, "<td>" + std::string(key) + "</td>"), 1u);
    EXPECT_NE(out.html.find("Noise (not assigned to cells)"), std::string::npos);
    EXPECT_NE(out.html.find("Noise (molecule confidence model)"), std::string::npos);
}

// Every figure, or set of figures drawn together, is a <div class="fig">
// block whose first child is the standard "How to read" paragraph: at most
// three short sentences in the same pattern (what one mark is, what good looks
// like, what a bad pattern means), then the optional grey note with the facts
// of the figure, then the optional one-line controls hint. No figure container
// of the reports lives outside such a block.
TEST(Reports, EveryFigureHasHowToReadText) {
    const Synthetic s = make_synthetic(true, 7, 400, 300);
    const auto run = baysor::generate_reports(run_inputs(s), true);
    const Synthetic p = make_synthetic();
    baysor::ReportInputs prev;
    prev.data = &p.data;
    prev.ncv_color = &p.ncv;
    prev.edge_lengths = &p.edges;
    prev.noise = &p.noise;
    prev.confidence_nn_id = 5;
    const auto preview = baysor::generate_reports(prev, false);
    EXPECT_EQ(preview.html.find("id=\"tab-qc\""), std::string::npos);

    for (const std::string* h : {&run.html, &preview.html}) {
        std::string body = report_main(*h);
        ASSERT_FALSE(body.empty());
        const auto figs = take_fig_blocks(body);
        ASSERT_GE(figs.size(), 5u);
        const std::string lead = "<p class=\"howto\"><b>How to read:</b> ";
        for (const auto& f : figs) {
            const size_t open_end = f.find('>');
            ASSERT_NE(open_end, std::string::npos);
            EXPECT_NE(f.find("data-fig=\""), open_end) << f.substr(0, 80);
            // The paragraph is the first child and carries the standard lead-in.
            ASSERT_EQ(f.compare(open_end + 1, lead.size(), lead), 0) << f.substr(0, 120);
            const size_t howto_at = open_end + 1, howto_end = f.find("</p>", howto_at);
            ASSERT_NE(howto_end, std::string::npos);
            const std::string text = f.substr(howto_at + lead.size(), howto_end - howto_at - lead.size());
            // 1-3 sentences, at most 70 words in total and about 25 per sentence.
            const auto sentences = sentences_of(text);
            EXPECT_GE(sentences.size(), 1u) << text;
            EXPECT_LE(sentences.size(), 3u) << text;
            EXPECT_LE(words_of(text), 70u) << text;
            for (const auto& sentence : sentences) EXPECT_LE(words_of(sentence), 26u) << sentence;
            // Then the facts, then the controls hint: same order everywhere.
            const size_t note = f.find("<p class=\"note\">");
            const size_t ctl = f.find("<p class=\"controls\">");
            if (note != std::string::npos) {
                EXPECT_LT(howto_at, note);
                EXPECT_EQ(f.find("<p class=\"note\">", note + 1), std::string::npos) << f.substr(0, 80);
            }
            if (ctl != std::string::npos) {
                EXPECT_LT(howto_at, ctl);
                if (note != std::string::npos) EXPECT_LT(note, ctl);
                EXPECT_EQ(f.find("<p class=\"controls\">", ctl + 1), std::string::npos) << f.substr(0, 80);
            }
        }
        // No figure container outside a block: charts, viewers, insets, map
        // chips and thumbnails, map legends, raster images.
        for (const char* needle : {"svg class=\"chart\"", "class=\"viewer", "class=\"layers\"",
                                   "figure class=\"inset\"", "class=\"thumb", "class=\"maplegend\"",
                                   "<img ", "class=\"cbox\""}) {
            EXPECT_EQ(body.find(needle), std::string::npos) << needle;
        }
        // Every control row belongs to a figure block, so its sticky range ends
        // with that figure instead of covering the sections below.
        EXPECT_EQ(occurrences(body, "class=\"ctl\""), 0u);
    }
}

// Each figure has exactly one home in the tabbed page.
TEST(Reports, FiguresAreNotDuplicatedBetweenTabs) {
    const Synthetic s = make_synthetic(true, 7, 400, 300);
    const auto out = baysor::generate_reports(run_inputs(s), true);
    const std::string stats = report_tab(out.html, "tab-stats");
    const std::string ds = report_tab(out.html, "tab-dataset"), qc = report_tab(out.html, "tab-qc");
    EXPECT_EQ(occurrences(out.html, "data-fig=\"ds-noise-model\""), 0u);
    EXPECT_EQ(occurrences(out.html, "data-fig=\"ds-mol-conf-hist\""), 0u);
    EXPECT_EQ(occurrences(out.html, "data-fig=\"qc-conf\""), 1u);
    EXPECT_EQ(occurrences(out.html, "Noise model"), 1u);
    EXPECT_LT(stats.find("id=\"qc-conf\""), stats.find("data-fig=\"qc-conf\""));
    EXPECT_EQ(occurrences(qc, "class=\"viewer"), 1u);
    EXPECT_EQ(occurrences(ds, "class=\"viewer"), 3u);
    EXPECT_EQ(occurrences(stats, "class=\"viewer"), 0u);
    std::string body = report_main(out.html);
    const auto figs = take_fig_blocks(body);
    std::set<std::string> ids;
    for (const auto& f : figs) {
        const size_t a = f.find("data-fig=\"") + 10, b = f.find('"', a);
        EXPECT_TRUE(ids.insert(f.substr(a, b - a)).second);
    }
    // Every PNG payload is embedded once; repeated layers reference it.
    std::set<std::string> images;
    for (const auto& uri : data_uris(out.html)) EXPECT_TRUE(images.insert(uri).second);
    EXPECT_NE(out.html.find("data-image-ref=\""), std::string::npos);

    // Preview keeps its noise-model charts in Statistics too.
    const Synthetic p = make_synthetic();
    baysor::ReportInputs prev;
    prev.data = &p.data;
    prev.ncv_color = &p.ncv;
    prev.edge_lengths = &p.edges;
    prev.noise = &p.noise;
    prev.confidence_nn_id = 5;
    const auto preview = baysor::generate_reports(prev, false);
    EXPECT_EQ(occurrences(preview.html, "data-fig=\"ds-noise-model\""), 1u);
    EXPECT_EQ(occurrences(preview.html, "data-fig=\"ds-mol-conf-hist\""), 1u);
    EXPECT_EQ(preview.html.find("segmentation_report.html"), std::string::npos);
}

TEST(Reports, QcHasNoInsetsButDatasetOverviewKeepsLinkedInsets) {
    const Synthetic s = make_synthetic(true, 7, 400, 300);
    const auto out = baysor::generate_reports(run_inputs(s), true);
    const std::string qc = report_tab(out.html, "tab-qc"), ds = report_tab(out.html, "tab-dataset");
    for (const char* removed : {"qc-gallery", "qc-inset-", "gallery boxes", "Random tissue spot"})
        EXPECT_EQ(out.html.find(removed), std::string::npos) << removed;
    EXPECT_EQ(qc.find("class=\"boxes\""), std::string::npos);
    EXPECT_EQ(qc.find("figure class=\"inset\""), std::string::npos);
    const size_t spots = occurrences(ds, "<a class=\"spot\" href=\"#ds-inset-");
    const size_t insets = occurrences(ds, "<figure class=\"inset\" id=\"ds-inset-");
    ASSERT_GT(insets, 0u);
    EXPECT_EQ(spots, insets);
    EXPECT_LT(ds.find("id=\"ds-overview\""), ds.find("id=\"ds-insets\""));
    EXPECT_LT(ds.find("id=\"ds-insets\""), ds.find("id=\"ds-clusters\""));
}

// The caption's exact count: thousands separators, no 3-digit rounding.
std::string thousands(long long v) {
    std::string s = std::to_string(v);
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) {
        s.insert(static_cast<std::size_t>(i), ",");
    }
    return s;
}

/// The label and detail of the first dataset inset in `ds`.
std::pair<std::string, std::string> first_inset_caption(const std::string& ds) {
    const size_t fig = ds.find("<figure class=\"inset\"");
    if (fig == std::string::npos) return {};
    const size_t cap = ds.find("<span class=\"cap\">", fig);
    if (cap == std::string::npos) return {};
    const size_t from = cap + std::string("<span class=\"cap\">").size();
    const size_t end = ds.find("</span>", from);
    if (end == std::string::npos) return {};
    const std::string text = ds.substr(from, end - from);
    const size_t sep = text.find(" \xc2\xb7 ");
    if (sep == std::string::npos) return {text, {}};
    return {text.substr(0, sep), text.substr(sep + 4)};
}

// A monolith draws every molecule of an inset: the caption counts the molecules
// of its window, not a weighted fraction.
TEST(Reports, MonolithInsetCaptionCountsTheWindow) {
    const Synthetic s = make_synthetic(true, 7, 400, 300);
    // The exact windows (the caption prints them rounded to whole um).
    std::vector<baysor::BBox> windows;
    auto recorder = run_inputs(s);
    recorder.inset_molecule_loader = [&](const std::vector<baysor::BBox>& w,
                                         const std::vector<baysor::BBox>&,
                                         baysor::InsetMolecules&) { windows = w; };
    (void)baysor::generate_reports(recorder, true);
    ASSERT_FALSE(windows.empty());
    const auto out = baysor::generate_reports(run_inputs(s), true);
    const auto [label, detail] = first_inset_caption(report_tab(out.html, "tab-dataset"));
    ASSERT_FALSE(label.empty());
    const baysor::BBox& w = windows.front();
    std::int64_t inside = 0;
    for (int i = 0; i < s.data.n_molecules(); ++i) {
        const double x = s.data.x[static_cast<std::size_t>(i)];
        const double y = s.data.y[static_cast<std::size_t>(i)];
        if (x >= w.xmin && x <= w.xmax && y >= w.ymin && y <= w.ymax) ++inside;
    }
    ASSERT_GT(inside, 0);
    EXPECT_NE(detail.find(thousands(inside) + " molecules"),
              std::string::npos)
        << label << " | " << detail;
}

// A sampled report draws every molecule of its inset windows: the loader's
// rows replace the sample in the insets, and the captions count the complete
// windows (not the sample scaled by the weight).
TEST(Reports, SampledInsetsUseTheCompleteWindowRows) {
    const Synthetic s = make_synthetic(true, 7, 400, 300);
    auto in = run_inputs(s);
    in.molecule_weight = 10.0;
    in.total_molecules = static_cast<std::int64_t>(s.data.n_molecules()) * 10;
    std::vector<baysor::BBox> exact, padded;
    std::size_t rows_returned = 0;
    int calls = 0;
    in.inset_molecule_loader = [&](const std::vector<baysor::BBox>& windows,
                                   const std::vector<baysor::BBox>& drawn,
                                   baysor::InsetMolecules& out) {
        ++calls;
        exact = windows;
        padded = drawn;
        out.windows.resize(windows.size());
        for (std::size_t wi = 0; wi < windows.size(); ++wi) {
            baysor::InsetWindowStats& st = out.windows[wi];
            st.gene_counts.assign(static_cast<std::size_t>(s.data.n_genes()), 0);
            st.cluster_counts.assign(16, 0);
            const baysor::BBox& w = windows[wi];
            for (int i = 0; i < s.data.n_molecules(); ++i) {
                const double x = s.data.x[static_cast<std::size_t>(i)];
                const double y = s.data.y[static_cast<std::size_t>(i)];
                if (x < w.xmin || x > w.xmax || y < w.ymin || y > w.ymax) continue;
                ++st.molecules;
                ++st.drawn;
                const int g = s.data.gene[static_cast<std::size_t>(i)];
                if (g >= 1 && g <= s.data.n_genes()) ++st.gene_counts[static_cast<std::size_t>(g - 1)];
                if (s.assignment[static_cast<std::size_t>(i)] == 0) ++st.noise;
                const int k = s.clusters[static_cast<std::size_t>(i)];
                if (k >= 1 && k <= 16) ++st.cluster_counts[static_cast<std::size_t>(k - 1)];
                out.x.push_back(x);
                out.y.push_back(y);
                out.ncv_rgb.push_back(0x808080);
                out.cluster_rgb.push_back(0x808080);
            }
        }
        rows_returned = out.x.size();
    };
    const auto out = baysor::generate_reports(in, true);
    ASSERT_EQ(calls, 1);
    ASSERT_FALSE(exact.empty());
    ASSERT_EQ(exact.size(), padded.size());
    EXPECT_GT(rows_returned, 0u);
    for (std::size_t i = 0; i < exact.size(); ++i) {
        // The drawing window is the window plus a disc radius.
        EXPECT_LE(padded[i].xmin, exact[i].xmin);
        EXPECT_GE(padded[i].xmax, exact[i].xmax);
        EXPECT_LE(padded[i].ymin, exact[i].ymin);
        EXPECT_GE(padded[i].ymax, exact[i].ymax);
    }
    const std::string ds = report_tab(out.html, "tab-dataset");
    for (const auto& w : exact) {
        std::int64_t inside = 0;
        for (int i = 0; i < s.data.n_molecules(); ++i) {
            const double x = s.data.x[static_cast<std::size_t>(i)];
            const double y = s.data.y[static_cast<std::size_t>(i)];
            if (x >= w.xmin && x <= w.xmax && y >= w.ymin && y <= w.ymax) ++inside;
        }
        ASSERT_GT(inside, 0);
        EXPECT_NE(ds.find(thousands(inside) + " molecules"),
                  std::string::npos)
            << "the caption of a " << inside << "-molecule window is missing";
    }
}

// A window above the per-window cap says how many of its molecules it draws.
TEST(Reports, CappedInsetCaptionSaysHowManyAreDrawn) {
    const Synthetic s = make_synthetic();
    auto in = run_inputs(s);
    in.molecule_weight = 10.0;
    in.total_molecules = static_cast<std::int64_t>(s.data.n_molecules()) * 10;
    bool first = true;
    in.inset_molecule_loader = [&](const std::vector<baysor::BBox>& windows,
                                   const std::vector<baysor::BBox>&, baysor::InsetMolecules& out) {
        out.windows.resize(windows.size());
        for (auto& st : out.windows) {
            st.molecules = 4321;
            st.drawn = first ? 300 : 4321;
            st.noise = 0;
            st.gene_counts.assign(static_cast<std::size_t>(s.data.n_genes()), 0);
            st.cluster_counts.assign(16, 0);
            first = false;
        }
        for (int i = 0; i < 300; ++i) {
            out.x.push_back(s.data.x[static_cast<std::size_t>(i)]);
            out.y.push_back(s.data.y[static_cast<std::size_t>(i)]);
            out.ncv_rgb.push_back(0x808080);
            out.cluster_rgb.push_back(0x808080);
        }
    };
    const auto out = baysor::generate_reports(in, true);
    const std::string ds = report_tab(out.html, "tab-dataset");
    EXPECT_NE(ds.find("300 of " + thousands(4321) + " molecules drawn"), std::string::npos) << ds.substr(0, 200);
    EXPECT_NE(ds.find(thousands(4321) + " molecules"), std::string::npos);
}

// Report text links the documentation instead of printing a raw URL.
TEST(Reports, DocumentationLinksAreHyperlinksNotRawUrls) {
    const Synthetic s = make_synthetic(true, 7, 400, 300);
    auto in = run_inputs(s);
    baysor::BmmStabilityStats stab;
    stab.history_window = 50;
    stab.change_iters = 48;
    stab.change_frac = 0.12;
    stab.drift_iters = 30;
    stab.n_cells_end = 250;
    stab.cell_drift = 0.084;
    in.stability = &stab;
    const auto out = baysor::generate_reports(in, true);
    const std::string qc = out.html;
    EXPECT_NE(qc.find("<a href=\"https://kharchenkolab.github.io/Baysor/latest/run/#choosing-iters\" "
                      "target=\"_blank\" rel=\"noopener\">choosing the number of iterations</a>"),
              std::string::npos);
    EXPECT_EQ(qc.find("(see https://"), std::string::npos);
    for (const std::string* h : {&out.html}) {
        EXPECT_EQ(bare_urls(*h).size(), 0u) << bare_urls(*h).front();
    }
}

// A section deep link must not let the browser scroll before the first paint
// (the page then stays blank on big reports). The fragment is taken out of the
// URL before any section id exists and the target is scrolled in afterwards.
TEST(Reports, DeepLinksScrollAfterTheFirstPaint) {
    const Synthetic s = make_synthetic();
    const auto out = baysor::generate_reports(run_inputs(s), true);
    for (const std::string* h : {&out.html}) {
        const size_t boot = h->find("window.__baysorDeepLink");
        ASSERT_NE(boot, std::string::npos);
        // Before the first section id: the parser has not seen the target yet.
        const size_t first_id = h->find(" id=\"");
        EXPECT_LT(boot, first_id);
        EXPECT_LT(boot, h->find("<header"));
        // The scroll happens after load, keeps the sticky header in mind and
        // puts the hash back into the address.
        EXPECT_NE(h->find("scroll-margin-top:calc(var(--header-height,120px) + 12px)"), std::string::npos);
        EXPECT_NE(h->find("if(panel) selectTab(panel.id,false)"), std::string::npos);
        EXPECT_NE(h->find("if(d.open) relayout()"), std::string::npos);
        EXPECT_NE(h->find("addEventListener('load'"), std::string::npos);
        // Late enough that a snapshot taken right after load shows the page.
        EXPECT_NE(h->find("},600); });"), std::string::npos) << *h;
        EXPECT_NE(h->find("history.replaceState(null,'',location.pathname+location.search+'#'"), std::string::npos);
        EXPECT_NE(h->find("function settle("), std::string::npos);
    }
}

TEST(Reports, IdenticalForAnyThreadCount) {
    const Synthetic s = make_synthetic(false, 13);
    auto in = run_inputs(s);
    std::string one, four;
    {
        baysor_test::PoolSizeGuard g(1);
        const auto o = baysor::generate_reports(in, true);
        one = o.html;
    }
    {
        baysor_test::PoolSizeGuard g(4);
        const auto o = baysor::generate_reports(in, true);
        four = o.html;
    }
    EXPECT_EQ(one, four);
}

TEST(Reports, StainLayersAndCoverageWarning) {
    TempDir tmp("report_stain");
    const Synthetic s = make_synthetic();
    TiffSpec ts;
    ts.width = 100; ts.height = 75; ts.pages = 2;
    write_tiff(tmp.file("dapi.tif"), ts, [](int p, int x, int y, int) { return ((x / 6 + y / 6) % 2) ? 180 + p : 20; });
    auto in = run_inputs(s);
    // 2 um pixels: the image covers the whole 200 x 150 um field.
    // "dapi membrane" exercises a name with a space: the name is only the label,
    // the layer key is the stain's position (data-all marks a composite member).
    in.stains = {{"dapi membrane", tmp.file("dapi.tif"), 2.0, 0.0, 0.0}, {"half", tmp.file("dapi.tif"), 1.0, 0.0, 0.0}};
    const auto out = baysor::generate_reports(in, true);
    for (const std::string* h : {&out.html}) {
        EXPECT_NE(h->find("img class=\"stain s0\" data-g=\"bg\" data-k=\"s0\" data-all=\"1\""), std::string::npos);
        EXPECT_NE(h->find("img class=\"stain s1\" data-g=\"bg\" data-k=\"s1\" data-all=\"1\""), std::string::npos);
        EXPECT_NE(h->find("data-g=\"bg\" value=\"s0\""), std::string::npos);
        EXPECT_EQ(h->find("data-k=\"dapi membrane\""), std::string::npos);
        EXPECT_NE(h->find("data:image/jpeg;base64,"), std::string::npos);
        EXPECT_NE(h->find("value=\"all\""), std::string::npos);
        EXPECT_FALSE(loads_from_network(*h));
    }
    // The second registration covers only a quarter of the data.
    EXPECT_NE(out.html.find("Stain <b>half</b> covers only"), std::string::npos);
    EXPECT_EQ(out.html.find("Stain <b>dapi membrane</b> covers only"), std::string::npos);
    EXPECT_GE(out.stain_seconds, 0.0);

    in.stains = {{"bad", tmp.file("missing.tif"), 1.0, 0.0, 0.0}};
    EXPECT_THROW(baysor::generate_reports(in, true), std::runtime_error);
    baysor::ReportInputs none;
    EXPECT_THROW(baysor::generate_reports(none, false), std::invalid_argument);
}

TEST(Reports, TextsFollowTheFiguresTheyDescribe) {
    // Five report texts (HTML-11): one period, no Markdown, the overview note
    // follows the first layer, the outline sentence only with outlines, the 3D
    // clause only for 3D, and "1 cell" in the singular.
    const Synthetic s = make_synthetic(false);
    {
        const auto run = baysor::generate_reports(run_inputs(s), true);
        // A 2D run has outlines, no 3D clause and no double period.
        EXPECT_NE(run.html.find("Lines are the Baysor cell outlines"), std::string::npos);
        EXPECT_EQ(run.html.find("as in a 2D run"), std::string::npos);
        EXPECT_EQ(run.html.find("a 2D run.."), std::string::npos);
        EXPECT_EQ(run.html.find("..</p>"), std::string::npos);
        // NCV colours are the first layer here, so the overview describes them.
        EXPECT_NE(run.html.find("coloured by the gene composition"), std::string::npos);
        EXPECT_NE(run.html.find("NCV colour = the gene composition"), std::string::npos);
    }
    {
        // One cell above min_molecules_per_cell: the row is singular.
        Synthetic one = make_synthetic();
        for (int i = 0; i < one.cell_stats.rows(); ++i) one.cell_stats(i, 3) = i == 0 ? 40 : 5;
        const auto out = baysor::generate_reports(run_inputs(one), true);
        EXPECT_NE(out.html.find("1 cell with ≥ 30 molecules"), std::string::npos);
        EXPECT_EQ(out.html.find("1 cells"), std::string::npos);
    }
    {
        // Without NCV colours the first layer is the clusters: no NCV sentence.
        const Synthetic c = make_synthetic();
        auto in = run_inputs(c);
        in.ncv_color = nullptr;
        const auto out = baysor::generate_reports(in, true);
        EXPECT_EQ(out.html.find("coloured by the gene composition"), std::string::npos);
        EXPECT_EQ(out.html.find("NCV colour = "), std::string::npos);
        EXPECT_NE(out.html.find("coloured by its molecule cluster"), std::string::npos);
        EXPECT_NE(out.html.find("Cluster colour = the molecule cluster"), std::string::npos);
    }
    {
        // No colours and no clusters at all: the density layer is the first.
        const Synthetic c = make_synthetic();
        auto in = run_inputs(c);
        in.ncv_color = nullptr;
        in.molecule_clusters = nullptr;
        const auto out = baysor::generate_reports(in, true);
        EXPECT_EQ(out.html.find("NCV colour = "), std::string::npos);
        EXPECT_NE(out.html.find("the first layer is the smoothed molecule density"), std::string::npos);
        EXPECT_NE(out.html.find("The density layer is a Gaussian-kernel estimate"), std::string::npos);
    }
    {
        // A preview has no cell outlines, so it must not promise them.
        const Synthetic p = make_synthetic(false);
        baysor::ReportInputs in;
        in.data = &p.data;
        in.ncv_color = &p.ncv;
        in.edge_lengths = &p.edges;
        in.noise = &p.noise;
        in.confidence_nn_id = 5;
        const auto out = baysor::generate_reports(in, false);
        EXPECT_EQ(out.html.find("Lines are the Baysor cell outlines"), std::string::npos);
        EXPECT_EQ(out.html.find("as in a 2D run"), std::string::npos);
        EXPECT_EQ(out.html.find("..</p>"), std::string::npos);
    }
    {
        // 3D: the outline sentence says how they are computed.
        const Synthetic c = make_synthetic(true, 7, 400, 300);
        const auto out = baysor::generate_reports(run_inputs(c), true);
        EXPECT_NE(out.html.find("as in a 2D run"), std::string::npos);
        EXPECT_EQ(out.html.find("a 2D run.."), std::string::npos);
    }
    {
        // The sampled-report note uses <i>, not Markdown, and ends once.
        const Synthetic c = make_synthetic();
        auto in = run_inputs(c);
        in.molecule_weight = 10.0;
        in.total_molecules = static_cast<std::int64_t>(c.data.n_molecules()) * 10;
        in.inset_molecule_loader = [&](const std::vector<baysor::BBox>& windows, const std::vector<baysor::BBox>&,
                                       baysor::InsetMolecules& out) {
            out.windows.resize(windows.size());
            for (auto& st : out.windows) {
                st.gene_counts.assign(static_cast<std::size_t>(c.data.n_genes()), 0);
                st.cluster_counts.assign(16, 0);
            }
        };
        const auto out = baysor::generate_reports(in, true);
        EXPECT_NE(out.html.find("<i>Split run</i>"), std::string::npos);
        EXPECT_EQ(out.html.find("*Split"), std::string::npos);
        EXPECT_EQ(out.html.find("how many it shows..</p>"), std::string::npos);
        EXPECT_NE(out.html.find("how many it shows.</p>"), std::string::npos);
    }
}

TEST(Reports, EmptyMoleculeDataThrows) {
    // Zero molecules leave the map channels unset; the report must say so
    // instead of indexing the maps at -1.
    baysor::MoleculeData empty;
    empty.gene_names = {"G1"};
    baysor::ReportInputs in;
    in.data = &empty;
    EXPECT_THROW(baysor::generate_reports(in, false), std::invalid_argument);
    EXPECT_THROW(baysor::generate_reports(in, true), std::invalid_argument);
    baysor::ReportInputs none;
    EXPECT_THROW(baysor::generate_reports(none, false), std::invalid_argument);
}

// A run whose every cell is below min_molecules_per_cell: no cell statistics
// to plot, and the Summary and the distributions must still render.
TEST(Reports, RunWithoutCellsAboveTheMinimum) {
    Synthetic s = make_synthetic();
    for (int i = 0; i < s.cell_stats.rows(); ++i) s.cell_stats(i, 3) = 5;  // below min_molecules_per_cell
    const auto out = baysor::generate_reports(run_inputs(s), true);
    ASSERT_FALSE(out.html.empty());
    EXPECT_NE(out.html.find("0 cells with ≥ 30 molecules"), std::string::npos);
    const std::string all = std::to_string(s.cell_stats.rows());
    EXPECT_NE(out.html.find(all + " rows in <code>segmentation_cell_stats.csv</code>"), std::string::npos);
    EXPECT_NE(out.html.find("id=\"tab-stats\""), std::string::npos);
    EXPECT_NE(out.html.find("Molecules per cell"), std::string::npos);  // the chart card, though empty of cells
    EXPECT_FALSE(loads_from_network(out.html));
}

TEST(Reports, StainKeysIgnoreReservedAndDuplicateNames) {
    // `--image` accepts any stain name, including the fixed radio values `none`
    // and `all`, and two stains may share one name. The layers and their radio
    // buttons are keyed by position ("s0", "s1", ...), the names stay labels.
    TempDir tmp("report_stain_names");
    const Synthetic s = make_synthetic();
    TiffSpec ts;
    ts.width = 100; ts.height = 75;
    write_tiff(tmp.file("dapi.tif"), ts, [](int, int x, int y, int) { return ((x / 6 + y / 6) % 2) ? 180 : 20; });
    auto in = run_inputs(s);
    in.stains = {{"all", tmp.file("dapi.tif"), 2.0, 0.0, 0.0},
                 {"none", tmp.file("dapi.tif"), 2.0, 0.0, 0.0},
                 {"none", tmp.file("dapi.tif"), 2.0, 0.0, 0.0}};
    const auto out = baysor::generate_reports(in, true);
    const std::string& h = out.html;
    for (const char* key : {"s0", "s1", "s2"}) {
        EXPECT_NE(h.find(std::string("data-g=\"bg\" data-k=\"") + key + "\" data-all=\"1\""), std::string::npos) << key;
        // One radio button per stain in each of the two control bars.
        EXPECT_EQ(occurrences(h, std::string("data-g=\"bg\" value=\"") + key + "\""), 2u) << key;
    }
    // The fixed values stay unique, so each selects only its own layer: `none`
    // (no stain) and the composite `all`.
    EXPECT_EQ(occurrences(h, "data-g=\"bg\" value=\"none\""), 2u);
    EXPECT_EQ(occurrences(h, "data-g=\"bg\" value=\"all\""), 2u);
    // The names stay the labels of the buttons.
    EXPECT_NE(h.find("data-g=\"bg\" value=\"s0\"> all</label>"), std::string::npos);
    EXPECT_NE(h.find("data-g=\"bg\" value=\"s1\"> none</label>"), std::string::npos);
    EXPECT_NE(h.find("data-g=\"bg\" value=\"s2\"> none</label>"), std::string::npos);
}

TEST(Reports, SizeIsBoundedByPixelBudgets) {
    // A sparse field 20 mm wide: the overview must respect its pixel budget.
    baysor::MoleculeData d;
    d.gene_names = {"A", "B"};
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> ux(0, 20000), uy(0, 5000);
    for (int i = 0; i < 20000; ++i) {
        d.x.push_back(ux(rng));
        d.y.push_back(uy(rng));
        d.gene.push_back(1 + i % 2);
        d.confidence.push_back(0.9);
    }
    baysor::ReportInputs in;
    in.data = &d;
    in.settings.inset_px = 96;
    in.settings.overview_max_mpx = 1.0;
    const auto out = baysor::generate_reports(in, false);
    EXPECT_FALSE(loads_from_network(out.html));
    // Without NCV colours the overview still has density and confidence layers.
    EXPECT_NE(out.html.find("data-k=\"density\""), std::string::npos);
    size_t px = 0;
    for (const auto& uri : data_uris(out.html)) {
        const Png p = decode_uri(uri);
        px += static_cast<size_t>(p.width) * p.height;
    }
    // Overview layers (<= 1 Mpx each) + insets + small maps.
    EXPECT_LT(px, 6'000'000u);
    EXPECT_LT(out.html.size(), 8'000'000u);
}

// ===========================================================================
// Kernel maps
// ===========================================================================

TEST(KernelMaps, BlurKeepsMassAndMatchesGaussianVariance) {
    const int W = 201, H = 151;
    for (double sigma : {1.5, 6.0, 17.0}) {
        std::vector<float> img(static_cast<size_t>(W) * H, 0.0f);
        img[75 * W + 100] = 1.0f;
        baysor::gaussian_blur(img, W, H, sigma);
        double sum = 0, mx = 0, vx = 0, vy = 0;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const double v = img[static_cast<size_t>(y) * W + x];
                sum += v; mx += v * x; vx += v * (x - 100) * (x - 100); vy += v * (y - 75) * (y - 75);
            }
        EXPECT_NEAR(sum, 1.0, 1e-4) << sigma;
        EXPECT_NEAR(mx / sum, 100.0, 1e-3) << sigma;
        EXPECT_NEAR(std::sqrt(vx / sum), sigma, 0.08 * sigma + 0.15) << sigma;
        EXPECT_NEAR(std::sqrt(vy / sum), sigma, 0.08 * sigma + 0.15) << sigma;
    }
    std::vector<float> same = {1, 2, 3, 4};
    baysor::gaussian_blur(same, 2, 2, 0.0);
    EXPECT_EQ(same, (std::vector<float>{1, 2, 3, 4}));
}

TEST(KernelMaps, UniformPointsGiveDensityNeffAndRatio) {
    // Points every 0.5 um on [0, 100]^2: density 4 per um^2.
    std::vector<double> x, y;
    std::vector<float> half, quarter;
    std::vector<uint8_t> every_other;
    for (int j = 0; j < 200; ++j)
        for (int i = 0; i < 200; ++i) {
            x.push_back(0.25 + 0.5 * i);
            y.push_back(0.25 + 0.5 * j);
            half.push_back((i + j) % 2 ? 1.0f : 0.0f);
            quarter.push_back(0.25f);
            every_other.push_back(i % 2);
        }
    const baysor::RasterWindow win{0.0, 0.0, 1.0, 100, 100};
    const double h = 3.0;
    const auto e = baysor::kernel_estimate(win, x, y, &half, nullptr, h, true);
    const size_t c = 50 * 100 + 50;
    EXPECT_NEAR(e.density[c], 4.0, 0.2);
    EXPECT_NEAR(e.n_eff[c], 4.0 * M_PI * h * h * 4.0, 0.1 * 4.0 * M_PI * h * h * 4.0);
    EXPECT_NEAR(e.value[c], 0.5, 0.02);
    const auto q = baysor::kernel_estimate(win, x, y, &quarter, &every_other, h, false);
    EXPECT_NEAR(q.value[c], 0.25, 1e-4);
    EXPECT_NEAR(q.density[c], 2.0, 0.1);
    EXPECT_TRUE(q.n_eff.empty());
    // Near the raster edge the kernel loses mass: density drops, the ratio stays.
    EXPECT_LT(e.density[50 * 100], 3.0f);
    EXPECT_NEAR(e.value[50 * 100], 0.5, 0.05);
    // No points: density 0, value NaN.
    const auto none = baysor::kernel_estimate(win, {}, {}, &quarter, nullptr, h, true);
    EXPECT_EQ(none.density[c], 0.0f);
    EXPECT_TRUE(std::isnan(none.value[c]));
    EXPECT_EQ(none.n_eff[c], 0.0f);
}

TEST(KernelMaps, IdenticalForAnyThreadCount) {
    std::mt19937 rng(9);
    std::uniform_real_distribution<double> u(0, 300);
    std::vector<double> x(20000), y(20000);
    std::vector<float> w(20000);
    for (size_t i = 0; i < x.size(); ++i) { x[i] = u(rng); y[i] = u(rng); w[i] = static_cast<float>(i % 3); }
    const baysor::RasterWindow win{-10.0, -10.0, 1.3, 247, 251};
    baysor::KernelEstimate one, four;
    {
        baysor_test::PoolSizeGuard g(1);
        one = baysor::kernel_estimate(win, x, y, &w, nullptr, 4.0, true);
    }
    {
        baysor_test::PoolSizeGuard g(4);
        four = baysor::kernel_estimate(win, x, y, &w, nullptr, 4.0, true);
    }
    EXPECT_EQ(one.density, four.density);
    EXPECT_EQ(one.n_eff, four.n_eff);
    EXPECT_EQ(0, std::memcmp(one.value.data(), four.value.data(), one.value.size() * sizeof(float)));
}

TEST(KernelMaps, MapIndexImagesPalettesAndThumbnails) {
    const std::vector<float> v = {0.0f, 0.5f, 1.0f, 2.0f, NAN, 0.3f};
    const std::vector<uint8_t> st = {baysor::kMapOk, baysor::kMapOk, baysor::kMapOk, baysor::kMapOk,
                                     baysor::kMapOk, baysor::kMapLow};
    const auto img = baysor::map_index_image(v, st, 3, 2, 0.0, 1.0);
    EXPECT_EQ(img.pixels, (std::vector<uint8_t>{0, 127, 253, 253, baysor::kMapOutside, baysor::kMapLowSupport}));
    const auto vp = baysor::value_palette(false), rp = baysor::value_palette(true);
    ASSERT_EQ(vp.rgb.size(), 256u);
    EXPECT_EQ(baysor::to_hex(vp.rgb[0]), baysor::to_hex(rp.rgb[253]));
    EXPECT_EQ(vp.alpha[255], 0);
    EXPECT_EQ(vp.alpha[254], 255);
    const auto cp = baysor::categorical_palette(3);
    EXPECT_EQ(baysor::to_hex(cp.rgb[2]), baysor::to_hex(baysor::categorical_color(2)));

    // 4 x 2 -> 2 x 1 thumbnails.
    baysor::Image8 m(8, 2, 1);
    m.pixels = {10, 20, 5, 5, 30, 40, 255, 255,
                10, 20, 5, 7, 30, 40, 255, 254};
    const auto mean = baysor::downscale_index_image(m, 2, false);
    ASSERT_EQ(mean.width, 4);
    EXPECT_EQ(mean.pixels[0], 15);   // mean of 10, 20, 10, 20
    EXPECT_EQ(mean.pixels[1], 6);    // 5, 5, 5, 7
    EXPECT_EQ(mean.pixels[3], baysor::kMapOutside);  // 3 of 4 outside
    const auto cat = baysor::downscale_index_image(m, 2, true);
    EXPECT_EQ(cat.pixels[1], 5);
    EXPECT_EQ(baysor::downscale_index_image(m, 1, false).pixels, m.pixels);
    const auto crop = baysor::crop_image(m, 2, 1, 3, 1);
    EXPECT_EQ(crop.pixels, (std::vector<uint8_t>{5, 7, 30}));
}

TEST(KernelMaps, IndexedPngRoundTrip) {
    baysor::Image8 idx(37, 21, 1);
    for (size_t i = 0; i < idx.pixels.size(); ++i) idx.pixels[i] = static_cast<uint8_t>((i * 7) % 256);
    const auto pal = baysor::value_palette(true);
    const Png p = decode_png(baysor::encode_png_indexed(idx, pal.rgb, pal.alpha));
    EXPECT_TRUE(p.indexed);
    EXPECT_EQ(p.px, idx.pixels);
    EXPECT_EQ(p.plte.size(), 3u * 256u);
    EXPECT_EQ(p.trns.size(), 256u);
    EXPECT_EQ(p.plte[3 * 10], pal.rgb[10].r);
    EXPECT_THROW(baysor::encode_png_indexed(baysor::Image8(2, 2, 3), pal.rgb), std::invalid_argument);
    EXPECT_THROW(baysor::encode_png_indexed(idx, {}), std::invalid_argument);
    EXPECT_EQ(baysor::png_indexed_data_uri(baysor::Image8{}, pal.rgb), "");
}

TEST(Reports, MobileFriendlyAndLazyMarkup) {
    const Synthetic s = make_synthetic(true, 7, 400, 300);
    const auto out = baysor::generate_reports(run_inputs(s), true);
    for (const std::string* h : {&out.html}) {
        EXPECT_NE(h->find("name=\"viewport\" content=\"width=device-width"), std::string::npos);
        EXPECT_NE(h->find("@media (max-width:700px)"), std::string::npos);
        EXPECT_NE(h->find("@media (pointer:coarse)"), std::string::npos);
        EXPECT_NE(h->find("pointercancel"), std::string::npos);  // touch gestures
        EXPECT_NE(h->find("loading=\"lazy\""), std::string::npos);
        // Big viewer layers are never decoded eagerly: they carry data-src only.
        size_t big = 0, eager = 0;
        for (size_t pos = h->find("big\""); pos != std::string::npos; pos = h->find("big\"", pos + 1)) {
            ++big;
            const size_t end = h->find('>', pos);
            if (h->substr(pos, end - pos).find(" src=\"") != std::string::npos) ++eager;
        }
        EXPECT_GT(big, 0u);
        EXPECT_EQ(eager, 0u);
    }
    // The QC raster resolves h/2: pixel = 2 um for scale 4.
    EXPECT_NE(out.html.find("2.00 µm/px"), std::string::npos);
}

// ===========================================================================
// Outlines of 3D runs
// ===========================================================================

// 3D runs draw their cell outlines as a 2D run would: the polygons of the
// molecules projected onto x/y, estimated with the same assignment. The
// per-layer outlines joined over z (the stored 3D polygon stack) must not
// reach the reports.

namespace {

using baysor::MoleculeData;

// Two cells, 3 z layers each, plus noise; deterministic, no duplicate x/y.
struct Data3d {
    MoleculeData data;
    std::vector<int> assignment;
};

Data3d make_data(bool with_z) {
    Data3d d;
    d.data.gene_names = {"G1", "G2"};
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> jitter(-1.2, 1.2);
    for (int c = 0; c < 2; ++c) {
        const double cx = 20.0 + 30.0 * c, cy = 20.0;
        for (int layer = 0; layer < 3; ++layer) {
            for (int k = 0; k < 30; ++k) {
                d.data.x.push_back(cx + jitter(rng));
                d.data.y.push_back(cy + jitter(rng));
                if (with_z) d.data.z.push_back(2.0 + 4.0 * layer);
                d.data.gene.push_back(1 + (k % 2));
                d.data.confidence.push_back(0.9);
                d.assignment.push_back(c + 1);
            }
        }
    }
    return d;
}

// The inputs of a report of `d`, with the inset settings of these tests.
baysor::ReportInputs report_inputs(const Data3d& d, const baysor::PolygonCollection* stored = nullptr) {
    baysor::ReportInputs in;
    in.data = &d.data;
    in.assignment = &d.assignment;
    in.polygons = stored;
    in.settings.inset_px = 96;
    in.settings.inset_target_molecules = 100;
    return in;
}

// A polygon set far outside the data (x/y ~ 1000) for both cells.
baysor::PolygonCollection far_polygons() {
    Eigen::MatrixXd far(2, 4);
    far << 1000, 1010, 1010, 1000,
           1000, 1000, 1010, 1010;
    return {{"cell_1", far}, {"cell_2", far}};
}

void expect_same_polygons(const baysor::PolygonCollection& a, const baysor::PolygonCollection& b) {
    ASSERT_EQ(a.size(), b.size());
    for (const auto& [name, poly] : a) {
        const auto it = b.find(name);
        ASSERT_NE(it, b.end()) << name;
        ASSERT_EQ(poly.rows(), it->second.rows()) << name;
        ASSERT_EQ(poly.cols(), it->second.cols()) << name;
        EXPECT_EQ((poly - it->second).cwiseAbs().maxCoeff(), 0.0) << name;
    }
}

} // namespace

TEST(ReportOutlines3d, ProjectedPolygonsEqualThe2dEstimate) {
    const Data3d d = make_data(/*with_z=*/true);
    const Eigen::MatrixXd xy = d.data.position_matrix().topRows(2);

    const auto report = baysor::projected_polygons_2d(d.data.x, d.data.y, d.assignment);
    const auto two_d = baysor::boundary_polygons(xy, d.assignment, nullptr, 0.01, baysor::PolygonStyle::Smooth);
    ASSERT_EQ(report.size(), 2u);
    expect_same_polygons(report, two_d);

    // Passing the 3D positions to the boundary estimate changes nothing:
    // exactly what a 2D run on the projected molecules produces.
    const auto three_d = baysor::boundary_polygons(d.data.position_matrix(), d.assignment, nullptr, 0.01, baysor::PolygonStyle::Smooth);
    expect_same_polygons(report, three_d);
}

TEST(ReportOutlines3d, InvalidInputsGiveNoPolygons) {
    const std::vector<double> x = {0.0, 1.0, 2.0, 3.0};
    const std::vector<double> y = {0.0, 1.0, 2.0, 3.0};
    const std::vector<int> labels = {1, 1, 1, 1};
    EXPECT_TRUE(baysor::projected_polygons_2d({}, {}, {}).empty());
    EXPECT_TRUE(baysor::projected_polygons_2d(x, {0.0, 1.0}, labels).empty());
    EXPECT_TRUE(baysor::projected_polygons_2d(x, y, {1, 1}).empty());
}

// The reports recompute the outlines of 3D runs. Pass a "joined over z"
// polygon set far outside the data: it must not be drawn.
TEST(ReportOutlines3d, ReportIgnoresStoredPolygonsFor3dData) {
    Data3d d = make_data(/*with_z=*/true);
    const auto stored = far_polygons();
    const auto out = baysor::generate_reports(report_inputs(d, &stored), /*with_segmentation_report=*/false);

    // The recomputed outlines lie in the data, so the insets carry a path.
    EXPECT_NE(out.html.find("svg class=\"poly\""), std::string::npos);
}

// The 3D report draws the same outlines as a 2D report of the same projected
// molecules with the same assignment.
TEST(ReportOutlines3d, ReportOutlinesMatchA2dReport) {
    const Data3d d3 = make_data(/*with_z=*/true);
    Data3d d2 = make_data(/*with_z=*/false);
    const auto projected = baysor::projected_polygons_2d(d2.data.x, d2.data.y, d2.assignment);

    const auto three = baysor::generate_reports(report_inputs(d3), false);
    const auto two = baysor::generate_reports(report_inputs(d2, &projected), false);

    auto svg_paths = [](const std::string& html) {
        std::vector<std::string> paths;
        const std::string tag = "<svg class=\"poly\"";
        for (size_t p = html.find(tag); p != std::string::npos; p = html.find(tag, p + 1)) {
            const size_t d = html.find(" d=\"", p);
            if (d == std::string::npos) continue;
            const size_t begin = d + 4, end = html.find('"', begin);
            if (end == std::string::npos) continue;
            paths.push_back(html.substr(begin, end - begin));
        }
        return paths;
    };
    const auto p3 = svg_paths(three.html);
    const auto p2 = svg_paths(two.html);
    ASSERT_FALSE(p3.empty());
    ASSERT_EQ(p3.size(), p2.size());
    EXPECT_EQ(p3, p2);
}

// Outlines do not depend on the polygon files: a 3D report still draws them
// when the run wrote none (e.g. a failed polygon stage).
TEST(ReportOutlines3d, ReportComputesOutlinesWithoutStoredPolygons) {
    Data3d d = make_data(/*with_z=*/true);
    const auto out = baysor::generate_reports(report_inputs(d), /*with_segmentation_report=*/false);
    EXPECT_NE(out.html.find("svg class=\"poly\""), std::string::npos);
}

// 2D data keeps using the polygons the run already wrote.
TEST(ReportOutlines3d, ReportKeepsStoredPolygonsFor2dData) {
    Data3d d = make_data(/*with_z=*/false);
    const auto stored = far_polygons();
    const auto out = baysor::generate_reports(report_inputs(d, &stored), /*with_segmentation_report=*/false);
    EXPECT_EQ(out.html.find("svg class=\"poly\""), std::string::npos);
}
