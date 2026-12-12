#include "baysor/reporting/kernel_maps.h"

#include "baysor/utils/thread_pool.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace baysor {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Box widths of an n-pass box cascade approximating a Gaussian (Kovesi,
// "Fast almost-Gaussian filtering", 2010).
std::array<int, 3> box_widths(double sigma) {
    const int n = 3;
    const double w_ideal = std::sqrt(12.0 * sigma * sigma / n + 1.0);
    int wl = static_cast<int>(std::floor(w_ideal));
    if (wl % 2 == 0) --wl;
    wl = std::max(wl, 1);
    const int wu = wl + 2;
    const double m_ideal = (12.0 * sigma * sigma - n * wl * wl - 4.0 * n * wl - 3.0 * n) / (-4.0 * wl - 4.0);
    const int m = static_cast<int>(std::lround(m_ideal));
    std::array<int, 3> w{};
    for (int i = 0; i < n; ++i) w[i] = i < m ? wl : wu;
    return w;
}

// One box pass of width w (odd) along a line, zero outside.
void box_line(const float* src, float* dst, int n, int w) {
    const int r = w / 2;
    double acc = 0.0;
    for (int i = 0; i < std::min(r, n); ++i) acc += src[i];
    const double inv = 1.0 / w;
    for (int i = 0; i < n; ++i) {
        const int add = i + r, sub = i - r - 1;
        if (add < n) acc += src[add];
        if (sub >= 0) acc -= src[sub];
        dst[i] = static_cast<float>(acc * inv);
    }
}

} // namespace

void gaussian_blur(std::vector<float>& img, int width, int height, double sigma_px) {
    if (!(sigma_px > 0.0) || width <= 0 || height <= 0) return;
    const auto widths = box_widths(sigma_px);
    // Rows.
    parallel_for(0, height, 16, [&](std::int64_t y) {
        std::vector<float> a(img.begin() + y * width, img.begin() + (y + 1) * width), b(width);
        for (int w : widths) {
            if (w <= 1) continue;
            box_line(a.data(), b.data(), width, w);
            a.swap(b);
        }
        std::copy(a.begin(), a.end(), img.begin() + y * width);
    });
    // Columns, in blocks of adjacent columns for cache locality.
    const int block = 16;
    parallel_for(0, (width + block - 1) / block, 1, [&](std::int64_t bi) {
        const int x0 = static_cast<int>(bi) * block, x1 = std::min(width, x0 + block);
        std::vector<float> a(height), b(height);
        for (int x = x0; x < x1; ++x) {
            for (int y = 0; y < height; ++y) a[y] = img[static_cast<size_t>(y) * width + x];
            for (int w : widths) {
                if (w <= 1) continue;
                box_line(a.data(), b.data(), height, w);
                a.swap(b);
            }
            for (int y = 0; y < height; ++y) img[static_cast<size_t>(y) * width + x] = a[y];
        }
    });
}

namespace {

// Splat core: calls add(i, put) for every point to draw, where put(raster, w)
// adds w bilinearly to a raster.
template <class Add>
void splat_core(const RasterWindow& win, const std::vector<double>& x, const std::vector<double>& y,
                const std::vector<uint8_t>* include, std::vector<float>* total, Add&& add) {
    const int W = win.width, H = win.height;
    const size_t n = x.size();
    for (size_t i = 0; i < n; ++i) {
        if (include && !(*include)[i]) continue;
        const double fx = (x[i] - win.x0) / win.um_per_px - 0.5;
        const double fy = (y[i] - win.y0) / win.um_per_px - 0.5;
        if (!(fx > -1.0 && fy > -1.0 && fx < W && fy < H)) continue;
        const int ix = static_cast<int>(std::floor(fx)), iy = static_cast<int>(std::floor(fy));
        const float tx = static_cast<float>(fx - ix), ty = static_cast<float>(fy - iy);
        const float w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
        auto put = [&](std::vector<float>& r, float wt) {
            auto add1 = [&](int xx, int yy, float f) {
                if (xx >= 0 && yy >= 0 && xx < W && yy < H) r[static_cast<size_t>(yy) * W + xx] += wt * f;
            };
            add1(ix, iy, w00);
            add1(ix + 1, iy, w10);
            add1(ix, iy + 1, w01);
            add1(ix + 1, iy + 1, w11);
        };
        if (total) put(*total, 1.0f);
        add(i, put);
    }
}

} // namespace

void splat_rasters(const RasterWindow& win, const std::vector<double>& x, const std::vector<double>& y,
                   const std::vector<const std::vector<float>*>& weights, const std::vector<int>* labels,
                   int n_labels, bool count, const std::vector<uint8_t>* include, SplatCounts& out) {
    const size_t n_px = static_cast<size_t>(win.width) * win.height;
    const size_t n_weight_channels = weights.size();
    out.total.assign(count ? n_px : 0, 0.0f);
    out.channels.assign(n_weight_channels + (labels ? static_cast<size_t>(n_labels) : 0),
                        std::vector<float>(n_px, 0.0f));
    splat_core(win, x, y, include, count ? &out.total : nullptr, [&](size_t i, auto&& put) {
        for (size_t c = 0; c < n_weight_channels; ++c) {
            const float wt = (*weights[c])[i];
            if (std::isfinite(wt)) put(out.channels[c], wt);
        }
        if (labels) {
            const int c = (*labels)[i];
            if (c >= 0 && c < n_labels) put(out.channels[n_weight_channels + static_cast<size_t>(c)], 1.0f);
        }
    });
}

BlurredCounts blur_splats(const RasterWindow& win, SplatCounts counts, double h_um, bool with_n_eff) {
    BlurredCounts b;
    const size_t n_px = static_cast<size_t>(win.width) * win.height;
    const double p = win.um_per_px, sigma = h_um / p;
    const bool has_total = !counts.total.empty();
    if (with_n_eff && has_total) {
        std::vector<float> s2 = counts.total;
        gaussian_blur(s2, win.width, win.height, sigma / std::sqrt(2.0));
        gaussian_blur(counts.total, win.width, win.height, sigma);
        b.n_eff.resize(n_px);
        const double c = 4.0 * kPi * h_um * h_um / (p * p);
        for (size_t k = 0; k < n_px; ++k) {
            b.n_eff[k] = s2[k] > 1e-9f ? static_cast<float>(static_cast<double>(counts.total[k]) * counts.total[k] * c / s2[k]) : 0.0f;
        }
    } else if (has_total) {
        gaussian_blur(counts.total, win.width, win.height, sigma);
    }
    for (auto& ch : counts.channels) gaussian_blur(ch, win.width, win.height, sigma);
    b.total = std::move(counts.total);
    b.channels = std::move(counts.channels);
    return b;
}

void channels_to_ratio(std::vector<std::vector<float>>& channels, const std::vector<float>& total) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (auto& ch : channels) {
        for (size_t k = 0; k < ch.size(); ++k) ch[k] = total[k] > 1e-6f ? ch[k] / total[k] : nan;
    }
}

void to_density(std::vector<float>& blurred, const RasterWindow& win) {
    const float inv_area = static_cast<float>(1.0 / (win.um_per_px * win.um_per_px));
    for (float& v : blurred) v *= inv_area;
}

KernelEstimate kernel_estimate(const RasterWindow& win, const std::vector<double>& x, const std::vector<double>& y,
                               const std::vector<float>* weights, const std::vector<uint8_t>* include,
                               double h_um, bool with_n_eff) {
    SplatCounts counts;
    splat_rasters(win, x, y, weights ? std::vector<const std::vector<float>*>{weights} : std::vector<const std::vector<float>*>{},
                  nullptr, 0, true, include, counts);
    BlurredCounts b = blur_splats(win, std::move(counts), h_um, with_n_eff);
    KernelEstimate e;
    e.n_eff = std::move(b.n_eff);
    if (weights) {
        channels_to_ratio(b.channels, b.total);
        e.value = std::move(b.channels[0]);
    }
    to_density(b.total, win);
    e.density = std::move(b.total);
    return e;
}

MapPalette value_palette(bool reverse) {
    MapPalette p;
    for (int k = 0; k < kMapLevels; ++k) {
        const double t = static_cast<double>(k) / (kMapLevels - 1);
        p.rgb.push_back(viridis(reverse ? 1.0 - t : t));
        p.alpha.push_back(255);
    }
    p.rgb.push_back(Rgb{214, 214, 214});  // low support
    p.alpha.push_back(255);
    p.rgb.push_back(Rgb{0, 0, 0});        // outside
    p.alpha.push_back(0);
    return p;
}

MapPalette categorical_palette(int n) {
    MapPalette p;
    for (int k = 0; k < kMapLevels; ++k) {
        p.rgb.push_back(k < n ? categorical_color(k) : Rgb{0, 0, 0});
        p.alpha.push_back(255);
    }
    p.rgb.push_back(Rgb{214, 214, 214});
    p.alpha.push_back(255);
    p.rgb.push_back(Rgb{0, 0, 0});
    p.alpha.push_back(0);
    return p;
}

Image8 map_index_image(const std::vector<float>& values, const std::vector<uint8_t>& state,
                       int width, int height, double lo, double hi) {
    Image8 img(width, height, 1, kMapOutside);
    const double range = hi > lo ? hi - lo : 1.0;
    for (size_t k = 0; k < img.pixels.size(); ++k) {
        const uint8_t s = k < state.size() ? state[k] : kMapOk;
        const float v = k < values.size() ? values[k] : std::numeric_limits<float>::quiet_NaN();
        if (s == kMapOut || !std::isfinite(v)) continue;
        if (s == kMapLow) { img.pixels[k] = kMapLowSupport; continue; }
        const double t = std::clamp((v - lo) / range, 0.0, 1.0);
        img.pixels[k] = static_cast<uint8_t>(std::lround(t * (kMapLevels - 1)));
    }
    return img;
}

Image8 crop_image(const Image8& img, int x0, int y0, int w, int h) {
    Image8 out(w, h, img.channels, 0);
    for (int y = 0; y < h; ++y) {
        std::copy(img.at(x0, y0 + y), img.at(x0, y0 + y) + static_cast<size_t>(w) * img.channels, out.at(0, y));
    }
    return out;
}

Image8 downscale_index_image(const Image8& img, int factor, bool categorical) {
    factor = std::max(1, factor);
    if (factor == 1) return img;
    const int w = (img.width + factor - 1) / factor, h = (img.height + factor - 1) / factor;
    Image8 out(w, h, 1, kMapOutside);
    std::vector<int> hist(256);
    for (int by = 0; by < h; ++by) {
        for (int bx = 0; bx < w; ++bx) {
            std::fill(hist.begin(), hist.end(), 0);
            int n = 0, n_val = 0;
            long sum = 0;
            for (int y = by * factor; y < std::min(img.height, (by + 1) * factor); ++y) {
                for (int x = bx * factor; x < std::min(img.width, (bx + 1) * factor); ++x) {
                    const int v = *img.at(x, y);
                    hist[v]++;
                    ++n;
                    if (v < kMapLevels) { sum += v; ++n_val; }
                }
            }
            uint8_t res;
            if (2 * n_val <= n) {
                res = hist[kMapLowSupport] >= hist[kMapOutside] ? kMapLowSupport : kMapOutside;
            } else if (categorical) {
                int best = 0;
                for (int k = 1; k < kMapLevels; ++k) if (hist[k] > hist[best]) best = k;
                res = static_cast<uint8_t>(best);
            } else {
                res = static_cast<uint8_t>((sum + n_val / 2) / n_val);
            }
            *out.at(bx, by) = res;
        }
    }
    return out;
}

} // namespace baysor
