#include "baysor/reporting/svg_charts.h"

#include "baysor/reporting/report_image.h"
#include "baysor/reporting/report_raster.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

namespace baysor {

std::string esc(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default: out += c; break;
        }
    }
    return out;
}

std::string format_number(double v) {
    if (!std::isfinite(v)) return "NA";
    char buf[32];
    const double a = std::abs(v);
    if (a >= 1e6) std::snprintf(buf, sizeof buf, "%.3gM", v / 1e6);
    else if (a >= 1e4) std::snprintf(buf, sizeof buf, "%.3gk", v / 1e3);
    else if (a >= 100 || a == std::floor(a)) std::snprintf(buf, sizeof buf, "%.0f", v);
    else std::snprintf(buf, sizeof buf, "%.3g", v);
    return buf;
}

namespace {

std::string fmt(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f", v);
    return buf;
}

std::vector<double> nice_ticks(double lo, double hi, int target = 5) {
    std::vector<double> t;
    if (!std::isfinite(lo) || !std::isfinite(hi)) return t;
    if (hi <= lo) { t.push_back(lo); return t; }
    const double raw = (hi - lo) / std::max(1, target);
    const double mag = std::pow(10.0, std::floor(std::log10(raw)));
    const double r = raw / mag;
    const double step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag;
    for (double v = std::ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) {
        t.push_back(std::abs(v) < step * 1e-9 ? 0.0 : v);
    }
    return t;
}

struct Frame {
    int W, H;
    double ml = 58, mr = 14, mt = 26, mb = 44;
    double x0, x1, y0, y1;  // data ranges
    double pw() const { return W - ml - mr; }
    double ph() const { return H - mt - mb; }
    double sx(double x) const { return ml + (x1 > x0 ? (x - x0) / (x1 - x0) : 0.5) * pw(); }
    double sy(double y) const { return mt + ph() - (y1 > y0 ? (y - y0) / (y1 - y0) : 0.5) * ph(); }
};

void open_svg(std::ostringstream& s, const Frame& f, const ChartOptions& o) {
    s << "<svg class=\"chart\" xmlns=\"http://www.w3.org/2000/svg\" width=\"" << f.W << "\" height=\"" << f.H
      << "\" viewBox=\"0 0 " << f.W << ' ' << f.H << "\" font-family=\"sans-serif\" font-size=\"11\">";
    if (!o.title.empty()) {
        s << "<text x=\"" << f.W / 2 << "\" y=\"16\" text-anchor=\"middle\" font-size=\"13\" font-weight=\"600\">"
          << esc(o.title) << "</text>";
    }
}

// Axes, ticks and labels. ylab_fn maps a tick value to its label. The grid
// and the tick labels carry classes, so the report script can redraw them on
// an x-axis zoom without touching the rest of the chart.
template <class LabelFn>
void draw_axes(std::ostringstream& s, const Frame& f, const ChartOptions& o,
               const std::vector<double>& xt, const std::vector<double>& yt, LabelFn ylab) {
    const double bx = f.ml, by = f.mt + f.ph();
    s << "<g class=\"cg\" stroke=\"#ddd\">";
    for (double v : yt) s << "<line x1=\"" << fmt(bx) << "\" x2=\"" << fmt(bx + f.pw()) << "\" y1=\"" << fmt(f.sy(v))
                          << "\" y2=\"" << fmt(f.sy(v)) << "\"/>";
    s << "</g><g stroke=\"#444\"><line x1=\"" << fmt(bx) << "\" x2=\"" << fmt(bx + f.pw()) << "\" y1=\"" << fmt(by)
      << "\" y2=\"" << fmt(by) << "\"/><line x1=\"" << fmt(bx) << "\" x2=\"" << fmt(bx) << "\" y1=\"" << fmt(f.mt)
      << "\" y2=\"" << fmt(by) << "\"/></g>";
    s << "<g class=\"cl\" fill=\"#333\">";
    for (double v : xt) {
        s << "<text x=\"" << fmt(f.sx(v)) << "\" y=\"" << fmt(by + 14) << "\" text-anchor=\"middle\">"
          << format_number(v) << "</text>";
    }
    for (double v : yt) {
        s << "<text x=\"" << fmt(bx - 4) << "\" y=\"" << fmt(f.sy(v) + 4) << "\" text-anchor=\"end\">" << ylab(v)
          << "</text>";
    }
    s << "</g>";
    if (!o.x_label.empty()) {
        s << "<text x=\"" << fmt(bx + f.pw() / 2) << "\" y=\"" << f.H - 6 << "\" text-anchor=\"middle\">"
          << esc(o.x_label) << "</text>";
    }
    if (!o.y_label.empty()) {
        s << "<text transform=\"translate(12," << fmt(f.mt + f.ph() / 2) << ") rotate(-90)\" text-anchor=\"middle\">"
          << esc(o.y_label) << "</text>";
    }
}

std::string empty_chart(const ChartOptions& o) {
    Frame f{o.width, o.height};
    std::ostringstream s;
    open_svg(s, f, o);
    s << "<text x=\"" << o.width / 2 << "\" y=\"" << o.height / 2 << "\" text-anchor=\"middle\" fill=\"#888\">no data</text></svg>";
    return s.str();
}

// Compact JSON number: integers without a decimal point, other values with six
// significant digits. The tooltip shows three significant digits, so this is
// more than enough and keeps the payload of a 500-iteration chart small.
std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[40];
    if (v == std::floor(v) && std::abs(v) < 1e15) std::snprintf(buf, sizeof buf, "%.0f", v);
    else std::snprintf(buf, sizeof buf, "%.6g", v);
    return buf;
}

/// One series of a line chart, reduced to its finite points. The static SVG
/// and the interactive payload are both built from this, so they cannot
/// disagree.
struct ChartSeries {
    const ChartLine* line;
    std::vector<double> x, y;
};

/// JSON payload of an interactive line chart: plot geometry, the full ranges
/// as drawn, and the series with their colours and names. A shared x vector is
/// written once (the convergence charts share their iterations).
std::string chart_payload(const std::vector<ChartSeries>& ser, const Frame& f, const ChartOptions& o,
                          double y0, double y1, double log_floor) {
    bool shared = !ser.empty();
    for (size_t i = 1; i < ser.size(); ++i) {
        if (ser[i].x != ser.front().x) { shared = false; break; }
    }
    std::ostringstream j;
    j << "{\"px\":[" << fmt(f.ml) << ',' << fmt(f.mt) << ',' << fmt(f.pw()) << ',' << fmt(f.ph()) << ']';
    j << ",\"x0\":" << jnum(f.x0) << ",\"x1\":" << jnum(f.x1) << ",\"y0\":" << jnum(y0)
      << ",\"y1\":" << jnum(y1);
    if (o.log_y) j << ",\"lg\":1";
    if (o.log10_y) j << ",\"lg10\":1,\"fl\":" << jnum(log_floor);
    if (!o.x_label.empty()) j << ",\"xl\":" << json_string(o.x_label);
    if (!o.y_label.empty()) j << ",\"yl\":" << json_string(o.y_label);
    if (shared) {
        j << ",\"x\":[";
        for (size_t i = 0; i < ser.front().x.size(); ++i) j << (i ? "," : "") << jnum(ser.front().x[i]);
        j << ']';
    }
    if (std::isfinite(o.x_band0) && std::isfinite(o.x_band1) && o.x_band1 > o.x_band0) {
        j << ",\"b\":[" << jnum(o.x_band0) << ',' << jnum(o.x_band1) << ',' << json_string(o.x_band_label) << ']';
    }
    j << ",\"s\":[";
    for (size_t k = 0; k < ser.size(); ++k) {
        if (k) j << ',';
        j << '{';
        if (!shared) {
            j << "\"x\":[";
            for (size_t i = 0; i < ser[k].x.size(); ++i) j << (i ? "," : "") << jnum(ser[k].x[i]);
            j << "],";
        }
        j << "\"y\":[";
        for (size_t i = 0; i < ser[k].y.size(); ++i) j << (i ? "," : "") << jnum(ser[k].y[i]);
        j << "],\"c\":" << json_string(ser[k].line->color);
        if (!ser[k].line->name.empty()) j << ",\"n\":" << json_string(ser[k].line->name);
        j << '}';
    }
    j << "]}";
    return j.str();
}

/// Wrapper of an interactive chart: the payload, a control row (shown only
/// once the script has marked the box ready, so the chart looks untouched
/// without JavaScript) and the static SVG.
std::string chart_box(const std::string& svg, const std::string& payload) {
    return "<div class=\"cbox\" data-chart=\"" + esc(payload) +
           "\"><div class=\"cctl\"><span class=\"cx\"></span>"
           "<button type=\"button\" data-cz=\"out\" title=\"Zoom out\" aria-label=\"Zoom out\">&minus;</button>"
           "<button type=\"button\" data-cz=\"in\" title=\"Zoom in\" aria-label=\"Zoom in\">+</button>"
           "<button type=\"button\" data-cz=\"reset\" title=\"Reset zoom\" aria-label=\"Reset zoom\">reset</button>"
           "</div>" +
           svg + "</div>";
}

} // namespace

std::string json_string(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '<': o += "\\u003c"; break;
            case '>': o += "\\u003e"; break;
            case '&': o += "\\u0026"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o += static_cast<char>(c);
                }
        }
    }
    return o + "\"";
}

HistogramBins histogram_bins(const std::vector<double>& values, int n_bins, double lo, double hi, double clip_q) {
    HistogramBins b;
    if (n_bins < 1) return b;
    bool any = false;
    for (double x : values) any = any || std::isfinite(x);
    if (!any) return b;
    // Only the automatic range needs the finite values collected: a given
    // range is binned in one pass over the input.
    std::vector<double> v;
    if (!(hi > lo)) {
        v.reserve(values.size());
        for (double x : values) if (std::isfinite(x)) v.push_back(x);
        lo = *std::min_element(v.begin(), v.end());
        hi = (clip_q < 1.0) ? finite_quantile(v, clip_q) : *std::max_element(v.begin(), v.end());
        if (!(hi > lo)) { lo -= 0.5; hi += 0.5; }
    }
    const double w = (hi - lo) / n_bins;
    b.edges.resize(n_bins + 1);
    for (int i = 0; i <= n_bins; ++i) b.edges[i] = lo + i * w;
    b.counts.assign(n_bins, 0.0);
    for (double x : (v.empty() ? values : v)) {
        if (!std::isfinite(x)) continue;
        // Clamp in double first: a value far above the range would convert out
        // of int range (UB) before the clamp.
        const double t = std::clamp(std::floor((x - lo) / w), 0.0, static_cast<double>(n_bins - 1));
        b.counts[static_cast<int>(t)] += 1.0;
    }
    return b;
}

std::string svg_histogram(const HistogramBins& bins, const ChartOptions& o,
                          const std::vector<ChartLine>& lines, const std::vector<ChartMarker>& markers) {
    if (bins.counts.empty()) return empty_chart(o);
    Frame f{o.width, o.height};
    f.x0 = bins.edges.front();
    f.x1 = bins.edges.back();
    auto ty = [&](double v) { return o.log_y ? std::log10(1.0 + std::max(0.0, v)) : v; };
    double ymax = 0;
    for (double c : bins.counts) ymax = std::max(ymax, ty(c));
    for (const auto& l : lines) for (double v : l.y) if (std::isfinite(v)) ymax = std::max(ymax, ty(v));
    f.y0 = 0;
    f.y1 = ymax > 0 ? ymax * 1.05 : 1.0;

    std::vector<double> yt;
    if (o.log_y) {
        for (double p = 1; std::log10(1 + p) <= f.y1; p *= 10) yt.push_back(std::log10(1 + p));
        yt.insert(yt.begin(), 0.0);
    } else {
        yt = nice_ticks(f.y0, f.y1);
    }
    std::ostringstream s;
    open_svg(s, f, o);
    draw_axes(s, f, o, nice_ticks(f.x0, f.x1), yt, [&](double v) {
        return format_number(o.log_y ? std::round(std::pow(10.0, v) - 1.0) : v);
    });
    s << "<g fill=\"#4e79a7\" fill-opacity=\"0.85\">";
    for (size_t i = 0; i < bins.counts.size(); ++i) {
        const double xa = f.sx(bins.edges[i]), xb = f.sx(bins.edges[i + 1]);
        const double ya = f.sy(ty(bins.counts[i]));
        s << "<rect x=\"" << fmt(xa) << "\" y=\"" << fmt(ya) << "\" width=\"" << fmt(std::max(0.5, xb - xa - 0.5))
          << "\" height=\"" << fmt(f.sy(0) - ya) << "\"><title>" << format_number(bins.edges[i]) << "–"
          << format_number(bins.edges[i + 1]) << ": " << format_number(bins.counts[i]) << "</title></rect>";
    }
    s << "</g>";
    for (const auto& l : lines) {
        s << "<polyline fill=\"none\" stroke=\"" << l.color << "\" stroke-width=\"2\" points=\"";
        for (size_t i = 0; i < l.x.size() && i < l.y.size(); ++i) {
            if (!std::isfinite(l.y[i])) continue;
            s << fmt(f.sx(l.x[i])) << ',' << fmt(f.sy(ty(l.y[i]))) << ' ';
        }
        s << "\"/>";
    }
    for (const auto& m : markers) {
        if (!(m.x >= f.x0 && m.x <= f.x1)) continue;
        const double x = f.sx(m.x);
        s << "<line x1=\"" << fmt(x) << "\" x2=\"" << fmt(x) << "\" y1=\"" << fmt(f.mt) << "\" y2=\"" << fmt(f.sy(0))
          << "\" stroke=\"" << m.color << "\" stroke-dasharray=\"4 3\" stroke-width=\"1.5\"/>";
        s << "<text x=\"" << fmt(x + 3) << "\" y=\"" << fmt(f.mt + 10) << "\" fill=\"" << m.color << "\">"
          << esc(m.label) << "</text>";
    }
    // Legend of the overlaid lines.
    double ly = f.mt + 4;
    for (const auto& l : lines) {
        if (l.name.empty()) continue;
        const double lx = f.ml + f.pw() - 120;
        s << "<line x1=\"" << fmt(lx) << "\" x2=\"" << fmt(lx + 16) << "\" y1=\"" << fmt(ly + 4) << "\" y2=\""
          << fmt(ly + 4) << "\" stroke=\"" << l.color << "\" stroke-width=\"2\"/><text x=\"" << fmt(lx + 20)
          << "\" y=\"" << fmt(ly + 8) << "\">" << esc(l.name) << "</text>";
        ly += 14;
    }
    s << "</svg>";
    return s.str();
}

std::string svg_line_chart(const std::vector<ChartLine>& lines, const ChartOptions& o) {
    // Finite points of every series with at least two x values; the static
    // drawing and the interactive payload both use this list.
    std::vector<ChartSeries> ser;
    double x0 = std::numeric_limits<double>::infinity(), x1 = -x0, y0 = x0, y1 = -x0;
    for (const auto& l : lines) {
        if (l.x.size() < 2) continue;
        ChartSeries s{&l, {}, {}};
        for (size_t i = 0; i < l.x.size() && i < l.y.size(); ++i) {
            if (!std::isfinite(l.x[i]) || !std::isfinite(l.y[i])) continue;
            s.x.push_back(l.x[i]);
            s.y.push_back(l.y[i]);
        }
        if (s.x.size() < 2) continue;
        for (size_t i = 0; i < s.x.size(); ++i) {
            x0 = std::min(x0, s.x[i]); x1 = std::max(x1, s.x[i]);
            y0 = std::min(y0, s.y[i]); y1 = std::max(y1, s.y[i]);
        }
        ser.push_back(std::move(s));
    }
    if (ser.empty() || !std::isfinite(x0) || !std::isfinite(y0)) return empty_chart(o);
    Frame f{o.width, o.height};
    f.x0 = x0; f.x1 = x1 > x0 ? x1 : x0 + 1;
    double payload_y0 = 0.0, payload_y1 = 1.0, log_floor = 0.0;
    std::vector<double> y_ticks;
    if (o.log10_y) {
        log_floor = (std::isfinite(o.y_floor) && o.y_floor > 0) ? o.y_floor : 1e-9;
        const double top = std::max({y1, log_floor * 10.0});
        f.y0 = std::log10(log_floor);
        f.y1 = std::log10(top);
        if (f.y1 <= f.y0) f.y1 = f.y0 + 1.0;
        f.y1 += 0.05 * (f.y1 - f.y0);
        payload_y0 = log_floor;
        payload_y1 = top;
        const int e0 = static_cast<int>(std::ceil(std::log10(log_floor) - 1e-9));
        const int e1 = static_cast<int>(std::floor(std::log10(top) + 1e-9));
        for (int e = e0; e <= e1; ++e) y_ticks.push_back(static_cast<double>(e));
    } else {
        f.y0 = std::min(0.0, y0);
        if (std::isfinite(o.y_max) && o.y_max > f.y0) y1 = std::min(y1, o.y_max);
        f.y1 = y1 > f.y0 ? y1 + 0.05 * (y1 - f.y0) : f.y0 + 1;
        payload_y0 = f.y0;
        payload_y1 = f.y1;
        y_ticks = nice_ticks(f.y0, f.y1);
    }
    std::ostringstream s;
    open_svg(s, f, o);
    if (o.log10_y) {
        draw_axes(s, f, o, nice_ticks(f.x0, f.x1), y_ticks,
                  [](double v) { return format_number(std::pow(10.0, v)); });
    } else {
        draw_axes(s, f, o, nice_ticks(f.x0, f.x1), y_ticks, [](double v) { return format_number(v); });
    }
    if (std::isfinite(o.x_band0) && std::isfinite(o.x_band1) && o.x_band1 > o.x_band0) {
        const double xa = f.sx(std::max(f.x0, std::min(f.x1, o.x_band0)));
        const double xb = f.sx(std::max(f.x0, std::min(f.x1, o.x_band1)));
        if (xb > xa) {
            s << "<rect x=\"" << fmt(xa) << "\" y=\"" << fmt(f.mt) << "\" width=\"" << fmt(xb - xa)
              << "\" height=\"" << fmt(f.ph()) << "\" fill=\"#f28e2b\" fill-opacity=\"0.10\" stroke=\"#f28e2b\" stroke-opacity=\"0.35\"/>";
            if (!o.x_band_label.empty()) {
                s << "<text x=\"" << fmt((xa + xb) / 2) << "\" y=\"" << fmt(f.mt + 11)
                  << "\" text-anchor=\"middle\" font-size=\"10\" fill=\"#9a5b13\">" << esc(o.x_band_label) << "</text>";
            }
        }
    }
    double ly = f.mt + 4;
    for (const auto& sp : ser) {
        const ChartLine& l = *sp.line;
        s << "<polyline class=\"ser\" fill=\"none\" stroke=\"" << l.color << "\" stroke-width=\"1.6\" points=\"";
        for (size_t i = 0; i < sp.x.size(); ++i) {
            const double yv = o.log10_y ? std::log10(std::max(sp.y[i], log_floor)) : std::min(sp.y[i], f.y1);
            s << fmt(f.sx(sp.x[i])) << ',' << fmt(f.sy(yv)) << ' ';
        }
        s << "\"><title>" << esc(l.name) << "</title></polyline>";
        if (!l.name.empty()) {
            const double lx = f.ml + f.pw() - 130;
            s << "<line x1=\"" << fmt(lx) << "\" x2=\"" << fmt(lx + 16) << "\" y1=\"" << fmt(ly + 4) << "\" y2=\""
              << fmt(ly + 4) << "\" stroke=\"" << l.color << "\" stroke-width=\"2\"/><text x=\"" << fmt(lx + 20)
              << "\" y=\"" << fmt(ly + 8) << "\">" << esc(l.name) << "</text>";
            ly += 14;
        }
    }
    s << "</svg>";
    if (!o.interactive) return s.str();
    return chart_box(s.str(), chart_payload(ser, f, o, payload_y0, payload_y1, log_floor));
}

std::string svg_stacked_bars(const std::vector<std::string>& categories, const std::vector<BarStack>& stacks,
                             const ChartOptions& o) {
    const size_t n = categories.size();
    if (n == 0 || stacks.empty()) return empty_chart(o);
    Frame f{o.width, o.height};
    f.mb = 70;
    std::vector<double> totals(n, 0.0);
    for (const auto& st : stacks) for (size_t i = 0; i < n && i < st.values.size(); ++i) totals[i] += st.values[i];
    f.x0 = 0; f.x1 = static_cast<double>(n);
    f.y0 = 0; f.y1 = std::max(1.0, *std::max_element(totals.begin(), totals.end()) * 1.05);
    std::ostringstream s;
    open_svg(s, f, o);
    draw_axes(s, f, o, {}, nice_ticks(f.y0, f.y1), [](double v) { return format_number(v); });
    const double bw = f.pw() / n;
    for (size_t i = 0; i < n; ++i) {
        double acc = 0;
        for (const auto& st : stacks) {
            const double v = i < st.values.size() ? st.values[i] : 0.0;
            const double ya = f.sy(acc + v), yb = f.sy(acc);
            s << "<rect x=\"" << fmt(f.sx(i) + 0.5) << "\" y=\"" << fmt(ya) << "\" width=\"" << fmt(std::max(0.5, bw - 1))
              << "\" height=\"" << fmt(yb - ya) << "\" fill=\"" << st.color << "\"><title>" << esc(categories[i])
              << " · " << esc(st.name) << ": " << format_number(v) << "</title></rect>";
            acc += v;
        }
        if (bw >= 6) {
            const double x = f.sx(i + 0.5), y = f.mt + f.ph() + 6;
            s << "<text transform=\"translate(" << fmt(x + 3) << ',' << fmt(y) << ") rotate(-60)\" text-anchor=\"end\" "
              << "font-size=\"" << (bw >= 10 ? 10 : 8) << "\">" << esc(categories[i]) << "</text>";
        }
    }
    double lx = f.ml + f.pw() - 90;
    double ly = f.mt + 2;
    for (const auto& st : stacks) {
        s << "<rect x=\"" << fmt(lx) << "\" y=\"" << fmt(ly) << "\" width=\"10\" height=\"10\" fill=\"" << st.color
          << "\"/><text x=\"" << fmt(lx + 14) << "\" y=\"" << fmt(ly + 9) << "\">" << esc(st.name) << "</text>";
        ly += 14;
    }
    s << "</svg>";
    return s.str();
}

std::string svg_labeled_scatter(const std::vector<double>& x, const std::vector<double>& y,
                                const std::vector<double>& sizes, const std::vector<std::string>& labels,
                                const ChartOptions& o) {
    const size_t n = std::min(x.size(), y.size());
    if (n == 0) return empty_chart(o);
    Frame f{o.width, o.height};
    f.ml = 12; f.mr = 12; f.mb = 12;
    auto [xa, xb] = std::minmax_element(x.begin(), x.begin() + n);
    auto [ya, yb] = std::minmax_element(y.begin(), y.begin() + n);
    const double px = 0.06 * std::max(1e-9, *xb - *xa), py = 0.06 * std::max(1e-9, *yb - *ya);
    f.x0 = *xa - px; f.x1 = *xb + px; f.y0 = *ya - py; f.y1 = *yb + py;
    double smax = 0;
    for (size_t i = 0; i < n && i < sizes.size(); ++i) smax = std::max(smax, sizes[i]);
    std::ostringstream s;
    open_svg(s, f, o);
    s << "<rect x=\"" << f.ml << "\" y=\"" << f.mt << "\" width=\"" << fmt(f.pw()) << "\" height=\"" << fmt(f.ph())
      << "\" fill=\"none\" stroke=\"#ccc\"/>";
    for (size_t i = 0; i < n; ++i) {
        const double sz = (i < sizes.size() && smax > 0) ? sizes[i] / smax : 0.5;
        const double r = 2.0 + 6.0 * std::sqrt(std::max(0.0, sz));
        const std::string lab = i < labels.size() ? labels[i] : "";
        s << "<circle cx=\"" << fmt(f.sx(x[i])) << "\" cy=\"" << fmt(f.sy(y[i])) << "\" r=\"" << fmt(r)
          << "\" fill=\"#4e79a7\" fill-opacity=\"0.6\"><title>" << esc(lab) << "</title></circle>";
        s << "<text x=\"" << fmt(f.sx(x[i])) << "\" y=\"" << fmt(f.sy(y[i]) - r - 1)
          << "\" text-anchor=\"middle\" font-size=\"9\" fill=\"#333\">" << esc(lab) << "</text>";
    }
    s << "</svg>";
    return s.str();
}

std::string svg_colorbar(double vmin, double vmax, bool reverse, int width) {
    const int h = 34, bar_h = 10, n = 32, pad = 24;
    std::ostringstream s;
    s << "<svg class=\"cbar\" xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width + 2 * pad << "\" height=\"" << h
      << "\" font-family=\"sans-serif\" font-size=\"10\">";
    const double w = static_cast<double>(width) / n;
    for (int i = 0; i < n; ++i) {
        double t = (i + 0.5) / n;
        if (reverse) t = 1.0 - t;
        s << "<rect x=\"" << fmt(pad + i * w) << "\" y=\"2\" width=\"" << fmt(w + 0.3) << "\" height=\"" << bar_h
          << "\" fill=\"" << to_hex(viridis(t)) << "\"/>";
    }
    for (int k = 0; k <= 2; ++k) {
        const double v = vmin + (vmax - vmin) * k / 2.0;
        s << "<text x=\"" << fmt(pad + width * k / 2.0) << "\" y=\"" << bar_h + 14 << "\" text-anchor=\"middle\">"
          << format_number(v) << "</text>";
    }
    s << "</svg>";
    return s.str();
}

} // namespace baysor
