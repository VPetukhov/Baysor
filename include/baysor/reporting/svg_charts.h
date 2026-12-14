#pragma once

// Static SVG charts for the HTML reports (histograms, line charts, bar
// charts, labelled scatter plots, colour bars). The SVG is inlined, so the
// reports need no JavaScript chart library and no network access.

#include <limits>
#include <cstdio>
#include <string>
#include <vector>

namespace baysor {

struct ChartOptions {
    int width = 460;
    int height = 260;
    std::string title;
    std::string x_label;
    std::string y_label;
    bool log_y = false;               ///< histograms: log10(1 + count) axis
    bool log10_y = false;             ///< line charts: true log10 y axis (positive values)
    double y_floor = std::numeric_limits<double>::quiet_NaN(); ///< log10_y: lower axis bound
    double y_max = std::numeric_limits<double>::quiet_NaN();  ///< line charts: cap of the y axis
    /// Line charts: shade this x range (for example the stop window).
    double x_band0 = std::numeric_limits<double>::quiet_NaN();
    double x_band1 = std::numeric_limits<double>::quiet_NaN();
    std::string x_band_label;
    /// Line charts: also write a JSON payload of the plotted series into the
    /// chart wrapper and wrap the SVG in a control box. The report script
    /// turns that into a crosshair tooltip and an x-axis zoom that rescales
    /// the y axis (see report_html.cpp). The static SVG is unchanged, so the
    /// chart still renders without JavaScript.
    bool interactive = false;
};

struct HistogramBins {
    std::vector<double> edges;   ///< n + 1 edges
    std::vector<double> counts;  ///< n counts
};

/// Histogram of the finite values over [lo, hi] (values outside are
/// clamped into the end bins). With lo >= hi the range is the finite min and
/// the `clip_q` quantile, so long tails do not squash the plot.
HistogramBins histogram_bins(const std::vector<double>& values, int n_bins,
                             double lo = 0.0, double hi = 0.0, double clip_q = 0.995);

struct ChartLine {
    std::string name;
    std::string color;
    std::vector<double> x, y;
};

struct ChartMarker {
    double x = 0.0;
    std::string label;
    std::string color = "#d62728";
};

/// Bar histogram with optional overlaid lines (e.g. fitted densities) and
/// vertical markers.
std::string svg_histogram(const HistogramBins& bins, const ChartOptions& opts,
                          const std::vector<ChartLine>& lines = {},
                          const std::vector<ChartMarker>& markers = {});

/// Line chart with a legend (series with fewer than two points are skipped).
/// With `opts.interactive` the SVG is wrapped in `<div class="cbox">` with a
/// `data-chart` JSON payload (series colours and names, the full x and y
/// ranges and the plot geometry) and a hidden zoom control row; the inline
/// report script enables crosshair tooltips, drag / wheel / pinch x-axis zoom
/// and a reset.
std::string svg_line_chart(const std::vector<ChartLine>& lines, const ChartOptions& opts);

struct BarStack {
    std::string name;
    std::string color;
    std::vector<double> values;  ///< one per category
};

/// Stacked vertical bars, one per category, with rotated category labels.
std::string svg_stacked_bars(const std::vector<std::string>& categories,
                             const std::vector<BarStack>& stacks, const ChartOptions& opts);

/// Scatter plot of labelled points (marker area proportional to `sizes`).
std::string svg_labeled_scatter(const std::vector<double>& x, const std::vector<double>& y,
                                const std::vector<double>& sizes, const std::vector<std::string>& labels,
                                const ChartOptions& opts);

/// Horizontal viridis colour bar from vmin to vmax (reversed: vmin yellow).
std::string svg_colorbar(double vmin, double vmax, bool reverse, int width = 220);

/// Compact number formatting for axis labels and tables (3 significant
/// digits, k/M suffixes from 10^4).
std::string format_number(double v);

/// snprintf formatting of one double, for report labels.
inline std::string fmt(const char* f, double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, f, v);
    return buf;
}

/// One-decimal SVG chart number (the helper svg_charts.cpp uses throughout).
inline std::string fmt(double v) { return fmt("%.1f", v); }

/// Compact JSON number: integers without a decimal point, other values with
/// six significant digits ("null" for a non-finite value).
std::string jnum(double v);

/// Escape &, <, >, " and ' for HTML / SVG text.
std::string esc(const std::string& s);

/// A JSON string literal: quotes and control characters escaped, and &, <, >
/// as \uXXXX, so a payload can be inlined in an HTML page.
std::string json_string(const std::string& s);

} // namespace baysor
