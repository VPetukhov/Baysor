#pragma once

// Internal pieces shared by reports.cpp, dataset_report.cpp,
// segmentation_report.cpp and report_html.cpp.

#include "baysor/reporting/report_image.h"
#include "baysor/reporting/report_raster.h"
#include "baysor/reporting/reports.h"
#include "baysor/reporting/stain_image.h"

#include <string>
#include <vector>

namespace baysor::report {

/// One zoomed inset.
struct Inset {
    RasterWindow win;
    std::string title;    ///< why it was chosen
    std::string detail;   ///< extra caption text (HTML-escaped already)
    int stain_window = -1;
};

/// Per-cell values from the cell-stats matrix (NaN when absent).
struct CellTable {
    std::vector<double> x, y, n, area, elongation, density, purity, assign_conf;
    std::vector<int> cluster;  ///< 1-based, 0 = none
    bool has_purity = false, has_cluster = false, has_assign_conf = false;
    int size() const { return static_cast<int>(x.size()); }
};

struct StainRender {
    StainImageSpec spec;
    StainImageInfo info;
    StainContrast contrast;
    std::vector<Image8> gray;  ///< one per stain window
    double coverage = 0.0;     ///< fraction of the molecule bounding box the image covers
};

struct Context {
    const ReportInputs& in;
    const MoleculeData& d;
    const ReportSettings& st;
    bool run = false;

    BBox box;
    SpatialIndex index;
    bool has_ncv = false, has_clusters = false, has_assignment = false;
    int n_clusters = 0;
    std::vector<uint32_t> ncv_rgb;      ///< per molecule
    std::vector<uint32_t> cluster_rgb;  ///< per molecule; noise molecules grey
    PolygonSet polys;
    CellTable cells;

    double tissue_density = 0.0;  ///< molecules per um^2 in tissue
    double tissue_area = 0.0;     ///< um^2
    double inset_side = 100.0;    ///< um
    int inset_radius = 1;         ///< molecule disc radius in insets, px

    RasterWindow overview;
    int overview_radius = 1;

    std::vector<RasterWindow> stain_windows;
    int stain_overview_window = -1;
    std::vector<StainRender> stains;

    explicit Context(const ReportInputs& inputs);
    int add_stain_window(const RasterWindow& w);
};

// --- reports.cpp ----------------------------------------------------------

/// Pick `n` insets that cover different tissue compositions and places.
std::vector<Inset> plan_dataset_insets(const Context& c, int n);

/// Load all stain windows (one pass per image, images in parallel).
void load_stains(Context& c);

/// Composition summary of a window: enriched genes etc. (escaped HTML).
std::string window_composition_note(const Context& c, const RasterWindow& w);

// --- report_html.cpp ------------------------------------------------------

std::string page_head(const std::string& title);
std::string page_tail();
std::string nav(const std::vector<std::pair<std::string, std::string>>& items);  // id, label
std::string esc(const std::string& s);

/// Key/value summary table.
std::string kv_table(const std::vector<std::pair<std::string, std::string>>& rows);

struct Warning {
    int level = 1;  ///< 1 = warning, 2 = problem
    std::string text;
};
std::string warnings_box(const std::vector<Warning>& warnings);

/// Layer controls for molecules/background/polygons. `scope` is a CSS
/// selector of the elements the controls apply to.
std::string layer_controls(const Context& c, const std::string& scope, const std::string& prefix,
                           const std::vector<std::pair<std::string, std::string>>& mol_modes,
                           bool polygons);

/// Stacked layers of one inset (stains, molecule layers, polygons); the
/// first molecule layer is visible initially.
std::string inset_layers(const Context& c, const Inset& inset, const std::vector<std::string>& mol_uris,
                         const std::vector<std::string>& mol_keys, const std::string& poly_d,
                         const std::vector<std::string>& stain_uris);

/// A gallery of inset figures.
std::string inset_gallery(const Context& c, const std::vector<Inset>& insets, const std::string& id_prefix);

/// Overview viewer: tiled molecule layers + extra image layers + boxes.
struct OverviewLayer {
    std::string group;   ///< "mol" or "bg"
    std::string key;     ///< mode value
    std::string uri;     ///< single image, or
    std::vector<std::pair<RasterWindow, std::string>> tiles;  ///< tiles (window in um, uri)
    RasterWindow placement;  ///< where a single image goes (um extents)
    std::string css_class;
};
std::string overview_viewer(const Context& c, const std::string& id, const RasterWindow& stage,
                            const std::vector<OverviewLayer>& layers, const std::vector<Inset>& insets,
                            const std::string& inset_id_prefix, int height_px);

/// Heatmap card with colour bar and hover values.
std::string heatmap_card(const std::string& id, const std::string& title, const std::string& caption,
                         const Grid& grid, const std::vector<double>& values, double vmin, double vmax,
                         bool reverse, int display_width);

/// Render tiles of an overview layer.
std::vector<std::pair<RasterWindow, std::string>> render_overview_tiles(const Context& c,
                                                                         const std::vector<uint32_t>& rgb,
                                                                         const std::vector<uint8_t>* include,
                                                                         const RasterWindow& win, int radius);

// --- dataset_report.cpp / segmentation_report.cpp ---------------------------

std::string dataset_report_html(Context& c, const std::vector<Inset>& insets);

/// SVG of the noise-model histogram with the fitted components ("" without data).
std::string noise_model_chart(const Context& c);

struct QcPlan {
    Grid grid;
    std::vector<int> mol_bin;
    std::vector<std::string> names, titles, captions;
    std::vector<std::vector<double>> values;
    std::vector<bool> reverse;  ///< true when high values are good
    /// Values the colour range always includes (NaN: robust range only), so
    /// that small variation in good data does not look alarming.
    std::vector<std::pair<double, double>> span;
    std::vector<Inset> insets;
};
QcPlan plan_segmentation_report(const Context& c);
std::string segmentation_report_html(Context& c, const QcPlan& plan);

} // namespace baysor::report
