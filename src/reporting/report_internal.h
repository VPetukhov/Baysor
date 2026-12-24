#pragma once

// Internal parts shared by reports.cpp, dataset_report.cpp,
// segmentation_report.cpp and report_html.cpp.

#include "baysor/reporting/kernel_maps.h"
#include "baysor/reporting/report_image.h"
#include "baysor/reporting/report_raster.h"
#include "baysor/reporting/reports.h"
#include "baysor/reporting/svg_charts.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/utils/general.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace baysor::report {

/// Prior-label statistics of the report (filled once with the maps).
struct PriorStats {
    bool present = false;
    double agreement = NAN;
    int n_prior = 0, n_split = 0;
    /// Prior label -> dominant Baysor cell (0: none). A map because prior
    /// labels are sparse (image label values and dataset-wide text numbers).
    std::unordered_map<int, std::int64_t> main_cell;
};

/// The molecule map rasters of the reports, all on the MapRaster window at
/// h_mol: one splat per base (all molecules, assigned molecules, prior-labelled
/// molecules) fills every channel that shares it. The channels are the
/// finished value maps (channel / base, NaN without support).
struct MoleculeMaps {
    std::vector<std::vector<float>> all;   ///< channels: noise weight, molecule confidence, mean z (3D)
    int ch_noise = -1, ch_confidence = -1, ch_z = -1;
    std::vector<std::vector<float>> assigned;  ///< channels: assignment confidence, cluster 1..K
    std::vector<float> assigned_n_eff;         ///< effective assigned molecules per pixel (real molecules)
    int ch_assign_conf = -1, ch_cluster0 = -1;
    std::vector<std::vector<float>> prior;     ///< channel: prior agreement
    std::vector<float> prior_n_eff;
    int ch_agree = -1;
    PriorStats prior_stats;
};

/// One zoomed inset.
struct Inset {
    RasterWindow win;
    std::string title;    ///< why it was chosen
    std::string detail;   ///< extra caption text (HTML-escaped already)
    int stain_window = -1;
};

/// Per-cell values from the cell-stats matrix (NaN when absent).
struct CellTable {
    std::vector<double> x, y, n, area, elongation, density, purity;
    bool has_purity = false;
    int size() const { return static_cast<int>(x.size()); }
};

struct StainRender {
    StainImageSpec spec;
    StainImageInfo info;
    StainContrast contrast;
    std::vector<Image8> gray;  ///< one per stain window
    double coverage = 0.0;     ///< fraction of the molecule bounding box the image covers
};

struct MapRaster;

struct SupportLayer {
    std::string key, label;
    Image8 index;  ///< 0..253 = log10(1 + n) / log10(1 + nmax) * 253
    double nmax = 1.0;
    std::vector<std::pair<RasterWindow, std::string>> tiles;  ///< encoded tiles on the map raster
};

/// The cell-statistics columns the report reads (`Context::Context`).
inline constexpr const char* kReportCellStatNames[] = {
    "x", "y", "n_transcripts", "area", "elongation", "density", "max_cluster_frac"};

struct Context {
    const ReportInputs& in;
    const MoleculeData& d;
    const ReportSettings& st;

    BBox box;
    Grid tissue_grid;                ///< 20 um bins of the tissue mask
    std::vector<uint8_t> tissue_mask;  ///< 1: bins above 10% of the 90th-percentile count
    SpatialIndex index;
    std::vector<double> gene_total;  ///< molecules per gene over the report's molecules
    MoleculeMaps maps;               ///< the fused molecule map rasters
    bool has_ncv = false, has_clusters = false, has_assignment = false;
    int n_clusters = 0;
    const std::vector<uint32_t>* ncv_rgb = nullptr;  ///< per molecule
    std::vector<uint32_t> cluster_rgb;  ///< per molecule; noise molecules grey
    PolygonSet polys;
    CellTable cells;

    double tissue_density = 0.0;  ///< molecules per um^2 in tissue
    double tissue_area = 0.0;     ///< um^2
    double inset_side = 100.0;    ///< um
    int inset_radius = 1;         ///< molecule disc radius in insets, px

    /// A chunked report holds a sample: one row stands for this many real
    /// molecules. 1 for an unsampled or a one-chunk section.
    double molecule_weight = 1.0;
    std::int64_t total_molecules = 0;  ///< exact core molecules of the run

    /// The inset windows' complete molecules, when `d` is a sample (see
    /// `ReportInputs::inset_molecule_loader`); null for an unsampled or a
    /// one-chunk section, whose `d` already holds every molecule. The overview,
    /// maps and charts always use `d` and `index`; only the insets use these.
    const InsetMolecules* inset_molecules = nullptr;
    SpatialIndex inset_index;

    RasterWindow overview;
    int overview_radius = 1;

    std::vector<RasterWindow> stain_windows;
    int stain_overview_window = -1;
    std::vector<StainRender> stains;

    const MapRaster* mr = nullptr;  ///< smoothed-map raster, set by generate_report
    SupportLayer mol_support;       ///< molecule-support layer of the map raster (built once)

    explicit Context(const ReportInputs& inputs);
    int add_stain_window(const RasterWindow& w);
    /// The stored outlines when the loader returned every one of them.
    const PolygonSet* outlines() const { return in.outlines_complete ? &polys : nullptr; }
};

/// Raster and bandwidths of the smoothed maps (the Reports page, "Maps").
struct MapRaster {
    RasterWindow win;            ///< molecule bounding box + 3 h_cell margin
    double h_mol = 0.0;          ///< bandwidth of molecule-level maps, um
    double h_mol_data = 0.0;     ///< h_mol before raising it to 2 px (pixel cap)
    std::string h_mol_source;    ///< how h_mol was chosen
    double h_cell = 0.0;         ///< bandwidth of cell-level maps, um
    double cell_lambda = 0.0;    ///< cells per um^2 of tissue
    int n_cells = 0;             ///< cells with >= min_molecules_per_cell
    bool capped = false;         ///< pixel = h_mol / 2 exceeded the pixel budget
    std::vector<float> mol_density, mol_n_eff;
    std::vector<uint8_t> tissue;  ///< 1: inside tissue (enough molecule density and support)
    double tissue_threshold = 0.0;  ///< molecule density threshold, per um^2
    double tissue_area = 0.0;       ///< um^2
    std::vector<double> cell_x, cell_y;  ///< centroids of the cells used
    std::vector<int> cell_index;         ///< their rows in the cell table
    int size() const { return win.width * win.height; }
};

constexpr double kMinMolNeff = 10.0;   ///< molecule maps: less support = low support
constexpr double kMinCellNeff = 3.0;   ///< cell maps: fewer effective cells = low support
constexpr double kTargetCellNeff = 10.0;  ///< h_cell gives this n_eff at the mean cell density

MapRaster build_map_raster(Context& c);

/// Fill `c.maps`: one pass per molecule base for the maps of both reports.
void build_molecule_maps(Context& c);

/// Prior-label statistics, including the dominant cell of every prior label.
PriorStats prior_stats(const Context& c);

/// One layer of a map viewer: an index image (kernel_maps.h palette) on the raster.
struct MapLayer {
    std::string key, title, caption;
    Image8 index;
    char palette = 'v';      ///< 'v' viridis, 'r' reversed viridis, 'c' categorical
    double lo = 0.0, hi = 1.0;
    std::string support;     ///< support layer key ("mol", "cell") or ""
    std::string legend;      ///< colour bar / categorical legend HTML
    std::string unit;        ///< appended to read-out values
};

SupportLayer make_support_layer(const std::string& key, const std::string& label,
                                const std::vector<float>& n_eff, int width, int height);
std::vector<std::pair<RasterWindow, std::string>> image_tiles(const Image8& img, const RasterWindow& win, int T,
                                                              const std::function<std::string(const Image8&)>& enc);

/// Robust colour range of a map: 2nd-98th percentiles of the supported
/// pixels, widened to include `span` when given.
std::pair<double, double> map_range(const std::vector<float>& v, const std::vector<uint8_t>& state,
                                    std::pair<double, double> span);

// --- reports.cpp ----------------------------------------------------------

/// Pick `n` insets that cover different tissue compositions and places.
std::vector<Inset> plan_dataset_insets(const Context& c, int n);

/// Load all stain windows (one pass per image, images in parallel).
void load_stains(Context& c);

/// Recompute the insets' captions from the complete window molecules
/// (`c.inset_molecules`), after `plan_dataset_insets` picked the windows from
/// the sample. A no-op without complete rows.
void refresh_inset_details(const Context& c, std::vector<Inset>& insets);

/// Composition summary of a window: enriched genes etc. (escaped HTML). With
/// `stats` (the complete window rows) the molecule, noise and cluster counts
/// are exact and not scaled by the report weight.
std::string window_composition_note(const Context& c, const RasterWindow& w,
                                    const InsetWindowStats* stats = nullptr);

// --- report_html.cpp ------------------------------------------------------

std::string page_head(const std::string& title);
std::string page_tail();
/// Open-by-default section (or subsection); caller appends </details>.
std::string section_start(const std::string& id, const std::string& title, bool subsection = false);

/// Intern identical image payloads in the assembled page, without changing renderers.
std::string share_images(const std::string& html);

/// Integer with thousands separators ("17,648"), for the cell counts of the
/// summaries (format_axis_number() is too compact for a count that must be checked
/// against a CSV).
std::string count_text(long long v);

/// Colour swatches 1..n of the molecule clusters.
std::string cluster_legend(int n);

/// Layer key of the i-th stain ("s0", "s1", ...). The stain's name is only its
/// label: `--image` accepts any name, so a stain may be called "all" or
/// "none" (the fixed values of the radio group) and two stains may share one.
inline std::string stain_key(std::size_t i) { return "s" + std::to_string(i); }

/// Key/value summary table.
std::string kv_table(const std::vector<std::pair<std::string, std::string>>& rows);

/// Standard "How to read" paragraph of a figure: at most three short
/// sentences in the same pattern everywhere (what one mark, pixel, line or bar
/// is; what a good result looks like; what a bad pattern means and what to
/// check). Everything else - definitions, bandwidths, thresholds, numbers of
/// this run, orientation, how windows are chosen - goes into the note below.
std::string how_to_read(const std::string& text);

/// Wrap one figure, or a set of figures drawn together (a grid of histograms,
/// a map viewer with its chips, an inset gallery), in the standard figure
/// block: `<div class="fig" data-fig="id">` with the "How to read" paragraph
/// first, then the optional grey note with the facts of the figure and the
/// optional one-line controls hint, then the figure itself. Every figure
/// container of the reports lives in one of these blocks, which is what the
/// Reports test checks.
std::string figure_block(const std::string& id, const std::string& howto, const std::string& body,
                         const std::string& note = "", const std::string& controls = "");

/// Shift an inset window inward so that it stays inside `b` (the molecule
/// bounding box); a window larger than `b` is centred on it. A spot near the
/// data edge otherwise gets a window that reaches outside the data and outside
/// the viewer stage.
RasterWindow clamp_window(const RasterWindow& w, const BBox& b);

struct Warning {
    int level = 1;  ///< 1 = warning, 2 = problem
    std::string text;
};
std::string warnings_box(const std::vector<Warning>& warnings);

/// Summary section folded by default: a heading line with the warning count, the
/// key/value table and the warnings inside a closed <details>. Opens when its
/// anchor is the URL hash or a navigation link to it is followed.
std::string folded_summary(const std::string& id, const std::string& table_html,
                           const std::vector<Warning>& warnings);

/// Layer controls for molecules/background/polygons. `scope` is a CSS
/// selector of the elements the controls apply to; `caption` names the
/// molecule group and `extra` is appended after the stain group (for the
/// controls only one viewer has).
std::string layer_controls(const Context& c, const std::string& scope, const std::string& prefix,
                           const std::string& caption,
                           const std::vector<std::pair<std::string, std::string>>& mol_modes,
                           bool composite_swatches, const std::string& extra);

/// The "cell outlines" checkbox of a whole-tissue view (group "poly").
std::string outline_toggle(bool on);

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
    std::string extra_attrs;  ///< extra HTML attributes of the images (e.g. data-sup)
    std::string meta;         ///< map read-out metadata (HTML), placed once in the viewer
};
struct OutlineLayer {
    bool show = false, on = false;
    std::string uri;
};
OutlineLayer build_outline_layer(const PolygonSet* polygons, const RasterWindow& win);
std::string overview_viewer(const Context& c, const std::string& id, const RasterWindow& stage,
                            const OutlineLayer& outline,
                            const std::vector<OverviewLayer>& layers, const std::vector<Inset>& insets,
                            const std::string& inset_id_prefix, int height_px);

/// Map section: a pan/zoom viewer of the layers (tiled, lazily decoded
/// palette PNGs; tap or hover reads the value and its support back from the
/// image), radio chips to switch layers, and a grid of tappable thumbnails.
std::string map_viewer(const std::string& id, const RasterWindow& win, const std::vector<MapLayer>& layers,
                       const std::vector<const SupportLayer*>& supports, int tile_px, const OutlineLayer* outline = nullptr);

/// Read-out helpers shared by the overview and the map viewer.
std::string map_palettes_script();
std::string map_meta_html(const MapLayer& L);
std::string support_meta_html(const SupportLayer& S);
std::string map_uri(const MapLayer& L, const Image8& img);

/// The T x T pixel tiles of a width x height image, row-major (the tile grid
/// of the viewers and of the encoded image tiles).
struct TileRect {
    int x, y, w, h;
};
std::vector<TileRect> tile_rects(int width, int height, int T);

/// Render tiles of an overview layer.
std::vector<std::pair<RasterWindow, std::string>> render_overview_tiles(const Context& c,
                                                                         const std::vector<uint32_t>& rgb,
                                                                         const std::vector<uint8_t>* include,
                                                                         const RasterWindow& win, int radius);

// --- dataset_report.cpp / segmentation_report.cpp ---------------------------

/// Rendered sections, assembled into a single page by generate_report().
struct ReportSections {
    std::vector<std::pair<std::string, std::string>> rows;
    std::vector<Warning> warnings;
    std::string overview, artifacts, confidence, clusters, genes;
    std::string maps, distributions, convergence, manifold;
};
ReportSections dataset_report_sections(Context& c, const std::vector<Inset>& insets);

/// SVG of the noise-model histogram with the fitted components ("" without data).
std::string noise_model_chart(const Context& c);

/// Interactive one-dot-per-gene manifold of the NCV embedding ("" without a
/// report embedding). One canvas with NCV/cluster colouring, hover/tap
/// tooltips, wheel/pinch zoom, drag-pan and reset; data stay in a compact
/// inline JSON payload.
std::string gene_manifold_figure(const Context& c);

ReportSections segmentation_report_sections(Context& c);

} // namespace baysor::report
