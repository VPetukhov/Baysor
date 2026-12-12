#pragma once

// Offline, self-contained HTML reports of `baysor preview` and
// `baysor run --plot`:
//
// One page with a merged Summary and tabs: Segmentation Statistics
// (distributions, convergence, artifacts), Dataset Report (overview and its
// stain/outline insets, cluster and gene maps, NCV manifold), and QC maps
// (run only, no insets). Preview omits views that need a segmentation.
//
// All images are rendered here and inlined as PNG data URIs; charts are
// inline SVG; the small viewer script is inlined too. Report sizes are
// bounded by fixed pixel budgets (ReportSettings), not by the number of
// molecules. See the Reports page.

#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/molecule_clustering.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/reporting/color_utils.h"
#include "baysor/reporting/gene_structure.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/utils/options.h"

#include <Eigen/Dense>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace baysor {

/// Pixel budgets of the report (the Reports page).
struct ReportSettings {
    double overview_min_um_per_px = 0.5;  ///< finest overview resolution
    double overview_max_mpx = 6.0;        ///< overview pixel budget (megapixels)
    int overview_max_side = 8192;         ///< longer overview side, pixels
    int overview_tile = 1024;             ///< overview tile size, pixels
    double stain_overview_max_mpx = 4.0;  ///< per stain overview budget (JPEG)
    int n_dataset_insets = 9;
    int inset_px = 640;                   ///< inset side, pixels
    double inset_target_molecules = 25000;///< sets the inset side from the tissue density
    double inset_min_um = 40, inset_max_um = 250;
    int n_gene_maps = 12;
    double map_max_mpx = 2.0;             ///< smoothed maps: pixel budget per layer (megapixels)
    double small_map_max_mpx = 1.0;       ///< gene / cluster maps: pixel budget per layer
    int map_tile = 1024;                  ///< smoothed maps: tile size, pixels
};

/// The most molecules one inset window draws when the report's own molecules
/// are a sample (see `ReportInputs::inset_molecule_loader`). A denser window
/// keeps the first rows of the stream and its caption says "N of M
/// molecules drawn"; 400 k rows are about one molecule per pixel of a 640 px
/// inset. Together with the default 9 insets this bounds the block at about
/// 90 MiB (rows, colours and the window index).
inline constexpr std::int64_t kInsetWindowMoleculeCap = 400'000;

/// The molecules of one inset window, when the report's data is a sample:
/// every core molecule inside the window, counted for the caption. `drawn`
/// is the number kept for the raster (the window is `molecules` when the cap
/// is not hit).
struct InsetWindowStats {
    std::int64_t molecules = 0;  ///< all core molecules inside the window
    std::int64_t drawn = 0;      ///< molecules inside the window kept for the raster
    std::int64_t noise = 0;      ///< of `molecules`, assigned to no cell
    std::vector<std::int64_t> gene_counts;     ///< index 0 = report gene 1
    std::vector<std::int64_t> cluster_counts;  ///< index 0 = molecule cluster 1
};

/// The rows the dataset insets draw when the report's own molecules are a
/// sample (a chunked piece cut into several chunks). The maps, the overview,
/// the charts and the NCV manifold keep the sample; only the insets read every
/// molecule of their windows from the run's molecule table (or, for a legacy
/// output, from the chunk store) again.
struct InsetMolecules {
    std::vector<double> x, y;                ///< positions of the kept rows
    std::vector<std::uint32_t> ncv_rgb;      ///< 0xRRGGBB; empty = no NCV colour
    std::vector<std::uint32_t> cluster_rgb;  ///< 0xRRGGBB; empty = no cluster colour
    /// One entry per requested window, in the request's order.
    std::vector<InsetWindowStats> windows;
};

/// Everything the reports can show. Pointers that are null (or point to
/// empty vectors) switch the corresponding views off; `preview` sets only
/// the first block.
struct ReportInputs {
    const MoleculeData* data = nullptr;              ///< required; confidence must be filled
    const std::vector<std::string>* ncv_color = nullptr;
    const std::vector<double>* edge_lengths = nullptr;
    const NoiseFitResult* noise = nullptr;
    int confidence_nn_id = 0;
    const GeneStructureEmbedding* gene_structure = nullptr;
    std::string input_path;
    std::string command;

    // run --plot
    const std::vector<int>* assignment = nullptr;
    const std::vector<int>* molecule_clusters = nullptr;
    const std::vector<double>* assignment_confidence = nullptr;
    const PolygonCollection* polygons = nullptr;
    PolygonStyle polygon_style = PolygonStyle::Smooth;  ///< for outlines the report draws itself
    /// A streaming source of the cell outlines: called once with the windows
    /// the report draws magnified (the dataset and QC insets) and fills `out`
    /// with only the outlines that intersect them. A chunked run sets it so
    /// that a 1.8 M-cell piece does not materialise every outline; `polygons`
    /// then stays null.
    std::function<void(const std::vector<BBox>&, PolygonCollection&)> polygon_loader;
    /// A streaming source of the inset molecules: called once with the exact
    /// windows the report draws magnified and the same windows widened by the
    /// raster's disc radius (a dot on the edge is drawn whole), and fills `out`
    /// with every molecule inside them. A sampled chunked report sets it, so
    /// that its insets draw all molecules of their windows even though its
    /// `data` is one row in K; `molecule_weight` and `total_molecules` then
    /// stay the same for the maps. The captions count the exact windows.
    std::function<void(const std::vector<BBox>& windows, const std::vector<BBox>& drawn,
                       InsetMolecules& out)> inset_molecule_loader;
    const Eigen::MatrixXd* cell_stats = nullptr;
    const std::vector<std::string>* cell_stat_names = nullptr;
    const std::vector<std::unordered_map<int, int>>* n_components_trace = nullptr;
    const BmmStabilityStats* stability = nullptr;  ///< end-of-run loop stability
    const ClusteringResult* clustering = nullptr;
    const NcvReportEmbedding* ncv_report = nullptr;
    /// The NCV colours are the fast ones (`--ncv-method fast`): there is no
    /// molecule UMAP, so the NCV manifold section only points to `full`.
    bool ncv_fast = false;
    const PriorInputOptions* prior = nullptr;
    double scale = 0.0;
    std::string scale_std;
    int min_molecules_per_cell = 0;
    const QcFlagSummary* qc_flags = nullptr;         ///< counts of the qc_flags column

    std::vector<StainImageSpec> stains;
    ReportSettings settings;

    /// Chunked/split reports are built from a sample of the molecules, one
    /// chunk at a time. `molecule_weight` is the number of real molecules one
    /// report row stands for (1 for a monolith or a one-chunk report), and
    /// `total_molecules` is the run's exact core-molecule count (0: the rows
    /// of `data`). Densities and displayed counts are scaled by the weight.
    double molecule_weight = 1.0;
    std::int64_t total_molecules = 0;
    /// Extra HTML (the split-run schematic and summary) inserted before the
    /// end of the main element of both reports.
    std::string extra_sections_html;
    /// Draw `polygons` for 3D data instead of recomputing the projected
    /// outlines from the (sampled) molecules.
    bool prefer_polygons = false;
};

struct ReportOutputs {
    std::string html;               ///< one self-contained page
    double stain_seconds = 0.0;     ///< time spent reading stain images
    double total_seconds = 0.0;
};

/// Build one tabbed report, with segmentation views when
/// `with_segmentation_report` and the run fields are present. Stain images
/// are read once. Throws std::invalid_argument without molecule data and
/// std::runtime_error when a stain image cannot be read.
ReportOutputs generate_reports(const ReportInputs& inputs, bool with_segmentation_report);

/// One component of a split run, for its row in the overview report.
struct ComponentReportRow {
    int id = 0;
    std::int64_t n_molecules = 0;
    int n_genes = 0;
    int n_cells = 0;
    std::int64_t first_cell = 0;  ///< cell numbers of the merged outputs
    std::int64_t last_cell = 0;
    double scale = 0;
    int n_iters = 0;
    double seconds = 0;
    std::string status;
    std::string report;  ///< link relative to the overview ("": none)
};

struct ComponentsReportInputs {
    std::string schematic_png_uri;  ///< the component map (png_data_uri)
    std::vector<ComponentReportRow> rows;
    std::vector<std::string> notes;  ///< shown as warnings
    std::string input_path;
    std::string command;
};

/// Top-level report of a run split into tissue pieces: the map of the
/// components with their ids, a table of the components and links to their
/// own reports. Needs no molecule data.
std::string components_report_html(const ComponentsReportInputs& inputs);

/// Stain image specs from the plotting options (`--image`, `[plotting]`
/// image keys). Throws std::invalid_argument when images are given without a
/// positive pixel size.
std::vector<StainImageSpec> stain_specs_from_options(const PlottingOptions& opts);

} // namespace baysor
