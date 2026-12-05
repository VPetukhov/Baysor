#pragma once

// Offline, self-contained HTML reports of `baysor preview` and
// `baysor run --plot`:
//
// - the dataset report: a pan/zoom overview of the whole dataset coloured by
//   neighbourhood composition (NCV), zoomed insets with optional stain
//   overlays (and segmentation polygons after `run`), and views that reveal
//   artifacts (density, tile seams, z, per-gene maps, noise);
// - the segmentation QC report (run only): a summary with automatic
//   warnings, spatial QC heatmaps, a gallery of insets at random and worst
//   spots, distributions and convergence.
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

/// Pixel budgets of the reports. The defaults bound each report to roughly
/// 30 MB on any slide size (the Reports page).
struct ReportSettings {
    double overview_min_um_per_px = 0.5;  ///< finest overview resolution
    double overview_max_mpx = 6.0;        ///< overview pixel budget (megapixels)
    int overview_max_side = 8192;         ///< longer overview side, pixels
    int overview_tile = 1024;             ///< overview tile size, pixels
    double stain_overview_max_mpx = 4.0;  ///< per stain overview budget (JPEG)
    int n_dataset_insets = 9;
    int n_random_qc_insets = 4;
    int inset_px = 640;                   ///< inset side, pixels
    double inset_target_molecules = 25000;///< sets the inset side from the tissue density
    double inset_min_um = 40, inset_max_um = 250;
    int n_gene_maps = 12;
    double map_max_mpx = 2.0;             ///< smoothed maps: pixel budget per layer (megapixels)
    double small_map_max_mpx = 1.0;       ///< gene / cluster maps: pixel budget per layer
    int map_tile = 1024;                  ///< smoothed maps: tile size, pixels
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
    /// A streaming source of the cell outlines: called once with the windows
    /// the report draws magnified (the dataset and QC insets) and fills `out`
    /// with only the outlines that intersect them. A chunked run sets it so
    /// that a 1.8 M-cell piece does not materialise every outline; `polygons`
    /// then stays null.
    std::function<void(const std::vector<BBox>&, PolygonCollection&)> polygon_loader;
    const Eigen::MatrixXd* cell_stats = nullptr;
    const std::vector<std::string>* cell_stat_names = nullptr;
    const std::vector<std::unordered_map<int, int>>* n_components_trace = nullptr;
    const BmmStabilityStats* stability = nullptr;  ///< end-of-run loop stability
    const ClusteringResult* clustering = nullptr;
    const NcvReportEmbedding* ncv_report = nullptr;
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
    std::string dataset_html;
    std::string segmentation_html;  ///< empty unless requested
    double stain_seconds = 0.0;     ///< time spent reading stain images
    double total_seconds = 0.0;
};

/// Build the dataset report and, if `with_segmentation_report` (requires
/// the run fields), the segmentation QC report. Stain images are read once
/// for both. Throws std::invalid_argument without molecule data and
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
    std::string segmentation_report;  ///< links relative to the report ("": none)
    std::string dataset_report;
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
