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
#include "baysor/reporting/qc_flags.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/utils/options.h"

#include <Eigen/Dense>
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

/// Stain image specs from the plotting options (`--image`, `[plotting]`
/// image keys). Throws std::invalid_argument when images are given without a
/// positive pixel size.
std::vector<StainImageSpec> stain_specs_from_options(const PlottingOptions& opts);

} // namespace baysor
