#pragma once

#include <string>
#include <stdexcept>
#include <limits>
#include <utility>
#include <vector>

namespace baysor {

enum class PriorInputType {
    None,
    Column,
    Image,
    Boundary
};

enum class ClusterMethod {
    None,
    Mrf,
    Louvain,
    Leiden
};

/// Built-in gene filter of `run` (algo-v2): hides genes from the segmentation
/// model as NA, like an NA-only `--gene-map`. Two independent filters can be
/// enabled together; a gene is kept only if every enabled filter keeps it.
///
/// `gene_filter_per_cluster` (`--gene-filter-per-cluster`): top genes per
/// first-pass molecule cluster (with the depth cap), `0` off and
/// gene_filter_per_cluster_auto for the automatic default.
constexpr int gene_filter_per_cluster_auto = -1;

/// Panels of at least this many genes get the per-cluster filter under `auto`.
constexpr int gene_filter_auto_min_genes = 1000;

/// Top genes per cluster that `auto` selects on panels of at least
/// gene_filter_auto_min_genes genes.
constexpr int gene_filter_auto_top_genes = 100;

/// Parse `--gene-filter-per-cluster` / config `gene_filter_per_cluster`:
/// `auto` (or an empty value) or a non-negative gene count (`0` = off).
int parse_gene_filter_per_cluster(const std::string& value);
std::string gene_filter_per_cluster_to_string(int value);

struct GeneFilterOptions {
    int per_cluster = gene_filter_per_cluster_auto;  ///< top genes per first-pass cluster; auto = -1, 0 = off
    int top_n = 0;               ///< keep the top_n genes with most molecules (0 = off)
    int min_molecules = 10;      ///< floor: genes with fewer molecules are NA
    double cell_target = 50.0;   ///< per-cluster cap clip(1 - target / m_cell, 10 %, 70 %)
    int seed = 0;                ///< per-cluster: first-pass clustering seed
};

struct MoleculeInputOptions {
    std::string x_col = "x";
    std::string y_col = "y";
    std::string z_col = "z";
    std::string gene_col = "gene";
    std::string qv_col = "qv";
    bool force_2d = false;
    int min_molecules_per_gene = 1;
    std::string exclude_genes;       // comma-separated, supports regex (e.g. "Blank*,MALAT1")
    int min_molecules_per_cell = 0;
    int confidence_nn_id = 0;
    double min_qv = -1.0;
    double x_min = -std::numeric_limits<double>::infinity();
    double x_max =  std::numeric_limits<double>::infinity();
    double y_min = -std::numeric_limits<double>::infinity();
    double y_max =  std::numeric_limits<double>::infinity();
    double z_min = -std::numeric_limits<double>::infinity();
    double z_max =  std::numeric_limits<double>::infinity();
    /// Micrometres per input coordinate unit, applied to x and y on loading
    /// (`--coordinate-scale`, config `coordinate_scale`; CosMx pixel exports).
    /// Coordinate bounds (`--x-min`, ...) are in the scaled units.
    double coordinate_scale = 1.0;
    /// Multiplier for z only (e.g. micrometres per vendor z-plane index).
    double z_coordinate_scale = 1.0;
    /// Drop invalid input rows and continue instead of stopping when too many
    /// rows are broken (`--ignore-input-errors`, config `ignore_input_errors`).
    bool ignore_input_errors = false;
    /// Experimental gene map (`--gene-map`, config `gene_map`): relabels genes
    /// for the segmentation model only, see data_loading/gene_map.h. Empty: off.
    std::string gene_map;
    /// Built-in gene filter (algo-v2, `--gene-filter-*`, config
    /// `gene_filter_*`); off whenever `gene_map` is set.
    GeneFilterOptions gene_filter;
};

struct PriorInputOptions {
    PriorInputType type = PriorInputType::None;
    std::string path;
    std::string column_name;
    std::string unassigned_label = "0";
    /// For a column prior: a column whose value makes the cell ids unique
    /// (CosMx numbers cells within each field of view). Labels become
    /// "<fov>_<cell>"; the unassigned label is compared before combining.
    std::string fov_column;
    int min_molecules_per_segment = 0;
    bool estimate_scale_from_prior = true;
};

struct SegmentationOptions {
    double scale = -1.0;
    std::string scale_std = "25%";
    ClusterMethod cluster_method = ClusterMethod::Mrf;
    int n_clusters = 0;
    double cluster_resolution = 1.0;
    int cluster_graph_k = 15;
    int cluster_n_dims = 20;
    int cluster_basis_sample_size = 100000;
    /// cluster_method=mrf (algo-v2): raise the MRF neighbour weight to
    /// mrf_weight_per_k * n_clusters / d̄ (d̄: mean confidence-weighted
    /// neighbour weight) when that exceeds 1; 0 = the fixed weight 1.
    double mrf_weight_per_k = 1.0;
    /// cluster_method=mrf (algo-v2): damped mean-field E-step, the share of
    /// the previous probabilities kept per iteration, in [0, 1); 0 = off.
    double mrf_damping = 0.5;
    double prior_segmentation_confidence = 0.2;
    int iters = 500;      ///< iterations; with iters_auto, the cap
    bool iters_auto = true;  ///< default: stop at a plateau of the loop (at most `iters`)
    int n_cells_init = 0;
    bool expected_counts = true;  ///< also write the expected-count matrix (layer `expected`)
    std::string nuclei_genes;
    std::string cyto_genes;
};

/// `--iters` / `[segmentation] iters`: a number of iterations, `auto` (stop at
/// a plateau of the segmentation loop, at most 500 iterations) or `auto:N` (at
/// most N). Sets `iters` and `iters_auto`; throws std::invalid_argument.
void parse_iters_spec(const std::string& spec, SegmentationOptions& seg);
/// The inverse of parse_iters_spec: "500", "auto" or "auto:800".
std::string iters_spec_string(const SegmentationOptions& seg);

ClusterMethod parse_cluster_method(const std::string& method);
std::string cluster_method_to_string(ClusterMethod method);
int default_cluster_count(ClusterMethod method);

struct PlottingOptions {
    int gene_composition_neighborhood = 0;
    int min_pixels_per_cell = 15;
    int max_plot_size = 3000;
    int max_z_slices = 10;  ///< z-layers for 3D polygons; larger z-stacks are binned
    std::string ncv_method = "ri";
    /// Stain images shown in the HTML reports: (name, TIFF path) pairs from
    /// `--image NAME=PATH` or the [plotting.images] config section.
    std::vector<std::pair<std::string, std::string>> images;
    double image_pixel_size = 0.0;  ///< micrometres per image pixel (required with images)
    double image_origin_x = 0.0;    ///< x of the image corner (pixel (0, 0)), micrometres
    double image_origin_y = 0.0;    ///< y of the image corner, micrometres
};

/// Thresholds for the per-cell `qc_flags` output column. All flags are
/// computed from statistics Baysor already produces, so they never change
/// segmentation. `[qc]` in the config file overrides any of these.
struct QcOptions {
    /// `fragment_prior`: the cell's dominant prior label must supply at least
    /// this share of the cell's molecules ...
    double prior_dominant_frac = 0.5;
    /// ... and the cell must hold less than this share of that label's
    /// molecules.
    double prior_split_share = 0.5;
    /// `fragment_unstable`: avg_assignment_confidence below this value.
    double unstable_confidence = 0.7;
    /// `merged_prior`: two or more prior labels each supply at least this
    /// share of the cell's molecules.
    double prior_merge_frac = 0.2;
    /// `admixed`: the second most frequent molecule cluster holds at least
    /// this share of the cell's molecules ...
    double admixed_cluster_frac = 0.3;
    /// ... and at least this many molecules.
    int admixed_min_molecules = 10;
    /// Separator used to join flag names in the `qc_flags` column.
    std::string separator = ";";
};

/// True when every `[qc]` option is still at its default value. The params
/// dump only writes the `[qc]` section for non-default options so runs that do
/// not configure QC keep byte-identical output.
bool qc_options_are_default(const QcOptions& opts);

struct RunOptions {
    MoleculeInputOptions molecules;
    PriorInputOptions prior;
    SegmentationOptions segmentation;
    PlottingOptions plotting;
    QcOptions qc;
    int threads = 0;  ///< thread-pool size; 0 = OMP_NUM_THREADS or physical cores
};

/// Parse scale_std: "25%" relative to scale, or absolute number like "5.0"
double parse_scale_std(const std::string& scale_std, double scale);

/// Fill in default parameter values derived from min_molecules_per_cell.
/// Throws if required info not available.
int default_param_value(const std::string& param, int min_molecules_per_cell,
                        int n_molecules = -1, int n_genes = -1);

/// Fill in zero-valued derived options from min_molecules_per_cell
void fill_and_check_molecule_input_options(MoleculeInputOptions& opts);
void fill_and_check_prior_input_options(PriorInputOptions& opts, int min_molecules_per_cell);
/// Throws std::runtime_error for out-of-range segmentation options
/// (mrf_weight_per_k < 0, mrf_damping outside [0, 1)).
void check_segmentation_options(const SegmentationOptions& opts);
/// Throws std::runtime_error for out-of-range gene-filter options.
void check_gene_filter_options(const GeneFilterOptions& opts);

/// Fill plotting defaults
void fill_and_check_plotting_options(PlottingOptions& opts, int min_molecules_per_cell,
                                     int n_genes = -1);

/// Load RunOptions from a TOML file. Missing keys retain defaults.
/// Unknown sections/keys are warned about; with `strict` they are an error.
RunOptions load_config(const std::string& path, bool strict = false);
/// The same, starting from `base` instead of the defaults: keys missing from
/// the file keep the values of `base` (platform presets, see platform.h).
RunOptions load_config(const std::string& path, bool strict, const RunOptions& base);

/// The TOML dump of RunOptions written by save_params_toml.
std::string params_toml_string(const RunOptions& opts, const std::string& cli_cmd);

/// Serialize RunOptions to a TOML dump file (like Julia's segmentation_params.dump.toml).
/// cli_cmd is the full CLI invocation string recorded as a comment.
void save_params_toml(const RunOptions& opts, const std::string& cli_cmd,
                      const std::string& path);

} // namespace baysor
