#pragma once

#include <cstdint>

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

/// The order in which `baysor run` processes the molecules (`--molecule-order`,
/// config `molecule_order`). It never changes the order of the outputs: every
/// per-molecule output is written in the input row order.
enum class MoleculeOrder {
    /// Morton order of a grid of x/y cells (default): spatially close molecules
    /// become close in memory, which makes every stage faster on inputs that
    /// are not stored in a spatial order (e.g. Atera's gene-sorted tiles).
    Spatial,
    /// The row order of the input table (the order of all versions before the
    /// spatial order was introduced; byte-identical results).
    Input
};

/// `--molecule-order` / config `molecule_order`: "spatial" or "input"
/// (case-insensitive). Throws std::runtime_error on any other value.
MoleculeOrder parse_molecule_order(const std::string& value);
std::string molecule_order_to_string(MoleculeOrder order);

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
    /// Order in which the pipeline processes the loaded molecules
    /// (`--molecule-order`, config `molecule_order`). Outputs stay in the
    /// input row order either way.
    MoleculeOrder molecule_order = MoleculeOrder::Spatial;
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
/// `n_molecules` is 64-bit: derived counts are computed in 64 bits and
/// clamped to int where the option itself is 32-bit (cell counts; a run cannot
/// have more than 2^31 cells).
int default_param_value(const std::string& param, int min_molecules_per_cell,
                        std::int64_t n_molecules = -1, int n_genes = -1);

/// Fill in zero-valued derived options from min_molecules_per_cell
void fill_and_check_molecule_input_options(MoleculeInputOptions& opts);
void fill_and_check_prior_input_options(PriorInputOptions& opts, int min_molecules_per_cell);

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
