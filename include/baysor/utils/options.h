#pragma once

#include <cstdint>

#include <functional>
#include <map>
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
    /// (config `[molecules] coordinate_scale` only, no CLI flag; CosMx pixel
    /// exports). Coordinate bounds (`--x-min`, ...) are in the scaled units.
    double coordinate_scale = 1.0;
    /// Multiplier for z only (e.g. micrometres per vendor z-plane index);
    /// config `[molecules] z_coordinate_scale` only, no CLI flag.
    double z_coordinate_scale = 1.0;
    /// Drop invalid input rows and continue instead of stopping when too many
    /// rows are broken (`--ignore-input-errors`, config `ignore_input_errors`).
    bool ignore_input_errors = false;
    /// Record the 1-based input row of every kept molecule in
    /// MoleculeData::input_row (tests and the chunk store; not an option of
    /// the parameter dump).
    bool record_input_rows = false;
    /// Extra row filter on the (scaled) x and y, applied with the coordinate
    /// bounds by every reader: a row is kept only when it returns true. Set by
    /// a split run to load one tissue piece (component); empty = keep all.
    /// Not a parameter: it is not written to the parameter dump.
    std::function<bool(double x, double y)> keep_xy;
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
    /// Global parameters to inject instead of estimating them (`--global-params`,
    /// [segmentation] global_params). Empty = estimate everything.
    std::string global_params;
    /// Write the estimated (or injected) global parameters here
    /// (`--save-global-params`, [segmentation] save_global_params). Empty = no file.
    std::string save_global_params;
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

/// `[prior] type` and the params dump: "none", "column", "image", "boundary".
const char* to_string(PriorInputType type);
/// The type named by `name` (case-insensitive; empty and "none" are
/// PriorInputType::None). Throws std::invalid_argument for any other name.
PriorInputType parse_prior_type(const std::string& name);

struct PlottingOptions {
    int gene_composition_neighborhood = 0;
    int min_pixels_per_cell = 15;
    int max_plot_size = 3000;
    int max_z_slices = 10;  ///< z-layers for 3D polygons; larger z-stacks are binned
    std::string polygon_style = "legacy";  ///< smooth | compact | strict | legacy cell polygons
    /// NCV colours: "fast" (gene colours averaged over the molecule graph),
    /// "full" (per-molecule NCVs and a molecule UMAP) or "no" (no colours;
    /// `--skip-ncv-color`). See check_ncv_method().
    std::string ncv_method = "fast";
    /// Stain images shown in the HTML reports: (name, TIFF path) pairs from
    /// `--image NAME=PATH` (CLI only, no config section).
    std::vector<std::pair<std::string, std::string>> images;
    double image_pixel_size = 0.0;  ///< micrometres per image pixel (required with images)
    double image_origin_x = 0.0;    ///< x of the image corner (pixel (0, 0)), micrometres
    double image_origin_y = 0.0;    ///< y of the image corner, micrometres
};

/// Thresholds for the per-cell `qc_flags` output column. All flags are
/// computed from statistics Baysor already produces, so they never change
/// segmentation. The values are fixed: the flags are computed after the run
/// from the molecule table and the cell statistics, so a different threshold
/// is a post-processing recipe (see docs/output_files.md) rather than an
/// option.
inline constexpr double kQcPriorDominantFrac = 0.5;
inline constexpr double kQcPriorSplitShare = 0.5;
/// `fragment_unstable`: avg_assignment_confidence below this value.
inline constexpr double kQcUnstableConfidence = 0.7;
/// `merged_prior`: two or more prior labels each supply at least this
/// share of the cell's molecules.
inline constexpr double kQcPriorMergeFrac = 0.2;
/// `admixed`: the second most frequent molecule cluster holds at least
/// this share of the cell's molecules ...
inline constexpr double kQcAdmixedClusterFrac = 0.3;
/// ... and at least this many molecules.
inline constexpr int kQcAdmixedMinMolecules = 10;
/// Separator used to join flag names in the `qc_flags` column.
inline constexpr const char* kQcSeparator = ";";

/// Detection of disconnected tissue pieces before loading (`[components]` in
/// the config; see data_loading/components.h).
struct ComponentOptions {
    bool detect = true;    ///< `--no-components` / `detect = false` turns it off
    double gap = 150.0;    ///< `--component-gap`: pieces closer than this are one component
    bool mask = true;      ///< `--no-component-mask` / `mask = false` turns the tissue mask off
};

/// True when every `[components]` option is still at its default value (the
/// params dump writes the section only otherwise).
bool component_options_are_default(const ComponentOptions& opts);

/// Chunks of a tissue piece that is larger than the molecule budget
/// (`[chunks]` in the config; see data_loading/chunks.h).
struct ChunkOptions {
    bool enabled = true;              ///< `--no-chunks` / `enabled = false`
    /// The primary control: the memory limit of one chunk in bytes
    /// (`--memory-limit`, `[chunks] memory_limit`). The chunk row cap and the
    /// core cap are derived from it; 6 GiB by default, a fixed plan that fits a
    /// 16 GB machine with headroom.
    std::int64_t memory_limit = std::int64_t{6} * 1024 * 1024 * 1024;
    /// Molecules in a chunk core (T); 0 = derived from `memory_limit`
    /// (`chunk_core_cap()`). An explicit `--chunk-size` overrides the derived
    /// core cap, but never the memory limit's cap on core + halo.
    std::int64_t molecules = 0;
    /// The soft target size of a chunk core as a fraction of the core cap
    /// (`--chunk-target`, `[chunks] target`): the plan aims below the cap so
    /// the seams can move mass up to the cap. 0.9 by default; 1.0 targets the
    /// cap and gives the minimal chunk count.
    double target = 0.9;
    /// Plan the minimal number of chunks with the exact balance of C3b
    /// (`--chunk-exact-balance`): every chunk core is at most the derived core
    /// cap and the piece gets ceil(mass / core_cap) chunks. A chunk whose
    /// actual halo still exceeds the memory cap is split anyway.
    bool exact_balance = false;
    /// Scratch directory of the store; empty = <output>/chunks.
    std::string scratch;
    bool keep_scratch = false;        ///< `--keep-scratch`
    /// Halo size h in coordinate units; <= 0 = 6 x scale.
    double halo = -1.0;
    /// Snap every eligible prior cell whole into one chunk (`--no-chunk-prior-cells`
    /// sets false). On by default; without a column prior nothing changes.
    bool prior_cells = true;
    /// The cut step: "seam" (the default, the edge-weight seam planner) or
    /// "shape" (the straight shape-planned cut, S2).
    std::string planner = "seam";
    /// Chunks of one piece share their fitted parameters (recorded in the
    /// store; the fits are a later task).
    bool shared_parameters = true;
    /// Developer switch: write the store and continue the monolith run.
    bool run_monolith = false;
    /// Developer switch: one chunk per tissue piece, whatever the budget says
    /// (the chunk machinery on a single block, which must reproduce the
    /// monolith's parameters bitwise).
    bool force_single = false;
};

/// True when every `[chunks]` option is still at its default value.
bool chunk_options_are_default(const ChunkOptions& opts);

struct RunOptions {
    MoleculeInputOptions molecules;
    PriorInputOptions prior;
    SegmentationOptions segmentation;
    PlottingOptions plotting;
    ComponentOptions components;
    ChunkOptions chunks;
    int threads = 0;  ///< thread-pool size; 0 = OMP_NUM_THREADS or physical cores
};

/// Parse a memory size: a plain number is GiB (e.g. "6"), and the suffixes
/// B, K/KiB, M/MiB, G/GiB, T/TiB scale a decimal number (e.g. "6G", "512MiB").
/// Throws std::invalid_argument on a malformed or non-positive value.
std::int64_t parse_memory_size(const std::string& text, const std::string& option);

/// The resolved core cap of the chunk plan: `--chunk-size` when given,
/// otherwise the memory limit's row cap divided by the halo reserve.
std::int64_t chunk_core_cap_from_options(const ChunkOptions& opts);

/// Parse scale_std: "25%" relative to scale, or absolute number like "5.0"
double parse_scale_std(const std::string& scale_std, double scale);

/// Upper bound on the genes-driven part of the automatic NCV neighbourhood
/// (`n_genes / 10`). Panels above 4,000 genes therefore default to k = 400;
/// a larger `min_molecules_per_cell` still wins, and an explicit k is never
/// capped.
inline constexpr int kNcvMaxAutoNeighbors = 400;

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
/// `--ncv-method` / `[plotting] ncv_method`: "fast", "full" or "no". Throws
/// std::runtime_error otherwise; the Julia NCV methods "ri", "dense" and
/// "sparse" get their own message.
void check_ncv_method(const std::string& method);

void fill_and_check_plotting_options(PlottingOptions& opts, int min_molecules_per_cell,
                                     int n_genes = -1);

/// Load RunOptions from a TOML file. Missing keys retain defaults. Unknown
/// sections and keys are an error (with a did-you-mean suggestion).
RunOptions load_config(const std::string& path);
/// The same, starting from `base` instead of the defaults: keys missing from
/// the file keep the values of `base` (platform presets, see platform.h).
RunOptions load_config(const std::string& path, const RunOptions& base);

/// The TOML dump of RunOptions written by save_params_toml.
std::string params_toml_string(const RunOptions& opts, const std::string& cli_cmd);

/// Serialize RunOptions to a TOML dump file (like Julia's segmentation_params.dump.toml).
/// cli_cmd is the full CLI invocation string recorded as a comment.
void save_params_toml(const RunOptions& opts, const std::string& cli_cmd,
                      const std::string& path);

/// The `[section]` and `key = value` lines of a flat TOML file or of a
/// parameter dump, as "section.key" -> raw value (a key before any section
/// header keeps its bare name). Comments and blank lines are skipped.
std::map<std::string, std::string> parse_section_values(const std::string& text);

} // namespace baysor
