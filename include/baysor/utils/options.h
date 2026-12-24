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

/// `min_molecules_per_cell` of `-m auto` (the default): the run estimates -m
/// from the data once the scale is known (data_loading/min_molecules.h). Any
/// positive value is an explicit -m.
inline constexpr int kMinMoleculesAuto = -1;

inline bool is_auto_min_molecules(int min_molecules_per_cell) {
    return min_molecules_per_cell == kMinMoleculesAuto;
}

struct MoleculeInputOptions {
    std::string x_col = "x";
    std::string y_col = "y";
    std::string z_col = "z";
    std::string gene_col = "gene";
    std::string qv_col = "qv";
    bool force_2d = false;
    int min_molecules_per_gene = 1;
    std::string exclude_genes;       // comma-separated, supports regex (e.g. "Blank*,MALAT1")
    int min_molecules_per_cell = kMinMoleculesAuto;  ///< -m; kMinMoleculesAuto = "auto"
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
    /// cluster_method=mrf: floor of the MRF neighbour weight. The weight is
    /// always max(mrf_weight, kMrfWeightPerCluster * n_clusters / d̄) with the
    /// damped E-step; there is no switch back to the fixed weight.
    double mrf_weight = 1.0;
    double prior_segmentation_confidence = 0.2;
    int iters = 500;      ///< iterations; with iters_auto, the cap
    bool iters_auto = true;  ///< default: stop at a plateau of the loop (at most `iters`)
    int n_cells_init = 0;
    bool expected_counts = true;  ///< also write the expected-count matrix (layer `expected`)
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
    int max_z_slices = 10;  ///< z-layers for 3D polygons; larger z-stacks are binned
    std::string polygon_style = "compact";  ///< compact | strict cell polygons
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

/// Detection of disconnected tissue sections before loading (`[sections]` in
/// the config; see data_loading/sections.h).
struct SectionOptions {
    bool independent = true;    ///< `--no-independent-sections` / `[sections] independent = false` turns it off
    double gap = 150.0;    ///< `[sections] gap` (config only): tissue bins closer than this are one section
};

/// True when every `[sections]` option is still at its default value (the
/// params dump writes the section only otherwise).
bool section_options_are_default(const SectionOptions& opts);

/// Chunks of a tissue section that is larger than the molecule budget
/// (`[chunks]` in the config; see chunked/chunks.h).
struct ChunkOptions {
    /// The primary control: the memory limit of one chunk in bytes
    /// (`--memory-limit`, `[chunks] memory_limit`). The chunk row cap and the
    /// core cap are derived from it; 6 GiB by default, a fixed plan that fits a
    /// 16 GB machine with headroom.
    std::int64_t memory_limit = std::int64_t{6} * 1024 * 1024 * 1024;
    /// Molecules in a chunk core, the hard core cap; 0 = derived from
    /// `memory_limit` (`chunk_core_cap()`). `[chunks] molecules` is a config
    /// key only (no CLI flag); an explicit value overrides the derived core
    /// cap, but never the memory limit's cap on core + halo.
    std::int64_t molecules = 0;
    /// Scratch directory of the store from `--chunk-scratch` (CLI only, no
    /// config key); empty = <output>/chunks.
    std::string scratch;
    bool keep_scratch = false;        ///< `--keep-scratch`
    /// Halo size h in coordinate units; <= 0 = 6 x scale. `[chunks] halo`, config only.
    double halo = -1.0;
};

struct RunOptions {
    MoleculeInputOptions molecules;
    PriorInputOptions prior;
    SegmentationOptions segmentation;
    PlottingOptions plotting;
    SectionOptions sections;
    ChunkOptions chunks;
    int threads = 0;  ///< thread-pool size; 0 = OMP_NUM_THREADS or physical cores
};

/// Parse a memory size: a plain number is GiB (e.g. "6"), and the suffixes
/// B, K/KiB, M/MiB, G/GiB, T/TiB scale a decimal number (e.g. "6G", "512MiB").
/// Throws std::invalid_argument on a malformed or non-positive value.
std::int64_t parse_memory_size(const std::string& text, const std::string& option);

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

/// Fill in zero-valued derived options from min_molecules_per_cell. With
/// `-m auto` the derived values stay unset until the estimate
/// (apply_min_molecules in data_loading/min_molecules.h) fills them.
void fill_and_check_molecule_input_options(MoleculeInputOptions& opts);
void fill_and_check_prior_input_options(PriorInputOptions& opts, int min_molecules_per_cell);
/// Throws std::runtime_error for out-of-range segmentation options (mrf_weight < 0).
void check_segmentation_options(const SegmentationOptions& opts);
/// Throws std::runtime_error for out-of-range gene-filter options.
void check_gene_filter_options(const GeneFilterOptions& opts);

/// `--ncv-method` / `[plotting] ncv_method`: "fast", "full" or "no". Throws
/// std::runtime_error otherwise; the Julia NCV methods "ri", "dense" and
/// "sparse" get their own message.
void check_ncv_method(const std::string& method);

/// Fill plotting defaults and check the plotting options (check_ncv_method
/// among them).
void fill_and_check_plotting_options(PlottingOptions& opts, int min_molecules_per_cell,
                                     int n_genes = -1);

/// The checks of fill_and_check_plotting_options alone (ncv_method,
/// max_z_slices, polygon_style): `-m auto` runs them before its estimate and
/// fills the defaults after it.
void check_plotting_options(const PlottingOptions& opts);

/// Load RunOptions from a TOML file, starting from `base` (keys missing from
/// the file keep the values of `base`; platform presets pass their own, see
/// platform.h). Unknown sections and keys are an error (with a did-you-mean
/// suggestion).
RunOptions load_config(const std::string& path, const RunOptions& base = {});

/// The TOML dump of RunOptions written by save_params_toml. `-m auto` before
/// the estimate is written as `min_molecules_per_cell = "auto"`;
/// `min_molecules_comments` (the estimate of `-m auto`, see min_molecules.h)
/// are written as comment lines above the key.
std::string params_toml_string(const RunOptions& opts, const std::string& cli_cmd,
                               const std::vector<std::string>& min_molecules_comments = {});

/// Serialize RunOptions to a TOML dump file (like Julia's segmentation_params.dump.toml).
/// cli_cmd is the full CLI invocation string recorded as a comment.
void save_params_toml(const RunOptions& opts, const std::string& cli_cmd,
                      const std::string& path,
                      const std::vector<std::string>& min_molecules_comments = {});

/// The `[section]` and `key = value` lines of a flat TOML file or of a
/// parameter dump, as "section.key" -> raw value (a key before any section
/// header keeps its bare name). Comments and blank lines are skipped.
std::map<std::string, std::string> parse_section_values(const std::string& text);

} // namespace baysor
