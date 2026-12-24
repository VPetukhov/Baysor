#include <third_party/CLI11.hpp>
#include "baysor/cli/run_driver.h"
#include "baysor/pipeline/chunk_run.h"
#include "baysor/utils/docs_links.h"
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "baysor/utils/options.h"
#include "baysor/data_loading/crop.h"
#include "baysor/data_loading/min_molecules.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/gene_map.h"
#include "baysor/data_loading/atera.h"
#include "baysor/data_loading/prior_segmentation.h"
#include "baysor/processing/data_processing/noise_estimation.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/molecule_order.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/processing/color_utils.h"
#include "baysor/processing/bmm_algorithm/gene_structure.h"
#include "baysor/processing/ncv_fast.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/reports.h"

#include "baysor/utils/file_io.h"
#include "baysor/utils/general.h"
#include "baysor/data_loading/platform.h"
#include "baysor/utils/progress.h"
#include "baysor/processing/utils/stats.h"

#include <Eigen/Dense>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

using namespace baysor;

#include "git_commit.h"  // written at build time by cmake/git_commit.cmake


// ============================================================================
// Subcommand: preview
// ============================================================================

// The gene-structure scatter labels every gene. Above this many genes
// the O(G^2) embedding and the unreadable SVG are skipped in preview.
constexpr int kGeneStructureScatterMaxGenes = 2000;

/// -m of `preview` and `segfree`, as `run` estimates it. With -m auto and a
/// prior (a platform preset's vendor cells, or a configured prior): the run's
/// own passes (tissue sections, prior labels) give the scale (the given -s, or
/// the run's estimate from the prior) and the estimate. Without a prior: the
/// density method on the loaded molecules at the scale of -s / [segmentation]
/// scale, through the same counter as a run. An explicit -m is kept and only
/// compared with the density estimate when the scale is given.
MinMoleculesEstimate resolve_min_molecules_of_data(const std::string& coordinates,
                                                   const MoleculeData& data, RunOptions& opts,
                                                   const char* command) {
    const bool automatic = is_auto_min_molecules(opts.molecules.min_molecules_per_cell);
    const bool prior = (opts.prior.type == PriorInputType::Column && !opts.prior.column_name.empty()) ||
                       opts.prior.type == PriorInputType::Image ||
                       opts.prior.type == PriorInputType::Boundary;
    MinMoleculesEstimate estimate;
    if (automatic && prior) {
        fill_and_check_prior_input_options(opts.prior, opts.molecules.min_molecules_per_cell);
        spdlog::info("-m auto with the prior '{}': the scale and the prior segments from the "
                     "passes of `run` over the input...",
                     opts.prior.type == PriorInputType::Column ? ":" + opts.prior.column_name
                                                               : opts.prior.path);
        const TissueSections tissue = detect_tissue(coordinates, opts);
        estimate = estimate_scale_and_min_molecules(tissue, coordinates, opts);
    } else if (opts.segmentation.scale > 0) {
        estimate = estimate_min_molecules_of_points(data.x, data.y, opts.segmentation.scale);
        estimate.automatic = automatic;
        if (automatic) apply_min_molecules(opts, estimate);
    }
    if (automatic && !estimate.computed) {
        throw std::runtime_error(std::string("-m auto (the default) estimates "
            "min_molecules_per_cell from the scale: pass -s/--scale (the cell radius) to `") +
            command + "`, or a prior to estimate it from, or set -m explicitly.");
    }
    log_min_molecules(estimate, opts.molecules.min_molecules_per_cell);
    return estimate;
}

/// The NCV gene categories of loaded molecules: the model's genes and, when a
/// gene map hides some, one category for the hidden molecules.
static NcvGeneCategories ncv_categories_of(const MoleculeData& data) {
    const std::vector<int>& genes = data.model_genes();
    return ncv_gene_categories(data.n_model_genes(),
                               std::count(genes.begin(), genes.end(), 0));
}

/// The genes the NCV steps read: the data's, or under a gene map its NCV ids
/// (built in `storage`).
static const std::vector<int>& ncv_genes_of(const MoleculeData& data,
                                            const NcvGeneCategories& categories,
                                            std::vector<int>& storage) {
    if (!data.has_gene_map()) return data.gene;
    storage = ncv_gene_ids(data.model_genes(), categories);
    return storage;
}

int cmd_preview(
    const std::string& coordinates,
    RunOptions& opts,
    const std::string& output,
    const std::string& cli_cmd,
    const std::string& crop
) {
    fill_and_check_molecule_input_options(opts.molecules);
    const auto stain_specs = checked_stain_specs(opts.plotting, true);
    if (!crop.empty()) {
        apply_auto_crop(coordinates, crop, opts);
    }

    spdlog::info("Loading data from '{}'...", coordinates);

    auto data = load_molecules(coordinates, opts.molecules);
    spdlog::info("Loaded {} transcripts, {} genes.", data.n_molecules(), data.n_genes());

    const MinMoleculesEstimate m_estimate = resolve_min_molecules_of_data(coordinates, data, opts, "preview");
    // Under a gene map the NCVs count the model's genes and the hidden
    // molecules as one more.
    const NcvGeneCategories ncv_categories = ncv_categories_of(data);
    fill_and_check_plotting_options(opts.plotting, opts.molecules.min_molecules_per_cell,
                                    ncv_categories.n_categories);

    // Confidence estimation — done once; the graph, the colours and the gene
    // structure below reuse its edges and posterior.
    spdlog::info("Estimating noise level...");
    const int nn_id = opts.molecules.confidence_nn_id;

    // Same molecule-ID dispatch as `baysor run`: the graph and the gene
    // structure embedding store molecule IDs.
    std::optional<NoiseFitResult> noise_result;
    GeneStructureEmbedding gene_structure;
    std::vector<std::uint32_t> gene_colors;  ///< packed 0xRRGGBB
    std::vector<double> edge_lengths;
    auto preview_with_ids = [&](auto idx_tag) {
        using IdxT = typename decltype(idx_tag)::type;

        // The molecules are processed in the spatial order `run` uses.
        // Every per-molecule output goes back to the input row order after
        // its last reader; the report writes it in that order (preview draws
        // no polygons, so nothing else is built before the restore).
        MoleculeOrderGrid order_grid;
        const std::vector<IdxT> order = spatial_molecule_order<IdxT>(data, &order_grid);
        if (!order.empty()) {
            permute_molecules(data, order);
            spdlog::info("Processing molecules in spatial (Morton) order: cells of {:.4g} "
                         "coordinate units, about {} molecules per cell.",
                         order_grid.cell, static_cast<std::int64_t>(kMoleculesPerMortonCell));
        } else {
            spdlog::info("Processing molecules in input order (fewer than 2 molecules, or all "
                         "at one point).");
        }

        // The run's confidence estimation (one noise-fit setting,
        // run's 10,000 EM iterations); its edges build the graph the colours
        // and the gene structure read, so the triangulation runs once.
        auto details = estimate_confidence_details<IdxT>(data, nn_id);
        edge_lengths = std::move(details.edge_lengths);
        noise_result = std::move(details.fit_result);
        data.confidence = std::move(noise_result->signal_probs);
        spdlog::info("Done. Noise estimation complete.");

        MoleculeGraph adj_list = std::move(details.graph);
        Eigen::MatrixXd pos = data.position_matrix();

        // Gene composition colors
        int ncv_spatial_k = opts.plotting.gene_composition_neighborhood;
        std::vector<int> ncv_storage;
        const std::vector<int>& ncv_genes = ncv_genes_of(data, ncv_categories, ncv_storage);
        if (opts.plotting.ncv_method != "no" && ncv_categories.n_categories == 0) {
            gene_colors.assign(static_cast<std::size_t>(data.n_molecules()), kNcvFallbackColor);
        } else if (opts.plotting.ncv_method == "fast") {
            spdlog::info("Estimating local colors...");
            // The preview's own molecule graph (unfiltered).
            gene_colors = fast_ncv_colors<IdxT>(data, ncv_genes, ncv_categories.n_categories,
                                                std::move(pos), ncv_spatial_k, adj_list);
            spdlog::info("Done.");
        } else if (opts.plotting.ncv_method == "full") {
            spdlog::info("Estimating local colors...");
            NcvFullOptions full_opts;
            full_opts.graph_k = opts.segmentation.cluster_graph_k;
            gene_colors = ncv_full_colors<IdxT>(
                pos, ncv_genes, ncv_categories.n_categories, data.confidence, ncv_spatial_k,
                full_opts);
            spdlog::info("Done.");
        }

        // Gene structure embedding (reuses adj_list already built above); it
        // is a view of the model's genes, so metagenes are shown as such.
        if (data.n_model_genes() > kGeneStructureScatterMaxGenes) {
            spdlog::info("Skipping the gene-structure scatter: {} genes is above the {} genes "
                         "the scatter can label.", data.n_model_genes(), kGeneStructureScatterMaxGenes);
        } else if (data.n_model_genes() > 0) {
            spdlog::info("Estimating gene structure...");
            gene_structure = estimate_gene_structure_embedding(
                data.model_genes(), data.model_gene_name_list(), data.confidence, adj_list);
            spdlog::info("Done.");
        }

        // Restore the input row order of everything the report reads per
        // molecule (data columns, colours, neighbour distances).
        if (!order.empty()) {
            restore_molecule_order(data, order);
            permute_to_input_order(gene_colors, order);
            permute_to_input_order(edge_lengths, order);
        }
    };
    with_molecule_index(data.n_molecules(), [&](auto tag) { preview_with_ids(tag); });
    // Generate HTML report
    spdlog::info("Generating HTML report...");
    ReportInputs ri;
    ri.data = &data;
    ri.ncv_color = &gene_colors;
    ri.edge_lengths = &edge_lengths;
    ri.noise = &*noise_result;
    ri.confidence_nn_id = nn_id;
    ri.gene_structure = &gene_structure;
    ri.input_path = coordinates;
    ri.command = cli_cmd;
    ri.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
    if (m_estimate.computed && m_estimate.automatic) ri.m_estimate = &m_estimate;
    ri.stains = stain_specs;
    const std::string html = generate_report(ri);

    write_text_file_atomically(output, html);
    spdlog::info("Preview saved to '{}'", output);
    return 0;
}

// ============================================================================
// Subcommand: segfree
// ============================================================================

namespace {

/// The Loom rows of `segfree`: the columns of the genes x molecules
/// neighbourhood matrix in input row order, genes ascending.
class SegfreeCountRows : public CountMatrixRowSource {
public:
    SegfreeCountRows(const Eigen::SparseMatrix<float>& matrix, std::vector<int> inverse)
        : matrix_(matrix), inverse_(std::move(inverse)) {}

    bool next() override {
        if (at_ >= matrix_.cols()) return false;
        const int column = inverse_.empty() ? static_cast<int>(at_)
                                            : inverse_[static_cast<std::size_t>(at_)];
        row_.cell = static_cast<std::int32_t>(at_ + 1);
        row_.genes.clear();
        row_.values.clear();
        bool ascending = true;
        int previous = -1;
        for (Eigen::SparseMatrix<float>::InnerIterator it(matrix_, column); it; ++it) {
            if (it.row() <= previous) ascending = false;
            previous = it.row();
            row_.genes.push_back(static_cast<std::int32_t>(it.row()));
            row_.values.push_back(it.value());
        }
        if (!ascending) {
            std::vector<std::pair<int, float>> entries;
            entries.reserve(row_.genes.size());
            for (std::size_t k = 0; k < row_.genes.size(); ++k) {
                entries.emplace_back(row_.genes[k], row_.values[k]);
            }
            std::sort(entries.begin(), entries.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (std::size_t k = 0; k < entries.size(); ++k) {
                row_.genes[k] = entries[k].first;
                row_.values[k] = entries[k].second;
            }
        }
        ++at_;
        return true;
    }
    const CountMatrixRow& row() const override { return row_; }

private:
    const Eigen::SparseMatrix<float>& matrix_;
    std::vector<int> inverse_;
    Eigen::Index at_ = 0;
    CountMatrixRow row_;
};

} // namespace

int cmd_segfree(
    const std::string& coordinates,
    RunOptions& opts,
    int k_neighbors,
    const std::string& output
) {
    spdlog::info("Loading data from '{}'...", coordinates);

    fill_and_check_molecule_input_options(opts.molecules);

    // segfree builds a genes x molecules matrix with 32-bit sparse indices:
    // check the molecule count on the cheap scan, before the molecule table is
    // loaded (a whole slide would otherwise spend the load peak first).
    {
        const DatasetSummary summary = summarize_dataset(coordinates, opts.molecules);
        if (summary.n_molecules > kMaxNarrowMolecules) {
            throw InputValidationError(
                "baysor segfree builds a genes x molecules neighbourhood count matrix "
                "with 32-bit sparse indices, so it supports at most " +
                std::to_string(kMaxNarrowMolecules) + " molecules; this input has " +
                std::to_string(summary.n_molecules) +
                " molecules. Use `baysor run` (its colour step does not build this "
                "matrix) or split the slide into spatial subsets. See " +
                docs_url("resources") + ".");
        }
    }

    auto data = load_molecules(coordinates, opts.molecules);
    spdlog::info("Loaded {} transcripts, {} genes.", data.n_molecules(), data.n_genes());

    resolve_min_molecules_of_data(coordinates, data, opts, "segfree");
    // Under a gene map the NCVs count the model's genes and the hidden
    // molecules as one more; the default k follows that count.
    const NcvGeneCategories ncv_categories = ncv_categories_of(data);
    if (ncv_categories.n_categories == 0) {
        throw InputValidationError("The gene map hides every gene: there are no neighbourhood "
                                   "composition vectors to compute.");
    }
    if (k_neighbors <= 0) {
        k_neighbors = default_param_value(
            "composition_neighborhood", opts.molecules.min_molecules_per_cell, -1,
            ncv_categories.n_categories);
    }
    if (ncv_categories.na_category >= 0) {
        spdlog::info("NCVs count NA as one extra gene: {} model labels + 1 NA category "
                     "({} of {} molecules have no model gene).",
                     ncv_categories.n_labels, ncv_categories.n_na_molecules, data.n_molecules());
    }
    spdlog::info("Using k={} neighbors for NCV composition.", k_neighbors);

    // Neighborhood count matrix: n_genes × n_mols sparse
    spdlog::info("Estimating neighborhoods...");

    // The molecules are processed in the spatial order `run` uses; the
    // loom rows and every per-molecule column go back to the input row order
    // before the write (segfree draws no polygons).
    MoleculeOrderGrid order_grid;
    const std::vector<NarrowMoleculeIndex> order =
        spatial_molecule_order<NarrowMoleculeIndex>(data, &order_grid);
    if (!order.empty()) {
        permute_molecules(data, order);
        spdlog::info("Processing molecules in spatial (Morton) order: cells of {:.4g} "
                     "coordinate units, about {} molecules per cell.",
                     order_grid.cell, static_cast<std::int64_t>(kMoleculesPerMortonCell));
    } else {
        spdlog::info("Processing molecules in input order (fewer than 2 molecules, or all "
                     "at one point).");
    }

    auto pos = data.position_matrix();
    std::vector<int> ncv_storage;
    auto neighb_cm = neighborhood_count_matrix(
        pos, ncv_genes_of(data, ncv_categories, ncv_storage), k_neighbors,
        ncv_categories.n_categories);
    std::vector<int>().swap(ncv_storage);

    // Log-transform (matching Julia and preview pipeline)
    for (int k = 0; k < neighb_cm.outerSize(); ++k) {
        for (Eigen::SparseMatrix<float>::InnerIterator it(neighb_cm, k); it; ++it) {
            it.valueRef() = ncv_log_transform(it.value());
        }
    }

    // Per-molecule confidence (noise model)
    spdlog::info("Estimating molecule confidences...");
    append_confidence(data, opts.molecules.confidence_nn_id);

    // Gene vectors via randomized indexing, then UMAP color embedding. The
    // per-molecule vectors are not read after the colours: release them before
    // the names and the Loom write.
    spdlog::info("Estimating gene colors...");
    auto mol_vecs = estimate_gene_vectors(neighb_cm, 20, /*per_molecule=*/true);
    auto gene_colors = ncv_colors_of_vectors(mol_vecs, data.confidence);
    mol_vecs.resize(0, 0);

    // Cell/NCV names: "V{i}" (1-based), matching Julia's get_cell_name(:ncv)
    const std::int64_t n = data.n_molecules();
    std::vector<std::string> ncv_names(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        ncv_names[static_cast<std::size_t>(i)] = "V" + std::to_string(i + 1);
    }

    // Save Loom file: rows are the input-order molecule rows (the matrix's
    // columns in input order), genes ascending.
    spdlog::info("Saving results to '{}'...", output);
    std::vector<int> inverse;
    if (!order.empty()) {
        restore_molecule_order(data, order);
        permute_to_input_order(gene_colors, order);
        inverse.resize(order.size());
        for (std::size_t s = 0; s < order.size(); ++s) {
            inverse[static_cast<std::size_t>(order[s])] = static_cast<int>(s);
        }
    }

    LoomColAttrs col_attrs;
    std::vector<std::string> ncv_hex;
    ncv_hex.reserve(gene_colors.size());
    for (std::uint32_t rgb : gene_colors) ncv_hex.push_back(hex_color(rgb));
    col_attrs["ncv_color"]  = std::move(ncv_hex);
    col_attrs["confidence"] = std::move(data.confidence);

    {
        std::vector<std::string> row_names = data.model_gene_name_list();
        if (ncv_categories.na_category >= 0) row_names.emplace_back("NA");
        SegfreeCountRows rows(neighb_cm, std::move(inverse));
        save_matrix_rows_to_loom(rows, {}, n, ncv_categories.n_categories, row_names,
                                 ncv_names, output, col_attrs);
    }
    neighb_cm = Eigen::SparseMatrix<float>();

    spdlog::info("Done.");
    return 0;
}
// ============================================================================
// Main
// ============================================================================

namespace {

/// The CLI's own variables: what CLI11 binds beside the RunOptions fields, and
/// the subcommands and option handles the dispatch reads.
struct CliArgs {
    std::string config_path;
    /// --xenium/--merscope/--cosmx/--atera PATH; the value is read by the
    /// pre-scan, which builds the platform preset before CLI11 registers.
    std::string platform_path;
    std::vector<std::string> image_args;
    std::string image_origin;

    CLI::App* run = nullptr;
    CLI::App* preview = nullptr;
    CLI::App* segfree = nullptr;
    CLI::Option* ncv_method_opt = nullptr;
    CLI::Option* unassigned_label_opt = nullptr;
    CLI::Option* prior_fov_opt = nullptr;

    std::string run_coordinates, run_prior_seg;
    std::string run_output = "segmentation";
    std::string run_output_style = "legacy";
    std::string run_polygon_format = "FeatureCollection";
    std::string run_count_format = "loom";
    std::string run_cluster_method;
    std::string run_memory_limit;
    std::string run_crop;
    bool run_plot = false;
    bool run_skip_ncv_color = false;
    bool run_dry_run = false;
    bool run_resume = false;

    std::string prev_coordinates, prev_output = "preview.html", prev_crop;
    std::string sf_coordinates, sf_output = "ncvs.loom";
    int sf_k_neighbors = 0;
};

// Subcommands print a bare version string: Sopa feeds it directly to
// packaging.version.Version.
CLI::App* add_subcommand(CLI::App& app, const std::string& name, const std::string& description) {
    auto* sub = app.add_subcommand(name, description);
    sub->set_version_flag("--version", BAYSOR_VERSION, "Print the Baysor version and exit");
    return sub;
}

void add_threads_option(CLI::App* sub, RunOptions& opts) {
    sub->add_option("-t,--threads", opts.threads,
        "Number of worker threads (default: OMP_NUM_THREADS, "
        "then the number of physical CPU cores the process may run on)");
}

/// A flag that only turns a field off (`--no-x` for a `x = true` option): the
/// field keeps its config value unless the flag is given.
CLI::Option* add_flag_off(CLI::App* sub, const std::string& name, bool& field,
                         const std::string& description) {
    return sub->add_flag_function(name, [&field](std::int64_t on) {
        if (on) field = false;
    }, description);
}

// --xenium/--merscope/--cosmx/--atera PATH. The coordinate scales are config
// keys only (`[molecules] coordinate_scale`, `z_coordinate_scale`): the presets
// set them and a config file overrides them. Only `run` reads the vendor cells
// as the prior.
void add_platform_options(CLI::App* sub, CliArgs& args, bool with_prior) {
    const std::string prior = with_prior ? " and the vendor cells as the prior" : "";
    auto* xenium = sub->add_option("--xenium", args.platform_path,
        "Xenium output bundle (directory with experiment.xenium, or its transcripts file): "
        "sets the columns, filters (qv >= 20, control probes)" + prior + ". "
        "Replaces the coordinates argument");
    auto* merscope = sub->add_option("--merscope", args.platform_path,
        "MERSCOPE region directory (with detected_transcripts.csv) or its transcript file: "
        "sets the columns, filters" + prior + ". "
        "Replaces the coordinates argument");
    auto* cosmx = sub->add_option("--cosmx", args.platform_path,
        "CosMx flat-file directory or *_tx_file.csv(.gz): sets the columns, pixel size, "
        "filters" + prior + ". Replaces the coordinates argument");
    auto* atera = sub->add_option("--atera", args.platform_path,
        std::string("10x Atera bundle directory, experiment.spatial or transcripts.zarr.zip: native zarr input, "
                    "10x-compatible transcript IDs, gene_category control filtering") +
        (with_prior ? " and packed cell_id prior" : "") + ". Replaces the coordinates argument");
    for (auto* a : {xenium, merscope, cosmx, atera})
        for (auto* b : {xenium, merscope, cosmx, atera}) if (a != b) a->excludes(b);
}

// Stain images for the HTML reports (run --plot, preview).
void add_image_options(CLI::App* sub, CliArgs& args, RunOptions& opts) {
    sub->add_option("--image", args.image_args,
        "Stain image for the HTML reports as NAME=PATH (TIFF; multi-page stacks are max-projected). "
        "Repeat for several images")
        ->expected(1)
        ->multi_option_policy(CLI::MultiOptionPolicy::TakeAll);
    sub->add_option("--image-pixel-size", opts.plotting.image_pixel_size,
        "Image pixel size in micrometres (required with --image)");
    sub->add_option("--image-origin", args.image_origin,
        "Molecule coordinates X,Y of the image corner (pixel 0,0), micrometres (default: 0,0)");
}

// Images come only from --image (there is no [plotting.images] config section);
// --image-origin overrides their origin.
bool apply_image_cli(const CliArgs& args, RunOptions& opts) {
    try {
        for (const auto& a : args.image_args) opts.plotting.images.push_back(parse_image_arg(a));
        if (!args.image_origin.empty()) {
            std::tie(opts.plotting.image_origin_x, opts.plotting.image_origin_y) =
                parse_image_origin(args.image_origin);
        }
    } catch (const std::exception& e) {
        spdlog::error("{}", e.what());
        return false;
    }
    return true;
}

// --ncv-method of run and preview (the value overrides [plotting] ncv_method).
CLI::Option* add_ncv_method_option(CLI::App* sub, RunOptions& opts) {
    return sub->add_option("--ncv-method", opts.plotting.ncv_method,
        "NCV colours: fast (gene colours averaged over the molecule graph), full "
        "(per-molecule NCVs and a molecule UMAP) or no (no colours) (default: fast)")
        ->check(checked_value(check_ncv_method));
}

// The molecule-input options of run, preview and segfree: one block with the
// same names, texts and defaults. `crop` is the `--crop` variable of a
// subcommand that has the option (nullptr for segfree); `crop_to_dump` adds the
// note that `run` records the chosen window in the params dump.
void add_molecule_input_options(CLI::App* sub, CliArgs& args, RunOptions& opts, std::string* crop,
                                bool crop_to_dump) {
    sub->add_option("-c,--config", args.config_path,
        "TOML file with configuration");
    sub->add_option("-x,--x-column", opts.molecules.x_col,
        "Name of x column (default: x)");
    sub->add_option("-y,--y-column", opts.molecules.y_col,
        "Name of y column (default: y)");
    sub->add_option("-z,--z-column", opts.molecules.z_col,
        "Name of z column (default: z)");
    sub->add_option("-g,--gene-column", opts.molecules.gene_col,
        "Name of gene column (default: gene)");
    sub->add_option("--qv-column", opts.molecules.qv_col,
        "Name of quality-value column used by --min-qv (default: qv)");
    sub->add_option_function<std::string>("-m,--min-molecules-per-cell",
        [&opts](const std::string& v) {
            opts.molecules.min_molecules_per_cell = parse_min_molecules_spec(v);
        },
        "Minimal number of molecules for a cell to be considered as real: a number, or "
        "'auto' (default) to estimate it from the data and the scale")
        ->type_name("N|auto")
        ->check(checked_value([](const std::string& v) { parse_min_molecules_spec(v); }));
    sub->add_option("--min-qv", opts.molecules.min_qv,
        "Drop molecules with qv below this threshold during input loading");
    sub->add_option("--x-min", opts.molecules.x_min,
        "Minimum x coordinate to keep during input loading");
    sub->add_option("--x-max", opts.molecules.x_max,
        "Maximum x coordinate to keep during input loading");
    sub->add_option("--y-min", opts.molecules.y_min,
        "Minimum y coordinate to keep during input loading");
    sub->add_option("--y-max", opts.molecules.y_max,
        "Maximum y coordinate to keep during input loading");
    sub->add_option("--z-min", opts.molecules.z_min,
        "Minimum z coordinate to keep during input loading");
    sub->add_option("--z-max", opts.molecules.z_max,
        "Maximum z coordinate to keep during input loading");
    if (crop) {
        sub->add_option("--crop", *crop, crop_to_dump
            ? "Pick a representative window automatically: 'auto' or 'auto:N' "
              "(N target molecules, default 150000). Writes the chosen bounds into the "
              "params dump; combine with --x-min/... to crop inside a region"
            : "Pick a representative window automatically: 'auto' or 'auto:N' "
              "(N target molecules, default 150000)")
            ->check(checked_value([](const std::string& spec) { parse_crop_spec(spec); }));
    }
    sub->add_flag("--force-2d", opts.molecules.force_2d,
        "Ignore z-column in the data");
    sub->add_flag("--ignore-input-errors", opts.molecules.ignore_input_errors,
        "Drop invalid input rows and continue with a warning instead of stopping");
}


/// `run`, `preview` and `segfree` and their options.
void register_subcommands(CLI::App& app, CliArgs& args, RunOptions& opts, bool has_platform) {
    args.run_cluster_method = cluster_method_to_string(opts.segmentation.cluster_method);
    // ---- run ----
    CLI::App* opts_run = add_subcommand(app, "run", "Run cell segmentation");
    args.run = opts_run;


    opts_run->add_option("coordinates", args.run_coordinates,
        "CSV/Parquet molecule table, or a Xenium experiment.xenium manifest. "
        "With --xenium/--merscope/--cosmx/--atera, the only positional argument is the prior "
        "segmentation ('none' for no prior)")
        ->required(!has_platform);
    opts_run->add_option("prior_segmentation", args.run_prior_seg,
        "Prior segmentation as image mask, boundary CSV/Parquet, or ':column_name' in the coordinates file");
    add_platform_options(opts_run, args, true);
    add_molecule_input_options(opts_run, args, opts, &args.run_crop, /*crop_to_dump=*/true);
    opts_run->add_option("-s,--scale", opts.segmentation.scale,
        "Approximate cell radius; disables the scale estimate from the prior");
    opts_run->add_option("--scale-std", opts.segmentation.scale_std,
        "Std of scale across cells. Number or 'N%' relative to scale (default: 25%)");
    opts_run->add_option("--cluster-method", args.run_cluster_method,
        "Molecule clustering prior: mrf, louvain, leiden, or none (default: mrf; legacy alias: ica_mrf)")
        ->check(checked_value([](const std::string& value) { parse_cluster_method(value); }));
    opts_run->add_option("--n-clusters", opts.segmentation.n_clusters,
        "Target number of molecule clusters / major cell types (exact for mrf; merged target for louvain/leiden; default: 4 for mrf, 10 for louvain/leiden)");
    opts_run->add_option("--cluster-resolution", opts.segmentation.cluster_resolution,
        "Advanced overclustering resolution for cluster-method=louvain or leiden (default: 1.0)");
    opts_run->add_option("--cluster-graph-k", opts.segmentation.cluster_graph_k,
        "Number of NCV nearest neighbors used for graph clustering and NCV UMAPs (default: 15)");
    opts_run->add_option("--cluster-n-dims", opts.segmentation.cluster_n_dims,
        "Number of NCV dimensions used by cluster-method=louvain or leiden (default: 20)");
    opts_run->add_option("--cluster-basis-sample-size", opts.segmentation.cluster_basis_sample_size,
        "Maximum number of basis anchors used by cluster-method=louvain or leiden (default: 100000)");
    opts_run->add_option("--mrf-weight", opts.segmentation.mrf_weight,
        "cluster-method=mrf: floor of the MRF neighbour weight. The weight is always "
        "max(mrf-weight, n-clusters / mean confidence-weighted neighbour weight) and the "
        "E-step is damped (default: 1)");
    opts_run->add_option("--prior-segmentation-confidence", opts.segmentation.prior_segmentation_confidence,
        "Confidence of prior segmentation results, in [0,1] (default: 0.2)");
    opts_run->add_option("--min-molecules-per-gene", opts.molecules.min_molecules_per_gene,
        "Minimal number of molecules per gene (default: 1)");
    opts_run->add_option("--exclude-genes", opts.molecules.exclude_genes,
        "Comma-separated list of genes or patterns to exclude (e.g. 'Blank*,MALAT1')");
    opts_run->add_option("--gene-map", opts.molecules.gene_map,
        "Experimental: TSV/CSV table with the columns 'gene' and 'metagene' "
        "that relabels genes for the segmentation only (metagene 'NA' or empty = "
        "the gene carries no gene evidence but keeps its molecules and position); "
        "all outputs still report the original genes");
    opts_run->add_option_function<std::string>("--gene-filter-per-cluster",
        [&opts](const std::string& v) {
            opts.molecules.gene_filter.per_cluster = parse_gene_filter_per_cluster(v);
        },
        "Built-in gene filter 1/2: keep the genes among this many most enriched ones of some "
        "first-pass molecule cluster, with a depth cap; 0 turns it off and auto (default) uses 100 "
        "for panels of >= 1000 genes and off otherwise; off with --gene-map")
        ->type_name("N|auto")
        ->check(checked_value([](const std::string& v) { parse_gene_filter_per_cluster(v); }));
    opts_run->add_option("--gene-filter-min-molecules", opts.molecules.gene_filter.min_molecules,
        "Gene filter floor: genes with fewer molecules are NA (default: 10)");
    opts_run->add_option("--gene-filter-cell-target", opts.molecules.gene_filter.cell_target,
        "per-cluster: hide at most clip(1 - this / molecules-per-cell, 10%, 70%) of the molecules "
        "(default: 50)");
    opts_run->add_option("--gene-filter-top-n", opts.molecules.gene_filter.top_n,
        "Built-in gene filter 2/2: keep this many genes with the most molecules; 0 turns it off "
        "(default: 0); off with --gene-map. Both filters enabled keep only the genes that both keep");
    opts_run->add_option("--gene-filter-seed", opts.molecules.gene_filter.seed,
        "per-cluster: seed of the first-pass molecule clustering (default: 0)");
    add_flag_off(opts_run, "--no-independent-sections", opts.sections.independent,
        "Do not look for disconnected tissue sections: segment the whole dataset in one run "
        "(no multi-section run, no sections.png / sections.json)");
    opts_run->add_option("--memory-limit", args.run_memory_limit,
        "Memory limit of one chunk (default 6G, a fixed plan for a 16 GB machine): a chunk's "
        "core + halo is predicted to run within it in every per-chunk stage, and the chunk "
        "cap is derived from it; the run warns when the machine has less memory available")
        ->check(checked_value([](const std::string& value) {
            parse_memory_size(value, "--memory-limit");
        }));
    opts_run->add_option("--chunk-scratch", opts.chunks.scratch,
        "Scratch directory of the chunk store (default: <output>/chunks); flag only, "
        "no config key");
    opts_run->add_flag("--keep-scratch", opts.chunks.keep_scratch,
        "Keep the chunk scratch after a successful run");
    opts_run->add_flag("--dry-run", args.run_dry_run,
        "Print the chunk plan and the predicted peak memory for these inputs, then exit "
        "without segmenting");
    opts_run->add_option("-o,--output", args.run_output,
        "Output directory (default: segmentation)");
    opts_run->add_option("--output-style", args.run_output_style,
        "Output bundle style: legacy or parquet (default: legacy)")
        ->check(checked_value([](const std::string& value) { parse_output_style(value); }));
    opts_run->add_option("--polygon-format", args.run_polygon_format,
        "Polygon output format: FeatureCollection, GeometryCollection, "
        "GeometryCollectionLegacy, or none (default: FeatureCollection). "
        "GeometryCollectionLegacy writes integer cell ids for Xenium Ranger 3.x; "
        "FeatureCollection is read by Xenium Ranger 4.0+")
        ->transform(CLI::CheckedTransformer(
            std::map<std::string, std::string>{
                {"featurecollection", "FeatureCollection"},
                {"geometrycollection", "GeometryCollection"},
                {"geometrycollectionlegacy", "GeometryCollectionLegacy"},
                {"none", "none"}},
            CLI::ignore_case));
    opts_run->add_option("--count-matrix-format", args.run_count_format,
        "Count matrix format: loom or tsv (default: loom)")
        ->transform(CLI::CheckedTransformer(std::map<std::string, std::string>{{"loom", "loom"}, {"tsv", "tsv"}},
                                            CLI::ignore_case));
    opts_run->add_flag("-p,--plot", args.run_plot,
        "Write the offline HTML report report.html (statistics, dataset and QC tabs)");
    add_flag_off(opts_run, "--no-expected-counts", opts.segmentation.expected_counts,
        "Do not write the expected-count matrix (Loom layer `expected`, "
        "feature_matrix_expected.h5 or segmentation_counts_expected.tsv)");
    args.ncv_method_opt = add_ncv_method_option(opts_run, opts);
    opts_run->add_flag("--skip-ncv-color", args.run_skip_ncv_color,
        "Same as --ncv-method no: no NCV colours");
    opts_run->add_option_function<std::string>("--iters",
        [&opts](const std::string& v) { parse_iters_spec(v, opts.segmentation); },
        "Segmentation iterations: 'auto' (default) stops at a plateau, capped at 500; "
        "'auto:N' sets cap N; a number N runs exactly N iterations "
        "(--iters 500 reproduces the previous default)")
        ->type_name("N|auto[:N]")
        ->check(checked_value([](const std::string& v) {
            SegmentationOptions probe;
            parse_iters_spec(v, probe);
        }));
    opts_run->add_option("--n-cells-init", opts.segmentation.n_cells_init,
        "Initial number of cells (default: auto)");
    args.unassigned_label_opt = opts_run->add_option("--unassigned-prior-label", opts.prior.unassigned_label,
        "Label for unassigned cells in prior segmentation (default: 0)");
    args.prior_fov_opt = opts_run->add_option("--prior-fov-column", opts.prior.fov_column,
        "Column that makes the ids of a ':column' prior unique: cell ids numbered within "
        "each field of view (CosMx cell_ID) become '<fov>_<id>'");
    add_threads_option(opts_run, opts);
    add_image_options(opts_run, args, opts);

    opts_run->add_flag("--resume", args.run_resume,
        "Continue an interrupted run from its chunk scratch (starts from the beginning if "
        "there is none)");

    // ---- preview ----
    CLI::App* opts_preview = add_subcommand(app, "preview", "Plot a dataset preview");
    args.preview = opts_preview;

    opts_preview->add_option("coordinates", args.prev_coordinates,
        "CSV/Parquet molecule table, or a Xenium experiment.xenium manifest")
        ->required(!has_platform);
    add_platform_options(opts_preview, args, false);
    add_molecule_input_options(opts_preview, args, opts, &args.prev_crop, /*crop_to_dump=*/false);
    opts_preview->add_option("-s,--scale", opts.segmentation.scale,
        "Approximate cell radius; used only to estimate -m (-m auto, the default)");
    opts_preview->add_option("-o,--output", args.prev_output,
        "Output HTML file (default: preview.html)");
    add_ncv_method_option(opts_preview, opts);
    add_threads_option(opts_preview, opts);
    add_image_options(opts_preview, args, opts);

    // ---- segfree ----
    CLI::App* opts_segfree = add_subcommand(app, "segfree", "Extract Neighborhood Composition Vectors (NCVs)");
    args.segfree = opts_segfree;

    opts_segfree->add_option("coordinates", args.sf_coordinates,
        "CSV/Parquet molecule table, or a Xenium experiment.xenium manifest")
        ->required(!has_platform);
    add_platform_options(opts_segfree, args, false);
    add_molecule_input_options(opts_segfree, args, opts, /*crop=*/nullptr, /*crop_to_dump=*/false);
    opts_segfree->add_option("-s,--scale", opts.segmentation.scale,
        "Approximate cell radius; used only to estimate -m (-m auto, the default)");
    opts_segfree->add_option("-k,--k-neighbors", args.sf_k_neighbors,
        "Number of neighbors for segmentation-free pseudo-cells (default: inferred)");
    opts_segfree->add_option("-o,--output", args.sf_output,
        "Output .loom file (default: ncvs.loom)");
    add_threads_option(opts_segfree, opts);

}

/// A Xenium manifest as the input names its bundle's transcript table.
std::string resolve_xenium_input(const std::string& coordinates) {
    return is_xenium_manifest(coordinates) ? xenium_transcripts_beside(coordinates) : coordinates;
}

/// With a platform flag: the detection summary, the equivalent explicit
/// arguments and the bundle's DAPI image for the reports, unless images are
/// configured. Returns the notes of the run's log.
std::vector<std::string> platform_notes_for(const PlatformPreset& preset, RunOptions& opts,
                                            const std::string& image_origin, bool with_prior,
                                            bool reports) {
    std::vector<std::string> notes;
    const bool attach = reports && preset.has_image && opts.plotting.images.empty();
    if (attach) {
        opts.plotting.images = {{preset.image.name, preset.image.path}};
        opts.plotting.image_pixel_size = preset.image.pixel_size;
        if (image_origin.empty()) {
            opts.plotting.image_origin_x = preset.image.origin_x;
            opts.plotting.image_origin_y = preset.image.origin_y;
        }
    }
    notes.push_back(platform_summary(preset, with_prior) +
                    (attach ? "; reports show " + preset.image.path : ""));
    notes.push_back("Equivalent explicit arguments: " +
                    platform_explicit_args(preset, with_prior, attach) +
                    " (explicit flags and -c override the preset)");
    if (reports && !preset.image_hint.empty() && opts.plotting.images.empty()) {
        notes.push_back(preset.image_hint);
    }
    return notes;
}

/// A positional argument of preview/segfree next to a platform flag.
bool reject_platform_positional(const PlatformPreset& preset, bool has_platform,
                                const std::string& positional) {
    if (!has_platform || positional.empty()) return false;
    spdlog::error("{} replaces the coordinates argument; remove '{}'.",
                  platform_flag(preset.platform), positional);
    return true;
}

/// A positional `.zip` is the native Atera store: require the explicit
/// `--atera` flag (load_molecules keeps detecting `.zip` for the flag's path).
bool reject_positional_atera_zip(const std::string& input) {
    if (!is_atera_transcripts(input)) return false;
    spdlog::error("'{}' is a 10x Atera transcript store: pass it with --atera '{}' "
                  "(a positional input is a CSV or Parquet table).", input, input);
    return true;
}

/// `baysor run`: the option checks, the input resolution and the dispatch to
/// the dry run or to run_command.
int dispatch_run(CliArgs& args, RunOptions& opts, const PlatformPreset& preset, bool has_platform,
                 const std::string& cli_cmd, int n_threads) {
    opts.segmentation.cluster_method = parse_cluster_method(args.run_cluster_method);
    if (opts.segmentation.n_clusters <= 0) {
        opts.segmentation.n_clusters = default_cluster_count(opts.segmentation.cluster_method);
    }
    const OutputStyle output_style = parse_output_style(args.run_output_style);
    std::string resolved_run_input = args.run_coordinates;
    if (has_platform) {
        // The positional arguments shift: the only one is the prior.
        if (!args.run_prior_seg.empty()) {
            spdlog::error("{} replaces the coordinates argument; pass at most one positional "
                          "argument, the prior segmentation (got '{}' and '{}').",
                          platform_flag(preset.platform), args.run_coordinates, args.run_prior_seg);
            return 1;
        }
        std::error_code ec;
        if (!args.run_coordinates.empty() &&
                std::filesystem::equivalent(args.run_coordinates, preset.transcripts_path, ec)) {
            spdlog::error("'{}' is the transcript table {} already loads; the positional "
                          "argument is the prior segmentation.",
                          args.run_coordinates, platform_flag(preset.platform));
            return 1;
        }
        resolved_run_input = preset.transcripts_path;
        // A prior argument replaces the vendor prior together with its
        // unassigned label and FOV column (unless given); naming the vendor
        // column itself keeps them.
        if (!args.run_coordinates.empty()) {
            if (args.run_coordinates != ":" + preset.prior_column) {
                if (args.unassigned_label_opt->count() == 0 &&
                        opts.prior.unassigned_label == preset.unassigned_label) {
                    opts.prior.unassigned_label = PriorInputOptions{}.unassigned_label;
                }
                if (args.prior_fov_opt->count() == 0 && opts.prior.fov_column == preset.prior_fov_column) {
                    opts.prior.fov_column.clear();
                }
            }
            if (args.run_coordinates == "none") {
                opts.prior.type = PriorInputType::None;
                opts.prior.column_name.clear();
                opts.prior.path.clear();
            } else {
                args.run_prior_seg = args.run_coordinates;
            }
        }
    } else {
        try {
            resolved_run_input = resolve_xenium_input(args.run_coordinates);
        } catch (const std::exception& e) {
            spdlog::error("{}", e.what());
            return 1;
        }
        if (reject_positional_atera_zip(resolved_run_input)) return 1;
    }
    if (output_style != OutputStyle::Legacy) {
        if (args.run_polygon_format != "FeatureCollection") {
            spdlog::warn("--polygon-format is ignored for output style '{}'", args.run_output_style);
        }
        if (args.run_count_format != "loom") {
            spdlog::warn("--count-matrix-format is ignored for output style '{}'", args.run_output_style);
        }
    }
    if (!apply_image_cli(args, opts)) return 1;
    std::vector<std::string> platform_notes;
    if (has_platform) platform_notes = platform_notes_for(preset, opts, args.image_origin, true, args.run_plot);
    if (!args.run_memory_limit.empty()) {
        opts.chunks.memory_limit = parse_memory_size(args.run_memory_limit, "--memory-limit");
    }
    check_run_options(opts);
    if (!args.run_prior_seg.empty()) apply_prior_input_spec(opts.prior, args.run_prior_seg);
    if (opts.segmentation.scale > 0) opts.prior.estimate_scale_from_prior = false;
    if (opts.prior.type == PriorInputType::None && opts.segmentation.scale <= 0) {
        spdlog::error("Either prior_segmentation or --scale must be provided.");
        return 1;
    }
    // `-o` is a directory for `run`; a file-looking value is the nf-core /
    // 10x-guide mistake.
    {
        const std::string lower = to_lower(args.run_output);
        static const char* kFileSuffixes[] = {".csv", ".tsv", ".json", ".loom", ".html", ".txt"};
        for (const char* suffix : kFileSuffixes) {
            if (ends_with(lower, suffix)) {
                spdlog::warn(
                    "-o/--output names an output directory for `run`; '{}' looks like a file. "
                    "Use a directory (the run writes several files); `preview -o file.html` and "
                    "`segfree -o file.loom` take files.",
                    args.run_output);
                break;
            }
        }
    }
    // --skip-ncv-color is --ncv-method no.
    if (args.run_skip_ncv_color) {
        if (args.ncv_method_opt->count() > 0 && opts.plotting.ncv_method != "no") {
            spdlog::error("--skip-ncv-color contradicts --ncv-method {}; --skip-ncv-color is "
                          "--ncv-method no.", opts.plotting.ncv_method);
            return 1;
        }
        opts.plotting.ncv_method = "no";
    }
    RunArgs run_args;
    run_args.output = args.run_output;
    run_args.output_style = output_style;
    run_args.plot = args.run_plot;
    run_args.polygon_format = parse_polygon_format(args.run_polygon_format);
    run_args.count_matrix_format = args.run_count_format;
    run_args.crop = args.run_crop;
    run_args.notes = platform_notes;
    // After the option checks and before anything is written: a dry run creates
    // no output directory or log.
    if (args.run_dry_run) {
        for (const auto& note : platform_notes) spdlog::info("{}", note);
        return dry_run(resolved_run_input, opts, run_args, n_threads);
    }

    // The command that resumes this run (no second --resume on a resumed run).
    const std::string resume_cmd = cli_cmd + (args.run_resume ? "" : " --resume");

    return run_command(resolved_run_input, opts, run_args, args.run_resume, cli_cmd, resume_cmd,
                       n_threads);
}

/// `baysor preview`: the platform input or the positional one, then cmd_preview.
int dispatch_preview(CliArgs& args, RunOptions& opts, const PlatformPreset& preset,
                     bool has_platform, const std::string& cli_cmd) {
    if (!apply_image_cli(args, opts)) return 1;
    if (reject_platform_positional(preset, has_platform, args.prev_coordinates)) return 1;
    std::vector<std::string> platform_notes;
    std::string input;
    if (has_platform) {
        platform_notes = platform_notes_for(preset, opts, args.image_origin, false, true);
        input = preset.transcripts_path;
    } else {
        input = resolve_xenium_input(args.prev_coordinates);
    }
    for (const auto& note : platform_notes) spdlog::info("{}", note);
    if (reject_positional_atera_zip(input)) return 1;
    return cmd_preview(input, opts, args.prev_output, cli_cmd, args.prev_crop);
}

/// `baysor segfree`: the platform input or the positional one, then cmd_segfree.
int dispatch_segfree(CliArgs& args, RunOptions& opts, const PlatformPreset& preset,
                     bool has_platform) {
    if (reject_platform_positional(preset, has_platform, args.sf_coordinates)) return 1;
    std::vector<std::string> platform_notes;
    std::string input;
    if (has_platform) {
        platform_notes = platform_notes_for(preset, opts, args.image_origin, false, false);
        input = preset.transcripts_path;
    } else {
        input = resolve_xenium_input(args.sf_coordinates);
    }
    for (const auto& note : platform_notes) spdlog::info("{}", note);
    if (reject_positional_atera_zip(input)) return 1;
    return cmd_segfree(input, opts, args.sf_k_neighbors, args.sf_output);
}

}  // namespace

int main(int argc, char* argv[]) {
    configure_arrow_memory_pool();
    // Default logger before `run` installs its file logger: warnings and errors
    // also go to stderr, so config errors and the preview/segfree messages reach
    // pipelines that keep stderr.
    {
        auto console = progress::max_level_sink(std::make_shared<spdlog::sinks::stdout_color_sink_mt>(),
                                                spdlog::level::info);
        auto errors = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        errors->set_level(spdlog::level::warn);
        auto logger = std::make_shared<spdlog::logger>(
            "baysor", spdlog::sinks_init_list{console, errors});
        logger->set_level(spdlog::level::info);
        logger->flush_on(spdlog::level::info);
        spdlog::set_default_logger(logger);
    }

    CLI::App app{"Baysor — Bayesian cell segmentation of spatial transcriptomics data"};
    app.set_version_flag("--version", std::string("baysor ") + BAYSOR_VERSION,
                         "Print the Baysor version and exit");
    app.require_subcommand(1);

    // The config path and the platform flags are read before CLI11 registers,
    // so that config values serve as defaults and explicit CLI flags override
    // them (proper config-then-CLI precedence) and the preset sits below both.
    CliArgs args;
    std::vector<std::pair<Platform, std::string>> platform_args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        // CLI11 accepts the separate, the attached (`-cFILE`) and the `=`
        // (`--config=FILE`) form: all three must load the file here.
        if ((arg == "-c" || arg == "--config") && i + 1 < argc) {
            args.config_path = argv[i + 1];
        } else if (arg.rfind("--config=", 0) == 0) {
            args.config_path = arg.substr(sizeof("--config=") - 1);
        } else if (arg.rfind("-c", 0) == 0 && arg.size() > 2) {
            args.config_path = arg.substr(2);
        }
        for (Platform platform : {Platform::Xenium, Platform::Merscope, Platform::Cosmx, Platform::Atera}) {
            const std::string flag = platform_flag(platform);
            if (arg == flag && i + 1 < argc) {
                platform_args.emplace_back(platform, argv[i + 1]);
            } else if (arg.rfind(flag + "=", 0) == 0) {
                platform_args.emplace_back(platform, arg.substr(flag.size() + 1));
            }
        }
    }
    // Two platform flags, or one twice: CLI11 reports the conflict below.
    const bool has_platform = !platform_args.empty();
    PlatformPreset preset;

    RunOptions opts;
    if (platform_args.size() == 1) {
        try {
            preset = detect_platform_bundle(platform_args.front().first, platform_args.front().second);
        } catch (const std::exception& e) {
            spdlog::error("{}", e.what());
            return 1;
        }
        apply_platform_preset(preset, opts);
    }
    if (!args.config_path.empty()) {
        try {
            opts = load_config(args.config_path, opts);
            spdlog::info("Loaded config from '{}'", args.config_path);
        } catch (const std::exception& e) {
            spdlog::error("Failed to load config '{}': {}", args.config_path, e.what());
            return 1;
        }
    }

    register_subcommands(app, args, opts, has_platform);

    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& e) {
        const std::string hint = julia_flag_hint(argc, argv);
        if (!hint.empty()) spdlog::error("{}", hint);
        return app.exit(e);
    }

    // The global thread pool is configured once, before any parallel work (for
    // `run`, after its signal handling is set up, so that the workers inherit
    // its signal mask).
    const int n_threads = resolve_thread_count(opts.threads);

    // Reconstruct the shell-quoted CLI command string for the dump, info and reports.
    std::string cli_cmd;
    for (int i = 0; i < argc; ++i) {
        if (i > 0) cli_cmd += " ";
        cli_cmd += shell_quote(argv[i]);
    }

    try {
        if (args.run->parsed()) {
            return dispatch_run(args, opts, preset, has_platform, cli_cmd, n_threads);
        }
        start_thread_pool(n_threads, opts.threads);
        if (args.preview->parsed()) {
            return dispatch_preview(args, opts, preset, has_platform, cli_cmd);
        }
        return dispatch_segfree(args, opts, preset, has_platform);
    } catch (const InputValidationError& e) {
        // Input errors go to stderr so pipelines that keep stderr see the cause.
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    } catch (const std::bad_alloc&) {
        spdlog::error(
            "Out of memory: the allocation failed before the run could finish. "
            "Run on a smaller window (--crop auto), use fewer threads (--threads), "
            "skip the NCV colours (--ncv-method no) or drop -p/--plot; "
            "`baysor run --dry-run` predicts the peak memory for the same arguments.");
        return 1;
    } catch (const std::exception& e) {
        spdlog::error("{}", e.what());
        return 1;
    } catch (...) {
        spdlog::error("Unknown error"); // GCOVR_EXCL_LINE: unreachable
        return 1; // GCOVR_EXCL_LINE: unreachable
    }
}
