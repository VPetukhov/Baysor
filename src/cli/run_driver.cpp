#include "baysor/cli/run_driver.h"

#include "baysor/chunked/chunks.h"
#include "baysor/pipeline/chunk_run.h"
#include "baysor/utils/progress.h"
#include "baysor/utils/run_control.h"
#include "baysor/data_loading/sections.h"
#include "baysor/data_loading/crop.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/dataset_checks.h"
#include "baysor/data_loading/gene_map.h"
#include "baysor/data_loading/min_molecules.h"
#include "baysor/reporting/reports.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/utils/docs_links.h"
#include "baysor/utils/file_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/strings.h"
#include "baysor/utils/thread_pool.h"

#include "git_commit.h"  // written at build time by cmake/git_commit.cmake

#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>

#include <fmt/format.h>
#include <iostream>
#include <tuple>
#include <utility>

namespace baysor {

int resolve_thread_count(int requested) {
    if (requested > 0) return requested;
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        // stoi takes the first entry of a list ("8,4"); malformed values are ignored.
        try {
            int n = std::stoi(env);
            if (n > 0) return n;
        } catch (...) {}
    }
    return default_thread_count();
}

/// One-line migration hint for known Julia-era flags that CLI11 rejects. These
/// appear in the 10x guide, old issues and the nf-core module.
std::string julia_flag_hint(int argc, char* argv[]) {
    static const std::pair<const char*, const char*> known[] = {
        {"--save-polygons", "use --polygon-format FeatureCollection"},
        {"--no-ncv-estimation", "use --ncv-method no"},
        {"--no-ncv", "use --ncv-method no"},
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        for (const auto& [flag, hint] : known) {
            if (arg == flag || arg.rfind(std::string(flag) + "=", 0) == 0) {
                return std::string("Julia-era flag '") + flag +
                       "' is not supported by the C++ Baysor: " + hint +
                       ". See " + docs_url("migrating") + ".";
            }
        }
        if (arg == "--tol" || arg.rfind("--tol=", 0) == 0) {
            return "Removed flag '--tol': use --iters auto (the default) for plateau stopping, "
                   "or --iters 500 for the previous fixed default. See " + docs_url("migrating", "iteration-default") + ".";
        }
        if (arg.rfind("--config.", 0) == 0) {
            return "Julia-era dotted overrides such as '" + arg +
                   "' are not supported: use the flat CLI flags or edit the TOML "
                   "config passed with -c. See " + docs_url("migrating") + ".";
        }
        if (arg == "-i") {
            return "Julia-era flag '-i' (iterations) is now '--iters'. See " + docs_url("migrating") + ".";
        }
        if (arg == "-n") {
            return "Julia-era flag '-n' (cluster count) is now '--n-clusters'. See " + docs_url("migrating") + ".";
        }
    }
    return "";
}

/// True when JULIA_NUM_THREADS is set but neither --threads nor OMP_NUM_THREADS
/// is (the nf-core module's failure mode).
static bool julia_threads_env_ignored(int requested_threads) {
    return std::getenv("JULIA_NUM_THREADS") != nullptr &&
           requested_threads <= 0 && std::getenv("OMP_NUM_THREADS") == nullptr;
}

/// Start the global thread pool and log how many workers it has.
void start_thread_pool(int n_threads, int requested_threads) {
    set_thread_pool_size(n_threads);
    spdlog::info("Using {} threads", n_threads);
    if (julia_threads_env_ignored(requested_threads)) {
        spdlog::warn("JULIA_NUM_THREADS is set but the C++ Baysor ignores it; use --threads or "
                     "OMP_NUM_THREADS. Using {} threads from the physical cores.", n_threads);
    }
}

// Log level: BAYSOR_LOG_LEVEL (trace/debug/info/warn/error/critical/off),
// default info. `debug` restores the per-iteration lines for development.
spdlog::level::level_enum resolve_log_level() {
    const char* env = std::getenv("BAYSOR_LOG_LEVEL");
    if (env == nullptr || *env == '\0') return spdlog::level::info;
    const std::string name = to_lower(env);
    const auto level = spdlog::level::from_str(name);
    // from_str maps unknown names (and spdlog's short "err") to off; the
    // accepted names stay exactly the documented ones.
    if ((level == spdlog::level::off && name != "off") || name == "err") {
        spdlog::warn("Unknown BAYSOR_LOG_LEVEL '{}', using info", name);
        return spdlog::level::info;
    }
    return level;
}

// Stain images of the reports, checked before the (possibly long) run so that
// a wrong path or a missing pixel size fails early.
std::vector<StainImageSpec> checked_stain_specs(const PlottingOptions& opts, bool used) {
    auto specs = stain_specs_from_options(opts);
    for (const auto& s : specs) {
        if (!std::filesystem::is_regular_file(s.path)) {
            throw std::runtime_error("Image '" + s.name + "' not found: " + s.path);
        }
    }
    if (!specs.empty() && !used) {
        spdlog::warn("--image is used only by the HTML reports; add --plot to write them");
    }
    return specs;
}

// Write an HTML report atomically; a failed write throws, and the run reports
// it as a failed optional report stage.
void write_report_file(const std::string& path, const std::string& html, const std::string& what) {
    write_text_file_atomically(path, html);
    spdlog::info("Wrote {} '{}' ({:.1f} MB)", what, path, html.size() / 1e6);
}


/// Provenance record of a run, next to the results: version, git commit, the
/// full command, the thread count and the input (and prior) file sizes. Kept
/// out of the parameter dump so that default dumps stay byte-identical.
void write_run_info(const std::string& path, const std::string& cli_cmd,
                           int n_threads, const std::string& input_path,
                           const PriorInputOptions& prior,
                           const nlohmann::json& extra) {
    nlohmann::json info;
    info["baysor_version"] = BAYSOR_VERSION;
    info["git_commit"] = BAYSOR_GIT_COMMIT;
    info["command"] = cli_cmd;
    info["threads"] = n_threads;
    auto describe_file = [](const std::string& p) {
        nlohmann::json f;
        f["path"] = p;
        std::error_code ec;
        const auto size = std::filesystem::file_size(p, ec);
        f["size_bytes"] = ec ? nlohmann::json(nullptr) : nlohmann::json(size);
        return f;
    };
    info["input"] = describe_file(input_path);
    if (prior.type == PriorInputType::Image || prior.type == PriorInputType::Boundary) {
        info["prior"] = describe_file(prior.path);
    }
    if (extra.is_object()) {
        for (const auto& [key, value] : extra.items()) info[key] = value;
    }
    write_text_file_atomically(path, info.dump(2) + "\n");
}


TissueSections detect_tissue(const std::string& coordinates, const RunOptions& opts) {
    DatasetSummary summary;
    SectionDetection det;
    ChunkGrid plan_grid;
    // The density of the -m estimate, in the same pass when the scale is known.
    const double scale = opts.segmentation.scale;
    std::optional<FineGridBuilder> density;
    if (scale > 0 && std::isfinite(scale)) {
        density.emplace(density_counter_cell(scale), kMinMoleculesDensityMaxBins);
    }
    FineGridBuilder* density_ptr = density ? &*density : nullptr;
    if (!opts.sections.independent) {
        // No section detection: count the molecules on a density grid and build one
        // section over the whole dataset (no detection, no mask, no files).
        const DensityGrid grid = scan_density_grid(coordinates, opts.molecules, SectionParams{},
                                                   &summary, nullptr, density_ptr);
        det = single_section_detection(grid);
        plan_grid = chunk_grid_from_detection(grid, det);
    } else {
        const SectionParams params = section_params(opts.sections);
        FineGrid fine;
        const DensityGrid grid = scan_density_grid(coordinates, opts.molecules, params, &summary,
                                                  &fine, density_ptr);
        det = detect_sections(grid, &fine, params);
        plan_grid = chunk_grid_from_detection(det.grid, det);
    }
    TissueSections out;
    if (density) {
        const FineGrid counts = density->finish();
        out.density_n = density_cell_molecules(counts, scale);
        out.density_scale = scale;
        out.density_exact = counts.level == 0;
    }
    out.det = std::move(det);
    out.plan_grid = std::move(plan_grid);
    out.summary = summary;
    out.n_dims = summary.has_z ? 3 : 2;
    out.n_genes = summary.n_genes;
    return out;
}

/// The section table's predicted peaks from the chunk plan's one model.
SectionPeaks peaks_from_prediction(const SectionDetection& det,
                                     const ChunkPlanPrediction& prediction) {
    SectionPeaks peaks;
    for (const auto& c : det.sections) {
        const ChunkPeakInfo* info = prediction.section(c.id);
        peaks.per_section.push_back(info != nullptr ? static_cast<double>(info->bytes) : 0.0);
    }
    peaks.whole = static_cast<double>(prediction.whole.bytes);
    return peaks;
}

/// The section table followed by its diagnostics: (line, is_warning) pairs
/// for the log and the dry run's stdout.
std::vector<SectionMessage> section_report_lines(const SectionDetection& det,
                                                 const SectionPeaks& peaks) {
    std::vector<SectionMessage> lines;
    for (const auto& line : format_section_table(det, peaks))
        lines.push_back({false, line});
    for (auto& m : section_messages(det, peaks))
        lines.push_back(std::move(m));
    return lines;
}

/// Log the section table and messages and write sections.json / sections.png
/// with the chunk plan's predicted peaks.
void write_planned_sections(TissueSections& sections,
                              const ChunkPlanPrediction& prediction,
                              const std::string& output) {
    if (!sections.det.sections.empty()) {
        sections.peaks = peaks_from_prediction(sections.det, prediction);
    }
    const SectionDetection& det = sections.det;
    for (const auto& m : section_report_lines(det, sections.peaks)) {
        if (m.warning) spdlog::warn("{}", m.text); else spdlog::info("{}", m.text);
    }
    const std::filesystem::path dir(output);
    write_text_file_atomically((dir / "sections.json").string(),
                               sections_json(det, sections.peaks));
    const std::vector<std::uint8_t> png = sections_png(det);
    write_text_file_atomically((dir / "sections.png").string(),
                               std::string(png.begin(), png.end()));
    spdlog::info("Tissue sections: sections.png and sections.json written.");
}

/// Apply `--crop auto[:N]` to the molecule input options.
///
/// The chosen window is written into the coordinate bounds, so loading, the
/// prior and the parameter dump all see the same explicit bounds. `--crop auto`
/// is deterministic for the same input, so a `--resume` of a cropped run picks
/// the same window again and the scratch's bounds still match.
void apply_auto_crop(
    const std::string& path,
    const std::string& spec,
    RunOptions& opts,
    bool written_to_dump
) {
    AutoCropRequest request = parse_crop_spec(spec);
    spdlog::info("Choosing an automatic crop of about {} molecules from '{}'...",
                 request.target_molecules, path);
    AutoCropResult crop = select_auto_crop(path, opts.molecules, request);
    spdlog::info("{}", format_auto_crop(crop));
    if (!crop.cropped) return;

    std::tie(opts.molecules.x_min, opts.molecules.x_max,
             opts.molecules.y_min, opts.molecules.y_max) =
        std::tuple{crop.x_min, crop.x_max, crop.y_min, crop.y_max};
    if (crop.is_3d) {
        std::tie(opts.molecules.z_min, opts.molecules.z_max) = std::tuple{crop.z_min, crop.z_max};
    }
    spdlog::info("Auto crop bounds{}: {}", written_to_dump ? " (recorded in the params dump)" : "",
                 auto_crop_bounds_args(crop));
}

// Quotes `arg` for a POSIX shell if needed.
std::string shell_quote(const std::string& arg) {
    if (!arg.empty() && arg.find_first_not_of(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-+=/.,:%@") == std::string::npos) {
        return arg;
    }
    std::string out = "'";
    for (char c : arg) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
}

void check_run_options(const RunOptions& opts) {
    if (opts.sections.independent &&
        (!std::isfinite(opts.sections.gap) || opts.sections.gap <= 0)) {
        throw std::invalid_argument(
            "[sections] gap must be a positive number.");
    }
    const ChunkModelInputs model_inputs = chunk_model_inputs(opts, 0, 0, false);
    const ChunkMinMemoryLimit minimum = chunk_min_memory_limit(1, 0.0, 0, 0, &model_inputs);
    if (minimum.stage != nullptr && opts.chunks.memory_limit < minimum.bytes) {
        // The suggestion is rounded up to whole MiB so that it can be typed.
        const std::int64_t mib = 1LL << 20;
        const std::int64_t suggest_mib = (minimum.bytes + mib - 1) / mib;
        throw std::invalid_argument(fmt::format(
            "--memory-limit {} is below the smallest workable limit {} B: the {} "
            "stage needs {} before the first row plus {} B per row, so even a {}-row "
            "chunk does not fit (a dataset with many genes needs more). Use "
            "--memory-limit {}M or more (a larger limit gives larger and fewer "
            "chunks).",
            format_bytes(static_cast<double>(opts.chunks.memory_limit)),
            format_count(minimum.bytes), minimum.stage->stage,
            format_bytes(minimum.fixed_bytes),
            static_cast<std::int64_t>(minimum.stage->bytes_per_row), minimum.rows, suggest_mib));
    }
    if (opts.chunks.molecules < 0) {
        throw std::invalid_argument("[chunks] molecules must be a positive number "
                                    "or 0 to derive it from --memory-limit.");
    }
    if (opts.chunks.halo == 0) {
        throw std::invalid_argument("[chunks] halo must be positive, or unset for "
                                    "6 x scale.");
    }
}

int cmd_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    bool resume,
    const std::string& resume_cmd,
    int n_threads
) {
    using run_control::set_stage;
    const bool plot = args.plot;

    // Written first, so that a failed run keeps a record of its parameters;
    // rewritten below with the effective values.
    save_params_toml(opts, cli_cmd, out_paths.params_dump);
    write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior);

    // Option checks first, then the automatic crop, then loading (with the
    // validation of the input rows), as in --dry-run and preview.
    fill_and_check_molecule_input_options(opts.molecules);
    fill_and_check_prior_input_options(opts.prior, opts.molecules.min_molecules_per_cell);
    parse_scale_std(opts.segmentation.scale_std, 1.0);  // throws on an invalid value, before loading
    check_segmentation_options(opts.segmentation);
    check_gene_filter_options(opts.molecules.gene_filter);
    const auto stain_specs = checked_stain_specs(opts.plotting, plot);
    std::optional<GeneMap> gene_map;
    if (!opts.molecules.gene_map.empty()) {
        gene_map = load_gene_map(opts.molecules.gene_map);
        write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior,
                       {{"gene_map", gene_map_run_info(*gene_map)}});
    }

    if (!args.crop.empty()) {
        set_stage("choosing the automatic crop");
        apply_auto_crop(coordinates, args.crop, opts, /*written_to_dump=*/true);
        save_params_toml(opts, cli_cmd, out_paths.params_dump);
    }

    if (opts.sections.independent) {
        set_stage("finding the tissue sections");
        spdlog::info("Finding the tissue sections (one pass over the input)...");
    } else {
        set_stage("loading data");
    }
    TissueSections sections = detect_tissue(coordinates, opts);
    const bool composition_k_auto = opts.plotting.gene_composition_neighborhood <= 0;
    // Resolve the plotting options and their checks before the chunk plan and
    // the store (the params dump records the resolved values), with the
    // one-chunk section's error wording for an invalid value. With -m auto
    // they follow the estimate, made by prepare_chunks once the scale is known.
    set_stage("loading data");
    const bool m_auto = is_auto_min_molecules(opts.molecules.min_molecules_per_cell);
    if (!m_auto) {
        fill_and_check_plotting_options(opts.plotting, opts.molecules.min_molecules_per_cell,
                                        sections.n_genes);
        save_params_toml(opts, cli_cmd, out_paths.params_dump);
    } else {
        check_plotting_options(opts.plotting);
    }

    set_stage("planning the chunks");
    ChunkPreparation chunk_work = prepare_chunks(sections, coordinates, opts,
                                                 /*need_tables=*/true, args.plot);
    chunk_work.auto_composition_neighborhood = composition_k_auto;
    if (m_auto) {
        fill_and_check_plotting_options(opts.plotting, opts.molecules.min_molecules_per_cell,
                                        sections.n_genes);
        save_params_toml(opts, cli_cmd, out_paths.params_dump,
                         min_molecules_dump_comments(chunk_work.m_estimate));
    }
    if (opts.sections.independent) {
        write_planned_sections(sections, chunk_work.prediction, args.output);
    }

    return run_chunked_run(coordinates, opts, args, out_paths, cli_cmd, resume, resume_cmd,
                           n_threads, stain_specs, sections, chunk_work, gene_map);
}

// `baysor run --dry-run`: the same option checks and crop as a run, then the
// resource estimate and the chunk plan from a cheap pass over the input.
// Writes nothing to disk.

int dry_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    int n_threads
) {
    fill_and_check_molecule_input_options(opts.molecules);
    fill_and_check_prior_input_options(opts.prior, opts.molecules.min_molecules_per_cell);
    parse_scale_std(opts.segmentation.scale_std, 1.0);  // throws on an invalid value, before loading
    check_segmentation_options(opts.segmentation);
    check_gene_filter_options(opts.molecules.gene_filter);
    checked_stain_specs(opts.plotting, args.plot);
    if (!args.crop.empty()) {
        apply_auto_crop(coordinates, args.crop, opts);
    }
    // The tissue sections and the dataset summary, in one pass over the input.
    TissueSections tissue = detect_tissue(coordinates, opts);
    const DatasetSummary& summary = tissue.summary;
    // With -m auto the plotting options follow the estimate (prepare_chunks).
    const bool m_auto = is_auto_min_molecules(opts.molecules.min_molecules_per_cell);
    if (!m_auto) {
        fill_and_check_plotting_options(opts.plotting, opts.molecules.min_molecules_per_cell,
                                        summary.n_genes);
    } else {
        check_plotting_options(opts.plotting);
    }
    const int n_dims = summary.has_z ? 3 : 2;
    const MemoryBudget budget = query_memory_budget();
    std::cout << "Dry run: estimating resources, no segmentation is performed.\n\n";
    std::cout << "  molecules        " << format_count(summary.n_molecules)
              << "  (kept after --min-qv, coordinate bounds and gene filters)\n";
    std::cout << "  genes            " << format_count(std::max(summary.n_genes, 0))
              << "  (after --min-molecules-per-gene and --exclude-genes)\n";
    if (summary.n_model_genes >= 0) {
        std::cout << "  segmentation     " << format_count(summary.n_model_genes)
                  << " gene labels (--gene-map)\n";
    }
    std::cout << "  dimensions       " << (n_dims >= 3 ? "3D" : "2D") << "\n";
    std::cout << "  threads          " << std::max(n_threads, 1) << "\n";
    std::cout << "  NCV colours      ";
    if (opts.plotting.ncv_method == "no") std::cout << "off (--ncv-method no)";
    else std::cout << (opts.plotting.ncv_method == "full" ? "full" : "fast");
    std::cout << "\n";
    std::cout << "  plot report      " << (args.plot ? "on (-p)" : "off") << "\n";
    std::cout << "  expected counts  "
              << (opts.segmentation.expected_counts ? "on" : "off (--no-expected-counts)")
              << "\n\n";
    if (budget.known) {
        std::cout << "Memory available     " << format_bytes(budget.available_bytes);
        if (budget.mem_available_bytes >= 0)
            std::cout << "   (MemAvailable " << format_bytes(budget.mem_available_bytes) << ")";
        if (budget.cgroup_limit_bytes > 0) {
            std::cout << "\n                     cgroup limit "
                      << format_bytes(budget.cgroup_limit_bytes);
            if (budget.cgroup_used_bytes >= 0)
                std::cout << ", in use " << format_bytes(budget.cgroup_used_bytes);
        }
        std::cout << "\n\n";
    } else {
        std::cout << "Memory available     unknown (no /proc/meminfo or cgroup limit).\n\n";
    }
    const SectionDetection& sections = tissue.det;
    try {
        const ChunkPreparation chunks = prepare_chunks(
            tissue, coordinates, opts, /*need_tables=*/false, args.plot);
        if (m_auto) {
            fill_and_check_plotting_options(opts.plotting, opts.molecules.min_molecules_per_cell,
                                            summary.n_genes);
            std::cout << "-m auto: " << min_molecules_summary(chunks.m_estimate) << ".\n";
            for (const auto& w : chunks.m_estimate.warnings) spdlog::warn("-m auto: {}", w);
            std::cout << "\n";
        } else {
            warn_about_min_molecules(opts.molecules.min_molecules_per_cell, chunks.m_estimate);
        }
        const std::vector<std::string> plan_lines = chunk_plan_lines(chunks.plan);
        if (opts.sections.independent) {
            const SectionPeaks peaks = peaks_from_prediction(sections, chunks.prediction);
            for (const auto& m : section_report_lines(sections, peaks)) {
                if (m.warning) spdlog::warn("{}", m.text); else std::cout << m.text << "\n";
            }
            std::cout << "\n";
        }
        std::cout << "Chunk plan (dry run, written nowhere): "
                  << (plan_lines.empty() ? std::string() : plan_lines.front()) << "\n";
        for (std::size_t i = 1; i < plan_lines.size(); ++i) std::cout << plan_lines[i] << "\n";
        const ChunkModelInputs model_inputs =
            chunk_model_inputs(opts, summary.n_genes, n_dims, args.plot);
        for (const auto& line : format_chunk_em_residency(
                 chunks.plan, opts.segmentation.n_clusters, opts.chunks.memory_limit,
                 model_inputs.prior))
            std::cout << line << "\n";
        if (!chunks.prediction.stages.empty()) {
            std::ostringstream stages;
            std::int64_t largest = 0;
            std::string binding;
            for (const auto& stage : chunks.prediction.stages) {
                if (stages.tellp() > 0) stages << "; ";
                stages << stage.stage << " " << format_bytes(static_cast<double>(stage.bytes));
                if (stage.bytes > largest) {
                    largest = stage.bytes;
                    binding = stage.stage;
                }
            }
            std::cout << "Section-wide stages (chunk peak aside): " << stages.str()
                      << " (binding: " << binding << ").\n";
        }
        if (args.output_style == OutputStyle::Legacy && args.count_matrix_format == "loom") {
            std::int64_t predicted_cells = 0;
            for (const auto& chunk : chunks.plan.chunks) predicted_cells += chunk.predicted_cells_init;
            LoomSizeInputs loom;
            loom.n_genes = summary.n_genes;
            loom.n_molecules = summary.n_molecules;
            loom.plan_cells = static_cast<double>(predicted_cells);
            for (const auto& sec : sections.sections) {
                loom.tissue_molecules += static_cast<double>(sec.n_tissue_molecules);
                loom.tissue_area += sec.tissue_area;
            }
            if (loom.tissue_area <= 0.0) {
                // `--no-independent-sections` has no tissue bins: the occupied
                // bins of the density grid stand in for the tissue area.
                const double bin = sections.grid.bin_size();
                std::int64_t occupied = 0;
                for (const auto count : sections.grid.counts) {
                    if (count > 0) ++occupied;
                }
                loom.tissue_area = static_cast<double>(occupied) * bin * bin;
                if (loom.tissue_molecules <= 0.0)
                    loom.tissue_molecules = static_cast<double>(summary.n_molecules);
            }
            loom.multi_section = sections.sections.size() > 1;
            loom.expected_counts = opts.segmentation.expected_counts;
            loom.gene_counts = &summary.gene_counts;
            // The cell scale the plan was built with: the option, or the prior
            // estimate the tables pass resolved (the same median read_chunk_tables
            // takes), or the halo the plan carries (h = 6 x scale).
            loom.scale_um = opts.segmentation.scale;
            if (loom.scale_um <= 0) {
                std::vector<double> scales;
                for (const auto& table : chunks.tables.sections) {
                    if (table.scale > 0) scales.push_back(table.scale);
                }
                if (!scales.empty()) {
                    std::nth_element(scales.begin(), scales.begin() + scales.size() / 2,
                                     scales.end());
                    loom.scale_um = scales[scales.size() / 2];
                } else if (opts.chunks.halo <= 0 && chunks.plan.halo_um > 0) {
                    loom.scale_um = chunks.plan.halo_um / 6.0;
                }
            }
            std::cout << format_loom_dry_run(loom);
        }
        // Every scratch file a chunked run writes: the same estimate
        // the store's free-space check uses.
        const std::int64_t scratch = estimated_scratch_bytes(
            chunks.plan, store_record_bytes(coordinates, opts, summary.has_z),
            opts.segmentation.expected_counts);
        const double plan_peak = static_cast<double>(chunks.prediction.whole.bytes);
        std::cout << "Chunk scratch: about " << format_bytes(static_cast<double>(scratch))
                  << " for " << chunks.plan.chunks.size() << " chunk file(s): the .mol "
                     "store, the phase-1 .nbr and the "
                     "fits' .nzg/.mrfg caches, the segmentation's .seg files and the "
                     "finalisation's cells and polygon streams; "
                     "the largest chunk is predicted to peak at "
                  << format_bytes(static_cast<double>(
                         chunks.prediction.largest_chunk.bytes)) << ".\n";
        std::cout << "Predicted peak RSS   " << format_bytes(plan_peak)
                  << "   (binding stage: "
                  << (chunks.prediction.whole.stage.empty()
                          ? std::string("-") : chunks.prediction.whole.stage)
                  << ")\n";
        std::cout << format_chunk_verdict(plan_peak,
                                          static_cast<double>(opts.chunks.memory_limit),
                                          budget);
    } catch (const std::exception& e) {
        std::cerr << "Error: the chunk plan is not available: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

// Output directory, log file, signals and resume state of `baysor run`, then cmd_run.
int run_command(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    bool resume,
    const std::string& cli_cmd,
    const std::string& resume_cmd,
    int n_threads
) {
    // Output directory and log file first: every message of the run, and any
    // error, reaches the log.
    const auto out_paths = get_output_paths(args.output, args.output_style, args.count_matrix_format);
    {
        std::error_code ec;
        std::filesystem::create_directories(args.output, ec);
        if (ec) {
            spdlog::error("Could not create output directory '{}': {}", args.output, ec.message());
            return 1;
        }
    }
    // The dual logger: console + log file, every message once.
    // A resumed run appends to the log of the interrupted one.
    std::shared_ptr<spdlog::sinks::basic_file_sink_mt> file_sink;
    try {
        // The console sink is wrapped so that log messages do not garble the
        // interactive progress bar on stderr.
        auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
        // Info and below on stdout, warnings and errors on stderr only (see
        // max_level_sink: otherwise every error is printed twice on a
        // terminal); pipelines that keep stderr see the reason, the log file
        // keeps every message once.
        auto guarded_console = progress::max_level_sink(progress::guard_sink(console_sink),
                                                        spdlog::level::info);
        auto stderr_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        auto guarded_stderr = progress::guard_sink(stderr_sink);
        guarded_stderr->set_level(spdlog::level::warn);
        file_sink         = std::make_shared<spdlog::sinks::basic_file_sink_mt>(
                                out_paths.log_file, /*truncate=*/!resume);
        auto logger = std::make_shared<spdlog::logger>(
                          "baysor", spdlog::sinks_init_list{guarded_console, guarded_stderr, file_sink});
        const auto level = resolve_log_level();
        logger->set_level(level);
        logger->flush_on(level);
        spdlog::set_default_logger(logger);
    } catch (const spdlog::spdlog_ex& e) {
        spdlog::error("Cannot write the log file '{}': {}", out_paths.log_file, e.what());
        return 1;
    }

    // Before any other thread starts: the threads inherit the signal mask.
    run_control::install_signal_handling();
    if (resume) spdlog::info("==================== resumed run ====================");
    spdlog::info("Baysor {} (git {}): {}", BAYSOR_VERSION, BAYSOR_GIT_COMMIT, cli_cmd);
    start_thread_pool(n_threads, opts.threads);
    for (const auto& note : args.notes) spdlog::info("{}", note);

    // The chunked run sets the exit note (where its scratch is and the
    // command that resumes the run) before the store; every failure or
    // interruption that leaves finished work prints it.
    auto log_hint = [&]() {
        const std::string note = run_control::exit_note();
        if (!note.empty()) spdlog::error("{}", note);
    };
    try {
        return cmd_run(coordinates, opts, args, out_paths, cli_cmd, resume, resume_cmd, n_threads);
    } catch (const RunInterrupted& e) {
        spdlog::error("Interrupted by {} during {}.", run_control::signal_name(e.signal), run_control::stage());
        const std::string note = run_control::exit_note();
        if (!note.empty()) {
            spdlog::error("{}", note);
        } else {
            spdlog::error("The run stopped before it saved any progress: it has to start from "
                          "the beginning.");
        }
        return e.exit_code();
    } catch (const InputValidationError& e) {
        // Errors of the inputs go to stderr, so that pipelines that keep stderr
        // see the cause, and to the log. Errors raised after the store started
        // (a prior covering almost no molecules, a segmentation with 0 cells)
        // leave the scratch behind; the hint names its directory.
        std::cerr << "Error: " << e.what() << "\n";
        spdlog::logger("baysor", file_sink).error("{}", e.what());
        log_hint();
        return 1;
    } catch (const std::bad_alloc&) {
        spdlog::error("Out of memory during {}.", run_control::stage());
        log_hint();
        return 1;
    } catch (const std::exception& e) {
        spdlog::error("Error during {}: {}", run_control::stage(), e.what());
        log_hint();
        return 1;
    }
}

}  // namespace baysor
