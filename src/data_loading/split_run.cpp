#include "baysor/data_loading/split_run.h"

#include "baysor/cli/run_driver.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/segmentation_run.h"
#include "baysor/reporting/color_utils.h"
#include "baysor/reporting/component_merge.h"
#include "baysor/reporting/report_image.h"
#include "baysor/reporting/reports.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/options.h"
#include "baysor/utils/run_control.h"
#include "baysor/utils/strings.h"
#include "baysor/utils/xoshiro.h"

#include "git_commit.h"  // written at build time by cmake/git_commit.cmake

#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

/// Written into a component's directory when its outputs are complete; read
/// by --resume to skip the component.
const char* const kComponentDoneFile = "component.json";

nlohmann::json summary_to_json(const SegmentationSummary& s) {
    return {{"molecules", s.n_molecules}, {"genes", s.n_genes}, {"dims", s.n_dims},
            {"cells", s.n_cells}, {"max_cell_label", s.max_cell_label}, {"scale", s.scale},
            {"scale_std", s.scale_std}, {"n_cells_init", s.n_cells_init}, {"iterations", s.n_iters},
            {"seconds", s.seconds}};
}

SegmentationSummary summary_from_json(const nlohmann::json& j) {
    SegmentationSummary s;
    s.n_molecules = j.at("molecules").get<std::int64_t>();
    s.n_genes = j.at("genes").get<int>();
    s.n_dims = j.at("dims").get<int>();
    s.n_cells = j.at("cells").get<int>();
    s.max_cell_label = j.at("max_cell_label").get<int>();
    s.scale = j.at("scale").get<double>();
    s.scale_std = j.at("scale_std").get<std::string>();
    s.n_cells_init = j.at("n_cells_init").get<int>();
    s.n_iters = j.at("iterations").get<int>();
    s.seconds = j.at("seconds").get<double>();
    return s;
}

/// "Piece 1 of 4 is complete and kept." / "Pieces 1-3 of 4 are ...".
static std::string finished_components(int n_done, int n_components) {
    const std::string of = " of " + std::to_string(n_components);
    return n_done == 1 ? "Piece 1" + of + " is complete and kept."
                       : "Pieces 1-" + std::to_string(n_done) + of + " are complete and kept.";
}

/// Run path relative to `base` for the links of the overview report.
static std::string relative_link(const std::string& path, const std::string& base) {
    std::error_code ec;
    const auto rel = std::filesystem::relative(path, base, ec);
    return ec ? path : rel.generic_string();
}

static std::string joined(const std::vector<std::string>& items) {
    std::string s;
    for (const auto& item : items) s += (s.empty() ? "" : "; ") + item;
    return s;
}

static std::string component_status(const ComponentRun& run) {
    return !run.failure.empty() ? "failed: " + run.failure
         : run.kept ? "kept from an earlier run"
         : run.exit_code == 0 ? "complete" : "completed with errors";
}

/// Merge the per-component files of one kind into `out`; components without
/// the file are skipped (and named in a warning when `expected`). Returns
/// false when no component has it.
static bool merge_component_files(
    const std::vector<ComponentRun>& runs,
    std::string OutputPaths::*member,
    const std::string& out,
    const std::string& what,
    bool expected,
    const std::function<void(const std::vector<ComponentFile>&, const std::string&)>& merge
) {
    std::vector<ComponentFile> files;
    std::string missing;
    for (const auto& run : runs) {
        if (!run.failure.empty()) continue;
        const std::string& path = run.paths.*member;
        if (!path.empty() && std::filesystem::exists(path)) {
            files.push_back({path, run.id, run.cell_offset});
        } else {
            missing += (missing.empty() ? "" : ", ") + std::to_string(run.id);
        }
    }
    if (files.empty()) return false;
    if (expected && !missing.empty()) {
        spdlog::warn("The merged {} has no entries of piece(s) {}: their file is missing.", what, missing);
    }
    const auto t0 = std::chrono::steady_clock::now();
    merge(files, out);
    spdlog::info("Merged the {} of {} pieces into '{}' ({:.1f} s).", what, files.size(), out,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

void assign_cell_offsets(std::vector<ComponentRun>& runs) {
    std::int64_t offset = 0;
    for (auto& run : runs) {
        run.cell_offset = offset;
        offset += run.summary.max_cell_label;
    }
}

/// Merge the per-component outputs of a split run into the top-level files,
/// write run_info.json and (with --plot) the overview report. Shared by the
/// plain split run and the chunked one (whose chunked pieces are components).
int merge_split_runs(
    const std::string& coordinates,
    const RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    int n_threads,
    const TissueComponents& tissue,
    std::vector<ComponentRun>& runs,
    RunCheckpoints& checkpoints,
    const nlohmann::json& chunks_block
) {
    using run_control::set_stage;
    namespace fs = std::filesystem;
    const ComponentDetection& det = tissue.det;
    const int n_components = static_cast<int>(runs.size());
    int n_with_errors = 0, n_failed = 0;
    for (const auto& run : runs) {
        if (!run.failure.empty()) ++n_failed;
        else if (run.exit_code == kExitCompletedWithErrors) ++n_with_errors;
    }
    // Cells of piece c are numbered after those of pieces 1..c-1.
    assign_cell_offsets(runs);
    const std::int64_t total_cells =
        runs.empty() ? 0 : runs.back().cell_offset + runs.back().summary.max_cell_label;

    run_control::set_exit_note("All pieces are complete and kept; --resume merges them: " +
                               checkpoints.resume_command());
    set_stage("merging the component outputs");
    spdlog::info("Merging the outputs of {} pieces (molecules grouped by piece, in input order within "
                 "each)...", n_components);
    const bool parquet = args.output_style == OutputStyle::Parquet;
    int n_merge_failures = 0;
    auto optional_merge = [&](const std::string& what, const std::function<void()>& fn) {
        try {
            fn();
        } catch (const std::exception& e) {
            spdlog::error("Merging the {} failed: {}. The per-piece files are complete.", what, e.what());
            ++n_merge_failures;
        }
    };
    auto table_merge = [&](const std::vector<ComponentFile>& files, const std::string& out) {
        if (parquet) merge_parquet_tables(files, out); else merge_csv_tables(files, out);
    };
    merge_component_files(runs, &OutputPaths::segmented_df, out_paths.segmented_df, "molecule table", true,
                          table_merge);
    merge_component_files(runs, &OutputPaths::cell_stats, out_paths.cell_stats, "cell stats", true,
                          table_merge);
    if (parquet) {
        optional_merge("polygons", [&]() {
            merge_component_files(runs, &OutputPaths::polygons_2d, out_paths.polygons_2d, "polygons", true,
                                  table_merge);
            merge_component_files(runs, &OutputPaths::polygons_3d, out_paths.polygons_3d, "3D polygons", false,
                                  table_merge);
        });
    } else if (args.polygon_format != PolygonFormat::None) {
        optional_merge("polygons", [&]() {
            merge_component_files(runs, &OutputPaths::polygons_2d, out_paths.polygons_2d, "polygons", true,
                [&](const auto& files, const auto& out) {
                    merge_geojson_polygons(files, out, args.polygon_format, /*stack=*/false);
                });
            merge_component_files(runs, &OutputPaths::polygons_3d, out_paths.polygons_3d, "3D polygons", false,
                [&](const auto& files, const auto& out) {
                    merge_geojson_polygons(files, out, args.polygon_format, /*stack=*/true);
                });
        });
    }
    // The count matrix last, as in a single run.
    if (parquet) {
        merge_component_files(runs, &OutputPaths::counts_expected, out_paths.counts_expected,
                              "expected-count matrix", true, merge_10x_h5_files);
        merge_component_files(runs, &OutputPaths::counts, out_paths.counts, "count matrix", true,
                              merge_10x_h5_files);
    } else if (args.count_matrix_format == "tsv") {
        merge_component_files(runs, &OutputPaths::counts_expected, out_paths.counts_expected,
                              "expected-count matrix", true, merge_tsv_count_matrices);
        merge_component_files(runs, &OutputPaths::counts, out_paths.counts, "count matrix", true,
                              merge_tsv_count_matrices);
    } else {
        merge_component_files(runs, &OutputPaths::counts, out_paths.counts, "count matrix", true,
                              merge_loom_files);
    }

    // run_info.json: the components block.
    nlohmann::json list = nlohmann::json::array();
    for (const auto& run : runs) {
        nlohmann::json item = summary_to_json(run.summary);
        item["id"] = run.id;
        item["directory"] = relative_link(run.dir, args.output);
        item["cell_offset"] = run.cell_offset;
        item["status"] = component_status(run);
        list.push_back(item);
    }
    nlohmann::json extra = {{"components", {{"count", n_components},
                                             {"molecule_order", "grouped by component, input order within each"},
                                             {"list", list}}}};
    if (!chunks_block.empty()) {  // a chunked run: its plan and the process peak, merges included
        extra["chunks"] = chunks_block;
        extra["peak_rss_bytes"] = process_peak_rss_bytes();
    }
    write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior, extra);

    if (args.plot && chunks_block.empty()) {
        optional_merge("overview report", [&]() {
            ComponentsReportInputs report;
            report.schematic_png_uri = png_data_uri(component_schematic(det));
            report.input_path = coordinates;
            report.command = cli_cmd;
            for (const auto& run : runs) {
                ComponentReportRow row;
                row.id = run.id;
                row.n_molecules = run.summary.n_molecules;
                row.n_genes = run.summary.n_genes;
                row.n_cells = run.summary.n_cells;
                row.first_cell = run.cell_offset + 1;
                row.last_cell = run.cell_offset + run.summary.max_cell_label;
                row.scale = run.summary.scale;
                row.n_iters = run.summary.n_iters;
                row.seconds = run.summary.seconds;
                row.status = component_status(run);
                if (fs::exists(run.paths.report)) {
                    row.report = relative_link(run.paths.report, args.output);
                }
                report.rows.push_back(row);
            }
            for (const auto& m : component_messages(det, tissue.peaks, -1.0)) report.notes.push_back(m.text);
            // The report is one small file: it loads no molecules of the
            // whole dataset.
            const std::string html = components_report_html(report);
            write_report_file(out_paths.report, html, "overview report of the components");
        });
    }

    spdlog::info("Results of {} pieces saved to '{}' in {} style ({} cells).", n_components, args.output,
                 to_string(args.output_style), format_count(total_cells));
    set_stage("finishing");
    if (n_failed > 0 || n_with_errors > 0 || n_merge_failures > 0) {
        if (n_failed > 0) {
            spdlog::error("The run completed with errors: {} piece(s) failed a check of their input and are "
                          "not in the merged files (see above); {} piece(s) with failed optional steps, "
                          "{} failed merge(s).", n_failed, n_with_errors, n_merge_failures);
        } else {
            spdlog::error("The run completed with errors: {} piece(s) with failed optional steps, {} "
                          "failed merge(s) (see above). The molecule table, cell stats and count matrix are "
                          "complete.", n_with_errors, n_merge_failures);
        }
        if (n_failed > 0 || n_with_errors > 0) {
            spdlog::error("To redo the failed steps without repeating the segmentation, run: {}",
                          checkpoints.resume_command());
        }
        return kExitCompletedWithErrors;
    }
    return 0;
}

/// A dataset with several tissue pieces: segment each on its own, as a
/// separate `baysor run` on its molecules would (its own gene filter, scale,
/// initial cells, noise model, graph, clusters and NCV), one at a time into
/// <output>/components/<id>/, then merge the outputs into the top-level
/// files. The peak memory is that of the largest component.
int run_split(
    const std::string& coordinates,
    const RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    RunCheckpoints& checkpoints,
    int n_threads,
    const std::vector<StainImageSpec>& stain_specs,
    const TissueComponents& tissue
) {
    using run_control::set_stage;
    namespace fs = std::filesystem;
    const ComponentDetection& det = tissue.det;
    const int n_components = static_cast<int>(det.components.size());
    const auto map = std::make_shared<const ComponentMap>(det.map);
    const bool resume = checkpoints.options().resume;
    // A finished component is kept by --resume only for the same partition and
    // the same parameters, as a checkpoint is; with other output options (in
    // the dump or not) it is segmented again.
    const std::string params_text = params_toml_string(opts, "");
    const std::string outputs_text = fmt::format(
        "style={} plot={} skip_ncv_color={} polygon_format={} count_matrix_format={}",
        to_string(args.output_style), args.plot, opts.plotting.ncv_method == "no",
        to_string(args.polygon_format), args.count_matrix_format);
    Hasher64 map_hasher;
    map_hasher.update_string(det.map.to_json());
    char map_hash[17];
    std::snprintf(map_hash, sizeof map_hash, "%016llx", static_cast<unsigned long long>(map_hasher.digest()));
    const bool default_checkpoint_dir =
        fs::path(checkpoints.options().dir) == fs::path(args.output) / "checkpoint";

    double largest_peak = 0;
    for (double p : tissue.peaks.per_component) largest_peak = std::max(largest_peak, p);
    spdlog::info("The run is split into {} pieces: each is segmented on its own, one at a time, into "
                 "'{}', then the outputs are merged. Predicted peak memory: {} (the largest component; "
                 "{} for the whole dataset at once).", n_components,
                 (fs::path(args.output) / "components").string(), format_bytes(largest_peak),
                 format_bytes(tissue.peaks.whole));

    std::vector<ComponentRun> runs(static_cast<std::size_t>(n_components));
    for (int c = 1; c <= n_components; ++c) {
        ComponentRun& run = runs[static_cast<std::size_t>(c - 1)];
        const ComponentInfo& info = det.components[static_cast<std::size_t>(c - 1)];
        run.id = c;
        run.dir = (fs::path(args.output) / "components" / std::to_string(c)).string();
        run.paths = get_output_paths(run.dir, args.output_style, args.count_matrix_format);
        const fs::path marker = fs::path(run.dir) / kComponentDoneFile;

        if (resume && fs::exists(marker)) {
            nlohmann::json done;
            try {
                std::ifstream f(marker);
                done = nlohmann::json::parse(f);
                run.summary = summary_from_json(done.at("summary"));
            } catch (const std::exception& e) {
                throw CheckpointMismatch("cannot read '" + marker.string() + "': " + e.what() +
                                         ". Remove it to segment component " + std::to_string(c) + " again.");
            }
            if (done.value("map", "") != map_hash) {
                throw CheckpointMismatch("component " + std::to_string(c) + " in '" + run.dir + "' was segmented "
                                         "with another partition into tissue pieces; run without --resume to "
                                         "start again.");
            }
            const auto diffs = compare_run_params(done.value("params", ""), params_text,
                                                  "in component " + std::to_string(c));
            if (!diffs.result.empty()) {
                throw CheckpointMismatch("component " + std::to_string(c) + " in '" + run.dir + "' was segmented "
                                         "with other parameters: " + joined(diffs.result) +
                                         ". Rerun with its parameters, or without --resume to start again.");
            }
            if (diffs.output.empty() && done.value("outputs", "") == outputs_text) {
                run.kept = true;
                spdlog::info("Piece {}/{}: finished by an earlier run ({} molecules, {} cells), kept.", c,
                             n_components, format_count(run.summary.n_molecules),
                             format_count(run.summary.n_cells));
                continue;
            }
            spdlog::info("Piece {}/{}: finished by an earlier run with other output options{}; it is "
                         "segmented again to write its outputs.", c, n_components,
                         diffs.output.empty() ? "" : " (" + joined(diffs.output) + ")");
        }

        std::error_code ec;
        fs::remove(marker, ec);
        fs::create_directories(run.dir, ec);
        if (ec) throw std::runtime_error("cannot create '" + run.dir + "': " + ec.message());
        spdlog::info("==================== piece {}/{}: {} molecules, predicted peak {} ====================",
                     c, n_components, format_count(info.n_molecules),
                     format_bytes(tissue.peaks.per_component[static_cast<std::size_t>(c - 1)]));

        // The readers of the detection pass and of the previous component
        // leave freed buffers in Arrow's pool.
        release_reader_memory();
        release_free_heap();
        RunOptions comp_opts = opts;
        comp_opts.molecules.keep_xy = [map, c](double x, double y) { return map->component_of(x, y) == c; };
        RunArgs comp_args = args;
        comp_args.output = run.dir;
        CheckpointOptions comp_ckpt_opts = checkpoints.options();
        comp_ckpt_opts.dir = default_checkpoint_dir
            ? (fs::path(run.dir) / "checkpoint").string()
            : (fs::path(checkpoints.options().dir) / ("component_" + std::to_string(c))).string();

        // A stop before this component's first checkpoint: say that the
        // finished ones are kept. `run_command` logs the note of the run's last
        // interruption, so nothing is logged twice.
        const std::string kept_note =
            c > 1 ? finished_components(c - 1, n_components) + " " : std::string();
        run_control::set_exit_note(
            c > 1 ? kept_note + "--resume continues with component " + std::to_string(c) + ": " +
                        checkpoints.resume_command()
                  : std::string());
        const auto t0 = std::chrono::steady_clock::now();
        {
            ComponentLogScope log_scope(run.paths.log_file, resume);
            spdlog::info("Baysor {} (git {}): {}", BAYSOR_VERSION, BAYSOR_GIT_COMMIT, cli_cmd);
            spdlog::info("Piece {} of {}: only the molecules of this piece, segmented on their own.",
                         c, n_components);
            save_params_toml(comp_opts, cli_cmd, run.paths.params_dump);
            write_run_info(run.paths.run_info, cli_cmd, n_threads, coordinates, opts.prior,
                           {{"component", c}, {"components", n_components}});
            // Every component starts from the same state as a separate run:
            // the global random stream (duplicate-point jitter, the
            // single-threaded E-step) is reseeded.
            reset_global_xoshiro_rng();
            RunCheckpoints comp_checkpoints(comp_ckpt_opts, checkpoints.resume_command(),
                                            BAYSOR_VERSION);
            try {
                run.exit_code = segment_dataset(coordinates, comp_opts, comp_args, run.paths, cli_cmd,
                                                comp_checkpoints, n_threads, stain_specs, &run.summary);
            } catch (const RunInterrupted&) {
                comp_checkpoints.sync();
                spdlog::error("Interrupted during piece {}/{} ({}).", c, n_components, run_control::stage());
                run_control::set_exit_note(
                    c > 1 || comp_checkpoints.has_checkpoint()
                        ? kept_note + "To continue, run: " + checkpoints.resume_command()
                        : std::string());
                throw;
            } catch (const CheckpointMismatch&) {
                throw;
            } catch (const InputValidationError& e) {
                // A check meant for a whole dataset, applied to this piece alone (prior coverage, 0 cells):
                // the piece is reported, the others are merged.
                comp_checkpoints.sync();
                run.failure = e.what();
                run.exit_code = kExitCompletedWithErrors;
                spdlog::error("Piece {}/{} failed during {}: {} (this check was applied to tissue piece {} "
                              "alone.)", c, n_components, run_control::stage(), run.failure, c);
            } catch (...) {
                comp_checkpoints.sync();
                spdlog::error("Piece {}/{} failed during {}.", c, n_components, run_control::stage());
                if (comp_checkpoints.has_checkpoint() || c > 1) {
                    run_control::set_exit_note(
                        "The finished components are kept; to continue after fixing the problem, run: " +
                        checkpoints.resume_command());
                }
                throw;
            }
        }
        run.summary.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        release_free_heap();
        if (!run.failure.empty()) {
            run.summary.n_molecules = info.n_molecules;
            continue;  // no marker: --resume tries this piece again
        }
        if (run.exit_code != 0 && run.exit_code != kExitCompletedWithErrors) {
            spdlog::error("Piece {}/{} failed (see '{}'); the outputs are not merged.", c, n_components,
                          run.paths.log_file);
            return run.exit_code;
        }
        if (run.exit_code == 0) {
            // With failed optional steps (exit code 3) no marker: --resume
            // redoes them from the component's post-segmentation checkpoint.
            nlohmann::json done = {{"component", c}, {"params", params_text}, {"outputs", outputs_text},
                                   {"map", map_hash}, {"summary", summary_to_json(run.summary)}};
            write_text_file_atomically(marker.string(), done.dump(2) + "\n");
        }
        spdlog::info("Piece {}/{} done: {} molecules, {} genes, {} cells, scale {:.2f} ({:.0f} s).", c,
                     n_components, format_count(run.summary.n_molecules), run.summary.n_genes,
                     format_count(run.summary.n_cells), run.summary.scale, run.summary.seconds);
    }

    if (std::all_of(runs.begin(), runs.end(), [](const ComponentRun& r) { return !r.failure.empty(); })) {
        spdlog::error("Every piece failed a check of its input; nothing is merged.");
        return 1;
    }
    return merge_split_runs(coordinates, opts, args, out_paths, cli_cmd, n_threads, tissue,
                            runs, checkpoints);
}

}  // namespace baysor
