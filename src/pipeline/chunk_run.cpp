#include "baysor/pipeline/chunk_run.h"

#include "baysor/cli/run_driver.h"
#include "baysor/chunked/chunk_fits.h"
#include "baysor/chunked/chunk_ncv.h"
#include "baysor/chunked/chunk_outputs.h"
#include "baysor/chunked/chunk_runner.h"
#include "baysor/chunked/chunk_stitch.h"
#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/dataset_checks.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/chunked/chunk_report.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/reporting/output_stage.h"
#include "baysor/reporting/report_image.h"
#include "baysor/reporting/reports.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/options.h"
#include "baysor/utils/resource_estimate.h"
#include "baysor/utils/run_control.h"
#include "baysor/utils/strings.h"

#include "git_commit.h"  // written at build time by cmake/git_commit.cmake

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <set>
#include <sstream>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

// ============================================================================
// Chunks of a tissue piece above the molecule budget
// ============================================================================

/// The scale a chunk plan can use before the molecules are loaded: --scale,
/// or -1 (it must then be estimated from the prior).
static double chunk_scale_from_options(const RunOptions& opts) {
    return opts.segmentation.scale > 0 ? opts.segmentation.scale : -1.0;
}

/// True when the prior produces a label for every molecule (a column prior,
/// an image mask or a boundary table).
static bool prior_has_labels(const PriorInputOptions& prior) {
    if (prior.type == PriorInputType::Column) return !prior.column_name.empty();
    return prior.type == PriorInputType::Image || prior.type == PriorInputType::Boundary;
}

/// The monolith estimate of every piece, indexed by component id like
/// `masses`: the detection pass already called estimate_for_run for each piece.
static std::vector<double> monolith_peaks_by_component(const TissueComponents& tissue,
                                                       std::size_t n_components) {
    std::vector<double> peaks(n_components, 0.0);
    for (std::size_t k = 0; k < tissue.det.components.size() &&
                            k < tissue.peaks.per_component.size(); ++k) {
        const int id = tissue.det.components[k].id;
        if (id > 0 && static_cast<std::size_t>(id) < peaks.size())
            peaks[static_cast<std::size_t>(id)] = tissue.peaks.per_component[k];
    }
    return peaks;
}

/// The input pass of the chunk tables and of the store: every piece of the
/// detection, the run's filters and prior.
static ChunkScanSpec chunk_scan_spec(const TissueComponents& tissue,
                                     const std::string& coordinates, const RunOptions& opts) {
    ChunkScanSpec spec;
    spec.input = coordinates;
    spec.molecules = opts.molecules;
    spec.prior = opts.prior;
    spec.components = tissue.det.map;
    spec.min_molecules_per_segment = opts.prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
    spec.need_prior_counts = prior_has_labels(opts.prior);
    spec.expected_counts = opts.segmentation.expected_counts;
    spec.memory_limit_bytes = opts.chunks.memory_limit;
    return spec;
}

/// The initial cells per core molecule of the chunked pieces: the planner's
/// per-cell term. The fits compute a piece's `n_cells_init` from the prior
/// counts (or the CLI default without a prior column) and give every chunk its
/// share by row count, so the largest piece ratio bounds every chunk's.
static double chunk_cells_per_row(const std::vector<std::int64_t>& masses,
                                  const std::vector<int>& above, const ChunkTableResult& tables,
                                  const RunOptions& opts) {
    std::int64_t above_mass = 0;
    for (int c : above) above_mass += masses[static_cast<std::size_t>(c)];
    double cells_per_row = 0.0;
    for (int c : above) {
        const std::int64_t mass = masses[static_cast<std::size_t>(c)];
        if (mass <= 0) continue;
        std::vector<std::int64_t> prior_counts;
        for (const auto& t : tables.components) {
            if (t.component != c) continue;
            prior_counts = t.prior_counts;
            break;
        }
        const bool has_counts = !prior_counts.empty();
        if (has_counts) {
            // The tables pass counts the unassigned rows once for the whole
            // input (they carry no prior label to split by); the piece's share
            // is proportional to its molecules. The fits' piece_n_cells_init
            // reads the same number from the stored rows.
            prior_counts[0] = above_mass > 0
                ? static_cast<std::int64_t>(std::llround(
                      static_cast<double>(tables.unassigned_prior_rows) *
                      static_cast<double>(mass) / static_cast<double>(above_mass)))
                : 0;
        }
        const int cells = has_counts
            ? piece_n_cells_init(mass, prior_counts, opts.molecules.min_molecules_per_cell)
            : default_param_value("n_cells_init", opts.molecules.min_molecules_per_cell, mass);
        const double ratio = static_cast<double>(cells) / static_cast<double>(mass);
        if (ratio <= cells_per_row) continue;
        cells_per_row = ratio;
        const std::int64_t active = has_counts ? static_cast<std::int64_t>(std::count_if(
            prior_counts.begin() + 1, prior_counts.end(), [](std::int64_t n) { return n > 0; }))
            : 0;
        spdlog::info("Chunk plan: piece {} has {} molecules and {} initial cells ({:.4f} per "
                     "molecule{}).", c, format_count(mass), format_count(cells), ratio,
                     has_counts ? ", " + format_count(active) + " prior label(s), " +
                                      format_count(prior_counts[0]) + " unassigned molecules"
                                : ", the CLI default without a prior column");
    }
    return cells_per_row;
}

std::vector<std::string> chunk_plan_lines(const ChunkPlan& plan) {
    std::vector<std::string> lines{chunk_summary(plan)};
    const std::string prior_line = chunk_prior_cells_summary(plan);
    if (!prior_line.empty()) lines.push_back(prior_line);
    for (const auto& line : format_chunk_table(plan)) lines.push_back(line);
    return lines;
}

std::int64_t largest_chunk_peak(const ChunkPlan& plan) {
    if (plan.chunks.empty()) return 0;
    return std::max_element(plan.chunks.begin(), plan.chunks.end(),
                            [](const ChunkInfo& a, const ChunkInfo& b) {
                                return a.predicted_peak_bytes < b.predicted_peak_bytes;
                            })->predicted_peak_bytes;
}

/// The plan's notes, and the warnings when the limit or the largest chunk's
/// predicted peak is above the machine's available memory or the peak above the
/// limit.
static void warn_about_the_chunk_plan(const ChunkPlan& plan, const RunOptions& opts) {
    for (const auto& note : plan.notes) spdlog::warn("Chunk plan: {}", note);
    const MemoryBudget budget = query_memory_budget();
    const std::int64_t largest = largest_chunk_peak(plan);
    if (budget.known && !opts.chunks.force_single &&
        static_cast<double>(opts.chunks.memory_limit) > budget.available_bytes) {
        spdlog::warn("Chunk plan: --memory-limit is {} but the machine has {} available; a chunk "
                     "that reaches the limit may not fit.",
                     format_bytes(static_cast<double>(opts.chunks.memory_limit)),
                     format_bytes(budget.available_bytes));
    }
    if (budget.known && largest > 0 && static_cast<double>(largest) > budget.available_bytes) {
        spdlog::warn("Chunk plan: the largest chunk is predicted to peak at {} against {} "
                     "available; use a smaller --memory-limit or --chunk-size.",
                     format_bytes(static_cast<double>(largest)),
                     format_bytes(budget.available_bytes));
    }
    if (largest > 0 && static_cast<double>(largest) > static_cast<double>(opts.chunks.memory_limit)) {
        spdlog::warn("Chunk plan: the largest chunk is predicted to peak at {} above the memory "
                     "limit of {}; this chunk may exceed the limit.",
                     format_bytes(static_cast<double>(largest)),
                     format_bytes(static_cast<double>(opts.chunks.memory_limit)));
    }
}

/// Plan the chunks of the pieces above the budget. For a store (`need_tables`)
/// the gene and prior tables and, when the halo needs it, the scale are
/// computed in streaming passes over the input. For --dry-run the tables are
/// read only when the scale cannot be resolved from the options. Throws when
/// the halo cannot be built (no scale, unsupported prior) or a pass fails.
/// The gene and prior tables of the pieces above the budget: one streaming pass
/// over the input, which also estimates the halo scale from the prior segments
/// when the plan has none. `scale` is updated in place.
void read_chunk_tables(const TissueComponents& tissue, const std::string& coordinates,
                       const RunOptions& opts, std::size_t n_above, bool need_tables,
                       bool need_prior_cells, bool halo_from_scale, double& scale,
                       ChunkPreparation& out) {
    const bool prior_labels = prior_has_labels(opts.prior);
    if (!need_tables && !(halo_from_scale && scale <= 0 && prior_labels) && !need_prior_cells) {
        return;
    }
    ChunkScanSpec spec = chunk_scan_spec(tissue, coordinates, opts);
    spec.estimate_scale_from_prior = opts.prior.estimate_scale_from_prior &&
                                     prior_labels &&
                                     opts.segmentation.scale <= 0;
    spec.table_scale = opts.segmentation.scale;
    spec.need_prior_cells = need_prior_cells;
    spec.plan_grid = &tissue.plan_grid;
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("Chunk tables: a pass over the input for the genes and the prior labels of "
                 "{} piece(s) routed to the chunks...", n_above);
    out.tables = scan_chunk_tables(spec);
    out.has_tables = true;
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("Chunk tables read ({} rows, {} pass(es) over the input, {:.1f} s).",
                 format_count(out.tables.n_rows), out.tables.passes, seconds);
    if (scale > 0) return;
    std::vector<double> scales;
    for (const auto& t : out.tables.components) {
        if (t.scale > 0) scales.push_back(t.scale);
    }
    if (scales.empty()) return;
    std::sort(scales.begin(), scales.end());
    scale = scales[scales.size() / 2];
    spdlog::info("Estimated the chunk halo scale from the prior segments: {:.3f} "
                 "(h = 6 x scale = {:.2f}).", scale, 6.0 * scale);
}

ChunkPreparation prepare_chunks(
    const TissueComponents& tissue,
    const std::string& coordinates,
    const RunOptions& opts,
    bool need_tables
) {
    ChunkPreparation out;
    const bool multi_piece = tissue.det.components.size() >= 2;
    // A single piece with --no-chunks stays a monolith, as before. A
    // multi-piece run without chunks still goes through the chunk store, with
    // one chunk per piece and no piece cut.
    if (!opts.chunks.enabled && !multi_piece) return out;
    const bool no_cut = !opts.chunks.enabled;
    const bool force_one = opts.chunks.force_single || no_cut;
    const bool graph_clustering = opts.segmentation.cluster_method == ClusterMethod::Louvain ||
                                  opts.segmentation.cluster_method == ClusterMethod::Leiden;

    // The cap has a per-cell term (the segmentation and the finalisation hold
    // state per initial cell), so it needs the piece's initial cells per
    // molecule. That comes from the tables pass (the same `piece_n_cells_init`
    // the fits use). Until then, gate the scan with the largest cell count any
    // piece can have: `n_cells_init` is at most 2 x molecules / -m, so a piece
    // below the cap at that bound cannot need chunking.
    // The core cap of the plan: --chunk-size when given, else the limit's cap.
    const std::int64_t option_core_cap = opts.chunks.molecules > 0
        ? opts.chunks.molecules
        : chunk_core_cap(static_cast<double>(opts.chunks.memory_limit));
    const double max_cells_per_row =
        2.0 / static_cast<double>(std::max(opts.molecules.min_molecules_per_cell, 3));
    std::int64_t plan_budget = opts.chunks.molecules > 0
        ? option_core_cap
        : chunk_core_cap(static_cast<double>(opts.chunks.memory_limit), max_cells_per_row,
                         tissue.n_dims, tissue.n_genes);
    std::int64_t plan_row_cap = 0;
    const std::vector<std::int64_t> masses = tissue.plan_grid.component_masses();
    const std::vector<double> monolith_peaks = monolith_peaks_by_component(tissue, masses.size());
    const double memory_limit = static_cast<double>(opts.chunks.memory_limit);
    auto all_active = [&masses]() {
        std::vector<int> all;
        for (std::size_t c = 1; c < masses.size(); ++c) {
            if (masses[c] > 0) all.push_back(static_cast<int>(c));
        }
        return all;
    };
    if (force_one) {
        // --chunks-force / --no-chunks with several pieces: one chunk per
        // piece. The budget only has to be below every piece's mass (the
        // smallest piece's) for plan_chunks() to plan it; the plan cuts
        // nothing, so the piece stays a single chunk.
        std::int64_t smallest = 0;
        for (std::size_t c = 1; c < masses.size(); ++c) {
            if (masses[c] > 0 && (smallest == 0 || masses[c] < smallest)) smallest = masses[c];
        }
        plan_budget = std::max<std::int64_t>(1, smallest - 1);
    }
    std::vector<int> routed;
    if (no_cut) {
        routed = all_active();
    } else {
        routed = pieces_needing_chunks(masses, monolith_peaks, plan_budget,
                                       opts.chunks.force_single ? 0.0 : memory_limit);
        if (routed.empty() && !multi_piece) return out;
        if (routed.empty()) routed = all_active();
    }
    if (routed.empty()) return out;
    out.needed = true;
    const bool halo_from_scale = opts.chunks.halo <= 0;
    double scale = chunk_scale_from_options(opts);
    const bool need_prior_cells = opts.chunks.prior_cells && prior_has_labels(opts.prior);
    if (need_tables) {
        std::error_code input_ec;
        const auto input_bytes = std::filesystem::file_size(coordinates, input_ec);
        spdlog::info("Loading data from '{}' ({} bytes)...", coordinates,
                     input_ec ? "unknown" : std::to_string(input_bytes));
    }
    read_chunk_tables(tissue, coordinates, opts, routed.size(), need_tables, need_prior_cells,
                      halo_from_scale, scale, out);
    if (need_tables && out.has_tables) {
        std::int64_t n_molecules = 0;
        std::set<std::string> genes;
        for (const auto& table : out.tables.components) {
            for (const std::int64_t count : table.gene_counts) n_molecules += count;
            genes.insert(table.gene_names.begin(), table.gene_names.end());
        }
        spdlog::info("Loaded {} transcripts, {} genes.", n_molecules, genes.size());
    }
    if (halo_from_scale && scale <= 0) {
        throw std::runtime_error(
            "the chunk halo is h = 6 x scale, but the scale is not known before loading: pass "
            "--scale or a column prior (the scale is then "
            "estimated from the prior segments).");
    }
    const std::vector<int> active = multi_piece ? all_active() : routed;
    const double cells_per_row = chunk_cells_per_row(masses, active, out.tables, opts);
    std::int64_t core_cap = option_core_cap;
    std::int64_t row_cap = chunk_row_cap(static_cast<double>(opts.chunks.memory_limit),
                                         cells_per_row, tissue.n_dims, tissue.n_genes);
    if (!force_one && row_cap < 1) {
        // The limit does not cover a stage's fixed part and one row: every
        // chunk would be one molecule and the run would exceed the limit.
        const ChunkMinMemoryLimit need = chunk_min_memory_limit(
            1, cells_per_row, tissue.n_dims, tissue.n_genes);
        const std::int64_t mib = 1LL << 20;
        throw std::runtime_error(
            "--memory-limit " + format_bytes(static_cast<double>(opts.chunks.memory_limit)) +
            " is below the smallest workable limit " + format_count(need.bytes) +
            " B for this dataset (" + format_count(tissue.n_genes) + " genes, " +
            std::to_string(tissue.n_dims) + "D): the " + need.stage->stage + " stage needs " +
            format_bytes(need.fixed_bytes) + " before the first row, then " +
            format_count(static_cast<std::int64_t>(need.stage->bytes_per_row)) +
            " B per row. Use --memory-limit " + std::to_string((need.bytes + mib - 1) / mib) +
            "M or more, or --no-chunks.");
    }
    std::vector<int> single_chunk_components;
    if (!force_one) {
        // An explicit --chunk-size is the user's core budget; otherwise the
        // limit's cap, with the per-cell term, is.
        if (opts.chunks.molecules <= 0) {
            core_cap = chunk_core_cap(static_cast<double>(opts.chunks.memory_limit),
                                      cells_per_row, tissue.n_dims, tissue.n_genes);
        }
        plan_budget = core_cap;
        plan_row_cap = row_cap;
        // A piece below the core cap whose monolith estimate is above the limit
        // runs as one chunk through the chunk line (E-1): it is not cut by the
        // soft target, and the dry run names the routing. In a multi-piece run
        // every piece below the chunk thresholds also stays one chunk.
        for (std::size_t c = 1; c < masses.size(); ++c) {
            if (masses[c] <= 0 || masses[c] > core_cap) continue;
            const double peak = c < monolith_peaks.size() ? monolith_peaks[c] : 0.0;
            if (peak > memory_limit) {
                single_chunk_components.push_back(static_cast<int>(c));
                out.routing_lines.push_back(fmt::format(
                    "Piece {} runs as one chunk: its monolith estimate {} is above "
                    "--memory-limit {}.", c, format_bytes(peak), format_bytes(memory_limit)));
            } else if (multi_piece) {
                single_chunk_components.push_back(static_cast<int>(c));
            }
        }
        if (!multi_piece &&
            pieces_needing_chunks(masses, monolith_peaks, core_cap, memory_limit).empty()) {
            // The per-cell term brought the cap above every piece and every
            // monolith estimate fits the limit: it fits as it is.
            out.needed = false;
            return out;
        }
    } else {
        single_chunk_components = all_active();
    }
    std::sort(single_chunk_components.begin(), single_chunk_components.end());
    single_chunk_components.erase(
        std::unique(single_chunk_components.begin(), single_chunk_components.end()),
        single_chunk_components.end());
    const std::int64_t target = std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::llround(
               opts.chunks.target * static_cast<double>(core_cap))));
    const std::int64_t plan_target = force_one ? 0 : target;
    ChunkParams params;
    params.molecule_budget = plan_budget;
    params.target_molecules = plan_target;
    params.row_budget = plan_row_cap;
    // Every piece of the dataset goes through this path (the small ones as a
    // single chunk), so that a run with one big and one small piece writes all
    // of its outputs here.
    params.chunk_every_component = true;
    params.single_chunk = force_one;
    params.single_chunk_components = std::move(single_chunk_components);
    params.halo_um = opts.chunks.halo > 0 ? opts.chunks.halo : -1.0;
    params.prior_cells = opts.chunks.prior_cells;
    if (!force_one) {
        const std::int64_t cap_cells = static_cast<std::int64_t>(
            std::ceil(cells_per_row * static_cast<double>(row_cap)));
        const ChunkStageModel& binding =
            chunk_peak_stage(row_cap, cap_cells, tissue.n_dims, tissue.n_genes);
        spdlog::info(
            "Chunk cap: memory limit {} -> {} rows of a chunk ({:.4f} initial cells per "
            "molecule; the {} stage: {} + {:.0f} B per row + {:.0f} B per initial cell, the "
            "largest per-chunk stage), core cap {} ({}% halo reserve){}.",
            format_bytes(static_cast<double>(opts.chunks.memory_limit)),
            format_count(row_cap), cells_per_row, binding.stage,
            format_bytes(binding.base_bytes), binding.bytes_per_row, binding.bytes_per_cell,
            format_count(core_cap), static_cast<int>(std::llround(100.0 * kChunkHaloReserve)),
            ", soft target " + format_count(plan_target) + " molecules");
    }
    // The prior cells of the chunked pieces: the snapping and the seam cost
    // read them from the table geometry of the same pass.
    ChunkPriorInput prior_input;
    if (need_prior_cells && out.has_tables) {
        prior_input = collect_chunk_prior_cells(out.tables.components,
                                                out.tables.unassigned_prior_rows);
        // The table geometry was only needed to build the planner input; the
        // store reads the gene/prior tables and the plan's assignments.
        for (auto& table : out.tables.components) {
            table.prior_geometry = ChunkPriorGeometry{};
            table.prior_geometry_set = false;
        }
    }
    out.plan = plan_chunks(tissue.plan_grid, params, scale,
                           prior_input.cells.empty() ? nullptr : &prior_input);
    // E-32 for a multi-piece run: a cut piece with Leiden/Louvain runs as one
    // chunk (the whole piece in memory, as in D1) with a warning stating its
    // estimated peak; it stops only when that estimate exceeds the host's
    // memory. Single-piece runs keep the monolith fall-back in cmd_run.
    bool graph_one_chunk = false;
    if (graph_clustering && multi_piece) {
        std::vector<int> cut;
        for (int c : active) {
            if (out.plan.n_chunks_of_component(c) > 1) cut.push_back(c);
        }
        if (!cut.empty()) {
            const MemoryBudget budget = query_memory_budget();
            for (int c : cut) {
                const double peak = static_cast<std::size_t>(c) < monolith_peaks.size()
                    ? monolith_peaks[static_cast<std::size_t>(c)] : tissue.peaks.whole;
                const std::string method =
                    cluster_method_to_string(opts.segmentation.cluster_method);
                if (budget.known && peak > budget.available_bytes) {
                    throw std::runtime_error(
                        "piece " + std::to_string(c) + " runs as one chunk for " + method +
                        " clustering, but its monolith estimate " + format_bytes(peak) +
                        " is above the available memory (" +
                        format_bytes(budget.available_bytes) +
                        "). Use --cluster-method mrf or none to keep the chunks, or run on a "
                        "crop (--crop auto) or a machine with more memory.");
                }
                spdlog::warn(
                    "The run would be chunked, but {} clustering is not supported for a tissue "
                    "piece cut into several chunks (a one-chunk piece accepts it; the clusters "
                    "are fitted per piece, not across the chunks of a cut piece). Piece {} runs "
                    "as one chunk, predicted to peak at {} (--memory-limit does not bind it).",
                    method, c, format_bytes(peak));
                params.single_chunk_components.push_back(c);
            }
            std::sort(params.single_chunk_components.begin(),
                      params.single_chunk_components.end());
            params.single_chunk_components.erase(
                std::unique(params.single_chunk_components.begin(),
                            params.single_chunk_components.end()),
                params.single_chunk_components.end());
            out.plan = plan_chunks(tissue.plan_grid, params, scale,
                                   prior_input.cells.empty() ? nullptr : &prior_input);
            graph_one_chunk = true;
        }
    }
    if (!force_one && !graph_one_chunk && plan_row_cap > 0 &&
        out.plan.largest_chunk_molecules() > plan_row_cap) {
        // The core cap is not above the halo scale: after the post-halo splits a
        // chunk still holds more rows than the limit allows, and every further
        // split only adds halo.
        const std::int64_t largest = out.plan.largest_chunk_molecules();
        const ChunkMinMemoryLimit need = chunk_min_memory_limit(
            largest, cells_per_row, tissue.n_dims, tissue.n_genes);
        const std::int64_t mib = 1LL << 20;
        throw std::runtime_error(
            "--memory-limit " + format_bytes(static_cast<double>(opts.chunks.memory_limit)) +
            " is too small for this dataset: its row cap is " + format_count(plan_row_cap) +
            " molecules per chunk, but with a halo of " + format_count(
                static_cast<std::int64_t>(std::llround(out.plan.halo_um))) +
            " um the largest chunk of the plan (core + halo) holds " + format_count(largest) +
            " (" + format_count(static_cast<std::int64_t>(out.plan.chunks.size())) +
            " chunks). A limit of " + std::to_string((need.bytes + mib - 1) / mib) +
            "M holds it; use that or more (a larger limit gives larger and fewer chunks), "
            "or --no-chunks.");
    }
    if (opts.chunks.force_single) {
        out.plan.notes.push_back(
            "forced single chunk per piece (--chunks-force): the budget is not applied");
    } else if (no_cut) {
        out.plan.notes.push_back(
            "no piece is cut (--no-chunks): every piece runs as one chunk through the store");
    }
    for (auto& t : out.tables.components) {
        if (t.scale <= 0) t.scale = scale;
    }
    // The peak of every chunk by the chunk model: the chunk's share of the
    // piece's initial cells and the binding stage (core + halo rows).
    predict_chunk_peaks(out.plan, tissue.n_genes, tissue.n_dims, cells_per_row);
    for (const auto& line : chunk_plan_lines(out.plan)) spdlog::info("{}", line);
    warn_about_the_chunk_plan(out.plan, opts);
    return out;
}

/// True when some piece of the plan holds more than one chunk: only then do
/// components.json / .png describe the chunk layer and the plan notes.
static bool plan_has_multi_chunk_piece(const ChunkPlan& plan) {
    std::map<int, int> chunks_per_piece;
    for (const auto& chunk : plan.chunks) ++chunks_per_piece[chunk.component];
    for (const auto& [component, n_chunks] : chunks_per_piece) {
        if (n_chunks > 1) return true;
    }
    return false;
}

/// Write the store of a prepared plan (with `reuse`, a resumed run, keep the
/// store of the earlier attempt when it was written for the same input, options
/// and plan) and refresh components.json / .png with the chunk layout. Returns
/// the store metadata.
ChunkStoreMeta store_chunks(
    const TissueComponents& tissue,
    const ChunkPreparation& chunks,
    const std::string& coordinates,
    const RunOptions& opts,
    const std::string& output,
    bool reuse
) {
    const ChunkScanSpec spec = chunk_scan_spec(tissue, coordinates, opts);
    const std::string dir = opts.chunks.scratch.empty()
        ? (std::filesystem::path(output) / "chunks").string()
        : opts.chunks.scratch;
    const auto t0 = std::chrono::steady_clock::now();
    std::optional<ChunkStoreMeta> reused;
    if (reuse) reused = reuse_chunk_store(chunks.plan, spec, chunks.tables, dir);
    if (!reused) {
        spdlog::info("Chunk store: writing the core and halo rows of {} chunk(s) into '{}'...",
                     chunks.plan.chunks.size(), dir);
    }
    ChunkStoreMeta meta =
        reused ? *reused : write_chunk_store(chunks.plan, spec, chunks.tables, dir);
    if (reused && prior_has_labels(opts.prior)) compute_chunk_store_bounds(dir, &meta);
    run_control::test_interrupt_point("store");
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("Chunk store {}: {} rows ({} core, {} halo), {}, {:.1f} s.",
                 reused ? "of the earlier attempt reused" : "written",
                 format_count(meta.n_molecules),
                 format_count(std::accumulate(meta.chunks.begin(), meta.chunks.end(), std::int64_t{0},
                     [](std::int64_t s, const ChunkStoreChunk& c) { return s + c.core_rows; })),
                 format_count(std::accumulate(meta.chunks.begin(), meta.chunks.end(), std::int64_t{0},
                     [](std::int64_t s, const ChunkStoreChunk& c) { return s + c.halo_rows; })),
                 format_bytes(static_cast<double>(meta.scratch_bytes)), seconds);
    if (reused && opts.prior.type == PriorInputType::Boundary && !opts.prior.path.empty()) {
        // The tables pass keeps the boundary loader quiet; a reused store skips
        // the store pass, so its one summary line is logged here.
        PriorBounds ub;
        for (const auto& table : chunks.tables.components) {
            const PriorBounds& b = table.prior_bounds;
            if (!b.valid) continue;
            if (!ub.valid) { ub = b; continue; }
            ub.min_x = std::min(ub.min_x, b.min_x); ub.max_x = std::max(ub.max_x, b.max_x);
            ub.min_y = std::min(ub.min_y, b.min_y); ub.max_y = std::max(ub.max_y, b.max_y);
        }
        BoundaryPriorLabeler labeler(opts.prior.path, ub.valid ? &ub : nullptr);
    }
    const bool chunked_layout = plan_has_multi_chunk_piece(chunks.plan);
    write_text_file_atomically((std::filesystem::path(output) / "components.json").string(),
                               components_json(tissue.det, tissue.peaks,
                                               chunked_layout ? &chunks.plan : nullptr));
    const std::vector<std::uint8_t> png =
        chunked_layout ? chunks_png(tissue.det, chunks.plan) : components_png(tissue.det);
    write_text_file_atomically((std::filesystem::path(output) / "components.png").string(),
                               std::string(png.begin(), png.end()));
    return meta;
}

/// The active prior labels of one component table: labels with at least
/// `min_molecules_per_segment` stored molecules (index 0 is a label). One
/// implementation for the single-piece and the per-piece checks.
static PriorFigures chunk_prior_figures(const ChunkComponentTable& table,
                                        const RunOptions& opts, std::int64_t total) {
    return count_active_prior_labels(table.prior_counts,
                                     opts.prior.min_molecules_per_segment, total);
}

/// The box of one component's stored molecules, for the prior diagnostics.
static std::string chunk_prior_bbox(const ChunkStoreMeta& store, int component_id,
                                    bool is_3d) {
    const MoleculeBox* box = nullptr;
    if (component_id >= 0 && static_cast<std::size_t>(component_id) <
                                 store.component_bounds.size() &&
        store.component_bounds[static_cast<std::size_t>(component_id)].valid) {
        box = &store.component_bounds[static_cast<std::size_t>(component_id)];
    } else if (store.molecule_bounds.valid) {
        box = &store.molecule_bounds;
    }
    return box != nullptr ? format_molecule_bbox(*box, is_3d) : std::string();
}

/// The prior checks of docs/run.md for a single-piece chunked run: the load
/// lines, the diagnostics line with the molecule box and the coverage error,
/// from the molecules of the tables pass (`store`: the stored molecules) and
/// the store's component tables. The pieces above the cap are every piece of
/// the dataset, so these are the run's numbers.
void check_chunked_prior(const ChunkStoreMeta& store, const ChunkPreparation& chunk_work,
                         const RunOptions& opts) {
    if (!prior_has_labels(opts.prior)) return;
    const std::int64_t total = std::accumulate(
        store.components.begin(), store.components.end(), std::int64_t{0},
        [](std::int64_t n, const ChunkStoreComponent& c) { return n + c.n_molecules; });
    const ChunkComponentTable* table =
        chunk_work.tables.components.empty() ? nullptr : &chunk_work.tables.components.front();
    const PriorFigures figures = table != nullptr
        ? chunk_prior_figures(*table, opts, total)
        : PriorFigures{};
    const bool is_3d = store.components.size() == 1 && store.components.front().is_3d;
    const std::string extent = chunk_prior_bbox(store, 1, is_3d);
    const MoleculeBox* box = !store.component_bounds.empty() &&
                                     store.component_bounds.size() > 1 &&
                                     store.component_bounds[1].valid
                                 ? &store.component_bounds[1]
                                 : &store.molecule_bounds;
    if (opts.prior.type == PriorInputType::Column && table != nullptr) {
        // The loader's lines: the labels present before the segment size filter
        // and the molecules with no label at all.
        std::int64_t labelled_rows = 0;
        for (const std::int64_t count : table->prior_counts) labelled_rows += count;
        const std::int64_t unassigned = total - labelled_rows;
        if (unassigned == 0) {
            spdlog::warn("No unassigned molecules found in the prior segmentation. Did you "
                         "specify the unassigned label correctly ('{}')?",
                         opts.prior.unassigned_label);
        }
        spdlog::info("Parsed {} prior segments ({} unassigned molecules)",
                     table->prior_names.size(), unassigned);
    } else if (opts.prior.type == PriorInputType::Image && table != nullptr) {
        if (box != nullptr && box->valid && table->image_window.full_width > 0) {
            spdlog::info("Prior image '{}': mask {}x{} px; molecules span "
                         "x=[{:.4g}, {:.4g}], y=[{:.4g}, {:.4g}]",
                         opts.prior.path, table->image_window.full_width,
                         table->image_window.full_height, box->x_min, box->x_max,
                         box->y_min, box->y_max);
        }
        if (chunk_work.tables.image_multi_label) {
            std::int64_t assigned = 0;
            for (const std::int64_t count : table->prior_counts) assigned += count;
            spdlog::info("{}/{} molecules overlap a prior segment", assigned, total);
        }
    }
    log_prior_diagnostics(opts.prior.type, figures, extent);
    check_prior_coverage(figures, opts.segmentation.scale, opts.molecules.ignore_input_errors);
}

/// The prior check of a multi-piece run, per piece: a piece whose prior covers
/// less than 1 % of its molecules fails its own dataset-level check; the others
/// are segmented and written and the failed piece is reported in run_info.json.
std::map<int, std::string> check_chunked_prior_per_piece(
    const ChunkStoreMeta& store, const ChunkPreparation& chunk_work, const RunOptions& opts) {
    std::map<int, std::string> failures;
    if (!prior_has_labels(opts.prior)) return failures;
    const int n_components = static_cast<int>(store.components.size());
    for (const auto& table : chunk_work.tables.components) {
        std::int64_t total = 0;
        bool is_3d = false;
        for (const auto& c : store.components) {
            if (c.id == table.component) {
                total = c.n_molecules;
                is_3d = c.is_3d;
                break;
            }
        }
        if (total <= 0) {
            total = 0;
            for (const std::int64_t count : table.prior_counts) total += count;
        }
        const PriorFigures figures = chunk_prior_figures(table, opts, total);
        log_prior_diagnostics(opts.prior.type, figures,
                              chunk_prior_bbox(store, table.component, is_3d));
        try {
            check_prior_coverage(figures, opts.segmentation.scale, opts.molecules.ignore_input_errors);
        } catch (const InputValidationError& e) {
            failures[table.component] = e.what();
            spdlog::error("Piece {}/{} failed during loading the prior segmentation: {} (this "
                          "check was applied to tissue piece {} alone.)", table.component,
                          n_components, e.what(), table.component);
        }
    }
    return failures;
}

/// The scale/unit and scale/parameter warnings of docs/run.md for one chunked
/// piece: its fitted scale, the signal mean of its noise fit (the chunked path
/// keeps no per-edge distances) and its plan territory box.
void check_chunked_scale(const ChunkComponentFit& fit, const ChunkStoreComponent& piece,
                         const ChunkPlan& plan, const RunOptions& opts) {
    if (!fit.params.noise) return;
    MoleculeExtent extent;
    extent.is_3d = piece.is_3d;
    bool have_box = false;
    for (const auto& chunk : plan.chunks) {
        if (chunk.component != fit.component) continue;
        if (!have_box) {
            extent.dx = chunk.x_max - chunk.x_min;
            extent.dy = chunk.y_max - chunk.y_min;
            have_box = true;
            continue;
        }
        extent.dx = std::max(extent.dx, chunk.x_max - chunk.x_min);
        extent.dy = std::max(extent.dy, chunk.y_max - chunk.y_min);
    }
    // The plan's territory boxes are 2D; a 3D piece has no z extent here.
    warn_about_scale(fit.params.scale > 0 ? fit.params.scale : opts.segmentation.scale,
                     fit.params.noise->signal_mu, piece.n_molecules, extent,
                     opts.molecules.min_molecules_per_cell);
}

/// The chunked path: every piece of the dataset goes through the chunk store,
/// the shared fits, the per-chunk segmentation, the stitch and the per-chunk
/// finalisation; the run's output files are written once for all pieces.
/// `--resume` restarts at the last completed step (finished chunks are not
/// segmented again, a finished stitch and finalisation are kept).
/// The run's true process peak (see `process_peak_rss_bytes`): the largest RSS
/// the process reached, including the peaks a stage reset cleared. A chunked
/// run's summary, log line and report state this, not the reset VmHWM.
static std::int64_t run_peak_rss_bytes() { return process_peak_rss_bytes(); }

/// The most sample rows the report keeps, whatever the limit.
constexpr std::int64_t kReportSampleCap = 6'000'000;
/// The least, so that a tight limit still reports the data (the cell and
/// polygon parts are streamed and do not grow with the sample).
constexpr std::int64_t kReportSampleFloor = 500'000;

/// The report sample stride for a plan whose pieces hold `cells` initial cells:
/// the report stage's model (its fixed block, its measured per-sample-row cost
/// and its per-cell cost) against the memory limit. The stride is the number of
/// rows one sample row stands for.
std::int64_t report_sample_stride_for(double memory_limit, std::int64_t core_molecules,
                                             std::int64_t cells, std::int64_t n_genes) {
    const std::int64_t budget = memory_limit > 0
        ? report_sample_row_budget(memory_limit, cells, n_genes) : kReportSampleCap;
    const std::int64_t cap = std::max<std::int64_t>(
        kReportSampleFloor, std::min(kReportSampleCap, budget > 0 ? budget : 0));
    return core_molecules <= cap ? 1 : (core_molecules + cap - 1) / cap;
}

namespace {

/// The scratch directory of a chunked run: --chunk-scratch, else <output>/chunks.
std::string chunk_scratch_dir(const ChunkOptions& opts, const std::string& output) {
    return opts.scratch.empty() ? (std::filesystem::path(output) / "chunks").string() : opts.scratch;
}

/// Remove the scratch files of an earlier attempt: the chunk results (`.seg`,
/// the report fragments, the stitch and the finalisation) or, with `whole`, the
/// fits and the store as well. The directory itself goes when it is left empty.
void remove_scratch(const std::string& dir, bool whole) {
    const unsigned stages = kScratchSeg | kScratchReport | kScratchStitch | kScratchFinal |
                            (whole ? (kScratchFits | kScratchStore | kScratchRun) : 0u);
    remove_scratch_files(dir, stages);
    if (!whole) return;
    std::error_code ec;
    if (std::filesystem::is_directory(dir, ec) &&
        std::filesystem::is_empty(dir, ec) && !ec) {
        std::filesystem::remove(dir, ec);
    }
}

/// One tissue piece of the run: its summary, the offset of its cell numbers in
/// the shared output files and, when a dataset-level check failed for it, the
/// message (the piece is absent from the outputs and recorded in run_info.json).
struct ComponentRun {
    int id = 0;
    SegmentationSummary summary;
    std::int64_t cell_offset = 0;
    int exit_code = 0;
    std::string failure;
    QcFlagSummary qc;
};

/// The summary fields of one piece in run_info.json.
static nlohmann::json summary_to_json(const SegmentationSummary& s) {
    return {{"molecules", s.n_molecules}, {"genes", s.n_genes}, {"dims", s.n_dims},
            {"cells", s.n_cells}, {"max_cell_label", s.max_cell_label}, {"scale", s.scale},
            {"scale_std", s.scale_std}, {"n_cells_init", s.n_cells_init},
            {"iterations", s.n_iters}, {"seconds", s.seconds}};
}

/// Cells of piece c are numbered after those of pieces 1..c-1.
static void assign_cell_offsets(std::vector<ComponentRun>& runs) {
    std::int64_t offset = 0;
    for (auto& run : runs) {
        run.cell_offset = offset;
        offset += run.summary.max_cell_label;
    }
}

/// The fits of a chunked run and the report sample: everything every piece's
/// stage needs and the report reads, computed once for the whole run.
struct ChunkedRun {
    const std::string& coordinates;
    RunOptions& opts;
    const RunArgs& args;
    const OutputPaths& out_paths;
    const std::string& cli_cmd;
    RunCheckpoints& checkpoints;
    const std::vector<StainImageSpec>& stain_specs;
    const TissueComponents& tissue;
    ChunkPreparation& chunk_work;
    int n_threads = 0;   ///< the resolved thread-pool size, recorded in run_info.json

    std::string scratch_dir;
    ChunkStoreMeta store;
    std::vector<ComponentRun> runs;
    std::vector<ChunkComponentFit> fits;
    std::vector<std::int64_t> report_extra_rows;
    std::int64_t report_sample_stride = 1;
    std::int64_t total_core_molecules = 0;
    std::int64_t total_cells = 0;
    int fit_optional_failures = 0;  ///< failed optional stage(s) of the fits (NCV)
    bool split = false;
    bool resume = false;
    bool reuse_chunks = false;  ///< --resume and the chunk results are usable
    std::chrono::steady_clock::time_point run_started = std::chrono::steady_clock::now();

    /// The run's pieces: they share the top-level output files (no per-piece
    /// directory, log or parameter dump).
    void create_runs() {
        const int n_components = static_cast<int>(tissue.det.components.size());
        split = n_components >= 2;
        runs.assign(static_cast<std::size_t>(n_components), ComponentRun{});
        for (int c = 1; c <= n_components; ++c) {
            ComponentRun& run = runs[static_cast<std::size_t>(c - 1)];
            run.id = c;
        }
    }

    /// The options of one piece's fit, from the run's options and the tables
    /// pass (the scale a piece's prior cells give).
    ChunkFitOptions fit_options_for(int component) const {
        ChunkFitOptions fit_opts;
        fit_opts.nn_id = opts.molecules.confidence_nn_id;
        fit_opts.prior_confidence = opts.segmentation.prior_segmentation_confidence;
        fit_opts.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
        fit_opts.min_molecules_per_gene = opts.molecules.min_molecules_per_gene;
        fit_opts.n_cells_init = opts.segmentation.n_cells_init;
        fit_opts.scale = opts.segmentation.scale;
        fit_opts.scale_std = opts.segmentation.scale_std;
        fit_opts.keep_probabilities = opts.chunks.keep_scratch;
        fit_opts.profile_probabilities_in_memory = -1;
        fit_opts.cluster_method = opts.segmentation.cluster_method;
        fit_opts.n_clusters = opts.segmentation.n_clusters;
        fit_opts.cluster_resolution = opts.segmentation.cluster_resolution;
        fit_opts.cluster_graph_k = opts.segmentation.cluster_graph_k;
        const int spatial_k = chunk_work.auto_composition_neighborhood
            ? 0 : opts.plotting.gene_composition_neighborhood;
        fit_opts.cluster_spatial_k = spatial_k;
        fit_opts.cluster_n_dims = opts.segmentation.cluster_n_dims;
        fit_opts.cluster_basis_sample_size = opts.segmentation.cluster_basis_sample_size;
        fit_opts.dense_whitening_max_genes = ica_dense_whitening_max_genes;
        // The piece's shared NCV colour model: anchors over the whole piece,
        // fitted once, then projected by every chunk.
        fit_opts.ncv = opts.plotting.ncv_method != "no";
        fit_opts.ncv_fast = opts.plotting.ncv_method == "fast";
        fit_opts.ncv_spatial_k = spatial_k;
        fit_opts.ncv_graph_k = opts.segmentation.cluster_graph_k;
        fit_opts.memory_limit_bytes = opts.chunks.memory_limit;
        // The run's fits log the monolith's user-facing lines (the confidence,
        // noise, clustering and NCV stage summaries).
        fit_opts.verbose = true;
        for (const auto& table : chunk_work.tables.components) {
            if (table.component != component) continue;
            if (fit_opts.scale <= 0 && table.scale > 0) {
                fit_opts.scale = table.scale;
                // The monolith rule: an estimated prior scale sets scale_std
                // also when its std is 0 (and overwrites a user --scale-std).
                fit_opts.scale_std = std::to_string(table.scale_std);
            }
        }
        return fit_opts;
    }

    /// The shared (or per chunk) parameters of every piece: phase 1, the exact
    /// graph thresholds, the noise model and the MRF profile trajectory. The
    /// fits are recomputed on every run, resumed or not, so the fit files an
    /// earlier run left in the scratch are removed first: a fit that does not
    /// write a `.labels` or a centres file would leave the old one to the runner.
    void fit_pieces() {
        run_control::set_stage("fitting the chunk parameters");
        // The NCV colours of a chunked piece: one model per piece. With
        // --ncv-method full every chunk projects its core rows with it; with
        // fast every chunk averages its gene coordinates over its own graph and
        // a piece-wide pass fits the Lab map (docs/reports.md#ncv-colours).
        if (opts.plotting.ncv_method == "fast") {
            spdlog::info("NCV colours: the chunked pieces use --ncv-method fast (one set of gene "
                         "vectors and gene coordinates per piece, T calibrated over the chunks' "
                         "graphs, the averaging per chunk and one Lab map for the whole piece).");
        }
        remove_scratch_files(scratch_dir, kScratchFits);
        std::vector<int> components;
        for (const auto& chunk : chunk_work.plan.chunks) components.push_back(chunk.component);
        std::sort(components.begin(), components.end());
        components.erase(std::unique(components.begin(), components.end()), components.end());
        components.erase(std::remove_if(components.begin(), components.end(),
                                        [this](int c) {
                                            return !runs[static_cast<std::size_t>(c - 1)].failure.empty();
                                        }),
                         components.end());
        fits.clear();
        fits.reserve(components.size());
        fit_optional_failures = 0;
        for (int component : components) {
            fits.push_back(fit_chunk_component(scratch_dir, component, fit_options_for(component)));
            if (fits.back().ncv_failed) ++fit_optional_failures;
            run_control::test_interrupt_point("fit:" + std::to_string(component));
            release_free_heap();
        }
        write_chunk_fits_json(scratch_dir, fits);
    }

    /// The report sample: a chunked run keeps one in K core rows, bounded by the
    /// report's model (its fixed block, the measured per-sample-row cost and the
    /// per-cell cost of the streamed cell table and outlines; see
    /// kPieceWideStageModels). The cell count is the plan's predicted initial
    /// cells, which bounds the kept cells. A one-chunk piece writes every
    /// molecule through its finalisation, so its report is the monolith's. The
    /// NCV manifold's UMAP sample molecules always go in: the panel draws them,
    /// and a one-in-K sample would drop 99 % of them.
    void plan_report_sample() {
        for (const auto& fit : fits) {
            if (!fit.params.ncv) continue;
            report_extra_rows.insert(report_extra_rows.end(), fit.params.ncv->sample_ids.begin(),
                                     fit.params.ncv->sample_ids.end());
        }
        std::sort(report_extra_rows.begin(), report_extra_rows.end());
        report_extra_rows.erase(std::unique(report_extra_rows.begin(), report_extra_rows.end()),
                                report_extra_rows.end());

        for (const auto& chunk : store.chunks) {
            if (runs[static_cast<std::size_t>(chunk.component - 1)].failure.empty())
                total_core_molecules += chunk.core_rows;
        }
        std::int64_t planned_cells = 0;
        for (const auto& chunk : chunk_work.plan.chunks) {
            if (runs[static_cast<std::size_t>(chunk.component - 1)].failure.empty())
                planned_cells += chunk.predicted_cells_init;
        }
        report_sample_stride = report_sample_stride_for(
            static_cast<double>(opts.chunks.memory_limit), total_core_molecules, planned_cells,
            tissue.n_genes);
        if (report_sample_stride > 1) {
            spdlog::info("Report sample: one in {} core rows ({} initial cells predicted, report model "
                         "{}, limit {}).", report_sample_stride, format_count(planned_cells),
                         format_bytes(static_cast<double>(chunk_stage_peak_bytes(
                             chunk_stage_model("report"),
                             (total_core_molecules + report_sample_stride - 1) / report_sample_stride,
                             planned_cells, 0, tissue.n_genes))),
                         format_bytes(static_cast<double>(opts.chunks.memory_limit)));
        }
    }

    const ChunkStoreComponent& piece_of(int c) const {
        for (const auto& piece : store.components) {
            if (piece.id == c) return piece;
        }
        throw std::runtime_error("chunked run: the store has no gene table for piece " +
                                 std::to_string(c));
    }

    const ChunkComponentFit* fit_of(int c) const {
        for (const auto& fit : fits) {
            if (fit.component == c) return &fit;
        }
        return nullptr;
    }

    /// The chunks of one piece and the largest predicted peak among them.
    std::pair<std::int64_t, std::int64_t> piece_chunks(int c) const {
        std::int64_t n_chunks = 0;
        std::int64_t peak = 0;
        for (const auto& chunk : chunk_work.plan.chunks) {
            if (chunk.component != c) continue;
            ++n_chunks;
            peak = std::max(peak, chunk.predicted_peak_bytes);
        }
        return {n_chunks, peak};
    }

    /// The fast colours of a piece: every chunk averaged its core molecules over
    /// its own graph in its segmentation run; the Lab map is fitted once over
    /// the piece's averaged coordinates and the colours go into the `.seg` files,
    /// before the stitch and the outputs read them.
    void fit_fast_colours(int c, const ChunkComponentFit& fit) {
        run_control::set_stage("fitting the fast NCV colours of piece " + std::to_string(c));
        std::int64_t largest_rows = 0;
        for (const auto& chunk : store.chunks) {
            if (chunk.component != c) continue;
            largest_rows = std::max(largest_rows, chunk.core_rows + chunk.halo_rows);
        }
        ChunkNcvColorsResult colours;
        {
            const MemoryStage colours_stage("ncv colours", c, 0, largest_rows);
            colours = apply_chunk_ncv_colors(scratch_dir, c, *fit.params.ncv, true);
        }
        if (colours.skipped) {
            spdlog::info("Piece {}/{}: the fast NCV colours of an earlier run are kept ({} core "
                         "molecules).", c, runs.size(), format_count(colours.core_rows));
        } else {
            spdlog::info("Piece {}/{}: fast NCV colours of {} core molecules written in {:.1f} s "
                         "(Lab map {:.1f} s, colours {:.1f} s, {} sample molecules).", c,
                         runs.size(), format_count(colours.core_rows), colours.seconds,
                         colours.fit_seconds, colours.write_seconds,
                         format_count(colours.sample_rows));
        }
    }

    /// Mark a piece that failed a dataset-level check: absent from the shared
    /// outputs, recorded in run_info.json.
    void mark_failed(int c, const std::string& message) {
        ComponentRun& run = runs[static_cast<std::size_t>(c - 1)];
        const ChunkStoreComponent& piece = piece_of(c);
        const ChunkComponentFit* fit = fit_of(c);
        run.failure = message;
        run.exit_code = kExitCompletedWithErrors;
        SegmentationSummary& sm = run.summary;
        sm.n_molecules = piece.n_molecules;
        sm.n_genes = static_cast<int>(piece.gene_names.size());
        sm.n_dims = piece.is_3d ? 3 : 2;
        sm.n_cells = 0;
        sm.max_cell_label = 0;
        sm.scale = fit && fit->params.scale > 0 ? fit->params.scale : opts.segmentation.scale;
        sm.scale_std = fit && !fit->params.scale_std.empty() ? fit->params.scale_std
                                                             : opts.segmentation.scale_std;
        sm.n_cells_init = fit ? fit->n_cells_init : opts.segmentation.n_cells_init;
        sm.n_iters = opts.segmentation.iters;
        sm.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - run_started).count();
    }

    /// One piece: segment its chunks, its fast colours and the stitch. The
    /// run's output files are written once for every piece afterwards.
    void run_piece(int c) {
        using run_control::set_stage;
        ComponentRun& run = runs[static_cast<std::size_t>(c - 1)];
        if (!run.failure.empty()) return;
        const int n_components = static_cast<int>(runs.size());
        const auto piece_start = std::chrono::steady_clock::now();
        const ChunkStoreComponent& piece = piece_of(c);
        const ChunkComponentFit* fit = fit_of(c);
        // The piece's own parameters: the user's scale, else the one its prior
        // cells give, and the initial cells of its fit. A single-piece run's
        // dump states them, as the monolith's does.
        const double piece_scale = fit && fit->params.scale > 0 ? fit->params.scale
                                                                : opts.segmentation.scale;
        const std::string piece_scale_std = fit && !fit->params.scale_std.empty()
            ? fit->params.scale_std : opts.segmentation.scale_std;
        RunOptions piece_opts = opts;
        piece_opts.segmentation.scale = piece_scale;
        piece_opts.segmentation.scale_std = piece_scale_std;
        if (fit && fit->n_cells_init > 0) piece_opts.segmentation.n_cells_init = fit->n_cells_init;
        if (fit) check_chunked_scale(*fit, piece, chunk_work.plan, opts);
        if (!split) save_params_toml(piece_opts, cli_cmd, out_paths.params_dump);
        // Phase 2: the segmentation of every chunk of this piece.
        ChunkStitchResult stitch;
        try {
            ChunkSegOptions seg_opts;
            seg_opts.scale = piece_scale;
            seg_opts.scale_std = piece_scale_std;
            seg_opts.prior_confidence = opts.segmentation.prior_segmentation_confidence;
            seg_opts.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
            seg_opts.iters = opts.segmentation.iters;
            seg_opts.iters_auto = opts.segmentation.iters_auto;
            seg_opts.expected_counts = opts.segmentation.expected_counts;
            seg_opts.ncv = opts.plotting.ncv_method != "no" && !(fit && fit->ncv_failed);
            seg_opts.resume = reuse_chunks;
            seg_opts.plot = args.plot;
            seg_opts.component = c;
            segment_chunks(scratch_dir, seg_opts);
            if (opts.plotting.ncv_method != "no" && fit && fit->params.ncv &&
                fit->params.ncv->fast) {
                fit_fast_colours(c, *fit);
            }
            // The stitch of the piece's cell versions.
            set_stage("stitching the chunks of piece " + std::to_string(c));
            ChunkStitchOptions stitch_opts;
            stitch_opts.resume = reuse_chunks;
            {
                const MemoryStage stitch_stage("stitch", c, 0, piece.n_molecules);
                stitch = stitch_chunks(scratch_dir, c, stitch_opts);
            }
            if (stitch.n_cells <= 0) {
                throw InputValidationError(
                    "segmentation finished with 0 cells. This usually means --scale does not "
                    "match the coordinate units (for example a scale in pixels for coordinates "
                    "in um, or the reverse). Check --scale and the input units, or provide a "
                    "valid prior segmentation. Stopping before writing the segmentation "
                    "outputs.");
            }
        } catch (const InputValidationError& e) {
            if (!split) throw;
            run.summary.seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - piece_start).count();
            mark_failed(c, e.what());
            run.summary.seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - piece_start).count();
            spdlog::error("Piece {}/{} failed during {}: {} (this check was applied to tissue "
                          "piece {} alone.)", c, n_components, run_control::stage(), run.failure,
                          c);
            release_free_heap();
            return;
        }
        run_control::test_interrupt_point("stitch:" + std::to_string(c));
        if (!split) spdlog::info("Segmentation complete: {} cells.", stitch.n_cells);
        run.summary.n_genes = static_cast<int>(piece.gene_names.size());
        run.summary.n_dims = piece.is_3d ? 3 : 2;
        run.summary.scale = piece_scale;
        run.summary.scale_std = piece_scale_std;
        run.summary.n_cells_init = fit ? fit->n_cells_init : opts.segmentation.n_cells_init;
        run.summary.n_iters = opts.segmentation.iters;
        run.summary.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - piece_start).count();
        spdlog::info("Piece {}/{}: {} molecules, stitch: {} cells from {} versions ({} matched "
                     "pairs, {} translated, {} orphaned of which {} rescued, {} left unassigned); "
                     "{}s.", c, n_components, format_count(piece.n_molecules),
                     format_count(stitch.n_cells), format_count(stitch.diag.versions),
                     stitch.diag.matched_pairs,
                     format_count(stitch.diag.translated_molecules),
                     format_count(stitch.diag.orphaned_molecules),
                     format_count(stitch.diag.rescued_molecules),
                     format_count(stitch.diag.orphaned_molecules - stitch.diag.rescued_molecules),
                     run.summary.seconds);
        if (stitch.diag.far_molecules > 0) {
            spdlog::warn("Piece {}: {} molecules take a cell of a chunk that did not process them; "
                         "their cell's numbers are those of the chunk that keeps it (a chunk's "
                         "halo is assumed to cover every molecule another chunk's cell holds).", c,
                         format_count(stitch.diag.far_molecules));
        }
        release_free_heap();
    }

    /// Finalise every piece's chunks and write the run's shared output files
    /// directly (molecule table, cell stats, polygons and count matrix). The
    /// chunks' fragments are kept in the scratch, so a resumed run reuses
    /// finished chunks and writes the same files again.
    int finalize_outputs() {
        ChunkFinalizeOptions fin_opts;
        fin_opts.output_style = args.output_style;
        fin_opts.polygon_format = args.polygon_format;
        fin_opts.count_matrix_format = args.count_matrix_format;
        fin_opts.max_z_slices = opts.plotting.max_z_slices;
        fin_opts.polygon_style = parse_polygon_style(opts.plotting.polygon_style);
        fin_opts.resume = reuse_chunks;
        fin_opts.multi_piece = split;
        fin_opts.plot = args.plot;
        fin_opts.report_sample_stride = report_sample_stride;
        fin_opts.report_extra_rows = &report_extra_rows;
        fin_opts.paths = out_paths;
        std::vector<int> components;
        components.reserve(runs.size());
        for (const auto& run : runs) {
            if (run.failure.empty()) components.push_back(run.id);
        }
        if (components.empty()) {
            total_cells = 0;
            return kExitCompletedWithErrors;
        }
        const auto t0 = std::chrono::steady_clock::now();
        ChunkFinalizeRunResult finalized =
            finalize_chunk_run(scratch_dir, components, fin_opts);
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::map<int, const ChunkFinalizeResult*> by_component;
        for (const auto& fin : finalized.pieces) by_component[fin.component] = &fin;
        total_cells = 0;
        for (auto& run : runs) {
            if (!run.failure.empty()) continue;
            const auto it = by_component.find(run.id);
            if (it == by_component.end()) continue;
            const ChunkFinalizeResult& fin = *it->second;
            run.summary.n_molecules = fin.molecules;
            run.summary.n_cells = fin.n_cells;
            run.summary.max_cell_label = fin.n_cells;
            run.qc = fin.qc_summary;
            run.exit_code = fin.n_optional_failures > 0 ? kExitCompletedWithErrors : 0;
            total_cells += fin.n_cells;
        }
        spdlog::info("Piece {}/{}: output files written in {:.1f} s (process peak RSS {}).",
                     runs.size(), runs.size(), seconds,
                     format_bytes(static_cast<double>(process_peak_rss_bytes())));
        return finalized.n_optional_failures > 0 ? kExitCompletedWithErrors : 0;
    }

    /// The HTML reports of the run; false when they failed. The page states the
    /// run's true process peak, which is only known after the stage ends: it
    /// carries a token that is filled in here.
    bool write_reports() {
        // The report stage's own peak, not the run's high-water mark. The
        // finalisation's freed pages are returned first, so the stage does not
        // inherit its peak.
        release_free_heap();
        bool ok = false;
        ChunkedReportOutputs reports;
        spdlog::info("Generating HTML run report...");
        ok = run_optional_output_stage(
            "report", "the HTML report", "report.html is not written.", [&]() {
                ChunkedReportInputs ri;
                ri.scratch_dir = scratch_dir;
                ri.output_dir = args.output;
                ri.fits = fits;
                ri.input_path = coordinates;
                ri.command = cli_cmd;
                ri.stains = stain_specs;
                // The report states one scale: the run's (--scale), else the first piece's.
                ri.scale = opts.segmentation.scale;
                ri.scale_std = !fits.empty() && !fits.front().params.scale_std.empty()
                    ? fits.front().params.scale_std : opts.segmentation.scale_std;
                ri.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
                ri.confidence_nn_id = opts.molecules.confidence_nn_id;
                ri.memory_limit = opts.chunks.memory_limit;
                ri.peak_rss_bytes = process_peak_rss_bytes();
                ri.notes = chunk_work.plan.notes;
                ri.molecules = out_paths.segmented_df;
                for (const auto& run : runs) {
                    if (!run.failure.empty()) continue;
                    ChunkReportComponentOutputs c;
                    c.component = run.id;
                    c.cell_offset = run.cell_offset;
                    c.qc = run.qc;
                    ri.components.push_back(std::move(c));
                }
                {
                    const MemoryStage report_stage("report", 0, 0, total_core_molecules);
                    reports = generate_chunked_reports(ri);
                }
                const std::string peak_token = "<!--run-peak-->";
                const std::string peak = format_bytes(static_cast<double>(process_peak_rss_bytes()));
                for (std::size_t at = reports.html.find(peak_token); at != std::string::npos;
                     at = reports.html.find(peak_token, at + peak.size())) {
                    reports.html.replace(at, peak_token.size(), peak);
                }
            });
        if (ok) {
            ok = run_optional_output_stage(
                "report:write", "the HTML report", "report.html is not written.", [&]() {
                    write_report_file(out_paths.report, reports.html, "HTML report");
                });
        }
        if (!ok) return false;
        spdlog::info("HTML reports generated in {:.1f} s ({} of {} molecules in the report "
                     "sample).", reports.seconds, format_count(static_cast<std::int64_t>(
                         reports.sample_rows)), format_count(reports.total_molecules));
        spdlog::info("Report stage peak RSS {} (run peak so far {}).",
                     format_bytes(static_cast<double>(process_high_water_rss_bytes())),
                     format_bytes(static_cast<double>(process_peak_rss_bytes())));
        return true;
    }

    /// The run's provenance record: the chunks block and, for several pieces,
    /// the pieces' summaries and their cell offsets. The data files were
    /// written directly by `finalize_outputs`.
    int finish_run() {
        const nlohmann::json chunks =
            nlohmann::json::parse(chunks_run_info_json(chunk_work.plan, &store));
        if (!split) {
            // One piece: its outputs are the top-level files.
            write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior,
                           {{"chunks", chunks},
                            {"peak_rss_bytes", process_peak_rss_bytes()}});
            spdlog::info("Results saved to '{}' in {} style", args.output,
                         to_string(args.output_style));
            return runs.front().exit_code;
        }
        nlohmann::json list = nlohmann::json::array();
        int n_with_errors = 0;
        int n_failed = 0;
        for (const auto& run : runs) {
            if (!run.failure.empty()) {
                ++n_failed;
                ++n_with_errors;
            } else if (run.exit_code == kExitCompletedWithErrors) {
                ++n_with_errors;
            }
            nlohmann::json item = summary_to_json(run.summary);
            item["id"] = run.id;
            item["cell_offset"] = run.cell_offset;
            item["status"] = !run.failure.empty()
                ? "failed: " + run.failure
                : (run.exit_code == 0 ? "complete" : "completed with errors");
            list.push_back(std::move(item));
        }
        if (n_failed > 0) {
            spdlog::error("The run completed with errors: {} piece(s) failed a check of their input "
                          "and are not in the merged files (see above).", n_failed);
        }
        nlohmann::json extra = {{"components", {{"count", runs.size()},
                                                 {"molecule_order", "grouped by component, input order within each"},
                                                 {"list", list}}},
                                {"chunks", chunks},
                                {"peak_rss_bytes", process_peak_rss_bytes()}};
        write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior, extra);
        spdlog::info("Results of {} pieces saved to '{}' in {} style ({} cells).", runs.size(),
                     args.output, to_string(args.output_style), format_count(total_cells));
        return n_with_errors > 0 ? kExitCompletedWithErrors : 0;
    }

    /// A run with a failed step keeps its scratch: --resume reuses the chunk
    /// results, the stitch and the finalisation of the pieces and redoes only
    /// what failed.
    void clean_scratch(bool failed) {
        if (!opts.chunks.keep_scratch && !failed) {
            remove_scratch(scratch_dir, /*whole=*/true);
        } else if (!failed) {
            spdlog::info("The chunk scratch (store, fits, .seg, stitch and finalisation files) is "
                         "kept in '{}' (--keep-scratch).", scratch_dir);
        }
    }

    /// The whole chunked run: the store, the fits, every piece, the reports, the
    /// merge and the scratch.
    int run() {
        using run_control::set_stage;
        run_started = std::chrono::steady_clock::now();
        resume = checkpoints.options().resume;
        scratch_dir = chunk_scratch_dir(opts.chunks, args.output);
        namespace fs = std::filesystem;
        const std::string params_path = scratch_path(scratch_dir, ScratchKind::RunParams);
        const std::string params_now = params_toml_string(opts, "");
        auto join_diffs = [](const std::vector<std::string>& items) {
            std::string out;
            for (const auto& item : items) out += (out.empty() ? "" : "; ") + item;
            return out;
        };
        bool resegment_for_outputs = false;
        if (!resume) {
            std::error_code ec;
            fs::create_directories(scratch_dir, ec);
            remove_scratch(scratch_dir, /*whole=*/false);
            write_text_file_atomically(params_path, params_now + "\n");
        } else {
            std::string saved;
            {
                std::ifstream in(params_path);
                if (in) {
                    std::ostringstream ss;
                    ss << in.rdbuf();
                    saved = ss.str();
                }
            }
            while (!saved.empty() && (saved.back() == '\n' || saved.back() == '\r')) saved.pop_back();
            if (saved.empty()) {
                // A scratch without the run parameters of an earlier attempt:
                // start its results from the beginning (the store may still be
                // reused by its own fingerprint).
                std::error_code ec;
                fs::create_directories(scratch_dir, ec);
                remove_scratch(scratch_dir, /*whole=*/false);
                write_text_file_atomically(params_path, params_now + "\n");
            } else {
                const ParamDiffs diffs =
                    compare_run_params(saved, params_now, "in the chunk scratch");
                if (!diffs.result.empty()) {
                    throw CheckpointMismatch(
                        "Cannot resume the chunked run in '" + scratch_dir +
                        "': the parameters differ: " + join_diffs(diffs.result) +
                        ". Run with the original parameters, or without --resume to start from "
                        "the beginning.");
                }
                if (!diffs.output.empty()) {
                    spdlog::info("Output options changed ({}): they cannot affect the "
                                 "segmentation, so the kept chunk results are reused and the "
                                 "outputs (NCV colours, polygons, reports) are written again.",
                                 join_diffs(diffs.output));
                    for (const auto& diff : diffs.output) {
                        if (diff.rfind("plotting.ncv_method", 0) == 0 ||
                            diff.rfind("plotting.gene_composition_neigborhood", 0) == 0) {
                            resegment_for_outputs = true;
                        }
                    }
                }
                std::error_code ec;
                fs::create_directories(scratch_dir, ec);
                write_text_file_atomically(params_path, params_now + "\n");
            }
        }
        reuse_chunks = resume && !resegment_for_outputs;
        if (resegment_for_outputs) {
            // The NCV method (or the neighbourhood size) is part of the chunk
            // colour result: segment the chunks again with the new fits, as a
            // fresh run would, and let the stitch and finalisation follow it.
            remove_scratch_files(scratch_dir, kScratchSeg | kScratchReport | kScratchStitch |
                                                  kScratchFinal);
        }
        set_stage("writing the chunk store");
        run_control::test_fail_point("load");
        {
            const MemoryStage store_stage("store", 0, 0, 0);
            store = store_chunks(tissue, chunk_work, coordinates, opts, args.output, resume);
        }
        // The input passes leave their reader buffers in Arrow's pool (2 GiB
        // after the ovarian slide's store pass); every later stage would sit on
        // them.
        release_reader_memory();
        release_free_heap();
        create_runs();
        if (split) {
            // The prior checks per piece in a multi-piece run: a piece that
            // covers less than 1 % of its molecules fails its own check; the
            // others are written and the failed piece is reported.
            const auto failures =
                check_chunked_prior_per_piece(store, chunk_work, opts);
            for (const auto& [c, message] : failures) mark_failed(c, message);
            if (!failures.empty() && failures.size() == runs.size()) {
                spdlog::error("Every piece failed a check of its input; nothing is merged.");
                return 1;
            }
        } else {
            // The prior checks docs/run.md promises for every run with a prior,
            // on the numbers of the tables pass: a prior that covers almost no
            // molecule stops the run here, before the fits.
            check_chunked_prior(store, chunk_work, opts);
        }

        fit_pieces();
        plan_report_sample();

        // Every piece: segment its chunks, fit its fast colours and stitch it.
        run_control::set_exit_note(
            "The finished chunks are kept: re-run with --resume to continue the run.");
        for (int c = 1; c <= static_cast<int>(runs.size()); ++c) run_piece(c);
        run_control::set_exit_note(
            "The pieces are complete and kept; --resume finishes the run: " +
            checkpoints.resume_command());
        // The run's shared output files, written once from the chunks'
        // fragments; then the pieces' cell offsets (the same numbering) for the
        // report and run_info.
        const int finalize_rc = finalize_outputs();
        assign_cell_offsets(runs);

        const bool report_failed = args.plot && !write_reports();
        const int finish_rc = finish_run();
        int rc = finalize_rc != 0 ? finalize_rc : finish_rc;
        if (rc == 0 && fit_optional_failures > 0) rc = kExitCompletedWithErrors;
        // The true peak of the whole process: every stage was measured with the
        // trace's VmHWM resets, which forget the earlier peaks, so this line (and
        // run_info.json) is the run's own answer, not a stage's.
        spdlog::info("Run peak RSS {} (true process peak, report and merges included).",
                     format_bytes(static_cast<double>(process_peak_rss_bytes())));
        set_stage("finishing");
        const bool failed = report_failed || rc != 0;
        if (failed) {
            if (!split) {
                spdlog::error("The run completed with errors (see above). The molecule table, cell "
                              "stats and count matrix are complete.");
            }
            spdlog::error("The chunk scratch is kept in '{}'. To redo the failed steps without "
                          "repeating the segmentation, run: {}", scratch_dir,
                          checkpoints.resume_command());
        }
        clean_scratch(failed);
        if (report_failed) return kExitCompletedWithErrors;
        return rc;
    }
};

}  // namespace

int run_chunked_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    RunCheckpoints& checkpoints,
    int n_threads,
    const std::vector<StainImageSpec>& stain_specs,
    const TissueComponents& tissue,
    ChunkPreparation& chunk_work
) {
    ChunkedRun run{coordinates, opts, args, out_paths, cli_cmd, checkpoints, stain_specs,
                   tissue, chunk_work};
    run.n_threads = n_threads;
    return run.run();
}


/// A run that would be chunked but that the chunk line cannot serve (`reason`) segments each
/// piece in one run, as in `cpp-0.9.0`: warn with the predicted peak of that run and stop only
/// when the peak is above the memory the machine has available (false, error logged).
bool fall_back_to_the_monolith(const TissueComponents& tissue, const std::string& reason) {
    const double peak = tissue.det.components.size() >= 2 && !tissue.peaks.per_component.empty()
        ? *std::max_element(tissue.peaks.per_component.begin(), tissue.peaks.per_component.end())
        : tissue.peaks.whole;
    const MemoryBudget budget = query_memory_budget();
    const std::string which = tissue.det.components.size() >= 2 ? "the largest piece" : "the dataset";
    if (budget.known && peak > budget.available_bytes) {
        spdlog::error(
            "The run needs chunks, but {}. Segmenting {} in one run is predicted to peak at {}, "
            "above the available memory ({}). Use --cluster-method mrf or none to keep the "
            "chunks, or run on a crop (--crop auto) or a machine with more memory.", reason,
            which, format_bytes(peak), format_bytes(budget.available_bytes));
        return false;
    }
    spdlog::warn(
        "The run would be chunked, but {}. It falls back to segmenting {} in one run, predicted "
        "to peak at {} (--memory-limit does not bind it).", reason, which, format_bytes(peak));
    return true;
}

/// Removes <output>/components/<id> for every id above `n_pieces` (all of
/// them for `n_pieces == 0`): what an earlier build's multi-piece run left in
/// the output directory. Only directories named by a number.
void remove_stale_component_dirs(const std::string& output, std::size_t n_pieces) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(output) / "components";
    std::error_code ec;
    std::vector<fs::path> stale;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (!name.empty() && name.size() < 10 && name.find_first_not_of("0123456789") == std::string::npos &&
            std::stoul(name) > n_pieces && entry.is_directory(ec)) {
            stale.push_back(entry.path());
        }
    }
    for (const auto& path : stale) fs::remove_all(path, ec);
    if (!stale.empty() && fs::is_empty(dir, ec)) fs::remove(dir, ec);
}

/// The `.mol` record `write_chunk_store` will write for this input: the
/// columns the chunk tables pass finds, here from a schema peek (no scan). 72,
/// the previous fixed guess (an upper bound per record), when the schema
/// cannot be read.
/// Bytes per stored molecule the chunk store would write: the flags of its
/// record layout. The optional columns follow the loader's rule (the #189 rule,
/// so a text `transcript_id` that holds numbers is a field of the record), which
/// a probe of the first batch decides.
std::int64_t store_record_bytes(const std::string& input, const RunOptions& opts,
                                       bool has_z) {
    int flags = has_z && !opts.molecules.force_2d ? kChunkHasZ : 0;
    if (prior_has_labels(opts.prior)) flags |= kChunkHasPrior;
    const OptionalColumns optional = probe_optional_columns(input);
    if (optional.transcript_id) flags |= kChunkHasTranscriptId;
    if (optional.confidence) flags |= kChunkHasConfidence;
    if (optional.cluster) flags |= kChunkHasCluster;
    return ChunkRecordLayout::from_flags(flags).bytes;
}

}  // namespace baysor
