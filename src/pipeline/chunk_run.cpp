#include "baysor/pipeline/chunk_run.h"

#include "baysor/cli/run_driver.h"
#include "baysor/chunked/chunk_fits.h"
#include "baysor/chunked/chunk_genes.h"
#include "baysor/chunked/chunk_ncv.h"
#include "baysor/chunked/chunk_outputs.h"
#include "baysor/chunked/chunk_runner.h"
#include "baysor/chunked/chunk_stitch.h"
#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/dataset_checks.h"
#include "baysor/data_loading/gene_map.h"
#include "baysor/processing/data_processing/gene_filter.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/data_loading/min_molecules.h"
#include "baysor/chunked/chunk_report.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/reporting/report_image.h"
#include "baysor/reporting/reports.h"
#include "baysor/utils/file_io.h"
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
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace baysor {

namespace {

/// Differences between two parameter dumps (segmentation_params.dump.toml),
/// as "key = <saved> <where>, <current> now": `result` lists the keys that can
/// change the segmentation, `output` the output-only keys (`[plotting]`).
struct ParamDiffs {
    std::vector<std::string> result;
    std::vector<std::string> output;
};

// "section.key" -> value of a parameter dump. The CLI comment, `threads`, the
// prior path and the `[chunks]` and `[sections]` keys are not compared: the
// thread count may change (the results do not), the prior labels are part of
// the input check, and the chunk scratch belongs to one run, which the chunk
// options do not reach and whose molecules (what the section options choose)
// are checked with the input. The `[plotting]` keys (the NCV colour method and
// the stain images among them) are compared as output-only keys
// (output_only_param).
std::map<std::string, std::string> parse_params(const std::string& text) {
    auto out = parse_section_values(text);
    out.erase("threads");
    out.erase("prior.path");
    std::erase_if(out, [](const auto& kv) {
        return kv.first.rfind("chunks.", 0) == 0 || kv.first.rfind("sections.", 0) == 0;
    });
    return out;
}

// Keys that only the outputs read, never the cell assignment. A change in one
// of them resumes instead of refusing (docs/resume.md#output-only-changes
// lists them): `[plotting]` keys are output-only for the cell assignment,
// except that a changed `ncv_method` or neighbourhood size re-segments the
// chunks (it is part of a chunk's result and feeds louvain/leiden).
bool output_only_param(const std::string& key) {
    return key.rfind("plotting.", 0) == 0;
}

ParamDiffs compare_run_params(const std::string& saved_dump, const std::string& current_dump,
                              const std::string& where) {
    const auto saved = parse_params(saved_dump);
    const auto now = parse_params(current_dump);
    ParamDiffs d;
    auto record = [&](const std::string& key, const std::string& old, const std::string& value) {
        (output_only_param(key) ? d.output : d.result).push_back(key + " = " + old + " " + where + ", " +
                                                                 value + " now");
    };
    for (const auto& [key, value] : now) {
        const auto it = saved.find(key);
        const std::string old = (it == saved.end()) ? "(not set)" : it->second;
        if (old != value) record(key, old, value);
    }
    for (const auto& [key, value] : saved) {
        if (!now.count(key)) record(key, value, "not set");
    }
    return d;
}

}  // namespace

// ============================================================================
// Chunks of a tissue section above the molecule budget
// ============================================================================

/// True when the prior produces a label for every molecule (a column prior,
/// an image mask or a boundary table).
static bool prior_has_labels(const PriorInputOptions& prior) {
    if (prior.type == PriorInputType::Column) return !prior.column_name.empty();
    return prior.type == PriorInputType::Image || prior.type == PriorInputType::Boundary;
}

/// The input pass of the chunk tables and of the store: every section of the
/// detection, the run's filters and prior.
static ChunkScanSpec chunk_scan_spec(const TissueSections& tissue,
                                     const std::string& coordinates, const RunOptions& opts) {
    ChunkScanSpec spec;
    spec.input = coordinates;
    spec.molecules = opts.molecules;
    spec.prior = opts.prior;
    spec.sections = tissue.det.map;
    spec.min_molecules_per_segment = opts.prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
    if (is_auto_min_molecules(opts.molecules.min_molecules_per_cell)) {
        // -m auto before the estimate (the tables pass): the prior filter of a
        // -m of kMinMoleculesSegmentSize, replaced with the estimate's
        // (refilter_prior_ids) before the store reads it. The scale estimate
        // keeps its own cutoff (kMinMoleculesScaleCutoff, finish_prior_tables).
        spec.min_molecules_per_cell = static_cast<int>(kMinMoleculesSegmentSize);
        if (spec.min_molecules_per_segment <= 0) {
            spec.min_molecules_per_segment = default_param_value(
                "min_molecules_per_segment", spec.min_molecules_per_cell);
        }
    }
    spec.need_prior_counts = prior_has_labels(opts.prior);
    spec.expected_counts = opts.segmentation.expected_counts;
    spec.memory_limit_bytes = opts.chunks.memory_limit;
    return spec;
}

/// The initial cells per core molecule of the chunked sections: the planner's
/// per-cell term. The fits compute a section's `n_cells_init` from the prior
/// counts (or the CLI default without a prior column) and give every chunk its
/// share by row count, so the largest section ratio bounds every chunk's.
static double chunk_cells_per_row(const std::vector<std::int64_t>& masses,
                                  const std::vector<int>& above, const ChunkTableResult& tables,
                                  const RunOptions& opts,
                                  std::vector<std::int64_t>* active_labels = nullptr) {
    std::int64_t above_mass = 0;
    for (int c : above) above_mass += masses[static_cast<std::size_t>(c)];
    double cells_per_row = 0.0;
    std::vector<std::int64_t> labels(masses.size(), 0);
    for (int c : above) {
        const std::int64_t mass = masses[static_cast<std::size_t>(c)];
        if (mass <= 0) continue;
        std::vector<std::int64_t> prior_counts;
        for (const auto& t : tables.sections) {
            if (t.section != c) continue;
            prior_counts = t.prior_counts;
            break;
        }
        const bool has_counts = !prior_counts.empty();
        if (has_counts) {
            // The tables pass counts the unassigned rows once for the whole
            // input (they carry no prior label to split by); the section's share
            // is proportional to its molecules. The fits' section_n_cells_init
            // reads the same number from the stored rows.
            prior_counts[0] = above_mass > 0
                ? static_cast<std::int64_t>(std::llround(
                      static_cast<double>(tables.unassigned_prior_rows) *
                      static_cast<double>(mass) / static_cast<double>(above_mass)))
                : 0;
        }
        const int cells = has_counts
            ? section_n_cells_init(mass, prior_counts, opts.molecules.min_molecules_per_cell)
            : default_param_value("n_cells_init", opts.molecules.min_molecules_per_cell, mass);
        const double ratio = static_cast<double>(cells) / static_cast<double>(mass);
        const std::int64_t active = has_counts ? static_cast<std::int64_t>(std::count_if(
            prior_counts.begin() + 1, prior_counts.end(), [](std::int64_t n) { return n > 0; }))
            : 0;
        if (static_cast<std::size_t>(c) < labels.size()) labels[static_cast<std::size_t>(c)] = active;
        spdlog::info("Chunk plan: section {} has {} molecules and {} initial cells ({:.4f} per "
                     "molecule{}).", c, format_count(mass), format_count(cells), ratio,
                     has_counts ? ", " + format_count(active) + " prior label(s), " +
                                      format_count(prior_counts[0]) + " unassigned molecules"
                                : ", the CLI default without a prior column");
        if (ratio <= cells_per_row) continue;
        cells_per_row = ratio;
    }
    if (active_labels != nullptr) *active_labels = std::move(labels);
    return cells_per_row;
}

std::vector<std::string> chunk_plan_lines(const ChunkPlan& plan) {
    std::vector<std::string> lines{chunk_summary(plan)};
    const std::string prior_line = chunk_prior_cells_summary(plan);
    if (!prior_line.empty()) lines.push_back(prior_line);
    for (const auto& line : format_chunk_table(plan)) lines.push_back(line);
    return lines;
}


/// The plan's notes, and the warnings when the limit or the run's predicted
/// peak is above the machine's available memory or the peak above the limit.
std::vector<std::string> chunk_plan_warnings(
    const ChunkPlan& plan, const RunOptions& opts, const ChunkPlanPrediction& prediction,
    const MemoryBudget& budget) {
    std::vector<std::string> out;
    for (const auto& note : plan.notes) out.push_back("Chunk plan: " + note);
    const double peak = static_cast<double>(prediction.whole.bytes);
    const std::string binding = prediction.whole.stage.empty()
        ? std::string() : " (" + prediction.whole.stage + ")";
    if (budget.known &&
        static_cast<double>(opts.chunks.memory_limit) > budget.available_bytes) {
        out.push_back(
            "Chunk plan: --memory-limit is " +
                format_bytes(static_cast<double>(opts.chunks.memory_limit)) +
                " but the machine has " + format_bytes(budget.available_bytes) +
                " available; a chunk that reaches the limit may not fit.");
    }
    if (budget.known && peak > 0 && peak > budget.available_bytes) {
        out.push_back(
            "Chunk plan: the run is predicted to peak at " + format_bytes(peak) + binding +
                " against " + format_bytes(budget.available_bytes) +
                " available; use a smaller --memory-limit or [chunks] molecules.");
    }
    if (peak > 0 && peak > static_cast<double>(opts.chunks.memory_limit)) {
        out.push_back(
            "Chunk plan: the run is predicted to peak at " + format_bytes(peak) + binding +
                " above the memory limit of " +
                format_bytes(static_cast<double>(opts.chunks.memory_limit)) +
                "; this run may exceed the limit.");
    }
    return out;
}

static void warn_about_the_chunk_plan(const ChunkPlan& plan, const RunOptions& opts,
                                      const ChunkPlanPrediction& prediction) {
    const MemoryBudget budget = query_memory_budget();
    for (const auto& text : chunk_plan_warnings(plan, opts, prediction, budget)) {
        spdlog::warn("{}", text);
    }
}

namespace {

/// The scratch directory of a chunked run: --chunk-scratch, else <output>/chunks.
std::string chunk_scratch_dir(const ChunkOptions& opts, const std::string& output) {
    return opts.scratch.empty() ? (std::filesystem::path(output) / "chunks").string() : opts.scratch;
}

/// The density input of the -m estimate at `scale` (min_molecules.h): the
/// section pass's exact count when it was made at this scale, else the
/// approximation from the pass's coarse grid.
std::pair<double, bool> run_density(const TissueSections& tissue, double scale) {
    if (tissue.density_n >= 0 && tissue.density_scale == scale) {
        return {tissue.density_n, tissue.density_exact};
    }
    return {density_cell_molecules(tissue.det.grid, scale), false};
}

/// The gene and prior tables of the sections above the budget: one streaming pass
/// over the input, which also estimates the halo scale from the prior segments
/// when the plan has none. `scale` is updated in place.
void read_chunk_tables(const TissueSections& tissue, const std::string& coordinates,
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
                 "{} section(s) routed to the chunks...", n_above);
    out.tables = scan_chunk_tables(spec);
    out.has_tables = true;
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("Chunk tables read ({} rows, {} pass(es) over the input, {:.1f} s).",
                 format_count(out.tables.n_rows), out.tables.passes, seconds);
    if (scale > 0) return;
    std::vector<double> scales;
    for (const auto& t : out.tables.sections) {
        if (t.scale > 0) scales.push_back(t.scale);
    }
    if (scales.empty()) return;
    std::sort(scales.begin(), scales.end());
    scale = scales[scales.size() / 2];
    spdlog::info("Estimated the chunk halo scale from the prior segments: {:.3f} "
                 "(h = 6 x scale = {:.2f}).", scale, 6.0 * scale);
}

/// Look up a stage model by name in both tables.
const ChunkStageModel* find_stage_model(const std::string& name) {
    for (const auto& stage : kChunkStageModels) {
        if (name == stage.stage) return &stage;
    }
    for (const auto& stage : kSectionWideStageModels) {
        if (name == stage.stage) return &stage;
    }
    return nullptr;
}

/// One plan attempt for a limit: the same planning, graph-clustering one
/// chunk fallback, halo check, prediction and finer-cut retry the normal path
/// uses. `ok` is true only when a plan exists and its predicted peak is
/// within the limit (a plan predicted above the limit is never accepted).
struct AcceptedPlan {
    bool ok = false;
    ChunkPlan plan;
    ChunkPlanPrediction prediction;
    ChunkParams params;
    bool graph_one_chunk = false;
    std::vector<int> graph_cut;
    std::int64_t row_cap = 0;
    std::int64_t core_cap = 0;
};

AcceptedPlan plan_accepted_at_limit(
    const TissueSections& tissue,
    const RunOptions& opts,
    const ChunkModelInputs& model_inputs,
    const std::vector<std::int64_t>& masses,
    const std::vector<int>& active,
    double cells_per_row,
    double scale,
    const ChunkPriorInput* prior_input,
    std::int64_t limit
) {
    AcceptedPlan out;
    const bool graph_clustering = opts.segmentation.cluster_method == ClusterMethod::Louvain ||
                                  opts.segmentation.cluster_method == ClusterMethod::Leiden;
    const std::int64_t row_cap = chunk_row_cap(
        static_cast<double>(limit), cells_per_row, tissue.n_dims, model_inputs.n_genes, &model_inputs);
    if (row_cap < 1) return out;
    std::int64_t core_cap = opts.chunks.molecules > 0
        ? opts.chunks.molecules
        : chunk_core_cap(static_cast<double>(limit), cells_per_row, tissue.n_dims,
                         model_inputs.n_genes, &model_inputs);
    std::vector<int> single_chunk_sections;
    for (int c : active) {
        if (masses[static_cast<std::size_t>(c)] <= core_cap) single_chunk_sections.push_back(c);
    }
    const std::int64_t target = std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::llround(
               kChunkSoftTarget * static_cast<double>(core_cap))));
    ChunkParams params;
    params.molecule_budget = core_cap;
    params.target_molecules = target;
    params.row_budget = row_cap;
    params.chunk_every_section = true;
    params.single_chunk_sections = single_chunk_sections;
    params.halo_um = opts.chunks.halo > 0 ? opts.chunks.halo : -1.0;
    ChunkPlan plan = plan_chunks(tissue.plan_grid, params, scale, prior_input);
    bool graph_one_chunk = false;
    std::vector<int> graph_cut;
    if (graph_clustering) {
        for (int c : active) {
            if (plan.n_chunks_of_section(c) > 1) graph_cut.push_back(c);
        }
        if (!graph_cut.empty()) {
            std::vector<int> merged;
            merged.reserve(params.single_chunk_sections.size() + graph_cut.size());
            std::set_union(params.single_chunk_sections.begin(),
                           params.single_chunk_sections.end(), graph_cut.begin(), graph_cut.end(),
                           std::back_inserter(merged));
            params.single_chunk_sections = std::move(merged);
            plan = plan_chunks(tissue.plan_grid, params, scale, prior_input);
            graph_one_chunk = true;
        }
    }
    if (!graph_one_chunk && row_cap > 0 && plan.largest_chunk_molecules() > row_cap) {
        return out;
    }
    ChunkPlanPrediction prediction = predict_chunk_peaks(plan, model_inputs, cells_per_row, limit);
    if (prediction.whole.bytes > limit && !graph_one_chunk) {
        ChunkPlan cur_plan = plan;
        ChunkParams cur_params = params;
        ChunkPlanPrediction cur_pred = prediction;
        for (int step = 0; step < 24; ++step) {
            if (cur_pred.whole.bytes <= limit) break;
            const double ratio = static_cast<double>(limit) /
                                 static_cast<double>(cur_pred.whole.bytes);
            const std::int64_t largest = cur_plan.largest_chunk_molecules();
            std::int64_t target_largest = static_cast<std::int64_t>(std::floor(
                static_cast<double>(largest) * std::max(0.1, ratio) * 0.95));
            target_largest = std::max<std::int64_t>(
                1, std::min(largest > 1 ? largest - 1 : largest, target_largest));
            const std::int64_t new_row_budget =
                std::min<std::int64_t>(cur_params.row_budget, target_largest);
            std::int64_t new_core = cur_params.molecule_budget;
            if (opts.chunks.molecules <= 0) {
                new_core = std::max<std::int64_t>(
                    1, static_cast<std::int64_t>(std::floor(
                           static_cast<double>(new_row_budget) /
                           (1.0 + kChunkHaloReserve))));
            } else {
                new_core = std::max<std::int64_t>(
                    1, static_cast<std::int64_t>(std::floor(
                           static_cast<double>(cur_params.molecule_budget) *
                           std::max(0.1, ratio) * 0.95)));
            }
            new_core = std::min(new_core, cur_params.molecule_budget);
            if (new_core == cur_params.molecule_budget &&
                new_row_budget == cur_params.row_budget)
                break;
            ChunkParams trial = cur_params;
            trial.molecule_budget = new_core;
            trial.target_molecules = std::max<std::int64_t>(
                1, static_cast<std::int64_t>(std::llround(
                       kChunkSoftTarget * static_cast<double>(new_core))));
            trial.row_budget = new_row_budget;
            trial.single_chunk_sections.clear();
            for (int c : active) {
                if (masses[static_cast<std::size_t>(c)] <= new_core)
                    trial.single_chunk_sections.push_back(c);
            }
            ChunkPlan trial_plan = plan_chunks(tissue.plan_grid, trial, scale, prior_input);
            if (trial_plan.largest_chunk_molecules() > new_row_budget) break;
            ChunkPlanPrediction trial_pred =
                predict_chunk_peaks(trial_plan, model_inputs, cells_per_row, limit);
            if (trial_pred.whole.bytes >= cur_pred.whole.bytes) break;
            cur_plan = std::move(trial_plan);
            cur_params = trial;
            cur_pred = trial_pred;
            if (cur_pred.whole.bytes <= limit) break;
        }
        plan = std::move(cur_plan);
        params = cur_params;
        prediction = cur_pred;
    }
    if (prediction.whole.bytes > limit) return out;
    out.ok = true;
    out.plan = std::move(plan);
    out.prediction = prediction;
    out.params = params;
    out.graph_one_chunk = graph_one_chunk;
    out.graph_cut = std::move(graph_cut);
    out.row_cap = row_cap;
    out.core_cap = core_cap;
    return out;
}

}  // namespace

/// The -m estimate of a run (min_molecules.h) at the run's `scale`: the density
/// of the section pass (exact when the scale was given, else from its coarse
/// grid) and the prior segments of the tables pass.
static MinMoleculesEstimate run_min_molecules_estimate(const TissueSections& tissue,
                                                       const ChunkPreparation& prep, double scale,
                                                       const RunOptions& opts) {
    if (!(scale > 0) || !std::isfinite(scale)) return {};
    const auto [n_density, exact] = run_density(tissue, scale);
    const bool has_prior = prior_has_labels(opts.prior) && prep.has_tables;
    MinMoleculesEstimate estimate = estimate_min_molecules(
        scale, n_density, exact, has_prior, prep.tables.segment_moments);
    estimate.automatic = is_auto_min_molecules(opts.molecules.min_molecules_per_cell);
    if (estimate.automatic) {
        for (const auto& t : prep.tables.sections) {
            if (t.scale_cutoff <= 0) continue;
            estimate.scale_cutoff_min = estimate.scale_cutoff_min > 0
                ? std::min(estimate.scale_cutoff_min, t.scale_cutoff) : t.scale_cutoff;
            estimate.scale_cutoff_max = std::max(estimate.scale_cutoff_max, t.scale_cutoff);
        }
    }
    return estimate;
}

/// The prior filter of the tables after the -m estimate: a label is a prior
/// segment when it has at least `min_molecules_per_segment` molecules (the
/// rule of the tables pass, which ran with the provisional filter).
static void refilter_prior_ids(ChunkTableResult& tables, int min_molecules_per_segment) {
    for (auto& table : tables.sections) {
        for (std::size_t rank = 0; rank < table.prior_ids.size(); ++rank) {
            const bool keep = rank < table.prior_counts.size() &&
                              table.prior_counts[rank] >= min_molecules_per_segment;
            if (!keep) {
                table.prior_ids[rank] = 0;
            } else if (table.labels_are_values) {
                table.prior_ids[rank] = table.prior_values[rank];
            } else {
                table.prior_ids[rank] = static_cast<int>(rank) + 1;
            }
        }
    }
}

std::vector<std::string> min_molecules_dump_comments(const MinMoleculesEstimate& estimate) {
    std::vector<std::string> lines;
    if (!estimate.computed || !estimate.automatic) return lines;
    lines.push_back("-m auto: " + min_molecules_summary(estimate));
    for (const auto& w : estimate.warnings) lines.push_back("-m auto warning: " + w);
    return lines;
}

MinMoleculesEstimate estimate_scale_and_min_molecules(const TissueSections& tissue,
                                                      const std::string& coordinates,
                                                      RunOptions& opts) {
    ChunkPreparation out;
    double scale = opts.segmentation.scale > 0 ? opts.segmentation.scale : -1.0;
    read_chunk_tables(tissue, coordinates, opts,
                      static_cast<std::size_t>(std::max(tissue.det.map.n_sections, 0)),
                      /*need_tables=*/false, prior_has_labels(opts.prior),
                      /*halo_from_scale=*/true, scale, out);
    if (!(scale > 0)) {
        throw std::runtime_error(
            "Scale could not be determined from the prior segmentation. Set -s/--scale "
            "explicitly, or check the prior file and units.");
    }
    out.m_estimate = run_min_molecules_estimate(tissue, out, scale, opts);
    if (is_auto_min_molecules(opts.molecules.min_molecules_per_cell)) {
        apply_min_molecules(opts, out.m_estimate);
    }
    return out.m_estimate;
}

ChunkPreparation prepare_chunks(
    const TissueSections& tissue,
    const std::string& coordinates,
    RunOptions& opts,
    bool need_tables,
    bool plot
) {
    ChunkPreparation out;
    const bool graph_clustering = opts.segmentation.cluster_method == ClusterMethod::Louvain ||
                                  opts.segmentation.cluster_method == ClusterMethod::Leiden;

    // The cap has a per-cell term (the segmentation and the finalisation hold
    // state per initial cell), so it needs the section's initial cells per
    // molecule. That comes from the tables pass (the same `section_n_cells_init`
    // the fits use).
    ChunkModelInputs model_inputs =
        chunk_model_inputs(opts, tissue.n_genes, tissue.n_dims, plot);
    const std::vector<std::int64_t> masses = tissue.plan_grid.section_masses();
    auto all_active = [&masses]() {
        std::vector<int> all;
        for (std::size_t c = 1; c < masses.size(); ++c) {
            if (masses[c] > 0) all.push_back(static_cast<int>(c));
        }
        return all;
    };
    const std::vector<int> active = all_active();
    const bool halo_from_scale = opts.chunks.halo <= 0;
    double scale = opts.segmentation.scale > 0 ? opts.segmentation.scale : -1.0;
    const bool need_prior_cells = prior_has_labels(opts.prior);
    if (need_tables) {
        std::error_code input_ec;
        const auto input_bytes = std::filesystem::file_size(coordinates, input_ec);
        spdlog::info("Loading data from '{}' ({} bytes)...", coordinates,
                     input_ec ? "unknown" : std::to_string(input_bytes));
    }
    read_chunk_tables(tissue, coordinates, opts, active.size(), need_tables, need_prior_cells,
                      halo_from_scale, scale, out);
    if (need_tables && out.has_tables) {
        std::int64_t n_molecules = 0;
        std::set<std::string> genes;
        for (const auto& table : out.tables.sections) {
            for (const std::int64_t count : table.gene_counts) n_molecules += count;
            genes.insert(table.gene_names.begin(), table.gene_names.end());
        }
        spdlog::info("Loaded {} transcripts, {} genes.", n_molecules, genes.size());
    }
    if (halo_from_scale && scale <= 0) {
        if (prior_has_labels(opts.prior)) {
            spdlog::warn("Could not estimate scale from prior: not enough prior cells pass the "
                         "size threshold");
            throw std::runtime_error(
                "Scale could not be determined from the prior segmentation. Set --scale "
                "explicitly, or check the prior file and units.");
        }
        throw std::runtime_error(
            "the chunk halo is h = 6 x scale, but the scale is not known before loading: pass "
            "--scale or a column prior (the scale is then "
            "estimated from the prior segments).");
    }
    // The -m estimate: once per run, over the whole input, before the plan
    // (its initial cells per molecule follow -m) and the store.
    out.m_estimate = run_min_molecules_estimate(tissue, out, scale, opts);
    const int given_m = opts.molecules.min_molecules_per_cell;
    if (is_auto_min_molecules(opts.molecules.min_molecules_per_cell)) {
        if (!out.m_estimate.computed) {
            throw std::runtime_error(
                "-m auto estimates min_molecules_per_cell from the scale, but the scale is not "
                "known: pass --scale (or a prior to estimate it from), or set -m explicitly.");
        }
        apply_min_molecules(opts, out.m_estimate);
        if (out.has_tables) refilter_prior_ids(out.tables, opts.prior.min_molecules_per_segment);
    }
    // The run logs the estimate (the dry run prints it with its plan).
    if (need_tables) log_min_molecules(out.m_estimate, given_m);
    std::vector<std::int64_t> section_prior_labels;
    const double cells_per_row = chunk_cells_per_row(masses, active, out.tables, opts,
                                                     &section_prior_labels);
    std::int64_t total_prior_labels = 0;
    for (int c : active) {
        if (static_cast<std::size_t>(c) < section_prior_labels.size())
            total_prior_labels += std::max<std::int64_t>(0, section_prior_labels[c]);
    }
    model_inputs.prior_labels = total_prior_labels;
    // The prior cells of the chunked sections: the snapping reads them from the
    // table geometry of the same pass.
    ChunkPriorInput prior_input;
    if (need_prior_cells && out.has_tables) {
        prior_input = collect_chunk_prior_cells(out.tables.sections,
                                                out.tables.unassigned_prior_rows);
        // The table geometry was only needed to build the planner input; the
        // store reads the gene/prior tables and the plan's assignments.
        for (auto& table : out.tables.sections) {
            table.prior_geometry = ChunkPriorGeometry{};
            table.prior_geometry_set = false;
        }
    }
    const ChunkPriorInput* prior_ptr = prior_input.cells.empty() ? nullptr : &prior_input;

    // The static lower bound of the limit (the one-row per-chunk floor and the
    // section-wide stages charged on what they hold). A limit below it is
    // refused with this bound; a limit whose actual plan does not fit is
    // refused with the exact limit found by planning.
    ChunkMinMemoryLimit quick_need = chunk_min_memory_limit(
        1, cells_per_row, tissue.n_dims, model_inputs.n_genes, &model_inputs);
    for (int c : active) {
        const std::int64_t mass = masses[static_cast<std::size_t>(c)];
        if (mass <= 0) continue;
        const std::int64_t labels =
            static_cast<std::size_t>(c) < section_prior_labels.size()
                ? section_prior_labels[static_cast<std::size_t>(c)] : 0;
        const ChunkMinMemoryLimit section_need = chunk_min_memory_limit_for_section(
            mass, cells_per_row, tissue.n_dims, model_inputs.n_genes, labels, model_inputs);
        if (section_need.stage != nullptr && section_need.bytes > quick_need.bytes)
            quick_need = section_need;
    }
    auto find_min_limit = [&]() -> ChunkMinMemoryLimit {
        auto accepts = [&](std::int64_t limit_bytes, AcceptedPlan* result) -> bool {
            AcceptedPlan planned = plan_accepted_at_limit(
                tissue, opts, model_inputs, masses, active, cells_per_row, scale,
                prior_ptr, limit_bytes);
            if (!planned.ok) return false;
            if (result != nullptr) *result = std::move(planned);
            return true;
        };
        std::int64_t lower = std::max<std::int64_t>(1, quick_need.bytes);
        AcceptedPlan at_lower;
        if (accepts(lower, &at_lower)) {
            ChunkMinMemoryLimit min = quick_need;
            min.bytes = lower;
            if (min.stage == nullptr) {
                min.stage = find_stage_model(at_lower.prediction.whole.stage);
            }
            return min;
        }
        const std::int64_t mib = std::int64_t{1} << 20;
        std::int64_t high = lower;
        AcceptedPlan at_high;
        for (int step = 0; step < 32 && !accepts(high, &at_high); ++step) {
            if (high > (std::int64_t{1} << 59)) break;
            high *= 2;
        }
        if (!at_high.ok) return quick_need;
        std::int64_t lo_mib = (lower + mib - 1) / mib;
        std::int64_t hi_mib = (high + mib - 1) / mib;
        // Find the smallest whole MiB limit that accepts a plan.
        while (lo_mib < hi_mib) {
            const std::int64_t mid_mib = lo_mib + (hi_mib - lo_mib) / 2;
            AcceptedPlan probe;
            if (accepts(mid_mib * mib, &probe)) {
                hi_mib = mid_mib;
                at_high = std::move(probe);
            } else {
                lo_mib = mid_mib + 1;
            }
        }
        ChunkMinMemoryLimit min;
        min.bytes = hi_mib * mib;
        min.rows = 1;
        min.cells_per_row = cells_per_row;
        const ChunkStageModel* model = find_stage_model(at_high.prediction.whole.stage);
        min.stage = model;
        if (model != nullptr) {
            min.fixed_bytes = chunk_stage_fixed_bytes(
                *model, model_inputs.n_genes, model_inputs.prior, model_inputs.prior_labels);
            min.row_bytes = model->bytes_per_row +
                            model->bytes_per_cell * model->charged_cells_per_row(cells_per_row);
        } else {
            min.fixed_bytes = quick_need.fixed_bytes;
            min.row_bytes = quick_need.row_bytes;
        }
        return min;
    };
    auto throw_below_minimum = [&](const ChunkMinMemoryLimit& need) {
        const std::int64_t mib = 1LL << 20;
        const std::string stage_name = need.stage != nullptr ? need.stage->stage : "chunk";
        throw std::runtime_error(
            "--memory-limit " + format_bytes(static_cast<double>(opts.chunks.memory_limit)) +
            " is below the smallest workable limit " + format_count(need.bytes) +
            " B for this dataset (" + format_count(tissue.n_genes) + " genes, " +
            std::to_string(tissue.n_dims) + "D): the " + stage_name + " stage needs " +
            format_bytes(need.fixed_bytes) + " before the first row, then " +
            format_count(static_cast<std::int64_t>(std::llround(need.row_bytes))) +
            " B per row. Use --memory-limit " + std::to_string((need.bytes + mib - 1) / mib) +
            "M or more.");
    };

    AcceptedPlan planned = plan_accepted_at_limit(
        tissue, opts, model_inputs, masses, active, cells_per_row, scale, prior_ptr,
        opts.chunks.memory_limit);
    if (!planned.ok) {
        const ChunkMinMemoryLimit need = find_min_limit();
        throw_below_minimum(need);
    }
    out.plan = std::move(planned.plan);
    out.prediction = planned.prediction;
    ChunkParams params = planned.params;
    const bool graph_one_chunk = planned.graph_one_chunk;
    std::vector<int> graph_cut = planned.graph_cut;
    {
        const std::int64_t log_row_cap = planned.row_cap;
        const std::int64_t log_core_cap = planned.params.molecule_budget;
        const std::int64_t cap_cells = static_cast<std::int64_t>(
            std::ceil(cells_per_row * static_cast<double>(log_row_cap)));
        const ChunkStageModel& binding =
            chunk_peak_stage_for(log_row_cap, cap_cells, model_inputs, model_inputs.n_genes);
        spdlog::info(
            "Chunk cap: memory limit {} -> {} rows of a chunk ({:.4f} initial cells per "
            "molecule; the {} stage: {} + {:.0f} B per row + {:.0f} B per initial cell, the "
            "largest per-chunk stage), core cap {} ({}% halo reserve){}.",
            format_bytes(static_cast<double>(opts.chunks.memory_limit)),
            format_count(log_row_cap), cells_per_row, binding.stage,
            format_bytes(chunk_stage_fixed_bytes(binding, model_inputs.n_genes, model_inputs.prior,
                                                 model_inputs.prior_labels)),
            binding.bytes_per_row, binding.bytes_per_cell,
            format_count(log_core_cap), static_cast<int>(std::llround(100.0 * kChunkHaloReserve)),
            ", soft target " + format_count(planned.params.target_molecules) + " molecules");
    }
    for (auto& t : out.tables.sections) {
        if (t.scale <= 0) t.scale = scale;
    }
    if (graph_clustering && !graph_cut.empty()) {
        const MemoryBudget budget = query_memory_budget();
        const std::string method = cluster_method_to_string(opts.segmentation.cluster_method);
        for (int c : graph_cut) {
            const ChunkPeakInfo* section = out.prediction.section(c);
            const double peak = section != nullptr ? static_cast<double>(section->bytes) : 0.0;
            if (budget.known && peak > budget.available_bytes) {
                throw std::runtime_error(
                    "section " + std::to_string(c) + " runs as one chunk for " + method +
                    " clustering, but its predicted peak " + format_bytes(peak) +
                    " is above the available memory (" +
                    format_bytes(budget.available_bytes) +
                    "). Use --cluster-method mrf or none to keep the chunks, or run on a "
                    "crop (--crop auto) or a machine with more memory.");
            }
            spdlog::warn(
                "The run would be chunked, but {} clustering is not supported for a tissue "
                "section cut into several chunks (a one-chunk section accepts it; the clusters "
                "are fitted per section, not across the chunks of a cut section). Section {} runs "
                "as one chunk, predicted to peak at {} (--memory-limit does not bind it).",
                method, c, format_bytes(peak));
        }
    }
    if (need_tables) {
        for (const auto& line : chunk_plan_lines(out.plan)) spdlog::info("{}", line);
    }
    warn_about_the_chunk_plan(out.plan, opts, out.prediction);
    return out;
}

nlohmann::json gene_map_run_info(const GeneMap& map) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(map.path, ec);
    return {{"path", map.path},
            {"size_bytes", ec ? nlohmann::json(nullptr) : nlohmann::json(size)},
            {"sha256", map.sha256}};
}

/// True when some section of the plan holds more than one chunk: only then do
/// sections.json / .png describe the chunk layer and the plan notes.
static bool plan_has_multi_chunk_section(const ChunkPlan& plan) {
    std::map<int, int> chunks_per_section;
    for (const auto& chunk : plan.chunks) ++chunks_per_section[chunk.section];
    for (const auto& [section, n_chunks] : chunks_per_section) {
        if (n_chunks > 1) return true;
    }
    return false;
}

/// Write the store of a prepared plan (with `reuse`, a resumed run, keep the
/// store of the earlier attempt when it was written for the same input, options
/// and plan) and refresh sections.json / .png with the chunk layout. Returns
/// the store metadata.
ChunkStoreMeta store_chunks(
    const TissueSections& tissue,
    const ChunkPreparation& chunks,
    const std::string& coordinates,
    const RunOptions& opts,
    const std::string& output,
    bool reuse
) {
    const ChunkScanSpec spec = chunk_scan_spec(tissue, coordinates, opts);
    const std::string dir = chunk_scratch_dir(opts.chunks, output);
    const auto t0 = std::chrono::steady_clock::now();
    std::optional<ChunkStoreMeta> reused;
    if (reuse) reused = reuse_chunk_store(chunks.plan, spec, chunks.tables, dir);
    if (!reused) {
        spdlog::info("Chunk store: writing the core and halo rows of {} chunk(s) into '{}'...",
                     chunks.plan.chunks.size(), dir);
    }
    ChunkStoreMeta meta =
        reused ? *reused : write_chunk_store(chunks.plan, spec, chunks.tables, dir);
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
    if (opts.sections.independent) {
        const bool chunked_layout = plan_has_multi_chunk_section(chunks.plan);
        write_text_file_atomically((std::filesystem::path(output) / "sections.json").string(),
                                   sections_json(tissue.det, tissue.peaks,
                                                   chunked_layout ? &chunks.plan : nullptr));
        const std::vector<std::uint8_t> png =
            chunked_layout ? chunks_png(tissue.det, chunks.plan) : sections_png(tissue.det);
        write_text_file_atomically((std::filesystem::path(output) / "sections.png").string(),
                                   std::string(png.begin(), png.end()));
    }
    return meta;
}

namespace {

/// The active prior labels of one section table: labels with at least
/// `min_molecules_per_segment` stored molecules (index 0 is a label).
static PriorFigures chunk_prior_figures(const ChunkSectionTable& table,
                                        const RunOptions& opts, std::int64_t total) {
    return count_active_prior_labels(table.prior_counts,
                                     opts.prior.min_molecules_per_segment, total);
}

/// The box of one section's stored molecules, for the prior diagnostics.
static const MoleculeBox* chunk_prior_box(const ChunkStoreMeta& store, int section_id) {
    if (section_id >= 0 && static_cast<std::size_t>(section_id) <
                               store.section_bounds.size() &&
        store.section_bounds[static_cast<std::size_t>(section_id)].valid) {
        return &store.section_bounds[static_cast<std::size_t>(section_id)];
    }
    return store.molecule_bounds.valid ? &store.molecule_bounds : nullptr;
}

/// The prior checks of docs/run.md for every tissue section: the loader lines,
/// the diagnostics line with the molecule box and the coverage error, from the
/// molecules of the tables pass (`store`: the stored molecules) and the store's
/// section tables. A section whose prior covers too little is returned as a
/// failure; a single-section run throws it, a multi-section run marks the
/// section failed and writes the others.
static std::map<int, std::string> check_chunked_prior_sections(
    const ChunkStoreMeta& store, const ChunkPreparation& chunk_work, const RunOptions& opts) {
    std::map<int, std::string> failures;
    if (!prior_has_labels(opts.prior)) return failures;
    const int n_sections = static_cast<int>(store.sections.size());
    for (const auto& table : chunk_work.tables.sections) {
        std::int64_t total = 0;
        bool is_3d = false;
        for (const auto& c : store.sections) {
            if (c.id == table.section) {
                total = c.n_molecules;
                is_3d = c.is_3d;
                break;
            }
        }
        if (total <= 0) {
            total = 0;
            for (const std::int64_t count : table.prior_counts) total += count;
        }
        const MoleculeBox* box = chunk_prior_box(store, table.section);
        if (opts.prior.type == PriorInputType::Column) {
            // The loader's lines: the labels present before the segment size
            // filter and the molecules with no label at all.
            std::int64_t labelled_rows = 0;
            for (const std::int64_t count : table.prior_counts) labelled_rows += count;
            const std::int64_t unassigned = total - labelled_rows;
            if (unassigned == 0) {
                spdlog::warn("No unassigned molecules found in the prior segmentation. Did you "
                             "specify the unassigned label correctly ('{}')?",
                             opts.prior.unassigned_label);
            }
            spdlog::info("Parsed {} prior segments ({} unassigned molecules)",
                         table.prior_names.size(), unassigned);
        } else if (opts.prior.type == PriorInputType::Image) {
            if (box != nullptr && box->valid && table.image_window.full_width > 0) {
                spdlog::info("Prior image '{}': mask {}x{} px; molecules span "
                             "x=[{:.4g}, {:.4g}], y=[{:.4g}, {:.4g}]",
                             opts.prior.path, table.image_window.full_width,
                             table.image_window.full_height, box->x_min, box->x_max,
                             box->y_min, box->y_max);
            }
            if (chunk_work.tables.image_multi_label) {
                std::int64_t assigned = 0;
                for (const std::int64_t count : table.prior_counts) assigned += count;
                spdlog::info("{}/{} molecules overlap a prior segment", assigned, total);
            }
        }
        const PriorFigures figures = chunk_prior_figures(table, opts, total);
        log_prior_diagnostics(opts.prior.type, figures,
                              box != nullptr ? format_molecule_bbox(*box, is_3d)
                                             : std::string());
        try {
            check_prior_coverage(figures, opts.segmentation.scale,
                                 opts.molecules.ignore_input_errors);
        } catch (const InputValidationError& e) {
            failures[table.section] = e.what();
            if (n_sections > 1) {
                spdlog::error("Section {}/{} failed during loading the prior segmentation: {} "
                              "(this check was applied to tissue section {} alone.)",
                              table.section, n_sections, e.what(), table.section);
            }
        }
    }
    return failures;
}

/// The scale/unit warning of docs/run.md for one chunked section: its fitted
/// scale against the signal mean of its noise fit (the chunked path keeps no
/// per-edge distances). The scale/parameter check (-m against the estimate)
/// is run-level: prepare_chunks.
void check_chunked_scale(const ChunkSectionFit& fit, const RunOptions& opts) {
    if (!fit.params.noise) return;
    warn_about_scale(fit.params.scale > 0 ? fit.params.scale : opts.segmentation.scale,
                     fit.params.noise->signal_mu);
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

/// One tissue section of the run: its summary, the offset of its cell numbers in
/// the shared output files and, when a dataset-level check failed for it, the
/// message (the section is absent from the outputs and recorded in run_info.json).
struct SectionRun {
    int id = 0;
    SegmentationSummary summary;
    std::int64_t cell_offset = 0;
    int exit_code = 0;
    bool skipped = false;  ///< no molecule reached confidence 0.25
    std::string failure;
    QcFlagSummary qc;
};

/// The summary fields of one section in run_info.json.
static nlohmann::json summary_to_json(const SegmentationSummary& s) {
    return {{"molecules", s.n_molecules}, {"genes", s.n_genes}, {"dims", s.n_dims},
            {"cells", s.n_cells}, {"max_cell_label", s.max_cell_label}, {"scale", s.scale},
            {"scale_std", s.scale_std}, {"n_cells_init", s.n_cells_init},
            {"iterations", s.n_iters}, {"seconds", s.seconds}};
}

/// Cells of section c are numbered after those of sections 1..c-1.
static void assign_cell_offsets(std::vector<SectionRun>& runs) {
    std::int64_t offset = 0;
    for (auto& run : runs) {
        run.cell_offset = offset;
        offset += run.summary.max_cell_label;
    }
}

/// The fits of a chunked run and the report sample: everything every section's
/// stage needs and the report reads, computed once for the whole run.
struct ChunkedRun {
    const std::string& coordinates;
    RunOptions& opts;
    const RunArgs& args;
    const OutputPaths& out_paths;
    const std::string& cli_cmd;
    bool resume_requested = false;
    const std::string& resume_command;
    const std::vector<StainImageSpec>& stain_specs;
    const TissueSections& tissue;
    ChunkPreparation& chunk_work;
    int n_threads = 0;   ///< the resolved thread-pool size, recorded in run_info.json
    /// --gene-map, loaded before the run (empty without one).
    const std::optional<GeneMap>* gene_map = nullptr;
    /// Each section's model view of its genes (--gene-map or the gene filter;
    /// inactive: its genes) and, without a map, its filter decision.
    std::map<int, GeneView> gene_views;
    std::map<int, GeneFilterResult> gene_filters;

    std::string scratch_dir;
    ChunkStoreMeta store;
    std::vector<SectionRun> runs;
    std::vector<ChunkSectionFit> fits;
    std::int64_t report_sample_stride = 1;
    std::int64_t total_core_molecules = 0;
    std::int64_t total_cells = 0;
    int fit_optional_failures = 0;  ///< failed optional stage(s) of the fits (NCV)
    bool split = false;
    bool reuse_chunks = false;  ///< --resume and the chunk results are usable
    std::chrono::steady_clock::time_point run_started = std::chrono::steady_clock::now();

    /// The run's sections: they share the top-level output files (no per-section
    /// directory, log or parameter dump).
    void create_runs() {
        const int n_sections = static_cast<int>(tissue.det.sections.size());
        split = n_sections >= 2;
        runs.assign(static_cast<std::size_t>(n_sections), SectionRun{});
        for (int c = 1; c <= n_sections; ++c) {
            SectionRun& run = runs[static_cast<std::size_t>(c - 1)];
            run.id = c;
        }
    }

    /// The options of one section's fit, from the run's options and the tables
    /// pass (the scale a section's prior cells give).
    ChunkFitOptions fit_options_for(int section) const {
        ChunkFitOptions fit_opts;
        fit_opts.nn_id = opts.molecules.confidence_nn_id;
        fit_opts.prior_confidence = opts.segmentation.prior_segmentation_confidence;
        fit_opts.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
        fit_opts.min_molecules_per_gene = opts.molecules.min_molecules_per_gene;
        fit_opts.cluster_mrf_weight = opts.segmentation.mrf_weight;
        const auto view = gene_views.find(section);
        if (view != gene_views.end()) fit_opts.view = view->second;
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
        // The section's shared NCV colour model: anchors over the whole section,
        // fitted once, then projected by every chunk.
        fit_opts.ncv = opts.plotting.ncv_method != "no";
        fit_opts.ncv_fast = opts.plotting.ncv_method == "fast";
        fit_opts.ncv_spatial_k = spatial_k;
        fit_opts.ncv_graph_k = opts.segmentation.cluster_graph_k;
        fit_opts.memory_limit_bytes = opts.chunks.memory_limit;
        // The run's fits log the user-facing lines (the confidence,
        // noise, clustering and NCV stage summaries).
        fit_opts.verbose = true;
        for (const auto& table : chunk_work.tables.sections) {
            if (table.section != section) continue;
            if (fit_opts.scale <= 0 && table.scale > 0) {
                fit_opts.scale = table.scale;
                // The run rule: an estimated prior scale sets scale_std
                // also when its std is 0 (and overwrites a user --scale-std).
                fit_opts.scale_std = std::to_string(table.scale_std);
            }
        }
        return fit_opts;
    }

    /// Cells of the section's input prior, the depth unit of the gene filter
    /// (0: no prior): the labels of a column, the kept labels of an image or
    /// boundary table.
    int section_prior_units(int section) const {
        if (!prior_has_labels(opts.prior)) return 0;
        for (const auto& table : chunk_work.tables.sections) {
            if (table.section != section) continue;
            if (opts.prior.type == PriorInputType::Column) {
                return static_cast<int>(table.prior_names.size());
            }
            return static_cast<int>(std::count_if(table.prior_ids.begin(), table.prior_ids.end(),
                                                  [](int id) { return id > 0; }));
        }
        return 0;
    }

    /// Every section's model view of its genes: the --gene-map, else the
    /// built-in gene filter. Writes gene_filter.tsv when a filter ran and
    /// records both in run_info.json.
    void build_gene_views() {
        run_control::set_stage("gene filter");
        gene_views.clear();
        gene_filters.clear();
        const bool split_run = runs.size() > 1;
        for (const SectionRun& run : runs) {
            if (!run.failure.empty()) continue;
            const int c = run.id;
            const ChunkStoreSection& section = section_of(c);
            const std::string where = split_run ? "Section " + std::to_string(c) + ": " : "";
            const bool has_map = gene_map->has_value();
            GeneView view;
            if (has_map) {
                GeneMapSummary summary;
                view = gene_map_view(section.gene_names, section.gene_counts, **gene_map,
                                     &summary);
                if (!where.empty()) spdlog::info("{}gene map:", where);
                log_gene_map_summary(**gene_map, summary, section.n_molecules);
            }
            double scale = fit_options_for(c).scale;
            if (scale <= 0) scale = section.scale;
            GeneFilterResult filter;
            {
                const MemoryStage filter_stage("gene filter", c, 0, section.n_molecules);
                filter = compute_gene_filter(
                    chunk_gene_filter_input(scratch_dir, c, section_prior_units(c)), scale,
                    opts.molecules.gene_filter, has_map);
            }
            std::istringstream lines(gene_filter_summary(filter));
            for (std::string line; std::getline(lines, line);) spdlog::info("{}{}", where, line);
            if (filter.any_enabled()) view = gene_filter_view(section.gene_names, filter);
            gene_filters[c] = std::move(filter);
            if (!view.active()) continue;
            const NcvGeneCategories categories = ncv_gene_categories(view, section.gene_counts);
            if (categories.na_category >= 0) {
                spdlog::info("{}NCVs count NA as one extra gene: {} model labels + 1 NA category "
                             "({} of {} molecules have no model gene); NCV neighborhood k = {}.",
                             where, categories.n_labels, categories.n_na_molecules,
                             section.n_molecules,
                             composition_neighborhood(categories.n_categories));
            }
            gene_views[c] = std::move(view);
            release_free_heap();
        }
        write_gene_filter_table();
    }

    /// The NCV k of a section with `n_genes` NCV genes: the given one, else the
    /// default of the panel.
    int composition_neighborhood(int n_genes) const {
        return chunk_work.auto_composition_neighborhood
            ? default_param_value("composition_neighborhood",
                                  opts.molecules.min_molecules_per_cell, -1, n_genes)
            : opts.plotting.gene_composition_neighborhood;
    }

    bool any_gene_filter() const {
        return std::any_of(gene_filters.begin(), gene_filters.end(),
                           [](const auto& kv) { return kv.second.any_enabled(); });
    }

    void write_gene_filter_table() const {
        if (!any_gene_filter()) return;
        std::vector<GeneFilterTable> tables;
        for (const auto& [c, filter] : gene_filters) {
            tables.push_back({c, &section_of(c).gene_names, &filter});
        }
        write_gene_filter_tsv(out_paths.gene_filter, tables, runs.size() > 1);
        spdlog::info("Wrote the gene filter table '{}'", out_paths.gene_filter);
    }

    /// The `gene_map` and `gene_filter` records of run_info.json.
    void add_gene_info(nlohmann::json& extra) const {
        if (gene_map->has_value()) extra["gene_map"] = gene_map_run_info(**gene_map);
        if (gene_filters.empty()) return;
        auto section_json = [this](const GeneFilterResult& gf) {
            nlohmann::json j;
            j["per_cluster_requested"] = gene_filter_per_cluster_to_string(gf.per_cluster_requested);
            j["top_n_requested"] = gf.top_n_requested;
            if (!gf.any_enabled()) {
                j["off_reason"] = gf.off_reason;
                return j;
            }
            j["table"] = out_paths.gene_filter;
            j["genes"] = gf.n_genes;
            j["kept_genes"] = gf.n_kept;
            j["hidden_genes"] = gf.n_genes - gf.n_kept;
            j["floor_genes"] = gf.n_floor;
            j["molecules"] = gf.total_molecules;
            j["hidden_molecules"] = gf.hidden_molecules;
            j["hidden_molecule_fraction"] = gf.hidden_fraction();
            auto decision_json = [&gf](const GeneFilterDecision& d) {
                nlohmann::json f;
                f["applied"] = d.enabled;
                f["kept_genes"] = d.n_kept;
                f["hidden_genes"] = d.n_hidden_genes;
                f["hidden_molecules"] = d.hidden_molecules;
                f["hidden_molecule_fraction"] = gf.hidden_fraction(d.hidden_molecules);
                return f;
            };
            nlohmann::json pc = decision_json(gf.per_cluster_filter);
            if (gf.per_cluster_filter.enabled) {
                pc["genes_per_cluster"] = gf.per_cluster;
                pc["molecules_per_cell"] = gf.depth.molecules_per_cell;
                pc["depth_source"] = gf.depth.source;
                pc["prior_units"] = gf.depth.prior_units;
                pc["cap"] = gf.cap;
                pc["cap_bound"] = gf.cap_bound;
                pc["uncapped_hidden_molecule_fraction"] = gf.uncapped_hidden_fraction;
                pc["unhidden_genes"] = gf.unhidden_genes;
                pc["first_pass_clusters"] = gf.first_pass_clusters;
                pc["sample_size"] = gf.sample_size;
                pc["svd_rank"] = gf.svd_rank;
                pc["ncv_k"] = gf.ncv_k;
            }
            j["per_cluster"] = pc;
            nlohmann::json tn = decision_json(gf.top_n_filter);
            if (gf.top_n_filter.enabled) tn["n"] = gf.top_n;
            j["top_n"] = tn;
            return j;
        };
        if (runs.size() == 1) {
            extra["gene_filter"] = section_json(gene_filters.begin()->second);
            return;
        }
        nlohmann::json list = nlohmann::json::array();
        for (const auto& [c, filter] : gene_filters) {
            nlohmann::json item = section_json(filter);
            item["section"] = c;
            list.push_back(std::move(item));
        }
        extra["gene_filter"] = {{"sections", list}};
    }

    /// The shared (or per chunk) parameters of every section: phase 1, the exact
    /// graph thresholds, the noise model and the MRF profile trajectory. The
    /// fits are recomputed on every run, resumed or not, so the fit files an
    /// earlier run left in the scratch are removed first: a fit that does not
    /// write a `.labels` or a centres file would leave the old one to the runner.
    void fit_sections() {
        run_control::set_stage("fitting the chunk parameters");
        // The NCV colours of a chunked section: one model per section. With
        // --ncv-method full every chunk projects its core rows with it; with
        // fast every chunk averages its gene coordinates over its own graph and
        // a section-wide pass fits the Lab map (docs/reports.md#ncv-colours).
        if (opts.plotting.ncv_method == "fast") {
            spdlog::info("NCV colours: the chunked sections use --ncv-method fast (one set of gene "
                         "vectors and gene coordinates per section, T calibrated over the chunks' "
                         "graphs, the averaging per chunk and one Lab map for the whole section).");
        }
        remove_scratch_files(scratch_dir, kScratchFits);
        std::vector<int> sections;
        for (const auto& chunk : chunk_work.plan.chunks) sections.push_back(chunk.section);
        std::sort(sections.begin(), sections.end());
        sections.erase(std::unique(sections.begin(), sections.end()), sections.end());
        sections.erase(std::remove_if(sections.begin(), sections.end(),
                                        [this](int c) {
                                            return !runs[static_cast<std::size_t>(c - 1)].failure.empty();
                                        }),
                         sections.end());
        fits.clear();
        fits.reserve(sections.size());
        fit_optional_failures = 0;
        for (int section : sections) {
            fits.push_back(fit_chunk_section(scratch_dir, section, fit_options_for(section)));
            if (fits.back().ncv_failed) ++fit_optional_failures;
            run_control::test_interrupt_point("fit:" + std::to_string(section));
            release_free_heap();
        }
        write_chunk_fits_json(scratch_dir, fits);
    }

    /// The report sample: every run keeps one in K core rows only when the
    /// report's model requires it (its fixed block, the measured per-sample-row
    /// cost and the per-cell cost of the streamed cell table and outlines; see
    /// kSectionWideStageModels), with a 500,000-row floor. The cell count is the
    /// plan's predicted initial cells, which bounds the kept cells.
    void plan_report_sample() {
        for (const auto& chunk : store.chunks) {
            if (runs[static_cast<std::size_t>(chunk.section - 1)].failure.empty())
                total_core_molecules += chunk.core_rows;
        }
        std::int64_t planned_cells = 0;
        for (const auto& chunk : chunk_work.plan.chunks) {
            if (runs[static_cast<std::size_t>(chunk.section - 1)].failure.empty())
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

    const ChunkStoreSection& section_of(int c) const {
        for (const auto& section : store.sections) {
            if (section.id == c) return section;
        }
        throw std::runtime_error("chunked run: the store has no gene table for section " +
                                 std::to_string(c));
    }

    const ChunkSectionFit* fit_of(int c) const {
        for (const auto& fit : fits) {
            if (fit.section == c) return &fit;
        }
        return nullptr;
    }

    /// The fast colours of a section: every chunk averaged its core molecules over
    /// its own graph in its segmentation run; the Lab map is fitted once over
    /// the section's averaged coordinates and the colours go into the `.seg` files,
    /// before the stitch and the outputs read them.
    void fit_fast_colours(int c, const ChunkSectionFit& fit) {
        run_control::set_stage("fitting the fast NCV colours of section " + std::to_string(c));
        std::int64_t largest_rows = 0;
        for (const auto& chunk : store.chunks) {
            if (chunk.section != c) continue;
            largest_rows = std::max(largest_rows, chunk.core_rows + chunk.halo_rows);
        }
        ChunkNcvColorsResult colours;
        {
            const MemoryStage colours_stage("ncv colours", c, 0, largest_rows);
            colours = apply_chunk_ncv_colors(scratch_dir, c, *fit.params.ncv, true);
        }
        if (colours.skipped) {
            spdlog::info("Section {}/{}: the fast NCV colours of an earlier run are kept ({} core "
                         "molecules).", c, runs.size(), format_count(colours.core_rows));
        } else {
            spdlog::info("Section {}/{}: fast NCV colours of {} core molecules written in {:.1f} s "
                         "(Lab map {:.1f} s, colours {:.1f} s, {} sample molecules).", c,
                         runs.size(), format_count(colours.core_rows), colours.seconds,
                         colours.fit_seconds, colours.write_seconds,
                         format_count(colours.sample_rows));
        }
    }

    /// Mark a section that failed a dataset-level check: absent from the shared
    /// outputs, recorded in run_info.json.
    void mark_failed(int c, const std::string& message) {
        SectionRun& run = runs[static_cast<std::size_t>(c - 1)];
        const ChunkStoreSection& section = section_of(c);
        const ChunkSectionFit* fit = fit_of(c);
        run.failure = message;
        run.exit_code = kExitCompletedWithErrors;
        SegmentationSummary& sm = run.summary;
        sm.n_molecules = section.n_molecules;
        sm.n_genes = static_cast<int>(section.gene_names.size());
        sm.n_dims = section.is_3d ? 3 : 2;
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

    /// One section: segment its chunks, its fast colours and the stitch. The
    /// run's output files are written once for every section afterwards.
    void run_section(int c) {
        using run_control::set_stage;
        SectionRun& run = runs[static_cast<std::size_t>(c - 1)];
        if (!run.failure.empty()) return;
        const int n_sections = static_cast<int>(runs.size());
        const auto section_start = std::chrono::steady_clock::now();
        const ChunkStoreSection& section = section_of(c);
        const ChunkSectionFit* fit = fit_of(c);
        // The section's own parameters: the user's scale, else the one its prior
        // cells give, and the initial cells of its fit. A single-section run's
        // dump states them.
        const double section_scale = fit && fit->params.scale > 0 ? fit->params.scale
                                                                : opts.segmentation.scale;
        const std::string section_scale_std = fit && !fit->params.scale_std.empty()
            ? fit->params.scale_std : opts.segmentation.scale_std;
        RunOptions section_opts = opts;
        section_opts.segmentation.scale = section_scale;
        section_opts.segmentation.scale_std = section_scale_std;
        if (fit && fit->n_cells_init > 0) section_opts.segmentation.n_cells_init = fit->n_cells_init;
        run.skipped = fit && fit->skipped_no_confident;
        if (fit && !fit->skipped_no_confident)
            check_chunked_scale(*fit, opts);
        // Under a gene view the automatic NCV k follows the NCV genes.
        const auto view = gene_views.find(c);
        const NcvGeneCategories categories =
            view != gene_views.end() ? ncv_gene_categories(view->second, section.gene_counts)
                                     : NcvGeneCategories{};
        if (categories.n_categories > 0) {
            section_opts.plotting.gene_composition_neighborhood =
                composition_neighborhood(categories.n_categories);
        }
        if (!split) {
            save_params_toml(section_opts, cli_cmd, out_paths.params_dump,
                             min_molecules_dump_comments(chunk_work.m_estimate));
        }
        // Phase 2: the segmentation of every chunk of this section.
        ChunkStitchResult stitch;
        try {
            ChunkSegOptions seg_opts;
            seg_opts.scale = section_scale;
            seg_opts.scale_std = section_scale_std;
            seg_opts.prior_confidence = opts.segmentation.prior_segmentation_confidence;
            seg_opts.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
            seg_opts.iters = opts.segmentation.iters;
            seg_opts.iters_auto = opts.segmentation.iters_auto;
            seg_opts.expected_counts = opts.segmentation.expected_counts;
            // A section whose genes are all hidden has no NCV colours.
            seg_opts.ncv = opts.plotting.ncv_method != "no" && !(fit && fit->ncv_failed) &&
                           !(view != gene_views.end() && categories.n_categories == 0);
            seg_opts.resume = reuse_chunks;
            seg_opts.plot = args.plot;
            seg_opts.section = c;
            segment_chunks(scratch_dir, seg_opts);
            if (opts.plotting.ncv_method != "no" && fit && fit->params.ncv &&
                fit->params.ncv->fast) {
                fit_fast_colours(c, *fit);
            }
            // The stitch of the section's cell versions.
            set_stage("stitching the chunks of section " + std::to_string(c));
            ChunkStitchOptions stitch_opts;
            stitch_opts.resume = reuse_chunks;
            {
                const MemoryStage stitch_stage("stitch", c, 0, section.n_molecules);
                stitch = stitch_chunks(scratch_dir, c, stitch_opts);
            }
            if (stitch.n_cells <= 0 && !run.skipped) {
                throw InputValidationError(
                    "segmentation finished with 0 cells. This usually means --scale does not "
                    "match the coordinate units (for example a scale in pixels for coordinates "
                    "in um, or the reverse). Check --scale and the input units, or provide a "
                    "valid prior segmentation. Stopping before writing the segmentation "
                    "outputs.");
            }
        } catch (const InputValidationError& e) {
            if (!split) throw;
            mark_failed(c, e.what());
            run.summary.seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - section_start).count();
            spdlog::error("Section {}/{} failed during {}: {} (this check was applied to tissue "
                          "section {} alone.)", c, n_sections, run_control::stage(), run.failure,
                          c);
            release_free_heap();
            return;
        }
        run_control::test_interrupt_point("stitch:" + std::to_string(c));
        if (!split) spdlog::info("Segmentation complete: {} cells.", stitch.n_cells);
        run.summary.n_genes = static_cast<int>(section.gene_names.size());
        run.summary.n_dims = section.is_3d ? 3 : 2;
        run.summary.scale = section_scale;
        run.summary.scale_std = section_scale_std;
        run.summary.n_cells_init = fit ? fit->n_cells_init : opts.segmentation.n_cells_init;
        run.summary.n_iters = opts.segmentation.iters;
        run.summary.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - section_start).count();
        spdlog::info("Section {}/{}: {} molecules, stitch: {} cells from {} versions ({} matched "
                     "pairs, {} translated, {} orphaned of which {} rescued, {} left unassigned); "
                     "stitch {:.1f} s, section {:.1f} s.", c, n_sections,
                     format_count(section.n_molecules),
                     format_count(stitch.n_cells), format_count(stitch.diag.versions),
                     stitch.diag.matched_pairs,
                     format_count(stitch.diag.translated_molecules),
                     format_count(stitch.diag.orphaned_molecules),
                     format_count(stitch.diag.rescued_molecules),
                     format_count(stitch.diag.orphaned_molecules - stitch.diag.rescued_molecules),
                     stitch.seconds, run.summary.seconds);
        if (stitch.diag.far_molecules > 0) {
            spdlog::warn("Section {}: {} molecules take a cell of a chunk that did not process them; "
                         "their cell's numbers are those of the chunk that keeps it (a chunk's "
                         "halo is assumed to cover every molecule another chunk's cell holds).", c,
                         format_count(stitch.diag.far_molecules));
        }
        release_free_heap();
    }

    /// Finalise every section's chunks and write the run's shared output files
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
        fin_opts.multi_section = split;
        fin_opts.plot = args.plot;
        fin_opts.report_sample_stride = report_sample_stride;
        fin_opts.paths = out_paths;
        std::vector<int> sections;
        sections.reserve(runs.size());
        for (const auto& run : runs) {
            if (run.failure.empty()) sections.push_back(run.id);
        }
        if (sections.empty()) {
            total_cells = 0;
            return kExitCompletedWithErrors;
        }
        const auto t0 = std::chrono::steady_clock::now();
        ChunkFinalizeRunResult finalized =
            finalize_chunk_run(scratch_dir, sections, fin_opts);
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::map<int, const ChunkFinalizeResult*> by_section;
        for (const auto& fin : finalized.sections) by_section[fin.section] = &fin;
        total_cells = 0;
        for (auto& run : runs) {
            if (!run.failure.empty()) continue;
            const auto it = by_section.find(run.id);
            if (it == by_section.end()) continue;
            const ChunkFinalizeResult& fin = *it->second;
            run.summary.n_molecules = fin.molecules;
            run.summary.n_cells = fin.n_cells;
            run.summary.max_cell_label = fin.n_cells;
            run.qc = fin.qc_summary;
            run.exit_code = fin.n_optional_failures > 0 ? kExitCompletedWithErrors : 0;
            total_cells += fin.n_cells;
        }
        spdlog::info("Output files of {} section(s) written in {:.1f} s (process peak RSS {}).",
                     runs.size(), seconds,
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
        ChunkedReport reports;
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
                // The report states one scale: the run's (--scale), else the largest section's.
                ri.scale = opts.segmentation.scale;
                ri.min_molecules_per_cell = opts.molecules.min_molecules_per_cell;
                if (chunk_work.m_estimate.computed && chunk_work.m_estimate.automatic)
                    ri.m_estimate = &chunk_work.m_estimate;
                ri.confidence_nn_id = opts.molecules.confidence_nn_id;
                ri.memory_limit = opts.chunks.memory_limit;
                ri.peak_rss_bytes = process_peak_rss_bytes();
                ri.notes = chunk_work.plan.notes;
                ri.molecules = out_paths.segmented_df;
                for (const auto& run : runs) {
                    if (!run.failure.empty()) continue;
                    ChunkReportSectionOutputs c;
                    c.section = run.id;
                    c.cell_offset = run.cell_offset;
                    c.qc = run.qc;
                    ri.sections.push_back(std::move(c));
                }
                {
                    const MemoryStage report_stage("report", 0, 0, total_core_molecules);
                    reports = generate_chunked_report(ri);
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

    /// The -m auto estimate in run_info.json (`min_molecules_per_cell`); an
    /// explicit -m adds nothing, so its record stays as before.
    void add_min_molecules_info(nlohmann::json& extra) const {
        if (chunk_work.m_estimate.computed && chunk_work.m_estimate.automatic) {
            extra["min_molecules_per_cell"] = min_molecules_json(chunk_work.m_estimate);
        }
    }

    /// The run's provenance record: the chunks block and, for several sections,
    /// the sections' summaries and their cell offsets. The data files were
    /// written directly by `finalize_outputs`.
    int finish_run() {
        const nlohmann::json chunks =
            nlohmann::json::parse(chunks_run_info_json(chunk_work.plan, &store));
        if (!split) {
            // One section: its outputs are the top-level files.
            nlohmann::json extra = {{"chunks", chunks},
                                    {"peak_rss_bytes", process_peak_rss_bytes()}};
            add_min_molecules_info(extra);
            add_gene_info(extra);
            write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior,
                           extra);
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
                : (run.skipped ? "skipped: no molecule has a confidence of at least 0.25"
                               : (run.exit_code == 0 ? "complete" : "completed with errors"));
            list.push_back(std::move(item));
        }
        if (n_failed > 0) {
            spdlog::error("The run completed with errors: {} section(s) failed a check of their input "
                          "and are not in the merged files (see above).", n_failed);
        }
        nlohmann::json extra = {{"sections", {{"count", runs.size()},
                                                 {"molecule_order", "grouped by section, input order within each"},
                                                 {"list", list}}},
                                {"chunks", chunks},
                                {"peak_rss_bytes", process_peak_rss_bytes()}};
        add_min_molecules_info(extra);
        add_gene_info(extra);
        write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior, extra);
        spdlog::info("Results of {} sections saved to '{}' in {} style ({} cells).", runs.size(),
                     args.output, to_string(args.output_style), format_count(total_cells));
        return n_with_errors > 0 ? kExitCompletedWithErrors : 0;
    }

    /// A run with a failed step keeps its scratch: --resume reuses the chunk
    /// results, the stitch and the finalisation of the sections and redoes only
    /// what failed.
    void clean_scratch(bool failed) {
        if (!opts.chunks.keep_scratch && !failed) {
            remove_scratch(scratch_dir, /*whole=*/true);
        } else if (!failed) {
            spdlog::info("The chunk scratch (store, fits, .seg, stitch and finalisation files) is "
                         "kept in '{}' (--keep-scratch).", scratch_dir);
        }
    }

    /// The whole chunked run: the store, the fits, every section, the reports, the
    /// merge and the scratch.
    int run() {
        using run_control::set_stage;
        run_started = std::chrono::steady_clock::now();
        scratch_dir = chunk_scratch_dir(opts.chunks, args.output);
        namespace fs = std::filesystem;
        const std::string params_path = scratch_path(scratch_dir, ScratchKind::RunParams);
        const std::string input_path = scratch_path(scratch_dir, ScratchKind::RunInput);
        const std::string params_now = params_toml_string(opts, "");
        // The gene map's content takes part in the input check: a changed map
        // must not reuse chunks segmented with the old one.
        const std::string files_now = input_files_fingerprint(coordinates, opts.prior);
        const std::string input_now = gene_map->has_value()
            ? files_now + "\ngene_map sha256 " + (*gene_map)->sha256 : files_now;
        auto read_text = [](const std::string& path) {
            std::string text;
            std::ifstream in(path);
            if (in) {
                std::ostringstream ss;
                ss << in.rdbuf();
                text = ss.str();
            }
            while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
            return text;
        };
        auto join_diffs = [](const std::vector<std::string>& items) {
            std::string out;
            for (const auto& item : items) out += (out.empty() ? "" : "; ") + item;
            return out;
        };
        // The one resume hint: printed by every interruption and failure that
        // leaves the scratch to continue from, also before the store.
        run_control::set_exit_note("The run's scratch is kept in '" + scratch_dir +
                                   "'. To continue the run, run: " + resume_command);
        bool resegment_for_outputs = false;
        auto write_records = [&]() {
            write_text_file_atomically(params_path, params_now + "\n");
            write_text_file_atomically(input_path, input_now + "\n");
        };
        if (!resume_requested) {
            std::error_code ec;
            fs::create_directories(scratch_dir, ec);
            remove_scratch(scratch_dir, /*whole=*/false);
            write_records();
        } else {
            const std::string saved = read_text(params_path);
            if (saved.empty()) {
                // No scratch of an earlier run to continue from: start from the
                // beginning (the store may still be reused by its fingerprint).
                spdlog::warn("--resume: no earlier run found in '{}', starting from the "
                             "beginning.", scratch_dir);
                std::error_code ec;
                fs::create_directories(scratch_dir, ec);
                remove_scratch(scratch_dir, /*whole=*/false);
                write_records();
            } else {
                const ParamDiffs diffs =
                    compare_run_params(saved, params_now, "in the chunk scratch");
                if (!diffs.result.empty()) {
                    throw std::runtime_error(
                        "Cannot resume the chunked run in '" + scratch_dir +
                        "': the parameters differ: " + join_diffs(diffs.result) +
                        ". Run with the original parameters, or without --resume to start from "
                        "the beginning.");
                }
                const std::string saved_input = read_text(input_path);
                if (!saved_input.empty() && saved_input != input_now) {
                    const bool same_files = saved_input.rfind(files_now + "\ngene_map ", 0) == 0;
                    throw std::runtime_error(
                        "Cannot resume the chunked run in '" + scratch_dir +
                        (same_files ? "': the --gene-map file differs. Run with the original "
                                      "gene map, or without --resume to start from the beginning."
                                    : "': the input data differ. Run with the original input, or "
                                      "without --resume to start from the beginning."));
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
                write_records();
            }
        }
        reuse_chunks = resume_requested && !resegment_for_outputs;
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
            store = store_chunks(tissue, chunk_work, coordinates, opts, args.output,
                                 resume_requested);
        }
        // The input passes leave their reader buffers in Arrow's pool (2 GiB
        // after the ovarian slide's store pass); every later stage would sit on
        // them.
        release_reader_memory();
        release_free_heap();
        create_runs();
        {
            const auto failures = check_chunked_prior_sections(store, chunk_work, opts);
            if (split) {
                // A section that covers less than 1 % of its molecules fails
                // its own check; the others are written and the failed section
                // is reported in run_info.json.
                for (const auto& [c, message] : failures) mark_failed(c, message);
                if (!failures.empty() && failures.size() == runs.size()) {
                    spdlog::error("Every section failed a check of its input; nothing is merged.");
                    return 1;
                }
            } else if (!failures.empty()) {
                // A prior that covers almost no molecule stops the run here,
                // before the fits.
                throw InputValidationError(failures.begin()->second);
            }
        }

        build_gene_views();
        {
            // Recorded before the fits, so that a failed run keeps it.
            nlohmann::json extra = nlohmann::json::object();
            add_gene_info(extra);
            write_run_info(out_paths.run_info, cli_cmd, n_threads, coordinates, opts.prior, extra);
        }

        fit_sections();
        if (!fits.empty() &&
            std::all_of(fits.begin(), fits.end(),
                        [](const ChunkSectionFit& fit) { return fit.skipped_no_confident; })) {
            throw InputValidationError(
                "Every tissue section has no molecule with a confidence of at least 0.25; "
                "there is nothing to segment. Check --scale and the noise model, or provide a "
                "valid prior segmentation.");
        }
        plan_report_sample();

        // Every section: segment its chunks, fit its fast colours and stitch it.
        for (int c = 1; c <= static_cast<int>(runs.size()); ++c) run_section(c);
        // The run's shared output files, written once from the chunks'
        // fragments; then the sections' cell offsets (the same numbering) for the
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
            spdlog::error("{}", run_control::exit_note());
        }
        clean_scratch(failed);
        if (report_failed) return kExitCompletedWithErrors;
        return rc;
    }
};

}  // namespace

/// The chunked path: every section of the dataset goes through the chunk store,
/// the shared fits, the per-chunk segmentation, the stitch and the per-chunk
/// finalisation; the run's output files are written once for all sections.
/// `--resume` restarts at the last completed step (finished chunks are not
/// segmented again, a finished stitch and finalisation are kept).
int run_chunked_run(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    bool resume,
    const std::string& resume_command,
    int n_threads,
    const std::vector<StainImageSpec>& stain_specs,
    const TissueSections& tissue,
    ChunkPreparation& chunk_work,
    const std::optional<GeneMap>& gene_map
) {
    ChunkedRun run{coordinates, opts, args, out_paths, cli_cmd, resume, resume_command, stain_specs,
                   tissue, chunk_work};
    run.n_threads = n_threads;
    run.gene_map = &gene_map;
    return run.run();
}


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
