#include "baysor/reporting/output_stage.h"

#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/models/cell_stats.h"
#include "baysor/processing/models/molecule_index.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/run_control.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace baysor {

bool run_optional_output_stage(const char* key, const char* stage, const std::string& consequence,
                               const std::function<void()>& fn) {
    run_control::set_stage(stage);
    try {
        run_control::test_fail_point(key);
        fn();
        return true;
    } catch (const std::bad_alloc&) {
        spdlog::error("Out of memory during {}. {}", stage, consequence);
    } catch (const std::exception& e) {
        spdlog::error("Error during {}: {}. {}", stage, e.what(), consequence);
    }
    return false;
}

namespace {

/// The count matrix of the output stage, one cell at a time from its molecules.
template<class IdxT>
class CellGeneCountRows : public CountMatrixRowSource {
public:
    CellGeneCountRows(const std::vector<std::vector<IdxT>>& ids_by_cell,
                      const std::vector<int>& genes, int n_genes)
        : ids_by_cell_(ids_by_cell), genes_(genes), n_genes_(n_genes),
          counts_(static_cast<std::size_t>(n_genes), 0.0f) {}

    bool next() override {
        if (cell_ >= ids_by_cell_.size()) return false;
        row_.cell = static_cast<std::int32_t>(cell_ + 1);
        row_.genes.clear();
        row_.values.clear();
        for (IdxT mol : ids_by_cell_[cell_++]) {
            const int gene = genes_[static_cast<std::size_t>(mol)];
            if (gene <= 0 || gene > n_genes_) continue;
            if (counts_[static_cast<std::size_t>(gene - 1)]++ == 0.0f) row_.genes.push_back(gene - 1);
        }
        std::sort(row_.genes.begin(), row_.genes.end());
        for (std::int32_t g : row_.genes) {
            row_.values.push_back(std::exchange(counts_[static_cast<std::size_t>(g)], 0.0f));
        }
        return true;
    }
    const CountMatrixRow& row() const override { return row_; }

    /// The non-zeros of the rows not read yet (consumes them).
    std::int64_t nnz() {
        std::int64_t n = 0;
        while (next()) n += static_cast<std::int64_t>(row_.genes.size());
        return n;
    }

private:
    const std::vector<std::vector<IdxT>>& ids_by_cell_;
    const std::vector<int>& genes_;
    int n_genes_ = 0;
    std::vector<float> counts_;
    std::size_t cell_ = 0;
    CountMatrixRow row_;
};

/// The expected-count matrix of either index width, or a null pointer.
std::variant<const CountMatrix32*, const CountMatrix*> expected_matrix_pointer(
    const std::optional<AnyCountMatrix>& m) {
    if (!m) return static_cast<const CountMatrix32*>(nullptr);
    return std::visit([](const auto& x) {
        return std::variant<const CountMatrix32*, const CountMatrix*>(&x);
    }, *m);
}

}  // namespace

template<int N, class IdxT>
OutputStageResult write_output_stage(const OutputStageInputs& in) {
    MoleculeData& data = *in.data;
    const std::vector<int>& assignment = *in.assignment;
    static const std::vector<double> kNoConfidence;
    static const std::vector<int> kNoClusters;
    static const std::vector<int> kNoLifespan;
    static const std::vector<std::string> kNoColor;
    static const std::optional<AnyCountMatrix> kNoExpected;
    const std::vector<double>& assignment_confidence =
        in.assignment_confidence ? *in.assignment_confidence : kNoConfidence;
    const std::vector<int>& cluster_per_molecule =
        in.cluster_per_molecule ? *in.cluster_per_molecule : kNoClusters;
    const std::vector<int>& cluster_per_cell =
        in.cluster_per_cell ? *in.cluster_per_cell : kNoClusters;
    const std::vector<int>& cell_lifespan =
        in.cell_lifespan ? *in.cell_lifespan : kNoLifespan;
    static std::vector<std::string> kUnusedColor;
    std::vector<std::string>& ncv_color = in.ncv_color ? *in.ncv_color : kUnusedColor;
    const std::optional<AnyCountMatrix>& expected_counts =
        in.expected_counts ? *in.expected_counts : kNoExpected;
    const int n_cells = in.n_cells;
    const OutputPaths& paths = *in.paths;

    OutputStageResult result;
    int n_optional_failures = 0;
    auto optional_stage = [&](const char* key, const char* stage, const std::string& consequence,
                              const std::function<void()>& fn) {
        const bool ok = run_optional_output_stage(key, stage, consequence, fn);
        if (!ok) ++n_optional_failures;
        return ok;
    };

// Save per-molecule segmentation table
run_control::set_stage("writing the molecule table");
run_control::test_fail_point("molecule_table");
spdlog::info("Saving segmented molecule table...");
const std::vector<double>* ac_ptr = assignment_confidence.empty()
                                    ? nullptr : &assignment_confidence;
if (in.output_style == OutputStyle::Parquet) {
    save_segmented_df_parquet(
        data, assignment, data.gene_names, paths.segmented_df,
        &ncv_color, ac_ptr, cluster_per_molecule.empty() ? nullptr : &cluster_per_molecule
    );
} else {
    save_segmented_df(
        data, assignment, data.gene_names, paths.segmented_df,
        &ncv_color, ac_ptr, cluster_per_molecule.empty() ? nullptr : &cluster_per_molecule
    );
}
// Item 7: the molecule table is the last reader of the NCV colour
// strings and the transcript IDs without --plot (the reports read
// both). Release them before the polygon estimation, whose transient
// is the outputs-stage peak.
if (!in.plot) {
    if (in.ncv_color) std::vector<std::string>().swap(*in.ncv_color);
    std::vector<std::uint64_t>().swap(data.source_transcript_id);
    release_free_heap();
}

// Save per-cell stats CSV
run_control::set_stage("writing the cell stats");
run_control::test_fail_point("cell_stats");
spdlog::info("Saving cell stats...");
Eigen::MatrixXd cell_stats_mat;
std::vector<std::string> cell_stat_col_names;
std::vector<std::string> qc_flags;
QcFlagSummary qc_summary;
// Names are indexed by cell id. They cover every assigned label so the
// polygons are named exactly like the molecule table (#165); the cell-stats
// writer reads only the first n_cells names.
const int n_cell_names = in.n_cell_names > 0 ? in.n_cell_names : n_cells;
std::vector<std::string> cell_names(n_cell_names);
for (int i = 0; i < n_cell_names; ++i) {
    cell_names[i] = "cell_" + std::to_string(i + 1);
}
{
    auto ids_by_cell = split_ids<IdxT>(assignment, n_cells, true);
    const std::vector<double>* ac_for_stats =
        assignment_confidence.empty() ? nullptr : &assignment_confidence;

    // Column names — order matches Julia:
    // cell, x, y, [z,] [cluster,] n_transcripts, density, elongation, area,
    // avg_confidence, [avg_assignment_confidence,] [max_cluster_frac,] [lifespan]
    bool has_cluster = !cluster_per_cell.empty();
    bool has_ac      = !assignment_confidence.empty();
    bool has_clmol   = !cluster_per_molecule.empty();
    bool has_lspan   = !cell_lifespan.empty();

    cell_stat_col_names = {"x", "y"};
    if (N == 3) cell_stat_col_names.push_back("z");
    if (has_cluster) cell_stat_col_names.push_back("cluster");    // matches Julia position
    cell_stat_col_names.push_back("n_transcripts");
    cell_stat_col_names.push_back("density");
    cell_stat_col_names.push_back("elongation");
    cell_stat_col_names.push_back("area");
    cell_stat_col_names.push_back("avg_confidence");
    if (has_ac)    cell_stat_col_names.push_back("avg_assignment_confidence");
    if (has_clmol) cell_stat_col_names.push_back("max_cluster_frac");
    if (has_lspan) cell_stat_col_names.push_back("lifespan");

    // Build name→index map so writing order is independent of names order
    std::unordered_map<std::string, int> ci_map;
    for (int i = 0; i < static_cast<int>(cell_stat_col_names.size()); ++i)
        ci_map[cell_stat_col_names[i]] = i;

    int n_cols = static_cast<int>(cell_stat_col_names.size());
    cell_stats_mat.resize(n_cells, n_cols);
    cell_stats_mat.fill(std::numeric_limits<double>::quiet_NaN());

    // Global prior-label sizes for the prior QC flags.
    std::map<int, long long> prior_totals;
    for (int lab : data.prior_segmentation) {
        if (lab > 0) prior_totals[lab]++;
    }
    std::vector<QcCellStats> qc_cells(n_cells);

    // The per-cell numbers are the cell-stats stage's own arithmetic,
    // factored out so that the chunk runner computes the same rows.
    const std::vector<CellStatsRow> stat_rows = compute_cell_stats_rows<IdxT>(
        data, ids_by_cell, ac_for_stats, cluster_per_molecule, cluster_per_cell,
        cell_lifespan);
    for (int ci = 0; ci < n_cells; ++ci) {
        const CellStatsRow& row = stat_rows[static_cast<std::size_t>(ci)];

        QcCellStats& qc = qc_cells[ci];
        qc.n_transcripts = static_cast<int>(row.n_transcripts);
        qc.prior_counts = row.prior_counts;
        qc.second_cluster_count = row.second_cluster_count;

        cell_stats_mat(ci, ci_map["x"]) = row.x;
        cell_stats_mat(ci, ci_map["y"]) = row.y;
        if (N == 3) cell_stats_mat(ci, ci_map["z"]) = row.z;

        cell_stats_mat(ci, ci_map["n_transcripts"]) = row.n_transcripts;
        cell_stats_mat(ci, ci_map["avg_confidence"]) = row.avg_confidence;
        if (has_ac)      cell_stats_mat(ci, ci_map["avg_assignment_confidence"]) =
            row.avg_assignment_confidence;
        if (has_cluster) cell_stats_mat(ci, ci_map["cluster"]) = row.cluster;
        if (has_lspan)   cell_stats_mat(ci, ci_map["lifespan"]) = row.lifespan;

        // The matrix is pre-filled with NaN; keep the same cells NaN
        // by copying the hull metrics only where they were computed.
        if (row.n_transcripts > 2) {
            cell_stats_mat(ci, ci_map["area"]) = row.area;
            cell_stats_mat(ci, ci_map["density"]) = row.density;
            cell_stats_mat(ci, ci_map["elongation"]) = row.elongation;
        }

        if (has_clmol && row.n_transcripts > 0) {
            cell_stats_mat(ci, ci_map["max_cluster_frac"]) = row.max_cluster_frac;
        }

        if (has_ac) qc.avg_assignment_confidence = row.avg_assignment_confidence;
    }

    qc_flags = compute_qc_flags(qc_cells, prior_totals, &qc_summary);
    spdlog::info("QC flags: {}/{} cells flagged", // GCOVR_EXCL_LINE: gcov artifact
                 qc_summary.n_flagged_cells, qc_summary.n_cells);
    for (const auto& [flag_name, flag_count] : qc_summary.per_flag) {
        spdlog::info("  QC flag '{}': {} cell(s) ({:.1f}%)", // GCOVR_EXCL_LINE: gcov artifact
                     flag_name, flag_count,
                     100.0 * static_cast<double>(flag_count) /
                         static_cast<double>(std::max(1, qc_summary.n_cells)));
    }

    if (in.output_style == OutputStyle::Parquet) {
        save_cell_stat_df_parquet(cell_stats_mat, cell_names, cell_stat_col_names,
                                  paths.cell_stats, &qc_flags);
    } else {
        save_cell_stat_df(cell_stats_mat, cell_names, cell_stat_col_names,
                          paths.cell_stats, &qc_flags);
    }
}

// Save cell polygons as GeoJSON
PolygonCollection poly_joined;
PolygonStack poly_stack;
bool have_polygons = false;
if (in.output_style == OutputStyle::Parquet || in.polygon_format != "none" || in.plot) {
    const bool ok = optional_stage("polygons", "cell polygons",
        "The polygon files are not written.", [&]() {
        auto pos = data.position_matrix();
        auto polys = boundary_polygons_auto<IdxT>(
            pos, assignment, /*estimate_per_z=*/(N == 3), &cell_names, /*verbose=*/true,
            in.max_z_slices, in.polygon_style);
        poly_joined = std::move(polys.first);
        poly_stack = std::move(polys.second);
        have_polygons = true;

        if (in.output_style == OutputStyle::Parquet || in.polygon_format != "none") {
            spdlog::info("Saving cell polygons...");
            if (in.output_style == OutputStyle::Parquet) {
                if (N == 3) {
                    save_polygon_stack_geoparquet(poly_stack, paths);
                } else {
                    save_polygons_geoparquet(poly_joined, paths.polygons_2d);
                }
            } else {
                if (N == 3) {
                    save_polygon_stack_geojson(poly_stack, paths, in.polygon_format);
                } else {
                    save_polygons_geojson(poly_joined, paths.polygons_2d, in.polygon_format);
                }
            }
        }
    });
    if (!ok) {
        poly_joined.clear();
        poly_stack.clear();
        have_polygons = false;
    }
}

// Save count matrix: the last core output (pipelines such as sopa take
// the count matrix as the sign of a finished run).
run_control::set_stage("writing the count matrix");
run_control::test_fail_point("counts");
spdlog::info("Saving count matrix...");
{
    const int ng = data.n_genes();
    std::vector<std::string> cell_names_cm(cell_names.begin(), cell_names.begin() + n_cells);
    // The rows come straight from the cells' molecules (no triplets, no
    // matrix); the 10x layout needs the non-zero count first, one more pass.
    const auto ids_by_cell = split_ids<IdxT>(assignment, n_cells, true);
    auto counts = [&]() { return CellGeneCountRows<IdxT>(ids_by_cell, data.gene, ng); };
    // The expected-count file of the Parquet and TSV styles is written
    // before the count matrix, which stays the last core output.
    std::visit([&](const auto* expected) {
        using Matrix = std::remove_cv_t<std::remove_pointer_t<decltype(expected)>>;
        std::optional<SparseMatrixRows<typename Matrix::StorageIndex>> expected_rows;
        if (expected) expected_rows.emplace(*expected);
        auto rows = counts();
        if (in.output_style == OutputStyle::Parquet) {
            if (expected) {
                save_matrix_rows_to_10x_h5(*expected_rows, expected->nonZeros(), n_cells, ng,
                                           data.gene_names, cell_names_cm, paths.counts_expected,
                                           /*integer_values=*/false);
            }
            save_matrix_rows_to_10x_h5(rows, counts().nnz(), n_cells, ng, data.gene_names,
                                       cell_names_cm, paths.counts);
        } else if (in.count_matrix_format == "tsv") {
            if (expected) {
                save_matrix_rows_to_tsv(*expected_rows, n_cells, ng, data.gene_names,
                                        cell_names_cm, paths.counts_expected);
            }
            save_matrix_rows_to_tsv(rows, n_cells, ng, data.gene_names, cell_names_cm,
                                    paths.counts);
        } else {
            LoomColAttrs col_attrs;
            col_attrs["qc_flags"] = qc_flags;
            LoomLayerRows layers;
            if (expected) layers.emplace_back("expected", &*expected_rows);
            save_matrix_rows_to_loom(rows, layers, n_cells, ng, data.gene_names, cell_names_cm,
                                     paths.counts, col_attrs);
        }
    }, expected_matrix_pointer(expected_counts));
}

    result.cell_stats = std::move(cell_stats_mat);
    result.cell_stat_col_names = std::move(cell_stat_col_names);
    result.qc_flags = std::move(qc_flags);
    result.qc_summary = qc_summary;
    result.polygons = std::move(poly_joined);
    result.polygon_stack = std::move(poly_stack);
    result.have_polygons = have_polygons;
    result.n_optional_failures = n_optional_failures;
    return result;
}

#define BAYSOR_INSTANTIATE_OUTPUT_STAGE(N, IDXT)                                     \
    template OutputStageResult write_output_stage<N, IDXT>(const OutputStageInputs&);

BAYSOR_INSTANTIATE_OUTPUT_STAGE(2, NarrowMoleculeIndex)
BAYSOR_INSTANTIATE_OUTPUT_STAGE(3, NarrowMoleculeIndex)
BAYSOR_INSTANTIATE_OUTPUT_STAGE(2, WideMoleculeIndex)
BAYSOR_INSTANTIATE_OUTPUT_STAGE(3, WideMoleculeIndex)

#undef BAYSOR_INSTANTIATE_OUTPUT_STAGE

}  // namespace baysor
