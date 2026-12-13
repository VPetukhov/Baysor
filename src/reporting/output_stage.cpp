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
#include <functional>
#include <limits>
#include <map>
#include <string>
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

std::vector<std::string> cell_names_of(int n)
{
    std::vector<std::string> names(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) names[static_cast<std::size_t>(i)] = cell_name(i + 1);
    return names;
}

/// The molecule table, the first output (a core one: a failure stops the run).
void write_molecule_table(const OutputStageInputs& in, MoleculeData& data,
                          const std::vector<int>& assignment,
                          const std::vector<double>& assignment_confidence,
                          const std::vector<int>& cluster_per_molecule,
                          std::vector<std::string>& ncv_color) {
    run_control::set_stage("writing the molecule table");
    run_control::test_fail_point("molecule_table");
    spdlog::info("Saving segmented molecule table...");
    save_molecule_table(data, assignment, data.gene_names, in.output_style,
                        in.paths->segmented_df, &ncv_color, &assignment_confidence,
                        cluster_per_molecule.empty() ? nullptr : &cluster_per_molecule);
    // The molecule table is the last reader of the NCV colour strings and the
    // transcript IDs without --plot (the reports read both). Release them
    // before the polygon estimation, whose transient is the outputs-stage peak.
    if (!in.plot) {
        if (in.ncv_color) std::vector<std::string>().swap(*in.ncv_color);
        std::vector<std::uint64_t>().swap(data.source_transcript_id);
        release_free_heap();
    }
}

/// The cell stats (with the QC flags) as the run's matrix and its table.
template<int N, class IdxT>
void write_cell_stats(const OutputStageInputs& in, const MoleculeData& data,
                      const std::vector<int>& assignment,
                      const std::vector<double>& assignment_confidence,
                      const std::vector<int>& cluster_per_molecule,
                      const std::vector<int>& cluster_per_cell,
                      const std::vector<int>& cell_lifespan,
                      const std::vector<std::string>& cell_names, int n_cells,
                      Eigen::MatrixXd* cell_stats, std::vector<std::string>* col_names,
                      std::vector<std::string>* flags, QcFlagSummary* qc_summary) {
    run_control::set_stage("writing the cell stats");
    run_control::test_fail_point("cell_stats");
    spdlog::info("Saving cell stats...");
    const CellStatsColumns columns{N == 3, !cluster_per_cell.empty(),
                                   !assignment_confidence.empty(), !cluster_per_molecule.empty(),
                                   !cell_lifespan.empty()};
    *col_names = columns.names();
    cell_stats->resize(n_cells, static_cast<Eigen::Index>(col_names->size()));
    cell_stats->fill(std::numeric_limits<double>::quiet_NaN());

    // Global prior-label sizes for the prior QC flags.
    std::map<int, long long> prior_totals;
    for (int lab : data.prior_segmentation) {
        if (lab > 0) prior_totals[lab]++;
    }
    std::vector<QcCellStats> qc_cells(static_cast<std::size_t>(n_cells));

    const auto ids_by_cell = split_ids<IdxT>(assignment, n_cells, true);
    const std::vector<double>* ac_for_stats =
        assignment_confidence.empty() ? nullptr : &assignment_confidence;
    const std::vector<CellStatsRow> stat_rows = compute_cell_stats_rows<IdxT>(
        data, ids_by_cell, ac_for_stats, cluster_per_molecule, cluster_per_cell, cell_lifespan);
    for (int ci = 0; ci < n_cells; ++ci) {
        const CellStatsRow& row = stat_rows[static_cast<std::size_t>(ci)];
        const std::vector<double> values = cell_stats_values(row, columns);
        for (std::size_t c = 0; c < values.size(); ++c) {
            (*cell_stats)(ci, static_cast<Eigen::Index>(c)) = values[c];
        }
        QcCellStats& qc = qc_cells[static_cast<std::size_t>(ci)];
        qc.n_transcripts = static_cast<int>(row.n_transcripts);
        qc.prior_counts = row.prior_counts;
        qc.second_cluster_count = row.second_cluster_count;
        if (columns.assignment_confidence) qc.avg_assignment_confidence =
            row.avg_assignment_confidence;
    }

    *flags = compute_qc_flags(qc_cells, prior_totals, qc_summary);
    spdlog::info("QC flags: {}/{} cells flagged", // GCOVR_EXCL_LINE: gcov artifact
                 qc_summary->n_flagged_cells, qc_summary->n_cells);
    for (const auto& [flag_name, flag_count] : qc_summary->per_flag) {
        spdlog::info("  QC flag '{}': {} cell(s) ({:.1f}%)", // GCOVR_EXCL_LINE: gcov artifact
                     flag_name, flag_count,
                     100.0 * static_cast<double>(flag_count) /
                         static_cast<double>(std::max(1, qc_summary->n_cells)));
    }

    CellStatsMatrixRows rows(*cell_stats, cell_names, flags);
    save_cell_stats_rows(rows, *col_names, in.output_style, in.paths->cell_stats);
}

/// The polygon files (an optional stage: a failure is logged, the other
/// outputs are still written and the run exits with code 3).
template<int N, class IdxT>
bool write_polygons(const OutputStageInputs& in, const MoleculeData& data,
                    const std::vector<int>& assignment,
                    const std::vector<std::string>& cell_names,
                    PolygonCollection* poly_joined, PolygonStack* poly_stack) {
    return run_optional_output_stage(
        "polygons", "cell polygons", "The polygon files are not written.", [&]() {
            auto pos = data.position_matrix();
            auto polys = boundary_polygons_auto<IdxT>(
                pos, assignment, /*estimate_per_z=*/(N == 3), &cell_names, /*verbose=*/true,
                in.max_z_slices, in.polygon_style);
            *poly_joined = std::move(polys.first);
            *poly_stack = std::move(polys.second);

            if (in.output_style == OutputStyle::Parquet || in.polygon_format != PolygonFormat::None) {
                spdlog::info("Saving cell polygons...");
                if (in.output_style == OutputStyle::Parquet) {
                    if (N == 3) save_polygon_stack_geoparquet(*poly_stack, *in.paths);
                    else save_polygons_geoparquet(*poly_joined, in.paths->polygons_2d);
                } else {
                    if (N == 3) save_polygon_stack_geojson(*poly_stack, *in.paths, in.polygon_format);
                    else save_polygons_geojson(*poly_joined, in.paths->polygons_2d, in.polygon_format);
                }
            }
        });
}

/// The count matrix and its expected layer: the last core output (pipelines
/// such as sopa take it as the sign of a finished run).
template<class IdxT>
void write_counts(const OutputStageInputs& in, const MoleculeData& data,
                  const std::vector<int>& assignment,
                  const std::vector<std::string>& cell_names,
                  const std::vector<std::string>& qc_flags, int n_cells) {
    run_control::set_stage("writing the count matrix");
    run_control::test_fail_point("counts");
    spdlog::info("Saving count matrix...");
    const int ng = data.n_genes();
    // The rows come straight from the cells' molecules (no triplets, no
    // matrix); the 10x layout needs the non-zero count first, one more pass.
    const auto ids_by_cell = split_ids<IdxT>(assignment, n_cells, true);
    auto counts = [&]() { return CellGeneCountRows<IdxT>(ids_by_cell, data.gene, ng); };
    const std::vector<std::string> names(cell_names.begin(), cell_names.begin() + n_cells);
    static const std::optional<AnyCountMatrix> kNoExpected;
    const std::optional<AnyCountMatrix>& expected_counts =
        in.expected_counts ? *in.expected_counts : kNoExpected;
    // The expected-count file of the Parquet and TSV styles is written before
    // the count matrix, which stays the last core output.
    std::visit([&](const auto* expected) {
        using Matrix = std::remove_cv_t<std::remove_pointer_t<decltype(expected)>>;
        std::optional<SparseMatrixRows<typename Matrix::StorageIndex>> expected_rows;
        if (expected) expected_rows.emplace(*expected);
        auto rows = counts();
        if (in.output_style == OutputStyle::Parquet) {
            if (expected) {
                save_matrix_rows_to_10x_h5(*expected_rows, expected->nonZeros(), n_cells, ng,
                                           data.gene_names, names, in.paths->counts_expected,
                                           /*integer_values=*/false);
            }
            save_matrix_rows_to_10x_h5(rows, counts().nnz(), n_cells, ng, data.gene_names, names,
                                       in.paths->counts);
        } else if (in.count_matrix_format == "tsv") {
            if (expected) {
                save_matrix_rows_to_tsv(*expected_rows, n_cells, ng, data.gene_names, names,
                                        in.paths->counts_expected);
            }
            save_matrix_rows_to_tsv(rows, n_cells, ng, data.gene_names, names, in.paths->counts);
        } else {
            LoomColAttrs col_attrs;
            col_attrs["qc_flags"] = qc_flags;
            LoomLayerRows layers;
            if (expected) layers.emplace_back("expected", &*expected_rows);
            save_matrix_rows_to_loom(rows, layers, n_cells, ng, data.gene_names, names,
                                     in.paths->counts, col_attrs);
        }
    }, expected_matrix_pointer(expected_counts));
}

}  // namespace

template<int N, class IdxT>
OutputStageResult write_output_stage(const OutputStageInputs& in) {
    MoleculeData& data = *in.data;
    const std::vector<int>& assignment = *in.assignment;
    static const std::vector<double> kNoConfidence;
    static const std::vector<int> kNoInts;
    static const std::vector<std::string> kNoColor;
    const std::vector<double>& assignment_confidence =
        in.assignment_confidence ? *in.assignment_confidence : kNoConfidence;
    const std::vector<int>& cluster_per_molecule =
        in.cluster_per_molecule ? *in.cluster_per_molecule : kNoInts;
    const std::vector<int>& cluster_per_cell =
        in.cluster_per_cell ? *in.cluster_per_cell : kNoInts;
    const std::vector<int>& cell_lifespan = in.cell_lifespan ? *in.cell_lifespan : kNoInts;
    std::vector<std::string> unused_color;
    std::vector<std::string>& ncv_color = in.ncv_color ? *in.ncv_color : unused_color;
    const int n_cells = in.n_cells;
    // Names are indexed by cell id. They cover every assigned label so the
    // polygons are named exactly like the molecule table (#165); the cell-stats
    // and count-matrix writers read the first n_cells names.
    const std::vector<std::string> cell_names =
        cell_names_of(in.n_cell_names > 0 ? in.n_cell_names : n_cells);

    OutputStageResult result;
    int n_optional_failures = 0;

    write_molecule_table(in, data, assignment, assignment_confidence, cluster_per_molecule,
                         ncv_color);
    write_cell_stats<N, IdxT>(in, data, assignment, assignment_confidence, cluster_per_molecule,
                              cluster_per_cell, cell_lifespan, cell_names, n_cells,
                              &result.cell_stats, &result.cell_stat_col_names, &result.qc_flags,
                              &result.qc_summary);
    // The polygon files are written for the Parquet style, a format other than
    // `none`, or a report (the report draws the outlines); an optional stage.
    if (in.output_style == OutputStyle::Parquet || in.polygon_format != PolygonFormat::None ||
        in.plot) {
        result.have_polygons = write_polygons<N, IdxT>(in, data, assignment, cell_names,
                                                       &result.polygons, &result.polygon_stack);
        if (!result.have_polygons) {
            result.polygons.clear();
            result.polygon_stack.clear();
            ++n_optional_failures;
        }
    }
    write_counts<IdxT>(in, data, assignment, cell_names, result.qc_flags, n_cells);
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
