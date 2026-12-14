#pragma once

// The output stage of a run: the molecule table, the cell stats (with the QC
// flags), the polygons and the count matrix, from a segmentation result. A
// single-chunk piece goes through the same function, so its files are the
// monolith's byte for byte.
//
// `n_cells` labels are 1..n_cells; `n_cell_names` covers labels above n_cells
// (#165: the molecule table and the polygons are named like the cells).

#include "baysor/processing/data_processing/boundary_estimation.h"
#include "baysor/processing/models/expected_counts.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/qc_flags.h"
#include "baysor/utils/options.h"

#include <Eigen/Dense>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace baysor {

struct MoleculeData;

/// The inputs of the output stage (see the note above).
struct OutputStageInputs {
    MoleculeData* data = nullptr;
    const std::vector<int>* assignment = nullptr;
    const std::vector<double>* assignment_confidence = nullptr;  ///< may be null/empty
    /// Molecule clusters of the cell stats (`max_cluster_frac`, the second
    /// cluster count): the clustering result, or an input cluster column.
    const std::vector<int>* cluster_per_molecule = nullptr;
    /// The per-cell cluster column (the segmentation's cluster per cell).
    const std::vector<int>* cluster_per_cell = nullptr;
    const std::vector<int>* cell_lifespan = nullptr;
    /// NCV colours for the molecule table; freed before the polygons when
    /// `!plot` (nothing reads them then).
    std::vector<std::uint32_t>* ncv_color = nullptr;  ///< packed 0xRRGGBB
    /// The expected-count matrix (absent with --no-expected-counts).
    const std::optional<AnyCountMatrix>* expected_counts = nullptr;
    int n_cells = 0;
    int n_cell_names = 0;
    OutputStyle output_style = OutputStyle::Legacy;
    PolygonFormat polygon_format = PolygonFormat::FeatureCollection;
    std::string count_matrix_format;
    const OutputPaths* paths = nullptr;
    int max_z_slices = 10;
    PolygonStyle polygon_style = PolygonStyle::Legacy;
    bool plot = false;
};

struct OutputStageResult {
    Eigen::MatrixXd cell_stats;
    std::vector<std::string> cell_stat_col_names;
    std::vector<std::string> qc_flags;
    QcFlagSummary qc_summary;
    /// The polygons: a stack of one entry for 2D ("2d" = the joined
    /// collection), the z layers for 3D; empty when the stage did not run.
    PolygonStack polygon_stack;
    bool have_polygons = false;
    int n_optional_failures = 0;
};

/// Run `fn` as an optional output stage (the polygons): a failure or an out-of-memory
/// error is logged with `consequence`, the other outputs are still written and the
/// run ends with exit code 3. `key` is the test fail point. Returns false on failure.
bool run_optional_output_stage(const char* key, const char* stage, const std::string& consequence,
                               const std::function<void()>& fn);

/// Write the outputs of one run (or of one piece of a run). The molecules must
/// be in the order the outputs use (the input row order). `N` is the data's
/// dimensionality (2 or 3) and `IdxT` the run's molecule-ID type.
template<int N, class IdxT>
OutputStageResult write_output_stage(const OutputStageInputs& in);

extern template OutputStageResult write_output_stage<2, NarrowMoleculeIndex>(
    const OutputStageInputs&);
extern template OutputStageResult write_output_stage<3, NarrowMoleculeIndex>(
    const OutputStageInputs&);
extern template OutputStageResult write_output_stage<2, WideMoleculeIndex>(
    const OutputStageInputs&);
extern template OutputStageResult write_output_stage<3, WideMoleculeIndex>(
    const OutputStageInputs&);

}  // namespace baysor
