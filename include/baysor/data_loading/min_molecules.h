#pragma once

// `-m auto`: the minimal number of molecules of a real cell
// (`min_molecules_per_cell`) estimated from the data once per run, after the
// scale is known:
//
//     N = median over the prior segments of n_i * (scale / r_i)^2
//         (a prior with at least 30 segments of at least 5 molecules;
//          n_i the molecules of segment i, r_i = sqrt(2 (var_x + var_y)) of
//          their coordinates)
//       else the molecules in a disc of area pi * scale^2 around the median
//         molecule (square bins of that area, two grid offsets)
//     m = max(2, round(0.25 * N))
//
// The scale comes first (the given --scale, or the scale estimated from the
// prior, which under -m auto keeps a segment cutoff of its own: 50 molecules,
// see kMinMoleculesScaleCutoff), then -m from that scale; -m auto never
// changes the scale estimate.
//
// The inputs come from the passes a run already makes: the density from the
// tissue-section pass, the prior-segment moments from the pass that counts
// the molecules per prior label. Every value derived from -m (the noise
// neighbourhood, the prior-segment filter, the initial cells, the NCV
// neighbourhood) follows the estimate exactly as it follows an explicit -m.

#include "baysor/data_loading/sections.h"
#include "baysor/utils/options.h"

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

/// The rule's constants (notes/m-estimate/REPORT.md, sections 2.3 and 6).
inline constexpr double kMinMoleculesFactor = 0.25;          ///< m = round(0.25 N)
inline constexpr int kMinMoleculesFloor = 2;                 ///< one molecule is never a cell
inline constexpr std::int64_t kMinMoleculesPriorSegments = 30;  ///< prior segments for the prior method
inline constexpr std::int64_t kMinMoleculesSegmentSize = 5;  ///< molecules of a usable prior segment
inline constexpr double kMinMoleculesDisagreement = 3.0;     ///< prior vs density factor that warns
inline constexpr double kMinMoleculesSegmentRadius = 1.5;    ///< segment radius / scale that warns
inline constexpr int kMinMoleculesLow = 5;                   ///< m below this warns
/// With -m auto the scale estimated from a prior does not follow the -m
/// estimate: it reads the prior segments of at least this many molecules (the
/// former -m of the platform presets), filtered as an explicit -m of that value
/// would filter them ...
inline constexpr int kMinMoleculesScaleCutoff = 50;
/// ... lowered, per tissue section, to the largest cutoff that keeps at least
/// this many segments (1 when no cutoff does).
inline constexpr std::int64_t kMinMoleculesScaleSegments = 30;
/// Bins of the section pass's density counter (4 bytes each): above this the
/// counter coarsens by powers of two and the density count is approximate.
inline constexpr std::int64_t kMinMoleculesDensityMaxBins = std::int64_t{1} << 24;

/// `-m` / `min_molecules_per_cell` text: "auto" (any case) is
/// kMinMoleculesAuto, an integer is itself (0 and negative numbers are kept as
/// 0 for the "must be positive" error of fill_and_check_molecule_input_options).
/// Throws std::invalid_argument for anything else.
int parse_min_molecules_spec(const std::string& spec);

/// "auto" or the number.
std::string min_molecules_spec_string(int min_molecules_per_cell);

/// The second moment of one prior segment's molecules: their number and
/// var_x + var_y (population variances).
struct PriorSegmentMoments {
    double n = 0;
    double var = 0;
};

/// Side of the cells of the section pass's density counter for `scale`:
/// half of sqrt(pi) * scale, so that two by two cells are the bins of the
/// estimate at both grid offsets.
double density_counter_cell(double scale);

/// Molecules in a disc of area pi * scale^2 around the median molecule, from
/// molecule counts on a grid anchored at 0: the counts of square blocks of
/// k x k cells (k = the cell count nearest to sqrt(pi) * scale per side, at
/// least 1) are read at two offsets (0 and k / 2 cells), the count the median
/// molecule sees is taken at each (the molecule-weighted median of the block
/// counts), rescaled to the area pi * scale^2 when k cells are not exactly
/// sqrt(pi) * scale, and averaged. On the counter of `density_counter_cell`
/// (k = 2) this is exact; on a coarser grid it is an approximation.
template <class Count>
double density_cell_molecules(const CountGrid<Count>& grid, double scale);

/// The estimate of one run and how it was made.
struct MinMoleculesEstimate {
    bool computed = false;       ///< false: no scale (nothing estimated)
    bool automatic = false;      ///< -m auto: the run uses `m`
    double scale = 0;            ///< the scale the estimate used
    double n_density = 0;        ///< molecules per disc of radius `scale` at the median molecule
    bool density_exact = true;   ///< false: from the coarse section grid (the scale came later)
    bool has_prior = false;      ///< a prior segmentation was given
    std::int64_t prior_segments = 0;  ///< prior segments with at least 5 molecules
    double n_prior = 0;          ///< median of n_i (scale / r_i)^2 (prior_segments > 0)
    double prior_radius = 0;     ///< median r_i (prior_segments > 0)
    std::string method;          ///< "prior" or "density"
    double n = 0;                ///< the N of the rule
    int m = 0;                   ///< max(2, round(0.25 N))
    /// -m auto with the scale estimated from the prior: the molecule cutoff of
    /// the prior segments the scale estimate read (the smallest and largest over
    /// the sections); 0 when the scale was given.
    int scale_cutoff_min = 0;
    int scale_cutoff_max = 0;
    std::vector<std::string> warnings;
};

/// The rule of the header comment. `segments` holds the prior segments with at
/// least kMinMoleculesSegmentSize molecules (the others are ignored if given);
/// `has_prior` is false without a prior segmentation.
MinMoleculesEstimate estimate_min_molecules(double scale, double n_density, bool density_exact,
                                            bool has_prior,
                                            const std::vector<PriorSegmentMoments>& segments);

/// One line: "-m 643 estimated (-m auto): N = 2,574 molecules per cell of
/// radius 4.12 from 1,234 prior segments (method prior); m = round(0.25 N)".
std::string min_molecules_summary(const MinMoleculesEstimate& estimate);

/// The run_info.json record: value, method, N and its inputs, warnings.
nlohmann::json min_molecules_json(const MinMoleculesEstimate& estimate);

/// Set -m to an estimate and fill the values derived from it that are not set
/// explicitly: `confidence_nn_id` and, with a prior, `min_molecules_per_segment`
/// (the NCV neighbourhood is filled by fill_and_check_plotting_options). An
/// explicit -m is left alone.
void apply_min_molecules(RunOptions& opts, const MinMoleculesEstimate& estimate);

/// The estimate of an in-memory molecule table (preview, segfree): the density
/// method on (x, y) with `scale`, through the same counter as a run.
MinMoleculesEstimate estimate_min_molecules_of_points(const std::vector<double>& x,
                                                      const std::vector<double>& y,
                                                      double scale);

/// Log the estimate: for -m auto its summary and warnings, for an explicit -m
/// one line with the value the data suggest (and the scale/parameter check of
/// dataset_checks.h).
void log_min_molecules(const MinMoleculesEstimate& estimate, int min_molecules_per_cell);

}  // namespace baysor
