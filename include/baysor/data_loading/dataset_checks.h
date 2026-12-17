#pragma once

// The checks docs/run.md promises for a run's input, as functions of plain
// numbers: the prior diagnostics and the prior-coverage error, and the
// scale/unit and scale/parameter warnings. A single run feeds them from the
// loaded molecules; the chunked run from its tables pass and its per-piece
// noise fits, so that both paths warn about the same mistakes.

#include "baysor/utils/options.h"

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

/// The molecules of a run that has a prior, as the checks see them: how many
/// carry a prior label, how many distinct labels above 0 occur, and how many
/// molecules the run has.
struct PriorFigures {
    std::int64_t labelled = 0;
    std::int64_t segments = 0;
    std::int64_t total = 0;
    /// False when the prior produced no label vector at all (a boundary prior
    /// that holds no molecule): there is then nothing to diagnose or refuse.
    bool labels_read = true;
};

/// Counts the active prior labels of a chunk table (or any per-label count
/// list): a label counts when it has at least `min_molecules_per_segment`
/// stored molecules; index 0 is a label, not an unassigned slot. `total` is
/// the number of molecules the run has. One implementation for the
/// single-piece and the per-piece prior checks.
PriorFigures count_active_prior_labels(const std::vector<std::int64_t>& per_label,
                                       int min_molecules_per_segment,
                                       std::int64_t total);

/// The box of a set of molecules (any coordinates), for the prior diagnostics.
struct MoleculeBox {
    bool valid = false;
    double x_min = 0, x_max = 0;
    double y_min = 0, y_max = 0;
    double z_min = 0, z_max = 0;
};

/// The text of the `molecule bbox ...` part of a `Prior diagnostics:` line,
/// the same wording as the monolith's.
std::string format_molecule_bbox(const MoleculeBox& box, bool include_z);

/// The `Prior diagnostics:` line: the prior's type, its segments, the share of
/// the molecules inside it and `extent` — the text after the percentage, e.g.
/// ", molecule bbox x=[…], y=[…]"; empty when the run has no extent to report.
void log_prior_diagnostics(PriorInputType type, const PriorFigures& figures,
                           const std::string& extent);

/// The prior-coverage error: a prior that covers less than 1 % of the molecules
/// is a unit or origin mismatch, not a usable prior. Returns true when the
/// coverage is that low. Throws InputValidationError, or warns with
/// `ignore_input_errors`.
bool check_prior_coverage(const PriorFigures& figures, double scale, bool ignore_input_errors);

/// The extent of a run's molecules, the box the scale/parameter check reads.
/// `known == false` (or an empty dimension) skips that check: the chunked path
/// has the plan's 2D territory boxes and nothing for z.
struct MoleculeExtent {
    double dx = 0;
    double dy = 0;
    double dz = 0;  ///< 0 for 2D data and for a 3D run without an extent
    bool is_3d = false;
    bool known = true;
};

/// The scale/unit and scale/parameter warnings of docs/run.md: the scale
/// against the median signal nearest-neighbour distance and against the
/// molecule density implied by the extent.
void warn_about_scale(double scale, double median_signal_nn, std::int64_t n_molecules,
                      const MoleculeExtent& extent, int min_molecules_per_cell);

} // namespace baysor
