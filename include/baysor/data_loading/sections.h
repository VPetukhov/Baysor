#pragma once

// Disconnected tissue sections of a dataset, found from a density map of the
// kept molecules before they are loaded.
//
// A section is a function of a molecule's (x, y) only: `SectionMap` assigns
// every bin of a regular grid to one section, so the section of any molecule
// is a grid lookup. The map is a function of the set of kept molecules and the
// detection parameters: it does not depend on the input row order or the
// thread count, and its JSON form reproduces it exactly.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "baysor/data_loading/data.h"
#include "baysor/utils/bbox.h"
#include "baysor/reporting/report_image.h"
#include "baysor/utils/options.h"

namespace baysor {

class ChunkMap;
struct ChunkPlan;

/// Internal parameters of the detection. The user-facing switches (on/off and
/// the gap) are in SectionOptions (options.h).
struct SectionParams {
    /// Two tissue bins whose centres are at most this far apart belong to one
    /// piece (coordinate units, µm for every documented platform).
    double gap = 150.0;
    /// Side of the finest density bin. The grid is coarsened by powers of two
    /// while its bounding box holds more than `max_bins` bins.
    double base_bin = 16.0;
    std::int64_t max_bins = std::int64_t{1} << 22;
    /// A bin is tissue when it holds at least this fraction of the reference
    /// density (the bin count seen by the median molecule) ...
    double tissue_fraction = 0.025;
    /// ... and at least this many molecules.
    std::int64_t tissue_min_count = 4;
    /// The partition must hold over a range of density thresholds: tissue is
    /// linked at the lowest one (`tissue_fraction`, the coarsest partition),
    /// and a section that holds several pieces at `dense_factor` times that
    /// threshold is reported as dense pieces joined by sparse tissue.
    double dense_factor = 4.0;
    /// A tissue piece is a section of its own only when it holds at least
    /// the smaller of this fraction of all molecules and this many molecules
    /// (a small core of a tissue microarray holds 0.2 % of its slide) ...
    double min_section_molecule_fraction = 0.01;
    std::int64_t min_section_molecules = 50000;
    /// ... and its tissue area is at least the smaller of an absolute area
    /// (coordinate units^2; 0.2 mm^2 for µm) and a fraction of the largest
    /// piece's area (so that a small crop keeps its pieces). Smaller pieces
    /// are debris, attached to the nearest section. The piece with the most
    /// molecules is always a section.
    double min_section_area = 2e5;
    double min_section_area_fraction = 0.1;

    // Grid-only tissue mask: the sparse molecules of an ambient
    // cloud are removed from the tissue map before the pieces are linked, so
    // that a cloud on the glass does not join separate pieces.
    /// Side of the fine count grid the mask is fitted on (coordinate units).
    double mask_bin = 2.0;
    /// The fine grid is coarsened by powers of two while its bounding box
    /// holds more than this many bins.
    std::int64_t mask_max_bins = std::int64_t{1} << 26;
    /// Side of the local-count window, in fine cells (3 = 3 x 3 cells).
    int mask_window = 3;
    /// k of the equivalent k-NN distance d_eq = sqrt(k A / (pi L)); the cut is
    /// at mask_cut_factor x the signal mode's mean of d_eq.
    double mask_nn_k = 20.0;
    double mask_cut_factor = 4.0;
    /// A piece is a section only when its tissue at the dense-check threshold
    /// (10 % of the reference) covers the size rule's minimum area: a clump of
    /// ambient RNA that passes the size rule is debris, not a piece.
    bool mask_require_dense_tissue = true;
};

/// Counts of kept molecules on a regular grid of square bins. Bin (i, j) holds
/// the molecules with floor(x / base_bin) >> level == origin_x + i (same for y).
/// The count type saturates at its maximum: a 32-bit cell cannot overflow on a
/// whole slide, and counting further would not change the partition.
template <class Count>
struct CountGrid {
    double base_bin = 16.0;
    int level = 0;
    std::int64_t origin_x = 0;   ///< first column, in bins of this level
    std::int64_t origin_y = 0;
    std::int64_t nx = 0;
    std::int64_t ny = 0;
    std::vector<Count> counts;  ///< row-major, x fastest; nx * ny

    double bin_size() const;
    std::int64_t n_molecules() const;
};

/// Streaming builder of a CountGrid. Molecules can be added in any order.
/// The grid level is the smallest one whose bounding box has at most
/// `max_bins` bins, so the result does not depend on the order either (2 x 2
/// merges above the cap).
///
/// The counts are kept in a rectangle with some slack around the bounding box,
/// so that a growing box costs few reallocations; the rectangle never exceeds
/// the grid cap, since the box never does.
template <class Count>
class CountGridBuilder {
public:
    CountGridBuilder(double base_bin, std::int64_t max_bins);
    void add(double x, double y);
    /// Add a molecule by its base-cell indices (floor(x / base_bin)).
    void add_binned(std::int64_t i0, std::int64_t j0);
    std::int64_t base_index(double v) const;
    /// The grid of the molecules added so far. The counts are moved out of the
    /// builder (they are compacted in place), so the builder is spent after it.
    CountGrid<Count> finish();

private:
    void add_base(std::int64_t i0, std::int64_t j0);
    void coarsen();
    void grow(std::int64_t i, std::int64_t j);

    double base_bin_;
    std::int64_t max_bins_;
    int level_ = 0;
    bool any_ = false;
    std::int64_t min_i0_ = 0, max_i0_ = 0, min_j0_ = 0, max_j0_ = 0;  // bounding box, base bins
    std::int64_t cap_ox_ = 0, cap_oy_ = 0, cap_w_ = 0, cap_h_ = 0;    // allocated rectangle, level bins
    std::vector<Count> cap_counts_;
};

/// The 16 µm density grid of the detection: one count per molecule, 8 bytes
/// per bin (a whole slide stays far below the 64-bit maximum).
using DensityGrid = CountGrid<std::int64_t>;
using DensityGridBuilder = CountGridBuilder<std::int64_t>;

/// The fine grid of the mask (2 µm cells), 4 bytes per bin; the counts
/// saturate.
using FineGrid = CountGrid<std::uint32_t>;
using FineGridBuilder = CountGridBuilder<std::uint32_t>;

/// The cut of the tissue mask: keep a fine cell (and its molecules) in the
/// tissue map iff its local count reaches `local_cut`.
struct MaskCut {
    bool computed = false;           ///< the fine grid was fitted (mask option on)
    bool applied = false;            ///< false when the fit degenerates (no mask)
    std::int64_t local_cut = 0;      ///< keep a cell iff its local count >= this
    double rho_cut = 0.0;            ///< local_cut / (window * fine bin)^2
    double signal_mean_um = 0.0;     ///< mean d_eq of the fitted signal mode
    double factor = 4.0;             ///< the cut is at factor x signal_mean_um
    double bin_um = 2.0;             ///< effective fine bin (coarsened above the cap)
    int window = 3;
    std::int64_t dropped_molecules = 0;  ///< not in the masked tissue map
    double dropped_fraction = 0.0;
};

/// Fit the two-normal model to the molecule-weighted distribution of the
/// equivalent k-NN distance of every occupied fine cell and cut at
/// `factor` x the signal mean. Applied only when the fit gives two distinct
/// modes and a cut of at least one molecule per window.
MaskCut mask_cut(const FineGrid& fine, const SectionParams& params,
                 const std::vector<std::uint32_t>* local = nullptr);

/// The 16 µm tissue map of the fine cells with a local count >=
/// `cut.local_cut`, on the geometry of `all_molecules` (same bins, so the two
/// are comparable). All-zero when the cut was not applied.
DensityGrid masked_grid(const DensityGrid& all_molecules, const FineGrid& fine,
                        const MaskCut& cut, const std::vector<std::uint32_t>* local = nullptr);

/// The partition: one section id (1..n_sections) per grid bin. Every
/// coordinate maps to a bin (outside the grid: the nearest edge bin).
class SectionMap {
public:
    double base_bin = 16.0;
    int level = 0;
    std::int64_t origin_x = 0, origin_y = 0;
    std::int64_t nx = 0, ny = 0;
    int n_sections = 0;
    std::vector<std::int32_t> labels;  ///< row-major, x fastest

    double bin_size() const;
    /// Section of a molecule at (x, y): 1..n_sections, 0 when the map is
    /// empty (no molecules).
    int section_of(double x, double y) const;
    /// Run-length encoded labels and the grid geometry.
    std::string to_json() const;
    bool operator==(const SectionMap& other) const;
};

/// One section of the detection. Sections are numbered 1, 2, ... by
/// decreasing number of molecules (all molecules `section_of` assigns to
/// them); ties go to the section whose first tissue bin comes first in the
/// grid's row-major order (smaller y, then smaller x).
struct SectionInfo {
    int id = 0;                          ///< 1 = most molecules
    std::int64_t n_molecules = 0;        ///< all molecules section_of assigns to it
    std::int64_t n_tissue_molecules = 0; ///< in its own tissue bins
    double tissue_area = 0;              ///< coordinate units^2 (tissue bins)
    BBox box;                            ///< bounding box of its tissue bins
    BBox mol_box;                        ///< bounding box of its occupied bins
    int dense_pieces = 0;                ///< significant pieces at the dense threshold inside it
    int nearest = 0;                     ///< nearest other section (0: none)
    double nearest_distance = -1;        ///< centre distance of the closest tissue bins
    double label_x = 0, label_y = 0;     ///< where its id is drawn
};

struct SectionDetection {
    SectionParams params;
    DensityGrid grid;
    SectionMap map;
    std::vector<SectionInfo> sections;
    std::vector<std::uint8_t> tissue;    ///< per bin: 1 tissue of a section, 2 debris, 0 background
    double reference_count = 0;          ///< bin count of the median molecule
    double tissue_threshold = 0;         ///< bins with at least this many molecules are tissue
    double dense_threshold = 0;          ///< the higher threshold of the stability check
    int n_debris = 0;                    ///< tissue pieces attached as debris
    std::int64_t debris_molecules = 0;
    std::int64_t background_molecules = 0;  ///< molecules in non-tissue bins
    MaskCut mask;                        ///< the tissue-mask cut (applied or not)
    /// The masked density grid (`grid` with the ambient-RNA mask applied) when
    /// the mask was applied; the chunk plan's signal reads it instead of
    /// computing the mask again.
    std::optional<DensityGrid> masked;
    int demoted_pieces = 0;              ///< significant pieces without dense tissue
    std::int64_t demoted_molecules = 0;  ///< molecules of those pieces
    /// Pairs of sections closer than 2 x gap: (a, b, distance), a < b.
    struct ClosePair { int a = 0, b = 0; double distance = 0; };
    std::vector<ClosePair> close_pairs;

    std::int64_t n_molecules() const { return grid.n_molecules(); }
};

/// Detect the sections of a density grid, with the grid-only tissue mask
/// when `fine` is given: `grid` holds all molecules (the size rule and every
/// molecule count), `fine` the 2 µm cells the mask is fitted on and applied to.
/// The run always passes `fine`; `fine == nullptr` is an internal test form
/// that tests the partition without the mask.
SectionDetection detect_sections(const DensityGrid& grid, const FineGrid* fine,
                                     const SectionParams& params);

/// One section holding every molecule of the grid: the whole dataset as a
/// single tissue section, without running the piece detection (`--no-independent-sections`).
SectionDetection single_section_detection(const DensityGrid& grid);

/// One streaming pass over the input (a `MoleculeTable` pass): the density grid of the
/// molecules `load_molecules` keeps (row filters, gene exclusion patterns and
/// --min-molecules-per-gene) and, in the same pass, the dataset summary that
/// `summarize_dataset` gives. With `fine` non-null, the same pass also fills the
/// mask's fine grid. The grid is the chunk plan's mass grid too. With `density`
/// non-null, the same kept molecules are also added to that counter (the
/// density of the `-m auto` estimate, data_loading/min_molecules.h).
DensityGrid scan_density_grid(const std::string& path, const MoleculeInputOptions& opts,
                              const SectionParams& params, DatasetSummary* summary = nullptr,
                              FineGrid* fine = nullptr,
                              CountGridBuilder<std::uint32_t>* density = nullptr);


/// Base bin index floor(v / base_bin), clamped to +-2^30 (also maps NaN to
/// -2^30), so shifted and packed indices never overflow.
std::int64_t base_bin_index(double v, double base_bin);

/// Nearest source bin (index, -1 if none) of every bin of an nx x ny grid, by
/// exact Euclidean distance between bin centres (Felzenszwalb & Huttenlocher's
/// separable transform, carrying the arg-min). Deterministic.
std::vector<std::int32_t> nearest_source(const std::vector<std::uint8_t>& source,
                                         std::int64_t nx, std::int64_t ny);

/// JSON array of the run-length encoding [label, run, ...] of a flat label
/// grid, and the inverse (checking the runs cover `n` bins with labels in
/// [0, max_label]). `what` prefixes the error messages.
std::string labels_rle_json(const std::vector<std::int32_t>& labels);
std::vector<std::int32_t> labels_from_rle_json(const std::string& rle_json,
                                               std::int64_t n, std::int32_t max_label,
                                               const std::string& what);

/// Detection parameters from the user options.
SectionParams section_params(const SectionOptions& opts);

/// Predicted peak memory of each section's chunks, and of the whole
/// dataset (bytes), for the table and sections.json.
struct SectionPeaks {
    std::vector<double> per_section;
    double whole = 0;
};

/// Log/stdout lines: one line for a single section, otherwise a table.
std::vector<std::string> format_section_table(const SectionDetection& det,
                                                const SectionPeaks& peaks);
/// A diagnostic line; `warning` lines go to the log as warnings.
struct SectionMessage {
    bool warning = false;
    std::string text;
};

/// Diagnostics after the table: borderline pairs as warnings; a summary of
/// the attached debris and background molecules when there are several
/// sections (a warning when they are at least 1 % of the molecules); coarse
/// bins.
std::vector<SectionMessage> section_messages(const SectionDetection& det,
                                                 const SectionPeaks& peaks);

/// sections.json: the table, the parameters and the map.
std::string sections_json(const SectionDetection& det, const SectionPeaks& peaks,
                            const ChunkPlan* chunks = nullptr);

/// Schematic of the section locations: every bin of the map in the colour
/// of its section (debris and background in the colour of the section they
/// joined), occupied bins shaded by the molecule density, bins below the
/// tissue density grey, the id of each section at its label position and a
/// scale bar; y grows downwards, as in the HTML reports. With `chunks`, also
/// the chunk borders and ids.
Image8 section_schematic(const SectionDetection& det, const ChunkMap* chunks = nullptr);

/// sections.png: `section_schematic`, PNG-encoded.
std::vector<std::uint8_t> sections_png(const SectionDetection& det,
                                         const ChunkMap* chunks = nullptr);

} // namespace baysor
