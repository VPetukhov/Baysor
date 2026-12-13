#pragma once

// Disconnected tissue pieces ("components") of a dataset, found from a density
// map of the kept molecules before they are loaded.
//
// A component is a function of a molecule's (x, y) only: `ComponentMap`
// assigns every bin of a regular grid to one component, so the component of
// any molecule is a grid lookup. The map is a function of the set of kept
// molecules and the detection parameters: it does not depend on the input row
// order or the thread count, and its JSON form reproduces it exactly.

#include <cstdint>
#include <string>
#include <vector>

#include <utility>

#include "baysor/data_loading/data.h"
#include "baysor/reporting/report_image.h"
#include "baysor/utils/options.h"

namespace baysor {

class ChunkMap;
struct ChunkPlan;

/// Internal parameters of the detection. The user-facing switches (on/off and
/// the gap) are in ComponentOptions (options.h).
struct ComponentParams {
    /// Two tissue bins whose centres are at most this far apart belong to one
    /// component (coordinate units, µm for every documented platform).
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
    /// and a component that holds several pieces at `dense_factor` times that
    /// threshold is reported as dense pieces joined by sparse tissue.
    double dense_factor = 4.0;
    /// A tissue piece is a component of its own only when it holds at least
    /// the smaller of this fraction of all molecules and this many molecules
    /// (a small core of a tissue microarray holds 0.2 % of its slide) ...
    double min_component_molecule_fraction = 0.01;
    std::int64_t min_component_molecules = 50000;
    /// ... and its tissue area is at least the smaller of an absolute area
    /// (coordinate units^2; 0.2 mm^2 for µm) and a fraction of the largest
    /// piece's area (so that a small crop keeps its pieces). Smaller pieces
    /// are debris, attached to the nearest component. The piece with the most
    /// molecules is always a component.
    double min_component_area = 2e5;
    double min_component_area_fraction = 0.1;

    // Grid-only tissue mask (REPORT-2 §3): the sparse molecules of an ambient
    // cloud are removed from the tissue map before the pieces are linked, so
    // that a cloud on the glass does not join separate pieces.
    /// Apply the mask at all (`--no-component-mask` turns it off).
    bool mask = true;
    /// Side of the fine count grid the mask is fitted on (coordinate units).
    double mask_bin = 2.0;
    /// The fine grid is coarsened by powers of two while its bounding box
    /// holds more than this many bins.
    std::int64_t mask_max_bins = std::int64_t{1} << 26;
    /// Side of the local-count window, in fine cells (3 = 3 x 3 cells).
    int mask_window = 3;
    /// k of the equivalent k-NN distance d_eq = sqrt(k A / (pi L)); the cut is
    /// at mask_cut_factor x the signal component's mean of d_eq.
    double mask_nn_k = 20.0;
    double mask_cut_factor = 4.0;
    /// A piece is a component only when its tissue at the dense-check threshold
    /// (10 % of the reference) covers the size rule's minimum area: a clump of
    /// ambient RNA that passes the size rule is debris, not a piece.
    bool mask_require_dense_tissue = true;
};

/// Counts of kept molecules on a regular grid of square bins. Bin (i, j) holds
/// the molecules with floor(x / base_bin) >> level == origin_x + i (same for y).
struct DensityGrid {
    double base_bin = 16.0;
    int level = 0;
    std::int64_t origin_x = 0;   ///< first column, in bins of this level
    std::int64_t origin_y = 0;
    std::int64_t nx = 0;
    std::int64_t ny = 0;
    std::vector<std::int64_t> counts;  ///< row-major, x fastest; nx * ny

    double bin_size() const;
    std::int64_t n_molecules() const;
};

/// Streaming builder of a DensityGrid. Molecules can be added in any order.
/// The grid level is the smallest one whose bounding box has at most
/// `max_bins` bins, so the result does not depend on the order either.
class DensityGridBuilder {
public:
    DensityGridBuilder(double base_bin, std::int64_t max_bins);
    void add(double x, double y);
    /// Add a molecule by its base-cell indices (floor(x / base_bin)).
    void add_binned(std::int64_t i0, std::int64_t j0);
    /// Add a molecule that is kept only if its gene reaches the
    /// --min-molecules-per-gene threshold: it is held back (8 bytes) until the
    /// gene has `min_count` molecules, and dropped by finish() otherwise.
    void add_pending(double x, double y, int gene, std::int64_t gene_count, std::int64_t min_count);
    DensityGrid finish() const;

private:
    struct Key { std::int32_t i, j; };
    void add_base(std::int64_t i0, std::int64_t j0);
    void coarsen();
    void grow(std::int64_t i, std::int64_t j);
    std::int64_t base_index(double v) const;

    double base_bin_;
    std::int64_t max_bins_;
    int level_ = 0;
    bool any_ = false;
    std::int64_t min_i0_ = 0, max_i0_ = 0, min_j0_ = 0, max_j0_ = 0;  // bounding box, base bins
    std::int64_t cap_ox_ = 0, cap_oy_ = 0, cap_w_ = 0, cap_h_ = 0;    // allocated rectangle, level bins
    std::vector<std::int64_t> cap_counts_;
    std::vector<std::vector<Key>> pending_;  // per gene, until it reaches the threshold
};

/// Counts of kept molecules on the fine grid of the mask (2 µm cells), 4 bytes
/// per bin. Geometry as DensityGrid.
struct FineGrid {
    double base_bin = 2.0;
    int level = 0;
    std::int64_t origin_x = 0;
    std::int64_t origin_y = 0;
    std::int64_t nx = 0;
    std::int64_t ny = 0;
    std::vector<std::uint32_t> counts;  ///< row-major, x fastest; nx * ny

    double bin_size() const;
    std::int64_t n_molecules() const;
};

/// Streaming builder of a FineGrid, with the same order-independent
/// coarsening as DensityGridBuilder (2 x 2 merges above `max_bins` bins).
class FineGridBuilder {
public:
    FineGridBuilder(double base_bin, std::int64_t max_bins);
    void add(double x, double y);
    /// Add a molecule by its base-cell indices (floor(x / base_bin)).
    void add_binned(std::int64_t i0, std::int64_t j0);
    std::int64_t base_index(double v) const;
    FineGrid finish() const;

private:
    void add_base(std::int64_t i0, std::int64_t j0);
    void coarsen();
    void grow(std::int64_t i, std::int64_t j);

    double base_bin_;
    std::int64_t max_bins_;
    int level_ = 0;
    bool any_ = false;
    std::int64_t min_i0_ = 0, max_i0_ = 0, min_j0_ = 0, max_j0_ = 0;
    std::int64_t cap_ox_ = 0, cap_oy_ = 0, cap_w_ = 0, cap_h_ = 0;
    std::vector<std::uint32_t> cap_counts_;
};

/// The cut of the tissue mask: keep a fine cell (and its molecules) in the
/// tissue map iff its local count reaches `local_cut`.
struct MaskCut {
    bool computed = false;           ///< the fine grid was fitted (mask option on)
    bool applied = false;            ///< false when the fit degenerates (no mask)
    std::int64_t local_cut = 0;      ///< keep a cell iff its local count >= this
    double rho_cut = 0.0;            ///< local_cut / (window * fine bin)^2
    double signal_mean_um = 0.0;     ///< mean d_eq of the fitted signal component
    double factor = 4.0;             ///< the cut is at factor x signal_mean_um
    double bin_um = 2.0;             ///< effective fine bin (coarsened above the cap)
    int window = 3;
    std::int64_t dropped_molecules = 0;  ///< not in the masked tissue map
    double dropped_fraction = 0.0;
};

/// Fit the two-normal model to the molecule-weighted distribution of the
/// equivalent k-NN distance of every occupied fine cell and cut at
/// `factor` x the signal mean. Applied only when the fit gives two distinct
/// components and a cut of at least one molecule per window.
MaskCut mask_cut(const FineGrid& fine, const ComponentParams& params);

/// The 16 µm tissue map of the fine cells with a local count >=
/// `cut.local_cut`, on the geometry of `all_molecules` (same bins, so the two
/// are comparable). All-zero when the cut was not applied.
DensityGrid masked_grid(const DensityGrid& all_molecules, const FineGrid& fine,
                        const MaskCut& cut);

/// The partition: one component id (1..n_components) per grid bin. Every
/// coordinate maps to a bin (outside the grid: the nearest edge bin).
class ComponentMap {
public:
    double base_bin = 16.0;
    int level = 0;
    std::int64_t origin_x = 0, origin_y = 0;
    std::int64_t nx = 0, ny = 0;
    int n_components = 0;
    std::vector<std::int32_t> labels;  ///< row-major, x fastest

    double bin_size() const;
    /// Component of a molecule at (x, y): 1..n_components, 0 when the map is
    /// empty (no molecules).
    int component_of(double x, double y) const;
    /// Run-length encoded labels and the grid geometry.
    std::string to_json() const;
    static ComponentMap from_json(const std::string& text);
    bool operator==(const ComponentMap& other) const;
};

/// One component of the detection. Components are numbered 1, 2, ... by
/// decreasing number of molecules (all molecules component_of assigns to
/// them); ties go to the component whose first tissue bin comes first in the
/// grid's row-major order (smaller y, then smaller x).
struct ComponentInfo {
    int id = 0;                          ///< 1 = most molecules
    std::int64_t n_molecules = 0;        ///< all molecules component_of assigns to it
    std::int64_t n_tissue_molecules = 0; ///< in its own tissue bins
    double tissue_area = 0;              ///< coordinate units^2 (tissue bins)
    double x_min = 0, x_max = 0, y_min = 0, y_max = 0;  ///< bounding box of its tissue bins
    double mol_x_min = 0, mol_x_max = 0, mol_y_min = 0, mol_y_max = 0;  ///< of its occupied bins
    int dense_pieces = 0;                ///< significant pieces at the dense threshold inside it
    int nearest = 0;                     ///< nearest other component (0: none)
    double nearest_distance = -1;        ///< centre distance of the closest tissue bins
    double label_x = 0, label_y = 0;     ///< where its id is drawn
};

struct ComponentDetection {
    ComponentParams params;
    DensityGrid grid;
    ComponentMap map;
    std::vector<ComponentInfo> components;
    std::vector<std::uint8_t> tissue;    ///< per bin: 1 tissue of a component, 2 debris, 0 background
    double reference_count = 0;          ///< bin count of the median molecule
    double tissue_threshold = 0;         ///< bins with at least this many molecules are tissue
    double dense_threshold = 0;          ///< the higher threshold of the stability check
    int n_debris = 0;                    ///< tissue pieces attached as debris
    std::int64_t debris_molecules = 0;
    std::int64_t background_molecules = 0;  ///< molecules in non-tissue bins
    MaskCut mask;                        ///< the tissue-mask cut (applied or not)
    int demoted_pieces = 0;              ///< significant pieces without dense tissue
    std::int64_t demoted_molecules = 0;  ///< molecules of those pieces
    /// Pairs of components closer than 2 x gap: (a, b, distance), a < b.
    struct ClosePair { int a = 0, b = 0; double distance = 0; };
    std::vector<ClosePair> close_pairs;

    std::int64_t n_molecules() const { return grid.n_molecules(); }
};

/// Detect the components of a density grid.
ComponentDetection detect_components(const DensityGrid& grid, const ComponentParams& params);

/// The same, with the grid-only tissue mask: `grid` holds all molecules (the
/// size rule and every molecule count), `fine` the 2 µm cells the mask is
/// fitted on and applied to. With `fine == nullptr` or `!params.mask` the
/// result equals detect_components(grid, params) exactly.
ComponentDetection detect_components(const DensityGrid& grid, const FineGrid* fine,
                                     const ComponentParams& params);

/// Density grid of a point set (tests and in-memory data).
DensityGrid density_grid_from_points(const std::vector<double>& x, const std::vector<double>& y,
                                     const ComponentParams& params);

/// One streaming pass over the input (a `MoleculeTable` pass): the density grid of the
/// molecules `load_molecules` keeps (row filters, gene exclusion patterns and
/// --min-molecules-per-gene) and, in the same pass, the dataset summary that
/// `summarize_dataset` gives.
/// With `fine` non-null, the same pass also fills the mask's fine grid. With
/// `density16` non-null it fills a second grid of 16 µm bins (the chunk plan's
/// mass grid); both grids get exactly the rows `load_molecules` keeps.
DensityGrid scan_density_grid(const std::string& path, const MoleculeInputOptions& opts,
                              const ComponentParams& params, DatasetSummary* summary = nullptr,
                              FineGrid* fine = nullptr, DensityGrid* density16 = nullptr);

/// Detection parameters from the user options.
ComponentParams component_params(const ComponentOptions& opts);

/// Predicted peak memory of each component run alone, and of the whole
/// dataset (bytes), for the table and components.json.
struct ComponentPeaks {
    std::vector<double> per_component;
    double whole = 0;
};

/// Log/stdout lines: one line for a single component, otherwise a table.
std::vector<std::string> format_component_table(const ComponentDetection& det,
                                                const ComponentPeaks& peaks);
/// A diagnostic line; `warning` lines go to the log as warnings.
struct ComponentMessage {
    bool warning = false;
    std::string text;
};

/// Diagnostics after the table: borderline pairs and a largest component above
/// the available memory (`available_bytes` < 0: unknown) as warnings; a
/// summary of the attached debris and background molecules when there are
/// several components (a warning when they are at least 1 % of the molecules);
/// coarse bins.
std::vector<ComponentMessage> component_messages(const ComponentDetection& det,
                                                 const ComponentPeaks& peaks, double available_bytes);

/// components.json: the table, the parameters and the map.
std::string components_json(const ComponentDetection& det, const ComponentPeaks& peaks,
                            const ChunkPlan* chunks = nullptr);
/// Options of component_schematic.
struct ComponentSchematicOptions {
    /// Molecule counts on the map's grid: occupied bins are shaded by density
    /// (without it, every bin is drawn in a light tint of its component).
    const DensityGrid* density = nullptr;
    /// Per bin, 0 for bins below the tissue density, drawn grey (with `density`).
    const std::vector<std::uint8_t>* tissue = nullptr;
    /// Where each component's id is drawn (coordinates); empty: the bin of the
    /// component nearest to the centroid of its bins.
    std::vector<std::pair<double, double>> label_positions;
    /// Chunk labels of the same grid: draws the chunk borders and ids.
    const ChunkMap* chunks = nullptr;
    int min_size = 1000;  ///< pixels of the longer side (upscaled up to 8 px per bin)
    int max_size = 2000;  ///< larger grids are averaged down to this
};

/// Schematic of the component locations: every bin of the map in the colour
/// of its component (debris and background in the colour of the component
/// they joined), the id of each component and a scale bar; y grows downwards,
/// as in the HTML reports. Reusable by the reports (png_data_uri).
Image8 component_schematic(const ComponentMap& map, const ComponentSchematicOptions& opts = {});

/// Default label positions of component_schematic.
std::vector<std::pair<double, double>> component_label_positions(const ComponentMap& map);

/// components.png: the schematic with the molecule density, molecules below
/// the tissue density in grey and the ids on the tissue.
std::vector<std::uint8_t> components_png(const ComponentDetection& det,
                                         const ChunkMap* chunks = nullptr);

} // namespace baysor
