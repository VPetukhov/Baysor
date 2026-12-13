#pragma once

#include <string>
#include <vector>
#include <Eigen/Sparse>
#include "baysor/data_loading/data.h"

namespace baysor {

/// Parse a positional prior argument: ":column", a table or image path, or
/// empty for no prior.
PriorInputOptions parse_prior_input_spec(const std::string& prior_seg_arg);
/// Apply a positional prior segmentation argument while preserving prior
/// interpretation options loaded from config or CLI flags.
void apply_prior_input_spec(PriorInputOptions& opts, const std::string& prior_seg_arg);

/// True when a raw prior value means "no assignment": the configured
/// unassigned label, an empty value (null / empty cell), or the common
/// missing-data spellings of pandas and the Xenium output (UNASSIGNED, NaN,
/// NA, null, none; case-insensitive).
bool is_unassigned_prior_value(const std::string& value, const std::string& unassigned_label);

/// Parse prior segmentation from a column in the molecule file.
/// The column values are strings or ints; unassigned_label marks unassigned molecules.
/// Returns 1-based integer labels (0 = unassigned).
/// Filters segments with fewer than min_molecules_per_segment molecules.
std::vector<int> encode_prior_labels(
    const std::vector<std::string>& raw_values,
    const std::string& unassigned_label = "0",
    int min_molecules_per_segment = 0
);

/// Load prior segmentation from a TIFF label mask (the only image format read).
/// Returns (segment_per_molecule, optional_label_matrix).
/// Maps molecules to pixels via coordinate rounding.
/// Filters segments with fewer than min_molecules_per_segment molecules.
struct ImageSegResult {
    std::vector<int> segment_per_molecule;
    /// Pixel area (foreground pixel count) for each connected component,
    /// indexed by label-1 (index 0 -> label 1).
    /// Components filtered out by min_molecules_per_segment are zeroed.
    /// Empty for multi-label masks (not needed there).
    std::vector<size_t> component_pixel_areas;
};

/// Estimate scale from pixel areas of connected components (image-based prior).
/// Uses sqrt(area / π) as the radius of each nucleus.
/// Returns (median_radius, mad_radius).
std::pair<double, double> estimate_scale_from_image_areas(
    const std::vector<size_t>& component_pixel_areas
);

ImageSegResult load_prior_from_image(
    const std::string& image_path,
    const std::vector<double>& mol_x,
    const std::vector<double>& mol_y,
    int min_molecules_per_segment = 0
);

/// Top-level: load prior segmentation into MoleculeData.
/// Handles column, image/mask, and boundary priors.
/// Returns (scale, scale_std) if estimated from the prior, or (-1, -1) if not.
std::pair<double, double> load_prior_segmentation(
    MoleculeData& data,
    const PriorInputOptions& prior_opts,
    int min_molecules_per_cell = 3
);

/// Filter segments with too few molecules. Zeros out labels for small segments.
void filter_segmentation_labels(std::vector<int>& labels, int min_molecules_per_segment);

/// Median and the normalised (× 1.4826) median absolute deviation of `values`
/// (sorted in place).
std::pair<double, double> median_and_mad(std::vector<double> values);

/// Scale and its standard deviation from segment centroids (`dims` x n, one
/// column per cell): the median of half the distance to the nearest other
/// centre, and that median's normalised MAD. Throws below three centres.
std::pair<double, double> scale_from_centres(const Eigen::MatrixXd& centres);

/// Estimate scale from inter-center distances of prior segments, computed
/// from the molecule coordinates of `data` and its `assignment` labels.
/// Returns (median_radius, mad_radius).
std::pair<double, double> estimate_scale_from_assignment(
    const MoleculeData& data,
    const std::vector<int>& assignment,
    int min_molecules_per_cell
);

} // namespace baysor
