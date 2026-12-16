#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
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

/// A prior loaded from a TIFF label mask.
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

/// Load prior segmentation from a TIFF label mask (the only image format read):
/// molecules map to pixels by coordinate rounding, and segments with fewer
/// than min_molecules_per_segment molecules are dropped.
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

// ============================================================================
// Reusable label queries of image and boundary priors (for streaming passes)
// ============================================================================

/// The bounding box of a piece's loaded molecules, for a boundary prior's
/// polygon filter.
struct PriorBounds {
    bool valid = false;
    double min_x = 0, max_x = 0, min_y = 0, max_y = 0;
};

/// The molecule-bounded window of a TIFF label mask, in image pixels.
struct PriorImageWindow {
    bool valid = false;
    std::uint32_t full_width = 0;
    std::uint32_t full_height = 0;
    std::uint32_t row0 = 0, row1 = 0, col0 = 0, col1 = 0;

    std::uint32_t width() const {
        return (valid && row1 >= row0 && col1 >= col0) ? (col1 - col0 + 1) : 0;
    }
    std::uint32_t height() const {
        return (valid && row1 >= row0 && col1 >= col0) ? (row1 - row0 + 1) : 0;
    }
    bool empty() const { return width() == 0 || height() == 0; }
};

/// Read a TIFF label mask's metadata and return an empty window with its size.
PriorImageWindow image_prior_window(const std::string& path);

/// Include one molecule's pixel in the window (the loader's rounded, in-bounds rule).
void note_image_window_point(PriorImageWindow& window, double x, double y);

/// A TIFF label mask queried one molecule at a time in the monolith loader's
/// molecule order. A binary mask labels its connected components in the order
/// the first molecule of each component is seen (as `load_prior_from_image`).
class ImagePriorLabeler {
public:
    explicit ImagePriorLabeler(const std::string& path);
    ~ImagePriorLabeler();
    ImagePriorLabeler(ImagePriorLabeler&&) noexcept;
    ImagePriorLabeler& operator=(ImagePriorLabeler&&) noexcept;
    ImagePriorLabeler(const ImagePriorLabeler&) = delete;
    ImagePriorLabeler& operator=(const ImagePriorLabeler&) = delete;

    std::uint32_t full_width() const;
    std::uint32_t full_height() const;
    /// Load the mask window and prepare its labels. A window without valid
    /// pixels labels every molecule 0.
    void prepare(const PriorImageWindow& window);
    /// The label of one molecule (0 outside the window or the mask).
    int label(double x, double y);
    /// The pixel area of a label (binary components: the assigned label;
    /// multi-label masks: the raw pixel value).
    std::size_t area(int label) const;
    /// Every (label, pixel area) pair the window holds.
    std::vector<std::pair<int, std::size_t>> label_areas() const;
    bool multi_label() const;
    bool empty() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// A boundary table queried one molecule at a time: the same owning polygon
/// (smallest bounding box) as `assign_molecules_to_boundaries`, with the
/// loader's label numbering.
class BoundaryPriorLabeler {
public:
    explicit BoundaryPriorLabeler(const std::string& path, const PriorBounds* bounds = nullptr);
    ~BoundaryPriorLabeler();
    BoundaryPriorLabeler(BoundaryPriorLabeler&&) noexcept;
    BoundaryPriorLabeler& operator=(BoundaryPriorLabeler&&) noexcept;
    BoundaryPriorLabeler(const BoundaryPriorLabeler&) = delete;
    BoundaryPriorLabeler& operator=(const BoundaryPriorLabeler&) = delete;

    int label(double x, double y) const;
    std::size_t polygon_count() const;
    std::size_t kept_polygon_count() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Filter segments with too few molecules. Zeros out labels for small segments.
void filter_segmentation_labels(std::vector<int>& labels, int min_molecules_per_segment);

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
