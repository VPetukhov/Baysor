#pragma once

#include <cstdint>
#include <string>

#include "baysor/utils/options.h"

namespace baysor {

/// Request for `--crop auto[:N]`.
struct AutoCropRequest {
    /// Target number of molecules inside the window (N in `--crop auto:N`).
    std::int64_t target_molecules = 150000;
    /// Number of most frequent genes used for the gene-composition check; the
    /// remaining genes are pooled into one "other" channel.
    int composition_genes = 32;
    /// Upper bound on the number of histogram bins (memory guard).
    std::int64_t max_bins = 1 << 17;
    /// Near-dense alternative windows compared before one is chosen.
    int max_alternatives = 8;
};

/// Chosen window of `--crop auto`, or the whole dataset when it already fits
/// the target.
struct AutoCropResult {
    bool cropped = false;        ///< false: the dataset is not larger than the target
    bool is_3d = false;
    double x_min = 0, x_max = 0;
    double y_min = 0, y_max = 0;
    double z_min = 0, z_max = 0;
    std::int64_t n_molecules = 0;   ///< molecules inside the reported window
    std::int64_t n_total = 0;       ///< molecules in the whole filtered dataset
    std::int64_t target_molecules = 0;  ///< requested target (N)
    double gene_correlation = 1.0;  ///< Pearson correlation of gene frequencies vs the whole dataset
    double occupancy = 1.0;         ///< fraction of window grid bins with at least one molecule
    double window_area = 0;         ///< µm^2 in 2D, µm^3 in 3D (coordinate units)
    int candidates = 0;             ///< windows that were compared
};

/// Pick a deterministic representative window of about `target_molecules`
/// molecules: dense, inside tissue, and with a gene composition close to the
/// whole dataset. Coordinates are in the input units. The row filters in
/// `opts` (--min-qv, coordinate bounds) define the frame the window is chosen
/// from; `opts` is not modified.
///
/// Two streaming passes over the coordinate and gene columns: the first gets
/// the bounding box, the molecule count and the gene frequencies of the whole
/// dataset, the second fills a fixed histogram grid with per-bin counts and
/// per-bin counts of the most frequent genes. Window placement is a fixed
/// grid search with a damped side-length refit, ties broken by the raster
/// order of the grid, so the result is reproducible and independent of the
/// thread count.
AutoCropResult select_auto_crop(const std::string& path, const MoleculeInputOptions& opts,
                                const AutoCropRequest& request);

/// "auto crop: x [2875, 3275], y [5275, 5675] -> 149,872 molecules (target 150,000), gene-composition r = 0.97"
std::string format_auto_crop(const AutoCropResult& crop);
/// Reproduce the window with explicit bounds:
/// "--x-min 2875 --x-max 3275 --y-min 5275 --y-max 5675".
std::string auto_crop_bounds_args(const AutoCropResult& crop);

/// Parse the `--crop` value: "auto" or "auto:N". Throws for anything else.
/// `default_target` is used by "auto".
AutoCropRequest parse_crop_spec(const std::string& spec, std::int64_t default_target = 150000);

} // namespace baysor
