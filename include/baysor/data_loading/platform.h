#pragma once

#include <string>
#include <vector>

#include "baysor/utils/options.h"

namespace baysor {

/// Vendor output bundles that `--xenium`, `--atera`, `--merscope` and `--cosmx` load
/// with one flag (docs: platforms.md).
enum class Platform {
    Xenium,
    Merscope,
    Cosmx,
    Atera
};

/// "--xenium", "--atera", "--merscope", "--cosmx".
std::string platform_flag(Platform platform);

/// A stain image of the bundle for the HTML reports.
struct PlatformImage {
    std::string name;
    std::string path;
    double pixel_size = 0.0;  ///< micrometres per pixel
    double origin_x = 0.0;    ///< molecule coordinates of pixel (0, 0), micrometres
    double origin_y = 0.0;
};

/// What a platform flag detected in a bundle and the settings it applies.
/// `explicit_args` lists the equivalent flags, or explains native-only input.
struct PlatformPreset {
    Platform platform = Platform::Xenium;
    std::string bundle_dir;
    std::string transcripts_path;
    /// The detected software / export version, e.g.
    /// "Xenium Onboard Analysis 2.0.0 bundle (xenium-2.0.0.10)".
    std::string description;

    // [molecules]
    std::string x_col;
    std::string y_col;
    std::string z_col;
    std::string gene_col;
    std::string qv_col = "qv";
    double min_qv = -1.0;            ///< < 0: no quality filter
    double coordinate_scale = 1.0;   ///< micrometres per coordinate unit (x, y)
    double z_coordinate_scale = 1.0;
    std::string z_coordinate_note;
    std::string coordinate_note;     ///< how coordinate_scale was chosen, for the log
    std::string exclude_genes;       ///< control / blank probes
    int min_molecules_per_gene = 10;
    /// -m of the preset: `-m auto` (the run estimates it from the data).
    int min_molecules_per_cell = kMinMoleculesAuto;
    double prior_segmentation_confidence = 0.5;

    // Vendor segmentation as a `:column` prior; empty column: none in the bundle.
    std::string prior_column;
    std::string unassigned_label;
    std::string prior_fov_column;    ///< cell ids unique only within a field of view

    /// DAPI image attached to the reports (run -p, preview), when cheap.
    bool has_image = false;
    PlatformImage image;
    /// When the bundle has an image that is not attached: why, and the flags
    /// that attach it (logged with reports).
    std::string image_hint;
};

/// A Xenium manifest (`experiment.xenium`).
bool is_xenium_manifest(const std::string& path);

/// The transcript table of the bundle of a Xenium manifest: `transcripts.parquet`,
/// `transcripts.csv.gz` or `transcripts.csv` beside it. Throws, naming the
/// manifest, when there is none. Used for a manifest passed as the input and by
/// the `--xenium` detection, so both find the same files.
std::string xenium_transcripts_beside(const std::string& manifest);

/// Inspect `path` (the bundle directory or its transcript table) and choose
/// the transcript file, columns, units, filters and prior for its version.
/// Reads only the manifest, file headers and small side files.
/// Throws std::runtime_error with a user-facing message.
PlatformPreset detect_platform_bundle(Platform platform, const std::string& path);

/// Write the preset into `opts` (molecule columns, filters, -m auto, prior
/// confidence and the vendor prior). Explicit config keys and flags are
/// applied on top of the result.
void apply_platform_preset(const PlatformPreset& preset, RunOptions& opts);

/// One log line: what was detected and what is applied (the prior only
/// `with_prior`: `run`).
std::string platform_summary(const PlatformPreset& preset, bool with_prior = true);

/// The explicit command-line arguments that reproduce the preset:
/// "<transcripts> [:prior] -x ... -g ... --exclude-genes '...'".
std::string platform_explicit_args(const PlatformPreset& preset, bool with_prior, bool with_image);

}  // namespace baysor
