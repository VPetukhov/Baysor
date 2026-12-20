#include "baysor/data_loading/platform.h"

#include "baysor/data_loading/data.h"
#include "baysor/data_loading/atera.h"
#include "baysor/utils/docs_links.h"
#include "baysor/utils/jpeg2000.h"
#include "baysor/utils/strings.h"
#include "baysor/processing/utils/stats.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <tiffio.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace baysor {

namespace {

// Control and blank probes per platform (see the Platforms page for sources).
// Xenium: negative-control probes/codewords, unused (blank/unassigned/
// deprecated) codewords, intergenic genomic-control probes and the antisense
// controls of the first panels.
constexpr const char* kXeniumControls =
    "NegControl*,BLANK_*,antisense_*,UnassignedCodeword*,DeprecatedCodeword*,Intergenic_Region*";
// CosMx: negative probes (NegPrb* in the first exports, Negative* in AtoMx),
// system controls and false codes.
constexpr const char* kCosmxControls = "NegPrb*,Negative*,SystemControl*,FalseCode*";
// MERSCOPE: blank barcodes.
constexpr const char* kMerscopeControls = "Blank-*";

// Xenium Onboard Analysis: Q-Score >= 20 marks the high-quality transcripts
// used for the cell-feature matrix.
constexpr double kXeniumMinQv = 20.0;
// CosMx pixel sizes: AtoMx exports (0.12028 um/px) and the first flat files
// of the CosMx SMI instrument, e.g. the NSCLC release (0.18 um/px).
constexpr double kCosmxAtomxPixelUm = 0.12028;
constexpr double kCosmxLegacyPixelUm = 0.18;

std::string platform_docs() { return docs_url("platforms"); }

[[noreturn]] void fail(Platform platform, const std::string& message) {
    throw std::runtime_error(platform_flag(platform) + ": " + message + " See " + platform_docs());
}

bool is_file(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec);
}

bool is_dir(const fs::path& p) {
    std::error_code ec;
    return fs::is_directory(p, ec);
}

/// A path's directory ("." when it has none).
fs::path dir_of(const fs::path& path) {
    return path.parent_path().empty() ? fs::path(".") : path.parent_path();
}

/// Bundle paths resolved from the user argument.
struct BundlePaths {
    fs::path dir;
    fs::path transcripts;
};

/// A directory is searched with `find_in_dir` (per platform: table names,
/// sub-bundles), a transcript or manifest file is used with its own directory,
/// anything else does not exist.
template <class Finder>
BundlePaths resolve_bundle(Platform platform, const fs::path& path, Finder&& find_in_dir) {
    if (is_dir(path)) return find_in_dir(path);
    if (is_file(path)) return {dir_of(path), path};
    fail(platform, "'" + path.string() + "' does not exist.");
}

/// String at a nested key path (string_field(j, {"images", "path"})), or ""
/// when a step is missing, not an object, or not a string.
std::string string_field(const nlohmann::json& j, std::initializer_list<const char*> keys) {
    const nlohmann::json* cur = &j;
    for (const char* key : keys) {
        if (!cur->is_object() || !cur->contains(key)) return "";
        cur = &cur->at(key);
    }
    return cur->is_string() ? cur->get<std::string>() : "";
}

/// Files of `dir` (not recursive) whose lower-cased name matches `re`, sorted.
std::vector<fs::path> files_matching(const fs::path& dir, const std::regex& re) {
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (std::regex_match(to_lower(entry.path().filename().string()), re)) out.push_back(entry.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string names_of(const std::vector<fs::path>& paths) {
    std::string s;
    for (const auto& p : paths) s += (s.empty() ? "" : ", ") + p.filename().string();
    return s;
}

const TableColumn* find_column(const std::vector<TableColumn>& columns, const std::string& name) {
    for (const auto& c : columns) {
        if (c.name == name) return &c;
    }
    return nullptr;
}

void require_columns(Platform platform, const std::string& path, const std::vector<TableColumn>& columns,
                     const std::vector<std::string>& names) {
    for (const auto& name : names) {
        if (find_column(columns, name)) continue;
        std::string available;
        for (const auto& c : columns) available += (available.empty() ? "" : ", ") + c.name;
        fail(platform, "'" + path + "' has no column '" + name + "' (columns: " + available + ").");
    }
}

std::vector<TableColumn> peek_columns(Platform platform, const fs::path& path) {
    try {
        return peek_table_columns(path.string());
    } catch (const std::exception& e) {
        fail(platform, "cannot read the header of '" + path.string() + "': " + e.what());
    }
}

/// "2.0.0" from "xenium-2.0.0.10" / "Xenium-1.0.1"; empty when there is none.
std::string version_number(const std::string& sw_version) {
    std::smatch m;
    static const std::regex re(R"((\d+)\.(\d+)(?:\.(\d+))?)");
    if (!std::regex_search(sw_version, m, re)) return "";
    std::string v = m[1].str() + "." + m[2].str();
    if (m[3].matched) v += "." + m[3].str();
    return v;
}

std::string shell_word(const std::string& s) {
    if (!s.empty() && s.find_first_not_of(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-./:=,%+@") ==
            std::string::npos) {
        return s;
    }
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
}

/// Whether libtiff can decode the image; otherwise `why` says why not.
/// Xenium Onboard Analysis 2.0+ writes JPEG 2000 tiles (compression 34712),
/// which builds of libtiff without OpenJPEG cannot read.
bool tiff_decodable(const fs::path& path, std::string& why) {
    TIFFSetWarningHandler(nullptr);
    TIFFErrorHandler old_error = TIFFSetErrorHandler(nullptr);
    TIFF* tif = TIFFOpen(path.string().c_str(), "rm");
    TIFFSetErrorHandler(old_error);
    if (!tif) {
        why = "cannot open it as a TIFF";
        return false;
    }
    uint16_t compression = COMPRESSION_NONE;
    TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &compression);
    const bool tiled = TIFFIsTiled(tif);
    TIFFClose(tif);
    if (is_jpeg2000_compression(compression) && tiled) return true;
    if (TIFFIsCODECConfigured(compression)) return true;
    why = "its compression (TIFF scheme " + std::to_string(compression) +
          (compression == 34712 ? ", JPEG 2000" : "") + ") is not supported by this build";
    return false;
}

/// Explicit unit-bearing columns beat legacy index names. A fractional value
/// in the first decoded batch is also evidence of a converted table: vendor
/// plane indices are integers (even when stored as float). Integer-only crops
/// are ambiguous; the log states the assumption and `[molecules]
/// z_coordinate_scale = 1` overrides it. Do not assume x/y in microns implies
/// z is too.
void set_z_units(PlatformPreset& p, const std::vector<TableColumn>& columns,
                 const std::string& index_column, double step) {
    for (const auto& name : {index_column + "_um", std::string("z_um")}) {
        if (find_column(columns, name)) {
            p.z_col = name;
            p.z_coordinate_note = name + " already in micrometres (unit-bearing column)";
            return;
        }
    }
    if (!find_column(columns, index_column)) return;
    p.z_col = index_column;
    if (column_sample_has_fraction(p.transcripts_path, index_column)) {
        p.z_coordinate_note = "already in micrometres (fractional z in the first batch)";
    } else {
        p.z_coordinate_scale = step;
        p.z_coordinate_note = "plane index x " + format_number(step, 10) +
            " um (vendor spacing; override with [molecules] z_coordinate_scale, "
            "use 1 for already-micron z)";
    }
}

// ---------------------------------------------------------------------------
// Xenium
// ---------------------------------------------------------------------------

fs::path xenium_transcripts_in(const fs::path& dir) {
    for (const char* name : {"transcripts.parquet", "transcripts.csv.gz", "transcripts.csv"}) {
        if (is_file(dir / name)) return dir / name;
    }
    return {};
}

PlatformPreset detect_xenium(const fs::path& path) {
    const Platform platform = Platform::Xenium;
    PlatformPreset p;
    p.platform = platform;

    BundlePaths bundle;
    if (is_file(path) && is_xenium_manifest(path.string())) {
        // A manifest passed directly locates the transcript table beside it.
        bundle = {dir_of(path), xenium_transcripts_beside(path.string())};
    } else {
        bundle = resolve_bundle(platform, path, [&](const fs::path& root) {
            fs::path dir = root;
            // Downloads of the first releases keep the bundle in an `outs/` folder.
            if (!is_file(dir / "experiment.xenium") && xenium_transcripts_in(dir).empty() &&
                is_dir(dir / "outs")) {
                dir = dir / "outs";
            }
            const auto table = xenium_transcripts_in(dir);
            if (table.empty()) {
                fail(platform, "no transcripts.parquet, transcripts.csv.gz or transcripts.csv in '" +
                                   dir.string() +
                                   "'. Pass the Xenium output directory (with experiment.xenium).");
            }
            return BundlePaths{dir, table};
        });
    }
    p.bundle_dir = bundle.dir.string();
    p.transcripts_path = bundle.transcripts.string();

    // experiment.xenium: software version, pixel size and image paths.
    std::string sw_version, ranger_version;
    double pixel_size = 0.0;
    std::string focus_image;
    const fs::path manifest = bundle.dir / "experiment.xenium";
    if (is_file(manifest)) {
        try {
            std::ifstream in(manifest);
            auto j = nlohmann::json::parse(in);
            sw_version = string_field(j, {"analysis_sw_version"});
            ranger_version = string_field(j, {"xenium_ranger", "version"});
            focus_image = string_field(j, {"images", "morphology_focus_filepath"});
            if (j.contains("pixel_size") && j["pixel_size"].is_number()) {
                pixel_size = j["pixel_size"].get<double>();
            }
        } catch (const std::exception& e) {
            fail(platform, "cannot parse '" + manifest.string() + "': " + e.what());
        }
    }

    const auto columns = peek_columns(platform, bundle.transcripts);
    require_columns(platform, p.transcripts_path, columns, {"x_location", "y_location", "feature_name"});
    p.x_col = "x_location";
    p.y_col = "y_location";
    if (find_column(columns, "z_location")) p.z_col = "z_location";
    p.gene_col = "feature_name";
    if (find_column(columns, "qv")) p.min_qv = kXeniumMinQv;
    p.exclude_genes = kXeniumControls;

    // The vendor cells: integer ids with -1 for unassigned transcripts in
    // Xenium Onboard Analysis 1.x, string ids with "UNASSIGNED" from 2.0 on.
    std::string schema_era;
    if (const auto* cell = find_column(columns, "cell_id")) {
        p.prior_column = "cell_id";
        if (cell->kind == ColumnKind::Integer || cell->kind == ColumnKind::Float) {
            p.unassigned_label = "-1";
            schema_era = "1.x";
        } else {
            p.unassigned_label = "UNASSIGNED";
            schema_era = "2.0+";
        }
    }

    if (!ranger_version.empty()) {
        p.description = "Xenium Ranger " + version_number(ranger_version) + " bundle (" + ranger_version +
                        (sw_version.empty() ? "" : ", onboard analysis " + sw_version) + ")";
    } else if (!sw_version.empty()) {
        p.description = "Xenium Onboard Analysis " + version_number(sw_version) + " bundle (" + sw_version + ")";
    } else {
        p.description = "Xenium transcript table" +
                        std::string(is_file(manifest) ? "" : " (no experiment.xenium; version from the columns: " +
                                                                 (schema_era.empty() ? std::string("unknown") : schema_era) + ")");
    }

    // DAPI focus image (channel 0 from 2.0 on), registered by the pixel size.
    if (pixel_size > 0.0) {
        std::vector<fs::path> candidates;
        if (!focus_image.empty()) candidates.push_back(bundle.dir / focus_image);
        candidates.push_back(bundle.dir / "morphology_focus" / "ch0000_dapi.ome.tif");
        candidates.push_back(bundle.dir / "morphology_focus" / "morphology_focus_0000.ome.tif");
        candidates.push_back(bundle.dir / "morphology_focus.ome.tif");
        for (const auto& c : candidates) {
            if (!is_file(c)) continue;
            std::string why;
            if (tiff_decodable(c, why)) {
                p.has_image = true;
                p.image = {"dapi", c.string(), pixel_size, 0.0, 0.0};
            } else {
                p.image_hint = "The DAPI image " + c.string() + " is not attached: " + why +
                               ". Convert it to an uncompressed or LZW TIFF and add --image dapi=FILE "
                               "--image-pixel-size " + format_number(pixel_size, 10);
            }
            break;
        }
    }
    return p;
}

// ---------------------------------------------------------------------------
// Atera: native micron coordinates, not pixels or z-plane indices.
// ---------------------------------------------------------------------------

PlatformPreset detect_atera(const fs::path& path) {
    PlatformPreset p;
    p.platform = Platform::Atera;
    if (!is_dir(path) && !is_file(path)) fail(p.platform, "'" + path.string() + "' does not exist.");
    fs::path dir = is_dir(path) ? path : dir_of(path);
    if (is_dir(path) && !is_file(dir / "experiment.spatial") && is_dir(dir / "outs")) dir /= "outs";
    const auto manifest = !is_dir(path) && path.extension() == ".spatial" ? path : dir / "experiment.spatial";
    fs::path transcripts = dir / "transcripts.zarr.zip";
    std::string version;
    if (is_file(manifest)) {
        try {
            std::ifstream in(manifest);
            const auto j = nlohmann::json::parse(in);
            version = string_field(j, {"analysis_sw_version"});
            const std::string zarr = string_field(j, {"explorer_files", "transcripts_zarr_filepath"});
            if (!zarr.empty()) transcripts = dir / zarr;
        } catch (const std::exception& e) {
            fail(p.platform, "cannot parse '" + manifest.string() + "': " + e.what());
        }
    }
    if (!is_dir(path) && path.extension() != ".spatial") transcripts = path;
    if (!is_file(transcripts) || !is_atera_transcripts(transcripts.string()))
        fail(p.platform, "expected a bundle directory, experiment.spatial, or transcripts.zarr.zip: '" + path.string() + "'");
    // Validate the schema and feature count before setting any defaults.
    AteraReader reader(transcripts.string());
    {
        const auto& names = reader.genes();
        const auto& is_gene = reader.is_gene();
        std::string excluded;
        for (std::size_t g = 0; g < names.size(); ++g) {
            if (!is_gene[g]) excluded += (excluded.empty() ? "" : ",") + names[g];
        }
        spdlog::info("Atera: {} rows; transcript IDs {}; gene_category excludes {} features: {}",
                     reader.n_rows(),
                     reader.stored_ids() ? "stored (all tiles)"
                                         : "generated in grid_keys order (all rows)",
                     names.size() - static_cast<std::size_t>(
                         std::count(is_gene.begin(), is_gene.end(), true)),
                     excluded);
    }
    p.bundle_dir = dir.string(); p.transcripts_path = transcripts.string();
    p.description = "10x Atera bundle" + (version.empty() ? std::string(" (no experiment.spatial)") : " (" + version + ")");
    p.x_col = "x_location"; p.y_col = "y_location"; p.z_col = "z_location"; p.gene_col = "feature_name";
    p.qv_col = "quality_score"; // no unproven default threshold; --min-qv remains available
    p.coordinate_note = "micrometres (native location; no pixel_size/z_step_size scaling)";
    p.prior_column = "cell_id"; p.unassigned_label = "UNASSIGNED";
    return p;
}

// ---------------------------------------------------------------------------
// MERSCOPE
// ---------------------------------------------------------------------------

std::vector<fs::path> merscope_transcripts_in(const fs::path& dir) {
    static const std::regex re(R"(.*detected_transcripts.*\.(csv|csv\.gz|parquet))");
    return files_matching(dir, re);
}

/// micron_to_mosaic_pixel_transform.csv: a 3x3 affine matrix, whitespace
/// separated, mapping micrometres to mosaic pixels.
bool read_merscope_transform(const fs::path& path, double& scale, double& tx, double& ty) {
    std::ifstream in(path);
    std::vector<double> v;
    std::string tok;
    while (in >> tok) {
        try {
            v.push_back(std::stod(tok));
        } catch (const std::exception&) {
            return false;
        }
    }
    if (v.size() != 9) return false;
    // Only a uniform scale plus translation maps onto --image-pixel-size/--image-origin.
    if (v[1] != 0.0 || v[3] != 0.0 || !(v[0] > 0.0) || std::abs(v[0] - v[4]) > 1e-9 * v[0]) return false;
    scale = v[0];
    tx = v[2];
    ty = v[5];
    return true;
}

PlatformPreset detect_merscope(const fs::path& path) {
    const Platform platform = Platform::Merscope;
    PlatformPreset p;
    p.platform = platform;

    const auto bundle = resolve_bundle(platform, path, [&](const fs::path& root) {
        fs::path dir = root;
        auto found = merscope_transcripts_in(dir);
        if (found.empty()) {
            // An experiment directory with region_* subdirectories.
            std::vector<fs::path> regions;
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator(dir, ec)) {
                if (entry.is_directory(ec) && !merscope_transcripts_in(entry.path()).empty()) {
                    regions.push_back(entry.path());
                }
            }
            std::sort(regions.begin(), regions.end());
            if (regions.size() == 1) {
                dir = regions.front();
                found = merscope_transcripts_in(dir);
            } else if (regions.size() > 1) {
                fail(platform, "'" + path.string() + "' has several regions (" + names_of(regions) +
                                   "); pass one region directory.");
            }
        }
        if (found.empty()) {
            fail(platform, "no detected_transcripts.csv in '" + path.string() +
                               "'. Pass the MERSCOPE region directory.");
        }
        if (found.size() > 1) {
            fail(platform, "several transcript tables in '" + dir.string() + "' (" + names_of(found) +
                               "); pass the file itself.");
        }
        return BundlePaths{dir, found.front()};
    });
    p.bundle_dir = bundle.dir.string();
    p.transcripts_path = bundle.transcripts.string();

    const auto columns = peek_columns(platform, bundle.transcripts);
    require_columns(platform, p.transcripts_path, columns, {"global_x", "global_y", "gene"});
    p.x_col = "global_x";
    p.y_col = "global_y";
    // Vizgen VPT local-dataset vignette: seven planes, 1.5 um apart.
    set_z_units(p, columns, "global_z", 1.5);
    p.gene_col = "gene";
    p.exclude_genes = kMerscopeControls;
    if (find_column(columns, "cell_id")) {
        p.prior_column = "cell_id";
        p.unassigned_label = "-1";
        p.description = "MERSCOPE region (" + bundle.transcripts.filename().string() + " with cell_id)";
    } else {
        p.description = "MERSCOPE region (" + bundle.transcripts.filename().string() +
                        " without cell_id: no vendor cells to use as the prior)";
    }

    // The mosaic DAPI planes are whole-slide images of several GB: they are
    // not attached by default; the log names the flags that attach one.
    const fs::path images = bundle.dir / "images";
    double scale = 0.0, tx = 0.0, ty = 0.0;
    if (is_dir(images) && read_merscope_transform(images / "micron_to_mosaic_pixel_transform.csv", scale, tx, ty)) {
        static const std::regex re(R"(mosaic_dapi_z(\d+)\.tiff?)");
        auto planes = files_matching(images, re);
        if (!planes.empty()) {
            // The middle z plane (z3 of the usual seven).
            fs::path plane = planes[planes.size() / 2];
            for (const auto& candidate : planes) {
                if (to_lower(candidate.filename().string()) == "mosaic_dapi_z3.tif") plane = candidate;
            }
            const double pixel_um = 1.0 / scale;
            p.image_hint = "The DAPI mosaic is not attached (a whole-slide image of several GB); to show it "
                           "in the reports add --image dapi=" + shell_word(plane.string()) +
                           " --image-pixel-size " + format_number(pixel_um, 10) + " --image-origin " +
                           format_number(-tx * pixel_um, 10) + "," + format_number(-ty * pixel_um, 10);
        }
    }
    return p;
}

// ---------------------------------------------------------------------------
// CosMx
// ---------------------------------------------------------------------------

/// Pixel size from an AtoMx fov_positions_file, which lists every FOV corner
/// both in pixels and in millimetres; 0 when the file has no such pairs.
double cosmx_pixel_size_from_fovs(const fs::path& fov_file) {
    std::vector<TableColumn> columns;
    try {
        columns = peek_table_columns(fov_file.string());
    } catch (const std::exception&) {
        return 0.0;
    }
    // Both axes the file names in pixels and in millimetres, in one pass.
    std::vector<std::string> names;
    for (const char* axis : {"x", "y"}) {
        const std::string px_col = std::string(axis) + "_global_px";
        const std::string mm_col = std::string(axis) + "_global_mm";
        if (!find_column(columns, px_col) || !find_column(columns, mm_col)) return 0.0;
        names.insert(names.end(), {px_col, mm_col});
    }
    const auto arrays = read_table_columns(fov_file.string(), names);
    std::vector<double> ratios;
    for (std::size_t a = 0; a < names.size(); a += 2) {
        const auto px = column_numbers(arrays[a], names[a]);
        const auto mm = column_numbers(arrays[a + 1], names[a + 1]);
        for (std::size_t i = 0; i < px.size() && i < mm.size(); ++i) {
            if (std::isfinite(px[i]) && std::isfinite(mm[i]) && std::abs(px[i]) >= 1000.0) {
                ratios.push_back(mm[i] * 1000.0 / px[i]);
            }
        }
    }
    if (ratios.empty()) return 0.0;
    // Rounded to the precision NanoString documents (0.12028 um).
    return std::round(upper_median(std::move(ratios)) * 1e5) / 1e5;
}

PlatformPreset detect_cosmx(const fs::path& path) {
    const Platform platform = Platform::Cosmx;
    PlatformPreset p;
    p.platform = platform;
    static const std::regex tx_re(R"(.*tx_file.*\.(csv|csv\.gz|parquet))");

    const auto bundle = resolve_bundle(platform, path, [&](const fs::path& dir) {
        const auto found = files_matching(dir, tx_re);
        if (found.empty()) {
            fail(platform, "no *_tx_file.csv(.gz) in '" + dir.string() +
                               "'. Pass the CosMx flat-file directory or the transcript file.");
        }
        if (found.size() > 1) {
            fail(platform, "several transcript files in '" + dir.string() + "' (" + names_of(found) +
                               "); pass the file itself.");
        }
        return BundlePaths{dir, found.front()};
    });
    p.bundle_dir = bundle.dir.string();
    p.transcripts_path = bundle.transcripts.string();

    const auto columns = peek_columns(platform, bundle.transcripts);
    require_columns(platform, p.transcripts_path, columns, {"target"});
    p.gene_col = "target";
    // CosMx SMI imaging: 0.8 um between z slices (see Platforms sources).
    set_z_units(p, columns, "z", 0.8);
    p.exclude_genes = kCosmxControls;

    const bool atomx = find_column(columns, "cell") != nullptr;
    std::string export_name = atomx ? "AtoMx flat-file export" : "flat-file export (pre-AtoMx)";
    if (find_column(columns, "x_global_px") && find_column(columns, "y_global_px")) {
        p.x_col = "x_global_px";
        p.y_col = "y_global_px";
        // The matching fov_positions_file: same prefix, else the only one.
        fs::path fov_file;
        const std::string name = bundle.transcripts.filename().string();
        const auto pos = name.find("tx_file");
        if (pos != std::string::npos) {
            for (const char* ext : {".csv", ".csv.gz"}) {
                const fs::path cand = bundle.dir / (name.substr(0, pos) + "fov_positions_file" + ext);
                if (is_file(cand)) { fov_file = cand; break; }
            }
        }
        if (fov_file.empty()) {
            static const std::regex fov_re(R"(.*fov_positions_file.*\.(csv|csv\.gz))");
            auto fovs = files_matching(bundle.dir, fov_re);
            if (fovs.size() == 1) fov_file = fovs.front();
        }
        const double fitted = fov_file.empty() ? 0.0 : cosmx_pixel_size_from_fovs(fov_file);
        if (fitted > 0.0) {
            p.coordinate_scale = fitted;
            p.coordinate_note = "pixels x " + format_number(fitted, 10) + " um (from " +
                                fov_file.filename().string() + ")";
        } else if (atomx) {
            p.coordinate_scale = kCosmxAtomxPixelUm;
            p.coordinate_note = "pixels x " + format_number(kCosmxAtomxPixelUm, 10) + " um (AtoMx pixel size)";
        } else {
            p.coordinate_scale = kCosmxLegacyPixelUm;
            p.coordinate_note = "pixels x " + format_number(kCosmxLegacyPixelUm, 10) +
                                " um (pixel size of the pre-AtoMx CosMx SMI exports)";
        }
    } else if (find_column(columns, "x_global_mm") && find_column(columns, "y_global_mm")) {
        p.x_col = "x_global_mm";
        p.y_col = "y_global_mm";
        p.coordinate_scale = 1000.0;
        p.coordinate_note = "millimetres x 1000";
    } else if (find_column(columns, "x") && find_column(columns, "y")) {
        // Stitched micron tables, e.g. Proseg's stitch-cosmx.jl output.
        p.x_col = "x";
        p.y_col = "y";
        p.coordinate_note = "micrometres";
        export_name = "transcript table in micrometres";
    } else {
        fail(platform, "'" + p.transcripts_path +
                           "' has no x_global_px/y_global_px, x_global_mm/y_global_mm or x/y columns.");
    }
    p.description = "CosMx " + export_name;

    // Cell ids are numbered within each FOV; 0 marks unassigned transcripts.
    if (find_column(columns, "cell_ID")) {
        p.prior_column = "cell_ID";
        p.unassigned_label = "0";
        if (find_column(columns, "fov")) p.prior_fov_column = "fov";
    }
    return p;
}

}  // namespace

bool is_xenium_manifest(const std::string& path) {
    return ends_with(to_lower(path), ".xenium");
}

std::string xenium_transcripts_beside(const std::string& manifest) {
    const fs::path table = xenium_transcripts_in(dir_of(manifest));
    if (table.empty()) {
        throw std::runtime_error("Could not locate transcripts.parquet, transcripts.csv.gz or "
                                 "transcripts.csv next to Xenium manifest '" + manifest + "'");
    }
    return table.string();
}

namespace {

/// The CLI flag and the display name of every platform, by `Platform`.
struct PlatformText { const char* flag; const char* name; };
constexpr PlatformText kPlatformText[] = {
    {"--xenium", "Xenium"},
    {"--merscope", "MERSCOPE"},
    {"--cosmx", "CosMx"},
    {"--atera", "Atera"},
};

const PlatformText& platform_text(Platform platform) {
    return kPlatformText[static_cast<std::size_t>(platform)];
}

}  // namespace

std::string platform_flag(Platform platform) {
    return platform_text(platform).flag;
}

std::string platform_name(Platform platform) {
    return platform_text(platform).name;
}

PlatformPreset detect_platform_bundle(Platform platform, const std::string& path) {
    if (path.empty()) fail(platform, "expects a bundle directory or transcript file.");
    switch (platform) {
        case Platform::Xenium: return detect_xenium(path);
        case Platform::Merscope: return detect_merscope(path);
        case Platform::Cosmx: return detect_cosmx(path);
        case Platform::Atera: return detect_atera(path);
    }
    fail(platform, "unknown platform");  // GCOVR_EXCL_LINE: unreachable
}

void apply_platform_preset(const PlatformPreset& preset, RunOptions& opts) {
    auto& m = opts.molecules;
    m.x_col = preset.x_col;
    m.y_col = preset.y_col;
    if (!preset.z_col.empty()) m.z_col = preset.z_col;
    m.gene_col = preset.gene_col;
    m.qv_col = preset.qv_col;
    m.min_qv = preset.min_qv;
    m.coordinate_scale = preset.coordinate_scale;
    m.z_coordinate_scale = preset.z_coordinate_scale;
    m.exclude_genes = preset.exclude_genes;
    m.min_molecules_per_gene = preset.min_molecules_per_gene;
    m.min_molecules_per_cell = preset.min_molecules_per_cell;
    opts.segmentation.prior_segmentation_confidence = preset.prior_segmentation_confidence;
    if (!preset.prior_column.empty()) {
        opts.prior.type = PriorInputType::Column;
        opts.prior.column_name = preset.prior_column;
        opts.prior.path.clear();
        opts.prior.unassigned_label = preset.unassigned_label;
        opts.prior.fov_column = preset.prior_fov_column;
    }
}

std::string platform_summary(const PlatformPreset& preset, bool with_prior) {
    std::ostringstream s;
    s << "Detected " << preset.description << "; using "
      << fs::path(preset.transcripts_path).filename().string();
    s << "; columns x=" << preset.x_col << " y=" << preset.y_col;
    if (!preset.z_col.empty()) s << " z=" << preset.z_col;
    s << " gene=" << preset.gene_col;
    if (!preset.coordinate_note.empty()) s << "; coordinates: " << preset.coordinate_note;
    if (!preset.z_coordinate_note.empty()) s << "; z: " << preset.z_coordinate_note;
    s << "; filters: ";
    if (preset.min_qv >= 0.0) s << preset.qv_col << " >= " << format_number(preset.min_qv, 10) << ", ";
    if (preset.platform == Platform::Atera) s << "exclude gene_category is_gene=false; no default quality cutoff";
    else s << "exclude " << preset.exclude_genes;
    if (!with_prior) {
        // preview / segfree do not use a prior
    } else if (!preset.prior_column.empty()) {
        s << "; prior :" << preset.prior_column << " (unassigned '" << preset.unassigned_label << "'";
        if (!preset.prior_fov_column.empty()) s << ", ids per " << preset.prior_fov_column;
        s << ", confidence " << format_number(preset.prior_segmentation_confidence, 10) << ")";
    } else {
        s << "; no vendor cell assignment (set -s/--scale or pass a prior)";
    }
    return s.str();
}

std::string platform_explicit_args(const PlatformPreset& preset, bool with_prior, bool with_image) {
    if (preset.platform == Platform::Atera)
        return "none: native Atera zarr input and gene_category filtering require --atera (no CSV-column equivalent)";
    std::vector<std::string> a;
    a.push_back(shell_word(preset.transcripts_path));
    if (with_prior && !preset.prior_column.empty()) a.push_back(":" + preset.prior_column);
    a.insert(a.end(), {"-x", preset.x_col, "-y", preset.y_col});
    if (!preset.z_col.empty()) a.insert(a.end(), {"-z", preset.z_col});
    a.insert(a.end(), {"-g", preset.gene_col});
    if (preset.min_qv >= 0.0) {
        a.insert(a.end(), {"--qv-column", preset.qv_col, "--min-qv", format_number(preset.min_qv, 10)});
    }
    a.insert(a.end(), {"--exclude-genes", shell_word(preset.exclude_genes),
                       "--min-molecules-per-gene", std::to_string(preset.min_molecules_per_gene),
                       "-m", std::to_string(preset.min_molecules_per_cell)});
    if (with_prior) {
        a.insert(a.end(), {"--prior-segmentation-confidence",
                           format_number(preset.prior_segmentation_confidence, 10)});
        if (!preset.prior_column.empty()) {
            // "=": a value such as -1 must not read as an option.
            a.push_back("--unassigned-prior-label=" + shell_word(preset.unassigned_label));
            if (!preset.prior_fov_column.empty()) {
                a.insert(a.end(), {"--prior-fov-column", preset.prior_fov_column});
            }
        }
    }
    if (with_image && preset.has_image) {
        a.insert(a.end(), {"--image", shell_word(preset.image.name + "=" + preset.image.path),
                           "--image-pixel-size", format_number(preset.image.pixel_size, 10)});
    }
    std::string out;
    for (const auto& w : a) out += (out.empty() ? "" : " ") + w;
    // The coordinate scales have no CLI flags: they are config keys only.
    std::string scales;
    if (preset.coordinate_scale != 1.0) {
        scales = "coordinate_scale = " + format_number(preset.coordinate_scale, 10);
    }
    if (preset.z_coordinate_scale != 1.0) {
        if (!scales.empty()) scales += ", ";
        scales += "z_coordinate_scale = " + format_number(preset.z_coordinate_scale, 10);
    }
    if (!scales.empty()) out += ". Scales are config keys, not CLI flags: [molecules] " + scales;
    return out;
}

}  // namespace baysor
