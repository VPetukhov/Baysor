#include "baysor/utils/options.h"

#include "baysor/data_loading/chunks.h"

#include <limits>
#include "baysor/utils/general.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/docs_links.h"

#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <vector>
#include <spdlog/spdlog.h>

namespace baysor {

ClusterMethod parse_cluster_method(const std::string& method_raw) {
    std::string method = strip(method_raw);
    std::transform(method.begin(), method.end(), method.begin(), ::tolower);
    if (method.empty() || method == "mrf" || method == "ica_mrf" || method == "ica-mrf" || method == "ica") {
        return ClusterMethod::Mrf;
    }
    if (method == "none") {
        return ClusterMethod::None;
    }
    if (method == "louvain") {
        return ClusterMethod::Louvain;
    }
    if (method == "leiden") {
        return ClusterMethod::Leiden;
    }
    throw std::runtime_error(
        "cluster_method must be one of 'mrf', 'louvain', 'leiden', or 'none' "
        "(legacy alias 'ica_mrf' is also accepted)"
    );
}

void parse_iters_spec(const std::string& spec_raw, SegmentationOptions& seg) {
    std::string spec = spec_raw;
    std::transform(spec.begin(), spec.end(), spec.begin(), ::tolower);
    auto parse_count = [&](const std::string& s) {
        size_t pos = 0;
        long v = 0;
        try {
            v = std::stol(s, &pos);
        } catch (const std::exception&) {
            pos = 0;
        }
        if (s.empty() || pos != s.size() || v < 1 || v > INT_MAX) {
            throw std::invalid_argument("invalid --iters value '" + spec_raw +
                                        "': expected a positive number of iterations, 'auto' or 'auto:N'");
        }
        return static_cast<int>(v);
    };
    if (spec == "auto") {
        seg.iters_auto = true;
        seg.iters = SegmentationOptions{}.iters;
    } else if (spec.rfind("auto:", 0) == 0) {
        seg.iters_auto = true;
        seg.iters = parse_count(spec.substr(5));
    } else {
        seg.iters_auto = false;
        seg.iters = parse_count(spec);
    }
}

std::string iters_spec_string(const SegmentationOptions& seg) {
    if (!seg.iters_auto) return std::to_string(seg.iters);
    if (seg.iters == SegmentationOptions{}.iters) return "auto";
    return "auto:" + std::to_string(seg.iters);
}

std::string cluster_method_to_string(ClusterMethod method) {
    switch (method) {
        case ClusterMethod::None: return "none";
        case ClusterMethod::Mrf: return "mrf";
        case ClusterMethod::Louvain: return "louvain";
        case ClusterMethod::Leiden: return "leiden";
    }
    return "mrf"; // GCOVR_EXCL_LINE: unreachable
}

int default_cluster_count(ClusterMethod method) {
    switch (method) {
        case ClusterMethod::Louvain:
        case ClusterMethod::Leiden:
            return 10;
        case ClusterMethod::None:
            return 0;
        case ClusterMethod::Mrf:
        default:
            return 4;
    }
}

double parse_scale_std(const std::string& scale_std_raw, double scale) {
    std::string s = strip(scale_std_raw);
    if (s.empty()) return 0.25 * scale;

    if (s.back() == '%') {
        double pct = std::stod(s.substr(0, s.size() - 1));
        return pct * scale / 100.0;
    }
    return std::stod(s);
}

std::int64_t parse_memory_size(const std::string& text_raw, const std::string& option) {
    const std::string text = strip(text_raw);
    if (text.empty()) {
        throw std::invalid_argument(option + ": expected a memory size such as 6G, got an empty value");
    }
    std::size_t pos = 0;
    double value = 0;
    try {
        value = std::stod(text, &pos);
    } catch (const std::exception&) {
        pos = 0;
    }
    if (pos == 0 || !std::isfinite(value) || value <= 0) {
        throw std::invalid_argument(option + ": expected a positive memory size such as 6G, got '" +
                                    text_raw + "'");
    }
    std::string suffix = text.substr(pos);
    std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    // A plain number is GiB; the suffixes are binary (KiB, MiB, ...).
    double unit = 1024.0 * 1024.0 * 1024.0;
    if (!suffix.empty()) {
        std::string letter = suffix;
        if (letter.size() >= 2 && letter.compare(letter.size() - 2, 2, "ib") == 0) {
            letter.resize(letter.size() - 2);
        } else if (letter.size() >= 2 && letter.back() == 'b') {
            letter.pop_back();
        }
        if (letter.empty() || letter == "b") unit = 1.0;
        else if (letter == "k" || letter == "ki") unit = 1024.0;
        else if (letter == "m" || letter == "mi") unit = 1024.0 * 1024.0;
        else if (letter == "g" || letter == "gi") unit = 1024.0 * 1024.0 * 1024.0;
        else if (letter == "t" || letter == "ti") unit = 1024.0 * 1024.0 * 1024.0 * 1024.0;
        else {
            throw std::invalid_argument(
                option + ": unknown memory size suffix '" + suffix + "' (use B, K, M, G or T)");
        }
    }
    const double bytes = value * unit;
    if (bytes > static_cast<double>(std::numeric_limits<std::int64_t>::max())) {
        throw std::invalid_argument(option + ": the memory size '" + text_raw + "' is too large");
    }
    return static_cast<std::int64_t>(std::llround(bytes));
}

std::int64_t chunk_core_cap_from_options(const ChunkOptions& opts) {
    if (opts.molecules > 0) return opts.molecules;
    return chunk_core_cap(static_cast<double>(opts.memory_limit));
}

/// The config dump's spelling of a memory size: "6G", "6.5G", "512M".
std::string format_memory_size(std::int64_t bytes) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    if (bytes >= static_cast<std::int64_t>(kGiB) && bytes % static_cast<std::int64_t>(kGiB) == 0) {
        return std::to_string(bytes / static_cast<std::int64_t>(kGiB)) + "G";
    }
    std::ostringstream out;
    out.precision(3);
    out << std::fixed << (static_cast<double>(bytes) / kGiB) << "G";
    std::string text = out.str();
    const auto dot = text.find('.');
    if (dot != std::string::npos) {
        while (!text.empty() && text.back() == '0') text.pop_back();
        if (!text.empty() && text.back() == '.') text.pop_back();
    }
    return text;
}

int default_param_value(const std::string& param, int min_molecules_per_cell,
                        std::int64_t n_molecules, int n_genes) {
    if (min_molecules_per_cell <= 0) {
        throw std::runtime_error("Either '" + param + "' or 'min_molecules_per_cell' must be provided");
    }
    min_molecules_per_cell = imax(min_molecules_per_cell, 3);

    if (param == "min_molecules_per_segment") {
        // Use integer division (floor) to match Julia's round-half-to-even behaviour:
        // round(10/4) = round(2.5) → 2 in Julia (banker's rounding), 3 in C++ std::round.
        return imax(min_molecules_per_cell / 4, 2);
    }
    if (param == "confidence_nn_id") {
        return imax(min_molecules_per_cell / 2 + 1, 5);
    }
    if (param == "composition_neighborhood") {
        if (n_genes <= 0) return imax(min_molecules_per_cell, 3);
        const int gene_driven = imin(n_genes / 10, kNcvMaxAutoNeighbors);
        return imax(imax(gene_driven, min_molecules_per_cell), 3);
    }
    if (param == "n_gene_pcs") {
        if (n_genes <= 0) throw std::runtime_error("Either 'n_gene_pcs' or 'n_genes' must be provided");
        return imin(imax(n_genes / 3, 30), imin(100, n_genes));
    }
    if (param == "n_cells_init") {
        if (n_molecules <= 0) throw std::runtime_error("Either 'n_cells_init' or 'n_molecules' must be provided");
        // 64-bit product; the option itself is 32-bit (a run cannot hold more
        // than 2^31 cell components in memory).
        const std::int64_t cells = (n_molecules / min_molecules_per_cell) * 2;
        return static_cast<int>(std::min<std::int64_t>(
            cells, std::numeric_limits<int>::max()));
    }
    throw std::runtime_error("Unknown parameter: " + param);
}

void fill_and_check_molecule_input_options(MoleculeInputOptions& opts) {
    if (!std::isfinite(opts.coordinate_scale) || opts.coordinate_scale <= 0.0 ||
        !std::isfinite(opts.z_coordinate_scale) || opts.z_coordinate_scale <= 0.0) {
        throw std::runtime_error("coordinate_scale and z_coordinate_scale must be finite and positive");
    }
    if (opts.min_molecules_per_cell <= 0) {
        throw std::runtime_error(
            "'min_molecules_per_cell' must be positive. Set it with -m / "
            "--min-molecules-per-cell on the command line or the config key "
            "'min_molecules_per_cell' under [molecules] (alias [data]).");
    }
    if (opts.confidence_nn_id == 0) {
        opts.confidence_nn_id = default_param_value("confidence_nn_id",
                                                     opts.min_molecules_per_cell);
    }
}

void fill_and_check_prior_input_options(PriorInputOptions& opts, int min_molecules_per_cell) {
    if (opts.type == PriorInputType::Column && opts.column_name.empty()) {
        throw std::runtime_error("Prior column input requires a non-empty column_name");
    }
    if ((opts.type == PriorInputType::Image || opts.type == PriorInputType::Boundary) &&
        opts.path.empty()) {
        throw std::runtime_error("Prior image/boundary input requires a non-empty path");
    }
    if (opts.type != PriorInputType::None && opts.min_molecules_per_segment == 0) {
        opts.min_molecules_per_segment = default_param_value(
            "min_molecules_per_segment", min_molecules_per_cell);
    }
}

void fill_and_check_plotting_options(PlottingOptions& opts, int min_molecules_per_cell,
                                     int n_genes) {
    if (opts.gene_composition_neighborhood <= 0) {
        opts.gene_composition_neighborhood = default_param_value(
            "composition_neighborhood", min_molecules_per_cell, -1, n_genes
        );
    }
    if (opts.ncv_method != "ri" && opts.ncv_method != "dense" && opts.ncv_method != "sparse") {
        throw std::runtime_error("ncv_method must be one of 'ri', 'dense', or 'sparse'");
    }
    if (opts.max_z_slices < 1) {
        throw std::runtime_error("max_z_slices must be at least 1");
    }
}

// ============================================================================
// Minimal TOML parser — handles the flat [section] key = value format Baysor uses.
// No dependency on toml++; the config format is simple enough.
// ============================================================================

namespace {

struct TomlValue {
    std::string raw; // unquoted string
};

using TomlSection = std::unordered_map<std::string, TomlValue>;
using TomlDoc = std::unordered_map<std::string, TomlSection>;

TomlDoc parse_toml_simple(const std::string& path) {
    TomlDoc doc;
    std::ifstream f(path);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open config file: " + path);
    }

    std::string current_section;
    std::string line;
    while (std::getline(f, line)) {
        // Strip comment
        auto comment_pos = line.find('#');
        if (comment_pos != std::string::npos) line = line.substr(0, comment_pos);
        line = strip(line);
        if (line.empty()) continue;

        // Section header
        if (line.front() == '[' && line.back() == ']') {
            current_section = strip(line.substr(1, line.size() - 2));
            // Normalize to lowercase
            std::transform(current_section.begin(), current_section.end(),
                           current_section.begin(), ::tolower);
            continue;
        }

        // Key = value
        auto eq_pos = line.find('=');
        if (eq_pos == std::string::npos) continue;

        std::string key = strip(line.substr(0, eq_pos));
        std::string val = strip(line.substr(eq_pos + 1));

        // Remove quotes from string values
        if (val.size() >= 2 &&
            ((val.front() == '"' && val.back() == '"') ||
             (val.front() == '\'' && val.back() == '\''))) {
            val = val.substr(1, val.size() - 2);
        }

        doc[current_section][key] = {val};
    }
    return doc;
}

std::string toml_get(const TomlSection& sec, const std::string& key, const std::string& def) {
    auto it = sec.find(key);
    return it != sec.end() ? it->second.raw : def;
}

// Remove TOML digit separators (`1_000` -> `1000`). Other underscores are
// kept, so such values fail to parse as in TOML.jl.
std::string strip_digit_separators(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '_' && i > 0 && i + 1 < s.size() &&
            std::isdigit(static_cast<unsigned char>(s[i - 1])) &&
            std::isdigit(static_cast<unsigned char>(s[i + 1]))) {
            continue;
        }
        out.push_back(s[i]);
    }
    return out;
}

// Like Julia (TOML.jl, Configurations.jl), reject malformed or wrong-typed
// values instead of silently keeping the default.
[[noreturn]] void throw_invalid_value(const std::string& raw, const std::string& key,
                                      const std::string& expected) {
    throw std::runtime_error(
        "Invalid value '" + raw + "' for config key '" + key + "': expected " + expected);
}

// The whole value as a number, or nullopt if it does not parse.
std::optional<double> parse_number(const std::string& raw) {
    const std::string s = strip_digit_separators(raw);
    try {
        size_t pos = 0;
        const double value = std::stod(s, &pos);
        if (pos == s.size()) return value;
    } catch (const std::exception&) {}
    return std::nullopt;
}

int toml_get_int(const TomlSection& sec, const std::string& key, int def) {
    auto it = sec.find(key);
    if (it == sec.end()) return def;
    // Integral floats (`50.0`, `1e2`) are accepted, as Configurations.jl
    // converts them with `Base.convert(Int, ...)`.
    const auto value = parse_number(it->second.raw);
    if (!value || *value != std::trunc(*value) || *value < INT_MIN || *value > INT_MAX) {
        throw_invalid_value(it->second.raw, key, "an integer");
    }
    return static_cast<int>(*value);
}

std::int64_t toml_get_int64(const TomlSection& sec, const std::string& key,
                            std::int64_t def) {
    auto it = sec.find(key);
    if (it == sec.end()) return def;
    const auto value = parse_number(it->second.raw);
    if (!value || *value != std::trunc(*value) ||
        std::abs(*value) > 9.0e18) {
        throw_invalid_value(it->second.raw, key, "an integer");
    }
    return static_cast<std::int64_t>(*value);
}

double toml_get_double(const TomlSection& sec, const std::string& key, double def) {
    auto it = sec.find(key);
    if (it == sec.end()) return def;
    const auto value = parse_number(it->second.raw);
    if (!value) throw_invalid_value(it->second.raw, key, "a number");
    return *value;
}

bool toml_get_bool(const TomlSection& sec, const std::string& key, bool def) {
    auto it = sec.find(key);
    if (it == sec.end()) return def;
    std::string v = it->second.raw;
    std::transform(v.begin(), v.end(), v.begin(), ::tolower);
    if (v == "true" || v == "1") return true;
    if (v == "false" || v == "0") return false;
    throw_invalid_value(it->second.raw, key, "a boolean (true or false)");
}

// ============================================================================
// Strict config: known sections/keys and did-you-mean suggestions
// ============================================================================

/// Every section and key the parser understands. `[data]` is an alias of
/// `[molecules]`; `[plotting.images]` keys are user-chosen image names and are
/// not checked. Used to warn (or, with --strict-config, fail) on keys that a
/// migrated or misspelled config silently drops.
const std::unordered_map<std::string, std::unordered_set<std::string>>& known_config_schema() {
    static const std::unordered_map<std::string, std::unordered_set<std::string>> schema = {
        {"", {"threads"}},
        {"molecules", {
            "x", "y", "z", "gene", "qv", "force_2d",
            "min_molecules_per_gene", "exclude_genes", "min_molecules_per_cell",
            "confidence_nn_id", "min_qv", "ignore_input_errors",
            "x_min", "x_max", "y_min", "y_max", "z_min", "z_max",
            "min_molecules_per_segment", "coordinate_scale", "z_coordinate_scale",
        }},
        {"data", {}},  // filled from [molecules] below
        {"segmentation", {
            "scale", "scale_std", "cluster_method", "n_clusters",
            "cluster_resolution", "cluster_graph_k", "cluster_n_dims",
            "cluster_basis_sample_size", "prior_segmentation_confidence",
            "iters", "n_cells_init", "expected_counts",
            "global_params", "save_global_params",
            "nuclei_genes", "cyto_genes",
            "estimate_scale_from_centers", "unassigned_prior_label",
        }},
        {"prior", {
            "type", "path", "column_name", "unassigned_label", "fov_column",
            "min_molecules_per_segment", "estimate_scale_from_prior",
        }},
        {"plotting", {
            "gene_composition_neigborhood", "gene_composition_neighborhood",
            "min_pixels_per_cell", "max_plot_size", "max_z_slices", "ncv_method",
            "image_pixel_size", "image_origin_x", "image_origin_y",
        }},
        {"plotting.images", {}},
        {"qc", {
            "prior_dominant_frac", "prior_split_share", "unstable_confidence",
            "prior_merge_frac", "admixed_cluster_frac", "admixed_min_molecules",
            "separator",
        }},
        {"components", {"detect", "gap", "mask"}},
        {"chunks", {"enabled", "memory_limit", "molecules", "target", "exact_balance",
                    "scratch", "keep_scratch", "halo", "planner", "shared_parameters",
                    "run_monolith", "force_single"}},
    };
    return schema;
}

/// Levenshtein edit distance, used for the did-you-mean suggestions.
std::size_t edit_distance(const std::string& a, const std::string& b) {
    std::vector<std::size_t> prev(b.size() + 1), cur(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) prev[j] = j;
    for (std::size_t i = 1; i <= a.size(); ++i) {
        cur[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const std::size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        prev.swap(cur);
    }
    return prev[b.size()];
}

/// Closest candidate to `name`, or empty when nothing is close enough.
std::string closest_name(const std::string& name,
                         const std::unordered_set<std::string>& candidates) {
    std::string best;
    std::size_t best_dist = std::numeric_limits<std::size_t>::max();
    for (const auto& cand : candidates) {
        const std::size_t d = edit_distance(name, cand);
        if (d < best_dist) { best_dist = d; best = cand; }
    }
    // Allow roughly a third of the length in edits, at least 2.
    const std::size_t limit = std::max<std::size_t>(2, name.size() / 3 + 1);
    return best_dist <= limit ? best : std::string();
}

/// Warn about (or reject, with strict) unknown sections and keys. A dashed key
/// (`min-molecules-per-cell`) is normalised before matching, so Julia-era
/// configs get a usable suggestion.
void check_config_schema(const TomlDoc& doc, bool strict) {
    const auto& schema = known_config_schema();
    std::unordered_set<std::string> section_names;
    for (const auto& [section, keys] : schema) {
        (void)keys;
        section_names.insert(section);
    }

    std::vector<std::string> problems;
    for (const auto& [section, keys] : doc) {
        auto sec_it = schema.find(section);
        if (sec_it == schema.end()) {
            std::string msg = "Unknown config section [" + section + "]";
            const std::string suggestion = closest_name(section, section_names);
            if (!suggestion.empty()) msg += "; did you mean [" + suggestion + "]?";
            problems.push_back(std::move(msg));
            continue;  // do not check keys against an unknown section
        }
        if (section == "plotting.images") continue;  // free-form image names
        // [data] is an alias of [molecules] and accepts the same keys.
        const std::unordered_set<std::string>& known_keys =
            (section == "data") ? schema.at("molecules") : sec_it->second;

        for (const auto& [key, value] : keys) {
            (void)value;
            if (known_keys.count(key)) continue;
            std::string normalized = key;
            std::replace(normalized.begin(), normalized.end(), '-', '_');
            std::string suggestion;
            if (known_keys.count(normalized)) {
                suggestion = normalized;
            } else {
                suggestion = closest_name(normalized, known_keys);
            }
            std::string msg = "Unknown config key '" + key + "' in [" + section + "]";
            if (section == "segmentation" && key == "tol") {
                msg += "; this key was removed: delete it and use iters = \"auto\" (the default), "
                       "or iters = 500 for the previous fixed default. See " + docs_url("migrating", "iteration-default");
            } else if (!suggestion.empty()) {
                msg += "; did you mean '" + suggestion + "'?";
            }
            problems.push_back(std::move(msg));
        }
    }

    if (problems.empty()) return;
    if (strict) {
        std::string msg = "--strict-config: ";
        for (std::size_t i = 0; i < problems.size(); ++i) {
            if (i) msg += " ";
            msg += problems[i] + ".";
        }
        throw std::runtime_error(msg);
    }
    for (const auto& p : problems) spdlog::warn("{}", p);
}

} // anonymous namespace

RunOptions load_config(const std::string& path, bool strict) {
    return load_config(path, strict, RunOptions{});
}

RunOptions load_config(const std::string& path, bool strict, const RunOptions& base) {
    RunOptions opts = base;

    if (path.empty()) return opts;

    auto doc = parse_toml_simple(path);
    check_config_schema(doc, strict);

    // Top-level keys (before any [section])
    if (doc.count("")) {
        opts.threads = toml_get_int(doc[""], "threads", opts.threads);
    }

    auto apply_molecule_section = [&](const TomlSection& sec) {
        opts.molecules.x_col = toml_get(sec, "x", opts.molecules.x_col);
        opts.molecules.y_col = toml_get(sec, "y", opts.molecules.y_col);
        opts.molecules.z_col = toml_get(sec, "z", opts.molecules.z_col);
        opts.molecules.gene_col = toml_get(sec, "gene", opts.molecules.gene_col);
        opts.molecules.qv_col = toml_get(sec, "qv", opts.molecules.qv_col);
        opts.molecules.force_2d = toml_get_bool(sec, "force_2d", opts.molecules.force_2d);
        opts.molecules.min_molecules_per_gene = toml_get_int(
            sec, "min_molecules_per_gene", opts.molecules.min_molecules_per_gene);
        opts.molecules.exclude_genes = toml_get(sec, "exclude_genes", opts.molecules.exclude_genes);
        opts.molecules.min_molecules_per_cell = toml_get_int(
            sec, "min_molecules_per_cell", opts.molecules.min_molecules_per_cell);
        opts.molecules.confidence_nn_id = toml_get_int(
            sec, "confidence_nn_id", opts.molecules.confidence_nn_id);
        opts.molecules.min_qv = toml_get_double(sec, "min_qv", opts.molecules.min_qv);
        opts.molecules.ignore_input_errors = toml_get_bool(
            sec, "ignore_input_errors", opts.molecules.ignore_input_errors);
        opts.molecules.x_min = toml_get_double(sec, "x_min", opts.molecules.x_min);
        opts.molecules.x_max = toml_get_double(sec, "x_max", opts.molecules.x_max);
        opts.molecules.y_min = toml_get_double(sec, "y_min", opts.molecules.y_min);
        opts.molecules.y_max = toml_get_double(sec, "y_max", opts.molecules.y_max);
        opts.molecules.z_min = toml_get_double(sec, "z_min", opts.molecules.z_min);
        opts.molecules.z_max = toml_get_double(sec, "z_max", opts.molecules.z_max);
        opts.molecules.coordinate_scale = toml_get_double(
            sec, "coordinate_scale", opts.molecules.coordinate_scale);
        opts.molecules.z_coordinate_scale = toml_get_double(
            sec, "z_coordinate_scale", opts.molecules.z_coordinate_scale);
        opts.prior.min_molecules_per_segment = toml_get_int(
            sec, "min_molecules_per_segment", opts.prior.min_molecules_per_segment);
    };

    // [molecules] (preferred), [data] (backward compatible)
    if (doc.count("molecules")) {
        apply_molecule_section(doc["molecules"]);
    }
    if (doc.count("data")) {
        apply_molecule_section(doc["data"]);
    }

    // [segmentation]
    if (doc.count("segmentation")) {
        auto& sec = doc["segmentation"];
        opts.segmentation.scale = toml_get_double(sec, "scale", opts.segmentation.scale);
        opts.segmentation.scale_std = toml_get(sec, "scale_std", opts.segmentation.scale_std);
        opts.segmentation.cluster_method =
            parse_cluster_method(toml_get(sec, "cluster_method",
                                         cluster_method_to_string(opts.segmentation.cluster_method)));
        opts.segmentation.n_clusters = toml_get_int(sec, "n_clusters", opts.segmentation.n_clusters);
        opts.segmentation.cluster_resolution = toml_get_double(
            sec, "cluster_resolution", opts.segmentation.cluster_resolution);
        opts.segmentation.cluster_graph_k = toml_get_int(
            sec, "cluster_graph_k", opts.segmentation.cluster_graph_k);
        opts.segmentation.cluster_n_dims = toml_get_int(
            sec, "cluster_n_dims", opts.segmentation.cluster_n_dims);
        opts.segmentation.cluster_basis_sample_size = toml_get_int(
            sec, "cluster_basis_sample_size", opts.segmentation.cluster_basis_sample_size);
        opts.segmentation.prior_segmentation_confidence = toml_get_double(
            sec, "prior_segmentation_confidence", opts.segmentation.prior_segmentation_confidence);
        // A number, or "auto" / "auto:N" (stop at a plateau, at most N iterations)
        if (auto it = sec.find("iters"); it != sec.end()) {
            std::string spec = it->second.raw;
            std::transform(spec.begin(), spec.end(), spec.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (spec.rfind("auto", 0) == 0) {
                try {
                    parse_iters_spec(spec, opts.segmentation);
                } catch (const std::invalid_argument&) {
                    throw_invalid_value(it->second.raw, "iters", "an integer, \"auto\" or \"auto:N\"");
                }
            } else {
                opts.segmentation.iters = toml_get_int(sec, "iters", opts.segmentation.iters);
                if (opts.segmentation.iters <= 0) {
                    throw_invalid_value(it->second.raw, "iters", "a positive integer, \"auto\" or \"auto:N\"");
                }
                opts.segmentation.iters_auto = false;
            }
        }
        opts.segmentation.n_cells_init = toml_get_int(sec, "n_cells_init", opts.segmentation.n_cells_init);
        opts.segmentation.expected_counts = toml_get_bool(
            sec, "expected_counts", opts.segmentation.expected_counts);
        opts.segmentation.global_params = toml_get(
            sec, "global_params", opts.segmentation.global_params);
        opts.segmentation.save_global_params = toml_get(
            sec, "save_global_params", opts.segmentation.save_global_params);
        opts.segmentation.nuclei_genes = toml_get(sec, "nuclei_genes", opts.segmentation.nuclei_genes);
        opts.segmentation.cyto_genes = toml_get(sec, "cyto_genes", opts.segmentation.cyto_genes);
        // Backward-compatible prior keys formerly stored under [segmentation]
        opts.prior.estimate_scale_from_prior = toml_get_bool(
            sec, "estimate_scale_from_centers", opts.prior.estimate_scale_from_prior);
        opts.prior.unassigned_label = toml_get(
            sec, "unassigned_prior_label", opts.prior.unassigned_label);
    }
    if (opts.segmentation.n_clusters <= 0) {
        opts.segmentation.n_clusters = default_cluster_count(opts.segmentation.cluster_method);
    }

    // [prior]
    if (doc.count("prior")) {
        auto& sec = doc["prior"];
        // Without a `type` key the prior of `base` (a platform preset) is kept;
        // from the defaults that is no prior, as before.
        if (sec.count("type")) {
            std::string type_raw = toml_get(sec, "type", "");
            std::string type = type_raw;
            std::transform(type.begin(), type.end(), type.begin(), ::tolower);
            if (type == "none" || type.empty()) opts.prior.type = PriorInputType::None;
            else if (type == "column") opts.prior.type = PriorInputType::Column;
            else if (type == "image") opts.prior.type = PriorInputType::Image;
            else if (type == "boundary") opts.prior.type = PriorInputType::Boundary;
            else throw_invalid_value(type_raw, "type", "one of 'none', 'column', 'image', 'boundary'");
        }
        opts.prior.path = toml_get(sec, "path", opts.prior.path);
        opts.prior.column_name = toml_get(sec, "column_name", opts.prior.column_name);
        opts.prior.unassigned_label = toml_get(
            sec, "unassigned_label", opts.prior.unassigned_label);
        opts.prior.fov_column = toml_get(sec, "fov_column", opts.prior.fov_column);
        opts.prior.min_molecules_per_segment = toml_get_int(
            sec, "min_molecules_per_segment", opts.prior.min_molecules_per_segment);
        opts.prior.estimate_scale_from_prior = toml_get_bool(
            sec, "estimate_scale_from_prior", opts.prior.estimate_scale_from_prior);
    }

    // [plotting]
    if (doc.count("plotting")) {
        auto& sec = doc["plotting"];
        opts.plotting.gene_composition_neighborhood = toml_get_int(
            sec, "gene_composition_neigborhood",  // note: Julia has the typo "neigborhood"
            opts.plotting.gene_composition_neighborhood);
        // Also accept the correct spelling
        opts.plotting.gene_composition_neighborhood = toml_get_int(
            sec, "gene_composition_neighborhood",
            opts.plotting.gene_composition_neighborhood);
        opts.plotting.min_pixels_per_cell = toml_get_int(sec, "min_pixels_per_cell",
                                                          opts.plotting.min_pixels_per_cell);
        opts.plotting.max_plot_size = toml_get_int(sec, "max_plot_size", opts.plotting.max_plot_size);
        opts.plotting.max_z_slices = toml_get_int(sec, "max_z_slices", opts.plotting.max_z_slices);
        opts.plotting.ncv_method = toml_get(sec, "ncv_method", opts.plotting.ncv_method);
        opts.plotting.image_pixel_size = toml_get_double(sec, "image_pixel_size", opts.plotting.image_pixel_size);
        opts.plotting.image_origin_x = toml_get_double(sec, "image_origin_x", opts.plotting.image_origin_x);
        opts.plotting.image_origin_y = toml_get_double(sec, "image_origin_y", opts.plotting.image_origin_y);
    }

    // [plotting.images]: one `name = "path"` per stain image, in name order
    // (the TOML reader does not keep the file order).
    if (doc.count("plotting.images")) {
        std::vector<std::pair<std::string, std::string>> images;
        for (const auto& [name, value] : doc["plotting.images"]) {
            if (strip(name).empty() || strip(value.raw).empty()) {
                throw_invalid_value(value.raw, name, "a non-empty image path");
            }
            images.emplace_back(strip(name), strip(value.raw));
        }
        std::sort(images.begin(), images.end());
        opts.plotting.images = std::move(images);
    }

    // [qc]
    if (doc.count("qc")) {
        auto& sec = doc["qc"];
        opts.qc.prior_dominant_frac = toml_get_double(
            sec, "prior_dominant_frac", opts.qc.prior_dominant_frac);
        opts.qc.prior_split_share = toml_get_double(
            sec, "prior_split_share", opts.qc.prior_split_share);
        opts.qc.unstable_confidence = toml_get_double(
            sec, "unstable_confidence", opts.qc.unstable_confidence);
        opts.qc.prior_merge_frac = toml_get_double(
            sec, "prior_merge_frac", opts.qc.prior_merge_frac);
        opts.qc.admixed_cluster_frac = toml_get_double(
            sec, "admixed_cluster_frac", opts.qc.admixed_cluster_frac);
        opts.qc.admixed_min_molecules = toml_get_int(
            sec, "admixed_min_molecules", opts.qc.admixed_min_molecules);
        opts.qc.separator = toml_get(sec, "separator", opts.qc.separator);
    }

    // [components]
    if (doc.count("components")) {
        auto& sec = doc["components"];
        opts.components.detect = toml_get_bool(sec, "detect", opts.components.detect);
        opts.components.gap = toml_get_double(sec, "gap", opts.components.gap);
        opts.components.mask = toml_get_bool(sec, "mask", opts.components.mask);
    }

    // [chunks]
    if (doc.count("chunks")) {
        auto& sec = doc["chunks"];
        opts.chunks.enabled = toml_get_bool(sec, "enabled", opts.chunks.enabled);
        const std::string memory_limit_raw = toml_get(sec, "memory_limit", "");
        if (!memory_limit_raw.empty()) {
            try {
                opts.chunks.memory_limit = parse_memory_size(memory_limit_raw, "memory_limit");
            } catch (const std::invalid_argument& e) {
                throw_invalid_value(memory_limit_raw, "memory_limit",
                                    "a memory size such as \"6G\" or \"512MiB\"");
            }
        }
        opts.chunks.molecules = toml_get_int64(sec, "molecules", opts.chunks.molecules);
        opts.chunks.target = toml_get_double(sec, "target", opts.chunks.target);
        opts.chunks.exact_balance = toml_get_bool(
            sec, "exact_balance", opts.chunks.exact_balance);
        opts.chunks.scratch = toml_get(sec, "scratch", opts.chunks.scratch);
        opts.chunks.keep_scratch = toml_get_bool(sec, "keep_scratch", opts.chunks.keep_scratch);
        opts.chunks.halo = toml_get_double(sec, "halo", opts.chunks.halo);
        opts.chunks.planner = toml_get(sec, "planner", opts.chunks.planner);
        opts.chunks.shared_parameters = toml_get_bool(
            sec, "shared_parameters", opts.chunks.shared_parameters);
        opts.chunks.run_monolith = toml_get_bool(sec, "run_monolith", opts.chunks.run_monolith);
        opts.chunks.force_single = toml_get_bool(sec, "force_single", opts.chunks.force_single);
    }

    return opts;
}

// ============================================================================
// save_params_toml — serialise RunOptions to a TOML dump (matches Julia format)
// ============================================================================

namespace {

/// Coordinate bounds are written with enough digits to reproduce the exact
/// double (an automatic crop records its window here; a resumed run reads it
/// back from the checkpoint): at least 10 significant digits, more when 10 do
/// not round-trip. Infinite bounds keep the plain `inf` / `-inf` text of
/// earlier versions.
std::string format_bound(double value) {
    if (!std::isfinite(value)) return value > 0 ? "inf" : "-inf";
    std::string text;
    for (int precision = 10; precision <= 17; ++precision) {
        std::ostringstream os;
        os.precision(precision);
        os << value;
        text = os.str();
        if (std::strtod(text.c_str(), nullptr) == value) break;
    }
    return text;
}

} // anonymous namespace

std::string params_toml_string(const RunOptions& opts, const std::string& cli_cmd) {
    std::ostringstream f;

    f << "# CLI params: `" << cli_cmd << "`\n";
    f << "threads = " << opts.threads << "\n";

    f << "[molecules]\n";
    f << "x = \"" << opts.molecules.x_col << "\"\n";
    f << "y = \"" << opts.molecules.y_col << "\"\n";
    f << "z = \"" << opts.molecules.z_col << "\"\n";
    f << "gene = \"" << opts.molecules.gene_col << "\"\n";
    f << "qv = \"" << opts.molecules.qv_col << "\"\n";
    f << "force_2d = " << (opts.molecules.force_2d ? "true" : "false") << "\n";
    f << "min_molecules_per_gene = " << opts.molecules.min_molecules_per_gene << "\n";
    f << "exclude_genes = \"" << opts.molecules.exclude_genes << "\"\n";
    f << "min_molecules_per_cell = " << opts.molecules.min_molecules_per_cell << "\n";
    f << "confidence_nn_id = " << opts.molecules.confidence_nn_id << "\n";
    f << "min_qv = " << opts.molecules.min_qv << "\n";
    f << "x_min = " << format_bound(opts.molecules.x_min) << "\n";
    f << "x_max = " << format_bound(opts.molecules.x_max) << "\n";
    f << "y_min = " << format_bound(opts.molecules.y_min) << "\n";
    f << "y_max = " << format_bound(opts.molecules.y_max) << "\n";
    f << "z_min = " << format_bound(opts.molecules.z_min) << "\n";
    f << "z_max = " << format_bound(opts.molecules.z_max) << "\n";
    // Written only when set so that valid, non-ignoring runs keep the
    // historical parameter dump byte-for-byte.
    if (opts.molecules.ignore_input_errors) {
        f << "ignore_input_errors = true\n";
    }
    // Written only when set (platform presets, CosMx pixel coordinates).
    if (opts.molecules.coordinate_scale != 1.0) {
        f << "coordinate_scale = " << format_bound(opts.molecules.coordinate_scale) << "\n";
    }
    if (opts.molecules.z_coordinate_scale != 1.0) {
        f << "z_coordinate_scale = " << format_bound(opts.molecules.z_coordinate_scale) << "\n";
    }
    f << "\n[prior]\n";
    const char* prior_type = "none";
    switch (opts.prior.type) {
        case PriorInputType::None: prior_type = "none"; break;
        case PriorInputType::Column: prior_type = "column"; break;
        case PriorInputType::Image: prior_type = "image"; break;
        case PriorInputType::Boundary: prior_type = "boundary"; break;
    }
    f << "type = \"" << prior_type << "\"\n";
    f << "path = \"" << opts.prior.path << "\"\n";
    f << "column_name = \"" << opts.prior.column_name << "\"\n";
    f << "unassigned_label = \"" << opts.prior.unassigned_label << "\"\n";
    if (!opts.prior.fov_column.empty()) {
        f << "fov_column = \"" << opts.prior.fov_column << "\"\n";
    }
    f << "min_molecules_per_segment = " << opts.prior.min_molecules_per_segment << "\n";
    f << "estimate_scale_from_prior = "
      << (opts.prior.estimate_scale_from_prior ? "true" : "false") << "\n";

    f << "\n[segmentation]\n";
    f << "scale = " << opts.segmentation.scale << "\n";
    f << "scale_std = \"" << opts.segmentation.scale_std << "\"\n";
    f << "cluster_method = \"" << cluster_method_to_string(opts.segmentation.cluster_method) << "\"\n";
    f << "n_clusters = " << opts.segmentation.n_clusters << "\n";
    f << "cluster_resolution = " << opts.segmentation.cluster_resolution << "\n";
    f << "cluster_graph_k = " << opts.segmentation.cluster_graph_k << "\n";
    f << "cluster_n_dims = " << opts.segmentation.cluster_n_dims << "\n";
    f << "cluster_basis_sample_size = " << opts.segmentation.cluster_basis_sample_size << "\n";
    f << "prior_segmentation_confidence = " << opts.segmentation.prior_segmentation_confidence << "\n";
    if (opts.segmentation.iters_auto) {
        f << "iters = \"" << iters_spec_string(opts.segmentation) << "\"\n";
    } else {
        f << "iters = " << opts.segmentation.iters << "\n";
    }
    f << "n_cells_init = " << opts.segmentation.n_cells_init << "\n";
    // Written only when disabled, so that default dumps stay unchanged
    if (!opts.segmentation.expected_counts) f << "expected_counts = false\n";
    if (!opts.segmentation.global_params.empty()) {
        f << "global_params = \"" << opts.segmentation.global_params << "\"\n";
    }
    if (!opts.segmentation.save_global_params.empty()) {
        f << "save_global_params = \"" << opts.segmentation.save_global_params << "\"\n";
    }
    f << "nuclei_genes = \"" << opts.segmentation.nuclei_genes << "\"\n";
    f << "cyto_genes = \"" << opts.segmentation.cyto_genes << "\"\n";

    f << "\n[plotting]\n";
    f << "gene_composition_neigborhood = " << opts.plotting.gene_composition_neighborhood << "\n";
    f << "min_pixels_per_cell = " << opts.plotting.min_pixels_per_cell << "\n";
    f << "max_plot_size = " << opts.plotting.max_plot_size << "\n";
    f << "max_z_slices = " << opts.plotting.max_z_slices << "\n";
    f << "ncv_method = \"" << opts.plotting.ncv_method << "\"\n";
    // Stain images only affect the HTML reports; they are written only when
    // given, so dumps of runs without images are unchanged.
    if (!opts.plotting.images.empty()) {
        // Full precision: the registration must reproduce the run exactly.
        const auto old_precision = f.precision(17);
        f << "image_pixel_size = " << opts.plotting.image_pixel_size << "\n";
        f << "image_origin_x = " << opts.plotting.image_origin_x << "\n";
        f << "image_origin_y = " << opts.plotting.image_origin_y << "\n";
        f.precision(old_precision);
        f << "\n[plotting.images]\n";
        for (const auto& [name, path] : opts.plotting.images) {
            f << name << " = \"" << path << "\"\n";
        }
    }

    // Only dump non-default QC thresholds so runs that do not configure QC
    // keep byte-identical params dumps with previous releases.
    if (!qc_options_are_default(opts.qc)) {
        f << "\n[qc]\n";
        f << "prior_dominant_frac = " << opts.qc.prior_dominant_frac << "\n";
        f << "prior_split_share = " << opts.qc.prior_split_share << "\n";
        f << "unstable_confidence = " << opts.qc.unstable_confidence << "\n";
        f << "prior_merge_frac = " << opts.qc.prior_merge_frac << "\n";
        f << "admixed_cluster_frac = " << opts.qc.admixed_cluster_frac << "\n";
        f << "admixed_min_molecules = " << opts.qc.admixed_min_molecules << "\n";
        f << "separator = \"" << opts.qc.separator << "\"\n";
    }

    // The same for the tissue-piece detection, which does not change the
    // segmentation.
    if (!component_options_are_default(opts.components)) {
        f << "\n[components]\n";
        f << "detect = " << (opts.components.detect ? "true" : "false") << "\n";
        f << "gap = " << opts.components.gap << "\n";
        f << "mask = " << (opts.components.mask ? "true" : "false") << "\n";
    }
    if (!chunk_options_are_default(opts.chunks)) {
        f << "\n[chunks]\n";
        f << "enabled = " << (opts.chunks.enabled ? "true" : "false") << "\n";
        f << "memory_limit = \"" << format_memory_size(opts.chunks.memory_limit)
          << "\"\n";
        f << "molecules = " << opts.chunks.molecules << "\n";
        f << "target = " << opts.chunks.target << "\n";
        f << "exact_balance = " << (opts.chunks.exact_balance ? "true" : "false") << "\n";
        if (!opts.chunks.scratch.empty()) {
            f << "scratch = \"" << opts.chunks.scratch << "\"\n";
        }
        f << "keep_scratch = " << (opts.chunks.keep_scratch ? "true" : "false") << "\n";
        f << "halo = " << opts.chunks.halo << "\n";
        f << "planner = \"" << opts.chunks.planner << "\"\n";
        f << "shared_parameters = " << (opts.chunks.shared_parameters ? "true" : "false") << "\n";
        f << "run_monolith = " << (opts.chunks.run_monolith ? "true" : "false") << "\n";
        f << "force_single = " << (opts.chunks.force_single ? "true" : "false") << "\n";
    }
    return f.str();
}

bool component_options_are_default(const ComponentOptions& opts) {
    const ComponentOptions def;
    return opts.detect == def.detect && opts.gap == def.gap && opts.mask == def.mask;
}

bool chunk_options_are_default(const ChunkOptions& opts) {
    const ChunkOptions def;
    return opts.enabled == def.enabled && opts.memory_limit == def.memory_limit &&
           opts.molecules == def.molecules && opts.target == def.target &&
           opts.exact_balance == def.exact_balance && opts.scratch == def.scratch &&
           opts.keep_scratch == def.keep_scratch && opts.halo == def.halo &&
           opts.planner == def.planner &&
           opts.shared_parameters == def.shared_parameters &&
           opts.run_monolith == def.run_monolith && opts.force_single == def.force_single;
}

void save_params_toml(const RunOptions& opts, const std::string& cli_cmd,
                      const std::string& path) {
    const std::string text = params_toml_string(opts, cli_cmd);
    write_file_atomically(path, [&](const std::string& tmp) {
        std::ofstream f(tmp);
        if (!f) throw std::runtime_error("save_params_toml: cannot open " + tmp);
        f << text;
        close_checked(f, tmp);
    });
}

} // namespace baysor
