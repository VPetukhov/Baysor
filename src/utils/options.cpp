#include "baysor/utils/options.h"

#include <limits>
#include "baysor/utils/general.h"
#include "baysor/utils/file_io.h"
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

const char* to_string(PriorInputType type) {
    switch (type) {
        case PriorInputType::None: return "none";
        case PriorInputType::Column: return "column";
        case PriorInputType::Image: return "image";
        case PriorInputType::Boundary: return "boundary";
    }
    return "none"; // GCOVR_EXCL_LINE: unreachable
}

PriorInputType parse_prior_type(const std::string& name) {
    const std::string type = to_lower(name);
    if (type.empty() || type == "none") return PriorInputType::None;
    if (type == "column") return PriorInputType::Column;
    if (type == "image") return PriorInputType::Image;
    if (type == "boundary") return PriorInputType::Boundary;
    throw std::invalid_argument("unknown prior type '" + name + "'");
}

ClusterMethod parse_cluster_method(const std::string& method_raw) {
    const std::string method = to_lower(strip(method_raw));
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
    const std::string spec = to_lower(spec_raw);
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
    const std::string s = strip(scale_std_raw);
    if (s.empty()) return 0.25 * scale;

    const bool percent = s.back() == '%';
    const std::string number = percent ? s.substr(0, s.size() - 1) : s;
    std::size_t pos = 0;
    double value = 0;
    try {
        value = std::stod(number, &pos);
    } catch (const std::exception&) {
        pos = 0;
    }
    // 0 is what an estimate from a prior of equal cells gives.
    if (number.empty() || pos != number.size() || !std::isfinite(value) || !(value >= 0)) {
        throw std::invalid_argument("invalid scale_std '" + scale_std_raw +
                                    "': expected a non-negative number or a percentage such as 25%");
    }
    return percent ? value * scale / 100.0 : value;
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
    const std::string suffix = to_lower(text.substr(pos));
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

/// The config dump's exact spelling of a memory size: the largest binary
/// unit that divides the value, so the dump reproduces the run.
std::string format_memory_size(std::int64_t bytes) {
    constexpr std::int64_t kKiB = 1024;
    constexpr std::int64_t kMiB = kKiB * 1024;
    constexpr std::int64_t kGiB = kMiB * 1024;
    if (bytes % kGiB == 0) return std::to_string(bytes / kGiB) + "G";
    if (bytes % kMiB == 0) return std::to_string(bytes / kMiB) + "M";
    if (bytes % kKiB == 0) return std::to_string(bytes / kKiB) + "K";
    return std::to_string(bytes) + "B";
}

int default_param_value(const std::string& param, int min_molecules_per_cell,
                        std::int64_t n_molecules, int n_genes) {
    if (min_molecules_per_cell <= 0) {
        throw std::runtime_error("Either '" + param + "' or 'min_molecules_per_cell' must be provided");
    }
    min_molecules_per_cell = std::max(min_molecules_per_cell, 3);

    if (param == "min_molecules_per_segment") {
        // Integer division (floor), as Julia's implicit round-half-to-even does for this case.
        return std::max(min_molecules_per_cell / 4, 2);
    }
    if (param == "confidence_nn_id") {
        return std::max(min_molecules_per_cell / 2 + 1, 5);
    }
    if (param == "composition_neighborhood") {
        if (n_genes <= 0) return std::max(min_molecules_per_cell, 3);
        const int gene_driven = std::min(n_genes / 10, kNcvMaxAutoNeighbors);
        return std::max(std::max(gene_driven, min_molecules_per_cell), 3);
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
    if (opts.min_molecules_per_cell <= 0 && !is_auto_min_molecules(opts.min_molecules_per_cell)) {
        throw std::runtime_error(
            "'min_molecules_per_cell' must be positive or \"auto\" (the default, estimated "
            "from the data). Set it with -m / --min-molecules-per-cell on the command line or "
            "the config key 'min_molecules_per_cell' under [molecules] (alias [data]).");
    }
    if (opts.confidence_nn_id < 0) {
        throw std::runtime_error(
            "'confidence_nn_id' must not be negative. Set it with the config key "
            "'confidence_nn_id' under [molecules] (alias [data]).");
    }
    // -m auto: filled from the estimate (apply_min_molecules).
    if (opts.confidence_nn_id == 0 && !is_auto_min_molecules(opts.min_molecules_per_cell)) {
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
    // -m auto: filled from the estimate (apply_min_molecules).
    if (opts.type != PriorInputType::None && opts.min_molecules_per_segment == 0 &&
        !is_auto_min_molecules(min_molecules_per_cell)) {
        opts.min_molecules_per_segment = default_param_value(
            "min_molecules_per_segment", min_molecules_per_cell);
    }
}

void check_segmentation_options(const SegmentationOptions& opts) {
    if (!(opts.mrf_weight >= 0.0) || !std::isfinite(opts.mrf_weight)) {
        throw std::runtime_error("'mrf_weight' (--mrf-weight) must be >= 0");
    }
}

void check_gene_filter_options(const GeneFilterOptions& opts) {
    if (opts.per_cluster < gene_filter_per_cluster_auto) {
        throw std::runtime_error(
            "'gene_filter_per_cluster' (--gene-filter-per-cluster) must be 'auto' or >= 0");
    }
    if (opts.top_n < 0) {
        throw std::runtime_error("'gene_filter_top_n' (--gene-filter-top-n) must be >= 0");
    }
    if (opts.min_molecules < 0) {
        throw std::runtime_error("'gene_filter_min_molecules' must be >= 0");
    }
    if (!(opts.cell_target > 0.0) || !std::isfinite(opts.cell_target)) {
        throw std::runtime_error("'gene_filter_cell_target' must be positive");
    }
    if (opts.seed < 0) {
        throw std::runtime_error("'gene_filter_seed' must be >= 0");
    }
}

void check_ncv_method(const std::string& method) {
    if (method == "fast" || method == "full" || method == "no") return;
    if (method == "ri" || method == "dense" || method == "sparse") {
        throw std::runtime_error(
            "ncv_method '" + method + "' is not supported: 'ri', 'dense' and 'sparse' were the NCV "
            "methods of the Julia Baysor. Use 'fast' (default), 'full' or 'no'.");
    }
    throw std::runtime_error("Invalid ncv_method '" + method + "': expected 'fast', 'full' or 'no'.");
}

void fill_and_check_plotting_options(PlottingOptions& opts, int min_molecules_per_cell,
                                     int n_genes) {
    if (opts.gene_composition_neighborhood <= 0) {
        opts.gene_composition_neighborhood = default_param_value(
            "composition_neighborhood", min_molecules_per_cell, -1, n_genes
        );
    }
    check_plotting_options(opts);
}

void check_plotting_options(const PlottingOptions& opts) {
    check_ncv_method(opts.ncv_method);
    if (opts.max_z_slices < 1) {
        throw std::runtime_error("max_z_slices must be at least 1");
    }
    if (opts.polygon_style != "compact" && opts.polygon_style != "strict") {
        throw std::runtime_error(
            "polygon_style must be \"compact\" or \"strict\" (the two styles that exist), got \"" +
            opts.polygon_style + "\"");
    }
}

std::map<std::string, std::string> parse_section_values(const std::string& text) {
    std::map<std::string, std::string> out;
    std::istringstream in(text);
    std::string line, section;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (line[0] == '[') {
            section = line.substr(1, line.find(']') - 1);
            continue;
        }
        const auto eq = line.find(" = ");
        if (eq == std::string::npos) continue;
        out[(section.empty() ? "" : section + ".") + line.substr(0, eq)] = line.substr(eq + 3);
    }
    return out;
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
    int line_no = 0;
    while (std::getline(f, line)) {
        ++line_no;
        const std::string raw_line = line;
        // Strip the comment: from the first '#' outside a quoted string.
        char quote = 0;
        for (std::size_t i = 0; i < line.size(); ++i) {
            if (quote) {
                if (line[i] == '\\' && quote == '"') ++i;
                else if (line[i] == quote) quote = 0;
            } else if (line[i] == '"' || line[i] == '\'') {
                quote = line[i];
            } else if (line[i] == '#') {
                line.resize(i);
                break;
            }
        }
        line = strip(line);
        if (line.empty()) continue;

        // Section header
        if (line.front() == '[' && line.back() == ']') {
            current_section = to_lower(strip(line.substr(1, line.size() - 2)));
            continue;
        }

        // Key = value
        auto eq_pos = line.find('=');
        if (eq_pos == std::string::npos) {
            throw std::runtime_error("Invalid config line " + std::to_string(line_no) + " '" +
                                     raw_line + "': expected [table] or key = value");
        }

        std::string key = strip(line.substr(0, eq_pos));
        std::string val = strip(line.substr(eq_pos + 1));

        // Remove quotes from string values
        if (!val.empty() && (val.front() == '"' || val.front() == '\'')) {
            if (val.size() < 2 || val.back() != val.front()) {
                throw std::runtime_error("Invalid value " + val + " for config key '" + key +
                                         "': the string has no closing quote");
            }
            val = val.substr(1, val.size() - 2);
        }

        doc[current_section][key] = {val};
    }
    return doc;
}

/// A `[section]` of the config as `load_config` reads it: every `toml_get*`
/// records the key it asks for, so the keys of the file that no call asked for
/// are exactly the unknown ones (there is no second, hand-kept key list).
class ConfigSection {
public:
    explicit ConfigSection(const TomlSection& values) : values_(values) {}

    /// The value of `key`, or nullptr; records the key as read.
    const TomlValue* find(const std::string& key) const {
        read_.insert(key);
        const auto it = values_.find(key);
        return it == values_.end() ? nullptr : &it->second;
    }
    bool contains(const std::string& key) const { return find(key) != nullptr; }
    const std::unordered_set<std::string>& read_keys() const { return read_; }

private:
    const TomlSection& values_;
    mutable std::unordered_set<std::string> read_;  // the keys the loader asked for
};

std::string toml_get(const ConfigSection& sec, const std::string& key, const std::string& def) {
    const TomlValue* value = sec.find(key);
    return value != nullptr ? value->raw : def;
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

int toml_get_int(const ConfigSection& sec, const std::string& key, int def) {
    const TomlValue* found = sec.find(key);
    if (found == nullptr) return def;
    // Integral floats (`50.0`, `1e2`) are accepted, as Configurations.jl
    // converts them with `Base.convert(Int, ...)`.
    const auto value = parse_number(found->raw);
    if (!value || *value != std::trunc(*value) || *value < INT_MIN || *value > INT_MAX) {
        throw_invalid_value(found->raw, key, "an integer");
    }
    return static_cast<int>(*value);
}

std::int64_t toml_get_int64(const ConfigSection& sec, const std::string& key,
                            std::int64_t def) {
    const TomlValue* found = sec.find(key);
    if (found == nullptr) return def;
    const auto value = parse_number(found->raw);
    if (!value || *value != std::trunc(*value) ||
        std::abs(*value) > 9.0e18) {
        throw_invalid_value(found->raw, key, "an integer");
    }
    return static_cast<std::int64_t>(*value);
}

double toml_get_double(const ConfigSection& sec, const std::string& key, double def) {
    const TomlValue* found = sec.find(key);
    if (found == nullptr) return def;
    const auto value = parse_number(found->raw);
    if (!value) throw_invalid_value(found->raw, key, "a number");
    return *value;
}

bool toml_get_bool(const ConfigSection& sec, const std::string& key, bool def) {
    const TomlValue* found = sec.find(key);
    if (found == nullptr) return def;
    const std::string v = to_lower(found->raw);
    if (v == "true" || v == "1") return true;
    if (v == "false" || v == "0") return false;
    throw_invalid_value(found->raw, key, "a boolean (true or false)");
}

// ============================================================================
// Strict config: what the loader did not read is an error
// ============================================================================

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

/// Reject the sections and keys of the file that the loader never asked for: a
/// migrated or misspelled key would otherwise be dropped silently. A dashed
/// key (`min-molecules-per-cell`) is normalised before the suggestion, so
/// Julia-era configs get a usable one.
void check_unread_config(const TomlDoc& doc,
                         const std::map<std::string, ConfigSection>& sections) {
    std::unordered_set<std::string> section_names;
    for (const auto& [name, section] : sections) section_names.insert(name);

    std::vector<std::string> problems;
    for (const auto& [section, keys] : doc) {
        const auto sec_it = sections.find(section);
        if (sec_it == sections.end()) {
            std::string msg = "Unknown config section [" + section + "]";
            const std::string suggestion = closest_name(section, section_names);
            if (!suggestion.empty()) msg += "; did you mean [" + suggestion + "]?";
            problems.push_back(std::move(msg));
            continue;  // do not check the keys of an unknown section
        }
        const auto& read = sec_it->second.read_keys();
        for (const auto& [key, value] : keys) {
            (void)value;
            if (read.count(key)) continue;
            std::string normalized = key;
            std::replace(normalized.begin(), normalized.end(), '-', '_');
            const std::string suggestion = read.count(normalized) ? normalized
                                                                  : closest_name(normalized, read);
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
    std::string msg;
    for (std::size_t i = 0; i < problems.size(); ++i) {
        if (i) msg += " ";
        msg += problems[i] + ".";
    }
    throw std::runtime_error(msg);
}

} // anonymous namespace

int parse_gene_filter_per_cluster(const std::string& value_raw) {
    const std::string value = strip(value_raw);
    std::string v = value;
    std::transform(v.begin(), v.end(), v.begin(), ::tolower);
    if (v.empty() || v == "auto") return gene_filter_per_cluster_auto;
    if (v == "off" || v == "none") return 0;
    const std::string digits = strip_digit_separators(v);
    try {
        size_t pos = 0;
        const long n = std::stol(digits, &pos);
        if (pos == digits.size() && n >= 0 && n <= INT_MAX) return static_cast<int>(n);
    } catch (const std::exception&) {
    }
    throw std::runtime_error(
        "gene_filter_per_cluster (--gene-filter-per-cluster) must be 'auto' or a "
        "non-negative gene count (got '" + value_raw + "')");
}

std::string gene_filter_per_cluster_to_string(int value) {
    return value == gene_filter_per_cluster_auto ? std::string("auto") : std::to_string(value);
}

RunOptions load_config(const std::string& path, const RunOptions& base) {
    RunOptions opts = base;

    if (path.empty()) return opts;

    auto doc = parse_toml_simple(path);
    // One reader per section of the loader; each records the keys it is asked
    // for. The sections of the file that no reader asks for are unknown ones.
    static const TomlSection kNoSection;
    std::map<std::string, ConfigSection> sections;
    auto section = [&](const std::string& name) -> ConfigSection& {
        const auto it = doc.find(name);
        return sections.try_emplace(name, it == doc.end() ? kNoSection : it->second).first->second;
    };
    for (const char* name : {"", "molecules", "data", "segmentation", "prior", "plotting",
                            "sections", "chunks"}) {
        section(name);
    }

    // Top-level keys (before any [section])
    opts.threads = toml_get_int(section(""), "threads", opts.threads);

    auto apply_molecule_section = [&](const ConfigSection& sec) {
        opts.molecules.x_col = toml_get(sec, "x", opts.molecules.x_col);
        opts.molecules.y_col = toml_get(sec, "y", opts.molecules.y_col);
        opts.molecules.z_col = toml_get(sec, "z", opts.molecules.z_col);
        opts.molecules.gene_col = toml_get(sec, "gene", opts.molecules.gene_col);
        opts.molecules.qv_col = toml_get(sec, "qv", opts.molecules.qv_col);
        opts.molecules.force_2d = toml_get_bool(sec, "force_2d", opts.molecules.force_2d);
        opts.molecules.min_molecules_per_gene = toml_get_int(
            sec, "min_molecules_per_gene", opts.molecules.min_molecules_per_gene);
        opts.molecules.exclude_genes = toml_get(sec, "exclude_genes", opts.molecules.exclude_genes);
        opts.molecules.gene_map = toml_get(sec, "gene_map", opts.molecules.gene_map);
        {
            GeneFilterOptions& gf = opts.molecules.gene_filter;
            gf.per_cluster = parse_gene_filter_per_cluster(toml_get(
                sec, "gene_filter_per_cluster", gene_filter_per_cluster_to_string(gf.per_cluster)));
            gf.min_molecules = toml_get_int(sec, "gene_filter_min_molecules", gf.min_molecules);
            gf.cell_target = toml_get_double(sec, "gene_filter_cell_target", gf.cell_target);
            gf.top_n = toml_get_int(sec, "gene_filter_top_n", gf.top_n);
            gf.seed = toml_get_int(sec, "gene_filter_seed", gf.seed);
        }
        // A positive integer or "auto"; 0 is "auto" too (the config's "0: the
        // default" convention, as in earlier example configs). Negative numbers
        // are refused by fill_and_check_molecule_input_options.
        if (const TomlValue* m = sec.find("min_molecules_per_cell"); m != nullptr) {
            if (to_lower(m->raw) == "auto") {
                opts.molecules.min_molecules_per_cell = kMinMoleculesAuto;
            } else {
                const int value = toml_get_int(sec, "min_molecules_per_cell", 0);
                opts.molecules.min_molecules_per_cell =
                    value > 0 ? value : (value == 0 ? kMinMoleculesAuto : 0);
            }
        }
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
    apply_molecule_section(section("molecules"));
    apply_molecule_section(section("data"));

    // [segmentation]
    {
        auto& sec = section("segmentation");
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
        opts.segmentation.mrf_weight = toml_get_double(
            sec, "mrf_weight", opts.segmentation.mrf_weight);
        opts.segmentation.prior_segmentation_confidence = toml_get_double(
            sec, "prior_segmentation_confidence", opts.segmentation.prior_segmentation_confidence);
        // A number, or "auto" / "auto:N" (stop at a plateau, at most N iterations)
        if (const TomlValue* iters = sec.find("iters"); iters != nullptr) {
            const std::string spec = to_lower(iters->raw);
            if (spec.rfind("auto", 0) == 0) {
                try {
                    parse_iters_spec(spec, opts.segmentation);
                } catch (const std::invalid_argument&) {
                    throw_invalid_value(iters->raw, "iters", "an integer, \"auto\" or \"auto:N\"");
                }
            } else {
                opts.segmentation.iters = toml_get_int(sec, "iters", opts.segmentation.iters);
                if (opts.segmentation.iters <= 0) {
                    throw_invalid_value(iters->raw, "iters", "a positive integer, \"auto\" or \"auto:N\"");
                }
                opts.segmentation.iters_auto = false;
            }
        }
        opts.segmentation.n_cells_init = toml_get_int(sec, "n_cells_init", opts.segmentation.n_cells_init);
        opts.segmentation.expected_counts = toml_get_bool(
            sec, "expected_counts", opts.segmentation.expected_counts);
        // Backward-compatible prior keys formerly stored under [segmentation]
        opts.prior.estimate_scale_from_prior = toml_get_bool(
            sec, "estimate_scale_from_centers", opts.prior.estimate_scale_from_prior);
        opts.prior.unassigned_label = toml_get(
            sec, "unassigned_prior_label", opts.prior.unassigned_label);
    }

    // [prior]
    {
        auto& sec = section("prior");
        // Without a `type` key the prior of `base` (a platform preset) is kept;
        // from the defaults that is no prior, as before.
        if (sec.contains("type")) {
            const std::string type_raw = toml_get(sec, "type", "");
            try {
                opts.prior.type = parse_prior_type(type_raw);
            } catch (const std::invalid_argument&) {
                throw_invalid_value(type_raw, "type", "one of 'none', 'column', 'image', 'boundary'");
            }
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
    {
        auto& sec = section("plotting");
        opts.plotting.gene_composition_neighborhood = toml_get_int(
            sec, "gene_composition_neigborhood",  // note: Julia has the typo "neigborhood"
            opts.plotting.gene_composition_neighborhood);
        // Also accept the correct spelling
        opts.plotting.gene_composition_neighborhood = toml_get_int(
            sec, "gene_composition_neighborhood",
            opts.plotting.gene_composition_neighborhood);
        opts.plotting.max_z_slices = toml_get_int(sec, "max_z_slices", opts.plotting.max_z_slices);
        opts.plotting.polygon_style = toml_get(sec, "polygon_style", opts.plotting.polygon_style);
        opts.plotting.ncv_method = toml_get(sec, "ncv_method", opts.plotting.ncv_method);
        opts.plotting.image_pixel_size = toml_get_double(sec, "image_pixel_size", opts.plotting.image_pixel_size);
        opts.plotting.image_origin_x = toml_get_double(sec, "image_origin_x", opts.plotting.image_origin_x);
        opts.plotting.image_origin_y = toml_get_double(sec, "image_origin_y", opts.plotting.image_origin_y);
    }

    // [sections]
    {
        auto& sec = section("sections");
        opts.sections.independent = toml_get_bool(sec, "independent", opts.sections.independent);
        opts.sections.gap = toml_get_double(sec, "gap", opts.sections.gap);
    }

    // [chunks]
    {
        auto& sec = section("chunks");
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
        opts.chunks.keep_scratch = toml_get_bool(sec, "keep_scratch", opts.chunks.keep_scratch);
        opts.chunks.halo = toml_get_double(sec, "halo", opts.chunks.halo);
    }

    check_unread_config(doc, sections);
    return opts;
}

// ============================================================================
// save_params_toml — serialise RunOptions to a TOML dump (matches Julia format)
// ============================================================================

namespace {

/// True when every `[chunks]` option is still at its default value: the
/// params dump writes the section only otherwise.
bool chunk_options_are_default(const ChunkOptions& opts) {
    const ChunkOptions def;
    return opts.memory_limit == def.memory_limit &&
           opts.molecules == def.molecules &&
           opts.keep_scratch == def.keep_scratch &&
           opts.halo == def.halo;
}

/// Coordinate bounds are written with enough digits to reproduce the exact
/// double (an automatic crop records its window here; a resumed run reads it
/// back from the scratch): at least 10 significant digits, more when 10 do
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

std::string params_toml_string(const RunOptions& opts, const std::string& cli_cmd,
                               const std::vector<std::string>& min_molecules_comments) {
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
    // Written only when set so that runs without a map keep the historical
    // parameter dump byte-for-byte.
    if (!opts.molecules.gene_map.empty()) {
        f << "gene_map = \"" << opts.molecules.gene_map << "\"\n";
    }
    {
        const GeneFilterOptions& gf = opts.molecules.gene_filter;
        if (gf.per_cluster == gene_filter_per_cluster_auto) {
            f << "gene_filter_per_cluster = \"auto\"\n";
        } else {
            f << "gene_filter_per_cluster = " << gf.per_cluster << "\n";
        }
        f << "gene_filter_min_molecules = " << gf.min_molecules << "\n";
        f << "gene_filter_cell_target = " << gf.cell_target << "\n";
        f << "gene_filter_top_n = " << gf.top_n << "\n";
        f << "gene_filter_seed = " << gf.seed << "\n";
    }
    for (const auto& line : min_molecules_comments) f << "# " << line << "\n";
    if (is_auto_min_molecules(opts.molecules.min_molecules_per_cell)) {
        f << "min_molecules_per_cell = \"auto\"\n";
    } else {
        f << "min_molecules_per_cell = " << opts.molecules.min_molecules_per_cell << "\n";
    }
    f << "confidence_nn_id = " << opts.molecules.confidence_nn_id << "\n";
    f << "min_qv = " << opts.molecules.min_qv << "\n";
    f << "x_min = " << format_bound(opts.molecules.x_min) << "\n";
    f << "x_max = " << format_bound(opts.molecules.x_max) << "\n";
    f << "y_min = " << format_bound(opts.molecules.y_min) << "\n";
    f << "y_max = " << format_bound(opts.molecules.y_max) << "\n";
    f << "z_min = " << format_bound(opts.molecules.z_min) << "\n";
    f << "z_max = " << format_bound(opts.molecules.z_max) << "\n";
    // Written only when set, so that a run that does not ignore bad rows keeps
    // the dump of the earlier versions byte-for-byte.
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
    f << "type = \"" << to_string(opts.prior.type) << "\"\n";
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
    f << "mrf_weight = " << opts.segmentation.mrf_weight << "\n";
    f << "prior_segmentation_confidence = " << opts.segmentation.prior_segmentation_confidence << "\n";
    if (opts.segmentation.iters_auto) {
        f << "iters = \"" << iters_spec_string(opts.segmentation) << "\"\n";
    } else {
        f << "iters = " << opts.segmentation.iters << "\n";
    }
    f << "n_cells_init = " << opts.segmentation.n_cells_init << "\n";
    // Written only when disabled (the default is on), so that default dumps
    // stay unchanged
    if (!opts.segmentation.expected_counts) f << "expected_counts = false\n";

    f << "\n[plotting]\n";
    f << "gene_composition_neigborhood = " << opts.plotting.gene_composition_neighborhood << "\n";
    f << "max_z_slices = " << opts.plotting.max_z_slices << "\n";
    f << "polygon_style = \"" << opts.plotting.polygon_style << "\"\n";
    f << "ncv_method = \"" << opts.plotting.ncv_method << "\"\n";
    // Stain images (`--image`) only affect the HTML reports; their
    // registration is written only when images are given, so dumps of runs
    // without images are unchanged. The images themselves are CLI-only: there
    // is no [plotting.images] config section.
    if (!opts.plotting.images.empty()) {
        // Full precision: the registration must reproduce the run exactly.
        const auto old_precision = f.precision(17);
        f << "image_pixel_size = " << opts.plotting.image_pixel_size << "\n";
        f << "image_origin_x = " << opts.plotting.image_origin_x << "\n";
        f << "image_origin_y = " << opts.plotting.image_origin_y << "\n";
        f.precision(old_precision);
    }

    // The section detection keys only decide which molecules are fitted and
    // segmented together: each section gets its own parameters.
    if (!section_options_are_default(opts.sections)) {
        f << "\n[sections]\n";
        f << "independent = " << (opts.sections.independent ? "true" : "false") << "\n";
        f << "gap = " << opts.sections.gap << "\n";
    }
    if (!chunk_options_are_default(opts.chunks)) {
        f << "\n[chunks]\n";
        f << "memory_limit = \"" << format_memory_size(opts.chunks.memory_limit)
          << "\"\n";
        f << "molecules = " << opts.chunks.molecules << "\n";
        f << "keep_scratch = " << (opts.chunks.keep_scratch ? "true" : "false") << "\n";
        f << "halo = " << opts.chunks.halo << "\n";
    }
    return f.str();
}

bool section_options_are_default(const SectionOptions& opts) {
    const SectionOptions def;
    return opts.independent == def.independent && opts.gap == def.gap;
}

void save_params_toml(const RunOptions& opts, const std::string& cli_cmd,
                      const std::string& path,
                      const std::vector<std::string>& min_molecules_comments) {
    write_text_file_atomically(path, params_toml_string(opts, cli_cmd, min_molecules_comments));
}

} // namespace baysor
