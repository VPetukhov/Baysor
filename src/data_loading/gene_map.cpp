// Parsing and application of the experimental `--gene-map` file (see
// gene_map.h for the format and the two-gene-views contract).

#include "baysor/data_loading/gene_map.h"
#include "baysor/data_loading/data.h"
#include "baysor/utils/sha256.h"

#include <arrow/buffer.h>
#include <arrow/io/api.h>
#include <arrow/util/compression.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace baysor {

namespace {

std::string trim_copy(const std::string& s) {
    std::size_t begin = 0;
    std::size_t end = s.size();
    auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
    while (begin < end && is_space(static_cast<unsigned char>(s[begin]))) ++begin;
    while (end > begin && is_space(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(begin, end - begin);
}

std::string lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool ends_with(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// `.csv` / `.tsv` / `.tsv.gz` / `.csv.zst`: field delimiter and whether the
/// file is compressed. Everything else is sniffed from the header line.
struct MapFormat {
    char delimiter = '\t';
    bool delimiter_known = false;   ///< false: sniff it from the header line
    bool gzip = false;
    bool zstd = false;
};

MapFormat map_format(const std::string& path) {
    MapFormat fmt;
    std::string lower = lower_copy(path);
    if (ends_with(lower, ".gz")) {
        fmt.gzip = true;
        lower = lower.substr(0, lower.size() - 3);
    } else if (ends_with(lower, ".zst")) {
        fmt.zstd = true;
        lower = lower.substr(0, lower.size() - 4);
    }
    if (ends_with(lower, ".csv")) {
        fmt.delimiter = ',';
        fmt.delimiter_known = true;
    } else if (ends_with(lower, ".tsv") || ends_with(lower, ".tab")) {
        fmt.delimiter = '\t';
        fmt.delimiter_known = true;
    }
    return fmt;
}

std::string read_whole_file(const std::string& path, const MapFormat& fmt) {
    auto raw = arrow::io::ReadableFile::Open(path);
    if (!raw.ok()) {
        throw std::runtime_error("cannot open the gene map file '" + path + "': " +
                                 raw.status().ToString());
    }
    std::shared_ptr<arrow::io::InputStream> stream = std::move(raw).ValueOrDie();
    if (fmt.gzip || fmt.zstd) {
        static std::shared_ptr<arrow::util::Codec> gzip_codec =
            arrow::util::Codec::Create(arrow::Compression::GZIP).ValueOrDie();
        static std::shared_ptr<arrow::util::Codec> zstd_codec =
            arrow::util::Codec::Create(arrow::Compression::ZSTD).ValueOrDie();
        auto compressed = arrow::io::CompressedInputStream::Make(
            fmt.zstd ? zstd_codec.get() : gzip_codec.get(), stream);
        if (!compressed.ok()) {
            throw std::runtime_error("cannot decompress the gene map file '" + path + "': " +
                                     compressed.status().ToString());
        }
        stream = std::move(compressed).ValueOrDie();
    }

    std::string bytes;
    while (true) {
        auto read = stream->Read(1 << 20);
        if (!read.ok()) {
            throw std::runtime_error("cannot read the gene map file '" + path + "': " +
                                     read.status().ToString());
        }
        const std::shared_ptr<arrow::Buffer>& buffer = *read;
        if (!buffer || buffer->size() == 0) break;
        bytes.append(reinterpret_cast<const char*>(buffer->data()),
                     static_cast<std::size_t>(buffer->size()));
    }
    return bytes;
}

/// Split one line into fields: `delimiter` separates, double quotes group
/// fields (with `""` as an escaped quote); surrounding whitespace of unquoted
/// fields is trimmed.
void split_fields(const std::string& line, char delimiter, std::vector<std::string>& out) {
    out.clear();
    std::string field;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quoted) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    field.push_back('"');
                    ++i;
                } else {
                    quoted = false;
                }
            } else {
                field.push_back(c);
            }
            continue;
        }
        if (c == '"' && trim_copy(field).empty()) {
            quoted = true;
            field.clear();
            continue;
        }
        if (c == delimiter) {
            out.push_back(trim_copy(field));
            field.clear();
            continue;
        }
        field.push_back(c);
    }
    if (quoted) {
        throw std::runtime_error("unterminated quoted field in the gene map line: '" + line + "'");
    }
    out.push_back(trim_copy(field));
}

/// Sniff the delimiter from the header line when the extension says nothing.
char sniff_delimiter(const std::string& header) {
    const auto tabs = std::count(header.begin(), header.end(), '\t');
    const auto commas = std::count(header.begin(), header.end(), ',');
    return (tabs >= commas && tabs > 0) ? '\t' : ',';
}

} // namespace

bool GeneMap::is_missing(const std::string& metagene) {
    const std::string value = trim_copy(metagene);
    if (value.empty()) return true;
    // The two documented spellings; a metagene literally named "NA" cannot be
    // expressed, which the docs state.
    const std::string lower = lower_copy(value);
    return lower == "na" || lower == "n/a" || lower == "nan";
}

std::string sha256_file(const std::string& path) {
    auto raw = arrow::io::ReadableFile::Open(path);
    if (!raw.ok()) return "";
    std::shared_ptr<arrow::io::InputStream> stream = std::move(raw).ValueOrDie();
    std::string bytes;
    while (true) {
        auto read = stream->Read(1 << 20);
        if (!read.ok()) return "";
        const std::shared_ptr<arrow::Buffer>& buffer = *read;
        if (!buffer || buffer->size() == 0) break;
        bytes.append(reinterpret_cast<const char*>(buffer->data()),
                     static_cast<std::size_t>(buffer->size()));
    }
    return sha256_hex(bytes);
}

GeneMap load_gene_map(const std::string& path) {
    MapFormat fmt = map_format(path);
    const std::string bytes = read_whole_file(path, fmt);

    GeneMap map;
    map.path = path;
    map.sha256 = sha256_hex(bytes);

    // Header, then one record per line. CRLF and a UTF-8 BOM are tolerated.
    std::size_t pos = 0;
    std::size_t line_no = 0;
    std::vector<std::string> fields;
    int gene_col = -1;
    int metagene_col = -1;
    bool have_header = false;
    while (pos < bytes.size()) {
        std::size_t next = bytes.find('\n', pos);
        if (next == std::string::npos) next = bytes.size();
        std::string line = bytes.substr(pos, next - pos);
        pos = next + 1;
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line_no == 1 && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        if (trim_copy(line).empty()) continue;   // blank line
        if (!have_header) {
            if (!fmt.delimiter_known) fmt.delimiter = sniff_delimiter(line);
            split_fields(line, fmt.delimiter, fields);
            for (std::size_t i = 0; i < fields.size(); ++i) {
                const std::string name = lower_copy(trim_copy(fields[i]));
                if (name == "gene") gene_col = static_cast<int>(i);
                else if (name == "metagene") metagene_col = static_cast<int>(i);
            }
            if (gene_col < 0 || metagene_col < 0) {
                throw std::runtime_error(
                    "gene map '" + path + "': the header must have the columns 'gene' and "
                    "'metagene' (found '" + line + "')");
            }
            have_header = true;
            continue;
        }

        split_fields(line, fmt.delimiter, fields);
        const std::size_t need = static_cast<std::size_t>(
            std::max(gene_col, metagene_col));
        if (fields.size() <= need) {
            throw std::runtime_error(
                "gene map '" + path + "', line " + std::to_string(line_no) +
                ": expected at least " + std::to_string(need + 1) + " columns, found " +
                std::to_string(fields.size()) + " ('" + line + "')");
        }
        GeneMapRow row;
        row.gene = fields[static_cast<std::size_t>(gene_col)];
        row.metagene = fields[static_cast<std::size_t>(metagene_col)];
        if (row.gene.empty()) {
            throw std::runtime_error(
                "gene map '" + path + "', line " + std::to_string(line_no) +
                ": empty gene name");
        }
        if (GeneMap::is_missing(row.metagene)) row.metagene.clear();
        if (!map.row_of_gene.emplace(lower_copy(row.gene), map.rows.size()).second) {
            throw std::runtime_error(
                "gene map '" + path + "': duplicate gene '" + row.gene + "' (line " +
                std::to_string(line_no) + ")");
        }
        map.rows.push_back(std::move(row));
    }
    if (!have_header) {
        throw std::runtime_error("gene map '" + path + "': the file is empty (expected a header "
                                 "with the columns 'gene' and 'metagene')");
    }
    return map;
}

GeneLabels build_gene_labels(const std::vector<std::string>& gene_names, const GeneMap& map) {
    GeneLabels out;
    out.label_of_gene.resize(gene_names.size());
    std::set<std::string> labels;
    std::size_t n_present_map_genes = 0;
    for (std::size_t g = 0; g < gene_names.size(); ++g) {
        const std::string& name = gene_names[g];
        auto it = map.row_of_gene.find(lower_copy(name));
        if (it == map.row_of_gene.end()) {
            out.label_of_gene[g] = name;   // keep its own name
            ++out.n_unlisted_genes;
            labels.insert(name);
            continue;
        }
        ++n_present_map_genes;
        const std::string& metagene = map.rows[it->second].metagene;
        out.label_of_gene[g] = metagene;
        if (metagene.empty()) ++out.n_na_genes;
        else labels.insert(metagene);
    }
    out.n_absent_map_genes = static_cast<int>(map.size() - n_present_map_genes);
    out.labels.assign(labels.begin(), labels.end());
    return out;
}

GeneView gene_map_view(const std::vector<std::string>& gene_names,
                       const std::vector<std::int64_t>& gene_counts, const GeneMap& map,
                       GeneMapSummary* summary) {
    // Segmentation label name per original gene ("" = NA), IDs 1..L sorted, as
    // encode_genes does for the original genes, so that the alphabet does not
    // depend on the row order of the map.
    const GeneLabels labels = build_gene_labels(gene_names, map);
    GeneView view;
    view.model_genes = labels.labels;
    std::unordered_map<std::string, int> label_id;
    label_id.reserve(view.model_genes.size());
    for (std::size_t i = 0; i < view.model_genes.size(); ++i) {
        label_id[view.model_genes[i]] = static_cast<int>(i) + 1;
    }
    view.model_of_gene.assign(gene_names.size() + 1, 0);
    for (std::size_t g = 0; g < gene_names.size(); ++g) {
        const std::string& metagene = labels.label_of_gene[g];
        if (metagene.empty()) continue;
        const auto it = label_id.find(metagene);
        if (it != label_id.end()) view.model_of_gene[g + 1] = it->second;
    }
    if (summary) {
        *summary = GeneMapSummary{};
        summary->n_map_rows = static_cast<int>(map.size());
        summary->n_original_genes = static_cast<int>(gene_names.size());
        summary->n_model_labels = static_cast<int>(labels.labels.size());
        summary->n_na_genes = labels.n_na_genes;
        summary->n_unlisted_genes = labels.n_unlisted_genes;
        summary->n_absent_map_genes = labels.n_absent_map_genes;
        for (std::size_t g = 0; g < gene_counts.size() && g < gene_names.size(); ++g) {
            if (view.model_of_gene[g + 1] == 0) summary->n_na_molecules += gene_counts[g];
        }
    }
    return view;
}

void log_gene_map_summary(const GeneMap& map, const GeneMapSummary& summary,
                          std::int64_t n_molecules) {
    const double hidden_frac = n_molecules > 0
        ? static_cast<double>(summary.n_na_molecules) / static_cast<double>(n_molecules)
        : 0.0;
    spdlog::info(
        "Gene map '{}' (sha256 {}): {} rows; {} original genes -> {} segmentation labels; "
        "{} genes hidden as NA, {} genes not in the map keep their name, {} map genes are "
        "not in the data; {}/{} molecules hidden ({:.2f}%).",
        map.path, map.sha256.substr(0, 12), summary.n_map_rows, summary.n_original_genes,
        summary.n_model_labels, summary.n_na_genes, summary.n_unlisted_genes,
        summary.n_absent_map_genes, summary.n_na_molecules, n_molecules,
        100.0 * hidden_frac);
    if (summary.n_model_labels == 0 && n_molecules > 0) {
        spdlog::warn(
            "The gene map hides every gene: the run continues as a geometry-only segmentation. "
            "No composition, molecule-clustering or NCV evidence is used and count matrices are "
            "reported for the original genes as usual.");
    }
}

GeneMapSummary apply_gene_map(MoleculeData& data, const GeneMap& map) {
    std::vector<std::int64_t> counts(static_cast<std::size_t>(data.n_genes()), 0);
    for (int g : data.gene) {
        if (g > 0 && g <= data.n_genes()) ++counts[static_cast<std::size_t>(g - 1)];
    }
    GeneMapSummary summary;
    const GeneView view = gene_map_view(data.gene_names, counts, map, &summary);
    // Molecules never move: only the label changes, so density, shape, priors
    // and every output stay as they were.
    data.model_gene = view.apply(data.gene);
    data.model_gene_names = view.model_genes;
    data.gene_map = GeneMapInfo{map.path, map.sha256, summary};
    log_gene_map_summary(map, summary, data.n_molecules());
    return summary;
}

} // namespace baysor
