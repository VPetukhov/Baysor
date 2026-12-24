#pragma once

// Experimental gene map (`baysor run --gene-map FILE`, config key `gene_map`).
//
// GeneView is the model's view of a gene table, used by the run for the gene
// map and for the built-in gene filter (processing/data_processing/gene_filter.h).
//
// A gene map relabels genes for the segmentation model only: each original
// gene becomes a metagene label or is hidden as NA (a missing gene). Molecules
// are never removed by the map; every output keeps reporting the original
// gene names. Without a map nothing changes.
//
// File format: TSV or CSV (chosen by the file extension, `.gz` supported) with
// a header line and at least the columns `gene` and `metagene` (any order,
// extra columns are ignored). A `metagene` value of `NA` (case-insensitive) or
// an empty value hides the gene. Several genes may share a metagene; a gene
// must not occur twice. Genes of the data that are absent from the map keep
// their own name as their segmentation label.

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace baysor {

/// One row of a gene map file (`gene` -> `metagene`, empty metagene = NA).
struct GeneMapRow {
    std::string gene;
    std::string metagene;   ///< empty: the gene is hidden (NA)
};

/// A parsed gene map file.
struct GeneMap {
    std::string path;       ///< file the map was read from, as given
    std::string sha256;     ///< SHA-256 of the file bytes (of the raw, possibly gzipped file)
    std::vector<GeneMapRow> rows;   ///< rows in file order
    /// Lower-case gene name -> index into `rows`.
    std::unordered_map<std::string, std::size_t> row_of_gene;

    std::size_t size() const { return rows.size(); }
    bool empty() const { return rows.empty(); }

    /// True when `metagene` means "hide the gene": empty or `NA`.
    static bool is_missing(const std::string& metagene);
};

/// Parse a gene map file. Throws std::runtime_error with the file name and the
/// offending line for unreadable files, missing columns and duplicate genes.
GeneMap load_gene_map(const std::string& path);

/// SHA-256 (lower-case hex) of a whole file; empty when the file cannot be read.
std::string sha256_file(const std::string& path);

/// The segmentation labels of a gene list under a map: the rule of
/// `apply_gene_map` without any molecules.
struct GeneLabels {
    std::vector<std::string> labels;        ///< distinct non-NA labels, sorted, ID = index + 1
    /// Parallel to the input gene names; empty = hidden (NA).
    std::vector<std::string> label_of_gene;
    int n_na_genes = 0;
    int n_unlisted_genes = 0;
    int n_absent_map_genes = 0;
};

/// Map each gene name to its segmentation label: a metagene from the map, NA,
/// or the gene's own name when the map does not list it.
GeneLabels build_gene_labels(const std::vector<std::string>& gene_names, const GeneMap& map);

/// What `apply_gene_map()` changed, for the run log.
struct GeneMapSummary {
    int n_map_rows = 0;                 ///< rows in the map file
    int n_original_genes = 0;           ///< distinct genes of the loaded data
    int n_model_labels = 0;             ///< distinct non-NA segmentation labels
    int n_na_genes = 0;                 ///< data genes hidden as NA by the map
    int n_unlisted_genes = 0;           ///< data genes absent from the map (own name kept)
    int n_absent_map_genes = 0;         ///< map rows whose gene is not in the data
    std::int64_t n_na_molecules = 0;    ///< molecules without a segmentation label
};

/// The model's view of a gene table (the data's or a tissue section's): the
/// model label of every original gene.
struct GeneView {
    /// Model gene id (1-based, 0 = NA) of every original gene id; [0] is 0.
    /// Empty: the model sees the original genes.
    std::vector<int> model_of_gene;
    std::vector<std::string> model_genes;   ///< model id m -> model_genes[m - 1]

    bool active() const { return !model_of_gene.empty(); }
    /// Number of model labels of a table of `n_genes` original genes.
    int n_model_genes(int n_genes) const {
        return active() ? static_cast<int>(model_genes.size()) : n_genes;
    }
    /// The model id of an original gene id (0 = NA).
    int model_id(int gene) const {
        if (!active()) return gene;
        return gene > 0 && gene < static_cast<int>(model_of_gene.size())
                   ? model_of_gene[static_cast<std::size_t>(gene)] : 0;
    }
    /// Model ids of per-molecule original ids.
    std::vector<int> apply(const std::vector<int>& genes) const {
        std::vector<int> out(genes.size());
        for (std::size_t i = 0; i < genes.size(); ++i) out[i] = model_id(genes[i]);
        return out;
    }
};

/// The view of a gene table under a map. `gene_counts` (molecules per gene,
/// parallel to `gene_names`) fills `summary` when it is given.
GeneView gene_map_view(const std::vector<std::string>& gene_names,
                       const std::vector<std::int64_t>& gene_counts, const GeneMap& map,
                       GeneMapSummary* summary = nullptr);

/// The run-log lines of a map applied to `n_molecules` molecules: the summary
/// and, when it hides every gene, the geometry-only warning.
void log_gene_map_summary(const GeneMap& map, const GeneMapSummary& summary,
                          std::int64_t n_molecules);

} // namespace baysor
