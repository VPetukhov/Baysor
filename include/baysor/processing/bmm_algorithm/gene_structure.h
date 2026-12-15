#pragma once

// Gene co-occurrence and gene-structure embedding: the two functions that read
// the molecule graph, declared apart from color_utils.h so that the NCV and
// report code that does not build a graph does not compile molecule_graph.h.

#include "baysor/processing/models/molecule_graph.h"

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace baysor {

/// Pairwise gene spatial co-occurrence matrix from the molecule adjacency graph.
/// Returns n_genes x n_genes matrix normalized by sqrt of sum weights.
Eigen::MatrixXd pairwise_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph& adj_list,
    double confidence_threshold = 0.95
);

/// 2D UMAP embedding of genes based on spatial co-occurrence.
struct GeneStructureEmbedding {
    std::vector<double> x;
    std::vector<double> y;
    std::vector<std::string> gene_names;
    std::vector<double> marker_sizes;  // log(molecule_count) per gene
};

GeneStructureEmbedding estimate_gene_structure_embedding(
    const std::vector<int>& genes,
    const std::vector<std::string>& gene_names,
    const std::vector<double>& confidence,
    const MoleculeGraph& adj_list,
    int seed = 42
);

} // namespace baysor
