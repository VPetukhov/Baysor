#pragma once

#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/models/molecule_graph.h"
#include "baysor/processing/ncv_model.h"

#include <Eigen/Dense>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace baysor {

struct NcvBasisModel {
    /// Molecule IDs of the basis anchors (at most --cluster-basis-sample-size
    /// entries, but the IDs themselves are molecule IDs: 64-bit).
    std::vector<std::int64_t> basis_ids;
    int spatial_k = 0;
    double distance_floor = -1.0;
    Eigen::MatrixXf gene_emb_t;
    Eigen::MatrixXf basis_vecs;
};

struct NcvProjectedModel {
    NcvBasisModel basis;
    Eigen::MatrixXf mol_vecs;
};

/// Fit the colour part of the NCV model (today's UMAP fit) on already
/// computed anchor vectors. This is the piece-wide model a chunked run stores:
/// the basis is fitted once from anchors of the whole piece, then this turns
/// its vectors into the projection every chunk applies to its core molecules.
/// `anchor_ids` are input row numbers (the report's anchor identity).
NcvColorModel finalize_ncv_color_model(
    const std::vector<std::int64_t>& anchor_ids,
    const std::vector<double>& anchor_confidence,
    const Eigen::MatrixXf& anchor_vecs,
    int sample_size = 20000,
    int seed = 42,
    int n_pca_dims = 10,
    int graph_k = 15,
    bool include_report_umap = true
);

/// The colours of a block of query molecules: `first` is the position of the
/// block's first molecule in the query list.
using NcvColorSink =
    std::function<void(std::int64_t first, const std::vector<std::string>& colors)>;

/// The projected vectors of a block, for callers that accumulate more than
/// colours (the chunked report sums them per gene). `first` is the position of
/// the block in the query list; `ids` are the query ids of the block.
using NcvVectorSink = std::function<void(std::int64_t first,
                                         const std::vector<std::int64_t>& ids,
                                         const Eigen::MatrixXf& vecs)>;

/// project_ncv_colors() a block of query molecules at a time: the memory is
/// one block's vectors and colours, not the whole query set's. The blocks
/// arrive in query order and hold the same colours as project_ncv_colors().
void project_ncv_colors_streaming(
    const NcvColorModel& model,
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<std::int64_t>& query_ids,
    const NcvColorSink& sink,
    const NcvVectorSink& vecs_sink = nullptr
);

/// Project the NCV colours of `query_ids` with a fitted model. The vectors use
/// the model's spatial k, gene embedding and distance floor; the colours use
/// its interpolation and LAB ranges. Returns one hex colour per query id, in
/// query order, and the fallback colour when the model is not usable.
std::vector<std::string> project_ncv_colors(
    const NcvColorModel& model,
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<std::int64_t>& query_ids
);

/// Normalize a 3 x N embedding to LAB color range.
/// Matches Julia's normalize_embedding_to_lab_range!
void normalize_embedding_to_lab_range(
    Eigen::MatrixXd& embedding,
    double l_min = 10.0, double l_max = 90.0,
    double trim_frac = 0.0125,
    bool log_colors = false
);

/// Convert a 3 x N LAB embedding to hex color strings.
/// Row 0 = L, Row 1 = a, Row 2 = b.
std::vector<std::string> embedding_to_hex(const Eigen::MatrixXd& lab_embedding);

/// UMAP-based color embedding: fit 3-component UMAP on high-confidence sample,
/// interpolate all molecules, normalize to LAB, return hex colors.
/// mol_vecs: n_components x n_molecules matrix (float; kept sparse-friendly).
/// confidence: per-molecule confidence (for selecting the sample).
/// n_pca_dims: number of PCA dimensions used for the KNN lookup during
///   interpolation. Higher values preserve more cell-type structure at the
///   cost of slightly slower KD-tree queries (sweet spot: 10–15).
std::vector<std::string> gene_composition_color_embedding(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    int sample_size = 20000,
    int seed = 42,
    int n_pca_dims = 10,
    int graph_k = 15
);

/// Report-oriented NCV embedding diagnostics.
/// sample_ids indexes the anchor molecules used to fit the NCV embedding.
/// sample_umap_* stores a 2D UMAP of those same anchors for report visualization.
struct NcvReportEmbedding {
    std::vector<std::string> colors;
    std::vector<std::int64_t> sample_ids;
    std::vector<double> sample_umap_x;
    std::vector<double> sample_umap_y;
    double chosen_threshold = 0.95;
    int anchor_count = 0;

    // One point per gene with at least one molecule after the input filters.
    // gene_ids are 0-based indices into the run's gene list. Each point is the
    // mean projected NCV vector of the gene's molecules, placed in the same 2D
    // UMAP as the report anchors (the model that colours non-sample molecules)
    // and coloured through the same LAB normalization as those molecules.
    std::vector<int> gene_ids;
    std::vector<std::int64_t> gene_molecules;
    std::vector<double> gene_umap_x;
    std::vector<double> gene_umap_y;
    std::vector<std::string> gene_colors;
};

/// One point per gene of a *chunked* run: `gene_sum` (n_components x n_genes)
/// and `gene_molecules` are summed over every chunk's core molecules by the
/// chunk runner; `model` is the piece's shared NCV colour model. Places and
/// colours the genes exactly as the monolith's reporting pass does (the same
/// interpolation, LAB ranges and 2D report UMAP), so a one-chunk piece gets
/// the monolith's dots. Fills the gene_* fields of `report`; the anchor fields
/// stay untouched.
void fill_gene_report_points(const NcvColorModel& model,
                             const Eigen::MatrixXd& gene_sum,
                             const std::vector<std::int64_t>& gene_molecules,
                             NcvReportEmbedding& report);

/// UMAP-based color embedding with extra diagnostics for `run --plot`.
/// This computes the same NCV colors as gene_composition_color_embedding, plus
/// a 2D UMAP on the sampled anchor molecules for report visualization.
NcvReportEmbedding gene_composition_report_embedding(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    int sample_size = 20000,
    int seed = 42,
    int n_pca_dims = 10,
    int graph_k = 15
);

NcvBasisModel fit_ncv_basis_model(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size = 100000,
    int n_components = 20
);

NcvProjectedModel fit_ncv_projected_model(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size = 100000,
    int n_components = 20,
    bool include_full_projection = true
);

std::vector<std::string> gene_composition_color_embedding_streaming(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size = 100000,
    int sample_size = 20000,
    int seed = 42,
    int n_pca_dims = 10,
    int graph_k = 15,
    const NcvProjectedModel* precomputed_model = nullptr
);

NcvReportEmbedding gene_composition_report_embedding_streaming(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size = 100000,
    int sample_size = 20000,
    int seed = 42,
    int n_pca_dims = 10,
    int graph_k = 15,
    const NcvProjectedModel* precomputed_model = nullptr
);

/// Pairwise gene spatial co-occurrence matrix from the molecule adjacency graph.
/// Returns n_genes x n_genes matrix normalized by sqrt of sum weights.
template<class IdxT = NarrowMoleculeIndex>
Eigen::MatrixXd pairwise_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    double confidence_threshold = 0.95
);

template<class IdxT = NarrowMoleculeIndex>
Eigen::MatrixXd pairwise_gene_spatial_cor(
    const std::vector<int>& genes,
    const std::vector<double>& confidence,
    const AdjList<IdxT>& adj_list,
    double confidence_threshold = 0.95
) {
    return pairwise_gene_spatial_cor<IdxT>(
        genes, confidence, MoleculeGraph<IdxT>::view(adj_list), confidence_threshold);
}

/// 2D UMAP embedding of genes based on spatial co-occurrence.
struct GeneStructureEmbedding {
    std::vector<double> x;
    std::vector<double> y;
    std::vector<std::string> gene_names;
    std::vector<double> marker_sizes;  // log(molecule_count) per gene
};

template<class IdxT = NarrowMoleculeIndex>
GeneStructureEmbedding estimate_gene_structure_embedding(
    const std::vector<int>& genes,
    const std::vector<std::string>& gene_names,
    const std::vector<double>& confidence,
    const MoleculeGraph<IdxT>& adj_list,
    int seed = 42
);

template<class IdxT = NarrowMoleculeIndex>
GeneStructureEmbedding estimate_gene_structure_embedding(
    const std::vector<int>& genes,
    const std::vector<std::string>& gene_names,
    const std::vector<double>& confidence,
    const AdjList<IdxT>& adj_list,
    int seed = 42
) {
    return estimate_gene_structure_embedding<IdxT>(
        genes, gene_names, confidence, MoleculeGraph<IdxT>::view(adj_list), seed);
}

extern template Eigen::MatrixXd pairwise_gene_spatial_cor<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<NarrowMoleculeIndex>&, double);
extern template Eigen::MatrixXd pairwise_gene_spatial_cor<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<double>&,
    const MoleculeGraph<WideMoleculeIndex>&, double);
extern template GeneStructureEmbedding estimate_gene_structure_embedding<NarrowMoleculeIndex>(
    const std::vector<int>&, const std::vector<std::string>&, const std::vector<double>&,
    const MoleculeGraph<NarrowMoleculeIndex>&, int);
extern template GeneStructureEmbedding estimate_gene_structure_embedding<WideMoleculeIndex>(
    const std::vector<int>&, const std::vector<std::string>&, const std::vector<double>&,
    const MoleculeGraph<WideMoleculeIndex>&, int);

} // namespace baysor
