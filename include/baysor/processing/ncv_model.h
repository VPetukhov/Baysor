#pragma once

// The NCV colour model of a tissue piece: the anchor basis, the UMAP
// interpolation fitted on its anchors, the LAB normalisation and the report
// anchors. A chunked piece fits it once from anchors sampled over the whole
// piece (fit_chunk_ncv_model()) and every chunk projects its core molecules
// with it (project_ncv_colors()); a monolith run uses the same structures for
// its own fit.
//
// The struct is plain data so that GlobalParams can store it in the piece's
// parameters (global-params-<component>.json plus the companion .ncv.bin).

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace baysor {

/// The log transform of the neighbourhood count matrix behind every NCV
/// vector: a count per 10,000 neighbourhood pairs, plus a small floor.
inline float ncv_log_transform(float value) {
    return std::log(value * 10000.0f + 1e-5f);
}

/// Format version of the NCV model stored with a piece's parameters.
inline constexpr int kNcvModelVersion = 2;

/// The LAB normalisation of `fit_lab_normalization_params` /
/// `apply_lab_normalization_params`, stored so that a chunk applies the
/// piece's ranges instead of fitting its own.
struct NcvLabParams {
    double l_min = 10.0;
    double l_max = 90.0;
    double trim_frac = 0.0125;
    bool log_colors = false;
    std::array<double, 3> row_q_lo{0.0, 0.0, 0.0};
    double max_val = 1.0;
    double q05 = 1e-3;
    std::array<double, 3> log_row_min{0.0, 0.0, 0.0};
    std::array<double, 3> log_row_scale{1.0, 1.0, 1.0};
};

/// Everything a run needs to turn neighbourhood composition vectors into the
/// piece's colours. `anchor_ids` are stable per-molecule keys (the input row
/// is not unique in every format, so the key hashes the row, coordinates and
/// gene), in the order of the columns of `anchor_confidence`, `basis_vecs`
/// and the fitting order. `sample_ids` are the input rows of the sampled
/// anchors (what the HTML dataset report maps into the molecule table).
struct NcvColorModel {
    int version = kNcvModelVersion;

    /// Neighbourhood size of the NCV vectors (`gene_composition_neighborhood`).
    int spatial_k = 0;
    /// Randomized-index dimensions of the gene embedding.
    int n_components = 0;
    /// Distance floor of the neighbourhood weights, the median closest
    /// non-zero distance of the piece's core molecules.
    double distance_floor = -1.0;

    /// Basis anchors and their vectors (`n_components` x `anchor_ids.size()`).
    std::vector<std::int64_t> anchor_ids;
    std::vector<double> anchor_confidence;
    /// Gene embedding (`n_components` x genes); column j is gene id j + 1.
    Eigen::MatrixXf gene_emb_t;
    Eigen::MatrixXf basis_vecs;

    /// Colour fit options (NcvFullOptions).
    int sample_size = 20000;
    int seed = 42;
    int n_pca_dims = 10;
    int graph_k = 15;
    /// The confidence threshold and candidate count of the anchor selection.
    double chosen_threshold = 0.95;
    int anchor_count = 0;

    /// The sampled anchors of the UMAP fit, as input row numbers (the report's
    /// molecule-table ids; a row can repeat across input tiles), and their 2D
    /// report embedding (what the HTML dataset report shows).
    std::vector<std::int64_t> sample_ids;
    std::vector<double> sample_umap_x;
    std::vector<double> sample_umap_y;

    /// The interpolation of the UMAP coordinates: anchors in PCA space, their
    /// 3D UMAP coordinates and the labels of the last projection.
    int interp_k = 5;
    Eigen::VectorXf interp_sample_mean;
    Eigen::MatrixXf interp_pca_basis;
    Eigen::MatrixXd interp_anchor_pca;
    Eigen::MatrixXd interp_anchor_emb;
    NcvLabParams lab;

    /// The fast colours of a chunked piece (--ncv-method fast): the gene
    /// coordinates (3 x genes, a UMAP or PCA of the gene vectors), which genes
    /// they hold, the calibrated number of averaging rounds, and the piece's
    /// calibrated spreads. The averaging itself runs per chunk (over core +
    /// halo); the Lab map is fitted once over the piece after the chunks'
    /// averaged coordinates are written (see chunk_ncv.h). `gene_emb_t` holds
    /// the fast gene vectors (k_g = spatial_k).
    bool fast = false;
    Eigen::MatrixXf fast_gene_coords;
    Eigen::Vector3f fast_gene_fallback = Eigen::Vector3f::Zero();
    std::vector<char> fast_gene_used;
    int fast_gene_used_count = 0;
    bool fast_gene_pca = false;
    int fast_rounds = 0;
    double fast_target_spread = 0.0;
    double fast_graph_spread = 0.0;
    std::int64_t fast_calibration_molecules = 0;

    /// True when the model can project molecules (a fitted basis and
    /// interpolation with at least two anchors), or average them with the
    /// fast colours (gene vectors and gene coordinates).
    bool usable() const {
        if (fast) {
            return spatial_k > 0 && gene_emb_t.size() > 0 && fast_gene_coords.cols() > 0 &&
                   static_cast<Eigen::Index>(fast_gene_used.size()) == fast_gene_coords.cols();
        }
        return spatial_k > 0 && gene_emb_t.size() > 0 &&
               interp_anchor_emb.cols() >= 1 && interp_pca_basis.size() > 0;
    }
};

}  // namespace baysor
