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
#include <cstdint>
#include <vector>

namespace baysor {

/// Version of the companion binary file written next to a parameters JSON.
inline constexpr int kNcvModelVersion = 1;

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

    /// Neighbourhood size of the NCV vectors (today's
    /// `gene_composition_neighborhood`).
    int spatial_k = 0;
    /// Randomized-index dimensions of the gene embedding (20 today).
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

    /// Colour fit options, as the monolith passes them to
    /// gene_composition_color_embedding_streaming().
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

    /// True when the model can project molecules (a fitted basis and
    /// interpolation with at least two anchors).
    bool usable() const {
        return spatial_k > 0 && gene_emb_t.size() > 0 &&
               interp_anchor_emb.cols() >= 1 && interp_pca_basis.size() > 0;
    }
};

}  // namespace baysor
