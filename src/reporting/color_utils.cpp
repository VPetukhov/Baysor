#include "baysor/reporting/color_utils.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/umap_wrappers.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/thread_pool.h"

#include <Eigen/SVD>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <cstdio>

namespace baysor {

static constexpr const char* NCV_FALLBACK_COLOR = "#808080";

// ============================================================================
// Quantile helper (for internal use)
// ============================================================================

/// Quantile of a sorted copy; the vector can be per molecule (a colour
/// statistic), so the index is 64-bit.
static double quantile_vec(const std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    const std::int64_t n = static_cast<std::int64_t>(s.size());
    const double idx = p * static_cast<double>(n - 1);
    const std::int64_t lo = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::floor(idx)), 0, n - 1);
    const std::int64_t hi = std::min(lo + 1, n - 1);
    const double frac = idx - static_cast<double>(lo);
    return s[static_cast<std::size_t>(lo)] * (1.0 - frac) +
           s[static_cast<std::size_t>(hi)] * frac;
}

// ============================================================================
// normalize_embedding_to_lab_range
// ============================================================================

void normalize_embedding_to_lab_range(
    Eigen::MatrixXd& embedding,
    double l_min, double l_max,
    double trim_frac,
    bool log_colors
) {
    int n = static_cast<int>(embedding.cols());
    if (n == 0) return;

    // Per-row: subtract quantile(row, trim_frac), clamp to 0
    for (int r = 0; r < 3; ++r) {
        std::vector<double> row_vals(n);
        for (int i = 0; i < n; ++i) row_vals[i] = embedding(r, i);
        double q_lo = quantile_vec(row_vals, trim_frac);
        for (int i = 0; i < n; ++i) {
            embedding(r, i) = std::max(embedding(r, i) - q_lo, 0.0);
        }
    }

    // Global max quantile
    std::vector<double> all_vals;
    all_vals.reserve(3 * n);
    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < n; ++i) {
            all_vals.push_back(embedding(r, i));
        }
    }
    double max_val = quantile_vec(all_vals, 1.0 - trim_frac);
    if (max_val > 0) {
        embedding /= max_val;
    }
    embedding = embedding.cwiseMin(1.0);

    if (log_colors) {
        // Compute global 5th percentile
        all_vals.clear();
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < n; ++i) {
                all_vals.push_back(embedding(r, i));
            }
        }
        double q05 = std::max(quantile_vec(all_vals, 0.05), 1e-3);
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < n; ++i) {
                embedding(r, i) = std::log10(embedding(r, i) + q05);
            }
        }
        // Per-row normalize to [0, 1]
        for (int r = 0; r < 3; ++r) {
            double mn = embedding.row(r).minCoeff();
            embedding.row(r).array() -= mn;
            double mx = embedding.row(r).maxCoeff();
            if (mx > 0) embedding.row(r) /= mx;
        }
    }

    // L channel: scale to [l_min, l_max]
    embedding.row(0) *= (l_max - l_min);
    embedding.row(0).array() += l_min;

    // a, b channels: scale to [-100, 100]
    embedding.row(1).array() -= 0.5;
    embedding.row(1) *= 200.0;
    embedding.row(2).array() -= 0.5;
    embedding.row(2) *= 200.0;
}

// ============================================================================
// LAB → sRGB → hex conversion
// ============================================================================

// Standard LAB → XYZ → linear RGB → sRGB pipeline
// Reference white: D65 (X=0.95047, Y=1.0, Z=1.08883)

static inline double lab_f_inv(double t) {
    constexpr double delta = 6.0 / 29.0;
    if (t > delta) return t * t * t;
    return 3.0 * delta * delta * (t - 4.0 / 29.0);
}

static inline double srgb_gamma(double c) {
    if (c <= 0.0031308) return 12.92 * c;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

static inline int clamp_byte(double v) {
    int b = static_cast<int>(std::round(v * 255.0));
    return std::max(0, std::min(255, b));
}

static std::string lab_to_hex(double L, double a, double b) {
    // LAB → XYZ
    double fy = (L + 16.0) / 116.0;
    double fx = a / 500.0 + fy;
    double fz = fy - b / 200.0;

    double X = 0.95047 * lab_f_inv(fx);
    double Y = 1.00000 * lab_f_inv(fy);
    double Z = 1.08883 * lab_f_inv(fz);

    // XYZ → linear RGB (sRGB D65)
    double rlin =  3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
    double glin = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z;
    double blin =  0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;

    // Linear RGB → sRGB with gamma
    int R = clamp_byte(srgb_gamma(rlin));
    int G = clamp_byte(srgb_gamma(glin));
    int B = clamp_byte(srgb_gamma(blin));

    char buf[8];
    std::snprintf(buf, sizeof(buf), "#%02X%02X%02X", R, G, B);
    return std::string(buf);
}

std::vector<std::string> embedding_to_hex(const Eigen::MatrixXd& lab_embedding) {
    // All molecules of a run can be here (the monolith's fast colours): the
    // count is 64-bit, like every other molecule count of the pipeline.
    const std::size_t n = static_cast<std::size_t>(lab_embedding.cols());
    std::vector<std::string> colors(n);
    for (std::size_t i = 0; i < n; ++i) {
        colors[i] = lab_to_hex(lab_embedding(0, static_cast<Eigen::Index>(i)),
                               lab_embedding(1, static_cast<Eigen::Index>(i)),
                               lab_embedding(2, static_cast<Eigen::Index>(i)));
    }
    return colors;
}

// ============================================================================
// gene_composition_color_embedding (UMAP-based)
// ============================================================================

namespace {

struct NcvSampleSelection {
    std::vector<std::int64_t> sample_ids;
    double chosen_threshold = 0.95;
    int anchor_count = 0;
};

struct LabNormalizationParams {
    double l_min = 10.0;
    double l_max = 90.0;
    double trim_frac = 0.0125;
    std::array<double, 3> row_q_lo{0.0, 0.0, 0.0};
    double max_val = 1.0;
};

struct NcvInterpolationModel {
    Eigen::VectorXf sample_mean;
    Eigen::MatrixXf pca_basis;
    Eigen::MatrixXd anchor_pca;
    Eigen::MatrixXd anchor_emb;
    int interp_k = 5;
};

NcvSampleSelection select_ncv_sample_ids(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    int sample_size
);

LabNormalizationParams fit_lab_normalization_params(
    const Eigen::MatrixXd& embedding,
    double l_min,
    double l_max,
    double trim_frac
);

void apply_lab_normalization_params(
    Eigen::MatrixXd& embedding,
    const LabNormalizationParams& params
);

NcvInterpolationModel fit_ncv_interpolation_model(
    const Eigen::MatrixXf& anchor_vecs,
    const Eigen::MatrixXd& anchor_emb,
    int n_pca_dims,
    int graph_k
);

Eigen::MatrixXd interpolate_ncv_embedding(
    const NcvInterpolationModel& model,
    const Eigen::MatrixXf& query_vecs
);

/// The same with a chunk's anchor index, so that the block loop of a chunk
/// builds the KD-tree over the anchors once instead of once per block.
Eigen::MatrixXd interpolate_ncv_embedding(
    const NcvInterpolationModel& model,
    const KnnIndex& anchor_index,
    const Eigen::MatrixXf& query_vecs
);

/// One point per gene with at least one molecule: the mean of the gene's
/// projected NCV vectors, placed and coloured like the molecules.
static void fill_gene_points(
    NcvReportEmbedding& result,
    const NcvInterpolationModel& color_model,
    const NcvInterpolationModel& position_model,
    const LabNormalizationParams& lab_params,
    const Eigen::MatrixXd& gene_sum,
    const std::vector<std::int64_t>& gene_molecules,
    int n_genes
);

static void fill_colors_from_projected_vectors(
    NcvReportEmbedding& result,
    const Eigen::MatrixXf& basis_vecs,
    const std::vector<std::int64_t>& basis_ids,
    const std::vector<double>& basis_conf,
    const Eigen::MatrixXf* all_mol_vecs,
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    const Eigen::MatrixXf& gene_emb_t,
    int n_genes,
    int k_neighbors,
    double dist_floor,
    int sample_size,
    int seed,
    int n_pca_dims,
    int graph_k,
    bool include_report_umap
) {
    NcvSampleSelection selection = select_ncv_sample_ids(basis_vecs, basis_conf, sample_size);
    result.chosen_threshold = selection.chosen_threshold;
    result.anchor_count = selection.anchor_count;
    if (static_cast<int>(selection.sample_ids.size()) <= 1) {
        spdlog::warn("NCV color embedding fallback: insufficient sampled anchors after basis selection.");
        return;
    }

    const int n_sample = static_cast<int>(selection.sample_ids.size());
    spdlog::info(
        "NCV color embedding: selected {} anchors with confidence >= {:.2f}; sampling {} for UMAP fit.",
        selection.anchor_count, selection.chosen_threshold, n_sample
    );

    Eigen::MatrixXf sample_vecs(basis_vecs.rows(), n_sample);
    for (int i = 0; i < n_sample; ++i) sample_vecs.col(i) = basis_vecs.col(selection.sample_ids[i]);
    Eigen::MatrixXd sample_vecs_d = sample_vecs.cast<double>();
    Eigen::MatrixXd sample_emb = umap_embed(sample_vecs_d, 3, graph_k, 200, seed, 2.0);
    Eigen::MatrixXd sample_umap2d;

    if (include_report_umap) {
        sample_umap2d = umap_embed(sample_vecs_d, 2, graph_k, 200, seed, 2.0);
        result.sample_ids.resize(n_sample);
        result.sample_umap_x.resize(n_sample);
        result.sample_umap_y.resize(n_sample);
        for (int i = 0; i < n_sample; ++i) {
            result.sample_ids[i] = basis_ids[selection.sample_ids[i]];
            result.sample_umap_x[i] = sample_umap2d(0, i);
            result.sample_umap_y[i] = sample_umap2d(1, i);
        }
    }

    NcvInterpolationModel sample_model = fit_ncv_interpolation_model(
        sample_vecs, sample_emb, n_pca_dims, graph_k
    );
    // One anchor index for every block below (see KnnIndex).
    const KnnIndex sample_index(sample_model.anchor_pca);
    Eigen::MatrixXd basis_emb = interpolate_ncv_embedding(sample_model, sample_index, basis_vecs);
    LabNormalizationParams lab_params = fit_lab_normalization_params(basis_emb, 10.0, 90.0, 0.0125);

    // Per-gene accumulation during the same pass that projects and colours
    // every molecule. One mean vector per gene is cheap even for a whole
    // transcriptome panel; the gene points are only built for reports.
    Eigen::MatrixXd gene_sum;
    std::vector<std::int64_t> gene_molecules;
    NcvInterpolationModel gene_position_model;
    bool has_gene_position_model = false;
    if (include_report_umap) {
        gene_sum = Eigen::MatrixXd::Zero(basis_vecs.rows(), std::max(0, n_genes));
        gene_molecules.assign(static_cast<size_t>(std::max(0, n_genes)), std::int64_t{0});
        gene_position_model = sample_model;
        gene_position_model.anchor_emb = sample_umap2d;
        has_gene_position_model = true;
    }
    auto add_gene_vectors = [&](const std::vector<std::int64_t>& ids, const Eigen::MatrixXf& vecs) {
        if (!include_report_umap) return;
        for (size_t j = 0; j < ids.size(); ++j) {
            const std::int64_t id = ids[j];
            if (id < 0 || id >= static_cast<std::int64_t>(genes.size())) continue;
            const int g = genes[static_cast<size_t>(id)] - 1;
            if (g < 0 || g >= n_genes) continue;
            gene_sum.col(g) += vecs.col(static_cast<Eigen::Index>(j)).cast<double>();
            ++gene_molecules[static_cast<size_t>(g)];
        }
    };
    auto finish_genes = [&]() {
        if (!include_report_umap || !has_gene_position_model) return;
        fill_gene_points(result, sample_model, gene_position_model, lab_params,
                         gene_sum, gene_molecules, n_genes);
    };

    if (all_mol_vecs) {
        // Column positions and counts are molecule counts: 64-bit.
        constexpr std::int64_t block_size = 32768;
        const std::int64_t n_cols = static_cast<std::int64_t>(all_mol_vecs->cols());
        for (std::int64_t block_start = 0; block_start < n_cols; block_start += block_size) {
            const int block_n = static_cast<int>(
                std::min<std::int64_t>(block_size, n_cols - block_start));
            Eigen::MatrixXf block_vecs = all_mol_vecs->middleCols(block_start, block_n);
            Eigen::MatrixXd block_emb =
                interpolate_ncv_embedding(sample_model, sample_index, block_vecs);
            apply_lab_normalization_params(block_emb, lab_params);
            auto block_colors = embedding_to_hex(block_emb);
            for (int i = 0; i < block_n; ++i) {
                result.colors[static_cast<std::size_t>(block_start + i)] =
                    block_colors[static_cast<std::size_t>(i)];
            }
            if (include_report_umap) {
                std::vector<std::int64_t> ids(static_cast<size_t>(block_n));
                std::iota(ids.begin(), ids.end(), static_cast<std::int64_t>(block_start));
                add_gene_vectors(ids, block_vecs);
            }
        }
        finish_genes();
        return;
    }

    stream_projected_neighborhood_vectors(
        pos_data, genes, k_neighbors, gene_emb_t, n_genes, nullptr, nullptr,
        true, true, dist_floor, true, 32768,
        [&](std::int64_t, const std::vector<std::int64_t>& block_query_ids,
            const Eigen::MatrixXf& block_vecs) {
            Eigen::MatrixXd block_emb =
                interpolate_ncv_embedding(sample_model, sample_index, block_vecs);
            apply_lab_normalization_params(block_emb, lab_params);
            auto block_colors = embedding_to_hex(block_emb);
            for (size_t i = 0; i < block_query_ids.size(); ++i) {
                result.colors[static_cast<std::size_t>(block_query_ids[i])] = block_colors[i];
            }
            add_gene_vectors(block_query_ids, block_vecs);
        }
    );
    finish_genes();
}

NcvSampleSelection select_ncv_sample_ids(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    int sample_size
) {
    const std::int64_t n_mols = static_cast<std::int64_t>(mol_vecs.cols());
    const int min_anchor_count = static_cast<int>(std::min<std::int64_t>(sample_size, n_mols));
    const std::array<double, 8> threshold_ladder = {0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50};

    std::vector<std::int64_t> high_conf_ids;
    double chosen_threshold = threshold_ladder.front();
    for (double thr : threshold_ladder) {
        high_conf_ids.clear();
        high_conf_ids.reserve(static_cast<std::size_t>(n_mols));
        for (std::int64_t i = 0; i < n_mols; ++i) {
            if (confidence[static_cast<std::size_t>(i)] >= thr) high_conf_ids.push_back(i);
        }
        chosen_threshold = thr;
        if (static_cast<std::int64_t>(high_conf_ids.size()) >= min_anchor_count) {
            break;
        }
    }

    if (static_cast<std::int64_t>(high_conf_ids.size()) < sample_size) {
        sample_size = static_cast<int>(high_conf_ids.size());
    }

    NcvSampleSelection result;
    result.chosen_threshold = chosen_threshold;
    result.anchor_count = static_cast<int>(high_conf_ids.size());
    if (sample_size <= 1) return result;

    const std::int64_t hc = static_cast<std::int64_t>(high_conf_ids.size());
    std::vector<std::pair<float, std::int64_t>> sum_ids(static_cast<std::size_t>(hc));
    for (std::int64_t i = 0; i < hc; ++i) {
        float s = mol_vecs.col(high_conf_ids[static_cast<std::size_t>(i)]).sum();
        sum_ids[static_cast<std::size_t>(i)] = {s, high_conf_ids[static_cast<std::size_t>(i)]};
    }
    std::sort(sum_ids.begin(), sum_ids.end());
    for (std::int64_t i = 0; i < hc; ++i) {
        high_conf_ids[static_cast<std::size_t>(i)] = sum_ids[static_cast<std::size_t>(i)].second;
    }

    result.sample_ids.reserve(static_cast<std::size_t>(sample_size));
    for (int i = 0; i < sample_size; ++i) {
        const std::int64_t idx = static_cast<std::int64_t>(
            std::round(static_cast<double>(i) * static_cast<double>(hc - 1) /
                       static_cast<double>(sample_size - 1)));
        result.sample_ids.push_back(high_conf_ids[static_cast<std::size_t>(idx)]);
    }
    return result;
}

NcvReportEmbedding compute_ncv_embedding(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    int sample_size,
    int seed,
    int n_pca_dims,
    int graph_k,
    bool include_report_umap
) {
    const int n_components = static_cast<int>(mol_vecs.rows());
    const std::int64_t n_mols = static_cast<std::int64_t>(mol_vecs.cols());

    NcvReportEmbedding result;
    result.colors.assign(static_cast<std::size_t>(n_mols), NCV_FALLBACK_COLOR);

    if (n_mols == 0 || n_components < 3) {
        return result;
    }

    NcvSampleSelection selection = select_ncv_sample_ids(mol_vecs, confidence, sample_size);
    result.chosen_threshold = selection.chosen_threshold;
    result.anchor_count = selection.anchor_count;
    result.sample_ids = selection.sample_ids;
    sample_size = static_cast<int>(selection.sample_ids.size());

    // Large runs can legitimately have no molecules above the hard 0.95
    // confidence cutoff historically used for NCV-color anchor selection. In that case
    // segmentation is still valid, but the UMAP fit/interpolation path below
    // would hit divisions by (sample_size - 1) and invalid KNN sizes.
    if (sample_size <= 1) {
        spdlog::warn( // GCOVR_EXCL_LINE: gcov artifact
            "NCV color embedding fallback: insufficient anchor molecules after adaptive thresholding "
            "(max_conf={:.4f}, threshold={:.2f}, anchors={}, sample_size={}).",
            confidence.empty() ? 0.0 : *std::max_element(confidence.begin(), confidence.end()),
            selection.chosen_threshold,
            selection.anchor_count,
            sample_size
        );
        return result;
    }

    spdlog::info(
        "NCV color embedding: selected {} anchors with confidence >= {:.2f}; sampling {} for UMAP fit.",
        selection.anchor_count, selection.chosen_threshold, sample_size
    );

    // Build float sample matrix (n_components x sample_size) — no cast needed.
    Eigen::MatrixXf sample_mat(n_components, sample_size);
    for (int i = 0; i < sample_size; ++i)
        sample_mat.col(i) = mol_vecs.col(selection.sample_ids[i]);

    // UMAP fit: use spread=2.0 to match Julia's UmapFit defaults, which produce
    // better colour separation than the umappp default of spread=1.0.
    Eigen::MatrixXd sample_mat_d = sample_mat.cast<double>();
    Eigen::MatrixXd sample_emb = umap_embed(sample_mat_d, 3,
        /*n_neighbors=*/graph_k, /*n_epochs=*/200, seed, /*spread=*/2.0);

    if (include_report_umap) {
        Eigen::MatrixXd sample_umap2d = umap_embed(sample_mat_d, 2,
            /*n_neighbors=*/graph_k, /*n_epochs=*/200, seed, /*spread=*/2.0);
        result.sample_umap_x.resize(sample_size);
        result.sample_umap_y.resize(sample_size);
        for (int i = 0; i < sample_size; ++i) {
            result.sample_umap_x[i] = sample_umap2d(0, i);
            result.sample_umap_y[i] = sample_umap2d(1, i);
        }
    }

    // PCA-reduce sample from n_components → n_pca dimensions before building the
    // interpolation KNN index.  In 20D the VPtree degenerates to exhaustive search
    // (curse of dimensionality), making interpolation O(N_mols × N_sample).
    // In 3D the VPtree search is O(log N_sample), giving a ~1000× speedup.
    // The first few PCs capture the dominant variance in gene-expression space,
    // so neighbour quality changes are minimal for colour interpolation.
    Eigen::VectorXf sample_mean = sample_mat.rowwise().mean();
    Eigen::MatrixXf sample_centered = sample_mat.colwise() - sample_mean;

    // Thin U of (n_components × sample_size): columns are principal components,
    // at most min(n_components, sample_size) of them.
    Eigen::BDCSVD<Eigen::MatrixXf> svd(sample_centered, Eigen::ComputeThinU);
    const int n_pca = std::min({n_pca_dims, n_components, sample_size});
    Eigen::MatrixXf pca_basis = svd.matrixU().leftCols(n_pca);  // n_components × n_pca

    // Project sample to PCA space: n_pca × sample_size
    Eigen::MatrixXf sample_pca =
        (pca_basis.transpose() * sample_centered).eval();

    // Project all molecules to PCA space: n_pca × n_mols
    Eigen::MatrixXd all_pca =
        (pca_basis.transpose() * (mol_vecs.colwise() - sample_mean))
        .cast<double>();

    // KNN in PCA-3D space: nanoflann KD-tree via knn_parallel (already parallel).
    // tree = sample_pca (n_pca × sample_size), query = all_pca (n_pca × n_mols).
    // At least one neighbour, or the interpolation weights below sum to zero.
    int k_interp = std::max(1, std::min(graph_k, sample_size - 1));
    auto knn = knn_parallel(sample_pca.cast<double>(), all_pca, k_interp);

    // Weighted interpolation of UMAP coordinates.
    Eigen::MatrixXd emb(3, n_mols);
    constexpr double dist_offset = 1e-10;

    parallel_for_static(0, static_cast<std::int64_t>(n_mols), [&](std::int64_t i) {
        double w_sum = 0.0;
        Eigen::Vector3d weighted = Eigen::Vector3d::Zero();
        const int* nn_indices = knn.idx_row(i);
        const double* nn_distances = knn.dist_row(i);
        for (int j = 0; j < knn.k; ++j) {
            double w = 1.0 / (nn_distances[j] + dist_offset);
            weighted += w * sample_emb.col(nn_indices[j]);
            w_sum    += w;
        }
        emb.col(i) = weighted / w_sum;
    });

    normalize_embedding_to_lab_range(emb);
    result.colors = embedding_to_hex(emb);
    return result;
}

LabNormalizationParams fit_lab_normalization_params(
    const Eigen::MatrixXd& embedding,
    double l_min = 10.0, double l_max = 90.0,
    double trim_frac = 0.0125
) {
    LabNormalizationParams params;
    params.l_min = l_min;
    params.l_max = l_max;
    params.trim_frac = trim_frac;

    const int n = static_cast<int>(embedding.cols());
    if (n == 0) return params;

    Eigen::MatrixXd work = embedding;
    for (int r = 0; r < 3; ++r) {
        std::vector<double> row_vals(n);
        for (int i = 0; i < n; ++i) row_vals[i] = work(r, i);
        params.row_q_lo[r] = quantile_vec(row_vals, trim_frac);
        for (int i = 0; i < n; ++i) {
            work(r, i) = std::max(work(r, i) - params.row_q_lo[r], 0.0);
        }
    }

    std::vector<double> all_vals;
    all_vals.reserve(3 * n);
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < n; ++i)
            all_vals.push_back(work(r, i));
    params.max_val = quantile_vec(all_vals, 1.0 - trim_frac);
    if (params.max_val <= 0.0) params.max_val = 1.0;

    return params;
}

void apply_lab_normalization_params(Eigen::MatrixXd& embedding, const LabNormalizationParams& params) {
    const int n = static_cast<int>(embedding.cols());
    if (n == 0) return;

    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < n; ++i) {
            embedding(r, i) = std::max(embedding(r, i) - params.row_q_lo[r], 0.0);
        }
    }

    embedding /= params.max_val;
    embedding = embedding.cwiseMin(1.0);

    embedding.row(0) *= (params.l_max - params.l_min);
    embedding.row(0).array() += params.l_min;
    embedding.row(1).array() -= 0.5;
    embedding.row(1) *= 200.0;
    embedding.row(2).array() -= 0.5;
    embedding.row(2) *= 200.0;
}

/// Picks the basis anchors. The candidate list holds one molecule ID per
/// high-confidence molecule, so it uses the run's molecule-ID type; the
/// returned list (at most basis_sample_size entries) is always 64-bit.
template<class IdxT>
std::vector<std::int64_t> select_basis_anchor_ids(
    const Eigen::MatrixXd& pos_data,
    const std::vector<double>& confidence,
    int basis_sample_size
) {
    const std::int64_t n = static_cast<std::int64_t>(confidence.size());
    basis_sample_size = static_cast<int>(std::min<std::int64_t>(basis_sample_size, n));
    const std::array<double, 8> threshold_ladder = {0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50};
    std::vector<IdxT> candidates;
    double chosen_threshold = threshold_ladder.front();
    for (double thr : threshold_ladder) {
        candidates.clear();
        candidates.reserve(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            if (confidence[static_cast<std::size_t>(i)] >= thr) {
                candidates.push_back(static_cast<IdxT>(i));
            }
        }
        chosen_threshold = thr;
        if (static_cast<std::int64_t>(candidates.size()) >= basis_sample_size) break;
    }
    (void)chosen_threshold;
    if (static_cast<std::int64_t>(candidates.size()) <= basis_sample_size) {
        return std::vector<std::int64_t>(candidates.begin(), candidates.end());
    }

    double xmin = std::numeric_limits<double>::infinity();
    double xmax = -std::numeric_limits<double>::infinity();
    double ymin = std::numeric_limits<double>::infinity();
    double ymax = -std::numeric_limits<double>::infinity();
    for (IdxT idx : candidates) {
        xmin = std::min(xmin, pos_data(0, idx));
        xmax = std::max(xmax, pos_data(0, idx));
        ymin = std::min(ymin, pos_data(1, idx));
        ymax = std::max(ymax, pos_data(1, idx));
    }
    const double width = std::max(xmax - xmin, 1.0);
    const double height = std::max(ymax - ymin, 1.0);
    int nx = std::max(1, static_cast<int>(std::round(std::sqrt(basis_sample_size * width / height))));
    int ny = std::max(1, static_cast<int>(std::ceil(static_cast<double>(basis_sample_size) / nx)));
    std::vector<std::vector<IdxT>> bins(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny));
    for (IdxT idx : candidates) {
        int bx = std::min(nx - 1, std::max(0, static_cast<int>(((pos_data(0, idx) - xmin) / width) * nx)));
        int by = std::min(ny - 1, std::max(0, static_cast<int>(((pos_data(1, idx) - ymin) / height) * ny)));
        bins[static_cast<std::size_t>(by) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(bx)]
            .push_back(idx);
    }
    int occupied = 0;
    for (const auto& bin : bins) if (!bin.empty()) occupied++;
    int per_bin = std::max(1, static_cast<int>(std::ceil(static_cast<double>(basis_sample_size) / std::max(1, occupied))));
    std::vector<IdxT> selected;
    selected.reserve(static_cast<std::size_t>(basis_sample_size + per_bin));
    for (const auto& bin : bins) {
        if (bin.empty()) continue;
        if (static_cast<int>(bin.size()) <= per_bin) {
            selected.insert(selected.end(), bin.begin(), bin.end());
        } else {
            for (int i = 0; i < per_bin; ++i) {
                int idx = static_cast<int>(std::round(
                    static_cast<double>(i) * (bin.size() - 1) / std::max(1, per_bin - 1)));
                selected.push_back(bin[static_cast<std::size_t>(idx)]);
            }
        }
    }
    if (static_cast<std::int64_t>(selected.size()) <= basis_sample_size) {
        return std::vector<std::int64_t>(selected.begin(), selected.end());
    }
    std::vector<std::int64_t> downsampled;
    downsampled.reserve(static_cast<std::size_t>(basis_sample_size));
    for (int i = 0; i < basis_sample_size; ++i) {
        int idx = static_cast<int>(std::round(
            static_cast<double>(i) * (selected.size() - 1) / std::max(1, basis_sample_size - 1)));
        downsampled.push_back(static_cast<std::int64_t>(selected[static_cast<std::size_t>(idx)]));
    }
    return downsampled;
}

NcvInterpolationModel fit_ncv_interpolation_model(
    const Eigen::MatrixXf& anchor_vecs,
    const Eigen::MatrixXd& anchor_emb,
    int n_pca_dims,
    int graph_k
) {
    const int n_components = static_cast<int>(anchor_vecs.rows());
    const int n_anchors = static_cast<int>(anchor_vecs.cols());
    // Thin U has only min(n_components, n_anchors) columns.
    const int n_pca = std::min({n_pca_dims, n_components, n_anchors});
    NcvInterpolationModel model;
    model.sample_mean = anchor_vecs.rowwise().mean();
    Eigen::MatrixXf centered = anchor_vecs.colwise() - model.sample_mean;
    Eigen::BDCSVD<Eigen::MatrixXf> svd(centered, Eigen::ComputeThinU);
    model.pca_basis = svd.matrixU().leftCols(n_pca);
    model.anchor_pca = (model.pca_basis.transpose() * centered).cast<double>();
    model.anchor_emb = anchor_emb;
    model.interp_k = std::max(1, graph_k);
    return model;
}

Eigen::MatrixXd interpolate_ncv_embedding(
    const NcvInterpolationModel& model,
    const Eigen::MatrixXf& query_vecs
) {
    // One query: the index is built for it (the streaming paths build one per
    // chunk instead, see the overload below).
    const KnnIndex index(model.anchor_pca);
    return interpolate_ncv_embedding(model, index, query_vecs);
}

Eigen::MatrixXd interpolate_ncv_embedding(
    const NcvInterpolationModel& model,
    const KnnIndex& anchor_index,
    const Eigen::MatrixXf& query_vecs
) {
    const int n_query = static_cast<int>(query_vecs.cols());
    const int n_out = static_cast<int>(model.anchor_emb.rows());
    if (n_query == 0 || n_out == 0) return Eigen::MatrixXd(n_out, 0);
    Eigen::MatrixXd query_pca =
        (model.pca_basis.transpose() * (query_vecs.colwise() - model.sample_mean)).cast<double>();
    int k_interp = std::min(model.interp_k, static_cast<int>(model.anchor_pca.cols()) - 1);
    if (k_interp < 1) k_interp = 1;
    auto knn = anchor_index.knn(query_pca, k_interp);
    Eigen::MatrixXd emb(n_out, n_query);
    constexpr double dist_offset = 1e-10;
    parallel_for_static(0, static_cast<std::int64_t>(n_query), [&](std::int64_t i) {
        double w_sum = 0.0;
        Eigen::VectorXd weighted = Eigen::VectorXd::Zero(n_out);
        const auto* nn_indices = knn.idx_row(i);
        const double* nn_distances = knn.dist_row(i);
        for (int j = 0; j < knn.k; ++j) {
            double w = 1.0 / (nn_distances[j] + dist_offset);
            weighted += w * model.anchor_emb.col(nn_indices[j]);
            w_sum += w;
        }
        emb.col(i) = weighted / w_sum;
    });
    return emb;
}

// Place and colour one point per gene from the mean projected NCV vector.
// Uses the same interpolation model and LAB normalization as the molecule
// colours, so a gene dot has the colour its molecules get in that space.
static void fill_gene_points(
    NcvReportEmbedding& result,
    const NcvInterpolationModel& color_model,
    const NcvInterpolationModel& position_model,
    const LabNormalizationParams& lab_params,
    const Eigen::MatrixXd& gene_sum,
    const std::vector<std::int64_t>& gene_molecules,
    int n_genes
) {
    std::vector<int> ids;
    ids.reserve(static_cast<size_t>(std::max(0, n_genes)));
    for (int g = 0; g < n_genes; ++g) {
        if (gene_molecules[static_cast<size_t>(g)] > 0) ids.push_back(g);
    }
    if (ids.empty()) return;

    Eigen::MatrixXf mean_vecs(gene_sum.rows(), static_cast<Eigen::Index>(ids.size()));
    for (size_t j = 0; j < ids.size(); ++j) {
        const int g = ids[j];
        mean_vecs.col(static_cast<Eigen::Index>(j)) =
            (gene_sum.col(g) / static_cast<double>(gene_molecules[static_cast<size_t>(g)])).cast<float>();
    }

    Eigen::MatrixXd gene_emb = interpolate_ncv_embedding(color_model, mean_vecs);
    apply_lab_normalization_params(gene_emb, lab_params);
    std::vector<std::string> gene_colors = embedding_to_hex(gene_emb);
    Eigen::MatrixXd gene_xy = interpolate_ncv_embedding(position_model, mean_vecs);

    result.gene_ids = std::move(ids);
    result.gene_molecules.resize(result.gene_ids.size());
    result.gene_umap_x.resize(result.gene_ids.size());
    result.gene_umap_y.resize(result.gene_ids.size());
    result.gene_colors = std::move(gene_colors);
    for (size_t j = 0; j < result.gene_ids.size(); ++j) {
        result.gene_molecules[j] = gene_molecules[static_cast<size_t>(result.gene_ids[j])];
        result.gene_umap_x[j] = gene_xy(0, static_cast<Eigen::Index>(j));
        result.gene_umap_y[j] = gene_xy(1, static_cast<Eigen::Index>(j));
    }
}

NcvReportEmbedding compute_ncv_embedding_streaming(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size,
    int sample_size,
    int seed,
    int n_pca_dims,
    int graph_k,
    bool include_report_umap,
    const NcvProjectedModel* precomputed_model
) {
    const std::int64_t n_mols = static_cast<std::int64_t>(genes.size());
    NcvReportEmbedding result;
    result.colors.assign(static_cast<std::size_t>(n_mols), NCV_FALLBACK_COLOR);
    if (n_mols == 0 || n_genes <= 0) return result;

    if (precomputed_model &&
        precomputed_model->basis.spatial_k == k_neighbors &&
        static_cast<int>(precomputed_model->basis.basis_ids.size()) > 1) {
        std::vector<double> basis_conf(precomputed_model->basis.basis_ids.size());
        for (size_t i = 0; i < precomputed_model->basis.basis_ids.size(); ++i) {
            basis_conf[i] = confidence[precomputed_model->basis.basis_ids[i]];
        }
        fill_colors_from_projected_vectors(
            result,
            precomputed_model->basis.basis_vecs,
            precomputed_model->basis.basis_ids,
            basis_conf,
            precomputed_model->mol_vecs.cols() == n_mols ? &precomputed_model->mol_vecs : nullptr,
            pos_data,
            genes,
            precomputed_model->basis.gene_emb_t,
            n_genes,
            k_neighbors,
            precomputed_model->basis.distance_floor,
            sample_size,
            seed,
            n_pca_dims,
            graph_k,
            include_report_umap
        );
        return result;
    }
    if (precomputed_model &&
        precomputed_model->basis.spatial_k != k_neighbors &&
        static_cast<int>(precomputed_model->basis.basis_ids.size()) > 1) {
        spdlog::info(
            "Ignoring precomputed NCV model because spatial neighborhood k differs "
            "(model={}, requested={}).",
            precomputed_model->basis.spatial_k, k_neighbors
        );
    }

    auto basis_model = fit_ncv_basis_model(
        pos_data, genes, n_genes, confidence, k_neighbors, basis_sample_size, 20
    );
    if (static_cast<int>(basis_model.basis_ids.size()) <= 1) return result;

    std::vector<double> basis_conf(basis_model.basis_ids.size());
    for (size_t i = 0; i < basis_model.basis_ids.size(); ++i) basis_conf[i] = confidence[basis_model.basis_ids[i]];
    fill_colors_from_projected_vectors(
        result,
        basis_model.basis_vecs,
        basis_model.basis_ids,
        basis_conf,
        nullptr,
        pos_data,
        genes,
        basis_model.gene_emb_t,
        n_genes,
        k_neighbors,
        basis_model.distance_floor,
        sample_size,
        seed,
        n_pca_dims,
        graph_k,
        include_report_umap
    );

    return result;
}

} // namespace

NcvColorModel finalize_ncv_color_model(
    const std::vector<std::int64_t>& anchor_ids,
    const std::vector<double>& anchor_confidence,
    const Eigen::MatrixXf& anchor_vecs,
    int sample_size,
    int seed,
    int n_pca_dims,
    int graph_k,
    bool include_report_umap
) {
    NcvColorModel model;
    model.anchor_ids = anchor_ids;
    model.anchor_confidence = anchor_confidence;
    model.basis_vecs = anchor_vecs;
    model.sample_size = sample_size;
    model.seed = seed;
    model.n_pca_dims = n_pca_dims;
    model.graph_k = graph_k;
    model.n_components = static_cast<int>(anchor_vecs.rows());
    if (anchor_ids.size() <= 1 || anchor_vecs.cols() != static_cast<Eigen::Index>(anchor_ids.size()) ||
        anchor_confidence.size() != anchor_ids.size()) {
        return model;
    }

    NcvSampleSelection selection = select_ncv_sample_ids(anchor_vecs, anchor_confidence, sample_size);
    model.chosen_threshold = selection.chosen_threshold;
    model.anchor_count = selection.anchor_count;
    if (static_cast<int>(selection.sample_ids.size()) <= 1) return model;

    const int n_sample = static_cast<int>(selection.sample_ids.size());
    Eigen::MatrixXf sample_vecs(anchor_vecs.rows(), n_sample);
    for (int i = 0; i < n_sample; ++i) sample_vecs.col(i) = anchor_vecs.col(selection.sample_ids[i]);
    Eigen::MatrixXd sample_vecs_d = sample_vecs.cast<double>();
    Eigen::MatrixXd sample_emb = umap_embed(sample_vecs_d, 3, graph_k, 200, seed, 2.0);

    if (include_report_umap) {
        Eigen::MatrixXd sample_umap2d = umap_embed(sample_vecs_d, 2, graph_k, 200, seed, 2.0);
        model.sample_ids.resize(static_cast<std::size_t>(n_sample));
        model.sample_umap_x.resize(static_cast<std::size_t>(n_sample));
        model.sample_umap_y.resize(static_cast<std::size_t>(n_sample));
        for (int i = 0; i < n_sample; ++i) {
            model.sample_ids[static_cast<std::size_t>(i)] =
                anchor_ids[static_cast<std::size_t>(selection.sample_ids[i])];
            model.sample_umap_x[static_cast<std::size_t>(i)] = sample_umap2d(0, i);
            model.sample_umap_y[static_cast<std::size_t>(i)] = sample_umap2d(1, i);
        }
    }

    NcvInterpolationModel sample_model = fit_ncv_interpolation_model(
        sample_vecs, sample_emb, n_pca_dims, graph_k
    );
    Eigen::MatrixXd basis_emb = interpolate_ncv_embedding(sample_model, anchor_vecs);
    LabNormalizationParams lab_params = fit_lab_normalization_params(
        basis_emb, 10.0, 90.0, 0.0125
    );

    model.interp_k = sample_model.interp_k;
    model.interp_sample_mean = sample_model.sample_mean;
    model.interp_pca_basis = sample_model.pca_basis;
    model.interp_anchor_pca = sample_model.anchor_pca;
    model.interp_anchor_emb = sample_model.anchor_emb;
    model.lab.l_min = lab_params.l_min;
    model.lab.l_max = lab_params.l_max;
    model.lab.trim_frac = lab_params.trim_frac;
    model.lab.row_q_lo = lab_params.row_q_lo;
    model.lab.max_val = lab_params.max_val;
    return model;
}

void project_ncv_colors_streaming(
    const NcvColorModel& model,
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<std::int64_t>& query_ids,
    const NcvColorSink& sink,
    const NcvVectorSink& vecs_sink
) {
    const std::int64_t n_query = static_cast<std::int64_t>(query_ids.size());
    if (n_query == 0) return;
    if (!model.usable() || n_genes <= 0 || model.gene_emb_t.cols() != n_genes) {
        if (!model.usable()) {
            spdlog::warn("NCV color projection: the piece has no usable NCV colour model.");
        } else {
            spdlog::warn("NCV color projection: the model has {} genes, this chunk has {}.",
                         model.gene_emb_t.cols(), n_genes);
        }
        constexpr std::int64_t block = 32768;
        for (std::int64_t start = 0; start < n_query; start += block) {
            const std::vector<std::string> fallback(
                static_cast<std::size_t>(std::min(block, n_query - start)), NCV_FALLBACK_COLOR);
            sink(start, fallback);
        }
        return;
    }

    NcvInterpolationModel interp;
    interp.sample_mean = model.interp_sample_mean;
    interp.pca_basis = model.interp_pca_basis;
    interp.anchor_pca = model.interp_anchor_pca;
    interp.anchor_emb = model.interp_anchor_emb;
    interp.interp_k = model.interp_k;

    LabNormalizationParams lab;
    lab.l_min = model.lab.l_min;
    lab.l_max = model.lab.l_max;
    lab.trim_frac = model.lab.trim_frac;
    lab.row_q_lo = model.lab.row_q_lo;
    lab.max_val = model.lab.max_val;

    // One block of query molecules at a time: the vectors, the embedding and
    // the colours of a molecule depend only on its own neighbourhood and the
    // fixed model, so the blocks give the colours of a whole-chunk projection.
    // The anchor index is built once for the chunk, not once per block.
    const KnnIndex anchor_index(interp.anchor_pca);
    stream_projected_neighborhood_vectors(
        pos_data, genes, model.spatial_k, model.gene_emb_t, n_genes, &query_ids,
        nullptr, /*normalize_by_dist=*/true, /*normalize=*/true,
        model.distance_floor, /*log_transform=*/true, knn_block_size(model.spatial_k),
        [&](std::int64_t block_start, const std::vector<std::int64_t>& block_ids,
            const Eigen::MatrixXf& block_vecs) {
            if (vecs_sink) vecs_sink(block_start, block_ids, block_vecs);
            Eigen::MatrixXd emb = interpolate_ncv_embedding(interp, anchor_index, block_vecs);
            apply_lab_normalization_params(emb, lab);
            sink(block_start, embedding_to_hex(emb));
        }
    );
}

std::vector<std::string> project_ncv_colors(
    const NcvColorModel& model,
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<std::int64_t>& query_ids
) {
    std::vector<std::string> colors(query_ids.size(), NCV_FALLBACK_COLOR);
    project_ncv_colors_streaming(
        model, pos_data, genes, n_genes, query_ids,
        [&](std::int64_t first, const std::vector<std::string>& block) {
            std::copy(block.begin(), block.end(),
                      colors.begin() + static_cast<std::ptrdiff_t>(first));
        });
    return colors;
}

void fill_gene_report_points(const NcvColorModel& model,
                             const Eigen::MatrixXd& gene_sum,
                             const std::vector<std::int64_t>& gene_molecules,
                             NcvReportEmbedding& report) {
    const std::size_t n_genes = gene_molecules.size();
    if (!model.usable() || gene_sum.rows() != model.n_components ||
        gene_sum.cols() != static_cast<Eigen::Index>(n_genes)) {
        return;
    }
    NcvInterpolationModel colour;
    colour.sample_mean = model.interp_sample_mean;
    colour.pca_basis = model.interp_pca_basis;
    colour.anchor_pca = model.interp_anchor_pca;
    colour.anchor_emb = model.interp_anchor_emb;
    colour.interp_k = model.interp_k;
    const Eigen::Index n_anchor = colour.anchor_emb.cols();
    if (n_anchor <= 1 || model.sample_umap_x.size() != static_cast<std::size_t>(n_anchor) ||
        model.sample_umap_y.size() != static_cast<std::size_t>(n_anchor)) {
        return;
    }
    NcvInterpolationModel position = colour;
    position.anchor_emb.resize(2, n_anchor);
    for (Eigen::Index i = 0; i < n_anchor; ++i) {
        position.anchor_emb(0, i) = model.sample_umap_x[static_cast<std::size_t>(i)];
        position.anchor_emb(1, i) = model.sample_umap_y[static_cast<std::size_t>(i)];
    }
    LabNormalizationParams lab;
    lab.l_min = model.lab.l_min;
    lab.l_max = model.lab.l_max;
    lab.trim_frac = model.lab.trim_frac;
    lab.row_q_lo = model.lab.row_q_lo;
    lab.max_val = model.lab.max_val;
    fill_gene_points(report, colour, position, lab, gene_sum, gene_molecules,
                     static_cast<int>(n_genes));
}

std::vector<std::string> gene_composition_color_embedding(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    int sample_size,
    int seed,
    int n_pca_dims,
    int graph_k
) {
    return compute_ncv_embedding(mol_vecs, confidence, sample_size, seed, n_pca_dims, graph_k, false).colors;
}

NcvReportEmbedding gene_composition_report_embedding(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    int sample_size,
    int seed,
    int n_pca_dims,
    int graph_k
) {
    return compute_ncv_embedding(mol_vecs, confidence, sample_size, seed, n_pca_dims, graph_k, true);
}

NcvBasisModel fit_ncv_basis_model(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size,
    int n_components,
    bool project_basis
) {
    NcvBasisModel model;
    model.spatial_k = k_neighbors;
    // One dispatch on the molecule-ID type (the candidate list is O(n)).
    if (use_wide_molecule_ids(static_cast<std::int64_t>(confidence.size()))) {
        model.basis_ids = select_basis_anchor_ids<WideMoleculeIndex>(
            pos_data, confidence, basis_sample_size);
    } else {
        model.basis_ids = select_basis_anchor_ids<NarrowMoleculeIndex>(
            pos_data, confidence, basis_sample_size);
    }
    if (static_cast<std::int64_t>(model.basis_ids.size()) <= 1) return model;

    spdlog::info("NCV basis anchors: selected {} molecules for basis learning.", model.basis_ids.size());
    model.distance_floor = neighborhood_distance_floor(pos_data);
    auto anchor_cm = neighborhood_count_matrix_subset(
        pos_data, genes, model.basis_ids, k_neighbors, n_genes, nullptr, true, true, model.distance_floor
    );
    for (int k = 0; k < anchor_cm.outerSize(); ++k) {
        for (Eigen::SparseMatrix<float>::InnerIterator it(anchor_cm, k); it; ++it) {
            it.valueRef() = static_cast<float>(std::log(it.value() * 10000.0f + 1e-5f));
        }
    }

    model.gene_emb_t = estimate_gene_vectors(anchor_cm, genes, n_components, "ri", false);
    if (project_basis) model.basis_vecs = project_gene_vectors(model.gene_emb_t, anchor_cm);
    return model;
}

NcvProjectedModel fit_ncv_projected_model(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size,
    int n_components,
    bool include_full_projection
) {
    NcvProjectedModel model;
    model.basis = fit_ncv_basis_model(
        pos_data, genes, n_genes, confidence, k_neighbors, basis_sample_size, n_components
    );
    if (!include_full_projection || model.basis.gene_emb_t.cols() == 0) return model;

    model.mol_vecs = project_neighborhood_vectors(
        pos_data, genes, k_neighbors, model.basis.gene_emb_t, n_genes,
        nullptr, nullptr, true, true, model.basis.distance_floor, true
    );
    return model;
}

std::vector<std::string> gene_composition_color_embedding_streaming(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size,
    int sample_size,
    int seed,
    int n_pca_dims,
    int graph_k,
    const NcvProjectedModel* precomputed_model
) {
    return compute_ncv_embedding_streaming(
        pos_data, genes, n_genes, confidence, k_neighbors,
        basis_sample_size, sample_size, seed, n_pca_dims, graph_k, false, precomputed_model
    ).colors;
}

NcvReportEmbedding gene_composition_report_embedding_streaming(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size,
    int sample_size,
    int seed,
    int n_pca_dims,
    int graph_k,
    const NcvProjectedModel* precomputed_model
) {
    return compute_ncv_embedding_streaming(
        pos_data, genes, n_genes, confidence, k_neighbors,
        basis_sample_size, sample_size, seed, n_pca_dims, graph_k, true, precomputed_model
    );
}

} // namespace baysor
