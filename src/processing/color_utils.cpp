#include "baysor/processing/color_utils.h"
#include "baysor/utils/strings.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/umap_wrappers.h"
#include "baysor/processing/models/adj_list.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/thread_pool.h"
#include "baysor/processing/utils/stats.h"

#include <Eigen/SVD>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace baysor {

// ============================================================================
// Ladder and sampling helpers
// ============================================================================

int ncv_ladder_level(const std::array<std::int64_t, 8>& counts, std::int64_t target) {
    for (std::size_t t = 0; t < counts.size(); ++t) {
        if (counts[t] >= target) return static_cast<int>(t);
    }
    return static_cast<int>(counts.size()) - 1;
}

std::array<std::int64_t, 8> ncv_ladder_counts(const std::vector<double>& confidence) {
    std::array<std::int64_t, 8> counts{};
    for (double c : confidence) {
        for (std::size_t t = 0; t < counts.size(); ++t) counts[t] += c >= kNcvConfidenceLadder[t];
    }
    return counts;
}

std::vector<std::size_t> even_subsample(std::size_t n, std::int64_t m) {
    std::vector<std::size_t> positions;
    positions.reserve(static_cast<std::size_t>(std::max<std::int64_t>(m, 0)));
    for (std::int64_t i = 0; i < m; ++i) {
        positions.push_back(static_cast<std::size_t>(std::round(
            static_cast<double>(i) * static_cast<double>(n - 1) /
            static_cast<double>(std::max<std::int64_t>(1, m - 1)))));
    }
    return positions;
}

namespace {

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

std::uint64_t double_bits(double v) {
    std::uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

std::uint64_t hash_fields(double x, double y, double z, int gene) {
    std::uint64_t h = splitmix64(double_bits(x));
    h = splitmix64(h ^ double_bits(y));
    h = splitmix64(h ^ double_bits(z));
    h = splitmix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(gene)));
    return h;
}

} // namespace

std::uint64_t ncv_anchor_key(double x, double y, double z, int gene) {
    return hash_fields(x, y, z, gene);
}

NcvAnchorCandidate make_ncv_anchor_candidate(std::int64_t row, double x, double y, double z,
                                             int gene) {
    NcvAnchorCandidate candidate;
    candidate.row = row;
    candidate.x = x;
    candidate.y = y;
    candidate.z = z;
    candidate.gene = gene;
    candidate.key = hash_fields(x, y, z, gene);
    return candidate;
}

bool ncv_anchor_candidate_less(const NcvAnchorCandidate& a, const NcvAnchorCandidate& b) {
    if (a.key != b.key) return a.key < b.key;
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    if (a.z != b.z) return a.z < b.z;
    if (a.gene != b.gene) return a.gene < b.gene;
    return a.row < b.row;
}

NcvAnchorSampler::NcvAnchorSampler(const NcvAnchorGrid& grid, std::int64_t target)
    : grid_(grid), target_(target) {
    if (grid_.n_bins() <= 0 || grid_.n_bins() > 8'000'000) {
        throw std::runtime_error("NCV anchor selection: the anchor grid has " +
                                 std::to_string(grid_.n_bins()) +
                                 " bins; check the piece's bounding box");
    }
    bin_counts_.assign(static_cast<std::size_t>(grid_.n_bins()), 0);
}

void NcvAnchorSampler::count(double x, double y) {
    ++bin_counts_[static_cast<std::size_t>(grid_.bin_of(x, y))];
    ++total_;
}

void NcvAnchorSampler::finish_counts() {
    // At most the target candidates: keep all in one vector (still O(target)).
    if (total_ <= target_) {
        keep_all_ = true;
        all_.reserve(static_cast<std::size_t>(total_));
        bin_counts_ = {};
        return;
    }
    std::int64_t occupied = 0;
    for (std::int64_t c : bin_counts_) {
        if (c > 0) ++occupied;
    }
    per_bin_ = ncv_anchors_per_bin(target_, occupied);
    bins_.assign(static_cast<std::size_t>(grid_.n_bins()), {});
    for (std::size_t b = 0; b < bin_counts_.size(); ++b) {
        if (bin_counts_[b] > 0) {
            bins_[b].reserve(static_cast<std::size_t>(
                std::min<std::int64_t>(per_bin_, bin_counts_[b])));
        }
    }
    bin_counts_ = {};
}

void NcvAnchorSampler::add(const NcvAnchorCandidate& candidate) {
    if (keep_all_) {
        all_.push_back(candidate);
        return;
    }
    std::vector<NcvAnchorCandidate>& bin =
        bins_[static_cast<std::size_t>(grid_.bin_of(candidate.x, candidate.y))];
    if (static_cast<int>(bin.size()) < per_bin_) {
        bin.push_back(candidate);
        std::push_heap(bin.begin(), bin.end(), ncv_anchor_candidate_less);
    } else if (ncv_anchor_candidate_less(candidate, bin.front())) {
        std::pop_heap(bin.begin(), bin.end(), ncv_anchor_candidate_less);
        bin.back() = candidate;
        std::push_heap(bin.begin(), bin.end(), ncv_anchor_candidate_less);
    }
}

std::vector<NcvAnchorCandidate> NcvAnchorSampler::finish() {
    std::vector<NcvAnchorCandidate> selected;
    if (keep_all_) {
        selected = std::move(all_);
    } else {
        for (auto& bin : bins_) {
            if (bin.empty()) continue;
            std::sort(bin.begin(), bin.end(), ncv_anchor_candidate_less);
            selected.insert(selected.end(), bin.begin(), bin.end());
        }
    }
    bins_ = {};
    if (static_cast<std::int64_t>(selected.size()) > target_) {
        std::vector<NcvAnchorCandidate> down;
        down.reserve(static_cast<std::size_t>(target_));
        for (std::size_t p : even_subsample(selected.size(), target_)) {
            down.push_back(selected[p]);
        }
        selected = std::move(down);
    }
    std::sort(selected.begin(), selected.end(), ncv_anchor_candidate_less);
    return selected;
}

// ============================================================================
// LAB → sRGB → hex conversion
// ============================================================================

// Standard LAB → XYZ → linear RGB pipeline
// Reference white: D65 (X=0.95047, Y=1.0, Z=1.08883)

namespace {

inline double srgb_gamma(double c) {
    if (c <= 0.0031308) return 12.92 * c;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

inline int clamp_byte(double v) {
    int b = static_cast<int>(std::round(v * 255.0));
    return std::max(0, std::min(255, b));
}

} // namespace

std::vector<std::uint32_t> embedding_to_rgb(const Eigen::MatrixXd& lab_embedding) {
    const std::int64_t n = static_cast<std::int64_t>(lab_embedding.cols());
    std::vector<std::uint32_t> colors(static_cast<std::size_t>(n));
    parallel_for(0, n, 4096, [&](std::int64_t i) {
        double r = 0.0, g = 0.0, b = 0.0;
        lab_to_linear_rgb(lab_embedding(0, i), lab_embedding(1, i), lab_embedding(2, i), r, g, b);
        const double rgb[3] = {r, g, b};
        std::uint32_t packed = 0;
        for (int c = 0; c < 3; ++c) {
            packed = (packed << 8) |
                     static_cast<std::uint32_t>(clamp_byte(srgb_gamma(rgb[c])));
        }
        colors[static_cast<std::size_t>(i)] = packed;
    });
    return colors;
}

std::vector<std::string> embedding_to_hex(const Eigen::MatrixXd& lab_embedding) {
    const std::vector<std::uint32_t> colors = embedding_to_rgb(lab_embedding);
    std::vector<std::string> hex(colors.size());
    for (std::size_t i = 0; i < colors.size(); ++i) hex[i] = hex_color(colors[i]);
    return hex;
}

// ============================================================================
// The full colours: anchor sample, UMAP interpolation, Lab ranges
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
) {
    const std::int64_t n_mols = static_cast<std::int64_t>(mol_vecs.cols());
    const int level = ncv_ladder_level(ncv_ladder_counts(confidence),
                                       std::min<std::int64_t>(sample_size, n_mols));
    const double chosen_threshold = kNcvConfidenceLadder[static_cast<std::size_t>(level)];
    std::vector<std::int64_t> high_conf_ids;
    for (std::int64_t i = 0; i < n_mols; ++i) {
        if (confidence[static_cast<std::size_t>(i)] >= chosen_threshold) high_conf_ids.push_back(i);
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

LabNormalizationParams fit_lab_normalization_params(
    const Eigen::MatrixXd& embedding,
    double l_min, double l_max, double trim_frac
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
        params.row_q_lo[r] = quantile(std::move(row_vals), trim_frac);
        for (int i = 0; i < n; ++i) {
            work(r, i) = std::max(work(r, i) - params.row_q_lo[r], 0.0);
        }
    }

    std::vector<double> all_vals;
    all_vals.reserve(3 * n);
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < n; ++i)
            all_vals.push_back(work(r, i));
    params.max_val = quantile(std::move(all_vals), 1.0 - trim_frac);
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

Eigen::MatrixXd interpolate_ncv_embedding(
    const NcvInterpolationModel& model,
    const Eigen::MatrixXf& query_vecs
) {
    // One query: the index is built for it.
    const KnnIndex index(model.anchor_pca);
    return interpolate_ncv_embedding(model, index, query_vecs);
}

/// The interpolation and the Lab ranges stored in a colour model.
NcvInterpolationModel interpolation_of(const NcvColorModel& model) {
    NcvInterpolationModel interp;
    interp.sample_mean = model.interp_sample_mean;
    interp.pca_basis = model.interp_pca_basis;
    interp.anchor_pca = model.interp_anchor_pca;
    interp.anchor_emb = model.interp_anchor_emb;
    interp.interp_k = model.interp_k;
    return interp;
}

LabNormalizationParams lab_of(const NcvColorModel& model) {
    LabNormalizationParams lab;
    lab.l_min = model.lab.l_min;
    lab.l_max = model.lab.l_max;
    lab.trim_frac = model.lab.trim_frac;
    lab.row_q_lo = model.lab.row_q_lo;
    lab.max_val = model.lab.max_val;
    return lab;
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
    bool include_report_umap,
    Eigen::MatrixXd* anchor_lab
) {
    NcvColorModel model;
    model.sample_size = sample_size;
    model.seed = seed;
    model.n_pca_dims = n_pca_dims;
    model.graph_k = graph_k;
    model.n_components = static_cast<int>(anchor_vecs.rows());
    const std::size_t n_anchors = static_cast<std::size_t>(anchor_vecs.cols());
    if (n_anchors <= 1 || anchor_confidence.size() != n_anchors ||
        (include_report_umap && anchor_ids.size() != n_anchors)) {
        return model;
    }

    NcvSampleSelection selection = select_ncv_sample_ids(anchor_vecs, anchor_confidence, sample_size);
    model.chosen_threshold = selection.chosen_threshold;
    model.anchor_count = selection.anchor_count;
    if (static_cast<int>(selection.sample_ids.size()) <= 1) return model;

    const int n_sample = static_cast<int>(selection.sample_ids.size());
    spdlog::info(
        "NCV color embedding: selected {} anchors with confidence >= {:.2f}; sampling {} for UMAP fit.",
        selection.anchor_count, selection.chosen_threshold, n_sample
    );
    Eigen::MatrixXf sample_vecs(anchor_vecs.rows(), n_sample);
    for (int i = 0; i < n_sample; ++i) sample_vecs.col(i) = anchor_vecs.col(selection.sample_ids[i]);
    // UMAP with spread 2, which separates the colours better than umappp's 1.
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
    if (anchor_lab) {
        apply_lab_normalization_params(basis_emb, lab_params);
        *anchor_lab = std::move(basis_emb);
    }

    model.interp_k = sample_model.interp_k;
    model.interp_sample_mean = std::move(sample_model.sample_mean);
    model.interp_pca_basis = std::move(sample_model.pca_basis);
    model.interp_anchor_pca = std::move(sample_model.anchor_pca);
    model.interp_anchor_emb = std::move(sample_model.anchor_emb);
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
    const std::vector<std::int64_t>* query_ids,
    const NcvColorSink& sink,
    const NcvVectorSink& vecs_sink,
    int block_size
) {
    const std::int64_t n_query = query_ids ? static_cast<std::int64_t>(query_ids->size())
                                           : static_cast<std::int64_t>(pos_data.cols());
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
            const std::vector<std::uint32_t> fallback(
                static_cast<std::size_t>(std::min(block, n_query - start)), kNcvFallbackColor);
            sink(start, fallback);
        }
        return;
    }

    const NcvInterpolationModel interp = interpolation_of(model);
    const LabNormalizationParams lab = lab_of(model);
    // One block of query molecules at a time: the vectors, the embedding and
    // the colours of a molecule depend only on its own neighbourhood and the
    // fixed model. The anchor index is built once, not once per block.
    const KnnIndex anchor_index(interp.anchor_pca);
    stream_projected_neighborhood_vectors(
        pos_data, genes, model.spatial_k, model.gene_emb_t, n_genes, query_ids,
        model.distance_floor, block_size > 0 ? block_size : knn_block_size(model.spatial_k),
        [&](std::int64_t block_start, const std::vector<std::int64_t>& block_ids,
            const Eigen::MatrixXf& block_vecs) {
            if (vecs_sink) vecs_sink(block_start, block_ids, block_vecs);
            Eigen::MatrixXd emb = interpolate_ncv_embedding(interp, anchor_index, block_vecs);
            apply_lab_normalization_params(emb, lab);
            sink(block_start, embedding_to_rgb(emb));
        }
    );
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
    const NcvInterpolationModel colour = interpolation_of(model);
    const Eigen::Index n_anchor = colour.anchor_emb.cols();
    if (n_anchor <= 1 || model.sample_umap_x.size() != static_cast<std::size_t>(n_anchor) ||
        model.sample_umap_y.size() != static_cast<std::size_t>(n_anchor)) {
        return;
    }
    // The 2D report UMAP of the same anchors places the genes.
    NcvInterpolationModel position = colour;
    position.anchor_emb.resize(2, n_anchor);
    for (Eigen::Index i = 0; i < n_anchor; ++i) {
        position.anchor_emb(0, i) = model.sample_umap_x[static_cast<std::size_t>(i)];
        position.anchor_emb(1, i) = model.sample_umap_y[static_cast<std::size_t>(i)];
    }

    // One point per gene with molecules: the mean of its molecules' vectors,
    // coloured like a molecule with that vector.
    std::vector<int> ids;
    for (std::size_t g = 0; g < n_genes; ++g) {
        if (gene_molecules[g] > 0) ids.push_back(static_cast<int>(g));
    }
    if (ids.empty()) return;
    Eigen::MatrixXf mean_vecs(gene_sum.rows(), static_cast<Eigen::Index>(ids.size()));
    for (std::size_t j = 0; j < ids.size(); ++j) {
        const int g = ids[j];
        mean_vecs.col(static_cast<Eigen::Index>(j)) =
            (gene_sum.col(g) / static_cast<double>(gene_molecules[static_cast<std::size_t>(g)])).cast<float>();
    }
    Eigen::MatrixXd gene_emb = interpolate_ncv_embedding(colour, mean_vecs);
    apply_lab_normalization_params(gene_emb, lab_of(model));
    report.gene_colors = embedding_to_rgb(gene_emb);
    const Eigen::MatrixXd gene_xy = interpolate_ncv_embedding(position, mean_vecs);

    report.gene_ids = std::move(ids);
    report.gene_molecules.resize(report.gene_ids.size());
    report.gene_umap_x.resize(report.gene_ids.size());
    report.gene_umap_y.resize(report.gene_ids.size());
    for (std::size_t j = 0; j < report.gene_ids.size(); ++j) {
        report.gene_molecules[j] = gene_molecules[static_cast<std::size_t>(report.gene_ids[j])];
        report.gene_umap_x[j] = gene_xy(0, static_cast<Eigen::Index>(j));
        report.gene_umap_y[j] = gene_xy(1, static_cast<Eigen::Index>(j));
    }
}

std::vector<std::uint32_t> ncv_full_colors(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    const NcvFullOptions& opts,
    const NcvBasisModel* shared_basis,
    NcvReportEmbedding* report
) {
    const std::int64_t n_mols = static_cast<std::int64_t>(genes.size());
    std::vector<std::uint32_t> colors(static_cast<std::size_t>(n_mols), kNcvFallbackColor);
    if (n_mols == 0 || n_genes <= 0) return colors;

    // The basis: graph clustering's, when its neighbourhood is this one.
    NcvBasisModel own_basis;
    const NcvBasisModel* basis = shared_basis;
    if (basis && (basis->spatial_k != k_neighbors || basis->basis_ids.size() <= 1)) {
        if (basis->spatial_k != k_neighbors && basis->basis_ids.size() > 1) {
            spdlog::info("Ignoring precomputed NCV model because spatial neighborhood k differs "
                         "(model={}, requested={}).", basis->spatial_k, k_neighbors);
        }
        basis = nullptr;
    }
    if (!basis) {
        own_basis = fit_ncv_basis_model(pos_data, genes, n_genes, confidence, k_neighbors,
                                        opts.basis_sample_size, 20);
        if (own_basis.basis_ids.size() <= 1) return colors;
        basis = &own_basis;
    }

    std::vector<double> basis_conf(basis->basis_ids.size());
    for (std::size_t i = 0; i < basis->basis_ids.size(); ++i) {
        basis_conf[i] = confidence[static_cast<std::size_t>(basis->basis_ids[i])];
    }
    NcvColorModel model = finalize_ncv_color_model(
        basis->basis_ids, basis_conf, basis->basis_vecs, opts.sample_size, opts.seed,
        opts.n_pca_dims, opts.graph_k, report != nullptr);
    model.spatial_k = k_neighbors;
    model.distance_floor = basis->distance_floor;
    model.gene_emb_t = basis->gene_emb_t;
    own_basis = NcvBasisModel();
    if (!model.usable()) {
        spdlog::warn("NCV color embedding fallback: insufficient sampled anchors after basis selection.");
        return colors;
    }

    // Every molecule, in blocks; the report sums the vectors per gene.
    const int model_genes = static_cast<int>(model.gene_emb_t.cols());
    Eigen::MatrixXd gene_sum;
    std::vector<std::int64_t> gene_molecules;
    if (report) {
        gene_sum = Eigen::MatrixXd::Zero(model.n_components, model_genes);
        gene_molecules.assign(static_cast<std::size_t>(model_genes), 0);
    }
    project_ncv_colors_streaming(
        model, pos_data, genes, model_genes, nullptr,
        [&](std::int64_t first, const std::vector<std::uint32_t>& block) {
            std::copy(block.begin(), block.end(),
                      colors.begin() + static_cast<std::ptrdiff_t>(first));
        },
        report ? NcvVectorSink([&](std::int64_t, const std::vector<std::int64_t>& ids,
                                   const Eigen::MatrixXf& vecs) {
            for (std::size_t j = 0; j < ids.size(); ++j) {
                const int g = genes[static_cast<std::size_t>(ids[j])] - 1;
                if (g < 0 || g >= model_genes) continue;
                gene_sum.col(g) += vecs.col(static_cast<Eigen::Index>(j)).cast<double>();
                ++gene_molecules[static_cast<std::size_t>(g)];
            }
        }) : NcvVectorSink(),
        /*block_size=*/32768);
    if (report) fill_gene_report_points(model, gene_sum, gene_molecules, *report);
    return colors;
}

std::vector<std::uint32_t> ncv_colors_of_vectors(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    const NcvFullOptions& opts
) {
    const std::int64_t n_mols = static_cast<std::int64_t>(mol_vecs.cols());
    if (n_mols == 0 || mol_vecs.rows() < 3) {
        return std::vector<std::uint32_t>(static_cast<std::size_t>(n_mols), kNcvFallbackColor);
    }
    // Every molecule is an anchor: the model's Lab colours of its anchors are
    // the molecules' colours.
    Eigen::MatrixXd lab;
    const NcvColorModel model = finalize_ncv_color_model(
        {}, confidence, mol_vecs, opts.sample_size, opts.seed, opts.n_pca_dims, opts.graph_k,
        /*include_report_umap=*/false, &lab);
    if (lab.cols() != n_mols) {
        spdlog::warn("NCV color embedding fallback: insufficient anchor molecules after adaptive "
                     "thresholding (threshold={:.2f}, anchors={}).",
                     model.chosen_threshold, model.anchor_count);
        return std::vector<std::uint32_t>(static_cast<std::size_t>(n_mols), kNcvFallbackColor);
    }
    return embedding_to_rgb(lab);
}

NcvBasisModel fit_ncv_basis_model(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size,
    int n_components,
    bool project_basis,
    double known_distance_floor
) {
    NcvBasisModel model;
    model.spatial_k = k_neighbors;
    const std::int64_t n = static_cast<std::int64_t>(confidence.size());
    if (n <= 0) return model;
    const std::int64_t target = std::min<std::int64_t>(basis_sample_size, n);
    if (target <= 0) return model;
    const int dims = static_cast<int>(pos_data.rows());
    const bool has_z = dims > 2 && static_cast<std::int64_t>(pos_data.cols()) == n;
    // The confidence ladder and the candidate box of each level, streamed.
    std::array<std::int64_t, 8> counts{};
    std::array<std::array<double, 4>, 8> boxes{};
    for (auto& b : boxes) b = {std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()};
    for (std::int64_t i = 0; i < n; ++i) {
        const double c = confidence[static_cast<std::size_t>(i)];
        const double x = pos_data(0, static_cast<Eigen::Index>(i));
        const double y = pos_data(1, static_cast<Eigen::Index>(i));
        for (std::size_t t = 0; t < kNcvConfidenceLadder.size(); ++t) {
            if (c < kNcvConfidenceLadder[t]) continue;
            ++counts[t];
            boxes[t][0] = std::min(boxes[t][0], x);
            boxes[t][1] = std::max(boxes[t][1], x);
            boxes[t][2] = std::min(boxes[t][2], y);
            boxes[t][3] = std::max(boxes[t][3], y);
        }
    }
    const int chosen = ncv_ladder_level(counts, target);
    if (counts[static_cast<std::size_t>(chosen)] <= 1) return model;
    const double threshold = kNcvConfidenceLadder[static_cast<std::size_t>(chosen)];
    const auto& cb = boxes[static_cast<std::size_t>(chosen)];
    const NcvAnchorGrid grid(cb[0], cb[1], cb[2], cb[3], target);
    NcvAnchorSampler sampler(grid, target);
    for (std::int64_t i = 0; i < n; ++i) {
        if (confidence[static_cast<std::size_t>(i)] < threshold) continue;
        sampler.count(pos_data(0, static_cast<Eigen::Index>(i)),
                      pos_data(1, static_cast<Eigen::Index>(i)));
    }
    sampler.finish_counts();
    for (std::int64_t i = 0; i < n; ++i) {
        const double c = confidence[static_cast<std::size_t>(i)];
        if (c < threshold) continue;
        const double z = has_z ? pos_data(2, static_cast<Eigen::Index>(i)) : 0.0;
        const int gene = i < static_cast<std::int64_t>(genes.size())
            ? genes[static_cast<std::size_t>(i)] : 0;
        sampler.add(make_ncv_anchor_candidate(
            i, pos_data(0, static_cast<Eigen::Index>(i)),
            pos_data(1, static_cast<Eigen::Index>(i)), z, gene));
    }
    const std::vector<NcvAnchorCandidate> anchors = sampler.finish();
    model.basis_ids.reserve(anchors.size());
    for (const auto& anchor : anchors) model.basis_ids.push_back(anchor.row);
    if (static_cast<std::int64_t>(model.basis_ids.size()) <= 1) return model;

    spdlog::info("NCV basis anchors: selected {} molecules for basis learning.", model.basis_ids.size());
    model.distance_floor = known_distance_floor > 0.0 ? known_distance_floor
                                                      : sampled_distance_floor(pos_data);
    auto anchor_cm = neighborhood_count_matrix_subset(
        pos_data, genes, model.basis_ids, k_neighbors, n_genes, model.distance_floor
    );
    for (int k = 0; k < anchor_cm.outerSize(); ++k) {
        for (Eigen::SparseMatrix<float>::InnerIterator it(anchor_cm, k); it; ++it) {
            it.valueRef() = ncv_log_transform(it.value());
        }
    }

    model.gene_emb_t = estimate_gene_vectors(anchor_cm, n_components, false);
    if (project_basis) model.basis_vecs = dense_times_sparse(model.gene_emb_t, anchor_cm);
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
        nullptr, model.basis.distance_floor
    );
    return model;
}

} // namespace baysor
