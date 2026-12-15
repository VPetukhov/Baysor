#pragma once

#include "baysor/processing/ncv_model.h"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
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

/// Options of the `--ncv-method full` colours.
struct NcvFullOptions {
    int basis_sample_size = 100000;  ///< basis anchors (when no shared basis is given)
    int sample_size = 20000;         ///< anchors of the UMAP fit
    int seed = 42;
    int n_pca_dims = 10;             ///< PCA dimensions of the interpolation's kNN
    int graph_k = 15;                ///< UMAP and interpolation neighbours
};

/// Fit the colour part of the NCV model on already computed anchor vectors:
/// the UMAP of a confidence-ordered sample of the anchors, its interpolation
/// and the Lab ranges of the interpolated anchors. A chunked piece fits it
/// once from anchors of the whole piece; a monolith from its basis anchors.
/// `anchor_ids` (the report's anchor identity) are only read with
/// `include_report_umap`, which also fits the 2D report UMAP. `anchor_lab`
/// (optional) receives the anchors' own Lab colours.
NcvColorModel finalize_ncv_color_model(
    const std::vector<std::int64_t>& anchor_ids,
    const std::vector<double>& anchor_confidence,
    const Eigen::MatrixXf& anchor_vecs,
    int sample_size = 20000,
    int seed = 42,
    int n_pca_dims = 10,
    int graph_k = 15,
    bool include_report_umap = true,
    Eigen::MatrixXd* anchor_lab = nullptr
);

/// LAB (D65 reference white) to linear sRGB, without gamma and clamping. The
/// three components are written through the references: the gamut test calls
/// it for every molecule of every bisection step, so it must inline.
inline void lab_to_linear_rgb(double L, double a, double b, double& r, double& g, double& bl) {
    constexpr double delta = 6.0 / 29.0;
    auto f_inv = [](double t) {
        return t > delta ? t * t * t : 3.0 * delta * delta * (t - 4.0 / 29.0);
    };
    const double fy = (L + 16.0) / 116.0;
    const double fx = a / 500.0 + fy;
    const double fz = fy - b / 200.0;
    const double X = 0.95047 * f_inv(fx);
    const double Y = f_inv(fy);
    const double Z = 1.08883 * f_inv(fz);
    r = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
    g = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z;
    bl = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;
}

/// Convert a 3 x n LAB embedding to packed 0xRRGGBB colours (rows L, a, b),
/// one per column, through the thread pool.
std::vector<std::uint32_t> embedding_to_rgb(const Eigen::MatrixXd& lab_embedding);

/// The `#RRGGBB` strings of an embedding (hex_color of every colour): the
/// seven bytes the `.seg` patch of the chunk runner writes.
std::vector<std::string> embedding_to_hex(const Eigen::MatrixXd& lab_embedding);

/// The colours of a block of query molecules: `first` is the position of the
/// block's first molecule in the query list.
using NcvColorSink =
    std::function<void(std::int64_t first, const std::vector<std::uint32_t>& colors)>;

/// The projected vectors of a block, for callers that accumulate more than
/// colours (the reports sum them per gene). `first` is the position of the
/// block in the query list; `ids` are the query ids of the block.
using NcvVectorSink = std::function<void(std::int64_t first,
                                         const std::vector<std::int64_t>& ids,
                                         const Eigen::MatrixXf& vecs)>;

/// Project the NCV colours of `query_ids` (nullptr: every molecule) with a
/// fitted model, one block of queries at a time, in query order: the vectors
/// use the model's spatial k, gene embedding and distance floor, the colours
/// its interpolation and Lab ranges. Without a usable model every molecule
/// gets the fallback colour. `block_size` 0: knn_block_size(spatial k).
void project_ncv_colors_streaming(
    const NcvColorModel& model,
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<std::int64_t>* query_ids,
    const NcvColorSink& sink,
    const NcvVectorSink& vecs_sink = nullptr,
    int block_size = 0
);

/// One point per gene with at least one molecule, for the report: gene_ids
/// are 0-based indices into the run's gene list; each point is the mean
/// projected NCV vector of the gene's molecules, placed in the 2D report UMAP
/// of the anchors and coloured like a molecule with that vector.
struct NcvReportEmbedding {
    std::vector<int> gene_ids;
    std::vector<std::int64_t> gene_molecules;
    std::vector<double> gene_umap_x;
    std::vector<double> gene_umap_y;
    std::vector<std::uint32_t> gene_colors;  ///< packed 0xRRGGBB
};

/// Fills `report` from `gene_sum` (n_components x n_genes) and
/// `gene_molecules`, summed over the molecules (in a chunked run over every
/// chunk's core molecules), with the colour model of the piece.
void fill_gene_report_points(const NcvColorModel& model,
                             const Eigen::MatrixXd& gene_sum,
                             const std::vector<std::int64_t>& gene_molecules,
                             NcvReportEmbedding& report);

/// The `--ncv-method full` colours of every molecule, in `pos_data` order:
/// the NCV basis (`shared_basis` when it has this `k_neighbors`, the basis of
/// graph clustering; otherwise fitted here), the colour model on its anchors
/// and the projection of every molecule. `report` (optional) receives the
/// gene points.
std::vector<std::uint32_t> ncv_full_colors(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    const NcvFullOptions& opts = {},
    const NcvBasisModel* shared_basis = nullptr,
    NcvReportEmbedding* report = nullptr
);

/// The full colours of molecules whose NCV vectors are given (`segfree`):
/// every molecule is an anchor of the colour model.
std::vector<std::uint32_t> ncv_colors_of_vectors(
    const Eigen::MatrixXf& mol_vecs,
    const std::vector<double>& confidence,
    const NcvFullOptions& opts = {}
);

/// The confidence thresholds of the NCV anchors, tried in order.
inline constexpr std::array<double, 8> kNcvConfidenceLadder = {0.95, 0.90, 0.85, 0.80,
                                                               0.75, 0.70, 0.60, 0.50};

/// The packed "no colour" grey of every NCV fallback path (0xRRGGBB).
inline constexpr std::uint32_t kNcvFallbackColor = 0x808080u;

/// The ladder level of the anchors: the first threshold with at least
/// `target` molecules (`counts[t]` molecules have confidence >=
/// kNcvConfidenceLadder[t]), the last one when none has.
int ncv_ladder_level(const std::array<std::int64_t, 8>& counts, std::int64_t target);

/// The confidence counts of `ncv_ladder_level`, over all molecules.
std::array<std::int64_t, 8> ncv_ladder_counts(const std::vector<double>& confidence);

/// `m` evenly spaced positions round(i (n - 1) / (m - 1)), i < m, of n items.
std::vector<std::size_t> even_subsample(std::size_t n, std::int64_t m);

/// The grid of the spatial-bin anchor selection: about `target` square-ish
/// bins over the box [x_min, x_max] x [y_min, y_max].
struct NcvAnchorGrid {
    double x_min = 0.0, y_min = 0.0, width = 1.0, height = 1.0;
    int nx = 1, ny = 1;
    NcvAnchorGrid(double x_min_, double x_max, double y_min_, double y_max, std::int64_t target)
        : x_min(x_min_), y_min(y_min_), width(std::max(x_max - x_min_, 1.0)),
          height(std::max(y_max - y_min_, 1.0)),
          nx(std::max(1, static_cast<int>(std::round(
                 std::sqrt(static_cast<double>(target) * width / height))))),
          ny(std::max(1, static_cast<int>(std::ceil(static_cast<double>(target) / nx)))) {}
    std::int64_t n_bins() const { return static_cast<std::int64_t>(nx) * ny; }
    std::int64_t bin_of(double x, double y) const {
        const int bx = std::min(nx - 1, std::max(0, static_cast<int>(((x - x_min) / width) * nx)));
        const int by = std::min(ny - 1, std::max(0, static_cast<int>(((y - y_min) / height) * ny)));
        return static_cast<std::int64_t>(by) * nx + bx;
    }
};

/// Per-bin quota of the spatial-bin selection: `target` over the occupied bins.
inline int ncv_anchors_per_bin(std::int64_t target, std::int64_t occupied_bins) {
    return std::max(1, static_cast<int>(std::ceil(
        static_cast<double>(target) / std::max<std::int64_t>(1, occupied_bins))));
}

/// One anchor candidate of the hash-keyed per-bin sample (NCV-OD-2): the
/// hash key and the order use the molecule's fields only, so the sample is
/// order-free, streaming and the same for the monolith and every chunking.
/// `row` is the caller's molecule identity (monolith molecule index or the
/// stored input row).
struct NcvAnchorCandidate {
    std::int64_t row = 0;
    double x = 0.0, y = 0.0, z = 0.0;
    int gene = 0;
    std::uint64_t key = 0;
};

std::uint64_t ncv_anchor_key(double x, double y, double z, int gene);
NcvAnchorCandidate make_ncv_anchor_candidate(std::int64_t row, double x, double y, double z,
                                             int gene);
/// The candidate's identity for matching an anchor to its stored row.
inline std::uint64_t ncv_anchor_identity(const NcvAnchorCandidate& candidate) {
    return candidate.key ^ static_cast<std::uint64_t>(candidate.row);
}

/// The order of two candidates: the hash key, then the fields (a collision
/// breaker), then the row for exact duplicates.
bool ncv_anchor_candidate_less(const NcvAnchorCandidate& a, const NcvAnchorCandidate& b);

/// The streaming hash-keyed per-bin anchor sample (NCV-OD-2). First count the
/// candidates per bin (`count`), derive the per-bin quota from the occupied
/// bins (`finish_counts`), then stream the candidates again and keep the
/// `per_bin` smallest-ordered candidates of each bin (`add`). `finish` sorts
/// each bin, concatenates the bins in grid order, evens down to `target` when
/// needed and returns the anchors in canonical candidate order. Memory is
/// O(target), never O(candidates).
class NcvAnchorSampler {
public:
    NcvAnchorSampler(const NcvAnchorGrid& grid, std::int64_t target);
    void count(double x, double y);
    void finish_counts();
    void add(const NcvAnchorCandidate& candidate);
    std::vector<NcvAnchorCandidate> finish();

private:
    NcvAnchorGrid grid_;
    std::int64_t target_ = 0;
    std::int64_t total_ = 0;
    bool keep_all_ = false;
    int per_bin_ = 1;
    std::vector<std::int64_t> bin_counts_;
    std::vector<NcvAnchorCandidate> all_;
    std::vector<std::vector<NcvAnchorCandidate>> bins_;
};

NcvBasisModel fit_ncv_basis_model(
    const Eigen::MatrixXd& pos_data,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int k_neighbors,
    int basis_sample_size = 100000,
    int n_components = 20,
    /// Also project the basis anchors (basis_vecs); the fast colours only
    /// read the gene vectors.
    bool project_basis = true,
    /// A floor already computed by the same sampled rule (fast colours share
    /// the floor and calibration sample's kNN pass); <= 0 computes it here.
    double known_distance_floor = -1.0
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

} // namespace baysor
