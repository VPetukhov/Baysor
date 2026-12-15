#pragma once

// Fast NCV colours (`--ncv-method fast`, the default of `run` and `preview`).
//
// Every gene gets one 3-D coordinate (UMAP of its L2-normalised NCV gene
// vector, PCA for panels below 100 genes); every molecule starts at the
// coordinate of its gene and takes T rounds of weighted averaging over the
// molecule graph. T is calibrated per dataset so that the spatial spread of
// the averaging matches the NCV k-neighbourhood of `--ncv-method full`. The
// averaged coordinates are centred on the middle of their cloud, rotated in
// the a-b plane to fit sRGB and mapped with one shared scale to Lab; no
// molecule UMAP and no per-molecule neighbour search.

#include "baysor/processing/models/molecule_graph.h"
#include "baysor/processing/color_utils.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace baysor {

/// Panels with fewer used genes embed the gene vectors with PCA, not UMAP.
inline constexpr int kFastNcvMinUmapGenes = 100;
/// Upper bound of the calibrated number of averaging rounds.
inline constexpr int kFastNcvMaxRounds = 100;
/// Molecules whose spread is compared during the calibration.
inline constexpr int kFastNcvCalibrationSample = 20000;
/// Molecules the fast colours' Lab map is fitted on (an even sample of the
/// piece's core rows, monolith and chunked alike).
inline constexpr std::int64_t kFastNcvLabSample = 2000000;
/// Pair budget of the gene-vector fit: anchors x k_g. At k_g = 400 this is
/// 25,000 anchors; at k_g = 100, 100,000 anchors.
inline constexpr std::int64_t kFastNcvBasisPairs = 10000000;

/// Basis anchors of the fast gene-vector fit: the pair budget over the gene
/// neighbourhood `gene_k`, at least `gene_k` and at most all molecules.
inline int fast_ncv_basis_anchors(std::int64_t n_molecules, int gene_k) {
    const std::int64_t budgeted = static_cast<std::int64_t>(
        std::llround(static_cast<double>(kFastNcvBasisPairs) / static_cast<double>(gene_k)));
    return static_cast<int>(std::min<std::int64_t>(
        std::min(n_molecules, std::max(budgeted, static_cast<std::int64_t>(gene_k))),
        std::numeric_limits<int>::max()));
}

/// 3-D coordinate per gene. Column g - 1 holds gene g (genes are 1-based).
struct FastNcvGeneCoordinates {
    Eigen::MatrixXf coords;      ///< 3 x n_genes; zero for unused genes
    std::vector<char> used;      ///< 1 if the gene has molecules and a non-zero vector
    int n_used = 0;
    bool pca = false;            ///< PCA instead of UMAP (< kFastNcvMinUmapGenes used genes)
    /// The start colour of molecules of genes without a coordinate: the
    /// molecule-count-weighted mean of the used genes' coordinates.
    Eigen::Vector3f fallback = Eigen::Vector3f::Zero();
};

/// How much of the gene-coordinate spread survives the averaging: variance
/// over molecules of the starting coordinates (the gene coordinates, i.e.
/// count-weighted) and of the averaged ones, per axis.
struct FastNcvAverageStats {
    Eigen::Vector3d start_var = Eigen::Vector3d::Zero();
    Eigen::Vector3d end_var = Eigen::Vector3d::Zero();
    double kept() const { return start_var.sum() > 0 ? end_var.sum() / start_var.sum() : 0.0; }
};

/// L2-normalises the columns of gene_vecs (n_components x n_genes), skips
/// genes without molecules (gene_counts[g - 1] == 0) or with a zero vector,
/// and embeds the rest into 3-D: UMAP (15 neighbours, 200 epochs, spread 2,
/// `seed`) for at least kFastNcvMinUmapGenes genes, PCA otherwise.
FastNcvGeneCoordinates fast_ncv_gene_coordinates(
    const Eigen::MatrixXf& gene_vecs,
    const std::vector<std::int64_t>& gene_counts,
    int seed = 42
);

/// Calibration of the number of averaging rounds.
struct FastNcvCalibration {
    int rounds = 1;
    double target_spread = 0.0;  ///< mean sum(w d^2)/sum(w) of the NCV k-neighbourhood
    double graph_spread = 0.0;   ///< mean Var_T of the averaging at `rounds`
    std::int64_t sample_size = 0;  ///< molecules of the sample (evenly spaced IDs)
    bool overshoot = false;      ///< even one round spreads > 2x the target
    bool capped = false;         ///< the target was not reached within max_rounds
};

/// Per-round sums of a calibration over one graph, so that a chunked piece can
/// add the contributions of its chunks' graphs and get one T. The sums are
/// over the molecules of the piece-wide sample that the graph holds.
struct FastNcvCalibrationCurve {
    std::int64_t sample_size = 0;   ///< sample molecules of the piece
    double target_sum = 0.0;        ///< sum of the per-sample neighbourhood spreads
    std::vector<double> spread_sum;  ///< per round t: sum of the per-sample Var_t
};

/// The target spread of the molecules `sample` (indices into pos, dims x n):
/// the sum over the sample of sum(w d^2) / sum(w) over the k nearest neighbours
/// (self included), w = 1/max(d, dist_floor). `fast_ncv_calibration_target`
/// uses it on an even sample of the position matrix.
double fast_ncv_target_spread_sum(
    const Eigen::MatrixXd& pos,
    const std::vector<std::int64_t>& sample,
    int k_neighbors,
    double dist_floor
);

/// The same weighted spread sum from raw kNN rows (`rows x k` sorted
/// distances, as `NcvSampleDistances::target_distances` holds them).
double fast_ncv_target_spread_sum_from_distances(
    const std::vector<double>& distances,
    int k,
    double dist_floor
);

/// First half of the calibration, on the position matrix (dims x n): the
/// target spread, the mean over `sample_size` evenly spaced molecules of
/// sum(w d^2) / sum(w) over their k nearest neighbours (self included),
/// w = 1/max(d, dist_floor). The caller may release `pos` afterwards.
FastNcvCalibration fast_ncv_calibration_target(
    const Eigen::MatrixXd& pos,
    int k_neighbors,
    double dist_floor,
    std::int64_t sample_size = kFastNcvCalibrationSample
);

/// Second half: the smallest T <= max_rounds at which the averaging's mean
/// spatial variance Var_T(i) = avg_T(|p|^2) - |avg_T(p)|^2 over the sample
/// of `cal` reaches cal.target_spread; T = 1 with `overshoot` when one round
/// exceeds twice the target. The moments are propagated in float in each
/// molecule's own frame (avg_T(p) - p_i and avg_T(|p - p_i|^2)), which is
/// exact and keeps the precision on whole slides; positions are read from
/// x, y and z (z empty in 2D). Deterministic at any thread count.
template<class IdxT>
void calibrate_fast_ncv_rounds(
    const MoleculeGraph<IdxT>& graph,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z,
    FastNcvCalibration& cal,
    int max_rounds = kFastNcvMaxRounds
);

/// The same rounds over one graph of a chunked piece: the per-round spread
/// sums of `sample` (molecule indices in the graph's own order, the chunk's
/// share of the piece's sample) are added to `curve`. The `curve`'s target and
/// sample size must already hold the other chunks' contributions; the caller
/// adds this chunk's target with fast_ncv_target_spread_sum().
template<class IdxT>
void accumulate_fast_ncv_calibration(
    const MoleculeGraph<IdxT>& graph,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z,
    const std::vector<std::int64_t>& sample,
    FastNcvCalibrationCurve& curve,
    int max_rounds = kFastNcvMaxRounds
);

/// Turns accumulated sums into the piece's T: the smallest t whose mean spread
/// reaches the mean target, with the monolith's overshoot and capped flags.
FastNcvCalibration fast_ncv_calibration_from_curve(
    const FastNcvCalibrationCurve& curve,
    int max_rounds = kFastNcvMaxRounds
);

/// x_0(i) = coordinate of the gene of molecule i, then `rounds` rounds of
/// x_{t+1}(i) = sum_j w_ij x_t(j) / sum_j w_ij over the graph neighbours;
/// molecules without edges keep x_0. Molecules of unused genes start at
/// `gene_coords.fallback` (computed once in fast_ncv_gene_coordinates).
/// Returns 3 x n. Deterministic at any thread count. `stats` (optional)
/// receives the variance kept by the averaging.
template<class IdxT>
Eigen::MatrixXf average_gene_coordinates(
    const MoleculeGraph<IdxT>& graph,
    const std::vector<int>& genes,
    const FastNcvGeneCoordinates& gene_coords,
    int rounds,
    FastNcvAverageStats* stats = nullptr
);

/// Lightness of the middle of the averaged cloud.
inline constexpr double kFastNcvLabL0 = 55.0;
/// At most this share of the molecules may fall outside sRGB (linear RGB
/// outside [0, 1]) before the hex conversion clips them.
inline constexpr double kFastNcvGamutOutsideShare = 0.03;
/// Bisection steps of the final shared scale.
inline constexpr int kFastNcvScaleSearchIterations = 80;
/// Rotation candidates: 0, 15, ..., 345 degrees, each with both L signs.
inline constexpr int kFastNcvRotationStepDegrees = 15;

/// Evenly spaced positions floor(i * n / sample_size),
/// i = 0 .. sample_size - 1 (all molecules when n <= sample_size): the
/// rotation sample of the Lab map and the calibration sample.
std::vector<std::int64_t> even_sample_ids(std::int64_t n, std::int64_t sample_size);

/// Rotation, translation and one shared scale that map the averaged gene
/// coordinates to Lab. `axes` holds the covariance eigenvectors (PC1, PC2,
/// PC3) as columns, so u = axes^T (x - center); each eigenvector's sign is
/// fixed by making its largest-|loading| component positive. `middle` is the
/// midpoint of the 2 % and 98 % quantiles of u, subtracted per principal
/// axis. The a-b plane of the hue-first order v = (u_L, u_a, u_b) =
/// (u_3, u_1, u_2) is rotated by `angle_degrees`; `light_sign` flips v_L.
/// `scale` is the largest shared s with at most `max_outside_share` of the
/// molecules outside sRGB; Lab = (l0 + s w_L, s w_a, s w_b).
struct FastNcvColorMap {
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    Eigen::Matrix3d axes = Eigen::Matrix3d::Identity();
    Eigen::Vector3d middle = Eigen::Vector3d::Zero();
    double l0 = kFastNcvLabL0;
    double scale = 0.0;
    int angle_degrees = 0;
    int light_sign = 1;
};

/// Largest shared scale s with at most `max_outside_share` of the columns of
/// `w` outside sRGB after Lab = (l0 + s w_L, s w_a, s w_b). `w` is 3 x n.
double fast_ncv_fit_scale(
    const Eigen::MatrixXd& w,
    double l0 = kFastNcvLabL0,
    double max_outside_share = kFastNcvGamutOutsideShare,
    int iterations = kFastNcvScaleSearchIterations
);

/// Fits `FastNcvColorMap` over all columns of `coords` (3 x n, averaged gene
/// coordinates). Deterministic: medians, the covariance eigen-decomposition,
/// each eigenvector's sign, the rotation sample and the tie rule are fixed.
FastNcvColorMap fit_fast_ncv_color_map(
    const Eigen::MatrixXf& coords,
    double l0 = kFastNcvLabL0,
    double max_outside_share = kFastNcvGamutOutsideShare
);

/// Applies a fitted map to `coords`: 3 x n Lab (rows L, a, b).
Eigen::MatrixXd apply_fast_ncv_color_map(
    const Eigen::MatrixXf& coords,
    const FastNcvColorMap& map
);

/// Share of the Lab colours whose linear RGB is outside [0, 1] (the gamut
/// definition of the fit; the hex conversion clips them).
double fast_ncv_outside_gamut_share(const Eigen::MatrixXd& lab);

struct MoleculeData;

/// The fast colours of every molecule of `data` (`run`, `preview`), in its
/// molecule order: the gene vectors (graph clustering's basis when it has the
/// gene neighbourhood `k_neighbors`, otherwise a basis fit on the pair budget's
/// anchors), the gene coordinates, the calibration of T, T rounds of averaging
/// over `graph` and the Lab map. `pos` is the position matrix of `data`,
/// released on the way. Without a `graph`, the segmentation graph is built here
/// from `pos` (the global generator's state is kept) and released before the
/// Lab map.
template<class IdxT>
std::vector<std::uint32_t> fast_ncv_colors(
    const MoleculeData& data,
    Eigen::MatrixXd pos,
    int k_neighbors,
    const NcvBasisModel* shared_basis,
    const MoleculeGraph<IdxT>* graph
);

/// Number of molecules per gene (index g - 1 for gene g).
std::vector<std::int64_t> gene_molecule_counts(const std::vector<int>& genes, int n_genes);

extern template void calibrate_fast_ncv_rounds<NarrowMoleculeIndex>(
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<double>&, const std::vector<double>&,
    const std::vector<double>&, FastNcvCalibration&, int);
extern template void calibrate_fast_ncv_rounds<WideMoleculeIndex>(
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<double>&, const std::vector<double>&,
    const std::vector<double>&, FastNcvCalibration&, int);
extern template void accumulate_fast_ncv_calibration<NarrowMoleculeIndex>(
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<double>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::int64_t>&, FastNcvCalibrationCurve&, int);
extern template void accumulate_fast_ncv_calibration<WideMoleculeIndex>(
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<double>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::int64_t>&, FastNcvCalibrationCurve&, int);
extern template Eigen::MatrixXf average_gene_coordinates<NarrowMoleculeIndex>(
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<int>&,
    const FastNcvGeneCoordinates&, int, FastNcvAverageStats*);
extern template Eigen::MatrixXf average_gene_coordinates<WideMoleculeIndex>(
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<int>&,
    const FastNcvGeneCoordinates&, int, FastNcvAverageStats*);
extern template std::vector<std::uint32_t> fast_ncv_colors<NarrowMoleculeIndex>(
    const MoleculeData&, Eigen::MatrixXd, int, const NcvBasisModel*,
    const MoleculeGraph<NarrowMoleculeIndex>*);
extern template std::vector<std::uint32_t> fast_ncv_colors<WideMoleculeIndex>(
    const MoleculeData&, Eigen::MatrixXd, int, const NcvBasisModel*,
    const MoleculeGraph<WideMoleculeIndex>*);

} // namespace baysor
