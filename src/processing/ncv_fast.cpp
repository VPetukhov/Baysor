#include "baysor/processing/ncv_fast.h"
#include "baysor/data_loading/data.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/triangulation.h"
#include "baysor/processing/data_processing/umap_wrappers.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"
#include "baysor/processing/utils/stats.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace baysor {

namespace {

constexpr double kPi = 3.14159265358979323846;
/// Bisection steps of the scale of each rotation candidate.
constexpr int kFastNcvRotationSearchIterations = 40;
/// At most this many molecules rank the rotation candidates.
constexpr std::int64_t kFastNcvRotationSearchSample = 200000;
/// A later candidate replaces the current one only when it is larger by more
/// than this relative margin (keeps the first of equal candidates).
constexpr double kFastNcvRotationTieTolerance = 1e-9;

/// One averaging round over C channels of type T (row-major, C values per
/// molecule): out(i) = sum_j w_ij in(j) / sum_j w_ij, or in(i) without edges.
/// Each output is written by one worker, summing its neighbours in the
/// graph's fixed order, so the result does not depend on the thread count.
template<int C, class T, class IdxT>
void graph_average_round(const MoleculeGraph<IdxT>& graph, const T* in, T* out) {
    const std::int64_t n = graph.n_molecules();
    run_parallel_chunks(0, n, 0, Scheduling::Static,
                        [&](std::int64_t begin, std::int64_t end, int) {
        typename MoleculeGraph<IdxT>::Cursor cursor = graph.cursor(begin);
        for (std::int64_t i = begin; i < end; ++i) {
            T acc[C] = {};
            T w_sum = 0;
            graph.for_each_neighbor(i, cursor, [&](IdxT nb, double w) {
                const T* xj = in + static_cast<std::size_t>(nb) * C;
                const T wt = static_cast<T>(w);
                for (int c = 0; c < C; ++c) acc[c] += wt * xj[c];
                w_sum += wt;
            });
            graph.advance(cursor, i);
            T* xi = out + static_cast<std::size_t>(i) * C;
            if (w_sum > 0) {
                for (int c = 0; c < C; ++c) xi[c] = acc[c] / w_sum;
            } else {
                const T* x0 = in + static_cast<std::size_t>(i) * C;
                for (int c = 0; c < C; ++c) xi[c] = x0[c];
            }
        }
    });
}

/// One calibration round in each molecule's own frame. Per molecule the
/// D + 1 floats hold X = avg(p) - p_i and Q = avg(|p - p_i|^2); with
/// d = p_j - p_i, the neighbour's moments in i's frame are X_j + d and
/// Q_j + 2 X_j.d + |d|^2, so the round is the same weighted average as the
/// colours. Molecules without edges keep their values.
template<int D, class IdxT>
void moment_round(const MoleculeGraph<IdxT>& graph, const std::array<const double*, D>& coords,
                  const float* in, float* out) {
    constexpr int C = D + 1;
    const std::int64_t n = graph.n_molecules();
    run_parallel_chunks(0, n, 0, Scheduling::Static,
                        [&](std::int64_t begin, std::int64_t end, int) {
        typename MoleculeGraph<IdxT>::Cursor cursor = graph.cursor(begin);
        for (std::int64_t i = begin; i < end; ++i) {
            float acc[C] = {};
            float w_sum = 0.0f;
            graph.for_each_neighbor(i, cursor, [&](IdxT nb, double w) {
                const float* xj = in + static_cast<std::size_t>(nb) * C;
                const float wt = static_cast<float>(w);
                float dd = 0.0f, xd = 0.0f;
                for (int k = 0; k < D; ++k) {
                    const float d = static_cast<float>(coords[k][nb] - coords[k][i]);
                    acc[k] += wt * (xj[k] + d);
                    dd += d * d;
                    xd += xj[k] * d;
                }
                acc[D] += wt * (xj[D] + 2.0f * xd + dd);
                w_sum += wt;
            });
            graph.advance(cursor, i);
            float* xi = out + static_cast<std::size_t>(i) * C;
            const float* x0 = in + static_cast<std::size_t>(i) * C;
            for (int c = 0; c < C; ++c) xi[c] = w_sum > 0 ? acc[c] / w_sum : x0[c];
        }
    });
}

/// The calibration rounds of one graph: per round t, the summed spread
/// Var_t = Q - |X|^2 of the `sample` molecules is added to spread_sum[t]. With
/// `stop_at >= 0` (a single graph, whose curve is its own) the rounds end at
/// the first mean spread >= stop_at: the choice of T never reads past it.
template<int D, class IdxT>
void accumulate_rounds(const MoleculeGraph<IdxT>& graph, const std::array<const double*, D>& coords,
                       const std::vector<std::int64_t>& sample, double stop_at,
                       std::vector<double>& spread_sum) {
    constexpr int C = D + 1;
    const std::int64_t n = graph.n_molecules();
    std::vector<float> x(static_cast<std::size_t>(n) * C, 0.0f);
    std::vector<float> y(static_cast<std::size_t>(n) * C);
    for (std::size_t t = 0; t < spread_sum.size(); ++t) {
        moment_round<D>(graph, coords, x.data(), y.data());
        std::swap(x, y);
        double total = 0.0;
        for (std::int64_t id : sample) {
            const float* xi = x.data() + static_cast<std::size_t>(id) * C;
            double mean_sq = 0.0;
            for (int d = 0; d < D; ++d) mean_sq += static_cast<double>(xi[d]) * xi[d];
            total += std::max(static_cast<double>(xi[D]) - mean_sq, 0.0);
        }
        spread_sum[t] += total;
        if (stop_at >= 0.0 && total / static_cast<double>(sample.size()) >= stop_at) break;
    }
}

/// accumulate_rounds over the 2-D or 3-D coordinates (`z` empty in 2-D);
/// `spread_sum` grows to `max_rounds` entries.
template<class IdxT>
void accumulate_spreads(const MoleculeGraph<IdxT>& graph, const std::vector<double>& x,
                        const std::vector<double>& y, const std::vector<double>& z,
                        const std::vector<std::int64_t>& sample, int max_rounds, double stop_at,
                        std::vector<double>& spread_sum) {
    const std::size_t rounds = static_cast<std::size_t>(std::max(1, max_rounds));
    if (spread_sum.size() < rounds) spread_sum.resize(rounds, 0.0);
    if (static_cast<std::int64_t>(z.size()) == graph.n_molecules()) {
        accumulate_rounds<3>(graph, std::array<const double*, 3>{x.data(), y.data(), z.data()},
                             sample, stop_at, spread_sum);
    } else {
        accumulate_rounds<2>(graph, std::array<const double*, 2>{x.data(), y.data()}, sample,
                             stop_at, spread_sum);
    }
}

/// T from the summed spreads of `n_sample` molecules and `result.target_spread`:
/// the first t whose mean spread reaches the target (the last one when none
/// does: `capped`); T = 1 with `overshoot` when one round exceeds twice it.
void choose_rounds(const std::vector<double>& spread_sum, std::int64_t n_sample, int max_rounds,
                   FastNcvCalibration& result) {
    const double n = static_cast<double>(n_sample);
    double first_spread = 0.0;
    for (int t = 1; t <= static_cast<int>(spread_sum.size()) && t <= max_rounds; ++t) {
        const double spread = spread_sum[static_cast<std::size_t>(t - 1)] / n;
        if (t == 1) first_spread = spread;
        result.rounds = t;
        result.graph_spread = spread;
        if (spread >= result.target_spread) break;
    }
    result.capped = result.graph_spread < result.target_spread;
    if (first_spread > 2.0 * result.target_spread) {
        result.overshoot = true;
        result.rounds = 1;
        result.graph_spread = first_spread;
    }
}

} // namespace

std::vector<std::int64_t> gene_molecule_counts(const std::vector<int>& genes, int n_genes) {
    std::vector<std::int64_t> counts(static_cast<std::size_t>(std::max(n_genes, 0)), 0);
    for (int g : genes) {
        if (g >= 1 && g <= n_genes) ++counts[static_cast<std::size_t>(g - 1)];
    }
    return counts;
}

std::vector<std::int64_t> even_sample_ids(std::int64_t n, std::int64_t sample_size) {
    std::vector<std::int64_t> ids;
    if (n <= 0 || sample_size <= 0) return ids;
    if (n <= sample_size) {
        ids.resize(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) ids[static_cast<std::size_t>(i)] = i;
        return ids;
    }
    ids.reserve(static_cast<std::size_t>(sample_size));
    for (std::int64_t s = 0; s < sample_size; ++s) {
        ids.push_back(static_cast<std::int64_t>(
            (static_cast<long double>(s) * static_cast<long double>(n)) /
            static_cast<long double>(sample_size)));
    }
    return ids;
}

FastNcvGeneCoordinates fast_ncv_gene_coordinates(
    const Eigen::MatrixXf& gene_vecs,
    const std::vector<std::int64_t>& gene_counts,
    int seed
) {
    const int n_genes = static_cast<int>(gene_counts.size());
    const int n_components = static_cast<int>(gene_vecs.rows());
    FastNcvGeneCoordinates result;
    result.coords = Eigen::MatrixXf::Zero(3, n_genes);
    result.used.assign(static_cast<std::size_t>(n_genes), 0);

    std::vector<int> used_ids;
    for (int g = 0; g < n_genes && g < gene_vecs.cols(); ++g) {
        if (gene_counts[static_cast<std::size_t>(g)] <= 0) continue;
        const double norm = gene_vecs.col(g).cast<double>().norm();
        if (!(norm > 0.0) || !std::isfinite(norm)) continue;
        used_ids.push_back(g);
    }
    result.n_used = static_cast<int>(used_ids.size());
    auto log_without_vector = [&]() {
        std::int64_t without = 0;
        for (int g = 0; g < n_genes && g < static_cast<int>(gene_counts.size()); ++g) {
            if (gene_counts[static_cast<std::size_t>(g)] > 0 &&
                !result.used[static_cast<std::size_t>(g)]) {
                without += gene_counts[static_cast<std::size_t>(g)];
            }
        }
        if (without > 0) {
            spdlog::info("NCV colours (fast): {} molecules of genes without an NCV gene vector "
                         "start at the mean colour.", without);
        }
    };
    if (result.n_used == 0 || n_components == 0) {
        log_without_vector();
        return result;
    }

    Eigen::MatrixXd unit(n_components, result.n_used);
    for (int u = 0; u < result.n_used; ++u) {
        const Eigen::VectorXd v = gene_vecs.col(used_ids[static_cast<std::size_t>(u)]).cast<double>();
        unit.col(u) = v / v.norm();
    }

    Eigen::MatrixXd emb = Eigen::MatrixXd::Zero(3, result.n_used);
    if (result.n_used >= kFastNcvMinUmapGenes) {
        // Same settings as the molecule UMAP of `--ncv-method full`. On unit
        // vectors the Euclidean neighbours are the cosine neighbours.
        emb = umap_embed(unit, 3, /*n_neighbors=*/15, /*n_epochs=*/200, seed, /*spread=*/2.0);
    } else if (result.n_used > 1) {
        result.pca = true;
        const Eigen::VectorXd mean = unit.rowwise().mean();
        const Eigen::MatrixXd centred = unit.colwise() - mean;
        Eigen::BDCSVD<Eigen::MatrixXd> svd(centred, Eigen::ComputeThinU);
        const int n_pc = std::min<int>(3, static_cast<int>(svd.matrixU().cols()));
        for (int c = 0; c < n_pc; ++c) {
            Eigen::VectorXd axis = svd.matrixU().col(c);
            // Fix the sign of each axis: its largest loading is positive.
            Eigen::Index arg = 0;
            axis.cwiseAbs().maxCoeff(&arg);
            if (axis(arg) < 0) axis = -axis;
            emb.row(c) = axis.transpose() * centred;
        }
    } else {
        result.pca = true;  // one gene: a single point
    }

    for (int u = 0; u < result.n_used; ++u) {
        const int g = used_ids[static_cast<std::size_t>(u)];
        result.coords.col(g) = emb.col(u).cast<float>();
        result.used[static_cast<std::size_t>(g)] = 1;
    }
    // The start colour of genes without a vector: count-weighted mean of the
    // used gene coordinates, once per piece from the molecule counts.
    Eigen::Vector3d weighted = Eigen::Vector3d::Zero();
    double total = 0.0;
    for (int g = 0; g < n_genes && g < static_cast<int>(gene_counts.size()); ++g) {
        if (!result.used[static_cast<std::size_t>(g)]) continue;
        const double count = static_cast<double>(gene_counts[static_cast<std::size_t>(g)]);
        if (count <= 0.0) continue;
        weighted += count * result.coords.col(g).cast<double>();
        total += count;
    }
    if (total > 0.0) result.fallback = (weighted / total).cast<float>();
    log_without_vector();
    return result;
}

double fast_ncv_target_spread_sum_from_distances(
    const std::vector<double>& distances,
    int k,
    double dist_floor
) {
    if (k <= 0) return 0.0;
    const std::int64_t n_sample = static_cast<std::int64_t>(distances.size()) /
                                  static_cast<std::int64_t>(k);
    const double floor = dist_floor > 0 ? dist_floor : 1e-15;
    double target = 0.0;
    for (std::int64_t s = 0; s < n_sample; ++s) {
        const double* dist = distances.data() + static_cast<std::size_t>(s) * k;
        double w_sum = 0.0, wd2 = 0.0;
        for (int j = 0; j < k; ++j) {
            const double w = 1.0 / std::max(dist[j], floor);
            w_sum += w;
            wd2 += w * dist[j] * dist[j];
        }
        if (w_sum > 0) target += wd2 / w_sum;
    }
    return target;
}

double fast_ncv_target_spread_sum(
    const Eigen::MatrixXd& pos,
    const std::vector<std::int64_t>& sample,
    int k_neighbors,
    double dist_floor
) {
    const std::int64_t n = static_cast<std::int64_t>(pos.cols());
    const int dims = static_cast<int>(pos.rows());
    if (n == 0 || sample.empty()) return 0.0;
    const std::int64_t n_sample = static_cast<std::int64_t>(sample.size());
    Eigen::MatrixXd sample_pos(dims, n_sample);
    for (std::int64_t s = 0; s < n_sample; ++s) {
        sample_pos.col(s) = pos.col(sample[static_cast<std::size_t>(s)]);
    }
    const int k = static_cast<int>(std::min<std::int64_t>(std::max(k_neighbors, 1), n));
    // The query sample is small; the tree's own index type only has to hold n.
    const auto knn = with_molecule_index(n, [&](auto tag) {
        using IdxT = typename decltype(tag)::type;
        return knn_parallel<IdxT>(pos, sample_pos, k).distances;
    });
    return fast_ncv_target_spread_sum_from_distances(knn, k, dist_floor);
}

FastNcvCalibration fast_ncv_calibration_target(
    const Eigen::MatrixXd& pos,
    int k_neighbors,
    double dist_floor,
    std::int64_t sample_size
) {
    FastNcvCalibration result;
    const std::int64_t n = static_cast<std::int64_t>(pos.cols());
    if (n == 0) return result;
    const std::vector<std::int64_t> sample = even_sample_ids(n, sample_size);
    result.sample_size = static_cast<std::int64_t>(sample.size());
    if (result.sample_size <= 0) return result;
    const double target = fast_ncv_target_spread_sum(pos, sample, k_neighbors, dist_floor);
    result.target_spread = target / static_cast<double>(result.sample_size);
    return result;
}

template<class IdxT>
void calibrate_fast_ncv_rounds(
    const MoleculeGraph<IdxT>& graph,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z,
    FastNcvCalibration& cal,
    int max_rounds
) {
    const std::int64_t n = graph.n_molecules();
    max_rounds = std::max(1, max_rounds);
    if (n == 0 || cal.sample_size <= 0 || static_cast<std::int64_t>(x.size()) != n ||
        static_cast<std::int64_t>(y.size()) != n) {
        return;
    }
    const std::vector<std::int64_t> sample = even_sample_ids(n, cal.sample_size);
    std::vector<double> spread_sum;
    accumulate_spreads(graph, x, y, z, sample, max_rounds, cal.target_spread, spread_sum);
    choose_rounds(spread_sum, static_cast<std::int64_t>(sample.size()), max_rounds, cal);
}

template<class IdxT>
void accumulate_fast_ncv_calibration(
    const MoleculeGraph<IdxT>& graph,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z,
    const std::vector<std::int64_t>& sample,
    FastNcvCalibrationCurve& curve,
    int max_rounds
) {
    const std::int64_t n = graph.n_molecules();
    if (n == 0 || sample.empty() || static_cast<std::int64_t>(x.size()) != n ||
        static_cast<std::int64_t>(y.size()) != n) {
        return;
    }
    // Several graphs add to one curve, so no graph may stop before the others.
    accumulate_spreads(graph, x, y, z, sample, max_rounds, /*stop_at=*/-1.0, curve.spread_sum);
    curve.sample_size += static_cast<std::int64_t>(sample.size());
}

FastNcvCalibration fast_ncv_calibration_from_curve(
    const FastNcvCalibrationCurve& curve,
    int max_rounds
) {
    FastNcvCalibration result;
    max_rounds = std::max(1, max_rounds);
    if (curve.sample_size <= 0) return result;
    result.sample_size = curve.sample_size;
    result.target_spread = curve.target_sum / static_cast<double>(curve.sample_size);
    choose_rounds(curve.spread_sum, curve.sample_size, max_rounds, result);
    return result;
}

namespace {

/// Per-axis variance of col(i) over i < n, summed in a fixed order.
template<class Col>
Eigen::Vector3d column_variance(std::int64_t n, const Col& col) {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero(), sq = Eigen::Vector3d::Zero();
    for (std::int64_t i = 0; i < n; ++i) {
        const Eigen::Vector3d v = col(i);
        sum += v;
        sq += v.cwiseProduct(v);
    }
    if (n == 0) return sum;
    const Eigen::Vector3d mean = sum / static_cast<double>(n);
    return (sq / static_cast<double>(n) - mean.cwiseProduct(mean)).cwiseMax(0.0);
}

} // namespace

template<class IdxT>
Eigen::MatrixXf average_gene_coordinates(
    const MoleculeGraph<IdxT>& graph,
    const std::vector<int>& genes,
    const FastNcvGeneCoordinates& gene_coords,
    int rounds,
    FastNcvAverageStats* stats
) {
    const std::int64_t n = static_cast<std::int64_t>(genes.size());
    Eigen::MatrixXf x(3, n);
    if (n == 0) return Eigen::MatrixXf(3, 0);

    // Molecules of genes without a coordinate start at the fallback colour
    // computed once per piece in fast_ncv_gene_coordinates().
    const int n_genes = static_cast<int>(gene_coords.used.size());
    auto gene_used = [&](int g) {
        return g >= 1 && g <= n_genes && gene_coords.used[static_cast<std::size_t>(g - 1)];
    };
    const Eigen::Vector3f fallback = gene_coords.fallback;

    parallel_for_static(0, n, [&](std::int64_t i) {
        const int g = genes[static_cast<std::size_t>(i)];
        x.col(i) = gene_used(g) ? Eigen::Vector3f(gene_coords.coords.col(g - 1)) : fallback;
    });
    if (stats) {
        // The starting coordinates are the gene coordinates (count-weighted).
        stats->start_var = column_variance(n, [&](std::int64_t i) -> Eigen::Vector3d {
            const int g = genes[static_cast<std::size_t>(i)];
            const Eigen::Vector3f e = gene_used(g) ? Eigen::Vector3f(gene_coords.coords.col(g - 1)) : fallback;
            return e.cast<double>();
        });
    }

    if (rounds > 0 && graph.n_molecules() == n) {
        Eigen::MatrixXf y(3, n);
        for (int t = 0; t < rounds; ++t) {
            graph_average_round<3>(graph, x.data(), y.data());
            x.swap(y);
        }
    }
    if (stats) {
        stats->end_var = column_variance(n, [&](std::int64_t i) -> Eigen::Vector3d {
            const Eigen::Vector3f v = x.col(i);
            return v.cast<double>();
        });
    }
    return x;
}

namespace {

/// Whether Lab (L, a, b) maps into [0, 1]^3 linear sRGB. The conversion is an
/// inline scalar path (no array, no call): the rotation search runs it for
/// every molecule of every bisection step.
inline bool lab_in_srgb_gamut(double L, double a, double b) {
    double r = 0.0, g = 0.0, bl = 0.0;
    lab_to_linear_rgb(L, a, b, r, g, bl);
    return r >= 0.0 && r <= 1.0 && g >= 0.0 && g <= 1.0 && bl >= 0.0 && bl <= 1.0;
}

/// Median of one row (the mean of the two middle values for even n).
double median_axis(const Eigen::MatrixXf& coords, int row) {
    const std::int64_t n = static_cast<std::int64_t>(coords.cols());
    if (n == 0) return 0.0;
    std::vector<double> values(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        values[static_cast<std::size_t>(i)] = coords(row, static_cast<Eigen::Index>(i));
    }
    return median(std::move(values));
}

/// u = axes^T (x - center) of the columns [first, first + u.cols()) of coords.
/// Columns are independent; they run on the pool in fixed chunks.
void principal_coordinates(const Eigen::MatrixXf& coords, std::int64_t first,
                           const Eigen::Vector3d& center, const Eigen::Matrix3d& axes,
                           Eigen::MatrixXd& u) {
    constexpr std::int64_t kBlock = 1024;
    const std::int64_t cols = static_cast<std::int64_t>(u.cols());
    run_parallel_chunks(0, cols, kBlock, Scheduling::Dynamic,
                        [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t j = b; j < e; ++j) {
            const Eigen::Vector3d x =
                coords.col(static_cast<Eigen::Index>(first + j)).cast<double>() - center;
            u.col(static_cast<Eigen::Index>(j)) = axes.transpose() * x;
        }
    });
}

/// The rotated Lab directions w of one column u (principal coordinates after
/// the middle shift): the hue-first v = (u2, u0, u1), the a-b plane rotation
/// (c, s) and the L sign.
struct Rotation {
    double c = 1.0;
    double s = 0.0;
    int light_sign = 1;
    Rotation(int angle_degrees, int light)
        : c(std::cos(static_cast<double>(angle_degrees) * kPi / 180.0)),
          s(std::sin(static_cast<double>(angle_degrees) * kPi / 180.0)), light_sign(light) {}
    /// The hue-first v = (u2, u0, u1), the a-b plane rotation and the L sign,
    /// written through the references (the gamut test is the hot loop).
    void apply(double u0, double u1, double u2, double& wL, double& wa, double& wb) const {
        wL = static_cast<double>(light_sign) * u2;
        wa = c * u0 - s * u1;
        wb = s * u0 + c * u1;
    }
};

/// The rotated Lab directions of the columns `ids` (nullptr: all) of u: a
/// 3 x m matrix. The rotation is the same for every bisection step, so it is
/// computed once per candidate, as the old code did.
Eigen::MatrixXd rotated_columns(const Eigen::MatrixXd& u, const Rotation& rot,
                                const std::vector<std::int64_t>* ids) {
    const std::int64_t n = static_cast<std::int64_t>(u.cols());
    const std::int64_t m = ids ? static_cast<std::int64_t>(ids->size()) : n;
    Eigen::MatrixXd w(3, static_cast<Eigen::Index>(m));
    for (std::int64_t j = 0; j < m; ++j) {
        const std::int64_t i = ids ? (*ids)[static_cast<std::size_t>(j)] : j;
        double wL = 0.0, wa = 0.0, wb = 0.0;
        rot.apply(u(0, i), u(1, i), u(2, i), wL, wa, wb);
        w(0, j) = wL;
        w(1, j) = wa;
        w(2, j) = wb;
    }
    return w;
}

/// Largest shared s with at most `max_outside_share` of the n columns of w
/// inside sRGB. W is a 3 x n matrix of rotated directions; the gamut test is
/// the whole cost, so the count is a plain sequential loop over it (the pool
/// cost more per element than the test).
template<class W>
double fit_scale(std::int64_t n, const W& w, double l0, double max_outside_share, int iterations) {
    if (n == 0) return 0.0;
    auto within = [&](double s) {
        std::int64_t outside = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            if (!lab_in_srgb_gamut(l0 + s * w(0, i), s * w(1, i), s * w(2, i))) ++outside;
        }
        return static_cast<double>(outside) / static_cast<double>(n) <= max_outside_share;
    };

    // hi doubles until it is outside, lo stays inside; the bisection ends when
    // the interval cannot shrink in double precision.
    double lo = 0.0;
    double hi = 1.0;
    bool hi_within = within(hi);
    for (int e = 0; e < 60 && hi_within; ++e) {
        hi *= 2.0;
        hi_within = within(hi);
    }
    if (hi_within) return hi;
    for (int it = 0; it < std::max(iterations, 0); ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        if (within(mid)) lo = mid;
        else hi = mid;
    }
    return lo;
}

} // namespace

double fast_ncv_fit_scale(
    const Eigen::MatrixXd& w,
    double l0,
    double max_outside_share,
    int iterations
) {
    return fit_scale(static_cast<std::int64_t>(w.cols()), w, l0, max_outside_share,
                     iterations);
}

FastNcvColorMap fit_fast_ncv_color_map(
    const Eigen::MatrixXf& coords,
    double l0,
    double max_outside_share
) {
    FastNcvColorMap map;
    map.l0 = l0;
    const std::int64_t n = static_cast<std::int64_t>(coords.cols());
    if (n == 0) return map;

    for (int r = 0; r < 3; ++r) map.center(r) = median_axis(coords, r);

    // Fixed column chunks on the pool, summed in chunk order: the result is
    // independent of the thread count (the summation order changes from the
    // serial pass).
    constexpr std::int64_t kCovBlock = 1024;
    const std::int64_t n_blocks = (n + kCovBlock - 1) / kCovBlock;
    std::vector<Eigen::Matrix3d> partial(
        static_cast<std::size_t>(n_blocks), Eigen::Matrix3d::Zero());
    run_parallel_chunks(0, n_blocks, 1, Scheduling::Dynamic,
                        [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t block = b; block < e; ++block) {
            const std::int64_t first = block * kCovBlock;
            const std::int64_t last = std::min(n, first + kCovBlock);
            Eigen::Matrix3d acc = Eigen::Matrix3d::Zero();
            for (std::int64_t i = first; i < last; ++i) {
                const Eigen::Vector3d d =
                    coords.col(static_cast<Eigen::Index>(i)).cast<double>() - map.center;
                acc.noalias() += d * d.transpose();
            }
            partial[static_cast<std::size_t>(block)] = acc;
        }
    });
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const auto& part : partial) covariance += part;
    covariance /= static_cast<double>(n);

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(covariance);
    // SelfAdjointEigenSolver returns ascending eigenvalues; the principal
    // axes are the last three, largest first. On a tie the component index
    // keeps the order deterministic.
    std::array<int, 3> order{2, 1, 0};
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const double ea = eig.eigenvalues()(a), eb = eig.eigenvalues()(b);
        return ea != eb ? ea > eb : a > b;
    });
    for (int c = 0; c < 3; ++c) {
        Eigen::Vector3d axis = eig.eigenvectors().col(order[static_cast<std::size_t>(c)]);
        Eigen::Index arg = 0;
        axis.cwiseAbs().maxCoeff(&arg);
        if (axis(arg) < 0) axis = -axis;
        map.axes.col(c) = axis;
    }

    Eigen::MatrixXd u(3, n);
    principal_coordinates(coords, 0, map.center, map.axes, u);
    std::vector<double> row(static_cast<std::size_t>(n));
    for (int r = 0; r < 3; ++r) {
        for (std::int64_t i = 0; i < n; ++i) row[static_cast<std::size_t>(i)] = u(r, i);
        const auto q = quantiles(row, 0.02, 0.98);
        map.middle(r) = 0.5 * (q.first + q.second);
        u.row(r).array() -= map.middle(r);
    }
    row = std::vector<double>();

    const std::vector<std::int64_t> sample = even_sample_ids(
        n, std::min<std::int64_t>(n, kFastNcvRotationSearchSample));
    const std::int64_t n_sample = static_cast<std::int64_t>(sample.size());
    double best_scale = -1.0;
    for (int degrees = 0; degrees < 360; degrees += kFastNcvRotationStepDegrees) {
        for (int light_sign : {1, -1}) {
            const Rotation rot(degrees, light_sign);
            const Eigen::MatrixXd w = rotated_columns(u, rot, &sample);
            const double scale = fit_scale(
                n_sample, w, l0, max_outside_share, kFastNcvRotationSearchIterations);
            if (best_scale < 0.0 ||
                scale > best_scale + kFastNcvRotationTieTolerance * scale) {
                best_scale = scale;
                map.angle_degrees = degrees;
                map.light_sign = light_sign;
            }
        }
    }

    const Rotation rot(map.angle_degrees, map.light_sign);
    const Eigen::MatrixXd w = rotated_columns(u, rot, nullptr);
    map.scale =
        fit_scale(n, w, l0, max_outside_share, kFastNcvScaleSearchIterations);
    return map;
}

Eigen::MatrixXd apply_fast_ncv_color_map(const Eigen::MatrixXf& coords, const FastNcvColorMap& map) {
    const std::int64_t n = static_cast<std::int64_t>(coords.cols());
    Eigen::MatrixXd lab(3, n);
    const Rotation rot(map.angle_degrees, map.light_sign);
    constexpr std::int64_t kBlock = 4096;
    parallel_for(0, (n + kBlock - 1) / kBlock, 1, [&](std::int64_t block) {
        const std::int64_t first = block * kBlock;
        Eigen::MatrixXd u(3, std::min(kBlock, n - first));
        principal_coordinates(coords, first, map.center, map.axes, u);
        for (Eigen::Index j = 0; j < u.cols(); ++j) {
            double wL = 0.0, wa = 0.0, wb = 0.0;
            rot.apply(u(0, j) - map.middle(0), u(1, j) - map.middle(1), u(2, j) - map.middle(2),
                      wL, wa, wb);
            lab(0, first + j) = map.scale * wL + map.l0;
            lab(1, first + j) = map.scale * wa;
            lab(2, first + j) = map.scale * wb;
        }
    });
    return lab;
}

double fast_ncv_outside_gamut_share(const Eigen::MatrixXd& lab) {
    const std::int64_t n = static_cast<std::int64_t>(lab.cols());
    if (n == 0) return 0.0;
    std::int64_t outside = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (!lab_in_srgb_gamut(lab(0, i), lab(1, i), lab(2, i))) ++outside;
    }
    return static_cast<double>(outside) / static_cast<double>(n);
}

template<class IdxT>
std::vector<std::uint32_t> fast_ncv_colors(
    const MoleculeData& data,
    Eigen::MatrixXd pos,
    int k_neighbors,
    const NcvBasisModel* shared_basis,
    const MoleculeGraph<IdxT>* graph
) {
    const int gene_k = std::max(k_neighbors, 1);
    double dist_floor = -1.0;
    Eigen::MatrixXf gene_vecs;
    bool have_calibration_target = false;
    FastNcvCalibration cal;
    if (shared_basis && shared_basis->spatial_k == gene_k && shared_basis->gene_emb_t.cols() > 0) {
        // The basis of graph clustering.
        spdlog::info("NCV colours (fast): using the gene vectors of the molecule clustering.");
        dist_floor = shared_basis->distance_floor;
        gene_vecs = shared_basis->gene_emb_t;
    } else {
        if (shared_basis) {
            spdlog::info("Ignoring precomputed NCV model because its gene neighbourhood differs "
                         "(model k={}, fast gene k_g={}).", shared_basis->spatial_k, gene_k);
        }
        const int anchors = fast_ncv_basis_anchors(data.n_molecules(), gene_k);
        spdlog::info("NCV colours (fast): gene vectors from k_g={} neighbours (NCV k={}); "
                     "{} basis anchors x {} = {:.3g}M pairs.",
                     gene_k, k_neighbors, anchors, gene_k,
                     static_cast<double>(anchors) * gene_k / 1e6);
        // The floor sample and the calibration sample share one kNN pass over
        // all molecules (the fast colours' basis fit has no shared floor).
        const std::int64_t n = data.n_molecules();
        const std::vector<std::int64_t> floor_ids = even_sample_ids(n, kNcvFloorSample);
        const std::vector<std::int64_t> target_ids =
            even_sample_ids(n, kFastNcvCalibrationSample);
        NcvSampleDistances distances =
            sample_floor_and_target_distances(pos, floor_ids, target_ids, gene_k);
        dist_floor = median_closest_nonzero_distances(std::move(distances.floor_distances));
        const std::int64_t n_target = distances.target_k > 0
            ? static_cast<std::int64_t>(distances.target_distances.size()) / distances.target_k
            : 0;
        const double target_sum = fast_ncv_target_spread_sum_from_distances(
            distances.target_distances, distances.target_k, dist_floor);
        distances = NcvSampleDistances();
        cal.sample_size = n_target;
        cal.target_spread = n_target > 0 ? target_sum / static_cast<double>(n_target) : 0.0;
        have_calibration_target = true;
        NcvBasisModel basis = fit_ncv_basis_model(
            pos, data.gene, data.n_genes(), data.confidence, gene_k, anchors, 20,
            /*project_basis=*/false, dist_floor);
        dist_floor = basis.distance_floor;
        gene_vecs = std::move(basis.gene_emb_t);
    }
    if (gene_vecs.cols() == 0) {
        spdlog::warn("NCV colours (fast): no gene vectors (too few basis anchors); all molecules are grey.");
        return std::vector<std::uint32_t>(static_cast<std::size_t>(data.n_molecules()), kNcvFallbackColor);
    }

    spdlog::info("NCV colours (fast): embedding the gene vectors into 3-D...");
    const std::vector<std::int64_t> gene_counts = gene_molecule_counts(data.gene, data.n_genes());
    FastNcvGeneCoordinates gene_coords = fast_ncv_gene_coordinates(gene_vecs, gene_counts, 42);
    gene_vecs = Eigen::MatrixXf();
    // The basis fit's count matrices are freed: hand their pages back before
    // the graph is built (it is the peak of this stage).
    release_free_heap();
    spdlog::info("NCV colours (fast): {} gene coordinates from {} ({} genes without a vector).",
                 gene_coords.n_used, gene_coords.pca ? "PCA" : "UMAP",
                 data.n_genes() - gene_coords.n_used);

    // The target of the calibration is the last reader of the position
    // matrix: the graph is built from it below (or it is released), and the
    // calibration rounds read the molecule coordinates.
    if (!have_calibration_target) {
        cal = fast_ncv_calibration_target(pos, k_neighbors, dist_floor);
    }
    MoleculeGraph<IdxT> own_graph;
    if (graph == nullptr) {
        spdlog::info("NCV colours (fast): building the molecule graph...");
        // Duplicate coordinates are jittered with the global generator; keep
        // its state, so that nothing after this step changes.
        Xoshiro256pp& rng = global_xoshiro_rng();
        const auto rng_state = rng.state();
        {
            const AdjacencyResult<IdxT> edges = adjacency_list<IdxT>(std::move(pos), /*filter=*/true);
            own_graph = build_molecule_graph_compact_from_edges<IdxT>(edges, data.n_molecules());
        }
        rng.set_state(rng_state);
        graph = &own_graph;
    }
    pos = Eigen::MatrixXd();
    release_free_heap();

    spdlog::info("NCV colours (fast): calibrating the number of averaging rounds...");
    static const std::vector<double> kNoZ;
    calibrate_fast_ncv_rounds<IdxT>(*graph, data.x, data.y, data.n_dims() == 3 ? data.z : kNoZ, cal);
    const double ratio = cal.target_spread > 0 ? cal.graph_spread / cal.target_spread : 0.0;
    spdlog::info("NCV colours (fast): T={} averaging rounds; mean squared spread {:.4g} (averaging) vs "
                 "{:.4g} (k={} neighbourhood), ratio {:.3f}, over {} molecules.",
                 cal.rounds, cal.graph_spread, cal.target_spread, k_neighbors, ratio, cal.sample_size);
    if (cal.overshoot) {
        spdlog::warn("NCV colours (fast): one averaging round already spreads {:.1f}x wider than the "
                     "k={} neighbourhood (sparse data whose graph edges cross gaps); using T=1. "
                     "--ncv-method full follows the neighbourhood exactly.", ratio, k_neighbors);
    } else if (cal.capped) {
        spdlog::info("NCV colours (fast): the neighbourhood spread is not reached within {} rounds; "
                     "using T={}.", kFastNcvMaxRounds, cal.rounds);
    }

    spdlog::info("NCV colours (fast): averaging the gene coordinates over the molecule graph...");
    FastNcvAverageStats avg_stats;
    Eigen::MatrixXf averaged = average_gene_coordinates<IdxT>(
        *graph, data.gene, gene_coords, cal.rounds, &avg_stats);
    spdlog::info("NCV colours (fast): the averaging keeps {:.1f}% of the gene-coordinate variance "
                 "(sd ratio per axis {:.2f} / {:.2f} / {:.2f}).", 100.0 * avg_stats.kept(),
                 std::sqrt(avg_stats.end_var(0) / std::max(avg_stats.start_var(0), 1e-300)),
                 std::sqrt(avg_stats.end_var(1) / std::max(avg_stats.start_var(1), 1e-300)),
                 std::sqrt(avg_stats.end_var(2) / std::max(avg_stats.start_var(2), 1e-300)));
    own_graph = MoleculeGraph<IdxT>();
    release_free_heap();

    // The Lab map is fitted on the same even sample (at most 2,000,000
    // molecules) as a chunked piece's.
    Eigen::MatrixXf map_sample;
    const Eigen::MatrixXf* map_coords = &averaged;
    const std::int64_t n_averaged = static_cast<std::int64_t>(averaged.cols());
    if (n_averaged > kFastNcvLabSample) {
        const std::vector<std::int64_t> sample_ids =
            even_sample_ids(n_averaged, kFastNcvLabSample);
        map_sample.resize(3, static_cast<Eigen::Index>(sample_ids.size()));
        for (std::size_t i = 0; i < sample_ids.size(); ++i) {
            map_sample.col(static_cast<Eigen::Index>(i)) =
                averaged.col(static_cast<Eigen::Index>(sample_ids[i]));
        }
        map_coords = &map_sample;
    }
    const FastNcvColorMap map = fit_fast_ncv_color_map(*map_coords);
    Eigen::MatrixXd lab = apply_fast_ncv_color_map(averaged, map);
    averaged = Eigen::MatrixXf();
    const double outside = fast_ncv_outside_gamut_share(lab);
    std::vector<std::uint32_t> colors = embedding_to_rgb(lab);
    spdlog::info("NCV colours (fast): Lab map rotated by {} deg, L sign {:+d}, shared scale {:.6g}; "
                 "{:.1f}% of the molecules outside sRGB before clipping (target <= {:g}%).",
                 map.angle_degrees, map.light_sign, map.scale, 100.0 * outside,
                 100.0 * kFastNcvGamutOutsideShare);
    return colors;
}

template void accumulate_fast_ncv_calibration<NarrowMoleculeIndex>(
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<double>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::int64_t>&, FastNcvCalibrationCurve&, int);
template void accumulate_fast_ncv_calibration<WideMoleculeIndex>(
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<double>&, const std::vector<double>&,
    const std::vector<double>&, const std::vector<std::int64_t>&, FastNcvCalibrationCurve&, int);
template void calibrate_fast_ncv_rounds<NarrowMoleculeIndex>(
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<double>&, const std::vector<double>&,
    const std::vector<double>&, FastNcvCalibration&, int);
template void calibrate_fast_ncv_rounds<WideMoleculeIndex>(
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<double>&, const std::vector<double>&,
    const std::vector<double>&, FastNcvCalibration&, int);
template Eigen::MatrixXf average_gene_coordinates<NarrowMoleculeIndex>(
    const MoleculeGraph<NarrowMoleculeIndex>&, const std::vector<int>&,
    const FastNcvGeneCoordinates&, int, FastNcvAverageStats*);
template Eigen::MatrixXf average_gene_coordinates<WideMoleculeIndex>(
    const MoleculeGraph<WideMoleculeIndex>&, const std::vector<int>&,
    const FastNcvGeneCoordinates&, int, FastNcvAverageStats*);
template std::vector<std::uint32_t> fast_ncv_colors<NarrowMoleculeIndex>(
    const MoleculeData&, Eigen::MatrixXd, int, const NcvBasisModel*,
    const MoleculeGraph<NarrowMoleculeIndex>*);
template std::vector<std::uint32_t> fast_ncv_colors<WideMoleculeIndex>(
    const MoleculeData&, Eigen::MatrixXd, int, const NcvBasisModel*,
    const MoleculeGraph<WideMoleculeIndex>*);

} // namespace baysor
