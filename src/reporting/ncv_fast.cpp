#include "baysor/reporting/ncv_fast.h"
#include "baysor/processing/data_processing/neighborhood_composition.h"
#include "baysor/processing/data_processing/umap_wrappers.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/thread_pool.h"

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

/// Evenly spaced molecule IDs (all molecules when n <= sample_size).
std::vector<std::int64_t> even_sample(std::int64_t n, std::int64_t sample_size) {
    return fast_ncv_rotation_sample_ids(n, sample_size);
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

template<int D, class IdxT>
void calibrate_rounds_impl(const MoleculeGraph<IdxT>& graph, const std::array<const double*, D>& coords,
                           const std::vector<std::int64_t>& sample, int max_rounds,
                           FastNcvCalibration& result) {
    constexpr int C = D + 1;
    const std::int64_t n = graph.n_molecules();
    std::vector<float> x(static_cast<std::size_t>(n) * C, 0.0f);
    std::vector<float> y(static_cast<std::size_t>(n) * C);
    auto mean_variance = [&]() {
        double total = 0.0;
        for (std::int64_t id : sample) {
            const float* xi = x.data() + static_cast<std::size_t>(id) * C;
            double mean_sq = 0.0;
            for (int d = 0; d < D; ++d) mean_sq += static_cast<double>(xi[d]) * xi[d];
            total += std::max(static_cast<double>(xi[D]) - mean_sq, 0.0);
        }
        return sample.empty() ? 0.0 : total / static_cast<double>(sample.size());
    };

    double first_spread = 0.0;
    for (int t = 1; t <= max_rounds; ++t) {
        moment_round<D>(graph, coords, x.data(), y.data());
        std::swap(x, y);
        const double spread = mean_variance();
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

std::vector<std::int64_t> fast_ncv_rotation_sample_ids(std::int64_t n, std::int64_t sample_size) {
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
    if (result.n_used == 0 || n_components == 0) return result;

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
    return result;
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
    const auto knn = use_wide_molecule_ids(n) ? knn_parallel<WideMoleculeIndex>(pos, sample_pos, k).distances
                                              : knn_parallel<NarrowMoleculeIndex>(pos, sample_pos, k).distances;
    const double floor = dist_floor > 0 ? dist_floor : 1e-15;
    double target = 0.0;
    for (std::int64_t s = 0; s < n_sample; ++s) {
        const double* dist = knn.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(k);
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

FastNcvCalibration fast_ncv_calibration_target(
    const Eigen::MatrixXd& pos,
    int k_neighbors,
    double dist_floor,
    std::int64_t sample_size
) {
    FastNcvCalibration result;
    const std::int64_t n = static_cast<std::int64_t>(pos.cols());
    if (n == 0) return result;
    const std::vector<std::int64_t> sample = even_sample(n, sample_size);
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
    const std::vector<std::int64_t> sample = even_sample(n, cal.sample_size);
    if (static_cast<std::int64_t>(z.size()) == n) {
        calibrate_rounds_impl<3>(graph, std::array<const double*, 3>{x.data(), y.data(), z.data()},
                                 sample, max_rounds, cal);
    } else {
        calibrate_rounds_impl<2>(graph, std::array<const double*, 2>{x.data(), y.data()},
                                 sample, max_rounds, cal);
    }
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
    max_rounds = std::max(1, max_rounds);
    if (n == 0 || sample.empty() || static_cast<std::int64_t>(x.size()) != n ||
        static_cast<std::int64_t>(y.size()) != n) {
        return;
    }
    if (static_cast<std::int64_t>(curve.spread_sum.size()) < max_rounds) {
        curve.spread_sum.resize(static_cast<std::size_t>(max_rounds), 0.0);
    }
    // The same per-round moments as calibrate_rounds_impl, with the summed
    // spread written into the piece's curve instead of the stopping rule.
    if (static_cast<std::int64_t>(z.size()) == n) {
        constexpr int D = 3;
        constexpr int C = D + 1;
        std::vector<float> a(static_cast<std::size_t>(n) * C, 0.0f);
        std::vector<float> b(static_cast<std::size_t>(n) * C);
        const std::array<const double*, 3> coords{x.data(), y.data(), z.data()};
        auto mean_variance = [&]() {
            double total = 0.0;
            for (std::int64_t id : sample) {
                const float* xi = a.data() + static_cast<std::size_t>(id) * C;
                double mean_sq = 0.0;
                for (int d = 0; d < D; ++d) mean_sq += static_cast<double>(xi[d]) * xi[d];
                total += std::max(static_cast<double>(xi[D]) - mean_sq, 0.0);
            }
            return total;
        };
        for (int t = 0; t < max_rounds; ++t) {
            moment_round<D>(graph, coords, a.data(), b.data());
            std::swap(a, b);
            curve.spread_sum[static_cast<std::size_t>(t)] += mean_variance();
        }
    } else {
        constexpr int D = 2;
        constexpr int C = D + 1;
        std::vector<float> a(static_cast<std::size_t>(n) * C, 0.0f);
        std::vector<float> b(static_cast<std::size_t>(n) * C);
        const std::array<const double*, 2> coords{x.data(), y.data()};
        auto mean_variance = [&]() {
            double total = 0.0;
            for (std::int64_t id : sample) {
                const float* xi = a.data() + static_cast<std::size_t>(id) * C;
                double mean_sq = 0.0;
                for (int d = 0; d < D; ++d) mean_sq += static_cast<double>(xi[d]) * xi[d];
                total += std::max(static_cast<double>(xi[D]) - mean_sq, 0.0);
            }
            return total;
        };
        for (int t = 0; t < max_rounds; ++t) {
            moment_round<D>(graph, coords, a.data(), b.data());
            std::swap(a, b);
            curve.spread_sum[static_cast<std::size_t>(t)] += mean_variance();
        }
    }
    curve.sample_size += static_cast<std::int64_t>(sample.size());
}

FastNcvCalibration fast_ncv_calibration_from_curve(
    const FastNcvCalibrationCurve& curve,
    int max_rounds
) {
    FastNcvCalibration result;
    max_rounds = std::max(1, max_rounds);
    if (curve.sample_size <= 0) return result;
    const double n = static_cast<double>(curve.sample_size);
    result.sample_size = curve.sample_size;
    result.target_spread = curve.target_sum / n;
    double first_spread = 0.0;
    for (int t = 1; t <= static_cast<int>(curve.spread_sum.size()) && t <= max_rounds; ++t) {
        const double spread = curve.spread_sum[static_cast<std::size_t>(t - 1)] / n;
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

    // Start of the molecules of unused genes: the molecule-weighted mean of
    // the used gene coordinates (a neutral colour), summed in a fixed order.
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    std::int64_t n_used_mols = 0;
    const int n_genes = static_cast<int>(gene_coords.used.size());
    auto gene_used = [&](int g) {
        return g >= 1 && g <= n_genes && gene_coords.used[static_cast<std::size_t>(g - 1)];
    };
    for (std::int64_t i = 0; i < n; ++i) {
        const int g = genes[static_cast<std::size_t>(i)];
        if (!gene_used(g)) continue;
        mean += gene_coords.coords.col(g - 1).cast<double>();
        ++n_used_mols;
    }
    if (n_used_mols > 0) mean /= static_cast<double>(n_used_mols);
    const Eigen::Vector3f fallback = mean.cast<float>();
    if (n_used_mols < n) {
        spdlog::info("NCV colours (fast): {} molecules of genes without an NCV gene vector start "
                     "at the mean colour.", n - n_used_mols);
    }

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

/// Lab -> linear sRGB, the same constants as color_utils.cpp's lab_to_hex.
/// Used only for the gamut test (the hex conversion adds gamma and clamping).
bool lab_in_srgb_gamut(double L, double a, double b) {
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
    const double r = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
    const double g = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z;
    const double bl = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;
    return r >= 0.0 && r <= 1.0 && g >= 0.0 && g <= 1.0 && bl >= 0.0 && bl <= 1.0;
}

double median_axis(const Eigen::MatrixXf& coords, int row) {
    const std::int64_t n = static_cast<std::int64_t>(coords.cols());
    if (n == 0) return 0.0;
    std::vector<double> values(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        values[static_cast<std::size_t>(i)] = coords(row, static_cast<Eigen::Index>(i));
    }
    std::sort(values.begin(), values.end());
    const std::int64_t mid = n / 2;
    if (n % 2 == 1) return values[static_cast<std::size_t>(mid)];
    return 0.5 * (values[static_cast<std::size_t>(mid - 1)] + values[static_cast<std::size_t>(mid)]);
}

/// Quantile of one row, linear interpolation at p (n - 1), as
/// color_utils.cpp's quantile_vec.
double quantile_row(const Eigen::MatrixXd& values, int row, double p) {
    const std::int64_t n = static_cast<std::int64_t>(values.cols());
    if (n == 0) return 0.0;
    std::vector<double> sorted(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        sorted[static_cast<std::size_t>(i)] = values(row, static_cast<Eigen::Index>(i));
    }
    std::sort(sorted.begin(), sorted.end());
    const double idx = p * static_cast<double>(n - 1);
    const std::int64_t lo = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::floor(idx)), 0, n - 1);
    const std::int64_t hi = std::min(lo + 1, n - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[static_cast<std::size_t>(lo)] * (1.0 - frac) +
           sorted[static_cast<std::size_t>(hi)] * frac;
}

/// u = axes^T (x - center), one column per molecule.
Eigen::MatrixXd principal_coordinates(const Eigen::MatrixXf& coords,
                                      const Eigen::Vector3d& center,
                                      const Eigen::Matrix3d& axes) {
    const std::int64_t n = static_cast<std::int64_t>(coords.cols());
    Eigen::MatrixXd u(3, n);
    for (std::int64_t i = 0; i < n; ++i) {
        const Eigen::Vector3d x = coords.col(static_cast<Eigen::Index>(i)).cast<double>() - center;
        u.col(static_cast<Eigen::Index>(i)) = axes.transpose() * x;
    }
    return u;
}

/// The rotated Lab-direction columns for the rotation `angle_degrees` and
/// `light_sign`, from u (principal coordinates after the middle shift).
Eigen::MatrixXd rotated_columns(const Eigen::MatrixXd& u, int angle_degrees, int light_sign,
                                const std::vector<std::int64_t>* ids = nullptr) {
    const double theta = static_cast<double>(angle_degrees) * kPi / 180.0;
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const std::int64_t n = static_cast<std::int64_t>(u.cols());
    const std::int64_t m = ids ? static_cast<std::int64_t>(ids->size()) : n;
    Eigen::MatrixXd w(3, m);
    for (std::int64_t j = 0; j < m; ++j) {
        const std::int64_t i = ids ? (*ids)[static_cast<std::size_t>(j)] : j;
        const double u0 = u(0, static_cast<Eigen::Index>(i));
        const double u1 = u(1, static_cast<Eigen::Index>(i));
        const double u2 = u(2, static_cast<Eigen::Index>(i));
        // Hue-first: v = (u2, u0, u1), then the a-b plane rotation and the
        // L sign.
        w(0, static_cast<Eigen::Index>(j)) = static_cast<double>(light_sign) * u2;
        w(1, static_cast<Eigen::Index>(j)) = c * u0 - s * u1;
        w(2, static_cast<Eigen::Index>(j)) = s * u0 + c * u1;
    }
    return w;
}

} // namespace

double fast_ncv_fit_scale(
    const Eigen::MatrixXd& w,
    double l0,
    double max_outside_share,
    int iterations
) {
    const std::int64_t n = static_cast<std::int64_t>(w.cols());
    if (n == 0) return 0.0;
    auto outside_share = [&](double s) {
        std::int64_t outside = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            const double L = l0 + s * w(0, static_cast<Eigen::Index>(i));
            const double a = s * w(1, static_cast<Eigen::Index>(i));
            const double b = s * w(2, static_cast<Eigen::Index>(i));
            if (!lab_in_srgb_gamut(L, a, b)) ++outside;
        }
        return static_cast<double>(outside) / static_cast<double>(n);
    };

    // Largest s with at most max_outside_share outside; hi doubles until it
    // is outside, lo stays inside. The last evaluated mid is the answer.
    double lo = 0.0;
    double hi = 1.0;
    for (int e = 0; e < 60 && outside_share(hi) <= max_outside_share; ++e) hi *= 2.0;
    if (outside_share(hi) <= max_outside_share) return hi;
    for (int it = 0; it < std::max(iterations, 0); ++it) {
        const double mid = 0.5 * (lo + hi);
        if (outside_share(mid) <= max_outside_share) lo = mid;
        else hi = mid;
    }
    return lo;
}

FastNcvColourMap fit_fast_ncv_colour_map(
    const Eigen::MatrixXf& coords,
    double l0,
    double max_outside_share
) {
    FastNcvColourMap map;
    map.l0 = l0;
    const std::int64_t n = static_cast<std::int64_t>(coords.cols());
    if (n == 0) return map;

    for (int r = 0; r < 3; ++r) map.center(r) = median_axis(coords, r);

    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (std::int64_t i = 0; i < n; ++i) {
        const Eigen::Vector3d d = coords.col(static_cast<Eigen::Index>(i)).cast<double>() - map.center;
        covariance.noalias() += d * d.transpose();
    }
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

    Eigen::MatrixXd u = principal_coordinates(coords, map.center, map.axes);
    for (int r = 0; r < 3; ++r) {
        map.middle(r) = 0.5 * (quantile_row(u, r, 0.02) + quantile_row(u, r, 0.98));
        u.row(r).array() -= map.middle(r);
    }

    const std::vector<std::int64_t> sample = fast_ncv_rotation_sample_ids(
        n, std::min<std::int64_t>(n, kFastNcvRotationSearchSample));
    double best_scale = -1.0;
    for (int degrees = 0; degrees < 360; degrees += kFastNcvRotationStepDegrees) {
        for (int light_sign : {1, -1}) {
            const Eigen::MatrixXd w = rotated_columns(u, degrees, light_sign, &sample);
            const double scale = fast_ncv_fit_scale(
                w, l0, max_outside_share, kFastNcvRotationSearchIterations);
            if (best_scale < 0.0 ||
                scale > best_scale + kFastNcvRotationTieTolerance * scale) {
                best_scale = scale;
                map.angle_degrees = degrees;
                map.light_sign = light_sign;
            }
        }
    }

    const Eigen::MatrixXd w = rotated_columns(u, map.angle_degrees, map.light_sign);
    map.scale = fast_ncv_fit_scale(w, l0, max_outside_share, kFastNcvScaleSearchIterations);
    return map;
}

Eigen::MatrixXd apply_fast_ncv_colour_map(const Eigen::MatrixXf& coords, const FastNcvColourMap& map) {
    const std::int64_t n = static_cast<std::int64_t>(coords.cols());
    Eigen::MatrixXd u = principal_coordinates(coords, map.center, map.axes);
    for (int r = 0; r < 3; ++r) u.row(r).array() -= map.middle(r);
    const Eigen::MatrixXd w = rotated_columns(u, map.angle_degrees, map.light_sign);
    Eigen::MatrixXd lab(3, n);
    lab.row(0) = map.scale * w.row(0);
    lab.row(0).array() += map.l0;
    lab.row(1) = map.scale * w.row(1);
    lab.row(2) = map.scale * w.row(2);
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

std::vector<std::string> fast_ncv_oriented_colors(
    Eigen::MatrixXf&& coords,
    double l0,
    double max_outside_share,
    double* outside
) {
    const FastNcvColourMap map = fit_fast_ncv_colour_map(coords, l0, max_outside_share);
    Eigen::MatrixXd lab = apply_fast_ncv_colour_map(coords, map);
    coords = Eigen::MatrixXf();
    if (outside) *outside = fast_ncv_outside_gamut_share(lab);
    return embedding_to_hex(lab);
}

Eigen::MatrixXf fast_ncv_gene_vectors(
    const Eigen::MatrixXd& pos,
    const std::vector<int>& genes,
    int n_genes,
    const std::vector<double>& confidence,
    int gene_k,
    int basis_sample_size,
    const NcvProjectedModel* shared_model,
    double* dist_floor
) {
    if (shared_model && shared_model->basis.spatial_k == gene_k &&
        shared_model->basis.gene_emb_t.cols() > 0) {
        spdlog::info("NCV colours (fast): using the gene vectors of the molecule clustering.");
        if (dist_floor) *dist_floor = shared_model->basis.distance_floor;
        return shared_model->basis.gene_emb_t;
    }
    if (shared_model && shared_model->basis.spatial_k != gene_k) {
        spdlog::info(
            "Ignoring precomputed NCV model because its gene neighbourhood differs "
            "(model k={}, fast gene k_g={}).",
            shared_model->basis.spatial_k, gene_k
        );
    }
    NcvBasisModel model = fit_ncv_basis_model(
        pos, genes, n_genes, confidence, gene_k, basis_sample_size, 20,
        /*project_basis=*/false);
    if (dist_floor) *dist_floor = model.distance_floor;
    return std::move(model.gene_emb_t);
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

} // namespace baysor
