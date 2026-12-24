#include "baysor/processing/data_processing/gene_filter.h"

#include "baysor/processing/models/molecule_index.h"
#include "baysor/processing/utils/utils.h"
#include "baysor/utils/file_io.h"
#include "baysor/utils/thread_pool.h"
#include "baysor/utils/xoshiro.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <irlba/compute.hpp>
#include <third_party/nanoflann.hpp>
#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace baysor {

namespace {

using SpMat = Eigen::SparseMatrix<double>;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = 3.14159265358979323846;  // == numpy.pi

// ---------------------------------------------------------------------------
// k-NN on the x/y plane
// ---------------------------------------------------------------------------

struct XyAdaptor {
    const std::vector<double>& x;
    const std::vector<double>& y;
    size_t kdtree_get_point_count() const { return x.size(); }
    double kdtree_get_pt(size_t idx, size_t dim) const { return dim == 0 ? x[idx] : y[idx]; }
    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

template <class IdxT>
using XyTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, XyAdaptor>, XyAdaptor, 2, IdxT>;

using NcvRow = std::vector<std::pair<int, double>>;

// The `count` rows of the block nearest to `pt`, fewer only when the block is
// smaller. Of the rows tied at the last distance the first ones are taken: which
// of them the tree returns depends on its point set, so on the chunk cut, and
// the k-means below amplifies a single different neighbour. `idx` starts with
// the rows, ordered by (distance, row); returns their number.
template <class IdxT>
int nearest_rows(const XyTree<IdxT>& tree, const double* pt, int count, std::vector<IdxT>& idx,
                 std::vector<double>& dist) {
    // One hit more shows whether the last distance is tied.
    idx.resize(static_cast<size_t>(count) + 1);
    dist.resize(static_cast<size_t>(count) + 1);
    nanoflann::KNNResultSet<double, IdxT> rs(static_cast<IdxT>(count + 1));
    rs.init(idx.data(), dist.data());
    tree.findNeighbors(rs, pt, nanoflann::SearchParameters(0.0f, true));
    const int found = static_cast<int>(rs.size());
    if (found <= count ||
        dist[static_cast<size_t>(count)] > dist[static_cast<size_t>(count - 1)]) {
        const int n = std::min(found, count);
        sort_tied_runs_by_index(idx.data(), dist.data(), n);
        return n;
    }
    thread_local std::vector<nanoflann::ResultItem<IdxT, double>> within;
    tree.radiusSearch(pt,
                      std::nextafter(dist[static_cast<size_t>(count - 1)],
                                     std::numeric_limits<double>::infinity()),
                      within, nanoflann::SearchParameters(0.0f, false));
    std::sort(within.begin(), within.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second < b.second : a.first < b.first;
    });
    for (int j = 0; j < count; ++j) idx[static_cast<size_t>(j)] = within[static_cast<size_t>(j)].first;
    return count;
}

// Hellinger NCV of one molecule of the block: sqrt(count_g / n_nb) over the
// genes of its k nearest other molecules (0-based gene ids, sorted).
template <class IdxT>
void ncv_row(const XyTree<IdxT>& tree, const GeneFilterBlock& block, std::int64_t i, int k,
             NcvRow& out) {
    thread_local std::vector<IdxT> idx;
    thread_local std::vector<double> dist;
    out.clear();
    const double pt[2] = {block.x[static_cast<size_t>(i)], block.y[static_cast<size_t>(i)]};
    const int found = nearest_rows(tree, pt, k + 1, idx, dist);
    // The molecule itself is not its own neighbour; without it among the
    // hits (many duplicates at one position) the farthest hit is dropped.
    int self_pos = -1;
    for (int j = 0; j < found; ++j) {
        if (idx[static_cast<size_t>(j)] == static_cast<IdxT>(i)) { self_pos = j; break; }
    }
    if (self_pos < 0) self_pos = found - 1;
    int n_nb = 0;
    for (int j = 0; j < found; ++j) {
        if (j == self_pos) continue;
        const int g = block.genes[static_cast<size_t>(idx[static_cast<size_t>(j)])] - 1;
        if (g < 0) continue;
        ++n_nb;
        bool merged = false;
        for (auto& e : out) {
            if (e.first == g) { e.second += 1.0; merged = true; break; }
        }
        if (!merged) out.emplace_back(g, 1.0);
    }
    std::sort(out.begin(), out.end());
    for (auto& e : out) e.second = std::sqrt(e.second / n_nb);
}

// Build the block's x/y tree and hand it to `f`.
template <class F>
void with_xy_tree(const GeneFilterBlock& block, F&& f) {
    with_molecule_index(static_cast<std::int64_t>(block.x.size()), [&](auto tag) {
        using IdxT = typename decltype(tag)::type;
        XyAdaptor adaptor{block.x, block.y};
        XyTree<IdxT> tree(2, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(10));
        tree.buildIndex();
        f(tree);
    });
}

bool counts_row(const GeneFilterBlock& block, std::size_t row) {
    return block.core.empty() || block.core[row] != 0;
}

// X' for irlba, X = genes x sample (see molecule_clustering_ica.cpp): every
// output entry is one serial dot product, so the products do not depend on
// the thread count.
class SparseTransposeOperator {
public:
    SparseTransposeOperator(const SpMat& x, const SpMat& x_t) : x_(x), x_t_(x_t) {}
    Eigen::Index rows() const { return x_.cols(); }
    Eigen::Index cols() const { return x_.rows(); }
    struct Workspace {};
    struct AdjointWorkspace {};
    Workspace workspace() const { return {}; }
    AdjointWorkspace adjoint_workspace() const { return {}; }
    template <class Right>
    void multiply(const Right& rhs, Workspace&, Eigen::VectorXd& out) const { column_dots(x_, rhs, out); }
    template <class Right>
    void adjoint_multiply(const Right& rhs, AdjointWorkspace&, Eigen::VectorXd& out) const {
        column_dots(x_t_, rhs, out);
    }
    template <class EigenMatrix>
    EigenMatrix realize() const { return EigenMatrix(x_t_); }

private:
    template <class Right>
    static void column_dots(const SpMat& m, const Right& rhs, Eigen::VectorXd& out) {
        out.resize(m.cols());
        parallel_for(0, m.cols(), 64, [&](std::int64_t j) {
            double sum = 0.0;
            for (SpMat::InnerIterator it(m, static_cast<Eigen::Index>(j)); it; ++it)
                sum += it.value() * rhs.coeff(it.row());
            out(j) = sum;
        });
    }
    const SpMat& x_;
    const SpMat& x_t_;
};

double uniform01(Xoshiro256pp& rng) {
    return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

std::uint64_t uniform_below(Xoshiro256pp& rng, std::uint64_t n) {
    // Lemire-free rejection sampling, unbiased.
    const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() -
                                std::numeric_limits<std::uint64_t>::max() % n;
    std::uint64_t v;
    do { v = rng(); } while (v >= limit);
    return v % n;
}

double sq_dist(const double* a, const double* b, int d) {
    double s = 0.0;
    for (int j = 0; j < d; ++j) {
        const double t = a[j] - b[j];
        s += t * t;
    }
    return s;
}

int nearest_centroid(const double* p, const std::vector<double>& centroids, int k, int d,
                     double* best_dist = nullptr) {
    int best = 0;
    double bd = kInf;
    for (int c = 0; c < k; ++c) {
        const double dd = sq_dist(p, centroids.data() + static_cast<size_t>(c) * d, d);
        if (dd < bd) { bd = dd; best = c; }
    }
    if (best_dist) *best_dist = bd;
    return best;
}

// `s` distinct positions of [0, n), sorted: the first `s` steps of a
// Fisher-Yates shuffle, holding only the positions it has moved.
std::vector<std::int64_t> sample_positions(std::int64_t n, int s, std::uint64_t seed) {
    std::vector<std::int64_t> out(static_cast<size_t>(s));
    if (s >= n) {
        std::iota(out.begin(), out.end(), std::int64_t{0});
        return out;
    }
    Xoshiro256pp rng(seed);
    std::unordered_map<std::int64_t, std::int64_t> moved;
    moved.reserve(static_cast<size_t>(s) * 2);
    auto at = [&](std::int64_t i) {
        const auto it = moved.find(i);
        return it == moved.end() ? i : it->second;
    };
    for (std::int64_t i = 0; i < s; ++i) {
        const auto j = i + static_cast<std::int64_t>(
                               uniform_below(rng, static_cast<std::uint64_t>(n - i)));
        out[static_cast<size_t>(i)] = at(j);
        moved[j] = at(i);
    }
    std::sort(out.begin(), out.end());
    return out;
}

const char* status_name(bool kept) { return kept ? "kept" : "NA"; }

std::string per_filter_status(bool enabled, bool kept) {
    return enabled ? (kept ? "kept" : "hidden") : "off";
}

std::string score_text(double sc) {
    if (std::isnan(sc)) return "NA";
    if (std::isinf(sc)) return "Inf";
    return fmt::format("{}", sc);
}

} // namespace

// ============================================================================
// Filter resolution
// ============================================================================

int resolve_gene_filter_per_cluster(int requested, int n_genes, bool has_gene_map) {
    if (has_gene_map) return 0;
    if (requested == gene_filter_per_cluster_auto)
        return n_genes >= gene_filter_auto_min_genes ? gene_filter_auto_top_genes : 0;
    return requested;
}

int resolve_gene_filter_top_n(int requested, bool has_gene_map) {
    return has_gene_map ? 0 : requested;
}

namespace detail {

// ============================================================================
// Depth estimate and cap (make_na_maps.depth_stats / depth_cap celltarget)
// ============================================================================

GeneFilterDepth gene_filter_depth(std::int64_t n_molecules, double area, int prior_units,
                                  double scale) {
    GeneFilterDepth out;
    if (n_molecules <= 0) return out;
    const double n = static_cast<double>(n_molecules);
    if (area > 0 && scale > 0) out.molecules_per_cell_density = n / area * kPi * scale * scale;

    out.prior_units = prior_units;
    if (prior_units > 0) out.molecules_per_cell_prior = n / static_cast<double>(prior_units);

    const double dens = out.molecules_per_cell_density;
    const double prior = out.molecules_per_cell_prior;
    if (prior > 0 && dens > 0 && prior < GeneFilterConstants::small_prior_ratio * dens) {
        out.molecules_per_cell = dens;
        out.source = "density (prior units too small)";
    } else if (prior > 0) {
        out.molecules_per_cell = prior;
        out.source = "prior";
    } else {
        out.molecules_per_cell = dens;
        out.source = dens > 0 ? "density" : "";
    }
    return out;
}

double gene_filter_depth_cap(double molecules_per_cell, double cell_target) {
    if (!(molecules_per_cell > 0)) return GeneFilterConstants::cap_min;
    const double cap = 1.0 - cell_target / molecules_per_cell;
    return std::clamp(cap, GeneFilterConstants::cap_min, GeneFilterConstants::cap_max);
}

// ============================================================================
// Per-cluster ranks and the cap loop (make_capped_maps.perclust_best_rank,
// cap_keep)
// ============================================================================

std::vector<double> per_cluster_best_rank(const std::vector<double>& counts, int n_clusters,
                                          const std::vector<double>& n, const std::vector<double>& pi,
                                          const std::vector<char>& eligible, int support) {
    const int n_genes = static_cast<int>(n.size());
    std::vector<double> best(static_cast<size_t>(n_genes), kInf);
    std::vector<int> cand;
    std::vector<double> enrich(static_cast<size_t>(n_genes), 0.0);
    for (int k = 0; k < n_clusters; ++k) {
        cand.clear();
        for (int g = 0; g < n_genes; ++g) {
            if (!eligible[static_cast<size_t>(g)]) continue;
            const double o = counts[static_cast<size_t>(g) * n_clusters + k];
            if (o < support) continue;
            cand.push_back(g);
            const double p = n[static_cast<size_t>(g)] > 0 ? o / n[static_cast<size_t>(g)] : 0.0;
            enrich[static_cast<size_t>(g)] = pi[static_cast<size_t>(k)] > 0 ? p / pi[static_cast<size_t>(k)] : 0.0;
        }
        // enrichment descending, then the in-cluster count, then gene order
        std::sort(cand.begin(), cand.end(), [&](int a, int b) {
            const double ea = enrich[static_cast<size_t>(a)], eb = enrich[static_cast<size_t>(b)];
            if (ea != eb) return ea > eb;
            const double oa = counts[static_cast<size_t>(a) * n_clusters + k];
            const double ob = counts[static_cast<size_t>(b) * n_clusters + k];
            if (oa != ob) return oa > ob;
            return a < b;
        });
        for (size_t r = 0; r < cand.size(); ++r) {
            double& b = best[static_cast<size_t>(cand[r])];
            b = std::min(b, static_cast<double>(r + 1));
        }
    }
    return best;
}

int cap_keep(std::vector<char>& keep, const std::vector<int>& order, const std::vector<double>& n,
             double total, double cap) {
    double kept = 0.0;
    for (size_t g = 0; g < keep.size(); ++g) if (keep[g]) kept += n[g];
    double hidden = total - kept;
    int unhidden = 0;
    if (!(hidden > cap * total)) return 0;
    for (int g : order) {
        if (hidden <= cap * total) break;
        if (!keep[static_cast<size_t>(g)]) {
            keep[static_cast<size_t>(g)] = 1;
            hidden -= n[static_cast<size_t>(g)];
            ++unhidden;
        }
    }
    return unhidden;
}

// ============================================================================
// k-means (Lloyd, k-means++ seeding, best of `restarts`)
// ============================================================================

std::vector<double> kmeans_lloyd(const std::vector<double>& points, int n, int d, int k,
                                 int restarts, std::uint64_t seed, int max_iters) {
    if (n <= 0 || d <= 0 || k <= 0) return {};
    k = std::min(k, n);
    Xoshiro256pp rng(seed);
    std::vector<double> best_centroids;
    double best_inertia = kInf;
    std::vector<int> assign(static_cast<size_t>(n));
    std::vector<double> dist(static_cast<size_t>(n));
    for (int r = 0; r < std::max(1, restarts); ++r) {
        // k-means++ seeding
        std::vector<double> cent(static_cast<size_t>(k) * d);
        const auto first = static_cast<int>(uniform_below(rng, static_cast<std::uint64_t>(n)));
        std::copy_n(points.data() + static_cast<size_t>(first) * d, d, cent.data());
        for (int i = 0; i < n; ++i)
            dist[static_cast<size_t>(i)] = sq_dist(points.data() + static_cast<size_t>(i) * d, cent.data(), d);
        for (int c = 1; c < k; ++c) {
            double total = 0.0;
            for (double v : dist) total += v;
            int pick = n - 1;
            if (total > 0) {
                const double target = uniform01(rng) * total;
                double acc = 0.0;
                for (int i = 0; i < n; ++i) {
                    acc += dist[static_cast<size_t>(i)];
                    if (acc > target) { pick = i; break; }
                }
            } else {
                pick = static_cast<int>(uniform_below(rng, static_cast<std::uint64_t>(n)));
            }
            double* dst = cent.data() + static_cast<size_t>(c) * d;
            std::copy_n(points.data() + static_cast<size_t>(pick) * d, d, dst);
            for (int i = 0; i < n; ++i) {
                const double dd = sq_dist(points.data() + static_cast<size_t>(i) * d, dst, d);
                if (dd < dist[static_cast<size_t>(i)]) dist[static_cast<size_t>(i)] = dd;
            }
        }
        // Lloyd iterations
        std::fill(assign.begin(), assign.end(), -1);
        std::vector<int> new_assign(static_cast<size_t>(n));
        for (int it = 0; it < max_iters; ++it) {
            parallel_for(0, n, 1024, [&](std::int64_t i) {
                double dd;
                new_assign[static_cast<size_t>(i)] =
                    nearest_centroid(points.data() + static_cast<size_t>(i) * d, cent, k, d, &dd);
                dist[static_cast<size_t>(i)] = dd;
            });
            const bool changed = new_assign != assign;
            assign.swap(new_assign);
            if (!changed) break;
            std::vector<double> sums(static_cast<size_t>(k) * d, 0.0);
            std::vector<int> sizes(static_cast<size_t>(k), 0);
            for (int i = 0; i < n; ++i) {
                const int c = assign[static_cast<size_t>(i)];
                ++sizes[static_cast<size_t>(c)];
                const double* p = points.data() + static_cast<size_t>(i) * d;
                double* s = sums.data() + static_cast<size_t>(c) * d;
                for (int j = 0; j < d; ++j) s[j] += p[j];
            }
            for (int c = 0; c < k; ++c) {
                double* dst = cent.data() + static_cast<size_t>(c) * d;
                if (sizes[static_cast<size_t>(c)] > 0) {
                    const double* s = sums.data() + static_cast<size_t>(c) * d;
                    for (int j = 0; j < d; ++j) dst[j] = s[j] / sizes[static_cast<size_t>(c)];
                } else {
                    // Empty cluster: move it to the point farthest from its centroid.
                    int far = 0;
                    for (int i = 1; i < n; ++i)
                        if (dist[static_cast<size_t>(i)] > dist[static_cast<size_t>(far)]) far = i;
                    std::copy_n(points.data() + static_cast<size_t>(far) * d, d, dst);
                    dist[static_cast<size_t>(far)] = 0.0;
                }
            }
        }
        double inertia = 0.0;
        for (int i = 0; i < n; ++i) {
            double dd;
            nearest_centroid(points.data() + static_cast<size_t>(i) * d, cent, k, d, &dd);
            inertia += dd;
        }
        if (inertia < best_inertia) {
            best_inertia = inertia;
            best_centroids = cent;
        }
    }
    return best_centroids;
}

// ============================================================================
// First-pass molecule clusters (make_learned_maps.first_pass_clusters)
// ============================================================================

void first_pass_clusters(
    const GeneFilterInput& input, int seed,
    const std::function<void(const GeneFilterBlock&, const std::vector<int>&)>& visit,
    int ncv_k, int svd_rank, int sample_size, int n_clusters) {
    const std::int64_t n = input.n_molecules;
    const int n_genes = static_cast<int>(input.gene_counts.size());
    // One block is loaded once and read by both passes.
    GeneFilterBlock only;
    if (input.n_blocks == 1) only = input.load_block(0);
    auto for_each_block = [&](auto&& f) {
        for (int b = 0; b < input.n_blocks; ++b) {
            if (input.n_blocks == 1) {
                f(only);
            } else {
                const GeneFilterBlock block = input.load_block(b);
                f(block);
            }
        }
    };
    if (n < 2 || n_genes <= 0 || n_clusters <= 1) {
        for_each_block([&](const GeneFilterBlock& block) {
            std::vector<int> labels(block.x.size(), -1);
            for (size_t i = 0; i < labels.size(); ++i) {
                if (counts_row(block, i)) labels[i] = 0;
            }
            visit(block, labels);
        });
        return;
    }
    const int k = static_cast<int>(std::min<std::int64_t>(ncv_k, n - 1));

    // 1. Sample (without replacement), in input order.
    const int s = static_cast<int>(std::min<std::int64_t>(n, sample_size));
    const std::vector<std::int64_t> sample =
        sample_positions(n, s, static_cast<std::uint64_t>(seed) * 2 + 1);

    // 2. NCVs of the sample as the columns of X (genes x s).
    std::vector<NcvRow> rows(static_cast<size_t>(s));
    for_each_block([&](const GeneFilterBlock& block) {
        std::vector<std::pair<std::int64_t, int>> wanted;  // (row of the block, sample column)
        for (size_t i = 0; i < block.x.size(); ++i) {
            if (!counts_row(block, i)) continue;
            const std::int64_t pos = block.rank.empty() ? static_cast<std::int64_t>(i)
                                                        : block.rank[i];
            const auto it = std::lower_bound(sample.begin(), sample.end(), pos);
            if (it == sample.end() || *it != pos) continue;
            wanted.emplace_back(static_cast<std::int64_t>(i),
                                static_cast<int>(it - sample.begin()));
        }
        if (wanted.empty()) return;
        with_xy_tree(block, [&](const auto& tree) {
            parallel_for(0, static_cast<std::int64_t>(wanted.size()), 256, [&](std::int64_t w) {
                const auto& [row, column] = wanted[static_cast<size_t>(w)];
                ncv_row(tree, block, row, k, rows[static_cast<size_t>(column)]);
            });
        });
    });
    std::vector<Eigen::Triplet<double>> trip;
    for (int r = 0; r < s; ++r)
        for (const auto& [g, v] : rows[static_cast<size_t>(r)]) trip.emplace_back(g, r, v);
    SpMat X(n_genes, s);
    X.setFromTriplets(trip.begin(), trip.end());
    trip.clear();
    trip.shrink_to_fit();
    const SpMat X_t = X.transpose();

    // 3. Truncated SVD of the uncentred sample NCVs: V (genes x rank).
    const int rank = std::max(1, std::min({svd_rank, n_genes, s}));
    Eigen::MatrixXd V;
    if (rank >= std::min(n_genes, s)) {
        // The SVD spans the whole row space: any orthonormal basis of it gives
        // the same distances; use the dense SVD of the small matrix.
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(Eigen::MatrixXd(X_t), Eigen::ComputeThinV);
        V = svd.matrixV().leftCols(rank);
    } else {
        const SparseTransposeOperator op(X, X_t);
        irlba::Options opt;
        opt.convergence_tolerance = 1e-10;
        opt.max_iterations = 10000;
        opt.seed = 42 + static_cast<std::uint64_t>(seed);
        opt.cap_number = true;
        Eigen::MatrixXd U;
        Eigen::VectorXd D;
        const auto stats = irlba::compute(op, rank, U, V, D, opt);
        if (!stats.first) spdlog::warn("Gene filter: the truncated SVD of the first pass did not fully converge.");
    }
    const int d = static_cast<int>(V.cols());

    // l2-normalised embedding of one molecule (zero rows stay zero)
    auto embed = [&](const NcvRow& row, double* z) {
        std::fill(z, z + d, 0.0);
        for (const auto& [g, v] : row)
            for (int j = 0; j < d; ++j) z[j] += v * V(g, j);
        double nrm = 0.0;
        for (int j = 0; j < d; ++j) nrm += z[j] * z[j];
        nrm = std::sqrt(nrm);
        if (nrm > 0) for (int j = 0; j < d; ++j) z[j] /= nrm;
    };

    // 4. k-means on the sample embedding.
    std::vector<double> Zs(static_cast<size_t>(s) * d);
    parallel_for(0, s, 256, [&](std::int64_t r) {
        embed(rows[static_cast<size_t>(r)], Zs.data() + static_cast<size_t>(r) * d);
    });
    std::vector<NcvRow>().swap(rows);
    const int n_cl = std::min(n_clusters, s);
    const std::vector<double> centroids = kmeans_lloyd(
        Zs, s, d, n_cl, GeneFilterConstants::kmeans_restarts, static_cast<std::uint64_t>(seed) * 2 + 2);
    std::vector<double>().swap(Zs);

    // 5. Every molecule to its nearest centroid.
    for_each_block([&](const GeneFilterBlock& block) {
        std::vector<int> labels(block.x.size(), -1);
        with_xy_tree(block, [&](const auto& tree) {
            parallel_for(0, static_cast<std::int64_t>(block.x.size()), 256, [&](std::int64_t i) {
                if (!counts_row(block, static_cast<size_t>(i))) return;
                thread_local NcvRow row;
                thread_local std::vector<double> z;
                z.resize(static_cast<size_t>(d));
                ncv_row(tree, block, i, k, row);
                embed(row, z.data());
                labels[static_cast<size_t>(i)] = nearest_centroid(z.data(), centroids, n_cl, d);
            });
        });
        visit(block, labels);
    });
}

} // namespace detail

// ============================================================================
// The filter
// ============================================================================

GeneFilterResult compute_gene_filter(const GeneFilterInput& input, double scale,
                                     const GeneFilterOptions& opts, bool has_gene_map) {
    GeneFilterResult res;
    const int n_genes = static_cast<int>(input.gene_counts.size());
    res.n_genes = n_genes;
    res.per_cluster_requested = opts.per_cluster;
    res.top_n_requested = opts.top_n;
    res.per_cluster = resolve_gene_filter_per_cluster(opts.per_cluster, n_genes, has_gene_map);
    res.top_n = resolve_gene_filter_top_n(opts.top_n, has_gene_map);

    res.n_molecules = input.gene_counts;
    for (auto c : res.n_molecules) res.total_molecules += c;

    for (GeneFilterDecision* d : {&res.per_cluster_filter, &res.top_n_filter}) {
        d->keep.assign(static_cast<size_t>(n_genes), 1);
        d->reason.assign(static_cast<size_t>(n_genes), "");
        d->score.assign(static_cast<size_t>(n_genes), std::numeric_limits<double>::quiet_NaN());
    }
    res.per_cluster_filter.enabled = res.per_cluster > 0;
    res.top_n_filter.enabled = res.top_n > 0;
    res.keep.assign(static_cast<size_t>(n_genes), 1);
    res.reason.assign(static_cast<size_t>(n_genes), "");

    if (!res.any_enabled()) {
        if (has_gene_map && (opts.per_cluster != 0 || opts.top_n != 0)) {
            res.off_reason = "--gene-map is given";
        } else {
            if (opts.per_cluster == gene_filter_per_cluster_auto)
                res.off_reason = fmt::format("auto: the panel has {} < {} genes", n_genes,
                                             gene_filter_auto_min_genes);
            else
                res.off_reason = fmt::format("--gene-filter-per-cluster {}", res.per_cluster);
            res.off_reason += "; --gene-filter-top-n 0";
        }
        res.n_kept = n_genes;
        return res;
    }

    std::vector<double> n(static_cast<size_t>(n_genes));
    std::vector<char> surv(static_cast<size_t>(n_genes), 0);
    for (int g = 0; g < n_genes; ++g) {
        n[static_cast<size_t>(g)] = static_cast<double>(res.n_molecules[static_cast<size_t>(g)]);
        surv[static_cast<size_t>(g)] = res.n_molecules[static_cast<size_t>(g)] >= opts.min_molecules;
        if (!surv[static_cast<size_t>(g)]) ++res.n_floor;
    }

    if (res.per_cluster_filter.enabled) {
        GeneFilterDecision& pc = res.per_cluster_filter;
        const std::int64_t n_mols = input.n_molecules;
        const int n_cl = static_cast<int>(std::min<std::int64_t>(
            GeneFilterConstants::n_clusters, std::max<std::int64_t>(1, n_mols)));
        std::vector<double> counts(static_cast<size_t>(n_genes) * n_cl, 0.0);
        std::vector<double> pi(static_cast<size_t>(n_cl), 0.0);
        detail::first_pass_clusters(
            input, opts.seed,
            [&](const GeneFilterBlock& block, const std::vector<int>& labels) {
                for (size_t i = 0; i < labels.size(); ++i) {
                    const int cl = labels[i];
                    if (cl < 0) continue;
                    pi[static_cast<size_t>(cl)] += 1.0;
                    const int g = block.genes[i] - 1;
                    if (g >= 0) counts[static_cast<size_t>(g) * n_cl + cl] += 1.0;
                }
            });
        const double pi_sum = std::accumulate(pi.begin(), pi.end(), 0.0);
        for (auto& p : pi) p = pi_sum > 0 ? p / pi_sum : 0.0;
        const std::vector<double> best = detail::per_cluster_best_rank(
            counts, n_cl, n, pi, surv, GeneFilterConstants::min_support);

        std::vector<char> keep(static_cast<size_t>(n_genes), 0);
        for (int g = 0; g < n_genes; ++g)
            keep[static_cast<size_t>(g)] = surv[static_cast<size_t>(g)] &&
                                           best[static_cast<size_t>(g)] <= res.per_cluster;
        const std::vector<char> uncapped = keep;

        res.depth = detail::gene_filter_depth(input.n_molecules, input.area, input.prior_units,
                                              scale);
        res.cap = detail::gene_filter_depth_cap(res.depth.molecules_per_cell, opts.cell_target);
        const double total = static_cast<double>(res.total_molecules);
        double kept_mols = 0.0;
        for (int g = 0; g < n_genes; ++g) if (keep[static_cast<size_t>(g)]) kept_mols += n[static_cast<size_t>(g)];
        res.uncapped_hidden_fraction = total > 0 ? (total - kept_mols) / total : 0.0;
        res.cap_bound = (total - kept_mols) > res.cap * total;
        std::vector<int> order;
        for (int g = 0; g < n_genes; ++g) if (surv[static_cast<size_t>(g)]) order.push_back(g);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const double ba = best[static_cast<size_t>(a)], bb = best[static_cast<size_t>(b)];
            if (ba != bb) return ba < bb;
            if (n[static_cast<size_t>(a)] != n[static_cast<size_t>(b)]) return n[static_cast<size_t>(a)] > n[static_cast<size_t>(b)];
            return a < b;
        });
        res.unhidden_genes = detail::cap_keep(keep, order, n, total, res.cap);

        for (int g = 0; g < n_genes; ++g) {
            const auto gi = static_cast<size_t>(g);
            pc.keep[gi] = keep[gi];
            pc.score[gi] = surv[gi] ? best[gi] : std::numeric_limits<double>::quiet_NaN();
            if (!surv[gi]) pc.reason[gi] = "floor";
            else if (uncapped[gi]) pc.reason[gi] = "top-per-cluster";
            else if (keep[gi]) pc.reason[gi] = "cap";
            else pc.reason[gi] = "not-top-per-cluster";
        }
        res.first_pass_clusters = n_cl;
        res.sample_size = static_cast<int>(
            std::min<std::int64_t>(input.n_molecules, GeneFilterConstants::sample_size));
        res.svd_rank = std::min({GeneFilterConstants::svd_rank, n_genes, res.sample_size});
        res.ncv_k = static_cast<int>(std::min<std::int64_t>(
            GeneFilterConstants::ncv_k, std::max<std::int64_t>(0, input.n_molecules - 1)));
    }

    if (res.top_n_filter.enabled) {
        GeneFilterDecision& tn = res.top_n_filter;
        std::vector<int> order;
        for (int g = 0; g < n_genes; ++g) if (surv[static_cast<size_t>(g)]) order.push_back(g);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return res.n_molecules[static_cast<size_t>(a)] > res.n_molecules[static_cast<size_t>(b)];
        });
        tn.keep.assign(static_cast<size_t>(n_genes), 0);
        for (int g = 0; g < n_genes; ++g) tn.reason[static_cast<size_t>(g)] = "floor";
        for (size_t r = 0; r < order.size(); ++r) {
            const auto g = static_cast<size_t>(order[r]);
            const bool kept = static_cast<int>(r) < res.top_n;
            tn.keep[g] = kept;
            tn.reason[g] = kept ? "top-n" : "below-top-n";
            tn.score[g] = static_cast<double>(r + 1);
        }
    }

    // The combination: every enabled filter must keep the gene.
    for (int g = 0; g < n_genes; ++g) {
        const auto gi = static_cast<size_t>(g);
        bool kept = true;
        std::vector<std::string> reasons;
        for (const GeneFilterDecision* d : {&res.per_cluster_filter, &res.top_n_filter}) {
            if (!d->enabled) continue;
            kept = kept && d->keep[gi];
            const std::string& reason = d->reason[gi];
            if (!reason.empty() && std::find(reasons.begin(), reasons.end(), reason) == reasons.end())
                reasons.push_back(reason);
        }
        res.keep[gi] = kept ? 1 : 0;
        std::string joined;
        for (size_t i = 0; i < reasons.size(); ++i) {
            if (i) joined += "; ";
            joined += reasons[i];
        }
        res.reason[gi] = joined;
    }

    res.n_kept = 0;
    std::int64_t kept_mols = 0;
    for (int g = 0; g < n_genes; ++g) {
        if (res.keep[static_cast<size_t>(g)]) {
            ++res.n_kept;
            kept_mols += res.n_molecules[static_cast<size_t>(g)];
        }
    }
    res.hidden_molecules = res.total_molecules - kept_mols;
    for (GeneFilterDecision* d : {&res.per_cluster_filter, &res.top_n_filter}) {
        if (!d->enabled) continue;
        std::int64_t filter_kept_mols = 0;
        d->n_kept = 0;
        for (int g = 0; g < n_genes; ++g) {
            if (!d->keep[static_cast<size_t>(g)]) continue;
            ++d->n_kept;
            filter_kept_mols += res.n_molecules[static_cast<size_t>(g)];
        }
        d->n_hidden_genes = n_genes - d->n_kept;
        d->hidden_molecules = res.total_molecules - filter_kept_mols;
    }
    return res;
}

GeneView gene_filter_view(const std::vector<std::string>& gene_names,
                          const GeneFilterResult& result) {
    GeneView view;
    if (result.n_kept == result.n_genes) return view;
    const int n_genes = static_cast<int>(gene_names.size());
    if (static_cast<int>(result.keep.size()) != n_genes)
        throw std::invalid_argument("gene_filter_view: the result does not match the genes");
    // gene_names are sorted, so the kept names in gene order are the sorted
    // label alphabet an NA-only gene map gives (gene_map_view).
    view.model_of_gene.assign(static_cast<size_t>(n_genes) + 1, 0);
    for (int g = 0; g < n_genes; ++g) {
        if (!result.keep[static_cast<size_t>(g)]) continue;
        view.model_genes.push_back(gene_names[static_cast<size_t>(g)]);
        view.model_of_gene[static_cast<size_t>(g) + 1] = static_cast<int>(view.model_genes.size());
    }
    if (view.model_genes.empty() && result.total_molecules > 0) {
        spdlog::warn("The gene filter hides every gene: the run continues as a geometry-only segmentation.");
    }
    return view;
}

void write_gene_filter_tsv(const std::string& path, const std::vector<GeneFilterTable>& tables,
                           bool section_column) {
    std::string out = section_column ? "section\t" : "";
    out += "gene\tper_cluster\tper_cluster_score\ttop_n\ttop_n_score\tstatus\treason\tn_molecules\n";
    for (const GeneFilterTable& table : tables) {
        const GeneFilterResult& result = *table.result;
        const std::vector<std::string>& gene_names = *table.gene_names;
        const GeneFilterDecision& pc = result.per_cluster_filter;
        const GeneFilterDecision& tn = result.top_n_filter;
        for (size_t g = 0; g < gene_names.size() && g < result.keep.size(); ++g) {
            if (section_column) out += std::to_string(table.section) + '\t';
            out += gene_names[g] + '\t' +
                   per_filter_status(pc.enabled, pc.keep[g] != 0) + '\t' + score_text(pc.score[g]) + '\t' +
                   per_filter_status(tn.enabled, tn.keep[g] != 0) + '\t' + score_text(tn.score[g]) + '\t' +
                   status_name(result.keep[g] != 0) + '\t' + result.reason[g] + '\t' +
                   std::to_string(result.n_molecules[g]) + '\n';
        }
    }
    write_text_file_atomically(path, out);
}

std::string gene_filter_summary(const GeneFilterResult& r) {
    if (!r.any_enabled()) {
        return fmt::format("Gene filter: off ({}).", r.off_reason);
    }
    auto filter_line = [&](const std::string& name, int value, const GeneFilterDecision& d) {
        return fmt::format(
            "Gene filter {} ({}): {} of {} genes kept, {} hidden as NA ({} below the floor); "
            "{}/{} molecules hidden ({:.2f}%)",
            name, value, d.n_kept, r.n_genes, d.n_hidden_genes, r.n_floor, d.hidden_molecules,
            r.total_molecules, 100.0 * r.hidden_fraction(d.hidden_molecules));
    };
    std::vector<std::string> lines;
    std::vector<std::string> applied;
    if (r.per_cluster_filter.enabled) {
        std::string line = filter_line("per-cluster", r.per_cluster, r.per_cluster_filter);
        line += fmt::format(
            "; first pass: {} clusters, {}-NN NCVs, SVD rank {}, sample {}; depth {:.1f} molecules per cell "
            "({}), cap {:.1f}%{} (uncapped {:.2f}%, {} genes un-hidden)",
            r.first_pass_clusters, r.ncv_k, r.svd_rank, r.sample_size, r.depth.molecules_per_cell,
            r.depth.source.empty() ? "unknown" : r.depth.source, 100.0 * r.cap, r.cap_bound ? " bound" : "",
            100.0 * r.uncapped_hidden_fraction, r.unhidden_genes);
        lines.push_back(line + ".");
        applied.push_back(fmt::format("per-cluster {}", r.per_cluster));
    }
    if (r.top_n_filter.enabled) {
        lines.push_back(filter_line("top-n", r.top_n, r.top_n_filter) + ".");
        applied.push_back(fmt::format("top-n {}", r.top_n));
    }
    std::string spec;
    for (size_t i = 0; i < applied.size(); ++i) {
        if (i) spec += ", ";
        spec += applied[i];
    }
    std::string combined = fmt::format(
        "Gene filter combined ({}): {} of {} genes kept, {} hidden as NA ({} below the floor); "
        "{}/{} molecules hidden ({:.2f}%)",
        spec, r.n_kept, r.n_genes, r.n_genes - r.n_kept, r.n_floor, r.hidden_molecules,
        r.total_molecules, 100.0 * r.hidden_fraction());
    if (applied.size() > 1) {
        combined += fmt::format("; per-cluster hid {} genes / {} molecules, top-n hid {} genes / {} molecules, "
                                "union {} genes / {} molecules",
                                r.per_cluster_filter.n_hidden_genes, r.per_cluster_filter.hidden_molecules,
                                r.top_n_filter.n_hidden_genes, r.top_n_filter.hidden_molecules,
                                r.n_genes - r.n_kept, r.hidden_molecules);
    }
    if (applied.size() > 1) lines.push_back(combined + ".");
    std::string out;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i) out += "\n";
        out += lines[i];
    }
    return out;
}

} // namespace baysor
