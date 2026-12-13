#include "baysor/processing/models/cell_stats.h"

#include "baysor/data_loading/data.h"
#include "baysor/processing/utils/convex_hull.h"
#include "baysor/utils/thread_pool.h"

#include <Eigen/Dense>

#include <algorithm>
#include <vector>

namespace baysor {

namespace {

/// Sums over the molecules of one cell.
struct CellMoleculeSums {
    double sum_x = 0;
    double sum_y = 0;
    double sum_z = 0;
    double sum_confidence = 0;
    double sum_assignment_confidence = 0;
    /// Prior label -> molecules of this cell carrying it. The cell-stats
    /// writer emits the pairs in this map's iteration order.
    std::unordered_map<int, int> prior_counts;
};

/// Sums over `ids[0..n)`. `assignment_confidence` may be null (its sum stays
/// 0); z is summed only when the data has it.
template<class IdxT>
CellMoleculeSums cell_molecule_sums(const MoleculeData& data,
                                    const std::vector<double>* assignment_confidence,
                                    const IdxT* ids, std::int64_t n) {
    CellMoleculeSums sums;
    const std::int64_t n_prior = static_cast<std::int64_t>(data.prior_segmentation.size());
    const bool has_z = !data.z.empty();
    for (std::int64_t k = 0; k < n; ++k) {
        const std::size_t mol = static_cast<std::size_t>(ids[k]);
        sums.sum_x += data.x[mol];
        sums.sum_y += data.y[mol];
        if (has_z) sums.sum_z += data.z[mol];
        sums.sum_confidence += data.confidence[mol];
        if (assignment_confidence != nullptr) {
            sums.sum_assignment_confidence += (*assignment_confidence)[mol];
        }
        if (static_cast<std::int64_t>(mol) < n_prior) {
            const int lab = data.prior_segmentation[mol];
            if (lab > 0) sums.prior_counts[lab]++;
        }
    }
    return sums;
}

/// Per-worker scratch of the cluster modes: one count per cluster ID of the
/// run's label range, plus the IDs a cell touched.
struct ClusterModeScratch {
    std::vector<std::int64_t> counts;
    std::vector<int> touched;
};

/// (largest, second largest) cluster count among the cell's molecules; both
/// 0 for an empty cell. The counts of a cell are cleared as they are read, so
/// the scratch holds no state after it and the order in which the touched
/// clusters are visited does not change the two values.
template<class IdxT>
std::pair<std::int64_t, std::int64_t> cell_cluster_modes(
    ClusterModeScratch& scratch, int min_cluster,
    const std::vector<int>& cluster_per_molecule, const IdxT* ids, std::int64_t n) {
    auto& counts = scratch.counts;
    auto& touched = scratch.touched;
    touched.clear();
    for (std::int64_t k = 0; k < n; ++k) {
        const int c = cluster_per_molecule[static_cast<std::size_t>(ids[k])];
        const std::size_t i = static_cast<std::size_t>(c - min_cluster);
        if (counts[i] == 0) touched.push_back(c);
        counts[i]++;
    }
    std::int64_t mc = 0, mc2 = 0;
    for (int c : touched) {
        std::int64_t& count = counts[static_cast<std::size_t>(c - min_cluster)];
        if (count > mc) {
            mc2 = mc;
            mc = count;
        } else if (count > mc2) {
            mc2 = count;
        }
        count = 0;
    }
    return {mc, mc2};
}

} // namespace

template <class IdxT>
std::vector<CellStatsRow> compute_cell_stats_rows(
    const MoleculeData& data,
    const std::vector<std::vector<IdxT>>& ids_by_cell,
    const std::vector<double>* assignment_confidence,
    const std::vector<int>& cluster_per_molecule,
    const std::vector<int>& cluster_per_cell,
    const std::vector<int>& cell_lifespan
) {
    const bool has_z = data.is_3d();
    const bool has_cluster = !cluster_per_cell.empty();
    const bool has_ac = assignment_confidence != nullptr && !assignment_confidence->empty();
    const bool has_clmol = !cluster_per_molecule.empty();
    const bool has_lspan = !cell_lifespan.empty();
    std::vector<CellStatsRow> rows(ids_by_cell.size());
    // Dense per-worker cluster counts over the label range the run uses: the
    // modes need no map, and a cell clears its own entries.
    int min_cluster = 0;
    std::vector<ClusterModeScratch> mode_scratch;
    if (has_clmol) {
        const auto [lo, hi] = std::minmax_element(cluster_per_molecule.begin(),
                                                  cluster_per_molecule.end());
        min_cluster = *lo;
        mode_scratch.resize(static_cast<std::size_t>(thread_pool_size()));
        for (auto& scratch : mode_scratch) {
            scratch.counts.assign(static_cast<std::size_t>(*hi - min_cluster + 1), 0);
        }
    }
    // Every row depends only on its own cell.
    parallel_for(0, static_cast<std::int64_t>(ids_by_cell.size()), 16, [&](std::int64_t ci, int w) {
        const auto& ids = ids_by_cell[static_cast<std::size_t>(ci)];
        const int np = static_cast<int>(ids.size());
        CellStatsRow& row = rows[static_cast<std::size_t>(ci)];

        // --- Position means and per-cell sums ---
        const CellMoleculeSums sums = cell_molecule_sums<IdxT>(
            data, assignment_confidence, ids.data(), static_cast<std::int64_t>(ids.size()));
        const double sx = sums.sum_x, sy = sums.sum_y, sz = sums.sum_z;
        const double sum_conf = sums.sum_confidence;
        const double sum_ac = sums.sum_assignment_confidence;
        row.prior_counts.reserve(sums.prior_counts.size());
        for (const auto& [lab, cnt] : sums.prior_counts) {
            row.prior_counts.emplace_back(lab, cnt);
        }
        const double denom = np > 0 ? np : 1.0;

        row.x = sx / denom;
        row.y = sy / denom;
        if (has_z) row.z = sz / denom;

        row.n_transcripts = np;
        row.avg_confidence = sum_conf / denom;
        if (has_ac) row.avg_assignment_confidence = sum_ac / denom;
        if (has_cluster) row.cluster = cluster_per_cell[static_cast<std::size_t>(ci)];

        // --- Convex hull metrics (only for cells with > 2 molecules) ---
        if (np > 2) {
            Eigen::MatrixXd pos2d(2, np);
            for (int j = 0; j < np; ++j) {
                pos2d(0, j) = data.x[ids[static_cast<std::size_t>(j)]];
                pos2d(1, j) = data.y[ids[static_cast<std::size_t>(j)]];
            }
            auto hull = convex_hull(pos2d);
            const double area = polygon_area(hull);
            row.area = area;
            row.density = (area > 0) ? (np / area)
                                     : std::numeric_limits<double>::quiet_NaN();

            // Elongation: eigenvalue ratio of 2D sample covariance
            Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
            const double mx = sx / denom, my = sy / denom;
            for (int j = 0; j < np; ++j) {
                const double dx = data.x[ids[static_cast<std::size_t>(j)]] - mx;
                const double dy = data.y[ids[static_cast<std::size_t>(j)]] - my;
                cov(0, 0) += dx * dx; cov(0, 1) += dx * dy;
                cov(1, 0) += dx * dy; cov(1, 1) += dy * dy;
            }
            cov /= np;
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(cov);
            auto ev = eig.eigenvalues();  // ascending order
            row.elongation = (ev(0) > 1e-10) ? (ev(1) / ev(0))
                                            : std::numeric_limits<double>::quiet_NaN();
        }

        // max_cluster_frac (and the second cluster's share for QC)
        if (has_clmol && np > 0) {
            const auto [mc, mc2] = cell_cluster_modes<IdxT>(
                mode_scratch[static_cast<std::size_t>(w)], min_cluster, cluster_per_molecule,
                ids.data(), static_cast<std::int64_t>(ids.size()));
            row.max_cluster_frac = static_cast<double>(mc) / np;
            row.second_cluster_count = static_cast<int>(mc2);
        }

        if (has_lspan) row.lifespan = cell_lifespan[static_cast<std::size_t>(ci)];
    });
    return rows;
}

template std::vector<CellStatsRow> compute_cell_stats_rows<NarrowMoleculeIndex>(
    const MoleculeData&, const std::vector<std::vector<NarrowMoleculeIndex>>&,
    const std::vector<double>*, const std::vector<int>&, const std::vector<int>&,
    const std::vector<int>&);
template std::vector<CellStatsRow> compute_cell_stats_rows<WideMoleculeIndex>(
    const MoleculeData&, const std::vector<std::vector<WideMoleculeIndex>>&,
    const std::vector<double>*, const std::vector<int>&, const std::vector<int>&,
    const std::vector<int>&);

std::vector<std::string> CellStatsColumns::names() const {
    std::vector<std::string> names = {"x", "y"};
    if (is_3d) names.push_back("z");
    if (cluster) names.push_back("cluster");
    names.push_back("n_transcripts");
    names.push_back("density");
    names.push_back("elongation");
    names.push_back("area");
    names.push_back("avg_confidence");
    if (assignment_confidence) names.push_back("avg_assignment_confidence");
    if (molecule_clusters) names.push_back("max_cluster_frac");
    if (lifespan) names.push_back("lifespan");
    return names;
}

std::vector<double> cell_stats_values(const CellStatsRow& row, const CellStatsColumns& columns) {
    std::vector<double> values;
    values.reserve(columns.names().size());
    values.push_back(row.x);
    values.push_back(row.y);
    if (columns.is_3d) values.push_back(row.z);
    if (columns.cluster) values.push_back(static_cast<double>(row.cluster));
    values.push_back(static_cast<double>(row.n_transcripts));
    // The hull metrics exist only for cells with more than two molecules; the
    // run's matrix keeps NaN for the others.
    if (row.n_transcripts > 2) {
        values.push_back(row.density);
        values.push_back(row.elongation);
        values.push_back(row.area);
    } else {
        values.push_back(std::numeric_limits<double>::quiet_NaN());
        values.push_back(std::numeric_limits<double>::quiet_NaN());
        values.push_back(std::numeric_limits<double>::quiet_NaN());
    }
    values.push_back(row.avg_confidence);
    if (columns.assignment_confidence) values.push_back(row.avg_assignment_confidence);
    if (columns.molecule_clusters) {
        // The monolith's rule: only a cell with molecules has a cluster fraction.
        values.push_back(row.n_transcripts > 0 ? row.max_cluster_frac
                                               : std::numeric_limits<double>::quiet_NaN());
    }
    if (columns.lifespan) values.push_back(row.lifespan);
    return values;
}

} // namespace baysor
