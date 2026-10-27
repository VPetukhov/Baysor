#pragma once

// Built-in gene filter of `baysor run` (algo-v2, `--gene-filter`).
//
// The filter hides genes from the segmentation model as NA, exactly like an
// NA-only `--gene-map` (data_loading/gene_map.h): hidden genes keep their
// molecules and positions, every output still reports the original genes.
//
// Modes (GeneFilterMode):
// * per-cluster: port of the benchmark rule `perclust100-dcap`
//   (baysor-benchmarks `genemap/make_capped_maps.py`). Genes with fewer than
//   `min_molecules` molecules are NA (the floor). First-pass molecule
//   clusters: 30-NN neighbourhood composition vectors (self excluded) on x/y,
//   Hellinger transform, rank-30 truncated SVD fitted on a 40 000-molecule
//   sample, l2-normalised embedding, k-means with 30 clusters fitted on the
//   sample and applied to every molecule. A floor survivor is kept when it is
//   among the `top_per_cluster` most enriched genes, p(k|g) / pi_k, with at
//   least 5 molecules in some cluster k (ties: more in-cluster molecules, then
//   gene order). Depth cap: when more than cap = clip(1 - cell_target /
//   m_cell, 10 %, 70 %) of all molecules are hidden, hidden floor survivors
//   are un-hidden by best rank (then more molecules, then gene order) until
//   the cap holds; the floor stays hidden. m_cell = molecules per input prior
//   unit, or density * pi * scale^2 without a prior or when the prior units
//   hold less than 25 % of that.
// * top-n: the `top_n` floor survivors with most molecules are kept (ties by
//   gene order), the rest is NA.
// * auto: per-cluster for panels of >= gene_filter_auto_min_genes genes,
//   none otherwise. Any mode is off when a --gene-map is given.
//
// Differences from the Python reference, all of them RNG or optimiser
// details: the sample is drawn with Baysor's xoshiro256++ (not NumPy's PCG64),
// the SVD is irlba's (exact top-30 singular vectors) instead of scikit-learn's
// randomised solver, k-means is Lloyd's algorithm with k-means++ seeding and 3
// restarts on the sample instead of MiniBatchKMeans, and a molecule never
// counts itself as a neighbour (cKDTree drops the first hit, which is another
// molecule at the same position when there are duplicates).

#include "baysor/utils/options.h"

#include <cstdint>
#include <string>
#include <vector>

namespace baysor {

struct MoleculeData;

/// Fixed constants of the per-cluster rule (the frozen reference values).
struct GeneFilterConstants {
    static constexpr int ncv_k = 30;            ///< neighbourhood size of the NCVs
    static constexpr int svd_rank = 30;         ///< truncated SVD rank
    static constexpr int sample_size = 40000;   ///< molecules for the SVD/k-means fit
    static constexpr int n_clusters = 30;       ///< first-pass clusters
    static constexpr int kmeans_restarts = 3;
    static constexpr int min_support = 5;       ///< in-cluster molecules for a rank
    static constexpr double cap_min = 0.10;
    static constexpr double cap_max = 0.70;
    static constexpr double small_prior_ratio = 0.25;  ///< prior units below this share of the density depth are ignored
};

/// Pre-segmentation depth estimate (molecules per cell-sized unit).
struct GeneFilterDepth {
    double molecules_per_cell = 0.0;     ///< 0: unknown
    std::string source;                  ///< "prior", "density", "density (prior units too small)"
    double molecules_per_cell_prior = 0.0;    ///< 0: no prior
    double molecules_per_cell_density = 0.0;  ///< 0: no scale / area
    int prior_units = 0;
};

/// The applied filter: one entry per original gene (data.gene_names order).
struct GeneFilterResult {
    GeneFilterMode requested = GeneFilterMode::Auto;
    GeneFilterMode applied = GeneFilterMode::None;   ///< None: no gene hidden by the filter
    std::string off_reason;                          ///< why the filter is off (applied == None)

    std::vector<char> keep;              ///< 1 = kept, 0 = NA
    std::vector<std::string> reason;     ///< floor, top-per-cluster, cap, not-top-per-cluster, top-n, below-top-n
    std::vector<double> score;           ///< per-cluster: best rank (inf = none); top-n: molecule rank
    std::vector<std::int64_t> n_molecules;

    int n_genes = 0;
    int n_kept = 0;
    int n_floor = 0;                     ///< genes below the floor
    std::int64_t total_molecules = 0;
    std::int64_t hidden_molecules = 0;

    // per-cluster only
    GeneFilterDepth depth;
    double cap = 0.0;
    bool cap_bound = false;
    double uncapped_hidden_fraction = 0.0;
    int unhidden_genes = 0;
    int first_pass_clusters = 0;
    int sample_size = 0;
    int svd_rank = 0;
    int ncv_k = 0;

    double hidden_fraction() const {
        return total_molecules > 0 ? static_cast<double>(hidden_molecules) / static_cast<double>(total_molecules)
                                   : 0.0;
    }
};

/// The mode that `requested` resolves to for a panel of `n_genes` genes
/// (auto -> per-cluster or none); a gene map turns every mode off.
GeneFilterMode resolve_gene_filter_mode(GeneFilterMode requested, int n_genes, bool has_gene_map);

/// Compute the filter on the original genes of `data` (positions, genes, prior
/// labels). `scale` is the run's cell radius (for the density depth estimate).
/// Does not change `data`.
GeneFilterResult compute_gene_filter(const MoleculeData& data, double scale,
                                     const GeneFilterOptions& opts, bool has_gene_map);

/// Install the result as the segmentation gene view (data.model_gene /
/// model_gene_names), the same view as an NA-only gene map that hides the
/// same genes. No-op when nothing is hidden.
void apply_gene_filter(MoleculeData& data, const GeneFilterResult& result);

/// gene_filter.tsv: gene, status (kept/NA), reason, score, n_molecules.
void write_gene_filter_tsv(const std::string& path, const std::vector<std::string>& gene_names,
                           const GeneFilterResult& result);

/// One-line summary for the run log.
std::string gene_filter_summary(const GeneFilterResult& result);

namespace detail {

/// Depth estimate of the reference (`make_na_maps.depth_stats`).
GeneFilterDepth gene_filter_depth(const MoleculeData& data, double scale);

/// clip(1 - cell_target / m_cell, 10 %, 70 %); cap_min for an unknown depth.
double gene_filter_depth_cap(double molecules_per_cell, double cell_target);

/// Best (1-based) per-cluster rank of each gene, +inf when no cluster has
/// `support` of its molecules. `counts` is G x K row-major (gene-major),
/// `n` the genes' molecule totals, `pi` the cluster shares. Only genes with
/// `eligible[g]` are ranked.
std::vector<double> per_cluster_best_rank(const std::vector<double>& counts, int n_clusters,
                                          const std::vector<double>& n, const std::vector<double>& pi,
                                          const std::vector<char>& eligible, int support);

/// Un-hide genes in `order` until the hidden share of `total` is <= cap.
/// Returns the number of genes un-hidden; `keep` is updated.
int cap_keep(std::vector<char>& keep, const std::vector<int>& order, const std::vector<double>& n,
             double total, double cap);

/// First-pass molecule clusters (0-based, one per molecule) of the per-cluster
/// rule; `genes0` are 0-based gene ids in [0, n_genes).
std::vector<int> first_pass_clusters(const std::vector<double>& x, const std::vector<double>& y,
                                     const std::vector<int>& genes0, int n_genes, int seed,
                                     int ncv_k = GeneFilterConstants::ncv_k,
                                     int svd_rank = GeneFilterConstants::svd_rank,
                                     int sample_size = GeneFilterConstants::sample_size,
                                     int n_clusters = GeneFilterConstants::n_clusters);

/// Lloyd's k-means with k-means++ seeding on the rows of `points` (n x d,
/// row-major); the best of `restarts` runs by inertia. Returns k x d
/// row-major centroids. Deterministic for a seed, independent of threads.
std::vector<double> kmeans_lloyd(const std::vector<double>& points, int n, int d, int k,
                                 int restarts, std::uint64_t seed, int max_iters = 300);

} // namespace detail

} // namespace baysor
