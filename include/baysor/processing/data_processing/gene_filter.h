#pragma once

// Built-in gene filter of `baysor run` (`--gene-filter-*`).
//
// The filters hide genes from the segmentation model as NA, like an NA-only
// `--gene-map` (data_loading/gene_map.h): hidden genes keep their molecules and
// positions, every output still reports the original genes. The unit is the
// tissue section: its panel, its molecules and its depth decide.
//
// Two independent filters can be enabled together:
//
// * per-cluster (`--gene-filter-per-cluster N|auto`, the port of the benchmark
//   rule `perclust100-dcap`, baysor-benchmarks
//   `genemap/make_capped_maps.py`). Genes with fewer than `min_molecules`
//   molecules are NA (the floor). First-pass molecule clusters: 30-NN
//   neighbourhood composition vectors (self excluded) on x/y, Hellinger
//   transform, rank-30 truncated SVD fitted on a 40 000-molecule sample,
//   l2-normalised embedding, k-means with 30 clusters fitted on the sample and
//   applied to every molecule. A floor survivor is kept when it is among the
//   `N` most enriched genes, p(k|g) / pi_k, with at least 5 molecules in some
//   cluster k (ties: more in-cluster molecules, then gene order). Depth cap:
//   when more than cap = clip(1 - cell_target / m_cell, 10 %, 70 %) of all
//   molecules are hidden, hidden floor survivors are un-hidden by best rank
//   (then more molecules, then gene order) until the cap holds; the floor
//   stays hidden. m_cell = molecules per input prior unit, or
//   density * pi * scale^2 without a prior or when the prior units hold less
//   than 25 % of that. `auto` (the default) is N = 100 for panels of at least
//   1 000 genes and off otherwise; `0` is off.
// * top-n (`--gene-filter-top-n N`): the `N` floor survivors with most
//   molecules are kept (ties by gene order), the rest is NA. `0` (the default)
//   is off.
//
// Every enabled filter is computed independently on all genes; a gene is kept
// only if every enabled filter keeps it, so the hidden genes are the union of
// the genes hidden by each filter. Floor genes are hidden whenever any filter
// is enabled. A --gene-map turns both filters off.
//
// The per-cluster first pass reads the section block by block (a chunk with its
// halo), so it holds one chunk and the sample at a time. The sample is drawn
// from the section's molecules in input order, so it does not depend on the
// chunk cut; a molecule's neighbours are those of its chunk's core and halo,
// which are the section's own neighbours whenever they lie within the halo.
// Nothing depends on the thread count.
//
// Differences from the Python reference, all of them RNG or optimiser
// details: the sample is drawn with Baysor's xoshiro256++ (not NumPy's PCG64),
// the SVD is irlba's (exact top-30 singular vectors) instead of scikit-learn's
// randomised solver, k-means is Lloyd's algorithm with k-means++ seeding and 3
// restarts on the sample instead of MiniBatchKMeans, and a molecule never
// counts itself as a neighbour (cKDTree drops the first hit, which is another
// molecule at the same position when there are duplicates).

#include "baysor/data_loading/gene_map.h"
#include "baysor/utils/options.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace baysor {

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

/// One block of a section's molecules as the filter reads them: a chunk with
/// its halo, or the whole section. The rows are in input order.
struct GeneFilterBlock {
    std::vector<double> x, y;
    std::vector<int> genes;           ///< 1-based original gene ids (0: none)
    std::vector<std::uint8_t> core;   ///< 1: this block counts the row; empty: every row
    /// Position of the row among the section's molecules in input order (read
    /// for counted rows only); empty: the row index.
    std::vector<std::int64_t> rank;
};

/// What the filter reads of one tissue section.
struct GeneFilterInput {
    std::vector<std::int64_t> gene_counts;  ///< molecules of every gene (index: id - 1)
    std::int64_t n_molecules = 0;           ///< the section's molecules
    double area = 0.0;                      ///< area of their x/y bounding box
    int prior_units = 0;                    ///< cells of the input prior (0: no prior)
    int n_blocks = 0;
    std::function<GeneFilterBlock(int)> load_block;
};

/// Pre-segmentation depth estimate (molecules per cell-sized unit).
struct GeneFilterDepth {
    double molecules_per_cell = 0.0;     ///< 0: unknown
    std::string source;                  ///< "prior", "density", "density (prior units too small)"
    double molecules_per_cell_prior = 0.0;    ///< 0: no prior
    double molecules_per_cell_density = 0.0;  ///< 0: no scale / area
    int prior_units = 0;
};

/// One filter's own decision over all genes, before the combination.
struct GeneFilterDecision {
    bool enabled = false;
    int n_kept = 0;
    int n_hidden_genes = 0;             ///< genes this filter alone hides
    std::int64_t hidden_molecules = 0;  ///< molecules this filter alone hides
    std::vector<char> keep;             ///< 1 = this filter keeps the gene
    std::vector<double> score;          ///< NaN: the filter has no score for the gene
    std::vector<std::string> reason;    ///< this filter's reason per gene
};

/// The applied filters: each filter's own decision, its scores and reasons,
/// and the combined decision (kept = every enabled filter keeps the gene).
struct GeneFilterResult {
    int per_cluster_requested = gene_filter_per_cluster_auto;  ///< as requested (-1 = auto)
    int per_cluster = 0;                                       ///< effective top genes per cluster (0 = off)
    int top_n_requested = 0;                                   ///< as requested (0 = off)
    int top_n = 0;                                             ///< effective (0 = off)
    std::string off_reason;                                    ///< why both filters are off

    GeneFilterDecision per_cluster_filter;
    GeneFilterDecision top_n_filter;

    std::vector<char> keep;              ///< 1 = kept, 0 = NA (the combination)
    std::vector<std::string> reason;     ///< combined reasons ("; "-joined)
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

    bool any_enabled() const {
        return per_cluster_filter.enabled || top_n_filter.enabled;
    }
    /// Share of all molecules that `hidden` (default: the total) accounts for.
    double hidden_fraction(std::int64_t hidden = -1) const {
        const std::int64_t h = hidden < 0 ? hidden_molecules : hidden;
        return total_molecules > 0 ? static_cast<double>(h) / static_cast<double>(total_molecules) : 0.0;
    }
};

/// Effective top genes per cluster: `auto` -> gene_filter_auto_top_genes for
/// panels of at least gene_filter_auto_min_genes genes, 0 otherwise; 0 when a
/// gene map is given.
int resolve_gene_filter_per_cluster(int requested, int n_genes, bool has_gene_map);

/// Effective top-n: 0 when off and 0 when a gene map is given.
int resolve_gene_filter_top_n(int requested, bool has_gene_map);

/// Compute the filters on a section's original genes. `scale` is the
/// section's cell radius (for the density depth estimate).
GeneFilterResult compute_gene_filter(const GeneFilterInput& input, double scale,
                                     const GeneFilterOptions& opts, bool has_gene_map);

/// The model's view of the genes under the result: the kept genes keep their
/// names, in gene order; the others are NA. Inactive when nothing is hidden.
GeneView gene_filter_view(const std::vector<std::string>& gene_names,
                          const GeneFilterResult& result);

/// One section's rows of gene_filter.tsv.
struct GeneFilterTable {
    int section = 0;
    const std::vector<std::string>* gene_names = nullptr;
    const GeneFilterResult* result = nullptr;
};

/// gene_filter.tsv: gene, per_cluster, per_cluster_score, top_n, top_n_score,
/// status (kept/NA), reason, n_molecules; with `section_column` (a run of
/// several tissue sections) a leading `section`. Written atomically.
void write_gene_filter_tsv(const std::string& path, const std::vector<GeneFilterTable>& tables,
                           bool section_column);

/// Run-log summary: one line per enabled filter and, when both are enabled,
/// the combination with the genes/molecules hidden per filter and in total.
std::string gene_filter_summary(const GeneFilterResult& result);

namespace detail {

/// Depth estimate of the reference (`make_na_maps.depth_stats`).
GeneFilterDepth gene_filter_depth(std::int64_t n_molecules, double area, int prior_units,
                                  double scale);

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

/// First-pass molecule clusters of the per-cluster rule: centroids fitted on a
/// sample of the section, then every counted row of every block gets a cluster.
/// `visit` receives each block with its 0-based labels (parallel to its rows,
/// -1 for the rows the block does not count).
void first_pass_clusters(
    const GeneFilterInput& input, int seed,
    const std::function<void(const GeneFilterBlock&, const std::vector<int>&)>& visit,
    int ncv_k = GeneFilterConstants::ncv_k, int svd_rank = GeneFilterConstants::svd_rank,
    int sample_size = GeneFilterConstants::sample_size,
    int n_clusters = GeneFilterConstants::n_clusters);

/// Lloyd's k-means with k-means++ seeding on the rows of `points` (n x d,
/// row-major); the best of `restarts` runs by inertia. Returns k x d
/// row-major centroids. Deterministic for a seed, independent of threads.
std::vector<double> kmeans_lloyd(const std::vector<double>& points, int n, int d, int k,
                                 int restarts, std::uint64_t seed, int max_iters = 300);

} // namespace detail

} // namespace baysor
