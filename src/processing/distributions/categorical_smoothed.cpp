#include "baysor/processing/distributions/categorical_smoothed.h"
#include <algorithm>
#include <cmath>

namespace baysor {

namespace {

struct SparseCountScratch {
    std::vector<float> dense;
    std::vector<int> touched;

    void ensure_size(int n_total_genes) {
        if (static_cast<int>(dense.size()) < n_total_genes) {
            dense.resize(n_total_genes, 0.0f);
        }
        touched.clear();
    }
};

thread_local SparseCountScratch g_sparse_count_scratch;

} // namespace

CategoricalSmoothed::CategoricalSmoothed(int n_total_genes)
    : sum_counts(0.0), n_genes(0), total_genes(n_total_genes) {}

float CategoricalSmoothed::count_for_gene(int gene_id) const {
    if (gene_id < 0 || gene_id >= total_genes) return 0.0f;

    float cnt = 0.0f;
    auto it = std::lower_bound(gene_ids.begin(), gene_ids.end(), gene_id);
    if (it != gene_ids.end() && *it == gene_id) {
        cnt += counts[static_cast<size_t>(it - gene_ids.begin())];
    }
    return cnt;
}

double CategoricalSmoothed::pdf(int gene_id, bool use_smoothing) const {
    if (gene_id < 0) return 1.0;  // missing gene — no composition term

    if (sum_counts < 1e-10) {
        // Uninformed prior: uniform over all genes
        return total_genes <= 0 ? 1.0 : 1.0 / static_cast<double>(total_genes);
    }

    double cnt = static_cast<double>(count_for_gene(gene_id));

    if (!use_smoothing) {
        return cnt / sum_counts;
    }

    // Laplace smoothing: only smooth up from 0 to kSmooth, don't add to already-nonzero
    // Matches Julia: max(cnt, kSmooth) / (sum_counts + kSmooth)
    return std::max(cnt, kSmooth) / (sum_counts + kSmooth);
}

template<class IdxT>
void CategoricalSmoothed::maximize_indexed(const std::vector<int>& genes, const IdxT* ids,
                                           std::int64_t n) {
    auto& scratch = g_sparse_count_scratch;
    scratch.ensure_size(total_genes);

    gene_ids.clear();
    counts.clear();
    sum_counts = 0.0;
    n_genes = 0;

    for (std::int64_t i = 0; i < n; ++i) {
        const int g = genes[static_cast<std::size_t>(ids[i])];
        if (g < 0 || g >= total_genes) continue;

        if (scratch.dense[g] < 1e-10f) scratch.touched.push_back(g);
        scratch.dense[g] += 1.0f;
        sum_counts += 1.0;
    }

    std::sort(scratch.touched.begin(), scratch.touched.end());
    gene_ids.reserve(scratch.touched.size());
    counts.reserve(scratch.touched.size());

    for (int g : scratch.touched) {
        gene_ids.push_back(g);
        counts.push_back(scratch.dense[g]);
        scratch.dense[g] = 0.0f;
    }
    n_genes = static_cast<int>(gene_ids.size());
}

// Explicit instantiations of the molecule-ID-typed M-step
template void CategoricalSmoothed::maximize_indexed<std::int32_t>(
    const std::vector<int>&, const std::int32_t*, std::int64_t);
template void CategoricalSmoothed::maximize_indexed<std::int64_t>(
    const std::vector<int>&, const std::int64_t*, std::int64_t);

} // namespace baysor
