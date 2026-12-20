#pragma once

#include <cstdint>

#include <vector>
#include <cmath>

namespace baysor {

/// Smoothed categorical distribution for gene expression profiles.
/// Each component (cell) maintains a count vector over genes.
struct CategoricalSmoothed {
    static constexpr double kSmooth = 1.0;
    std::vector<int> gene_ids;   // sorted gene ids with explicit counts
    std::vector<float> counts;   // per-gene counts aligned with gene_ids
    double sum_counts = 0.0;
    int n_genes = 0;             // number of genes with nonzero counts
    int total_genes = 0;         // total number of genes in the panel

    explicit CategoricalSmoothed(int n_total_genes);

    double pdf(int gene_id, bool use_smoothing = true) const;
    float count_for_gene(int gene_id) const;
    int size() const { return total_genes; }

    /// M-step: recount the genes of the molecules `ids` (32-bit chunk IDs).
    void maximize_indexed(const std::vector<int>& genes, const std::int32_t* ids, std::int64_t n);
};

} // namespace baysor
