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

    /// M-step: recount the genes of the molecules `ids` (molecule-ID element
    /// type IdxT: 32- or 64-bit by chunk size, see molecule_index.h).
    template<class IdxT>
    void maximize_indexed(const std::vector<int>& genes, const IdxT* ids, std::int64_t n);
};

} // namespace baysor
