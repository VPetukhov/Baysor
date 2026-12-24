#include "baysor/chunked/chunk_genes.h"

#include "baysor/chunked/chunks.h"

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace baysor {

namespace {

std::int64_t count_bits(std::uint64_t word) {
    return static_cast<std::int64_t>(std::bitset<64>(word).count());
}

/// A set of input rows that answers "how many members are below this row": the
/// position of a section's molecule among the section's molecules.
class RowRanks {
public:
    void add(std::int64_t row) {
        const auto word = static_cast<std::size_t>(row) / 64;
        if (word >= bits_.size()) bits_.resize(word + 1, 0);
        bits_[word] |= std::uint64_t{1} << (static_cast<std::uint64_t>(row) % 64);
    }
    /// Call once, after the last add().
    void index() {
        below_.resize(bits_.size() / kBlockWords + 1, 0);
        std::int64_t count = 0;
        for (std::size_t w = 0; w < bits_.size(); ++w) {
            if (w % kBlockWords == 0) below_[w / kBlockWords] = count;
            count += count_bits(bits_[w]);
        }
    }
    std::int64_t rank(std::int64_t row) const {
        const auto word = static_cast<std::size_t>(row) / 64;
        std::int64_t count = below_[word / kBlockWords];
        for (std::size_t w = word - word % kBlockWords; w < word; ++w) count += count_bits(bits_[w]);
        const std::uint64_t mask = (std::uint64_t{1} << (static_cast<std::uint64_t>(row) % 64)) - 1;
        return count + count_bits(bits_[word] & mask);
    }

private:
    static constexpr std::size_t kBlockWords = 8;
    std::vector<std::uint64_t> bits_;
    std::vector<std::int64_t> below_;
};

} // namespace

GeneFilterInput chunk_gene_filter_input(const std::string& dir, int section, int prior_units) {
    auto store = std::make_shared<ChunkStore>(dir);
    const ChunkStoreMeta& meta = store->meta();
    GeneFilterInput input;
    input.prior_units = prior_units;
    for (const auto& c : meta.sections) {
        if (c.id != section) continue;
        input.gene_counts = c.gene_counts;
        input.n_molecules = c.n_molecules;
    }
    if (input.gene_counts.empty()) {
        throw std::runtime_error("gene filter: the store has no section " + std::to_string(section));
    }
    const MoleculeBox& box =
        static_cast<std::size_t>(section) < meta.section_bounds.size() &&
                meta.section_bounds[static_cast<std::size_t>(section)].valid
            ? meta.section_bounds[static_cast<std::size_t>(section)] : meta.molecule_bounds;
    if (box.valid) input.area = (box.x_max - box.x_min) * (box.y_max - box.y_min);

    auto chunks = std::make_shared<std::vector<int>>();
    for (const auto& c : meta.chunks) {
        if (c.section == section) chunks->push_back(c.id);
    }
    std::sort(chunks->begin(), chunks->end());
    input.n_blocks = static_cast<int>(chunks->size());

    // Several chunks: the position of a molecule in the section's input order
    // is the number of the section's (core) rows before its input row, found
    // with a pass over the chunks before the first block is read. One chunk's
    // rows are already all of them, in that order.
    auto ranks = std::make_shared<std::optional<RowRanks>>();

    input.load_block = [store, chunks, ranks](int b) {
        if (chunks->size() > 1 && !ranks->has_value()) {
            ranks->emplace();
            for (int id : *chunks) {
                ChunkRowStream rows(*store, id);
                while (rows.next()) {
                    if (rows.row().core) (*ranks)->add(rows.row().input_row);
                }
            }
            (*ranks)->index();
        }
        const bool ranked = ranks->has_value();
        GeneFilterBlock block;
        ChunkRowStream rows(*store, (*chunks)[static_cast<std::size_t>(b)]);
        const auto n = static_cast<std::size_t>(rows.rows());
        block.x.reserve(n);
        block.y.reserve(n);
        block.genes.reserve(n);
        block.core.reserve(n);
        if (ranked) block.rank.reserve(n);
        while (rows.next()) {
            const ChunkStoreRow& row = rows.row();
            block.x.push_back(row.x);
            block.y.push_back(row.y);
            block.genes.push_back(row.gene);
            block.core.push_back(row.core ? 1 : 0);
            // Read for core rows only.
            if (ranked) block.rank.push_back(row.core ? (*ranks)->rank(row.input_row) : -1);
        }
        return block;
    };
    return input;
}

} // namespace baysor
