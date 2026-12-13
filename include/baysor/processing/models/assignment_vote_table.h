#pragma once

#include "baysor/utils/thread_pool.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace baysor {

/// Per-molecule votes of the assignment history window: for every molecule,
/// each distinct value (global component GUID, 0 = noise) it took in the
/// recorded entries, in first-seen order, with the number of entries that
/// hold it. Next to the votes, the table keeps what else is read from the
/// history: the number of molecules that changed between consecutive entries
/// (the stability line) and, per GUID, the number of trailing entries in a
/// row that contain it (the cell lifespans).
///
/// Unlike the full history, the table cannot drop its oldest entry; the BMM
/// loop records exactly the window. It stores no molecule IDs, so it is the
/// same in narrow and wide mode.
///
/// Layout. Per molecule: the first value and its count, the ordinal of the
/// slot holding the latest value (0 = the first value), and the index of the
/// first further (value, count) slot. Further slots are appended in
/// first-seen order to the slot vector of the molecule's block of kBlock
/// molecules and linked per molecule; a molecule's block is the same for any
/// number of threads, so the table does not depend on it.
class AssignmentVoteTable {
public:
    /// Most entries a table can hold (the counts and slot ordinals are 8-bit).
    static constexpr std::size_t kMaxEntries = 255;
    static constexpr std::int64_t kBlock = 16384;

    AssignmentVoteTable() = default;
    /// push_back of every row, oldest first (for tests and small data).
    explicit AssignmentVoteTable(const std::vector<std::vector<int>>& rows) {
        for (const auto& row : rows) push_back(row);
    }

    /// Number of recorded entries.
    std::size_t size() const { return n_entries_; }
    bool empty() const { return n_entries_ == 0; }
    std::int64_t n_molecules() const { return static_cast<std::int64_t>(first_value_.size()); }

    /// Number of molecules whose value differs between entry t and t + 1
    /// (t in [0, size() - 1)).
    std::int64_t n_changed_after(std::size_t t) const { return n_changed_[t]; }

    /// Calls fn(value, count) for every distinct value of molecule i, in
    /// first-seen order. The counts sum to size().
    template <class F>
    void for_each_value(std::int64_t i, F&& fn) const;

    /// Indexed by GUID: the number of newest entries in a row that contain
    /// it, for every GUID > 0 of the newest entry, -1 for the others. Empty
    /// when the newest entry has no GUID > 0.
    std::vector<int> lifespans() const;

    /// Append the entry with value `value_of(i)` (>= 0) for molecule i in
    /// [0, n), in three steps so that callers can place the parallel one in
    /// their own region: begin_push (serial; throws std::logic_error when the
    /// table already holds `max_size` entries), push_rows (work-shared; every
    /// participant must call it), end_push (serial). The result does not
    /// depend on the number of threads.
    void begin_push(std::int64_t n, std::size_t max_size);
    template <class F>
    void push_rows(ParallelRegion& region, std::int64_t n, F&& value_of);
    void end_push();

    /// Append an entry. All rows must have the same length.
    void push_back(const std::vector<int>& row);

private:
    struct Slot {
        std::int32_t value;
        std::uint32_t link;  // next slot of the molecule << 8 | count
    };
    static constexpr std::uint32_t kNone = 0xFFFFFF;  // no next slot (24-bit)

    static std::uint32_t next_of(const Slot& s) { return s.link >> 8; }
    static std::uint32_t count_of(const Slot& s) { return s.link & 0xFF; }

    // Per molecule
    std::vector<std::int32_t> first_value_;
    std::vector<std::uint8_t> first_count_;
    std::vector<std::uint8_t> latest_;   // ordinal of the latest value's slot
    std::vector<std::uint32_t> head_;    // first further slot, kNone if none
    // Per block of kBlock molecules
    std::vector<std::vector<Slot>> slots_;
    std::vector<std::int64_t> block_changed_;
    std::vector<std::vector<int>> block_present_;  // distinct values of the entry
    // Per worker: flags of the values already listed for the current block
    std::vector<std::vector<std::uint8_t>> worker_seen_;

    std::size_t n_entries_ = 0;
    std::vector<std::int64_t> n_changed_;  // n_changed_[t]: entry t vs t + 1
    // Per GUID: last entry that contains it and the streak of entries up to it
    std::vector<int> last_entry_;
    std::vector<int> streak_;
};

template <class F>
void AssignmentVoteTable::for_each_value(std::int64_t i, F&& fn) const {
    const std::size_t m = static_cast<std::size_t>(i);
    fn(static_cast<int>(first_value_[m]), static_cast<int>(first_count_[m]));
    const auto& slots = slots_[static_cast<std::size_t>(i / kBlock)];
    for (std::uint32_t k = head_[m]; k != kNone; k = next_of(slots[k])) {
        fn(static_cast<int>(slots[k].value), static_cast<int>(count_of(slots[k])));
    }
}

inline std::vector<int> AssignmentVoteTable::lifespans() const {
    const int newest = static_cast<int>(n_entries_) - 1;
    std::vector<int> out(last_entry_.size(), -1);
    bool any = false;
    for (std::size_t g = 1; g < last_entry_.size(); ++g) {
        if (last_entry_[g] == newest) {
            out[g] = streak_[g];
            any = true;
        }
    }
    if (!any) out.clear();
    return out;
}

inline void AssignmentVoteTable::begin_push(std::int64_t n, std::size_t max_size) {
    if (!empty() && n != n_molecules()) {
        throw std::invalid_argument("AssignmentVoteTable: all entries must have the same length");
    }
    if (n_entries_ >= max_size || n_entries_ >= kMaxEntries) {
        throw std::logic_error("AssignmentVoteTable: more entries than the vote window");
    }
    const std::size_t n_blocks = static_cast<std::size_t>((n + kBlock - 1) / kBlock);
    if (empty()) {
        const std::size_t sn = static_cast<std::size_t>(n);
        first_value_.resize(sn);
        first_count_.resize(sn);
        latest_.resize(sn);
        head_.resize(sn);
        slots_.resize(n_blocks);
    }
    block_changed_.assign(n_blocks, 0);
    block_present_.resize(n_blocks);
}

template <class F>
void AssignmentVoteTable::push_rows(ParallelRegion& region, std::int64_t n, F&& value_of) {
    region.single([&]() {
        if (static_cast<int>(worker_seen_.size()) < region.n_workers()) {
            worker_seen_.resize(static_cast<std::size_t>(region.n_workers()));
        }
    });
    const bool first = empty();
    region.for_chunks(0, n, kBlock, Scheduling::Dynamic,
        [&](std::int64_t b, std::int64_t e, int worker) {
        const std::size_t blk = static_cast<std::size_t>(b / kBlock);
        auto& seen = worker_seen_[static_cast<std::size_t>(worker)];
        auto& present = block_present_[blk];
        present.clear();
        auto& slots = slots_[blk];
        std::int64_t changed = 0;
        for (std::int64_t i = b; i < e; ++i) {
            const int v = value_of(i);
            const std::size_t g = static_cast<std::size_t>(v);
            if (g >= seen.size()) seen.resize(g + 1, 0);
            if (!seen[g]) {
                seen[g] = 1;
                present.push_back(v);
            }

            const std::size_t m = static_cast<std::size_t>(i);
            if (first) {
                first_value_[m] = v;
                first_count_[m] = 1;
                latest_[m] = 0;
                head_[m] = kNone;
                continue;
            }
            // Slot of the latest value: ordinal 0 is the first value.
            const unsigned latest = latest_[m];
            std::uint32_t k = head_[m];
            for (unsigned o = 1; o < latest; ++o) k = next_of(slots[k]);
            const int cur = latest == 0 ? first_value_[m] : slots[k].value;
            if (v == cur) {
                if (latest == 0) ++first_count_[m];
                else ++slots[k].link;
                continue;
            }
            ++changed;
            // Another value: count it in its slot, or append one.
            if (first_value_[m] == v) {
                ++first_count_[m];
                latest_[m] = 0;
                continue;
            }
            unsigned o = 1;
            std::uint32_t prev = kNone;
            for (k = head_[m]; k != kNone && slots[k].value != v; prev = k, k = next_of(slots[k])) ++o;
            if (k == kNone) {
                k = static_cast<std::uint32_t>(slots.size());
                if (slots.size() == slots.capacity()) {
                    // Grow by a quarter: the slot vectors are alive at the
                    // peak, and doubling would leave a third of them unused.
                    slots.reserve(slots.size() + slots.size() / 4 + 64);
                }
                slots.push_back({v, kNone << 8});
                if (prev == kNone) head_[m] = k;
                else slots[prev].link = (k << 8) | count_of(slots[prev]);
            }
            ++slots[k].link;
            latest_[m] = static_cast<std::uint8_t>(o);
        }
        for (int value : present) seen[static_cast<std::size_t>(value)] = 0;
        block_changed_[blk] = changed;
    });
}

inline void AssignmentVoteTable::end_push() {
    const int t = static_cast<int>(n_entries_);
    if (t > 0) {
        std::int64_t changed = 0;
        for (std::int64_t c : block_changed_) changed += c;
        n_changed_.push_back(changed);
    }
    for (const auto& present : block_present_) {
        for (int v : present) {
            const std::size_t g = static_cast<std::size_t>(v);
            if (g >= last_entry_.size()) {
                last_entry_.resize(g + 1, -2);
                streak_.resize(g + 1, 0);
            }
            if (last_entry_[g] == t) continue;
            streak_[g] = last_entry_[g] == t - 1 ? streak_[g] + 1 : 1;
            last_entry_[g] = t;
        }
    }
    ++n_entries_;
}

inline void AssignmentVoteTable::push_back(const std::vector<int>& row) {
    const std::int64_t n = static_cast<std::int64_t>(row.size());
    begin_push(n, kMaxEntries);
    parallel_region([&](ParallelRegion& region) {
        push_rows(region, n, [&row](std::int64_t i) { return row[static_cast<std::size_t>(i)]; });
    });
    end_push();
}

} // namespace baysor
