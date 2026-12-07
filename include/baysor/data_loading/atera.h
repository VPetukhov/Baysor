#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace baysor {

/// True for the native transcript store: a `.zip` path is read as Atera input.
bool is_atera_transcripts(const std::string& path);

struct AteraRow {
    double x, y, z, qv;
    std::uint64_t transcript_id, cell_id; // UINT64_MAX = unassigned cell
    std::size_t gene;
    bool overlaps_nucleus;
};

/// Zarr v2 in a STORED ZIP/ZIP64 archive. Memory is bounded by the ZIP index,
/// gene/tile metadata and one decoded chunk per array, never by tile size.
/// Every scan visits ALL rows in grid_keys order, including controls.
class AteraReader {
public:
    explicit AteraReader(const std::string& path);
    ~AteraReader();
    AteraReader(const AteraReader&) = delete;
    AteraReader& operator=(const AteraReader&) = delete;
    const std::vector<std::string>& genes() const;
    const std::vector<bool>& is_gene() const;
    std::uint64_t n_rows() const;
    bool stored_ids() const;
    void scan(const std::function<void(const AteraRow&)>& callback, bool with_prior = true);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace baysor
