#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace baysor {

/// True for the native transcript store: a `.zip` path is read as Atera input.
/// The CLI requires `--atera` for a positional `.zip`; this detection stays for
/// the path the flag resolves.
bool is_atera_transcripts(const std::string& path);

struct AteraRow {
    double x, y, z, qv;
    std::uint64_t transcript_id, cell_id; // UINT64_MAX = unassigned cell
    std::size_t gene;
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
    /// Without `with_ids` the stored IDs are not decoded and `transcript_id` is 0.
    void scan(const std::function<void(const AteraRow&)>& callback, bool with_prior = true,
              bool with_ids = true);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace baysor
