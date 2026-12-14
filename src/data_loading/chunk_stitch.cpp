#include "baysor/data_loading/chunk_stitch.h"

#include "baysor/data_loading/chunk_runner.h"
#include "baysor/data_loading/chunks.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/thread_pool.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace baysor {

namespace {

namespace fs = std::filesystem;

/// The stitch format (the `.fin`/`.map` layout and the rules): bump when the
/// bytes or the semantics change, so that --resume does not keep old results.
constexpr std::int32_t kStitchVersion = 1;
/// The most chunks that may process one molecule (a corner is 4; the halo is
/// narrow, so this is generous).
constexpr int kMaxMembers = 16;

// ============================================================================
// Label files (.fin, .map)
// ============================================================================

constexpr char kLabelMagic[12] = {'B', 'A', 'Y', 'S', 'O', 'R', 'L', 'A', 'B', 'E', 'L', '\0'};
constexpr std::int64_t kLabelHeaderBytes = 32;

struct LabelHeader {
    std::int32_t version = kStitchVersion;
    std::int64_t count = 0;
    std::uint64_t fingerprint = 0;
};

void write_label_file(const std::string& path, std::int64_t count, std::uint64_t fingerprint,
                      const std::vector<std::int32_t>& values) {
    if (static_cast<std::int64_t>(values.size()) != count) {
        throw std::runtime_error("chunk stitch: the label file's value count does not match");
    }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("chunk stitch: cannot write '" + tmp + "'");
        std::array<char, kLabelHeaderBytes> header{};
        std::memcpy(header.data(), kLabelMagic, sizeof(kLabelMagic));
        LabelHeader h;
        h.count = count;
        h.fingerprint = fingerprint;
        std::size_t off = sizeof(kLabelMagic);
        std::memcpy(header.data() + off, &h.version, sizeof(h.version)); off += 4;
        std::memcpy(header.data() + off, &h.count, sizeof(h.count)); off += 8;
        std::memcpy(header.data() + off, &h.fingerprint, sizeof(h.fingerprint)); off += 8;
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        if (!values.empty()) {
            out.write(reinterpret_cast<const char*>(values.data()),
                      static_cast<std::streamsize>(values.size() * sizeof(std::int32_t)));
        }
        out.flush();
        if (!out) throw std::runtime_error("chunk stitch: cannot write '" + tmp + "'");
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        throw std::runtime_error("chunk stitch: cannot rename '" + tmp + "' to '" + path + "': " +
                                 ec.message());
    }
}

/// A streaming `.fin` writer: the pass writes the rows of every chunk in the
/// chunk's own order, so one buffered writer per chunk needs no whole array.
class LabelWriter {
public:
    LabelWriter(const std::string& path, std::uint64_t fingerprint)
        : path_(path), tmp_(path + ".tmp"), fingerprint_(fingerprint) {
        out_.open(tmp_, std::ios::binary | std::ios::trunc);
        if (!out_) throw std::runtime_error("chunk stitch: cannot write '" + tmp_ + "'");
        std::array<char, kLabelHeaderBytes> header{};
        std::memcpy(header.data(), kLabelMagic, sizeof(kLabelMagic));
        std::size_t off = sizeof(kLabelMagic);
        std::int32_t version = kStitchVersion;
        std::int64_t count = 0;
        std::memcpy(header.data() + off, &version, sizeof(version)); off += 4;
        std::memcpy(header.data() + off, &count, sizeof(count)); off += 8;
        std::memcpy(header.data() + off, &fingerprint_, sizeof(fingerprint_)); off += 8;
        out_.write(header.data(), static_cast<std::streamsize>(header.size()));
        buffer_.reserve(1 << 16);
    }

    void append(std::int32_t value) {
        buffer_.push_back(value);
        if (buffer_.size() >= (1u << 16)) flush();
    }

    void finish(std::int64_t expected_count) {
        flush();
        if (count_ != expected_count) {
            throw std::runtime_error("chunk stitch: '" + tmp_ + "' got " + std::to_string(count_) +
                                     " values, expected " + std::to_string(expected_count));
        }
        out_.flush();
        if (!out_) throw std::runtime_error("chunk stitch: cannot write '" + tmp_ + "'");
        out_.close();
        // Rewrite the count in the header.
        {
            std::fstream patch(tmp_, std::ios::binary | std::ios::in | std::ios::out);
            if (!patch) throw std::runtime_error("chunk stitch: cannot rewrite '" + tmp_ + "'");
            patch.seekp(static_cast<std::streamoff>(sizeof(kLabelMagic) + 4));
            patch.write(reinterpret_cast<const char*>(&count_), sizeof(count_));
            if (!patch) throw std::runtime_error("chunk stitch: cannot rewrite '" + tmp_ + "'");
        }
        std::error_code ec;
        fs::rename(tmp_, path_, ec);
        if (ec) {
            fs::remove(tmp_, ec);
            throw std::runtime_error("chunk stitch: cannot rename '" + tmp_ + "' to '" + path_ +
                                     "': " + ec.message());
        }
    }

private:
    void flush() {
        if (buffer_.empty()) return;
        out_.write(reinterpret_cast<const char*>(buffer_.data()),
                   static_cast<std::streamsize>(buffer_.size() * sizeof(std::int32_t)));
        count_ += static_cast<std::int64_t>(buffer_.size());
        buffer_.clear();
        if (!out_) throw std::runtime_error("chunk stitch: cannot write '" + tmp_ + "'");
    }

    std::string path_;
    std::string tmp_;
    std::ofstream out_;
    std::vector<std::int32_t> buffer_;
    std::int64_t count_ = 0;
    std::uint64_t fingerprint_ = 0;
};

bool read_label_file(const std::string& path, std::int64_t expected_count,
                     std::uint64_t expected_fingerprint, std::vector<std::int32_t>* values,
                     std::string* why) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { if (why) *why = "missing"; return false; }
    std::array<char, kLabelHeaderBytes> header{};
    in.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (!in || std::memcmp(header.data(), kLabelMagic, sizeof(kLabelMagic)) != 0) {
        if (why) *why = "not a label file";
        return false;
    }
    LabelHeader h;
    std::size_t off = sizeof(kLabelMagic);
    std::memcpy(&h.version, header.data() + off, sizeof(h.version)); off += 4;
    std::memcpy(&h.count, header.data() + off, sizeof(h.count)); off += 8;
    std::memcpy(&h.fingerprint, header.data() + off, sizeof(h.fingerprint)); off += 8;
    if (h.version != kStitchVersion) { if (why) *why = "another format version"; return false; }
    if (h.count != expected_count) { if (why) *why = "another row count"; return false; }
    if (expected_fingerprint != 0 && h.fingerprint != expected_fingerprint) {
        if (why) *why = "another stitch";
        return false;
    }
    std::error_code ec;
    const std::int64_t file_bytes = static_cast<std::int64_t>(fs::file_size(path, ec));
    if (ec || file_bytes != kLabelHeaderBytes + expected_count * 4) {
        if (why) *why = "truncated";
        return false;
    }
    values->assign(static_cast<std::size_t>(expected_count), 0);
    if (expected_count > 0) {
        in.read(reinterpret_cast<char*>(values->data()),
                static_cast<std::streamsize>(values->size() * sizeof(std::int32_t)));
        if (!in) { if (why) *why = "truncated"; values->clear(); return false; }
    }
    return true;
}

// ============================================================================
// The merge of the chunks' rows
// ============================================================================

/// One molecule as the chunk files of one piece have it.
struct MoleculeGroup {
    std::int64_t key = 0;
    int n = 0;
    int owner = -1;
    std::array<std::pair<int, int>, kMaxMembers> members{};  ///< (dense chunk, local cell)
};

/// The rows of every chunk of a piece merged by input row: the store writes the
/// rows of a chunk in input row order, so one buffered stream per chunk is a
/// k-way merge. Every molecule appears once per chunk that processed it, with
/// exactly one core row (its owner).
class ChunkRowMerger {
public:
    ChunkRowMerger(const std::string& dir, const std::vector<int>& chunk_ids) {
        streams_.reserve(chunk_ids.size());
        for (std::size_t c = 0; c < chunk_ids.size(); ++c) {
            const int id = chunk_ids[c];
            Stream s;
            s.dense = static_cast<int>(c);
            s.rows = std::make_unique<ChunkRowStream>(
                (fs::path(dir) / ("chunk-" + std::to_string(id) + ".mol")).string());
            s.seg = std::make_unique<ChunkSegMoleculeStream>(chunk_seg_path(dir, id));
            if (s.rows->rows() != s.seg->rows()) {
                throw std::runtime_error(
                    "chunk stitch: chunk " + std::to_string(id) + " has " +
                    std::to_string(s.rows->rows()) + " store rows but " +
                    std::to_string(s.seg->rows()) + " rows in its .seg file; run the chunked "
                    "segmentation again (without --resume)");
            }
            if (!s.rows->next()) continue;
            if (!s.seg->next()) throw std::runtime_error("chunk stitch: an empty .seg file");
            check_core(s, id);
            heap_.push(HeapItem{s.rows->row().input_row, s.dense});
            streams_.push_back(std::move(s));
        }
    }

    /// The next molecule in input row order; false at the end.
    bool next(MoleculeGroup* group) {
        if (heap_.empty()) return false;
        group->key = heap_.top().key;
        group->n = 0;
        group->owner = -1;
        while (!heap_.empty() && heap_.top().key == group->key) {
            const int c = heap_.top().dense;
            heap_.pop();
            Stream& s = streams_[static_cast<std::size_t>(c)];
            if (group->n >= kMaxMembers) {
                throw std::runtime_error("chunk stitch: a molecule is processed by more than " +
                                         std::to_string(kMaxMembers) + " chunks");
            }
            const bool core = s.rows->row().core;
            group->members[static_cast<std::size_t>(group->n)] =
                std::pair<int, int>{c, s.seg->row().local_cell};
            ++group->n;
            if (core) {
                if (group->owner >= 0) {
                    throw std::runtime_error("chunk stitch: molecule " + std::to_string(group->key) +
                                             " is a core row of two chunks");
                }
                group->owner = c;
            }
            advance(s);
        }
        if (group->owner < 0) {
            throw std::runtime_error("chunk stitch: molecule " + std::to_string(group->key) +
                                     " is a core row of no chunk");
        }
        // Members in chunk order: the rescue's tie-break follows the chunks.
        std::sort(group->members.begin(), group->members.begin() + group->n);
        return true;
    }

    std::int64_t rows_of(int dense) const {
        return streams_[static_cast<std::size_t>(dense)].rows->rows();
    }

private:
    struct Stream {
        int dense = 0;
        std::unique_ptr<ChunkRowStream> rows;
        std::unique_ptr<ChunkSegMoleculeStream> seg;
    };
    struct HeapItem {
        std::int64_t key = 0;
        int dense = 0;
        bool operator>(const HeapItem& o) const { return key > o.key; }
    };

    static void check_core(Stream& s, int id) {
        if (s.rows->row().core != (s.seg->row().core != 0)) {
            throw std::runtime_error("chunk stitch: chunk " + std::to_string(id) +
                                     " disagrees with its .seg file about a core row");
        }
    }

    void advance(Stream& s) {
        if (!s.rows->next()) return;
        if (!s.seg->next()) throw std::runtime_error("chunk stitch: a .seg file is truncated");
        check_core(s, s.rows->chunk_id());
        heap_.push(HeapItem{s.rows->row().input_row, s.dense});
    }

    std::vector<Stream> streams_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap_;
};

// ============================================================================
// stitch.json
// ============================================================================

constexpr const char* kStitchJsonFormat = "baysor-chunk-stitch";

nlohmann::json empty_stitch_json() {
    return nlohmann::json{{"format", kStitchJsonFormat}, {"version", 1},
                          {"pieces", nlohmann::json::object()}};
}

nlohmann::json read_stitch_json(const std::string& dir) {
    std::ifstream in(chunk_stitch_json_path(dir));
    if (!in) return empty_stitch_json();
    nlohmann::json j;
    try {
        in >> j;
    } catch (const std::exception&) {
        return empty_stitch_json();
    }
    if (!j.is_object() || j.value("format", "") != kStitchJsonFormat) return empty_stitch_json();
    if (!j.contains("pieces") || !j["pieces"].is_object()) {
        j["pieces"] = nlohmann::json::object();
    }
    return j;
}

nlohmann::json stitch_record_json(const ChunkStitchResult& r) {
    nlohmann::json chunks = nlohmann::json::array();
    for (const auto& c : r.chunks) {
        chunks.push_back({{"id", c.chunk_id}, {"local_id", c.local_id}, {"rows", c.rows},
                          {"core_rows", c.core_rows}, {"cells", c.n_cells},
                          {"seg_fingerprint", c.seg_fingerprint}, {"seconds", c.seconds}});
    }
    const StitchDiagnostics& d = r.diag;
    return nlohmann::json{
        {"fingerprint", r.fingerprint},
        {"n_chunks", r.n_chunks},
        {"n_cells", r.n_cells},
        {"molecules", r.molecules},
        {"seconds", r.seconds},
        {"read_seconds", r.read_seconds},
        {"match_seconds", r.match_seconds},
        {"write_seconds", r.write_seconds},
        {"chunks", chunks},
        {"diagnostics", {{"versions", d.versions}, {"groups", d.groups},
                         {"matched_versions", d.matched_versions},
                         {"matched_pairs", d.matched_pairs},
                         {"kept_cells", d.kept_cells},
                         {"unmatched_versions", d.unmatched_versions},
                         {"noise_molecules", d.noise_molecules},
                         {"translated_molecules", d.translated_molecules},
                         {"orphaned_molecules", d.orphaned_molecules},
                         {"rescued_molecules", d.rescued_molecules},
                         {"far_molecules", d.far_molecules},
                         {"empty_cells", d.empty_cells}}},
    };
}

ChunkStitchResult result_from_json(int component, const nlohmann::json& j) {
    ChunkStitchResult r;
    r.component = component;
    r.fingerprint = j.value("fingerprint", std::uint64_t{0});
    r.n_chunks = j.value("n_chunks", 0);
    r.n_cells = j.value("n_cells", 0);
    r.molecules = j.value("molecules", std::int64_t{0});
    r.seconds = j.value("seconds", 0.0);
    r.read_seconds = j.value("read_seconds", 0.0);
    r.match_seconds = j.value("match_seconds", 0.0);
    r.write_seconds = j.value("write_seconds", 0.0);
    for (const auto& c : j.value("chunks", nlohmann::json::array())) {
        ChunkStitchChunk chunk;
        chunk.chunk_id = c.value("id", 0);
        chunk.local_id = c.value("local_id", 0);
        chunk.rows = c.value("rows", std::int64_t{0});
        chunk.core_rows = c.value("core_rows", std::int64_t{0});
        chunk.n_cells = c.value("cells", 0);
        chunk.seg_fingerprint = c.value("seg_fingerprint", std::uint64_t{0});
        chunk.seconds = c.value("seconds", 0.0);
        r.chunks.push_back(chunk);
    }
    if (j.contains("diagnostics")) {
        const auto& d = j["diagnostics"];
        r.diag.versions = d.value("versions", std::int64_t{0});
        r.diag.groups = d.value("groups", std::int64_t{0});
        r.diag.matched_versions = d.value("matched_versions", std::int64_t{0});
        r.diag.matched_pairs = d.value("matched_pairs", std::int64_t{0});
        r.diag.kept_cells = d.value("kept_cells", std::int64_t{0});
        r.diag.unmatched_versions = d.value("unmatched_versions", std::int64_t{0});
        r.diag.noise_molecules = d.value("noise_molecules", std::int64_t{0});
        r.diag.translated_molecules = d.value("translated_molecules", std::int64_t{0});
        r.diag.orphaned_molecules = d.value("orphaned_molecules", std::int64_t{0});
        r.diag.rescued_molecules = d.value("rescued_molecules", std::int64_t{0});
        r.diag.far_molecules = d.value("far_molecules", std::int64_t{0});
        r.diag.empty_cells = d.value("empty_cells", std::int64_t{0});
    }
    return r;
}

}  // namespace

// ============================================================================
// The pure rules of §3.5
// ============================================================================

StitchLabeling stitch_labeling(
    const std::vector<StitchVersion>& versions,
    int n_chunks,
    const std::function<void(const std::function<void(const StitchMolecule&)>&)>& visit,
    const std::function<int(double, double)>& chunk_of,
    const StitchRules& rules
) {
    const std::int64_t total = static_cast<std::int64_t>(versions.size());
    StitchLabeling out;
    out.version_final.assign(static_cast<std::size_t>(total), 0);
    out.version_global.assign(static_cast<std::size_t>(total), 0);
    out.version_rep.assign(static_cast<std::size_t>(total), -1);
    out.version_size.assign(static_cast<std::size_t>(total), 0);
    out.global_size.assign(static_cast<std::size_t>(total), 0);
    out.global_chunk.assign(static_cast<std::size_t>(total), -1);
    out.diag.versions = total;

    // Version index -> chunk, local cell, home and size. The index is
    // chunk-major (chunk order, then local order).
    std::vector<int> chunk_cells(static_cast<std::size_t>(n_chunks), 0);
    for (const auto& v : versions) {
        if (v.chunk < 0 || v.chunk >= n_chunks) {
            throw std::runtime_error("chunk stitch: a version without a chunk");
        }
        if (v.cell <= 0) throw std::runtime_error("chunk stitch: a version without a cell");
        chunk_cells[static_cast<std::size_t>(v.chunk)] =
            std::max(chunk_cells[static_cast<std::size_t>(v.chunk)], v.cell);
    }
    std::vector<std::int64_t> version_offsets(static_cast<std::size_t>(n_chunks) + 1, 0);
    for (int c = 0; c < n_chunks; ++c) {
        version_offsets[static_cast<std::size_t>(c) + 1] =
            version_offsets[static_cast<std::size_t>(c)] + chunk_cells[static_cast<std::size_t>(c)];
    }
    if (version_offsets.back() != total) {
        throw std::runtime_error("chunk stitch: the version table is incomplete");
    }
    out.version_offsets = version_offsets;
    std::vector<int> chunk_of_version(static_cast<std::size_t>(total), 0);
    std::vector<int> home(static_cast<std::size_t>(total), -1);
    std::vector<std::int64_t> size(static_cast<std::size_t>(total), 0);
    std::vector<double> cx(static_cast<std::size_t>(total), 0.0);
    std::vector<double> cy(static_cast<std::size_t>(total), 0.0);
    std::vector<std::uint8_t> present(static_cast<std::size_t>(total), 0);
    std::vector<std::uint8_t> has_core(static_cast<std::size_t>(total), 0);
    for (const auto& v : versions) {
        const std::int64_t idx =
            version_offsets[static_cast<std::size_t>(v.chunk)] + (v.cell - 1);
        chunk_of_version[static_cast<std::size_t>(idx)] = v.chunk;
        size[static_cast<std::size_t>(idx)] = v.size;
        out.version_size[static_cast<std::size_t>(idx)] = v.size;
        cx[static_cast<std::size_t>(idx)] = v.x;
        cy[static_cast<std::size_t>(idx)] = v.y;
        present[static_cast<std::size_t>(idx)] = 1;
        // A centroid in no chunk of the piece (a hole in the tissue, a bin of another piece)
        // has no home: the version is kept by the run that produced it.
        const int home_chunk = chunk_of(v.x, v.y);
        home[static_cast<std::size_t>(idx)] =
            home_chunk >= 0 && home_chunk < n_chunks ? home_chunk : v.chunk;
    }
    for (std::int64_t i = 0; i < total; ++i) {
        if (!present[static_cast<std::size_t>(i)]) {
            throw std::runtime_error("chunk stitch: a local cell is missing from the version table");
        }
    }

    // --- Pass A: the molecules the two runs of a chunk pair both processed ---
    // inter[(v, w)]  = molecules assigned to both versions (v < w);
    // touch[(v, b)]  = molecules of version v processed by chunk b.
    std::unordered_map<std::uint64_t, std::int32_t> inter;
    std::unordered_map<std::uint64_t, std::int32_t> touch;
    const auto version_key = [](std::int64_t v, int chunk) {
        return (static_cast<std::uint64_t>(v) << 20) | static_cast<std::uint64_t>(chunk);
    };
    const auto pair_key = [](std::int64_t a, std::int64_t b) {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
    };
    visit([&](const StitchMolecule& m) {
        ++out.diag.molecules;
        // The version of the chunk whose core holds the molecule has a core
        // molecule (the cell table no longer counts them per cell).
        for (int i = 0; i < m.n; ++i) {
            const auto& member = m.members[static_cast<std::size_t>(i)];
            if (member.first == m.owner && member.second > 0) {
                has_core[static_cast<std::size_t>(version_offsets[static_cast<std::size_t>(m.owner)] +
                                                  (member.second - 1))] = 1;
                break;
            }
        }
        if (m.n < 2) return;
        if (m.n > kMaxMembers) {
            throw std::runtime_error("chunk stitch: a molecule is processed by " +
                                     std::to_string(m.n) + " chunks");
        }
        std::array<std::int64_t, kMaxMembers> idx{};
        std::array<int, kMaxMembers> chunk{};
        for (int i = 0; i < m.n; ++i) {
            const auto& member = m.members[static_cast<std::size_t>(i)];
            chunk[static_cast<std::size_t>(i)] = member.first;
            idx[static_cast<std::size_t>(i)] =
                version_offsets[static_cast<std::size_t>(member.first)] + (member.second - 1);
        }
        for (int i = 0; i < m.n; ++i) {
            if (m.members[static_cast<std::size_t>(i)].second <= 0) continue;
            for (int j = 0; j < m.n; ++j) {
                if (i == j) continue;
                ++touch[version_key(idx[static_cast<std::size_t>(i)],
                                    chunk[static_cast<std::size_t>(j)])];
            }
            for (int j = i + 1; j < m.n; ++j) {
                if (m.members[static_cast<std::size_t>(j)].second <= 0) continue;
                ++inter[pair_key(idx[static_cast<std::size_t>(i)],
                                 idx[static_cast<std::size_t>(j)])];
            }
        }
    });

    // --- The best partner of every version in every other chunk -------------
    struct InterPair { std::int64_t a; std::int64_t b; std::int32_t n; };
    std::vector<InterPair> pairs;
    pairs.reserve(inter.size());
    for (const auto& [key, n] : inter) {
        pairs.push_back(InterPair{static_cast<std::int64_t>(key >> 32),
                                  static_cast<std::int64_t>(key & 0xffffffffULL), n});
    }
    std::sort(pairs.begin(), pairs.end(), [](const InterPair& x, const InterPair& y) {
        return x.a != y.a ? x.a < y.a : x.b < y.b;
    });
    // (version, other chunk) -> (best Jaccard, best version in that chunk).
    std::unordered_map<std::uint64_t, std::pair<double, std::int64_t>> best;
    for (const InterPair& p : pairs) {
        const int ca = chunk_of_version[static_cast<std::size_t>(p.a)];
        const int cb = chunk_of_version[static_cast<std::size_t>(p.b)];
        const auto ta = touch.find(version_key(p.a, cb));
        const auto tb = touch.find(version_key(p.b, ca));
        if (ta == touch.end() || tb == touch.end()) continue;
        const double denom = static_cast<double>(ta->second) + static_cast<double>(tb->second) -
                             static_cast<double>(p.n);
        if (!(denom > 0)) continue;
        const double jac = static_cast<double>(p.n) / denom;
        auto improve = [&](std::int64_t v, int other_chunk, std::int64_t other) {
            const std::uint64_t key = version_key(v, other_chunk);
            auto it = best.find(key);
            if (it == best.end()) {
                best.emplace(key, std::make_pair(jac, other));
            } else if (jac > it->second.first ||
                       (jac == it->second.first && other < it->second.second)) {
                it->second = std::make_pair(jac, other);
            }
        };
        improve(p.a, cb, p.b);
        improve(p.b, ca, p.a);
    }

    // --- Union-find over the mutual best pairs -------------------------------
    std::vector<std::int32_t> parent(static_cast<std::size_t>(total));
    for (std::int64_t i = 0; i < total; ++i) {
        parent[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i);
    }
    const std::function<std::int32_t(std::int32_t)> find = [&](std::int32_t i) {
        while (parent[static_cast<std::size_t>(i)] != i) {
            parent[static_cast<std::size_t>(i)] =
                parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(i)])];
            i = parent[static_cast<std::size_t>(i)];
        }
        return i;
    };
    // The mutual check needs each version's best in the other's chunk; iterate
    // the best map (the result does not depend on the order).
    std::int64_t unions = 0;
    for (const auto& [key, b] : best) {
        if (b.first < rules.min_jaccard) continue;
        const std::int64_t v = static_cast<std::int64_t>(key >> 20);
        const std::int64_t w = b.second;
        if (w < 0 || w >= total) continue;
        const int own_chunk = chunk_of_version[static_cast<std::size_t>(v)];
        const auto reverse = best.find(version_key(w, own_chunk));
        if (reverse == best.end() || reverse->second.second != v) continue;
        const std::int32_t rv = find(static_cast<std::int32_t>(v));
        const std::int32_t rw = find(static_cast<std::int32_t>(w));
        if (rv != rw) {
            parent[static_cast<std::size_t>(rv)] = rw;
            ++unions;
        }
    }
    out.diag.matched_pairs = unions;

    // --- Groups, the kept version and the global ids -------------------------
    // The members of a group are its versions in ascending index order (the
    // order the O(total x groups) collection used to produce), from one
    // counting pass and one placement pass. The per-group work below then runs
    // over independent groups in parallel; every group's result depends only
    // on its own (ascending) members and the chunk map.
    std::vector<std::int32_t> root(static_cast<std::size_t>(total));
    std::vector<std::int64_t> group_start(static_cast<std::size_t>(total) + 1, 0);
    for (std::int64_t i = 0; i < total; ++i) {
        root[static_cast<std::size_t>(i)] = find(static_cast<std::int32_t>(i));
        ++group_start[static_cast<std::size_t>(root[static_cast<std::size_t>(i)]) + 1];
    }
    for (std::int64_t i = 0; i < total; ++i) {
        group_start[static_cast<std::size_t>(i) + 1] += group_start[static_cast<std::size_t>(i)];
    }
    std::vector<std::int64_t> members(static_cast<std::size_t>(total));
    {
        std::vector<std::int64_t> write(group_start.begin(), group_start.end() - 1);
        for (std::int64_t i = 0; i < total; ++i) {
            members[static_cast<std::size_t>(write[static_cast<std::size_t>(
                root[static_cast<std::size_t>(i)])]++)] = i;
        }
    }
    std::vector<std::int64_t> roots;
    roots.reserve(static_cast<std::size_t>(total));
    for (std::int64_t r = 0; r < total; ++r) {
        if (root[static_cast<std::size_t>(r)] == r) roots.push_back(r);
    }
    const std::int64_t n_groups = static_cast<std::int64_t>(roots.size());
    std::vector<std::int32_t> keep(static_cast<std::size_t>(total), 0);
    struct GroupTally {
        std::int64_t unmatched = 0;
        std::int64_t matched = 0;
    };
    const GroupTally tally = parallel_reduce<GroupTally>(0, n_groups, 4096, GroupTally{},
        [&](std::int64_t begin_g, std::int64_t end_g, GroupTally& acc) {
            for (std::int64_t g = begin_g; g < end_g; ++g) {
                const std::int64_t r = roots[static_cast<std::size_t>(g)];
                const std::int64_t begin = group_start[static_cast<std::size_t>(r)];
                const std::int64_t end = group_start[static_cast<std::size_t>(r) + 1];
                const std::int64_t n = end - begin;
                std::int64_t rep = -1;
                if (n == 1) {
                    if (home[static_cast<std::size_t>(r)] ==
                        chunk_of_version[static_cast<std::size_t>(r)]) {
                        rep = r;
                    } else {
                        ++acc.unmatched;
                    }
                } else {
                    acc.matched += n;
                    double mx = 0, my = 0;
                    for (std::int64_t i = begin; i < end; ++i) {
                        const std::int64_t m = members[static_cast<std::size_t>(i)];
                        mx += cx[static_cast<std::size_t>(m)];
                        my += cy[static_cast<std::size_t>(m)];
                    }
                    mx /= static_cast<double>(n);
                    my /= static_cast<double>(n);
                    const int g_home = chunk_of(mx, my);
                    for (std::int64_t i = begin; i < end; ++i) {
                        const std::int64_t m = members[static_cast<std::size_t>(i)];
                        if (chunk_of_version[static_cast<std::size_t>(m)] == g_home) {
                            rep = m;
                            break;
                        }
                    }
                    if (rep < 0) {
                        std::int64_t best_size = -1;
                        for (std::int64_t i = begin; i < end; ++i) {
                            const std::int64_t m = members[static_cast<std::size_t>(i)];
                            if (size[static_cast<std::size_t>(m)] > best_size) {
                                best_size = size[static_cast<std::size_t>(m)];
                                rep = m;
                            }
                        }
                    }
                }
                for (std::int64_t i = begin; i < end; ++i) {
                    const std::int64_t m = members[static_cast<std::size_t>(i)];
                    out.version_rep[static_cast<std::size_t>(m)] = static_cast<std::int32_t>(rep);
                }
                if (rep >= 0) keep[static_cast<std::size_t>(rep)] = 1;
            }
        },
        [](GroupTally a, const GroupTally& b) {
            a.unmatched += b.unmatched;
            a.matched += b.matched;
            return a;
        });
    out.diag.unmatched_versions = tally.unmatched;
    out.diag.matched_versions = tally.matched;
    out.diag.groups = n_groups;

    // Ids: chunk order, then local order (the version index is chunk-major).
    const auto number_kept_versions = [&]() {
        out.global_size.clear();
        out.global_chunk.clear();
        std::int32_t next_id = 0;
        for (std::int64_t i = 0; i < total; ++i) {
            out.version_global[static_cast<std::size_t>(i)] = 0;
            if (!keep[static_cast<std::size_t>(i)]) continue;
            out.version_global[static_cast<std::size_t>(i)] = ++next_id;
            out.global_size.push_back(size[static_cast<std::size_t>(i)]);
            out.global_chunk.push_back(chunk_of_version[static_cast<std::size_t>(i)]);
        }
        out.n_cells = next_id;
        out.diag.kept_cells = next_id;
        for (std::int64_t i = 0; i < total; ++i) {
            const std::int32_t rep = out.version_rep[static_cast<std::size_t>(i)];
            out.version_final[static_cast<std::size_t>(i)] =
                rep >= 0 ? out.version_global[static_cast<std::size_t>(rep)] : 0;
        }
    };
    number_kept_versions();

    // A kept version that ends with no molecule its keeper's run processed
    // gets no number: the cell tables would hold a row without molecules. A
    // version with a core molecule of its own chunk always has one; for the
    // others the molecules are counted by the labels just given.
    bool maybe_empty = false;
    for (std::int64_t i = 0; i < total && !maybe_empty; ++i) {
        maybe_empty = keep[static_cast<std::size_t>(i)] && !has_core[static_cast<std::size_t>(i)];
    }
    if (maybe_empty) {
        std::vector<std::int64_t> seen(static_cast<std::size_t>(out.n_cells), 0);
        visit([&](const StitchMolecule& m) {
            const std::int32_t label = stitch_molecule_label(out, m);
            if (label <= 0) return;
            const int keeper = out.global_chunk[static_cast<std::size_t>(label - 1)];
            for (const auto& member : m.members) {
                if (member.first == keeper) {
                    ++seen[static_cast<std::size_t>(label - 1)];
                    return;
                }
            }
        });
        std::int64_t dropped = 0;
        for (std::int64_t i = 0; i < total; ++i) {
            if (!keep[static_cast<std::size_t>(i)] || has_core[static_cast<std::size_t>(i)]) continue;
            if (seen[static_cast<std::size_t>(out.version_global[static_cast<std::size_t>(i)] - 1)] > 0) continue;
            keep[static_cast<std::size_t>(i)] = 0;
            ++dropped;
        }
        if (dropped > 0) number_kept_versions();
        out.diag.empty_cells = dropped;
    }
    return out;
}

std::int32_t stitch_molecule_label(const StitchLabeling& labeling,
                                   const StitchMolecule& molecule) {
    if (molecule.owner < 0 || molecule.owner + 1 >=
            static_cast<int>(labeling.version_offsets.size())) {
        return 0;
    }
    int owner_cell = 0;
    for (const auto& member : molecule.members) {
        if (member.first == molecule.owner) { owner_cell = member.second; break; }
    }
    if (owner_cell <= 0) return 0;
    const std::int64_t owner_version =
        labeling.version_offsets[static_cast<std::size_t>(molecule.owner)] + (owner_cell - 1);
    if (owner_version < 0 ||
        owner_version >= static_cast<std::int64_t>(labeling.version_final.size())) {
        throw std::runtime_error("chunk stitch: a molecule's owner version is out of range");
    }
    const std::int32_t label = labeling.version_final[static_cast<std::size_t>(owner_version)];
    if (label != 0) return label;
    // The fallback: the kept (or translated) cell another run gave it, the
    // largest if several (ties: the earlier chunk, as the members are sorted).
    std::int64_t best_size = -1;
    std::int32_t best_label = 0;
    for (const auto& member : molecule.members) {
        if (member.first == molecule.owner || member.second <= 0) continue;
        const std::int64_t v =
            labeling.version_offsets[static_cast<std::size_t>(member.first)] + (member.second - 1);
        if (v < 0 || v >= static_cast<std::int64_t>(labeling.version_final.size())) {
            throw std::runtime_error("chunk stitch: a member version is out of range");
        }
        const std::int32_t candidate = labeling.version_final[static_cast<std::size_t>(v)];
        if (candidate <= 0) continue;
        const std::int64_t size = labeling.global_size[static_cast<std::size_t>(candidate - 1)];
        if (size > best_size) {
            best_size = size;
            best_label = candidate;
        }
    }
    return best_label;
}

// ============================================================================
// Stitching a store
// ============================================================================

std::string chunk_fin_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".fin")).string();
}
std::string chunk_map_path(const std::string& dir, int chunk_id) {
    return (fs::path(dir) / ("chunk-" + std::to_string(chunk_id) + ".map")).string();
}
std::string chunk_stitch_json_path(const std::string& dir) {
    return (fs::path(dir) / "stitch.json").string();
}

std::vector<std::int32_t> read_chunk_fin(const std::string& dir, int chunk_id,
                                         std::int64_t rows, std::uint64_t fingerprint) {
    std::vector<std::int32_t> values;
    std::string why;
    if (!read_label_file(chunk_fin_path(dir, chunk_id), rows, fingerprint, &values, &why)) {
        throw std::runtime_error("chunk stitch: '" + chunk_fin_path(dir, chunk_id) + "' is " + why);
    }
    return values;
}

std::vector<std::int32_t> read_chunk_map(const std::string& dir, int chunk_id, int n_cells,
                                         std::uint64_t fingerprint) {
    std::vector<std::int32_t> values;
    std::string why;
    if (!read_label_file(chunk_map_path(dir, chunk_id), n_cells, fingerprint, &values, &why)) {
        throw std::runtime_error("chunk stitch: '" + chunk_map_path(dir, chunk_id) + "' is " + why);
    }
    return values;
}

ChunkFinStream::ChunkFinStream(const std::string& path, std::uint64_t fingerprint) {
    in_.open(path, std::ios::binary);
    if (!in_) throw std::runtime_error("chunk stitch: no '" + path + "'");
    std::array<char, kLabelHeaderBytes> header{};
    in_.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (!in_ || std::memcmp(header.data(), kLabelMagic, sizeof(kLabelMagic)) != 0) {
        throw std::runtime_error("chunk stitch: '" + path + "' is not a label file");
    }
    LabelHeader h;
    std::size_t off = sizeof(kLabelMagic);
    std::memcpy(&h.version, header.data() + off, sizeof(h.version)); off += 4;
    std::memcpy(&h.count, header.data() + off, sizeof(h.count)); off += 8;
    std::memcpy(&h.fingerprint, header.data() + off, sizeof(h.fingerprint)); off += 8;
    if (h.version != kStitchVersion) {
        throw std::runtime_error("chunk stitch: '" + path + "' has another format version");
    }
    if (h.count < 0) {
        throw std::runtime_error("chunk stitch: '" + path + "' has a negative row count");
    }
    if (fingerprint != 0 && h.fingerprint != fingerprint) {
        throw std::runtime_error("chunk stitch: '" + path + "' belongs to another stitch");
    }
    rows_ = h.count;
    fingerprint_ = h.fingerprint;
    buffer_.resize(kBlock);
}

std::int32_t ChunkFinStream::next() {
    if (at_ >= size_) fill();
    return buffer_[at_++];
}

void ChunkFinStream::fill() {
    in_.read(reinterpret_cast<char*>(buffer_.data()),
             static_cast<std::streamsize>(buffer_.size() * sizeof(std::int32_t)));
    size_ = static_cast<std::size_t>(in_.gcount()) / sizeof(std::int32_t);
    at_ = 0;
    if (size_ == 0) throw std::runtime_error("chunk stitch: a .fin file is truncated");
}

ChunkStitchResult stitch_chunks(const std::string& dir, int component,
                                const ChunkStitchOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    ChunkStore store(dir);
    const ChunkStoreMeta& meta = store.meta();
    std::vector<ChunkStoreChunk> chunks;
    for (const auto& c : meta.chunks) {
        if (c.component == component) chunks.push_back(c);
    }
    if (chunks.empty()) {
        throw std::runtime_error("chunk stitch: the store has no chunk of tissue piece " +
                                 std::to_string(component));
    }
    std::sort(chunks.begin(), chunks.end(),
              [](const ChunkStoreChunk& a, const ChunkStoreChunk& b) { return a.id < b.id; });

    ChunkStitchResult result;
    result.component = component;
    result.n_chunks = static_cast<int>(chunks.size());
    std::vector<int> chunk_ids;
    std::vector<std::int64_t> chunk_rows;
    chunk_ids.reserve(chunks.size());
    chunk_rows.reserve(chunks.size());

    // The cell tables of the piece become the version table.
    std::vector<StitchVersion> versions;
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const int id = chunks[c].id;
        ChunkSegMeta seg_meta;
        std::vector<ChunkSegCell> cells;
        read_chunk_seg_cells(chunk_seg_path(dir, id), &seg_meta, &cells);
        if (seg_meta.component != component) {
            throw std::runtime_error("chunk stitch: chunk " + std::to_string(id) +
                                     " belongs to another tissue piece");
        }
        if (seg_meta.n_rows != chunks[c].core_rows + chunks[c].halo_rows) {
            throw std::runtime_error("chunk stitch: chunk " + std::to_string(id) +
                                     " has " + std::to_string(seg_meta.n_rows) +
                                     " segmented rows but the store records " +
                                     std::to_string(chunks[c].core_rows + chunks[c].halo_rows));
        }
        ChunkStitchChunk info;
        info.chunk_id = id;
        info.local_id = chunks[c].local_id;
        info.rows = seg_meta.n_rows;
        info.core_rows = chunks[c].core_rows;
        info.n_cells = seg_meta.n_cells;
        info.seg_fingerprint = seg_meta.fingerprint;
        result.chunks.push_back(info);
        chunk_ids.push_back(id);
        chunk_rows.push_back(seg_meta.n_rows);
        for (int ci = 0; ci < seg_meta.n_cells; ++ci) {
            const ChunkSegCell& cell = cells[static_cast<std::size_t>(ci)];
            StitchVersion v;
            v.chunk = static_cast<int>(c);
            v.cell = ci + 1;
            v.x = cell.x;
            v.y = cell.y;
            v.size = cell.n_transcripts;
            versions.push_back(v);
        }
    }
    // Chunk ids of the store -> dense indices (the map returns store ids).
    int max_chunk_id = 0;
    for (const auto& c : meta.chunks) max_chunk_id = std::max(max_chunk_id, c.id);
    std::vector<int> dense_of_chunk(static_cast<std::size_t>(max_chunk_id) + 1, -1);
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        dense_of_chunk[static_cast<std::size_t>(chunks[c].id)] = static_cast<int>(c);
    }
    const ChunkMap& map = meta.map;
    const auto chunk_of = [&map, &dense_of_chunk](double x, double y) {
        const int id = map.chunk_of(x, y);
        if (id <= 0 || static_cast<std::size_t>(id) >= dense_of_chunk.size()) return -1;
        return dense_of_chunk[static_cast<std::size_t>(id)];  // -1: a bin of another piece
    };

    // The fingerprint of the inputs and the options.
    Hasher64 hasher;
    hasher.update_string("baysor-chunk-stitch");
    hasher.update(&kStitchVersion, sizeof(kStitchVersion));
    {
        const std::int32_t c32 = component;
        hasher.update(&c32, sizeof(c32));
        hasher.update_string(map.to_json());
        const double min_jaccard = options.rules.min_jaccard;
        hasher.update(&min_jaccard, sizeof(min_jaccard));
    }
    for (const auto& info : result.chunks) {
        hasher.update(&info.chunk_id, sizeof(info.chunk_id));
        hasher.update(&info.rows, sizeof(info.rows));
        hasher.update(&info.n_cells, sizeof(info.n_cells));
        hasher.update(&info.seg_fingerprint, sizeof(info.seg_fingerprint));
    }
    result.fingerprint = hasher.digest();

    // Resume: a complete, matching stitch of this piece.
    const nlohmann::json stitch_json = read_stitch_json(dir);
    if (options.resume) {
        const std::string key = std::to_string(component);
        if (stitch_json["pieces"].contains(key)) {
            const auto& record = stitch_json["pieces"][key];
            if (record.value("fingerprint", std::uint64_t{0}) == result.fingerprint) {
                bool complete = true;
                std::string why;
                for (const auto& info : result.chunks) {
                    std::vector<std::int32_t> values;
                    if (!read_label_file(chunk_fin_path(dir, info.chunk_id), info.rows,
                                         result.fingerprint, &values, &why)) {
                        complete = false;
                        break;
                    }
                    if (!read_label_file(chunk_map_path(dir, info.chunk_id), info.n_cells,
                                         result.fingerprint, &values, &why)) {
                        complete = false;
                        break;
                    }
                }
                if (complete) {
                    ChunkStitchResult kept = result_from_json(component, record);
                    kept.skipped = true;
                    kept.seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0).count();
                    if (options.verbose) {
                        spdlog::info("Chunks of piece {}: stitched by an earlier run ({} cells), "
                                     "kept.", component, kept.n_cells);
                    }
                    return kept;
                }
                if (options.verbose) {
                    spdlog::warn("Chunks of piece {}: the stitch record matches but its files are "
                                 "incomplete ({}); stitching again.", component, why);
                }
            } else if (options.verbose) {
                spdlog::info("Chunks of piece {}: the chunk results changed; stitching again.",
                             component);
            }
        }
    }

    // Pass A: the matching statistics over the molecules the runs share.
    const auto t_read = std::chrono::steady_clock::now();
    StitchLabeling labeling;
    {
        MoleculeGroup group;
        StitchMolecule m;
        m.members.reserve(kMaxMembers);
        const auto t_match = std::chrono::steady_clock::now();
        labeling = stitch_labeling(
            versions, static_cast<int>(chunks.size()),
            [&](const std::function<void(const StitchMolecule&)>& fn) {
                ChunkRowMerger merger(dir, chunk_ids);
                while (merger.next(&group)) {
                    m.key = group.key;
                    m.owner = group.owner;
                    m.n = group.n;
                    m.members.assign(group.members.begin(),
                                     group.members.begin() + group.n);
                    fn(m);
                }
            },
            chunk_of, options.rules);
        result.molecules = labeling.diag.molecules;
        result.match_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_match).count();
    }
    result.n_cells = labeling.n_cells;
    result.diag = labeling.diag;
    if (options.verbose && labeling.diag.empty_cells > 0) {
        spdlog::info("Chunks of piece {}: {} kept cell(s) hold no molecule of their chunk after the "
                     "stitch and get no number.", component, labeling.diag.empty_cells);
    }
    result.read_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_read).count() -
        result.match_seconds;

    // Pass B: the final label of every row, written per chunk. The labels of
    // the rows are those of their molecule (the same in every chunk's row).
    const auto t_write = std::chrono::steady_clock::now();
    {
        std::vector<std::unique_ptr<LabelWriter>> fin_writers(chunks.size());
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            fin_writers[c] = std::make_unique<LabelWriter>(chunk_fin_path(dir, chunks[c].id),
                                                           result.fingerprint);
        }
        ChunkRowMerger merger(dir, chunk_ids);
        MoleculeGroup group;
        StitchMolecule molecule;
        std::int64_t n_noise = 0, n_translated = 0, n_orphaned = 0, n_rescued = 0;
        std::int64_t n_far = 0;
        while (merger.next(&group)) {
            molecule.key = group.key;
            molecule.owner = group.owner;
            molecule.n = group.n;
            molecule.members.assign(group.members.begin(), group.members.begin() + group.n);
            const std::int32_t label = stitch_molecule_label(labeling, molecule);
            int owner_cell = 0;
            for (const auto& member : molecule.members) {
                if (member.first == molecule.owner) { owner_cell = member.second; break; }
            }
            if (owner_cell > 0) {
                const std::int64_t owner_version =
                    labeling.version_offsets[static_cast<std::size_t>(molecule.owner)] +
                    (owner_cell - 1);
                if (labeling.version_final[static_cast<std::size_t>(owner_version)] == 0) {
                    ++n_orphaned;
                    if (label != 0) ++n_rescued;
                } else if (label != labeling.version_global[static_cast<std::size_t>(owner_version)]) {
                    ++n_translated;
                }
            }
            if (label == 0) ++n_noise;
            if (label > 0) {
                const int keeper = labeling.global_chunk[static_cast<std::size_t>(label - 1)];
                bool present = false;
                for (int i = 0; i < group.n; ++i) {
                    if (group.members[static_cast<std::size_t>(i)].first == keeper) {
                        present = true;
                        break;
                    }
                }
                if (!present) ++n_far;
            }
            for (int i = 0; i < group.n; ++i) {
                fin_writers[static_cast<std::size_t>(group.members[static_cast<std::size_t>(i)].first)]
                    ->append(label);
            }
        }
        // Every row of a chunk is in exactly one group: the writers must have
        // the chunk's row count.
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            fin_writers[c]->finish(chunk_rows[c]);
            std::vector<std::int32_t> map_values(
                static_cast<std::size_t>(result.chunks[c].n_cells), 0);
            for (int ci = 0; ci < result.chunks[c].n_cells; ++ci) {
                map_values[static_cast<std::size_t>(ci)] =
                    labeling.version_global[static_cast<std::size_t>(
                        labeling.version_offsets[c] + ci)];
            }
            write_label_file(chunk_map_path(dir, chunks[c].id), result.chunks[c].n_cells,
                             result.fingerprint, map_values);
        }
        result.diag.noise_molecules = n_noise;
        result.diag.translated_molecules = n_translated;
        result.diag.orphaned_molecules = n_orphaned;
        result.diag.rescued_molecules = n_rescued;
        result.diag.far_molecules = n_far;
    }
    result.write_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_write).count();
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // stitch.json: this piece's record (the others are kept).
    nlohmann::json j = stitch_json;
    j["pieces"][std::to_string(component)] = stitch_record_json(result);
    write_text_file_atomically(chunk_stitch_json_path(dir), j.dump(2) + "\n");
    return result;
}

int stitched_cell_count(const std::string& dir, int component) {
    const nlohmann::json j = read_stitch_json(dir);
    const std::string key = std::to_string(component);
    if (!j["pieces"].contains(key)) return 0;
    return j["pieces"][key].value("n_cells", 0);
}

std::uint64_t stitched_fingerprint(const std::string& dir, int component) {
    const nlohmann::json j = read_stitch_json(dir);
    const std::string key = std::to_string(component);
    if (!j["pieces"].contains(key)) return 0;
    return j["pieces"][key].value("fingerprint", std::uint64_t{0});
}

StitchDiagnostics stitched_diagnostics(const std::string& dir, int component) {
    const nlohmann::json j = read_stitch_json(dir);
    const std::string key = std::to_string(component);
    if (!j["pieces"].contains(key)) return {};
    return result_from_json(component, j["pieces"][key]).diag;
}

void remove_chunk_stitch(const std::string& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("chunk-", 0) != 0) continue;
        const std::string ext = entry.path().extension().string();
        if (ext == ".fin" || ext == ".map") fs::remove(entry.path(), ec);
    }
    fs::remove(chunk_stitch_json_path(dir), ec);
}

}  // namespace baysor
