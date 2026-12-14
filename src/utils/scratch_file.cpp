#include "baysor/utils/scratch_file.h"

#include "baysor/utils/checkpoint_io.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace baysor {

namespace fs = std::filesystem;

namespace {

const ScratchKindInfo kKinds[] = {
    // suffix, prefix, magic, stage, numbered, in_final, what
    {".mol", "chunk-", "BAYSORCHUNK", kScratchStore, true, false, "chunk store file"},
    {"", "chunks.json", nullptr, kScratchStore, false, false, "chunk store metadata"},
    {"", "chunks.fingerprint", nullptr, kScratchStore, false, false, "chunk store fingerprint"},
    {".nbr", "chunk-", "BAYSORNBR", kScratchFits, true, false, "phase-1 neighbour file"},
    {".nzg", "chunk-", "BAYSORNZGRF", kScratchFits, true, false, "noise graph cache"},
    {".mrf", "chunk-", "BAYSORMRF", kScratchFits, true, false, "MRF input file"},
    {".mgraph", "chunk-", "BAYSORMGRAPH", kScratchFits, true, false, "second adjacency file"},
    {".mrfg", "chunk-", "BAYSORMRFGRF", kScratchFits, true, false, "MRF fit graph cache"},
    {".conf", "chunk-", "BAYSORCONF", kScratchFits, true, false, "chunk confidence file"},
    {".mrfprobs", "chunk-", "BAYSORMRFP", kScratchFits, true, false, "MRF probabilities file"},
    {".labels", "chunk-", "BAYSORLABL", kScratchFits, true, false, "MRF labels file"},
    {".centre-keys", "chunk-", "BAYSORCTKY", kScratchFits, true, false, "centre-key file"},
    {".seg", "chunk-", "BAYSORSEG", kScratchSeg, true, false, "chunk segmentation result"},
    {".ncvavg", "chunk-", "BAYSORAVG", kScratchSeg, true, false, "chunk NCV average file"},
    {".bin", "centres-", "BYCENTR1", kScratchFits, true, false, "piece centres file"},
    {".json", "global-params-", nullptr, kScratchFits, true, false, "piece parameters file"},
    {".ncv.bin", "global-params-", "BNCVMOD\0", kScratchFits, true, false, "piece NCV model"},
    {".profiles.bin", "global-params-", "BGPTRAJ\0", kScratchFits, true, false, "profile trajectory"},
    {"", "fits.json", nullptr, kScratchFits, false, false, "chunk fits summary"},
    {".fin", "chunk-", "BAYSORLABEL", kScratchStitch, true, false, "stitch label file"},
    {".map", "chunk-", "BAYSORMAP", kScratchStitch, true, false, "stitch cell map"},
    {"", "stitch.json", nullptr, kScratchStitch, false, false, "stitch records"},
    {".report", "chunk-", "BAYSORREP", kScratchReport, true, false, "chunk report summary"},
    {".conv", "chunk-", "BAYSORCONV", kScratchReport, true, false, "chunk convergence trace"},
    {".ncs", "chunk-", "BAYSORNCS", kScratchReport, true, false, "chunk NCV gene sums"},
    {".outline", "final-", "BAYSOROUTC", kScratchReport, true, true, "chunk outline sidecar"},
    {".cells", "final-", "BAYSORFCELLS", kScratchFinal, true, true, "chunk cell fragment"},
    {".json", "final-", nullptr, kScratchFinal, true, true, "chunk finalisation marker"},
    {".polygons2d.json", "final-", nullptr, kScratchFinal, true, true, "2D polygon fragment"},
    {".polygons3d.json", "final-", nullptr, kScratchFinal, true, true, "3D polygon fragment"},
    {".polygons2d.parquet", "final-", nullptr, kScratchFinal, true, true, "2D polygon fragment"},
    {".polygons3d.parquet", "final-", nullptr, kScratchFinal, true, true, "3D polygon fragment"},
    {".json", "piece-", nullptr, kScratchFinal, true, true, "piece finalisation marker"},
};
static_assert(sizeof(kKinds) / sizeof(kKinds[0]) == static_cast<std::size_t>(ScratchKind::Count),
              "the scratch kind table and ScratchKind disagree");

bool is_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(),
                                     [](unsigned char c) { return c >= '0' && c <= '9'; });
}

std::string strip_tmp(const std::string& name) {
    return name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0
        ? name.substr(0, name.size() - 4) : name;
}

bool matches_kind(const ScratchKindInfo& info, const std::string& name, int piece) {
    const std::string base = strip_tmp(name);
    if (!info.numbered) return base == info.prefix;
    const std::string prefix = info.prefix;
    if (base.rfind(prefix, 0) != 0) return false;
    const std::string suffix = info.suffix;
    if (base.size() < prefix.size() + suffix.size()) return false;
    if (base.compare(base.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
    const std::string digits =
        base.substr(prefix.size(), base.size() - prefix.size() - suffix.size());
    if (!is_digits(digits)) return false;
    if (piece > 0 && (prefix == "centres-" || prefix == "global-params-" ||
                      (info.in_final_dir && prefix == "piece-"))) {
        return std::stoi(digits) == piece;
    }
    return true;
}

void remove_matching(const std::string& dir, const std::vector<ScratchKind>& kinds, int piece) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        for (ScratchKind kind : kinds) {
            const ScratchKindInfo& info = scratch_kind_info(kind);
            if (info.in_final_dir) continue;
            if (matches_kind(info, name, piece)) {
                fs::remove(entry.path(), ec);
                break;
            }
        }
    }
}

} // namespace

const ScratchKindInfo& scratch_kind_info(ScratchKind kind) {
    return kKinds[static_cast<std::size_t>(kind)];
}

const char* scratch_kind_name(ScratchKind kind) {
    return scratch_kind_info(kind).what;
}

std::string scratch_file_name(ScratchKind kind, int id) {
    const ScratchKindInfo& info = scratch_kind_info(kind);
    if (!info.numbered) return info.prefix;
    return std::string(info.prefix) + std::to_string(id) + info.suffix;
}

std::string scratch_path(const std::string& dir, ScratchKind kind, int id) {
    const ScratchKindInfo& info = scratch_kind_info(kind);
    fs::path base = fs::path(dir);
    if (info.in_final_dir) base /= "final";
    return (base / scratch_file_name(kind, id)).string();
}

void remove_scratch_files(const std::string& dir, unsigned stage_mask, int piece) {
    std::vector<ScratchKind> kinds;
    for (std::size_t i = 0; i < static_cast<std::size_t>(ScratchKind::Count); ++i) {
        const ScratchKind kind = static_cast<ScratchKind>(i);
        if (stage_mask & scratch_kind_info(kind).stage) kinds.push_back(kind);
    }
    remove_matching(dir, kinds, piece);

    const fs::path final_dir = fs::path(dir) / "final";
    std::error_code ec;
    if (fs::is_directory(final_dir, ec)) {
        bool any_final = false;
        for (ScratchKind kind : kinds) {
            if (scratch_kind_info(kind).in_final_dir) { any_final = true; break; }
        }
        if (any_final) {
            if (stage_mask == kScratchAll || (stage_mask & kScratchFinal)) {
                // The whole finalisation directory: markers, cells, polygons and
                // outline sidecars; a report-only clean keeps the outline.
                if (stage_mask & kScratchFinal) fs::remove_all(final_dir, ec);
            }
            if (fs::is_directory(final_dir, ec)) remove_matching(final_dir.string(), kinds, piece);
            if (fs::is_directory(final_dir, ec) && fs::is_empty(final_dir, ec)) {
                fs::remove(final_dir, ec);
            }
        }
    }
}

namespace {

void fill_magic(char magic[12], const char* text) {
    std::memset(magic, 0, 12);
    if (text == nullptr) return;
    const std::size_t n = std::min<std::size_t>(std::strlen(text), 12);
    std::memcpy(magic, text, n);
}

} // namespace

ScratchPrefix make_scratch_prefix(ScratchKind kind) {
    const ScratchKindInfo& info = scratch_kind_info(kind);
    if (info.magic == nullptr) {
        throw std::logic_error(std::string("scratch kind '") + info.what + "' is not binary");
    }
    ScratchPrefix prefix{};
    fill_magic(prefix.magic, info.magic);
    prefix.version = kScratchVersion;
    return prefix;
}

void write_scratch_prefix(std::ostream& out, ScratchKind kind) {
    const ScratchKindInfo& info = scratch_kind_info(kind);
    const ScratchPrefix prefix = make_scratch_prefix(kind);
    out.write(reinterpret_cast<const char*>(&prefix), sizeof(prefix));
    if (!out) throw std::runtime_error(std::string("cannot write the header of a ") + info.what);
}

void read_scratch_prefix(std::istream& in, ScratchKind kind, const std::string& path) {
    const ScratchKindInfo& info = scratch_kind_info(kind);
    ScratchPrefix prefix{};
    in.read(prefix.magic, sizeof(prefix.magic));
    if (!in) throw std::runtime_error(path + " is truncated");
    char want[12];
    fill_magic(want, info.magic);
    if (std::memcmp(prefix.magic, want, sizeof(want)) != 0) {
        throw std::runtime_error(path + " is not a " + info.what);
    }
    in.read(reinterpret_cast<char*>(&prefix.version), sizeof(prefix.version));
    if (!in) throw std::runtime_error(path + " is truncated");
    if (prefix.version != kScratchVersion) {
        throw std::runtime_error(path +
                                 " was written by another build; run without --resume");
    }
}

ScratchWriter::ScratchWriter(const std::string& path, std::size_t buffer_bytes)
    : path_(path), tmp_(path + ".tmp"), capacity_(buffer_bytes) {
    std::error_code ec;
    fs::remove(tmp_, ec);
    out_.open(tmp_, std::ios::binary | std::ios::trunc);
    if (!out_) throw std::runtime_error("cannot write '" + tmp_ + "'");
    if (capacity_ > 0) buffer_.reserve(capacity_);
}

ScratchWriter::~ScratchWriter() {
    if (committed_) return;
    out_.close();
    std::error_code ec;
    fs::remove(tmp_, ec);
}

void ScratchWriter::write(const void* data, std::size_t bytes) {
    if (bytes == 0) return;
    const char* p = static_cast<const char*>(data);
    if (capacity_ == 0) {
        out_.write(p, static_cast<std::streamsize>(bytes));
        if (!out_) fail();
    } else if (buffer_.size() + bytes <= capacity_) {
        buffer_.insert(buffer_.end(), p, p + bytes);
    } else {
        flush();
        if (bytes >= capacity_) {
            out_.write(p, static_cast<std::streamsize>(bytes));
            if (!out_) fail();
        } else {
            buffer_.insert(buffer_.end(), p, p + bytes);
        }
    }
    written_ += static_cast<std::int64_t>(bytes);
}

void ScratchWriter::flush() {
    if (buffer_.empty()) return;
    out_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
    buffer_.clear();
    if (!out_) fail();
}

void ScratchWriter::commit() {
    flush();
    if (expected_bytes_ >= 0 && written_ != expected_bytes_) {
        throw std::runtime_error("'" + path_ + "' took " + std::to_string(written_) +
                                 " bytes, expected " + std::to_string(expected_bytes_));
    }
    out_.flush();
    if (!out_) fail();
    out_.close();
    if (!out_) fail();
    std::error_code ec;
    fs::rename(tmp_, path_, ec);
    if (ec) {
        fs::remove(tmp_, ec);
        throw std::runtime_error("cannot rename '" + tmp_ + "' to '" + path_ + "': " +
                                 ec.message());
    }
    committed_ = true;
}

void ScratchWriter::fail() const {
    throw std::runtime_error("write failed for '" + tmp_ + "'");
}

ScratchReader::ScratchReader(const std::string& path) : path_(path), in_(path, std::ios::binary) {
    if (!in_) throw std::runtime_error("cannot open '" + path + "'");
}

void ScratchReader::read_header(ScratchKind kind, void* out, std::size_t bytes) {
    read_scratch_prefix(in_, kind, path_);
    read(out, bytes, scratch_kind_name(kind));
}

void ScratchReader::read(void* data, std::size_t bytes, const char* what) {
    if (bytes == 0) return;
    in_.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
    if (!in_ || in_.gcount() != static_cast<std::streamsize>(bytes)) {
        throw std::runtime_error(path_ + " is truncated (" + what + ")");
    }
}

void ScratchReader::expect_end(const char* what) {
    char extra = 0;
    in_.read(&extra, 1);
    if (in_.gcount() != 0) {
        throw std::runtime_error(path_ + " has trailing bytes after " + what);
    }
}

std::int64_t ScratchReader::bytes() const {
    std::error_code ec;
    const auto size = fs::file_size(path_, ec);
    return ec ? 0 : static_cast<std::int64_t>(size);
}

} // namespace baysor
