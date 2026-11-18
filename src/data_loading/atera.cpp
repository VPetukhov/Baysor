#include "baysor/data_loading/atera.h"

#include <blosc.h>
#include <nlohmann/json.hpp>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace baysor {
namespace {
using Json = nlohmann::json;
using Bytes = std::vector<unsigned char>;
constexpr std::uint64_t kMaxChunk = 256ULL * 1024 * 1024;
constexpr std::uint64_t kMaxJson = 64ULL * 1024 * 1024;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("Atera: " + message);
}

std::uint64_t le(const unsigned char* p, unsigned n) {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < n; ++i) v |= std::uint64_t(p[i]) << (8 * i);
    return v;
}

// Only the central-directory index is retained. Each entry is read by a
// 64-bit seek, not by extracting/mapping the archive or a whole spatial tile.
// No ZIP library dependency: the Atera ZIP contract is STORED, single disk.
class ZipStore {
    struct Entry { std::uint64_t offset, size; std::uint32_t crc; };
    std::ifstream file_;
    std::uint64_t size_ = 0;
    std::unordered_map<std::string, Entry> entries_;

    Bytes read_at(std::uint64_t offset, std::uint64_t n) {
        if (offset > size_ || n > size_ - offset || n > kMaxChunk)
            fail("truncated ZIP or oversized entry at byte " + std::to_string(offset));
        Bytes b(static_cast<std::size_t>(n));
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(offset));
        if (n && !file_.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(n)))
            fail("cannot read ZIP at byte " + std::to_string(offset));
        return b;
    }
public:
    explicit ZipStore(const std::string& path) : file_(path, std::ios::binary) {
        if (!file_) fail("cannot open '" + path + "'");
        file_.seekg(0, std::ios::end);
        const auto end = file_.tellg();
        if (end < 22) fail("not a ZIP archive: '" + path + "'");
        size_ = static_cast<std::uint64_t>(end);
        const auto tail_start = size_ - std::min<std::uint64_t>(size_, 65557);
        auto tail = read_at(tail_start, size_ - tail_start);
        std::size_t e = tail.size() - 22;
        for (;;) {
            if (le(tail.data() + e, 4) == 0x06054b50 &&
                e + 22 + le(tail.data() + e + 20, 2) == tail.size()) break;
            if (e == 0) fail("ZIP end-of-central-directory not found");
            --e;
        }
        const auto* p = tail.data() + e;
        if (le(p + 4, 2) || le(p + 6, 2)) fail("multi-disk ZIP is unsupported");
        std::uint64_t count = le(p + 10, 2), cd_size = le(p + 12, 4), cd = le(p + 16, 4);
        if (count == 0xffff || cd_size == 0xffffffff || cd == 0xffffffff) {
            if (tail_start + e < 20) fail("missing ZIP64 locator");
            auto locator = read_at(tail_start + e - 20, 20);
            if (le(locator.data(), 4) != 0x07064b50 || le(locator.data() + 4, 4) ||
                le(locator.data() + 16, 4) != 1) fail("invalid ZIP64 locator");
            auto z = read_at(le(locator.data() + 8, 8), 56);
            if (le(z.data(), 4) != 0x06064b50 || le(z.data() + 4, 8) < 44 ||
                le(z.data() + 16, 4) || le(z.data() + 20, 4) ||
                le(z.data() + 24, 8) != le(z.data() + 32, 8)) fail("invalid ZIP64 directory");
            count = le(z.data() + 32, 8);
            cd_size = le(z.data() + 40, 8);
            cd = le(z.data() + 48, 8);
        } else if (le(p + 8, 2) != count) fail("inconsistent ZIP entry count");
        if (cd > size_ || cd_size > size_ - cd || count > cd_size / 46)
            fail("invalid ZIP central-directory bounds");
        const auto cd_end = cd + cd_size;
        for (std::uint64_t i = 0; i < count; ++i) {
            if (cd > cd_end || cd_end - cd < 46) fail("truncated ZIP directory");
            auto h = read_at(cd, 46);
            if (le(h.data(), 4) != 0x02014b50) fail("invalid ZIP central-directory entry");
            if (le(h.data() + 8, 2) & 1) fail("encrypted ZIP entries are unsupported");
            if (le(h.data() + 10, 2) != 0) fail("ZIP entries must be STORED (no ZIP compression)");
            if (le(h.data() + 34, 2)) fail("multi-disk ZIP is unsupported");
            const auto name_n = le(h.data() + 28, 2), extra_n = le(h.data() + 30, 2);
            const auto next = cd + 46 + name_n + extra_n + le(h.data() + 32, 2);
            if (next > cd_end) fail("truncated ZIP directory name/extra field");
            auto name = read_at(cd + 46, name_n);
            std::string key(name.begin(), name.end());
            auto extra = read_at(cd + 46 + name_n, extra_n);
            std::uint64_t uncompressed = le(h.data() + 24, 4), compressed = le(h.data() + 20, 4);
            std::uint64_t offset = le(h.data() + 42, 4);
            const bool need_zip64 = uncompressed == 0xffffffff || compressed == 0xffffffff || offset == 0xffffffff;
            bool got_zip64 = false;
            for (std::size_t pos = 0; pos + 4 <= extra.size();) {
                const auto tag = le(extra.data() + pos, 2), n = le(extra.data() + pos + 2, 2);
                pos += 4;
                if (n > extra.size() - pos) fail("truncated ZIP extra field");
                if (tag == 1) {
                    std::size_t q = pos;
                    auto take64 = [&]() {
                        if (q + 8 > pos + n) fail("truncated ZIP64 extra field");
                        auto v = le(extra.data() + q, 8); q += 8; return v;
                    };
                    if (uncompressed == 0xffffffff) uncompressed = take64();
                    if (compressed == 0xffffffff) compressed = take64();
                    if (offset == 0xffffffff) offset = take64();
                    got_zip64 = true;
                }
                pos += n;
            }
            if (need_zip64 && !got_zip64) fail("missing ZIP64 entry sizes/offset");
            if (uncompressed != compressed || offset > size_ || compressed > size_ - offset)
                fail("invalid STORED ZIP entry '" + key + "'");
            // Zarr ZipStore metadata updates append a duplicate entry. Match
            // Python zipfile (and the oracle): the last directory entry wins.
            entries_.insert_or_assign(key, Entry{offset, compressed, static_cast<std::uint32_t>(le(h.data() + 16, 4))});
            cd = next;
        }
    }
    bool has(const std::string& key) const { return entries_.count(key) != 0; }
    Bytes read(const std::string& key, std::uint64_t limit = kMaxChunk) {
        const auto it = entries_.find(key);
        if (it == entries_.end()) fail("missing ZIP entry '" + key + "'");
        const auto& e = it->second;
        if (e.size > limit) fail("entry exceeds size limit: '" + key + "'");
        auto h = read_at(e.offset, 30);
        if (le(h.data(), 4) != 0x04034b50 || le(h.data() + 8, 2) || (le(h.data() + 6, 2) & 1))
            fail("invalid STORED ZIP local header: '" + key + "'");
        auto name = read_at(e.offset + 30, le(h.data() + 26, 2));
        if (std::string(name.begin(), name.end()) != key) fail("ZIP local/central name mismatch: '" + key + "'");
        auto b = read_at(e.offset + 30 + name.size() + le(h.data() + 28, 2), e.size);
        if (crc32(0, b.data(), static_cast<uInt>(b.size())) != e.crc) fail("ZIP CRC mismatch: '" + key + "'");
        return b;
    }
    Json json(const std::string& key) {
        auto b = read(key, kMaxJson);
        try { return Json::parse(b.begin(), b.end()); }
        catch (const std::exception& e) { fail("invalid JSON in '" + key + "': " + e.what()); }
    }
};

// Arrays are deliberately schema-specific. Reject unfamiliar encodings rather
// than silently produce incorrect coordinates/identities. A cache per column
// chunk avoids repeated decoding for F-order arrays and split column chunks.
class Array {
    ZipStore& zip_;
    std::string path_;
    std::uint64_t rows_, cols_, cr_, cc_, item_;
    bool fortran_, compressed_;
    bool delta_ = false, encoded_signed_ = false;
    unsigned encoded_item_ = 0;
    Bytes fill_;
    struct Cache { std::uint64_t row = UINT64_MAX; Bytes bytes; };
    std::vector<Cache> cache_;
public:
    Array(ZipStore& zip, std::string path, const std::string& dtype,
          std::uint64_t cols, std::uint64_t rows = UINT64_MAX)
        : zip_(zip), path_(std::move(path)) {
        const auto j = zip.json(path_ + "/.zarray");
        if (j.value("zarr_format", 0) != 2 || j.value("dtype", "") != dtype ||
            j.value("dimension_separator", ".") != ".")
            fail(path_ + ": expected zarr v2 " + dtype + ", separator '.'");
        const auto shape = j.at("shape").get<std::vector<std::int64_t>>();
        const auto chunks = j.at("chunks").get<std::vector<std::int64_t>>();
        if (shape.size() != 2 || chunks.size() != 2 || shape[0] < 0 || shape[1] != static_cast<std::int64_t>(cols) ||
            chunks[0] <= 0 || chunks[1] <= 0 || (rows != UINT64_MAX && std::uint64_t(shape[0]) != rows))
            fail(path_ + ": incompatible shape/chunks");
        rows_ = shape[0]; cols_ = cols; cr_ = chunks[0]; cc_ = chunks[1];
        item_ = static_cast<unsigned>(dtype.back() - '0');
        encoded_item_ = item_;
        const auto filters = j.at("filters");
        if (!filters.is_null() && !(filters.is_array() && filters.empty())) {
            if (!filters.is_array() || filters.size() != 1 || !filters[0].is_object() ||
                filters[0].value("id", "") != "delta")
                fail(path_ + ": unsupported filters (expected null or a single integer Delta filter)");
            const auto& filter = filters[0];
            const std::set<std::string> integers = {"|i1", "|u1", "<i2", "<u2", "<i4", "<u4", "<i8", "<u8"};
            const auto astype = filter.contains("astype") && !filter["astype"].is_null()
                ? filter["astype"].get<std::string>() : dtype;
            if (!integers.count(dtype) || filter.value("dtype", "") != dtype || !integers.count(astype))
                fail(path_ + ": unsupported Delta dtype/astype (expected matching integer dtype and little-endian integer astype)");
            delta_ = true;
            encoded_item_ = static_cast<unsigned>(astype.back() - '0');
            encoded_signed_ = astype[1] == 'i';
        }
        const auto max_item = std::max<std::uint64_t>(item_, encoded_item_);
        if (cr_ > kMaxChunk / max_item || cc_ > kMaxChunk / max_item / cr_)
            fail(path_ + ": encoded/decoded chunk exceeds 256 MiB safety limit");
        const auto order = j.value("order", "");
        if (order != "F" && order != "C") fail(path_ + ": unsupported array order");
        fortran_ = order == "F";
        const auto compressor = j.at("compressor");
        compressed_ = !compressor.is_null();
        if (compressed_) {
            const std::set<std::string> codecs = {"zstd", "lz4", "lz4hc", "zlib", "blosclz"};
            if (compressor.value("id", "") != "blosc" || !codecs.count(compressor.value("cname", "")) ||
                compressor.value("shuffle", -1) < 0 || compressor.value("shuffle", -1) > 2)
                fail(path_ + ": unsupported compressor (expected blosc zstd/lz4/lz4hc/zlib/blosclz, shuffle 0/1/2, or null)");
        }
        // Missing chunks with a null fill value have undefined contents in
        // zarr v2: fail rather than silently fabricate transcripts or IDs.
        const auto fill = j.at("fill_value");
        if (!fill.is_null()) {
            if (!fill.is_number() && !fill.is_boolean()) fail(path_ + ": unsupported fill_value");
            const double v = fill.is_boolean() ? double(fill.get<bool>()) : fill.get<double>();
            fill_.resize(item_);
            std::uint64_t bits = 0;
            if (dtype == "<f4") {
                float f = static_cast<float>(v); std::uint32_t u; std::memcpy(&u, &f, 4); bits = u;
            } else if (dtype == "<f2") {
                if (v != 0) fail(path_ + ": only zero/null float16 fill supported");
            } else {
                if (v < 0 || !std::isfinite(v) || v >= std::ldexp(1.0, item_ * 8) || std::floor(v) != v)
                    fail(path_ + ": invalid integer fill_value");
                bits = fill.is_boolean() ? std::uint64_t(fill.get<bool>()) : fill.get<std::uint64_t>();
            }
            for (unsigned i = 0; i < item_; ++i) fill_[i] = (bits >> (8 * i)) & 255;
        }
        cache_.resize((cols_ + cc_ - 1) / cc_);
    }
    std::uint64_t rows() const { return rows_; }
    std::uint64_t bits(std::uint64_t r, std::uint64_t c = 0) {
        if (r >= rows_ || c >= cols_) fail(path_ + ": array index out of bounds");
        auto& cache = cache_[c / cc_];
        if (cache.row != r / cr_) {
            const auto key = path_ + "/" + std::to_string(r / cr_) + "." + std::to_string(c / cc_);
            const auto n = cr_ * cc_ * item_;
            const auto encoded_n = cr_ * cc_ * encoded_item_;
            if (!zip_.has(key)) {
                if (fill_.empty()) fail("missing chunk with undefined fill_value: '" + key + "'");
                cache.bytes.resize(n);
                for (std::uint64_t i = 0; i < n; i += item_)
                    std::copy(fill_.begin(), fill_.end(), cache.bytes.begin() + i);
            } else {
                auto b = zip_.read(key);
                if (!compressed_) {
                    if (b.size() != encoded_n) fail(key + ": wrong uncompressed chunk length");
                    cache.bytes = std::move(b);
                } else {
                    std::size_t actual = 0;
                    if (blosc_cbuffer_validate(b.data(), b.size(), &actual) != 0 || actual != encoded_n)
                        fail(key + ": corrupt blosc header or wrong decoded chunk length");
                    cache.bytes.resize(encoded_n);
                    if (blosc_decompress_ctx(b.data(), cache.bytes.data(), encoded_n, 1) != static_cast<int>(encoded_n))
                        fail(key + ": blosc decompression failed (is the codec enabled in c-blosc?)");
                }
                if (delta_) {
                    // numcodecs Delta flattens each chunk in storage order,
                    // with its first element absolute. Decode astype with
                    // sign extension, then cumsum modulo the logical dtype.
                    // Unsigned arithmetic avoids signed-overflow UB even for
                    // decreasing uint64 IDs and crossings of bit 63/64.
                    Bytes decoded;
                    if (encoded_item_ != item_) decoded.resize(n);
                    auto* dst = encoded_item_ == item_ ? cache.bytes.data() : decoded.data();
                    const auto mask = UINT64_MAX >> (64 - 8 * item_);
                    std::uint64_t sum = 0;
                    for (std::uint64_t i = 0; i < cr_ * cc_; ++i) {
                        auto value = le(cache.bytes.data() + i * encoded_item_, encoded_item_);
                        if (encoded_signed_ && encoded_item_ < 8 &&
                            (value & (std::uint64_t(1) << (8 * encoded_item_ - 1))))
                            value |= UINT64_MAX << (8 * encoded_item_);
                        sum = (sum + value) & mask;
                        for (unsigned b = 0; b < item_; ++b) dst[i * item_ + b] = (sum >> (8 * b)) & 255;
                    }
                    if (encoded_item_ != item_) cache.bytes = std::move(decoded);
                }
            }
            cache.row = r / cr_;
        }
        const auto index = fortran_ ? r % cr_ + (c % cc_) * cr_ : (r % cr_) * cc_ + c % cc_;
        return le(cache.bytes.data() + index * item_, item_);
    }
    double f32(std::uint64_t r, std::uint64_t c) {
        const auto u = static_cast<std::uint32_t>(bits(r, c));
        float f; std::memcpy(&f, &u, 4); return f;
    }
    double f16(std::uint64_t r) {
        const auto u = bits(r);
        const unsigned e = (u >> 10) & 31, m = u & 1023;
        const double v = e == 31 ? (m ? std::numeric_limits<double>::quiet_NaN() :
            std::numeric_limits<double>::infinity()) :
            (e == 0 ? std::ldexp(double(m), -24) : std::ldexp(double(1024 + m), int(e) - 25));
        return u & 0x8000 ? -v : v;
    }
};
} // namespace

struct AteraReader::Impl {
    ZipStore zip;
    std::vector<std::string> genes, keys;
    std::vector<bool> is_gene;
    std::vector<std::uint64_t> sizes;
    std::uint64_t total = 0;
    bool stored = true;
    explicit Impl(const std::string& path) : zip(path) {
        const auto root = zip.json(".zattrs");
        if (zip.json(".zgroup").value("zarr_format", 0) != 2 || root.value("major_version", 0) != 6 ||
            root.value("spatial_units", "") != "micron" ||
            root.value("coordinate_space", "") != "refined-final_global_micron")
            fail("expected zarr v2, transcript major_version 6, spatial_units micron, coordinate_space refined-final_global_micron");
        auto names = root.at("gene_names");
        if (names.is_string()) names = Json::parse(names.get<std::string>());
        genes = names.get<std::vector<std::string>>();
        if (genes.empty() || genes.size() != root.at("number_genes").get<std::size_t>() ||
            genes.size() > std::size_t(std::numeric_limits<int>::max())) fail("gene_names/number_genes mismatch");
        std::set<std::string> unique;
        for (std::size_t g = 0; g < genes.size(); ++g) {
            if (genes[g].empty() || !unique.insert(genes[g]).second || root.at("gene_index_map").at(genes[g]) != g)
                fail("inconsistent gene_names/gene_index_map (or duplicate/empty feature names)");
        }
        // Converter uses the matrix's var/feature_name. Check its alphabet
        // size when present, without loading the cell matrix or wide var table.
        const auto matrix = std::filesystem::path(path).parent_path() / "cell_feature_matrix.zarr.zip";
        if (std::filesystem::exists(matrix)) {
            ZipStore mz(matrix.string());
            if (mz.json("var/feature_name/.zarray").at("shape") != Json::array({genes.size()}))
                fail("cell_feature_matrix var/feature_name count differs from transcript gene_names");
        }
        const auto columns = zip.json("gene_category/.zattrs").at("column_names").get<std::vector<std::string>>();
        const auto ig = std::find(columns.begin(), columns.end(), "is_gene");
        if (ig == columns.end() || columns.size() != 9) fail("gene_category: expected nine columns including is_gene");
        Array category(zip, "gene_category", "|b1", columns.size(), genes.size());
        for (std::size_t g = 0; g < genes.size(); ++g) {
            const auto v = category.bits(g, ig - columns.begin());
            if (v > 1) fail("gene_category: invalid boolean");
            is_gene.push_back(v != 0);
        }
        const auto grid = zip.json("grid/.zattrs");
        keys = grid.at("grid_keys").get<std::vector<std::string>>();
        const auto counts = grid.at("grid_number_objects").get<std::vector<std::uint64_t>>();
        if (keys.size() != counts.size()) fail("grid_keys/grid_number_objects length mismatch");
        unique.clear();
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const auto& k = keys[i];
            if (k.empty() || k.find('/') != std::string::npos || !unique.insert(k).second)
                fail("invalid or duplicate grid key '" + k + "'");
            const auto prefix = "grid/" + k + "/";
            Array location(zip, prefix + "location", "<f4", 3);
            if (location.rows() != counts[i]) fail(prefix + "location/grid_number_objects count mismatch");
            sizes.push_back(location.rows());
            if (UINT64_MAX - total < sizes.back()) fail("transcript row count overflows uint64");
            total += sizes.back();
            stored = stored && zip.has(prefix + "id/.zarray");
        }
        if (total > std::uint64_t(INT64_MAX)) fail("transcript row count exceeds int64 scan limit");
    }
};

bool is_atera_transcripts(const std::string& path) {
    // A preset may resolve a nonstandard filename from experiment.spatial.
    // The ZIP suffix is unambiguous among supported Baysor input formats.
    return std::filesystem::path(path).extension() == ".zip";
}
AteraReader::AteraReader(const std::string& path) {
    try { impl_ = std::make_unique<Impl>(path); }
    catch (const std::exception& e) { fail(path + ": " + e.what()); }
}
AteraReader::~AteraReader() = default;
const std::vector<std::string>& AteraReader::genes() const { return impl_->genes; }
const std::vector<bool>& AteraReader::is_gene() const { return impl_->is_gene; }
std::uint64_t AteraReader::n_rows() const { return impl_->total; }
bool AteraReader::stored_ids() const { return impl_->stored; }
void AteraReader::scan(const std::function<void(const AteraRow&)>& callback, bool with_prior) {
    auto& s = *impl_;
    std::uint64_t offset = 0;
    for (std::size_t t = 0; t < s.keys.size(); ++t) {
        const auto p = "grid/" + s.keys[t] + "/";
        const auto n = s.sizes[t];
        Array location(s.zip, p + "location", "<f4", 3, n);
        Array quality(s.zip, p + "quality_score", "<f2", 1, n);
        Array genes(s.zip, p + "gene_offset", "<u4", 2, s.genes.size());
        // Validate even empty tiles; partial stored IDs are ignored wholesale.
        std::unique_ptr<Array> ids, cell, nucleus;
        if (s.stored) ids = std::make_unique<Array>(s.zip, p + "id", "<u8", 1, n);
        if (with_prior) {
            cell = std::make_unique<Array>(s.zip, p + "cell_id", "<u4", 2, n);
            nucleus = std::make_unique<Array>(s.zip, p + "overlaps_nucleus", "|u1", 1, n);
        }
        std::vector<std::uint64_t> ends(s.genes.size());
        std::uint64_t previous = 0;
        for (std::size_t g = 0; g < ends.size(); ++g) {
            const auto start = genes.bits(g, 0), end = genes.bits(g, 1);
            if (start != previous || end < start || end > n) fail(p + "gene_offset: non-contiguous or out-of-range gene ranges");
            ends[g] = end; previous = end;
        }
        if (previous != n) fail(p + "gene_offset does not cover every transcript");
        std::size_t g = 0;
        for (std::uint64_t r = 0; r < n; ++r) {
            while (g < ends.size() && ends[g] <= r) ++g;
            AteraRow row{location.f32(r, 0), location.f32(r, 1), location.f32(r, 2), quality.f16(r),
                         ids ? ids->bits(r) : offset + r, UINT64_MAX, g, false};
            if (with_prior) {
                row.cell_id = cell->bits(r, 0) | (cell->bits(r, 1) << 32);
                row.overlaps_nucleus = nucleus->bits(r) != 0;
            }
            callback(row);
        }
        offset += n;
    }
}
} // namespace baysor
