#include "baysor/data_loading/atera.h"
#include "baysor/utils/strings.h"

#include <blosc2.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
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

// Only the central-directory index is retained; entries are read with 64-bit
// seeks. The Atera contract is a single-disk STORED ZIP (ZIP64 for large
// stores), so no ZIP library is needed and nothing is extracted to disk.
class ZipStore {
    struct Entry { std::uint64_t offset, size; };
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
        auto directory = read_at(cd, cd_size);
        std::size_t pos = 0;
        for (std::uint64_t i = 0; i < count; ++i) {
            if (cd_size - pos < 46) fail("truncated ZIP directory");
            const auto* h = directory.data() + pos;
            if (le(h, 4) != 0x02014b50) fail("invalid ZIP central-directory entry");
            if (le(h + 8, 2) & 1) fail("encrypted ZIP entries are unsupported");
            if (le(h + 10, 2) != 0) fail("ZIP entries must be STORED (no ZIP compression)");
            if (le(h + 34, 2)) fail("multi-disk ZIP is unsupported");
            const auto name_n = le(h + 28, 2), extra_n = le(h + 30, 2), comment_n = le(h + 32, 2);
            if (46 + name_n + extra_n + comment_n > cd_size - pos)
                fail("truncated ZIP directory entry");
            std::string key(reinterpret_cast<const char*>(h + 46), name_n);
            std::uint64_t uncompressed = le(h + 24, 4), compressed = le(h + 20, 4);
            std::uint64_t offset = le(h + 42, 4);
            for (std::size_t q = 0; q + 4 <= extra_n;) {
                const auto* x = h + 46 + name_n + q;
                const auto tag = le(x, 2), n = le(x + 2, 2);
                q += 4;
                if (n > extra_n - q) fail("truncated ZIP extra field");
                if (tag == 1) {
                    std::size_t k = 0;
                    auto take64 = [&]() {
                        if (k + 8 > n) fail("truncated ZIP64 extra field");
                        const auto v = le(x + 4 + k, 8); k += 8; return v;
                    };
                    if (uncompressed == 0xffffffff) uncompressed = take64();
                    if (compressed == 0xffffffff) compressed = take64();
                    if (offset == 0xffffffff) offset = take64();
                }
                q += n;
            }
            if (uncompressed == 0xffffffff || compressed == 0xffffffff || offset == 0xffffffff)
                fail("missing ZIP64 entry sizes/offset");
            if (uncompressed != compressed || offset > size_ || compressed > size_ - offset)
                fail("invalid STORED ZIP entry '" + key + "'");
            // Zarr ZipStore metadata updates append a duplicate entry; like
            // Python's zipfile (the 10x converter), the last one wins.
            entries_.insert_or_assign(key, Entry{offset, compressed});
            pos += 46 + name_n + extra_n + comment_n;
        }
    }

    bool has(const std::string& key) const { return entries_.count(key) != 0; }

    Bytes read(const std::string& key, std::uint64_t limit = kMaxChunk) {
        const auto it = entries_.find(key);
        if (it == entries_.end()) fail("missing ZIP entry '" + key + "'");
        const auto& e = it->second;
        if (e.size > limit) fail("entry exceeds size limit: '" + key + "'");
        const auto header = read_at(e.offset, 30);
        if (le(header.data(), 4) != 0x04034b50 || le(header.data() + 8, 2) ||
            (le(header.data() + 6, 2) & 1))
            fail("invalid STORED ZIP local header: '" + key + "'");
        return read_at(e.offset + 30 + le(header.data() + 26, 2) + le(header.data() + 28, 2), e.size);
    }

    Json json(const std::string& key) {
        auto b = read(key, kMaxJson);
        try { return Json::parse(b.begin(), b.end()); }
        catch (const std::exception& e) { fail("invalid JSON in '" + key + "': " + e.what()); }
    }
};

// Schema-specific zarr v2 array. Atera writes chunks that span all columns,
// so one decoded row chunk is cached; C/F order, row chunking and padded edge
// chunks are supported, and any other encoding fails instead of guessing.
class Array {
    ZipStore& zip_;
    std::string path_;
    std::uint64_t rows_ = 0, cols_ = 0, chunk_rows_ = 0, item_ = 0;
    bool fortran_ = false, compressed_ = false, delta_ = false, zero_fill_ = false;
    std::uint64_t loaded_chunk_ = UINT64_MAX;
    Bytes bytes_;

    void load(std::uint64_t row_chunk) {
        const auto key = path_ + "/" + std::to_string(row_chunk) + ".0";
        const auto n = chunk_rows_ * cols_ * item_;
        if (!zip_.has(key)) {
            // A missing chunk is the fill value. Only null (an error) and zero
            // fill exist in Atera stores; do not invent other transcripts.
            if (!zero_fill_) fail("missing chunk with undefined (null) fill_value: '" + key + "'");
            bytes_.assign(n, 0);
            return;
        }
        auto b = zip_.read(key);
        if (!compressed_) {
            if (b.size() != n) fail(key + ": wrong uncompressed chunk length");
            bytes_ = std::move(b);
        } else {
            std::size_t actual = 0;
            if (blosc1_cbuffer_validate(b.data(), b.size(), &actual) != 0 || actual != n)
                fail(key + ": corrupt blosc frame or wrong decoded length");
            bytes_.resize(n);
            if (blosc1_decompress(b.data(), bytes_.data(), n) != static_cast<int>(n))
                fail(key + ": blosc decompression failed (codec missing from c-blosc2?)");
        }
        if (delta_) {
            // numcodecs Delta: the first value of every chunk is absolute and
            // the rest are signed 64-bit differences. Accumulate modulo 2^64 so
            // descending IDs and values above 2^63 stay exact.
            std::uint64_t sum = 0;
            for (std::uint64_t i = 0; i < chunk_rows_ * cols_; ++i) {
                sum += le(bytes_.data() + i * 8, 8);
                for (unsigned k = 0; k < 8; ++k) bytes_[i * 8 + k] = (sum >> (8 * k)) & 255;
            }
        }
    }

public:
    Array(ZipStore& zip, std::string path, const std::string& dtype,
          std::uint64_t cols, std::uint64_t rows = UINT64_MAX, bool allow_delta = false)
        : zip_(zip), path_(std::move(path)), item_(static_cast<std::uint64_t>(dtype.back() - '0')) {
        const auto j = zip.json(path_ + "/.zarray");
        if (j.value("zarr_format", 0) != 2 || j.value("dtype", "") != dtype ||
            j.value("dimension_separator", ".") != ".")
            fail(path_ + ": expected zarr v2 " + dtype + " with '.' chunk keys");
        const auto shape = j.at("shape").get<std::vector<std::int64_t>>();
        const auto chunks = j.at("chunks").get<std::vector<std::int64_t>>();
        if (shape.size() != 2 || chunks.size() != 2 || shape[0] < 0 ||
            shape[1] != static_cast<std::int64_t>(cols) ||
            chunks[1] != static_cast<std::int64_t>(cols) || chunks[0] <= 0 ||
            (rows != UINT64_MAX && std::uint64_t(shape[0]) != rows))
            fail(path_ + ": incompatible shape/chunks (expected a full-width row chunk)");
        rows_ = shape[0];
        cols_ = cols;
        chunk_rows_ = chunks[0];
        if (chunk_rows_ > kMaxChunk / item_ / cols_) fail(path_ + ": chunk exceeds 256 MiB");
        const auto order = j.value("order", "");
        if (order != "F" && order != "C") fail(path_ + ": unsupported array order");
        fortran_ = order == "F";
        const auto compressor = j.at("compressor");
        compressed_ = !compressor.is_null();
        if (compressed_ && compressor.value("id", "") != "blosc")
            fail(path_ + ": unsupported compressor (expected blosc or null)");
        const auto fill = j.at("fill_value");
        zero_fill_ = (fill.is_number() && fill.get<double>() == 0.0) ||
                     (fill.is_boolean() && !fill.get<bool>());
        if (!fill.is_null() && !zero_fill_) fail(path_ + ": unsupported fill_value (expected null or zero)");
        const auto filters = j.at("filters");
        if (filters.is_array() && !filters.empty()) {
            if (!allow_delta || filters.size() != 1 || !filters[0].is_object() ||
                filters[0].value("id", "") != "delta" || filters[0].value("dtype", "") != dtype ||
                filters[0].value("astype", "") != "<i8" || dtype != "<u8")
                fail(path_ + ": unsupported filters (expected only the 10x Delta(<u8, <i8) on 'id')");
            delta_ = true;
        }
    }

    std::uint64_t rows() const { return rows_; }

    std::uint64_t bits(std::uint64_t r, std::uint64_t c = 0) {
        if (r >= rows_ || c >= cols_) fail(path_ + ": array index out of bounds");
        if (loaded_chunk_ != r / chunk_rows_) {
            loaded_chunk_ = r / chunk_rows_;
            load(loaded_chunk_);
        }
        const auto index = fortran_ ? r % chunk_rows_ + c * chunk_rows_
                                    : (r % chunk_rows_) * cols_ + c;
        return le(bytes_.data() + index * item_, static_cast<unsigned>(item_));
    }

    /// One decoded chunk: the values of the rows [`first`, `first + rows`) in
    /// `data`. A caller that walks a tile in row order decodes each chunk once
    /// and reads its values without another division per value.
    struct Chunk {
        const unsigned char* data = nullptr;
        std::uint64_t first = 0;
        std::uint64_t rows = 0;
        std::uint64_t cols = 0;
        std::uint64_t item = 0;
        bool fortran = false;

        std::uint64_t bits(std::uint64_t local_row, std::uint64_t c = 0) const {
            const std::uint64_t index = fortran ? local_row + c * rows : local_row * cols + c;
            return le(data + index * item, static_cast<unsigned>(item));
        }
        double f32(std::uint64_t local_row, std::uint64_t c) const {
            const auto u = static_cast<std::uint32_t>(bits(local_row, c));
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        }
    };

    /// The decoded chunk that holds `row`.
    Chunk chunk(std::uint64_t row) {
        if (row >= rows_) fail(path_ + ": array index out of bounds");
        if (loaded_chunk_ != row / chunk_rows_) {
            loaded_chunk_ = row / chunk_rows_;
            load(loaded_chunk_);
        }
        return Chunk{bytes_.data(), loaded_chunk_ * chunk_rows_, chunk_rows_, cols_, item_, fortran_};
    }
};

/// A float16 value (Atera's quality_score) decoded from its bits.
double f16_value(std::uint64_t u) {
    const unsigned e = (u >> 10) & 31, m = u & 1023;
    const double v = e == 31 ? (m ? std::numeric_limits<double>::quiet_NaN() :
        std::numeric_limits<double>::infinity()) :
        (e == 0 ? std::ldexp(double(m), -24) : std::ldexp(double(1024 + m), int(e) - 25));
    return u & 0x8000 ? -v : v;
}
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
            fail("expected zarr v2 and an Atera 1.0 transcript store "
                 "(major_version 6, micron units, refined-final_global_micron)");
        auto names = root.at("gene_names");
        if (names.is_string()) names = Json::parse(names.get<std::string>());
        genes = names.get<std::vector<std::string>>();
        if (genes.empty() || genes.size() != root.at("number_genes").get<std::size_t>() ||
            genes.size() > std::size_t(std::numeric_limits<int>::max()) ||
            std::set<std::string>(genes.begin(), genes.end()).size() != genes.size())
            fail("gene_names/number_genes mismatch (or duplicate/empty names)");
        for (std::size_t g = 0; g < genes.size(); ++g)
            if (genes[g].empty() || root.at("gene_index_map").at(genes[g]) != g)
                fail("inconsistent gene_names/gene_index_map (or duplicate/empty names)");
        const auto columns = zip.json("gene_category/.zattrs").at("column_names").get<std::vector<std::string>>();
        const auto ig = std::find(columns.begin(), columns.end(), "is_gene");
        if (ig == columns.end()) fail("gene_category: missing is_gene column");
        Array category(zip, "gene_category", "|b1", columns.size(), genes.size());
        for (std::size_t g = 0; g < genes.size(); ++g)
            is_gene.push_back(category.bits(g, ig - columns.begin()) != 0);
        const auto grid = zip.json("grid/.zattrs");
        keys = grid.at("grid_keys").get<std::vector<std::string>>();
        const auto counts = grid.at("grid_number_objects").get<std::vector<std::uint64_t>>();
        if (keys.size() != counts.size()) fail("grid_keys/grid_number_objects length mismatch");
        std::set<std::string> unique;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (keys[i].empty() || keys[i].find('/') != std::string::npos || !unique.insert(keys[i]).second)
                fail("invalid or duplicate grid key '" + keys[i] + "'");
            const auto prefix = "grid/" + keys[i] + "/";
            Array location(zip, prefix + "location", "<f4", 3);
            if (location.rows() != counts[i]) fail(prefix + "location/grid_number_objects count mismatch");
            if (UINT64_MAX - total < location.rows()) fail("transcript row count overflows uint64");
            sizes.push_back(location.rows());
            total += location.rows();
            stored = stored && zip.has(prefix + "id/.zarray");
        }
        if (total > std::uint64_t(INT64_MAX)) fail("transcript row count exceeds the int64 scan limit");
    }
};

bool is_atera_transcripts(const std::string& path) {
    // A preset may resolve a nonstandard filename from experiment.spatial.
    // The ZIP suffix is unambiguous among supported Baysor input formats;
    // `file_extension` lower-cases, so X.ZIP is detected as well.
    return file_extension(path) == "zip";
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

void AteraReader::scan(const std::function<void(const AteraRow&)>& callback, bool with_prior,
                       bool with_ids) {
    auto& s = *impl_;
    std::uint64_t offset = 0;
    for (std::size_t t = 0; t < s.keys.size(); ++t) {
        const auto p = "grid/" + s.keys[t] + "/";
        const auto n = s.sizes[t];
        Array location(s.zip, p + "location", "<f4", 3, n);
        Array quality(s.zip, p + "quality_score", "<f2", 1, n);
        Array genes(s.zip, p + "gene_offset", "<u4", 2, s.genes.size());
        // Validate the ID metadata even for empty tiles; partial stored IDs
        // are ignored wholesale, never mixed with generated IDs.
        std::unique_ptr<Array> ids, cell;
        if (s.stored) ids = std::make_unique<Array>(s.zip, p + "id", "<u8", 1, n, true);
        if (with_prior)
            cell = std::make_unique<Array>(s.zip, p + "cell_id", "<u4", 2, n);
        std::vector<std::uint64_t> ends(s.genes.size());
        std::uint64_t previous = 0;
        for (std::size_t g = 0; g < ends.size(); ++g) {
            const auto start = genes.bits(g, 0), end = genes.bits(g, 1);
            if (start != previous || end < start || end > n)
                fail(p + "gene_offset: non-contiguous or out-of-range gene ranges");
            ends[g] = end;
            previous = end;
        }
        if (previous != n) fail(p + "gene_offset does not cover every transcript");
        if (n == 0) continue;   // an empty tile: its metadata is validated, nothing to read
        // One decoded chunk per array at a time (the chunks of the arrays of a
        // tile need not be the same size), so a row's values cost no division.
        Array::Chunk loc = location.chunk(0), qual = quality.chunk(0), id_chunk, cell_chunk;
        if (ids && with_ids) id_chunk = ids->chunk(0);
        if (with_prior) cell_chunk = cell->chunk(0);
        auto refresh = [](Array::Chunk& chunk, Array* array, std::uint64_t row) {
            if (array && row >= chunk.first + chunk.rows) chunk = array->chunk(row);
        };
        std::size_t g = 0;
        for (std::uint64_t r = 0; r < n; ++r) {
            while (g < ends.size() && ends[g] <= r) ++g;
            refresh(loc, &location, r);
            refresh(qual, &quality, r);
            refresh(id_chunk, ids && with_ids ? ids.get() : nullptr, r);
            refresh(cell_chunk, with_prior ? cell.get() : nullptr, r);
            const std::uint64_t lr = r - loc.first;
            AteraRow row{loc.f32(lr, 0), loc.f32(lr, 1), loc.f32(lr, 2),
                         f16_value(qual.bits(r - qual.first)),
                         !with_ids ? 0 : ids ? id_chunk.bits(r - id_chunk.first) : offset + r,
                         UINT64_MAX, g};
            if (with_prior) {
                const std::uint64_t cr = r - cell_chunk.first;
                row.cell_id = cell_chunk.bits(cr, 0) | (cell_chunk.bits(cr, 1) << 32);
            }
            callback(row);
        }
        offset += n;
    }
}
} // namespace baysor
