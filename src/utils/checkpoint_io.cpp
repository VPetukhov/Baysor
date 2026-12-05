#include "baysor/utils/checkpoint_io.h"

#include <zlib.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <new>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace baysor {

namespace fs = std::filesystem;

namespace {

constexpr char kMagic[8] = {'B', 'A', 'Y', 'S', 'C', 'K', 'P', 'T'};
// 2: the post-segmentation section stores the expected-count matrix.
// 3: the post-segmentation section stores the loop stability statistics.
// 4: the BMM state stores the change-fraction trace and the post-segmentation
//    section the --iters auto stop (plateau iteration, iterations run, cap).
// 5: stored parameters no longer include the removed legacy stopping key;
//    the default iteration specification is now "auto" rather than 500.
constexpr std::uint32_t kFormatVersion = 6;
constexpr std::uint32_t kByteOrderMark = 0x01020304U;
constexpr std::size_t kBufferSize = 1 << 20;
// zlib counts bytes in 32-bit uInt: feed it at most this much per call.
constexpr std::size_t kMaxZChunk = 1U << 30;

std::string errno_text() {
    return errno != 0 ? std::string(std::strerror(errno)) : std::string("I/O error");
}

#ifndef _WIN32
void fsync_path(const std::string& path, bool directory) {
    const int fd = ::open(path.c_str(), directory ? O_RDONLY | O_DIRECTORY : O_RDONLY);
    if (fd < 0) return;
    ::fsync(fd);
    ::close(fd);
}
#endif

std::uint64_t mix64(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

} // namespace

// ============================================================================
// Atomic and checked file writes
// ============================================================================

void sync_parent_directory(const std::string& path) {
#ifndef _WIN32
    fs::path parent = fs::path(path).parent_path();
    if (parent.empty()) parent = ".";
    fsync_path(parent.string(), /*directory=*/true);
#else
    (void)path;
#endif
}

void sync_file(const std::string& path) {
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open '" + path + "' (" + errno_text() + ")");
    const int err = (::fsync(fd) != 0) ? errno : 0;
    ::close(fd);
    if (err != 0 && err != EINVAL && err != EROFS) {
        throw std::runtime_error("cannot flush '" + path + "' to disk (" + std::strerror(err) + ")");
    }
#else
    (void)path;
#endif
}

void write_file_atomically(const std::string& path,
                           const std::function<void(const std::string&)>& write,
                           bool sync) {
    const std::string tmp = path + ".tmp";
    std::error_code ec;
    fs::remove(tmp, ec);
    try {
        write(tmp);
    } catch (const std::bad_alloc&) {
        fs::remove(tmp, ec);
        throw;
    } catch (const std::exception& e) {
        fs::remove(tmp, ec);
        throw std::runtime_error("Could not write '" + path + "': " + e.what());
    } catch (...) {
        fs::remove(tmp, ec);
        throw;
    }
    if (!fs::exists(tmp, ec)) return;
    if (sync) {
        try {
            sync_file(tmp);
        } catch (const std::exception& e) {
            fs::remove(tmp, ec);
            throw std::runtime_error("Could not write '" + path + "': " + e.what());
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        std::error_code ec2;
        fs::remove(tmp, ec2);
        throw std::runtime_error("Could not write '" + path + "': cannot replace it with '" +
                                 tmp + "' (" + ec.message() + ")");
    }
    if (sync) sync_parent_directory(path);
}

void write_text_file_atomically(const std::string& path, const std::string& content) {
    write_file_atomically(path, [&](const std::string& tmp) {
        std::ofstream f(tmp, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open '" + tmp + "' (" + errno_text() + ")");
        f.write(content.data(), static_cast<std::streamsize>(content.size()));
        close_checked(f, tmp);
    });
}

void close_checked(std::ofstream& f, const std::string& path) {
    // A failed stream makes no further system calls, so errno still holds
    // the error of the write that failed (e.g. ENOSPC).
    bool ok = !f.fail();
    std::string reason = ok ? std::string() : errno_text();
    if (ok) {
        errno = 0;
        f.flush();
        ok = !f.fail();
        if (!ok) reason = errno_text();
    }
    f.close();
    if (ok && f.fail()) {
        ok = false;
        reason = errno_text();
    }
    if (!ok) throw std::runtime_error("write failed for '" + path + "' (" + reason + ")");
}

// ============================================================================
// Hasher64
// ============================================================================

void Hasher64::update(const void* data, std::size_t n_bytes) {
    auto step = [this](std::uint64_t w) {
        const std::uint64_t x = h_ ^ mix64(w);
        h_ = ((x << 27) | (x >> 37)) * 5 + 0x52dce729ULL;
    };
    const auto* p = static_cast<const unsigned char*>(data);
    std::size_t i = 0;
    for (; i + 8 <= n_bytes; i += 8) {
        std::uint64_t w;
        std::memcpy(&w, p + i, 8);
        step(w);
    }
    if (i < n_bytes) {
        std::uint64_t w = 0;
        std::memcpy(&w, p + i, n_bytes - i);
        step(w);
    }
    n_bytes_ += n_bytes;
}

std::uint64_t Hasher64::digest() const {
    return mix64(h_ ^ mix64(n_bytes_));
}

// ============================================================================
// CompressedWriter
// ============================================================================

struct CompressedWriter::Impl {
    std::string path;
    std::FILE* f = nullptr;
    z_stream zs{};
    bool z_open = false;
    std::vector<unsigned char> buf;
    std::uint64_t n_out = 0;
    std::uint64_t n_in = 0;

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("Could not write checkpoint '" + path + "': " + what);
    }

    void put(const void* p, std::size_t n) {
        if (n == 0) return;
        if (std::fwrite(p, 1, n, f) != n) fail(errno_text());
        n_out += n;
    }

    // Deflates [p, p + n) with `flush`; with Z_FINISH runs until the end of the stream.
    void deflate_bytes(const unsigned char* p, std::size_t n, int flush) {
        do {
            const std::size_t chunk = std::min(n, kMaxZChunk);
            zs.next_in = const_cast<Bytef*>(p);
            zs.avail_in = static_cast<uInt>(chunk);
            const int chunk_flush = (chunk == n) ? flush : Z_NO_FLUSH;
            int rc;
            do {
                zs.next_out = buf.data();
                zs.avail_out = static_cast<uInt>(buf.size());
                rc = deflate(&zs, chunk_flush);
                if (rc == Z_STREAM_ERROR) fail("zlib error");
                put(buf.data(), buf.size() - zs.avail_out);
            } while (zs.avail_out == 0 || (chunk_flush == Z_FINISH && rc != Z_STREAM_END));
            p += chunk;
            n -= chunk;
        } while (n > 0);
    }
};

CompressedWriter::CompressedWriter(const std::string& path, const std::string& manifest_json, int level)
    : impl_(std::make_unique<Impl>()) {
    impl_->path = path;
    impl_->f = std::fopen(path.c_str(), "wb");
    if (!impl_->f) impl_->fail("cannot create the file (" + errno_text() + ")");
    impl_->buf.resize(kBufferSize);
    if (deflateInit(&impl_->zs, level) != Z_OK) impl_->fail("zlib initialization failed");
    impl_->z_open = true;

    impl_->put(kMagic, sizeof(kMagic));
    impl_->put(&kFormatVersion, sizeof(kFormatVersion));
    impl_->put(&kByteOrderMark, sizeof(kByteOrderMark));
    const std::uint64_t len = manifest_json.size();
    impl_->put(&len, sizeof(len));
    impl_->put(manifest_json.data(), manifest_json.size());
    impl_->put("\n", 1);
}

CompressedWriter::~CompressedWriter() {
    if (impl_->z_open) deflateEnd(&impl_->zs);
    if (impl_->f) std::fclose(impl_->f);
}

void CompressedWriter::write(const void* data, std::size_t n_bytes) {
    if (n_bytes == 0) return;
    impl_->deflate_bytes(static_cast<const unsigned char*>(data), n_bytes, Z_NO_FLUSH);
    impl_->n_in += n_bytes;
}

void CompressedWriter::finish(bool sync) {
    impl_->deflate_bytes(nullptr, 0, Z_FINISH);
    deflateEnd(&impl_->zs);
    impl_->z_open = false;
    if (std::fflush(impl_->f) != 0) impl_->fail(errno_text());
#ifndef _WIN32
    if (sync && ::fsync(fileno(impl_->f)) != 0 && errno != EINVAL && errno != EROFS) impl_->fail(errno_text());
#else
    (void)sync;
#endif
    std::FILE* f = impl_->f;
    impl_->f = nullptr;
    if (std::fclose(f) != 0) impl_->fail(errno_text());
}

std::uint64_t CompressedWriter::bytes_written() const { return impl_->n_out; }
std::uint64_t CompressedWriter::bytes_uncompressed() const { return impl_->n_in; }

// ============================================================================
// CompressedReader
// ============================================================================

struct CompressedReader::Impl {
    std::string path;
    std::FILE* f = nullptr;
    std::string manifest;
    z_stream zs{};
    bool z_open = false;
    bool ended = false;
    std::vector<unsigned char> buf;

    [[noreturn]] void fail(const std::string& what) const {
        throw CheckpointFormatError("Could not read checkpoint '" + path + "': " + what);
    }

    void get_raw(void* p, std::size_t n) {
        if (std::fread(p, 1, n, f) != n) fail("the file is truncated or not a Baysor checkpoint");
    }

    void read_header() {
        char magic[sizeof(kMagic)];
        get_raw(magic, sizeof(magic));
        if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) fail("not a Baysor checkpoint");
        std::uint32_t version = 0, bom = 0;
        get_raw(&version, sizeof(version));
        get_raw(&bom, sizeof(bom));
        if (bom != kByteOrderMark) fail("written on a machine with a different byte order");
        if (version != kFormatVersion) {
            fail("checkpoint format version " + std::to_string(version) +
                 " is not supported by this Baysor (it reads version " +
                 std::to_string(kFormatVersion) + ")");
        }
        std::uint64_t len = 0;
        get_raw(&len, sizeof(len));
        if (len > (64U << 20)) fail("the header is corrupted");
        manifest.resize(static_cast<std::size_t>(len));
        get_raw(manifest.data(), manifest.size());
        char nl = 0;
        get_raw(&nl, 1);
        if (nl != '\n') fail("the header is corrupted");
    }

    // Inflates exactly n bytes into p (n == 0 with check_end: up to the end of the stream).
    void inflate_bytes(unsigned char* p, std::size_t n) {
        while (n > 0) {
            if (ended) fail("the file is truncated");
            const std::size_t chunk = std::min(n, kMaxZChunk);
            zs.next_out = p;
            zs.avail_out = static_cast<uInt>(chunk);
            while (zs.avail_out > 0) {
                if (zs.avail_in == 0) {
                    const std::size_t got = std::fread(buf.data(), 1, buf.size(), f);
                    if (got == 0) fail("the file is truncated");
                    zs.next_in = buf.data();
                    zs.avail_in = static_cast<uInt>(got);
                }
                const int rc = inflate(&zs, Z_NO_FLUSH);
                if (rc == Z_STREAM_END) {
                    ended = true;
                    if (zs.avail_out > 0) fail("the file is truncated");
                    break;
                }
                if (rc != Z_OK && rc != Z_BUF_ERROR) fail("the file is corrupted");
            }
            p += chunk;
            n -= chunk;
        }
    }
};

CompressedReader::CompressedReader(const std::string& path) : impl_(std::make_unique<Impl>()) {
    impl_->path = path;
    impl_->f = std::fopen(path.c_str(), "rb");
    if (!impl_->f) impl_->fail(errno_text());
    impl_->read_header();
    impl_->buf.resize(kBufferSize);
    if (inflateInit(&impl_->zs) != Z_OK) impl_->fail("zlib initialization failed");
    impl_->z_open = true;
}

CompressedReader::~CompressedReader() {
    if (impl_->z_open) inflateEnd(&impl_->zs);
    if (impl_->f) std::fclose(impl_->f);
}

const std::string& CompressedReader::manifest_json() const { return impl_->manifest; }

void CompressedReader::read(void* data, std::size_t n_bytes) {
    impl_->inflate_bytes(static_cast<unsigned char*>(data), n_bytes);
}

std::string CompressedReader::str(std::uint64_t max_size) {
    const auto n = pod<std::uint64_t>();
    if (n > max_size) impl_->fail("the file is corrupted");
    std::string s(static_cast<std::size_t>(n), '\0');
    read(s.data(), s.size());
    return s;
}

void CompressedReader::expect_end() {
    if (impl_->ended) return;
    unsigned char extra = 0;
    auto& zs = impl_->zs;
    while (true) {
        if (zs.avail_in == 0) {
            const std::size_t got = std::fread(impl_->buf.data(), 1, impl_->buf.size(), impl_->f);
            if (got == 0) impl_->fail("the file is truncated");
            zs.next_in = impl_->buf.data();
            zs.avail_in = static_cast<uInt>(got);
        }
        zs.next_out = &extra;
        zs.avail_out = 1;
        const int rc = inflate(&zs, Z_NO_FLUSH);
        if (zs.avail_out == 0) impl_->fail("unexpected data at the end");
        if (rc == Z_STREAM_END) {
            impl_->ended = true;
            return;
        }
        if (rc != Z_OK && rc != Z_BUF_ERROR) impl_->fail("the file is corrupted (checksum mismatch)");
    }
}

std::string CompressedReader::read_manifest(const std::string& path) {
    Impl impl;
    impl.path = path;
    impl.f = std::fopen(path.c_str(), "rb");
    if (!impl.f) impl.fail(errno_text());
    try {
        impl.read_header();
    } catch (...) {
        std::fclose(impl.f);
        throw;
    }
    std::fclose(impl.f);
    return impl.manifest;
}

} // namespace baysor
