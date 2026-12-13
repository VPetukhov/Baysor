#include "baysor/utils/checkpoint_io.h"

#include <blosc2.h>
#include <zlib.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <new>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace baysor {

namespace fs = std::filesystem;

namespace {

constexpr char kMagic[8] = {'B', 'A', 'Y', 'S', 'C', 'K', 'P', 'T'};
constexpr std::uint32_t kFormatVersion = 7;
constexpr std::uint32_t kByteOrderMark = 0x01020304U;
// The payload is a sequence of blocks of this uncompressed size, each one a
// c-blosc2 chunk compressed on all the threads of the run. A block header is
// the compressed size (0: the end of the payload) and the CRC-32 of the
// uncompressed block.
constexpr std::size_t kBlockBytes = 4u << 20;
// A compressed block is never larger than this for incompressible data (the
// codec stores such blocks as they are, plus its headers).
constexpr std::size_t kPackedBytes = kBlockBytes + kBlockBytes / 16;

/// c-blosc2 needs one global initialisation; the compression contexts are
/// per-file, so they are safe to create on any thread.
void init_blosc2() {
    static std::once_flag once;
    std::call_once(once, [] { blosc2_init(); });
}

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

// Flushes the directory entry of `path` to disk (POSIX; no-op elsewhere).
void sync_parent_directory(const std::string& path) {
#ifndef _WIN32
    fs::path parent = fs::path(path).parent_path();
    if (parent.empty()) parent = ".";
    fsync_path(parent.string(), /*directory=*/true);
#else
    (void)path;
#endif
}

// Flushes the file `path` to disk (POSIX; no-op elsewhere).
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

} // namespace

// ============================================================================
// Atomic and checked file writes
// ============================================================================

void replace_file(const std::string& tmp_path, const std::string& path, bool sync) {
    if (sync) sync_file(tmp_path);
    std::error_code ec;
    fs::rename(tmp_path, path, ec);
    if (ec) throw std::runtime_error("cannot rename '" + tmp_path + "' (" + ec.message() + ")");
    if (sync) sync_parent_directory(path);
}

void write_file_atomically(const std::string& path,
                           const std::function<void(const std::string&)>& write,
                           bool sync) {
    const std::string tmp = path + ".tmp";
    std::error_code ec;
    fs::remove(tmp, ec);
    try {
        write(tmp);
        if (fs::exists(tmp, ec)) replace_file(tmp, path, sync);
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
    blosc2_context* cctx = nullptr;
    std::vector<unsigned char> block;   // the uncompressed payload of the block being filled
    std::vector<unsigned char> packed;  // that block, compressed
    std::uint64_t n_out = 0;
    std::uint64_t n_in = 0;

    // Also when the constructor throws: the class destructor does not run then.
    ~Impl() {
        if (cctx) blosc2_free_ctx(cctx);
        if (f) std::fclose(f);
    }

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("Could not write checkpoint '" + path + "': " + what);
    }

    void put(const void* p, std::size_t n) {
        if (n == 0) return;
        if (std::fwrite(p, 1, n, f) != n) fail(errno_text());
        n_out += n;
    }

    // Compresses and writes the block; an empty block writes the end marker of
    // the payload (a zero compressed size).
    void flush_block() {
        const auto n = static_cast<std::int32_t>(block.size());
        const auto crc = static_cast<std::uint32_t>(block.empty() ? 0 : crc32(0, block.data(), n));
        std::uint32_t compressed = 0;
        if (n > 0) {
            const int size = blosc2_compress_ctx(cctx, block.data(), n, packed.data(),
                                                 static_cast<std::int32_t>(packed.size()));
            if (size <= 0) fail("blosc2 compression failed");
            compressed = static_cast<std::uint32_t>(size);
        }
        put(&compressed, sizeof(compressed));
        put(&crc, sizeof(crc));
        if (compressed > 0) put(packed.data(), compressed);
        block.clear();
    }
};

CompressedWriter::CompressedWriter(const std::string& path, const std::string& manifest_json,
                                   int n_threads)
    : impl_(std::make_unique<Impl>()) {
    impl_->path = path;
    impl_->f = std::fopen(path.c_str(), "wb");
    if (!impl_->f) impl_->fail("cannot create the file (" + errno_text() + ")");
    init_blosc2();
    blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS;
    cparams.compcode = BLOSC_ZSTD;
    cparams.clevel = 5;
    cparams.typesize = 1;  // the payload mixes 1- to 8-byte values
    cparams.nthreads = static_cast<std::int16_t>(std::max(n_threads, 1));
    impl_->cctx = blosc2_create_cctx(cparams);
    if (!impl_->cctx) impl_->fail("blosc2 initialization failed");
    impl_->block.reserve(kBlockBytes);
    impl_->packed.resize(kPackedBytes);

    impl_->put(kMagic, sizeof(kMagic));
    impl_->put(&kFormatVersion, sizeof(kFormatVersion));
    impl_->put(&kByteOrderMark, sizeof(kByteOrderMark));
    const std::uint64_t len = manifest_json.size();
    impl_->put(&len, sizeof(len));
    impl_->put(manifest_json.data(), manifest_json.size());
    impl_->put("\n", 1);
}

CompressedWriter::~CompressedWriter() = default;

void CompressedWriter::write(const void* data, std::size_t n_bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    impl_->n_in += n_bytes;
    while (n_bytes > 0) {
        const std::size_t take = std::min(n_bytes, kBlockBytes - impl_->block.size());
        impl_->block.insert(impl_->block.end(), p, p + take);
        p += take;
        n_bytes -= take;
        if (impl_->block.size() == kBlockBytes) impl_->flush_block();
    }
}

void CompressedWriter::finish(bool sync) {
    if (!impl_->block.empty()) impl_->flush_block();  // the last, partially filled block
    impl_->flush_block();  // the end marker
    blosc2_free_ctx(impl_->cctx);
    impl_->cctx = nullptr;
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
    blosc2_context* dctx = nullptr;
    std::vector<unsigned char> packed;  // the block being read, compressed
    std::vector<unsigned char> block;   // that block, uncompressed
    std::size_t block_len = 0;
    std::size_t block_pos = 0;
    bool ended = false;

    // Also when the constructor throws: the class destructor does not run then.
    ~Impl() {
        if (dctx) blosc2_free_ctx(dctx);
        if (f) std::fclose(f);
    }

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

    // Loads the next block into `block`; the end marker leaves `ended` set.
    void load_block() {
        std::uint32_t compressed = 0, crc = 0;
        get_raw(&compressed, sizeof(compressed));
        get_raw(&crc, sizeof(crc));
        if (compressed == 0) {
            ended = true;
            return;
        }
        if (compressed > packed.size()) fail("the file is corrupted");
        get_raw(packed.data(), compressed);
        const int n = blosc2_decompress_ctx(dctx, packed.data(), static_cast<std::int32_t>(compressed),
                                           block.data(), static_cast<std::int32_t>(block.size()));
        if (n <= 0) fail("the file is corrupted");
        block_len = static_cast<std::size_t>(n);
        block_pos = 0;
        if (static_cast<std::uint32_t>(crc32(0, block.data(), n)) != crc) {
            fail("the file is corrupted (checksum mismatch)");
        }
    }
};

CompressedReader::CompressedReader(const std::string& path) : impl_(std::make_unique<Impl>()) {
    impl_->path = path;
    impl_->f = std::fopen(path.c_str(), "rb");
    if (!impl_->f) impl_->fail(errno_text());
    impl_->read_header();
    blosc2_dparams dparams = BLOSC2_DPARAMS_DEFAULTS;
    dparams.nthreads = 1;  // a resume reads one checkpoint on one thread
    impl_->dctx = blosc2_create_dctx(dparams);
    if (!impl_->dctx) impl_->fail("blosc2 initialization failed");
    impl_->packed.resize(kPackedBytes);
    impl_->block.resize(kBlockBytes);
}

CompressedReader::~CompressedReader() = default;

const std::string& CompressedReader::manifest_json() const { return impl_->manifest; }

void CompressedReader::read(void* data, std::size_t n_bytes) {
    auto* p = static_cast<unsigned char*>(data);
    while (n_bytes > 0) {
        if (impl_->block_pos == impl_->block_len) {
            if (impl_->ended) impl_->fail("the file is truncated");
            impl_->load_block();
            if (impl_->ended) impl_->fail("the file is truncated");
        }
        const std::size_t take = std::min(n_bytes, impl_->block_len - impl_->block_pos);
        std::memcpy(p, impl_->block.data() + impl_->block_pos, take);
        impl_->block_pos += take;
        p += take;
        n_bytes -= take;
    }
}

void CompressedReader::expect_end() {
    if (impl_->ended) return;
    if (impl_->block_pos != impl_->block_len) impl_->fail("unexpected data at the end");
    impl_->load_block();
    if (!impl_->ended) impl_->fail("unexpected data at the end");
    if (std::fgetc(impl_->f) != EOF) impl_->fail("unexpected data at the end");
}

std::string CompressedReader::read_manifest(const std::string& path) {
    Impl impl;
    impl.path = path;
    impl.f = std::fopen(path.c_str(), "rb");
    if (!impl.f) impl.fail(errno_text());
    impl.read_header();
    return impl.manifest;
}

} // namespace baysor
