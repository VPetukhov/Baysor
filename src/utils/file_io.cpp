#include "baysor/utils/file_io.h"

#include <cerrno>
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

std::string errno_text() {
    return errno != 0 ? std::string(std::strerror(errno)) : std::string("I/O error");
}

std::uint64_t mix64(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

// Flushes `path` to disk: a file, or with `directory` a directory entry
// (POSIX; no-op elsewhere). A file that cannot be flushed is an error.
void sync_path(const std::string& path, bool directory) {
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY | (directory ? O_DIRECTORY : 0));
    if (fd < 0) {
        if (directory) return;  // the entry of a directory that is gone: nothing to flush
        throw std::runtime_error("cannot open '" + path + "' (" + errno_text() + ")");
    }
    const int err = (::fsync(fd) != 0) ? errno : 0;
    ::close(fd);
    if (err != 0 && err != EINVAL && err != EROFS) {
        throw std::runtime_error("cannot flush '" + path + "' to disk (" + std::strerror(err) + ")");
    }
#else
    (void)path;
    (void)directory;
#endif
}

} // namespace

// ============================================================================
// Atomic and checked file writes
// ============================================================================

void replace_file(const std::string& tmp_path, const std::string& path, bool sync) {
    if (sync) sync_path(tmp_path, /*directory=*/false);
    std::error_code ec;
    fs::rename(tmp_path, path, ec);
    if (ec) throw std::runtime_error("cannot rename '" + tmp_path + "' (" + ec.message() + ")");
    if (sync) {
        fs::path parent = fs::path(path).parent_path();
        if (parent.empty()) parent = ".";
        sync_path(parent.string(), /*directory=*/true);
    }
}

void write_file_atomically(const std::string& path,
                           const std::function<void(const std::string&)>& write) {
    const std::string tmp = path + ".tmp";
    std::error_code ec;
    fs::remove(tmp, ec);
    try {
        write(tmp);
        if (fs::exists(tmp, ec)) replace_file(tmp, path, /*sync=*/false);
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

} // namespace baysor
