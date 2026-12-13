#pragma once

// Page-cache I/O for the two chunked EM loops (`chunk_fits.cpp` and
// `noise_blocks.cpp`). Both loops stream the same chunk files on every
// iteration, so the reads are not what costs the time: a page-cached read
// into a reused buffer runs at several GB/s, while the first read of a page
// from the device runs at the device's rate and faults.
//
// `PageCachePrefetcher` warms the next streamed chunk's files on a helper
// thread (one `posix_fadvise(POSIX_FADV_WILLNEED)` per 128 KiB on Linux; a
// read into a scratch buffer elsewhere), so the current chunk's compute hides
// the next chunk's device reads. It holds one request at a time; `wait()`
// returns after it, and the EM loops log the wait - the remaining device time
// the compute did not cover.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace baysor {

/// Warms the page cache of the given files on a helper thread, one request at
/// a time. `start()` joins the previous request, so the previous chunk's
/// files are ready before its read and the caller's `wait()` only pays the
/// remaining time. Paths that do not exist are skipped silently (a request may
/// name a file an outer loop has not written yet).
class PageCachePrefetcher {
public:
    PageCachePrefetcher() = default;
    PageCachePrefetcher(const PageCachePrefetcher&) = delete;
    PageCachePrefetcher& operator=(const PageCachePrefetcher&) = delete;
    ~PageCachePrefetcher() { wait(); }

    /// Start warming `paths` (a no-op when empty). Joins the previous request.
    void start(std::vector<std::string> paths) {
        wait();
        if (paths.empty()) return;
        thread_ = std::thread([paths = std::move(paths)] {
            for (const std::string& path : paths) warm_file(path);
        });
    }

    /// Wait for the request in flight and return the seconds spent waiting
    /// (the tail the current chunk's compute did not hide). Adds to `waited()`.
    double wait() {
        if (!thread_.joinable()) return 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        thread_.join();
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        waited_ += seconds;
        return seconds;
    }

    /// The total time spent in wait() since the last reset().
    double waited() const { return waited_; }
    void reset() { waited_ = 0.0; }

private:
    static void warm_file(const std::string& path) {
#if defined(__linux__)
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return;
        struct stat info {};
        if (::fstat(fd, &info) == 0 && S_ISREG(info.st_mode)) {
            // WILLNEED is a nonblocking request to read the range into the
            // page cache, and the kernel clamps one request to the device's
            // request size or read-ahead size, whichever is larger: 128 KiB on
            // the Projects disk, 4 MiB on the system disk. A 4 MiB window
            // therefore warmed 128 KiB of it (3 % of a file). 128 KiB is the
            // default read-ahead size and the smallest common clamp, so every
            // request is read whole; a larger clamp only costs more calls than
            // needed (8 per MiB). The requests run asynchronously and in
            // parallel on the device.
            constexpr std::int64_t kWindow = 128 << 10;
            for (std::int64_t offset = 0; offset < info.st_size; offset += kWindow) {
                const std::int64_t length = std::min<std::int64_t>(kWindow,
                                                                   info.st_size - offset);
                ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(length),
                                POSIX_FADV_WILLNEED);
            }
        }
        ::close(fd);
#else
        std::ifstream in(path, std::ios::binary);
        if (!in) return;
        std::vector<char> buffer(std::size_t{8} << 20);
        while (in) in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
#endif
    }

    std::thread thread_;
    double waited_ = 0.0;
};

/// True when the test-only `BAYSOR_TEST_WEIGHT_INDEX_IMAGE` switch is set: the
/// expanded graph image keeps its weight slots as indices into the chunk's
/// weight table (the weight-index form of `MoleculeGraph`) instead of the
/// table's doubles, so the E-step and the noise sweep read every weight
/// through the table. The fits keep the doubles (the index costs a dependent
/// random table load per neighbour); the switch lets a test drive both forms
/// through the same fit and compare the results. Read on every expansion, so a
/// test may set it around one run. Product runs never set it.
inline bool test_weight_index_image() {
    const char* value = std::getenv("BAYSOR_TEST_WEIGHT_INDEX_IMAGE");
    return value != nullptr && value[0] == '1';
}

}  // namespace baysor
