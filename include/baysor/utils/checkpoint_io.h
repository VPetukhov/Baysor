#pragma once

// Low-level file I/O for checkpoints and outputs: atomic replacement of files,
// checked stream writes, a zlib-compressed binary stream with a readable JSON
// header, and a fast 64-bit hash for input fingerprints.

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace baysor {

/// Writes `path` through the temporary file `<path>.tmp`: `write(tmp_path)`
/// creates and fills the temporary file, which then replaces `path` by a
/// rename. If `write` throws, the temporary file is removed and a
/// std::runtime_error naming `path` is thrown; `path` is not touched. If
/// `write` creates no file (e.g. nothing to write), nothing happens. With
/// `sync`, the data and the directory entry are flushed to disk (fsync).
void write_file_atomically(const std::string& path,
                           const std::function<void(const std::string& tmp_path)>& write,
                           bool sync = false);

/// write_file_atomically() of a string.
void write_text_file_atomically(const std::string& path, const std::string& content);

/// The last step of write_file_atomically(): renames `tmp_path` over `path`;
/// with `sync`, flushes the file before and its directory entry after it
/// (fsync, POSIX). Throws std::runtime_error; `tmp_path` is then left to the
/// caller.
void replace_file(const std::string& tmp_path, const std::string& path, bool sync);

/// Flushes and closes `f` and throws std::runtime_error naming `path` if
/// any write to it failed (e.g. the disk is full).
void close_checked(std::ofstream& f, const std::string& path);

/// Fast non-cryptographic 64-bit hash, for input fingerprints.
class Hasher64 {
public:
    void update(const void* data, std::size_t n_bytes);
    template<class T>
    void update_vector(const std::vector<T>& v) {
        static_assert(std::is_trivially_copyable_v<T>, "update_vector needs trivially copyable data");
        const std::uint64_t n = v.size();
        update(&n, sizeof(n));
        if (!v.empty()) update(v.data(), v.size() * sizeof(T));
    }
    void update_string(const std::string& s) {
        const std::uint64_t n = s.size();
        update(&n, sizeof(n));
        update(s.data(), s.size());
    }
    std::uint64_t digest() const;

private:
    std::uint64_t h_ = 0x9e3779b97f4a7c15ULL;
    std::uint64_t n_bytes_ = 0;
};

/// Error reading a checkpoint file (missing, truncated, corrupted or of an
/// unknown format).
struct CheckpointFormatError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Checkpoint file: an uncompressed header (magic, format version, byte-order
/// mark and a JSON manifest, readable with `head`), followed by the payload in
/// blocks of 4 MiB, each compressed with c-blosc2 on `n_threads` threads and
/// carrying a CRC-32 of its uncompressed bytes, which finish() /
/// CompressedReader::expect_end() verify.
class CompressedWriter {
public:
    /// Creates (truncates) `path` and writes the header with `manifest_json`.
    /// The payload is compressed on `n_threads` threads.
    CompressedWriter(const std::string& path, const std::string& manifest_json, int n_threads = 1);
    ~CompressedWriter();
    CompressedWriter(const CompressedWriter&) = delete;
    CompressedWriter& operator=(const CompressedWriter&) = delete;

    void write(const void* data, std::size_t n_bytes);
    template<class T>
    void pod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>, "pod needs trivially copyable data");
        write(&v, sizeof(T));
    }
    /// `n` elements from `p` in the layout of vec(): the size, then the data.
    template<class T>
    void span(const T* p, std::size_t n) {
        static_assert(std::is_trivially_copyable_v<T>, "span needs trivially copyable data");
        pod(static_cast<std::uint64_t>(n));
        if (n > 0) write(p, n * sizeof(T));
    }
    template<class T>
    void vec(const std::vector<T>& v) { span(v.data(), v.size()); }

    /// Writes the last block and the end marker, then closes the file; with
    /// `sync`, also flushes it to disk (fsync). Throws std::runtime_error
    /// naming the file on any I/O error.
    void finish(bool sync = true);
    std::uint64_t bytes_written() const;
    std::uint64_t bytes_uncompressed() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class CompressedReader {
public:
    /// Opens `path` and reads its header; throws CheckpointFormatError.
    explicit CompressedReader(const std::string& path);
    ~CompressedReader();
    CompressedReader(const CompressedReader&) = delete;
    CompressedReader& operator=(const CompressedReader&) = delete;

    /// The JSON manifest of the header.
    const std::string& manifest_json() const;

    void read(void* data, std::size_t n_bytes);
    template<class T>
    void pod(T& v) {
        static_assert(std::is_trivially_copyable_v<T>, "pod needs trivially copyable data");
        read(&v, sizeof(T));
    }
    template<class T>
    T pod() {
        T v{};
        pod(v);
        return v;
    }
    /// Reads a vector written by CompressedWriter::vec; refuses more than
    /// `max_size` elements (a guard against corrupted sizes).
    template<class T>
    void vec(std::vector<T>& v,
             std::uint64_t max_size = std::numeric_limits<std::uint32_t>::max()) {
        static_assert(std::is_trivially_copyable_v<T>, "vec needs trivially copyable data");
        const auto n = pod<std::uint64_t>();
        if (n > max_size) throw CheckpointFormatError("checkpoint is corrupted (vector size " + std::to_string(n) + ")");
        v.resize(static_cast<std::size_t>(n));
        if (n > 0) read(v.data(), static_cast<std::size_t>(n) * sizeof(T));
    }

    /// Checks that the payload ends here and that its checksums match.
    void expect_end();

    /// Reads only the JSON manifest of `path` (cheap).
    static std::string read_manifest(const std::string& path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace baysor
