#pragma once

// Low-level file I/O for outputs and scratch: atomic replacement of files,
// checked stream writes and a fast 64-bit hash for input fingerprints.

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace baysor {

/// Writes `path` through the temporary file `<path>.tmp`: `write(tmp_path)`
/// creates and fills the temporary file, which then replaces `path` by a
/// rename. If `write` throws, the temporary file is removed and a
/// std::runtime_error naming `path` is thrown; `path` is not touched. If
/// `write` creates no file (e.g. nothing to write), nothing happens.
void write_file_atomically(const std::string& path,
                           const std::function<void(const std::string& tmp_path)>& write);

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

} // namespace baysor
