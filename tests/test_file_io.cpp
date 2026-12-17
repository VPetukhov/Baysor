// Atomic, checked file writes of utils/file_io.h: outputs and scratch replace
// their files through a temporary file and leave the old file intact on a
// failed or short write.
#include <gtest/gtest.h>

#include "baysor/utils/file_io.h"

#include "test_cov_helpers.h"

#include <csignal>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;
using baysor_test::read_text_file;
using baysor_test::TempDir;

// Writes `bytes` bytes through write_text_file_atomically in a child process
// whose file-size limit is `limit` bytes (SIGXFSZ ignored, so writes past the
// limit fail like on a full disk). Returns the child's exit status: 0 = the
// write succeeded, 1 = it threw an error that names `path`, 2 = other.
int write_with_file_size_limit(const std::string& path, std::size_t bytes, rlim_t limit) {
    const pid_t pid = fork();
    if (pid == 0) {
        std::signal(SIGXFSZ, SIG_IGN);
        rlimit rl{limit, limit};
        setrlimit(RLIMIT_FSIZE, &rl);
        try {
            baysor::write_text_file_atomically(path, std::string(bytes, 'x'));
        } catch (const std::runtime_error& e) {
            _exit(std::string(e.what()).find("Could not write '" + path + "'") != std::string::npos ? 1 : 2);
        } catch (...) {
            _exit(2);
        }
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

}  // namespace

TEST(FileIo, AtomicWriteKeepsTheOldFileOnFailure) {
    TempDir tmp("io_atomic");
    const std::string path = tmp.file("out.txt");
    baysor::write_text_file_atomically(path, "first");
    EXPECT_EQ(read_text_file(path), "first");
    baysor::write_text_file_atomically(path, "second");
    EXPECT_EQ(read_text_file(path), "second");

    try {
        baysor::write_file_atomically(path, [](const std::string& tmp_path) {
            std::ofstream(tmp_path) << "partial";
            throw std::runtime_error("boom");
        });
        FAIL() << "expected an exception";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("Could not write '" + path + "': boom"), std::string::npos)
            << e.what();
    }
    EXPECT_EQ(read_text_file(path), "second");
    EXPECT_FALSE(fs::exists(path + ".tmp"));

    // A writer that creates no file leaves the target alone.
    baysor::write_file_atomically(path, [](const std::string&) {});
    EXPECT_EQ(read_text_file(path), "second");

    // The target is a directory: the rename fails and names the file.
    fs::create_directories(tmp.path / "dir.txt");
    EXPECT_THROW(baysor::write_text_file_atomically(tmp.file("dir.txt"), "x"), std::runtime_error);
    EXPECT_FALSE(fs::exists(tmp.file("dir.txt") + ".tmp"));
}

TEST(FileIo, FullDiskWriteFailsAndKeepsTheOldFile) {
    TempDir tmp("io_full");
    const std::string path = tmp.file("big.txt");
    baysor::write_text_file_atomically(path, "old");
    EXPECT_EQ(write_with_file_size_limit(path, 1000, 1 << 20), 0);
    EXPECT_EQ(fs::file_size(path), 1000u);
    EXPECT_EQ(write_with_file_size_limit(path, 1 << 20, 4096), 1);
    EXPECT_EQ(fs::file_size(path), 1000u);
    EXPECT_FALSE(fs::exists(path + ".tmp"));
}
