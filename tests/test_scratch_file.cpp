// The one scratch-file layer (utils/scratch_file.h): every kind has a unique
// magic and the 16-byte prefix, a file of each binary kind round-trips, a file
// of another build is refused with the one message, and remove_scratch_files()
// removes every kind (and its uncommitted .tmp files).
#include <gtest/gtest.h>

#include "baysor/utils/scratch_file.h"

#include "test_cov_helpers.h"

#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#ifdef __linux__
#include <iterator>
#endif

namespace {

using namespace baysor;

int kind_id(ScratchKind kind) {
    // A per-kind id distinct across the enum (TESTA3-11: the old hash made
    // the file names unreadable).
    return static_cast<int>(kind) + 1;
}

}  // namespace

TEST(ScratchFile, EveryKindHasItsOwnMagicAndRoundTrips) {
    baysor_test::TempDir tmp("scratch_kinds");
    std::set<std::string> magics;
    std::set<std::string> paths;
    for (std::size_t i = 0; i < static_cast<std::size_t>(ScratchKind::Count); ++i) {
        const ScratchKind kind = static_cast<ScratchKind>(i);
        const ScratchKindInfo& info = scratch_kind_info(kind);
        const int id = kind_id(kind);
        const std::string path = scratch_path(tmp.path.string(), kind, id);
        EXPECT_TRUE(paths.insert(path).second) << path;
        EXPECT_FALSE(info.what == nullptr || *info.what == '\0');
        if (info.magic == nullptr) {
            EXPECT_FALSE(scratch_file_name(kind, id).empty());
            continue;
        }
        // One magic per binary kind.
        const ScratchPrefix prefix = make_scratch_prefix(kind);
        const std::string magic(prefix.magic, sizeof(prefix.magic));
        EXPECT_TRUE(magics.insert(magic).second) << info.what;
        EXPECT_EQ(prefix.version, kScratchVersion);
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        {
            ScratchWriter out(path, 64);
            out.prefix(kind);
            out.put<std::uint64_t>(0x0123456789abcdefULL);
            out.commit();
        }
        {
            ScratchReader in(path);
            in.prefix(kind);
            EXPECT_EQ(in.get<std::uint64_t>("a round-trip value"), 0x0123456789abcdefULL);
            in.expect_end("the value");
        }
    }
}

TEST(ScratchFile, AnotherBuildIsRefusedWithOneMessage) {
    baysor_test::TempDir tmp("scratch_version");
    for (ScratchKind kind : {ScratchKind::ChunkSeg, ScratchKind::ChunkReport,
                             ScratchKind::ChunkMrfFitGraph, ScratchKind::ChunkNbr}) {
        const std::string path = tmp.file("chunk-1" + std::string(scratch_kind_info(kind).suffix));
        {
            ScratchWriter out(path, 0);
            out.prefix(kind);
            out.put<std::uint64_t>(7);
            out.commit();
        }
        {
            std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
            ASSERT_TRUE(f);
            const std::int32_t old_version = kScratchVersion + 1;
            f.seekp(12);
            f.write(reinterpret_cast<const char*>(&old_version), sizeof(old_version));
            ASSERT_TRUE(f);
        }
        ScratchReader in(path);
        try {
            in.prefix(kind);
            FAIL() << "another version accepted for " << scratch_kind_info(kind).what;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("was written by another build; run without --resume"),
                      std::string::npos)
                << e.what();
        }
        {
            ScratchKind foreign = ScratchKind::ChunkSeg;
            if (foreign == kind) foreign = ScratchKind::ChunkReport;
            if (scratch_kind_info(foreign).magic != nullptr &&
                std::string(scratch_kind_info(foreign).magic) ==
                    std::string(scratch_kind_info(kind).magic)) {
                foreign = ScratchKind::ChunkNbr;
            }
            ScratchReader other(path);
            try {
                other.prefix(foreign);
                FAIL() << "a foreign kind accepted";
            } catch (const std::runtime_error& e) {
                EXPECT_NE(std::string(e.what()).find("is not a"), std::string::npos) << e.what();
            }
        }
    }
}

TEST(ScratchFile, WriterChecksTheSizeAndLeavesNoTemporary) {
    baysor_test::TempDir tmp("scratch_size");
    const std::string path = tmp.file("chunk-1.seg");
    try {
        ScratchWriter out(path, 0);
        out.prefix(ScratchKind::ChunkSeg);
        out.put<std::uint64_t>(1);
        out.set_expected_bytes(17);
        out.commit();
        FAIL() << "a short file committed";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("bytes, expected"), std::string::npos) << e.what();
    }
    EXPECT_FALSE(std::filesystem::exists(path));
    EXPECT_FALSE(std::filesystem::exists(path + ".tmp"));
}

TEST(ScratchFile, RemoveScratchRemovesEveryKindAndTemporary) {
    baysor_test::TempDir tmp("scratch_remove");
    const std::string dir = tmp.path.string();
    for (std::size_t i = 0; i < static_cast<std::size_t>(ScratchKind::Count); ++i) {
        const ScratchKind kind = static_cast<ScratchKind>(i);
        const std::string path = scratch_path(dir, kind, kind_id(kind));
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        std::ofstream(path, std::ios::binary) << "x";
        std::ofstream(path + ".tmp", std::ios::binary) << "x";
    }
    std::ofstream(std::filesystem::path(dir) / "notes.txt") << "not scratch";
    remove_scratch_files(dir, kScratchAll);
    for (std::size_t i = 0; i < static_cast<std::size_t>(ScratchKind::Count); ++i) {
        const ScratchKind kind = static_cast<ScratchKind>(i);
        const std::string path = scratch_path(dir, kind, kind_id(kind));
        EXPECT_FALSE(std::filesystem::exists(path)) << scratch_kind_info(kind).what;
        EXPECT_FALSE(std::filesystem::exists(path + ".tmp")) << scratch_kind_info(kind).what;
    }
    EXPECT_FALSE(std::filesystem::exists(std::filesystem::path(dir) / "final"));
    EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(dir) / "notes.txt"));
}

#ifdef __linux__
// A scratch reader whose prefix is refused (truncated, foreign kind or another
// build) closes its file when it goes out of scope.
TEST(ScratchFile, RefusedReadClosesTheFile) {
    baysor_test::TempDir tmp("scratch_fd");
    const std::string path = tmp.write("text.bin", "hello world, this is not a scratch file");
    auto open_files = [] {
        return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                             std::filesystem::directory_iterator{});
    };
    const auto before = open_files();
    for (int i = 0; i < 10; ++i) {
        try {
            ScratchReader in(path);
            in.prefix(ScratchKind::ChunkSeg);
            FAIL() << "a foreign file accepted";
        } catch (const std::runtime_error&) {
        }
    }
    EXPECT_EQ(open_files(), before);
}
#endif
