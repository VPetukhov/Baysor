// Tests for the interactive progress bar and its log guard
// (include/baysor/utils/progress.h, src/utils/progress.cpp).

#include <gtest/gtest.h>

#include "baysor/utils/progress.h"

#include "test_cov_helpers.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <spdlog/spdlog.h>

#ifdef __linux__
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace {

// The rendered line carries the stage name, the k/N counter, the percent, the
// elapsed time, the ETA while running and the extra stage values. A finished
// bar is full and has no ETA; before the first iteration and at the start of
// a resumed stage the rate is unknown. A resumed stage starts with `initial`
// iterations done: the ETA uses the rate of this run only (here 10
// iterations in 10 s, 80 left -> 01:20).
TEST(Progress, FormatBarHasStageCountsStatsAndEta) {
    const struct {
        const char* name;
        int done, total, initial;
        double elapsed;
        const char* values;
        std::vector<const char*> present;
        std::vector<const char*> absent;
    } cases[] = {
        {"running", 50, 200, 0, 12.0, "cells=7 noise=3.1%",
         {"Segmentation", "50/200", "25.0%", "00:12", "cells=7 noise=3.1%", "<", "["}, {}},
        {"completed", 200, 200, 0, 40.0, "", {"200/200", "100.0%", "[====================]"}, {"<"}},
        {"before the first iteration", 0, 500, 0, 0.0, "", {"0/500", "0.0%"}, {"<"}},
        {"resumed", 20, 100, 10, 10.0, "", {"20/100", "<01:20"}, {}},
        {"fresh at the same iteration", 20, 100, 0, 10.0, "", {"<00:40"}, {}},
        {"nothing done in this run yet", 10, 100, 10, 1.0, "", {"10/100"}, {"<"}},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        const std::string line =
            baysor::progress::format_bar("Segmentation", c.done, c.total, c.elapsed, c.values,
                                         c.initial);
        for (const char* part : c.present) EXPECT_NE(line.find(part), std::string::npos) << line;
        for (const char* part : c.absent) EXPECT_EQ(line.find(part), std::string::npos) << line;
    }
}

// The guard sink must forward messages unchanged to the wrapped sink.
TEST(Progress, GuardSinkForwardsLogMessages) {
    auto capture = std::make_shared<baysor_test::CapturingSink>();
    auto guarded = baysor::progress::guard_sink(capture);
    auto logger = std::make_shared<spdlog::logger>("progress-guard-test", guarded);
    logger->set_level(spdlog::level::info);

    logger->info("forwarded {} message", 42);
    logger->flush();

    EXPECT_NE(capture->data().find("forwarded 42 message"), std::string::npos)
        << capture->data();
}

// The stdout sink carries info and below only: warnings and errors are
// written by the stderr sink, so a terminal shows every message once. Without
// this filter each error was printed twice (once per stream).
TEST(Progress, MaxLevelSinkKeepsWarningsOffTheStdoutSink) {
    auto capture = std::make_shared<baysor_test::CapturingSink>();
    auto filtered = baysor::progress::max_level_sink(capture, spdlog::level::info);
    auto logger = std::make_shared<spdlog::logger>("progress-level-test", filtered);
    logger->set_level(spdlog::level::trace);

    logger->info("an info line");
    logger->warn("a warning");
    logger->error("an error");
    logger->debug("a debug line");
    logger->flush();

    EXPECT_NE(capture->data().find("an info line"), std::string::npos) << capture->data();
    EXPECT_NE(capture->data().find("a debug line"), std::string::npos) << capture->data();
    EXPECT_EQ(capture->data().find("a warning"), std::string::npos) << capture->data();
    EXPECT_EQ(capture->data().find("an error"), std::string::npos) << capture->data();
    // Exactly one occurrence of the info line: nothing is duplicated.
    EXPECT_EQ(capture->data().find("an info line", capture->data().find("an info line") + 1),
              std::string::npos);
}

// The destructor of an unfinished bar (a stage stopped by an exception, e.g.
// an interrupted run) does not log the stage summary.
TEST(Progress, UnfinishedBarDoesNotLogASummary) {
    auto capture = std::make_shared<baysor_test::CapturingSink>();
    {
        baysor_test::LoggerGuard guard(capture);
        {
            baysor::progress::Bar bar("Segmentation", 5, 2);
            bar.update(3);
        }
        {
            baysor::progress::Bar bar("Segmentation", 5);
            bar.finish(5);
        }
    }
    const std::string text = capture->data();
    EXPECT_NE(text.find("Segmentation finished: 5/5"), std::string::npos) << text;
    EXPECT_EQ(text.find("finished: 3/5"), std::string::npos) << text;
}

#ifdef __linux__
// Child part of LogFromAnotherThreadDuringBarUpdates, with stderr on a
// terminal: the main thread updates an interactive bar while another thread
// logs, and every log line redraws the bar from the logging thread.
void update_bar_while_another_thread_logs() {
    ASSERT_TRUE(baysor::progress::interactive());
    auto capture = std::make_shared<baysor_test::CapturingSink>();
    auto logger = std::make_shared<spdlog::logger>("progress-race",
                                                   baysor::progress::guard_sink(capture));
    spdlog::set_default_logger(logger);
    std::atomic<bool> done{false};
    std::atomic<int> n_logged{0};
    {
        // 2,000 updates (TESTB3-5): the race needs overlap between the two
        // threads, not volume; the logger runs for as long as the loop.
        baysor::progress::Bar bar("Race", 2000);
        std::thread other([&] {
            while (!done) logger->info("line {}", n_logged++);
        });
        while (n_logged == 0) std::this_thread::yield();
        for (int i = 0; i < 2000; ++i) {
            // Longer than the small-string buffer: a torn copy shows up as a
            // value of mixed letters or a wrong length.
            bar.set_values("v=" + std::string(static_cast<std::size_t>(16 + i % 64),
                                              static_cast<char>('a' + i % 26)));
            bar.update(i);
        }
        done = true;
        other.join();
        bar.finish(2000);
    }
    const std::string text = capture->data();
    EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), n_logged + 1);
    EXPECT_NE(text.find("Race finished: 2000/2000"), std::string::npos);
}
#endif

// A log line from another thread redraws the bar while the main thread
// updates it (the signal thread and logging do this). Runs this
// test binary again with stderr on a pseudo-terminal, so that the bar is
// interactive, and checks every frame it drew.
TEST(Progress, LogFromAnotherThreadDuringBarUpdates) {
#ifndef __linux__
    GTEST_SKIP() << "needs /proc/self/exe and a pseudo-terminal";
#else
    if (std::getenv("BAYSOR_TEST_PROGRESS_CHILD") != nullptr) {
        update_bar_while_another_thread_logs();
        return;
    }
    const int master = posix_openpt(O_RDWR | O_NOCTTY);
    ASSERT_GE(master, 0);
    ASSERT_EQ(grantpt(master), 0);
    ASSERT_EQ(unlockpt(master), 0);
    // Opened before the fork: the child holds the terminal from its start, so
    // reading the master ends (EIO) exactly when the child exits.
    const int slave = open(ptsname(master), O_RDWR | O_NOCTTY);
    ASSERT_GE(slave, 0);

    std::vector<std::string> env_strings = {"BAYSOR_TEST_PROGRESS_CHILD=1"};
    for (char** e = environ; *e != nullptr; ++e) {
        if (std::string(*e).rfind("BAYSOR_NO_PROGRESS=", 0) != 0) env_strings.emplace_back(*e);
    }
    std::vector<char*> envp;
    for (auto& e : env_strings) envp.push_back(e.data());
    envp.push_back(nullptr);
    std::string exe = "/proc/self/exe";
    std::string filter = "--gtest_filter=Progress.LogFromAnotherThreadDuringBarUpdates";
    char* argv[] = {exe.data(), filter.data(), nullptr};

    const pid_t pid = fork();
    if (pid == 0) {
        dup2(slave, STDOUT_FILENO);
        dup2(slave, STDERR_FILENO);
        close(slave);
        close(master);
        execve(exe.c_str(), argv, envp.data());
        _exit(127);
    }
    close(slave);
    ASSERT_GT(pid, 0);

    std::string out;
    char buf[65536];
    while (true) {
        pollfd p{master, POLLIN, 0};
        if (poll(&p, 1, 120000) <= 0) {
            kill(pid, SIGKILL);
            ADD_FAILURE() << "the child did not finish";
            break;
        }
        const ssize_t n = read(master, buf, sizeof(buf));
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
    }
    close(master);
    int status = 0;
    waitpid(pid, &status, 0);
    ASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << out.substr(0, 4000);

    // Frames are separated by '\r'; the value after "v=" is one letter repeated
    // 16..79 times, followed by the padding of a shorter frame.
    int n_frames = 0;
    std::size_t begin = 0;
    while (begin < out.size()) {
        std::size_t end = out.find_first_of("\r\n", begin);
        if (end == std::string::npos) end = out.size();
        const std::string frame = out.substr(begin, end - begin);
        begin = end + 1;
        const auto v = frame.find(" v=");
        if (frame.rfind("Race [", 0) != 0 || v == std::string::npos) continue;
        std::string value = frame.substr(v + 3);
        value.erase(value.find_last_not_of(' ') + 1);
        const bool valid = value.size() >= 16 && value.size() < 80 &&
                           std::all_of(value.begin(), value.end(),
                                       [&](char c) { return c == value[0] && c >= 'a' && c <= 'z'; });
        EXPECT_TRUE(valid) << frame;
        ++n_frames;
    }
    EXPECT_GT(n_frames, 0) << out.substr(0, 4000);
#endif
}

}  // namespace
