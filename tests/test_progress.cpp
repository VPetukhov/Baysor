// Tests for the interactive progress bar and its log guard
// (include/baysor/utils/progress.h, src/utils/progress.cpp).

#include <gtest/gtest.h>

#include "baysor/utils/progress.h"

#include "test_cov_helpers.h"

#include <memory>
#include <string>

#include <spdlog/spdlog.h>

namespace {

// The rendered line carries the stage name, the k/N counter, the percent, the
// elapsed time, the ETA while running and the extra stage values.
TEST(Progress, FormatBarHasStageCountsStatsAndEta) {
    const std::string line = baysor::progress::format_bar(
        "Segmentation", 50, 200, 12.0, "cells=7 noise=3.1%");

    EXPECT_NE(line.find("Segmentation"), std::string::npos) << line;
    EXPECT_NE(line.find("50/200"), std::string::npos) << line;
    EXPECT_NE(line.find("25.0%"), std::string::npos) << line;
    EXPECT_NE(line.find("00:12"), std::string::npos) << line;
    EXPECT_NE(line.find("cells=7 noise=3.1%"), std::string::npos) << line;
    EXPECT_NE(line.find("<"), std::string::npos) << line;  // ETA separator
    EXPECT_NE(line.find("["), std::string::npos) << line;  // bar brackets
}

// A finished bar shows a full bar and no ETA.
TEST(Progress, FormatBarCompletedIsFullAndHasNoEta) {
    const std::string line =
        baysor::progress::format_bar("Segmentation", 200, 200, 40.0, "");

    EXPECT_NE(line.find("200/200"), std::string::npos) << line;
    EXPECT_NE(line.find("100.0%"), std::string::npos) << line;
    EXPECT_NE(line.find("[====================]"), std::string::npos) << line;
    EXPECT_EQ(line.find("<"), std::string::npos) << line;
}

// Before the first iteration there is no meaningful ETA yet.
TEST(Progress, FormatBarBeforeFirstIterationHasNoEta) {
    const std::string line =
        baysor::progress::format_bar("Segmentation", 0, 500, 0.0, "");

    EXPECT_NE(line.find("0/500"), std::string::npos) << line;
    EXPECT_NE(line.find("0.0%"), std::string::npos) << line;
    EXPECT_EQ(line.find("<"), std::string::npos) << line;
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

// A bar must be usable and destructible regardless of whether the test
// process has a terminal on stderr (interactive) or not.
TEST(Progress, BarLifecycleDoesNotThrow) {
    EXPECT_NO_THROW({
        baysor::progress::Bar bar("Segmentation", 5);
        bar.set_values("cells=1 noise=2.0%");
        bar.update(1);
        bar.finish(5, "cells=2 noise=1.0%");
    });
}

// A resumed stage starts with `initial` iterations done: the ETA uses the
// rate of this run only (here 10 iterations in 10 s, 80 left -> 01:20).
TEST(Progress, FormatBarEtaOfAResumedStage) {
    const std::string fresh = baysor::progress::format_bar("Segmentation", 20, 100, 10.0, "");
    EXPECT_NE(fresh.find("<00:40"), std::string::npos) << fresh;
    const std::string resumed = baysor::progress::format_bar("Segmentation", 20, 100, 10.0, "", 10);
    EXPECT_NE(resumed.find("20/100"), std::string::npos) << resumed;
    EXPECT_NE(resumed.find("<01:20"), std::string::npos) << resumed;
    // Nothing done in this run yet: no ETA.
    const std::string start = baysor::progress::format_bar("Segmentation", 10, 100, 1.0, "", 10);
    EXPECT_EQ(start.find('<'), std::string::npos) << start;
}

// The destructor of an unfinished bar (a stage stopped by an exception, e.g.
// an interrupted run) does not log the stage summary.
TEST(Progress, UnfinishedBarDoesNotLogASummary) {
    auto capture = std::make_shared<baysor_test::CapturingSink>();
    auto logger = std::make_shared<spdlog::logger>("progress-abort-test", capture);
    auto previous = spdlog::default_logger();
    spdlog::set_default_logger(logger);
    {
        baysor::progress::Bar bar("Segmentation", 5, 2);
        bar.update(3);
    }
    {
        baysor::progress::Bar bar("Segmentation", 5);
        bar.finish(5);
    }
    spdlog::set_default_logger(previous);
    const std::string text = capture->data();
    EXPECT_NE(text.find("Segmentation finished: 5/5"), std::string::npos) << text;
    EXPECT_EQ(text.find("finished: 3/5"), std::string::npos) << text;
}

}  // namespace
