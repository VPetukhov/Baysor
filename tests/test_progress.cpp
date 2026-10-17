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

}  // namespace
