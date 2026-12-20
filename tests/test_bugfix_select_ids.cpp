// BUG-1 / GEOM3-1: select_ids_uniformly divided by (n - 1) == 0 and read out
// of bounds when asked for n <= 1 centers. It now returns no center for n <= 0
// and the single molecule for n == 1 (Julia's range(1, len, length=1) is [1]).

#include <gtest/gtest.h>

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "baysor/processing/data_processing/initialization.h"

#include "test_cov_helpers.h"

namespace {

// Distinct coordinate sums, so the sort is deterministic.
Eigen::MatrixXd make_positions_2d(int n) {
    Eigen::MatrixXd pos(2, n);
    for (int i = 0; i < n; ++i) {
        pos(0, i) = static_cast<double>(i);
        pos(1, i) = static_cast<double>((i * 7) % 5);
    }
    return pos;
}

}  // namespace

TEST(Bug1_SelectIds, ApiZeroOrOneCenterDoesNotThrow) {
    // n_clusters = 0 is what tiny datasets infer (div(n, m) * 2); n_clusters = 1
    // is an explicit --n-cells-init 1. Both are accepted now: zero centers
    // keep the old empty-centre state and one center is that single molecule.
    const Eigen::MatrixXd pos = make_positions_2d(6);
    auto zero = baysor::cell_centers_uniformly<2>(pos, /*n_clusters=*/0,
                                                  /*confidences=*/nullptr,
                                                  /*scale=*/1.0);
    EXPECT_EQ(zero.centers.rows(), 0);
    EXPECT_EQ(zero.centers.cols(), 2);
    ASSERT_EQ(zero.assignment.size(), 6u);
    for (int a : zero.assignment) EXPECT_EQ(a, 1);

    auto one = baysor::cell_centers_uniformly<2>(pos, /*n_clusters=*/1,
                                                 /*confidences=*/nullptr,
                                                 /*scale=*/1.0);
    EXPECT_EQ(one.centers.rows(), 1);
    EXPECT_EQ(one.centers.cols(), 2);
    EXPECT_EQ(one.centers.rows(), 1);
    ASSERT_EQ(one.assignment.size(), 6u);
    for (int a : one.assignment) EXPECT_EQ(a, 1);
}

TEST(Bug1_SelectIds, SingleHighConfidenceMoleculeYieldsSingleCenter) {
    // n >= 2 requested, but only one molecule clears the 0.25 confidence
    // threshold: the clamp drops n to 1 and Julia returns that single id.
    Eigen::MatrixXd pos = make_positions_2d(5);
    std::vector<double> confidences(5, 0.1);
    confidences[0] = 0.95;

    auto init = baysor::cell_centers_uniformly<2>(pos, /*n_clusters=*/3,
                                                  &confidences, /*scale=*/1.0);

    ASSERT_EQ(init.centers.rows(), 1);
    ASSERT_EQ(init.centers.cols(), 2);
    EXPECT_DOUBLE_EQ(init.centers(0, 0), pos(0, 0));
    EXPECT_DOUBLE_EQ(init.centers(0, 1), pos(1, 0));
    ASSERT_EQ(init.assignment.size(), 5u);
    for (int a : init.assignment) EXPECT_EQ(a, 1);
    EXPECT_EQ(init.centers.rows(), 1);
}

#if !defined(_WIN32) && defined(BAYSOR_CLI_PATH)

TEST(Bug1_Cli, AtMostOneInitialCellExitsCleanly) {
    baysor_test::TempDir tmp("bug1_cli");
    std::ostringstream csv;
    csv << "x,y,gene\n";
    const double xs[10] = {1.0, 1.5, 2.0, 2.5, 10.0, 10.5, 11.0, 11.5, 20.0, 20.5};
    const double ys[10] = {1.0, 1.2, 1.0, 1.4, 10.0, 10.2, 10.0, 10.4, 20.0, 20.2};
    for (int i = 0; i < 10; ++i) {
        csv << xs[i] << "," << ys[i] << "," << (i % 2 ? "GeneB" : "GeneA") << "\n";
    }
    const std::string path = baysor_test::cli::write_text(tmp, "tiny.csv", csv.str());

    // 10 molecules with -m 100 infer n_cells_init = div(10, 100) * 2 = 0; the
    // second run asks for one cell. Both used to crash (exit 139 in release,
    // 134 with debug assertions); now both run cleanly (GEOM3-1).
    for (const std::string args : {"-m 100 -s 2.5", "-m 10 -s 2.5 --n-cells-init 1"}) {
        auto r = baysor_test::cli::run_cli(
            tmp, "run '" + path + "' " + args + " -o '" + (tmp.path / "seg").string() + "'");

        EXPECT_EQ(r.exit_code, 0) << args << ": expected a clean run, not a crash"
                                  << "\n--- stdout ---\n" << r.out
                                  << "\n--- stderr ---\n" << r.err;
        EXPECT_EQ(r.err.find("n must be > 1"), std::string::npos)
            << args << "\n--- stderr ---\n" << r.err;
    }
}

#else

TEST(Bug1_Cli, RequiresPosixAndCliPath) {
    GTEST_SKIP() << "requires POSIX and BAYSOR_CLI_PATH";
}

#endif
