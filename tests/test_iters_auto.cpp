// `--iters auto`: option parsing, the config key, the parameter dump and the
// CLI behaviour (the stop equals a fixed --iters run, resume after SIGTERM).
// The plateau rule and the loop are covered in test_bmm_history.cpp and
// test_checkpoints.cpp.

#include <gtest/gtest.h>

#include "baysor/utils/options.h"
#include "test_cov_helpers.h"

#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

namespace {

namespace fs = std::filesystem;
using baysor_test::TempDir;

baysor::SegmentationOptions parsed(const std::string& spec) {
    baysor::SegmentationOptions s;
    baysor::parse_iters_spec(spec, s);
    return s;
}

}  // namespace

TEST(ItersAuto, ParsesNumbersAutoAndCaps) {
    auto s = parsed("300");
    EXPECT_EQ(s.iters, 300);
    EXPECT_FALSE(s.iters_auto);
    s = parsed("auto");
    EXPECT_EQ(s.iters, 500);
    EXPECT_TRUE(s.iters_auto);
    s = parsed("AUTO:800");
    EXPECT_EQ(s.iters, 800);
    EXPECT_TRUE(s.iters_auto);
    EXPECT_EQ(baysor::iters_spec_string(s), "auto:800");
    EXPECT_EQ(baysor::iters_spec_string(parsed("auto")), "auto");
    EXPECT_EQ(baysor::iters_spec_string(parsed("auto:500")), "auto");
    EXPECT_EQ(baysor::iters_spec_string(parsed("120")), "120");
    // A later number switches auto off again (config, then CLI).
    baysor::SegmentationOptions both;
    baysor::parse_iters_spec("auto:900", both);
    baysor::parse_iters_spec("200", both);
    EXPECT_FALSE(both.iters_auto);
    EXPECT_EQ(both.iters, 200);

    for (const char* bad : {"", "0", "-5", "abc", "auto:", "auto:0", "auto:x", "auto300", "12.5", "99999999999"}) {
        EXPECT_THROW(parsed(bad), std::invalid_argument) << bad;
    }
}

TEST(ItersAuto, ConfigKeyAndParameterDump) {
    TempDir dir("iters_auto_cfg");
    auto opts = baysor::load_config(dir.write("a.toml", "[segmentation]\niters = \"auto:700\"\n"));
    EXPECT_TRUE(opts.segmentation.iters_auto);
    EXPECT_EQ(opts.segmentation.iters, 700);
    opts = baysor::load_config(dir.write("b.toml", "[segmentation]\niters = \"auto\"\n"));
    EXPECT_TRUE(opts.segmentation.iters_auto);
    EXPECT_EQ(opts.segmentation.iters, 500);
    opts = baysor::load_config(dir.write("c.toml", "[segmentation]\niters = 250\n"));
    EXPECT_FALSE(opts.segmentation.iters_auto);
    EXPECT_EQ(opts.segmentation.iters, 250);
    opts = baysor::load_config(dir.write("upper.toml", "[segmentation]\niters = \"AuTo:321\"\n"));
    EXPECT_TRUE(opts.segmentation.iters_auto);
    EXPECT_EQ(opts.segmentation.iters, 321);
    for (const char* value : {"0", "-1", "\"auto:0\"", "\"auto:\""}) {
        EXPECT_THROW(baysor::load_config(dir.write("invalid.toml", std::string("[segmentation]\niters = ") + value)),
                     std::runtime_error) << value;
    }
    EXPECT_THROW_MSG(baysor::load_config(dir.write("d.toml", "[segmentation]\niters = \"auto:many\"\n")),
                     std::runtime_error,
                     "Invalid value 'auto:many' for config key 'iters': expected an integer, \"auto\" or \"auto:N\"");

    // Omitted keys keep the new automatic default, including when the
    // segmentation section exists; dumps preserve auto vs fixed semantics.
    for (const auto& config : {std::string(), std::string("[segmentation]\nscale = 3\n")}) {
        const auto defaults = baysor::load_config(dir.write("defaults.toml", config));
        EXPECT_TRUE(defaults.segmentation.iters_auto);
        EXPECT_EQ(defaults.segmentation.iters, 500);
        const auto text = baysor::params_toml_string(defaults, "x");
        EXPECT_NE(text.find("\niters = \"auto\"\n"), std::string::npos);
        EXPECT_EQ(text.find("\ntol ="), std::string::npos);
        const auto roundtrip = baysor::load_config(dir.write("roundtrip.toml", text));
        EXPECT_TRUE(roundtrip.segmentation.iters_auto);
        EXPECT_EQ(roundtrip.segmentation.iters, 500);
    }
    baysor::RunOptions fixed;
    baysor::parse_iters_spec("500", fixed.segmentation);
    const auto fixed_text = baysor::params_toml_string(fixed, "x");
    EXPECT_NE(fixed_text.find("\niters = 500\n"), std::string::npos);
    EXPECT_FALSE(baysor::load_config(dir.write("fixed.toml", fixed_text)).segmentation.iters_auto);
    baysor::RunOptions automatic;
    baysor::parse_iters_spec("auto:650", automatic.segmentation);
    const std::string dumped = baysor::params_toml_string(automatic, "x");
    EXPECT_NE(dumped.find("\niters = \"auto:650\"\n"), std::string::npos) << dumped;
    const auto back = baysor::load_config(dir.write("e.toml", dumped));
    EXPECT_TRUE(back.segmentation.iters_auto);
    EXPECT_EQ(back.segmentation.iters, 650);
}

#if !defined(_WIN32) && defined(BAYSOR_CLI_PATH)

namespace {

struct Cli {
    int exit_code = -1;
    std::string out;
};

Cli run_cli(const TempDir& tmp, const std::string& args, const std::string& env = "") {
    static int counter = 0;
    const fs::path log = tmp.path / ("cli_" + std::to_string(counter++) + ".out");
    const std::string cmd = "env " + env + " '" + std::string(BAYSOR_CLI_PATH) + "' " + args + " > '" +
                            log.string() + "' 2>&1";
    const int status = std::system(cmd.c_str());
    Cli r;
    if (status >= 0 && WIFEXITED(status)) r.exit_code = WEXITSTATUS(status);
    std::ifstream f(log);
    std::stringstream ss;
    ss << f.rdbuf();
    r.out = ss.str();
    return r;
}

// Two dense cells and a sparse background: a few hundred molecules, enough
// for the plateau rule to fire well before the cap.
std::string write_csv(const TempDir& tmp) {
    std::ostringstream s;
    s << "x,y,gene\n";
    unsigned state = 12345;
    auto rnd = [&]() {
        state = state * 1103515245u + 12345u;
        return static_cast<double>((state >> 8) & 0xFFFF) / 65536.0;
    };
    for (int c = 0; c < 6; ++c) {
        const double cx = 10.0 + 14.0 * (c % 3), cy = 10.0 + 14.0 * (c / 3);
        for (int i = 0; i < 70; ++i) {
            s << cx + 6.0 * (rnd() - 0.5) + 2.0 * (rnd() - 0.5) << "," << cy + 6.0 * (rnd() - 0.5)
              << ",G" << (1 + (c % 2) * 2 + (i % 2)) << "\n";
        }
    }
    for (int i = 0; i < 60; ++i) s << 45.0 * rnd() << "," << 32.0 * rnd() << ",G" << (1 + i % 4) << "\n";
    return tmp.write("mols.csv", s.str());
}

std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Result files of two runs; the command line (params dump, run_info.json)
// and the iters line of the dump differ legitimately.
void expect_same_results(const fs::path& a, const fs::path& b) {
    int n = 0;
    for (const auto& e : fs::directory_iterator(a)) {
        if (!e.is_regular_file() || e.path().extension() == ".log") continue;
        const std::string name = e.path().filename().string();
        std::string ta = read_file(e.path()), tb = read_file(b / name);
        if (name.find("params") != std::string::npos || name == "run_info.json") {
            const std::regex cmd("(# CLI params:|\"command\":)[^\n]*"), iters("\niters = [^\n]*");
            ta = std::regex_replace(std::regex_replace(ta, cmd, "$1 X"), iters, "\niters = X");
            tb = std::regex_replace(std::regex_replace(tb, cmd, "$1 X"), iters, "\niters = X");
        }
        EXPECT_TRUE(ta == tb) << name << " differs between " << a << " and " << b;
        ++n;
    }
    EXPECT_GT(n, 3);
}

int plateau_iteration(const std::string& out) {
    std::smatch m;
    if (!std::regex_search(out, m, std::regex("Plateau reached at iteration ([0-9]+)"))) return 0;
    return std::stoi(m[1]);
}

}  // namespace

TEST(ItersAutoCli, RejectsBadValuesAndTheTolerance) {
    TempDir tmp("iters_auto_cli_bad");
    const std::string csv = write_csv(tmp);
    const std::string base = "run '" + csv + "' -s 3 -m 10 --n-clusters 1 -o '" + (tmp.path / "o").string() + "'";
    const auto bad = run_cli(tmp, base + " --iters soon");
    EXPECT_NE(bad.exit_code, 0);
    EXPECT_NE(bad.out.find("expected a positive number of iterations, 'auto' or 'auto:N'"), std::string::npos)
        << bad.out;
    for (const char* flag : {" --tol 0.1", " --tol=0", " --iters 500 --tol 0.1"}) {
        const auto removed = run_cli(tmp, base + flag);
        EXPECT_NE(removed.exit_code, 0);
        EXPECT_NE(removed.out.find("Removed flag '--tol'"), std::string::npos) << removed.out;
        EXPECT_NE(removed.out.find("--iters auto"), std::string::npos) << removed.out;
        EXPECT_NE(removed.out.find("--iters 500"), std::string::npos) << removed.out;
        EXPECT_NE(removed.out.find("https://kharchenkolab.github.io/Baysor/latest/migrating/#iteration-default"),
                  std::string::npos) << removed.out;
    }
}

TEST(ItersAutoCli, DefaultAndConfigPrecedence) {
    TempDir tmp("iters_default");
    const auto csv = write_csv(tmp);
    const std::string base = "run '" + csv + "' -s 3 -m 10 --n-clusters 1 -t 2 --count-matrix-format tsv";
    const auto automatic = run_cli(tmp, base + " -o '" + (tmp.path / "default").string() + "'");
    ASSERT_EQ(automatic.exit_code, 0) << automatic.out;
    EXPECT_GT(plateau_iteration(automatic.out), 0) << automatic.out;
    EXPECT_NE(automatic.out.find("of at most 500"), std::string::npos) << automatic.out;
    EXPECT_NE(read_file(tmp.path / "default" / "segmentation_params.dump.toml").find("\niters = \"auto\"\n"),
              std::string::npos);
    const auto explicit_auto = run_cli(tmp, base + " --iters auto -o '" + (tmp.path / "auto").string() + "'");
    ASSERT_EQ(explicit_auto.exit_code, 0) << explicit_auto.out;
    expect_same_results(tmp.path / "default", tmp.path / "auto");

    const auto cfg = tmp.write("auto.toml", "[segmentation]\niters = \"auto:300\"\n");
    const auto fixed = run_cli(tmp, base + " -c '" + cfg + "' --iters 500 -o '" + (tmp.path / "fixed").string() + "'");
    ASSERT_EQ(fixed.exit_code, 0) << fixed.out;
    EXPECT_EQ(plateau_iteration(fixed.out), 0);
    EXPECT_NE(fixed.out.find("500 fixed iters"), std::string::npos) << fixed.out;
    EXPECT_NE(read_file(tmp.path / "fixed" / "segmentation_params.dump.toml").find("\niters = 500\n"),
              std::string::npos);
    const auto fixed_cfg = tmp.write("fixed.toml", "[segmentation]\niters = 500\n");
    const auto via_config = run_cli(tmp, base + " -c '" + fixed_cfg + "' -o '" + (tmp.path / "fixed_cfg").string() + "'");
    ASSERT_EQ(via_config.exit_code, 0) << via_config.out;
    expect_same_results(tmp.path / "fixed", tmp.path / "fixed_cfg");
    const auto cli_auto = run_cli(tmp, base + " -c '" + fixed_cfg + "' --iters auto -o '" +
                                 (tmp.path / "cli_auto").string() + "'");
    ASSERT_EQ(cli_auto.exit_code, 0) << cli_auto.out;
    expect_same_results(tmp.path / "default", tmp.path / "cli_auto");

    const auto dry = run_cli(tmp, base + " --dry-run -o '" + (tmp.path / "dry").string() + "'");
    ASSERT_EQ(dry.exit_code, 0) << dry.out;
    EXPECT_NE(dry.out.find("500 iterations (the default auto cap), not the typical plateau stop"),
              std::string::npos) << dry.out;
    EXPECT_FALSE(fs::exists(tmp.path / "dry"));
}

TEST(ItersAutoCli, RemovedConfigKeyWarnsOrFailsStrictly) {
    TempDir tmp("iters_removed_config");
    const auto csv = write_csv(tmp);
    const auto cfg = tmp.write("old.toml", "[segmentation]\ntol = 0.1\n");
    const std::string base = "run '" + csv + "' -s 3 -m 10 -t 2 --dry-run -c '" + cfg + "'";
    const auto warning = run_cli(tmp, base);
    ASSERT_EQ(warning.exit_code, 0) << warning.out;
    EXPECT_NE(warning.out.find("Unknown config key 'tol' in [segmentation]; this key was removed"),
              std::string::npos) << warning.out;
    EXPECT_NE(warning.out.find("iters = \"auto\""), std::string::npos) << warning.out;
    const auto strict = run_cli(tmp, base + " --strict-config");
    EXPECT_EQ(strict.exit_code, 1) << strict.out;
    EXPECT_NE(strict.out.find("this key was removed"), std::string::npos) << strict.out;
}

// The automatic stop at t + 50 equals a fixed run of that many iterations,
// and an auto run interrupted before the plateau, at the plateau and inside
// the vote window resumes to the same result.
TEST(ItersAutoCli, StopEqualsFixedIterationsAndResumes) {
    TempDir tmp("iters_auto_cli");
    const std::string csv = write_csv(tmp);
    auto args = [&](const std::string& out, const std::string& iters, const std::string& extra = "") {
        return "run '" + csv + "' -s 3 -m 10 --n-clusters 1 -t 2 --count-matrix-format tsv --iters " + iters +
               " -o '" + (tmp.path / out).string() + "'" + extra;
    };
    const auto ref = run_cli(tmp, args("auto", "auto:400"));
    ASSERT_EQ(ref.exit_code, 0) << ref.out;
    const int t = plateau_iteration(ref.out);
    ASSERT_GE(t, 150) << ref.out;
    ASSERT_LE(t, 350) << ref.out;
    EXPECT_NE(ref.out.find("stopped after the 50-iteration vote window at iteration " + std::to_string(t + 50) +
                           " of at most 400"),
              std::string::npos)
        << ref.out;
    EXPECT_NE(read_file(tmp.path / "auto" / "segmentation_params.dump.toml").find("\niters = \"auto:400\"\n"),
              std::string::npos);

    const auto fixed = run_cli(tmp, args("fixed", std::to_string(t + 50)));
    ASSERT_EQ(fixed.exit_code, 0) << fixed.out;
    EXPECT_EQ(fixed.out.find("Plateau reached"), std::string::npos);
    expect_same_results(tmp.path / "auto", tmp.path / "fixed");

    // Interrupted (test hook = SIGTERM) before the plateau, at the plateau
    // iteration and inside the vote window. Periodic checkpoints every
    // iteration; inside the window the run exits at once and resumes from
    // the plateau iteration, the last checkpoint.
    const std::pair<int, int> cases[] = {{t - 40, t - 39}, {t, t + 1}, {t + 20, t + 1}};
    int i = 0;
    for (const auto& [stop_at, continue_at] : cases) {
        SCOPED_TRACE("interrupt at " + std::to_string(stop_at));
        const std::string out = "int_" + std::to_string(i++);
        const auto first = run_cli(tmp, args(out, "auto:400", " --checkpoint-interval 0.001s"),
                                   "BAYSOR_TEST_INTERRUPT_AT=bmm:" + std::to_string(stop_at));
        ASSERT_EQ(first.exit_code, 143) << first.out;
        const auto resumed = run_cli(tmp, args(out, "auto:400", " --checkpoint-interval 0.001s --resume"));
        ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
        EXPECT_NE(resumed.out.find("continuing with iteration " + std::to_string(continue_at)), std::string::npos)
            << resumed.out;
        EXPECT_EQ(plateau_iteration(resumed.out), t) << resumed.out;
        expect_same_results(tmp.path / "auto", tmp.path / out);
    }
}

// The report's Summary and Convergence sections name the automatic stop; a
// fixed run's report does not mention it.
TEST(ItersAutoCli, ReportNamesTheStop) {
    TempDir tmp("iters_auto_cli_report");
    const std::string csv = write_csv(tmp);
    auto args = [&](const std::string& out, const std::string& iters) {
        return "run '" + csv + "' -s 3 -m 10 --n-clusters 1 -t 2 -p --iters " + iters + " -o '" +
               (tmp.path / out).string() + "'";
    };
    const auto a = run_cli(tmp, args("auto", "auto:400"));
    ASSERT_EQ(a.exit_code, 0) << a.out;
    const int t = plateau_iteration(a.out);
    ASSERT_GT(t, 0) << a.out;
    const std::string html = read_file(tmp.path / "auto" / "segmentation_report.html");
    const std::string stop = "--iters auto: plateau reached at iteration " + std::to_string(t);
    size_t n = 0;
    for (size_t pos = html.find(stop); pos != std::string::npos; pos = html.find(stop, pos + 1)) ++n;
    EXPECT_EQ(n, 2u) << "expected the stop in the Summary row and the Convergence note";

    const auto f = run_cli(tmp, args("fixed", "120"));
    ASSERT_EQ(f.exit_code, 0) << f.out;
    EXPECT_EQ(read_file(tmp.path / "fixed" / "segmentation_report.html").find("--iters auto"), std::string::npos);
}

#endif
