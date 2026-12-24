// `-m auto` (data_loading/min_molecules.h): the estimate of min_molecules_per_cell
// from the data, its parsing, its place in a run, the dry run, the dump,
// run_info.json, preview/segfree, and the scale/parameter check of an explicit -m.

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "baysor/data_loading/dataset_checks.h"
#include "baysor/data_loading/min_molecules.h"
#include "baysor/data_loading/platform.h"
#include "baysor/utils/general.h"
#include "baysor/utils/options.h"
#include "test_cov_helpers.h"

namespace {

using namespace baysor;
using baysor_test::TempDir;
using baysor_test::read_text_file;
using baysor_test::toml_value;
using baysor_test::cli::run_cli;
namespace fs = std::filesystem;

/// `count` prior segments of `n` molecules with the second-moment radius `r`
/// (var_x + var_y = r^2 / 2).
std::vector<PriorSegmentMoments> segments(int count, double n, double r) {
    return std::vector<PriorSegmentMoments>(static_cast<std::size_t>(count),
                                            PriorSegmentMoments{n, r * r / 2.0});
}

bool has_warning(const MinMoleculesEstimate& e, const std::string& part) {
    for (const auto& w : e.warnings) {
        if (w.find(part) != std::string::npos) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// The rule
// ---------------------------------------------------------------------------

TEST(MinMolecules, ParseSpec) {
    EXPECT_EQ(parse_min_molecules_spec("auto"), kMinMoleculesAuto);
    EXPECT_EQ(parse_min_molecules_spec("AUTO"), kMinMoleculesAuto);
    EXPECT_EQ(parse_min_molecules_spec("50"), 50);
    // 0 and negative numbers reach the "must be positive" check.
    EXPECT_EQ(parse_min_molecules_spec("0"), 0);
    EXPECT_EQ(parse_min_molecules_spec("-3"), 0);
    EXPECT_THROW(parse_min_molecules_spec("abc"), std::invalid_argument);
    EXPECT_THROW(parse_min_molecules_spec("5.5"), std::invalid_argument);
    EXPECT_THROW(parse_min_molecules_spec(""), std::invalid_argument);
    EXPECT_EQ(min_molecules_spec_string(kMinMoleculesAuto), "auto");
    EXPECT_EQ(min_molecules_spec_string(20), "20");
}

TEST(MinMolecules, PriorMethodIsTheMedianOfTheScaledSegments) {
    // 40 segments of 20 molecules and radius 2 at scale 4: N = 20 * (4 / 2)^2 = 80.
    const auto e = estimate_min_molecules(4.0, 70.0, true, true, segments(40, 20, 2.0));
    ASSERT_TRUE(e.computed);
    EXPECT_EQ(e.method, "prior");
    EXPECT_EQ(e.prior_segments, 40);
    EXPECT_NEAR(e.n_prior, 80.0, 1e-9);
    EXPECT_NEAR(e.prior_radius, 2.0, 1e-12);
    EXPECT_NEAR(e.n, 80.0, 1e-9);
    EXPECT_EQ(e.m, 20);
    EXPECT_TRUE(e.warnings.empty());

    // The median of an even number of values is the mean of the two middle ones
    // (numpy): N_i = 10 n_i for n_i = 5..8 -> (60 + 70) / 2.
    std::vector<PriorSegmentMoments> mixed;
    for (int k = 0; k < 40; ++k) mixed.push_back({5.0 + k % 4, 0.1 * 0.1 / 2.0});
    const auto even = estimate_min_molecules(std::sqrt(10.0) * 0.1, 60.0, true, true, mixed);
    EXPECT_NEAR(even.n_prior, 65.0, 1e-9);
}

TEST(MinMolecules, ThirtySegmentRule) {
    // 29 usable segments: the density method.
    auto few = estimate_min_molecules(4.0, 70.0, true, true, segments(29, 20, 2.0));
    EXPECT_EQ(few.method, "density");
    EXPECT_EQ(few.prior_segments, 29);
    EXPECT_NEAR(few.n, 70.0, 1e-12);
    EXPECT_EQ(few.m, 18);  // round(17.5) = 18 (half to even)
    // 30 usable segments: the prior method.
    EXPECT_EQ(estimate_min_molecules(4.0, 70.0, true, true, segments(30, 20, 2.0)).method,
              "prior");
    // A segment below 5 molecules does not count.
    auto list = segments(29, 20, 2.0);
    list.push_back({4.0, 2.0});
    const auto small = estimate_min_molecules(4.0, 70.0, true, true, list);
    EXPECT_EQ(small.method, "density");
    EXPECT_EQ(small.prior_segments, 29);
    list.back().n = 5.0;
    EXPECT_EQ(estimate_min_molecules(4.0, 70.0, true, true, list).method, "prior");
    // No prior: always the density method.
    const auto none = estimate_min_molecules(4.0, 70.0, true, false, segments(40, 20, 2.0));
    EXPECT_EQ(none.method, "density");
    EXPECT_EQ(none.prior_segments, 0);
    // No scale: nothing is estimated.
    EXPECT_FALSE(estimate_min_molecules(0.0, 70.0, true, false, {}).computed);
}

TEST(MinMolecules, RoundingIsHalfToEvenWithAFloorOfTwo) {
    EXPECT_EQ(estimate_min_molecules(1.0, 10.0, true, false, {}).m, 2);   // 2.5 -> 2
    EXPECT_EQ(estimate_min_molecules(1.0, 14.0, true, false, {}).m, 4);   // 3.5 -> 4
    EXPECT_EQ(estimate_min_molecules(1.0, 18.0, true, false, {}).m, 4);   // 4.5 -> 4
    EXPECT_EQ(estimate_min_molecules(1.0, 2.0, true, false, {}).m, 2);    // 0.5 -> 0 -> 2
    EXPECT_EQ(estimate_min_molecules(1.0, 0.0, true, false, {}).m, 2);
    EXPECT_EQ(estimate_min_molecules(1.0, 2574.3, true, false, {}).m, 644);
}

TEST(MinMolecules, WarningsAndTheirThresholds) {
    // The two methods more than 3x apart: 80 against 20 (4x), and 80 against 300.
    EXPECT_TRUE(has_warning(estimate_min_molecules(4.0, 20.0, true, true, segments(40, 20, 2.0)),
                            "differ by more than 3x"));
    EXPECT_TRUE(has_warning(estimate_min_molecules(4.0, 300.0, true, true, segments(40, 20, 2.0)),
                            "differ by more than 3x"));
    // Exactly 3x is not flagged; nor is a density-method estimate (no prior value to compare).
    EXPECT_FALSE(has_warning(estimate_min_molecules(4.0, 80.0 / 3.0 + 1e-9, true, true,
                                                    segments(40, 20, 2.0)),
                             "differ"));
    EXPECT_FALSE(has_warning(estimate_min_molecules(4.0, 240.0, true, true, segments(40, 20, 2.0)),
                             "differ"));
    EXPECT_FALSE(has_warning(estimate_min_molecules(4.0, 20.0, true, true, segments(29, 20, 2.0)),
                             "differ"));

    // Prior segments more than 1.5x the scale: radius 7 at scale 4 (6 is the limit).
    const auto big = estimate_min_molecules(4.0, 30.0, true, true, segments(40, 200, 7.0));
    EXPECT_TRUE(has_warning(big, "more than 1.5x the scale")) << big.warnings.size();
    EXPECT_FALSE(has_warning(estimate_min_molecules(4.0, 80.0, true, true, segments(40, 180, 6.0)),
                             "more than 1.5x the scale"));

    // m < 5: fewer than 20 molecules per cell-sized area; the value is still used.
    const auto sparse = estimate_min_molecules(2.0, 12.0, true, false, {});
    EXPECT_EQ(sparse.m, 3);
    EXPECT_TRUE(has_warning(sparse, "sparse data or a scale that is too small"));
    EXPECT_FALSE(has_warning(estimate_min_molecules(2.0, 20.0, true, false, {}), "sparse"));
    const auto tiny = estimate_min_molecules(2.0, 1.7, true, false, {});
    EXPECT_EQ(tiny.m, 2);
    EXPECT_TRUE(has_warning(tiny, "sparse"));
}

// ---------------------------------------------------------------------------
// The density count
// ---------------------------------------------------------------------------

/// The count the median molecule sees on bins of side sqrt(pi) * scale anchored
/// at 0 and at -side / 2, averaged: the definition, computed directly.
double brute_density(const std::vector<double>& x, const std::vector<double>& y, double scale) {
    const double side = scale * std::sqrt(kPi);
    double sum = 0;
    for (const double off : {0.0, 0.5}) {
        std::map<std::pair<long, long>, std::uint64_t> bins;
        for (std::size_t i = 0; i < x.size(); ++i) {
            ++bins[{static_cast<long>(std::floor(x[i] / side + off)),
                    static_cast<long>(std::floor(y[i] / side + off))}];
        }
        std::vector<std::uint64_t> counts;
        for (const auto& [k, c] : bins) counts.push_back(c);
        std::sort(counts.begin(), counts.end());
        std::uint64_t cum = 0;
        for (const auto c : counts) {
            cum += c;
            if (static_cast<double>(cum) >= 0.5 * static_cast<double>(x.size())) {
                sum += static_cast<double>(c);
                break;
            }
        }
    }
    return sum / 2.0;
}

TEST(MinMolecules, DensityCountMatchesItsDefinition) {
    std::mt19937 rng(11);
    std::normal_distribution<double> jitter(0.0, 2.0);
    std::uniform_real_distribution<double> u(-50.0, 150.0);
    std::vector<double> x, y;
    // Clustered cells, a sparse background, and negative coordinates.
    for (int c = 0; c < 60; ++c) {
        const double cx = u(rng), cy = u(rng);
        const int n = 10 + c % 30;
        for (int k = 0; k < n; ++k) {
            x.push_back(cx + jitter(rng));
            y.push_back(cy + jitter(rng));
        }
    }
    for (int k = 0; k < 300; ++k) {
        x.push_back(u(rng));
        y.push_back(u(rng));
    }
    for (const double scale : {1.7, 3.0, 4.12, 6.5}) {
        const auto e = estimate_min_molecules_of_points(x, y, scale);
        ASSERT_TRUE(e.computed);
        EXPECT_TRUE(e.density_exact);
        EXPECT_EQ(e.method, "density");
        EXPECT_DOUBLE_EQ(e.n_density, brute_density(x, y, scale)) << scale;
    }
    // A coarse grid gives an approximation in molecules per disc of the same area:
    // a uniform field of 1 molecule per unit area holds about pi * scale^2.
    std::vector<double> ux, uy;
    for (int i = 0; i < 400; ++i) {
        for (int j = 0; j < 400; ++j) {
            ux.push_back(i * 0.5 + 0.25);
            uy.push_back(j * 0.5 + 0.25);
        }
    }
    FineGridBuilder coarse(16.0, 1 << 20);
    for (std::size_t i = 0; i < ux.size(); ++i) coarse.add(ux[i], uy[i]);
    const double approx = density_cell_molecules(coarse.finish(), 4.0);
    EXPECT_NEAR(approx, 4.0 * kPi * 16.0, 0.05 * 4.0 * kPi * 16.0);
}

// ---------------------------------------------------------------------------
// Options, the dump and the derived values
// ---------------------------------------------------------------------------

TEST(MinMolecules, ConfigAndDump) {
    TempDir tmp("m_auto_config");
    EXPECT_TRUE(is_auto_min_molecules(RunOptions{}.molecules.min_molecules_per_cell));
    const auto load = [&](const std::string& value) {
        return load_config(tmp.write("c.toml", "[molecules]\nmin_molecules_per_cell = " + value +
                                                    "\n"))
            .molecules.min_molecules_per_cell;
    };
    EXPECT_EQ(load("\"auto\""), kMinMoleculesAuto);
    EXPECT_EQ(load("\"AUTO\""), kMinMoleculesAuto);
    EXPECT_EQ(load("0"), kMinMoleculesAuto);  // "0: the default", as in earlier example configs
    EXPECT_EQ(load("40"), 40);
    EXPECT_EQ(load("-2"), 0);  // refused below
    MoleculeInputOptions negative;
    negative.min_molecules_per_cell = 0;
    EXPECT_THROW(fill_and_check_molecule_input_options(negative), std::runtime_error);

    // Before the estimate the dump says "auto" and reads back as auto.
    RunOptions opts;
    const std::string dump = params_toml_string(opts, "cmd");
    EXPECT_EQ(toml_value(dump, "min_molecules_per_cell"), "\"auto\"") << dump;
    EXPECT_TRUE(is_auto_min_molecules(
        load_config(tmp.write("dump.toml", dump)).molecules.min_molecules_per_cell));
    // An auto run's dump: the estimated value with the estimate as comments.
    opts.molecules.min_molecules_per_cell = 34;
    const std::string resolved = params_toml_string(opts, "cmd", {"-m auto: N = 137", "warning x"});
    EXPECT_NE(resolved.find("# -m auto: N = 137\n# warning x\nmin_molecules_per_cell = 34\n"),
              std::string::npos)
        << resolved;
    EXPECT_EQ(load_config(tmp.write("dump2.toml", resolved)).molecules.min_molecules_per_cell, 34);
}

TEST(MinMolecules, AutoLeavesTheDerivedValuesToTheEstimate) {
    RunOptions opts;
    opts.prior.type = PriorInputType::Column;
    opts.prior.column_name = "cell";
    fill_and_check_molecule_input_options(opts.molecules);
    fill_and_check_prior_input_options(opts.prior, opts.molecules.min_molecules_per_cell);
    EXPECT_EQ(opts.molecules.confidence_nn_id, 0);
    EXPECT_EQ(opts.prior.min_molecules_per_segment, 0);
    // The estimate sets -m and the values derived from it, as an explicit -m would.
    auto e = estimate_min_molecules(4.0, 400.0, true, false, {});
    e.automatic = true;
    apply_min_molecules(opts, e);
    EXPECT_EQ(opts.molecules.min_molecules_per_cell, 100);
    EXPECT_EQ(opts.molecules.confidence_nn_id, default_param_value("confidence_nn_id", 100));
    EXPECT_EQ(opts.molecules.confidence_nn_id, 51);
    EXPECT_EQ(opts.prior.min_molecules_per_segment, 25);
    // Explicit derived values and an explicit -m are kept.
    RunOptions fixed;
    fixed.molecules.confidence_nn_id = 11;
    apply_min_molecules(fixed, e);
    EXPECT_EQ(fixed.molecules.min_molecules_per_cell, 100);
    EXPECT_EQ(fixed.molecules.confidence_nn_id, 11);
    RunOptions given;
    given.molecules.min_molecules_per_cell = 50;
    apply_min_molecules(given, e);
    EXPECT_EQ(given.molecules.min_molecules_per_cell, 50);
}

TEST(MinMolecules, PlatformPresetsLeaveMinMoleculesAuto) {
    const fs::path data = fs::path(BAYSOR_TEST_DATA_DIR) / "platforms";
    for (const auto& [platform, dir] : std::vector<std::pair<Platform, std::string>>{
             {Platform::Xenium, "xenium_2.0.0"}, {Platform::Cosmx, "cosmx_legacy"},
             {Platform::Merscope, "merscope"}}) {
        const auto preset = detect_platform_bundle(platform, (data / dir).string());
        RunOptions opts;
        opts.molecules.min_molecules_per_cell = 7;
        apply_platform_preset(preset, opts);
        EXPECT_TRUE(is_auto_min_molecules(opts.molecules.min_molecules_per_cell)) << dir;
        const std::string args = platform_explicit_args(preset, true, false);
        EXPECT_EQ(args.find(" -m "), std::string::npos) << args;
    }
}

TEST(MinMolecules, ScaleParameterCheckComparesAnExplicitMWithTheEstimate) {
    auto sink = std::make_shared<baysor_test::CapturingSink>();
    baysor_test::LoggerGuard guard(sink);
    const auto e = estimate_min_molecules(4.0, 80.0, true, false, {});  // 0.25 N = 20
    warn_about_min_molecules(50, e);  // 2.5x: within a factor of 3
    warn_about_min_molecules(7, e);   // 0.35x
    EXPECT_EQ(sink->data().find("Scale/parameter check"), std::string::npos) << sink->data();
    warn_about_min_molecules(70, e);  // 3.5x
    EXPECT_NE(sink->data().find("Scale/parameter check: -m 70 is 3.5x"), std::string::npos)
        << sink->data();
    sink->clear();
    warn_about_min_molecules(6, e);   // 0.3x
    EXPECT_NE(sink->data().find("Scale/parameter check: -m 6 is 0.3x"), std::string::npos)
        << sink->data();
    sink->clear();
    // -m auto uses the estimate: no check.
    auto automatic = e;
    automatic.automatic = true;
    warn_about_min_molecules(500, automatic);
    warn_about_min_molecules(500, MinMoleculesEstimate{});
    EXPECT_TRUE(sink->data().empty()) << sink->data();
}

// ---------------------------------------------------------------------------
// The CLI
// ---------------------------------------------------------------------------

struct PriorFixture {
    std::string path;
    std::vector<double> x, y;
    std::map<int, std::vector<std::pair<double, double>>> cells;
};

/// 12 x 10 cells of `base` to `base` + 20 molecules on a 12-unit lattice with prior labels in
/// `cell` (0 = unassigned for a sparse background), 3 genes.
PriorFixture write_prior_cells(const TempDir& tmp, int base = 30) {
    PriorFixture f;
    std::mt19937 rng(5);
    std::normal_distribution<double> jitter(0.0, 2.2);
    std::uniform_real_distribution<double> u(0.0, 144.0);
    std::ofstream out(tmp.path / "cells.csv");
    out.precision(17);  // the values read back are the ones the test computes with
    out << "x,y,gene,cell\n";
    int id = 0;
    for (int cj = 0; cj < 10; ++cj) {
        for (int ci = 0; ci < 12; ++ci) {
            ++id;
            const int n = base + (ci * 7 + cj * 3) % 21;
            for (int k = 0; k < n; ++k) {
                const double px = ci * 12.0 + 6.0 + jitter(rng);
                const double py = cj * 12.0 + 6.0 + jitter(rng);
                out << px << ',' << py << ",G" << (ci + cj + k) % 3 << ',' << id << "\n";
                f.x.push_back(px);
                f.y.push_back(py);
                f.cells[id].push_back({px, py});
            }
        }
    }
    for (int k = 0; k < 400; ++k) {
        const double px = u(rng), py = u(rng) * 120.0 / 144.0;
        out << px << ',' << py << ",G" << k % 3 << ",0\n";
        f.x.push_back(px);
        f.y.push_back(py);
    }
    f.path = tmp.file("cells.csv");
    return f;
}

/// The prior-based N of the fixture, computed directly (two-pass moments).
double expected_prior_n(const PriorFixture& f, double scale) {
    std::vector<double> scaled;
    for (const auto& [id, pts] : f.cells) {
        const double n = static_cast<double>(pts.size());
        double mx = 0, my = 0;
        for (const auto& [px, py] : pts) { mx += px; my += py; }
        mx /= n;
        my /= n;
        double vx = 0, vy = 0;
        for (const auto& [px, py] : pts) {
            vx += (px - mx) * (px - mx);
            vy += (py - my) * (py - my);
        }
        const double r = std::sqrt(2.0 * (vx / n + vy / n));
        scaled.push_back(n * (scale / r) * (scale / r));
    }
    std::sort(scaled.begin(), scaled.end());
    const std::size_t k = scaled.size();
    return k % 2 ? scaled[k / 2] : (scaled[k / 2 - 1] + scaled[k / 2]) / 2.0;
}

TEST(MinMoleculesCli, RunWithAPriorEstimatesMFromThePriorSegments) {
    TempDir tmp("m_auto_prior");
    const PriorFixture f = write_prior_cells(tmp);
    const double n_expected = expected_prior_n(f, 5.0);
    const int m_expected = static_cast<int>(std::nearbyint(0.25 * n_expected));
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f.path + "' :cell -s 5 --iters 5 -t 1 --ncv-method no "
                                "--no-independent-sections -o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    const std::string log = read_text_file(fs::path(out) / "segmentation_log.log");
    EXPECT_NE(log.find("-m auto: min_molecules_per_cell = " + std::to_string(m_expected)),
              std::string::npos) << log;
    EXPECT_NE(log.find("method prior"), std::string::npos) << log;
    const std::string dump = read_text_file(fs::path(out) / "segmentation_params.dump.toml");
    EXPECT_EQ(toml_value(dump, "min_molecules_per_cell"), std::to_string(m_expected)) << dump;
    EXPECT_EQ(toml_value(dump, "confidence_nn_id"),
              std::to_string(default_param_value("confidence_nn_id", m_expected))) << dump;
    EXPECT_EQ(toml_value(dump, "min_molecules_per_segment"),
              std::to_string(default_param_value("min_molecules_per_segment", m_expected)))
        << dump;
    EXPECT_NE(dump.find("# -m auto: min_molecules_per_cell = "), std::string::npos) << dump;
    const auto info = nlohmann::json::parse(read_text_file(fs::path(out) / "run_info.json"));
    ASSERT_TRUE(info.contains("min_molecules_per_cell")) << info.dump(1);
    const auto& m = info["min_molecules_per_cell"];
    EXPECT_EQ(m["value"].get<int>(), m_expected);
    EXPECT_EQ(m["mode"], "auto");
    EXPECT_EQ(m["method"], "prior");
    EXPECT_EQ(m["prior_segments"].get<int>(), 120);
    EXPECT_NEAR(m["N"].get<double>(), n_expected, 1e-9 * n_expected);
    EXPECT_NEAR(m["N_density"].get<double>(), brute_density(f.x, f.y, 5.0), 1e-9);

    // The same -m given explicitly: the same data outputs; run_info has no estimate.
    const std::string out2 = tmp.file("out2");
    const auto r2 = run_cli(tmp, "run '" + f.path + "' :cell -s 5 --iters 5 -t 1 --ncv-method no "
                                 "--no-independent-sections -m " + std::to_string(m_expected) +
                                 " -o '" + out2 + "'");
    ASSERT_EQ(r2.exit_code, 0) << r2.all();
    EXPECT_EQ(read_text_file(fs::path(out) / "segmentation.csv"),
              read_text_file(fs::path(out2) / "segmentation.csv"));
    EXPECT_EQ(read_text_file(fs::path(out) / "segmentation_cell_stats.csv"),
              read_text_file(fs::path(out2) / "segmentation_cell_stats.csv"));
    const auto info2 = nlohmann::json::parse(read_text_file(fs::path(out2) / "run_info.json"));
    EXPECT_FALSE(info2.contains("min_molecules_per_cell"));
    const std::string log2 = read_text_file(fs::path(out2) / "segmentation_log.log");
    EXPECT_NE(log2.find("given; the data suggest -m auto = " + std::to_string(m_expected)),
              std::string::npos) << log2;

    // The dry run states the same estimate.
    const auto dry = run_cli(tmp, "run '" + f.path + "' :cell -s 5 --no-independent-sections "
                                  "--dry-run -o '" + tmp.file("dry") + "'");
    ASSERT_EQ(dry.exit_code, 0) << dry.all();
    EXPECT_NE(dry.out.find("-m auto: min_molecules_per_cell = " + std::to_string(m_expected)),
              std::string::npos) << dry.out;
}

/// The run's dump `scale` and run_info's -m estimate of a run on `f` without --scale.
std::pair<std::string, nlohmann::json> run_prior_scale(const TempDir& tmp, const PriorFixture& f,
                                                       const std::string& name,
                                                       const std::string& m_arg) {
    const std::string out = tmp.file(name);
    const auto r = run_cli(tmp, "run '" + f.path + "' :cell --iters 5 -t 1 --ncv-method no "
                                "--no-independent-sections " + m_arg + " -o '" + out + "'");
    EXPECT_EQ(r.exit_code, 0) << r.all();
    const std::string dump = read_text_file(fs::path(out) / "segmentation_params.dump.toml");
    const auto info = nlohmann::json::parse(read_text_file(fs::path(out) / "run_info.json"));
    return {toml_value(dump, "scale"),
            info.contains("min_molecules_per_cell") ? info["min_molecules_per_cell"]
                                                    : nlohmann::json()};
}

TEST(MinMoleculesCli, ScaleFromThePriorKeepsItsOwnCutoffThenMFromThatScale) {
    // At least 30 segments of at least 50 molecules: the scale of -m auto is the one an
    // explicit -m 50 (the presets' former value) estimates, whatever -m auto gives.
    {
        TempDir tmp("m_auto_scale50");
        const PriorFixture f = write_prior_cells(tmp, 60);
        const auto [scale, m] = run_prior_scale(tmp, f, "auto", "");
        const auto [scale50, none] = run_prior_scale(tmp, f, "m50", "-m 50");
        EXPECT_EQ(scale, scale50);
        EXPECT_TRUE(none.is_null());
        EXPECT_EQ(m["method"], "prior");
        EXPECT_EQ(m["scale_segment_cutoff"].get<int>(), 50);
        // -m from that scale (the estimate's scale is the run's).
        const double s = m["scale"].get<double>();
        EXPECT_NEAR(std::stod(scale), s, 1e-3 * s);
        EXPECT_NEAR(m["N"].get<double>(), expected_prior_n(f, s), 1e-9 * m["N"].get<double>());
        // The density was not counted at a known scale: the approximate coarse-grid value.
        EXPECT_FALSE(m["density_exact"].get<bool>());
    }
    // Fewer than 30 segments of 50 molecules (30 to 50 per cell): the largest cutoff that
    // keeps 30 segments, the 30th largest segment, filtered as an explicit -m of it.
    {
        TempDir tmp("m_auto_scale_fallback");
        const PriorFixture f = write_prior_cells(tmp, 30);
        std::vector<std::size_t> sizes;
        for (const auto& [id, pts] : f.cells) sizes.push_back(pts.size());
        std::sort(sizes.rbegin(), sizes.rend());
        const int cutoff = static_cast<int>(std::min<std::size_t>(50, sizes[29]));
        ASSERT_LT(cutoff, 50);
        const auto [scale, m] = run_prior_scale(tmp, f, "auto", "-m auto");
        const auto [scale_c, none] = run_prior_scale(tmp, f, "mc", "-m " + std::to_string(cutoff));
        EXPECT_EQ(m["scale_segment_cutoff"].get<int>(), cutoff);
        EXPECT_EQ(scale, scale_c);
    }
}

TEST(MinMoleculesCli, RunWithoutAPriorUsesTheDensity) {
    TempDir tmp("m_auto_density");
    const PriorFixture f = write_prior_cells(tmp);
    const std::string out = tmp.file("out");
    const auto r = run_cli(tmp, "run '" + f.path + "' -s 5 --iters 5 -t 1 --ncv-method no -p "
                                "-o '" + out + "'");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    const auto info = nlohmann::json::parse(read_text_file(fs::path(out) / "run_info.json"));
    const auto& m = info["min_molecules_per_cell"];
    EXPECT_EQ(m["method"], "density");
    EXPECT_TRUE(m["density_exact"].get<bool>());
    const double n = brute_density(f.x, f.y, 5.0);
    EXPECT_DOUBLE_EQ(m["N"].get<double>(), n);
    EXPECT_EQ(m["value"].get<int>(), std::max(2, static_cast<int>(std::nearbyint(0.25 * n))));
    // The report Summary states the estimate.
    const std::string html = read_text_file(fs::path(out) / "report.html");
    EXPECT_NE(html.find("Minimal molecules per cell (-m auto)"), std::string::npos);

    // Without a scale and without a prior there is nothing to estimate from.
    const auto none = run_cli(tmp, "run '" + f.path + "' --iters 5 -o '" + tmp.file("o2") + "'");
    EXPECT_NE(none.exit_code, 0);
    EXPECT_NE(none.all().find("--scale"), std::string::npos) << none.all();
}

TEST(MinMoleculesCli, PreviewAndSegfreeEstimateMFromTheScale) {
    TempDir tmp("m_auto_preview");
    const PriorFixture f = write_prior_cells(tmp);
    const double n = brute_density(f.x, f.y, 5.0);
    const int m = std::max(2, static_cast<int>(std::nearbyint(0.25 * n)));
    const auto preview = run_cli(tmp, "preview '" + f.path + "' -s 5 -o '" +
                                          tmp.file("p.html") + "'");
    ASSERT_EQ(preview.exit_code, 0) << preview.all();
    EXPECT_NE(preview.all().find("-m auto: min_molecules_per_cell = " + std::to_string(m)),
              std::string::npos) << preview.all();
    EXPECT_NE(read_text_file(tmp.file("p.html")).find("Minimal molecules per cell (-m auto)"),
              std::string::npos);
    const auto segfree = run_cli(tmp, "segfree '" + f.path + "' -s 5 -o '" +
                                          tmp.file("n.loom") + "'");
    ASSERT_EQ(segfree.exit_code, 0) << segfree.all();
    EXPECT_NE(segfree.all().find("-m auto: min_molecules_per_cell = " + std::to_string(m)),
              std::string::npos) << segfree.all();
    // -m auto needs the scale; an explicit -m does not.
    const auto no_scale = run_cli(tmp, "preview '" + f.path + "' -o '" + tmp.file("q.html") + "'");
    EXPECT_NE(no_scale.exit_code, 0);
    EXPECT_NE(no_scale.all().find("pass -s/--scale"), std::string::npos) << no_scale.all();
    // With a prior (here from a config, as a platform preset sets it) and neither -s nor
    // -m: the scale from the prior and -m auto as `run` estimates them.
    const std::string cfg = tmp.write("prior.toml", "[prior]\ntype = \"column\"\ncolumn_name = \"cell\"\n");
    const auto with_prior = run_cli(tmp, "preview '" + f.path + "' -c '" + cfg + "' -o '" +
                                             tmp.file("s.html") + "'");
    ASSERT_EQ(with_prior.exit_code, 0) << with_prior.all();
    const auto [run_scale, run_m] = run_prior_scale(tmp, f, "run", "-c '" + cfg + "'");
    EXPECT_NE(with_prior.all().find("-m auto: min_molecules_per_cell = " +
                                    std::to_string(run_m["value"].get<int>()) + " "),
              std::string::npos) << with_prior.all();
    EXPECT_NE(with_prior.all().find("method prior"), std::string::npos) << with_prior.all();
    const auto segfree_prior = run_cli(tmp, "segfree '" + f.path + "' -c '" + cfg + "' -o '" +
                                                tmp.file("p.loom") + "'");
    EXPECT_EQ(segfree_prior.exit_code, 0) << segfree_prior.all();
    const auto explicit_m = run_cli(tmp, "preview '" + f.path + "' -m 10 -o '" +
                                             tmp.file("r.html") + "'");
    EXPECT_EQ(explicit_m.exit_code, 0) << explicit_m.all();
    EXPECT_EQ(explicit_m.all().find("-m auto"), std::string::npos) << explicit_m.all();
}

TEST(MinMoleculesCli, BadValuesAreRefused) {
    TempDir tmp("m_auto_bad");
    const PriorFixture f = write_prior_cells(tmp);
    const auto text = run_cli(tmp, "run '" + f.path + "' -s 5 -m many --dry-run -o '" +
                                       tmp.file("o") + "'");
    EXPECT_NE(text.exit_code, 0);
    EXPECT_NE(text.all().find("expected a positive integer or \"auto\""), std::string::npos)
        << text.all();
    const auto zero = run_cli(tmp, "run '" + f.path + "' -s 5 -m 0 --dry-run -o '" +
                                       tmp.file("o") + "'");
    EXPECT_EQ(zero.exit_code, 1);
    EXPECT_NE(zero.all().find("'min_molecules_per_cell' must be positive"), std::string::npos)
        << zero.all();
    const auto ok = run_cli(tmp, "run '" + f.path + "' -s 5 -m auto --dry-run -o '" +
                                     tmp.file("o") + "'");
    EXPECT_EQ(ok.exit_code, 0) << ok.all();
    EXPECT_NE(ok.out.find("-m auto: min_molecules_per_cell = "), std::string::npos) << ok.out;
}

}  // namespace
