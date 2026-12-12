// Checkpoints and resume of `baysor run`, and the robustness of its outputs:
//  - the checkpoint file format (round trip, truncation and corruption);
//  - atomic, checked file writes;
//  - byte-identical BMM resume at the library level (1 thread, thread-count
//    changes, prior segmentation), with a negative control;
//  - end-to-end CLI runs: resume from every stage checkpoint and from a
//    mid-BMM checkpoint gives the outputs of the uninterrupted run; resume
//    refuses changed parameters or input; SIGTERM; optional-stage failures;
//    failed writes.

#include <gtest/gtest.h>

#include "baysor/data_loading/data.h"
#include "baysor/processing/bmm_algorithm/bmm_algorithm.h"
#include "baysor/processing/bmm_algorithm/checkpoint.h"
#include "baysor/processing/bmm_algorithm/tracing.h"
#include "baysor/processing/data_processing/initialization.h"
#include "baysor/utils/checkpoint_io.h"
#include "baysor/utils/general.h"
#include "baysor/utils/run_control.h"
#include "baysor/utils/thread_pool.h"
#include "test_cov_helpers.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
using baysor_test::GlobalRngGuard;
using baysor_test::PoolSizeGuard;
using baysor_test::read_text_file;
using baysor_test::TempDir;

// ============================================================================
// File format and file I/O
// ============================================================================

TEST(CheckpointIo, RoundTripWithManifest) {
    TempDir tmp("ckpt_io");
    const std::string path = tmp.file("c.bin");
    std::vector<int> ints(100000);
    for (int i = 0; i < static_cast<int>(ints.size()); ++i) ints[i] = i % 97;
    const std::vector<double> doubles = {1.5, -2.25, 1e-300};
    {
        baysor::CompressedWriter w(path, "{\"stage\": \"bmm\"}");
        w.pod(std::int32_t{42});
        w.vec(ints);
        w.vec(doubles);
        w.span(doubles.data(), 2);
        w.finish();
        EXPECT_LT(w.bytes_written(), w.bytes_uncompressed());
    }
    EXPECT_EQ(baysor::CompressedReader::read_manifest(path), "{\"stage\": \"bmm\"}");
    baysor::CompressedReader r(path);
    EXPECT_EQ(r.manifest_json(), "{\"stage\": \"bmm\"}");
    EXPECT_EQ(r.pod<std::int32_t>(), 42);
    std::vector<int> ints2;
    std::vector<double> doubles2;
    r.vec(ints2);
    r.vec(doubles2);
    EXPECT_EQ(ints2, ints);
    EXPECT_EQ(doubles2, doubles);
    std::vector<double> first_two;
    r.vec(first_two);
    EXPECT_EQ(first_two, std::vector<double>(doubles.begin(), doubles.begin() + 2));
    EXPECT_NO_THROW(r.expect_end());
}

TEST(CheckpointIo, TruncatedAndCorruptedFilesAreRejected) {
    TempDir tmp("ckpt_bad");
    const std::string path = tmp.file("c.bin");
    std::vector<std::uint64_t> payload(50000);
    for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = i * 2654435761ULL;
    {
        baysor::CompressedWriter w(path, "{}");
        w.vec(payload);
        w.finish();
    }
    const std::string bytes = read_text_file(path);

    auto read_all = [](const std::string& p) {
        baysor::CompressedReader r(p);
        std::vector<std::uint64_t> v;
        r.vec(v);
        r.expect_end();
    };
    EXPECT_NO_THROW(read_all(path));

    // Truncated
    std::ofstream(tmp.path / "trunc.bin", std::ios::binary).write(bytes.data(), bytes.size() / 2);
    EXPECT_THROW(read_all(tmp.file("trunc.bin")), baysor::CheckpointFormatError);
    // A flipped byte in the compressed payload (the checksum catches it)
    std::string bad = bytes;
    bad[bad.size() - 100] ^= 0x5a;
    std::ofstream(tmp.path / "bad.bin", std::ios::binary).write(bad.data(), bad.size());
    EXPECT_THROW(read_all(tmp.file("bad.bin")), baysor::CheckpointFormatError);
    // Not a checkpoint
    tmp.write("text.bin", "hello world, this is not a checkpoint");
    EXPECT_THROW(baysor::CompressedReader r(tmp.file("text.bin")), baysor::CheckpointFormatError);
    EXPECT_THROW(baysor::CompressedReader r(tmp.file("missing.bin")), baysor::CheckpointFormatError);
}

// The format version guards changes to the payload: a file of another version
// is refused with the clear version message instead of a misread or an
// end-marker error.
TEST(CheckpointIo, UnknownFormatVersionIsRefused) {
    TempDir tmp("ckpt_version");
    const std::string path = tmp.file("v.bin");
    {
        baysor::CompressedWriter w(path, "{}");
        w.pod(std::int32_t{1});
        w.finish();
    }
    std::string bytes = read_text_file(path);
    ASSERT_GE(bytes.size(), 12u);
    // The version is a little-endian uint32 right after the 8-byte magic.
    EXPECT_EQ(static_cast<unsigned char>(bytes[8]), 7u);
    bytes[8] = static_cast<char>(6);
    bytes[9] = bytes[10] = bytes[11] = 0;
    const std::string older = tmp.file("older.bin");
    std::ofstream(older, std::ios::binary).write(bytes.data(), bytes.size());
    try {
        baysor::CompressedReader r(older);
        FAIL() << "expected a format-version refusal";
    } catch (const baysor::CheckpointFormatError& e) {
        EXPECT_NE(std::string(e.what()).find("format version 6 is not supported"), std::string::npos)
            << e.what();
    }
}

TEST(CheckpointIo, AtomicWriteKeepsTheOldFileOnFailure) {
    TempDir tmp("ckpt_atomic");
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

#ifndef _WIN32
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

TEST(CheckpointIo, FullDiskWriteFailsAndKeepsTheOldFile) {
    TempDir tmp("ckpt_full");
    const std::string path = tmp.file("big.txt");
    baysor::write_text_file_atomically(path, "old");
    EXPECT_EQ(write_with_file_size_limit(path, 1000, 1 << 20), 0);
    EXPECT_EQ(fs::file_size(path), 1000u);
    EXPECT_EQ(write_with_file_size_limit(path, 1 << 20, 4096), 1);
    EXPECT_EQ(fs::file_size(path), 1000u);
    EXPECT_FALSE(fs::exists(path + ".tmp"));
}
#endif

TEST(CheckpointIo, DurationParsing) {
    using baysor::run_control::parse_duration_seconds;
    EXPECT_DOUBLE_EQ(parse_duration_seconds("30m"), 1800);
    EXPECT_DOUBLE_EQ(parse_duration_seconds("30"), 1800);
    EXPECT_DOUBLE_EQ(parse_duration_seconds("1h30m"), 5400);
    EXPECT_DOUBLE_EQ(parse_duration_seconds("90s"), 90);
    EXPECT_DOUBLE_EQ(parse_duration_seconds("0"), 0);
    EXPECT_DOUBLE_EQ(parse_duration_seconds("1.5H"), 5400);
    for (const char* bad : {"", "abc", "-5m", "10x", "1h30", "m"}) {
        EXPECT_THROW(parse_duration_seconds(bad), std::invalid_argument) << bad;
    }
}

// ============================================================================
// BMM resume at the library level
// ============================================================================

// 9 cells on a grid, 5 genes with cell-type-specific frequencies, uniform
// noise; prior labels for the molecules of the cells (some unassigned).
baysor::MoleculeData make_molecules(int per_cell, bool with_prior) {
    std::mt19937 rng(7);
    std::normal_distribution<double> jitter(0.0, 1.6);
    std::uniform_real_distribution<double> unif(0.0, 36.0);
    std::uniform_int_distribution<int> any_gene(1, 5);
    baysor::MoleculeData d;
    d.gene_names = {"A", "B", "C", "D", "E"};
    for (int c = 0; c < 9; ++c) {
        const double cx = 6.0 + 12.0 * (c % 3), cy = 6.0 + 12.0 * (c / 3);
        for (int i = 0; i < per_cell; ++i) {
            d.x.push_back(cx + jitter(rng));
            d.y.push_back(cy + jitter(rng));
            d.gene.push_back((i % 3 == 0) ? any_gene(rng) : 1 + (c % 3) + (i % 2));
            if (with_prior) d.prior_segmentation.push_back(i % 4 == 0 ? 0 : c + 1);
        }
    }
    for (int i = 0; i < per_cell; ++i) {
        d.x.push_back(unif(rng));
        d.y.push_back(unif(rng));
        d.gene.push_back(any_gene(rng));
        if (with_prior) d.prior_segmentation.push_back(0);
    }
    d.confidence.assign(d.x.size(), 0.9);
    return d;
}

baysor::BmmData<2> init_bmm(const baysor::MoleculeData& mols, double prior_confidence) {
    auto adj = baysor::build_molecule_graph_compact(mols, /*filter=*/true);
    auto data = baysor::initialize_bmm_data<2>(mols, std::move(adj), /*n_cells_init=*/30, /*scale=*/3.0,
                                               "25%", prior_confidence, /*min_molecules_per_cell=*/10,
                                               /*verbose=*/false);
    data.cluster_per_molecule.resize(mols.n_molecules());
    for (int i = 0; i < mols.n_molecules(); ++i) data.cluster_per_molecule[i] = 1 + (mols.gene[i] % 2);
    return data;
}

constexpr int kIters = 40;
constexpr int kDepth = 4;

/// bmm() options of these tests: kIters iterations, vote window kDepth.
baysor::BmmOptions bmm_options() {
    baysor::BmmOptions opts;
    opts.n_iters = kIters;
    opts.assignment_history_depth = kDepth;
    opts.verbose = false;
    opts.min_molecules_display = 10;
    return opts;
}

struct BmmOutcome {
    baysor::SegmentationResult result;
    std::vector<int> guids;
    std::vector<double> mu_x;
    std::vector<int> n_samples;
};

BmmOutcome outcome_of(baysor::BmmData<2>& data, const baysor::BmmHistorySummary& summary) {
    BmmOutcome o;
    o.result = baysor::make_segmentation_result(data, summary.cell_lifespan);
    for (const auto& c : data.components) {
        o.guids.push_back(c.guid);
        o.mu_x.push_back(c.position_params.mu(0));
        o.n_samples.push_back(c.n_samples);
    }
    return o;
}

void expect_same(const BmmOutcome& a, const BmmOutcome& b) {
    EXPECT_EQ(a.result.assignment, b.result.assignment);
    EXPECT_EQ(a.result.assignment_confidence, b.result.assignment_confidence);
    EXPECT_EQ(a.result.cluster_per_cell, b.result.cluster_per_cell);
    EXPECT_EQ(a.result.cell_lifespan, b.result.cell_lifespan);
    EXPECT_EQ(a.result.n_components_trace, b.result.n_components_trace);
    EXPECT_EQ(a.guids, b.guids);
    EXPECT_EQ(a.mu_x, b.mu_x);
    EXPECT_EQ(a.n_samples, b.n_samples);
}

struct BmmResumeCase {
    int threads_save;
    int threads_resume;
    bool prior;
    double prior_confidence;
    int save_at;
};

// Uninterrupted run (saving the state after iteration save_at on the way)
// vs. a fresh initialization that loads the state and continues.
void check_bmm_resume(const BmmResumeCase& c) {
    SCOPED_TRACE("threads " + std::to_string(c.threads_save) + "->" + std::to_string(c.threads_resume) +
                 ", prior " + std::to_string(c.prior) + ", save at " + std::to_string(c.save_at));
    GlobalRngGuard rng_guard;
    TempDir tmp("bmm_resume");
    const std::string path = tmp.file("state.bin");
    const auto mols = make_molecules(60, c.prior);

    BmmOutcome full;
    {
        PoolSizeGuard pool(c.threads_save);
        baysor::reset_global_xoshiro_rng(11);
        auto data = init_bmm(mols, c.prior_confidence);
        baysor::BmmOptions opts = bmm_options();
        opts.after_iteration = [&](int iter, bool can_checkpoint) {
            if (iter != c.save_at) return;
            ASSERT_TRUE(can_checkpoint);
            baysor::CompressedWriter w(path, "{}");
            baysor::write_bmm_state(w, data);
            w.finish();
        };
        full = outcome_of(data, baysor::bmm(data, opts));
    }
    ASSERT_TRUE(fs::exists(path));

    PoolSizeGuard pool(c.threads_resume);
    baysor::reset_global_xoshiro_rng(999);  // the checkpoint must restore it
    auto data = init_bmm(mols, c.prior_confidence);
    baysor::CompressedReader r(path);
    baysor::read_bmm_state(r, data);
    r.expect_end();
    baysor::BmmOptions opts = bmm_options();
    opts.start_iter = c.save_at + 1;
    expect_same(full, outcome_of(data, baysor::bmm(data, opts)));
}

TEST(BmmCheckpoint, ResumeIsByteIdentical) {
    const BmmResumeCase cases[] = {
        {4, 4, false, 0.5, 12},
        {4, 2, false, 0.5, 20},
        {2, 8, true, 0.5, 9},
        {1, 1, false, 0.5, 15},
        {1, 1, true, 0.5, 21},
        {3, 2, true, 1.0, 30},
        {4, 4, false, 0.5, kIters - kDepth},  // last iteration before the history window
    };
    for (const auto& c : cases) check_bmm_resume(c);
}

TEST(BmmCheckpoint, NoCheckpointInsideTheHistoryWindow) {
    PoolSizeGuard pool(2);
    TempDir tmp("bmm_window");
    const auto mols = make_molecules(30, false);
    auto data = init_bmm(mols, 0.5);
    std::vector<int> checkpointable;
    baysor::BmmOptions opts = bmm_options();
    opts.after_iteration = [&](int iter, bool can_checkpoint) {
        if (can_checkpoint) checkpointable.push_back(iter);
        if (iter == kIters) {
            baysor::CompressedWriter w(tmp.file("state.bin"), "{}");
            EXPECT_THROW(baysor::write_bmm_state(w, data), std::logic_error);
        }
    };
    baysor::bmm(data, opts);
    ASSERT_FALSE(checkpointable.empty());
    EXPECT_EQ(checkpointable.back(), kIters - kDepth);
}

// bmm() derives the stability line and the cell lifespans from the assignment
// history right after the vote and releases the history there; nothing below
// the vote reads it. The summary must equal the values derived from the history
// itself.
TEST(BmmHistorySummary, MatchesTheHistoryItReleases) {
    GlobalRngGuard rng_guard;
    for (int threads : {1, 4}) {
        for (bool prior : {false, true}) {
            SCOPED_TRACE("threads " + std::to_string(threads) + ", prior " + std::to_string(prior));
            PoolSizeGuard pool(threads);
            const auto mols = make_molecules(60, prior);

            baysor::reset_global_xoshiro_rng(11);
            auto data = init_bmm(mols, 0.5);
            // A copy of the history the vote reads: the one of the last iteration.
            baysor::AssignmentVoteTable history;
            baysor::BmmOptions opts = bmm_options();
            opts.after_iteration = [&](int iter, bool) {
                if (iter == kIters) history = data.assignment_history;
            };
            const auto summary = baysor::bmm(data, opts);
            EXPECT_TRUE(data.assignment_history.empty());
            EXPECT_TRUE(summary.from_history);
            ASSERT_FALSE(history.empty());

            const auto ref_stability = baysor::estimate_stability(
                history, data.n_components_trace, /*min_molecules_display=*/10);
            const auto& st = summary.stability;
            EXPECT_EQ(st.history_window, ref_stability.history_window);
            EXPECT_EQ(st.change_iters, ref_stability.change_iters);
            EXPECT_EQ(st.drift_iters, ref_stability.drift_iters);
            EXPECT_EQ(st.n_cells_end, ref_stability.n_cells_end);
            EXPECT_TRUE(st.change_frac == ref_stability.change_frac ||
                        (std::isnan(st.change_frac) && std::isnan(ref_stability.change_frac)));
            EXPECT_TRUE(st.cell_drift == ref_stability.cell_drift ||
                        (std::isnan(st.cell_drift) && std::isnan(ref_stability.cell_drift)));
            EXPECT_TRUE(st.has_change());

            const auto lifespans = history.lifespans();
            ASSERT_FALSE(lifespans.empty());
            ASSERT_EQ(summary.cell_lifespan.size(), static_cast<std::size_t>(data.n_components()));
            for (int ci = 0; ci < data.n_components(); ++ci) {
                const auto it = lifespans.find(data.components[ci].guid);
                EXPECT_EQ(summary.cell_lifespan[static_cast<std::size_t>(ci)],
                          it != lifespans.end() ? it->second : -1);
            }
        }
    }
}

// Negative control: with 1 thread the E-step draws from the global RNG, so a
// resume that does not restore it diverges. Shows that the test above can
// detect a missing piece of state.
TEST(BmmCheckpoint, NegativeControlWithoutRngState) {
    GlobalRngGuard rng_guard;
    PoolSizeGuard pool(1);
    TempDir tmp("bmm_negctl");
    const std::string path = tmp.file("state.bin");
    const auto mols = make_molecules(60, false);
    constexpr int save_at = 10;

    baysor::reset_global_xoshiro_rng(11);
    auto data = init_bmm(mols, 0.5);
    baysor::BmmOptions opts = bmm_options();
    opts.after_iteration = [&](int iter, bool) {
        if (iter != save_at) return;
        baysor::CompressedWriter w(path, "{}");
        baysor::write_bmm_state(w, data);
        w.finish();
    };
    const auto full = outcome_of(data, baysor::bmm(data, opts));

    auto resumed = init_bmm(mols, 0.5);
    baysor::CompressedReader r(path);
    baysor::read_bmm_state(r, resumed);
    baysor::reset_global_xoshiro_rng(999);  // discard the restored RNG state
    baysor::BmmOptions opts2 = bmm_options();
    opts2.start_iter = save_at + 1;
    EXPECT_NE(full.result.assignment,
              outcome_of(resumed, baysor::bmm(resumed, opts2)).result.assignment);
}

// ============================================================================
// --iters auto: the plateau stop at the library level
// ============================================================================

/// bmm() with `n_iters` iterations instead of kIters.
baysor::BmmHistorySummary run_bmm_iters(baysor::BmmData<2>& data, int n_iters) {
    baysor::BmmOptions opts = bmm_options();
    opts.n_iters = n_iters;
    return baysor::bmm(data, opts);
}

// Short windows that fire at the first check from iteration 15 on (the change
// fraction can never fall by more than 100 %).
baysor::PlateauRule quick_plateau() {
    baysor::PlateauRule r;
    r.change_window = 6;
    r.change_tol = 1.0;
    r.cell_window = 9;
    r.cell_tol = 10.0;
    r.min_iter = 15;
    return r;
}

// The plateau fires at iteration t: the loop runs the vote window after it
// and stops at t + depth, exactly like a fixed run of t + depth iterations
// (same history window, expected-count window and forced last split).
TEST(BmmAutoStop, StopsAfterTheVoteWindowLikeTheFixedIterationCount) {
    GlobalRngGuard rng_guard;
    PoolSizeGuard pool(2);
    const auto mols = make_molecules(60, true);

    baysor::reset_global_xoshiro_rng(11);
    auto fixed = init_bmm(mols, 0.5);
    baysor::ExpectedCountsAccumulator acc_fixed;
    fixed.expected_counts = &acc_fixed;
    const auto fixed_summary = run_bmm_iters(fixed, 15 + kDepth);

    baysor::reset_global_xoshiro_rng(11);
    auto data = init_bmm(mols, 0.5);
    baysor::ExpectedCountsAccumulator acc_auto;
    data.expected_counts = &acc_auto;
    baysor::BmmOptions opts = bmm_options();
    opts.plateau = quick_plateau();
    std::vector<int> checkpointable, seen;
    opts.after_iteration = [&](int iter, bool can_checkpoint) {
        seen.push_back(iter);
        if (can_checkpoint) checkpointable.push_back(iter);
    };
    const auto data_summary = baysor::bmm(data, opts);  // cap kIters = 40
    EXPECT_EQ(opts.plateau_iter, 15);
    EXPECT_EQ(opts.end_iter, 15 + kDepth);
    ASSERT_FALSE(seen.empty());
    EXPECT_EQ(seen.back(), 15 + kDepth);
    // The plateau iteration is the last one with a checkpoint.
    ASSERT_FALSE(checkpointable.empty());
    EXPECT_EQ(checkpointable.back(), 15);
    EXPECT_EQ(data.change_frac_trace.size(), static_cast<size_t>(15 + kDepth));
    expect_same(outcome_of(fixed, fixed_summary), outcome_of(data, data_summary));
    ASSERT_EQ(acc_auto.size(), acc_fixed.size());
    for (int m = 0; m < acc_fixed.size(); ++m) {
        ASSERT_EQ(acc_fixed.noise_sum(m), acc_auto.noise_sum(m)) << m;
        for (int k = 0; k < baysor::ExpectedCountsAccumulator::kSlots; ++k) {
            ASSERT_EQ(acc_fixed.slot_sum(m, k), acc_auto.slot_sum(m, k)) << m;
        }
    }
}

// Without a plateau before cap - depth the run is the fixed run of `cap`
// iterations; a plateau exactly at cap - depth ends at the cap as well.
TEST(BmmAutoStop, WithoutAPlateauRunsToTheCap) {
    GlobalRngGuard rng_guard;
    PoolSizeGuard pool(2);
    const auto mols = make_molecules(60, false);
    baysor::reset_global_xoshiro_rng(11);
    auto fixed = init_bmm(mols, 0.5);
    baysor::BmmOptions fixed_opts = bmm_options();
    const auto ref = outcome_of(fixed, baysor::bmm(fixed, fixed_opts));

    baysor::PlateauRule never = quick_plateau();
    never.cell_tol = -1.0;  // a relative change is never below -1
    baysor::PlateauRule late = quick_plateau();
    late.min_iter = kIters - kDepth;
    baysor::PlateauRule too_late = quick_plateau();
    too_late.min_iter = kIters - kDepth + 3;
    const std::pair<baysor::PlateauRule, int> cases[] = {{never, 0}, {late, kIters - kDepth}, {too_late, 0}};
    for (const auto& [rule, expected_plateau] : cases) {
        SCOPED_TRACE("min_iter " + std::to_string(rule.min_iter));
        baysor::reset_global_xoshiro_rng(11);
        auto data = init_bmm(mols, 0.5);
        baysor::BmmOptions opts = bmm_options();
        opts.plateau = rule;
        const auto summary = baysor::bmm(data, opts);
        EXPECT_EQ(opts.plateau_iter, expected_plateau);
        EXPECT_EQ(opts.end_iter, kIters);
        expect_same(ref, outcome_of(data, summary));
    }
}

// Resume of an auto run from a checkpoint before the plateau (the rule needs
// the restored change-fraction trace) and from the plateau iteration itself
// (the rule is evaluated again on resume).
TEST(BmmAutoStop, ResumeBeforeAndAtThePlateauIsByteIdentical) {
    for (const int save_at : {9, 12, 15}) {
        SCOPED_TRACE("save at " + std::to_string(save_at));
        GlobalRngGuard rng_guard;
        PoolSizeGuard pool(2);
        TempDir tmp("bmm_auto_resume");
        const std::string path = tmp.file("state.bin");
        const auto mols = make_molecules(60, true);

        baysor::reset_global_xoshiro_rng(11);
        auto full = init_bmm(mols, 0.5);
        baysor::BmmOptions opts = bmm_options();
        opts.plateau = quick_plateau();
        opts.after_iteration = [&](int iter, bool can_checkpoint) {
            if (iter != save_at) return;
            ASSERT_TRUE(can_checkpoint);
            baysor::CompressedWriter w(path, "{}");
            baysor::write_bmm_state(w, full);
            w.finish();
        };
        const auto full_summary = baysor::bmm(full, opts);
        ASSERT_EQ(opts.plateau_iter, 15);

        baysor::reset_global_xoshiro_rng(999);
        auto resumed = init_bmm(mols, 0.5);
        baysor::CompressedReader r(path);
        baysor::read_bmm_state(r, resumed);
        r.expect_end();
        EXPECT_EQ(resumed.change_frac_trace.size(), static_cast<size_t>(save_at));
        baysor::BmmOptions opts2 = bmm_options();
        opts2.plateau = quick_plateau();
        opts2.start_iter = save_at + 1;
        const auto resumed_summary = baysor::bmm(resumed, opts2);
        EXPECT_EQ(opts2.plateau_iter, 15);
        EXPECT_EQ(opts2.end_iter, 15 + kDepth);
        expect_same(outcome_of(full, full_summary), outcome_of(resumed, resumed_summary));
    }
}

TEST(BmmCheckpoint, SegmentationResultAndClusteringRoundTrip) {
    TempDir tmp("seg_result");
    baysor::SegmentationResult s;
    s.assignment = {0, 1, 2, 2, 1};
    s.assignment_confidence = {0.0, 0.5, 1.0, 1.0, 0.25};
    s.cluster_per_cell = {1, 2};
    s.n_cells = 2;
    s.cell_lifespan = {3, -1};
    s.n_components_trace = {{{1, 5}, {2, 3}}, {{1, 4}, {2, 2}}};
    s.stability.history_window = 50;
    s.stability.change_iters = 48;
    s.stability.change_frac = 0.031;
    s.stability.drift_iters = 100;
    s.stability.n_cells_end = 42;
    s.stability.cell_drift = 0.012;
    s.stability.plateau_iter = 276;
    s.stability.n_iters_run = 326;
    s.stability.iters_cap = 500;
    std::optional<baysor::ClusteringResult> cl = baysor::ClusteringResult{};
    cl->assignment = {1, 2, 1, 2, 2};
    cl->exprs = Eigen::MatrixXd(2, 3);
    cl->exprs << 0.7, 0.2, 0.1,
                 0.1, 0.3, 0.6;
    cl->diffs = {0.5, 0.1};
    cl->change_fracs = {0.9, 0.2};
    cl->above_tol_fracs = {0.08, 0.0004};
    cl->stop_tolerance = 0.01;
    cl->stop_window = 21;
    cl->converged = true;
    cl->stop_iteration = 2;
    cl->stopped_at_max_iters = false;
    {
        baysor::CompressedWriter w(tmp.file("s.bin"), "{}");
        baysor::write_clustering_section(w, cl);
        baysor::write_segmentation_result(w, s);
        w.finish();
    }
    baysor::CompressedReader r(tmp.file("s.bin"));
    const auto cl2 = baysor::read_clustering_section(r, 5);
    const auto s2 = baysor::read_segmentation_result(r, 5);
    r.expect_end();
    ASSERT_TRUE(cl2.has_value());
    EXPECT_EQ(cl2->assignment, cl->assignment);
    ASSERT_EQ(cl2->exprs.rows(), cl->exprs.rows());
    ASSERT_EQ(cl2->exprs.cols(), cl->exprs.cols());
    EXPECT_TRUE(cl2->exprs.isApprox(cl->exprs));
    EXPECT_EQ(cl2->diffs, cl->diffs);
    EXPECT_EQ(cl2->change_fracs, cl->change_fracs);
    EXPECT_EQ(cl2->above_tol_fracs, cl->above_tol_fracs);
    EXPECT_DOUBLE_EQ(cl2->stop_tolerance, cl->stop_tolerance);
    EXPECT_EQ(cl2->stop_window, cl->stop_window);
    EXPECT_EQ(cl2->converged, cl->converged);
    EXPECT_EQ(cl2->stop_iteration, cl->stop_iteration);
    EXPECT_EQ(cl2->stopped_at_max_iters, cl->stopped_at_max_iters);
    EXPECT_EQ(s2.assignment, s.assignment);
    EXPECT_EQ(s2.assignment_confidence, s.assignment_confidence);
    EXPECT_EQ(s2.cluster_per_cell, s.cluster_per_cell);
    EXPECT_EQ(s2.cell_lifespan, s.cell_lifespan);
    EXPECT_EQ(s2.n_components_trace, s.n_components_trace);
    EXPECT_EQ(s2.stability.history_window, s.stability.history_window);
    EXPECT_EQ(s2.stability.change_iters, s.stability.change_iters);
    EXPECT_EQ(s2.stability.change_frac, s.stability.change_frac);
    EXPECT_EQ(s2.stability.drift_iters, s.stability.drift_iters);
    EXPECT_EQ(s2.stability.n_cells_end, s.stability.n_cells_end);
    EXPECT_EQ(s2.stability.cell_drift, s.stability.cell_drift);
    EXPECT_EQ(s2.stability.plateau_iter, s.stability.plateau_iter);
    EXPECT_EQ(s2.stability.n_iters_run, s.stability.n_iters_run);
    EXPECT_EQ(s2.stability.iters_cap, s.stability.iters_cap);

    baysor::CompressedReader r2(tmp.file("s.bin"));
    EXPECT_THROW(baysor::read_clustering_section(r2, 6), baysor::CheckpointFormatError);
}

// Expected counts: the accumulator lives only inside the history window,
// after the last BMM checkpoint, so a resumed run rebuilds the same sums.
TEST(BmmCheckpoint, ExpectedCountsAreRebuiltOnResume) {
    for (const int save_at : {12, kIters - kDepth}) {
        SCOPED_TRACE("save at " + std::to_string(save_at));
        GlobalRngGuard rng_guard;
        PoolSizeGuard pool(2);
        TempDir tmp("bmm_expected_resume");
        const std::string path = tmp.file("state.bin");
        const auto mols = make_molecules(60, true);

        baysor::reset_global_xoshiro_rng(11);
        auto full = init_bmm(mols, 0.5);
        baysor::ExpectedCountsAccumulator acc_full;
        full.expected_counts = &acc_full;
        baysor::BmmOptions opts = bmm_options();
        opts.after_iteration = [&](int iter, bool can_checkpoint) {
            if (iter != save_at) return;
            ASSERT_TRUE(can_checkpoint);
            baysor::CompressedWriter w(path, "{}");
            baysor::write_bmm_state(w, full);
            w.finish();
        };
        baysor::bmm(full, opts);

        baysor::reset_global_xoshiro_rng(999);
        auto resumed = init_bmm(mols, 0.5);
        baysor::ExpectedCountsAccumulator acc_resumed;
        resumed.expected_counts = &acc_resumed;
        baysor::CompressedReader r(path);
        baysor::read_bmm_state(r, resumed);
        r.expect_end();
        baysor::BmmOptions opts2 = bmm_options();
        opts2.start_iter = save_at + 1;
        baysor::bmm(resumed, opts2);

        ASSERT_EQ(acc_full.size(), mols.n_molecules());
        ASSERT_EQ(acc_resumed.size(), acc_full.size());
        double total = 0.0;
        for (int m = 0; m < acc_full.size(); ++m) {
            ASSERT_EQ(acc_full.noise_sum(m), acc_resumed.noise_sum(m)) << m;
            total += acc_full.noise_sum(m);
            for (int k = 0; k < baysor::ExpectedCountsAccumulator::kSlots; ++k) {
                ASSERT_EQ(acc_full.slot_guid(m, k), acc_resumed.slot_guid(m, k)) << m;
                ASSERT_EQ(acc_full.slot_sum(m, k), acc_resumed.slot_sum(m, k)) << m;
                total += acc_full.slot_sum(m, k);
            }
        }
        // At most one unit of probability per molecule and window iteration
        // (mass of a replaced slot is dropped).
        const double units = static_cast<double>(kDepth) * mols.n_molecules();
        EXPECT_GT(total, 0.9 * units);
        EXPECT_LE(total, units * (1.0 + 1e-4));
    }
}

// A segmentation result whose 2 x 4 expected-count matrix has three entries,
// in the sparse index width of `M`.
template<class M>
baysor::SegmentationResult expected_counts_result() {
    baysor::SegmentationResult s;
    s.assignment = {0, 1, 2, 2, 1};
    s.n_cells = 2;
    M m(2, 4);
    m.insert(0, 1) = 0.25f;
    m.insert(0, 3) = 1.75f;
    m.insert(1, 0) = 2.0f / 3.0f;
    m.makeCompressed();
    s.expected_counts = baysor::AnyCountMatrix(std::move(m));
    return s;
}

// `s` holds the matrix of expected_counts_result<M>() in the same width, with
// its values.
template<class M>
void expect_expected_counts(const baysor::SegmentationResult& s) {
    ASSERT_TRUE(s.expected_counts.has_value());
    const auto* m = std::get_if<M>(&*s.expected_counts);
    ASSERT_NE(m, nullptr) << "the expected counts must read back in their own index width";
    EXPECT_EQ(m->rows(), 2);
    EXPECT_EQ(m->cols(), 4);
    EXPECT_EQ(m->nonZeros(), 3);
    EXPECT_EQ(m->coeff(0, 1), 0.25f);
    EXPECT_EQ(m->coeff(0, 3), 1.75f);
    EXPECT_EQ(m->coeff(1, 0), 2.0f / 3.0f);
    EXPECT_EQ(m->coeff(1, 2), 0.0f);
}

TEST(BmmCheckpoint, ExpectedCountsRoundTripInBothIndexWidths) {
    // The int32 (marker 1) and the int64 (marker 2) sparse expected-count
    // blocks each read back in their own index width; an absent matrix stays
    // absent. A wide run writes marker 2 for any size, a narrow one that
    // overflows 2^31 - 1 non-zeros too, so both are exercised on a small
    // matrix.
    TempDir tmp("seg_result_expected");
    auto absent = expected_counts_result<baysor::CountMatrix32>();
    absent.expected_counts.reset();
    {
        baysor::CompressedWriter w(tmp.file("s.bin"), "{}");
        baysor::write_segmentation_result(w, expected_counts_result<baysor::CountMatrix32>());
        baysor::write_segmentation_result(w, expected_counts_result<baysor::CountMatrix>());
        baysor::write_segmentation_result(w, absent);
        w.finish();
    }
    baysor::CompressedReader r(tmp.file("s.bin"));
    const auto narrow = baysor::read_segmentation_result(r, 5);
    const auto wide = baysor::read_segmentation_result(r, 5);
    const auto without = baysor::read_segmentation_result(r, 5);
    r.expect_end();
    expect_expected_counts<baysor::CountMatrix32>(narrow);
    expect_expected_counts<baysor::CountMatrix>(wide);
    EXPECT_EQ(wide.assignment, narrow.assignment);
    EXPECT_FALSE(without.expected_counts.has_value());
    EXPECT_EQ(without.assignment, narrow.assignment);
}

// ============================================================================
// End-to-end CLI runs (POSIX, need the baysor binary)
// ============================================================================

#if !defined(_WIN32) && defined(BAYSOR_CLI_PATH)

struct CliRun {
    int exit_code = -1;
    std::string out;  // stdout + stderr
};

// Runs `baysor <args>` from a shell script in `tmp` with optional environment
// assignments and shell set-up lines (e.g. ulimit).
CliRun baysor_cli(const TempDir& tmp, const std::string& args, const std::string& env = "",
                  const std::string& setup = "") {
    static int counter = 0;
    const std::string id = std::to_string(counter++);
    const fs::path script = tmp.path / ("cmd_" + id + ".sh");
    const fs::path log = tmp.path / ("cmd_" + id + ".out");
    {
        std::ofstream f(script);
        f << setup << "\n"
          << "exec env " << env << " '" << BAYSOR_CLI_PATH << "' " << args << " > '" << log.string()
          << "' 2>&1\n";
    }
    const int status = std::system(("sh '" + script.string() + "'").c_str());
    CliRun r;
    if (status >= 0 && WIFEXITED(status)) r.exit_code = WEXITSTATUS(status);
    r.out = read_text_file(log);
    return r;
}

std::string write_molecules_csv(const TempDir& tmp, const std::string& name, int per_cell,
                                double shift_first_x = 0.0, bool with_z = false) {
    const auto d = make_molecules(per_cell, /*with_prior=*/true);
    std::ofstream f(tmp.path / name);
    f.precision(10);
    f << "x,y,gene,cell_id" << (with_z ? ",z" : "") << "\n";
    for (int i = 0; i < d.n_molecules(); ++i) {
        f << d.x[i] + (i == 0 ? shift_first_x : 0.0) << "," << d.y[i] << "," << d.gene_names[d.gene[i] - 1]
          << "," << d.prior_segmentation[i];
        if (with_z) f << "," << 1.5 * (i % 3);
        f << "\n";
    }
    return (tmp.path / name).string();
}

// All output files of two runs are identical (logs and checkpoints are
// skipped; the CLI comment and `threads` line of the parameter dump and the
// command line in the HTML reports differ legitimately between an
// interrupted and a resumed run).
std::vector<std::string> output_files(const fs::path& dir) {
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.is_regular_file() && e.path().extension() != ".log") names.push_back(e.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

void expect_same_outputs(const fs::path& a, const fs::path& b) {
    const auto names_a = output_files(a);
    const auto names_b = output_files(b);
    EXPECT_EQ(names_a, names_b);
    EXPECT_FALSE(names_a.empty());
    // The HTML reports record the command line of the run that wrote them.
    auto masked_html = [](const std::string& text) {
        return std::regex_replace(text, std::regex("<tr><td>Command</td><td><code>[^<]*</code>"),
                                  "<tr><td>Command</td><td><code>X</code>");
    };
    auto masked = [](const std::string& text) {
        return std::regex_replace(std::regex_replace(text, std::regex("^# CLI params:[^\n]*"), "# CLI"),
                                  std::regex("\nthreads = [0-9]+"), "\nthreads = X");
    };
    // The provenance record names the exact command and thread count, which
    // intentionally differ between an uninterrupted and a resumed run.
    auto masked_info = [](const std::string& text) {
        return std::regex_replace(
            std::regex_replace(text, std::regex("\"command\": \"[^\"]*\""), "\"command\": \"X\""),
            std::regex("\"threads\": [0-9]+"), "\"threads\": X");
    };
    for (const auto& name : names_a) {
        if (!fs::exists(b / name)) continue;
        std::string ta = read_text_file(a / name), tb = read_text_file(b / name);
        if (name.find("params") != std::string::npos) {
            ta = masked(ta);
            tb = masked(tb);
        }
        if (name == "run_info.json") {
            ta = masked_info(ta);
            tb = masked_info(tb);
        }
        if (name.size() > 5 && name.substr(name.size() - 5) == ".html") {
            ta = masked_html(ta);
            tb = masked_html(tb);
        }
        EXPECT_TRUE(ta == tb) << name << " differs between " << a << " and " << b;
    }
}

std::string run_args(const std::string& csv, const fs::path& out, bool prior, int threads,
                     const std::string& extra = "", int iters = 60) {
    return "run '" + csv + "'" + (prior ? " :cell_id --prior-segmentation-confidence 0.5" : "") +
           " -m 10 -s 3 --n-clusters 2 --count-matrix-format tsv --iters " + std::to_string(iters) +
           " -t " + std::to_string(threads) + " -o '" + out.string() + "'" + extra;
}

TEST(CliCheckpoints, NormalRunLeavesNoCheckpointAndKeepWorks) {
    TempDir tmp("cli_ckpt_clean");
    const auto csv = write_molecules_csv(tmp, "mols.csv", 40);
    const auto r = baysor_cli(tmp, run_args(csv, tmp.path / "out", true, 2));
    ASSERT_EQ(r.exit_code, 0) << r.out;
    EXPECT_NE(r.out.find("Checkpoint saved after molecule clustering"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("Checkpoint saved after segmentation (all iterations done)"), std::string::npos);
    EXPECT_FALSE(fs::exists(tmp.path / "out" / "checkpoint"));
    for (const auto& e : fs::directory_iterator(tmp.path / "out")) {
        EXPECT_EQ(e.path().string().find(".tmp"), std::string::npos) << e.path();
    }

    const auto k = baysor_cli(tmp, run_args(csv, tmp.path / "keep", true, 2, " --keep-checkpoints"));
    ASSERT_EQ(k.exit_code, 0) << k.out;
    EXPECT_TRUE(fs::exists(tmp.path / "keep" / "checkpoint" / "checkpoint.bin"));

    const auto n = baysor_cli(tmp, run_args(csv, tmp.path / "none", true, 2, " --no-checkpoints"));
    ASSERT_EQ(n.exit_code, 0) << n.out;
    EXPECT_EQ(n.out.find("Checkpoint saved"), std::string::npos);
    EXPECT_FALSE(fs::exists(tmp.path / "none" / "checkpoint"));
    expect_same_outputs(tmp.path / "out", tmp.path / "none");

    const auto bad = baysor_cli(tmp, run_args(csv, tmp.path / "x", true, 2, " --checkpoint-interval 5q"));
    EXPECT_EQ(bad.exit_code, 1);
    EXPECT_NE(bad.out.find("invalid duration '5q'"), std::string::npos) << bad.out;
    const auto both = baysor_cli(tmp, run_args(csv, tmp.path / "x", true, 2, " --resume --no-checkpoints"));
    EXPECT_NE(both.exit_code, 0);
}

struct CliResumeCase {
    std::string point;     // BAYSOR_TEST_INTERRUPT_AT
    int threads_first;
    int threads_resume;
    bool prior;
    std::string extra;     // extra arguments of both runs
    std::string expect;    // expected in the resumed run's output
    bool three_d = false;
};

TEST(CliCheckpoints, ResumeGivesTheOutputsOfTheUninterruptedRun) {
    TempDir tmp("cli_ckpt_resume");
    const auto csv2d = write_molecules_csv(tmp, "mols.csv", 40);
    const auto csv3d = write_molecules_csv(tmp, "mols3d.csv", 40, 0.0, /*with_z=*/true);
    const CliResumeCase cases[] = {
        {"clustering", 2, 2, true, "", "Resuming from the checkpoint after molecule clustering"},
        {"bmm:10", 1, 1, true, "", "continuing with iteration 11"},
        {"bmm:10", 4, 2, false, "", "continuing with iteration 11"},
        {"bmm:5", 2, 3, true, " -p", "continuing with iteration 6"},
        {"bmm_final", 1, 1, false, "", "Segmentation restored from the checkpoint"},
        {"bmm_final", 4, 2, true, " -p", "Segmentation restored from the checkpoint"},
        // A periodic checkpoint every iteration; interrupted inside the
        // history window, where the process exits at once: the resume starts
        // from the last checkpoint before the window (iteration 10).
        {"bmm:29", 2, 2, true, " --checkpoint-interval 0.001s", "continuing with iteration 11"},
        // The segmentation of a post-BMM checkpoint is the one of the first
        // run, so the thread change keeps the multi-threaded random streams.
        {"ncv", 2, 3, true, "", "Segmentation restored from the checkpoint"},
        // Graph clustering: its NCV model is not stored but fitted again
        {"clustering", 2, 2, true, " --cluster-method louvain", "Fitting the NCV model of the molecule clustering again"},
        {"bmm_final", 2, 4, false, " --cluster-method leiden -p", "Fitting the NCV model of the molecule clustering again"},
        // 3D
        {"bmm:10", 2, 3, true, "", "continuing with iteration 11", true},
        {"bmm_final", 3, 2, false, " -p", "Segmentation restored from the checkpoint", true},
    };
    std::map<std::string, fs::path> references;
    int i = 0;
    for (const auto& c : cases) {
        SCOPED_TRACE(c.point + " threads " + std::to_string(c.threads_first) + "->" +
                     std::to_string(c.threads_resume) + c.extra);
        const std::string& csv = c.three_d ? csv3d : csv2d;
        // Reference: the uninterrupted run (the 1-thread E-step draws differ)
        const std::string ref_key = std::to_string(c.prior) + c.extra + (c.threads_resume == 1 ? "1" : "n") +
                                    (c.three_d ? "3d" : "2d");
        if (!references.count(ref_key)) {
            const fs::path ref = tmp.path / ("ref_" + std::to_string(i));
            const auto r = baysor_cli(tmp, run_args(csv, ref, c.prior, c.threads_resume, c.extra));
            ASSERT_EQ(r.exit_code, 0) << r.out;
            references[ref_key] = ref;
        }
        const fs::path out = tmp.path / ("run_" + std::to_string(i++));
        const auto first = baysor_cli(tmp, run_args(csv, out, c.prior, c.threads_first, c.extra),
                                      "BAYSOR_TEST_INTERRUPT_AT=" + c.point);
        ASSERT_EQ(first.exit_code, 143) << first.out;
        EXPECT_NE(first.out.find("Interrupted by SIGTERM"), std::string::npos) << first.out;
        EXPECT_NE(first.out.find("To continue the run from it, run: "), std::string::npos) << first.out;
        EXPECT_NE(first.out.find("--resume"), std::string::npos);
        ASSERT_TRUE(fs::exists(out / "checkpoint" / "checkpoint.bin"));
        EXPECT_FALSE(fs::exists(out / "segmentation.csv"));

        const auto resumed = baysor_cli(tmp, run_args(csv, out, c.prior, c.threads_resume, c.extra + " --resume"));
        ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
        EXPECT_NE(resumed.out.find(c.expect), std::string::npos) << resumed.out;
        EXPECT_FALSE(fs::exists(out / "checkpoint"));
        expect_same_outputs(references[ref_key], out);
        // The log of the interrupted run is kept
        const std::string log = read_text_file(out / "segmentation_log.log");
        EXPECT_NE(log.find("Interrupted by SIGTERM"), std::string::npos);
        EXPECT_NE(log.find("resumed run"), std::string::npos);
    }
}

TEST(CliCheckpoints, ResumeRefusesChangedParametersOrInput) {
    TempDir tmp("cli_ckpt_refuse");
    const auto csv = write_molecules_csv(tmp, "mols.csv", 40);
    const fs::path out = tmp.path / "out";
    const auto first = baysor_cli(tmp, run_args(csv, out, true, 2), "BAYSOR_TEST_INTERRUPT_AT=bmm:10");
    ASSERT_EQ(first.exit_code, 143) << first.out;

    struct Refusal {
        std::string args;
        std::string message;
    };
    const auto changed_csv = write_molecules_csv(tmp, "changed.csv", 40, /*shift_first_x=*/0.5);
    const auto smaller_csv = write_molecules_csv(tmp, "smaller.csv", 39);
    const std::string base = " :cell_id --prior-segmentation-confidence 0.5 -m 10 --n-clusters 2"
                             " --count-matrix-format tsv -t 2 -o '" + out.string() + "' --resume";
    const Refusal refusals[] = {
        {"run '" + csv + "'" + base + " -s 3.5 --iters 60", "segmentation.scale = 3 in the checkpoint, 3.5 now"},
        {"run '" + csv + "'" + base + " -s 3 --iters 40", "segmentation.iters = 60 in the checkpoint, 40 now"},
        {"run '" + changed_csv + "'" + base + " -s 3 --iters 60", "the input data differ (same size"},
        {"run '" + smaller_csv + "'" + base + " -s 3 --iters 60", "the input data differ: the checkpoint has"},
    };
    for (const auto& r : refusals) {
        const auto res = baysor_cli(tmp, r.args);
        EXPECT_EQ(res.exit_code, 1) << r.args << "\n" << res.out;
        EXPECT_NE(res.out.find("Cannot resume from the checkpoint"), std::string::npos) << res.out;
        EXPECT_NE(res.out.find(r.message), std::string::npos) << res.out;
        EXPECT_TRUE(fs::exists(out / "checkpoint" / "checkpoint.bin"));
    }

    // Without --resume an existing checkpoint is reported and replaced.
    const auto fresh = baysor_cli(tmp, run_args(csv, out, true, 2));
    ASSERT_EQ(fresh.exit_code, 0) << fresh.out;
    EXPECT_NE(fresh.out.find("Found a checkpoint after segmentation iteration 10/60"), std::string::npos)
        << fresh.out;
    EXPECT_FALSE(fs::exists(out / "checkpoint"));

    // --resume without a checkpoint starts from the beginning.
    const auto none = baysor_cli(tmp, run_args(csv, tmp.path / "new", true, 2, " --resume"));
    ASSERT_EQ(none.exit_code, 0) << none.out;
    EXPECT_NE(none.out.find("no checkpoint found"), std::string::npos) << none.out;
    expect_same_outputs(out, tmp.path / "new");
}

// Output-only options cannot change the segmentation: resuming after such a
// change keeps the checkpoint, redoes only the outputs and gives the same
// segmentation. A change of a segmentation parameter is still refused.
TEST(CliCheckpoints, ResumeAfterAnOutputOnlyChange) {
    TempDir tmp("cli_ckpt_outputs");
    const auto csv = write_molecules_csv(tmp, "mols.csv", 40);
    const auto compact = tmp.write("compact.toml", "[plotting]\npolygon_style = \"compact\"\n");
    const auto smooth = tmp.write("smooth.toml",
                                  "[plotting]\npolygon_style = \"smooth\"\nmax_z_slices = 3\n"
                                  "min_pixels_per_cell = 20\nmax_plot_size = 700\n");
    const std::string base = "run '" + csv + "' :cell_id --prior-segmentation-confidence 0.5 -m 10 -s 3"
                             " --n-clusters 2 --count-matrix-format tsv --iters 60 -t 2 -p";
    const fs::path out = tmp.path / "out";
    const auto first = baysor_cli(tmp, base + " -c '" + compact + "' --keep-checkpoints -o '" +
                                           out.string() + "'");
    ASSERT_EQ(first.exit_code, 0) << first.out;
    ASSERT_TRUE(fs::exists(out / "checkpoint" / "checkpoint.bin"));
    const std::string seg = read_text_file(out / "segmentation.csv");
    const std::string stats = read_text_file(out / "segmentation_cell_stats.csv");
    ASSERT_FALSE(seg.empty());

    // Only [plotting] differs (plus --polygon-format, an output option that is
    // not part of the parameter dump): the checkpoint is reused.
    const auto resumed = baysor_cli(tmp, base + " -c '" + smooth + "' --polygon-format GeometryCollection"
                                            " --resume -o '" + out.string() + "'");
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
    EXPECT_NE(resumed.out.find("Output options changed ("), std::string::npos) << resumed.out;
    EXPECT_NE(resumed.out.find("plotting.polygon_style = \"compact\" in the checkpoint, \"smooth\" now"),
              std::string::npos) << resumed.out;
    EXPECT_NE(resumed.out.find("plotting.max_z_slices = 10 in the checkpoint, 3 now"), std::string::npos) << resumed.out;
    EXPECT_NE(resumed.out.find("Segmentation restored from the checkpoint"), std::string::npos) << resumed.out;
    EXPECT_EQ(resumed.out.find("Running segmentation ("), std::string::npos) << resumed.out;
    // The segmentation is untouched, the outputs are new.
    EXPECT_EQ(read_text_file(out / "segmentation.csv"), seg);
    EXPECT_EQ(read_text_file(out / "segmentation_cell_stats.csv"), stats);
    const std::string polygons = read_text_file(out / "segmentation_polygons_2d.json");
    EXPECT_NE(polygons.find("\"GeometryCollection\""), std::string::npos);
    // The optional stages after the segmentation ran again (with -p).
    EXPECT_NE(resumed.out.find("Computing neighborhood composition colors"), std::string::npos) << resumed.out;
    EXPECT_NE(resumed.out.find("HTML report generated"), std::string::npos) << resumed.out;
    // The resumed run consumed the checkpoint unless it is kept.
    EXPECT_FALSE(fs::exists(out / "checkpoint"));

    // A segmentation parameter still refuses the resume and keeps the file.
    const auto kept = baysor_cli(tmp, base + " -c '" + compact + "' --keep-checkpoints -o '" +
                                          (tmp.path / "out2").string() + "'");
    ASSERT_EQ(kept.exit_code, 0) << kept.out;
    const auto refused = baysor_cli(tmp, "run '" + csv + "' :cell_id --prior-segmentation-confidence 0.5"
                                           " -m 10 -s 3.5 --n-clusters 2 --count-matrix-format tsv --iters 60"
                                           " -t 2 -p -c '" + smooth + "' --resume -o '" +
                                           (tmp.path / "out2").string() + "'");
    EXPECT_EQ(refused.exit_code, 1) << refused.out;
    EXPECT_NE(refused.out.find("Cannot resume from the checkpoint"), std::string::npos) << refused.out;
    EXPECT_NE(refused.out.find("segmentation.scale = 3 in the checkpoint, 3.5 now"), std::string::npos)
        << refused.out;
    EXPECT_TRUE(fs::exists(tmp.path / "out2" / "checkpoint" / "checkpoint.bin"));

    // Also at a mid-iteration checkpoint: the remaining iterations run and the
    // outputs are written with the new style.
    const fs::path out3 = tmp.path / "out3";
    const auto interrupted = baysor_cli(tmp, base + " -c '" + compact + "' -o '" + out3.string() + "'",
                                        "BAYSOR_TEST_INTERRUPT_AT=bmm:10");
    ASSERT_EQ(interrupted.exit_code, 143) << interrupted.out;
    const auto mid = baysor_cli(tmp, base + " -c '" + smooth + "' --resume -o '" + out3.string() + "'");
    ASSERT_EQ(mid.exit_code, 0) << mid.out;
    EXPECT_NE(mid.out.find("continuing with iteration 11"), std::string::npos) << mid.out;
    EXPECT_NE(mid.out.find("Output options changed ("), std::string::npos) << mid.out;
    EXPECT_EQ(read_text_file(out3 / "segmentation.csv"), seg);
    EXPECT_EQ(read_text_file(out3 / "segmentation_cell_stats.csv"), stats);
    EXPECT_NE(read_text_file(out3 / "segmentation_polygons_2d.json").find("\"FeatureCollection\""),
              std::string::npos);
}

TEST(CliCheckpoints, InterruptWithoutCheckpoints) {
    TempDir tmp("cli_ckpt_nockpt");
    const auto csv = write_molecules_csv(tmp, "mols.csv", 40);
    const auto r = baysor_cli(tmp, run_args(csv, tmp.path / "out", true, 2, " --no-checkpoints"),
                              "BAYSOR_TEST_INTERRUPT_AT=bmm:10");
    EXPECT_EQ(r.exit_code, 143) << r.out;
    EXPECT_NE(r.out.find("Interrupted by SIGTERM during segmentation"), std::string::npos) << r.out;
    EXPECT_FALSE(fs::exists(tmp.path / "out" / "checkpoint"));
    // The log and the parameter dump are written from the start.
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "segmentation_log.log"));
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "segmentation_params.dump.toml"));
    EXPECT_NE(read_text_file(tmp.path / "out" / "segmentation_log.log").find("Loading data"), std::string::npos);
}

TEST(CliCheckpoints, NoCheckpointsWarnsAboutAStaleCheckpoint) {
    TempDir tmp("cli_ckpt_stale");
    const auto csv = write_molecules_csv(tmp, "mols.csv", 40);
    const fs::path out = tmp.path / "out";
    const auto first = baysor_cli(tmp, run_args(csv, out, true, 2), "BAYSOR_TEST_INTERRUPT_AT=bmm:10");
    ASSERT_EQ(first.exit_code, 143) << first.out;
    const fs::path ckpt = out / "checkpoint" / "checkpoint.bin";
    ASSERT_TRUE(fs::exists(ckpt));
    const std::string before = read_text_file(ckpt);

    // A run with --no-checkpoints says that the checkpoint of the interrupted
    // run is there, and neither uses nor replaces it.
    const auto r = baysor_cli(tmp, run_args(csv, out, true, 2, " --no-checkpoints"));
    ASSERT_EQ(r.exit_code, 0) << r.out;
    EXPECT_NE(r.out.find("Found a checkpoint after segmentation iteration 10/"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("It is not used and is not replaced"), std::string::npos) << r.out;
    EXPECT_EQ(read_text_file(ckpt), before);

    // The checkpoint is still resumable.
    const auto resumed = baysor_cli(tmp, run_args(csv, out, true, 2, " --resume"));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
    EXPECT_NE(resumed.out.find("Resuming from the checkpoint after segmentation iteration 10/"),
              std::string::npos) << resumed.out;
}

TEST(CliCheckpoints, SigtermStopsAtTheNextIterationAndResumes) {
    TempDir tmp("cli_ckpt_sigterm");
    const auto csv = write_molecules_csv(tmp, "mols.csv", 40);
    const fs::path ref = tmp.path / "ref";
    const auto r = baysor_cli(tmp, run_args(csv, ref, true, 2, "", 1500));
    ASSERT_EQ(r.exit_code, 0) << r.out;

    const fs::path out = tmp.path / "out";
    const pid_t pid = fork();
    if (pid == 0) {
        const std::string log = (tmp.path / "sigterm.out").string();
        // Debug level: the per-iteration lines show when the iterations are under way.
        const std::string cmd = "exec env BAYSOR_LOG_LEVEL=debug '" + std::string(BAYSOR_CLI_PATH) + "' " +
                                run_args(csv, out, true, 2, "", 1500) + " > '" + log + "' 2>&1";
        execl("/bin/sh", "sh", "-c", cmd.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    // Wait until the segmentation is under way, then send SIGTERM.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    bool started = false;
    while (std::chrono::steady_clock::now() < deadline) {
        if (read_text_file(out / "segmentation_log.log").find("Iter  100/1500") != std::string::npos) {
            started = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    kill(pid, SIGTERM);
    int status = 0;
    waitpid(pid, &status, 0);
    ASSERT_TRUE(started);
    ASSERT_TRUE(WIFEXITED(status));
    const std::string first = read_text_file(tmp.path / "sigterm.out");
    ASSERT_EQ(WEXITSTATUS(status), 143) << first;
    EXPECT_NE(first.find("Received SIGTERM: stopping after the current iteration"), std::string::npos) << first;
    EXPECT_TRUE(std::regex_search(first, std::regex("Checkpoint saved after segmentation iteration [0-9]+/1500")))
        << first;

    const auto resumed = baysor_cli(tmp, run_args(csv, out, true, 2, " --resume", 1500));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
    expect_same_outputs(ref, out);
}

TEST(CliCheckpoints, OptionalStageFailuresKeepTheCoreOutputs) {
    TempDir tmp("cli_ckpt_optional");
    const auto csv = write_molecules_csv(tmp, "mols.csv", 40);
    struct Failure {
        std::string point;
        std::string message;
        std::string missing;   // output that is not written
    };
    const Failure failures[] = {
        {"ncv", "Error during neighborhood composition colors: simulated failure", ""},
        {"ncv:oom", "Out of memory during neighborhood composition colors", ""},
        {"polygons", "Error during cell polygons: simulated failure", "segmentation_polygons_2d.json"},
        {"report", "Error during the HTML report: simulated failure", "report.html"},
    };
    int i = 0;
    for (const auto& f : failures) {
        SCOPED_TRACE(f.point);
        const fs::path out = tmp.path / ("out_" + std::to_string(i++));
        const auto r = baysor_cli(tmp, run_args(csv, out, true, 2, " -p"), "BAYSOR_TEST_FAIL_AT=" + f.point);
        EXPECT_EQ(r.exit_code, 3) << r.out;
        EXPECT_NE(r.out.find(f.message), std::string::npos) << r.out;
        EXPECT_NE(r.out.find("The run completed with errors"), std::string::npos) << r.out;
        EXPECT_NE(r.out.find("To redo the failed steps without repeating the segmentation, run:"),
                  std::string::npos) << r.out;
        for (const char* core : {"segmentation.csv", "segmentation_cell_stats.csv", "segmentation_counts.tsv",
                                 "segmentation_params.dump.toml"}) {
            EXPECT_TRUE(fs::exists(out / core)) << core;
        }
        if (!f.missing.empty()) EXPECT_FALSE(fs::exists(out / f.missing));
        if (f.point.rfind("ncv", 0) == 0) {
            const std::string header = read_text_file(out / "segmentation.csv").substr(0, 200);
            EXPECT_EQ(header.find("ncv_color"), std::string::npos) << header;
        }
        // The checkpoint is kept: the optional steps can be redone without the segmentation.
        EXPECT_TRUE(fs::exists(out / "checkpoint" / "checkpoint.bin"));
    }

    // Redo after the NCV failure
    const fs::path ref = tmp.path / "ref";
    ASSERT_EQ(baysor_cli(tmp, run_args(csv, ref, true, 2, " -p")).exit_code, 0);
    const auto redo = baysor_cli(tmp, run_args(csv, tmp.path / "out_0", true, 2, " -p --resume"));
    ASSERT_EQ(redo.exit_code, 0) << redo.out;
    EXPECT_NE(redo.out.find("Segmentation restored from the checkpoint"), std::string::npos) << redo.out;
    expect_same_outputs(ref, tmp.path / "out_0");
}

TEST(CliCheckpoints, FailedWritesExitWithAnErrorNamingTheFile) {
    TempDir tmp("cli_ckpt_write");
    const auto csv = write_molecules_csv(tmp, "mols.csv", 600);
    const fs::path out = tmp.path / "out";
    // The molecule table (about 250 kB) exceeds the file-size limit (256
    // blocks of 512 bytes); the log, the parameters and the checkpoints do not.
    const auto r = baysor_cli(tmp, run_args(csv, out, true, 2, " --skip-ncv-color"), "",
                              "trap '' XFSZ; ulimit -f 256");
    EXPECT_EQ(r.exit_code, 1) << r.out;
    EXPECT_NE(r.out.find("Error during writing the molecule table: Could not write '" +
                         (out / "segmentation.csv").string() + "'"), std::string::npos) << r.out;
    EXPECT_FALSE(fs::exists(out / "segmentation.csv"));
    EXPECT_FALSE(fs::exists(out / "segmentation.csv.tmp"));
    EXPECT_FALSE(fs::exists(out / "segmentation_counts.tsv"));
    EXPECT_NE(r.out.find("To continue the run from it, run: "), std::string::npos) << r.out;

    // Once there is space again, the run resumes after the segmentation.
    const auto resumed = baysor_cli(tmp, run_args(csv, out, true, 2, " --skip-ncv-color --resume"));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.out;
    const fs::path ref = tmp.path / "ref";
    ASSERT_EQ(baysor_cli(tmp, run_args(csv, ref, true, 2, " --skip-ncv-color")).exit_code, 0);
    expect_same_outputs(ref, out);

    // An unwritable output directory fails at the start.
    fs::create_directories(tmp.path / "ro");
    tmp.write("ro/file", "x");
    const auto ro = baysor_cli(tmp, run_args(csv, tmp.path / "ro" / "file" / "out", true, 2));
    EXPECT_EQ(ro.exit_code, 1);
    EXPECT_NE(ro.out.find("Could not create output directory"), std::string::npos) << ro.out;
    EXPECT_EQ(ro.out.find("Loading data"), std::string::npos) << ro.out;
}

// A checkpoint whose payload is corrupted (its header is intact) is found
// only while it is read: the run stops without a resume hint, which would
// fail the same way again.
TEST(CliCheckpoints, CorruptedPayloadIsRefusedWithoutAResumeHint) {
    TempDir tmp("cli_ckpt_corrupt");
    const auto csv = write_molecules_csv(tmp, "mols.csv", 40);
    const fs::path out = tmp.path / "out";
    const auto first = baysor_cli(tmp, run_args(csv, out, true, 2), "BAYSOR_TEST_INTERRUPT_AT=bmm:10");
    ASSERT_EQ(first.exit_code, 143) << first.out;
    const fs::path ckpt = out / "checkpoint" / "checkpoint.bin";
    std::string bytes = read_text_file(ckpt);
    ASSERT_GT(bytes.size(), 4u);
    bytes[bytes.size() / 2] ^= 0x5a;  // a byte of the compressed payload, not of the header
    std::ofstream(ckpt, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));

    const auto resumed = baysor_cli(tmp, run_args(csv, out, true, 2, " --resume"));
    EXPECT_EQ(resumed.exit_code, 1) << resumed.out;
    EXPECT_NE(resumed.out.find("Cannot resume from the checkpoint '" + ckpt.string() + "'"), std::string::npos)
        << resumed.out;
    EXPECT_NE(resumed.out.find("corrupted"), std::string::npos) << resumed.out;
    EXPECT_NE(resumed.out.find("run without --resume"), std::string::npos) << resumed.out;
    EXPECT_EQ(resumed.out.find("To continue the run from it"), std::string::npos) << resumed.out;
}

#endif  // !_WIN32 && BAYSOR_CLI_PATH

} // namespace
