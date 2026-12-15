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
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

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

#ifdef __linux__
// RUNCTL-9: a reader whose constructor throws (not a checkpoint, truncated, another version) closes its file.
TEST(CheckpointIo, RefusedOpenClosesTheFile) {
    TempDir tmp("ckpt_fd");
    const std::string path = tmp.write("text.bin", "hello world, this is not a checkpoint");
    auto open_files = [] {
        return std::distance(fs::directory_iterator("/proc/self/fd"), fs::directory_iterator{});
    };
    const auto before = open_files();
    for (int i = 0; i < 10; ++i) {
        EXPECT_THROW(baysor::CompressedReader r(path), baysor::CheckpointFormatError);
        EXPECT_THROW(baysor::CompressedReader::read_manifest(path), baysor::CheckpointFormatError);
    }
    EXPECT_EQ(open_files(), before);
}
#endif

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
    // Version 9: the BMM state drops the per-component segment maps (format 8
    // stored them with their bucket count; earlier formats differ too).
    EXPECT_EQ(static_cast<unsigned char>(bytes[8]), 9u);
    EXPECT_EQ(bytes[9] | bytes[10] | bytes[11], 0);
    {
        baysor::CompressedReader r(path);
        EXPECT_EQ(r.pod<std::int32_t>(), 1);
        r.expect_end();
    }
    for (int version : {8, 7, 6, 10}) {
        bytes[8] = static_cast<char>(version);
        const std::string other = tmp.file("v" + std::to_string(version) + ".bin");
        std::ofstream(other, std::ios::binary).write(bytes.data(), bytes.size());
        try {
            baysor::CompressedReader r(other);
            FAIL() << "expected a format-version refusal of version " << version;
        } catch (const baysor::CheckpointFormatError& e) {
            EXPECT_NE(std::string(e.what()).find("format version " + std::to_string(version) +
                                                 " is not supported by this Baysor (it reads version 9)"),
                      std::string::npos)
                << e.what();
        }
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

// RUNCTL-5: payloads around k x 4 MiB (the compression block) for k = 1, 2, and an empty one, written by
// RunCheckpoints::save() and read back by the --resume side (start, reader, finish_reading), which
// requires exactly one end marker followed by the end of the file.
TEST(CheckpointIo, PayloadsAtTheBlockBoundaryAreResumed) {
    TempDir tmp("ckpt_block_boundary");
    const auto mols = make_molecules(10, false);
    constexpr std::size_t kBlock = 4u << 20;
    std::vector<std::size_t> sizes = {0};
    for (std::size_t k : {1, 2}) {
        for (std::size_t n : {k * kBlock - 1, k * kBlock, k * kBlock + 1}) sizes.push_back(n);
    }
    for (const std::size_t n : sizes) {
        SCOPED_TRACE(n);
        std::vector<unsigned char> payload(n);
        for (std::size_t i = 0; i < n; ++i) payload[i] = static_cast<unsigned char>((i * 131) ^ (i >> 13));
        baysor::CheckpointOptions opts;
        opts.dir = tmp.file("ckpt_" + std::to_string(n));
        {
            baysor::RunCheckpoints writer(opts, "resume", "test");
            writer.start(mols, "", 1);
            ASSERT_TRUE(writer.save(baysor::CheckpointStage::BmmFinal, 0, 0, [&](baysor::CompressedWriter& w) {
                w.write(payload.data(), payload.size());
            }));
        }
        opts.resume = true;
        baysor::RunCheckpoints reader(opts, "resume", "test");
        reader.start(mols, "", 1);
        ASSERT_EQ(reader.resume_stage(), baysor::CheckpointStage::BmmFinal);
        std::vector<unsigned char> back(n);
        reader.reader().read(back.data(), back.size());
        EXPECT_TRUE(back == payload);
        EXPECT_NO_THROW(reader.finish_reading());
    }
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

/// `after_iteration` callback of bmm() that writes the BMM state after
/// iteration `save_at` (a checkpoint must be possible there).
auto save_state_at(int save_at, std::string path, baysor::BmmData<2>& data) {
    return [save_at, path = std::move(path), &data](int iter, bool can_checkpoint) {
        if (iter != save_at) return;
        ASSERT_TRUE(can_checkpoint);
        baysor::CompressedWriter w(path, "{}");
        baysor::write_bmm_state(w, data);
        w.finish();
    };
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

/// The two halves of a resume test: the options of each run, its summary
/// and the outcome the tests compare.
struct ResumeRun {
    baysor::BmmOptions full_opts;
    baysor::BmmOptions resumed_opts;
    baysor::BmmHistorySummary full_summary;
    baysor::BmmHistorySummary resumed_summary;
    BmmOutcome full;
    BmmOutcome resumed;
    std::size_t resumed_trace_size = 0;
};

/// Run to the end, saving the state after iteration `save_at`, then resume
/// from that state in a fresh initialization with the RNG reset to another
/// seed (the checkpoint must restore it).
ResumeRun run_and_resume(const baysor::MoleculeData& mols, double prior_confidence, int save_at,
                         const baysor::BmmOptions& opts, int threads_save = 2,
                         int threads_resume = 2,
                         baysor::ExpectedCountsAccumulator* acc_full = nullptr,
                         baysor::ExpectedCountsAccumulator* acc_resumed = nullptr) {
    GlobalRngGuard rng_guard;
    TempDir tmp("bmm_resume");
    const std::string path = tmp.file("state.bin");
    ResumeRun out;
    out.full_opts = opts;
    out.resumed_opts = opts;
    {
        PoolSizeGuard pool(threads_save);
        baysor::reset_global_xoshiro_rng(11);
        auto full = init_bmm(mols, prior_confidence);
        if (acc_full) full.expected_counts = acc_full;
        out.full_opts.after_iteration = save_state_at(save_at, path, full);
        out.full_summary = baysor::bmm(full, out.full_opts);
        out.full = outcome_of(full, out.full_summary);
    }
    EXPECT_TRUE(fs::exists(path));

    PoolSizeGuard pool(threads_resume);
    baysor::reset_global_xoshiro_rng(999);  // the checkpoint must restore it
    auto resumed = init_bmm(mols, prior_confidence);
    if (acc_resumed) resumed.expected_counts = acc_resumed;
    baysor::CompressedReader r(path);
    baysor::read_bmm_state(r, resumed);
    r.expect_end();
    out.resumed_trace_size = resumed.change_frac_trace.size();
    out.resumed_opts.start_iter = save_at + 1;
    out.resumed_summary = baysor::bmm(resumed, out.resumed_opts);
    out.resumed = outcome_of(resumed, out.resumed_summary);
    return out;
}

void expect_same_accumulators(const baysor::ExpectedCountsAccumulator& a,
                              const baysor::ExpectedCountsAccumulator& b) {
    ASSERT_EQ(a.size(), b.size());
    for (int m = 0; m < a.size(); ++m) {
        ASSERT_EQ(a.noise_sum(m), b.noise_sum(m)) << m;
        for (int k = 0; k < baysor::ExpectedCountsAccumulator::kSlots; ++k) {
            ASSERT_EQ(a.slot_guid(m, k), b.slot_guid(m, k)) << m;
            ASSERT_EQ(a.slot_sum(m, k), b.slot_sum(m, k)) << m;
        }
    }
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
    const auto mols = make_molecules(60, c.prior);
    const ResumeRun run = run_and_resume(mols, c.prior_confidence, c.save_at, bmm_options(),
                                         c.threads_save, c.threads_resume);
    expect_same(run.full, run.resumed);
}

TEST(BmmCheckpoint, ResumeIsByteIdentical) {
    const BmmResumeCase cases[] = {
        {4, 4, false, 0.5, 12},
        {4, 2, false, 0.5, 20},
        {2, 8, true, 0.5, 9},
        {1, 1, false, 0.5, 15},
        {1, 1, true, 0.5, 21},
        {1, 4, true, 0.5, 20},
        {3, 2, true, 1.0, 30},
        {4, 4, false, 0.5, kIters - kDepth},  // last iteration before the history window
    };
    for (const auto& c : cases) check_bmm_resume(c);
}

TEST(BmmCheckpoint, PerComponentSegmentMapsAreNotStored) {
    // The maps are bookkeeping of the E-step, rebuilt from the grouping before
    // every iteration; the checkpoint does not carry them.
    const auto mols = make_molecules(30, true);
    auto data = init_bmm(mols, 0.5);
    ASSERT_FALSE(data.components.empty());
    bool any_map = false;
    for (const auto& c : data.components) any_map |= !c.n_molecules_per_segment.empty();
    ASSERT_TRUE(any_map);
    TempDir tmp("bmm_no_maps");
    {
        baysor::CompressedWriter w(tmp.file("state.bin"), "{}");
        baysor::write_bmm_state(w, data);
        w.finish();
    }
    auto resumed = init_bmm(mols, 0.5);
    baysor::CompressedReader r(tmp.file("state.bin"));
    baysor::read_bmm_state(r, resumed);
    r.expect_end();
    EXPECT_EQ(resumed.n_molecules_per_segment, data.n_molecules_per_segment);
    EXPECT_EQ(resumed.main_segment_per_cell, data.main_segment_per_cell);
    for (const auto& c : resumed.components) EXPECT_TRUE(c.n_molecules_per_segment.empty());
    resumed.update_n_mols_per_segment();
    for (std::size_t ci = 0; ci < resumed.components.size(); ++ci) {
        auto a = resumed.components[ci].n_molecules_per_segment;
        auto b = data.components[ci].n_molecules_per_segment;
        std::vector<std::pair<int, int>> av(a.begin(), a.end()), bv(b.begin(), b.end());
        std::sort(av.begin(), av.end());
        std::sort(bv.begin(), bv.end());
        EXPECT_EQ(av, bv) << ci;
    }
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

// bmm() derives the stability line from the loop's change series and the cell
// lifespans from the assignment history right after the vote, then releases the
// history; nothing below the vote reads it. The summary must equal the values
// derived from those two.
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
            std::vector<double> change_fracs;
            baysor::BmmOptions opts = bmm_options();
            opts.after_iteration = [&](int iter, bool) {
                if (iter == kIters) {
                    history = data.assignment_history;
                    change_fracs = data.change_frac_trace;
                }
            };
            const auto summary = baysor::bmm(data, opts);
            EXPECT_TRUE(data.assignment_history.empty());
            ASSERT_FALSE(history.empty());
            EXPECT_EQ(summary.stability.history_window, static_cast<int>(history.size()));

            const auto ref_stability = baysor::estimate_stability(
                change_fracs, static_cast<int>(history.size()), data.n_components_trace,
                /*min_molecules_display=*/10);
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
                const int g = data.components[ci].guid;
                EXPECT_EQ(summary.cell_lifespan[static_cast<std::size_t>(ci)],
                          g < static_cast<int>(lifespans.size()) ? lifespans[g] : -1);
            }
        }
    }
}

// Negative control: a resume that loses a piece of the restored state
// (here the component positions) diverges. Shows that the test above can
// detect a missing piece of state.
TEST(BmmCheckpoint, NegativeControlWithoutRestoredState) {
    GlobalRngGuard rng_guard;
    PoolSizeGuard pool(1);
    TempDir tmp("bmm_negctl");
    const std::string path = tmp.file("state.bin");
    const auto mols = make_molecules(60, false);
    constexpr int save_at = 10;

    baysor::reset_global_xoshiro_rng(11);
    auto data = init_bmm(mols, 0.5);
    baysor::BmmOptions opts = bmm_options();
    opts.after_iteration = save_state_at(save_at, path, data);
    const auto full = outcome_of(data, baysor::bmm(data, opts));

    auto resumed = init_bmm(mols, 0.5);
    baysor::CompressedReader r(path);
    baysor::read_bmm_state(r, resumed);
    ASSERT_FALSE(resumed.components.empty());
    resumed.components[0].position_params.mu(0) += 1000.0;
    baysor::BmmOptions opts2 = bmm_options();
    opts2.start_iter = save_at + 1;
    EXPECT_NE(full.result.assignment,
              outcome_of(resumed, baysor::bmm(resumed, opts2)).result.assignment);
}

// ============================================================================
// --iters auto: the plateau stop at the library level
// ============================================================================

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
    baysor::BmmOptions fixed_opts = bmm_options();
    fixed_opts.n_iters = 15 + kDepth;
    const auto fixed_summary = baysor::bmm(fixed, fixed_opts);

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
    const auto mols = make_molecules(60, true);
    for (const int save_at : {9, 12, 15}) {
        SCOPED_TRACE("save at " + std::to_string(save_at));
        baysor::BmmOptions opts = bmm_options();
        opts.plateau = quick_plateau();
        const ResumeRun run = run_and_resume(mols, 0.5, save_at, opts);
        ASSERT_EQ(run.full_opts.plateau_iter, 15);
        EXPECT_EQ(run.resumed_trace_size, static_cast<size_t>(save_at));
        EXPECT_EQ(run.resumed_opts.plateau_iter, 15);
        EXPECT_EQ(run.resumed_opts.end_iter, 15 + kDepth);
        expect_same(run.full, run.resumed);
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
    s.n_components_trace = {{1, 2}, {5, 3, 4, 2}};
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
    const auto mols = make_molecules(60, true);
    for (const int save_at : {12, kIters - kDepth}) {
        SCOPED_TRACE("save at " + std::to_string(save_at));
        baysor::ExpectedCountsAccumulator acc_full, acc_resumed;
        const ResumeRun run = run_and_resume(mols, 0.5, save_at, bmm_options(), 2, 2,
                                             &acc_full, &acc_resumed);
        ASSERT_EQ(acc_full.size(), mols.n_molecules());
        expect_same_accumulators(acc_full, acc_resumed);
        double total = 0.0;
        for (int m = 0; m < acc_full.size(); ++m) {
            total += acc_full.noise_sum(m);
            for (int k = 0; k < baysor::ExpectedCountsAccumulator::kSlots; ++k) {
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

} // namespace
