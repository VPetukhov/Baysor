// `baysor run` checkpoint, resume and interrupt behaviour end to end: the
// resume matrix (every stage checkpoint and a mid-BMM checkpoint give the
// outputs of the uninterrupted run, and the option checks refuse or accept a
// resume), the automatic crop with --resume, SIGTERM, optional-stage
// failures and failed writes.  Library-level resume is in test_checkpoints.cpp.

#include <gtest/gtest.h>

#include "test_cov_helpers.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;
using baysor_test::expect_same_outputs;
using baysor_test::read_text_file;
using baysor_test::resume_run_args;
using baysor_test::TempDir;
using baysor_test::write_cells_csv;
using baysor_test::cli::run_cli;

// ============================================================================
// End-to-end CLI runs (POSIX, need the baysor binary)
// ============================================================================

struct CliResumeCase {
    std::string point;     // BAYSOR_TEST=interrupt_at=
    int threads_first;
    int threads_resume;
    bool prior;
    std::string extra;     // extra arguments of both runs
    std::string expect;    // expected in the resumed run's output
    bool three_d = false;
};

TEST(CliCheckpoints, NormalRunLeavesNoCheckpointAndKeepWorks) {
    TempDir tmp("cli_ckpt_clean");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto r = run_cli(tmp, resume_run_args(csv, tmp.path / "out", "", 2));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_NE(r.all().find("Checkpoint saved after molecule clustering"), std::string::npos) << r.all();
    EXPECT_NE(r.all().find("Checkpoint saved after segmentation (all iterations done)"), std::string::npos);
    EXPECT_FALSE(fs::exists(tmp.path / "out" / "checkpoint"));
    for (const auto& e : fs::directory_iterator(tmp.path / "out")) {
        EXPECT_EQ(e.path().string().find(".tmp"), std::string::npos) << e.path();
    }

    const auto k = run_cli(tmp, resume_run_args(csv, tmp.path / "keep", " --keep-checkpoints", 2));
    ASSERT_EQ(k.exit_code, 0) << k.all();
    EXPECT_TRUE(fs::exists(tmp.path / "keep" / "checkpoint" / "checkpoint.bin"));

    const auto n = run_cli(tmp, resume_run_args(csv, tmp.path / "none", " --no-checkpoints", 2));
    ASSERT_EQ(n.exit_code, 0) << n.all();
    EXPECT_EQ(n.all().find("Checkpoint saved"), std::string::npos);
    EXPECT_FALSE(fs::exists(tmp.path / "none" / "checkpoint"));
    expect_same_outputs(tmp.path / "out", tmp.path / "none");

    const auto bad = run_cli(tmp, resume_run_args(csv, tmp.path / "x", " --checkpoint-interval 5q", 2));
    EXPECT_EQ(bad.exit_code, 105);
    EXPECT_NE(bad.all().find("invalid duration '5q'"), std::string::npos) << bad.all();
    const auto both = run_cli(tmp, resume_run_args(csv, tmp.path / "x", " --resume --no-checkpoints", 2));
    EXPECT_NE(both.exit_code, 0);
}

TEST(CliCheckpoints, ResumeGivesTheOutputsOfTheUninterruptedRun) {
    TempDir tmp("cli_ckpt_resume");
    const auto csv2d = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto csv3d = write_cells_csv(tmp, "mols3d.csv", 3, 3, 40, /*with_z=*/true);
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
        // NCV-3: fewer clustering basis anchors than molecules; the fast colours of the resumed run read the
        // gene vectors of the same model as the uninterrupted run
        {"bmm_final", 2, 2, true, " --cluster-method leiden --cluster-basis-sample-size 100",
         "Fitting the NCV model of the molecule clustering again"},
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
            const auto r = run_cli(tmp, resume_run_args(csv, ref, c.extra, c.threads_resume, 60, c.prior));
            ASSERT_EQ(r.exit_code, 0) << r.all();
            references[ref_key] = ref;
        }
        const fs::path out = tmp.path / ("run_" + std::to_string(i++));
        const auto first = run_cli(tmp, resume_run_args(csv, out, c.extra, c.threads_first, 60, c.prior),
                                      "BAYSOR_TEST=interrupt_at=" + c.point);
        ASSERT_EQ(first.exit_code, 143) << first.all();
        EXPECT_NE(first.all().find("Interrupted by SIGTERM"), std::string::npos) << first.all();
        EXPECT_NE(first.all().find("To continue the run from it, run: "), std::string::npos) << first.all();
        EXPECT_NE(first.all().find("--resume"), std::string::npos);
        ASSERT_TRUE(fs::exists(out / "checkpoint" / "checkpoint.bin"));
        EXPECT_FALSE(fs::exists(out / "segmentation.csv"));

        const auto resumed = run_cli(tmp, resume_run_args(csv, out, c.extra + " --resume", c.threads_resume, 60, c.prior));
        ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
        EXPECT_NE(resumed.all().find(c.expect), std::string::npos) << resumed.all();
        EXPECT_FALSE(fs::exists(out / "checkpoint"));
        expect_same_outputs(references[ref_key], out);
        // Expected counts: computed when the BMM loop runs (from the start or
        // from a BMM checkpoint), restored with a post-BMM result otherwise;
        // never the hard counts.
        EXPECT_EQ(resumed.all().find("Expected counts:") != std::string::npos,
                  c.point.rfind("bmm:", 0) == 0 || c.point == "clustering") << resumed.all();
        EXPECT_NE(read_text_file(out / "segmentation_counts_expected.tsv"),
                  read_text_file(out / "segmentation_counts.tsv"));
        // The log of the interrupted run is kept
        const std::string log = read_text_file(out / "segmentation_log.log");
        EXPECT_NE(log.find("Interrupted by SIGTERM"), std::string::npos);
        EXPECT_NE(log.find("resumed run"), std::string::npos);
    }
}


/// Appends exact copies of some cell rows so the polygon stage has duplicates.
std::string with_duplicate_molecules(const TempDir& tmp, const std::string& csv,
                                     const std::string& name) {
    std::ifstream in(csv);
    std::ofstream out(tmp.path / name);
    std::string line;
    EXPECT_TRUE(std::getline(in, line));
    out << line << "\n";
    std::vector<std::string> duplicates;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        out << line << "\n";
        if (duplicates.size() < 12) {
            const std::size_t last = line.find_last_of(',');
            if (last != std::string::npos && line.substr(last + 1) != "0") duplicates.push_back(line);
        }
    }
    for (const auto& row : duplicates) out << row << "\n";
    return (tmp.path / name).string();
}

TEST(CliCheckpoints, ResumeInFinalisationGivesTheSamePolygons) {
    // E-24 / RUNNER-OD-2 (a): the polygon jitter uses a fixed local seed, so a
    // resume after the segmentation checkpoint writes the same polygons.
    TempDir tmp("cli_final_polygons");
    const std::string base_csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const std::string csv = with_duplicate_molecules(tmp, base_csv, "mols_dup.csv");
    const fs::path ref = tmp.path / "ref";
    const auto reference = run_cli(tmp, resume_run_args(csv, ref, "", 2));
    ASSERT_EQ(reference.exit_code, 0) << reference.all();
    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, resume_run_args(csv, out, "", 2),
                               "BAYSOR_TEST=interrupt_at=bmm_final");
    ASSERT_EQ(first.exit_code, 143) << first.all();
    ASSERT_TRUE(fs::exists(out / "checkpoint" / "checkpoint.bin"));
    const auto resumed = run_cli(tmp, resume_run_args(csv, out, " --resume", 2));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    EXPECT_NE(resumed.all().find("Segmentation restored from the checkpoint"), std::string::npos)
        << resumed.all();
    EXPECT_EQ(read_text_file(ref / "segmentation_polygons_2d.json"),
              read_text_file(out / "segmentation_polygons_2d.json"));
}

TEST(CliCheckpoints, ResumeRefusesChangedParametersOrInput) {
    TempDir tmp("cli_ckpt_refuse");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, resume_run_args(csv, out, "", 2), "BAYSOR_TEST=interrupt_at=bmm:10");
    ASSERT_EQ(first.exit_code, 143) << first.all();

    struct Refusal {
        std::string args;
        std::string message;
    };
    const auto changed_csv = write_cells_csv(tmp, "changed.csv", 3, 3, 40, /*with_z=*/false, 0.5);
    const auto smaller_csv = write_cells_csv(tmp, "smaller.csv", 3, 3, 39);
    const std::string base = " :cell_id --prior-segmentation-confidence 0.5 -m 10 --n-clusters 2"
                             " --count-matrix-format tsv -t 2 -o '" + out.string() + "' --resume";
    const Refusal refusals[] = {
        {"run '" + csv + "'" + base + " -s 3.5 --iters 60", "segmentation.scale = 3 in the checkpoint, 3.5 now"},
        {"run '" + csv + "'" + base + " -s 3 --iters 40", "segmentation.iters = 60 in the checkpoint, 40 now"},
        {"run '" + changed_csv + "'" + base + " -s 3 --iters 60", "the input data differ (same size"},
        {"run '" + smaller_csv + "'" + base + " -s 3 --iters 60", "the input data differ: the checkpoint has"},
    };
    for (const auto& r : refusals) {
        const auto res = run_cli(tmp, r.args);
        EXPECT_EQ(res.exit_code, 1) << r.args << "\n" << res.out;
        EXPECT_NE(res.all().find("Cannot resume from the checkpoint"), std::string::npos) << res.out;
        EXPECT_NE(res.all().find(r.message), std::string::npos) << res.out;
        EXPECT_TRUE(fs::exists(out / "checkpoint" / "checkpoint.bin"));
    }

    // Without --resume an existing checkpoint is reported and replaced.
    const auto fresh = run_cli(tmp, resume_run_args(csv, out, "", 2));
    ASSERT_EQ(fresh.exit_code, 0) << fresh.all();
    EXPECT_NE(fresh.all().find("Found a checkpoint after segmentation iteration 10/60"), std::string::npos)
        << fresh.all();
    EXPECT_FALSE(fs::exists(out / "checkpoint"));

    // --resume without a checkpoint starts from the beginning.
    const auto none = run_cli(tmp, resume_run_args(csv, tmp.path / "new", " --resume", 2));
    ASSERT_EQ(none.exit_code, 0) << none.all();
    EXPECT_NE(none.all().find("no checkpoint found"), std::string::npos) << none.all();
    expect_same_outputs(out, tmp.path / "new");

    // RUNCTL-3: the [chunks] and [components] keys do not reach a monolith run; changing them keeps the
    // checkpoint (only the parameter dump shows them).
    const fs::path out2 = tmp.path / "out2";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, out2, "", 2), "BAYSOR_TEST=interrupt_at=bmm:10").exit_code, 143);
    const auto chunk_keys = run_cli(tmp, resume_run_args(csv, out2, " --resume --keep-scratch --memory-limit 8G", 2));
    ASSERT_EQ(chunk_keys.exit_code, 0) << chunk_keys.all();
    EXPECT_NE(chunk_keys.all().find("continuing with iteration 11"), std::string::npos) << chunk_keys.all();
    expect_same_outputs(out, out2, {{std::regex("\n\\[chunks\\][^\\[]*"), ""}});
}

// Output-only options cannot change the segmentation: resuming after such a
// change keeps the checkpoint, redoes only the outputs and gives the same
// segmentation. A change of a segmentation parameter is still refused.
TEST(CliCheckpoints, ResumeAfterAnOutputOnlyChange) {
    TempDir tmp("cli_ckpt_outputs");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto compact = tmp.write("compact.toml", "[plotting]\npolygon_style = \"compact\"\n");
    const auto smooth = tmp.write("smooth.toml",
                                  "[plotting]\npolygon_style = \"smooth\"\nmax_z_slices = 3\n");
    const std::string base = "run '" + csv + "' :cell_id --prior-segmentation-confidence 0.5 -m 10 -s 3"
                             " --n-clusters 2 --count-matrix-format tsv --iters 60 -t 2 -p";
    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, base + " -c '" + compact + "' --keep-checkpoints -o '" +
                                           out.string() + "'");
    ASSERT_EQ(first.exit_code, 0) << first.all();
    ASSERT_TRUE(fs::exists(out / "checkpoint" / "checkpoint.bin"));
    const std::string seg = read_text_file(out / "segmentation.csv");
    const std::string stats = read_text_file(out / "segmentation_cell_stats.csv");
    ASSERT_FALSE(seg.empty());

    // Only [plotting] differs (plus --polygon-format, an output option that is
    // not part of the parameter dump): the checkpoint is reused.
    const auto resumed = run_cli(tmp, base + " -c '" + smooth + "' --polygon-format GeometryCollection"
                                            " --resume -o '" + out.string() + "'");
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    EXPECT_NE(resumed.all().find("Output options changed ("), std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find("plotting.polygon_style = \"compact\" in the checkpoint, \"smooth\" now"),
              std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find("plotting.max_z_slices = 10 in the checkpoint, 3 now"), std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find("Segmentation restored from the checkpoint"), std::string::npos) << resumed.all();
    EXPECT_EQ(resumed.all().find("Running segmentation ("), std::string::npos) << resumed.all();
    // The segmentation is untouched, the outputs are new.
    EXPECT_EQ(read_text_file(out / "segmentation.csv"), seg);
    EXPECT_EQ(read_text_file(out / "segmentation_cell_stats.csv"), stats);
    const std::string polygons = read_text_file(out / "segmentation_polygons_2d.json");
    EXPECT_NE(polygons.find("\"GeometryCollection\""), std::string::npos);
    // The optional stages after the segmentation ran again (with -p).
    EXPECT_NE(resumed.all().find("Computing neighborhood composition colors"), std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find("HTML report generated"), std::string::npos) << resumed.all();
    // The resumed run consumed the checkpoint unless it is kept.
    EXPECT_FALSE(fs::exists(out / "checkpoint"));

    // A segmentation parameter still refuses the resume and keeps the file.
    const auto kept = run_cli(tmp, base + " -c '" + compact + "' --keep-checkpoints -o '" +
                                          (tmp.path / "out2").string() + "'");
    ASSERT_EQ(kept.exit_code, 0) << kept.out;
    const auto refused = run_cli(tmp, "run '" + csv + "' :cell_id --prior-segmentation-confidence 0.5"
                                           " -m 10 -s 3.5 --n-clusters 2 --count-matrix-format tsv --iters 60"
                                           " -t 2 -p -c '" + smooth + "' --resume -o '" +
                                           (tmp.path / "out2").string() + "'");
    EXPECT_EQ(refused.exit_code, 1) << refused.all();
    EXPECT_NE(refused.all().find("Cannot resume from the checkpoint"), std::string::npos) << refused.all();
    EXPECT_NE(refused.all().find("segmentation.scale = 3 in the checkpoint, 3.5 now"), std::string::npos)
        << refused.all();
    EXPECT_TRUE(fs::exists(tmp.path / "out2" / "checkpoint" / "checkpoint.bin"));

    // Also at a mid-iteration checkpoint: the remaining iterations run and the
    // outputs are written with the new style.
    const fs::path out3 = tmp.path / "out3";
    const auto interrupted = run_cli(tmp, base + " -c '" + compact + "' -o '" + out3.string() + "'",
                                        "BAYSOR_TEST=interrupt_at=bmm:10");
    ASSERT_EQ(interrupted.exit_code, 143) << interrupted.all();
    const auto mid = run_cli(tmp, base + " -c '" + smooth + "' --resume -o '" + out3.string() + "'");
    ASSERT_EQ(mid.exit_code, 0) << mid.all();
    EXPECT_NE(mid.all().find("continuing with iteration 11"), std::string::npos) << mid.all();
    EXPECT_NE(mid.all().find("Output options changed ("), std::string::npos) << mid.all();
    EXPECT_EQ(read_text_file(out3 / "segmentation.csv"), seg);
    EXPECT_EQ(read_text_file(out3 / "segmentation_cell_stats.csv"), stats);
    EXPECT_NE(read_text_file(out3 / "segmentation_polygons_2d.json").find("\"FeatureCollection\""),
              std::string::npos);
}

TEST(CliCheckpoints, InterruptWithoutCheckpoints) {
    TempDir tmp("cli_ckpt_nockpt");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto r = run_cli(tmp, resume_run_args(csv, tmp.path / "out", " --no-checkpoints", 2),
                              "BAYSOR_TEST=interrupt_at=bmm:10");
    EXPECT_EQ(r.exit_code, 143) << r.all();
    EXPECT_NE(r.all().find("Interrupted by SIGTERM during segmentation"), std::string::npos) << r.all();
    EXPECT_FALSE(fs::exists(tmp.path / "out" / "checkpoint"));
    // The log and the parameter dump are written from the start.
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "segmentation_log.log"));
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "segmentation_params.dump.toml"));
    EXPECT_NE(read_text_file(tmp.path / "out" / "segmentation_log.log").find("Loading data"), std::string::npos);
}

TEST(CliCheckpoints, NoCheckpointsWarnsAboutAStaleCheckpoint) {
    TempDir tmp("cli_ckpt_stale");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, resume_run_args(csv, out, "", 2), "BAYSOR_TEST=interrupt_at=bmm:10");
    ASSERT_EQ(first.exit_code, 143) << first.all();
    const fs::path ckpt = out / "checkpoint" / "checkpoint.bin";
    ASSERT_TRUE(fs::exists(ckpt));
    const std::string before = read_text_file(ckpt);

    // A run with --no-checkpoints says that the checkpoint of the interrupted
    // run is there, and neither uses nor replaces it.
    const auto r = run_cli(tmp, resume_run_args(csv, out, " --no-checkpoints", 2));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_NE(r.all().find("Found a checkpoint after segmentation iteration 10/"), std::string::npos) << r.all();
    EXPECT_NE(r.all().find("It is not used and is not replaced"), std::string::npos) << r.all();
    EXPECT_EQ(read_text_file(ckpt), before);

    // The checkpoint is still resumable.
    const auto resumed = run_cli(tmp, resume_run_args(csv, out, " --resume", 2));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    EXPECT_NE(resumed.all().find("Resuming from the checkpoint after segmentation iteration 10/"),
              std::string::npos) << resumed.all();
}

// A real SIGTERM stops the run at the next iteration boundary, saves a
// checkpoint and exits with 143. The run has no vote window to reach
// (--iters 100000), so the signal always lands where a checkpoint is
// possible; the resume itself is covered by the tests above.
TEST(CliCheckpoints, SigtermStopsAtTheNextIterationAndSavesACheckpoint) {
    TempDir tmp("cli_ckpt_sigterm");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    const std::string log = (tmp.path / "sigterm.out").string();
    // Debug level: the per-iteration lines show when the iterations are under way.
    const std::string cmd = "exec env BAYSOR_LOG_LEVEL=debug '" + std::string(BAYSOR_CLI_PATH) + "' " +
                            resume_run_args(csv, out, "", 2, 100000) + " > '" + log + "' 2>&1";
    const pid_t pid = fork();
    if (pid == 0) {
        execl("/bin/sh", "sh", "-c", cmd.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    // Wait until the segmentation is under way, then send SIGTERM.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    bool started = false;
    while (std::chrono::steady_clock::now() < deadline) {
        if (read_text_file(out / "segmentation_log.log").find("Iter  100/100000") != std::string::npos) {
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
    const std::string first = read_text_file(log);
    ASSERT_EQ(WEXITSTATUS(status), 143) << first;
    EXPECT_NE(first.find("Received SIGTERM: stopping at the next safe point"), std::string::npos) << first;
    EXPECT_TRUE(std::regex_search(first, std::regex("Checkpoint saved after segmentation iteration [0-9]+/100000")))
        << first;
    EXPECT_TRUE(fs::exists(out / "checkpoint" / "checkpoint.bin"));
}

TEST(CliCheckpoints, OptionalStageFailuresKeepTheCoreOutputs) {
    TempDir tmp("cli_ckpt_optional");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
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
        const auto r = run_cli(tmp, resume_run_args(csv, out, " -p", 2), "BAYSOR_TEST=fail_at=" + f.point);
        EXPECT_EQ(r.exit_code, 3) << r.all();
        EXPECT_NE(r.all().find(f.message), std::string::npos) << r.all();
        EXPECT_NE(r.all().find("The run completed with errors"), std::string::npos) << r.all();
        EXPECT_NE(r.all().find("To redo the failed steps without repeating the segmentation, run:"),
                  std::string::npos) << r.all();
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
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, ref, " -p", 2)).exit_code, 0);
    const auto redo = run_cli(tmp, resume_run_args(csv, tmp.path / "out_0", " -p --resume", 2));
    ASSERT_EQ(redo.exit_code, 0) << redo.out;
    EXPECT_NE(redo.all().find("Segmentation restored from the checkpoint"), std::string::npos) << redo.out;
    expect_same_outputs(ref, tmp.path / "out_0");
}

TEST(CliCheckpoints, FailedWritesExitWithAnErrorNamingTheFile) {
    TempDir tmp("cli_ckpt_write");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3, 700);
    const fs::path out = tmp.path / "out";
    // The molecule table (about 250 kB) exceeds the file-size limit (256
    // blocks of 512 bytes); the log, the parameters and the checkpoints do not.
    const auto r = run_cli(tmp, resume_run_args(csv, out, " --skip-ncv-color", 2), "",
                              "trap '' XFSZ; ulimit -f 256");
    EXPECT_EQ(r.exit_code, 1) << r.all();
    EXPECT_NE(r.all().find("Error during writing the molecule table: Could not write '" +
                         (out / "segmentation.csv").string() + "'"), std::string::npos) << r.all();
    EXPECT_FALSE(fs::exists(out / "segmentation.csv"));
    EXPECT_FALSE(fs::exists(out / "segmentation.csv.tmp"));
    EXPECT_FALSE(fs::exists(out / "segmentation_counts.tsv"));
    EXPECT_NE(r.all().find("To continue the run from it, run: "), std::string::npos) << r.all();

    // Once there is space again, the run resumes after the segmentation.
    const auto resumed = run_cli(tmp, resume_run_args(csv, out, " --skip-ncv-color --resume", 2));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    const fs::path ref = tmp.path / "ref";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, ref, " --skip-ncv-color", 2)).exit_code, 0);
    expect_same_outputs(ref, out);

    // An unwritable output directory fails at the start.
    fs::create_directories(tmp.path / "ro");
    tmp.write("ro/file", "x");
    const auto ro = run_cli(tmp, resume_run_args(csv, tmp.path / "ro" / "file" / "out", "", 2));
    EXPECT_EQ(ro.exit_code, 1);
    EXPECT_NE(ro.all().find("Could not create output directory"), std::string::npos) << ro.all();
    EXPECT_EQ(ro.all().find("Loading data"), std::string::npos) << ro.all();
}

// A checkpoint whose payload is corrupted (its header is intact) is found
// only while it is read: the run stops without a resume hint, which would
// fail the same way again.
TEST(CliCheckpoints, CorruptedPayloadIsRefusedWithoutAResumeHint) {
    TempDir tmp("cli_ckpt_corrupt");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, resume_run_args(csv, out, "", 2), "BAYSOR_TEST=interrupt_at=bmm:10");
    ASSERT_EQ(first.exit_code, 143) << first.all();
    const fs::path ckpt = out / "checkpoint" / "checkpoint.bin";
    std::string bytes = read_text_file(ckpt);
    ASSERT_GT(bytes.size(), 4u);
    bytes[bytes.size() / 2] ^= 0x5a;  // a byte of the compressed payload, not of the header
    std::ofstream(ckpt, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));

    const auto resumed = run_cli(tmp, resume_run_args(csv, out, " --resume", 2));
    EXPECT_EQ(resumed.exit_code, 1) << resumed.all();
    EXPECT_NE(resumed.all().find("Cannot resume from the checkpoint '" + ckpt.string() + "'"), std::string::npos)
        << resumed.all();
    EXPECT_NE(resumed.all().find("corrupted"), std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find("run without --resume"), std::string::npos) << resumed.all();
    EXPECT_EQ(resumed.all().find("To continue the run from it"), std::string::npos) << resumed.all();
}

TEST(CliCheckpoints, CropAutoWithResumeChoosesTheSameWindowAgain) {
    TempDir tmp("wave2_crop_resume");
    const auto csv = write_cells_csv(tmp, "mols.csv", 6, 6);
    const std::string extra = " --crop auto:600";
    const auto ref = run_cli(tmp, resume_run_args(csv, tmp.path / "ref", extra));
    ASSERT_EQ(ref.exit_code, 0) << ref.all();
    EXPECT_NE(ref.all().find("auto crop:"), std::string::npos) << ref.all();
    // The bounds of the reference run, as the crop search reports them.
    const auto bounds_at = ref.all().find("Auto crop bounds");
    ASSERT_NE(bounds_at, std::string::npos) << ref.all();
    const std::string ref_bounds = ref.all().substr(bounds_at, ref.all().find('\n', bounds_at) - bounds_at);
    ASSERT_NE(ref_bounds.find("--x-min"), std::string::npos) << ref.all();

    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, resume_run_args(csv, out, extra), "BAYSOR_TEST=interrupt_at=bmm:10");
    ASSERT_EQ(first.exit_code, 143) << first.all();
    const auto resumed = run_cli(tmp, resume_run_args(csv, out, extra + " --resume"));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    // The window is chosen again (E-12), and the choice is deterministic, so
    // the resumed run sees the same bounds and passes the parameter check.
    EXPECT_NE(resumed.all().find("Choosing an automatic crop"), std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find(ref_bounds), std::string::npos) << resumed.all();
    EXPECT_EQ(resumed.all().find("the window is not chosen again"), std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find("continuing with iteration 11"), std::string::npos) << resumed.all();
    expect_same_outputs(tmp.path / "ref", out);

    // Without --crop the cropped checkpoint does not match.
    const fs::path out2 = tmp.path / "out2";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, out2, extra), "BAYSOR_TEST=interrupt_at=bmm:10").exit_code, 143);
    const auto uncropped = run_cli(tmp, resume_run_args(csv, out2, " --resume"));
    EXPECT_EQ(uncropped.exit_code, 1) << uncropped.all();
    EXPECT_NE(uncropped.all().find("molecules.x_m"), std::string::npos) << uncropped.all();

}

TEST(CliCheckpoints, ResumeChecksTheExpectedCountsOption) {
    TempDir tmp("wave3_expected_check");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);

    // Written without expected counts after the segmentation: the
    // accumulator is gone, so resuming with them is refused.
    const fs::path off = tmp.path / "off";
    const auto first = run_cli(tmp, resume_run_args(csv, off, " --no-expected-counts"),
                                  "BAYSOR_TEST=interrupt_at=bmm_final");
    ASSERT_EQ(first.exit_code, 143) << first.all();
    const auto with = run_cli(tmp, resume_run_args(csv, off, " --resume"));
    EXPECT_EQ(with.exit_code, 1) << with.all();
    EXPECT_NE(with.all().find("segmentation.expected_counts = false in the checkpoint, not set now"),
              std::string::npos) << with.all();
    EXPECT_FALSE(fs::exists(off / "segmentation_counts.tsv"));
    const auto same = run_cli(tmp, resume_run_args(csv, off, " --no-expected-counts --resume"));
    ASSERT_EQ(same.exit_code, 0) << same.all();
    EXPECT_TRUE(fs::exists(off / "segmentation_counts.tsv"));
    EXPECT_FALSE(fs::exists(off / "segmentation_counts_expected.tsv"));

    // And the reverse, from a checkpoint during the iterations.
    const fs::path on = tmp.path / "on";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, on), "BAYSOR_TEST=interrupt_at=bmm:10").exit_code, 143);
    const auto without = run_cli(tmp, resume_run_args(csv, on, " --no-expected-counts --resume"));
    EXPECT_EQ(without.exit_code, 1) << without.all();
    EXPECT_NE(without.all().find("segmentation.expected_counts = (not set) in the checkpoint, false now"),
              std::string::npos) << without.all();
    const fs::path cfg = tmp.path / "off.toml";
    {
        std::ofstream f(cfg);
        f << "[segmentation]\nexpected_counts = false\n";
    }
    const auto via_config = run_cli(tmp, resume_run_args(csv, on, " -c '" + cfg.string() + "' --resume"));
    EXPECT_EQ(via_config.exit_code, 1) << via_config.all();
    EXPECT_NE(via_config.all().find("segmentation.expected_counts"), std::string::npos) << via_config.all();
    const auto resumed = run_cli(tmp, resume_run_args(csv, on, " --resume"));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    EXPECT_TRUE(fs::exists(on / "segmentation_counts_expected.tsv"));
}

}  // namespace
