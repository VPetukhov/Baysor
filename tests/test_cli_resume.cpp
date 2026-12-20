// `baysor run` resume and interrupt behaviour end to end through the chunk
// line: the resume matrix (a stopped run gives the outputs of the uninterrupted
// run at every resume point), changed parameters and input, output-only
// changes, the automatic crop with --resume, SIGTERM, optional-stage failures
// and failed writes.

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

TEST(CliResume, NormalRunLeavesNoScratchAndKeepScratchWorks) {
    TempDir tmp("cli_resume_clean");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto r = run_cli(tmp, resume_run_args(csv, tmp.path / "out", "", 2));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    // Every run goes through the chunk line: the scratch is removed at the end.
    EXPECT_FALSE(fs::exists(tmp.path / "out" / "chunks"));
    EXPECT_FALSE(fs::exists(tmp.path / "out" / "checkpoint"));
    for (const auto& e : fs::directory_iterator(tmp.path / "out")) {
        EXPECT_EQ(e.path().string().find(".tmp"), std::string::npos) << e.path();
    }

    // --keep-scratch keeps the resume state after a successful run.
    const auto k = run_cli(tmp, resume_run_args(csv, tmp.path / "keep", " --keep-scratch", 2));
    ASSERT_EQ(k.exit_code, 0) << k.all();
    EXPECT_TRUE(fs::exists(tmp.path / "keep" / "chunks" / "run_params.toml"));
    EXPECT_FALSE(fs::exists(tmp.path / "keep" / "checkpoint"));
    // The kept scratch resumes and writes the same data files again.
    const auto resumed = run_cli(tmp, resume_run_args(csv, tmp.path / "keep", " --resume", 2));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    expect_same_outputs(tmp.path / "out", tmp.path / "keep");
    EXPECT_FALSE(fs::exists(tmp.path / "keep" / "chunks"));
}

TEST(CliResume, RunKeepsNumberedDirectoriesUnderSections) {
    // OUT3-3: no build writes <output>/sections/<n>/; a run must not delete the
    // user's numbered directories there.
    TempDir tmp("cli_resume_sections_dirs");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    fs::create_directories(out / "sections" / "1");
    {
        std::ofstream keep(out / "sections" / "1" / "keep.txt");
        keep << "keep\n";
    }
    const auto r = run_cli(tmp, resume_run_args(csv, out, "", 2));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_TRUE(fs::exists(out / "sections" / "1" / "keep.txt"));
}

TEST(CliResume, RemovedCheckpointOptionsAreRejected) {
    TempDir tmp("cli_resume_removed_options");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    for (const char* extra : {" --no-checkpoints", " --checkpoint-interval 30m",
                              " --checkpoint-dir ckpt", " --keep-checkpoints"}) {
        SCOPED_TRACE(extra);
        const auto r = run_cli(tmp, resume_run_args(csv, tmp.path / "out", extra, 2));
        EXPECT_NE(r.exit_code, 0) << r.all();
        const std::string text = extra;
        const std::string name = text.substr(1, text.find(' ', 1) - 1);
        EXPECT_NE(r.all().find(name), std::string::npos) << r.all();
        EXPECT_FALSE(fs::exists(tmp.path / "out"));
    }
}

TEST(CliResume, ResumeWithoutScratchWarnsAndRuns) {
    TempDir tmp("cli_resume_no_scratch");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path ref = tmp.path / "ref";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, ref, "", 2)).exit_code, 0);
    const fs::path fresh = tmp.path / "fresh";
    const auto r = run_cli(tmp, resume_run_args(csv, fresh, " --resume", 2));
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_NE(r.all().find("no earlier run found in '" + (fresh / "chunks").string() +
                           "', starting from the beginning"),
              std::string::npos) << r.all();
    expect_same_outputs(ref, fresh);
}

TEST(CliResume, ResumeGivesTheOutputsOfTheUninterruptedRun) {
    TempDir tmp("cli_ckpt_resume");
    const auto csv2d = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto csv3d = write_cells_csv(tmp, "mols3d.csv", 3, 3, 40, /*with_z=*/true);
    const CliResumeCase cases[] = {
        {"store", 2, 2, true, "", "Chunk store of the earlier attempt reused"},
        {"fit:1", 1, 1, true, "", "resumed run"},
        {"chunk:1", 4, 2, false, "", "finished by an earlier run"},
        {"chunk:1", 2, 3, true, " -p", "resumed run"},
        {"stitch:1", 1, 1, false, "", "resumed run"},
        {"finalize:1", 4, 2, true, " -p", "resumed run"},
        {"store", 2, 2, true, " --cluster-method louvain", "resumed run"},
        {"finalize:1", 2, 4, false, " --cluster-method leiden -p", "resumed run"},
        // NCV-3: fewer clustering basis anchors than molecules; the fast colours
        // of the resumed run read the gene vectors of the same model as the
        // uninterrupted run.
        {"finalize:1", 2, 2, true, " --cluster-method leiden --cluster-basis-sample-size 100",
         "resumed run"},
        // 3D
        {"chunk:1", 2, 3, true, "", "resumed run", true},
        {"finalize:1", 3, 2, false, " -p", "resumed run", true},
    };
    std::map<std::string, fs::path> references;
    int i = 0;
    for (const auto& c : cases) {
        SCOPED_TRACE(c.point + " threads " + std::to_string(c.threads_first) + "->" +
                     std::to_string(c.threads_resume) + c.extra);
        const std::string& csv = c.three_d ? csv3d : csv2d;
        // Reference: the uninterrupted run with the target thread count.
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
        ASSERT_TRUE(fs::exists(out / "chunks"));
        EXPECT_FALSE(fs::exists(out / "segmentation.csv"));

        const auto resumed = run_cli(tmp, resume_run_args(csv, out, c.extra + " --resume", c.threads_resume, 60, c.prior));
        ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
        EXPECT_NE(resumed.all().find(c.expect), std::string::npos) << resumed.all();
        EXPECT_FALSE(fs::exists(out / "chunks"));
        expect_same_outputs(references[ref_key], out);
        // Expected counts are written and differ from the hard counts.
        EXPECT_NE(read_text_file(out / "segmentation_counts_expected.tsv"),
                  read_text_file(out / "segmentation_counts.tsv"));
        // The log of the interrupted run is kept and the resumed run appends.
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

TEST(CliResume, ResumeInFinalisationGivesTheSamePolygons) {
    // E-24 / RUNNER-OD-2 (a): the polygon jitter uses a fixed local seed, so a
    // resume after the finalisation interruption writes the same polygons.
    TempDir tmp("cli_final_polygons");
    const std::string base_csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const std::string csv = with_duplicate_molecules(tmp, base_csv, "mols_dup.csv");
    const fs::path ref = tmp.path / "ref";
    const auto reference = run_cli(tmp, resume_run_args(csv, ref, "", 2));
    ASSERT_EQ(reference.exit_code, 0) << reference.all();
    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, resume_run_args(csv, out, "", 2),
                               "BAYSOR_TEST=interrupt_at=finalize:1");
    ASSERT_EQ(first.exit_code, 143) << first.all();
    ASSERT_TRUE(fs::exists(out / "chunks"));
    const auto resumed = run_cli(tmp, resume_run_args(csv, out, " --resume", 2));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    EXPECT_EQ(read_text_file(ref / "segmentation_polygons_2d.json"),
              read_text_file(out / "segmentation_polygons_2d.json"));
}

TEST(CliResume, ResumeRefusesChangedParametersOrInput) {
    TempDir tmp("cli_ckpt_refuse");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, resume_run_args(csv, out, "", 2), "BAYSOR_TEST=interrupt_at=chunk:1");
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
        {"run '" + csv + "'" + base + " -s 3.5 --iters 60", "segmentation.scale = 3 in the chunk scratch, 3.5 now"},
        {"run '" + csv + "'" + base + " -s 3 --iters 40", "segmentation.iters = 60 in the chunk scratch, 40 now"},
        {"run '" + changed_csv + "'" + base + " -s 3 --iters 60", "the input data differ"},
        {"run '" + smaller_csv + "'" + base + " -s 3 --iters 60", "the input data differ"},
    };
    for (const auto& r : refusals) {
        const auto res = run_cli(tmp, r.args);
        EXPECT_EQ(res.exit_code, 1) << r.args << "\n" << res.out;
        EXPECT_NE(res.all().find("Cannot resume the chunked run"), std::string::npos) << res.out;
        EXPECT_NE(res.all().find(r.message), std::string::npos) << res.out;
        EXPECT_TRUE(fs::exists(out / "chunks"));
    }

    // Without --resume the kept scratch is replaced and the run completes.
    const auto fresh = run_cli(tmp, resume_run_args(csv, out, "", 2));
    ASSERT_EQ(fresh.exit_code, 0) << fresh.all();
    EXPECT_FALSE(fs::exists(out / "chunks"));

    // --resume without scratch starts from the beginning.
    const auto none = run_cli(tmp, resume_run_args(csv, tmp.path / "new", " --resume", 2));
    ASSERT_EQ(none.exit_code, 0) << none.all();
    EXPECT_NE(none.all().find("no earlier run found in"), std::string::npos) << none.all();
    expect_same_outputs(out, tmp.path / "new");

    // The [sections] keys are not result parameters: changing one keeps the
    // scratch and gives the same data outputs.
    const fs::path out2 = tmp.path / "out2";
    const std::string gap200 = tmp.write("gap200.toml", "[sections]\ngap = 200\n");
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, out2, " --keep-scratch", 2),
                      "BAYSOR_TEST=interrupt_at=chunk:1").exit_code, 143);
    const auto comp_keys = run_cli(tmp, resume_run_args(
        csv, out2, " --resume --keep-scratch -c '" + gap200 + "'", 2));
    ASSERT_EQ(comp_keys.exit_code, 0) << comp_keys.all();
    for (const char* file : {"segmentation.csv", "segmentation_cell_stats.csv",
                             "segmentation_counts.tsv"}) {
        EXPECT_EQ(read_text_file(out / file), read_text_file(out2 / file)) << file;
    }
}

TEST(CliResume, ResumeAfterAnOutputOnlyChange) {
    TempDir tmp("cli_ckpt_outputs");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto compact = tmp.write("compact.toml", "[plotting]\npolygon_style = \"compact\"\n");
    const auto strict = tmp.write("strict.toml",
                                  "[plotting]\npolygon_style = \"strict\"\nmax_z_slices = 3\n");
    const std::string base = "run '" + csv + "' :cell_id --prior-segmentation-confidence 0.5 -m 10 -s 3"
                             " --n-clusters 2 --count-matrix-format tsv --iters 60 -t 2 -p";
    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, base + " -c '" + compact + "' --keep-scratch -o '" +
                                           out.string() + "'");
    ASSERT_EQ(first.exit_code, 0) << first.all();
    ASSERT_TRUE(fs::exists(out / "chunks"));
    const std::string seg = read_text_file(out / "segmentation.csv");
    const std::string stats = read_text_file(out / "segmentation_cell_stats.csv");
    ASSERT_FALSE(seg.empty());

    // Only [plotting] differs (plus --polygon-format, an output option): the
    // kept chunks are reused, the outputs are written again.
    const auto resumed = run_cli(tmp, base + " -c '" + strict + "' --polygon-format GeometryCollection"
                                            " --resume -o '" + out.string() + "'");
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    EXPECT_NE(resumed.all().find("Output options changed ("), std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find("plotting.polygon_style = \"compact\" in the chunk scratch, \"strict\" now"),
              std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find("plotting.max_z_slices = 10 in the chunk scratch, 3 now"), std::string::npos) << resumed.all();
    // The segmentation is untouched, the outputs are new.
    EXPECT_EQ(read_text_file(out / "segmentation.csv"), seg);
    EXPECT_EQ(read_text_file(out / "segmentation_cell_stats.csv"), stats);
    const std::string polygons = read_text_file(out / "segmentation_polygons_2d.json");
    EXPECT_NE(polygons.find("\"GeometryCollection\""), std::string::npos);
    EXPECT_TRUE(fs::exists(out / "report.html"));
    EXPECT_FALSE(fs::exists(out / "chunks"));

    // A segmentation parameter still refuses the resume and keeps the scratch.
    const fs::path out2 = tmp.path / "out2";
    const auto kept = run_cli(tmp, base + " -c '" + compact + "' --keep-scratch -o '" +
                                          out2.string() + "'");
    ASSERT_EQ(kept.exit_code, 0) << kept.out;
    const auto refused = run_cli(tmp, "run '" + csv + "' :cell_id --prior-segmentation-confidence 0.5"
                                           " -m 10 -s 3.5 --n-clusters 2 --count-matrix-format tsv --iters 60"
                                           " -t 2 -p -c '" + strict + "' --resume -o '" +
                                           out2.string() + "'");
    EXPECT_EQ(refused.exit_code, 1) << refused.all();
    EXPECT_NE(refused.all().find("Cannot resume the chunked run"), std::string::npos) << refused.all();
    EXPECT_NE(refused.all().find("segmentation.scale = 3 in the chunk scratch, 3.5 now"), std::string::npos)
        << refused.all();
    EXPECT_TRUE(fs::exists(out2 / "chunks"));

    // Also after an interruption during the segmentation: the kept chunk
    // result is reused and the outputs are written with the new style.
    const fs::path out3 = tmp.path / "out3";
    const auto interrupted = run_cli(tmp, base + " -c '" + compact + "' -o '" + out3.string() + "'",
                                        "BAYSOR_TEST=interrupt_at=chunk:1");
    ASSERT_EQ(interrupted.exit_code, 143) << interrupted.all();
    const auto mid = run_cli(tmp, base + " -c '" + strict + "' --resume -o '" + out3.string() + "'");
    ASSERT_EQ(mid.exit_code, 0) << mid.all();
    EXPECT_NE(mid.all().find("Output options changed ("), std::string::npos) << mid.all();
    EXPECT_EQ(read_text_file(out3 / "segmentation.csv"), seg);
    EXPECT_EQ(read_text_file(out3 / "segmentation_cell_stats.csv"), stats);
}

// TESTA3-1: a run with a relative output directory (and the default
// `-o segmentation`) works end to end, including resume with a relative `-o`.
TEST(CliResume, RelativeOutputDirectoryRunsAndResumes) {
    TempDir tmp("cli_relative_output");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const std::string base =
        "run '" + csv + "' :cell_id --prior-segmentation-confidence 0.5 -m 10 -s 3"
        " --n-clusters 2 --iters 8 -t 1 -p";
    auto r = run_cli(tmp, base + " -o out");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "segmentation.csv"));
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "report.html"));

    r = run_cli(tmp, base);
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_TRUE(fs::exists(tmp.path / "segmentation" / "segmentation.csv"));
    EXPECT_TRUE(fs::exists(tmp.path / "segmentation" / "report.html"));

    r = run_cli(tmp, base + " -o out2", "BAYSOR_TEST=interrupt_at=chunk:1");
    ASSERT_EQ(r.exit_code, 143) << r.all();
    EXPECT_NE(r.all().find("out2/chunks"), std::string::npos) << r.all();
    r = run_cli(tmp, base + " -o out2 --resume");
    ASSERT_EQ(r.exit_code, 0) << r.all();
    EXPECT_TRUE(fs::exists(tmp.path / "out2" / "segmentation.csv"));
    EXPECT_TRUE(fs::exists(tmp.path / "out2" / "report.html"));
}

TEST(CliResume, InterruptKeepsTheScratch) {
    TempDir tmp("cli_resume_interrupt");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const auto r = run_cli(tmp, resume_run_args(csv, tmp.path / "out", "", 2),
                              "BAYSOR_TEST=interrupt_at=chunk:1");
    EXPECT_EQ(r.exit_code, 143) << r.all();
    EXPECT_NE(r.all().find("Interrupted by SIGTERM"), std::string::npos) << r.all();
    // The chunk scratch is kept so --resume can continue; no legacy directory.
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "chunks"));
    EXPECT_FALSE(fs::exists(tmp.path / "out" / "checkpoint"));
    // The log and the parameter dump are written from the start.
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "segmentation_log.log"));
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "segmentation_params.dump.toml"));
    EXPECT_NE(read_text_file(tmp.path / "out" / "segmentation_log.log").find("Loading data"), std::string::npos);
    EXPECT_TRUE(fs::exists(tmp.path / "out" / "chunks" / "chunk-1.mol"));
}

// The one resume hint is printed at every resume point (the store, a fit, a
// chunk, the stitch, the finalisation) and for a failure before the store.
TEST(CliResume, ResumeHintAtEveryResumePoint) {
    TempDir tmp("cli_resume_hints");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    int i = 0;
    for (const char* point : {"store", "fit:1", "chunk:1", "stitch:1", "finalize:1"}) {
        SCOPED_TRACE(point);
        const fs::path out = tmp.path / ("out_" + std::to_string(i++));
        const auto first = run_cli(tmp, resume_run_args(csv, out, "", 2, 5),
                                   std::string("BAYSOR_TEST=interrupt_at=") + point);
        ASSERT_EQ(first.exit_code, 143) << point << "\n" << first.all();
        const std::string log = first.all();
        EXPECT_NE(log.find("The run's scratch is kept in '" + (out / "chunks").string() + "'"),
                  std::string::npos) << point << "\n" << log;
        EXPECT_NE(log.find("--resume"), std::string::npos) << point << "\n" << log;
        EXPECT_EQ(log.find("checkpoint"), std::string::npos) << point << "\n" << log;
        EXPECT_TRUE(fs::exists(out / "chunks"));
    }

    const fs::path out = tmp.path / "before_store";
    const auto failed = run_cli(tmp, resume_run_args(csv, out, "", 2, 5),
                                "BAYSOR_TEST=fail_at=load");
    ASSERT_EQ(failed.exit_code, 1) << failed.all();
    EXPECT_NE(failed.all().find("The run's scratch is kept in '" + (out / "chunks").string() + "'"),
              std::string::npos) << failed.all();
    EXPECT_NE(failed.all().find("--resume"), std::string::npos) << failed.all();
}

// A real SIGTERM stops the run at the next safe point of the chunk loop: the
// run exits with 143, keeps the scratch and names --resume. The resume itself
// is covered by the matrix above.
TEST(CliResume, SigtermStopsAtTheNextIteration) {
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
    EXPECT_EQ(first.find("checkpoint"), std::string::npos) << first;
    EXPECT_NE(first.find("--resume"), std::string::npos) << first;
    EXPECT_TRUE(fs::exists(out / "chunks"));
}

TEST(CliResume, OptionalStageFailuresKeepTheCoreOutputs) {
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
        EXPECT_NE(r.all().find("The run's scratch is kept in"), std::string::npos) << r.all();
        EXPECT_NE(r.all().find("--resume"), std::string::npos) << r.all();
        for (const char* core : {"segmentation.csv", "segmentation_cell_stats.csv", "segmentation_counts.tsv",
                                 "segmentation_params.dump.toml"}) {
            EXPECT_TRUE(fs::exists(out / core)) << core;
        }
        if (!f.missing.empty()) EXPECT_FALSE(fs::exists(out / f.missing));
        if (f.point.rfind("ncv", 0) == 0) {
            const std::string header = read_text_file(out / "segmentation.csv").substr(0, 200);
            EXPECT_EQ(header.find("ncv_color"), std::string::npos) << header;
        }
        // The scratch is kept: the optional steps can be redone without the segmentation.
        EXPECT_TRUE(fs::exists(out / "chunks"));
        EXPECT_FALSE(fs::exists(out / "checkpoint"));
    }

    // Redo after the polygon failure: the kept chunk results are reused and
    // the optional step runs again.
    const fs::path ref = tmp.path / "ref";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, ref, " -p", 2)).exit_code, 0);
    const auto redo = run_cli(tmp, resume_run_args(csv, tmp.path / "out_2", " -p --resume", 2));
    ASSERT_EQ(redo.exit_code, 0) << redo.out;
    EXPECT_NE(redo.all().find("resumed run"), std::string::npos) << redo.out;
    expect_same_outputs(ref, tmp.path / "out_2");
}

TEST(CliResume, FailedWritesExitWithAnErrorNamingTheFile) {
    TempDir tmp("cli_ckpt_write");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3, 700);
    const fs::path out = tmp.path / "out";
    // Make the molecule table path a directory: the writer fails when it
    // replaces the temporary file and names the file in the error.
    fs::create_directories(out / "segmentation.csv");
    const auto r = run_cli(tmp, resume_run_args(csv, out, " --skip-ncv-color", 2));
    EXPECT_EQ(r.exit_code, 1) << r.all();
    EXPECT_NE(r.all().find("Error during writing the molecule table: Could not write '" +
                         (out / "segmentation.csv").string() + "'"), std::string::npos) << r.all();
    EXPECT_FALSE(fs::exists(out / "segmentation.csv.tmp"));
    EXPECT_FALSE(fs::exists(out / "segmentation_counts.tsv"));
    EXPECT_NE(r.all().find("--resume"), std::string::npos) << r.all();
    EXPECT_TRUE(fs::exists(out / "chunks"));

    // Once the path is writable again, the run resumes after the segmentation.
    fs::remove_all(out / "segmentation.csv");
    const auto resumed = run_cli(tmp, resume_run_args(csv, out, " --skip-ncv-color --resume", 2));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    EXPECT_FALSE(fs::exists(out / "chunks"));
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

// A corrupted finished chunk file is not silently trusted: the chunk is
// segmented again.
TEST(CliResume, CorruptedFinishedChunkIsSegmentedAgain) {
    TempDir tmp("cli_ckpt_corrupt");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);
    const fs::path out = tmp.path / "out";
    const auto first = run_cli(tmp, resume_run_args(csv, out, " --keep-scratch", 2));
    ASSERT_EQ(first.exit_code, 0) << first.all();
    const fs::path seg_file = out / "chunks" / "chunk-1.seg";
    ASSERT_TRUE(fs::exists(seg_file));
    std::string bytes = read_text_file(seg_file);
    ASSERT_GT(bytes.size(), 4u);
    bytes.resize(bytes.size() / 2);  // truncate the payload
    std::ofstream(seg_file, std::ios::binary | std::ios::trunc).write(
        bytes.data(), static_cast<std::streamsize>(bytes.size()));

    const auto resumed = run_cli(tmp, resume_run_args(csv, out, " --resume", 2));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    EXPECT_NE(resumed.all().find("cannot be kept"), std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find("segmenting the chunk again"), std::string::npos) << resumed.all();
    const fs::path ref = tmp.path / "ref";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, ref, "", 2)).exit_code, 0);
    expect_same_outputs(ref, out);
}

TEST(CliResume, CropAutoWithResumeChoosesTheSameWindowAgain) {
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
    const auto first = run_cli(tmp, resume_run_args(csv, out, extra), "BAYSOR_TEST=interrupt_at=chunk:1");
    ASSERT_EQ(first.exit_code, 143) << first.all();
    const auto resumed = run_cli(tmp, resume_run_args(csv, out, extra + " --resume"));
    ASSERT_EQ(resumed.exit_code, 0) << resumed.all();
    // The window is chosen again (E-12), and the choice is deterministic, so
    // the resumed run sees the same bounds and passes the parameter check.
    EXPECT_NE(resumed.all().find("Choosing an automatic crop"), std::string::npos) << resumed.all();
    EXPECT_NE(resumed.all().find(ref_bounds), std::string::npos) << resumed.all();
    EXPECT_EQ(resumed.all().find("the window is not chosen again"), std::string::npos) << resumed.all();
    expect_same_outputs(tmp.path / "ref", out);

    // Without --crop the cropped scratch does not match.
    const fs::path out2 = tmp.path / "out2";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, out2, extra), "BAYSOR_TEST=interrupt_at=chunk:1").exit_code, 143);
    const auto uncropped = run_cli(tmp, resume_run_args(csv, out2, " --resume"));
    EXPECT_EQ(uncropped.exit_code, 1) << uncropped.all();
    EXPECT_NE(uncropped.all().find("molecules.x_m"), std::string::npos) << uncropped.all();
}

TEST(CliResume, ResumeChecksTheExpectedCountsOption) {
    TempDir tmp("wave3_expected_check");
    const auto csv = write_cells_csv(tmp, "mols.csv", 3, 3);

    // Written without expected counts: resuming with them is refused.
    const fs::path off = tmp.path / "off";
    const auto first = run_cli(tmp, resume_run_args(csv, off, " --no-expected-counts"),
                                  "BAYSOR_TEST=interrupt_at=chunk:1");
    ASSERT_EQ(first.exit_code, 143) << first.all();
    const auto with = run_cli(tmp, resume_run_args(csv, off, " --resume"));
    EXPECT_EQ(with.exit_code, 1) << with.all();
    EXPECT_NE(with.all().find("segmentation.expected_counts = false in the chunk scratch, not set now"),
              std::string::npos) << with.all();
    EXPECT_FALSE(fs::exists(off / "segmentation_counts.tsv"));
    const auto same = run_cli(tmp, resume_run_args(csv, off, " --no-expected-counts --resume"));
    ASSERT_EQ(same.exit_code, 0) << same.all();
    EXPECT_TRUE(fs::exists(off / "segmentation_counts.tsv"));
    EXPECT_FALSE(fs::exists(off / "segmentation_counts_expected.tsv"));

    // And the reverse, from a scratch with expected counts on.
    const fs::path on = tmp.path / "on";
    ASSERT_EQ(run_cli(tmp, resume_run_args(csv, on), "BAYSOR_TEST=interrupt_at=chunk:1").exit_code, 143);
    const auto without = run_cli(tmp, resume_run_args(csv, on, " --no-expected-counts --resume"));
    EXPECT_EQ(without.exit_code, 1) << without.all();
    EXPECT_NE(without.all().find("segmentation.expected_counts = (not set) in the chunk scratch, false now"),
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
