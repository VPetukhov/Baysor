#pragma once

#include <spdlog/common.h>

#include <chrono>
#include <memory>
#include <string>

namespace spdlog {
namespace sinks {
class sink;
}  // namespace sinks
}  // namespace spdlog

namespace baysor {
namespace progress {

/// True when the interactive progress bar may be shown: stderr is a terminal
/// and `BAYSOR_NO_PROGRESS` is not set to a truthy value.
///
/// The result is cached after the first call so that per-iteration updates do
/// not repeat the `isatty`/`getenv` syscalls.
bool interactive();

/// Wrap a console sink so that log messages written while a progress bar is
/// active clear the bar line first and redraw it afterwards. The returned sink
/// forwards formatting and flushing to `console_sink`.
std::shared_ptr<spdlog::sinks::sink> guard_sink(
    std::shared_ptr<spdlog::sinks::sink> console_sink);

/// Wrap a sink so that it only receives messages at or below `max_level`.
/// With info on stdout and warnings on stderr, one message is printed once:
/// wrap the stdout sink with `spdlog::level::info` and leave the stderr sink
/// at `warn` (otherwise every warning and error appears on both streams, i.e.
/// twice on an interactive terminal).
std::shared_ptr<spdlog::sinks::sink> max_level_sink(
    std::shared_ptr<spdlog::sinks::sink> sink, spdlog::level::level_enum max_level);

/// Clear the active bar line (if any) and stop drawing: for an immediate
/// process exit (a signal outside the deferrable iterations), so that the
/// last messages and the shell prompt start on a clean line.
void clear_for_exit();

/// Format one progress line (no leading `\r`, no trailing newline). Exposed
/// for unit tests. `initial` iterations were done before `elapsed_seconds`
/// started (a resumed run); the ETA uses only the rate since then.
std::string format_bar(const std::string& stage, int completed, int total,
                       double elapsed_seconds, const std::string& values,
                       int initial = 0);

/// A single in-place progress line on stderr.
///
/// In a terminal it redraws a `\r`-terminated line, rate-limited to a few
/// frames per second. When stderr is not a terminal the bar is inert: it
/// writes nothing, but `finish()` still writes the stage summary through the
/// logger so the log file keeps the start/end lines. `finish()` (or the
/// destructor) leaves the terminal on a clean, finished line. The destructor
/// of an unfinished bar (a stage stopped by an exception, e.g. an interrupted
/// run) ends the line without logging the stage summary.
class Bar {
public:
    /// `initial`: iterations already done when the bar starts (a resumed run).
    Bar(std::string stage, int total, int initial = 0);
    ~Bar();

    Bar(const Bar&) = delete;
    Bar& operator=(const Bar&) = delete;

    /// Extra right-hand values shown after the ETA, e.g. "cells=2341 noise=4.7%".
    void set_values(std::string values);

    /// Mark `completed` iterations done and redraw (rate-limited).
    void update(int completed);

    /// Change the number of iterations of the stage (`--iters auto` once the
    /// stop iteration is known).
    void set_total(int total);

    /// Render the final state, print a newline and log the stage summary.
    void finish(int completed, std::string values = "");

private:
    void render_locked(bool force);
    void release_terminal(double elapsed);

    std::string stage_;
    std::string values_;
    int total_;
    int initial_ = 0;
    int completed_ = 0;
    std::chrono::steady_clock::time_point start_;
    std::chrono::steady_clock::time_point last_draw_;
    bool interactive_;
    bool finished_ = false;
};

}  // namespace progress
}  // namespace baysor
