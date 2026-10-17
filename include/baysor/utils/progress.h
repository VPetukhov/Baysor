#pragma once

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

/// Format one progress line (no leading `\r`, no trailing newline). Exposed
/// for unit tests.
std::string format_bar(const std::string& stage, int completed, int total,
                       double elapsed_seconds, const std::string& values);

/// A single in-place progress line on stderr.
///
/// In a terminal it redraws a `\r`-terminated line, rate-limited to a few
/// frames per second. When stderr is not a terminal the bar is inert: it
/// writes nothing, but `finish()` still writes the stage summary through the
/// logger so the log file keeps the start/end lines. `finish()` (or the
/// destructor) leaves the terminal on a clean, finished line.
class Bar {
public:
    Bar(std::string stage, int total);
    ~Bar();

    Bar(const Bar&) = delete;
    Bar& operator=(const Bar&) = delete;

    /// Extra right-hand values shown after the ETA, e.g. "cells=2341 noise=4.7%".
    void set_values(std::string values);

    /// Mark `completed` iterations done and redraw (rate-limited).
    void update(int completed);

    /// Render the final state, print a newline and log the stage summary.
    void finish(int completed, std::string values = "");

private:
    void render_locked(bool force);

    std::string stage_;
    std::string values_;
    int total_;
    int completed_ = 0;
    std::chrono::steady_clock::time_point start_;
    std::chrono::steady_clock::time_point last_draw_;
    bool interactive_;
    bool finished_ = false;
};

}  // namespace progress
}  // namespace baysor
