#include "baysor/utils/progress.h"

#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <utility>

#if defined(_WIN32)
#include <io.h>
#define BAYSOR_FILENO _fileno
#define BAYSOR_ISATTY _isatty
#else
#include <unistd.h>
#define BAYSOR_FILENO fileno
#define BAYSOR_ISATTY isatty
#endif

namespace baysor {
namespace progress {
namespace {

// Redraws are coalesced to this interval; a stage that finishes or logs in
// between still forces a frame, so the bar never goes stale for long.
constexpr auto kMinRedrawInterval = std::chrono::milliseconds(200);
constexpr int kBarWidth = 20;

bool env_truthy(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return false;
    std::string value(raw);
    for (char& c : value) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

// State shared between the bar and the log guard sink. The mutex also
// serializes terminal writes, so a log message cannot interleave with a frame.
struct SharedState {
    std::mutex mutex;
    bool active = false;
    int width = 0;                    // visible width of the last frame
    std::function<void()> redraw;     // called with mutex held
};

SharedState& shared() {
    static SharedState state;
    return state;
}

void write_stderr(const std::string& text) {
    if (!text.empty()) {
        std::fwrite(text.data(), 1, text.size(), stderr);
    }
    std::fflush(stderr);
}

// Must be called with `state.mutex` held.
void clear_line_locked(SharedState& state) {
    if (state.width <= 0) return;
    std::string out = "\r";
    out.append(static_cast<size_t>(state.width), ' ');
    out += '\r';
    write_stderr(out);
    state.width = 0;
}

std::string format_duration(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) return "--:--";
    long total = static_cast<long>(seconds + 0.5);
    long hours = total / 3600;
    long minutes = (total % 3600) / 60;
    long secs = total % 60;
    char buffer[32];
    if (hours > 0) {
        std::snprintf(buffer, sizeof(buffer), "%ld:%02ld:%02ld", hours, minutes, secs);
    } else {
        std::snprintf(buffer, sizeof(buffer), "%02ld:%02ld", minutes, secs);
    }
    return buffer;
}

// Log sink that forwards only messages at or below `max_level`. Used to keep
// warnings and errors on stderr only: the stdout sink shows info and below, the
// stderr sink warnings and above, and no message is printed twice.
class MaxLevelSink final : public spdlog::sinks::base_sink<std::mutex> {
public:
    MaxLevelSink(std::shared_ptr<spdlog::sinks::sink> inner, spdlog::level::level_enum max_level)
        : inner_(std::move(inner)), max_level_(max_level) {}

protected:
    void sink_it_(const spdlog::details::log_msg& msg) override {
        if (msg.level <= max_level_) inner_->log(msg);
    }

    void flush_() override { inner_->flush(); }

    void set_pattern_(const std::string& pattern) override {
        inner_->set_pattern(pattern);
    }

    void set_formatter_(std::unique_ptr<spdlog::formatter> formatter) override {
        inner_->set_formatter(std::move(formatter));
    }

private:
    std::shared_ptr<spdlog::sinks::sink> inner_;
    spdlog::level::level_enum max_level_;
};

// Log sink that keeps the active bar line intact: before a message it clears
// the frame, then lets the wrapped console sink print, then redraws.
class GuardSink final : public spdlog::sinks::base_sink<std::mutex> {
public:
    explicit GuardSink(std::shared_ptr<spdlog::sinks::sink> inner)
        : inner_(std::move(inner)) {}

protected:
    void sink_it_(const spdlog::details::log_msg& msg) override {
        SharedState& state = shared();
        std::lock_guard<std::mutex> lock(state.mutex);
        clear_line_locked(state);
        inner_->log(msg);
        if (state.active && state.redraw) {
            state.redraw();
        }
    }

    void flush_() override { inner_->flush(); }

    void set_pattern_(const std::string& pattern) override {
        inner_->set_pattern(pattern);
    }

    void set_formatter_(std::unique_ptr<spdlog::formatter> formatter) override {
        inner_->set_formatter(std::move(formatter));
    }

private:
    std::shared_ptr<spdlog::sinks::sink> inner_;
};

}  // namespace

bool interactive() {
    static const bool enabled = [] {
        if (env_truthy("BAYSOR_NO_PROGRESS")) return false;
        return BAYSOR_ISATTY(BAYSOR_FILENO(stderr)) != 0;
    }();
    return enabled;
}

std::shared_ptr<spdlog::sinks::sink> guard_sink(
    std::shared_ptr<spdlog::sinks::sink> console_sink) {
    return std::make_shared<GuardSink>(std::move(console_sink));
}

std::shared_ptr<spdlog::sinks::sink> max_level_sink(
    std::shared_ptr<spdlog::sinks::sink> sink, spdlog::level::level_enum max_level) {
    return std::make_shared<MaxLevelSink>(std::move(sink), max_level);
}

void clear_for_exit() {
    SharedState& state = shared();
    std::lock_guard<std::mutex> lock(state.mutex);
    clear_line_locked(state);
    state.active = false;
    state.redraw = nullptr;
}

std::string format_bar(const std::string& stage, int completed, int total,
                       double elapsed_seconds, const std::string& values, int initial) {
    const int total_safe = std::max(total, 1);
    const int done = std::min(std::max(completed, 0), total_safe);
    const double frac = static_cast<double>(done) / total_safe;

    int filled = static_cast<int>(std::lround(frac * kBarWidth));
    filled = std::min(std::max(filled, 0), kBarWidth);
    std::string bar(static_cast<size_t>(kBarWidth), ' ');
    for (int i = 0; i < filled; ++i) bar[static_cast<size_t>(i)] = '=';
    if (filled > 0 && filled < kBarWidth) {
        bar[static_cast<size_t>(filled)] = '>';
    }

    char percent[16];
    std::snprintf(percent, sizeof(percent), "%5.1f%%", frac * 100.0);

    std::string out = stage + " [" + bar + "] " + std::to_string(done) + "/" +
                      std::to_string(total_safe) + " " + percent + " " +
                      format_duration(elapsed_seconds);

    // ETA: only meaningful once work started and before the last iteration.
    const int done_now = done - std::min(std::max(initial, 0), done);
    if (done_now > 0 && done < total_safe && elapsed_seconds > 0.0) {
        double eta = elapsed_seconds * (total_safe - done) / done_now;
        out += "<" + format_duration(eta);
    }
    if (!values.empty()) {
        out += " " + values;
    }
    return out;
}

Bar::Bar(std::string stage, int total, int initial)
    : stage_(std::move(stage)),
      total_(std::max(total, 1)),
      initial_(std::max(initial, 0)),
      completed_(initial_),
      start_(std::chrono::steady_clock::now()),
      last_draw_(start_ - std::chrono::hours(1)),
      interactive_(interactive()) {
    if (interactive_) {
        SharedState& state = shared();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.active = true;
        state.redraw = [this] { render_locked(true); };
    }
}

Bar::~Bar() {
    if (finished_) return;
    // Stopped by an exception (e.g. an interrupted run): end the line so that
    // the following messages start on a clean line; no stage summary.
    finished_ = true;
    release_terminal(std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count());
}

void Bar::set_values(std::string values) {
    values_ = std::move(values);
}

void Bar::update(int completed) {
    if (!interactive_ || finished_) return;
    completed_ = completed;
    SharedState& state = shared();
    std::lock_guard<std::mutex> lock(state.mutex);
    render_locked(false);
}

void Bar::set_total(int total) {
    SharedState& state = shared();
    std::lock_guard<std::mutex> lock(state.mutex);
    total_ = std::max(total, 1);
}

void Bar::render_locked(bool force) {
    SharedState& state = shared();
    if (!state.active || !interactive_) return;
    auto now = std::chrono::steady_clock::now();
    if (!force && now - last_draw_ < kMinRedrawInterval) return;
    last_draw_ = now;

    const double elapsed = std::chrono::duration<double>(now - start_).count();
    const std::string line = format_bar(stage_, completed_, total_, elapsed, values_, initial_);
    std::string out = "\r" + line;
    const int width = static_cast<int>(line.size());
    if (width < state.width) {
        out.append(static_cast<size_t>(state.width - width), ' ');
    }
    state.width = width;
    write_stderr(out);
}

void Bar::finish(int completed, std::string values) {
    if (finished_) return;
    finished_ = true;
    completed_ = std::min(std::max(completed, 0), total_);
    if (!values.empty()) values_ = std::move(values);
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();

    // Log the stage summary (both console and log file). The guard sink clears
    // the active frame first, so the terminal stays readable.
    spdlog::info("{} finished: {}/{} iterations in {}; {}", stage_, completed_, total_,
                 format_duration(elapsed), values_);

    release_terminal(elapsed);
}

void Bar::release_terminal(double elapsed) {
    if (!interactive_) return;
    SharedState& state = shared();
    std::lock_guard<std::mutex> lock(state.mutex);
    // Final frame with a newline, then release the terminal.
    const std::string line = format_bar(stage_, completed_, total_, elapsed, values_, initial_);
    std::string out = "\r" + line;
    const int width = static_cast<int>(line.size());
    if (width < state.width) {
        out.append(static_cast<size_t>(state.width - width), ' ');
    }
    out += '\n';
    write_stderr(out);
    state.width = 0;
    state.active = false;
    state.redraw = nullptr;
}

}  // namespace progress
}  // namespace baysor
