#pragma once

// Run control of `baysor run`: SIGINT/SIGTERM handling, the name of the stage
// in progress (for error messages) and test hooks that simulate interruptions
// and failures at given points.

#include <functional>
#include <string>

namespace baysor {

/// Thrown when the run stops at a safe point after SIGINT/SIGTERM. Not a
/// std::exception, so that generic error handlers do not swallow it.
struct RunInterrupted {
    int signal;
    int exit_code() const { return 128 + signal; }
};

namespace run_control {

/// Takes over SIGINT and SIGTERM for the rest of the process. Call before any
/// other thread is started (threads inherit the signal mask).
///
/// The first signal sets the stop flag when the run is in a deferrable stage
/// (see set_deferrable): the run then stops at the next safe point, writes a
/// checkpoint and exits with 128 + signal. Outside deferrable stages, and on
/// a second signal, the process logs the interruption with exit_hint() and
/// exits immediately with 128 + signal.
void install_signal_handling();

/// Whether a signal should wait for the next safe point (true only in stages
/// that reach a safe point within seconds and write a checkpoint there).
void set_deferrable(bool deferrable);
bool deferrable();

bool stop_requested();
int stop_signal();

/// Handles `signal` like an arriving signal (the first one): sets the stop
/// flag if deferrable(), otherwise exits immediately.
void simulate_signal(int signal);

/// Logs the interruption and exit_hint(), then exits with 128 + signal
/// without running destructors.
[[noreturn]] void exit_now(int signal);

/// Name of the stage in progress, e.g. "molecule clustering".
void set_stage(const std::string& name);
std::string stage();

/// Called by exit_now before it logs and exits (e.g. to wait for a
/// checkpoint being flushed to disk); nullptr to remove.
void set_before_exit(std::function<void()> fn);

/// Text logged when the process exits on a signal (how to resume).
void set_exit_hint(const std::string& hint);
std::string exit_hint();
/// A second line logged after the exit hint (empty: none), for what the
/// checkpoint hint does not know: a split run sets which of its components
/// are complete, a chunked run that its finished chunks are kept.
void set_exit_note(const std::string& note);
std::string exit_note();

std::string signal_name(int signal);

/// Test hook: if the environment variable BAYSOR_TEST_INTERRUPT_AT equals
/// `point`, simulates SIGTERM there (simulate_signal).
void test_interrupt_point(const std::string& point);

/// Test hook: if BAYSOR_TEST_FAIL_AT equals `point`, throws
/// std::runtime_error; if it equals `point` + ":oom", throws std::bad_alloc.
void test_fail_point(const std::string& point);

/// Parses a duration: a number with an optional unit s, m (minutes) or h,
/// or a sequence such as "1h30m". A bare number means minutes. Returns
/// seconds; throws std::invalid_argument.
double parse_duration_seconds(const std::string& text);

/// "1 h 05 min", "12 min", "40 s".
std::string format_duration(double seconds);

} // namespace run_control
} // namespace baysor
