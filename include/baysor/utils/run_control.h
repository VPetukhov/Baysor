#pragma once

// Run control of `baysor run`: SIGINT/SIGTERM handling, the name of the stage
// in progress (for error messages) and test hooks that simulate interruptions
// and failures at given points.

#include <functional>
#include <optional>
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
/// (see set_deferrable): the run then stops at the next safe point and exits
/// with 128 + signal. Outside deferrable stages, and on a second signal, the
/// process logs the interruption with the exit note and exits immediately
/// with 128 + signal.
void install_signal_handling();

/// Whether a signal should wait for the next safe point (true only in stages
/// that reach a safe point within seconds).
void set_deferrable(bool deferrable);


/// Throws RunInterrupted when a signal asked the run to stop at the next safe
/// point (see set_deferrable()).
void throw_if_stopped();

/// Logs the interruption and the handler's hint, then exits with 128 + signal
/// without running destructors.
[[noreturn]] void exit_now(int signal);

/// Name of the stage in progress, e.g. "molecule clustering".
void set_stage(const std::string& name);
std::string stage();

/// A second line logged after the interruption message (empty: none): how to
/// continue the run and where its finished work is kept.
void set_exit_note(const std::string& note);
std::string exit_note();

std::string signal_name(int signal);

/// A test-only switch: the value of `name` in the `BAYSOR_TEST` list (a
/// comma-separated list of `name` or `name=value`, parsed once), nullopt when
/// the list does not set it. The switches are not a supported interface; they
/// are documented in docs/development.md.
std::optional<std::string> test_option(const std::string& name);

/// Test hook: with `BAYSOR_TEST=interrupt_at=<point>`, simulates SIGTERM at
/// that point (the first-signal path).
void test_interrupt_point(const std::string& point);

/// Test hook: with `BAYSOR_TEST=fail_at=<point>`, throws std::runtime_error;
/// with `fail_at=<point>:oom`, throws std::bad_alloc.
void test_fail_point(const std::string& point);

} // namespace run_control

/// Run `fn` as an optional output stage: a failure or an out-of-memory error is
/// logged with `consequence`, the other outputs are still written and the run
/// ends with exit code 3. `key` is the test fail point. Returns false on failure.
bool run_optional_output_stage(const char* key, const char* stage, const std::string& consequence,
                               const std::function<void()>& fn);

} // namespace baysor
