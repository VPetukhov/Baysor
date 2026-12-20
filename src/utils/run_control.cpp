#include "baysor/utils/run_control.h"
#include "baysor/utils/general.h"
#include "baysor/utils/progress.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

#ifndef _WIN32
#include <pthread.h>
#endif

namespace baysor::run_control {

namespace {

std::atomic<bool> g_deferrable{false};
std::atomic<bool> g_stop{false};
std::atomic<int> g_stop_signal{0};

std::mutex g_text_mutex;
std::string g_stage = "start-up";
std::string g_exit_note;

void handle_first_signal(int signal) {
    if (g_deferrable.load()) {
        g_stop_signal.store(signal);
        g_stop.store(true);
        spdlog::warn("Received {}: stopping at the next safe point. Send the signal again to "
                     "exit immediately.", signal_name(signal));
        return;
    }
    exit_now(signal);
}

// Handles `signal` like an arriving signal (the first one).
void simulate_signal(int signal) {
    if (g_stop.load()) exit_now(signal);
    handle_first_signal(signal);
}

#ifdef _WIN32
extern "C" void on_signal(int signal) {
    if (!g_stop.load() && g_deferrable.load()) {
        g_stop_signal.store(signal);
        g_stop.store(true);
        std::signal(signal, on_signal);
        return;
    }
    std::_Exit(128 + signal);
}
#endif

} // namespace

void install_signal_handling() {
#ifndef _WIN32
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    if (pthread_sigmask(SIG_BLOCK, &set, nullptr) != 0) return;
    std::thread([set]() {
        int n_received = 0;
        while (true) {
            int signal = 0;
            if (sigwait(&set, &signal) != 0) continue;
            if (++n_received == 1) {
                handle_first_signal(signal);
            } else {
                spdlog::error("Received {} again: exiting immediately.", signal_name(signal));
                exit_now(signal);
            }
        }
    }).detach();
#else
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
#endif
}

void set_deferrable(bool deferrable) { g_deferrable.store(deferrable); }

void throw_if_stopped() {
    if (g_stop.load()) throw RunInterrupted{g_stop_signal.load()};
}

void exit_now(int signal) {
    progress::clear_for_exit();
    spdlog::error("Interrupted by {} during {}.", signal_name(signal), stage());
    const std::string note = exit_note();
    if (!note.empty()) spdlog::error("{}", note);
    spdlog::default_logger()->flush();
    std::_Exit(128 + signal);
}

void set_stage(const std::string& name) {
    std::lock_guard<std::mutex> lock(g_text_mutex);
    g_stage = name;
}

std::string stage() {
    std::lock_guard<std::mutex> lock(g_text_mutex);
    return g_stage;
}

std::string exit_note() {
    std::lock_guard<std::mutex> lock(g_text_mutex);
    return g_exit_note;
}

void set_exit_note(const std::string& note) {
    std::lock_guard<std::mutex> lock(g_text_mutex);
    g_exit_note = note;
}

std::string signal_name(int signal) {
    switch (signal) {
        case SIGINT: return "SIGINT";
        case SIGTERM: return "SIGTERM";
        default: return "signal " + std::to_string(signal);
    }
}

std::optional<std::string> test_option(const std::string& name) {
    static const std::unordered_map<std::string, std::string> options = [] {
        std::unordered_map<std::string, std::string> out;
        const char* raw = std::getenv("BAYSOR_TEST");
        if (raw == nullptr) return out;
        for (const std::string& item : split_string_list(raw)) {
            const std::size_t eq = item.find('=');
            out[item.substr(0, eq)] = eq == std::string::npos ? "" : item.substr(eq + 1);
        }
        return out;
    }();
    const auto it = options.find(name);
    if (it == options.end()) return std::nullopt;
    return it->second;
}

void test_interrupt_point(const std::string& point) {
    if (test_option("interrupt_at") == point) {
        spdlog::warn("Test hook: simulating SIGTERM at '{}'", point);
        simulate_signal(SIGTERM);
    }
}

void test_fail_point(const std::string& point) {
    const std::optional<std::string> value = test_option("fail_at");
    if (!value) return;
    if (*value == point) {
        throw std::runtime_error("simulated failure (BAYSOR_TEST=fail_at=" + *value + ")");
    }
    if (*value == point + ":oom") throw std::bad_alloc();
}

} // namespace baysor::run_control

namespace baysor {

bool run_optional_output_stage(const char* key, const char* stage, const std::string& consequence,
                               const std::function<void()>& fn) {
    run_control::set_stage(stage);
    try {
        run_control::test_fail_point(key);
        fn();
        return true;
    } catch (const std::bad_alloc&) {
        spdlog::error("Out of memory during {}. {}", stage, consequence);
    } catch (const std::exception& e) {
        spdlog::error("Error during {}: {}. {}", stage, e.what(), consequence);
    }
    return false;
}

} // namespace baysor
