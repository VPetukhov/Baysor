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
std::string g_exit_hint;
std::string g_exit_note;
// Held while g_before_exit runs: clearing it waits for a running call, so the
// callback cannot outlive the object that registered it.
std::mutex g_before_exit_mutex;
std::function<void()> g_before_exit;

void handle_first_signal(int signal) {
    if (g_deferrable.load()) {
        g_stop_signal.store(signal);
        g_stop.store(true);
        spdlog::warn("Received {}: stopping at the next safe point (a checkpoint is saved where "
                     "the run has one). Send the signal again to exit immediately.",
                     signal_name(signal));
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
bool deferrable() { return g_deferrable.load(); }
bool stop_requested() { return g_stop.load(); }
int stop_signal() { return g_stop_signal.load(); }

void exit_now(int signal) {
    {
        std::lock_guard<std::mutex> lock(g_before_exit_mutex);
        if (g_before_exit) g_before_exit();
    }
    progress::clear_for_exit();
    spdlog::error("Interrupted by {} during {}.", signal_name(signal), stage());
    const std::string hint = exit_hint();
    if (!hint.empty()) spdlog::error("{}", hint);
    std::string note;
    {
        std::lock_guard<std::mutex> lock(g_text_mutex);
        note = g_exit_note;
    }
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

void set_before_exit(std::function<void()> fn) {
    std::lock_guard<std::mutex> lock(g_before_exit_mutex);
    g_before_exit = std::move(fn);
}

void set_exit_hint(const std::string& hint) {
    std::lock_guard<std::mutex> lock(g_text_mutex);
    g_exit_hint = hint;
}

std::string exit_note() {
    std::lock_guard<std::mutex> lock(g_text_mutex);
    return g_exit_note;
}

void set_exit_note(const std::string& note) {
    std::lock_guard<std::mutex> lock(g_text_mutex);
    g_exit_note = note;
}

std::string exit_hint() {
    std::lock_guard<std::mutex> lock(g_text_mutex);
    return g_exit_hint;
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

double parse_duration_seconds(const std::string& text) {
    auto invalid = [&]() {
        return std::invalid_argument("invalid duration '" + text +
                                     "' (examples: 30m, 1h, 1h30m, 90s, 0)");
    };
    std::string s;
    for (char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) s += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s.empty()) throw invalid();
    double total = 0.0;
    std::size_t i = 0;
    while (i < s.size()) {
        std::size_t used = 0;
        double value = 0.0;
        try {
            value = std::stod(s.substr(i), &used);
        } catch (const std::exception&) {
            throw invalid();
        }
        if (used == 0 || !std::isfinite(value) || value < 0) throw invalid();
        i += used;
        std::string unit;
        while (i < s.size() && std::isalpha(static_cast<unsigned char>(s[i]))) unit += s[i++];
        if (unit.empty()) {
            if (i != s.size() || total > 0) throw invalid();
            unit = "m";
        }
        if (unit == "s" || unit == "sec") total += value;
        else if (unit == "m" || unit == "min") total += 60.0 * value;
        else if (unit == "h") total += 3600.0 * value;
        else throw invalid();
    }
    return total;
}

} // namespace baysor::run_control
