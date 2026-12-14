#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>

namespace baysor {

/// `s` with its ASCII letters lower-cased (no unsigned-char UB).
inline std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

/// True when `s` ends with `suffix`.
inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// Lower-cased extension of `path` without the dot; "" when it has none.
inline std::string file_extension(const std::string& path) {
    const auto dot = path.rfind('.');
    return dot == std::string::npos ? "" : to_lower(path.substr(dot + 1));
}

/// `value` with `significant` significant digits in the stream's default format.
inline std::string format_number(double value, int significant) {
    std::ostringstream os;
    os << std::setprecision(significant) << value;
    return os.str();
}

namespace detail {

/// `value` with one to three significant digits (4.56, 45.6, 456) and `unit`.
inline std::string human(double value, const char* unit) {
    char buf[64];
    if (value >= 100.0) std::snprintf(buf, sizeof(buf), "%.0f %s", value, unit);
    else if (value >= 10.0) std::snprintf(buf, sizeof(buf), "%.1f %s", value, unit);
    else std::snprintf(buf, sizeof(buf), "%.2f %s", value, unit);
    return buf;
}

} // namespace detail

/// "1,299,709" (thousands separators for readability).
inline std::string format_count(std::int64_t n) {
    const bool negative = n < 0;
    std::string digits = std::to_string(negative ? -n : n);
    std::string out;
    out.reserve(digits.size() + digits.size() / 3 + 1);
    for (std::size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out.push_back(',');
        out.push_back(digits[i]);
    }
    return negative ? "-" + out : out;
}

/// "517 B", "1.2 MiB", "1.06 GiB".
inline std::string format_bytes(double bytes) {
    constexpr double kMiB = 1048576.0;    // 2^20 bytes
    constexpr double kGiB = 1073741824.0;
    if (bytes < 0) return "unknown";
    if (bytes < 1024.0) return detail::human(bytes, "B");
    if (bytes < kMiB) return detail::human(bytes / 1024.0, "KiB");
    if (bytes < kGiB) return detail::human(bytes / kMiB, "MiB");
    return detail::human(bytes / kGiB, "GiB");
}

/// "42 s", "16 min", "2.4 h".
inline std::string format_duration(double seconds) {
    if (seconds < 0) return "unknown";
    if (seconds < 120.0) return detail::human(seconds, "s");
    if (seconds < 7200.0) return detail::human(seconds / 60.0, "min");
    return detail::human(seconds / 3600.0, "h");
}

/// "03:07" (minutes and seconds) or "1:02:03"; "--:--" for a negative or
/// non-finite value. The progress bar's elapsed time and ETA.
inline std::string format_clock_duration(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) return "--:--";
    const long total = static_cast<long>(seconds + 0.5);
    const long hours = total / 3600;
    const long minutes = (total % 3600) / 60;
    const long secs = total % 60;
    char buffer[32];
    if (hours > 0) {
        std::snprintf(buffer, sizeof(buffer), "%ld:%02ld:%02ld", hours, minutes, secs);
    } else {
        std::snprintf(buffer, sizeof(buffer), "%02ld:%02ld", minutes, secs);
    }
    return buffer;
}

/// `#RRGGBB` (upper case) of a packed 0xRRGGBB colour: the text the molecule
/// table's `ncv_color` column gets when the row is written.
inline std::string hex_color(std::uint32_t rgb) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string s = "#000000";
    for (int i = 0; i < 3; ++i) {
        const unsigned v = (rgb >> (16 - 8 * i)) & 0xffu;
        s[1 + 2 * i] = kHex[v >> 4];
        s[2 + 2 * i] = kHex[v & 15];
    }
    return s;
}

} // namespace baysor
