#pragma once

#include <cctype>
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

} // namespace baysor
