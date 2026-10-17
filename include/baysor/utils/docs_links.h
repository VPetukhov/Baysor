#pragma once

#include <string>

namespace baysor {

/// URL of a page (and optional section anchor) of the published documentation,
/// https://kharchenkolab.github.io/Baysor/. Messages and reports must link
/// here, never to the Markdown sources in the repository.
inline std::string docs_url(const std::string& page, const std::string& anchor = "") {
    std::string url = "https://kharchenkolab.github.io/Baysor/latest/" + page + "/";
    if (!anchor.empty()) url += "#" + anchor;
    return url;
}

}  // namespace baysor
