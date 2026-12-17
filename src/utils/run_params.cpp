#include "baysor/utils/run_params.h"

#include "baysor/utils/options.h"

#include <algorithm>
#include <map>

namespace baysor {

namespace {

// "section.key" -> value of a parameter dump. The CLI comment, `threads`, the
// prior path and the `[chunks]` and `[components]` keys are not compared: the
// thread count may change (the results do not), the prior labels are part of
// the input check, and the chunk scratch belongs to one run, which the chunk
// options do not reach and whose molecules (what the component options choose)
// are checked with the input. The `[plotting]` keys (the NCV colour method and
// the stain images among them) are compared as output-only keys
// (output_only_param).
std::map<std::string, std::string> parse_params(const std::string& text) {
    auto out = parse_section_values(text);
    out.erase("threads");
    out.erase("prior.path");
    std::erase_if(out, [](const auto& kv) {
        return kv.first.rfind("chunks.", 0) == 0 || kv.first.rfind("components.", 0) == 0;
    });
    return out;
}

// Keys that only the outputs read, never the segmentation. A change in one of
// them resumes instead of refusing (docs/resume.md#output-only-changes lists
// them): `[plotting]` holds `max_z_slices`, which shapes the polygon outputs;
// `ncv_method`, which picks the NCV colours; `polygon_style`; and
// `gene_composition_neigborhood`, which shapes the NCV colours and the
// molecule clustering. The colours, the polygons and the HTML reports are
// written after the chunk results, so none of them can change the cell
// assignment.
bool output_only_param(const std::string& key) {
    return key.rfind("plotting.", 0) == 0;
}

} // namespace

ParamDiffs compare_run_params(const std::string& saved_dump, const std::string& current_dump,
                              const std::string& where) {
    const auto saved = parse_params(saved_dump);
    const auto now = parse_params(current_dump);
    ParamDiffs d;
    auto record = [&](const std::string& key, const std::string& old, const std::string& value) {
        (output_only_param(key) ? d.output : d.result).push_back(key + " = " + old + " " + where + ", " +
                                                                 value + " now");
    };
    for (const auto& [key, value] : now) {
        const auto it = saved.find(key);
        const std::string old = (it == saved.end()) ? "(not set)" : it->second;
        if (old != value) record(key, old, value);
    }
    for (const auto& [key, value] : saved) {
        if (!now.count(key)) record(key, value, "not set");
    }
    return d;
}

} // namespace baysor
