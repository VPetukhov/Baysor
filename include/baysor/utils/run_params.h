#pragma once

// Comparison of the parameter dump of an earlier run with the current one:
// which result-affecting parameters and which output-only `[plotting]`
// parameters differ. The chunk scratch's `--resume` check uses it.

#include <string>
#include <vector>

namespace baysor {

/// Differences between two parameter dumps (segmentation_params.dump.toml),
/// as "key = <saved> <where>, <current> now": `result` lists the keys that can
/// change the segmentation, `output` the output-only keys (`[plotting]`).
/// `threads`, the prior path, the `[chunks]` and `[components]` keys are not
/// compared.
struct ParamDiffs {
    std::vector<std::string> result;
    std::vector<std::string> output;
};
ParamDiffs compare_run_params(const std::string& saved_dump, const std::string& current_dump,
                              const std::string& where = "in the chunk scratch");

} // namespace baysor
