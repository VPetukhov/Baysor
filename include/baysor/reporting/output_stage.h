#pragma once

// Optional output stage runner shared by the chunk finalisation and the
// report stage: runs a stage with the test fail point and logs a failure with
// its consequence. The core output writers are the chunk line's own.

#include <functional>
#include <string>

namespace baysor {

/// Run `fn` as an optional output stage: a failure or an out-of-memory error is
/// logged with `consequence`, the other outputs are still written and the run
/// ends with exit code 3. `key` is the test fail point. Returns false on failure.
bool run_optional_output_stage(const char* key, const char* stage, const std::string& consequence,
                               const std::function<void()>& fn);

} // namespace baysor
