#include "baysor/reporting/output_stage.h"

#include "baysor/utils/run_control.h"

#include <spdlog/spdlog.h>

#include <new>
#include <stdexcept>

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

}  // namespace baysor
