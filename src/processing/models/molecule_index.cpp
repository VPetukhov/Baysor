#include "baysor/processing/models/molecule_index.h"
#include "baysor/utils/general.h"

#include <spdlog/spdlog.h>

namespace baysor {

bool force_wide_indices() {
    if (!env_flag("BAYSOR_FORCE_WIDE_INDICES")) return false;
    static const bool logged =
        (spdlog::info("64-bit molecule IDs forced by BAYSOR_FORCE_WIDE_INDICES"), true);
    return logged;
}

} // namespace baysor
