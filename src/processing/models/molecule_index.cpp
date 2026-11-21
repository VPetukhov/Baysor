#include "baysor/processing/models/molecule_index.h"

#include <cstdlib>

namespace baysor {

bool force_wide_indices() {
    const char* value = std::getenv("BAYSOR_FORCE_WIDE_INDICES");
    if (value == nullptr || *value == '\0') return false;
    return !(value[0] == '0' && value[1] == '\0');
}

} // namespace baysor
