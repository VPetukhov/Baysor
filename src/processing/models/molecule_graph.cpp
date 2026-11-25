#include "baysor/processing/models/molecule_graph.h"

#include <cstdlib>

namespace baysor {

bool plain_graph_requested() {
    // Read on every builder call (there are a handful per run). Keeping it
    // dynamic lets the tests switch the fallback on and off in one process,
    // like force_wide_indices().
    const char* value = std::getenv("BAYSOR_PLAIN_GRAPH");
    if (value == nullptr || *value == '\0') return false;
    return !(value[0] == '0' && value[1] == '\0');
}

template class MoleculeGraph<NarrowMoleculeIndex>;
template class MoleculeGraph<WideMoleculeIndex>;

} // namespace baysor
