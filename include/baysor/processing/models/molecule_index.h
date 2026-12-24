#pragma once

// Molecule-ID types: 32-bit for data that fits, 64-bit for whole slides.
//
// Counters, sizes, offsets and loop indices that address molecules are always
// 64-bit (they cost nothing: a counter in a register or a scalar in a struct).
// Arrays whose *elements* are molecule IDs (per-edge, per-neighbour and
// per-molecule ID lists) cost 4 bytes per element, so their type is chosen
// from the data size: int32_t up to 2^31 - 1 molecules, int64_t above. `run`
// chooses it per chunk from the chunk's core + halo rows (so a whole slide in
// one chunk runs wide and every smaller chunk narrow), `preview` once for its
// data. The chosen type is a template parameter of the pipeline (AdjList,
// BmmData, the chunk line's files and steps), so there is one dispatch per
// chunk step (with_molecule_index) and no branch in the inner loops.
//
// Other per-molecule arrays (cell assignment, cluster, confidence, prior
// labels, coordinates) keep their element type: they store cell/cluster/label
// values, not molecule positions, and a run has far fewer cells than
// molecules.
//
// BAYSOR_FORCE_WIDE_INDICES=1 forces the 64-bit molecule-ID instantiation
// (and the 64-bit CSR builder) on small data. It is a hidden test and
// benchmark switch, not a CLI option: it is the only way to exercise the wide
// path on this host, where a >2^31-molecule run needs more than 1 TB of RAM.

#include <cstdint>
#include <limits>
#include <type_traits>

namespace baysor {

/// Molecule-ID element type of the narrow (default) instantiation.
using NarrowMoleculeIndex = std::int32_t;

/// Molecule-ID element type of the wide instantiation.
using WideMoleculeIndex = std::int64_t;

/// Largest molecule count the narrow instantiation supports: the largest ID,
/// n - 1, must be representable.
inline constexpr std::int64_t kMaxNarrowMolecules =
    static_cast<std::int64_t>(std::numeric_limits<NarrowMoleculeIndex>::max());

/// Largest molecule count of one polygon partition call with 32-bit ids: up
/// to two triangles per molecule and six adjacency entries per subdivided
/// triangle must fit an int32 (see detail::partition_ids_are_wide).
inline constexpr std::int64_t kMaxNarrowPartitionMolecules =
    static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) / 12;

/// True when BAYSOR_FORCE_WIDE_INDICES asks for the 64-bit instantiation.
/// Defined in src/processing/models/molecule_index.cpp.
bool force_wide_indices();

/// True when a run (or chunk) with `n` molecules uses 64-bit molecule IDs.
inline bool use_wide_molecule_ids(std::int64_t n) {
    return n > kMaxNarrowMolecules || force_wide_indices();
}

/// The bytes of one molecule ID the memory model and the EM fill rule charge
/// for `n` molecules: the size rule alone, so BAYSOR_FORCE_WIDE_INDICES
/// changes no plan and no prediction.
inline constexpr std::int64_t charged_molecule_id_bytes(std::int64_t n) {
    return n > kMaxNarrowMolecules ? 8 : 4;
}

/// Value tag for dispatching a template on a type: the molecule-ID type of the
/// pipeline, and also the sparse StorageIndex of the count matrices, which is
/// chosen with the same switch:
///     dispatch(TypeTag<std::int32_t>{});
template<class T>
struct TypeTag {
    using type = T;
};

/// Runs `callback(TypeTag<IdxT>{})` with the molecule-ID type of a run (or
/// chunk) with `n` molecules and returns its result: `preview`'s entry point
/// (main.cpp) and every step of the chunk line that visits one chunk.
template<class Callback>
auto with_molecule_index(std::int64_t n, Callback&& callback) {
    if (use_wide_molecule_ids(n)) return callback(TypeTag<WideMoleculeIndex>{});
    return callback(TypeTag<NarrowMoleculeIndex>{});
}

static_assert(std::is_signed<NarrowMoleculeIndex>::value &&
                  std::is_signed<WideMoleculeIndex>::value,
              "molecule IDs are signed: -1 is used as 'none' in some code paths");

} // namespace baysor
