// Loading a table with a column prior through the production chunk tables and
// store, for tests that assert the prior-label rules of a run.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "baysor/chunked/chunks.h"
#include "baysor/data_loading/data.h"
#include "baysor/data_loading/sections.h"
#include "test_cov_helpers.h"

namespace baysor_test {

/// The molecules of `path` loaded through the production tables and store of
/// one section, in 1-based input-row order: the loader's rows, gene ids and
/// optional columns with the prior labels the chunk tables encode. `opts` are
/// the loader options (filters, gene exclusion) and `prior` the column prior.
inline baysor::MoleculeData load_with_prior(const std::string& path,
                                            const baysor::MoleculeInputOptions& opts,
                                            const baysor::PriorInputOptions& prior,
                                            baysor::ChunkTableResult* out_tables = nullptr) {
    namespace b = baysor;
    b::DatasetSummary summary;
    const b::SectionParams cparams;
    const b::DensityGrid density = b::scan_density_grid(path, opts, cparams, &summary);
    const b::SectionDetection det = b::single_section_detection(density);
    if (det.map.n_sections == 0) return b::MoleculeData{};
    const b::ChunkGrid grid = b::chunk_grid_from_detection(density, det);
    b::ChunkParams params;
    params.molecule_budget = std::max<std::int64_t>(density.n_molecules(), 1);
    params.halo_um = 0.0;
    params.chunk_every_section = true;
    b::ChunkScanSpec spec;
    spec.input = path;
    spec.molecules = opts;
    spec.prior = prior;
    spec.sections = det.map;
    spec.min_molecules_per_segment = prior.min_molecules_per_segment;
    spec.min_molecules_per_cell = opts.min_molecules_per_cell;
    spec.need_prior_counts = true;
    const b::ChunkTableResult info = b::scan_chunk_tables(spec);
    if (out_tables != nullptr) *out_tables = info;
    const b::ChunkPlan plan = b::plan_chunks(grid, params, -1.0);
    TempDir dir("prior_load");
    const std::string store_dir = dir.file("store");
    b::write_chunk_store(plan, spec, info, store_dir);
    b::ChunkStore store(store_dir);
    return store.load_chunk(plan.chunks.front().id);
}

} // namespace baysor_test
