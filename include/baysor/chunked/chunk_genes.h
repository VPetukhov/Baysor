#pragma once

// What the built-in gene filter (processing/data_processing/gene_filter.h)
// reads of one tissue section of a chunk store: the section's gene counts,
// depth figures and its chunks, one block at a time.

#include "baysor/processing/data_processing/gene_filter.h"

#include <string>

namespace baysor {

/// The filter's input for `section` of the store `dir`. `prior_units` is the
/// number of cells of the section's input prior (0: no prior). A block is one
/// chunk's core and halo rows; with several chunks each counted row carries its
/// position among the section's molecules in input order (one bit per input row
/// of the run is held to find it).
GeneFilterInput chunk_gene_filter_input(const std::string& dir, int section, int prior_units);

} // namespace baysor
