#pragma once

// One segmentation run: load the molecules (and the prior) of `coordinates`,
// run the pipeline stages (order, confidence, graph, clustering, segmentation,
// NCV colours, outputs, report) and write all outputs into `out_paths`. Used
// for a whole dataset and for the monolith fallback of a single piece.

#include "baysor/cli/run_driver.h"
#include "baysor/reporting/output.h"
#include "baysor/reporting/stain_image.h"
#include "baysor/utils/options.h"

#include <string>
#include <vector>

namespace baysor {

class RunCheckpoints;

/// Load the molecules of `coordinates` (with the row filters of
/// opts.molecules), segment them and write all outputs into out_paths: one
/// monolith run of the whole dataset (or a single piece that falls back).
int segment_dataset(
    const std::string& coordinates,
    RunOptions& opts,
    const RunArgs& args,
    const OutputPaths& out_paths,
    const std::string& cli_cmd,
    RunCheckpoints& checkpoints,
    int n_threads,
    const std::vector<StainImageSpec>& stain_specs);

} // namespace baysor
