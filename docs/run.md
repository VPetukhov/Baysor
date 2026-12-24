# Cell segmentation

```bash
baysor run -s 8 molecules.csv
```

| Parameter | Meaning |
| --- | --- |
| `-m` | Minimum molecules expected in a real cell: a number, or `auto` (the default) to [estimate it from the data](#choose-m-and-scale). |
| `-s` / `--scale` | Approximate cell radius, in coordinate units. Or pass a [prior](priors.md) as the second input to estimate it; `--prior-segmentation-confidence` controls trust in the prior (default `0.2`). |
| `-c` | [TOML config](configuration.md); CLI flags override its values. |
| `-o` | Output directory (default `segmentation`). |
| `--threads` / `-t` | Worker threads; the physical CPU cores the process may run on by default. |

The input is a CSV / Parquet table with `x`, `y` and `gene` columns; optional
`z` enables 3D segmentation. See [Input data](inputs.md) for other column
names. For Xenium, Atera, CosMx and MERSCOPE outputs, one flag sets the input
and its columns, e.g. `baysor run --xenium xenium_outs -o out`; see
[Platforms](platforms.md). Need the binary? See [Installation](installation.md).

## Choose `-m` and scale

`8` above is an example, not a default. `-m` depends on how many molecules
your protocol detects per cell: sparse protocols need smaller values than
dense ones. It sets the initial number of cells, the neighborhood of the noise
estimate (`max(m / 2 + 1, 5)`), the prior-segment filter and the NCV
neighborhood, and the threshold of a "cell" in the reports; it is not a strict
filter on the size of output cells. To remove small cells after segmentation,
use `n_transcripts` in the [cell statistics](output_files.md#segmentation_cell_statscsv).

By default (`-m auto`, or no `-m` and no `min_molecules_per_cell` in the
config) Baysor estimates `-m` once per run, after the scale is known (the
given `--scale`, or the scale estimated from the prior), from the passes over
the input it already makes:

    N = median over the prior segments of n_i * (scale / r_i)^2   (a prior with >= 30 segments of >= 5 molecules)
        else the molecules in a disc of radius `scale` around the median molecule
    m = max(2, round(0.25 * N))

Here n<sub>i</sub> is the number of molecules of prior segment *i* and
r<sub>i</sub> = sqrt(2 (var<sub>x</sub> + var<sub>y</sub>)) the radius of the
uniform disc with the second moment of their coordinates, so `N` is the number of molecules of a
cell of radius `scale` at the density inside the prior cells (method `prior`;
nucleus and whole-cell priors alike). Without a prior, or with fewer than 30
usable segments, `N` is the molecule count of a square bin of area
`pi * scale^2` around the median molecule (method `density`; two grid offsets,
averaged). A quarter of `N` is where the 10 % quantile of real cells lies in
the datasets this rule was evaluated on. Every value derived from `-m` follows
the estimate exactly as it follows an explicit `-m`, and all tissue sections
and chunks use the same value. The estimate needs the scale: a run, preview
or segfree without a scale (and without a prior to estimate it from) needs an
explicit `-m`.

**`-m auto` does not change the scale estimate.** The scale comes first (the
given `--scale`, or the scale estimated from the prior) and `-m` is estimated
from it. With an explicit `-m`, the scale estimate reads the prior segments of
at least `-m` molecules, as before. With `-m auto` it keeps a cutoff of its
own: the prior segments of at least 50 molecules (the former `-m` of the
platform presets, so a preset run estimates the same scale as before). When
fewer than 30 segments of a tissue section reach 50 molecules, the cutoff of
that section is the largest one that keeps 30 segments. The segments are
filtered as an explicit `-m` of the cutoff would filter them.

The log, `segmentation_params.dump.toml` (the estimated value, with the
estimate as a comment), `run_info.json` (`min_molecules_per_cell`: value,
method, `N` and its inputs, warnings), the Summary of the HTML report and
`--dry-run` state `N`, the method and the resulting `-m`. The value is used
even when the estimate warns that it may be unreliable:

- the prior-based and the density-based `N` differ by more than 3× (the prior
  may not represent the tissue);
- `m < 5`: fewer than 20 molecules in a cell-sized area (sparse data or a
  scale that is too small);
- the prior segments are more than 1.5× the scale (the scale and the prior
  describe different objects).

An explicit `-m N` overrides the estimate; the log then states the value the
data suggest. The estimate inherits an error of the scale squared, so check
the scale first.

Scale is the most sensitive parameter. Use an approximate cell radius in the
same units as the coordinates (e.g. microns or pixels), not the diameter.
A poor choice can lead to over- or under-segmentation. `--scale-std` describes
variation across cells: the default is `25%` of scale, or you can pass an
absolute value.

A run needs either an explicit scale or a usable prior (`-m auto` needs it too).
Use a [preview](preview.md) or a small crop to check the data and parameters
before a full run; [`--crop auto`](resources.md#choosing-a-crop-automatically-crop-auto)
picks a representative window, and `--dry-run` predicts the resources it needs.
CSV (including gzip/zstd) and Parquet apply crops and static filters while
reading bounded batches; the whole table is not held in memory. Known
coordinate bounds avoid the extra auto-crop scan. Platform presets use
micrometres for all three axes; the `[molecules] z_coordinate_scale` and
`coordinate_scale` config keys override the z-plane spacing and the x/y scale
independently (see [z coordinates](platforms.md#z-coordinates-in-micrometres)).

Baysor validates the input columns before segmentation. A few broken rows are
dropped with a warning; many broken rows stop the run with an error that names
the problems. Pass `--ignore-input-errors` to drop them and continue. A run
that ends with 0 cells stops with an error instead of writing an empty output
bundle; that usually means the scale is in different units than the
coordinates. A tissue section in which no molecule reaches a confidence of
0.25 is skipped with a warning naming the section and its molecules are
written as noise (an empty cell name) in every output; a run stops with an error only
when every section is like that. See [Input data](inputs.md#validation-and-error-handling).

After the noise model, Baysor checks the scale against the data: it warns when
`scale` is more than about 30× or less than about 0.3× the median signal
nearest-neighbour distance. This usually means the scale and the coordinates
use different units (µm vs pixels) or the prior is misaligned. Before the
chunk plan, an explicit `-m` is compared with `0.25 N` of the `-m auto`
estimate: a value more than 3× away from it gets a `Scale/parameter check`
warning (the scale, `-m` or both are off).

## Use a prior segmentation

If the table contains prior cell labels in `cell_id`:

```bash
baysor run --prior-segmentation-confidence 0.5 \
  -o out --threads 8 molecules.csv :cell_id
```

The prior can also be a TIFF mask or a CSV / Parquet boundary table. Without
`-s`, Baysor estimates scale from the prior. A chunked run accepts all three
prior types (column, image mask and boundary table). Confidence `0` removes the
prior's assignment penalty; `1` keeps each retained prior segment together,
but allows cells to merge or grow. See [Prior segmentation](priors.md) for
formats, unassigned labels and the confidence-1 guarantee.

Every run with a prior logs a `Prior diagnostics:` line: the prior type, the
number of retained segments, the share of molecules inside the prior and the
molecule bounding box (next to the mask size for image priors), together with
the loader's `Parsed`, `Estimated scale from prior segmentation` and `Using
prior-aware n_cells_init` lines. A prior that covers less than 1 % of the
molecules stops the run with a unit/origin hint instead of being ignored
silently. A one-chunk section logs the user-facing lines (loaded transcripts,
scale and `scale_std`, Morton order, convergence/stop/stability/expected
counts, NCV calibration and averaging variance, per-flag QC lines and one
`Saving …` line per output); the chunk plan, store, fit and stage-timing lines
are additional, and per-iteration EM lines are at debug.

## Use a config

Save your settings in [a config file](configuration.md), then run:

```bash
baysor run -c config.toml -o out --threads 8 molecules.csv
```

The config (or the CLI) must provide a scale or a prior; `min_molecules_per_cell`
is `"auto"` unless set. Protocol
[presets](configuration.md#protocol-presets) provide starting points; they
are downloaded separately from the binary. The parameter dump records the
resolved plotting defaults (for example `gene_composition_neighborhood`);
invalid `polygon_style`, `max_z_slices` or `ncv_method` values stop the run
before loading or planning with exit code 1.

## Inspect the results

The default [output bundle](outputs.md) contains molecule assignments
(`segmentation.csv`), cell statistics (`segmentation_cell_stats.csv`), a count
matrix (`segmentation_counts.loom`) and cell polygons. Add `-p` / `--plot` to
write one offline [HTML report](reports.md), `report.html`: Segmentation
Statistics (distributions, convergence, artifacts), Dataset Report (overview
with cell-outline insets, clusters, genes/maps, NCV manifold), and QC maps
(without insets). The merged Summary is folded; other sections start open and
can be folded independently.
Add `--image NAME=PATH --image-pixel-size UM` to show stain images under the
molecules.
Use `--output-style parquet` for Parquet tables and a 10x-style HDF5 matrix.

## Clustering methods

Molecule clustering supplies a coarse cell-type prior; it is not the final
cell segmentation. The default is `mrf` with `4` clusters. Alternatives are
`louvain`, `leiden` and `none` (no clustering prior).

For very large, high-gene-panel runs, try `--cluster-method louvain
--n-clusters 10`. For graph methods, the cluster count is a target after
merging communities; for `mrf` it is the fitted count. A chunked run accepts
all four methods for a section that fits one chunk. A section that would be cut
into several chunks with `louvain`/`leiden` runs whole as one chunk with a
warning stating its estimated peak and stops only if that estimate exceeds
available memory, whether the run has one section or several. See the
[CLI reference](cli.md#clustering) for advanced controls.

The MRF EM stops after 21 consecutive iterations in which at most 0.1 % of the
molecules change their confidence-weighted cluster probabilities by 0.01 or
more. It reads a share rather than the single slowest molecule, so its
iteration count does not grow with the number of molecules; the maximum change
may stay above 0.01. `louvain` and `leiden` are unaffected.
Each EM iteration updates every molecule from its neighbours' values of the
previous iteration, so the result is the same at any `--threads`. The previous
values are kept as a 16-bit copy and the probabilities as 32-bit floats; the
neighbour sums, normalisation and accumulators use double.

## Long runs: resume and scratch

Every run keeps its resume state in the chunk scratch: if a run is interrupted
or fails, rerun the same command with `--resume`; the log of the stopped run
prints the scratch directory and this command. The resumed run keeps finished
chunks, the stitch and the finalisation fragments and gives the same results
as an uninterrupted one. Ctrl-C or SIGTERM during a chunk stops the run at the
next safe point. **There is no resume point inside a chunk's segmentation
loop**: with the default 6 GiB limit a section of up to about 16 million
molecules is one chunk, whose loop can run for hours. For closer resume
points, lower `--memory-limit` or set a smaller `[chunks] molecules` in the config; the section is
then cut into more chunks, at the cost of seams. A successful run removes the
whole chunk scratch unless `--keep-scratch` is given. See [Resume and
scratch](resume.md) for the resume points, the scratch size and free-space
check, exit codes and use with SLURM or workflow managers.

## Progress and logging

While `run` is working, the segmentation and molecule-clustering stages show an
in-place progress bar on **stderr** when stderr is a terminal: stage name, bar,
iteration counter, percent, elapsed time, ETA and the key per-stage statistics
(for segmentation, the number of cells and the noise fraction, averaged over
the last three iterations because the connected-component split makes those
values oscillate with period 3). The bar is redrawn a few times per second at
most and is cleared and redrawn around log messages so it is never garbled.

Redirected output (`baysor run … > out.log`, `nohup`, SLURM) and the log file
(`segmentation_log.log` / `run.log`) contain no per-iteration lines; they keep
the stage start and end lines, the end-of-run stability line and the save
messages.
Two environment variables control the behaviour:

| Variable | Effect |
| --- | --- |
| `BAYSOR_LOG_LEVEL` | Log level (`trace`, `debug`, `info`, `warn`, `error`, `critical`, `off`; default `info`). `debug` restores one `Iter k/N: …` line per iteration for both the segmentation and the molecule-clustering loops. |
| `BAYSOR_NO_PROGRESS` | Set to `1`/`true`/`yes`/`on` to disable the interactive bar even on a terminal. |

On Ctrl-C or SIGTERM the bar line is ended before the interruption messages
and the resume command are printed (see [Resume and scratch](resume.md)).

Warnings and errors go to **stderr** and to the log; information lines go to
stdout and the log, so a pipeline that keeps only stderr (Nextflow
`.command.err`, sopa) still sees the reason a run failed. The run's provenance — version, git commit, full command,
thread count and input size — is logged at startup and written to
[`run_info.json`](output_files.md#run_infojson) in the output directory.

## Convergence, iterations and the vote window

The BMM loop is a stochastic EM: the E-step samples each molecule's cell, so the
per-iteration change fraction never reaches zero. After a fast phase (roughly the
first 60-250 iterations) it settles into a dataset-specific floor of about
0.9-18 % of molecules changing per iteration, with a period-3 oscillation
because the connected-component split runs every third iteration. The loop has no
pointwise fixed point.

The final assignment is a majority vote over the last iterations of the loop.
That vote window is now fixed at **50 iterations** (or all iterations when
the iteration cap or fixed count is smaller), independent of `--iters`.
An explicit `--iters 500` keeps the previous default's window and segmentation.
`--iters N` only decides
where the loop stops: above 50, a larger `N` gives a *different* answer, not a
more converged one. The cell count keeps drifting by about 1-3 % per 100
iterations, and extra iterations act as a hidden regularizer on the number of
cells rather than improving accuracy.

At the end of the segmentation Baysor logs one stability line, for example:

```text
Stability: Per-iteration reassignment (sampling noise, averaged over 3-iteration periods): 16.1%. Cell count still drifting: changed by 3.8% over the last 100 iterations (1144 cells). This is normal for Baysor's stochastic optimisation; more iterations change the result but are not expected to improve it (see https://kharchenkolab.github.io/Baysor/latest/run/#choosing-iters).
```

The first number is the mean fraction of molecules that changed their recorded
assignment per iteration, averaged over whole 3-iteration split periods (a
shorter window would be biased by the period-3 cycle). It is the sampling noise
of the stochastic E-step, not a convergence measure: it has a dataset-specific
floor and the vote over 50 iterations averages it out. The second number is the
relative change of the cell count over the last 100 iterations; `Cell count
stable` is printed when it is at most 2 %.

### Choosing `--iters`

**The default is `--iters auto`: stop at the plateau, with a cap of 500.**
An explicit number still means a **fixed** count, not an automatic cap:

| CLI | `[segmentation]` config | Meaning |
| --- | --- | --- |
| omitted or `--iters auto` | omitted or `iters = "auto"` | Plateau stop, at most 500 iterations. |
| `--iters N` | `iters = N` | Exactly *N* iterations, with no plateau stop. |
| `--iters auto:N` | `iters = "auto:N"` | Plateau stop, at most *N* iterations. |

To reproduce the **previous default segmentation**, pass `--iters 500` or set
`iters = 500`. Existing pipelines with an explicit numeric iteration count
keep their fixed-count behaviour. CLI values override the config.

This default deliberately changes outputs: on the validation datasets, accuracy
and admixture stayed within run-to-run noise, real data gained about 2-3 % cells
(almost all fragments below `min_molecules_per_cell`), and whole-run CPU fell
by about 15-37 % on the release suite and large slides. Details are below.

More iterations are not a convergence knob: the cell count keeps drifting by
1-3 % per 100 iterations even after 4,000 iterations. Past about 300 iterations
the result changes less than between runs with different input row orders;
going from 500 to 1,500 iterations changed simulated accuracy by -0.013 ...
+0.013 (mean -0.0003). The stability line reports this normal drift, not an
error. The vote window stays fixed at 50.

The [peak-memory estimate](resources.md#predict-resources-before-a-run-dry-run)
does not depend on the iteration count (the vote window is fixed at 50
iterations); CPU and wall-time estimates are not part of the model.

### `--iters auto` {#iters-auto}

`--iters auto` stops the loop when it has reached its plateau instead of after a
fixed number of iterations. This is the default, including when the config
omits `iters`.

The rule is checked every third iteration (the split period) from iteration 150
on. It fires at the first iteration *t* where both hold:

- the mean per-iteration change fraction over the last 48 iterations is at most
  1 % below its mean over the 48 iterations before, i.e. the change fraction has
  reached its floor (the fast phase is over);
- the number of cells with at least `min_molecules_per_cell` molecules changed by
  at most 2 % over the last 99 iterations.

The loop then runs the 50-iteration vote window after *t* and stops at *t* + 50.
The result is exactly the result of `--iters` *t* + 50, including
`assignment_confidence`, `lifespan` and the expected-count layer. Without a
plateau by iteration 450 the run ends at the cap of 500 iterations with the
fixed `--iters 500` result; `--iters auto:N` sets another cap (the rule may then fire up to
iteration *N* − 50). In the config file use `iters = "auto"` or
`iters = "auto:800"` in `[segmentation]`.

The log names the stop, for example:

```text
Plateau reached at iteration 267 (--iters auto): running the 50-iteration vote window, stopping at iteration 317.
--iters auto: plateau reached at iteration 267; stopped after the 50-iteration vote window at iteration 317 of at most 500.
```

and the report's Summary and Convergence sections repeat it. Resuming a run
that stopped at a chunk boundary keeps the finished chunks, so `--resume`
gives the result of the uninterrupted run.

What to expect, from 23 simulated datasets and 5 real crops with 5 input row
orders each, and the 70 crops of the benchmark suite's quick tier:

- the plateau comes after a median of about 250-270 iterations, so about 300-330
  iterations run; the stop does not move later on larger inputs;
- accuracy and admixture are the same as with fixed `--iters 500` within
  run-to-run noise, and about 97-99 % of the cells match that result, more than
  between two fixed runs with a different input row order (85-92 %);
- the segmentation stage takes 30-40 % less time and the whole run 15-45 % less
  CPU time: about a third on large slides, less where molecule clustering
  dominates (panels of thousands of genes);
- the outputs have about 2-3 % more cells, never fewer, because the cell count
  keeps falling slowly with more iterations (see above). On real data nearly all
  of the extra cells are fragments below `min_molecules_per_cell`; the number of
  cells above it stays about the same;
- on some datasets (ISS and CosMx whole-transcriptome crops in the benchmark
  suite) the cell count drifts until the cap, and the run takes the full 500
  iterations with the fixed `--iters 500` result.

The convergence panel of the segmentation report (`-p`) shows the same
statistics: the number of cells above each size threshold per iteration, its
change between consecutive 3-iteration windows, and the stability summary.
## Threading

`run`, `preview` and `segfree` use the same `--threads` / `-t` option and
`threads` config key. An explicit CLI value takes precedence over the config;
auto (`0`) uses `OMP_NUM_THREADS`, then the number of physical CPU cores the process may run on.
The effective count is logged at startup; some steps remain serial.

Repeated runs are deterministic for the same data and parameters, and the
outputs do not depend on the thread count: any number of threads gives the
same result.

## Molecule order {#molecule-order}

`run`, `preview` and `segfree` load the molecules and then always process
them in a spatial order: they are sorted along a Morton (Z-order) curve of a
grid of x/y cells, so
molecules that are close in space are close in memory. The cell size is chosen
from the density of the data (about 64 molecules per cell), so no coordinate
unit is assumed, and 3D data is ordered by its x/y footprint. Molecules that
fall into one cell keep their input row order.

This matters for speed when the input is not stored in a spatial order (Atera
stores each tile sorted by gene): every stage walks the neighbours of every
molecule, and with a spatial order they are nearby in memory. The result
changes like it does for any other row order of the input, because the random
streams of the assignment and colour steps are keyed by the molecule index.
**Every per-molecule output is written in the input row order**, and per-cell
outputs are unaffected.

## Large datasets and resources

A run needs roughly 0.5 KB of memory per molecule, plus a gene-panel term, and
takes about 16 CPU-minutes per million molecules at 377 genes. Before starting
a large run, ask Baysor to predict it with the same arguments:

```bash
baysor run -s 4.3 --dry-run molecules.parquet :prior
```

This prints the `-m auto` estimate, the predicted peak memory and the [chunk plan](resources.md#chunks)
of the run that will execute (the chunks, their predicted peaks, the
once-per-section stages and the scratch estimate), without segmenting anything.
Every run logs its chunk plan and warns when the run's predicted peak is above
the available memory or the memory limit; the detection pass logs the tissue
sections and their predicted peaks (see [chunks](resources.md#chunks) and
[split runs](resources.md#split-runs)).

To compare scale, minimum-molecule, prior-confidence or clustering settings
before a full run, segment a representative crop:

```bash
baysor run -s 4.3 --prior-segmentation-confidence 0.5 \
  --crop auto molecules.parquet :prior
```

Inspect the crop, choose the parameters, then run the full input **without
`--crop`**. `--crop auto:N` requests another approximate target size. The
selected bounds are logged and saved in the parameter dump; a resumed run
chooses the same window again from the same input. See
[Choosing a crop automatically](resources.md#choosing-a-crop-automatically-crop-auto)
for how the selection works, how to reuse its bounds, and its limitations.

For all options and defaults, see the [CLI reference](cli.md) or run
`baysor run --help`.
