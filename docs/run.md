# Cell segmentation

```bash
baysor run -m 30 -s 8 molecules.csv
```

| Parameter | Meaning |
| --- | --- |
| `-m` | Minimum molecules expected in a real cell. Required on the CLI or in a config. |
| `-s` / `--scale` | Approximate cell radius, in coordinate units. Or pass a [prior](priors.md) as the second input to estimate it; `--prior-segmentation-confidence` controls trust in the prior (default `0.2`). |
| `-c` | [TOML config](configuration.md); CLI flags override its values. |
| `-o` | Output directory (default `segmentation`). |
| `--threads` / `-t` | Worker threads; physical CPU cores by default. |

The input is a CSV / Parquet table with `x`, `y` and `gene` columns; optional
`z` enables 3D segmentation. See [Input data](inputs.md) for other column
names and [Xenium](xenium.md) for `experiment.xenium` inputs. Need the binary?
See [Installation](installation.md).

## Choose `-m` and scale

`30` and `8` above are examples, not defaults. `-m` depends on how many
molecules your protocol detects per cell: sparse protocols need smaller
values than dense ones. It sets neighborhood and noise-estimation defaults,
not a strict filter on the size of output cells. To remove small cells after
segmentation, use `n_transcripts` in the [cell statistics](output_files.md#segmentation_cell_statscsv).

Scale is the most sensitive parameter. Use an approximate cell radius in the
same units as the coordinates (e.g. microns or pixels), not the diameter.
A poor choice can lead to over- or under-segmentation. `--scale-std` describes
variation across cells: the default is `25%` of scale, or you can pass an
absolute value.

A run needs a positive `-m` and either an explicit scale or a usable prior.
Use a [preview](preview.md) or a small crop to check the data and parameters
before a full run; [`--crop auto`](#large-datasets-and-resources) picks a
representative crop for you, and `--dry-run` predicts the resources it needs.

Baysor validates the input columns before segmentation. A few broken rows are
dropped with a warning; many broken rows stop the run with an error that names
the problems. Pass `--ignore-input-errors` to drop them and continue. A run
that ends with 0 cells stops with an error instead of writing an empty output
bundle; that usually means the scale is in different units than the
coordinates. See [Input data](inputs.md#validation-and-error-handling).

After the noise model, Baysor checks the scale against the data: it warns when
`scale` is more than about 30× or less than about 0.3× the median signal
nearest-neighbour distance, and when the scale and molecule density imply an
expected molecules-per-cell far from `-m`. Both usually mean the scale and the
coordinates use different units (µm vs pixels) or the prior is misaligned.

## Use a prior segmentation

If the table contains prior cell labels in `cell_id`:

```bash
baysor run -m 30 --prior-segmentation-confidence 0.5 \
  -o out --threads 8 molecules.csv :cell_id
```

The prior can also be a TIFF mask or a CSV / Parquet boundary table. Without
`-s`, Baysor estimates scale from the prior. Confidence `0` removes the
prior's assignment penalty; `1` keeps each retained prior segment together,
but allows cells to merge or grow. See [Prior segmentation](priors.md) for
formats, unassigned labels and the confidence-1 guarantee.

Every run with a prior logs a `Prior diagnostics:` line: the prior type, the
number of retained segments, the share of molecules inside the prior and the
molecule bounding box (next to the mask size for image priors). A prior that
covers less than 1 % of the molecules stops the run with a unit/origin hint
instead of being ignored silently.

## Use a config

Save your settings in [a config file](configuration.md), then run:

```bash
baysor run -c config.toml -o out --threads 8 molecules.csv
```

The config must provide `min_molecules_per_cell` and a scale or prior. Protocol
[presets](configuration.md#protocol-presets) provide starting points; they
are downloaded separately from the binary.

## Inspect the results

The default [output bundle](outputs.md) contains molecule assignments
(`segmentation.csv`), cell statistics (`segmentation_cell_stats.csv`), a count
matrix (`segmentation_counts.loom`) and cell polygons. Add `-p` / `--plot` to
write two offline [HTML reports](reports.md): `dataset_report.html` (the whole
dataset with cell outlines in zoomed insets) and `segmentation_report.html`
(QC summary with warnings, spatial QC maps and a gallery of the worst spots).
Add `--image NAME=PATH --image-pixel-size UM` to show stain images under the
molecules.
Use `--output-style parquet` for Parquet tables and a 10x-style HDF5 matrix.

## Clustering methods

Molecule clustering supplies a coarse cell-type prior; it is not the final
cell segmentation. The default is `mrf` with `4` clusters. Alternatives are
`louvain`, `leiden` and `none` (no clustering prior).

For very large, high-gene-panel runs, try `--cluster-method louvain
--n-clusters 10`. For graph methods, the cluster count is a target after
merging communities; for `mrf` it is the fitted count. See the
[CLI reference](cli.md#clustering) for advanced controls.

Compartment segmentation (`--nuclei-genes` / `--cyto-genes`) is not implemented
in C++; setting either option makes `run` exit with an error.

## Long runs: checkpoints and resume

Runs save checkpoints by default: after molecule clustering, every 30 minutes
during the segmentation iterations and after the segmentation. If a run fails,
is killed or reaches a time limit, rerun the same command with `--resume`; the
log of the stopped run prints this command. The resumed run gives the same
results as an uninterrupted one. Ctrl-C or SIGTERM during the iterations
saves a checkpoint before exiting. A successful run removes its checkpoint.
See [Checkpoints and resume](checkpoints.md) for the options, the checks
`--resume` makes, exit codes and use with SLURM or workflow managers.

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
the stage start and end lines, the convergence summary and the save messages.
Two environment variables control the behaviour:

| Variable | Effect |
| --- | --- |
| `BAYSOR_LOG_LEVEL` | Log level (`trace`, `debug`, `info`, `warn`, `error`, `critical`, `off`; default `info`). `debug` restores one `Iter k/N: …` line per iteration for both the segmentation and the molecule-clustering loops. |
| `BAYSOR_NO_PROGRESS` | Set to `1`/`true`/`yes`/`on` to disable the interactive bar even on a terminal. |

On Ctrl-C or SIGTERM the bar line is ended before the interruption messages
and the resume command are printed (see [Checkpoints and resume](checkpoints.md)).

Warnings and errors go to **stderr** as well as to the log and stdout, so a
pipeline that keeps only stderr (Nextflow `.command.err`, sopa) still sees the
reason a run failed. The run's provenance — version, git commit, full command,
thread count and input size — is logged at startup and written to
[`run_info.json`](output_files.md#run_infojson) in the output directory.

## Threading

`run`, `preview` and `segfree` use the same `--threads` / `-t` option and
`threads` config key. An explicit CLI value takes precedence over the config;
auto (`0`) uses `OMP_NUM_THREADS`, then the number of physical CPU cores.
The effective count is logged at startup; some steps remain serial.

Repeated runs are deterministic for the same data, parameters and thread
count. Multi-threaded outputs agree across multi-threaded counts, but a
single-threaded run can differ.

## Large datasets and resources

A run needs roughly 0.5 KB of memory per molecule, plus a gene-panel term, and
takes about 16 CPU-minutes per million molecules at 377 genes. Before starting
a large run, ask Baysor to predict it with the same arguments:

```bash
baysor run -m 50 -s 4.3 --dry-run molecules.parquet :prior
```

This prints the predicted peak memory, CPU time and wall time with an
uncertainty band and compares the peak with the available memory, without
segmenting anything. Every real run logs the same estimate after loading, and
warns (with remedies) when the prediction does not fit into the available
memory or the cgroup limit.

To try parameters before a full run, crop automatically to a representative
window that is dense, inside tissue and has a gene composition close to the
whole dataset:

```bash
baysor run -m 50 -s 4.3 --crop auto molecules.parquet :prior      # ~150,000 molecules
baysor run -m 50 -s 4.3 --crop auto:40000 molecules.parquet :prior
```

The chosen bounds are logged and written into `segmentation_params.dump.toml`,
so the same run can be reproduced with explicit `--x-min/--x-max/--y-min/--y-max`
flags. `--crop auto` works in 2D and 3D, respects the input filters and crops a
prior consistently; a resumed run (`--resume`) reuses the window of its
checkpoint. See [Large datasets and resources](resources.md) for the
model, its accuracy, the crop algorithm and examples.

For all options and defaults, see the [CLI reference](cli.md) or run
`baysor run --help`.
