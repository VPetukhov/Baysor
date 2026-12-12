# Command-line reference

Start with [Cell segmentation](run.md), [Preview](preview.md) or
[Segmentation-free analysis](segfree.md) for typical commands. These tables
list the CLI options and defaults without a config file. Config values
become defaults; explicit CLI flags override them.

```bash
baysor run --help
baysor preview --help
baysor segfree --help
```

## Input and threads (all subcommands)

Each subcommand takes one required input: a CSV / Parquet molecule table or
Xenium `experiment.xenium` manifest, or one platform flag instead. See
[Input data](inputs.md) and [Platforms](platforms.md).

| Option | Default | Meaning |
| --- | --- | --- |
| `--xenium` | — | Xenium output bundle (directory with `experiment.xenium`, or its transcript file): columns, `qv >= 20`, control filters, `-m 50`, prior `:cell_id`. Replaces the coordinates argument; for `run` the only positional argument is then the prior (`none`: no prior). |
| `--atera` | — | 10x Atera bundle directory, `experiment.spatial` manifest or `transcripts.zarr.zip`: native Zarr input, control filtering and packed `cell_id` prior. Replaces the coordinates argument; for `run` the only positional argument is then the prior (`none`: no prior). |
| `--cosmx` | — | CosMx flat-file directory or `*_tx_file.csv[.gz]`: columns, pixel size, control filters, prior `:cell_ID` per FOV. |
| `--merscope` | — | MERSCOPE region directory or `detected_transcripts.csv`: columns, `Blank-*` filter, prior `:cell_id`. |

The coordinate scales are config keys only: set `[molecules] coordinate_scale`
and `z_coordinate_scale` in a config file. The platform flags set them to the
vendor values; see [z coordinates](platforms.md#z-coordinates-in-micrometres).

| Option | Default | Meaning |
| --- | --- | --- |
| `-c, --config` | — | TOML file; use the space-separated form `-c config.toml`. |
| `-m, --min-molecules-per-cell` | — | Minimum molecules expected in a real cell. Must be positive (CLI or config); drives derived defaults. |
| `-x, --x-column` | `x` | x-coordinate column. |
| `-y, --y-column` | `y` | y-coordinate column. |
| `-z, --z-column` | `z` | Optional z-coordinate column. |
| `-g, --gene-column` | `gene` | Gene-name column. |
| `--qv-column` | `qv` | Quality-value column used by `--min-qv`. |
| `--min-qv` | `-1` | Drop molecules below this quality value; disabled unless set to a nonnegative value. |
| `--ignore-input-errors` | off | Drop invalid input rows and continue with a warning instead of stopping. See [input validation](inputs.md#validation-and-error-handling). |
| `--force-2d` | off | Ignore the z column. |
| `--x-min`, `--x-max` | −∞, +∞ | Keep molecules within this x range. |
| `--y-min`, `--y-max` | −∞, +∞ | Keep molecules within this y range. |
| `--z-min`, `--z-max` | −∞, +∞ | Keep molecules within this z range. |
| `-t, --threads` | auto | Worker threads; `OMP_NUM_THREADS`, then physical CPU cores. |

### Stain images (`run`, `preview`)

Images shown in the [HTML reports](reports.md#stain-images) (`run --plot`,
`preview`); they do not affect the segmentation.

| Option | Default | Meaning |
| --- | --- | --- |
| `--image` | — | `NAME=PATH` of a TIFF stain image; repeat for several images. Multi-page stacks are max-projected. Images are CLI-only: there is no config section for them. |
| `--image-pixel-size` | — | Image pixel size in micrometres; required with images. |
| `--image-origin` | `0,0` | Molecule coordinates `X,Y` of the image corner (pixel 0,0). Use `--image-origin=-1,-2` for negative values. |

`--help` lists a subcommand's options. `baysor --version` prints the release
version.

## Cell segmentation (`run`)

The optional second input is a [prior segmentation](priors.md): a TIFF mask,
a boundary table or `:column_name` from the molecule table. With a platform
flag it is the only positional argument.

### Filtering

| Option | Default | Meaning |
| --- | --- | --- |
| `--min-molecules-per-gene` | `1` | Drop genes with fewer molecules. |
| `--exclude-genes` | empty | Comma-separated gene names or glob patterns (`*`, `?`); quote patterns, e.g. `--exclude-genes 'Blank*,MALAT1'`. |

These flags are `run`-only. The corresponding [config keys](configuration.md#molecules-data)
also apply to `preview` and `segfree`.

### Scale and convergence

| Option | Default | Meaning |
| --- | --- | --- |
| `-s, --scale` | — | Approximate cell radius. A positive scale disables scale estimation from the prior. |
| `--scale-std` | `25%` | Scale variation across cells: absolute value or percentage of scale. Replaced by the prior estimate when scale is estimated from a prior. |
| `--iters` | `auto` | Stop at the plateau, capped at 500 iterations; `auto:N` sets cap *N*. An explicit number *N* runs exactly *N* iterations (`--iters 500` reproduces the previous default segmentation). See [Choosing `--iters`](run.md#choosing-iters). The final vote uses the last 50 iterations, or all iterations for shorter runs. |
| `--n-cells-init` | auto | Initial cell count; derived from molecule count and `-m`, reduced when a prior is available. |
| `--global-params` | — | Use the global parameters written by `--save-global-params` instead of estimating them: scale, `n_cells_init` (scaled to this run's molecule count), the noise model, the graph thresholds and the MRF profile trajectory. |
| `--save-global-params` | — | Write the estimated (or injected) global parameters to this JSON file, plus `<name>.profiles.bin` with the MRF profile trajectory. See [global parameters](output_files.md#global-parameter-files). |

### Resources and cropping

| Option | Default | Meaning |
| --- | --- | --- |
| `--crop` | off | `auto` or `auto:N` (approximate target, default `150000`): choose a window for `run` or `preview`; `run` records the bounds in the params dump. See [crop selection and limits](resources.md#choosing-a-crop-automatically-crop-auto). |
| `--dry-run` | off | Predict peak memory, CPU and wall time for these inputs and exit without segmenting; for a dataset with several tissue pieces, the peak of the largest one. When a piece is above the chunk cap, also print the [chunk plan](resources.md#chunks) with each chunk's predicted initial cells, its predicted peak and the stage that binds it, the piece-wide stages' predicted peaks (the report and the merges) and the scratch space (nothing is written). `run` only. |
| `--component-gap` | `150` | Tissue pieces whose tissue comes closer than this (coordinate units) are one [component](resources.md#tissue-pieces). `run` only. |
| `--no-components` | off | Do not look for [disconnected tissue pieces](resources.md#tissue-pieces): segment the whole dataset in one run (no [split](resources.md#split-runs)), no `components.png` / `components.json`. `run` only. |
| `--no-component-mask` | off | Keep the mask off: the sparse molecules of an ambient-RNA cloud are not removed from the tissue map before the pieces are linked, so a cloud on the glass may join separate pieces (see [tissue pieces](resources.md#tissue-pieces)). `run` only. |
| `--memory-limit` | `6G` | Memory limit of one [chunk](resources.md#chunks): a chunk's core + halo is predicted to run within it in every per-chunk stage (`max(floor, base + bytes per row + bytes per initial cell x the chunk's initial cells)`), and the chunk row cap, the core cap and the report sample are derived from it. A plain number is GiB; suffixes `B`, `K`, `M`, `G`, `T` (optionally `iB`) are accepted. A limit below the largest stage's linear base plus one row (about 512 MiB, the NCV colour fit) cannot hold a chunk and stops the run or dry run with an error naming the smallest workable limit. The run warns when the machine has less memory available than the limit, and when a stage's fixed floor (2.45 GiB at the measured worst case) is above it. With a limit the automatic in-memory/file choice of the fits is deterministic: it follows the limit and the model, so the same plan behaves the same on every machine. `run` only. |
| `--chunk-size` | from `--memory-limit` | Molecules in a chunk core (T), the hard core cap: a [tissue piece](resources.md#chunks) above it is cut into chunks, whose core and halo rows are written to a scratch store, and their shared parameters are fitted from all chunks together. An explicit value overrides the derived core cap but not the memory limit's cap on core + halo. `run` only. |
| `--chunk-target` | `0.9` | Target chunk core as a fraction of the derived core cap. The plan aims below the cap so the seams can move mass up to it; `1` targets the cap and gives the minimal chunk count. `run` only. |
| `--chunk-exact-balance` | off | Plan the minimal number of chunks with the exact balance of C3b (every core at most the core cap) instead of the soft target; a chunk whose actual halo still exceeds the memory limit is split anyway. `run` only. |
| `--chunk-scratch` | `<output>/chunks` | Scratch directory of the chunk store. `run` only. |
| `--chunk-halo` | `6 x scale` | Halo of a chunk in coordinate units; by default six times the scale (estimated from a column prior when it is not given). `run` only. |
| `--chunk-planner` | `seam` | Cut geometry of the chunks: `seam` cuts through the least connected tissue along the ambient mask, `shape` uses straight shape-planned cuts (see [chunks](resources.md#chunks)). `run` only. |
| `--no-chunk-prior-cells` | off | Do not snap whole prior cells into one chunk: with a column prior, every eligible cell is normally kept whole (all its molecules are core in one chunk) and the seams prefer not to cross cells; this flag restores the pure geometric rule. `run` only. |
| `--no-chunks` | off | Do not plan chunks: a piece above the chunk cap is segmented in one run, which needs its whole memory. `run` only. |
| `--chunks-independent-parameters` | off | Chunks of one tissue piece fit their parameters separately, each as a run on its core and halo, instead of sharing the piece's. `run` only. |
| `--keep-scratch` | off | Keep the chunk store when a run no longer needs it. `run` only. |
| `--chunks-run-monolith` | off | Developer option: write the chunk store and then segment the whole dataset in one run anyway. `run` only. |
| `--chunks-force` | off | Developer option: plan one chunk per tissue piece whatever `--chunk-size` says, so the chunk machinery runs on a single block; it must reproduce the monolith's parameters bitwise. `run` only. |

See [Large datasets and resources](resources.md), including [how automatic crop selection works](resources.md#choosing-a-crop-automatically-crop-auto).

### Clustering

| Option | Default | Meaning |
| --- | --- | --- |
| `--cluster-method` | `mrf` | `mrf`, `louvain`, `leiden` or `none`; `ica_mrf` is a legacy alias for `mrf`. |
| `--n-clusters` | auto | Exact count for `mrf` (default `4`); merged target for `louvain` / `leiden` (default `10`). |
| `--cluster-resolution` | `1.0` | Advanced overclustering resolution for graph methods. |
| `--cluster-graph-k` | `15` | NCV neighbors for graph clustering and NCV UMAPs. |
| `--cluster-n-dims` | `20` | NCV dimensions used by graph methods. |
| `--cluster-basis-sample-size` | `100000` | Maximum NCV basis anchors for graph methods. |

### Prior handling

| Option | Default | Meaning |
| --- | --- | --- |
| `--prior-segmentation-confidence` | `0.2` | Prior confidence in `[0, 1]`; see [Prior behavior](priors.md#prior-behavior). |
| `--unassigned-prior-label` | `0` | Column-prior value meaning no assignment. Use `--unassigned-prior-label=-1` for negative values. |
| `--prior-fov-column` | — | Column that makes the ids of a `:column` prior unique when cells are numbered within each field of view (CosMx `cell_ID` with `fov`); labels become `<fov>_<id>`. |

### Output

| Option | Default | Meaning |
| --- | --- | --- |
| `-o, --output` | `segmentation` | Output directory. |
| `--output-style` | `legacy` | `legacy` or `parquet`; see [Outputs](outputs.md). |
| `--polygon-format` | `FeatureCollection` | `FeatureCollection`, `GeometryCollection`, `GeometryCollectionLegacy` or `none` (case-insensitive). Legacy output only. |
| `--count-matrix-format` | `loom` | `loom` or `tsv`. Legacy output only. |
| `-p, --plot` | off | Write one offline [HTML report](reports.md), `report.html`, with Segmentation Statistics, Dataset Report and QC maps tabs. In a chunked run the report molecule sample is sized by the report's own model (its per-sample-row and per-cell costs against `--memory-limit`), the cell table and the cell outlines are streamed (only the inset windows' outlines are loaded), and the whole-piece gene manifold is accumulated from every chunk's NCV sums. The report states the run's true process peak. |
| `--ncv-method` | `fast` | [NCV colours](reports.md#ncv-colours) of the molecule table (`ncv_color`) and the reports: `fast` (gene colours averaged over the molecule graph), `full` (per-molecule NCVs and a molecule UMAP; slower) or `no` (no colours, no `ncv_color` column). Overrides `[plotting] ncv_method`. A [chunked](resources.md#chunks) piece uses the same method, applied chunk by chunk (one piece-wide colour model). |
| `--skip-ncv-color` | off | Same as `--ncv-method no`; an error together with `--ncv-method fast` or `full`. |
| `--no-expected-counts` | off | Do not write the [expected-count matrix](outputs.md#expected-counts) (Loom layer `expected`, `feature_matrix_expected.h5` or `segmentation_counts_expected.tsv`). Same as `[segmentation] expected_counts = false`. Part of the `--resume` parameter check. |

### Checkpoints

See [Checkpoints and resume](checkpoints.md).

| Option | Default | Meaning |
| --- | --- | --- |
| `--resume` | off | Continue an interrupted run from its checkpoint; start from the beginning if there is none. |
| `--checkpoint-interval` | `30m` | Time between checkpoints during the segmentation iterations (`90s`, `30m`, `1h30m`; a bare number means minutes); `0` keeps only the checkpoints after clustering and after the segmentation. |
| `--checkpoint-dir` | `<output>/checkpoint` | Checkpoint directory. |
| `--keep-checkpoints` | off | Keep the checkpoint after a successful run. |
| `--no-checkpoints` | off | Write no checkpoints; incompatible with `--resume`. |

`run` exits with `0` on success, `1` on errors (including invalid input and a
segmentation with 0 cells), `3` when the core outputs are written but NCV
colors, polygons or an HTML report failed, and `130` / `143` when interrupted
by SIGINT / SIGTERM. See [exit codes](checkpoints.md#exit-codes-and-partial-results).

### Not implemented

`--nuclei-genes` and `--cyto-genes` accept comma-separated compartment-specific
genes (default empty), but compartment segmentation is not implemented in
C++. Setting either option makes `run` exit with an error.

## Dataset preview (`preview`)

In addition to the [shared options](#input-and-threads-all-subcommands):

| Option | Default | Meaning |
| --- | --- | --- |
| `--crop` | off | `auto` or `auto:N` (approximate target, default `150000`): preview the selected window instead of the whole dataset. See [crop selection](resources.md#choosing-a-crop-automatically-crop-auto). |
| `--ncv-method` | `fast` | [NCV colours](reports.md#ncv-colours): `fast`, `full` or `no`, as for `run`. |
| `-o, --output` | `preview.html` | Output HTML file, not a directory. |

## Segmentation-free analysis (`segfree`)

In addition to the [shared options](#input-and-threads-all-subcommands):

| Option | Default | Meaning |
| --- | --- | --- |
| `-k, --k-neighbors` | auto | Neighbors per NCV; `max(min(n_genes / 10, 400), min_molecules_per_cell, 3)` with integer division. |
| `-o, --output` | `ncvs.loom` | Output Loom file, not a directory. |
