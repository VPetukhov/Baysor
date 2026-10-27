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
| `--cosmx` | — | CosMx flat-file directory or `*_tx_file.csv[.gz]`: columns, pixel size, control filters, prior `:cell_ID` per FOV. |
| `--merscope` | — | MERSCOPE region directory or `detected_transcripts.csv`: columns, `Blank-*` filter, prior `:cell_id`. |
| `--coordinate-scale` | `1` | Micrometres per x/y unit of the input (e.g. pixel size); coordinate bounds and the scale are in micrometres. |
| `--z-coordinate-scale` | `1` (or preset spacing) | Multiplier for z only, before bounds/crop; CosMx 0.8 µm and MERSCOPE 1.5 µm per plane. Use `1` for already-micron z. |

| Option | Default | Meaning |
| --- | --- | --- |
| `-c, --config` | — | TOML file; use the space-separated form `-c config.toml`. |
| `--strict-config` | off | Treat unknown config sections and keys as an error instead of a warning (see [Configuration](configuration.md#unknown-sections-and-keys)). |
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
| `--image` | — | `NAME=PATH` of a TIFF stain image; repeat for several images. Multi-page stacks are max-projected. Replaces the images of the config. |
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
| `--gene-map` | — | **Experimental.** TSV/CSV table with the columns `gene` and `metagene` (`.gz` allowed) that relabels genes for the segmentation only: shared metagenes are summed, `NA` or an empty metagene hides the gene from every model part while its molecules stay. All outputs keep the original genes. See [gene maps](inputs.md#experimental-gene-maps). |
| `--gene-filter-per-cluster` | `auto` | Built-in gene filter 1/2 (algo-v2): keep a gene that is among this many most enriched genes of some first-pass molecule cluster, with a depth cap. `0` turns it off; `auto` = `100` for panels of ≥ 1 000 loaded genes, off otherwise. Off with `--gene-map`. See [built-in gene filter](inputs.md#built-in-gene-filter). |
| `--gene-filter-min-molecules` | `10` | Floor of both filters: genes with fewer molecules are `NA` (never un-hidden). |
| `--gene-filter-cell-target` | `50` | `per-cluster` depth cap: at most `clip(1 − target / m_cell, 10 %, 70 %)` of the molecules are hidden, *m_cell* the molecules per prior unit (or density × π·scale²). |
| `--gene-filter-top-n` | `0` | Built-in gene filter 2/2 (algo-v2): keep this many floor survivors with the most molecules; `0` turns it off. Off with `--gene-map`. Both filters enabled keep only the genes that both keep. Writes `gene_filter.tsv`. |
| `--gene-filter-seed` | `0` | `per-cluster`: seed of the first-pass molecule clustering. |

These flags are `run`-only. The corresponding [config keys](configuration.md#molecules-data)
also apply to `preview` and `segfree`.

### Scale and convergence

| Option | Default | Meaning |
| --- | --- | --- |
| `-s, --scale` | — | Approximate cell radius. A positive scale disables scale estimation from the prior. |
| `--scale-std` | `25%` | Scale variation across cells: absolute value or percentage of scale. Replaced by the prior estimate when scale is estimated from a prior. |
| `--iters` | `auto` | Stop at the plateau, capped at 500 iterations; `auto:N` sets cap *N*. An explicit number *N* runs exactly *N* iterations (`--iters 500` reproduces the previous default segmentation). See [Choosing `--iters`](run.md#choosing-iters). The final vote uses the last 50 iterations, or all iterations for shorter runs. |
| `--n-cells-init` | auto | Initial cell count; derived from molecule count and `-m`, reduced when a prior is available. |

### Resources and cropping

| Option | Default | Meaning |
| --- | --- | --- |
| `--crop` | off | `auto` or `auto:N` (N target molecules, default `150000`): choose a dense, representative window and record it in the params dump. `run` and `preview`. |
| `--dry-run` | off | Predict peak memory, CPU and wall time for these inputs and exit without segmenting. `run` only. |

See [Large datasets and resources](resources.md).

### Clustering

| Option | Default | Meaning |
| --- | --- | --- |
| `--cluster-method` | `mrf` | `mrf`, `louvain`, `leiden` or `none`; `ica_mrf` is a legacy alias for `mrf`. |
| `--n-clusters` | auto | Exact count for `mrf` (default `4`); merged target for `louvain` / `leiden` (default `10`). |
| `--cluster-resolution` | `1.0` | Advanced overclustering resolution for graph methods. |
| `--cluster-graph-k` | `15` | NCV neighbors for graph clustering and NCV UMAPs. |
| `--cluster-n-dims` | `20` | NCV dimensions used by graph methods. |
| `--cluster-basis-sample-size` | `100000` | Maximum NCV basis anchors for graph methods. |
| `--mrf-weight` | `1` | `mrf` only (algo-v2): floor of the MRF neighbour weight. The weight is always `max(mrf-weight, K / d̄)`, *K* `--n-clusters`, *d̄* the mean confidence-weighted neighbour weight of the molecule graph (logged), and the mean-field E-step is damped with `p = 0.5 p_prev + 0.5 p_E`. See [MRF molecule clustering](#mrf-molecule-clustering). |

#### MRF molecule clustering

With `--cluster-method mrf` (the default) the neighbour term is scaled with the
cluster count: `w = max(--mrf-weight, K / d̄)`, where `d̄` is the mean over
molecules of the summed confidence-weighted edge weights and `K` is
`--n-clusters`. At the fixed weight 1 the neighbour term is too weak for
`K ≳ 10` types and the profiles drift. The stronger weight needs the damped
synchronous update, `p = δ p_prev + (1 − δ) p_E` with a fixed `δ = 0.5`,
without which the update oscillates up to the iteration cap. Both are the only
MRF behaviour since algo-v2; the tuning switches for the per-K factor and the
damping are gone. At the default `K = 4` the formula is
inert (`K / d̄ ≈ 1` for the usual `d̄ ≈ 3.5–4.9`), so the extra work is the
damping: about 27 % more MRF iterations.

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
| `-p, --plot` | off | Write the [HTML reports](reports.md) `dataset_report.html` and `segmentation_report.html`. |
| `--skip-ncv-color` | off | Skip NCV color embedding; omits `ncv_color` from the molecule table. |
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
| `--crop` | off | `auto` or `auto:N`: preview a representative window instead of the whole dataset. |
| `-o, --output` | `preview.html` | Output HTML file, not a directory. |

## Segmentation-free analysis (`segfree`)

In addition to the [shared options](#input-and-threads-all-subcommands):

| Option | Default | Meaning |
| --- | --- | --- |
| `-k, --k-neighbors` | auto | Neighbors per NCV; `max(n_genes / 10, min_molecules_per_cell, 3)` with integer division. |
| `-o, --output` | `ncvs.loom` | Output Loom file, not a directory. |
