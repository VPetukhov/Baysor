# Configuration

Save input and segmentation settings in a TOML file and pass it with `-c`.
Explicit CLI flags override the file:

```bash
baysor run -c config.toml -o out --threads 8 molecules.csv
```

A minimal `config.toml` for a table with `x`, `y` and `gene` columns is:

```toml
[segmentation]
scale = 8.0
```

The scale is an example; choose it for your [dataset](run.md#choose-m-and-scale).
`min_molecules_per_cell` is estimated from the data unless the config or `-m`
sets it. Output choices such as `--output-style`
and `--plot` are CLI flags, not config keys. Use the space-separated form
`-c config.toml` or `--config config.toml`.

## Protocol presets

For Xenium, Atera, CosMx and MERSCOPE bundles use the built-in presets instead:
`--xenium`, `--atera`, `--cosmx` or `--merscope` (see
[Platforms](platforms.md)). A config given with `-c` is applied on top of them.

For other protocols, download a preset separately from the binary, then
adjust it for your data:

| Preset | Use |
| --- | --- |
| [xenium.toml](https://github.com/kharchenkolab/Baysor/blob/cpp-0.9.0/configs/xenium.toml) | Xenium column names, control-gene filters, `min_molecules_per_cell = 50`, prior confidence `0.5` and unassigned label `UNASSIGNED`. Superseded by `--xenium`. |
| [iss.toml](https://github.com/kharchenkolab/Baysor/blob/cpp-0.9.0/configs/iss.toml) | Sparse ISS data. |
| [osm_fish.toml](https://github.com/kharchenkolab/Baysor/blob/cpp-0.9.0/configs/osm_fish.toml) | osm-FISH data. |
| [starmap.toml](https://github.com/kharchenkolab/Baysor/blob/cpp-0.9.0/configs/starmap.toml) | STARmap data. |

See the [Xenium workflow](xenium.md) for a download-and-run command, or
[example_config.toml](https://github.com/kharchenkolab/Baysor/blob/cpp-0.9.0/configs/example_config.toml)
for a template listing every key with its default (the compatibility aliases of
the tables below are not repeated there).

## Config key reference

Missing keys keep their defaults. Use `key = value` lines in the tables
below; quote strings and use `true` / `false` for booleans. `#` starts a
comment. Invalid numeric or boolean values cause an error. Unknown tables
and keys are an error with a did-you-mean suggestion (dashed Julia-era keys
such as `min-molecules-per-cell` are matched against
`min_molecules_per_cell`). See
[Unknown tables and keys](#unknown-tables-and-keys).

Derived defaults use integer division and `m = max(min_molecules_per_cell, 3)`,
with the estimated value under `"auto"`.

### Top-level keys

Place these before any `[table]`.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `threads` | int | `0` | Worker threads; auto uses `OMP_NUM_THREADS`, then the physical CPU cores the process may run on. |

## `[molecules]` / `[data]`

Use `[molecules]` in new configs. `[data]` is an alias; if both are present,
`[data]` is applied last.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `x`, `y`, `z` | string | `x`, `y`, `z` | Coordinate column names; z is optional. |
| `gene` | string | `gene` | Gene-name column. |
| `qv` | string | `qv` | Quality-value column used by `min_qv`. |
| `force_2d` | bool | `false` | Ignore the z column. |
| `min_molecules_per_gene` | int | `1` | Drop genes with fewer molecules. |
| `exclude_genes` | string | empty | Comma-separated gene names or glob patterns (`*`, `?`). |
| `gene_map` | string | empty | **Experimental** gene map file (`--gene-map`), see [gene maps](inputs.md#experimental-gene-maps). Applied after `min_molecules_per_gene` and `exclude_genes`; written to the params dump only when set. |
| `gene_filter_per_cluster` | string/int | `"auto"` | Built-in per-cluster filter (`--gene-filter-per-cluster`): top genes per first-pass cluster, `0` off, or `auto` (`100` for panels of ≥ 1 000 genes, off otherwise); off when `gene_map` is set. See [built-in gene filter](inputs.md#built-in-gene-filter). |
| `gene_filter_min_molecules` | int | `10` | Floor: genes with fewer molecules are `NA`. |
| `gene_filter_cell_target` | float | `50` | `gene_filter_per_cluster` cap `clip(1 − target / m_cell, 10 %, 70 %)`. |
| `gene_filter_top_n` | int | `0` | Built-in top-N filter (`--gene-filter-top-n`): keep this many floor survivors with the most molecules; `0` off. Combines with the per-cluster filter as an intersection. |
| `gene_filter_seed` | int | `0` | `gene_filter_per_cluster`: first-pass clustering seed. |
| `min_molecules_per_cell` | int or string | `"auto"` | Minimum molecules expected in a real cell: a positive integer, or `"auto"` (`0` means the same) to estimate it from the data once the scale is known, as `-m auto` does; see [Choose `-m` and scale](run.md#choose-m-and-scale). The parameter dump records the estimated value. |
| `confidence_nn_id` | int | `0` | Neighbors for noise-confidence estimation; `0` = `max(m / 2 + 1, 5)`. |
| `min_qv` | float | `-1` | Drop molecules below this quality value; negative disables. |
| `ignore_input_errors` | bool | `false` | Drop the unreadable input rows and continue instead of stopping the run when more than `max(10, 0.1 % of the rows)` are broken; same as `--ignore-input-errors`. |
| `x_min`, `x_max` | float | −∞, +∞ | Crop in x. |
| `y_min`, `y_max` | float | −∞, +∞ | Crop in y. |
| `z_min`, `z_max` | float | −∞, +∞ | Crop in z. |
| `min_molecules_per_segment` | int | `0` | Prior segment threshold; `0` = `max(m / 4, 2)`. Prefer this key in `[prior]`. |
| `coordinate_scale` | float | `1` | Micrometres per x/y unit of the input, applied on loading (e.g. the CosMx pixel size). Config only: there is no CLI flag. Coordinate bounds and the scale are in micrometres. Written to the params dump only when not `1`. |
| `z_coordinate_scale` | float | `1` | Multiplier for z only, before bounds/crop. Config only: there is no CLI flag; the presets set CosMx 0.8 µm and MERSCOPE 1.5 µm per plane. Set `1` for already-micron z. Written only when not `1`. |

## `[segmentation]`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `scale` | float | `-1` | Approximate cell radius; must be positive unless a usable prior supplies it. A positive value disables prior scale estimation. |
| `scale_std` | string | `"25%"` | Scale variation: absolute value or percentage of scale; replaced when scale is estimated from a prior. |
| `cluster_method` | string | `mrf` | `mrf`, `louvain`, `leiden` or `none`; legacy alias `ica_mrf`. |
| `n_clusters` | int | `0` | Auto = `4` for `mrf`, `10` for graph methods; exact count for `mrf`, merged target for `louvain` / `leiden`. |
| `cluster_resolution` | float | `1.0` | Advanced overclustering resolution for graph methods. |
| `cluster_graph_k` | int | `15` | NCV neighbors for graph clustering and NCV UMAPs. |
| `cluster_n_dims` | int | `20` | NCV dimensions used by graph methods. |
| `cluster_basis_sample_size` | int | `100000` | Maximum NCV basis anchors used by graph methods. |
| `mrf_weight` | float | `1` | `mrf` only: floor of the MRF neighbour weight `max(mrf_weight, K / d̄)`. The factor per cluster and the damping of the E-step are fixed. Same as `--mrf-weight`; see [MRF molecule clustering](cli.md#mrf-molecule-clustering). |
| `prior_segmentation_confidence` | float | `0.2` | Prior confidence in `[0, 1]`; see [Prior segmentation](priors.md). |
| `iters` | int or string | `"auto"` | Stop at the plateau, capped at 500 iterations; `"auto:N"` sets cap *N*. An integer *N* runs exactly *N* iterations (`iters = 500` reproduces the previous default segmentation). Omitted keys keep `"auto"`; CLI values override this key. See [Choosing `--iters`](run.md#choosing-iters). The final vote uses the last 50 iterations, or all iterations for shorter runs. |
| `n_cells_init` | int | `0` | Auto = `2 * floor(n_molecules / m)`, reduced when a prior is available. |
| `expected_counts` | bool | `true` | Also write the [expected-count matrix](outputs.md#expected-counts); `false` is the same as `--no-expected-counts`. Written to the params dump only when `false`; part of the `--resume` parameter check. |
| `estimate_scale_from_centers` | bool | `true` | Compatibility alias for `[prior].estimate_scale_from_prior`. |
| `unassigned_prior_label` | string | `0` | Compatibility alias for `[prior].unassigned_label`. |

## `[prior]`

These keys describe the [prior input](priors.md). The second CLI positional
argument overrides its type and source. Without a `type` key the table
keeps the prior of a [platform flag](platforms.md) (no prior otherwise). `[prior]` keys take precedence over
the compatibility forms above; explicit CLI flags override both.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `type` | string | `none` | `none`, `column`, `image` or `boundary`. |
| `path` | string | empty | TIFF mask or boundary-table path. |
| `column_name` | string | empty | Column name for a column prior, without the `:` prefix. |
| `unassigned_label` | string | `0` | Column-prior value meaning no assignment. |
| `fov_column` | string | empty | Column prior only: a column whose value makes the cell ids unique, for ids numbered within each field of view (CosMx `cell_ID` with `fov`); labels become `<fov>_<id>`. `--prior-fov-column`. Written to the params dump only when set. |
| `min_molecules_per_segment` | int | `0` | Discard smaller prior segments; `0` = `max(m / 4, 2)`. |
| `estimate_scale_from_prior` | bool | `true` | Estimate scale and scale variation from retained prior segments. |

## `[plotting]`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `gene_composition_neighborhood` | int | `0` | Spatial neighbors for NCVs; auto = `max(min(model genes / 10, 400), m, 3)`, so panels above 4,000 genes use k = 400. The model genes are the gene labels the segmentation uses, plus one for `NA` when a gene map or filter hides molecules. |
| `gene_composition_neigborhood` | int | — | Julia-era misspelling, still accepted; the correctly spelled key takes precedence. |
| `max_z_slices` | int | `10` | Maximum z-layers for 3D polygons; larger stacks are binned. Must be ≥ 1. |
| `polygon_style` | string | `compact` | How [cell polygons](output_files.md#how-the-polygons-are-drawn) are drawn: `compact` (non-overlapping, each cell stays within its convex hull grown by half a molecule spacing) or `strict` (non-overlapping, every molecule on its own cell's side of the boundaries). Also used for the outlines in the HTML reports. |
| `ncv_method` | string | `fast` | [NCV colours](reports.md#ncv-colours): `fast`, `full` or `no`, as `--ncv-method` (the CLI option wins); every section uses the same method, applied chunk by chunk. The Julia values `ri`, `dense` and `sparse` are an error. |
| `image_pixel_size` | float | `0` | Pixel size of the [stain images](reports.md#stain-images), µm; required with images. |
| `image_origin_x`, `image_origin_y` | float | `0` | Molecule coordinates of the stain-image corner (pixel 0,0). |

## QC flags

There is no `[qc]` config table. The per-cell `qc_flags` thresholds are fixed
(see [QC flags](output_files.md#qc-flags) for the rules and a pandas recipe that
recomputes all four flags from the outputs at other thresholds). A config that
still has a `[qc]` table is rejected as an unknown table.

A run records config values and its invocation in
[`segmentation_params.dump.toml`](output_files.md#segmentation_paramsdumptoml)
(or `run_params.toml` for Parquet output). Keep your original config as well:
the dump does not serialize every setting.

## `[sections]`

[Detection of disconnected tissue sections](resources.md#tissue-sections) before
loading. Section detection decides which molecules are fitted and segmented
together; each section gets its own parameters.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `independent` | bool | `true` | Find the sections, log the table and write `sections.png` and `sections.json`; `--no-independent-sections` sets `false`: the whole dataset is one section planned by `--memory-limit` like any other, with no section files. |
| `gap` | float | `150` | Sections whose tissue comes closer than this (coordinate units) are one section. Config key only: there is no CLI flag. |

The table is written to the params dump only when a key differs from its
default. The ambient-RNA mask and the dense-tissue check are always on; use
`--no-independent-sections` when section detection misjudges a dataset.

## `[chunks]`

[Chunks of a tissue section](resources.md#chunks): every run plans a section as
one chunk when it fits `--memory-limit` and cuts it into chunks otherwise. It
writes the store, fits the parameters the chunks share, segments every chunk,
stitches the cells that cross a seam and writes the section's merged outputs.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `memory_limit` | string | `"6G"` | Memory limit of one chunk; a plain number is GiB, `B`/`K`/`M`/`G`/`T` suffixes are accepted; `--memory-limit`. |
| `molecules` | int | `0` | Molecules in a chunk core, the hard core cap; `0` derives it from `memory_limit`, an explicit value overrides it without lifting the cap on core + halo. Config key only: there is no CLI flag. |
| `keep_scratch` | bool | `false` | Keep the store when it is no longer needed; `--keep-scratch`. |
| `halo` | float | `-1` | Halo size in coordinate units; negative means `6 x scale`. Config key only: there is no CLI flag. |

Like `[sections]`, the table is written to the params dump only when a key
differs from its default. The scratch directory is the `--chunk-scratch` CLI
flag only: it belongs to the machine and the run, not to the analysis settings,
and `scratch` is rejected as an unknown key in `[chunks]`. To run a section without
cutting it, use a `--memory-limit` above its peak (or `[chunks] molecules`
above its molecule count). With a column, image or boundary prior, every
eligible prior cell is snapped whole into one chunk; a cell too large, with too
many molecules or crossing tissue sections keeps the geometric seams.

## Unknown tables and keys

A config that names a table or key Baysor does not know stops the run with
an error that names the table or key and suggests the closest known name, so
a migrated or misspelled key cannot be dropped silently:

```text
Unknown config key 'min-molecules-per-cell' in [data]; did you mean 'min_molecules_per_cell'?
```

Dashed Julia-era keys are matched after replacing `-` with `_`, and an unknown
table is matched against the known tables (`[data]`, `[molecules]`,
`[segmentation]`, `[prior]`, `[plotting]`, `[sections]`, `[chunks]`).
Removed tables are not accepted: a `[qc]` table (QC thresholds are
fixed, see above) and a `[plotting.images]` table (stain images are
passed with `--image`, see [Stain images](reports.md#stain-images)) both
stop the run as unknown tables.
