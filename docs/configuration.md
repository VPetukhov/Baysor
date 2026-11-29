# Configuration

Save input and segmentation settings in a TOML file and pass it with `-c`.
Explicit CLI flags override the file:

```bash
baysor run -c config.toml -o out --threads 8 molecules.csv
```

A minimal `config.toml` for a table with `x`, `y` and `gene` columns is:

```toml
[molecules]
min_molecules_per_cell = 30

[segmentation]
scale = 8.0
```

These values are examples; choose `min_molecules_per_cell` and scale for your
[dataset](run.md#choose-m-and-scale). Output choices such as `--output-style`
and `--plot` are CLI flags, not config keys. Use the space-separated form
`-c config.toml` or `--config config.toml`.

## Protocol presets

For Xenium, CosMx and MERSCOPE bundles use the built-in presets instead:
`--xenium`, `--cosmx` or `--merscope` (see [Platforms](platforms.md)). A
config given with `-c` is applied on top of them.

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
for a template listing every key with its default.

## Config key reference

Missing keys keep their defaults. Use `key = value` lines in the sections
below; quote strings and use `true` / `false` for booleans. `#` starts a
comment. Invalid numeric or boolean values cause an error. Unknown sections
and keys are reported with a warning and a did-you-mean suggestion (dashed
Julia-era keys such as `min-molecules-per-cell` are matched against
`min_molecules_per_cell`); pass `--strict-config` to turn the warning into an
error. See [Unknown sections and keys](#unknown-sections-and-keys).

Derived defaults use integer division and `m = max(min_molecules_per_cell, 3)`.

### Top-level keys

Place these before any `[section]`.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `threads` | int | `0` | Worker threads; auto uses `OMP_NUM_THREADS`, then physical CPU cores. |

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
| `min_molecules_per_cell` | int | `0` | Minimum molecules expected in a real cell; must be set to a positive value. |
| `confidence_nn_id` | int | `0` | Neighbors for noise-confidence estimation; `0` = `max(m / 2 + 1, 5)`. |
| `min_qv` | float | `-1` | Drop molecules below this quality value; negative disables. |
| `x_min`, `x_max` | float | −∞, +∞ | Crop in x. |
| `y_min`, `y_max` | float | −∞, +∞ | Crop in y. |
| `z_min`, `z_max` | float | −∞, +∞ | Crop in z. |
| `min_molecules_per_segment` | int | `0` | Prior segment threshold; `0` = `max(m / 4, 2)`. Prefer this key in `[prior]`. |
| `coordinate_scale` | float | `1` | Micrometres per x/y unit of the input, applied on loading (e.g. the CosMx pixel size); `--coordinate-scale`. Coordinate bounds and the scale are in micrometres. Written to the params dump only when not `1`. |
| `z_coordinate_scale` | float | `1` | Multiplier for z only, before bounds/crop; `--z-coordinate-scale`. Presets use CosMx 0.8 µm and MERSCOPE 1.5 µm per plane. Set `1` for already-micron z. Written only when not `1`. |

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
| `prior_segmentation_confidence` | float | `0.2` | Prior confidence in `[0, 1]`; see [Prior segmentation](priors.md). |
| `iters` | int or string | `"auto"` | Stop at the plateau, capped at 500 iterations; `"auto:N"` sets cap *N*. An integer *N* runs exactly *N* iterations (`iters = 500` reproduces the previous default segmentation). Omitted keys keep `"auto"`; CLI values override this key. See [Choosing `--iters`](run.md#choosing-iters). The final vote uses the last 50 iterations, or all iterations for shorter runs. |
| `n_cells_init` | int | `0` | Auto = `2 * floor(n_molecules / m)`, reduced when a prior is available. |
| `expected_counts` | bool | `true` | Also write the [expected-count matrix](outputs.md#expected-counts); `false` is the same as `--no-expected-counts`. Written to the params dump only when `false`; part of the `--resume` parameter check. |
| `global_params` | string | empty | Use the [global parameters](output_files.md#global-parameter-files) in this JSON file instead of estimating scale, `n_cells_init`, the noise model, the graph thresholds and the MRF profile trajectory. Same as `--global-params`. Written to the params dump only when set. |
| `save_global_params` | string | empty | Write the estimated (or injected) global parameters to this JSON file and its `.profiles.bin` companion. Same as `--save-global-params`. Written to the params dump only when set. |
| `nuclei_genes`, `cyto_genes` | string | empty | Not implemented in C++; setting either makes `run` fail. |
| `estimate_scale_from_centers` | bool | `true` | Compatibility alias for `[prior].estimate_scale_from_prior`. |
| `unassigned_prior_label` | string | `0` | Compatibility alias for `[prior].unassigned_label`. |

## `[prior]`

These keys describe the [prior input](priors.md). The second CLI positional
argument overrides its type and source. Without a `type` key the section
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
| `gene_composition_neighborhood` | int | `0` | Spatial neighbors for NCVs; auto = `max(min(n_genes / 10, 400), m, 3)`, so panels above 4,000 genes use k = 400. |
| `gene_composition_neigborhood` | int | — | Julia-era misspelling, still accepted; the correctly spelled key takes precedence. |
| `min_pixels_per_cell` | int | `15` | Accepted for compatibility; unused by the C++ pipeline. |
| `max_plot_size` | int | `3000` | Accepted for compatibility; unused since the reports have fixed [pixel budgets](reports.md#size-bound-and-cost). |
| `max_z_slices` | int | `10` | Maximum z-layers for 3D polygons; larger stacks are binned. Must be ≥ 1. |
| `ncv_method` | string | `ri` | Compatibility values `ri`, `dense`, `sparse`; the C++ pipeline uses random indexing regardless. |
| `image_pixel_size` | float | `0` | Pixel size of the [stain images](reports.md#stain-images), µm; required with images. |
| `image_origin_x`, `image_origin_y` | float | `0` | Molecule coordinates of the stain-image corner (pixel 0,0). |

## `[plotting.images]`

Stain images for the HTML reports, one `name = "path"` line per image (shown
in name order); see [Stain images](reports.md#stain-images). `--image` on the
command line replaces this list.

## `[qc]`

Thresholds for the per-cell `qc_flags` column (see
[QC flags](output_files.md#qc-flags)). The flags never change segmentation.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `prior_dominant_frac` | float | `0.5` | `fragment_prior`: minimum share of the cell's molecules from its dominant prior label. |
| `prior_split_share` | float | `0.5` | `fragment_prior`: fires when the cell holds less than this share of that label's molecules. |
| `unstable_confidence` | float | `0.7` | `fragment_unstable`: fires when `avg_assignment_confidence` is below this. |
| `prior_merge_frac` | float | `0.2` | `merged_prior`: a prior label counts at this per-cell share; two or more labels fire the flag. |
| `admixed_cluster_frac` | float | `0.3` | `admixed`: minimum share of the cell's molecules in its second most frequent molecule cluster. |
| `admixed_min_molecules` | int | `10` | `admixed`: minimum number of molecules in that second cluster. |
| `separator` | string | `";"` | Separator joining flag names in `qc_flags`. |

These keys are only written to the params dump when at least one differs from
its default, so runs that leave `[qc]` untouched keep byte-identical dumps. They
are not part of the [`--resume`](checkpoints.md#resume) parameter check: a
resumed run may change them.

A run records config values and its invocation in
[`segmentation_params.dump.toml`](output_files.md#segmentation_paramsdumptoml)
(or `run_params.toml` for Parquet output). Keep your original config as well:
the dump does not serialize every setting.

## `[components]`

[Detection of disconnected tissue pieces](resources.md#tissue-pieces) before
loading. It never changes the segmentation.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `detect` | bool | `true` | Find the pieces, log the table, write `components.png` and `components.json`, and with two or more pieces [segment them one at a time](resources.md#split-runs); `--no-components` sets `false` (one run). |
| `gap` | float | `150` | Pieces whose tissue comes closer than this (coordinate units) are one component; `--component-gap`. |
| `mask` | bool | `true` | Remove the sparse molecules of an ambient-RNA cloud from the tissue map before the pieces are linked, and ignore pieces without dense tissue (see [tissue pieces](resources.md#tissue-pieces)); `--no-component-mask` sets `false`. |

Like `[qc]`, the section is written to the params dump only when a key differs
from its default.

## `[chunks]`

[Chunks of a tissue piece](resources.md#chunks) that is larger than the chunk
cap. A run above the cap plans the chunks, writes the store, fits the
parameters the chunks share and segments every chunk; stitching the chunks and
writing the merged outputs are the next steps of the chunked path.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enabled` | bool | `true` | Plan chunks and write the store; `--no-chunks` sets `false`. |
| `memory_limit` | string | `"6G"` | Memory limit of one chunk; a plain number is GiB, `B`/`K`/`M`/`G`/`T` suffixes are accepted; `--memory-limit`. |
| `molecules` | int | `0` | Molecules in a chunk core (T), the hard core cap; `0` derives it from `memory_limit`, an explicit value overrides it (`--chunk-size`) without lifting the cap on core + halo. |
| `target` | float | `0.9` | Target core as a fraction of the derived core cap; the seams may move mass up to the cap; `1` gives the minimal chunk count (`--chunk-target`). |
| `exact_balance` | bool | `false` | Plan the minimal count with the exact balance of C3b instead of the soft target; `--chunk-exact-balance`. |
| `scratch` | string | `<output>/chunks` | Scratch directory of the store; `--chunk-scratch`. |
| `keep_scratch` | bool | `false` | Keep the store when it is no longer needed; `--keep-scratch`. |
| `halo` | float | `-1` | Halo size; negative means `6 x scale`; `--chunk-halo`. |
| `planner` | string | `"seam"` | Cut geometry: `seam` (the default) or `shape` (straight shape-planned cuts); `--chunk-planner`. |
| `shared_parameters` | bool | `true` | Chunks of one piece share their fitted parameters; `--chunks-independent-parameters` sets `false`. |
| `run_monolith` | bool | `false` | Developer option: write the store and segment the whole dataset anyway; `--chunks-run-monolith`. |
| `force_single` | bool | `false` | Developer option: plan one chunk per piece whatever `molecules` says, so the chunk machinery runs on a single block; `--chunks-force`. |

Like `[components]`, the section is written to the params dump only when a key
differs from its default.

## Unknown sections and keys

A config that names a section or key Baysor does not know is reported on
`stderr` and in the log with a did-you-mean suggestion, so a migrated or
misspelled key cannot be dropped silently:

```text
Unknown config key 'min-molecules-per-cell' in [data]; did you mean 'min_molecules_per_cell'?
```

Dashed Julia-era keys are matched after replacing `-` with `_`, and an unknown
section is matched against the known sections (`[data]`, `[molecules]`,
`[segmentation]`, `[prior]`, `[plotting]`, `[plotting.images]`, `[qc]`,
`[components]`). Pass
`--strict-config` to make an unknown section or key an error instead. The
`[plotting.images]` keys are free-form image names and are never checked.
