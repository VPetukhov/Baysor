# Migrating from Julia

The C++ implementation uses the same Baysor method but ships as a native
binary. CLI syntax and some output formats differ; results are not promised
to be identical to Julia. The old documentation is archived at
[0.7.1 (Julia)](https://kharchenkolab.github.io/Baysor/0.7.1/).

## Installation

Use a [release binary or Docker](installation.md); Julia is not required.
If you need the last Julia implementation instead, pin its revision:

```julia
using Pkg
Pkg.add(PackageSpec(url="https://github.com/kharchenkolab/Baysor.git", rev="v0.7.1"))
Pkg.build("Baysor")
```

Follow the [archived installation guide](https://kharchenkolab.github.io/Baysor/0.7.1/installation/)
for Julia requirements. The default branch is C++, so an unpinned Julia
package install is no longer appropriate.

## CLI changes

The subcommands remain `baysor run`, `baysor preview` and `baysor segfree`.
Start with [Cell segmentation](run.md) for a working command.

- Set a positive `-m` on the CLI or in a config; there is no fallback value.
- For segmentation, supply `-s` / `--scale` or a usable prior. Scale is not
  inferred from `-m` alone.
- Replace dotted Julia-era overrides such as
  `--config.data.exclude-genes='Blank*'` with flat flags such as
  `--exclude-genes 'Blank*'`, or edit the TOML config passed with `-c`.
- Use `--threads` or `OMP_NUM_THREADS`, not `JULIA_NUM_THREADS` (Baysor warns
  when `JULIA_NUM_THREADS` is set and neither of the others is).
- Common Julia-era flags now print a one-line migration hint instead of a bare
  "argument was not expected": `--save-polygons` → `--polygon-format`,
  `--no-ncv-estimation` → `--ncv-method no`, `-i` → `--iters` and `-n` →
  `--n-clusters`. Dotted `--config.*` overrides point at the flat flags.
- `run -o` takes a **directory**; a value ending in `.csv`/`.json`/`.tsv`/
  `.txt`/`.loom`/`.html` gets a warning, since the run writes several files.
- TIFF masks and `:column_name` priors remain supported; MATLAB `.mat` masks
  are not. CSV / Parquet [boundary tables](priors.md) are also accepted.
<!-- check-cli-docs: ignore-start -->
- Compartment options (`--nuclei-genes` / `--cyto-genes` and
  `[segmentation] nuclei_genes` / `cyto_genes`) were removed: compartment
  segmentation was never implemented in C++, so delete them; the flags are
  unknown options and a config with the keys is an unknown-key error.
<!-- check-cli-docs: ignore-end -->

New controls include Parquet output, molecule-clustering alternatives,
quality filtering, coordinate crops and automatic plateau stopping. See the
[CLI reference](cli.md) rather than translating old commands flag by flag.

## Changed iteration default {#iteration-default}

The C++ default is now `--iters auto`: stop at a plateau, then run the final
50-iteration vote window, capped at **500 iterations**. Default outputs change
by design. Validation found similar accuracy/admixture within run-to-run noise,
about 2-3 % more cells on real data (almost all small fragments), and 15-37 %
less whole-run CPU on the release suite and large slides.

To get the previous default segmentation, add **`--iters 500`**, or set
`iters = 500` in `[segmentation]`. A numeric `--iters N` remains a fixed count;
`--iters auto:N` (config `iters = "auto:N"`) sets an automatic cap. See
[Choosing `--iters`](run.md#choosing-iters).

`--tol` has been removed: use `--iters auto` instead. There is no exact
replacement for its old tolerance-dependent stop. Remove the `tol` key from
old configs; it now stops the run with an unknown-key error and a migration
hint. Checkpoint format v6 rejects older checkpoints;
resume those with their original binary or start a fresh run.

## Config files

Most existing configs can be reused, but check the
[C++ key reference](configuration.md#config-key-reference) for behavior:

- `[data]` is an alias for `[molecules]`.
- Unknown sections and keys are an error with a did-you-mean suggestion
  (dashed keys are matched after replacing `-` with `_`). See
  [Unknown sections and keys](configuration.md#unknown-sections-and-keys).
- Prefer `[prior]` for prior settings. The old
  `[segmentation].unassigned_prior_label` and
  `[segmentation].estimate_scale_from_centers` remain accepted.
<!-- check-cli-docs: ignore-start -->
- `ncv_method` now selects the [NCV colours](reports.md#ncv-colours): `fast`
  (default), `full` or `no`. The Julia values `ri`, `dense` and `sparse` were
  NCV methods of the Julia Baysor and are an error; remove the key or use one
  of the new values. `min_pixels_per_cell` and `max_plot_size` were removed:
  delete them; the HTML reports have fixed pixel budgets.
<!-- check-cli-docs: ignore-end -->
- `max_z_slices` (default `10`) controls the layer count for 3D polygons.
- There is no `[qc]` section: the `qc_flags` thresholds are fixed, and a config
  with `[qc]` is rejected as an unknown section. To use other thresholds,
  recompute the flags from the outputs with the recipe in
  [QC flags](output_files.md#qc-flags).

CLI flags still override config values. Output-directory and format choices
are CLI-only, not config keys.

## Outputs

`-o` now names a directory (default `segmentation`), not a Julia-era file
prefix. Other changes:

- `run --plot` writes one tabbed `report.html` (Julia wrote
  `segmentation_diagnostics.html` and `segmentation_borders.html`;
  cpp-0.9.0 wrote `diagnostic_report.html` and `segmentation_plot.html`). See
  [HTML report](reports.md).
- In `segmentation.csv`, noise has cell name `0`, not an empty string.
  `is_noise` is `true` / `false` when transcript IDs are retained, and `1` / `0`
  otherwise.
- The molecule table again has the `prior_segmentation` column, as in Julia:
  the prior label each molecule was loaded with (`0` = no prior label). It is
  written just before `is_noise` in every output style whenever the run had a
  prior.
- Loom count matrices use genes × cells orientation.
- `--output-style parquet` writes Parquet / GeoParquet tables and a 10x-style
  HDF5 matrix. Use legacy output for [Xenium Ranger](xenium.md).

See [Outputs](outputs.md) for the file list and
[Output file formats](output_files.md) for exact schemas.
