# Segmentation-free analysis

Analyze local gene composition without assigning molecules to cells:

```bash
baysor segfree -s 8 -k 100 -o ncvs.loom molecules.csv
```

Baysor computes one neighborhood composition vector (NCV) per molecule from
its nearest neighbors, then log-transforms it. `-k` / `--k-neighbors` sets the
neighborhood size: larger values emphasize broader spatial patterns. If
omitted, it is `max(min(n_genes / 10, 400), min_molecules_per_cell, 3)`
(integer division): panels above 4,000 genes use k = 400.

`-m` sets the noise-estimation defaults even when `-k` is set. By default
(`-m auto`) it is estimated as `run` estimates it: with a prior (a platform
flag's vendor cells or a `[prior]` in the config) from the prior segments at the
scale `-s` or, without `-s`, at the scale estimated from the prior; without a
prior from the molecule density at the scale `-s` (the cell radius). With an
explicit `-m`, e.g. `-m 30`, no scale is needed. The prior is not used
otherwise. CSV, Parquet and Xenium manifests are
accepted; use `-c config.toml` for column mappings and filters. See
[Input data](inputs.md) and [Configuration](configuration.md).

## Output

`-o` names a [Loom file](https://linnarssonlab.org/loompy/format/index.html)
(default `ncvs.loom`), not a directory:

- `/matrix` — genes × molecules, one log-transformed NCV per column
- `/col_attrs/Name` — molecule names `V1` … `VN`
- `/col_attrs/ncv_color` — local gene-composition color
- `/col_attrs/confidence` — molecule confidence from the noise model

These are overlapping neighborhoods, not segmented cells or a cell count
matrix. `--threads` works as for [run](run.md#threading). See the
[CLI reference](cli.md) or `baysor segfree --help` for all options.
