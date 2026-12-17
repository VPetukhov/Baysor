# Input data

Use a molecule table with one row per detected molecule. `run`, `preview` and
`segfree` accept CSV, Parquet or a Xenium `experiment.xenium` manifest. For
Xenium, CosMx and MERSCOPE output bundles, `--xenium`, `--cosmx` or
`--merscope` set everything up; `--atera` reads a native Atera bundle: see
[Platforms](platforms.md). A `.zip` path is the native Atera transcript
store: pass it with `--atera`; as a positional input it is refused with a
hint to that flag.

```bash
baysor run -m 30 -s 8 -o out molecules.csv
```

Gzip-compressed tables are read directly: `.csv.gz` / `.tsv.gz` (and `.zst`)
are decompressed on the fly, so a Xenium `transcripts.csv.gz` needs no manual
conversion. CSV loading projects the needed columns and streams bounded
batches, applying crop, QV and control-gene filters before retaining rows.
Parquet likewise projects columns and streams row groups. Crops therefore
need memory for retained molecules, not for the entire input table; the
entire compressed CSV must still be read. Parquet is already compressed
internally and is not gzipped.

## Table columns

| Column | Required? | Meaning |
| --- | --- | --- |
| `x`, `y` | yes | Numeric molecule coordinates. |
| `gene` | yes | Gene name. |
| `z` | no | Numeric third coordinate; varying values enable 3D segmentation. |
| `qv` | no | Quality value; filtered only when `--min-qv` is nonnegative. |
| `transcript_id` | no | Numeric transcript ID, preserved in legacy output for Xenium Ranger. A non-numeric `transcript_id` column (MERSCOPE stores the gene's transcript there) is ignored. |
| `cluster` | no | Numeric molecule cluster labels, used as the molecule clusters (cluster penalty and the per-cell `cluster` statistic) when Baysor does not compute its own clustering. A column that holds text is ignored. |
| `confidence` | no | Numeric molecule confidence, read when present; the CLI recalculates the confidence used for segmentation. A column that holds text is ignored. |
| A prior-label column | no | Existing cell assignments, selected with `:column_name`. |

These are the only columns Baysor reads: any other column of the table is
left alone, whatever it contains. `cluster`, `confidence` and `transcript_id`
are read automatically when present, and a column that holds
text in any row is ignored whole (with one log line naming it), exactly as if
it were absent. A value counts as a number only when it parses completely, so
`12ab` makes the column text. The decision covers every input row, including
rows outside the crop and rows dropped by filters.

Coordinates and scale must use the same units. Column names can be changed
with `-x`, `-y`, `-z`, `-g` and `--qv-column`, or in a
[config file](configuration.md). For example:

```bash
baysor run -m 30 -s 8 -x x_location -y y_location -g feature_name \
  -o out transcripts.parquet
```

Input `confidence` and `cluster` columns do not bypass fitting: the CLI
recalculates molecule confidence and computes its own clustering prior.

## Xenium, CosMx, MERSCOPE

`--xenium`, `--cosmx` and `--merscope` take the output bundle, detect its
version and set columns, units, filters and the vendor prior; see
[Platforms](platforms.md). A bare `experiment.xenium` manifest as the
coordinates argument still locates the adjacent transcript table, without
the other settings. The [Xenium workflow](xenium.md) covers priors and the
Xenium Ranger handoff.

Coordinates in other units than micrometres (CosMx pixels) are converted with
the `[molecules] coordinate_scale` config key (micrometres per unit), applied
to x and y on loading. Use `z_coordinate_scale` in the same section for
z-plane spacing; the CosMx and MERSCOPE presets use 0.8 and 1.5 µm,
respectively. Both are config keys only, with no CLI flags. See
[z units and already-converted tables](platforms.md#z-coordinates-in-micrometres).

## Filtering and crops

Input filtering applies before segmentation:

- `--min-qv` drops low-quality molecules when the quality column is present
  (disabled by default).
- `--x-min` / `--x-max`, `--y-min` / `--y-max` and `--z-min` / `--z-max` keep
  a coordinate range.
- `--min-molecules-per-gene` drops genes with too few molecules.
- `--exclude-genes 'Blank*,MALAT1'` drops names or glob patterns (`*`, `?`).

The gene-filter flags are `run`-only; use the corresponding config keys for
`preview` or `segfree`. Crops are useful for choosing parameters, but use the
full dataset for [Xenium Ranger import](xenium.md#xenium-explorer-handoff).

## Validation and error handling

Baysor checks every column it uses (`x`, `y`, `z` when used, `gene`, the
quality column when `--min-qv` is enabled and `confidence`) for missing (null) values, `NaN` / `inf` numbers, unparsable
values and empty gene names. The same checks run for CSV and Parquet, and in
every pass over the input: `--dry-run`, `--crop auto`, the tissue-section
detection and the chunk store of a chunked run read the rows by the same rules
as the loader, so a chunked run drops, reports and limits invalid rows exactly
as a run on the whole dataset does. Row numbers in messages are 1-based data
rows (the CSV header is not counted).

Broken rows are dropped together with a warning that reports the count per
problem and a few example rows. When more than `max(10 rows, 0.1 % of rows)`
are broken, Baysor stops before the expensive segmentation with an error that
lists the problems and exits non-zero. Pass `--ignore-input-errors` (or set
`ignore_input_errors` to `true` under `[molecules]`) to drop the broken rows and
continue with the warning instead. The 0.1 % default keeps isolated dropouts
manageable while stopping structurally broken files, and the floor of 10 means
a handful of bad rows in a small file still counts as "few".

The prior-label column is not checked: a missing (null or empty) label means
"not assigned to any prior cell", so those molecules are kept and counted as
unassigned (the log line `Parsed N prior segments (M unassigned molecules)`). Use
`--unassigned-prior-label` for a non-empty sentinel such as `UNASSIGNED`; the
default is `0`.

A prior that covers less than 1 % of the molecules is treated as a unit or
coordinate mismatch (for example an image mask in pixels with molecule
coordinates in microns, or the reverse). Baysor stops and suggests checking
the units; `--ignore-input-errors` continues with the ineffective prior. The
check also runs when `--scale` is given, so a prior cannot be ignored silently.
If segmentation ends with 0 cells (typically the same mismatch the other way
round), Baysor stops with an error instead of writing an empty or corrupt
output bundle.

These errors are printed on stderr (`Error: …`), written to the log of `run`
and exit with code 1; they are found before the store, so they leave no
scratch and no resume hint. See
[exit codes](resume.md#exit-codes-and-partial-results).

## 2D and 3D

A varying z column enables 3D segmentation; missing or constant z gives a 2D
run. `--force-2d` ignores z. 3D runs write both per-layer polygons and joined
2D polygons pooled across the z-stack; see [Outputs](outputs.md).

For optional TIFF masks, boundary tables and molecule-label priors, see
[Prior segmentation](priors.md).
