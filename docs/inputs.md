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

### Experimental gene maps

`baysor run --gene-map map.tsv` (config key `gene_map`) replaces the gene
labels the segmentation model sees, without touching the molecules or the
outputs. Each row of the map assigns one gene to a metagene label; genes that
share a label are summed into one composition category, and a gene hidden as
`NA` keeps its position, confidence and priors but carries no gene evidence.

The file is a TSV or CSV table with a header and at least the columns `gene`
and `metagene` (any order, extra columns are ignored; `.csv.gz` / `.tsv.gz`
work). `--gene-map` applies **after** `--min-molecules-per-gene` and
`--exclude-genes`, which still delete molecules.

```text
gene	metagene
MS4A1	B_cell
CD79A	B_cell
CD3E	T_cell
MALAT1	NA
```

Rules:

* `metagene` = `NA` (case-insensitive) or empty → the gene is hidden. Use this
  instead of a pooled "other" label: molecules of a hidden gene are not counted
  in the BMM and noise compositions, they do not vote for the cell-type
  compatibility prior, and their noise alternative has no composition factor.
  They still shape density, cell size, the spatial graph and the prior support.
  In neighbourhood composition vectors (NCVs) they are one extra category
  appended to the model labels, so a molecule's neighbourhood composition still
  knows how many of its neighbours carry no model gene.
* Genes of the data that are absent from the map keep their own name as their
  label, and map genes absent from the data are ignored; both counts are
  logged. A gene may appear only once in the map.
* Labels are the sorted distinct metagene names, so the map is order-independent.

Only the model parts use the reduced labels: BMM composition and the noise
composition, molecule clustering (ICA/MRF/Louvain), neighbourhood composition
(NCV) and its colours, the default `gene_composition_neighborhood` (computed
from the number of non-`NA` labels plus the `NA` NCV category) and the
cell-type compatibility prior. `segfree` writes the `NA` row of its loom only
when hidden molecules exist.
Everything reported to you stays in the original gene alphabet: the molecule
table `gene` column, the count matrix (TSV, Loom, 10x HDF5), the `expected`
layer and the reports. A map that hides every gene still finishes, as a
geometry-only segmentation with a warning. The map path and its SHA-256 are
recorded in `run_info.json`.

### Built-in gene filter

Large panels carry many genes that add noise rather than cell-type evidence.
`baysor run` therefore hides some genes from the segmentation model
by default, with the same `NA` semantics as a gene map: hidden genes keep
their molecules, positions and priors, and every output still reports every
gene. Two independent filters can be enabled and combined:

* `--gene-filter-per-cluster N|auto` (config `gene_filter_per_cluster`) is the
  per-cluster marker selection. `N` is the number of top genes per first-pass
  cluster, `0` turns the filter off and `auto` (the default) is `100` when the
  loaded panel (after `--min-molecules-per-gene` / `--exclude-genes`) has at
  least 1 000 genes and off otherwise. Genes with fewer than
  `--gene-filter-min-molecules` (10) molecules are `NA` (the floor). The
  molecules are grouped into 30 first-pass clusters by their neighbourhood
  composition (30 nearest molecules on x/y, Hellinger transform, rank-30 SVD
  and k-means fitted on 40 000 molecules, seed `--gene-filter-seed`). A floor
  survivor is kept when it is among the `N` most enriched genes of some
  cluster (enrichment `p(cluster | gene) / p(cluster)`, at least 5 molecules
  in the cluster). A depth cap then limits the hidden molecules to
  `clip(1 − 50 / m_cell, 10 %, 70 %)` (`--gene-filter-cell-target` 50):
  *m_cell* is the mean number of molecules per prior unit, or density × π ×
  scale² without a prior (or when the prior units hold less than a quarter of
  that, e.g. nuclei). Above the cap, hidden survivors are un-hidden by their
  best rank until it holds; the floor stays hidden.
* `--gene-filter-top-n N` (config `gene_filter_top_n`, default `0` = off)
  keeps the floor, then the `N` genes with the most molecules.

Each enabled filter is computed independently on all genes (the per-cluster
one with its own cap), and a gene is kept only if every enabled filter keeps
it: the hidden genes are the union of the genes hidden by each filter. Floor
genes are hidden whenever any filter is on, so `--gene-filter-per-cluster 0
--gene-filter-top-n 0` segments with every gene, as does any configuration
under a `--gene-map` (logged).

With several [tissue sections](resources.md#tissue-sections) each section has
its own filter: the panel size of `auto`, the floor, the depth and the cap are
computed from that section's genes and molecules (a gene map, in contrast,
applies to every section as written). The filter reads a section chunk by
chunk, so it stays within `--memory-limit`. The kept genes do not depend on how
a section is cut into chunks, as long as the 30 nearest molecules of every
molecule lie within its chunk's halo; molecules far out in sparse tissue can
get other neighbours in a cut section.

When a filter hides genes, `gene_filter.tsv` next to the outputs lists every
gene (of every section, with a leading `section` column when there are several)
with one column per filter (`per_cluster` / `top_n`: `kept`, `hidden` or
`off`, plus `per_cluster_score` / `top_n_score`), the final `status` (`kept` /
`NA`), the `reason` of each enabled filter (`floor`, `top-per-cluster`, `cap`,
`not-top-per-cluster`, `top-n`, `below-top-n`; joined with `; `, duplicates
dropped) and `n_molecules`. The scores are the best per-cluster rank (`Inf`
without a supported cluster) and the molecule rank for `top-n`. The log and
the gene_filter section of `run_info.json` hold the summary: genes and
molecules hidden per filter and in total, the depth estimate and the cap.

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
