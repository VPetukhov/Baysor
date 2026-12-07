# Output file formats

Reference for the files written by `baysor run`. For choosing a bundle, see
[Outputs](outputs.md).

## Conventions

- `N` — retained molecules after filtering and cropping
- `C` — final cells; `G` — retained genes
- Cell names are `cell_<1-based-id>`; noise / unassigned molecules have cell
  name `0`.
- Bracketed columns below are conditional: z for 3D, cluster fields when
  clustering runs, NCV colors unless skipped, and confidence / history fields
  when available.

## Legacy bundle

### `segmentation.csv`

One row per retained molecule (`N` rows). Column order:

```text
[transcript_id,] cell, gene, x, y [,z] [,confidence] [,cluster] [,ncv_color] [,assignment_confidence] [,prior_segmentation], is_noise
```

| Column | Meaning |
| --- | --- |
| `transcript_id` | Numeric source transcript ID, present when retained from the input. |
| `cell` | Assigned cell name, or `0` for noise. |
| `gene` | Gene name. |
| `x`, `y`, `z` | Molecule coordinates. |
| `confidence` | Molecule confidence from the noise model. |
| `cluster` | Integer molecule-cluster label. |
| `ncv_color` | NCV color as hex RGB, e.g. `#4F9BD5`, from [`--ncv-method`](reports.md#ncv-colours) `fast` (default) or `full`; absent with `--ncv-method no`. |
| `assignment_confidence` | Assignment stability estimated from recent iteration history. |
| `prior_segmentation` | Integer prior label the molecule was loaded with, as used by the segmentation; `0` means no prior label. Present whenever the run had a prior (`:column`, image or mask, or a platform preset's vendor cells). The value is the label from the input, not the BMM state. |
| `is_noise` | Always last; `true` / `false` when source transcript IDs are retained, `1` / `0` otherwise. |

### `segmentation_cell_stats.csv`

One row per final cell (`C` rows). Column order:

```text
cell, x, y [,z] [,cluster], n_transcripts, density, elongation, area, avg_confidence [,avg_assignment_confidence] [,max_cluster_frac] [,lifespan], qc_flags
```

| Column | Meaning |
| --- | --- |
| `cell` | Cell name. |
| `x`, `y`, `z` | Centroid of assigned molecules. |
| `cluster` | Cell-level cluster label. |
| `n_transcripts` | Number of assigned molecules. |
| `density` | Molecule count / area when area is available. |
| `elongation` | Ratio of the two x/y covariance eigenvalues. |
| `area` | 2D convex-hull area of the cell's molecules. |
| `avg_confidence` | Mean molecule confidence. |
| `avg_assignment_confidence` | Mean assignment stability. |
| `max_cluster_frac` | Fraction of molecules in the most frequent molecule cluster. |
| `lifespan` | Consecutive stored iterations in which the component exists; limited by the retained vote window (50 iterations, or fewer for shorter runs). |
| `qc_flags` | Semicolon-separated QC flag names (see below); empty when no flag fired. |

`cell` and `qc_flags` are strings; every other column is numeric (labels and
counts are stored as floating-point values).

#### QC flags

`qc_flags` names the kind of segmentation error a cell probably has. Flags
never change the segmentation, and an empty value only means that no rule
fired, not that the cell is correct. Flag names are joined with `;` and always
appear in the order below.

Cell size is deliberately not a flag: most fragments are small, and
`n_transcripts` (or `area`) already lets you drop small cells at a threshold
of your choice. The flags below use other evidence: prior overlap, assignment
stability and molecule clusters.

**Fragment-type flags** (over-segmentation: the cell is a piece of a larger
cell). Dropping them removes incomplete cells; the counts of the remaining
cells do not change.

| Flag | Fires when | Needs |
| --- | --- | --- |
| `fragment_prior` | One prior label supplies at least `0.5` of the cell, but the cell holds less than `0.5` of that label's molecules: the prior cell was split and this is the smaller piece. | a prior segmentation |
| `fragment_unstable` | `avg_assignment_confidence < 0.7`: the cell's molecules kept switching between cells in the last iterations. | stored assignment history |

**Merge / contamination-type flags** (the cell holds molecules of more than
one cell). Removing these cells makes the count matrix purer.

| Flag | Fires when | Needs |
| --- | --- | --- |
| `merged_prior` | Two or more prior labels each supply at least `0.2` of the cell: two prior cells were joined. | a prior segmentation |
| `admixed` | The second most frequent molecule cluster supplies at least `0.3` of the cell's molecules and at least `10` molecules: the cell's expression mixes two cell types (a heterotypic merge or contamination from a neighbour). | molecule clustering |

A flag whose input is missing never fires (for example, no prior means no
`fragment_prior` / `merged_prior`). The thresholds are fixed: there is no
`[qc]` config section (a config that still has one is rejected; see
[Migrating from Julia](migrating.md#outputs)). The run log prints the number of
cells for each flag.

The "total of a prior label" in `fragment_prior` is that label's molecule
count over the whole molecule table, noise molecules included, not just the
molecules assigned to cells.

What to expect, from a validation on benchmark simulations with ground truth
and on five Xenium crops:

- On the Xenium crops 6–12 % of cells carry any flag.
- On simulations 75–100 % of `fragment_prior` / `fragment_unstable` cells are
  fragments, and about 80–100 % of `merged_prior` cells are true merges.
- On the real crops `merged_prior` cells overlap more vendor cells
  (vendor impurity +0.2–0.35 above other cells) and `admixed` cells carry
  5–25× more neighbour-type marker molecules than unflagged cells. Fragment
  flags mark cells that are pure but incomplete.
- Flags are not evenly spread over cell types: cell types that sit next to
  many other types collect more `admixed` cells. Removing flagged cells shifts
  the overall cell-type composition by at most a few percent, but a rare type
  with small cells can lose a third of its cells; check per-type flag rates
  before filtering.

For filtering, `flags = df["qc_flags"].fillna("")` (empty CSV fields read as
NaN); `df[~flags.str.contains("merged_prior|admixed")]` drops merge-type cells
and `df[flags == ""]` keeps only cells without any flag. In R use
`grepl("merged_prior|admixed", df$qc_flags)`.

To use a different threshold, recompute the flags from the outputs; the
molecule table and the cell statistics have everything the rules use. This
pandas recipe reproduces `qc_flags` exactly with the default thresholds:

```python
import pandas as pd

mols = pd.read_csv("segmentation/segmentation.csv", dtype={"cell": str})
cells = pd.read_csv("segmentation/segmentation_cell_stats.csv",
                    dtype={"cell": str}).set_index("cell")

m = mols[mols["cell"] != "0"]            # the flags use assigned molecules
n = m.groupby("cell").size()             # n_transcripts

# Prior labels: per-cell counts and each label's total over the whole table
# (noise included).
p = m[m["prior_segmentation"] > 0]
pc = (p.groupby(["cell", "prior_segmentation"]).size().rename("count")
       .reset_index().sort_values(["cell", "prior_segmentation"]))
totals = mols["prior_segmentation"].value_counts()
share = pc["count"] / pc["cell"].map(n)

# The dominant label (the smallest label on a tie, as the run breaks them).
dominant = pc.loc[pc.groupby("cell")["count"].idxmax()].set_index("cell")
fragment_prior = ((dominant["count"] / n.reindex(dominant.index) >= 0.5) &
                  (dominant["count"] /
                   dominant["prior_segmentation"].map(totals) < 0.5))
merged_prior = share.ge(0.2).groupby(pc["cell"]).sum() >= 2

# The second most frequent molecule cluster of each cell (0 when the cell
# has a single cluster).
cc = m.groupby(["cell", "cluster"]).size().rename("count").reset_index()
cc["rank"] = cc.groupby("cell")["count"].rank(method="first", ascending=False)
second = cc[cc["rank"] == 2].set_index("cell")["count"].reindex(n.index, fill_value=0)
admixed = (second >= 10) & (second / n >= 0.3)

qc_flags = pd.DataFrame({
    "fragment_prior": fragment_prior.reindex(cells.index, fill_value=False),
    "fragment_unstable": (cells["avg_assignment_confidence"] < 0.7),
    "merged_prior": merged_prior.reindex(cells.index, fill_value=False),
    "admixed": admixed.reindex(cells.index, fill_value=False),
}).astype(bool)
qc_flags = qc_flags.apply(lambda row: ";".join(qc_flags.columns[row.values]), axis=1)
```

Change the numbers in the thresholds to your own. Without a prior there is no
`prior_segmentation` column (and no `fragment_prior` / `merged_prior`); without
molecule clustering (`--cluster-method none`) there is no `cluster` column
(and no `admixed`). `avg_assignment_confidence` is missing when the run stores
no assignment history.

### `segmentation_polygons_2d.json`

One joined polygon per assigned cell. For 3D data, molecules are pooled
across z. A failed boundary estimate gets a fallback rectangle so that the
cell set matches `segmentation.csv`.

`--polygon-format` controls the GeoJSON schema:

| Value | Schema |
| --- | --- |
| `FeatureCollection` (default) | One feature per cell, with `id` and `properties.cell` set to the cell name; `geometry.type` is `Polygon`. |
| `GeometryCollection` | One polygon geometry per cell with a string `cell` field. |
| `GeometryCollectionLegacy` | Same collection, but `cell` is an integer (`cell_17` → `17`) for Xenium Ranger 3.x. |
| `none` | No polygon files written. |

Coordinates use data units and one closed outer ring. Format names are
case-insensitive; unknown names are rejected.

### `segmentation_polygons_3d.json`

Written for 3D runs only: a JSON object keyed by layer (e.g. `z_003`), with a
2D polygon collection per layer using the schema above.
[`[plotting] max_z_slices`](configuration.md#plotting) (default `10`) limits
the layer count; stacks with more distinct z values are binned first.

### `segmentation_counts.loom`

Counts in Loom 3.0.0 format:

| HDF5 path | Type and shape | Contents |
| --- | --- | --- |
| `/matrix` | float32, `(G, C)` | Gene × cell counts. |
| `/attrs/LOOM_SPEC_VERSION` | UTF-8 string array, length 1 | `3.0.0`. |
| `/row_attrs/Name` | UTF-8 string array, length `G` | Gene names. |
| `/col_attrs/Name` | UTF-8 string array, length `C` | Cell names. |
| `/col_attrs/CellID` | float64 array, length `C` | IDs `1` … `C`. |
| `/col_attrs/qc_flags` | UTF-8 string array, length `C` | Per-cell QC flags, same values as `segmentation_cell_stats.csv`; empty for clean cells. |
| `/layers/expected` | float32, `(G, C)` | [Expected counts](outputs.md#expected-counts) (fractional); absent with `--no-expected-counts`. |

### `segmentation_counts.tsv`

Dense tab-separated counts: the first column is `gene`, followed by one
column per cell name, with one row per gene. Shape: `G × (1 + C)`.

### `segmentation_counts_expected.tsv`

[Expected counts](outputs.md#expected-counts) in the layout of
`segmentation_counts.tsv` (fractional values); written with
`--count-matrix-format tsv` unless expected counts are turned off.

### `segmentation_params.dump.toml`

Config values used by the pipeline, with the CLI invocation in a comment on
the first line. Keep the original config and command for reproducibility:
not every setting is serialized. The Baysor version and git commit are in
`run_info.json` rather than here, so default dumps stay byte-identical.

### `run_info.json`

Small provenance record of the run, written at the start (so a failed run
keeps it) and named the same in both output styles:

```json
{
  "baysor_version": "0.9.0",
  "git_commit": "3bda17f",
  "command": "baysor run -m 30 -s 8 molecules.csv",
  "threads": 4,
  "input": { "path": "molecules.csv", "size_bytes": 1234567 },
  "prior": { "path": "mask.tiff", "size_bytes": 89012 }
}
```

`prior` is present only for image and boundary priors. This is the file to
quote when reporting a problem; it records which Baysor produced the run.

### `segmentation_log.log`

Text log with stage start/end summaries, the final cell counts and
convergence, and save messages. When the console is a terminal, algorithm
iterations are shown as an in-place progress bar on **stderr** instead of log
lines, so the log stays short. Set `BAYSOR_LOG_LEVEL=debug` to also write one
`Iter k/N: …` line per iteration (to the console and the log); set
`BAYSOR_NO_PROGRESS=1` to disable the bar.

### `dataset_report.html`

Self-contained, offline HTML [dataset report](reports.md#dataset-report),
written only with `--plot`.

### `segmentation_report.html`

Self-contained, offline HTML [segmentation QC report](reports.md#segmentation-qc-report),
written only with `--plot`.

## Parquet bundle

### `molecules.parquet`

`N` rows, with the same column order as `segmentation.csv` except that
`transcript_id` is not written:

| Columns | Type |
| --- | --- |
| `cell`, `gene`, `ncv_color` | UTF-8 string |
| `x`, `y`, `z`, `confidence`, `assignment_confidence` | float64 |
| `cluster`, `prior_segmentation` | int32 |
| `is_noise` | boolean |

The same conditional-column rules apply. Use legacy output for Xenium
Ranger compatibility.

### `cells.parquet`

`C` rows, with the same columns and order as `segmentation_cell_stats.csv`:
`cell` and `qc_flags` are UTF-8 string; all statistics are float64.

### `cell_boundaries.parquet`

One row per joined 2D cell polygon (pooled across z for 3D data):

| Column | Type | Contents |
| --- | --- | --- |
| `cell` | UTF-8 string | Cell name. |
| `n_vertices` | int32 | Vertices, excluding the repeated closing vertex. |
| `geometry` | binary | WKB polygon. |

GeoParquet metadata sets the primary geometry column to `geometry`, encoding
`WKB`, geometry type `Polygon`, and no CRS.

### `cell_boundaries_3d.parquet`

3D runs only: one row per `(cell, layer)` polygon. Column order is `cell`,
`layer`, `n_vertices`, `geometry`; `layer` is UTF-8 string. Other types and
GeoParquet metadata match `cell_boundaries.parquet`.

### `feature_matrix.h5`

10x-style sparse CSC matrix, genes × cells (`nnz` = nonzero entries):

| HDF5 path | Type and shape | Contents |
| --- | --- | --- |
| `/matrix/barcodes` | UTF-8 strings, length `C` | Cell names. |
| `/matrix/data` | int32, length `nnz` | Counts. |
| `/matrix/indices` | int32, length `nnz` | Gene-row indices. |
| `/matrix/indptr` | int64, length `C + 1` | Column pointers. |
| `/matrix/shape` | int64, length `2` | `[G, C]`. |
| `/matrix/features/id`, `/matrix/features/name` | UTF-8 strings, length `G` | Gene names in both arrays. |
| `/matrix/features/feature_type` | UTF-8 strings, length `G` | `Gene Expression`. |
| `/matrix/features/genome` | UTF-8 strings, length `G` | Empty strings. |

### `feature_matrix_expected.h5`

[Expected counts](outputs.md#expected-counts) in the layout of
`feature_matrix.h5`, except that `/matrix/data` is float32. Absent with
`--no-expected-counts`.

### `run_params.toml`

Same config dump and limitations as `segmentation_params.dump.toml`.

### `run_info.json`

Same provenance record as in legacy output (see
[`run_info.json`](#run_infojson)).

### `run.log`

Text log for Parquet output.

### `dataset_report.html` / `segmentation_report.html`

Same reports as in legacy output; written only with `--plot`.
