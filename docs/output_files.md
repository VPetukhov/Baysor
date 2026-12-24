# Output file formats

Reference for the files written by `baysor run`. For choosing a bundle, see
[Outputs](outputs.md).

## Conventions

- `N` — retained molecules after filtering and cropping
- `C` — final cells; `G` — retained genes
- Cell names are `cell-<1-based-id>`; noise / unassigned molecules have an
  empty cell name.
- Bracketed columns below are conditional: z for 3D, cluster fields when
  clustering runs, NCV colors unless skipped, and confidence / history fields
  when available.

## Legacy bundle

### `segmentation.csv`

One row per retained molecule (`N` rows). Column order:

```text
[transcript_id,] cell, gene, x, y [,z] [,confidence] [,cluster] [,ncv_color] [,assignment_confidence] [,prior_segmentation] [,section], is_noise
```

| Column | Meaning |
| --- | --- |
| `transcript_id` | Numeric source transcript ID, present when retained from the input. |
| `cell` | Assigned cell name, or empty for noise (pandas reads it as `NaN`). |
| `gene` | Gene name. |
| `x`, `y`, `z` | Molecule coordinates. |
| `confidence` | Molecule confidence from the noise model. |
| `cluster` | Integer molecule-cluster label. |
| `ncv_color` | NCV color as hex RGB, e.g. `#4F9BD5`, from [`--ncv-method`](reports.md#ncv-colours) `fast` (default) or `full`; absent with `--ncv-method no`. |
| `assignment_confidence` | Assignment stability estimated from recent iteration history. |
| `prior_segmentation` | Integer prior label the molecule was loaded with, as used by the segmentation; `0` means no prior label (including labels removed by `min_molecules_per_segment`). Present whenever the run had a prior (`:column`, image or mask, or a platform preset's vendor cells). Text labels (`:column`, vendor cell ids, Atera cell ids) are numbered `1..N` in the order of their names over the whole dataset, so a label that occurs in several tissue sections has one number in every section; image masks and boundary tables keep the label values of their file. The value is the label from the input (renumbered text labels), not the BMM state. |
| `section` | Only in a run with several tissue sections (a [multi-section run](#split-runs)): the id of the molecule's tissue section. |
| `is_noise` | Always last; `true` / `false`. |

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

`C` counts every final cell, including the fragments with fewer than
`min_molecules_per_cell` (`-m`) molecules. The same `C` cells are in the count
matrix, the Loom file, the TSV matrices, `cells.parquet` and
the molecule table (`cell`). The HTML reports distinguish the two numbers: the
QC maps, distributions and warnings use only the cells with at least
`-m` molecules, and the report's Summary gives both counts — for example
"17,648 cells with ≥ 50 molecules" and "33,439 rows in
`segmentation_cell_stats.csv` … including 15,791 smaller fragments". Filter the
table by `n_transcripts` to get the cell set of the report, or keep the
fragments, which can be real small cells or pieces of cells that the
segmentation split off.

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

m = mols[mols["cell"].notna()]           # the flags use assigned molecules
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
across z. The cell set matches `segmentation.csv`.

#### How the polygons are drawn

The polygons of a slice are one partition of the plane (`[plotting]
polygon_style`, see [Configuration](configuration.md#plotting)); the default
is `"compact"`:

- **They never overlap.** Each boundary between two cells runs halfway
  between their molecules and is shared by both polygons, so the polygons of
  two cells only touch. This holds for 2D data, every layer of
  `segmentation_polygons_3d.json` and the joined 3D polygons. The one
  exception is a cell whose molecules all sit at positions occupied by
  another cell's molecules: it keeps a small rectangle around its molecules.
- **They stay close to the molecules.** Facing empty space or noise, a
  polygon ends a short distance beyond the cell's outer molecules, and a cell
  does not bridge gaps much wider than its typical molecule spacing.
- **They are smooth.** Boundaries are smoothed and rounded at their corners;
  three cells meet at Y-shaped junctions. Expect a few tens of vertices per
  cell.
- **One ring per cell.** A cell split into separate pieces keeps the piece
  with most molecules; holes are filled. If a hole holds another cell, a
  narrow corridor opens it first, so the filled polygon cannot cover the
  other cell.

The two styles differ in how tightly a cell follows its molecules:

- **`compact` (the default)** holds each cell within its convex hull grown by
  half a molecule spacing: cells do not fill the gaps between them or reach
  into surrounding noise, and noise molecules inside that envelope do not
  dent them. Their outlines resemble the per-cell hulls of Baysor 0.9 and
  earlier, without the overlaps. To keep boundaries from zigzagging around
  single molecules, `compact` treats a molecule that sits among another
  cell's molecules as that cell's for drawing only; about 0.5-3 % of the
  assigned molecules end up just outside their own polygon.
- **`strict`** keeps every molecule on its own cell's side of each boundary
  (outside its polygon only when its cell is split into sections), with more
  wiggly boundaries; it does not filter the vertex labels, so no molecule is
  moved to a neighbour's side for drawing.

The per-cell hulls of Baysor 0.9 and earlier, which could overlap, are gone:
a config that sets `polygon_style = "legacy"` or `"smooth"` is refused with
the two styles that exist.

`--polygon-format` controls the GeoJSON schema:

| Value | Schema |
| --- | --- |
| `FeatureCollection` (default) | One feature per cell, with `id` and `properties.cell` set to the cell name; `geometry.type` is `Polygon`. |
| `GeometryCollection` | One polygon geometry per cell with a string `cell` field. |
| `GeometryCollectionLegacy` | Same collection, but `cell` is an integer (`cell-17` → `17`); for Xenium Ranger 3.1 and earlier (see [Xenium](xenium.md#xenium-explorer-handoff)). |
| `none` | No polygon files written. |

Coordinates use data units and one closed outer ring. Polygons are written in
cell order, each ring starting at its lexicographically smallest vertex and
following a fixed direction, so the files depend only on the molecule
positions and cell labels (also across `--resume`). Format names are
case-insensitive; unknown names are rejected.

### `segmentation_polygons_3d.json`

Written for 3D runs only: a JSON object keyed by layer, with a
2D polygon collection per layer using the schema above. The key is the z value
as written (`"1.5"`) or, when the stack has more distinct z values than
[`[plotting] max_z_slices`](configuration.md#plotting) (default `10`), the
closed bin the layer covers (`"[32.468765,33.02478]"`).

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
not every setting is serialized. With `-m auto` the dump records the estimated
`min_molecules_per_cell` (so the dump reproduces the run) with the estimate
and its warnings as comment lines above it. The Baysor version and git commit are in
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

`prior` is present only for image and boundary priors. Every run also records
`"peak_rss_bytes"` (the true process peak, report and merges included) and a
`chunks` block (the chunk plan and the store's measured rows; see
[`chunks`](#run-info-chunks), a one-chunk single section included). A run with
`-m auto` adds `min_molecules_per_cell`: the estimated `value`, `mode`
(`auto`), `method` (`prior` or `density`), `N`, `scale`, `N_density`,
`density_exact`, with a prior `prior_segments`, `N_prior` and
`prior_segment_radius`, with the scale from the prior `scale_segment_cutoff` (the segment cutoff of
the scale estimate, a pair when the sections differ),
and the `warnings` (see
[Choose `-m` and scale](run.md#choose-m-and-scale)). This is the
file to quote when reporting a problem; it records which Baysor produced the
run.

### `segmentation_log.log`

Text log with stage start/end summaries, the final cell counts and
convergence, and save messages. When the console is a terminal, algorithm
iterations are shown as an in-place progress bar on **stderr** instead of log
lines, so the log stays short. Set `BAYSOR_LOG_LEVEL=debug` to also write one
`Iter k/N: …` line per iteration (to the console and the log); set
`BAYSOR_NO_PROGRESS=1` to disable the bar.

### `sections.json`

The [disconnected tissue sections](resources.md#tissue-sections) found before
loading; written by every run unless `--no-independent-sections` is given, in both output
styles:

```json
{
 "format": "baysor-sections",
 "version": 1,
 "units": "input coordinate units after [molecules] coordinate_scale (micrometres on every documented platform)",
 "n_molecules": 1179804,
 "n_sections": 2,
 "parameters": {"gap": 150.0, "base_bin": 16.0, "max_bins": 4194304, "tissue_fraction": 0.025,
                "tissue_min_count": 4, "dense_factor": 4.0, "min_section_molecule_fraction": 0.01,
                "min_section_molecules": 50000, "min_section_area": 200000.0, "min_section_area_fraction": 0.1},
 "reference_count": 902.0,
 "tissue_threshold": 22.55,
 "dense_threshold": 90.2,
 "debris_regions": 1,
 "debris_molecules": 1955,
 "background_molecules": 3897,
 "predicted_peak_bytes_whole": 919965364.0,
 "sections": [
  {"id": 1, "molecules": 638600, "fraction": 0.541, "tissue_molecules": 637266,
   "tissue_area": 118784.0, "tissue_bbox": [0.0, 0.0, 352.0, 352.0],
   "molecule_bbox": [0.0, 0.0, 592.0, 912.0], "dense_regions": 1, "label_position": [184.0, 168.0], "nearest": 2,
   "nearest_distance": 496.0, "predicted_peak_bytes": 590778031.0},
  {"id": 2, "...": "..."}
 ],
 "mask": {"applied": true, "local_count_cut": 13, "rho_cut": 0.361, "signal_mean_um": 4.20,
          "factor": 4.0, "bin": 2.0, "window": 3, "dropped_fraction": 0.018,
          "demoted_regions": 0, "demoted_molecules": 0},
 "close_pairs": [],
 "map": {"base_bin":16.0,"level":0,"bin":16.0,"origin":[0,0],"shape":[112,57],"n_sections":2,"labels_rle":[1,37,2,75,1,37,"..."]}
}
```

Sections are numbered 1, 2, ... by decreasing number of molecules (ties:
the section whose tissue starts first in row-major order). Coordinates,
distances and areas are in the input's coordinate units (after
`[molecules] coordinate_scale`). Bounding boxes are `[x_min, y_min, x_max, y_max]` at
bin resolution; `tissue_bbox` covers the section's tissue bins,
`molecule_bbox` every bin with molecules assigned to it. `dense_regions` counts
the sections the section falls apart into at `dense_threshold` (more than one:
dense tissue joined only by sparse tissue, kept together). `close_pairs` lists
the sections closer than twice the gap threshold. `reference_count` is the
bin count of the median molecule; bins with at least `tissue_threshold`
molecules (alone and on average over their 3 × 3 neighbourhood) are tissue.

`mask` is the [ambient-RNA mask](resources.md#tissue-sections); it is always
fitted by a run. `local_count_cut` keeps the 2 µm cells
whose local count (over `window` × `window` cells of `bin` units) reaches it,
`rho_cut` is that count as molecules per square unit, `signal_mean_um` the mean
equivalent neighbour distance of the fitted signal component (the cut is at
`factor` times it), `dropped_fraction` the share of molecules it removes from
the tissue map, and `demoted_regions` / `demoted_molecules` the sections that
passed the size rule but held no dense tissue and joined the section of their closest bin to significant tissue.
`applied` is false when the fit found a single density mode; the partition is
then the unmasked one.

`map` is the partition: a grid of `shape[0] × shape[1]` bins of size
`bin = base_bin × 2^level`, stored row by row (x fastest) as pairs
`[section, run length]`. The section of a molecule at `(x, y)` is the value
of bin `i = (floor(x / base_bin) >> level) - origin[0]`,
`j = (floor(y / base_bin) >> level) - origin[1]`, both clamped to the grid.

`predicted_peak_bytes_whole` is the chunk plan's predicted peak of the whole run
(the largest enabled chunk stage and once-per-section stage at the run's rows and
cells), and each section's `predicted_peak_bytes` is the same one model's
prediction for that section alone (the plan's per-section peak). With a prior,
the whole-run peak includes the prior's resident cost.

When a section is cut into more than one [chunk](resources.md#chunks), the run's
output files are written once for all sections (see
[multi-section runs](resources.md#split-runs)) and `sections.json` gets a
top-level `chunks` block before `map`. A single one-chunk section (every section
holds one chunk) has no `chunks` block and no plan notes.

```json
"chunks": {"molecule_budget":16000000, "target_molecules":14400000,
  "row_budget":19685266, "split_chunks":0, "split_rounds":0,
  "bin_um":16.0, "halo_um":20.3,
  "halo_bins":3, "margin_bins":6, "n_chunks":78,
  "largest_chunk_molecules":15200000,
  "map":{"base_bin":16.0,"origin":[416,2],"shape":[442,754],
         "n_chunks":78,"labels_rle":[1,123,"..."]},
  "sections":[{"id":1,"chunks":[{"id":1,"local_id":1,"core_molecules":13900000,
    "core_bins":380,"halo_molecules":900000,"halo_bins":60,
    "predicted_peak_bytes":5883000000,"box":[6664.0,32.0,6784.0,392.0]}]}],
  "notes":[]}
```

`core_molecules` and `halo_molecules` are the 16-unit grid counts of the
chunk's territory and its halo candidate bins (a molecule is only written when
its own distance to the territory is within the halo width, so `halo_molecules`
is an upper bound), `box` is
`[x_min, y_min, x_max, y_max]` of the territory and `predicted_peak_bytes` the
per-chunk stage model's peak of that chunk alone (floor + gene/prior blocks +
bytes per core + halo row x rows + bytes per initial cell x predicted initial
cells; the section-wide stages are not included here, they are in the section's
`predicted_peak_bytes` and the run's `predicted_peak_bytes_whole`).
`molecule_budget` is the hard core cap, `target_molecules` the soft
target the plan aimed at, `row_budget` the
memory limit's cap on core + halo (0 when the check is off), and
`split_chunks` / `split_rounds` count the chunks that were split again after
the exact halo because the first plan exceeded the row cap. `notes` lists
run-time check failures (for example a chunk above the budget). The `map` block
has the same run-length encoding as the section map. With a column prior,
`core_molecules` and `box` cover the snapped cells' rows (the prior-cell
snapping of [chunks](resources.md#chunks)), and a `prior_cells` block reports
the prior cells, the cells the geometric seams cross, the cells snapped whole
and the cells left with the geometric rule by reason.

### Chunk scratch {#chunk-scratch-files}

A [chunked run](resources.md#chunks) keeps its temporary files in
`<output>/chunks` (or `--chunk-scratch`): the chunk store, the phase-1
neighbour files and the fits' graph and distance caches, the per-chunk
segmentation, the stitch and the finalisation's fragments. They are scratch of the build that wrote them, not an output
format: their layouts are documented next to the code that reads them, and
another build refuses them (run without `--resume`). The run estimates their
peak size before the first byte is written and stops, with the estimate and the
free space, instead of filling the disk; a successful run removes the scratch
unless `--keep-scratch` is given. A chunked or multi-section run writes the
usual output files (see [Split runs](#split-runs) for a run of several
sections), and its `run_info.json` gets the block below.

### `run_info.json` chunks block {#run-info-chunks}

Every run records a `chunks` block in `run_info.json` (a one-chunk single
section included): the budget, the halo and, per section, its chunks with the
measured core and halo rows and the same per-chunk `predicted_peak_bytes` as
`sections.json` (the per-chunk stage model at the chunk's rows and predicted
initial cells; the section-wide stages and the run peak are predicted by the same
model and printed by `--dry-run` and stored as `predicted_peak_bytes_whole` in
`sections.json`):

```json
"chunks": {"molecule_budget":16000000, "bin_um":16.0,
  "halo_um":20.3, "sections":[{"id":1,"chunks":[{"id":1,"local_id":1,
  "core_molecules":15989566,"halo_molecules":3301164,...}]}], "notes":[]}
```

### `sections.png`

Map of the tissue sections: the molecule density of each 16-unit bin in the
colour of its section (debris in the colour of the section it joined);
when a section is cut into more than one [chunk](resources.md#chunks) the chunk
borders are drawn dark and every chunk id is printed at the chunk's centre
(a one-chunk section has no border or chunk id),
molecules below the tissue density in grey, the section ids at their
`label_position` and a scale bar.

### `report.html`

One self-contained, offline [HTML report](reports.md), written only with
`--plot`. Tabs: Segmentation Statistics, Dataset Report and QC maps (without
insets). One merged Summary is folded; the other sections are foldable and
open by default. Dataset Overview keeps its stain/outline Insets.

## Split runs

A dataset with two or more [tissue sections](resources.md#split-runs) goes
through the chunk store and the run writes one set of top-level files directly
from the chunks' fragments. There are no `sections/<id>/` directories,
per-section logs, parameter dumps, reports, `run_info.json` or `section.json`
markers, and no per-section effective parameter dumps (the top-level dump has
the parameters as given). A fresh run into a directory holding an older run's
numeric `sections/<id>/` directories removes them.

| File | Difference |
| --- | --- |
| molecule table (`segmentation.csv`, `molecules.parquet`) | A column `section` (int) right before `is_noise`, which stays the last column. Rows are grouped by section (1 first), in input order within each. |
| `prior_segmentation` | Numbered once over all sections: text labels are ranked by name across the whole dataset, so a label shared by sections has one number; image and boundary priors keep their file values. The prior-label totals of `qc_flags` are summed over the merged table. |
| cell statistics (`segmentation_cell_stats.csv`, `cells.parquet`) | A last column `section` (after `qc_flags`). |
| polygon tables (`cell_boundaries.parquet`, `cell_boundaries_3d.parquet`) | A last column `section` (int), after `geometry`: `cell, n_vertices, geometry, section` (and `cell, layer, n_vertices, geometry, section` for the 3D file). |
| all files with cells | Cells of section *c* are numbered after those of sections 1 to *c* - 1: `cell-<n>` of a section is `cell-<n + cell_offset>` (`cell_offset` in `run_info.json`); an unassigned molecule keeps its empty cell name. `GeometryCollectionLegacy` ids are shifted the same way. |
| `segmentation_counts.loom` | `/row_attrs/Name` is the sorted union of the sections' genes, with 0 counts for a gene a section does not have; `/col_attrs/section` (float64) is added; `CellID` is `1` … `C` over the merged cells; `/layers/expected` when every section has it. |
| `feature_matrix*.h5`, `segmentation_counts*.tsv` | The union of the genes, as for Loom. |
| `segmentation_polygons_3d.json` | The union of the sections' layers; a layer holds the polygons of the sections that have it (the z-bins of each section come from its own z range). |
| `run_info.json` | A `sections` block (below). |
| `segmentation_params.dump.toml` / `run_params.toml` | The run's parameters as given (one top-level dump). |
| `report.html` (`--plot`) | One report for the whole run; a *Split run* section showing the sections and chunks is present only when the run has more than one section or a section has more than one chunk (see [Split runs](reports.md#chunked-runs)). |

`cluster`, `max_cluster_frac` and `ncv_color` are computed per section:
their values cannot be compared across sections. Prior text labels and the
prior-label totals behind `qc_flags` are the run-wide ones.

```json
"sections": {
  "count": 2,
  "molecule_order": "grouped by section, input order within each",
  "list": [
    {"id": 1, "status": "complete", "molecules": 11384343,
     "genes": 17776, "dims": 3, "cells": 43334, "max_cell_label": 43334, "cell_offset": 0,
     "scale": 4.0, "scale_std": "25%", "n_cells_init": 455372, "iterations": 100, "seconds": 939.3},
    {"id": 2, "status": "complete", "...": "..."}
  ]
}
```

`max_cell_label` is the largest cell number of the section (the next
section's cells start after it); `status` is `complete`, `completed with
errors` (an optional step failed, as for exit code 3), `skipped: no molecule
has a confidence of at least 0.25` (the section is kept in the molecule table
with every molecule as noise and `cells` 0, and the other sections are
segmented normally) or `failed: <message>` (a check of the section's input
failed, for example the prior covers less than 1 % of its molecules or its
segmentation finished with 0 cells; the section is absent from the written
files, the other sections are written and the run exits with code 3;
`--resume` tries this section again). There is no `directory`
field; the sections share the run's top-level files.

## Parquet bundle

The molecule and cell tables are written in row groups of 1,048,576 rows.

### `molecules.parquet`

`N` rows, with the same columns and order as `segmentation.csv`:

| Columns | Type |
| --- | --- |
| `transcript_id` | uint64 |
| `cell`, `gene`, `ncv_color` | UTF-8 string |
| `x`, `y`, `z`, `confidence`, `assignment_confidence` | float64 |
| `cluster`, `prior_segmentation`, `section` (runs with several tissue sections, before `is_noise`) | int32 |
| `is_noise` | boolean |

The same conditional-column rules apply. Use legacy output for Xenium
Ranger compatibility.

### `cells.parquet`

`C` rows, with the same columns and order as `segmentation_cell_stats.csv`
(including the fragments below `min_molecules_per_cell`):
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

### `sections.json` / `sections.png`

Same files as in legacy output (see [`sections.json`](#sectionsjson)).

### `report.html`

Same single tabbed report as in legacy output; written only with `--plot`.
