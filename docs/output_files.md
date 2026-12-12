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
[transcript_id,] cell, gene, x, y [,z] [,confidence] [,cluster] [,ncv_color] [,assignment_confidence] [,prior_segmentation] [,component], is_noise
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
| `component` | Only in a [split run](#split-runs): the id of the molecule's tissue piece. |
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
across z. The cell set matches `segmentation.csv`.

#### How the polygons are drawn

By default (`[plotting] polygon_style = "legacy"`) the polygons are the
per-cell triangulation hulls of Baysor 0.9 and earlier: each cell is traced on
its own and the polygons can overlap. The non-overlapping partition style is
`polygon_style = "smooth"` (see [Configuration](configuration.md#plotting));
with it the polygons of a slice are one partition of the plane:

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
  three cells meet at Y-shaped junctions. Expect roughly 15–60 vertices per
  cell, a few times more than the per-cell hulls of earlier versions.
- **One ring per cell.** A cell split into separate pieces keeps the piece
  with most molecules; holes are filled. If a hole holds another cell, a
  narrow corridor opens it first, so the filled polygon cannot cover the
  other cell.

To keep boundaries from zigzagging around single molecules, `smooth` treats a
molecule that sits among another cell's molecules as that cell's for drawing
only; about 0.5–3 % of the assigned molecules end up just outside their own
polygon. `polygon_style = "compact"` keeps the same shared boundaries where
cells touch, but holds each cell within its convex hull grown by half a
molecule spacing. Cells then no longer fill the gaps between them or reach
into surrounding noise, and noise molecules inside that envelope do not dent
them. Their outlines resemble the earlier hulls, without overlaps.
`polygon_style = "strict"` keeps every molecule on its own cell's
side of each boundary (outside its polygon only when its cell is split into
pieces), with more wiggly boundaries. The `legacy` default draws Baysor 0.9
per-cell hulls, which can overlap; the partition styles are opt-in.

`--polygon-format` controls the GeoJSON schema:

| Value | Schema |
| --- | --- |
| `FeatureCollection` (default) | One feature per cell, with `id` and `properties.cell` set to the cell name; `geometry.type` is `Polygon`. |
| `GeometryCollection` | One polygon geometry per cell with a string `cell` field. |
| `GeometryCollectionLegacy` | Same collection, but `cell` is an integer (`cell_17` → `17`) for Xenium Ranger 3.x. |
| `none` | No polygon files written. |

Coordinates use data units and one closed outer ring (counter-clockwise for
the default styles). Format names are case-insensitive; unknown names are
rejected.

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
not every setting is serialized. The Baysor version and git commit are in
`run_info.json` rather than here, so default dumps stay byte-identical.

### Global parameter files

`--save-global-params FILE` (config `save_global_params`) writes two files
next to each other; an ordinary run writes neither:

- `FILE` is JSON with a format `version`, the gene list after
  `min_molecules_per_gene` and the molecule count of every gene, `scale`,
  `scale_std`, `n_cells_init` with the molecule count it refers to, the
  two-component noise model (means, sigmas, the signal and molecule counts and
  the q10/q90 start), the graph's long-edge threshold and `min_edge_length` in
  normalised coordinates with their normalisation factor, and a pointer to the
  profile-trajectory file.
- The `FILE` stem with `.profiles.bin` (for example
  `global.profiles.bin` next to `global.json`) holds every MRF E-step's cluster
  profile matrix with the source gene names.

`--global-params FILE` (config `global_params`) reads both files. The run then
uses the stored scale and `scale_std`, scales `n_cells_init` by its own
molecule count, computes confidence from the stored noise model, builds the
graph with the stored thresholds (scaled by the ratio of normalisation factors)
and replays the recorded MRF E-steps instead of fitting the profiles (no ICA,
M-step or stopping rule). The log names every injected parameter. A run with
its own file reproduces its outputs byte for byte; the same file can segment a
smaller region with the parameters of the tissue piece that wrote it.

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

### `components.json`

The [disconnected tissue pieces](resources.md#tissue-pieces) found before
loading; written by every run unless `--no-components` is given, in both output
styles:

```json
{
 "format": "baysor-components",
 "version": 1,
 "units": "input coordinate units after coordinate_scale (micrometres on every documented platform)",
 "n_molecules": 1179804,
 "n_components": 2,
 "parameters": {"gap": 150.0, "base_bin": 16.0, "max_bins": 4194304, "tissue_fraction": 0.025,
                "tissue_min_count": 4, "dense_factor": 4.0, "min_component_molecule_fraction": 0.01,
                "min_component_molecules": 50000, "min_component_area": 200000.0, "min_component_area_fraction": 0.1},
 "reference_count": 902.0,
 "tissue_threshold": 22.55,
 "dense_threshold": 90.2,
 "debris_pieces": 1,
 "debris_molecules": 1955,
 "background_molecules": 3897,
 "predicted_peak_bytes_whole": 919965364.0,
 "components": [
  {"id": 1, "molecules": 638600, "fraction": 0.541, "tissue_molecules": 637266,
   "tissue_area": 118784.0, "tissue_bbox": [0.0, 0.0, 352.0, 352.0],
   "molecule_bbox": [0.0, 0.0, 592.0, 912.0], "dense_pieces": 1, "label_position": [184.0, 168.0], "nearest": 2,
   "nearest_distance": 496.0, "predicted_peak_bytes": 590778031.0},
  {"id": 2, "...": "..."}
 ],
 "mask": {"applied": true, "local_count_cut": 13, "rho_cut": 0.361, "signal_mean_um": 4.20,
          "factor": 4.0, "bin": 2.0, "window": 3, "dropped_fraction": 0.018,
          "demoted_pieces": 0, "demoted_molecules": 0},
 "close_pairs": [],
 "map": {"base_bin":16.0,"level":0,"bin":16.0,"origin":[0,0],"shape":[112,57],"n_components":2,"labels_rle":[1,37,2,75,1,37,"..."]}
}
```

Components are numbered 1, 2, ... by decreasing number of molecules (ties:
the component whose tissue starts first in row-major order). Coordinates,
distances and areas are in the input's coordinate units (after
`[molecules] coordinate_scale`). Bounding boxes are `[x_min, y_min, x_max, y_max]` at
bin resolution; `tissue_bbox` covers the component's tissue bins,
`molecule_bbox` every bin with molecules assigned to it. `dense_pieces` counts
the pieces the component falls apart into at `dense_threshold` (more than one:
dense tissue joined only by sparse tissue, kept together). `close_pairs` lists
the components closer than twice the gap threshold. `reference_count` is the
bin count of the median molecule; bins with at least `tissue_threshold`
molecules (alone and on average over their 3 × 3 neighbourhood) are tissue.

`mask` is the [ambient-RNA mask](resources.md#tissue-pieces) and is absent when
the mask is off (`--no-component-mask`). `local_count_cut` keeps the 2 µm cells
whose local count (over `window` × `window` cells of `bin` units) reaches it,
`rho_cut` is that count as molecules per square unit, `signal_mean_um` the mean
equivalent neighbour distance of the fitted signal component (the cut is at
`factor` times it), `dropped_fraction` the share of molecules it removes from
the tissue map, and `demoted_pieces` / `demoted_molecules` the pieces that
passed the size rule but held no dense tissue and joined the nearest component.
`applied` is false when the fit found a single density mode; the partition is
then the unmasked one.

`map` is the partition: a grid of `shape[0] × shape[1]` bins of size
`bin = base_bin × 2^level`, stored row by row (x fastest) as pairs
`[component, run length]`. The component of a molecule at `(x, y)` is the value
of bin `i = (floor(x / base_bin) >> level) - origin[0]`,
`j = (floor(y / base_bin) >> level) - origin[1]`, both clamped to the grid.

When a [tissue piece is chunked](resources.md#chunks), `components.json` gets a
top-level `chunks` block before `map`:

```json
"chunks": {"enabled":true, "molecule_budget":16000000, "target_molecules":14400000,
  "row_budget":19685266, "split_chunks":0, "split_rounds":0,
  "bin_um":16.0, "halo_um":20.3,
  "halo_bins":3, "margin_bins":6, "shared_parameters":true, "n_chunks":78,
  "largest_chunk_molecules":15200000,
  "map":{"base_bin":16.0,"bin":16.0,"origin":[416,2],"shape":[442,754],
         "n_chunks":78,"labels_rle":[1,123,"..."]},
  "components":[{"id":1,"chunks":[{"id":1,"local_id":1,"core_molecules":13900000,
    "core_bins":380,"halo_molecules":900000,"halo_bins":60,
    "predicted_peak_bytes":5883000000,"box":[6664.0,32.0,6784.0,392.0]}]}],
  "notes":[]}
```

`core_molecules` and `halo_molecules` are the 16-unit grid counts of the
chunk's territory and its halo candidate bins (a molecule is only written when
its own distance to the territory is within the halo width, so `halo_molecules`
is an upper bound), `box` is
`[x_min, y_min, x_max, y_max]` of the territory and `predicted_peak_bytes` the
chunk model's peak of the chunk run alone (the largest of the per-chunk
stage models of [chunks](resources.md#chunks), `base + bytes × core + halo
rows`). `molecule_budget` is the hard core cap, `target_molecules` the soft
target the plan aimed at (`0` with `--chunk-exact-balance`), `row_budget` the
memory limit's cap on core + halo (0 when the check is off), and
`split_chunks` / `split_rounds` count the chunks that were split again after
the exact halo because the first plan exceeded the row cap. `notes` lists
run-time check failures (for example a chunk above the budget). The `map` block
has the same run-length encoding as the component map. With a column prior,
`core_molecules` and `box` cover the snapped cells' rows (the prior-cell
snapping of [chunks](resources.md#chunks)), and a `prior_cells` block reports
the prior cells, the cells the geometric seams cross, the cells snapped whole
and the cells left with the geometric rule by reason.

### Chunk store

A run above `--chunk-size` writes `chunks.json` and one `chunk-<id>.mol` per
chunk into `<output>/chunks` (or `--chunk-scratch`). `chunks.json` is the
store's metadata: format and version, the record layout and flags, the halo and
budget parameters, the 16-unit grid and the chunk label map, per piece the
whole piece's gene list and counts, and per chunk its component, local id and
core/halo row counts. Each `chunk-<id>.mol` starts with a 128-byte header
(magic, version, record size, component, chunk and local ids, flags, row
counts, the input's row count) followed by fixed-size records in input row
order: `x, y` (and `z` when the input has it) as doubles, the global gene id,
the prior label, the input row, the core/halo flag and, when present, the
transcript id, confidence and cluster. The files are not compressed: the store
is scratch, and the later steps read it sequentially.

The fits of a [chunked piece](resources.md#chunks) add, next to them:

| File | What |
| --- | --- |
| `chunk-<id>.nbr` | Phase 1 of the chunk, in the chunk's processing (spatial) order: the k-th neighbour distance of every row, the core/halo flag, the prior label and the store row of every row, then the unfiltered graph's edges (`src`, `dst` as 32-bit ids, the length as a double, a counted flag per edge), the chunk's normalisation factor and its bounding box. |
| `chunk-<id>.mgraph` | The graph stage's second unfiltered adjacency, written only when duplicate coordinates were jittered; it is the graph the clustering sees (otherwise `.nbr` holds it). |
| `chunk-<id>.mrf` | The MRF fit's per-row inputs in processing order: the global gene id and the fitted confidence, in their exact domain encodings (version 2): the genes as 16-bit ids while the panel numbers fewer than 65536 of them (32-bit above), the confidence as a 2-3 byte index into the chunk's table of its distinct values (8 B per distinct value, the bit patterns, so every confidence is rebuilt bit for bit). About 4.1 B per row against the raw columns' 12. A version 1 file is rewritten. |
| `chunk-<id>.mrfg` | The MRF fit's filtered, weighted clustering graph as the compact image the E-step reads (version 5), built once from the phase-1 edges that pass the piece's long-edge threshold: the core flags as a bitmap, the record blocks themselves (64 B per 16 rows, 208 B once a row needs the wide counts; each row's word count, entry count and weight-slot count live in its block, with the long-row flag in the entry count), the image's words (2 B each: the neighbour deltas of both directions with their unit flags, and the back-offsets), one weight index per non-unit edge and the chunk's weight table. The table holds the weights' bit patterns, so every E-step sum keeps its bits. That is about 25 B per row against version 3's 38 (the weight doubles are the saving; version 4's 11 B half list had to be transposed on every read at 135 ns per row, which cost the streamed fit more than the bytes saved). Written once after the quantiles are known; every EM iteration reads this file (or keeps the image resident) instead of the `.nbr`/`.mgraph` edge lists. Reading it is a linear pass over the rows: the records and the words are copied into the graph's own arrays, the slots resolved through the table. A version 1-4 cache is rebuilt. |
| `chunk-<id>.nzg` | The noise fit's graph and distances, written once when the fit starts (version 4): the k-th neighbour distance of every row as a 2-3 byte index into the chunk's table of its distinct values, the core and prior flags as bitmaps and the unfiltered graph as the same stored image. About 28 B per row against version 2's 49 (version 3's half list was 15 B but was transposed on every read). Every EM iteration reads this file (or keeps the image resident) instead of the `.nbr`. A version 1-3 cache is rebuilt. |
| `chunk-<id>.mrfprobs` | The MRF probabilities of every row (one float per cluster) when they do not fit in memory; removed after the labels are written unless `--keep-scratch` is given. |
| `chunk-<id>.labels` | The final 1-based MRF cluster label of every row, in the store's row order. The chunk segmentation replays these labels, so the file stays with the `.nbr` and `.conf` files. |
| `chunk-<id>.conf` | The final confidence of every row (today's `confidence` column) after the noise fit, in the store's row order. |
| `global-params-<piece>.json` | The piece's parameters in the injected-file format (gene list and counts, `scale`, `scale_std`, `n_cells_init`, the molecule count, the noise model, the graph thresholds, the MRF profile trajectory of every E-step and the shared NCV colour model). With `--chunks-independent-parameters` there is one `chunk-<id>.params.json` per chunk instead, with that chunk's own trajectory and colour model. |
| `global-params-<piece>.ncv.bin` | The shared NCV colour model next to the JSON (version 2): the anchor ids and confidences, the gene embedding, the anchor vectors, the UMAP sample and its report coordinates, the interpolation and the LAB ranges for `--ncv-method full`; for `fast`, the gene coordinates of the piece's genes, which genes they hold and the calibrated number of averaging rounds. `chunk-<id>.params.ncv.bin` is the independent mode's per-chunk file. |
| `centres-<piece>.bin` | A piece of several chunks: the initial cell centres a monolith run of the piece places, as the 8-byte magic `BYCENTR1`, the count (int64) and per centre its 1-based input row and its rank in the monolith's selection (two int64, sorted by input row). Each chunk starts from the centres among its rows, in rank order. |
| `chunk-<id>.seg` | The chunk's segmentation: the local cell, assignment confidence, confidence, MRF cluster, core flag and NCV colour of every row in the store's row order, the local cells' cell-stats row (centroid, size, core size, area, density, elongation, average confidences, cluster fraction, lifespan and the prior-label counts), and the expected-count matrix. See below. |
| `chunk-<id>.ncvavg` | The fast NCV colours' averaged gene coordinates of the chunk's core rows (`--ncv-method fast` only): version 1, the 10-byte magic `BAYSORAVG`, the chunk id, the core-row count and 3 float32 per core row in the store's row order. Written by the chunk's segmentation run after its graph stage; the piece-wide colour stage fits the Lab map from it and writes the hex colours into the `.seg`. |
| `ncv-colours-<piece>.json` | The fast NCV colours' marker and Lab map of the piece: the fingerprint of the inputs (the model's rounds and gene coordinates and the chunks' `.seg` fingerprints), the sample size, the rotation, the L sign, the shared scale, the principal axes and the out-of-gamut share. `--resume` keeps a matching stage. |
| `fits.json` | Per piece the molecule and cell counts, the quantiles, the fitted model, the MRF iterations, the profile graphs' and probabilities' location and I/O, the EM residency (`*_em_budget_bytes`: what the fill rule may keep resident after the streamed chunk; `*_resident_probability_chunks`: how many chunks' probabilities stayed in memory; `*_resident_chunks` and `*_resident_bytes`: what it kept; `*_bytes_per_iteration`: what one pass still reads and writes), and the phase timings; per piece also the number of initial cell centres, their candidates and the selection's time, and the number of core molecules whose distance was recomputed over the piece; per chunk the core/halo rows, `n_cells_init` (the centres among the chunk's core and halo rows), the iteration counts and the normalisation factor. |

The `.nbr`, `.conf` and `.labels` files are the chunk segmentation's inputs
next to the store; `.mgraph` is phase 1's second adjacency, while `.mrf` and
`.mrfg` and `.nzg` are the fits' inputs, and the noise `.probs` (one 16-bit
signal posterior per row) and the MRF `.mrfprobs` files of the EM are removed
after the fit unless `--keep-scratch` is given.

### Chunk segmentation results {#chunk-segmentation-results}

A chunked run segments every chunk with the piece's parameters (see
[chunks](resources.md#chunks)) and writes the chunk's result to
`chunk-<id>.seg` next to its store files. The molecules are in the store's
row order (the same rows, core and halo, as `chunk-<id>.mol`). The file is
binary and versioned: a 256-byte header, the molecule section, the cell
section and the expected-count section, then a 40-byte end marker with the
same fingerprint and the file size. A file whose header, size or end marker
does not agree is treated as incomplete (`--resume` segments that chunk again).

| Section | Record |
| --- | --- |
| header | magic, version 2, chunk id, piece id, local id, flags (z, MRF clusters, expected counts, lifespan, assignment confidence, prior counts, NCV colours, cell cluster), a 64-bit fingerprint of the chunk's inputs and options, row/core/cell/gene/entry counts and the section offsets |
| molecule | `int32` local cell (1-based, 0 = noise), `double` assignment confidence, `double` confidence, `int32` MRF cluster (0 without molecule clustering), `uint8` core flag (1 = a core molecule of this chunk), seven bytes of the `#RRGGBB` NCV colour; 32 bytes |
| cell | `double` x, y, z (NaN in 2D), `int64` molecules and core molecules, seven `double`s of today's cell-stats row (area, density, elongation, average confidence, average assignment confidence, max cluster fraction, lifespan), `int32` cell cluster, `int32` second-cluster count (the QC input, -1 without clustering), `int32` number of prior pairs followed by `int32` prior label + `int32` count per pair |
| expected counts | `int32` local cell (1-based), `int32` gene (0-based in the piece's gene list), `float` weight; cell-major, genes ascending |

The local cell numbering is the chunk run's own (`cell_<n>` of that run); the
stitching step maps it to the merged cells. The confidence is the stored
noise posterior, the cluster is the piece's final MRF label, and the cell row
and expected counts are today's output stage computed on the chunk; the
assignment confidence is the vote share of the segmentation's history window.
The NCV colour is the piece's shared model applied to a core row: with
`--ncv-method full` the chunk's projection of the piece's NCV model, with
`fast` the piece-wide Lab map applied to the chunk's averaged gene
coordinates. A halo row carries the fallback `#808080` (the stitch keeps core
rows), and a run with `--ncv-method no` leaves the flag unset. A single-chunk
run (`--chunks-force`) reproduces the monolith's labels, confidences, cell
statistics and expected counts bit for bit, and its `--ncv-method full` NCV
colours as well.

### Stitched chunks and the piece's outputs {#chunk-stitched-outputs}

After the chunks are segmented, the run stitches their cell versions
([chunks](resources.md#chunks)) and finalises every chunk:

- `chunk-<id>.fin` — one `int32` per store row: the final cell id of the
  molecule that row is (the same id in every chunk that processed it), 0 for
  noise. A 32-byte header (magic, version, row count, a 64-bit fingerprint of
  the stitch) and the values.
- `chunk-<id>.map` — one `int32` per local cell of the chunk's run: the final
  cell id when this chunk keeps the version, else 0. Same header.
- `stitch.json` — per piece: the fingerprint of its inputs and options, the
  chunk count, the cell count and the stitch diagnostics (versions, matched
  pairs, translated, rescued and orphaned molecules, unmatched versions, and
  the molecules whose kept cell belongs to a chunk that did not process them).
- `<store>/final/final-<id>.cells` and the polygon files — the chunk's
  finalised contributions for the cells it keeps (the cell-stats row with its
  QC inputs, and its polygons), with a `final-<id>.json` marker that
  `--resume` checks. The marker also records the number of non-zeros the
  chunk's cells contribute to the count matrix and to the expected layer, so
  that the piece's 10x matrices can be sized before their first row is
  written.

The piece's top-level files are then the usual ones
([molecule table](#segmentationcsv), [cell stats](#segmentation_cell_statscsv),
[polygons](#segmentation_polygons_2djson), [count matrix](#segmentation_countsloom)):
every molecule of the piece appears once, in input row order within the piece,
with unique cell names; a cell that crosses a seam is one cell, with its
statistics computed from all of its molecules. The particle counts of a cell's
`n_transcripts` and its count-matrix row are the molecules of the chunk that
keeps it. The `run_info.json` of a chunked piece gets a `chunks` block (below).
Polygon files, `run_info.json` and the log are never byte-identical to a
monolith run, which has no chunks. The data files of a piece of one chunk are
(the piece runs the monolith's output stage); a piece of several chunks
assembles its data files from the chunk fragments, so their bytes differ from
a monolith run's too, although the content is the same.

### `run_info.json` chunks block {#run-info-chunks}

A chunked run adds a `chunks` block to `run_info.json`: the budget, the halo
and, per piece, its chunks with the measured core and halo rows and the
predicted peak (the same content as the `chunks` block of `components.json`,
with the store's measured rows):

```json
"chunks": {"enabled":true, "molecule_budget":16000000, "bin_um":16.0,
  "halo_um":20.3, "components":[{"id":1,"chunks":[{"id":1,"local_id":1,
  "core_molecules":15989566,"halo_molecules":3301164,...}]}], "notes":[]}
```

### `components.png`

Map of the tissue pieces: the molecule density of each 16-unit bin in the
colour of its component (debris in the colour of the component it joined);
when a piece is [chunked](resources.md#chunks) the chunk borders are drawn dark
and every chunk id is printed at the chunk's centre,
molecules below the tissue density in grey, the component ids at their
`label_position` and a scale bar.

### `report.html`

One self-contained, offline [HTML report](reports.md), written only with
`--plot`. Tabs: Segmentation Statistics, Dataset Report and QC maps (without
insets). One merged Summary is folded; the other sections are foldable and
open by default. Dataset Overview keeps its stain/outline Insets.

## Split runs

A dataset with two or more [tissue pieces](resources.md#split-runs) is
segmented one piece at a time. The output directory then holds:

- `components/<id>/`: the complete outputs of component `<id>` in the selected
  style (as from a separate run on its molecules), with its own log,
  parameter dump, `run_info.json` (with `component`), its `report.html`
  with `--plot`, and `component.json`, the marker `--resume` uses;
- the top-level files, merged from them, in the formats above with these
  differences:

| File | Difference |
| --- | --- |
| molecule table (`segmentation.csv`, `molecules.parquet`) | A column `component` (int) right before `is_noise`, which stays the last column. Rows are grouped by component (1 first), in input order within each. |
| cell statistics (`segmentation_cell_stats.csv`, `cells.parquet`) | A last column `component` (after `qc_flags`). |
| polygon tables (`cell_boundaries.parquet`, `cell_boundaries_3d.parquet`) | A last column `component` (int), after `geometry`: `cell, n_vertices, geometry, component` (and `cell, layer, n_vertices, geometry, component` for the 3D file). The per-piece files have no such column. |
| all files with cells | Cells of component *c* are numbered after those of components 1 to *c* - 1: `cell_<n>` of `components/<c>/` is `cell_<n + cell_offset>` (`cell_offset` in `run_info.json`); `0` stays noise. `GeometryCollectionLegacy` ids are shifted the same way. |
| `segmentation_counts.loom` | `/row_attrs/Name` is the sorted union of the components' genes, with 0 counts for a gene a component does not have; `/col_attrs/component` (float64) is added; `CellID` is `1` … `C` over the merged cells; `/layers/expected` when every component has it. |
| `feature_matrix*.h5`, `segmentation_counts*.tsv` | The union of the genes, as for Loom. |
| `segmentation_polygons_3d.json` | The union of the components' layers; a layer holds the polygons of the components that have it (the z-bins of each component come from its own z range). |
| `run_info.json` | A `components` block (below). |
| `segmentation_params.dump.toml` / `run_params.toml` | The parameters as given; the effective ones (estimated scale, initial cells) are in each component's dump. |
| `report.html` (`--plot`) | The overview of the split run: the map of the components with their ids, a table of the components and links to `components/<id>/report.html`. A run whose pieces are cut into chunks writes the whole run's single `report.html` instead (see [Split runs](reports.md#chunked-runs) and the `chunk-<id>.report` scratch summary below). |

`cluster`, `max_cluster_frac` and `ncv_color` are computed per component:
their values cannot be compared across components.

```json
"components": {
  "count": 2,
  "molecule_order": "grouped by component, input order within each",
  "list": [
    {"id": 1, "directory": "components/1", "status": "complete", "molecules": 11384343,
     "genes": 17776, "dims": 3, "cells": 43334, "max_cell_label": 43334, "cell_offset": 0,
     "scale": 4.0, "scale_std": "25%", "n_cells_init": 455372, "iterations": 100, "seconds": 939.3},
    {"id": 2, "...": "..."}
  ]
}
```

`max_cell_label` is the largest cell number of the component (the next
component's cells start after it); `status` is `complete`, `completed with
errors` (an optional step failed, as for exit code 3) or `kept from an earlier
run` (`--resume`).

## Parquet bundle

### `molecules.parquet`

`N` rows, with the same column order as `segmentation.csv` except that the
monolith's table has no `transcript_id` (a chunked piece's table writes it when
the input carries transcript ids):

| Columns | Type |
| --- | --- |
| `cell`, `gene`, `ncv_color` | UTF-8 string |
| `x`, `y`, `z`, `confidence`, `assignment_confidence` | float64 |
| `cluster`, `prior_segmentation`, `component` (split runs, before `is_noise`) | int32 |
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

### `components.json` / `components.png`

Same files as in legacy output (see [`components.json`](#componentsjson)).

### `report.html`

Same single tabbed report as in legacy output; written only with `--plot`.
