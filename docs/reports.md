# HTML reports

Baysor writes two browser reports:

| Report | Written by | Purpose |
| --- | --- | --- |
| Dataset report | `baysor preview` (`-o`, default `preview.html`); `baysor run --plot` (`dataset_report.html`) | Look at the dataset: what is in it, how the tissue looks, where the artifacts are. After `run` it also shows the cell outlines. |
| Segmentation QC report | `baysor run --plot` (`segmentation_report.html`) | Check the segmentation by eye and see where and why it is good or bad. |

Each report is **one self-contained HTML file**. Images are inlined as PNG
(molecules, maps) or JPEG (stain images), charts are inline SVG, and a small
inline script provides pan/zoom and layer switches. Nothing is loaded from the
network, so the reports work offline, on air-gapped clusters and as e-mail
attachments. Open them in any current browser.

## Dataset report

**Summary.** Molecules, genes, extent, tissue area and density, z range,
noise level of the molecule-confidence model, stain images and the command.
Automatic warnings flag a high noise level, one gene dominating the panel,
periodic density stripes (tile seams, see below) and stain images that do not
cover the molecules (wrong pixel size or origin).

**Overview.** The whole dataset in a pan/zoom viewer (scroll to zoom, drag to
pan, double-click to zoom in). Layers:

- *NCV colour*: molecules coloured by the composition of their neighbourhood
  (neighbourhood composition vectors, NCVs). Similar colours mean similar local
  gene composition, so tissue domains and cell types show up as colour regions.
- *cluster* (after `run`): molecule clusters of the segmentation prior; noise
  molecules are left out.
- *density*: molecules per µm².
- *confidence*: mean molecule confidence of the noise model (yellow = likely
  background).
- *mean z* (3D data): mean z per bin; a gradient reveals a tilted or uneven
  section.
- *Stain*: any stain image given with `--image`, alone or as an additive colour
  composite (*all*), under the molecules; the opacity slider fades the
  molecules.

Red numbered boxes mark the insets; click a box to jump to its inset.

**Insets.** Zoomed windows at full resolution (default 9). Molecules are drawn
in NCV colour (or by cluster, with noise molecules grey), with the Baysor cell
outlines after `run` and the stain images as switchable backgrounds. Click an
inset to open it in a zoomable view. The insets cover the different tissue
regions: the overview is split into overlapping candidate windows, windows
with tissue are grouped by k-means on their molecule composition (NCV colours,
or clusters / genes when NCV colours are not computed) and position, and the
most typical window of each group is shown, largest groups first. Each caption
gives the share of tissue windows of its group, the number of molecules, the
noise fraction (after `run`), the most enriched genes and the main clusters.

**Artifacts.**

- Molecule density along x and along y (2 µm bins, per µm² of tissue). Tile or
  field-of-view seams show up as sharp dips or peaks at a fixed spacing. The
  report high-passes each profile (22 µm window, which removes broad tissue
  structure such as villi or layers) and warns when its autocorrelation has a
  peak above 0.25 at a period of 40–600 µm.
- Molecules per z plane (or a z histogram for continuous z).
- The noise model: distances to the k-th nearest molecule with the fitted
  intracellular and background components, and the molecule-confidence
  histogram.

**Gene maps.** Density maps of the 12 genes whose spatial distribution differs
most from the overall molecule density: the chi-square of the gene counts in
bins of at least 16 µm against the total density, minus its expectation under
spatial randomness. This favours abundant genes that outline the tissue
architecture. Genes whose map correlates above 0.85 with a map already shown
are skipped. After `run`, maps of the share of each molecule cluster follow.

**Genes.** Frequencies of the most common genes split by confidence, and
(preview only) the gene-structure plot: a UMAP of the genes by their spatial
co-occurrence.

## Segmentation QC report

**Summary and warnings.** Cells (with at least `min_molecules_per_cell`
molecules), noise fraction, molecules per cell, cell area against the area
expected from the scale (π·scale²), assignment confidence, cell purity,
clusters, the number of cells with each [QC flag](output_files.md#qc-flags),
prior agreement, iterations. The automatic warnings are heuristics:

| Warning | Rule |
| --- | --- |
| Many noise molecules | > 30 % of molecules not assigned (problem above 50 %) |
| Scale may be off | median cell area < 0.33× or > 3× π·scale² |
| Merged cells? | > 10 % of cells larger than 4× π·scale² |
| Fragments? | > 20 % of cells smaller than ¼ π·scale² |
| Small cells | median molecules per cell < 1.5× `min_molecules_per_cell` |
| Unstable boundaries | median assignment confidence < 0.7, or > 20 % of assigned molecules below 0.5 |
| Admixture | median cell purity (`max_cluster_frac`) < 0.7 |
| Poor prior agreement | < 50 % of prior-labelled molecules agree (problem below 30 %) |
| Not converged | cell count changed > 5 % over the last 10 % of iterations |
| Local noise | > 10 % of the tissue bins have more than half of their molecules as noise |

**QC maps.** Heatmaps on a grid of max(25 µm, √(area / 20 000)) bins, where
area is that of the molecule bounding box: 25 µm up to 12.5 mm² (e.g.
3.5 × 3.5 mm), about 70 µm on a 10 × 10 mm slide. Hover a map for values. Colours are oriented so that
**yellow is the worse end**. Fraction maps always include a fixed range (noise
0–0.3, confidences and purity 0.5–0.6 to 1) so clean data stays dark; the
other maps span their 2nd–98th percentiles. Bins with few molecules are blank.

| Map | Definition |
| --- | --- |
| Noise fraction | share of the molecules not assigned to any cell |
| Assignment confidence | mean over assigned molecules of the share of the last iterations that agree with the final cell |
| Molecule confidence | mean confidence of the noise model |
| Cell purity | mean `max_cluster_frac` of the cells with centroids in the bin |
| Molecules per cell | median over cells with centroids in the bin |
| Cell density | cells per 10⁴ µm² |
| Cell area | median convex-hull area, µm² |
| Prior agreement | share of the prior-labelled molecules that are in the Baysor cell holding most of their prior cell (prior runs only) |
| Dominant cluster | most frequent cluster of the assigned molecules |

**Gallery.** Insets (same layers as in the dataset report) at the worst bin of
each map and at 4 random tissue spots, with a locator overview. Only bins with
at least half the median molecule count and tissue in all 8 neighbouring bins
are used, so tissue edges do not dominate. The worst spots show where to look,
not how common a problem is; use the maps for that.

**Distributions** of molecules per cell, cell area (with π·scale²), density,
elongation, purity, assignment and molecule confidence, and the noise model.

**Convergence.** Number of cells above each size threshold per iteration, the
relative change of the cell count between consecutive windows of 3 iterations
(cells are split every third iteration), and the molecule-clustering
convergence. The BMM loop does not record the fraction of molecules changing
cell per iteration unless `tol` is set, so it is not shown.

**NCV manifold.** UMAP of the anchor molecules of the NCV colour embedding,
coloured by NCV colour and by cluster.

## Stain images

Pass stain images (DAPI, membrane, …) to `run` or `preview`; they are used only
for the reports:

```bash
baysor run -p -m 30 -s 3.5 molecules.parquet \
  --image dapi=images/dapi.tif --image membrane=images/membrane.tif \
  --image-pixel-size 0.10895 --image-origin=-3108.92,-1357.02
```

- `--image NAME=PATH` (repeatable) names a TIFF file; `NAME` labels the layer.
- `--image-pixel-size` (required with images) is the size of an image pixel in
  the molecule coordinate units (micrometres).
- `--image-origin X,Y` gives the molecule coordinates of the image corner, so
  image pixel `(col, row)` covers x from `X + col · pixel_size` and y from
  `Y + row · pixel_size`. Default `0,0`. Write `--image-origin=-1,-2` when X is
  negative.

All images share the pixel size and the origin. In a config file:

```toml
[plotting]
image_pixel_size = 0.10895
image_origin_x = -3108.92
image_origin_y = -1357.02

[plotting.images]
dapi = "images/dapi.tif"
membrane = "images/membrane.tif"
```

`--image` replaces the images of the config; images in `[plotting.images]` are
shown in name order. Paths are checked before the run starts; a missing pixel
size or file is an error. A failure to read an image or to write a report
after the run is logged as an error; the segmentation outputs are kept and
`run` exits with code 3 (see [exit codes](checkpoints.md#exit-codes-and-partial-results)).
The checkpoint is kept as well, so the same command with `--resume` writes
the reports again without repeating the segmentation; the images may be
changed for it.

Reading: 8-, 16- and 32-bit integer or 32/64-bit float samples, any compression
libtiff supports, strip or tile layout, BigTIFF. Multi-page TIFFs are treated as
z-stacks and **max-projected** (pages of a different size, such as thumbnails
or pyramid levels, are skipped); several samples per pixel (RGB) are averaged.
The file is read once, row by row (or one row of tiles at a time), and
resampled on the fly into every report window: within a page each output pixel
is the mean of the image pixels inside it (the nearest pixel when the window is
finer than the image), then pages are combined by maximum. Memory is two float
buffers per window plus one image row, so a 474 MB stack is never loaded. The
display range of each stain is its 0.5th–99.8th percentile over the overview.
For multi-channel files, extract the channel first.

## Design choices

- **Orientation.** All views use the image convention: x to the right, y
  growing downwards, as in the stain TIFFs, napari and Xenium Explorer. (The
  cpp-0.9.0 plots had y growing upwards.)
- **3D data.** Molecules are projected onto x/y; cell outlines are the joined
  2D polygons (all z-layers of a cell). The mean-z layer and the z distribution
  show the third dimension. Stain stacks are max-projected.
- **Colours carry information.** Molecules are coloured by NCV colour or by
  cluster (noise grey), never by cell id. Maps use viridis; clusters use a
  fixed categorical palette shared by all views.
- **Rendering.** Molecules are drawn as small discs whose colours are averaged
  where they overlap. Integer accumulation makes every image identical for any
  thread count and molecule order.

## Size bound and cost

The report size depends on fixed pixel budgets, not on the number of
molecules:

| Element | Budget |
| --- | --- |
| Overview molecule layers (NCV, cluster) | ≤ 6 Mpx each, at ≥ 0.5 µm/px, longer side ≤ 8192 px, in 1024 px tiles |
| Overview stain layers | ≤ 4 Mpx each (JPEG) |
| Density / confidence / mean-z layers | ≤ 1 Mpx / ≤ 0.25 Mpx |
| Insets | 9 (dataset) + up to 12 (QC) × 640 × 640 px per layer |
| Gene and cluster maps | ≤ 40 000 bins each |
| QC maps | ≤ 20 000 bins each |

Measured on a shared, heavily loaded host with 4 threads:

- MERFISH mouse ileum, 0.6 × 1.0 mm, 820 k molecules, two 9-plane stain stacks
  of 474 MB: dataset report 15.9 MB, QC report 14.6 MB, built in 10 s (4 % of
  the `run`, about half of it reading the stacks); peak memory 0.78 GB against
  0.67 GB for cpp-0.9.0 `run --plot`. `preview`: 11.4 MB in 6 s.
- Xenium lung whole slide, 10.9 × 3.6 mm, 10.6 M molecules, no stains:
  `preview` report 16.0 MB in 9 s.

The budgets bound each report to about 25–30 MB on any slide: the overview
gets coarser (about 2.6 µm/px for the lung slide), the insets stay at full
resolution.

The inset side follows the tissue density (about 25 000 molecules per inset,
40–250 µm); the overview resolution is 0.5 µm/px unless the budget requires a
coarser one.
