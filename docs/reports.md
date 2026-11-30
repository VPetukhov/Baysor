# HTML reports

Baysor writes two browser reports:

| Report | Written by | Purpose |
| --- | --- | --- |
| Dataset report | `baysor preview` (`-o`, default `preview.html`); `baysor run --plot` (`dataset_report.html`) | Look at the dataset: what is in it, how the tissue looks, where the artifacts are. After `run` it also shows the cell outlines. |
| Segmentation QC report | `baysor run --plot` (`segmentation_report.html`) | Check the segmentation by eye and see where and why it is good or bad. |

When a run is [split into tissue pieces](resources.md#split-runs) and no
piece is cut into chunks, each component gets both reports in
`components/<id>/`. A piece that is cut into chunks (and every piece of a
partly chunked run) has no per-piece reports: the top-level pair covers the
whole run.

- **A piece cut into chunks.** The top-level `dataset_report.html` and
  `segmentation_report.html` are the run's complete reports (the same sections
  as a monolith's), built from the per-chunk summaries: the sampled molecules,
  the pieces' exact cell tables and the chunks' outlines.
  They include a *Split run* section with the schematic of the tissue pieces
  and chunks (also `components.png`), a table of the pieces and chunks, the
  shared or independent parameters, the memory limit and the report sample.
  The report stage holds the bounded sample of the molecules, the merged cell
  table and each chunk's compact outline sidecar, never a whole piece, so it
  stays within the run's memory limit.
- **Pieces that are not chunked.** Each piece's own reports stay in
  `components/<id>/`, and the top-level `segmentation_report.html` and
  `dataset_report.html` are the same small overview: the map of the components
  with their ids (as `components.png`), a table of the components (molecules,
  genes, cells, the range of their merged cell names, scale, iterations, time)
  and links to each component's reports. It does not load the molecules, so it
  costs nothing on a whole slide.

### Chunked runs {#chunked-runs}

A chunked run writes one report summary per chunk (`chunk-<id>.report`) next
to its scratch results: a deterministic sample of its core molecules, its
exact counters, its convergence trace and the outlines of the cells it keeps
(as a compact sidecar, not GeoJSON). The report stage merges the summaries
and reads the pieces' merged cell-stats tables. A one-chunk piece keeps every
molecule, so its reports are the monolith's apart from the split section and
the command; a piece cut into several chunks keeps at most about 6 million
molecules in the report sample (one in `ceil(molecules / cap)`, where `cap` is
6 M or the smaller value derived from `--memory-limit`), and the maps and
displayed molecule counts are weighted to the full run. The sample is a reporting device only: the outputs,
the cell statistics, the QC maps over cells and every count are exact.

The convergence charts show one trace per chunk; the *Number of cells* chart
plots the sum of the chunks' cell counts at each iteration. The per-iteration
reassignment and the cell drift are averages over the chunk runs weighted by
their core molecules, and the auto-stop line reports the last plateau or says
that a chunk hit the cap. This is a summary of the chunks' independent loops,
not a monolith trace. The NCV manifold uses the shared NCV anchors' embedding;
the anchors that fall in the report sample are drawn.

The stage's peak RSS is logged separately (`Report stage peak RSS`): the
kernel's high-water mark is reset after the finalisation, so the line measures
the report itself rather than the run's earlier peaks.

The pixel budgets of the [size bound](#size-bound-and-cost) and the mobile
layout are unchanged: the chunk summaries add counters and a sample of rows,
not another set of rasters.

Each report is **one self-contained HTML file**. Images are inlined as PNG
(molecules, maps) or JPEG (stain images), charts are inline SVG, and a small
inline script provides pan/zoom and layer switches. Nothing is loaded from the
network, so the reports work offline, on air-gapped clusters and as e-mail
attachments. Open them in any current browser.

## Dataset report

**Summary** (folded by default: the heading shows the number of warnings and problems; tap or follow the *Summary* link to expand). Molecules, genes, extent, tissue area and density, z range,
noise level of the molecule-confidence model, stain images and the command.
Automatic warnings flag a high noise level, one gene dominating the panel,
periodic density stripes (tile seams, see below) and stain images that do not
cover the molecules (wrong pixel size or origin).

**Overview.** The whole dataset in a pan/zoom viewer (drag to pan, pinch or
scroll to zoom, double-tap to reset; double-click zooms in with a mouse).
Layers:

- *NCV colour*: molecules coloured by the composition of their neighbourhood
  (neighbourhood composition vectors, NCVs). Similar colours mean similar local
  gene composition, so tissue domains and cell types show up as colour regions.
- *cluster* (after `run`): molecule clusters of the segmentation prior; noise
  molecules are left out.
- *density*: kernel density of the molecules, per µm² (see [Maps](#maps)).
- *confidence*: kernel mean of the molecule confidence of the noise model
  (yellow = likely background).
- *mean z* (3D data): kernel mean of z; a gradient reveals a tilted or uneven
  section.

Tap (or hover) the density, confidence or mean-z layer for its value and the
number of molecules in the kernel.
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
are skipped. The maps are kernel densities with the cell-scale bandwidth
h_cell (genes are expressed per cell, and single-cell resolution turns rare
genes into dots), shown in a map viewer with thumbnails; tap a thumbnail to
switch genes and the map for the density. After `run`, the kernel share of
each molecule cluster among the assigned molecules follows (bandwidth h_mol).

**Genes.** Frequencies of the most common genes split by confidence, and
(preview only) the gene-structure plot: a UMAP of the genes by their spatial
co-occurrence.

## Segmentation QC report

**Summary and warnings** (folded by default, with the warning count on the heading line). Cells (with at least `min_molecules_per_cell`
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
| Not converged | cell count changed > 5 % over the last 100 iterations (or the last 10 % of iterations when the run's stability statistics are unavailable) |
| Local noise | > 10 % of the supported tissue area has more than half of its molecules as noise |

**QC maps.** Smooth kernel estimates on a fine raster (see [Maps](#maps)) in
one pan/zoom map viewer: radio chips or the thumbnails below switch the map,
tap or hover reads the value and its support (molecules or effective cells in
the kernel) back from the image, and the gallery spots are marked. Colours are
oriented so that **yellow is the worse end**. Fraction maps always include a
fixed range (noise 0–0.3, confidences and purity 0.5–0.6 to 1) so clean data
stays dark; the other maps span the 2nd–98th percentiles of their supported
pixels. Transparent: outside tissue; grey: too little support.

| Map | Definition |
| --- | --- |
| Noise fraction | molecule map: kernel share of the molecules not assigned to any cell |
| Assignment confidence | molecule map over assigned molecules: share of the last iterations that agree with the final cell |
| Molecule confidence | molecule map: confidence of the noise model |
| Cell purity | cell map: kernel-weighted mean `max_cluster_frac` over cell centroids |
| Molecules per cell | cell map: kernel-weighted mean |
| Cell density | kernel density of the cell centroids, per 10⁴ µm² |
| Cell area | cell map: kernel-weighted mean convex-hull area, µm² |
| Prior agreement | molecule map over prior-labelled molecules: share in the Baysor cell holding most of their prior cell (prior runs only) |
| Dominant cluster | arg max over clusters of the kernel share among the assigned molecules |

**Gallery.** Insets (same layers as in the dataset report) at the worst pixel
of each map and at 4 random tissue spots, with a locator overview. Only
supported tissue pixels with at least half the median tissue molecule density
and at least 90 % tissue within half an inset around them are used, so tissue
edges do not dominate. The worst spots show where to look,
not how common a problem is; use the maps for that.

**Distributions** of molecules per cell, cell area (with π·scale²), density,
elongation, purity, assignment and molecule confidence, and the noise model.

**Convergence.** Number of cells above each size threshold per iteration, the
relative change of the cell count between consecutive windows of 3 iterations
(cells are split every third iteration), and the molecule-clustering
convergence. A short summary above the charts repeats the end-of-run stability
statistics: the per-iteration reassignment (sampling noise, averaged over whole
3-iteration split periods) and the cell-count drift over the last 100
iterations. The BMM loop is stochastic and has a dataset-specific change floor,
so a non-zero reassignment is expected and does not mean the result is wrong.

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

All images share the pixel size and the origin. Images are given only with
`--image`: there is no config section for them. They are shown in the order of
the `--image` flags. The registration values can also come from a config file:

```toml
[plotting]
image_pixel_size = 0.10895
image_origin_x = -3108.92
image_origin_y = -1357.02
```

The params dump records the same `[plotting]` keys when a run has images, so a
resumed run keeps the registration.

Paths are checked before the run starts; a missing pixel size or file is an
error. A failure to read an image or to write a report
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

## Maps

All spatial maps of the reports (QC maps, the density / confidence / mean-z
layers, gene and cluster maps) are Gaussian kernel estimates on a raster whose
pixel size is set by the bandwidth, not by a bin size.

**Estimators.** With K_h the Gaussian of standard deviation h (normalised to
integrate to 1):

- molecule-level quantities (noise, confidences, prior agreement, cluster
  shares) are ratios of kernel sums, Σ w_i K_h(x − x_i) / Σ K_h(x − x_i);
- densities (molecules, cell centroids, genes) are kernel density estimates
  Σ K_h(x − x_i), per µm²;
- cell-level quantities (purity, molecules per cell, area) are kernel-weighted
  means over the centroids of the cells with at least `min_molecules_per_cell`
  molecules.

Points are splatted bilinearly onto the raster and blurred with a separable
Gaussian (three box filters), so a map costs O(pixels) for any number of
molecules, and is identical for any thread count. The raster covers the
molecules plus 3 h_cell, so no kernel mass is lost at the data edge.

**Support.** Each pixel has an effective number of points in the kernel,
n_eff = (Σ K)² / Σ K², computed exactly from a second blur (K_h² is a Gaussian
of width h/√2 divided by 4πh²); for a uniform density ρ, n_eff = 4πh²ρ. The
read-out shows it next to the value.

**Bandwidths.**

- Molecule maps: h_mol = the cell scale (radius) of the run — per-molecule
  quantities have no meaningful structure below one cell. Without a run
  (`preview`), h_mol is the radius of a disc holding `min_molecules_per_cell`
  molecules at the median tissue density.
- Cell maps: h_cell such that n_eff = 4π h_cell² λ = 10 cells at the mean cell
  density λ of the tissue, i.e. about two cell radii. This trades resolution
  for a standard error of about 1/√10 of the cell-to-cell spread. Without
  cells (`preview`), h_cell = 2 h_mol (one cell diameter).

**Pixel.** h_mol / 2 — the Gaussian has negligible power above 1/(2h), so this
samples it at the Nyquist rate. A layer is limited to 2 Mpx (gene and cluster
maps to 1 Mpx); when the budget needs larger pixels, h is raised to 2 px so the
map does not alias. Maps are stored as 8-bit palette PNGs whose palette index
encodes the value (254 levels between the colour-bar limits), which keeps
smooth maps at 0.2–0.4 bytes per pixel and lets the page read values back.

**Masks.** Outside tissue (transparent): molecule density below 10 % of its
90th percentile, or fewer than 10 molecules in the kernel. Too little support
(grey): fewer than 10 molecules (molecule maps over a subset, e.g. assigned
molecules) or fewer than 3 effective cells (cell maps) in the kernel.

| Dataset | h_mol | h_cell | Pixel | QC raster |
| --- | --- | --- | --- | --- |
| MERFISH ileum `run` (scale 3.49 µm, 0.0157 cells/µm²) | 3.49 µm | 7.13 µm | 1.75 µm | 376 × 612 px |
| MERFISH ileum `preview` (m = 30) | 2.28 µm | 4.56 µm | 1.14 µm | 561 × 923 px |
| Xenium lung whole slide `preview` (10.9 × 3.6 mm) | 8.98 µm (data: 4.93 µm, raised by the budget) | 17.95 µm | 4.49 µm | 2436 × 822 px |

The hard-binned maps of the first version had 25 µm bins (25 × 41 bins on the
ileum).

## Viewing on phones

The reports adapt to narrow screens (fluid grids, no horizontal page
scrolling, controls of at least 40 px for touch). All viewers use Pointer
Events: one finger pans, two fingers pinch-zoom, a double tap resets, a tap
shows the value under the finger (and the title of chart bars). Large viewer
layers are decoded only while shown; other images load lazily.

## Design choices

- **Orientation.** All views use the image convention: x to the right, y
  growing downwards, as in the stain TIFFs, napari and Xenium Explorer. (The
  cpp-0.9.0 plots had y growing upwards.)
- **3D data.** Molecules are projected onto x/y. Cell outlines are the 2D
  boundary estimate of the projected molecules with the run's assignment,
  computed by the report exactly as for a 2D run (one outline per cell). The
  per-layer polygons of `segmentation_polygons_3d.json` are never drawn: a
  dense z-stack would otherwise show one outline per layer on top of each
  other. The mean-z layer and the z distribution show the third dimension.
  Stain stacks are max-projected.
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
| Insets | 9 (dataset) + up to 12 (QC) × 640 × 640 px per layer |
| Map layers (QC maps, density / confidence / mean z) | ≤ 2 Mpx each, palette PNG, 1024 px tiles |
| Gene and cluster maps | ≤ 1 Mpx each |

Measured on a shared, heavily loaded host with 4 threads:

- MERFISH mouse ileum, 0.6 × 1.0 mm, 820 k molecules, two 9-plane stain stacks
  of 474 MB: dataset report 16.6 MB, QC report 16.7 MB, built in 8.5 s (6 % of
  the `run`, a third of it reading the stacks); peak memory 0.79 GB against
  0.67 GB for cpp-0.9.0 `run --plot`. `preview`: 13.0 MB in 6.5 s.
- Xenium lung whole slide, 10.9 × 3.6 mm, 10.6 M molecules, no stains:
  `preview` report 18.0 MB in 12 s.

The budgets bound each report to about 25–30 MB on any slide: the overview
gets coarser (about 2.6 µm/px for the lung slide), the insets stay at full
resolution.

The inset side follows the tissue density (about 25 000 molecules per inset,
40–250 µm); the overview resolution is 0.5 µm/px unless the budget requires a
coarser one.
