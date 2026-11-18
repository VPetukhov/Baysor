# HTML reports

Baysor writes two browser reports:

| Report | Written by | Purpose |
| --- | --- | --- |
| Dataset report | `baysor preview` (`-o`, default `preview.html`); `baysor run --plot` (`dataset_report.html`) | Look at the dataset: what is in it, how the tissue looks, where the artifacts are. After `run` it also shows the cell outlines. |
| Segmentation QC report | `baysor run --plot` (`segmentation_report.html`) | Check the segmentation by eye and see where and why it is good or bad. |

Each report is **one self-contained HTML file**. Images are inlined as PNG
(molecules, maps) or JPEG (stain images), charts are inline SVG, and a small
inline script provides pan/zoom and layer switches.

Every figure, or set of figures drawn together (a grid of histograms, a map
viewer with its chips and thumbnails, an inset gallery, the three convergence
charts), is a figure block in the same form and order:

1. **How to read**, at most three short sentences in one pattern everywhere:
   what one mark, pixel, line or bar is; what a good result looks like; what a
   bad pattern means and what to check.
2. A smaller grey **note** with the facts of that figure: definitions,
   bandwidths, thresholds, colour ranges, the numbers of this run, orientation,
   and how its windows were chosen. No fact is repeated elsewhere.
3. A one-line **Controls** hint where the figure is interactive (tap or hover
   for values, drag to zoom, click an inset, chips switch maps).

A figure appears once: when a view belongs to both reports, the dataset report
links to the one copy in the QC report. The control rows of the viewers stick to
the top only while their own figure is on screen, so they never cover the next
section. The convergence charts and
the density profiles have crosshair tooltips and an x-axis zoom (see the
*Convergence* section of the [segmentation QC report](#segmentation-qc-report)).
Nothing is loaded from the network, so the reports
work offline, on air-gapped clusters and as e-mail attachments. Open them in any
current browser.

## Dataset report

**Summary** (folded by default: the heading shows the number of warnings and problems; tap or follow the *Summary* link to expand). Molecules, genes, extent, tissue area and density, z range,
noise level of the molecule-confidence model, stain images and the command.
Cells are given twice, with what each number counts: the cells with at least
`min_molecules_per_cell` molecules, which the QC report uses for its maps,
distributions and warnings, and every row of
[`segmentation_cell_stats.csv`](output_files.md#segmentation_cell_statscsv),
including the smaller fragments below the threshold (the count matrix, the Loom
file and `cells.parquet` hold the same cells). For example: "17,648 cells with
≥ 50 molecules" and "33,439 rows in `segmentation_cell_stats.csv` … including
15,791 smaller fragments".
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
- *Cell outlines* (after `run`): the cell boundaries of the run in the
  `[plotting] polygon_style` of the run, as one raster layer at the resolution
  of the view — not one SVG path per cell, so a slide with a million cells
  stays fast. The toggle is off by default when cells are only a few pixels
  wide at this resolution (then the million rings would just tint the tissue)
  and outlines are not drawn at all below three pixels per cell. On a dark
  stain background the lines are drawn white.

Red numbered boxes mark the insets; click a box to jump to its inset.

A link to a section (`dataset_report.html#ds-insets`, `#ds-artifacts`,
`#ds-genes`, …) opens that section: the page paints first and then scrolls to
the section below the sticky header, so a big report never shows a blank page
while its images are decoded. The same holds for the section links in the
header and for the inset links.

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
  peak above 0.25 at a period of 40–600 µm. Hover or tap a profile for the
  density at a position, and drag (or pinch) to zoom into a seam: the y axis
  rescales to the zoomed range.
- Molecules per z plane (or a z histogram for continuous z).
- The noise model (distances to the k-th nearest molecule with the fitted
  intracellular and background components) and the molecule-confidence
  histogram, in `baysor preview` only. A run shows them once, in the
  *Confidence* subsection of the QC report, and this section links there
  instead of repeating them.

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
one pan/zoom map viewer with the same *cell outlines* toggle as the dataset
report; radio chips or the thumbnails below switch the map,
tap or hover reads the value and its support (molecules or effective cells in
the kernel) back from the image, and the gallery spots are marked with numbered
red boxes: box *n* is inset *n* of the Gallery, and clicking a box jumps to it.
Colours are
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

**Distributions**, in two parts:

- *Cell statistics* (cells with at least `min_molecules_per_cell` molecules):
  molecules per cell, cell area (with π·scale²), density, elongation and purity.
- *Confidence* (molecules): assignment confidence of the assigned molecules,
  molecule confidence of the noise model, and the noise-model fit. In a run this
  is the only copy of the last two: the dataset report links here.

**Gallery.** Insets (same layers as in the dataset report) at the worst pixel
of each map and at 4 random tissue spots. The spots are located on the QC maps
above (the numbered boxes; click one to come here), so there is no separate,
coarser locator overview: it repeated the dataset report's overview at a lower
resolution and its only extra, the spot markers, the QC maps already show. An
inset window centred near the data edge is shifted inward so that it stays
inside the molecule bounding box, like the dataset insets, instead of reaching
past the map stage. Only
supported tissue pixels with at least half the median tissue molecule density
and at least 90 % tissue within half an inset around them are used, so tissue
edges do not dominate. The worst spots show where to look,
not how common a problem is; use the maps for that.

**Convergence.** Number of cells above each size threshold per iteration, the
relative change of the cell count between consecutive windows of 3 iterations
(cells are split every third iteration), and the molecule-clustering
convergence. A short summary above the charts repeats the end-of-run stability
statistics: the per-iteration reassignment (sampling noise, averaged over whole
3-iteration split periods) and the cell-count drift over the last 100
iterations. The BMM loop is stochastic and has a dataset-specific change floor,
so a non-zero reassignment is expected and does not mean the result is wrong.

All three charts are interactive: hover with a mouse (or tap on a phone) for a
crosshair at the nearest iteration and a tooltip with the value of every series,
formatted like the axis. Drag a horizontal range — or scroll, pinch with two
fingers, or use the `+` / `−` buttons — to zoom the x axis; the y axis rescales
to the data in the range, so the small changes of the late iterations become
readable, and the ticks are redrawn for the new range. `reset` (also a
double-click or a double-tap) restores the full range. Each chart zooms on its
own, tooltips keep working while zoomed, and the charts are plain SVG, so they
still render with JavaScript switched off.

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
scrolling, controls of at least 40 px for touch). The How to read paragraphs
keep their form and the same readable size; the control rows of the viewers do
not stick on a phone, they scroll with their figure. All viewers use Pointer
Events: one finger pans, two fingers pinch-zoom, a double tap resets, a tap
shows the value under the finger (and the title of chart bars). Large viewer
layers are decoded only while shown; other images load lazily.

## Design choices

- **Orientation.** All views use the image convention: x to the right, y
  growing downwards, as in the stain TIFFs, napari and Xenium Explorer. (The
  cpp-0.9.0 plots had y growing upwards.)
- **3D data.** Molecules are projected onto x/y. Cell outlines are the 2D
  boundary estimate of the projected molecules with the run's assignment,
  computed by the report exactly as for a 2D run (one outline per cell, in
  the run's `polygon_style`). The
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
| Cell outlines (overview and map views) | one palette PNG per view at the view's resolution, not per cell |
| Interactive line charts | the plotted points as JSON: 17.5 KB at 500 iterations (tooltip and zoom), plus 12.5 KB of script shared by the page |

Measured on a shared, heavily loaded host with 4 threads:

- MERFISH mouse ileum, 0.6 × 1.0 mm, 820 k molecules, two 9-plane stain stacks
  of 474 MB: dataset report 16.6 MB, QC report 16.7 MB, built in 8.5 s (6 % of
  the `run`, a third of it reading the stacks); peak memory 0.79 GB against
  0.67 GB for cpp-0.9.0 `run --plot`. `preview`: 13.0 MB in 6.5 s.
- Xenium lung whole slide, 10.9 × 3.6 mm, 10.6 M molecules, no stains:
  `preview` report 18.0 MB in 12 s.
- Xenium pancreas crop, 2.0 × 2.0 mm, 2.0 M molecules, 33 439 cells, two
  stain images: dataset report 35.9 MB, QC report 15.5 MB (51.4 MB together),
  built in 19.2 s of a 4.7-minute run. The QC report was 24.5 MB before the
  Gallery locator was removed; the inward shift of inset windows at the data
  edge costs about 0.1 MB of it. The cell outlines of the overview
  (2450 × 2450 px) and of the map views add 1.8 MB to the dataset report
  (+5 %: 34.2 → 35.9 MB); building them (raster and PNG) takes about 0.6 s.
  The outlines are embedded even when the toggle starts off, which costs the
  PNG but not the build.

The budgets bound the reports to about 16–36 MB on any slide: the overview
gets coarser (about 2.6 µm/px for the lung slide), the insets stay at full
resolution. Removing the gallery locator took 1.9 MB off the QC report of the
quick Xenium lung run (7.90 → 5.95 MB); the inward shift of inset windows that
would reach past the data edge adds 0.96 MB back on such a small field
(6.91 MB), because those windows now show tissue instead of empty margin. The
interactive charts add about 33 KB to a 500-iteration QC report and 21 KB to the
dataset report; the static SVG stays in the file, so the charts render without
JavaScript.

The inset side follows the tissue density (about 25 000 molecules per inset,
40–250 µm); the overview resolution is 0.5 µm/px unless the budget requires a
coarser one.
