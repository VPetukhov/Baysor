# HTML report

`baysor run -p` (or `--plot`) writes **one `report.html`**, with three tabs:
**Segmentation Statistics**, **Dataset Report**, **QC maps**, in that order.
`baysor preview` uses the same layout and keeps its `-o` filename (default
`preview.html`); tabs and sections that need a segmentation are absent.

The report is self-contained and works offline: PNG molecule/map images,
JPEG stains, SVG charts and the viewer scripts are all inline. Nothing is
loaded from the network. Identical image payloads, such as the outlines shared
by gene and cluster maps or molecule-support images shared by viewers, are
embedded once. Thumbnails and different-resolution views are distinct images.

Every run writes one `report.html` for the whole run. It has the three tabs
and sections below, plus a *Split run* section (sections, chunks and shared
parameters) when the run has more than one section or a section has more than one
chunk; a single one-chunk section has no *Split run* section or nav link. There
are no per-section reports or `sections/<id>/` directories. A multi-section or
multi-chunk run may keep a sample of the molecules in the report when the run
exceeds the report memory cap; the dataset insets then read the run's one
merged molecule table to draw every molecule in their windows.

### Layout

The sticky header keeps all tabs visible, including on a 390 px phone. The
active tab is highlighted; clicking another tab hides the previous one.
**Segmentation Statistics opens first.** Links below the tabs jump to the
sections of the active tab.

One merged **Summary** sits under the title and the tabs, available in every tab and **folded
by default**. Its heading shows the total warning/problem counts. Every other
section and subsection is also foldable, but **open by default**. Fold state
belongs to each section and is kept when switching tabs. Opening a section or
tab re-fits its viewers; interactive charts remain usable after being hidden.

A link such as `report.html#qc-conf`, `#ds-insets`, `#ds-artifacts` or
`#qc-manifold` selects the containing tab, opens the section and its parents,
and scrolls below the header. The page paints before scrolling, avoiding a
blank first paint while large images decode. The tab anchors are `#tab-stats`,
`#tab-dataset` and `#tab-qc`.

Every figure or figure set has, in this order:

1. **How to read**: three short sentences explaining one mark, a good pattern,
   and a bad pattern and what to check.
2. A grey **note** with the definitions, thresholds, bandwidths and run facts.
3. A one-line **Controls** hint for interactive figures.

Each figure appears once. Viewer control rows stick only within their own
figure on desktop, never over the next section. On phones they scroll with
it. Viewers support one-finger pan, two-finger pinch, double-tap reset and
tap/hover read-outs; desktop also supports wheel zoom. Touch controls are at
least 40 px. The page has no horizontal scrolling.

### Chunked runs {#chunked-runs}

A chunked run writes one report summary per chunk next to its scratch
results: a deterministic sample of its core molecules, its exact counters, its
convergence trace, its per-gene NCV sums (added up for the whole-section
manifold) and the outlines of the cells it keeps (as a compact sidecar, not
GeoJSON). The report stage merges the summaries and reads the cells of every
section from the finalisation's `.cells` fragments — the exact doubles, never the
6-significant-digit CSV (so a multi-chunk report's cell-level charts may differ
from an older Baysor's in the last digits only). A multi-section or
multi-chunk run keeps at most about 6 million molecules in the report sample
(one in `ceil(molecules / cap)`, where `cap` is 6 M or the smaller value
derived from `--memory-limit`, never below 500,000), and the maps and
displayed molecule counts are weighted to the full run. A run with one section
and one chunk is not capped at 6 million: its report is sampled only when the
report model's memory budget (its fixed block, per-cell cost and per-sample-row
cost against `--memory-limit`) requires it, with the same 500,000 floor;
on a default 6 GiB limit a one-chunk 2D report is therefore written in full
up to the model's allowance. When the whole run fits the cap every molecule is
kept, and a single one-chunk section's report equals the full one apart from the
recorded command line. The dataset
insets are the exception: once the windows are chosen from the sample, the
report reads the windows' rows from the run's molecule table (Parquet row
groups whose x/y statistics meet a window; with CSV output, the chunk store)
and keeps every molecule inside (at most 400 000 per window; a denser window
says "N of M molecules drawn" in its caption), so an inset never shows a sparse
stand-in for a dense window. The extra rows are bounded per window and do not
grow with the run. The sample is a reporting device only: the outputs, the
cell statistics, the QC maps over cells and every count are exact.

The *Split run* section (present for a run with more than one section or more
than one chunk) at the end of the Dataset Report tab shows the schematic of
the tissue sections and chunks (also `sections.png`, with the section and chunk
ids when a section has more than one chunk), a table of the sections and chunks,
the shared parameters, the memory limit and the report sample, and the chunk
planner's notes.

The **Number of cells** convergence chart shows one trace per chunk: it plots
the sum of the chunks' cell counts at each iteration. The per-iteration
reassignment and the cell drift are averages over the chunk runs weighted by
their core molecules, and the auto-stop line reports the last plateau or says
that a chunk hit the cap. The **molecule clustering** chart is the shared MRF
fit's own per-iteration share of molecules above the stop tolerance: the same
0.1 % / 21-iteration rule and caption as an unsampled report, not a per-chunk
summary.

The **NCV manifold** covers the whole section: each chunk adds its core
molecules' projected NCV vectors to a per-gene sum during the colour pass, and
the report averages them per gene. A chunk boundary therefore cannot drop a
gene; the caption counts the genes without molecules. A multi-section run has one
manifold, and it is the one of the section with the most molecules — as are the
noise model and the convergence chart, which are section-wide fits. The *Split
run* section names that section ("Charts from").

The stage's peak RSS is logged separately (`Report stage peak RSS`): the
kernel's high-water mark is reset after the finalisation, so the line measures
the report itself rather than the run's earlier peaks.

The pixel budgets of the [size bound](#size-bound-and-cost) and the mobile
layout are unchanged: the chunk summaries add counters and a sample of rows,
not another set of rasters.

## Summary

The Summary combines the dataset and segmentation facts without repeated rows:
input, molecules, genes, extent, tissue area and density, z range, stains,
command, map/overview resolutions, cells, cell statistics, confidences, purity,
clusters, QC flags, prior agreement, scale and iterations where available.

The cell counts distinguish cells with at least `min_molecules_per_cell`
molecules (used by the warnings, maps and distributions) from **every row** of
[`segmentation_cell_stats.csv`](output_files.md#segmentation_cell_statscsv),
including smaller fragments. The count matrix, Loom and `cells.parquet` hold
those same final cells. Noise has two separately labelled rows:

- **Noise (not assigned to cells)**: the segmentation's unassigned molecules.
- **Noise (molecule confidence model)**: expected background before segmentation,
  and the fraction with confidence below 0.01.

All automatic warnings are collected here. They are heuristics, not a verdict:

| Warning | Rule |
| --- | --- |
| Many noise molecules | > 30% unassigned (problem above 50%) |
| Expected background | noise model expects > 30% background (problem above 50%) |
| Dominant gene | one gene makes up > 25% of molecules |
| Periodic density | high-passed x/y autocorrelation > 0.25 at 40–600 µm |
| Stain coverage | stain covers < 80% of the molecule bounding box (problem below 20%) |
| Scale may be off | median area < 0.33× or > 3× π·scale² |
| Merged cells? | > 10% of cells larger than 4× π·scale² |
| Fragments? | > 20% of cells smaller than ¼ π·scale² |
| Small cells | median molecules per cell < 1.5× `min_molecules_per_cell` |
| Unstable boundaries | median assignment confidence < 0.7, or > 20% of assigned molecules below 0.5 |
| Admixture | median purity (`max_cluster_frac`) < 0.7 |
| Poor prior agreement | < 50% of prior-labelled molecules agree (problem below 30%) |
| Cell-count drift | > 5% over the last 100 iterations (only when the run has stability statistics) |
| Local noise | > 10% of supported tissue area has more than half its molecules unassigned |

## Segmentation Statistics

### Distributions

**Cell statistics**: molecules per cell, convex-hull cell area (with the
π·scale² marker), density, elongation and purity, over cells above the minimum
molecule threshold. Long tails are cut at the 99.5th percentile.

**Confidence**: assignment confidence over assigned molecules, molecule
confidence over all molecules (logarithmic y axes), and the noise-model fit.
The fit shows k-th-neighbour distances with intracellular/background components;
molecule confidence is the probability of the intracellular component.
Assignment confidence is the share of the last iterations agreeing with the
final cell.

Preview has the noise-model fit and molecule-confidence histogram here, but no
cell statistics or assignment confidence.

### Convergence

Three interactive charts: cell counts above each size threshold per iteration,
relative count change between consecutive windows of 3 iterations (cells split
every third iteration), and molecule-clustering convergence. The clustering
chart plots the share of molecules whose confidence-weighted probability
changed by at least the stop tolerance (0.01) on a logarithmic axis. The red
line is the 0.1 % threshold, the shaded band is the last 21 iterations, and the
caption says why the run stopped; when the stop rule did not fire, it says
whether and when the quantile criterion was met.
The old "max probability difference" and "molecules changed above 1e-7" lines
are gone: the first is dominated by a few molecules and the second sits near
100 % from floating-point noise. The note gives end-of-run reassignment
(sampling noise, averaged over whole split periods) and count drift over the
last 100 iterations. The BMM loop is stochastic: a non-zero reassignment floor
is expected and does not mean the result is wrong.

Hover or tap for a crosshair and every series' value. Drag a horizontal range,
scroll, pinch, or use `+` / `−` to zoom x; y rescales to that range and ticks
are redrawn. Reset, double-click or double-tap restores the full range. Charts
zoom independently and remain plain SVG without JavaScript. Preview has no
convergence section.

### Artifacts

- **Density along x and y**: interactive profiles in 2 µm bins, per µm² of
  tissue. Repeating sharp dips/peaks suggest tile or field-of-view seams. The
  warning uses high-passed profiles (22 µm window removes broad tissue
  structure), autocorrelation above 0.25 and periods 40–600 µm. Hover/tap for
  values; zoom x to inspect a seam, with y rescaled to the range.
- **Molecules per z plane** for 3D data, or a histogram for continuous z.

## Dataset Report

### Overview

The whole-tissue pan/zoom viewer, with switchable layers:

- **NCV colour**: molecules coloured by neighbourhood gene composition, not
  cell id; similar colours mean similar local composition.
- **cluster** (run): molecule clusters, excluding unassigned molecules.
- **density**: Gaussian kernel molecule density per µm².
- **confidence**: kernel mean noise-model confidence, yellow = background.
- **mean z** (3D): a gradient reveals a tilted or uneven section.
- **Stain**: each supplied stain, or an additive colour composite (*all*), below
  molecules. The opacity slider fades the molecules.
- **Cell outlines** (run): the run's `[plotting] polygon_style`, as one raster at
  viewer resolution, not one SVG path per cell. The toggle starts off if cells
  are only a few pixels wide; outlines are omitted below three pixels per
  cell. Lines turn white on a dark stain background.

Density, confidence and mean-z layers support tap/hover value and kernel-support
read-outs. Red numbered boxes link to the dataset Insets immediately below.

**Insets** is a foldable subsection of Overview: full-resolution tissue windows
(default 9), with NCV/cluster molecules (unassigned grey; a grey molecule layer
when the run has neither colours nor clusters), cell outlines and
switchable stain backgrounds. Click an inset to open a zoomable lightbox.
Overlapping candidate tissue windows are grouped by k-means on composition
(NCV colours, or clusters/genes if absent) and position; the most typical window
of each group is shown, largest groups first. Edge windows shift inward to stay
inside the data. Captions give the group's share of tissue windows, molecule
count, unassigned fraction, enriched genes and main clusters. The molecule
count is what the inset draws: an unsampled report draws every molecule of the
window, and a sampled report reads the window's molecules from the run's table
again (at most 400 000 per window; the caption then says "N of M molecules
drawn").

### Molecule clusters

Kernel-share maps, one per molecule cluster among assigned molecules, with
chips and thumbnails. Bandwidth is h_mol. These show the share, whereas
*Dominant cluster* in QC maps shows the winner at each position.

### Genes and Gene maps

In order:

1. Gene frequency bars: the most common 60 genes, split by molecule confidence
   ≥ 0.5 and below.
2. Gene-map viewer: densities of up to 12 spatially structured genes, with chips
   and thumbnails. Genes rank by chi-square in bins ≥ 16 µm against total
   molecule density, minus its spatial-randomness expectation; maps correlated
   above 0.85 with an already chosen map are skipped. Bandwidth is h_cell.
3. Gene-structure UMAP where available (preview): genes placed by spatial
   co-occurrence, with log-count marker sizes.

### NCV manifold

One dot per **gene**, placed in the same UMAP as the anchors of the NCV colour
embedding. A gene's position is the kNN-weighted average of the anchor UMAP
coordinates for the mean projected NCV vector of its molecules; its NCV colour
comes from that mean through the same LAB normalization as the molecules. The
second view colours the same dots by the cluster where the gene is most
enriched (the largest MRF profile entry, or the gene's most frequent molecule
cluster for graph clustering). Hover or tap a dot for the gene name, molecule
count and cluster. The canvas zooms with the wheel or a pinch, pans by
dragging, and has a reset button; it works offline and draws no external
resources. Genes without molecules after the input filters are left out and
counted in the caption. Dot radius is `r0 × sqrt(zoom)`, capped at 12 screen
pixels, where `r0 = clamp(60 / sqrt(number of genes), 0.75, 6.5)` and `zoom` is
relative to the fitted view. A few hundred genes therefore get clearly visible
dots, an 18 k panel stays compact at the full view, and dots grow when zooming
in without merging neighbouring genes. This figure lives here, not in QC maps.
It needs the UMAP of the `full` [NCV colours](#ncv-colours): with the default
`--ncv-method fast` the section only says that the manifold is available with
`--ncv-method full`. A chunked section has it with `--ncv-method full` only (the
chunked sections use the selected `--ncv-method`, `fast` by default).

## QC maps

One pan/zoom map viewer with radio chips, thumbnails, support read-outs and the
cell-outline toggle. Use the Overview tab to inspect molecules, stains and
cell outlines.

Yellow is the worse end. Fraction maps always include fixed ranges (noise
0–0.3, confidences and purity 0.5–0.6 to 1); other maps span the 2nd–98th
percentiles of supported pixels. Transparent means outside tissue, grey means
too little support.

| Map | Definition |
| --- | --- |
| Noise fraction | kernel share of molecules not assigned to a cell |
| Assignment confidence | kernel mean over assigned molecules of agreement with the final cell over the last iterations |
| Molecule confidence | kernel mean confidence of the noise model |
| Cell purity | kernel-weighted mean `max_cluster_frac` over cell centroids |
| Molecules per cell | kernel-weighted mean |
| Cell density | centroid kernel density per 10⁴ µm² |
| Cell area | kernel-weighted mean convex-hull area, µm² |
| Prior agreement | share of prior-labelled molecules in the Baysor cell holding most of their prior cell (prior runs only) |
| Dominant cluster | arg max of cluster kernel shares among assigned molecules |

## NCV colours

The *NCV colour* of a molecule (the `ncv_color` column of the molecule table
and the NCV layers of the report) summarises the gene composition of its
neighbourhood: molecules in neighbourhoods of similar composition get similar
colours, so tissue domains and cell types show up as colour regions.
`--ncv-method` (`run` and `preview`, or `[plotting] ncv_method`) chooses how
the colours are computed; the segmentation does not depend on it.

- `fast` (default): each gene gets one point in a 3-D colour space, a UMAP of
  its NCV gene vector (PCA for panels below 100 genes). Each molecule starts at
  the point of its gene, and the points are averaged over the molecule graph
  of the segmentation for T rounds. T is chosen per dataset so that the
  averaging covers about as much space as the k nearest neighbours of `full`
  (`gene_composition_neighborhood`); the log reports it as
  `NCV colours (fast): T=…`. The gene vectors are fitted on k_g = k
  neighbours (the NCV neighbourhood itself) on a constant budget of about 10
  million anchor × neighbour pairs; the anchors are drawn by the same
  hash-keyed per-bin sample in every run (order-free and streamed over the
  confidence ladder). The log reports k_g, the anchors
  and the pairs. The averaged coordinates are then mapped rigidly to Lab: the origin
  is the middle of the cloud (the midpoint of the 2 % and 98 % quantiles on
  each principal axis), the a–b plane is rotated in 15° steps to fit sRGB,
  and one shared scale is used, the largest at which at most 3 % of the
  molecules fall outside the sRGB gamut. The log reports the chosen rotation,
  the L sign, the scale and the out-of-gamut share. No per-molecule neighbour
  search and no molecule UMAP are needed. The distance floor of the NCV
  weights is the median closest non-zero distance of an even sample of 100,000
  molecules; a chunked section takes each chunk's evenly spaced share of that
  sample and the median of the pooled distances.
- `full`: the neighbourhood composition vector (NCV) of every molecule (its k
  nearest neighbours, weighted by inverse distance, log-transformed and
  projected on 20-D gene vectors), mapped to colours by a 3-D UMAP of 20,000
  anchor molecules. This is the method of Baysor 0.9.0 and earlier C++
  builds. It is several times slower and shows the
  [NCV manifold](#ncv-manifold) in the report.
- `no`: no colours and no `ncv_color` column (`--skip-ncv-color` is the same).

Every section gets the colours of `--ncv-method`. One colour model is fitted
per section and every chunk applies it:

- `fast` (the default): the gene vectors and the 3-D gene coordinates are
  fitted once per section from the shared NCV basis; T is calibrated once per
  section over at most 8 chunks spread evenly over the chunk order, with the
  calibration molecules spread evenly over those chunks' core rows; every
  chunk averages its gene coordinates over
  its own core + halo graph for those T rounds (a halo row may start from the
  core of another chunk, so a seam does not truncate the averaging); and one
  section-wide Lab map is fitted over the averaged coordinates of all core rows
  (on an even sample of up to 2 million of them, taken in processing order: the
  chunks in order, each chunk's core rows in its spatial order) and written into
  the chunks' `.seg` colours. The colours therefore share one scale across the section. The
  log reports k_g, T, the calibration spread and the Lab map
  (`Chunk NCV: section P: fast gene coordinates ...`, `T=… averaging rounds`,
  `Section P: fast NCV Lab map from … core molecules`).
- `full`: one NCV model per section, fitted on anchors over all its chunks, and
  every chunk projects its own molecules with it.
- `no`: no colours and no `ncv_color` column, for chunked sections too.

The averaging's reach grows with T, so a molecule near a seam sees its chunk's
halo instead of the whole section; the halo is `6 x scale`, wide enough that the
measured colour profile across a chunk border shows no step. The report's
[NCV manifold](#ncv-manifold) needs the
anchor UMAP of `full` and is not drawn for `fast`, as in an unsampled report;
the report builds the same manifold only from a `full` colour model.

The two methods show the same tissue structure with different palettes: a
colour does not mean the same gene composition in `fast` and `full`. On
sparse 2-D data, where graph edges cross gaps, one averaging round can
already reach farther than the neighbourhood; Baysor then warns and uses one
round.

## Stain images

Stains affect only the report:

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
error. A failure to read an image or to write a report after the run is logged
as an error; the segmentation outputs are kept and `run` exits with code 3 (see
[exit codes](resume.md#exit-codes-and-partial-results)). The chunk scratch is
kept as well, so the same command with `--resume` regenerates `report.html`
without repeating the segmentation; the images may be changed for it.

TIFF reading supports 8/16/32-bit integer and 32/64-bit float samples,
libtiff-supported compression, strips, tiles and BigTIFF. Multi-page stacks
are max-projected; RGB samples are averaged. A window at least 2× coarser than
the image (an overview, or an inset that coarse) reads the coarsest reduced
level of the TIFF's pyramid that is no larger than its output pixels — the
SubIFD levels of an OME-TIFF or the reduced pages of the top-level chain —
instead of decoding the full-resolution image; the overview pixels are then
the vendor's downsample and can differ slightly from the block mean. Finer
windows and images without a pyramid read the full resolution. Images are
streamed once into overview/inset windows: output pixels average the covered
source pixels (nearest when finer), then pages combine by maximum. Memory is
two float buffers per window plus one image row or tile row, not a whole
stack. Contrast is the 0.5th–99.8th percentile of the overview. Extract
channels of multi-channel files first.

## Maps

All spatial maps are Gaussian kernel estimates, with pixel size set by bandwidth,
not hard bins. With K_h the normalised Gaussian of standard deviation h:

- molecule means/shares: Σ w_i K_h(x − x_i) / Σ K_h(x − x_i);
- densities: Σ K_h(x − x_i), per µm²;
- cell means: weighted over centroids of cells above `min_molecules_per_cell`.

Bilinear splatting and separable Gaussian blur (three box filters) cost
O(molecules) for the splat plus O(pixels) for the blur, independently of the
thread count. The raster covers
the molecules plus 3 h_cell. Effective support is n_eff = (Σ K)² / Σ K², from a
second blur with K_h² (Gaussian width h/√2 divided by 4πh²); at uniform density
ρ it is 4πh²ρ. Read-outs show support beside the value.

**Bandwidths:** h_mol is the run's cell radius; in preview it is the radius of a
disc holding `min_molecules_per_cell` molecules at median tissue density.
h_cell gives 10 effective cells at mean centroid density λ:
h_cell = √(10 / (4πλ)), at least h_mol. Without cells it is 2 h_mol.

**Pixels:** h_mol / 2 (Nyquist), capped at 2 Mpx per layer (gene/cluster maps:
1 Mpx). If the budget coarsens pixels, h is raised to 2 px. Palette PNGs encode
254 value levels, typically 0.2–0.4 bytes per pixel, enabling image read-outs.

**Masks:** outside tissue is transparent (molecule density below 10% of its
90th percentile, or fewer than 10 molecules in the kernel). Low support is grey:
fewer than 10 effective molecules over a subset, or 3 effective cells.

## Design choices

- **Orientation:** x right, y down, matching stain TIFFs, napari and Xenium
  Explorer.
- **3D:** molecules project onto x/y. Report outlines are computed from the
  projected assignment as in 2D, in the chosen polygon style, not from the
  per-layer polygons of `segmentation_polygons_3d.json`. Mean-z and the z
  distribution retain the third dimension; stain stacks are max-projected.
- **Colours:** NCV composition or shared categorical cluster palette (noise
  grey), never cell id. Maps use viridis.
- **Rendering:** small molecule discs average overlapping colours. Integer
  accumulation is deterministic for molecule order and thread count.

## Size bound and cost

Fixed pixel budgets, not molecule count, bound the report:

| Element | Budget |
| --- | --- |
| Overview NCV/cluster layers | ≤ 6 Mpx each, ≥ 0.5 µm/px, long side ≤ 8192 px, 1024 px tiles |
| Overview stains | ≤ 4 Mpx each, JPEG |
| Dataset Insets | 9 × 640 × 640 px per layer; no QC Insets |
| QC and overview map layers | ≤ 2 Mpx each, palette PNG, 1024 px tiles |
| Gene/cluster maps | ≤ 1 Mpx each |
| Cell outlines | one palette PNG per resolution/window, shared when identical |
| Interactive line charts | plotted points as JSON plus one shared script; static SVG retained |

On the 2 × 2 mm Xenium pancreas crop (2.0 M molecules, two stains, smooth
outlines), measured from the same kept scratch with four threads:
`report.html` is **40.58 MB**. Sharing identical image payloads keeps it small;
dataset insets and the full-resolution overview remain. Thumbnails and differently sized/cropped images still need separate
payloads. The inset side follows tissue density (about 25,000 molecules per
inset, 40–250 µm); large slides coarsen the overview rather than growing it
without bound.
