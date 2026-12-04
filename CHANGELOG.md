# Changelog

All notable changes to the C++ line of Baysor are documented here.

## [Unreleased]

### Changed default outputs

- **Cell polygons never overlap and look smooth.** The polygons of a slice
  (2D data, each z-layer and the joined 3D polygons, also the report
  outlines) are now one partition of the plane: neighbouring cells share one
  smoothed boundary halfway between their molecules, polygons end a short
  distance beyond a cell's outer molecules, and three cells meet at Y-shaped
  junctions. The old per-cell hulls did not guarantee non-overlap: on real
  data 0.45–2.6 % of the polygon area of 2D slices and z-layers overlapped
  (e.g. 20,343 overlapping pairs on a whole Xenium lung slide with the vendor
  segmentation) and 9–15 % of the z-layer polygons were self-intersecting;
  the new polygons have zero overlap and are all simple, checked with exact
  geometry. The mean turning angle per vertex drops by a third to a half
  (37–69° → 22–33°); per cell there are more corners above 45° (the
  Y-junctions), and spikes above 90° drop on Baysor segmentations (by 7–44 %)
  but rise on the vendor-segmented whole slide (0.60 → 0.88 per cell). A cell
  split into pieces keeps the piece with most molecules; holes are filled
  after a corridor opens any hole that holds another cell. By default
  (`[plotting] polygon_style = "smooth"`) 0.5–3 % of
  the assigned molecules are drawn just outside their own polygon so that
  boundaries do not zigzag around single molecules; `"strict"` keeps them in
  and `"legacy"` restores the old polygons. `"compact"` holds each cell within
  its convex hull grown by half a molecule spacing: cells keep their shared
  boundaries where they touch, but do not fill gaps or reach into noise,
  noise inside the hull does not dent them, and sharp tips are cut off (on
  the whole Xenium lung slide: 0.32 spikes > 90° per cell vs 0.60 legacy
  and 0.88 smooth; median area +18 % vs legacy, −6 % vs smooth). Polygons
  have a few times more vertices (polygon files ~3× larger). The polygon stage
  takes about 0.9–1.2× as long on a whole slide (1.2–1.5× for `compact`,
  single-threaded triangulation) and is about as fast for 3D data (z-layers
  run in parallel). Its peak memory is about 3.3 GB (3.9 GB `compact`) for
  10.6 M molecules. Polygons no longer depend on the thread count. Segmentation
  results and all other outputs are unchanged.

- **`--iters auto` is now the default**, capped at **500** iterations. The
  plateau rule runs the final 50-iteration vote window after the plateau;
  without a plateau it runs to the cap. An explicit `--iters N` still runs
  exactly *N* iterations; `--iters auto:N` sets the automatic cap. Config
  `iters` accepts the same forms and defaults to `"auto"`.
- Default segmentations deliberately change. Validation on 23 simulations
  and 5 real crops with 5 input orders each found accuracy/admixture unchanged
  within run-to-run noise. Real data had about **2-3 % more cells**, almost
  all fragments below `min_molecules_per_cell`; whole-run CPU fell **15-37 %**
  on the release suite and large slides. To reproduce the previous default
  segmentation, use **`--iters 500`** (config `iters = 500`). Benchmark
  identity and noise-floor baselines are refreshed for the new default.
- Removed `--tol` and the `[segmentation] tol` key, including their special
  checkpoint and doubled expected-count-memory paths. The flag fails with a
  migration hint; the config key warns (errors with `--strict-config`) and
  suggests `iters = "auto"`. There is no exact replacement for its old stop.
  See the [migration guide](https://kharchenkolab.github.io/Baysor/latest/migrating/#iteration-default).
- `--dry-run` keeps the 500-iteration calibration: it assumes the full default
  cap, not a typical plateau stop, and is not adjusted for other iteration
  counts. Checkpoint format **v6** stores the convergence trace and clustering
  profiles needed by the report; older checkpoints must be resumed with their
  original binary or restarted.

### Added

- **Interactive convergence charts in the reports.** The three Convergence
  charts in Segmentation Statistics (cells above each size threshold, the relative change
  per 3-iteration window, the molecule-clustering convergence) now have a
  crosshair tooltip — hover with a mouse or tap on a phone — that shows the
  iteration and the value of every series, formatted like the axis. Drag a
  horizontal range, scroll or pinch with two fingers (or use the +/− buttons)
  to zoom the x axis; the y axis rescales to the data in the range, so the
  small late-iteration changes become readable, and the ticks are redrawn for
  the new range. `reset` (also double-click / double-tap) restores the full
  range; each chart zooms on its own and tooltips keep working while zoomed.
  The x and y molecule-density profiles under Artifacts are interactive too. The interaction lives in the generic `svg_line_chart` renderer: the
  plotted points are embedded as JSON per chart and one inline script adds the
  tooltip and the zoom, so the static SVG still renders with JavaScript off and
  nothing is loaded from the network. All charts share one script in `report.html`.
  The molecule-clustering chart now plots the share of molecules changed by at
  least the stop tolerance on a log axis, with the 0.1 % line and the 21-iteration
  stop window; the old maximum-difference and 1e-7 noise lines are gone.
- **One point per gene in the NCV manifold.** The Dataset Report now draws every
  gene with molecules as a dot in the NCV UMAP, coloured by the gene's mean NCV
  colour or by its most enriched molecule cluster. Hover/tap shows the gene,
  molecule count and cluster; the canvas zooms, pans and resets, works offline,
  and sizes dots by panel size (`r0 = clamp(60 / sqrt(genes), 0.75, 6.5)`) and
  zoom (`r0 × sqrt(zoom)`, capped at 12 screen pixels). Genes without molecules
  are counted in the caption.
- Platform presets v2: CosMx z-slice indices are converted with 0.8 µm per
  slice and MERSCOPE plane indices with 1.5 µm per plane. This deliberately
  changes 3D preset results; ordinary inputs and Xenium coordinates are
  unchanged. `--z-coordinate-scale` / `[molecules] z_coordinate_scale`
  overrides the spacing (`1` for already-micron z); explicit unit-bearing
  columns and fractional sampled z values avoid double scaling. See
  Platforms for sources and the integer-only ambiguity.
- Streaming, column-projected CSV loading, including gzip/zstd: crop, quality,
  control-gene filters and input validation run batch by batch. Cropping a
  whole slide no longer loads the full table into memory. Parquet continues
  to stream projected row groups. CSV row order, gene encoding and prior
  filtering/encoding order are preserved.
- OpenJPEG is now a required build dependency (conda, vcpkg/releases and
  system builds). JPEG 2000 tiled TIFF stains, including Xenium 2.0+ DAPI,
  are decoded directly from raw tiles even when libtiff lacks that codec.
  Only tiles intersecting report windows are decoded; no TIFF conversion
  is needed.
- Platform flags `--xenium`, `--cosmx` and `--merscope` for `run`, `preview`
  and `segfree`: one flag takes the output bundle (or its transcript file),
  detects the software / export version and sets the columns, units, control
  probe filters, the quality filter (Xenium `qv >= 20`), `-m 50`,
  `--min-molecules-per-gene 10`, prior confidence `0.5` and the vendor cell
  assignment as the prior with the version's unassigned label. Supported:
  Xenium Onboard Analysis 1.x-3.x and Xenium Ranger bundles, CosMx AtoMx and
  pre-AtoMx flat files and micron tables, MERSCOPE `detected_transcripts.csv`
  with or without `cell_id`. The log names what was detected and the
  equivalent explicit arguments; `-c` and explicit flags override the preset.
  With a platform flag the only positional argument of `run` is the prior
  (`none`: no prior). `run -p` and `preview` show the Xenium DAPI focus image
  when the build can decode it. See the new Platforms page.
- `--coordinate-scale` (config `[molecules] coordinate_scale`): micrometres
  per x/y unit of the input, applied on loading; coordinate bounds are in
  micrometres. Used for CosMx pixel tables.
- `--prior-fov-column` (config `[prior] fov_column`): makes the ids of a
  column prior unique per field of view (CosMx `cell_ID`).
- `--iters auto` (config `iters = "auto"`): the segmentation loop
  stops at its plateau — the change fraction averaged over 48-iteration
  windows no longer falls by more than 1 % and the cell count changed by at
  most 2 % over 99 iterations, checked every 3rd iteration from 150 on — then
  runs the 50-iteration vote window and stops, with the result of the fixed
  `--iters` of that length. The cap is 500 iterations (`auto:N`: *N*); without
  a plateau the result is the fixed run at the cap. The stop is logged and
  shown in the report. Checkpoints and `--resume` work as for fixed `--iters`.
- An end-of-run stability line for the segmentation loop, in the log and in
  the report's convergence panel: the per-iteration reassignment (sampling
  noise of the stochastic E-step, averaged over whole 3-iteration split
  periods) and the cell-count drift over the last 100 iterations, with a note
  that more iterations change the result but are not expected to improve it.
- Checkpoints, on by default: `baysor run` saves its state after molecule
  clustering, every 30 minutes during the segmentation iterations and after
  the segmentation, in one compressed file (about 5 bytes per molecule) that
  is removed after a successful run. `--resume` continues an interrupted or
  failed run with results identical to an uninterrupted run, also with
  another thread count; it refuses a checkpoint whose parameters, input or
  version differ. New options `--resume`, `--checkpoint-interval`,
  `--checkpoint-dir`, `--keep-checkpoints` and `--no-checkpoints`.
- SIGINT / SIGTERM during the segmentation iterations save a checkpoint and
  exit with 130 / 143; a second signal exits at once. A stopped or failed
  run logs the command to resume it.
- Stain images in the reports: `--image NAME=PATH` (repeatable),
  `--image-pixel-size` and `--image-origin` for `run` and `preview`, and the
  `[plotting] image_pixel_size`, `image_origin_x`, `image_origin_y` keys and
  the `[plotting.images]` section. Multi-page TIFF stacks are max-projected
  and read row by row with bounded memory. The images are not part of the
  `--resume` parameter check, so a resumed run may add or change them.
- Input validation at load time: null, `NaN`/`inf`, unparsable and empty gene
  values are detected in every column Baysor uses, for CSV and Parquet. A few
  broken rows are dropped with a warning naming the columns, counts and example
  rows; more than `max(10 rows, 0.1 % of rows)` stops the run before
  segmentation with an actionable error.
- `--ignore-input-errors` (and the `ignore_input_errors` config key) drops the
  broken rows and continues with a warning.
- A prior that covers less than 1 % of the molecules now stops with a
  unit/coordinate-mismatch message; the check also runs when `--scale` is
  given, so a prior is never ignored silently.
- A run that ends with 0 cells stops with a clear error before writing any
  output, instead of crashing in HDF5 with partial files.
- `baysor run --dry-run` predicts peak memory and CPU/wall time for the same
  arguments without segmenting, and compares the prediction with the available
  memory (it applies `--min-qv`, the coordinate bounds and the gene filters
  cheaply, from the Parquet footer and one streaming pass for CSV). Every run
  logs the same estimate after loading and warns, with remedies, when the
  predicted peak exceeds `MemAvailable` or the remaining cgroup v2 memory.
- `--crop auto` / `--crop auto:N` for `run` and `preview` chooses a
  deterministic representative window (dense, in tissue, gene composition
  close to the whole dataset) in 2D or 3D and records the chosen bounds in
  `segmentation_params.dump.toml`, so the run can be reproduced with explicit
  `--x-min/...`. With `--resume` the bounds of the checkpoint are reused
  instead of choosing the window again.
- A "Large datasets and resources" documentation page with the fitted resource
  model, its measured error band and crop examples.
- Per-cell `qc_flags` column in cell stats (`segmentation_cell_stats.csv`,
  `cells.parquet`) and in `/col_attrs/qc_flags` of `segmentation_counts.loom`.
  It names the likely error type of a cell: fragment-type flags
  `fragment_prior` (the smaller piece of a split prior cell) and
  `fragment_unstable` (`avg_assignment_confidence < 0.7`), and merge /
  contamination-type flags `merged_prior` (two or more prior cells joined)
  and `admixed` (a second molecule cluster supplies at least 30 % and 10
  molecules of the cell). Flags are joined with the `[qc] separator`
  (default `;`); unflagged cells get an empty value. Cell size is not a flag;
  filter on `n_transcripts` directly. Thresholds are configurable in a new
  `[qc]` config section; see [Output file formats](docs/output_files.md#qc-flags).
  Segmentation and all existing output columns are unchanged. The
  segmentation report summary shows the number of cells with each flag. The
  `[qc]` thresholds are not part of the `--resume` parameter check.
- Expected-count matrix next to the integer count matrix: Loom layer
  `/layers/expected` (legacy output), `segmentation_counts_expected.tsv`
  (`--count-matrix-format tsv`) or `feature_matrix_expected.h5` (Parquet
  output). Each molecule is shared between its candidate cells in proportion
  to its E-step posterior, averaged over the final 50-iteration vote window;
  shares below 0.2 are dropped. In simulations the per-cell profiles are closer
  to the truth than with integer counts, and the admixture on real Xenium
  crops does not increase. The integer matrix and all other outputs are
  unchanged. On by default; `--no-expected-counts` or
  `[segmentation] expected_counts = false` turns it off. Costs 36 bytes of
  memory per molecule during segmentation, which the
  `--dry-run` estimate includes. A resumed run writes the same expected
  counts: the checkpoint after the segmentation stores the matrix, and the
  option is part of the `--resume` parameter check.
- Provenance record `run_info.json` in the output directory: Baysor version,
  git commit, full command, thread count and input (and prior) file sizes. It
  is written at the start, so a failed run keeps it, and it is separate from
  the parameter dump so default dumps stay byte-identical. The version and
  commit are also logged at startup.
- `--strict-config` turns an unknown config section or key into an error. By
  default they are reported on stderr and in the log with a did-you-mean
  suggestion (`[segmentationx]` → `[segmentation]`, dashed
  `min-molecules-per-cell` → `min_molecules_per_cell`).
- `.csv.gz` / `.tsv.gz` (and `.zst`) molecule tables are decompressed on the
  fly with Arrow's streaming codec, fixing the Xenium-manifest fallback to
  `transcripts.csv.gz`.
- A `Prior diagnostics:` log line on every run with a prior: prior type,
  number of retained segments, share of molecules inside the prior and the
  molecule bounding box (next to the mask size for image priors). Null / empty
  prior values and the spellings `UNASSIGNED`, `NaN`, `NA`, `null` and `none`
  are always treated as unassigned, so a `NaN` or `UNASSIGNED` column is no
  longer read as one giant prior segment.

- **Cell outlines on the whole-tissue views.** The dataset overview, the gene
  and cluster map viewers and the QC locator and map viewer draw the run's cell
  boundaries (in its `[plotting] polygon_style`) behind a *cell outlines*
  toggle, next to the insets, the gallery and the lightbox that already had
  them. The outlines are one raster layer at the resolution of the view rather
  than one SVG path per cell, so they scale to whole slides; the toggle starts
  off when cells are only a few pixels wide there, and outlines are skipped
  below three pixels per cell. On a dark stain background they are drawn
  white. The report grows by the outline PNGs only (4 % in total on the
  pancreas crop, 0.6 s of build time, see
  [the measurements](docs/reports.md#size-bound-and-cost)).

### Changed

- **One offline `report.html` for `run --plot`, with three visible tabs:**
  *Segmentation Statistics* (Distributions → Cell statistics / Confidence,
  Convergence, Artifacts), *Dataset Report* (Overview with its stain/outline
  Insets, Molecule clusters, Genes and Gene maps, NCV manifold), and *QC maps*
  (chips, thumbnails and outlines, no insets). The merged Summary above the
  tabs is folded and combines all warnings without repeated rows. All other
  sections/subsections are independently foldable and open by default. Tabs
  stay visible on phones; opening a tab or fold re-fits its viewers. Section
  deep links select the tab, open its folds and scroll after the first paint.
  Identical PNG/JPEG payloads are embedded once; QC Gallery, its numbered spot
  boxes and their planning/rendering code are removed. On the pancreas full
  crop with two stains, 50.96 MB across two files becomes 40.58 MB (−20.4%).
  Preview keeps its `-o` filename and the same layout with only populated tabs.
- **Each report figure appears once, and every figure says how to read it.** All
  figures of the run report (and of `preview`) are now figure
  blocks with the same order and form: a three-sentence *How to read* paragraph
  (what one mark, pixel, line or bar is; what a good result looks like; what a
  bad pattern means and what to check), then a smaller grey note with the facts
  of that figure (definitions, bandwidths, thresholds, the numbers of the run,
  how its windows were chosen), then a one-line *Controls* hint where the figure
  is interactive. No fact is repeated in a second note. Concretely:
  - The reduced QC locator and QC Gallery are gone; dataset Overview and its
    composition-selected Insets remain, with numbered boxes linking to them.
    Edge windows shift inward to stay inside the molecule bounding box.
  - The noise-model chart and molecule-confidence histogram appear only in
    *Confidence* of Segmentation Statistics (`report.html#qc-conf`), including
    in preview. They are not repeated under Artifacts.
  - The control rows of the viewers stick to the top only while their own
    figure is on screen (the figure block is their sticky container) and are
    hidden once it has scrolled past, so they no longer cover later sections
    such as Convergence; on a phone they do not stick at all.
  - A raw documentation URL in the convergence note is now a normal link with
    short text, built with `docs_url()`; a test checks that no report prints a
    bare URL.
- The report Summary states the two cell counts and what each counts: the cells
  with at least `min_molecules_per_cell` molecules, which the QC maps,
  distributions and warnings use, and every row of
  `segmentation_cell_stats.csv` (the same cells as in the count matrix, the Loom
  file and `cells.parquet`), including the smaller fragments below the
  threshold. The CSV itself is unchanged. See
  [output file formats](docs/output_files.md#segmentation_cell_statscsv).
- `--resume` accepts a change of the options that only shape the outputs:
  every `[plotting]` key (including `polygon_style`, the stain images and the
  plot sizes), `[qc]`, and the CLI output options that are not part of the
  parameter dump (`--polygon-format`, `--count-matrix-format`, `--plot`,
  `--skip-ncv-color`, `-o`, `--output-style`). Such a run logs the difference,
  keeps the checkpoint and writes only the outputs again; a change of a
  segmentation parameter is still refused. A `polygon_style` experiment no
  longer needs a second segmentation. See
  [checkpoints and resume](docs/checkpoints.md#output-only-changes).
- `configs/xenium.toml` also excludes the `UnassignedCodeword*`,
  `DeprecatedCodeword*` (7.5 % of the molecules of the Xenium 5K bundle
  tested) and `Intergenic_Region*` control codewords. Runs with this file on
  Xenium Onboard Analysis 2.0+ data change accordingly.
- A `[prior]` config section without a `type` key keeps the prior set by a
  platform flag; without a platform flag it means no prior, as before.
- Messages (Julia-flag hints, the stability line, the `--dry-run` model line)
  and the HTML reports link to the published documentation at
  https://kharchenkolab.github.io/Baysor/latest/ instead of Markdown files in
  the repository.

- The segmentation checkpoint also stores the per-iteration change fractions
  (needed by `--iters auto`). Checkpoints of earlier format versions are
  refused with the version message.
- The final assignment is now a majority vote over a fixed 50-iteration vote
  window (or all iterations when `--iters` is smaller), independent of
  `--iters`. Explicit `--iters 500` keeps the historical window of 50 and
  its segmentation is unchanged; other `--iters` values now give a different, not
  more converged, result. The expected-count accumulator, checkpoints and the
  `lifespan` column follow the same window.
- A failure in NCV colors, polygons or the HTML reports no longer loses the
  results: the molecule table, cell statistics and count matrix are written
  and the run exits with code 3. Errors name the step, including out of
  memory.
- The output directory, the log file and the parameter dump are created
  before the data are loaded, so early errors are logged too. A resumed run
  appends to the log. `run --dry-run` checks the options and writes nothing.
- New HTML reports, offline and self-contained (no CDN; charts are inline SVG),
  with sizes bounded by fixed pixel budgets instead of the number of molecules
  (see "HTML reports" in the docs):
  - `run --plot` writes one `report.html` instead of the old separate files;
    `preview` keeps its chosen filename (default `preview.html`).
  - Dataset Report tab: whole-dataset NCV/cluster/density/confidence/mean-z
    overview, tissue insets with cell outlines and stains, per-gene and
    per-cluster maps, gene frequencies/structure and NCV manifold.
  - Segmentation Statistics tab: cell and confidence distributions, noise
    model, convergence, density profiles with tile-seam detection and z counts.
  - QC maps tab: noise, assignment/molecule confidence, purity, molecules per
    cell, cell density, area, prior agreement and dominant cluster; no Gallery.
  - Spatial maps are Gaussian kernel estimates on a fine raster (pixel = h/2,
    h = cell scale for molecule maps, ~10 cells in the kernel for cell maps)
    with tap/hover read-out of the value and its support, instead of hard bins.
  - The reports work on phones: fluid layout, touch pan / pinch zoom /
    double-tap reset, tap read-outs, lazily decoded images.
  - Cells and molecules are coloured by cluster or NCV instead of cell id.
  - Views use the image orientation (y grows downwards).
- `[plotting] max_plot_size` is accepted but no longer used.
- Missing coordinates (`null`, empty or `NaN`) are no longer read as 0: the
  affected rows are dropped (or the run stops when there are many), matching
  the treatment of the other invalid values.
- The `Either provide prior_segmentation or set --scale` error was replaced by
  a message that names the prior when one was provided but scale estimation
  failed.
- Algorithm iterations are no longer written to the log or to non-interactive
  output. On a terminal, the segmentation and molecule-clustering loops show an
  in-place progress bar on stderr (stage, k/N, percent, elapsed, ETA, cells and
  noise / cluster statistics). The log keeps one line per stage start and end.
  Set `BAYSOR_LOG_LEVEL=debug` to restore the per-iteration `Iter k/N: …`
  lines for development, and `BAYSOR_NO_PROGRESS=1` to disable the bar.
- The parameter dump writes finite coordinate bounds with enough digits to
  reproduce them exactly (previously six significant digits). Infinite bounds
  are unchanged.
- Warnings and errors also go to **stderr** (stdout and the log file keep
  them), so pipelines that keep stderr see why a run failed. The 0-cell and
  invalid-input errors keep their stderr-only behavior.
- After the noise model, a scale/unit check warns when `scale` is more than
  about 30× or less than about 0.3× the median signal nearest-neighbour
  distance, and when the scale and molecule density imply an expected
  molecules-per-cell far from `-m`. Both usually mean µm/pixel confusion.
- Julia-era flags print a one-line migration hint: `--save-polygons` →
  `--polygon-format`, `--no-ncv-estimation` → `--skip-ncv-color`, `-i` →
  `--iters`, `-n` → `--n-clusters`, and dotted `--config.*` overrides. `run -o`
  warns when the value looks like a file (`.csv`, `.json`, …), and a set
  `JULIA_NUM_THREADS` warns when neither `-t` nor `OMP_NUM_THREADS` is given.
- The "must be positive" error for `min_molecules_per_cell` names `-m` /
  `--min-molecules-per-cell` and the config key.

### Fixed

- A stain image larger than the molecule area (`--image morphology.tif` plus
  `--crop` or a filtered molecule table) failed with "Compression algorithm
  does not support random access" and no reports: the reader started
  scanline reads in the middle of a compressed TIFF strip. It now decodes
  whole strips (`TIFFReadEncodedStrip`) with one strip in memory, and falls
  back to sequential reading from the first row for a single-strip image.
  Tiles, JPEG 2000 tiles, uncompressed strips and multi-page stacks are
  unchanged.
- Every warning and error was printed twice on a terminal: the stdout sink and
  the stderr sink both carried `warn` and above. The stdout sink now stops at
  `info`, so each message is shown once (stderr keeps warnings and errors for
  pipelines, the log file keeps everything).
- Opening a report with a section hash (`report.html#ds-insets`, also
  `#ds-artifacts`, `#ds-genes`, `#ds-structure` and the statistics/QC sections)
  rendered a blank page: the browser scrolled to the fragment before the big
  report had painted that region. The page now takes the fragment out of the
  URL before any section exists, paints, and then scrolls to the section below
  the sticky header, keeping the hash in the address and honouring the header
  links, the inset links and the back button.
- The HTML reports of 3D runs compute the cell outlines from the molecules
  projected onto x/y, exactly as for a 2D run with the same assignment, and
  never draw the per-layer polygons of `segmentation_polygons_3d.json` (one
  outline per cell instead). The polygon output files and all other results
  are unchanged.
- `--dry-run`, `--crop auto` and the resource estimate failed on CSV tables
  whose integer coordinates turn into exponent notation after the first
  8 MB (the CosMx WTx export writes `1e+05`): integer-inferred columns of the
  streaming scan are now read as floating point.
- A non-numeric `transcript_id` column is no longer read as molecule ids:
  MERSCOPE stores the gene's transcript (`ENST...`) there, which gave the
  same meaningless id to every molecule in `segmentation.csv`.
- A full disk or exceeded quota while writing an output file was not
  detected (the run reported success with a truncated file). Every write is
  now checked, and output files are written under a temporary name and
  renamed when complete.

## [cpp-0.9.0] — 2026-10-02

### Added

- Prebuilt binaries for every release: Linux x86-64 (glibc 2.28+), macOS arm64
  (macOS 12+) and Windows x86-64, with `SHA256SUMS`. No extra packages are needed.
- Docker images for every release on GHCR (`X.Y.Z`, and `latest`
  for the newest stable release).
- Versioned documentation site with pages rewritten for the C++ implementation,
  a "Migrating from Baysor.jl (v0.7.x)" page and a "Performance" section.
- `-t, --threads` for `run`, `preview` and `segfree` (and the `threads` config
  key). By default Baysor uses `OMP_NUM_THREADS`, then the number of physical
  CPU cores.
- `--version` for `baysor` and every subcommand; `baysor run --version` prints a
  bare version string, as expected by Sopa.
- `--polygon-format GeometryCollectionLegacy` (integer cell ids) for Xenium
  Ranger 3.x.
- `[plotting] max_z_slices` sets the number of z-layers used for 3D polygons
  (default 10, #169).

### Changed

- OpenMP is no longer used: all parallel code runs on Baysor's own thread pool.
  Runs are reproducible: repeated runs give identical results, and all
  multi-threaded runs give the same result whatever the number of threads
  (a single-threaded run uses its own random-number stream and can differ
  slightly).
- Faster segmentation with less memory than cpp-0.8.3: about 2–3× faster at
  6 threads and 20–30 % faster at 1 thread, with 10–40 % lower peak memory.
- Molecule clustering scales to large gene panels: above 3,000 genes the ICA
  initialisation uses a truncated sparse decomposition, which is up to 60×
  faster with 5× less memory. On such panels clusters and segmentation can
  differ slightly from cpp-0.8.3.
- `run --plot` and `preview` reports are faster, and `[plotting] max_plot_size`
  is now honoured.
- The default thread count is the number of physical cores instead of all
  logical CPUs.
- Invalid config values are reported as errors naming the key instead of
  silently falling back to the default. Integer keys accept `50.0`, `1e2` and
  `1_000`, as in Baysor.jl.
- `--polygon-format` is case-insensitive, and unknown values are an error.

### Fixed

- `--prior-segmentation-confidence 1` keeps all molecules of a prior cell in one
  final cell, including duplicated CosMx transcripts (#117).
- Every cell in `segmentation.csv` gets exactly one polygon, so Xenium Ranger
  no longer reports `MissingCellPolygon` (#165).
- Multi-threaded runs reused the same random numbers in every iteration, which
  made results depend on the thread count and differ between repeated runs
  (e.g. about 7 % more cells on an ISS dataset at 6 threads).
- Single-threaded results no longer depend on the output path.
- Crashes on very small inputs: `--n-cells-init 1` or too few molecules for
  `-m`, fewer genes than clusters in the ICA initialisation, and NCV colours
  with very few anchors.
- Gene names stored in Parquet binary-dictionary columns are decoded as text.
- CLI help shows the actual `--tol` default.
- `configs/example_config.toml` lists every C++ option with its actual default
  (it still described Baysor.jl behaviour), and the parameter dump of a run
  now records `tol`.

## [cpp-0.8.3] — 2026-07-31

### Changed

- Changed the default `baysor run --output` directory from `segmentation.csv`
  to `segmentation`.

### Fixed

- Fixed Loom matrix orientation so `/matrix` rows match `/row_attrs` genes and
  columns match `/col_attrs` cells.

## [cpp-0.8.2] — 2026-04-30

### Changed

- Improved prior-based scale estimation for large prior segmentations by using
  exact KD-tree nearest-neighbor queries instead of an all-pairs center scan.
- Reduced segmentation-loop overhead when `tol = 0` by avoiding unnecessary
  assignment snapshot work.
- Parallelized connected-component splitting in the segmentation loop.
- Parallelized boundary-polygon construction across cells.
- Parallelized graph-clustering resolution attempts for Louvain and Leiden.
- Updated generated CLI help pages and Windows/CMake build support.
- Documented Louvain with about 10 coarse clusters as the recommended starting
  point for very large high-gene-panel Xenium runs.

### Fixed

- Fixed `unassigned_prior_label` config handling and the
  `--unassigned-prior-label` CLI override for transcript-native prior labels.
- Fixed preservation of existing prior options when the positional
  `prior_segmentation` argument is parsed.
- Fixed Windows CI/build issues.

## [cpp-0.8.1] — 2026-04-22

### Added

- `legacy` and `parquet` output styles for `baysor run`.
- A documented Xenium workflow based on `experiment.xenium` input plus `xeniumranger import-segmentation`.
- User-facing documentation pages for installation, CLI usage, inputs, outputs, preview, segfree, configuration, examples, and Xenium workflows.
- A file-level output reference for the current output bundles.
- Additional molecule clustering modes for `baysor run`:
  - `mrf`
  - `louvain`
  - `leiden`
  - `none`

### Changed

- `run`, `preview`, and `segfree` now resolve `experiment.xenium` automatically.
- `legacy` output now emits Xenium Ranger-friendly fields automatically for Xenium-origin inputs.
- NCV color generation in `run` and `preview` now uses an anchor-first streaming path:
  - learn the NCV basis from anchors
  - fit UMAP on sampled anchors
  - stream exact low-dimensional NCV vectors for all molecules
- Default `n_cells_init` is now prior-aware when a prior segmentation is present.
- `segmentation_counts.loom` writing now uses a row-oriented path instead of a late sparse-matrix duplication step.
- For graph clustering methods, `n_clusters` now controls the final coarse cluster count after anchor communities are merged.
- NCV-based clustering, 2D report UMAPs, and 3D NCV color UMAPs now share a consistent separation between:
  - the spatial neighborhood used to compute NCVs
  - the graph neighborhood used in NCV space

### Fixed

- Reduced clustering memory by removing the per-thread dense gene-by-gene correlation matrix.
- Reduced segmentation memory by switching persistent component gene counts away from dense `double` storage.
- Reduced NCV memory by removing global all-molecule neighborhood materialization and the full all-molecule high-dimensional NCV matrix from the `run` and `preview` paths.
- Reduced Loom write time and memory by avoiding an extra sparse-matrix conversion during output.
- Fixed NCV color / report embedding consistency when `cluster_method=louvain` or `leiden`, so report UMAP geometry no longer depends on an unintended clustering-only NCV neighborhood.
- Fixed streamed NCV projection to use the same logged feature transform as anchor NCV fitting, which restores non-collapsed NCV colors in `run` and `preview`.

## [0.8.0] — 2026-04-17

### Added

- Native C++ root build and test layout driven by CMake.
- 3D boundary estimation and 3D polygon output for volumetric datasets such as STARmap.
- Labeled TIFF prior support in the C++ loader.
- Adaptive NCV anchor selection that no longer fails when no molecules exceed a hard `0.95` confidence cutoff.

### Changed

- Repository structure now reflects the C++ implementation as the primary codebase.
- Example READMEs, Dockerfiles, and CI workflows now target the C++ CLI.

### Fixed

- Multiple segmentation-loop parity issues in the C++ implementation, including prior handling, drop thresholds, clustering, and history refinement behavior.
- STARmap NCV postprocessing now degrades gracefully instead of failing or producing empty anchors.
