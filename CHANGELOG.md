# Changelog

All notable changes to the C++ line of Baysor are documented here.

## [Unreleased]

### Fixed

- **The memory plan never runs above `--memory-limit`.** A plan whose predicted
  peak is above the limit is cut finer (the planner lowers the row/core budget
  while the prediction falls) or refused with the smallest workable limit; it
  is no longer accepted with a warning. The named minimum is the smallest limit
  at which a plan exists and fits, and includes the whole-slide store tables,
  the compact polygon finalisation, the phase-1 prior tables and the EM fits'
  residency fill. The molecule table's chunk-row term is charged on the largest
  chunk (not the whole section), the count matrices' per-cell state is
  corrected to 80 B/cell, the cut-piece noise and MRF fits predict the fill
  rule's resident caches plus the streamed chunk (keeping a 3 B/planned-row
  retained baseline free for the phase-1 heap of a cut piece, and charging it
  to a streamed fit's peak), and whole-slide compact polygons are charged on
  the finalisation stage. On the 120 M Xenium ovarian slide the minimum is
  1,292,894,208 B (1,233 MiB, the store's prior-label tables), one MiB below
  is refused, and the 37 M CosMx lung section's default and twice-minimum peaks
  (phase 1, noise fit, MRF fit) are predicted within the 0.90-1.25 band.

- **A pass over a Parquet input no longer keeps the columns it has read.** The
  reader held every column chunk of a pass until it ended, about 4 bytes per
  input row (2.5 GB on a 631 M-row slide, also under a crop window), above
  `--memory-limit` at small limits.

- **The default thread count follows the process's CPU affinity mask.** A job
  pinned to a few CPUs (SLURM cpusets, `taskset`, container cpusets) starts
  its workers and Eigen's thread pool on the cores it may run on, not on the
  whole node.

- **A chunk plan with a prior counts the same halo as one without.** The
  halo of each chunk grows from its occupied bins only, so a prior no longer
  inflates the predicted halo rows and splits chunks that fit.

- **A chunk without a confident molecule starts from one cell.** In a section
  cut into several chunks, such a chunk started from another chunk's cell
  count; the initial cells are no longer counted in an extra pass over the
  section's rows.

- **The noise model keeps each mixture weight with its component.** When the
  noise fit ended with its two components crossed, the means were swapped but
  the signal weight stayed with the old component, which skewed the molecule
  confidences.

### Added

- **Resume from the chunk scratch and `--resume`.** Every run keeps its
  finished work in the chunk scratch (`--chunk-scratch`, a CLI flag only, default
  `<output>/chunks`), and `--resume` continues an interrupted or failed run
  from the kept store, finished chunks, stitch and finalisation fragments.
  **The resume unit is a chunk: there is no resume point inside a chunk's
  segmentation loop.** With the default 6 GiB limit a tissue section of up to
  about 16 million molecules is one chunk, whose loop can run for hours; to get
  closer resume points, lower `--memory-limit` or set a smaller `[chunks]
  molecules` in the config, which cuts the section into more chunks at the
  cost of seams. A scratch with no earlier run gets a plain warning and the
  run starts from the beginning. The scratch is about 220-300 B per molecule
  (measured: 38 MB for 130 k molecules, 589 MB for 2 M with `--plot`), its free
  space is checked before the store, and a successful run removes it unless
  `--keep-scratch` is given. Ctrl-C or SIGTERM during a chunk stops the run at
  the next safe point and exits with 130 or 143; the log gives the command to
  resume. See [Resume and scratch](https://kharchenkolab.github.io/Baysor/latest/resume/).
- **`run --dry-run`** predicts peak memory from the chunk plan's one model for
  the same arguments without segmenting and writes nothing. It exits with code
  1 when no plan fits the options, like the run itself. A run logs its
  chunk plan and warns when the predicted peak or --memory-limit does not fit
  the available memory or the cgroup limit. See
  [Large datasets and resources](https://kharchenkolab.github.io/Baysor/latest/resources/).
- **`--crop auto` / `--crop auto:N`** for `run` and `preview` picks a
  representative 2D or 3D window; a run records its bounds in the parameter
  dump. See
  [Choosing a crop](https://kharchenkolab.github.io/Baysor/latest/resources/#choosing-a-crop-automatically-crop-auto).
- **Tissue sections.** Disconnected sections of tissue are detected before loading
  and segmented one at a time, which bounds the memory of a multi-section slide.
  A run writes `sections.png` and `sections.json` and merges the sections'
  outputs with `section` columns and unique cell names; `--no-independent-sections`
  segments everything in one run; the ambient-RNA mask is always on, and the
  section gap is the `[sections] gap` config key. A section that fails a check of its input
  (for example a prior that covers none of its molecules) is reported and left
  out of the merged files; the other sections are merged and the run exits with
  code 3. See
  [Tissue sections](https://kharchenkolab.github.io/Baysor/latest/resources/#tissue-sections).
- **Chunks of a large tissue section.** A section larger than `--memory-limit`
  (default 6 GiB for one chunk) is cut into chunks whose seams follow the
  ambient RNA and always keep every eligible prior cell whole; the chunks share the
  section's parameters, are segmented one at a time and their cells are stitched
  across the seams. The run writes the section's usual outputs and one report;
  `[chunks] molecules`, `[chunks] halo`, `--chunk-scratch` and
  `--keep-scratch` tune it; the soft target of a chunk core is fixed at 0.9 of
  the core cap. See
  [Chunks of a large tissue section](https://kharchenkolab.github.io/Baysor/latest/resources/#chunks).
- **Platform flags `--xenium`, `--cosmx`, `--merscope` and `--atera`** for
  `run`, `preview` and `segfree` read a vendor bundle with its columns, units,
  control-gene filters and vendor cells as the prior. Presets set `-m 50`,
  `--min-molecules-per-gene 10` and prior confidence `0.5`; config files and
  explicit flags override them, and the positional argument of `run` is then
  the prior (`none` disables it). See
  [Platforms](https://kharchenkolab.github.io/Baysor/latest/platforms/).
- **Native Atera input** from a bundle, its `experiment.spatial` manifest or
  its `transcripts.zarr.zip`, without conversion. Transcript IDs match 10x's
  converter and survive filtering unchanged, including Delta-encoded IDs;
  control transcripts are excluded by gene category. There is no default
  quality cutoff: `--min-qv 20` reproduces 10x's high-quality counts.
- **Stain images in the reports** of `run` and `preview`: repeatable
  `--image NAME=PATH`, `--image-pixel-size` and `--image-origin`, or the
  `[plotting] image_*` keys. TIFF stacks are max-projected, JPEG 2000 TIFFs
  (including Xenium 2.0+ DAPI) need no conversion, and `--xenium` attaches the
  DAPI focus image automatically. See
  [Stain images](https://kharchenkolab.github.io/Baysor/latest/reports/#stain-images).
- **One offline `report.html`** with three tabs — Segmentation Statistics,
  Dataset Report and QC maps — a merged Summary, foldable sections and section
  deep links; `preview` keeps its `-o` filename. Identical images are embedded
  once. See [HTML report](https://kharchenkolab.github.io/Baysor/latest/reports/).
- **Interactive report figures:** the convergence charts and the density
  profiles have a crosshair read-out and x-zoom, and every figure states how to
  read it, its definitions and its controls.
- **One point per gene in the NCV manifold** of the Dataset Report, coloured by
  the gene's mean NCV colour or by its most enriched molecule cluster, with
  hover and zoom.
- **Cell outlines on the whole-tissue views** (overview, gene and cluster maps,
  QC locator and maps) behind a toggle, as one raster at the view's resolution.
- **Per-cell `qc_flags`** in the cell statistics and the Loom file
  (`fragment_prior`, `fragment_unstable`, `merged_prior`, `admixed`) with a
  summary in the report. See
  [QC flags](https://kharchenkolab.github.io/Baysor/latest/output_files/#qc-flags).
- **Expected-count matrices**, on by default: the Loom layer `/layers/expected`,
  `segmentation_counts_expected.tsv` with `--count-matrix-format tsv`, or
  `feature_matrix_expected.h5` with Parquet output; `--no-expected-counts`
  (config `[segmentation] expected_counts = false`) disables them and lowers
  memory.
- **Input validation for CSV, TSV and Parquet:** invalid coordinates, quality
  values, genes and rows are reported with column names and example rows; a
  few broken rows are dropped and more than `max(10, 0.1 % of the rows)` stop
  the run. `--ignore-input-errors` (config `[molecules] ignore_input_errors`)
  drops them and continues. See
  [Validation and error handling](https://kharchenkolab.github.io/Baysor/latest/inputs/#validation-and-error-handling).
- **`[molecules] coordinate_scale` and `z_coordinate_scale`** convert input
  units to micrometres (config keys only; the coordinate bounds are then in
  micrometres).
- **`--prior-fov-column`** makes column-prior cell IDs unique per field of
  view (CosMx `fov`), and `--unassigned-prior-label` sets the prior value that
  means "not assigned".
- **`run_info.json` records the version, git commit, command, thread count and
  input sizes**, also for failed runs; warnings and errors also go to stderr.
- Prior diagnostics in the log show coverage and coordinate bounds, a prior
  covering less than 1 % of the molecules stops with a unit hint, and the
  end-of-run stability information shows molecule reassignment and drift.

### Changed

- **The default cell polygons are `compact`, not `legacy`.** Without
  `[plotting] polygon_style`, the polygon files and the outlines in the HTML
  reports now come from the non-overlapping partition algorithm with each
  cell inside its convex hull grown by half a molecule spacing, instead of
  the Baysor 0.9 per-cell triangulation hulls that could overlap (the
  cpp-0.9.0 default). The polygon files grow a few times and the polygon
  stage costs about 1.2-1.5x; segmentation, cell tables, counts and colours
  do not change. `polygon_style = "compact"` reproduces the new default
  exactly. See
  [How the polygons are drawn](https://kharchenkolab.github.io/Baysor/latest/output_files/#how-the-polygons-are-drawn).

- **One memory model: the monolith estimate is gone.** `--dry-run`, the early
  warnings, the whole-section `louvain`/`leiden` warning, `sections.json`
  (`predicted_peak_bytes_whole` and per-section `predicted_peak_bytes`) and
  `run_info.json` all use the chunk plan's peak now. The old `Resource
  estimate` / `Resource check` log lines, the monolith `Model:` line and
  verdict, CPU-time and wall-time estimates, and the E-1 `monolith estimate
  above --memory-limit` routing are removed. `--dry-run` prints the plan's
  chunk table, the once-per-section stage peaks, the scratch estimate and one
  `Predicted peak RSS` with its binding stage and `Chunk verdict`; the early
  warning compares the run's predicted peak with --memory-limit and the
  available memory. The stage rows were refitted to the current code and are
  in `include/baysor/chunked/chunks.h`; the row cap uses the enabled per-chunk
  stages and the smallest workable limit is the larger of the per-chunk
  one-row floor (about 114 MiB with the default fast colours, set by the
  `.seg` write stage) and the section-wide stages charged on what they hold for
  the section (about 200 MiB on the 130 k crop, set by the NCV fit stage; on
  the whole 37 M-molecule CosMx lung section 1,214 MiB, set by the count
  matrices' per-cell state). A limit below it is refused. The per-chunk stages
  are never charged on the whole section's rows: a large section is cut into
  chunks, and the streamed fits' chunk terms are charged on the smallest chunk
  the planner may make; bounded samples (the NCV colours' Lab map on at most
  2 M rows) stop at their bound; the NCV fit's anchor/cell/halo/chunk terms
  saturate at their measured whole-slide caps; and the molecule table output
  stage is charged 3.4 MiB per chunk stream. Every one-chunk and chunked row
  of the E3 ladder is within predicted/measured 0.90-1.25. See
  [Large datasets and resources](https://kharchenkolab.github.io/Baysor/latest/resources/).

- **Large sections plan again under the default and lower
  `--memory-limit`.** The smallest workable limit now charges only the truly
  section-wide stages on what they hold for the section (fixed blocks, store
  prior-label tables, output per-cell state and bounded samples), never the
  per-chunk stages at the section's row count. The whole CosMx lung section
  (37 M molecules, 92 k prior labels) has a minimum of 1,214 MiB and plans
  3 chunks at the default 6 GiB; its section-wide stage models were corrected
  from whole-slide traces (count matrices per-cell state, streamed fits on the
  largest chunk, capped NCV fit, bounded NCV colour sample). Dry-run
  predictions, `run_info.json`/`sections.json` predicted peaks and the
  minimum change; the E3 ladder predictions and every data output stay
  identical.

- **A single one-chunk section run through the chunk line looks like the
  monolith to the user.** Its prior diagnostics (the retained-label counts and
  the molecule bounding box), the loader's prior lines, `scale` and
  `scale_std`, Morton-order, convergence, stability, expected-count, NCV
  calibration/variance and per-flag QC log lines keep the monolith's wording
  and values; the parameter dump records resolved plotting defaults and omits
  `[chunks]` unless a chunk option differs from its default; `sections.json`
  and `sections.png` have no chunk block, chunk id or plan notes; and the
  report has no *Split run* section, nav link or image-id shift (that section
  appears only for a run with more than one section or a section with more than
  one chunk). A prior-estimated scale with standard deviation 0 now keeps
  `scale_std = "0.000000"` as in the monolith (it was replaced by the default
  25%, which changed the results of such prior runs). A failed NCV stage is an
  optional stage with the monolith's message and exit code 3. Per-iteration
  EM lines are at debug on the chunk line too. Every chunk-line run's
  `run_info.json` now carries the `chunks` block and `peak_rss_bytes` (a
  one-chunk single section included); see
  [Output file formats](https://kharchenkolab.github.io/Baysor/latest/output_files/).
- **Every multi-section run goes through the chunk store and writes the merged
  output files directly.** With two or more tissue sections, a small section is
  one chunk and a large section is cut into chunks; the run writes one molecule
  table, cell statistics, count matrix, polygon files and report for the
  whole run, section after section. The merged files have the same bytes (the
  same `section` columns, union gene list and cell numbering). What changes
  for a user of a multi-section run:
  - there are no `sections/<id>/` directories, per-section logs, parameter
    dumps, reports, `section.json` markers or directory field in
    `run_info.json` (a fresh run into a directory holding an older build's
    numeric `sections/<id>/` directories removes them);
  - every such run uses scratch space of about the input size under
    `<output>/chunks` (or `--chunk-scratch`), removed at the end unless
    `--keep-scratch`; there is no resume point inside a chunk's segmentation
    loop (the resume unit is a chunk);
  - `--plot` writes one report for the run, sampled when the run exceeds the
    report memory cap, instead of one report per section;
  - `--no-independent-sections` means no section detection: the whole dataset is one
    section planned by `--memory-limit` like any other, with no
    `sections.png` / `sections.json`; a large `--memory-limit` runs every
    section as one chunk;
  - `--resume` keeps completed chunk results, accepts another thread count and
    named result-affecting errors, and redoes output steps when output-only
    options change (a changed `--ncv-method` or neighbourhood size segments
    the chunks again with the new fits); a failed step keeps the scratch;
  - a section that fails a dataset-level check (prior coverage below 1 %, 0
    cells) is recorded as `failed: <message>`, left out of the written files,
    the other sections are written and the run exits with code 3, and `--resume`
    keeps the finished work and retries it;
  - with `louvain`/`leiden`, a cut section runs as one chunk with a warning
    stating its estimated peak and stops only if that estimate exceeds
    available memory, for a single section and a multi-section run alike.
  `run_info.json` carries the per-section record (molecules, genes, cells,
  offsets, scale, iterations, time and status). See
  [Split runs](https://kharchenkolab.github.io/Baysor/latest/resources/#split-runs).
- **A section that fits one chunk no longer pays the chunk line's full
  copy-and-read overhead.** Its fast NCV calibration stops at its target round
  as the monolith's does instead of running all 100 rounds, and its resident
  noise fit builds the graph and distances in memory instead of writing and
  reading the `.nzg` cache. The data outputs stay byte-identical; a cut section
  and the streamed files under a tight `--memory-limit` keep the existing
  cache-file path.
- **Every `baysor run` goes through the chunk line; the second pipeline is
  gone.** A single section at or below the chunk cap is one chunk without halo
  and writes the same data files, log lines and report as before; a section
  above the cap is cut into chunks as before. What changes for every run:
  - every run uses a chunk scratch under `<output>/chunks` (or
    `--chunk-scratch`), removed at the end unless `--keep-scratch` is given,
    and resumes from that scratch with `--resume`; the resume unit is a chunk
    and there is no resume point inside a section's segmentation loop;
  - `run_info.json` always carries the `chunks` block and `peak_rss_bytes`;
  - `--no-independent-sections` means no section detection: the whole dataset is one section
    planned by `--memory-limit` like any other, with no `sections.png` /
    `sections.json`; a large `--memory-limit` runs every section as one chunk;
  - a section that would be cut with `louvain`/`leiden` runs whole as one chunk
    with a warning stating its estimated peak, for a single section and a
    multi-section run alike, and stops only if that estimate exceeds the host's
    memory;
  - a report of a run with one section and one chunk is sampled only when the
    report model's memory budget requires it (the 6-million-molecule cap
    applies to multi-section and multi-chunk runs); `--dry-run` always prints the
    chunk plan of the run that will execute, and the E-1 routing line is gone.
  See
  [Chunks of a large tissue section](https://kharchenkolab.github.io/Baysor/latest/resources/#chunks).
- **Chunked runs accept every prior type and, on a one-chunk section, every
  clustering method.** Image label masks and boundary tables are labelled in
  the store pass and behave like a column prior for cut sections too; a section
  that fits one chunk runs `louvain` and `leiden` on the loaded chunk and
  writes the same data outputs bit for bit. A section that would be cut into
  several chunks with `louvain`/`leiden` runs as one chunk with a warning
  stating its estimated peak and stops only if that estimate exceeds
  available memory, for a single section and a multi-section run alike. A
  one-chunk `louvain`/`leiden` run may peak like a full-section run of that
  section. A single-section run with an image or boundary prior above the chunk
  cap is cut into chunks, so its results come from the chunk line; the label
  image window is held in memory during the tables and store passes (windows
  are batched within a quarter of `--memory-limit`, and a boundary table's
  polygons are loaded once).
- **The resource estimate was refitted to the current code and then folded
  into the chunk plan's one model** (wave C C8, wave E E3): the constants now
  live in `include/baysor/chunked/chunks.h` and serve every prediction. The
  earlier monolith memory, CPU and wall-time model was removed in wave E; the
  CPU/wall-time terms and the 36 B per molecule expected-count term are no
  longer predicted (peak memory only). The chunk model's per-chunk and
  once-per-section stages were refitted to `BAYSOR_CHUNK_MEM_TRACE` runs of the
  current code (2D and 3D, 130 k to 4.4 M molecules, chunked and one-chunk),
  including the dense gene-panel terms and the halo/prior rows of the
  section-wide fits. See
  [Large datasets and resources](https://kharchenkolab.github.io/Baysor/latest/resources/).
- **Results no longer depend on the thread count or hash-map history.** The
  E-step uses the same per-chunk random-number streams at 1 thread as at more
  threads; the main prior-segment tie, the per-cell cluster mode and the
  history vote resolve exact ties to the smaller id; the last component is no
  longer exempt from the cluster penalty; the one-block noise fit sums its
  class sizes in row order; and `parallel_reduce` uses the same buckets at
  every thread count (NCV colours and the Louvain/Leiden basis). The
  deterministic 1-thread benchmark baselines change once.
- **Cell polygon files are deterministic and in cell order.** Polygons are
  written in ascending cell order with each ring starting at its smallest
  vertex and a fixed direction, so the files no longer depend on the standard
  library's hash order. The `legacy` style's duplicate-point jitter uses a
  fixed per-call seed instead of the run's random stream, so the polygons
  depend only on the molecule positions and labels and `--resume` in the
  finalisation writes the same files as an uninterrupted run. The padding of
  the one- and two-molecule cells and of the fallback bounding boxes reuses
  the jitter's nearest-neighbour distances instead of a second k-NN pass.
  The z layers of a 3D run are built in parallel on the thread pool (one layer
  at a time per worker).
- **Stain overviews read the TIFF pyramid.** A report or preview window at
  least 2× coarser than the stain image reads the coarsest reduced level of the
  TIFF's pyramid (OME-TIFF SubIFDs or the reduced pages of the top-level chain)
  instead of decoding the full-resolution image, so a whole-slide overview
  decodes a small fraction of the pixels. The overview pixels are the vendor's
  downsample and can differ slightly from the block mean of the full
  resolution; finer windows and images without a pyramid read the full
  resolution as before. See
  [Stain images](https://kharchenkolab.github.io/Baysor/latest/reports/#stain-images).
- **The chunked run's summary files changed format** while unreleased (chunk
  summary format 3): a chunked run finalises only its own scratch files, and
  files written by another build are refused with a clear message. No released
  version wrote that format.
- **Default iterations: `--iters auto`** replaces the fixed 500. It stops after
  a plateau and a final 50-iteration vote, capped at 500; `--iters auto:N` sets
  another cap and `--iters N` still runs exactly N iterations. Validation found
  15–37 % less CPU and about 2–3 % more cells, mostly small fragments;
  `--iters 500` keeps the old iteration count and vote window, but the other
  changes below still apply. See
  [Choosing `--iters`](https://kharchenkolab.github.io/Baysor/latest/run/#choosing-iters).
- **MRF molecule clustering stops** after 21 consecutive iterations in which at
  most 0.1 % of the molecules change their probabilities by at least 0.01,
  instead of waiting for the single largest change; clusters and segmentations
  can differ. Louvain and Leiden are unaffected.
- **Default NCV colours: `--ncv-method fast`** (config `[plotting] ncv_method`).
  Each gene gets one 3-D colour coordinate, averaged over the molecule graph
  for a calibrated number of rounds: no per-molecule neighbour search and no
  molecule UMAP, and the report draws no NCV manifold with `fast`. `full` is
  the previous method; `no` skips the colours and `--skip-ncv-color` is its
  synonym; the Julia values `ri`, `dense` and `sparse` are now an error. The
  colours differ between the two methods, the segmentation does not. See
  [NCV colours](https://kharchenkolab.github.io/Baysor/latest/reports/#ncv-colours).
- **Opt-in cell-polygon styles:** `[plotting] polygon_style = "smooth"`,
  `"compact"` or `"strict"` draw a partition of the plane (no overlaps, shared
  boundaries) instead of per-cell hulls. The default stays `legacy`, so
  existing outputs do not change. See
  [How the polygons are drawn](https://kharchenkolab.github.io/Baysor/latest/output_files/#how-the-polygons-are-drawn).
- **`run`, `preview` and `segfree` always process molecules in spatial order**
  (all per-molecule outputs stay in input row order). Results change from
  cpp-0.9.0 as a reordering of the input rows would; CPU time roughly halves
  on Atera-ordered slides. `preview` now fits the noise model with `run`'s
  10,000 EM iterations (it used 100), so `preview.html` and the `segfree`
  loom differ from earlier builds within the noise of the fit and the
  RNG-dependent colours.
- **One adjacency for the segmentation graph.** The graph stage uses the
  confidence stage's edges, so near-duplicate coordinates are jittered once
  per run in both the monolith and chunked runs; a one-chunk section writes the
  monolith's bytes on every input. Results change on data with near-duplicate
  points.
- **Automatic NCV neighbourhoods are capped at 400** unless
  `min_molecules_per_cell` is larger. Above 4,000 genes, NCV colours and
  Louvain/Leiden clustering differ from cpp-0.9.0; segmentation with MRF is
  unchanged. Explicit `[plotting] gene_composition_neighborhood` or `segfree -k`
  is not capped.
- **CosMx and MERSCOPE presets convert z-plane indices to micrometres** (0.8 µm
  and 1.5 µm per plane), changing 3D preset results;
  `[molecules] z_coordinate_scale` overrides the spacing. Ordinary inputs and
  Xenium are unchanged. See
  [Platforms](https://kharchenkolab.github.io/Baysor/latest/platforms/#z-coordinates-in-micrometres).
- **Lower peak memory** across loading, clustering, segmentation and output:
  about −50 % on a whole Atera kidney slide (estimated 389 → 197 GiB with the
  default settings).
- **Whole slides with more than 2³¹ molecules or graph edges are supported**
  instead of failing at loading (#187); count matrices, including the expected
  layer, also support more than 2³¹ non-zero entries. `preview` and `segfree`
  still stop with a clear error when their neighbourhood matrix would exceed
  it.
- **CSV/TSV tables, including `.gz` and `.zst`, are read in batches** with the
  filters and the crop applied during loading, so a crop of a whole slide no
  longer loads the full table into memory.
- **A section above the memory limit is chunked by default** (limit 6 GiB); a
  smaller section runs exactly as before and writes no scratch.
- **Unknown config sections and keys are an error** with a spelling suggestion;
  `--strict-config` and its warning mode are gone.
- **Interactive progress bars** replace per-iteration log lines
  (`BAYSOR_NO_PROGRESS=1` disables them, `BAYSOR_LOG_LEVEL=debug` restores the
  lines).
- **`--resume` accepts output-only changes:** every `[plotting]` key and the
  CLI output options that are not in the parameter dump. Such a run keeps the
  segmentation and writes only the outputs again; a changed segmentation
  parameter is still refused.
- **A failure in the NCV colours, the polygons or the report keeps the molecule
  table, cell statistics and count matrix and exits with code 3**, naming the
  failed step (also on out-of-memory). The output directory, log and parameter
  dump are created before loading, so early errors are logged.
- The report Summary states the two cell counts (cells with at least
  `min_molecules_per_cell` molecules and every row of the cell statistics,
  including fragments); the CSV itself is unchanged.
- `configs/xenium.toml` also excludes `UnassignedCodeword*`,
  `DeprecatedCodeword*` and `Intergenic_Region*` controls, changing results on
  Xenium Onboard Analysis 2.0+ data.
- A `[prior]` section without `type` keeps the platform preset's prior; without
  a platform flag it still means no prior. A positional `.zip` must be passed
  with `--atera` and is otherwise refused with a hint.
- Source builds need c-blosc2 for Atera input and OpenJPEG for JPEG 2000
  stains; conda, vcpkg/release and Docker dependencies include them.
- `molecules.parquet` and `cells.parquet` are written in row groups of
  1,048,576 rows (65,536 before); the content is unchanged.
- The molecule table has the same columns in every run: `molecules.parquet`
  keeps the input's `transcript_id` (uint64, first column) like
  `segmentation.csv`, and `is_noise` in `segmentation.csv` is always `true` /
  `false` (it was `1` / `0` without transcript IDs).
- **The chunked report's cell-level charts use the exact cell values** (the
  finalisation's fragments) instead of the 6-significant-digit cell table;
  `report.html` of a multi-chunk Legacy-style run changes in the last digits of
  those charts only.
- **A split run's noise model, clustering convergence and gene manifold** are
  the fits of the section with the most molecules (they were the first section's);
  the *Split run* section names that section.

- **The NCV distance floor comes from an even sample of all molecules**
  (100,000 molecules, or the pooled shares of a chunked section's chunks) instead
  of a full 2-neighbour pass over every molecule; the floor feeds the NCV
  colours, Louvain/Leiden and `segfree` alike.

- **One NCV anchor rule for the monolith and the chunks:** the hash-keyed
  per-bin sample over the confidence ladder replaces the exact spatial-bin
  selection (and its 16 M-candidate section copy); it is order-free, streamed
  and independent of the chunking, so anchors agree across chunkings and the
  section fit keeps no O(candidates) list.

- **A chunked section calibrates T on at most 8 chunks** spread evenly over the
  chunk order (the 20,000 calibration molecules are distributed over their
  core rows) instead of running 100 rounds on every chunk; T can move by a
  round or two on sections with more than 8 chunks.

- **The monolith's fast NCV Lab map is fitted on the same even sample as a
  chunked section** (at most 2,000,000 molecules, from `even_sample_ids` over
  the section's core rows) instead of every molecule.

- **The fast NCV Lab map's covariance and principal coordinates run on the
  thread pool** in fixed chunks (independent of the thread count); the
  covariance summation order changes in the last bits.

- **The start colour of genes without a fast NCV coordinate is computed once
  per section** in `fast_ncv_gene_coordinates` from the gene molecule counts and
  stored in the NCV model (chunked sections share it instead of recomputing it
  per chunk); the NCV model format is version 2 and a file of another version
  is refused with a clear message.

### Fixed

- **Fast NCV colours of a one-chunk section match the pre-chunk-line
  palette again.** The chunk line's Lab map now samples a one-chunk,
  one-section run's averaged coordinates in the monolith's spatial
  processing order (as it did before every run went through the chunk line),
  instead of the store's input row order. Above 2,000,000 molecules the two
  orders chose different Lab-map samples, which shifted the palette on whole
  slides (by one colour step on most datasets and to another rotation on
  `whole_seqfish_embryo1`).

- **`--memory-limit` is honoured when `-m` (`--min-molecules-per-cell`) is large.**
  The fast NCV colours' calibration held the neighbour table of its 20,000
  sample molecules (20,000 x k x 12 B, k from `-m`: 480 MiB at `-m 2000`), so a
  run with `-m 2000` peaked at 570-690 MiB whatever the plan predicted (820 k
  3D molecules at `--memory-limit 410M`: 685 MiB; now 279 MiB). The table is
  streamed in blocks of about 32 MiB with the same sums, so the colours are
  unchanged. The 3D chunk model's phase-1 row is refitted (111 MiB + 188 B per
  row, no cell term; it over-predicted a 3D chunk of 850 k rows by 1.7x), so a
  3D section is cut into fewer, larger chunks, and the monolith estimate of 3D
  data is refitted (+13 MiB and -61 B per molecule instead of +120 B; it
  over-predicted 820 k to 4.4 M molecules by 1.4-1.7x).
- A report without the run's stability statistics (a chunked section) shows no
  cell-count drift and no drift warning instead of the report's own estimate.
- Report quantiles use the shared linear-interpolation helper; a report number
  or colour limit can differ in the last digit.
- A stain image larger than the molecule area (`--image` with `--crop` or a
  filtered table) failed with "Compression algorithm does not support random
  access" and no report; the reader now decodes whole TIFF strips.
- Every warning and error was printed twice on a terminal; it is printed once
  (stderr keeps warnings and errors for pipelines).
- Opening a report with a section hash (`report.html#ds-insets` and others)
  rendered a blank page; the page paints before it scrolls to the section.
- Missing coordinates are no longer read as zero; null/empty prior labels and
  `UNASSIGNED`, `NaN`, `NA`, `null` and `none` are unassigned, not one giant
  cell.
- A run ending with 0 cells stops with a clear error instead of crashing in
  HDF5 and leaving partial files.
- Reports of 3D runs show one x/y-projected outline per cell instead of
  per-layer polygons (the polygon files are unchanged).
- `--dry-run`, `--crop auto` and the resource estimates accept CSV coordinates
  that switch from integer to exponent notation (CosMx WTx exports).
- Non-numeric `transcript_id` columns (MERSCOPE transcript names) no longer
  stop the run or become molecule IDs (#189), and text `cluster`/`confidence`
  columns are ignored with a message; `qv` is read only with `--min-qv`.
- Full disks and exceeded quotas are detected: files are written under a
  temporary name and renamed only when complete.
- Parameter dumps preserve finite coordinate bounds exactly instead of
  rounding to six significant digits.
- Migration hints for Julia-era flags, output-file paths passed to `run -o`,
  `JULIA_NUM_THREADS` and invalid `min_molecules_per_cell` values; the docs
  links in the log and the report point to the published site.

### Removed

- **`polygon_style = "legacy"` and `polygon_style = "smooth"`, with the
  Baysor 0.9 per-cell hull algorithm behind `legacy`.** The key accepts only
  `"compact"` (the new default, see Changed) and `"strict"`; a config that
  sets either removed value is refused with a message naming the two styles
  that exist. `smooth`, `compact` and `strict` were the opt-in styles of
  cpp-0.9.0, whose default was `legacy`, so the default polygons change
  with this release.
- The `nuclei_probs` input column is no longer read: it weighted the
  cell-centre estimate and the cell confidence, and a table that has it is
  segmented as if it did not.
- `--nuclei-genes`, `--cyto-genes` and the config keys `nuclei_genes` /
  `cyto_genes` (compartment segmentation was never implemented in C++), and
  `[plotting] min_pixels_per_cell` / `max_plot_size` (unused): the flags are
  unknown options and the keys are unknown-key errors.
- `--tol` and `[segmentation] tol`, with no exact replacement for the old
  stopping rule; the flag errors with a migration hint and the key suggests
  `iters = "auto"`. See
  [Migrating](https://kharchenkolab.github.io/Baysor/latest/migrating/).
- `--strict-config` and `[segmentation] strict_config`.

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
- Reduced segmentation memory by switching persistent section gene counts away from dense `double` storage.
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
