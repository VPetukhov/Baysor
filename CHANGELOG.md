# Changelog

All notable changes to the C++ line of Baysor are documented here.

## [Unreleased]

### Added

- Platform flags `--xenium`, `--cosmx`, `--merscope` and `--atera` for `run`,
  `preview` and `segfree`: read a vendor bundle or transcript file with the
  matching columns, units, control filters and vendor cells as the prior.
  Presets set `-m 50`, `--min-molecules-per-gene 10` and prior confidence
  `0.5`; config files and explicit flags override them. With a platform flag,
  the positional argument of `run` is the prior (`none` disables it).
  See [Platforms](https://kharchenkolab.github.io/Baysor/latest/platforms/).
- Native Atera input from bundles, `experiment.spatial` manifests and
  `transcripts.zarr.zip`, without conversion. Transcript IDs match 10x's
  converter and survive filtering unchanged, including Delta-encoded IDs.
  Control transcripts are excluded by gene category. There is no default
  quality cutoff; `--min-qv 20` reproduces 10x's high-quality counts.
  Unsupported encodings fail with an Atera-specific error.
- `--coordinate-scale` (config `[molecules] coordinate_scale`) converts x/y
  input units to micrometres; coordinate bounds are then in micrometres.
- `--prior-fov-column` (config `[prior] fov_column`) makes column-prior cell
  IDs unique per field of view, as needed for CosMx.
- Checkpoints, enabled by default: saved after molecule clustering, every
  30 minutes during segmentation and after segmentation. `--resume` continues
  an interrupted run; `--checkpoint-interval`, `--checkpoint-dir`,
  `--keep-checkpoints` and `--no-checkpoints` control saving. Successful runs
  remove their checkpoints. Ctrl-C or SIGTERM during the iterations saves a
  checkpoint and exits with code 130 or 143; the log gives the resume command.
  Format v5 rejects older checkpoints, including v4, and checkpoints stored
  in input row order: resume with the original binary or start a new run.
  See [Checkpoints and resume](https://kharchenkolab.github.io/Baysor/latest/checkpoints/).
- Stain images in `run` and `preview` reports: repeatable `--image NAME=PATH`,
  `--image-pixel-size` and `--image-origin`, or `[plotting] image_pixel_size`,
  `image_origin_x`, `image_origin_y` and `[plotting.images]` in config files.
  TIFF stacks are max-projected; JPEG 2000 TIFFs, including Xenium 2.0+ DAPI,
  need no conversion. `--xenium` attaches the DAPI focus image automatically.
  Images may be added or changed when resuming.
- `run --dry-run` predicts peak memory and CPU/wall time without segmenting or
  writing files. Every run logs the estimate after loading and warns when
  available system or cgroup memory is insufficient. Time estimates assume
  500 iterations, not a typical automatic stop or a custom iteration count.
  See [Large datasets and resources](https://kharchenkolab.github.io/Baysor/latest/resources/).
- `--crop auto` / `--crop auto:N` for `run` and `preview` selects a
  representative 2D or 3D window. `run` records its bounds in the parameter
  dump and reuses them with `--resume`.
- Per-cell `qc_flags` in CSV/Parquet cell statistics and the Loom count matrix,
  with `fragment_prior`, `fragment_unstable`, `merged_prior` and `admixed`
  flags and a summary in the segmentation report. Thresholds are configurable
  in `[qc]` and may change when resuming; flags do not change segmentation.
  See [QC flags](https://kharchenkolab.github.io/Baysor/latest/output_files/#qc-flags).
- Expected-count matrices, on by default alongside integer counts: Loom layer
  `/layers/expected`, `segmentation_counts_expected.tsv` with
  `--count-matrix-format tsv`, or `feature_matrix_expected.h5` with Parquet
  output. Molecules are shared between candidate cells by their probabilities
  over the final vote window. `--no-expected-counts` or
  `[segmentation] expected_counts = false` disables them and reduces memory.
  This setting must match when resuming.
- `run_info.json` records the version, git commit, command, thread count and
  input sizes, even for failed runs. Version and commit are logged at startup.
- `--strict-config` makes unknown config sections or keys an error; by default
  they produce a warning with a spelling suggestion.
- Input validation for CSV and Parquet: invalid coordinates, quality values,
  and genes are reported with column names and example rows.
  A few invalid rows are dropped; more than `max(10 rows, 0.1 % of rows)`
  stops the run. `--ignore-input-errors` (config `[molecules] ignore_input_errors`)
  drops invalid rows and continues with a warning.
- Prior diagnostics in the log show coverage and coordinate bounds. A prior
  covering less than 1 % of molecules now stops with a unit/coordinate hint,
  even with an explicit `--scale`. Scale and density checks warn about likely
  unit mismatches, and failed prior-based scale estimation names the prior.
- End-of-run stability information in the log and report shows molecule
  reassignment and cell-count drift, explaining why extra iterations need not
  improve the result.

### Changed

- Resource estimates now model the sample- and gene-dependent CPU cost of
  default fast NCV colours with no RSS factor; the previous CPU and 9 % RSS
  costs apply only to `--ncv-method full`.
- **Changed default:** `--ncv-method fast|full|no` for `run` and `preview`
  (config `[plotting] ncv_method`) chooses the NCV colours (`ncv_color`
  column and report colours). The new default `fast` gives each gene one
  3-D colour coordinate and averages them over the molecule graph, with the
  number of rounds calibrated to the NCV neighbourhood; it needs no
  per-molecule neighbour search and no molecule UMAP. `full` is the previous
  method, unchanged; `no` skips the colours, and `--skip-ncv-color` is now a
  synonym of `--ncv-method no`. Fast and full colours use different palettes;
  the segmentation is the same. With `fast`, the segmentation report shows no
  NCV manifold. The Julia values `ri`, `dense` and `sparse` of `ncv_method`,
  accepted and ignored so far, are now an error. The method may change when
  resuming. See [NCV colours](https://kharchenkolab.github.io/Baysor/latest/reports/#ncv-colours).
- Fast NCV colours now place the origin at the middle of the averaged colour
  cloud and rotate the a–b plane to fit sRGB, with one shared scale that keeps
  at most 3 % of the molecules outside the gamut. The colours are brighter
  and more varied than the previous median-centred map; only `ncv_color` and
  the NCV log lines change, not the segmentation. See
  [NCV colours](https://kharchenkolab.github.io/Baysor/latest/reports/#ncv-colours).
- **Changed default:** `--iters auto` replaces 500 fixed iterations, so
  segmentations differ from cpp-0.9.0. It stops after a plateau and a final
  50-iteration vote, capped at 500; `--iters auto:N` sets another cap and
  `--iters N` still runs exactly N iterations. Config `[segmentation] iters`
  accepts the same forms and defaults to `"auto"`. The vote now always uses
  50 iterations (all iterations for shorter runs), including for fixed counts.
  Validation found 15–37 % less whole-run CPU and about 2–3 % more cells on
  real data, mostly small fragments. `--iters 500` keeps the old iteration
  count and vote window, but the other result changes below still apply.
- **Changed default:** MRF molecule clustering stops after 21 consecutive
  iterations in which at most 0.1 % of molecules change their
  confidence-weighted cluster probabilities by at least 0.01, rather than
  waiting for the single largest change. Clusters and segmentations can
  differ from cpp-0.9.0; Louvain and Leiden are unaffected by this rule.
- **Changed default:** `run` always processes molecules in spatial order,
  which changes results from cpp-0.9.0 as reordering input rows would.
  CPU time in the main processing stages roughly halves on Atera-ordered
  kidney crops. All per-molecule outputs remain in input row order; there
  is no option to disable spatial processing.
- **Changed default:** automatic NCV neighbourhoods are capped at 400 unless
  `min_molecules_per_cell` is larger. Above 4,000 genes, NCV colours,
  Louvain/Leiden clustering and `segfree` output differ from cpp-0.9.0;
  segmentation with MRF is unchanged by this cap. Explicit
  `[plotting] gene_composition_neighborhood` or `segfree -k` is not capped.
- CosMx and MERSCOPE presets convert z-plane indices to micrometres using
  0.8 µm and 1.5 µm spacing respectively, changing 3D preset results.
  `--z-coordinate-scale` (config `[molecules] z_coordinate_scale`) overrides
  the spacing; use `1` for already-micron z. Ordinary inputs and Xenium are
  unchanged. See [Platforms](https://kharchenkolab.github.io/Baysor/latest/platforms/#z-coordinates-in-micrometres)
  for detection rules and integer-only micron tables.
- Lower peak memory across loading, clustering, segmentation and output.
  For a whole Atera kidney slide (1.08 billion molecules), estimated peak
  memory falls from 389 to about 197 GiB with default settings and from
  344 to about 175 GiB with `--cluster-method none --skip-ncv-color`.
- Whole slides with more than 2,147,483,647 molecules or 2³¹ graph edges
  are supported, instead of failing at loading or graph construction (#187).
  Count matrices, including expected counts, also support more than 2³¹
  non-zero entries. `preview` and `segfree` still stop with a clear error
  if their neighbourhood-composition matrix exceeds 2³¹ non-zero entries.
- CSV/TSV molecule tables, including `.gz` and `.zst`, are read in batches
  with filters and crops applied during loading. Cropping a whole slide no
  longer loads the full table into memory; compressed Xenium CSV fallbacks
  work without manual decompression.
- Offline, self-contained HTML reports with pan/zoom maps, tissue-region
  insets, spatial QC maps, warnings and convergence information. `run --plot`
  now writes `dataset_report.html` and `segmentation_report.html` instead of
  `segmentation_plot.html` and `diagnostic_report.html`; `preview` writes
  the dataset report. Reports support touch controls, use image orientation
  (y downwards) and remain bounded in size on large slides.
  `[plotting] max_plot_size` is accepted but no longer used.
  See [HTML reports](https://kharchenkolab.github.io/Baysor/latest/reports/).
- A failure in NCV colours, polygons or HTML reports preserves the molecule
  table, cell statistics and count matrix, and exits with code 3. Errors name
  the failed step, including out-of-memory failures.
- The output directory, log and parameter dump are created before loading,
  so early errors are logged; resumed runs append to the log. Warnings and
  errors also go to stderr, so pipelines retain the reason a run failed.
- Interactive progress bars replace per-iteration log lines. Set
  `BAYSOR_NO_PROGRESS=1` to disable the bars or `BAYSOR_LOG_LEVEL=debug`
  to restore per-iteration logging.
- `configs/xenium.toml` also excludes `UnassignedCodeword*`,
  `DeprecatedCodeword*` and `Intergenic_Region*` controls, changing results
  on Xenium Onboard Analysis 2.0+ data.
- A `[prior]` config section without `type` preserves the platform preset's
  prior; without a platform flag it still means no prior.
- Clearer migration hints for Julia-era flags, likely output-file paths
  passed to `run -o`, `JULIA_NUM_THREADS` and invalid
  `min_molecules_per_cell` values. Log and report documentation links point
  to the published site.
- Source builds require c-blosc2 for Atera input and OpenJPEG for JPEG 2000
  stains; conda, vcpkg/release and Docker dependencies include them.

### Fixed

- Missing coordinates are no longer read as zero; invalid rows follow the
  input-validation rules. Null/empty prior labels and `UNASSIGNED`, `NaN`,
  `NA`, `null` and `none` are treated as unassigned, not as one giant cell.
- Runs ending with 0 cells stop with a clear error before writing results,
  instead of crashing in HDF5 and leaving partial files.
- HTML reports of 3D runs show one x/y-projected outline per cell, rather
  than per-layer polygons. Polygon output files are unchanged.
- `--dry-run`, `--crop auto` and resource estimates accept CSV coordinates
  that switch from integer to exponent notation, as in CosMx WTx exports.
- Non-numeric `transcript_id` columns, such as MERSCOPE's gene-transcript
  names, are no longer mistaken for molecule IDs in `segmentation.csv`.
  The same applies to the other columns Baysor reads by itself when present
  (`cluster`, `confidence` and `nuclei_probs`, and `qv` when `--min-qv` is
  on): a `cluster`/`confidence`/`nuclei_probs` column that holds text is
  ignored instead of failing the run (Parquet) or feeding NaN into the
  segmentation (CSV), with one log line naming the ignored column. Values
  must be numbers in every row; anything else, including partly numeric
  values such as `12ab`, makes the column text. Columns Baysor does not use
  are not read at all.
- Full disks and exceeded quotas are detected when writing outputs. Files
  are written under temporary names and renamed only when complete, instead
  of reporting success with truncated files.
- Parameter dumps preserve finite coordinate bounds exactly, instead of
  rounding to six significant digits.

### Removed

- `--tol` and `[segmentation] tol`, with no exact replacement for the old
  stopping rule. The flag errors with a migration hint; the config key warns
  (errors with `--strict-config`) and suggests `iters = "auto"`.
  See the [migration guide](https://kharchenkolab.github.io/Baysor/latest/migrating/#iteration-default).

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
