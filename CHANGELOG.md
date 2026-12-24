# Changelog

All notable changes to the C++ line of Baysor are documented here.

## [Unreleased]

### Added

- Large datasets under a memory limit (default 6 GiB). Disconnected tissue sections run
  one at a time; larger sections are cut into chunks, with cells stitched across seams.
  With enough memory, each section runs whole; `louvain` and `leiden` always run whole.
  Outputs include `sections.json`, `sections.png` and one merged set of results.
  `--no-independent-sections` treats the data as one section, without these two files. See [Large datasets and resources](https://kharchenkolab.github.io/Baysor/latest/resources/).
- `--dry-run` prints the chunk plan, predicted peak memory and the predicted compressed
  on-disk size of the Loom count matrix as a low-high range (`Loom output`, with the
  estimated final cells) without segmenting. It exits with code 1 if no plan fits
  `--memory-limit`.
- `--resume` continues interrupted or failed runs from scratch files in `<output>/chunks`
  (`--chunk-scratch` changes the path). Every run needs scratch space; successful runs
  remove it unless `--keep-scratch` is set. Resume points are between chunks, not within
  segmentation. Output-only changes can reuse the segmentation. See [Resume and scratch](https://kharchenkolab.github.io/Baysor/latest/resume/).
- `--crop auto` / `--crop auto:N` picks a representative window for `run` and `preview`.
- Built-in gene filter, **on by default for panels of 1,000 genes or more**: genes that carry
  little cell-type signal are hidden from the segmentation model; every output keeps all genes.
  `--gene-filter-per-cluster 0 --gene-filter-top-n 0` turns it off. `gene_filter.tsv` lists the
  decision per gene. See [Built-in gene filter](https://kharchenkolab.github.io/Baysor/latest/inputs/#built-in-gene-filter).
- Experimental `--gene-map FILE` relabels, merges or hides (`NA`) genes for the segmentation only.
  See [Gene maps](https://kharchenkolab.github.io/Baysor/latest/inputs/#experimental-gene-maps).
- `--xenium`, `--cosmx`, `--merscope` and `--atera` read vendor bundles with their columns,
  units, control-gene filters and vendor cells as the prior. Atera input needs no conversion;
  it has no default quality cutoff (`--min-qv 20` matches 10x high-quality counts). See [Platforms](https://kharchenkolab.github.io/Baysor/latest/platforms/).
- Report stains: `--image NAME=PATH`, `--image-pixel-size`, `--image-origin`; Xenium DAPI
  is attached automatically. TIFF stacks are max-projected; JPEG 2000 TIFFs work directly.
- One offline `report.html` with Segmentation Statistics, Dataset Report and QC maps tabs,
  interactive charts, cell outlines and per-cell `qc_flags`. The NCV manifold adds gene points. See [Reports](https://kharchenkolab.github.io/Baysor/latest/reports/).
- Expected-count matrices (Loom layer `expected`, also TSV/HDF5) are on by default; `--no-expected-counts` disables them and reduces memory.
- Input validation reports bad rows with examples; a few are dropped, more stop the run.
  `--ignore-input-errors` drops them all and continues. Priors covering less than 1 % of
  molecules stop with a unit hint. See [Inputs](https://kharchenkolab.github.io/Baysor/latest/inputs/).
- `--prior-fov-column` distinguishes prior cell IDs by field of view; `--unassigned-prior-label`
  sets the unassigned value. `[molecules] coordinate_scale` and `z_coordinate_scale` convert units to micrometres.
- `run_info.json` records version, command, threads, inputs and peak memory, even on failure.
  Progress bars replace iteration logs (`BAYSOR_NO_PROGRESS=1` disables them).

### Changed

- Segmentations of large panels change by default because of the gene filter. Molecule clustering
  (`mrf`) changes for every dataset: the neighbour weight grows with `--n-clusters`
  (`--mrf-weight` is now its lower bound) and the updates are damped.
- Molecules of hidden genes are counted as one extra gene in neighbourhood compositions (NCV
  colours, `louvain`/`leiden`, `segfree`), and nowhere else.
- `-m` defaults to `auto`: `max(2, round(0.25 N))`, with `N` the molecules of a cell of radius `scale`
  from the prior segments (or the molecule density), estimated once per run after the scale, which
  `-m auto` does not change; the platform presets no longer set `-m 50`, and an explicit `-m` overrides it. See [Choose -m and scale](https://kharchenkolab.github.io/Baysor/latest/run/#choose-m-and-scale).
- Cell polygons form a non-overlapping partition: `[plotting] polygon_style` is `compact`
  (default) or `strict`. Files are larger and written in cell order. See [Polygons](https://kharchenkolab.github.io/Baysor/latest/output_files/#how-the-polygons-are-drawn).
- `--iters auto` stops at a plateau, capped at 500; `--iters auto:N` changes the cap.
  `--iters N` still runs exactly N iterations, but does not restore cpp-0.9.0 results.
- `--ncv-method fast` is the default for NCV colours; `full` is the previous method and
  `no` skips them. Colours change, segmentation does not; the NCV manifold needs `full`.
- Results differ from cpp-0.9.0: spatial processing order, a new MRF stopping rule and fixes
  for near-duplicate coordinates and noise fits change results. Thread counts no longer do.
  `preview` fits the noise model like `run`. Automatic NCV neighbourhoods are capped at 400
  above 4,000 genes (unless `min_molecules_per_cell` is larger), changing colours and
  Louvain/Leiden clusters; explicitly set neighbourhoods are not capped.
- Faster with lower peak memory: a whole Atera kidney slide (1.08 billion molecules) runs
  in about 20 hours with `--memory-limit 32G`. Runs support more than 2³¹ molecules, graph
  edges or count-matrix non-zero entries. CSV/TSV, including `.gz` and `.zst`, load in batches.
- Default threads follow the CPU affinity mask (SLURM, containers, `taskset`).
- Failed colour, polygon or report steps keep the molecule table, cell statistics and count
  matrix, and exit with code 3. Failed sections are omitted; other sections finish, with code 3.
- Unknown config sections and keys are errors with spelling suggestions.
- CosMx and MERSCOPE z-plane indices are converted to micrometres; `configs/xenium.toml`
  excludes more control codewords. Molecule table columns are consistent (`transcript_id`
  is kept, `is_noise` is `true`/`false`). Source builds need c-blosc2 (Atera) and OpenJPEG (JPEG 2000 stains).

### Fixed

- Text `transcript_id`, `cluster` or `confidence` columns no longer stop MERSCOPE runs (#189).
- Missing coordinates are not read as zero; empty or `NA` prior labels are unassigned.
- Runs with no cells give a clear error; a tissue section without a confident molecule
  is skipped with a warning (its molecules are noise) instead of crashing the run.
- Full disks are detected; files are renamed into place only when complete.
- 3D reports show one projected outline per cell; stains larger than the molecule area and
  section links work. Warnings appear once; stain overviews use TIFF pyramids to reduce decoding.

### Removed

- `nuclei_probs`, `--nuclei-genes`, `--cyto-genes`, `--tol`, `--strict-config`, and config keys
  `nuclei_genes`, `cyto_genes`, `tol`, `strict_config`, `min_pixels_per_cell`, `max_plot_size`.
  See [Migrating](https://kharchenkolab.github.io/Baysor/latest/migrating/) for errors and migration hints.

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
