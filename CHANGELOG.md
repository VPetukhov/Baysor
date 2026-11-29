# Changelog

All notable changes to the C++ line of Baysor are documented here.

## [Unreleased]

### Chunks of a large tissue piece

- A tissue piece above the chunk cap is now planned as chunks from the 16 µm
  mass and ambient-mask grids of the detection pass. The default cut is the edge-weight seam planner of
  `notes/limited-memory/chunks/REPORT.md` §7 ("M2-noinf"): shape-planned
  strips, each cut the cheapest monotone staircase through the ambient mask,
  admissible only when it keeps the strip's chunk count; the straight
  shape-planned cut is `--chunk-planner shape`. With the exact balance
  (`--chunk-exact-balance`, C3b's mode) every cut places its target mass
  within one row of bins (a straight cut gets one jog, a seam the same
  adjustment), so a piece is cut into exactly `ceil(mass / T)` chunks unless
  the aspect guard forbids a cut — 68 chunks on the Atera kidney instead of
  78, 8 instead of 10 on the ovarian at T = 16 M, 235 instead of 291 on the
  Atera breast. The run's default is the soft target and the memory limit
  described below. Ownership is a 16 µm chunk label grid (`chunk_of(x, y)`), and
  empty bins join the nearest occupied bin of the piece.
- A chunk's halo now holds only the molecules within `h = 6 × scale` of its
  territory (the union of its 16 µm bin rectangles, `--chunk-halo`): the
  candidate bins are the ones whose rectangle comes within `h`, and a molecule
  in a candidate bin is written only when its own Euclidean distance is within
  `h`. Before, the whole `ceil(h / 16) + 1` bin dilation was copied, which on
  the kidney meant a 22.3 % halo instead of 9.3 %. A run writes the core
  and halo rows of every chunk in one streaming pass to a scratch store
  (`--chunk-scratch`, default `<output>/chunks`): coordinates, the piece's
  global gene ids, prior labels, input row numbers, core/halo flags,
  transcript ids and the preserved extra columns, with the gene and prior
  tables built exactly as the monolith loader builds them. Loading a chunk
  gives a `MoleculeData` equal to the monolith loader restricted to its rows.
  The plan is independent of row order and threads; a piece below the budget
  runs exactly as before and no file is written.
- The diagnostics show the layout: `components.png` draws the chunk borders
  and ids, `components.json` gets a `chunks` block, the log has a row per
  chunk (core/halo molecules, predicted peak), and `--dry-run` prints the
  plan, the predicted peak and the scratch space. A run above the budget
  writes the store, fits the piece's parameters, segments every chunk and
  stops before the stitching step (see below); `--chunks-run-monolith` writes
  the store and segments the whole dataset anyway. The memory budget now reads the process's own cgroup v2
  limit (a `systemd-run --scope -p MemoryMax=...` scope included), so the
  largest-chunk warning compares against the cap the run really has. Config:
  `[chunks] enabled, memory_limit, molecules, target, exact_balance, scratch,
  keep_scratch, halo, planner, shared_parameters, run_monolith`; CLI:
  `--memory-limit`, `--chunk-size`, `--chunk-target`,
  `--chunk-exact-balance`, `--chunk-scratch`, `--chunk-halo`,
  `--chunk-planner`, `--no-chunks`, `--chunks-independent-parameters`,
  `--keep-scratch`, `--chunks-run-monolith`.
- The chunks of a piece are now stitched and finalised, and a chunked run
  writes the piece's usual outputs. Every cell of a chunk's run is a version;
  two versions of neighbouring chunks match when each is the other's best
  partner by Jaccard index on the molecules both runs processed (at least 0.5),
  matches close transitively, and the version from the home chunk of the
  group's mean centroid is kept (the largest without one). Every molecule
  takes the kept version of its own run's cell; a molecule of an unmatched
  version takes the kept cell another run gave it (the largest if several), and
  the rest stay noise. The stitcher streams the store's rows in input row order
  and writes one label per store row (`chunk-<id>.fin`) and the kept cell of
  every local cell (`chunk-<id>.map`) plus `stitch.json` with the diagnostics.
  Each chunk is finalised once more with the final labels: today's cell
  statistics, QC inputs, polygons, count rows and expected-count rows for the
  cells it keeps (fragments in `<store>/final/`), and the piece's files are
  assembled from the fragments — the molecule table streams the chunks in
  input row order, the count rows follow the cells, a cell's expected rows are
  summed over its versions and the polygons are merged. A piece of one chunk
  (`--chunks-force`) writes today's output stage directly and is byte-identical
  to the monolith (molecule table, cell stats, polygons and the count matrix).
  Datasets of several pieces write each piece into `components/<id>/` and merge
  them like split runs; a piece below the budget in a partly chunked dataset
  goes through the same path as a single chunk. `run_info.json` gets a chunks
  block. The NCV colour column is still not computed for chunked pieces (they
  behave as `--skip-ncv-color`), and `--plot` is still refused.
- The chunks of a piece now start from the monolith's initial cells. The fits
  select the piece's initial cell centres exactly as `cell_centers_uniformly()`
  does on the whole piece — the molecules with confidence ≥ 0.25 sorted by
  their coordinate sum, ties in the monolith's processing order (the piece's
  Morton key, then the input row), `n_cells_init` evenly spaced ranks — by
  merging the chunks' sorted candidates (`centres-<piece>.bin`), and each chunk
  starts from the centres among its core and halo rows, in the monolith's
  order. Before, a chunk picked its own centres and got a share of the piece's
  count for its core rows only: other initial cells than the monolith's and
  ~12 % fewer per molecule on `medium`, which made the stitched segmentation
  match 2.4 (medium) to 4 (ovarian) points fewer monolith cells than a
  permuted monolith replicate everywhere, not only at the seams. A piece of one
  chunk is unchanged (it selects the monolith's centres itself).
- The shared noise fit of a piece of several chunks now uses the exact k-th
  neighbour distance of every core molecule. A chunk's halo holds every
  molecule within `h` of its territory, so a distance of at most `h` is exact;
  an isolated molecule whose neighbourhood reaches beyond the halo (e.g. on the
  glass) got a distance that was too large. Such molecules are few — 146 of
  120 M on the Xenium Prime ovarian slide — but they are the far tail of the
  noise component, and they moved its sigma by 1 %, every molecule's
  confidence by up to 4e-3 and the noise status of 1 % of the molecules in
  the segmentation. Their distance is now recomputed over the core rows of all
  chunks of the piece and replaces the phase-1 value before the quantiles and
  the fit; `fits.json` records their number (`far_distances`).
- `--resume` keeps a matching stitch and the finalisation fragments of every
  chunk as well as the finished `.seg` files; a completed run removes the
  chunk scratch unless `--keep-scratch` is given.
- A chunk's halo no longer holds molecules of another tissue piece: every
  piece is segmented on its own rows, exactly like a separate run.
- `--chunk-size` on a dataset with one large and one small piece now plans the
  small pieces as single chunks too, so all of the dataset's outputs are
  written by the chunked path.
- A molecule of a gene a piece does not keep (`--exclude-genes`,
  `--min-molecules-per-gene`) no longer aborts the store with "molecule ... is
  in no chunk": the gene check now comes before the chunk lookup, so the
  platform presets that exclude control probes work with chunked pieces.
- The chunks of a piece now share the parameters the monolith estimates from
  the whole piece. Phase 1 runs today's confidence stage per chunk (the k-th
  neighbour distances and the unfiltered graph with its edge lengths) and
  writes it to `chunk-<id>.nbr`; refined histograms of the core molecules'
  distances and of the piece's canonical edges give the exact start quantiles
  of the noise fit, the long-edge threshold and both `min_edge_length`
  values. The noise model is fitted by today's two-component EM over the chunk
  list: one pass over the chunks per iteration, core molecules only in the
  global M-step, the chunk's core and halo swept in place, the probabilities in
  memory or in one file per chunk. The fit does not depend on the thread count
  or on where the probabilities live; a piece that fits one chunk
  (`--chunks-force`) reproduces the monolith's `global_params.json` byte for
  byte, including the per-molecule confidences.
- A chunked run writes the piece's `global-params-<piece>.json` (the injection
  format of `--global-params`) and a `fits.json` with the fitted values and the
  phase timings. `--chunks-independent-parameters` fits every chunk on its own
  core and halo instead and writes `chunk-<id>.params.json` per chunk. Config:
  `[chunks] force_single` (developer control); CLI: `--chunks-force`.
- MRF molecule clustering is now fitted once for the whole chunked piece by
  the monolith's synchronous EM: the gene-pair matrix of the ICA start is
  summed over the chunks' core molecules, every iteration is one pass over the
  chunks (today's E-step on the chunk's graph, genes, confidences and stored
  probabilities, core-only profile sums and stop counts), and the global
  M-step plus quantile stop rule give the next profiles. The probabilities
  stay in memory or in one `chunk-<id>.mrfprobs` file per chunk with the same
  result, independent of the thread count. The trajectory of every E-step is
  written into the piece's `global-params-<piece>.json` for the chunk runs to
  replay; `--chunks-independent-parameters` fits every chunk's own MRF on its
  core and halo. A piece that fits one chunk reproduces the monolith's
  trajectory and labels bitwise; the second adjacency the graph stage builds
  after duplicate-point jitter is stored in `chunk-<id>.mgraph` for that.
- A chunked run now segments every chunk in memory, one at a time, with the
  piece's parameters: the confidence is the stored noise posterior (no
  neighbour search, no EM), the graph is the stored phase-1 graph filtered
  with the piece's thresholds, the molecule clusters are the piece's final MRF
  labels (no ICA, no EM), and `n_cells_init` is the chunk's share of the
  piece's count. Today's segmentation and result stage then run unchanged,
  and the chunk's local cells, assignment confidences, confidences, clusters,
  cell-stats row and expected-count matrix are written to `chunk-<id>.seg`
  (versioned, documented in `docs/output_files.md`). The run stops after the
  last chunk; stitching the chunks and the merged outputs are the next step.
  A piece that fits one chunk reproduces the monolith's labels, confidences,
  cell statistics and expected counts bit for bit (tested on the two quick
  identity datasets at 1 and 6 threads and by a unit test). With `--resume`, a
  finished `chunk-<id>.seg` whose inputs and options match is kept (a `.seg`
  of another run is reported, a truncated one is segmented again), and
  `--plot` is refused before the store is written.
- **The chunk cap now comes from a memory limit.** `--memory-limit` (default
  `6G`, a fixed value so that a plan does not depend on the machine) is the
  primary control: every stage that holds one chunk at a time (phase 1, the
  exact far distances, the noise fit, the initial cells, the MRF and NCV fits,
  the segmentation, the NCV projection, the `.seg` write and the
  finalisation) has its own model, `base + bytes × (core + halo)` rows,
  measured with `BAYSOR_CHUNK_MEM_TRACE=1` on the ovarian slide and the 3D
  Atera kidney with default settings, and a chunk must fit every one of them.
  The MRF fit binds (0.5 GiB + 300 B per row): the row cap (19,685,266 rows
  for 6 GiB) is divided by a 20 % halo reserve to give the core cap
  (16,404,388 molecules), and `--chunk-size`
  still overrides the core cap without lifting the cap on core + halo. The
  run warns when the machine has less memory available than the limit. The
  plan defaults to a **soft target** of `--chunk-target` (default 0.9) × the
  core cap: the chunk count comes from the target, and the seams may move mass
  between chunks as long as every core stays within the cap and keeps at
  least 40 % of its target. This is what buys the geometry study's fewer cut
  cells for about 15 % more chunks. `--chunk-exact-balance` (or
  `--chunk-target 1`) keeps C3b's exact balance and the minimal chunk count.
  After the exact halo, a chunk whose core + halo exceeds the row cap is split
  again and the halo is rebuilt; `components.json` records `split_chunks` and
  `split_rounds`. The predicted peak of a chunk is now the chunk model, not
  the whole-run resource model.
- Chunked pieces get comparable NCV colours again: the shared fit samples
  anchor molecules deterministically over the whole piece by input row number,
  every chunk computes the neighbourhood vectors of the anchors it owns from
  its core and halo, and today's colour fit runs once. The model (anchors, gene
  embedding, UMAP sample and its report coordinates, interpolation and LAB
  ranges) is stored next to the piece's parameters in
  `global-params-<piece>.ncv.bin`; every chunk projects its core molecules with
  it and writes the `#RRGGBB` colour into `chunk-<id>.seg` (format version 2).
  A piece that fits one chunk reproduces the monolith's colours bit for bit;
  in a cut piece only neighbourhoods crossing a seam see a truncated halo.
  The stitched molecule table of a cut piece carries every core molecule's
  colour in `ncv_color`. Louvain/Leiden clustering is refused for a chunked
  piece (MRF, none or `--no-chunks`).
- A default chunked run (MRF clustering and NCV colours on) stays within the
  memory limit in every stage: the chunk projects its NCV colours a block of
  molecules at a time (7 bytes per row instead of the vectors and strings of
  the whole chunk), the store pass hands Arrow's reader buffers back before
  the fits (2 GiB on the ovarian slide), the finalisation releases the chunk's
  molecules and segmentation before tracing its polygons (4.5 → 2.5 GiB for a
  15 M-row ovarian chunk) and returns freed pages after every chunk, and the
  fits keep their probabilities in memory only when
  they fit within `--memory-limit` next to the noise stage's peak.
  `BAYSOR_CHUNK_MEM_TRACE=1` logs the peak RSS of every stage of a chunked run.

### Global parameters as a file

- `baysor run --save-global-params FILE` writes the parameters the run
  estimates from all its molecules to JSON plus a binary profile trajectory
  (`<name>.profiles.bin`): the gene list and per-gene counts,
  `min_molecules_per_gene`, `scale`, `scale_std`, `n_cells_init` with the
  molecule count it refers to, the noise model, the graph's long-edge threshold
  and `min_edge_length` with their normalisation factor, and the MRF cluster
  profiles of every E-step. `--global-params FILE` injects them into another
  run: it uses the stored scale, scales `n_cells_init` by its own molecule
  count, skips the noise EM and the graph statistics, and replays the recorded
  E-steps without ICA, M-step or stopping rule. The log lists the injected
  parameters. A run with its own file reproduces every output byte for byte;
  without the two options nothing is written and every output is unchanged.
  The corresponding config keys are `[segmentation] global_params` and
  `save_global_params`.
- The confidence fit is split so that its final posterior is
  `noise_posterior(distances, params, min_confidence)`, reusable with a stored
  model; `normalize_points_inplace` reports its factor, and the graph builders
  accept fixed thresholds. `cluster_molecules_on_mrf` records its E-step
  profiles and can replay a recorded trajectory.

### Disconnected tissue pieces

- `baysor run` finds the disconnected tissue pieces of a slide (several
  sections on one slide) before it loads the molecules, with one streaming pass
  over the input (CSV, Parquet and Atera). The kept molecules are counted in
  16 µm bins; bins with at least 2.5 % of the median molecule's bin count
  (alone and over their 3 × 3 neighbourhood) are tissue, tissue closer than
  `--component-gap` (default 150 µm) is one component, and debris and the
  molecules on the glass go to the nearest component, so every molecule has
  exactly one. Pieces below the smaller of 1 % of the molecules and 50,000
  molecules, or below 0.2 mm² of tissue, are debris (specks, slivers) and join
  the nearest component; components are numbered by decreasing molecules. The
  split is conservative: dense tissue joined only by sparse tissue stays one
  component and is reported, since a split through tissue would change the
  segmentation of the cells there. The component of a molecule
  depends on its x and y only, not on the row order or the thread count.
- The log shows one line for a single piece, otherwise a table (molecules,
  share, bounding box, area, nearest other component, the predicted peak
  memory of each component run alone), with warnings for borderline pairs and
  for a largest component that would not fit into memory. The run writes
  `components.png` (map) and `components.json` (table and the partition, from
  which the component of any coordinate can be looked up). `--dry-run` prints
  the table from the pass that counts the molecules and writes nothing.
- The pass costs about as much as reading the coordinate and gene columns
  once: 0.5 s on a 2.25 M crop, 4 min on the 1.19 × 10⁹-molecule Atera kidney
  slide (66 MiB peak).
- With two or more components the run is split: each component is loaded
  alone (the component map is a row filter of the loader) and segmented on its
  own into `<output>/components/<id>/`, exactly as a separate run on its rows
  (its own gene filter, scale, initial cells, noise model, graph, clusters,
  NCV and iteration stop), one at a time, so the peak memory is that of the
  largest component. The outputs are then merged by streaming into the usual
  top-level files: a `component` column in the molecule table (right before
  `is_noise`, which stays last) and the cell statistics (last; a `component`
  column attribute in the Loom file), cells renumbered
  to be unique (`cell_<n>` of component *c* becomes `cell_<n + offset>`; the
  offsets are in `run_info.json`, whose new `components` block summarises each
  component), count matrices over the union of the genes, molecules grouped by
  component. `cluster` and `ncv_color` are per component. With `-p`, the
  top-level `segmentation_report.html` and `dataset_report.html` are an overview with the map of the
  components and links to their own reports. `--resume` keeps finished
  components; `--dry-run` reports the split and predicts the largest
  component's peak. A dataset with one component, or a run with
  `--no-components` / `[components] detect = false`, is unchanged.
- An ambient-RNA cloud on the glass no longer joins tissue pieces. The same
  streaming pass also fills a 2 µm count grid; the two-normal fit of Baysor's
  noise model on the equivalent k-NN distance of every cell's 3 × 3 local count
  gives a cut at four times the signal mean, and the tissue map is rebuilt from
  the cells above it, so only the sparse molecules leave the map (the size rule
  still counts all molecules, and no molecule is removed from the data). A
  piece must also hold the size rule's area of tissue at the dense-check
  threshold, so a clump of ambient RNA is debris. On by default; the log names
  the cut, `[components] mask = false` / `--no-component-mask` turns it off
  (then the partition is exactly the previous one), and a slide with a single
  density mode is unchanged. `components.json` gains the `mask` block.

### Performance

- The molecule graph is stored compactly: each neighbour is one 16-bit
  delta from its row's molecule (an int64 escape for the 1 % of far
  neighbours), rows are grouped in 16-row records, and each undirected edge
  has one weight slot, in the row of its smaller molecule (an edge weight of
  exactly 1.0, about 30 % of them, takes no slot; a 16-bit back-offset finds
  the slot, with a uint64 escape for 0.3 % of the entries). The compact graph
  is 37.1 B/molecule instead of 78.9 in the narrow mode (102.5 in the wide
  mode); the whole-kidney peak is estimated at 191 GiB fast and 199 GiB
  default, against 203 and 211 with one weight per direction and 234 and 243
  before the compact graph. The graph is built straight from the sorted edge
  list, the k-NN neighbour table no longer exists, and outputs are
  byte-identical. `BAYSOR_PLAIN_GRAPH=1` keeps the old layout as a reference.

### Spatial (Morton) molecule processing order

- `baysor run` now processes the molecules in a spatial order: a Morton
  (Z-order) sort of a grid of x/y cells. The cell size is chosen from the
  data's density (about 64 molecules per cell), so it works in any coordinate
  unit; molecules of one cell keep the input row order and 3D data is ordered
  by its x/y footprint. Nothing in the pipeline had spatial locality in memory
  before: Atera stores each 2 mm tile sorted by gene, so the neighbours of a
  molecule were millions of rows apart, and every stage paid for it. On kidney
  crops the CPU time per stage roughly halves (confidence, graph, the
  segmentation iterations and the polygons each). The result changes like it
  does for any other row order of the input (the assignment step draws from
  random streams keyed by the molecule index); hard MRF labels change in well
  under 0.1 % of the molecules.
- Every per-molecule output is written in the input row order: the molecule
  tables of all output styles, the clusters, the NCV colours and the
  per-molecule HTML report data. Per-cell outputs are unaffected.
- The spatial order is the only order: there is no option to keep the input
  row order of the table. The permutation costs one index per molecule (4 B in
  the narrow mode, 8 B with 64-bit molecule IDs) and does not depend on the
  thread count or on the ID width.
- Checkpoints keep format 3 and store their per-molecule state in the spatial
  order. A checkpoint of an earlier build that kept the input row order
  (format 1 or 2, or format 3 of a build with the removed input order) is
  refused with a message that says to run without `--resume`, because its
  state cannot be converted.

### Large slides (issue #187)

- The molecule graph (CSR adjacency list) uses 64-bit offsets and 64-bit
  edge counts. Whole slides with more than 2^31 Delaunay edges (roughly 360
  million molecules) no longer fail with `n_edges is too large for 32-bit
  indices`, and the confidence step no longer throws `cannot create
  std::vector larger than max_size()` on the same data. Results on data that
  already worked are byte-for-byte unchanged.
- The Delaunay edge list is filtered in place and its 30th-percentile length
  is selected with a partial sort, so a whole-slide graph does not need a
  second copy of the edge list.
- The 2,147,483,647-molecule limit is gone: inputs above it (a 10x Atera
  slide has 3.2 x 10^9 transcripts) run instead of stopping at load time.
  Counters, sizes, offsets and loop indices that address molecules are 64-bit
  everywhere, and the arrays whose elements are molecule IDs (adjacency lists,
  Delaunay edges, per-cell molecule groupings) use a type chosen once per run
  from the data size: 32-bit up to 2^31 - 1 molecules, 64-bit above. Data
  below the old limit keeps the 32-bit layout, so its results, memory and
  speed are unchanged; the wide path costs about 30-75 bytes per molecule (the
  edges per molecule: ~32 B in 2D, ~68 B in 3D).
  The hidden `BAYSOR_FORCE_WIDE_INDICES=1` switch now also forces the 64-bit
  molecule-ID instantiation, so the wide path is tested by every identity and
  benchmark run.
- Count matrices (hard counts and the `expected` layer) choose their sparse
  index width from the number of non-zeros: 32-bit below 2^31 non-zeros (the
  layout of earlier versions) and 64-bit above, so whole-slide count matrices
  are supported while smaller runs pay nothing. Checkpoints store either
  width and old checkpoints still load. `preview` and `segfree` build a full
  neighbourhood-composition matrix and stop with a clear message above 2^31
  non-zeros.
- The load-time guard is now an int64 arithmetic bound far above any real
  machine; `--dry-run` reports it. Only per-cell counters (component size,
  segment size, cell labels) stay 32-bit, with an explicit error if a single
  cell were ever to exceed them.

### Atera input

- `run`, `preview` and `segfree` accept `--atera` bundles, manifests or native
  `transcripts.zarr.zip` stores without conversion. Chunked zarr v2 in a STORED
  ZIP/ZIP64 is read in bounded memory with c-blosc2. Transcript IDs match 10x's
  pinned converter (grid-key order; stored IDs only when all tiles have them)
  and survive every filter unchanged. The preset uses gene-category control
  filtering and lossless packed 64-bit cell priors; no default quality cutoff is
  assumed. Uses c-blosc2 for transcript chunks in the conda, vcpkg/release
  and Docker dependencies.
- Decode the numcodecs Delta filter that 10x writes on stored transcript IDs
  (`<u8` values, `<i8` deltas). Chunk-local modular integer accumulation
  preserves descending IDs and the full uint64 range; other filters or filter
  chains fail explicitly. The legacy import CSV keeps Baysor's usual
  six-significant-digit coordinates: the transcript ID is the join key.

### Molecule clustering

- The MRF molecule-clustering EM now stops after 21 consecutive iterations in
  which at most 0.1 % of the molecules change their confidence-weighted
  probabilities by at least the tolerance (0.01). The old rule waited for the
  largest change to stay below it, so its iteration count grew with the number
  of molecules. The count is reduced per fixed chunk, so the result does not
  depend on the thread count. The end-of-run log and the per-iteration debug
  line report the share and the maximum change. Louvain, Leiden and all
  non-clustering code paths are unchanged.
- The MRF clustering EM keeps 24 instead of 64 bytes per molecule at the
  default four clusters. The probability array is stored as 32-bit float, and
  the E-step reads the neighbours' probabilities of the previous iteration
  from a 16-bit copy (level round(65535 p)) instead of a second double array.
  The update stays synchronous; neighbour sums, `exp`, normalisation, the
  expression profiles and all convergence statistics stay in double. Iteration
  counts and hard labels are those of the double EM up to the rounding of the
  copy (1.5e-5, the size of the existing 1e-5 cut-off of the neighbour sum),
  and the result is identical at every thread count. The soft assignments in
  `ClusteringResult` are float.

### Changed default outputs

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
  counts. Checkpoint format **v5** reflects the changed stored parameters;
  older checkpoints must be resumed with their original binary or restarted.

### Performance

- The automatic NCV neighbourhood size is capped at 400: `k = max(min(n_genes / 10,
  400), min_molecules_per_cell, 3)` (integer division). Whole-transcriptome
  panels above 4,000 genes no longer use k = genes / 10 (1,515 on a 15,150-gene
  sample, where NCV colours took 2-3 times longer than the segmentation). A
  larger `min_molecules_per_cell` still wins, an explicit
  `gene_composition_neighborhood` or `segfree -k` is never capped, and panels
  with at most 4,000 genes keep exactly the same k. Segmentation results are
  unchanged; NCV colours, Louvain/Leiden clustering (`spatial_k`) and `segfree`
  output differ for larger panels.
- Lower peak resident memory on large runs, with byte-identical results. The
  molecule-graph stage no longer holds the confidence-stage edge list, a second
  position matrix, the growth step of the edge vector, two sorted per-edge
  copies in `filter_long_edges()` and an edge-weight array (93-116 bytes per
  molecule less on the Atera kidney crops). The confidence posterior and hard
  calls are released after the scale check, the clustering soft assignment is
  released after clustering, and the assignment history, the BMM loop
  scratch, the MRF graph and the position matrix are released as soon as the
  segmentation result is copied out (the result stage drops by 56-133 bytes
  per molecule). The expected-count matrix no longer materializes a per-cell
  copy of its non-zeros, and freed pages are returned to the OS after the
  graph, clustering and segmentation stages (glibc). Inferred for a whole
  Atera kidney slide (1.08 x 10^9 molecules), the peak falls from 389 to 305
  GiB with default settings and from 344 to 289 GiB with `--cluster-method
  none --skip-ncv-color`. No algorithm, precision or default changed; outputs
  are byte-identical.
- Lower peak memory in the segmentation, confidence, graph and clustering
  stages, with byte-identical results. The history vote builds its result
  without a copy and runs after the loop scratch, the replaced assignment
  and the assignment history are released; the segmentation keeps one
  position matrix and lends it the input coordinates for the loop (restored
  bit for bit afterwards); one copy of the molecule-cluster labels instead
  of three; the confidence step's nearest-neighbour distances are released
  after the scale check unless `--plot` needs them. The confidence step
  hands its position matrix to the graph build and drops its edge list when
  the segmentation graph has to recompute it (jittered duplicates), the
  graph build frees its position matrix before the CSR build, and the MRF
  clustering computes the confidence-weighted neighbour weights per visit
  instead of keeping a per-edge mirror and frees the gene co-occurrence
  matrices before the EM. Inferred for a whole Atera kidney slide, the peak
  falls from 289 to 232 GiB with `--cluster-method none --skip-ncv-color` and
  from 305 to 237 GiB with default settings (-20 % and -22 %); the MRF
  clustering takes about 5 % more CPU per EM iteration.

### Added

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

### Changed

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
  - `run --plot` writes `dataset_report.html` and `segmentation_report.html`
    instead of `segmentation_plot.html` and `diagnostic_report.html`;
    `preview` writes the dataset report.
  - Dataset report: pan/zoom whole-dataset overview coloured by NCV (and by
    cluster, density, confidence, mean z), zoomed insets of the different
    tissue regions with cell outlines, density profiles with tile-seam
    detection, z distribution, noise model, per-gene and per-cluster maps.
  - Segmentation QC report: summary with automatic warnings, spatial QC maps
    (noise, assignment confidence, purity, molecules per cell, cell density,
    area, prior agreement, dominant cluster), a gallery of the worst and
    random spots, distributions and convergence.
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
