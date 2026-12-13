# Changelog

All notable changes to the C++ line of Baysor are documented here.

## [Unreleased]

### A run the chunk line cannot serve falls back to the monolith

A default run is chunked when a tissue piece is above the chunk cap (about 16 M
molecules at the default 6 GiB `--memory-limit`). A run with
`--cluster-method louvain|leiden` or an image or boundary prior stopped with an
error there, although the same command line worked in `cpp-0.9.0` on a machine
with enough memory. It now segments each piece in one run and logs a warning with
the predicted peak memory of that run; it stops only when the prediction exceeds
the memory the machine has available. `--cluster-method mrf|none` and a column
prior keep the chunks.

### Chunks of a large tissue piece: the fit graphs as the image they are read as

- **The two EM fits' graph caches now store the compact image the E-step and
  the noise sweep read instead of a half list they transposed on every read.**
  Step 3's encodings cut `.mrfg` to 12 B per row and `.nzg` to 15, but the
  reader had to expand the half list into the image again on every iteration,
  which cost 135 ns per row, 3-4x the 34-50 ns per row the smaller read saved:
  the streamed MRF iteration went from 3.60 to 5.50 s and the noise one from
  4.50 to 7.00 s on the 25.1 M crop, and the projected kidney MRF EM from 3.5
  to 6.1 h at 32 GiB. Both caches now store the image itself
  (`chunk-<id>.mrfg` version 5, `chunk-<id>.nzg` version 4): the core and
  long-row flags as bitmaps, the per-row word, entry and weight-slot counts as
  varints (the record blocks' own bases are their prefix sums), the image's
  entry words and back-offsets as they are, one weight index per slot and the
  chunk's weight table. That is 11 -> 25 B per row for `.mrfg` (38 before
  step 3) and 15 -> 28 for `.nzg` (49), and reading is a linear pass over the
  rows: the records from the counts, the words read straight into the graph's
  own word array, the slots through the table. No edge is decoded, so the read
  is within a few nanoseconds per row of its bytes and the streamed iterations
  are now at or below the step-2 times. The expansion runs once, when the
  cache is written. Every changed format is bumped, so a `--resume` of a store
  written by an older binary rebuilds its caches, and the results are
  byte-identical. Measurements, the byte-for-byte layout and the reasoning are
  in `notes/limited-memory/chunks/impl-io-3-encodings.md` ("Fast decode").

### Chunks of a large tissue piece: the EM scratch files in exact domain encodings

- **The two EM fits' scratch files now hold their values in the exact
  encodings their domains allow, so every iteration reads fewer bytes for the
  same doubles.** The store's coordinates are exact float32 values, so the
  fitted weights, confidences and k-th distances of a chunk take only tens of
  thousands of distinct values among millions of rows:
  - the MRF input `chunk-<id>.mrf` (version 2) stores the gene ids as 16-bit
    values (32-bit above 65536 genes) and the confidence as a 2-3 byte index
    into the chunk's table of its distinct values: 12 -> 4.1 B per row;
  - the fit graph `chunk-<id>.mrfg` (version 4) stores the graph as the encoded
    half list phase 1 already sorts: every undirected edge once, as a gap
    varint with the unit-weight flag in the low bit, one weight index per
    non-unit edge and the chunk's weight table, next to the core flags as a
    bitmap: 38 -> 12 B per row;
  - the noise cache `chunk-<id>.nzg` (version 3) stores the distances as a 2-3
    byte index into the chunk's table of their distinct values, the core and
    prior flags as bitmaps and the same encoded graph: 49 -> 15 B per row.
  The tables hold the values' bit patterns, so a reader rebuilds bit for bit
  the double the writer had and every EM sum keeps its bits. The fits expand
  the half list into the compact graph image they read before (two passes over
  the edges instead of the builder's three), so a streamed chunk's read drops
  from 50 to 15 B per row and its working set and stage peak stay as they were.
  A weight-index form of `MoleculeGraph` (the image's slots as table indices,
  26-28 B per row) is available and tested; the fits keep the doubles because
  the index costs a dependent random table load per neighbour. The results are
  byte-identical in resident, partial and files modes. The expansion is not
  free, though: on the 25.1 M crop's files mode the MRF iteration went from
  3.60 to 5.50 s and the noise one from 4.50 to 7.00 s (the resident iteration
  was unchanged), which the next entry fixes by storing the image itself. Every
  changed format is bumped, so a `--resume` of a store written by an older
  binary rebuilds its caches.

### Chunks of a large tissue piece: the EM loops keep what fits in memory

- **The noise and MRF EM loops now keep as much of their chunk data resident as
  `--memory-limit` allows instead of the all-or-nothing rule.** The old rule
  kept a whole class (all the MRF probabilities, or all the graphs and inputs)
  in memory only when it fit next to the stage's peak and within a quarter of
  the limit; on a 32 GiB kidney run that meant the 16.6 GiB of MRF
  probabilities went to files and were rewritten every iteration (1.76 TB of
  writes, 78 % of the run's writes). The loops now fill
  `budget = limit - 0.5 GiB - W x the largest chunk`, with `W` the new fitted
  "EM streamed chunk" model row (88 B per MRF row, 80 B per noise row), in the
  order MRF probabilities, whole chunks' MRF graphs and inputs, noise
  posteriors, whole chunks' `.nzg` caches. The two fits never hold their
  resident sets at the same time, so each fills the whole budget; every class
  fills chunk by chunk (so part of the probabilities can stay resident) and a
  chunk that does not fit is skipped. The plan
  depends on the limit and the model alone (not on the host's free memory), so
  two runs of the same plan keep the same data resident. `fits.json` records
  each loop's budget, resident chunks and resident bytes next to the
  per-iteration bytes, and `--dry-run` prints the residency plan next to the
  chunk table. Results stay byte-identical (all-resident, partial and files
  modes; see `notes/limited-memory/chunks/impl-io-2-residency.md`). A run
  without `--memory-limit` keeps the old fallback (half of the machine's
  available memory).

### Chunks of a large tissue piece: cheaper EM streaming

- **The MRF and noise EM loops stream their chunk files cheaply.** The
  `.mrfg` fit-graph cache (version 3) now holds the fit's compact graph as its
  byte image next to the core flags, and both EM loops read the image's arrays
  straight into the graph's own vectors: the half list is no longer expanded
  and the symmetric CSR is no longer rebuilt per chunk per iteration. Both
  loops keep one set of input, probability and image buffers sized to the
  largest chunk, so a streamed iteration allocates and faults no fresh zeroed
  vectors (the cause of 5.9 G minor page faults and 4.8 h of system CPU on the
  Atera kidney); the noise cache's image moves into the graph instead of being
  copied. A helper thread warms the next streamed chunk's files
  (`posix_fadvise(WILLNEED)`/`readahead`) while the current chunk computes, so
  the device reads overlap the E-step. On the 25.1 M-molecule kidney crop at
  `--memory-limit 4G` with cold reads emulated (`BAYSOR_TEST_EM_COLD_READS`,
  a test-only switch) a steady MRF iteration fell from 7.2 s to 2.8 s and a
  noise iteration from 6.3 s to 4.2 s, with byte-identical labels,
  confidences and trajectories; the run's minor page faults fell from 121 M to
  21 M. The stage model's EM rows drop to 105 B per MRF row and 145 B per
  noise row; a version 1/2 `.mrfg` cache is rebuilt on `--resume`. See
  [Chunks](docs/resources.md#chunks) and
  `notes/limited-memory/chunks/impl-io-1-streaming.md`.

### Resource estimate

- **The report stage's memory model is refitted.** Its fixed block was too
  small and its per-sample-row term too large: on the 25.1 M-molecule crop at
  `--memory-limit 4G` it measured 2.76 GiB against a predicted 2.15 GiB
  (ratio 0.78), while on the whole kidney it predicted 5.40 GiB against a
  measured 3.92 GiB. The report row now carries the rasters' state as its own
  fixed block (0.247 GiB of inset windows, on top of the 0.30 GiB base) and
  467 B per sample row and 101 B per cell, fitted on the current code's traces
  (the 25.1 M crop, `medium`, the kidney run 5) with the ovarian slide at 6 GiB
  as the out-of-sample check; the old cell term was four times the fitted one.
  Every traced report stage is now within 0.95-1.21 of the model, and the
  report sample stride at 4 GiB (the crop), 6 GiB (the ovarian slide) and
  32 GiB (the kidney) does not change (5, 21 and 181 rows). A limit below
  about 3 GiB gives a smaller report sample than before. See
  [Memory](docs/resources.md#memory) and
  `notes/limited-memory/chunks/impl-ncv-fast.md`.

### Chunks of a large tissue piece

- **Chunked pieces use the fast NCV colours too**, so a chunked run and a
  monolith run share one default. One colour model is fitted per piece: the
  gene vectors and the 3-D gene coordinates from the shared NCV basis, and T
  (the number of averaging rounds) calibrated over the chunks' graphs with the
  calibration molecules spread evenly over the piece. Every chunk averages its
  gene coordinates over its own core + halo graph for those T rounds into
  `chunk-<id>.ncvavg` (12 B per core row), and one piece-wide Lab map — fitted
  on an even sample of up to 2 M core rows — writes the hex colours into the
  chunks' `.seg` files before the stitch. The colours therefore have one scale
  across the piece. `--ncv-method full` keeps the chunked colours of earlier
  releases byte for byte (one NCV model per piece, projected by every chunk),
  and `--ncv-method no` (or `--skip-ncv-color`) skips them. The model file,
  `global-params-<piece>.ncv.bin`, is version 2; a version 1 model of an older
  store is refitted rather than mixed. The fast colours also add the memory
  stages `NCV calibration`, `NCV average` and `NCV colours` to the resource
  estimate. See [NCV colours](docs/reports.md#ncv-colours) and
  `notes/limited-memory/chunks/impl-ncv-fast.md`.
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
  statistics, QC inputs, polygons and the non-zero counts of the cells it
  keeps (the cell records and the polygons in `<store>/final/`). The piece's
  files then follow from the chunk files directly — the molecule table streams
  the chunks in input row order, the cell table streams the cell records in
  cell order a block at a time, the count matrix and the expected layer are
  rebuilt once from `chunk-<id>.fin` with the store's gene column and from the
  `.seg` expected-count block (each cell's rows belong to exactly one chunk,
  its keeper, and the finalisation records each chunk's non-zero count so the
  10x layout is sized before the first row), and the polygons are merged. A
  piece of one chunk (`--chunks-force`) writes today's output stage directly
  and is byte-identical to the monolith (molecule table, cell stats, polygons
  and the count matrix).
  Datasets of several pieces write each piece into `components/<id>/` and merge
  them like split runs; a piece below the budget in a partly chunked dataset
  goes through the same path as a single chunk. `run_info.json` gets a chunks
  block.
- `run --plot` now writes one `report.html` for the whole chunked run, in the
  same tabbed layout as a monolith's. Every chunk leaves a report summary next
  to its scratch results (a deterministic sample of its core molecules, exact
  counters, its convergence trace, its per-gene NCV sums and the outlines of
  the cells it keeps); the report stage merges the summaries (the sampled
  rows, the merged cell tables and the chunks' outlines as compact sidecars),
  so it never loads a whole piece. The page has a *Split run* section at the
  end of the Dataset Report tab: the schematic of the tissue pieces and
  chunks, the pieces/chunks table, the shared or independent parameters, the
  memory limit and the report sample. A one-chunk piece keeps every molecule
  and its report equals the monolith's apart from that section and the
  command; a cut piece keeps at most about 6 million molecules in the sample
  and weights the maps and displayed counts to the full run. The gene
  manifold is accumulated over every chunk's colour projection, so a chunk
  boundary cannot drop a gene; the molecule-clustering chart is the shared
  MRF fit's own per-iteration share above the stop tolerance, and the
  *Number of cells* chart sums the per-chunk traces. The report stage's own
  peak RSS is logged. The pixel budgets, the size bound and the mobile layout
  are unchanged.
- The dataset insets of a sampled chunked report now draw every molecule of
their windows. The windows are still chosen from the sample, but once they are
known the report streams the chunks that meet them again and keeps only the
rows inside (and the rows within one disc radius of the edge), so a one-in-K
sample no longer leaves the insets sparse. The extra rows are bounded at
400 000 per window (a denser window's caption says "N of M molecules drawn")
and the report model's fixed block grows by 0.15 GiB to hold them; the map,
chart and NCV-manifold sample is unchanged. A monolith and a one-chunk piece
already drew every molecule, and their reports are unchanged.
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
- `--resume` keeps a matching stitch and the finalised cell records of every
  chunk as well as the finished `.seg` files; a completed run removes the
  chunk scratch unless `--keep-scratch` is given.
- A chunked run's finalisation spends nearly all of its time in the boundary
  estimation, which runs once per chunk and once per z layer and sorts the
  chunk's rows by x and builds two k-d trees over them in every call: at 6 M
  rows it costs 7.7 µs/row against 3 µs at 0.8 M, because the arrays stop
  fitting in cache. The per-call work it does not need is gone (the second
  per-cell split, the two coordinate copies that fed the bounding-box scan,
  an allocation of one int per cell label just to find the maximum, and the
  admixture test that was repeated on every filtering iteration): −24 % of the
  stage per row, and the finalisation of the audit crop falls from 4.5 to
  3.6 µs/row. The cell table and the count matrices no longer go through
  per-chunk fragments and a k-way merge (13–14 GB of extra writes on the whole
  kidney), and the polygon and cell-table merges hold one block instead of a
  piece: dissolving the parquet reader's pre-buffering and returning Arrow's
  pool per file takes the kidney's 2.44 GiB polygon merge apart.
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

- The merged count matrices are written block by block: the hard counts and
  the `expected` layer stream from the chunks' fragments in cell order into
  Loom, 10x HDF5 and TSV, so the merge holds one cell block (a few MiB), not
  the piece's cell × gene matrix. On the ovarian slide the merge falls from
  3.08 GiB to 0.38 GiB, and the writer itself adds about 50 MiB (measurements
  in `notes/limited-memory/chunks/impl-dev-matrix.md`).
- The segmentation stage's model is refitted for the vote table: 0.55 GiB +
  170 B (was 0.60 GiB + 250 B); the measured points are 1.16 GiB at 3.9 M rows
  on `medium` and 2.93 GiB at 15.9 M rows on the ovarian. The MRF fit still
  sets the cap at 19,685,266 rows for 6 GiB.

- The noise model's EM no longer rebuilds the chunk's compact graph on every
  iteration: `chunk-<id>.nzg` holds the compact graph's byte image
  (`MoleculeGraph::serialize()`) next to the distances and the prior bit, so a
  reload is a read instead of a builder pass that visited every edge three
  times. On the 25.1 M-molecule kidney crop one iteration falls from 13.9 s to
  4.4 s (the builder was 10.7 s of it); the kidney's whole-slide EM
  extrapolates from 3 h 08 min to about 1 h 40 min. The cache format version
  is 2 (an older cache is rebuilt once); the probabilities keep their format.
- The exact quantiles of a chunked piece take two passes instead of three: the
  first pass's fine histograms also plan every bin the answers need (the
  derived quantities use the median's bin interval and the certified bracket
  of its MAD), and the single collect pass gathers them. A needed bin above
  the 4 M collect cap is refined into 2^20 sub-bins of its log range in the
  same pass instead of handing the whole stream to the narrowing path, so a
  whole-slide piece takes at most four passes for up to 2^31 values (the
  kidney's 12-pass, 36-minute quantile stage becomes three passes). The
  values are unchanged bit for bit.
- The MRF EM's `change_frac` counts core rows on both sides of the fraction:
  the numerator added the halo rows a chunk repeats, so it printed share
  values above 1 on chunked runs. The stop rule and the segmentation are
  unchanged; only the stored convergence trace (`profile_change_fracs`) now
  reads at most 1.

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
  top-level `report.html` is an overview with the map of the components and
  links to their own `report.html`. `--resume` keeps finished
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
  Format v6 also stores the quantile-stop trace and the clustering profiles
  that the report charts and the gene manifold read; it rejects v5 and older
  checkpoints and checkpoints stored in input row order: resume with the
  original binary or start a new run.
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
- Unknown config sections or keys are always an error with a spelling
  suggestion; `--strict-config` and its warning mode are gone.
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

- A `.zip` input must be passed with `--atera`: a positional `.zip` is now
  refused with a hint to that flag. The native Atera reader used to be
  selected by the suffix alone, which failed later with a column-name error.
- **New cell-polygon styles (opt-in; the default stays `legacy`).** With
  `[plotting] polygon_style = "smooth"` the polygons of a slice (2D data,
  each z-layer and the joined 3D polygons, also the report outlines) are one
  partition of the plane: neighbouring cells share one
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
  after a corridor opens any hole that holds another cell. With
  `[plotting] polygon_style = "smooth"` 0.5–3 % of
  the assigned molecules are drawn just outside their own polygon so that
  boundaries do not zigzag around single molecules; `"strict"` keeps them in
  and `"legacy"` restores the old polygons. **This line keeps `"legacy"` as the
  default**, so existing outputs and reports do not change; the partition
  styles are opt-in with `[plotting] polygon_style`. `"compact"` holds each cell within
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
  `--ncv-method`, `--skip-ncv-color`, `-o`, `--output-style`). Such a run logs the difference,
  keeps the checkpoint and writes only the outputs again; a change of a
  segmentation parameter is still refused. A `polygon_style` experiment no
  longer needs a second segmentation. See
  [checkpoints and resume](docs/checkpoints.md#output-only-changes).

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
- `[plotting] max_plot_size` is accepted but no longer used.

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
  names, no longer stop the run and are not mistaken for molecule IDs in
  `segmentation.csv` (#189). Likewise, a `cluster` or `confidence` column
  that holds text is ignored with a log message, instead of stopping the run
  (Parquet) or being read as missing values (CSV); `qv` is read only with
  `--min-qv`. Other columns are not read.
- Full disks and exceeded quotas are detected when writing outputs. Files
  are written under temporary names and renamed only when complete, instead
  of reporting success with truncated files.
- Parameter dumps preserve finite coordinate bounds exactly, instead of
  rounding to six significant digits.

### Removed

- The `nuclei_probs` input column is no longer read. It was a per-molecule
  probability of being in a nucleus that weighted the cell-centre estimate and
  set each cell's confidence; a table that has it is now segmented and
  reported as if the column were not there, and the column is left alone like
  any other unknown column. Inputs without the column are unaffected.
- `--nuclei-genes`, `--cyto-genes` and the config keys `[segmentation]
  nuclei_genes` / `cyto_genes` (compartment segmentation was never implemented
  in C++), and `[plotting] min_pixels_per_cell` / `max_plot_size` (accepted
  but unused). Delete them; the flags are now unknown options and a config
  with the keys fails as an unknown-key error.
- `--tol` and `[segmentation] tol`, with no exact replacement for the old
  stopping rule. The flag errors with a migration hint; the config key errors
  and suggests `iters = "auto"`.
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
