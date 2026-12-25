# Large datasets and resources

Baysor keeps roughly 0.27 KB per molecule in memory (with the expected-count
matrix and the default NCV colours), so a whole Xenium slide with 10 M
transcripts needs about 2.6 GiB and about 45 CPU-minutes, roughly 10 minutes at
8 threads (see [Profiling](performance/profiling.md)). This page shows how to
predict peak memory before starting, how to get an early warning when a run
will not fit, and how to run on an automatically chosen representative window
of the data.

## Predict resources before a run: `--dry-run`

`baysor run --dry-run` takes the same arguments as a real run, prints the
peak-memory prediction and the [chunk plan](resources.md#chunks) of the run
that will execute, and exits without segmenting:

```bash
baysor run -m 50 -s 4.3 --dry-run molecules.parquet :prior
```

The output starts with the post-filter counts and options and the memory the
machine has available, then the tissue sections, the chunk plan and the predicted
peak RSS from the one memory model. For the legacy Loom count matrix it also
prints the predicted on-disk size of `segmentation_counts.loom` (`Loom output`:
the compressed file it would write — estimated final cells, genes and layers,
with the dense float32 payload it comes from) and warns above about 50 GiB,
naming `--output-style parquet` (the sparse 10x HDF5 matrix) as the
alternative. The final cells are not known before segmentation, so the dry run
estimates them from the kept molecules, the plan's initial cells, the tissue
density and the cell scale; the file size is predicted within about a factor of
two of the real file:

```
Dry run: estimating resources, no segmentation is performed.

  molecules        129,786  (kept after --min-qv, coordinate bounds and gene filters)
  genes            262  (after --min-molecules-per-gene and --exclude-genes)
  dimensions       2D
  threads          12
  NCV colours      fast
  plot report      off
  expected counts  on

Memory available     46.8 GiB   (MemAvailable 46.8 GiB)

Tissue sections: one section (129,786 molecules; gap threshold 150, bins of 16).
Tissue mask: 3x3 local count >= 6 (0.167 molecules/um^2, equivalent distance 6.56 um, signal mean 1.64 um, f = 4), 0.1% of the molecules dropped from the tissue map.

Chunk plan (dry run, written nowhere): 1 chunk for 129,786 molecules in 1 tissue section (core 129,786-129,786 molecules, halo 0%, largest chunk 129,786 molecules)
Prior cells: 579; geometric seams cross 0; snapped whole 579; left with the geometric rule: 0 too large (0 box, 0 molecules), 0 crossing sections, 0 no stored molecules, 0 no chunk; 61,181 unassigned molecules keep the geometric rule.
chunk  section  core molecules  halo molecules  initial cells  predicted peak  binding stage
 1  1  129,786  0  3,748  165 MiB  finalisation (2D)
Section-wide stages (chunk peak aside): store 101 MiB; stitch 92.3 MiB; cell stats 117 MiB; count matrices 121 MiB; molecule table 108 MiB; polygons 117 MiB; quantiles 140 MiB; noise fit 118 MiB; confidence 107 MiB; MRF fit 125 MiB; NCV fit 201 MiB; NCV calibration 111 MiB; NCV colours 112 MiB (binding: NCV fit).
Chunk scratch: about 36.3 MiB for 1 chunk file(s): ...
Predicted peak RSS   201 MiB   (binding stage: NCV fit)
Chunk verdict        fits: the run is predicted to peak at 201 MiB, within the available memory (46.8 GiB).
```

(Elided: the EM-residency lines between the chunk table and the section-wide
stages, and the fixed text after the scratch estimate; the `--dry-run` output
also lists the planned chunks of multi-chunk sections.)

The counts are the post-filter values the run will load: `-m` is not needed,
but `--min-qv`, the coordinate bounds, `--min-molecules-per-gene` and
`--exclude-genes` are applied. For Parquet input the row count comes from the
file footer and only the columns needed for the active filters are decoded, so
a dry run on a whole slide takes about a second. A CSV is streamed once. With
`--crop auto` the estimate is for the chosen window.

A dry run checks the options as a real run does (for example a positive `-m`,
the prior options, the stain image paths and the `--crop` value) and exits with
code 1 on an error, but it does not validate the input rows (null or `NaN`
values are only detected when a run loads the data). It writes nothing: no
output directory, log or parameter dump, also when `--resume` is given. It
exits with `1` when the plan is refused, as the run does.

The prediction is **peak memory only**. It covers the chunk store, the shared
fits (noise, MRF clustering and NCV colours), the per-chunk segmentation and
the outputs and reports; `--ncv-method no` removes the colour stages,
`--ncv-method full` swaps the fast colour calibration for the full projection,
`-p`/`--plot` adds the report stage, `louvain`/`leiden` adds the whole-section
graph clustering stage and a prior adds its resident tables. The older
CPU time and wall time are not predicted; use the
[profiling numbers](performance/profiling.md) for sizing them.

The dry run is a prediction, not a promise: it uses the model below. On the
fitted ladder (2D and 3D, 130 k to 4.4 M molecules, chunked and one-chunk
runs, NCV `fast`/`full`/`no`, `--plot`, `-m 2000`) the predicted/measured peak
ratio is 0.90-1.22 for every run and none is below 0.90. The graph-clustering
stage (`louvain`/`leiden`) has a separate band fitted to 24 threads: at 12-24
threads the ratio is 1.00-1.55, and at 1-6 threads it is at most 1.55 or
exceeds the measured peak by at most 350 MiB, whichever is larger.

## The model

One memory model predicts every peak: the chunk plan's chunk peaks, the
section-wide stages, `--dry-run` and its chunk verdict, the early warnings, the
whole-section graph-clustering warning, and the `predicted_peak_bytes` fields
of `sections.json` and `run_info.json`. The stage rows are in
`include/baysor/chunked/chunks.h` and were refitted to
`BAYSOR_CHUNK_MEM_TRACE` runs of the current code: the 2D ladder (130 k, 150 k,
550 k and 2 M crops, 262-17,533 genes, priors including a 5 k-gene panel, NCV
`fast`/`full`/`no`, `--plot`, `-m 2000`, Louvain), the 3D ladder (130 k to
4.4 M molecules, `-m 2000` included) and cut sections of both (5-25 chunks).

A stage's predicted peak is

```
floor + gene[linear] + gene_squared(g) + prior + base + raster
      + bytes per section row        x section rows
      + bytes per largest-chunk row x the largest chunk's (core + halo) rows
      + bytes per halo row          x the section's halo rows
      + bytes per cell               x initial cells
      + wide bytes per row          x a chunk's rows above a width limit
      + max(bytes per anchor x anchors,                                    (graph clustering)
            bytes per anchor neighbour x anchors x min(spatial_k, genes))
```

with non-negative terms per stage. There is one model, not a one-chunk branch:
for a one-chunk section the section's rows and the largest chunk's rows are the
same; for a cut section the stages that stream one chunk at a time are charged on
the largest chunk's rows, the stages that hold the section's colour basis or
output state on the section's rows, and the cell term on the section's predicted
initial cells. The per-chunk stages are evaluated for each chunk separately
and the run/plan peak is the largest of every chunk and every section-wide stage
that the options enable.

**Per-chunk stages** (`rows` = the chunk's core + halo rows, `cells` = its
predicted initial cells):

| stage | floor | per row | per cell | gate |
|---|---:|---:|---:|---|
| phase 1 (2D: k-d tree, neighbours, adjacency) | 91.3 MiB | 277 B | – | always |
| phase 1 (3D) | 104.7 MiB | 199 B | – | 3D |
| segmentation (load, BMM) | 102.1 MiB | 169 B | – | always |
| NCV averaging (`--ncv-method fast`) | 102.2 MiB | 174 B | 785 B | fast colours |
| NCV projection (`--ncv-method full`) | 157.3 MiB | 166 B | – | full colours |
| `.seg` write | 113.6 MiB | 139 B | 66 B | always |
| finalisation (2D: cell stats, counts, polygons of one chunk) | 120 MiB | 320 B | 1.6 kB, at most 0.1 cells per row | always |
| finalisation (3D, with the per-z-layer polygons) | 120 MiB | 375 B | 8 kB, at most 0.075 cells per row | 3D |

**Once-per-section stages** (evaluated once per section; the largest chunk's rows
and the section's halo rows are used where the stage streams the chunks):

| stage | floor | section row | largest-chunk row | halo row | cell | gene panel | gate |
|---|---:|---:|---:|---:|---:|---|---|
| store | 99.4 MiB | 2.4 B | – | – | 2.24 kB per prior label | – | always |
| report | 153.3 MiB | 238 B per sample row | – | – | 101 B | – | `--plot` |
| stitch | 91.0 MiB | – | – | – | 337 B | – | always |
| cell stats | 114.2 MiB | – | 15.7 B | – | 127.6 B | – | always |
| count matrices | 120.6 MiB | – | 34 B | – | 80 B | – | always |
| molecule table | 101.6 MiB | – | 21.7 B | – | – | – | always (+3.4 MiB per chunk stream) |
| polygons | 114.2 MiB | – | 15.7 B | – | 127.6 B | – | always |
| merge: sections | 120.0 MiB | – | – | – | 390 B | – | multi-section |
| far distances | 107.2 MiB | – | 26.5 B | – | – | – | >1 chunk |
| quantiles | 130.0 MiB | – | 80.8 B | – | – | – | always |
| noise fit (one-chunk piece) | 96.3 MiB | 2.0 B | 173 B | – | – | – | always |
| noise fit (cut piece; EM residency) | 96.3 MiB + 20 B/largest row | 2.0 B | 80 B streamed (17.5 B all resident) | – | 48 B/row resident (56 B with a prior) | – | always |
| confidence | 95.9 MiB | – | 88.8 B | – | – | – | always |
| initial cells | 108.0 MiB | – | 46.3 B | – | – | – | >1 chunk |
| MRF profile fit (one-chunk piece) | 98.3 MiB | – | 202 B | – | – | 18.4 B x min(genes, 3000)² (dense only) | MRF |
| MRF profile fit (cut piece; EM residency) | 98.3 MiB | – | 88 B streamed (44 B all resident) | – | 50 B/row resident | 18.4 B x min(genes, 3000)² (dense only) | MRF |
| NCV colour fit | 140.0 MiB + 34.0 MiB with a prior | 3.0 B | 184 B (capped at 10.1 M rows) | 72.6 B (capped at 668 k rows) | 293 B (capped at 197,742 cells) | 20.4 B x min(genes, 2500)² | colours on (+1.25 MiB per chunk of the section) |
| NCV calibration | 110.1 MiB | – | 10.4 B | – | – | – | fast colours |
| NCV colours | 97.2 MiB | – | 32.7 B | – | – | 90.8 B x min(rows, 2,000,000) bounded Lab sample | fast colours |
| graph clustering | 114 MiB | 151 B | – | – | 4.7 kB per anchor, or 7.8 B per anchor-neighbour slot | – | Louvain/Leiden (fitted to 24 threads) |

`store` stores its tables per prior label; `--dry-run` charges it
with the plan's prior-label count. Phase 1 also charges a run-wide 1 kB per
prior label: the retained prior tables of a column or image prior stay resident
when the first chunks are fitted (the whole-slide traces show 0.4-1.5 kB per
label at the phase-1 floor). The large gene-panel terms apply only on the
dense path (`genes <= 3000` for the MRF fit, and capped
at 2,500 genes for the NCV fit), so a 17,533-gene panel does not grow
quadratically; `-m 2000` is handled by the cell term and the same model. The
graph-clustering stage works on the section's basis anchors: at most
`min(section rows, --cluster-basis-sample-size)` molecules (100,000 by default),
each holding up to min(spatial k, genes) neighbourhood count entries. Its row
is fitted to the `BAYSOR_CHUNK_MEM_TRACE` ladder (44 k-6.1 M molecules, 239-18,935
genes, spatial k 20-1,900, basis samples 20 k-300 k, 2D and 3D, Louvain and
Leiden, NCV `fast`/`full`/`no`; crops of CosMx, Xenium, MERFISH and simulated
sections, plus 4-6 M-molecule one-section runs). The per-molecule part is the
positions, the 20-dimensional vectors and cluster labels; the per-anchor part
covers the anchors' vectors, confidence, kNN graph and resolution attempts, and
the per-slot part the anchors' sparse neighbourhood count matrices. The
neighbourhood size is the run's resolved `[plotting] gene_composition_neighborhood`
(including its automatic default) and the anchor count follows
`--cluster-basis-sample-size`. The anchor graph/partition phase and the anchor
neighbourhood-matrix phase are sequential; the row charges the larger of their
two anchor terms on top of the floor and the section rows. The row is fitted
to the ladder at 24 threads; its real peak falls with fewer threads (at 1
thread it is 44-95% of the 24-thread peak across the quick, small-panel, 1M and
strec ladder) and is untested above 24 threads.

For a cut section (more than one chunk), the noise and MRF fits are predicted
from the same fill rule the fits use at run time (plan_chunk_em_residency()):
the limit's budget (limit - 0.5 GiB - retained baseline - the fits' floor of
20 B and one streamed chunk at the measured streamed working set, per row of
the largest chunk) keeps whole-chunk caches resident in chunk
order after the posteriors/probabilities; the peak is the floors plus the
retained baseline plus the resident set plus the streamed working set of the
largest chunk, or the all-resident scratch when every chunk fits. The retained
baseline is 3 B per planned core+halo row of the cut piece: on the 120 M
Xenium ovarian slide it is 0.41-0.43 GiB at the 55- and 67-chunk plans
(0.38-0.42 GiB measured in the traces: phase 1's per-chunk prior counts and the
allocator arenas the phase-1 chunks, quantiles and cache writes leave mapped),
while a small section carries only a few MiB. The fill rule keeps that
baseline free, so the resident caches shrink by it and a streamed fit's peak
does not exceed the limit by the retained heap; a fully resident fit adds no
peak term. The old single `bytes per largest-chunk row` rows remain the
one-chunk fit (they include the phase-1 arrays a one-chunk section keeps for
the noise fit). On the whole-slide traces the cut-piece fits were under-predicted
by the one-chunk row: the 37 M CosMx lung section at twice its minimum peaked
in the noise fit at 2.25 GiB and at 6 GiB in the MRF fit at 2.97 GiB, while the
residency model predicts both within 5 %.

The finalisation peaks in the cell polygons of the chunk (the partition
triangulation, its subdivision and the cell envelopes); in 3D the per-z-layer polygons are built in parallel after
the joined ones, and the worker threads' allocator arenas keep about a quarter
of that peak. The rows are fitted on the traced finalisation of the memory
ladder (130 k-4.4 M rows, 2D and 3D, with and without a prior) and of the
whole-slide runs (whole_cosmx_colon_r1000, whole_cosmx_lung_nsclc,
whole_xenium_ovarian_prime5k, whole_hybiss_lung). The polygons grow with the
cells, but a small `-m` plans more initial cells than the run ends with, so at
most 0.1 (2D) and 0.075 (3D) cells per row are charged. The per-row cost
depends on the data more than the rows and cells tell: small, densely packed
cells (the HybISS lung, about 22 molecules per final cell) cost about 465 B
per row, large ones (the CosMx lung, about 176) about 300 B, with the same
initial cells per row. The 2D row is fitted so that the dense case is not
under-predicted, and over-predicts the sparse one by up to about 1.5 times.

The row cap for `--memory-limit` uses the per-chunk stage rows:
the row-cap helper in `include/baysor/chunked/chunks.h` finds the largest
number of core + halo rows every enabled per-chunk stage holds within the
limit. **A plan whose predicted peak is above the limit is never run:** when
the planned peak exceeds `--memory-limit`, the planner cuts the chunks finer
(shrinking the row/core budget while the prediction falls) and accepts the
finer plan only if its predicted peak is at or below the limit; if no finer
plan fits, the run (and a dry run) is refused. The **minimum workable limit**
is the smallest limit at which a plan exists and its predicted peak fits: the
planner searches it from the model's per-chunk one-row floor upward when a run
is below it. It accounts for the per-chunk floors, the run-wide sections'
fixed blocks and gene panels, the **store**'s per-prior-label tables, the
output stages' per-cell state, the finalisation's polygons, the bounded
samples and the streamed EM residency (where the retained caches and the
chunk streams must fit the limit); a streamed fit's working set is never
charged on the whole section's rows. With the default fast colours on the
130 k Xenium crop the smallest workable limit is still about **200 MiB** (the
section-wide NCV fit stage: 211,240,347 B with the identity prior command; the
one-row `.seg` write floor alone is 113.6 MiB). On the whole 37 M-molecule
CosMx lung section the minimum is set by the stitch output's per-cell state
(about 0.8 GiB), far below the one-chunk phase-1 prediction (10.27 GiB); the
default 6 GiB limit therefore plans 3 chunks instead of refusing the section.
On the 120 M-molecule Xenium ovarian slide with its 400,102 prior labels the
minimum is **1,292,894,208 B (1,233 MiB)**, set by the store's per-prior-label
tables; one MiB below it is refused and at it the dry run plans 67 chunks with a
predicted peak at or below the minimum.

### How accurate is it?

On the fitted ladder of the current binary, predicted/measured peak RSS
(`/usr/bin/time -v`, untraced) is:

| group | points | predicted / measured |
| --- | ---: | --- |
| one-chunk 2D (130 k to 2 M, 262-17,533 genes, NCV fast/full/no, `--plot`, `-m 2000`, Louvain, min-limit runs) | 20 | 0.92-1.22 |
| one-chunk 3D (130 k to 4.4 M, `-m 2000` included, min-limit run) | 11 | 0.97-1.20 |
| chunked 2D and 3D (2-25 chunks, 2 G limit, explicit chunk sizes) | 15 | 0.92-1.18 |
| held out from the stage trace fits (`xq-t1`, `sc-600M-m100`, `mf-one-m2000-410M`) | 3 | 1.05-1.18 |
| graph clustering at 12-24 threads (24-thread fit; 44 k to 6.1 M molecules, 239-18,935 genes, spatial k 20-1,900, basis 20 k-300 k, 2D/3D, Louvain/Leiden, NCV fast/full/no) | 45 | 1.00-1.55 |

Every ladder row outside graph clustering is inside 0.90-1.22 and none is
below 0.90. The graph-clustering row is fitted to 24 threads: at 12-24 threads
it is 1.00-1.55; at 1-6 threads the ratio is at most 1.55 or the excess is at
most 350 MiB, whichever is larger. Peak memory does not depend on the host
load; for stages other than graph clustering it does not depend on the thread
count either (measured within ±5 % from 1 to 24 threads). The graph-clustering
stage is fitted to 24 threads; its real peak falls with fewer threads (at 1
thread it is 44-95% of the 24-thread peak across the quick, small-panel, 1M and
strec ladder) and it is untested above 24 threads.

What the model does not capture: CPU time and wall time (no prediction is
printed any more), thread counts above 24 for graph clustering or outside the
±5 % independence of the other stages, pathological datasets whose fits or
clustering neighbourhoods differ strongly from the ladder, and datasets far
beyond the measured sizes (the 3D ladder ends at 4.4 M molecules; the
graph-clustering row is measured to 6.1 M molecules and 300 k basis anchors).

## Early warning during a run

When the chunk plan is made (after loading the tables, before the store), the
run logs the plan and warns when the plan's predicted peak or the limit does
not fit the machine:

```
[warn] Chunk plan: --memory-limit is 6.00 GiB but the machine has 1.90 GiB available; a chunk that reaches the limit may not fit.
[warn] Chunk plan: the run is predicted to peak at 2.62 GiB (NCV fit) against 1.90 GiB available; use a smaller --memory-limit or [chunks] molecules.
[warn] Chunk plan: the run is predicted to peak at 2.62 GiB (NCV fit) above the memory limit of 2.00 GiB; this run may exceed the limit.
```

The same comparison is printed by `--dry-run` as the `Chunk verdict` lines. The
budget is `/proc/meminfo` `MemAvailable`, or the remaining cgroup v2 headroom
(`memory.max - memory.current`) when the process runs in a limited cgroup,
whichever is smaller. The old after-load `Resource estimate` / `Resource check`
lines and their advice are gone.

Remedies, in the order that usually helps most:

- use [`--crop auto`](#choosing-a-crop-automatically-crop-auto) to tune parameters on a
  representative window, then run the full dataset with the chosen parameters
  and without `--crop`; cropping is not a substitute for checking every region;
- lower `--memory-limit` to cut a section into smaller chunks (more seams) or
  raise it to fit fewer, larger chunks; `[chunks] molecules` (config only) sets the core cap;
- `--ncv-method no` skips NCV colours; it saves memory on small crops and on
  large sections (the NCV fit is a section-wide stage);
- drop `-p` / `--plot` for very large runs (the report stage is section-wide);
- fewer threads do not lower the peak of the stages other than graph
  clustering (measured within ±5 % from 1 to 24 threads); the graph-clustering
  stage's peak does fall with fewer threads (its fitted worst case is 24
  threads), while more threads shorten the wall time.

## Molecule and edge limits

There is no fixed molecule limit: a run accepts as many molecules as the
machine's memory allows, and one chunk - up to a whole tissue section when
`--memory-limit` allows it - may hold more than 2^31 - 1 molecules. Every
counter, size, offset and loop index that addresses molecules is 64-bit.
Arrays whose *elements* are molecule IDs (a chunk's edge list, processing
order and per-cell molecule groupings, the IDs of its phase-1 scratch file)
take their type per chunk, from the chunk's core + halo rows: 32-bit up to
2^31 - 1 rows and 64-bit above. Every chunk below that size keeps the narrow
layout, so its results, memory and speed do not change; a larger chunk runs
the same code at 64 bits. The cell polygons of a chunk follow the same rule at
their own limit: the polygon partition keeps its vertex, triangle and edge ids
in 32 bits up to 178,956,970 molecules per call (two triangles per molecule and
up to six adjacency entries per subdivided triangle must fit an int32) and in
64 bits above; the width is chosen from the call's size before the
triangulation, and no size is refused.

The [memory model](#the-model) charges the wide arrays only to the chunks above
a limit, on all of the chunk's rows (a per-chunk stage's own chunk, a
section-wide stage's largest chunk; the row cap therefore plans a chunk at
exactly the limit when the limit holds a few narrow rows more but not the wide
ones):

| stage | wide IDs (above 2^31 - 1 rows) | wide partition (above 178,956,970 rows) |
|---|---:|---:|
| phase 1 (2D / 3D) | 46 / 95 B per row | – |
| segmentation | 67 B | – |
| NCV averaging / NCV projection | 38 B / 8 B | – |
| `.seg` write | 64 B | – |
| finalisation (2D / 3D) | – | 198 / 205 B |
| quantiles, noise fit, confidence | 42, 42, 44 B | – |
| MRF profile fit | 52 B | – |
| NCV colour fit / calibration / colours | 58 / 24 / 26 B | – |
| far distances, graph clustering | 8, 16 B | – |

They are the stage peaks of runs forced to 64-bit IDs minus the narrow runs'
peaks, per row (2 M-molecule 2D Xenium crop in one chunk and in six chunks,
with fast and full NCV colours; 820 k-molecule 3D MERFISH crop), rounded up to
the largest run; the finalisation's peak is the polygon partition, whose
arrays then hold the whole extra. Forcing the width also switches the molecule
graph to its wide-count records, so the graph stages are charged up to about
10 B per row more than a real wide chunk needs. Far distances, the NCV
projection and calibration and the graph clustering were within the traces'
noise (or need more than the default limit), so they are charged their
molecule-ID arrays as counted in the code. A 3 x 10^9-molecule section is one
chunk under a 2 TiB limit: its largest per-chunk peak, the 2D finalisation
with 0.02 initial cells per molecule, is predicted at about 1.5 TiB.

The molecule graph is stored with 64-bit offsets, so whole slides with more
than 2^31 Delaunay edges (several billion directed edges) are supported.

Molecule IDs above 2^31 affect two further structures, which are also sized by
the data: the chunk store rows (their row numbers and offsets are 64-bit) and
the count matrix index width. Hard cell x gene counts and the `expected` layer
use 32-bit sparse indices while they have at most 2^31 - 1 non-zeros and
64-bit indices above that (4 more bytes per non-zero), so a 3 x 10^9-molecule
slide's count matrix is supported and a smaller run pays nothing. `baysor
preview` chooses the molecule-ID width once for its data; `baysor preview` and
`baysor segfree` build a full neighbourhood-composition matrix per molecule
and stop with a clear message above 2^31 non-zeros; use their default
automatic crop.

The wide path can be forced on small data with the hidden environment variable
`BAYSOR_FORCE_WIDE_INDICES=1` (tests and benchmarking): every chunk and every
polygon partition then runs at 64 bits. It changes no plan, no memory
prediction and no result; the log names the forced width.

## Choosing a crop automatically: `--crop auto`

An automatic crop makes parameter tuning practical when a full dataset takes
hours to process. Use it to compare values for scale (`-s`), minimum molecules
(`-m`), prior confidence or clustering on a representative window in minutes;
then rerun the **full input without `--crop`** using the settings you chose.
A crop helps you iterate quickly, but does not establish that those settings
fit every region of the dataset.

```bash
# Inspect the default window in an HTML preview
baysor preview -m 50 --crop auto molecules.parquet -o crop.html

# Test settings on the default target of about 150,000 molecules
baysor run -m 50 -s 4.3 --prior-segmentation-confidence 0.5 \
  --crop auto -p molecules.parquet :prior

# Ask for a smaller target
baysor run -m 50 -s 4.3 --crop auto:40000 molecules.parquet :prior

# After checking the crop, run the whole input with the chosen settings
baysor run -m 50 -s 4.3 --prior-segmentation-confidence 0.5 \
  molecules.parquet :prior
```

`--crop auto` targets 150,000 molecules; `--crop auto:N` sets another positive
integer target. The target is approximate, not a strict limit. If the filtered
input already has at most the target, Baysor does not crop it. Otherwise the
selected window may contain fewer or more than the target, depending on the
available candidate windows.

### How the window is chosen

The search is deterministic for the same input and options, independent of
thread count. It scans the rows passing the input's static filters (including
`--min-qv` and any explicit coordinate bounds) to find the bounding box,
molecule count and whole-input gene frequencies. A second scan builds a fixed
histogram grid with molecule counts and frequencies for the 32 most frequent
genes plus a pooled `other` channel. The grid starts at about 16 bins across
the estimated window in 2D (8 in 3D); it is coarsened as needed to stay within
131,072 bins.

The initial window size is estimated from the overall molecule density. For up
to 16 rounds, Baysor places a window of that size at the densest position and
refits its side length toward the target count. Dimensions that reach the data
frame's edge are clamped, so in a thin z-stack the search can continue growing
in x and y. At the final size, it considers the densest window and up to eight
spatially separated alternatives, each with at least 85% of the densest
window's molecule count.

If any candidates contain between half and one-and-a-half times the target
molecules, Baysor chooses among those; otherwise it considers all candidates.
It selects the candidate whose gene-frequency vector (the 32 most frequent
genes plus `other`) has the highest Pearson correlation with the whole input.
Correlation ties go to the count closest to the target; any remaining tie keeps
the deterministic candidate order (densest first, then alternatives by count
and raster order). This composition comparison is a summary of the panel, not
a guarantee that every gene or region is represented equally.

There is no tissue mask or minimum-occupancy rule: density is used as a proxy
for tissue. The logged `tissue occupancy` is only a diagnostic—the fraction of
histogram bins in the selected window that contain molecules—and does not
change which candidate wins. Sparse areas, tissue edges, or regions with a
different gene mix can therefore be poorly represented. Always inspect the
crop and validate chosen parameters on the full dataset.

### Reuse the selected window

When `run --crop auto[:N]` selects a crop, it logs the bounds and writes them
to `segmentation_params.dump.toml`. Copy the `Auto crop bounds` flags from the log
to use the same coordinate window in another command or dataset:

```
[info] auto crop: x [5890, 6350], y [910, 1370] -> 147,972 molecules (target 150,000, 1,999,991 in the input), gene-composition r = 0.988772, tissue occupancy 1 (9 candidates)
[info] Auto crop bounds (recorded in the params dump): --x-min 5890 --x-max 6350 --y-min 910 --y-max 1370
```

```bash
baysor run -m 50 -s 4.3 --x-min 5890 --x-max 6350 \
  --y-min 910 --y-max 1370 molecules.parquet :prior
```

The log and dump use the input's coordinate units. For a 3D crop, the log also
includes `--z-min` and `--z-max`; include those flags to reproduce the complete
box. In a thin z-stack the selected box can span the full z extent; a true 3D
input is cropped in x, y and z. `--force-2d` makes the crop search use x and y
only.

### Preview, dry runs, filters and priors

- `baysor preview --crop auto[:N] ...` generates the HTML preview for the
  selected window without segmenting it. See [Dataset preview](preview.md).
- `baysor run --dry-run --crop auto[:N] ...` still selects and logs the window,
  then estimates resources for that window; it exits without segmentation or
  output files. See [Predict resources before a run](#predict-resources-before-a-run-dry-run).
- The crop search honors static input filters such as `--min-qv` and explicit
  coordinate bounds; those bounds restrict the region in which it searches.
  Gene-level filters such as `--min-molecules-per-gene` and `--exclude-genes`
  do not shape the search. They are applied when `run` loads the selected
  window, so its final `Loaded N transcripts` count can be lower than the
  molecule count reported by the crop search.
- For `run`, the selected coordinate bounds are also applied to the prior; an
  image prior is sampled at the cropped molecule positions.
- With [`--resume`](resume.md#resume), include `--crop auto[:N]` again:
  the window is chosen from the input as before, which gives the same bounds
  as the interrupted run (the search is deterministic), so the scratch still
  matches. Resuming without the crop option does not restore those bounds.

## Disconnected tissue sections {#tissue-sections}

Slides often carry several separate sections, and a tissue microarray carries
dozens of cores. Before it loads the molecules, `baysor run` finds these
disconnected tissue sections (*sections*) with one streaming pass over the
input. When there are two or more, every section goes through the chunk store:
a small section is one chunk, a large section is cut into chunks, and the sections
are fitted and segmented one at a time (see [Split runs](#split-runs) below).
A dataset with one section goes through the same chunk line (one chunk below
the chunk cap, cut into chunks above it).

When the data is one section, the log has one line:

```
[info] Tissue sections: one section (10,605,483 molecules; gap threshold 150, bins of 16).
```

Otherwise it has a table: the molecules of each section, its share of the
dataset, the bounding box of its tissue, the tissue area (mm² when the
coordinates are in µm), the nearest other section and the distance to it, and
the peak memory the [resource estimate](#the-model) predicts if this section
ran alone, next to the prediction for the whole dataset:

```
[info] Tissue sections: 2 sections (gap threshold 150, bins of 16; coordinates and distances in input units, area in mm² for µm):
[info]     id  molecules      %  x range    y range  area  nearest    peak alone
[info]      1    638,600   54.1  0..352     0..352   0.12  #2 at 496     563 MiB
[info]      2    541,204   45.9  832..1552  0..912   0.56  #1 at 496     507 MiB
[info]    all  1,179,804  100.0                                          877 MiB
[info] Tissue sections: attached to the nearest section: 1 small section of debris (1,955 molecules, 0.17%) and 3,897 molecules in bins below the tissue density (0.33%: glass and sparse tissue).
```

A section's prediction uses the gene count of the whole dataset, an upper
bound (the genes of one section are not known before loading).

How the sections are found:

- the kept molecules (after `--min-qv`, the coordinate bounds,
  `--exclude-genes` and `--min-molecules-per-gene`) are counted in square bins
  of 16 coordinate units in x and y; z is not split. Bins become larger by
  powers of two only when the bounding box of the data would need more than
  4 M bins;
- a bin is *tissue* when it holds at least 2.5 % of the reference density
  (the bin count of the median molecule) and at least 4 molecules, and so
  does the mean of its 3 × 3 neighbourhood. Sparse molecules on the glass
  between the sections stay below it, and so does a glass bin that reaches it by
  chance. The threshold is deliberately low: tissue is split only where the
  sections are separate over a range of thresholds, because a split through
  tissue would change the segmentation of the cells there, while a missed
  split only costs memory. A section that falls apart into several sections
  at four times the threshold (10 %), i.e. dense tissue joined only by sparse
  tissue, is kept together and reported in the log;
- tissue bins whose centres are at most the gap threshold apart
  (`[sections] gap`, default 150; config key only) belong to one section. Holes and tears
  narrower than the gap do not split a section. The threshold is applied at the
  resolution of the bins: with 16 µm bins, sections closer than 127 µm are
  always joined and sections farther than 173 µm always separated. The default exceeds the reach of every
  neighbourhood Baysor uses (the widest, the NCV neighbourhood of up to 400
  molecules, reaches at most 79 µm on the benchmark data), so molecules of two
  sections never share a neighbourhood;
- a tissue section is a section of its own only when it holds at least 1 %
  of the molecules or 50,000 molecules, whichever is smaller, and covers at
  least 0.2 mm² (2 × 10⁵ square coordinate units), or 10 % of the largest
  section's area when that is smaller; the section with the most molecules always
  is one. Smaller sections are debris: specks of ambient RNA, dust and slivers
  (on the local slides up to 79,000 molecules and 0.13 mm²), while the
  smallest cores of a tissue microarray slide hold 97,000 molecules or
  cover 0.44 mm². Debris and the
  molecules outside tissue are never dropped: a debris section goes whole to one
  section, the one holding the significant tissue bin closest to a bin of the
  debris section (ties: raster order), so a section across the border between two
  sections is not cut through; molecules outside tissue belong to the
  section of their nearest significant tissue bin, and the map shows them in
  that section's colour;
- sections are numbered 1, 2, ... by decreasing number of molecules; ties go
  to the section whose tissue starts first in row-major order (smaller y,
  then smaller x).

**The ambient-RNA mask** (always on) removes sparse molecules from the tissue map before the sections are
linked, so that a cloud of ambient RNA on the glass does not join sections that are
otherwise apart. It is fitted on a 2-unit count grid that the same streaming pass
fills, and it uses nothing else:

- every 2-unit cell gets its local count, the sum over its 3 × 3 neighbourhood
  (36 square units);
- the local count becomes an equivalent nearest-neighbour distance
  `d = sqrt(k · 36 / (π · local count))` with `k = 20`;
- Baysor's two-normal model is fitted to the distribution of `d` over the
  molecules (each molecule counts with its cell's value), and the mask keeps the
  cells whose local count is at least the one at **four times the mean `d` of the
  signal component** — i.e. roughly the cells denser than a sixteenth of the
  tissue density;
- the tissue map is the sum of the kept cells, so the reference density, the
  tissue threshold, the linking and the dense check all run on it. The size rule
  still counts *all* molecules of a section's tissue bins: no molecule is removed
  from the data, only from the map;
- a section must also hold at least the size rule's area of tissue at the
  dense-check threshold (10 % of the reference); a clump of ambient RNA that
  passes the size rule is debris and joins the section of its bin closest
  to a significant tissue bin;
- if the fit gives a single component (a slide with one density mode), the mask
  is not applied and the partition is the unmasked one; the log says so.

On the benchmark slides the mask leaves one section on the Xenium Prime ovarian,
breast and lung sections and on all four whole Atera slides (only the sparse
fringe is trimmed), keeps the two cores that a strand of tissue joins as one
section, and separates the five cores that an ambient cloud joins on the
glioblastoma tissue microarray. Its cost is the 4-byte-per-cell fine grid
(121 MB on the largest Atera slide, 170 MB on the tissue microarray) and two
passes over it after the input pass; the input pass itself is unchanged.

The section of a molecule is a function of its x and y only: it does not
depend on the row order of the input or on the number of threads.

Warnings name two sections closer than twice the gap threshold (borderline:
check the map, and join or separate them with the `[sections] gap` key) and the
debris and background molecules that were attached (a warning when they are at
least 1 % of the molecules). A section that holds several sections of denser
tissue is reported on an info line.

Two files go into the output directory:

- `sections.png`: the molecule density in the colour of each section,
  molecules below the tissue density in grey, the id of each section and a
  scale bar (y grows downwards, as in the [HTML reports](reports.md));
- `sections.json`: the table, the parameters and the partition itself (the
  bin grid and the section of every bin, run-length encoded), from which the
  section of any coordinate can be looked up; see
  [Output file formats](output_files.md#sectionsjson). The `peak alone` column
  and the per-section and whole `predicted_peak_bytes` fields come from the
  chunk plan's one model for each section (after the plan is made).

`--dry-run` prints the same table (and the same mask line) after the chunk plan; it computes the density map and the mask's fine grid in the pass that
counts the molecules, so the dry run costs what the run's detection costs, and
it writes no files, as always. In a run the detection is one
extra pass over the input before loading, as long as reading the coordinate
and gene columns once: 0.5 s for 2 M molecules, about 4 minutes for the
1.2 × 10⁹ molecules of an Atera kidney slide. Its own memory is the bin grid
(8 bytes per bin: 2.6 MiB for the kidney's 330,000 bins, 32 MiB at the 4 M
bin cap) and the gene list, plus the mask's 2-unit grid (4 bytes per cell, up
to 268 MB at its 67 M-cell cap: 170 MB on the tissue microarray, 121 MB on the
largest Atera slide); the reader's decoded batches come on top, as in
`--dry-run`.

`--no-independent-sections` (or `[sections] independent = false` in the config) turns the
detection off: the whole dataset is one tissue section, planned by
`--memory-limit` like any other (one chunk below the cap, cut into chunks
above it), and no `sections.png` / `sections.json` are written;
`run_info.json` is the one-section record.

### Chunks of a large tissue section {#chunks}

**Every run goes through the chunk line**: store, fits, chunks, stitch and
finalisation. A tissue section that holds at most the chunk cap is one chunk
without halo, so a single small section produces the same data outputs as before
with its parameters, log lines and report; a section above the cap is cut into
chunks, so that the later steps segment it in bounded memory. Every run writes
a chunk scratch under `<output>/chunks` (or `--chunk-scratch`) and removes it
at the end unless `--keep-scratch` is given. Separate sections stay independent,
and the plan is a pure function of the section's 16-unit grids and the options:
the input row order, the thread count and the machine do not change it.
A `--memory-limit` above a section's peak (or `[chunks] molecules` above its molecule count) makes the section one chunk. `--no-independent-sections`
turns the section detection off: the whole dataset is one section, planned by
`--memory-limit` like any other. With `louvain`/`leiden` clustering a section
that would be cut runs whole as one chunk (the whole section in memory) with a
warning that states its estimated peak; it stops only when that estimate is
above the active memory the machine has. This applies to a single section and to
a section of a multi-section run alike.

**`--memory-limit` (default 6 GiB) is the primary control, not a molecule
count.** Every per-chunk stage is predicted to run within the limit by its own
model,

    peak = floor + gene-panel block + base + bytes per (core + halo) row
                       + bytes per initial cell x the chunk's initial cells

and the chunk cap is the smallest of the stages' linear caps. The floor, the
gene-panel block and the base are paid on top of the rows, so the cap
subtracts them from the limit first: a limit that cannot hold even a one-row
chunk is refused, with the smallest workable limit and the stage that sets it.
`[chunks] molecules` (config only) overrides the core cap, never the limit's cap on core + halo.
The default limit is a fixed number so that two machines produce the same plan,
and it leaves a 16 GB laptop about 9 GiB for the rest of the system; the run
warns when the machine has less memory available than the limit.

The per-chunk rows, the section-wide stages and their gene, cell, halo, chunk
stream and prior terms are the one model described above ([The model](#the-model)); the
constants are in `include/baysor/chunked/chunks.h` and were refitted to the
traced ladder of the current code. The per-chunk stages set the
row cap; the smallest workable limit is the larger of the per-chunk minimum
and the section-wide stages' peaks of the section (the section-wide NCV fit is the
binding stage on the 130 k crop, about 200 MiB with the default fast colours;
the one-row `.seg` write floor is 113.6 MiB). The once-per-section stages are
evaluated at the section's rows, cells and prior labels, or at its largest
chunk's rows where they stream chunks; a bounded sample is charged only up to
its bound (the NCV colours' Lab map on min(rows, 2,000,000) rows), and the
NCV colour fit's anchor, cell, halo and chunk terms saturate at the measured
whole-slide caps (10.1 M chunk rows, 197,742 cells, 668 k halo rows). The
molecule table opens every chunk's row, `.seg` and `.fin` readers at once and
is charged 3.4 MiB per chunk stream (the 116M 58-chunk trace peaks at 301.5 MiB
in that stage; the corrected row predicts 300 MiB, ratio 1.00). The
once-per-section stages do not change the chunk plan.

The store's tables are per prior label: 99.4 MiB + 2.42 B per core row +
2.24 kB per prior label (the dry run charges it with the plan's prior-label
count; traced on 579, 540, 0, 3,620, 9,785, 11,011 and 80,641 labels, 0.86-1.06
predicted/measured). The report keeps its own row (153.3 MiB + 238 B per
sample row + 101 B per cell, fitted to the 130 k and 2 M `--plot` traces); the
output stages, stitch and merge rows are in the table above. `--dry-run`
prints their predicted peak next to the chunk's and the run's single predicted
peak with its binding stage.

**What the chunk line does.** One pass over the input writes the store: per
chunk its core rows and the halo, and per section its gene and prior tables built
exactly as the loader builds them. Column, image-mask and
boundary-table prior labels are all assigned once in the tables/store passes,
so they travel through the chunk line alike. The section's shared parameters are
then fitted from all chunks with the one-chunk section's rules and exact values:
the k-th neighbour distances and the graph thresholds, one noise model, one set
of MRF cluster profiles and labels (with MRF clustering) and one NCV colour
model. On a section that fits one chunk, Leiden or Louvain clustering runs the
graph clustering on the loaded chunk and shares its NCV basis with the colours.
Each chunk is segmented in memory with those parameters and with the section's
initial cells — the one-chunk section's selection, merged from the chunks'
candidates — and its local cells, confidences, clusters, cell statistics and
expected counts are written to the chunk scratch. The cells of neighbouring chunks are then
stitched across the seams, and the section's outputs are assembled from the
chunks.

- **Geometry.** The section is recursively cut across its longer side into
  `round(sqrt(K · aspect))` strips (`K` is the number of chunks the section still
  needs and `aspect` its occupied bounding box's); each strip gets its share of
  the chunks, and the cuts are at cumulative-mass quantiles, at least 4 halo
  widths from either end of the section. Each strip is cut the same way, so a 3:1
  section becomes roughly square chunks.
- **Seams.** A cut is the cheapest monotone staircase through the ambient-RNA
  mask of the section (the edge cost is the lower of the two bins' 3×3-smoothed
  masked counts, so a diagonal pays for every bin edge it crosses), searched in
  a band of ±10 % of the strip's side with steps of up to 3 bins per row and
  balanced by a Lagrangian per-row penalty. A seam is only admissible when it
  keeps the strip's chunk count, and a leaf-sized side may not become a sliver
  (occupied-bbox aspect ≤ 2.5), else the straight cut is used.
- **Soft target.** The number of chunks comes from the planner's fixed 0.9 ×
  the core cap, and the seams may move mass between chunks as long as every
  chunk core stays within the cap and every chunk keeps at least 40 % of its
  target. A region whose
  planned chunks are over-full (more mass than the cap holds, or an average
  mass more than halfway from the soft target to the cap, so its cuts have no
  room for the seams) gets the chunks the target asks for
  (`ceil(mass / target)`); an ordinary soft-target region keeps its chunk
  count. After the exact halo, a
  chunk whose core and halo exceed the limit's row cap is split again and its
  halo rebuilt; with a column prior the run re-plans once with the measured
  halo share, so that a chunk just over the cap does not become two half-full
  chunks with two extra seams. All are reported in the plan's notes and in
  `sections.json`.
- **Ownership and halo.** Every 16-unit bin of a chunked section has one chunk
  label (`chunk_of(x, y)`, like `section_of`); empty bins inside a section join
  the nearest occupied bin of the same section, so every molecule belongs to
  exactly one chunk core. The halo of a chunk is every molecule of the section
  within the Euclidean distance `h = 6 × scale` of the chunk's core sources
  (its territory bins and, with a prior, the bounding box of every prior
  cell snapped into it): a molecule within `h` of a core molecule is never
  missed, whole bins beyond `h` are not copied, and a chunk's halo stays inside
  its own tissue section. `[chunks] halo` (config only) sets `h` explicitly.
- **Prior cells.** With a column, image or boundary prior, an eligible prior cell is never cut by
  a chunk seam: all its molecules are the core of one chunk and of no other.
  The cell goes to the chunk of its centroid's bin (or, when that bin has none,
  the chunk holding most of the cell's molecules). A cell is eligible when its
  bounding-box diagonal is at most `h`, it holds at most 5 % of the chunk cap,
  and its label appears in one tissue section; larger labels, labels that cross
  sections and labels with no stored molecules keep the geometric rule. The log,
  `--dry-run` and `sections.json` report the prior cells, how many the seams
  cross, how many are snapped whole and how many keep the geometric rule and
  why. The snapping is always on.
- **Scale.** `h` needs the scale before the molecules are loaded. An explicit
  `--scale` is used as is; otherwise the scale is estimated from the prior with
  the one-chunk section's rule: a column prior or a boundary table from the median half
  distance to the nearest segment centroid, an image mask from the
  `sqrt(area/pi)` radii of its cell areas. An image mask is read in its
  molecule window (not the whole slide), and a section's labels keep the mask's
  own label ids. The label image window is held in memory during the tables and
  store passes: the windows of sections are batched greedily in section order up to
  a quarter of `--memory-limit` (5 B per pixel; 512 MiB without a limit, and a
  single larger window is loaded alone), so the input is read once per batch
  and stays bounded. A boundary table loads its polygons once for the union of
  the sections' bounds and labels all sections in one tables pass and one store
  pass.
- **Approximation at the seams.** A molecule near a seam sees its chunk's
  halo, not the whole section, so its NCV neighbourhood is truncated at `h`; the
  measured colour profile across a chunk border shows no step, and a section of
  one chunk reproduces a one-chunk run's colours, labels, cell statistics,
  polygons and expected counts bit for bit, including inputs with
  near-duplicate coordinates. A cell cut by a seam is joined back: two
  versions of neighbouring chunks match when each is the other's best partner
  by the Jaccard index on the molecules both processed (at least 0.5), matches
  close transitively, and the version from the home chunk of the group's mean
  centroid is kept, so a cell that crosses a seam is one cell with its
  statistics computed from all of its molecules. The cells along a seam are
  the remaining difference from a one-chunk run.
- **Scratch space and `--resume`.** The store and the fits go to
  `--chunk-scratch` (default `<output>/chunks`); the run estimates the peak of
  the whole scratch (about 0.3–0.4 kB per stored row, core and halo included)
  before the first byte is written and stops with the estimate and the free
  space instead of filling the disk. A successful run removes the scratch
  unless `--keep-scratch` is given. With `--resume`, a chunk whose result is
  complete and was written with the same inputs and options is kept, a
  matching stitch is kept, and a chunk whose finalisation matches is not
  finalised again; the store is kept when the input file, the options and the
  plan are the same (otherwise it is written again), and the fits are
  recomputed (they are deterministic and identical).
- **Restrictions.** A one-chunk section accepts every clustering method (`mrf`,
  `none`, `louvain`, `leiden`) and every prior type (none, column, image mask,
  boundary table). A single-section run with an image or boundary prior above the
  chunk cap is cut into chunks, so its results come from the chunk line. A
  section cut into
  several chunks accepts every prior type and `mrf`/`none` clustering;
  `louvain` and `leiden` need the shared clusters across chunks, so a cut
  section runs as one chunk with a warning that states its estimated peak and
  stops only when that estimate is above the available memory, whether the
  run has one section or several. An `mrf`/`none` one-chunk section keeps the
  chunk line's bounded stages; a one-chunk section with `louvain`/`leiden` holds
  the section's graph clustering and NCV basis and may peak like a full-section
  run of that section.
- **Measuring.** `BAYSOR_CHUNK_MEM_TRACE=1` makes a chunked run log the peak
  RSS of every stage (`Memory stage '<stage>' ...`) and its own true run peak
  in `run_info.json`; each stage resets the kernel's high-water mark (`VmHWM`,
  `/proc/self/clear_refs`), so `/usr/bin/time` peaks of traced runs are wrong
  (too low). Measure `/usr/bin/time` peaks without the trace.

`--dry-run` prints the plan of the run that will execute: per chunk the
predicted initial cells, the predicted peak and the stage that binds it, the
EM residency (what the noise and MRF fits are expected to keep in memory under
the limit; a real run logs instead the residency the fits choose), the
section-wide stages' peaks and the estimated scratch space:

```
chunk  section  core molecules  halo molecules  initial cells  predicted peak  binding stage
 1  1  222,628  62,800  8,764  ...
 ...
Section-wide stages (chunk peak aside): store 126 MiB; report 1.10 GiB; stitch
  221 MiB; cell stats 321 MiB; ... (binding: report or NCV fit).
```

(with `--memory-limit 2G` and `[chunks] molecules = 300000` in the config on the 2 M-molecule Xenium breast
crop; the predicted run peak is the largest of the chunk table and the
section-wide stages, and the run measured 294.5 MiB).

### Split runs {#split-runs}

With two or more tissue sections, `baysor run` sends every section through the
chunk store and writes the run's output files once:

- each section is fitted and segmented on its own rows, with its own gene list
  and `--min-molecules-per-gene` filter, scale (from the prior unless
  `--scale` is given), initial cell count, noise model, graph, clustering and
  NCV colours; no parameter is shared between sections;
- a section below the chunk thresholds is one chunk; a section above them is cut
  into chunks and stitched as [described above](#chunks);
- the run writes the molecule table, cell statistics, polygons (2D and 3D),
  count matrices (with the expected counts) and, with `-p`, one HTML report
  directly from the chunks' fragments, section after section.

**What the outputs contain.** Every molecule and every cell has the id of its
section in a column `section` (in the molecule table right before `is_noise`,
which stays last; the last column of the cell statistics), and the Loom count
matrix in the column attribute `section`. Molecules are grouped by section
(section 1 first), in input order within each. Cells are numbered after those
of the previous sections (`cell-<n>` of a section is `cell-<n + cell_offset>`;
the offsets are in `run_info.json`), so they are unique over the dataset and
stay integers (`GeometryCollectionLegacy` too). The count matrices have the
union of the sections' genes, sorted, with 0 counts for a gene a section does not
have. `run_info.json` lists each section with its molecules, genes, cells, cell
offset, scale, iterations, time and status (`complete`, `completed with
errors`, or `failed: <message>`). The parameters are the run's; there are no
per-section dumps. Molecule clusters (`cluster`) and NCV colours (`ncv_color`)
are computed per section and cannot be compared across sections.

**Multi-section runs.**

- **One set of output files.** There is no `sections/<id>/` directory,
  per-section `section.json` or `report.html`, or per-section `run_info.json`;
  the top-level files are the only outputs.
- **One report, from a sample.** With `-p`, `report.html` covers the whole run:
  its *Split run* section shows the sections, chunks and shared parameters. Any
  run samples the report molecules (one in K) only when the report memory model
  requires it; one section or many, one chunk or many follow the same rule.
- **Scratch space of about the input size.** Every multi-section run writes the
  chunk store plus the fits, stitch and finalisation scratch under
  `<output>/chunks` (or `--chunk-scratch`), about as large as the input rows,
  and removes it at the end unless `--keep-scratch` is given. There is no
  resume point inside a chunk's segmentation loop: the resume unit is a chunk
  (see [Resume and scratch](resume.md)).
- **One input pass.** The detection, tables and store passes read the input a
  fixed number of times whatever the number of sections.
- **Failed section.** A section that fails a dataset-level check (for example a
  prior that covers less than 1 % of its molecules, or a segmentation with 0
  cells) is recorded as `failed: <message>`, left out of the written files,
  and the other sections are written; the run exits with code 3. `--resume`
  keeps the finished chunks of the other sections and retries the failed one.
- **Resume.** `--resume` keeps completed chunk results (`.seg`, stitch and
  finalisation fragments) whose fingerprints match and writes the shared
  files again from them. Another thread count is accepted; other
  result-affecting parameters are refused and named. Output-only changes
  redo the output steps: polygon style, report and output style changes
  rewrite the affected files from the kept chunk results, while a changed
  `--ncv-method` (or neighbourhood size) segments the chunks again with the
  new fits. A completed run removes the scratch unless `--keep-scratch`, so
  `--resume` needs an interrupted run or `--keep-scratch`; a run with a
  failed step keeps its scratch.
- **Errors and exit codes.** With `-p` a failed report, a failed optional
  polygon stage or a failed section ends with exit code 3 and keeps the scratch
  so `--resume` can redo the failed step. With `louvain`/`leiden`, a cut section
  runs as one chunk with a warning stating its estimated peak and stops only
  if that estimate exceeds available memory.
- **`--dry-run`** prints the chunk plan of the run that will execute (one chunk
  per small section, cuts of large sections, predicted peaks and scratch
  estimate).

**Memory and time.** The chunk plan bounds every chunk, and the sections are
fitted and segmented one at a time; `--dry-run` prints the plan and its
predicted chunk peaks. The store and tables passes scan the input once, and
each output file is written once without per-section copies.

The multi-section path works with every input (CSV, Parquet, Atera, the platform
flags), 2D and 3D data, priors from a column, an image mask or boundaries, a
given or estimated `--scale`, `--crop` (the sections are found inside the crop),
both output styles, every polygon and count-matrix format and resume.

## Sizing a cluster job

For the `memory` a pipeline step needs, run `baysor run --dry-run` with the
intended arguments and use the predicted peak RSS, adding headroom for the
cluster's memory accounting; the ladder's predicted/measured range is
0.90-1.22 for runs without graph clustering. The graph-clustering stage is
fitted to 24 threads and predicts 1.00-1.55× the measured peak at 12-24
threads (at 1-6 threads it is within 1.55× or 350 MiB), so round up the
predicted peak and keep at least 20 % headroom. For example, the whole
Xenium lung slide (10.6 M molecules, 377 genes, 8 threads) measured 5.3 GiB on
a host at load 19; the model predicts its peak from the same chunk plan.
CPU and wall-time are not predicted; use the
[profiling tables](performance/profiling.md) for approximate CPU and wall
times. A 10^9-transcript slide does not fit this model's extrapolation well and
should be tiled.
