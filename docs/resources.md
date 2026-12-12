# Large datasets and resources

Baysor keeps roughly 0.5 KB per molecule in memory, so a whole Xenium slide with
10 M transcripts needs about 5 GiB and an hour at 8 threads (see
[Profiling](performance/profiling.md)). This page shows how to predict that
before starting, how to get an early warning when a run will not fit, and how to
run on automatically chosen representative window of the data.

## Predict resources before a run: `--dry-run`

`baysor run --dry-run` takes the same arguments as a real run, prints the
predicted peak memory, CPU time and wall time, and exits without segmenting:

```bash
baysor run -m 50 -s 4.3 --dry-run molecules.parquet :prior
```

```
Dry run: estimating resources, no segmentation is performed.

  molecules        1,999,991  (kept after --min-qv, coordinate bounds and gene filters)
  genes            377  (after --min-molecules-per-gene and --exclude-genes)
  dimensions       2D
  threads          12
  NCV colours      fast
  plot report      off
  expected counts  on (36 B per molecule)

Time estimates assume 500 iterations (the default auto cap), not the typical plateau stop; they are not adjusted for --iters.

Predicted peak RSS   1.15 GiB   (band 704 MiB - 1.72 GiB)
Predicted CPU time   17.2 min   (band 9.46 min - 30.9 min)
Predicted wall time  2.54 min at 12 threads   (band 76.1 s - 5.07 min)

  Model: RSS = 115 MiB + molecules x 517 B + gene term + molecules x 36 B expected counts; CPU = 20 s + per-molecule terms + 20 s x molecules/1e6 + 15 s x min(molecules, 200000)/200000 + 1.7 s x genes/1000 (fast NCV colours). Fitted to cpp-0.9.0 measurements; see https://kharchenkolab.github.io/Baysor/latest/resources/

Memory available     39.3 GiB   (MemAvailable 39.3 GiB)
Verdict              fits.
```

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
output directory, log, parameter dump or checkpoint, also when `--resume` or
`--checkpoint-dir` is given.

What the estimate covers: loading, confidence estimation, molecule clustering,
the segmentation iterations and the NCV colours (`--ncv-method no` removes
them), and the output files. `-p` adds 5 % to the predicted memory; the CPU
time of the HTML reports is not modelled because their size is bounded by
fixed pixel budgets (about 2 s for 130,000 molecules). Stain images
(`--image`) are not included.

**Iteration assumption:** CPU and wall predictions retain the model calibrated
at 500 iterations: the full default `--iters auto` cap, **not** the typical
300-330-iteration stop. They are deliberately conservative for the new default.
They are not adjusted for explicit `--iters N` or `--iters auto:N`; counts far
from 500 can fall outside the measured error band. Peak memory is essentially
unchanged by the automatic stop because the vote window remains 50 iterations.

The dry run is a prediction, not a promise: it uses the model below, whose
error on the measured datasets stays inside the printed band: -40 % to +50 %
for memory and -45 % to +80 % for CPU time. Wall time additionally depends on
the host load.

## The model

Both formulas were fitted to the cpp-0.9.0 measurements in
[Profiling](performance/profiling.md) and the release-candidate report (26 real
datasets, 0.08 M to 10.6 M molecules, 35 to 18,935 genes). The constants are in
`include/baysor/utils/resource_estimate.h`.

**Peak memory** (bytes):

```
RSS = 115 MiB
    + molecules x 517 B           (+ 8 B per molecule in 3D)
    + molecules x 36 B            (2D) or x 68 B (3D): only above 2^31
                                   molecules or with BAYSOR_FORCE_WIDE_INDICES=1
                                   (64-bit molecule-ID arrays; the cost follows
                                   the edges per molecule)
    + 24 B x genes^2              (when genes <= 3000: dense ICA matrices)
    + 0.012 B x genes^2           (when genes > 3000: sparse truncated solver)
    + 2.5 B x genes^2             (gene-by-gene tables)
    x 1.09                        (NCV colour embedding, only with --ncv-method full)
    x 1.05                        (-p / --plot)
    + molecules x 36 B            (expected counts, unless --no-expected-counts)
```

The expected-count term is the accumulator of the
[expected-count matrix](outputs.md#expected-counts), which did not exist in the
cpp-0.9.0 measurements; it is added at its exact size.

The `genes^2` terms are why a big panel costs memory without being used
densely: below 3,000 genes the molecule clustering builds dense gene-by-gene
matrices, above it the sparse truncated solver is used. A 130k-molecule crop
with 2,000 genes therefore needs more memory than the same crop with 5,000
genes, while for a 17,000-gene whole-transcriptome panel the gene tables
dominate. Measured examples: 130k molecules with 320 genes use 175 MiB,
122k molecules with 2,672 genes use 312 MiB, 150k molecules with 17,533 genes
use 1.0 GiB, and 10.6 M molecules with 377 genes use 5.3 GiB.

**CPU time** (seconds, all threads together):

```
CPU = 20 s + molecules/1e6 x 60 x ( 3.2 x (genes/1000)^0.55
                                  + 4.4 x (molecules/1e6)^0.47 )
      + 20 s x molecules/1e6
      + 15 s x min(molecules, 200,000)/200,000
      + 1.7 s x genes/1000             (fast NCV colours, default)
      or 13 s + 75 s x molecules/1e6  (--ncv-method full)
```

The default `fast` colours add 20 s per million molecules, up to 15 s for the
rotation sample, and 1.7 s per 1,000 genes for the gene UMAP; they add no RSS
factor. `full` adds 13 s plus 75 s per million and multiplies predicted RSS by
1.09, while `--ncv-method no` adds neither term.

The first per-molecule term is the gene-panel cost (neighbourhood kNN with
`k = genes/10` and the ICA initialisation), the second is the super-linear part
of the BMM loop and molecule clustering. At 377 genes this is about 16 CPU-min
per million molecules at 10 M molecules (measured: 15.8); at 18,935 genes the
model gives about 25 CPU-min per million, and the measured whole-transcriptome
crop needed 33, the largest under-prediction of the calibration set.

**Wall time** converts CPU time with the serial share of the run, which falls
with size (small crops are dominated by the serial NCV colour layout):

```
serial = 0.07 + 0.5 x exp(-molecules / 200,000)
wall   = CPU x (serial + (1 - serial) / threads)
```

The printed bands are x[0.6, 1.5] for memory, x[0.55, 1.8] for CPU time and
x[0.5, 2.0] for wall time.

### How accurate is it?

Model/measured ratio over the calibration data (cpp-0.9.0, 6 or 8 threads):

| group | points | memory | CPU |
| --- | ---: | --- | --- |
| real benchmark crops, 0.08-2.0 M molecules, 35-17,533 genes, NCV colours off | 26 | 0.65-1.12 | 0.62-1.71 |
| whole-slide ladders, 0.1-10.6 M molecules, NCV colours on | 16 | 0.64-1.20 | 0.75-1.05 |
| simulated gene-panel family, 64k-116k molecules, 20-4,963 genes | 11 | 0.99-1.34 | - |
| held-out runs measured for this page | 4 | 0.99-1.14 | 0.61-0.79* |

\* the held-out CPU times were measured at a 1-minute load average of 45-55,
so the measured CPU time is 1.3-1.6x the prediction; on the calibration runs
(load 5-20) the ratio stays within 0.62-1.71. Peak memory does not depend on
the load and agrees within 14 % on all four held-out runs, including the
full-size 3D MERFISH ileum run (574 MiB predicted, 577 MiB measured).

What the model does not capture: hardware speed (the constants are for the
2012 Xeon of the profiling runs; a modern CPU is faster but uses the same
memory), pathological datasets where segmentation iterates far more than
usual, and GPU builds.

## Early warning during a run

After loading, every `run` logs the same estimate for the data it actually
loaded, and warns when the prediction does not fit into the memory the process
may still allocate:

```
[info] Resource estimate: peak RSS 5.69 GiB (3.41 GiB-8.54 GiB), CPU 2.91 h (1.60 h-5.24 h), wall 32.6 min at 8 threads for 10,605,483 molecules, 377 genes.
[warn] Resource check: the predicted peak memory (5.69 GiB) exceeds the available memory (3.9 GiB); this run may be killed. Try --crop auto, fewer threads (--threads), --ncv-method no, no -p/--plot.
```

The budget is `/proc/meminfo` `MemAvailable`, or the remaining cgroup v2
headroom (`memory.max - memory.current`) when the process runs in a limited
cgroup, whichever is smaller. If an allocation fails anyway, Baysor catches the
error and prints the same advice instead of a bare abort.

Remedies, in the order that usually helps most:

- use [`--crop auto`](#choosing-a-crop-automatically-crop-auto) to tune parameters on a
  representative window, then run the full dataset with the chosen parameters
  and without `--crop`; cropping is not a substitute for checking every region;
- `--ncv-method no` skips NCV colours; it saves roughly 9 % memory and, on
  small crops, most CPU time only with `--ncv-method full`. With default
  `fast`, skipping colours saves little.
- fewer threads do not lower peak memory much, but they make an over-committed
  host less likely to kill the process; more threads shorten the wall time;
- drop `-p` / `--plot` for very large runs (the HTML report keeps extra copies
  of the molecule table).

## Molecule and edge limits

There is no fixed molecule limit: a run accepts as many molecules as the
machine's memory allows. Every counter, size, offset and loop index that
addresses molecules is 64-bit. Arrays whose *elements* are molecule IDs (the
adjacency lists, the Delaunay edge list, the per-cell molecule groupings)
use one type for the whole run: 32-bit up to 2^31 - 1 molecules and 64-bit
above. The narrow layout is byte-for-byte the one earlier versions produced,
so data below 2^31 molecules keeps its results, memory and speed. The wide
path costs 30-75 extra bytes per molecule (twice the size of the molecule-ID
arrays: ~32 B on a 2D Xenium slide with 3 Delaunay edges per molecule, ~62-74 B
on a 3D Atera slide with 6 kNN neighbours); the
[resource estimate](#the-model) charges 36 B/molecule for 2D and 68 B for 3D.
The prediction does not include the per-molecule NCV colour strings of
`--plot`/report runs (about 32 B/molecule), which are not part of the ladder
measurements.

The molecule graph is stored with 64-bit offsets, so whole slides with more
than 2^31 Delaunay edges (several billion directed edges) are supported.

Molecule IDs above 2^31 affect two further structures, which are also sized by
the data: the checkpoint format (its sizes were already 64-bit) and
the count matrix index width. Hard cell x gene counts and the `expected` layer
use 32-bit sparse indices while they have at most 2^31 - 1 non-zeros and
64-bit indices above that (4 more bytes per non-zero), so a 3 x 10^9-molecule
slide's count matrix is supported and a smaller run pays nothing. Checkpoints
can store either width, subject to the compatibility checks in
[Checkpoints and resume](checkpoints.md#resume). `baysor preview` and
`baysor segfree` build a full neighbourhood-composition matrix per molecule and
stop with a clear message above 2^31 non-zeros; use their default automatic
crop.

Wide mode can be forced on small data with the hidden environment variable
`BAYSOR_FORCE_WIDE_INDICES=1` (tests and benchmarking; it does not change
results).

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
- With [`--resume`](checkpoints.md#resume), include `--crop auto[:N]` again:
  Baysor reuses the bounds saved with the checkpoint instead of selecting a
  new window. Resuming without the crop option does not restore those bounds.

## Disconnected tissue pieces {#tissue-pieces}

Slides often carry several separate sections, and a tissue microarray carries
dozens of cores. Before it loads the molecules, `baysor run` finds these
disconnected tissue pieces (*components*) with one streaming pass over the
input. When there are two or more, it segments them one at a time, each on its
own, so the peak memory is that of the largest piece instead of the whole
slide (see [Split runs](#split-runs) below). A dataset with one piece runs
exactly as before.

When the data is one piece, the log has one line:

```
[info] Tissue pieces: one component (10,605,483 molecules; gap threshold 150, bins of 16).
```

Otherwise it has a table: the molecules of each component, its share of the
dataset, the bounding box of its tissue, the tissue area (mm² when the
coordinates are in µm), the nearest other component and the distance to it, and
the peak memory the [resource estimate](#the-model) predicts if this component
ran alone, next to the prediction for the whole dataset:

```
[info] Tissue pieces: 2 components (gap threshold 150, bins of 16; coordinates and distances in input units, area in mm² for µm):
[info]     id  molecules      %  x range    y range  area  nearest    peak alone
[info]      1    638,600   54.1  0..352     0..352   0.12  #2 at 496     563 MiB
[info]      2    541,204   45.9  832..1552  0..912   0.56  #1 at 496     507 MiB
[info]    all  1,179,804  100.0                                          877 MiB
[info] Tissue pieces: attached to the nearest component: 1 small piece of debris (1,955 molecules, 0.17%) and 3,897 molecules in bins below the tissue density (0.33%: glass and sparse tissue).
```

A component's prediction uses the gene count of the whole dataset, an upper
bound (the genes of one piece are not known before loading).

How the pieces are found:

- the kept molecules (after `--min-qv`, the coordinate bounds,
  `--exclude-genes` and `--min-molecules-per-gene`) are counted in square bins
  of 16 coordinate units in x and y; z is not split. Bins become larger by
  powers of two only when the bounding box of the data would need more than
  4 M bins;
- a bin is *tissue* when it holds at least 2.5 % of the reference density
  (the bin count of the median molecule) and at least 4 molecules, and so
  does the mean of its 3 × 3 neighbourhood. Sparse molecules on the glass
  between the pieces stay below it, and so does a glass bin that reaches it by
  chance. The threshold is deliberately low: tissue is split only where the
  pieces are separate over a range of thresholds, because a split through
  tissue would change the segmentation of the cells there, while a missed
  split only costs memory. A component that falls apart into several pieces
  at four times the threshold (10 %), i.e. dense tissue joined only by sparse
  tissue, is kept together and reported in the log;
- tissue bins whose centres are at most the gap threshold apart
  (`--component-gap`, default 150) belong to one component. Holes and tears
  narrower than the gap do not split a piece. The threshold is applied at the
  resolution of the bins: with 16 µm bins, pieces closer than 127 µm are
  always joined and pieces farther than 173 µm always separated. The default exceeds the reach of every
  neighbourhood Baysor uses (the widest, the NCV neighbourhood of up to 400
  molecules, reaches at most 79 µm on the benchmark data), so molecules of two
  components never share a neighbourhood;
- a tissue piece is a component of its own only when it holds at least 1 %
  of the molecules or 50,000 molecules, whichever is smaller, and covers at
  least 0.2 mm² (2 × 10⁵ square coordinate units), or 10 % of the largest
  piece's area when that is smaller; the piece with the most molecules always
  is one. Smaller pieces are debris: specks of ambient RNA, dust and slivers
  (on the local slides up to 79,000 molecules and 0.13 mm²), while the
  smallest cores of a tissue microarray slide hold 97,000 molecules or
  cover 0.44 mm². Debris and the
  molecules outside tissue are never dropped: every bin, and so every
  molecule, belongs to the component of the nearest tissue of a significant
  piece, and the map shows them in that component's colour;
- components are numbered 1, 2, ... by decreasing number of molecules; ties go
  to the component whose tissue starts first in row-major order (smaller y,
  then smaller x).

**The ambient-RNA mask** (`[components] mask`, on by default; `--no-component-mask`
keeps it off) removes sparse molecules from the tissue map before the pieces are
linked, so that a cloud of ambient RNA on the glass does not join pieces that are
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
  still counts *all* molecules of a piece's tissue bins: no molecule is removed
  from the data, only from the map;
- a piece must also hold at least the size rule's area of tissue at the
  dense-check threshold (10 % of the reference); a clump of ambient RNA that
  passes the size rule is debris and joins the nearest component;
- if the fit gives a single component (a slide with one density mode), the mask
  is not applied and the partition is the unmasked one; the log says so.

On the benchmark slides the mask leaves one piece on the Xenium Prime ovarian,
breast and lung sections and on all four whole Atera slides (only the sparse
fringe is trimmed), keeps the two cores that a strand of tissue joins as one
piece, and separates the five cores that an ambient cloud joins on the
glioblastoma tissue microarray. Its cost is the 4-byte-per-cell fine grid
(121 MB on the largest Atera slide, 170 MB on the tissue microarray) and two
passes over it after the input pass; the input pass itself is unchanged.

The component of a molecule is a function of its x and y only: it does not
depend on the row order of the input or on the number of threads.

Warnings name two components closer than twice the gap threshold (borderline:
check the map, and join or separate them with `--component-gap`), the debris
and background molecules that were attached (a warning when they are at least
1 % of the molecules), and a largest component whose predicted peak exceeds the
available memory (then processing the pieces one at a time would not be enough
either). A component that holds several pieces of denser tissue is reported on
an info line.

Two files go into the output directory:

- `components.png`: the molecule density in the colour of each component,
  molecules below the tissue density in grey, the id of each component and a
  scale bar (y grows downwards, as in the [HTML reports](reports.md));
- `components.json`: the table, the parameters and the partition itself (the
  bin grid and the component of every bin, run-length encoded), from which the
  component of any coordinate can be looked up; see
  [Output file formats](output_files.md#componentsjson).

`--dry-run` prints the same table (and the same mask line) after the resource
estimate; it computes the density map and the mask's fine grid in the pass that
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

`--no-components` (or `[components] detect = false` in the config) turns the
detection off: the whole dataset is segmented in one run, as before this
feature. A failure of the detection is logged as an error and the run goes on
as one run.

### Chunks of a large tissue piece {#chunks}

A tissue piece that holds more than the chunk cap is cut into chunks, so that
later steps can segment it in bounded memory. **The primary control is
`--memory-limit` (default 6 GiB)**, not a molecule count: every per-chunk stage
of a chunked run is predicted to run within the limit by its own model,

    peak = floor + gene-panel block + base + bytes per (core + halo) row
                       + bytes per initial cell x the chunk's initial cells

and the chunk cap is the smallest of the stages' linear caps. The initial cells
are the chunk's `n_cells_init` (the fit's count, scaled by the chunk's rows);
the planner predicts them from the piece's prior labels before the store is
written. The model was re-measured with `BAYSOR_CHUNK_MEM_TRACE=1` (below) on
the audit's 3D kidney crop, `medium`, the 25.1 M-molecule kidney crop and the
whole Xenium Prime ovarian slide, on the code after the step 1-5 chunk fixes:

| stage | floor | base | per core + halo row | per initial cell |
|---|---:|---:|---:|---:|
| phase 1 (3D: k-d tree, neighbour search, adjacency) | 0.50 GiB | 0.20 GiB | 195 B | – |
| phase 1 (2D) | 0.50 GiB | 0.25 GiB | 215 B | – |
| exact far distances (k-d tree over the piece's core rows) | 0.50 GiB | 0.30 GiB | 80 B | – |
| quantiles (histograms over the phase-1 files) | 0.50 GiB | 0.30 GiB | 5 B | – |
| noise fit | 0.50 GiB | 0.30 GiB | 145 B | – |
| confidence (the final posteriors) | 0.50 GiB | 0.30 GiB | 80 B | – |
| initial cells (the piece's selected centres) | 0.50 GiB | 0.30 GiB | 33 B | – |
| MRF profile fit | 0.30 GiB + 4.8 B/gene² | 0.20 GiB | 105 B | – |
| NCV colour fit (the anchor block) | 0.30 GiB + 4.8 B/gene² | 0.50 GiB | 120 B | – |
| NCV calibration of T (`--ncv-method fast`: the rows and the filtered graph of one chunk) | 0.40 GiB | 0.03 GiB | 132 B | – |
| segmentation (load, NCV projection, BMM, `.seg` write) | 0.50 GiB | 0.35 GiB | 145 B | 9.0 kB |
| NCV projection (the chunk's own colour pass) | 0.50 GiB | 0.15 GiB | 149 B | 5.5 kB |
| NCV averaging (`--ncv-method fast`: the phase-1 edges re-read and the filtered graph rebuilt) | 0.50 GiB | 0.02 GiB | 149 B | – |
| NCV colours (the piece-wide Lab map and the `.seg` patch; rows = the largest chunk) | 0.45 GiB | – | 12 B | – |
| `.seg` write | 0.50 GiB | 0.15 GiB | 120 B | 8.3 kB |
| finalisation (cell stats, counts, polygons of one chunk) | 0.50 GiB | 0.15 GiB | 160 B | 4.0 kB |

The floors are additive. The 0.50 GiB floor is what the process still holds
when a stage starts (0.73 GiB measured on a second tissue piece); the two fits
carry their fixed gene-pair/anchor blocks as floors that grow with the square
of the gene panel (the 18 k-gene panels measured 2.0-2.6 GiB, a 5 k one
0.2 GiB). Both the floor and the gene-panel block are paid on top of the
stage's own base and rows, so the row cap subtracts them before it divides the
rest of the limit by the per-row cost: a limit that does not cover them cannot
hold even a one-row chunk (below). The floors are a fixed block measured on a
small piece; a floor above the limit leaves no room for rows. Two rows were split after the fixes: the MRF fit no longer carries
the 300 B per row of its unfiltered graph (it reads the compact `.mrfg`
cache), and the NCV projection and the `.seg` write are stages of their own
again (their old 230 B per row was the segmentation's resident state, which
they inherit). The two EM rows were lowered again when the loops stopped
rebuilding and copying their streams: the `.mrfg` cache is the compact graph
image read straight into the graph (145 -> 105 B per row) and the `.nzg` image
moves into the noise graph instead of being copied per load (185 -> 145 B per
row). The rows stay above every measured EM stage that streams all of its
data (the 25.1 M-molecule crop traces the MRF fit at 2.02 GiB and the noise fit
at 0.66 GiB against 2.68 and 1.64 GiB predicted); see
`notes/limited-memory/chunks/impl-io-1-streaming.md`.

**What the two EM fits keep resident.** The noise fit and the MRF profile fit
re-read the same chunk files on every iteration, so both keep as much of them
in memory as `--memory-limit` allows and stream the rest. The budget they fill
is

    budget = limit - 0.5 GiB - W x the largest chunk

where `W` is the loop's new model row, the **EM streamed chunk**: the working
set one streamed chunk needs on top of whatever stays resident. The budget is
filled, in this order, by the bytes saved per byte held:

1. the MRF probabilities (one float per cluster and row) -- every resident byte
   saves a read *and* a write per iteration;
2. whole chunks' MRF graphs and inputs (the compact `.mrfg` image and the
   `.mrf` input rows);
3. the noise posteriors (2 B per row);
4. whole chunks' noise `.nzg` caches.

The two loops never hold their resident sets at the same time (the noise fit
ends before the MRF fit starts), so each fills the whole budget. Every class
fills chunk by chunk, so a run can keep part of the probabilities (the rest go
to the per-chunk probability files), and a chunk that does not fit is skipped,
not the end of the fill. The plan depends on the limit and the model alone,
never on the host's free memory, so the same plan keeps the same data resident
on every machine. The two new rows (fitted from the RSS traced during the
iterations of the 25.1 M crop at two chunk sizes; see
`notes/limited-memory/chunks/impl-io-2-residency.md`):

| EM streamed chunk | W |
|---|---:|
| MRF fit: the `.mrfg` image, the core flags, the `.mrf` input, the probabilities and the E-step's 16-bit copy | 88 B |
| noise fit: the `.nzg` cache (distances, masks, image), the two pdf rows, the updating ids, the posteriors and the prior floor | 80 B |

Each fit's peak is then bounded by `limit - 0.5 GiB` plus the fixed state the
stage holds anyway (the gene-pair block of the MRF start): the resident set is
bounded by the budget by construction, so the limit still holds, and the
`MRF fit`/`noise fit` rows above now describe the streamed working set.
`--dry-run` prints the residency plan next to the chunk table, `fits.json`
records each loop's budget, resident chunks and resident bytes, and the fit logs
one line per loop. Without `--memory-limit` (only `--chunk-size`) there is no
budget to fill and the historical fallback applies: a class stays whole when it
fits in half of the host's available memory.

The per-chunk stages are the ones that hold one chunk at a time. The piece-wide
stages — the store, the piece's cell stats, count matrices, molecule table and
polygons, the stitch, the merge of a split run and the HTML report — walk one
chunk at a time too; they are modelled separately in
`kPieceWideStageModels` and the dry run prints their predicted peak next to the
chunk's. The count matrices are written block by block in cell order, straight
from the chunk streams, and the cell table is streamed the same way: one block
of 65536 cells plus the label totals the QC rule compares against. The report
stage is bounded on its own: the molecule sample is
`(limit - report fixed block - report per-cell cost x cells) / report
per-sample-row cost` rows. The report row was refitted on four traced runs
(the 25.1 M-molecule kidney crop at 4 GiB, `medium`, the kidney run 5 log and
the whole ovarian slide at 6 GiB; see
`notes/limited-memory/chunks/impl-ncv-fast.md`): its fixed block is 0.30 GiB
of base state plus 0.247 GiB of raster state -- the inset windows' molecules
and their spatial indices, every inset drawing all molecules of its window (at
most 400 k rows each) -- and its linear terms are 467 B per sample row and
101 B per cell (the streamed cell table and the outlines of the inset cells).
The earlier model had a 0.30 GiB base and 380 B per row and 400 B per cell: it
under-predicted the crop's report (2.15 against 2.76 GiB) and over-predicted
the kidney's (5.40 against 3.92 GiB); its cell term was four times the fitted
one, and its fixed block half of it. The outlines are read only for the cells
that fall into the report's inset windows -- a piece with 1.85 M cells never
materialises their polygons (that alone was 7.8 GiB of the kidney's 9.87 GiB
report). The report's NCV manifold always gets its 20 000 UMAP sample
molecules: they are forced into the sample even when the one-in-K stride skips
their row.

The default limit is a fixed number so that two machines produce the same plan,
and it leaves a 16 GB laptop about 9 GiB for the rest of the system;
`baysor run` warns when the machine has less memory available than the limit.
What the noise and MRF fits keep resident across their iterations follows the
limit and this model alone when `--memory-limit` is set (the fill rule above),
so the same plan makes the same choice on every machine; only a run without a
limit (`--chunk-size` alone) falls back to half of the machine's available
memory. `--chunk-size` still overrides the core cap (the memory
limit's cap on core + halo stays in force). A limit that cannot hold even a
one-row chunk of a stage -- the stage's floor, its gene-panel block and its
base plus one row -- is refused: `baysor run` and `baysor run --dry-run` stop
with an error that names the smallest workable limit and the stage that sets
it.

`BAYSOR_CHUNK_MEM_TRACE=1` makes a chunked run log the peak RSS of every stage
(`Memory stage '<stage>' (piece, chunk, rows): peak RSS ...`): each stage resets
the process's high-water mark when it starts. It is a measuring aid; the resets
make `/usr/bin/time`'s maximum RSS the peak since the last stage started, so a
run with the trace logs its own true peak at the end (`Run peak RSS ...`, the
largest RSS the process ever reached, kept across the resets) and writes it to
`run_info.json`; the HTML report states it too. Without the trace
`/usr/bin/time` is exact.

A chunked dry run prints the plan with each chunk's predicted initial cells,
its predicted peak and the stage that binds it, and the piece-wide stages'
peaks (the audit crop, 5 chunks at `--chunk-size 700000`):

```
chunk  component  core molecules  halo molecules  initial cells  predicted peak  binding stage
 1  1  586,471  313,175  4,849  1.78 GiB  NCV fit
 2  1  472,481  464,686  5,051  1.78 GiB  NCV fit
 ...
EM residency (the limit - 0.5 GiB - one streamed chunk budget fills, in order: MRF probabilities, MRF graphs and inputs, noise posteriors, `.nzg` caches):
  MRF fit: budget 5.42 GiB (limit - 0.5 GiB - one streamed chunk: 88 B/row x 937,167 = 78.7 MiB); probabilities 5 of 5 chunk(s) in memory (64.5 MiB of 64.5 MiB); 5 of 5 chunk(s)' data resident (202 MiB); 0.00 B read and written per iteration.
  noise fit: budget 5.43 GiB (limit - 0.5 GiB - one streamed chunk: 80 B/row x 937,167 = 71.5 MiB); posteriors 5 of 5 chunk(s) in memory (8.07 MiB of 8.07 MiB); 5 of 5 chunk(s)' data resident (230 MiB); 0.00 B read per iteration.
Piece-wide stages (chunk peak aside): store 2.50 GiB; report 1.69 GiB; stitch
  933 MiB; cell stats 1.07 GiB; count matrices 1.82 GiB; molecule table
  1.62 GiB; polygons 1.73 GiB; merge: pieces 1.82 GiB (binding: store).
```

Chunks are planned from two 16-unit grids of the piece that the detection pass
already fills — the counts of all kept molecules (the mass the budget counts)
and the counts of the ambient-RNA mask (the cut cost) — and the plan is a pure
function of these grids, the caps and the target: it does not depend on the
input row order, the number of threads or the machine. A piece below the cap
is left alone, and the whole run behaves exactly as before; separate pieces
stay independent.

- **Geometry.** The piece is recursively cut across its longer side into
  `round(sqrt(K · aspect))` strips (`K` is the number of chunks the piece still
  needs and `aspect` its occupied bounding box's), each strip gets its share of
  the chunks, and the cuts are at cumulative-mass quantiles, at least 4 halo
  widths from either end of the piece. Each strip is cut the same way, so a 3:1
  piece becomes roughly square chunks.
- **Seams.** A cut is the cheapest monotone staircase through the ambient-mask
  signal of §2.5 (the edge cost is the lower of the two bins' 3×3-smoothed
  masked counts, so a diagonal pays for every bin edge it crosses), searched in
  a band of `±10 %` of the strip's side with steps of up to 3 bins per row and
  balanced by a Lagrangian per-row penalty. A seam is only admissible when it
  keeps the strip's chunk count, and a leaf-sized side may not become a sliver
  (occupied-bbox aspect ≤ 2.5), else the straight cut is used.
- **Soft target.** The default plans a **soft target**: the number of chunks
  comes from `--chunk-target` (default 0.9) × the core cap, and the seams may
  move mass between chunks as long as every chunk core stays within the cap
  and every chunk keeps at least 40 % of its target (the
  prototype's starvation guard). This is what lets a seam follow sparse tissue
  instead of staying on the mass quantile: the geometry study measured −5 …
  −33 % cells cut for about 15 % more chunks. With 16-unit bins a cut still
  cannot sit on a target exactly: the balance step translates the chosen
  boundary and jogs one row of bins, so a cut lands within one row of the
  target. `--chunk-target 1` (or `--chunk-exact-balance`) is the **exact
  balance** of C3b: every chunk core is at most the core cap and the piece has
  exactly `ceil(mass / core cap)` chunks unless the aspect guard forbids a cut
  (the plan's `notes` and the log say so); this is the minimal chunk count.
  - **The cap wins.** After the exact halo, a chunk whose core + halo exceeds
    the memory limit's row cap is split again (with the target of the current
    mode), and the halo is rebuilt; the plan records `split_chunks` and
    `split_rounds` in `components.json`. With the defaults on the geometry
    slides this fires on the few chunks whose halo share is above ~30 %.
  - **Post-snap re-plan.** With a column prior, the snapped cells can make the
    halo share much larger than the 20 % reserve. The run then re-plans once
    with a core budget of `row cap / (1 + measured halo share)` and rebuilds
    the halo, so a chunk that is just over the cap does not become two
    half-full chunks with two extra seams; any chunk still over the cap is
    split as above. The plan note in `components.json` gives the calibrated
    budget and the measured share.
- **Ownership.** Every 16-unit bin of a chunked piece has one chunk label
  (`chunk_of(x, y)`, like `component_of`). Empty bins inside a piece get the
  label of the nearest occupied bin of the same piece, so every molecule
  belongs to exactly one chunk core. The halo of a chunk is every molecule of
  the piece whose Euclidean distance to the chunk's core sources is at most
  `h = 6 × scale` (21 µm on a scale of 3.5). The sources are the rectangles of
  its 16-unit territory bins and, with a column prior, the **bounding box of
  every prior cell snapped into it**; a snapped cell's source is its own
  extent, not its whole bins, so the halo around a seam reaches `h` from the
  cell and not one bin farther. The candidate bins are found with the exact
  rectangle distance, and a molecule in a candidate bin is written only when
  its own distance is within `h`. A molecule within `h` of a core molecule is
  therefore never missed, and whole bins beyond `h` are not copied. A chunk's
  halo stays inside its own tissue piece: a molecule of another piece is
  segmented with that piece, never as a halo. `--chunk-halo` sets `h`
  explicitly.
- **Prior cells.** With a column prior, an eligible prior cell is never cut by
  a chunk seam: all its molecules are the core of one chunk and of no other.
  The cell goes to the chunk of its centroid's bin (when that bin has none, the
  chunk holding most of the cell's molecules); the geometric seams still choose
  the bin labels and also prefer paths that cross few cells. A cell is eligible
  when its bounding-box diagonal is at most `h`, it holds at most 5 % of the
  chunk cap, and its label appears in one tissue piece; larger labels, labels
  that cross pieces and labels with no stored molecules keep the geometric
  rule. A molecule of a snapped cell that lies in another chunk's bins becomes
  that chunk's halo, and the snapped cell's halo source is its own bounding box,
  not its whole bins. The log, `--dry-run` and `components.json` report the
  prior cells, how many the geometric seams cross, how many are snapped whole
  and how many are left with the geometric rule and why.
  `--no-chunk-prior-cells` turns the snapping off.
- **Scale.** `h` needs the scale before the molecules are loaded. An explicit
  `--scale`, or a scale in a `--global-params` file, is used as is. Otherwise
  the scale is estimated from a **column prior**: the segment centroids of the
  piece's molecules are accumulated in a streaming pass, and the median half
  distance to the nearest centroid (the same rule as the prior scale estimate)
  gives the scale. Image and boundary priors are loaded together with the
  molecules after the store, so a chunked run with them stops with a clear
  message; `--no-chunks` segments such a piece in one run.
- **Store.** The gene and prior tables of a chunked piece come from one pass
  over the input, the same scan that collects the prior centroids, the prior
  counts and the prior-cell geometry; a second pass runs only when
  `--min-molecules-per-gene` drops rows, because the kept-gene prior counts and
  the prior-cell geometry then describe the stored rows only. One pass over the
  input writes, per chunk, its core and halo rows
  to `chunk-<id>.mol`: coordinates, the global gene id of the piece's gene
  list, the prior label, the 1-based input row, a core/halo flag, the
  transcript id and the `confidence` and `cluster` columns when the input has
  them. Next to the records, `chunk-<id>.gene` holds the
  store's gene column, one 32-bit id per row in the store's row order: the
  count matrix is rebuilt from the store, and it needs only that column, not
  the whole record. The gene and prior tables are built per piece
  exactly as the monolith loader builds them (`--min-molecules-per-gene`,
  `--exclude-genes`, `min_molecules_per_segment`, the CSV/Parquet/Atera
  prior numbering), so loading a chunk gives a `MoleculeData` equal to the
  monolith loader restricted to its rows. Per-chunk write buffers are bounded
  (4096 rows each, 1,000,000 rows in total); the free space is checked before
  the first byte is written. The check uses the same full scratch estimate as
  the dry run (`chunk_scratch_bytes()`: the store with its gene column, the
  phase-1 and fit files, the segmentation and the finalisation streams), so a
  run stops with the estimate and the free space in the message instead of
  filling the disk in the fits. The store goes to `--chunk-scratch` (default
  `<output>/chunks`) and is kept: the chunk segmentation reads it, and it is
  the input of the stitching step. `--chunks-run-monolith` removes it (and the
  fit scratch) after the monolith run unless `--keep-scratch` is given.
- **Phase 1.** Chunks of a piece share the parameters that today's monolith
  estimates from the whole piece, and the estimates stay exact. The first per
  chunk pass is today's confidence stage up to its fit: the k-th neighbour
  distance of every molecule and the unfiltered neighbour graph with its edge
  lengths, in the chunk's spatial processing order, written to
  `chunk-<id>.nbr` next to the chunk. The edge lengths are in the chunk's
  normalised coordinates, the units the graph code uses, with the
  normalisation factor in the file. The quantiles take two passes over those
  files and are exact: a fine histogram of the core molecules' distances and
  of the canonical edges' log lengths (one pass), which also plans every bin
  the answers need — the plain ranks (10 % and 90 % of the k-th neighbour
  distance, the 30 % quantile of the unfiltered lengths and the log-length
  median), the MAD's order statistic, the long-edge threshold's bin and the
  kept 30 % rank — and one collect pass that reads those bins' exact values.
  The plan needs only the histogram: the derived quantities use the median's
  bin interval and the certified bracket of its MAD, and the collect pass
  widens that window by a bin at most. A needed bin above the collect cap
  (4 M values) is refined in the same pass into 2^20 sub-bins of its log
  range, and the following pass collects the sub-bin that holds the rank (a
  second level does the same for a sub-bin that is still above the cap).
  Exact quantiles therefore take at most four passes for a piece up to 2^31
  values — two refinement levels split a bin into 2^40 cells, so a cell can
  stay above the cap only if more than 4 M values are (nearly) the same
  double — and the rare such stream still falls back to the per-bin narrowing
  path; both paths produce the same bits. This gives
  the start quantiles of the noise fit, the long-edge threshold (median plus
  two MAD of the log lengths), the 30 % quantile of the kept lengths
  (`min_edge_length`) and of the unfiltered lengths (the noise model's graph
  weights). An edge of the piece is
  counted by the chunk that owns its smaller input row, so every edge is
  counted once and no edge between two chunks twice. When the input has
  duplicate coordinates the graph stage jitters them a second time after the
  confidence stage; that second (clustering) adjacency is written to
  `chunk-<id>.mgraph`, so a piece that fits one chunk gets exactly the graph
  the monolith clusters on. The normalization and the duplicate search are
  done once per chunk: the second build jitters the recorded duplicate points
  with the next draws of the global random stream (the order the monolith
  draws them in) instead of searching for them again. A chunk's halo holds every molecule within `h` of
  its territory, so a core molecule's k-th neighbour distance of at most `h`
  is exact. An isolated molecule (on the glass, say) can have a neighbourhood
  wider than the halo; those few core molecules get their distance
  recomputed over the core rows of all of the piece's chunks before the
  quantiles, so every core distance is the monolith's. They matter more than
  their number: they are the far tail of the noise component, and 146 of them
  moved the noise sigma of the Xenium Prime ovarian slide by 1 %.
- **The noise model over the chunks.** The two-component EM of the confidence
  stage is one pass over the chunks per iteration: a chunk loads its graph,
  distances and probabilities, sweeps its core and halo in place with the
  current parameters and the global class sizes, and adds its core molecules'
  weighted sums to one global M-step. The graph, distances, core flags and the
  prior floor are written once, when the fit starts, to `chunk-<id>.nzg`
  (version 4): the distances as a 2-3 byte index into the chunk's table of
  their distinct values (the coordinates are exact float32 values, so a
  6.3 M-row chunk has 28-38 thousand of them), the core and prior flags as
  bitmaps, and the unfiltered graph as the compact image the sweep reads:
  the per-row word, entry and weight-slot counts as varints, the image's
  entry words as they are, and one weight index per slot into the chunk's
  weight table - about 28 B per row against the 49 of version 2's image with
  its doubles. Reading it is one pass over the rows (the record blocks from
  the counts, the words straight into the graph's own array, the slots through
  the table): no edge is decoded, so the read costs a few nanoseconds per row
  on top of its bytes. Version 3 stored the encoded half list (15 B per row)
  but transposed it into the image on every read, which at 135 ns per row cost
  the streamed noise fit 56 % (see
  `notes/limited-memory/chunks/impl-io-3-encodings.md`). The
  fit reads that file per chunk, or keeps the caches resident for the whole
  fit: the fill rule of [chunks](resources.md#chunks) keeps the posteriors
  first and then as many whole chunks' caches as the budget allows, and reads
  the rest. The probabilities are one 16-bit signal posterior per molecule
  (2 B per row; the noise posterior is its complement), kept in memory or in
  one file per chunk with the same rule. The result is the same either way: the
  fit
  does not depend on the thread count (the sums are accumulated chunk by chunk
  in a fixed order) nor on the input row order, and the 16-bit posteriors move
  the fitted parameters by less than 1e-4 relative. A piece that fits one
  chunk reproduces the monolith's `global_params.json` byte for byte
  (`--chunks-force` plans exactly that single chunk).
- **The cluster profiles over the chunks.** With MRF clustering the piece's
  gene-pair matrix of the ICA start is summed over the core molecules of all
  chunks (dense up to 3000 genes, today's sparse form above), the ICA runs once
  on that sum, and every EM iteration is one pass over the chunks: a chunk
  loads its filtered graph (`chunk-<id>.mrfg`), genes, confidences and
  probabilities, runs today's synchronous E-step with the piece's profiles,
  adds its core molecules to the profile sums and the stop-rule counts, and
  writes its probabilities back. The probabilities, and then whole chunks'
  graphs and inputs, stay resident across the iterations under the fill rule of
  [chunks](resources.md#chunks); each iteration reads the `.mrfg` and `.mrf`
  files of the chunks that did not fit once. The `.mrfg` file (version 5)
  holds the fit's graph as the compact image the E-step reads: the core and
  long-row flags as bitmaps, the per-row word, entry and weight-slot counts as
  varints, the image's entry words and back-offsets as they are, one weight
  index per slot and the chunk's weight table -- ~25 B per row against the 38
  of version 3's image with its doubles, and version 4's 11 B half list, which
  had to be transposed on every read. Reading it is a linear pass over the
  rows: the records from the counts, the words read straight into the graph's
  own array, the slots through the table. The table holds the weights' bit
  patterns, so the graph is
  exactly what the standard builder makes from the same filtered edges and
  every E-step sum keeps its bits. The streamed loops keep one set of input, probability and image
  buffers, sized once to the largest chunk, and warm the next streamed
  chunk's files on a helper thread (`posix_fadvise(WILLNEED)`/`readahead`)
  while the current one computes.
  The global M-step and the quantile stop rule then give the next profile. The
  probabilities stay in memory under the fill rule and otherwise live in one
  `chunk-<id>.mrfprobs` file per chunk; both paths give the same result, and
  neither the thread count nor the chunk order changes it. The
  fitted profiles of every E-step are written as the piece's trajectory in
  `global-params-<piece>.json`; the chunk segmentation does not replay it (the
  labels come from `chunk-<id>.labels`). A piece that fits
  one chunk reproduces the monolith's trajectory and labels bitwise. With
  `--chunks-independent-parameters` every chunk fits its own MRF on its core
  and halo and stores its own trajectory in `chunk-<id>.params.json`.
- **What a run does now.** A run whose piece is above T plans the chunks,
  writes the store, fits the shared parameters and then segments every chunk,
  one at a time, in memory: the confidence of every row is the fitted
  posterior (`chunk-<id>.conf`), the graph is the stored phase-1 graph filtered
  with the piece's thresholds, the molecule clusters are the piece's final MRF
  labels (`chunk-<id>.labels`), and the initial cells are the monolith's: the
  fits select the piece's initial cell centres exactly as a monolith run of
  the piece does (the molecules with confidence ≥ 0.25 in the order of their
  coordinate sum, ties in the monolith's processing order, `n_cells_init`
  evenly spaced ranks) by merging the chunks' sorted candidates, and every
  chunk starts from the centres among its core and halo rows
  (`centres-<piece>.bin`; a piece of one chunk selects them itself). A chunk
  that picked its own centres would start from other cells than the monolith
  (and, with a share of the piece's count for its core only, from fewer per
  molecule than the monolith), which costs more agreement with the monolith
  than any later step. Then today's segmentation and result stage run
  unchanged with these initial cells, the piece's `scale` and the run's `-m`,
  and the chunk's local cells,
  assignment confidences, confidences, clusters, cell-stats row and
  expected-count matrix are written to `chunk-<id>.seg` (the format is in
  [output files](output_files.md#chunk-segmentation-results)).
- **Stitching and finalising.** The chunks' cell versions are then joined
  across the seams: two versions of neighbouring runs match when each is the
  other's best partner by Jaccard index on the molecules both runs processed
  and the index reaches 0.5, matches are closed transitively, and the version
  from the home chunk of the group's mean centroid is kept (the largest
  without one). Every molecule takes the kept version of its own run's cell,
  or, when that cell has no kept version, the kept cell another run gave it;
  the rare molecule left without any stays noise. The versions are grouped in
  one bucket pass (a version's group, its representative and its kept id),
  and the independent groups are resolved in parallel; a whole-kidney piece's
  1.9 M versions are grouped in seconds, not in the 53 minutes the quadratic
  group scan took. The result is one label per
  store row (`chunk-<id>.fin`) and the kept cell of every local cell
  (`chunk-<id>.map`). Each chunk is then finalised once more: it loads its
  core and halo rows with the final labels and computes today's cell
  statistics, QC inputs, polygons and the non-zero counts of the cells it
  keeps. The piece's outputs follow from the chunk files directly: the cell
  table streams the per-chunk cell records (`.cells`) in cell order, the
  molecule table streams the chunks in input row order, the count matrix and
  the expected layer are rebuilt once from `chunk-<id>.fin` with the store's
  gene column and from the `.seg` expected-count block (each cell's rows
  belong to exactly one chunk, its keeper, and the finalisation records each
  chunk's non-zeros so the 10x layout can be sized before the first row is
  written), and the polygons are merged. A piece of one chunk takes today's
  output stage directly and is byte-identical to a one-run monolith. A dataset of several pieces writes
  each piece into `components/<id>/` and merges them as
  [split runs](resources.md#split-runs) do; a small piece of a partly chunked
  dataset goes through the same path as a single chunk.
- **NCV colours.** The piece's NCV colour model is fitted once in the shared
  fit: anchors are sampled deterministically over the whole piece by input row
  number (the confidence ladder of the monolith, then either all candidates or
  a spatial-bin sample), every chunk computes the vectors of the anchors it
  owns from its core and halo, and the chunks project their core molecules with
  the resulting model, a block of molecules at a time. The block's interpolation
  over the anchors uses one anchor index per chunk (the KD-tree over the
  anchors is built once, not once per block). The model, including the
  anchors' 2D UMAP for the later HTML report, is stored next to the piece's
  parameters (`global-params-<piece>.ncv.bin`); the colours go into
  `chunk-<id>.seg` and from there into the merged molecule table's `ncv_color`.
  A single-chunk piece reproduces the monolith's colours bit for bit; in a cut
  piece a neighbourhood that crosses a seam sees only the chunk's halo, which
  is the remaining approximation. Louvain and Leiden clustering are not fitted
  for a chunked piece: the run refuses them and asks for `mrf`, `none` or
  `--no-chunks`.
- **HTML reports.** With `-p`/`--plot`, each chunk writes a report summary next
  to its segmentation (a deterministic sample of its core molecules, exact
  counters and its convergence trace), and the report stage merges the
  summaries into the run's two reports, one chunk in memory at a time. The
  reports carry the split section with the schematic of the pieces and chunks;
  see [HTML reports](reports.md#chunked-runs). A one-chunk piece keeps every
  molecule and its reports are the monolith's apart from that section.
- **Resume.** With `--resume`, a chunk whose `chunk-<id>.seg` is complete and
  was written with the same inputs and options is kept, a matching stitch is
  kept, and a chunk whose finalisation marker and cell record match is not
  finalised again; the piece's cell table and count matrices are always
  rebuilt from the chunk files (they are quick to write). The store and the
  fits are still recomputed (their own resume is a later step), and a `.seg`,
  `.fin` or cell record of another run is reported instead of being reused.
- **Memory of a chunk run.** One chunk is in memory: its rows (`chunk-<id>.mol`),
  its confidence and cluster labels, the filtered graph (one CSR) and today's
  segmentation state; its NCV colours are projected a block of molecules at a
  time and kept as 7 bytes per row. The stage models above predict the peak
  of the largest chunk from its core and halo molecules; the runner logs the
  peak RSS of the process next to every chunk's time. Nothing of the other
  chunks is kept besides their `.seg` files.
- **Memory of the fits.** Phase 1, the quantile passes and the noise fit hold
  one chunk at a time: the confidence stage of a chunk (its k-d tree and
  neighbour search) in phase 1, and one chunk's `.nzg` graph and distances in
  the EM. The noise probabilities of all chunks are 2 bytes per stored row
  (one 16-bit signal posterior); the MRF probabilities are one float per
  cluster and row. They are kept resident, and read from and written to files
  instead, by the fill rule of [chunks](resources.md#chunks): the budget
  `limit - 0.5 GiB - W x the largest chunk` takes the probabilities first and
  then whole chunks' data. A streamed chunk is one sequential read of its
  `.mrfg` and `.mrf` (or `.nzg`) per iteration into buffers that are reused
  and prefetched while the previous chunk computes, so its working set is the
  chunk itself, not a refreshed copy of it. The gene-pair matrix of the ICA start is the piece's
  matrix in the memory of the monolith (dense up to 3000 genes, sparse above);
  the trajectory of the EM is four clusters x genes per E-step (tens of
  megabytes on the validation slides).
- **Memory.** The plan and the store need no per-molecule memory: the peak of
  the whole Atera kidney (1.084 × 10⁹ molecules, T = 16 M, `--min-qv 20`) was
  333 MB under a 2 GB cap; the first store (straight cuts) was 78 chunks and
  60.5 GiB in 42 minutes.
  The per-chunk peak is predicted with the stage models above (not the
  whole-run model) and warned
  about when it exceeds the available memory or the memory limit; `--dry-run`
  prints the plan, the predicted peak and the scratch space without writing
  anything.

### Split runs {#split-runs}

With two or more components, `baysor run` segments each component on its own,
one after the other, and then merges the outputs:

```
[info] The run is split into 2 components: each is segmented on its own, one at a time, into 'out/components', then the outputs are merged. Predicted peak memory: 7.39 GiB (the largest component; 13.8 GiB for the whole dataset at once).
[info] ==================== component 1/2: 11,384,343 molecules, predicted peak 7.39 GiB ====================
...
[info] Component 1/2 done: 11,384,343 molecules, 17776 genes, 43,334 cells, scale 4.00 (939 s).
```

**Each component is a separate run.** Its results are those of a separate
`baysor run` with the same options on a table that holds only the
component's rows, in input order: the run loads only those rows (one pass
over the input per component, with the component map as a row filter) and
estimates everything on them, i.e. its own gene list and
`--min-molecules-per-gene` filter, scale (from the prior, unless `--scale` is
given), initial cell count, noise model, molecule graph, molecule clusters,
NCV colours and iteration stop. No parameter is shared between components.
This is what makes the split safe: the components are farther apart than every
neighbourhood Baysor uses (see the gap above), so the segmentation of a
component does not depend on the others.

**Outputs.** Each component's complete outputs, in the selected output style
and usable on their own (a TMA core, for example), are written to
`<output>/components/<id>/`, with its own log, parameter dump (the effective
parameters of that component) and, with `-p`, its own HTML reports. Then the
top-level files are merged from them by streaming (the merge holds one block
of rows or cells at a time, never the whole dataset):

- the molecule table, cell statistics, polygons (2D and 3D) and count
  matrices (with the expected counts) of the whole dataset, in the usual
  names and formats;
- every molecule and every cell has the id of its component in a column
  `component` (in the molecule table right before `is_noise`, which stays
  last; the last column of the cell statistics), and the Loom count matrix in
  the column attribute `component`;
- the molecules are grouped by component (component 1 first), in input order
  within each component;
- cells are renamed so that they are unique over the dataset and stay
  integers (`GeometryCollectionLegacy`): the cells of component *c* are
  numbered after those of components 1 to *c* - 1, i.e. `cell_<n>` of
  `components/<c>/` is `cell_<n + offset>` at the top level, with the offsets
  in `run_info.json`;
- the count matrices have the union of the components' gene lists, in the
  usual (sorted) order; a gene a component does not have counts 0 in its
  cells;
- `run_info.json` has a `components` block (each component's molecules,
  genes, cells, cell offset, scale, iterations and time);
- with `-p` and a chunked piece, the top-level `report.html` is the whole
  run's report (the split section shows the pieces and chunks; see
  [HTML reports](reports.md#chunked-runs)); without a chunked piece it is one
  overview: the map of the components with their ids, a table of the
  components and links to their own `report.html` (it does not load the
  molecules).

Molecule clusters (`cluster`) and NCV colours (`ncv_color`) are computed per
component: cluster 2 of one component has nothing to do with cluster 2 of
another, and the colours of two components cannot be compared.

The per-component directories are kept: they are the components' own results,
the source of the merge and the unit of `--resume`. They take as much disk
space as the merged files (the outputs are stored twice); delete
`components/` after the run if the merged files are all you need.

**Memory and time.** The memory check before loading uses the largest
component, and so does `--dry-run`: it says that the run will be split, prints
the estimate of the largest component and the time summed over all
components. Each component's own estimate is logged when it starts. Loading
a component reads the input once more (the pass costs about as much as the
detection pass above), and the merge reads and writes the outputs once.

**Resume.** `--resume` keeps every component that finished (a
`components/<id>/component.json` marker, written after its outputs) if the
parameters and the partition are unchanged, continues the interrupted
component from its checkpoint (in `components/<id>/checkpoint/`, or
`<checkpoint-dir>/component_<id>/` with `--checkpoint-dir`) and runs the
remaining ones, then merges. With other parameters a finished component is
refused, as a checkpoint is.

The split works with every input (CSV, Parquet, Atera, the platform flags),
2D and 3D data, priors from a column, an image mask or boundaries, a given or
estimated `--scale`, `--crop` (the pieces are found inside the crop), both
output styles, every polygon and count-matrix format and checkpoints.

## Sizing a cluster job

For a first estimate of the `memory` and `time` a pipeline step needs, run
`baysor run --dry-run` with the intended arguments and take the upper end of the
printed bands, then add 10-20 % for the cluster's memory accounting. For
example, the whole Xenium lung slide (10.6 M molecules, 377 genes, 8 threads) is
predicted at 5.8 GiB / 2.9 h CPU / 33 min wall; the measured run on a host at
load 19 was 5.3 GiB, 167 CPU-min and 63 min of wall time, so use the CPU band
for the wall time of a busy cluster. A 10^9-transcript slide does not fit this
model's extrapolation well and should be tiled.
