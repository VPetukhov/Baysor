# Large datasets and resources

Baysor keeps roughly 0.27 KB per molecule in memory (with the expected-count
matrix and the default NCV colours), so a whole Xenium slide with 10 M
transcripts needs about 2.6 GiB and about 45 CPU-minutes, roughly 10 minutes at
8 threads (see [Profiling](performance/profiling.md)). This page shows how to predict that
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

Predicted peak RSS   644 MiB   (band 387 MiB - 966 MiB)
Predicted CPU time   7.63 min   (band 4.19 min - 13.7 min)
Predicted wall time  67.5 s at 12 threads   (band 33.8 s - 2.25 min)

  Model: RSS = 88.0 MiB + molecules x 219 B + NCV colours (fast): 44.0 MiB + molecules x 12 B + 21.8 B x genes^2 (dense below 3000 genes) or 0.53 B x genes^2 (sparse) + molecules x 36 B expected counts; CPU = 4.1 s + per-molecule terms + 9 s x min(molecules, 200000)/200000 + 1.5 s x genes/1000 (fast NCV colours). Fitted to measurements of the current code; see https://kharchenkolab.github.io/Baysor/latest/resources/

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

Both formulas were refitted (wave C, C8) to the measurements of the current code
in the C8 ladder: 26 real datasets from 0.12 M to 2 M molecules (0.24 k to
17.5 k genes, 2D and 3D, with and without a prior, `--ncv-method fast`, `full`
and `no`, `--plot`, 1 to 24 threads, and the 31.4 M-molecule CosMx colon
chunked at 4 GiB). The constants are in
`include/baysor/utils/resource_estimate.h`.

**Peak memory** (bytes):

```
RSS = 88 MiB
    + molecules x 219 B           (+ 120 B per molecule in 3D)
    + molecules x 36 B            (2D) or x 68 B (3D): only above 2^31
                                   molecules or with BAYSOR_FORCE_WIDE_INDICES=1
                                   (64-bit molecule-ID arrays; the cost follows
                                   the edges per molecule)
    + NCV colours (unless --ncv-method no):
        44 MiB + molecules x 12 B
        + 21.8 B x genes^2        (when genes <= 3000: dense ICA matrices)
        + 0.53 B x genes^2        (when genes > 3000: sparse truncated solver)
    + 305 MiB                     (--cluster-method louvain or leiden)
    x 1.02                        (-p / --plot)
    + molecules x 36 B            (expected counts, unless --no-expected-counts)
```

The expected-count term is the accumulator of the
[expected-count matrix](outputs.md#expected-counts), added at its exact size.
The NCV colour block (both `fast` and `full`) pays the basis state, the
Lab-map sample (3 floats per molecule) and the gene x gene matrices of the
colour basis; `--ncv-method no` drops the whole block, genes included (measured
127.8 vs 173.2 MiB at 130 k molecules, 312 genes). The `genes^2` terms are why
a big panel costs memory without being used densely: below 3,000 genes the
colour basis builds dense gene-by-gene matrices, above it the sparse truncated
solver is used. A 130k-molecule crop with 2,200 genes therefore needs more
memory than the same crop with 4,600 genes (252 vs 200 MiB measured on the
2,172-gene and 4,603-gene crops; the sparse solver pays only 0.53 B/gene²).
Measured examples: 130k molecules with 315 genes use 170 MiB, 550k with 321
genes 272 MiB, 2 M with 321 genes 662 MiB, 2 M with 4,840 genes 663 MiB, 2 M
with 960 genes 688 MiB. `louvain`/`leiden` clustering keeps its anchor graph
and cluster arrays on top of the MRF path: +192 to +359 MiB on four measured
runs, modelled as a fixed 305 MiB. The peak does not depend on the thread count
beyond about ±5 % (1 to 24 threads measured).

**CPU time** (seconds, all threads together):

```
CPU = 4.1 s + molecules/1e6 x 60 x ( 3.74 x (genes/1000)^0.20
                                   + 0.44 x (molecules/1e6)^0.50 )
      + molecules/1e6 x 39 s       (3D)
      + 9 s x min(molecules, 200,000)/200,000
      + 1.5 s x genes/1000         (fast NCV colours, default)
      or 20.4 s + 57.8 s x molecules/1e6  (--ncv-method full)
```

The default `fast` colours add the capped rotation block (9 s, flat in
molecules: 7.8 s at 130 k and 9.8 s at 2 M measured) and 1.5 s per 1,000 genes
for the gene UMAP; they add no per-molecule cost and no RSS factor. `full` adds
20.4 s plus 57.8 s per million and no extra peak memory over `fast` (607.9 vs
662.1 MiB at 2 M, 207.2 vs 213.8 MiB at 150 k), while `--ncv-method no` adds
neither term. The first per-molecule term is the gene-panel cost (neighbourhood
kNN with `k = genes/10` and the ICA initialisation), the second is the
super-linear part of the BMM loop and molecule clustering; the gene exponent is
0.20 rather than 0.55 because a 17.5 k-gene panel costs almost the same CPU as
a 2.7 k one (87.5 vs 82.8 s at 150 k molecules). CPU time is the total over all
threads and grows about 10-20 % at 24 threads on a shared host.

**Wall time** converts CPU time with the serial share of the run, which falls
with size (small crops are dominated by the serial NCV colour layout):

```
serial = 0.07 + 0.5 x exp(-molecules / 200,000)
wall   = CPU x (serial + (1 - serial) / threads)
```

The printed bands are x[0.6, 1.5] for memory, x[0.55, 1.8] for CPU time and
x[0.5, 2.0] for wall time.

### How accurate is it?

Model/measured ratio over the C8 ladder (6 threads unless noted, 500 fixed
iterations for the CPU runs):

| group | points | memory | CPU |
| --- | ---: | --- | --- |
| monolith calibration runs (fit) | 19 | 0.89-1.16 | 0.64-1.24 |
| monolith held-out runs (2,672- and 960-gene 2 M crops) | 2 | 0.95-0.95 | 0.58-0.96 |
| `louvain` runs (the memory term fitted on three, one held out) | 4 | 0.69-1.10 | not modelled |
| chunked runs, the run peak (largest chunk or piece-wide) | 7 | 0.83-1.50 | not modelled |

The CPU ratios spread over 0.64-1.24 because two crops with almost the same
molecule and gene counts differ by 40 % (59.5 and 82.8 s at 125 k molecules and
2,200-2,700 genes); the memory ratios are within 16 % on the fit runs and 5 % on
the held-out ones. Peak memory does not depend on the load. The chunked runs'
CPU is higher than the monolith's by 1.5-1.9x (chunk overhead: 883 vs 448 s on
the 2 M crop at 30 k chunks), which the CPU model does not include.

What the model does not capture: the CPU time of `--cluster-method louvain` and
`leiden` (measured 1.2-4.4x the MRF CPU: 225 vs 51 s at 150 k/960 genes and
2907 vs 548 s at 2 M/960 genes, but 108 vs 88 s at 150 k/17,533 genes); the
chunk overhead of a chunked run's CPU; the memory of a chunked run's
once-per-piece fits when a large piece is cut into very small chunks (the fits
hold the piece's data resident: 464 MiB on the 2 M crop forced into 30 k chunks
against 297 MiB at 300 k chunks); hardware speed (the constants are for the
measured host, a modern Xeon; a faster CPU uses the same memory),
pathological datasets where segmentation iterates far more than usual, and GPU
builds.

## Early warning during a run

After loading, every `run` logs the same estimate for the data it actually
loaded, and warns when the prediction does not fit into the memory the process
may still allocate:

```
[info] Resource estimate: peak RSS 2.62 GiB (1.57 GiB-3.93 GiB), CPU 46.2 min (25.4 min-1.39 h), wall 7.58 min at 8 threads for 10,605,483 molecules, 377 genes.
[warn] Resource check: the predicted peak memory (2.62 GiB) exceeds the available memory (1.9 GiB); this run may be killed. Try --crop auto, --ncv-method no, no -p/--plot.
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
- fewer threads do not lower peak memory (measured within ±5 % from 1 to 24
  threads), so the estimate does not suggest them; more threads shorten the
  wall time;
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
  the window is chosen from the input as before, which gives the same bounds
  as the interrupted run (the search is deterministic), so the checkpoint
  still matches. Resuming without the crop option does not restore those
  bounds.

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
  molecules outside tissue are never dropped: a debris piece goes whole to one
  component, the one holding the significant tissue bin closest to a bin of the
  debris piece (ties: raster order), so a piece across the border between two
  components is not cut through; molecules outside tissue belong to the
  component of their nearest significant tissue bin, and the map shows them in
  that component's colour;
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
  passes the size rule is debris and joins the component of its bin closest
  to a significant tissue bin;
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
the later steps segment it in bounded memory. A piece below the cap whose
monolith memory estimate is above `--memory-limit` also goes through the chunk
line, as a single chunk: its stages are then bounded by the limit and it writes
the monolith's data outputs (the one-chunk identity), while the dry run says
that it runs as one chunk because its monolith estimate is above the limit.
Pieces outside that window run as before and write no scratch; `--no-chunks`
keeps the monolith for every piece. Separate pieces stay independent, and the
plan is a pure function of the piece's 16-unit grids and the options: the input
row order, the thread count and the machine do not change it.

**`--memory-limit` (default 6 GiB) is the primary control, not a molecule
count.** Every per-chunk stage is predicted to run within the limit by its own
model,

    peak = floor + gene-panel block + base + bytes per (core + halo) row
                       + bytes per initial cell x the chunk's initial cells

and the chunk cap is the smallest of the stages' linear caps. The floor, the
gene-panel block and the base are paid on top of the rows, so the cap
subtracts them from the limit first: a limit that cannot hold even a one-row
chunk is refused, with the smallest workable limit and the stage that sets it.
`--chunk-size` overrides the core cap, never the limit's cap on core + halo.
The default limit is a fixed number so that two machines produce the same plan,
and it leaves a 16 GB laptop about 9 GiB for the rest of the system; the run
warns when the machine has less memory available than the limit.

The rows were refitted (wave C, C8) to the stage peaks traced with
`BAYSOR_CHUNK_MEM_TRACE` on the C8 ladder (the 130 k and 550 k crops, the 2 M
crops at chunk size 30 k and 300 k, the 3D crops and the 31.4 M CosMx colon at
4 GiB); `base` is zero in every row and the floor is what the process holds
when the stage starts.

| stage | floor | per core + halo row | per initial cell |
|---|---:|---:|---:|
| phase 1 (3D / 2D: k-d tree, neighbours, adjacency) | 88 MiB | 328 B | 7.3 kB |
| exact far distances | 150 MiB | 150 B | – |
| quantiles | 186 MiB | 150 B | – |
| noise fit | 168 MiB | 150 B | – |
| confidence | 168 MiB | 150 B | – |
| initial cells | 169 MiB | 123 B | – |
| MRF profile fit | 177 MiB | 150 B | – |
| NCV colour fit | 240 MiB + 6.1 B/gene² | 39 B | – |
| NCV calibration (`--ncv-method fast`) | 213 MiB | 150 B | – |
| segmentation (load, NCV projection, BMM) | 91 MiB | 111 B | 9.3 kB |
| NCV projection (`--ncv-method full`) | 91 MiB | 111 B | 9.3 kB |
| NCV averaging (`--ncv-method fast`) | 130 MiB | 150 B | – |
| NCV colours (piece-wide) | 177 MiB | 150 B | – |
| `.seg` write | 109 MiB | 237 B | 5.6 kB |
| finalisation (cell stats, counts, polygons of one chunk) | 94 MiB | 105 B | 9.1 kB |

The floors are 88-240 MiB on the ladder's 130 k-470 k rows and ~340 MiB on the
31 M colon (the resident set of the piece and the whole input pass the trace
measures); the NCV fit's gene-panel block is 6.1 B per gene² (1.88 GiB on an
18 k-gene panel) and grows with the square of the panel. The stages from far
distances to the NCV colours run once per piece and hold the piece's data
resident, so their traced peak grows with the piece, not with the chunk
(422 MiB on a 550 k-row chunk of the 31.4 M colon, 112 MiB at 56 k rows); their
per-row slope is capped at 150 B/row so that the cell-bearing per-chunk stages
still set the row cap for dense inputs. The piece-wide stages — the store, the
cell statistics, the count matrices, the molecule table, the polygons, the
stitch, the report and the merge — walk one chunk at a time too and are
evaluated once per piece (or over all pieces for the store and the merge):
the store's tables are per prior label: 99.4 MiB + 2.42 B per core row +
2.24 kB per prior label (the dry run charges it with the plan's prior-label
count; traced on 579, 540, 0, 3,620, 9,785, 11,011 and 80,641 labels, 0.86-1.06
predicted/measured); the stitch 161 MiB + 72 B per row + 456 B per cell;
cell stats 172 MiB + 999 B per cell; count matrices 179 MiB + 1.05 kB per cell;
molecule table 172 MiB + 973 B per cell; polygons 172 MiB + 998 B per cell;
merge: pieces 120 MiB + 390 B per cell; the report keeps its own row (0.30 GiB
base, 0.247 GiB raster, 467 B per sample row, 101 B per cell); and `--dry-run`
prints their predicted peak next to the chunk's.

**What a chunked run does.** One pass over the input writes the store: per
chunk its core rows and the halo, and per piece its gene and prior tables built
exactly as the monolith loader builds them. Column, image-mask and
boundary-table prior labels are all assigned once in the tables/store passes,
so they travel through the chunk line alike. The piece's shared parameters are
then fitted from all chunks with the monolith's rules and exact values: the
k-th neighbour distances and the graph thresholds, one noise model, one set of
MRF cluster profiles and labels (with MRF clustering) and one NCV colour model.
On a piece that fits one chunk, Leiden or Louvain clustering runs the
monolith's graph clustering on the loaded chunk and shares its NCV basis with
the colours.
Each chunk is segmented in memory with those parameters and with the piece's
initial cells — the monolith's selection, merged from the chunks' candidates —
and its local cells, confidences, clusters, cell statistics and expected counts are
written to the chunk scratch. The cells of neighbouring chunks are then
stitched across the seams, and the piece's outputs are assembled from the
chunks.

- **Geometry.** The piece is recursively cut across its longer side into
  `round(sqrt(K · aspect))` strips (`K` is the number of chunks the piece still
  needs and `aspect` its occupied bounding box's); each strip gets its share of
  the chunks, and the cuts are at cumulative-mass quantiles, at least 4 halo
  widths from either end of the piece. Each strip is cut the same way, so a 3:1
  piece becomes roughly square chunks.
- **Seams.** A cut is the cheapest monotone staircase through the ambient-RNA
  mask of the piece (the edge cost is the lower of the two bins' 3×3-smoothed
  masked counts, so a diagonal pays for every bin edge it crosses), searched in
  a band of ±10 % of the strip's side with steps of up to 3 bins per row and
  balanced by a Lagrangian per-row penalty. A seam is only admissible when it
  keeps the strip's chunk count, and a leaf-sized side may not become a sliver
  (occupied-bbox aspect ≤ 2.5), else the straight cut is used.
- **Soft target.** The number of chunks comes from `--chunk-target`
  (default 0.9) × the core cap, and the seams may move mass between chunks as
  long as every chunk core stays within the cap and every chunk keeps at least
  40 % of its target; `--chunk-target 1` targets the cap itself. A region whose
  planned chunks are over-full (more mass than the cap holds, or an average
  mass more than halfway from the soft target to the cap, so its cuts have no
  room for the seams) gets the chunks the target asks for
  (`ceil(mass / target)`); an ordinary soft-target region keeps its chunk
  count. After the exact halo, a
  chunk whose core and halo exceed the limit's row cap is split again and its
  halo rebuilt; with a column prior the run re-plans once with the measured
  halo share, so that a chunk just over the cap does not become two half-full
  chunks with two extra seams. All are reported in the plan's notes and in
  `components.json`.
- **Ownership and halo.** Every 16-unit bin of a chunked piece has one chunk
  label (`chunk_of(x, y)`, like `component_of`); empty bins inside a piece join
  the nearest occupied bin of the same piece, so every molecule belongs to
  exactly one chunk core. The halo of a chunk is every molecule of the piece
  within the Euclidean distance `h = 6 × scale` of the chunk's core sources
  (its territory bins and, with a prior, the bounding box of every prior
  cell snapped into it): a molecule within `h` of a core molecule is never
  missed, whole bins beyond `h` are not copied, and a chunk's halo stays inside
  its own tissue piece. `--chunk-halo` sets `h` explicitly.
- **Prior cells.** With a column, image or boundary prior, an eligible prior cell is never cut by
  a chunk seam: all its molecules are the core of one chunk and of no other.
  The cell goes to the chunk of its centroid's bin (or, when that bin has none,
  the chunk holding most of the cell's molecules). A cell is eligible when its
  bounding-box diagonal is at most `h`, it holds at most 5 % of the chunk cap,
  and its label appears in one tissue piece; larger labels, labels that cross
  pieces and labels with no stored molecules keep the geometric rule. The log,
  `--dry-run` and `components.json` report the prior cells, how many the seams
  cross, how many are snapped whole and how many keep the geometric rule and
  why. `--no-chunk-prior-cells` turns the snapping off.
- **Scale.** `h` needs the scale before the molecules are loaded. An explicit
  `--scale` is used as is; otherwise the scale is estimated from the prior with
  the monolith's rule: a column prior or a boundary table from the median half
  distance to the nearest segment centroid, an image mask from the
  `sqrt(area/pi)` radii of its cell areas. An image mask is read in its
  molecule window (not the whole slide), and a piece's labels keep the mask's
  own label ids. The label image window is held in memory during the tables and
  store passes: the windows of pieces are batched greedily in piece order up to
  a quarter of `--memory-limit` (5 B per pixel; 512 MiB without a limit, and a
  single larger window is loaded alone), so the input is read once per batch
  and stays bounded. A boundary table loads its polygons once for the union of
  the pieces' bounds and labels all pieces in one tables pass and one store
  pass.
- **Approximation at the seams.** A molecule near a seam sees its chunk's
  halo, not the whole piece, so its NCV neighbourhood is truncated at `h`; the
  measured colour profile across a chunk border shows no step, and a piece of
  one chunk reproduces the monolith's colours, labels, cell statistics,
  polygons and expected counts bit for bit, including inputs with
  near-duplicate coordinates. A cell cut by a seam is joined back: two
  versions of neighbouring chunks match when each is the other's best partner
  by the Jaccard index on the molecules both processed (at least 0.5), matches
  close transitively, and the version from the home chunk of the group's mean
  centroid is kept, so a cell that crosses a seam is one cell with its
  statistics computed from all of its molecules. The cells along a seam are
  the remaining difference from a monolith run.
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
- **Restrictions.** A one-chunk piece accepts every clustering method (`mrf`,
  `none`, `louvain`, `leiden`) and every prior type (none, column, image mask,
  boundary table). A single-piece run with an image or boundary prior above the
  chunk cap is now cut into chunks (it used to fall back to the monolith above
  the limit), so its results come from the chunk line. A piece cut into
  several chunks accepts every prior type and `mrf`/`none` clustering;
  `louvain` and `leiden` need the shared clusters across chunks, so a run whose
  piece is cut with them falls back to segmenting each piece in one run, with a
  warning that states the predicted peak memory, and stops only when that peak
  is above the memory the machine has available. An `mrf`/`none` one-chunk
  piece keeps the chunk line's bounded stages; a one-chunk piece with
  `louvain`/`leiden` holds the piece's graph clustering and NCV basis and may
  peak like a monolith run of that piece.
- **Measuring.** `BAYSOR_CHUNK_MEM_TRACE=1` makes a chunked run log the peak
  RSS of every stage (`Memory stage '<stage>' ...`) and its own true run peak
  in `run_info.json`; each stage resets the process's high-water mark, so
  without the trace `/usr/bin/time` is exact.

A chunked `--dry-run` prints the plan: first the routing line of every piece
that runs as one chunk because its monolith estimate is above `--memory-limit`
(`Piece N runs as one chunk: its monolith estimate X is above --memory-limit
Y.`), then per chunk the predicted initial cells, the predicted peak and the
stage that binds it, the EM residency (what the noise and MRF fits are expected
to keep in memory under the limit; a real run logs instead the residency the
fits choose), the piece-wide stages' peaks and the estimated scratch space:

```
chunk  component  core molecules  halo molecules  initial cells  predicted peak  binding stage
 1  1  222,628  62,800  8,764  254 MiB  NCV calibration
 2  1  300,202  97,548  12,212  298 MiB  phase 1 (2D)
 ...
Piece-wide stages (chunk peak aside): store 125 MiB; report 1.42 GiB; stitch
  333 MiB; cell stats 250 MiB; count matrices 261 MiB; molecule table 248 MiB;
  polygons 250 MiB; merge: pieces 150 MiB (binding: report).
```

(with `--memory-limit 2G --chunk-size 300000` on the 2 M-molecule Xenium breast
crop; the run measured 312 MiB and 297 MiB of stage peak in the trace).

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
  numbered after those of components 1 to *c* - 1, i.e. `cell_<n>` of a piece
  is `cell_<n + offset>` at the top level, with the offsets in
  `run_info.json` (in the plain split run `cell_<n>` is in
  `components/<c>/`);
- the count matrices have the union of the components' gene lists, in the
  usual (sorted) order; a gene a component does not have counts 0 in its
  cells;
- `run_info.json` has a `components` block (each component's molecules,
  genes, cells, cell offset, scale, iterations and time);
- `report.html` (`-p`): for a run whose pieces are cut into chunks, the
  top-level `report.html` is the whole run's report (the split section shows
  the pieces and chunks; see [HTML reports](reports.md#chunked-runs));
  otherwise it is one overview: the map of the components with their ids, a
  table of the components and links to their own `report.html` (it does not
  load the molecules).

Molecule clusters (`cluster`) and NCV colours (`ncv_color`) are computed per
component: cluster 2 of one component has nothing to do with cluster 2 of
another, and the colours of two components cannot be compared.

**A plain split run keeps the per-component directories:** they are the
components' own results, the source of the merge and the unit of `--resume`.
They take as much disk space as the merged files (the outputs are stored
twice); delete `components/` after the run if the merged files are all you
need.

**A chunked multi-piece run writes the merged files directly.** When any piece
is cut into chunks (or goes through the chunk line as one chunk), the pieces
are segmented and stitched from the chunk store and the run writes the
top-level files once, piece after piece, without per-piece copies under
`components/<id>/`. The files and their bytes are the same as a split run's
merged files (the `component` columns, the union gene list and the offset cell
numbers); the differences are:

- there are no `components/<id>/` directories, so no per-piece logs, parameter
  dumps, `report.html`, `component.json` or `run_info.json`; the top-level
  parameter dump has the parameters as given (no per-piece effective dumps);
- `run_info.json`'s `components` block lists the pieces without a `directory`;
- with `-p`, `report.html` covers the whole run (see
  [HTML reports](reports.md#chunked-runs));
- `--resume` keeps the finished chunk results (their `.seg`, stitch and
  finalisation fragments in the chunk scratch) and the shared fits are
  recomputed; the shared output files are written again from the kept
  fragments. There is no per-piece marker or checkpoint to keep a finished
  piece on its own.

The run therefore writes each output file once instead of writing per-piece
copies and merging them: it needs half the output disk and one less read and
write of every merged file (on a multi-piece slide, of the molecule table,
count matrix and polygons too). Per-piece outputs for a TMA core or a separate
re-run of one piece are not written; run on a table of that piece's molecules
if you need them. The scratch store of the chunk line remains in
`<output>/chunks` (or `--chunk-scratch`) while the run is in progress and is
removed at the end unless `--keep-scratch` is given.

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
remaining ones, then merges. A component whose NCV colours, polygons or
report failed (exit code 3) gets no marker: `--resume` redoes those steps from
its post-segmentation checkpoint. A finished component is compared as a
[checkpoint](checkpoints.md#resume) is: another thread count keeps it, other
parameters that affect the results refuse the resume and are named, and other
output options (the output-only keys, `--plot`, `--ncv-method`,
`--output-style`, `--polygon-format`, `--count-matrix-format`) segment the
component again, so that its outputs match them.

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
