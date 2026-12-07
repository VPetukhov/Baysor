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

  Model: RSS = 115 MiB + molecules x (517 B + wide-mode term) + gene term + molecules x 36 B expected counts; CPU = 20 s + per-molecule terms + fast NCV colour terms. Fitted to cpp-0.9.0 measurements; see https://kharchenkolab.github.io/Baysor/latest/resources/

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
Only an int64 arithmetic bound remains above any real machine (about 2e15
molecules); an input above it stops while loading with an error that names
the bound.

Molecule IDs above 2^31 affect two further structures, which are also sized by
the data: the checkpoint format (unchanged, its sizes were already 64-bit) and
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

## Sizing a cluster job

For a first estimate of the `memory` and `time` a pipeline step needs, run
`baysor run --dry-run` with the intended arguments and take the upper end of the
printed bands, then add 10-20 % for the cluster's memory accounting. For
example, the whole Xenium lung slide (10.6 M molecules, 377 genes, 8 threads) is
predicted at 5.8 GiB / 2.9 h CPU / 33 min wall; the measured run on a host at
load 19 was 5.3 GiB, 167 CPU-min and 63 min of wall time, so use the CPU band
for the wall time of a busy cluster. A 10^9-transcript slide does not fit this
model's extrapolation well and should be tiled.
