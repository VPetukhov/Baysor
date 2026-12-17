# Checkpoints and resume

A long `baysor run` that fails, runs out of memory, hits a scheduler time
limit or is stopped with Ctrl-C keeps its progress in the [chunk
scratch](output_files.md#chunk-scratch-files), and `--resume` continues from
the kept finished chunks, stitch and finalisation fragments:

```bash
baysor run -c config.toml -o out molecules.parquet            # interrupted
baysor run -c config.toml -o out molecules.parquet --resume   # continues
```

When a run stops, its last log message gives the exact command to resume. A
resumed run gives the same output files as a run that was never interrupted,
byte for byte.

## When checkpoints are saved

| When | What it saves the run from repeating |
| --- | --- |
| After molecule clustering | The clustering. |
| During the segmentation iterations, every `--checkpoint-interval` (default `30m`) | All iterations up to the checkpoint. |
| Before the final 50-iteration vote window, if a tenth of the interval has passed since the previous checkpoint | The iterations before that point. |
| After the segmentation | The whole segmentation, including the [expected-count matrix](outputs.md#expected-counts): a failure in the NCV colors, the polygons or the output files needs only these steps again. |

Loading, confidence estimation and the molecule graph are not saved: they
take about 5 % of a run and are recomputed on resume.

There are no checkpoints during the final vote window (50 iterations, or all
iterations for shorter runs), whose assignments feed the final vote. A run
interrupted there resumes from the checkpoint before it. With the default
[`--iters auto`](run.md#iters-auto), the vote window follows the
iteration at which the plateau rule fires: that iteration takes the place of
the checkpoint before the window, and the resumed run stops at the same
iteration as the uninterrupted one.

The checkpoint is one file, `<output>/checkpoint/checkpoint.bin`. Every new
checkpoint replaces the previous one only once it is completely written, so
an interruption during the write leaves the previous checkpoint usable. A run
that finishes without errors removes the checkpoint (keep it with
`--keep-checkpoints`). If a checkpoint cannot be written, for example
because the disk is full, the run logs a warning and continues.

## Multi-piece and chunked runs

A multi-piece run or a piece cut into chunks is segmented chunk by chunk, and
each finished chunk's segmentation is a result file of its own in the
[chunk scratch](output_files.md#chunk-scratch-files). `--resume` keeps every
chunk whose result is complete and was written with the same store, parameters
and options, and segments only the others. A result written by another run
(another store, other parameters or options) is reported as a mismatch instead
of being reused, and a truncated file is segmented again. There is no
checkpoint inside a piece's segmentation loop: the resume unit is a chunk.
The `--checkpoint-interval`, `--checkpoint-dir`, `--keep-checkpoints` and
`--no-checkpoints` options are accepted for now and have no effect on a run;
the checkpoint file below is no longer written.

The same applies to the two steps after the segmentation: the stitch
and a chunk's finalisation fragments (its cells, polygons, report summary and
marker) are kept when their fingerprints and markers match the chunk results
and the output options. The store is kept when it was written from the same
input file, options and chunk plan and every chunk file is complete (the
tables pass over the input that plans the chunks still runs); otherwise it is
written again. The shared fits are deterministic and are recomputed on
resume. A completed run removes the whole chunk scratch unless
`--keep-scratch` is given, so `--resume` only helps a run left interrupted (or
one with `--keep-scratch`). A run with a failed optional step or a failed
piece keeps its scratch so `--resume` can redo it.

The run writes its output files directly, one set for the whole run (also for
several tissue pieces; see [Split runs](resources.md#split-runs)). There is no
per-piece output marker: on resume the shared files are written again from the
kept chunk fragments, and an interruption while the outputs are being written
restarts that output stage. The writers replace each file atomically, so a
resumed run leaves no partial output file. A piece that fails a dataset-level
check is recorded as `failed: <message>` in `run_info.json`; `--resume` keeps
the other pieces' finished work and retries it.

On resume the run compares its saved parameters with the current command.
Another thread count is accepted. A result-affecting change is refused and
named. An output-only change does not refuse the resume: polygon, output style
and report changes rewrite the affected output steps from the kept chunk
results, while a changed `--ncv-method` or neighbourhood size segments the
chunks again with the new fits (the NCV model and colours are part of a
chunk's result).

## Size and cost

Checkpoints are compressed. The checkpoint during the iterations holds the
cell assignment and the parameters of every cell; the one after the
segmentation holds the cell assignment and the expected-count matrix; the
one after clustering is smaller.
Measured sizes:

| Dataset | Molecules | After clustering | During the iterations | After segmentation |
| --- | ---: | ---: | ---: | ---: |
| Xenium lung crop | 130 k | 0.1 MB | 0.7 MB | 0.8 MB |
| MERFISH ileum | 820 k | 0.5 MB | 3.6–4.1 MB | 3.2 MB |

That is about 4–6 bytes per molecule in the largest checkpoint, or about
0.3–0.4 GB for a 70-million-molecule slide. The payload is compressed in 4 MiB
blocks on all the threads of the run, so writing a checkpoint takes about 0.2 s
per million molecules; the flush to disk runs in the background. On the 820
k-molecule run (6 minutes at 4 threads) the default checkpoints add under 0.1 %
of the run time.

The expected-count matrix takes 8 bytes per non-zero entry before
compression (about 0.4 MB of the 0.8 MB on the lung crop, 0.8 MB on the
ileum); it is absent with `--no-expected-counts`.

## Resume

Resume with the same Baysor version and the original input and result-affecting
settings. Baysor refuses a checkpoint written by a different Baysor version or
with another checkpoint format version (both older and newer ones). The header
records that format version, and it changes with the payload also between
unreleased builds, so a checkpoint written by the build that started the run is
the only one that resumes. If the build changed, run without `--resume` to start
again from the beginning (this replaces the checkpoint).

Rerun the same command with `--resume`. Baysor checks that the checkpoint
belongs to this run:

- the same Baysor version;
- the same parameters that affect the results: the CLI options and config
  values of the parameter dump, except `threads`, the output options, the
  path of the prior, the `[chunks]` and `[components]` keys (a checkpoint
  belongs to the segmentation of the whole dataset or of one tissue piece,
  which the chunk options do not reach; the molecules the component options
  select are part of the input check below) and the output-only keys listed below (all `[plotting]`
  keys, including the stain image options and the
  [NCV colour method](reports.md#ncv-colours) `ncv_method` / `--ncv-method`);
  `--no-expected-counts` /
  `[segmentation] expected_counts` is part of the check, because the
  expected counts are summed during the final vote window, where
  there are no checkpoints, so a checkpoint written without them cannot
  provide them; the coordinate bounds of [`--crop auto`](resources.md#choosing-a-crop-automatically-crop-auto)
  are part of the check, and a resumed `--crop auto` run chooses the same
  window from the same input, so its bounds match the checkpoint's;
- the same input after loading and filtering: number of molecules and genes
  and a fingerprint of the positions, genes and prior labels.

If anything differs, the run stops with an error that names the difference,
for example `segmentation.scale = 3.91 in the checkpoint, 4 now`. Run with the
original parameters, or without `--resume` to start from the beginning.

### Output-only changes

Some options cannot change the segmentation: they only shape what is written
after it. A change in them does not refuse the resume. The run logs the
difference, keeps the restored segmentation and writes the outputs again:
NCV colours, the molecule table, cell statistics, polygons, the count matrix
and the HTML report (`report.html`). From a checkpoint after the segmentation this is a few
seconds even on a big slide. From a mid-iteration checkpoint, the remaining
iterations also run, as usual.

The output-only keys, all of them in the parameter dump:

| Keys | What they change |
| --- | --- |
| `[plotting] polygon_style` | the cell polygons in `segmentation_polygons_*.json` and their outlines in the reports |
| `[plotting] max_z_slices` | the per-layer polygon stack of 3D runs |
| `[plotting] ncv_method` (`--ncv-method`), `gene_composition_neigborhood` | the `ncv_color` column and the report colours; the molecule clustering that also reads the neighbourhood size is stored in every checkpoint |
| `[plotting] image_pixel_size`, `image_origin_x`, `image_origin_y` | the stain images of the reports |

Output options that are not part of the parameter dump never block a resume:
`--plot` / `-p`, `--skip-ncv-color` (`--ncv-method no`), `--polygon-format`, `--count-matrix-format`,
`--output` / `-o`, `--output-style`, `--checkpoint-interval`, `--checkpoint-dir`,
`--keep-checkpoints` and `--no-checkpoints`. So a report that failed (exit
code 3) or a style that turned out to be the wrong one is redone from the
post-segmentation checkpoint, for example

```bash
baysor run -c smooth.toml --resume -o out molecules.parquet   # was: compact.toml
```

`--no-expected-counts` / `[segmentation] expected_counts` is **not** in that
list: the expected counts are summed during the final vote window, where there
are no checkpoints, so a checkpoint written without them cannot provide them.
The thread count may change too: runs give the same results for any number
of threads.

`--resume` without a checkpoint starts from the beginning, so job scripts
can always pass it. Without `--resume`, an existing checkpoint is reported
and then replaced by the new run.

A resumed run appends to the log of the interrupted one.

The NCV colours and the HTML report are computed after the segmentation from
the restored state, so `--ncv-method`, `-p` and the stain images may be added,
changed or dropped when resuming:
a resumed `run -p --image …` writes the single `report.html` again, also when the
segmentation was already complete (for example after a report failure,
exit code 3). The same holds for every [output-only key](#output-only-changes),
including `[plotting] polygon_style`.

## Interrupting a run

On SIGINT (Ctrl-C) or SIGTERM during the segmentation iterations, Baysor
finishes the current iteration, saves a checkpoint and exits with code 130
(SIGINT) or 143 (SIGTERM). An iteration takes a few seconds on a slide with
10 million molecules at 8 threads. In other steps, or on a second signal,
Baysor exits at once and the resume starts from the latest checkpoint.
SIGKILL, including the Linux out-of-memory killer, cannot be handled; the
latest checkpoint is still there.

SLURM sends SIGTERM when a job reaches its time limit and SIGKILL 30 seconds
later (`KillWait`), which is usually enough to finish the iteration. For very
large slides, ask SLURM for an earlier signal with the `--signal` option of
`sbatch`. A job that can be requeued and continues where it stopped:

```bash
#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --requeue
baysor run -c config.toml -o out molecules.parquet --resume
```

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--resume` | off | Continue from the checkpoint; start from the beginning if there is none. |
| `--checkpoint-interval` | `30m` | Time between checkpoints during the iterations: `90s`, `30m`, `1h`, `1h30m`; a bare number means minutes. `0` keeps only the checkpoints after clustering and after the segmentation. |
| `--checkpoint-dir` | `<output>/checkpoint` | Checkpoint directory. |
| `--keep-checkpoints` | off | Keep the checkpoint after a successful run. |
| `--no-checkpoints` | off | Write no checkpoints. |

Workflow managers such as Snakemake and Nextflow delete or replace the output
directory of a failed job. Put checkpoints outside it with
`--checkpoint-dir`, for example on a per-sample scratch directory.

## Exit codes and partial results

| Code | Meaning |
| ---: | --- |
| `0` | Success. `run --dry-run` also exits with `0` after printing the estimate. |
| `1` | Error. The log names the step and the file or the cause, including out of memory. If a checkpoint exists, the log gives the command to resume. Errors of the input are also printed on stderr (`Error: …`) and leave no checkpoint (a run with 0 cells removes it unless `--keep-checkpoints` is given): too many invalid input rows (the message suggests `--ignore-input-errors`), a prior that covers almost no molecules, and a segmentation that ends with 0 cells; see [input validation](inputs.md#validation-and-error-handling). Invalid option values are parse errors and exit with `105`, before the output directory is created (`--cluster-method`, `--output-style`, `--memory-limit`, `--checkpoint-interval`, `--crop`; the other enum-like values are checked by the parser too). |
| `3` | Completed with errors: the molecule table, cell statistics and count matrix (with the expected counts) are written, but NCV colors, polygons or an HTML report failed. The progress is kept, so `--resume` (for example with `--ncv-method no`) redoes only the steps after the segmentation; a chunked run also recomputes the fits, as [Multi-piece and chunked runs](#multi-piece-and-chunked-runs) says. |
| `130`, `143` | Interrupted by SIGINT or SIGTERM. During the segmentation iterations a checkpoint is saved first; the log and the console give the command to resume. |
| `100`–`115` | The command line could not be parsed (codes of the CLI11 parser, for example `105` for an option value it rejects, `106` for a missing required argument, `109` for an unknown option). Nothing is written. |

Output files are written under a temporary name (`<file>.tmp`) and renamed
when complete, so a file with its final name is never partial. Every write is
checked: a full disk or exceeded quota stops the run with an error that names
the file. The count matrix is the last of the core outputs, so its presence
means that the molecule table and cell statistics are complete (Sopa relies on
this). The output directory, the log and the parameter dump are created
before the data are loaded, so even early errors are logged; `--dry-run`
creates none of them.
