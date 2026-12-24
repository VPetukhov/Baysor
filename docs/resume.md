# Resume and scratch

A long `baysor run` that fails, runs out of memory, hits a scheduler time
limit or is stopped with Ctrl-C keeps its finished work in the [chunk
scratch](output_files.md#chunk-scratch-files), and `--resume` continues from
it:

```bash
baysor run -c config.toml -o out molecules.parquet            # interrupted
baysor run -c config.toml -o out molecules.parquet --resume   # continues
```

When a run stops, its last log message gives the scratch directory and the
exact command to resume. A resumed run gives the same output files as a run
that was never interrupted, byte for byte.

## What `--resume` reuses

**The resume unit is a chunk.** A run is a sequence of steps, each saved in
the scratch before the next one starts:

| Step | What is kept | On `--resume` |
| --- | --- | --- |
| Store | the core and halo rows of every chunk (`chunks.json`, `chunk-<id>.mol`, `chunks.fingerprint`) | kept when the input file, the options and the chunk plan are the same and every chunk file is complete; otherwise written again |
| Fits | `fits.json`, each section's parameters, centres and NCV model | recomputed (deterministic and identical) |
| Chunks | each finished chunk's `chunk-<id>.seg` | kept when it belongs to this store and was written with the same parameters and options; the remaining chunks are segmented |
| Stitch | each section's `stitch.json` and label files | kept when its fingerprint and files match the chunk results; otherwise stitched again |
| Finalisation | each chunk's `final/final-<id>.*` fragments and marker | kept when its fingerprint and marker match; the remaining chunks are finalised |
| Outputs and report | the output files are written directly from the kept fragments | written again from the kept chunk fragments |

The store, fits, chunks, stitch and finalisation are the resume points. A
chunk whose result was written by another run (another store, parameters or
options) is reported as a mismatch instead of being reused, and a truncated
file is segmented again. The shared fits are recomputed because they are
deterministic and the kept chunk results were made with the same inputs.

## No resume point inside a chunk's segmentation loop

**There is no resume point inside a chunk's segmentation loop.** The unit
that is saved is the finished chunk, not an iteration of its loop. With the
default `--memory-limit 6G`, a tissue section of up to about 16 million
molecules is **one chunk**; its segmentation loop can run for hours, and if
the run stops during that loop, `--resume` starts that chunk from the
beginning.

To get closer resume points, make the chunks smaller:

- lower `--memory-limit` (for example `--memory-limit 2G`), or
- set a smaller chunk size with `[chunks] molecules = N` in the config (a
  config key only; there is no CLI flag).

The section is then cut into more chunks, and every finished chunk is kept, so a
stopped run loses at most the chunk it was segmenting. The cost is more seams:
each chunk segments its core plus a halo, cells across a seam are stitched
from neighbouring chunks, and the cells along the seams are the remaining
difference from a one-chunk run (see [Approximation at the
seams](resources.md#chunks)). A `--memory-limit` above the section's peak (or
`[chunks] molecules` above its molecule count) makes every section one chunk, so
a section then has no resume point inside its segmentation at all.

## Where the scratch lives and how large it is

The scratch directory is `--chunk-scratch DIR`, or `<output>/chunks` by
default; every run uses it, also a one-chunk run. Its files are the store
(`chunks.json`, `chunks.fingerprint`, `chunk-<id>.mol`), the fits
(`fits.json`, `chunk-<id>.nbr`, `.nzg`, `.mrf`, `.mrfg`, `.conf`, `.labels`,
`centres-<section>.bin`, `global-params-<section>.*`), the chunk results
(`chunk-<id>.seg`, `.ncvavg`, `.conv`, `.report`, `.ncs`), the stitch
(`stitch.json`, `chunk-<id>.fin`, `.map`) and the finalisation fragments
(`final/final-<id>.*`), plus `run_params.toml` and `run_input.fingerprint`.

- **Removed at the end of a successful run** unless `--keep-scratch` is
  given. A run with a failed optional stage (exit code 3), a failed section, an
  interruption or an error keeps its scratch.
- **Size.** Measured scratch at its largest: **38.2 MB** for a 129,786-molecule
  run with `--plot` (about 295 B per molecule), **41.5 MB** for a
  129,779-molecule 3D run with `--plot`, **589 MB** for the 1,990,535-molecule
  run with `--plot` (296 B per molecule) and **443 MB** without `--plot`
  (222 B per molecule). That is roughly 220-300 B per molecule (a little more
  in 3D), or about 0.3-0.4 kB per stored row when a cut section has halos.
- **Free space.** Before writing the store, the run estimates the whole
  run's scratch (the store, fits, `.seg` files and finalisation fragments) and
  checks the free space on the scratch directory's filesystem, subtracting
  files already there for a resume. If the space is insufficient the run
  stops with an error naming the directory, the free space, the estimate and
  `--chunk-scratch, --keep-scratch`. `--dry-run` prints the same estimate as
  `Chunk scratch: about ...`.

## Resume

Rerun the same command with `--resume`. Baysor checks that the scratch belongs
to this run:

- the same input file: its path, size and modification time (and those of an
  image or boundary prior file), together with the gene and prior tables of
  the store;
- the same content of the [`--gene-map`](inputs.md#experimental-gene-maps)
  file, if one is used (the gene filter flags are parameters, below);
- the same parameters that affect the results: the CLI options and config
  values of `run_params.toml`, except `threads`, the path of the prior, the
  `[chunks]` and `[sections]` keys and the output-only keys listed below
  (all `[plotting]` keys, including the stain image options and the
  [NCV colour method](reports.md#ncv-colours) `ncv_method` / `--ncv-method`);
  `--no-expected-counts` / `expected_counts` is part of the check because the
  expected counts are stored in the chunk result; the coordinate bounds of
  [`--crop auto`](resources.md#choosing-a-crop-automatically-crop-auto) are
  part of the check, and a resumed `--crop auto` run chooses the same window
  from the same input, so its bounds match.

If anything differs, the run stops with an error that names the difference,
for example `segmentation.scale = 3.91 in the chunk scratch, 4 now` or `the
input data differ`. Run with the original parameters and input, or without
`--resume` to start from the beginning.

A run with no earlier scratch to resume from warns plainly
`--resume: no earlier run found in '<dir>', starting from the beginning.` and
runs fresh. `--resume` without a scratch therefore always works, so job
scripts can always pass it.

The scratch files carry a format version: a file written by an incompatible
build is refused with `was written by another build; run without --resume`.
Run without `--resume` to start again from the beginning.

### Output-only changes

Some options cannot change the segmentation: they only shape what is written
after it. A change in them does not refuse the resume. The run logs the
difference, keeps the chunk results and writes the outputs again: the
molecule table, cell statistics, polygons, the count matrix and the HTML
report (`report.html`). The scratch is kept for this; a completed run removes
it unless `--keep-scratch`, so the resume needs an interrupted run or
`--keep-scratch`.

The output-only keys, all of them in the parameter dump:

| Keys | What they change |
| --- | --- |
| `[plotting] polygon_style` | the cell polygons in `segmentation_polygons_*.json` and their outlines in the reports |
| `[plotting] max_z_slices` | the per-layer polygon stack of 3D runs |
| `[plotting] ncv_method` (`--ncv-method`), `gene_composition_neigborhood` | the `ncv_color` column and the report colours; a changed `--ncv-method` or neighbourhood size segments the chunks again with the new fits because the NCV model and colours are part of a chunk's result |
| `[plotting] image_pixel_size`, `image_origin_x`, `image_origin_y` | the stain images of the reports |

Output options that are not part of the parameter dump never block a resume:
`--plot` / `-p`, `--skip-ncv-color` (`--ncv-method no`),
`--polygon-format`, `--count-matrix-format`, `--output` / `-o`,
`--output-style`. A report that failed (exit code 3) or a polygon style that
turned out to be the wrong one is redone from the kept chunk results:

```bash
baysor run -c strict.toml --resume -o out molecules.parquet   # was: compact.toml
```

`--no-expected-counts` / `expected_counts` is **not** in that list: the
expected counts are stored with each chunk result, so a scratch written
without them can only be resumed without them and the reverse.

The thread count may change too: runs give the same results for any number of
threads. A resumed run appends to the log of the interrupted one.

## Interrupting a run

On SIGINT (Ctrl-C) or SIGTERM during the segmentation of a chunk, Baysor
stops at the next iteration (or at the next chunk boundary) and exits with
code 130 (SIGINT) or 143 (SIGTERM). The chunk being segmented is not saved, so
`--resume` segments that chunk again from the beginning; every earlier
finished chunk, stitch and finalisation fragment is kept. In the other steps
(the store, the fits, the stitch, the finalisation and the outputs) a signal
stops the run at once; the finished steps stay in the scratch, and `--resume`
continues from them. A second signal, or SIGKILL (including the Linux
out-of-memory killer), exits at once; the scratch remains as it was.

SLURM sends SIGTERM when a job reaches its time limit and SIGKILL 30 seconds
later (`KillWait`). For very large slides, ask SLURM for an earlier signal
with the `--signal` option of `sbatch`. A job that can be requeued and
continues where it stopped:

```bash
#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --requeue
baysor run -c config.toml -o out molecules.parquet --resume
```

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--resume` | off | Continue from the chunk scratch; start from the beginning if there is none (with a warning). |
| `--chunk-scratch` | `<output>/chunks` | Scratch directory of the run. |
| `--keep-scratch` | off | Keep the chunk scratch after a successful run. |

Workflow managers such as Snakemake and Nextflow delete or replace the output
directory of a failed job. Put the scratch outside it with `--chunk-scratch`,
for example on a per-sample scratch directory, and pass the same option with
`--resume`.

## Exit codes and partial results

| Code | Meaning |
| ---: | --- |
| `0` | Success. `run --dry-run` exits with `0` after printing the chunk plan and the predicted peak, and with `1` when no plan fits the options. |
| `1` | Error. The log names the step and the file or the cause, including out of memory. If the scratch was started, the log gives the resume command; errors of the input are printed on stderr (`Error: …`) and to the log. Too many invalid input rows (the message suggests `--ignore-input-errors`) stop before the store and leave no scratch; a prior that covers almost no molecules and a segmentation that ends with 0 cells are raised after the store, keep the scratch, and the log names its directory; see [input validation](inputs.md#validation-and-error-handling). Invalid option values are parse errors and exit with `105`, before the output directory is created (`--cluster-method`, `--output-style`, `--memory-limit`, `--crop`; the other enum-like values are checked by the parser too). |
| `3` | Completed with errors: the molecule table, cell statistics and count matrix (with the expected counts) are written, but NCV colors, polygons or an HTML report failed. The scratch is kept, so `--resume` redoes the failed steps from the kept chunk results; for example a failed report is written again with `--resume`, and the images may be changed for it. |
| `130`, `143` | Interrupted by SIGINT or SIGTERM. The log and the console give the scratch directory and the command to resume. |
| `100`–`115` | The command line could not be parsed (codes of the CLI11 parser, for example `105` for an option value it rejects, `106` for a missing required argument, `109` for an unknown option). Nothing is written. |

Output files are written under a temporary name (`<file>.tmp`) and renamed
when complete, so a file with its final name is never partial. Every write is
checked: a full disk or exceeded quota stops the run with an error that names
the file. The count matrix is the last of the core outputs, so its presence
means that the molecule table and cell statistics are complete (Sopa relies on
this). The output directory, the log and the parameter dump are created
before the data are loaded, so even early errors are logged; `--dry-run`
creates none of them.
