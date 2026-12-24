# Platforms: Xenium, Atera, CosMx, MERSCOPE

Point Baysor at the output of an imaging platform with one flag:

```bash
baysor run --xenium   xenium_outs/              -o out
baysor run --atera    atera_outs/               -o out
baysor run --cosmx    cosmx_flat_files/         -o out
baysor run --merscope merscope_output/region_0/ -o out
```

The flag replaces the coordinates argument. It finds the transcript table,
detects the software version from the manifest and the table columns, and
sets the columns, units, control-probe filters, quality filter and the
vendor's cell segmentation as the [prior](priors.md). The same flags work for
`baysor preview` and `baysor segfree`. The path can be the bundle directory
or its transcript file.

The run log starts with one line about what was detected and one line with
the explicit arguments that give the same result:

```text
Detected Xenium Onboard Analysis 2.0.0 bundle (xenium-2.0.0.10); using transcripts.parquet; columns x=x_location y=y_location z=z_location gene=feature_name; filters: qv >= 20, exclude NegControl*,BLANK_*,antisense_*,UnassignedCodeword*,DeprecatedCodeword*,Intergenic_Region*; prior :cell_id (unassigned 'UNASSIGNED', confidence 0.5)
Equivalent explicit arguments: xenium_outs/transcripts.parquet :cell_id -x x_location -y y_location -z z_location -g feature_name --qv-column qv --min-qv 20 --exclude-genes 'NegControl*,BLANK_*,antisense_*,UnassignedCodeword*,DeprecatedCodeword*,Intergenic_Region*' --min-molecules-per-gene 10 --prior-segmentation-confidence 0.5 --unassigned-prior-label=UNASSIGNED (explicit flags and -c override the preset)
```

## What each preset sets

| Setting | `--xenium` | `--cosmx` | `--merscope` |
| --- | --- | --- | --- |
| Transcript file | `transcripts.parquet`, else `transcripts.csv.gz` / `.csv`; an `outs/` folder is entered | the only `*tx_file*.csv[.gz]` of the directory | the only `*detected_transcripts*.csv[.gz]`; an experiment folder with one `region_*` is entered |
| x, y | `x_location`, `y_location` (µm) | `x_global_px`, `y_global_px` × pixel size; or `x_global_mm`, `y_global_mm` × 1000; or `x`, `y` (µm) | `global_x`, `global_y` (µm) |
| z | `z_location` (µm) | `z` × **0.8 µm** per slice | `global_z` × **1.5 µm** per plane |
| Gene | `feature_name` | `target` | `gene` |
| Quality filter | `qv >= 20` | — | — |
| Excluded genes | `NegControl*`, `BLANK_*`, `antisense_*`, `UnassignedCodeword*`, `DeprecatedCodeword*`, `Intergenic_Region*` | `NegPrb*`, `Negative*`, `SystemControl*`, `FalseCode*` | `Blank-*` |
| Prior | `:cell_id`; unassigned `-1` (1.x) or `UNASSIGNED` (2.0+) | `:cell_ID` made unique per `fov`; unassigned `0` | `:cell_id`; unassigned `-1` |
| Stain image (reports) | DAPI focus image, 0.2125 µm/px, if this build can decode it | — | not attached; the log prints the flags |

All four presets also set `--min-molecules-per-gene 10` and
`--prior-segmentation-confidence 0.5`, the values of the former
`xenium.toml` preset. They leave `-m` at `auto`: the run estimates it from the
vendor cells and the scale (a fixed `-m 50` is far from the right value on
whole-transcriptome panels and on sparse ones). Without `--scale`, the scale
is estimated from the vendor cells as before (from the cells of at least 50
molecules); `-m auto` does not change it. An explicit `-m` still overrides
it; see [Cell segmentation](run.md#choose-m-and-scale). `preview` and
`segfree` with a platform flag estimate the scale and `-m` the same way.

Without a cell assignment in the table (MERSCOPE exports without `cell_id`,
CosMx tables without `cell_ID`) there is no prior: give `-s` / `--scale` or a
prior argument.

## Supported versions

| Platform | Version | How it is detected | Differences |
| --- | --- | --- | --- |
| Xenium | Onboard Analysis 1.x | `analysis_sw_version` in `experiment.xenium`; integer `cell_id` | unassigned `-1`; `BLANK_*`, `NegControl*`, `antisense_*` controls |
| Xenium | Onboard Analysis 2.x and 3.x | string `cell_id` | unassigned `UNASSIGNED`; adds `UnassignedCodeword*`, `DeprecatedCodeword*` (5K panels), `Intergenic_Region*` controls; DAPI focus image in `morphology_focus/` |
| Xenium | Xenium Ranger bundles | the `xenium_ranger` block of `experiment.xenium` | as the Onboard Analysis version of the table |
| Xenium | table without `experiment.xenium` | `cell_id` type | as above |
| CosMx | AtoMx flat-file export | `cell` column in the `tx_file` | pixel size from `fov_positions_file` (`x_global_px` and `x_global_mm` of every FOV; 0.12028 µm); without that file 0.12028 µm |
| CosMx | flat files before AtoMx (e.g. the NSCLC release) | no `cell` column | 0.18 µm per pixel |
| CosMx | micron tables (e.g. stitched FOV tables) | `x`, `y` columns | no conversion |
| MERSCOPE | `detected_transcripts.csv` with `cell_id` | `cell_id` column | vendor cells as the prior |
| MERSCOPE | `detected_transcripts.csv` without `cell_id` | no `cell_id` column | no prior |

Tested on Xenium Onboard Analysis 1.0.1, 1.0.2, 2.0.0, Xenium Ranger 3.1
(onboard analysis 3.0.0), the CosMx NSCLC (pre-AtoMx) and whole-transcriptome
colon (AtoMx) releases, and MERSCOPE-format transcripts with `cell_id`.

## Override any setting

The preset is the lowest layer: a [config file](configuration.md) given with
`-c` and explicit flags override it.

```bash
# Keep low-quality Xenium transcripts and use a smaller -m
baysor run --xenium xenium_outs/ --min-qv -1 -m 30 -o out

# A nucleus-boundary prior instead of the vendor cells
baysor run --xenium xenium_outs/ xenium_outs/nucleus_boundaries.parquet -o out

# No prior
baysor run --cosmx cosmx_flat_files/ none -s 6 -o out

# Another CosMx pixel size or z spacing: config keys, no CLI flags
baysor run --cosmx cosmx_flat_files/ -c cosmx_units.toml -o out

# z was already converted to micrometres (including integer-only crops)
baysor run --merscope merscope_output/region_0/ -c z_um.toml -o out
```

```toml
# cosmx_units.toml
[molecules]
coordinate_scale = 0.1681
z_coordinate_scale = 0.8
```

```toml
# z_um.toml
[molecules]
z_coordinate_scale = 1
```

With a platform flag the only positional argument is the prior: a
[prior](priors.md) file or `:column`, or `none` for no prior. It replaces the
vendor prior together with its unassigned label and FOV column unless
`--unassigned-prior-label` / `--prior-fov-column` are given. A coordinates
argument is an error, and so is more than one platform flag.

Coordinate bounds (`--x-min`, ...) and the scale are in micrometres, also
for CosMx pixel tables. Prior files given next to `--cosmx` must be in
micrometres too.

## z coordinates in micrometres

CosMx slice indices are multiplied by **0.8 µm**, and MERSCOPE plane
indices by **1.5 µm**. The zero remains the table's zero (relative to the
first plane); no absolute stage-height offset is added. Xenium z is already
in micrometres and is unchanged. These conversions affect 3D distances,
segmentation and output z coordinates **only with the platform presets**.
No per-platform changes to `-m` (estimated) or prior confidence are made.

Sources:

- NanoString's He et al. [SMI methods](https://www.biorxiv.org/content/10.1101/2021.11.03.467020v2.full),
  “RNA Readout on SMI”: “eight Z-stack images (0.8 μm step size)”. The
  [export README](https://nanostring.com/wp-content/uploads/2023/09/SMI-ReadMe-BETA_humanBrainRelease.html)
  describes `z` as the Z-slice image number, not a physical coordinate.
- Vizgen's [detected-transcripts specification](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/detected_transcripts_format.html)
  defines `global_z` as a stack index. Its
  [local-dataset vignette](https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_of_a_local_dataset.html)
  maps seven indices 0–6 to positions 1.5, 3, …, 10.5 µm: 1.5 µm spacing.

A unit-bearing `z_um` column (or `global_z_um` for MERSCOPE) is preferred
to the index column and is not scaled. Otherwise, a fractional z value in
the **first decoded batch** is treated as evidence that z was already
converted to micrometres. Integer-only micron tables cannot be distinguished
from plane indices from values alone: set `[molecules] z_coordinate_scale = 1`
in a config file for those. Do not infer z units from x/y units or a floating-point storage
type: vendor indices can be stored as floats. The detection and assumption
are printed in the log.

`[molecules] z_coordinate_scale` overrides the multiplier; use your
acquisition's spacing for a nonstandard protocol. It applies before
`--z-min` / `--z-max`, the dry-run scan and auto-crop. `--force-2d` ignores z
entirely. `[molecules] coordinate_scale` continues to affect x/y only.

## Whole-slide transcript tables

CSV, CSV.gz and CSV.zst are loaded in bounded batches with only the needed
columns decoded. Coordinate/QV/control filters run during reading, so a
small crop of a multi-billion-row slide does not materialise the whole
slide. The minimum-gene-count filter is finalised over the crop, and the
prior-label sizes and the 2D/3D decision are taken over the kept molecules, the
same rule as for Parquet and Atera. Input validation still checks the entire
table, including rows outside the crop.

```bash
baysor run --cosmx S0_tx_file.csv.gz --crop auto:100000 -t 4 -o crop
# Known bounds avoid the preliminary auto-crop scan (bounds are in µm).
baysor run --cosmx S0_tx_file.csv.gz \
  --x-min 9150 --x-max 9250 --y-min 13700 --y-max 13800 -t 4 -o crop
```

Reading a compressed CSV still requires decompressing the entire file;
`--crop auto` adds two separate preliminary scans (the bounding box and the gene
frequencies, then the per-bin histogram of the window search). Parquet projects
needed columns and streams row groups in two passes (gene counting, then
loading).
Memory scales with retained molecules plus bounded batches and gene/prior
label dictionaries, not the size of a cropped-away slide. Loading the
**entire** slide without a crop still requires memory for all kept molecules
and the segmentation itself.

## Stain images

For `run -p` and `preview`, `--xenium` shows the DAPI focus image
(`morphology_focus.ome.tif` in 1.x, `morphology_focus/morphology_focus_0000.ome.tif`
from 2.0) in the [HTML reports](reports.md#stain-images), registered with the
`pixel_size` of `experiment.xenium` and origin `0,0`. Onboard Analysis 2.0+
compresses these images with JPEG 2000. Baysor reads their raw TIFF tiles
and decodes them directly with OpenJPEG, independently of libtiff's codec
configuration. All supported builds include this dependency; there is no
manual conversion step. Only tiles intersecting report windows are decoded.
`--image` replaces the bundle image.

The MERSCOPE DAPI mosaics are whole-slide images of several GB, so
`--merscope` does not attach them. With reports, the log prints the
`--image`, `--image-pixel-size` and `--image-origin` flags computed from
`images/micron_to_mosaic_pixel_transform.csv`. CosMx exports have per-FOV
images only; none is attached.

## Atera native bundles

`--atera` reads the transcript ZIP directly, without conversion:

```bash
baysor run --atera atera_outs/ -o out
baysor preview --atera atera_outs/experiment.spatial -o preview.html
baysor segfree --atera atera_outs/transcripts.zarr.zip -o ncv.loom
```

The directory, its `experiment.spatial` manifest, or its transcript ZIP are
accepted; a manifest transcript path is honoured. Pass a standalone `.zip`
with `--atera` as well: a positional `.zip` is refused with a hint to that
flag. Supported stores are Atera
1.0 transcripts (major version 6): zarr v2 in a STORED ZIP or ZIP64 archive,
decoded with c-blosc2. Coordinates are already micrometres, so the manifest
pixel size and z-step size are not applied. `--force-2d`, coordinate bounds,
`--crop auto`, `--dry-run`, gene maps and explicit coordinate scaling work as
for tables; native fields cannot be remapped to CSV column names.

The preset sets `--min-molecules-per-gene 10` and a `:cell_id` prior
with confidence 0.5; `-m` is estimated (`-m auto`). Both packed 32-bit cell words are kept before distinct
labels are encoded; the all-ones pair is unassigned, zero is a valid cell. A
positional `none` disables the prior. Masks, polygons and morphology images are
not read.

Controls are excluded by the `is_gene` column of `gene_category`, not by name;
the log lists them and `--exclude-genes` adds filters. There is **no default
quality cutoff** (`--min-qv` filters native scores explicitly). Config and CLI
flags override the preset, and the equivalent-arguments log states that native
input has no CSV-column equivalent.

### Transcript identity and 10x import

IDs follow 10x's `spatialdata-io` converter, pinned at
[`9d24f381752a0f9315e3f8efcf96968f73721365`](https://github.com/10XGenomics/spatialdata-io/blob/9d24f381752a0f9315e3f8efcf96968f73721365/src/spatialdata_io/converters/atera_to_parquet.py):

- Tiles follow the stored grid-key list, **not** sorted group names; rows keep
  their stored order within each tile, including rows of controls.
- Stored IDs are used only if **every tile**, including empty tiles, has an ID
  array; otherwise all rows are numbered consecutively from zero across the
  store. Stored and generated IDs never mix.
- IDs precede every filter and are **never renumbered** by cropping, quality or
  control filters, or gene-count filtering.

The legacy `segmentation.csv` keeps these exact `transcript_id` values and uses
Baysor's existing [Xenium Ranger import format](xenium.md). As for Xenium, the
ID is the join key, so the legacy six-significant-digit coordinates suffice.
The 10x Spatial Reanalysis Pipeline import is untested with that unreleased
software. Upstream, numcodecs' Delta decoder rounds some uint64 IDs at or above
2^63 (reproduced on NumPy 1.26 and 2.x); Baysor decodes them exactly, so compare
such IDs with an integer-aware converter.

### Supported encodings and limits

The ZIP index is retained and entries are read with 64-bit seeks, so memory is
bounded by metadata and one decoded chunk per array. C/F order, row chunking
with padded edges, float16 scores, uncompressed chunks and c-blosc2
(zstd/lz4/lz4hc/zlib/blosclz, none/shuffle/bitshuffle) are supported. Integer
IDs may carry numcodecs' `Delta(dtype="<u8", astype="<i8")`. Column chunking,
non-zero fill values, other filters, unsupported versions/units/dtypes/orders
and ZIP compression fail with an Atera-specific error; a missing chunk reads its
fill value, which must be zero, and decoded chunks are capped at 256 MiB. Scans
visit every row but loading allocates only retained molecules, so the real
limit is the memory those molecules need ([resources](resources.md)), not a
32-bit row count; a whole-transcriptome slide is usually taken with
`--crop auto` to fit it. Validation covers the 10x tiny bundle and synthetic
stores, not yet a real whole-transcriptome bundle.

## Other platforms

Visium HD has no single molecules, only binned counts, so Baysor does not
segment it. For other imaging platforms (ISS, osmFISH, STARmap, ...), map the
columns with `-x`, `-y`, `-z`, `-g` or a [config file](configuration.md#protocol-presets).
