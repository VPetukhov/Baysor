# Platforms: Xenium, CosMx, MERSCOPE

Point Baysor at the output of an imaging platform with one flag:

```bash
baysor run --xenium   xenium_outs/              -o out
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
Equivalent explicit arguments: xenium_outs/transcripts.parquet :cell_id -x x_location -y y_location -z z_location -g feature_name --qv-column qv --min-qv 20 --exclude-genes 'NegControl*,BLANK_*,antisense_*,UnassignedCodeword*,DeprecatedCodeword*,Intergenic_Region*' --min-molecules-per-gene 10 -m 50 --prior-segmentation-confidence 0.5 --unassigned-prior-label=UNASSIGNED (explicit flags and -c override the preset)
```

## What each preset sets

| Setting | `--xenium` | `--cosmx` | `--merscope` |
| --- | --- | --- | --- |
| Transcript file | `transcripts.parquet`, else `transcripts.csv.gz` / `.csv`; an `outs/` folder is entered | the only `*tx_file*.csv[.gz]` of the directory | the only `*detected_transcripts*.csv[.gz]`; an experiment folder with one `region_*` is entered |
| x, y | `x_location`, `y_location` (µm) | `x_global_px`, `y_global_px` × pixel size; or `x_global_mm`, `y_global_mm` × 1000; or `x`, `y` (µm) | `global_x`, `global_y` (µm) |
| z | `z_location` (µm) | `z` (z-slice index) | `global_z` (z-plane index) |
| Gene | `feature_name` | `target` | `gene` |
| Quality filter | `qv >= 20` | — | — |
| Excluded genes | `NegControl*`, `BLANK_*`, `antisense_*`, `UnassignedCodeword*`, `DeprecatedCodeword*`, `Intergenic_Region*` | `NegPrb*`, `Negative*`, `SystemControl*`, `FalseCode*` | `Blank-*` |
| Prior | `:cell_id`; unassigned `-1` (1.x) or `UNASSIGNED` (2.0+) | `:cell_ID` made unique per `fov`; unassigned `0` | `:cell_id`; unassigned `-1` |
| Stain image (reports) | DAPI focus image, 0.2125 µm/px, if this build can decode it | — | not attached; the log prints the flags |

All three presets also set `--min-molecules-per-gene 10`, `-m 50` and
`--prior-segmentation-confidence 0.5`, the values of the former
`xenium.toml` preset. Choose `-m` for your data as described in
[Cell segmentation](run.md#choose-m-and-scale).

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

# Another CosMx pixel size
baysor run --cosmx cosmx_flat_files/ --coordinate-scale 0.1681 -o out
```

With a platform flag the only positional argument is the prior: a
[prior](priors.md) file or `:column`, or `none` for no prior. It replaces the
vendor prior together with its unassigned label and FOV column unless
`--unassigned-prior-label` / `--prior-fov-column` are given. A coordinates
argument is an error, and so is more than one platform flag.

Coordinate bounds (`--x-min`, ...) and the scale are in micrometres, also
for CosMx pixel tables. Prior files given next to `--cosmx` must be in
micrometres too.

## Stain images

For `run -p` and `preview`, `--xenium` shows the DAPI focus image
(`morphology_focus.ome.tif` in 1.x, `morphology_focus/morphology_focus_0000.ome.tif`
from 2.0) in the [HTML reports](reports.md#stain-images), registered with the
`pixel_size` of `experiment.xenium` and origin `0,0`. Onboard Analysis 2.0+
compresses these images with JPEG 2000; when this Baysor build cannot decode
it, the log says so and the reports have no image. `--image` replaces the
bundle image.

The MERSCOPE DAPI mosaics are whole-slide images of several GB, so
`--merscope` does not attach them. With reports, the log prints the
`--image`, `--image-pixel-size` and `--image-origin` flags computed from
`images/micron_to_mosaic_pixel_transform.csv`. CosMx exports have per-FOV
images only; none is attached.

## Other platforms

Visium HD has no single molecules, only binned counts, so Baysor does not
segment it. For other imaging platforms (ISS, osmFISH, STARmap, ...), map the
columns with `-x`, `-y`, `-z`, `-g` or a [config file](configuration.md#protocol-presets).
