# Dataset preview

Check the data before choosing parameters for a full segmentation:

```bash
baysor preview -s 8 -o preview.html molecules.csv
```

Open `preview.html` in a browser. It uses the same [tabbed report](reports.md)
as `run -p`, showing only tabs with content: **Segmentation Statistics**
(noise-model/confidence distributions and artifact profiles) and **Dataset
Report** (pan/zoom NCV overview with tissue insets, gene frequencies, maps and
gene structure). There is no QC maps tab without a segmentation. The shared
Summary is folded; all other sections start open and can be folded.
`-m` is estimated as `run` estimates it (`-m auto`, the default; see
[Choose `-m` and scale](run.md#choose-m-and-scale)). With a prior (the vendor
cells of a platform flag, or a `[prior]` in the config) and no `-s`, the scale
comes from the prior as in `run`, which reads the input twice more for it
(the tissue sections and the prior labels). Without a prior, `-s` / `--scale`
(the cell radius) is needed for the estimate. With an explicit `-m`, e.g.
`-m 30`, no scale is needed. The file is self-contained and works offline.

Add stain images to see the molecules over DAPI or membrane stains
(see [Stain images](reports.md#stain-images)):

```bash
baysor preview -s 8 -o preview.html molecules.csv \
  --image dapi=dapi.tif --image-pixel-size 0.108 --image-origin 0,0
```

For a large dataset, preview a representative crop instead of the whole slide:

```bash
baysor preview -s 8 --crop auto molecules.csv -o preview.html  # ~150,000 molecules
baysor preview -s 8 --crop auto:40000 molecules.csv -o preview.html
```

`--crop auto[:N]` previews the automatically selected window; it does not run
segmentation. For the selection method, reproducing the bounds and the limits
of a crop, see [Choosing a crop automatically](resources.md#choosing-a-crop-automatically-crop-auto).
Explicit bounds work too, in input coordinate units:

```bash
baysor preview -s 8 --x-min 0 --x-max 2000 --y-min 0 --y-max 2000 \
  -o preview.html molecules.csv
```

The report size is bounded by fixed pixel budgets (about 25–30 MB at most), so
whole slides work too; their overview is just coarser.

CSV, Parquet and Xenium manifests are accepted; see [Input data](inputs.md).
Use `-c config.toml` for column mappings and filters, or `-x`, `-y`, `-z`,
`-g` for column names. The [Xenium preset](configuration.md#protocol-presets)
already maps Xenium columns.

`-o` names an HTML file (default `preview.html`), not a directory.
`--image`, `--image-pixel-size` and `--image-origin` add stain images.
`--threads` controls worker threads as for [run](run.md#threading).
See the [CLI reference](cli.md) or `baysor preview --help` for all options.
