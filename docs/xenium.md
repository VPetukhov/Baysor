# Xenium workflow

Run on the original Xenium output bundle:

```bash
baysor run --xenium data -o out --threads 8
```

`data/` is the directory containing `experiment.xenium` and its transcript
table (or the table itself). `--xenium` detects the Xenium Onboard Analysis /
Xenium Ranger version, maps the Xenium columns, keeps transcripts with
`qv >= 20`, drops control probes and codewords, sets `-m` to `50` and uses the
vendor cells (`cell_id`) as the prior with confidence `0.5`. See
[Platforms](platforms.md) for the full list, the supported versions and how
to override any setting. Add `-p` for the [HTML reports](reports.md); they
show the DAPI focus image when this build can read it.

The preset file used before `--xenium` existed still works. It maps the
columns, drops control probes and sets `-m` and the prior confidence, but it
has no quality filter and one unassigned label for all versions:

```bash
curl -fL -o xenium.toml \
  https://raw.githubusercontent.com/kharchenkolab/Baysor/cpp-0.9.0/configs/xenium.toml
baysor run -c xenium.toml -o out --threads 8 data/experiment.xenium :cell_id
```

With it, add `--min-qv 20` for the quality filter and
`--unassigned-prior-label=-1` for Xenium Onboard Analysis 1.x bundles. See
[Configuration](configuration.md#protocol-presets).

## Alternative priors

To use cell boundaries instead of molecule labels:

```bash
baysor run --xenium data data/cell_boundaries.parquet -o out
```

Use `data/nucleus_boundaries.parquet` instead for a nucleus prior. These are
[vertex tables](priors.md#boundary-tables-csv-parquet), assigned by x/y. For
no prior, pass `none` and provide `-s` / `--scale` in microns. See
[Prior segmentation](priors.md) for confidence and scale estimation.

## Very large / 5K panel runs

For large, high-gene-panel datasets, start with Louvain and about `10` coarse
molecule clusters:

```bash
baysor run --xenium data --cluster-method louvain --n-clusters 10 \
  -o out --threads 8
```

This uses a neighborhood-composition graph instead of the default MRF
clustering prior. Inspect the cluster maps of the dataset report before adjusting the cluster
count; it describes coarse cell types, not the number of segmented cells.

## Xenium Explorer handoff

Use the full dataset and the default `legacy` output style. It writes
`segmentation.csv` with transcript IDs and
`segmentation_polygons_2d.json` with matching cell IDs. Cells are named
`cell-<n>` and unassigned molecules have an empty cell name, the format Xenium
Ranger 4.0.1 imports without conversion. Cells whose boundary estimation fails
get fallback rectangles instead of being omitted.

For Xenium Ranger 4, use the default polygon format (tested with 4.0.1). For 3.1
and earlier, which do not read `FeatureCollection`, add
`--polygon-format GeometryCollectionLegacy` (integer polygon cell IDs; not tested
with this Baysor version).

Then run:

```bash
xeniumranger import-segmentation \
  --id baysor_xenium \
  --xenium-bundle data \
  --transcript-assignment out/segmentation.csv \
  --viz-polygons out/segmentation_polygons_2d.json \
  --units microns
```

Output of cpp-0.9.0 used `cell_<n>` names and `0` for unassigned molecules,
which Xenium Ranger 4 rejects. To import that output without running Baysor
again, convert the two files:

```bash
awk -F, -v OFS=, 'NR==1 {print "transcript_id,cell,is_noise"; next}
  {c=$2; if (c=="0") c=""; else sub(/^cell_/, "cell-", c); print $1, c, $NF}' \
  segmentation.csv > segmentation_xr.csv
sed 's/"cell_\([0-9]\)/"cell-\1/g' segmentation_polygons_2d.json > segmentation_polygons_2d_xr.json
```

Then pass `segmentation_xr.csv` as `--transcript-assignment` and
`segmentation_polygons_2d_xr.json` as `--viz-polygons`.

`data` must point to the original bundle. Do not use cropped Baysor runs for
this import. For Python / R analysis without Ranger, consider
[`--output-style parquet`](outputs.md#parquet-output) instead.

For data downloads and a full example, see
[Xenium pancreas](https://github.com/kharchenkolab/Baysor/tree/cpp-0.9.0/examples/Xenium_pancreas_membrane_377).
