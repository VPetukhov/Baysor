# Platform fixtures

Small excerpts of real vendor outputs for `tests/test_platforms.cpp`. Each
keeps the vendor's schema (column names, order, types and file format); only
rows are dropped.

| Directory | Source | Rows |
| --- | --- | --- |
| `xenium_1.0.2/` | 10x Xenium V1 FF Mouse Brain Coronal Subset (Xenium Onboard Analysis 1.0.2): `experiment.xenium` and `transcripts.parquet` | 400 molecules of a 40 µm window + 6 control features |
| `xenium_1.0.2_csv/` | the same rows as `transcripts.csv.gz` (the 1.x CSV export), without a manifest | 406 |
| `xenium_2.0.0/` | 10x Xenium V1 human Lung Cancer FFPE (Xenium Onboard Analysis 2.0.0) | 400 + 6 controls |
| `xenium_ranger_3.1.0/` | 10x Xenium Prime Ovarian Cancer FFPE, Xenium Ranger 3.1 relabel run (onboard analysis 3.0.0), with `codeword_category` and `is_gene` | 400 + 10 controls |
| `cosmx_legacy/` | NanoString CosMx NSCLC Lung5_Rep1 flat files (before AtoMx): `tx_file` and `fov_positions_file` | cells 1-5 and unassigned rows of FOVs 1 and 2, 8 negative probes |
| `cosmx_atomx/` | NanoString CosMx human colon WTx (AtoMx export, S0) | as above, with Negative / SystemControl probes |
| `cosmx_micron/` | the AtoMx rows converted to a micron table (`x`, `y` = pixels × 0.12028) like stitched FOV tables | 248 |
| `merscope/region_0/` | Allen Institute SEA-AD MERSCOPE `cellpose-detected_transcripts.csv` (middle temporal gyrus, H20.33.015), header with the vendor's unnamed first column | 300 + 6 `Blank-*`; `images/` has a made-up `micron_to_mosaic_pixel_transform.csv` and empty mosaic placeholders |
| `merscope_no_cell_id/` | the same rows without `cell_id` (older MERSCOPE exports) | 306 |

All come from public data releases: 10x Genomics example datasets, the
NanoString (Bruker Spatial Biology) CosMx public data, and the Allen Institute
SEA-AD spatial transcriptomics bucket (`s3://sea-ad-spatial-transcriptomics`).
