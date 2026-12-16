# Outputs

`baysor run` writes to the directory selected by `-o` (default `segmentation`).
The default output style is `legacy`; select Parquet output with:

```bash
baysor run -m 30 -s 8 --output-style parquet -o out molecules.csv
```

## Files

| Contents | Legacy (default) | Parquet |
| --- | --- | --- |
| Molecule assignments | `segmentation.csv` | `molecules.parquet` |
| Cell statistics | `segmentation_cell_stats.csv` | `cells.parquet` |
| Joined 2D polygons | `segmentation_polygons_2d.json` | `cell_boundaries.parquet` |
| Per-layer polygons (3D only) | `segmentation_polygons_3d.json` | `cell_boundaries_3d.parquet` |
| Gene × cell count matrix | `segmentation_counts.loom` or `segmentation_counts.tsv` | `feature_matrix.h5` |
| [Expected counts](#expected-counts) | Loom layer `expected`, or `segmentation_counts_expected.tsv` | `feature_matrix_expected.h5` |
| Config values and invocation | `segmentation_params.dump.toml` | `run_params.toml` |
| Provenance record | `run_info.json` | `run_info.json` |
| Log | `segmentation_log.log` | `run.log` |
| [Tissue pieces](resources.md#tissue-pieces): map and table | `components.png`, `components.json` | `components.png`, `components.json` |
| Per-component outputs of a plain [split run](resources.md#split-runs) | `components/<id>/` | `components/<id>/` |

While a run is in progress, the directory also holds the run's checkpoint in
`checkpoint/` (removed after a successful run, see
[Checkpoints and resume](checkpoints.md)), and files being written carry a
`.tmp` suffix until they are complete. Of the molecule table, cell statistics
and count matrix, the count matrix is written last.

When the dataset has several disconnected tissue pieces, each is segmented on
its own: molecules and cells get a `component` column, cells are renumbered to
be unique over the dataset, and `cluster` / `ncv_color` are per component. A
plain split run writes each piece's complete outputs to `components/<id>/` and
merges them; a chunked multi-piece run writes the top-level files directly
from the chunk fragments and keeps no `components/<id>/` directories (see
[Split runs](resources.md#split-runs) and
[the formats](output_files.md#split-runs)).

For 3D data, joined polygons pool each cell's molecules across the z-stack.
Polygons of different cells do not overlap with `[plotting] polygon_style =
"smooth"`, `"compact"` or `"strict"`; the default `legacy` style draws Baysor
0.9 per-cell hulls, which can overlap (see
[how the polygons are drawn](output_files.md#how-the-polygons-are-drawn)).
In molecule tables, cell `0` means noise / unassigned; other cells are named
`cell_1`, `cell_2`, etc. Cell statistics include a `qc_flags` column that
names likely fragments (`fragment_*`) and merged or admixed cells
(`merged_prior`, `admixed`) — see [QC flags](output_files.md#qc-flags). See
[Output file formats](output_files.md) for columns and storage layouts.

Add `-p` / `--plot` for one self-contained, offline **`report.html`** in either
style (see [HTML report](reports.md)). Its tabs are **Segmentation Statistics**
(distributions, convergence, artifacts), **Dataset Report** (overview with
stain/outline insets, molecule clusters, genes/maps and NCV manifold), and
**QC maps** (no insets). A merged Summary above the tabs is folded by default;
all other sections are foldable and initially open.

## Expected counts

The count matrix (`/matrix` in the Loom file, `feature_matrix.h5`) counts every
molecule in its final cell: integer counts that match the molecule table.
Baysor also writes an **expected-count matrix** with the same cells and genes.
In it, a molecule near a cell boundary is shared between the cells it could
belong to, in proportion to the model's posterior. The values are fractional.

How it is computed: during the final 50-iteration vote window (or all iterations
for shorter runs), whose assignments also determine `assignment_confidence`,
Baysor sums each
molecule's E-step probabilities over its candidate cells and noise. At the end
these sums are normalised over the final cells and noise. Cell shares below
0.2 are removed and the rest is renormalised, so most molecules stay in one
cell and only genuinely ambiguous ones are split. The noise share is not
counted in any cell. With `prior_segmentation_confidence = 1`, molecules with a
prior label keep their (enforced) prior cell.

In simulations with known truth the expected counts give per-cell expression
profiles closer to the truth than the integer counts (about 4 % lower total
variation distance on average), without raising the measured neighbour
admixture on real Xenium data. The integer matrix is unchanged; use the
expected counts for profile-level analysis (normalisation, clustering,
marker detection) and the integer counts for methods that require integers
(for example DESeq2, or Scanpy highly variable genes with the Seurat v3 flavour).

| Output | Where |
| --- | --- |
| Legacy Loom | layer `/layers/expected` of `segmentation_counts.loom`, same layout as `/matrix` |
| Legacy TSV | `segmentation_counts_expected.tsv`, same layout as `segmentation_counts.tsv` |
| Parquet | `feature_matrix_expected.h5`, 10x layout like `feature_matrix.h5` with float32 `data` |

Turn it off with `--no-expected-counts` or `[segmentation] expected_counts = false`.
It needs 36 bytes of memory per molecule during segmentation.

A run resumed with `--resume` writes the same expected counts as an
uninterrupted run: the checkpoint after the segmentation stores the matrix,
and a run resumed from a checkpoint during the iterations sums the posterior
again (checkpoints are never written inside the window). The option is part of
the [resume check](checkpoints.md#resume): a checkpoint written with
`--no-expected-counts` is resumed only with it, and the reverse.

Scanpy, from the Loom file (`h5py` + AnnData; `sc.read_loom` also works
when `loompy` is installed and puts the layer into `adata.layers`):

```python
import anndata as ad, h5py, numpy as np, scanpy as sc, scipy.sparse as sp
with h5py.File("segmentation_counts.loom") as f:
    counts = sp.csr_matrix(f["matrix"][:].T)                  # cells x genes, integers
    expected = sp.csr_matrix(f["layers/expected"][:].T)       # cells x genes, fractional
    cells = f["col_attrs/Name"].asstr()[:]
    genes = f["row_attrs/Name"].asstr()[:]
adata = ad.AnnData(X=expected, layers={"counts": counts})
adata.obs_names, adata.var_names = cells, genes
sc.pp.normalize_total(adata); sc.pp.log1p(adata)              # analyse expected counts
```

Parquet output (`feature_matrix_expected.h5`), with `h5py`:

```python
import h5py, scipy.sparse as sp
with h5py.File("feature_matrix_expected.h5") as f:
    m = f["matrix"]
    X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]),
                      shape=tuple(m["shape"][:])).T.tocsr()     # cells x genes
```

Seurat (R), from the Loom layer:

```r
library(hdf5r); library(Seurat)
f <- H5File$new("segmentation_counts.loom", mode = "r")
expected <- t(f[["layers/expected"]][, ])       # genes x cells
rownames(expected) <- f[["row_attrs/Name"]][]
colnames(expected) <- f[["col_attrs/Name"]][]
obj <- CreateSeuratObject(counts = as(expected, "dgCMatrix"))
obj <- NormalizeData(obj)                       # LogNormalize works on fractional values
```

## Legacy output

Use legacy output for CSV / GeoJSON / Loom workflows and Xenium Ranger.
`--count-matrix-format tsv` changes the default Loom matrix to TSV.
`--polygon-format` selects `FeatureCollection` (default),
`GeometryCollection`, `GeometryCollectionLegacy` or `none` (no polygon files).

For [Xenium Ranger import](xenium.md#xenium-explorer-handoff), keep transcript
IDs and choose the polygon format for your Ranger version. Molecule
assignments and joined polygons use matching cell IDs; failed boundary
estimates get fallback rectangles.

## Parquet output

Use Parquet / GeoParquet tables and the 10x-style HDF5 matrix for downstream
Python, R or DuckDB analysis. The molecule table keeps the transcript IDs when
the input has them, as the legacy table does; use legacy output for Xenium
Ranger.

`--polygon-format` and `--count-matrix-format` are legacy-only and ignored for
Parquet output.
