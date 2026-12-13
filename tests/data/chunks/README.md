# Chunk-plan fixtures

`tests/test_chunks.cpp` plans the grids of the chunk-geometry study
(`notes/limited-memory/chunks/REPORT.md`) with the seam planner and checks the
budget, the partition of every piece and the halo on them:

| file | slide |
| --- | --- |
| `m2n_xenium_prime_ovarian_T4M.bin` | `xenium_prime_ovarian` |
| `m2n_xenium_prime_ovarian_T16M.bin` | `xenium_prime_ovarian` |
| `m2n_xenium_breast_rep1_T4M.bin` | `xenium_breast_rep1` |
| `m2n_atera_kidney_T16M.bin` | `atera_kidney` |
| `grid_atera_breast.bin` | `atera_breast` |
| `grid_xenium_breast_rep2.bin` | `xenium_breast_rep2` |
| `grid_xenium_lung_cancer.bin` | `xenium_lung_cancer` |

The `m2n_*` files also hold the labels of the Python prototype's M2-noinf
seam plan at the budget T of their name; no test reads them since the
prototype's cut mode (no target) was removed. The `grid_*` files hold only the
grids (their labels are unused). Format, little-endian:

```
char magic[8] = "CHUNKFIX"
uint32 version = 1
double bin_um = 16
int64  origin_x, origin_y        # floor(x / 16) of the first grid bin
int64  nx, ny
int64  T                         # the molecule budget
int32  mass[nx * ny]             # all molecules per 16 µm bin, row-major (y, x)
int32  signal[nx * ny]           # molecules in kept (masked) cells per bin
int16  labels[nx * ny]           # prototype chunk label; -1 = empty bin
```

The grids come from
`notes/limited-memory/components/confidence/work2/<slide>_grid.npz` through
`notes/limited-memory/chunks/scripts/common_chunks.py::build_inputs` (the
16 µm all-molecule and masked-signal counts), written on 2026-11-27 by
`notes/limited-memory/chunks/scripts/make_parity_fixtures.py`.
