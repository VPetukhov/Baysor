# Chunk-plan fixtures

`tests/test_chunks.cpp` compares the C++ planners with the Python prototype of
`notes/limited-memory/chunks/REPORT.md` on the grids of the chunk-geometry
study. `s2_*` are the prototype's shape-planned straight cuts (S2, exact
balance off) and `m2n_*` its M2-noinf seam plan (the seam planner with exact
balance off):

| file | slide | T |
| --- | --- | --- |
| `s2_xenium_prime_ovarian_T4M.bin` | `xenium_prime_ovarian` | 4,000,000 |
| `s2_xenium_breast_rep1_T4M.bin` | `xenium_breast_rep1` | 4,000,000 |
| `s2_atera_kidney_T16M.bin` | `atera_kidney` | 16,000,000 |
| `m2n_xenium_prime_ovarian_T4M.bin` | `xenium_prime_ovarian` | 4,000,000 |
| `m2n_xenium_prime_ovarian_T16M.bin` | `xenium_prime_ovarian` | 16,000,000 |
| `m2n_xenium_breast_rep1_T4M.bin` | `xenium_breast_rep1` | 4,000,000 |
| `m2n_atera_kidney_T16M.bin` | `atera_kidney` | 16,000,000 |

`grid_*` hold only the grids (labels unused) of the remaining acceptance
slides; `ChunksPlanner.ExactBalanceOnTheStudySlides` runs the default planner
on every acceptance cell with the budget it needs:

| file | slide |
| --- | --- |
| `grid_atera_breast.bin` | `atera_breast` |
| `grid_xenium_breast_rep2.bin` | `xenium_breast_rep2` |
| `grid_xenium_lung_cancer.bin` | `xenium_lung_cancer` |

Each fixture is the prototype's input and expected output, little-endian:

```
char magic[8] = "CHUNKFIX"
uint32 version = 1
double bin_um = 16
int64  origin_x, origin_y        # floor(x / 16) of the first grid bin
int64  nx, ny
int64  T                         # the molecule budget
int32  mass[nx * ny]             # all molecules per 16 µm bin, row-major (y, x)
int32  signal[nx * ny]           # molecules in kept (masked) cells per bin
int16  labels[nx * ny]           # prototype S2 chunk label; -1 = empty bin
```

The grids come from
`notes/limited-memory/components/confidence/work2/<slide>_grid.npz` through
`notes/limited-memory/chunks/scripts/common_chunks.py::build_inputs` (the
16 µm all-molecule and masked-signal counts); the `s2_*` labels are
`partition.partition(counts, sig, T, method="S2").labels` and the `m2n_*`
labels are `partition.partition(counts, sig, T, method="M2", extra_chunk=0)`.
The fixtures were generated on 2026-11-27 with the bench Python of the
workspace (`Baysor/.deps/bench/bin/python`, numpy 2.4.6, scipy 1.17.1) by
`notes/limited-memory/chunks/scripts/make_parity_fixtures.py`, which also
checks every `m2n_*` label grid against the study's stored partition.
