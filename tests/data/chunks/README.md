# S2 chunk-plan fixtures

`tests/test_chunks.cpp` compares the C++ shape-planned straight-cut planner
(`ShapeChunkCutter`, `plan_chunks` in `src/data_loading/chunks.cpp`) with the
Python prototype of `notes/limited-memory/chunks/REPORT.md` on three grids of
the chunk-geometry study:

| file | slide | T |
| --- | --- | --- |
| `s2_xenium_prime_ovarian_T4M.bin` | `xenium_prime_ovarian` | 4,000,000 |
| `s2_xenium_breast_rep1_T4M.bin` | `xenium_breast_rep1` | 4,000,000 |
| `s2_atera_kidney_T16M.bin` | `atera_kidney` | 16,000,000 |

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
16 µm all-molecule and masked-signal counts); the labels are
`partition.partition(counts, sig, T, method="S2").labels`. The fixtures were
generated on 2026-11-27 with the bench Python of the workspace
(`Baysor/.deps/bench/bin/python`, numpy 2.4.6, scipy 1.17.1); the generation
code is the one described above and is reproducible from the study directory.
