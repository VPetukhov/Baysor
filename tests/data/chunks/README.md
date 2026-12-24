# Chunk-plan fixtures

`tests/test_chunks.cpp` plans the grids of the chunk-geometry study
(`notes/limited-memory/chunks/REPORT.md`) with the seam planner and checks the
budget, the partition of every section and the halo on them:

| file | slide |
| --- | --- |
| `atera_breast.bin` | `atera_breast` |
| `atera_kidney.bin` | `atera_kidney` |
| `xenium_prime_ovarian.bin` | `xenium_prime_ovarian` |

Three real-slide grids (owner decision E-30 / TCHUNK-OD-1): the planner tests
need real tissue shapes, and `atera_breast` is the only test input whose total
mass exceeds 2^31; `xenium_breast_rep1`, `xenium_breast_rep2` and
`xenium_lung_cancer` were dropped with their study cells. One file per slide: the tests pass the molecule budget from their own tables
(the prototype's parity cells were removed with PLAN-8), so the grid serves
every budget of its slide. The labels of the Python prototype's plans are not
stored (nothing reads them since the prototype's cut mode was removed).

Format, little-endian (version 2):

```
char magic[8] = "CHUNKFIX"
uint32 version = 2
double bin_um = 16
int64  origin_x, origin_y        # floor(x / 16) of the first grid bin
int64  nx, ny
int32  mass[nx * ny]             # all molecules per 16 µm bin, row-major (y, x)
int32  signal[nx * ny]           # molecules in kept (masked) cells per bin
```

The grids come from whole-slide count grids that live **outside** this
repository: `notes/limited-memory/components/confidence/work2/<slide>_grid.npz`
(40–94 MB each, in the owner's workspace, not a git repository). `make_fixtures.py`
in this directory regenerates the files from them with
`notes/limited-memory/chunks/scripts/common_chunks.py::build_inputs` (the 16 µm
all-molecule and masked-signal counts). Written on 2026-11-27 by
`notes/limited-memory/chunks/scripts/make_parity_fixtures.py`, converted to
version 2 (no budget, no labels) on 2026-12-14 by package B13.
