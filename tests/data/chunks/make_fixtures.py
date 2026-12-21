"""Regenerates the chunk-plan fixtures of `tests/data/chunks/` (format 2).

One file per slide: header (magic, version, bin_um, origin, nx, ny), the
16 µm all-molecule counts (`mass`) and the masked-signal counts (`signal`).
The molecule budget and the prototype's plan labels are not stored — the
tests carry their own budgets (PLAN-8 removed the parity cells).

Inputs (kept outside the repository, in the owner's workspace):

    notes/limited-memory/components/confidence/work2/<slide>_grid.npz
    notes/limited-memory/chunks/scripts/common_chunks.py::build_inputs

Run it from this directory with the chunk-study scripts on the path:

  BAYSOR_NOTES_DIR=<scripts> PARITY_FIXTURE_DIR=tests/data/chunks python3 make_fixtures.py

Slides of the chunk-geometry study, written 2026-11-27.
"""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# The chunk-study scripts (<workspace>/notes/limited-memory/chunks/scripts):
# kept outside the repository, so the caller names them (TESTB3-9: no personal
# path ships with the fixtures).
NOTES = os.environ.get("BAYSOR_NOTES_DIR")
if not NOTES:
    sys.exit("set BAYSOR_NOTES_DIR to the chunk-study scripts")
sys.path.insert(0, NOTES)
import common_chunks as C   # noqa: E402

OUT = os.environ.get("PARITY_FIXTURE_DIR", HERE)

# The slides of the study kept by owner decision E-30 (TCHUNK-OD-1): three
# real-slide grids; the other three slides of the study were dropped.
SLIDES = [
    "atera_breast",
    "atera_kidney",
    "xenium_prime_ovarian",
]


def write_fixture(path, counts, sig, origin):
    ny, nx = counts.shape
    with open(path, "wb") as f:
        f.write(b"CHUNKFIX")
        f.write(struct.pack("<I", 2))
        f.write(struct.pack("<d", C.BIN_UM))
        f.write(struct.pack("<qqqq", int(origin[0]), int(origin[1]), nx, ny))
        f.write(counts.astype("<i4").tobytes())
        f.write(sig.astype("<i4").tobytes())


def main():
    os.makedirs(OUT, exist_ok=True)
    for slide in SLIDES:
        counts, sig, origin16, meta = C.build_inputs(slide)
        name = "%s.bin" % slide
        ox = int(np.floor(origin16[0] / C.BIN_UM))
        oy = int(np.floor(origin16[1] / C.BIN_UM))
        write_fixture(os.path.join(OUT, name), counts, sig, (ox, oy))
        print("%-34s %d bins  %.1f MB" % (
            name, counts.size, os.path.getsize(os.path.join(OUT, name)) / 1e6),
            flush=True)


if __name__ == "__main__":
    main()
