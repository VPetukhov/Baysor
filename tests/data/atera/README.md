# Synthetic Atera zarr v2 ZIP fixtures

Regenerate with a Python environment containing numpy and numcodecs:

```sh
/home/vpetukhov/Projects/baysor-workspace/Baysor/.deps/bench/bin/python tests/data/atera/generate.py
```

`generate.py` independently encodes arrays/ZIPs (it does not use the C++
reader or a zarr writer). Nine rows in nonlexical grid order `9,1`, `empty`,
`0,0`, with a category-only control between gene rows, gaps in gene coverage,
float16 Q-scores, split row AND column chunks, C/F orders, padded trailing
chunks and adjacent packed cell IDs above 2^53 (also zero, an ID above 2^63,
and the unassigned all-ones pair). Names are encoded both as a JSON string
and as a JSON list. Stored IDs include UINT64_MAX and values above 2^63.

- `none`, `all`, `partial`, `missing_empty`: all-or-nothing ID rules. `all`
  forces ZIP64 sizes, offsets and end records even though the fixture is tiny.
- `raw`: compressor null. Codec/shuffle fixtures cover all 15 combinations of
  zstd/lz4/lz4hc/zlib/blosclz with none/shuffle/bitshuffle.
- `delta`, `delta_raw`: stored IDs with the exact `Delta(dtype="<u8",
  astype="<i8")` filter from 10x's tests, compressed/uncompressed; several
  row chunks, non-sorted tiles and an empty tile, IDs going up/down and above
  2^63. The numcodecs encoder is used directly.
- `delta_high_first`: absolute first values above INT64_MAX, encoded with the
  equivalent modular differences because NumPy 2's Delta.encode scalar cast
  rejects those first values. `delta_i1` tests signed narrow encoded values.
- `delta_integer_arrays`, `delta_integer_c`: Delta on uint32 gene offsets and
  packed cells, uint8 nucleus flags, with C/F multi-column chunks and an
  encoded width different from the logical width.
- `delta_fill`, `delta_partial`: logical fill values are not cumulatively
  summed, and partial filtered-ID arrays still trigger global generated IDs.
- `tenx_delta`: ID metadata/chunk bytes produced by the unchanged
  `_write_atera_dataset` function in 10x's pinned test file (13 rows). The
  minimal helper's missing bundle metadata was added and its zero QV array
  changed to native float16; **ID entries were not modified**. To regenerate
  with the pinned reference venv and downloaded test source, see
  `notes/atera/generate-tenx.py` and the implementation report in the workspace.
- `bad_*`, `missing_chunk`, `zip_deflate`: malformed/unsupported inputs,
  including unknown Delta dtypes, big-endian/float encodings, other filters,
  filter chains and truncated encoded data.

The reference numcodecs Delta decoder has an independently reproduced
signed-to-unsigned cumsum precision bug for some large IDs. Reader tests keep
those exact integer expectations; the workspace report distinguishes stock
oracle failures from the diagnostic oracle run with explicit integer dtype.

The optional `--sparse /path/to/large.zip` produces a sparse archive with
entries AND central directory beyond 4 GiB for local ZIP64 integration tests.
Do not commit that file. Fixtures contain no vendor data.
