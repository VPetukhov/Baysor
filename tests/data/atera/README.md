# Synthetic Atera zarr v2 fixtures

Regenerate with a Python environment containing numpy and numcodecs:

```sh
/home/vpetukhov/Projects/baysor-workspace/Baysor/.deps/bench/bin/python tests/data/atera/generate.py
```

`generate.py` writes every ZIP entry itself (no zarr writer, no vendor data).
Nine rows in the non-sorted grid order `9,1`, `empty`, `0,0`, with a
category-only control, gaps in gene coverage, float16 scores, multi-row chunks
with padded edges, C/F orders, adjacent packed cell IDs above 2^53 (also zero
and the unassigned all-ones pair), and gene names as a list.

- `none` uses generated IDs and one blosc codec per array, covering
  zstd/lz4/lz4hc/zlib/blosclz and all three shuffle modes; `raw` is the same
  uncompressed.
- `all` (forced ZIP64), `partial` and `missing_empty` cover the all-or-nothing
  stored-ID rule; `all` also stores UINT64_MAX and IDs above 2^63.
- `delta`, `delta_raw` and `delta_partial` use 10x's Delta(`<u8`, `<i8`) ID
  filter, compressed, uncompressed and with one tile missing its ID array;
  `delta_high` stores high-bit IDs with equivalent modular deltas.
- `tenx_delta` keeps the ID metadata and chunks written by the unchanged
  `_write_atera_dataset` helper in 10x's pinned test file.
- `duplicate_metadata` appends a stale `.zattrs` (the last entry wins),
  `string_names` encodes gene names as a JSON string, and `half_special` holds
  float16 subnormal, signed zero, infinity and NaN.
- `bad_*`, `missing_chunk` and `zip_deflate` are malformed or unsupported
  inputs: non-zero fill values, unknown filters/dtypes/orders, truncated data.

`--sparse PATH` writes a sparse archive whose entries and central directory lie
beyond 4 GiB for local ZIP64 checks (not checked in).
