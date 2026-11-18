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
- `bad_*`, `missing_chunk`, `zip_deflate`: malformed/unsupported inputs.

The optional `--sparse /path/to/large.zip` produces a sparse archive with
entries AND central directory beyond 4 GiB for local ZIP64 integration tests.
Do not commit that file. Fixtures contain no vendor data.
