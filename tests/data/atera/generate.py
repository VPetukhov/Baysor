#!/usr/bin/env python3
"""Deterministic synthetic Atera zarr v2 fixtures (numpy + numcodecs only).

Run with Baysor/.deps/bench/bin/python tests/data/atera/generate.py
--sparse PATH additionally writes a sparse >4 GiB ZIP64 (never checked in).
"""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
from numcodecs import Blosc, Delta

GENES = ["A", "B", "ControlWithoutPattern", "Missing", "Z"]
COLUMNS = ["is_gene", "is_negative_control_codeword", "is_negative_control_probe",
           "is_unassigned_codeword", "is_predesigned_gene", "is_deprecated_codeword",
           "is_custom_gene", "is_genomic_control", "is_boosted_gene"]
# Neither lexical nor ZIP-entry order; the empty tile is in the middle.
KEYS = ["9,1", "empty", "0,0"]
GENE_ROWS = [[0, 0, 1, 2, 4], [], [1, 1, 4, 4]]
QV = [[40, 19, 20, 40, 0], [], [30, 40, 10, 40]]
CELLS = [[2**53 + 1, 2**53 + 2, 2**53 + 1, 0, 2**64 - 1], [],
         [2**53 + 2, 0, 2**63 + 1, 2**63 + 1]]
STORED_IDS = [[2**64 - 1 - r for r in range(5)], [], [2**63 + 100 + r for r in range(4)]]
# Delta IDs stay below 2^63 so the pinned numcodecs decoder (known lossy
# cumsum above 2^63) can be compared with the native reader; high-bit IDs are
# covered by the C++ tests and delta_high.zip.
DELTA_IDS = [[40, 7, 5, 9, 13], [], [101, 88, 17, 2]]
DELTA_HIGH_IDS = [[2**64 - 1, 2**63 + 17, 5, 2**63 - 1, 2**63 + 7], [],
                  [2**63 + 100, 2, 90, 4]]
# One codec per array covers every blosc codec and all three shuffle modes.
BLOSC = {name: Blosc(cname=codec, shuffle=shuffle) for name, codec, shuffle in [
    ("location", "zstd", 1), ("quality_score", "lz4", 2), ("gene_offset", "zlib", 1),
    ("cell_id", "blosclz", 0), ("overlaps_nucleus", "zstd", 0),
    ("gene_category", "lz4hc", 2), ("id", "lz4hc", 2)]}
RAW = {name: None for name in BLOSC}
CHUNK_ROWS = {"location": 2, "quality_score": 2, "gene_offset": 3, "cell_id": 2,
              "overlaps_nucleus": 2, "gene_category": len(GENES), "id": 2}


def js(obj):
    return json.dumps(obj, separators=(",", ":")).encode()


def array(entries, name, values, dtype, codec, chunk_rows, order="C", fill=0, filters=None,
          modular_delta=False):
    values = np.asarray(values, dtype=dtype)
    meta = dict(zarr_format=2, shape=list(values.shape), chunks=[chunk_rows, values.shape[1]],
                dtype=dtype, order=order, compressor=codec.get_config() if codec else None,
                filters=[f.get_config() for f in filters] if filters else None,
                fill_value=fill, dimension_separator=".")
    entries[name + "/.zarray"] = js(meta)
    for i in range((values.shape[0] + chunk_rows - 1) // chunk_rows):
        chunk = np.zeros((chunk_rows, values.shape[1]), dtype=dtype, order=order)
        source = values[i * chunk_rows:(i + 1) * chunk_rows]
        chunk[:len(source)] = source
        raw = chunk.tobytes(order=order)
        for f in filters or []:
            if modular_delta:
                # NumPy 2's Delta.encode scalar cast rejects first values above
                # INT64_MAX; these are the identical two's-complement deltas.
                assert dtype == "<u8" and f.astype.str == "<i8"
                flat = np.frombuffer(raw, dtype="<u8")
                diff = np.empty_like(flat)
                diff[0], diff[1:] = flat[0], np.diff(flat)
                raw = diff.view("<i8").tobytes()
            else:
                raw = f.encode(raw).tobytes()
        entries[f"{name}/{i}.0"] = bytes(codec.encode(raw)) if codec else raw


def bundle(ids="none", codec=BLOSC, high=False):
    delta = ids.startswith("delta")
    entries = {".zgroup": js(dict(zarr_format=2))}
    entries[".zattrs"] = js(dict(major_version=6, spatial_units="micron",
        coordinate_space="refined-final_global_micron", number_genes=len(GENES),
        gene_names=GENES, gene_index_map=dict(zip(GENES, range(len(GENES))))))
    entries["gene_category/.zattrs"] = js(dict(column_names=COLUMNS))
    category = np.zeros((len(GENES), len(COLUMNS)), dtype=bool)
    category[:, 0] = [True, True, False, True, True]
    array(entries, "gene_category", category, "|b1", codec["gene_category"],
          CHUNK_ROWS["gene_category"], "F", fill=False)
    entries["grid/.zgroup"] = js(dict(zarr_format=2))
    entries["grid/.zattrs"] = js(dict(grid_keys=KEYS,
        grid_number_objects=[len(rows) for rows in GENE_ROWS], grid_size=2000))
    for t, (key, genes) in enumerate(zip(KEYS, GENE_ROWS)):
        n, p = len(genes), "grid/" + key
        has_ids = ids == "all" or ids in ("delta", "delta_high") or \
            (ids in ("partial", "delta_partial") and t != 2) or (ids == "missing_empty" and t != 1)
        entries[p + "/.zgroup"] = js(dict(zarr_format=2))
        location = np.asarray([[t * 10 + r + .25, r * 2 + .5, r * 3 + .75] for r in range(n)],
                              dtype="<f4").reshape(n, 3)
        array(entries, p + "/location", location, "<f4", codec["location"],
              CHUNK_ROWS["location"], "F", fill=None)
        counts = np.bincount(genes, minlength=len(GENES))
        ends = np.cumsum(counts)
        offsets = np.stack([ends - counts, ends], axis=1)
        array(entries, p + "/gene_offset", offsets, "<u4", codec["gene_offset"], CHUNK_ROWS["gene_offset"])
        array(entries, p + "/quality_score", np.asarray(QV[t], dtype="<f2").reshape(n, 1), "<f2",
              codec["quality_score"], CHUNK_ROWS["quality_score"])
        packed = np.asarray([[v & 0xffffffff, v >> 32] for v in CELLS[t]], dtype="<u4").reshape(n, 2)
        array(entries, p + "/cell_id", packed, "<u4", codec["cell_id"], CHUNK_ROWS["cell_id"], "F")
        array(entries, p + "/overlaps_nucleus", np.ones((n, 1)), "|u1",
              codec["overlaps_nucleus"], CHUNK_ROWS["overlaps_nucleus"])
        if has_ids:
            values = DELTA_HIGH_IDS[t] if high else DELTA_IDS[t] if delta else STORED_IDS[t]
            filters = [Delta(dtype="<u8", astype="<i8")] if delta else None
            array(entries, p + "/id", np.asarray(values, dtype="<u8").reshape(n, 1), "<u8",
                  codec["id"], CHUNK_ROWS["id"], filters=filters, modular_delta=high)
    return entries


def mutate(base, name, field, value):
    entries = dict(base)
    meta = json.loads(entries[name])
    meta[field] = value
    entries[name] = js(meta)
    return entries


def write(path, entries, zip64=False, sparse=False, compression=zipfile.ZIP_STORED):
    old_limit = zipfile.ZIP64_LIMIT
    if zip64:
        zipfile.ZIP64_LIMIT = 0
    try:
        with open(path, "wb") as f:
            if sparse:
                f.seek(2**32 + 1024)
            with zipfile.ZipFile(f, "w", compression=compression, allowZip64=True) as z:
                for name in sorted(entries):
                    info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
                    info.compress_type = compression
                    z.writestr(info, entries[name])
    finally:
        zipfile.ZIP64_LIMIT = old_limit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    parser.add_argument("--sparse", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output
    base, delta = bundle(), bundle("delta")
    for name, entries, zip64 in [
            ("none", base, False), ("raw", bundle(codec=RAW), False), ("all", bundle("all"), True),
            ("partial", bundle("partial"), False), ("missing_empty", bundle("missing_empty"), False),
            ("delta", delta, False), ("delta_raw", bundle("delta", codec=RAW), False),
            ("delta_high", bundle("delta_high", high=True), False),
            ("delta_partial", bundle("delta_partial"), False)]:
        write(out / (name + ".zip"), entries, zip64=zip64)
    write(out / "zip_deflate.zip", base, compression=zipfile.ZIP_DEFLATED)
    write(out / "string_names.zip", mutate(base, ".zattrs", "gene_names", json.dumps(GENES)))
    for name, source, key, field, value in [
            ("bad_dtype", base, "grid/9,1/quality_score/.zarray", "dtype", "<f4"),
            ("bad_shape", base, "grid/9,1/location/.zarray", "shape", [4, 3]),
            ("bad_compressor", base, "grid/9,1/location/.zarray", "compressor", {"id": "zstd"}),
            ("bad_separator", base, "grid/9,1/location/.zarray", "dimension_separator", "/"),
            ("bad_fill", base, "grid/9,1/quality_score/.zarray", "fill_value", 7),
            ("bad_version", base, ".zattrs", "major_version", 7),
            ("bad_genes", base, ".zattrs", "number_genes", 4),
            ("bad_units", base, ".zattrs", "spatial_units", "pixel"),
            ("bad_grid", base, "grid/.zattrs", "grid_keys", ["9,1", "9,1", "0,0"]),
            ("bad_filter", delta, "grid/9,1/id/.zarray", "filters", [dict(id="shuffle", elementsize=8)]),
            ("bad_delta_astype", delta, "grid/9,1/id/.zarray", "filters",
             [dict(id="delta", dtype="<u8", astype=">i8")])]:
        write(out / (name + ".zip"), mutate(source, key, field, value))
    entries = dict(delta)
    entries["grid/9,1/id/0.0"] = entries["grid/9,1/id/0.0"][:-1]
    write(out / "bad_delta_length.zip", entries)
    entries = dict(base)
    del entries["grid/9,1/location/0.0"]          # null fill: missing is an error
    write(out / "missing_chunk.zip", entries)
    entries = dict(base)
    entries["grid/9,1/location/0.0"] = b"broken blosc chunk"
    write(out / "bad_blosc.zip", entries)
    entries = dict(bundle(codec=RAW))
    entries["grid/9,1/gene_offset/0.0"] = bytes(3 * 2 * 4)
    write(out / "bad_offsets.zip", entries)
    raw = bundle()
    write(out / "duplicate_metadata.zip", raw)
    with zipfile.ZipFile(out / "duplicate_metadata.zip", "a") as z:
        # Zarr ZipStore appends metadata updates; the last entry must win.
        stale = json.loads(raw[".zattrs"])
        stale["major_version"] = 99
        for value in (js(stale), raw[".zattrs"]):
            z.writestr(zipfile.ZipInfo(".zattrs", (2020, 1, 1, 0, 0, 0)), value)
    entries = dict(bundle(codec=RAW))  # raw 2-row chunks: subnormal/-0, inf/nan, padded -1.5
    entries["grid/9,1/quality_score/0.0"] = np.asarray([2**-24, -0.0], dtype="<f2").tobytes()
    entries["grid/9,1/quality_score/1.0"] = np.asarray([float("inf"), float("nan")], dtype="<f2").tobytes()
    entries["grid/9,1/quality_score/2.0"] = np.asarray([-1.5, 0], dtype="<f2").tobytes()
    write(out / "half_special.zip", entries)
    if args.sparse:
        write(args.sparse, bundle("all"), sparse=True)


if __name__ == "__main__":
    main()
