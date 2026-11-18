#!/usr/bin/env python3
"""Deterministic, independent Zarr v2 fixtures; needs numpy + numcodecs.

Run with Baysor/.deps/bench/bin/python tests/data/atera/generate.py.
--sparse PATH additionally writes a sparse >4 GiB ZIP64 (not checked in).
No vendor data or zarr writer is used. Edge chunks have nominal padded shape.
"""
import argparse
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np
from numcodecs import Blosc, Delta

GENES = ["A", "B", "ControlWithoutPattern", "Missing", "Z"]
COLUMNS = ["is_gene", "is_negative_control_codeword", "is_negative_control_probe",
           "is_unassigned_codeword", "is_predesigned_gene", "is_deprecated_codeword",
           "is_custom_gene", "is_genomic_control", "is_boosted_gene"]


def js(obj):
    return json.dumps(obj, separators=(",", ":")).encode()


def array(entries, name, values, chunks, dtype, order, codec, filters=None, modular_delta=False):
    values = np.asarray(values, dtype=dtype)
    meta = dict(zarr_format=2, shape=list(values.shape), chunks=list(chunks), dtype=dtype,
                order=order, compressor=codec.get_config() if codec else None,
                filters=[f.get_config() for f in filters] if filters else None,
                fill_value=None, dimension_separator=".")
    entries[name + "/.zarray"] = js(meta)
    for ix in itertools.product(*(range((n+c-1)//c) for n, c in zip(values.shape, chunks))):
        out = np.zeros(chunks, dtype=dtype, order=order)
        src = tuple(slice(i*c, min((i+1)*c, n)) for i, c, n in zip(ix, chunks, values.shape))
        dst = tuple(slice(0, s.stop-s.start) for s in src)
        out[dst] = values[src]
        raw = out.tobytes(order=order)
        for f in filters or []:
            if modular_delta:
                # NumPy 2 raises on Delta.encode's scalar uint64->int64
                # assignment when a chunk starts above INT64_MAX. Encode
                # the identical two's-complement deltas explicitly for this
                # boundary fixture; the pinned converter decodes it normally.
                assert dtype == "<u8" and f.astype.str == "<i8"
                flat = np.frombuffer(raw, dtype="<u8")
                diff = np.empty_like(flat); diff[0] = flat[0]; diff[1:] = np.diff(flat)
                raw = diff.view("<i8").tobytes()
            else:
                raw = f.encode(raw).tobytes()
        entries[name + "/" + ".".join(map(str, ix))] = bytes(codec.encode(raw)) if codec else raw


def bundle(codec=None, ids="none", order="F", integer_delta=False):
    entries = {".zgroup": js(dict(zarr_format=2))}
    entries[".zattrs"] = js(dict(major_version=6, spatial_units="micron",
        coordinate_space="refined-final_global_micron", number_genes=len(GENES),
        gene_names=json.dumps(GENES), gene_index_map=dict(zip(GENES, range(len(GENES))))))
    cat = np.zeros((5, 9), dtype=bool)
    cat[:, 0] = [True, True, False, True, True]
    cat[2, 2] = True
    entries["gene_category/.zattrs"] = js(dict(column_names=COLUMNS))
    array(entries, "gene_category", cat, (3, 4), "|b1", order, codec)
    keys = ["9,1", "empty", "0,0"]  # neither lexical nor ZIP entry order
    entries["grid/.zgroup"] = js(dict(zarr_format=2))
    entries["grid/.zattrs"] = js(dict(grid_keys=keys, grid_number_objects=[5, 0, 4], grid_size=2000))
    for t, (key, gs) in enumerate(zip(keys, [[0, 0, 1, 2, 4], [], [1, 1, 4, 4]])):
        n = len(gs)
        p = "grid/" + key
        entries[p + "/.zgroup"] = js(dict(zarr_format=2))
        loc = np.asarray([[t*10+r+.25, r*2+.5, r*3+.75] for r in range(n)], dtype="<f4").reshape(n, 3)
        array(entries, p + "/location", loc, (2, 2), "<f4", order, codec)
        counts = np.bincount(gs, minlength=5)
        ends = np.cumsum(counts)
        offsets = np.stack([ends-counts, ends], axis=1)
        array(entries, p + "/gene_offset", offsets, (3, 2) if integer_delta else (3, 1), "<u4", "C" if order == "F" else "F", codec,
              [Delta(dtype="<u4", astype="<i8")] if integer_delta else None)
        qv = [40, 19, 20, 40, 0] if t == 0 else [30, 40, 10, 40][:n]
        array(entries, p + "/quality_score", np.array(qv).reshape(n, 1), (3, 1), "<f2", "C", codec)
        packed = [2**53+1, 2**53+2, 2**53+1, 0, 2**64-1] if t == 0 else [2**53+2, 0, 2**63+1, 2**63+1][:n]
        raw = np.array([[v & 0xffffffff, v >> 32] for v in packed], dtype="<u4").reshape(n, 2)
        array(entries, p + "/cell_id", raw, (3, 2) if integer_delta else (3, 1), "<u4", order, codec,
              [Delta(dtype="<u4", astype="<i8")] if integer_delta else None)
        array(entries, p + "/overlaps_nucleus", np.ones((n, 1)), (2, 1), "|u1", "C", codec,
              [Delta(dtype="|u1", astype="|i1")] if integer_delta else None)
        array(entries, p + "/codeword_identity", np.zeros((n, 1)), (2, 1), "<u4", "C", codec)
        if ids == "all" or (ids == "partial" and t != 2) or (ids == "missing_empty" and t != 1):
            vals = [2**64-1-r for r in range(n)] if t == 0 else [2**63+100+r for r in range(n)]
            array(entries, p + "/id", np.array(vals, dtype="<u8").reshape(n, 1), (2, 1), "<u8", "C", codec)
    return entries


DELTA_IDS = [[11, 2**64-1, 7, 3, 29], [], [90, 2**63+50, 25, 4]]
DELTA_SMALL_IDS = [[125, 120, 4, 0, 63], [], [80, 5, 122, 13]]


def delta_bundle(codec=None, astype="<i8", absolute_high=False, integer_delta=False, order="F"):
    entries = bundle(codec, integer_delta=integer_delta, order=order)
    ids = DELTA_SMALL_IDS if astype == "|i1" else DELTA_IDS
    if absolute_high:
        ids = [[2**64-1, 2**63+17, 5, 2**63-1, 2**63+7], [], [2**63+100, 2, 90, 4]]
    for key, vals in zip(["9,1", "empty", "0,0"], ids):
        array(entries, "grid/" + key + "/id", np.array(vals, dtype="<u8").reshape(-1, 1),
              (2, 1), "<u8", "C", codec, [Delta(dtype="<u8", astype=astype)], absolute_high)
    return entries


def write(path, entries, zip64=False, sparse=False, compression=zipfile.ZIP_STORED):
    old = zipfile.ZIP64_LIMIT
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
        zipfile.ZIP64_LIMIT = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path(__file__).parent)
    ap.add_argument("--sparse", type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for ids in ("none", "all", "partial", "missing_empty"):
        write(args.output / (ids + ".zip"), bundle(Blosc(cname="zstd", shuffle=1), ids), zip64=ids == "all")
    for codec in ("zstd", "lz4", "lz4hc", "zlib", "blosclz"):
        for shuffle in (0, 1, 2):
            write(args.output / f"{codec}-{shuffle}.zip", bundle(Blosc(cname=codec, shuffle=shuffle), order="C"))
    for name, codec, kwargs in [
            ("delta", Blosc(cname="zstd", shuffle=1), {}),
            ("delta_raw", None, {}),
            ("delta_high_first", Blosc(cname="lz4", shuffle=2), dict(absolute_high=True)),
            ("delta_i1", None, dict(astype="|i1")),
            ("delta_integer_arrays", Blosc(cname="zstd"), dict(integer_delta=True)),
            ("delta_integer_c", Blosc(cname="lz4"), dict(integer_delta=True, order="C"))]:
        write(args.output / (name + ".zip"), delta_bundle(codec, **kwargs))
    delta = delta_bundle()
    for name, filters in {
            "bad_delta_dtype": [dict(id="delta", dtype="<i8", astype="<i8")],
            "bad_delta_astype": [dict(id="delta", dtype="<u8", astype="<f8")],
            "bad_delta_endian": [dict(id="delta", dtype="<u8", astype=">i8")],
            "bad_filter_other": [dict(id="shuffle", elementsize=8)],
            "bad_filter_chain": [dict(id="delta", dtype="<u8", astype="<i8"), dict(id="shuffle", elementsize=8)],
    }.items():
        e = dict(delta); key = "grid/9,1/id/.zarray"
        j = json.loads(e[key]); j["filters"] = filters; e[key] = js(j)
        write(args.output / (name + ".zip"), e)
    e = dict(delta); e["grid/9,1/id/0.0"] = e["grid/9,1/id/0.0"][:-1]
    write(args.output / "bad_delta_length.zip", e)
    e = dict(delta); key = "grid/9,1/id/.zarray"
    j = json.loads(e[key]); j["fill_value"] = 7; e[key] = js(j); del e["grid/9,1/id/0.0"]
    write(args.output / "delta_fill.zip", e)
    e = dict(delta); del e["grid/0,0/id/.zarray"]
    write(args.output / "delta_partial.zip", e)
    raw = bundle()
    write(args.output / "raw.zip", raw)
    write(args.output / "duplicate_metadata.zip", raw)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(args.output / "duplicate_metadata.zip", "a") as z:
            # Earlier invalid value is superseded just as in Zarr ZipStore.
            j = json.loads(raw[".zattrs"]); j["major_version"] = 99
            for value in (js(j), raw[".zattrs"]):
                info = zipfile.ZipInfo(".zattrs", (2020, 1, 1, 0, 0, 0))
                z.writestr(info, value)
    e = dict(raw)
    j = json.loads(e[".zattrs"]); j["gene_names"] = GENES; e[".zattrs"] = js(j)
    write(args.output / "list_names.zip", e)
    write(args.output / "zip_deflate.zip", raw, compression=zipfile.ZIP_DEFLATED)
    mutations = {
        "bad_dtype": ("grid/9,1/quality_score/.zarray", "dtype", "<f4"),
        "bad_shape": ("grid/9,1/location/.zarray", "shape", [4, 3]),
        "bad_compressor": ("grid/9,1/location/.zarray", "compressor", {"id": "zstd"}),
        "bad_separator": ("grid/9,1/location/.zarray", "dimension_separator", "/"),
        "bad_filter": ("grid/9,1/location/.zarray", "filters", [{"id": "delta"}]),
        "bad_version": (".zattrs", "major_version", 7),
        "bad_genes": (".zattrs", "number_genes", 4),
        "bad_units": (".zattrs", "spatial_units", "pixel"),
        "bad_grid": ("grid/.zattrs", "grid_keys", ["9,1", "9,1", "0,0"]),
    }
    for name, (key, field, value) in mutations.items():
        e = dict(raw)
        j = json.loads(e[key]); j[field] = value; e[key] = js(j)
        write(args.output / (name + ".zip"), e)
    e = dict(raw)
    e["grid/9,1/quality_score/0.0"] = np.array([2**-24, -0.0, float("inf")], dtype="<f2").tobytes()
    e["grid/9,1/quality_score/1.0"] = np.array([float("nan"), -1.5, 0], dtype="<f2").tobytes()
    write(args.output / "half_special.zip", e)
    e = dict(raw); del e["grid/9,1/location/0.0"]
    write(args.output / "missing_chunk.zip", e)
    e = bundle(Blosc(cname="zstd")); e["grid/9,1/location/0.0"] = b"broken blosc chunk"
    write(args.output / "bad_blosc.zip", e)
    e = dict(raw); e["grid/9,1/gene_offset/0.0"] = bytes(12)
    write(args.output / "bad_offsets.zip", e)
    if args.sparse:
        write(args.sparse, bundle(Blosc(cname="zstd"), "all"), sparse=True)


if __name__ == "__main__":
    main()
