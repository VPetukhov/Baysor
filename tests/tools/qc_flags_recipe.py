#!/usr/bin/env python3
"""Recompute Baysor's `qc_flags` from its outputs and compare with the run.

This is the recipe from docs/output_files.md#qc-flags, kept as a runnable
script so it can be checked against `qc_flags`. It needs pandas (and pyarrow
for `--parquet`).

Usage:
    qc_flags_recipe.py OUT_DIR [--parquet]

OUT_DIR is a `baysor run -o` directory. The script reads the molecule table
(`segmentation.csv`, or `molecules.parquet` with `--parquet`) and the cell
statistics, recomputes all four flags with the default thresholds and exits
non-zero when the result differs from the `qc_flags` column.
"""
import argparse
import sys

import pandas as pd


def recipe_flags(mols, cells):
    """The documented recipe: returns qc_flags per cell, in `cells` order."""
    m = mols[mols["cell"] != "0"]            # the flags use assigned molecules
    n = m.groupby("cell").size()             # n_transcripts

    # Prior labels: per-cell counts and each label's total over the whole table
    # (noise included).
    p = m[m["prior_segmentation"] > 0]
    pc = (p.groupby(["cell", "prior_segmentation"]).size().rename("count")
           .reset_index().sort_values(["cell", "prior_segmentation"]))
    totals = mols["prior_segmentation"].value_counts()
    share = pc["count"] / pc["cell"].map(n)

    # The dominant label (the smallest label on a tie, as the run breaks them).
    dominant = pc.loc[pc.groupby("cell")["count"].idxmax()].set_index("cell")
    fragment_prior = ((dominant["count"] / n.reindex(dominant.index) >= 0.5) &
                      (dominant["count"] /
                       dominant["prior_segmentation"].map(totals) < 0.5))
    merged_prior = share.ge(0.2).groupby(pc["cell"]).sum() >= 2

    # The second most frequent molecule cluster of each cell (0 when the cell
    # has a single cluster).
    cc = m.groupby(["cell", "cluster"]).size().rename("count").reset_index()
    cc["rank"] = cc.groupby("cell")["count"].rank(method="first", ascending=False)
    second = cc[cc["rank"] == 2].set_index("cell")["count"].reindex(n.index, fill_value=0)
    admixed = (second >= 10) & (second / n >= 0.3)

    qc_flags = pd.DataFrame({
        "fragment_prior": fragment_prior.reindex(cells.index, fill_value=False),
        "fragment_unstable": (cells["avg_assignment_confidence"] < 0.7),
        "merged_prior": merged_prior.reindex(cells.index, fill_value=False),
        "admixed": admixed.reindex(cells.index, fill_value=False),
    }).astype(bool)
    return qc_flags.apply(
        lambda row: ";".join(qc_flags.columns[row.values]), axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--parquet", action="store_true",
                    help="read molecules.parquet and cells.parquet instead of the CSVs")
    args = ap.parse_args()

    if args.parquet:
        mols = pd.read_parquet(f"{args.out_dir}/molecules.parquet")
        cells = pd.read_parquet(f"{args.out_dir}/cells.parquet")
        mols["cell"] = mols["cell"].astype(str)
        cells["cell"] = cells["cell"].astype(str)
    else:
        mols = pd.read_csv(f"{args.out_dir}/segmentation.csv", dtype={"cell": str})
        cells = pd.read_csv(f"{args.out_dir}/segmentation_cell_stats.csv",
                            dtype={"cell": str})
    cells = cells.set_index("cell")

    got = recipe_flags(mols, cells)
    want = cells["qc_flags"].fillna("")
    mismatch = got[got != want]
    if len(got) != len(want) or not got.index.equals(want.index):
        print(f"FAIL: cell set differs ({len(got)} vs {len(want)} cells)", file=sys.stderr)
        return 1
    for cell in mismatch.index:
        print(f"MISMATCH {cell}: recipe {mismatch[cell]!r} vs run {want[cell]!r}",
              file=sys.stderr)
    print(f"{'FAIL' if len(mismatch) else 'PASS'}: {len(want)} cells, "
          f"{len(mismatch)} mismatches, flags: {got[got != ''].str.split(';').explode().value_counts().to_dict()}")
    return 1 if len(mismatch) else 0


if __name__ == "__main__":
    sys.exit(main())
