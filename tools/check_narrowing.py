#!/usr/bin/env python3
"""Check the narrowing build for 64-bit -> 32-bit integer conversions.

`-Wconversion` (BAYSOR_NARROWING_WARNINGS=ON) reports every implicit conversion
that may change a value, including tests, but it cannot see explicit
`static_cast<int>(...)`. This script covers the implicit half and turns it into
a pass/fail check: every warning that narrows a 64-bit integer type (long,
long long, size_t, int64_t, ptrdiff_t, ...) to a 32-bit or smaller integer type
(int, unsigned, short, char, int32_t, ...) must be listed in
tools/narrowing_allowlist.txt with a reason. Conversions to floating point are
not integer narrowings and are ignored.

Usage:
    python3 tools/check_narrowing.py --log build-audit-narrowing.log
    python3 tools/check_narrowing.py --build-dir build-audit   # builds, then checks

The build log must come from a build with -DBAYSOR_NARROWING_WARNINGS=ON:

    ./configure.sh --deps=conda --deps-dir=<deps> --with-tests --build \\
        --build-dir=build-audit -DBAYSOR_NARROWING_WARNINGS=ON -j 4 2>&1 \\
        | tee build-audit-narrowing.log

Exit status: 0 when every narrowing is allowlisted, 1 otherwise (and 2 on a
usage or log error).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ALLOWLIST = REPO / "tools" / "narrowing_allowlist.txt"

# 64-bit integer source types (as printed by GCC, including the {aka} alias).
WIDE = {
    "long", "long int", "long long", "long long int", "long unsigned int",
    "unsigned long", "unsigned long int", "unsigned long long",
    "unsigned long long int", "size_t", "std::size_t", "ssize_t",
    "int64_t", "std::int64_t", "uint64_t", "std::uint64_t", "ptrdiff_t",
    "std::ptrdiff_t", "long unsigned", "long long unsigned int",
}
# Integer types narrower than 64 bits (excluding bool: a flag, not a count).
NARROW = {
    "int", "unsigned int", "signed int", "short", "short int",
    "unsigned short", "unsigned short int", "char", "signed char",
    "unsigned char", "int8_t", "std::int8_t", "uint8_t", "std::uint8_t",
    "int16_t", "std::int16_t", "uint16_t", "std::uint16_t", "int32_t",
    "std::int32_t", "uint32_t", "std::uint32_t",
}

WARNING_RE = re.compile(
    r"^(?P<file>/[^:]+):(?P<line>\d+):(?P<col>\d+): warning: (?P<text>.*?)"
    r" \[-W(?P<kind>conversion|sign-conversion)\]$")
REQUIRED_RE = re.compile(r"^(?P<file>/[^:]+):(?P<line>\d+):\d+:   required from")
# Tokens that make a call site's range a molecule/edge/non-zero count. When a
# warning is emitted inside a header (a template body such as the thread pool's
# loop), the allowlist covers the header line; the call site is checked
# separately so that an `int` loop body over molecules cannot hide there.
MOLECULE_TOKEN = re.compile(
    r"n_molecules|n_mols\b|n_total|n_query|n_edges|nnz|nonZeros|molecule|"
    r"\bmids\b|\bids\b|edge_lengths|neighbor_ids|position_data\.cols|"
    r"pos_data\.cols")
# The compiler echoes the offending source line as "<line no> | <text>".
SNIPPET_RE = re.compile(r"^\s*\d+ \| (?P<text>.*)$")


def resolve_type(text: str) -> str:
    """The resolved type of a `from '...'` / `to '...'` part: the last {aka}."""
    alias = re.findall(r"\{aka '([^']*)'\}", text)
    if alias:
        return alias[-1].strip()
    quoted = re.findall(r"'([^']*)'", text)
    return quoted[-1].strip() if quoted else ""


def parse_types(text: str):
    m = re.match(r"conversion from (?P<src>.+?) to (?P<dst>.+?) may change value", text)
    if not m:
        return None
    return resolve_type(m.group("src")), resolve_type(m.group("dst"))


def is_third_party(path: str) -> bool:
    return ("/include/third_party/" in path or "/_deps/" in path
            or "/.deps/env/" in path or "/include/gtest/" in path
            or "/eigen3/" in path or "/CGAL/" in path or "/arrow/" in path
            or "/parquet/" in path or "/hdf5" in path)


def snippet_after(lines, i):
    for look in lines[i + 1:i + 4]:
        sm = SNIPPET_RE.match(look.rstrip("\n"))
        if sm:
            return " ".join(sm.group("text").split())
    return ""


def iter_warnings(lines):
    """Yields (file, line, src, dst, snippet, call_site) for integer narrowing
    warnings; call_site is the (file, line, snippet) of the nearest template
    instantiation, or None."""
    last_required = None
    for i, raw in enumerate(lines):
        line = raw.rstrip("\n")
        req = REQUIRED_RE.match(line)
        if req:
            last_required = (req.group("file"), int(req.group("line")),
                             snippet_after(lines, i))
        m = WARNING_RE.match(line)
        if not m or m.group("kind") != "conversion":
            continue
        types = parse_types(m.group("text"))
        if types is None:
            continue
        src, dst = types
        if src not in WIDE or dst not in NARROW:
            continue
        yield (m.group("file"), int(m.group("line")), src, dst,
               snippet_after(lines, i), last_required)


def load_allowlist(path: Path):
    entries = []
    if not path.is_file():
        return entries
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 3:
            raise SystemExit(f"narrowing_allowlist.txt: expected 'file | snippet | reason': {raw}")
        entries.append({"file": parts[0], "snippet": parts[1], "reason": parts[2]})
    return entries


def allowed(entry_list, file, snippet):
    for e in entry_list:
        if not file.endswith(e["file"]):
            continue
        if e["snippet"] in snippet:
            return e
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", help="build log with -Wconversion warnings")
    ap.add_argument("--build-dir", help="configured audit build directory (builds it first)")
    ap.add_argument("--allowlist", default=str(ALLOWLIST), help="allowlist file")
    ap.add_argument("--verbose", action="store_true", help="list allowlisted warnings too")
    args = ap.parse_args()

    if args.log:
        log = Path(args.log).read_text(errors="replace").splitlines()
    elif args.build_dir:
        proc = subprocess.run(
            ["cmake", "--build", args.build_dir, "--target", "baysor", "baysor_tests"],
            cwd=REPO, capture_output=True, text=True)
        log = (proc.stdout + proc.stderr).splitlines()
        if proc.returncode != 0:
            print("narrowing check: the audit build failed", file=sys.stderr)
            return 2
    else:
        ap.error("give --log or --build-dir")

    allow = load_allowlist(Path(args.allowlist))
    total = third_party = allowlisted = 0
    violations = []
    used = set()
    for file, line, src, dst, snippet, call_site in iter_warnings(log):
        if is_third_party(file):
            third_party += 1
            continue
        total += 1
        # A warning emitted in a header (template body) is allowlisted by the
        # header line, but its call site must not pass a molecule count into
        # the narrow parameter.
        if call_site is not None and MOLECULE_TOKEN.search(call_site[2] or ""):
            violations.append((call_site[0], call_site[1], src, dst,
                               f"{snippet} <- call site: {call_site[2]}"))
            continue
        hit = allowed(allow, file, snippet)
        if hit is None:
            violations.append((file, line, src, dst, snippet))
            continue
        allowlisted += 1
        used.add(hit["file"])
        if args.verbose:
            print(f"allowlisted: {file}:{line} ({src} -> {dst}): {snippet}"
                  + (f"  [call site {call_site[0]}:{call_site[1]}]" if call_site else ""))

    print(f"narrowing check: {total} 64->32-bit integer conversions in Baysor sources "
          f"({third_party} in third-party headers skipped)")
    print(f"narrowing check: {allowlisted} allowlisted, {len(violations)} not allowlisted "
          f"(allowlist: {len(allow)} entries)")
    unused = [e["file"] for e in allow if e["file"] not in used]
    if unused:
        print("narrowing check: note: allowlist entries that did not match any warning: "
              + ", ".join(sorted(set(unused))))
    if violations:
        print("\nnot allowlisted:")
        for file, line, src, dst, snippet in violations:
            rel = file.split("/Baysor/")[-1] if "/Baysor/" in file else file
            print(f"  {rel}:{line}: {src} -> {dst}: {snippet}")
        print("\nfix the type at the source, or add 'file | code snippet | reason' to "
              f"{Path(args.allowlist).relative_to(REPO)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
