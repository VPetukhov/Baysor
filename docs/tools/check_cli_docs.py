#!/usr/bin/env python3
"""Check that the documentation matches the Baysor CLI and config parser.

Run from the repository root (no Baysor build needed):

    python docs/tools/check_cli_docs.py

The checker fails (exit code 1) when:

1. the docs mention a ``--long-option`` that none of the documented command
   line tools define (Baysor's CLI in ``src/cli/main.cpp`` and the build
   front-end ``configure.sh``; options of external tools referenced in the
   docs are listed in ``EXTERNAL_OPTIONS`` below);
2. the docs mention a config key that ``src/utils/options.cpp`` does not
   parse. A "config key mention" is a snake_case identifier inside inline
   code spans or a top-level ``key = value`` line in a fenced ``toml`` block,
   a shipped ``configs/*.toml`` file, or a `` `[table] key` `` span (whose
   table must be a known section);
3. a fenced ``toml`` block or a shipped ``configs/*.toml`` file uses an
   unknown key or table.

It warns (exit code 0) about Baysor CLI options and config keys that exist in
the sources but are never mentioned in the docs.

Limitations: single-letter options are not checked, and snake_case identifiers
that are not config keys (column names, cell-id patterns, ...) must be listed
in ``KNOWN_IDENTIFIERS``. Regions can be excluded from all checks with

    <!-- check-cli-docs: ignore-start -->
    ...
    <!-- check-cli-docs: ignore-end -->
"""

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
DOCS = REPO / "docs"

# --- options of external tools that the docs legitimately reference -------
EXTERNAL_OPTIONS = {
    # xeniumranger import-segmentation (10x Xenium Ranger)
    "--id", "--xenium-bundle", "--transcript-assignment", "--viz-polygons",
    "--units", "--localcores", "--localmem",
    # apt-get / lsb_release snippets in the installation page
    "--no-install-recommends", "--short", "--codename",
    # mike (docs versioning, see .github/workflows/docs.yml)
    "--push", "--update-aliases",
    # baysor-benchmarks harness (external repo VPetukhov/baysor-benchmarks)
    "--baysor", "--preset", "--run-id", "--expect",
    # git / docker / mkdocs / sha256sum snippets
    "--no-local", "--rm", "--strict", "--check", "--ignore-missing",
    # docker run (user override in the installation page's Docker section)
    "--user",
    # sbatch (SLURM job script in the resume page)
    "--time", "--requeue", "--signal",
    # Julia-era Baysor flags quoted in the migration guide (docs/migrating.md)
    "--save-polygons", "--no-ncv-estimation",
}

# Removed flags may be named only in their migration instructions, not in
# live reference pages or runnable examples elsewhere.
MIGRATION_OPTIONS = {"docs/migrating.md": {"--tol"}}

# --- flags the extractor does not see: CLI11's --help, set_version_flag ----
UNIVERSAL_OPTIONS = {"--help", "--version"}

# Developer options that are deliberately undocumented.
UNDOCUMENTED_OPTIONS = set()

# --- snake_case identifiers that are not config keys ----------------------
KNOWN_IDENTIFIERS = {
    # input / output column names
    "transcript_id", "cell_id", "label_id", "vertex_x", "vertex_y",
    "feature_name", "x_location", "y_location", "z_location",
    "is_noise", "ncv_color", "assignment_confidence", "max_cluster_frac",
    "avg_confidence", "avg_assignment_confidence", "n_transcripts",
    "n_vertices", "n_molecules",  # gene_filter.tsv
    "per_cluster", "per_cluster_score", "top_n", "top_n_score",  # gene_filter.tsv
    "gene_filter",  # the record of run_info.json
    # fields of sections.json (output_files.md)
    "tissue_bbox", "molecule_bbox", "close_pairs", "dense_regions", "dense_threshold",
    "reference_count", "tissue_threshold", "label_position",
    # the min_molecules_per_cell block of run_info.json (-m auto)
    "density_exact", "prior_segments", "prior_segment_radius", "scale_segment_cutoff",
    # the mask block of sections.json
    "local_count_cut", "rho_cut", "signal_mean_um", "dropped_fraction",
    "demoted_regions", "demoted_molecules",
    # fields of the sections block of run_info.json
    "cell_offset", "max_cell_label",
    # fields of the global-params JSON (output_files.md)
    "scale_std", "n_cells_init",
    # chunk plan / store fields and functions (resources.md, output_files.md)
    "section_of", "chunk_of", "core_molecules", "halo_molecules", "predicted_peak_bytes", "predicted_peak_bytes_whole", "molecule_budget", "target_molecules", "row_budget", "split_chunks",
    "split_rounds", "prior_cells",
    # vendor column, manifest and file names of the platform presets (platforms.md)
    "x_global_px", "y_global_px", "x_global_mm", "y_global_mm",
    "global_x", "global_y", "global_z", "global_z_um", "z_um", "analysis_sw_version", "xenium_ranger",
    "pixel_size", "tx_file", "fov_positions_file",
    "gene_category", "is_gene",  # Atera zarr metadata, not config keys
    # qc_flags column and flag names (not config keys)
    "qc_flags", "fragment_prior", "fragment_unstable", "merged_prior",
    # CLI positionals and accepted enum values, not config keys
    "prior_segmentation", "ica_mrf",
    # GitHub Actions event names referenced from the docs pages
    # gene-name pattern examples
    "antisense_",
}
KNOWN_IDENTIFIER_PATTERNS = [
    re.compile(p) for p in (r"cell_\d+", r"V\d+", r"z_\d+")
]

IGNORE_START = "<!-- check-cli-docs: ignore-start -->"
IGNORE_END = "<!-- check-cli-docs: ignore-end -->"

OPTION_TOKEN = re.compile(r"(?<![\w-])--[a-z0-9][a-z0-9-]*")
SNAKE_TOKEN = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")
TOML_KEY_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=")
TOML_SECTION_LINE = re.compile(r"^\s*\[([A-Za-z_]+)\]\s*(?:#.*)?$")
TABLE_KEY_SPAN = re.compile(r"^\[([A-Za-z_]+)\]\s+([a-z][a-z0-9_]*)(?:\s*=.*)?$")


def extract_baysor_options():
    """Long names of the CLI11 options and flags in src/cli/main.cpp."""
    src = (REPO / "src" / "cli" / "main.cpp").read_text()
    specs = re.findall(r"->add_(?:option|flag)(?:_function<[^>]+>)?\(\s*\"([^\"]+)\"", src)
    # add_flag_off(sub, "--no-x", field, ...): a flag that turns a field off,
    # written as a helper because a negated CLI11 flag (!--no-x) would print its
    # default in --help.
    specs += re.findall(r"add_flag_off\(\s*[^,]+,\s*\"([^\"]+)\"", src)
    return {n.strip() for spec in specs for n in spec.split(",") if n.strip().startswith("--")}


def extract_configure_sh_options():
    """Long options understood by configure.sh (from its usage/case text)."""
    src = (REPO / "configure.sh").read_text()
    return set(OPTION_TOKEN.findall(src))


def extract_config_keys():
    """Config keys parsed by src/utils/options.cpp."""
    src = (REPO / "src" / "utils" / "options.cpp").read_text()
    return set(re.findall(
        r"toml_get(?:_\w+)?\(\s*(?:section\(\"[^\"]*\"\)|\w+)\s*,\s*\"([^\"]+)\"",
        src))


def extract_config_sections():
    """Config tables parsed by src/utils/options.cpp."""
    src = (REPO / "src" / "utils" / "options.cpp").read_text()
    return set(re.findall(r'section\("([a-z]*)"\)', src))


def strip_ignored(text):
    out = []
    ignoring = False
    for line in text.splitlines():
        if line.strip() == IGNORE_START:
            ignoring = True
            continue
        if line.strip() == IGNORE_END:
            ignoring = False
            continue
        if not ignoring:
            out.append(line)
    return "\n".join(out)


def iter_md_blocks(text):
    """Yield (is_code_block, language, content) for prose and fenced blocks."""
    lines = text.splitlines()
    buf, lang, in_fence = [], "", False
    for line in lines:
        fence = line.strip().startswith("```")
        if fence and not in_fence:
            yield (False, "", "\n".join(buf))
            buf, lang, in_fence = [], line.strip()[3:].strip(), True
        elif fence and in_fence:
            yield (True, lang, "\n".join(buf))
            buf, lang, in_fence = [], "", False
        else:
            buf.append(line)
    yield (in_fence, lang, "\n".join(buf))


def is_known_identifier(token):
    if token in KNOWN_IDENTIFIERS:
        return True
    return any(p.fullmatch(token) for p in KNOWN_IDENTIFIER_PATTERNS)


def main():
    errors = []
    warnings = []

    baysor_options = extract_baysor_options()
    config_keys = extract_config_keys()
    config_sections = extract_config_sections()
    known_options = (baysor_options | extract_configure_sh_options()
                     | EXTERNAL_OPTIONS | UNIVERSAL_OPTIONS)

    mentioned_options = set()
    mentioned_keys = set()

    md_files = sorted(DOCS.rglob("*.md"))
    for md in md_files:
        rel = md.relative_to(REPO)
        text = strip_ignored(md.read_text())
        for is_code, lang, content in iter_md_blocks(text):
            # 1. long options everywhere
            for tok in OPTION_TOKEN.findall(content):
                mentioned_options.add(tok)
                if tok not in known_options and tok not in MIGRATION_OPTIONS.get(rel.as_posix(), set()):
                    errors.append(f"{rel}: unknown option '{tok}'")

            if is_code:
                # 3. top-level keys of toml blocks must be config keys
                if lang == "toml":
                    for line in content.splitlines():
                        if re.match(r"\s*\[[^\]]+\]", line):
                            continue  # section header
                        m = TOML_KEY_LINE.match(line)
                        if m:
                            key = m.group(1)
                            mentioned_keys.add(key)
                            if key not in config_keys:
                                errors.append(
                                    f"{rel}: unknown config key '{key}' "
                                    f"in toml block")
                continue

            # 2. snake_case identifiers inside inline code spans, and
            # `[table] key` spans
            for span in re.findall(r"`([^`\n]+)`", content):
                span = span.strip()
                table_key = TABLE_KEY_SPAN.match(span)
                if table_key:
                    table, key = table_key.group(1), table_key.group(2)
                    if table not in config_sections:
                        errors.append(f"{rel}: unknown config table '[{table}]' in '{span}'")
                    if key not in config_keys:
                        errors.append(f"{rel}: unknown config key '{key}' in '{span}'")
                    else:
                        mentioned_keys.add(key)
                    continue
                if span in config_keys:
                    mentioned_keys.add(span)
                if SNAKE_TOKEN.fullmatch(span):
                    mentioned_keys.add(span)
                    if not (span in config_keys or is_known_identifier(span)):
                        errors.append(f"{rel}: unknown config key '{span}'")

    # Shipped configs: every table and key must be a parsed config table/key.
    config_files = sorted((REPO / "configs").glob("*.toml"))
    for cfg in config_files:
        rel = cfg.relative_to(REPO)
        section = ""
        for line_no, line in enumerate(cfg.read_text().splitlines(), 1):
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            header = TOML_SECTION_LINE.match(stripped)
            if header:
                section = header.group(1)
                if section not in config_sections:
                    errors.append(f"{rel}:{line_no}: unknown config table '[{section}]'")
                continue
            m = TOML_KEY_LINE.match(line)
            if m:
                key = m.group(1)
                mentioned_keys.add(key)
                if key not in config_keys:
                    errors.append(f"{rel}:{line_no}: unknown config key '{key}'")

    # warnings for undocumented options / config keys
    for opt in sorted(baysor_options - mentioned_options - UNDOCUMENTED_OPTIONS):
        warnings.append(f"undocumented CLI option: {opt}")
    for key in sorted(config_keys - mentioned_keys):
        warnings.append(f"undocumented config key: {key}")

    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)

    print(f"\nchecked {len(md_files)} pages and {len(config_files)} configs: "
          f"{len(baysor_options)} CLI options, {len(config_keys)} config keys "
          f"({len(errors)} errors, {len(warnings)} warnings)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
