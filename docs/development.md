# Development

## Building from source

`./configure.sh` is the front-end to the CMake build; `./configure.sh --help`
lists everything. The dependency modes (`--deps=conda|system|vcpkg|auto`) are
covered in [Installation](installation.md#building-from-source). The most
common build configurations:

```bash
# default developer build + tests + run them
./configure.sh --with-tests --test

# debug build with exported compile commands (clangd etc.)
./configure.sh --debug --compile-commands --build

# optimized install into ./install
./configure.sh --install

# optimise for this CPU
./configure.sh --native --build
```

Useful knobs:

- `--build-dir=DIR`, `--prefix=DIR`, `--build-type=Release|Debug|RelWithDebInfo|MinSizeRel`
- `--cc=PATH`, `--cxx=PATH`, `--generator=NAME`, `-DVAR=VALUE` (passed to
  CMake verbatim), and anything after `--` (forwarded to CMake verbatim)
- `--clean` reconfigures from scratch; `--build`, `--test`, `--install` run
  after configuring (in that order)
- environment variables `BAYSOR_DEPS`, `BAYSOR_DEPS_DIR`, `BAYSOR_BUILD_DIR`,
  `BAYSOR_PREFIX`, `BAYSOR_BUILD_TYPE`, `BAYSOR_GENERATOR`, `BAYSOR_JOBS`,
  `CC`, `CXX` provide defaults

After configuring, `build/baysor-env.sh` contains the toolchain environment
used for the build; source it to rebuild by hand with
`cmake --build build -j`.

The equivalent raw CMake flow for an end-user (no tests) build is
`cmake -P cmake/build_and_install.cmake`, which installs to `./install/bin`.

## Image dependency and release builds

CMake requires `OpenJPEG` and links its `openjp2` target. `configure.sh`
conda mode includes the conda-forge `openjpeg` package; `vcpkg.json` includes
`openjpeg` for every triplet, including the release CI's Linux x86-64,
macOS arm64 and Windows x64 paths. Existing release packaging links vcpkg
libraries statically on Linux/macOS and collects runtime DLLs on Windows;
no release workflow special case is necessary. System CI installs
`libopenjp2-7-dev` on Ubuntu and `openjpeg` with Homebrew. The source-build
Dockerfile installs OpenJPEG in both build and runtime stages.

The stain reader uses libtiff for directories/registration and raw tile
access, OpenJPEG for JPEG 2000 (schemes 34712, 33003, 33005), and libtiff's
normal decoder otherwise. It checks component layout against TIFF tags,
decodes only intersecting tiles, reads a reduced pyramid level for windows at
least 2x coarser than the image, and max-projects full-resolution pages.
The tiny lossless test fixtures in `tests/data/jpeg2000/` are generated
independently with tifffile/imagecodecs, including a two-level SubIFD pyramid;
Python is not needed to run them.

## Tests

The test suite is GTest-based and lives in `tests/`. Build and run it with:

```bash
./configure.sh --with-tests --test
```

`--test` runs `ctest` in the build directory. Please run the suite before
submitting changes; do not weaken tests to make them pass. `ctest` also runs
the whole suite a second time with `BAYSOR_FORCE_WIDE_INDICES=1` (the 64-bit
molecule IDs a chunk above 2^31 - 1 rows runs): `ctest -L wide` runs only that
pass, `ctest -LE wide` skips it.

### Test-only switches

A few environment variables exist for the tests, the profiling runs and the
benchmarks. They are not a supported interface; they can change at any time:

- `BAYSOR_TEST` is the test hooks: a comma-separated list of `name` or
  `name=value`, read once at the start of the process. `interrupt_at=<point>`
  simulates SIGTERM at a point of the run (the first-signal path), and
  `fail_at=<point>` throws there (`fail_at=<point>:oom` throws an
  out-of-memory error). The points are the `run_control::test_*_point()` calls
  in the code, e.g. `bmm:<iteration>`, `chunk:<id>`, `clustering`, `load`,
  `ncv`, `polygons`, `counts`, `store` (the chunk store pass), `fit:<section>`
  (a section's parameter fit), `stitch:<section>` and `finalize:<chunk id>` (a
  chunk finalisation). Example: `BAYSOR_TEST=interrupt_at=bmm:5` or
  `BAYSOR_TEST=interrupt_at=chunk:2,fail_at=ncv`. `seed=<n>` adds n to every
  seed of the run's random streams (the global stream, the E-step streams, the
  ICA start): replicates of a benchmark run with one binary.
- `BAYSOR_FORCE_WIDE_INDICES=1` runs every chunk, and every polygon
  partition, with 64-bit molecule IDs below the size that switches to them (see
  [Resources](resources.md#molecule-and-edge-limits)); the plan, the memory
  predictions and the outputs do not change, the log names the forced width.
- `BAYSOR_CHUNK_MEM_TRACE=1` prints the per-stage memory trace of a chunked
  run (see [Resources](resources.md#chunks)). Each stage resets the kernel's
  high-water mark (`VmHWM`, `/proc/self/clear_refs`), so `/usr/bin/time` peaks
  of traced runs are wrong: measure peaks without the trace.
- `BAYSOR_POOL_SPIN_US` is the spin time of an idle thread-pool worker in
  microseconds (the profiling suite of `baysor-benchmarks` sets 0).

The test suite's own paths come from compile definitions
(`BAYSOR_TEST_DATA_DIR`, `BAYSOR_CLI_PATH`), not from the environment.

### Forcing small chunks in tests and benchmarks

The chunk size is the config key `[chunks] molecules`, not a CLI flag. A test
or benchmark that needs small chunks writes it in a config file and passes it
with `-c`: the test suite uses a helper on `TempDir::config` (merging the key
into an existing config when the run has one), the identity harness (outside
this repository) merges `[chunks] molecules = N` into each case's `-c` file,
and the benchmark gate wrapper merges it into the run's config (or adds a
small config of its own). `--memory-limit` stays the CLI control of the chunk budget; the config
key sets the core cap directly when a test needs many chunks.

## Coverage

```bash
./configure.sh --coverage --test
```

`--coverage` instruments the build for gcov (implies `--with-tests` and adds
`gcovr` to conda deps). With `--test`, the `coverage` target writes HTML and
text reports to `<build-dir>/coverage/`.

## Benchmarks

The regression / accuracy suite lives in
[baysor-benchmarks](https://github.com/VPetukhov/baysor-benchmarks). It covers
real crops, simulations with ground truth and a cellAdmix audit. Clone that
repository, create its environment from `environment.yml` and point the
harness at your build:
`harness/bench.sh --baysor /path/to/baysor --preset regular --run-id r1`.
Use `--preset release` before a release; see its README for datasets,
baselines and comparison rules.

## Releasing

Release binaries are built and published automatically for every GitHub
release. The release procedure is documented in
[RELEASING.md](https://github.com/kharchenkolab/Baysor/blob/HEAD/RELEASING.md).

## Documentation site

The site uses MkDocs + Material and is versioned with mike. In an environment
with `docs/requirements.txt` installed, run from the repository root:

```bash
mkdocs build --strict
python3 docs/tools/check_cli_docs.py
```

See [docs/README.md](https://github.com/kharchenkolab/Baysor/blob/HEAD/docs/README.md)
for setup and editing notes. Publishing is handled by
[the docs workflow](https://github.com/kharchenkolab/Baysor/blob/HEAD/.github/workflows/docs.yml);
`latest` follows the newest stable release.
