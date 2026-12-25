# Contributing to onix

onix is the diff engine behind the `deepdiff-rs` Python package and the `onix`
CLI (see the [README](README.md) for what it does and how to use it). This
guide is for working on onix itself: building from source, the quality checks,
the compatibility corpus, benchmarking, mutation testing, and publishing.

Issues and pull requests are welcome. To report a DeepDiff divergence, open an
issue with both inputs and the report each engine produces.

## Setup from scratch

Prerequisites: a Unix-ish system with `curl`, `make`, and `git`. Run every
command from the repository root.

1. Install the Rust toolchain (skip if `cargo -V` already works):

   ```sh
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
   . "$HOME/.cargo/env"
   ```

   The exact version is pinned in [`rust-toolchain.toml`](rust-toolchain.toml)
   (Rust 1.98.0 with `clippy`, `rustfmt`, and `llvm-tools-preview`); rustup
   installs it automatically the first time you run `cargo` in this repo.

2. Install the tooling that `make check` needs:

   ```sh
   brew install cargo-llvm-cov cargo-deny   # macOS
   cargo install cargo-machete --locked     # no Homebrew formula exists
   # or, on any platform:
   cargo install cargo-llvm-cov cargo-deny cargo-machete --locked
   ```

3. Build and verify:

   ```sh
   cargo build
   make check
   ```

Regenerating the golden corpus and benchmarking need `uv`, which installs its
own pinned Python and dependencies on demand. Benchmarking additionally needs
`hyperfine` (`brew install hyperfine`, or `cargo install hyperfine`). The
Python binding suite needs `uv` plus `maturin` (`uv tool install maturin`).

## Quality checks

`make check` is the merge check; it is also the command CI runs
(`.github/workflows/check.yml`, on every pull request and push to `main`),
followed by `make stack-check`, which fails when the debug native-stack cost
per level exceeds the sizing in `crates/onix-py/src/guard.rs`.
Every part of `make check` must pass:

| Target | Command | Bar |
| --- | --- | --- |
| `make fmt` | `cargo fmt --all --check` | no diffs |
| `make clippy` | `cargo clippy --all-targets --all-features -- -D warnings` | zero warnings (pedantic enabled at warn) |
| `make test` | `cargo test --workspace` | all pass (includes doctests) |
| `make test-all-features` | `cargo test --workspace --all-features` | all pass; runs the `onix-arrow/profile` instrumentation and the profiler's own tests, which the default `test` and `coverage` builds omit |
| `make coverage` | `cargo llvm-cov --workspace --fail-under-lines 95` (`onix-py` excluded, see below) | ≥95% line coverage |
| `make docs` | `RUSTDOCFLAGS="-D warnings" cargo doc --document-private-items --no-deps --workspace` | no rustdoc warnings |
| `make deny` | `cargo deny check` | advisories/licenses/bans/sources clean |
| `make machete` | `cargo machete` | no unused dependencies |

`make python-test` and `make mutants` are separate targets (see below); they
are not part of `make check`. `make docs` runs with `--document-private-items`,
so it also validates intra-doc links on private and `pub(crate)` items, not
just the public API surface.

**Coverage scope.** `onix-cli` is held to the same 95% bar as `onix-core`
(its `diff` subcommand has unit tests in `crates/onix-cli/src/tests.rs` and
end-to-end tests in `crates/onix-cli/tests/cli.rs`). `onix-arrow` is held to
the same bar (its schema-diff logic is unit-tested in-crate). `onix-py` is
excluded from the line-coverage denominator: it is a `cdylib` whose logic is
Python-object conversion and PyO3 glue, only meaningfully exercised by calling
the compiled wheel from real Python, so `make python-test` is its coverage
authority instead, and `make mutants` excludes it for the same reason.
One tooling quirk to know: `cargo-llvm-cov` does not attribute lines in
`#[path = "..."]`-included test modules to any file, which drops such modules
out of both the numerator and the denominator, so a dead branch inside a test
helper there is not caught.

CI also exports the same `cargo llvm-cov` line-coverage run as an lcov file
and uploads it to Codecov for the README coverage badge, so `onix-py` is
excluded there for the identical reason it is excluded from `make coverage`.

## Layout

```
crates/onix-core   # the diff engine (library, no I/O)
crates/onix-cli    # the `onix` binary (thin CLI over the core)
crates/onix-arrow  # Arrow table diffing (schema diff and keyed row diff)
crates/onix-py     # PyO3 bindings, published as `deepdiff-rs`
docs/design/       # algorithm/invariant reference pages (list-diff, ignore-order, value-model, value-conversion, depth-budget, row-diff)
scripts/           # gen_goldens.py: regenerates tests/golden/ from real DeepDiff
tests/golden       # DeepDiff-generated expected outputs (the compatibility corpus)
perf/              # cross-language benchmark harnesses, RESULTS.md, and MUTANTS.md
```

## Reading path

The code is best read in this order, each step building on the last:

1. This file and the [README](README.md): what onix is, how to build it, and
   where everything lives.
2. [`crates/onix-core/src/lib.rs`](crates/onix-core/src/lib.rs)'s module doc:
   the engine's front door, a four-bullet pipeline summary (dispatch,
   container comparison, report, render) linking the two comparison
   algorithms to their design pages. Follow it into
   [`crates/onix-core/src/diff/mod.rs`](crates/onix-core/src/diff/mod.rs) and
   [`crates/onix-core/src/ignore_order/mod.rs`](crates/onix-core/src/ignore_order/mod.rs),
   then into [`docs/design/list-diff.md`](docs/design/list-diff.md) and
   [`docs/design/ignore-order.md`](docs/design/ignore-order.md) for the two
   algorithms those modules implement,
   [`crates/onix-core/src/value.rs`](crates/onix-core/src/value.rs)/
   [`crates/onix-core/src/datetime.rs`](crates/onix-core/src/datetime.rs)
   into [`docs/design/value-model.md`](docs/design/value-model.md) for the
   value model those two modules implement, and
   [`crates/onix-core/src/diff/options.rs`](crates/onix-core/src/diff/options.rs)/
   [`crates/onix-core/src/diff/dispatch.rs`](crates/onix-core/src/diff/dispatch.rs)
   into [`docs/design/depth-budget.md`](docs/design/depth-budget.md) for the
   recursion-depth guard both enforce.
3. [`tests/golden/README.md`](tests/golden/README.md): what the compatibility
   corpus pins down, and the documented DeepDiff quirks it deliberately does
   not chase.
4. [`crates/onix-py/src/deepdiff.rs`](crates/onix-py/src/deepdiff.rs)'s module
   doc: how the Python bindings sit on top, converting Python objects to the
   engine's value model once
   ([`crates/onix-py/src/convert.rs`](crates/onix-py/src/convert.rs), with
   [`docs/design/value-conversion.md`](docs/design/value-conversion.md) for
   the subclass classification order and key interning) before calling the
   same core the CLI does.
5. [`crates/onix-arrow/src/lib.rs`](crates/onix-arrow/src/lib.rs)'s module
   doc: the Arrow table diff's entry point. Follow it into
   [`crates/onix-arrow/src/row_diff.rs`](crates/onix-arrow/src/row_diff.rs)
   and [`docs/design/row-diff.md`](docs/design/row-diff.md) for the keyed
   row diff's algorithm, hashing, and value-comparison rules.

## Compatibility policy

Parity with real DeepDiff is byte-for-byte for real semantics. Where DeepDiff's own
result depends on something outside the diff itself — Python's set hash order,
`PYTHONHASHSEED`, the process timezone — or would make DeepDiff crash, onix instead
picks the simpler, deterministic behavior and documents the difference in
[`tests/golden/README.md`](tests/golden/README.md) plus one sentence in this
repository's `README.md`. No machinery is added solely to reproduce such a nuance.

Every accepted difference is a section of `tests/golden/README.md`, which the
README's Known limitations summarises.

## Golden corpus

`crates/onix-core/tests/golden.rs` (part of `make test`) proves onix's report
is byte-identical (canonical JSON) to real DeepDiff's `to_json()` output at
`verbose_level=2`, on the hand-designed corpus under `tests/golden/`, with the
documented exceptions in [`tests/golden/README.md`](tests/golden/README.md).
Each case directory carries its own `options.json`, read per case.

Regenerate the corpus from real DeepDiff (Python 3.14 and `deepdiff==9.1.0`,
both pinned in the script and installed on demand by `uv`):

```sh
uv run scripts/gen_goldens.py
```

Never hand-edit files under `tests/golden/`; every case is defined in
`scripts/gen_goldens.py`. A case value JSON cannot express (a tuple, a set,
a frozenset, a datetime, a date, a time, a timedelta, or a custom object as `$object`)
is written in the tagged encoding `scripts/golden_tags.py` defines and
[`tests/golden/README.md`](tests/golden/README.md) documents; the product's
own parse paths never interpret those tags. `scripts/differential_fuzz.py`
is a separate, development-time fuzzer that compares `--ignore-order`
against real `deepdiff` across thousands of generated cases, beyond the
fixed corpus.

## Python bindings

Build the extension into a virtualenv and run its test suite:

```sh
make python-test
```

This runs `uv sync --group test`, `maturin develop --release`, then `pytest`
against the compiled extension: golden-corpus parity against real DeepDiff, a
live-object differential fuzzer, every conversion-error path, and depth-guard
tests proving deep input raises cleanly rather than crashing. It is `onix-py`'s
coverage authority (see the coverage note above). Rebuilding the extension
after a change is `maturin develop --release`; if a fix does not bump the
version, run `uv cache clean` first so the reinstall cannot serve a cached
pre-fix binary.

The Arrow table-diff tests are part of the same suite
(`tests/test_table_diff.py` — its module docstring explains what each group
covers). `uv sync --group test` installs pyarrow, polars, DuckDB, and pandas,
which those tests need but which `diff_tables` itself does not (they are
test-only, never runtime, dependencies); `pyarrow` is also the optional
`arrow` extra. To run only them:

```sh
cd crates/onix-py
uv run --group test pytest tests/test_table_diff.py -q
```

The pure-Rust schema logic lives in `crates/onix-arrow` and is covered by
`cargo test` / `make check` like the other Rust crates.

### Interpreter coverage

`pyproject.toml` declares `requires-python = ">=3.9"`, and CI runs the suite
on both ends of that range (`python-test`'s `3.9`/`3.14` matrix legs), so a
construct that only resolves on one of them cannot merge unnoticed. The
largest skip class follows `deepdiff` itself, which requires Python >=3.10:
every module except `test_golden_parity.py` that needs real `deepdiff` calls
`conftest.py`'s `require_deepdiff()` before importing it, so it skips wholesale
on 3.9 and runs its real comparisons against it from 3.10 up.
Two narrower classes stay skipped below 3.14: the
golden-corpus parity suite (`test_golden_parity.py`) and the BMP/beyond-BMP
`str`-repr sweeps in `test_sets.py`, because the corpus and those sweeps are
generated against Python 3.14's Unicode 16.0.0 table (see
`tests/golden/README.md`, "Pinned versions") and compare byte-for-byte
against it; and, below 3.10 only, `test_stub_signatures.py`'s
`DeepDiff.__init__` check, because CPython 3.9 leaves a PyO3 extension
class's own `__text_signature__` unset, so `inspect.signature()` cannot
recover it there. Every test outside these three classes must pass on every
interpreter the matrix runs.

### Type stub

[`crates/onix-py/deepdiff_rs.pyi`](crates/onix-py/deepdiff_rs.pyi) is the
hand-written stub for the whole public surface; maturin packages it (and an
auto-generated `py.typed` marker) into the wheel because it finds a file
named after `[tool.maturin] module-name` next to `Cargo.toml`. Three tests
keep it from drifting silently:

```sh
cd crates/onix-py
uv run --group test pytest tests/test_stub_signatures.py -q  # every stub signature vs. inspect.signature() of the built module
uv run --group test pytest tests/test_stub_mypy.py -q        # mypy --strict over a script exercising every stub-declared callable
uv run --group test pytest tests/test_wheel_contents.py -q   # a real `maturin build` wheel actually ships the .pyi and py.typed
```

Edit the stub whenever a signature, default, or keyword-only marker changes
on the Rust side (`#[pyo3(signature = ...)]`); `test_stub_signatures.py`
fails loudly otherwise, comparing both by parsing the stub's AST rather than
importing it, since a `.pyi` is not valid to `exec`.

## Benchmarking

Two benchmarks live in the repo; both are reproduced from source here, and the
README's [Performance](README.md#performance) section holds the numbers and
what they mean.

[`perf/RESULTS.md`](perf/RESULTS.md) is the engine benchmark against pinned
real `deepdiff` 9.1.0 over the full fixture matrix. Regenerate it from scratch:

```sh
brew install hyperfine   # or: cargo install hyperfine
perf/run_bench.sh
```

This regenerates the deterministic fixture matrix (written to `perf/fixtures/`,
gitignored), builds `cargo build --release`, runs a correctness precheck (onix
and DeepDiff must produce byte-identical canonical JSON on every fixture, else
the run aborts), sweeps wall clock/CPU/peak RSS with `hyperfine`, and writes
`perf/RESULTS.md`; raw per-run JSON lands in `perf/bench_raw/` (also
gitignored). The report's own "Run procedure", "Correctness precheck", and
"Not measured" sections carry the methodology and what the matrix leaves out.

The Python-bindings benchmark is a separate script:

```sh
cd crates/onix-py
uv sync --group test
uv run --group test maturin develop --release   # release, not debug: a debug build understates onix by 10x or more
uv run --group test python benchmarks/bench_bindings.py
```

`crates/onix-py/benchmarks/bench_bindings.py`'s docstring explains its
subprocess isolation, the median-of-11 sampling, and the live-object fixture
choices.

The Arrow table-diff benchmark fixtures and their DuckDB oracle live under
`perf/arrow/`, with their own `pyproject.toml` and `perf` dependency group
(`pyarrow`, `duckdb`, `pytest`) and a committed `uv.lock`, separate from
`crates/onix-py`'s `test` group:

```sh
cd perf/arrow
uv sync --group perf
uv run --group perf generate_fixtures.py --rows 100000 --out fixtures/100k
uv run --group perf oracle_duckdb.py --left fixtures/100k/a.parquet --right fixtures/100k/b.parquet --key id --out /tmp/oracle_100k
uv run --group perf pytest tests -q
```

`perf/arrow/README.md` covers measured sizes/timings at every scale and the
oracle's value-comparison semantics; the mutation mix is in
`generate_fixtures.py`'s module docstring. Nothing under `perf/arrow/fixtures/`
is committed.

## Mutation testing

`make mutants` runs [`cargo-mutants`](https://mutants.rs/) against `onix-core`,
`onix-cli`, and `onix-arrow` (the crates coverage holds to the 95% bar). It
complements coverage: 95% line coverage proves every line ran, not
that a test would notice if that line's logic were wrong. It is slow by design
(one rebuild and re-test per mutant), so it runs periodically, not on every
`make check`:

```sh
cargo install cargo-mutants --locked
make mutants        # full run
make mutants-diff   # only mutants in MUTANTS_BASE...HEAD
```

[`.cargo/mutants.toml`](.cargo/mutants.toml) excludes
`crates/onix-arrow/src/profile.rs` from default runs because it only compiles
under `--features profile`; test it explicitly with:

```sh
cargo mutants --no-config -p onix-arrow --features profile -f crates/onix-arrow/src/profile.rs
```

`MUTANTS_JOBS` defaults to `max(1, ncpu / 2)` (override with `MUTANTS_JOBS=<n>`),
and `MUTANTS_BASE` defaults to `origin/main` for `make mutants-diff`. When
`cargo-nextest` is on `PATH`, both targets pass `--test-tool=nextest` for
fail-fast test runs; otherwise they fall back to `cargo test`.

`perf/MUTANTS.md` holds the mutant enumeration, the equivalent-mutant list and the
reproduce command; re-run `make mutants` or `make mutants-diff` after touching
that logic.

## Wheels and publishing

Build a single abi3 wheel (`deepdiff_rs-<version>-cp39-abi3-<platform>.whl`,
Python 3.9 or newer, one wheel per platform):

```sh
cd crates/onix-py
maturin build --release
```

Publishing `deepdiff-rs` to PyPI is automated: merging a workspace version
bump to `main` is the release action. `.github/workflows/publish.yml` builds
the wheel matrix (Linux x86_64/aarch64, macOS arm64/x86_64, Windows x64, plus
the sdist) and publishes via PyPI trusted publishing (OIDC, no stored token)
whenever the `Cargo.toml` version isn't already on PyPI; otherwise it's a
no-op. There is no separate tag or release step.

Every workspace crate sets `publish = false`; nothing is published to
crates.io.
