# deepdiff-rs

[![CI](https://img.shields.io/github/actions/workflow/status/ksco92/onix/check.yml?branch=main&label=CI)](https://github.com/ksco92/onix/actions/workflows/check.yml)
[![coverage](https://codecov.io/gh/ksco92/onix/branch/main/graph/badge.svg)](https://codecov.io/gh/ksco92/onix)
[![PyPI](https://img.shields.io/pypi/v/deepdiff-rs.svg)](https://pypi.org/project/deepdiff-rs/)
[![downloads](https://img.shields.io/pypi/dm/deepdiff-rs.svg)](https://pypi.org/project/deepdiff-rs/)
[![license](https://img.shields.io/github/license/ksco92/onix.svg)](https://github.com/ksco92/onix/blob/main/LICENSE)
[![last commit](https://img.shields.io/github/last-commit/ksco92/onix.svg)](https://github.com/ksco92/onix/commits/main)

**onix is a Rust rewrite of Python DeepDiff's core: byte-compatible output, 37-4245x faster, with `ignore_order` support included.** Install it as `deepdiff-rs`, a drop-in `DeepDiff` class for Python, or run the diff engine as the `onix` command-line tool.

`deepdiff-rs` reads live Python objects (or JSON) and produces the exact same report [DeepDiff](https://github.com/seperman/deepdiff) does at `verbose_level=2`, so it slots into code that already parses DeepDiff output while running dramatically faster on large or deeply nested inputs.

Status (December 2026): `deepdiff-rs` 0.x is live on PyPI (Python 3.9+, per [`crates/onix-py/pyproject.toml`](https://github.com/ksco92/onix/blob/main/crates/onix-py/pyproject.toml); wheels for Linux x86_64/aarch64, macOS arm64/x86_64, and Windows x64, plus an sdist). The `onix` CLI builds from source, and nothing is on crates.io yet. Ordered and `ignore_order` diffing are complete, differentially tested against real DeepDiff 9.1.0, and [benchmarked](https://github.com/ksco92/onix/blob/main/perf/RESULTS.md). Because it is 0.x, the API may still change before 1.0; see [Known limitations](#known-limitations) for unimplemented DeepDiff options, unsupported types, and table-diff limits.

## Table of contents

- [Install](#install)
- [Quickstart](#quickstart)
- [Diffing tables](#diffing-tables)
- [Performance](#performance)
- [Reference](#reference)
- [Known limitations](#known-limitations)
- [CLI & Rust](#cli--rust)
- [Contributing](#contributing)
- [License](#license)

## Install

Install the Python package (`deepdiff-rs`, import name `deepdiff_rs`):

```sh
pip install deepdiff-rs
```

With optional `pyarrow` support (needed only for `pyarrow` inputs, `ArrowTable.to_pyarrow()`, or pandas interchange; polars and DuckDB need no extra):

```sh
pip install "deepdiff-rs[arrow]"
```

For the `onix` CLI, source builds (`maturin`), and the `onix-core` Rust crate path dependency, see [CLI & Rust](#cli--rust).

## Quickstart

The `DeepDiff` class on live Python objects:

```python
from deepdiff_rs import DeepDiff

diff = DeepDiff({"a": 1}, {"a": 2})
if diff:
    print(diff.to_json())   # byte-compatible with DeepDiff(...).to_json() at verbose_level=2
    print(diff.to_dict())   # the same report as a native Python dict
```

```
{"values_changed":{"root['a']":{"new_value":2,"old_value":1}}}
{'values_changed': {"root['a']": {'new_value': 2, 'old_value': 1}}}
```

A custom object diffs by its attributes:

```python
from dataclasses import dataclass
from deepdiff_rs import DeepDiff

@dataclass
class Point:
    x: int
    y: int

print(DeepDiff(Point(1, 2), Point(1, 3)).to_json())
```

```
{"values_changed":{"root.y":{"new_value":3,"old_value":2}}}
```

`diff_json`, the fast path when you already have JSON text (it parses, diffs, and serializes in Rust with no Python-object conversion):

```python
from deepdiff_rs import diff_json

print(diff_json('{"a": 1}', '{"a": 2}'))
```

```
{"values_changed":{"root['a']":{"new_value":2,"old_value":1}}}
```

Pass `ignore_order=True` to either entry point to compare lists (and tuples in `DeepDiff`) by value instead of by position.

## Diffing tables

`diff_tables` compares two tables on a required, non-empty list of key columns (passed with keyword-only `key=[...]`). It accepts any object implementing the [Arrow PyCapsule interface](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html) (a pyarrow `Table` or `RecordBatch`, a polars `DataFrame`, or a DuckDB relation) and imports it with no Python round trip.

It reports the schema diff (added, removed, or type-changed columns), the keyed row diff (added, removed, changed, and duplicate-key rows), and the per-cell diff (`cells_changed`: one row per changed cell carrying the key columns, `column`, `old_value`/`new_value`, and `change` in `became_null`/`became_non_null`, `type_changed`, or `value_changed`, ordered by the canonical string rendering of the key columns with nulls first, then left-schema column order; see [`docs/design/row-diff.md`](https://github.com/ksco92/onix/blob/main/docs/design/row-diff.md#per-cell-changes)). `schema_arrow`, `rows_added()`, `rows_removed()`, `cells_changed()`, and `duplicate_keys()` all return an [`ArrowTable`](#reference), and `summary()` counts each outcome.

```python
import pyarrow as pa
from deepdiff_rs import diff_tables

# 9 is a duplicate key
left = pa.table({"id": pa.array([1, 2, 3, 9, 9], pa.int64()), "amount": pa.array([10, 20, 30, 90, 91], pa.int32())})
right = pa.table({"id": pa.array([2, 3, 4], pa.int64()), "amount": pa.array([20, 31, 40], pa.int64()),
                   "note": pa.array(["a", "b", "c"], pa.string())})

diff = diff_tables(left, right, key=["id"])
print(diff.summary(), "added ids:", pa.table(diff.rows_added()).column("id").to_pylist(), "removed ids:", pa.table(diff.rows_removed()).column("id").to_pylist())
print("cells changed:", pa.table(diff.cells_changed()).to_pylist(), "duplicate keys:", pa.table(diff.duplicate_keys()).to_pylist())
```

```
{'columns_added': 1, 'columns_removed': 0, 'columns_type_changed': 1, 'rows_added': 1, 'rows_removed': 1, 'rows_changed': 1, 'duplicate_keys': 1, 'null_keys': 0, 'cells_changed': 1} added ids: [4] removed ids: [1]
cells changed: [{'id': 3, 'column': 'amount', 'old_value': '30', 'new_value': '31', 'change': 'value_changed'}] duplicate keys: [{'id': 9, 'left_count': 2, 'right_count': 0}]
```

A key appearing more than once on either side lands in `duplicate_keys` (`left_count`/`right_count`) and is excluded from added/removed/changed; a null key matches its counterpart and is counted in `null_keys`. Rows compare across the non-key scalar columns present on both sides with onix's value semantics (integers and integral floats within `±2⁵³` fold together, all NaNs compare equal, `1.00` equals `1.0000`, timestamps compare by instant and times/durations by value across units, dictionary-encoded values equal their plain form, and null equals null; see [`docs/design/row-diff.md`](https://github.com/ksco92/onix/blob/main/docs/design/row-diff.md#value-semantics)).

Type comparison uses the full logical Arrow type, normalizing physical encodings that share a logical type (dictionary-encoded string vs. plain string, polars `Utf8View` vs. pyarrow `Utf8`, list variants, and map spellings) so the same table from pyarrow, polars, or DuckDB reports no spurious type changes; nullability is ignored but reported in each record (rules in `normalized_type`/`map_entries`, [`crates/onix-arrow/src/schema.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-arrow/src/schema.rs)). Column names must be unique on each side (`ValueError` otherwise). `pyarrow` is optional (`pip install "deepdiff-rs[arrow]"`): `polars.DataFrame(diff.schema_arrow)` needs no pyarrow, while `.to_pyarrow()` and `pandas.api.interchange.from_dataframe(diff.schema_arrow)` require it (`to_pyarrow()` raises `ImportError` naming the extra when absent). `diff.to_json()` returns the full diff as a single JSON string without pyarrow, polars, or pandas (see [Table-diff memory, temp disk, and Arrow quirks](#table-diff-memory-temp-disk-and-arrow-quirks) for its row cap).

Unlike a hand-rolled join, `diff_tables` reports duplicate and null keys instead of multiplying or dropping them, distinguishes `type_changed` from `value_changed` per cell, renders values by one rule set (`Duration` as an ISO 8601 string, not Python's `str()`), and produces byte-identical output at any thread count.

> **Trade-offs & production notes**
>
> - **Nested non-key columns are skipped silently** during row/cell comparison: they still participate in `schema` diffing, but neither `summary()` nor `schema` flags that their row values were not compared. Nested key columns raise `ValueError`.
> - **No built-in memory or temp-disk cap, plus 312.5 MiB reserved per call:** row-diff memory, anonymous temp-disk spooling (typically RAM-backed `tmpfs` on Linux), and the size-gate peek are uncapped, and every `diff_tables` call unconditionally reserves 312.5 MiB of virtual address space (committed lazily) regardless of depth. See [Depth, runtime worst cases, and address space](#depth-runtime-worst-cases-and-address-space) for the 312.5 MiB reservation, [Table-diff memory, temp disk, and Arrow quirks](#table-diff-memory-temp-disk-and-arrow-quirks), and [`perf/arrow/RESULTS.md`](https://github.com/ksco92/onix/blob/main/perf/arrow/RESULTS.md).
> - **Speed vs. DuckDB and polars:** `diff_tables` trades wall time for the richer diff above (1.81x-3.01x DuckDB and 1.62x-5.24x polars on the ~5 GB parquet pairs; see [Performance](#performance)).
> - **DuckDB and polars quirks:** DuckDB exports `TIMESTAMP WITH TIME ZONE` in the connection's session time zone (run `SET TimeZone='UTC'` for deterministic output), and polars all-null (`Null`-typed) columns fail at Arrow C import with `ValueError` (cast to a concrete type first).

## Performance

The Python bindings against real `deepdiff` on live Python objects (source: [`crates/onix-py/benchmarks/bench_bindings.py`](https://github.com/ksco92/onix/blob/main/crates/onix-py/benchmarks/bench_bindings.py), `deepdiff-rs` 0.12.0, macOS 26.5.1, Apple M5 Max, median of 11 isolated subprocess runs per side, run on 2026-09-23):

| Shape | deepdiff | deepdiff_rs | Speedup |
| --- | --- | --- | --- |
| `ignore_order`, 10k shuffled ints, ~5% mutated (live objects) | 699.68ms | 66.23ms | **10.56x** |
| &nbsp;&nbsp;peak RSS | 401.8 MB | 203.4 MB | **1.98x** |
| &nbsp;&nbsp;CPU seconds | 0.699 s | 0.066 s | **10.56x** |
| Heterogeneous API-payload records, n=20,000 (live objects) | 3486.50ms | 141.42ms | **24.65x** |
| &nbsp;&nbsp;peak RSS | 228.1 MB | 274.6 MB | **0.83x** |
| &nbsp;&nbsp;CPU seconds | 3.484 s | 0.141 s | **24.64x** |
| Typed records (datetime/tuple/set fields), n=10,000 (live objects) | 795.03ms | 46.45ms | **17.11x** |
| &nbsp;&nbsp;peak RSS | 169.8 MB | 175.6 MB | **0.97x** |
| &nbsp;&nbsp;CPU seconds | 0.794 s | 0.046 s | **17.11x** |
| Same typed-records shape, `ignore_order` (live objects) | 60834.60ms | 864.82ms | **70.34x** |
| &nbsp;&nbsp;peak RSS | 225.6 MB | 257.6 MB | **0.88x** |
| &nbsp;&nbsp;CPU seconds | 60.786 s | 0.863 s | **70.47x** |
| Same `ignore_order` shape, via `diff_json` (JSON-string path) | 731.31ms | 74.54ms | **9.81x** |
| &nbsp;&nbsp;peak RSS | 402.3 MB | 203.9 MB | **1.97x** |
| &nbsp;&nbsp;CPU seconds | 0.730 s | 0.074 s | **9.81x** |
| Same API-payload shape, via `diff_json` (JSON-string path) | 5125.41ms | 95.33ms | **53.76x** |
| &nbsp;&nbsp;peak RSS | 249.1 MB | 269.7 MB | **0.92x** |
| &nbsp;&nbsp;CPU seconds | 4.971 s | 0.095 s | **52.22x** |
| Same API-payload shape, both tools reading two JSON files from disk | 4774.33ms | 97.33ms | **49.05x** |
| &nbsp;&nbsp;peak RSS | 249.0 MB | 269.7 MB | **0.92x** |
| &nbsp;&nbsp;CPU seconds | 4.771 s | 0.097 s | **49.12x** |

Arrow table diff on two seeded ~5 GB parquet pairs against counts-only DuckDB and polars baselines (source: [`perf/arrow/RESULTS.md`](https://github.com/ksco92/onix/blob/main/perf/arrow/RESULTS.md), `deepdiff-rs` 0.14.0, 2026-09-24, macOS 26.5.1, Apple M5 Max, 18 threads default, interleaved median of 5 runs):

| Fixture | onix | DuckDB | polars | onix / DuckDB | onix / polars | CPU (onix) | Peak RSS (onix) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| narrow full | 4.402 s | 2.434 s | 2.721 s | 1.81x | 1.62x | 31.65 s | 22059.8 MB |
| wide full | 16.946 s | 5.625 s | 3.234 s | 3.01x | 5.24x | 74.85 s | 28827.7 MB |

At 1M rows, against a polars pipeline that also produces a rendered, ordered per-cell table ([`perf/arrow/RESULTS.md`](https://github.com/ksco92/onix/blob/main/perf/arrow/RESULTS.md#polars-backed-ceiling), `deepdiff-rs` 0.11.1, 2026-09-06, 18 threads), `diff_tables` takes 2.3-3.5x its wall time (narrow 1M: 354.06 ms vs. 155.20 ms; wide 1M: 1.592 s vs. 460.69 ms).

The engine's own diff-only time and peak resident memory against pinned `deepdiff` 9.1.0 (source: [`perf/RESULTS.md`](https://github.com/ksco92/onix/blob/main/perf/RESULTS.md), same machine, 2026-09-05, median over tier-appropriate runs, excluding process startup and JSON parsing on both sides):

| Fixture | onix diff-only (median, min-max) | deepdiff diff-only (median, min-max) | Speedup | onix peak RSS | deepdiff peak RSS | Memory ratio | ≥5x threshold |
|---|---|---|---|---|---|---|---|
| `flat_dict_10k` | 3.154 ms (3.058 ms-3.220 ms) | 141.155 ms (140.606 ms-142.781 ms) | 44.75x | 5.78 MB | 39.29 MB | 6.79x | ✅ |
| `flat_dict_100k` | 38.440 ms (38.000 ms-38.806 ms) | 1.594 s (1.581 s-1.602 s) | 41.47x | 40.57 MB | 110.82 MB | 2.73x | ✅ |
| `flat_dict_1m` | 460.082 ms (454.820 ms-465.133 ms) | 17.061 s (16.926 s-17.162 s) | 37.08x | 478.15 MB | 753.65 MB | 1.58x | ✅ |
| `flat_list_100k` | 82.907 ms (81.131 ms-84.654 ms) | 4.751 s (4.715 s-4.820 s) | 57.31x | 38.17 MB | 154.95 MB | 4.06x | ✅ |
| `nested_uniform_d6_b10` | 207.242 ms (205.249 ms-217.027 ms) | 71.458 s (70.959 s-71.599 s) | 344.80x | 227.41 MB | 868.32 MB | 3.82x | ✅ |
| `api_payloads` | 162.489 ms (159.446 ms-178.736 ms) | 93.764 s (93.687 s-94.474 s) | 577.05x | 270.09 MB | 609.93 MB | 2.26x | ✅ |
| `deep_narrow_d120` | 0.029 ms (0.028 ms-0.030 ms) | 123.650 ms (123.230 ms-125.018 ms) | 4245.55x | 2.15 MB | 41.27 MB | 19.23x | ✅ |
| `startup_trivial` | 0.001 ms (0.001 ms-0.001 ms) | 0.175 ms (0.169 ms-0.183 ms) | 147.75x | 2.15 MB | 32.67 MB | 15.22x | ✅ |
| `ignore_order_10k` | 73.475 ms (71.672 ms-73.940 ms) | 12.976 s (12.900 s-13.005 s) | 176.60x | 60.11 MB | 345.19 MB | 5.74x | ✅ |
| `identical_1m` | 9.254 ms (6.726 ms-9.875 ms) | 15.790 s (15.660 s-15.989 s) | 1706.35x | 315.41 MB | 503.19 MB | 1.60x | ✅ |

Methodology, fairness rules, and reproduction commands live in [`perf/RESULTS.md`](https://github.com/ksco92/onix/blob/main/perf/RESULTS.md), [`perf/arrow/RESULTS.md`](https://github.com/ksco92/onix/blob/main/perf/arrow/RESULTS.md), and [`CONTRIBUTING.md#benchmarking`](https://github.com/ksco92/onix/blob/main/CONTRIBUTING.md#benchmarking).

## Reference

The public Python surface exported by `deepdiff_rs` (see [`crates/onix-py/deepdiff_rs.pyi`](https://github.com/ksco92/onix/blob/main/crates/onix-py/deepdiff_rs.pyi)) is `DeepDiff`, `diff_json`, `diff_tables`, `TableDiff`, `ArrowTable`, `MaxDepthError`, `MAX_DEPTH_CEILING`, and `__version__`.

- **`DeepDiff(t1, t2, ignore_order=False, max_depth=None)`**: diffs two live Python objects of a supported type (`max_depth` defaults to 512; supported types and errors in [Known limitations](#known-limitations)). Exposes `.to_json()`, `.to_dict()`, `bool(diff)` (falsy when there is no difference), and `repr(diff)` only: no dict-style indexing (`diff[...]`), membership (`in`), or `.get()`. `.to_json()` returns the DeepDiff-compatible JSON string at `verbose_level=2`; `.to_dict()` returns the same report as a Python `dict` with `tuple`, `set`, `frozenset`, `datetime`, `date`, `time`, and `timedelta` preserved (custom objects return attribute `dict`s, and `type_changes` entries carry type name strings). `set_item_added`/`set_item_removed` entries are path strings ending in the item itself (`root['a'][2]`, `root['x']`, `root[(1, 2)]`).
- **`diff_json(a, b, ignore_order=False, max_depth=None) -> str`**: parses, diffs, and serializes two JSON strings in Rust, returning the `verbose_level=2` report as a JSON string. Raises `ValueError` on invalid JSON, nesting past the parser's 127-level limit, or `max_depth > MAX_DEPTH_CEILING`.
- **`diff_tables(left, right, *, key, threads=None) -> TableDiff`**: `key` is keyword-only and must be a non-empty `list[str]` (a bare `str` raises `TypeError`). Accepts objects implementing `__arrow_c_stream__` or `__arrow_c_array__` (`TypeError` otherwise). `threads` sets the row diff's worker count (`None` uses available parallelism, `1` runs single-threaded, `< 1` or `> 1024` raises `ValueError`); inputs staying under both 50,000 rows and 64 MiB decoded per side run single-threaded regardless of `threads`. Output is byte-identical at any thread count.
- **`TableDiff`** (frozen):
  - `.schema -> list[dict[str, Any]]`: one dict per changed column with keys `column`, `change` (`"added"`, `"removed"`, or `"type_changed"`), `left_type`, `right_type`, `left_nullable`, and `right_nullable` (the absent side is `None`).
  - `.schema_arrow -> ArrowTable`: the schema diff as an `ArrowTable`.
  - `.summary() -> dict[str, int]`: counts `columns_added`, `columns_removed`, `columns_type_changed`, `rows_added`, `rows_removed`, `rows_changed`, `duplicate_keys`, `null_keys`, and `cells_changed`.
  - `.rows_added() -> ArrowTable`, `.rows_removed() -> ArrowTable`, `.cells_changed() -> ArrowTable`, and `.duplicate_keys() -> ArrowTable`: all return `ArrowTable`. `cells_changed()` has the key columns, `column`, `old_value`, `new_value` (canonical string renderings, null for null), and `change` (`"value_changed"`, `"type_changed"`, `"became_null"`, or `"became_non_null"`). `duplicate_keys()` has the key columns, `left_count`, and `right_count`.
  - `.to_json() -> str`: full diff (schema, summary, and row-level arrays) as a JSON string (row cap in [Table-diff memory, temp disk, and Arrow quirks](#table-diff-memory-temp-disk-and-arrow-quirks)).
- **`ArrowTable`** (frozen): returned by `TableDiff.schema_arrow`, `.rows_added()`, `.rows_removed()`, `.cells_changed()`, and `.duplicate_keys()`. Exposes:
  - `__arrow_c_stream__(requested_schema=None)`: Arrow C stream `PyCapsule` (one record batch) for zero-copy hand-off to pyarrow, polars, or pandas (pandas still needs pyarrow installed); an invalid `requested_schema` raises `ValueError`.
  - `__arrow_c_schema__()`: Arrow C schema `PyCapsule`.
  - `.to_pyarrow() -> pyarrow.Table`: requires `pyarrow` (`pip install "deepdiff-rs[arrow]"`); raises `ImportError` naming the extra when absent.
  - `len(table)` (`__len__`): row count; `repr(table)`: `ArrowTable(<rows> rows x <columns> columns)`.
- **`MaxDepthError(ValueError)`** and **`MAX_DEPTH_CEILING`** (`20,000`): `MaxDepthError` is raised when diffing exceeds `max_depth` (or when a `diff_tables` column type nests deeper than 128, `MAX_NESTING_DEPTH` in `onix-arrow`). Requesting `max_depth > MAX_DEPTH_CEILING` raises `ValueError` before any diffing.
- **`__version__`**: `str` matching the installed `deepdiff-rs` distribution version.
- **GIL behavior**: `DeepDiff` conversion, `DeepDiff.to_dict()`, and `diff_json` JSON parsing hold the GIL. `DeepDiff` and `diff_json` diffing and `to_json()` hold the GIL for inputs and reports up to 32 levels deep (`MAX_INLINE_DEPTH` in [`crates/onix-py/src/guard.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-py/src/guard.rs)); past depth 32 (or when `DeepDiff` reruns for a deferred class attribute or cycle token), work runs on a dedicated worker thread with the GIL released, re-acquiring it only if a `DeepDiff` token needs resolution. `diff_tables` holds the GIL while validating arguments, importing Python inputs (including spooling one-shot streams to temp disk), and constructing exceptions, and releases the GIL during the diff and `schema_arrow` build (see [`crates/onix-py/src/arrow.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-py/src/arrow.rs)).

CLI flags and exit codes are in [CLI & Rust](#cli--rust).

## Known limitations

### Missing DeepDiff features and unsupported types

- **Unimplemented DeepDiff options**: `exclude_paths`, `significant_digits`, custom operators, `verbose_level != 2`, delta/patch, `truncate_datetime`, and `max_passes`/`max_diffs`.
- **Supported value types**: `None`, `bool`, `int`, `float` (`NaN`/`Infinity`/`-Infinity` included), `str`, `dict`, `list`, `tuple`, `set`, `frozenset`, `datetime.datetime`, `datetime.date`, `datetime.time`, `datetime.timedelta`, and custom objects (diffed by attributes, including `Enum` by `name`/`value`). A `set`/`frozenset` member cannot be or transitively contain a `list`, `dict`, `set`, or a hashable subclass of those (`TypeError`, matching Python). A `tzinfo` whose `utcoffset()` is not a whole number of seconds raises `ValueError`.
- **Unsupported types (`TypeError`)**: `bytes`, `bytearray`, `memoryview`, `range`, generators or other iterables (`deque`, `array.array`, any `__iter__` object), `complex`, `Decimal`, `Fraction`, `numpy` scalars, `uuid`, `ipaddress`, class objects, modules, bare `object()`, `pydantic` `BaseModel`, non-`dict` `Mapping`, `re.Pattern` pairs with named groups (`mappingproxy` at `groupindex`), and `@property` getters raising `AttributeError` or unset slots beside `__dict__` (DeepDiff's `unprocessed` category is unimplemented). Such a value raises `TypeError` at the root; below the root it equals only the same object (`t1 is t2`) and raises `TypeError` naming its path wherever a report must show it. See [`tests/golden/README.md`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#types-deepdiff-routes-to-a-handler-onix-lacks), [Pydantic models](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#pydantic-models), [Refused mappings](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#refused-mappings), and [A property that raises](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#a-property-that-raises).
- **Subclasses and `dict` keys**: subclasses of `dict`, `list`, `tuple`, `set`, `frozenset`, `datetime`, `date`, `time`, and `timedelta` (including `namedtuple` and pandas `Timestamp`) compare as their base type and report their class name in `type_changes`, with three exceptions: a calendar subclass in a set compares as its base with no `type_changes` (matching DeepDiff); a `tuple`/`frozenset` subclass (including `namedtuple`) raises `TypeError` as a set member; and `namedtuple` diffs positionally instead of by field. Accepted `dict` keys are `str`, `None`, `bool`, `int`, `float`, `datetime`, `date`, flat `tuple`s of those, and `tuple`/`datetime`/`date` subclasses (including `namedtuple`); any other key, including a nested `tuple`, raises `TypeError` naming the key's type and path. See [`tests/golden/README.md`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#subclasses) and [`namedtuple` positional diff](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#namedtuple-positional-diff).
- **`to_dict()` differences**: `type_changes` entries carry type *names* instead of class objects ([`tests/golden/README.md`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#to_dict-type-names)), and custom objects come back as attribute `dict`s instead of the original instances ([`tests/golden/README.md`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#to_dict-returns-attribute-dicts-not-the-original-objects)).

### Value-model and compatibility nuances

- **Dict keys and path rendering**: `1`/`1.0`/`True` match as the same key. A `tuple`/`datetime`/`date` subclass key with overridden `__eq__`/`__hash__` matches structurally by base type ([`subclass-dict-keys`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#subclass-dict-keys)), and a `datetime`/`date` subclass key path renders deterministically instead of collapsing to `None` ([`datetimedate-subclass-dict-key`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#datetimedate-subclass-dict-key)). Non-`str` keys render via `repr()`, except `tuple` keys split one bracket group per element (`root[1][2]`), with deterministic output for empty-tuple and non-finite-float keys ([`empty-tuple-dict-key`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#empty-tuple-dict-key), [`non-finite-float-dict-key`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#non-finite-float-dict-key)). Nested dict `bool`/`None`/`int`/`float` keys stringify like `json.dumps`, while `datetime`/`date`/`tuple` keys render via `repr()` where DeepDiff's `to_json()` raises `TypeError` ([`nested-non-str-dict-key-in-to_json`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#nested-non-str-dict-key-in-to_json)). Path-rendering collisions keep alphabetical key order instead of insertion order ([`path-rendering-collision-survivor`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#path-rendering-collision-survivor)).
- **Numbers and strings**: Python-path `int` values keep exact precision; under `ignore_order`, integers past `f64::MAX` (`~2**1024`) report deterministically where DeepDiff raises `OverflowError` ([`integer-beyond-f64max`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#integer-beyond-f64max)). In `diff_json` and the CLI, integers past `i64`/`u64` parse as the nearest `float`, so values differing only past that range diff to `{}` ([#92](https://github.com/ksco92/onix/issues/92)). Ordered list-LCS numeric equality is exact only within `2^53` ([`list-lcs-253-limit`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#list-lcs-253-limit)). Non-finite floats follow Python equality and `DeepHash` matching except where object identity differs outside shared custom objects ([`non-finite-floats-where-onix-differs`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#non-finite-floats-where-onix-differs)). Lone surrogates compare and escape like Python and hash deterministically instead of crashing DeepDiff with `UnicodeEncodeError` ([`lone-surrogate-hashing`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#lone-surrogate-hashing)); `str` escaping in tuple/frozenset set items targets Unicode 16.0.0, so older Pythons differ on newer code points ([`pinned-versions`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#pinned-versions)).
- **Datetimes, times, and timedeltas**: datetimes compare by instant (naive as UTC); changed pairs normalize to UTC while other categories keep raw values. `date`, `time`, and `timedelta` serialize in `to_json()` as JSON supersets ([`json-supersets`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#json-supersets)); `time` and `timedelta` never normalize, and naive `time` never equals aware `time`. `zoneinfo`/`pytz` tzinfos round-trip from `to_dict()` as fixed-offset `datetime.timezone` ([`normalized-versus-raw-datetimes`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#normalized-versus-raw-datetimes)); naive and aware datetimes at one instant remain two set members ([`set-iteration-order-where-onix-differs`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#set-iteration-order-where-onix-differs)); `ignore_order` ranks naive datetimes in UTC instead of local timezone ([`naive-datetime-pairing-and-the-process-timezone`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#naive-datetime-pairing-and-the-process-timezone)); UTC years outside `1..=9999` raise `ValueError` only when compared ([`datetime-outside-year-19999`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#datetime-outside-year-19999)); under `ignore_order`, `time` hashes by whole seconds-of-day (dropping microsecond and offset), matching DeepDiff's quirk ([`reproduced-quirks`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#reproduced-quirks)).
- **Sets**: set entry order, equality-class winner, set-vs-sequence matching, and tuple/frozenset member matching (positional/membership) are deterministic instead of hash-order-dependent; `frozenset` values serialize in `to_json()` as a superset ([`set-iteration-order-where-onix-differs`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#set-iteration-order-where-onix-differs), [`json-supersets`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#json-supersets)).
- **Custom objects**: identical objects (`t1 is t2`) are skipped, class attributes convert only when shadowed and are omitted from whole-object renders, and first-side cycles report nothing while second-side-only cycles compare as the target object ([`a-recursive-object`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#a-recursive-object)). Three attribute-view divergences (`ignore_order` hashing, whole-object rendering, and `to_dict()`) are tracked in [#99](https://github.com/ksco92/onix/issues/99) ([`custom-objects-where-onix-differs`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md#custom-objects-where-onix-differs)).
- **Full compatibility catalog**: output is byte-identical to DeepDiff except for the divergences above and those cataloged in [`tests/golden/README.md`](https://github.com/ksco92/onix/blob/main/tests/golden/README.md).

### Depth, runtime worst cases, and address space

- **Depth bounds and virtual address space**: default `max_depth` is 512, ceiling `MAX_DEPTH_CEILING` is 20,000; deeper input raises `MaxDepthError` (a deeply nested class attribute or cycle target can also trip it under `ignore_order`, see [`docs/design/ignore-order.md`](https://github.com/ksco92/onix/blob/main/docs/design/ignore-order.md#distance-memo)). Past depth 32, `DeepDiff`/`diff_json` run on a worker thread reserving `max(max_depth * 8,192 * 2, 512 KiB)` of virtual address space (committed lazily, resident memory unaffected): 8 MiB at default `max_depth`, 312.5 MiB at ceiling (constants in [`crates/onix-py/src/guard.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-py/src/guard.rs), frame cost in [`crates/onix-core/examples/stack_frame_cost.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-core/examples/stack_frame_cost.rs)). Every `diff_tables` call reserves 312.5 MiB unconditionally because Arrow import recurses before depth is known. Concurrent calls each reserve their own; hitting `RLIMIT_AS`, strict overcommit, or low RAM plus swap raises `RuntimeError`.
- **JSON parser depth limit**: `diff_json` and the CLI refuse more than 127 nested arrays or objects (`ValueError` from `diff_json`, exit code 2 from the CLI) regardless of `max_depth` (see [`docs/design/value-model.md`](https://github.com/ksco92/onix/blob/main/docs/design/value-model.md)).
- **`ignore_order` runtime and memory**: pairing is `O(N^2)` in unpaired elements per side and `O(D)` in depth for unbranched chains or bounded-diff combs without opaque tokens (deferred class attributes, unconvertible values below the root, or failed-conversion objects) or cycle tokens (`O(D^2)` report size and time when differing entries appear at every level; under the token fallback, `O(D^2)` for bounded-diff shapes and up to `O(D^3)` with differing entries at every level), with no `max_passes`/`max_diffs` cutoff; bound untrusted input size and depth yourself (see [`docs/design/ignore-order.md`](https://github.com/ksco92/onix/blob/main/docs/design/ignore-order.md#bounds)).
- **Multi-line string diff**: `values_changed` on two multi-line strings runs a `difflib`-style `O(N*M)` line diff with no opt-out (~35 s for a heavily edited 1 MB string, quadratic); bound untrusted string sizes yourself (see [`crates/onix-core/src/unified_diff.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-core/src/unified_diff.rs)).
- **Ordered scalar sequences**: `list`/`tuple` of scalars runs a `difflib`-style `O(N*M)` matcher with autojunk disabled for DeepDiff parity (~620 s for two 8,000-element lists of two repeated values with every other element changed, growing faster than quadratic); bound untrusted sequence lengths yourself (see [`crates/onix-core/src/lcs.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-core/src/lcs.rs)).

### Table-diff memory, temp disk, and Arrow quirks

- **Arrow-interchange and library quirks**: column names with an embedded NUL byte (`\0`) truncate at the NUL through the C Data Interface; a list of structs named `key`/`value` with a nullable key is indistinguishable from a map (`map_entries` in [`crates/onix-arrow/src/schema.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-arrow/src/schema.rs)); polars all-null (`Null`-typed) columns fail at Arrow C import with `ValueError` (`the datatype "Null" doesn't expect buffer at index 0`), so cast them to a concrete type first (pyarrow all-`None` works); DuckDB exports `TIMESTAMP WITH TIME ZONE` in the connection's session time zone (run `SET TimeZone='UTC'` for deterministic results).
- **Schema nesting limit**: `diff_tables` refuses columns whose Arrow type nests deeper than `MAX_NESTING_DEPTH` (128) with `MaxDepthError`. Importing a schema nested thousands of levels deep is still slow (Arrow C Data Interface cost).
- **Supported, skipped, and refused column types**: hashed scalar types are null, booleans, all integer/float/decimal widths, strings and binary in every encoding, timestamps, dates, times, durations, intervals, and dictionaries of these; run-end encoded columns and type-and-unit combinations Arrow cannot build raise `ValueError`. Nested non-key columns participate in schema diffing but are skipped silently during row/cell comparison; nested key columns raise `ValueError` (`is_hashable` and `is_nested` in [`crates/onix-arrow/src/row_diff.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-arrow/src/row_diff.rs)). A key column whose type changes across sides after normalization raises `ValueError`. Lossless type changes (`Int32` to `Int64`, timestamp unit at the same instant) hash equal and appear in `schema` only, not `rows_changed` or `cells_changed`.
- **`TableDiff.to_json()` row cap**: the one member with a built-in cap (`ValueError` past 10,000 combined rows across `rows_added`, `rows_removed`, `cells_changed`, and `duplicate_keys`; [`crates/onix-arrow/src/json_rows.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-arrow/src/json_rows.rs)). The cap bounds row count only, not column count or cell width, so wide or large cells under the cap can still be large; use the Arrow-returning accessors instead.
- **Row-diff memory and temp disk** (wall time is `N·log N` across workers): on the streaming/spilled parallel path, the cell pass is both sides' spilled rows × column width, plus the rendered output, 2x `cells_changed` (a per-cell term of changed cells × cell width), and also copies each column whose two sides share a type once per partition, aligned for comparison (changed rows ÷ partitions × that column's width; byte-view columns are compared as their spilled large-offset type, so they copy in full). When both inputs are already-resident tables with uniform `u32`-addressable batches and no dictionary-encoded common value columns, the parallel resident path skips changed-row spills and per-partition aligned copies, comparing matching-type columns (including `Utf8View`/`BinaryView`) directly via compact `(batch, row)` indices while holding materialized changed-row keys and `2x cells_changed` rendered output. Kept rows pin their input batch, per side: on the sequential and parallel resident paths the whole batch when over half is kept (its view data otherwise); on the streaming/spilled parallel path the same half-threshold is checked per 32,768-row chunk, so keeping over half a chunk pins the underlying producer batch until concatenation. The size gate peeks up to 50,000 rows or 64 MiB decoded per side, holding one whole producer batch per side beyond it.

| Term | Shape | Threads | Figure |
| --- | --- | --- | --- |
| Hash: 32 B per row per side (left only in parallel) | `linear`, 8M / 37M rows/side | 1 / 18 | 600 / 618 MB at 8M; 2.7 / 2.5 GB at 37M |
| Duplicate-key report | `dup`, 200k rows/side, 16 B / 1 KB keys | 18 | 39 MB / 0.83 GB |
| Cell pass, output-dominated | `wide`, 200k rows/side, 1 KB cell, every row changed | 2 / 18 / 64 | 1.45 / 0.96 / 1.25 GB |
| Cell pass, output-dominated | `wide`, 1M rows/side, 1 KB cell, every row changed | 18 | about 4.8 GB (4.79 to 4.86 GB, 0.14.0) |
| Cell pass, spill-dominated | `manycols`, 150k rows/side, eight 512 B columns, one differing | 2 / 18 / 64 | 2.39 / 1.56 / 1.96 GB |
| Cell pass, aligned copy | `int64diff`, 500k changed rows/side, three equal 1 KB columns (`Utf8View`, `BinaryView`, `Utf8`), only an `Int64` differing | 2 / 18 | 6.24 / 2.84 GB |
| Right-side duplicate keys | 500k right keys the left holds once, repeated in a later batch (`duprightonce`), 1M rows/side, 2 KB of value columns | 18 | +952 MB (whole-process peak 2.32 GB) |
| Right-only keys | per 1M keys the left lacks, 8 B `int64` keys (the entry is 32 B at any key width) | 18 | +85 MB |
| Kept rows pinned | 100 removed rows over a 1M-row side, two 1 KB `Utf8View` columns | 1 / 18 | ~2.0 GB |
| Size-gate peek | 49,999 rows/side, 8 KB cells; 100-row batches, then one whole-side batch | 1 / 18 | 12 / 65 MB; ~1.6 GB / 1.2 GB |
| Temp disk, repeated right keys | per 500k right keys the left holds once that a later batch repeats (one spilled row each), 2 KB of value columns, 1M rows/side | 2 / 64 | 1.03 GB |
| Temp disk, every spool resident at once | `wide` full (16,875,000 rows/side, 34 non-key columns, ~5 GB/side; 12.26 GB input spool + 11.51 GB changed-row spill) | 2 / 18 / 64 | ~23.8 GB |
| Whole-process peak | `wide` full (16,875,000 rows/side, 34 non-key columns, ~5 GB/side) | 2 / 18 / 64 | 39.8 / 28.8 / 31.4 GB |

- **Temp disk**: one-shot streams (`pyarrow.RecordBatchReader`, DuckDB relations, custom `__arrow_c_stream__` iterators) spool to anonymous files (`tempfile`: unlinked, mode 0600, no name); already-resident in-memory tables (`ArrowTable`, `__arrow_c_array__`-only inputs, and exact `pyarrow.Table`, `pyarrow.RecordBatch`, `polars.DataFrame`, or `pandas.DataFrame` — not subclasses) stay in memory zero-copy without an input spool. Pairs of already-resident tables with uniform `u32`-addressable batches and no dictionary-encoded common value columns use no temp disk at all on the parallel path. On the streaming/spilled parallel path (including resident inputs with dictionary-encoded common value columns or layouts past `u32`), changed rows spill to anonymous per-partition files, byte-view columns cast to a large-offset type (`i32` caps at ~2 GB) and dictionaries decoded, independent of the partition count (whole-process peak RSS for `wide` full at 64 threads is about 97 GB spilled undecoded on `deepdiff-rs` 0.11.1, vs. 31.4 GB decoded on 0.13.0), plus one row per right key the left holds once that a later batch repeats. All files stay resident until the cell pass ends; on Linux the spill may be a RAM-backed `tmpfs`. A full temp filesystem raises `ValueError` naming `TMPDIR`.
- **No built-in cap**: none of the row-diff memory, temp-disk, or size-gate-peek costs in this subsection has a built-in cap. Bound: row count; changed fraction; right-side duplicate keys (on the streaming/spilled parallel path, one full-width row per repeated key, spilled or held; on the resident parallel path, only `u64` counts/offsets until duplicate keys are materialized); column widths (key-column width for duplicate-heavy data; on the streaming/spilled cell pass, total width of all common value columns, since every one spills in full per changed row whether it changed or not, plus rendered changed cells; any column's width for the size-gate peek, which buffers decoded cells whether or not they change); the producer's batch size; and the thread count (per-partition terms are lowest at 18 threads, the default, and higher at 2, where two partitions each hold half the rows, and at 64; fewer partitions enlarge the aligned copy on the streaming/spilled path, shown in the table's 2 / 18 / 64 rows).
- **Source of figures**: synthetic RSS rows and the repeated-right-key temp-disk spill (`duprightonce`) come from [`crates/onix-arrow/examples/row_diff_rss.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-arrow/examples/row_diff_rss.rs) (`deepdiff-rs` 0.13.0, with `wide` 1M on 0.14.0 and `int64diff` on 0.17.0; macOS, Apple M-series, 2026-09-24; `int64diff`: 2026-10-08), while the `wide` full whole-process peak and all-spools temp-disk rows were measured on the parquet fixture pair through the Python bindings and input spool (0.13.0, pre-zero-spool; both the input-spool share and the changed-row spill share now apply only on the streaming/spilled path, not when both sides are eligible resident tables). Shapes, run counts, and the `duprightonce` spill are in [`perf/arrow/RESULTS.md`](https://github.com/ksco92/onix/blob/main/perf/arrow/RESULTS.md#peak-rss-by-shape), [column-wise compare](https://github.com/ksco92/onix/blob/main/perf/arrow/RESULTS.md#column-wise-compare-peak-rss) (`wide` 1M, `int64diff`), and [size-gate peek](https://github.com/ksco92/onix/blob/main/perf/arrow/RESULTS.md#size-gate-peek), with `wide` full spill sizes and undecoded-vs-decoded comparisons in [disk usage](https://github.com/ksco92/onix/blob/main/perf/arrow/RESULTS.md#disk-usage); reproduction commands are in `row_diff_rss.rs`, column-wise compare (`int64diff`), and size-gate peek; implementation in [`crates/onix-arrow/src/row_diff.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-arrow/src/row_diff.rs), [`crates/onix-arrow/src/resident.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-arrow/src/resident.rs), and [`crates/onix-arrow/src/resident_cells.rs`](https://github.com/ksco92/onix/blob/main/crates/onix-arrow/src/resident_cells.rs).

## CLI & Rust

Install the `onix` binary from a clean clone:

```sh
cargo install --path crates/onix-cli
```

Build the Python bindings from source (`make python-test` or `maturin develop --release` in `crates/onix-py`; toolchain steps in [`CONTRIBUTING.md#setup-from-scratch`](https://github.com/ksco92/onix/blob/main/CONTRIBUTING.md#setup-from-scratch) and [`#python-bindings`](https://github.com/ksco92/onix/blob/main/CONTRIBUTING.md#python-bindings)).

Use `onix-core` as a path dependency only (every workspace crate sets `publish = false`):

```toml
[dependencies]
onix-core = { path = "crates/onix-core" }
```

Diff two JSON files with the CLI (compact JSON to stdout, `{}` for no differences):

```sh
echo '{"a": 1}' > left.json
echo '{"a": 2}' > right.json
onix diff left.json right.json
```

```
{"values_changed":{"root['a']":{"new_value":2,"old_value":1}}}
```

Usage: `onix diff <a.json> <b.json> [--max-depth N] [--ignore-order] [--timing]`

- `--max-depth N` overrides the recursion-depth bound (default: `ONIX_MAX_DEPTH` if set and parseable, else 512).
- `--ignore-order` compares every list by hash-based matching instead of by position.
- `--timing` prints one line of JSON (`{"parse_ns": N, "diff_ns": N}`) to stderr.

Exit codes:

| Code | Meaning |
| --- | --- |
| `0` | Diff computed successfully (whether or not the report is empty; differences are in stdout JSON). |
| `1` | Usage error (missing/unknown subcommand, wrong argument count, unknown flag, non-numeric `--max-depth`); details go to stderr. |
| `2` | I/O error (e.g. a missing input file), JSON-parse error on either input, or an input value the engine cannot compare. |
| `3` | `max_depth` exceeded; the path that tripped the bound goes to stderr. |

## Contributing

Issues and pull requests are welcome. Open an issue to report a bug, a DeepDiff divergence (include both inputs and the report each engine produces), or a question. Source setup, repository layout, quality checks, the golden corpus, benchmarking, mutation testing, and publishing are in [`CONTRIBUTING.md`](https://github.com/ksco92/onix/blob/main/CONTRIBUTING.md).

## License

MIT: see [LICENSE](https://github.com/ksco92/onix/blob/main/LICENSE).

onix reimplements algorithms from CPython's `difflib` (PSF License) and reproduces the behavior of DeepDiff (MIT); their notices and license texts are in [THIRD-PARTY-NOTICES.md](https://github.com/ksco92/onix/blob/main/THIRD-PARTY-NOTICES.md).
