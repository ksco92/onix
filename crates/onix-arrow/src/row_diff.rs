//! Keyed row diff: which rows were added, removed, or changed between two tables, matched
//! by a required primary key, in memory proportional to the row count rather than the data
//! size. See `docs/design/row-diff.md` for the algorithm, hashing, and value-semantics detail.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::File;
use std::hash::Hasher;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex, PoisonError};

use siphasher::sip128::{Hasher128, SipHasher13};

use arrow_array::builder::StringBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type,
    DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType, DurationSecondType,
    Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
    IntervalDayTimeType, IntervalMonthDayNanoType, IntervalYearMonthType, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, RecordBatchReader,
    StringArray, UInt32Array,
};
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder, Buffer, NullBuffer, i256};
use arrow_cast::display::{ArrayFormatter, FormatOptions};
use arrow_schema::{ArrowError, DataType, Field, IntervalUnit, Schema, SchemaRef, TimeUnit};

/// Runs `$body` as a profiled pass named `$label` under the `profile` feature,
/// where the pass boundary is where the profiler reads wall time and peak RSS;
/// expands to `$body` unchanged otherwise, so the un-instrumented build adds no
/// lines.
#[cfg(feature = "profile")]
macro_rules! pass {
    ($label:expr, $body:expr) => {{
        let __guard = $crate::profile::enter($label);
        let __result = $body;
        drop(__guard);
        __result
    }};
}

#[cfg(not(feature = "profile"))]
macro_rules! pass {
    ($label:expr, $body:expr) => {
        $body
    };
}

/// Adds `$body`'s wall time to the additive profile sub-cost named `$label`
/// under the `profile` feature (for a cost that interleaves with others inside
/// one pass, so it cannot be its own [`pass!`]); expands to `$body` otherwise.
#[cfg(feature = "profile")]
macro_rules! accum {
    ($label:expr, $body:expr) => {{
        let __start = std::time::Instant::now();
        let __result = $body;
        $crate::profile::accumulate($label, __start.elapsed());
        __result
    }};
}

#[cfg(not(feature = "profile"))]
macro_rules! accum {
    ($label:expr, $body:expr) => {
        $body
    };
}

/// A re-openable source of one table's record batches.
/// The diff opens it once per pass.
pub trait TableInput {
    /// The table's schema, without opening a reader.
    fn schema(&self) -> SchemaRef;

    /// A fresh reader over the whole table, opened once by each pass that reads
    /// this side: up to three times per diff.
    ///
    /// # Errors
    ///
    /// [`TableDiffError::Read`] if a reader cannot be opened.
    fn open(&self) -> Result<Box<dyn RecordBatchReader + Send>, TableDiffError>;
}

/// A [`TableInput`] backed by record batches already in memory, re-openable by
/// cloning the (cheap, `Arc`-backed) batch handles.
#[derive(Debug, Clone)]
pub struct MemoryInput {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
}

impl MemoryInput {
    /// Wraps a schema and its batches as a re-openable input.
    #[must_use]
    pub fn new(schema: SchemaRef, batches: Vec<RecordBatch>) -> Self {
        Self { schema, batches }
    }
}

impl TableInput for MemoryInput {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn open(&self) -> Result<Box<dyn RecordBatchReader + Send>, TableDiffError> {
        let batches: Vec<Result<RecordBatch, ArrowError>> =
            self.batches.iter().cloned().map(Ok).collect();
        Ok(Box::new(arrow_array::RecordBatchIterator::new(
            batches.into_iter(),
            self.schema.clone(),
        )))
    }
}

use crate::error::TableDiffError;

/// Mirrors onix-core's `MAX_EXACT_F64_INT` in lcs.rs; change both.
const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0;

/// Domain-separation tag mixed into a key-column hash, so a key hash and a row
/// hash of the same bytes cannot collide.
const DOMAIN_KEY: u8 = 1;
/// Domain-separation tag mixed into a non-key-column (row) hash.
const DOMAIN_ROW: u8 = 2;
/// Domain-separation tag mixed into a single-cell hash, used by the per-cell
/// diff to decide whether one column's value differs between two matched rows.
const DOMAIN_CELL: u8 = 3;

/// The `change` label for a cell whose value differs.
const CHANGE_VALUE: &str = "value_changed";
/// The `change` label for a cell non-null on the left and null on the right.
const CHANGE_BECAME_NULL: &str = "became_null";
/// The `change` label for a cell null on the left and non-null on the right.
const CHANGE_BECAME_NON_NULL: &str = "became_non_null";
/// The `change` label for a cell whose value domain differs between the sides.
/// See [`value_domain`].
const CHANGE_TYPE: &str = "type_changed";

// Per-cell type tags, written before the value so two values of different kinds
// (a string `"1"` and an integer `1`) never hash equal.
const TAG_NULL: u8 = 0;
const TAG_INT: u8 = 1;
const TAG_FLOAT: u8 = 2;
const TAG_DECIMAL: u8 = 3;
const TAG_STR: u8 = 4;
const TAG_BIN: u8 = 5;
const TAG_TS: u8 = 6;
const TAG_DATE: u8 = 7;
const TAG_TIME: u8 = 8;
const TAG_DURATION: u8 = 9;
const TAG_INTERVAL: u8 = 10;

/// The per-diff SipHash-1-3 key (`k0`, `k1`), 16 bytes of OS randomness. Both
/// sides of one diff share it so their hashes are comparable; a different diff
/// draws a fresh key, so a chosen input cannot precompute collisions.
struct RowHasher {
    k0: u64,
    k1: u64,
}

impl RowHasher {
    /// Draws a fresh random key for this diff from the OS CSPRNG.
    ///
    /// # Errors
    ///
    /// [`TableDiffError::Read`] if the OS random source is unavailable.
    fn new() -> Result<Self, TableDiffError> {
        // Draw each half into its own fixed-size array, so there is no fallible
        // slice-to-array conversion to discard and no way to end up with a
        // zeroed key half.
        let mut k0 = [0u8; 8];
        let mut k1 = [0u8; 8];
        getrandom::fill(&mut k0).map_err(random_key_error)?;
        getrandom::fill(&mut k1).map_err(random_key_error)?;
        Ok(Self {
            k0: u64::from_le_bytes(k0),
            k1: u64::from_le_bytes(k1),
        })
    }

    /// A fresh keyed hasher primed with this diff's key and the domain tag, so a
    /// key hash and a row hash of the same cells cannot collide.
    fn start(&self, domain: u8) -> CellHasher {
        let mut sip = SipHasher13::new_with_keys(self.k0, self.k1);
        sip.write(&[domain]);
        CellHasher(sip)
    }
}

/// One row's keyed 128-bit hash in progress. Values are written little-endian so
/// the byte stream is stable within a run.
struct CellHasher(SipHasher13);

impl CellHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.0.write(bytes);
    }

    fn tag(&mut self, tag: u8) {
        self.write(&[tag]);
    }

    fn write_i128(&mut self, value: i128) {
        self.write(&value.to_le_bytes());
    }

    fn write_i64(&mut self, value: i64) {
        self.write(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.write(&value.to_le_bytes());
    }

    fn finish(self) -> u128 {
        self.0.finish128().as_u128()
    }
}

/// The row-level result of a table diff.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RowDiff {
    /// Rows present only on the right, in the right table's schema.
    pub(crate) rows_added: RecordBatch,
    /// Rows present only on the left, in the left table's schema.
    pub(crate) rows_removed: RecordBatch,
    /// One row per key appearing more than once on either side: the key
    /// columns, then `left_count` and `right_count`.
    pub(crate) duplicate_keys: RecordBatch,
    /// Long-format per-cell changes for the changed rows: the key columns, then
    /// `column`, `old_value`, `new_value` (canonical string renderings), and
    /// `change`. See [`diff_cells`].
    pub(crate) cells_changed: RecordBatch,
    /// Counts derived from the classification.
    pub(crate) counts: RowCounts,
}

/// Counts of each row-level outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowCounts {
    pub(crate) rows_added: usize,
    pub(crate) rows_removed: usize,
    pub(crate) rows_changed: usize,
    pub(crate) duplicate_keys: usize,
    pub(crate) null_keys: usize,
    /// Total number of changed cell records across all changed rows (the row
    /// count of `cells_changed`).
    pub(crate) cells_changed: usize,
}

/// Turns an Arrow error from the streaming machinery into a
/// [`TableDiffError`].
fn read_error(error: &ArrowError) -> TableDiffError {
    TableDiffError::Read {
        message: error.to_string(),
    }
}

/// Turns an OS-randomness failure (drawing the per-diff hash key) into a
/// [`TableDiffError`].
fn random_key_error(error: getrandom::Error) -> TableDiffError {
    TableDiffError::Read {
        message: format!("could not obtain a random hash key from the OS: {error}"),
    }
}

/// The column indices, on one side, of the key columns (in the caller's key
/// order) and the common non-key columns (sorted by name so both sides agree).
struct SideColumns {
    key: Vec<usize>,
    value: Vec<usize>,
}

/// Resolves, for one schema, the key columns in the caller's order and the
/// common non-key columns (present on both sides) in sorted-name order.
fn side_columns(schema: &Schema, key: &[String], common_values: &[String]) -> SideColumns {
    let key = key
        .iter()
        .filter_map(|name| schema.index_of(name).ok())
        .collect();
    let value = common_values
        .iter()
        .filter_map(|name| schema.index_of(name).ok())
        .collect();
    SideColumns { key, value }
}

/// The non-key columns present on both schemas and nested on neither, sorted by
/// name so both sides agree on the hashing order. A column on one side only is a
/// schema change, never a cell change.
fn common_value_columns(left: &Schema, right: &Schema, key: &[String]) -> Vec<String> {
    let mut names: Vec<String> = left
        .fields()
        .iter()
        .filter(|field| {
            let name = field.name().as_str();
            !key.iter().any(|k| k == name)
                && !is_nested(field.data_type())
                && right
                    .field_with_name(name)
                    .is_ok_and(|right_field| !is_nested(right_field.data_type()))
        })
        .map(|field| field.name().clone())
        .collect();
    names.sort();
    names
}

/// Refuses, up front, every key column and every non-nested non-key column that
/// [`is_hashable`] rejects; a nested non-key column is skipped. Running before any
/// batch is built keeps `RecordBatch::new_empty` from panicking on an invalid type.
fn reject_unhashable_columns(schema: &Schema, key: &[String]) -> Result<(), TableDiffError> {
    for field in schema.fields() {
        if is_hashable(field.data_type()) {
            continue;
        }
        let is_key = key.iter().any(|k| k == field.name());
        if is_key || !is_nested(field.data_type()) {
            return Err(TableDiffError::UnsupportedRowType {
                column: field.name().clone(),
                data_type: field.data_type().to_string(),
            });
        }
    }

    Ok(())
}

/// Whether a type is a nested (container) type — the types the row diff is out
/// of scope for, skipped when non-key and refused when key. A `Dictionary` is
/// *not* nested: it is a scalar encoding, decoded before hashing.
fn is_nested(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::List(_)
            | DataType::LargeList(_)
            | DataType::ListView(_)
            | DataType::LargeListView(_)
            | DataType::FixedSizeList(_, _)
            | DataType::Struct(_)
            | DataType::Map(_, _)
            | DataType::Union(_, _)
    )
}

/// Whether `hash_cell` can hash this type (a supported scalar or a dictionary of one).
///
/// The recursion through the dictionary value type is bounded by
/// [`crate::MAX_NESTING_DEPTH`], which [`crate::diff_schemas`] enforces first.
pub(crate) fn is_hashable(data_type: &DataType) -> bool {
    match data_type {
        DataType::Null
        | DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64
        | DataType::Decimal32(_, _)
        | DataType::Decimal64(_, _)
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _)
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::Timestamp(_, _)
        | DataType::Date32
        | DataType::Date64
        | DataType::Duration(_)
        | DataType::Interval(_) => true,
        // Only the width/unit combinations arrow-rs has a concrete array type
        // for; the others (e.g. `Time32(Nanosecond)`) have no array and would
        // panic in `RecordBatch::new_empty`, so they fall through to refused.
        DataType::FixedSizeBinary(width) => *width >= 0,
        DataType::Time32(unit) => {
            matches!(unit, TimeUnit::Second | TimeUnit::Millisecond)
        }
        DataType::Time64(unit) => {
            matches!(unit, TimeUnit::Microsecond | TimeUnit::Nanosecond)
        }
        DataType::Dictionary(_, value) => is_hashable(value),
        _ => false,
    }
}

/// Decodes a dictionary-encoded column to its value type; leaves any other
/// column untouched. Called before hashing so the hasher only ever sees plain
/// value arrays.
fn decoded(column: &ArrayRef) -> Result<ArrayRef, TableDiffError> {
    match column.data_type() {
        DataType::Dictionary(_, value) => {
            arrow_cast::cast(column, value).map_err(|e| read_error(&e))
        }
        _ => Ok(column.clone()),
    }
}

/// The integer value of a boolean or any-width integer cell, folded to `i128`;
/// `None` for any other type. Booleans map to `0`/`1`, so `true` hashes like the
/// integer `1`.
fn integer_value(array: &ArrayRef, row: usize) -> Option<i128> {
    Some(match array.data_type() {
        DataType::Boolean => i128::from(array.as_boolean().value(row)),
        DataType::Int8 => i128::from(array.as_primitive::<Int8Type>().value(row)),
        DataType::Int16 => i128::from(array.as_primitive::<Int16Type>().value(row)),
        DataType::Int32 => i128::from(array.as_primitive::<Int32Type>().value(row)),
        DataType::Int64 => i128::from(array.as_primitive::<Int64Type>().value(row)),
        DataType::UInt8 => i128::from(array.as_primitive::<UInt8Type>().value(row)),
        DataType::UInt16 => i128::from(array.as_primitive::<UInt16Type>().value(row)),
        DataType::UInt32 => i128::from(array.as_primitive::<UInt32Type>().value(row)),
        DataType::UInt64 => i128::from(array.as_primitive::<UInt64Type>().value(row)),
        _ => return None,
    })
}

/// The `(value, scale)` of a decimal cell, every width widened to `i256`, so a
/// decimal of any width and scale hashes by its exact value; `None` for any
/// non-decimal type.
fn decimal_value(array: &ArrayRef, row: usize) -> Option<(i256, i8)> {
    Some(match array.data_type() {
        DataType::Decimal32(_, scale) => (
            i256::from_i128(i128::from(array.as_primitive::<Decimal32Type>().value(row))),
            *scale,
        ),
        DataType::Decimal64(_, scale) => (
            i256::from_i128(i128::from(array.as_primitive::<Decimal64Type>().value(row))),
            *scale,
        ),
        DataType::Decimal128(_, scale) => (
            i256::from_i128(array.as_primitive::<Decimal128Type>().value(row)),
            *scale,
        ),
        DataType::Decimal256(_, scale) => {
            (array.as_primitive::<Decimal256Type>().value(row), *scale)
        }
        _ => return None,
    })
}

/// Hashes one cell into `hasher`, tagged by kind so unlike kinds never collide.
/// A null writes only [`TAG_NULL`]; every other kind writes its tag then a
/// canonical form of the value (see `docs/design/row-diff.md`'s "Value
/// semantics" section).
fn hash_cell(
    hasher: &mut CellHasher,
    array: &ArrayRef,
    column: &str,
    row: usize,
) -> Result<(), TableDiffError> {
    // A null (including every row of a validity-buffer-less `Null` column)
    // hashes as the null tag alone; see [`cell_is_null`].
    if cell_is_null(array, row) {
        hasher.tag(TAG_NULL);
        return Ok(());
    }

    // Bool and every integer width fold to one integer form (`1`, `1.0`, `true`
    // all hash equal); decimals fold to a common exact value; both handled first
    // so the match below stays short.
    if let Some(value) = integer_value(array, row) {
        hash_int(hasher, value);
        return Ok(());
    }
    if let Some((value, scale)) = decimal_value(array, row) {
        hash_decimal(hasher, value, scale);
        return Ok(());
    }

    match array.data_type() {
        DataType::Float16 => hash_float(
            hasher,
            array.as_primitive::<Float16Type>().value(row).to_f64(),
        ),
        DataType::Float32 => hash_float(
            hasher,
            f64::from(array.as_primitive::<Float32Type>().value(row)),
        ),
        DataType::Float64 => hash_float(hasher, array.as_primitive::<Float64Type>().value(row)),
        DataType::Utf8 => hash_bytes(
            hasher,
            TAG_STR,
            array.as_string::<i32>().value(row).as_bytes(),
        ),
        DataType::LargeUtf8 => {
            hash_bytes(
                hasher,
                TAG_STR,
                array.as_string::<i64>().value(row).as_bytes(),
            );
        }
        DataType::Utf8View => hash_bytes(
            hasher,
            TAG_STR,
            array.as_string_view().value(row).as_bytes(),
        ),
        DataType::Binary => hash_bytes(hasher, TAG_BIN, array.as_binary::<i32>().value(row)),
        DataType::LargeBinary => hash_bytes(hasher, TAG_BIN, array.as_binary::<i64>().value(row)),
        DataType::BinaryView => hash_bytes(hasher, TAG_BIN, array.as_binary_view().value(row)),
        DataType::FixedSizeBinary(_) => {
            hash_bytes(hasher, TAG_BIN, array.as_fixed_size_binary().value(row));
        }
        DataType::Timestamp(unit, tz) => {
            let raw = timestamp_value(array, *unit, row);
            hash_timestamp(hasher, raw, *unit, tz.is_some());
        }
        DataType::Date32 => {
            hash_day(
                hasher,
                i64::from(array.as_primitive::<Date32Type>().value(row)),
            );
        }
        DataType::Date64 => hash_date64(hasher, array.as_primitive::<Date64Type>().value(row)),
        DataType::Time32(unit) => hash_time32(hasher, array, *unit, row),
        DataType::Time64(unit) => hash_time64(hasher, array, *unit, row),
        DataType::Duration(unit) => {
            hash_time_like(
                hasher,
                TAG_DURATION,
                unit_nanos(duration_value(array, *unit, row), *unit),
            );
        }
        DataType::Interval(unit) => hash_interval(hasher, array, *unit, row),
        other => {
            return Err(TableDiffError::UnsupportedRowType {
                column: column.to_string(),
                data_type: other.to_string(),
            });
        }
    }

    Ok(())
}

/// Number of milliseconds in a whole day, the `Date64` unit.
const MILLIS_PER_DAY: i64 = 86_400_000;

/// Writes a whole-day date by its day count (discriminant `0`), so a `Date32`
/// and a whole-day `Date64` of the same calendar day hash equal.
fn hash_day(hasher: &mut CellHasher, days: i64) {
    hasher.tag(TAG_DATE);
    hasher.write(&[0]);
    hasher.write_i64(days);
}

/// Writes a `Date64`: a whole-day value folds to its day count (equal to the
/// matching `Date32`); any other value keeps its raw milliseconds under a separate
/// discriminant.
fn hash_date64(hasher: &mut CellHasher, ms: i64) {
    if ms % MILLIS_PER_DAY == 0 {
        hash_day(hasher, ms / MILLIS_PER_DAY);
    } else {
        hasher.tag(TAG_DATE);
        hasher.write(&[1]);
        hasher.write_i64(ms);
    }
}

/// Converts a raw integer in `unit` to nanoseconds (in `i128`, so no wide
/// duration overflows). The one place time, duration, and timestamp all
/// normalize their unit, so a value at a different precision hashes equal.
fn unit_nanos(raw: i64, unit: TimeUnit) -> i128 {
    i128::from(raw)
        * match unit {
            TimeUnit::Second => 1_000_000_000,
            TimeUnit::Millisecond => 1_000_000,
            TimeUnit::Microsecond => 1_000,
            TimeUnit::Nanosecond => 1,
        }
}

/// Writes an integer-backed time or duration by its value in nanoseconds, so a
/// unit change at the same clock time (or elapsed span) is not a change — the
/// lossless-cast rule the per-cell diff relies on. The tag keeps a time and a
/// duration of the same nanosecond value distinct.
fn hash_time_like(hasher: &mut CellHasher, tag: u8, nanos: i128) {
    hasher.tag(tag);
    hasher.write_i128(nanos);
}

/// Hashes a `Time32` cell by its nanoseconds-since-midnight.
fn hash_time32(hasher: &mut CellHasher, array: &ArrayRef, unit: TimeUnit, row: usize) {
    let raw = match unit {
        TimeUnit::Second => i64::from(array.as_primitive::<Time32SecondType>().value(row)),
        TimeUnit::Millisecond => {
            i64::from(array.as_primitive::<Time32MillisecondType>().value(row))
        }
        TimeUnit::Microsecond | TimeUnit::Nanosecond => {
            unreachable!("is_hashable refuses this Time32 unit before any row is read")
        }
    };
    hash_time_like(hasher, TAG_TIME, unit_nanos(raw, unit));
}

/// Hashes a `Time64` cell by its nanoseconds-since-midnight.
fn hash_time64(hasher: &mut CellHasher, array: &ArrayRef, unit: TimeUnit, row: usize) {
    let raw = match unit {
        TimeUnit::Microsecond => array.as_primitive::<Time64MicrosecondType>().value(row),
        TimeUnit::Nanosecond => array.as_primitive::<Time64NanosecondType>().value(row),
        TimeUnit::Second | TimeUnit::Millisecond => {
            unreachable!("is_hashable refuses this Time64 unit before any row is read")
        }
    };
    hash_time_like(hasher, TAG_TIME, unit_nanos(raw, unit));
}

/// Reads a `Duration` cell's raw integer in `unit`.
fn duration_value(array: &ArrayRef, unit: TimeUnit, row: usize) -> i64 {
    match unit {
        TimeUnit::Second => array.as_primitive::<DurationSecondType>().value(row),
        TimeUnit::Millisecond => array.as_primitive::<DurationMillisecondType>().value(row),
        TimeUnit::Microsecond => array.as_primitive::<DurationMicrosecondType>().value(row),
        TimeUnit::Nanosecond => array.as_primitive::<DurationNanosecondType>().value(row),
    }
}

/// Writes an interval by its exact per-variant fields, tagged with the variant
/// so the three interval kinds never collide.
fn hash_interval(hasher: &mut CellHasher, array: &ArrayRef, unit: IntervalUnit, row: usize) {
    hasher.tag(TAG_INTERVAL);
    match unit {
        IntervalUnit::YearMonth => {
            hasher.write(&[0]);
            hasher.write(
                &array
                    .as_primitive::<IntervalYearMonthType>()
                    .value(row)
                    .to_le_bytes(),
            );
        }
        IntervalUnit::DayTime => {
            hasher.write(&[1]);
            let v = array.as_primitive::<IntervalDayTimeType>().value(row);
            hasher.write(&v.days.to_le_bytes());
            hasher.write(&v.milliseconds.to_le_bytes());
        }
        IntervalUnit::MonthDayNano => {
            hasher.write(&[2]);
            let v = array.as_primitive::<IntervalMonthDayNanoType>().value(row);
            hasher.write(&v.months.to_le_bytes());
            hasher.write(&v.days.to_le_bytes());
            hasher.write(&v.nanoseconds.to_le_bytes());
        }
    }
}

/// Reads a timestamp cell as its raw integer in `unit`, regardless of the
/// concrete timestamp array type.
fn timestamp_value(array: &ArrayRef, unit: TimeUnit, row: usize) -> i64 {
    match unit {
        TimeUnit::Second => array.as_primitive::<TimestampSecondType>().value(row),
        TimeUnit::Millisecond => array.as_primitive::<TimestampMillisecondType>().value(row),
        TimeUnit::Microsecond => array.as_primitive::<TimestampMicrosecondType>().value(row),
        TimeUnit::Nanosecond => array.as_primitive::<TimestampNanosecondType>().value(row),
    }
}

/// Writes an integer in the shared integer form: `1`, `1.0`, and a
/// dictionary-encoded `1` all reach this.
fn hash_int(hasher: &mut CellHasher, value: i128) {
    hasher.tag(TAG_INT);
    hasher.write_i128(value);
}

/// Integral floats within ±2⁵³ fold to the integer form, every NaN to one NaN, anything
/// else hashes by bits; see docs/design/row-diff.md, "Value semantics".
fn hash_float(hasher: &mut CellHasher, value: f64) {
    if value.is_nan() {
        hasher.tag(TAG_FLOAT);
        hasher.write_u64(f64::NAN.to_bits());
    } else if value.fract() == 0.0 && value.abs() <= MAX_EXACT_F64_INT {
        // `fract() == 0.0` and the magnitude bound guarantee an exact cast.
        #[allow(clippy::cast_possible_truncation)]
        hash_int(hasher, value as i128);
    } else {
        hasher.tag(TAG_FLOAT);
        hasher.write_u64(value.to_bits());
    }
}

/// Writes a decimal by its exact value with trailing decimal zeros removed, so
/// `1.00` (scale 2) and `1.0000` (scale 4) hash equal.
fn hash_decimal(hasher: &mut CellHasher, mut value: i256, scale: i8) {
    let ten = i256::from_i128(10);
    let mut scale = i32::from(scale);
    if value == i256::ZERO {
        scale = 0;
    } else {
        while value.wrapping_rem(ten) == i256::ZERO {
            value = value.wrapping_div(ten);
            scale -= 1;
        }
    }
    hasher.tag(TAG_DECIMAL);
    hasher.write(&value.to_le_bytes());
    hasher.write(&scale.to_le_bytes());
}

/// Writes a byte string (UTF-8 or binary) under the given tag.
fn hash_bytes(hasher: &mut CellHasher, tag: u8, bytes: &[u8]) {
    hasher.tag(tag);
    hasher.write_u64(bytes.len() as u64);
    hasher.write(bytes);
}

/// Writes a timestamp as its UTC instant in nanoseconds plus a flag for whether
/// it carries a timezone, so the same instant at different precisions hashes
/// equal while a naive timestamp stays distinct from an aware one.
fn hash_timestamp(hasher: &mut CellHasher, raw: i64, unit: TimeUnit, has_tz: bool) {
    hasher.tag(TAG_TS);
    hasher.write(&[u8::from(has_tz)]);
    hasher.write_i128(unit_nanos(raw, unit));
}

/// Hashes one row's selected columns under a domain tag into a single 128-bit
/// value.
fn hash_row(
    hasher: &RowHasher,
    domain: u8,
    arrays: &[ArrayRef],
    names: &[&str],
    row: usize,
) -> Result<u128, TableDiffError> {
    let mut dual = hasher.start(domain);
    for (array, name) in arrays.iter().zip(names) {
        hash_cell(&mut dual, array, name, row)?;
    }
    Ok(dual.finish())
}

/// Prepares (decodes dictionaries in) the selected columns of a batch for
/// hashing.
fn prepared_columns(
    batch: &RecordBatch,
    indices: &[usize],
) -> Result<Vec<ArrayRef>, TableDiffError> {
    indices.iter().map(|&i| decoded(batch.column(i))).collect()
}

/// One side's per-row hashes, produced by streaming the reader once.
struct SidePass {
    entries: Vec<(u128, u128)>,
    null_keys: HashSet<u128>,
}

/// One batch's per-row `(key_hash, row_hash, key_is_null)` triples, the shared
/// inner step of the sequential and parallel hash passes (as [`hash_batch_keys`]
/// is for the key-only materialize/cell scans). `key_is_null` is true when any
/// key column is null in that row.
fn hash_batch_row_pairs(
    batch: &RecordBatch,
    columns: &SideColumns,
    key_names: &[&str],
    value_names: &[&str],
    hasher: &RowHasher,
) -> Result<Vec<(u128, u128, bool)>, TableDiffError> {
    let key_arrays = prepared_columns(batch, &columns.key)?;
    let value_arrays = prepared_columns(batch, &columns.value)?;
    let mut out = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let key_hash = hash_row(hasher, DOMAIN_KEY, &key_arrays, key_names, row)?;
        let row_hash = hash_row(hasher, DOMAIN_ROW, &value_arrays, value_names, row)?;
        let key_is_null = key_arrays.iter().any(|array| array.is_null(row));
        out.push((key_hash, row_hash, key_is_null));
    }
    Ok(out)
}

/// The classification of every key from the two sorted hash vectors.
struct Classified {
    added: HashSet<u128>,
    removed: HashSet<u128>,
    changed: Vec<u128>,
    /// Duplicate key hash -> (`left_count`, `right_count`).
    duplicates: HashMap<u128, (usize, usize)>,
}

/// Merge-joins the two sorted `(key_hash, row_hash)` vectors and classifies
/// each distinct key into added / removed / changed / unchanged / duplicate.
fn classify(mut left: Vec<(u128, u128)>, mut right: Vec<(u128, u128)>) -> Classified {
    left.sort_unstable_by_key(|&(key, _)| key);
    right.sort_unstable_by_key(|&(key, _)| key);

    let mut result = Classified {
        added: HashSet::new(),
        removed: HashSet::new(),
        changed: Vec::new(),
        duplicates: HashMap::new(),
    };

    let mut li = 0;
    let mut ri = 0;
    loop {
        let key = match (left.get(li), right.get(ri)) {
            (Some(&(lk, _)), Some(&(rk, _))) => lk.min(rk),
            (Some(&(lk, _)), None) => lk,
            (None, Some(&(rk, _))) => rk,
            (None, None) => break,
        };

        let l_start = li;
        while li < left.len() && left[li].0 == key {
            li += 1;
        }
        let r_start = ri;
        while ri < right.len() && right[ri].0 == key {
            ri += 1;
        }

        let left_count = li - l_start;
        let right_count = ri - r_start;

        if left_count > 1 || right_count > 1 {
            result.duplicates.insert(key, (left_count, right_count));
        } else if left_count == 1 && right_count == 0 {
            result.removed.insert(key);
        } else if left_count == 0 && right_count == 1 {
            result.added.insert(key);
        } else if left[l_start].1 != right[r_start].1 {
            result.changed.push(key);
        }
    }

    result
}

/// One side's per-row hashes, partitioned by key hash so each partition can be
/// classified independently. `parts[p]` holds every `(key_hash, row_hash)`
/// whose key hash falls in partition `p`; a given key's rows always land in one
/// partition, so both sides' rows for a key meet in the same partition.
struct SidePartitions {
    parts: Vec<HashPartition>,
    null_keys: HashSet<u128>,
}

/// One partition's `(key_hash, row_hash)` rows.
type HashPartition = Vec<(u128, u128)>;

/// The most key-hash partitions the parallel path uses; the count never grows with,
/// and is never multiplied by, the worker count.
const MAX_PARTITIONS: usize = 64;

/// The partition count for a given worker count: the workers, capped so the
/// per-partition buffers do not grow with the thread count.
fn partition_count(threads: usize) -> usize {
    threads.clamp(1, MAX_PARTITIONS)
}

/// The column names, hasher, and worker count the hash pass needs.
struct HashConfig<'a> {
    key_names: &'a [&'a str],
    value_names: &'a [&'a str],
    hasher: &'a RowHasher,
    threads: usize,
}

/// The partition a key hash belongs to. The hash is a keyed `SipHash` output,
/// so its low bits are uniform and the modulo balances partitions across
/// workers.
fn partition_of(key_hash: u128, partitions: usize) -> usize {
    (key_hash % partitions as u128) as usize
}

/// Row count below which the diff runs single-threaded whatever `threads` is,
/// because the parallel setup cost outweighs the work; see the thread-count
/// scaling table in `perf/arrow/RESULTS.md` for the measured crossover.
const MIN_PARALLEL_ROWS: usize = 50_000;

// Per-thread count of parallel hash passes run on this thread, so a test can
// assert a small diff spawns no workers (the size gate falls through to the
// sequential path). Thread-local, so tests running concurrently never race on
// it: `hash_side_parallel` increments it on the caller's thread before spawning.
#[cfg(test)]
thread_local! {
    static PARALLEL_HASH_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // A per-thread override of the size threshold, so a test can force the
    // parallel path on small inputs (set to 0) or exercise the real gate.
    static MIN_PARALLEL_ROWS_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    // Count of streaming (spilled, partitioned) cell passes run on this thread,
    // so a test can assert the parallel diff takes the streaming cell path and
    // the sequential diff does not.
    static CELL_STREAMING_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // A per-thread override of the spill flush threshold, so a test can force a
    // partition to flush mid-stream and spill more than one batch per file.
    static SPILL_FLUSH_ROWS_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    // When set, a spill write is forced to fail, so a test can exercise the
    // write-failure error path (a full temp filesystem) without one.
    static FAIL_SPILL_WRITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// In tests, forces a spill write to fail when the spill was opened with
/// [`FAIL_SPILL_WRITE`] set, so the write-failure error mapping is exercised.
#[cfg(test)]
fn inject_spill_write_failure(
    fail: bool,
    outcome: Result<(), ArrowError>,
) -> Result<(), ArrowError> {
    if fail {
        return Err(ArrowError::ComputeError(
            "injected spill write failure".to_string(),
        ));
    }
    outcome
}

/// This thread's count of parallel hash passes run so far.
#[cfg(test)]
fn parallel_hash_passes() -> usize {
    PARALLEL_HASH_PASSES.with(std::cell::Cell::get)
}

/// This thread's count of streaming cell passes run so far.
#[cfg(test)]
fn cell_streaming_passes() -> usize {
    CELL_STREAMING_PASSES.with(std::cell::Cell::get)
}

/// The row threshold below which the diff stays single-threaded. A test can
/// override it per-thread; production always uses [`MIN_PARALLEL_ROWS`].
fn min_parallel_rows() -> usize {
    #[cfg(test)]
    if let Some(value) = MIN_PARALLEL_ROWS_OVERRIDE.with(std::cell::Cell::get) {
        return value;
    }
    MIN_PARALLEL_ROWS
}

/// How [`hash_and_classify`] ran. The parallel path has already captured the
/// right side's added candidates and spilled its changed rows, so only the left
/// is read again.
enum Hashed {
    Sequential,
    Parallel(RightCapture),
}

/// Hashes and classifies both sides. A side under [`MIN_PARALLEL_ROWS`] rows and
/// [`MAX_PEEK_BYTES`] of decoded data is small; at `threads == 1`, or when both
/// sides are small, the whole diff runs single-threaded, otherwise across the
/// workers (see [`hash_parallel`]). Every path yields the same null-key set and
/// [`Classified`], so the output is byte-identical.
fn hash_and_classify(
    left: &impl TableInput,
    right: &impl TableInput,
    left_columns: &SideColumns,
    right_columns: &SideColumns,
    config: &HashConfig<'_>,
) -> Result<(HashSet<u128>, Classified, Hashed), TableDiffError> {
    if config.threads <= 1 {
        let left_pass = hash_reader_and_prefix(Vec::new(), left.open()?, left_columns, config)?;
        let right_pass = hash_reader_and_prefix(Vec::new(), right.open()?, right_columns, config)?;
        return Ok(sequential_result(left_pass, right_pass));
    }

    // Peek the left side only — up to the row or byte bound — before deciding.
    let (left_buf, left_reader, left_small) = peek_side(left.open()?)?;
    let columns = (left_columns, right_columns);
    if !left_small {
        // The right is opened only after the left is hashed, so at most one
        // side's peek is ever resident.
        return hash_parallel((left_buf, left_reader), None, right, columns, config);
    }

    // Left fits under the bound; only now is the right side peeked, so a small
    // left and a large right hold at most two bounded peeks (never 2 × the row
    // threshold of arbitrarily wide cells).
    let (right_buf, right_reader, right_small) = peek_side(right.open()?)?;
    if right_small {
        let left_pass = hash_reader_and_prefix(left_buf, left_reader, left_columns, config)?;
        let right_pass = hash_reader_and_prefix(right_buf, right_reader, right_columns, config)?;
        return Ok(sequential_result(left_pass, right_pass));
    }
    let right_side = Some((right_buf, right_reader));
    hash_parallel((left_buf, left_reader), right_side, right, columns, config)
}

/// Assembles the single-threaded result: the union of both sides' null keys and
/// their merge-join classification.
fn sequential_result(left: SidePass, right: SidePass) -> (HashSet<u128>, Classified, Hashed) {
    let mut null_keys = left.null_keys;
    null_keys.extend(&right.null_keys);
    (
        null_keys,
        classify(left.entries, right.entries),
        Hashed::Sequential,
    )
}

/// A side's buffered prefix batches and the still-open reader for the rest.
type OpenSide = (Vec<RecordBatch>, Box<dyn RecordBatchReader + Send>);

/// The parallel hash pass: hashes the left, indexes its keys, then reads the
/// right exactly once, hashing it and capturing on the same workers every row
/// the later passes need from it (see [`RightFuse`]). `right_side` is the
/// peeked right, or `None` to open `right` once the left is hashed.
fn hash_parallel(
    left_side: OpenSide,
    right_side: Option<OpenSide>,
    right: &impl TableInput,
    (left_columns, right_columns): (&SideColumns, &SideColumns),
    config: &HashConfig<'_>,
) -> Result<(HashSet<u128>, Classified, Hashed), TableDiffError> {
    let partitions = partition_count(config.threads);
    let (prefix, reader) = left_side;
    let no_hook = |_: u64, _: &RecordBatch, _: &[(u128, u128, bool)]| Ok(());
    let left = hash_side_parallel(
        prefix,
        reader,
        left_columns,
        config,
        partitions,
        &no_hook,
        true,
    )?;
    let index = accum!("index left keys", KeyIndex::build(left.parts)?);

    let (prefix, reader) = match right_side {
        Some(side) => side,
        None => (Vec::new(), right.open()?),
    };
    let value_schema = spill_schema(&right.schema(), &right_columns.value);
    let fuse = RightFuse {
        index: &index,
        key_columns: &right_columns.key,
        value_columns: &right_columns.value,
        value_schema: &value_schema,
        spill: SpillSink::open(partitions, &value_schema)?,
        candidates: Mutex::new(CandidateStore::default()),
        absent: (0..partitions)
            .map(|_| Mutex::new(HashMap::new()))
            .collect(),
    };
    let hook =
        |at: u64, batch: &RecordBatch, pairs: &[(u128, u128, bool)]| fuse.visit(at, batch, pairs);
    let right_parts = hash_side_parallel(
        prefix,
        reader,
        right_columns,
        config,
        partitions,
        &hook,
        false,
    )?;
    let capture = RightCapture {
        candidates: fuse
            .candidates
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .into_candidates(),
        spill: fuse.spill.finish()?,
    };
    let absent = fuse.absent;

    let mut null_keys = left.null_keys;
    null_keys.extend(right_parts.null_keys);
    let classified = accum!("classify", classify_indexed(index, absent)?);
    Ok((null_keys, classified, Hashed::Parallel(capture)))
}

/// A peeked side: the buffered prefix batches, the still-open reader for the
/// rest, and whether the reader was exhausted within the peek bound (so the
/// whole side is buffered and small).
type PeekedSide = (Vec<RecordBatch>, Box<dyn RecordBatchReader + Send>, bool);

/// The decoded-byte bound on a side's peek; reaching it marks the side large.
const MAX_PEEK_BYTES: usize = 64 * 1024 * 1024;

/// Reads from `reader` into a buffer until it reaches [`MIN_PARALLEL_ROWS`] rows
/// or [`MAX_PEEK_BYTES`] of decoded data (marking the side large), or the reader
/// is exhausted first (marking it small).
fn peek_side(mut reader: Box<dyn RecordBatchReader + Send>) -> Result<PeekedSide, TableDiffError> {
    let max_rows = min_parallel_rows();
    let mut buffered = Vec::new();
    let mut rows = 0usize;
    let mut bytes = 0usize;
    loop {
        if rows >= max_rows || bytes >= MAX_PEEK_BYTES {
            return Ok((buffered, reader, false));
        }
        match accum!("spool decode (reader.next)", reader.next()) {
            Some(Ok(batch)) => {
                rows += batch.num_rows();
                bytes += batch.get_array_memory_size();
                buffered.push(batch);
            }
            Some(Err(e)) => return Err(read_error(&e)),
            None => return Ok((buffered, reader, true)),
        }
    }
}

/// Single-threaded hash of a side, hashing the peeked prefix batches first and
/// then the rest of the reader.
fn hash_reader_and_prefix(
    prefix: Vec<RecordBatch>,
    reader: Box<dyn RecordBatchReader + Send>,
    columns: &SideColumns,
    config: &HashConfig<'_>,
) -> Result<SidePass, TableDiffError> {
    let mut entries = Vec::new();
    let mut null_keys = HashSet::new();
    let mut hash_batch = |batch: &RecordBatch| -> Result<(), TableDiffError> {
        for (key_hash, row_hash, key_is_null) in hash_batch_row_pairs(
            batch,
            columns,
            config.key_names,
            config.value_names,
            config.hasher,
        )? {
            if key_is_null {
                null_keys.insert(key_hash);
            }
            entries.push((key_hash, row_hash));
        }
        Ok(())
    };
    for batch in prefix {
        hash_batch(&batch)?;
    }
    let mut reader = reader;
    loop {
        let Some(batch) = accum!("spool decode (reader.next)", reader.next()) else {
            break;
        };
        hash_batch(&batch.map_err(|e| read_error(&e))?)?;
    }
    Ok(SidePass { entries, null_keys })
}

/// A per-batch step run on a hash-pass worker: the position of the batch's
/// first row in the side, the batch, and its `(key_hash, row_hash,
/// key_is_null)` rows.
type BatchHook<'a> =
    dyn Fn(u64, &RecordBatch, &[(u128, u128, bool)]) -> Result<(), TableDiffError> + Sync + 'a;

/// The shared per-partition destination the hash-pass workers append into.
struct SharedSink {
    parts: Vec<Mutex<HashPartition>>,
    null_keys: Mutex<HashSet<u128>>,
}

/// Maximum rows per batch sent to parallel workers; larger batches split via zero-copy slicing.
const PARALLEL_CHUNK_ROWS: usize = 32_768;

fn for_each_chunk<E>(
    batch: RecordBatch,
    mut emit: impl FnMut(RecordBatch) -> Result<(), E>,
) -> Result<(), E> {
    let rows = batch.num_rows();
    if rows <= PARALLEL_CHUNK_ROWS {
        return emit(batch);
    }
    for offset in (0..rows).step_by(PARALLEL_CHUNK_ROWS) {
        let len = (rows - offset).min(PARALLEL_CHUNK_ROWS);
        emit(batch.slice(offset, len))?;
    }
    Ok(())
}

fn feed_hash_batches(
    prefix: Vec<RecordBatch>,
    mut reader: Box<dyn RecordBatchReader + Send>,
    tx: &std::sync::mpsc::SyncSender<(u64, RecordBatch)>,
) -> Option<TableDiffError> {
    let mut at = 0u64;
    let mut send = |batch: RecordBatch| {
        for_each_chunk(batch, |chunk| {
            let start = at;
            at += chunk.num_rows() as u64;
            tx.send((start, chunk))
        })
    };
    for batch in prefix {
        if send(batch).is_err() {
            return None;
        }
    }
    loop {
        let batch = accum!("spool decode (reader.next)", reader.next())?;
        let batch = match batch {
            Ok(batch) => batch,
            Err(e) => return Some(read_error(&e)),
        };
        if send(batch).is_err() {
            return None;
        }
    }
}

fn run_hash_worker(
    rx: &Mutex<std::sync::mpsc::Receiver<(u64, RecordBatch)>>,
    columns: &SideColumns,
    config: &HashConfig<'_>,
    hook: &BatchHook<'_>,
    keep_pairs: bool,
    sink: &SharedSink,
) -> Result<(), TableDiffError> {
    let partitions = sink.parts.len();
    let mut local: Vec<HashPartition> = (0..partitions).map(|_| Vec::new()).collect();
    let mut local_nulls = HashSet::new();
    loop {
        let batch = {
            let Ok(guard) = rx.lock() else { break };
            guard.recv()
        };
        let Ok((at, batch)) = batch else { break };
        let pairs = hash_batch_row_pairs(
            &batch,
            columns,
            config.key_names,
            config.value_names,
            config.hasher,
        )?;
        hook(at, &batch, &pairs)?;
        for (key_hash, row_hash, key_is_null) in pairs {
            if key_is_null {
                local_nulls.insert(key_hash);
            }
            if keep_pairs {
                local[partition_of(key_hash, partitions)].push((key_hash, row_hash));
            }
        }
        for (partition, rows) in local.iter_mut().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let Ok(mut shared) = sink.parts[partition].lock() else {
                break;
            };
            shared.append(rows);
        }
    }
    if !local_nulls.is_empty()
        && let Ok(mut shared) = sink.null_keys.lock()
    {
        shared.extend(local_nulls);
    }
    Ok(())
}

/// Streams one reader across `config.threads` workers into the shared
/// per-partition buffers, each worker holding at most one batch's rows. Joins
/// every worker on every exit path, so a panic is [`TableDiffError::WorkerPanicked`].
fn hash_side_parallel(
    prefix: Vec<RecordBatch>,
    reader: Box<dyn RecordBatchReader + Send>,
    columns: &SideColumns,
    config: &HashConfig<'_>,
    partitions: usize,
    hook: &BatchHook<'_>,
    keep_pairs: bool,
) -> Result<SidePartitions, TableDiffError> {
    #[cfg(test)]
    PARALLEL_HASH_PASSES.with(|count| count.set(count.get() + 1));
    let threads = config.threads;
    let sink = SharedSink {
        parts: (0..partitions).map(|_| Mutex::new(Vec::new())).collect(),
        null_keys: Mutex::new(HashSet::new()),
    };

    std::thread::scope(|scope| -> Result<(), TableDiffError> {
        // Bind the channel inside the scope so that if a `scope.spawn` below
        // panics (e.g. an OS thread-spawn failure), the unwind drops the
        // receiver and disconnects any already-spawned worker, which would
        // otherwise block on the channel forever and hang the scope's join.
        let (tx, rx) = sync_channel::<(u64, RecordBatch)>(threads);
        let rx = Arc::new(Mutex::new(rx));
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let rx = Arc::clone(&rx);
            let sink = &sink;
            handles.push(
                scope.spawn(move || run_hash_worker(&rx, columns, config, hook, keep_pairs, sink)),
            );
        }
        // Only the workers hold the receiver now, so a full stop (every worker
        // gone) lets the send below fail instead of blocking.
        drop(rx);
        let read_err = feed_hash_batches(prefix, reader, &tx);
        drop(tx);
        // Join on every path so a worker panic becomes a typed error; a worker
        // error or panic takes precedence over the read error.
        join_results(handles)?;
        match read_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })?;

    let parts = sink
        .parts
        .into_iter()
        .map(|m| m.into_inner().unwrap_or_default())
        .collect();
    let null_keys = sink.null_keys.into_inner().unwrap_or_default();
    Ok(SidePartitions { parts, null_keys })
}

/// Unions the per-partition classifications. Because partitions are disjoint by
/// key, `extend` never overwrites a key's outcome.
fn combine_classified(partials: Vec<Classified>) -> Classified {
    let mut result = Classified {
        added: HashSet::new(),
        removed: HashSet::new(),
        changed: Vec::new(),
        duplicates: HashMap::new(),
    };
    for partial in partials {
        result.added.extend(partial.added);
        result.removed.extend(partial.removed);
        result.changed.extend(partial.changed);
        result.duplicates.extend(partial.duplicates);
    }
    result
}

/// Joins scoped workers that each return a `Result`, returning the first error
/// (a returned error before a panic) or every worker's output. Joins all
/// handles so a panic surfaces as a typed error rather than being resumed.
fn join_results<T>(
    handles: Vec<std::thread::ScopedJoinHandle<'_, Result<T, TableDiffError>>>,
) -> Result<Vec<T>, TableDiffError> {
    let mut outs = Vec::with_capacity(handles.len());
    let mut first_err: Option<TableDiffError> = None;
    for handle in handles {
        match handle.join() {
            Ok(Ok(out)) => outs.push(out),
            Ok(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(panic) => {
                if first_err.is_none() {
                    first_err = Some(worker_panic_error(&*panic));
                }
            }
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(outs),
    }
}

/// Opens one side and streams its batches, handing each batch and its per-row
/// key hashes to `visit`.
fn for_each_batch_with_key_hashes<F>(
    source: &impl TableInput,
    key_columns: &[usize],
    key_names: &[&str],
    hasher: &RowHasher,
    mut visit: F,
) -> Result<(), TableDiffError>
where
    F: FnMut(&RecordBatch, &[u128]) -> Result<(), TableDiffError>,
{
    let mut reader = source.open()?;
    loop {
        let Some(batch) = accum!("spool decode (reader.next)", reader.next()) else {
            break;
        };
        let batch = batch.map_err(|e| read_error(&e))?;
        let key_hashes = hash_batch_keys(&batch, key_columns, key_names, hasher)?;
        visit(&batch, &key_hashes)?;
    }
    Ok(())
}

/// One batch's per-row key hashes, the shared inner step of every key-hashing
/// scan (sequential and parallel).
fn hash_batch_keys(
    batch: &RecordBatch,
    key_columns: &[usize],
    key_names: &[&str],
    hasher: &RowHasher,
) -> Result<Vec<u128>, TableDiffError> {
    let key_arrays = prepared_columns(batch, key_columns)?;
    let mut key_hashes = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        key_hashes.push(hash_row(hasher, DOMAIN_KEY, &key_arrays, key_names, row)?);
    }
    Ok(key_hashes)
}

/// One hashed batch flowing back from a worker: its input index, the batch, its
/// per-row key hashes, and the worker's prepared result for it.
type OrderedPayload<T> = (usize, RecordBatch, Vec<u128>, T);

/// Reorders the workers' hashed batches by input index and runs `visit` on each
/// in order, stopping (and setting `stop`) on the first `visit` or read error.
fn consume_reordered<T, F>(
    back_rx: &std::sync::mpsc::Receiver<Result<OrderedPayload<T>, TableDiffError>>,
    stop: &AtomicBool,
    mut visit: F,
) -> Result<(), TableDiffError>
where
    F: FnMut(&RecordBatch, &[u128], T) -> Result<(), TableDiffError>,
{
    let mut next = 0usize;
    let mut pending: BTreeMap<usize, (RecordBatch, Vec<u128>, T)> = BTreeMap::new();
    let mut outcome: Result<(), TableDiffError> = Ok(());
    for msg in back_rx {
        match msg {
            Ok((idx, batch, key_hashes, prepared)) => {
                pending.insert(idx, (batch, key_hashes, prepared));
                while let Some((batch, key_hashes, prepared)) = pending.remove(&next) {
                    if let Err(e) = visit(&batch, &key_hashes, prepared) {
                        outcome = Err(e);
                        break;
                    }
                    next += 1;
                }
            }
            Err(e) => outcome = Err(e),
        }
        if outcome.is_err() {
            stop.store(true, Ordering::Release);
            break;
        }
    }
    outcome
}

fn feed_key_hashed_batches<T>(
    mut reader: Box<dyn RecordBatchReader + Send>,
    stop: &AtomicBool,
    fwd_tx: &std::sync::mpsc::SyncSender<(usize, RecordBatch)>,
    back_tx: &std::sync::mpsc::SyncSender<Result<OrderedPayload<T>, TableDiffError>>,
) {
    let mut idx = 0usize;
    while let Some(batch) = accum!("spool decode (reader.next)", reader.next()) {
        if stop.load(Ordering::Acquire) {
            break;
        }
        let batch = match batch {
            Ok(batch) => batch,
            Err(e) => {
                let _ = back_tx.send(Err(read_error(&e)));
                break;
            }
        };
        let sent = for_each_chunk(batch, |chunk| {
            let current = idx;
            idx += 1;
            fwd_tx.send((current, chunk))
        });
        if sent.is_err() {
            break;
        }
    }
}

fn run_key_hash_worker<T, P>(
    fwd_rx: &Mutex<std::sync::mpsc::Receiver<(usize, RecordBatch)>>,
    back_tx: &std::sync::mpsc::SyncSender<Result<OrderedPayload<T>, TableDiffError>>,
    stop: &AtomicBool,
    key_columns: &[usize],
    key_names: &[&str],
    hasher: &RowHasher,
    prep: &P,
) where
    P: Fn(&RecordBatch, &[u128]) -> Result<T, TableDiffError> + Sync,
{
    loop {
        let msg = {
            let Ok(guard) = fwd_rx.lock() else { break };
            guard.recv()
        };
        let Ok((idx, batch)) = msg else { break };
        // Once stopped, drain the forward channel without hashing so the reader
        // never blocks on a full buffer.
        if stop.load(Ordering::Acquire) {
            continue;
        }
        let result =
            hash_batch_keys(&batch, key_columns, key_names, hasher).and_then(|key_hashes| {
                let prepared = prep(&batch, &key_hashes)?;
                Ok((idx, batch, key_hashes, prepared))
            });
        if back_tx.send(result).is_err() {
            break;
        }
    }
}

/// The parallel counterpart of [`for_each_batch_with_key_hashes`]: a reader thread
/// feeds `threads` workers over bounded channels, and `visit` runs on this thread
/// in batch order. An error or worker panic stops the scan and drains the channels.
fn for_each_batch_key_hashed_parallel<T, P, F>(
    source: &impl TableInput,
    key_columns: &[usize],
    key_names: &[&str],
    hasher: &RowHasher,
    threads: usize,
    prep: P,
    mut visit: F,
) -> Result<(), TableDiffError>
where
    T: Send,
    P: Fn(&RecordBatch, &[u128]) -> Result<T, TableDiffError> + Sync,
    F: FnMut(&RecordBatch, &[u128], T) -> Result<(), TableDiffError>,
{
    let reader = source.open()?;

    std::thread::scope(|scope| -> Result<(), TableDiffError> {
        // Channels and `stop` are bound inside the scope for the unwind safety
        // `hash_side_parallel` documents (a `scope.spawn` panic disconnects the
        // producers instead of hanging the join).
        let (fwd_tx, fwd_rx) = sync_channel::<(usize, RecordBatch)>(threads);
        let fwd_rx = Arc::new(Mutex::new(fwd_rx));
        let (back_tx, back_rx) = sync_channel::<Result<OrderedPayload<T>, TableDiffError>>(threads);
        let stop = Arc::new(AtomicBool::new(false));
        let reader_handle = {
            let stop = Arc::clone(&stop);
            let back_tx = back_tx.clone();
            scope.spawn(move || feed_key_hashed_batches(reader, &stop, &fwd_tx, &back_tx))
        };

        let mut worker_handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let fwd_rx = Arc::clone(&fwd_rx);
            let back_tx = back_tx.clone();
            let stop = Arc::clone(&stop);
            let prep = &prep;
            worker_handles.push(scope.spawn(move || {
                run_key_hash_worker(
                    &fwd_rx,
                    &back_tx,
                    &stop,
                    key_columns,
                    key_names,
                    hasher,
                    prep,
                );
            }));
        }

        // Only the reader and workers hold the channel ends now, so the
        // consume loop below ends when they all finish.
        drop(fwd_rx);
        drop(back_tx);

        // A consumer panic would leave producers blocked on full channels: stop,
        // drain, re-raise.
        let consume = || consume_reordered(&back_rx, &stop, &mut visit);
        let mut outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(consume)) {
            Ok(outcome) => outcome,
            Err(panic) => {
                stop.store(true, Ordering::Release);
                for _ in &back_rx {}
                std::panic::resume_unwind(panic);
            }
        };
        // On a returned error we stopped consuming mid-stream; drain the rest so
        // the reader and workers unblock and can be joined.
        if outcome.is_err() {
            for _ in &back_rx {}
        }

        // Join every thread so a worker panic surfaces as a typed error rather
        // than being resumed (aborting the process) when the scope ends.
        if let Err(panic) = reader_handle.join() {
            fold_panic(&mut outcome, &*panic);
        }
        for handle in worker_handles {
            if let Err(panic) = handle.join() {
                fold_panic(&mut outcome, &*panic);
            }
        }
        outcome
    })
}

/// Records the first worker panic into `outcome` if it holds no error yet.
fn fold_panic(outcome: &mut Result<(), TableDiffError>, panic: &(dyn std::any::Any + Send)) {
    if outcome.is_ok() {
        *outcome = Err(worker_panic_error(panic));
    }
}

/// Turns a caught panic payload into a [`TableDiffError::WorkerPanicked`],
/// keeping its message when it was a string.
fn worker_panic_error(panic: &(dyn std::any::Any + Send)) -> TableDiffError {
    let message = panic
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "worker thread panicked".to_string());
    TableDiffError::WorkerPanicked { message }
}

/// Filters `batch` by `mask` and pushes the selection, copied out of its input
/// batch (see [`owned_batch`]), to `out` when it keeps a row (`concat_batches`
/// does not skip an empty batch).
fn push_filtered(
    batch: &RecordBatch,
    mask: Vec<bool>,
    out: &mut Vec<RecordBatch>,
) -> Result<(), TableDiffError> {
    let selected = arrow_select::filter::filter_record_batch(batch, &BooleanArray::from(mask))
        .map_err(|e| read_error(&e))?;
    if selected.num_rows() > 0 {
        out.push(owned_batch(selected, batch.num_rows())?);
    }
    Ok(())
}

/// `batch`, a selection from a `source_rows`-row batch, with each column passed
/// through [`unshared`] when it keeps at most half the source's rows, so a small
/// selection held past its scan does not keep its input batch alive; a larger
/// one is kept as is, since the copy would cost more than it frees.
fn owned_batch(batch: RecordBatch, source_rows: usize) -> Result<RecordBatch, TableDiffError> {
    if batch.num_rows() * 2 > source_rows {
        return Ok(batch);
    }
    unshared_batch(batch)
}

/// Rebuilds `batch` with each column passed through `map`, returning `batch`
/// unchanged when every column returns `None`.
fn map_batch_columns(
    batch: RecordBatch,
    mut map: impl FnMut(&ArrayRef) -> Result<Option<ArrayRef>, TableDiffError>,
) -> Result<RecordBatch, TableDiffError> {
    let mut columns = Vec::with_capacity(batch.num_columns());
    let mut changed = false;
    for column in batch.columns() {
        match map(column)? {
            Some(mapped) => {
                changed = true;
                columns.push(mapped);
            }
            None => columns.push(column.clone()),
        }
    }
    if !changed {
        return Ok(batch);
    }
    let options = arrow_array::RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    RecordBatch::try_new_with_options(batch.schema(), columns, &options).map_err(|e| read_error(&e))
}

fn unshared_batch(batch: RecordBatch) -> Result<RecordBatch, TableDiffError> {
    map_batch_columns(batch, unshared)
}

/// A copy of `array` in which every buffer that is a slice of a much larger
/// allocation is copied byte for byte (a filtered view array's data buffers
/// point into the whole decoded input batch), or `None` when there is none.
/// Dictionary values stay shared, since `concat` merges dictionaries by pointer
/// identity. Recurses once per nesting level, which the schema check bounds at
/// [`crate::MAX_NESTING_DEPTH`].
fn unshared(array: &ArrayRef) -> Result<Option<ArrayRef>, TableDiffError> {
    if matches!(array.data_type(), DataType::Dictionary(..)) {
        return Ok(None);
    }
    let data = array.to_data();
    let mut copied = false;
    let mut owned = |buffer: &Buffer| {
        if buffer.capacity() > 2 * buffer.len() + 64 {
            copied = true;
            Buffer::from_slice_ref(buffer.as_slice())
        } else {
            buffer.clone()
        }
    };
    let buffers: Vec<Buffer> = data.buffers().iter().map(&mut owned).collect();
    let nulls = data.nulls().map(|nulls| {
        NullBuffer::new(BooleanBuffer::new(
            owned(nulls.buffer()),
            nulls.offset(),
            nulls.len(),
        ))
    });
    let mut children = Vec::with_capacity(data.child_data().len());
    for child in data.child_data() {
        match unshared(&arrow_array::make_array(child.clone()))? {
            Some(owned_child) => {
                copied = true;
                children.push(owned_child.to_data());
            }
            None => children.push(child.clone()),
        }
    }
    if !copied {
        return Ok(None);
    }
    let rebuilt = data
        .into_builder()
        .buffers(buffers)
        .nulls(nulls)
        .child_data(children)
        .build()
        .map_err(|e| read_error(&e))?;
    Ok(Some(arrow_array::make_array(rebuilt)))
}

/// A batch of captured key columns, in duplicate-report order, with the key
/// hashes captured so the per-side counts can be attached afterwards.
#[derive(Default)]
struct DupCapture {
    key_batches: Vec<RecordBatch>,
    order: Vec<u128>,
}

/// One side's materialized rows so far: the selected (added or removed) row
/// batches and the duplicate-key capture.
#[derive(Default)]
struct MaterializeOut {
    selected: Vec<RecordBatch>,
    capture: DupCapture,
}

/// The read-only context shared by both materialize-pass calls: how to find and
/// hash the key columns, and the shape of the duplicate-key report.
struct Materialize<'a> {
    columns: &'a SideColumns,
    key_names: &'a [&'a str],
    hasher: &'a RowHasher,
    /// The key columns alone (no count columns): the shape of one captured
    /// duplicate-key row.
    key_only_schema: &'a SchemaRef,
    key_output_types: &'a [DataType],
}

/// The borrowed inputs the materialize pass shares across both sides.
struct MemberPass<'a> {
    left_columns: &'a SideColumns,
    right_columns: &'a SideColumns,
    key_names: &'a [&'a str],
    hasher: &'a RowHasher,
    dup_schema: &'a SchemaRef,
    key_output_types: &'a [DataType],
}

impl<'a> MemberPass<'a> {
    /// The left and right [`Materialize`] contexts over `key_only_schema`.
    fn sides(&self, key_only_schema: &'a SchemaRef) -> (Materialize<'a>, Materialize<'a>) {
        let left = Materialize {
            columns: self.left_columns,
            key_names: self.key_names,
            hasher: self.hasher,
            key_only_schema,
            key_output_types: self.key_output_types,
        };
        let right = Materialize {
            columns: self.right_columns,
            ..left
        };
        (left, right)
    }
}

/// The duplicate-key report's schema without its two count columns.
fn key_only_schema(dup_schema: &Schema) -> SchemaRef {
    let key_field_count = dup_schema.fields().len() - 2;
    SchemaRef::new(Schema::new(dup_schema.fields()[..key_field_count].to_vec()))
}

/// Materializes the removed and added row batches and the duplicate-key report
/// on the single-threaded path, re-reading each side once. The duplicate-key
/// report holds one captured key row per distinct duplicated key across both
/// sides.
fn materialize_row_members<L: TableInput, R: TableInput>(
    left: &L,
    right: &R,
    ctx: &MemberPass<'_>,
    classified: &Classified,
) -> Result<(RecordBatch, RecordBatch, RecordBatch), TableDiffError> {
    let key_only_schema = key_only_schema(ctx.dup_schema);
    let (left_ctx, right_ctx) = ctx.sides(&key_only_schema);
    let mut pending_dups: HashSet<u128> = classified.duplicates.keys().copied().collect();
    let (rows_removed, left_dup_capture) =
        materialize_side(left, &left_ctx, &classified.removed, &mut pending_dups)?;
    let (rows_added, right_dup_capture) =
        materialize_side(right, &right_ctx, &classified.added, &mut pending_dups)?;

    let duplicate_keys = build_duplicate_keys(
        ctx.dup_schema,
        left_dup_capture,
        right_dup_capture,
        &classified.duplicates,
    )?;
    Ok((rows_removed, rows_added, duplicate_keys))
}

/// Re-reads one side and, in a single scan, filters it to the rows whose key is
/// in `select` and captures one key-columns row per still-pending duplicate key.
fn materialize_side(
    source: &impl TableInput,
    ctx: &Materialize<'_>,
    select: &HashSet<u128>,
    pending_dups: &mut HashSet<u128>,
) -> Result<(RecordBatch, DupCapture), TableDiffError> {
    let mut out = MaterializeOut::default();
    for_each_batch_with_key_hashes(
        source,
        &ctx.columns.key,
        ctx.key_names,
        ctx.hasher,
        |batch, key_hashes| {
            let mask = key_hashes.iter().map(|h| select.contains(h)).collect();
            materialize_batch(
                batch,
                key_hashes,
                mask,
                0..key_hashes.len(),
                ctx,
                pending_dups,
                &mut out,
            )
        },
    )?;
    let selected = concat_or_empty(&source.schema(), &out.selected)?;
    Ok((selected, out.capture))
}

/// Filters one batch to the rows `select` marks, and captures the key columns of
/// each row among `dup_rows` (ascending) whose key is still pending, so exactly
/// one row per duplicate key is captured, the first in scan order.
fn materialize_batch(
    batch: &RecordBatch,
    key_hashes: &[u128],
    select: Vec<bool>,
    dup_rows: impl IntoIterator<Item = usize>,
    ctx: &Materialize<'_>,
    pending_dups: &mut HashSet<u128>,
    out: &mut MaterializeOut,
) -> Result<(), TableDiffError> {
    let mut dup_mask: Option<Vec<bool>> = None;
    for row in dup_rows {
        if pending_dups.remove(&key_hashes[row]) {
            dup_mask.get_or_insert_with(|| vec![false; key_hashes.len()])[row] = true;
            out.capture.order.push(key_hashes[row]);
        }
    }
    push_filtered(batch, select, &mut out.selected)?;
    if let Some(mask) = dup_mask {
        let key_batch = dup_key_batch(batch, ctx, &BooleanArray::from(mask))?;
        out.capture.key_batches.push(key_batch);
    }
    Ok(())
}

/// Builds the key-columns-only batch for the duplicate rows selected by
/// `predicate`, decoding dictionaries and casting to the shared output key
/// types.
fn dup_key_batch(
    batch: &RecordBatch,
    ctx: &Materialize<'_>,
    predicate: &BooleanArray,
) -> Result<RecordBatch, TableDiffError> {
    let mut key_columns = Vec::with_capacity(ctx.columns.key.len());
    for (position, &index) in ctx.columns.key.iter().enumerate() {
        let decoded_column = decoded(batch.column(index))?;
        let filtered =
            arrow_select::filter::filter(&decoded_column, predicate).map_err(|e| read_error(&e))?;
        let cast = arrow_cast::cast(&filtered, &ctx.key_output_types[position])
            .map_err(|e| read_error(&e))?;
        key_columns.push(cast);
    }
    unshared_batch(
        RecordBatch::try_new(ctx.key_only_schema.clone(), key_columns)
            .map_err(|e| read_error(&e))?,
    )
}

/// Compacts `Utf8View` and `BinaryView` variadic buffers recursively, returning
/// `None` when `array` has no `Utf8View` or `BinaryView` type (self or
/// descendant). Recurses once per nesting level, which the schema check bounds
/// at [`crate::MAX_NESTING_DEPTH`].
fn compact_view_array(array: &ArrayRef) -> Result<Option<ArrayRef>, TableDiffError> {
    match array.data_type() {
        DataType::Utf8View => Ok(Some(Arc::new(array.as_string_view().gc()) as ArrayRef)),
        DataType::BinaryView => Ok(Some(Arc::new(array.as_binary_view().gc()) as ArrayRef)),
        _ => {
            let data = array.to_data();
            let mut changed = false;
            let mut children = Vec::with_capacity(data.child_data().len());
            for child in data.child_data() {
                match compact_view_array(&arrow_array::make_array(child.clone()))? {
                    Some(compacted) => {
                        changed = true;
                        children.push(compacted.to_data());
                    }
                    None => children.push(child.clone()),
                }
            }
            if !changed {
                return Ok(None);
            }
            let rebuilt = data
                .into_builder()
                .child_data(children)
                .build()
                .map_err(|e| read_error(&e))?;
            Ok(Some(arrow_array::make_array(rebuilt)))
        }
    }
}

/// Concatenates batches into one (compacting any `Utf8View`/`BinaryView`
/// variadic buffers so output IPC bytes are independent of input chunking), or
/// returns an empty batch of `schema` when there are none.
fn concat_or_empty(
    schema: &SchemaRef,
    batches: &[RecordBatch],
) -> Result<RecordBatch, TableDiffError> {
    if batches.is_empty() {
        return Ok(RecordBatch::new_empty(schema.clone()));
    }
    let batch =
        arrow_select::concat::concat_batches(schema, batches).map_err(|e| read_error(&e))?;
    map_batch_columns(batch, compact_view_array)
}

/// The output schema of the duplicate-key report: each key column (decoded to
/// its value type, nullable) followed by `left_count` and `right_count`.
fn dup_key_schema(left: &Schema, key: &[String]) -> (SchemaRef, Vec<DataType>) {
    let mut fields = Vec::with_capacity(key.len() + 2);
    let mut output_types = Vec::with_capacity(key.len());
    for name in key {
        let data_type = left
            .index_of(name)
            .ok()
            .map_or(DataType::Null, |i| decoded_type(left.field(i).data_type()));
        fields.push(Field::new(name, data_type.clone(), true));
        output_types.push(data_type);
    }
    fields.push(Field::new("left_count", DataType::Int64, false));
    fields.push(Field::new("right_count", DataType::Int64, false));
    (SchemaRef::new(Schema::new(fields)), output_types)
}

/// A dictionary type's value type; any other type unchanged. The duplicate
/// report shows a key column by value, never by its physical encoding.
fn decoded_type(data_type: &DataType) -> DataType {
    match data_type {
        DataType::Dictionary(_, value) => value.as_ref().clone(),
        other => other.clone(),
    }
}

/// Assembles the duplicate-key report: the captured key columns from both
/// sides, then the per-side counts in the same order.
fn build_duplicate_keys(
    dup_key_schema: &SchemaRef,
    left_capture: DupCapture,
    right_capture: DupCapture,
    duplicates: &HashMap<u128, (usize, usize)>,
) -> Result<RecordBatch, TableDiffError> {
    let key_only_schema = key_only_schema(dup_key_schema);
    let mut key_batches = left_capture.key_batches;
    key_batches.extend(right_capture.key_batches);
    let key_columns = concat_or_empty(&key_only_schema, &key_batches)?;

    let mut order = left_capture.order;
    order.extend(right_capture.order);
    let left_counts: Int64Array = order
        .iter()
        .map(|key| i64::try_from(duplicates[key].0).unwrap_or(i64::MAX))
        .collect();
    let right_counts: Int64Array = order
        .iter()
        .map(|key| i64::try_from(duplicates[key].1).unwrap_or(i64::MAX))
        .collect();

    let mut columns: Vec<ArrayRef> = key_columns.columns().to_vec();
    columns.push(std::sync::Arc::new(left_counts));
    columns.push(std::sync::Arc::new(right_counts));
    RecordBatch::try_new(dup_key_schema.clone(), columns).map_err(|e| read_error(&e))
}

/// The value domain a column compares within; a mismatch is `type_changed`.
/// Domains partition [`hash_cell`]'s tags, so equal hashes imply one domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValueDomain {
    /// All-null column (`DataType::Null`).
    Null,
    /// Boolean, any integer width, or any float width.
    Number,
    /// Any decimal width.
    Decimal,
    /// Any UTF-8 string variant.
    Str,
    /// Any binary variant.
    Binary,
    /// Any timestamp.
    Timestamp,
    /// `Date32` or `Date64`.
    Date,
    /// `Time32` or `Time64`.
    Time,
    /// A duration.
    Duration,
    /// An interval.
    Interval,
}

/// The value domain of a column type, decoding a dictionary first. The
/// dictionary recursion is bounded by [`crate::MAX_NESTING_DEPTH`], checked by
/// [`crate::diff_schemas`] before any call.
fn value_domain(data_type: &DataType) -> ValueDomain {
    match data_type {
        DataType::Null => ValueDomain::Null,
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64 => ValueDomain::Number,
        DataType::Decimal32(_, _)
        | DataType::Decimal64(_, _)
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _) => ValueDomain::Decimal,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => ValueDomain::Str,
        DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => ValueDomain::Binary,
        DataType::Timestamp(_, _) => ValueDomain::Timestamp,
        DataType::Date32 | DataType::Date64 => ValueDomain::Date,
        DataType::Time32(_) | DataType::Time64(_) => ValueDomain::Time,
        DataType::Duration(_) => ValueDomain::Duration,
        DataType::Interval(_) => ValueDomain::Interval,
        DataType::Dictionary(_, value) => value_domain(value),
        other => unreachable!(
            "value_domain reached {other:?}, which is not hashable; \
             reject_unhashable_columns must reject it before any caller"
        ),
    }
}

/// Whether a cell is null — the single null test [`hash_cell`] and the per-cell
/// diff both use. A `Null`-typed column is all-null by definition and carries no
/// validity buffer, so it is detected by type; every other column defers to its
/// validity bitmap.
pub(crate) fn cell_is_null(array: &ArrayRef, row: usize) -> bool {
    matches!(array.data_type(), DataType::Null) || array.is_null(row)
}

/// The keyed hash of one non-null cell; a cell changes iff its row-hash
/// contribution does, because both run [`hash_cell`].
fn cell_hash(hasher: &RowHasher, array: &ArrayRef, row: usize) -> Result<u128, TableDiffError> {
    let mut cell = hasher.start(DOMAIN_CELL);
    hash_cell(&mut cell, array, "", row)?;
    Ok(cell.finish())
}

/// Appends a `Duration` cell as ISO 8601 `PT<seconds>S` from its raw value and
/// unit, never the formatter, which can write `<invalid>` and still succeed.
fn write_duration(raw: i64, unit: TimeUnit, out: &mut String) {
    let nanos = unit_nanos(raw, unit);
    let abs = nanos.unsigned_abs();
    let seconds = abs / 1_000_000_000;
    let frac = abs % 1_000_000_000;
    // ISO 8601 and arrow-cast put the sign before `P`, e.g. `-PT1S`.
    if nanos < 0 {
        out.push('-');
    }
    let _ = write!(out, "PT{seconds}");
    if frac != 0 {
        let _ = write!(out, ".{frac:09}");
        out.truncate(out.trim_end_matches('0').len());
    }
    out.push('S');
}

/// One side's cell renderer: the Arrow formatter for most types, or a
/// dependency-free [`write_duration`] for a `Duration` column (which the
/// formatter can render as a `<invalid>` sentinel).
pub(crate) enum SideRenderer<'a> {
    Formatter(ArrayFormatter<'a>),
    Duration(&'a ArrayRef, TimeUnit),
}

impl<'a> SideRenderer<'a> {
    pub(crate) fn new(
        array: &'a ArrayRef,
        opts: &'a FormatOptions<'a>,
    ) -> Result<Self, TableDiffError> {
        if let DataType::Duration(unit) = array.data_type() {
            Ok(SideRenderer::Duration(array, *unit))
        } else {
            let formatter = ArrayFormatter::try_new(array, opts).map_err(|e| read_error(&e))?;
            Ok(SideRenderer::Formatter(formatter))
        }
    }

    pub(crate) fn render(&self, row: usize, column: &str) -> Result<String, TableDiffError> {
        let mut out = String::new();
        self.render_into(row, column, &mut out)?;
        Ok(out)
    }

    fn render_into(
        &self,
        row: usize,
        column: &str,
        out: &mut String,
    ) -> Result<(), TableDiffError> {
        match self {
            SideRenderer::Formatter(formatter) => {
                // Uses `ValueFormatter::write`, never `Display` (which writes
                // `ERROR: …` on an out-of-range temporal value).
                formatter
                    .value(row)
                    .write(out)
                    .map_err(|e| TableDiffError::Render {
                        column: column.to_string(),
                        message: e.to_string(),
                    })
            }
            SideRenderer::Duration(array, unit) => {
                write_duration(duration_value(array, *unit, row), *unit, out);
                Ok(())
            }
        }
    }
}

/// Returns [`TableDiffError::EqualRenderings`] when a `value_changed` record
/// carries two equal renderings: a typed error, not a `debug_assert!`, which the
/// release wheel compiles out.
fn check_distinct_renderings(
    change: &str,
    old: Option<&str>,
    new: Option<&str>,
    column: &str,
) -> Result<(), TableDiffError> {
    if change == CHANGE_VALUE && old == new {
        return Err(TableDiffError::EqualRenderings {
            column: column.to_string(),
        });
    }
    Ok(())
}

/// Whether a type is a floating-point type.
fn is_float(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Float16 | DataType::Float32 | DataType::Float64
    )
}

/// The common type two cells of differing float width render in (`Float64`), or
/// `None` to render each side as it is. Rules: `docs/design/row-diff.md`,
/// "Per-cell changes".
fn common_render_type(left: &DataType, right: &DataType) -> Option<DataType> {
    if is_float(left) && is_float(right) && left != right {
        Some(DataType::Float64)
    } else {
        None
    }
}

/// Whether two timestamp types differ in zone-awareness (a `type_changed`
/// pair): `docs/design/row-diff.md`, "Per-cell changes".
fn timestamp_awareness_differs(left: &DataType, right: &DataType) -> bool {
    matches!(
        (left, right),
        (DataType::Timestamp(_, l), DataType::Timestamp(_, r)) if l.is_some() != r.is_some()
    )
}

/// Whether two interval types are different variants (a `type_changed` pair):
/// `docs/design/row-diff.md`, "Per-cell changes".
fn interval_variant_differs(left: &DataType, right: &DataType) -> bool {
    matches!(
        (left, right),
        (DataType::Interval(l), DataType::Interval(r)) if l != r
    )
}

/// The render array and per-cell suffix for one side of a compared column;
/// rules: `docs/design/row-diff.md`, "Per-cell changes".
fn prepare_render(
    decoded_column: &ArrayRef,
    common: Option<&DataType>,
) -> Result<(ArrayRef, String), TableDiffError> {
    if let Some(target) = common {
        let cast = arrow_cast::cast(decoded_column, target).map_err(|e| read_error(&e))?;
        return Ok((cast, String::new()));
    }
    match decoded_column.data_type() {
        DataType::Timestamp(unit, Some(zone)) => {
            let naive = arrow_cast::cast(decoded_column, &DataType::Timestamp(*unit, None))
                .map_err(|e| read_error(&e))?;
            Ok((naive, format!("[{zone}]")))
        }
        DataType::Interval(unit) => Ok((decoded_column.clone(), format!("[{unit:?}]"))),
        _ => Ok((decoded_column.clone(), String::new())),
    }
}

/// The output schema of the per-cell diff: the key columns (decoded, nullable),
/// then `column`, `old_value`, `new_value`, `change`. Rules:
/// `docs/design/row-diff.md`, "Per-cell changes".
fn cells_changed_schema(left: &Schema, key: &[String]) -> SchemaRef {
    let mut fields = Vec::with_capacity(key.len() + 4);
    for name in key {
        let data_type = left
            .index_of(name)
            .ok()
            .map_or(DataType::Null, |i| decoded_type(left.field(i).data_type()));
        fields.push(Field::new(name, data_type, true));
    }
    fields.push(Field::new("column", DataType::Utf8, false));
    fields.push(Field::new("old_value", DataType::Utf8, true));
    fields.push(Field::new("new_value", DataType::Utf8, true));
    fields.push(Field::new("change", DataType::Utf8, false));
    SchemaRef::new(Schema::new(fields))
}

/// One side's changed rows, projected to the key and common value columns (in
/// that order) and concatenated into one batch, with each row's key hash in row
/// order so the two sides can be paired.
struct ChangedRows {
    batch: RecordBatch,
    key_hashes: Vec<u128>,
}

/// Re-reads one side and materializes only the rows whose key hash is in
/// `changed`, projected to the key columns then the common value columns. Memory
/// is bounded by the number of changed rows, never by the table size.
fn collect_changed(
    source: &impl TableInput,
    columns: &SideColumns,
    key_names: &[&str],
    hasher: &RowHasher,
    changed: &HashSet<u128>,
    projected_schema: &SchemaRef,
) -> Result<ChangedRows, TableDiffError> {
    let projection: Vec<usize> = columns
        .key
        .iter()
        .chain(columns.value.iter())
        .copied()
        .collect();

    let mut batches = Vec::new();
    let mut key_hashes = Vec::new();
    for_each_batch_with_key_hashes(source, &columns.key, key_names, hasher, |batch, hashes| {
        let mask: Vec<bool> = hashes.iter().map(|h| changed.contains(h)).collect();
        for (&keep, &key_hash) in mask.iter().zip(hashes) {
            if keep {
                key_hashes.push(key_hash);
            }
        }
        let projected = batch.project(&projection).map_err(|e| read_error(&e))?;
        push_filtered(&projected, mask, &mut batches)?;
        Ok(())
    })?;

    let batch = concat_or_empty(projected_schema, &batches)?;
    Ok(ChangedRows { batch, key_hashes })
}

/// One emitted cell-change record before the output batch is assembled.
struct CellRecord {
    /// The record's row index into the left changed batch, for `take`-ing the
    /// key columns after the records are sorted.
    left_row: u32,
    /// The compared column's rank in left-schema order, the secondary sort key.
    column_rank: usize,
    /// The compared column's name.
    column: String,
    old_value: Option<String>,
    new_value: Option<String>,
    change: &'static str,
}

/// The read-only context for the per-cell diff: schemas, key, per-side columns,
/// common value columns and hasher.
struct CellDiff<'a> {
    left_schema: &'a Schema,
    right_schema: &'a Schema,
    key: &'a [String],
    left_columns: &'a SideColumns,
    right_columns: &'a SideColumns,
    common_values: &'a [String],
    key_names: &'a [&'a str],
    hasher: &'a RowHasher,
    key_output_types: &'a [DataType],
    /// Worker threads for the two changed-row scans; `1` is the sequential
    /// path.
    threads: usize,
}

/// Per-cell diff of the changed rows, single-threaded (identical output to
/// [`diff_cells_streaming`]); ordered by rendered key, then left-schema column.
/// Kind rules: `docs/design/row-diff.md`, "Per-cell changes".
fn diff_cells(
    left: &impl TableInput,
    right: &impl TableInput,
    ctx: &CellDiff<'_>,
    changed: &HashSet<u128>,
) -> Result<RecordBatch, TableDiffError> {
    let out_schema = cells_changed_schema(ctx.left_schema, ctx.key);
    if changed.is_empty() {
        return Ok(RecordBatch::new_empty(out_schema));
    }

    let left_proj = projected_schema(ctx.left_schema, ctx.left_columns);
    let right_proj = projected_schema(ctx.right_schema, ctx.right_columns);
    let left_rows = collect_changed(
        left,
        ctx.left_columns,
        ctx.key_names,
        ctx.hasher,
        changed,
        &left_proj,
    )?;
    let right_rows = collect_changed(
        right,
        ctx.right_columns,
        ctx.key_names,
        ctx.hasher,
        changed,
        &right_proj,
    )?;

    let key_count = ctx.key.len();
    let right_pos: HashMap<u128, usize> = right_rows
        .key_hashes
        .iter()
        .enumerate()
        .map(|(row, &hash)| (hash, row))
        .collect();

    // Render the key columns of every left changed row once, for the sort key
    // and for `take`-ing the typed key columns into the output.
    let key_renders = render_key_rows(&left_rows.batch, key_count)?;

    // Compared columns in left-schema order (common_values is name-sorted).
    let mut ranks = Vec::with_capacity(ctx.common_values.len());
    for name in ctx.common_values {
        ranks.push(ctx.left_schema.index_of(name).map_err(|e| read_error(&e))?);
    }
    let mut order: Vec<usize> = (0..ctx.common_values.len()).collect();
    order.sort_by_key(|&j| ranks[j]);

    let opts = FormatOptions::default();
    let mut records: Vec<CellRecord> = Vec::new();
    for (column_rank, &j) in order.iter().enumerate() {
        let column = ColumnInputs {
            left_rows: &left_rows,
            right_rows: &right_rows,
            right_pos: &right_pos,
            hasher: ctx.hasher,
            key_count,
            column_rank,
            column_index: j,
            name: &ctx.common_values[j],
            opts: &opts,
        };
        emit_column_records(&column, &mut records)?;
    }

    records.sort_by(|a, b| {
        key_renders[a.left_row as usize]
            .cmp(&key_renders[b.left_row as usize])
            .then(a.column_rank.cmp(&b.column_rank))
    });

    build_cells_changed(&out_schema, &left_rows.batch, ctx.key_output_types, records)
}

/// The inputs `emit_column_records` needs for one compared column.
struct ColumnInputs<'a> {
    left_rows: &'a ChangedRows,
    right_rows: &'a ChangedRows,
    right_pos: &'a HashMap<u128, usize>,
    hasher: &'a RowHasher,
    key_count: usize,
    column_rank: usize,
    column_index: usize,
    name: &'a str,
    opts: &'a FormatOptions<'a>,
}

/// Compares one column across the paired changed rows and appends a record for
/// every differing cell. The change kind and rendering follow
/// `docs/design/row-diff.md`'s "Per-cell changes" section: a value domain or
/// timestamp-awareness mismatch is a type change, a differing value over the
/// hash's lossless normalization is a value change, and each side renders in
/// the common comparison form so a `value_changed` record never carries equal
/// renderings.
fn emit_column_records(
    column: &ColumnInputs<'_>,
    records: &mut Vec<CellRecord>,
) -> Result<(), TableDiffError> {
    let index = column.key_count + column.column_index;
    let left_dec = decoded(column.left_rows.batch.column(index))?;
    let right_dec = decoded(column.right_rows.batch.column(index))?;
    let left_dt = left_dec.data_type().clone();
    let right_dt = right_dec.data_type().clone();

    let is_type_change = value_domain(&left_dt) != value_domain(&right_dt)
        || timestamp_awareness_differs(&left_dt, &right_dt)
        || interval_variant_differs(&left_dt, &right_dt);

    let common = common_render_type(&left_dt, &right_dt);
    let (left_render, left_suffix) = prepare_render(&left_dec, common.as_ref())?;
    let (right_render, right_suffix) = prepare_render(&right_dec, common.as_ref())?;
    let left_renderer = SideRenderer::new(&left_render, column.opts)?;
    let right_renderer = SideRenderer::new(&right_render, column.opts)?;

    for left_row in 0..column.left_rows.batch.num_rows() {
        let Some(&right_row) = column.right_pos.get(&column.left_rows.key_hashes[left_row]) else {
            // A changed key is present once on each side by construction, so the
            // only way to miss here is a ~n²/2¹²⁸ hash collision; skip, not panic.
            continue;
        };
        let left_null = cell_is_null(&left_dec, left_row);
        let right_null = cell_is_null(&right_dec, right_row);
        let change = if left_null && right_null {
            continue;
        } else if left_null {
            CHANGE_BECAME_NON_NULL
        } else if right_null {
            CHANGE_BECAME_NULL
        } else {
            let left_hash = cell_hash(column.hasher, &left_dec, left_row)?;
            let right_hash = cell_hash(column.hasher, &right_dec, right_row)?;
            if left_hash == right_hash {
                continue;
            } else if is_type_change {
                CHANGE_TYPE
            } else {
                CHANGE_VALUE
            }
        };

        let name = column.name;
        let old_value = if left_null {
            None
        } else {
            Some(left_renderer.render(left_row, name)? + &left_suffix)
        };
        let new_value = if right_null {
            None
        } else {
            Some(right_renderer.render(right_row, name)? + &right_suffix)
        };
        check_distinct_renderings(change, old_value.as_deref(), new_value.as_deref(), name)?;
        // The output addresses each left changed row by a `u32` index (the
        // `take` indices); refuse if there are more than `u32` can address.
        let left_row = u32::try_from(left_row).map_err(|_| TableDiffError::TooManyChangedRows {
            rows: column.left_rows.batch.num_rows(),
        })?;
        records.push(CellRecord {
            left_row,
            column_rank: column.column_rank,
            column: name.to_string(),
            old_value,
            new_value,
            change,
        });
    }

    Ok(())
}

/// The projected schema of one side's changed rows: the key columns then the
/// common value columns, in that order.
fn projected_schema(schema: &Schema, columns: &SideColumns) -> SchemaRef {
    let fields: Vec<_> = columns
        .key
        .iter()
        .chain(columns.value.iter())
        .map(|&i| schema.fields()[i].clone())
        .collect();
    SchemaRef::new(Schema::new(fields))
}

/// Renders each row's key columns (timezone-stripped for timestamps) to a
/// nullable-string tuple, the primary sort key of the output.
fn render_key_rows(
    batch: &RecordBatch,
    key_count: usize,
) -> Result<Vec<Vec<Option<String>>>, TableDiffError> {
    let opts = FormatOptions::default();
    let mut columns = Vec::with_capacity(key_count);
    for position in 0..key_count {
        let decoded_column = decoded(batch.column(position))?;
        let (render, _suffix) = prepare_render(&decoded_column, None)?;
        columns.push((decoded_column, render));
    }

    let mut rows = vec![Vec::with_capacity(key_count); batch.num_rows()];
    for (position, (decoded_column, render)) in columns.iter().enumerate() {
        let column_name = batch.schema().field(position).name().clone();
        // Use the same renderer as the value cells, so a `Duration` key renders
        // through the sentinel-free ISO helper, not the Arrow formatter.
        let renderer = SideRenderer::new(render, &opts)?;
        for (row, out) in rows.iter_mut().enumerate() {
            let text = if cell_is_null(decoded_column, row) {
                None
            } else {
                Some(renderer.render(row, &column_name)?)
            };
            out.push(text);
        }
    }

    Ok(rows)
}

/// Assembles the per-cell diff output batch from the sorted records: the typed
/// key columns (`take`n from the left changed batch), then `column`,
/// `old_value`, `new_value`, `change`. Consumes `records` so each rendered
/// string is moved into the output arrays once, not cloned.
fn build_cells_changed(
    out_schema: &SchemaRef,
    left_batch: &RecordBatch,
    key_output_types: &[DataType],
    records: Vec<CellRecord>,
) -> Result<RecordBatch, TableDiffError> {
    let indices: UInt32Array = records.iter().map(|r| r.left_row).collect();

    let mut columns: Vec<ArrayRef> = Vec::with_capacity(key_output_types.len() + 4);
    for (position, output_type) in key_output_types.iter().enumerate() {
        let decoded_column = decoded(left_batch.column(position))?;
        let cast = arrow_cast::cast(&decoded_column, output_type).map_err(|e| read_error(&e))?;
        let taken = arrow_select::take::take(&cast, &indices, None).map_err(|e| read_error(&e))?;
        columns.push(taken);
    }

    let mut column_names = Vec::with_capacity(records.len());
    let mut old_values = Vec::with_capacity(records.len());
    let mut new_values = Vec::with_capacity(records.len());
    let mut changes = Vec::with_capacity(records.len());
    for record in records {
        column_names.push(record.column);
        old_values.push(record.old_value);
        new_values.push(record.new_value);
        changes.push(record.change);
    }

    columns.push(std::sync::Arc::new(StringArray::from_iter_values(
        column_names,
    )));
    columns.push(std::sync::Arc::new(StringArray::from_iter(old_values)));
    columns.push(std::sync::Arc::new(StringArray::from_iter(new_values)));
    columns.push(std::sync::Arc::new(StringArray::from_iter_values(changes)));

    RecordBatch::try_new(out_schema.clone(), columns).map_err(|e| read_error(&e))
}

// --- Parallel path: partition spills, the fused reads, the streaming cell pass

/// The schema of a projection of `schema` to `indices` (in that order): the
/// value-column schema each partition spill file carries, or the key-column
/// schema of the accumulated `left_keys` batch.
fn indices_schema(schema: &Schema, indices: &[usize]) -> SchemaRef {
    let fields: Vec<_> = indices
        .iter()
        .map(|&i| schema.fields()[i].clone())
        .collect();
    SchemaRef::new(Schema::new(fields))
}

/// Spill type: dictionaries unwrap to their value type and byte-view types become non-view,
/// since `take` retains the values array or buffers; large variants avoid `i32` overflow.
fn spill_field_type(data_type: &DataType) -> DataType {
    match decoded_type(data_type) {
        DataType::Utf8View => DataType::LargeUtf8,
        DataType::BinaryView => DataType::LargeBinary,
        other => other,
    }
}

/// The spill schema for a projection: [`indices_schema`] with byte-view columns
/// mapped to their non-view type (see [`spill_field_type`]).
fn spill_schema(schema: &Schema, indices: &[usize]) -> SchemaRef {
    let fields: Vec<_> = indices
        .iter()
        .map(|&i| {
            let field = &schema.fields()[i];
            field
                .as_ref()
                .clone()
                .with_data_type(spill_field_type(field.data_type()))
        })
        .collect();
    SchemaRef::new(Schema::new(fields))
}

/// Casts each column of `batch` whose type differs from `schema` to `schema`'s
/// type -- the byte-view columns (compacted) and the dictionary columns (decoded
/// to their value type) that [`spill_field_type`] rewrites -- leaving the rest
/// shared.
fn cast_batch_to(batch: &RecordBatch, schema: &SchemaRef) -> Result<RecordBatch, TableDiffError> {
    let mut columns = Vec::with_capacity(batch.num_columns());
    for (column, field) in batch.columns().iter().zip(schema.fields()) {
        if column.data_type() == field.data_type() {
            columns.push(column.clone());
        } else {
            columns.push(arrow_cast::cast(column, field.data_type()).map_err(|e| read_error(&e))?);
        }
    }
    RecordBatch::try_new(schema.clone(), columns).map_err(|e| read_error(&e))
}

/// One side's changed value rows, spilled by key-hash partition to anonymous
/// [`crate::spool`] IPC files so the cell pass holds one partition at a time.
struct SideSpill {
    files: Vec<File>,
    /// Per partition, the key hash of each spilled row in spill order.
    key_hashes: Vec<Vec<u128>>,
}

/// The left side's spill, each changed row's global scan-order index per
/// partition (the output's tiebreak and its index into `left_keys`), and the
/// key columns of every changed row.
struct LeftSpill {
    spill: SideSpill,
    global_index: Vec<Vec<u32>>,
    left_keys: RecordBatch,
}

/// Rows a partition buffers before a spill flush coalesces them into one larger
/// IPC batch, so each partition file holds few batches and the read-back is cheap.
const SPILL_FLUSH_ROWS: usize = 65_536;

/// The spill flush threshold. A test can override it per-thread to force a
/// mid-stream flush on a small input; production always uses [`SPILL_FLUSH_ROWS`].
fn spill_flush_rows() -> usize {
    #[cfg(test)]
    if let Some(value) = SPILL_FLUSH_ROWS_OVERRIDE.with(std::cell::Cell::get) {
        return value;
    }
    SPILL_FLUSH_ROWS
}

/// A batch's selected rows grouped by key-hash partition, row order kept within
/// a partition: `rows[bounds[p]..bounds[p + 1]]` are partition `p`'s rows, with
/// their key hashes, their ranks among the selected rows, and, once
/// [`Routed::take_values`] has run, their value columns.
struct Routed {
    rows: Vec<u32>,
    ranks: Vec<u32>,
    key_hashes: Vec<u128>,
    bounds: Vec<usize>,
    values: Option<RecordBatch>,
}

impl Routed {
    /// Groups the rows `selected` marks, each keyed by `key_hash(row)`, with a
    /// counting sort; a batch too long for the `u32` row indices is refused.
    // `selected.len()` fits `u32`, so every row index and rank does.
    #[allow(clippy::cast_possible_truncation)]
    fn group(
        partitions: usize,
        selected: &[bool],
        key_hash: impl Fn(usize) -> u128,
    ) -> Result<Self, TableDiffError> {
        if u32::try_from(selected.len()).is_err() {
            return Err(TableDiffError::TooManyChangedRows {
                rows: selected.len(),
            });
        }
        let chosen = || (0..selected.len()).filter(|&row| selected[row]);
        let mut bounds = vec![0; partitions + 1];
        for row in chosen() {
            bounds[partition_of(key_hash(row), partitions) + 1] += 1;
        }
        for partition in 1..=partitions {
            bounds[partition] += bounds[partition - 1];
        }
        let total = bounds[partitions];
        let mut next = bounds.clone();
        let mut routed = Self {
            rows: vec![0; total],
            ranks: vec![0; total],
            key_hashes: vec![0; total],
            bounds,
            values: None,
        };
        for (rank, row) in chosen().enumerate() {
            let hash = key_hash(row);
            let slot = &mut next[partition_of(hash, partitions)];
            routed.rows[*slot] = row as u32;
            routed.ranks[*slot] = rank as u32;
            routed.key_hashes[*slot] = hash;
            *slot += 1;
        }
        Ok(routed)
    }

    /// Takes the routed rows' `value_columns` in partition order with one
    /// reorder `take`, cast to `schema` so a spilled partition holds only its own
    /// rows' data (see [`spill_field_type`]).
    fn take_values(
        &mut self,
        batch: &RecordBatch,
        value_columns: &[usize],
        schema: &SchemaRef,
    ) -> Result<(), TableDiffError> {
        if self.rows.is_empty() {
            return Ok(());
        }
        let values = accum!("spill route (take + cast), summed over threads", {
            let indices = UInt32Array::from(self.rows.clone());
            let projected = batch.project(value_columns).map_err(|e| read_error(&e))?;
            let taken = arrow_select::take::take_record_batch(&projected, &indices)
                .map_err(|e| read_error(&e))?;
            cast_batch_to(&taken, schema)?
        });
        self.values = Some(values);
        Ok(())
    }
}

/// One partition's spill file, the slices buffered for its next coalesced
/// write, and the key hash of every row routed to it, in write order.
struct PartitionSpill {
    file: File,
    writer: crate::spool::SpoolWriter,
    buffer: Vec<RecordBatch>,
    buffered_rows: usize,
    key_hashes: Vec<u128>,
    #[cfg(test)]
    fail_writes: bool,
}

impl PartitionSpill {
    /// Coalesces the buffered slices into a single batch and writes it, so the
    /// file holds few, large batches.
    fn flush(&mut self, schema: &SchemaRef) -> Result<(), TableDiffError> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let batches = std::mem::take(&mut self.buffer);
        self.buffered_rows = 0;
        let coalesced = concat_or_empty(schema, &batches)?;
        let outcome = accum!(
            "spill write, summed over threads",
            self.writer.write(&coalesced)
        );
        #[cfg(test)]
        let outcome = inject_spill_write_failure(self.fail_writes, outcome);
        outcome.map_err(|e| crate::spool::error("write to", &e))
    }
}

/// One side's per-partition spill files, written by whichever thread routes a
/// batch, each partition under its own lock. A lock poisoned by a panicking
/// writer is taken anyway: that panic fails the diff when its worker is joined.
struct SpillSink {
    parts: Vec<Mutex<PartitionSpill>>,
    schema: SchemaRef,
    flush_rows: usize,
}

impl SpillSink {
    fn open(partitions: usize, schema: &SchemaRef) -> Result<Self, TableDiffError> {
        let mut parts = Vec::with_capacity(partitions);
        for _ in 0..partitions {
            let (file, writer) = crate::spool::open(schema)?;
            parts.push(Mutex::new(PartitionSpill {
                file,
                writer,
                buffer: Vec::new(),
                buffered_rows: 0,
                key_hashes: Vec::new(),
                #[cfg(test)]
                fail_writes: FAIL_SPILL_WRITE.with(std::cell::Cell::get),
            }));
        }
        Ok(Self {
            parts,
            schema: schema.clone(),
            flush_rows: spill_flush_rows(),
        })
    }

    /// Buffers each partition's contiguous slice of `routed` (zero-copy),
    /// flushing a partition once it holds the flush threshold's rows.
    fn write(&self, routed: &Routed) -> Result<(), TableDiffError> {
        let Some(values) = &routed.values else {
            return Ok(());
        };
        for (part, bounds) in self.parts.iter().zip(routed.bounds.windows(2)) {
            let (start, end) = (bounds[0], bounds[1]);
            if start == end {
                continue;
            }
            let mut part = part.lock().unwrap_or_else(PoisonError::into_inner);
            part.buffer.push(values.slice(start, end - start));
            part.buffered_rows += end - start;
            part.key_hashes
                .extend_from_slice(&routed.key_hashes[start..end]);
            if part.buffered_rows >= self.flush_rows {
                part.flush(&self.schema)?;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<SideSpill, TableDiffError> {
        let mut files = Vec::with_capacity(self.parts.len());
        let mut key_hashes = Vec::with_capacity(self.parts.len());
        for part in self.parts {
            let mut part = part.into_inner().unwrap_or_else(PoisonError::into_inner);
            part.flush(&self.schema)?;
            part.writer
                .finish()
                .map_err(|e| crate::spool::error("finish writing", &e))?;
            files.push(part.file);
            key_hashes.push(part.key_hashes);
        }
        Ok(SideSpill { files, key_hashes })
    }
}

/// Re-reads one spilled partition file into its value batches (empty when the
/// partition spilled no rows). The batches are concatenated one column at a
/// time in [`plan_columns`], never all at once, so the read never holds a second
/// full copy of the partition.
fn read_partition_batches(file: &File) -> Result<Vec<RecordBatch>, TableDiffError> {
    let reader = crate::spool::reopen(file)?;
    let mut batches = Vec::new();
    for batch in reader {
        batches.push(batch.map_err(|e| read_error(&e))?);
    }
    Ok(batches)
}

/// Decodes and concatenates one value column across a partition's batches.
fn concat_decoded_column(
    batches: &[RecordBatch],
    column: usize,
) -> Result<ArrayRef, TableDiffError> {
    let decoded_cols: Vec<ArrayRef> = batches
        .iter()
        .map(|batch| decoded(batch.column(column)))
        .collect::<Result<_, _>>()?;
    let refs: Vec<&dyn Array> = decoded_cols.iter().map(AsRef::as_ref).collect();
    arrow_select::concat::concat(&refs).map_err(|e| read_error(&e))
}

/// Target rows per bucket of a [`KeyIndex`] directory.
const INDEX_BUCKET_ROWS: usize = 8;

/// A [`KeyIndex`] count's flag bit: some other-side row of this key had a
/// different row hash. The low bits count the other side's rows of the key.
const ROW_DIFFERS: u64 = 1 << 63;

/// One side's `(key_hash, row_hash)` rows sorted per partition, with a directory
/// per partition from a hash's top `bits` bits to its bucket's first row, so a
/// lookup binary-searches a bucket of about [`INDEX_BUCKET_ROWS`] rows; and, at
/// each key's first row, a count of the other side's rows of that key.
struct KeyIndex {
    parts: Vec<HashPartition>,
    dirs: Vec<Vec<usize>>,
    bits: Vec<u32>,
    counts: Vec<Vec<AtomicU64>>,
}

/// How [`KeyIndex::tally`] found an other-side row's key.
#[derive(Debug, PartialEq)]
enum Tally {
    /// The key is not on the indexed side.
    Absent,
    /// The key is on the indexed side once, with a different row hash; the
    /// key's count is at `slot` (see [`KeyIndex::repeated`]).
    Changed { partition: usize, slot: usize },
    /// Any other key on the indexed side.
    Present,
}

impl KeyIndex {
    /// Sorts and indexes each partition on its own thread.
    fn build(parts: Vec<HashPartition>) -> Result<Self, TableDiffError> {
        let built = std::thread::scope(|scope| {
            let handles = parts
                .into_iter()
                .map(|mut part| {
                    scope.spawn(move || -> Result<_, TableDiffError> {
                        part.sort_unstable_by_key(|&(key, _)| key);
                        let bits = (part.len() / INDEX_BUCKET_ROWS)
                            .checked_ilog2()
                            .unwrap_or(0);
                        let mut dir = vec![0usize; (1 << bits) + 1];
                        for &(key, _) in &part {
                            dir[bucket_of(key, bits) + 1] += 1;
                        }
                        for bucket in 1..dir.len() {
                            dir[bucket] += dir[bucket - 1];
                        }
                        let counts = (0..part.len()).map(|_| AtomicU64::new(0)).collect();
                        Ok((part, dir, bits, counts))
                    })
                })
                .collect();
            join_results(handles)
        })?;
        let mut index = Self {
            parts: Vec::with_capacity(built.len()),
            dirs: Vec::with_capacity(built.len()),
            bits: Vec::with_capacity(built.len()),
            counts: Vec::with_capacity(built.len()),
        };
        for (part, dir, bits, counts) in built {
            index.parts.push(part);
            index.dirs.push(dir);
            index.bits.push(bits);
            index.counts.push(counts);
        }
        Ok(index)
    }

    /// Counts one other-side row of `key` against the key's first indexed row
    /// and reports how the key was found.
    fn tally(&self, key: u128, row_hash: u128) -> Tally {
        let partition = partition_of(key, self.parts.len());
        let (dir, bucket) = (&self.dirs[partition], bucket_of(key, self.bits[partition]));
        let start = dir[bucket];
        let rows = &self.parts[partition][start..dir[bucket + 1]];
        let at = rows.partition_point(|&(k, _)| k < key);
        let [(k, indexed_hash), rest @ ..] = &rows[at..] else {
            return Tally::Absent;
        };
        if *k != key {
            return Tally::Absent;
        }
        let count = &self.counts[partition][start + at];
        count.fetch_add(1, Ordering::Relaxed);
        if rest.first().is_some_and(|&(next, _)| next == key) || *indexed_hash == row_hash {
            return Tally::Present;
        }
        count.fetch_or(ROW_DIFFERS, Ordering::Relaxed);
        Tally::Changed {
            partition,
            slot: start + at,
        }
    }

    /// Whether the other side has tallied more than one row of the key whose
    /// count is at `slot`.
    fn repeated(&self, partition: usize, slot: usize) -> bool {
        self.counts[partition][slot].load(Ordering::Relaxed) & !ROW_DIFFERS > 1
    }
}

/// The directory bucket of `key`: its top `bits` bits (bucket 0 when `bits` is 0).
// The shifted value has at most `bits` (< 64) significant bits.
#[allow(clippy::cast_possible_truncation)]
fn bucket_of(key: u128, bits: u32) -> usize {
    key.checked_shr(128 - bits).unwrap_or(0) as usize
}

/// Classifies every key from the indexed left and the right's tallies, one
/// partition per worker: a left key's right count is its tally, and a right key
/// absent from the left is counted in `absent`.
fn classify_indexed(index: KeyIndex, absent: AbsentKeys) -> Result<Classified, TableDiffError> {
    let absent = absent
        .into_iter()
        .map(|part| part.into_inner().unwrap_or_else(PoisonError::into_inner));
    let jobs = index.parts.into_iter().zip(index.counts).zip(absent);
    let partials = std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .map(|((left, counts), absent)| {
                scope.spawn(move || -> Result<Classified, TableDiffError> {
                    Ok(classify_partition(&left, counts, &absent))
                })
            })
            .collect();
        join_results(handles)
    })?;
    Ok(combine_classified(partials))
}

/// [`classify_indexed`]'s work for one partition, by [`classify`]'s rules.
fn classify_partition(
    left: &[(u128, u128)],
    counts: Vec<AtomicU64>,
    absent: &HashMap<u128, FirstRow>,
) -> Classified {
    let mut result = Classified {
        added: HashSet::new(),
        removed: HashSet::new(),
        changed: Vec::new(),
        duplicates: HashMap::new(),
    };
    let counts: Vec<u64> = counts.into_iter().map(AtomicU64::into_inner).collect();
    let mut start = 0;
    while start < left.len() {
        let key = left[start].0;
        let end = start + left[start..].partition_point(|&(k, _)| k == key);
        let (left_count, tally) = (end - start, counts[start]);
        let right_count = usize::try_from(tally & !ROW_DIFFERS).unwrap_or(usize::MAX);
        if left_count > 1 || right_count > 1 {
            result.duplicates.insert(key, (left_count, right_count));
        } else if right_count == 0 {
            result.removed.insert(key);
        } else if tally & ROW_DIFFERS != 0 {
            result.changed.push(key);
        }
        start = end;
    }
    for (&key, first) in absent {
        if first.count > 1 {
            let count = usize::try_from(first.count).unwrap_or(usize::MAX);
            result.duplicates.insert(key, (0, count));
        } else {
            result.added.insert(key);
        }
    }
    result
}

/// A right key absent from the left: the position of its first row seen so
/// far, and how many right rows carry it.
struct FirstRow {
    at: u64,
    count: u64,
}

/// Per key-hash partition, every right key absent from the left.
type AbsentKeys = Vec<Mutex<HashMap<u128, FirstRow>>>;

/// A right batch's added candidates: the position of its first row, the key
/// columns, indices and key hashes of rows whose key is absent from the left, and,
/// at full width, the rows at `full_rows` (key not repeated when last compacted).
struct Candidate {
    at: u64,
    keys: RecordBatch,
    rows: Vec<usize>,
    hashes: Vec<u128>,
    full: RecordBatch,
    full_rows: Vec<usize>,
}

/// The kept candidates, split into those still holding full-width rows and
/// those holding key columns only; the full-width rows; and how many of those
/// have since been superseded by an earlier row of their key or seen their key
/// repeated.
#[derive(Default)]
struct CandidateStore {
    live: Vec<Candidate>,
    settled: Vec<Candidate>,
    rows: usize,
    stale: usize,
    /// Full-width rows re-scanned across compaction calls.
    #[cfg(test)]
    scanned: usize,
    /// Candidates visited across compaction calls.
    #[cfg(test)]
    visited: usize,
}

impl CandidateStore {
    fn into_candidates(mut self) -> Vec<Candidate> {
        self.live.append(&mut self.settled);
        self.live
    }
}

/// The right side's rows captured during its only read on the parallel path.
struct RightCapture {
    candidates: Vec<Candidate>,
    spill: SideSpill,
}

/// The per-batch step of the right side's parallel hash pass, run on the workers
/// against the indexed left. See `docs/design/row-diff.md`, "Algorithm".
struct RightFuse<'a> {
    index: &'a KeyIndex,
    key_columns: &'a [usize],
    value_columns: &'a [usize],
    value_schema: &'a SchemaRef,
    spill: SpillSink,
    candidates: Mutex<CandidateStore>,
    absent: AbsentKeys,
}

impl RightFuse<'_> {
    fn visit(
        &self,
        at: u64,
        batch: &RecordBatch,
        pairs: &[(u128, u128, bool)],
    ) -> Result<(), TableDiffError> {
        let partitions = self.absent.len();
        let (mut changed, mut changed_slots) = (vec![false; pairs.len()], Vec::new());
        let mut absent_rows: Vec<Vec<usize>> = vec![Vec::new(); partitions];
        for (row, &(key_hash, row_hash, _)) in pairs.iter().enumerate() {
            match self.index.tally(key_hash, row_hash) {
                Tally::Absent => absent_rows[partition_of(key_hash, partitions)].push(row),
                Tally::Changed { partition, slot } => changed_slots.push((row, partition, slot)),
                Tally::Present => {}
            }
        }
        // A key the right has repeated by the end of this batch is a duplicate,
        // never compared; only a repeat in a later batch finds its row spilled.
        for (row, partition, slot) in changed_slots {
            changed[row] = !self.index.repeated(partition, slot);
        }
        let (mut kept, mut stale) = (Vec::new(), 0);
        for (part, rows) in self.absent.iter().zip(&absent_rows) {
            if rows.is_empty() {
                continue;
            }
            let mut part = part.lock().unwrap_or_else(PoisonError::into_inner);
            for &row in rows {
                let row_at = at + row as u64;
                match part.entry(pairs[row].0) {
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(FirstRow {
                            at: row_at,
                            count: 1,
                        });
                        kept.push(row);
                    }
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        let first = entry.get_mut();
                        first.count += 1;
                        stale += usize::from(first.count == 2);
                        // `row_at` is unique per row, so it never equals `first.at`.
                        if row_at < first.at {
                            first.at = row_at;
                            kept.push(row);
                            stale += 1;
                        }
                    }
                }
            }
        }
        drop(absent_rows);
        if !kept.is_empty() {
            kept.sort_unstable();
            let mut mask = vec![false; pairs.len()];
            for &row in &kept {
                mask[row] = true;
            }
            let rows = arrow_select::filter::filter_record_batch(batch, &BooleanArray::from(mask))
                .map_err(|e| read_error(&e))
                .and_then(|rows| owned_batch(rows, pairs.len()))?;
            let hashes = kept.iter().map(|&row| pairs[row].0).collect();
            let candidate = Candidate {
                at,
                keys: rows.project(self.key_columns).map_err(|e| read_error(&e))?,
                full_rows: (0..kept.len()).collect(),
                rows: kept,
                hashes,
                full: rows,
            };
            self.keep(candidate, stale)?;
        } else if stale > 0 {
            // `compact_if_stale` leaves `stale * 2 <= rows`, so a zero count is a no-op.
            self.keep_stale(stale)?;
        }
        let mut routed = Routed::group(partitions, &changed, |row| pairs[row].0)?;
        drop(changed);
        routed.take_values(batch, self.value_columns, self.value_schema)?;
        self.spill.write(&routed)
    }

    /// Stores `candidate` and counts `stale` kept rows (see [`Self::keep_stale`]).
    fn keep(&self, candidate: Candidate, stale: usize) -> Result<(), TableDiffError> {
        let mut store = self
            .candidates
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        store.rows += candidate.rows.len();
        store.live.push(candidate);
        self.compact_if_stale(&mut store, stale)
    }

    /// Counts `stale` kept rows, compacting the store when needed.
    fn keep_stale(&self, stale: usize) -> Result<(), TableDiffError> {
        let mut store = self
            .candidates
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.compact_if_stale(&mut store, stale)
    }

    /// Once stale rows outnumber half the full-width ones, drops every
    /// full-width row that is no longer its key's first or whose key has
    /// repeated, so full-width rows are held for at most about twice the keys
    /// that could still be added.
    fn compact_if_stale(
        &self,
        store: &mut CandidateStore,
        stale: usize,
    ) -> Result<(), TableDiffError> {
        store.stale += stale;
        if store.stale * 2 <= store.rows {
            return Ok(());
        }
        let partitions = self.absent.len();
        let mut rows = 0;
        for mut candidate in std::mem::take(&mut store.live) {
            let before = candidate.full_rows.len();
            #[cfg(test)]
            {
                store.scanned += before;
                store.visited += 1;
            }
            let mut full_mask = Vec::with_capacity(before);
            for &i in &candidate.full_rows {
                let hash = candidate.hashes[i];
                let part = self.absent[partition_of(hash, partitions)]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let at = candidate.at + candidate.rows[i] as u64;
                full_mask.push(part.get(&hash).is_some_and(|e| e.at == at && e.count == 1));
            }
            let mut keep = full_mask.iter();
            candidate
                .full_rows
                .retain(|_| keep.next().copied().unwrap_or(false));
            let full = arrow_select::filter::filter_record_batch(
                &candidate.full,
                &BooleanArray::from(full_mask),
            )
            .map_err(|e| read_error(&e))?;
            candidate.full = owned_batch(full, before)?;
            if candidate.full_rows.len() * 2 <= candidate.rows.len() {
                candidate.keys = unshared_batch(candidate.keys.clone())?;
            }
            rows += candidate.full_rows.len();
            if candidate.full_rows.is_empty() {
                store.settled.push(candidate);
            } else {
                store.live.push(candidate);
            }
        }
        store.rows = rows;
        store.stale = 0;
        Ok(())
    }
}

/// Materializes the added rows and the right side's duplicate capture from the
/// right's added candidates, in input order; `key_ctx` reads a candidate's key
/// columns.
fn materialize_candidates(
    mut candidates: Vec<Candidate>,
    key_ctx: &Materialize<'_>,
    schema: &SchemaRef,
    added: &HashSet<u128>,
    pending_dups: &mut HashSet<u128>,
) -> Result<(RecordBatch, DupCapture), TableDiffError> {
    candidates.sort_unstable_by_key(|candidate| candidate.at);
    let mut out = MaterializeOut::default();
    for candidate in candidates {
        let (keys, hashes) = (&candidate.keys, &candidate.hashes);
        let none = vec![false; hashes.len()];
        materialize_batch(
            keys,
            hashes,
            none,
            0..hashes.len(),
            key_ctx,
            pending_dups,
            &mut out,
        )?;
        let mask = candidate
            .full_rows
            .iter()
            .map(|&i| added.contains(&hashes[i]))
            .collect();
        push_filtered(&candidate.full, mask, &mut out.selected)?;
    }
    Ok((concat_or_empty(schema, &out.selected)?, out.capture))
}

/// A left batch's rows as the fused re-read acts on them, classified on a
/// worker: the removed rows, the rows whose key is a duplicate, and the changed
/// rows routed to their partitions.
struct LeftRows {
    removed: Vec<usize>,
    dup_rows: Vec<usize>,
    changed: Routed,
}

/// The inputs of the parallel path's one re-read of the left side.
struct LeftReread<'a> {
    ctx: &'a Materialize<'a>,
    classified: &'a Classified,
    changed: &'a HashSet<u128>,
    value_schema: &'a SchemaRef,
    key_schema: &'a SchemaRef,
    threads: usize,
    partitions: usize,
}

impl LeftReread<'_> {
    /// Classifies one batch's rows and routes its changed rows (on a worker).
    fn prepare(&self, batch: &RecordBatch, hashes: &[u128]) -> Result<LeftRows, TableDiffError> {
        let (mut removed, mut dup_rows) = (Vec::new(), Vec::new());
        let mut changed_mask = vec![false; hashes.len()];
        for (row, &key_hash) in hashes.iter().enumerate() {
            if self.classified.removed.contains(&key_hash) {
                removed.push(row);
            } else if self.classified.duplicates.contains_key(&key_hash) {
                dup_rows.push(row);
            } else if self.changed.contains(&key_hash) {
                changed_mask[row] = true;
            }
        }
        let mut changed = Routed::group(self.partitions, &changed_mask, |row| hashes[row])?;
        drop(changed_mask);
        changed.take_values(batch, &self.ctx.columns.value, self.value_schema)?;
        Ok(LeftRows {
            removed,
            dup_rows,
            changed,
        })
    }
}

/// The parallel path's only re-read of the left side, fusing the materialize
/// and cell-spill passes: filters the removed rows, captures the pending
/// duplicate keys, and spills the changed rows' value columns by partition with
/// their key columns and global scan-order indices. The scan-order bookkeeping
/// runs on this thread in batch order.
// The global index counts changed rows, which the caller has checked fit `u32`.
#[allow(clippy::cast_possible_truncation)]
fn reread_left(
    source: &impl TableInput,
    plan: &LeftReread<'_>,
    pending_dups: &mut HashSet<u128>,
) -> Result<(RecordBatch, DupCapture, LeftSpill), TableDiffError> {
    let sink = SpillSink::open(plan.partitions, plan.value_schema)?;
    let mut removed = MaterializeOut::default();
    let mut global_index: Vec<Vec<u32>> = vec![Vec::new(); plan.partitions];
    let mut key_batches = Vec::new();
    let mut counter: u32 = 0;
    let key_columns = &plan.ctx.columns.key;
    for_each_batch_key_hashed_parallel(
        source,
        key_columns,
        plan.ctx.key_names,
        plan.ctx.hasher,
        plan.threads,
        |batch, hashes| plan.prepare(batch, hashes),
        |batch, hashes, rows| {
            let mask = |selected: &mut dyn Iterator<Item = usize>| {
                let mut mask = vec![false; batch.num_rows()];
                selected.for_each(|row| mask[row] = true);
                mask
            };
            let removed_mask = mask(&mut rows.removed.into_iter());
            let ctx = plan.ctx;
            materialize_batch(
                batch,
                hashes,
                removed_mask,
                rows.dup_rows,
                ctx,
                pending_dups,
                &mut removed,
            )?;
            let changed = rows.changed;
            if changed.rows.is_empty() {
                return Ok(());
            }
            for (index, bounds) in global_index.iter_mut().zip(changed.bounds.windows(2)) {
                let ranks = &changed.ranks[bounds[0]..bounds[1]];
                index.extend(ranks.iter().map(|&rank| counter + rank));
            }
            counter += changed.rows.len() as u32;
            let changed_mask = mask(&mut changed.rows.iter().map(|&row| row as usize));
            let keys = batch.project(key_columns).map_err(|e| read_error(&e))?;
            push_filtered(&keys, changed_mask, &mut key_batches)?;
            sink.write(&changed)
        },
    )?;
    let rows_removed = concat_or_empty(&source.schema(), &removed.selected)?;
    let left_spill = LeftSpill {
        spill: sink.finish()?,
        global_index,
        left_keys: concat_or_empty(plan.key_schema, &key_batches)?,
    };
    Ok((rows_removed, removed.capture, left_spill))
}

/// One compared column of a partition, decoded and prepared for rendering once
/// so the parallel row loop only creates per-worker formatters over it.
struct ColumnPlan {
    column_rank: usize,
    name: String,
    left_dec: ArrayRef,
    right_dec: ArrayRef,
    left_render: ArrayRef,
    right_render: ArrayRef,
    left_suffix: String,
    right_suffix: String,
    is_type_change: bool,
    compare: CellCompare,
}

/// How [`changed_mask`] decides which of a column's cells changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellCompare {
    /// One `distinct` kernel call: both sides decode to one [`kernel_comparable`]
    /// type.
    Kernel,
    /// A type change, over which [`hash_cell`] writes a different tag or flag for
    /// every non-null pair, so a cell changed unless both sides are null.
    TypeChange,
    /// The per-cell [`hash_cell`] comparison, for every other pair.
    PerCell,
}

/// Decodes and prepares every compared column of a partition, in output
/// (left-schema) column order.
fn plan_columns(
    left_batches: &[RecordBatch],
    right_batches: &[RecordBatch],
    order: &[usize],
    common_values: &[String],
) -> Result<Vec<ColumnPlan>, TableDiffError> {
    let mut plans = Vec::with_capacity(order.len());
    for (column_rank, &j) in order.iter().enumerate() {
        let left_dec = concat_decoded_column(left_batches, j)?;
        let right_dec = concat_decoded_column(right_batches, j)?;
        let left_dt = left_dec.data_type().clone();
        let right_dt = right_dec.data_type().clone();
        let is_type_change = value_domain(&left_dt) != value_domain(&right_dt)
            || timestamp_awareness_differs(&left_dt, &right_dt)
            || interval_variant_differs(&left_dt, &right_dt);
        let compare = if is_type_change {
            CellCompare::TypeChange
        } else if kernel_comparable(&left_dt, &right_dt) {
            CellCompare::Kernel
        } else {
            CellCompare::PerCell
        };
        let common = common_render_type(&left_dt, &right_dt);
        let (left_render, left_suffix) = prepare_render(&left_dec, common.as_ref())?;
        let (right_render, right_suffix) = prepare_render(&right_dec, common.as_ref())?;
        plans.push(ColumnPlan {
            column_rank,
            name: common_values[j].clone(),
            left_dec,
            right_dec,
            left_render,
            right_render,
            left_suffix,
            right_suffix,
            is_type_change,
            compare,
        });
    }
    Ok(plans)
}

/// Whether a column's two decoded types can take [`CellCompare::Kernel`]: one type,
/// from an explicit list of those whose `distinct` equality (after
/// [`canonical_floats`] for a float) is [`hash_cell`]'s.
fn kernel_comparable(left: &DataType, right: &DataType) -> bool {
    left == right
        && matches!(
            left,
            DataType::Null
                | DataType::Boolean
                | DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float16
                | DataType::Float32
                | DataType::Float64
                | DataType::Decimal32(_, _)
                | DataType::Decimal64(_, _)
                | DataType::Decimal128(_, _)
                | DataType::Decimal256(_, _)
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
                | DataType::FixedSizeBinary(_)
                | DataType::Timestamp(_, _)
                | DataType::Date32
                | DataType::Date64
                | DataType::Time32(_)
                | DataType::Time64(_)
                | DataType::Duration(_)
                | DataType::Interval(_)
        )
}

/// A float column widened to `Float64` with every NaN folded to one NaN and `-0.0`
/// to `0.0`, so bitwise equality, the kernel's float equality, is [`hash_float`]'s.
fn canonical_floats(array: &ArrayRef) -> Result<ArrayRef, TableDiffError> {
    let wide = arrow_cast::cast(array, &DataType::Float64).map_err(|e| read_error(&e))?;
    let folded: Float64Array = wide
        .as_primitive::<Float64Type>()
        .unary(|v| if v.is_nan() { f64::NAN } else { v + 0.0 });
    Ok(Arc::new(folded))
}

/// The changed-cell mask of left rows `lo..lo + right_rows.len()`: bit `i` is set
/// when left row `lo + i` and right row `right_rows[i]` differ under [`hash_cell`]
/// (null only equals null), and unset for a null (unpaired) index. Every
/// [`CellCompare`] arm gives the mask the per-cell arm gives. Memory: one bit per row
/// for the mask, plus, on the kernel arm, a `take`n copy of the right
/// column for this row range (a float column also widened to `Float64` on both sides).
fn changed_mask(
    plan: &ColumnPlan,
    hasher: &RowHasher,
    lo: usize,
    right_rows: &UInt32Array,
) -> Result<BooleanBuffer, TableDiffError> {
    let len = right_rows.len();
    let changed = match plan.compare {
        CellCompare::TypeChange => BooleanBuffer::collect_bool(len, |i| {
            !cell_is_null(&plan.left_dec, lo + i)
                || (right_rows.is_valid(i)
                    && !cell_is_null(&plan.right_dec, right_rows.value(i) as usize))
        }),
        CellCompare::Kernel => {
            let left = plan.left_dec.slice(lo, len);
            let right = arrow_select::take::take(&plan.right_dec, right_rows, None)
                .map_err(|e| read_error(&e))?;
            let (left, right) = if is_float(left.data_type()) {
                (canonical_floats(&left)?, canonical_floats(&right)?)
            } else {
                (left, right)
            };
            let distinct = arrow_ord::cmp::distinct(&left, &right);
            distinct.map_err(|e| read_error(&e))?.values().clone()
        }
        CellCompare::PerCell => {
            let mut mask = BooleanBufferBuilder::new(len);
            for (i, right_row) in right_rows.iter().enumerate() {
                let Some(right_row) = right_row else {
                    mask.append(false);
                    continue;
                };
                let (row, right_row) = (lo + i, right_row as usize);
                let changed = match (
                    cell_is_null(&plan.left_dec, row),
                    cell_is_null(&plan.right_dec, right_row),
                ) {
                    (true, true) => false,
                    (false, false) => {
                        cell_hash(hasher, &plan.left_dec, row)?
                            != cell_hash(hasher, &plan.right_dec, right_row)?
                    }
                    _ => true,
                };
                mask.append(changed);
            }
            return Ok(mask.finish());
        }
    };
    Ok(match right_rows.nulls() {
        Some(paired) => &changed & paired.inner(),
        None => changed,
    })
}

/// One key-hash partition's paired changed rows: each side's read-back value
/// batches and per-row key hashes (in spill order), plus the left rows' global
/// scan-order indices.
struct PartitionData<'a> {
    left_batches: &'a [RecordBatch],
    left_key_hashes: &'a [u128],
    left_global_index: &'a [u32],
    right_batches: &'a [RecordBatch],
    right_key_hashes: &'a [u128],
}

/// The invariants the cell emit needs across every partition: the output column
/// order, the common column names, the shared hasher, and the worker count.
struct EmitPlan<'a> {
    order: &'a [usize],
    common_values: &'a [String],
    hasher: &'a RowHasher,
    threads: usize,
}

/// Emits the changed-cell chunks for one partition, comparing and rendering its
/// rows across `threads` workers (split by row range). The change kind and
/// rendering follow [`emit_column_records`]; each emitted cell carries its row's
/// global scan-order index so the output can be reassembled in [`diff_cells`]'s
/// order.
// `row as u32` indexes a partition's right rows, checked below to fit `u32`.
#[allow(clippy::cast_possible_truncation)]
fn emit_partition(
    data: &PartitionData<'_>,
    plan: &EmitPlan<'_>,
) -> Result<Vec<WorkerCells>, TableDiffError> {
    let n_left = data.left_key_hashes.len();
    if n_left == 0 {
        return Ok(Vec::new());
    }
    let n_right = data.right_key_hashes.len();
    if u32::try_from(n_right).is_err() {
        return Err(TableDiffError::TooManyChangedRows { rows: n_right });
    }
    let right_pos: HashMap<u128, u32> = data
        .right_key_hashes
        .iter()
        .enumerate()
        .map(|(row, &hash)| (hash, row as u32))
        .collect();
    let right_rows: UInt32Array = data
        .left_key_hashes
        .iter()
        .map(|hash| right_pos.get(hash).copied())
        .collect();
    let plans = plan_columns(
        data.left_batches,
        data.right_batches,
        plan.order,
        plan.common_values,
    )?;

    let workers = plan.threads.min(n_left).max(1);
    let chunk = n_left.div_ceil(workers);
    let opts = FormatOptions::default();
    let outcomes = std::thread::scope(|scope| -> Result<Vec<WorkerCells>, TableDiffError> {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let lo = w * chunk;
            let hi = ((w + 1) * chunk).min(n_left);
            if lo >= hi {
                continue;
            }
            let plans = &plans;
            let right_rows = &right_rows;
            let left_global_index = data.left_global_index;
            let hasher = plan.hasher;
            let opts = &opts;
            handles.push(scope.spawn(move || {
                emit_row_range(plans, right_rows, left_global_index, hasher, opts, lo, hi)
            }));
        }
        join_results(handles)
    })?;
    Ok(outcomes
        .into_iter()
        .filter(|chunk| !chunk.gidx.is_empty())
        .collect())
}

fn render_side<'a>(
    is_null: bool,
    renderer: &SideRenderer<'_>,
    row: usize,
    column: &str,
    suffix: &str,
    buf: &'a mut String,
) -> Result<Option<&'a str>, TableDiffError> {
    if is_null {
        return Ok(None);
    }
    buf.clear();
    renderer.render_into(row, column, buf)?;
    buf.push_str(suffix);
    Ok(Some(buf.as_str()))
}

/// Compares every compared column over one row range of a partition through
/// [`changed_mask`] and builds columnar arrays for its changed cells.
// `plan.column_rank` indexes a schema's compared columns, which fits `u32`.
#[allow(clippy::cast_possible_truncation)]
fn emit_row_range(
    plans: &[ColumnPlan],
    right_rows: &UInt32Array,
    left_global_index: &[u32],
    hasher: &RowHasher,
    opts: &FormatOptions<'_>,
    lo: usize,
    hi: usize,
) -> Result<WorkerCells, TableDiffError> {
    let right_rows = right_rows.slice(lo, hi - lo);
    let initial = right_rows.len();
    let mut gidx = Vec::with_capacity(initial);
    let mut crank = Vec::with_capacity(initial);
    let mut builders = CellColumnBuilders::with_capacity(initial);
    let mut old_buf = String::new();
    let mut new_buf = String::new();

    for plan in plans {
        let mask = accum!(
            "cell: changed mask, summed over threads",
            changed_mask(plan, hasher, lo, &right_rows)?
        );
        let count = mask.count_set_bits();
        if count == 0 {
            continue;
        }
        let left_renderer = SideRenderer::new(&plan.left_render, opts)?;
        let right_renderer = SideRenderer::new(&plan.right_render, opts)?;
        gidx.reserve(count);
        crank.reserve(count);
        let column_rank = plan.column_rank as u32;
        for i in mask.set_indices() {
            let row = lo + i;
            let right_row = right_rows.value(i) as usize;
            let left_null = cell_is_null(&plan.left_dec, row);
            let right_null = cell_is_null(&plan.right_dec, right_row);
            let change = if left_null {
                CHANGE_BECAME_NON_NULL
            } else if right_null {
                CHANGE_BECAME_NULL
            } else if plan.is_type_change {
                CHANGE_TYPE
            } else {
                CHANGE_VALUE
            };
            let old_opt = render_side(
                left_null,
                &left_renderer,
                row,
                &plan.name,
                &plan.left_suffix,
                &mut old_buf,
            )?;
            let new_opt = render_side(
                right_null,
                &right_renderer,
                right_row,
                &plan.name,
                &plan.right_suffix,
                &mut new_buf,
            )?;
            check_distinct_renderings(change, old_opt, new_opt, &plan.name)?;
            gidx.push(left_global_index[row]);
            crank.push(column_rank);
            builders.push(&plan.name, old_opt, new_opt, change);
        }
    }
    Ok(builders.finish(gidx, crank))
}

const PARALLEL_KEY_RENDER_MIN_ROWS: usize = 4_096;
const PARALLEL_KEY_RENDER_CHUNK_ROWS: usize = 1_024;

fn worker_count(rows: usize, min_rows: usize, chunk_rows: usize, threads: usize) -> usize {
    if rows < min_rows || threads <= 1 {
        1
    } else {
        threads.min(rows / chunk_rows).max(1)
    }
}

fn render_key_range(
    decoded_column: &ArrayRef,
    render: &ArrayRef,
    column_name: &str,
    range: std::ops::Range<usize>,
) -> Result<ArrayRef, TableDiffError> {
    let opts = FormatOptions::default();
    let renderer = SideRenderer::new(render, &opts)?;
    let len = range.len();
    let mut builder = StringBuilder::with_capacity(len, len.saturating_mul(8));
    let mut buf = String::new();
    for row in range {
        if cell_is_null(decoded_column, row) {
            builder.append_null();
        } else {
            buf.clear();
            renderer.render_into(row, column_name, &mut buf)?;
            builder.append_value(&buf);
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn render_key_column(
    decoded_column: &ArrayRef,
    render: &ArrayRef,
    column_name: &str,
    num_rows: usize,
    workers: usize,
) -> Result<ArrayRef, TableDiffError> {
    if workers <= 1 {
        return render_key_range(decoded_column, render, column_name, 0..num_rows);
    }
    let chunk = num_rows.div_ceil(workers);
    let parts = std::thread::scope(|scope| {
        let handles = (0..num_rows)
            .step_by(chunk)
            .map(|lo| {
                let hi = (lo + chunk).min(num_rows);
                scope.spawn(move || render_key_range(decoded_column, render, column_name, lo..hi))
            })
            .collect();
        join_results(handles)
    })?;
    let refs: Vec<&dyn Array> = parts.iter().map(AsRef::as_ref).collect();
    arrow_select::concat::concat(&refs).map_err(|e| read_error(&e))
}

/// Renders each changed left row's key columns to a nullable string array per
/// key column — the lean form of [`render_key_rows`] used as the output's
/// primary sort key (timezone stripped, so key types unified across sides need
/// no aware/naive distinction).
fn render_key_arrays(
    left_keys: &RecordBatch,
    key_count: usize,
    threads: usize,
) -> Result<Vec<ArrayRef>, TableDiffError> {
    let num_rows = left_keys.num_rows();
    let workers = worker_count(
        num_rows,
        PARALLEL_KEY_RENDER_MIN_ROWS,
        PARALLEL_KEY_RENDER_CHUNK_ROWS,
        threads,
    );
    let schema = left_keys.schema();
    let mut columns = Vec::with_capacity(key_count);
    for position in 0..key_count {
        let decoded_column = decoded(left_keys.column(position))?;
        let (render, _suffix) = prepare_render(&decoded_column, None)?;
        let column_name = schema.field(position).name();
        columns.push(render_key_column(
            &decoded_column,
            &render,
            column_name,
            num_rows,
            workers,
        )?);
    }
    Ok(columns)
}

/// Orders two changed rows by their rendered key columns (lexicographic, nulls
/// first) — the same ordering [`diff_cells`]'s `Vec<Option<String>>` comparison
/// produces.
fn cmp_key_rows(key_renders: &[ArrayRef], a: usize, b: usize) -> std::cmp::Ordering {
    for column in key_renders {
        let array = column.as_string::<i32>();
        let a_null = array.is_null(a);
        let b_null = array.is_null(b);
        let ordering = match (a_null, b_null) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (false, false) => array.value(a).cmp(array.value(b)),
        };
        if ordering != std::cmp::Ordering::Equal {
            return ordering;
        }
    }
    std::cmp::Ordering::Equal
}

/// The parallel path after [`hash_parallel`]: the left side's one re-read, the
/// added rows from the right's candidates, the duplicate-key report, and the
/// cell pass over both sides' spills. Returns the removed, added, duplicate-key
/// and changed-cell batches.
fn diff_members_parallel<L: TableInput, R: TableInput>(
    (left, right): (&L, &R),
    member: &MemberPass<'_>,
    cells: &CellDiff<'_>,
    classified: &Classified,
    changed: &HashSet<u128>,
    right_capture: RightCapture,
) -> Result<[RecordBatch; 4], TableDiffError> {
    // The output addresses each changed left row by a `u32` scan-order index.
    if u32::try_from(changed.len()).is_err() {
        return Err(TableDiffError::TooManyChangedRows {
            rows: changed.len(),
        });
    }
    let key_only_schema = key_only_schema(member.dup_schema);
    let (left_ctx, right_ctx) = member.sides(&key_only_schema);
    let value_schema = spill_schema(cells.left_schema, &cells.left_columns.value);
    let key_schema = indices_schema(cells.left_schema, &cells.left_columns.key);
    let plan = LeftReread {
        ctx: &left_ctx,
        classified,
        changed,
        value_schema: &value_schema,
        key_schema: &key_schema,
        threads: cells.threads,
        partitions: partition_count(cells.threads),
    };
    let mut pending_dups: HashSet<u128> = classified.duplicates.keys().copied().collect();
    let (rows_removed, left_capture, left_spill) = pass!(
        "materialize and cell spill (left re-read)",
        reread_left(left, &plan, &mut pending_dups)?
    );
    let key_side = SideColumns {
        key: (0..cells.left_columns.key.len()).collect(),
        value: Vec::new(),
    };
    let key_ctx = Materialize {
        columns: &key_side,
        ..right_ctx
    };
    let (rows_added, right_dup_capture) = pass!(
        "materialize added (right candidates)",
        materialize_candidates(
            right_capture.candidates,
            &key_ctx,
            &right.schema(),
            &classified.added,
            &mut pending_dups,
        )?
    );
    let duplicate_keys = build_duplicate_keys(
        member.dup_schema,
        left_capture,
        right_dup_capture,
        &classified.duplicates,
    )?;
    let cells_changed = diff_cells_streaming(cells, left_spill, right_capture.spill)?;
    Ok([rows_removed, rows_added, duplicate_keys, cells_changed])
}

fn read_partition_pair(
    left: &File,
    right: &File,
) -> Result<(Vec<RecordBatch>, Vec<RecordBatch>), TableDiffError> {
    std::thread::scope(|scope| {
        let right_handle = scope.spawn(|| read_partition_batches(right));
        let left_batches = read_partition_batches(left);
        let right_batches = match right_handle.join() {
            Ok(result) => result,
            Err(panic) => Err(worker_panic_error(&*panic)),
        };
        Ok((left_batches?, right_batches?))
    })
}

/// The streaming, partitioned per-cell diff (the parallel path) over both
/// sides' changed-row spills: processes one partition at a time across the
/// workers and reassembles the output in [`diff_cells`]'s total order.
/// Byte-identical to [`diff_cells`] at every thread count.
fn diff_cells_streaming(
    ctx: &CellDiff<'_>,
    left_spill: LeftSpill,
    right_spill: SideSpill,
) -> Result<RecordBatch, TableDiffError> {
    #[cfg(test)]
    CELL_STREAMING_PASSES.with(|count| count.set(count.get() + 1));
    let out_schema = cells_changed_schema(ctx.left_schema, ctx.key);
    if left_spill.left_keys.num_rows() == 0 {
        return Ok(RecordBatch::new_empty(out_schema));
    }
    let key_count = ctx.key.len();
    let partitions = left_spill.global_index.len();

    // Compared columns in left-schema order (common_values is name-sorted).
    let mut ranks = Vec::with_capacity(ctx.common_values.len());
    for name in ctx.common_values {
        ranks.push(ctx.left_schema.index_of(name).map_err(|e| read_error(&e))?);
    }
    let mut order: Vec<usize> = (0..ctx.common_values.len()).collect();
    order.sort_by_key(|&j| ranks[j]);

    let key_renders = pass!(
        "cell: render sort keys",
        render_key_arrays(&left_spill.left_keys, key_count, ctx.threads)?
    );

    let emit_plan = EmitPlan {
        order: &order,
        common_values: ctx.common_values,
        hasher: ctx.hasher,
        threads: ctx.threads,
    };
    let mut chunks: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut cell_columns = CellColumns::with_capacity(partitions);
    let mut total_cells: usize = 0;
    pass!("cell: partition read-back and render", {
        for partition in 0..partitions {
            let (left_batches, right_batches) = accum!(
                "cell: partition read-back",
                read_partition_pair(
                    &left_spill.spill.files[partition],
                    &right_spill.files[partition],
                )?
            );
            let data = PartitionData {
                left_batches: &left_batches,
                left_key_hashes: &left_spill.spill.key_hashes[partition],
                left_global_index: &left_spill.global_index[partition],
                right_batches: &right_batches,
                right_key_hashes: &right_spill.key_hashes[partition],
            };
            let emitted = accum!(
                "cell: compare and render",
                emit_partition(&data, &emit_plan)?
            );
            for chunk in emitted {
                total_cells = total_cells.saturating_add(chunk.gidx.len());
                chunks.push(cell_columns.push_chunk(chunk));
            }
            // The total cell count must also fit the `u32` output positions.
            if u32::try_from(total_cells).is_err() {
                return Err(TableDiffError::TooManyChangedRows { rows: total_cells });
            }
        }
    });
    // The spilled value rows and their key hashes are no longer needed; freeing
    // them before the reorder keeps the peak to the output plus its reorder.
    drop(right_spill);
    let reorder = Reorder {
        key_renders,
        chunks,
        total_cells,
        cell_columns,
        left_keys: left_spill.left_keys,
    };
    pass!(
        "cell: sort and interleave",
        reorder_output(reorder, ctx.key_output_types, &out_schema, ctx.threads)
    )
}

const PARALLEL_SORT_MIN_LEN: usize = 8_192;
const PARALLEL_INTERLEAVE_MIN_ROWS: usize = 4_096;

fn merge_sorted<T: Copy>(
    left: &[T],
    right: &[T],
    out: &mut [T],
    cmp: &(impl Fn(&T, &T) -> std::cmp::Ordering + Sync),
) {
    let (mut li, mut ri, mut oi) = (0, 0, 0);
    while li < left.len() && ri < right.len() {
        if cmp(&left[li], &right[ri]) == std::cmp::Ordering::Greater {
            out[oi] = right[ri];
            ri += 1;
        } else {
            out[oi] = left[li];
            li += 1;
        }
        oi += 1;
    }
    if li < left.len() {
        out[oi..].copy_from_slice(&left[li..]);
    } else {
        out[oi..].copy_from_slice(&right[ri..]);
    }
}

/// Sorts `slice` in parallel when `slice.len() >= PARALLEL_SORT_MIN_LEN` and
/// `threads > 1`, splitting into sorted runs and merging them pairwise.
fn parallel_sort_by<T: Send + Sync + Copy>(
    slice: &mut [T],
    threads: usize,
    cmp: &(impl Fn(&T, &T) -> std::cmp::Ordering + Sync),
) {
    let n = slice.len();
    let workers = worker_count(n, PARALLEL_SORT_MIN_LEN, PARALLEL_SORT_MIN_LEN / 2, threads);
    if workers <= 1 {
        slice.sort_unstable_by(cmp);
        return;
    }
    let chunk = n.div_ceil(workers);
    std::thread::scope(|scope| {
        for part in slice.chunks_mut(chunk) {
            scope.spawn(move || part.sort_unstable_by(cmp));
        }
    });
    let mut bounds: Vec<usize> = (0..n).step_by(chunk).collect();
    bounds.push(n);

    let mut scratch = slice.to_vec();
    let (mut src, mut dst): (&mut [T], &mut [T]) = (slice, &mut scratch);
    let mut in_scratch = false;
    while bounds.len() > 2 {
        let mut next_bounds = Vec::with_capacity(bounds.len().div_ceil(2) + 1);
        next_bounds.push(0);
        let src_ref: &[T] = src;
        let mut dst_rest: &mut [T] = dst;
        let mut pairs = Vec::with_capacity(bounds.len() / 2);
        let mut run = 0;
        for triple in bounds.windows(3).step_by(2) {
            let (a, mid, b) = (triple[0], triple[1], triple[2]);
            let (out, tail) = dst_rest.split_at_mut(b - a);
            pairs.push((&src_ref[a..mid], &src_ref[mid..b], out));
            dst_rest = tail;
            next_bounds.push(b);
            run += 2;
        }
        if !dst_rest.is_empty() {
            dst_rest.copy_from_slice(&src_ref[bounds[run]..]);
            next_bounds.push(n);
        }
        std::thread::scope(|scope| {
            for (left, right, out) in pairs {
                scope.spawn(move || merge_sorted(left, right, out, cmp));
            }
        });
        bounds = next_bounds;
        std::mem::swap(&mut src, &mut dst);
        in_scratch = !in_scratch;
    }
    if in_scratch {
        slice.copy_from_slice(&scratch);
    }
}

/// Orders `0..num_rows` by `(key_renders[row], row)` and returns each row's
/// rank in that total order.
// `num_rows` fits `u32`, checked in `diff_members_parallel`.
#[allow(clippy::cast_possible_truncation)]
fn compute_row_ranks(key_renders: &[ArrayRef], num_rows: usize, threads: usize) -> Vec<u32> {
    let mut row_order: Vec<u32> = (0..num_rows as u32).collect();
    parallel_sort_by(&mut row_order, threads, &|&a, &b| {
        cmp_key_rows(key_renders, a as usize, b as usize).then(a.cmp(&b))
    });
    let mut row_rank = vec![0u32; num_rows];
    for (rank, &row) in row_order.iter().enumerate() {
        row_rank[row as usize] = rank as u32;
    }
    row_rank
}

fn sort_row_cranks(cranks: &mut [u32], sources: &mut [(usize, usize)]) {
    for i in 1..cranks.len() {
        for j in (1..=i).rev() {
            if cranks[j - 1] <= cranks[j] {
                break;
            }
            cranks.swap(j - 1, j);
            sources.swap(j - 1, j);
        }
    }
}

/// Counting-scatters every emitted cell into `row_rank` order and orders each
/// row's cells by `crank`, returning the `(chunk_idx, local_row)` sources for
/// `interleave` and the `key_take` indices into `left_keys`.
fn scatter_cells(
    chunks: Vec<(Vec<u32>, Vec<u32>)>,
    row_rank: &[u32],
    total: usize,
) -> (Vec<(usize, usize)>, UInt32Array) {
    let num_rows = row_rank.len();
    let mut offsets = vec![0usize; num_rows + 1];
    for (chunk_gidx, _) in &chunks {
        for &g in chunk_gidx {
            offsets[row_rank[g as usize] as usize + 1] += 1;
        }
    }
    for r in 1..=num_rows {
        offsets[r] += offsets[r - 1];
    }
    let mut cursor = offsets[..num_rows].to_vec();
    let mut sources = vec![(0usize, 0usize); total];
    let mut key_take = vec![0u32; total];
    let mut cranks = vec![0u32; total];
    for (chunk_idx, (chunk_gidx, chunk_crank)) in chunks.into_iter().enumerate() {
        for (local_row, (g, c)) in chunk_gidx.into_iter().zip(chunk_crank).enumerate() {
            let r = row_rank[g as usize] as usize;
            let pos = cursor[r];
            cursor[r] = pos + 1;
            sources[pos] = (chunk_idx, local_row);
            key_take[pos] = g;
            cranks[pos] = c;
        }
    }
    drop(cursor);
    for bounds in offsets.windows(2) {
        let (lo, hi) = (bounds[0], bounds[1]);
        sort_row_cranks(&mut cranks[lo..hi], &mut sources[lo..hi]);
    }
    (sources, UInt32Array::from(key_take))
}

enum OutputJob<'a> {
    Key(&'a ArrayRef, &'a DataType),
    Cell(Vec<ArrayRef>),
}

fn run_output_job(
    job: OutputJob<'_>,
    key_take: &UInt32Array,
    sources: &[(usize, usize)],
) -> Result<ArrayRef, TableDiffError> {
    match job {
        OutputJob::Key(column, output_type) => {
            let decoded_column = decoded(column)?;
            let cast =
                arrow_cast::cast(&decoded_column, output_type).map_err(|e| read_error(&e))?;
            arrow_select::take::take(&cast, key_take, None).map_err(|e| read_error(&e))
        }
        OutputJob::Cell(parts) => {
            let refs: Vec<&dyn Array> = parts.iter().map(AsRef::as_ref).collect();
            arrow_select::interleave::interleave(&refs, sources).map_err(|e| read_error(&e))
        }
    }
}

fn build_output_columns(
    left_keys: &RecordBatch,
    key_output_types: &[DataType],
    key_take: &UInt32Array,
    cell_columns: CellColumns,
    sources: &[(usize, usize)],
    threads: usize,
) -> Result<Vec<ArrayRef>, TableDiffError> {
    let mut jobs: Vec<OutputJob<'_>> = Vec::with_capacity(key_output_types.len() + 4);
    for (position, output_type) in key_output_types.iter().enumerate() {
        jobs.push(OutputJob::Key(left_keys.column(position), output_type));
    }
    jobs.push(OutputJob::Cell(cell_columns.column));
    jobs.push(OutputJob::Cell(cell_columns.old_value));
    jobs.push(OutputJob::Cell(cell_columns.new_value));
    jobs.push(OutputJob::Cell(cell_columns.change));

    let workers =
        worker_count(sources.len(), PARALLEL_INTERLEAVE_MIN_ROWS, 1, threads).min(jobs.len());
    if workers <= 1 {
        return jobs
            .into_iter()
            .map(|job| run_output_job(job, key_take, sources))
            .collect();
    }
    let queue = Mutex::new(jobs.into_iter().enumerate());
    let parts = std::thread::scope(|scope| {
        let handles = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<Vec<(usize, ArrayRef)>, TableDiffError> {
                    let next = || queue.lock().unwrap_or_else(PoisonError::into_inner).next();
                    let mut done = Vec::new();
                    while let Some((idx, job)) = next() {
                        done.push((idx, run_output_job(job, key_take, sources)?));
                    }
                    Ok(done)
                })
            })
            .collect();
        join_results(handles)
    })?;
    let mut ordered: Vec<(usize, ArrayRef)> = parts.into_iter().flatten().collect();
    ordered.sort_unstable_by_key(|&(idx, _)| idx);
    Ok(ordered.into_iter().map(|(_, col)| col).collect())
}

/// The output columns and chunk index metadata the final reorder needs.
struct Reorder {
    key_renders: Vec<ArrayRef>,
    chunks: Vec<(Vec<u32>, Vec<u32>)>,
    total_cells: usize,
    cell_columns: CellColumns,
    left_keys: RecordBatch,
}

/// Sorts the emitted cells into the output's total order and builds the output
/// batch: the typed key columns `take`n from `left_keys`, then the four cell
/// columns `interleave`d from their per-worker arrays.
fn reorder_output(
    r: Reorder,
    key_output_types: &[DataType],
    out_schema: &SchemaRef,
    threads: usize,
) -> Result<RecordBatch, TableDiffError> {
    let Reorder {
        key_renders,
        chunks,
        total_cells,
        cell_columns,
        left_keys,
    } = r;
    if total_cells == 0 {
        return Ok(RecordBatch::new_empty(out_schema.clone()));
    }
    let row_rank = compute_row_ranks(&key_renders, left_keys.num_rows(), threads);
    drop(key_renders);
    let (sources, key_take) = scatter_cells(chunks, &row_rank, total_cells);
    drop(row_rank);
    let columns = build_output_columns(
        &left_keys,
        key_output_types,
        &key_take,
        cell_columns,
        &sources,
        threads,
    )?;
    RecordBatch::try_new(out_schema.clone(), columns).map_err(|e| read_error(&e))
}

/// One worker's emitted changed cells in columnar form, with each cell's global
/// left-row index and column rank.
struct WorkerCells {
    gidx: Vec<u32>,
    crank: Vec<u32>,
    column: ArrayRef,
    old_value: ArrayRef,
    new_value: ArrayRef,
    change: ArrayRef,
}

/// Per-worker builders for the four non-key output columns (`column`,
/// `old_value`, `new_value`, `change`).
struct CellColumnBuilders {
    column: StringBuilder,
    old_value: StringBuilder,
    new_value: StringBuilder,
    change: StringBuilder,
}

impl CellColumnBuilders {
    fn with_capacity(rows: usize) -> Self {
        let data = rows.saturating_mul(8);
        Self {
            column: StringBuilder::with_capacity(rows, data),
            old_value: StringBuilder::with_capacity(rows, data),
            new_value: StringBuilder::with_capacity(rows, data),
            change: StringBuilder::with_capacity(rows, data),
        }
    }

    fn push(&mut self, column: &str, old: Option<&str>, new: Option<&str>, change: &str) {
        self.column.append_value(column);
        self.old_value.append_option(old);
        self.new_value.append_option(new);
        self.change.append_value(change);
    }

    fn finish(mut self, gidx: Vec<u32>, crank: Vec<u32>) -> WorkerCells {
        WorkerCells {
            gidx,
            crank,
            column: Arc::new(self.column.finish()),
            old_value: Arc::new(self.old_value.finish()),
            new_value: Arc::new(self.new_value.finish()),
            change: Arc::new(self.change.finish()),
        }
    }
}

/// The four non-key output columns, one array per non-empty worker chunk,
/// interleaved into the sorted output in [`reorder_output`].
struct CellColumns {
    column: Vec<ArrayRef>,
    old_value: Vec<ArrayRef>,
    new_value: Vec<ArrayRef>,
    change: Vec<ArrayRef>,
}

impl CellColumns {
    fn with_capacity(chunks: usize) -> Self {
        Self {
            column: Vec::with_capacity(chunks),
            old_value: Vec::with_capacity(chunks),
            new_value: Vec::with_capacity(chunks),
            change: Vec::with_capacity(chunks),
        }
    }

    fn push_chunk(&mut self, chunk: WorkerCells) -> (Vec<u32>, Vec<u32>) {
        self.column.push(chunk.column);
        self.old_value.push(chunk.old_value);
        self.new_value.push(chunk.new_value);
        self.change.push(chunk.change);
        (chunk.gidx, chunk.crank)
    }
}

/// Diffs the rows of two tables matched by `key`. See `docs/design/row-diff.md`
/// for the algorithm and value semantics.
pub(crate) fn diff_rows(
    left: &impl TableInput,
    right: &impl TableInput,
    left_schema: &Schema,
    right_schema: &Schema,
    key: &[String],
    threads: NonZeroUsize,
) -> Result<RowDiff, TableDiffError> {
    let threads = threads.get();
    #[cfg(feature = "profile")]
    let setup_guard = crate::profile::enter("set-up");
    let hasher = RowHasher::new()?;

    // Refuse unhashable columns of either full schema up front.
    reject_unhashable_columns(left_schema, key)?;
    reject_unhashable_columns(right_schema, key)?;

    let common_values = common_value_columns(left_schema, right_schema, key);
    let key_names: Vec<&str> = key.iter().map(String::as_str).collect();
    let value_names: Vec<&str> = common_values.iter().map(String::as_str).collect();

    let left_columns = side_columns(left_schema, key, &common_values);
    let right_columns = side_columns(right_schema, key, &common_values);

    let config = HashConfig {
        key_names: &key_names,
        value_names: &value_names,
        hasher: &hasher,
        threads,
    };
    #[cfg(feature = "profile")]
    drop(setup_guard);
    let (null_keys, mut classified, how) = pass!(
        "hash and classify",
        hash_and_classify(left, right, &left_columns, &right_columns, &config)?
    );
    let null_key_count = null_keys.len();

    let (dup_schema, key_output_types) = dup_key_schema(left_schema, key);
    let member_ctx = MemberPass {
        left_columns: &left_columns,
        right_columns: &right_columns,
        key_names: &key_names,
        hasher: &hasher,
        dup_schema: &dup_schema,
        key_output_types: &key_output_types,
    };
    let changed_set: HashSet<u128> = std::mem::take(&mut classified.changed)
        .into_iter()
        .collect();
    let mut cell_ctx = CellDiff {
        left_schema,
        right_schema,
        key,
        left_columns: &left_columns,
        right_columns: &right_columns,
        common_values: &common_values,
        key_names: &key_names,
        hasher: &hasher,
        key_output_types: &key_output_types,
        threads: 1,
    };
    let [rows_removed, rows_added, duplicate_keys, cells_changed] = match how {
        Hashed::Sequential => {
            let (rows_removed, rows_added, duplicate_keys) = pass!(
                "materialize",
                materialize_row_members(left, right, &member_ctx, &classified)?
            );
            let cells_changed = pass!(
                "cell (sequential)",
                diff_cells(left, right, &cell_ctx, &changed_set)?
            );
            [rows_removed, rows_added, duplicate_keys, cells_changed]
        }
        Hashed::Parallel(right_capture) => {
            cell_ctx.threads = threads;
            diff_members_parallel(
                (left, right),
                &member_ctx,
                &cell_ctx,
                &classified,
                &changed_set,
                right_capture,
            )?
        }
    };

    let counts = RowCounts {
        rows_added: classified.added.len(),
        rows_removed: classified.removed.len(),
        rows_changed: changed_set.len(),
        duplicate_keys: classified.duplicates.len(),
        null_keys: null_key_count,
        cells_changed: cells_changed.num_rows(),
    };

    Ok(RowDiff {
        rows_added,
        rows_removed,
        duplicate_keys,
        cells_changed,
        counts,
    })
}

#[cfg(test)]
mod tests {
    use super::{MemoryInput, RowDiff, TableInput};
    use crate::error::TableDiffError;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, Int64Type};
    use arrow_array::{
        Array, ArrayRef, BinaryArray, BinaryViewArray, Date32Array, Date64Array, Decimal32Array,
        Decimal64Array, Decimal128Array, Decimal256Array, DictionaryArray,
        DurationMicrosecondArray, DurationMillisecondArray, DurationNanosecondArray,
        DurationSecondArray, Float32Array, Float64Array, Int32Array, Int64Array,
        IntervalDayTimeArray, IntervalMonthDayNanoArray, IntervalYearMonthArray, ListArray,
        NullArray, RecordBatch, RecordBatchReader, StringArray, StringViewArray,
        Time32MillisecondArray, Time32SecondArray, Time64MicrosecondArray, Time64NanosecondArray,
        TimestampMicrosecondArray, TimestampMillisecondArray,
    };
    use arrow_buffer::{IntervalDayTime, IntervalMonthDayNano, i256};
    use arrow_cast::display::{ArrayFormatter, FormatOptions};
    use arrow_schema::{ArrowError, DataType, Field, IntervalUnit, Schema, SchemaRef, TimeUnit};
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    /// Runs the row diff single-threaded, the path every non-parallel test
    /// asserts against.
    fn diff_rows<L: TableInput, R: TableInput>(
        left: &L,
        right: &R,
        left_schema: &Schema,
        right_schema: &Schema,
        key: &[String],
    ) -> Result<RowDiff, TableDiffError> {
        super::diff_rows(
            left,
            right,
            left_schema,
            right_schema,
            key,
            NonZeroUsize::MIN,
        )
    }

    /// Runs the row diff with `threads` workers, for the parallel-determinism
    /// tests.
    fn diff_rows_with<L: TableInput, R: TableInput>(
        left: &L,
        right: &R,
        left_schema: &Schema,
        right_schema: &Schema,
        key: &[String],
        threads: usize,
    ) -> Result<RowDiff, TableDiffError> {
        super::diff_rows(
            left,
            right,
            left_schema,
            right_schema,
            key,
            NonZeroUsize::new(threads).unwrap(),
        )
    }

    /// A one-batch input over the given schema and columns.
    fn reader(schema: &SchemaRef, columns: Vec<ArrayRef>) -> MemoryInput {
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        MemoryInput::new(schema.clone(), vec![batch])
    }

    /// An input over several batches sharing one schema.
    fn multi_reader(schema: &SchemaRef, batches: Vec<RecordBatch>) -> MemoryInput {
        MemoryInput::new(schema.clone(), batches)
    }

    /// A [`TableInput`] whose reader fails on its first batch, to exercise the
    /// read-error path.
    struct FailingInput {
        schema: SchemaRef,
    }

    impl TableInput for FailingInput {
        fn schema(&self) -> SchemaRef {
            self.schema.clone()
        }

        fn open(&self) -> Result<Box<dyn RecordBatchReader + Send>, TableDiffError> {
            let batches: Vec<Result<RecordBatch, ArrowError>> =
                vec![Err(ArrowError::ComputeError("boom".to_string()))];
            Ok(Box::new(arrow_array::RecordBatchIterator::new(
                batches.into_iter(),
                self.schema.clone(),
            )))
        }
    }

    /// A [`TableInput`] that reads cleanly for its first `good_opens` opens and
    /// then yields a read error, so a read failure can be forced on a later
    /// pass (the materialize pass) rather than the first (the hash pass).
    struct FailOnNthOpen {
        schema: SchemaRef,
        batch: RecordBatch,
        good_opens: usize,
        opens: std::sync::atomic::AtomicUsize,
    }

    impl TableInput for FailOnNthOpen {
        fn schema(&self) -> SchemaRef {
            self.schema.clone()
        }

        fn open(&self) -> Result<Box<dyn RecordBatchReader + Send>, TableDiffError> {
            let n = self.opens.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let batches: Vec<Result<RecordBatch, ArrowError>> = if n < self.good_opens {
                vec![Ok(self.batch.clone())]
            } else {
                vec![Err(ArrowError::ComputeError("late boom".to_string()))]
            };
            Ok(Box::new(arrow_array::RecordBatchIterator::new(
                batches.into_iter(),
                self.schema.clone(),
            )))
        }
    }

    fn schema(fields: Vec<Field>) -> SchemaRef {
        Arc::new(Schema::new(fields))
    }

    fn id_field() -> Field {
        Field::new("id", DataType::Int64, true)
    }

    /// The `id` column of a result batch as nullable values.
    fn ids(batch: &RecordBatch) -> BTreeSet<Option<i64>> {
        let column = batch
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int64Type>();
        (0..batch.num_rows())
            .map(|i| (!column.is_null(i)).then(|| column.value(i)))
            .collect()
    }

    fn key() -> Vec<String> {
        vec!["id".to_string()]
    }

    /// One `cells_changed` row: `(rendered_id, column, old, new, change)`.
    type CellRow = (String, String, Option<String>, Option<String>, String);

    /// The `cells_changed` batch as [`CellRow`] tuples in output order.
    fn cells(batch: &RecordBatch) -> Vec<CellRow> {
        let string = |name: &str, row: usize| -> Option<String> {
            let column = batch.column_by_name(name).unwrap();
            (!column.is_null(row)).then(|| {
                let f = ArrayFormatter::try_new(column, &FormatOptions::default()).unwrap();
                f.value(row).to_string()
            })
        };
        (0..batch.num_rows())
            .map(|row| {
                (
                    string("id", row).unwrap_or_default(),
                    string("column", row).unwrap(),
                    string("old_value", row),
                    string("new_value", row),
                    string("change", row).unwrap(),
                )
            })
            .collect()
    }

    /// Runs a diff of two `(id, v)` int tables and returns the result.
    fn diff_int_tables(
        left_ids: Vec<Option<i64>>,
        left_v: Vec<i64>,
        right_ids: Vec<Option<i64>>,
        right_v: Vec<i64>,
    ) -> RowDiff {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let left = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(left_ids)),
                Arc::new(Int64Array::from(left_v)),
            ],
        );
        let right = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(right_ids)),
                Arc::new(Int64Array::from(right_v)),
            ],
        );
        diff_rows(&left, &right, &sch, &sch, &key()).unwrap()
    }

    #[test]
    fn added_removed_changed_unchanged() {
        // left ids 1,2,3 (v 10,20,30); right ids 2,3,4 (v 20,31,40).
        // 1 removed, 4 added, 3 changed (30 -> 31), 2 unchanged.
        let diff = diff_int_tables(
            vec![Some(1), Some(2), Some(3)],
            vec![10, 20, 30],
            vec![Some(2), Some(3), Some(4)],
            vec![20, 31, 40],
        );
        assert_eq!(diff.counts.rows_added, 1);
        assert_eq!(diff.counts.rows_removed, 1);
        assert_eq!(diff.counts.rows_changed, 1);
        assert_eq!(diff.counts.duplicate_keys, 0);
        assert_eq!(ids(&diff.rows_added), BTreeSet::from([Some(4)]));
        assert_eq!(ids(&diff.rows_removed), BTreeSet::from([Some(1)]));
    }

    #[test]
    fn materialize_reads_each_side_through_its_own_column_order() {
        // left is [id, v]; right is [v, id].
        let left_sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let right_sch = schema(vec![Field::new("v", DataType::Int64, false), id_field()]);
        let left = reader(
            &left_sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(3)])),
                Arc::new(Int64Array::from(vec![10, 20, 30])),
            ],
        );
        let right = reader(
            &right_sch,
            vec![
                Arc::new(Int64Array::from(vec![20, 30, 40])),
                Arc::new(Int64Array::from(vec![Some(2), Some(3), Some(4)])),
            ],
        );
        let diff = diff_rows(&left, &right, &left_sch, &right_sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_removed, 1);
        assert_eq!(diff.counts.rows_added, 1);
        assert_eq!(ids(&diff.rows_removed), BTreeSet::from([Some(1)]));
        assert_eq!(ids(&diff.rows_added), BTreeSet::from([Some(4)]));
    }

    #[test]
    fn changed_cell_reports_old_new_and_value_changed() {
        let diff = diff_int_tables(
            vec![Some(1), Some(2), Some(3)],
            vec![10, 20, 30],
            vec![Some(2), Some(3), Some(4)],
            vec![20, 31, 40],
        );
        assert_eq!(diff.counts.cells_changed, 1);
        assert_eq!(
            cells(&diff.cells_changed),
            vec![(
                "3".to_string(),
                "v".to_string(),
                Some("30".to_string()),
                Some("31".to_string()),
                "value_changed".to_string(),
            )]
        );
    }

    #[test]
    fn no_changes_yield_an_empty_cells_batch_with_the_schema() {
        let diff = diff_int_tables(vec![Some(1)], vec![10], vec![Some(1)], vec![10]);
        assert_eq!(diff.counts.cells_changed, 0);
        assert_eq!(diff.cells_changed.num_rows(), 0);
        // key column, then column/old_value/new_value/change.
        assert_eq!(diff.cells_changed.num_columns(), 5);
        assert_eq!(diff.cells_changed.schema().field(0).name(), "id");
        assert_eq!(diff.cells_changed.schema().field(1).name(), "column");
        assert_eq!(diff.cells_changed.schema().field(4).name(), "change");
    }

    #[test]
    fn became_null_and_became_non_null_are_labelled() {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, true)]);
        let left = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
                Arc::new(Int64Array::from(vec![Some(10), None])),
            ],
        );
        let right = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
                Arc::new(Int64Array::from(vec![None, Some(20)])),
            ],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(
            cells(&diff.cells_changed),
            vec![
                (
                    "1".to_string(),
                    "v".to_string(),
                    Some("10".to_string()),
                    None,
                    "became_null".to_string(),
                ),
                (
                    "2".to_string(),
                    "v".to_string(),
                    None,
                    Some("20".to_string()),
                    "became_non_null".to_string(),
                ),
            ]
        );
    }

    #[test]
    fn cell_with_a_domain_change_is_type_changed() {
        let left_sch = schema(vec![id_field(), Field::new("c", DataType::Utf8, true)]);
        let right_sch = schema(vec![id_field(), Field::new("c", DataType::Int64, true)]);
        let left = reader(
            &left_sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(StringArray::from(vec![Some("5")])),
            ],
        );
        let right = reader(
            &right_sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int64Array::from(vec![Some(5)])),
            ],
        );
        let diff = diff_rows(&left, &right, &left_sch, &right_sch, &key()).unwrap();
        assert_eq!(
            cells(&diff.cells_changed),
            vec![(
                "1".to_string(),
                "c".to_string(),
                Some("5".to_string()),
                Some("5".to_string()),
                "type_changed".to_string(),
            )]
        );
    }

    #[test]
    fn output_is_ordered_by_rendered_key_then_left_schema_column() {
        // Two changed columns (b before a in schema order) and two changed keys
        // (ids 2 and 10, which sort 10 < 2 as rendered strings). Output order:
        // key rendering first ("10" then "2"), then left-schema column order
        // (b at index 1, a at index 2).
        let sch = schema(vec![
            id_field(),
            Field::new("b", DataType::Int64, false),
            Field::new("a", DataType::Int64, false),
        ]);
        let cols = |ids: Vec<i64>, b: Vec<i64>, a: Vec<i64>| -> MemoryInput {
            reader(
                &sch,
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Int64Array::from(b)),
                    Arc::new(Int64Array::from(a)),
                ],
            )
        };
        let left = cols(vec![2, 10], vec![1, 3], vec![1, 3]);
        let right = cols(vec![2, 10], vec![9, 8], vec![9, 8]);
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        let ordering: Vec<(String, String)> = cells(&diff.cells_changed)
            .into_iter()
            .map(|(id, col, ..)| (id, col))
            .collect();
        assert_eq!(
            ordering,
            vec![
                ("10".to_string(), "b".to_string()),
                ("10".to_string(), "a".to_string()),
                ("2".to_string(), "b".to_string()),
                ("2".to_string(), "a".to_string()),
            ]
        );
    }

    #[test]
    fn negative_time32_value_fails_to_render_typed() {
        // A negative Time32 is a valid Arrow value but out of the formatter's
        // range; it must surface as a typed Render error naming the column, not
        // as "ERROR: …" prose written into the output column.
        let sch = schema(vec![
            id_field(),
            Field::new("t", DataType::Time32(TimeUnit::Second), true),
        ]);
        let build = |v: i32| -> MemoryInput {
            reader(
                &sch,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1)])),
                    Arc::new(Time32SecondArray::from(vec![v])),
                ],
            )
        };
        let error = diff_rows(&build(-1), &build(0), &sch, &sch, &key()).unwrap_err();
        assert!(
            matches!(&error, TableDiffError::Render { column, .. } if column == "t"),
            "expected a Render error naming column t, got {error:?}"
        );
    }

    #[test]
    fn out_of_range_timestamp_fails_to_render_typed() {
        // A timestamp beyond chrono's year range renders to an error; it must be
        // a typed Render error, not error prose in the output.
        let sch = schema(vec![
            id_field(),
            Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        ]);
        let build = |v: i64| -> MemoryInput {
            reader(
                &sch,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1)])),
                    Arc::new(TimestampMicrosecondArray::from(vec![v])),
                ],
            )
        };
        let error = diff_rows(&build(i64::MAX), &build(0), &sch, &sch, &key()).unwrap_err();
        assert!(
            matches!(&error, TableDiffError::Render { column, .. } if column == "ts"),
            "expected a Render error naming column ts, got {error:?}"
        );
    }

    /// Diffs a single `(id=1, c)` row pair whose `c` column may differ in type
    /// across the two sides, returning the changed cells.
    fn one_column_diff(
        left_type: DataType,
        left: ArrayRef,
        right_type: DataType,
        right: ArrayRef,
    ) -> Vec<CellRow> {
        let ls = schema(vec![id_field(), Field::new("c", left_type, true)]);
        let rs = schema(vec![id_field(), Field::new("c", right_type, true)]);
        let l = reader(&ls, vec![Arc::new(Int64Array::from(vec![Some(1)])), left]);
        let r = reader(&rs, vec![Arc::new(Int64Array::from(vec![Some(1)])), right]);
        cells(&diff_rows(&l, &r, &ls, &rs, &key()).unwrap().cells_changed)
    }

    #[test]
    fn float_width_difference_renders_the_real_value_as_value_changed() {
        // f32 0.1 and f64 0.1 are different numbers; rendering both at f64 width
        // shows it, so the value_changed record's two renderings differ.
        let got = one_column_diff(
            DataType::Float32,
            Arc::new(Float32Array::from(vec![0.1f32])),
            DataType::Float64,
            Arc::new(Float64Array::from(vec![0.1f64])),
        );
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].4, "value_changed");
        assert_eq!(got[0].2.as_deref(), Some("0.10000000149011612"));
        assert_eq!(got[0].3.as_deref(), Some("0.1"));
        assert_ne!(got[0].2, got[0].3);
    }

    #[test]
    fn equal_value_across_float_width_emits_no_record() {
        let got = one_column_diff(
            DataType::Float32,
            Arc::new(Float32Array::from(vec![2.0f32])),
            DataType::Float64,
            Arc::new(Float64Array::from(vec![2.0f64])),
        );
        assert!(got.is_empty());
    }

    #[test]
    fn differing_nan_payloads_are_not_a_change() {
        let a = f64::from_bits(0x7ff8_0000_0000_0001);
        let b = f64::from_bits(0x7ff8_0000_0000_0002);
        assert!(a.is_nan() && b.is_nan());
        let got = one_column_diff(
            DataType::Float64,
            Arc::new(Float64Array::from(vec![a])),
            DataType::Float64,
            Arc::new(Float64Array::from(vec![b])),
        );
        assert!(got.is_empty());
    }

    #[test]
    fn timestamp_zone_awareness_difference_is_type_changed_with_distinct_renderings() {
        // Same instant, one aware and one naive: a type change, and the aware
        // side keeps its zone so the two renderings differ.
        let got = one_column_diff(
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            Arc::new(TimestampMicrosecondArray::from(vec![0]).with_timezone("UTC")),
            DataType::Timestamp(TimeUnit::Microsecond, None),
            Arc::new(TimestampMicrosecondArray::from(vec![0])),
        );
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].4, "type_changed");
        assert_ne!(got[0].2, got[0].3);
    }

    #[test]
    fn interval_variant_difference_is_type_changed_with_distinct_renderings() {
        // `DayTime` and `MonthDayNano` render alike (`1 days`), so a cross-variant
        // pair is a type change with its variant appended. Every ordered pair of
        // distinct variants is covered.
        let array = |unit: IntervalUnit| -> ArrayRef {
            match unit {
                IntervalUnit::YearMonth => Arc::new(IntervalYearMonthArray::from(vec![1])),
                IntervalUnit::DayTime => {
                    Arc::new(IntervalDayTimeArray::from(vec![IntervalDayTime::new(1, 0)]))
                }
                IntervalUnit::MonthDayNano => Arc::new(IntervalMonthDayNanoArray::from(vec![
                    IntervalMonthDayNano::new(0, 1, 0),
                ])),
            }
        };
        for (lt, rt) in [
            (IntervalUnit::DayTime, IntervalUnit::MonthDayNano),
            (IntervalUnit::YearMonth, IntervalUnit::MonthDayNano),
            (IntervalUnit::YearMonth, IntervalUnit::DayTime),
        ] {
            let got = one_column_diff(
                DataType::Interval(lt),
                array(lt),
                DataType::Interval(rt),
                array(rt),
            );
            assert_eq!(got.len(), 1, "{lt:?} vs {rt:?}");
            assert_eq!(got[0].4, "type_changed", "{lt:?} vs {rt:?}");
            assert_ne!(got[0].2, got[0].3, "{lt:?} vs {rt:?}");
        }
    }

    #[test]
    fn time_unit_change_at_the_same_clock_emits_no_record() {
        // 3600 s == 3_600_000 ms.
        let got = one_column_diff(
            DataType::Time32(TimeUnit::Second),
            Arc::new(Time32SecondArray::from(vec![3600])),
            DataType::Time32(TimeUnit::Millisecond),
            Arc::new(Time32MillisecondArray::from(vec![3_600_000])),
        );
        assert!(got.is_empty());
    }

    #[test]
    fn duration_unit_change_at_the_same_span_emits_no_record() {
        // 1 s == 1000 ms.
        let got = one_column_diff(
            DataType::Duration(TimeUnit::Second),
            Arc::new(DurationSecondArray::from(vec![1])),
            DataType::Duration(TimeUnit::Millisecond),
            Arc::new(DurationMillisecondArray::from(vec![1000])),
        );
        assert!(got.is_empty());
    }

    #[test]
    fn decimal_scale_change_is_no_record_when_equal_and_value_changed_when_not() {
        let dec = |value: i128, scale: i8| -> ArrayRef {
            Arc::new(
                Decimal128Array::from(vec![value])
                    .with_precision_and_scale(10, scale)
                    .unwrap(),
            )
        };
        // (10,2) 1.00 == (10,4) 1.0000.
        let equal = one_column_diff(
            DataType::Decimal128(10, 2),
            dec(100, 2),
            DataType::Decimal128(10, 4),
            dec(10_000, 4),
        );
        assert!(equal.is_empty());
        // (10,2) 1.00 vs (10,4) 2.0000.
        let differ = one_column_diff(
            DataType::Decimal128(10, 2),
            dec(100, 2),
            DataType::Decimal128(10, 4),
            dec(20_000, 4),
        );
        assert_eq!(differ.len(), 1);
        assert_eq!(differ[0].4, "value_changed");
    }

    #[test]
    fn extreme_durations_render_without_a_sentinel() {
        // Values past chrono's range: arrow-cast's own second/millisecond
        // duration formatter writes "<invalid>" while returning Ok, which no
        // report value may ship; render_duration produces a real, distinct one.
        let dur = |unit: TimeUnit, v: i64| -> ArrayRef {
            match unit {
                TimeUnit::Second => Arc::new(DurationSecondArray::from(vec![v])),
                TimeUnit::Millisecond => Arc::new(DurationMillisecondArray::from(vec![v])),
                TimeUnit::Microsecond => Arc::new(DurationMicrosecondArray::from(vec![v])),
                TimeUnit::Nanosecond => Arc::new(DurationNanosecondArray::from(vec![v])),
            }
        };
        let cases = [
            (
                TimeUnit::Second,
                9_300_000_000_000_000_i64,
                9_400_000_000_000_000_i64,
            ),
            (TimeUnit::Millisecond, i64::MIN, i64::MIN + 1),
            (TimeUnit::Microsecond, i64::MAX, i64::MAX - 1),
            (TimeUnit::Nanosecond, i64::MIN, i64::MAX),
        ];
        for (unit, left, right) in cases {
            let dt = DataType::Duration(unit);
            let got = one_column_diff(dt.clone(), dur(unit, left), dt, dur(unit, right));
            assert_eq!(got.len(), 1, "{unit:?}");
            assert_eq!(got[0].4, "value_changed", "{unit:?}");
            let (old, new) = (got[0].2.as_deref().unwrap(), got[0].3.as_deref().unwrap());
            assert_ne!(old, new, "{unit:?}");
            assert!(
                !old.contains("invalid") && !new.contains("invalid"),
                "{unit:?}: {old} {new}"
            );
        }
    }

    #[test]
    fn duration_key_column_renders_iso_for_ordering() {
        // The sort key of a Duration key column at an extreme value must be the
        // ISO form, not the Arrow formatter's "<invalid>" sentinel. Exercised
        // through render_key_rows directly (the sort key is not in the output).
        let sch = schema(vec![
            Field::new("k", DataType::Duration(TimeUnit::Second), false),
            Field::new("v", DataType::Int64, true),
        ]);
        let batch = RecordBatch::try_new(
            sch,
            vec![
                Arc::new(DurationSecondArray::from(vec![9_300_000_000_000_000_i64])),
                Arc::new(Int64Array::from(vec![Some(1)])),
            ],
        )
        .unwrap();
        let rendered = super::render_key_rows(&batch, 1).unwrap();
        assert_eq!(rendered[0][0].as_deref(), Some("PT9300000000000000S"));
    }

    #[test]
    fn render_duration_produces_iso_seconds() {
        let render = |raw, unit| {
            let mut out = String::new();
            super::write_duration(raw, unit, &mut out);
            out
        };
        assert_eq!(render(3600, TimeUnit::Second), "PT3600S");
        assert_eq!(render(1, TimeUnit::Millisecond), "PT0.001S");
        assert_eq!(render(1500, TimeUnit::Millisecond), "PT1.5S");
        assert_eq!(render(1_500_000_000, TimeUnit::Nanosecond), "PT1.5S");
        assert_eq!(render(-1, TimeUnit::Second), "-PT1S");
        assert_eq!(render(-1500, TimeUnit::Millisecond), "-PT1.5S");
        assert_eq!(render(0, TimeUnit::Second), "PT0S");
    }

    #[test]
    fn equal_renderings_for_a_value_change_are_a_typed_error() {
        let same = Some("x");
        let error =
            super::check_distinct_renderings(super::CHANGE_VALUE, same, same, "c").unwrap_err();
        assert!(matches!(&error, TableDiffError::EqualRenderings { column } if column == "c"));
        // A type change may legitimately render alike (an aware/naive timestamp
        // of the same instant), so the guard only fires for value_changed.
        assert!(super::check_distinct_renderings(super::CHANGE_TYPE, same, same, "c").is_ok());
    }

    #[test]
    fn mixed_int_and_float_column_renders_each_in_its_own_type() {
        // Int64 vs Float64 share the Number domain but are not both floats, so
        // each side renders in its own type — 3 stays "3", not "3.0".
        let got = one_column_diff(
            DataType::Int64,
            Arc::new(Int64Array::from(vec![3])),
            DataType::Float64,
            Arc::new(Float64Array::from(vec![3.5])),
        );
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].4, "value_changed");
        assert_eq!(got[0].2.as_deref(), Some("3"));
        assert_eq!(got[0].3.as_deref(), Some("3.5"));
    }

    #[test]
    fn aware_timestamp_key_column_is_rendered_for_ordering() {
        // An aware-timestamp key exercises the key renderer's zone strip: without
        // it the formatter fails on the named zone and the whole diff errors.
        let sch = schema(vec![
            Field::new(
                "k",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("v", DataType::Int64, true),
        ]);
        let build = |v: i64| -> MemoryInput {
            reader(
                &sch,
                vec![
                    Arc::new(TimestampMicrosecondArray::from(vec![0]).with_timezone("UTC")),
                    Arc::new(Int64Array::from(vec![Some(v)])),
                ],
            )
        };
        let diff = diff_rows(&build(1), &build(2), &sch, &sch, &["k".to_string()]).unwrap();
        assert_eq!(diff.counts.cells_changed, 1);
        assert_eq!(diff.cells_changed.schema().field(0).name(), "k");
    }

    #[test]
    fn each_value_domain_paired_with_a_string_is_type_changed() {
        // A column of each non-string, non-null value domain on the left against
        // a Utf8 column on the right; a dictionary of Int64 covers the recursive
        // dictionary arm (its value domain is Number, not string).
        let dict_keys = Int32Array::from(vec![0]);
        let dict_values = Arc::new(Int64Array::from(vec![5]));
        let dict: DictionaryArray<Int32Type> =
            DictionaryArray::new(dict_keys, dict_values as ArrayRef);
        let cases: Vec<(DataType, ArrayRef)> = vec![
            (DataType::Int64, Arc::new(Int64Array::from(vec![5]))),
            (
                DataType::Decimal128(10, 2),
                Arc::new(
                    Decimal128Array::from(vec![100])
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
            ),
            (
                DataType::Binary,
                Arc::new(BinaryArray::from(vec![&b"x"[..]])),
            ),
            (
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                Arc::new(TimestampMicrosecondArray::from(vec![1]).with_timezone("UTC")),
            ),
            (DataType::Date32, Arc::new(Date32Array::from(vec![1]))),
            (
                DataType::Time32(TimeUnit::Second),
                Arc::new(Time32SecondArray::from(vec![1])),
            ),
            (
                DataType::Duration(TimeUnit::Second),
                Arc::new(DurationSecondArray::from(vec![1])),
            ),
            (
                DataType::Interval(IntervalUnit::YearMonth),
                Arc::new(IntervalYearMonthArray::from(vec![1])),
            ),
            (dict.data_type().clone(), Arc::new(dict)),
        ];

        for (data_type, array) in cases {
            let left_sch = schema(vec![id_field(), Field::new("c", data_type.clone(), true)]);
            let right_sch = schema(vec![id_field(), Field::new("c", DataType::Utf8, true)]);
            let left = reader(
                &left_sch,
                vec![Arc::new(Int64Array::from(vec![Some(1)])), array],
            );
            let right = reader(
                &right_sch,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1)])),
                    Arc::new(StringArray::from(vec![Some("x")])),
                ],
            );
            let diff = diff_rows(&left, &right, &left_sch, &right_sch, &key()).unwrap();
            let got = cells(&diff.cells_changed);
            assert_eq!(got.len(), 1, "{data_type:?}");
            assert_eq!(got[0].4, "type_changed", "{data_type:?}");
        }
    }

    #[test]
    fn lossless_type_change_at_equal_value_reports_no_cell() {
        let left_sch = schema(vec![id_field(), Field::new("v", DataType::Int32, false)]);
        let right_sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let left = reader(
            &left_sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int32Array::from(vec![7])),
            ],
        );
        let right = reader(
            &right_sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int64Array::from(vec![7])),
            ],
        );
        let diff = diff_rows(&left, &right, &left_sch, &right_sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
        assert_eq!(diff.counts.cells_changed, 0);
    }

    #[test]
    fn decimal_cell_renders_at_native_scale() {
        let sch = schema(vec![
            id_field(),
            Field::new("amount", DataType::Decimal128(18, 4), false),
        ]);
        let cell = |v: i128| -> MemoryInput {
            reader(
                &sch,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1)])),
                    Arc::new(
                        Decimal128Array::from(vec![v])
                            .with_precision_and_scale(18, 4)
                            .unwrap(),
                    ),
                ],
            )
        };
        // 20.0000 -> 20.5000.
        let diff = diff_rows(&cell(200_000), &cell(205_000), &sch, &sch, &key()).unwrap();
        assert_eq!(
            cells(&diff.cells_changed),
            vec![(
                "1".to_string(),
                "amount".to_string(),
                Some("20.0000".to_string()),
                Some("20.5000".to_string()),
                "value_changed".to_string(),
            )]
        );
    }

    #[test]
    fn only_the_differing_cells_of_a_changed_row_are_reported() {
        // A row changed by column `a` alone: the unchanged timestamp cell (equal
        // instant) and the both-null `n` cell are not reported, and only `a`
        // appears. Exercises the timestamp and null value domains, the
        // timezone-stripping render path, and the unchanged/both-null skips.
        let sch = schema(vec![
            id_field(),
            Field::new("a", DataType::Int64, true),
            Field::new("n", DataType::Null, true),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
        ]);
        let build = |a: i64| -> MemoryInput {
            reader(
                &sch,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1)])),
                    Arc::new(Int64Array::from(vec![Some(a)])),
                    Arc::new(NullArray::new(1)),
                    Arc::new(TimestampMicrosecondArray::from(vec![1_000_000]).with_timezone("UTC")),
                ],
            )
        };
        let diff = diff_rows(&build(5), &build(6), &sch, &sch, &key()).unwrap();
        assert_eq!(
            cells(&diff.cells_changed),
            vec![(
                "1".to_string(),
                "a".to_string(),
                Some("5".to_string()),
                Some("6".to_string()),
                "value_changed".to_string(),
            )]
        );
    }

    #[test]
    fn changed_timestamp_cell_renders_the_utc_instant() {
        // A tz-aware timestamp that changes renders both values as the UTC
        // instant (zone stripped, no timezone database) with the zone appended,
        // so it never renders identically to a naive timestamp of the same
        // instant.
        let sch = schema(vec![
            id_field(),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
        ]);
        let build = |micros: i64| -> MemoryInput {
            reader(
                &sch,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1)])),
                    Arc::new(TimestampMicrosecondArray::from(vec![micros]).with_timezone("UTC")),
                ],
            )
        };
        // 2024-01-01T00:00:00 -> +1s.
        let diff = diff_rows(
            &build(1_704_067_200_000_000),
            &build(1_704_067_201_000_000),
            &sch,
            &sch,
            &key(),
        )
        .unwrap();
        assert_eq!(
            cells(&diff.cells_changed),
            vec![(
                "1".to_string(),
                "ts".to_string(),
                Some("2024-01-01T00:00:00[UTC]".to_string()),
                Some("2024-01-01T00:00:01[UTC]".to_string()),
                "value_changed".to_string(),
            )]
        );
    }

    #[test]
    fn identical_tables_have_no_row_changes() {
        let diff = diff_int_tables(
            vec![Some(1), Some(2)],
            vec![10, 20],
            vec![Some(1), Some(2)],
            vec![10, 20],
        );
        assert_eq!(diff.counts.rows_added, 0);
        assert_eq!(diff.counts.rows_removed, 0);
        assert_eq!(diff.counts.rows_changed, 0);
        assert_eq!(diff.rows_added.num_rows(), 0);
        assert_eq!(diff.rows_removed.num_rows(), 0);
    }

    #[test]
    fn duplicate_key_on_left_only_is_reported_and_excluded() {
        // left ids 1,1,2; right ids 2,3. Key 1 is a left duplicate (2,0).
        let diff = diff_int_tables(
            vec![Some(1), Some(1), Some(2)],
            vec![10, 11, 20],
            vec![Some(2), Some(3)],
            vec![20, 30],
        );
        assert_eq!(diff.counts.duplicate_keys, 1);
        assert_eq!(
            diff.counts.rows_removed, 0,
            "the duplicate key is not removed"
        );
        assert_eq!(diff.counts.rows_added, 1);
        assert_eq!(ids(&diff.rows_added), BTreeSet::from([Some(3)]));

        let dup = &diff.duplicate_keys;
        assert_eq!(dup.num_rows(), 1);
        assert_eq!(ids(dup), BTreeSet::from([Some(1)]));
        let left_count = dup
            .column_by_name("left_count")
            .unwrap()
            .as_primitive::<Int64Type>();
        let right_count = dup
            .column_by_name("right_count")
            .unwrap()
            .as_primitive::<Int64Type>();
        assert_eq!(left_count.value(0), 2);
        assert_eq!(right_count.value(0), 0);
    }

    #[test]
    fn duplicate_key_on_right_only_is_captured_from_the_right() {
        // left id 1; right ids 2,2. Key 2 is a right-only duplicate (0,2).
        let diff = diff_int_tables(
            vec![Some(1)],
            vec![10],
            vec![Some(2), Some(2)],
            vec![20, 21],
        );
        assert_eq!(diff.counts.duplicate_keys, 1);
        assert_eq!(diff.counts.rows_added, 0, "the duplicate key is not added");
        assert_eq!(diff.counts.rows_removed, 1);

        let dup = &diff.duplicate_keys;
        assert_eq!(ids(dup), BTreeSet::from([Some(2)]));
        let left_count = dup
            .column_by_name("left_count")
            .unwrap()
            .as_primitive::<Int64Type>();
        let right_count = dup
            .column_by_name("right_count")
            .unwrap()
            .as_primitive::<Int64Type>();
        assert_eq!(left_count.value(0), 0);
        assert_eq!(right_count.value(0), 2);
    }

    #[test]
    fn duplicate_key_on_both_sides_combines_counts() {
        let diff = diff_int_tables(
            vec![Some(1), Some(1)],
            vec![10, 11],
            vec![Some(1), Some(1), Some(1)],
            vec![10, 11, 12],
        );
        assert_eq!(diff.counts.duplicate_keys, 1);
        let dup = &diff.duplicate_keys;
        let left_count = dup
            .column_by_name("left_count")
            .unwrap()
            .as_primitive::<Int64Type>();
        let right_count = dup
            .column_by_name("right_count")
            .unwrap()
            .as_primitive::<Int64Type>();
        assert_eq!(left_count.value(0), 2);
        assert_eq!(right_count.value(0), 3);
    }

    #[test]
    fn null_key_matches_itself_and_is_counted() {
        // Both sides have a null-keyed row; its v differs, so it is one changed
        // row, and the null key is counted once.
        let diff = diff_int_tables(
            vec![None, Some(1)],
            vec![10, 20],
            vec![None, Some(1)],
            vec![11, 20],
        );
        assert_eq!(diff.counts.null_keys, 1);
        assert_eq!(diff.counts.rows_changed, 1);
        assert_eq!(diff.counts.rows_added, 0);
        assert_eq!(diff.counts.rows_removed, 0);
    }

    #[test]
    fn null_key_present_on_one_side_is_removed() {
        let diff = diff_int_tables(vec![None], vec![10], vec![Some(1)], vec![20]);
        assert_eq!(diff.counts.null_keys, 1);
        assert_eq!(diff.counts.rows_removed, 1);
        assert_eq!(diff.counts.rows_added, 1);
        assert_eq!(ids(&diff.rows_removed), BTreeSet::from([None]));
    }

    #[test]
    fn int_width_change_with_equal_value_is_unchanged() {
        let left_schema = schema(vec![id_field(), Field::new("v", DataType::Int32, false)]);
        let right_schema = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let left = reader(
            &left_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int32Array::from(vec![5])),
            ],
        );
        let right = reader(
            &right_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int64Array::from(vec![5])),
            ],
        );
        let diff = diff_rows(&left, &right, &left_schema, &right_schema, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn signed_zero_floats_are_equal() {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Float64, false)]);
        let left = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Float64Array::from(vec![0.0])),
            ],
        );
        let right = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Float64Array::from(vec![-0.0])),
            ],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn distinct_floats_are_a_change() {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Float64, false)]);
        let left = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Float64Array::from(vec![1.5])),
            ],
        );
        let right = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Float64Array::from(vec![2.5])),
            ],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 1);
    }

    #[test]
    fn decimal_scale_difference_with_equal_value_is_unchanged() {
        let left_schema = schema(vec![
            id_field(),
            Field::new("v", DataType::Decimal128(10, 2), false),
        ]);
        let right_schema = schema(vec![
            id_field(),
            Field::new("v", DataType::Decimal128(10, 4), false),
        ]);
        // 1.00 (scale 2) == 1.0000 (scale 4).
        let left = reader(
            &left_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(
                    Decimal128Array::from(vec![100])
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
            ],
        );
        let right = reader(
            &right_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(
                    Decimal128Array::from(vec![10_000])
                        .with_precision_and_scale(10, 4)
                        .unwrap(),
                ),
            ],
        );
        let diff = diff_rows(&left, &right, &left_schema, &right_schema, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn timestamp_unit_difference_at_same_instant_is_unchanged() {
        let us = DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, Some("UTC".into()));
        let ms = DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, Some("UTC".into()));
        let left_schema = schema(vec![id_field(), Field::new("t", us, false)]);
        let right_schema = schema(vec![id_field(), Field::new("t", ms, false)]);
        // 2_000_000 us == 2_000 ms == the same instant.
        let left = reader(
            &left_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(TimestampMicrosecondArray::from(vec![2_000_000]).with_timezone("UTC")),
            ],
        );
        let right = reader(
            &right_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(TimestampMillisecondArray::from(vec![2_000]).with_timezone("UTC")),
            ],
        );
        let diff = diff_rows(&left, &right, &left_schema, &right_schema, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn date32_and_date64_same_day_are_unchanged() {
        // A Date32 and a whole-day Date64 of the same calendar day compare equal
        // (day 3 == 3 * 86_400_000 ms), so a schema migration between the two
        // types is not reported as a row change.
        let left_schema = schema(vec![id_field(), Field::new("d", DataType::Date32, false)]);
        let right_schema = schema(vec![id_field(), Field::new("d", DataType::Date64, false)]);
        let left = reader(
            &left_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Date32Array::from(vec![3])),
            ],
        );
        let right = reader(
            &right_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Date64Array::from(vec![3 * 86_400_000])),
            ],
        );
        let diff = diff_rows(&left, &right, &left_schema, &right_schema, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn date64_distinguishes_distinct_and_non_whole_day_values() {
        // Equal values are unchanged; a whole-day value and a sub-day value
        // within the same calendar day (which Arrow's whole-day contract forbids
        // but the hash still distinguishes) are a change.
        let sch = schema(vec![id_field(), Field::new("d", DataType::Date64, false)]);
        let with = |v: i64| {
            reader(
                &sch,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1)])),
                    Arc::new(Date64Array::from(vec![v])),
                ],
            )
        };
        assert_eq!(
            diff_rows(&with(0), &with(0), &sch, &sch, &key())
                .unwrap()
                .counts
                .rows_changed,
            0
        );
        assert_eq!(
            diff_rows(&with(0), &with(86_399_999), &sch, &sch, &key())
                .unwrap()
                .counts
                .rows_changed,
            1
        );
    }

    /// Diffs two one-row tables whose single non-key column `v` differs, and
    /// asserts the row is reported changed — proving the type is hashed, not
    /// skipped.
    fn assert_value_change_detected(value_type: DataType, left: ArrayRef, right: ArrayRef) {
        let sch = schema(vec![id_field(), Field::new("v", value_type, false)]);
        let left = reader(&sch, vec![Arc::new(Int64Array::from(vec![Some(1)])), left]);
        let right = reader(&sch, vec![Arc::new(Int64Array::from(vec![Some(1)])), right]);
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 1);
    }

    #[test]
    fn time32_value_change_is_detected() {
        assert_value_change_detected(
            DataType::Time32(TimeUnit::Second),
            Arc::new(Time32SecondArray::from(vec![1])),
            Arc::new(Time32SecondArray::from(vec![2])),
        );
    }

    #[test]
    fn time64_value_change_is_detected() {
        assert_value_change_detected(
            DataType::Time64(TimeUnit::Microsecond),
            Arc::new(Time64MicrosecondArray::from(vec![1])),
            Arc::new(Time64MicrosecondArray::from(vec![2])),
        );
    }

    #[test]
    fn duration_value_change_is_detected() {
        assert_value_change_detected(
            DataType::Duration(TimeUnit::Second),
            Arc::new(DurationSecondArray::from(vec![1])),
            Arc::new(DurationSecondArray::from(vec![2])),
        );
    }

    #[test]
    fn interval_value_change_is_detected() {
        assert_value_change_detected(
            DataType::Interval(arrow_schema::IntervalUnit::YearMonth),
            Arc::new(IntervalYearMonthArray::from(vec![1])),
            Arc::new(IntervalYearMonthArray::from(vec![2])),
        );
    }

    #[test]
    fn decimal32_value_change_is_detected() {
        let d = |v: i32| {
            Decimal32Array::from(vec![v])
                .with_precision_and_scale(8, 2)
                .unwrap()
        };
        assert_value_change_detected(
            DataType::Decimal32(8, 2),
            Arc::new(d(100)),
            Arc::new(d(200)),
        );
    }

    #[test]
    fn decimal64_value_change_is_detected() {
        let d = |v: i64| {
            Decimal64Array::from(vec![v])
                .with_precision_and_scale(16, 2)
                .unwrap()
        };
        assert_value_change_detected(
            DataType::Decimal64(16, 2),
            Arc::new(d(100)),
            Arc::new(d(200)),
        );
    }

    #[test]
    fn null_column_hashes_and_is_unchanged() {
        let sch = schema(vec![id_field(), Field::new("n", DataType::Null, true)]);
        let make = || {
            reader(
                &sch,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1)])),
                    Arc::new(NullArray::new(1)) as ArrayRef,
                ],
            )
        };
        let diff = diff_rows(&make(), &make(), &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn decimal256_value_change_is_detected() {
        let d = |v: i128| {
            Decimal256Array::from(vec![i256::from_i128(v)])
                .with_precision_and_scale(40, 2)
                .unwrap()
        };
        assert_value_change_detected(
            DataType::Decimal256(40, 2),
            Arc::new(d(100)),
            Arc::new(d(200)),
        );
    }

    #[test]
    fn decimal256_equal_value_across_scales_is_unchanged() {
        let left_schema = schema(vec![
            id_field(),
            Field::new("v", DataType::Decimal256(40, 2), false),
        ]);
        let right_schema = schema(vec![
            id_field(),
            Field::new("v", DataType::Decimal256(40, 4), false),
        ]);
        let left = reader(
            &left_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(
                    Decimal256Array::from(vec![i256::from_i128(100)])
                        .with_precision_and_scale(40, 2)
                        .unwrap(),
                ),
            ],
        );
        let right = reader(
            &right_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(
                    Decimal256Array::from(vec![i256::from_i128(10_000)])
                        .with_precision_and_scale(40, 4)
                        .unwrap(),
                ),
            ],
        );
        // Value 1.00 == 1.0000; the column is not the key, so the scale change is
        // a schema change but the row is unchanged.
        let diff = diff_rows(&left, &right, &left_schema, &right_schema, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn run_end_encoded_non_key_column_is_refused() {
        use arrow_array::RunArray;
        let run_ends = Int32Array::from(vec![1]);
        let values = Int64Array::from(vec![10]);
        let run: RunArray<arrow_array::types::Int32Type> =
            RunArray::try_new(&run_ends, &values).unwrap();
        let sch = schema(vec![
            id_field(),
            Field::new("v", run.data_type().clone(), true),
        ]);
        let make = || {
            reader(
                &sch,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1)])),
                    Arc::new(run.clone()),
                ],
            )
        };
        let error = diff_rows(&make(), &make(), &sch, &sch, &key()).unwrap_err();
        assert!(
            matches!(error, TableDiffError::UnsupportedRowType { column, .. } if column == "v")
        );
    }

    #[test]
    fn hash_cell_refuses_an_unsupported_scalar_type() {
        // A run-end-encoded cell reached directly.
        use arrow_array::RunArray;
        let run_ends = Int32Array::from(vec![1]);
        let values = Int64Array::from(vec![10]);
        let run: RunArray<arrow_array::types::Int32Type> =
            RunArray::try_new(&run_ends, &values).unwrap();
        let array: ArrayRef = Arc::new(run);
        let hasher = super::RowHasher::new().unwrap();
        let mut cell = hasher.start(super::DOMAIN_ROW);
        let error = super::hash_cell(&mut cell, &array, "c", 0).unwrap_err();
        assert!(
            matches!(error, TableDiffError::UnsupportedRowType { column, .. } if column == "c")
        );
    }

    #[test]
    fn adjacent_string_cells_are_not_confused_by_framing() {
        // The two rows are ("x", "\x04y") and ("x\x04", "y"), where `\x04` is
        // `TAG_STR` itself: without the length prefix in `hash_bytes` both flatten
        // to the byte stream `04 78 04 04 79`.
        let tag = char::from(super::TAG_STR); // U+0004
        let sch = schema(vec![
            id_field(),
            Field::new("p", DataType::Utf8, false),
            Field::new("q", DataType::Utf8, false),
        ]);
        let left = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(StringArray::from(vec!["x".to_string()])),
                Arc::new(StringArray::from(vec![format!("{tag}y")])),
            ],
        );
        let right = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(StringArray::from(vec![format!("x{tag}")])),
                Arc::new(StringArray::from(vec!["y".to_string()])),
            ],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 1);
    }

    #[test]
    fn null_versus_empty_string_is_a_change() {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Utf8, true)]);
        let left = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(StringArray::from(vec![None::<&str>])),
            ],
        );
        let right = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(StringArray::from(vec![Some("")])),
            ],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 1);
    }

    #[test]
    fn dictionary_encoded_key_and_value_decode_before_hashing() {
        // A dictionary-encoded string value equals the plain string; used as a
        // value column here so decoding is exercised on both key and value paths
        // via the string key test below.
        let plain = DataType::Utf8;
        let dict = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let left_schema = schema(vec![id_field(), Field::new("s", dict, false)]);
        let right_schema = schema(vec![id_field(), Field::new("s", plain, false)]);
        let dict_array = StringArray::from(vec!["x"])
            .into_iter()
            .collect::<arrow_array::DictionaryArray<arrow_array::types::Int32Type>>();
        let left = reader(
            &left_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(dict_array),
            ],
        );
        let right = reader(
            &right_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(StringArray::from(vec!["x"])),
            ],
        );
        let diff = diff_rows(&left, &right, &left_schema, &right_schema, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn string_key_matches_across_sides() {
        let sch = schema(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("v", DataType::Int64, false),
        ]);
        let left = reader(
            &sch,
            vec![
                Arc::new(StringArray::from(vec!["a", "b"])),
                Arc::new(Int64Array::from(vec![1, 2])),
            ],
        );
        let right = reader(
            &sch,
            vec![
                Arc::new(StringArray::from(vec!["b", "c"])),
                Arc::new(Int64Array::from(vec![2, 3])),
            ],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &["name".to_string()]).unwrap();
        assert_eq!(diff.counts.rows_removed, 1);
        assert_eq!(diff.counts.rows_added, 1);
        let removed = diff
            .rows_removed
            .column_by_name("name")
            .unwrap()
            .as_string::<i32>()
            .value(0);
        assert_eq!(removed, "a");
    }

    #[test]
    fn columns_only_on_one_side_do_not_cause_row_changes() {
        let left_schema = schema(vec![
            id_field(),
            Field::new("keep", DataType::Int64, false),
            Field::new("only_left", DataType::Int64, false),
        ]);
        let right_schema = schema(vec![
            id_field(),
            Field::new("keep", DataType::Int64, false),
            Field::new("only_right", DataType::Int64, false),
        ]);
        let left = reader(
            &left_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int64Array::from(vec![10])),
                Arc::new(Int64Array::from(vec![99])),
            ],
        );
        let right = reader(
            &right_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int64Array::from(vec![10])),
                Arc::new(Int64Array::from(vec![77])),
            ],
        );
        let diff = diff_rows(&left, &right, &left_schema, &right_schema, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn key_only_tables_match_on_the_key() {
        let sch = schema(vec![id_field()]);
        let left = reader(
            &sch,
            vec![Arc::new(Int64Array::from(vec![Some(1), Some(2)]))],
        );
        let right = reader(
            &sch,
            vec![Arc::new(Int64Array::from(vec![Some(2), Some(3)]))],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_removed, 1);
        assert_eq!(diff.counts.rows_added, 1);
        assert_eq!(diff.counts.rows_changed, 0);
    }

    #[test]
    fn empty_tables_produce_empty_results() {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let empty: Vec<RecordBatch> = vec![];
        let left = multi_reader(&sch, empty.clone());
        let right = multi_reader(&sch, empty);
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_added, 0);
        assert_eq!(diff.counts.rows_removed, 0);
        assert_eq!(diff.rows_added.num_rows(), 0);
        assert_eq!(diff.duplicate_keys.num_rows(), 0);
    }

    #[test]
    fn rows_are_diffed_across_multiple_batches() {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let batch = |ids: Vec<i64>, vs: Vec<i64>| {
            RecordBatch::try_new(
                sch.clone(),
                vec![
                    Arc::new(Int64Array::from(ids)) as ArrayRef,
                    Arc::new(Int64Array::from(vs)),
                ],
            )
            .unwrap()
        };
        let left = multi_reader(
            &sch,
            vec![batch(vec![1, 2], vec![10, 20]), batch(vec![3], vec![30])],
        );
        let right = multi_reader(
            &sch,
            vec![batch(vec![2], vec![20]), batch(vec![3, 4], vec![31, 40])],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_removed, 1);
        assert_eq!(diff.counts.rows_added, 1);
        assert_eq!(diff.counts.rows_changed, 1);
        assert_eq!(ids(&diff.rows_removed), BTreeSet::from([Some(1)]));
        assert_eq!(ids(&diff.rows_added), BTreeSet::from([Some(4)]));
    }

    #[test]
    fn nested_non_key_column_is_skipped_not_compared() {
        let list = DataType::List(Arc::new(Field::new("item", DataType::Int64, true)));
        let sch = schema(vec![id_field(), Field::new("xs", list, true)]);
        let left_xs = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![Some(vec![Some(1)])]);
        let right_xs = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![Some(vec![Some(9)])]);
        let left = reader(
            &sch,
            vec![Arc::new(Int64Array::from(vec![Some(1)])), Arc::new(left_xs)],
        );
        let right = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(right_xs),
            ],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
        assert_eq!(diff.counts.rows_added, 0);
        assert_eq!(diff.counts.rows_removed, 0);
    }

    #[test]
    fn nested_key_column_is_rejected() {
        let list = DataType::List(Arc::new(Field::new("item", DataType::Int64, true)));
        let sch = schema(vec![
            Field::new("k", list, true),
            Field::new("v", DataType::Int64, false),
        ]);
        let xs = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![Some(vec![Some(1)])]);
        let make = || {
            MemoryInput::new(
                sch.clone(),
                vec![
                    RecordBatch::try_new(
                        sch.clone(),
                        vec![
                            Arc::new(xs.clone()) as ArrayRef,
                            Arc::new(Int64Array::from(vec![1])),
                        ],
                    )
                    .unwrap(),
                ],
            )
        };
        let error = diff_rows(&make(), &make(), &sch, &sch, &["k".to_string()]).unwrap_err();
        assert!(
            matches!(error, TableDiffError::UnsupportedRowType { column, .. } if column == "k")
        );
    }

    /// Hashes a single-cell row under the row domain, for the hash-sensitivity
    /// tests below.
    fn cell_hash(hasher: &super::RowHasher, array: ArrayRef) -> u128 {
        super::hash_row(hasher, super::DOMAIN_ROW, &[array], &["c"], 0).unwrap()
    }

    #[test]
    fn hash_distinguishes_and_equates_scalar_values() {
        let hasher = super::RowHasher::new().unwrap();

        // Decimals: distinct values differ; the same value at different scales
        // (trailing zeros removed) is equal.
        let dec = |v: i128, s: i8| -> ArrayRef {
            Arc::new(
                Decimal128Array::from(vec![v])
                    .with_precision_and_scale(20, s)
                    .unwrap(),
            )
        };
        assert_ne!(
            cell_hash(&hasher, dec(100, 2)),
            cell_hash(&hasher, dec(200, 2))
        );
        assert_eq!(
            cell_hash(&hasher, dec(100, 2)),
            cell_hash(&hasher, dec(10_000, 4))
        );

        // Timestamps: distinct instants differ; the same instant across units is
        // equal.
        let micros: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![2_000_000]));
        let other_micros: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![3_000_000]));
        let millis: ArrayRef = Arc::new(TimestampMillisecondArray::from(vec![2_000]));
        assert_ne!(
            cell_hash(&hasher, micros.clone()),
            cell_hash(&hasher, other_micros)
        );
        assert_eq!(cell_hash(&hasher, micros), cell_hash(&hasher, millis));

        // Dates: distinct days differ; the same raw value is equal.
        let day_three: ArrayRef = Arc::new(Date32Array::from(vec![3]));
        let day_four: ArrayRef = Arc::new(Date32Array::from(vec![4]));
        let day_three_again: ArrayRef = Arc::new(Date32Array::from(vec![3]));
        assert_ne!(
            cell_hash(&hasher, day_three.clone()),
            cell_hash(&hasher, day_four)
        );
        assert_eq!(
            cell_hash(&hasher, day_three),
            cell_hash(&hasher, day_three_again)
        );

        // Integers of different widths but the same value are equal; different
        // values differ.
        let i32v: ArrayRef = Arc::new(Int32Array::from(vec![7]));
        let seven_wide: ArrayRef = Arc::new(Int64Array::from(vec![7]));
        let eight: ArrayRef = Arc::new(Int64Array::from(vec![8]));
        assert_eq!(
            cell_hash(&hasher, i32v),
            cell_hash(&hasher, seven_wide.clone())
        );
        assert_ne!(cell_hash(&hasher, seven_wide), cell_hash(&hasher, eight));

        // Strings.
        let sa: ArrayRef = Arc::new(StringArray::from(vec!["a"]));
        let sb: ArrayRef = Arc::new(StringArray::from(vec!["b"]));
        assert_ne!(cell_hash(&hasher, sa), cell_hash(&hasher, sb));
    }

    #[test]
    fn hash_of_large_integral_floats_stays_distinct() {
        // Two distinct integral floats past 2^53 keep their bit patterns (they do
        // not fold to an integer).
        let hasher = super::RowHasher::new().unwrap();
        let f1: ArrayRef = Arc::new(Float64Array::from(vec![1e300]));
        let f2: ArrayRef = Arc::new(Float64Array::from(vec![2e300]));
        assert_ne!(cell_hash(&hasher, f1), cell_hash(&hasher, f2));
    }

    #[test]
    fn hash_uses_both_128_bit_halves() {
        // SipHash-1-3's 128-bit output must populate both halves: across a run of
        // inputs, at least one has a non-zero top half and at least one has the
        // two halves unequal.
        let keyed = super::RowHasher::new().unwrap();
        let outputs: Vec<u128> = (0..16)
            .map(|v| cell_hash(&keyed, Arc::new(Int64Array::from(vec![v])) as ArrayRef))
            .collect();
        assert!(
            outputs.iter().any(|h| h >> 64 != 0),
            "the top 64 bits must be used"
        );
        assert!(
            outputs
                .iter()
                .any(|h| (h >> 64) != (h & u128::from(u64::MAX))),
            "the two 64-bit halves must differ"
        );
    }

    #[test]
    fn key_and_row_domains_hash_differently() {
        let hasher = super::RowHasher::new().unwrap();
        let cell: ArrayRef = Arc::new(Int64Array::from(vec![5]));
        let as_key = super::hash_row(
            &hasher,
            super::DOMAIN_KEY,
            std::slice::from_ref(&cell),
            &["c"],
            0,
        )
        .unwrap();
        let as_row = super::hash_row(&hasher, super::DOMAIN_ROW, &[cell], &["c"], 0).unwrap();
        assert_ne!(as_key, as_row);
    }

    #[test]
    fn three_column_composite_key_duplicate_report_keeps_every_key_column() {
        // A 3-column key exercises the key-field count in the duplicate report's
        // schema (key columns are all fields but the last two counts).
        let sch = schema(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
            Field::new("c", DataType::Int64, true),
            Field::new("v", DataType::Int64, false),
        ]);
        // (1,2,3) appears twice on the left: a duplicate key.
        let left = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![1, 1])),
                Arc::new(Int64Array::from(vec![2, 2])),
                Arc::new(Int64Array::from(vec![3, 3])),
                Arc::new(Int64Array::from(vec![10, 11])),
            ],
        );
        let right = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![9])),
                Arc::new(Int64Array::from(vec![9])),
                Arc::new(Int64Array::from(vec![9])),
                Arc::new(Int64Array::from(vec![90])),
            ],
        );
        let diff = diff_rows(
            &left,
            &right,
            &sch,
            &sch,
            &["a".to_string(), "b".to_string(), "c".to_string()],
        )
        .unwrap();
        assert_eq!(diff.counts.duplicate_keys, 1);

        let dup = &diff.duplicate_keys;
        assert_eq!(
            dup.schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect::<Vec<_>>(),
            vec!["a", "b", "c", "left_count", "right_count"]
        );
        assert_eq!(dup.column(0).as_primitive::<Int64Type>().value(0), 1);
        assert_eq!(dup.column(1).as_primitive::<Int64Type>().value(0), 2);
        assert_eq!(dup.column(2).as_primitive::<Int64Type>().value(0), 3);
    }

    #[test]
    fn dictionary_non_key_value_change_is_detected() {
        // A dictionary-encoded non-key column is hashable, so a changed value is
        // a row change.
        let dict_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let sch = schema(vec![id_field(), Field::new("s", dict_type, false)]);
        let left_s: arrow_array::DictionaryArray<arrow_array::types::Int32Type> =
            StringArray::from(vec!["a"]).into_iter().collect();
        let right_s: arrow_array::DictionaryArray<arrow_array::types::Int32Type> =
            StringArray::from(vec!["b"]).into_iter().collect();
        let left = reader(
            &sch,
            vec![Arc::new(Int64Array::from(vec![Some(1)])), Arc::new(left_s)],
        );
        let right = reader(
            &sch,
            vec![Arc::new(Int64Array::from(vec![Some(1)])), Arc::new(right_s)],
        );
        let diff = diff_rows(&left, &right, &sch, &sch, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 1);
    }

    #[test]
    fn string_and_binary_of_the_same_bytes_hash_differently() {
        // The per-cell type tag disambiguates kinds: a Utf8 "x" and a Binary
        // b"x" carry the same length and bytes, so only the tag separates them.
        let hasher = super::RowHasher::new().unwrap();
        let as_str: ArrayRef = Arc::new(StringArray::from(vec!["x"]));
        let as_bin: ArrayRef = Arc::new(BinaryArray::from(vec![&b"x"[..]]));
        assert_ne!(cell_hash(&hasher, as_str), cell_hash(&hasher, as_bin));
    }

    #[test]
    fn time_unit_change_is_detected() {
        // 1 second (10^9 ns) and 1 millisecond (10^6 ns) are different clock
        // times, so they differ after the shared nanosecond normalization.
        let left_schema = schema(vec![
            id_field(),
            Field::new("t", DataType::Time32(TimeUnit::Second), false),
        ]);
        let right_schema = schema(vec![
            id_field(),
            Field::new("t", DataType::Time32(TimeUnit::Millisecond), false),
        ]);
        let left = reader(
            &left_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Time32SecondArray::from(vec![1])),
            ],
        );
        let right = reader(
            &right_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Time32MillisecondArray::from(vec![1])),
            ],
        );
        let diff = diff_rows(&left, &right, &left_schema, &right_schema, &key()).unwrap();
        assert_eq!(diff.counts.rows_changed, 1);
    }

    #[test]
    fn remaining_temporal_and_view_variants_are_hashed() {
        // Cover the time/duration/interval unit variants and the binary view arm
        // not exercised by the tests above; each distinct value must be a change.
        assert_value_change_detected(
            DataType::Time32(TimeUnit::Millisecond),
            Arc::new(Time32MillisecondArray::from(vec![1])),
            Arc::new(Time32MillisecondArray::from(vec![2])),
        );
        assert_value_change_detected(
            DataType::Time64(TimeUnit::Nanosecond),
            Arc::new(Time64NanosecondArray::from(vec![1])),
            Arc::new(Time64NanosecondArray::from(vec![2])),
        );
        assert_value_change_detected(
            DataType::Duration(TimeUnit::Nanosecond),
            Arc::new(DurationNanosecondArray::from(vec![1])),
            Arc::new(DurationNanosecondArray::from(vec![2])),
        );
        assert_value_change_detected(
            DataType::Interval(arrow_schema::IntervalUnit::DayTime),
            Arc::new(IntervalDayTimeArray::from(vec![IntervalDayTime::new(1, 0)])),
            Arc::new(IntervalDayTimeArray::from(vec![IntervalDayTime::new(2, 0)])),
        );
        assert_value_change_detected(
            DataType::Interval(arrow_schema::IntervalUnit::MonthDayNano),
            Arc::new(IntervalMonthDayNanoArray::from(vec![
                IntervalMonthDayNano::new(1, 0, 0),
            ])),
            Arc::new(IntervalMonthDayNanoArray::from(vec![
                IntervalMonthDayNano::new(2, 0, 0),
            ])),
        );
        assert_value_change_detected(
            DataType::BinaryView,
            Arc::new(BinaryViewArray::from(vec![&b"a"[..]])),
            Arc::new(BinaryViewArray::from(vec![&b"b"[..]])),
        );
    }

    #[test]
    fn unhashable_scalar_value_types_are_refused_over_empty_input() {
        // Scalar types arrow-rs has no array for (invalid Time32/Time64 units,
        // a negative-width FixedSizeBinary) are refused up front, so an empty
        // table with such a column errors cleanly instead of panicking when the
        // empty output array is built — whether the column is on both sides or
        // on one side only (a one-sided column still reaches the added/removed
        // output's full schema).
        let invalid = [
            DataType::Time32(TimeUnit::Microsecond),
            DataType::Time32(TimeUnit::Nanosecond),
            DataType::Time64(TimeUnit::Second),
            DataType::Time64(TimeUnit::Millisecond),
            DataType::FixedSizeBinary(-1),
        ];
        for dt in invalid {
            let with = schema(vec![id_field(), Field::new("v", dt.clone(), true)]);
            let without = schema(vec![id_field()]);
            let empty_with = MemoryInput::new(with.clone(), Vec::new());
            let empty_without = MemoryInput::new(without.clone(), Vec::new());

            // Both sides, left-only, and right-only all refuse cleanly.
            for (left_input, left_schema, right_input, right_schema) in [
                (&empty_with, &with, &empty_with, &with),
                (&empty_with, &with, &empty_without, &without),
                (&empty_without, &without, &empty_with, &with),
            ] {
                let error = diff_rows(left_input, right_input, left_schema, right_schema, &key())
                    .unwrap_err();
                assert!(
                    matches!(error, TableDiffError::UnsupportedRowType { ref column, .. } if column == "v"),
                    "{dt:?} should be refused, got {error:?}"
                );
            }
        }
    }

    #[test]
    fn read_error_from_a_failing_reader_is_surfaced() {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let bad = FailingInput {
            schema: sch.clone(),
        };
        let good = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int64Array::from(vec![1])),
            ],
        );
        let error = diff_rows(&bad, &good, &sch, &sch, &key()).unwrap_err();
        assert!(matches!(error, TableDiffError::Read { .. }));
    }

    /// What the naive in-memory reference computes for a case.
    #[derive(Debug, PartialEq, Eq)]
    struct Naive {
        added: usize,
        removed: usize,
        changed: usize,
        dup: usize,
        null: usize,
        added_ids: BTreeSet<Option<i64>>,
        removed_ids: BTreeSet<Option<i64>>,
        /// The changed cells as [`CellRow`] tuples.
        cells: BTreeSet<CellRow>,
    }

    // Property test: the counts and the added/removed key sets equal a naive
    // in-memory reference on random small int tables (with duplicates and null
    // keys forced by a tiny key range).
    fn naive_counts(left: &[(Option<i64>, i64)], right: &[(Option<i64>, i64)]) -> Naive {
        let mut lg: BTreeMap<Option<i64>, Vec<i64>> = BTreeMap::new();
        let mut rg: BTreeMap<Option<i64>, Vec<i64>> = BTreeMap::new();
        for &(k, v) in left {
            lg.entry(k).or_default().push(v);
        }
        for &(k, v) in right {
            rg.entry(k).or_default().push(v);
        }

        let mut keys: BTreeSet<Option<i64>> = BTreeSet::new();
        keys.extend(lg.keys().copied());
        keys.extend(rg.keys().copied());

        let (mut added, mut removed, mut changed, mut dup, mut null) = (0, 0, 0, 0, 0);
        let mut added_ids = BTreeSet::new();
        let mut removed_ids = BTreeSet::new();
        let mut cells = BTreeSet::new();
        for k in keys {
            if k.is_none() {
                null += 1;
            }
            let lc = lg.get(&k).map_or(0, Vec::len);
            let rc = rg.get(&k).map_or(0, Vec::len);
            if lc > 1 || rc > 1 {
                dup += 1;
            } else if lc == 1 && rc == 0 {
                removed += 1;
                removed_ids.insert(k);
            } else if lc == 0 && rc == 1 {
                added += 1;
                added_ids.insert(k);
            } else if lg[&k][0] != rg[&k][0] {
                changed += 1;
                // `v` is a non-null Int64 on both sides here, so every changed
                // cell is a `value_changed` rendered as a base-10 integer.
                cells.insert((
                    k.map(|i| i.to_string()).unwrap_or_default(),
                    "v".to_string(),
                    Some(lg[&k][0].to_string()),
                    Some(rg[&k][0].to_string()),
                    "value_changed".to_string(),
                ));
            }
        }
        Naive {
            added,
            removed,
            changed,
            dup,
            null,
            added_ids,
            removed_ids,
            cells,
        }
    }

    fn run_case(left: &[(Option<i64>, i64)], right: &[(Option<i64>, i64)]) {
        run_case_typed(left, right, false);
    }

    /// Runs a case, optionally with the left `v` column as `Int32` and the right
    /// as `Int64` (two types per column). Integer widening folds, so the naive
    /// value-equality reference and the base-10 renderings stay correct.
    fn run_case_typed(left: &[(Option<i64>, i64)], right: &[(Option<i64>, i64)], widen: bool) {
        let left_v_type = if widen {
            DataType::Int32
        } else {
            DataType::Int64
        };
        let left_sch = schema(vec![id_field(), Field::new("v", left_v_type, false)]);
        let right_sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let left_reader = {
            let id: Int64Array = left.iter().map(|&(k, _)| k).collect();
            let v: ArrayRef = if widen {
                #[allow(clippy::cast_possible_truncation)]
                Arc::new(Int32Array::from(
                    left.iter().map(|&(_, val)| val as i32).collect::<Vec<_>>(),
                ))
            } else {
                Arc::new(Int64Array::from(
                    left.iter().map(|&(_, val)| Some(val)).collect::<Vec<_>>(),
                ))
            };
            reader(&left_sch, vec![Arc::new(id), v])
        };
        let to_right = |rows: &[(Option<i64>, i64)]| {
            let id: Int64Array = rows.iter().map(|&(k, _)| k).collect();
            let v: Int64Array = rows.iter().map(|&(_, val)| Some(val)).collect();
            reader(&right_sch, vec![Arc::new(id), Arc::new(v)])
        };
        let diff = diff_rows(
            &left_reader,
            &to_right(right),
            &left_sch,
            &right_sch,
            &key(),
        )
        .unwrap();
        let naive = naive_counts(left, right);
        assert_eq!(diff.counts.rows_added, naive.added, "added count");
        assert_eq!(diff.counts.rows_removed, naive.removed, "removed count");
        assert_eq!(diff.counts.rows_changed, naive.changed, "changed count");
        assert_eq!(diff.counts.duplicate_keys, naive.dup, "duplicate count");
        assert_eq!(diff.counts.null_keys, naive.null, "null-key count");
        assert_eq!(ids(&diff.rows_added), naive.added_ids, "added ids");
        assert_eq!(ids(&diff.rows_removed), naive.removed_ids, "removed ids");
        let got: BTreeSet<_> = cells(&diff.cells_changed).into_iter().collect();
        assert_eq!(got, naive.cells, "changed cells");
        assert_eq!(diff.counts.cells_changed, naive.cells.len(), "cell count");
    }

    proptest::proptest! {
        #[test]
        fn matches_naive_reference(
            left in proptest::collection::vec(
                (proptest::option::weighted(0.15, 0i64..6), 0i64..4), 0..12usize),
            right in proptest::collection::vec(
                (proptest::option::weighted(0.15, 0i64..6), 0i64..4), 0..12usize),
        ) {
            run_case(&left, &right);
        }

        // The same reference with two types per column: `Int32` on the left,
        // `Int64` on the right. Equal values fold and are not reported; different
        // values are `value_changed`, never `type_changed`.
        #[test]
        fn matches_naive_reference_across_int_widths(
            left in proptest::collection::vec(
                (proptest::option::weighted(0.15, 0i64..6), 0i64..4), 0..12usize),
            right in proptest::collection::vec(
                (proptest::option::weighted(0.15, 0i64..6), 0i64..4), 0..12usize),
        ) {
            run_case_typed(&left, &right, true);
        }
    }

    /// Splits `rows` into `chunks` batches so the parallel path has more than
    /// one batch to hash, reorder, and merge.
    fn chunked_reader(sch: &SchemaRef, rows: &[(Option<i64>, i64)], chunks: usize) -> MemoryInput {
        let chunk_size = rows.len().div_ceil(chunks).max(1);
        let batches: Vec<RecordBatch> = rows
            .chunks(chunk_size)
            .map(|chunk| {
                let id: Int64Array = chunk.iter().map(|&(k, _)| k).collect();
                let v: Int64Array = chunk.iter().map(|&(_, val)| Some(val)).collect();
                RecordBatch::try_new(sch.clone(), vec![Arc::new(id), Arc::new(v)]).unwrap()
            })
            .collect();
        MemoryInput::new(sch.clone(), batches)
    }

    /// Forces the parallel path for this thread regardless of input size, so a
    /// small test input still exercises the workers.
    fn force_parallel_path() {
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|cell| cell.set(Some(0)));
    }

    /// Restores the real size gate for this thread.
    fn use_real_size_gate() {
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|cell| cell.set(None));
    }

    /// Asserts the multi-threaded row diff is byte-identical to the
    /// single-threaded one — same batches, same ordering, same counts — at
    /// several thread counts, over a multi-batch input. Forces the parallel path
    /// so small inputs still run the workers.
    fn assert_parallel_matches(left: &[(Option<i64>, i64)], right: &[(Option<i64>, i64)]) {
        force_parallel_path();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let left_in = chunked_reader(&sch, left, 4);
        let right_in = chunked_reader(&sch, right, 4);
        let baseline = diff_rows_with(&left_in, &right_in, &sch, &sch, &key(), 1).unwrap();
        for threads in [2usize, 4, 8] {
            let before = super::parallel_hash_passes();
            let parallel =
                diff_rows_with(&left_in, &right_in, &sch, &sch, &key(), threads).unwrap();
            assert!(
                super::parallel_hash_passes() > before,
                "the forced parallel path must run the workers at threads={threads}"
            );
            assert_eq!(
                parallel, baseline,
                "threads={threads} must match the single-threaded diff"
            );
        }
    }

    proptest::proptest! {
        // The parallel row diff (2/4/8 workers, partitioned by key hash) is
        // byte-identical to the single-threaded diff over random multi-batch
        // int tables whose tiny key range forces duplicates and null keys.
        #[test]
        fn parallel_diff_matches_single_threaded(
            left in proptest::collection::vec(
                (proptest::option::weighted(0.15, 0i64..8), 0i64..4), 0..40usize),
            right in proptest::collection::vec(
                (proptest::option::weighted(0.15, 0i64..8), 0i64..4), 0..40usize),
        ) {
            assert_parallel_matches(&left, &right);
        }
    }

    #[test]
    fn parallel_matches_on_a_duplicate_heavy_input() {
        // Keys repeat within and across batches on both sides: exercises the
        // ordered duplicate capture on the parallel materialize path.
        let left: Vec<(Option<i64>, i64)> = (0..60).map(|i| (Some(i % 5), i)).collect();
        let right: Vec<(Option<i64>, i64)> = (0..60).map(|i| (Some(i % 5), i + 1)).collect();
        assert_parallel_matches(&left, &right);
    }

    #[test]
    fn parallel_matches_when_every_row_changed() {
        let left: Vec<(Option<i64>, i64)> = (0..50).map(|i| (Some(i), 0)).collect();
        let right: Vec<(Option<i64>, i64)> = (0..50).map(|i| (Some(i), 1)).collect();
        assert_parallel_matches(&left, &right);
    }

    // --- Streaming (spilled, partitioned) cell pass -----------------------

    /// Asserts the streaming cell pass (threads > 1) is byte-identical to the
    /// sequential one over a rich, multi-batch, multi-type input, and that the
    /// parallel diff actually takes the streaming cell path while the
    /// single-threaded one does not.
    fn assert_streaming_matches_rich<L: TableInput, R: TableInput>(
        left: &L,
        right: &R,
        left_schema: &Schema,
        right_schema: &Schema,
        key: &[String],
    ) {
        force_parallel_path();
        let before_seq = super::cell_streaming_passes();
        let baseline = diff_rows_with(left, right, left_schema, right_schema, key, 1).unwrap();
        assert_eq!(
            super::cell_streaming_passes(),
            before_seq,
            "threads=1 must not take the streaming cell path"
        );
        for threads in [2usize, 4, 8] {
            let before = super::cell_streaming_passes();
            let parallel =
                diff_rows_with(left, right, left_schema, right_schema, key, threads).unwrap();
            assert!(
                super::cell_streaming_passes() > before,
                "threads={threads} must take the streaming cell path"
            );
            assert_eq!(
                parallel, baseline,
                "threads={threads} streaming cell pass must match the sequential diff"
            );
        }
        use_real_size_gate();
    }

    /// Builds a rich multi-type table split into `chunks` batches. `s` is a
    /// wide-ish string with scattered nulls (exercises `became_null`/
    /// `became_non_null`), `f` a float (width differs across sides),
    /// `t` a timestamp (zone-awareness differs across sides), and `d` a duration.
    #[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
    fn rich_reader(
        chunks: usize,
        rows: usize,
        f32_side: bool,
        ts_aware: bool,
        value_shift: i64,
    ) -> (SchemaRef, MemoryInput) {
        let f_type = if f32_side {
            DataType::Float32
        } else {
            DataType::Float64
        };
        let ts_type = if ts_aware {
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
        } else {
            DataType::Timestamp(TimeUnit::Millisecond, None)
        };
        let sch = schema(vec![
            id_field(),
            Field::new("s", DataType::Utf8, true),
            Field::new("f", f_type, true),
            Field::new("t", ts_type, true),
            Field::new("d", DataType::Duration(TimeUnit::Second), true),
        ]);
        let chunk_size = rows.div_ceil(chunks).max(1);
        let mut batches = Vec::new();
        let mut row = 0usize;
        while row < rows {
            let end = (row + chunk_size).min(rows);
            let ids: Int64Array = (row..end).map(|i| Some(i as i64)).collect();
            let s: ArrayRef = Arc::new(StringArray::from(
                (row..end)
                    .map(|i| {
                        if i % 7 == 0 {
                            None
                        } else {
                            Some(format!("value-{}-{}", i, "x".repeat((i % 5) * 8)))
                        }
                    })
                    .collect::<Vec<_>>(),
            ));
            let f: ArrayRef = if f32_side {
                #[allow(clippy::cast_precision_loss)]
                Arc::new(Float32Array::from(
                    (row..end)
                        .map(|i| (i as f32) * 0.1 + value_shift as f32)
                        .collect::<Vec<_>>(),
                ))
            } else {
                #[allow(clippy::cast_precision_loss)]
                Arc::new(Float64Array::from(
                    (row..end)
                        .map(|i| (i as f64) * 0.1 + value_shift as f64)
                        .collect::<Vec<_>>(),
                ))
            };
            let t_values: Vec<i64> = (row..end)
                .map(|i| (i as i64 + value_shift) * 1000)
                .collect();
            let t: ArrayRef = if ts_aware {
                Arc::new(TimestampMicrosecondArray::from(t_values).with_timezone("UTC"))
            } else {
                Arc::new(TimestampMillisecondArray::from(t_values))
            };
            let d: ArrayRef = Arc::new(DurationSecondArray::from(
                (row..end)
                    .map(|i| i as i64 + value_shift)
                    .collect::<Vec<_>>(),
            ));
            batches
                .push(RecordBatch::try_new(sch.clone(), vec![Arc::new(ids), s, f, t, d]).unwrap());
            row = end;
        }
        (sch.clone(), multi_reader(&sch, batches))
    }

    #[test]
    fn streaming_matches_sequential_over_mixed_types() {
        // Same value shape on both sides but every value column shifted, plus a
        // float-width change and a timestamp zone-awareness change across sides:
        // exercises value_changed, type_changed, became_null/became_non_null,
        // and every renderer (string, float, timestamp, duration) on the
        // streaming path, over several batches.
        let (left_sch, left) = rich_reader(4, 200, true, true, 0);
        let (right_sch, right) = rich_reader(3, 200, false, false, 1);
        assert_streaming_matches_rich(&left, &right, &left_sch, &right_sch, &key());
    }

    #[test]
    fn streaming_matches_sequential_with_added_removed_and_null_keys() {
        // Left ids 0..150 (id 30 null), right ids 50..200 (id 60 null): overlap
        // changes, disjoint ends add/remove, and null keys are excluded — all
        // reassembled in output order by the streaming path.
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let build = |ids: std::ops::Range<i64>, null_at: i64, shift: i64| {
            let rows: Vec<(Option<i64>, i64)> = ids
                .map(|i| (if i == null_at { None } else { Some(i) }, i + shift))
                .collect();
            chunked_reader(&sch, &rows, 4)
        };
        let left = build(0..150, 30, 0);
        let right = build(50..200, 60, 1);
        assert_streaming_matches_rich(&left, &right, &sch, &sch, &key());
    }

    #[test]
    fn streaming_matches_sequential_with_a_composite_key() {
        // Two key columns: the output's typed key columns and rendered-key sort
        // are reassembled correctly from the spilled partitions.
        let sch = schema(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
            Field::new("v", DataType::Int64, false),
        ]);
        let build = |shift: i64| {
            let a: Int64Array = (0..120).map(|i| Some(i % 20)).collect();
            let b: ArrayRef = Arc::new(StringArray::from(
                (0..120)
                    .map(|i| Some(format!("k{}", i / 20)))
                    .collect::<Vec<_>>(),
            ));
            let v: Int64Array = (0..120).map(|i| Some(i + shift)).collect();
            let batch =
                RecordBatch::try_new(sch.clone(), vec![Arc::new(a), b, Arc::new(v)]).unwrap();
            // Split into two batches so partitions span batches.
            let mid = batch.num_rows() / 2;
            multi_reader(
                &sch,
                vec![
                    batch.slice(0, mid),
                    batch.slice(mid, batch.num_rows() - mid),
                ],
            )
        };
        let key = vec!["a".to_string(), "b".to_string()];
        assert_streaming_matches_rich(&build(0), &build(1), &sch, &sch, &key);
    }

    #[test]
    fn streaming_matches_sequential_with_asymmetric_nulls() {
        // One column is null on the left only for some changed rows and on the
        // right only for others, so the streaming emit produces became_null,
        // became_non_null, and both-null (skipped) cells; all must match the
        // sequential path. Stacked past the size gate to force the parallel path.
        let sch = schema(vec![
            id_field(),
            Field::new("s", DataType::Utf8, true),
            Field::new("v", DataType::Int64, false),
        ]);
        let build = |side: i64| {
            let rows = 60_000;
            let id: Int64Array = (0..rows).map(Some).collect();
            let s: ArrayRef = Arc::new(StringArray::from(
                (0..rows)
                    .map(|i| match i % 4 {
                        0 => None,              // null on both sides
                        1 if side == 0 => None, // left-only null
                        2 if side == 1 => None, // right-only null
                        _ => Some(format!("s{i}")),
                    })
                    .collect::<Vec<_>>(),
            ));
            let v: Int64Array = (0..rows).map(|i| Some(i + side)).collect();
            reader(&sch, vec![Arc::new(id), s, Arc::new(v)])
        };
        assert_streaming_matches_rich(&build(0), &build(1), &sch, &sch, &key());
    }

    #[test]
    fn streaming_matches_sequential_with_asymmetric_column_layout() {
        // The right side carries an extra non-common column before the common
        // ones, so a common column's index differs between the two sides. The
        // streaming path must project each side by its own resolved columns.
        // Compared against the sequential path, which resolves per side.
        let left_sch = schema(vec![
            id_field(),
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, true),
        ]);
        let right_sch = schema(vec![
            id_field(),
            Field::new("extra", DataType::Int64, true),
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, true),
        ]);
        let rows = 60_000i64;
        let left = {
            let id: Int64Array = (0..rows).map(Some).collect();
            let a: Int64Array = (0..rows).map(Some).collect();
            let b: ArrayRef = Arc::new(StringArray::from(
                (0..rows).map(|i| Some(format!("b{i}"))).collect::<Vec<_>>(),
            ));
            reader(&left_sch, vec![Arc::new(id), Arc::new(a), b])
        };
        let right = {
            let id: Int64Array = (0..rows).map(Some).collect();
            let extra: Int64Array = (0..rows).map(|i| Some(i * 7)).collect();
            let a: Int64Array = (0..rows).map(|i| Some(i + 1)).collect();
            let b: ArrayRef = Arc::new(StringArray::from(
                (0..rows).map(|i| Some(format!("B{i}"))).collect::<Vec<_>>(),
            ));
            reader(
                &right_sch,
                vec![Arc::new(id), Arc::new(extra), Arc::new(a), b],
            )
        };
        assert_streaming_matches_rich(&left, &right, &left_sch, &right_sch, &key());
    }

    #[test]
    fn streaming_cell_pass_surfaces_a_spill_write_failure() {
        // A spill write failure (a full temp filesystem, forced here) must
        // surface from the parallel cell pass as a typed error naming the spool
        // and the temporary directory, not a panic.
        force_parallel_path();
        super::FAIL_SPILL_WRITE.with(|c| c.set(true));
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let build = |shift: i64| {
            let ids: Int64Array = (0..60_000).map(Some).collect();
            let v: Int64Array = (0..60_000).map(|i| Some(i + shift)).collect();
            reader(&sch, vec![Arc::new(ids), Arc::new(v)])
        };
        let error = diff_rows_with(&build(0), &build(1), &sch, &sch, &key(), 4).unwrap_err();
        super::FAIL_SPILL_WRITE.with(|c| c.set(false));
        use_real_size_gate();
        assert!(
            matches!(&error, TableDiffError::Read { message }
                if message.contains("write to") && message.contains("TMPDIR")),
            "expected a spool write error naming TMPDIR, got {error:?}"
        );
    }

    #[test]
    fn streaming_cell_pass_surfaces_a_render_error() {
        // A negative Time32 is out of the formatter's range; on the streaming
        // path it must surface as a typed Render error from a worker, not
        // "ERROR: …" prose in the output.
        force_parallel_path();
        let sch = schema(vec![
            id_field(),
            Field::new("t", DataType::Time32(TimeUnit::Second), true),
        ]);
        let build = |v: i32| {
            let ids: Int64Array = (0..80).map(Some).collect();
            let t = Time32SecondArray::from((0..80).map(|_| v).collect::<Vec<_>>());
            reader(&sch, vec![Arc::new(ids), Arc::new(t)])
        };
        let error = diff_rows_with(&build(-1), &build(0), &sch, &sch, &key(), 4).unwrap_err();
        use_real_size_gate();
        assert!(
            matches!(&error, TableDiffError::Render { column, .. } if column == "t"),
            "expected a Render error naming column t, got {error:?}"
        );
    }

    #[test]
    fn streaming_cell_pass_yields_the_expected_cells() {
        // Every row changed on a two-batch input.
        force_parallel_path();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let left = chunked_reader(&sch, &[(Some(2), 20), (Some(10), 100), (Some(1), 10)], 2);
        let right = chunked_reader(&sch, &[(Some(2), 21), (Some(10), 101), (Some(1), 11)], 2);
        let diff = diff_rows_with(&left, &right, &sch, &sch, &key(), 4).unwrap();
        use_real_size_gate();
        // Ordered by rendered key: "1" < "10" < "2".
        assert_eq!(
            cells(&diff.cells_changed),
            vec![
                (
                    "1".into(),
                    "v".into(),
                    Some("10".into()),
                    Some("11".into()),
                    "value_changed".into()
                ),
                (
                    "10".into(),
                    "v".into(),
                    Some("100".into()),
                    Some("101".into()),
                    "value_changed".into()
                ),
                (
                    "2".into(),
                    "v".into(),
                    Some("20".into()),
                    Some("21".into()),
                    "value_changed".into()
                ),
            ]
        );
    }

    #[test]
    fn streaming_mid_stream_flush_matches_sequential_with_a_dictionary_column() {
        // Lower the flush threshold so a partition coalesces and writes more than
        // one spill batch mid-stream, and include a dictionary column so the
        // multi-batch read-back and decode are exercised. Output must still match
        // the sequential path.
        super::SPILL_FLUSH_ROWS_OVERRIDE.with(|c| c.set(Some(100)));
        let sch = schema(vec![
            id_field(),
            Field::new(
                "d",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                false,
            ),
            Field::new("n", DataType::Int64, false),
        ]);
        let build = |shift: i64| {
            let rows = 1_000i64;
            let mut batches = Vec::new();
            let mut row = 0;
            while row < rows {
                let end = (row + 250).min(rows);
                let id: Int64Array = (row..end).map(Some).collect();
                let strings: StringArray = (row..end)
                    .map(|i| Some(format!("v{}", (i + shift) % 7)))
                    .collect();
                let d = arrow_cast::cast(
                    &(Arc::new(strings) as ArrayRef),
                    &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                )
                .unwrap();
                let n: Int64Array = (row..end).map(|i| Some(i + shift)).collect();
                batches.push(
                    RecordBatch::try_new(sch.clone(), vec![Arc::new(id), d, Arc::new(n)]).unwrap(),
                );
                row = end;
            }
            multi_reader(&sch, batches)
        };
        assert_streaming_matches_rich(&build(0), &build(1), &sch, &sch, &key());
        super::SPILL_FLUSH_ROWS_OVERRIDE.with(|c| c.set(None));
    }

    #[test]
    fn streaming_matches_sequential_with_a_binary_view_column() {
        // A BinaryView value column with long out-of-line values: the spill casts
        // it to Binary (not Utf8), so the streaming path must match the
        // sequential path, which decodes the view directly.
        let sch = schema(vec![
            id_field(),
            Field::new("b", DataType::BinaryView, false),
        ]);
        let build = |shift: i64| {
            let rows = 60_000i64;
            let id: Int64Array = (0..rows).map(Some).collect();
            let owned: Vec<Vec<u8>> = (0..rows)
                .map(|i| format!("binary-view-{}-{}", i + shift, "z".repeat(40)).into_bytes())
                .collect();
            let b =
                BinaryViewArray::from(owned.iter().map(|v| Some(v.as_slice())).collect::<Vec<_>>());
            reader(&sch, vec![Arc::new(id), Arc::new(b)])
        };
        assert_streaming_matches_rich(&build(0), &build(1), &sch, &sch, &key());
    }

    #[test]
    fn streaming_matches_sequential_with_a_null_first_composite_key_component() {
        // A composite key (a, b) where `a` is null on every changed row: the
        // output sort compares the rendered key columns and must take the
        // both-null branch on `a` and order by `b`. Compared to the sequential
        // path. `a` null makes each key a null key, still classified and diffed.
        let sch = schema(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
            Field::new("v", DataType::Int64, false),
        ]);
        let build = |shift: i64| {
            let rows = 60_000i64;
            let a: Int64Array = (0..rows).map(|_| None).collect();
            let b: Int64Array = (0..rows).map(Some).collect();
            let v: Int64Array = (0..rows).map(|i| Some(i + shift)).collect();
            reader(&sch, vec![Arc::new(a), Arc::new(b), Arc::new(v)])
        };
        let key = vec!["a".to_string(), "b".to_string()];
        assert_streaming_matches_rich(&build(0), &build(1), &sch, &sch, &key);
    }

    /// Sums the spill file bytes for a one-value-column right side across a
    /// partition count, for the byte-view / dictionary spill-scaling tests.
    #[allow(clippy::cast_possible_wrap)]
    fn spill_bytes_for(value: ArrayRef, partitions: usize) -> u64 {
        let sch = schema(vec![
            id_field(),
            Field::new("v", value.data_type().clone(), false),
        ]);
        let rows = value.len() as i64;
        let id: Int64Array = (0..rows).map(Some).collect();
        let batch = RecordBatch::try_new(sch.clone(), vec![Arc::new(id), value]).unwrap();
        let hasher = super::RowHasher::new().unwrap();
        let key = vec!["id".to_string()];
        let common = vec!["v".to_string()];
        let columns = super::side_columns(&sch, &key, &common);
        let value_schema = super::spill_schema(&sch, &columns.value);
        let sink = super::SpillSink::open(partitions, &value_schema).unwrap();
        let key_hashes = super::hash_batch_keys(&batch, &columns.key, &["id"], &hasher).unwrap();
        let all = vec![true; batch.num_rows()];
        let mut routed = super::Routed::group(partitions, &all, |row| key_hashes[row]).unwrap();
        routed
            .take_values(&batch, &columns.value, &value_schema)
            .unwrap();
        sink.write(&routed).unwrap();
        sink.finish()
            .unwrap()
            .files
            .iter()
            .map(|f| f.metadata().unwrap().len())
            .sum()
    }

    #[test]
    fn spill_field_type_targets_large_offsets_for_views_and_dictionaries() {
        use super::spill_field_type;
        // Rationale: `spill_field_type`'s doc.
        assert_eq!(spill_field_type(&DataType::Utf8View), DataType::LargeUtf8);
        assert_eq!(
            spill_field_type(&DataType::BinaryView),
            DataType::LargeBinary
        );
        assert_eq!(
            spill_field_type(&DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::Utf8View)
            )),
            DataType::LargeUtf8
        );
        assert_eq!(
            spill_field_type(&DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::Utf8)
            )),
            DataType::Utf8
        );
        assert_eq!(spill_field_type(&DataType::Utf8), DataType::Utf8);
        assert_eq!(spill_field_type(&DataType::Int64), DataType::Int64);
    }

    #[test]
    fn dictionary_of_utf8_view_spill_bytes_do_not_scale_with_the_partition_count() {
        // A dictionary whose value type is itself a byte view spills flat across
        // 2, 18, and 64 partitions.
        let rows = 40_000i64;
        let strings: StringArray = (0..rows)
            .map(|i| Some(format!("value-{i}-{}", "x".repeat(64))))
            .collect();
        let dict = arrow_cast::cast(
            &(Arc::new(strings) as ArrayRef),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8View)),
        )
        .unwrap();
        let two = spill_bytes_for(dict.clone(), 2);
        let eighteen = spill_bytes_for(dict.clone(), 18);
        let sixty_four = spill_bytes_for(dict, 64);
        assert!(
            eighteen <= two * 2 && sixty_four <= two * 2,
            "dict-of-view spill must not scale with partitions: 2={two} 18={eighteen} 64={sixty_four}"
        );
    }

    #[test]
    fn dictionary_spill_bytes_do_not_scale_with_the_partition_count() {
        // A high-cardinality (all-distinct) dictionary column spills flat across
        // 2, 18, and 64 partitions.
        let rows = 40_000i64;
        let strings: StringArray = (0..rows)
            .map(|i| Some(format!("value-{i}-{}", "x".repeat(64))))
            .collect();
        let dict = arrow_cast::cast(
            &(Arc::new(strings) as ArrayRef),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        )
        .unwrap();
        let two = spill_bytes_for(dict.clone(), 2);
        let eighteen = spill_bytes_for(dict.clone(), 18);
        let sixty_four = spill_bytes_for(dict, 64);
        assert!(
            eighteen <= two * 2 && sixty_four <= two * 2,
            "dictionary spill must not scale with partitions: 2={two} 18={eighteen} 64={sixty_four}"
        );
    }

    #[test]
    fn utf8_view_spill_bytes_do_not_scale_with_the_partition_count() {
        // A byte-view column spills flat across 2, 18, and 64 partitions.
        let rows = 40_000i64;
        let v: ArrayRef = Arc::new(StringViewArray::from(
            (0..rows)
                .map(|i| format!("value-{i}-{}", "x".repeat(64)))
                .collect::<Vec<_>>(),
        ));
        let two = spill_bytes_for(v.clone(), 2);
        let eighteen = spill_bytes_for(v.clone(), 18);
        let sixty_four = spill_bytes_for(v, 64);
        assert!(
            sixty_four <= two * 2 && eighteen <= two * 2,
            "view spill must not scale with partitions: 2={two} 18={eighteen} 64={sixty_four}"
        );
    }

    #[test]
    #[ignore = "allocates ~2.3 GiB of view data; run manually with --ignored"]
    fn view_column_over_i32_offset_limit_streams_without_panic() {
        // A single input batch whose byte-view column carries more than
        // `i32::MAX` bytes.
        force_parallel_path();
        let base = "x".repeat(450 * 1024 * 1024);
        let rows = 5usize; // 5 x 450 MiB > i32::MAX total view bytes
        let view: ArrayRef = Arc::new(StringViewArray::from(
            (0..rows).map(|_| base.as_str()).collect::<Vec<_>>(),
        ));
        let row_ids: Vec<i64> = (0..rows).map(|i| i64::try_from(i).unwrap()).collect();
        let ids: Int64Array = row_ids.iter().copied().map(Some).collect();
        let left_n: Int64Array = row_ids.iter().copied().map(Some).collect();
        let right_n: Int64Array = row_ids.iter().map(|&i| Some(i + 1)).collect();
        let sch = schema(vec![
            id_field(),
            Field::new("v", DataType::Utf8View, false),
            Field::new("n", DataType::Int64, true),
        ]);
        let left = reader(
            &sch,
            vec![Arc::new(ids.clone()), view.clone(), Arc::new(left_n)],
        );
        let right = reader(&sch, vec![Arc::new(ids), view, Arc::new(right_n)]);
        let diff = diff_rows_with(&left, &right, &sch, &sch, &key(), 4).unwrap();
        // Only `n` changes on every row; the wide `v` column is spilled intact.
        assert_eq!(diff.cells_changed.num_rows(), rows);
    }

    #[test]
    fn partition_of_is_the_key_hash_modulo_partitions() {
        assert_eq!(super::partition_of(0, 4), 0);
        assert_eq!(super::partition_of(1, 4), 1);
        assert_eq!(super::partition_of(4, 4), 0);
        assert_eq!(super::partition_of(5, 4), 1);
        assert_eq!(super::partition_of(7, 4), 3);
        for hash in 0u128..40 {
            assert!(super::partition_of(hash, 4) < 4);
        }
    }

    #[test]
    fn parallel_matches_with_more_threads_than_batches() {
        force_parallel_path();
        let left: Vec<(Option<i64>, i64)> = (0..6).map(|i| (Some(i), i)).collect();
        let right: Vec<(Option<i64>, i64)> = (3..9).map(|i| (Some(i), i)).collect();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let left_in = chunked_reader(&sch, &left, 2);
        let right_in = chunked_reader(&sch, &right, 2);
        let baseline = diff_rows_with(&left_in, &right_in, &sch, &sch, &key(), 1).unwrap();
        let before = super::parallel_hash_passes();
        let parallel = diff_rows_with(&left_in, &right_in, &sch, &sch, &key(), 16).unwrap();
        assert!(
            super::parallel_hash_passes() > before,
            "more threads than batches must still run the parallel path"
        );
        assert_eq!(parallel, baseline);
    }

    #[test]
    fn parallel_hash_pass_surfaces_a_read_error() {
        force_parallel_path();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let bad = FailingInput {
            schema: sch.clone(),
        };
        let good = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int64Array::from(vec![1])),
            ],
        );
        let error = diff_rows_with(&bad, &good, &sch, &sch, &key(), 4).unwrap_err();
        assert!(matches!(error, TableDiffError::Read { .. }));
    }

    #[test]
    fn parallel_materialize_pass_surfaces_a_read_error() {
        // Both hash-pass opens succeed; the read error is forced on the
        // materialize pass, exercising the parallel key-hash driver's error
        // path rather than the hash pass's.
        force_parallel_path();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let good_batch = RecordBatch::try_new(
            sch.clone(),
            vec![
                Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
                Arc::new(Int64Array::from(vec![1, 2])),
            ],
        )
        .unwrap();
        let left = FailOnNthOpen {
            schema: sch.clone(),
            batch: good_batch.clone(),
            good_opens: 1,
            opens: std::sync::atomic::AtomicUsize::new(0),
        };
        // The right side differs so the removed/added materialize pass has rows
        // to select before it re-opens the failing left.
        let right = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(3), Some(4)])),
                Arc::new(Int64Array::from(vec![3, 4])),
            ],
        );
        let error = diff_rows_with(&left, &right, &sch, &sch, &key(), 4).unwrap_err();
        assert!(matches!(error, TableDiffError::Read { .. }));
    }

    #[test]
    fn small_table_takes_the_sequential_path() {
        use_real_size_gate();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let left_rows: Vec<(Option<i64>, i64)> = (0..10).map(|i| (Some(i), i)).collect();
        let right_rows: Vec<(Option<i64>, i64)> = (5..15).map(|i| (Some(i), i)).collect();
        let left = chunked_reader(&sch, &left_rows, 3);
        let right = chunked_reader(&sch, &right_rows, 3);
        let before = super::parallel_hash_passes();
        diff_rows_with(&left, &right, &sch, &sch, &key(), 8).unwrap();
        assert_eq!(
            super::parallel_hash_passes(),
            before,
            "a small diff must run the sequential path with no workers"
        );
    }

    #[test]
    fn large_table_takes_the_parallel_path_and_matches() {
        use_real_size_gate();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let n = i64::try_from(super::MIN_PARALLEL_ROWS).unwrap() + 2_000;
        let left_rows: Vec<(Option<i64>, i64)> = (0..n).map(|i| (Some(i), i)).collect();
        let right_rows: Vec<(Option<i64>, i64)> = (0..n).map(|i| (Some(i), i + 1)).collect();
        let left = chunked_reader(&sch, &left_rows, 16);
        let right = chunked_reader(&sch, &right_rows, 16);
        let baseline = diff_rows_with(&left, &right, &sch, &sch, &key(), 1).unwrap();
        let before = super::parallel_hash_passes();
        let parallel = diff_rows_with(&left, &right, &sch, &sch, &key(), 4).unwrap();
        assert!(
            super::parallel_hash_passes() > before,
            "a large diff must run the parallel hash pass"
        );
        assert_eq!(parallel, baseline);
    }

    #[test]
    fn one_large_side_takes_the_parallel_path() {
        // A large left with a tiny right is still a large diff and must run the
        // parallel path: the size gate keys on either side exceeding the
        // threshold, not both.
        use_real_size_gate();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let n = i64::try_from(super::MIN_PARALLEL_ROWS).unwrap() + 2_000;
        let left_rows: Vec<(Option<i64>, i64)> = (0..n).map(|i| (Some(i), i)).collect();
        let right_rows: Vec<(Option<i64>, i64)> = (0..5).map(|i| (Some(i), i + 1)).collect();
        let left = chunked_reader(&sch, &left_rows, 16);
        let right = chunked_reader(&sch, &right_rows, 1);
        let baseline = diff_rows_with(&left, &right, &sch, &sch, &key(), 1).unwrap();
        let before = super::parallel_hash_passes();
        let parallel = diff_rows_with(&left, &right, &sch, &sch, &key(), 4).unwrap();
        assert!(
            super::parallel_hash_passes() > before,
            "a diff with one large side must run the parallel path"
        );
        assert_eq!(parallel, baseline);
    }

    #[test]
    fn one_large_right_side_takes_the_parallel_path() {
        // The mirror of `one_large_side_takes_the_parallel_path`: a tiny left with
        // a large right also runs the parallel path.
        use_real_size_gate();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let n = i64::try_from(super::MIN_PARALLEL_ROWS).unwrap() + 2_000;
        let left_rows: Vec<(Option<i64>, i64)> = (0..5).map(|i| (Some(i), i)).collect();
        let right_rows: Vec<(Option<i64>, i64)> = (0..n).map(|i| (Some(i), i + 1)).collect();
        let left = chunked_reader(&sch, &left_rows, 1);
        let right = chunked_reader(&sch, &right_rows, 16);
        let baseline = diff_rows_with(&left, &right, &sch, &sch, &key(), 1).unwrap();
        let before = super::parallel_hash_passes();
        let parallel = diff_rows_with(&left, &right, &sch, &sch, &key(), 4).unwrap();
        assert!(
            super::parallel_hash_passes() > before,
            "a diff with one large side must run the parallel path"
        );
        assert_eq!(parallel, baseline);
    }

    #[test]
    fn partition_count_is_the_worker_count_capped() {
        assert_eq!(super::partition_count(1), 1);
        assert_eq!(super::partition_count(4), 4);
        assert_eq!(
            super::partition_count(super::MAX_PARTITIONS),
            super::MAX_PARTITIONS
        );
        assert_eq!(
            super::partition_count(super::MAX_PARTITIONS + 100),
            super::MAX_PARTITIONS
        );
    }

    #[test]
    fn ordered_driver_error_on_first_batch_drains_and_returns_bounded() {
        // Far more batches than the channel bound, with the consumer erroring on
        // batch 0: the stop/drain release path must let every worker and the
        // reader finish so the call returns (rather than deadlocking).
        force_parallel_path();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let rows: Vec<(Option<i64>, i64)> = (0..1_000).map(|i| (Some(i), i)).collect();
        let input = chunked_reader(&sch, &rows, 500);
        let hasher = super::RowHasher::new().unwrap();
        let result = super::for_each_batch_key_hashed_parallel(
            &input,
            &[0],
            &["id"],
            &hasher,
            4,
            |_: &RecordBatch, _: &[u128]| Ok(()),
            |_batch: &RecordBatch, _hashes: &[u128], (): ()| Err(TableDiffError::EmptyKey),
        );
        assert!(matches!(result, Err(TableDiffError::EmptyKey)));
    }

    #[test]
    fn hash_side_parallel_surfaces_a_worker_failure() {
        // Every worker hits an out-of-range value column and panics; the feed
        // loop's send-failure break fires once the workers are gone, and
        // join_results returns the failure as a typed error rather than aborting.
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let rows: Vec<(Option<i64>, i64)> = (0..200).map(|i| (Some(i), i)).collect();
        let input = chunked_reader(&sch, &rows, 100);
        let hasher = super::RowHasher::new().unwrap();
        let columns = super::SideColumns {
            key: vec![0],
            value: vec![99], // out of range -> prepared_columns panics in every worker
        };
        let config = super::HashConfig {
            key_names: &["id"],
            value_names: &["v"],
            hasher: &hasher,
            threads: 4,
        };
        let result = super::hash_side_parallel(
            Vec::new(),
            input.open().unwrap(),
            &columns,
            &config,
            4,
            &|_, _, _| Ok(()),
            true,
        );
        assert!(matches!(result, Err(TableDiffError::WorkerPanicked { .. })));
    }

    #[test]
    fn hash_side_parallel_worker_panic_takes_precedence_over_a_read_error() {
        // A prefix batch makes a worker panic (out-of-range value column) and the
        // next read yields an error.
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let good = RecordBatch::try_new(
            sch.clone(),
            vec![
                Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
                Arc::new(Int64Array::from(vec![1, 2])),
            ],
        )
        .unwrap();
        let erroring: Box<dyn RecordBatchReader + Send> =
            Box::new(arrow_array::RecordBatchIterator::new(
                std::iter::once(Err(ArrowError::ComputeError("boom".to_string()))),
                sch.clone(),
            ));
        let hasher = super::RowHasher::new().unwrap();
        let columns = super::SideColumns {
            key: vec![0],
            value: vec![99],
        };
        let config = super::HashConfig {
            key_names: &["id"],
            value_names: &["v"],
            hasher: &hasher,
            threads: 4,
        };
        let result = super::hash_side_parallel(
            vec![good],
            erroring,
            &columns,
            &config,
            4,
            &|_, _, _| Ok(()),
            true,
        );
        assert!(matches!(result, Err(TableDiffError::WorkerPanicked { .. })));
    }

    #[test]
    fn diff_rows_accepts_the_thread_ceiling() {
        // Exactly MAX_THREADS is accepted end-to-end; a small table still runs
        // single-threaded.
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let input = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Int64Array::from(vec![1])),
            ],
        );
        let diff = diff_rows_with(&input, &input, &sch, &sch, &key(), crate::MAX_THREADS).unwrap();
        assert_eq!(diff.counts.rows_added, 0);
    }

    #[test]
    fn peek_gates_at_exactly_the_row_threshold() {
        // With the threshold overridden to 100, a 100-row side is large (runs the
        // parallel pass) and a 99-row side is small (does not).
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|cell| cell.set(Some(100)));
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);

        let at: Vec<(Option<i64>, i64)> = (0..100).map(|i| (Some(i), i)).collect();
        let left = chunked_reader(&sch, &at, 1);
        let right = chunked_reader(&sch, &at, 1);
        let before = super::parallel_hash_passes();
        diff_rows_with(&left, &right, &sch, &sch, &key(), 4).unwrap();
        assert!(
            super::parallel_hash_passes() > before,
            "exactly the threshold must run the parallel pass"
        );

        let below: Vec<(Option<i64>, i64)> = (0..99).map(|i| (Some(i), i)).collect();
        let left = chunked_reader(&sch, &below, 1);
        let right = chunked_reader(&sch, &below, 1);
        let before = super::parallel_hash_passes();
        diff_rows_with(&left, &right, &sch, &sch, &key(), 4).unwrap();
        assert_eq!(
            super::parallel_hash_passes(),
            before,
            "one row below the threshold must stay single-threaded"
        );

        use_real_size_gate();
    }

    #[test]
    fn peek_byte_bound_makes_a_wide_small_row_count_large() {
        // A side under MIN_PARALLEL_ROWS whose cells total over MAX_PEEK_BYTES is
        // large, so the parallel pass runs: 17,000 rows of a 4 KB string.
        use_real_size_gate();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Utf8, false)]);
        let wide = "x".repeat(4096);
        let n = 17_000;
        let ids: Int64Array = (0..n).map(Some).collect();
        let vals: StringArray = (0..n).map(|_| Some(wide.as_str())).collect();
        let batch = RecordBatch::try_new(sch.clone(), vec![Arc::new(ids), Arc::new(vals)]).unwrap();
        let input = multi_reader(&sch, vec![batch]);
        let before = super::parallel_hash_passes();
        diff_rows_with(&input, &input, &sch, &sch, &key(), 4).unwrap();
        assert!(
            super::parallel_hash_passes() > before,
            "a wide side over the byte bound must run the parallel pass"
        );
    }

    #[test]
    fn peek_byte_bound_leaves_a_few_megabytes_small() {
        use_real_size_gate();
        let sch = schema(vec![id_field(), Field::new("v", DataType::Utf8, false)]);
        let wide = "x".repeat(4096);
        let n = 1_000;
        let ids: Int64Array = (0..n).map(Some).collect();
        let vals: StringArray = (0..n).map(|_| Some(wide.as_str())).collect();
        let batch = RecordBatch::try_new(sch.clone(), vec![Arc::new(ids), Arc::new(vals)]).unwrap();
        let input = multi_reader(&sch, vec![batch]);
        let before = super::parallel_hash_passes();
        diff_rows_with(&input, &input, &sch, &sch, &key(), 4).unwrap();
        assert_eq!(super::parallel_hash_passes(), before);
    }

    #[test]
    fn worker_panic_error_extracts_a_str_message() {
        let panic: Box<dyn std::any::Any + Send> = Box::new("kaboom");
        assert_eq!(
            super::worker_panic_error(&*panic),
            TableDiffError::WorkerPanicked {
                message: "kaboom".to_string()
            }
        );
    }

    #[test]
    fn worker_panic_error_extracts_a_string_message() {
        let panic: Box<dyn std::any::Any + Send> = Box::new("owned boom".to_string());
        assert_eq!(
            super::worker_panic_error(&*panic),
            TableDiffError::WorkerPanicked {
                message: "owned boom".to_string()
            }
        );
    }

    #[test]
    fn worker_panic_error_falls_back_for_a_non_string_payload() {
        let panic: Box<dyn std::any::Any + Send> = Box::new(42u32);
        assert_eq!(
            super::worker_panic_error(&*panic),
            TableDiffError::WorkerPanicked {
                message: "worker thread panicked".to_string()
            }
        );
    }

    #[test]
    fn join_results_reports_a_worker_panic() {
        let result = std::thread::scope(|scope| {
            let handles =
                vec![scope.spawn(|| -> Result<(), TableDiffError> { panic!("worker boom") })];
            super::join_results(handles)
        });
        assert!(matches!(result, Err(TableDiffError::WorkerPanicked { .. })));
    }

    #[test]
    fn join_results_reports_a_returned_error() {
        let result = std::thread::scope(|scope| {
            let handles = vec![
                scope.spawn(|| -> Result<(), TableDiffError> { Err(TableDiffError::EmptyKey) }),
            ];
            super::join_results(handles)
        });
        assert!(matches!(result, Err(TableDiffError::EmptyKey)));
    }

    #[test]
    fn fold_panic_keeps_the_first_error() {
        let mut outcome: Result<(), TableDiffError> = Ok(());
        let first: Box<dyn std::any::Any + Send> = Box::new("first");
        super::fold_panic(&mut outcome, &*first);
        assert!(
            matches!(&outcome, Err(TableDiffError::WorkerPanicked { message }) if message == "first")
        );
        // A later panic must not overwrite an error already recorded.
        let second: Box<dyn std::any::Any + Send> = Box::new("second");
        super::fold_panic(&mut outcome, &*second);
        assert!(
            matches!(&outcome, Err(TableDiffError::WorkerPanicked { message }) if message == "first")
        );
    }

    #[test]
    fn ordered_driver_surfaces_a_worker_panic() {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let input = reader(
            &sch,
            vec![
                Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
                Arc::new(Int64Array::from(vec![1, 2])),
            ],
        );
        let hasher = super::RowHasher::new().unwrap();
        // An out-of-range key-column index makes a hashing worker's
        // `batch.column(idx)` panic; the driver must catch it as a typed error.
        let result = super::for_each_batch_key_hashed_parallel(
            &input,
            &[99],
            &["id"],
            &hasher,
            4,
            |_: &RecordBatch, _: &[u128]| Ok(()),
            |_batch: &RecordBatch, _hashes: &[u128], (): ()| Ok(()),
        );
        assert!(matches!(result, Err(TableDiffError::WorkerPanicked { .. })));
    }

    #[test]
    fn ordered_driver_surfaces_a_visit_error() {
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let rows: Vec<(Option<i64>, i64)> = (0..40).map(|i| (Some(i), i)).collect();
        let input = chunked_reader(&sch, &rows, 8);
        let hasher = super::RowHasher::new().unwrap();
        let result = super::for_each_batch_key_hashed_parallel(
            &input,
            &[0],
            &["id"],
            &hasher,
            4,
            |_: &RecordBatch, _: &[u128]| Ok(()),
            |_batch: &RecordBatch, _hashes: &[u128], (): ()| Err(TableDiffError::EmptyKey),
        );
        assert!(matches!(result, Err(TableDiffError::EmptyKey)));
    }

    #[test]
    fn ordered_driver_consumer_panic_unwinds_without_hanging() {
        // A panic in `visit` (the consumer) must unwind rather than deadlock the
        // scope join. Many batches so the channels fill.
        let sch = schema(vec![id_field(), Field::new("v", DataType::Int64, false)]);
        let rows: Vec<(Option<i64>, i64)> = (0..400).map(|i| (Some(i), i)).collect();
        let input = chunked_reader(&sch, &rows, 32);
        let hasher = super::RowHasher::new().unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::for_each_batch_key_hashed_parallel(
                &input,
                &[0],
                &["id"],
                &hasher,
                4,
                |_: &RecordBatch, _: &[u128]| Ok(()),
                |_batch: &RecordBatch, _hashes: &[u128], (): ()| panic!("consumer boom"),
            )
        }));
        assert!(result.is_err(), "consumer panic must unwind, not hang");
    }
}

#[cfg(test)]
mod type_coverage_tests {
    use super::{MemoryInput, RowDiff, TableInput};
    use crate::error::TableDiffError;
    use arrow_array::builder::FixedSizeBinaryBuilder;
    use arrow_array::types::Int32Type;
    use arrow_array::{
        ArrayRef, BinaryArray, BooleanArray, Decimal128Array, DictionaryArray, Float16Array,
        Float32Array, Int8Array, Int16Array, Int64Array, LargeBinaryArray, LargeStringArray,
        RecordBatch, StringArray, StringViewArray, TimestampNanosecondArray, TimestampSecondArray,
        UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
    use half::f16;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    /// Runs the row diff single-threaded.
    fn diff_rows<L: TableInput, R: TableInput>(
        left: &L,
        right: &R,
        left_schema: &Schema,
        right_schema: &Schema,
        key: &[String],
    ) -> Result<RowDiff, TableDiffError> {
        super::diff_rows(
            left,
            right,
            left_schema,
            right_schema,
            key,
            NonZeroUsize::MIN,
        )
    }

    /// A one-column-of-each-scalar-type table (two identical rows), diffed
    /// against itself: exercises every arm of `hash_cell` and reports no change.
    #[test]
    fn every_scalar_type_hashes_and_matches_itself() {
        let mut fsb = FixedSizeBinaryBuilder::new(2);
        fsb.append_value(b"ab").unwrap();
        fsb.append_value(b"cd").unwrap();
        let fixed = fsb.finish();

        let dict: DictionaryArray<Int32Type> =
            StringArray::from(vec!["p", "q"]).into_iter().collect();

        let fields = vec![
            Field::new("id", DataType::Int64, false),
            Field::new("b", DataType::Boolean, false),
            Field::new("i8", DataType::Int8, false),
            Field::new("i16", DataType::Int16, false),
            Field::new("u8", DataType::UInt8, false),
            Field::new("u16", DataType::UInt16, false),
            Field::new("u32", DataType::UInt32, false),
            Field::new("u64", DataType::UInt64, false),
            Field::new("f16", DataType::Float16, false),
            Field::new("f32", DataType::Float32, false),
            Field::new("zero_dec", DataType::Decimal128(10, 2), false),
            Field::new("lutf8", DataType::LargeUtf8, false),
            Field::new("sview", DataType::Utf8View, false),
            Field::new("bin", DataType::Binary, false),
            Field::new("lbin", DataType::LargeBinary, false),
            Field::new("fixed", DataType::FixedSizeBinary(2), false),
            Field::new("ts_s", DataType::Timestamp(TimeUnit::Second, None), false),
            Field::new(
                "ts_ns",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                false,
            ),
            Field::new(
                "s",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                false,
            ),
        ];
        let schema: SchemaRef = Arc::new(Schema::new(fields));

        let columns = || -> Vec<ArrayRef> {
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(BooleanArray::from(vec![true, false])),
                Arc::new(Int8Array::from(vec![1, 2])),
                Arc::new(Int16Array::from(vec![1, 2])),
                Arc::new(UInt8Array::from(vec![1, 2])),
                Arc::new(UInt16Array::from(vec![1, 2])),
                Arc::new(UInt32Array::from(vec![1, 2])),
                Arc::new(UInt64Array::from(vec![1, 2])),
                Arc::new(Float16Array::from(vec![
                    f16::from_f32(1.5),
                    f16::from_f32(2.5),
                ])),
                Arc::new(Float32Array::from(vec![1.5, 2.5])),
                // Value 0 exercises the decimal zero-scale branch.
                Arc::new(
                    Decimal128Array::from(vec![0, 0])
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
                Arc::new(LargeStringArray::from(vec!["a", "b"])),
                Arc::new(StringViewArray::from(vec!["a", "b"])),
                Arc::new(BinaryArray::from(vec![&b"a"[..], &b"b"[..]])),
                Arc::new(LargeBinaryArray::from(vec![&b"a"[..], &b"b"[..]])),
                Arc::new(fixed.clone()),
                Arc::new(TimestampSecondArray::from(vec![10, 20])),
                Arc::new(TimestampNanosecondArray::from(vec![10, 20])),
                Arc::new(dict.clone()),
            ]
        };

        let left = MemoryInput::new(
            schema.clone(),
            vec![RecordBatch::try_new(schema.clone(), columns()).unwrap()],
        );
        let right = MemoryInput::new(
            schema.clone(),
            vec![RecordBatch::try_new(schema.clone(), columns()).unwrap()],
        );

        let diff = diff_rows(&left, &right, &schema, &schema, &["id".to_string()]).unwrap();
        assert_eq!(diff.counts.rows_changed, 0);
        assert_eq!(diff.counts.rows_added, 0);
        assert_eq!(diff.counts.rows_removed, 0);
    }

    /// A dictionary-encoded key column is decoded before hashing and in the
    /// duplicate-key report's schema.
    #[test]
    fn dictionary_key_column_is_decoded() {
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new(
                "k",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                false,
            ),
            Field::new("v", DataType::Int64, false),
        ]));
        // Left key "a" twice -> a duplicate whose report decodes the key type.
        let left_key: DictionaryArray<Int32Type> =
            StringArray::from(vec!["a", "a"]).into_iter().collect();
        let right_key: DictionaryArray<Int32Type> =
            StringArray::from(vec!["b"]).into_iter().collect();
        let left = MemoryInput::new(
            schema.clone(),
            vec![
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(left_key), Arc::new(Int64Array::from(vec![1, 2]))],
                )
                .unwrap(),
            ],
        );
        let right = MemoryInput::new(
            schema.clone(),
            vec![
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(right_key), Arc::new(Int64Array::from(vec![3]))],
                )
                .unwrap(),
            ],
        );

        let diff = diff_rows(&left, &right, &schema, &schema, &["k".to_string()]).unwrap();
        assert_eq!(diff.counts.duplicate_keys, 1);
        assert_eq!(
            diff.duplicate_keys.schema().field(0).data_type(),
            &DataType::Utf8
        );
        let dup_key = diff
            .duplicate_keys
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(dup_key.value(0), "a");
    }

    /// The empty-value-column path: `hash_row` over zero non-key columns still
    /// distinguishes rows by key only.
    #[test]
    fn zero_common_value_columns() {
        let schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let input = |ids: Vec<i64>| {
            MemoryInput::new(
                schema.clone(),
                vec![
                    RecordBatch::try_new(
                        schema.clone(),
                        vec![Arc::new(Int64Array::from(ids)) as ArrayRef],
                    )
                    .unwrap(),
                ],
            )
        };
        let left = input(vec![1, 2]);
        let right = input(vec![2, 3]);
        let diff = diff_rows(&left, &right, &schema, &schema, &["id".to_string()]).unwrap();
        assert_eq!(diff.counts.rows_added, 1);
        assert_eq!(diff.counts.rows_removed, 1);
    }
}

#[cfg(test)]
mod fused_tests {
    use super::{KeyIndex, MemoryInput, Routed, RowDiff, TableInput, Tally, bucket_of, unshared};
    use crate::error::TableDiffError;
    use arrow_array::builder::{ListBuilder, StringViewBuilder};
    use arrow_array::types::Int32Type;
    use arrow_array::{
        Array, ArrayRef, BooleanArray, DictionaryArray, Int64Array, RecordBatch, RecordBatchReader,
        StringArray, StringViewArray,
    };
    use arrow_ipc::reader::StreamReader;
    use arrow_ipc::writer::StreamWriter;
    use arrow_schema::{DataType, Field, Schema, SchemaRef};
    use std::io::Cursor;
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn ipc_bytes(batches: &[RecordBatch], schema: &SchemaRef) -> Vec<u8> {
        let mut writer = StreamWriter::try_new(Vec::new(), schema).unwrap();
        for batch in batches {
            writer.write(batch).unwrap();
        }
        writer.into_inner().unwrap()
    }

    /// A side re-read from Arrow IPC bytes on every open, as the Python
    /// bindings' spool is, counting its opens.
    struct IpcInput {
        schema: SchemaRef,
        bytes: Vec<u8>,
        opens: AtomicUsize,
    }

    impl IpcInput {
        fn new(schema: &SchemaRef, batches: &[RecordBatch]) -> Self {
            IpcInput {
                schema: schema.clone(),
                bytes: ipc_bytes(batches, schema),
                opens: AtomicUsize::new(0),
            }
        }
    }

    impl TableInput for IpcInput {
        fn schema(&self) -> SchemaRef {
            self.schema.clone()
        }
        fn open(&self) -> Result<Box<dyn RecordBatchReader + Send>, TableDiffError> {
            self.opens.fetch_add(1, Ordering::SeqCst);
            let reader = StreamReader::try_new(Cursor::new(self.bytes.clone()), None).unwrap();
            Ok(Box::new(reader))
        }
    }

    fn diff_at(left: &IpcInput, right: &IpcInput, threads: usize) -> RowDiff {
        super::diff_rows(
            left,
            right,
            &left.schema,
            &right.schema,
            &["id".to_string()],
            NonZeroUsize::new(threads).unwrap(),
        )
        .unwrap()
    }

    /// The Arrow IPC bytes of every output batch, so equal bytes mean an equal
    /// physical layout, not only equal values.
    fn output_bytes(diff: &RowDiff) -> Vec<Vec<u8>> {
        [
            &diff.rows_removed,
            &diff.rows_added,
            &diff.duplicate_keys,
            &diff.cells_changed,
        ]
        .into_iter()
        .map(|batch| ipc_bytes(std::slice::from_ref(batch), &batch.schema()))
        .collect()
    }

    fn long(text: &str, i: i64) -> String {
        format!("{text}-{i}-{}", "y".repeat(20))
    }

    /// Three batches of `id`, a `Utf8View` value, a dictionary value, and a
    /// nested `List<Utf8View>`, built from `(id, value)` rows.
    fn view_table(rows: &[&[(Option<i64>, i64)]]) -> (SchemaRef, Vec<RecordBatch>) {
        let dict = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let item = Field::new("item", DataType::Utf8View, true);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("v", DataType::Utf8View, true),
            Field::new("d", dict, true),
            Field::new("l", DataType::List(Arc::new(item)), true),
        ]));
        let batches = rows
            .iter()
            .map(|chunk| {
                let id: Int64Array = chunk.iter().map(|&(k, _)| k).collect();
                let v: StringViewArray = chunk.iter().map(|&(_, v)| Some(long("v", v))).collect();
                let names: Vec<String> =
                    chunk.iter().map(|&(_, v)| format!("d{}", v % 3)).collect();
                let d: DictionaryArray<Int32Type> =
                    names.iter().map(|n| Some(n.as_str())).collect();
                let mut l = ListBuilder::new(StringViewBuilder::new());
                for &(_, v) in *chunk {
                    l.values().append_value(long("l", v));
                    l.append(true);
                }
                let columns: Vec<ArrayRef> =
                    vec![Arc::new(id), Arc::new(v), Arc::new(d), Arc::new(l.finish())];
                RecordBatch::try_new(schema.clone(), columns).unwrap()
            })
            .collect();
        (schema, batches)
    }

    #[test]
    fn parallel_output_bytes_match_sequential_over_view_dictionary_and_nested_columns() {
        // Left: 1..=9 with 4 twice (a left duplicate), right: 3..=12 with 11
        // twice in one batch and 12 in two batches (right-only duplicates), 7
        // and 8 unchanged, the rest of the shared keys changed, and a null key.
        let left_rows: [&[(Option<i64>, i64)]; 3] = [
            &[(Some(1), 1), (Some(2), 2), (Some(4), 4)],
            &[(Some(3), 3), (Some(4), 40), (Some(5), 5), (None, 0)],
            &[(Some(6), 6), (Some(7), 7), (Some(8), 8), (Some(9), 9)],
        ];
        let right_rows: [&[(Option<i64>, i64)]; 3] = [
            &[
                (Some(3), 30),
                (Some(11), 11),
                (Some(5), 50),
                (Some(11), 110),
            ],
            &[(Some(12), 12), (Some(6), 60), (Some(7), 7), (None, 1)],
            &[(Some(8), 8), (Some(9), 90), (Some(10), 10), (Some(12), 120)],
        ];
        let (left_schema, left_batches) = view_table(&left_rows);
        let (right_schema, right_batches) = view_table(&right_rows);
        let left = IpcInput::new(&left_schema, &left_batches);
        let right = IpcInput::new(&right_schema, &right_batches);
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(Some(0)));
        let sequential = diff_at(&left, &right, 1);
        assert_eq!(
            (
                sequential.counts.rows_removed,
                sequential.counts.rows_added,
                sequential.counts.rows_changed,
                sequential.counts.duplicate_keys,
            ),
            (2, 1, 5, 3)
        );
        for threads in [2, 4, 8] {
            let parallel = diff_at(&left, &right, threads);
            assert_eq!(parallel, sequential, "threads={threads}");
            assert_eq!(
                output_bytes(&parallel),
                output_bytes(&sequential),
                "threads={threads}"
            );
        }
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(None));
    }

    #[test]
    fn parallel_right_only_duplicates_match_with_the_key_after_a_value_column() {
        let schema = |key_first: bool| {
            let (id, v) = (
                Field::new("id", DataType::Int64, true),
                Field::new("v", DataType::Utf8View, true),
            );
            Arc::new(Schema::new(if key_first {
                vec![id, v]
            } else {
                vec![v, id]
            }))
        };
        let batch = |schema: &SchemaRef, ids: &[i64], key_first: bool| {
            let id: ArrayRef = Arc::new(Int64Array::from(ids.to_vec()));
            let v: ArrayRef = Arc::new(
                ids.iter()
                    .map(|&i| Some(long("v", i)))
                    .collect::<StringViewArray>(),
            );
            let columns = if key_first { vec![id, v] } else { vec![v, id] };
            RecordBatch::try_new(schema.clone(), columns).unwrap()
        };
        let (left_schema, right_schema) = (schema(true), schema(false));
        let left = IpcInput::new(&left_schema, &[batch(&left_schema, &[1, 2, 3], true)]);
        // 11 and 12 are right-only keys, each twice; 13 is added.
        let right_batches = [
            batch(&right_schema, &[1, 11, 11, 12], false),
            batch(&right_schema, &[2, 12, 13], false),
        ];
        let right = IpcInput::new(&right_schema, &right_batches);
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(Some(0)));
        let sequential = diff_at(&left, &right, 1);
        assert_eq!(sequential.counts.duplicate_keys, 2);
        for threads in [2, 4] {
            let parallel = diff_at(&left, &right, threads);
            assert_eq!(
                output_bytes(&parallel),
                output_bytes(&sequential),
                "threads={threads}"
            );
        }
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(None));
    }

    #[test]
    fn parallel_path_reads_the_right_once_and_the_left_twice() {
        let rows: [&[(Option<i64>, i64)]; 2] = [&[(Some(1), 1), (Some(2), 2)], &[(Some(3), 3)]];
        let changed: [&[(Option<i64>, i64)]; 2] = [&[(Some(1), 9), (Some(2), 2)], &[(Some(4), 4)]];
        let (schema, left_batches) = view_table(&rows);
        let (_, right_batches) = view_table(&changed);
        let opens = |threads| {
            let left = IpcInput::new(&schema, &left_batches);
            let right = IpcInput::new(&schema, &right_batches);
            diff_at(&left, &right, threads);
            (
                left.opens.load(Ordering::SeqCst),
                right.opens.load(Ordering::SeqCst),
            )
        };
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(Some(0)));
        assert_eq!(opens(1), (3, 3));
        assert_eq!(opens(4), (2, 1));
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(None));
    }

    /// A column read back from Arrow IPC beside a wide sibling column, so its
    /// buffers slice a message body much larger than themselves.
    fn read_back(column: ArrayRef) -> ArrayRef {
        let schema = Arc::new(Schema::new(vec![
            Field::new("c", column.data_type().clone(), true),
            Field::new("wide", DataType::Utf8, true),
        ]));
        let wide: StringArray = (0..column.len()).map(|_| Some("w".repeat(1024))).collect();
        let batch = RecordBatch::try_new(schema.clone(), vec![column, Arc::new(wide)]).unwrap();
        let bytes = ipc_bytes(&[batch], &schema);
        let mut reader = StreamReader::try_new(Cursor::new(bytes), None).unwrap();
        reader.next().unwrap().unwrap().column(0).clone()
    }

    fn filtered(array: &ArrayRef, keep: &[bool]) -> ArrayRef {
        arrow_select::filter::filter(array, &BooleanArray::from(keep.to_vec())).unwrap()
    }

    fn column_bytes(array: &ArrayRef) -> Vec<u8> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            array.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![array.clone()]).unwrap();
        ipc_bytes(&[batch], &schema)
    }

    #[test]
    fn unshared_copies_buffers_sliced_from_the_decoded_batch() {
        let views: StringViewArray = (0..200).map(|i| Some(long("view", i))).collect();
        let mut keep = vec![false; 200];
        keep[0] = true;
        let view = filtered(&read_back(Arc::new(views)), &keep);
        let owned = unshared(&view)
            .unwrap()
            .expect("a filtered view points into the body");
        assert_eq!(column_bytes(&owned), column_bytes(&view));
        let data = owned.to_data();
        assert!(
            data.buffers()
                .iter()
                .all(|b| b.capacity() <= 2 * b.len() + 64)
        );

        let mut list = ListBuilder::new(StringViewBuilder::new());
        for i in 0..50 {
            list.values().append_value(long("item", i));
            list.append(true);
        }
        let mut keep = vec![false; 50];
        keep[3] = true;
        let nested = filtered(&read_back(Arc::new(list.finish())), &keep);
        let owned = unshared(&nested)
            .unwrap()
            .expect("the list's view child is copied");
        assert_eq!(column_bytes(&owned), column_bytes(&nested));

        // Keeping every row returns the decoded array itself, validity included.
        let ints = read_back(Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])));
        let all = filtered(&ints, &[true, true, true]);
        let owned = unshared(&all)
            .unwrap()
            .expect("an unfiltered column is copied");
        assert_eq!(column_bytes(&owned), column_bytes(&all));
        assert!(
            owned
                .to_data()
                .nulls()
                .is_some_and(|n| n.buffer().capacity() < 128)
        );
    }

    #[test]
    fn owned_batch_copies_a_selection_of_at_most_half_its_source() {
        let source = read_back(Arc::new(Int64Array::from((0..100).collect::<Vec<i64>>())));
        let schema = Arc::new(Schema::new(vec![Field::new("c", DataType::Int64, true)]));
        // A slice shares the IPC message body, so a copy shows as new buffers.
        let kept_shared = |rows: usize| {
            let selection =
                RecordBatch::try_new(schema.clone(), vec![source.slice(0, rows)]).unwrap();
            let owned = super::owned_batch(selection.clone(), 100).unwrap();
            owned
                .column(0)
                .to_data()
                .ptr_eq(&selection.column(0).to_data())
        };
        assert!(!kept_shared(50));
        assert!(kept_shared(51));
    }

    #[test]
    fn unshared_leaves_owned_columns_and_dictionary_values_alone() {
        let ints = read_back(Arc::new(Int64Array::from((0..100).collect::<Vec<i64>>())));
        let mut keep = vec![false; 100];
        keep[7] = true;
        assert!(unshared(&filtered(&ints, &keep)).unwrap().is_none());
        let names: Vec<String> = (0..100).map(|i| long("dict", i % 10)).collect();
        let dict: DictionaryArray<Int32Type> = names.iter().map(|n| Some(n.as_str())).collect();
        let dict = filtered(&read_back(Arc::new(dict)), &keep);
        assert!(unshared(&dict).unwrap().is_none());
    }

    /// Asserts no buffer of `batch`'s columns is a slice of a much larger
    /// allocation.
    fn assert_owned(batch: &RecordBatch) {
        for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
            for buffer in column.to_data().buffers() {
                assert!(
                    buffer.capacity() <= 2 * buffer.len() + 64,
                    "{}: a {} byte buffer holds {} bytes",
                    field.name(),
                    buffer.len(),
                    buffer.capacity()
                );
            }
        }
    }

    /// [`view_keyed`]'s columns with every key in one IPC-read batch.
    fn view_keyed_in_one_batch(keys: &[&str]) -> IpcInput {
        let sides = view_keyed(keys, 0);
        let batches: Vec<RecordBatch> = sides.open().unwrap().map(Result::unwrap).collect();
        let one = arrow_select::concat::concat_batches(&sides.schema, &batches).unwrap();
        IpcInput::new(&sides.schema, &[one])
    }

    /// A side keyed by a `Utf8View` column `k`, with a `Utf8View` value and a
    /// wide filler column that makes each IPC message body far larger than the
    /// selected rows.
    fn view_keyed(keys: &[&str], shift: usize) -> IpcInput {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Utf8View, true),
            Field::new("wide", DataType::Utf8, true),
        ]));
        let batches: Vec<RecordBatch> = keys
            .chunks(3)
            .map(|chunk| {
                let k: StringViewArray = chunk
                    .iter()
                    .map(|k| Some(format!("{k}{}", "-".repeat(20))))
                    .collect();
                let v: StringViewArray = chunk
                    .iter()
                    .map(|k| Some(format!("{k}{}", "=".repeat(20 + shift))))
                    .collect();
                let wide: StringArray = chunk.iter().map(|_| Some("w".repeat(4096))).collect();
                let columns: Vec<ArrayRef> = vec![Arc::new(k), Arc::new(v), Arc::new(wide)];
                RecordBatch::try_new(schema.clone(), columns).unwrap()
            })
            .collect();
        IpcInput::new(&schema, &batches)
    }

    #[test]
    fn materialized_rows_do_not_keep_their_input_batches_alive() {
        let left = view_keyed(&["a", "b", "c", "d", "d", "e"], 0);
        let right = view_keyed(&["b", "c", "f", "g", "g", "e"], 1);
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(Some(0)));
        for threads in [1, 4] {
            let diff = super::diff_rows(
                &left,
                &right,
                &left.schema,
                &right.schema,
                &["k".to_string()],
                NonZeroUsize::new(threads).unwrap(),
            )
            .unwrap();
            assert_eq!(
                (diff.rows_removed.num_rows(), diff.rows_added.num_rows()),
                (1, 1)
            );
            assert_eq!(diff.duplicate_keys.num_rows(), 2);
            assert_owned(&diff.rows_removed);
            assert_owned(&diff.rows_added);
            assert_owned(&diff.duplicate_keys);
        }
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(None));
    }

    /// A right-side fuse over `index` with one spill partition per index
    /// partition, spilling value column 1.
    fn right_fuse<'a>(index: &'a KeyIndex, value_schema: &'a SchemaRef) -> super::RightFuse<'a> {
        let partitions = index.parts.len();
        super::RightFuse {
            index,
            key_columns: &[0],
            value_columns: &[1],
            value_schema,
            spill: super::SpillSink::open(partitions, value_schema).unwrap(),
            candidates: std::sync::Mutex::new(super::CandidateStore::default()),
            absent: (0..partitions)
                .map(|_| std::sync::Mutex::new(std::collections::HashMap::new()))
                .collect(),
        }
    }

    #[test]
    fn right_side_candidates_do_not_keep_their_input_batches_alive() {
        let right = view_keyed(&["a", "b", "c"], 0);
        let batch = right.open().unwrap().next().unwrap().unwrap();
        let index = KeyIndex::build(vec![vec![(1, 1), (2, 2)]]).unwrap();
        let value_schema = super::spill_schema(&right.schema, &[1]);
        let fuse = right_fuse(&index, &value_schema);
        let pairs: Vec<(u128, u128, bool)> = (1..=3).map(|k| (k, k, false)).collect();
        fuse.visit(0, &batch, &pairs).unwrap();
        let store = fuse.candidates.into_inner().unwrap();
        assert_eq!(store.live.len(), 1);
        assert_eq!(store.live[0].full.num_rows(), 1);
        assert_owned(&store.live[0].full);
    }

    #[test]
    fn right_side_spills_only_the_first_row_of_a_changed_key() {
        let right = view_keyed(&["a", "b", "c", "d", "e"], 0);
        let mut batches = right.open().unwrap();
        let (first, second) = (
            batches.next().unwrap().unwrap(),
            batches.next().unwrap().unwrap(),
        );
        let index = KeyIndex::build(vec![vec![(1, 10), (2, 20), (3, 30)]]).unwrap();
        let value_schema = super::spill_schema(&right.schema, &[1]);
        let fuse = right_fuse(&index, &value_schema);
        // Keys 2 and 3 differ from the left, but the batch repeats key 3, so
        // only key 2 is spilled, and a later batch repeating key 2 spills
        // nothing more; key 1, equal to the left, is never spilled.
        fuse.visit(0, &first, &[(2, 21, false), (3, 31, false), (3, 32, false)])
            .unwrap();
        fuse.visit(3, &second, &[(2, 22, false), (1, 10, false)])
            .unwrap();
        // Key 1 repeats in a later batch with a differing row hash; its first
        // row was unchanged, and a repeated key is a duplicate, so no spill.
        fuse.visit(5, &second, &[(1, 11, false), (2, 23, false)])
            .unwrap();
        assert_eq!(fuse.spill.finish().unwrap().key_hashes, vec![vec![2]]);
    }

    /// Visits, at each `(position, key)`, a one-row `view_keyed` batch whose
    /// key hash is 7, a key the (empty) left does not hold.
    fn visit_absent_key(fuse: &super::RightFuse<'_>, rows: &[(u64, &str)]) {
        let hashed: Vec<(u64, &str, u128)> = rows.iter().map(|&(at, key)| (at, key, 7)).collect();
        visit_absent_keys(fuse, &hashed);
    }

    /// [`visit_absent_key`] with a key hash per row.
    fn visit_absent_keys(fuse: &super::RightFuse<'_>, rows: &[(u64, &str, u128)]) {
        for &(at, key, hash) in rows {
            let batch = view_keyed(&[key], 0)
                .open()
                .unwrap()
                .next()
                .unwrap()
                .unwrap();
            fuse.visit(at, &batch, &[(hash, 0, false)]).unwrap();
        }
    }

    /// The kept candidates' positions and full-width row counts, by position.
    fn kept(store: &super::CandidateStore) -> Vec<(u64, usize)> {
        let mut kept: Vec<(u64, usize)> = store
            .live
            .iter()
            .chain(&store.settled)
            .map(|c| (c.at, c.full.num_rows()))
            .collect();
        kept.sort_unstable();
        kept
    }

    #[test]
    fn right_side_keeps_one_key_only_candidate_for_a_repeated_absent_key() {
        let index = KeyIndex::build(vec![Vec::new()]).unwrap();
        let value_schema = super::spill_schema(&view_keyed(&["x"], 0).schema, &[1]);
        let fuse = right_fuse(&index, &value_schema);
        visit_absent_key(&fuse, &[(0, "x"), (1, "x")]);
        assert_eq!(kept(&fuse.candidates.lock().unwrap()), vec![(0, 0)]);
        let rows: Vec<(u64, &str)> = (2..10).map(|at| (at, "x")).collect();
        visit_absent_key(&fuse, &rows);
        let store = fuse.candidates.into_inner().unwrap();
        assert_eq!((kept(&store), store.rows), (vec![(0, 0)], 0));
        assert_eq!(store.settled[0].keys.num_columns(), 1);
        let absent = fuse.absent[0].lock().unwrap();
        assert_eq!((absent[&7].at, absent[&7].count), (0, 10));
    }

    #[test]
    fn right_side_compacts_once_repeats_outnumber_half_the_kept_rows() {
        let index = KeyIndex::build(vec![Vec::new()]).unwrap();
        let value_schema = super::spill_schema(&view_keyed(&["x"], 0).schema, &[1]);
        // Two kept keys and one repeat: one stale row against two kept rows
        // leaves the store as it is.
        let fuse = right_fuse(&index, &value_schema);
        visit_absent_keys(&fuse, &[(0, "a", 1), (1, "b", 2), (2, "a", 1)]);
        {
            let store = fuse.candidates.lock().unwrap();
            assert_eq!(
                (kept(&store), store.rows, store.stale),
                (vec![(0, 1), (1, 1)], 2, 1)
            );
        }
        // A repeat that is also an earlier row supersedes the kept one: the
        // compaction drops it, reduces the repeated key to its key columns, and
        // keeps the unrepeated key's row at full width.
        let fuse = right_fuse(&index, &value_schema);
        visit_absent_keys(&fuse, &[(5, "a", 1), (3, "b", 2), (1, "b", 2)]);
        let store = fuse.candidates.lock().unwrap();
        assert_eq!(
            (kept(&store), store.rows, store.stale),
            (vec![(1, 0), (3, 0), (5, 1)], 1, 0)
        );
    }

    #[test]
    fn right_side_drops_repeated_rows_from_a_batch_that_also_keeps_a_new_key() {
        let index = KeyIndex::build(vec![Vec::new()]).unwrap();
        let value_schema = super::spill_schema(&view_keyed(&["x"], 0).schema, &[1]);
        let fuse = right_fuse(&index, &value_schema);
        // Each batch keeps one key that never repeats (100+) next to a new key
        // (1, 2, 3) the following batch repeats.
        let batches: [(u64, &[&str], &[u128]); 3] = [
            (0, &["a", "n"], &[1, 100]),
            (2, &["b", "a", "m"], &[2, 1, 101]),
            (5, &["c", "b", "o"], &[3, 2, 102]),
        ];
        for (at, keys, hashes) in batches {
            let batch = view_keyed(keys, 0).open().unwrap().next().unwrap().unwrap();
            let pairs: Vec<(u128, u128, bool)> = hashes.iter().map(|&h| (h, 0, false)).collect();
            fuse.visit(at, &batch, &pairs).unwrap();
        }
        let mut store = fuse.candidates.lock().unwrap();
        fuse.compact_if_stale(&mut store, 100).unwrap();
        // Only the rows whose key has not repeated stay at full width.
        assert_eq!(
            (kept(&store), store.rows),
            (vec![(0, 1), (2, 1), (5, 2)], 4)
        );
        let keys: Vec<usize> = store.live.iter().map(|c| c.keys.num_rows()).collect();
        assert_eq!(keys, vec![2, 2, 2]);
    }

    #[test]
    fn right_side_compaction_scans_rows_linearly_on_a_chain_of_repeats() {
        let index = KeyIndex::build(vec![Vec::new()]).unwrap();
        let value_schema = super::spill_schema(&view_keyed(&["x"], 0).schema, &[1]);
        let fuse = right_fuse(&index, &value_schema);
        // Batch j holds a new key and a repeat of batch j - 1's new key.
        let batches = 2_000u128;
        let batch = view_keyed(&["a", "b"], 0)
            .open()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        for j in 0..batches {
            let pairs = [(1_000 + j, 0, false), (999 + j, 0, false)];
            let at = u64::try_from(2 * j).unwrap();
            fuse.visit(at, &batch, &pairs).unwrap();
        }
        let store = fuse.candidates.lock().unwrap();
        assert!(store.scanned > 0 && store.visited > 0, "the chain compacts");
        assert!(
            store.visited <= 4 * 2_000,
            "{} candidates visited for 2,000 batches",
            store.visited
        );
        assert!(
            store.scanned <= 4 * 2 * 2_000,
            "{} rows scanned for 4,000 visited",
            store.scanned
        );
    }

    /// A batch of `rows` keys the left lacks, a second batch, then one
    /// compaction after each group of `repeats` (the right repeating the first
    /// keys in order); the first batch's candidate key columns.
    fn compacted_after_repeats(rows: u128, repeats: &[u128]) -> RecordBatch {
        let index = KeyIndex::build(vec![Vec::new()]).unwrap();
        let names: Vec<String> = (0..=rows).map(|i| format!("k{i}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let right = view_keyed_in_one_batch(&names);
        let value_schema = super::spill_schema(&right.schema, &[1]);
        let fuse = right_fuse(&index, &value_schema);
        let batch = right.open().unwrap().next().unwrap().unwrap();
        let first = batch.slice(0, usize::try_from(rows).unwrap());
        let pairs: Vec<(u128, u128, bool)> = (1..=rows).map(|k| (k, 0, false)).collect();
        fuse.visit(0, &first, &pairs).unwrap();
        let rows_u64 = u64::try_from(rows).unwrap();
        fuse.visit(rows_u64, &batch.slice(0, 1), &[(1_000, 0, false)])
            .unwrap();
        let again = batch.slice(0, 1);
        let mut key = 0;
        for &group in repeats {
            for _ in 0..group {
                key += 1;
                let at = rows_u64 + 1 + u64::try_from(key).unwrap();
                fuse.visit(at, &again, &[(key, 0, false)]).unwrap();
            }
            let mut store = fuse.candidates.lock().unwrap();
            fuse.compact_if_stale(&mut store, 100).unwrap();
        }
        let store = fuse.candidates.lock().unwrap();
        store
            .live
            .iter()
            .chain(&store.settled)
            .find(|c| c.at == 0)
            .unwrap()
            .keys
            .clone()
    }

    /// Whether a key batch's view data buffer is still a slice of its input batch.
    fn shares_input(keys: &RecordBatch) -> bool {
        let data = keys.column(0).to_data();
        let buffer = &data.buffers()[1];
        buffer.capacity() > 2 * buffer.len() + 64
    }

    #[test]
    fn candidate_keys_are_copied_once_compaction_keeps_at_most_half_the_rows() {
        // Full-width rows left after the repeats, of the candidate's before:
        // 1 of 3 and 1 of 2 copy the keys out; 2 of 3 keeps them shared.
        assert!(!shares_input(&compacted_after_repeats(3, &[2])));
        assert!(!shares_input(&compacted_after_repeats(2, &[1])));
        assert!(shares_input(&compacted_after_repeats(3, &[1])));
        // 5 rows shrink to 3, then 2: the second compaction leaves at most half
        // of the batch's rows, so it copies, though 2 is more than half of 3.
        assert!(shares_input(&compacted_after_repeats(5, &[2])));
        assert!(!shares_input(&compacted_after_repeats(5, &[2, 1])));
    }

    #[test]
    fn right_side_keeps_a_candidate_until_its_key_repeats() {
        let index = KeyIndex::build(vec![Vec::new()]).unwrap();
        let value_schema = super::spill_schema(&view_keyed(&["x"], 0).schema, &[1]);
        let fuse = right_fuse(&index, &value_schema);
        visit_absent_key(&fuse, &[(5, "x")]);
        let store = fuse.candidates.lock().unwrap();
        assert_eq!(
            (kept(&store), store.rows, store.stale),
            (vec![(5, 1)], 1, 0)
        );
    }

    #[test]
    fn superseded_candidates_capture_their_key_s_first_row() {
        let index = KeyIndex::build(vec![Vec::new()]).unwrap();
        let right = view_keyed(&["x"], 0);
        let value_schema = super::spill_schema(&right.schema, &[1]);
        let fuse = right_fuse(&index, &value_schema);
        // Later positions arrive first; each earlier one supersedes the last.
        visit_absent_key(&fuse, &[(3, "d"), (2, "c"), (1, "b"), (0, "a")]);
        let candidates = fuse.candidates.into_inner().unwrap().into_candidates();
        assert!(candidates.iter().all(|c| c.full.num_rows() == 0));
        assert!(candidates.iter().any(|c| c.at == 0));
        let hasher = super::RowHasher::new().unwrap();
        let key_only_schema = Arc::new(Schema::new(vec![right.schema.field(0).clone()]));
        let columns = super::SideColumns {
            key: vec![0],
            value: vec![1, 2],
        };
        let key_side = super::SideColumns {
            key: vec![0],
            value: Vec::new(),
        };
        let ctx = super::Materialize {
            columns: &columns,
            key_names: &["k"],
            hasher: &hasher,
            key_only_schema: &key_only_schema,
            key_output_types: &[DataType::Utf8View],
        };
        let key_ctx = super::Materialize {
            columns: &key_side,
            ..ctx
        };
        let mut pending = std::collections::HashSet::from([7u128]);
        let (added, capture) = super::materialize_candidates(
            candidates,
            &key_ctx,
            &right.schema,
            &std::collections::HashSet::new(),
            &mut pending,
        )
        .unwrap();
        assert_eq!(added.num_rows(), 0);
        assert_eq!(capture.order, vec![7]);
        let captured = capture.key_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .value(0)
            .to_string();
        assert_eq!(captured, format!("a{}", "-".repeat(20)));
    }

    #[test]
    fn push_filtered_drops_an_empty_selection() {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1, 2]))]).unwrap();
        let mut out = Vec::new();
        super::push_filtered(&batch, vec![false, false], &mut out).unwrap();
        assert!(out.is_empty());
        super::push_filtered(&batch, vec![false, true], &mut out).unwrap();
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn unshared_keeps_a_buffer_allocated_at_most_twice_its_length_plus_64() {
        // 100 values (800 bytes) in an allocation of exactly 2 * 800 + 64 bytes.
        let mut values: Vec<i64> = Vec::with_capacity(208);
        values.extend(0..100);
        let array: ArrayRef = Arc::new(Int64Array::from(values));
        assert_eq!(array.to_data().buffers()[0].capacity(), 1664);
        assert!(unshared(&array).unwrap().is_none());
    }

    #[test]
    fn spill_partitions_flush_at_the_threshold_rows() {
        super::SPILL_FLUSH_ROWS_OVERRIDE.with(|rows| rows.set(Some(2)));
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let sink = super::SpillSink::open(2, &schema).unwrap();
        super::SPILL_FLUSH_ROWS_OVERRIDE.with(|rows| rows.set(None));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![1, 2]))])
                .unwrap();
        for _ in 0..3 {
            // Key hashes 2 and 1 route one row to each of the two partitions.
            let mut routed = Routed::group(2, &[true, true], |row| [2, 1][row]).unwrap();
            routed.take_values(&batch, &[0], &schema).unwrap();
            sink.write(&routed).unwrap();
        }
        let spill = sink.finish().unwrap();
        for file in &spill.files {
            let rows: Vec<usize> = super::read_partition_batches(file)
                .unwrap()
                .iter()
                .map(RecordBatch::num_rows)
                .collect();
            assert_eq!(rows, vec![2, 1]);
        }
    }

    #[test]
    fn key_index_directory_has_a_bit_per_doubling_of_eight_rows() {
        let part = |rows: u128| (0..rows).map(|i| (i << 100, i)).collect::<Vec<_>>();
        let index = KeyIndex::build(vec![part(3), part(800), part(1_000)]).unwrap();
        assert_eq!(index.bits, vec![0, 6, 6]);
    }

    #[test]
    fn single_large_batch_matches_sequential_across_chunk_boundaries() {
        let chunk = super::PARALLEL_CHUNK_ROWS;
        let n = 100_000usize;
        assert!(n > chunk * 3);
        let mut left_ids: Vec<i64> = (0..n).map(|i| i64::try_from(i).unwrap()).collect();
        let mut right_ids = left_ids.clone();
        // Duplicates straddle the first two chunk boundaries; removed/added rows span chunks.
        left_ids[10] = 200_001;
        left_ids[chunk] = i64::try_from(chunk - 1).unwrap();
        right_ids[10] = 300_001;
        right_ids[chunk * 2] = i64::try_from(chunk * 2 - 1).unwrap();
        let left_vals: Vec<i64> = (0..n).map(|i| i64::try_from(i * 10).unwrap()).collect();
        let right_vals: Vec<i64> = (0..n)
            .map(|i| i64::try_from(i * 10 + usize::from(i % 1_000 == 0)).unwrap())
            .collect();
        let struct_fields =
            arrow_schema::Fields::from(vec![Field::new("label", DataType::Utf8View, false)]);
        let list_field = Arc::new(Field::new("item", DataType::Utf8View, false));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
            Field::new("sv", DataType::Utf8View, false),
            Field::new("bv", DataType::BinaryView, false),
            Field::new("st", DataType::Struct(struct_fields.clone()), false),
            Field::new("ls", DataType::List(list_field.clone()), false),
        ]));
        let make_input = |ids: Vec<i64>, vals: Vec<i64>| {
            let sv: StringViewArray = (0..n).map(|i| Some(format!("sv-{i:08}-payload"))).collect();
            let bv: arrow_array::BinaryViewArray = (0..n)
                .map(|i| Some(format!("bv-{i:08}-payload").into_bytes()))
                .collect();
            let st_inner: StringViewArray =
                (0..n).map(|i| Some(format!("st-{i:08}-payload"))).collect();
            let st = arrow_array::StructArray::new(
                struct_fields.clone(),
                vec![Arc::new(st_inner) as ArrayRef],
                None,
            );
            let ls_values: StringViewArray =
                (0..n).map(|i| Some(format!("ls-{i:08}-payload"))).collect();
            let offsets = arrow_buffer::OffsetBuffer::new(
                (0..=n).map(|i| i32::try_from(i).unwrap()).collect(),
            );
            let ls = arrow_array::ListArray::new(
                list_field.clone(),
                offsets,
                Arc::new(ls_values) as ArrayRef,
                None,
            );
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(ids)) as ArrayRef,
                    Arc::new(Int64Array::from(vals)) as ArrayRef,
                    Arc::new(sv) as ArrayRef,
                    Arc::new(bv) as ArrayRef,
                    Arc::new(st) as ArrayRef,
                    Arc::new(ls) as ArrayRef,
                ],
            )
            .unwrap();
            MemoryInput::new(schema.clone(), vec![batch])
        };
        let left = make_input(left_ids, left_vals);
        let right = make_input(right_ids, right_vals);

        let sequential = super::diff_rows(
            &left,
            &right,
            &schema,
            &schema,
            &["id".to_string()],
            NonZeroUsize::new(1).unwrap(),
        )
        .unwrap();
        let hash_before = super::parallel_hash_passes();
        let cell_before = super::cell_streaming_passes();
        let parallel = super::diff_rows(
            &left,
            &right,
            &schema,
            &schema,
            &["id".to_string()],
            NonZeroUsize::new(4).unwrap(),
        )
        .unwrap();

        assert!(super::parallel_hash_passes() > hash_before);
        assert!(super::cell_streaming_passes() > cell_before);
        assert_eq!(
            (
                sequential.counts.rows_removed,
                sequential.counts.rows_added,
                sequential.counts.duplicate_keys,
                sequential.counts.rows_changed,
            ),
            (2, 2, 2, 100)
        );
        assert_eq!(parallel, sequential);
        assert_eq!(output_bytes(&parallel), output_bytes(&sequential));
    }

    fn seen_batches(
        schema: SchemaRef,
        prefix: Vec<RecordBatch>,
        rest: Vec<RecordBatch>,
    ) -> Vec<(u64, usize)> {
        let rest = MemoryInput::new(schema, rest);
        let hasher = super::RowHasher::new().unwrap();
        let columns = super::SideColumns {
            key: vec![0],
            value: Vec::new(),
        };
        let config = super::HashConfig {
            key_names: &["id"],
            value_names: &[],
            hasher: &hasher,
            threads: 2,
        };
        let seen = std::sync::Mutex::new(Vec::new());
        let hook = |at: u64, batch: &RecordBatch, _: &[(u128, u128, bool)]| {
            seen.lock().unwrap().push((at, batch.num_rows()));
            Ok(())
        };
        super::hash_side_parallel(
            prefix,
            rest.open().unwrap(),
            &columns,
            &config,
            2,
            &hook,
            true,
        )
        .unwrap();
        let mut seen = seen.into_inner().unwrap();
        seen.sort_unstable();
        seen
    }

    #[test]
    fn hash_side_parallel_hands_each_batch_its_first_row_position() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let batch = |ids: Vec<i64>| {
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(ids))]).unwrap()
        };
        let seen = seen_batches(
            schema.clone(),
            vec![batch(vec![1, 2, 3])],
            vec![batch(vec![4]), batch(vec![5, 6])],
        );
        assert_eq!(seen, vec![(0, 3), (3, 1), (4, 2)]);
    }

    #[test]
    fn hash_side_parallel_splits_large_batches_preserving_row_positions() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let batch = |rows: usize| {
            let ids = vec![1i64; rows];
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(ids))]).unwrap()
        };
        let chunk = super::PARALLEL_CHUNK_ROWS;
        let seen = seen_batches(
            schema.clone(),
            vec![batch(0), batch(chunk)],
            vec![batch(chunk + 1)],
        );
        assert_eq!(
            seen,
            vec![
                (0, 0),
                (0, chunk),
                (u64::try_from(chunk).unwrap(), chunk),
                (u64::try_from(chunk * 2).unwrap(), 1),
            ]
        );
    }

    #[test]
    fn concat_or_empty_compacts_view_variadic_buffers() {
        use arrow_array::cast::AsArray;
        let struct_fields =
            arrow_schema::Fields::from(vec![Field::new("nested_s", DataType::Utf8View, false)]);
        let list_field = Arc::new(Field::new("item", DataType::Utf8View, false));
        let schema = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8View, false),
            Field::new("b", DataType::BinaryView, false),
            Field::new("st", DataType::Struct(struct_fields.clone()), false),
            Field::new("ls", DataType::List(list_field.clone()), false),
        ]));
        let strings: StringViewArray = (0..200).map(|i| Some(long("view", i))).collect();
        let bins: arrow_array::BinaryViewArray = (0..200)
            .map(|i| Some(long("bin", i).into_bytes()))
            .collect();
        let st_strings: StringViewArray = (0..200).map(|i| Some(long("struct", i))).collect();
        let st = arrow_array::StructArray::new(
            struct_fields,
            vec![Arc::new(st_strings) as ArrayRef],
            None,
        );
        let ls_strings: StringViewArray = (0..200).map(|i| Some(long("list", i))).collect();
        let offsets = arrow_buffer::OffsetBuffer::new((0..=200i32).collect());
        let ls = arrow_array::ListArray::new(
            list_field,
            offsets,
            Arc::new(ls_strings) as ArrayRef,
            None,
        );
        let full = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(strings) as ArrayRef,
                Arc::new(bins) as ArrayRef,
                Arc::new(st) as ArrayRef,
                Arc::new(ls) as ArrayRef,
            ],
        )
        .unwrap();

        let mask = BooleanArray::from((0..200).map(|i| i == 0 || i == 100).collect::<Vec<_>>());
        let unsplit_filtered = arrow_select::filter::filter_record_batch(&full, &mask).unwrap();
        let unsplit = super::concat_or_empty(&schema, &[unsplit_filtered]).unwrap();
        let split =
            super::concat_or_empty(&schema, &[full.slice(0, 1), full.slice(100, 1)]).unwrap();

        let view_bytes = |buffers: &[arrow_buffer::Buffer]| -> usize {
            buffers.iter().map(arrow_buffer::Buffer::len).sum()
        };
        for (label, batch) in [("unsplit", &unsplit), ("split", &split)] {
            let utf8_bytes = view_bytes(batch.column(0).as_string_view().data_buffers());
            let bin_bytes = view_bytes(batch.column(1).as_binary_view().data_buffers());
            let struct_bytes = view_bytes(
                batch
                    .column(2)
                    .as_struct()
                    .column(0)
                    .as_string_view()
                    .data_buffers(),
            );
            let list_bytes = view_bytes(
                batch
                    .column(3)
                    .as_list::<i32>()
                    .values()
                    .as_string_view()
                    .data_buffers(),
            );
            assert!(
                utf8_bytes < 1024,
                "{label} utf8_view compacted: {utf8_bytes}"
            );
            assert!(
                bin_bytes < 1024,
                "{label} binary_view compacted: {bin_bytes}"
            );
            assert!(
                struct_bytes < 1024,
                "{label} struct utf8_view compacted: {struct_bytes}"
            );
            assert!(
                list_bytes < 1024,
                "{label} list utf8_view compacted: {list_bytes}"
            );
        }
        assert_eq!(ipc_bytes(&[split], &schema), ipc_bytes(&[unsplit], &schema));

        let ints: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
        assert!(super::compact_view_array(&ints).unwrap().is_none());
        let int_struct: ArrayRef = Arc::new(arrow_array::StructArray::new(
            arrow_schema::Fields::from(vec![Field::new("n", DataType::Int64, false)]),
            vec![ints],
            None,
        ));
        assert!(super::compact_view_array(&int_struct).unwrap().is_none());
    }

    #[test]
    fn hash_side_parallel_without_pairs_keeps_only_null_keys() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![Some(1), None]))],
        )
        .unwrap();
        let input = MemoryInput::new(schema, vec![batch]);
        let hasher = super::RowHasher::new().unwrap();
        let columns = super::SideColumns {
            key: vec![0],
            value: Vec::new(),
        };
        let config = super::HashConfig {
            key_names: &["id"],
            value_names: &[],
            hasher: &hasher,
            threads: 2,
        };
        let side = super::hash_side_parallel(
            Vec::new(),
            input.open().unwrap(),
            &columns,
            &config,
            2,
            &|_, _, _| Ok(()),
            false,
        )
        .unwrap();
        assert!(side.parts.iter().all(Vec::is_empty));
        assert_eq!(side.null_keys.len(), 1);
    }

    #[test]
    fn key_index_tallies_each_row_like_a_naive_scan() {
        let partitions = 3;
        // Partition sizes up to a few hundred, so the directory runs with zero and
        // with several bits.
        let mut parts: Vec<Vec<(u128, u128)>> = vec![Vec::new(); partitions];
        let key = |i: u128| (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835);
        for i in 0..900u128 {
            let k = key(i % 700);
            parts[super::partition_of(k, partitions)].push((k, i));
        }
        let index = KeyIndex::build(parts).unwrap();
        assert!(index.bits.iter().any(|&bits| bits > 0));
        for i in 0..700u128 {
            // Keys under 200 are on the left twice; the rest once, row hash `i`.
            let row_hash = if i % 2 == 1 { i + 1 } else { i };
            let changed = matches!(index.tally(key(i), row_hash), Tally::Changed { .. });
            assert_eq!(changed, i >= 200 && i % 2 == 1, "key {i}");
        }
        for absent in [key(5_000), 0, u128::MAX] {
            assert_eq!(index.tally(absent, 0), Tally::Absent);
        }
        let tallied: u64 = index
            .counts
            .iter()
            .flatten()
            .map(|count| count.load(std::sync::atomic::Ordering::Relaxed) & !super::ROW_DIFFERS)
            .sum();
        assert_eq!(tallied, 700);
    }

    fn sorted<T: Ord>(mut items: Vec<T>) -> Vec<T> {
        items.sort();
        items
    }

    proptest::proptest! {
        // The tally-based classification of the parallel path equals the
        // merge-join `classify` over the same rows, duplicates included.
        #[test]
        fn classify_indexed_matches_classify(
            left in proptest::collection::vec((0u128..12, 0u128..3), 0..40usize),
            right in proptest::collection::vec((0u128..12, 0u128..3), 0..40usize),
            partitions in 1usize..5,
        ) {
            let mut parts = vec![Vec::new(); partitions];
            for &(k, r) in &left {
                parts[super::partition_of(k, partitions)].push((k, r));
            }
            let index = KeyIndex::build(parts).unwrap();
            let absent: Vec<_> = (0..partitions)
                .map(|_| std::sync::Mutex::new(std::collections::HashMap::new()))
                .collect();
            for (row, &(k, r)) in right.iter().enumerate() {
                if index.tally(k, r) == Tally::Absent {
                    let mut part = absent[super::partition_of(k, partitions)].lock().unwrap();
                    part.entry(k)
                        .or_insert(super::FirstRow { at: row as u64, count: 0 })
                        .count += 1;
                }
            }
            let indexed = super::classify_indexed(index, absent).unwrap();
            let merged = super::classify(left, right);
            proptest::prop_assert_eq!(&indexed.added, &merged.added);
            proptest::prop_assert_eq!(&indexed.removed, &merged.removed);
            proptest::prop_assert_eq!(&indexed.duplicates, &merged.duplicates);
            proptest::prop_assert_eq!(sorted(indexed.changed), sorted(merged.changed));
        }
    }

    #[test]
    fn bucket_of_takes_the_top_bits() {
        assert_eq!(bucket_of(u128::MAX, 0), 0);
        assert_eq!(bucket_of(u128::MAX, 3), 7);
        assert_eq!(bucket_of(1 << 125, 3), 1);
        assert_eq!(bucket_of((1 << 125) - 1, 3), 0);
    }

    #[test]
    fn routed_groups_rows_by_partition_keeping_row_order_and_ranks() {
        let selected = [
            true, false, true, false, false, true, false, true, false, true,
        ];
        let hashes = [4, 0, 3, 0, 0, 7, 0, 6, 0, 1];
        let routed = Routed::group(3, &selected, |row| hashes[row]).unwrap();
        assert_eq!(routed.bounds, vec![0, 2, 5, 5]);
        assert_eq!(routed.rows, vec![2, 7, 0, 5, 9]);
        assert_eq!(routed.ranks, vec![1, 3, 0, 2, 4]);
        assert_eq!(routed.key_hashes, vec![3, 6, 4, 7, 1]);
    }

    #[test]
    fn ordered_driver_surfaces_a_prep_error() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let batches: Vec<RecordBatch> = (0..20)
            .map(|i| {
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![i]))])
                    .unwrap()
            })
            .collect();
        let input = MemoryInput::new(schema, batches);
        let hasher = super::RowHasher::new().unwrap();
        let result = super::for_each_batch_key_hashed_parallel(
            &input,
            &[0],
            &["id"],
            &hasher,
            4,
            |_: &RecordBatch, _: &[u128]| -> Result<(), TableDiffError> {
                Err(TableDiffError::EmptyKey)
            },
            |_: &RecordBatch, _: &[u128], (): ()| Ok(()),
        );
        assert!(matches!(result, Err(TableDiffError::EmptyKey)));
    }

    #[test]
    fn hash_side_parallel_surfaces_a_hook_panic() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let batches: Vec<RecordBatch> = (0..20)
            .map(|i| {
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![i]))])
                    .unwrap()
            })
            .collect();
        let input = MemoryInput::new(schema, batches);
        let hasher = super::RowHasher::new().unwrap();
        let columns = super::SideColumns {
            key: vec![0],
            value: Vec::new(),
        };
        let config = super::HashConfig {
            key_names: &["id"],
            value_names: &[],
            hasher: &hasher,
            threads: 4,
        };
        let result = super::hash_side_parallel(
            Vec::new(),
            input.open().unwrap(),
            &columns,
            &config,
            4,
            &|_, _, _| -> Result<(), TableDiffError> { panic!("hook boom") },
            true,
        );
        assert!(matches!(result, Err(TableDiffError::WorkerPanicked { .. })));
    }

    #[test]
    fn worker_count_respects_threshold_chunk_and_thread_bounds() {
        assert_eq!(super::worker_count(4_095, 4_096, 1_024, 8), 1);
        assert_eq!(super::worker_count(4_096, 4_096, 1_024, 1), 1);
        assert_eq!(super::worker_count(4_096, 4_096, 1_024, 8), 4);
        assert_eq!(super::worker_count(10_000, 4_096, 1_024, 6), 6);
        assert_eq!(super::worker_count(5_000, 4_096, 10_000, 4), 1);
    }

    #[test]
    fn parallel_sort_by_matches_std_sort_across_edge_cases_and_thread_counts() {
        let cmp = |a: &(u32, u32), b: &(u32, u32)| a.0.cmp(&b.0).then(a.1.cmp(&b.1));

        let mut empty: Vec<(u32, u32)> = Vec::new();
        super::parallel_sort_by(&mut empty, 4, &cmp);
        assert!(empty.is_empty());

        let mut single = vec![(7u32, 0u32)];
        super::parallel_sort_by(&mut single, 4, &cmp);
        assert_eq!(single, [(7, 0)]);

        let n: u32 = 40_000;
        let sorted: Vec<(u32, u32)> = (0..n).map(|i| (i / 4, i)).collect();
        let reversed: Vec<(u32, u32)> = sorted.iter().rev().copied().collect();
        let scrambled: Vec<(u32, u32)> = (0..n)
            .map(|i| (i.wrapping_mul(2_654_435_761) % 97, i))
            .collect();

        for base in [&sorted, &reversed, &scrambled] {
            let mut expected = base.clone();
            expected.sort_by(cmp);
            for threads in [1usize, 2, 3, 4, 8] {
                let mut actual = base.clone();
                super::parallel_sort_by(&mut actual, threads, &cmp);
                assert_eq!(actual, expected, "threads={threads}");
            }
        }
    }

    #[test]
    fn scatter_cells_orders_by_row_rank_and_sorts_out_of_order_cranks() {
        let mut cranks = [2u32, 1, 2, 0];
        let mut pairs = [(0, 10), (0, 20), (1, 30), (1, 40)];
        super::sort_row_cranks(&mut cranks, &mut pairs);
        assert_eq!(cranks, [0, 1, 2, 2]);
        assert_eq!(pairs, [(1, 40), (0, 20), (0, 10), (1, 30)]);

        // Row ranks: gidx 0 -> rank 2, gidx 1 -> rank 0 (unused), gidx 2 -> rank 1.
        let row_rank = [2u32, 0, 1];
        // Chunk 0 and chunk 1 deliver cells for gidx 0 and 2 with scrambled cranks.
        let chunks = vec![
            (vec![0u32, 2, 0], vec![3u32, 2, 1]),
            (vec![2u32, 0, 0], vec![0u32, 2, 0]),
        ];
        let (sources, key_take) = super::scatter_cells(chunks, &row_rank, 6);
        assert_eq!(sources, [(1, 0), (0, 1), (1, 2), (0, 2), (1, 1), (0, 0)]);
        assert_eq!(
            key_take,
            arrow_array::UInt32Array::from(vec![2u32, 2, 0, 0, 0, 0])
        );
    }

    #[test]
    fn render_key_arrays_parallel_matches_sequential_above_threshold() {
        let rows = 5_000usize;
        let sch = Arc::new(Schema::new(vec![
            Field::new("k_int", DataType::Int64, true),
            Field::new(
                "k_dur",
                DataType::Duration(arrow_schema::TimeUnit::Millisecond),
                true,
            ),
        ]));
        let ints: Int64Array = (0..rows)
            .map(|i| (!i.is_multiple_of(13)).then(|| i64::try_from(i).unwrap()))
            .collect();
        let durs: arrow_array::DurationMillisecondArray = (0..rows)
            .map(|i| (!i.is_multiple_of(17)).then(|| i64::try_from(i).unwrap() * 250 - 500))
            .collect();
        let batch = RecordBatch::try_new(sch, vec![Arc::new(ints), Arc::new(durs)]).unwrap();
        let seq = super::render_key_arrays(&batch, 2, 1).unwrap();
        let par = super::render_key_arrays(&batch, 2, 4).unwrap();
        assert_eq!(par, seq);
    }

    #[test]
    fn reorder_output_returns_empty_batch_when_no_cells_emitted() {
        let key_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let left_keys = RecordBatch::try_new(
            key_schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )
        .unwrap();
        let key_renders = super::render_key_arrays(&left_keys, 1, 2).unwrap();
        let out_schema = super::cells_changed_schema(&key_schema, &["id".to_string()]);
        let reorder = super::Reorder {
            key_renders,
            chunks: Vec::new(),
            total_cells: 0,
            cell_columns: super::CellColumns::with_capacity(0),
            left_keys,
        };
        let batch = super::reorder_output(reorder, &[DataType::Int64], &out_schema, 4).unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(batch.schema(), out_schema);
    }

    #[test]
    fn streaming_cell_pass_matches_sequential_above_parallel_thresholds() {
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(Some(0)));
        let rows = 9_000usize;
        let left_schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Utf8, true),
            Field::new("k2", DataType::Int64, false),
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
            Field::new("c", DataType::Int64, true),
        ]));
        let right_schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Utf8, true),
            Field::new("k2", DataType::Int64, false),
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
            Field::new("c", DataType::Utf8, true),
        ]));
        let make_batches = |is_right: bool, sch: &SchemaRef| -> Vec<RecordBatch> {
            let chunk_size = 1_500usize;
            (0..rows)
                .step_by(chunk_size)
                .map(|start| {
                    let end = (start + chunk_size).min(rows);
                    let k1: StringArray = (start..end)
                        .map(|i| {
                            let idx = (i * 7_919) % rows;
                            (!idx.is_multiple_of(50)).then(|| format!("k{:05}", idx % 1_000))
                        })
                        .collect();
                    let k2: Int64Array = (start..end)
                        .map(|i| i64::try_from((i * 7_919) % rows).unwrap())
                        .collect();
                    let a: Int64Array = (start..end)
                        .map(|i| {
                            let v = i64::try_from(i).unwrap();
                            if is_right {
                                (!i.is_multiple_of(5)).then_some(v + 1)
                            } else {
                                (!i.is_multiple_of(7)).then_some(v)
                            }
                        })
                        .collect();
                    let b: StringArray = (start..end)
                        .map(|i| {
                            if is_right {
                                (!i.is_multiple_of(6)).then(|| format!("r{i}"))
                            } else {
                                Some(format!("l{i}"))
                            }
                        })
                        .collect();
                    let c: ArrayRef = if is_right {
                        Arc::new(
                            (start..end)
                                .map(|i| (!i.is_multiple_of(4)).then(|| format!("t{i}")))
                                .collect::<StringArray>(),
                        )
                    } else {
                        Arc::new(
                            (start..end)
                                .map(|i| (!i.is_multiple_of(4)).then(|| i64::try_from(i).unwrap()))
                                .collect::<Int64Array>(),
                        )
                    };
                    RecordBatch::try_new(
                        sch.clone(),
                        vec![Arc::new(k1), Arc::new(k2), Arc::new(a), Arc::new(b), c],
                    )
                    .unwrap()
                })
                .collect()
        };
        let left = MemoryInput::new(left_schema.clone(), make_batches(false, &left_schema));
        let right = MemoryInput::new(right_schema.clone(), make_batches(true, &right_schema));
        let keys = vec!["k1".to_string(), "k2".to_string()];

        let seq = super::diff_rows(
            &left,
            &right,
            &left_schema,
            &right_schema,
            &keys,
            NonZeroUsize::new(1).unwrap(),
        )
        .unwrap();
        let before = super::cell_streaming_passes();
        let par = super::diff_rows(
            &left,
            &right,
            &left_schema,
            &right_schema,
            &keys,
            NonZeroUsize::new(4).unwrap(),
        )
        .unwrap();
        super::MIN_PARALLEL_ROWS_OVERRIDE.with(|gate| gate.set(None));

        assert!(super::cell_streaming_passes() > before);
        assert!(par.cells_changed.num_rows() > super::PARALLEL_INTERLEAVE_MIN_ROWS);
        assert_eq!(par, seq);
        assert_eq!(output_bytes(&par), output_bytes(&seq));
    }
}

#[cfg(test)]
mod mask_tests {
    use super::{
        CellCompare, ColumnPlan, MILLIS_PER_DAY, RowHasher, changed_mask, kernel_comparable,
        plan_columns,
    };
    use arrow_array::types::{IntervalDayTime, IntervalMonthDayNano};
    use arrow_array::{
        Array, ArrayRef, BooleanArray, Decimal128Array, FixedSizeBinaryArray, Float16Array,
        Float32Array, Float64Array, Int64Array, IntervalDayTimeArray, IntervalMonthDayNanoArray,
        IntervalYearMonthArray, NullArray, RecordBatch, StringArray, UInt32Array,
    };
    use arrow_buffer::BooleanBuffer;
    use arrow_schema::{DataType, Field, IntervalUnit, Schema, TimeUnit};
    use half::f16;
    use std::sync::Arc;

    /// splitmix64: a dependency-free seeded generator, so a failing seed replays.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            usize::try_from((z ^ (z >> 31)) % n as u64).unwrap()
        }
    }

    const ALPHABET: usize = 8;

    /// A column of `dt` whose cell `i` is `picks[i]` drawn from a small per-type
    /// alphabet (null for `None`), so equal and unequal pairs both occur often.
    /// The alphabets hold the values the hash folds or distinguishes: see
    /// `float_column`, trailing decimal zeros, non-whole-day `Date64` values, and
    /// byte strings past the view inline limit.
    fn column(dt: &DataType, picks: &[Option<usize>]) -> ArrayRef {
        let ints = [0i64, 1, -1, 2, 7, 1000, -86_400, 3];
        let as_ints = |to: &DataType| {
            let base: Int64Array = picks.iter().map(|p| p.map(|i| ints[i])).collect();
            // arrow casts to a 32-bit temporal type only from `Int32`.
            if matches!(to, DataType::Time32(_) | DataType::Date32) {
                let narrow = arrow_cast::cast(&base, &DataType::Int32).unwrap();
                return arrow_cast::cast(&narrow, to).unwrap();
            }
            arrow_cast::cast(&base, to).unwrap()
        };
        match dt {
            DataType::Null => Arc::new(NullArray::new(picks.len())),
            DataType::Boolean => Arc::new(
                picks
                    .iter()
                    .map(|p| p.map(|i| i % 2 == 0))
                    .collect::<BooleanArray>(),
            ),
            DataType::Float16 | DataType::Float32 | DataType::Float64 => float_column(dt, picks),
            DataType::Decimal32(_, s)
            | DataType::Decimal64(_, s)
            | DataType::Decimal128(_, s)
            | DataType::Decimal256(_, s) => {
                let base = picks
                    .iter()
                    .map(|p| p.map(|i| i128::from(ints[i]) * 10))
                    .collect::<Decimal128Array>()
                    .with_precision_and_scale(38, *s)
                    .unwrap();
                arrow_cast::cast(&base, dt).unwrap()
            }
            DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView => {
                let alphabet = [
                    "",
                    "a",
                    "b",
                    "ab",
                    "héllo",
                    "a string past the twelve-byte view inline limit",
                    "a string past the twelve-byte view inline limit!",
                    "a string past the twelve-byte view inline limis",
                ];
                let base: StringArray = picks.iter().map(|p| p.map(|i| alphabet[i])).collect();
                arrow_cast::cast(&base, dt).unwrap()
            }
            DataType::FixedSizeBinary(_) => Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    picks
                        .iter()
                        .map(|p| p.map(|i| [0, 1, u8::try_from(i).unwrap()])),
                    3,
                )
                .unwrap(),
            ),
            DataType::Date64 => {
                let base: Int64Array = picks
                    .iter()
                    .map(|p| p.map(|i| ints[i] * MILLIS_PER_DAY + i64::from(i == 7)))
                    .collect();
                arrow_cast::cast(&base, dt).unwrap()
            }
            DataType::Interval(IntervalUnit::YearMonth) => Arc::new(
                picks
                    .iter()
                    .map(|p| p.map(|i| i32::try_from(i).unwrap() - 2))
                    .collect::<IntervalYearMonthArray>(),
            ),
            DataType::Interval(IntervalUnit::DayTime) => Arc::new(
                picks
                    .iter()
                    .map(|p| p.map(|i| IntervalDayTime::new(i32::try_from(i % 2).unwrap(), 0)))
                    .collect::<IntervalDayTimeArray>(),
            ),
            DataType::Interval(IntervalUnit::MonthDayNano) => Arc::new(
                picks
                    .iter()
                    .map(|p| {
                        p.map(|i| IntervalMonthDayNano::new(0, i32::try_from(i % 3).unwrap(), 5))
                    })
                    .collect::<IntervalMonthDayNanoArray>(),
            ),
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
                let base: Int64Array = picks
                    .iter()
                    .map(|p| p.map(|i| i64::try_from(i).unwrap()))
                    .collect();
                arrow_cast::cast(&base, dt).unwrap()
            }
            other => as_ints(other),
        }
    }

    /// A float column (`Float64` for any type but `Float16` and `Float32`) over an
    /// alphabet holding signed zero, NaN payloads of both signs, integral values, and
    /// values past the width's exact-integer range.
    fn float_column(dt: &DataType, picks: &[Option<usize>]) -> ArrayRef {
        match dt {
            DataType::Float32 => {
                let alphabet = [
                    0.0,
                    -0.0,
                    1.0,
                    0.1,
                    f32::NAN,
                    f32::from_bits(0xffc0_0001),
                    16_777_216.0,
                    f32::INFINITY,
                ];
                Arc::new(
                    picks
                        .iter()
                        .map(|p| p.map(|i| alphabet[i]))
                        .collect::<Float32Array>(),
                )
            }
            DataType::Float16 => {
                let alphabet = [
                    0x0000, 0x8000, 0x3c00, 0x2e66, 0x7e00, 0xfe01, 0x7bff, 0xfc00,
                ]
                .map(f16::from_bits);
                Arc::new(
                    picks
                        .iter()
                        .map(|p| p.map(|i| alphabet[i]))
                        .collect::<Float16Array>(),
                )
            }
            _ => {
                let alphabet = [
                    0.0,
                    -0.0,
                    1.0,
                    0.1,
                    f64::NAN,
                    f64::from_bits(0xfff8_0000_0000_0001),
                    9_007_199_254_740_992.0,
                    9_007_199_254_740_994.0,
                ];
                Arc::new(
                    picks
                        .iter()
                        .map(|p| p.map(|i| alphabet[i]))
                        .collect::<Float64Array>(),
                )
            }
        }
    }

    /// Every type the row diff hashes, once each: each pairs with itself.
    fn hashable_types() -> Vec<DataType> {
        let utc = Some("UTC".into());
        let mut types = vec![
            DataType::Null,
            DataType::Boolean,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float16,
            DataType::Float32,
            DataType::Float64,
            DataType::Decimal32(9, 2),
            DataType::Decimal64(18, 3),
            DataType::Decimal128(20, 4),
            DataType::Decimal256(40, 1),
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Utf8View,
            DataType::Binary,
            DataType::LargeBinary,
            DataType::BinaryView,
            DataType::FixedSizeBinary(3),
            DataType::Date32,
            DataType::Date64,
            DataType::Time32(TimeUnit::Second),
            DataType::Time32(TimeUnit::Millisecond),
            DataType::Time64(TimeUnit::Microsecond),
            DataType::Time64(TimeUnit::Nanosecond),
            DataType::Interval(IntervalUnit::YearMonth),
            DataType::Interval(IntervalUnit::DayTime),
            DataType::Interval(IntervalUnit::MonthDayNano),
        ];
        for unit in [
            TimeUnit::Second,
            TimeUnit::Millisecond,
            TimeUnit::Microsecond,
            TimeUnit::Nanosecond,
        ] {
            types.push(DataType::Timestamp(unit, None));
            types.push(DataType::Timestamp(unit, utc.clone()));
            types.push(DataType::Duration(unit));
        }
        types
    }

    /// `dt`'s column over `picks`, dictionary-encoded when `dictionary` and arrow
    /// can encode the type.
    fn encoded(dt: &DataType, picks: &[Option<usize>], dictionary: bool) -> ArrayRef {
        let plain = column(dt, picks);
        let target = DataType::Dictionary(Box::new(DataType::Int32), Box::new(dt.clone()));
        if dictionary && let Ok(dict) = arrow_cast::cast(&plain, &target) {
            return dict;
        }
        plain
    }

    fn picks(rng: &mut Rng, len: usize) -> Vec<Option<usize>> {
        (0..len)
            .map(|_| (rng.below(5) != 0).then(|| rng.below(ALPHABET)))
            .collect()
    }

    fn batch(array: ArrayRef) -> RecordBatch {
        let field = Field::new("v", array.data_type().clone(), true);
        RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![array]).unwrap()
    }

    /// The arm `plan_columns` picks for one random pair of `left_type` and
    /// `right_type` columns, the mask that arm gives over a random pairing, and
    /// the mask the per-cell arm gives over the same pairing.
    fn both_masks(
        rng: &mut Rng,
        hasher: &RowHasher,
        left_type: &DataType,
        right_type: &DataType,
    ) -> (CellCompare, BooleanBuffer, BooleanBuffer) {
        let (left_len, right_len) = (1 + rng.below(40), 1 + rng.below(40));
        let left = encoded(left_type, &picks(rng, left_len), rng.below(2) == 0);
        let right = encoded(right_type, &picks(rng, right_len), rng.below(2) == 0);
        let mut plans = plan_columns(&[batch(left)], &[batch(right)], &[0], &["v".into()]).unwrap();
        let plan = plans.pop().unwrap();
        let lo = rng.below(left_len);
        let right_rows: UInt32Array = (lo..left_len)
            .map(|_| (rng.below(8) != 0).then(|| u32::try_from(rng.below(right_len)).unwrap()))
            .collect();
        let dispatched = changed_mask(&plan, hasher, lo, &right_rows).unwrap();
        let arm = plan.compare;
        let per_cell = ColumnPlan {
            compare: CellCompare::PerCell,
            ..plan
        };
        let reference = changed_mask(&per_cell, hasher, lo, &right_rows).unwrap();
        (arm, dispatched, reference)
    }

    #[test]
    fn kernel_mask_equals_the_per_cell_decision_for_every_hashable_type() {
        let hasher = RowHasher::new().unwrap();
        for dt in hashable_types() {
            let (mut set, mut unset) = (0, 0);
            for seed in 0..300 {
                let mut rng = Rng(seed);
                let (arm, mask, reference) = both_masks(&mut rng, &hasher, &dt, &dt);
                assert_eq!(arm, CellCompare::Kernel, "{dt}");
                assert_eq!(mask, reference, "{dt}, seed {seed}");
                set += mask.count_set_bits();
                unset += mask.len() - mask.count_set_bits();
            }
            // A `Null` column is all null on both sides, so it never changes.
            let changes = dt != DataType::Null;
            assert!(
                (set > 0) == changes && unset > 0,
                "{dt}: {set} set, {unset} unset"
            );
        }
    }

    #[test]
    fn every_type_pair_mask_equals_the_per_cell_decision() {
        let hasher = RowHasher::new().unwrap();
        let types = hashable_types();
        let (mut saw_type_change, mut saw_per_cell) = (false, false);
        for left in &types {
            for right in types.iter().filter(|&right| right != left) {
                let mut set = 0;
                for seed in 0..40 {
                    let mut rng = Rng(seed);
                    let (arm, mask, reference) = both_masks(&mut rng, &hasher, left, right);
                    assert_ne!(arm, CellCompare::Kernel, "{left} vs {right}");
                    assert_eq!(mask, reference, "{left} vs {right}, seed {seed}");
                    set += mask.count_set_bits();
                    saw_type_change |= arm == CellCompare::TypeChange;
                    saw_per_cell |= arm == CellCompare::PerCell;
                }
                assert!(set > 0, "{left} vs {right} never changed");
            }
        }
        assert!(saw_type_change && saw_per_cell);
    }

    #[test]
    fn kernel_accepts_only_identical_listed_types() {
        let dict = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        assert!(!kernel_comparable(&dict, &dict));
        assert!(!kernel_comparable(&DataType::Int32, &DataType::Int64));
        assert!(kernel_comparable(&DataType::Int64, &DataType::Int64));
    }

    #[test]
    fn kernel_folds_signed_zero_and_nan_payloads() {
        let hasher = RowHasher::new().unwrap();
        let left: ArrayRef = Arc::new(Float32Array::from(vec![-0.0, f32::NAN, 1.5, 2.0]));
        let right: ArrayRef = Arc::new(Float32Array::from(vec![
            0.0,
            f32::from_bits(0xffc0_0001),
            1.5,
            3.0,
        ]));
        let mut plans = plan_columns(&[batch(left)], &[batch(right)], &[0], &["v".into()]).unwrap();
        let rows = UInt32Array::from(vec![0, 1, 2, 3]);
        let plan = plans.pop().unwrap();
        assert_eq!(plan.compare, CellCompare::Kernel);
        let mask = changed_mask(&plan, &hasher, 0, &rows).unwrap();
        assert_eq!(mask, BooleanBuffer::from(vec![false, false, false, true]));
    }
}
