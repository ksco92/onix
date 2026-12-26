//! The `diff_tables` entry point and its result objects.
//!
//! `diff_tables` accepts any Arrow `PyCapsule`-interface object (pyarrow,
//! polars, `DuckDB`), imports it with no Python round trip, and diffs
//! schema and keyed rows with [`onix_arrow`]. `pyarrow` is optional: only
//! [`ArrowTable::to_pyarrow`] needs it, raising `ImportError` naming the
//! extra when absent. Every result exports `__arrow_c_stream__`.

use std::fs::File;
use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchReader, StructArray};
use arrow_schema::{Field, FieldRef, SchemaRef};
use pyo3::exceptions::{PyImportError, PyModuleNotFoundError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyList, PyString};
use pyo3_arrow::ffi::{ArrayIterator, ArrayReader, to_schema_pycapsule, to_stream_pycapsule};
use pyo3_arrow::input::AnyRecordBatch;

use onix_arrow::{
    MAX_THREADS, MemoryInput, SchemaChange, TableDiff as CoreTableDiff, TableDiffError,
    TableDiffOptions, TableInput, diff_tables as core_diff_tables, spool,
};

/// A record batch reader over one imported input, with its schema attached.
type ImportedReader = RecordBatchIterator<Box<dyn RecordBatchReader + Send>>;

/// One diff input, spooled to an anonymous [`onix_arrow::spool`] IPC file so
/// the core's multi-pass row diff can re-read it (that module owns the
/// temp-file posture). Each input is imported and fully drained before the
/// next, so two one-shot Python streams are never open at once.
struct SpooledInput {
    file: File,
    schema: SchemaRef,
}

impl TableInput for SpooledInput {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn open(&self) -> Result<Box<dyn RecordBatchReader + Send>, TableDiffError> {
        Ok(Box::new(spool::reopen(&self.file)?))
    }
}

/// Imports one Python Arrow input and spools every batch to an anonymous
/// temporary IPC stream file, draining and closing its (possibly one-shot)
/// source before returning.
fn spool_input(obj: &Bound<'_, PyAny>) -> PyResult<SpooledInput> {
    let reader = import_reader(obj)?;
    let schema = reader.schema();

    let (file, mut writer) = spool::open(&schema).map_err(|e| map_table_error(&e))?;
    for batch in reader {
        let batch = batch.map_err(|e| PyValueError::new_err(e.to_string()))?;
        writer
            .write(&batch)
            .map_err(|e| map_table_error(&spool::error("write table data to", &e)))?;
    }
    writer
        .finish()
        .map_err(|e| map_table_error(&spool::error("finish writing", &e)))?;

    Ok(SpooledInput { file, schema })
}

/// One imported diff input: already-resident batches stay in memory zero-copy,
/// while one-shot streams spool to an anonymous [`onix_arrow::spool`] IPC file.
enum DiffInput {
    Memory(MemoryInput),
    Spooled(SpooledInput),
}

impl TableInput for DiffInput {
    fn schema(&self) -> SchemaRef {
        match self {
            Self::Memory(input) => input.schema(),
            Self::Spooled(input) => input.schema(),
        }
    }

    fn open(&self) -> Result<Box<dyn RecordBatchReader + Send>, TableDiffError> {
        match self {
            Self::Memory(input) => input.open(),
            Self::Spooled(input) => input.open(),
        }
    }

    fn resident_batches(&self) -> Option<&[RecordBatch]> {
        match self {
            Self::Memory(input) => input.resident_batches(),
            Self::Spooled(_) => None,
        }
    }
}

/// Returns `true` only for known already-resident table or batch containers;
/// unknown classes and one-shot streams return `false` and spool to disk.
fn is_resident_table(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let ty = obj.get_type();
    let module = ty.module()?;
    let qualname = ty.qualname()?;
    Ok(matches!(
        (
            module.to_string_lossy().as_ref(),
            qualname.to_string_lossy().as_ref(),
        ),
        ("pyarrow.lib", "Table" | "RecordBatch")
            | (
                "polars.dataframe.frame" | "pandas" | "pandas.core.frame",
                "DataFrame"
            )
    ))
}

/// Imports one Python Arrow input without spooling when it is already resident
/// in memory, or spools one-shot streams to a temporary IPC file.
fn import_input(obj: &Bound<'_, PyAny>) -> PyResult<DiffInput> {
    if let Ok(table) = obj.cast::<ArrowTable>() {
        let batch = table.get().batch.clone();
        return Ok(DiffInput::Memory(MemoryInput::new(
            batch.schema(),
            vec![batch],
        )));
    }
    let is_array_only = !obj.hasattr("__arrow_c_stream__")? && obj.hasattr("__arrow_c_array__")?;
    if is_array_only || is_resident_table(obj)? {
        let reader = import_reader(obj)?;
        let schema = reader.schema();
        let batches = reader
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        return Ok(DiffInput::Memory(MemoryInput::new(schema, batches)));
    }
    Ok(DiffInput::Spooled(spool_input(obj)?))
}

/// Diffs two Arrow tables.
///
/// `left` and `right` are any objects implementing the Arrow `PyCapsule`
/// interface. `key` is the list of primary-key column names; it is required
/// and must be non-empty, and every key column must exist on both sides.
/// `threads` sets the number of worker threads the row diff uses; `None` (the
/// default) uses the machine's available parallelism, `1` runs
/// single-threaded, and a value below 1 or above 1024 (`MAX_THREADS` in the
/// `onix-arrow` crate of the onix repository) is a `ValueError`. The diff runs
/// single-threaded (ignoring `threads`) only when both sides stay under 50,000
/// rows and under 64 MB of decoded data; either bound reached first uses the
/// requested threads. The output is identical at any thread count. The result
/// is a `TableDiff`.
#[pyfunction]
#[pyo3(signature = (left, right, *, key, threads=None))]
pub(crate) fn diff_tables(
    py: Python<'_>,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    key: &Bound<'_, PyAny>,
    threads: Option<i64>,
) -> PyResult<TableDiff> {
    let key = extract_key(key)?;
    let threads = resolve_threads(threads)?;
    // Import and drop recurse natively before the schema's depth is known, so
    // the worker is unconditional and sized for the ceiling.
    let left = left.clone().unbind();
    let right = right.clone().unbind();

    crate::guard::run_on_worker(py, crate::guard::MAX_DEPTH_CEILING, move || {
        let (left_input, right_input) = Python::attach(|py| -> PyResult<_> {
            let left_input = import_input(left.bind(py))?;
            drop(left);
            let right_input = import_input(right.bind(py))?;
            drop(right);
            Ok((left_input, right_input))
        })?;

        let mut options = TableDiffOptions::new(key);
        if let Some(threads) = threads {
            options = options
                .with_threads(threads)
                .map_err(|e| Python::attach(|_| map_table_error(&e)))?;
        }
        let core = core_diff_tables(&left_input, &right_input, &options)
            .map_err(|e| Python::attach(|_| map_table_error(&e)))?;
        drop((left_input, right_input));
        let schema_batch = core
            .schema_record_batch()
            .map_err(|e| Python::attach(|_| PyValueError::new_err(e.to_string())))?;

        Ok(TableDiff { core, schema_batch })
    })?
}

/// Turns the Python `threads` argument into an optional thread count: `None`
/// keeps the [`TableDiffOptions`] default (available parallelism), a value from
/// 1 to [`MAX_THREADS`] sets the worker count, and anything else is a
/// `ValueError` raised here — before the inputs are imported or any thread is
/// spawned — so an enormous value cannot allocate or spawn first.
fn resolve_threads(threads: Option<i64>) -> PyResult<Option<NonZeroUsize>> {
    match threads {
        None => Ok(None),
        Some(n) if n < 1 => Err(PyValueError::new_err(format!(
            "threads must be a positive integer (or None for the default), got {n}"
        ))),
        Some(n) => {
            let over_ceiling =
                || PyValueError::new_err(format!("threads must not exceed {MAX_THREADS}, got {n}"));
            let count = usize::try_from(n).map_err(|_| over_ceiling())?;
            if count > MAX_THREADS {
                return Err(over_ceiling());
            }
            Ok(NonZeroUsize::new(count))
        }
    }
}

/// Extracts the key column list, rejecting a bare string (which would
/// otherwise be silently read as a list of one-character column names).
fn extract_key(key: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if key.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "key must be a list of column names, e.g. key=[\"id\"], not a single string",
        ));
    }

    key.extract()
}

/// Imports one input into a record batch reader, or raises a `TypeError`
/// naming the protocol if the object implements neither Arrow capsule method.
fn import_reader(obj: &Bound<'_, PyAny>) -> PyResult<ImportedReader> {
    let any = if obj.hasattr("__arrow_c_stream__")? {
        AnyRecordBatch::Stream(obj.extract()?)
    } else if obj.hasattr("__arrow_c_array__")? {
        AnyRecordBatch::RecordBatch(obj.extract()?)
    } else {
        return Err(PyTypeError::new_err(format!(
            "diff_tables input of type '{}' does not implement the Arrow PyCapsule interface; \
             it must provide __arrow_c_stream__ (a pyarrow Table or RecordBatchReader, a polars \
             DataFrame, a DuckDB relation) or __arrow_c_array__ (a pyarrow RecordBatch or \
             StructArray)",
            obj.get_type().name()?
        )));
    };

    let schema = any.schema()?;
    let reader = any.into_reader()?;

    Ok(RecordBatchIterator::new(reader, schema))
}

/// Maps an [`onix_arrow`] error to the Python exception a caller sees.
fn map_table_error(error: &TableDiffError) -> PyErr {
    let message = error.to_string();
    match error {
        TableDiffError::MaxDepthExceeded { .. } => crate::errors::MaxDepthError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// The result of `diff_tables`: the schema diff and the row-level members
/// (`rows_added`, `rows_removed`, `cells_changed`, `duplicate_keys`).
#[pyclass(module = "deepdiff_rs", name = "TableDiff", frozen)]
pub(crate) struct TableDiff {
    core: CoreTableDiff,
    /// The `schema_arrow` batch, built once.
    schema_batch: RecordBatch,
}

#[pymethods]
impl TableDiff {
    /// The schema changes as a list of dicts, one per changed column, each
    /// with `column`, `change` (`added`/`removed`/`type_changed`),
    /// `left_type`, `right_type`, `left_nullable`, `right_nullable`. The type
    /// and nullability fields are `None` on the side a column is absent from.
    #[getter]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let rows = self
            .core
            .schema()
            .iter()
            .map(|change| schema_change_dict(py, change))
            .collect::<PyResult<Vec<_>>>()?;

        PyList::new(py, rows)
    }

    /// The schema diff as an Arrow-exportable table: it implements
    /// `__arrow_c_stream__` and offers `ArrowTable.to_pyarrow`.
    #[getter]
    fn schema_arrow(&self) -> ArrowTable {
        ArrowTable::new(self.schema_batch.clone())
    }

    /// Counts of each kind of change: the schema counts (`columns_added`,
    /// `columns_removed`, `columns_type_changed`), the row counts
    /// (`rows_added`, `rows_removed`, `rows_changed`, `duplicate_keys`,
    /// `null_keys`), and `cells_changed` (the total number of changed cells).
    /// Duplicate keys are reported separately and excluded from the
    /// added/removed/changed row counts; `null_keys` is an informational count
    /// of distinct keys with a null component.
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let summary = self.core.summary();
        let dict = PyDict::new(py);
        dict.set_item("columns_added", summary.columns_added)?;
        dict.set_item("columns_removed", summary.columns_removed)?;
        dict.set_item("columns_type_changed", summary.columns_type_changed)?;
        dict.set_item("rows_added", summary.rows_added)?;
        dict.set_item("rows_removed", summary.rows_removed)?;
        dict.set_item("rows_changed", summary.rows_changed)?;
        dict.set_item("duplicate_keys", summary.duplicate_keys)?;
        dict.set_item("null_keys", summary.null_keys)?;
        dict.set_item("cells_changed", summary.cells_changed)?;

        Ok(dict)
    }

    /// The full diff as a JSON string: the schema diff, the summary, and
    /// `rows_added`, `rows_removed`, `cells_changed`, and `duplicate_keys`
    /// (each an array of one JSON object per row, keyed by column name, with a
    /// null cell as JSON `null`). Raises `ValueError` naming the count and the
    /// cap if those four members would together embed more than `deepdiff_rs`'s
    /// row cap of 10,000 rows (README, Known limitations, in the onix
    /// repository) — use `rows_added()`, `rows_removed()`, `cells_changed()`,
    /// or `duplicate_keys()` (each an `ArrowTable`: `to_pyarrow()` or
    /// `__arrow_c_stream__`) for a diff this large.
    fn to_json(&self) -> PyResult<String> {
        self.core.to_json().map_err(|e| map_table_error(&e))
    }

    /// Rows present only on the right (added), in the right table's schema and
    /// excluding duplicate keys.
    fn rows_added(&self) -> ArrowTable {
        ArrowTable::new(self.core.rows_added())
    }

    /// Rows present only on the left (removed), in the left table's schema and
    /// excluding duplicate keys.
    fn rows_removed(&self) -> ArrowTable {
        ArrowTable::new(self.core.rows_removed())
    }

    /// Per-cell changes for rows present on both sides with differing non-key
    /// values: the key columns, then `column`, `old_value`, `new_value`
    /// (canonical string renderings, null for a null cell), and `change`
    /// (`value_changed`, `type_changed`, `became_null`, or `became_non_null`).
    /// One row per changed cell, ordered by the canonical string rendering of
    /// the key columns, then left-schema column order.
    fn cells_changed(&self) -> ArrowTable {
        ArrowTable::new(self.core.cells_changed())
    }

    /// Keys appearing more than once on either side: the key columns, then
    /// `left_count` and `right_count`.
    fn duplicate_keys(&self) -> ArrowTable {
        ArrowTable::new(self.core.duplicate_keys())
    }

    fn __repr__(&self) -> String {
        let summary = self.core.summary();

        format!(
            "TableDiff(columns_added={}, columns_removed={}, columns_type_changed={}, \
             rows_added={}, rows_removed={}, rows_changed={}, duplicate_keys={})",
            summary.columns_added,
            summary.columns_removed,
            summary.columns_type_changed,
            summary.rows_added,
            summary.rows_removed,
            summary.rows_changed,
            summary.duplicate_keys,
        )
    }
}

/// Renders one [`SchemaChange`] as a Python dict.
fn schema_change_dict<'py>(py: Python<'py>, change: &SchemaChange) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("column", &change.column)?;
    dict.set_item("change", change.change.as_str())?;
    dict.set_item("left_type", &change.left_type)?;
    dict.set_item("right_type", &change.right_type)?;
    dict.set_item("left_nullable", change.left_nullable)?;
    dict.set_item("right_nullable", change.right_nullable)?;

    Ok(dict)
}

/// An Arrow record batch exposed to Python through the Arrow `PyCapsule`
/// interface. Every table-shaped result of a diff is one of these, so
/// pyarrow, polars, and pandas can all consume it. pandas needs pyarrow
/// installed. `ArrowTable.to_pyarrow` is a convenience for when pyarrow is
/// present.
#[pyclass(module = "deepdiff_rs", name = "ArrowTable", frozen)]
pub(crate) struct ArrowTable {
    batch: RecordBatch,
}

impl ArrowTable {
    /// Wraps a record batch. Not exposed to Python; the diff builds these.
    fn new(batch: RecordBatch) -> Self {
        Self { batch }
    }
}

#[pymethods]
impl ArrowTable {
    /// Exports this table as an Arrow C stream (one record batch) in a
    /// `PyCapsule`, the standard zero-copy hand-off pyarrow, polars, and
    /// pandas all understand.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let schema = self.batch.schema();
        let field: FieldRef = Arc::new(
            Field::new_struct("", schema.fields().clone(), false)
                .with_metadata(schema.metadata.clone()),
        );
        let array: ArrayRef = Arc::new(StructArray::from(self.batch.clone()));
        let reader: Box<dyn ArrayReader + Send> =
            Box::new(ArrayIterator::new(std::iter::once(Ok(array)), field));

        // A malformed `requested_schema` capsule (e.g. one carrying a zeroed
        // ArrowSchema) makes the arrow importer panic; catch it here and raise
        // a catchable `ValueError` instead of letting a `PanicException`
        // escape, matching the never-crash posture of the other entry points.
        let capsule = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            to_stream_pycapsule(py, reader, requested_schema)
        }))
        .map_err(|_| {
            PyValueError::new_err(
                "the requested_schema passed to __arrow_c_stream__ is not a valid Arrow C schema",
            )
        })?;

        Ok(capsule?)
    }

    /// Exports the schema of this table as an Arrow C schema in a `PyCapsule`.
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        Ok(to_schema_pycapsule(py, self.batch.schema_ref().as_ref())?)
    }

    /// This table as a `pyarrow.Table`.
    ///
    /// Requires pyarrow (`pip install deepdiff-rs[arrow]`); raises
    /// `ImportError` naming that extra if pyarrow is not installed.
    fn to_pyarrow<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let pyarrow = match py.import("pyarrow") {
            Ok(module) => module,
            // Only a ModuleNotFoundError gets the install hint; any other
            // import failure propagates with its own message.
            Err(error) if error.is_instance_of::<PyModuleNotFoundError>(py) => {
                let hint = PyImportError::new_err(
                    "pyarrow is required for to_pyarrow(); install it with \
                     'pip install deepdiff-rs[arrow]'. Consuming this result with polars needs \
                     no pyarrow at all; pandas needs pyarrow too, for its own reasons.",
                );
                hint.set_cause(py, Some(error));
                return Err(hint);
            }
            Err(error) => return Err(error),
        };

        pyarrow.getattr("table")?.call1((slf,))
    }

    /// The number of rows in this table.
    fn __len__(&self) -> usize {
        self.batch.num_rows()
    }

    fn __repr__(&self) -> String {
        format!(
            "ArrowTable({} rows x {} columns)",
            self.batch.num_rows(),
            self.batch.num_columns(),
        )
    }
}
