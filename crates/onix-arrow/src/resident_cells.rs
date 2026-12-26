//! Zero-spill parallel cell comparison and rendering for resident tables.
//!
//! Compares value columns directly against in-memory batches via compact
//! `(batch, row)` pairs without copying or casting full tables, constructing
//! at most one active `SideRenderer` per side per worker and feeding
//! `cell_reorder::reorder_output`.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    ArrowPrimitiveType, Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type,
    Decimal256Type, DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType,
    DurationSecondType, Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, IntervalDayTimeType, IntervalMonthDayNanoType, IntervalYearMonthType,
    Time32MillisecondType, Time32SecondType, Time64MicrosecondType, Time64NanosecondType,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_cast::display::FormatOptions;
use arrow_schema::{DataType, IntervalUnit, TimeUnit};

use crate::cell_reorder::{CellColumnBuilders, CellColumns, Reorder, WorkerCells, reorder_output};
use crate::error::{Side, TableDiffError};
use crate::resident::{SideLayout, take_resident_rows};
use crate::row_diff::{
    CHANGE_BECAME_NON_NULL, CHANGE_BECAME_NULL, CHANGE_TYPE, CHANGE_VALUE, CellDiff,
    CollectedCells, RowHasher, SideRenderer, canonical_f64, cell_hash, cell_is_null,
    cells_changed_schema, check_distinct_renderings, column_rank_order, common_render_type,
    indices_schema, integer_value, is_type_change, join_results, kernel_comparable, read_error,
    render_key_arrays, render_side,
};

#[cfg(test)]
thread_local! {
    static CELL_RESIDENT_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CELL_RESIDENT_DIRECT_COLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn cell_resident_passes() -> usize {
    CELL_RESIDENT_PASSES.with(std::cell::Cell::get)
}

#[cfg(test)]
fn cell_resident_direct_cols() -> usize {
    CELL_RESIDENT_DIRECT_COLS.with(std::cell::Cell::get)
}

#[derive(Clone, Copy)]
struct RowPair {
    left_batch: u32,
    left_row: u32,
    right_batch: u32,
    right_row: u32,
}

#[derive(Clone, Copy)]
enum ResidentCompare {
    Direct,
    PerCell,
}

struct ResidentColumnPlan {
    column_rank: usize,
    name: String,
    left_arrays: Vec<ArrayRef>,
    right_arrays: Vec<ArrayRef>,
    left_render: Vec<ArrayRef>,
    right_render: Vec<ArrayRef>,
    left_suffix: String,
    right_suffix: String,
    common_render: Option<DataType>,
    is_type_change: bool,
    compare: ResidentCompare,
}

/// Zero-copy timezone strip for aware timestamps, sharing the underlying buffer.
fn strip_timestamp_tz(array: &ArrayRef, unit: TimeUnit) -> ArrayRef {
    match unit {
        TimeUnit::Second => Arc::new(
            array
                .as_primitive::<TimestampSecondType>()
                .clone()
                .with_timezone_opt(None::<Arc<str>>),
        ),
        TimeUnit::Millisecond => Arc::new(
            array
                .as_primitive::<TimestampMillisecondType>()
                .clone()
                .with_timezone_opt(None::<Arc<str>>),
        ),
        TimeUnit::Microsecond => Arc::new(
            array
                .as_primitive::<TimestampMicrosecondType>()
                .clone()
                .with_timezone_opt(None::<Arc<str>>),
        ),
        TimeUnit::Nanosecond => Arc::new(
            array
                .as_primitive::<TimestampNanosecondType>()
                .clone()
                .with_timezone_opt(None::<Arc<str>>),
        ),
    }
}

fn leaf_type(mut dt: &DataType) -> &DataType {
    while let DataType::Dictionary(_, value) = dt {
        dt = value;
    }
    dt
}

fn peel_dict_values(mut array: &ArrayRef) -> &ArrayRef {
    while matches!(array.data_type(), DataType::Dictionary(..)) {
        array = array.as_any_dictionary().values();
    }
    array
}

/// Resolves one cell to its non-dictionary `(values, index)` in `O(1)` memory
/// without decoding the column; returns `None` when any layer is null.
fn resolve_cell(mut array: &ArrayRef, mut row: usize) -> Option<(&ArrayRef, usize)> {
    loop {
        if cell_is_null(array, row) {
            return None;
        }
        if !matches!(array.data_type(), DataType::Dictionary(..)) {
            return Some((array, row));
        }
        let dict = array.as_any_dictionary();
        let values = dict.values();
        let idx = integer_value(dict.keys(), row)
            .and_then(|k| usize::try_from(k).ok())
            .filter(|&i| i < values.len())?;
        array = values;
        row = idx;
    }
}

struct SideColumnViews {
    arrays: Vec<ArrayRef>,
    render: Vec<ArrayRef>,
    suffix: String,
}

fn build_side_views(batches: &[RecordBatch], col_idx: usize, has_common: bool) -> SideColumnViews {
    let dt = leaf_type(batches[0].column(col_idx).data_type());
    let suffix = if has_common {
        String::new()
    } else {
        match dt {
            DataType::Timestamp(_, Some(zone)) => format!("[{zone}]"),
            DataType::Interval(unit) => format!("[{unit:?}]"),
            _ => String::new(),
        }
    };
    let arrays: Vec<ArrayRef> = batches.iter().map(|b| b.column(col_idx).clone()).collect();
    let render = arrays
        .iter()
        .map(|a| {
            let leaf = peel_dict_values(a);
            if !has_common && let DataType::Timestamp(unit, Some(_)) = leaf.data_type() {
                strip_timestamp_tz(leaf, *unit)
            } else {
                leaf.clone()
            }
        })
        .collect();
    SideColumnViews {
        arrays,
        render,
        suffix,
    }
}

fn plan_resident_columns(
    left: &SideLayout,
    right: &SideLayout,
    ctx: &CellDiff<'_>,
    order: &[usize],
) -> Vec<ResidentColumnPlan> {
    let mut plans = Vec::with_capacity(order.len());
    for (column_rank, &j) in order.iter().enumerate() {
        let left_col = ctx.left_columns.value[j];
        let right_col = ctx.right_columns.value[j];
        let raw_left_dt = left.batches[0].column(left_col).data_type();
        let raw_right_dt = right.batches[0].column(right_col).data_type();
        let left_dt = leaf_type(raw_left_dt);
        let right_dt = leaf_type(raw_right_dt);
        let type_change = is_type_change(left_dt, right_dt);
        let compare = if kernel_comparable(raw_left_dt, raw_right_dt) {
            #[cfg(test)]
            CELL_RESIDENT_DIRECT_COLS.with(|count| count.set(count.get() + 1));
            ResidentCompare::Direct
        } else {
            ResidentCompare::PerCell
        };
        let common_render = common_render_type(left_dt, right_dt);
        let has_common = common_render.is_some();
        let left_views = build_side_views(&left.batches, left_col, has_common);
        let right_views = build_side_views(&right.batches, right_col, has_common);
        plans.push(ResidentColumnPlan {
            column_rank,
            name: ctx.common_values[j].clone(),
            left_arrays: left_views.arrays,
            right_arrays: right_views.arrays,
            left_render: left_views.render,
            right_render: right_views.render,
            left_suffix: left_views.suffix,
            right_suffix: right_views.suffix,
            common_render,
            is_type_change: type_change,
            compare,
        });
    }
    plans
}

struct EmitScratch {
    gidx: Vec<u32>,
    crank: Vec<u32>,
    builders: CellColumnBuilders,
    old_buf: String,
    new_buf: String,
}

impl EmitScratch {
    fn with_capacity(rows: usize) -> Self {
        Self {
            gidx: Vec::with_capacity(rows),
            crank: Vec::with_capacity(rows),
            builders: CellColumnBuilders::with_capacity(rows),
            old_buf: String::new(),
            new_buf: String::new(),
        }
    }
}

/// Per-worker single-slot batch renderer cache (at most one active formatter
/// per side), avoiding `O(workers * columns * num_batches)` setup on tables
/// with many small batches.
struct LazyRenderers<'a> {
    plan: &'a ResidentColumnPlan,
    opts: &'a FormatOptions<'a>,
    left: Option<(u32, SideRenderer<'a>)>,
    right: Option<(u32, SideRenderer<'a>)>,
}

impl<'a> LazyRenderers<'a> {
    fn new(plan: &'a ResidentColumnPlan, opts: &'a FormatOptions<'a>) -> Self {
        Self {
            plan,
            opts,
            left: None,
            right: None,
        }
    }

    fn render_cell<'b>(
        &mut self,
        side: Side,
        cell: Option<(u32, usize)>,
        buf: &'b mut String,
    ) -> Result<Option<&'b str>, TableDiffError>
    where
        'a: 'b,
    {
        let Some((batch, row)) = cell else {
            return Ok(None);
        };
        let (arrays, suffix) = match side {
            Side::Left => (&self.plan.left_render, self.plan.left_suffix.as_str()),
            Side::Right => (&self.plan.right_render, self.plan.right_suffix.as_str()),
        };
        if let Some(target) = &self.plan.common_render {
            let single = arrays[batch as usize].slice(row, 1);
            let cast = arrow_cast::cast(&single, target).map_err(|e| read_error(&e))?;
            let renderer = SideRenderer::new(&cast, self.opts)?;
            buf.clear();
            renderer.render_into(0, &self.plan.name, buf)?;
            buf.push_str(suffix);
            return Ok(Some(buf.as_str()));
        }
        let slot = match side {
            Side::Left => &mut self.left,
            Side::Right => &mut self.right,
        };
        let renderer = if let Some((cached, _)) = slot
            && *cached == batch
            && let Some((_, r)) = slot.as_ref()
        {
            r
        } else {
            let fresh = SideRenderer::new(&arrays[batch as usize], self.opts)?;
            &slot.insert((batch, fresh)).1
        };
        render_side(false, renderer, row, &self.plan.name, suffix, buf)
    }
}

// `gidx` fits `u32` (checked in `diff_cells_resident`); `column_rank` indexes schema columns.
#[allow(clippy::cast_possible_truncation)]
fn push_changed_cell(
    renderers: &mut LazyRenderers<'_>,
    gidx: usize,
    left: Option<(u32, usize)>,
    right: Option<(u32, usize)>,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError> {
    let plan = renderers.plan;
    let change = if left.is_none() {
        CHANGE_BECAME_NON_NULL
    } else if right.is_none() {
        CHANGE_BECAME_NULL
    } else if plan.is_type_change {
        CHANGE_TYPE
    } else {
        CHANGE_VALUE
    };
    let old_opt = renderers.render_cell(Side::Left, left, &mut scratch.old_buf)?;
    let new_opt = renderers.render_cell(Side::Right, right, &mut scratch.new_buf)?;
    check_distinct_renderings(change, old_opt, new_opt, &plan.name)?;
    scratch.gidx.push(gidx as u32);
    scratch.crank.push(plan.column_rank as u32);
    scratch.builders.push(&plan.name, old_opt, new_opt, change);
    Ok(())
}

struct ColumnSlice<'a> {
    plan: &'a ResidentColumnPlan,
    pairs: &'a [RowPair],
    lo: usize,
    opts: &'a FormatOptions<'a>,
}

fn emit_direct_loop<F>(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
    values_equal: F,
) -> Result<(), TableDiffError>
where
    F: Fn(usize, usize, usize, usize) -> bool,
{
    let plan = slice.plan;
    let mut renderers = LazyRenderers::new(plan, slice.opts);
    let no_nulls = plan.left_arrays.iter().all(|a| a.null_count() == 0)
        && plan.right_arrays.iter().all(|a| a.null_count() == 0);
    if no_nulls {
        for (i, &p) in slice.pairs.iter().enumerate() {
            let (lr, rr) = (p.left_row as usize, p.right_row as usize);
            if !values_equal(p.left_batch as usize, lr, p.right_batch as usize, rr) {
                push_changed_cell(
                    &mut renderers,
                    slice.lo + i,
                    Some((p.left_batch, lr)),
                    Some((p.right_batch, rr)),
                    scratch,
                )?;
            }
        }
        return Ok(());
    }
    for (i, &p) in slice.pairs.iter().enumerate() {
        let (lb, lr) = (p.left_batch as usize, p.left_row as usize);
        let (rb, rr) = (p.right_batch as usize, p.right_row as usize);
        let ln = plan.left_arrays[lb].nulls().is_some_and(|n| n.is_null(lr));
        let rn = plan.right_arrays[rb].nulls().is_some_and(|n| n.is_null(rr));
        if (ln && rn) || (!ln && !rn && values_equal(lb, lr, rb, rr)) {
            continue;
        }
        push_changed_cell(
            &mut renderers,
            slice.lo + i,
            (!ln).then_some((p.left_batch, lr)),
            (!rn).then_some((p.right_batch, rr)),
            scratch,
        )?;
    }
    Ok(())
}

/// Compares one matching-type column directly without allocating per-batch vectors.
fn emit_by_index<'a, A, V: PartialEq>(
    slice: &ColumnSlice<'a>,
    scratch: &mut EmitScratch,
    cast: impl Fn(&'a ArrayRef) -> A,
    value: impl Fn(&A, usize) -> V,
) -> Result<(), TableDiffError> {
    let left = &slice.plan.left_arrays;
    let right = &slice.plan.right_arrays;
    if left.len() == 1 && right.len() == 1 {
        let (l0, r0) = (cast(&left[0]), cast(&right[0]));
        return emit_direct_loop(slice, scratch, |_, lr, _, rr| {
            value(&l0, lr) == value(&r0, rr)
        });
    }
    emit_direct_loop(slice, scratch, |lb, lr, rb, rr| {
        value(&cast(&left[lb]), lr) == value(&cast(&right[rb]), rr)
    })
}

fn emit_primitive<T: ArrowPrimitiveType>(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError>
where
    T::Native: PartialEq,
{
    emit_by_index(
        slice,
        scratch,
        |a| a.as_primitive::<T>().values().as_ref(),
        |s, r| s[r],
    )
}

fn emit_float<T: ArrowPrimitiveType>(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
    to_f64: impl Fn(T::Native) -> f64,
) -> Result<(), TableDiffError> {
    emit_by_index(
        slice,
        scratch,
        |a| a.as_primitive::<T>().values().as_ref(),
        |s, r| canonical_f64(to_f64(s[r])).to_bits(),
    )
}

fn emit_direct_temporal(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError> {
    match slice.plan.left_arrays[0].data_type() {
        DataType::Date32 => emit_primitive::<Date32Type>(slice, scratch),
        DataType::Date64 => emit_primitive::<Date64Type>(slice, scratch),
        DataType::Time32(TimeUnit::Second) => emit_primitive::<Time32SecondType>(slice, scratch),
        DataType::Time32(TimeUnit::Millisecond) => {
            emit_primitive::<Time32MillisecondType>(slice, scratch)
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            emit_primitive::<Time64MicrosecondType>(slice, scratch)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            emit_primitive::<Time64NanosecondType>(slice, scratch)
        }
        DataType::Duration(TimeUnit::Second) => {
            emit_primitive::<DurationSecondType>(slice, scratch)
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            emit_primitive::<DurationMillisecondType>(slice, scratch)
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            emit_primitive::<DurationMicrosecondType>(slice, scratch)
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            emit_primitive::<DurationNanosecondType>(slice, scratch)
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            emit_primitive::<TimestampSecondType>(slice, scratch)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            emit_primitive::<TimestampMillisecondType>(slice, scratch)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            emit_primitive::<TimestampMicrosecondType>(slice, scratch)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            emit_primitive::<TimestampNanosecondType>(slice, scratch)
        }
        DataType::Interval(IntervalUnit::YearMonth) => {
            emit_primitive::<IntervalYearMonthType>(slice, scratch)
        }
        DataType::Interval(IntervalUnit::DayTime) => {
            emit_primitive::<IntervalDayTimeType>(slice, scratch)
        }
        DataType::Interval(IntervalUnit::MonthDayNano) => {
            emit_primitive::<IntervalMonthDayNanoType>(slice, scratch)
        }
        other => unreachable!("unsupported direct temporal type {other:?}"),
    }
}

fn emit_direct_bytes(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError> {
    match slice.plan.left_arrays[0].data_type() {
        DataType::Utf8 => {
            emit_by_index(slice, scratch, AsArray::as_string::<i32>, |a, r| a.value(r))
        }
        DataType::LargeUtf8 => {
            emit_by_index(slice, scratch, AsArray::as_string::<i64>, |a, r| a.value(r))
        }
        DataType::Utf8View => {
            emit_by_index(slice, scratch, AsArray::as_string_view, |a, r| a.value(r))
        }
        DataType::Binary => {
            emit_by_index(slice, scratch, AsArray::as_binary::<i32>, |a, r| a.value(r))
        }
        DataType::LargeBinary => {
            emit_by_index(slice, scratch, AsArray::as_binary::<i64>, |a, r| a.value(r))
        }
        DataType::BinaryView => {
            emit_by_index(slice, scratch, AsArray::as_binary_view, |a, r| a.value(r))
        }
        DataType::FixedSizeBinary(_) => {
            emit_by_index(slice, scratch, AsArray::as_fixed_size_binary, |a, r| {
                a.value(r)
            })
        }
        other => unreachable!("unsupported direct bytes type {other:?}"),
    }
}

fn emit_direct_column(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError> {
    match slice.plan.left_arrays[0].data_type() {
        DataType::Null => Ok(()),
        DataType::Boolean => emit_by_index(slice, scratch, AsArray::as_boolean, |a, r| a.value(r)),
        DataType::Int8 => emit_primitive::<Int8Type>(slice, scratch),
        DataType::Int16 => emit_primitive::<Int16Type>(slice, scratch),
        DataType::Int32 => emit_primitive::<Int32Type>(slice, scratch),
        DataType::Int64 => emit_primitive::<Int64Type>(slice, scratch),
        DataType::UInt8 => emit_primitive::<UInt8Type>(slice, scratch),
        DataType::UInt16 => emit_primitive::<UInt16Type>(slice, scratch),
        DataType::UInt32 => emit_primitive::<UInt32Type>(slice, scratch),
        DataType::UInt64 => emit_primitive::<UInt64Type>(slice, scratch),
        DataType::Float16 => emit_float::<Float16Type>(
            slice,
            scratch,
            <Float16Type as ArrowPrimitiveType>::Native::to_f64,
        ),
        DataType::Float32 => emit_float::<Float32Type>(slice, scratch, f64::from),
        DataType::Float64 => emit_float::<Float64Type>(slice, scratch, |v| v),
        DataType::Decimal32(_, _) => emit_primitive::<Decimal32Type>(slice, scratch),
        DataType::Decimal64(_, _) => emit_primitive::<Decimal64Type>(slice, scratch),
        DataType::Decimal128(_, _) => emit_primitive::<Decimal128Type>(slice, scratch),
        DataType::Decimal256(_, _) => emit_primitive::<Decimal256Type>(slice, scratch),
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => emit_direct_bytes(slice, scratch),
        _ => emit_direct_temporal(slice, scratch),
    }
}

fn emit_per_cell_column(
    slice: &ColumnSlice<'_>,
    hasher: &RowHasher,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError> {
    let plan = slice.plan;
    let mut renderers = LazyRenderers::new(plan, slice.opts);
    for (i, &p) in slice.pairs.iter().enumerate() {
        let left = resolve_cell(
            &plan.left_arrays[p.left_batch as usize],
            p.left_row as usize,
        );
        let right = resolve_cell(
            &plan.right_arrays[p.right_batch as usize],
            p.right_row as usize,
        );
        if left.is_none() && right.is_none() {
            continue;
        }
        if let (Some((la, li)), Some((ra, ri))) = (left, right)
            && !plan.is_type_change
            && cell_hash(hasher, la, li)? == cell_hash(hasher, ra, ri)?
        {
            continue;
        }
        push_changed_cell(
            &mut renderers,
            slice.lo + i,
            left.map(|(_, idx)| (p.left_batch, idx)),
            right.map(|(_, idx)| (p.right_batch, idx)),
            scratch,
        )?;
    }
    Ok(())
}

fn emit_resident_range(
    plans: &[ResidentColumnPlan],
    pairs: &[RowPair],
    lo: usize,
    hasher: &RowHasher,
    opts: &FormatOptions<'_>,
) -> Result<WorkerCells, TableDiffError> {
    let mut scratch = EmitScratch::with_capacity(pairs.len());
    for plan in plans {
        let slice = ColumnSlice {
            plan,
            pairs,
            lo,
            opts,
        };
        match plan.compare {
            ResidentCompare::Direct => emit_direct_column(&slice, &mut scratch)?,
            ResidentCompare::PerCell => emit_per_cell_column(&slice, hasher, &mut scratch)?,
        }
    }
    Ok(scratch.builders.finish(scratch.gidx, scratch.crank))
}

fn collect_resident_cells(
    plans: &[ResidentColumnPlan],
    pairs: &[RowPair],
    hasher: &RowHasher,
    threads: usize,
) -> Result<CollectedCells, TableDiffError> {
    let workers = threads.min(pairs.len()).max(1);
    let chunk = pairs.len().div_ceil(workers);
    let opts = FormatOptions::default();
    let outcomes = std::thread::scope(|scope| -> Result<Vec<WorkerCells>, TableDiffError> {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let lo = w * chunk;
            let hi = ((w + 1) * chunk).min(pairs.len());
            if lo >= hi {
                continue;
            }
            let slice = &pairs[lo..hi];
            let opts = &opts;
            handles.push(scope.spawn(move || emit_resident_range(plans, slice, lo, hasher, opts)));
        }
        join_results(handles)
    })?;
    let mut chunks = Vec::with_capacity(outcomes.len());
    let mut cell_columns = CellColumns::with_capacity(outcomes.len());
    let mut total_cells = 0usize;
    for chunk in outcomes {
        if chunk.gidx.is_empty() {
            continue;
        }
        total_cells += chunk.gidx.len();
        chunks.push(cell_columns.push_chunk(chunk));
    }
    Ok(CollectedCells {
        chunks,
        cell_columns,
        total_cells,
    })
}

pub(crate) fn diff_cells_resident(
    left: &SideLayout,
    right: &SideLayout,
    ctx: &CellDiff<'_>,
    threads: usize,
    changed_ats: &[(u64, u64)],
) -> Result<RecordBatch, TableDiffError> {
    #[cfg(test)]
    CELL_RESIDENT_PASSES.with(|count| count.set(count.get() + 1));
    let out_schema = cells_changed_schema(ctx.left_schema, ctx.key);
    if changed_ats.is_empty() {
        return Ok(RecordBatch::new_empty(out_schema));
    }
    if u32::try_from(changed_ats.len()).is_err() {
        return Err(TableDiffError::TooManyChangedRows {
            rows: changed_ats.len(),
        });
    }
    let key_schema = indices_schema(ctx.left_schema, &ctx.left_columns.key);
    let left_ats: Vec<u64> = changed_ats.iter().map(|&(la, _)| la).collect();
    let left_keys = crate::pass!(
        "cell: materialize left keys (resident)",
        take_resident_rows(left, &key_schema, Some(&ctx.left_columns.key), &left_ats)?
    );
    drop(left_ats);
    let key_renders = crate::pass!(
        "cell: render sort keys",
        render_key_arrays(&left_keys, ctx.key.len(), threads)?
    );
    let order = column_rank_order(ctx.left_schema, ctx.common_values)?;
    let plans = plan_resident_columns(left, right, ctx, &order);
    let pairs: Vec<RowPair> = changed_ats
        .iter()
        .map(|&(la, ra)| {
            let (left_batch, left_row) = left.locate(la);
            let (right_batch, right_row) = right.locate(ra);
            RowPair {
                left_batch,
                left_row,
                right_batch,
                right_row,
            }
        })
        .collect();
    let collected = crate::pass!(
        "cell: compare and render (resident)",
        collect_resident_cells(&plans, &pairs, ctx.hasher, threads)?
    );
    drop(pairs);
    drop(plans);
    let reorder = Reorder {
        key_renders,
        chunks: collected.chunks,
        total_cells: collected.total_cells,
        cell_columns: collected.cell_columns,
        left_keys,
    };
    crate::pass!(
        "cell: sort and interleave",
        reorder_output(reorder, ctx.key_output_types, &out_schema, threads)
    )
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use arrow_array::types::{
        ArrowPrimitiveType, Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type,
        Decimal256Type, DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType,
        DurationSecondType, Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
        Int64Type, IntervalDayTime, IntervalDayTimeType, IntervalMonthDayNano,
        IntervalMonthDayNanoType, IntervalYearMonthType, Time32MillisecondType, Time32SecondType,
        Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
        TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type,
        UInt16Type, UInt32Type, UInt64Type,
    };
    use arrow_array::{
        ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeBinaryArray, Int64Array,
        LargeBinaryArray, LargeStringArray, NullArray, PrimitiveArray, RecordBatch, StringArray,
        StringViewArray,
    };
    use arrow_buffer::i256;
    use arrow_schema::{DataType, Field, Schema};

    use super::{cell_resident_direct_cols, cell_resident_passes};
    use crate::{MemoryInput, TableDiffOptions, diff_tables};

    fn prim<T: ArrowPrimitiveType>(vals: [Option<T::Native>; 4]) -> ArrayRef {
        Arc::new(vals.into_iter().collect::<PrimitiveArray<T>>())
    }

    fn decimal_columns(right: bool) -> Vec<(&'static str, ArrayRef)> {
        let d: i64 = i64::from(right);
        vec![
            (
                "d32",
                Arc::new(
                    PrimitiveArray::<Decimal32Type>::from(vec![
                        Some(100),
                        Some(200 + i32::from(right)),
                        None,
                        Some(400),
                    ])
                    .with_precision_and_scale(9, 2)
                    .unwrap(),
                ),
            ),
            (
                "d64",
                Arc::new(
                    PrimitiveArray::<Decimal64Type>::from(vec![
                        Some(100),
                        Some(200 + d),
                        None,
                        Some(400),
                    ])
                    .with_precision_and_scale(18, 2)
                    .unwrap(),
                ),
            ),
            (
                "d128",
                Arc::new(
                    PrimitiveArray::<Decimal128Type>::from(vec![
                        Some(100),
                        Some(200 + i128::from(right)),
                        None,
                        Some(400),
                    ])
                    .with_precision_and_scale(20, 2)
                    .unwrap(),
                ),
            ),
            (
                "d256",
                Arc::new(
                    PrimitiveArray::<Decimal256Type>::from(vec![
                        Some(i256::from_i128(100)),
                        Some(i256::from_i128(200 + i128::from(right))),
                        None,
                        Some(i256::from_i128(400)),
                    ])
                    .with_precision_and_scale(38, 2)
                    .unwrap(),
                ),
            ),
        ]
    }

    fn all_numeric_columns(right: bool) -> Vec<(&'static str, ArrayRef)> {
        let d: i64 = i64::from(right);
        let f16 = <Float16Type as ArrowPrimitiveType>::Native::from_f32;
        let mut cols: Vec<(&'static str, ArrayRef)> = vec![
            ("n", Arc::new(NullArray::new(4))),
            (
                "b",
                Arc::new(BooleanArray::from(vec![
                    Some(false),
                    Some(!right),
                    None,
                    Some(true),
                ])),
            ),
            (
                "i8",
                prim::<Int8Type>([Some(1), Some(2 + i8::from(right)), None, Some(4)]),
            ),
            (
                "i16",
                prim::<Int16Type>([Some(1), Some(2 + i16::from(right)), None, Some(4)]),
            ),
            (
                "i32",
                prim::<Int32Type>([Some(1), Some(2 + i32::from(right)), None, Some(4)]),
            ),
            (
                "i64",
                prim::<Int64Type>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "u8",
                prim::<UInt8Type>([Some(1), Some(2 + u8::from(right)), None, Some(4)]),
            ),
            (
                "u16",
                prim::<UInt16Type>([Some(1), Some(2 + u16::from(right)), None, Some(4)]),
            ),
            (
                "u32",
                prim::<UInt32Type>([Some(1), Some(2 + u32::from(right)), None, Some(4)]),
            ),
            (
                "u64",
                prim::<UInt64Type>([Some(1), Some(2 + u64::from(right)), None, Some(4)]),
            ),
            (
                "f16",
                prim::<Float16Type>([
                    Some(f16(f32::NAN)),
                    Some(f16(if right { 1.5 } else { -0.0 })),
                    Some(f16(if right { 0.0 } else { -0.0 })),
                    None,
                ]),
            ),
            (
                "f32",
                prim::<Float32Type>([
                    Some(f32::NAN),
                    Some(if right { 2.5 } else { 1.5 }),
                    Some(if right { 0.0 } else { -0.0 }),
                    None,
                ]),
            ),
            (
                "f64",
                prim::<Float64Type>([
                    Some(f64::NAN),
                    Some(if right { 2.5 } else { 1.5 }),
                    Some(if right { 0.0 } else { -0.0 }),
                    None,
                ]),
            ),
        ];
        cols.extend(decimal_columns(right));
        cols
    }

    fn all_bytes_columns(right: bool) -> Vec<(&'static str, ArrayRef)> {
        let s2 = if right { "bb" } else { "aa" };
        let b2: &[u8] = if right { b"bb" } else { b"aa" };
        let strs = vec![Some("a"), Some(s2), None, Some("d")];
        let bins = vec![Some(b"a".as_slice()), Some(b2), None, Some(b"d")];
        vec![
            ("s", Arc::new(StringArray::from(strs.clone()))),
            ("ls", Arc::new(LargeStringArray::from(strs.clone()))),
            ("sv", Arc::new(StringViewArray::from(strs))),
            ("bin", Arc::new(BinaryArray::from(bins.clone()))),
            ("lbin", Arc::new(LargeBinaryArray::from(bins.clone()))),
            ("bview", Arc::new(BinaryViewArray::from(bins))),
            (
                "fsb",
                Arc::new(
                    FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                        vec![Some(b"aa".as_slice()), Some(b2), None, Some(b"dd")].into_iter(),
                        2,
                    )
                    .unwrap(),
                ),
            ),
        ]
    }

    fn aware_timestamp_columns(right: bool) -> Vec<(&'static str, ArrayRef)> {
        let d: i64 = i64::from(right);
        let vals = vec![Some(1), Some(2 + d), None, Some(4)];
        vec![
            (
                "tzs",
                Arc::new(
                    PrimitiveArray::<TimestampSecondType>::from(vals.clone()).with_timezone("UTC"),
                ),
            ),
            (
                "tzm",
                Arc::new(
                    PrimitiveArray::<TimestampMillisecondType>::from(vals.clone())
                        .with_timezone("UTC"),
                ),
            ),
            (
                "tzu",
                Arc::new(
                    PrimitiveArray::<TimestampMicrosecondType>::from(vals.clone())
                        .with_timezone("UTC"),
                ),
            ),
            (
                "tzn",
                Arc::new(
                    PrimitiveArray::<TimestampNanosecondType>::from(vals).with_timezone("UTC"),
                ),
            ),
        ]
    }

    fn all_temporal_columns(right: bool) -> Vec<(&'static str, ArrayRef)> {
        let d: i64 = i64::from(right);
        let d32: i32 = i32::from(right);
        let mut cols: Vec<(&'static str, ArrayRef)> = vec![
            (
                "dt32",
                prim::<Date32Type>([Some(1), Some(2 + d32), None, Some(4)]),
            ),
            (
                "dt64",
                prim::<Date64Type>([
                    Some(86_400_000),
                    Some((2 + d) * 86_400_000),
                    None,
                    Some(4 * 86_400_000),
                ]),
            ),
            (
                "t32s",
                prim::<Time32SecondType>([Some(1), Some(2 + d32), None, Some(4)]),
            ),
            (
                "t32m",
                prim::<Time32MillisecondType>([Some(1), Some(2 + d32), None, Some(4)]),
            ),
            (
                "t64u",
                prim::<Time64MicrosecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "t64n",
                prim::<Time64NanosecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "durs",
                prim::<DurationSecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "durm",
                prim::<DurationMillisecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "duru",
                prim::<DurationMicrosecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "durn",
                prim::<DurationNanosecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "tss",
                prim::<TimestampSecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "tsm",
                prim::<TimestampMillisecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "tsu",
                prim::<TimestampMicrosecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "tsn",
                prim::<TimestampNanosecondType>([Some(1), Some(2 + d), None, Some(4)]),
            ),
            (
                "iym",
                prim::<IntervalYearMonthType>([Some(1), Some(2 + d32), None, Some(4)]),
            ),
            (
                "idt",
                prim::<IntervalDayTimeType>([
                    Some(IntervalDayTime::new(1, 0)),
                    Some(IntervalDayTime::new(2 + d32, 0)),
                    None,
                    Some(IntervalDayTime::new(4, 0)),
                ]),
            ),
            (
                "imdn",
                prim::<IntervalMonthDayNanoType>([
                    Some(IntervalMonthDayNano::new(1, 0, 0)),
                    Some(IntervalMonthDayNano::new(2 + d32, 0, 0)),
                    None,
                    Some(IntervalMonthDayNano::new(4, 0, 0)),
                ]),
            ),
        ];
        cols.extend(aware_timestamp_columns(right));
        cols
    }

    fn all_direct_columns(right: bool) -> (Vec<Field>, Vec<ArrayRef>) {
        let mut all = all_numeric_columns(right);
        all.extend(all_bytes_columns(right));
        all.extend(all_temporal_columns(right));
        let fields = all
            .iter()
            .map(|(name, arr)| Field::new(*name, arr.data_type().clone(), true))
            .collect();
        let arrays = all.into_iter().map(|(_, arr)| arr).collect();
        (fields, arrays)
    }

    #[test]
    fn resident_direct_compare_matches_sequential_across_all_hashable_types() {
        let (mut l_fields, mut l_cols) = all_direct_columns(false);
        let (mut r_fields, mut r_cols) = all_direct_columns(true);
        l_fields.insert(0, Field::new("id", DataType::Int64, true));
        r_fields.insert(0, Field::new("id", DataType::Int64, true));
        l_cols.insert(
            0,
            Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(3), None])),
        );
        r_cols.insert(
            0,
            Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(3), None])),
        );
        let l_schema = Arc::new(Schema::new(l_fields));
        let r_schema = Arc::new(Schema::new(r_fields));
        let l_batch = RecordBatch::try_new(l_schema.clone(), l_cols).unwrap();
        let r_batch = RecordBatch::try_new(r_schema.clone(), r_cols).unwrap();
        let empty_l = RecordBatch::new_empty(l_schema.clone());
        let empty_r = RecordBatch::new_empty(r_schema.clone());
        let left = MemoryInput::new(
            l_schema,
            vec![empty_l, l_batch.slice(0, 2), l_batch.slice(2, 2)],
        );
        let right = MemoryInput::new(
            r_schema,
            vec![r_batch.slice(0, 1), empty_r, r_batch.slice(1, 3)],
        );

        crate::row_diff::set_min_parallel_rows_override(Some(0));
        let opts_seq = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(1).unwrap())
            .unwrap();
        let opts_par = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(4).unwrap())
            .unwrap();
        let seq = diff_tables(&left, &right, &opts_seq).unwrap();
        let before = cell_resident_passes();
        let res = diff_tables(&left, &right, &opts_par).unwrap();
        crate::row_diff::set_min_parallel_rows_override(None);

        assert!(cell_resident_passes() > before);
        assert_eq!(res.summary(), seq.summary());
        assert_eq!(res.cells_changed(), seq.cells_changed());
        assert_eq!(res.rows_added(), seq.rows_added());
        assert_eq!(res.rows_removed(), seq.rows_removed());
        assert_eq!(res.duplicate_keys(), seq.duplicate_keys());
    }

    #[test]
    fn resident_per_cell_type_change_and_common_float_render_match_sequential() {
        let l_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("widened", DataType::Int32, true),
            Field::new("changed_ty", DataType::Int64, true),
            Field::new("flt", DataType::Float32, true),
        ]));
        let r_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("widened", DataType::Int64, true),
            Field::new("changed_ty", DataType::Utf8, true),
            Field::new("flt", DataType::Float64, true),
        ]));
        let l_batch = RecordBatch::try_new(
            l_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(PrimitiveArray::<Int32Type>::from(vec![
                    None,
                    None,
                    Some(10),
                    Some(20),
                    Some(30),
                ])),
                Arc::new(Int64Array::from(vec![
                    None,
                    None,
                    Some(10),
                    Some(20),
                    Some(30),
                ])),
                Arc::new(PrimitiveArray::<Float32Type>::from(vec![
                    Some(0.1),
                    None,
                    Some(1.0),
                    Some(f32::NAN),
                    Some(-0.0),
                ])),
            ],
        )
        .unwrap();
        let r_batch = RecordBatch::try_new(
            r_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(Int64Array::from(vec![
                    None,
                    Some(1),
                    None,
                    Some(20),
                    Some(99),
                ])),
                Arc::new(StringArray::from(vec![
                    None,
                    Some("a"),
                    None,
                    Some("20"),
                    Some("30"),
                ])),
                Arc::new(PrimitiveArray::<Float64Type>::from(vec![
                    Some(0.1),
                    Some(2.5),
                    None,
                    Some(f64::NAN),
                    Some(0.0),
                ])),
            ],
        )
        .unwrap();
        let left = MemoryInput::new(l_schema, vec![l_batch]);
        let right = MemoryInput::new(r_schema, vec![r_batch]);
        crate::row_diff::set_min_parallel_rows_override(Some(0));
        let opts_seq = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(1).unwrap())
            .unwrap();
        let opts_par = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(4).unwrap())
            .unwrap();
        let seq = diff_tables(&left, &right, &opts_seq).unwrap();
        let res = diff_tables(&left, &right, &opts_par).unwrap();
        crate::row_diff::set_min_parallel_rows_override(None);
        assert_eq!(res.cells_changed(), seq.cells_changed());
    }

    #[test]
    fn resident_asymmetric_single_vs_multi_batch_matches_sequential() {
        let sch = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let one = RecordBatch::try_new(
            sch.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![10, 20, 30])),
            ],
        )
        .unwrap();
        let part_a = RecordBatch::try_new(
            sch.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(Int64Array::from(vec![10])),
            ],
        )
        .unwrap();
        let part_b = RecordBatch::try_new(
            sch.clone(),
            vec![
                Arc::new(Int64Array::from(vec![2, 3])),
                Arc::new(Int64Array::from(vec![20, 99])),
            ],
        )
        .unwrap();
        let single = MemoryInput::new(sch.clone(), vec![one]);
        let split = MemoryInput::new(sch, vec![part_a, part_b]);
        let opts_seq = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(1).unwrap())
            .unwrap();
        let opts_par = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(4).unwrap())
            .unwrap();
        crate::row_diff::set_min_parallel_rows_override(Some(0));
        for (l, r) in [(&single, &split), (&split, &single)] {
            let direct_before = cell_resident_direct_cols();
            let seq = diff_tables(l, r, &opts_seq).unwrap();
            let res = diff_tables(l, r, &opts_par).unwrap();
            assert_eq!(cell_resident_direct_cols(), direct_before + 1);
            assert_eq!(res.cells_changed(), seq.cells_changed());
            assert_eq!(res.summary().cells_changed, 1);
        }
        crate::row_diff::set_min_parallel_rows_override(None);
    }

    #[test]
    fn resident_dictionary_values_with_nulls_tz_float_and_multi_batch_match_sequential() {
        let dict_str = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let dict_f32 = DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Float32));
        let us = arrow_schema::TimeUnit::Microsecond;
        let dict_tz = DataType::Dictionary(
            Box::new(DataType::Int32),
            Box::new(DataType::Timestamp(us, Some("UTC".into()))),
        );
        let l_sch = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("s", dict_str.clone(), true),
            Field::new("f", dict_f32.clone(), true),
            Field::new("t", dict_tz.clone(), true),
        ]));
        let r_sch = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("s", DataType::Utf8, true),
            Field::new("f", DataType::Float64, true),
            Field::new("t", DataType::Timestamp(us, None), true),
        ]));
        let cast = |arr: ArrayRef, dt: &DataType| arrow_cast::cast(&arr, dt).unwrap();
        let make_l = |ids: &[i64], s: &[Option<&str>], f: &[Option<f32>], t: &[Option<i64>]| {
            RecordBatch::try_new(
                l_sch.clone(),
                vec![
                    Arc::new(Int64Array::from(ids.to_vec())),
                    cast(Arc::new(StringArray::from(s.to_vec())), &dict_str),
                    cast(
                        Arc::new(PrimitiveArray::<Float32Type>::from(f.to_vec())),
                        &dict_f32,
                    ),
                    cast(
                        Arc::new(
                            PrimitiveArray::<TimestampMicrosecondType>::from(t.to_vec())
                                .with_timezone("UTC"),
                        ),
                        &dict_tz,
                    ),
                ],
            )
            .unwrap()
        };
        let l_b1 = make_l(
            &[1, 2],
            &[Some("a"), None],
            &[Some(0.5), Some(1.5)],
            &[Some(10), Some(20)],
        );
        let l_b2 = make_l(&[3], &[Some("z")], &[Some(2.5)], &[Some(30)]);
        let r_batch = RecordBatch::try_new(
            r_sch.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("q")])),
                Arc::new(PrimitiveArray::<Float64Type>::from(vec![
                    Some(0.5),
                    Some(2.5),
                    Some(2.5),
                ])),
                Arc::new(PrimitiveArray::<TimestampMicrosecondType>::from(vec![
                    Some(10),
                    Some(20),
                    Some(30),
                ])),
            ],
        )
        .unwrap();
        let left = MemoryInput::new(l_sch, vec![l_b1, l_b2]);
        let right = MemoryInput::new(r_sch, vec![r_batch]);
        let opts_seq = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(1).unwrap())
            .unwrap();
        let opts_par = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(4).unwrap())
            .unwrap();
        crate::row_diff::set_min_parallel_rows_override(Some(0));
        let res_before = cell_resident_passes();
        let direct_before = cell_resident_direct_cols();
        let seq = diff_tables(&left, &right, &opts_seq).unwrap();
        let par = diff_tables(&left, &right, &opts_par).unwrap();
        crate::row_diff::set_min_parallel_rows_override(None);
        assert_eq!(cell_resident_passes(), res_before + 1);
        assert_eq!(cell_resident_direct_cols(), direct_before);
        assert_eq!(par.cells_changed(), seq.cells_changed());
    }

    #[test]
    fn resident_direct_one_sided_nulls_with_zero_backing_slot_match_sequential() {
        let sch = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, true),
        ]));
        let with_null = MemoryInput::new(
            sch.clone(),
            vec![
                RecordBatch::try_new(
                    sch.clone(),
                    vec![
                        Arc::new(Int64Array::from(vec![1, 2])),
                        Arc::new(Int64Array::from(vec![None, Some(10)])),
                    ],
                )
                .unwrap(),
            ],
        );
        let no_null = MemoryInput::new(
            sch.clone(),
            vec![
                RecordBatch::try_new(
                    sch,
                    vec![
                        Arc::new(Int64Array::from(vec![1, 2])),
                        Arc::new(Int64Array::from(vec![Some(0), Some(10)])),
                    ],
                )
                .unwrap(),
            ],
        );
        let opts_seq = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(1).unwrap())
            .unwrap();
        let opts_par = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(4).unwrap())
            .unwrap();
        crate::row_diff::set_min_parallel_rows_override(Some(0));
        for (l, r) in [(&with_null, &no_null), (&no_null, &with_null)] {
            let seq = diff_tables(l, r, &opts_seq).unwrap();
            let par = diff_tables(l, r, &opts_par).unwrap();
            assert_eq!(par.cells_changed(), seq.cells_changed());
            assert_eq!(par.summary().cells_changed, 1);
        }
        crate::row_diff::set_min_parallel_rows_override(None);
    }
}
