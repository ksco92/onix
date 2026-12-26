//! Zero-spill parallel row diff for in-memory (`MemoryInput`) tables.
//!
//! When both sides are already resident in memory, this module avoids the
//! streaming path's temporary IPC partition spills and left-side re-read:
//! changed rows pair through compact `(batch, row)` indices and compare
//! value columns directly against the resident batches across workers,
//! feeding the same `cell_reorder::reorder_output` assembly as the
//! partitioned spill path so output is byte-identical.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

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
use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch, UInt32Array};
use arrow_buffer::NullBuffer;
use arrow_cast::display::FormatOptions;
use arrow_schema::{DataType, IntervalUnit, SchemaRef, TimeUnit};

use crate::cell_reorder::{
    CellColumnBuilders, CellColumns, Reorder, WorkerCells, parallel_sort_by, reorder_output,
};
use crate::error::TableDiffError;
use crate::row_diff::{
    CHANGE_BECAME_NON_NULL, CHANGE_BECAME_NULL, CHANGE_TYPE, CHANGE_VALUE, CellDiff,
    CollectedCells, FirstRow, HashConfig, INDEX_BUCKET_ROWS, MAX_PEEK_BYTES, MemberPass,
    ROW_DIFFERS, RowCounts, RowDiff, RowHasher, SideColumns, SideRenderer, TableInput, bucket_of,
    cell_hash, cell_is_null, cells_changed_schema, check_distinct_renderings, column_rank_order,
    common_render_type, concat_or_empty, decoded, for_each_chunk, hash_batch_row_pairs,
    indices_schema, interval_variant_differs, join_results, kernel_comparable, key_only_schema,
    min_parallel_rows, owned_batch, partition_count, partition_of, prepare_render, read_error,
    render_key_arrays, render_side, timestamp_awareness_differs, unshared_batch, value_domain,
};

#[cfg(test)]
thread_local! {
    static CELL_RESIDENT_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn cell_resident_passes() -> usize {
    CELL_RESIDENT_PASSES.with(std::cell::Cell::get)
}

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

/// Both sides' resident batch slices when both inputs stay in memory and every
/// batch/row index fits `u32`.
pub(crate) struct ResidentSides<'a> {
    left: &'a [RecordBatch],
    right: &'a [RecordBatch],
}

impl<'a> ResidentSides<'a> {
    pub(crate) fn try_from_inputs(
        left: &'a impl TableInput,
        right: &'a impl TableInput,
    ) -> Option<Self> {
        let left = left.resident_batches()?;
        let right = right.resident_batches()?;
        if !fits_u32_layout(left) || !fits_u32_layout(right) {
            return None;
        }
        Some(Self { left, right })
    }

    /// Mirrors `peek_side`: a side is large once its row count reaches
    /// `min_parallel_rows()` or its decoded byte size reaches `MAX_PEEK_BYTES`.
    pub(crate) fn is_large(&self) -> bool {
        side_is_large(self.left) || side_is_large(self.right)
    }
}

fn fits_u32_layout(batches: &[RecordBatch]) -> bool {
    u32::try_from(batches.len()).is_ok()
        && batches.iter().all(|b| u32::try_from(b.num_rows()).is_ok())
}

fn side_is_large(batches: &[RecordBatch]) -> bool {
    let max_rows = min_parallel_rows();
    let mut rows = 0usize;
    let mut bytes = 0usize;
    for batch in batches {
        rows = rows.saturating_add(batch.num_rows());
        bytes = bytes.saturating_add(batch.get_array_memory_size());
    }
    rows >= max_rows || bytes >= MAX_PEEK_BYTES
}

struct SideLayout {
    batches: Vec<RecordBatch>,
    starts: Vec<u64>,
}

impl SideLayout {
    fn from_batches(raw: &[RecordBatch]) -> Self {
        let mut batches = Vec::with_capacity(raw.len());
        let mut starts = Vec::with_capacity(raw.len());
        let mut offset = 0u64;
        for batch in raw {
            if batch.num_rows() == 0 {
                continue;
            }
            starts.push(offset);
            offset += batch.num_rows() as u64;
            batches.push(batch.clone());
        }
        Self { batches, starts }
    }

    // `fits_u32_layout` guarantees every batch index and row index fits `u32`.
    #[allow(clippy::cast_possible_truncation)]
    fn locate(&self, at: u64) -> (u32, u32) {
        if self.starts.len() == 1 {
            return (0, at as u32);
        }
        let batch = self.starts.partition_point(|&start| start <= at) - 1;
        let row = (at - self.starts[batch]) as u32;
        (batch as u32, row)
    }

    fn chunks(&self) -> Vec<(u64, RecordBatch)> {
        let mut out = Vec::with_capacity(self.batches.len());
        for (batch, &start) in self.batches.iter().zip(&self.starts) {
            let mut at = start;
            let _ = for_each_chunk(batch.clone(), |chunk| -> Result<(), ()> {
                let len = chunk.num_rows() as u64;
                out.push((at, chunk));
                at += len;
                Ok(())
            });
        }
        out
    }
}

#[derive(Clone, Copy)]
struct IndexedRow {
    key_hash: u128,
    row_hash: u128,
    at: u64,
}

struct ResidentKeyIndex {
    parts: Vec<Vec<IndexedRow>>,
    dirs: Vec<Vec<usize>>,
    bits: Vec<u32>,
    counts: Vec<Vec<AtomicU64>>,
    right_locs: Vec<Vec<AtomicU64>>,
}

impl ResidentKeyIndex {
    fn build(parts: Vec<Vec<IndexedRow>>) -> Result<Self, TableDiffError> {
        let built = std::thread::scope(|scope| {
            let handles = parts
                .into_iter()
                .map(|mut part| {
                    scope.spawn(move || -> Result<_, TableDiffError> {
                        // Ordering ties by `at` puts each key's first left row at `start`.
                        part.sort_unstable_by_key(|r| (r.key_hash, r.at));
                        let bits = (part.len() / INDEX_BUCKET_ROWS)
                            .checked_ilog2()
                            .unwrap_or(0);
                        let mut dir = vec![0usize; (1 << bits) + 1];
                        for row in &part {
                            dir[bucket_of(row.key_hash, bits) + 1] += 1;
                        }
                        for bucket in 1..dir.len() {
                            dir[bucket] += dir[bucket - 1];
                        }
                        let counts: Vec<_> = (0..part.len()).map(|_| AtomicU64::new(0)).collect();
                        let locs: Vec<_> = (0..part.len()).map(|_| AtomicU64::new(0)).collect();
                        Ok((part, dir, bits, counts, locs))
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
            right_locs: Vec::with_capacity(built.len()),
        };
        for (part, dir, bits, counts, locs) in built {
            index.parts.push(part);
            index.dirs.push(dir);
            index.bits.push(bits);
            index.counts.push(counts);
            index.right_locs.push(locs);
        }
        Ok(index)
    }

    /// Tallies one right row against the indexed left; returns `true` when
    /// `key` is absent from the left.
    fn tally(&self, key: u128, row_hash: u128, right_at: u64) -> bool {
        let partition = partition_of(key, self.parts.len());
        let (dir, bucket) = (&self.dirs[partition], bucket_of(key, self.bits[partition]));
        let start = dir[bucket];
        let rows = &self.parts[partition][start..dir[bucket + 1]];
        let at = rows.partition_point(|r| r.key_hash < key);
        let [first, rest @ ..] = &rows[at..] else {
            return true;
        };
        if first.key_hash != key {
            return true;
        }
        let slot = start + at;
        let count = &self.counts[partition][slot];
        count.fetch_add(1, Ordering::Relaxed);
        if rest.first().is_none_or(|next| next.key_hash != key) && first.row_hash != row_hash {
            self.right_locs[partition][slot].store(right_at, Ordering::Relaxed);
            count.fetch_or(ROW_DIFFERS, Ordering::Relaxed);
        }
        false
    }
}

fn hash_left_worker(
    chunks: &[(u64, RecordBatch)],
    next: &AtomicUsize,
    columns: &SideColumns,
    config: &HashConfig<'_>,
    parts_out: &[Mutex<Vec<IndexedRow>>],
    nulls_out: &Mutex<HashSet<u128>>,
) -> Result<(), TableDiffError> {
    let partitions = parts_out.len();
    let mut local: Vec<Vec<IndexedRow>> = (0..partitions).map(|_| Vec::new()).collect();
    let mut local_nulls = HashSet::new();
    loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        let Some((at, batch)) = chunks.get(idx) else {
            break;
        };
        let pairs = hash_batch_row_pairs(
            batch,
            columns,
            config.key_names,
            config.value_names,
            config.hasher,
        )?;
        for (row, (key_hash, row_hash, key_is_null)) in pairs.into_iter().enumerate() {
            if key_is_null {
                local_nulls.insert(key_hash);
            }
            local[partition_of(key_hash, partitions)].push(IndexedRow {
                key_hash,
                row_hash,
                at: *at + row as u64,
            });
        }
    }
    for (part, mut rows) in parts_out.iter().zip(local) {
        if !rows.is_empty() {
            part.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .append(&mut rows);
        }
    }
    if !local_nulls.is_empty() {
        nulls_out
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(local_nulls);
    }
    Ok(())
}

fn hash_left_resident(
    layout: &SideLayout,
    columns: &SideColumns,
    config: &HashConfig<'_>,
    partitions: usize,
) -> Result<(Vec<Vec<IndexedRow>>, HashSet<u128>), TableDiffError> {
    #[cfg(test)]
    crate::row_diff::record_parallel_hash_pass();
    let chunks = layout.chunks();
    if chunks.is_empty() {
        return Ok((
            (0..partitions).map(|_| Vec::new()).collect(),
            HashSet::new(),
        ));
    }
    let next = AtomicUsize::new(0);
    let workers = config.threads.min(chunks.len()).max(1);
    let parts_out: Vec<Mutex<Vec<IndexedRow>>> =
        (0..partitions).map(|_| Mutex::new(Vec::new())).collect();
    let nulls_out = Mutex::new(HashSet::new());

    std::thread::scope(|scope| {
        let handles = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    hash_left_worker(&chunks, &next, columns, config, &parts_out, &nulls_out)
                })
            })
            .collect();
        join_results(handles)
    })?;

    let parts = parts_out
        .into_iter()
        .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner))
        .collect();
    let nulls = nulls_out
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    Ok((parts, nulls))
}

fn record_absent_rows(absent: &Mutex<HashMap<u128, FirstRow>>, rows: &[(u128, u64)]) {
    let mut map = absent.lock().unwrap_or_else(PoisonError::into_inner);
    for &(key_hash, row_at) in rows {
        match map.entry(key_hash) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(FirstRow {
                    at: row_at,
                    count: 1,
                });
            }
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                let first = entry.get_mut();
                first.count += 1;
                if row_at < first.at {
                    first.at = row_at;
                }
            }
        }
    }
}

fn hash_right_worker(
    chunks: &[(u64, RecordBatch)],
    next: &AtomicUsize,
    columns: &SideColumns,
    config: &HashConfig<'_>,
    index: &ResidentKeyIndex,
    absent_out: &[Mutex<HashMap<u128, FirstRow>>],
    nulls_out: &Mutex<HashSet<u128>>,
) -> Result<(), TableDiffError> {
    let partitions = absent_out.len();
    let mut local_nulls = HashSet::new();
    let mut absent_buf: Vec<Vec<(u128, u64)>> = vec![Vec::new(); partitions];
    loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        let Some((at, batch)) = chunks.get(idx) else {
            break;
        };
        let pairs = hash_batch_row_pairs(
            batch,
            columns,
            config.key_names,
            config.value_names,
            config.hasher,
        )?;
        for (row, (key_hash, row_hash, key_is_null)) in pairs.into_iter().enumerate() {
            if key_is_null {
                local_nulls.insert(key_hash);
            }
            let row_at = *at + row as u64;
            if index.tally(key_hash, row_hash, row_at) {
                absent_buf[partition_of(key_hash, partitions)].push((key_hash, row_at));
            }
        }
        for (part, rows) in absent_out.iter().zip(&mut absent_buf) {
            if !rows.is_empty() {
                record_absent_rows(part, rows);
                rows.clear();
            }
        }
    }
    if !local_nulls.is_empty() {
        nulls_out
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(local_nulls);
    }
    Ok(())
}

struct RightHashResult {
    absent: Vec<HashMap<u128, FirstRow>>,
    nulls: HashSet<u128>,
}

fn hash_right_resident(
    layout: &SideLayout,
    columns: &SideColumns,
    config: &HashConfig<'_>,
    index: &ResidentKeyIndex,
    partitions: usize,
) -> Result<RightHashResult, TableDiffError> {
    #[cfg(test)]
    crate::row_diff::record_parallel_hash_pass();
    let chunks = layout.chunks();
    let absent_out: Vec<Mutex<HashMap<u128, FirstRow>>> = (0..partitions)
        .map(|_| Mutex::new(HashMap::new()))
        .collect();
    if chunks.is_empty() {
        return Ok(RightHashResult {
            absent: absent_out
                .into_iter()
                .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner))
                .collect(),
            nulls: HashSet::new(),
        });
    }
    let next = AtomicUsize::new(0);
    let workers = config.threads.min(chunks.len()).max(1);
    let nulls_out = Mutex::new(HashSet::new());

    std::thread::scope(|scope| {
        let handles = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    hash_right_worker(
                        &chunks,
                        &next,
                        columns,
                        config,
                        index,
                        &absent_out,
                        &nulls_out,
                    )
                })
            })
            .collect();
        join_results(handles)
    })?;

    let absent = absent_out
        .into_iter()
        .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner))
        .collect();
    let nulls = nulls_out
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    Ok(RightHashResult { absent, nulls })
}

#[derive(Clone, Copy)]
struct DupLoc {
    at: u64,
    left_count: usize,
    right_count: usize,
}

#[derive(Default)]
struct ResidentClassified {
    removed_ats: Vec<u64>,
    added_ats: Vec<u64>,
    left_dups: Vec<DupLoc>,
    right_dups: Vec<DupLoc>,
    changed_ats: Vec<(u64, u64)>,
}

fn classify_resident_partition(
    left: &[IndexedRow],
    counts: Vec<AtomicU64>,
    right_locs: Vec<AtomicU64>,
    absent: &HashMap<u128, FirstRow>,
) -> ResidentClassified {
    let mut out = ResidentClassified::default();
    let counts: Vec<u64> = counts.into_iter().map(AtomicU64::into_inner).collect();
    let right_locs: Vec<u64> = right_locs.into_iter().map(AtomicU64::into_inner).collect();
    let mut start = 0;
    while start < left.len() {
        let key = left[start].key_hash;
        let end = start + left[start..].partition_point(|r| r.key_hash == key);
        let left_count = end - start;
        let tally = counts[start];
        let right_count = usize::try_from(tally & !ROW_DIFFERS).unwrap_or(usize::MAX);
        if left_count > 1 || right_count > 1 {
            out.left_dups.push(DupLoc {
                at: left[start].at,
                left_count,
                right_count,
            });
        } else if right_count == 0 {
            out.removed_ats.push(left[start].at);
        } else if tally & ROW_DIFFERS != 0 {
            out.changed_ats.push((left[start].at, right_locs[start]));
        }
        start = end;
    }
    for first in absent.values() {
        if first.count > 1 {
            out.right_dups.push(DupLoc {
                at: first.at,
                left_count: 0,
                right_count: usize::try_from(first.count).unwrap_or(usize::MAX),
            });
        } else {
            out.added_ats.push(first.at);
        }
    }
    out
}

fn classify_resident(
    index: ResidentKeyIndex,
    absent: Vec<HashMap<u128, FirstRow>>,
    threads: usize,
) -> Result<ResidentClassified, TableDiffError> {
    let jobs = index
        .parts
        .into_iter()
        .zip(index.counts)
        .zip(index.right_locs)
        .zip(absent);
    let partials = std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .map(|(((left, counts), right_locs), absent)| {
                scope.spawn(move || -> Result<ResidentClassified, TableDiffError> {
                    Ok(classify_resident_partition(
                        &left, counts, right_locs, &absent,
                    ))
                })
            })
            .collect();
        join_results(handles)
    })?;
    let mut merged = ResidentClassified::default();
    for mut part in partials {
        merged.removed_ats.append(&mut part.removed_ats);
        merged.added_ats.append(&mut part.added_ats);
        merged.left_dups.append(&mut part.left_dups);
        merged.right_dups.append(&mut part.right_dups);
        merged.changed_ats.append(&mut part.changed_ats);
    }
    parallel_sort_by(&mut merged.removed_ats, threads, &Ord::cmp);
    parallel_sort_by(&mut merged.added_ats, threads, &Ord::cmp);
    merged.left_dups.sort_unstable_by_key(|d| d.at);
    merged.right_dups.sort_unstable_by_key(|d| d.at);
    parallel_sort_by(&mut merged.changed_ats, threads, &|a, b| a.0.cmp(&b.0));
    Ok(merged)
}

// `SideLayout` comes from `fits_u32_layout`, so every local row offset fits `u32`.
#[allow(clippy::cast_possible_truncation)]
fn take_resident_rows(
    layout: &SideLayout,
    out_schema: &SchemaRef,
    projection: Option<&[usize]>,
    sorted_ats: &[u64],
) -> Result<RecordBatch, TableDiffError> {
    if sorted_ats.is_empty() {
        return Ok(RecordBatch::new_empty(out_schema.clone()));
    }
    let mut selected = Vec::new();
    let mut cursor = 0usize;
    for (batch, &start) in layout.batches.iter().zip(&layout.starts) {
        let end = start + batch.num_rows() as u64;
        let first = cursor;
        while cursor < sorted_ats.len() && sorted_ats[cursor] < end {
            cursor += 1;
        }
        if cursor == first {
            continue;
        }
        let slice = &sorted_ats[first..cursor];
        let base_batch = match projection {
            Some(cols) => batch.project(cols).map_err(|e| read_error(&e))?,
            None => batch.clone(),
        };
        if slice.len() == batch.num_rows() {
            selected.push(base_batch);
        } else {
            let indices: UInt32Array = slice.iter().map(|&at| (at - start) as u32).collect();
            let taken = arrow_select::take::take_record_batch(&base_batch, &indices)
                .map_err(|e| read_error(&e))?;
            selected.push(owned_batch(taken, batch.num_rows())?);
        }
        if cursor == sorted_ats.len() {
            break;
        }
    }
    concat_or_empty(out_schema, &selected)
}

fn cast_dup_keys(
    layout: &SideLayout,
    key_columns: &[usize],
    key_only_schema: &SchemaRef,
    key_output_types: &[DataType],
    dups: &[DupLoc],
) -> Result<Option<RecordBatch>, TableDiffError> {
    if dups.is_empty() {
        return Ok(None);
    }
    let ats: Vec<u64> = dups.iter().map(|d| d.at).collect();
    let raw_schema = indices_schema(&layout.batches[0].schema(), key_columns);
    let taken = take_resident_rows(layout, &raw_schema, Some(key_columns), &ats)?;
    let mut cols = Vec::with_capacity(key_output_types.len());
    for (pos, output_type) in key_output_types.iter().enumerate() {
        let dec = decoded(taken.column(pos))?;
        let cast = arrow_cast::cast(&dec, output_type).map_err(|e| read_error(&e))?;
        cols.push(cast);
    }
    let batch = RecordBatch::try_new(key_only_schema.clone(), cols).map_err(|e| read_error(&e))?;
    Ok(Some(unshared_batch(batch)?))
}

fn build_resident_duplicates(
    left: &SideLayout,
    right: &SideLayout,
    member: &MemberPass<'_>,
    left_dups: &[DupLoc],
    right_dups: &[DupLoc],
) -> Result<RecordBatch, TableDiffError> {
    let key_schema = key_only_schema(member.dup_schema);
    let mut batches = Vec::with_capacity(2);
    if let Some(b) = cast_dup_keys(
        left,
        &member.left_columns.key,
        &key_schema,
        member.key_output_types,
        left_dups,
    )? {
        batches.push(b);
    }
    if let Some(b) = cast_dup_keys(
        right,
        &member.right_columns.key,
        &key_schema,
        member.key_output_types,
        right_dups,
    )? {
        batches.push(b);
    }
    let key_columns = concat_or_empty(&key_schema, &batches)?;
    let all_dups = left_dups.iter().chain(right_dups.iter());
    let left_counts: Int64Array = all_dups
        .clone()
        .map(|d| i64::try_from(d.left_count).unwrap_or(i64::MAX))
        .collect();
    let right_counts: Int64Array = all_dups
        .map(|d| i64::try_from(d.right_count).unwrap_or(i64::MAX))
        .collect();
    let mut columns: Vec<ArrayRef> = key_columns.columns().to_vec();
    columns.push(Arc::new(left_counts));
    columns.push(Arc::new(right_counts));
    RecordBatch::try_new(member.dup_schema.clone(), columns).map_err(|e| read_error(&e))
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
    TypeChange,
    PerCell,
}

struct ResidentColumnPlan {
    column_rank: usize,
    name: String,
    left_dec: Vec<ArrayRef>,
    right_dec: Vec<ArrayRef>,
    left_render: Vec<ArrayRef>,
    right_render: Vec<ArrayRef>,
    left_suffix: String,
    right_suffix: String,
    is_type_change: bool,
    compare: ResidentCompare,
}

fn prepare_side_column(
    batches: &[RecordBatch],
    col_idx: usize,
    common: Option<&DataType>,
) -> Result<(Vec<ArrayRef>, Vec<ArrayRef>, String), TableDiffError> {
    let mut dec = Vec::with_capacity(batches.len());
    let mut render = Vec::with_capacity(batches.len());
    let mut suffix = String::new();
    for batch in batches {
        let d = decoded(batch.column(col_idx))?;
        let (r, s) = prepare_render(&d, common)?;
        suffix = s;
        dec.push(d);
        render.push(r);
    }
    Ok((dec, render, suffix))
}

fn plan_resident_columns(
    left: &SideLayout,
    right: &SideLayout,
    ctx: &CellDiff<'_>,
    order: &[usize],
) -> Result<Vec<ResidentColumnPlan>, TableDiffError> {
    let mut plans = Vec::with_capacity(order.len());
    for (column_rank, &j) in order.iter().enumerate() {
        let left_col = ctx.left_columns.value[j];
        let right_col = ctx.right_columns.value[j];
        let left_dt = decoded(left.batches[0].column(left_col))?
            .data_type()
            .clone();
        let right_dt = decoded(right.batches[0].column(right_col))?
            .data_type()
            .clone();
        let is_type_change = value_domain(&left_dt) != value_domain(&right_dt)
            || timestamp_awareness_differs(&left_dt, &right_dt)
            || interval_variant_differs(&left_dt, &right_dt);
        let compare = if is_type_change {
            ResidentCompare::TypeChange
        } else if kernel_comparable(&left_dt, &right_dt) {
            ResidentCompare::Direct
        } else {
            ResidentCompare::PerCell
        };
        let common = common_render_type(&left_dt, &right_dt);
        let (left_dec, left_render, left_suffix) =
            prepare_side_column(&left.batches, left_col, common.as_ref())?;
        let (right_dec, right_render, right_suffix) =
            prepare_side_column(&right.batches, right_col, common.as_ref())?;
        plans.push(ResidentColumnPlan {
            column_rank,
            name: ctx.common_values[j].clone(),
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

    fn finish(self) -> WorkerCells {
        self.builders.finish(self.gidx, self.crank)
    }
}

struct LazyRenderers<'a> {
    plan: &'a ResidentColumnPlan,
    opts: &'a FormatOptions<'a>,
    ready: Option<(Vec<SideRenderer<'a>>, Vec<SideRenderer<'a>>)>,
}

impl<'a> LazyRenderers<'a> {
    fn new(plan: &'a ResidentColumnPlan, opts: &'a FormatOptions<'a>) -> Self {
        Self {
            plan,
            opts,
            ready: None,
        }
    }

    fn get(&mut self) -> Result<(&[SideRenderer<'a>], &[SideRenderer<'a>]), TableDiffError> {
        let (l, r) = if let Some(ref ready) = self.ready {
            ready
        } else {
            let left = self
                .plan
                .left_render
                .iter()
                .map(|a| SideRenderer::new(a, self.opts))
                .collect::<Result<Vec<_>, _>>()?;
            let right = self
                .plan
                .right_render
                .iter()
                .map(|a| SideRenderer::new(a, self.opts))
                .collect::<Result<Vec<_>, _>>()?;
            &*self.ready.insert((left, right))
        };
        Ok((l, r))
    }
}

// `gidx` and `column_rank` fit `u32`, checked in `diff_cells_resident`.
#[allow(clippy::cast_possible_truncation)]
fn push_changed_cell(
    plan: &ResidentColumnPlan,
    renderers: &mut LazyRenderers<'_>,
    gidx: usize,
    pair: RowPair,
    left_null: bool,
    right_null: bool,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError> {
    let change = if left_null {
        CHANGE_BECAME_NON_NULL
    } else if right_null {
        CHANGE_BECAME_NULL
    } else if plan.is_type_change {
        CHANGE_TYPE
    } else {
        CHANGE_VALUE
    };
    let (left_r, right_r) = renderers.get()?;
    let old_opt = render_side(
        left_null,
        &left_r[pair.left_batch as usize],
        pair.left_row as usize,
        &plan.name,
        &plan.left_suffix,
        &mut scratch.old_buf,
    )?;
    let new_opt = render_side(
        right_null,
        &right_r[pair.right_batch as usize],
        pair.right_row as usize,
        &plan.name,
        &plan.right_suffix,
        &mut scratch.new_buf,
    )?;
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
    let no_nulls = plan.left_dec.iter().all(|a| a.null_count() == 0)
        && plan.right_dec.iter().all(|a| a.null_count() == 0);
    if no_nulls {
        for (i, &p) in slice.pairs.iter().enumerate() {
            if !values_equal(
                p.left_batch as usize,
                p.left_row as usize,
                p.right_batch as usize,
                p.right_row as usize,
            ) {
                push_changed_cell(plan, &mut renderers, slice.lo + i, p, false, false, scratch)?;
            }
        }
        return Ok(());
    }
    let left_nulls: Vec<Option<&NullBuffer>> = plan.left_dec.iter().map(|a| a.nulls()).collect();
    let right_nulls: Vec<Option<&NullBuffer>> = plan.right_dec.iter().map(|a| a.nulls()).collect();
    for (i, &p) in slice.pairs.iter().enumerate() {
        let (lb, lr) = (p.left_batch as usize, p.left_row as usize);
        let (rb, rr) = (p.right_batch as usize, p.right_row as usize);
        let ln = left_nulls[lb].is_some_and(|n| n.is_null(lr));
        let rn = right_nulls[rb].is_some_and(|n| n.is_null(rr));
        if (ln && rn) || (!ln && !rn && values_equal(lb, lr, rb, rr)) {
            continue;
        }
        push_changed_cell(plan, &mut renderers, slice.lo + i, p, ln, rn, scratch)?;
    }
    Ok(())
}

fn emit_primitive<T: ArrowPrimitiveType>(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError>
where
    T::Native: PartialEq,
{
    let left: Vec<&[T::Native]> = slice
        .plan
        .left_dec
        .iter()
        .map(|a| a.as_primitive::<T>().values().as_ref())
        .collect();
    let right: Vec<&[T::Native]> = slice
        .plan
        .right_dec
        .iter()
        .map(|a| a.as_primitive::<T>().values().as_ref())
        .collect();
    emit_direct_loop(slice, scratch, |lb, lr, rb, rr| {
        left[lb][lr] == right[rb][rr]
    })
}

#[allow(clippy::float_cmp)]
fn floats_equal(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn emit_float<T: ArrowPrimitiveType>(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
    to_f64: impl Fn(T::Native) -> f64,
) -> Result<(), TableDiffError> {
    let left: Vec<&[T::Native]> = slice
        .plan
        .left_dec
        .iter()
        .map(|a| a.as_primitive::<T>().values().as_ref())
        .collect();
    let right: Vec<&[T::Native]> = slice
        .plan
        .right_dec
        .iter()
        .map(|a| a.as_primitive::<T>().values().as_ref())
        .collect();
    emit_direct_loop(slice, scratch, |lb, lr, rb, rr| {
        floats_equal(to_f64(left[lb][lr]), to_f64(right[rb][rr]))
    })
}

fn emit_direct_temporal(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError> {
    match slice.plan.left_dec[0].data_type() {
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

fn emit_by_index<'a, A, V: PartialEq>(
    slice: &ColumnSlice<'a>,
    scratch: &mut EmitScratch,
    cast: impl Fn(&'a ArrayRef) -> A,
    value: impl Fn(&A, usize) -> V,
) -> Result<(), TableDiffError> {
    let l: Vec<A> = slice.plan.left_dec.iter().map(&cast).collect();
    let r: Vec<A> = slice.plan.right_dec.iter().map(&cast).collect();
    emit_direct_loop(slice, scratch, |lb, lr, rb, rr| {
        value(&l[lb], lr) == value(&r[rb], rr)
    })
}

fn emit_direct_bytes(
    slice: &ColumnSlice<'_>,
    scratch: &mut EmitScratch,
) -> Result<(), TableDiffError> {
    match slice.plan.left_dec[0].data_type() {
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
    match slice.plan.left_dec[0].data_type() {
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
        let left_arr = &plan.left_dec[p.left_batch as usize];
        let right_arr = &plan.right_dec[p.right_batch as usize];
        let lr = p.left_row as usize;
        let rr = p.right_row as usize;
        let ln = cell_is_null(left_arr, lr);
        let rn = cell_is_null(right_arr, rr);
        if ln && rn {
            continue;
        }
        if !ln
            && !rn
            && !plan.is_type_change
            && cell_hash(hasher, left_arr, lr)? == cell_hash(hasher, right_arr, rr)?
        {
            continue;
        }
        push_changed_cell(plan, &mut renderers, slice.lo + i, p, ln, rn, scratch)?;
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
            ResidentCompare::TypeChange | ResidentCompare::PerCell => {
                emit_per_cell_column(&slice, hasher, &mut scratch)?;
            }
        }
    }
    Ok(scratch.finish())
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

fn diff_cells_resident(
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
    let left_keys = pass!(
        "cell: materialize left keys (resident)",
        take_resident_rows(left, &key_schema, Some(&ctx.left_columns.key), &left_ats)?
    );
    drop(left_ats);
    let key_renders = pass!(
        "cell: render sort keys",
        render_key_arrays(&left_keys, ctx.key.len(), threads)?
    );
    let order = column_rank_order(ctx.left_schema, ctx.common_values)?;
    let plans = plan_resident_columns(left, right, ctx, &order)?;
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
    let collected = pass!(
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
    pass!(
        "cell: sort and interleave",
        reorder_output(reorder, ctx.key_output_types, &out_schema, threads)
    )
}

/// Runs the zero-spill parallel row diff when both inputs are large and
/// resident in memory; returns `Ok(None)` to let the caller take the sequential
/// or streaming spill path.
pub(crate) fn try_diff_rows_resident(
    left: &impl TableInput,
    right: &impl TableInput,
    config: &HashConfig<'_>,
    member: &MemberPass<'_>,
    cells: &CellDiff<'_>,
) -> Result<Option<RowDiff>, TableDiffError> {
    if config.threads <= 1 {
        return Ok(None);
    }
    let Some(sides) = ResidentSides::try_from_inputs(left, right) else {
        return Ok(None);
    };
    if !sides.is_large() {
        return Ok(None);
    }
    diff_rows_resident(
        &sides,
        &left.schema(),
        &right.schema(),
        config,
        member,
        cells,
    )
    .map(Some)
}

/// Runs the zero-spill parallel row diff over two resident in-memory tables.
fn diff_rows_resident(
    sides: &ResidentSides<'_>,
    left_schema: &SchemaRef,
    right_schema: &SchemaRef,
    config: &HashConfig<'_>,
    member: &MemberPass<'_>,
    cells: &CellDiff<'_>,
) -> Result<RowDiff, TableDiffError> {
    let left_layout = SideLayout::from_batches(sides.left);
    let right_layout = SideLayout::from_batches(sides.right);
    let partitions = partition_count(config.threads);
    let (null_key_count, classified) = pass!("hash and classify (resident)", {
        let (left_parts, mut null_keys) =
            hash_left_resident(&left_layout, member.left_columns, config, partitions)?;
        let index = ResidentKeyIndex::build(left_parts)?;
        let right_hash = hash_right_resident(
            &right_layout,
            member.right_columns,
            config,
            &index,
            partitions,
        )?;
        null_keys.extend(right_hash.nulls);
        let classified = classify_resident(index, right_hash.absent, config.threads)?;
        (null_keys.len(), classified)
    });
    let (rows_removed, rows_added, duplicate_keys) = pass!("materialize (resident)", {
        let rows_removed =
            take_resident_rows(&left_layout, left_schema, None, &classified.removed_ats)?;
        let rows_added =
            take_resident_rows(&right_layout, right_schema, None, &classified.added_ats)?;
        let duplicate_keys = build_resident_duplicates(
            &left_layout,
            &right_layout,
            member,
            &classified.left_dups,
            &classified.right_dups,
        )?;
        (rows_removed, rows_added, duplicate_keys)
    });
    let cells_changed = diff_cells_resident(
        &left_layout,
        &right_layout,
        cells,
        config.threads,
        &classified.changed_ats,
    )?;
    let counts = RowCounts {
        rows_added: classified.added_ats.len(),
        rows_removed: classified.removed_ats.len(),
        rows_changed: classified.changed_ats.len(),
        duplicate_keys: classified.left_dups.len() + classified.right_dups.len(),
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

    use super::{SideLayout, cell_resident_passes, floats_equal};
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

    fn all_temporal_columns(right: bool) -> Vec<(&'static str, ArrayRef)> {
        let d: i64 = i64::from(right);
        let d32: i32 = i32::from(right);
        vec![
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
        ]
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
        let seq = diff_tables(
            &left,
            &right,
            &TableDiffOptions::new(vec!["id".to_string()])
                .with_threads(NonZeroUsize::new(1).unwrap())
                .unwrap(),
        )
        .unwrap();
        let before = cell_resident_passes();
        let res = diff_tables(
            &left,
            &right,
            &TableDiffOptions::new(vec!["id".to_string()])
                .with_threads(NonZeroUsize::new(4).unwrap())
                .unwrap(),
        )
        .unwrap();
        crate::row_diff::set_min_parallel_rows_override(None);

        assert!(cell_resident_passes() > before);
        assert_eq!(res.summary(), seq.summary());
        assert_eq!(res.cells_changed(), seq.cells_changed());
        assert_eq!(res.rows_added(), seq.rows_added());
        assert_eq!(res.rows_removed(), seq.rows_removed());
        assert_eq!(res.duplicate_keys(), seq.duplicate_keys());
    }

    #[test]
    fn resident_handles_empty_sides_and_layout_and_float_edge_cases() {
        assert!(floats_equal(-0.0, 0.0));
        assert!(floats_equal(f64::NAN, f64::NAN));
        assert!(!floats_equal(f64::NAN, 1.0));
        assert!(!floats_equal(1.0, 2.0));
        assert!(!floats_equal(f64::INFINITY, f64::NEG_INFINITY));

        let sch = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let b1 = RecordBatch::try_new(
            sch.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
            ],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            sch.clone(),
            vec![
                Arc::new(Int64Array::from(vec![3])),
                Arc::new(Int64Array::from(vec![30])),
            ],
        )
        .unwrap();
        let layout =
            SideLayout::from_batches(&[RecordBatch::new_empty(sch.clone()), b1.clone(), b2]);
        assert_eq!(layout.locate(0), (0, 0));
        assert_eq!(layout.locate(2), (1, 0));

        let empty = MemoryInput::new(sch.clone(), vec![]);
        let populated = MemoryInput::new(sch, vec![b1]);
        crate::row_diff::set_min_parallel_rows_override(Some(0));
        let opts_seq = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(1).unwrap())
            .unwrap();
        let opts_par = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(4).unwrap())
            .unwrap();
        for (l, r) in [(&empty, &populated), (&populated, &empty)] {
            let seq = diff_tables(l, r, &opts_seq).unwrap();
            let res = diff_tables(l, r, &opts_par).unwrap();
            assert_eq!(res.summary(), seq.summary());
            assert_eq!(res.rows_added(), seq.rows_added());
            assert_eq!(res.rows_removed(), seq.rows_removed());
        }
        crate::row_diff::set_min_parallel_rows_override(None);
    }

    #[test]
    fn resident_per_cell_and_type_change_match_sequential() {
        let l_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("widened", DataType::Int32, true),
            Field::new("changed_ty", DataType::Int64, true),
        ]));
        let r_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("widened", DataType::Int64, true),
            Field::new("changed_ty", DataType::Utf8, true),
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
    fn resident_one_large_side_and_index_bits() {
        let small_sch = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let small = MemoryInput::new(
            small_sch.clone(),
            vec![
                RecordBatch::try_new(small_sch.clone(), vec![Arc::new(Int64Array::from(vec![1]))])
                    .unwrap(),
            ],
        );
        let big = MemoryInput::new(
            small_sch.clone(),
            vec![
                RecordBatch::try_new(
                    small_sch,
                    vec![Arc::new(Int64Array::from((0..20i64).collect::<Vec<_>>()))],
                )
                .unwrap(),
            ],
        );
        let opts_par = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(4).unwrap())
            .unwrap();
        crate::row_diff::set_min_parallel_rows_override(Some(10));
        let before = cell_resident_passes();
        let _ = diff_tables(&small, &big, &opts_par).unwrap();
        assert!(cell_resident_passes() > before);
        crate::row_diff::set_min_parallel_rows_override(None);

        let parts = vec![
            (0..5u64)
                .map(|i| super::IndexedRow {
                    key_hash: u128::from(i),
                    row_hash: 0,
                    at: i,
                })
                .collect(),
            (0..512u64)
                .map(|i| super::IndexedRow {
                    key_hash: u128::from(i),
                    row_hash: 0,
                    at: i,
                })
                .collect(),
        ];
        let index = super::ResidentKeyIndex::build(parts).unwrap();
        assert_eq!(index.bits, vec![0, 6]);
    }
}
