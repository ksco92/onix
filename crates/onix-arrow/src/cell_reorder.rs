//! Columnar cell-pass builders and parallel sort/scatter/interleave output
//! assembly shared by both parallel row-diff paths (`row_diff::diff_cells_streaming`
//! and `resident_cells::diff_cells_resident`).

use std::sync::{Arc, Mutex, PoisonError};

use arrow_array::builder::StringBuilder;
use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array};
use arrow_schema::{DataType, SchemaRef};

use crate::error::TableDiffError;
use crate::row_diff::{cmp_key_rows, decoded, join_results, read_error};

pub(crate) const PARALLEL_SORT_MIN_LEN: usize = 8_192;
pub(crate) const PARALLEL_INTERLEAVE_MIN_ROWS: usize = 4_096;
const PARALLEL_SHARD_MIN_ROWS: usize = 32_768;
const PARALLEL_SHARD_CHUNK_ROWS: usize = 8_192;
/// Skip shard+concat on very wide columns (>128 B/cell), where a second copy in
/// `concat` costs more memory bandwidth and RSS than single-pass `interleave`.
const SHARD_MAX_AVG_BYTES: usize = 128;

#[derive(Clone, Copy)]
struct ShardLimits {
    min_rows: usize,
    chunk_rows: usize,
}

const DEFAULT_SHARD_LIMITS: ShardLimits = ShardLimits {
    min_rows: PARALLEL_SHARD_MIN_ROWS,
    chunk_rows: PARALLEL_SHARD_CHUNK_ROWS,
};

#[cfg(test)]
thread_local! {
    static SHARDED_OUTPUT_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn worker_count(
    rows: usize,
    min_rows: usize,
    chunk_rows: usize,
    threads: usize,
) -> usize {
    if rows < min_rows || threads <= 1 {
        1
    } else {
        threads.min(rows / chunk_rows).max(1)
    }
}

pub(crate) struct WorkerCells {
    pub(crate) gidx: Vec<u32>,
    pub(crate) crank: Vec<u32>,
    pub(crate) column: ArrayRef,
    pub(crate) old_value: ArrayRef,
    pub(crate) new_value: ArrayRef,
    pub(crate) change: ArrayRef,
}

pub(crate) struct CellColumnBuilders {
    column: StringBuilder,
    old_value: StringBuilder,
    new_value: StringBuilder,
    change: StringBuilder,
}

impl CellColumnBuilders {
    pub(crate) fn with_capacity(rows: usize) -> Self {
        let data = rows.saturating_mul(8);
        Self {
            column: StringBuilder::with_capacity(rows, data),
            old_value: StringBuilder::with_capacity(rows, data),
            new_value: StringBuilder::with_capacity(rows, data),
            change: StringBuilder::with_capacity(rows, data),
        }
    }

    pub(crate) fn push(
        &mut self,
        column: &str,
        old: Option<&str>,
        new: Option<&str>,
        change: &str,
    ) {
        self.column.append_value(column);
        self.old_value.append_option(old);
        self.new_value.append_option(new);
        self.change.append_value(change);
    }

    pub(crate) fn finish(mut self, gidx: Vec<u32>, crank: Vec<u32>) -> WorkerCells {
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

pub(crate) struct CellColumns {
    column: Vec<ArrayRef>,
    old_value: Vec<ArrayRef>,
    new_value: Vec<ArrayRef>,
    change: Vec<ArrayRef>,
}

impl CellColumns {
    pub(crate) fn with_capacity(chunks: usize) -> Self {
        Self {
            column: Vec::with_capacity(chunks),
            old_value: Vec::with_capacity(chunks),
            new_value: Vec::with_capacity(chunks),
            change: Vec::with_capacity(chunks),
        }
    }

    pub(crate) fn push_chunk(&mut self, chunk: WorkerCells) -> (Vec<u32>, Vec<u32>) {
        self.column.push(chunk.column);
        self.old_value.push(chunk.old_value);
        self.new_value.push(chunk.new_value);
        self.change.push(chunk.change);
        (chunk.gidx, chunk.crank)
    }
}

pub(crate) struct Reorder {
    pub(crate) key_renders: Vec<ArrayRef>,
    pub(crate) chunks: Vec<(Vec<u32>, Vec<u32>)>,
    pub(crate) total_cells: usize,
    pub(crate) cell_columns: CellColumns,
    pub(crate) left_keys: RecordBatch,
}

fn merge_sorted<T: Copy>(
    left: &[T],
    right: &[T],
    out: &mut [T],
    cmp: &impl Fn(&T, &T) -> std::cmp::Ordering,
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

struct MergePair<'a, T> {
    left: &'a [T],
    right: &'a [T],
    out: &'a mut [T],
}

pub(crate) fn parallel_sort_by<T: Send + Sync + Copy>(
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
            pairs.push(MergePair {
                left: &src_ref[a..mid],
                right: &src_ref[mid..b],
                out,
            });
            dst_rest = tail;
            next_bounds.push(b);
            run += 2;
        }
        if !dst_rest.is_empty() {
            dst_rest.copy_from_slice(&src_ref[bounds[run]..]);
            next_bounds.push(n);
        }
        std::thread::scope(|scope| {
            for pair in pairs {
                scope.spawn(move || merge_sorted(pair.left, pair.right, pair.out, cmp));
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

struct RowRanks {
    groups: Vec<u32>,
    num_groups: usize,
    has_ties: bool,
}

// `num_rows` fits `u32`, checked in `diff_members_parallel` and `diff_cells_resident`.
#[allow(clippy::cast_possible_truncation)]
fn compute_row_ranks(key_renders: &[ArrayRef], num_rows: usize, threads: usize) -> RowRanks {
    let mut row_order: Vec<u32> = (0..num_rows as u32).collect();
    parallel_sort_by(&mut row_order, threads, &|&a, &b| {
        cmp_key_rows(key_renders, a as usize, b as usize).then(a.cmp(&b))
    });
    let mut groups = vec![0u32; num_rows];
    let mut group = 0u32;
    let mut has_ties = false;
    for (pos, &row) in row_order.iter().enumerate() {
        if pos > 0 {
            if cmp_key_rows(key_renders, row_order[pos - 1] as usize, row as usize)
                == std::cmp::Ordering::Equal
            {
                has_ties = true;
            } else {
                group += 1;
            }
        }
        groups[row as usize] = group;
    }
    let num_groups = if num_rows == 0 { 0 } else { group as usize + 1 };
    RowRanks {
        groups,
        num_groups,
        has_ties,
    }
}

struct TieEntry {
    crank: u32,
    gidx: u32,
    source: (usize, usize),
}

/// Counting-scatters cells into rendered-key group order, breaking rendered-key
/// ties by `(column_rank, left_row)` to match `diff_cells`.
fn scatter_cells(
    chunks: Vec<(Vec<u32>, Vec<u32>)>,
    ranks: &RowRanks,
    total: usize,
) -> (Vec<(usize, usize)>, UInt32Array) {
    let mut offsets = vec![0usize; ranks.num_groups + 1];
    for (chunk_gidx, _) in &chunks {
        for &g in chunk_gidx {
            offsets[ranks.groups[g as usize] as usize + 1] += 1;
        }
    }
    for r in 1..=ranks.num_groups {
        offsets[r] += offsets[r - 1];
    }
    let mut cursor = offsets[..ranks.num_groups].to_vec();
    let mut sources = vec![(0usize, 0usize); total];
    let mut key_take = vec![0u32; total];
    let mut cranks = ranks.has_ties.then(|| vec![0u32; total]);
    for (chunk_idx, (chunk_gidx, chunk_crank)) in chunks.into_iter().enumerate() {
        for (local_row, (g, c)) in chunk_gidx.into_iter().zip(chunk_crank).enumerate() {
            let r = ranks.groups[g as usize] as usize;
            let pos = cursor[r];
            cursor[r] = pos + 1;
            sources[pos] = (chunk_idx, local_row);
            key_take[pos] = g;
            if let Some(cranks) = cranks.as_deref_mut() {
                cranks[pos] = c;
            }
        }
    }
    drop(cursor);
    let Some(cranks) = cranks else {
        return (sources, UInt32Array::from(key_take));
    };
    let mut scratch: Vec<TieEntry> = Vec::new();
    for bounds in offsets.windows(2) {
        let (lo, hi) = (bounds[0], bounds[1]);
        if hi - lo <= 1 {
            continue;
        }
        scratch.clear();
        scratch.extend((lo..hi).map(|i| TieEntry {
            crank: cranks[i],
            gidx: key_take[i],
            source: sources[i],
        }));
        scratch.sort_unstable_by_key(|entry| (entry.crank, entry.gidx));
        for (dst, entry) in (lo..hi).zip(&scratch) {
            key_take[dst] = entry.gidx;
            sources[dst] = entry.source;
        }
    }
    (sources, UInt32Array::from(key_take))
}

enum PreparedColumn {
    Key(ArrayRef),
    Cell(Vec<ArrayRef>),
}

impl PreparedColumn {
    /// Fixed-width keys and narrow cell columns shard safely; byte-view and
    /// variable-width keys stay single-pass to avoid variadic buffer
    /// duplication and skewed key-replication copies in `concat`.
    fn is_shardable(&self, total_rows: usize) -> bool {
        match self {
            PreparedColumn::Key(cast) => match cast.data_type() {
                DataType::Boolean => true,
                DataType::FixedSizeBinary(w) => {
                    usize::try_from(*w).is_ok_and(|w| w <= SHARD_MAX_AVG_BYTES)
                }
                dt => dt.is_primitive(),
            },
            PreparedColumn::Cell(parts) => {
                let bytes: usize = parts.iter().map(Array::get_array_memory_size).sum();
                bytes / total_rows.max(1) <= SHARD_MAX_AVG_BYTES
            }
        }
    }

    fn run_shard(
        &self,
        key_take: &UInt32Array,
        sources: &[(usize, usize)],
        lo: usize,
        hi: usize,
    ) -> Result<ArrayRef, TableDiffError> {
        match self {
            PreparedColumn::Key(cast) => {
                let slice = key_take.slice(lo, hi - lo);
                arrow_select::take::take(cast, &slice, None).map_err(|e| read_error(&e))
            }
            PreparedColumn::Cell(parts) => {
                let refs: Vec<&dyn Array> = parts.iter().map(AsRef::as_ref).collect();
                arrow_select::interleave::interleave(&refs, &sources[lo..hi])
                    .map_err(|e| read_error(&e))
            }
        }
    }
}

fn shard_range(total: usize, shards: usize, idx: usize) -> (usize, usize) {
    let base = total / shards;
    let rem = total % shards;
    let lo = idx * base + idx.min(rem);
    let len = base + usize::from(idx < rem);
    (lo, lo + len)
}

fn prepare_output_columns(
    left_keys: &RecordBatch,
    key_output_types: &[DataType],
    cell_columns: CellColumns,
) -> Result<Vec<PreparedColumn>, TableDiffError> {
    let mut cols = Vec::with_capacity(key_output_types.len() + 4);
    for (position, output_type) in key_output_types.iter().enumerate() {
        let decoded_column = decoded(left_keys.column(position))?;
        let cast = arrow_cast::cast(&decoded_column, output_type).map_err(|e| read_error(&e))?;
        cols.push(PreparedColumn::Key(cast));
    }
    cols.push(PreparedColumn::Cell(cell_columns.column));
    cols.push(PreparedColumn::Cell(cell_columns.old_value));
    cols.push(PreparedColumn::Cell(cell_columns.new_value));
    cols.push(PreparedColumn::Cell(cell_columns.change));
    Ok(cols)
}

fn run_single_sharded_column(
    col: PreparedColumn,
    key_take: &UInt32Array,
    sources: &[(usize, usize)],
    shards: usize,
) -> Result<ArrayRef, TableDiffError> {
    #[cfg(test)]
    SHARDED_OUTPUT_PASSES.with(|c| c.set(c.get() + 1));
    let total = sources.len();
    let parts = std::thread::scope(|scope| {
        let handles = (0..shards)
            .map(|shard_idx| {
                let col_ref = &col;
                let (lo, hi) = shard_range(total, shards, shard_idx);
                scope.spawn(move || col_ref.run_shard(key_take, sources, lo, hi))
            })
            .collect();
        join_results(handles)
    })?;
    drop(col);
    let refs: Vec<&dyn Array> = parts.iter().map(AsRef::as_ref).collect();
    arrow_select::concat::concat(&refs).map_err(|e| read_error(&e))
}

fn run_unsharded_columns(
    cols: Vec<PreparedColumn>,
    key_take: &UInt32Array,
    sources: &[(usize, usize)],
    threads: usize,
) -> Result<Vec<ArrayRef>, TableDiffError> {
    let total = sources.len();
    let workers = worker_count(total, PARALLEL_INTERLEAVE_MIN_ROWS, 1, threads).min(cols.len());
    if workers <= 1 {
        return cols
            .into_iter()
            .map(|col| col.run_shard(key_take, sources, 0, total))
            .collect();
    }
    let queue = Mutex::new(cols.into_iter().enumerate());
    let next_job = || queue.lock().unwrap_or_else(PoisonError::into_inner).next();
    let worker = || -> Result<Vec<(usize, ArrayRef)>, TableDiffError> {
        let mut done = Vec::new();
        while let Some((idx, col)) = next_job() {
            done.push((idx, col.run_shard(key_take, sources, 0, total)?));
        }
        Ok(done)
    };
    let parts = std::thread::scope(|scope| {
        let handles = (0..workers).map(|_| scope.spawn(worker)).collect();
        join_results(handles)
    })?;
    let mut ordered: Vec<(usize, ArrayRef)> = parts.into_iter().flatten().collect();
    ordered.sort_unstable_by_key(|&(idx, _)| idx);
    Ok(ordered.into_iter().map(|(_, col)| col).collect())
}

/// Builds key and cell output columns in parallel, sharding narrow fixed-key
/// outputs one column at a time and dropping each input chunk set before
/// `concat` so peak memory stays within `2x` the output.
fn build_output_columns(
    left_keys: &RecordBatch,
    key_output_types: &[DataType],
    key_take: &UInt32Array,
    cell_columns: CellColumns,
    sources: &[(usize, usize)],
    threads: usize,
    limits: ShardLimits,
) -> Result<Vec<ArrayRef>, TableDiffError> {
    let cols = prepare_output_columns(left_keys, key_output_types, cell_columns)?;
    let total = sources.len();
    let shards = worker_count(total, limits.min_rows, limits.chunk_rows, threads);
    if shards > 1 && cols.iter().all(|col| col.is_shardable(total)) {
        return cols
            .into_iter()
            .map(|col| run_single_sharded_column(col, key_take, sources, shards))
            .collect();
    }
    run_unsharded_columns(cols, key_take, sources, threads)
}

/// Orders emitted cells into `diff_cells`'s total order and builds the output
/// batch from `left_keys` and the per-worker cell arrays.
pub(crate) fn reorder_output(
    r: Reorder,
    key_output_types: &[DataType],
    out_schema: &SchemaRef,
    threads: usize,
) -> Result<RecordBatch, TableDiffError> {
    reorder_output_with_limits(
        r,
        key_output_types,
        out_schema,
        threads,
        DEFAULT_SHARD_LIMITS,
    )
}

fn reorder_output_with_limits(
    r: Reorder,
    key_output_types: &[DataType],
    out_schema: &SchemaRef,
    threads: usize,
    limits: ShardLimits,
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
    let ranks = compute_row_ranks(&key_renders, left_keys.num_rows(), threads);
    drop(key_renders);
    let (sources, key_take) = scatter_cells(chunks, &ranks, total_cells);
    drop(ranks);
    let columns = build_output_columns(
        &left_keys,
        key_output_types,
        &key_take,
        cell_columns,
        &sources,
        threads,
        limits,
    )?;
    RecordBatch::try_new(out_schema.clone(), columns).map_err(|e| read_error(&e))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::{
        ArrayRef, BooleanArray, FixedSizeBinaryArray, Int64Array, RecordBatch, StringArray,
        StringViewArray, UInt32Array,
    };
    use arrow_schema::{DataType, Field, Schema};

    use super::{
        CellColumnBuilders, CellColumns, Reorder, RowRanks, SHARDED_OUTPUT_PASSES, ShardLimits,
        compute_row_ranks, parallel_sort_by, reorder_output, reorder_output_with_limits,
        scatter_cells, shard_range, worker_count,
    };

    #[test]
    fn worker_count_respects_threshold_chunk_and_thread_bounds() {
        assert_eq!(worker_count(4_095, 4_096, 1_024, 8), 1);
        assert_eq!(worker_count(4_096, 4_096, 1_024, 1), 1);
        assert_eq!(worker_count(4_096, 4_096, 1_024, 8), 4);
        assert_eq!(worker_count(10_000, 4_096, 1_024, 6), 6);
        assert_eq!(worker_count(5_000, 4_096, 10_000, 4), 1);
    }

    #[test]
    fn parallel_sort_by_matches_std_sort_across_edge_cases_and_thread_counts() {
        let cmp = |a: &(u32, u32), b: &(u32, u32)| a.0.cmp(&b.0).then(a.1.cmp(&b.1));

        let mut empty: Vec<(u32, u32)> = Vec::new();
        parallel_sort_by(&mut empty, 4, &cmp);
        assert!(empty.is_empty());

        let mut single = vec![(7u32, 0u32)];
        parallel_sort_by(&mut single, 4, &cmp);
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
                parallel_sort_by(&mut actual, threads, &cmp);
                assert_eq!(actual, expected, "threads={threads}");
            }
        }
    }

    #[test]
    fn scatter_cells_orders_by_key_group_and_breaks_ties_by_crank_then_gidx() {
        let unique = RowRanks {
            groups: vec![2, 0, 1],
            num_groups: 3,
            has_ties: false,
        };
        let chunks = vec![(vec![0u32, 0], vec![0, 1]), (vec![2u32, 2], vec![0, 2])];
        let (sources, key_take) = scatter_cells(chunks, &unique, 4);
        assert_eq!(sources, [(1, 0), (1, 1), (0, 0), (0, 1)]);
        assert_eq!(key_take, UInt32Array::from(vec![2u32, 2, 0, 0]));

        let renders: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec![
            "1970-01-01",
            "1970-01-02",
            "1970-01-01",
        ]))];
        let tied = compute_row_ranks(&renders, 3, 2);
        assert!(tied.has_ties);
        assert_eq!(tied.groups, vec![0, 1, 0]);
        assert_eq!(tied.num_groups, 2);
        let tied_chunks = vec![
            (vec![2u32, 2], vec![0, 1]),
            (vec![0u32, 0, 1], vec![0, 1, 0]),
        ];
        let (tied_sources, tied_take) = scatter_cells(tied_chunks, &tied, 5);
        assert_eq!(tied_sources, [(1, 0), (0, 0), (1, 1), (0, 1), (1, 2)]);
        assert_eq!(tied_take, UInt32Array::from(vec![0u32, 2, 0, 2, 1]));
    }

    #[test]
    fn reorder_output_returns_empty_batch_when_no_cells_emitted() {
        let key_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let left_keys = RecordBatch::try_new(
            key_schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )
        .unwrap();
        let out_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("column", DataType::Utf8, false),
            Field::new("old_value", DataType::Utf8, true),
            Field::new("new_value", DataType::Utf8, true),
            Field::new("change", DataType::Utf8, false),
        ]));
        let reorder = Reorder {
            key_renders: vec![Arc::new(StringArray::from(vec!["1"]))],
            chunks: Vec::new(),
            total_cells: 0,
            cell_columns: CellColumns::with_capacity(0),
            left_keys,
        };
        let batch = reorder_output(reorder, &[DataType::Int64], &out_schema, 4).unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(batch.schema(), out_schema);
    }

    fn make_sharded_reorder(
        key_arr: ArrayRef,
        key_dt: DataType,
        out_dt: DataType,
        cell_width: usize,
    ) -> (Reorder, Arc<Schema>) {
        let n = key_arr.len();
        let key_schema = Arc::new(Schema::new(vec![Field::new("k", key_dt, true)]));
        let out_schema = Arc::new(Schema::new(vec![
            Field::new("k", out_dt, true),
            Field::new("column", DataType::Utf8, false),
            Field::new("old_value", DataType::Utf8, true),
            Field::new("new_value", DataType::Utf8, true),
            Field::new("change", DataType::Utf8, false),
        ]));
        let left_keys = RecordBatch::try_new(key_schema, vec![key_arr]).unwrap();
        let key_renders: Vec<ArrayRef> = vec![Arc::new(StringArray::from(
            (0..n).map(|i| format!("{:04}", n - i)).collect::<Vec<_>>(),
        ))];
        let mut cols = CellColumns::with_capacity(2);
        let mut chunks = Vec::new();
        for chunk_idx in 0..2usize {
            let mut b = CellColumnBuilders::with_capacity(n);
            let mut gidx = Vec::new();
            let mut crank = Vec::new();
            for i in (chunk_idx..n).step_by(2) {
                let old = (!i.is_multiple_of(3)).then(|| format!("{i:0>cell_width$}"));
                let new = (!i.is_multiple_of(5)).then(|| format!("{:0>cell_width$}", i + 1));
                b.push("v", old.as_deref(), new.as_deref(), "value_changed");
                gidx.push(u32::try_from(i).unwrap());
                crank.push(0);
            }
            chunks.push(cols.push_chunk(b.finish(gidx, crank)));
        }
        let reorder = Reorder {
            key_renders,
            chunks,
            total_cells: n,
            cell_columns: cols,
            left_keys,
        };
        (reorder, out_schema)
    }

    #[test]
    fn sharded_output_matches_unsharded_across_fixed_key_types() {
        for (total, shards) in [(10, 3), (17, 4), (32, 8), (5, 5)] {
            let mut covered = 0usize;
            for idx in 0..shards {
                let (lo, hi) = shard_range(total, shards, idx);
                assert_eq!(lo, covered);
                assert!(hi > lo);
                covered = hi;
            }
            assert_eq!(covered, total);
        }

        let n = 19usize;
        let test_limits = ShardLimits {
            min_rows: 2,
            chunk_rows: 2,
        };
        let fixed_narrow: ArrayRef = Arc::new(
            FixedSizeBinaryArray::try_from_iter((0..n).map(|i| [u8::try_from(i).unwrap(); 16]))
                .unwrap(),
        );
        let sharded_cases: Vec<(ArrayRef, DataType)> = vec![
            (
                Arc::new(Int64Array::from(
                    (0..n)
                        .map(|i| i64::try_from(i).unwrap())
                        .collect::<Vec<_>>(),
                )),
                DataType::Int64,
            ),
            (
                Arc::new(BooleanArray::from(
                    (0..n).map(|i| i % 2 == 0).collect::<Vec<_>>(),
                )),
                DataType::Boolean,
            ),
            (fixed_narrow, DataType::FixedSizeBinary(16)),
        ];
        for (key_arr, dt) in sharded_cases {
            let seq_before = SHARDED_OUTPUT_PASSES.with(std::cell::Cell::get);
            let (r_seq, out_schema) =
                make_sharded_reorder(key_arr.clone(), dt.clone(), dt.clone(), 6);
            let seq = reorder_output_with_limits(
                r_seq,
                std::slice::from_ref(&dt),
                &out_schema,
                1,
                test_limits,
            )
            .unwrap();
            assert_eq!(SHARDED_OUTPUT_PASSES.with(std::cell::Cell::get), seq_before);
            for threads in [2usize, 4, 8] {
                let before = SHARDED_OUTPUT_PASSES.with(std::cell::Cell::get);
                let (r_par, _) = make_sharded_reorder(key_arr.clone(), dt.clone(), dt.clone(), 6);
                let par = reorder_output_with_limits(
                    r_par,
                    std::slice::from_ref(&dt),
                    &out_schema,
                    threads,
                    test_limits,
                )
                .unwrap();
                assert_eq!(SHARDED_OUTPUT_PASSES.with(std::cell::Cell::get), before + 5);
                assert_eq!(par, seq);
            }
        }
    }

    #[test]
    fn unsharded_output_keeps_byte_view_buffers_and_wide_columns_single_pass() {
        let n = 19usize;
        let test_limits = ShardLimits {
            min_rows: 2,
            chunk_rows: 2,
        };
        let fixed_wide: ArrayRef = Arc::new(
            FixedSizeBinaryArray::try_from_iter((0..n).map(|i| [u8::try_from(i).unwrap(); 256]))
                .unwrap(),
        );
        let view_key: ArrayRef = Arc::new(StringViewArray::from(
            (0..n)
                .map(|i| format!("out-of-line-view-key-{i:04}"))
                .collect::<Vec<_>>(),
        ));
        let int_key: ArrayRef = Arc::new(Int64Array::from(
            (0..n)
                .map(|i| i64::try_from(i).unwrap())
                .collect::<Vec<_>>(),
        ));
        let unsharded_cases: Vec<(ArrayRef, DataType, usize)> = vec![
            (view_key, DataType::Utf8View, 6),
            (fixed_wide, DataType::FixedSizeBinary(256), 6),
            (int_key, DataType::Int64, 256),
        ];
        for (key_arr, dt, cell_w) in unsharded_cases {
            let (r_seq, out_schema) =
                make_sharded_reorder(key_arr.clone(), dt.clone(), dt.clone(), cell_w);
            let seq = reorder_output_with_limits(
                r_seq,
                std::slice::from_ref(&dt),
                &out_schema,
                1,
                test_limits,
            )
            .unwrap();
            let before = SHARDED_OUTPUT_PASSES.with(std::cell::Cell::get);
            let (r_par, _) = make_sharded_reorder(key_arr, dt.clone(), dt.clone(), cell_w);
            let par = reorder_output_with_limits(
                r_par,
                std::slice::from_ref(&dt),
                &out_schema,
                4,
                test_limits,
            )
            .unwrap();
            assert_eq!(SHARDED_OUTPUT_PASSES.with(std::cell::Cell::get), before);
            assert_eq!(par, seq);
            if dt == DataType::Utf8View {
                assert_eq!(
                    par.column(0).as_string_view().data_buffers().len(),
                    seq.column(0).as_string_view().data_buffers().len()
                );
            }
        }
    }
}
