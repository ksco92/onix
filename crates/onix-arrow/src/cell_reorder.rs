//! Columnar cell-pass builders and parallel sort/scatter/interleave output
//! assembly for the partitioned row diff (`row_diff::diff_cells_streaming`).

use std::sync::{Arc, Mutex, PoisonError};

use arrow_array::builder::StringBuilder;
use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array};
use arrow_schema::{DataType, SchemaRef};

use crate::error::TableDiffError;
use crate::row_diff::{cmp_key_rows, decoded, join_results, read_error};

pub(crate) const PARALLEL_SORT_MIN_LEN: usize = 8_192;
pub(crate) const PARALLEL_INTERLEAVE_MIN_ROWS: usize = 4_096;

/// Returns the bounded worker count for a parallelizable loop of `rows` items,
/// falling back to `1` below `min_rows` or when `threads <= 1`.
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

/// One worker's emitted changed cells in columnar form, with each cell's global
/// left-row index and left-schema column rank.
pub(crate) struct WorkerCells {
    pub(crate) gidx: Vec<u32>,
    pub(crate) crank: Vec<u32>,
    pub(crate) column: ArrayRef,
    pub(crate) old_value: ArrayRef,
    pub(crate) new_value: ArrayRef,
    pub(crate) change: ArrayRef,
}

/// Per-worker builders for the four non-key output columns (`column`,
/// `old_value`, `new_value`, `change`).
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

/// The four non-key output columns, one array per non-empty worker chunk,
/// interleaved into the sorted output in [`reorder_output`].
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

/// The output columns and chunk index metadata the final reorder needs.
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

/// Key-group rank of every changed row: rows with identical rendered keys share
/// a group so tie-breaking falls through to `(column_rank, left_row)`.
struct RowRanks {
    groups: Vec<u32>,
    num_groups: usize,
    has_ties: bool,
}

// `num_rows` fits `u32`, checked in `diff_members_parallel`.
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

/// Counting-scatters every emitted cell into rendered-key group order; when two
/// distinct changed keys render identically (`ranks.has_ties`), orders each
/// multi-cell group by `(column_rank, left_row)` to match `diff_cells`.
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
    if !ranks.has_ties {
        for (chunk_idx, (chunk_gidx, _)) in chunks.into_iter().enumerate() {
            for (local_row, g) in chunk_gidx.into_iter().enumerate() {
                let r = ranks.groups[g as usize] as usize;
                let pos = cursor[r];
                cursor[r] = pos + 1;
                sources[pos] = (chunk_idx, local_row);
                key_take[pos] = g;
            }
        }
        return (sources, UInt32Array::from(key_take));
    }

    let mut cranks = vec![0u32; total];
    for (chunk_idx, (chunk_gidx, chunk_crank)) in chunks.into_iter().enumerate() {
        for (local_row, (g, c)) in chunk_gidx.into_iter().zip(chunk_crank).enumerate() {
            let r = ranks.groups[g as usize] as usize;
            let pos = cursor[r];
            cursor[r] = pos + 1;
            sources[pos] = (chunk_idx, local_row);
            key_take[pos] = g;
            cranks[pos] = c;
        }
    }
    drop(cursor);
    let mut scratch: Vec<(u32, u32, (usize, usize))> = Vec::new();
    for bounds in offsets.windows(2) {
        let (lo, hi) = (bounds[0], bounds[1]);
        if hi - lo <= 1 {
            continue;
        }
        scratch.clear();
        scratch.extend((lo..hi).map(|i| (cranks[i], key_take[i], sources[i])));
        scratch.sort_unstable_by_key(|&(c, g, _)| (c, g));
        for (dst, &(_, g, src)) in (lo..hi).zip(&scratch) {
            key_take[dst] = g;
            sources[dst] = src;
        }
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

/// Builds every output column (`key_output_types` via `take`, four cell columns
/// via `interleave`), running independent columns concurrently across up to
/// `min(threads, columns)` workers. Each cell column moves its per-worker chunk
/// arrays into its job and drops them as soon as `interleave` finishes, keeping
/// concurrent peak memory within `2x` the rendered cell output.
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

/// Orders emitted cells into `diff_cells`'s total order and builds the output
/// batch: typed key columns `take`n from `left_keys`, then the four cell
/// columns `interleave`d from their per-worker arrays.
pub(crate) fn reorder_output(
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
    )?;
    RecordBatch::try_new(out_schema.clone(), columns).map_err(|e| read_error(&e))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, UInt32Array};
    use arrow_schema::{DataType, Field, Schema};

    use super::{
        CellColumns, Reorder, RowRanks, compute_row_ranks, parallel_sort_by, reorder_output,
        scatter_cells, worker_count,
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
        // Without ties: each row maps to its own group and preserves chunk emission order.
        let unique = RowRanks {
            groups: vec![2, 0, 1],
            num_groups: 3,
            has_ties: false,
        };
        let chunks = vec![(vec![0u32, 0], vec![0, 1]), (vec![2u32, 2], vec![0, 2])];
        let (sources, key_take) = scatter_cells(chunks, &unique, 4);
        assert_eq!(sources, [(1, 0), (1, 1), (0, 0), (0, 1)]);
        assert_eq!(key_take, UInt32Array::from(vec![2u32, 2, 0, 0]));

        // With ties: gidx 0 and gidx 2 share rendered key "1970-01-01" (group 0),
        // gidx 1 has "1970-01-02" (group 1). Output orders by (group, crank, gidx).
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
}
