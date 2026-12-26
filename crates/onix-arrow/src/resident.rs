//! Zero-spill parallel row diff orchestration for resident (`MemoryInput`) tables.
//!
//! When both sides are already in memory with uniform batch schemas fitting
//! `u32` indices, this module avoids temporary IPC partition spills and the
//! left-side re-read: hashing records flat `u64` row offsets and
//! `resident_cells::diff_cells_resident` resolves changed rows to `(batch, row)`
//! pairs before comparing directly against the resident batches.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use arrow_array::{ArrayRef, Int64Array, RecordBatch, UInt32Array};
use arrow_schema::{DataType, Schema, SchemaRef};

use crate::cell_reorder::parallel_sort_by;
use crate::error::TableDiffError;
use crate::resident_cells::diff_cells_resident;
use crate::row_diff::{
    CellDiff, FirstRow, HashConfig, INDEX_BUCKET_ROWS, MAX_PEEK_BYTES, MemberPass, ROW_DIFFERS,
    RowCounts, RowDiff, SideColumns, TableInput, bucket_of, concat_or_empty, decoded,
    for_each_chunk, hash_batch_row_pairs, indices_schema, join_results, key_only_schema,
    min_parallel_rows, owned_batch, partition_count, partition_of, read_error, unshared_batch,
};

struct ResidentSides<'a> {
    left: &'a [RecordBatch],
    right: &'a [RecordBatch],
}

impl<'a> ResidentSides<'a> {
    fn try_from_inputs(
        left: &'a impl TableInput,
        right: &'a impl TableInput,
        left_schema: &Schema,
        right_schema: &Schema,
    ) -> Option<Self> {
        let left_batches = left.resident_batches()?;
        let right_batches = right.resident_batches()?;
        if !fits_u32_layout(left_batches) || !fits_u32_layout(right_batches) {
            return None;
        }
        if !schemas_match(left_batches, left_schema) || !schemas_match(right_batches, right_schema)
        {
            return None;
        }
        Some(Self {
            left: left_batches,
            right: right_batches,
        })
    }
}

fn fits_u32_layout(batches: &[RecordBatch]) -> bool {
    u32::try_from(batches.len()).is_ok()
        && batches.iter().all(|b| u32::try_from(b.num_rows()).is_ok())
}

fn schemas_match(batches: &[RecordBatch], expected: &Schema) -> bool {
    batches.iter().all(|b| b.schema().as_ref() == expected)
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

pub(crate) struct SideLayout {
    pub(crate) batches: Vec<RecordBatch>,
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
    pub(crate) fn locate(&self, at: u64) -> (u32, u32) {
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

struct BuiltPartition {
    part: Vec<IndexedRow>,
    dir: Vec<usize>,
    bits: u32,
    counts: Vec<AtomicU64>,
    right_locs: Vec<AtomicU64>,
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
                    scope.spawn(move || -> Result<BuiltPartition, TableDiffError> {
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
                        let counts = (0..part.len()).map(|_| AtomicU64::new(0)).collect();
                        let right_locs = (0..part.len()).map(|_| AtomicU64::new(0)).collect();
                        Ok(BuiltPartition {
                            part,
                            dir,
                            bits,
                            counts,
                            right_locs,
                        })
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
        for item in built {
            index.parts.push(item.part);
            index.dirs.push(item.dir);
            index.bits.push(item.bits);
            index.counts.push(item.counts);
            index.right_locs.push(item.right_locs);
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

/// Shared parallel chunk-hashing driver for both resident sides.
fn hash_side_chunks<S>(
    layout: &SideLayout,
    columns: &SideColumns,
    config: &HashConfig<'_>,
    init_state: &(impl Fn() -> S + Sync),
    on_batch: &(impl Fn(&mut S, u64, &[(u128, u128, bool)]) + Sync),
    on_finish: &(impl Fn(S) + Sync),
) -> Result<HashSet<u128>, TableDiffError> {
    #[cfg(test)]
    crate::row_diff::record_parallel_hash_pass();
    let chunks = layout.chunks();
    if chunks.is_empty() {
        return Ok(HashSet::new());
    }
    let next = AtomicUsize::new(0);
    let workers = config.threads.min(chunks.len()).max(1);
    let nulls_out = Mutex::new(HashSet::new());

    std::thread::scope(|scope| {
        let handles = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<(), TableDiffError> {
                    let mut state = init_state();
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
                        for &(key_hash, _, key_is_null) in &pairs {
                            if key_is_null {
                                local_nulls.insert(key_hash);
                            }
                        }
                        on_batch(&mut state, *at, &pairs);
                    }
                    on_finish(state);
                    if !local_nulls.is_empty() {
                        nulls_out
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .extend(local_nulls);
                    }
                    Ok(())
                })
            })
            .collect();
        join_results(handles)
    })?;

    Ok(nulls_out
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner))
}

fn hash_left_resident(
    layout: &SideLayout,
    columns: &SideColumns,
    config: &HashConfig<'_>,
    partitions: usize,
) -> Result<(Vec<Vec<IndexedRow>>, HashSet<u128>), TableDiffError> {
    let parts_out: Vec<Mutex<Vec<IndexedRow>>> =
        (0..partitions).map(|_| Mutex::new(Vec::new())).collect();
    let nulls = hash_side_chunks(
        layout,
        columns,
        config,
        &|| (0..partitions).map(|_| Vec::new()).collect::<Vec<_>>(),
        &|local, at, pairs| {
            for (row, &(key_hash, row_hash, _)) in pairs.iter().enumerate() {
                local[partition_of(key_hash, partitions)].push(IndexedRow {
                    key_hash,
                    row_hash,
                    at: at + row as u64,
                });
            }
        },
        &|local| {
            for (part, mut rows) in parts_out.iter().zip(local) {
                if !rows.is_empty() {
                    part.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .append(&mut rows);
                }
            }
        },
    )?;
    let parts = parts_out
        .into_iter()
        .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner))
        .collect();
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
    let absent_out: Vec<Mutex<HashMap<u128, FirstRow>>> = (0..partitions)
        .map(|_| Mutex::new(HashMap::new()))
        .collect();
    let nulls = hash_side_chunks(
        layout,
        columns,
        config,
        &|| vec![Vec::<(u128, u64)>::new(); partitions],
        &|absent_buf, at, pairs| {
            for (row, &(key_hash, row_hash, _)) in pairs.iter().enumerate() {
                let row_at = at + row as u64;
                if index.tally(key_hash, row_hash, row_at) {
                    absent_buf[partition_of(key_hash, partitions)].push((key_hash, row_at));
                }
            }
            for (part, rows) in absent_out.iter().zip(absent_buf.iter_mut()) {
                if !rows.is_empty() {
                    record_absent_rows(part, rows);
                    rows.clear();
                }
            }
        },
        &|_| {},
    )?;
    let absent = absent_out
        .into_iter()
        .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner))
        .collect();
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
pub(crate) fn take_resident_rows(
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

/// Runs the zero-spill parallel row diff when both inputs are large, uniform,
/// and resident in memory; returns `Ok(None)` to let the caller take the
/// sequential or streaming spill path.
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
    let left_schema = left.schema();
    let right_schema = right.schema();
    let Some(sides) = ResidentSides::try_from_inputs(left, right, &left_schema, &right_schema)
    else {
        return Ok(None);
    };
    if !(side_is_large(sides.left) || side_is_large(sides.right)) {
        return Ok(None);
    }
    diff_rows_resident(&sides, &left_schema, &right_schema, config, member, cells).map(Some)
}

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
    let (null_key_count, classified) = crate::pass!("hash and classify (resident)", {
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
    let (rows_removed, rows_added, duplicate_keys) = crate::pass!("materialize (resident)", {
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

    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};

    use super::{IndexedRow, ResidentKeyIndex, SideLayout};
    use crate::resident_cells::cell_resident_passes;
    use crate::{MemoryInput, TableDiffOptions, diff_tables};

    #[test]
    fn resident_handles_empty_sides_and_multi_batch_layout() {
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
    fn resident_one_large_side_dictionary_fallback_and_index_bits() {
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

        // Dictionary-encoded value columns run on the resident path via O(1)
        // dictionary-value lookup without decoding the full column.
        let dict_dt = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let dict_sch = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("d", dict_dt.clone(), false),
        ]));
        let make_dict = |vals: &[&str]| {
            let s: ArrayRef = Arc::new(StringArray::from(vals.to_vec()));
            let d = arrow_cast::cast(&s, &dict_dt).unwrap();
            let ids: ArrayRef = Arc::new(Int64Array::from(
                (0..i64::try_from(vals.len()).unwrap()).collect::<Vec<_>>(),
            ));
            MemoryInput::new(
                dict_sch.clone(),
                vec![RecordBatch::try_new(dict_sch.clone(), vec![ids, d]).unwrap()],
            )
        };
        crate::row_diff::set_min_parallel_rows_override(Some(0));
        let res_before = cell_resident_passes();
        let diff =
            diff_tables(&make_dict(&["a", "b"]), &make_dict(&["a", "c"]), &opts_par).unwrap();
        crate::row_diff::set_min_parallel_rows_override(None);
        assert_eq!(cell_resident_passes(), res_before + 1);
        assert_eq!(diff.summary().cells_changed, 1);

        let parts = vec![
            (0..5u64)
                .map(|i| IndexedRow {
                    key_hash: u128::from(i),
                    row_hash: 0,
                    at: i,
                })
                .collect(),
            (0..512u64)
                .map(|i| IndexedRow {
                    key_hash: u128::from(i),
                    row_hash: 0,
                    at: i,
                })
                .collect(),
        ];
        let index = ResidentKeyIndex::build(parts).unwrap();
        assert_eq!(index.bits, vec![0, 6]);
    }

    #[test]
    fn resident_handles_one_sided_dict_and_falls_back_on_mismatched_schema() {
        let dict_dt = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let dict_sch = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("d", dict_dt.clone(), true),
        ]));
        let plain_sch = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("d", DataType::Utf8, true),
        ]));
        let make_dict = |vals: &[Option<&str>]| {
            let s: ArrayRef = Arc::new(StringArray::from(vals.to_vec()));
            let d = arrow_cast::cast(&s, &dict_dt).unwrap();
            let ids: ArrayRef = Arc::new(Int64Array::from(
                (0..i64::try_from(vals.len()).unwrap()).collect::<Vec<_>>(),
            ));
            MemoryInput::new(
                dict_sch.clone(),
                vec![RecordBatch::try_new(dict_sch.clone(), vec![ids, d]).unwrap()],
            )
        };
        let make_plain = |vals: &[Option<&str>]| {
            let s: ArrayRef = Arc::new(StringArray::from(vals.to_vec()));
            let ids: ArrayRef = Arc::new(Int64Array::from(
                (0..i64::try_from(vals.len()).unwrap()).collect::<Vec<_>>(),
            ));
            MemoryInput::new(
                plain_sch.clone(),
                vec![RecordBatch::try_new(plain_sch.clone(), vec![ids, s]).unwrap()],
            )
        };
        let opts_seq = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(1).unwrap())
            .unwrap();
        let opts_par = TableDiffOptions::new(vec!["id".to_string()])
            .with_threads(NonZeroUsize::new(4).unwrap())
            .unwrap();
        crate::row_diff::set_min_parallel_rows_override(Some(0));
        for (l, r) in [
            (
                make_dict(&[Some("a"), Some("b"), None, Some("d")]),
                make_plain(&[Some("a"), Some("c"), Some("x"), None]),
            ),
            (
                make_plain(&[Some("a"), Some("b"), None, Some("d")]),
                make_dict(&[Some("a"), Some("c"), Some("x"), None]),
            ),
        ] {
            let res_before = cell_resident_passes();
            let seq = diff_tables(&l, &r, &opts_seq).unwrap();
            let par = diff_tables(&l, &r, &opts_par).unwrap();
            assert_eq!(cell_resident_passes(), res_before + 1);
            assert_eq!(par.cells_changed(), seq.cells_changed());
        }
        let bad = MemoryInput::new(
            plain_sch.clone(),
            vec![
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![
                        Field::new("id", DataType::Int64, false),
                        Field::new("d", DataType::Int64, false),
                    ])),
                    vec![
                        Arc::new(Int64Array::from(vec![0])),
                        Arc::new(Int64Array::from(vec![1])),
                    ],
                )
                .unwrap(),
            ],
        );
        let res_before = cell_resident_passes();
        for (l, r) in [
            (&make_plain(&[Some("a")]), &bad),
            (&bad, &make_plain(&[Some("a")])),
        ] {
            let _ = diff_tables(l, r, &opts_par);
            assert_eq!(cell_resident_passes(), res_before);
        }
        crate::row_diff::set_min_parallel_rows_override(None);
    }
}
