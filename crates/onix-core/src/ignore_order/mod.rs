//! `DeepDiff(..., ignore_order=True)`'s list-matching algorithm, called
//! from [`crate::diff::array_diff`] whenever
//! [`crate::diff::DiffOptions::ignore_order`] is set. See
//! `docs/design/ignore-order.md` for the full algorithm.
//!
//! - **Hash** — reduce each list to a canonical equivalence key per item.
//! - **Pair** — gate on overlap, then greedily match by structural distance.
//! - **Distance** — rank candidate pairs; never an equality check.

mod dist_id;
mod distance;
mod fxhash;
mod hash;
mod memo;
mod pairing;

pub(crate) use memo::IgnoreOrderMemo;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

use crate::diff::{DiffOptions, check_traversal_depth, diff_at, max_depth_error, scoped};
use crate::error::Error;
use crate::path::PathSegment;
use crate::report::Report;
use crate::value::Value;

use dist_id::dist_id;
use distance::{count_diff_leaves, item_length_cached};
use fxhash::{HashMap, HashSet};
use hash::{HashedList, ItemKeyId};
use pairing::compute_pairs;

#[derive(Clone, Copy)]
pub(super) struct DiffCtx<'a, 'r> {
    pub(super) opts: &'a DiffOptions,
    pub(super) memo: &'a IgnoreOrderMemo<'r>,
}

pub(crate) use distance::{
    is_below_threshold_to_diff_deeper, item_length, match_dict_keys, type_change_leaf_length,
};
pub(crate) use hash::set_difference;
#[cfg(test)]
pub(crate) use hash::set_member_digest;

/// `cutoff_intersection_for_pairs`'s default (`DeepDiff`'s own name;
/// `CUTOFF_INTERSECTION_FOR_PAIRS_DEFAULT`, diff.py): the get-pairs gate threshold.
const CUTOFF_INTERSECTION_FOR_PAIRS: f64 = 0.7;

struct MatchedLists<'a> {
    t1: HashedList<'a>,
    t2: HashedList<'a>,
    hashes_added: Vec<ItemKeyId>,
    hashes_removed: Vec<ItemKeyId>,
    pairs: HashMap<ItemKeyId, ItemKeyId>,
}

/// `DeepDiff`'s `_diff_iterable_with_deephash` (diff.py) for one list level.
pub(crate) fn ignore_order_array_diff(
    path: &mut Vec<PathSegment>,
    a: &[Value],
    b: &[Value],
    depth: usize,
    opts: &DiffOptions,
    memo: &IgnoreOrderMemo,
) -> Result<Report, Error> {
    #[cfg(test)]
    memo.record_node_walk();

    // Every item will be structurally hashed (`item_key_id`, native recursion)
    // and, if left unpaired, cloned whole into the Report — both unbounded
    // native recursion unless validated first. See `docs/design/ignore-order.md`'s
    // "Depth safety" section. Checked at each side's own eventual path (its
    // own original index) so a MaxDepthExceeded error points at exactly the
    // item that tripped it.
    for (idx, item) in a.iter().enumerate() {
        scoped(path, PathSegment::Index(idx), |path| {
            check_value_depth_cached(path, item, depth + 1, opts.max_depth, memo)
        })?;
    }
    for (idx, item) in b.iter().enumerate() {
        scoped(path, PathSegment::Index(idx), |path| {
            check_value_depth_cached(path, item, depth + 1, opts.max_depth, memo)
        })?;
    }

    let ctx = DiffCtx { opts, memo };
    let MatchedLists {
        t1,
        t2,
        hashes_added,
        hashes_removed,
        pairs,
    } = match match_hashed_lists(a, b, depth, ctx) {
        Ok(matched) => matched,
        Err(error) => return Err(*error.under(path)),
    };

    let mut report = Report::new();
    let mut consumed_removed: HashSet<ItemKeyId> = HashSet::default();

    for &added_key in &hashes_added {
        let (new_idx, new_value) = t2.get(added_key);

        if let Some(&removed_key) = pairs.get(&added_key) {
            consumed_removed.insert(removed_key);
            let (old_idx, old_value) = t1.get(removed_key);
            let prefix_depth = path.len();
            let sub_report = scoped(path, PathSegment::Index(old_idx), |path| {
                let mut sub = diff_at(path, old_value, new_value, depth, opts, memo)?;
                // Merges this pair's own add/remove collision before
                // retagging; independent of the whole-tree merge pass.
                sub.merge_mutual_add_removes();
                if old_idx != new_idx {
                    sub.retag_new_path(prefix_depth, new_idx);
                }
                Ok::<Report, Error>(sub)
            })?;
            report.merge(sub_report);
        } else {
            scoped(path, PathSegment::Index(new_idx), |path| {
                report.insert_iterable_item_added(path.clone(), new_value.clone());
            });
        }
    }

    for &removed_key in &hashes_removed {
        if consumed_removed.contains(&removed_key) {
            continue;
        }
        let (old_idx, old_value) = t1.get(removed_key);
        scoped(path, PathSegment::Index(old_idx), |path| {
            report.insert_iterable_item_removed(path.clone(), old_value.clone());
        });
    }

    Ok(report)
}

/// `Report`-free leaf count matching [`ignore_order_array_diff`] followed by
/// `merge_mutual_add_removes` and `distance_leaf_length`, reusing memoized
/// container-pair leaf counts instead of rebuilding child reports.
pub(super) fn count_ignore_order_array_diff_leaves(
    a: &[Value],
    b: &[Value],
    depth: usize,
    ctx: DiffCtx<'_, '_>,
) -> Result<usize, Box<Error>> {
    #[cfg(test)]
    ctx.memo.record_node_walk();

    for (idx, item) in a.iter().enumerate() {
        let seg = [PathSegment::Index(idx)];
        check_value_depth_cached(&seg, item, depth + 1, ctx.opts.max_depth, ctx.memo)
            .map_err(Box::new)?;
    }
    for (idx, item) in b.iter().enumerate() {
        let seg = [PathSegment::Index(idx)];
        check_value_depth_cached(&seg, item, depth + 1, ctx.opts.max_depth, ctx.memo)
            .map_err(Box::new)?;
    }

    let MatchedLists {
        t1,
        t2,
        hashes_added,
        hashes_removed,
        pairs,
    } = match_hashed_lists(a, b, depth, ctx)?;

    let mut total = 0;
    let mut consumed_removed: HashSet<ItemKeyId> = HashSet::default();
    let mut unpaired_added_indices: HashSet<usize> = HashSet::default();

    for &added_key in &hashes_added {
        let (new_idx, new_value) = t2.get(added_key);

        if let Some(&removed_key) = pairs.get(&added_key) {
            consumed_removed.insert(removed_key);
            let (old_idx, old_value) = t1.get(removed_key);
            check_traversal_depth(&[PathSegment::Index(old_idx)], depth, ctx.opts.max_depth)
                .map_err(Box::new)?;
            let cached_leaves = if ctx.memo.caching_enabled()
                && ctx.memo.is_container_key(removed_key)
                && ctx.memo.is_container_key(added_key)
            {
                ctx.memo
                    .get(&(dist_id(old_value, ctx.memo), dist_id(new_value, ctx.memo)))
                    .map(|entry| entry.diff_length)
            } else {
                None
            };
            total += match cached_leaves {
                Some(leaves) => leaves,
                None => count_diff_leaves(old_value, new_value, depth, ctx)
                    .map_err(|error| error.under(&[PathSegment::Index(old_idx)]))?,
            };
        } else {
            unpaired_added_indices.insert(new_idx);
            total += item_length_cached(new_value, ctx.memo);
        }
    }

    for &removed_key in &hashes_removed {
        if consumed_removed.contains(&removed_key) {
            continue;
        }
        let (old_idx, old_value) = t1.get(removed_key);
        // A removed item at an unpaired added item's index merges into one
        // `values_changed`, whose leaf length keeps only `new_value`.
        if !unpaired_added_indices.contains(&old_idx) {
            total += item_length_cached(old_value, ctx.memo);
        }
    }

    Ok(total)
}

fn match_hashed_lists<'a>(
    a: &'a [Value],
    b: &'a [Value],
    depth: usize,
    ctx: DiffCtx<'_, '_>,
) -> Result<MatchedLists<'a>, Box<Error>> {
    let t1 = HashedList::build(a, ctx.memo);
    let t2 = HashedList::build(b, ctx.memo);

    let hashes_added: Vec<ItemKeyId> = t2
        .distinct_order
        .iter()
        .copied()
        .filter(|&key| !t1.contains(key))
        .collect();
    let hashes_removed: Vec<ItemKeyId> = t1
        .distinct_order
        .iter()
        .copied()
        .filter(|&key| !t2.contains(key))
        .collect();

    #[allow(
        clippy::cast_precision_loss,
        reason = "distinct-hash counts are bounded by list length, far under f64's exact-integer range"
    )]
    let get_pairs = {
        let ratio = (hashes_added.len() + hashes_removed.len()) as f64
            / (t1.distinct_order.len() + t2.distinct_order.len() + 1) as f64;
        ratio <= CUTOFF_INTERSECTION_FOR_PAIRS
    };

    let pairs = if get_pairs {
        compute_pairs(&hashes_added, &hashes_removed, &t1, &t2, depth, ctx)?
    } else {
        HashMap::default()
    };

    Ok(MatchedLists {
        t1,
        t2,
        hashes_added,
        hashes_removed,
        pairs,
    })
}

enum DepthFrame<'a> {
    Enter(&'a Value, usize),
    Exit(&'a Value, usize),
}

fn note_if_token(value: &Value, memo: &IgnoreOrderMemo) {
    if let Value::Object(map) = value
        && map.token_identity().is_some()
    {
        memo.mark_token_seen();
    }
}

/// Iterative depth check using `memo`'s pinned-node height cache: returns
/// `Ok(())` when `value`'s nesting fits `max_depth.saturating_sub(depth)`,
/// stopping as soon as any path exceeds the budget.
fn check_value_depth_cached(
    path: &[PathSegment],
    value: &Value,
    depth: usize,
    max_depth: usize,
    memo: &IgnoreOrderMemo,
) -> Result<(), Error> {
    let limit = max_depth.saturating_sub(depth);
    note_if_token(value, memo);
    let root_children = value.children();
    if !root_children.is_container() {
        return Ok(());
    }
    if let Some(height) = memo.cached_height(value) {
        return if height > limit {
            Err(max_depth_error(path, max_depth))
        } else {
            Ok(())
        };
    }
    if root_children.len() == 0 {
        memo.cache_height(value, 0);
        return Ok(());
    }

    let mut stack = vec![DepthFrame::Enter(value, 0)];
    let mut heights: Vec<usize> = Vec::new();

    while let Some(frame) = stack.pop() {
        match frame {
            DepthFrame::Enter(node, rel_depth) => {
                note_if_token(node, memo);
                let children = node.children();
                if !children.is_container() {
                    heights.push(0);
                    continue;
                }
                let cached = memo.cached_height(node);
                if cached.is_some_and(|height| rel_depth.saturating_add(height) > limit) {
                    return Err(max_depth_error(path, max_depth));
                }
                if let Some(height) = cached {
                    heights.push(height);
                    continue;
                }
                #[cfg(test)]
                memo.record_node_walk();
                let child_count = children.len();
                if child_count == 0 {
                    memo.cache_height(node, 0);
                    heights.push(0);
                    continue;
                }
                if rel_depth >= limit {
                    return Err(max_depth_error(path, max_depth));
                }
                stack.push(DepthFrame::Exit(node, child_count));
                stack.extend(children.map(|item| DepthFrame::Enter(item, rel_depth + 1)));
            }
            DepthFrame::Exit(node, child_count) => {
                let start = heights.len() - child_count;
                let height = 1 + heights.drain(start..).max().unwrap_or(0);
                memo.cache_height(node, height);
                heights.push(height);
            }
        }
    }

    Ok(())
}
