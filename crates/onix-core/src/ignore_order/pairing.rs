//! The get-pairs distance cutoff and the greedy candidate pairing ([`compute_pairs`]) it feeds:
//! `DeepDiff`'s `_get_most_in_common_pairs_in_iterables`.

use std::collections::BTreeMap;

use crate::diff::DiffOptions;
use crate::error::Error;
use crate::path::PathSegment;

use super::IgnoreOrderMemo;
use super::distance::{Distance, rough_distance};
use super::fxhash::{HashMap, HashSet};
use super::hash::{DistId, HashedList, ItemKeyId, dist_id};
use super::memo::CachedDistance;

/// `DeepDiff`'s `cutoff_distance_for_pairs` default: a candidate pair whose [`rough_distance`] is
/// `>=` this is rejected.
pub(crate) const CUTOFF_DISTANCE_FOR_PAIRS: f64 = 0.3;

/// The removed-hash candidates for one added hash, grouped by exact [`Distance`]. See
/// `docs/design/ignore-order.md`, "Pair".
#[derive(Default)]
struct AddedCandidates {
    buckets: HashMap<Distance, Vec<ItemKeyId>>,
}

impl AddedCandidates {
    /// Appends `removed_hash` to the bucket for `dist`, creating it if this
    /// is the first candidate at this exact distance for this added hash.
    fn push(&mut self, dist: Distance, removed_hash: ItemKeyId) {
        self.buckets.entry(dist).or_default().push(removed_hash);
    }
}

/// `DeepDiff`'s `_get_most_in_common_pairs_in_iterables`: greedy pairing of `(added, removed)`
/// candidates within [`CUTOFF_DISTANCE_FOR_PAIRS`], draining distance buckets ascending and each
/// bucket LIFO with no `break`. See `docs/design/ignore-order.md`, "Pair".
pub(crate) fn compute_pairs(
    hashes_added: &[ItemKeyId],
    hashes_removed: &[ItemKeyId],
    t1: &HashedList<'_>,
    t2: &HashedList<'_>,
    depth: usize,
    opts: &DiffOptions,
    memo: &IgnoreOrderMemo,
) -> Result<HashMap<ItemKeyId, ItemKeyId>, Box<Error>> {
    let mut most_in_common_pairs: HashMap<ItemKeyId, AddedCandidates> = HashMap::default();
    let mut distances_to_from_hashes: BTreeMap<Distance, Vec<ItemKeyId>> = BTreeMap::new();

    // Container candidates get one hash-consed `DistId` each (issue #31).
    let caching = memo.caching_enabled();
    let added_dist: Vec<Option<DistId>> = hashes_added
        .iter()
        .map(|&key| (caching && memo.is_container_key(key)).then(|| dist_id(t2.get(key).1, memo)))
        .collect();
    let removed_dist: Vec<Option<DistId>> = hashes_removed
        .iter()
        .map(|&key| (caching && memo.is_container_key(key)).then(|| dist_id(t1.get(key).1, memo)))
        .collect();

    for (added_idx, &added_key) in hashes_added.iter().enumerate() {
        let (_, added_value) = t2.get(added_key);
        for (removed_idx, &removed_key) in hashes_removed.iter().enumerate() {
            let (old_idx, removed_value) = t1.get(removed_key);
            let cache_key = removed_dist[removed_idx].zip(added_dist[added_idx]);
            let distance = pair_distance(
                removed_value,
                added_value,
                cache_key,
                old_idx,
                depth,
                opts,
                memo,
            )?;
            if distance >= CUTOFF_DISTANCE_FOR_PAIRS {
                continue;
            }

            let dist = Distance(distance);
            let candidates = most_in_common_pairs.entry(added_key).or_default();
            let is_new_bucket = !candidates.buckets.contains_key(&dist);
            candidates.push(dist, removed_key);
            if is_new_bucket {
                distances_to_from_hashes
                    .entry(dist)
                    .or_default()
                    .push(added_key);
            }
        }
    }

    Ok(drain_greedy_pairs(
        &mut most_in_common_pairs,
        &mut distances_to_from_hashes,
    ))
}

fn pair_distance(
    removed_value: &crate::value::Value,
    added_value: &crate::value::Value,
    cache_key: Option<(DistId, DistId)>,
    old_idx: usize,
    depth: usize,
    opts: &DiffOptions,
    memo: &IgnoreOrderMemo,
) -> Result<f64, Box<Error>> {
    if let Some(cached) = cache_key.and_then(|key| memo.get(&key)) {
        return Ok(cached.distance);
    }
    let (computed, diff_length) = rough_distance(
        removed_value,
        added_value,
        CUTOFF_DISTANCE_FOR_PAIRS,
        depth,
        opts,
        memo,
    )
    .map_err(|error| error.under(&[PathSegment::Index(old_idx)]))?;
    if let (Some(key), Some(diff_length)) = (cache_key, diff_length) {
        memo.put(
            key,
            CachedDistance {
                distance: computed,
                diff_length,
            },
        );
    }
    Ok(computed)
}

/// Drains `distances_to_from_hashes` ascending and each candidate bucket LIFO
/// with no `break`, kept off [`compute_pairs`]'s recursive stack frame.
fn drain_greedy_pairs(
    most_in_common_pairs: &mut HashMap<ItemKeyId, AddedCandidates>,
    distances_to_from_hashes: &mut BTreeMap<Distance, Vec<ItemKeyId>>,
) -> HashMap<ItemKeyId, ItemKeyId> {
    let mut used: HashSet<ItemKeyId> = HashSet::default();
    let mut pairs: HashMap<ItemKeyId, ItemKeyId> = HashMap::default();

    for (&dist, from_hashes) in distances_to_from_hashes {
        while let Some(from_hash) = from_hashes.pop() {
            if used.contains(&from_hash) {
                continue;
            }
            let to_hashes = most_in_common_pairs
                .get_mut(&from_hash)
                .and_then(|candidates| candidates.buckets.get_mut(&dist))
                .expect(
                    "from_hash was inserted into this exact distance bucket during construction",
                );
            while let Some(to_hash) = to_hashes.pop() {
                if !used.contains(&to_hash) {
                    used.insert(from_hash);
                    used.insert(to_hash);
                    pairs.insert(from_hash, to_hash);
                }
            }
        }
    }

    pairs
}
