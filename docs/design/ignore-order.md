# `ignore_order` list matching

`ignore_order_array_diff` matches two lists' elements independent of
position, for one list level (`a` = old, `b` = new).

## Hash

Each item reduces to a canonical equivalence key: type-tagged scalars,
order/count-insensitive nested containers, a custom object by class
name plus its attributes, and an unconvertible value or class
attribute by object identity (`item_key_id`). Each list keeps only its
distinct keys, first-occurrence order; a repeated value's other
occurrences are invisible in the output, and a matched key is never
revisited.

## Pair

The added/removed key sets are the keys present on only one side, each
preserving that side's first-occurrence order. Pairing is gated:
`(added + removed) / (distinct_a + distinct_b + 1) > 0.7`, counting
distinct hashes, not raw list length; over the gate, pairing is skipped
for raw per-hash add/remove. When engaged, matching is greedy and not
globally optimal: it resolves candidates in ranked distance order
without backtracking. A candidate whose distance trial fails (it
compares a datetime with no UTC form, or meets a resolved value over
the depth budget) fails the diff with that error, at the removed
item's path; it is never ranked.

## Distance

Distance ranks candidate pairs; it is a structural/numeric measure
between two values, never an equality check.

## Distance memo

Candidate-pair distances and leaf counts are cached by hash-consed
structural id (`DistId`, fresh ids for `NaN` so `NaN != NaN`), list
keys hash-cons into `ItemKeyId`s, and a scoped `node_cache` caches
per-node height, lengths, and ids while roots stay pinned (see
`IgnoreOrderMemo` and `fxhash.rs`).

A failed trial raises and caches nothing. The key is content only, so
a hit also answers a deeper occurrence of the pair whose own trial
would meet a resolved value over the depth budget and raise: which
occurrence is ranked first decides whether the diff fails.

Two further tables share the memo's lifetime and key the same way
`DeepHash` keys its own run-scoped cache:

- **Tuple digests** — a hashable tuple looks up and stores its digest
  under Python's own `==`/`hash`, shared across both sides of the
  diff, so the first Python-equal tuple hashed in the run fixes the
  digest every later Python-equal one inherits. An unhashable tuple
  (holding a list or dict) keeps its own type-strict digest instead.
- **Set-member digests** — each member reduces to a Python-equality id
  (first-Python-equal-wins, so `1` and `1.0` inside an otherwise-equal
  container collapse) and a content id (collapsing naive/aware
  datetimes and every `NaN` at a leaf). A parent names a nested member
  by its equality id, keeping a naive/aware difference visible;
  comparison and rendering use the content id.

The set-member and tuple tables are `BTreeMap`s with no `Hash` derive,
as they are reached on the default (`ignore_order=false`) path; see
the `IgnoreOrderMemo` struct doc and `fxhash.rs`'s table list.

## Walk

Walking `hashes_added` in order, then remaining `hashes_removed`: a
paired key gets a real recursive diff against its partner, keyed at
the removed side's index; an unpaired key is a plain add/remove at
its own index.

## Bounds

Pairing is `O(N²)` per list level with no `max_passes`/`max_diffs`
cutoff. Without deferred or cycle tokens, hash-consing, `node_cache`,
and `count_ignore_order_array_diff_leaves` run depth-`D` chains and
constant-width combs in `O(D)` time and memory; when
`may_resolve_tokens()` is true, trials fall back to `array_diff`
(`O(D²)` time).

## Depth safety

Item hashing and the distance fallback recurse natively behind an
iterative depth check (`check_value_depth_cached`), and `dist_id`
walks iteratively so `DistId` interning is stack-safe at any depth.
Nested-array trials share the pair's depth budget (see
`rough_distance`).
