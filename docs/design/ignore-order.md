# `ignore_order` list matching

`ignore_order_array_diff` matches two lists' elements independent of
position, for one list level (`a` = old, `b` = new).

## Hash

Each item reduces to a canonical equivalence key: type-tagged scalars,
order/count-insensitive nested containers, a custom object by class
name plus its attributes, and an unconvertible value or class
attribute by object identity (`keyed`). Each list keeps only its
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

Container candidate-pair distances (and their `count_diff_leaves` leaf counts)
are cached for the whole diff, keyed by each side's hash-consed structural
identity (`DistId`), bounding a subtree pair's own trial diff to one
computation regardless of how many candidates embed it. Each `DistId` interns
one container level at a time (`DistNode`) without cloning `Value`s: two
structurally equal subtrees at different addresses share one `DistId` and hit
the cache, while `NaN` leaves receive fresh unique ids so `NaN != NaN` holds.
List equivalence keys are similarly hash-consed into `ItemKeyId`s so list
tables and pairing sets hash and compare in `O(1)`.

While `diff_with_options_memo` runs with `ignore_order=true`, both root
`Value` trees and every cached `Resolution` in `IgnoreOrderMemo` stay pinned
for the entire call; a scoped per-node address cache (`node_cache`, cleared on
return or unwind) records each container's subtree height, `rough_length`,
`item_length`, `ItemKeyId`, and `DistId` so no walk repeats across nesting
levels. Outside that scope the address cache is inactive, so direct calls on
temporary values never alias stale stack or heap addresses.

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

Pairing is `O(N²)` in unpaired elements per list level, with no
`max_passes`/`max_diffs` cutoff. Hash-consing (`ItemKeyId`/`DistId`),
the scoped per-node cache, and the `Report`-free trial leaf counter
(`count_ignore_order_array_diff_leaves`, reusing memoized container
leaf counts) bound per-node work to a constant number of visits across
all nesting levels: an unbranched depth-`D` chain or constant-width
branching comb runs in `O(D)` time and `O(D)` memory rather than
repeating subtree walks per level.

## Depth safety

Item hashing and the distance fallback recurse natively, unlike the
rest of this crate's traversal; every item is validated iteratively
against the shared depth budget (`check_value_depth_cached`) before
hashing, and `dist_id` walks iteratively so key interning is stack-safe
at any depth. The distance fallback's nested-array trial runs at the
depth and under the `max_depth` the pair's own diff gets (see
`rough_distance`'s doc).
