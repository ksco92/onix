//! `FxHash`: a small, fast, non-cryptographic hasher for this module's `HashMap`/`HashSet`s.
//! See [`FxHasher`]'s doc for the accepted `DoS` trade-off and which tables carry it.

use std::hash::BuildHasherDefault;

/// This module's [`HashMap`](std::collections::HashMap), keyed with [`FxHasher`].
pub(crate) type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<FxHasher>>;
/// The [`HashMap`] equivalent for [`std::collections::HashSet`].
pub(crate) type HashSet<T> = std::collections::HashSet<T, BuildHasherDefault<FxHasher>>;

/// The `FxHash` algorithm (the one `rustc` itself uses for compiler-hot-path hash maps),
/// implemented from scratch.
///
/// # `DoS` trade-off (this hasher is *not* collision-resistant)
///
/// `FxHash` uses a fixed, public seed ([`FX_SEED`]) and an invertible step: a crafted
/// collision degrades an `FxHash` map or set from `O(1)` to `O(n)` per operation, pushing
/// [`HashedList::build`](super::hash::HashedList::build) from `O(n)` to `O(n²)` on an
/// all-colliding list, on top of the module's `O(N²)` pairing. Every `FxHash` table in this
/// module is reached only under `ignore_order=true` — an accepted, documented `DoS` trade-off,
/// as `SipHash` there slows the pairing hot path:
///
/// - [`IgnoreOrderMemo`](super::memo::IgnoreOrderMemo): `cache` (distance memo),
///   `item_key_intern` (hash-consed equivalence keys), `dist_intern` (hash-consed structural
///   distance keys), and `node_cache` (scoped per-diff pinned-node side cache).
/// - [`HashedList`](super::hash::HashedList): `info` (per-list distinct-item table).
/// - `pairing`: `AddedCandidates::buckets`, `most_in_common_pairs`, `used`, and `pairs`.
/// - `mod`: `consumed_removed` and `unpaired_added_indices`.
///
/// No default-path (`ignore_order=false`) table is `FxHash`-keyed:
/// [`IgnoreOrderMemo`](super::memo::IgnoreOrderMemo)'s `tuple_ids`, which set comparison
/// reaches through `set_member_digest` -> `tuple_keyed` -> `tuple_digest` for a tuple dict
/// key inside a set member, is a `BTreeMap` (below), and
/// [`is_below_threshold_to_diff_deeper`](super::distance::is_below_threshold_to_diff_deeper),
/// called by `object_diff` for every unequal dict pair, counts dict-key overlap by a sorted
/// merge, with no table. Bound untrusted input against the module's `O(N²)` pairing
/// regardless of hasher.
///
/// Every `FxHash`-keyed type carrying a float ([`ScalarItemKey`](super::hash::ScalarItemKey),
/// [`ScalarKey`](crate::lcs::ScalarKey), and [`DistNode`](super::hash::DistNode)) or a
/// pointer address (`NodePtr`) mixes its bits first
/// ([`mix_float_bits`](crate::lcs::mix_float_bits)), so aligned pointers and integral or
/// half-integer floats — whose raw bit patterns share trailing zeros — do not collide by
/// accident. Every `NaN` in `ScalarItemKey` additionally folds onto one fixed key, matching
/// `DeepHash`'s `str()`-based digest: this changes which values these tables treat as the
/// same item, not their per-lookup cost.
///
/// `node_table`, `member_content` and `tuple_ids` in `IgnoreOrderMemo` are `BTreeMap`s instead,
/// since they are keyed by attacker-controlled member content and reached on the default path
/// too, with no `Hash` derive: `O(log n)` worst case, always, though each comparison still
/// walks the whole probed key — `member_content`'s `MemberContent::UnhashableDict` key is
/// itself keyed by each dict key's own `ItemKey` tree, not a flat string.
///
/// `ItemKeyNode` and `DistNode` intern one container level at a time (`O(arity)` per miss,
/// `O(1)` per subsequent lookup through `ItemKeyId`/`DistId` and `node_cache`). An integer
/// beyond `i128` (`ScalarItemKey::BigInt` / `DistNode::BigInt`) hashes and compares by its
/// magnitude digits, `O(digits)` not `O(1)` per lookup — inside a hashable tuple it reaches
/// the same cost via `ScalarKey::Big` and `tuple_ids`, through `PyHashPart::Scalar` — a cost
/// the `ignore_order` element-count cap does not bound: one huge integer costs its own digit
/// length regardless of element count. A custom object's `ItemKeyNode::Object` hashes one
/// class-name string plus its interned attribute pairs, and two distinct classes sharing a
/// `__name__` share its bucket; `ItemKeyNode::Opaque` costs one identity string comparison.
#[derive(Default)]
pub(crate) struct FxHasher {
    pub(crate) hash: u64,
}

/// `FxHash`'s seed constant (golden-ratio-derived odd constant).
pub(crate) const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl FxHasher {
    /// Folds one word into the hash: rotate, xor, multiply — `FxHash`'s mixing step.
    pub(crate) fn add_to_hash(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
    }
}

impl std::hash::Hasher for FxHasher {
    fn write(&mut self, mut bytes: &[u8]) {
        while let Some(chunk) = bytes.get(..8) {
            let word = u64::from_ne_bytes(chunk.try_into().expect("chunk is exactly 8 bytes"));
            self.add_to_hash(word);
            bytes = &bytes[8..];
        }
        for &byte in bytes {
            self.add_to_hash(u64::from(byte));
        }
    }

    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(u64::from(i));
    }

    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(u64::from(i));
    }

    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(u64::from(i));
    }

    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    fn write_u128(&mut self, i: u128) {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "hash mixing only, truncation does not affect correctness, only distribution"
        )]
        {
            self.add_to_hash(i as u64);
            self.add_to_hash((i >> 64) as u64);
        }
    }

    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }

    fn finish(&self) -> u64 {
        self.hash
    }
}
