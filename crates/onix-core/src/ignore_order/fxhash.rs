//! Non-cryptographic `FxHash` maps/sets for `ignore_order=true`; see [`FxHasher`].

use std::hash::BuildHasherDefault;

pub(crate) type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<FxHasher>>;
pub(crate) type HashSet<T> = std::collections::HashSet<T, BuildHasherDefault<FxHasher>>;

/// `FxHash` hasher (not collision-resistant: fixed [`FX_SEED`], invertible step).
///
/// Crafted collisions degrade lookups to `O(n)` on top of `O(N²)` pairing. Every
/// `FxHash` table is reached only under `ignore_order=true`:
/// - [`IgnoreOrderMemo`](super::memo::IgnoreOrderMemo): `cache`, `item_key_intern`,
///   `dist_intern`, `node_cache`.
/// - [`HashedList`](super::hash::HashedList): `info`.
/// - `pairing`: `AddedCandidates::buckets`, `most_in_common_pairs`, `used`, `pairs`.
/// - `mod`: `consumed_removed`, `unpaired_added_indices`.
///
/// Default-path (`ignore_order=false`) tables avoid `FxHash`: `node_table`,
/// `member_content`, and `tuple_ids` are `BTreeMap`s with no `Hash` derive
/// (`O(log n)` probes; `MemberContent::UnhashableDict` walks its `ItemKey` tree;
/// `PyHashKey` compares elements with nested tuples as one id), and
/// `is_below_threshold_to_diff_deeper` merges sorted `str` keys without a table
/// (`BTreeMap`/`BTreeSet` for non-`str` keys). Bound untrusted input regardless.
///
/// `ItemKeyNode`/`DistNode` intern one level (`O(arity + bytes)` per lookup for
/// string/`DistObjectClass` payloads; `O(1)` via ids and `NodePtr` in `node_cache`);
/// floats and `NodePtr` mix via [`mix_float_bits`](crate::lcs::mix_float_bits)
/// (`NaN` folds in `ScalarItemKey`); `BigInt` costs `O(digits)` (also `tuple_ids`);
/// `ItemKeyNode::Object`/`Opaque` hash `__name__`/id, `DistNode::Object` `identity`+attrs.
#[derive(Default)]
pub(crate) struct FxHasher {
    pub(crate) hash: u64,
}

pub(crate) const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl FxHasher {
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
